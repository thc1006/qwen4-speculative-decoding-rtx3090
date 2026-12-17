"""The whole suite in parallel, with the verdict `python3 -m unittest discover -s tests -t .` gives.

    python3 tests/run_parallel.py            all cores but two
    python3 tests/run_parallel.py -j 6       six at a time
    python3 tests/run_parallel.py --list     the units and their test counts, nothing run

The tests are discovered as unittest discovers them and run one test class to a process, the classes
with the most tests first. Each process runs in a network namespace of its own, so the fixed ports the
older phases' fake servers take (18131 and 18132) are its own and never another process's or another
worktree's; it keeps the caller's user id, and drops the capabilities the new namespace gave it before
any test runs, so file permissions hold as they do outside. Each process has a TMPDIR of its own under
the run's, removed after it, and every process left with its working directory there is killed and
counted, found by /proc/PID/cwd, never by name.

The last two lines are unittest's: "Ran N tests in Ts" and "OK", "OK (skipped=K)" or
"FAILED (failures=F, errors=E, skipped=K)". Above them each failing test's traceback, the failing
classes by name, and a line for anything that would otherwise pass unseen: a class whose process
crashed, timed out or left no result (counted as an error each), a module that does not import
(unittest's own error), and a count of tests run that differs from the count discovered. Exit 0 only
with OK.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import ctypes
import fcntl
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIT_TIMEOUT = 2400     # seconds for one class
# each class's last time, so that the next run starts the longest first; outside the tree
TIMES = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "qwen4-suite" / "class-times.json"


def read_times() -> dict:
    try:
        return json.loads(TIMES.read_text())
    except (OSError, ValueError):
        return {}


def write_times(results: list[dict]) -> None:
    times = read_times()
    times.update({r["unit"]: round(r["secs"], 1) for r in results if "crash" not in r})
    try:
        TIMES.parent.mkdir(parents=True, exist_ok=True)
        tmp = TIMES.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(times, indent=0, sort_keys=True))
        tmp.replace(TIMES)
    except OSError:
        pass


# ---- the namespace ----------------------------------------------------------------------------
def private_network() -> None:
    """This process into a user and network namespace of its own: the same user and group ids, a
    loopback interface that is up, and no capabilities left."""
    uid, gid = os.getuid(), os.getgid()
    os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
    Path("/proc/self/setgroups").write_text("deny")
    Path("/proc/self/uid_map").write_text(f"{uid} {uid} 1")
    Path("/proc/self/gid_map").write_text(f"{gid} {gid} 1")
    with socket.socket() as s:
        flags = struct.unpack("16sH14s", fcntl.ioctl(s, 0x8913, struct.pack("16sH14s", b"lo", 0, b"")))[1]
        fcntl.ioctl(s, 0x8914, struct.pack("16sH14s", b"lo", flags | 0x1, b""))     # SIOCSIFFLAGS, IFF_UP
    # the namespace's creator holds every capability in it, CAP_DAC_OVERRIDE among them, which would
    # read a file a test made unreadable: drop them all (capset, version 3, empty sets)
    libc = ctypes.CDLL(None, use_errno=True)
    hdr = (ctypes.c_uint32 * 2)(0x20080522, 0)
    if libc.capset(hdr, (ctypes.c_uint32 * 6)()) != 0:
        raise OSError(ctypes.get_errno(), "capset failed")
    eff = next(x for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("CapEff:"))
    if int(eff.split()[1], 16) != 0:
        raise OSError(f"capabilities left after capset: {eff}")


# ---- discovery --------------------------------------------------------------------------------
def flatten(suite) -> list:
    out = []
    for t in suite:
        out.extend(flatten(t) if isinstance(t, unittest.TestSuite) else [t])
    return out


def discover() -> tuple[dict[str, int], list[str]]:
    """{unit: tests in it} in discovery order, a unit being module.Class; and the import errors."""
    loader = unittest.TestLoader()
    tests = flatten(loader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT)))
    units: dict[str, int] = {}
    # a module that does not import is one test in error, as unittest counts it
    broken = []
    for t in tests:
        if type(t).__name__ == "_FailedTest":
            broken.append(f"{t.id().removeprefix('unittest.loader._FailedTest.')} does not import")
            continue
        unit = t.id().rsplit(".", 1)[0]
        units[unit] = units.get(unit, 0) + 1
    return units, broken


# ---- one class, in its own process ------------------------------------------------------------
def run_unit(unit: str, out: Path) -> int:
    """Run one test class here, after moving into a private network; write its result to `out`."""
    private_network()
    # the namespace names every process this class starts, whatever it does with its cwd or environment
    (out.parent / "netns").write_text(os.readlink("/proc/self/ns/net"))
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    suite = unittest.TestLoader().loadTestsFromName(unit)
    stream = sys.stderr
    res = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    out.write_text(json.dumps({
        "unit": unit, "run": res.testsRun, "skipped": len(res.skipped),
        "failures": [(t.id(), tb) for t, tb in res.failures],
        "errors": [(t.id() if hasattr(t, "id") else str(t), tb) for t, tb in res.errors],
        "unexpected": [t.id() for t in res.unexpectedSuccesses],
        "expected_failures": len(res.expectedFailures)}))
    return 0


def strays(root: Path, netns: str | None) -> list[int]:
    """Processes in the class's network namespace or with their working directory under `root`, read
    from /proc, never matched by name."""
    r = os.path.realpath(root)
    got = []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == os.getpid():
            continue
        try:
            ns = os.readlink(f"/proc/{d}/ns/net")
        except OSError:
            ns = None
        try:
            cwd = os.readlink(f"/proc/{d}/cwd")
        except OSError:
            cwd = ""
        if (netns and ns == netns) or cwd == r or cwd.startswith(r + os.sep) or cwd.startswith(r + " ("):
            got.append(int(d))
    return got


def kill_strays(root: Path, netns: str | None = None) -> int:
    killed = set()
    for _ in range(20):
        pids = [p for p in strays(root, netns) if p not in killed]
        if not pids:
            break
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
                killed.add(p)
            except ProcessLookupError:
                pass
        time.sleep(0.05)
    return len(killed)


def launch(unit: str, base: Path) -> dict:
    """The unit in a fresh process with a TMPDIR of its own; its result, or why there is none."""
    tmp = Path(tempfile.mkdtemp(prefix="u-", dir=base))
    res_file = tmp / "result.json"
    log = tmp / "log.txt"
    work = tmp / "tmp"
    work.mkdir()
    env = dict(os.environ, TMPDIR=str(work), PYTHONDONTWRITEBYTECODE="1")
    t0 = time.monotonic()
    with open(log, "w") as lf:
        p = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--unit", unit, str(res_file)],
                             cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=lf,
                             start_new_session=True)
        try:
            p.wait(timeout=UNIT_TIMEOUT)
            why = None if p.returncode == 0 else f"its process exited {p.returncode}"
        except subprocess.TimeoutExpired:
            why = f"it did not end within {UNIT_TIMEOUT} s"
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
    secs = time.monotonic() - t0
    ns_file = tmp / "netns"
    left = kill_strays(tmp, ns_file.read_text().strip() if ns_file.exists() else None)
    text = log.read_text(errors="replace")
    out = {"unit": unit, "secs": secs, "left": left}
    if why is None and res_file.exists():
        out.update(json.loads(res_file.read_text()))
    else:
        out["crash"] = (why or "it wrote no result") + "\n" + text[-3000:]
    shutil.rmtree(tmp, ignore_errors=True)
    return out


# ---- the run ----------------------------------------------------------------------------------
def jobs(raw: str | None) -> int:
    if raw is None:
        return max(1, (os.cpu_count() or 1) - 2)
    if not raw.isdigit() or int(raw) < 1:
        raise SystemExit(f"-j {raw!r}: give a positive whole number")
    return int(raw)


def main(argv: list[str]) -> int:
    if argv[:1] == ["--unit"]:
        return run_unit(argv[1], Path(argv[2]))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-j", dest="jobs", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", action="append", default=[],
                    help="run only the classes whose name holds this text (repeatable); the count compared "
                         "is then theirs")
    a = ap.parse_args(argv)
    n = jobs(a.jobs)
    units, broken = discover()
    if a.only:
        units = {u: c for u, c in units.items() if any(x in u for x in a.only)}
        broken = [b for b in broken if any(x in b for x in a.only)]
    total = sum(units.values()) + len(broken)
    if a.list:
        for u, c in units.items():
            print(f"{c:5d} {u}")
        print(f"{total} tests in {len(units)} classes")
        return 0
    # the namespace must work here, or the fixed ports collide: refuse rather than run unsafely
    probe = subprocess.run([sys.executable, "-B", "-c",
                            "import sys; sys.path.insert(0, sys.argv[1]); import run_parallel as R; "
                            "R.private_network(); print('ok')", str(Path(__file__).resolve().parent)],
                           capture_output=True, text=True)
    if probe.stdout.strip() != "ok":
        print(f"REFUSED: a private network namespace cannot be made here: {probe.stderr.strip()[-400:]}",
              file=sys.stderr)
        return 2
    times = read_times()
    # the longest first: by the last run's time, a class not yet timed by its count of tests
    order = sorted(units, key=lambda u: -(times.get(u, 0) * 1000 + units[u]))
    t0 = time.monotonic()
    base = Path(tempfile.mkdtemp(prefix="qwen4-parallel-"))
    results = []
    try:
        with cf.ThreadPoolExecutor(max_workers=n) as pool:
            for r in pool.map(lambda u: launch(u, base), order):
                results.append(r)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    secs = time.monotonic() - t0
    write_times(results)
    return verdict(results, units, broken, total, secs)


def verdict(results: list[dict], units: dict, broken: list[str], total: int, secs: float) -> int:
    ran = sum(r.get("run", 0) for r in results) + len(broken)
    failures = [f for r in results for f in r.get("failures", [])]
    errors = [e for r in results for e in r.get("errors", [])]
    skipped = sum(r.get("skipped", 0) for r in results)
    unexpected = [u for r in results for u in r.get("unexpected", [])]
    crashed = [r for r in results if "crash" in r]
    sep = "=" * 70
    for kind, items in (("FAIL", failures), ("ERROR", errors)):
        for tid, tb in items:
            print(f"{sep}\n{kind}: {tid}\n{'-' * 70}\n{tb}", flush=True)
    for r in crashed:
        print(f"{sep}\nCRASHED: {r['unit']} ({units.get(r['unit'], '?')} tests): {r['crash']}", flush=True)
    print("-" * 70)
    for b in broken:
        print(f"IMPORT ERROR: {b}")
    left = [r for r in results if r.get("left")]
    for r in left:
        print(f"LEFT {r['left']} processes, killed: {r['unit']}")
    bad_units = sorted({r["unit"] for r in results if r.get("failures") or r.get("errors") or "crash" in r})
    if bad_units:
        print("failing classes: " + ", ".join(bad_units))
    if ran != total:
        print(f"COUNT: discovered {total} tests, ran {ran}")
    n_err = len(errors) + len(crashed) + len(broken)
    ok = not failures and not n_err and not unexpected and ran == total
    print(f"\nRan {ran} tests in {secs:.3f}s\n")
    parts = []
    if not ok:
        if failures:
            parts.append(f"failures={len(failures)}")
        if n_err:
            parts.append(f"errors={n_err}")
    if skipped:
        parts.append(f"skipped={skipped}")
    if unexpected:
        parts.append(f"unexpected successes={len(unexpected)}")
    if ok:
        print("OK" + (f" ({', '.join(parts)})" if parts else ""))
        return 0
    if ran != total and not (failures or n_err or unexpected):
        parts.insert(0, "errors=0")
    print("FAILED" + (f" ({', '.join(parts)})" if parts else ""))
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception:  # noqa: BLE001 - a crash of the runner itself must not read as a verdict
        traceback.print_exc()
        sys.exit(3)
