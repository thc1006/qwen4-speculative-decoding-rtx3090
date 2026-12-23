"""The whole suite in parallel, with the verdict `python3 -m unittest discover -s tests -t .` gives.

    python3 tests/run_parallel.py            all cores but two
    python3 tests/run_parallel.py -j 6       six at a time
    python3 tests/run_parallel.py --list     the classes and their test counts, nothing run
    python3 tests/run_parallel.py --skips F  and the skipped tests, [id, reason] each, written to F as JSON

The tests are discovered as unittest discovers them and run one test class to a process, the classes
that took longest last time first. Each class runs under

    setpriv --pdeathsig KILL -- unshare --map-current-user --keep-caps --net --pid --fork --kill-child --mount-proc

so it has a network of its own, and the fixed ports the older phases' fake servers take (18131 and
18132) are never another class's or another worktree's; and a PID namespace whose first process is
the runner's child. That process checks that it is where it was put (PID 1, network and PID
namespaces that are not the runner's, a /proc that shows only itself, the caller's user id), brings
its loopback up and drops every capability, so a file a test made unreadable stays unreadable. It
then forks the class's process and reaps every process that ends in the namespace until the class's
has ended, lists from its own /proc the processes the class left, and exits; the kernel kills every
process of the namespace with it.

The runner kills only the `unshare` processes it started, through their pidfds: one whose class runs
past UNIT_TIMEOUT, and every one still running when the run is stopped (SIGINT, SIGTERM or SIGHUP).
setpriv (/usr/bin/setpriv, never one found on PATH) gives each `unshare` SIGKILL as its parent-death
signal, so a runner killed with SIGKILL takes its classes with it. The namespace's first process also
watches a pipe whose write end only the runner holds, for the whole class: a class whose runner ended
before it started runs nothing, and one whose runner ends while it runs is ended at once, the
namespace with it, whether or not the parent-death signal came. With --kill-child the death of
`unshare` kills the namespace's first process, and the kernel the rest. It never looks among the
host's processes for one to kill. A pipe whose write end the namespace's first process holds tells
the runner when that process has ended. Each class has a TMPDIR of its own under the
run's, removed after it. The runner refuses to start (exit 2) when such a namespace cannot be made
here, rather than run the classes without one, and when its directory would be on a tmpfs or a ramfs
(memory):
it goes under TMPDIR, or ~/.cache/qwen4-suite/run when TMPDIR is not set, and --allow-tmpfs overrides.

The last two lines are unittest's: "Ran N tests in Ts" and "OK", "OK (skipped=K)" or
"FAILED (failures=F, errors=E, skipped=K)". Above them each failing test's traceback, the failing
classes by name, and a line for anything that would otherwise pass unseen: a class whose process
crashed, timed out or left no result (counted as an error each), a module that does not import
(unittest's own error), a count of tests run that differs from the count discovered, and the
processes a class left. Exit 0 only with OK.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import ctypes
import fcntl
import json
import os
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIT_TIMEOUT = 2400     # seconds for one class
END_WAIT = 30           # seconds for the namespace's first process to end once `unshare` has
UNSHARE_FLAGS = ("--map-current-user", "--keep-caps", "--net", "--pid", "--fork", "--kill-child", "--mount-proc")
SETUP_FAILED = 97       # the namespace's first process found itself somewhere it was not put
RUNNER_GONE = 96        # the runner had ended before the namespace's first process looked, or while its class ran
# by its path, never PATH's: a setpriv found on PATH could leave out the parent-death signal, and the
# probe, which checks the namespace, would not see that (a stand-in unshare it does see)
SETPRIV = "/usr/bin/setpriv"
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


# ---- the namespace, from inside -------------------------------------------------------------------
def identity() -> str:
    """The runner's network and PID namespaces and its user id: a class's process must have the id,
    and neither namespace."""
    return f"{os.readlink('/proc/self/ns/net')} {os.readlink('/proc/self/ns/pid')} {os.getuid()}"


def caps() -> dict[str, int]:
    return {line.split(":")[0]: int(line.split(":")[1], 16) for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith(("CapEff:", "CapPrm:", "CapAmb:"))}


def isolate(runner: str) -> None:
    """In the namespace's first process: check that it is where `unshare` was asked to put it, bring
    its loopback up and drop every capability; OSError when any of it does not hold."""
    net, pid, uid = runner.split()
    here = (os.readlink("/proc/self/ns/net"), os.readlink("/proc/self/ns/pid"))
    procs = sorted(x for x in os.listdir("/proc") if x.isdigit())
    if os.getpid() != 1 or here[0] == net or here[1] == pid or procs != ["1"] or str(os.getuid()) != uid:
        raise OSError(f"not isolated: pid {os.getpid()}, {here[0]} {here[1]} (the runner's {net} {pid}), "
                      f"/proc shows {procs[:5]}, uid {os.getuid()} (the runner's {uid})")
    with socket.socket() as s:
        flags = struct.unpack("16sH14s", fcntl.ioctl(s, 0x8913, struct.pack("16sH14s", b"lo", 0, b"")))[1]
        fcntl.ioctl(s, 0x8914, struct.pack("16sH14s", b"lo", flags | 0x1, b""))     # SIOCSIFFLAGS, IFF_UP
    # --keep-caps left every capability of the namespace, CAP_DAC_OVERRIDE among them, which would read
    # a file a test made unreadable: drop them all (capset, version 3, empty sets)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.capset((ctypes.c_uint32 * 2)(0x20080522, 0), (ctypes.c_uint32 * 6)()) != 0:
        raise OSError(ctypes.get_errno(), "capset failed")
    held = caps()
    if len(held) != 3 or any(held.values()):
        raise OSError(f"capabilities left after capset: {held}")


def leftovers() -> list[str]:
    """The namespace's processes other than its first, read from its own /proc, the ended ones reaped first."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break
    got = []
    for d in sorted((x for x in os.listdir("/proc") if x.isdigit()), key=int):
        if d == "1":
            continue
        try:
            if Path(f"/proc/{d}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                continue
            cmd = Path(f"/proc/{d}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue
        got.append(f"pid {d}: {cmd[:100]}")
    return got


def ids(suite) -> list[str]:
    if isinstance(suite, unittest.TestSuite):
        return [i for s in suite for i in ids(s)]
    return [suite.id()]


class Recorder:
    """Each test id's outcome, the worst one seen (a failed subtest fails its test)."""
    RANK = {"pass": 0, "skip": 1, "fail": 2, "error": 3}

    def __init__(self, result):
        self.got: dict[str, str] = {}
        for name, outcome in (("addSuccess", "pass"), ("addSkip", "skip"), ("addFailure", "fail"),
                              ("addError", "error"), ("addExpectedFailure", "pass"),
                              ("addUnexpectedSuccess", "fail")):
            real = getattr(result, name)
            setattr(result, name, self.wrap(real, outcome))
        real_sub = result.addSubTest

        def add_sub(test, sub, err):
            if err is not None:
                self.note(test.id(), "fail" if issubclass(err[0], test.failureException) else "error")
            return real_sub(test, sub, err)
        result.addSubTest = add_sub

    def note(self, tid: str, outcome: str) -> None:
        if self.RANK[outcome] >= self.RANK[self.got.get(tid, "pass")] or tid not in self.got:
            self.got[tid] = outcome

    def wrap(self, real, outcome):
        def add(test, *rest):
            self.note(test.id(), outcome)
            return real(test, *rest)
        return add


def run_class(unit: str, out: Path) -> None:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    suite = unittest.TestLoader().loadTestsFromName(unit)
    runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=1)
    # each test's outcome, as the serial run records it, for tests/compare_gates.py
    made, rec = runner._makeResult, []

    def make():
        r = made()
        rec.append(Recorder(r))
        return r
    runner._makeResult = make
    every = ids(suite)          # before the run, which lets go of each test it has run
    res = runner.run(suite)
    out.write_text(json.dumps({
        "unit": unit, "run": res.testsRun, "skipped": len(res.skipped),
        "skip_list": [(t.id(), why) for t, why in res.skipped],
        "outcomes": {tid: rec[0].got.get(tid, "not run") for tid in every},
        "failures": [(t.id(), tb) for t, tb in res.failures],
        "errors": [(t.id() if hasattr(t, "id") else str(t), tb) for t, tb in res.errors],
        "unexpected": [t.id() for t in res.unexpectedSuccesses],
        "expected_failures": len(res.expectedFailures)}))


def run_unit(unit: str, out: Path, life: int, alive: int, runner: str) -> None:
    """The namespace's first process, as the module's docstring says; it never returns."""
    # `alive` is the read end of a pipe whose write end only the runner holds and never writes: readable
    # means the runner is gone, maybe before setpriv set the parent-death signal, which then never comes
    if select.select([alive], [], [], 0)[0]:
        print("the runner had ended before this class started", file=sys.stderr, flush=True)
        os._exit(RUNNER_GONE)
    try:
        isolate(runner)
        # a child's end writes a byte on `wake`, so the wait below can watch `alive` and the children at once
        wake_r, wake_w = os.pipe()
        os.set_blocking(wake_w, False)
        signal.signal(signal.SIGCHLD, lambda *_: None)
        signal.set_wakeup_fd(wake_w)
        child = os.fork()
    except Exception:  # noqa: BLE001 - whatever stopped it, no test may run
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(SETUP_FAILED)
    if child == 0:
        signal.set_wakeup_fd(-1)
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        for fd in (life, alive, wake_r, wake_w):
            os.close(fd)
        rc = 70
        try:
            run_class(unit, out)
            rc = 0
        except BaseException:  # noqa: BLE001 - the result file's absence says the rest
            traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    # every process that ends in the namespace is this one's child once its parent has gone: reap them
    # all, so that none stays a zombie a test would read as alive, until the class's own has ended; and
    # end the namespace at once if the runner ends first (`alive` reads as closed)
    status = None
    while status is None:
        while True:
            try:
                pid, st = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                pid = 0
            if pid == 0:
                break
            if pid == child:
                status = st
        if status is not None:
            break
        ready = select.select([alive, wake_r], [], [])[0]
        if alive in ready:
            print("the runner ended while this class ran", file=sys.stderr, flush=True)
            os._exit(RUNNER_GONE)
        if wake_r in ready:
            os.read(wake_r, 4096)
    (out.parent / "left.json").write_text(json.dumps(leftovers()))
    code = os.waitstatus_to_exitcode(status)
    os._exit(code if code >= 0 else 128 - code)


def probe_here(runner: str) -> int:
    """The namespace a class would get, checked as a class's first process checks it, its loopback used."""
    isolate(runner)
    with socket.socket() as a, socket.socket() as c:
        a.bind(("127.0.0.1", 18131))
        a.listen()
        c.connect(("127.0.0.1", 18131))
    print("isolated")
    return 0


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


# ---- one class, from outside --------------------------------------------------------------------
# the `unshare` processes running now, as pidfds, so that a stopped run kills what it started and
# nothing else, whatever became of the pids
LIVE: set[int] = set()
LIVE_LOCK = threading.Lock()
STOPPING = threading.Event()


def kill(pidfd: int) -> None:
    try:
        signal.pidfd_send_signal(pidfd, signal.SIGKILL)
    except ProcessLookupError:
        pass


def class_argv(setpriv: str, unshare: str) -> list[str]:
    """What a class runs under: setpriv gives `unshare` SIGKILL as its parent-death signal, bound to the
    worker thread that starts and waits for it, so a runner killed with SIGKILL takes its classes with it."""
    return [setpriv, "--pdeathsig", "KILL", "--", unshare, *UNSHARE_FLAGS]


STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class Stopped(BaseException):
    """SIGINT, SIGTERM or SIGHUP reached the runner."""


def stopped(signum, frame) -> None:
    # a second signal must not interrupt the way out, the kill of the classes in it
    for sig in STOP_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)
    raise Stopped(signum)


MEMORY_FS = ("tmpfs", "ramfs")


def fs_type(path: Path) -> str:
    """The type of the filesystem `path` lies on, from the longest mount point over it in /proc/self/mounts,
    whose octal escapes (space, tab, newline, backslash) are decoded and nothing else."""
    real = os.path.realpath(path)
    best, kind = "", "?"
    for line in Path("/proc/self/mounts").read_bytes().decode("utf-8", "surrogateescape").splitlines():
        f = line.split()
        mp = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), f[1])
        if (real == mp or real.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best):
            best, kind = mp, f[2]
    return kind


def run_parent() -> Path:
    """Where the run's directory goes: under TMPDIR when it is set, else under ~/.cache/qwen4-suite/run."""
    return Path(os.environ.get("TMPDIR") or Path.home() / ".cache" / "qwen4-suite" / "run")


def ended(fd: int, secs: float) -> bool:
    """Whether every holder of the pipe's write end has closed it within `secs`: nobody writes on it."""
    deadline = time.monotonic() + secs
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        if select.select([fd], [], [], left)[0] and os.read(fd, 4096) == b"":
            return True


def launch(unit: str, base: Path, prefix: list[str], runner: str, alive: int) -> dict:
    """The unit in a fresh namespace with a TMPDIR of its own; its result, or why there is none."""
    if STOPPING.is_set():
        return {"unit": unit, "secs": 0.0, "crash": "the run was stopped before it started"}
    tmp = Path(tempfile.mkdtemp(prefix="u-", dir=base))
    res_file = tmp / "result.json"
    log = tmp / "log.txt"
    work = tmp / "tmp"
    work.mkdir()
    env = dict(os.environ, TMPDIR=str(work), PYTHONDONTWRITEBYTECODE="1")
    t0 = time.monotonic()
    r, w = os.pipe()
    with open(log, "w") as lf:
        try:
            # this worker thread waits for it below, so it outlives the child, whose death signal it holds
            p = subprocess.Popen([*prefix, sys.executable, "-B", str(Path(__file__).resolve()),
                                  "--unit", unit, str(res_file), str(w), str(alive), runner],
                                 cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=lf,
                                 pass_fds=(w, alive), start_new_session=True)
        except OSError as e:
            os.close(r)
            return {"unit": unit, "secs": 0.0, "crash": f"unshare did not start: {e}"}
        finally:
            os.close(w)
        try:
            pidfd = os.pidfd_open(p.pid)
        except OSError as e:
            p.kill()
            p.wait()
            os.close(r)
            return {"unit": unit, "secs": 0.0, "crash": f"no pidfd for unshare: {e}"}
        with LIVE_LOCK:
            LIVE.add(pidfd)
            if STOPPING.is_set():
                kill(pidfd)
        try:
            p.wait(timeout=UNIT_TIMEOUT)
            why = None if p.returncode == 0 else f"its process exited {p.returncode}"
        except subprocess.TimeoutExpired:
            why = f"it did not end within {UNIT_TIMEOUT} s"
            kill(pidfd)          # unshare; --kill-child takes the namespace's first process, the kernel the rest
            p.wait()
        finally:
            with LIVE_LOCK:
                LIVE.discard(pidfd)
            os.close(pidfd)
    if not ended(r, END_WAIT):
        why = (why + "; " if why else "") + f"its namespace's first process had not ended {END_WAIT} s after unshare"
    os.close(r)
    secs = time.monotonic() - t0
    text = log.read_text(errors="replace")
    out = {"unit": unit, "secs": secs}
    try:
        out["left"] = json.loads((tmp / "left.json").read_text())
    except (OSError, ValueError):
        pass
    if why is None and res_file.exists():
        out.update(json.loads(res_file.read_text()))
    else:
        out["crash"] = (why or "it wrote no result") + "\n" + text[-3000:]
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def refusal(unshare: str | None, setpriv: str | None, runner: str) -> str | None:
    """Why a class's namespace cannot be made here, or None when it can."""
    if unshare is None:
        return "no unshare on PATH"
    if setpriv is None:
        return f"no {SETPRIV}"
    try:
        p = subprocess.run([*class_argv(setpriv, unshare), sys.executable, "-B", str(Path(__file__).resolve()),
                            "--probe", runner], capture_output=True, text=True, timeout=120,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)
    if p.returncode == 0 and p.stdout.strip() == "isolated":
        return None
    return (p.stderr.strip() or p.stdout.strip() or f"exit {p.returncode}")[-400:]


# ---- the run ----------------------------------------------------------------------------------
def jobs(raw: str | None) -> int:
    if raw is None:
        return max(1, (os.cpu_count() or 1) - 2)
    if not raw.isdigit() or int(raw) < 1:
        raise SystemExit(f"-j {raw!r}: give a positive whole number")
    return int(raw)


def main(argv: list[str]) -> int:
    if argv[:1] == ["--unit"]:
        run_unit(argv[1], Path(argv[2]), int(argv[3]), int(argv[4]), argv[5])
    if argv[:1] == ["--probe"]:
        return probe_here(argv[1])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-j", dest="jobs", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--allow-tmpfs", action="store_true",
                    help="put the run's directory on a tmpfs (memory) all the same")
    ap.add_argument("--only", action="append", default=[],
                    help="run only the classes whose name holds this text (repeatable); the count compared "
                         "is then theirs")
    ap.add_argument("--skips", default=None, help="write the skipped tests, [id, reason] each, to this file")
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
    runner = identity()
    unshare = shutil.which("unshare")
    unshare = os.path.abspath(unshare) if unshare else None
    setpriv = SETPRIV if os.access(SETPRIV, os.X_OK) else None
    # without the namespace the fixed ports collide and nothing bounds what a class leaves: refuse
    why = refusal(unshare, setpriv, runner)
    if why is not None:
        print(f"REFUSED: a class's namespace cannot be made here (unshare: {unshare}, setpriv: {setpriv}): {why}",
              file=sys.stderr)
        return 2
    # each class may copy the repository into its TMPDIR, times -j: on a tmpfs that is memory
    parent = run_parent()
    parent.mkdir(parents=True, exist_ok=True)
    kind = fs_type(parent)
    if kind in MEMORY_FS and not a.allow_tmpfs:
        print(f"REFUSED: the run's directory would be under {parent}, a {kind} (memory); set TMPDIR to a "
              f"directory on disk, or give --allow-tmpfs", file=sys.stderr)
        return 2
    times = read_times()
    # the longest first: by the last run's time, a class not yet timed by its count of tests
    order = sorted(units, key=lambda u: -(times.get(u, 0) * 1000 + units[u]))
    t0 = time.monotonic()
    base = Path(tempfile.mkdtemp(prefix="qwen4-parallel-", dir=parent))
    print(f"run directory: {base} ({fs_type(base)}); unshare: {unshare}; setpriv: {setpriv}", flush=True)
    prefix = class_argv(setpriv, unshare)
    # the runner holds the write end, which no child inherits, until it exits
    alive, _alive_w = os.pipe()
    # Python's default for SIGTERM and SIGHUP ends the runner with no cleanup, and a shell may start it
    # with SIGINT ignored: all three take the same way out, and get their handlers back after it, so
    # that no STOPPED line can follow a verdict
    before = {sig: signal.getsignal(sig) for sig in STOP_SIGNALS}
    for sig in STOP_SIGNALS:
        signal.signal(sig, stopped)
    pool = cf.ThreadPoolExecutor(max_workers=n)
    try:
        futures = [pool.submit(launch, u, base, prefix, runner, alive) for u in order]
        results = [f.result() for f in futures]
    except BaseException:
        STOPPING.set()
        for sig in STOP_SIGNALS:
            signal.signal(sig, signal.SIG_IGN)
        with LIVE_LOCK:
            for pidfd in LIVE:
                kill(pidfd)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(base, ignore_errors=True)
        for sig, h in before.items():
            signal.signal(sig, h)
    secs = time.monotonic() - t0
    write_times(results)
    if a.skips:
        write_skips(results, Path(a.skips))
    if os.environ.get("QWEN4_TEST_RESULTS"):
        got = {tid: o for r in results for tid, o in r.get("outcomes", {}).items()}
        Path(os.environ["QWEN4_TEST_RESULTS"]).write_text(json.dumps({"classes": order, "results": got}, indent=0))
    return verdict(results, units, broken, total, secs)


def write_skips(results: list[dict], path: Path) -> None:
    """Every class's skipped tests, [id, reason], sorted, as JSON."""
    path.write_text(json.dumps(sorted([list(x) for r in results for x in r.get("skip_list", [])]), indent=0))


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
    for r in results:
        if r.get("left"):
            print(f"LEFT {len(r['left'])} processes, killed: {r['unit']} ({'; '.join(r['left'])})")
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
    except Stopped as e:
        print(f"STOPPED by signal {e.args[0]}: the classes it started were killed", file=sys.stderr)
        sys.exit(128 + e.args[0])
    except Exception:  # noqa: BLE001 - a crash of the runner itself must not read as a verdict
        traceback.print_exc()
        sys.exit(3)
