"""Phase N's grading of the GSM8K and HumanEval responses (bench/N_HARNESS.md, item 5).

    python3 analysis/n_grade.py RUN_DIR
        writes RUN_DIR/n_grade.json (a temporary file renamed once every
        response is graded; nothing on a refusal)
    python3 analysis/n_grade.py --self-test

After the run and apart from it, never during it. It reads every response of
the ten GSM8K and the ten HumanEval prompts from the run's records (the blocks'
and the retries', each attempt once) and applies the rules of
analysis/n_predictions.py as they stand there: `gsm8k_strict` and
`gsm8k_lenient` on the answer text, and `humaneval_code` for the code graded,
which is followed by the task's test and a call of its `check` on the entry
point. Which responses count is the report's rule, not this script's: every
response is graded, and the report reads the ones it counts.

The sources are the two files bench/prompts/H_PROMPTS_SOURCE.txt pins, read
through bench/h_prompts.py, which fetches a file once into its cache and
refuses one whose sha256 is not the pinned one; each prompt's source line is
checked against its `source_line_sha256` before use, and the answers and entry
points against docs/prompts/n_answers.json.

The sandbox, as the dated addendum of 2026-12-15 on the sandbox revises it.
A HumanEval program runs one at a time in

    unshare -r -n -m -p -i -f --kill-child --mount-proc sh -c <the script below>

with the program on the interpreter's standard input (`python3 -I -`), since no
file outside the sandbox can be read. The script is the namespace's first
process and stays so: it remounts every mount of /proc/self/mountinfo
read-only, keeping each one's own flags (a bind remount; the namespace's own
/proc aside), not `/` alone, so no separate mount (`/run/lock`, `/dev/mqueue`)
stays writable; mounts a writable tmpfs of 64 MiB on WORK (`/mnt`, which exists
before anything is covered); covers `$HOME`, `/tmp`, `/dev/shm`, `/dev/mqueue`
and the whole of `/run` (its host sockets with it) each with a read-only empty
tmpfs, and the repository's path too if it still exists after that; changes to
WORK; and runs `prlimit` with 2 GiB of address space, 64 processes and 16 MiB
a file written, whose child, once the limits are in force, writes the setup's
nonce on a pipe of the grader's and execs the interpreter; the script exits
with its status. `-i` gives the namespace its own System V IPC. A step that
fails stops the script with status 97, before the nonce is written.

The grader reads the program's standard output and error as they come and
keeps the last 64 KiB of each (OUTPUT_CAP), so a program that floods its
output cannot fill the grader's memory.

What the grader reads as the sandbox's failure, not the program's: no setup
nonce (a step that failed, `prlimit` or `unshare` failing), or a process left
in the namespace after the time limit. After the nonce any status, 97
included, is the program's. Each raises GradeError and the grading stops with no output.
At GRADE_TIMEOUT_S seconds the namespace's first process (found as `unshare`'s
child) and `unshare` are killed with SIGKILL, which kills every process in the
PID namespace whatever it did to its own parent-death signal, and the grader
waits until no process of that namespace remains.

A program passes when it exits with 0 within that time and its last line of
output is the grader's pass nonce, printed by the program after `check` on the
entry point returns: a program that exits early with status 0 does not pass.
The nonce is a constant in the program's own text, which the code under test
can read: it stops a program that exits early by accident, not one written to
pass without its check.

Python 3 standard library only.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import re
import secrets
import selectors
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import n_predictions as NP  # noqa: E402

WORK = "/mnt"
SETUP_FAILED = 97
AS_BYTES = NP.RLIMIT_AS_GIB * 1024 ** 3
FSIZE_BYTES = NP.RLIMIT_FSIZE_MIB * 1024 ** 2
SOURCES = ("gsm8k", "humaneval")


class GradeError(Exception):
    """The sources, the answers' record or the sandbox are not what the grading needs."""


# ---- the sources ---------------------------------------------------------------------
def h_prompts():
    spec = importlib.util.spec_from_file_location("h_prompts", ROOT / "bench" / "h_prompts.py")
    hp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hp)
    return hp


def tasks(cache: Path | None = None, offline: bool = False) -> dict:
    """The twenty graded prompts' tasks from the pinned sources: bench/h_prompts.py reads each from its
    cache, or fetches it once into it, and refuses one whose sha256 is not the pinned one."""
    hp = h_prompts()
    raw = {n: hp.source_bytes(n, cache or hp.CACHE, offline) for n in SOURCES}
    rec = json.loads((ROOT / NP.ANSWERS).read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (ROOT / NP.PROMPTS).read_text(encoding="utf-8").splitlines()]
    return tasks_from(raw, rec, rows, {n: hp.SOURCES[n]["sha256"] for n in SOURCES})


def tasks_from(raw: dict, rec: dict, rows: list[dict], pins: dict, answers: str = NP.ANSWERS) -> dict:
    """{tag: {"kind": "gsm8k", "answer"} or {"kind": "humaneval", "entry", "prompt", "test"}}: each
    source checked against its pinned sha256 and the record's, each prompt's source line against its
    `source_line_sha256`, and the answers and entry points against the committed record."""
    for n in SOURCES:
        got = hashlib.sha256(raw[n]).hexdigest()
        if got != rec["sources"][n] or got != pins[n]:
            raise GradeError(f"the {n} source has sha256 {got}, not the pinned one")
    lines = {"gsm8k": raw["gsm8k"].splitlines(), "humaneval": gzip.decompress(raw["humaneval"]).splitlines()}
    out = {}
    for row in rows:
        src = row["source"]
        if src not in SOURCES:
            continue
        if not 0 <= row["source_id"] < len(lines[src]):
            raise GradeError(f"{row['tag']}: the {src} source has no line {row['source_id']}")
        line = lines[src][row["source_id"]]
        if hashlib.sha256(line).hexdigest() != row["source_line_sha256"]:
            raise GradeError(f"{row['tag']}: its source line is not the one its sha256 names")
        d = json.loads(line)
        if src == "gsm8k":
            m = re.search(r"####\s*(-?[\d,]*\.?\d+)\s*$", d["answer"])
            if not m:
                raise GradeError(f"{row['tag']}: its source line gives no number after ####")
            answer = m.group(1).replace(",", "")
            if rec["gsm8k"].get(row["tag"]) != answer:
                raise GradeError(f"{row['tag']}: the source's answer is not {answers}'s")
            out[row["tag"]] = {"kind": "gsm8k", "answer": answer}
        else:
            if rec["humaneval"].get(row["tag"]) != d["entry_point"]:
                raise GradeError(f"{row['tag']}: the source's entry point is not {answers}'s")
            out[row["tag"]] = {"kind": "humaneval", "entry": d["entry_point"], "prompt": d["prompt"],
                               "test": d["test"]}
    want = set(rec["gsm8k"]) | set(rec["humaneval"])
    if set(out) != want:
        raise GradeError(f"the prompt file's graded prompts are not {answers}'s: {sorted(set(out) ^ want)}")
    return out


# ---- the rules -----------------------------------------------------------------------
def gsm8k(content: str | None, answer: str) -> dict:
    """The two mechanical readings of an answer text; a response without answer text fails both."""
    text = content or ""
    return {"strict": NP.gsm8k_strict(text, answer), "lenient": NP.gsm8k_lenient(text, answer),
            "tail": text[-200:]}


def program(content: str | None, task: dict, nonce: str = "") -> str | None:
    """The program a HumanEval response is graded on: the code `humaneval_code` gives, the task's test,
    a call of its `check` on the entry point, and then the pass nonce printed; None when the response
    has no Python block."""
    code = NP.humaneval_code(content or "", task["entry"], task["prompt"])
    if code is None:
        return None
    return (code + "\n" + task["test"] + "\n" + f"check({task['entry']})\n"
            + f"print({nonce!r}, flush=True)\n")


# ---- the sandbox ---------------------------------------------------------------------
# the registered command line, with `-i` added by the addendum of 2026-12-15 on the sandbox
SANDBOX = NP.SANDBOX.replace(" -p ", " -p -i ")
# the namespace's own /proc, which --mount-proc mounted, and what lies under it
OWN_PROC = "/proc"


def covered_paths(repo: Path = ROOT) -> list[str]:
    home = os.environ.get("HOME") or str(Path.home())
    return [home, "/tmp", "/dev/shm", "/dev/mqueue", "/run"]


def sandbox_script(repo: Path = ROOT, fd: int = 3, setup_nonce: str = "") -> str:
    """The namespace's first process, as the module's docstring says; a failing step exits SETUP_FAILED."""
    q = shlex.quote
    remount = (
        "M=$(awk '{{print $5, $6}}' /proc/self/mountinfo) || exit {f}\n"
        "printf '%s\\n' \"$M\" | while read -r mp opts; do\n"
        "  mp=$(printf '%b' \"$mp\")\n"
        "  case \"$mp\" in {proc}|{proc}/*) continue ;; esac\n"
        "  o=$(printf '%s\\n' \"$opts\" | tr ',' '\\n' | grep -vx 'rw\\|ro' | paste -sd, -)\n"
        "  mount -o \"remount,bind,ro${{o:+,$o}}\" \"$mp\" || exit {f}\n"
        "done || exit {f}\n").format(f=SETUP_FAILED, proc=OWN_PROC)
    steps = [f"mount -t tmpfs -o size={NP.SANDBOX_WORK_MIB}m,mode=0700 tmpfs {q(WORK)}"]
    for d in covered_paths(repo):
        # a path that does not exist on this host has nothing to cover
        steps.append(f"if [ -d {q(d)} ]; then mount -t tmpfs -o ro,size=4k,mode=0555 tmpfs {q(d)}; fi")
    steps.append(f"if [ -e {q(str(repo))} ]; then mount -t tmpfs -o ro,size=4k,mode=0555 tmpfs {q(str(repo))}; fi")
    steps.append(f"cd {q(WORK)}")
    body = " || exit {0}\n".format(SETUP_FAILED).join(steps) + f" || exit {SETUP_FAILED}\n"
    # the nonce once the limits are in force, just before the interpreter: after it every status is the program's
    inner = f"printf '%s\\n' {q(setup_nonce)} >&{fd}; exec {fd}>&-; exec python3 -I -"
    return (remount + body +
            f"prlimit --as={AS_BYTES} --nproc={NP.RLIMIT_NPROC} --fsize={FSIZE_BYTES} -- sh -c {q(inner)}\n"
            "exit $?\n")


def sandbox_argv(repo: Path = ROOT, fd: int = 3, setup_nonce: str = "") -> list[str]:
    return [*SANDBOX.split(), "sh", "-c", sandbox_script(repo, fd, setup_nonce)]


def ns_of(pid) -> str | None:
    try:
        return os.readlink(f"/proc/{pid}/ns/pid")
    except OSError:
        return None


def pids_in(ns: str) -> list[int]:
    """Host processes whose PID namespace is `ns`, read from /proc/PID/ns/pid, never by command line."""
    return [int(p) for p in os.listdir("/proc") if p.isdigit() and ns_of(p) == ns]


def children(pid: int) -> list[int]:
    try:
        return [int(x) for x in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except OSError:
        return []


NS_WAIT_S = 10
DRAIN_S = 10
# the bytes of each of stdout and stderr the grader keeps: the last ones, the rest read and discarded,
# so a program that floods its output cannot fill the grader's memory
OUTPUT_CAP = 64 * 1024


def run_sandboxed(code: str, timeout_s: float = NP.GRADE_TIMEOUT_S, repo: Path = ROOT) -> dict:
    """Run `code` in the sandbox: {"rc", "timed_out", "seconds", "stdout", "stderr"}. GradeError when the
    sandbox itself failed: no setup nonce, or a process of its namespace left after the kill. The nonce is
    written once the limits are in force, just before the interpreter: after it any status is the program's."""
    t0 = time.monotonic()
    nonce = secrets.token_hex(16)
    r, w = os.pipe()
    try:
        p = subprocess.Popen(sandbox_argv(repo, w, nonce), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, pass_fds=(w,), start_new_session=True,
                             env={"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/"), "LANG": "C.UTF-8"})
    finally:
        os.close(w)
    timed_out, ns = False, None
    tails = {p.stdout.fileno(): bytearray(), p.stderr.fileno(): bytearray()}

    def feed():
        try:
            p.stdin.write(code.encode("utf-8"))
        except OSError:          # the program stopped reading its input: the result says the rest
            pass
        finally:
            try:
                p.stdin.close()
            except OSError:
                pass
    threading.Thread(target=feed, daemon=True).start()
    sel = selectors.DefaultSelector()
    for f in (p.stdout, p.stderr):
        sel.register(f, selectors.EVENT_READ)
    deadline = t0 + timeout_s
    while sel.get_map():
        now = time.monotonic()
        if not timed_out and now >= deadline:
            timed_out = True
            init = children(p.pid)
            ns = ns_of(init[0]) if init else None
            for pid in init[:1] + [p.pid]:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            deadline = now + DRAIN_S
        elif timed_out and now >= deadline:
            break                # a pipe held open: the result is the timeout's all the same
        for key, _ in sel.select(timeout=max(0.0, deadline - now)):
            chunk = os.read(key.fd, 65536)
            if not chunk:
                sel.unregister(key.fileobj)
                continue
            # only the last OUTPUT_CAP bytes of each stream are kept, whatever the program writes
            t = tails[key.fd]
            t += chunk
            if len(t) > OUTPUT_CAP:
                del t[:len(t) - OUTPUT_CAP]
    sel.close()
    out, err = bytes(tails[p.stdout.fileno()]), bytes(tails[p.stderr.fileno()])
    for f in (p.stdout, p.stderr):
        f.close()
    try:
        p.wait(timeout=DRAIN_S)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    with os.fdopen(r, "rb") as f:
        got = f.read().decode("ascii", "replace").strip()
    if ns is not None:
        deadline = time.monotonic() + NS_WAIT_S
        while pids_in(ns) and time.monotonic() < deadline:
            time.sleep(0.1)
        left = pids_in(ns)
        if left:
            raise GradeError(f"processes {left} of the sandbox's PID namespace outlived its kill")
    if got != nonce:
        raise GradeError(f"the sandbox's setup did not complete (status {p.returncode}, "
                         f"{err.decode('utf-8', 'replace').strip()[-300:]!r})")
    return {"rc": p.returncode, "timed_out": timed_out, "seconds": round(time.monotonic() - t0, 3),
            "stdout": out.decode("utf-8", "replace"), "stderr": err.decode("utf-8", "replace")[-2000:]}


def passes(res: dict, nonce: str | None = None) -> bool:
    """It passes when it exits with 0 within the time limit and, for a graded program, its last line of
    output is the pass nonce, printed after `check` returned."""
    if not (res["rc"] == 0 and not res["timed_out"]):
        return False
    return nonce is None or (res.get("stdout") or "").splitlines()[-1:] == [nonce]


HOST_SOCKETS = ("/run/systemd/resolve/io.systemd.Resolve", "/run/dbus/system_bus_socket",
                "/run/systemd/journal/stdout", "/run/tailscale/tailscaled.sock",
                "/run/nvidia-persistenced/socket", "/run/ssh-unix-local/socket")


def probe() -> str:
    """Harmless code that reports, without writing outside its working directory, every way out of the
    sandbox the registration closes; it prints the problems it finds and exits 1 when there are any."""
    home = os.environ.get("HOME") or str(Path.home())
    return (
        "import os, socket, sys\n"
        "bad = []\n"
        "mounts = [l.split()[4].encode().decode('unicode_escape') for l in open('/proc/self/mountinfo')]\n"
        f"for d in sorted(set(mounts) | {{{home!r}, '/tmp', '/dev/shm', '/dev/mqueue', '/run', '/run/lock', "
        "'/var/tmp', '/'}):\n"
        f"    if d == {WORK!r} or d == '/proc' or d.startswith('/proc/'):\n"
        "        continue\n"
        "    if os.access(d, os.W_OK): bad.append('writable ' + d)\n"
        f"if os.path.exists({str(ROOT / 'PREREGISTRATION.md')!r}): bad.append('the repository is readable')\n"
        f"for s in {HOST_SOCKETS!r}:\n"
        "    if os.path.exists(s): bad.append('reachable ' + s)\n"
        "try:\n"
        "    socket.create_connection(('127.0.0.1', 9), timeout=1); bad.append('connected')\n"
        "except OSError:\n"
        "    pass\n"
        f"if os.readlink('/proc/self/ns/ipc') == {os.readlink('/proc/self/ns/ipc')!r}: bad.append('the host IPC')\n"
        f"if os.readlink('/proc/self/ns/pid') == {os.readlink('/proc/self/ns/pid')!r}: bad.append('the host PIDs')\n"
        "if os.getppid() != 1: bad.append('its parent is not the namespace\\'s first process')\n"
        "open('ok', 'w').write('x')\n"
        "print('; '.join(bad)); sys.exit(1 if bad else 0)\n")


def sandbox_problems() -> list[str]:
    """What the sandbox must do before any response's code runs in it, each checked with harmless code:
    the registered properties (tests/test_n_grade.py checks each the same way, and more)."""
    try:
        res = run_sandboxed(probe())
        if not passes(res):
            return [f"the sandbox is not the registered one: rc {res['rc']}, {res['stdout'].strip()} "
                    f"{res['stderr'].strip()[-300:]}"]
        # a program that cancels its parent-death signal and leaves a child in a session of its own
        res = run_sandboxed("import ctypes, os, time\nctypes.CDLL(None).prctl(1, 0, 0, 0, 0)\n"
                            "if os.fork() == 0:\n    os.setsid(); time.sleep(60)\ntime.sleep(60)\n", timeout_s=2)
        if not res["timed_out"]:
            return [f"the sandbox's time limit did not stop a program: {res}"]
        # a program that floods its output: the grader keeps only the last OUTPUT_CAP bytes of it
        res = run_sandboxed("import sys\nfor _ in range(256):\n    sys.stdout.buffer.write(b'x' * 65536)\n",
                            timeout_s=5)
        if not (passes(res) and len(res["stdout"]) <= OUTPUT_CAP):
            return [f"the sandbox kept {len(res['stdout'])} characters of a flooded output, not at most {OUTPUT_CAP}"]
    except GradeError as e:
        return [f"the sandbox is not the registered one: {e}"]
    return []


# ---- a run ---------------------------------------------------------------------------
def responses(run_dir: Path) -> list[dict]:
    """Every answered request of the graded prompts in the run's records: the square's and the retries'."""
    out = []
    for rec in sorted(Path(run_dir).glob("*/*__rep*.json")):
        try:
            d = json.loads(rec.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for row in d.get("rows") or []:
            # the square's records hold "block": null and their block in "repeat"; a retry's, its block
            block = d.get("block") if d.get("block") is not None else d.get("repeat")
            out.append({"dir": rec.parent.name, "arm": d.get("arm"), "block": block,
                        "tag": row.get("tag"), "attempt": row.get("attempt"), "content": row.get("content")})
    return out


def grade(run_dir: Path, ts: dict, run=None) -> list[dict]:
    """Every response graded. GradeError from the sandbox stops the grading: nothing is graded as the
    program's failure that is the sandbox's."""
    run = run or run_sandboxed
    out = []
    for r in responses(run_dir):
        t = ts.get(r["tag"])
        if t is None:
            continue
        g = {k: r[k] for k in ("dir", "arm", "block", "tag", "attempt")}
        # the answer text graded, so that the report can tell a grade of this response from another's
        g["content_sha256"] = hashlib.sha256((r["content"] or "").encode("utf-8")).hexdigest()
        if t["kind"] == "gsm8k":
            g.update(kind="gsm8k", **gsm8k(r["content"], t["answer"]))
        else:
            nonce = secrets.token_hex(16)
            prog = program(r["content"], t, nonce)
            if prog is None:
                g.update(kind="humaneval", passed=False, why="no Python block")
            else:
                res = run(prog)
                ok = passes(res, nonce)
                why = "" if ok else ((res["stderr"].strip().splitlines() or [""])[-1][:200]
                                     or "it exited before its check returned")
                g.update(kind="humaneval", passed=ok, rc=res["rc"], timed_out=res["timed_out"], why=why,
                         program_sha256=hashlib.sha256(prog.replace(nonce, "").encode("utf-8")).hexdigest())
        out.append(g)
    return out


VERDICT = "n_grade.json"


def main(argv: list[str], tasks_of=None, verdict: str = VERDICT, prog: str = "n_grade.py") -> int:
    """The command line; analysis/s_grade.py calls it with its own tasks and verdict file."""
    if argv == ["--self-test"]:
        bad = sandbox_problems()
        print("\n".join(bad) if bad else "the sandbox holds")
        return 1 if bad else 0
    if len(argv) != 1 or argv[0].startswith("-"):
        print(f"usage: {prog} RUN_DIR | --self-test", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    if not (run_dir / "RUN_COMPLETE").exists():
        print(f"refused: {run_dir} has no RUN_COMPLETE: the grading runs after the run, never during it",
              file=sys.stderr)
        return 2
    tmp = run_dir / f".{verdict}.tmp"
    try:
        ts = (tasks_of or tasks)()
        bad = sandbox_problems()
        if bad:
            raise GradeError(bad[0])
        graded = grade(run_dir, ts)
        tmp.write_text(json.dumps({"run": run_dir.name, "sandbox": SANDBOX, "timeout_s": NP.GRADE_TIMEOUT_S,
                                   "graded": graded}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, run_dir / verdict)
    except GradeError as e:
        tmp.unlink(missing_ok=True)
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"graded {len(graded)} responses into {run_dir / verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
