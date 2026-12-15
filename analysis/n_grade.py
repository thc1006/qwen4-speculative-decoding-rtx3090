"""Phase N's grading of the GSM8K and HumanEval responses (bench/N_HARNESS.md, item 5).

    python3 analysis/n_grade.py RUN_DIR > analysis/n_grade_<run>.json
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

The sandbox. A HumanEval program runs one at a time in

    unshare -r -n -m -p -f --kill-child --mount-proc sh -c <the script below>

with the program on the interpreter's standard input (`python3 -I -`), since no
file outside the sandbox can be read. The script, as the namespace's first
process: mounts a writable tmpfs of 64 MiB on WORK (`/mnt`, which exists before
`/tmp` is covered); remounts `/` read-only (a bind remount); covers `$HOME`,
`/tmp`, `/dev/shm` and `/run/user/<uid>` each with a read-only empty tmpfs, and
the repository's path too if it still exists after that; changes to WORK; and
execs `prlimit` with 2 GiB of address space, 64 processes and 16 MiB a file
written, which execs the interpreter, so the limits are set inside the
namespace and the interpreter is the namespace's first process. A step of the
script that fails stops it with status 97, which is not a pass: nothing runs in
a sandbox that is not the registered one. At GRADE_TIMEOUT_S seconds `unshare`
is killed, `--kill-child` kills the namespace's first process, and every
process in a PID namespace dies with its first. A program passes when it exits
with 0 within that time.

Python 3 standard library only.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import re
import shlex
import signal
import subprocess
import sys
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


def tasks_from(raw: dict, rec: dict, rows: list[dict], pins: dict) -> dict:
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
                raise GradeError(f"{row['tag']}: the source's answer is not {NP.ANSWERS}'s")
            out[row["tag"]] = {"kind": "gsm8k", "answer": answer}
        else:
            if rec["humaneval"].get(row["tag"]) != d["entry_point"]:
                raise GradeError(f"{row['tag']}: the source's entry point is not {NP.ANSWERS}'s")
            out[row["tag"]] = {"kind": "humaneval", "entry": d["entry_point"], "prompt": d["prompt"],
                               "test": d["test"]}
    want = set(rec["gsm8k"]) | set(rec["humaneval"])
    if set(out) != want:
        raise GradeError(f"the prompt file's graded prompts are not {NP.ANSWERS}'s: {sorted(set(out) ^ want)}")
    return out


# ---- the rules -----------------------------------------------------------------------
def gsm8k(content: str | None, answer: str) -> dict:
    """The two mechanical readings of an answer text; a response without answer text fails both."""
    text = content or ""
    return {"strict": NP.gsm8k_strict(text, answer), "lenient": NP.gsm8k_lenient(text, answer),
            "tail": text[-200:]}


def program(content: str | None, task: dict) -> str | None:
    """The program a HumanEval response is graded on: the code `humaneval_code` gives, the task's test,
    and a call of its `check` on the entry point; None when the response has no Python block."""
    code = NP.humaneval_code(content or "", task["entry"], task["prompt"])
    if code is None:
        return None
    return code + "\n" + task["test"] + "\n" + f"check({task['entry']})\n"


# ---- the sandbox ---------------------------------------------------------------------
def sandbox_script(repo: Path = ROOT) -> str:
    """The namespace's first process, as the module's docstring says; a failing step exits SETUP_FAILED."""
    home = os.environ.get("HOME") or str(Path.home())
    covered = [home, "/tmp", "/dev/shm", f"/run/user/{os.getuid()}"]
    q = shlex.quote
    steps = [f"mount -t tmpfs -o size={NP.SANDBOX_WORK_MIB}m,mode=0700 tmpfs {q(WORK)}",
             "mount -o remount,bind,ro /"]
    for d in covered:
        # a path that does not exist on this host has nothing to cover
        steps.append(f"if [ -d {q(d)} ]; then mount -t tmpfs -o ro,size=4k,mode=0555 tmpfs {q(d)}; fi")
    steps.append(f"if [ -e {q(str(repo))} ]; then mount -t tmpfs -o ro,size=4k,mode=0555 tmpfs {q(str(repo))}; fi")
    steps.append(f"cd {q(WORK)}")
    body = " || exit {0}\n".format(SETUP_FAILED).join(steps) + f" || exit {SETUP_FAILED}\n"
    return (body + f"exec prlimit --as={AS_BYTES} --nproc={NP.RLIMIT_NPROC} --fsize={FSIZE_BYTES} -- "
            f"python3 -I - || exit {SETUP_FAILED}\n")


def sandbox_argv(repo: Path = ROOT) -> list[str]:
    return [*NP.SANDBOX.split(), "sh", "-c", sandbox_script(repo)]


def run_sandboxed(code: str, timeout_s: float = NP.GRADE_TIMEOUT_S, repo: Path = ROOT) -> dict:
    """Run `code` in the sandbox: {"rc", "timed_out", "seconds", "stdout", "stderr"}. At the timeout
    `unshare` is killed, and with it the namespace's first process and every process in the namespace."""
    t0 = time.monotonic()
    p = subprocess.Popen(sandbox_argv(repo), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         start_new_session=True, env={"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/"),
                                                      "LANG": "C.UTF-8"})
    timed_out = False
    try:
        out, err = p.communicate(code.encode("utf-8"), timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        p.send_signal(signal.SIGKILL)
        try:
            out, err = p.communicate(timeout=10)
        except subprocess.TimeoutExpired:      # a pipe held open: the result is the timeout's all the same
            out, err = b"", b""
    return {"rc": p.returncode, "timed_out": timed_out, "seconds": round(time.monotonic() - t0, 3),
            "stdout": out.decode("utf-8", "replace")[-2000:], "stderr": err.decode("utf-8", "replace")[-2000:]}


def passes(res: dict) -> bool:
    """It passes when it exits with 0 within the time limit."""
    return res["rc"] == 0 and not res["timed_out"]


def sandbox_problems() -> list[str]:
    """What the sandbox must do before any response's code runs in it, each checked with harmless code:
    the registered properties (tests/test_n_grade.py checks each the same way, and more)."""
    home = os.environ.get("HOME") or str(Path.home())
    probe = (
        "import os, socket, sys\n"
        "bad = []\n"
        f"for d in ({home!r}, '/tmp', '/dev/shm'):\n"
        "    try:\n"
        "        open(os.path.join(d, 'n_grade_probe'), 'w').close(); bad.append('wrote to ' + d)\n"
        "    except OSError:\n"
        "        pass\n"
        f"if os.path.exists({str(ROOT / 'PREREGISTRATION.md')!r}): bad.append('the repository is readable')\n"
        "open('ok', 'w').write('x')\n"
        "try:\n"
        "    socket.create_connection(('127.0.0.1', 9), timeout=1); bad.append('connected')\n"
        "except OSError:\n"
        "    pass\n"
        "if os.getpid() != 1: bad.append('not the namespace\\'s first process')\n"
        "print('; '.join(bad)); sys.exit(1 if bad else 0)\n")
    res = run_sandboxed(probe)
    if passes(res):
        return []
    return [f"the sandbox is not the registered one: rc {res['rc']}, {res['stdout'].strip()} "
            f"{res['stderr'].strip()[-300:]}"]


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
            out.append({"dir": rec.parent.name, "arm": d.get("arm"), "block": d.get("block", d.get("repeat")),
                        "tag": row.get("tag"), "attempt": row.get("attempt"), "content": row.get("content")})
    return out


def grade(run_dir: Path, ts: dict, run=run_sandboxed) -> list[dict]:
    out = []
    for r in responses(run_dir):
        t = ts.get(r["tag"])
        if t is None:
            continue
        g = {k: r[k] for k in ("dir", "arm", "block", "tag", "attempt")}
        if t["kind"] == "gsm8k":
            g.update(kind="gsm8k", **gsm8k(r["content"], t["answer"]))
        else:
            prog = program(r["content"], t)
            if prog is None:
                g.update(kind="humaneval", passed=False, why="no Python block")
            else:
                res = run(prog)
                g.update(kind="humaneval", passed=passes(res), rc=res["rc"], timed_out=res["timed_out"],
                         why="" if passes(res) else (res["stderr"].strip().splitlines() or ["?"])[-1][:200],
                         program_sha256=hashlib.sha256(prog.encode("utf-8")).hexdigest())
        out.append(g)
    return out


def main(argv: list[str]) -> int:
    if argv == ["--self-test"]:
        bad = sandbox_problems()
        print("\n".join(bad) if bad else "the sandbox holds")
        return 1 if bad else 0
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: n_grade.py RUN_DIR | --self-test", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    try:
        ts = tasks()
        bad = sandbox_problems()
        if bad:
            raise GradeError(bad[0])
    except GradeError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if not (run_dir / "RUN_COMPLETE").exists():
        print(f"refused: {run_dir} has no RUN_COMPLETE: the grading runs after the run, never during it",
              file=sys.stderr)
        return 2
    json.dump({"run": run_dir.name, "sandbox": NP.SANDBOX, "timeout_s": NP.GRADE_TIMEOUT_S,
               "graded": grade(run_dir, ts)}, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
