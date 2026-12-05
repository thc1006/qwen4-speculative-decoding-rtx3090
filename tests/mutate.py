"""Each mutation puts a defect back and requires the named test to fail.

    python3 tests/mutate.py

A test that still passes with its defect restored is decorative, and this exits
non-zero. A mutation is caught only when its test fails an assertion: a test
that errors (an exception, an import failure) has not shown that it checks the
defect, and that is reported as a problem too. Runs in a mirror of the tracked files, never in the working tree.
Before any mutation, every named test is run once on the unmutated mirror and
must pass: a test that fails clean would make its mutation read as caught.
Bytecode is not written, so a cached .pyc cannot outlive a restore.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (description, file, correct text, defect, test that must fail)
MUTATIONS = [
    ("the pinned run no longer turns the fitter off",
     "bench/retest_runner.py",
     '    COMMON_ARGS = COMMON_ARGS + ["--fit", "off"]',
     '    COMMON_ARGS = COMMON_ARGS + []',
     "tests.test_qwen4_runner.TheFitterIsOffUnlessAsked"),
    ("ram placement reads the table lazily",
     "bench/retest_runner.py",
     '    "ram": ["-ot", "per_layer_token_embd=CPU", "--lazy-mode", "off"],',
     '    "ram": ["-ot", "per_layer_token_embd=CPU", "--lazy-mode", "on"],',
     "tests.test_qwen4_runner.TheEngramPlacementIsAChoiceThatFailsClosed"),
    ("an unknown engram placement is accepted",
     "bench/retest_runner.py",
     'ENGRAM = _env_choice("BENCH_ENGRAM", "none", ("none", "ram", "lazy", "copy"))',
     'ENGRAM = os.environ.get("BENCH_ENGRAM", "none") if os.environ.get("BENCH_ENGRAM") in ("none", "ram", "lazy", "copy", None) else "none"',
     "tests.test_qwen4_runner.TheEngramPlacementIsAChoiceThatFailsClosed"),
    ("copy placement maps the table",
     "bench/retest_runner.py",
     '    "copy": ["-ot", "per_layer_token_embd=CPU", "--load-mode", "none", "--lazy-mode", "off"],',
     '    "copy": ["-ot", "per_layer_token_embd=CPU", "--lazy-mode", "off"],',
     "tests.test_qwen4_runner.TheEngramPlacementIsAChoiceThatFailsClosed"),
    ("the second baseline speculates",
     "bench/retest_runner.py",
     '    "baseline-b":           [],',
     '    "baseline-b":           _mtpe(1),',
     "tests.test_qwen4_runner.TheSecondBaselineIsTheFirst"),
    ("logprobs are sent whatever the switch says",
     "bench/retest_runner.py",
     "    if LOGPROBS:\n        body[\"logprobs\"] = True\n",
     "    body[\"logprobs\"] = True\n",
     "tests.test_qwen4_runner.TheRequestFieldsAreChoices"),
    ("cache_prompt off sends true",
     "bench/retest_runner.py",
     '        body["cache_prompt"] = CACHE_PROMPT == "on"',
     '        body["cache_prompt"] = CACHE_PROMPT != "default"',
     "tests.test_qwen4_runner.TheRequestFieldsAreChoices"),
    ("mtbench40 takes the highest ids",
     "bench/retest_runner.py",
     '        for q in sorted((q for q in qs if q["category"] == c), key=lambda q: q["question_id"])[:5]:',
     '        for q in sorted((q for q in qs if q["category"] == c), key=lambda q: -q["question_id"])[:5]:',
     "tests.test_qwen4_runner.MtBench40IsFiveFirstTurnsPerCategory"),
    ("mtbench40 sends the second turn",
     "bench/retest_runner.py",
     '            out.append((f"mt{q[\'question_id\']}_{c}", "You are a helpful assistant.", q["turns"][0]))',
     '            out.append((f"mt{q[\'question_id\']}_{c}", "You are a helpful assistant.", q["turns"][-1]))',
     "tests.test_qwen4_runner.MtBench40IsFiveFirstTurnsPerCategory"),
    ("the extra flags never reach the server",
     "bench/retest_runner.py",
     "COMMON_ARGS = COMMON_ARGS + SERVER_EXTRA\n",
     "COMMON_ARGS = COMMON_ARGS\n",
     "tests.test_qwen4_runner.EveryArmGetsTheSameExtraFlags"),
    ("a log level keeps -v as well",
     "bench/retest_runner.py",
     'LOG_ARGS = ["-lv", _LV] if _LV else ["-v"]',
     'LOG_ARGS = ["-v", "-lv", _LV] if _LV else ["-v"]',
     "tests.test_qwen4_runner.LogVerbosityIsAChoice"),
    ("a level below trace is accepted",
     "bench/retest_runner.py",
     'if _LV and _LV != "4":',
     'if _LV and _LV not in ("3", "4"):',
     "tests.test_qwen4_runner.LogVerbosityIsAChoice"),
    ("extra flags split on spaces only",
     "bench/retest_runner.py",
     'SERVER_EXTRA = shlex.split(os.environ.get("BENCH_SERVER_EXTRA", ""))',
     'SERVER_EXTRA = os.environ.get("BENCH_SERVER_EXTRA", "").split()',
     "tests.test_qwen4_runner.EveryArmGetsTheSameExtraFlags"),
    ("a flag the runner owns is let through",
     "bench/retest_runner.py",
     "if _clash:\n",
     "if False:\n",
     "tests.test_qwen4_runner.EveryArmGetsTheSameExtraFlags"),
    ("extra flags go before the placement flags",
     "bench/retest_runner.py",
     "COMMON_ARGS = COMMON_ARGS + SERVER_EXTRA\n",
     "COMMON_ARGS = COMMON_ARGS[:len(COMMON_ARGS) - len(ENGRAM_ARGS)] + SERVER_EXTRA + ENGRAM_ARGS\n",
     "tests.test_qwen4_runner.EveryArmGetsTheSameExtraFlags"),
    ("mtbench40 orders its categories alphabetically",
     "bench/retest_runner.py",
     "    for c in cats:\n        for q in sorted(",
     "    for c in sorted(cats):\n        for q in sorted(",
     "tests.test_qwen4_runner.MtBench40IsFiveFirstTurnsPerCategory"),
    ("the manifest drops the request options",
     "bench/retest_runner.py",
     '            "server_extra": SERVER_EXTRA, "log_args": LOG_ARGS, "pin_slots": PIN_SLOTS}',
     '            "server_extra": SERVER_EXTRA}',
     "tests.test_qwen4_runner.TheManifestRecordsTheRequestOptions"),
    ("tokens are an empty list without logprobs",
     "bench/retest_runner.py",
     '        "tokens": [x.get("id") for x in lp] if LOGPROBS else None,',
     '        "tokens": [x.get("id") for x in lp],',
     "tests.test_qwen4_runner.TheManifestRecordsTheRequestOptions"),
    ("one slot is never pinned",
     "bench/retest_runner.py",
     '    elif PIN_SLOTS:\n',
     '    elif False:\n',
     "tests.test_qwen4_runner.OneSlotIsAChoice"),
    ("a startup failure loses its server pid",
     "bench/retest_runner.py",
     '            return {"arm": arm, "repeat": rep, "ready_s": None, "server_pid": proc.pid,',
     '            return {"arm": arm, "repeat": rep, "ready_s": None,',
     "tests.test_qwen4_runner.EveryArmRunRecordNamesItsServer"),
    ("a warm-up failure loses its server pid",
     "bench/retest_runner.py",
     '            return {"arm": arm, "repeat": rep, "ready_s": ready_s, "server_pid": proc.pid,',
     '            return {"arm": arm, "repeat": rep, "ready_s": ready_s,',
     "tests.test_qwen4_runner.EveryArmRunRecordNamesItsServer"),
    ("the placement flags never reach the server",
     "bench/retest_runner.py",
     "COMMON_ARGS = COMMON_ARGS + ENGRAM_ARGS\n",
     "COMMON_ARGS = COMMON_ARGS\n",
     "tests.test_qwen4_runner.TheEngramPlacementIsAChoiceThatFailsClosed"),
    ("an embedded-MTP arm loads a separate drafter",
     "bench/retest_runner.py",
     '    return ["--spec-draft-n-max", str(nmax), "--spec-draft-n-min", str(nmin),\n'
     '            "--spec-type", "draft-mtp"]',
     '    return ["-md", "{MTP}", "--spec-draft-n-max", str(nmax), "--spec-draft-n-min", str(nmin),\n'
     '            "--spec-type", "draft-mtp"]',
     "tests.test_qwen4_runner.TheEmbeddedMtpArmsLoadNoDrafter"),
    ("the embedded-MTP arms follow the legacy spelling",
     "bench/retest_runner.py",
     '    return ["--spec-draft-n-max", str(nmax), "--spec-draft-n-min", str(nmin),\n',
     '    return [_NMAX, str(nmax), _NMIN, str(nmin),\n',
     "tests.test_qwen4_runner.TheEmbeddedMtpArmsLoadNoDrafter"),
    ("a missing split is hashed as if absent",
     "bench/retest_runner.py",
     "    missing = [f for f in files if not os.path.isfile(f)]\n    if missing:\n",
     "    missing = [f for f in files if not os.path.isfile(f)]\n    if False:\n",
     "tests.test_qwen4_runner.EverySplitOfTheTargetIsHashed"),
    ("only the first split is listed",
     "bench/retest_runner.py",
     '    files = [f"{stem}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]',
     '    files = [f"{stem}-{i:05d}-of-{n:05d}.gguf" for i in range(1, 2)]',
     "tests.test_qwen4_runner.EverySplitOfTheTargetIsHashed"),
    ("the manifest records only the first split",
     "bench/retest_runner.py",
     '        "target_files": TARGET_FILES_AT_START,\n',
     '',
     "tests.test_qwen4_runner.EverySplitOfTheTargetIsHashed"),
    ("the end-of-run check compares only the first split",
     "bench/retest_runner.py",
     '             "target_files": files_after,\n',
     '',
     "tests.test_qwen4_runner.EverySplitOfTheTargetIsHashed"),
    ("a comment stands in for the code that lists the splits",
     "bench/retest_runner.py",
     '    TARGET_FILES_AT_START = [{"path": f, "sha256": sha256(f)} for f in target_files(TARGET)]\n',
     '    # TARGET_FILES_AT_START = [{"path": f, "sha256": sha256(f)} for f in target_files(TARGET)]\n'
     '    TARGET_FILES_AT_START = [{"path": TARGET, "sha256": sha256(TARGET)}]\n',
     "tests.test_qwen4_runner.EverySplitOfTheTargetIsHashed"),
    ("the end-of-run comparison skips the split list",
     "bench/retest_runner.py",
     "        if before == v:\n            continue\n",
     "        if before == v or k == \"target_files\":\n            continue\n",
     "tests.test_qwen4_runner.AChangedSplitIsNamed"),
    ("target_sha256 records the last split",
     "bench/retest_runner.py",
     '"target_sha256": TARGET_FILES_AT_START[0]["sha256"],',
     '"target_sha256": TARGET_FILES_AT_START[-1]["sha256"],',
     "tests.test_qwen4_runner.EverySplitOfTheTargetIsHashed"),
    ("a split missing at the end exits instead of being recorded",
     "bench/retest_runner.py",
     "    except SystemExit as e:\n        return [{\"error\": str(e)}]\n",
     "    except ValueError as e:\n        return [{\"error\": str(e)}]\n",
     "tests.test_qwen4_runner.EverySplitOfTheTargetIsHashed"),
]


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    return [p for p in out.split("\0") if p]


def mirror(dst: Path) -> None:
    for rel in tracked():
        src = ROOT / rel
        if not src.is_file():
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / rel)


def run(test: str, cwd: Path) -> str:
    """'ok', 'failed' (an assertion failed, nothing errored) or 'errored'."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-m", "unittest", "-q", test], cwd=cwd,
                       env=env, capture_output=True, text=True, timeout=600)
    tail = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ""
    if p.returncode == 0 and tail.startswith("OK"):
        return "ok"
    if "errors=" in tail or p.returncode != 1 or not tail.startswith("FAILED"):
        return "errored"
    return "failed"


def main() -> int:
    bad = 0
    with tempfile.TemporaryDirectory(prefix="mutate-") as d:
        m = Path(d)
        mirror(m)
        for test in sorted({t for *_, t in MUTATIONS}):
            if run(test, m) != "ok":
                print(f"CONTROL FAILED {test}: it does not pass on the unmutated tree")
                bad += 1
        if bad:
            return 1
        for desc, rel, good, defect, test in MUTATIONS:
            p = m / rel
            src = p.read_text(encoding="utf-8")
            n = src.count(good)
            if n != 1:
                print(f"ANCHOR {desc}: correct text found {n} times in {rel}")
                bad += 1
                continue
            p.write_text(src.replace(good, defect), encoding="utf-8")
            try:
                got = run(test, m)
            finally:
                p.write_text(src, encoding="utf-8")
            if got == "ok":
                print(f"SURVIVED {desc}")
                bad += 1
            elif got == "errored":
                print(f"ERRORED  {desc}: the test raised instead of failing an assertion")
                bad += 1
            else:
                print(f"caught   {desc}")
    print(f"{len(MUTATIONS)} mutations, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
