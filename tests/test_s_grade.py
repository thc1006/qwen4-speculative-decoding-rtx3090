"""analysis/s_grade.py: Phase S's GSM8K and HumanEval prompts graded by analysis/n_grade.py's rules, checks and
sandbox. Synthetic sources; the committed record of answers and entry points is held to Phase S's prompt file
and to the pinned sources' sha256."""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import s_grade as SG  # noqa: E402

NG, S = SG.NG, SG.S
# Phase N's record and Phase S's share no tag
ANSWERS = json.loads((ROOT / SG.ANSWERS).read_text(encoding="utf-8"))


def pins() -> dict:
    spec = importlib.util.spec_from_file_location("h_prompts_sg", ROOT / "bench" / "h_prompts.py")
    hp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hp)
    return {n: hp.SOURCES[n]["sha256"] for n in NG.SOURCES}


class TheRecord(unittest.TestCase):
    def test_it_names_phase_ss_graded_prompts_ten_and_ten_from_the_pinned_sources(self):
        self.assertEqual(SG.ANSWERS, "docs/prompts/s_answers.json")
        self.assertEqual((len(ANSWERS["gsm8k"]), len(ANSWERS["humaneval"])), (10, 10))
        rows = [json.loads(x) for x in (ROOT / S.PROMPTS).read_text(encoding="utf-8").splitlines()]
        self.assertEqual({r["tag"] for r in rows if r["source"] in NG.SOURCES},
                         set(ANSWERS["gsm8k"]) | set(ANSWERS["humaneval"]))
        self.assertEqual({r["tag"] for r in rows if r["kind"] in ("math", "code")},
                         set(ANSWERS["gsm8k"]) | set(ANSWERS["humaneval"]))
        self.assertEqual(ANSWERS["sources"], pins())
        theirs = json.loads((ROOT / NG.NP.ANSWERS).read_text(encoding="utf-8"))
        self.assertFalse(set(ANSWERS["gsm8k"]) & set(theirs["gsm8k"]))
        self.assertFalse(set(ANSWERS["humaneval"]) & set(theirs["humaneval"]))


class Sources:
    """A stand-in for bench/h_prompts.py's sources: two synthetic files and their pins."""

    CACHE = Path("unused")

    def __init__(self, prompt: str, test: str):
        g = [json.dumps({"question": "q", "answer": "work\n#### 7,300"}).encode()]
        h = [json.dumps({"task_id": "HumanEval/0", "entry_point": "add", "prompt": prompt,
                         "test": test}).encode()]
        self.raw = {"gsm8k": b"\n".join(g) + b"\n", "humaneval": gzip.compress(b"\n".join(h) + b"\n")}
        self.SOURCES = {n: {"sha256": hashlib.sha256(v).hexdigest()} for n, v in self.raw.items()}
        self.rows = [{"tag": "gsm1_math", "source": "gsm8k", "source_id": 0,
                      "source_line_sha256": hashlib.sha256(g[0]).hexdigest()},
                     {"tag": "he0_code", "source": "humaneval", "source_id": 0,
                      "source_line_sha256": hashlib.sha256(h[0]).hexdigest()}]
        self.record = {"sources": {n: x["sha256"] for n, x in self.SOURCES.items()},
                       "gsm8k": {"gsm1_math": "7300"}, "humaneval": {"he0_code": "add"}}

    def source_bytes(self, name, cache, offline):
        return self.raw[name]


TASK = {"prompt": "def add(a, b):\n    \"\"\"Add.\"\"\"\n", "test": "def check(f):\n    assert f(1, 2) == 3\n"}


class TheTasks(unittest.TestCase):
    def setUp(self):
        self.src = Sources(TASK["prompt"], TASK["test"])
        d = tempfile.TemporaryDirectory(prefix="qwen4-sgrade-")
        self.addCleanup(d.cleanup)
        self.answers = Path(d.name) / "s_answers.json"
        self.asked: list = []

    def tasks(self):
        self.answers.write_text(json.dumps(self.src.record), encoding="utf-8")
        prompts = "".join(json.dumps(r) + "\n" for r in self.src.rows).encode()

        def pinned(rel, sha):
            self.asked.append((rel, sha))
            return prompts
        with mock.patch.object(NG, "h_prompts", lambda: self.src), \
                mock.patch.object(SG, "ANSWERS", str(self.answers)), mock.patch.object(S.R, "pinned", pinned):
            return SG.tasks(offline=True)

    def test_they_are_phase_ss_prompts_against_its_record(self):
        try:
            got = self.tasks()
        except Exception as e:  # noqa: BLE001 - any refusal of the synthetic sources is the failure
            self.fail(f"{type(e).__name__}: {e}")
        self.assertEqual(got, {"gsm1_math": {"kind": "gsm8k", "answer": "7300"},
                               "he0_code": {"kind": "humaneval", "entry": "add", **TASK}})
        self.assertEqual(self.asked, [(S.PROMPTS, S.PROMPTS_SHA)])

    def test_a_record_that_is_not_the_sources_is_refused_by_its_name(self):
        self.src.record["gsm8k"]["gsm1_math"] = "7301"
        with self.assertRaises(NG.GradeError) as e:
            self.tasks()
        self.assertEqual(str(e.exception), f"gsm1_math: the source's answer is not {self.answers}'s")

    def test_a_prompt_file_that_is_not_the_registered_one_is_refused(self):
        def pinned(rel, sha):
            raise S.Refused(f"{rel}: sha256 0, not {sha}")
        self.answers.write_text(json.dumps(self.src.record), encoding="utf-8")
        with mock.patch.object(NG, "h_prompts", lambda: self.src), \
                mock.patch.object(SG, "ANSWERS", str(self.answers)), mock.patch.object(S.R, "pinned", pinned):
            try:
                SG.tasks(offline=True)
            except NG.GradeError as e:
                self.assertIn(f"{S.PROMPTS}: sha256 0, not {S.PROMPTS_SHA}", str(e))
            except Exception as e:  # noqa: BLE001 - a traceback is not the refusal
                self.fail(f"{type(e).__name__}: {e}")
            else:
                self.fail("not refused")


class TheCommand(unittest.TestCase):
    """The command line is n_grade.py's, with Phase S's tasks and its own file."""

    def run_main(self, d: Path) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        ts = {"gsm118_math": {"kind": "gsm8k", "answer": "4"}}
        with mock.patch.object(SG, "tasks", lambda: ts), mock.patch.object(NG, "tasks", lambda: {}), \
                mock.patch.object(NG, "sandbox_problems", lambda: []), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            rc = SG.main([str(d)])
        return rc, out.getvalue(), err.getvalue()

    def test_a_finished_run_is_graded_into_s_grade_json(self):
        with tempfile.TemporaryDirectory(prefix="qwen4-sgrade-") as t:
            run = Path(t) / "s1_x"
            (run / "sq1").mkdir(parents=True)
            (run / "sq1" / "arm__rep3.json").write_text(json.dumps(
                {"arm": "arm", "repeat": 3, "block": None,
                 "rows": [{"tag": "gsm118_math", "attempt": 1, "content": "so it is 4"}]}))
            rc, _, err = self.run_main(run)
            self.assertEqual(rc, 2)
            self.assertIn("has no RUN_COMPLETE", err)
            self.assertEqual(os.listdir(run), ["sq1"])
            (run / "RUN_COMPLETE").write_text("x\n")
            rc, out, err = self.run_main(run)
            self.assertEqual(rc, 0, err)
            self.assertEqual(sorted(os.listdir(run)), ["RUN_COMPLETE", "s_grade.json", "sq1"])
            got = json.loads((run / "s_grade.json").read_text(encoding="utf-8"))
        self.assertEqual(got["run"], "s1_x")
        self.assertEqual([(x["tag"], x["block"], x["strict"], x["lenient"]) for x in got["graded"]],
                         [("gsm118_math", 3, True, True)])
        self.assertIn("graded 1 responses into", out)

    def test_usage_names_this_grader(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(SG.main(["a", "b"]), 2)
        self.assertEqual(err.getvalue(), "usage: s_grade.py RUN_DIR | --self-test\n")


if __name__ == "__main__":
    unittest.main()
