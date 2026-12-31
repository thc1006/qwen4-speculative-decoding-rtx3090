"""Phase T's results: the committed texts are analysis/t_results.py's output, the README holds the sentences the
registration gives it, and the script refuses a report its sentences do not fit."""
import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import t_results as T  # noqa: E402


def doc(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


class TheTexts(unittest.TestCase):

    def test_each_text_stands_once_in_its_document(self):
        for name, block in T.texts().items():
            with self.subTest(block=name):
                self.assertEqual(doc(name.split(", ")[0]).count(block), 1)

    def test_the_script_prints_them(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "t_results.py")], cwd=ROOT, capture_output=True,
                           timeout=600, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        self.assertEqual(p.stdout, "".join(f"<!-- {n} -->\n{t}\n\n" for n, t in T.texts().items()))

    def test_the_front_page_holds_the_registered_sentences(self):
        page = " ".join(doc("README.md").split())
        for sentence in T.facts()["readme"]:
            self.assertIn(sentence, page)


class TheRefusals(unittest.TestCase):

    def refused(self, after: str, old: str, new: str, why: str):
        """The report with the first `old` after the line `after` replaced is refused with `why`."""
        rep = T.REPORT.read_text(encoding="utf-8")
        at = rep.index(old, rep.index(after))
        doctored = rep[:at] + new + rep[at + len(old):]
        with tempfile.TemporaryDirectory(prefix="qwen4-t-results-") as d:
            path = Path(d) / T.REPORT.name
            path.write_text(doctored, encoding="utf-8")
            T.facts.cache_clear()
            try:
                with mock.patch.object(T, "REPORT", path), self.assertRaises(SystemExit) as e:
                    T.facts()
                self.assertIn(why, str(e.exception))
            finally:
                T.facts.cache_clear()

    def test_another_depth(self):
        self.refused("### Thinking off, one request at a time", "- the rule gives depth 2\n",
                     "- the rule gives depth 3\n", "the rule does not give depth 2 at off")

    def test_depth_3_shown_the_other_way(self):
        self.refused("### Thinking off, one request at a time", "depth 2 was not shown not more than",
                     "depth 2 was shown not more than", "depth 2 against depth 3 at off")

    def test_a_wrong_prediction(self):
        self.refused("## Predictions", ": correct (", ": wrong (", "a prediction failed")

    def test_a_different_text(self):
        self.refused("## Texts and draft counts", "100 of 100 prompts the same, 0 differ",
                     "99 of 100 prompts the same, 1 differ", "a text or a draft count differs")

    def test_a_crash_rule_failure(self):
        self.refused("## The crash rule", "does not fail", "fails", "the crash rule")

    def test_a_known_negative_that_differs(self):
        self.refused("## ", "- holds: 0 of 800 judged pairs", "- holds: 1 of 800 judged pairs", "the known negative")

    def test_a_retried_arm_run(self):
        self.refused("## Arm-runs", "- no arm-run was retried", "- 1 arm-run was retried", "a retry")


class TheRecordRefusals(unittest.TestCase):
    """The run's own files, one of them doctored in a copy of its directory, the rest linked."""

    def refused(self, name: str, change, why: str):
        text = (T.RUN / name).read_text(encoding="utf-8")
        doctored = change(text)
        self.assertNotEqual(doctored, text)
        with tempfile.TemporaryDirectory(prefix="qwen4-t-results-") as d:
            run = Path(d) / T.RUN.name
            run.mkdir()
            for p in T.RUN.iterdir():
                if p.name != name:
                    (run / p.name).symlink_to(p)
            (run / name).write_text(doctored, encoding="utf-8")
            T.facts.cache_clear()
            try:
                with mock.patch.object(T, "RUN", run), self.assertRaises(SystemExit) as e:
                    T.facts()
                self.assertIn(why, str(e.exception))
            finally:
                T.facts.cache_clear()

    def test_a_home_directory_replaced_outside_the_unit_tests_output(self):
        self.refused("SCRUB.txt", lambda t: t.replace("word 10: 1854 replaced by /home/<user>",
                                                      "word 10: 1855 replaced by /home/<user>"),
                     "replaced outside the unit tests' output")

    def test_a_home_directory_replaced_in_the_load_pilot(self):
        with tempfile.TemporaryDirectory(prefix="qwen4-t-results-") as d:
            pilot = Path(d) / T.PILOT.rsplit("/", 1)[1]
            pilot.mkdir()
            text = (ROOT / T.PILOT / "SCRUB.txt").read_text(encoding="utf-8")
            doctored = text.replace("word 10: 0 replaced by /home/<user>", "word 10: 3 replaced by /home/<user>")
            self.assertNotEqual(doctored, text)
            (pilot / "SCRUB.txt").write_text(doctored, encoding="utf-8")
            T.facts.cache_clear()
            try:
                with mock.patch.object(T, "PILOT", str(pilot)), self.assertRaises(SystemExit) as e:
                    T.facts()
                self.assertIn("replaced outside the unit tests' output", str(e.exception))
            finally:
                T.facts.cache_clear()

    def test_the_rerun_sentence_holds_the_figures(self):
        import j_results as JRS
        self.assertIn("again two days later, on the second host", JRS.second_host_rerun())
        with mock.patch.object(T, "beside_s", lambda: Decimal("0.021")), self.assertRaises(SystemExit) as e:
            JRS.second_host_rerun()
        self.assertIn("Phase T did not agree with Phase S within 0.020", str(e.exception))

    def test_a_connection_in_the_window(self):
        self.refused("ACTIVITY.txt", lambda t: t.replace("driver's start to its end: 0", "driver's start to its end: 1"),
                     "a connection")

    def test_a_compute_process_not_of_the_run(self):
        def other(t: str) -> str:
            first, rest = t.split("\n", 1)
            sample = json.loads(first)
            sample["gpu"]["procs"].append({"pid": 1, "ours": False})
            return json.dumps(sample) + "\n" + rest
        self.refused("watch.jsonl", other, "a compute process not of the run")

    def test_no_refused_load_pilot(self):
        self.refused("unit.log", lambda t: t.replace("STOPPED: preflight: less than 24 GiB", "STOPPED: preflight: "),
                     "no refusal before the load pilot")

    def test_a_starting_connection_that_closed_before_the_start(self):
        self.refused("ACTIVITY.txt", lambda t: t.replace("stayed open until 14:14:35", "stayed open until 14:13:40"),
                     "the starting connection and the start")

    def test_no_snap_hold(self):
        self.refused("HOST_NOTES.txt", lambda t: t.replace("`snap refresh --hold=11h`", "`snap refresh`"),
                     "the snap hold")

    def test_dialogs_not_ended(self):
        self.refused("HOST_NOTES.txt",
                     lambda t: t.replace("ended those dialogs with SIGTERM", "left those dialogs open"),
                     "the clean-up between the load pilots")

    def test_a_second_load_pilot_that_did_not_pass(self):
        self.refused("HOST_NOTES.txt", lambda t: t.replace("passed preflight", "was refused at preflight"),
                     "the clean-up between the load pilots")

    def test_another_offset(self):
        self.refused("env.txt", lambda t: t.replace('"graphics_clock_offset": 0', '"graphics_clock_offset": 100'),
                     "the card's limit or offsets")

    def test_another_replacement(self):
        self.refused("SCRUB.txt", lambda t: t.replace("word 1: 0 replaced by <account>", "word 1: 2 replaced by <account>"),
                     "the scrub replaced something else")


if __name__ == "__main__":
    unittest.main()
