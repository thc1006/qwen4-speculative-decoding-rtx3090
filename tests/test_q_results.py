"""Phase Q's results in the documents against analysis/q_results.py's output, and its refusals."""
import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import q_results as QR  # noqa: E402

RUN = ROOT / "results" / "q1_20261224_162816"
REPORT = (ROOT / "analysis" / f"q_report_{RUN.name}.md").read_text(encoding="utf-8")
MORE = (ROOT / "analysis" / f"q_more_{RUN.name}.md").read_text(encoding="utf-8")


def doc(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


class TheTexts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = QR.texts(RUN)

    def test_each_part_stands_once_in_its_document(self):
        for name, block in self.t.items():
            with self.subTest(part=name):
                self.assertEqual(doc(name.split(",")[0]).count(block), 1)

    def test_the_parts_stand_where_they_belong(self):
        readme = doc("README.md")
        self.assertTrue(doc("PREREGISTRATION.md").endswith("\n\n" + self.t["PREREGISTRATION.md, the results"] + "\n"))
        section = self.t["README.md, the Phase Q section"]
        self.assertIn(section + "\n\n## The crashes\n", readme)
        self.assertLess(readme.index("\n### P: "), readme.index(section))
        self.assertLess(readme.index(section), readme.index("\n## The crashes\n"))
        self.assertIn(self.t["README.md, what it found, Phase Q"] + "\n- **MTP changed the generated text", readme)
        self.assertIn(self.t["README.md, the row of phases, Phase Q"] + "\n\n<a id=\"phase-l1\">", readme)

    def test_the_script_prints_each_text(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "q_results.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=600)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        self.assertEqual(p.stdout.decode("utf-8"), "".join(f"<!-- {k} -->\n{v}\n\n" for k, v in self.t.items()))


class TheRefusals(unittest.TestCase):
    """The words assume the verdicts, directions and shapes of the run; a report or q_more output that says
    otherwise stops the script."""

    def refused(self, why: str, *, rep: str = REPORT, more: str = MORE) -> None:
        err = io.StringIO()
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stderr(err):
            QR.texts(RUN, rep, more)
        self.assertIn(why, str(e.exception))

    def doctored(self, text: str, old: str, new: str) -> str:
        self.assertEqual(text.count(old), 1, old)
        return text.replace(old, new)

    def test_the_committed_texts_are_taken(self):
        self.assertEqual(QR.texts(RUN, REPORT, MORE), QR.texts(RUN))

    def test_a_known_negative_that_did_not_hold(self):
        self.refused("a known negative did not hold",
                     rep=self.doctored(REPORT, "KN2: 1.0006 (0.9992 to 1.0020), holds",
                                       "KN2: 1.0006 (0.9992 to 1.0020), fails"))

    def test_an_arm_shown_faster_than_the_setting(self):
        self.refused("an arm is shown more than 2 % faster",
                     rep=self.doctored(REPORT, "1.0144 against depth 2 greedy, p 0.8763, not shown",
                                       "1.0144 against depth 2 greedy, p 0.0001, more than 2 % faster"))

    def test_another_setting(self):
        self.refused("the setting changed",
                     rep=self.doctored(REPORT, "Setting: spec-mtpe-n2-u4897f07-mtp1207-t1 (depth 2 greedy stays)",
                                       "Setting: spec-mtpe-n3-u4897f07-mtp1207-t1 (depth 2 greedy stays)"))

    def test_a_prediction_missed(self):
        self.refused("not every scored prediction was correct",
                     rep=self.doctored(REPORT, "within 1.26 to 1.35: correct; more than 1 % faster: correct",
                                       "within 1.26 to 1.35: wrong; more than 1 % faster: correct"))

    def test_probabilistic_drafts_not_faster(self):
        self.refused("a D comparison is not faster",
                     rep=self.doctored(REPORT, "D2: 1.0185 (1.0056 to 1.0315), faster",
                                       "D2: 1.0185 (0.9956 to 1.0315), not shown"))

    def test_an_arm_slower_than_no_speculation_at_a_prompt(self):
        self.refused("slower than no speculation",
                     more=self.doctored(MORE, "depth 3: slower than no speculation at 0 of",
                                        "depth 3: slower than no speculation at 1 of"))

    def test_prompt_time_not_above_at_every_prompt(self):
        self.refused("not above the baseline's at every prompt",
                     more=self.doctored(MORE, "depth 3, probabilistic 100 of 100.",
                                        "depth 3, probabilistic 99 of 100."))

    def test_a_d_interval_that_stays_under_the_margin(self):
        self.refused("is not under 2 % with its interval reaching past it",
                     rep=self.doctored(REPORT, "D2: 1.0185 (1.0056 to 1.0315), faster",
                                       "D2: 1.0185 (1.0056 to 1.0199), faster"))

    def test_another_arm_past_the_margin_weighted_by_tokens(self):
        self.refused("are not the one arm past the margin",
                     more=self.doctored(MORE, "depth 3, probabilistic 0.9989.", "depth 3, probabilistic 1.0353."))

    def test_responses_that_mostly_match(self):
        self.refused("MTP's responses do not mostly differ",
                     more=self.doctored(MORE, "| depth 1 | 2 | 602.5 |", "| depth 1 | 40 | 602.5 |"))

    def test_a_hardware_slowdown_while_requests_ran(self):
        self.refused("0 matches, not one",
                     more=self.doctored(MORE, "ran: 2 (software thermal slowdown 2)",
                                        "ran: 2 (hardware thermal slowdown 2)"))

    def test_a_memory_temperature_that_was_read(self):
        with mock.patch.object(QR, "vram_runs", lambda: 15):
            self.refused("15 runs read the memory temperature")


if __name__ == "__main__":
    unittest.main()
