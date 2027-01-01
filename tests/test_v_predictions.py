"""Phase V's registration (analysis/v_predictions.py): its design, its control, its predictions and that the
committed output and the section are what the script prints.
"""
from __future__ import annotations

import math
import re
import sys
import unittest
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import v_predictions as V  # noqa: E402

DECIMAL = r"(?<![\w.])\d+\.\d+(?![\w.])"


def text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def figures() -> dict:
    return V.figures()


@lru_cache(maxsize=None)
def output() -> str:
    return V.report(figures())


@lru_cache(maxsize=None)
def section() -> str:
    return V.section(figures())


class TheDesign(unittest.TestCase):
    def test_sixteen_arms_four_a_condition_and_four_names_for_the_control(self):
        self.assertEqual(len(V.ARMS), 16)
        self.assertEqual(len(V.AA_ARMS), 4)
        self.assertEqual(len(set(V.ARMS) | set(V.AA_ARMS)), 20)
        for c in V.CONDITIONS:
            names = [V.arm(d, c) for d in V.KEYS]
            self.assertEqual(sum(a in V.ARMS for a in names), 4)
        self.assertEqual(V.arm(2, "c4-off"), "spec-mtpe-n2-u4897f07-mtp1207-think0-c4")
        self.assertEqual(V.aa_arm("aa-off", 2), "baseline-u4897f07-mtp1207-aa2-think0-c4")

    def test_every_square_is_balanced(self):
        for c, rows in V.squares().items():
            names = sorted(V.arm(d, c) for d in V.KEYS)
            with self.subTest(cond=c):
                self.assertEqual(len(rows), 8)
                self.assertTrue(all(sorted(r) == names for r in rows))
                self.assertEqual(V.R.balance(rows), {"positions": [2], "pairs": [2], "n_pairs": 12})

    def test_eight_super_blocks_of_five_each_opening_with_a_control(self):
        sched = V.schedule()
        self.assertEqual(len(sched), 40)
        for s in range(8):
            here = [x for x in sched if x["super"] == s]
            with self.subTest(s=s):
                self.assertEqual(here[0]["cond"], V.AA_CONDITIONS[s % 2])
                self.assertEqual(here[0]["sub"], s // 2)
                want = list(V.CONDITIONS)
                self.assertEqual([x["cond"] for x in here[1:]], want[s % 4:] + want[:s % 4])
                self.assertEqual({x["sub"] for x in here[1:]}, {s})
        self.assertEqual(Counter((x["cond"], x["sub"]) for x in sched).most_common(1)[0][1], 1)

    def test_each_of_the_controls_names_is_first_in_two_of_its_four_sub_blocks(self):
        for c in V.AA_CONDITIONS:
            orders = V.aa_orders(c)
            with self.subTest(cond=c):
                self.assertEqual(Counter(o[0] for o in orders), {V.aa_arm(c, 1): 2, V.aa_arm(c, 2): 2})

    def test_the_prompts_are_new(self):
        tags = {t for t, _ in V.prompts()}
        self.assertEqual(len(tags), 100)
        self.assertFalse(tags & {t for t, _ in V.S.prompts()})

    def test_no_earlier_text_or_record_names_its_seed(self):
        earlier = text("PREREGISTRATION.md").split(V.HEADING + "\n")[0]
        self.assertIn("## Phase W:", earlier)
        self.assertNotIn(str(V.SEED), earlier)


class TheControl(unittest.TestCase):
    def test_it_holds_within_the_band_ends_included(self):
        lo, hi = math.log(0.99), math.log(1.01)
        for m, want in ((0.0, True), (lo, True), (hi, True), (lo - 1e-9, False), (hi + 1e-9, False), (None, None)):
            with self.subTest(m=m):
                self.assertIs(V.aa_holds(m), want)

    def test_the_decision_is_phase_ss(self):
        self.assertIs(V.decision, V.S.decision)


class TheFigures(unittest.TestCase):
    def test_what_a_repeated_response_does(self):
        lo = figures()["loops"]
        self.assertGreater(lo["requests"], 0)
        self.assertGreater(lo["share"], 0)
        self.assertLess(lo["share"], 0.1)
        self.assertLess(abs(lo["shift"]), 0.01)
        self.assertLess(lo["gap_max"], 0.01)

    def test_phase_ss_judged_run_with_every_sub_block(self):
        self.assertEqual(figures()["every"], {"c2": 2, "c4": 2})

    def test_the_floors_are_phase_ss(self):
        self.assertEqual({d: f"{x:.3f}" for d, x in figures()["floors"].items()},
                         {1: "0.341", 2: "0.256", 3: "0.191"})

    def test_the_error_rates(self):
        e = V.error_rates()
        self.assertAlmostEqual(e["condition"], 0.03125)
        self.assertAlmostEqual(e["all"], 0.125)


class TheText(unittest.TestCase):
    def test_the_output_file_is_what_the_script_prints(self):
        self.assertEqual(text("analysis/v_predictions_output.md"), output())

    def test_the_registration_holds_it_word_for_word(self):
        registered = text("PREREGISTRATION.md")
        self.assertEqual(registered.count(V.HEADING + "\n"), 1)
        self.assertIn(section(), registered)

    def test_every_decimal_is_one_the_output_prints(self):
        printed = set(re.findall(DECIMAL, output()))
        found = re.findall(DECIMAL, section())
        self.assertGreater(len(found), 30)
        self.assertEqual(sorted({x for x in found if x not in printed}), [])

    def test_the_predictions_stand_word_for_word(self):
        lines = V.predictions(figures())
        self.assertEqual(len(lines), 6)
        for i, line in enumerate(lines, 1):
            self.assertIn(f"\n{i}. {line}\n", section())
            self.assertIn(f"\n{i}. {line}\n", output())

    def test_a_wrong_argument(self):
        self.assertEqual(V.main(["--other"]), 2)


if __name__ == "__main__":
    unittest.main()
