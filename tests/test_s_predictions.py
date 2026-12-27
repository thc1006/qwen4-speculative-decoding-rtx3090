"""Phase S's registration (analysis/s_predictions.py): the rule, the families, the schedule, and that the
registered section and the committed output are what the script prints.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import math
import re
import sys
import unittest
from collections import Counter
from functools import lru_cache
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import s_predictions as S  # noqa: E402

DECIMAL = r"(?<![\w.])\d+\.\d+(?![\w.])"


def text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def figures() -> dict:
    return S.figures()


@lru_cache(maxsize=None)
def output() -> str:
    return S.render(figures())


@lru_cache(maxsize=None)
def section() -> str:
    return S.section(figures())


class TheRule(unittest.TestCase):
    ALL = {1: True, 2: True, 3: True}

    def test_the_smaller_depth_stays_unless_the_next_is_shown_faster(self):
        self.assertEqual(S.chosen(self.ALL, {1: False, 2: False}), 1)
        self.assertEqual(S.chosen(self.ALL, {1: True, 2: False}), 2)
        self.assertEqual(S.chosen(self.ALL, {1: True, 2: True}), 3)
        self.assertEqual(S.chosen(self.ALL, {1: False, 2: True}), 1)

    def test_a_next_depth_that_is_not_eligible_takes_nothing(self):
        self.assertEqual(S.chosen({1: True, 2: True, 3: False}, {1: True, 2: True}), 2)
        self.assertEqual(S.chosen({1: True, 2: False, 3: False}, {1: True, 2: None}), 1)
        self.assertEqual(S.chosen({1: False, 2: True, 3: True}, {1: False, 2: False}), 2)
        self.assertEqual(S.chosen({1: False, 2: False, 3: False}, {1: None, 2: None}), 0)

    def test_every_case_gives_an_eligible_depth_or_none(self):
        for e in itertools.product((False, True), repeat=3):
            eligible = dict(zip((1, 2, 3), e))
            for one, two in itertools.product((None, False, True), repeat=2):
                got = S.chosen(eligible, {1: one, 2: two})
                self.assertEqual(got == 0, not any(e))
                if got:
                    self.assertTrue(eligible[got])

    def test_depth_2_is_borne_out_only_where_both_comparisons_are_judged_and_depth_3_is_not_shown_faster(self):
        self.assertEqual(S.decision(True, self.ALL, {1: True, 2: False}), {"depth": 2, "borne_out": True})
        self.assertEqual(S.decision(True, self.ALL, {1: True, 2: True}), {"depth": 3, "borne_out": False})
        self.assertEqual(S.decision(True, {1: True, 2: True, 3: False}, {1: True, 2: True}),
                         {"depth": 2, "borne_out": False})
        self.assertEqual(S.decision(True, {1: True, 2: True, 3: None}, {1: True, 2: None}, frozenset({3})),
                         {"depth": 2, "borne_out": False})
        self.assertEqual(S.decision(True, {1: None, 2: True, 3: True}, {1: None, 2: False}, frozenset({1})),
                         {"depth": 2, "borne_out": False})

    def test_a_failing_depth_is_dropped_whatever_verdicts_come_with_it(self):
        self.assertEqual(S.decision(True, self.ALL, {1: False, 2: False}, frozenset({1})),
                         {"depth": 2, "borne_out": False})
        self.assertEqual(S.decision(True, self.ALL, {1: True, 2: True}, frozenset({3})),
                         {"depth": 2, "borne_out": False})

    def test_missing_data_gives_no_decision(self):
        none = {"depth": None, "borne_out": None}
        self.assertEqual(S.decision(True, {1: None, 2: None, 3: None}, {1: None, 2: None}), none)
        self.assertEqual(S.decision(True, {1: True, 2: None, 3: True}, {1: None, 2: None}), none)
        self.assertEqual(S.decision(True, {1: True, 2: True, 3: None}, {1: True, 2: False}), none)
        self.assertEqual(S.decision(True, self.ALL, {1: None, 2: False}), none)
        self.assertEqual(S.decision(True, self.ALL, {1: True, 2: None}), none)
        for kn in (False, None):
            self.assertEqual(S.decision(kn, self.ALL, {1: True, 2: False}), none)

    def test_an_unjudged_family_result_passed_straight_through_gives_no_decision(self):
        eligible = {d: S.family_e(math.log(1.3), 0.005, 99)["eligible"] for d in S.DEPTHS}
        slower = {1: S.family_n(math.log(0.9), 0.005, 99)["shown"], 2: S.family_n(None)["shown"]}
        self.assertEqual(S.decision(True, eligible, slower), {"depth": None, "borne_out": None})
        eligible[3] = S.family_e(None)["eligible"]
        slower[2] = False
        self.assertEqual(S.decision(True, eligible, slower), {"depth": None, "borne_out": None})


class TheFamilies(unittest.TestCase):
    def test_their_levels(self):
        self.assertEqual(S.E_LEVEL, 1 - 0.05 / 12)
        self.assertEqual(S.N_LEVEL, 1 - 0.10 / 4)

    def test_shown_slower_is_the_upper_end_below_the_margin(self):
        se, df = 0.004, 99
        half = S.R.tq(1 - 0.0125, df) * se
        self.assertTrue(S.family_n(math.log(0.98) - half - 1e-6, se, df)["shown"])
        self.assertFalse(S.family_n(math.log(0.98) - half + 1e-6, se, df)["shown"])
        self.assertTrue(S.family_n(math.log(0.98) + half + 1e-6, se, df)["within"])
        self.assertFalse(S.family_n(math.log(0.98) + half - 1e-6, se, df)["within"])
        self.assertEqual(S.family_n(None), {"judged": False, "lo": None, "hi": None, "shown": None, "within": None})
        self.assertEqual(S.family_e(None), {"judged": False, "lo": None, "hi": None, "faster": None, "eligible": None})

    def test_eligible_is_the_lower_end_above_the_gain_worth_having(self):
        se, df = 0.004, 99
        half = S.R.tq(1 - 0.05 / 24, df) * se
        self.assertTrue(S.family_e(math.log(1.01) + half + 1e-6, se, df)["eligible"])
        got = S.family_e(math.log(1.01) + half - 1e-6, se, df)
        self.assertEqual((got["faster"], got["eligible"]), (True, False))


class TheSchedule(unittest.TestCase):
    def test_sixteen_arms_four_a_condition(self):
        self.assertEqual(len(set(S.ARMS)), 16)
        self.assertEqual(S.ARMS[:4], ("baseline-u4897f07-mtp1207", "spec-mtpe-n1-u4897f07-mtp1207",
                                      "spec-mtpe-n2-u4897f07-mtp1207", "spec-mtpe-n3-u4897f07-mtp1207"))
        self.assertEqual(S.ARMS[-1], "spec-mtpe-n3-u4897f07-mtp1207-c4")

    def test_every_square_is_balanced(self):
        sq = S.squares()
        for c, times in (("on", 1), ("off", 1), ("c2", 2), ("c4", 2)):
            self.assertEqual(len(sq[c]), 4 * times)
            got = S.R.balance(sq[c])
            self.assertEqual((got["positions"], got["pairs"], got["n_pairs"]), ([times], [times], 12), c)

    def test_every_sub_block_once_in_super_blocks_of_three(self):
        sch = S.schedule()
        self.assertEqual(len(sch), 24)
        self.assertEqual(Counter(x["cond"] for x in sch), Counter({"on": 4, "off": 4, "c2": 8, "c4": 8}))
        for c in S.CONDITIONS:
            self.assertEqual(sorted(x["sub"] for x in sch if x["cond"] == c), list(range(S.SUB_BLOCKS[c])))
        for s in range(8):
            here = [x["cond"] for x in sch if x["super"] == s]
            one = "on" if s % 2 == 0 else "off"
            want = [one, "c2", "c4"]
            self.assertEqual(here, want[s % 3:] + want[:s % 3], s)
        self.assertEqual(sorted({a for x in sch for a in x["arms"]}), sorted(S.ARMS))


class ThePrompts(unittest.TestCase):
    def test_a_prompt_of_phase_hs_is_refused(self):
        real = S.R.pinned
        theirs = text("bench/prompts/h_prompts.jsonl").split("\n")[0]

        def one_of_hs(rel, sha):
            raw = real(rel, sha)
            return theirs.encode("utf-8") + b"\n" + raw.split(b"\n", 1)[1]
        S.prompts.cache_clear()
        self.addCleanup(S.prompts.cache_clear)
        with mock.patch.object(S.R, "pinned", one_of_hs), self.assertRaises(S.Refused) as e:
            S.prompts()
        self.assertIn("a prompt of Phase H's", str(e.exception))


class TheScript(unittest.TestCase):
    def test_section_and_output_and_a_wrong_argument(self):
        v = figures()
        for argv, want in (([], output()), (["--section"], section())):
            out = io.StringIO()
            with mock.patch.object(S, "figures", lambda: v), contextlib.redirect_stdout(out):
                self.assertEqual(S.main(argv), 0)
            self.assertEqual(out.getvalue(), want)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(S.main(["--all"]), 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("usage", err.getvalue())


class TheProbabilities(unittest.TestCase):
    def test_family_es_prediction_is_held_to_the_computed_probabilities(self):
        v = dict(figures())
        v["prob_e"] = dict(v["prob_e"])
        v["prob_e"][(2, 0, "c4")] = 0.5
        with self.assertRaises(S.Refused) as e:
            S.predictions(v)
        self.assertIn("family E's predicted arms", str(e.exception))


class TheSection(unittest.TestCase):
    def test_the_output_file_is_what_the_script_prints(self):
        self.assertEqual(text("analysis/s_predictions_output.md"), output())

    def test_the_registration_holds_it_word_for_word(self):
        registered = text("PREREGISTRATION.md")
        self.assertEqual(registered.count(section().split("\n")[0] + "\n"), 1)
        self.assertIn(section(), registered)

    def test_every_decimal_is_one_the_output_prints(self):
        printed = set(re.findall(DECIMAL, output()))
        found = re.findall(DECIMAL, section())
        self.assertGreater(len(found), 30)
        self.assertEqual(sorted({x for x in found if x not in printed}), [])

    def test_the_predictions_stand_word_for_word(self):
        lines = S.predictions(figures())
        self.assertEqual(len(lines), 6)
        for i, line in enumerate(lines, 1):
            self.assertIn(f"\n{i}. {line}\n", section())
            self.assertIn(f"\n{i}. {line}\n", output())

    def test_no_earlier_text_or_record_names_its_seed(self):
        earlier = text("PREREGISTRATION.md").split(section().split("\n")[0] + "\n")[0]
        self.assertIn("## Phase R:", earlier)
        self.assertNotIn(str(S.SEED), earlier)


if __name__ == "__main__":
    unittest.main()
