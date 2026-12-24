"""analysis/q_report.py's rules both ways on synthetic arm-runs: the estimator against an
independent computation, KN1's narrow gate and its real failure, KN2's closed interval, KN3 as no
gate, Holm with m fixed and p = 1 for a comparison not judged, the margin of 1/0.98, the setting
rule with arm 4 not judged, and the fallback's m = 3."""
from __future__ import annotations

import importlib.util
import json
import math
import random
import re
import statistics as st
import sys
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("q_report_t", ROOT / "analysis" / "q_report.py")
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)  # type: ignore[union-attr]

GAINS = {1: 1.0, 2: 1.0, 3: 1.30, 4: 1.40, 5: 1.38, 6: 1.41, 7: 1.40, 8: 1.40}


def make(blocks=8, prompts=100, gains=None, sd=0.01, seed=7):
    gains = {**GAINS, **(gains or {})}
    rng = random.Random(seed)
    base = {f"p{i:03d}": 100 + i for i in range(prompts)}
    tab = {}
    for n, arm in R.ARM.items():
        for b in range(blocks):
            for t, r0 in base.items():
                rate = r0 * gains[n] * math.exp(rng.gauss(0, sd))
                tab[(arm, b, t)] = {"tag": t, "predicted_n": 500, "predicted_ms": 500 / rate * 1000,
                                    "finish_reason": "length", "content": f"{arm}/{t}", "reasoning_content": "",
                                    "attempt": 1, "server_instance": 1, "kn1_excluded": False}
    return tab, sorted(base)


def independent(tab, a, b, units, blocks):
    per = {t: [math.log(tab[(a, x, t)]["predicted_n"] / tab[(a, x, t)]["predicted_ms"])
               - math.log(tab[(b, x, t)]["predicted_n"] / tab[(b, x, t)]["predicted_ms"]) for x in range(blocks)]
           for t in units}
    pp = [st.mean(v) for v in per.values()]
    pb = [st.mean(per[t][x] for t in units) for x in range(blocks)]
    se = math.sqrt(st.variance(pp) / len(pp) + st.variance(pb) / len(pb))
    return st.mean(pp), se


class TheEstimator(unittest.TestCase):

    def test_against_an_independent_computation(self):
        tab, units = make()
        e = R.estimate(tab, R.ARM[4], R.ARM[1], set(), 0.99, 8, units)
        m, se = independent(tab, R.ARM[4], R.ARM[1], units, 8)
        self.assertAlmostEqual(e["m"], m, places=12)
        self.assertAlmostEqual(e["se"], se, places=12)
        self.assertTrue(e["judged"])

    def test_the_32_token_rule_leaves_a_prompt_out_of_every_comparison(self):
        tab, units = make()
        tab[(R.ARM[6], 3, units[5])]["predicted_n"] = 31
        self.assertEqual(R.left_out(tab), {units[5]})
        tab[(R.ARM[8], 3, units[6])]["predicted_n"] = 31   # arm 8 is not in the rule
        self.assertEqual(R.left_out(tab), {units[5]})

    def test_a_prompt_needs_5_of_8_blocks_and_4_of_6(self):
        self.assertEqual((R.min_blocks(8), R.min_blocks(6)), (5, 4))


class TheGates(unittest.TestCase):

    def test_clean(self):
        tab, units = make()
        f = R.families(tab, 8, units=units)
        self.assertFalse(f["withheld"])
        self.assertEqual(f["setting"]["decision"], R.ARM[4])
        self.assertTrue(all(e["eligible"] for e in f["G"].values()))

    def test_an_arm_kn1_cannot_judge_withholds_only_itself(self):
        tab, units = make()
        for t in units[:11]:
            for b in range(4, 8):
                tab[(R.ARM[5], b, t)]["kn1_excluded"] = True
        f = R.families(tab, 8, units=units)
        self.assertEqual(f["KN1"]["not_judged_arms"], [R.ARM[5]])
        self.assertFalse(f["withheld"])
        self.assertFalse(f["G"][R.ARM[5]]["judged"])
        self.assertTrue(f["G"][R.ARM[3]]["judged"])
        self.assertEqual(f["R"]["R2"]["p"], 1.0)
        self.assertEqual(f["R_m"], 4)

    def test_a_real_kn1_failure_withholds_everything(self):
        tab, units = make()
        for t in units[:20]:
            tab[(R.ARM[6], 0, t)]["content"] = "other"
        f = R.families(tab, 8, units=units)
        self.assertTrue(f["KN1"]["failed"])
        self.assertTrue(f["withheld"])
        self.assertEqual(f["G"], {})
        self.assertEqual(f["setting"]["decision"], "none")

    def test_kn1_reads_the_runners_record_of_the_rule_alone(self):
        # the runner numbers an arm-run's first server 1: its requests enter KN1 by their record, whatever
        # their instance; a row without the record enters nothing
        tab, units = make()
        f = R.families(tab, 8, units=units)
        self.assertEqual((f["KN1"]["pairs"], f["KN1"]["not_judged_arms"]), (700, []))
        for b in range(8):
            for t in units:
                tab[(R.ARM[4], b, t)]["server_instance"] = 2
        self.assertEqual(R.families(tab, 8, units=units)["KN1"]["pairs"], 700)
        for t in units[:11]:
            for b in range(4, 8):
                del tab[(R.ARM[3], b, t)]["kn1_excluded"]
        f = R.families(tab, 8, units=units)
        self.assertEqual(f["KN1"]["not_judged_arms"], [R.ARM[3]])
        self.assertEqual(f["KN1"]["per_arm"][R.ARM[3]]["not_judged_prompts"], 11)

    def test_kn1_judges_every_arm_of_the_design(self):
        # an arm with no counted request is not judged, not silently left out
        tab, units = make()
        for k in [k for k in tab if k[0] == R.ARM[5]]:
            del tab[k]
        f = R.families(tab, 8, units=units)
        self.assertIn(R.ARM[5], f["KN1"]["not_judged_arms"])
        self.assertEqual(f["KN1"]["per_arm"][R.ARM[5]]["not_judged_prompts"], len(units))
        self.assertFalse(f["G"][R.ARM[5]]["judged"])
        # the fallback's design has no arms 7 and 8, whatever the table holds
        f = R.families(tab, 8, units=units, fallback=True)
        self.assertNotIn(R.ARM[7], f["KN1"]["per_arm"])
        self.assertNotIn(R.ARM[8], f["KN1"]["per_arm"])

    def test_kn1_at_one_per_cent_holds(self):
        tab, units = make()
        # 7 of 700 pairs (arms 1 to 7), all in one arm: the pooled 1 % holds; an eighth fails it
        for t in units[:7]:
            tab[(R.ARM[6], 0, t)]["content"] = "other"
        f = R.families(tab, 8, units=units)
        self.assertEqual((f["KN1"]["differ"], f["KN1"]["pairs"]), (7, 700))
        self.assertFalse(f["KN1"]["failed"])
        self.assertEqual(f["KN1"]["per_arm"][R.ARM[6]]["differ"], 7)
        tab[(R.ARM[6], 0, units[7])]["content"] = "other"
        self.assertTrue(R.families(tab, 8, units=units)["KN1"]["failed"])

    def test_a_kn2_failure_withholds_everything(self):
        tab, units = make(gains={2: 1.05})
        f = R.families(tab, 8, units=units)
        self.assertFalse(f["KN2"]["holds"])
        self.assertTrue(f["withheld"])

    def test_arm_1_or_2_not_judged_withholds_everything(self):
        tab, units = make()
        for t in units[:11]:
            for b in range(4, 8):
                tab[(R.ARM[2], b, t)]["kn1_excluded"] = True
        f = R.families(tab, 8, units=units)
        self.assertTrue(f["withheld"])
        self.assertIn("KN2 not judged", f["setting"]["why"])

    def test_the_interval_is_closed(self):
        self.assertTrue(R.contains_one(1.0, 1.1))
        self.assertTrue(R.contains_one(0.9, 1.0))
        self.assertFalse(R.contains_one(1.000001, 1.1))

    def test_kn3_is_no_gate(self):
        tab, units = make()
        f = R.families(tab, 8, units=units, n_texts={t: "x" for t in units})
        self.assertEqual(f["KN3"]["status"], "fails")
        self.assertFalse(f["withheld"])
        good = {t: R.text_of(tab[(R.ARM[8], 0, t)]) for t in units}
        self.assertEqual(R.families(tab, 8, units=units, n_texts=good)["KN3"]["status"], "holds")

    def test_a_crashing_arm_withholds_only_itself(self):
        tab, units = make()
        f = R.families(tab, 8, units=units, failing={R.ARM[7]})
        self.assertFalse(f["G"][R.ARM[7]]["judged"])
        self.assertEqual(f["R"]["R4"]["p"], 1.0)
        self.assertFalse(f["withheld"])


class TheFamilyR(unittest.TestCase):

    def test_holm_with_m_fixed(self):
        ps = {"R1": 0.006, "R2": 0.007, "R3": 0.5, "R4": 1.0}
        self.assertEqual(R.holm(ps, 0.025, 4), {"R1": True, "R2": True, "R3": False, "R4": False})
        # a comparison not judged (p 1) stays in m: 0.007 at the first step needs 0.025/4
        ps = {"R1": 0.007, "R2": 0.9, "R3": 0.9, "R4": 1.0}
        self.assertFalse(R.holm(ps, 0.025, 4)["R1"])

    def test_holm_stops_at_the_first_not_rejected(self):
        ps = {"R1": 0.02, "R2": 0.001, "R3": 0.0105, "R4": 0.0124}
        self.assertEqual(R.holm(ps, 0.025, 4), {"R1": False, "R2": True, "R3": False, "R4": False})

    def test_the_margin_and_the_one_sided_p(self):
        e = {"judged": True, "m": math.log(1.0202), "se": 0.001, "df": 50}
        self.assertGreater(R.p_margin(e), 0.5)
        e = {"judged": True, "m": math.log(1.03), "se": 0.003, "df": 50}
        t = (math.log(1.03) - math.log(1 / 0.98)) / 0.003
        self.assertAlmostEqual(R.p_margin(e), 1 - R.A.t_cdf(t, 50), places=12)
        self.assertLess(R.p_margin(e), 0.025)
        self.assertEqual(R.p_margin({"judged": False}), 1.0)

    def test_the_fallback(self):
        tab, units = make()
        f = R.families(tab, 8, units=units, fallback=True)
        self.assertEqual(f["R_m"], 3)
        self.assertEqual(sorted(f["R"]), ["R1", "R2", "R3"])
        self.assertEqual(sorted(f["D"]), ["D1"])
        self.assertEqual(f["D"]["D1"]["level"], 0.95)
        self.assertNotIn(R.ARM[7], f["G"])

    def test_an_alternative_shown_faster_becomes_the_setting(self):
        tab, units = make(gains={6: 1.55})
        f = R.families(tab, 8, units=units)
        self.assertTrue(f["R"]["R3"]["shown_more_than_2_pct_faster"])
        self.assertEqual(f["setting"]["decision"], R.ARM[6])


class TheSetting(unittest.TestCase):

    def fam(self, g4=True, el4=True, passed=None, el_alt=True):
        g = {R.ARM[n]: {"judged": True, "eligible": el_alt, "m": 0.2 + n / 100} for n in (3, 5, 6, 7)}
        g[R.ARM[4]] = {"judged": g4, "eligible": el4, "m": 0.3}
        r = {lab: {"arm": R.ARM[n], "shown_more_than_2_pct_faster": lab in (passed or [])}
             for lab, n in R.R_ALTS.items()}
        return {"G": g, "R": r}

    def test_arm_4_not_judged_decides_nothing(self):
        s = R.setting(self.fam(g4=False, passed=["R3"]), True)
        self.assertEqual(s["decision"], "none")
        self.assertTrue(s["why"].startswith("G2 (depth 2 greedy against no speculation) is not judged"), s["why"])
        self.assertEqual(R.setting(self.fam(), False)["decision"], "none")

    def test_no_speculation_only_when_every_comparison_of_g_is_judged(self):
        f = self.fam(el4=False, el_alt=False)
        f["G"][R.ARM[7]] = {"judged": False}
        s = R.setting(f, True)
        self.assertEqual(s["decision"], "none")
        self.assertIn("a comparison of G is not judged", s["why"])
        # an eligible arm is still chosen with another not judged
        f = self.fam(el4=False)
        f["G"][R.ARM[7]] = {"judged": False}
        self.assertEqual(R.setting(f, True)["decision"], R.ARM[6])

    def test_the_rule(self):
        self.assertEqual(R.setting(self.fam(), True)["decision"], R.ARM[4])
        self.assertEqual(R.setting(self.fam(passed=["R1", "R3"]), True)["decision"], R.ARM[6])
        self.assertEqual(R.setting(self.fam(passed=["R3"], el_alt=False), True)["decision"], R.ARM[4])
        self.assertEqual(R.setting(self.fam(el4=False), True)["decision"], R.ARM[7])
        self.assertEqual(R.setting(self.fam(el4=False, el_alt=False), True)["decision"], "no speculation")

    def test_eligibility(self):
        self.assertTrue(R.eligible({"judged": True, "lo": math.log(1.0105)}))
        self.assertFalse(R.eligible({"judged": True, "lo": math.log(1.0095)}))
        self.assertFalse(R.eligible({"judged": False, "lo": math.log(1.2)}))

    def test_the_report_prints(self):
        tab, units = make()
        out = R.report(R.families(tab, 8, units=units))
        self.assertIn("Setting: " + R.ARM[4], out)



# --------------------------------------------------------------- the crash rule --
def att(arm, k=0, cls="D", tokens=1000, n=10, read=True):
    """n answered attempts of `tokens` each, and k crashes of class `cls` (its kernel log read or not)."""
    xid = {"D": ([109], True), "P": ([109], False), "O": ([31], False)}[cls]
    out = [{"arm": arm, "crash": None, "tokens": tokens} for _ in range(n)]
    out += [{"arm": arm, "tokens": tokens, "crash": {"kernel_log_read": read, "xid_codes": xid[0],
                                                     "n4_checkpoint": xid[1]}} for _ in range(k)]
    return out


class TheCrashRule(unittest.TestCase):
    """Phase I's rule as Phase N applied it: each MTP arm of 3 to 7 against arm 1, its own D and O crashes,
    weighted by tokens, one-sided exact binomial at 0.05; P crashes do not count; arm 8 has no rule."""

    def test_own_crashes_fail_an_arm_and_equal_ones_do_not(self):
        a = att(R.ARM[1]) + att(R.ARM[4], k=6) + att(R.ARM[5], k=1) + att(R.ARM[1], k=1)
        c = R.crash_rule(a)
        self.assertEqual(sorted(c), sorted(R.ARM[n] for n in R.G_ARMS))
        self.assertNotIn(R.ARM[8], c)
        self.assertTrue(c[R.ARM[4]]["failing"])
        self.assertEqual((c[R.ARM[4]]["own"], c[R.ARM[4]]["base"], c[R.ARM[4]]["against"]), (6, 1, R.ARM[1]))
        self.assertFalse(c[R.ARM[5]]["failing"])
        self.assertFalse(c[R.ARM[3]]["failing"])

    def test_the_classes_counted(self):
        # P crashes do not count; an MTP arm's unread kernel log counts as O, a baseline's not at all
        self.assertFalse(R.crash_rule(att(R.ARM[1]) + att(R.ARM[4], k=10, cls="P"))[R.ARM[4]]["failing"])
        self.assertTrue(R.crash_rule(att(R.ARM[1]) + att(R.ARM[4], k=10, cls="P", read=False))[R.ARM[4]]["failing"])
        self.assertTrue(R.crash_rule(att(R.ARM[1]) + att(R.ARM[4], k=10, cls="O"))[R.ARM[4]]["failing"])
        self.assertTrue(R.crash_rule(att(R.ARM[1]) + att(R.ARM[4], k=10, cls="D"))[R.ARM[4]]["failing"])
        self.assertEqual(R.crash_rule(att(R.ARM[1], k=6, read=False))[R.ARM[4]]["base"], 0)
        self.assertEqual(R.crash_rule(att(R.ARM[1], k=6))[R.ARM[4]]["base"], 6)
        cl = R.crash_classes([{"arm": R.ARM[4], "crash": {"kernel_log_read": False}},
                              {"arm": R.ARM[1], "crash": {"kernel_log_read": False}},
                              {"arm": R.ARM[8], "crash": {"kernel_log_read": True, "xid_codes": [109],
                                                          "n4_checkpoint": False}}])
        self.assertEqual(cl, {R.ARM[4]: {"O": 1}, R.ARM[1]: {"unread": 1}, R.ARM[8]: {"P": 1}})

    def test_a_failing_arm_takes_its_comparisons_out_and_the_rest_stand(self):
        tab, units = make()
        f = R.families(tab, 8, units=units, failing={R.ARM[6]})
        self.assertFalse(f["G"][R.ARM[6]]["judged"])
        self.assertEqual(f["R"]["R3"]["p"], 1.0)
        self.assertFalse(f["D"]["D1"]["judged"])
        self.assertTrue(f["D"]["D2"]["judged"])
        self.assertEqual(f["setting"]["decision"], R.ARM[4])
        f = R.families(tab, 8, units=units, failing={R.ARM[4]})
        self.assertEqual(f["setting"]["decision"], "none")


class TheGatedRun(unittest.TestCase):
    def test_a_run_that_is_not_the_registered_one_has_no_verdict(self):
        tab, units = make()
        f = R.families(tab, 8, units=units, gated=["sq1 manifest q_design is None"])
        self.assertTrue(f["withheld"])
        self.assertEqual(f["G"], {})
        self.assertIn("the run is not the registered one (sq1 manifest q_design is None)", f["setting"]["why"])
        self.assertFalse(R.families(tab, 8, units=units, gated=[])["withheld"])


# -------------------------------------------------------------- the predictions --
SECTION = """## Phase Q: x

**Predictions.** text

- G1 (n1/base): range 1.20 to 1.40; more than 1 % faster, predicted.
- G2 (n2/base): range 1.30 to 1.50; more than 1 % faster, predicted.
- G3 (n3/base): range 1.30 to 1.32; no direction predicted.
- G4 (n2p/base): range 1.30 to 1.50; more than 1 % faster, predicted.
- G5 (n3p/base): range 1.30 to 1.50; no direction predicted.
- R: the setting stays at depth 2 with greedy drafts (the bound on any rejection is 0.024).
- D1 (n2p/n2): no direction predicted.
- D2 (n3p/n3): faster, predicted.
- KN1, KN2 and KN3 hold.
"""


class ThePredictions(unittest.TestCase):
    def scores(self, fam, sec=SECTION):
        return dict(R.score(fam, sec))

    def test_the_fixtures_section_reads(self):
        import subprocess
        sec = subprocess.run([sys.executable, str(ROOT / "analysis" / "q_predictions.py"), "--probe",
                              str(ROOT / "tests" / "fixtures" / "q_probe_fixture"), "--fixture", "--section"],
                             capture_output=True, text=True, timeout=300).stdout
        reg = R.registered_predictions(sec)
        self.assertEqual(sorted(reg), ["D1", "D2", "G1", "G2", "G3", "G4", "G5", "KN", "R"])
        self.assertEqual(reg["G1"], {"lo": 1.15, "hi": 1.35, "faster": True})
        self.assertFalse(reg["G3"]["faster"])
        self.assertFalse(reg["R"])
        self.assertIsNone(reg["D1"])

    def test_a_list_that_does_not_read_once_is_not_scored(self):
        for new in (SECTION.replace("- G3", "- G9"), SECTION + "- R: the setting is not predicted.\n",
                    SECTION.replace("- KN1, KN2 and KN3 hold.\n", "")):
            with self.subTest(new=new[-60:]):
                self.assertIsNone(R.registered_predictions(new))
                self.assertIn("not scored", R.score(R.families(*make()[:1], 8, units=make()[1]), new)[0][1])

    def test_each_prediction_scored_both_ways(self):
        tab, units = make()
        f = R.families(tab, 8, units=units)
        s = self.scores(f)
        self.assertEqual((s["KN1 holds"], s["KN2 holds"], s["KN3 holds"]), ("correct", "correct", "not scored: not judged"))
        # G1 at 1.30 within 1.20 to 1.40, faster; G2 at 1.40 within; G3 at 1.38 outside 1.30 to 1.32
        self.assertTrue(s["G1"].endswith("within 1.20 to 1.40: correct; more than 1 % faster: correct"), s["G1"])
        self.assertIn("rounds to 1.38, outside 1.30 to 1.32: wrong", s["G3"])
        self.assertNotIn("faster", s["G3"])
        self.assertEqual(s["R"], "correct")
        self.assertEqual(s["D1"], "nothing to score: no direction is predicted")
        self.assertEqual(s["D2"], "correct")
        # a slower arm: its range wrong and its direction wrong; the setting moves
        tab, units = make(gains={3: 0.95, 4: 1.0})
        s = self.scores(R.families(tab, 8, units=units))
        self.assertIn("outside 1.20 to 1.40: wrong; more than 1 % faster: wrong", s["G1"])
        self.assertTrue(s["R"].startswith("wrong: the setting is"), s["R"])
        # D2 wrong when arm 7 is no faster than arm 5
        tab, units = make(gains={7: 1.38})
        self.assertEqual(self.scores(R.families(tab, 8, units=units))["D2"], "wrong: not shown")

    def test_nothing_but_the_known_negatives_is_scored_without_verdicts_or_judging(self):
        tab, units = make()
        s = self.scores(R.families(tab, 8, units=units, gated=["x"]))
        self.assertEqual(s.get("G, R and D"), "not scored: verdicts withheld: the run is not the registered one (x)")
        self.assertNotIn("G1", s)
        s = self.scores(R.families(tab, 8, units=units, failing={R.ARM[3], R.ARM[4]}))
        self.assertEqual(s["G1"], "not scored: not judged")
        self.assertTrue(s["R"].startswith("not scored: G2 (depth 2 greedy"), s["R"])
        tab[(R.ARM[6], 0, units[0])]["content"] = "other"
        for t in units[:20]:
            tab[(R.ARM[6], 0, t)]["content"] = "other"
        s = self.scores(R.families(tab, 8, units=units))
        self.assertEqual(s["KN1 holds"], "wrong")


class TheKnownNegativesAsRegistered(unittest.TestCase):
    def test_arm_8_is_not_in_kn1s_pooled_share(self):
        tab, units = make()
        for t in units[:20]:
            tab[(R.ARM[8], 0, t)]["content"] = "other"
        f = R.families(tab, 8, units=units)
        self.assertFalse(f["KN1"]["failed"])
        self.assertEqual(f["KN1"]["per_arm"][R.ARM[8]]["differ"], 20)
        self.assertEqual(f["KN1"]["pairs"], 700)
        for t in units[:20]:
            tab[(R.ARM[7], 0, t)]["content"] = "other"
        self.assertTrue(R.families(tab, 8, units=units)["KN1"]["failed"])

    def test_kn2_leaves_out_a_prompt_for_arms_1_and_2_alone(self):
        tab, units = make()
        for t in units[:11]:
            tab[(R.ARM[6], 0, t)]["predicted_n"] = 31
        f = R.families(tab, 8, units=units)
        self.assertEqual((f["KN2"]["judged"], f["KN2"]["kept"]), (True, 100))
        self.assertFalse(f["withheld"])
        self.assertFalse(f["G"][R.ARM[3]]["judged"])
        tab, units = make()
        for t in units[:11]:
            tab[(R.ARM[2], 0, t)]["predicted_n"] = 31
        f = R.families(tab, 8, units=units)
        self.assertFalse(f["KN2"]["judged"])
        self.assertTrue(f["withheld"])

    def test_kn3_per_prompt(self):
        tab, units = make()
        good = {t: R.text_of(tab[(R.ARM[8], 0, t)]) for t in units}
        k = R.families(tab, 8, units=units, n_texts=good)["KN3"]
        self.assertEqual((k["status"], k["judged"], k["equal"]), ("holds", 100, 100))
        # one block's text differs: the prompt differs; one prompt in a hundred holds, two do not
        tab[(R.ARM[8], 3, units[0])]["content"] = "other"
        k = R.families(tab, 8, units=units, n_texts=good)["KN3"]
        self.assertEqual((k["status"], k["differ"]), ("holds", [units[0]]))
        tab[(R.ARM[8], 5, units[1])]["content"] = "other"
        f = R.families(tab, 8, units=units, n_texts=good)
        self.assertEqual(f["KN3"]["status"], "fails")
        self.assertFalse(f["withheld"])
        self.assertTrue(f["G"][R.ARM[3]]["judged"])
        # a prompt with fewer than 5 of 8 blocks, or N's blocks disagreeing, is not judged; more than 10, KN3 too
        tab, units = make()
        for t in units[:11]:
            for b in range(4):
                del tab[(R.ARM[8], b, t)]
        k = R.families(tab, 8, units=units, n_texts=good)["KN3"]
        self.assertEqual((k["status"], k["not_judged"]), ("not judged", 11))
        tab, units = make()
        k = R.families(tab, 8, units=units, n_texts={**good, units[0]: None})["KN3"]
        self.assertEqual((k["status"], k["not_judged"], k["judged"]), ("holds", 1, 99))
        self.assertEqual(R.families(tab, 8, units=units)["KN3"]["status"], "not judged")

    def test_n_texts_are_shas_of_phase_ns_committed_texts(self):
        n = R.n_texts()
        self.assertIsNotNone(n)
        self.assertEqual(len(n), 100)
        self.assertTrue(all(v is None or re.fullmatch(r"[0-9a-f]{64}", v) for v in n.values()))


class TheFallback(unittest.TestCase):
    def test_the_fallback_leaves_prompts_out_for_arms_1_to_6(self):
        tab, units = make()
        for t in units[:11]:
            tab[(R.ARM[6], 0, t)]["predicted_n"] = 31
        f = R.families(tab, 8, units=units, fallback=True)
        self.assertEqual(len(f["left_out"]), 11)
        self.assertFalse(f["G"][R.ARM[3]]["judged"])
        self.assertIn("pooled over arms 1 to 6", R.report(f))
        self.assertIn("pooled over arms 1 to 7", R.report(R.families(make()[0], 8, units=units)))

    def test_the_fallback_drops_arms_7_and_8_with_m_3_and_d1_at_95(self):
        tab, units = make()
        f = R.families(tab, 8, units=units, fallback=True)
        self.assertNotIn(R.ARM[7], f["G"])
        self.assertEqual(sorted(f["R"]), ["R1", "R2", "R3"])
        self.assertEqual(sorted(f["D"]), ["D1"])
        self.assertEqual((f["R_m"], f["D"]["D1"]["level"]), (3, 0.95))
        self.assertEqual(f["KN3"]["status"], "not judged")
        f = R.families(tab, 8, units=units)
        self.assertEqual((f["R_m"], f["D"]["D1"]["level"], f["G"][R.ARM[3]]["level"], f["KN2"]["level"]),
                         (4, 0.975, 0.99, 0.99))

    def test_the_design_decides_and_a_flag_that_disagrees_is_refused(self):
        import contextlib
        import io
        with unittest.mock.patch.object(R.q_plan(), "design", lambda: "8x8"), \
                unittest.mock.patch.object(R, "analyse", lambda run, design: ""), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(R.main(["run", "--fallback"]), 2)
        self.assertIn("--fallback is the 6x6 design's", err.getvalue())
        seen = {}
        with unittest.mock.patch.object(R.q_plan(), "design", lambda: "6x6"), \
                unittest.mock.patch.object(R, "analyse", lambda run, design: seen.setdefault("d", design) and ""):
            self.assertEqual(R.main(["run"]), 0)
        self.assertEqual(seen["d"], "6x6")


class TheLevels(unittest.TestCase):
    """The report's levels and rules are the registration's: analysis/q_predictions.py's, which print them into
    the section, and the design's values."""

    def test_each_level(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("q_pred_levels_t", ROOT / "analysis" / "q_predictions.py")
        Q = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(Q)
        for name, want in (("KN2_LEVEL", 0.99), ("G_LEVEL", 0.99), ("D_LEVEL", 0.975), ("D_LEVEL_FALLBACK", 0.95),
                           ("R_ALPHA", 0.025), ("R_M", 4), ("R_M_FALLBACK", 3), ("ELIGIBLE", 1.01)):
            with self.subTest(name=name):
                self.assertAlmostEqual(getattr(R, name), want, places=12)
                self.assertAlmostEqual(getattr(R, name), getattr(Q, name), places=12)
        self.assertAlmostEqual(R.KN_SHARE, 0.01, places=12)
        self.assertAlmostEqual(R.MARGIN, 1 / 0.98, places=12)
        self.assertEqual(R.FALLBACK_DROP, tuple(Q.FALLBACK_DROP))

    def test_holms_order(self):
        # the smallest p is tried first against alpha / m: 0.006 at 0.025 / 4 rejects, then 0.008 at 0.025 / 3
        self.assertEqual(R.holm({"R1": 0.008, "R2": 0.006, "R3": 0.5, "R4": 1.0}, 0.025, 4),
                         {"R1": True, "R2": True, "R3": False, "R4": False})


class TheCrashWeights(unittest.TestCase):
    """Phase N's and I's weighing: a crash not sent weighs none; a crash moved back to a broken stream, whose row
    counts the sending, weighs none of its own."""

    def att(self, **crash):
        row = {"usage_prompt_tokens": 500}
        a = [{"round": "sq1", "arm": R.ARM[4], "block": 0, "tag": "t", "attempt": 1, "instance": 1, "answered": True,
              "row": row, "crash": None},
             {"round": "sq1", "arm": R.ARM[4], "block": 0, "tag": "t", "attempt": 1, "instance": 1, "answered": False,
              "row": None, "crash": {"sent": True, "class": "D", "kernel_log_read": True, "xid_codes": [109],
                                     "n4_checkpoint": True, **crash}}]
        R.weigh(a)
        return a[1]["tokens"]

    def test_a_row_with_no_tokens_weighs_its_prompts(self):
        a = [{"round": "sq1", "arm": R.ARM[4], "block": b, "tag": "t", "attempt": 1, "instance": 1, "answered": True,
              "row": row, "crash": None} for b, row in ((0, {"usage_prompt_tokens": 500}), (1, {}))]
        R.weigh(a)
        self.assertEqual([x["tokens"] for x in a], [500, 500])

    def test_each_weight(self):
        self.assertEqual(self.att(), 500)
        self.assertEqual(self.att(sent=False), 0)
        self.assertEqual(self.att(found_by="a broken stream"), 0)


class TheReportPrints(unittest.TestCase):
    def test_the_known_negatives_are_scored_with_the_verdicts_withheld_and_not_on_a_material_problem(self):
        tab, units = make()
        for t in units[:20]:
            tab[(R.ARM[6], 0, t)]["content"] = "other"
        f = R.families(tab, 8, units=units)
        self.assertTrue(f["withheld"])
        out = R.report(f, {}, R.score(f, SECTION))
        self.assertIn("Prediction KN1 holds: wrong", out)
        self.assertIn("Prediction KN2 holds: correct", out)
        self.assertIn("Prediction G, R and D: not scored", out)
        s = dict(R.score(f, SECTION, material=["sq1 target_files hash to x"]))
        self.assertEqual(s["KN1 holds"], "not scored: sq1 target_files hash to x")

    def test_without_the_collapsed_prompts_no_gate_is_judged_again(self):
        tab, units = make()
        # 7 of 700 pairs differ, KN1 holding at 1 %; without the one collapsed prompt 7 of 693 would be more
        for t in units[:7]:
            tab[(R.ARM[1], 0, t)]["content"] = "other"
        tab[(R.ARM[3], 0, units[-1])]["timings"] = {"draft_n": 1000, "draft_n_accepted": 1000}
        f = R.families(tab, 8, units=units)
        self.assertFalse(f["withheld"])
        rest = {k: r for k, r in tab.items() if k[2] != units[-1]}
        self.assertTrue(R.families(rest, 8, units=units[:-1])["withheld"])   # the premise
        out = R.without_collapsed(f, tab, 8, fallback=False, failing=set(), units=units)
        self.assertIn("Without the 1 prompts that hold a collapse (described):\n", out)
        for n in R.G_ARMS:
            self.assertIn(f"- G {R.ARM[n]}: ", out)
        self.assertIn(f"- setting: {R.ARM[4]}\n", out)
        # nothing collapsed, or the run's verdicts withheld: nothing is printed
        del tab[(R.ARM[3], 0, units[-1])]["timings"]
        self.assertEqual(R.without_collapsed(f, tab, 8, fallback=False, failing=set(), units=units), "")

    def test_kn1_with_no_judged_pair_is_printed_as_not_judged(self):
        tab, units = make()
        for r in tab.values():
            r["kn1_excluded"] = True
        out = R.report(R.families(tab, 8, units=units))
        self.assertRegex(out, r"(?m)^KN1: 0 of 0 judged pairs differ, pooled over arms 1 to .*not judged")
        self.assertNotRegex(out, r"(?m)^KN1: 0 of 0 .*holds")

    def test_each_r_and_d_comparisons_estimate(self):
        tab, units = make()
        f = R.families(tab, 8, units=units)
        out = R.report(f)
        r1, d1 = f["R"]["R1"], f["D"]["D1"]
        self.assertIn(f"R1 {R.ARM[3]}: {math.exp(r1['m']):.4f} against depth 2 greedy, p {r1['p']:.4g}, ", out)
        self.assertIn(f"D1: {math.exp(d1['m']):.4f} ({math.exp(d1['lo']):.4f} to {math.exp(d1['hi']):.4f}), "
                      f"{d1['verdict']}", out)
        # a comparison not judged says so, with no figure
        f = R.families(tab, 8, units=units, failing={R.ARM[3], R.ARM[6]})
        out = R.report(f)
        self.assertIn(f"R1 {R.ARM[3]}: not judged, p 1, ", out)
        self.assertIn("D1: not judged\n", out)

    def test_requests_that_do_not_count_are_listed_as_out_of_kn1(self):
        row = {"kn1_excluded": False, "kn1_why": None}
        late = {"kn1_excluded": True, "kn1_why": "retry round 1"}
        att = [dict(round="sq1", arm=R.ARM[1], block=0, tag="a", answered=True, ok=True, why="", row=row),
               dict(round="sq1", arm=R.ARM[1], block=0, tag="b", answered=True, ok=False, why="sampling: off", row=row),
               dict(round="retry", arm=R.ARM[1], block=0, tag="c", answered=True, ok=True, why="", row=late),
               dict(round="sq1", arm=R.ARM[1], block=0, tag="d", answered=False, ok=False, why="crashed", row=None)]
        out = R.described(att, {})
        self.assertIn("Requests out of KN1: 2", out)
        i = out.index("Requests out of KN1: 2")
        self.assertEqual(out[i + 1:i + 3], [f"- sq1 {R.ARM[1]} rep0 b: does not count: sampling: off",
                                            f"- retry {R.ARM[1]} rep0 c: retry round 1"])

    def test_an_arm_that_failed_the_crash_rule_stays_in_kn1s_share(self):
        tab, units = make()
        for t in units[:10]:
            tab[(R.ARM[3], 0, t)]["content"] = "other"
        f = R.families(tab, 8, units=units, failing={R.ARM[3]})
        self.assertEqual((f["KN1"]["differ"], f["KN1"]["pairs"]), (10, 700))
        self.assertTrue(f["KN1"]["failed"])
        self.assertTrue(f["withheld"])

    def test_arm_8_against_phase_ns_depth_2(self):
        tab, units = make()
        mine = {t: st.fmean(math.log(r["predicted_n"] / r["predicted_ms"])
                                    for (a, _, tt), r in tab.items() if a == R.ARM[8] and tt == t) for t in units}
        rates = {t: v - math.log(1.02) for t, v in mine.items()}
        got = R.arm8_against_n(tab, rates, 8, units)
        self.assertAlmostEqual(got[0], 1.02, places=12)
        self.assertEqual(got[1], len(units))
        # a prompt with fewer than 5 of arm 8's blocks counted is left out
        for b in range(4):
            del tab[(R.ARM[8], b, units[0])]
        self.assertEqual(R.arm8_against_n(tab, rates, 8, units)[1], len(units) - 1)
        self.assertIsNone(R.arm8_against_n(tab, None, 8, units))
        self.assertIsNone(R.arm8_against_n(tab, {}, 8, units))

    def test_phase_ns_rates_are_its_six_depth_2_blocks(self):
        QP = R.q_plan().QP
        t = json.loads((QP.N_RUN / "sq1" / f"{QP.ARM['n2']}__rep0.json").read_text(encoding="utf-8"))["rows"][0]["tag"]
        want = []
        for b in range(6):
            rows = json.loads((QP.N_RUN / "sq1" / f"{QP.ARM['n2']}__rep{b}.json").read_text(encoding="utf-8"))["rows"]
            want += [math.log(r["predicted_n"] / r["predicted_ms"]) for r in rows if r["tag"] == t]
        got = R.n_rates()
        self.assertIsNotNone(got)
        self.assertEqual(len(want), 6)
        self.assertAlmostEqual(got[t], st.fmean(want), places=12)

    def test_the_fallbacks_list(self):
        sec = (SECTION.replace("- G5 (n3p/base): range 1.30 to 1.50; no direction predicted.\n", "")
               .replace("- D2 (n3p/n3): faster, predicted.\n", "").replace("- KN1, KN2 and KN3 hold.", "- KN1 and KN2 hold."))
        self.assertIsNone(R.registered_predictions(sec))
        reg = R.registered_predictions(sec, fallback=True)
        self.assertIsNotNone(reg)
        self.assertEqual(sorted(reg), ["D1", "G1", "G2", "G3", "G4", "KN", "R"])
        self.assertIsNone(R.registered_predictions(SECTION, fallback=True))
        tab, units = make()
        s = dict(R.score(R.families(tab, 8, units=units, fallback=True), sec, fallback=True))
        self.assertNotIn("KN3 holds", s)
        self.assertNotIn("G5", s)


if __name__ == "__main__":
    unittest.main()
