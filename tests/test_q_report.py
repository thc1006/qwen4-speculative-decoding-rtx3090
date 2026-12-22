"""analysis/q_report.py's rules both ways on synthetic arm-runs: the estimator against an
independent computation, KN1's narrow gate and its real failure, KN2's closed interval, KN3 as no
gate, Holm with m fixed and p = 1 for a comparison not judged, the margin of 1/0.98, the setting
rule with arm 4 not judged, and the fallback's m = 3."""
from __future__ import annotations

import importlib.util
import math
import random
import statistics as st
import unittest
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
        self.assertEqual((f["KN1"]["pairs"], f["KN1"]["not_judged_arms"]), (800, []))
        for b in range(8):
            for t in units:
                tab[(R.ARM[4], b, t)]["server_instance"] = 2
        self.assertEqual(R.families(tab, 8, units=units)["KN1"]["pairs"], 800)
        for t in units[:11]:
            for b in range(4, 8):
                del tab[(R.ARM[3], b, t)]["kn1_excluded"]
        f = R.families(tab, 8, units=units)
        self.assertEqual(f["KN1"]["not_judged_arms"], [R.ARM[3]])
        self.assertEqual(f["KN1"]["per_arm"][R.ARM[3]]["not_judged_prompts"], 11)

    def test_kn1_at_one_per_cent_holds(self):
        tab, units = make()
        # 8 of 800 pairs, all in one arm: the pooled 1 % holds
        for t in units[:8]:
            tab[(R.ARM[6], 0, t)]["content"] = "other"
        f = R.families(tab, 8, units=units)
        self.assertEqual((f["KN1"]["differ"], f["KN1"]["pairs"]), (8, 800))
        self.assertFalse(f["KN1"]["failed"])
        self.assertEqual(f["KN1"]["per_arm"][R.ARM[6]]["differ"], 8)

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
        self.assertEqual(R.setting(self.fam(), False)["decision"], "none")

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


if __name__ == "__main__":
    unittest.main()
