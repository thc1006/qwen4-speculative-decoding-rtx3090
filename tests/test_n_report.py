"""analysis/n_report.py: Phase N's report (PREREGISTRATION.md, Phase N, and its three dated addenda).

Two kinds of input. The families, the settings, the known negative, the crash rule and the predictions are
tested on counted requests built here for the real prompt list, each rate set so that each verdict and each
gate goes both ways. The report as a whole is tested on a square the runner wrote against the fake build's
server (tests.test_phase_n's NRunKit, the real layout of a run's directory), its rates rewritten in every place
the loader reads them: it reads it to the end, gives the same bytes twice, and gives the verdicts its rates set.
Every level and threshold is analysis/n_predictions.py's.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import re
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_g as TG
import tests.test_phase_n as TN

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import h_report as H  # noqa: E402
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402

ARMS = list(NP.ARMS)
ORDER, META = H.prompt_meta()
IDX = {a: i for i, a in enumerate(ARMS)}
B4, B36 = NR.BASE["qwen4"], NR.BASE["qwen36"]


def A4(d):
    return NP.arm("qwen4", d)


def A36(d):
    return NP.arm("qwen36", d)


def tearDownModule():
    TG.tearDownModule()


def noise(arm: str, i: int, b: int) -> float:
    """A small, arm-dependent spread of the log rate over prompts and blocks, its mean near 0."""
    return 0.003 * (((i * 5 + b * 3 + IDX[arm] * 7) % 9) - 4)


def make_tab(eff: dict | None = None, alt: dict | None = None, order=ORDER, skip=None, text=None, tokens=None,
             finish=None, quiet: bool = False) -> dict:
    """Counted requests for every arm, block and prompt: log rate noise + a prompt term of each arm's own +
    eff[arm] + alt[arm] times +1 for an even prompt and -1 for an odd one (an effect whose mean over 100 prompts
    is 0). `quiet`: no noise and no prompt term, so that an interval's width is the alternation's alone."""
    eff, alt = eff or {}, alt or {}
    # each residue of (i * 7 + c) % 5 occurs 20 times over 100 prompts: the prompt term's mean is 0
    nz = (lambda arm, i, b: 0.0) if quiet else noise
    term = (lambda arm, i: 0.0) if quiet else (lambda arm, i: 0.002 * (((i * 7 + IDX[arm] * 2) % 5) - 2))
    tab = {}
    for i, t in enumerate(order):
        for b in range(NR.REPEATS):
            for arm in ARMS:
                if skip and skip(arm, b, t):
                    continue
                lr = (nz(arm, i, b) + term(arm, i) + eff.get(arm, 0.0) + alt.get(arm, 0.0) * (1 if i % 2 == 0 else -1)
                      + 0.001 * i)
                n = tokens(arm, b, t) if tokens else 1000
                ms = n / math.exp(lr)
                rr, cc = text(arm, b, t) if text else ("thinking", "the answer")
                row = {"predicted_n": n, "predicted_ms": ms, "finish_reason": finish(arm, b, t) if finish else "length",
                       "reasoning_content": rr, "content": cc, "wall_ms": ms + 50.0, "prompt_n": 100}
                tab[(arm, b, t)] = {"row": row, "arm": arm, "block": b, "tag": t, "round": "sq1", "attempt": 1,
                                    "instance": 1}
    return tab


def fam_of(tab, failing=(), gated=False, kn="holds", order=ORDER):
    return NR.families(NR.Data(tab, NR.left_out(tab), order), set(failing), gated, kn)


def gains(g4: dict | None = None, g36: dict | None = None, q1: float = 0.0) -> dict:
    """eff for each model's depths over its own baseline (g4, g36: {depth: log gain}), and Q1's log ratio."""
    eff = {B4: q1}
    for d, v in (g4 or {}).items():
        eff[A4(d)] = q1 + v
    for d, v in (g36 or {}).items():
        eff[A36(d)] = v
    return eff


BIG = math.log(1.35)
SMALL = 0.0105              # faster, not eligible: its lower end below 1.01 and its estimate above it


class TheQuestions(unittest.TestCase):
    def test_q1_each_way(self):
        for q1, alt, want in ((0.1, {}, "faster"), (-0.1, {}, "slower"), (0.0, {B4: 0.05}, "not shown")):
            with self.subTest(want=want):
                c = fam_of(make_tab(gains(q1=q1), alt))["q1"]
                self.assertTrue(c["judged"], c["why"])
                self.assertEqual(c["verdict"], want)
                self.assertEqual(c["level"], NP.Q1_LEVEL)
                self.assertEqual(c["arms"], (B4, B36))

    # A quiet table whose one comparison alternates by +s and -s about mu over the 100 prompts and is the same in
    # every block: the per-prompt means are mu +- s, their sample variance 100 s^2 / 99, so the standard error is
    # s / sqrt(99) with 99 degrees of freedom (the block term is 0). With s = 0.0478, se = 0.0048041; t at 0.975
    # and 99 df is 1.9842, at 0.9875 2.2760, at 0.99375 2.5442.
    S = 0.0478

    def test_the_choice_at_its_level_one_sided_97_5(self):
        """depth 2 over depth 3 about 0.97: its one-sided 97.5 % upper bound, log 0.97 + 1.9842 se, is 0.9793,
        below 0.98, so depth 3 is the setting; at one-sided 98.75 %, log 0.97 + 2.2760 se, it would be 0.9807,
        above 0.98, and the setting depth 2."""
        for m in NP.MODELS:
            with self.subTest(model=m):
                a2, a3 = NP.arm(m, 2), NP.arm(m, 3)
                f = fam_of(make_tab({a3: BIG, a2: BIG + math.log(0.97)}, {a2: self.S}, quiet=True))
                c = f["choice"][m]
                self.assertEqual(c["arms"], (a2, a3))
                self.assertAlmostEqual(math.exp(c["est"]["m"]), 0.97, places=6)
                self.assertAlmostEqual(c["est"]["df"], 99, places=3)
                self.assertAlmostEqual(math.exp(c["est"]["hi"]), 0.9793, places=4)
                self.assertEqual(c["verdict"], "depth 2 more than 2 % slower")
                self.assertEqual(f["setting"][m], 3)
                _, hi = A.interval(c["est"]["m"], c["est"]["se"], c["est"]["df"], NP.CHOICE_ONE_SIDED)
                self.assertAlmostEqual(math.exp(hi), 0.9807, places=3)
                self.assertGreater(math.exp(hi), NP.NEAR)

    def test_q2_eligibility_at_its_level_98_75(self):
        """depth 2 over no speculation exp(0.0208): at 98.75 % its lower end, 0.0208 - 2.5442 se, is 1.0086, not
        above 1.01: faster and not eligible; at 95 %, 0.0208 - 1.9842 se, it would be 1.0113, eligible."""
        for m in NP.MODELS:
            with self.subTest(model=m):
                a2 = NP.arm(m, 2)
                f = fam_of(make_tab({a2: 0.0208}, {a2: self.S}, quiet=True))
                c = f["q2"][(m, 2)]
                self.assertEqual(c["verdict"], "faster")
                self.assertAlmostEqual(math.exp(c["est"]["lo"]), 1.0086, places=3)
                self.assertFalse(f["eligible"][m][2])
                self.assertEqual(f["setting"][m], 0)
                lo, _ = A.interval(c["est"]["m"], c["est"]["se"], c["est"]["df"], NP.Q1_LEVEL)
                self.assertGreater(math.exp(lo), NP.WORTH)

    def test_q2_each_model_and_depth_each_way(self):
        for m, a in (("qwen4", A4), ("qwen36", A36)):
            for d in NP.DEPTHS:
                for g, alt, want, elig in ((BIG, {}, "faster", True), (SMALL, {}, "faster", False),
                                           (-0.1, {}, "slower", False), (0.0, {a(d): 0.05}, "not shown", False)):
                    with self.subTest(model=m, depth=d, want=want, eligible=elig):
                        eff = {a(d): g} if m == "qwen36" else {a(d): g}
                        f = fam_of(make_tab(eff, alt))
                        c = f["q2"][(m, d)]
                        self.assertTrue(c["judged"], c["why"])
                        self.assertEqual(c["verdict"], want)
                        self.assertEqual(c["level"], NP.Q2_LEVEL)
                        self.assertEqual(f["eligible"][m][d], elig, (m, d, math.exp(c["est"]["lo"])))
                        if g == SMALL:
                            # faster and not eligible: its lower end between 1 and 1.01, its estimate above 1.01
                            self.assertGreater(math.exp(c["est"]["lo"]), 1.0)
                            self.assertLess(math.exp(c["est"]["lo"]), NP.WORTH)
                            self.assertGreater(math.exp(c["est"]["m"]), NP.WORTH)
        self.assertAlmostEqual(NP.Q2_LEVEL, 0.9875)

    def test_each_models_setting_by_phase_as_rule(self):
        cases = (({2: BIG, 3: BIG + 0.05}, 3, "depth 2 more than 2 % slower"),
                 ({2: BIG, 3: BIG + 0.01}, 2, "not shown more than 2 % slower"),
                 ({2: BIG + 0.05, 3: BIG}, 2, None),
                 ({2: 0.0, 3: BIG}, 3, None),
                 ({2: BIG, 3: 0.0}, 2, None),
                 ({2: SMALL, 3: SMALL}, 0, None))
        for m in NP.MODELS:
            for g, want, word in cases:
                with self.subTest(model=m, gains=g):
                    alt = {}
                    for d, v in g.items():
                        if v == 0.0:
                            alt[NP.arm(m, d)] = 0.05
                    f = fam_of(make_tab(gains(g, None) if m == "qwen4" else gains(None, g), alt))
                    self.assertEqual(f["setting"][m], want, f["choice"][m]["est"])
                    if word:
                        self.assertEqual(f["choice"][m]["verdict"], word)
                    self.assertEqual(f["choice"][m]["level"], NP.CHOICE_TWO_SIDED)

    def test_q3_is_the_two_settings_arms(self):
        f = fam_of(make_tab(gains({2: BIG, 3: BIG + 0.05}, {2: BIG, 3: 0.0}, q1=0.1), {A36(3): 0.05}))
        self.assertEqual((f["setting"]["qwen4"], f["setting"]["qwen36"]), (3, 2))
        self.assertEqual(f["q3"]["arms"], (A4(3), A36(2)))
        self.assertEqual(f["q3"]["verdict"], "faster")
        self.assertEqual(f["both"], "faster")
        # Q1 faster and Q3 slower: no statement about both
        f = fam_of(make_tab({B4: 0.1, A4(2): 0.1 + SMALL, A4(3): 0.1 + SMALL, A36(2): BIG, A36(3): BIG + 0.01}))
        self.assertEqual((f["setting"]["qwen4"], f["setting"]["qwen36"]), (0, 2))
        self.assertEqual((f["q1"]["verdict"], f["q3"]["verdict"]), ("faster", "slower"))
        self.assertEqual(f["q3"]["arms"], (B4, A36(2)))
        self.assertIsNone(f["both"])
        f = fam_of(make_tab({B4: -0.1, A4(2): -0.1 + SMALL, A4(3): -0.1 + SMALL}))
        self.assertEqual((f["q1"]["verdict"], f["q3"]["verdict"], f["both"]), ("slower", "slower", "slower"))

    def test_q4_each_way_and_not_judged_without_two_mtp_settings(self):
        for g4, g36, want in ((0.4, 0.2, "larger"), (0.2, 0.4, "smaller")):
            with self.subTest(want=want):
                f = fam_of(make_tab(gains({2: g4, 3: g4 - 0.05}, {2: g36, 3: g36 - 0.05})))
                self.assertEqual((f["setting"]["qwen4"], f["setting"]["qwen36"]), (2, 2))
                c = f["q4"]
                self.assertTrue(c["judged"], c["why"])
                self.assertEqual(c["verdict"], want)
                self.assertAlmostEqual(math.exp(c["est"]["m"]), math.exp(g4 - g36), places=2)
                self.assertEqual(c["arms"], (A4(2), B4, A36(2), B36))
        f = fam_of(make_tab(gains({2: 0.3, 3: 0.25}, {2: 0.3, 3: 0.25}), {A4(2): 0.05}))
        self.assertEqual(f["q4"]["verdict"], "not shown")
        f = fam_of(make_tab(gains({2: 0.4, 3: 0.35}, {2: SMALL, 3: SMALL})))
        self.assertEqual(f["setting"]["qwen36"], 0)
        self.assertFalse(f["q4"]["judged"])
        self.assertEqual(f["q4"]["why"], "a setting is no speculation")
        self.assertEqual(f["q4"]["est"]["m"], None)


class TheGatesOfAVerdict(unittest.TestCase):
    def test_a_gated_run_judges_nothing_and_chooses_nothing(self):
        f = fam_of(make_tab(gains({2: BIG, 3: BIG}, {2: BIG, 3: BIG}, q1=0.1)), gated=True)
        self.assertEqual({c["why"] for c in f["comps"]}, {"no verdicts in this run"})
        self.assertEqual(f["setting"], {"qwen36": None, "qwen4": None})
        self.assertIsNone(f["both"])

    def test_no_verdict_but_the_known_negatives_when_it_fails_or_is_not_judged(self):
        for kn in ("fails", "not judged"):
            with self.subTest(kn=kn):
                f = fam_of(make_tab(gains({2: BIG, 3: BIG}, {2: BIG, 3: BIG}, q1=0.1)), kn=kn)
                self.assertEqual({c["why"] for c in f["comps"]},
                                 {f"the known negative {'fails' if kn == 'fails' else 'is not judged'}: no verdict "
                                  f"but its own"})
                self.assertEqual(f["setting"], {"qwen36": None, "qwen4": None})
        f = fam_of(make_tab(gains({2: BIG, 3: BIG}, {2: BIG, 3: BIG}, q1=0.1)), kn="holds")
        self.assertEqual([c["label"] for c in f["comps"] if not c["judged"]], [])
        self.assertEqual(f["setting"], {"qwen36": 2, "qwen4": 2})

    def test_an_arm_failing_the_crash_rule_is_not_judged_nor_eligible(self):
        tab = make_tab(gains({2: BIG + 0.05, 3: BIG}, {2: BIG, 3: BIG}, q1=0.1))
        f = fam_of(tab, failing={A4(2)})
        c = f["q2"][("qwen4", 2)]
        self.assertFalse(c["judged"])
        self.assertEqual(c["why"], f"{A4(2)} failing the crash rule")
        self.assertFalse(f["eligible"]["qwen4"][2])
        self.assertEqual(f["setting"]["qwen4"], 3)
        self.assertFalse(f["choice"]["qwen4"]["judged"])
        self.assertTrue(f["q2"][("qwen4", 3)]["judged"])
        self.assertEqual(fam_of(tab)["setting"]["qwen4"], 2)

    def test_prompts_left_out_and_short_of_blocks(self):
        for k, judged in ((10, True), (11, False)):
            gone = set(ORDER[:k])
            with self.subTest(left_out=k):
                tab = make_tab(gains(q1=0.1), tokens=lambda a, b, t, g=gone: 20 if (t in g and a == B36 and b == 0)
                               else 1000)
                self.assertEqual(NR.left_out(tab), gone)
                self.assertEqual(fam_of(tab)["q1"]["judged"], judged)
            with self.subTest(ended_otherwise=k):
                tab = make_tab(gains(q1=0.1), finish=lambda a, b, t, g=gone: "error" if (t in g and a == B4) else "stop")
                self.assertEqual(fam_of(tab)["q1"]["judged"], judged)
            with self.subTest(short=k):
                # five of six blocks counted keeps a prompt; four do not
                tab = make_tab(gains(q1=0.1), skip=lambda a, b, t, g=gone: a == B36 and t in g and b in (0, 1))
                c = fam_of(tab)["q1"]
                self.assertEqual(c["judged"], judged)
                self.assertEqual(len(c["est"]["short"]), k)
        tab = make_tab(gains(q1=0.1), skip=lambda a, b, t: a == B36 and b == 0)
        c = fam_of(tab)["q1"]
        self.assertTrue(c["judged"])
        self.assertEqual((len(c["est"]["docs"]), c["est"]["short"]), (100, []))
        self.assertEqual(NR.MIN_BLOCKS, 5)
        self.assertEqual(NR.MAX_OUT, 10)


class TheKnownNegative(unittest.TestCase):
    def test_it_holds_fails_and_is_not_judged_as_registered(self):
        kn = NR.known_negative(make_tab(), ORDER)
        self.assertEqual((kn["state"], kn["judged"], kn["differing"]), ("holds", 600, []))
        for n, state in ((6, "holds"), (7, "fails")):
            diff = set(ORDER[:n])
            with self.subTest(differing=n):
                tab = make_tab(text=lambda a, b, t, d=diff: ("thinking", f"answer {b}") if (a == A4(2) and t in d)
                               else ("thinking", "the answer"))
                kn = NR.known_negative(tab, ORDER)
                self.assertEqual((kn["state"], len(kn["differing"])), (state, n))
        # the reasoning is part of the text
        tab = make_tab(text=lambda a, b, t: (f"thinking {b}", "the answer") if (a == A36(3) and t in ORDER[:7])
                       else ("thinking", "the answer"))
        self.assertEqual(NR.known_negative(tab, ORDER)["state"], "fails")
        for n, state in ((10, "holds"), (11, "not judged")):
            few = set(ORDER[:n])
            with self.subTest(not_judged=n):
                tab = make_tab(skip=lambda a, b, t, f=few: a == B36 and t in f and b in (0, 1))
                kn = NR.known_negative(tab, ORDER)
                self.assertEqual(kn["state"], state)
                self.assertEqual(kn["not_judged"][B36], n)
                self.assertEqual(kn["judged"], 600 - n)
        tab = make_tab(skip=lambda a, b, t: a == B36 and b == 0)
        self.assertEqual(NR.known_negative(tab, ORDER)["judged"], 600)


def crash(arm, cls_codes=(31,), tokens=1000):
    return {"arm": arm, "tokens": tokens, "crash": {"kernel_log_read": True, "xid_codes": list(cls_codes)},
            "answered": False}


class TheCrashRule(unittest.TestCase):
    def test_each_mtp_arm_is_held_against_its_own_models_baseline(self):
        att = [{"arm": a, "tokens": 100000, "crash": None, "answered": True} for a in ARMS]
        att += [crash(B36) for _ in range(3)]
        rule = NR.crash_rule(att)
        self.assertEqual(sorted(rule), sorted(NR.MTP_ARMS))
        for a in NR.MTP_ARMS:
            self.assertEqual(rule[a]["against"], NR.BASE[NR.MODEL[a]], a)
            self.assertEqual(rule[a]["base"], 3 if a.endswith(NP.SUFFIX36) else 0, a)
            self.assertFalse(rule[a]["failing"], a)
        att = [{"arm": a, "tokens": 100000, "crash": None, "answered": True} for a in ARMS]
        att += [crash(A4(3)) for _ in range(8)]
        rule = NR.crash_rule(att)
        self.assertTrue(rule[A4(3)]["failing"])
        self.assertEqual([a for a in NR.MTP_ARMS if rule[a]["failing"]], [A4(3)])
        # an Xid 109 alone, no checkpoint line, is P: not counted by the rule
        att = [{"arm": a, "tokens": 100000, "crash": None, "answered": True} for a in ARMS]
        att += [crash(A4(3), (109,)) for _ in range(8)]
        self.assertFalse(NR.crash_rule(att)[A4(3)]["failing"])
        self.assertEqual(NR.crash_counts_as(crash(B4, (109,))["crash"], B4), "P")
        # a kernel log not read: O in an MTP arm, left out of the count in a baseline
        for a in ARMS:
            self.assertEqual(NR.crash_counts_as({"kernel_log_read": False}, a), "O" if NR.DEPTH[a] else None, a)


class ThePredictions(unittest.TestCase):
    def test_the_registered_list_is_read_once_each(self):
        reg = NR.registered_predictions()
        self.assertEqual(reg, {"kn": (), "q4": (1.39, 1.49, 1.30, 1.62), "setting": (0.92, 1.07), "q36": (1.13, 1.45),
                               "gain": (0.95, 1.32), "none": ()})
        sec = NR.section()
        line = "3. Qwen4's setting is not predicted: depth 2 over depth 3 rounds to 0.92 to 1.07."
        self.assertEqual(sec.count(line), 1)
        with mock.patch.object(NR, "section", lambda: sec.replace(line, "")):
            self.assertIsNone(NR.registered_predictions())
        with mock.patch.object(NR, "section", lambda: sec + " " + line):
            self.assertIsNone(NR.registered_predictions())

    def scored(self, eff, alt=None, gated=False, kn_state=None, tab=None, material=None):
        tab = tab or make_tab(eff, alt)
        kn = NR.known_negative(tab, ORDER)
        f = fam_of(tab, gated=gated, kn=kn_state or kn["state"])
        return dict(NR.predictions(f, kn, gated, material)), f

    def test_each_prediction_scored_both_ways(self):
        ok = gains({2: math.log(1.44), 3: math.log(1.40)}, {2: math.log(1.20), 3: math.log(1.10)})
        p, f = self.scored(ok)
        self.assertEqual((f["setting"]["qwen4"], f["setting"]["qwen36"]), (2, 2))
        self.assertTrue(p["1, the known negative holds"].startswith("correct: 0 of 600"))
        self.assertIn("depth 2 more than 1 % faster: correct", p["2, Q2, Qwen4"])
        self.assertIn("rounds to 1.44, within 1.39 to 1.49: correct", p["2, Q2, Qwen4"])
        self.assertIn("rounds to 1.40, within 1.30 to 1.62: correct", p["2, Q2, Qwen4"])
        self.assertIn("rounds to 1.03, within 0.92 to 1.07: correct", p["3, Qwen4's depth 2 over depth 3"])
        self.assertIn("depth 2 more than 1 % faster: correct", p["4, Q2, Qwen3.6"])
        self.assertIn("rounds to 1.20, within 1.13 to 1.45: correct", p["4, Q2, Qwen3.6"])
        self.assertIn("rounds to 1.20, within 0.95 to 1.32: correct", p["5, Q4 with both settings at depth 2"])
        self.assertEqual(p["6, Q1 and Q3"], "nothing to score: no direction is predicted")
        bad = gains({2: math.log(1.55), 3: math.log(1.70)}, {2: SMALL, 3: SMALL})
        p, f = self.scored(bad)
        self.assertEqual((f["setting"]["qwen4"], f["setting"]["qwen36"]), (3, 0))
        self.assertIn("rounds to 1.55, outside 1.39 to 1.49: wrong", p["2, Q2, Qwen4"])
        self.assertIn("rounds to 1.70, outside 1.30 to 1.62: wrong", p["2, Q2, Qwen4"])
        self.assertIn("rounds to 0.91, outside 0.92 to 1.07: wrong", p["3, Qwen4's depth 2 over depth 3"])
        self.assertIn("depth 2 more than 1 % faster: wrong", p["4, Q2, Qwen3.6"])
        self.assertEqual(p["5, Q4 with both settings at depth 2"],
                         "not scored: the settings are not both depth 2 (Qwen4 MTP at depth 3, Qwen3.6 no speculation)")

    def test_not_scored_without_verdicts(self):
        # a run without verdicts: prediction 1 is scored on the counts, whatever the families give, when the
        # prompt file, the build and the model files are the registered ones; the others are not scored
        p, _ = self.scored(gains(), gated=True)
        self.assertEqual(p, {"1, the known negative holds": "correct: 0 of 600 judged pairs of arm and prompt differ, "
                                                            "at most 6.00 allowed",
                             "2 to 6": "not scored: no verdicts in this run"})
        p, _ = self.scored(gains(), gated=True, material=["sq1 ran the prompt file of sha256 '0', the registration 'x'"])
        self.assertEqual(p, {"1, the known negative holds": "not scored: sq1 ran the prompt file of sha256 '0', the "
                                                            "registration 'x'",
                             "2 to 6": "not scored: no verdicts in this run"})
        tab = make_tab(skip=lambda a, b, t: a == B36 and t in ORDER[:11] and b in (0, 1))
        p, _ = self.scored(None, tab=tab, gated=True)
        self.assertEqual(p["1, the known negative holds"], "not scored: the known negative is not judged")
        tab = make_tab(gains({2: BIG, 3: BIG}, {2: BIG, 3: BIG}),
                       text=lambda a, b, t: ("thinking", f"answer {b}") if t in ORDER[:7] and a == B4
                       else ("thinking", "the answer"))
        p, _ = self.scored(None, tab=tab)
        self.assertTrue(p["1, the known negative holds"].startswith("wrong: 7 of 600"))
        self.assertTrue(p["2, Q2, Qwen4"].startswith("depth 2 not scored (the known negative fails"))
        self.assertTrue(p["5, Q4 with both settings at depth 2"].startswith("not scored: the settings are not both"))
        tab = make_tab(skip=lambda a, b, t: a == B36 and t in ORDER[:11] and b in (0, 1))
        p, _ = self.scored(None, tab=tab)
        self.assertEqual(p["1, the known negative holds"], "not scored: the known negative is not judged")


def env_text(build: dict, rec: str, reg: dict, sha: str = "ab" * 20, zg: str = "2130,9751") -> str:
    """env.txt of a run every gate passes, as bench/run_d.sh writes it."""
    return "\n".join([
        "date: 2026-12-16T01:00:00+08:00",
        f"run: n1  seed: {NP.SEED}  arms: {','.join(ARMS)}",
        "pilot: 0  client cpus: 8-10  sampler cpu: 11",
        f"build's clone: /x/llama.cpp  HEAD {build['commit']}  tree {build['tree']}  status: clean",
        f"build's record: {NB.RECORD_REL} sha256 {rec}; 15 files of 1 build, 0 differences",
        f"Qwen3.6's file: {reg['qwen36'][0]} sha256 {reg['qwen36'][1]} ({reg['qwen36'][2]} bytes)",
        f"new model file: {reg['qwen4'][0]} sha256 {reg['qwen4'][1]} ({reg['qwen4'][2]} bytes)",
        f"its second file: {reg['qwen4-second'][0]} sha256 {reg['qwen4-second'][1]} ({reg['qwen4-second'][2]} bytes)",
        "model check: checked: 3 files, 3 distinct, 16.6 s",
        "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)",
        f"crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed {zg}",
        f"positive control: pass /x/results/pilot/nload_20261215_215608 pilot commit {sha} run commit {sha}",
        f"git: {sha} 0 modified tracked files", ""])


class TheGates(unittest.TestCase):
    def setUp(self):
        self.build, self.rec, why = NR.read_build()
        self.assertIsNone(why)
        self.reg = NR.registered_files()
        self.d = TG.scratch() / "n1_20261216_010000"
        self.d.mkdir()
        (self.d / "env.txt").write_text(env_text(self.build, self.rec, self.reg))
        for f in ("RUN_COMPLETE", "gpu_state_after.txt"):
            (self.d / f).write_text("x\n")
        self.data = {"problems": [], "man": {"offsets_zeroed": "2130,9751"}, "build": self.build, "attempts": [],
                     "material": []}

    def gates(self, commit_problems=()):
        with mock.patch.object(NR.G, "pilot_commit_problems", lambda a, b: list(commit_problems)):
            return NR.gates(self.d, self.data)

    def env(self, old, new):
        f = self.d / "env.txt"
        text = f.read_text()
        self.assertEqual(text.count(old), 1, old)
        f.write_text(text.replace(old, new))

    def test_a_passing_run_has_none(self):
        self.assertEqual(self.gates(), [])
        self.assertNotIn("pilot", self.d.resolve().parts)

    def test_each_gate(self):
        sha = "ab" * 20
        cases = [
            (lambda: (self.d / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE"),
            (lambda: self.env("pilot: 0 ", "pilot: load-n1 "), "env.txt does not record a run that is not a pilot"),
            (lambda: self.env("run: n1 ", "run: i1 "), "env.txt names run 'i1', not n1"),
            (lambda: self.env("nload_20261215_215608", "iload_20261215_215608"),
             "env.txt records no passing control from a Phase N load pilot"),
            (lambda: self.env(f"run commit {sha}", f"run commit {'cd' * 20}"),
             f"env.txt's control was required at commit {'cd' * 20}, the run's {sha}"),
            (lambda: self.env("offsets_zeroed: yes", "offsets_zeroed: no"),
             "env.txt does not record the offsets zeroed and every check of the card as the zeroed one"),
            (lambda: self.env("--expect-zeroed 2130,9751", "--expect-zeroed 2105,9501"),
             "env.txt does not record the offsets zeroed and every check of the card as the zeroed one"),
            (lambda: self.env(f"tree {self.build['tree']}", f"tree {'ef' * 20}"),
             "env.txt does not record the build's clone at the record's commit and tree with no file modified"),
            (lambda: self.env("status: clean", "status: modified"),
             "env.txt does not record the build's clone at the record's commit and tree with no file modified"),
            (lambda: self.env("0 differences", "1 differences"),
             "env.txt does not record every file of the build with its record's sha256"),
            (lambda: self.env(f"sha256 {self.rec};", f"sha256 {'0' * 64};"),
             "env.txt does not record every file of the build with its record's sha256"),
            (lambda: self.env("Qwen3.6's file: ", "Qwen3.5's file: "),
             "env.txt does not record the three model files hashed against their registered sha256"),
            (lambda: self.env("its second file: ", "its third file: "),
             "env.txt does not record the three model files hashed against their registered sha256"),
            (lambda: self.env(f"sha256 {self.reg['qwen4'][1]}", f"sha256 {'1' * 64}"),
             "env.txt does not record the three model files hashed against their registered sha256"),
            (lambda: self.env("checked: 3 files", "checked: 2 files"),
             "env.txt does not record the three model files hashed against their registered sha256"),
            (lambda: (self.d / "gpu_state_after.txt").unlink(), "the clock-state check at the end of the run is not recorded"),
            (lambda: self.env(" 0 modified tracked files", " 2 modified tracked files"),
             "env.txt does not record the run's commit with no tracked file modified"),
            (lambda: (self.d / "STOPPED.txt").write_text("x"), "the run has STOPPED.txt"),
            (lambda: (self.d / "OFFSETS_NOT_RESTORED").write_text("x"), "the run has OFFSETS_NOT_RESTORED"),
        ]
        for name in ("HANG.json", "DRIVER_GONE.json", "NO_WARMUP.json", "LOAD_STOPPED.json"):
            def put(name=name):
                (self.d / "sq1").mkdir(exist_ok=True)
                (self.d / "sq1" / name).write_text("{}")
            cases.append((put, f"sq1 has {name}"))
        for setup, why in cases:
            with self.subTest(why=why):
                self.setUp()
                setup()
                got = self.gates()
                self.assertIn(why, got)
                self.assertEqual(len(got), 1, got)
        self.setUp()
        self.assertEqual(self.gates(["the pilot's tree differs"]), ["env.txt's control: the pilot's tree differs"])
        self.setUp()
        self.data["problems"] = ["sq1 manifest kv is 'f16', the registration 'q8_0'"]
        self.assertEqual(self.gates(), self.data["problems"])
        self.setUp()
        d = TG.scratch() / "pilot" / "n1_20261216_010000"
        shutil.copytree(self.d, d)
        self.d = d
        self.assertEqual(self.gates(), ["env.txt does not record a run that is not a pilot"])

    def test_the_builds_and_the_model_files_lines_are_material(self):
        """A run gated only because env.txt does not record the build's clone clean, its files the record's or the
        three model files checked is gated on its material: prediction 1 is not scored either."""
        tab = make_tab()
        kn = NR.known_negative(tab, ORDER)
        f = fam_of(tab, gated=True)
        for old, new, why in (
                ("  status: clean", "  status: modified",
                 "env.txt does not record the build's clone at the record's commit and tree with no file modified"),
                ("0 differences", "1 differences", "env.txt does not record every file of the build with its record's sha256"),
                ("checked: 3 files", "checked: 2 files",
                 "env.txt does not record the three model files hashed against their registered sha256")):
            with self.subTest(why=why):
                self.setUp()
                self.env(old, new)
                self.assertEqual(self.gates(), [why])
                self.assertEqual(self.data["material"], [why])
                p = dict(NR.predictions(f, kn, True, self.data["material"]))
                self.assertEqual(p["1, the known negative holds"], f"not scored: {why}")
        # a gate that is not the material's leaves prediction 1 scored
        self.setUp()
        self.env("run: n1 ", "run: i1 ")
        self.assertEqual(len(self.gates()), 1)
        self.assertEqual(self.data["material"], [])
        p = dict(NR.predictions(f, kn, True, self.data["material"]))
        self.assertTrue(p["1, the known negative holds"].startswith("correct: 0 of 600"))

    def test_one_reason_across_the_square_is_a_gate(self):
        with mock.patch.object(NR, "common_reason", lambda attempts: ("its stream broke", 90, 100)):
            got = self.gates()
        self.assertEqual(len(got), 1)
        self.assertIn("90 of 100 first attempts answered do not count for one reason, 'its stream broke'", got[0])


class TheGrades(unittest.TestCase):
    def setUp(self):
        self.d = TG.scratch() / "n1_20261216_010000"
        self.d.mkdir()

    def put(self, text):
        (self.d / NR.GRADES).write_text(text)

    def test_refused_unless_whole_and_the_runs(self):
        g = {"run": self.d.name, "graded": [{"dir": "sq1", "arm": B4, "block": 0, "tag": ORDER[0], "attempt": 1}]}
        for setup, why in ((lambda: None, "n_grade.json is missing"), (lambda: self.put(""), "n_grade.json is empty"),
                           (lambda: self.put("  \n"), "n_grade.json is empty"),
                           (lambda: self.put("{"), "n_grade.json is not JSON"),
                           (lambda: self.put("[]"), "n_grade.json holds no list of grades"),
                           (lambda: self.put(json.dumps({**g, "run": "n1_other"})),
                            "n_grade.json grades run 'n1_other', not n1_20261216_010000"),
                           (lambda: self.put(json.dumps({**g, "graded": []})), "n_grade.json grades no response")):
            with self.subTest(why=why):
                (self.d / NR.GRADES).unlink(missing_ok=True)
                setup()
                try:
                    got, w = NR.read_grades(self.d)
                except Exception as e:  # noqa: BLE001 - a crash is not the refusal
                    self.fail(f"{type(e).__name__}: {e}")
                self.assertIsNone(got)
                self.assertTrue(w.startswith(why), w)
        self.put(json.dumps(g))
        got, w = NR.read_grades(self.d)
        self.assertEqual((got, w), (g, None))

    def test_grades_without_a_whole_key_are_refused(self):
        # a square record's block null, as analysis/n_grade.py wrote it before it read the block from "repeat"
        base = {"dir": "sq1", "arm": B4, "block": 0, "tag": ORDER[0], "attempt": 1}
        for k, v in (("block", None), ("block", "0"), ("block", True), ("attempt", None), ("dir", ""), ("arm", None),
                     ("tag", 3)):
            with self.subTest(key=k, value=v):
                self.put(json.dumps({"run": self.d.name, "graded": [base, {**base, k: v}]}))
                got, w = NR.read_grades(self.d)
                self.assertIsNone(got)
                self.assertIn("n_grade.json holds 1 grades without a whole key", w)
        self.put(json.dumps({"run": self.d.name, "graded": [base]}))
        self.assertEqual(NR.read_grades(self.d)[1], None)

    def test_every_counted_graded_request_needs_its_grade_of_its_own_text(self):
        kinds = {t: (META[t] or {}).get("kind") for t in ORDER}
        math_t = next(t for t in ORDER if kinds[t] == "math")
        code_t = next(t for t in ORDER if kinds[t] == "code")
        other_t = next(t for t in ORDER if kinds[t] not in NR.GRADED_KINDS)
        tab = {}
        for t in (math_t, code_t, other_t):
            tab[(B4, 0, t)] = {"round": "sq1", "arm": B4, "block": 0, "tag": t, "attempt": 1,
                               "row": {"content": f"the answer to {t}"}}

        def grade(t, text=None):
            return {"dir": "sq1", "arm": B4, "block": 0, "tag": t, "attempt": 1,
                    "content_sha256": NR.content_sha256({"content": text or f"the answer to {t}"})}
        g = {"graded": [grade(math_t), grade(code_t)]}
        self.assertIsNone(NR.grades_problem(g, tab, META))
        g = {"graded": [grade(math_t)]}
        self.assertEqual(NR.grades_problem(g, tab, META),
                         f"n_grade.json grades 1 of the 2 counted graded requests, not {B4} rep0 {code_t}")
        g = {"graded": [grade(math_t), grade(code_t, "another answer")]}
        self.assertEqual(NR.grades_problem(g, tab, META),
                         f"n_grade.json: 1 grades are of another answer text than their counted request's, the first "
                         f"{B4} rep0 {code_t}")
        self.assertEqual(set(NR.GRADED_KINDS), {"math", "code"})

    def test_a_grade_is_matched_to_its_counted_request(self):
        t = ORDER[0]
        tab = {(B4, 0, t): {"round": "sq1", "arm": B4, "block": 0, "tag": t, "attempt": 1},
               (B4, 3, t): {"round": "retry", "arm": B4, "block": 3, "tag": t, "attempt": 2},
               (A4(2), 1, t): {"round": "retry2", "arm": A4(2), "block": 1, "tag": t, "attempt": 3}}
        g = {"graded": [{"dir": "sq1", "arm": B4, "block": 0, "tag": t, "attempt": 1, "k": "a"},
                        {"dir": f"retry_{B4}_rep3", "arm": B4, "block": 3, "tag": t, "attempt": 2, "k": "b"},
                        {"dir": f"retry_{B4}_rep3", "arm": B4, "block": 3, "tag": t, "attempt": 1, "k": "first"},
                        {"dir": f"retry2_{A4(2)}_rep1", "arm": A4(2), "block": 1, "tag": t, "attempt": 3, "k": "c"},
                        {"dir": "sq1", "arm": A4(2), "block": 1, "tag": t, "attempt": 3, "k": "wrong round"}]}
        got = NR.counted_grades(g, tab)
        self.assertEqual({k: v["k"] for k, v in got.items()}, {(B4, 0, t): "a", (B4, 3, t): "b", (A4(2), 1, t): "c"})
        self.assertEqual([NR.round_of(x) for x in ("sq1", f"retry_{B4}_rep3", f"retry2_{B4}_rep3", "other")],
                         ["sq1", "retry", "retry2", None])


class TheDescribedStep(unittest.TestCase):
    def test_tokens_a_step_and_its_cost(self):
        tab = make_tab()
        for a in tab.values():
            r = a["row"]
            r["predicted_ms"] = 2000.0 if a["arm"] in (B4, B36) else 800.0
            if NR.DEPTH[a["arm"]]:
                r.update(log_draft_calls=500, log_accept_calls=400, log_gen_drafts=500, log_drafted=1000,
                         log_accepted=600)
        sc = NR.step_cost(NR.Data(tab, set(), ORDER))
        for arm in NR.MTP_ARMS:
            x = sc[arm]
            self.assertAlmostEqual(x["tokens_a_step"], 999 / 500)
            # a step's 800 / 500 ms over the baseline's 2000 / 1000 ms a token
            self.assertAlmostEqual(x["cost"], (800 / 500) / (2000 / 1000))
            self.assertEqual((x["requests"], x["draft_calls"], x["accept_calls"]), (600, 300000, 240000))
        tab[(A4(2), 0, ORDER[0])]["row"].pop("log_draft_calls")
        sc = NR.step_cost(NR.Data(tab, set(), ORDER))
        self.assertEqual(sc[A4(2)], {"lacks": 1, "requests": 600})
        self.assertIn("cost", sc[A4(3)])

    def test_the_first_k_tokens(self):
        t = ORDER[0]

        def row(n, steps):
            return {"predicted_n": n, "predicted_ms": steps[-1][1], "stream": {"steps": steps}}
        tab = {(B4, b, t): {"row": row(100, [[1, 10.0, 0, 0, 1], [50, 100.0, 0, 0, 2], [100, 300.0, 0, 0, 3]])}
               for b in range(NR.REPEATS)}
        tab.update({(B36, b, t): {"row": row(50, [[1, 10.0, 0, 0, 1], [50, 200.0, 0, 0, 2]])} for b in range(NR.REPEATS)})
        vals, _ = NR.Data(tab, set(), [t]).first_k(B4, B36)
        # k 50: 50 tokens in 100 ms against 50 in 200
        self.assertEqual(len(vals), NR.REPEATS)
        for v in vals.values():
            self.assertAlmostEqual(v, math.log(2.0))


class TheTextIdentityAndPooled(unittest.TestCase):
    def test_pooled_is_tokens_over_time_summed(self):
        tab = make_tab()
        gd = NR.Data(tab, set(), ORDER)
        keys = [(t, b) for t in ORDER for b in range(NR.REPEATS)]
        want = (sum(gd.row(B4, b, t)["predicted_n"] for t, b in keys) / sum(gd.row(B4, b, t)["predicted_ms"] for t, b in keys)) \
            / (sum(gd.row(B36, b, t)["predicted_n"] for t, b in keys) / sum(gd.row(B36, b, t)["predicted_ms"] for t, b in keys))
        self.assertAlmostEqual(NR.pooled(gd, (B4, B36), keys), want)
        self.assertIsNone(NR.pooled(gd, (B4, B36), []))


# ---- the report as a whole, on a square the runner wrote -------------------------------
def rewrite_rates(run_dir: Path, factor) -> None:
    """Every row's predicted_ms times factor(arm, block, tag), in each place the loader reads it: the row, its
    final timings, its stream's closing timings and every step's end."""
    for f in sorted((run_dir / "sq1").glob("*__rep*.json")):
        rec = json.loads(f.read_text())
        for r in rec.get("rows") or []:
            x = factor(rec["arm"], rec.get("block") if rec.get("block") is not None else rec.get("repeat"), r["tag"])
            r["predicted_ms"] = r["predicted_ms"] * x
            for t in (r.get("timings"), ((r.get("stream") or {}).get("closing") or {}).get("timings")):
                if isinstance(t, dict) and "predicted_ms" in t:
                    t["predicted_ms"] = t["predicted_ms"] * x
            for s in (r.get("stream") or {}).get("steps") or []:
                s[1] = s[1] * x
        f.write_text(json.dumps(rec))


FIXTURE_DIR = ROOT / "tests" / "fixtures" / "n_report_run" / "n1_20261217_000000"
FIXTURE_PATCHES = ROOT / "tests" / "fixtures" / "n_report_patches.json"
FIXTURE_REPORT = ROOT / "tests" / "fixtures" / "n_report_synthetic.md"


@contextlib.contextmanager
def fixture_patches(p: dict):
    """What the fixture's square is not of the registered run: the kit's build, files, argv and vCPUs, its two
    prompts, every gate passed, Phase I's run not read (tests.test_phase_n's NRunKit.patched and more)."""
    meta = {t: META[t] for t in p["tags"]}
    with contextlib.ExitStack() as s:
        s.enter_context(mock.patch.object(NR, "registered_files", lambda: {k: tuple(v) for k, v in p["reg"].items()}))
        s.enter_context(mock.patch.object(NR.H, "h_argv", lambda man, arm: p["argv"].get(arm)))
        s.enter_context(mock.patch.object(NR.H, "CPUS", tuple(p["cpus"])))
        s.enter_context(mock.patch.object(NR, "CLIENT_CPUS", p["client_cpus"]))
        s.enter_context(mock.patch.object(NR, "read_build", lambda: (p["build"], p["rec_sha"], None)))
        s.enter_context(mock.patch.object(NR, "phase_i_rows",
                                          mock.Mock(side_effect=SystemExit("Phase I's run is not the fixture's"))))
        s.enter_context(mock.patch.object(NR.H, "prompt_meta", lambda *a, **k: (list(p["tags"]), meta)))
        s.enter_context(mock.patch.object(NR, "gates", lambda run_dir, data: []))
        # the runner that wrote the fixture: a later change to bench/retest_runner.py is not the fixture's
        s.enter_context(mock.patch.object(NR, "runner_sha256", lambda: p["runner_sha256"]))
        yield


def fixture_main(run_dir) -> int:
    """n_report.py's main() on a copy of the fixture's run directory, under the fixture's patches."""
    p = json.loads(FIXTURE_PATCHES.read_text(encoding="utf-8"))
    with fixture_patches(p):
        return NR.main([str(run_dir)])


class TheReport(unittest.TestCase):
    """The whole report on a square in the real layout."""

    @classmethod
    def setUpClass(cls):
        cls.kit = TN.NRunKit()

    def run_report(self, d: Path, gated: bool | None = None, order=None):
        """main()'s exit status, standard output and standard error; the kit's patches, Phase I's run not read,
        and, when `order` is given, the prompt list cut to the kit's prompts and every gate passed."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as s:
            s.enter_context(self.kit.patched())
            s.enter_context(mock.patch.object(NR, "phase_i_rows",
                                              mock.Mock(side_effect=SystemExit("Phase I's run is not the kit's"))))
            if order is not None:
                meta = {t: META[t] for t in order}
                s.enter_context(mock.patch.object(NR.H, "prompt_meta", lambda *a, **k: (list(order), meta)))
                s.enter_context(mock.patch.object(NR, "gates", lambda run_dir, data: []))
            s.enter_context(contextlib.redirect_stdout(out))
            s.enter_context(contextlib.redirect_stderr(err))
            rc = NR.main([str(d)])
        return rc, out.getvalue(), err.getvalue()

    def test_it_reads_the_square_to_the_end_the_same_twice_and_gates_it(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stderr[-800:])
        rc, out, err = self.run_report(self.kit.dir)
        self.assertEqual(rc, 1, err[-2000:])
        self.assertEqual(err, "")
        self.assertIn("\nNo verdicts: ", out)
        self.assertIn("the driver did not write RUN_COMPLETE", out)
        for x in NR.MTP_ARMS:
            self.assertIn(f"- {x} against {NR.BASE[NR.MODEL[x]]}: 0 own crashes", out)
        self.assertIn("- 2 to 6: not scored: no verdicts in this run", out)
        self.assertIn("- 1, the known negative holds: ", out)
        self.assertIn("### Each Qwen4 arm against Phase I's arm of the same depth", out)
        self.assertIn("- not computed: Phase I's run is not the kit's", out)
        self.assertIn("- refused: n_grade.json is missing", out)
        rc2, out2, _ = self.run_report(self.kit.dir)
        self.assertEqual((rc2, out2), (rc, out))

    def test_its_verdicts_are_the_rates_ones(self):
        tags = self.kit.tags
        idx = {t: i for i, t in enumerate(tags)}
        for q1, want in ((1 / 1.1, "faster"), (1.1, "slower")):
            with self.subTest(want=want):
                d = self.kit.copy()
                # the time a token takes: each Qwen4 arm's q1 times Qwen3.6's; MTP twice as fast; a spread by block
                rewrite_rates(d, lambda a, b, t: (q1 if NR.MODEL[a] == "qwen4" else 1.0) * (0.5 if NR.DEPTH[a] else 1.0)
                              * (1 + 0.002 * (((b * 3 + idx[t] + IDX[a]) % 5) - 2)))
                rc, out, err = self.run_report(d, order=tags)
                self.assertEqual(err, "")
                self.assertEqual(rc, 1)                      # no grades
                self.assertIn(f"| Q1: {B4} against {B36} | 2 | 6 |", out)
                line = next(x for x in out.splitlines() if x.startswith(f"| Q1: {B4} against {B36} |"))
                self.assertTrue(line.endswith(f" | {want} |"), line)
                self.assertIn("## The known negative\n- holds: 0 of 12 judged pairs", out)
                for m in NP.MODELS:
                    # the fake server's depth 3 steps are shorter than its depth 2's: a 64-token response takes
                    # 280.9385 ms at depth 2 and 217.501 ms at depth 3, depth 2 over depth 3 0.7742
                    self.assertIn(f"- {NP.NAME[m]}: eligible depths 2, 3; the choice depth 2 more than 2 % slower; "
                                  f"setting MTP at depth 3", out)
                self.assertIn(f"- Q1 and Q3 together: {want}", out)
                (d / NR.GRADES).write_text(json.dumps({"run": d.name, "graded": [
                    {"dir": "sq1", "arm": B4, "block": 0, "tag": tags[0], "attempt": 1, "kind": "gsm8k",
                     "strict": True, "lenient": True}]}))
                rc, out2, _ = self.run_report(d, order=tags)
                self.assertEqual(rc, 0)
                self.assertNotIn("The grades were refused", out2)

    def test_a_crash_after_the_families_are_printed_leaves_nothing_on_standard_output(self):
        for exc in (KeyError("steps"), SystemExit("docs/weights/n_files.json: the architectures are x and y")):
            with self.subTest(exc=type(exc).__name__):
                with mock.patch.object(NR, "described", mock.Mock(side_effect=exc)):
                    try:
                        rc, out, err = self.run_report(self.kit.dir, order=self.kit.tags)
                    except SystemExit as e:
                        self.fail(f"main() let a SystemExit out: {e}")
                self.assertEqual(rc, NR.CRASHED)
                self.assertEqual(out, "")
                self.assertIn("n_report.py crashed: exit 3, not a report", err)
                self.assertIn(type(exc).__name__, err)

    def test_grades_that_are_not_the_runs_whole_are_refused(self):
        tags = self.kit.tags
        d = self.kit.copy()
        kinds = tuple(sorted({META[t]["kind"] for t in tags}))
        recs = {}
        for f in sorted((d / "sq1").glob("*__rep*.json")):
            r = json.loads(f.read_text())
            recs[(r["arm"], r["repeat"])] = r

        def grade(arm, b, t, block="b"):
            r = recs[(arm, b)]
            row = next(x for x in r["rows"] if x["tag"] == t)
            return {"dir": "sq1", "arm": arm, "block": b if block == "b" else block, "tag": t,
                    "attempt": row["attempt"], "kind": "gsm8k", "strict": True, "lenient": True,
                    "content_sha256": NR.content_sha256(row)}
        every = [grade(a, b, t) for (a, b) in sorted(recs) for t in tags]
        self.assertEqual(len(every), 72)
        for graded, rc_want, why in (
                (every, 0, None),
                (every[:-1], 1, "n_grade.json grades 71 of the 72 counted graded requests"),
                ([dict(x, block=None) if x["dir"] == "sq1" else x for x in every], 1,
                 "n_grade.json holds 72 grades without a whole key")):
            with self.subTest(why=why):
                (d / NR.GRADES).write_text(json.dumps({"run": d.name, "graded": graded}))
                with mock.patch.object(NR, "GRADED_KINDS", kinds):
                    rc, out, err = self.run_report(d, order=tags)
                self.assertEqual(err, "")
                self.assertEqual(rc, rc_want)
                if why:
                    self.assertIn(f"\nThe grades were refused: {why}", out)
                else:
                    self.assertNotIn("The grades were refused", out)
                    self.assertIn(f"- {B4}: GSM8K strict 12 and lenient 12 of 12", out)

    def test_a_square_record_whose_repeat_is_not_its_block_is_refused(self):
        d = self.kit.copy()
        f = d / "sq1" / f"{B36}__rep2.json"
        r = json.loads(f.read_text())
        self.assertEqual(r["repeat"], 2)
        r["repeat"] = 4
        f.write_text(json.dumps(r))
        with self.kit.patched():
            data = NR.load(d)
        self.assertIn(f"sq1/{B36}__rep2.json records repeat 4, not 2", data["problems"])
        with self.kit.patched():
            self.assertEqual([x for x in NR.load(self.kit.dir)["problems"] if "records repeat" in x], [])

    def test_the_retry_rounds_replace_an_attempt_that_did_not_count(self):
        d = self.kit.copy()
        t1, t2 = self.kit.tags
        man = json.loads((d / "sq1" / "manifest.json").read_text())

        def sq1(arm, b):
            return d / "sq1" / f"{arm}__rep{b}.json"

        def broken(row):
            row = json.loads(json.dumps(row))
            row["stream"]["answered"] = False
            return row

        def retry(rnd, arm, b, tag, row, attempt, block=None):
            rec = json.loads(sq1(arm, b).read_text())
            sub = d / f"{rnd}_{arm}_rep{b}"
            sub.mkdir()
            # as bench/run_d.sh's n_retry_round runs it: the one arm, one repeat, cyclic, its block and its tags
            one = {k: ({arm: v[arm]} if isinstance(v, dict) and set(v) == set(ARMS) else v) for k, v in man.items()}
            (sub / "manifest.json").write_text(json.dumps({**one, "order_mode": "cyclic", "repeats": 1, "block": b,
                                                           "only_tags": [tag]}))
            rec.update(rows=[dict(row, attempt=attempt)], block=b if block is None else block, repeat=0, crashed=[])
            (sub / f"{arm}__rep0.json").write_text(json.dumps(rec))

        def first(arm, b, tag):
            rec = json.loads(sq1(arm, b).read_text())
            row = next(x for x in rec["rows"] if x["tag"] == tag)
            rec["rows"] = [broken(x) if x["tag"] == tag else x for x in rec["rows"]]
            sq1(arm, b).write_text(json.dumps(rec))
            return row
        # A36(2) block 3: counted in the first retry round; B4 block 1: in the second, its first retry broken too
        good = first(A36(2), 3, t1)
        retry("retry", A36(2), 3, t1, good, 1)          # a retry invocation numbers its attempts from 1
        good = first(B4, 1, t2)
        retry("retry", B4, 1, t2, broken(good), 2)
        retry("retry2", B4, 1, t2, good, 3)
        # a retry record of another block than its directory's
        retry("retry", A4(3), 5, t1, json.loads(sq1(A4(3), 5).read_text())["rows"][0], 2, block=4)
        with self.kit.patched():
            data = NR.load(d)
        tab = NR.table(data["attempts"])
        self.assertEqual((tab[(A36(2), 3, t1)]["round"], tab[(A36(2), 3, t1)]["attempt"]), ("retry", 1))
        self.assertEqual((tab[(B4, 1, t2)]["round"], tab[(B4, 1, t2)]["attempt"]), ("retry2", 3))
        self.assertEqual(tab[(A4(3), 5, t1)]["round"], "sq1")
        whys = {(a["round"], a["arm"], a["block"], a["tag"], a["attempt"]): a["why"] for a in data["attempts"]}
        self.assertIn("its stream was not answered", whys[("sq1", A36(2), 3, t1, 1)])
        self.assertIn("its stream was not answered", whys[("retry", B4, 1, t2, 2)])
        self.assertEqual(whys[("retry2", B4, 1, t2, 3)], "")
        self.assertIn(f"retry_{A4(3)}_rep5/{A4(3)}__rep0.json records block 4, not 5", data["problems"])
        self.assertEqual([x for x in data["problems"] if "hashed other model files than sq1" in x], [])
        # the retry's manifest in n_retry_round's shape: nothing but the kit's own fields differs from the registration
        sub = f"retry_{A36(2)}_rep3"
        mine = sorted(re.match(rf"{sub} manifest (\S+) is", x).group(1) for x in data["problems"]
                      if x.startswith(f"{sub} manifest "))
        self.assertEqual([k for k in mine if k not in ("threads", "pin_cpus", "port")], [], mine)
        self.assertEqual([x for x in data["problems"] if x.startswith(f"{sub} ") and " manifest " not in x], [])
        # the grades of the counted attempts, matched by their round's directory
        g = {"graded": [{"dir": f"retry_{A36(2)}_rep3", "arm": A36(2), "block": 3, "tag": t1, "attempt": 1, "k": "r"},
                        {"dir": f"retry2_{B4}_rep1", "arm": B4, "block": 1, "tag": t2, "attempt": 3, "k": "r2"},
                        {"dir": "sq1", "arm": A36(2), "block": 3, "tag": t1, "attempt": 1, "k": "first"}]}
        got = NR.counted_grades(g, tab)
        self.assertEqual({k: v["k"] for k, v in got.items()}, {(A36(2), 3, t1): "r", (B4, 1, t2): "r2"})

    def test_the_committed_fixture_is_the_reports_under_any_hash_seed(self):
        """tests/fixtures/n_report_run (a square the runner wrote, its rates rewritten, with its grades;
        tests/make_n_report_fixture.py) gives tests/fixtures/n_report_synthetic.md byte for byte, here and in a
        process of its own under another PYTHONHASHSEED."""
        import os
        import subprocess
        d = TG.scratch() / FIXTURE_DIR.name
        shutil.copytree(FIXTURE_DIR, d)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = fixture_main(d)
        self.assertEqual((rc, err.getvalue()), (0, ""))
        want = FIXTURE_REPORT.read_text(encoding="utf-8")
        self.assertEqual(out.getvalue(), want)
        code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import tests.test_n_report as T; "
                f"sys.exit(T.fixture_main(sys.argv[1]))")
        for seed in ("0", "4242"):
            p = subprocess.run([sys.executable, "-c", code, str(d)], cwd=ROOT, capture_output=True, text=True,
                               timeout=600, env={**os.environ, "PYTHONHASHSEED": seed})
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            self.assertEqual(p.stdout, want, seed)

    def test_a_crash_of_the_report_is_its_own_status(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(NR, "load", lambda d: {}), mock.patch.object(NR, "reading", mock.Mock(
                side_effect=KeyError("rows"))), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(NR.main(["x"]), NR.CRASHED)
        self.assertIn("n_report.py crashed: exit 3, not a report", err.getvalue())
        self.assertIn("KeyError", err.getvalue())
        self.assertEqual(NR.CRASHED, 3)
        with mock.patch.object(NR, "load", mock.Mock(side_effect=SystemExit("x/sq1/manifest.json is missing"))), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(NR.main(["x"]), 1)
        with contextlib.redirect_stderr(err):
            self.assertEqual(NR.main([]), 2)
            self.assertEqual(NR.main(["-x"]), 2)


if __name__ == "__main__":
    unittest.main()
