"""analysis/v_judge.py: Phase V's control, verdicts, decisions and prediction scores (PREREGISTRATION.md, Phase V).

The data are built here in the shape analysis/v_report.py's loader returns, with the fields the runner records, over
six made-up prompts; every expected value is worked out from the registered text. Each request of an arm-run starts
at 0 s and ends at 10 s, so an arm-run's full-load rate is its tokens over 10 s.
"""
from __future__ import annotations

import math
import statistics as st
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import s_judge as SJ  # noqa: E402
import v_judge as J  # noqa: E402
import v_predictions as V  # noqa: E402

TAGS = ["m1", "m2", "c1", "c2", "o1", "o2"]
LOOP = "ab" * 1000                      # a repeated unit of two characters, well over the threshold


def A(depth: int, cond: str = "c2") -> str:
    return V.arm(depth, cond)


AA = {c: (V.aa_arm(c, 1), V.aa_arm(c, 2)) for c in V.AA_CONDITIONS}
# tokens a request by depth (0: no speculation), the same at every condition unless given
TOKENS = {0: 1000, 1: 1200, 2: 1500, 3: 1400}


def request(arm: str, tag: str, i: int, n: int) -> dict:
    cond, depth = J.ARM_OF[arm]
    drafted, accepted = (200, 150) if depth else (0, 0)
    return {"tag": tag, "predicted_n": n, "predicted_ms": 1000.0, "finish_reason": "length", "content": "the answer",
            "reasoning_content": "thinking" if J.THINKS[cond] else "", "t_start": 0.0, "t_end": 10.0,
            "slot": i % V.LEVEL.get(cond, V.AA_LEVEL), "draft_n": drafted, "draft_n_accepted": accepted}


def make(tokens: dict | None = None, per_arm: dict | None = None, tags: list[str] = TAGS) -> dict:
    """Every arm and sub-block of the schedule. tokens: {depth: tokens a request}; per_arm: {(arm, sub): tokens}
    over it."""
    tokens = {**TOKENS, **(tokens or {})}
    data = {"order": list(tags), "material": [], "runs": {}, "counted": {}, "tab": {}, "crashes": []}
    for x in V.schedule():
        for arm in x["arms"]:
            s = x["sub"]
            n = (per_arm or {}).get((arm, s), tokens[J.ARM_OF[arm][1]])
            rows = [request(arm, t, i, n) for i, t in enumerate(tags)]
            data["counted"][(arm, s)] = "sq1"
            data["runs"][("sq1", arm, s)] = {"ok": True, "why": None, "tokens": 600, "res": {"rows": rows}}
    return data


def rows(data: dict, arm: str, s: int) -> list[dict]:
    return data["runs"][("sq1", arm, s)]["res"]["rows"]


def uncount(data: dict, arm: str, s: int) -> None:
    del data["counted"][(arm, s)]


def crashes(arm: str, n: int) -> list[dict]:
    return [{"arm": arm, "class": "D", "crash": {"kernel_log_read": True}} for _ in range(n)]


def comp(j: dict, family: str, cond: str, top: int) -> dict:
    return J.find(j["comparisons"], family, cond, top)


def scored(j: dict) -> dict:
    return {(p["n"], p["what"]): p["held"] for p in j["predictions"]}


class TheDesign(unittest.TestCase):
    def test_the_arms_their_conditions_and_sub_blocks(self):
        self.assertEqual(len(J.ARMS), 20)
        self.assertEqual(set(J.ARM_OF), set(J.ARMS))
        self.assertEqual({J.SUBS[J.ARM_OF[a][0]] for a in V.ARMS}, {8})
        self.assertEqual({J.SUBS[J.ARM_OF[a][0]] for a in V.AA_ARMS}, {4})

    def test_the_levels_are_phase_ss_two_and_four_in_flight_levels(self):
        self.assertEqual((V.E_LEVEL, V.N_LEVEL), (SJ.S.E_LEVEL, SJ.S.N_LEVEL))


class TheComparisons(unittest.TestCase):
    def test_every_condition_has_its_five_and_their_ratios(self):
        j = J.judge(make())
        self.assertEqual(len(j["comparisons"]), 20)
        self.assertFalse(j["gated"])
        for cond in V.CONDITIONS:
            for family, top, ratio in (("E", 1, 1.2), ("E", 2, 1.5), ("E", 3, 1.4), ("L", 1, 0.8),
                                       ("U", 2, 15 / 14)):
                with self.subTest(cond=cond, family=family, top=top):
                    c = comp(j, family, cond, top)
                    self.assertEqual((c["judged"], c["why"], c["subs"]), (True, None, list(range(8))))
                    self.assertAlmostEqual(math.exp(c["m"]), ratio)
            self.assertTrue(comp(j, "E", cond, 3)["eligible"])
            self.assertTrue(comp(j, "L", cond, 1)["shown"])
            u = comp(j, "U", cond, 2)
            self.assertEqual((u["shown"], u["within"]), (False, True))
            self.assertEqual(j["conditions"][cond]["depth"], 2)
        self.assertEqual([j["conditions"][c]["borne_out"] for c in ("c2", "c4")], [True, True])

    def test_faster_is_not_eligible_below_one_percent_and_slower_needs_more_than_two(self):
        # depth 1 over no speculation 1.005, and depth 1 over depth 2 0.99
        j = J.judge(make(tokens={1: 1005}))
        e = comp(j, "E", "c2", 1)
        self.assertEqual((e["shown"], e["eligible"]), (True, False))
        j = J.judge(make(tokens={1: 1485}))
        low = comp(j, "L", "c2", 1)
        self.assertEqual((low["shown"], low["within"]), (False, True))

    def test_a_comparison_needs_four_sub_blocks_of_both_arms(self):
        d = make()
        for s in range(5):
            uncount(d, A(3, "c4"), s)
        j = J.judge(d)
        c = comp(j, "E", "c4", 3)
        self.assertEqual((c["judged"], c["why"]), (False, "3 sub-blocks counted for both arms, fewer than 4"))
        self.assertIsNone(j["conditions"]["c4"]["depth"])
        self.assertEqual(comp(j, "E", "c4", 2)["judged"], True)
        uncount(d, A(3, "c4"), 5)
        self.assertEqual(comp(J.judge(d), "E", "c4", 3)["why"], "2 sub-blocks counted for both arms, fewer than 4")

    def test_a_repeated_response_removes_nothing_and_is_given_beside(self):
        d = make()
        # depth 2's arm-run in sub-block 0 at c2 both loops and runs twice as fast: kept in the estimate, left out
        # of the "without"
        for r in rows(d, A(2, "c2"), 0):
            r.update(predicted_n=3000, content=LOOP, predicted_ms=1000.0)
        j = J.judge(d)
        c = comp(j, "E", "c2", 2)
        self.assertEqual(c["subs"], list(range(8)))
        self.assertAlmostEqual(math.exp(c["m"]), 1.5 * 2 ** (1 / 8))
        self.assertEqual(c["without"]["subs"], list(range(1, 8)))
        self.assertAlmostEqual(math.exp(c["without"]["m"]), 1.5)
        self.assertEqual(j["conditions"]["c2"]["collapses"][2]["repeat"], len(TAGS))
        self.assertEqual({(h["arm"], h["sub"]) for h in j["collapses"]}, {(A(2, "c2"), 0)})

    def test_short_responses_are_listed_and_kept(self):
        d = make()
        rows(d, A(0, "c4"), 2)[0]["predicted_n"] = 5
        j = J.judge(d)
        self.assertEqual(j["short"], [(A(0, "c4"), 2, "m1", 5)])
        self.assertTrue(comp(j, "E", "c4", 2)["judged"])


# Student's t, two-sided, at families E's 99.58 % and L's and U's 97.5 %, integrated from the density apart from the
# code: {degrees of freedom: (E, L and U)}
T = {7: (4.174314971, 2.841244249), 6: (4.485767631, 2.968686684), 3: (7.939750734, 4.176534846)}
# depth 2's tokens by sub-block at two in flight, thinking on: a spread, so the intervals have a width
SPREAD = {(A(2, "c2"), s): 1500 + 10 * s for s in range(8)}


def by_hand(logs: list[float], t: float) -> tuple[float, float, float]:
    m, se = st.fmean(logs), st.stdev(logs) / math.sqrt(len(logs))
    return m, m - t * se, m + t * se


class TheIntervals(unittest.TestCase):
    def logs(self, subs) -> dict:
        two = [1500 + 10 * s for s in subs]
        return {("E", 2): [math.log(x / 1000) for x in two], ("L", 1): [math.log(1200 / x) for x in two],
                ("U", 2): [math.log(x / 1400) for x in two]}

    def check(self, got: dict, family: str, logs: list[float]):
        t = T[len(logs) - 1][0 if family == "E" else 1]
        m, lo, hi = by_hand(logs, t)
        self.assertAlmostEqual(got["m"], m, places=9)
        self.assertAlmostEqual(got["lo"], lo, places=8)
        self.assertAlmostEqual(got["hi"], hi, places=8)

    def test_family_e_at_99_58_and_l_and_u_at_97_5_two_sided(self):
        j = J.judge(make(per_arm=SPREAD))
        for (family, top), logs in self.logs(range(8)).items():
            with self.subTest(family=family):
                c = comp(j, family, "c2", top)
                self.assertEqual(c["df"], 7)
                self.check(c, family, logs)

    def test_the_intervals_without_are_at_the_familys_own_level(self):
        d = make(per_arm=SPREAD)
        for r in rows(d, A(2, "c2"), 0):
            r["content"] = LOOP
        j = J.judge(d)
        for (family, top), logs in self.logs(range(1, 8)).items():
            with self.subTest(family=family):
                self.check(comp(j, family, "c2", top)["without"], family, logs)


class TheBoundaries(unittest.TestCase):
    def test_four_sub_blocks_of_both_arms_are_enough(self):
        d = make()
        for s in range(4):
            uncount(d, A(3, "c4"), s)
        c = comp(J.judge(d), "E", "c4", 3)
        self.assertEqual((c["judged"], c["subs"], c["df"]), (True, [4, 5, 6, 7], 3))

    def test_a_response_of_31_tokens_is_listed_and_one_of_32_is_not(self):
        d = make()
        rows(d, A(0, "c4"), 2)[0]["predicted_n"] = 31
        rows(d, A(1, "c4"), 2)[0]["predicted_n"] = 32
        self.assertEqual(J.judge(d)["short"], [(A(0, "c4"), 2, "m1", 31)])

    def test_the_controls_ratio_is_name_2_over_name_1(self):
        j = J.judge(make(per_arm={(AA["aa"][1], s): 1009 for s in range(4)}))
        self.assertAlmostEqual(math.exp(j["control"]["aa"]["m"]), 1.009)


class TheRepeatedResponses(unittest.TestCase):
    def test_the_acceptance_rule_marks_from_depth_2(self):
        d = make()
        for depth in (1, 2):
            for r in rows(d, A(depth, "c2"), 1):
                r["timings"] = {"draft_n": 300, "draft_n_accepted": 290}
        j = J.judge(d)
        self.assertEqual({(h["arm"], h["sub"], h["rule"]) for h in j["collapses"]}, {(A(2, "c2"), 1, "acceptance")})
        self.assertEqual(j["conditions"]["c2"]["collapses"][2], {"repeat": 0, "acceptance": len(TAGS)})
        self.assertEqual(comp(j, "E", "c2", 2)["without"]["subs"], [0, 2, 3, 4, 5, 6, 7])
        self.assertEqual(comp(j, "E", "c4", 2)["without"]["subs"], list(range(8)))

    def test_without_drops_an_mtp_arms_sub_blocks_and_keeps_the_baselines(self):
        d = make()
        rows(d, A(0, "c2"), 3)[0]["content"] = LOOP
        rows(d, A(1, "c2"), 5)[0]["content"] = LOOP
        j = J.judge(d)
        self.assertEqual({(h["arm"], h["sub"]) for h in j["collapses"]}, {(A(0, "c2"), 3), (A(1, "c2"), 5)})
        all8, no5 = list(range(8)), [0, 1, 2, 3, 4, 6, 7]
        for family, top, want in (("E", 1, no5), ("E", 2, all8), ("E", 3, all8), ("L", 1, no5), ("U", 2, all8)):
            with self.subTest(family=family, top=top):
                self.assertEqual(comp(j, family, "c2", top)["without"]["subs"], want)

    def test_each_conditions_counts_are_its_own(self):
        d = make()
        for r in rows(d, A(2, "c4"), 1):
            r["content"] = LOOP
        j = J.judge(d)
        none = {"repeat": 0, "acceptance": 0}
        self.assertEqual(j["conditions"]["c4"]["collapses"][2], {"repeat": len(TAGS), "acceptance": 0})
        for cond in ("c2", "c2-off", "c4-off"):
            self.assertEqual(j["conditions"][cond]["collapses"], {k: none for k in V.KEYS})


class TheControl(unittest.TestCase):
    def control(self, ratio: float, cond: str = "aa") -> dict:
        one, two = AA[cond]
        per = {(two, s): round(1000 * ratio) for s in range(4)}
        return J.judge(make(per_arm=per))

    def test_within_the_band_holds_and_outside_fails(self):
        for ratio, holds in ((1.0, True), (0.991, True), (1.009, True), (1.012, False), (0.988, False)):
            with self.subTest(ratio=ratio):
                self.assertIs(self.control(ratio)["control"]["aa"]["holds"], holds)

    def test_a_failed_control_withholds_its_thinking_modes_conditions_alone(self):
        for cond, out, kept in (("aa", ("c2", "c4"), ("c2-off", "c4-off")),
                                ("aa-off", ("c2-off", "c4-off"), ("c2", "c4"))):
            with self.subTest(cond=cond):
                j = self.control(1.05, cond)
                for c in out:
                    self.assertFalse(any(x["judged"] for x in j["comparisons"] if x["cond"] == c))
                    self.assertIsNone(j["conditions"][c]["depth"])
                    self.assertIn("the control with", j["conditions"][c]["why"][0])
                for c in kept:
                    self.assertTrue(all(x["judged"] for x in j["comparisons"] if x["cond"] == c))
                    self.assertEqual(j["conditions"][c]["depth"], 2)

    def test_a_sub_block_short_of_either_name_cannot_be_estimated(self):
        for name in AA["aa"]:
            d = make()
            uncount(d, name, 3)
            j = J.judge(d)
            self.assertEqual((j["control"]["aa"]["holds"], j["control"]["aa"]["subs"]), (None, 3))
            self.assertEqual(comp(j, "E", "c2", 2)["why"], "the control with thinking on cannot be estimated")
            self.assertIsNone(j["conditions"]["c2"]["depth"])
            self.assertTrue(comp(j, "E", "c2-off", 2)["judged"])


class TheReasoningRule(unittest.TestCase):
    def test_reasoning_text_with_thinking_off_withholds_both_thinking_off_conditions(self):
        for arm in (A(1, "c4-off"), AA["aa-off"][0]):
            with self.subTest(arm=arm):
                d = make()
                rows(d, arm, 1)[3]["reasoning_content"] = "hm"
                j = J.judge(d)
                self.assertEqual(j["reasoning"], [("sq1", arm, 1, "c2")])
                for c in ("c2-off", "c4-off"):
                    self.assertEqual({x["why"] for x in j["comparisons"] if x["cond"] == c},
                                     {"a response with thinking off holds reasoning text"})
                    self.assertIsNone(j["conditions"][c]["depth"])
                for c in ("c2", "c4"):
                    self.assertEqual(j["conditions"][c]["depth"], 2)

    def test_reasoning_text_with_thinking_on_is_as_it_should_be(self):
        self.assertEqual(J.judge(make())["reasoning"], [])

    def test_an_arm_run_not_counted_is_read_too(self):
        d = make()
        arm = A(1, "c4-off")
        d["runs"][("retry", arm, 1)] = {"ok": False, "why": "x", "tokens": 0,
                                        "res": {"rows": [dict(rows(d, arm, 1)[3], reasoning_content="hm")]}}
        d["runs"][("retry2", arm, 1)] = {"ok": False, "why": "no record", "tokens": 0, "res": None}
        j = J.judge(d)
        self.assertEqual(j["reasoning"], [("retry", arm, 1, "c2")])
        for c in ("c2-off", "c4-off"):
            self.assertFalse(any(x["judged"] for x in j["comparisons"] if x["cond"] == c))


class TheCrashRule(unittest.TestCase):
    def test_an_arm_whose_crashes_exceed_its_share_fails(self):
        d = make()
        d["crashes"] = crashes(A(2, "c4"), 6)
        j = J.judge(d)
        self.assertEqual(j["failing"], {A(2, "c4")})
        self.assertEqual(comp(j, "E", "c4", 2)["why"], f"{A(2, 'c4')} failing the crash rule")
        self.assertEqual(comp(j, "E", "c2", 2)["judged"], True)
        self.assertEqual(j["conditions"]["c4"]["failing"], {2})

    def test_the_controls_crashes_are_not_the_baselines(self):
        d = make()
        d["crashes"] = crashes(AA["aa"][0], 6)
        j = J.judge(d)
        self.assertEqual(j["failing"], set())
        self.assertTrue(all(x["base"] == 0 for x in j["crash"].values()))


class TheGate(unittest.TestCase):
    def test_a_gated_run_judges_nothing(self):
        j = J.judge(make(), ["a reason"])
        self.assertTrue(j["gated"])
        self.assertFalse(any(x["judged"] for x in j["comparisons"]))
        self.assertEqual({c["depth"] for c in j["conditions"].values()}, {None})
        d = make()
        d["material"] = ["the build is not the registered one"]
        self.assertEqual(J.judge(d)["why_gated"], ["the build is not the registered one"])


# the list as the registration gives it, in its order
WHAT = [(1, "the controls hold")] + \
    [(2, f"E at {c}: depth {d} faster than no speculation")
     for c, ds in (("c2", (1, 2, 3)), ("c4", (1, 2, 3)), ("c2-off", (1, 2, 3)), ("c4-off", (2, 3))) for d in ds] + \
    [(2, "E at c4-off: depth 1")] + \
    [(3, f"at {c}, depth 2 over no speculation, within {r}")
     for c, r in (("c2", "1.19 to 1.25"), ("c4", "1.15 to 1.22"), ("c2-off", "1.09 to 1.44"),
                  ("c4-off", "1.04 to 1.42"))] + \
    [(4, x) for c, r in (("c2", "0.94 to 0.97"), ("c4", "0.91 to 0.95"), ("c4-off", "0.88 to 0.96"))
     for x in (f"L at {c}: depth 1 shown more than 2 % slower than depth 2", f"L at {c}: the estimate within {r}")] + \
    [(4, "L at c2-off")] + \
    [(5, x) for c, r in (("c2", "1.03 to 1.06"), ("c4", "0.99 to 1.02"), ("c2-off", "0.97 to 1.08"))
     for x in (f"U at {c}: depth 2 not shown more than 2 % slower than depth 3", f"U at {c}: the estimate within {r}")] + \
    [(5, "U at c4-off"), (6, "depth 2 borne out at c2"), (6, "depth 2 borne out at c4"), (6, "the depth with thinking off")]


class ThePredictions(unittest.TestCase):
    def test_the_registered_list_reads(self):
        reg = J.registered_predictions()
        self.assertEqual(reg["e"], {"c2": (1.19, 1.25), "c4": (1.15, 1.22), "c2-off": (1.09, 1.44),
                                    "c4-off": (1.04, 1.42)})
        self.assertEqual(reg["l"], {"c2": (0.94, 0.97), "c4": (0.91, 0.95), "c4-off": (0.88, 0.96)})
        self.assertEqual(reg["u"], {"c2": (1.03, 1.06), "c4": (0.99, 1.02), "c2-off": (0.97, 1.08)})

    def test_an_edited_line_stops_the_scoring(self):
        text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        self.assertIsNone(J.registered_predictions(text.replace("Depth 2 is borne out with", "Depth 2 is borne with")))
        self.assertIsNone(J.registered_predictions(text.replace("## Phase V:", "## Phase X:")))

    def test_each_prediction_is_scored_both_ways(self):
        # depth 2 1.22 times the baseline, depth 1 0.95 of depth 2, depth 3 0.96 of depth 2: every range that the
        # list gives for c2 holds; at c4 depth 2 1.22 holds and L's 0.95 holds
        good = {0: 1000, 1: 1159, 2: 1220, 3: 1180}
        got = scored(J.judge(make(tokens=good)))
        self.assertIs(got[(1, "the controls hold")], True)
        self.assertIs(got[(3, "at c2, depth 2 over no speculation, within 1.19 to 1.25")], True)
        self.assertIs(got[(3, "at c4, depth 2 over no speculation, within 1.15 to 1.22")], True)
        self.assertIs(got[(4, "L at c2: depth 1 shown more than 2 % slower than depth 2")], True)
        self.assertIs(got[(4, "L at c2: the estimate within 0.94 to 0.97")], True)
        self.assertIs(got[(5, "U at c2: depth 2 not shown more than 2 % slower than depth 3")], True)
        self.assertIs(got[(5, "U at c2: the estimate within 1.03 to 1.06")], True)
        self.assertIs(got[(6, "depth 2 borne out at c2")], True)
        for d in (1, 2, 3):
            self.assertIs(got[(2, f"E at c2: depth {d} faster than no speculation")], True)
        self.assertIsNone(got[(2, "E at c4-off: depth 1")])
        bad = scored(J.judge(make(tokens={0: 1000, 1: 990, 2: 995, 3: 1100})))
        self.assertIs(bad[(3, "at c2, depth 2 over no speculation, within 1.19 to 1.25")], False)
        self.assertIs(bad[(2, "E at c2: depth 1 faster than no speculation")], False)
        self.assertIs(bad[(4, "L at c2: depth 1 shown more than 2 % slower than depth 2")], False)
        self.assertIs(bad[(5, "U at c2: depth 2 not shown more than 2 % slower than depth 3")], False)
        self.assertIs(bad[(6, "depth 2 borne out at c2")], False)

    def test_the_list_scored_is_the_registrations_in_its_order(self):
        j = J.judge(make())
        got = [(p["n"], p["what"]) for p in j["predictions"]]
        self.assertEqual(got, WHAT)
        unpredicted = {p["what"] for p in j["predictions"] if p["why"] == "not predicted"}
        self.assertEqual(unpredicted, {"E at c4-off: depth 1", "L at c2-off", "U at c4-off",
                                       "the depth with thinking off"})
        self.assertEqual([p["what"] for p in j["predictions"] if p["held"] is None and p["what"] not in unpredicted], [])

    def test_a_range_is_scored_on_the_estimate_rounded_half_up(self):
        # 1.254 rounds to 1.25, the range's upper end
        by = scored(J.judge(make(tokens={2: 1254})))
        self.assertIs(by[(3, "at c2, depth 2 over no speculation, within 1.19 to 1.25")], True)
        # an estimate of 1.209 whose interval reaches below 1.19
        per = {(A(2, "c2"), s): 1170 if s % 2 == 0 else 1250 for s in range(8)}
        j = J.judge(make(per_arm=per))
        self.assertLess(math.exp(comp(j, "E", "c2", 2)["lo"]), 1.19)
        self.assertIs(scored(j)[(3, "at c2, depth 2 over no speculation, within 1.19 to 1.25")], True)

    def test_a_direction_of_family_e_is_faster_not_eligible(self):
        by = scored(J.judge(make(tokens={1: 1005})))
        self.assertIs(by[(2, "E at c2: depth 1 faster than no speculation")], True)

    def test_a_condition_without_a_decision_is_not_scored_as_borne_out(self):
        d = make()
        for s in range(5):
            uncount(d, A(3, "c4"), s)
        got = {(p["n"], p["what"]): p for p in J.judge(d)["predictions"]}
        self.assertEqual((got[(6, "depth 2 borne out at c4")]["held"], got[(6, "depth 2 borne out at c4")]["why"]),
                         (None, "no decision at c4"))
        self.assertIs(got[(6, "depth 2 borne out at c2")]["held"], True)

    def test_the_controls_are_named_by_their_thinking_mode(self):
        d = make()
        uncount(d, AA["aa"][0], 0)
        first = J.judge(d)["predictions"][0]
        self.assertEqual(first["why"], "the control with thinking on cannot be estimated")
        first = J.judge(make(per_arm={(AA["aa-off"][1], s): 1100 for s in range(4)}))["predictions"][0]
        self.assertEqual((first["held"], first["got"]), (False, "thinking on holds, thinking off fails"))

    def test_what_is_not_judged_is_not_scored(self):
        one, two = AA["aa-off"]
        got = J.judge(make(per_arm={(two, s): 1100 for s in range(4)}))
        by = scored(got)
        self.assertIs(by[(1, "the controls hold")], False)
        self.assertIsNone(by[(3, "at c2-off, depth 2 over no speculation, within 1.09 to 1.44")])
        self.assertIsNotNone(by[(3, "at c2, depth 2 over no speculation, within 1.19 to 1.25")])
        why = {p["why"] for p in got["predictions"] if "c4-off" in p["what"] and p["why"] != "not predicted"}
        self.assertEqual(why, {"the control with thinking off fails"})
        d = make()
        uncount(d, one, 0)
        self.assertEqual(scored(J.judge(d))[(1, "the controls hold")], None)
        d = make()
        d["material"] = ["the file is not the registered one"]
        self.assertIsNone(scored(J.judge(d))[(1, "the controls hold")])


if __name__ == "__main__":
    unittest.main()
