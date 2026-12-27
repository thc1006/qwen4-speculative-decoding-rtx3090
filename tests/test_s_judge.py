"""analysis/s_judge.py: Phase S's verdicts, decisions and prediction scores (PREREGISTRATION.md, Phase S).

The data are built here in the shape analysis/s_report.py's load() returns, with the fields the runner records,
over six made-up prompts; every expected value is worked out from the registered text. The other Phase S report
tests take the same data from here.
"""
from __future__ import annotations

import datetime as dt
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import s_judge as J  # noqa: E402
import s_predictions as S  # noqa: E402

TAGS = ["m1", "m2", "c1", "c2", "o1", "o2"]
META = {t: {"kind": k} for t, k in zip(TAGS, ("math", "math", "code", "code", "qa", "qa"))}
ARMS = list(S.ARMS)
EPOCH = dt.datetime(2026, 12, 28, 10, 0, 0, tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
LOOP = "ab" * 1000                      # a repeated unit of two characters, well over the threshold


def A(depth: int, cond: str = "on") -> str:
    return S.arm(depth, cond)


def request(arm: str, tag: str, i: int, n: int) -> dict:
    cond, depth = J.ARM_OF[arm]
    drafted, accepted = (200, 150) if depth else (0, 0)
    return {"tag": tag, "predicted_n": n, "predicted_ms": 1000.0, "finish_reason": "length",
            "content": "the answer", "reasoning_content": "" if cond == "off" else "thinking",
            "t_start": 0.0, "t_end": 10.0, "slot": i % S.LEVEL[cond], "attempt": 1, "server_instance": 1,
            "prompt_n": 100, "draft_n": drafted, "draft_n_accepted": accepted,
            "timings": {"draft_n": drafted, "draft_n_accepted": accepted},
            "log_acc_per_pos": [0.75, 0.5, 0.25][:depth] or None,
            "log_draft_calls": 500 if depth and S.LEVEL[cond] == 1 else None,
            "stream": {"steps": [[1, 0.001, 0, 0, 100.0]]}}


def record(arm: str, s: int, rows: list[dict], k: int) -> dict:
    """An arm-run's record; k places it in time, 1,000 s after the one before it."""
    at = EPOCH + 1000 * k
    return {"arm": arm, "repeat": s, "block": None, "rows": rows, "crashed": [],
            "servers": [{"instance": 1, "t_start_unix": at - 5, "wall_offset": at}]}


def put(data: dict, arm: str, s: int, res: dict, rnd: str = "sq1") -> None:
    data["counted"][(arm, s)] = rnd
    data["records"][(rnd, arm, s)] = res
    data["runs"][(rnd, arm, s)] = {"ok": True, "why": None, "tokens": 600, "res": res}
    for t in data["order"]:
        data["tab"].pop((arm, s, t), None)
    for r in res["rows"]:
        data["tab"][(arm, s, r["tag"])] = {"round": rnd, "arm": arm, "block": s, "tag": r["tag"], "attempt": 1,
                                           "instance": 1, "row": r, "ok": True, "why": ""}


def schedule_rows() -> list[list[str]]:
    return [[a for x in S.schedule() if x["super"] == s for a in x["arms"]] for s in range(S.SUPER_BLOCKS)]


# tokens a request by depth (0: no speculation), the same at every condition unless given
TOKENS = {0: 1000, 1: 1200, 2: 1500, 3: 1400}


def make(tokens: dict | None = None, per_cond: dict | None = None, tags: list[str] = TAGS) -> dict:
    """Every arm and sub-block, run in the schedule's order. tokens: {depth: tokens a request}; per_cond:
    {(depth, condition): tokens} over it."""
    tokens = {**TOKENS, **(tokens or {})}
    data = {"man": {}, "order": list(tags), "meta": {t: META.get(t, {"kind": "qa"}) for t in tags},
            "material": [], "problems": [], "notes": [], "records": {}, "runs": {}, "counted": {}, "tab": {},
            "not_counted": [], "crashes": [], "build": None, "xids": []}
    k = 0
    for x in S.schedule():
        for arm in x["arms"]:
            cond, depth = J.ARM_OF[arm]
            n = (per_cond or {}).get((depth, cond), tokens[depth])
            put(data, arm, x["sub"], record(arm, x["sub"], [request(arm, t, i, n) for i, t in enumerate(tags)], k))
            k += 1
    return data


def row(data: dict, arm: str, s: int, tag: str) -> dict:
    return data["tab"][(arm, s, tag)]["row"]


def uncounted(data: dict, arm: str, s: int) -> None:
    del data["counted"][(arm, s)]
    for t in data["order"]:
        data["tab"].pop((arm, s, t), None)


def crashes(arm: str, n: int, cls: str = "D") -> list[dict]:
    return [{"arm": arm, "class": cls, "crash": {"kernel_log_read": True}, "round": "sq1", "block": 0}
            for _ in range(n)]


def comp(j: dict, family: str, cond: str, top: int) -> dict:
    return J.find(j["comparisons"], family, cond, top)


def scored(j: dict) -> dict:
    """{(number, what): held} of the judgement's predictions."""
    return {(p["n"], p["what"]): p["held"] for p in j["predictions"]}


class TheComparisons(unittest.TestCase):
    def test_every_condition_has_its_five_and_their_ratios(self):
        j = J.judge(make())
        self.assertEqual(len(j["comparisons"]), 20)
        for cond in S.CONDITIONS:
            for family, top, ratio in (("E", 1, 1.2), ("E", 2, 1.5), ("E", 3, 1.4), ("L", 1, 0.8),
                                       ("U", 2, 15 / 14)):
                with self.subTest(cond=cond, family=family, top=top):
                    c = comp(j, family, cond, top)
                    self.assertEqual((c["judged"], c["why"]), (True, None))
                    self.assertAlmostEqual(math.exp(c["m"]), ratio)
                    self.assertEqual(c["arms"], (A(top, cond), A(dict(E=0, L=2, U=3)[family], cond)))
            if cond in S.ONE_IN_FLIGHT:
                self.assertEqual((comp(j, "L", cond, 1)["prompts"], comp(j, "L", cond, 1)["gone"]), (6, 0))
            else:
                self.assertEqual(comp(j, "L", cond, 1)["subs"], list(range(8)))
        self.assertTrue(comp(j, "E", "c4", 3)["eligible"])
        self.assertTrue(comp(j, "L", "c4", 1)["shown"])
        u = comp(j, "U", "c4", 2)
        self.assertEqual((u["shown"], u["within"]), (False, True))

    def test_one_in_flight_needs_three_sub_blocks_a_prompt(self):
        d = make()
        for s in (0, 1):
            del d["tab"][(A(2, "off"), s, "m1")]
        with mock.patch.object(S, "LEFT_OUT_CAP", 0):
            j = J.judge(d)
        c = comp(j, "L", "off", 1)
        self.assertEqual((c["judged"], c["short"], c["prompts"]), (False, ["m1"], 5))
        self.assertEqual(c["why"], "0 prompts left out and 1 short of 3 sub-blocks, more than 0 together")
        self.assertIsNone(comp(j, "E", "off", 2)["eligible"])
        self.assertTrue(comp(j, "L", "on", 1)["judged"])
        # with one sub-block missing the prompt keeps its three
        d = make()
        del d["tab"][(A(2, "off"), 0, "m1")]
        with mock.patch.object(S, "LEFT_OUT_CAP", 0):
            self.assertTrue(comp(J.judge(d), "L", "off", 1)["judged"])

    def test_in_flight_needs_four_sub_blocks_counted_for_both_arms(self):
        for drop, judged in ((4, True), (5, False)):
            with self.subTest(drop=drop):
                d = make()
                for s in range(drop):
                    uncounted(d, A(2, "c2"), s)
                j = J.judge(d)
                c = comp(j, "U", "c2", 2)
                self.assertEqual(c["judged"], judged)
                self.assertEqual(c["subs"], list(range(drop, 8)))
                if not judged:
                    self.assertEqual(c["why"], "3 sub-blocks counted for both arms, fewer than 4")
                    self.assertTrue(c["lacks"])

    def test_a_failed_rule_leaves_the_prompt_out_of_its_condition_alone(self):
        d = make()
        row(d, A(0, "on"), 1, "c1").update(finish_reason="stop", predicted_n=10)
        row(d, A(3, "off"), 2, "o2")["reasoning_content"] = "some reasoning"
        row(d, A(3, "on"), 2, "o1")["reasoning_content"] = ""          # thinking on: no rule asks for reasoning
        row(d, A(1, "c2"), 0, "m1").update(finish_reason="stop", predicted_n=10)     # in flight every request counts
        j = J.judge(d)
        self.assertEqual({c: sorted(v) for c, v in j["left_out"].items()}, {"on": ["c1"], "off": ["o2"]})
        self.assertEqual(j["left_out"]["on"]["c1"], [f"{A(0, 'on')} sub-block 1"])
        self.assertEqual(comp(j, "L", "on", 1)["gone"], 1)
        self.assertEqual(comp(j, "L", "off", 1)["gone"], 1)
        self.assertEqual(comp(j, "L", "c2", 1)["subs"], list(range(8)))

    def test_a_counted_collapse_removes_its_sub_block_from_the_comparisons_of_its_arm(self):
        d = make()
        arm = A(2, "c2")
        for t in TAGS:
            row(d, arm, 3, t)["predicted_n"] = 2600
        row(d, arm, 3, "m1")["content"] = LOOP
        row(d, A(0, "c2"), 5, "m1")["content"] = LOOP        # a baseline's is listed
        row(d, A(2, "on"), 1, "m1")["content"] = LOOP        # one in flight's is listed
        j = J.judge(d)
        self.assertEqual([(h["arm"], h["sub"], h["counted"]) for h in j["collapses"]],
                         [(A(2, "on"), 1, False), (A(0, "c2"), 5, False), (arm, 3, True)])
        for family, top in (("E", 2), ("L", 1), ("U", 2)):
            c = comp(j, family, "c2", top)
            self.assertEqual((c["lost"], c["subs"]), ([3], [0, 1, 2, 4, 5, 6, 7]), family)
        self.assertEqual(comp(j, "E", "c2", 3)["lost"], [])
        c = comp(j, "E", "c2", 2)
        self.assertAlmostEqual(math.exp(c["m"]), 1.5)
        self.assertAlmostEqual(math.exp(c["unremoved"]["m"]), 1.5 * (2600 / 1500) ** (1 / 8))
        x = j["conditions"]["c2"]
        self.assertEqual((x["collapses"][2]["counted"]["repeat"], x["collapses"][0]["listed"]["repeat"]), (1, 1))
        self.assertEqual(x["lost"][("U", 2)], [3])


class TheKnownNegative(unittest.TestCase):
    def test_it_reads_the_eight_arms_with_one_request_in_flight(self):
        kn = J.judge(make())["kn"]
        self.assertEqual(list(kn["arms"]), [A(d, c) for c in ("on", "off") for d in S.KEYS])
        self.assertEqual((kn["pairs"], kn["differ"], kn["holds"]), (48, 0, True))
        d = make()
        row(d, A(2, "c4"), 1, "m1")["content"] = "another answer"          # in flight the text need not repeat
        self.assertTrue(J.judge(d)["kn"]["holds"])

    def test_more_than_one_in_a_hundred_fails_and_withholds_every_verdict(self):
        d = make()
        row(d, A(3, "off"), 1, "m1")["content"] = "another answer"
        j = J.judge(d)
        self.assertEqual((j["kn"]["differ"], j["kn"]["state"]), (1, "fails"))
        for c in j["comparisons"]:
            self.assertEqual((c["judged"], c["shown"], c["why"]), (False, None, "the known negative fails"))
        for cond, x in j["conditions"].items():
            self.assertEqual((x["depth"], x["borne_out"]), (None, None), cond)
            self.assertEqual(x["why"], ["the known negative fails"])

    def test_an_arm_it_cannot_judge_is_left_out_with_its_comparisons(self):
        d = make()
        for s in (0, 1):
            del d["tab"][(A(1, "off"), s, "m1")]
        with mock.patch.object(S, "KN_MAX_OUT", 0):
            j = J.judge(d)
        self.assertEqual(j["kn"]["left_out"], [A(1, "off")])
        self.assertEqual(j["kn"]["pairs"], 7 * len(TAGS))                  # its own pairs are not pooled
        self.assertEqual(comp(j, "L", "off", 1)["why"], f"{A(1, 'off')} left out of the known negative")
        self.assertIsNone(j["conditions"]["off"]["depth"])
        self.assertEqual(j["conditions"]["on"]["depth"], 2)

    def test_a_gated_run_gets_no_verdict_and_no_decision(self):
        for kw in ({"why_gated": ["no RUN_COMPLETE"]}, {}):
            with self.subTest(**kw):
                d = make()
                if not kw:
                    d["material"].append("the build's record is another")
                j = J.judge(d, **kw)
                self.assertTrue(j["gated"])
                self.assertEqual({c["why"] for c in j["comparisons"]}, {"no verdicts in this run"})
                for x in j["conditions"].values():
                    self.assertEqual((x["depth"], x["why"]), (None, ["no verdicts in this run"]))


class TheDecisions(unittest.TestCase):
    def test_depth_two_is_borne_out_where_depth_one_is_slower_and_depth_three_not_faster(self):
        j = J.judge(make())
        for cond, x in j["conditions"].items():
            self.assertEqual((x["depth"], x["borne_out"], x["why"]), (2, True, []), cond)
            self.assertEqual(x["eligible"], {1: True, 2: True, 3: True})
            self.assertEqual(x["slower"], {1: True, 2: False})

    def test_the_rule_takes_depth_three_where_depth_two_is_slower(self):
        j = J.judge(make({3: 1600}))
        self.assertEqual([(x["depth"], x["borne_out"]) for x in j["conditions"].values()], [(3, False)] * 4)

    def test_no_eligible_depth_is_no_speculation(self):
        j = J.judge(make({1: 1000, 2: 1000, 3: 1000}))
        self.assertEqual([(x["depth"], x["borne_out"]) for x in j["conditions"].values()], [(0, False)] * 4)

    def test_an_arm_failing_the_crash_rule_is_not_eligible_and_its_comparisons_are_not_read(self):
        d = make({3: 1600})
        d["crashes"] = crashes(A(3, "c2"), 8)
        j = J.judge(d)
        self.assertEqual(j["failing"], {A(3, "c2")})
        self.assertEqual(comp(j, "U", "c2", 2)["why"], f"{A(3, 'c2')} failing the crash rule")
        x = j["conditions"]["c2"]
        # depth 3 would be chosen; it fails, so depth 2, not borne out
        self.assertEqual((x["depth"], x["borne_out"], x["failing"]), (2, False, {3}))
        d = make()
        d["crashes"] = crashes(A(1, "on"), 8)
        x = J.judge(d)["conditions"]["on"]
        self.assertEqual((x["depth"], x["borne_out"]), (2, False))

    def test_the_crash_rule_is_each_arm_against_its_conditions_baseline(self):
        d = make()
        d["crashes"] = crashes(A(2, "c4"), 6) + crashes(A(0, "c4"), 6)
        self.assertEqual(J.crash_rule(d)[A(2, "c4")]["base"], 6)
        self.assertFalse(J.crash_rule(d)[A(2, "c4")]["failing"])
        d["crashes"] = crashes(A(2, "c4"), 8) + [{**c, "crash": {"kernel_log_read": False}}
                                                 for c in crashes(A(0, "c4"), 8)]
        x = J.crash_rule(d)[A(2, "c4")]
        self.assertEqual((x["base"], x["own"], x["failing"]), (0, 8, True))
        self.assertFalse(J.crash_rule(d)[A(2, "c2")]["failing"])
        d["crashes"] = crashes(A(2, "c4"), 8, "P")                         # a prefill crash is not of the rule
        self.assertEqual(J.crash_rule(d)[A(2, "c4")]["own"], 0)

    def test_a_comparison_not_judged_leaves_its_condition_undecided(self):
        d = make()
        for s in range(5):
            uncounted(d, A(3, "c4"), s)
        x = J.judge(d)["conditions"]["c4"]
        self.assertEqual((x["depth"], x["borne_out"]), (None, None))
        self.assertEqual(x["why"], ["E, depth 3: 3 sub-blocks counted for both arms, fewer than 4",
                                    "U: 3 sub-blocks counted for both arms, fewer than 4"])


class TheLevels(unittest.TestCase):
    def test_each_family_is_read_at_its_level(self):
        d = make()
        for s, n in enumerate((1650, 1350, 1700, 1300, 1650, 1350, 1700, 1300)):
            for t in TAGS:
                row(d, A(3, "c2"), s, t)["predicted_n"] = n
        j = J.judge(d)
        for family, top, level in (("E", 3, S.E_LEVEL), ("U", 2, S.N_LEVEL)):
            with self.subTest(family=family):
                c = comp(j, family, "c2", top)
                self.assertAlmostEqual((c["hi"] - c["m"]) / c["se"], J.R.tq((1 + level) / 2, c["df"]), places=9)


class TheData(unittest.TestCase):
    def refused(self, data: dict, why: str):
        """judge refuses the data by name: any other failure is this test's."""
        try:
            J.judge(data)
        except ValueError as e:
            self.assertIn(why, str(e))
        except (KeyError, TypeError) as e:
            self.fail(f"not refused by name: {e!r}")
        else:
            self.fail("not refused")

    def test_another_arm_or_sub_block_is_refused(self):
        for bad in ((A(1, "on"), 4), ("spec-mtpe-n4", 0), (A(1, "c2"), 8)):
            with self.subTest(bad=bad):
                d = make()
                d["counted"][bad] = "sq1"
                self.refused(d, "not an arm and sub-block of Phase S")
        d = make()
        d["crashes"] = crashes("spec-mtpe-n4", 1)
        self.refused(d, "not an arm and sub-block of Phase S")

    def test_an_arm_run_in_flight_without_a_full_load_window_is_refused(self):
        d = make()
        for r in d["records"][("sq1", A(2, "c2"), 1)]["rows"]:
            del r["t_start"]
        self.refused(d, "no full-load window in a counted arm-run")


# the registered ranges, as the list gives them
RANGES = {"e": {"on": (1.38, 1.49), "off": (1.47, 1.54), "c2": (1.20, 1.25), "c4": (1.16, 1.22)},
          "l": {"on": (0.87, 0.93), "off": (0.88, 0.91), "c2": (0.94, 0.96), "c4": (0.91, 0.95)},
          "u": (0.95, 1.02)}


def near(d1: float, d2: float, d3: float) -> dict:
    """Tokens a request whose ratios to no speculation are d1, d2 and d3."""
    return {0: 100000, 1: round(100000 * d1), 2: round(100000 * d2), 3: round(100000 * d3)}


class ThePredictions(unittest.TestCase):
    def test_the_registrations_list_is_read(self):
        got = J.registered_predictions()
        self.assertEqual({k: got[k] for k in ("e", "l", "u")}, RANGES)
        self.assertEqual(got["borne"], ())

    def test_each_range_and_direction_is_scored_on_its_own(self):
        j = J.judge(make(near(1.30, 1.44, 1.43)))
        got = scored(j)
        self.assertEqual(sum(n == 2 and v is not None for (n, _), v in got.items()), 9)
        self.assertTrue(all(v for (n, _), v in got.items() if n == 2 and v is not None))
        self.assertEqual({what: v for (n, what), v in got.items() if n == 3},
                         {"at on, depth 2 over no speculation, within 1.38 to 1.49": True,
                          "at off, depth 2 over no speculation, within 1.47 to 1.54": False,
                          "at c2, depth 2 over no speculation, within 1.20 to 1.25": False,
                          "at c4, depth 2 over no speculation, within 1.16 to 1.22": False})
        ls = {what: v for (n, what), v in got.items() if n == 4}
        self.assertEqual(len(ls), 8)
        self.assertEqual([ls[f"L at {c}: depth 1 shown more than 2 % slower than depth 2"] for c in S.CONDITIONS],
                         [True] * 4)
        self.assertEqual(ls["L at on: the estimate within 0.87 to 0.93"], True)          # 1.30 / 1.44 is 0.9028
        self.assertEqual(ls["L at c2: the estimate within 0.94 to 0.96"], False)
        self.assertEqual(got[(5, "U at on: the estimate within 0.95 to 1.02")], True)
        self.assertEqual({(p["n"], p["why"]) for p in j["predictions"] if p["why"] == "not predicted"},
                         {(2, "not predicted"), (5, "not predicted"), (6, "not predicted")})

    def test_a_range_is_read_from_the_estimate_rounded_half_up(self):
        for top, held in ((1.37501, True), (1.37499, False), (1.49499, True), (1.49501, False)):
            with self.subTest(top=top):
                j = J.judge(make(near(1.2, top, 1.4)))
                self.assertEqual(scored(j)[(3, "at on, depth 2 over no speculation, within 1.38 to 1.49")], held)

    def test_nothing_else_is_scored_without_the_known_negative(self):
        d = make()
        row(d, A(3, "off"), 1, "m1")["content"] = "another answer"
        got = J.judge(d)["predictions"]
        self.assertEqual([(p["n"], p["held"]) for p in got if p["held"] is not None], [(1, False)])
        d = make()
        for s in range(2):
            for t in TAGS:
                for arm in J.KN_ARMS:
                    d["tab"].pop((arm, s, t), None)
        with mock.patch.object(S, "KN_MAX_OUT", 0):
            got = J.judge(d)["predictions"]
        self.assertEqual([p["held"] for p in got if p["held"] is not None], [])
        self.assertEqual(got[0]["why"], "the known negative is not judged")
        d = make()
        d["material"].append("another prompt file")
        self.assertEqual(J.judge(d)["predictions"][0]["why"], "another prompt file")

    def test_a_comparison_with_a_failing_arm_is_not_scored(self):
        d = make()
        d["crashes"] = crashes(A(1, "on"), 8)
        got = scored(J.judge(d))
        self.assertIsNone(got[(2, "E at on: depth 1 faster than no speculation")])
        self.assertIsNone(got[(4, "L at on: the estimate within 0.87 to 0.93")])
        self.assertIsNotNone(got[(4, "L at off: the estimate within 0.88 to 0.91")])

    def test_a_predicted_borne_out_depth_is_scored_where_there_is_a_decision(self):
        line = ("6. Depth 2 is borne out with thinking on at one request in flight; for no other condition is that "
                "predicted, since each turns on depth 3, which no run has measured there.")
        text = J.PREREG.read_text(encoding="utf-8")
        start = text.index("6. For no condition is it predicted that depth 2 is borne out:")
        end = text.index("\n", start)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "PREREGISTRATION.md"
            f.write_text(text[:start] + line + text[end:], encoding="utf-8")
            with mock.patch.object(J, "PREREG", f):
                self.assertEqual(J.registered_predictions()["borne"], ("on",))
                self.assertEqual(scored(J.judge(make()))[(6, "depth 2 borne out at on")], True)
                self.assertEqual(scored(J.judge(make({3: 1600})))[(6, "depth 2 borne out at on")], False)
                d = make()
                for s in range(2):
                    del d["tab"][(A(3, "on"), s, "m1")]
                with mock.patch.object(S, "LEFT_OUT_CAP", 0):
                    got = [p for p in J.judge(d)["predictions"] if p["n"] == 6]
                self.assertEqual([(p["held"], p["why"]) for p in got], [(None, "no decision at on")])

    def test_a_list_that_does_not_read_scores_nothing(self):
        text = J.PREREG.read_text(encoding="utf-8")
        one = "1. The known negative holds over the arms with one request in flight that it can judge.\n"
        self.assertEqual(text.count(one), 1)
        for other in (text.replace("Family U, depth 2 against depth 3: no verdict",
                                   "Family U, depth 2 against depth 3: a verdict"), text.replace(one, one + one)):
            with tempfile.TemporaryDirectory() as tmp:
                f = Path(tmp) / "PREREGISTRATION.md"
                f.write_text(other, encoding="utf-8")
                with mock.patch.object(J, "PREREG", f):
                    got = J.judge(make())["predictions"]
            self.assertEqual([(p["n"], p["why"]) for p in got],
                             [(None, "the registration's numbered list does not read, each line once")])


if __name__ == "__main__":
    unittest.main()
