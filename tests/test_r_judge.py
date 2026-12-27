"""analysis/r_judge.py: Phase R's verdicts, settings and prediction scores (PREREGISTRATION.md, Phase R).

The data are built here, in the shape analysis/p_report.py's load() returns, over 100 made-up prompts. Every request
of an arm-run takes the same number of tokens n (unless a test says otherwise), in 1,000 ms at one in flight, and all
of them from 0 to 10 s in flight: so a request's rate is n / 1000 and an arm-run's full-load rate 10 n, and the ratio
of two arms is the ratio of their n, exactly. The expected answers are worked out from the registered text.
"""
from __future__ import annotations

import math
import shutil
import statistics as st
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import r_judge as J  # noqa: E402

CONDS = ("off", "c2", "c4")
FLIGHT = ("c2", "c4")
MTP = ("old1", "new1", "new2")
TAGS = [f"p{i:03d}" for i in range(100)]
SUBS = range(8)
NAMES = {
    ("base", "off"): "baseline-u4897f07-mtp1207-think0", ("old1", "off"): "spec-mtpe-n1-u4897f07-think0",
    ("new1", "off"): "spec-mtpe-n1-u4897f07-mtp1207-think0", ("new2", "off"): "spec-mtpe-n2-u4897f07-mtp1207-think0",
    ("base", "c2"): "baseline-u4897f07-mtp1207-c2", ("old1", "c2"): "spec-mtpe-n1-u4897f07-c2",
    ("new1", "c2"): "spec-mtpe-n1-u4897f07-mtp1207-c2", ("new2", "c2"): "spec-mtpe-n2-u4897f07-mtp1207-c2",
    ("base", "c4"): "baseline-u4897f07-mtp1207-c4", ("old1", "c4"): "spec-mtpe-n1-u4897f07-c4",
    ("new1", "c4"): "spec-mtpe-n1-u4897f07-mtp1207-c4", ("new2", "c4"): "spec-mtpe-n2-u4897f07-mtp1207-c4"}
# by default nothing is slower than anything by 2 % among the MTP arms, and each is 25 % over no speculation
DEFAULT = {"base": 1000, "old1": 1250, "new1": 1250, "new2": 1250}
LOOP = "ab" * 1000                      # a repeated unit of two characters, well over the threshold


def A(key: str, cond: str = "off") -> str:
    return NAMES[(key, cond)]


def request(n: int, cond: str, tag: str) -> dict:
    return {"tag": tag, "predicted_n": n, "predicted_ms": 1000.0, "finish_reason": "length",
            "content": "the answer", "reasoning_content": "" if cond == "off" else "thinking",
            "t_start": 0.0, "t_end": 10.0, "timings": {"draft_n": 0, "draft_n_accepted": 0}}


def put(data: dict, arm: str, s: int, rows: list[dict], rnd: str = "sq1", tokens: int = 10_000) -> None:
    data["counted"][(arm, s)] = rnd
    data["runs"][(rnd, arm, s)] = {"tokens": tokens, "res": {"rows": rows}}
    for r in rows:
        data["tab"][(arm, s, r["tag"])] = {"row": r}


def make(n: dict | None = None, jitter=None) -> dict:
    """n: {(key, cond): tokens a request} over DEFAULT; jitter(key, cond, sub, prompt index) adds to it."""
    data = {"order": list(TAGS), "material": [], "tab": {}, "counted": {}, "runs": {}, "crashes": []}
    for cond in CONDS:
        for key in DEFAULT:
            for s in SUBS:
                base = (n or {}).get((key, cond), DEFAULT[key])
                put(data, A(key, cond), s, [request(base + (jitter(key, cond, s, i) if jitter else 0), cond, t)
                                            for i, t in enumerate(TAGS)])
    return data


def row(data: dict, arm: str, s: int, tag: str) -> dict:
    return data["tab"][(arm, s, tag)]["row"]


def drop(data: dict, arm: str, subs) -> None:
    """Arm-runs that never counted."""
    for s in subs:
        del data["runs"][(data["counted"].pop((arm, s)), arm, s)]
        for t in TAGS:
            data["tab"].pop((arm, s, t), None)


def uncount(data: dict, arm: str, tags, subs) -> None:
    """Requests that did not count, their arm-runs counting."""
    for t in tags:
        for s in subs:
            del data["tab"][(arm, s, t)]


def loop(data: dict, arm: str, subs, tag: str = TAGS[0]) -> None:
    for s in subs:
        row(data, arm, s, tag)["content"] = LOOP


def crash(data: dict, arm: str, k: int, cls: str = "D", read: bool = True) -> None:
    data["crashes"] += [{"arm": arm, "class": cls, "crash": {"kernel_log_read": read}} for _ in range(k)]


def comp(res: dict, family: str, cond: str, key: str) -> dict:
    got = [c for c in res["comparisons"] if (c["family"], c["cond"], c["keys"][0]) == (family, cond, key)]
    assert len(got) == 1, (family, cond, key, len(got))
    return got[0]


def not_judged(res: dict, cond: str) -> set:
    return {(c["family"], c["keys"][0]) for c in res["comparisons"] if c["cond"] == cond and not c["judged"]}


ALL_SIX = {("E", "old1"), ("E", "new1"), ("E", "new2"), ("C", "old1"), ("D", "new1"), ("W", "new1")}


def t_quantile(q: float, df: float) -> float:
    """Student's t quantile, by bisection on Simpson's integral of the density."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def density(t):
        return c * (1 + t * t / df) ** (-(df + 1) / 2)

    lo, hi = 0.0, 10.0
    for _ in range(50):
        x = (lo + hi) / 2
        h = x / 200
        area = density(0) + density(x) + sum((4 if i % 2 else 2) * density(i * h) for i in range(1, 200))
        lo, hi = (x, hi) if 0.5 + area * h / 3 < q else (lo, x)
    return lo


class TheKnownNegative(unittest.TestCase):
    def differ(self, data: dict, k: int, field: str = "content") -> None:
        """k pairs of arm and prompt differ, spread over the four thinking-off arms."""
        for i in range(k):
            row(data, A(("base", *MTP)[i % 4]), 0, TAGS[i])[field] = "another answer"

    def test_one_per_cent_of_the_pooled_pairs(self):
        for k, holds in ((4, True), (5, False)):
            with self.subTest(differing=k):
                data = make()
                self.differ(data, k)
                kn = J.judge(data)["kn"]
                self.assertEqual((kn["pairs"], kn["differ"], kn["holds"]), (400, k, holds))
                self.assertEqual(kn["state"], "holds" if holds else "fails")

    def test_the_reasoning_text_is_part_of_the_text(self):
        data = make()
        self.differ(data, 5, "reasoning_content")
        self.assertIs(J.judge(data)["kn"]["holds"], False)

    def test_a_failure_withholds_every_verdict(self):
        data = make()
        self.differ(data, 5)
        res = J.judge(data)
        for cond in CONDS:
            self.assertEqual(not_judged(res, cond), ALL_SIX, cond)
            got = res["conditions"][cond]
            self.assertEqual((got["decided"], got["setting"], got["w_read"], got["d_read"]),
                             (False, "old1", None, None))
        self.assertEqual({c["shown"] for c in res["comparisons"]}, {None})
        self.assertFalse(any(c["eligible"] for c in res["comparisons"]))
        self.assertIn("the known negative fails", comp(res, "E", "c4", "new1")["why"])

    def test_a_pair_needs_five_sub_blocks(self):
        for missing, judged in ((3, 400), (4, 399)):
            with self.subTest(sub_blocks=8 - missing):
                data = make()
                uncount(data, A("new1"), TAGS[:1], range(missing))
                self.assertEqual(J.judge(data)["kn"]["pairs"], judged)

    def test_ten_prompts_not_judged_and_eleven(self):
        for k, out in ((10, []), (11, [A("new2")])):
            with self.subTest(not_judged=k):
                data = make()
                uncount(data, A("new2"), TAGS[:k], range(4))
                res = J.judge(data)
                self.assertEqual(res["kn"]["left_out"], out)
                self.assertEqual(res["kn"]["arms"][A("new2")]["not_judged"], k)
                self.assertEqual(res["kn"]["pairs"], 300 if out else 390)
                # the arm and the comparisons that use it are not judged, though 11 short prompts would pass the cap
                self.assertEqual(not_judged(res, "off"), {("E", "new2"), ("C", "old1"), ("D", "new1")} if out else set())
                self.assertEqual(res["conditions"]["off"]["unjudged"], {"new2"} if out else set())
                self.assertTrue(res["conditions"]["off"]["decided"])
                self.assertEqual(not_judged(res, "c2"), set())

    def test_the_arm_left_out_is_not_pooled(self):
        data = make()
        uncount(data, A("new2"), TAGS[:11], range(4))
        for t in TAGS[11:]:
            row(data, A("new2"), 7, t)["content"] = "another answer"
        kn = J.judge(data)["kn"]
        self.assertEqual((kn["pairs"], kn["differ"], kn["holds"]), (300, 0, True))
        for k, holds in ((3, True), (4, False)):              # 1 % of 300
            data = make()
            uncount(data, A("new2"), TAGS[:11], range(4))
            for t in TAGS[:k]:
                row(data, A("old1"), 0, t)["content"] = "another answer"
            self.assertIs(J.judge(data)["kn"]["holds"], holds, k)

    def test_the_baseline_left_out_leaves_no_decision(self):
        data = make()
        uncount(data, A("base"), TAGS[:11], range(4))
        res = J.judge(data)
        self.assertEqual(not_judged(res, "off"), {("E", k) for k in MTP})       # C, D and W do not use it
        got = res["conditions"]["off"]
        self.assertEqual((got["decided"], got["setting"], got["unjudged"]), (False, "old1", set(MTP)))
        self.assertTrue(res["conditions"]["c2"]["decided"])

    def test_an_arm_that_fails_the_crash_rule_stays_in(self):
        data = make()
        crash(data, A("old1"), 5)
        for t in TAGS[:5]:
            row(data, A("old1"), 0, t)["content"] = "another answer"
        res = J.judge(data)
        self.assertIn(A("old1"), res["failing"])
        self.assertEqual((res["kn"]["differ"], res["kn"]["holds"]), (5, False))

    def test_no_arm_that_can_be_judged_withholds_all(self):
        data = make()
        for key in ("base", *MTP):
            drop(data, A(key), range(4))
        res = J.judge(data)
        self.assertEqual((res["kn"]["holds"], res["kn"]["state"], len(res["kn"]["left_out"])),
                         (None, "not judged", 4))
        for cond in CONDS:
            self.assertEqual(not_judged(res, cond), ALL_SIX, cond)
            self.assertEqual((res["conditions"][cond]["decided"], res["conditions"][cond]["setting"]),
                             (False, "old1"))

    def test_a_retried_arm_run_enters(self):
        data = make()
        rows = [request(1250, "off", t) for t in TAGS]
        for r in rows[:5]:
            r["content"] = "another answer"
        put(data, A("new1"), 3, rows, rnd="retry")
        self.assertEqual(J.judge(data)["kn"]["differ"], 5)


class ThePromptsLeftOut(unittest.TestCase):
    def test_fifteen_left_out_and_sixteen(self):
        for k in (15, 16):
            with self.subTest(left_out=k):
                data = make()
                for t in TAGS[:k]:
                    row(data, A("new2"), 5, t)["finish_reason"] = "error"
                res = J.judge(data)
                self.assertEqual(sorted(res["left_out"]), TAGS[:k])
                self.assertEqual(not_judged(res, "off"), set() if k == 15 else ALL_SIX)
                c = comp(res, "W", "off", "new1")        # an arm none of whose requests failed
                self.assertEqual((c["gone"], c["prompts"], c["lacks"]), (k, 100 - k, k == 16))
                self.assertEqual(res["conditions"]["off"]["decided"], k == 15)
                self.assertEqual(not_judged(res, "c2"), set())

    def test_the_baseline_s_requests_leave_prompts_out(self):
        data = make()
        for t in TAGS[:16]:
            row(data, A("base"), 3, t)["finish_reason"] = "error"
        res = J.judge(data)
        self.assertEqual(sorted(res["left_out"]), TAGS[:16])
        self.assertEqual(not_judged(res, "off"), ALL_SIX)
        got = res["conditions"]["off"]
        self.assertEqual((got["decided"], got["setting"]), (False, "old1"))

    def test_what_leaves_a_prompt_out(self):
        for field, value, gone in (("predicted_n", 31, True), ("predicted_n", 32, False),
                                   ("finish_reason", "stop", False), ("finish_reason", "cancelled", True),
                                   ("reasoning_content", "hm", True)):
            with self.subTest(field=field, value=value):
                data = make()
                row(data, A("old1"), 2, TAGS[7])[field] = value
                res = J.judge(data)
                self.assertEqual(sorted(res["left_out"]), [TAGS[7]] if gone else [])
                self.assertEqual(comp(res, "E", "off", "new2")["gone"], int(gone))

    def test_a_request_that_did_not_count_leaves_nothing_out(self):
        data = make()
        row(data, A("old1"), 2, TAGS[7])["predicted_n"] = 5
        uncount(data, A("old1"), TAGS[7:8], [2])
        self.assertEqual(J.judge(data)["left_out"], {})

    def test_a_prompt_needs_five_sub_blocks(self):
        for missing, short in ((3, []), (4, TAGS[:1])):
            with self.subTest(sub_blocks=8 - missing):
                data = make()
                uncount(data, A("new2"), TAGS[:1], range(missing))
                res = J.judge(data)
                self.assertEqual(comp(res, "E", "off", "new2")["short"], short)
                self.assertEqual(comp(res, "E", "off", "old1")["short"], [])

    def test_five_sub_blocks_in_which_every_request_it_uses_counted(self):
        data = make()
        uncount(data, A("new2"), TAGS[:1], (0, 1, 2))           # 3 to 7
        uncount(data, A("new1"), TAGS[:1], (5, 6, 7))           # 0 to 4
        res = J.judge(data)
        self.assertEqual(comp(res, "D", "off", "new1")["short"], TAGS[:1])
        self.assertEqual(comp(res, "E", "off", "new1")["short"], [])
        self.assertEqual(comp(res, "E", "off", "new2")["short"], [])

    def test_left_out_and_short_count_together(self):
        for k in (5, 6):
            with self.subTest(short=k):
                data = make()
                for t in TAGS[:10]:
                    row(data, A("new1"), 0, t)["finish_reason"] = "error"
                uncount(data, A("new2"), TAGS[10:10 + k], range(4))
                c = comp(J.judge(data), "E", "off", "new2")
                self.assertEqual((c["gone"], len(c["short"])), (10, k))
                self.assertEqual(c["lacks"], k == 6)

    def test_in_flight_every_request_counts(self):
        data = make()
        for s in SUBS:
            row(data, A("old1", "c2"), s, TAGS[0]).update(predicted_n=5, finish_reason="error")
        uncount(data, A("old1", "c2"), TAGS[1:2], SUBS)         # a request out of the table is still in the window
        res = J.judge(data)
        c = comp(res, "E", "c2", "old1")
        self.assertTrue(c["judged"], c["why"])
        self.assertAlmostEqual(math.exp(c["m"]), (99 * 1250 + 5) / (100 * 1000), places=12)
        self.assertEqual(res["left_out"], {})


class TheEstimates(unittest.TestCase):
    def check(self, c: dict, m: float, se: float, df: float, level: float) -> None:
        q = t_quantile(1 - (1 - level) / 2, df)
        for key, want in (("m", m), ("se", se), ("df", df), ("lo", m - q * se), ("hi", m + q * se)):
            self.assertAlmostEqual(c[key], want, places=7, msg=(c["family"], c["cond"], key))

    def test_thinking_off_is_phase_h_s_estimator(self):
        def jitter(key, cond, s, i):
            return (i * 7 + s * 3 + len(key) * 5 + (key == "new2") * i) % 23 - 11 + s * s * (key == "new1")

        data = make(jitter=jitter)
        res = J.judge(data)
        for family, key, ref, level in (("E", "old1", "base", 1 - 0.05 / 9), ("D", "new1", "new2", 1 - 0.1 / 3)):
            d = {(p, s): math.log(row(data, A(key), s, TAGS[p])["predicted_n"] / 1000)
                 - math.log(row(data, A(ref), s, TAGS[p])["predicted_n"] / 1000) for p in range(100) for s in SUBS}
            per_prompt = [sum(d[(p, s)] for s in SUBS) / 8 for p in range(100)]
            per_block = [sum(d[(p, s)] for p in range(100)) / 100 for s in SUBS]
            vp, vb = st.variance(per_prompt) / 100, st.variance(per_block) / 8
            se = math.sqrt(vp + vb)
            self.check(comp(res, family, "off", key), st.fmean(per_prompt), se,
                       se ** 4 / (vp ** 2 / 99 + vb ** 2 / 7), level)

    def test_in_flight_the_arm_run_is_the_unit_and_the_window_is_full_load(self):
        """One request of each arm-run is sent at 5 s and ends late: the window ends at 10 s, when the queue is
        empty and a worker idle, and 5 of its decode seconds lie in it."""
        step = (0, 40, -25, 10, 5, -30, 15, 60)
        data = make(jitter=lambda key, cond, s, i: step[s] if key == "new1" else 0)
        end = {"new1": 100.0, "new2": 40.0}
        rate = {}
        for key, t_end in end.items():
            for s in SUBS:
                last = row(data, A(key, "c4"), s, TAGS[-1])
                last.update(t_start=5.0, t_end=t_end, predicted_ms=(t_end - 5.0) * 1000)
                n = last["predicted_n"]
                rate[(key, s)] = (99 * n + n * 5 / (t_end - 5)) / 10
        res = J.judge(data)
        logs = [math.log(rate[("new1", s)] / rate[("new2", s)]) for s in SUBS]
        c = comp(res, "D", "c4", "new1")
        self.check(c, sum(logs) / 8, st.stdev(logs) / math.sqrt(8), 7, 1 - 0.1 / 3)
        self.assertEqual(c["subs"], list(SUBS))

    def test_in_flight_a_comparison_needs_four_sub_blocks(self):
        for have in (3, 4):
            with self.subTest(sub_blocks=have):
                data = make()
                drop(data, A("new2", "c2"), range(8 - have))
                res = J.judge(data)
                c = comp(res, "E", "c2", "new2")
                self.assertEqual((c["judged"], c["lacks"], c["subs"]), (have == 4, have == 3, list(range(8 - have, 8))))
                self.assertEqual(res["conditions"]["c2"]["unjudged"], {"new2"} if have == 3 else set())
                self.assertEqual(not_judged(res, "c2"),
                                 {("E", "new2"), ("C", "old1"), ("D", "new1")} if have == 3 else set())
                self.assertEqual(not_judged(res, "c4"), set())

    def test_a_counted_arm_run_without_a_window_is_refused(self):
        data = make()
        for t in TAGS:
            row(data, A("new1", "c2"), 3, t)["t_end"] = None
        with self.assertRaises(Exception) as got:
            J.judge(data)
        self.assertIn("no full-load window in a counted arm-run", str(got.exception))

    def test_the_sub_blocks_are_those_both_arms_counted(self):
        data = make()
        drop(data, A("new1", "c2"), (0, 1))
        drop(data, A("new2", "c2"), (6, 7))
        res = J.judge(data)
        self.assertEqual(comp(res, "D", "c2", "new1")["subs"], [2, 3, 4, 5])
        self.assertEqual(comp(res, "E", "c2", "new1")["subs"], [2, 3, 4, 5, 6, 7])

    def test_a_retried_arm_run_is_read_in_its_retry(self):
        data = make()
        put(data, A("new2", "c2"), 4, [request(2000, "c2", t) for t in TAGS], rnd="retry")
        data["runs"][("sq1", A("new2", "c2"), 4)]["res"]["rows"] = [request(10, "c2", t) for t in TAGS]
        c = comp(J.judge(data), "E", "c2", "new2")
        self.assertAlmostEqual(c["m"], (7 * math.log(1.25) + math.log(2.0)) / 8, places=12)

    def test_every_arm_takes_its_comparisons_with_it(self):
        """All twelve arms, one at a time counted in three sub-blocks."""
        uses = {"base": {("E", k) for k in MTP}, "old1": {("E", "old1"), ("C", "old1"), ("W", "new1")},
                "new1": {("E", "new1"), ("D", "new1"), ("W", "new1")},
                "new2": {("E", "new2"), ("C", "old1"), ("D", "new1")}}
        for (key, cond), arm in NAMES.items():
            with self.subTest(arm=arm):
                data = make()
                drop(data, arm, range(5))
                res = J.judge(data)
                for other in CONDS:
                    self.assertEqual(not_judged(res, other), uses[key] if other == cond else set(), other)
                self.assertEqual(res["conditions"][cond]["decided"], key not in ("base", "old1"))


class TheFamilies(unittest.TestCase):
    def test_each_comparison_is_of_its_two_arms(self):
        n = {("base", "off"): 500, ("old1", "off"): 1000, ("new1", "off"): 1100, ("new2", "off"): 1200,
             ("base", "c2"): 600, ("old1", "c2"): 700, ("new1", "c2"): 900, ("new2", "c2"): 800,
             ("base", "c4"): 900, ("old1", "c4"): 1500, ("new1", "c4"): 1300, ("new2", "c4"): 1700}
        res = J.judge(make(n))
        for cond in CONDS:
            v = {k: n[(k, cond)] for k in ("base", *MTP)}
            for family, key, ref in (("E", "old1", "base"), ("E", "new1", "base"), ("E", "new2", "base"),
                                     ("C", "old1", "new2"), ("D", "new1", "new2"), ("W", "new1", "old1")):
                with self.subTest(cond=cond, family=family, key=key):
                    c = comp(res, family, cond, key)
                    self.assertEqual((c["keys"], c["arms"]), ((key, ref), (A(key, cond), A(ref, cond))))
                    self.assertAlmostEqual(math.exp(c["m"]), v[key] / v[ref], places=12)

    def test_exactly_two_per_cent_slower_is_not_more(self):
        for n, shown in ((980, False), (979, True)):
            for family, slow, ref in (("C", "old1", "new2"), ("D", "new1", "new2")):
                res = J.judge(make({(k, c): (500 if k == "base" else n if k == slow else 1000)
                                    for k in ("base", *MTP) for c in CONDS}))
                for cond in CONDS:
                    with self.subTest(family=family, n=n, cond=cond):
                        self.assertIs(comp(res, family, cond, slow)["shown"], shown)

    def test_w_is_shown_above_exactly_two_per_cent(self):
        for n, shown in ((980, False), (981, True)):
            res = J.judge(make({("new1", c): n for c in CONDS} | {("old1", c): 1000 for c in CONDS}))
            for cond in CONDS:
                with self.subTest(n=n, cond=cond):
                    self.assertIs(comp(res, "W", cond, "new1")["shown"], shown)

    def test_exactly_one_per_cent_is_faster_and_not_eligible(self):
        for n, faster, eligible in ((1000, False, False), (1010, True, False), (1011, True, True)):
            res = J.judge(make({(k, c): n for k in MTP for c in CONDS}))
            for cond in CONDS:
                with self.subTest(n=n, cond=cond):
                    for key in MTP:
                        c = comp(res, "E", cond, key)
                        self.assertEqual((c["shown"], c["eligible"]), (faster, eligible))
                    got = res["conditions"][cond]
                    self.assertEqual(got["eligible"], dict.fromkeys(MTP, eligible))
                    self.assertEqual(got["setting"], "new1" if eligible else "base")


class TheCollapses(unittest.TestCase):
    def test_a_counted_one_removes_its_sub_block_from_its_arm_s_comparisons(self):
        uses = {"old1": {("E", "old1"), ("C", "old1"), ("W", "new1")},
                "new1": {("E", "new1"), ("D", "new1"), ("W", "new1")},
                "new2": {("E", "new2"), ("C", "old1"), ("D", "new1")}}
        for cond in FLIGHT:
            for key in MTP:
                for k in (4, 5):
                    with self.subTest(arm=A(key, cond), collapsed=k):
                        data = make()
                        loop(data, A(key, cond), range(k))
                        res = J.judge(data)
                        for c in res["comparisons"]:
                            mine = c["cond"] == cond and (c["family"], c["keys"][0]) in uses[key]
                            self.assertEqual(c["lost"], list(range(k)) if mine else [], (c["family"], c["keys"]))
                        self.assertEqual(not_judged(res, cond), uses[key] if k == 5 else set())
                        got = res["conditions"][cond]
                        self.assertEqual(got["lost"], {(f, x): list(range(k)) if (f, x) in uses[key] else []
                                                       for f, x in ALL_SIX})
                        self.assertEqual(got["collapses"][key]["counted"], {"repeat": k, "acceptance": 0})
                        self.assertEqual(got["collapses"][key]["listed"], {"repeat": 0, "acceptance": 0})

    def test_the_old_file_left_unjudged_by_its_own_collapses_stays(self):
        data = make()
        loop(data, A("old1", "c4"), range(5))
        res = J.judge(data)
        got = res["conditions"]["c4"]
        self.assertEqual((got["decided"], got["setting"], got["unjudged"]), (False, "old1", {"old1"}))
        self.assertTrue(res["conditions"]["c2"]["decided"])

    def test_each_comparison_with_and_without_the_removed(self):
        data = make()
        put(data, A("new2", "c2"), 0, [request(2000, "c2", t) for t in TAGS])
        loop(data, A("new2", "c2"), [0])
        c = comp(J.judge(data), "E", "c2", "new2")
        self.assertAlmostEqual(c["m"], math.log(1.25), places=12)
        logs = [math.log(2.0)] + [math.log(1.25)] * 7
        self.assertAlmostEqual(c["unremoved"]["m"], sum(logs) / 8, places=12)
        half = t_quantile(1 - 0.05 / 18, 7) * st.stdev(logs) / math.sqrt(8)
        self.assertAlmostEqual(c["unremoved"]["hi"], sum(logs) / 8 + half, places=7)
        self.assertEqual((c["subs"], c["lost"]), (list(range(1, 8)), [0]))

    def test_the_estimate_with_the_removed_carries_no_verdict(self):
        fails = make()
        for t in TAGS[:5]:
            row(fails, A("base"), 0, t)["content"] = "another answer"
        crashed = make()
        crash(crashed, A("new2", "c2"), 5)
        for name, data, why in (("judged", make(), []), ("a stop marker", make(), ["a stop marker"]),
                                ("the crash rule", crashed, []), ("the known negative", fails, [])):
            with self.subTest(name):
                got = [set(c["unremoved"]) for c in J.judge(data, why)["comparisons"] if c["cond"] != "off"]
                self.assertEqual(got, [{"m", "se", "df", "lo", "hi"}] * 12)

    def test_a_response_that_did_not_count_still_collapses_its_arm_run(self):
        data = make()
        loop(data, A("new2", "c2"), [2])
        uncount(data, A("new2", "c2"), TAGS[:1], [2])          # in the arm-run's rows, out of the table
        res = J.judge(data)
        self.assertEqual(comp(res, "E", "c2", "new2")["lost"], [2])
        self.assertEqual([(h["arm"], h["sub"], h["counted"]) for h in res["collapses"]], [(A("new2", "c2"), 2, True)])

    def test_a_baseline_s_are_described_and_never_removed(self):
        for cond in FLIGHT:
            with self.subTest(cond=cond):
                data = make()
                loop(data, A("base", cond), SUBS)
                res = J.judge(data)
                self.assertEqual({tuple(c["lost"]) for c in res["comparisons"]}, {()})
                self.assertEqual(not_judged(res, cond), set())
                got = res["conditions"][cond]["collapses"]["base"]
                self.assertEqual((got["listed"]["repeat"], got["counted"]["repeat"]), (8, 0))

    def test_at_one_in_flight_it_is_listed_and_removes_nothing(self):
        data = make()
        for key in MTP:
            loop(data, A(key), SUBS)
        res = J.judge(data)
        self.assertEqual(not_judged(res, "off"), set())
        for c in res["comparisons"]:
            self.assertEqual(c["lost"], [])
            if c["cond"] == "off":
                self.assertEqual(c["prompts"], 100)
        got = res["conditions"]["off"]["collapses"]
        self.assertEqual([(got[k]["listed"]["repeat"], got[k]["counted"]["repeat"]) for k in MTP], [(8, 0)] * 3)
        self.assertEqual({(h["rule"], h["unit"], h["counted"]) for h in res["collapses"]}, {("repeat", 2, False)})

    def test_the_acceptance_rule_from_depth_two_alone(self):
        data = make()
        for key in MTP:
            for s in SUBS:
                row(data, A(key, "c2"), s, TAGS[0])["timings"] = {"draft_n": 300, "draft_n_accepted": 290}
        res = J.judge(data)
        self.assertEqual({h["arm"] for h in res["collapses"]}, {A("new2", "c2")})
        got = res["conditions"]["c2"]["collapses"]
        self.assertEqual(got["new2"]["counted"], {"repeat": 0, "acceptance": 8})
        self.assertEqual(comp(res, "E", "c2", "new2")["lost"], list(SUBS))
        self.assertEqual(comp(res, "E", "c2", "old1")["lost"], [])

    def test_a_retried_arm_run_is_searched_in_its_retry(self):
        data = make()
        rows = [request(1250, "c2", t) for t in TAGS]
        rows[3]["content"] = LOOP
        put(data, A("new1", "c2"), 6, rows, rnd="retry2")
        res = J.judge(data)
        self.assertEqual([(h["arm"], h["sub"], h["tag"]) for h in res["collapses"]], [(A("new1", "c2"), 6, TAGS[3])])


class TheCrashRule(unittest.TestCase):
    def test_every_mtp_arm_against_its_condition_s_baseline(self):
        """Equal tokens: k own crashes and none of the baseline's have p = 0.5 ** k."""
        for cond in CONDS:
            for key in MTP:
                for k, failing in ((4, False), (5, True)):
                    with self.subTest(arm=A(key, cond), crashes=k):
                        data = make()
                        crash(data, A(key, cond), k)
                        res = J.judge(data)
                        self.assertEqual(res["failing"], {A(key, cond)} if failing else set())
                        got = res["crash"][A(key, cond)]
                        self.assertEqual((got["against"], got["own"], got["base"]), (A("base", cond), k, 0))
                        self.assertAlmostEqual(got["p"], 0.5 ** k, places=12)
                        self.assertEqual(len(res["crash"]), 9)

    def test_another_condition_s_baseline_is_not_counted(self):
        data = make()
        crash(data, A("base", "c2"), 5)
        crash(data, A("new1", "c2"), 5)
        crash(data, A("new1", "c4"), 5)
        self.assertEqual(J.judge(data)["failing"], {A("new1", "c4")})

    def test_the_classes_that_count(self):
        for cls, failing in (("D", True), ("O", True), ("P", False)):
            with self.subTest(cls=cls):
                data = make()
                crash(data, A("old1", "c2"), 5, cls=cls)
                self.assertEqual(J.judge(data)["failing"], {A("old1", "c2")} if failing else set())

    def test_an_unreadable_kernel_log(self):
        data = make()
        crash(data, A("old1"), 5)
        crash(data, A("base"), 5, cls="O", read=False)          # left out of the baseline's count
        got = J.judge(data)["crash"][A("old1")]
        self.assertEqual((got["base"], got["failing"], got["rests_on_unreadable"]), (0, True, False))
        data = make()
        crash(data, A("old1"), 5, cls="O", read=False)          # counted against an MTP arm, and flagged
        got = J.judge(data)["crash"][A("old1")]
        self.assertEqual((got["own"], got["failing"], got["unreadable"], got["rests_on_unreadable"]),
                         (5, True, 5, True))

    def test_the_tokens_of_every_round(self):
        data = make()
        crash(data, A("new2", "c4"), 5)
        data["runs"][("retry", A("new2", "c4"), 0)] = {"tokens": 1_000_000, "res": None}
        got = J.judge(data)["crash"][A("new2", "c4")]
        self.assertEqual((got["tokens"], got["base_tokens"]), (1_080_000, 80_000))
        self.assertAlmostEqual(got["p"], (1_080_000 / 1_160_000) ** 5, places=12)
        self.assertFalse(got["failing"])

    def test_a_failing_arm_is_not_judged_nor_any_comparison_that_uses_it(self):
        uses = {"old1": {("E", "old1"), ("C", "old1"), ("W", "new1")},
                "new1": {("E", "new1"), ("D", "new1"), ("W", "new1")},
                "new2": {("E", "new2"), ("C", "old1"), ("D", "new1")}}
        for cond in CONDS:
            for key in MTP:
                with self.subTest(arm=A(key, cond)):
                    data = make()
                    crash(data, A(key, cond), 5)
                    res = J.judge(data)
                    for other in CONDS:
                        self.assertEqual(not_judged(res, other), uses[key] if other == cond else set())
                    got = res["conditions"][cond]
                    self.assertEqual((got["failing"], got["eligible"][key], got["decided"]), ({key}, False, True))
                    self.assertNotEqual(got["setting"], key)
                    self.assertIn("crash rule", comp(res, "E", cond, key)["why"])

    def test_it_is_printed_for_a_run_without_verdicts(self):
        data = make()
        crash(data, A("new1", "c2"), 5)
        res = J.judge(data, ["a stop marker"])
        self.assertEqual(res["failing"], {A("new1", "c2")})
        self.assertTrue(res["crash"][A("new1", "c2")]["failing"])


class TheDecision(unittest.TestCase):
    def one(self, cond: str, data: dict, **kw) -> dict:
        return J.judge(data, **kw)["conditions"][cond]

    def test_where_the_old_file_is_slower(self):
        for cond in CONDS:
            for new1, setting in ((1250, "new1"), (1100, "new2")):
                with self.subTest(cond=cond, new1=new1):
                    got = self.one(cond, make({("old1", cond): 1100, ("new1", cond): new1}))
                    self.assertEqual((got["c"], got["d"], got["setting"], got["decided"]),
                                     (True, new1 == 1100, setting, True))
                    self.assertEqual((got["w_read"], got["d_read"]), (False, True))

    def test_where_it_is_not(self):
        got = self.one("off", make())
        self.assertEqual((got["c"], got["d"], got["w"], got["setting"]), (False, False, True, "new1"))
        self.assertEqual((got["w_read"], got["d_read"]), (True, True))      # D turns new1 into old1
        got = self.one("off", make({("new1", "off"): 1100}))
        self.assertEqual((got["c"], got["d"], got["w"], got["setting"]), (False, True, False, "old1"))
        self.assertEqual((got["w_read"], got["d_read"]), (True, False))     # the old file either way

    def test_an_unjudged_d_is_not_one_that_shows_nothing(self):
        data = make({("old1", "c2"): 1100})
        drop(data, A("new1", "c2"), (5, 6, 7))
        drop(data, A("new2", "c2"), (0, 1, 2))
        res = J.judge(data)
        self.assertEqual(not_judged(res, "c2"), {("D", "new1")})
        got = res["conditions"]["c2"]
        self.assertEqual((got["c"], got["d"], got["setting"], got["decided"]), (True, None, "new2", True))

    def test_an_arm_that_fails_the_crash_rule_and_lacks_data_wants_none(self):
        for cond in FLIGHT:
            with self.subTest(cond=cond):
                data = make()
                drop(data, A("old1", cond), range(5))
                self.assertEqual((self.one(cond, data)["decided"], self.one(cond, data)["setting"]), (False, "old1"))
                crash(data, A("old1", cond), 5)
                res = J.judge(data)
                got = res["conditions"][cond]
                self.assertTrue(comp(res, "E", cond, "old1")["lacks"])
                self.assertEqual((got["decided"], got["setting"], got["failing"]), (True, "new1", {"old1"}))

    def test_no_arm_eligible(self):
        slow = {(k, "c2"): 1000 for k in MTP}
        got = self.one("c2", make(slow))
        self.assertEqual((got["decided"], got["setting"]), (True, "base"))
        data = make(slow)
        drop(data, A("new2", "c2"), range(5))                # one MTP arm unjudged against the baseline
        got = self.one("c2", data)
        self.assertEqual((got["decided"], got["setting"]), (False, "old1"))

    def test_without_verdicts(self):
        res = J.judge(make({("old1", c): 1100 for c in CONDS}), ["ACTIVITY.txt is missing"])
        self.assertTrue(res["gated"])
        self.assertEqual({c["shown"] for c in res["comparisons"]}, {None})
        self.assertEqual({c["why"] for c in res["comparisons"]}, {"no verdicts in this run"})
        for cond in CONDS:
            got = res["conditions"][cond]
            self.assertEqual((got["decided"], got["setting"], got["w_read"], got["d_read"]),
                             (False, "old1", None, None))

    def test_a_material_reason_gates_the_run(self):
        data = make()
        data["material"] = ["sq1 ran another prompt file"]
        res = J.judge(data)
        self.assertEqual((res["gated"], res["why_gated"]), (True, ["sq1 ran another prompt file"]))
        self.assertEqual({c["shown"] for c in res["comparisons"]}, {None})

    def test_the_old_file_that_fails_the_crash_rule_with_no_decision(self):
        data = make()
        crash(data, A("old1", "c4"), 5)
        res = J.judge(data, ["a stop marker"])
        self.assertEqual({c: res["conditions"][c]["setting"] for c in CONDS}, {"off": "old1", "c2": "old1", "c4": "base"})

    def test_another_committed_run_counts_only_without_verdicts(self):
        other = {A("old1", "c2")}
        for name, data, why, setting in (("verdicts", make(), [], "new1"), ("no verdicts", make(), ["stopped"], "base")):
            with self.subTest(name):
                got = self.one("c2", data, why_gated=why, elsewhere=other)
                self.assertEqual(got["setting"], setting)
                self.assertEqual(got["failing"], set() if name == "verdicts" else {"old1"})
        data = make()
        for i in range(5):
            row(data, A("base"), 0, TAGS[i])["content"] = "another answer"
        got = self.one("c2", data, elsewhere=other)
        self.assertEqual((got["decided"], got["setting"]), (False, "base"))

    def test_another_run_counts_where_the_known_negative_is_not_judged(self):
        data = make()
        for key in ("base", *MTP):
            drop(data, A(key), range(4))
        res = J.judge(data, elsewhere={A("old1", "c2")})
        self.assertEqual((res["gated"], res["kn"]["holds"]), (False, None))
        self.assertEqual({c: res["conditions"][c]["setting"] for c in CONDS}, {"off": "old1", "c2": "base", "c4": "old1"})


def predicted() -> dict:
    """A run as the list predicts it: at off the old file at depth 1 is 0.91 of depth 2 and the new one 0.90."""
    return make({("new2", "off"): 1500, ("old1", "off"): 1365, ("new1", "off"): 1350,
                 ("new2", "c2"): 1225, ("new2", "c4"): 1190})


def scores(res: dict) -> dict:
    return {p["what"]: p["held"] for p in res["predictions"]}


KN = "the known negative holds"
E = {(c, k): f"E at {c}: {t} faster than no speculation"
     for c in CONDS for k, t in (("old1", "old file, depth 1"), ("new1", "new file, depth 1"),
                                 ("new2", "new file, depth 2"))}
RANGE = {c: f"at {c}, new file, depth 2 over no speculation, within {lo} to {hi}"
         for c, lo, hi in (("off", "1.45", "1.56"), ("c2", "1.22", "1.23"), ("c4", "1.18", "1.20"))}
C_DIR, C_RANGE = "C at off: shown more than 2 % slower", "C at off: the estimate within 0.87 to 0.95"
D_DIR = "D at off: shown more than 2 % slower"
NOT_PREDICTED = ("C and D at c2 and c4", "W at off, c2 and c4", "the settings at c2 and c4")
SET = "the setting at off: new file, depth 2"
SCORED = {KN, C_DIR, C_RANGE, D_DIR, SET, *E.values(), *RANGE.values()}


class TheScoring(unittest.TestCase):
    def not_scored(self, res: dict) -> set:
        for p in res["predictions"]:                            # scored, or not scored for a stated reason
            self.assertEqual(p["held"] is None, bool(p["why"]), p)
        return {p["what"] for p in res["predictions"] if p["held"] is None} - set(NOT_PREDICTED)

    def test_every_item_on_its_own(self):
        res = J.judge(predicted())
        got = scores(res)
        self.assertEqual(set(got), SCORED | set(NOT_PREDICTED))
        self.assertEqual({k: got[k] for k in SCORED}, dict.fromkeys(SCORED, True))
        self.assertEqual({got[k] for k in NOT_PREDICTED}, {None})
        self.assertEqual(sorted(p["n"] for p in res["predictions"]), [1] + [2] * 12 + [3, 3, 4, 5, 6, 7, 7])

    def test_a_verdict_and_a_setting_can_be_wrong(self):
        data = make({("new2", "off"): 1500, ("old1", "off"): 1500, ("new1", "off"): 1350, ("new1", "c2"): 1000,
                     ("new2", "c2"): 1225, ("new2", "c4"): 1190})
        res = J.judge(data)
        got = scores(res)
        self.assertEqual((got[C_DIR], got[C_RANGE], got[D_DIR], got[E[("c2", "new1")]]), (False, False, True, False))
        # C does not show the old file slower, and D is not read: it is scored all the same
        self.assertEqual((res["conditions"]["off"]["d_read"], res["conditions"]["off"]["setting"]), (False, "old1"))
        self.assertIs(got[SET], False)

    def test_a_range_is_on_the_estimate_rounded_half_up(self):
        for new2, held in ((15649, True), (15651, False), (14451, True), (14449, False)):
            with self.subTest(new2=new2):
                data = make({("base", "off"): 10000, ("old1", "off"): new2, ("new1", "off"): new2,
                             ("new2", "off"): new2})
                self.assertIs(scores(J.judge(data))[RANGE["off"]], held)
        for old1, held in ((9549, True), (9551, False), (8651, True), (8649, False)):
            with self.subTest(old1=old1):
                data = make({("base", "off"): 5000, ("old1", "off"): old1, ("new1", "off"): 10000,
                             ("new2", "off"): 10000})
                self.assertIs(scores(J.judge(data))[C_RANGE], held)

    def test_the_estimate_a_range_prints_is_cut_not_rounded(self):
        data = make({("base", "off"): 1_000_000} | {(k, "off"): 1_444_996 for k in MTP})
        got = next(p for p in J.judge(data)["predictions"] if p["what"] == RANGE["off"])
        self.assertIs(got["held"], False)
        self.assertRegex(got["got"], r"^1\.44499\d, rounded 1\.44$")       # never "1.4450, rounded 1.44"

    def test_each_range_is_its_condition_s(self):
        data = make({("new2", "off"): 1225, ("new2", "c2"): 1190, ("new2", "c4"): 1500})
        got = scores(J.judge(data))
        self.assertLessEqual(set(RANGE.values()), set(got))
        self.assertEqual([got[RANGE[c]] for c in CONDS], [False, False, False])

    def test_without_verdicts_the_first_alone_is_scored(self):
        res = J.judge(predicted(), ["a stop marker"])
        self.assertEqual(self.not_scored(res), SCORED - {KN})
        self.assertIs(scores(res)[KN], True)

    def test_a_run_not_as_registered_scores_nothing(self):
        data = predicted()
        data["material"] = ["sq1 ran another prompt file"]
        res = J.judge(data)
        self.assertEqual(self.not_scored(res), SCORED)
        self.assertEqual({p["why"] for p in res["predictions"] if p["what"] == KN}, {"sq1 ran another prompt file"})

    def test_a_known_negative_that_fails(self):
        data = predicted()
        for t in TAGS[:5]:
            row(data, A("base"), 0, t)["content"] = "another answer"
        res = J.judge(data)
        self.assertIs(scores(res)[KN], False)
        self.assertEqual(self.not_scored(res), SCORED - {KN})

    def test_a_known_negative_not_judged(self):
        data = predicted()
        for key in ("base", *MTP):
            drop(data, A(key), range(4))
        self.assertEqual(self.not_scored(J.judge(data)), SCORED)

    def test_a_comparison_not_judged(self):
        data = predicted()
        drop(data, A("new2", "c4"), range(5))
        self.assertEqual(self.not_scored(J.judge(data)), {E[("c4", "new2")], RANGE["c4"]})
        data = predicted()
        uncount(data, A("new1"), TAGS[:11], range(4))           # left out of the known negative
        self.assertEqual(self.not_scored(J.judge(data)), {E[("off", "new1")], D_DIR})

    def test_an_arm_that_fails_the_crash_rule(self):
        for key, out in (("old1", {E[("off", "old1")], C_DIR, C_RANGE}),
                         ("new1", {E[("off", "new1")], D_DIR}),
                         ("new2", {E[("off", "new2")], RANGE["off"], C_DIR, C_RANGE, D_DIR, SET})):
            with self.subTest(arm=key):
                data = predicted()
                crash(data, A(key), 5)
                res = J.judge(data)
                self.assertTrue(res["conditions"]["off"]["decided"])
                self.assertEqual(self.not_scored(res), out)

    def test_no_decision_at_off(self):
        data = predicted()
        uncount(data, A("old1"), TAGS[:11], range(4))
        res = J.judge(data)
        self.assertFalse(res["conditions"]["off"]["decided"])
        self.assertEqual(self.not_scored(res), {E[("off", "old1")], C_DIR, C_RANGE, SET})

    def test_the_named_arm_not_judged_against_no_speculation(self):
        data = predicted()
        uncount(data, A("new2"), TAGS[:11], range(4))
        res = J.judge(data)
        self.assertTrue(res["conditions"]["off"]["decided"])
        self.assertIn(SET, self.not_scored(res))

    def test_a_list_that_does_not_read(self):
        text = J.PREREG.read_text(encoding="utf-8")
        where = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, where)
        line = "4. D at thinking off, the new file at depth 1 against depth 2: shown more than 2 % slower."
        start = text.index("\n## Phase R:")
        for name, edited in (("reworded", text.replace(line, line.replace("2 %", "3 %"))),
                             ("twice", text.replace(line, line + "\n" + line)),
                             ("no section", text[:start] + text[start:].replace("\n## Phase R:", "\n## Phase X:"))):
            with self.subTest(name):
                path = Path(where) / "prereg.md"
                path.write_text(edited, encoding="utf-8")
                with mock.patch.object(J, "PREREG", path):
                    got = J.judge(predicted())["predictions"]
                self.assertEqual([(p["what"], p["held"]) for p in got], [("the predictions", None)])

    def test_the_list_is_read_from_phase_r_s_section_alone(self):
        text = J.PREREG.read_text(encoding="utf-8")
        where = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, where)
        path = Path(where) / "prereg.md"
        later = "\n## Phase S: later\n\n7. The setting: off: new file, depth 2; c2: not predicted; c4: not predicted.\n"
        path.write_text(text + later, encoding="utf-8")
        with mock.patch.object(J, "PREREG", path):
            self.assertEqual(J.registered_predictions(), {"e": {"off": (1.45, 1.56), "c2": (1.22, 1.23),
                                                                "c4": (1.18, 1.20)}, "c": (0.87, 0.95)})


class TheInput(unittest.TestCase):
    def test_another_phase_s_arm_or_block_is_refused(self):
        def tab(d):
            d["tab"][("baseline-u4897f07-mtp1207", 0, TAGS[0])] = {"row": request(1000, "off", TAGS[0])}

        def counted(d):
            d["counted"][(A("base"), 8)] = "sq1"

        def runs(d):
            d["runs"][("sq1", "spec-mtpe-n2-u4897f07-mtp1207", 0)] = {"tokens": 1, "res": None}

        def crashed(d):
            crash(d, "baseline-u4897f07-mtp1207", 1)

        for name, add in (("tab", tab), ("counted", counted), ("runs", runs), ("crashes", crashed)):
            with self.subTest(name):
                data = make()
                add(data)
                with self.assertRaises(Exception) as got:      # the guard's own refusal, not a later stumble
                    J.judge(data)
                self.assertIn("not an arm and sub-block of Phase R", str(got.exception))
                self.assertIsInstance(got.exception, ValueError)


if __name__ == "__main__":
    unittest.main()
