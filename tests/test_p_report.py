"""analysis/p_report.py: Phase P's report (PREREGISTRATION.md, Phase P; bench/P_HARNESS.md, item 5).

Two kinds of input. The families, the known negative, the crash rule, the collapses, the retries and the
predictions are tested on arm-runs built here for the real prompt list, each rate set so that each verdict and
each gate goes both ways. The report as a whole is tested on a square the runner wrote against the fake build's
server (tests.test_phase_p's PKit, the real layout of a run's directory): it reads it to the end, gives the same
bytes twice, and gives the verdicts its rates set. Every level and threshold is analysis/p_predictions.py's.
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
import tests.test_phase_p as TP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import h_report as H  # noqa: E402
import p_predictions as PP  # noqa: E402
import p_report as PR  # noqa: E402

ARMS = list(PP.ARMS)
ORDER, META = H.prompt_meta()
IDX = {a: i for i, a in enumerate(ARMS)}
M1, B1 = PP.MTP, PP.BASE
M0, B0 = PP.arm(True, think=False), PP.arm(False, think=False)
M2, B2, M4, B4 = PP.arm(True, 2), PP.arm(False, 2), PP.arm(True, 4), PP.arm(False, 4)


def tearDownModule():
    TP.tearDownModule()


def noise(arm: str, i: int, b: int) -> float:
    return 0.003 * (((i * 5 + b * 3 + IDX[arm] * 7) % 9) - 4)


def make_data(eff: dict | None = None, order=ORDER, text=None, skip=None, blk=None, quiet=False) -> dict:
    """Counted arm-runs for every arm and block: each request's log rate noise + eff[arm] (+ blk(arm, b), a
    block's term); at N in flight N workers draw the prompts in order, each sending its next when its last ended,
    so the window's rate while the server is full is about N times a request's."""
    eff = eff or {}
    runs, counted, tab = {}, {}, {}
    for b in range(PR.REPEATS):
        for arm in ARMS:
            if skip and skip(arm, b):
                continue
            n = PR.level(arm)
            free = [0.0] * n
            rows = []
            for i, t in enumerate(order):
                w = min(range(n), key=lambda k: (free[k], k))
                lr = (0.0 if quiet else noise(arm, i, b)) + eff.get(arm, 0.0) + (blk(arm, b) if blk else 0.0)
                tok = 1000
                ms = tok / math.exp(lr)
                r = {"tag": t, "predicted_n": tok, "predicted_ms": ms, "finish_reason": "length",
                     "reasoning_content": "" if not PR.thinks(arm) else "thinking",
                     "content": "the answer", "prompt_n": 100, "t_start": free[w], "t_end": free[w] + ms / 1000.0,
                     "slot": w, "attempt": 1, "server_instance": 1, "wall_ms": ms}
                if text:
                    r["reasoning_content"], r["content"] = text(arm, b, t)
                free[w] += ms / 1000.0
                rows.append(r)
                tab[(arm, b, t)] = {"round": "sq1", "arm": arm, "block": b, "tag": t, "attempt": 1, "instance": 1,
                                    "row": r, "ok": True, "why": ""}
            runs[("sq1", arm, b)] = {"ok": True, "why": None, "tokens": 100 * len(order),
                                     "res": {"rows": rows, "crashed": []}}
            counted[(arm, b)] = "sq1"
    return {"tab": tab, "order": list(order), "meta": META, "runs": runs, "counted": counted, "crashes": [],
            "material": [], "problems": [], "notes": [], "not_counted": [], "records": {}, "man": {}}


def fam_of(data, failing=(), gated=False, kn="holds", hits=()):
    return PR.families(data, set(failing), gated, kn, list(hits))


G = math.log(1.3)


class TheFamilies(unittest.TestCase):
    def test_t1_and_t2_each_way(self):
        for g, want in ((G, "faster"), (-G, "slower"), (0.0, "not shown")):
            with self.subTest(want=want):
                f = fam_of(make_data({M1: g, M0: g}))
                for k, arms in (("t1", (M0, B0)), ("t2", (M1, B1))):
                    c = f[k]
                    self.assertTrue(c["judged"], c["why"])
                    self.assertEqual(c["arms"], arms)
                    self.assertEqual(c["verdict"], want, k)
                    self.assertEqual(c["est"]["level"], PP.T_LEVEL)

    def test_t3_is_t1_over_t2(self):
        for g0, want in ((2 * G, "larger"), (0.0, "smaller"), (G, "not shown")):
            with self.subTest(want=want):
                c = fam_of(make_data({M1: G, M0: g0}))["t3"]
                self.assertTrue(c["judged"], c["why"])
                self.assertEqual(c["verdict"], want)
                self.assertAlmostEqual(math.exp(c["est"]["m"]), math.exp(g0 - G), places=3)

    def test_f1_and_f2_by_the_full_window_each_way(self):
        for g, want in ((G, "faster"), (-G, "slower")):
            with self.subTest(want=want):
                f = fam_of(make_data({M2: g, M4: g}, blk=lambda a, b: 0.01 * ((b * 3 + IDX[a]) % 4)))
                for k, n in (("f1", 2), ("f2", 4)):
                    c = f[k]
                    self.assertTrue(c["judged"], c["why"])
                    self.assertEqual(c["arms"], (PP.arm(True, n), PP.arm(False, n)))
                    self.assertEqual(c["verdict"], want)
                    self.assertEqual(c["est"]["level"], PP.F_LEVEL)
                    self.assertEqual(c["est"]["df"], PR.REPEATS - 1)
                    self.assertAlmostEqual(math.exp(c["est"]["m"]), math.exp(g), delta=0.03)

    def test_f_reads_the_window_while_the_server_is_full_not_the_tail(self):
        """A long last request in each MTP arm-run at two in flight: the whole arm-run's rate falls, the window's,
        which ends when the first worker goes idle, hardly moves."""
        d = make_data({M2: G})
        for b in range(PR.REPEATS):
            r = d["runs"][("sq1", M2, b)]["res"]["rows"][-1]
            r["predicted_ms"] += 600000.0
            r["t_end"] += 600.0
        c = fam_of(d)["f1"]
        self.assertTrue(c["judged"], c["why"])
        self.assertAlmostEqual(math.exp(c["est"]["m"]), math.exp(G), delta=0.05)
        rows = d["runs"][("sq1", M2, 0)]["res"]["rows"]
        self.assertLess(PR.D.whole_rate(rows), 0.5 * PR.D.full_load_rate(rows))

    def test_f3_and_f4_divide_by_the_gain_at_one_in_flight(self):
        for g, want in ((0.0, "smaller"), (2 * G, "larger")):
            with self.subTest(want=want):
                f = fam_of(make_data({M1: G, M2: g, M4: g}, blk=lambda a, b: 0.01 * ((b * 5 + IDX[a]) % 3)))
                for k in ("f3", "f4"):
                    c = f[k]
                    self.assertTrue(c["judged"], c["why"])
                    self.assertEqual(c["verdict"], want, k)
                    self.assertAlmostEqual(math.exp(c["est"]["m"]), math.exp(g - G), delta=0.03)

    def test_a_t_comparison_needs_five_blocks_per_prompt_and_loses_at_most_ten_prompts(self):
        for gone, judged in ((10, True), (11, False)):
            with self.subTest(gone=gone):
                lost = set(ORDER[:gone])
                d = make_data({M1: G})
                for b in range(PR.REPEATS - PP.MIN_BLOCKS + 1):
                    for t in lost:
                        d["tab"].pop((M1, b, t))
                c = fam_of(d)["t2"]
                self.assertEqual(c["judged"], judged, c["why"])
                if not judged:
                    self.assertIn(f"short of {PP.MIN_BLOCKS} blocks", c["why"])
        d = make_data({M1: G})
        for b in range(PR.REPEATS - PP.MIN_BLOCKS):
            for t in ORDER:
                d["tab"].pop((M1, b, t))
        self.assertTrue(fam_of(d)["t2"]["judged"])

    def test_thinking_off_with_reasoning_text_leaves_its_prompt_out_of_family_t(self):
        t = ORDER[3]
        d = make_data({M0: G})
        d["tab"][(B0, 2, t)]["row"]["reasoning_content"] = "some reasoning"
        f = fam_of(d)
        self.assertEqual(f["out"], {t})
        for k in ("t1", "t2", "t3"):
            self.assertIn(t, f[k]["est"]["gone"])
        # a short response leaves its prompt out from any arm, one at two in flight too: Rules says "any counted
        # request for it" (the report read the T arms alone until a review after p1's data; p1's eight prompts are
        # the same either way)
        for arm in ARMS:
            with self.subTest(arm=arm):
                d = make_data()
                self.assertEqual(fam_of(d)["out"], set())
                d["tab"][(arm, 0, t)]["row"]["predicted_n"] = 5
                self.assertEqual(fam_of(d)["out"], {t})
                self.assertEqual(PR.t_left_out_why(d["tab"]), {t: [f"{arm}: fewer than 32 tokens (rep0 5)"]})
                d = make_data()
                d["tab"][(arm, 3, t)]["row"]["finish_reason"] = "abort"
                self.assertEqual(PR.t_left_out_why(d["tab"]), {t: [f"{arm}: an end other than length or stop (rep3 abort)"]})
        # a thinking-on arm's reasoning text leaves nothing out, a thinking-off one's does, each reason its own
        d = make_data()
        d["tab"][(B1, 1, t)]["row"]["reasoning_content"] = "x"
        self.assertEqual(fam_of(d)["out"], set())
        d["tab"][(B0, 1, t)]["row"]["reasoning_content"] = "x"
        d["tab"][(M0, 4, t)]["row"]["predicted_n"] = 7
        self.assertEqual(PR.t_left_out_why(d["tab"]), {t: [f"{B0}: reasoning text with thinking off (rep1)",
                                                         f"{M0}: fewer than 32 tokens (rep4 7)"]})

    def test_an_f_needs_four_blocks_and_no_counted_collapse_in_its_mtp_arm(self):
        for kept, judged in ((4, True), (3, False)):
            with self.subTest(kept=kept):
                d = make_data({M2: G}, skip=lambda a, b, k=kept: a == M2 and b >= k)
                c = fam_of(d)["f1"]
                self.assertEqual(c["judged"], judged, c["why"])
                self.assertEqual(len(c["est"]["blocks"]), kept)
                if not judged:
                    self.assertIn("fewer than 4", c["why"])
        d = make_data({M2: G})
        hit = {"arm": M2, "block": 3, "round": "sq1", "tag": ORDER[0], "rule": "repeat", "unit": "ab", "counts": True}
        f = fam_of(d, hits=[hit])
        for k in ("f1", "f3"):
            self.assertFalse(f[k]["judged"])
            self.assertEqual(f[k]["why"], f"a counted collapse in {M2}")
            self.assertEqual(f[k]["held"], [3])
            self.assertEqual(f[k]["clean"]["blocks"], [b for b in range(PR.REPEATS) if b != 3])
            self.assertEqual(len(f[k]["est"]["blocks"]), PR.REPEATS)
        self.assertTrue(f["f2"]["judged"])
        # in the baseline it holds the arm-run out of the estimate without it, and judges the F
        f = fam_of(d, hits=[dict(hit, arm=B2)])
        self.assertTrue(f["f1"]["judged"], f["f1"]["why"])
        self.assertEqual(f["f1"]["held"], [3])
        # one that does not count holds nothing out
        f = fam_of(d, hits=[dict(hit, counts=False)])
        self.assertTrue(f["f1"]["judged"])
        self.assertEqual(f["f1"]["held"], [])

    def test_no_verdict_when_gated_a_crash_rule_fails_or_the_known_negative_does_not_hold(self):
        d = make_data({M1: G, M2: G})
        f = fam_of(d, gated=True)
        self.assertTrue(all(c["why"] == "no verdicts in this run" for c in f["comps"]))
        f = fam_of(d, failing={M2})
        self.assertEqual(f["f1"]["why"], f"{M2} failing the crash rule")
        self.assertEqual(f["f3"]["why"], f"{M2} failing the crash rule")
        self.assertTrue(f["t2"]["judged"] and f["f2"]["judged"] and f["f4"]["judged"])
        for kn in ("fails", "not judged"):
            f = fam_of(d, kn=kn)
            self.assertFalse(any(c["judged"] for c in f["comps"]), kn)
        self.assertEqual([c["key"] for c in fam_of(d)["comps"]], ["t1", "t2", "t3", "f1", "f2", "f3", "f4"])


class TheKnownNegative(unittest.TestCase):
    def test_it_holds_fails_and_is_not_judged_over_the_four_one_in_flight_arms(self):
        d = make_data()
        kn = PR.known_negative(d["tab"], ORDER)
        self.assertEqual((kn["state"], kn["judged"]), ("holds", 400))
        self.assertEqual(set(kn["states"]), set(PR.T_ARMS))
        # 4 differing pairs of 400 hold (1 %), 5 fail
        for k, state in ((4, "holds"), (5, "fails")):
            with self.subTest(k=k):
                d = make_data(text=lambda a, b, t, k=k: ("r", f"x{b}") if a == B1 and t in ORDER[:k] else ("r", "y"))
                self.assertEqual(PR.known_negative(d["tab"], ORDER)["state"], state)
        # an arm at two in flight whose text differs is not read
        d = make_data(text=lambda a, b, t: ("r", f"x{b}") if a == B2 else ("r", "y"))
        self.assertEqual(PR.known_negative(d["tab"], ORDER)["state"], "holds")
        # judged with five blocks: eleven prompts of an arm with five each are judged
        d = make_data()
        for b in range(PR.REPEATS - PP.MIN_BLOCKS):
            for t in ORDER[:11]:
                d["tab"].pop((M0, b, t))
        kn = PR.known_negative(d["tab"], ORDER)
        self.assertEqual((kn["state"], kn["judged"]), ("holds", 400))
        # more than ten prompts of an arm not judged
        for gone, state in ((10, "holds"), (11, "not judged")):
            with self.subTest(gone=gone):
                d = make_data()
                for b in range(PR.REPEATS - PP.MIN_BLOCKS + 1):
                    for t in ORDER[:gone]:
                        d["tab"].pop((M0, b, t))
                self.assertEqual(PR.known_negative(d["tab"], ORDER)["state"], state)


def crash(cls_inputs: dict, tokens=1000, **kw) -> dict:
    c = {"kernel_log_read": True, "xid_codes": [109], "cuda_error_line": False, "in_flight": [{"n4_checkpoint": True}],
         "client_in_flight": [], "exposure_prompt_tokens": tokens, "class": None}
    c.update(cls_inputs)
    c.update(kw)
    return c


class TheCrashes(unittest.TestCase):
    def test_a_crash_is_classed_from_its_record_by_the_registered_rule(self):
        for c, want in (({}, "D"), ({"in_flight": [{"n4_checkpoint": False}]}, "P"), ({"in_flight": []}, "P"),
                        ({"xid_codes": [109, 13]}, "O"), ({"xid_codes": []}, "O"), ({"cuda_error_line": True}, "O"),
                        ({"kernel_log_read": False}, "O"),
                        ({"client_in_flight": [{"server_alive": True}]}, "O"),
                        ({"client_in_flight": [{"server_alive": False}]}, "D")):
            with self.subTest(c=c):
                self.assertEqual(PR.counted_class(crash(c)), want)

    def test_the_crash_rule_is_each_mtp_arm_against_its_baseline_at_its_level_and_thinking_state(self):
        d = make_data()
        rule = PR.crash_rule(d)
        self.assertEqual({a: r["against"] for a, r in rule.items()}, {M1: B1, M0: B0, M2: B2, M4: B4})
        self.assertFalse(any(r["failing"] for r in rule.values()))
        for cls, failing in (("D", True), ("O", True), ("P", False)):
            with self.subTest(cls=cls):
                d = make_data()
                d["crashes"] = [{"round": "sq1", "arm": M4, "block": b, "crash": crash({}), "class": cls, "tokens": 1}
                                for b in range(5)]
                r = PR.crash_rule(d)
                self.assertEqual(r[M4]["own"], 5 if cls != "P" else 0)
                self.assertEqual(r[M4]["failing"], failing)
                self.assertFalse(r[M2]["failing"])
                # the same crashes in the baseline at that level count against no MTP arm
                d["crashes"] = [dict(c, arm=B4) for c in d["crashes"]]
                r = PR.crash_rule(d)
                self.assertEqual((r[M4]["own"], r[M4]["base"]), (0, 5 if cls != "P" else 0))
                self.assertFalse(r[M4]["failing"])
        # a crash whose kernel log could not be read: O in the MTP arm, left out of the baseline's count
        for who, own, base in ((M2, 5, 0), (B2, 0, 0)):
            with self.subTest(who=who):
                d = make_data()
                c = crash({"kernel_log_read": False})
                d["crashes"] = [{"round": "sq1", "arm": who, "block": b, "crash": c, "class": PR.counted_class(c),
                                 "tokens": 1} for b in range(5)]
                r = PR.crash_rule(d)[M2]
                self.assertEqual((r["own"], r["base"], r["failing"], r["rests_on_unreadable"]),
                                 (own, base, who == M2, who == M2))
        # with readable kernel logs the baseline's count them
        d = make_data()
        d["crashes"] = [{"round": "sq1", "arm": B2, "block": b, "crash": crash({}), "class": "O", "tokens": 1}
                        for b in range(5)]
        self.assertEqual(PR.crash_rule(d)[M2]["base"], 5)
        # five readable crashes of the MTP arm: failing, and not on unreadable logs
        d = make_data()
        d["crashes"] = [{"round": "sq1", "arm": M2, "block": b, "crash": crash({}), "class": "D", "tokens": 1}
                        for b in range(5)]
        self.assertEqual((PR.crash_rule(d)[M2]["failing"], PR.crash_rule(d)[M2]["rests_on_unreadable"]), (True, False))
        d = make_data()
        d["runs"][("sq1", M2, 0)]["tokens"] = 12345
        self.assertEqual(PR.crash_rule(d)[M2]["tokens"], 100 * len(ORDER) * PR.REPEATS - 100 * len(ORDER) + 12345)


class TheCollapses(unittest.TestCase):
    LOOP = "ab" * 600

    def data(self, where):
        """`where`: {(arm, block, tag)} whose responses loop."""
        return make_data(text=lambda a, b, t: ("r", self.LOOP if (a, b, t) in where else "fine"))

    def test_a_collapse_at_two_or_four_counts_unless_the_one_in_flight_thinking_on_arms_show_it(self):
        t = ORDER[5]
        hits = PR.collapses(self.data({(M2, 1, t)}))
        self.assertEqual([(h["arm"], h["block"], h["tag"], h["rule"], h["unit"], h["counts"]) for h in hits],
                         [(M2, 1, t, "repeat", PP.repeat_unit(PP.tail("r" + self.LOOP, 1000)), True)])
        self.assertIn(hits[0]["unit"], ("ab", "ba"))
        # the same loop, shifted, in a 1-in-flight thinking-on arm of another block: listed, not counted
        for one in (B1, M1):
            hits = PR.collapses(make_data(text=lambda a, b, t_, one=one: (
                "r", self.LOOP if (a, b, t_) == (M2, 1, t) else ("ba" * 600 if (a, b, t_) == (one, 6, t) else "x"))))
            self.assertEqual([(h["arm"], h["counts"]) for h in hits], [(one, None), (M2, False)], one)
        # in a thinking-off arm, or at another level, it is no evidence
        for other in (B0, M0, B4):
            hits = PR.collapses(self.data({(M2, 1, t), (other, 6, t)}))
            got = {h["arm"]: h["counts"] for h in hits}
            self.assertTrue(got[M2], other)
        # another unit is not the same way
        hits = PR.collapses(make_data(text=lambda a, b, t_: (
            "r", self.LOOP if (a, b, t_) == (M2, 1, t) else ("abc" * 400 if (a, b, t_) == (B1, 0, t) else "x"))))
        self.assertTrue({h["arm"]: h["counts"] for h in hits}[M2])

    def test_the_acceptance_rule_is_exempted_only_by_the_mtp_arm(self):
        t = ORDER[7]
        for one, counts in ((M1, False), (B1, True)):
            with self.subTest(one=one):
                d = make_data()
                for a, b in ((M4, 2), (one, 0)):
                    d["tab"][(a, b, t)]["row"]["timings"] = {"draft_n": 400, "draft_n_accepted": 390}
                hits = PR.collapses(d)
                self.assertEqual({h["arm"]: (h["rule"], h["counts"]) for h in hits}[M4], ("acceptance", counts))


class TheArmRuns(unittest.TestCase):
    """An arm-run counts when it ended without a crash, its server passes, its warm-up went one to each slot,
    its client reached N in flight, its slots' counts match its log, and it answered every prompt."""

    def res(self, arm, **kw):
        n = PR.level(arm)
        r = {"crashed": [], "max_client_requests_in_flight": n,
             "servers": [{"warmup": {"ok": True, "slots": list(range(n)), "requests": n}, "slot_problems": [],
                          "degrade_lines": 0}],
             "rows": [{"tag": t} for t in ORDER[:3]]}
        r.update(kw)
        return r

    def problem(self, res, arm, server=None):
        with mock.patch.object(PR.PC, "server_problem", lambda *a: server):
            return PR.armrun_problem(res, arm, {}, None, None, ORDER[:3])

    def test_each_reason_in_every_arm(self):
        for arm in ARMS:
            n = PR.level(arm)
            with self.subTest(arm=arm):
                self.assertIsNone(self.problem(self.res(arm), arm))
                self.assertEqual(self.problem(None, arm), "no record")
                self.assertEqual(self.problem(self.res(arm, crashed=[{}]), arm), "crashed")
                self.assertEqual(self.problem(self.res(arm), arm, server="x"), "its server: x")
                r = self.res(arm)
                r["servers"].append(dict(r["servers"][0]))
                self.assertEqual(self.problem(r, arm), "2 server instances, not one")
                r = self.res(arm)
                r["servers"][0]["warmup"]["slots"] = [n] * n
                self.assertEqual(self.problem(r, arm), f"its warm-up is not {n} requests, one to each slot")
                r = self.res(arm, max_client_requests_in_flight=n - 1)
                self.assertEqual(self.problem(r, arm), f"its client reached {n - 1} requests in flight, not {n}")
                r = self.res(arm)
                r["servers"][0]["slot_problems"] = ["slot 0"]
                self.assertEqual(self.problem(r, arm), "its slots' counts do not match its log: ['slot 0']")
                # at one in flight the line is a request's, read by Phase N's rule per request; at two and four
                # it names no task, and the arm-run does not count and is run again
                r = self.res(arm)
                r["servers"][0]["degrade_lines"] = 1
                if n == 1:
                    self.assertIsNone(self.problem(r, arm))
                else:
                    why = self.problem(r, arm)
                    self.assertEqual(why, "its log shows 1 `Drafts may degrade` lines, which name no task with "
                                          "requests in flight")
                    self.assertTrue(PR.retried(why))
                r = self.res(arm, rows=[{"tag": t} for t in ORDER[:2]])
                self.assertEqual(self.problem(r, arm), "it answered 2 of the 3 prompts once each")


class TheGates(unittest.TestCase):
    ENV = ("run: p1  seed: 20261228  arms: x\npilot: 0  client cpus: 8-10  sampler cpu: 11\n"
           "kernel log: read by sudo -n journalctl -k before the run\n"
           "positive control: pass results/pilot/pload_20261218_000000 pilot commit {s} run commit {s}\n"
           "model check: checked: 2 files, 2 distinct, 20.0 s\n"
           "git: {s} 0 modified tracked files\n")

    def reasons(self, env: str) -> list[str]:
        d = TG.scratch() / "results" / "p1_x"
        d.mkdir(parents=True, exist_ok=True)
        (d / "env.txt").write_text(env)
        data = {"problems": [], "man": {"offsets_zeroed": "2130,9751"}, "build": None, "material": []}
        with mock.patch.object(PR.G, "pilot_commit_problems", lambda a, b: []):
            return PR.gates(d, data)

    def test_the_kernel_log_the_control_the_files_and_the_run_each_way(self):
        reg = PR.NR.registered_files()
        q4, q4b = reg["qwen4"], reg["qwen4-second"]
        env = (self.ENV.format(s="ab" * 20) + f"new model file: {q4[0]} sha256 {q4[1]} ({q4[2]} bytes)\n"
               f"its second file: {q4b[0]} sha256 {q4b[1]} ({q4b[2]} bytes)\n")
        base = self.reasons(env)
        for line, why in (
                ("kernel log: read by sudo -n journalctl -k before the run\n",
                 "env.txt does not record that the kernel log was read before the run"),
                ("pload_", "env.txt records no passing control from a Phase P load pilot"),
                ("checked: 2 files, 2 distinct", "env.txt does not record Qwen4's two files hashed"),
                ("run: p1 ", "env.txt names run")):
            with self.subTest(why=why):
                self.assertFalse(any(why in x for x in base), (why, base))
                bad = env.replace(line, {"pload_": "nload_", "run: p1 ": "run: n1 ",
                                         "checked: 2 files, 2 distinct": "checked: 3 files, 3 distinct"}.get(line, ""))
                self.assertNotEqual(bad, env)
                self.assertTrue(any(why in x for x in self.reasons(bad)), why)


class TheRetries(unittest.TestCase):
    """D3's rule by whole arm-run: round 1 every crashed arm-run of the square, round 2 a baseline's again."""

    def data(self, crashed: dict) -> dict:
        d = make_data(order=ORDER[:2])
        for (rnd, arm, b) in crashed:
            d["runs"][(rnd, arm, b)] = {"ok": False, "why": crashed[(rnd, arm, b)], "tokens": 0, "res": {}}
            if d["counted"].get((arm, b)) == rnd:
                del d["counted"][(arm, b)]
        return d

    def retries(self, data, n, made=()):
        d = TG.scratch() / "results" / "p1_x"
        d.mkdir(parents=True, exist_ok=True)
        for x in made:
            (d / x).mkdir()
        with mock.patch.object(PR, "load", lambda run_dir: data):
            return PR.retries(d, n)

    def test_round_one_every_crashed_arm_run_and_round_two_a_baselines_again(self):
        d = self.data({("sq1", M4, 2): "crashed", ("sq1", B2, 5): "crashed", ("sq1", M1, 0): "its server: x"})
        self.assertEqual(self.retries(d, 1), [(M4, 2), (B2, 5)])
        self.assertEqual(self.retries(d, 1, made=[f"retry_{M4}_rep2"]), [(B2, 5)])
        d = self.data({("sq1", M4, 2): "crashed", ("sq1", B2, 5): "crashed", ("retry", M4, 2): "crashed",
                       ("retry", B2, 5): "crashed"})
        self.assertEqual(self.retries(d, 2), [(B2, 5)])
        self.assertEqual(self.retries(d, 2, made=[f"retry2_{B2}_rep5"]), [])
        # a retry that counted is not run again
        d = self.data({("sq1", B2, 5): "crashed"})
        d["runs"][("retry", B2, 5)] = {"ok": True, "why": None, "tokens": 0, "res": {}}
        d["counted"][(B2, 5)] = "retry"
        self.assertEqual(self.retries(d, 2), [])
        # a missing record is retried as a crash is, and so is a `Drafts may degrade` line at two or four
        d = self.data({("sq1", B0, 7): "no record"})
        self.assertEqual(self.retries(d, 1), [(B0, 7)])
        deg = PR.DEGRADE_WHY.format(2)
        # the reason matched whole, never by its first words
        self.assertTrue(PR.retried(deg))
        self.assertFalse(PR.retried("its log shows 2 lines of another kind"))
        self.assertFalse(PR.retried(deg + " and more"))
        d = self.data({("sq1", M2, 4): deg, ("sq1", B4, 1): deg, ("sq1", M4, 0): "crashed"})
        self.assertEqual(self.retries(d, 1), [(M4, 0), (B4, 1), (M2, 4)])
        self.assertEqual((PR.degrade_runs(d, M2), PR.degrade_runs(d, B4), PR.degrade_runs(d, M4)), (1, 1, 0))
        d = self.data({("sq1", B4, 1): deg, ("retry", B4, 1): deg, ("sq1", M2, 4): deg, ("retry", M2, 4): deg})
        self.assertEqual(self.retries(d, 2), [(B4, 1)])
        self.assertEqual(PR.degrade_runs(d, B4), 2)

    def test_main_prints_arm_block_lines(self):
        d = self.data({("sq1", M4, 2): "crashed"})
        buf = io.StringIO()
        with mock.patch.object(PR, "load", lambda run_dir: d), contextlib.redirect_stdout(buf):
            rc = PR.main(["--retries", "1", str(TG.scratch())])
        self.assertEqual((rc, buf.getvalue()), (0, f"{M4} 2\n"))
        self.assertEqual(PR.main(["--retries", "3", "x"]), 2)


class ThePredictions(unittest.TestCase):
    def test_each_line_reads_once_from_the_section(self):
        reg = PR.registered_predictions()
        self.assertEqual(reg["t2"], (1.42, 1.51))
        self.assertEqual(set(reg), set(PR.PREDICTION_LINES))
        text = PR.section()
        with mock.patch.object(PR, "section", lambda: text.replace("7. F3:", "7. F3 :")):
            self.assertIsNone(PR.registered_predictions())

    def test_scored_as_the_section_says(self):
        d = make_data({M1: math.log(1.46), M0: G, M2: G, M4: G})
        fam = fam_of(d)
        kn = PR.known_negative(d["tab"], ORDER)
        got = dict(PR.predictions(fam, kn, False))
        # str() and get(): a missing line or a None fails the assertion instead of raising
        self.assertTrue(str(got.get("1, the known negative holds")).startswith("correct: 0 of 400 judged pairs"), got)
        self.assertIn("faster: correct; 1.46", got["2, T2 with thinking on"])
        self.assertIn("within 1.42 to 1.51: correct", got["2, T2 with thinking on"])
        self.assertEqual(got["3, T1 with thinking off"], "faster: correct")
        self.assertEqual(got["5, F1 and F2"], "F1 faster: correct; F2 faster: correct")
        self.assertEqual(got["6, F4 below 1"], "smaller: correct")
        self.assertEqual(got["7, F3 below 1"], "smaller: correct")
        d = make_data({M1: math.log(1.60), M2: 2 * G, M4: math.log(1.6) + 0.2})
        got = dict(PR.predictions(fam_of(d), kn, False))
        self.assertIn("outside 1.42 to 1.51: wrong", got["2, T2 with thinking on"])
        self.assertEqual(got["7, F3 below 1"], "larger: wrong")
        self.assertEqual(got["3, T1 with thinking off"], "not shown: wrong")
        got = dict(PR.predictions(fam_of(d, failing={M2}), kn, False))
        self.assertTrue(str(got.get("7, F3 below 1")).startswith("not scored"), got)
        got = PR.predictions(fam_of(d, gated=True), kn, True, ["the build is not the record's"])
        self.assertEqual(got, [("1, the known negative holds", "not scored: the build is not the record's"),
                               ("2 to 7", "not scored: no verdicts in this run")])


class PRunKit:
    """A square the runner wrote against the fake build's server: the eight arms in the registered square's
    order, eight blocks, the first four prompts of each arm-run (four, so that an arm at four in flight
    reaches four), as results/p1_x/sq1."""

    def __init__(self):
        # the warm-ups and the first four requests in flight at once by the fake server's barrier: an arm-run at
        # N in flight counts only when its client reached N
        self.k = k = TP.PKit({"max_tokens": 64, "p_hold": TP.HOLD})
        self.tags = k.tags(4)
        self.proc = k.run(BENCH_ARMS=",".join(ARMS), BENCH_ONLY_TAGS=",".join(self.tags), BENCH_ORDER="williams",
                          BENCH_REPEATS=str(PP.BLOCKS), BENCH_SCHEDULE_SEED=str(PP.SEED), timeout=900)
        self.dir = k.t / "results" / "p1_20261218_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(k.out), str(self.dir / "sq1"))
        self.man = json.loads((self.dir / "sq1" / "manifest.json").read_text())
        recs = {a: self.record(a, 0) for a in ARMS}
        base = {PP.BASE: recs[PP.BASE], PP.MTP: recs[PP.MTP]}
        self.argv = {a: r["servers"][0]["argv"] for a, r in base.items()}
        self.cpus = {s.get("cpus_allowed") for r in recs.values() for s in r["servers"]}
        F = TP.TN.FILES
        self.reg = {"qwen4": (F["qwen4"]["path"], TP.TN.TM.sha_of(k.new1), k.new1.stat().st_size),
                    "qwen36": (F["qwen36"]["path"], TP.TN.TM.sha_of(k.q36), k.q36.stat().st_size),
                    "qwen4-second": (F["qwen4"]["path"].replace("00001-of", "00002-of"), TP.TN.TM.sha_of(k.new2),
                                     k.new2.stat().st_size)}

    def record(self, arm: str, b: int, d: Path | None = None) -> dict:
        return json.loads(((d or self.dir) / "sq1" / f"{arm}__rep{b}.json").read_text())

    def copy(self) -> Path:
        d = TG.scratch() / "results" / self.dir.name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, b: int, fn) -> None:
        r = self.record(arm, b, d)
        fn(r)
        (d / "sq1" / f"{arm}__rep{b}.json").write_text(json.dumps(r))

    def patched(self, order=None):
        s = contextlib.ExitStack()
        NR = PR.NR
        s.enter_context(mock.patch.object(NR, "registered_files", lambda: self.reg))
        s.enter_context(mock.patch.object(NR.H, "h_argv", lambda man, arm: self.argv.get(arm)))
        s.enter_context(mock.patch.object(NR.H, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(NR, "CLIENT_CPUS", self.man["client_cpus"]))
        s.enter_context(mock.patch.object(NR, "read_build", lambda: (self.k.nbuild, self.k.nrec_sha, None)))
        s.enter_context(mock.patch.object(PR.PC, "KERNEL_LOG_CMD", self.man["kernel_log_cmd"]))
        s.enter_context(mock.patch.object(PR.PC, "XID_WAIT_S", self.man["xid_wait_s"]))
        if order is not None:
            meta = {t: META[t] for t in order}
            s.enter_context(mock.patch.object(PR.H, "prompt_meta", lambda *a, **k: (list(order), meta)))
            s.enter_context(mock.patch.object(PR, "gates", lambda run_dir, data: []))
        return s

    def main(self, *argv, order=None) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with self.patched(order), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = PR.main(list(argv))
        return rc, out.getvalue(), err.getvalue()


def rewrite_rates(run_dir: Path, factor) -> None:
    """Every row's predicted_ms, and its end time, times factor(arm, block, tag), in each place the report reads
    them: the row, its timings, its stream's closing timings and every step's end."""
    for f in sorted((run_dir / "sq1").glob("*__rep*.json")):
        rec = json.loads(f.read_text())
        for r in rec.get("rows") or []:
            x = factor(rec["arm"], rec.get("repeat"), r["tag"])
            old = r["predicted_ms"]
            r["predicted_ms"] = old * x
            r["t_end"] = r["t_end"] + old * (x - 1) / 1000.0
            for t in (r.get("timings"), ((r.get("stream") or {}).get("closing") or {}).get("timings")):
                if isinstance(t, dict) and "predicted_ms" in t:
                    t["predicted_ms"] = t["predicted_ms"] * x
            for s in (r.get("stream") or {}).get("steps") or []:
                s[1] = s[1] * x
        f.write_text(json.dumps(rec))


class TheRequestRate(unittest.TestCase):
    def test_per_prompt_and_pooled(self):
        a = [{"tag": "x", "row": {"predicted_n": 64, "predicted_ms": 500.0}},     # 128 tok/s
             {"tag": "x", "row": {"predicted_n": 128, "predicted_ms": 500.0}},    # 256
             {"tag": "y", "row": {"predicted_n": 100, "predicted_ms": 1000.0}}]   # 100
        # per prompt: x's mean log rate is log of sqrt(128 * 256), then the mean over x and y
        want = math.exp((math.log(math.sqrt(128.0 * 256.0)) + math.log(100.0)) / 2)
        self.assertAlmostEqual(PR.request_per_prompt_tok_s(a), want, places=9)
        # pooled: 292 tokens over 2 s
        self.assertAlmostEqual(PR.request_pooled_tok_s([x["row"] for x in a]), 146.0, places=9)
        self.assertIsNone(PR.request_per_prompt_tok_s([]))
        self.assertIsNone(PR.request_pooled_tok_s([]))

    def test_the_first_k_tokens_of_both(self):
        def row(n, steps):
            return {"row": {"predicted_n": n, "predicted_ms": steps[-1][1], "stream": {"steps": steps}}}
        # arm: 10 tokens, its first 4 in 40 ms; ref: 4 tokens in 20 ms. k is 4: 100 tok/s against 200
        tab = {("a", 0, "p"): row(10, [[1, 10, 0, 0, 5], [4, 40, 0, 0, 45], [10, 100, 0, 0, 105]]),
               ("r", 0, "p"): row(4, [[1, 5, 0, 0, 5], [4, 20, 0, 0, 25]])}
        got = PR.first_k(tab, "a", "r", 0, "p")
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got, math.log(0.5), places=9)
        self.assertIsNone(PR.first_k(tab, "a", "r", 1, "p"))

    def test_a_step_at_one_in_flight_and_none_at_two_or_four(self):
        tab = {}
        for i, (arm, n, ms, calls) in enumerate(((M1, 101, 500.0, 50), (B1, 100, 1000.0, None), (M0, 51, 200.0, 20),
                                                  (B0, 50, 400.0, None), (M2, 101, 500.0, None), (B2, 100, 900.0, None),
                                                  (M4, 101, 600.0, None), (B4, 100, 950.0, None))):
            r = {"predicted_n": n, "predicted_ms": ms}
            if calls:
                r["log_draft_calls"] = calls
            tab[(arm, 0, "p")] = {"arm": arm, "row": r}
        got = PR.step_cost(tab)
        self.assertEqual(sorted(got), sorted([M1, M0, M2, M4]))
        # (101 - 1) / 50 tokens a step; a step 500 / 50 ms against 10 ms a token without speculation
        self.assertAlmostEqual(got[M1]["tokens_a_step"], 2.0, places=9)
        self.assertAlmostEqual(got[M1]["cost"], 1.0, places=9)
        self.assertEqual(got[M1]["base"], B1)
        # thinking off against its own baseline: 200 / 20 ms against 8 ms
        self.assertAlmostEqual(got[M0]["cost"], 1.25, places=9)
        self.assertEqual(got[M0]["base"], B0)
        for arm in (M2, M4):
            self.assertNotIn("cost", got[arm])
            self.assertIn("no step count", got[arm]["why"])
        del tab[(M1, 0, "p")]["row"]["log_draft_calls"]
        self.assertEqual(PR.step_cost(tab)[M1], {"why": "1 of its 1 counted requests lack the log's step counts"})

    def test_a_sample_counts_once_in_an_arm_run_however_many_requests_decode(self):
        # two requests of one arm-run decode over 10 to 20 s and 15 to 25 s; another arm-run's over 10 to 20 s
        def a(b, t, t_end, ms):
            return {"round": "sq1", "arm": M2, "block": b, "tag": t, "instance": 1,
                    "row": {"t_start": 0.0, "t_end": t_end, "predicted_ms": ms}}
        tab = {(M2, 0, "x"): a(0, "x", 20.0, 10000.0), (M2, 0, "y"): a(0, "y", 25.0, 10000.0),
               (M2, 1, "x"): a(1, "x", 20.0, 10000.0)}
        recs = {("sq1", M2, b): {"servers": [{"instance": 1, "wall_offset": 0.0}]} for b in (0, 1)}
        samples = [{"t": float(t)} for t in range(0, 31)]
        got = PR.decode_samples(samples, tab, recs, M2)
        # block 0: 10 to 25 s, 16 samples, not 11 + 11; block 1: 11
        self.assertEqual(len(got), 16 + 11)
        self.assertEqual([s["t"] for s in got[:16]], [float(t) for t in range(10, 26)])
        self.assertEqual(PR.decode_samples(samples, tab, recs, B2), [])

    def test_a_known_row_is_tokens_per_second(self):
        # 64 tokens in 500 ms: 128 tokens per second, not 0.128 per millisecond
        self.assertAlmostEqual(PR.request_tok_s([{"predicted_n": 64, "predicted_ms": 500.0}]), 128.0, places=9)
        # the median of the log rates: two rows, 128 and 256 tok/s, give their geometric mean
        self.assertAlmostEqual(PR.request_tok_s([{"predicted_n": 64, "predicted_ms": 500.0},
                                                 {"predicted_n": 128, "predicted_ms": 500.0}]),
                               math.sqrt(128.0 * 256.0), places=9)
        self.assertIsNone(PR.request_tok_s([]))


class TheReport(unittest.TestCase):
    """The whole report on a square in the real layout."""

    @classmethod
    def setUpClass(cls):
        cls.kit = PRunKit()

    def test_the_kits_argv_is_the_registered_one_but_for_its_port(self):
        # the kit's patch replaces h_argv with its own level-one arms' argv, so the report's argv check compares the
        # kit with itself; here each arm's argv, put back to one slot, is the one analysis/d_report.py builds for
        # the registered run from the manifest, the kit's own port the one difference
        D = H.D
        man = self.kit.man
        self.assertNotEqual(man["port"], D.PORT)
        for arm in ARMS:
            with self.subTest(arm=arm):
                srv = self.kit.record(arm, 0)["servers"][0]
                one, why = PR.PC.to_level_one(arm, srv, man["server_bin"][PR.PC.BUILD])
                self.assertIsNone(why)
                want = D.argv_of(man, PR.PC.base(arm))
                got = one["argv"]
                i = want.index("--port") + 1
                self.assertEqual([j for j, (a, b) in enumerate(zip(got, want)) if a != b], [i])
                self.assertEqual((len(got), got[i]), (len(want), str(man["port"])))
                if PR.level(arm) == 1 and PR.PC.base(arm) == arm:
                    self.assertEqual(self.kit.argv[arm], srv["argv"])

    def test_it_reads_the_square_to_the_end_the_same_twice_and_gates_it(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stderr[-2000:])
        rc, out, err = self.kit.main(str(self.kit.dir))
        self.assertEqual(err, "")
        self.assertEqual(rc, 1)
        self.assertIn("\nNo verdicts: ", out)
        self.assertIn("the driver did not write RUN_COMPLETE", out)
        self.assertIn("- 2 to 7: not scored: no verdicts in this run", out)
        for a in (M1, M0, M2, M4):
            self.assertIn(f"- {a} against {PR.base_of(a)}: 0 own crashes", out)
        rc2, out2, _ = self.kit.main(str(self.kit.dir))
        self.assertEqual((rc2, out2), (rc, out))

    def test_every_arm_run_counts_on_the_kits_two_prompts(self):
        with self.kit.patched(self.kit.tags):
            data = PR.load(self.kit.dir)
        # the kit's port and its prompts are not the registered run's
        self.assertEqual([x for x in data["problems"] if not x.startswith(("sq1 manifest port ",
                                                                            "sq1 manifest only_tags "))], [])
        self.assertTrue(any(x.startswith("sq1 manifest only_tags is [") for x in data["problems"]))
        self.assertEqual(sorted(data["counted"]), sorted((a, b) for a in ARMS for b in range(PR.REPEATS)))
        self.assertEqual(len(data["tab"]), len(ARMS) * PR.REPEATS * len(self.kit.tags))
        self.assertEqual(data["not_counted"], [])

    def test_its_verdicts_are_the_rates_ones(self):
        tags = self.kit.tags
        idx = {t: i for i, t in enumerate(tags)}
        # the fake server's depth 2 takes 280.938 ms for a 64-token response, its baseline 570.937 ms: times 4
        # the MTP arms are slower
        for f, want in ((0.5, "faster"), (4.0, "slower")):
            with self.subTest(want=want):
                d = self.kit.copy()
                rewrite_rates(d, lambda a, b, t: (f if PR.is_mtp(a) else 1.0)
                              * (1 + 0.002 * (((b * 3 + idx[t] + IDX[a]) % 5) - 2)))
                rc, out, err = self.kit.main(str(d), order=tags)
                self.assertEqual(err, "")
                self.assertEqual(rc, 1)                       # no grades
                for k in ("T1", "T2"):
                    line = next(x for x in out.splitlines() if x.startswith(f"| {k}: "))
                    self.assertTrue(line.endswith(f" | {want} |"), line)
                self.assertIn("- refused: n_grade.json is missing", out)

    def test_each_requests_own_rate_at_two_and_four_is_printed_in_tokens_per_second(self):
        # fixed after p1's data were seen: the line printed tokens per millisecond as tok/s
        rc, out, err = self.kit.main(str(self.kit.dir), order=self.kit.tags)
        self.assertEqual(err, "")
        sq = self.kit.dir / "sq1"
        for arm in (B2, M2, B4, M4):
            with self.subTest(arm=arm):
                rows = [r for f in sorted(sq.glob(f"{arm}__rep*.json"))
                        for r in json.loads(f.read_text())["rows"]]
                logs = sorted(math.log(1000 * r["predicted_n"] / r["predicted_ms"]) for r in rows)
                k = len(logs) // 2
                want = math.exp(logs[k] if len(logs) % 2 else (logs[k - 1] + logs[k]) / 2)
                self.assertGreater(want, 50)                  # the fake's 64 tokens in about 0.3 to 0.6 s
                self.assertIn(f"- {arm}: median {want:.2f} tok/s over {len(rows)} requests", out)

    def test_the_queue_order_the_acceptance_by_position_and_the_first_answer_count(self):
        d = self.kit.copy()
        f = d / "sq1" / f"{M4}__rep3.json"
        r = json.loads(f.read_text())
        r["queued"] = list(reversed(r["queued"]))
        f.write_text(json.dumps(r))
        # a request with no answer chunk is counted as one with none
        f = d / "sq1" / f"{B0}__rep2.json"
        r = json.loads(f.read_text())
        r["rows"][0]["stream"]["first_answer_ms"] = None
        f.write_text(json.dumps(r))
        rc, out, err = self.kit.main(str(d), order=self.kit.tags)
        self.assertEqual(err, "")
        n = len(ARMS) * PR.REPEATS
        k = PR.REPEATS * len(self.kit.tags)
        self.assertIn(f"- in the prompt file's order: {n - 1} of {n} counted arm-runs; in another: sq1 {M4} rep3", out)
        self.assertRegex(out, rf"\n- {re.escape(B0)}: response tokens median \d+, whole ms median [0-9.]+, ms to the "
                              rf"first answer chunk median [0-9.]+ over {k - 1} requests \(1 with none\)\n")
        rc, out, err = self.kit.main(str(self.kit.dir), order=self.kit.tags)
        self.assertIn(f"- in the prompt file's order: {n} of {n} counted arm-runs\n", out)
        sq = self.kit.dir / "sq1"
        for a in (M1, M0, M2, M4):
            with self.subTest(arm=a):
                pos = [x["log_acc_per_pos"] for f in sorted(sq.glob(f"{a}__rep*.json"))
                       for x in json.loads(f.read_text())["rows"]]
                self.assertEqual(len(pos), k)
                want = ", ".join(f"{sum(x[i] for x in pos) / k:.3f}" for i in range(2))
                self.assertNotEqual(want.split(", ")[0], want.split(", ")[1])
                self.assertIn(f"\n- {a}: {want} over {k} requests, 0 not read\n", out)
        for a in (B1, B0):
            self.assertRegex(out, rf"\n- {re.escape(a)}: response tokens median \d+, whole ms median [0-9.]+, ms to the "
                                  rf"first answer chunk median [0-9.]+ over {k} requests \(0 with none\)\n")

    def test_a_crashed_arm_run_is_not_counted_and_is_retried_whole(self):
        d = self.kit.copy()
        t0 = self.kit.tags[0]
        self.kit.edit(d, M4, 3, lambda r: r["crashed"].append(crash({"in_flight": [{"n4_checkpoint": True}]},
                                                                    server_instance=1, phase="request",
                                                                    sent_unlogged=[t0, "nosuch"])))
        known = PR.H_tokens(next(x for x in self.kit.record(M4, 0)["rows"] if x["tag"] == t0))
        with self.kit.patched(self.kit.tags):
            data = PR.load(d)
            self.assertNotIn((M4, 3), data["counted"])
            self.assertEqual([(c["arm"], c["block"], c["class"]) for c in data["crashes"]], [(M4, 3, "D")])
            # a request sent and never logged adds the arm's prompt tokens for it from another arm-run
            self.assertGreater(known, 0)
            self.assertEqual((data["crashes"][0]["tokens"], data["runs"][("sq1", M4, 3)]["tokens"]),
                             (1000 + known, 1000 + known))
            self.assertIn(f"sq1 {M4} rep3: nosuch was sent and not logged, and no arm-run of an arm with its thinking "
                          f"state answered it, so its prompt tokens are not in the exposure", data["notes"])
            rc, out, err = self.kit.main("--retries", "1", str(d), order=self.kit.tags)
        self.assertEqual((rc, out), (0, f"{M4} 3\n"))

    def test_an_unlogged_request_falls_back_to_an_arm_of_the_same_thinking_state(self):
        # no arm-run of the thinking-off MTP arm answered the prompt: the thinking-off baseline's count, the same
        # prompt side; a thinking-on arm's would be another template
        t0 = self.kit.tags[0]
        d = self.kit.copy()
        for b in range(PR.REPEATS):
            self.kit.edit(d, M0, b, lambda r: r.__setitem__("rows", [x for x in r["rows"] if x["tag"] != t0]))
        self.kit.edit(d, M0, 3, lambda r: r["crashed"].append(crash({}, server_instance=1, phase="request",
                                                                    sent_unlogged=[t0])))
        want = PR.H_tokens(next(x for x in self.kit.record(B0, 0)["rows"] if x["tag"] == t0))
        with self.kit.patched(self.kit.tags):
            data = PR.load(d)
        c = next(c for c in data["crashes"] if c["arm"] == M0)
        self.assertEqual(c["tokens"], 1000 + want)
        self.assertFalse(any("was sent and not logged" in x for x in data["notes"]), data["notes"])

    def test_the_manifest_is_the_registered_square(self):
        for key, val in (("p_run", None), ("schedule", []), ("arm_think", {}), ("kernel_log_cmd", "true"),
                         ("model2_suffix", "-q36"), ("only_tags", ["x"]), ("pilot_set", "g1"),
                         ("request_limits", {"all": 900}), ("request_limits", None), ("request_timeout_s", 900)):
            with self.subTest(key=key):
                d = self.kit.copy()
                f = d / "sq1" / "manifest.json"
                m = json.loads(f.read_text())
                m[key] = val
                f.write_text(json.dumps(m))
                with self.kit.patched(self.kit.tags):
                    data = PR.load(d)
                self.assertTrue(any(x.startswith(f"sq1 manifest {key} is ") or x.endswith(f"({key})")
                                    for x in data["problems"]), (key, data["problems"]))

    def test_a_field_the_runner_writes_must_be_there(self):
        for key in ("only_tags", "pilot_set", "request_timeout_s"):
            with self.subTest(key=key):
                d = self.kit.copy()
                f = d / "sq1" / "manifest.json"
                m = json.loads(f.read_text())
                del m[key]
                f.write_text(json.dumps(m))
                with self.kit.patched(self.kit.tags):
                    data = PR.load(d)
                self.assertIn(f"sq1 manifest does not record {key}", data["problems"])

    def test_a_verdict_resting_on_unreadable_kernel_logs_is_flagged(self):
        for read in (False, True):
            with self.subTest(read=read):
                d = self.kit.copy()
                for b in range(5):
                    # each crash's exposure the arm-run's own prompt tokens, so the shares stay even
                    self.kit.edit(d, M2, b, lambda r: r["crashed"].append(
                        crash({"kernel_log_read": read}, tokens=sum(PR.H_tokens(x) for x in r["rows"]),
                              server_instance=1, phase="request")))
                with self.kit.patched(self.kit.tags):
                    rc, out, err = self.kit.main(str(d), order=self.kit.tags)
                line = next(x for x in out.splitlines() if x.startswith(f"- {M2} against "))
                self.assertIn("FAILING", line)
                self.assertEqual(line.endswith("; this verdict rests only on crashes whose kernel log could not be "
                                               "read"), not read, line)

    def test_a_degrade_line_drops_a_request_at_one_in_flight_and_an_arm_run_at_two_or_four(self):
        t = self.kit.tags[1]
        d = self.kit.copy()

        def row(r):
            next(x for x in r["rows"] if x["tag"] == t)["degrade_lines"] = 1
            r["servers"][0]["degrade_lines"] = 2
        self.kit.edit(d, M1, 2, row)
        self.kit.edit(d, M2, 5, lambda r: r["servers"][0].__setitem__("degrade_lines", 1))
        with self.kit.patched(self.kit.tags):
            data = PR.load(d)
            self.assertIn((M1, 2), data["counted"])
            self.assertEqual([(a["arm"], a["block"], a["tag"], a["why"]) for a in data["not_counted"]],
                             [(M1, 2, t, "a `Drafts may degrade` line inside it")])
            self.assertNotIn((M2, 5), data["counted"])
            self.assertEqual(PR.degrade_runs(data, M2), 1)
            rc, out, err = self.kit.main("--retries", "1", str(d), order=self.kit.tags)
            self.assertEqual((rc, out), (0, f"{M2} 5\n"))
            rc, out, err = self.kit.main(str(d), order=self.kit.tags)
        self.assertIn(f"by arm: {B2} 0, {M2} 1, {B4} 0, {M4} 0", out)

    def test_a_crash_while_printing_leaves_nothing_on_standard_output(self):
        with mock.patch.object(PR, "described", mock.Mock(side_effect=KeyError("steps"))):
            rc, out, err = self.kit.main(str(self.kit.dir), order=self.kit.tags)
        self.assertEqual((rc, out), (PR.CRASHED, ""))
        self.assertIn("p_report.py crashed: exit 3, not a report", err)


if __name__ == "__main__":
    unittest.main()
