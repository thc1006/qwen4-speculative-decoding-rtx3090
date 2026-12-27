"""analysis/r_described.py: Phase R's described quantities (PREREGISTRATION.md, Phase R).

Most data are built here in the shape analysis/p_report.py's load() returns, with the fields the runner records,
over six made-up prompts; the judgement is analysis/r_judge.py's on the same data. Every expected value is worked
out from the registered text. One class reads records the runner wrote against the fake server, so the fields read
are the ones it writes.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_p as TP
import tests.test_phase_r as TR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import h_report as H  # noqa: E402
import r_described as X  # noqa: E402
import r_judge as J  # noqa: E402
import r_predictions as R  # noqa: E402

CONDS = ("off", "c2", "c4")
KEYS = ("base", "old1", "new1", "new2")
LEVEL = {"off": 1, "c2": 2, "c4": 4}
DEPTH = {"base": 0, "old1": 1, "new1": 1, "new2": 2}
TAGS = ["m1", "m2", "c1", "c2", "o1", "o2"]
META = {t: {"kind": k} for t, k in zip(TAGS, ("math", "math", "code", "code", "qa", "qa"))}
SUBS = range(8)
# the condition of each sub-block in the order they run: super-block s is (off, c2, c4) rotated left by s mod 3
ORDER_OF_CONDS = ["off", "c2", "c4", "c2", "c4", "off", "c4", "off", "c2", "off", "c2", "c4",
                  "c2", "c4", "off", "c4", "off", "c2", "off", "c2", "c4", "c2", "c4", "off"]
EPOCH = dt.datetime(2026, 12, 27, 10, 0, 0, tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
LOOP = "ab" * 1000                      # a repeated unit of two characters, well over the threshold
P = {"off": {"m": math.log(1.5), "lo": math.log(1.4), "hi": math.log(1.6), "level": 0.98, "over": "9 prompts"},
     "c2": {"m": math.log(1.2), "lo": math.log(1.1), "hi": math.log(1.3), "level": 0.98, "over": "8 blocks"},
     "c4": {"m": math.log(1.1), "lo": math.log(1.0), "hi": math.log(1.2), "level": 0.98, "over": "8 blocks"}}


def tearDownModule():
    TP.tearDownModule()


def A(key: str, cond: str = "off") -> str:
    return R.arm(key, cond)


def request(key: str, cond: str, tag: str, i: int, n: int) -> dict:
    depth = DEPTH[key]
    drafted, accepted = (200, 150) if depth else (0, 0)
    return {"tag": tag, "predicted_n": n, "predicted_ms": 1000.0, "finish_reason": "length",
            "content": "the answer", "reasoning_content": "" if cond == "off" else "thinking",
            "t_start": 0.0, "t_end": 10.0, "slot": i % LEVEL[cond], "attempt": 1, "server_instance": 1,
            "prompt_n": 100, "draft_n": drafted, "draft_n_accepted": accepted,
            "timings": {"draft_n": drafted, "draft_n_accepted": accepted},
            "log_acc_per_pos": [0.75, 0.5][:depth] or None,
            "log_draft_calls": 500 if depth and cond == "off" else None,
            "stream": {"steps": [[1, 0.001, 0, 0, 100.0]]}}


def record(arm: str, s: int, rows: list[dict], k: int) -> dict:
    """An arm-run's record; k places it in time, 1,000 s after the one before it."""
    at = EPOCH + 1000 * k
    return {"arm": arm, "repeat": s, "block": None, "rows": rows, "crashed": [], "vram_temp_before": 60.0,
            "servers": [{"instance": 1, "t_start_unix": at - 5, "wall_offset": at}]}


def put(data: dict, arm: str, s: int, res: dict, rnd: str = "sq1") -> None:
    data["counted"][(arm, s)] = rnd
    data["records"][(rnd, arm, s)] = res
    data["runs"][(rnd, arm, s)] = {"ok": True, "why": None, "tokens": 600, "res": res}
    for t in TAGS:
        data["tab"].pop((arm, s, t), None)
    for r in res["rows"]:
        data["tab"][(arm, s, r["tag"])] = {"round": rnd, "arm": arm, "block": s, "tag": r["tag"], "attempt": 1,
                                           "instance": 1, "row": r, "ok": True, "why": ""}


def schedule_rows() -> list[list[str]]:
    return [[a for x in R.schedule() if x["super"] == s for a in x["arms"]] for s in SUBS]


def make(n: dict | None = None) -> dict:
    """Every arm and sub-block, run in the schedule's order. n: {(key, cond): tokens a request} over 1,000."""
    data = {"man": {"schedule": schedule_rows()}, "order": list(TAGS), "meta": META, "material": [], "problems": [],
            "notes": [], "records": {}, "runs": {}, "counted": {}, "tab": {}, "not_counted": [], "crashes": [],
            "build": None, "xids": []}
    k = 0
    for s, row in enumerate(data["man"]["schedule"]):
        for arm in row:
            cond, key = J.ARM_OF[arm]
            tokens = (n or {}).get((key, cond), 1000)
            put(data, arm, s, record(arm, s, [request(key, cond, t, i, tokens) for i, t in enumerate(TAGS)], k))
            k += 1
    return data


def row(data: dict, arm: str, s: int, tag: str) -> dict:
    return data["tab"][(arm, s, tag)]["row"]


def res_of(data: dict, arm: str, s: int) -> dict:
    return data["runs"][("sq1", arm, s)]["res"]


def uncounted(data: dict, arm: str, s: int) -> None:
    del data["counted"][(arm, s)]
    for t in TAGS:
        data["tab"].pop((arm, s, t), None)


def section(lines: list[str], title: str) -> list[str]:
    at = [i for i, x in enumerate(lines) if x.startswith("### " + title)]
    assert len(at) == 1, (title, len(at))
    end = next((j for j in range(at[0] + 1, len(lines)) if lines[j].startswith("### ")), len(lines))
    body = lines[at[0]:end]
    while body and not body[-1]:
        body.pop()
    return body


def tables(lines: list[str]) -> list[list[dict]]:
    """Each Markdown table of the lines, a dict a row keyed by the header."""
    out, head, last = [], None, False
    for x in lines:
        if not x.startswith("|"):
            last = False
            continue
        if x.startswith("|---"):
            continue
        cells = [c.strip() for c in x.strip("|").split(" | ")]
        if not last:
            head, last = cells, True
            out.append([])
        else:
            out[-1].append(dict(zip(head, cells)))
    return out


def by(rows: list[dict], *keys: str) -> dict:
    out = {tuple(r[k] for k in keys): r for r in rows}
    assert len(out) == len(rows), keys
    return out


class Case(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="r-described-")) / "r1_20261227_100000"
        self.dir.mkdir()
        self.addCleanup(shutil.rmtree, self.dir.parent)
        (self.dir / "env.txt").write_text("date: 2026-12-27T10:00:00+08:00\n")

    def telemetry(self, samples: list[tuple]) -> None:
        """(Unix time, MiB, SM MHz, W, power cap set) as telemetry.csv holds them, in env.txt's zone."""
        head = ("timestamp, index, memory.used [MiB], utilization.gpu [%], clocks.current.graphics [MHz], "
                "clocks.current.sm [MHz], power.draw [W], temperature.gpu, pstate, clocks_event_reasons.active")
        zone = dt.timezone(dt.timedelta(hours=8))
        rows = [f"{dt.datetime.fromtimestamp(t, zone):%Y/%m/%d %H:%M:%S.%f}, 0, {mem} MiB, 90 %, 1900 MHz, "
                f"{sm} MHz, {w} W, 60, P2, 0x000000000000000{4 if cap else 0}" for t, mem, sm, w, cap in samples]
        (self.dir / "telemetry.csv").write_text("\n".join([head, *rows]) + "\n")

    def lines(self, data: dict, p: dict | None = P) -> list[str]:
        return X.render(data, self.dir, J.judge(data), p)[0]


# tokens a request by condition, for base, old1, new1 and new2: no two conditions give the same figures, and at c4
# alone the old file is not the slower one against the new file's depth 2, so W is read there and D is not
TOKENS = {"off": (1000, 1250, 1100, 1500), "c2": (1000, 1200, 1300, 1600), "c4": (1000, 1800, 1600, 1400)}
GAINS = {(k, c): TOKENS[c][i] for c in CONDS for i, k in enumerate(KEYS)}


class TheGains(Case):
    def test_each_mtp_arms_gain_over_no_speculation(self):
        rows = by(tables(section(self.lines(make(GAINS)), "Each MTP arm's gain"))[0], "arm")
        self.assertEqual(len(rows), 9)
        for cond, gains in (("off", ("1.2500", "1.1000", "1.5000")), ("c2", ("1.2000", "1.3000", "1.6000")),
                            ("c4", ("1.8000", "1.6000", "1.4000"))):
            for key, want in zip(("old1", "new1", "new2"), gains):
                r = rows[(A(key, cond),)]
                self.assertEqual((r["condition"], r["ratio"], r["interval"]), (cond, want, f"{want} to {want}"))
                over = "6 prompts (0 left out, 0 short)" if cond == "off" else "8 sub-blocks"
                self.assertEqual(r["over"], over)
        head = section(self.lines(make(GAINS)), "Each MTP arm's gain")[0]
        self.assertIn("99.44 % interval", head)

    def test_a_removed_sub_block_is_given_with_and_without(self):
        d = make(GAINS)
        arm = A("new1", "c2")
        for t in TAGS:
            row(d, arm, 3, t)["predicted_n"] = 2600
        row(d, arm, 3, TAGS[0])["content"] = LOOP
        rows = by(tables(section(self.lines(d), "Each MTP arm's gain"))[0], "arm")
        r = rows[(arm,)]
        # without sub-block 3 the ratio is 1.3; with it, 1.3 x 2^(1/8)
        self.assertEqual((r["ratio"], r["over"]), ("1.3000", "7 sub-blocks (without 3: counted collapses)"))
        self.assertTrue(r["with the removed sub-blocks kept in"].startswith("1.4177 ("), r)
        self.assertEqual(rows[(A("old1", "c2"),)]["with the removed sub-blocks kept in"], "no sub-block removed")
        self.assertEqual(rows[(A("old1", "off"),)]["with the removed sub-blocks kept in"],
                         "nothing is removed at one in flight")

    def test_the_depth_1_pairs_and_whether_a_rule_read_them(self):
        got = tables(section(self.lines(make(GAINS)), "Old file against new file"))[0]
        rows = by(got, "arms")
        self.assertEqual(set(rows), {(f"{A('new1', c)} over {A(k, c)}",) for c in CONDS for k in ("old1", "new2")})
        # new1 over old1, then over new2. At off and c2 C shows the old file slower, so D is read and W is not; at
        # c4 it does not, W is read, and with the new file's depth 1 not within 2 % of the old's no D changes the
        # setting
        for cond, want in (("off", ("0.8800", "no", "0.7333", "yes")), ("c2", ("1.0833", "no", "0.8125", "yes")),
                           ("c4", ("0.8889", "yes", "1.1429", "no"))):
            w = rows[(f"{A('new1', cond)} over {A('old1', cond)}",)]
            d = rows[(f"{A('new1', cond)} over {A('new2', cond)}",)]
            self.assertEqual((w["ratio"], w["read by the decision"], d["ratio"], d["read by the decision"]), want, cond)
        self.assertIn("96.67 % interval", section(self.lines(make(GAINS)), "Old file against new file")[0])

    def test_where_c_does_not_move_w_is_read(self):
        d = make({("old1", c): 1500 for c in CONDS} | {("new1", c): 1500 for c in CONDS}
                 | {("new2", c): 1500 for c in CONDS})
        rows = by(tables(section(self.lines(d), "Old file against new file"))[0], "arms")
        self.assertEqual(rows[(f"{A('new1', 'c2')} over {A('old1', 'c2')}",)]["read by the decision"], "yes")

    def reads(self, d: dict) -> dict:
        rows = by(tables(section(self.lines(d), "Old file against new file"))[0], "arms")
        return {c: tuple(rows[(f"{A('new1', c)} over {A(k, c)}",)]["read by the decision"] for k in ("old1", "new2"))
                for c in CONDS}

    def test_at_a_condition_with_no_decision_no_rule_reads_anything(self):
        d = make(GAINS)
        for s in range(3, 8):
            uncounted(d, A("old1", "c2"), s)
        self.assertFalse(J.judge(d)["conditions"]["c2"]["decided"])
        self.assertEqual(self.reads(d), {"off": ("no", "yes"), "c2": ("no decision at c2",) * 2, "c4": ("yes", "no")})
        # no decision though C shows the old file slower: no arm beats no speculation, and new1 lacks sub-blocks
        d = make(GAINS | {("old1", "c2"): 500, ("new2", "c2"): 900})
        for s in range(3, 8):
            uncounted(d, A("new1", "c2"), s)
        got = J.judge(d)["conditions"]["c2"]
        self.assertEqual((got["decided"], got["c"], got["d_read"]), (False, True, True))
        self.assertEqual(self.reads(d)["c2"], ("no decision at c2",) * 2)

    def test_one_not_judged_is_read_as_the_registration_reads_it(self):
        d = make(GAINS)
        judgement = J.judge(d)
        for c in judgement["comparisons"]:
            if c["family"] in ("W", "D"):
                c["shown"] = None
        got = by(tables(X.pairs(judgement))[0], "arms")
        said = {c: tuple(got[(f"{A('new1', c)} over {A(k, c)}",)]["read by the decision"] for k in ("old1", "new2"))
                for c in CONDS}
        yes_w, yes_d = "yes, as not shown", "yes, as not judged"
        self.assertEqual(said, {"off": ("no", yes_d), "c2": ("no", yes_d), "c4": (yes_w, "no")})

    def test_without_verdicts_no_rule_reads_anything(self):
        d = make(GAINS)
        d["material"] = ["a setting is not the registered one"]
        rows = tables(section(self.lines(d), "Old file against new file"))[0]
        self.assertEqual({r["read by the decision"] for r in rows}, {"no verdicts computed"})

    def test_an_estimate_that_cannot_be_made_is_unavailable(self):
        d = make(GAINS)
        for s in range(1, 8):
            uncounted(d, A("new1", "c4"), s)
        rows = by(tables(section(self.lines(d), "Each MTP arm's gain"))[0], "arm")
        r = rows[(A("new1", "c4"),)]
        self.assertEqual((r["ratio"], r["interval"], r["over"]), ("unavailable", "unavailable", "1 sub-blocks"))


class BesidePhaseP(Case):
    def test_phase_ps_figures_are_its_reports_from_its_records(self):
        got = X.p_gains()
        self.assertNotIn("why", got)
        # analysis/p_report_p1_20261218_092059.md's rows T1, F1 and F2
        want = {"off": ("1.5037", "1.4594 to 1.5495", "92 prompts, 8 blocks"),
                "c2": ("1.2252", "1.2200 to 1.2303", "8 blocks"), "c4": ("1.1873", "1.1797 to 1.1949", "8 blocks")}
        for c, (m, ci, over) in want.items():
            self.assertEqual((X.ratio(got[c]["m"]), X.interval(got[c]), got[c]["over"]), (m, ci, over), c)

    def test_the_depth_2_gain_stands_beside_phase_ps(self):
        d = make(GAINS)
        arm = A("new2", "c4")
        for t in TAGS:
            row(d, arm, 5, t)["predicted_n"] = 2800
        row(d, arm, 5, TAGS[0])["content"] = LOOP
        rows = by(tables(section(self.lines(d), "The new file's depth-2 gain"))[0], "condition")
        kept = "this run with the removed sub-blocks kept in"
        for cond, ours, over, name, theirs in (
                ("off", "1.5000", "6 prompts (0 left out, 0 short)", "T1", "1.5000"),
                ("c2", "1.6000", "8 sub-blocks", "F1", "1.2000"),
                ("c4", "1.4000", "7 sub-blocks (without 5: counted collapses)", "F2", "1.1000")):
            r = rows[(cond,)]
            self.assertEqual((r["this run"], r["this run over"], r["Phase P's comparison"], r["Phase P"]),
                             (ours, over, name, theirs))
        self.assertEqual([rows[(c,)][kept] for c in ("off", "c2")],
                         ["nothing is removed at one in flight", "no sub-block removed"])
        self.assertTrue(rows[("c4",)][kept].startswith("1.5267 ("), rows[("c4",)])      # 1.4 x 2^(1/8)
        r = rows[("off",)]
        self.assertEqual((r["this run's interval"], r["Phase P's interval"], r["Phase P over"]),
                         ("1.5000 to 1.5000 (99.44 %)", "1.4000 to 1.6000 (98.00 %)", "9 prompts"))

    def test_phase_ps_figures_are_read_when_none_are_handed_in(self):
        d = make(GAINS)
        rows = by(tables(section(self.lines(d, None), "The new file's depth-2 gain"))[0], "condition")
        self.assertEqual([rows[(c,)]["Phase P"] for c in CONDS], ["1.5037", "1.2252", "1.1873"])

    def test_records_that_cannot_be_read_print_as_unavailable(self):
        with mock.patch.object(R, "load", side_effect=R.Refused("no records")):
            try:
                p = X.p_gains()
            except R.Refused:
                self.fail("the refusal reached the report")
        body = section(self.lines(make(), p), "The new file's depth-2 gain")
        self.assertIn("- Phase P's figures are unavailable: Refused: no records", body)
        self.assertEqual({r["Phase P"] for r in tables(body)[0]}, {"unavailable"})


class TheDrafting(Case):
    def test_acceptance_by_draft_position(self):
        d = make()
        arm = A("new2")
        for s in SUBS:
            for i, t in enumerate(TAGS):
                row(d, arm, s, t)["log_acc_per_pos"] = [0.8, 0.4] if i % 2 == 0 else [0.6, 0.2]
        row(d, arm, 0, TAGS[0])["log_acc_per_pos"] = None
        row(d, arm, 0, TAGS[1])["log_acc_per_pos"] = [0.9]
        row(d, arm, 1, TAGS[0])["draft_n"] = None
        row(d, arm, 1, TAGS[1]).update(draft_n=10000, draft_n_accepted=2500)
        rows = by(tables(section(self.lines(d), "Acceptance by draft position"))[0], "arm")
        self.assertEqual(len(rows), 9)
        r = rows[(arm,)]
        self.assertEqual((r["position 1"], r["position 2"], r["requests read"], r["requests not read"]),
                         ("0.7000", "0.3000", "46", "2"))
        # 46 requests of 150 accepted in 200 and one of 2,500 in 10,000: 9,400 of 19,200
        self.assertEqual((r["share of drafted accepted"], r["accepted of drafted"], r["without counts"]),
                         ("0.4896", "9400 of 19200", "1"))
        one = rows[(A("old1", "c4"),)]
        self.assertEqual((one["position 1"], one["position 2"], one["requests read"]),
                         ("0.7500", "no second position", "48"))

    def test_nothing_drafted_and_nothing_read_are_unavailable(self):
        d = make()
        for s in SUBS:
            for t in TAGS:
                row(d, A("new1"), s, t).update(log_acc_per_pos=None, draft_n=0, draft_n_accepted=0)
        r = by(tables(section(self.lines(d), "Acceptance by draft position"))[0], "arm")[(A("new1"),)]
        self.assertEqual((r["position 1"], r["share of drafted accepted"]), ("unavailable", "unavailable"))

    def test_tokens_a_step_and_its_cost_at_one_in_flight(self):
        d = make()
        for s in SUBS:
            for t in TAGS:
                row(d, A("new1"), s, t).update(predicted_n=1001, predicted_ms=2000.0)
                row(d, A("base", "c2"), s, t)["predicted_ms"] = 4000.0
        row(d, A("old1"), 2, TAGS[3])["log_draft_calls"] = None
        rows = by(tables(section(self.lines(d), "Tokens a step"))[0], "arm")
        self.assertEqual(set(rows), {(A(k),) for k in ("old1", "new1", "new2")})
        # 1,000 tokens after the first over 500 steps; 4 ms a step over no speculation's 1 ms a token
        r = rows[(A("new1"),)]
        self.assertEqual((r["tokens a step"], r["step's cost"], r["over"]),
                         ("2.0000", "4.0000", "48 requests, 24000 draft calls"))
        r = rows[(A("old1"),)]
        self.assertEqual((r["tokens a step"], r["step's cost"], r["over"]),
                         ("unavailable", "unavailable", "1 of its 48 counted requests lack the log's step count"))

    def test_without_draft_calls_the_step_is_unavailable(self):
        d = make()
        for s in SUBS:
            for t in TAGS:
                row(d, A("new2"), s, t)["log_draft_calls"] = 0
        r = by(tables(section(self.lines(d), "Tokens a step"))[0], "arm")[(A("new2"),)]
        self.assertEqual(r["tokens a step"], "unavailable")

    def test_a_request_without_a_count_or_a_time_leaves_the_step_unavailable(self):
        d = make()
        del row(d, A("new2"), 0, TAGS[0])["predicted_n"]

        def got():
            try:
                return by(tables(section(X.steps(d), "Tokens a step"))[0], "arm")
            except (KeyError, TypeError):
                self.fail("a missing field reached the sums")

        said = "{} counted requests, its own or no speculation's, lack a token count or a decode time"
        self.assertEqual((got()[(A("new2"),)]["step's cost"], got()[(A("new2"),)]["over"]),
                         ("unavailable", said.format(1)))
        self.assertNotEqual(got()[(A("new1"),)]["step's cost"], "unavailable")
        row(d, A("base"), 3, TAGS[1])["predicted_ms"] = None
        self.assertEqual([got()[(A(k),)]["over"] for k in ("old1", "new1", "new2")],
                         [said.format(1), said.format(1), said.format(2)])


class TheRates(Case):
    def test_each_requests_own_decode_rate_in_flight(self):
        d = make()
        arm = A("new2", "c4")
        for s in SUBS:
            for i, t in enumerate(TAGS):
                row(d, arm, s, t)["predicted_ms"] = 1000.0 if i < 4 else 250.0
        del row(d, A("base", "c2"), 0, TAGS[0])["predicted_ms"]
        rows = by(tables(section(self.lines(d), "Each request's own decode rate"))[0], "arm")
        self.assertEqual(set(rows), {(A(k, c),) for k in KEYS for c in ("c2", "c4")})
        # 1,000 tok/s for four prompts of six and 4,000 for two: the median 1,000, the geometric mean 1,000 x
        # 4^(1/3), and 6,000 tokens in 4.5 s
        r = rows[(arm,)]
        self.assertEqual((r["median"], r["per prompt"], r["pooled"], r["requests"], r["without a count or a time"]),
                         ("1000.00", "1587.40", "1333.33", "48", "0"))
        r = rows[(A("base", "c2"),)]
        self.assertEqual((r["requests"], r["without a count or a time"]), ("47", "1"))

    def test_an_arm_run_counted_in_a_retry_round_is_read_from_that_record(self):
        d = make()
        arm = A("new1", "c2")
        first = res_of(d, arm, 0)["servers"][0]["wall_offset"]
        rows = [request("new1", "c2", t, i, 1000) for i, t in enumerate(TAGS)]
        for r, slot in zip(rows, (0, 0, 0, 0, 1, 1)):
            r["slot"] = slot
        res = record(arm, 0, rows, 300)
        put(d, arm, 0, res, rnd="retry2")
        again = res["servers"][0]["wall_offset"]
        self.telemetry([(first + 5, 5000, 1800, 300, False), (again + 5, 3000, 1800, 300, False)])
        lines = self.lines(d)
        got = by(tables(section(lines, "Each counted arm-run"))[0], "arm", "sub-block")
        self.assertEqual((got[(arm, "0")]["round"], got[(arm, "0")]["requests per slot"]),
                         ("retry2", "slot 0: 4, slot 1: 2"))
        self.assertEqual((got[(arm, "1")]["round"], got[(arm, "1")]["requests per slot"]),
                         ("sq1", "slot 0: 3, slot 1: 3"))
        r = by(tables(section(lines, "Peak memory"))[0], "arm")[(arm,)]
        self.assertEqual((r["peak MiB"], r["arm-runs read"]), ("3000", "1"))

    def test_the_window_its_share_and_the_slots(self):
        d = make()
        arm = A("new1", "c2")
        rows = [request("new1", "c2", t, 0, 100) for t in TAGS[:3]]
        rows[0].update(slot=0, t_start=0.0, t_end=10.0, predicted_n=100, predicted_ms=10000.0)
        rows[1].update(slot=1, t_start=0.0, t_end=4.0, predicted_n=40, predicted_ms=4000.0)
        rows[2].update(slot=1, t_start=4.0, t_end=14.0, predicted_n=100, predicted_ms=10000.0)
        put(d, arm, 0, record(arm, 0, rows, 0))
        uncounted(d, arm, 1)
        got = by(tables(section(self.lines(d), "Each counted arm-run"))[0], "arm", "sub-block")
        self.assertEqual(len(got), 96)
        r = got[(arm, "0")]
        # the window ends at 10 s, the last request 60 % through its 100 tokens: 200 tokens in 10 s of 14
        self.assertEqual((r["round"], r["window's share"], r["tokens interpolated"], r["tokens in the window"],
                          r["requests per slot"]), ("sq1", "0.7143", "60.0", "200.0", "slot 0: 1, slot 1: 2"))
        r = got[(arm, "1")]
        self.assertEqual((r["round"], r["window's share"], r["requests per slot"]),
                         ("none counted", "unavailable", "unavailable"))

    def test_a_request_without_a_time_leaves_the_window_unavailable(self):
        d = make()
        del row(d, A("new2", "c4"), 0, TAGS[2])["t_end"]
        del row(d, A("new2", "c4"), 0, TAGS[3])["slot"]
        del row(d, A("new1", "c4"), 0, TAGS[2])["predicted_ms"]
        got = by(tables(section(self.lines(d), "Each counted arm-run"))[0], "arm", "sub-block")
        self.assertEqual(got[(A("new1", "c4"), "0")]["window's share"],
                         "unavailable: 1 of its 6 requests lack a time or a token count")
        r = got[(A("new2", "c4"), "0")]
        self.assertEqual(r["window's share"], "unavailable: 1 of its 6 requests lack a time or a token count")
        self.assertEqual(r["tokens interpolated"], "unavailable")
        self.assertEqual(r["requests per slot"], "slot 0: 2, slot 1: 2, slot 2: 1, no slot recorded: 1")


class TheTelemetry(Case):
    def test_peak_memory_is_from_the_servers_start_to_the_last_answer(self):
        d = make()
        arm = A("new2", "c4")
        res = res_of(d, arm, 0)
        at = res["servers"][0]["wall_offset"]
        later = res_of(d, arm, 1)["servers"][0]["wall_offset"]
        self.assertGreater(later, at + 11)
        self.telemetry([(at - 6, 9000, 1800, 300, False), (at - 4, 2000, 1800, 300, False),
                        (at + 5, 3000, 1800, 300, False), (at + 10, 2500, 1800, 300, False),
                        (at + 11, 9999, 1800, 300, False), (later + 1, 3500, 1800, 300, False)])
        rows = by(tables(section(self.lines(d), "Peak memory"))[0], "arm")
        self.assertEqual(len(rows), 12)
        r = rows[(arm,)]
        self.assertEqual((r["peak MiB"], r["arm-runs read"], r["arm-runs not read"]), ("3500", "2", "6"))
        r = rows[(A("base"),)]
        self.assertEqual((r["peak MiB"], r["arm-runs read"], r["arm-runs not read"]), ("unavailable", "0", "8"))

    def test_an_arm_run_without_a_server_start_is_not_read(self):
        d = make()
        res = res_of(d, A("new2", "c4"), 0)
        at = res["servers"][0]["wall_offset"]
        self.telemetry([(at + 5, 3000, 1800, 300, False)])
        del res["servers"][0]["t_start_unix"]
        uncounted(d, A("new2", "c4"), 1)
        r = by(tables(section(self.lines(d), "Peak memory"))[0], "arm")[(A("new2", "c4"),)]
        self.assertEqual((r["peak MiB"], r["arm-runs not read"], r["sub-blocks with none counted"]),
                         ("unavailable", "7", "1"))

    def test_each_sample_counts_once_an_arm_run(self):
        d = make()
        arm = A("base", "c2")
        at = res_of(d, arm, 0)["servers"][0]["wall_offset"]
        for t in TAGS:
            row(d, arm, 0, t)["predicted_ms"] = 10000.0
        self.telemetry([(at + 2, 1000, 1800, 300, True), (at + 8, 1000, 1900, 400, False),
                        (at + 12, 1000, 100, 30, False)])
        rows = by(tables(section(self.lines(d), "Clocks and power"))[0], "arm")
        r = rows[(arm,)]
        # six requests decoding over both samples: two samples, not twelve
        self.assertEqual((r["SM MHz"], r["board power W"], r["power cap set"], r["samples"], r["requests"],
                          r["requests not placed"]), ("1850", "350.0", "1 of 2", "2", "48", "0"))
        r = rows[(A("base"),)]
        self.assertEqual((r["SM MHz"], r["board power W"], r["power cap set"]), ("unavailable",) * 3)

    def test_a_request_whose_window_cannot_be_placed_is_counted(self):
        d = make()
        arm = A("base", "c2")
        self.telemetry([(EPOCH, 1000, 1800, 300, False)])
        del res_of(d, arm, 0)["servers"][0]["wall_offset"]
        del row(d, arm, 1, TAGS[0])["t_start"]
        r = by(tables(section(self.lines(d), "Clocks and power"))[0], "arm")[(arm,)]
        self.assertEqual(r["requests not placed"], "7")

    def test_no_telemetry_is_said(self):
        lines = self.lines(make())
        for title in ("Peak memory", "Clocks and power"):
            self.assertIn(X.NO_TELEMETRY[0], section(lines, title))
        self.telemetry([(EPOCH, 1000, 1800, 300, False)])
        self.assertNotIn(X.NO_TELEMETRY[0], section(self.lines(make()), "Peak memory"))


class TheOrderAndVram(Case):
    def readings(self) -> dict:
        """Data whose every VRAM reading is 30 in the first sub-block and else 40, 50 or 60 as the sub-block
        before it was off, c2 or c4."""
        d = make()
        for i, x in enumerate(R.schedule()):
            self.assertEqual(x["cond"], ORDER_OF_CONDS[i])
            v = 30.0 if i == 0 else {"off": 40.0, "c2": 50.0, "c4": 60.0}[ORDER_OF_CONDS[i - 1]]
            for arm in x["arms"]:
                res_of(d, arm, x["sub"])["vram_temp_before"] = v
        return d

    def test_by_the_preceding_sub_block(self):
        got = tables(section(self.lines(self.readings()), "VRAM temperature"))
        rows = by(got[1], "preceding")
        # of the 23 sub-blocks after the first, 7 follow off, 8 c2 and 8 c4, four arm-runs each
        for g, n, mean in (("off", "28", "40.0"), ("c2", "32", "50.0"), ("c4", "32", "60.0"),
                           ("none: the run's first", "4", "30.0")):
            r = rows[(g,)]
            self.assertEqual((r["read"], r["mean"], r["lowest"], r["highest"], r["not read"]), (n, mean, mean, mean, "0"))
        self.assertEqual(rows[("a retry round",)]["mean"], "unavailable")

    def test_by_arm_and_a_reading_that_is_not_there(self):
        d = make()
        arm = A("new1")
        for s in SUBS:
            res_of(d, arm, s)["vram_temp_before"] = 50.0 + s
        why = "unavailable: exit 1: cannot map /home/someone/vram_temp.py"
        res_of(d, A("old1"), 0)["vram_temp_before"] = why
        res_of(d, A("old1"), 1)["vram_temp_before"] = why
        del res_of(d, A("old1"), 2)["vram_temp_before"]
        body = section(self.lines(d), "VRAM temperature")
        rows = by(tables(body)[0], "arm")
        r = rows[(arm,)]
        self.assertEqual((r["read"], r["mean"], r["lowest"], r["highest"], r["not read"]),
                         ("8", "53.5", "50.0", "57.0", "0"))
        r = rows[(A("old1"),)]
        self.assertEqual((r["read"], r["mean"], r["not read"]), ("5", "60.0", "3"))
        each = tables(body)[2]
        self.assertEqual(len(each), 96)
        mine = by([x for x in each if x["arm"] == A("old1")], "sub-block")
        reasons = dict(re.findall(r"^- \[(\d+)\] (.*)$", "\n".join(body), re.M))
        for s, want in (("0", "unavailable: exit 1: cannot map /home/<user>/vram_temp.py"),
                        ("2", "not recorded")):
            self.assertEqual(reasons[re.fullmatch(r"unavailable \[(\d+)\]", mine[(s,)]["VRAM"]).group(1)], want)
        self.assertEqual(mine[("0",)]["VRAM"], mine[("1",)]["VRAM"])
        self.assertNotIn("someone", "\n".join(body))

    def test_each_arm_run_and_the_one_before_it_retries_included(self):
        d = make()
        arm, order = A("new2", "c4"), [a for r in schedule_rows() for a in r]
        d["runs"][("sq1", arm, 7)].update(ok=False, why="crashed")
        res = record(arm, 7, [request("new2", "c4", t, i, 1000) for i, t in enumerate(TAGS)], 200)
        res["vram_temp_before"] = 71.0
        put(d, arm, 7, res, rnd="retry")
        # and a baseline's second retry, after it
        base = A("base", "c4")
        for rnd, k in (("retry", 201), ("retry2", 202)):
            again = record(base, 6, [request("base", "c4", t, i, 1000) for i, t in enumerate(TAGS)], k)
            d["runs"][(rnd, base, 6)] = {"ok": rnd == "retry2", "why": None, "tokens": 0, "res": again}
        d["counted"][(base, 6)] = "retry2"
        for name, hour in ((f"retry_{arm}_rep7", 1), (f"retry_{base}_rep6", 2), (f"retry2_{base}_rep6", 3)):
            (self.dir / name).mkdir()
            (self.dir / name / "manifest.json").write_text(json.dumps({"created": f"2026-12-28T0{hour}:00:00+0800"}))
        lines = self.lines(d)
        body = section(lines, "VRAM temperature")
        each = tables(body)[2]
        self.assertEqual(len(each), 99)
        self.assertEqual([x["arm"] for x in each[:96]], order)
        r = by(tables(body)[0], "arm")[(arm,)]
        self.assertEqual((r["read"], r["highest"]), ("9", "71.0"))
        self.assertEqual([x["ran after"] for x in each[-2:]], [f"{arm} (retry)", f"{base} (retry)"])
        subs = by(tables(section(lines, "Each sub-block of the square"))[0], "condition", "sub-block")
        self.assertEqual((subs[("c4", "7")]["mean VRAM"], subs[("c4", "7")]["readings"]), ("60.0", "4 read, 0 not"))
        last = each[-3]
        self.assertEqual((last["round"], last["arm"], last["sub-block"], last["counted"], last["VRAM"]),
                         ("retry", arm, "7", "yes", "71.0"))
        self.assertEqual((last["ran after"], last["preceding sub-block"]), (order[-1], "a retry round"))
        square = [x for x in each[:96] if x["arm"] == arm and x["sub-block"] == "7"]
        self.assertEqual([x["counted"] for x in square], ["no"])
        self.assertEqual(each[0]["ran after"], "none: the run's first")
        self.assertEqual(each[5]["ran after"], order[4])

    def test_each_sub_block_and_what_ran_before_its_first(self):
        d = self.readings()
        rows = by(tables(section(self.lines(d), "Each sub-block of the square"))[0], "condition", "sub-block")
        self.assertEqual(len(rows), 24)
        for i, x in enumerate(R.schedule()):
            r = rows[(x["cond"], str(x["sub"]))]
            before = R.schedule()[i - 1] if i else None
            self.assertEqual(r["ran before its first"], x["after"] if i else "none: the run's first")
            self.assertEqual(r["preceding sub-block"],
                             f"{before['cond']} sub-block {before['sub']}" if i else "none: the run's first")
            self.assertEqual(r["readings"], "4 read, 0 not")
        self.assertEqual(rows[("off", "0")]["mean VRAM"], "30.0")
        self.assertEqual(rows[("c2", "0")]["mean VRAM"], "40.0")

    def test_a_sub_block_that_did_not_run_and_a_record_that_is_not_there(self):
        d = make()
        first = R.schedule()[0]
        uncounted(d, first["arms"][-1], 0)
        d["runs"][("sq1", first["arms"][-1], 0)]["res"] = None
        d["man"]["schedule"] = d["man"]["schedule"][:1]
        rows = by(tables(section(self.lines(d), "Each sub-block of the square"))[0], "condition", "sub-block")
        self.assertEqual(len(rows), 24)
        self.assertEqual(rows[("c2", "0")]["ran before its first"], f"{first['arms'][-1]} (no record)")
        self.assertEqual(rows[("off", "7")]["mean VRAM"], "unavailable")

    def test_no_schedule_no_order(self):
        d = make()
        del d["man"]["schedule"]
        lines = self.lines(d)
        for title in ("VRAM temperature", "Each sub-block of the square"):
            self.assertIn(X.NO_SCHEDULE[0], section(lines, title))


class TheKernels(Case):
    def test_the_tables_are_the_registrations(self):
        text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        sec = text.split(R.HEADING + "\n", 1)[1]
        body = X.kernels()
        rows = [x for x in body if x.startswith("| ") and x[2] in "124"]
        self.assertEqual(len(rows), 12)
        for x in rows:
            self.assertIn("\n" + x + "\n", sec)
        self.assertIn("| 1 | depth 2 | width 3: 30 Q5_K | 9 Q5_K | width 1: nothing |", body)
        self.assertEqual(sum(x.startswith("The attention kernels differ too") for x in body), 1)

    def test_tables_that_cannot_be_made_are_said_unavailable(self):
        with mock.patch.object(R, "kernels", side_effect=R.Refused("p_rows.json: missing")):
            try:
                body = X.kernels()
            except R.Refused:
                self.fail("the refusal reached the report")
        self.assertIn("- the tables are unavailable: p_rows.json: missing", body)
        self.assertEqual(sum(x.startswith("The attention kernels differ too") for x in body), 1)


def crashed(arm: str, s: int, cls: str, **crash) -> dict:
    base = {"server_instance": 1, "phase": "request", "in_flight": [{}, {}], "xid_codes": [31],
            "kernel_log_read": True, "cuda_error_lines": []}
    return {"round": "sq1", "arm": arm, "block": s, "class": cls, "crash": base | crash, "tokens": 0}


class TheCrashes(Case):
    def test_crashes_by_arm_class_and_instance(self):
        d = make()
        d["crashes"] = [crashed(A("new1", "c4"), 2, "D", cuda_error_lines=["CUDA error: an illegal memory access"]),
                        crashed(A("base", "c2"), 0, "O", kernel_log_read=False, xid_codes=None),
                        crashed(A("new1", "c4"), 1, "P")]
        d["runs"][("sq1", A("old1"), 1)]["res"] = None
        uncounted(d, A("old1"), 1)
        body = section(self.lines(d), "Crashes by arm")
        rows = by(tables(body)[0], "arm")
        self.assertEqual(len(rows), 12)
        want = {A("new1", "c4"): ("1", "1", "0", "0"), A("base", "c2"): ("0", "0", "1", "0"),
                A("old1"): ("0", "0", "0", "1")}
        for arm, x in want.items():
            r = rows[(arm,)]
            self.assertEqual((r["P"], r["D"], r["O"], r["arm-runs without a record (crashes unknown)"]), x, arm)
        listed = [x for x in body if x.startswith("- sq1")]
        self.assertEqual(listed, [
            f"- sq1 {A('base', 'c2')} sub-block 0, server instance 1: class O, at request, 2 in flight, Xid codes "
            "unavailable, the kernel log unreadable",
            f"- sq1 {A('new1', 'c4')} sub-block 1, server instance 1: class P, at request, 2 in flight, Xid codes [31]",
            f"- sq1 {A('new1', 'c4')} sub-block 2, server instance 1: class D, at request, 2 in flight, Xid codes [31] "
            "[#33673's signature: an illegal memory access]"])

    def test_no_crash_is_said(self):
        self.assertIn("- no crash recorded", section(self.lines(make()), "Crashes by arm"))

    def test_every_xid_line_without_the_hosts_name(self):
        d = make()
        line = "2026-12-27T10:00:00+08:00 somehost kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=5, name=x"
        d["xids"] = [(EPOCH, 5, 31, line), (EPOCH, 6, 109, line.replace("31,", "109,"))]
        body = section(self.lines(d), "Every Xid line")
        self.assertIn("- 2 lines", body)
        self.assertIn("    2026-12-27T10:00:00+08:00 <host> kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=5, name=x", body)
        self.assertEqual(sum("NVRM: Xid" in x for x in body), 2)
        self.assertNotIn("somehost", "\n".join(body))
        d["xids"] = None
        self.assertIn("- unavailable: kernel.log was not read", section(self.lines(d), "Every Xid line"))


class TheTexts(Case):
    def test_identical_texts_in_ws_pairs(self):
        d = make()
        for t in TAGS[:3]:
            row(d, A("new1", "c2"), 0, t)["content"] = "another answer"
        row(d, A("new1", "c2"), 1, TAGS[0])["reasoning_content"] = "other thinking"
        row(d, A("new2", "c2"), 2, TAGS[0])["content"] = "another answer"
        d["tab"].pop((A("old1", "c4"), 0, TAGS[0]))
        rows = by(tables(section(self.lines(d), "The share of identical texts in W's pairs"))[0], "condition")
        self.assertEqual(tuple(rows[("c2",)][k] for k in ("pairs", "identical", "share")), ("48", "44", "0.9167"))
        self.assertEqual(tuple(rows[("c4",)][k] for k in ("pairs", "identical", "share")), ("47", "47", "1.0000"))
        for s in SUBS:
            uncounted(d, A("old1"), s)
        rows = by(tables(section(self.lines(d), "The share of identical texts in W's pairs"))[0], "condition")
        self.assertEqual(tuple(rows[("off",)][k] for k in ("pairs", "identical", "share")),
                         ("0", "unavailable", "unavailable"))

    def test_the_same_text_in_every_sub_block_in_flight(self):
        d = make()
        arm = A("base", "c2")
        row(d, arm, 5, TAGS[0])["content"] = "another answer"
        for s in range(1, 8):
            d["tab"].pop((arm, s, TAGS[1]))
        for s in range(2, 8):
            d["tab"].pop((arm, s, TAGS[2]))
        rows = by(tables(section(self.lines(d), "At two and four in flight"))[0], "arm")
        self.assertEqual(len(rows), 8)
        r = rows[(arm,)]
        # six prompts: one counted once, one differing, the one counted twice the same
        self.assertEqual((r["prompts compared"], r["same text"], r["share"], r["prompts counted fewer than twice"]),
                         ("5", "4", "0.8000", "1"))
        for s in SUBS:
            uncounted(d, arm, s)
        r = by(tables(section(self.lines(d), "At two and four in flight"))[0], "arm")[(arm,)]
        self.assertEqual((r["prompts compared"], r["same text"], r["share"]), ("0", "unavailable", "unavailable"))

    def test_every_collapse_counted_or_listed(self):
        d = make()
        self.assertIn("- no collapse in a counted arm-run", section(self.lines(d), "Every collapse"))
        for arm in (A("new1", "c2"), A("base", "c2"), A("new1")):
            row(d, arm, 4, TAGS[2])["content"] = LOOP
        got = by(tables(section(self.lines(d), "Every collapse"))[0], "arm")
        self.assertEqual(len(got), 3)
        for arm, cond, want in ((A("new1", "c2"), "c2", "counted"), (A("base", "c2"), "c2", "listed"),
                                (A("new1"), "off", "listed")):
            r = got[(arm,)]
            self.assertEqual((r["condition"], r["sub-block"], r["prompt"], r["rule"], r["unit (characters)"],
                              r["counted or listed"]), (cond, "4", TAGS[2], "repeat", "2", want))

    def test_a_first_token_later_than_three_times_the_conditions_median(self):
        d = make()
        for s in SUBS:
            for k in KEYS:
                for t in TAGS:
                    row(d, A(k, "c2"), s, t)["stream"] = {"steps": [[1, 0.001, 0, 0, 1000.0]]}
                    row(d, A(k, "c4"), s, t)["stream"] = {"steps": [[1, 0.001, 0, 0, 10.0]]}
        row(d, A("old1"), 1, TAGS[0])["stream"]["steps"][0][4] = 301.0
        row(d, A("base"), 1, TAGS[1])["stream"]["steps"][0][4] = 300.0
        row(d, A("new2"), 1, TAGS[1])["stream"] = {"steps": []}
        row(d, A("new2", "c4"), 2, TAGS[1])["stream"]["steps"][0][4] = 31.0
        body = section(self.lines(d), "Requests whose first streamed token")
        said = "- at {}: median {} ms over {} requests; the first step is unavailable for {}; {} later than 3 times " \
               "the median"
        self.assertEqual(body[2:], [
            said.format("off", "100.0", 191, 1, 1), f"  - {A('old1')} sub-block 1 {TAGS[0]}: 301.0 ms",
            said.format("c2", "1000.0", 192, 0, 0),
            said.format("c4", "10.0", 192, 0, 1), f"  - {A('new2', 'c4')} sub-block 2 {TAGS[1]}: 31.0 ms"])

    def test_thinking_on_requests_without_reasoning_text(self):
        d = make()
        row(d, A("base", "c4"), 3, TAGS[5])["reasoning_content"] = ""
        for s in SUBS:
            uncounted(d, A("old1", "c4"), s)
        body = section(self.lines(d), "Thinking-on requests")
        self.assertIn(f"- {A('base', 'c4')}: 1 of 48 counted requests", body)
        self.assertIn(f"  - sub-block 3 {TAGS[5]}", body)
        self.assertIn(f"- {A('base', 'c2')}: 0 of 48 counted requests", body)
        self.assertIn(f"- {A('old1', 'c4')}: unavailable of 0 counted requests", body)
        self.assertNotIn("-think0", "\n".join(body))


class TheGrades(Case):
    def graded(self, d: dict) -> None:
        """RUN_DIR/n_grade.json: m1 passes strictly, both GSM8K prompts leniently, c1 alone of HumanEval."""
        out = []
        for (arm, s, t), a in d["tab"].items():
            kind = {"math": "gsm8k", "code": "humaneval"}.get(META[t]["kind"])
            if kind is None:
                continue
            g = {"dir": "sq1", "arm": arm, "block": s, "tag": t, "attempt": 1, "kind": kind,
                 "content_sha256": hashlib.sha256(a["row"]["content"].encode()).hexdigest()}
            g.update({"strict": t == "m1", "lenient": True} if kind == "gsm8k" else {"passed": t == "c1"})
            out.append(g)
        (self.dir / "n_grade.json").write_text(json.dumps({"run": self.dir.name, "graded": out}))

    def test_the_passes_of_all_twelve_arms(self):
        d = make()
        for s in SUBS:
            uncounted(d, A("new1", "c2"), s)
        self.graded(d)
        lines, why = X.render(d, self.dir, J.judge(d), P)
        self.assertIsNone(why)
        rows = by(tables(section(lines, "Phase N's grading"))[0], "arm")
        self.assertEqual(set(rows), {(A(k, c),) for k in KEYS for c in CONDS})
        for arm, r in rows.items():
            want = (("unavailable",) * 3 if arm == (A("new1", "c2"),) else ("8 of 16", "16 of 16", "8 of 16"))
            self.assertEqual((r["GSM8K strict"], r["GSM8K lenient"], r["HumanEval passed"]), want, arm)

    def test_grades_that_are_not_the_runs_are_unavailable(self):
        d = make()
        lines, why = X.render(d, self.dir, J.judge(d), P)
        self.assertIn("n_grade.json is missing", str(why))
        self.assertIn(f"- unavailable: {why}", section(lines, "Phase N's grading"))
        self.graded(d)
        row(d, A("new2", "c4"), 0, "m1")["content"] = "another answer"
        lines, why = X.render(d, self.dir, J.judge(d), P)
        self.assertIn("another answer text", str(why))
        self.assertEqual(tables(section(lines, "Phase N's grading")), [])


class TheRunnersRecords(Case):
    """Four arms, one repeat, four prompts an arm-run, written by the runner against the fake server: every field
    read here is one it records."""

    ARMS = [R.arm("base", "off"), R.arm("new2", "off"), R.arm("base", "c4"), R.arm("new2", "c4")]

    def test_the_runners_records_are_read(self):
        k = TR.RKit({"p_hold": TP.HOLD})
        try:
            p = k.run(timeout=300, BENCH_ARMS=",".join(self.ARMS), BENCH_ONLY_TAGS=",".join(k.tags(4)))
        except TP.FakeServerTimeout as e:
            self.fail(str(TP.runners_failure(e) or e))
        self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
        d = make()
        d.update(man=json.loads((k.out / "manifest.json").read_text()), order=list(k.tags(4)),
                 meta=H.prompt_meta()[1], records={}, runs={}, counted={}, tab={})
        for arm in self.ARMS:
            res = k.record(arm, 0)
            d["counted"][(arm, 0)] = "sq1"
            d["records"][("sq1", arm, 0)] = res
            d["runs"][("sq1", arm, 0)] = {"ok": True, "why": None, "tokens": 0, "res": res}
            for r in res["rows"]:
                d["tab"][(arm, 0, r["tag"])] = {"round": "sq1", "arm": arm, "block": 0, "tag": r["tag"],
                                                "attempt": r["attempt"], "instance": r["server_instance"], "row": r}
        arm = A("new2")
        at = k.record(arm, 0)
        wall = at["servers"][0]["wall_offset"]
        r0 = at["rows"][0]
        self.telemetry([(r0["t_end"] + wall - r0["predicted_ms"] / 2000.0, 1234, 1800, 300, False)])
        lines = self.lines(d)
        got = by(tables(section(lines, "Acceptance by draft position"))[0], "arm")[(arm,)]
        self.assertEqual((got["requests read"], got["requests not read"], got["without counts"]), ("4", "0", "0"))
        self.assertNotIn("unavailable", " ".join(got.values()))
        got = by(tables(section(lines, "Tokens a step"))[0], "arm")[(arm,)]
        self.assertNotIn("unavailable", " ".join(got.values()))
        got = by(tables(section(lines, "Each request's own decode rate"))[0], "arm")[(A("new2", "c4"),)]
        self.assertEqual((got["requests"], got["without a count or a time"]), ("4", "0"))
        got = by(tables(section(lines, "Each counted arm-run"))[0], "arm", "sub-block")[(A("new2", "c4"), "0")]
        self.assertEqual(got["requests per slot"], "slot 0: 1, slot 1: 1, slot 2: 1, slot 3: 1")
        self.assertNotIn("unavailable", " ".join(got.values()))
        got = by(tables(section(lines, "Peak memory"))[0], "arm")[(arm,)]
        self.assertEqual((got["peak MiB"], got["arm-runs read"]), ("1234", "1"))
        got = by(tables(section(lines, "Clocks and power"))[0], "arm")[(arm,)]
        self.assertEqual((got["SM MHz"], got["requests not placed"]), ("1800", "0"))
        self.assertIn("over 8 requests; the first step is unavailable for 0;", "\n".join(
            section(lines, "Requests whose first streamed token")))
        each = tables(section(lines, "VRAM temperature"))[2]
        self.assertEqual([x["arm"] for x in each], self.ARMS)


class TheWhole(Case):
    def test_every_heading_once_and_no_number_made_of_nothing(self):
        d = make()
        lines = self.lines(d)
        self.assertEqual(lines[1], "## Described, not judged")
        heads = [x for x in lines if x.startswith("### ")]
        self.assertEqual(len(heads), 20)
        self.assertEqual(len(heads), len(set(heads)))
        self.assertNotRegex("\n".join(lines), r"\bnan\b|\bNone\b")


if __name__ == "__main__":
    unittest.main()
