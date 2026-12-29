"""analysis/s_described.py: Phase S's described quantities (PREREGISTRATION.md, Phase S), over tests.test_s_judge's
made-up data. Every expected value is worked out from the registered text."""
from __future__ import annotations

import datetime as dt
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import tests.test_s_judge as TJ

import s_described as X  # noqa: E402  (tests.test_s_judge put analysis/ and bench/ on sys.path)
import s_judge as J  # noqa: E402
import s_predictions as S  # noqa: E402

A, make, row, uncounted, TAGS = TJ.A, TJ.make, TJ.row, TJ.uncounted, TJ.TAGS
# the earlier runs' ratios as `earlier_runs` gives them, made up
EARLIER = {(2, 0, "on"): [("N", 1.4), ("M", 1.45)], (1, 2, "c4"): [("R", 0.93)]}


def section(lines: list[str], title: str) -> list[str]:
    at = [i for i, x in enumerate(lines) if x.startswith("### " + title)]
    assert len(at) == 1, (title, len(at))
    end = next((j for j in range(at[0] + 1, len(lines)) if lines[j].startswith("### ")), len(lines))
    return lines[at[0]:end]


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
        self.dir = Path(tempfile.mkdtemp(prefix="s-described-")) / "s1_20261228_100000"
        self.dir.mkdir()
        self.addCleanup(shutil.rmtree, self.dir.parent)
        (self.dir / "env.txt").write_text("date: 2026-12-28T10:00:00+08:00\n")

    def lines(self, data: dict, judgement: dict | None = None) -> list[str]:
        return X.render(data, self.dir, J.judge(data) if judgement is None else judgement, EARLIER)[0]


class TheRatios(Case):
    def test_each_ratio_beside_the_earlier_runs_with_and_without_the_removed_sub_blocks(self):
        d = make()
        arm = A(2, "c2")
        for t in TAGS:
            row(d, arm, 3, t)["predicted_n"] = 2600
        row(d, arm, 3, "m1")["content"] = TJ.LOOP
        rows = by(tables(section(self.lines(d), "Each ratio beside"))[0], "condition", "comparison")
        self.assertEqual(len(rows), 20)
        r = rows[("on", "depth 2 over no speculation")]
        self.assertEqual((r["this run"], r["on Phase H's prompts"]), ("1.5000", "Phase N 1.4000; Phase M 1.4500"))
        self.assertEqual(rows[("c4", "depth 1 over depth 2")]["on Phase H's prompts"], "Phase R 0.9300")
        self.assertEqual(rows[("off", "depth 3 over no speculation")]["on Phase H's prompts"],
                         "no earlier run measured it")
        r = rows[("c2", "depth 2 over no speculation")]
        self.assertEqual(r["this run over"], "7 sub-blocks (without 3: counted collapses)")
        self.assertEqual(r["this run"], "1.5000")
        kept = X.ratio(math.log(1.5) + math.log(2600 / 1500) / 8)
        self.assertTrue(r["this run with the removed sub-blocks kept in"].startswith(kept + " ("), r)
        self.assertEqual(rows[("c2", "depth 3 over no speculation")]["this run with the removed sub-blocks kept in"],
                         "no sub-block removed")
        head = section(self.lines(d), "Each ratio beside")[0]
        self.assertIn("99.58 %", head)
        self.assertIn("97.50 %", head)

    def test_the_earlier_runs_ratios_come_from_their_records(self):
        got = X.earlier_runs()
        self.assertEqual(set(got), set(S.SOURCES))
        # Phase I ran depth 2 over none too: it stands beside the ratio and is no stand-in of the registered ranges
        self.assertEqual([run for run, _ in got[(2, 0, "on")]], ["N", "M", "I"])
        self.assertEqual([run for run, _ in S.SOURCES[(2, 0, "on")]], ["N", "M"])
        self.assertEqual(got[(2, 0, "on")][2][1], S.stand_in(S.records()["I"], 2, 0, "on", "I", 0.0)["g"])
        self.assertEqual([run for run, _ in got[(1, 2, "c4")]], ["R"])
        for key, runs in got.items():
            for run, g in runs:
                self.assertTrue(0.5 < g < 2.5, (key, run, g))

    def test_unreadable_records_are_said(self):
        d = make()
        lines = X.beside(J.judge(d), {"why": "Refused: gone"})
        self.assertIn("- the earlier runs' ratios are unavailable: Refused: gone", lines)
        self.assertEqual({r["on Phase H's prompts"] for r in tables(lines)[0]}, {"unavailable"})

    def test_each_ratio_by_kind(self):
        d = make()
        for s in range(4):
            row(d, A(2, "on"), s, "m1")["predicted_n"] = 3000      # math's m1 runs twice as fast at depth 2
        for s in range(8):
            row(d, A(2, "c2"), s, "o1")["predicted_n"] = 750       # qa's o1 at half, in flight
        lines = section(self.lines(d), "Each ratio by kind")
        got = tables(lines)
        self.assertEqual(len(got), 4)
        on = by(got[0], "kind")
        self.assertEqual(on[("math",)]["depth 2 over no speculation"], f"{X.ratio(math.log(1.5 * 3) / 2)} (2)")
        self.assertEqual(on[("code",)]["depth 2 over no speculation"], "1.5000 (2)")
        self.assertEqual(on[("math",)]["depth 1 over depth 2"], f"{X.ratio(math.log(0.8 * 0.4) / 2)} (2)")
        c2 = by(got[2], "kind")
        self.assertEqual(c2[("qa",)]["depth 2 over no speculation"], f"{X.ratio(math.log(1.5 * 0.75) / 2)} (2)")

    def test_a_prompt_left_out_or_short_is_not_in_its_kind(self):
        d = make()
        row(d, A(0, "off"), 1, "c1")["reasoning_content"] = "some"
        for s in (0, 1):
            del d["tab"][(A(3, "on"), s, "c2")]
        got = tables(section(self.lines(d), "Each ratio by kind"))
        self.assertEqual(by(got[1], "kind")[("code",)]["depth 1 over depth 2"], "0.8000 (1)")
        self.assertEqual(by(got[0], "kind")[("code",)]["depth 3 over no speculation"], "1.4000 (1)")


class TheDrafting(Case):
    def test_acceptance_by_position(self):
        d = make()
        rows = by(tables(section(self.lines(d), "Acceptance by draft position"))[0], "arm")
        self.assertEqual(len(rows), 12)
        r = rows[(A(3, "c4"),)]
        self.assertEqual((r["position 1"], r["position 2"], r["position 3"], r["share of drafted accepted"]),
                         ("0.7500", "0.5000", "0.2500", "0.7500"))
        r = rows[(A(1, "off"),)]
        self.assertEqual((r["position 1"], r["position 2"], r["position 3"]), ("0.7500", "-", "-"))

    def test_tokens_a_step_at_one_in_flight(self):
        rows = by(tables(section(self.lines(make()), "Tokens a step"))[0], "arm")
        self.assertEqual(set(rows), {(A(d, c),) for c in ("on", "off") for d in (1, 2, 3)})
        r = rows[(A(2, "on"),)]
        # 24 requests of 1,500 tokens over 24 x 500 draft calls; 1,000 ms a request against 1,000 tokens in 1,000 ms
        self.assertEqual((r["tokens a step"], r["step's cost"], r["over"]),
                         (X.num(1499 / 500), "2.0000", "24 requests, 12000 draft calls"))


class TheFastest(Case):
    def test_each_prompts_fastest_depth(self):
        d = make()
        for s in range(4):
            row(d, A(3, "on"), s, "m1")["predicted_n"] = 1600
            row(d, A(1, "on"), s, "c1")["predicted_n"] = 1500       # a tie with depth 2 goes to depth 1
        rows = by(tables(section(self.lines(d), "The share of prompts on which each depth"))[0], "condition")
        r = rows[("on",)]
        self.assertEqual((r["prompts"], r["no speculation"], r["depth 1"], r["depth 2"], r["depth 3"]),
                         ("6", "0 (0.00)", "1 (0.17)", "4 (0.67)", "1 (0.17)"))
        self.assertEqual(rows[("c4",)]["depth 2"], "6 (1.00)")


class TheTexts(Case):
    def test_same_text_in_flight(self):
        d = make()
        row(d, A(2, "c2"), 1, "m1")["content"] = "another"
        rows = by(tables(section(self.lines(d), "At two and four in flight"))[0], "arm")
        self.assertEqual(set(rows), {(A(x, c),) for c in ("c2", "c4") for x in S.KEYS})
        r = rows[(A(2, "c2"),)]
        self.assertEqual((r["prompts compared"], r["same text"], r["share"]), ("6", "5", X.num(5 / 6)))

    def test_every_collapse_is_listed(self):
        d = make()
        row(d, A(0, "c4"), 5, "m1")["content"] = TJ.LOOP
        lines = section(self.lines(d), "Every collapse")
        self.assertEqual([(r["arm"], r["sub-block"], r["prompt"], r["counted or listed"]) for r in tables(lines)[0]],
                         [(A(0, "c4"), "5", "m1", "listed")])
        self.assertIn("- no collapse in a counted arm-run", section(self.lines(make()), "Every collapse"))

    def test_a_first_token_later_than_three_times_its_levels_median(self):
        d = make()                                       # every first streamed step at 100 ms

        def first(arm: str, s: int, tag: str, ms: float) -> None:
            row(d, arm, s, tag)["stream"]["steps"][0][4] = ms

        for s in range(S.SUB_BLOCKS["c4"]):
            for k in S.KEYS:
                for t in TAGS:
                    first(A(k, "c4"), s, t, 10.0)
        first(A(1, "off"), 1, "m1", 301.0)
        first(A(0, "on"), 1, "m2", 300.0)                # three times the median, and no later
        row(d, A(2, "on"), 1, "m2")["stream"] = {"steps": []}
        first(A(3, "c4"), 7, "c1", 31.0)
        body = section(self.lines(d), "Requests whose first streamed token")
        self.assertIn("times its level's median", body[0])
        said = "- at {} in flight: median {} ms over {} requests; the first step is unavailable for {}; {} later " \
               "than 3 times the median"
        # one in flight holds thinking on and off: 2 conditions, 4 arms, 4 sub-blocks, 6 prompts
        self.assertEqual([x for x in body[2:] if x], [
            said.format(1, "100.0", 191, 1, 1), f"  - {A(1, 'off')} sub-block 1 m1: 301.0 ms",
            said.format(2, "100.0", 192, 0, 0),
            said.format(4, "10.0", 192, 0, 1), f"  - {A(3, 'c4')} sub-block 7 c1: 31.0 ms"])

    def test_thinking_on_requests_without_reasoning_text(self):
        d = make()
        row(d, A(0, "on"), 3, "o1")["reasoning_content"] = ""
        row(d, A(3, "c4"), 7, "c2")["reasoning_content"] = ""
        for s in range(S.SUB_BLOCKS["c2"]):
            uncounted(d, A(1, "c2"), s)
        body = section(self.lines(d), "Thinking-on requests")
        self.assertIn(f"- {A(0, 'on')}: 1 of 24 counted requests", body)
        self.assertIn("  - sub-block 3 o1", body)
        self.assertIn(f"- {A(3, 'c4')}: 1 of 48 counted requests", body)
        self.assertIn("  - sub-block 7 c2", body)
        self.assertIn(f"- {A(1, 'c2')}: unavailable of 0 counted requests", body)
        # thinking on at one, two and four in flight, four arms each; thinking off has none to lack
        self.assertEqual(sum(x.startswith("- ") for x in body), 12)
        self.assertNotIn("-think0", "\n".join(body))


class TheTelemetry(Case):
    def telemetry(self, samples: list[tuple]) -> None:
        head = ("timestamp, index, memory.used [MiB], utilization.gpu [%], clocks.current.graphics [MHz], "
                "clocks.current.sm [MHz], power.draw [W], temperature.gpu, pstate, clocks_event_reasons.active")
        zone = dt.timezone(dt.timedelta(hours=8))
        rows = [f"{dt.datetime.fromtimestamp(t, zone):%Y/%m/%d %H:%M:%S.%f}, 0, {mem} MiB, 90 %, 1900 MHz, "
                f"{sm} MHz, {w} W, 60, P2, 0x000000000000000{4 if cap else 0}" for t, mem, sm, w, cap in samples]
        (self.dir / "telemetry.csv").write_text("\n".join([head, *rows]) + "\n")

    def test_peak_memory_and_clocks_of_every_arm(self):
        d = make()
        samples = []
        for i, ((rnd, arm, s), res) in enumerate(d["records"].items()):
            at = res["servers"][0]["wall_offset"]
            samples.append((at + 9.5, 20000 + S.ARMS.index(arm) * 10 + s, 1800, 300, False))
        self.telemetry(samples)
        lines = self.lines(d)
        mem = by(tables(section(lines, "Peak memory"))[0], "arm")
        self.assertEqual(mem[(A(1, "on"),)]["peak MiB"], str(20000 + 10 + 3))
        self.assertEqual(mem[(A(3, "c4"),)]["peak MiB"], str(20000 + 150 + 7))
        self.assertEqual(mem[(A(3, "c4"),)]["arm-runs read"], "8")
        clocks = by(tables(section(lines, "Clocks and power"))[0], "arm")
        self.assertEqual((clocks[(A(2, "off"),)]["SM MHz"], clocks[(A(2, "off"),)]["board power W"],
                          clocks[(A(2, "off"),)]["samples"]), ("1800", "300.0", "4"))


class TheCrashesAndGrades(Case):
    def test_crashes_by_arm_class_and_instance(self):
        d = make()
        d["crashes"] = [{"round": "sq1", "arm": A(3, "c4"), "block": 2, "class": "P",
                         "crash": {"server_instance": 1, "phase": "request", "in_flight": [1, 2], "xid_codes": [31],
                                   "kernel_log_read": True}}]
        lines = section(self.lines(d), "Crashes by arm")
        rows = by(tables(lines)[0], "arm")
        self.assertEqual((rows[(A(3, "c4"),)]["P"], rows[(A(3, "c4"),)]["D"]), ("1", "0"))
        self.assertIn(f"- sq1 {A(3, 'c4')} sub-block 2, server instance 1: class P, at request, 2 in flight, "
                      f"Xid codes [31]", lines)

    def test_phase_ss_grades_and_their_refusal(self):
        d = make()
        lines = section(self.lines(d), "Phase N's grading")
        self.assertIn("- unavailable: s_grade.json is missing: analysis/s_grade.py writes it after the run", lines)
        import hashlib
        graded = [{"dir": "sq1", "arm": arm, "block": s, "tag": t, "attempt": 1,
                   "kind": "gsm8k" if t.startswith("m") else "humaneval", "strict": t == "m1", "lenient": True,
                   "passed": t.startswith("c"), "content_sha256": hashlib.sha256(b"the answer").hexdigest()}
                  for (arm, s, t) in d["tab"] if t[0] in "mc"]
        (self.dir / "s_grade.json").write_text(json.dumps({"run": self.dir.name, "graded": graded}))
        rows = by(tables(section(self.lines(d), "Phase N's grading"))[0], "arm")
        self.assertEqual(len(rows), 16)
        self.assertEqual((rows[(A(1, "off"),)]["GSM8K strict"], rows[(A(1, "off"),)]["HumanEval passed"]),
                         ("4 of 8", "8 of 8"))
        self.assertEqual(rows[(A(1, "c4"),)]["GSM8K lenient"], "16 of 16")
        (self.dir / "s_grade.json").write_text(json.dumps({"run": self.dir.name, "graded": graded[1:]}))
        lines = section(self.lines(d), "Phase N's grading")
        self.assertIn(f"- unavailable: s_grade.json grades {len(graded) - 1} of the {len(graded)} counted graded "
                      "requests", "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
