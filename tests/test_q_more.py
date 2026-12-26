"""analysis/q_more.py's figures against the report's and against the raw records."""
import calendar
import json
import math
import re
import statistics
import subprocess
import sys
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "q1_20261224_162816"
MORE = (ROOT / "analysis" / "q_more_q1_20261224_162816.md").read_text(encoding="utf-8")
REPORT = (ROOT / "analysis" / "q_report_q1_20261224_162816.md").read_text(encoding="utf-8")
ARMS = {"depth 1": "n1-u4897f07-mtp1207-t1", "depth 2": "n2-u4897f07-mtp1207-t1",
        "depth 3": "n3-u4897f07-mtp1207-t1", "depth 2, probabilistic": "n2-u4897f07-mtp1207-t1-prob",
        "depth 3, probabilistic": "n3-u4897f07-mtp1207-t1-prob"}


def four_ways() -> dict[str, list[float]]:
    part = MORE.split("## Over no speculation, four ways")[1].split("\n## ")[0]
    rows = [x.split("|")[1:-1] for x in part.splitlines() if x.startswith("| depth")]
    return {r[0].strip(): [float(v) for v in r[1:]] for r in rows}


def arm_runs(arm: str) -> dict[int, dict]:
    return {int(f.stem.rsplit("rep", 1)[1]): json.loads(f.read_text(encoding="utf-8"))
            for f in (RUN / "sq1").glob(f"{arm}__rep*.json")}


def log_rates(rec: dict) -> dict[str, float]:
    return {r["tag"]: math.log(r["predicted_n"] / r["predicted_ms"]) for r in rec["rows"]}


def telemetry() -> list[tuple]:  # (seconds since the epoch, flags, core °C, graphics MHz); the stamps are UTC+8
    out = []
    for line in (RUN / "telemetry.csv").read_text(encoding="utf-8").splitlines()[1:]:
        x = line.split(", ")
        d = datetime.strptime(x[0], "%Y/%m/%d %H:%M:%S.%f")
        out.append((calendar.timegm(d.timetuple()) + d.microsecond / 1e6 - 8 * 3600, int(x[9], 16), int(x[7]),
                    float(x[4].split()[0])))
    return out


def requests_wall(rec: dict) -> list[tuple]:
    off = {s["instance"]: s["wall_offset"] for s in rec["servers"]}
    return [(r["t_start"] + off[r["server_instance"]], r["t_end"] + off[r["server_instance"]]) for r in rec["rows"]]


def decode_rate(arm: str) -> float:
    tokens = ms = 0.0
    for f in (RUN / "sq1").glob(f"{arm}__rep*.json"):
        for r in json.loads(f.read_text(encoding="utf-8"))["rows"]:
            tokens += r["predicted_n"]
            ms += r["predicted_ms"]
    return tokens / ms


class TheFigures(unittest.TestCase):
    def test_the_script_prints_the_committed_output(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "q_more.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=600)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        self.assertEqual(p.stdout.decode("utf-8"), MORE)

    def test_the_registered_column_is_the_reports(self):
        ways = four_ways()
        self.assertEqual(sorted(ways), sorted(ARMS))
        for name, arm in ARMS.items():
            with self.subTest(arm=name):
                got = re.search(rf"^G spec-mtpe-{arm}: ([0-9.]+) ", REPORT, re.M)
                self.assertEqual(ways[name][0], float(got.group(1)))

    def test_the_token_weighted_column_is_the_records_sums(self):
        base = decode_rate("baseline-u4897f07-mtp1207-t1")
        for name, arm in ARMS.items():
            with self.subTest(arm=name):
                self.assertEqual(four_ways()[name][2], round(decode_rate(f"spec-mtpe-{arm}") / base, 4))

    def test_the_responses_are_the_records(self):
        def texts(arm: str) -> dict:
            out: dict = {}
            for f in (RUN / "sq1").glob(f"{arm}__rep*.json"):
                for r in json.loads(f.read_text(encoding="utf-8"))["rows"]:
                    out.setdefault(r["tag"], set()).add((r["content"], r["reasoning_content"]))
            return out
        base = texts("baseline-u4897f07-mtp1207-t1")
        part = MORE.split("## The responses")[1].split("\n## ")[0]
        for name, arm in ARMS.items():
            with self.subTest(arm=name):
                got = texts(f"spec-mtpe-{arm}")
                same = sum(got[t] == base[t] and len(got[t]) == 1 for t in base)
                self.assertIn(f"\n| {name} | {same} | ", part)

    def test_the_responses_with_no_answer_are_the_records(self):
        rows = [[r for rec in arm_runs(a).values() for r in rec["rows"]]
                for a in ["baseline-u4897f07-mtp1207-t1", "baseline-u4897f07-mtp1207-t1-s43",
                          "spec-mtpe-n2-u4897f07-mtp1207", *(f"spec-mtpe-{a}" for a in ARMS.values())]]
        per = [sum(r["content"] == "" for r in x) for x in rows]
        capped = sum(r["finish_reason"] == "length" for x in rows for r in x)
        self.assertIn(f"Responses at the 2,048-token cap: {capped} of {sum(map(len, rows)):,}. Of them {sum(per)} "
                      f"gave no answer, all 2,048 tokens thinking: {min(per)} to {max(per)} per arm.\n", MORE)

    def test_the_drafts_counted_past_the_end_are_the_records(self):
        # a response that ends at an end token mid-step keeps the whole step's accepted drafts in the count:
        # what the response holds past the prompt's token is one token and the accepted drafts per draft call
        over, shares = {}, {}
        for name, arm in ARMS.items():
            rows = [r for rec in arm_runs(f"spec-mtpe-{arm}").values() for r in rec["rows"]]
            past = [r["draft_n_accepted"] + r["log_draft_calls"] + 1 - r["predicted_n"] for r in rows]
            over[name] = sum(p - 1 for p, r in zip(past, rows) if p > 1)
            self.assertTrue(all(p <= 1 for p, r in zip(past, rows) if r["finish_reason"] == "length"), name)
            shares[name] = (sum(r["draft_n_accepted"] for r in rows) - over[name]) / sum(r["draft_n"] for r in rows)
        self.assertEqual({k for k, v in over.items() if v}, {"depth 2, probabilistic", "depth 3, probabilistic"})
        two, three = "depth 2, probabilistic", "depth 3, probabilistic"
        self.assertIn(f"{two} {over[two]}, {three} {over[three]}; the other MTP arms none. Without them: {two} "
                      f"{shares[two]:.3f}, {three} {shares[three]:.3f}.\n", MORE)

    def test_the_arm_runs_at_the_power_cap_are_the_telemetrys(self):
        tel = telemetry()
        words, clocks = [], []
        for kind, arm in (("greedy", "spec-mtpe-n3-u4897f07-mtp1207-t1"),
                          ("probabilistic", "spec-mtpe-n3-u4897f07-mtp1207-t1-prob")):
            runs = arm_runs(arm)
            share = {}
            for b, rec in runs.items():
                spans = requests_wall(rec)
                inside = [v for t, v, _, _ in tel if any(a <= t <= e for a, e in spans)]
                mhz = [m for t, _, _, m in tel if any(a <= t <= e for a, e in spans)]
                clocks.append(sum(mhz) / len(mhz))
                share[b] = sum(bool(v & 4) for v in inside) / len(inside)
            rates = {b: log_rates(rec) for b, rec in runs.items()}
            eff = {b: statistics.mean(rates[b][t] - statistics.mean(x[t] for x in rates.values()) for t in rates[b])
                   for b in runs}
            high = [b for b in runs if share[b] > 0.5]
            gap = math.exp(statistics.mean(eff[b] for b in high) - statistics.mean(
                eff[b] for b in runs if b not in high)) - 1
            words.append(f"{kind} drafts {len(high)} of {len(runs)} arm-runs, {100 * gap:+.3f} %")
        self.assertIn(f"prompt by prompt: {'; '.join(words)}. Every depth-3 arm-run's mean graphics clock while "
                      f"requests ran was {min(clocks):.1f} to {max(clocks):.1f} MHz.\n", MORE)

    def test_the_first_arm_run_is_the_records(self):
        tel = telemetry()
        starts = {}
        for f in (RUN / "sq1").glob("*__rep*.json"):
            starts[f.stem] = requests_wall(json.loads(f.read_text(encoding="utf-8")))[0][0]
        first = min(starts, key=starts.get)
        self.assertEqual(first, "baseline-u4897f07-mtp1207-t1__rep0")
        temps = [[c for t, _, c, _ in tel if t <= s][-1] for _, s in sorted(starts.items(), key=lambda x: x[1])]
        runs = arm_runs("baseline-u4897f07-mtp1207-t1")
        tags = [r["tag"] for r in runs[0]["rows"]]
        rates = {b: log_rates(rec) for b, rec in runs.items()}
        ten, all_ = (math.exp(statistics.mean(
            rates[0][t] - statistics.mean(rates[b][t] for b in rates if b) for t in of)) - 1 for of in (tags[:10], tags))
        self.assertIn(f"the last telemetry sample read the core at {temps[0]} °C; before those of the other "
                      f"{len(temps) - 1} arm-runs, {min(temps[1:])} to {max(temps[1:])} °C. The first arm-run's first ten prompts ran "
                      f"{100 * ten:+.2f} % against the same arm's other blocks, and its {len(tags)} prompts "
                      f"{100 * all_:+.2f} %.\n", MORE)

    def test_the_slowdown_flags_are_the_telemetrys(self):
        rows = [x.split(", ") for x in (RUN / "telemetry.csv").read_text(encoding="utf-8").splitlines()[1:]]
        flagged = [int(x[9], 16) for x in rows if int(x[9], 16) & (0x8 | 0x20 | 0x40 | 0x80)]
        self.assertEqual({bool(v & 0x20) and not v & (0x8 | 0x40 | 0x80) for v in flagged}, {True})
        self.assertIn(f"In the whole telemetry: {len(flagged)} of {len(rows)} samples", MORE)

    def test_the_kinds_average_to_depth_2s_figure(self):
        part = MORE.split("by kind of prompt")[1].split("\n## ")[0]
        rows = [x.split("|")[1:-1] for x in part.splitlines() if x.startswith("| ") and x.split("|")[2].strip() == "10"]
        self.assertEqual(len(rows), 10)
        mean = math.exp(sum(math.log(float(r[2])) for r in rows) / len(rows))
        self.assertAlmostEqual(mean, four_ways()["depth 2"][0], delta=1e-4)


if __name__ == "__main__":
    unittest.main()
