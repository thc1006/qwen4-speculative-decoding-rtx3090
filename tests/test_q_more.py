"""analysis/q_more.py's figures against the report's and against the raw records."""
import json
import math
import re
import subprocess
import sys
import unittest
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
