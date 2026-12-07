"""Where Phase A, A2 and the Phase D and E runs crashed, read from their registered reports.

    python3 analysis/crash_summary.py analysis/a_report_a_<stamp>.md analysis/a_report_a2_<stamp>.md analysis/d_report_d*_<stamp>.md analysis/d_report_e1_<stamp>.md

Descriptive, written after the runs. For each report: the arm-runs the run
attempted (the arm-run records in its directory, first attempts and retries),
those that crashed, how many were baselines, how many the kernel log ties to an
Xid 109 against their own server, and the prompts they crashed at. The run
directory is the report's name without its "a_report_"/"d_report_" prefix,
under results/.
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"^- not counted: rep\d+ (\S+) \((\w+)\): crashed at (\S+?):.*\[(.*)\]$", re.M)


def main(paths: list[str]) -> int:
    print("# Crashes in Phase A, A2 and the Phase D and E runs (described)")
    print("\n| report | arm-runs | crashed | share | baselines among them | Xid 109 against its server | prompts, most first |")
    print("|---|---|---|---|---|---|---|")
    for p in paths:
        text = Path(p).read_text(encoding="utf-8")
        rows = LINE.findall(text)
        base = sum(arm.startswith("baseline") for arm, *_ in rows)
        xid = sum("Xid 109" in note for *_, note in rows)
        prompts = collections.Counter(prompt for _, _, prompt, _ in rows).most_common()
        run = ROOT / "results" / re.sub(r"^[ad]_report_", "", Path(p).stem)
        total = len(list(run.glob("*/*__rep*.json")))
        print(f"| {Path(p).stem} | {total} | {len(rows)} | {len(rows) / total:.2f} | {base} | {xid} | "
              + ", ".join(f"{k} {v}" for k, v in prompts) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
