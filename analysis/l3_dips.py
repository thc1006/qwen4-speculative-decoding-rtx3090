"""A description of L3's pp512 repetitions, written after the run; not registered.

    python3 analysis/l3_dips.py results/l3_<stamp>

llama-bench ran pp512 five times per invocation. This counts, per condition,
the counted invocations with a repetition below 0.9 of the median of all N and
N2 repetitions, and lists those repetitions. It decides nothing.
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

CONDS = ("N", "N2", "C", "M", "R", "T0", "W", "P")


def main(run: Path) -> int:
    inv = []
    for r in csv.DictReader((run / "index.tsv").open(), delimiter="\t"):
        if not r.get("seq", "").isdigit() or r["valid"] != "yes":
            continue
        tag = f"{int(r['seq']):03d}_r{r['round']}_p{r['pos']}_{r['name']}_a{r['attempt']}"
        recs = [json.loads(x) for x in (run / f"{tag}.jsonl").read_text().splitlines() if x.strip()]
        pp = next(x["samples_ts"] for x in recs if x["n_prompt"])
        inv.append((int(r["seq"]), int(r["round"]), r["name"], pp))
    ref = st.median(v for _, _, c, pp in inv if c in ("N", "N2") for v in pp)
    cut = 0.9 * ref
    print(f"# pp512 repetitions below {cut:.0f} t/s (0.9 of {ref:.1f}, the median N and N2 repetition)\n")
    print("| condition | invocations | with one or more | repetitions below |")
    print("|---|---|---|---|")
    for c in CONDS:
        g = [pp for _, _, cc, pp in inv if cc == c]
        print(f"| {c} | {len(g)} | {sum(min(pp) < cut for pp in g)} | {sum(v < cut for pp in g for v in pp)} of {5 * len(g)} |")
    low = [v for _, _, c, pp in inv if c not in ("W", "P") for v in pp if v < cut]
    high = [v for _, _, c, pp in inv if c not in ("W", "P") for v in pp if v >= cut]
    print(f"\nOutside W and P: repetitions below the cut range {min(low):.0f} to {max(low):.0f}; "
          f"the rest {min(high):.0f} to {max(high):.0f}.")
    print("\n| seq | round | condition | pp512 repetitions |")
    print("|---|---|---|---|")
    for s, k, c, pp in inv:
        if c not in ("W", "P") and min(pp) < cut:
            print(f"| {s} | {k} | {c} | {' '.join(f'{v:.0f}' for v in pp)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
