"""A description of L3's pp512 repetitions, written after the run; not registered.

    python3 analysis/l3_dips.py results/l3_<stamp>

llama-bench ran pp512 five times per invocation. This counts, per condition,
the counted invocations with a repetition below 0.9 of the median of all N and
N2 repetitions, and lists those repetitions. Then each condition's pp512 ratio
recomputed without those repetitions (an invocation's rate is the mean of the
repetitions left, as llama-bench's avg_ts is the mean of all five), with the
reference and interval of analysis/l3_report.py, and the memory pressure stall
totals the registration says are described. It decides nothing.
Also: the time a slow repetition lost, the steal and CPU pressure totals of
invocations outside W and P with and without one, and the rounds in which
each condition had one.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from l3_report import interval, psi_total, steal  # noqa: E402

CONDS = ("N", "N2", "C", "M", "R", "T0", "W", "P")


def repetitions(run: Path):
    """The counted invocations' pp512 repetitions, as (seq, round, condition,
    samples), with each one's steal and CPU pressure and its memory pressure.
    analysis/plot.py draws from this too."""
    inv, mem, cnt, skipped = [], {}, {}, []
    for r in csv.DictReader((run / "index.tsv").open(), delimiter="\t"):
        if not r.get("seq", "").isdigit() or r["valid"] != "yes":
            continue
        tag = f"{int(r['seq']):03d}_r{r['round']}_p{r['pos']}_{r['name']}_a{r['attempt']}"
        recs = [json.loads(x) for x in (run / f"{tag}.jsonl").read_text().splitlines() if x.strip()]
        pp = next((x["samples_ts"] for x in recs if x["n_prompt"]), None)
        if pp is None:
            skipped.append(tag)
            continue
        inv.append((int(r["seq"]), int(r["round"]), r["name"], pp))
        cnt[int(r["seq"])] = (steal(run / f"{tag}.post") - steal(run / f"{tag}.pre"),
                              (psi_total(run / f"{tag}.post", "cpu") - psi_total(run / f"{tag}.pre", "cpu")) / 1000)
        mem[int(r["seq"])] = (psi_total(run / f"{tag}.post", "memory")
                              - psi_total(run / f"{tag}.pre", "memory")) / 1000
    return inv, mem, cnt, skipped


def slow_cut(inv) -> tuple[float, float]:
    """The median N and N2 repetition, and 0.9 of it: below that, a repetition is slow."""
    ref = st.median(v for _, _, c, pp in inv if c in ("N", "N2") for v in pp)
    return ref, 0.9 * ref


def main(run: Path) -> int:
    inv, mem, cnt, skipped = repetitions(run)
    for tag in skipped:
        print(f"- left out: {tag} has no pp512 row")
    ref, cut = slow_cut(inv)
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
    lost = [512 / v - 512 / ref for _, _, c, pp in inv if c not in ("W", "P") for v in pp if v < cut]
    print(f"\nTime one of those repetitions lost against the median: {1000 * min(lost):.0f} to "
          f"{1000 * max(lost):.0f} ms, median {1000 * st.median(lost):.0f} ms.")
    quiet = [cnt[s] for s, _, c, pp in inv if c not in ("W", "P") and min(pp) >= cut]
    slow = [cnt[s] for s, _, c, pp in inv if c not in ("W", "P") and min(pp) < cut]
    print(f"Invocations outside W and P without one ({len(quiet)}): steal on vCPUs 0-7 "
          f"{min(q[0] for q in quiet)} to {max(q[0] for q in quiet)} ticks of 10 ms, "
          f"CPU pressure (some) {min(q[1] for q in quiet):.0f} to {max(q[1] for q in quiet):.0f} ms; "
          f"with one ({len(slow)}): {min(q[0] for q in slow)} to {max(q[0] for q in slow)} ticks, "
          f"{min(q[1] for q in slow):.0f} to {max(q[1] for q in slow):.0f} ms.")
    print("\n| condition | rounds with a repetition below the cut |")
    print("|---|---|")
    for c in CONDS:
        print(f"| {c} | {', '.join(str(k) for _, k, cc, pp in inv if cc == c and min(pp) < cut) or 'none'} |")
    use = {}
    for s, k, c, pp in sorted(inv):
        use[(k, c)] = pp                       # last counted attempt by seq, as l3_report.py
    rounds = sorted({k for k, _ in use})
    print("\n## pp512 ratio without the repetitions below the cut (written after the run)\n")
    print("| condition | repetitions left out | ratio | 90 % interval |")
    print("|---|---|---|---|")
    for c in ("C", "M", "R", "T0", "W"):
        logs, out = [], 0
        for k in rounds:
            have = [st.mean(use[(k, n)]) for n in ("N", "N2") if (k, n) in use]
            if (k, c) not in use or not have:   # a round with neither N nor N2 is void
                continue
            base = math.exp(st.mean(math.log(h) for h in have))
            keep = [v for v in use[(k, c)] if v >= cut]
            out += 5 - len(keep)
            logs.append(math.log(st.mean(keep) / base))
        m, lo, hi = interval(logs)
        print(f"| {c} | {out} | {math.exp(m):.4f} | {math.exp(lo):.4f} to {math.exp(hi):.4f} |")
    print("\n## Memory pressure, PSI full, ms over each invocation\n")
    print("| condition | min | max |")
    print("|---|---|---|")
    for c in CONDS:
        v = [mem[s] for s, _, cc, _ in inv if cc == c]
        print(f"| {c} | {min(v):.0f} | {max(v):.0f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
