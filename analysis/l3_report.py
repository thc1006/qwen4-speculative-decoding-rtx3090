"""Phase L3's reading, as PREREGISTRATION.md fixes it.

    python3 analysis/l3_report.py results/l3_<stamp>

For each round and each condition X, the ratio X / N of llama-bench's avg_ts,
N being the same round's idle-cores invocation. Over the rounds: the mean log
ratio and its 90 % t-interval, which is the two one-sided tests at 5 % each.
A condition is equivalent to N when the whole interval lies within +/-2 %
(ratios 0.98 to 1.02). Also per invocation: steal time on the benchmark's vCPUs
0-7 (from /proc/stat) and whether the condition's load was still running when
the benchmark ended.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

# two-sided 90 % t quantiles, df 1..30
T90 = [6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812,
       1.796, 1.782, 1.771, 1.761, 1.753, 1.746, 1.740, 1.734, 1.729, 1.725,
       1.721, 1.717, 1.714, 1.711, 1.708, 1.706, 1.703, 1.701, 1.699, 1.697]
BOUND = 0.02
LOADED = ("N2", "C", "M", "R", "P", "T0", "TF")


def steal(path: Path) -> int:
    """Total steal ticks on vCPUs 0-7 (the eighth value of each cpuN line)."""
    total = 0
    for line in path.read_text().splitlines():
        p = line.split()
        if p and p[0] in {f"cpu{i}" for i in range(8)}:
            total += int(p[8])
    return total


def load(run: Path):
    rows, bad = [], []
    for r in csv.DictReader((run / "index.tsv").open(), delimiter="\t"):
        if not r.get("seq", "").isdigit():
            bad.append((r.get("round", "?"), r.get("seq"), 0))
            continue
        tag = f"{int(r['seq']):03d}_r{r['round']}_p{r['pos']}_{r['name']}"
        jl = run / f"{tag}.jsonl"
        recs = [json.loads(x) for x in jl.read_text().splitlines() if x.strip()] if jl.exists() else []
        if r["rc"] != "0" or len(recs) != 2:
            bad.append((tag, r["rc"], len(recs)))
            continue
        t = {("pp512" if x["n_prompt"] else "tg128"): x["avg_ts"] for x in recs}
        rows.append({"seq": int(r["seq"]), "round": int(r["round"]), "pos": int(r["pos"]),
                     "cond": r["name"], "alive": r["load_alive_at_end"], **t,
                     "steal": steal(run / f"{tag}.post") - steal(run / f"{tag}.pre")})
    return rows, bad


def interval(logs: list[float]):
    n = len(logs)
    m = st.mean(logs)
    h = T90[n - 2] * st.stdev(logs) / math.sqrt(n) if n >= 2 else float("inf")
    return math.exp(m), math.exp(m - h), math.exp(m + h)


def main(run: Path) -> int:
    rows, bad = load(run)
    print(f"# Phase L3, {run.name}: {len(rows)} invocations with data")
    for b in bad:
        print(f"FAILED or interrupted: {b}")
    print("\n| seq | round | pos | condition | pp512 | tg128 | load alive at end | steal ticks, vCPUs 0-7 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['seq']} | {r['round']} | {r['pos']} | {r['cond']} | {r['pp512']:.2f} | "
              f"{r['tg128']:.2f} | {r['alive']} | {r['steal']} |")
    by = {(r["round"], r["cond"]): r for r in rows}
    rounds = sorted({r["round"] for r in rows})
    res = {}
    print(f"\n## Ratio to N, by round; mean and 90 % interval (equivalent if within {1-BOUND:.2f} to {1+BOUND:.2f})")
    print("| condition | test | rounds | ratio | 90 % interval | equivalent | slower |")
    print("|---|---|---|---|---|---|---|")
    for c in LOADED:
        for test in ("tg128", "pp512"):
            logs = [math.log(by[(k, c)][test] / by[(k, "N")][test]) for k in rounds
                    if (k, c) in by and (k, "N") in by]
            if len(logs) < 2:
                print(f"| {c} | {test} | {len(logs)} | too few |")
                continue
            m, lo, hi = interval(logs)
            eq = lo >= 1 - BOUND and hi <= 1 + BOUND
            slower = hi < 1 - BOUND
            res[(c, test)] = (m, lo, hi, eq, slower)
            print(f"| {c} | {test} | {len(logs)} | {m:.4f} | {lo:.4f} to {hi:.4f} | "
                  f"{'yes' if eq else 'no'} | {'yes' if slower else 'no'} |")
    need = [(c, t) for c in ("N2", "C", "R", "P", "T0", "M") for t in ("tg128", "pp512")]
    if any(k not in res for k in need):
        print("\nVerdicts not computed: a condition has fewer than two rounds.")
        return 1
    print("\n## Verdicts")
    def v(name, ok):
        print(f"- {name} -> {'holds' if ok else 'fails'}")
    v("P1, N2 equivalent to N in tg128 and pp512", res[("N2", "tg128")][3] and res[("N2", "pp512")][3])
    v("P2, C equivalent to N in tg128 and pp512", res[("C", "tg128")][3] and res[("C", "pp512")][3])
    v("P3, M equivalent to N in tg128", res[("M", "tg128")][3])
    v("P4, R equivalent to N in tg128 and pp512", res[("R", "tg128")][3] and res[("R", "pp512")][3])
    p5 = res[("P", "tg128")][4] and res[("P", "pp512")][4]
    v("P5, P slower than 0.98 in tg128 and pp512 (the control that must detect)", p5)
    v("P6, T0 equivalent to N in tg128 and pp512", res[("T0", "tg128")][3] and res[("T0", "pp512")][3])
    if not p5:
        print("  P5 failed: the design could not detect interference, so no equivalence above is evidence.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
