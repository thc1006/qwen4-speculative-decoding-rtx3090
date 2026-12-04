"""Phase L1's reading, as PREREGISTRATION.md fixes it.

    python3 analysis/l1_report.py results/l1_<stamp>

The unit is one llama-bench invocation's mean over its repetitions (`avg_ts`).
A condition's figure is the mean over its invocations with a 95 % t-interval
over invocations. Ratios are to the block's reference level; for the engram and
power blocks the ratio's interval comes from invocations paired within a round.
An invocation that did not exit 0, or wrote no rows, is listed, never dropped.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

# two-sided 95 % t quantiles, df 1..30
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
       2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
       2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def ci(xs: list[float]) -> tuple[float, float, float] | None:
    """mean, low, high; None for fewer than two values."""
    if len(xs) < 2:
        return None
    m = st.mean(xs)
    h = T95[len(xs) - 2] * st.stdev(xs) / math.sqrt(len(xs))
    return m, m - h, m + h


def load(run: Path):
    rows = list(csv.DictReader((run / "index.tsv").open(), delimiter="\t"))
    rows = [r for r in rows if r.get("seq", "").isdigit()]
    out, failed = [], []
    for r in rows:
        tag = f"{int(r['seq']):03d}_{r['block']}_r{r['round']}_{r['name']}"
        f = run / f"{tag}.jsonl"
        recs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
        if r["rc"] != "0" or not recs:
            failed.append((tag, r["rc"], len(recs)))
            continue
        for x in recs:
            test = f"pp{x['n_prompt']}" if x["n_prompt"] else f"tg{x['n_gen']}"
            out.append({"seq": int(r["seq"]), "block": r["block"], "round": int(r["round"]),
                        "name": r["name"], "test": test, "avg_ts": x["avg_ts"],
                        "stddev_ts": x["stddev_ts"], "samples_ts": x.get("samples_ts")})
    return out, failed


REFERENCE = {"engram": "ram", "power": "420W", "threads": "t12"}


def main(run: Path) -> int:
    rows, failed = load(run)
    print(f"# Phase L1, {run.name}: {len({r['seq'] for r in rows})} invocations with data")
    for tag, rc, n in failed:
        print(f"FAILED {tag}: rc={rc}, rows={n}")
    by = defaultdict(list)
    for r in rows:
        by[(r["block"], r["name"], r["test"])].append(r)
    for block in ("engram", "power", "threads", "depth"):
        names = sorted({k[1] for k in by if k[0] == block},
                       key=lambda n: min(r["seq"] for t in ("pp512", "tg128") for r in by.get((block, n, t), [])))
        if not names:
            continue
        print(f"\n## {block}")
        print("| condition | test | n | mean | 95 % CI | per-invocation |")
        print("|---|---|---|---|---|---|")
        for n in names:
            for test in ("pp512", "tg128"):
                xs = [r["avg_ts"] for r in sorted(by.get((block, n, test), []), key=lambda r: r["seq"])]
                c = ci(xs)
                cis = f"{c[1]:.2f} to {c[2]:.2f}" if c else "n/a"
                print(f"| {n} | {test} | {len(xs)} | {st.mean(xs):.2f} | {cis} | "
                      f"{', '.join(f'{x:.2f}' for x in xs)} |")
        ref = REFERENCE.get(block)
        if ref:
            print(f"\nRatios to {ref}, paired by round:")
            for n in names:
                if n == ref:
                    continue
                for test in ("pp512", "tg128"):
                    a = defaultdict(list); b = defaultdict(list)
                    for r in by.get((block, n, test), []):
                        a[r["round"]].append(r["avg_ts"])
                    for r in by.get((block, ref, test), []):
                        b[r["round"]].append(r["avg_ts"])
                    # engram rounds are single invocations in A B B A order; pair them by
                    # the ABBA quartet they belong to instead of by round number
                    if block == "engram":
                        qa = defaultdict(list); qb = defaultdict(list)
                        for rd, v in a.items():
                            qa[(rd - 1) // 4].extend(v)
                        for rd, v in b.items():
                            qb[(rd - 1) // 4].extend(v)
                        a, b = qa, qb
                    ratios = [st.mean(a[k]) / st.mean(b[k]) for k in sorted(a) if k in b]
                    c = ci(ratios)
                    cis = f"{c[1]:.3f} to {c[2]:.3f}" if c else "n/a"
                    print(f"- {n} / {ref}, {test}: {st.mean(ratios):.3f} ({cis}; pairs {len(ratios)})")
    dep = defaultdict(list)
    for (block, n, test), rs in by.items():
        if block == "depth":
            d, kv = n[1:].split("_", 1)   # "d0_q8_0": the K/V name has its own underscore
            dep[(kv, int(d), test)] = [r["avg_ts"] for r in rs]
    if dep:
        print("\nDepth, each K/V type against its own d 0 (ratio of means):")
        for kv in ("q8_0", "f16"):
            for test in ("pp512", "tg128"):
                base = dep.get((kv, 0, test))
                if not base:
                    continue
                cells = [f"d{d}: {st.mean(dep[(kv, d, test)]) / st.mean(base):.3f}"
                         for d in (16384, 32768, 65536, 131072) if dep.get((kv, d, test))]
                print(f"- {kv} {test}: " + ", ".join(cells))
    # Verdicts, by the rules in the addendum to L1 (pushed before the depth output
    # was read). Point estimates decide; the intervals above are context only.
    def m(block, name, test):
        return st.mean(r["avg_ts"] for r in by[(block, name, test)])
    print("\n## Verdicts, by the addendum's rules")
    six = [r["avg_ts"] for k in (("power", "420W"), ("threads", "t12"), ("depth", "d0_q8_0"))
           for r in by[(k[0], k[1], "tg128")]]
    p1 = st.mean(six)
    print(f"- P1, tg128 at this phase's default arguments (-lzm off) in [120, 145]: mean of {len(six)} = {p1:.2f} "
          f"-> {'holds' if 120 <= p1 <= 145 else 'fails'}")
    for test in ("tg128", "pp512"):
        xs = [r["avg_ts"] for k in (("power", "420W"), ("threads", "t12"), ("depth", "d0_q8_0"))
              for r in by[(k[0], k[1], test)]]
        print(f"  the same six, {test}: mean {st.mean(xs):.2f}, min {min(xs):.2f}, max {max(xs):.2f}, "
              f"max / min - 1 = {100 * (max(xs) / min(xs) - 1):.1f} %")
    # The prediction's first sentence: tg128 falls with depth for both K/V types.
    for kv in ("q8_0", "f16"):
        ratios = [(d, m("depth", f"d{d}_{kv}", "tg128") / m("depth", f"d0_{kv}", "tg128"))
                  for d in (16384, 32768, 65536, 131072)]
        falls = all(r < 1 for _, r in ratios)
        print(f"- P2, {kv} tg128 below its d0 value at every depth: "
              + ", ".join(f"d{d} {r:.3f}" for d, r in ratios)
              + f" -> {'holds' if falls else 'fails'}")
    for kv, lo, hi in (("q8_0", 0.35, 0.65), ("f16", 0.70, 0.95)):
        r = m("depth", f"d131072_{kv}", "tg128") / m("depth", f"d0_{kv}", "tg128")
        print(f"- P2, {kv} tg128 at d131072 / d0 in [{lo}, {hi}]: {r:.3f} "
              f"-> {'holds' if lo <= r <= hi else 'fails'}")
    rq = m("depth", "d131072_q8_0", "tg128") / m("depth", "d0_q8_0", "tg128")
    rf = m("depth", "d131072_f16", "tg128") / m("depth", "d0_f16", "tg128")
    print(f"- P2, q8_0 falls faster than f16: {rq:.3f} < {rf:.3f} -> {'holds' if rq < rf else 'fails'}")
    lazy = [st.mean(v) for v in [[r["avg_ts"] for r in by[("engram", "lazy", "tg128")] if (r["round"] - 1) // 4 == q] for q in (0, 1)]]
    ram = [st.mean(v) for v in [[r["avg_ts"] for r in by[("engram", "ram", "tg128")] if (r["round"] - 1) // 4 == q] for q in (0, 1)]]
    p3 = st.mean(a / b for a, b in zip(lazy, ram))
    print(f"- P3, lazy costs less than 5 % of tg128 (lazy / ram >= 0.95): {p3:.3f} "
          f"-> {'holds' if p3 >= 0.95 else 'fails'}")
    def paired(block, name, ref, test):
        a = {r["round"]: r["avg_ts"] for r in by[(block, name, test)]}
        b = {r["round"]: r["avg_ts"] for r in by[(block, ref, test)]}
        return st.mean(a[k] / b[k] for k in sorted(a) if k in b)
    tg = paired("power", "220W", "420W", "tg128")
    pp = paired("power", "220W", "420W", "pp512")
    print(f"- P4, 220 W keeps >= 80 % of tg128: {tg:.3f} -> {'holds' if tg >= 0.80 else 'fails'}")
    print(f"- P4, pp512 loses a larger fraction than tg128: {pp:.3f} < {tg:.3f} "
          f"-> {'holds' if pp < tg else 'fails'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
