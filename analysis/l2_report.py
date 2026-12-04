"""Phase L2's reading, as PREREGISTRATION.md fixes it.

    python3 analysis/l2_report.py results/l2_<stamp>

One row per invocation: pp512 and tg128 (llama-bench avg_ts), the process's
major faults (GNU time %F), the host's pgmajfault and workingset_refault_file
deltas, the memory-pressure stall time (PSI full total, microseconds), and how
much of each model file was in the page cache before and after. Then each
condition's summary and the verdicts. An invocation that did not exit 0 is
listed and kept out of the summaries.
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

CONDS = ("mmap_lzmoff", "mmap_lzmon", "read_lzmoff")


def kv_state(path: Path) -> dict:
    d = {}
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) == 2 and p[0] in ("pgmajfault", "pgfault", "pgpgin",
                                    "workingset_refault_file", "workingset_activate_file"):
            d[p[0]] = int(p[1])
        elif p[:2] == ["psi_memory", "full"]:
            d["psi_full_us"] = int(p[-1].split("=")[1])
        elif p and p[0] == "fincore" and len(p) == 4 and p[1].isdigit():
            d["res_" + ("m2" if "00002-of-00002" in p[3] else "m1")] = int(p[1])
        elif p and p[0] in ("MemAvailable:", "Cached:"):
            d[p[0][:-1]] = int(p[1])
    return d


def rows(run: Path):
    idx = [r for r in csv.DictReader((run / "index.tsv").open(), delimiter="\t")
           if r.get("seq", "").isdigit()]
    out, bad = [], []
    for r in idx:
        tag = f"{int(r['seq']):03d}_r{r['round']}_p{r['pos']}_{r['name']}"
        jl = run / f"{tag}.jsonl"
        recs = [json.loads(x) for x in jl.read_text().splitlines() if x.strip()] if jl.exists() else []
        if r["rc"] != "0" or len(recs) != 2:
            bad.append((tag, r["rc"], len(recs)))
            continue
        t = {("pp" if x["n_prompt"] else "tg"): x["avg_ts"] for x in recs}
        pre, post = kv_state(run / f"{tag}.pre"), kv_state(run / f"{tag}.post")
        el, maj, minr, rss = (run / f"{tag}.time").read_text().split()[-4:]
        out.append({
            "seq": int(r["seq"]), "round": int(r["round"]), "pos": int(r["pos"]),
            "cond": r["name"], "pp512": t["pp"], "tg128": t["tg"],
            "proc_majflt": int(maj), "proc_rss_kb": int(rss), "elapsed_s": float(el),
            "host_majflt": post["pgmajfault"] - pre["pgmajfault"],
            "refault": post["workingset_refault_file"] - pre["workingset_refault_file"],
            "psi_full_ms": (post["psi_full_us"] - pre["psi_full_us"]) / 1000,
            "m2_cached_pre_gb": pre.get("res_m2", 0) / 1e9,
            "m2_cached_post_gb": post.get("res_m2", 0) / 1e9,
        })
    return out, bad


def spread(xs):
    return 100 * (max(xs) / min(xs) - 1)


def main(run: Path) -> int:
    rs, bad = rows(run)
    print(f"# Phase L2, {run.name}: {len(rs)} invocations with data")
    for tag, rc, n in bad:
        print(f"FAILED {tag}: rc={rc}, rows={n}")
    print("\n| seq | round | pos | condition | pp512 | tg128 | proc major faults | host majflt | "
          "refault | PSI full ms | table cached GB pre / post |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        print(f"| {r['seq']} | {r['round']} | {r['pos']} | {r['cond']} | {r['pp512']:.2f} | "
              f"{r['tg128']:.2f} | {r['proc_majflt']} | {r['host_majflt']} | {r['refault']} | "
              f"{r['psi_full_ms']:.0f} | {r['m2_cached_pre_gb']:.2f} / {r['m2_cached_post_gb']:.2f} |")
    by = {c: [r for r in rs if r["cond"] == c] for c in CONDS}
    print("\n| condition | n | tg128 mean | tg128 min to max | spread % | pp512 mean | "
          "pp512 spread % | mean proc major faults |")
    print("|---|---|---|---|---|---|---|---|")
    S = {}
    for c in CONDS:
        g = by[c]
        if len(g) < 2:
            print(f"| {c} | {len(g)} | too few |")
            continue
        tg = [r["tg128"] for r in g]; pp = [r["pp512"] for r in g]
        S[c] = {"tg": st.mean(tg), "tg_spread": spread(tg), "pp_spread": spread(pp),
                "majflt": st.mean(r["proc_majflt"] for r in g), "g": g}
        print(f"| {c} | {len(g)} | {st.mean(tg):.2f} | {min(tg):.2f} to {max(tg):.2f} | "
              f"{spread(tg):.1f} | {st.mean(pp):.2f} | {spread(pp):.1f} | {S[c]['majflt']:.0f} |")
    if set(S) != set(CONDS):
        print("\nVerdicts not computed: a condition has fewer than two invocations.")
        return 1
    a, b, c = S["mmap_lzmoff"], S["mmap_lzmon"], S["read_lzmoff"]
    print("\n## Verdicts (point estimates decide)")
    v1 = a["tg_spread"] > 2 * b["tg_spread"] and a["tg_spread"] > 2 * c["tg_spread"]
    print(f"- P1, tg128 spread of mmap_lzmoff > 2 x each other: {a['tg_spread']:.1f} against "
          f"{b['tg_spread']:.1f} and {c['tg_spread']:.1f} -> {'holds' if v1 else 'fails'}")
    v2 = a["majflt"] > b["majflt"] and a["majflt"] > c["majflt"]
    print(f"- P2, mean process major faults highest for mmap_lzmoff: {a['majflt']:.0f} against "
          f"{b['majflt']:.0f} and {c['majflt']:.0f} -> {'holds' if v2 else 'fails'}")
    v3 = c["tg"] >= a["tg"]
    print(f"- P3, read_lzmoff tg128 >= mmap_lzmoff: {c['tg']:.2f} against {a['tg']:.2f} "
          f"-> {'holds' if v3 else 'fails'}")
    g = a["g"]
    xs = [r["proc_majflt"] for r in g]; ys = [r["tg128"] for r in g]
    rank = lambda v: [sorted(v).index(x) for x in v]
    rx, ry = rank(xs), rank(ys)
    n = len(g)
    rho = 1 - 6 * sum((p - q) ** 2 for p, q in zip(rx, ry)) / (n * (n * n - 1))
    print(f"- P4 (exploratory), Spearman rho of tg128 against process major faults within "
          f"mmap_lzmoff: {rho:.2f} (n {n}; ties ranked by first occurrence)")
    print("\n## Ratios of means (descriptive; this section was added after the run)")
    for num, den in (("read_lzmoff", "mmap_lzmoff"), ("read_lzmoff", "mmap_lzmon"),
                     ("mmap_lzmon", "mmap_lzmoff")):
        for test in ("tg128", "pp512"):
            r = st.mean(x[test] for x in S[num]["g"]) / st.mean(x[test] for x in S[den]["g"])
            print(f"- {num} / {den}, {test}: {r:.3f}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
