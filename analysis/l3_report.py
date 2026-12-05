"""Phase L3's reading, as PREREGISTRATION.md fixes it (L3 as revised before its run).

    python3 analysis/l3_report.py results/l3_<stamp>

An invocation counts when index.tsv marks it valid (exit 0, its load running at
the end, the sampler running unless the condition stops it, llama-bench's two
rows written, and vCPUs 8-10 within the condition's busy limits). No verdict
is given unless the driver wrote RUN_COMPLETE and every scheduled condition has
a first attempt in every round. For each condition and round the
last valid attempt is used. The reference in each round is the geometric mean
of N and N2, or the one of them that is valid; a round with neither is void.

Over the rounds: the mean log ratio to the reference and its 90 % t-interval,
which is the two one-sided tests at 5 % each. Equivalent: the interval lies
within the test's bound, 0.99 to 1.01 for tg128 and 0.98 to 1.02 for pp512.
Slower: the interval's upper end is below the lower bound.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

T90 = [6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812,
       1.796, 1.782, 1.771, 1.761, 1.753, 1.746, 1.740, 1.734, 1.729, 1.725,
       1.721, 1.717, 1.714, 1.711, 1.708, 1.706, 1.703, 1.701, 1.699, 1.697]
BOUND = {"tg128": 0.01, "pp512": 0.02}
TESTS = ("tg128", "pp512")


def steal(path: Path) -> int:
    total = 0
    for line in path.read_text().splitlines():
        p = line.split()
        if p and p[0] in {f"cpu{i}" for i in range(8)}:
            total += int(p[8])
    return total


def psi_total(path: Path, kind: str) -> int:
    """`some` stall total for CPU (full is not defined for cpu at the system level),
    `full` for memory, in microseconds."""
    want = "some" if kind == "cpu" else "full"
    for line in path.read_text().splitlines():
        p = line.split()
        if p[:2] == [f"psi_{kind}", want]:
            return int(p[-1].split("=")[1])
    return 0


def complete(run: Path, rows) -> list[str]:
    """Reasons the run cannot be judged; empty when it can."""
    why = []
    planned = [l for l in (run / "schedule.tsv").read_text().splitlines() if l.strip()]
    if len(planned) != 10:
        why.append(f"schedule has {len(planned)} rounds, the registration 10")
    if not (run / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    firsts = {(r["round"], r["cond"]) for r in rows if r["attempt"] == 1}
    missing = [(int(l.split("\t")[0]), c) for l in planned for c in l.split("\t")[1].split()
               if (int(l.split("\t")[0]), c) not in firsts]
    if missing:
        why.append(f"{len(missing)} scheduled invocations never ran, e.g. {missing[:3]}")
    if any(not l.split("\t")[0].isdigit() for l in (run / "index.tsv").read_text().splitlines()[1:] if l.strip()):
        why.append("index.tsv records an interrupted invocation")
    if "dry: 1" in (run / "env.txt").read_text():
        why.append("a dry run")
    return why


def load(run: Path):
    rows, notes = [], []
    for r in csv.DictReader((run / "index.tsv").open(), delimiter="\t"):
        if not r.get("seq", "").isdigit():
            notes.append(f"interrupted: {r.get('round')}")
            continue
        tag = f"{int(r['seq']):03d}_r{r['round']}_p{r['pos']}_{r['name']}_a{r['attempt']}"
        jl = run / f"{tag}.jsonl"
        recs = [json.loads(x) for x in jl.read_text().splitlines() if x.strip()] if jl.exists() else []
        t = {("pp512" if x["n_prompt"] else "tg128"): x["avg_ts"] for x in recs}
        valid = r["valid"] == "yes" and len(t) == 2
        if not valid:
            notes.append(f"not counted: {tag} (rc {r['rc']}, load {r['load_alive']}, "
                         f"sampler {r['tele_alive']}, busy 8-10 {r['busy_8_10']}, rows {len(recs)})")
        rows.append({"seq": int(r["seq"]), "round": int(r["round"]), "cond": r["name"],
                     "attempt": int(r["attempt"]), "valid": valid, "busy": r["busy_8_10"],
                     "steal": steal(run / f"{tag}.post") - steal(run / f"{tag}.pre"),
                     "psi_cpu_some_ms": (psi_total(run / f"{tag}.post", "cpu") - psi_total(run / f"{tag}.pre", "cpu")) / 1000,
                     **t})
    return rows, notes


def interval(logs):
    n = len(logs)
    m = st.mean(logs)
    h = T90[n - 2] * st.stdev(logs) / math.sqrt(n)
    return m, m - h, m + h


def ratio_table(rows):
    """Each condition's ratio to the round's reference, as the registration reads it.

    Returns the void rounds and, per (condition, test) with at least two rounds,
    the mean ratio, its 90 % interval, the verdicts and the log ratios; a key with
    fewer rounds maps to the count alone. analysis/plot.py draws from this too.
    """
    use = {}
    for r in sorted((r for r in rows if r["valid"]), key=lambda r: r["seq"]):
        use[(r["round"], r["cond"])] = r          # last valid attempt wins
    rounds = sorted({r["round"] for r in rows})
    ref, void = {}, []
    for k in rounds:
        have = [use[(k, c)] for c in ("N", "N2") if (k, c) in use]
        if not have:
            void.append(k)
            continue
        ref[k] = {t: math.exp(st.mean(math.log(h[t]) for h in have)) for t in TESTS}
    out = {}
    for c in ("N2", "C", "M", "R", "P", "W", "T0"):
        for t in TESTS:
            if c == "N2":   # the noise floor: N2 against N directly
                logs = [math.log(use[(k, "N2")][t] / use[(k, "N")][t]) for k in rounds
                        if (k, "N2") in use and (k, "N") in use]
            else:
                logs = [math.log(use[(k, c)][t] / ref[k][t]) for k in rounds if (k, c) in use and k in ref]
            if len(logs) < 2:
                out[(c, t)] = {"n": len(logs)}
                continue
            m, lo, hi = interval(logs)
            b = BOUND[t]
            out[(c, t)] = {"ratio": math.exp(m), "lo": math.exp(lo), "hi": math.exp(hi),
                           "eq": math.exp(lo) >= 1 - b and math.exp(hi) <= 1 + b,
                           "slower": math.exp(hi) < 1 - b, "sd": st.stdev(logs),
                           "n": len(logs), "logs": logs}
    return void, out


def main(run: Path) -> int:
    rows, notes = load(run)
    print(f"# Phase L3, {run.name}: {len(rows)} invocations, {sum(r['valid'] for r in rows)} counted")
    incomplete = complete(run, rows)
    for n in notes:
        print(f"- {n}")
    print("\n| seq | round | condition | attempt | counted | busy 8-10 | steal, vCPUs 0-7 | CPU pressure ms | pp512 | tg128 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['seq']} | {r['round']} | {r['cond']} | {r['attempt']} | {'yes' if r['valid'] else 'no'} | "
              f"{r['busy']} | {r['steal']} | {r['psi_cpu_some_ms']:.0f} | {r.get('pp512', float('nan')):.2f} | "
              f"{r.get('tg128', float('nan')):.2f} |")
    void, table = ratio_table(rows)
    if void:
        print(f"\nVoid rounds (neither N nor N2 counted): {void}")
    res = {}
    print("\n## Ratio to the round's reference; mean and 90 % interval")
    print("| condition | test | rounds | ratio | 90 % interval | bound | equivalent | slower | SD of log ratio |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in ("N2", "C", "M", "R", "P", "W", "T0"):
        for t in TESTS:
            x = table[(c, t)]
            if "ratio" not in x:
                print(f"| {c} | {t} | {x['n']} | too few |")
                continue
            res[(c, t)] = x
            print(f"| {c} | {t} | {x['n']} | {x['ratio']:.4f} | {x['lo']:.4f} to {x['hi']:.4f} | "
                  f"+/-{BOUND[t]:.0%} | {'yes' if x['eq'] else 'no'} | {'yes' if x['slower'] else 'no'} | {x['sd']:.4f} |")
    if incomplete:
        print("\nNo verdicts: " + "; ".join(incomplete) + ".")
        return 1
    need = [(c, t) for c in ("N2", "C", "R", "P", "T0") for t in TESTS] + [("M", "tg128")]
    if any(k not in res for k in need):
        print("\nNo verdicts: a condition the decision needs has fewer than two rounds.")
        return 1
    print("\n## Verdicts")
    sanity = res[("P", "tg128")]["slower"] and res[("P", "pp512")]["slower"]
    def eq(c):
        return all(res[(c, t)]["eq"] for t in TESTS)
    lines = [
        ("P1, N2 equivalent to N in both tests", eq("N2")),
        ("P2, C equivalent in both", eq("C")),
        ("P3, M equivalent in tg128", res[("M", "tg128")]["eq"]),
        ("P4, R equivalent in both", eq("R")),
        ("P5, P slower in both (sanity check)", sanity),
        ("P7, T0 equivalent in both", eq("T0")),
    ]
    for name, ok in lines:
        print(f"- {name} -> {'holds' if ok else 'fails'}")
    for t in TESTS:
        w = res.get(("W", t))
        print(f"- P6 (exploratory), W's interval excludes 1 in {t}: "
              + ("too few rounds" if w is None else str(w["hi"] < 1 or w["lo"] > 1)))
    print("- Described, not judged: SD of log ratios, R against N2 (whose ratio is to N alone, so its "
          "variance is about 4/3 of R's under no effect): "
          + ", ".join(f"{t} {res[('R', t)]['sd']:.4f} vs {res[('N2', t)]['sd']:.4f}" for t in TESTS))
    m_pp = res.get(("M", "pp512"))
    print("- M in pp512 (exploratory): " + ("too few rounds" if m_pp is None else
          f"{m_pp['lo']:.4f} to {m_pp['hi']:.4f}, equivalent within +/-2 %: {'yes' if m_pp['eq'] else 'no'}"))
    print("\n## Decision fixed in the registration")
    if not sanity or not eq("N2"):
        print("- " + ("P5 failed: the design did not detect even direct contention" if not sanity else
                      "P1 failed: the noise floor is wider than the bounds")
              + "; no equivalence above is evidence. No other work runs during later measurements.")
    else:
        light = eq("C") and eq("R")
        heavy = light and m_pp is not None and m_pp["eq"] and res[("M", "tg128")]["eq"]
        print(f"- Other work on vCPUs 8-10 during measurements (needs P2 and P4): {'allowed' if light else 'not allowed'}.")
        print(f"- Builds during measurements (need P2, P4, and M equivalent in both tests): {'allowed' if heavy else 'not allowed'}.")
        print(f"- The 1 s sampler: {'no effect outside the bounds' if eq('T0') else 'not shown equivalent; later phases keep it and say so'}.")
    print("- Agents: never during measurements, whatever the above.")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
