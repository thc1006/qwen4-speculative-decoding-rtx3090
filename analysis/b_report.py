"""Phase B's reading, as PREREGISTRATION.md fixes it.

    python3 analysis/b_report.py results/b_<stamp>

Ten conditions, K/V q8_0 or f16 at depth 0, 16384, 32768, 65536 and 131072,
six rounds in seeded random orders. An invocation counts when llama-bench
exited 0, wrote its two rows (pp512 and tg128 at that depth, each row's
fields matching the condition) and the sampler was running; the last counted
attempt in a round is used. Every comparison is within a round and then over
rounds: the mean log ratio and its t-interval. If any comparison has fewer
than four rounds holding both of its conditions, no verdict is computed.

- Retention: each depth against depth 0 of the same K/V type.
- K/V type: f16 against q8_0 at the same depth.
No verdict is given for a run the driver did not finish (RUN_COMPLETE), a dry
run, one with fewer than six rounds scheduled, a scheduled invocation that
never ran, a failed first attempt not run again, or an interrupted one.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a_report import t_quantile  # noqa: E402

DEPTHS = (0, 16384, 32768, 65536, 131072)
KVS = ("q8_0", "f16")
TESTS = ("tg128", "pp512")
ROUNDS = 6
MIN_ROUNDS = 4
COMMIT = "a274a3948"
P1 = {"q8_0": (0.40, 0.70), "f16": (0.75, 1.00)}   # tg128 retention at 131072, point estimate
EQ_BOUND = 0.01                                       # P3, tg128 at depth 0
WORTH_IT = 1.01                                       # the decision's lower bound


def name(d, kv):
    return f"d{d}_{kv}"


def row_problems(recs, d, kv):
    """Why a jsonl does not match its condition, or [] when it does."""
    out = []
    if len(recs) != 2:
        return [f"{len(recs)} rows"]
    for x in recs:
        want = {"n_depth": d, "type_k": kv, "type_v": kv, "n_threads": 8, "load_mode": "none",
                "lazy_mode": "off"}
        for k, v in want.items():
            if x.get(k) != v:
                out.append(f"{k} {x.get(k)!r}")
        if not str(x.get("build_commit", "")).startswith(COMMIT):
            out.append(f"build_commit {x.get('build_commit')!r}")
    tests = sorted((x.get("n_prompt"), x.get("n_gen")) for x in recs)
    if tests != [(0, 128), (512, 0)]:
        out.append(f"tests {tests}")
    return out


def load(run: Path):
    rows, notes, samples, windows = {}, [], {}, {}
    for r in csv.DictReader((run / "index.tsv").open(), delimiter="\t"):
        if not r.get("seq", "").isdigit():
            notes.append(f"interrupted: {r.get('round')}")
            continue
        tag = f"{int(r['seq']):03d}_r{r['round']}_p{r['pos']}_{r['name']}_a{r['attempt']}"
        d = int(r["name"].split("_")[0][1:])
        kv = r["name"].split("_", 1)[1]
        jl = run / f"{tag}.jsonl"
        try:
            recs = [json.loads(x) for x in jl.read_text().splitlines() if x.strip()] if jl.exists() else []
        except json.JSONDecodeError:
            recs = []
            notes.append(f"{tag}: its jsonl does not parse")
        bad = row_problems(recs, d, kv)
        if r["valid"] != "yes" or bad:
            notes.append(f"not counted: {tag} (rc {r['rc']}, sampler {r['tele_alive']}"
                         + (f"; {', '.join(bad)}" if bad else "") + ")")
            continue
        key = (int(r["round"]), r["name"])
        rows[key] = {("pp512" if x["n_prompt"] else "tg128"): x["avg_ts"] for x in recs}
        samples[key] = {("pp512" if x["n_prompt"] else "tg128"): x.get("samples_ts", []) for x in recs}
        windows[key] = (r["start"], r["end"], r.get("temp_start", ""))
    return rows, notes, samples, windows


def complete(run: Path) -> list[str]:
    why = []
    planned = [ln for ln in (run / "schedule.tsv").read_text().splitlines() if ln.strip()]
    if len(planned) != ROUNDS:
        why.append(f"schedule has {len(planned)} rounds, the registration {ROUNDS}")
    if not (run / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    attempts = {}
    for r in csv.DictReader((run / "index.tsv").open(), delimiter="\t"):
        if not r.get("seq", "").isdigit():
            why.append("index.tsv records an interrupted invocation")
            continue
        attempts.setdefault((int(r["round"]), r["name"]), []).append((r["attempt"], r["valid"]))
    missing = [(int(ln.split("\t")[0]), c) for ln in planned for c in ln.split("\t")[1].split()
               if not any(a == "1" for a, _ in attempts.get((int(ln.split("\t")[0]), c), []))]
    if missing:
        why.append(f"{len(missing)} scheduled invocations never ran")
    unretried = [k for k, v in attempts.items() if ("1", "no") in v and not any(a == "2" for a, _ in v)]
    if unretried:
        why.append(f"{len(unretried)} failed first attempts were not run again")
    if "dry: 1" in (run / "env.txt").read_text():
        why.append("a dry run")
    return why


def summary(logs, level):
    n = len(logs)
    m = st.mean(logs)
    se = st.stdev(logs) / math.sqrt(n)
    q = t_quantile(1 - (1 - level) / 2, n - 1)
    return math.exp(m), math.exp(m - q * se), math.exp(m + q * se)


def telemetry(run: Path, windows):
    """Per condition, over its counted invocations: median SM clock, temperature
    and power over the samples with the GPU at least half busy while llama-bench
    ran, and the temperature it started at."""
    env = (run / "env.txt").read_text()
    m = re.search(r"^date: \S+([+-]\d\d:\d\d)$", env, re.M)
    if not m:
        return {}
    tz = dt.datetime.strptime(m.group(1).replace(":", ""), "%z").tzinfo
    tele = []
    for f in sorted(run.glob("telemetry*.csv")):
        with f.open() as fh:
            rd = csv.reader(fh)
            head = [h.strip() for h in next(rd)]
            for r in rd:
                d = dict(zip(head, (x.strip() for x in r)))
                try:
                    t = dt.datetime.strptime(d["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
                    if float(d["utilization.gpu [%]"].split()[0]) < 50:
                        continue   # loading and the untimed fill are not what is described
                    tele.append((t, float(d["clocks.current.sm [MHz]"].split()[0]),
                                 float(d["temperature.gpu"]), float(d["power.draw [W]"].split()[0])))
                except (KeyError, ValueError, IndexError):
                    continue
    out = {}
    for (k, c), (a, b, t0) in windows.items():
        ta, tb = dt.datetime.fromisoformat(a).timestamp(), dt.datetime.fromisoformat(b).timestamp()
        inside = [x for x in tele if ta <= x[0] <= tb]
        if inside:
            out.setdefault(c, []).append((st.median(x[1] for x in inside), st.median(x[2] for x in inside),
                                          st.median(x[3] for x in inside), t0))
    return out


RESULT: dict = {}   # what main() computed, for the README's figure


def main(run: Path) -> int:
    RESULT.clear()
    if not (run / "index.tsv").exists():
        print(f"# Phase B, {run.name}: no index.tsv\n\nNo verdicts: the run did not start.")
        return 1
    rows, notes, samples, windows = load(run)
    rounds = sorted({k for k, _ in rows})
    print(f"# Phase B, {run.name}: {len(rows)} counted condition-rounds")
    for n in notes:
        print(f"- {n}")

    print("\n## Rates, mean over rounds (tok/s), and the median repetition (described)")
    print("| K/V | depth | rounds | tg128 | pp512 | pp512, median repetition |")
    print("|---|---|---|---|---|---|")
    for kv in KVS:
        for d in DEPTHS:
            got = [k for k in rounds if (k, name(d, kv)) in rows]
            if got:
                med = st.mean(st.median(samples[(k, name(d, kv))]["pp512"]) for k in got)
                print(f"| {kv} | {d} | {len(got)} | {st.mean(rows[(k, name(d, kv))]['tg128'] for k in got):.2f} | "
                      f"{st.mean(rows[(k, name(d, kv))]['pp512'] for k in got):.2f} | {med:.2f} |")

    res, short = {}, []

    def compare(num, den, t, levels):
        logs = [math.log(rows[(k, num)][t] / rows[(k, den)][t]) for k in rounds
                if (k, num) in rows and (k, den) in rows]
        if len(logs) < MIN_ROUNDS:
            short.append(f"{num}/{den} {t} on {len(logs)} rounds")
            return None
        return [len(logs)] + [summary(logs, lv) for lv in levels]

    print("\n## Retention against depth 0 of the same K/V type, 95 % interval over rounds")
    print("| K/V | depth | test | rounds | ratio | 95 % interval |")
    print("|---|---|---|---|---|---|")
    for kv in KVS:
        for d in DEPTHS[1:]:
            for t in TESTS:
                x = compare(name(d, kv), name(0, kv), t, (0.95,))
                if x is None:
                    print(f"| {kv} | {d} | {t} | too few | | |")
                    continue
                n, (m, lo, hi) = x
                res[("ret", kv, d, t)] = (m, lo, hi)
                print(f"| {kv} | {d} | {t} | {n} | {m:.4f} | {lo:.4f} to {hi:.4f} |")

    print("\n## f16 against q8_0 at the same depth")
    print("| depth | test | rounds | ratio | 90 % interval | 95 % interval | 98.75 % interval |")
    print("|---|---|---|---|---|---|---|")
    for d in DEPTHS:
        for t in TESTS:
            x = compare(name(d, "f16"), name(d, "q8_0"), t, (0.90, 0.95, 1 - 0.05 / 4))
            if x is None:
                print(f"| {d} | {t} | too few | | | | |")
                continue
            n, (m, elo, ehi), (_, lo, hi), (_, blo, bhi) = x
            res[("kv", d, t)] = {"m": m, "elo": elo, "ehi": ehi, "blo": blo, "bhi": bhi}
            print(f"| {d} | {t} | {n} | {m:.4f} | {elo:.4f} to {ehi:.4f} | {lo:.4f} to {hi:.4f} | "
                  f"{blo:.4f} to {bhi:.4f} |")

    tele = telemetry(run, windows)
    if tele:
        print("\n## While llama-bench ran (described): medians per invocation, averaged per condition")
        print("| K/V | depth | SM MHz | GPU °C | W | GPU °C at start |")
        print("|---|---|---|---|---|---|")
        for kv in KVS:
            for d in DEPTHS:
                v = tele.get(name(d, kv), [])
                if v:
                    t0 = []
                    for x in v:
                        try:
                            t0.append(float(x[3]))
                        except ValueError:
                            pass
                    print(f"| {kv} | {d} | {st.mean(x[0] for x in v):.0f} | {st.mean(x[1] for x in v):.1f} | "
                          f"{st.mean(x[2] for x in v):.0f} | {f'{st.mean(t0):.1f}' if t0 else '-'} |")

    RESULT.update({"res": res, "rates": {(kv, d): {t: st.mean(rows[(k, name(d, kv))][t] for k in rounds
                                                              if (k, name(d, kv)) in rows) for t in TESTS}
                                         for kv in KVS for d in DEPTHS}})
    why = complete(run) + short
    if why:
        print("\nNo verdicts: " + "; ".join(why) + ".")
        print("Decision: later phases keep q8_0 K/V, as every phase so far.")
        return 1

    print("\n## Predictions")
    for kv in KVS:
        m = res[("ret", kv, 131072, "tg128")][0]
        lo, hi = P1[kv]
        print(f"- 1. {kv} tg128 retention at 131072, point estimate {m:.4f}, within {lo} to {hi}: "
              f"{'holds' if lo <= m <= hi else 'fails'}")
    lows = {d: res[("kv", d, "tg128")]["blo"] for d in DEPTHS[1:]}
    print(f"- 2. f16 faster than q8_0 in tg128 at every depth above 0 (98.75 % lower bounds "
          f"{', '.join(f'{d} {lo:.4f}' for d, lo in lows.items())}): "
          f"{'holds' if all(lo > 1 for lo in lows.values()) else 'fails'}")
    z = res[("kv", 0, "tg128")]
    eq = z["elo"] >= 1 - EQ_BOUND and z["ehi"] <= 1 + EQ_BOUND
    print(f"- 3. at depth 0, f16 within +/-1 % of q8_0 in tg128 (90 % interval {z['elo']:.4f} to "
          f"{z['ehi']:.4f}): {'holds' if eq else 'fails'}")
    seq = [1.0] + [res[("ret", "q8_0", d, "tg128")][0] for d in DEPTHS[1:]]
    print(f"- 4. q8_0 tg128 retention, point estimates, falls at each step ({', '.join(f'{x:.4f}' for x in seq[1:])}): "
          f"{'holds' if all(a > b for a, b in zip(seq, seq[1:])) else 'fails'}")

    print("\n## Decision fixed in the registration")
    ok = [d for d in DEPTHS[1:] if lows[d] > WORTH_IT]
    star = next((d for d in DEPTHS[1:] if all(lows[e] > WORTH_IT for e in DEPTHS[1:] if e >= d)), None)
    print(f"- f16 shown more than 1 % faster than q8_0 in tg128 at depths: {ok or 'none'}.")
    print("- Later phases without speculation whose requests reach a depth (longest prompt plus "
          "generation) of " + (f"{star} tokens or more use f16 K/V; below that, q8_0." if star
                               else "any size keep q8_0.")
          + " Phases with speculation decide their K/V type separately.")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
