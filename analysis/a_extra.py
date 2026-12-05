"""Numbers the Phase A results and the clock-offset erratum quote that the
registered reading (a_report.py) does not print. Written after the run;
descriptive only.

    python3 analysis/a_extra.py results/a_<stamp>

- Request wall time per generated token against no speculation.
- The near-best comparison of depth 1 with depth 2 with each prompt left out in
  turn, and over the prompts that ran to 512 tokens in every request.
- Prompt mt85_writing: depth 1's ratio to no speculation and to depth 2, and
  its rank among the 40 prompts.
- Which prompt each aborted arm-run was answering, and in which arm.
- The clock offsets transported through the qwen3.8 repository's elasticities
  (its docs/RESOURCE_RESPONSE.md and analysis/phase_r2_elasticity.txt).
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_report as A  # noqa: E402


def main(run: Path) -> int:
    man, phase, cells, failures, notes, problems, xids = A.load(run)
    tags = [r["tag"] for r in next(iter(cells.values()))["rows"]]

    def row(rep, arm, t):
        return next(x for x in cells[(rep, arm)]["rows"] if x["tag"] == t)

    def lr(rep, arm, t):
        r = row(rep, arm, t)
        return math.log(r["predicted_n"] / r["predicted_ms"])

    def ref(rep, t):
        return st.mean(lr(rep, b, t) for b in A.BASES if (rep, b) in cells)

    print(f"# Phase A, further description, {run.name}")
    print("\n## Request wall time per generated token, against no speculation")
    for arm in A.MTP:
        vals = []
        for t in tags:
            per = [math.log(row(rep, arm, t)["wall_ms"] / row(rep, arm, t)["predicted_n"])
                   - st.mean(math.log(row(rep, b, t)["wall_ms"] / row(rep, b, t)["predicted_n"])
                             for b in A.BASES if (rep, b) in cells)
                   for rep in range(A.REPEATS) if (rep, arm) in cells
                   and any((rep, b) in cells for b in A.BASES)]
            vals.append(st.mean(per))
        r = math.exp(st.mean(vals))
        print(f"- {arm}: {r:.4f} (as speed, {1 / r:.3f})")

    def near(a, b, use):
        blocks = [rep for rep in range(A.REPEATS) if (rep, a) in cells and (rep, b) in cells]
        pp = [st.mean(lr(rep, a, t) - lr(rep, b, t) for rep in blocks) for t in use]
        pb = [st.mean(lr(rep, a, t) - lr(rep, b, t) for t in use) for rep in blocks]
        m, se, df = A.combined(pp, pb)
        _, hi = A.interval(m, se, df, 1 - 2 * A.ALPHA / 3)
        return math.exp(m), math.exp(hi)

    print("\n## Depth 1 against depth 2 (the near-best test; near unless the bound is below 0.98)")
    m, hi = near("spec-mtpe-n1", "spec-mtpe-n2", tags)
    print(f"- all 40 prompts: {m:.4f}, bound {hi:.4f}")
    flips = []
    for t in tags:
        m, hi = near("spec-mtpe-n1", "spec-mtpe-n2", [x for x in tags if x != t])
        if hi < 0.98:
            flips.append(f"{t} ({m:.4f}, bound {hi:.4f})")
    print(f"- prompts whose removal alone would show depth 1 more than 2 % slower: {flips or 'none'}")
    full = [t for t in tags if all(row(rep, a, t)["predicted_n"] == man["max_tokens"]
                                   for (rep, a) in cells)]
    m, hi = near("spec-mtpe-n1", "spec-mtpe-n2", full)
    print(f"- over the {len(full)} prompts that ran to {man['max_tokens']} tokens in every request: "
          f"{m:.4f}, bound {hi:.4f}")

    print("\n## Prompt mt85_writing")
    def per_prompt(a, b=None):
        out = {}
        for t in tags:
            blocks = [rep for rep in range(A.REPEATS) if (rep, a) in cells and
                      ((rep, b) in cells if b else any((rep, x) in cells for x in A.BASES))]
            out[t] = math.exp(st.mean(lr(rep, a, t) - (lr(rep, b, t) if b else ref(rep, t))
                                      for rep in blocks))
        return out
    for label, vals in (("depth 1 against no speculation", per_prompt("spec-mtpe-n1")),
                        ("depth 1 against depth 2", per_prompt("spec-mtpe-n1", "spec-mtpe-n2"))):
        order = sorted(tags, key=lambda t: -vals[t])
        print(f"- {label}: {vals['mt85_writing']:.4f}, rank {order.index('mt85_writing') + 1} of {len(tags)}")

    print("\n## Aborted arm-runs: the prompt each was answering")
    seen = {}
    for f in sorted(list((run / "sq1").glob("*__rep*.json")) + list(run.glob("retry_*/*__rep0.json"))):
        res = json.loads(f.read_text())
        if res.get("crashed"):
            where = f.parent.name if f.parent.name.startswith("retry_") else f"sq1 rep{res['repeat']}"
            seen.setdefault(res["crashed"]["tag"], []).append(f"{res['arm']} ({where})")
    for t, arms in sorted(seen.items(), key=lambda kv: -len(kv[1])):
        print(f"- {t}: {len(arms)}: {', '.join(arms)}")

    print("\n## Clock offsets transported through qwen3.8's elasticities (an estimate, another model)")
    sm = []
    tf = run / "telemetry.csv"
    with tf.open() as fh:
        rd = csv.reader(fh)
        head = [h.strip() for h in next(rd)]
        for r in rd:
            d = dict(zip(head, (x.strip() for x in r)))
            try:
                if float(d["utilization.gpu [%]"].split()[0]) >= 50:
                    sm.append(float(d["clocks.current.sm [MHz]"].split()[0]))
            except (KeyError, ValueError):
                pass
    sm_oc = st.median(sm)
    # the +100 offset raised the maximum graphics clock by 90 MHz (2,130 to 2,220)
    core = math.log(sm_oc / (sm_oc - 90))
    mem = math.log(9901 / 9501)   # memory clock under load with and without the +800 offset
    print(f"- SM clock under load (utilisation >= 50 %), median {sm_oc:.0f} MHz; at stock about "
          f"{sm_oc - 90:.0f}: log ratio {core:.4f}. Memory under load 9901 against 9501 MHz: {mem:.4f}")
    # qwen3.8, RESOURCE_RESPONSE.md (corrected) and phase_r2_elasticity.txt, 1200-1710 MHz SM
    e_base_mem, e_mtp_mem = (0.79, 0.81), (0.13, 0.18)
    e_base_sm, e_mtp_sm = (0.27, 0.30), (0.76, 0.83)
    mem_lo = -(e_base_mem[1] - e_mtp_mem[0]) * mem
    mem_hi = -(e_base_mem[0] - e_mtp_mem[1]) * mem
    core_lo = (e_mtp_sm[0] - e_base_sm[1]) * core
    core_hi = (e_mtp_sm[1] - e_base_sm[0]) * core
    print(f"- memory offset, speculative-to-plain ratio: {100 * (math.exp(mem_lo) - 1):+.1f} to "
          f"{100 * (math.exp(mem_hi) - 1):+.1f} %")
    print(f"- core offset: {100 * (math.exp(core_lo) - 1):+.1f} to {100 * (math.exp(core_hi) - 1):+.1f} %")
    print(f"- together: {100 * (math.exp(mem_lo + core_lo) - 1):+.1f} to "
          f"{100 * (math.exp(mem_hi + core_hi) - 1):+.1f} %")
    # between two speculative arms, as qwen3.8's n3 and n7 differ: the deeper arm
    # responds more to the SM clock; the memory term uses the two arms' central
    # values, which do not differ consistently across qwen3.8's intervals, so this
    # is an upper end
    d_arm = (0.805 - 0.759) * core + (0.175 - 0.14) * mem
    print(f"- the deeper of two speculative arms against the shallower, with qwen3.8's mtp-n7 and "
          f"mtp-n3 elasticities: {100 * (math.exp(d_arm) - 1):+.1f} %")
    acc = {1: 0.798, 2: 0.581, 3: 0.427, 4: 0.319}
    ratio = {1: 1.3058, 2: 1.3536, 3: 1.2520, 4: 1.1366}
    costs, slopes = [], []
    for shifts in __import__("itertools").product((0.97, 1.03), repeat=4):
        cost = {n: (1 + n * acc[n]) / (ratio[n] * s) for n, s in zip(acc, shifts)}
        xs = list(cost)
        mx, my = st.mean(xs), st.mean(cost.values())
        slopes.append(sum((x - mx) * (cost[x] - my) for x in xs) / sum((x - mx) ** 2 for x in xs))
        costs.append(cost[1])
    print(f"- prediction 7 with each depth's ratio moved 3 % either way, independently: depth-1 cost "
          f"{min(costs):.2f} to {max(costs):.2f}, slope {min(slopes):.3f} to {max(slopes):.3f}")
    print(f"- depths 1 and 2 are {100 * (ratio[2] / ratio[1] - 1):.1f} % apart, depths 1 and 3 "
          f"{100 * (ratio[1] / ratio[3] - 1):.1f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
