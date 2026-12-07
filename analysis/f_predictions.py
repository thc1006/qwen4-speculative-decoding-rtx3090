"""Phase F: predicted contrasts, derived from Phase E's step accounting.

    python3 analysis/f_predictions.py results/e1_<stamp>

A model, not evidence. Inputs, all from Phase E's logs via f_reuse.collect:
for spec-mtpe-n2 (n) and the truncated arm TRUNC, spec-mtpe-n2-p30 (p), the step s, tokens per step,
the rebuilt share f (target graph rebuilt rather than reused), the head
passes per step k (at depth 2, draft calls plus drafts generated), and the
excess e_on of p's rest over the line through spec-mtpe-n1's and
spec-mtpe-n2's rest. c = e_on / f is the extra time per rebuilt step.

Assumptions, each a choice the run can contradict:
1. c splits into B (llama rebuilds the graph: build, split, allocate), S (the
   CUDA backend compares the new graph's node properties with the last one
   under its key, ggml-cuda.cu:3136-3176) and R (what a changed graph costs
   the CUDA backend: the step runs eagerly, the next same-width step captures
   and updates the executables).
2. With graphs off (GGML_CUDA_DISABLE_GRAPHS=1) every pass runs eagerly. The
   eager penalty of a step's target pass plus the draft context's re-run is
   T(w) = T3 + (1 - eps) x slope x (3 - w): T3 at width 3, and eps says how
   the eager cost follows the width (1: as the graphs' cost does, the line's
   slope; 0: not at all, as when launches bound it). Each head pass gains
   D_h. The truncated arm loses S and R on its rebuilt steps and keeps B.
   Under the reading where the resets carry c, a rebuilt step's eager penalty
   is part of R, so T3 + (1 - eps) x slope x (3 - w_p) <= c - B - S.
3. With llama's graph reuse off (LLAMA_GRAPH_REUSE_DISABLE=1, graphs on)
   every step rebuilds: each step pays x = B + S, which the truncated arm
   already paid on its rebuilt share; a rebuild whose properties did not
   change does not reset the CUDA graph, so R is unchanged. The head's second
   pass at depth 2 rebuilds too, at (B + S) x 200 / 6864 (its graph's nodes
   against the target's); that falls in the drafting timer.
4. Tokens per step do not change with either switch (same kernels, greedy).
5. Rate ratios are pooled over steps; the registered estimator works per
   prompt and block, which this does not reproduce.

Registered contrasts (milliseconds a step, per prompt and block):
    z_G = e_on / 2 - e_off   e_off: p-g0's rest above the line through
                             n1-g0's and n2-g0's; in the model e_off = f B
    z_R = x - c_E / 2        x: n2-r0's rest less n2's; c_E this script's c
Described rate-ratio interactions:
    I_G = (p_g0 / n_g0) / (p / n),  I_R = (p_r0 / n_r0) / (p / n)
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

TRUNC = "spec-mtpe-n2-p30"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f_reuse  # noqa: E402

H_FRAC = 200 / 6864   # the head's graph against the target's, in nodes
EPS = (0.0, 0.5, 1.0)
DH = (0.02, 0.05, 0.15)


def model(n, p, c, slope, B, S, T3, Dh, eps):
    """(I_G, I_R, n_g0 / n as a rate, e_off, x) for one setting."""
    R = c - B - S
    assert R >= -1e-9
    f = 1 - p["reused"]
    s_n, s_p = n["step"], p["step"]
    k_n, k_p = n["calls"] + n["drafts"], p["calls"] + p["drafts"]
    Tp = T3 + (1 - eps) * slope * (n["w"] - p["w"])
    so_n = s_n + T3 + k_n * Dh
    so_p = s_p - f * (S + R) + Tp + k_p * Dh
    x, xh = B + S, (B + S) * H_FRAC
    sr_n = s_n + x + (k_n - n["calls"]) * xh
    sr_p = s_p + (1 - f) * x + (k_p - p["calls"]) * xh
    return ((s_p / so_p) * (so_n / s_n), (s_p / sr_p) * (sr_n / s_n), s_n / so_n, f * B, x)


def rng(vals, d=3):
    return f"{min(vals):.{d}f} to {max(vals):.{d}f}"


def main(argv: list[str]) -> int:
    repo, run_dir = Path(__file__).resolve().parents[1], Path(argv[0])
    out, plain, (icpt, slope) = f_reuse.collect(repo, run_dir)
    n, p, n1 = out["spec-mtpe-n2"], out[TRUNC], out["spec-mtpe-n1"]
    f = 1 - p["reused"]
    e_on = p["excess"]
    c = e_on / f
    gap = slope * (n["w"] - p["w"])
    print(f"# Phase F: predictions from {run_dir.name} (a model, not evidence)\n")
    print(f"spec-mtpe-n2: step {n['step']:.3f} ms, {n['tps']:.3f} tokens a step, head passes a step "
          f"{n['calls'] + n['drafts']:.3f}, target graph rebuilt on {1 - n['reused']:.3f} of steps")
    print(f"{TRUNC}: step {p['step']:.3f} ms, {p['tps']:.3f} tokens a step, head passes a step "
          f"{p['calls'] + p['drafts']:.3f}, rebuilt on {f:.3f} of steps, rest {e_on:.3f} ms above the line")
    print(f"c, the extra time per rebuilt step: {c:.3f} ms; half of it {c / 2:.3f} ms; half of e_on {e_on / 2:.3f} ms")
    print(f"the line's slope {slope:.3f} ms a width; between spec-mtpe-n2's width and {TRUNC}'s, {gap:.3f} ms\n")
    print(f"pooled step-rate ratio of {TRUNC} to spec-mtpe-n2 as run: "
          f"{(p['tps'] / p['step']) / (n['tps'] / n['step']):.4f}\n")

    def points(name, eps):
        if name == "R":
            for B, S, T3, Dh in itertools.product((0.25, 0.5, 1.0), (0.0, 0.5), (0.5, 1.0, 2.0, 3.0, 4.0), DH):
                if T3 + (1 - eps) * gap <= c - B - S + 1e-9:
                    yield B, S, T3, Dh
        elif name == "B":
            for S, T3, Dh in itertools.product((0.0, 0.5), (0.0, 2.0, 4.0, 8.0), DH):
                yield c - S, S, T3, Dh
        else:
            for B, T3, Dh in itertools.product((0.25, 0.5), (0.0, 2.0, 4.0, 8.0), DH):
                yield B, c - B, T3, Dh

    label = {"R": "R, the resets: B 0.25 to 1.0, S 0 to 0.5, T3 0.5 to 4 within c",
             "B": "B, llama's rebuild: S 0 to 0.5, R 0, T3 0 to 8",
             "S": "S, the comparison: B 0.25 to 0.5, R 0, T3 0 to 8"}
    print("| c carried by | e_off, ms | z_G, ms | x, ms | z_R, ms |")
    print("|---|---|---|---|---|")
    for name in ("R", "B", "S"):
        pts = [model(n, p, c, slope, *pt, eps) for eps in EPS for pt in points(name, eps)]
        eo = [q[3] for q in pts]
        xs = [q[4] for q in pts]
        print(f"| {label[name]} | {rng(eo)} | {rng([e_on / 2 - v for v in eo])} | {rng(xs)} | "
              f"{rng([v - c / 2 for v in xs])} |")

    print("\nDescribed rate-ratio interactions, by eps (how the eager cost follows the width):\n")
    print("| c carried by | eps | I_G | I_R | spec-mtpe-n2-g0 against spec-mtpe-n2 (rate) |")
    print("|---|---|---|---|---|")
    for name in ("R", "B", "S"):
        for eps in EPS:
            pts = [model(n, p, c, slope, *pt, eps) for pt in points(name, eps)]
            print(f"| {name} | {eps} | {rng([q[0] for q in pts])} | {rng([q[1] for q in pts])} | "
                  f"{rng([q[2] for q in pts])} |")

    k_n = n["calls"] + n["drafts"]
    worst = n["step"] / (n["step"] + c + k_n * max(DH))
    print(f"\nIf every rebuilt step runs eagerly, T3 is at most c, so spec-mtpe-n2 with graphs off runs at no "
          f"less than {worst:.3f} of its rate with graphs on (head penalty {max(DH)} ms a pass).")

    print("\nDescribed, not registered: pooled step rates with the rest set on the line (excess removed):\n")
    print("| arm | as run, against spec-mtpe-n1 | excess removed, against spec-mtpe-n1 | against spec-mtpe-n2 |")
    print("|---|---|---|---|")
    r1 = n1["tps"] / n1["step"]
    r2 = n["tps"] / n["step"]
    for arm in ("spec-mtpe-n2-p30", "spec-mtpe-n2-p75"):
        o = out[arm]
        ra = o["tps"] / o["step"]
        rf = o["tps"] / (o["step"] - o["excess"])
        print(f"| {arm} | {ra / r1:.4f} | {rf / r1:.4f} | {rf / r2:.4f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
