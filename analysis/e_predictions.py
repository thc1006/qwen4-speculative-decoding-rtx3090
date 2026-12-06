"""Phase E's predictions, from a model built on Phase A's counted step cost and acceptance.

    python3 analysis/e_predictions.py [path to a_more's output]

A rough model, written before any Phase E data, to give the registered
predictions a derivation; it is not evidence. Its assumptions:

- At draft position j the head's top candidate has probability p_j, drawn from
  a Beta distribution whose mean is Phase A's acceptance at j given that
  position j - 1 was accepted (depth 4's bracketed shares in `a_more`'s
  section 2; depth 1's own share at depth 1). Positions past the fourth take
  the fourth's. kappa, the Beta's a + b, is not known; the model is run at
  0.6, 1 and 2.
- The drafter is calibrated: position j is accepted with probability p_j. The
  probability the drafter compares with p_min is the top candidate's share
  among its ten most likely tokens, which is at least p_j; the model is run
  with that share equal to p_j and with p_j + 0.1.
- The draft stops at the first position with p_j below p_min, after the head
  has run on it. A step costs, in plain-token times, k0 + d x passes + v x
  drafted, with k0 the intercept of `a_more`'s fit "n / steps / ratio", d the
  slope of "drafting alone" and v the first slope less d. A step yields one
  token more than it accepts.
- A step without a draft costs k0 + d, the fit extended to no drafted tokens,
  which Phase A did not measure; the script also prints every ratio with that
  step at 1.1 + d.
- The confidences at different positions are independent of each other and of
  whether earlier positions were right. Phase A's conditional acceptance falls
  with position (0.778, 0.473, 0.291, 0.201); one confidence shared by a
  step's positions would make it rise.

Each (kappa, shift) pair gives every arm's ratio to no speculation; the
script prints, for each comparison the registration predicts, the range of
that comparison over the six pairs, drafted tokens per step for each
truncated arm and how far its drafts that are not empty fall short of the
depth, the untruncated depths 1 to 4 for comparison with Phase A
(in sample: the inputs are Phase A's), and depth 2's ratio to depth 1 over a
range of p_min. Each setting has its own fixed seed; 200,000 steps per arm and setting.
The input is `analysis/a_more_a_20261205_144004.md`, or the path given.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "analysis/a_more_a_20261205_144004.md"
KAPPAS = (0.6, 1.0, 2.0)
SHIFTS = (0.0, 0.1)
STEPS = 200_000
SEED = 20261213
EMPTY_ALT = 1.1
SWEEP = (0.1, 0.2, 0.3, 0.4, 0.5, 0.75)
ARMS = [(1, 0.0), (2, 0.0), (2, 0.3), (4, 0.3), (8, 0.3), (2, 0.75), (4, 0.75), (8, 0.75)]


def name(n: int, p: float) -> str:
    return f"spec-mtpe-n{n}" + ("" if p == 0 else f"-p{round(p * 100)}")


def read_inputs(text: str) -> tuple[list[float], float, float, float]:
    """(conditional acceptance by position, k0, drafting slope, verification slope)."""
    d4 = re.search(r"^- spec-mtpe-n4: (.*)$", text, re.M)
    d1 = re.search(r"^- spec-mtpe-n1: [0-9.]+ \(([0-9.]+)\)", text, re.M)
    fit = re.search(r"^- n / steps / ratio: k0 ([0-9.]+), k1 ([0-9.]+);", text, re.M)
    dr = re.search(r"^- drafting alone: k0 [0-9.]+, k1 ([0-9.]+)", text, re.M)
    if not (d4 and d1 and fit and dr):
        raise SystemExit("the a_more output lacks a line this script reads")
    cond = [float(x) for x in re.findall(r"\(([0-9.]+)\)", d4.group(1))]
    if len(cond) != 4:
        raise SystemExit("depth 4's line does not give four positions")
    k0, k1, d = float(fit.group(1)), float(fit.group(2)), float(dr.group(1))
    return [float(d1.group(1))] + cond, k0, d, k1 - d


def ratio(n, p_min, kappa, shift, cond, k0, d, v, empty=None, per_step=False, gap=False):
    # each setting draws from its own seed, so the same setting gives the same
    # steps whatever else is computed and in whatever order
    rng = np.random.default_rng([SEED, n, round(p_min * 100), round(kappa * 10), round(shift * 10)])
    means = [cond[0]] if n == 1 else [cond[1 + min(j, 3)] for j in range(n)]
    ps = np.column_stack([rng.beta(m * kappa, (1 - m) * kappa, STEPS) for m in means])
    right = rng.random(ps.shape) < ps
    below = np.minimum(ps + shift, 1.0) < p_min
    drafted = np.where(below.any(1), below.argmax(1), n)
    passes = np.where(drafted < n, drafted + 1, n)
    lead = np.where((~right).any(1), (~right).argmax(1), n)
    accepted = np.minimum(lead, drafted)
    cost = k0 + d * passes + v * drafted
    if empty is not None:
        cost = np.where(drafted == 0, empty + d, cost)
    if per_step:
        return float(drafted.mean())
    if gap:
        return float(n - drafted[drafted > 0].mean())
    return float((accepted + 1).sum() / cost.sum())


def main(argv: list[str]) -> int:
    p = Path(argv[0]) if argv else ROOT / SOURCE
    cond, k0, d, v = read_inputs(p.read_text(encoding="utf-8"))
    print(f"# Phase E predictions (model, not evidence)\n\ninput: {p.relative_to(ROOT) if p.is_absolute() and ROOT in p.parents else p}")
    print(f"conditional acceptance by position {cond[1:]} (depth 1: {cond[0]}), "
          f"k0 {k0}, drafting per pass {d}, verification per drafted token {v:.3f}\n")
    res, alt, dps, gaps = {}, {}, {}, {}
    for kappa in KAPPAS:
        for shift in SHIFTS:
            res[kappa, shift] = {name(n, pm): ratio(n, pm, kappa, shift, cond, k0, d, v) for n, pm in ARMS}
            alt[kappa, shift] = {name(n, pm): ratio(n, pm, kappa, shift, cond, k0, d, v, empty=EMPTY_ALT)
                                 for n, pm in ARMS}
            dps[kappa, shift] = {name(n, pm): ratio(n, pm, kappa, shift, cond, k0, d, v, per_step=True)
                                 for n, pm in ARMS if pm > 0}
            gaps[kappa, shift] = {name(n, pm): ratio(n, pm, kappa, shift, cond, k0, d, v, gap=True)
                                  for n, pm in ARMS if pm > 0}
    print("| kappa | shift | " + " | ".join(name(n, pm) for n, pm in ARMS) + " |")
    print("|---|---|" + "---|" * len(ARMS))
    for (kappa, shift), r in res.items():
        print(f"| {kappa} | {shift} | " + " | ".join(f"{r[name(n, pm)]:.3f}" for n, pm in ARMS) + " |")
    comps = [(name(n, pm), "spec-mtpe-n1") for n, pm in ARMS if pm > 0]
    comps += [("spec-mtpe-n2", "spec-mtpe-n1"), ("spec-mtpe-n2-p30", "spec-mtpe-n2"), ("spec-mtpe-n2-p75", "spec-mtpe-n2"),
              ("spec-mtpe-n8-p30", "spec-mtpe-n4-p30"), ("spec-mtpe-n8-p75", "spec-mtpe-n4-p75")]
    print("\nRatios between arms, lowest and highest over the six (kappa, shift) pairs:")
    for a, b in comps:
        xs = [r[a] / r[b] for r in res.values()]
        ys = [r[a] / r[b] for r in alt.values()]
        print(f"- {a} / {b}: {min(xs):.3f} to {max(xs):.3f}; "
              f"with a step without a draft at {EMPTY_ALT} + d: {min(ys):.3f} to {max(ys):.3f}")
    print("\nDrafted tokens per step, lowest and highest over the six pairs:")
    for a in dps[KAPPAS[0], SHIFTS[0]]:
        xs = [r[a] for r in dps.values()]
        print(f"- {a}: {min(xs):.2f} to {max(xs):.2f}")
    print("\nDepth less the mean length of a draft that is not empty, lowest and highest over the six pairs:")
    for a in gaps[KAPPAS[0], SHIFTS[0]]:
        xs = [r[a] for r in gaps.values()]
        print(f"- {a}: {min(xs):.3f} to {max(xs):.3f}")
    un = [ratio(n, 0.0, 1.0, 0.0, cond, k0, d, v) for n in (1, 2, 3, 4)]
    print("\nUntruncated depths 1 to 4 (kappa 1; p_min 0 cuts nothing, so kappa and shift do not enter): "
          + ", ".join(f"{x:.3f}" for x in un))
    print("\nDepth 2 against depth 1 without truncation, by p_min, lowest and highest over the six pairs:")
    for pm in SWEEP:
        xs = [ratio(2, pm, kp, sh, cond, k0, d, v) / r["spec-mtpe-n1"]
              for (kp, sh), r in res.items()]
        print(f"- p_min {pm}: {min(xs):.3f} to {max(xs):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
