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

Each (kappa, shift) pair gives every arm's ratio to no speculation; the
script prints, for each comparison the registration predicts, the range of
that comparison over the six pairs. Fixed seed; 200,000 steps per arm.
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


def ratio(n, p_min, kappa, shift, cond, k0, d, v, rng) -> float:
    means = [cond[0]] if n == 1 else [cond[1 + min(j, 3)] for j in range(n)]
    ps = np.column_stack([rng.beta(m * kappa, (1 - m) * kappa, STEPS) for m in means])
    right = rng.random(ps.shape) < ps
    below = np.minimum(ps + shift, 1.0) < p_min
    drafted = np.where(below.any(1), below.argmax(1), n)
    passes = np.where(drafted < n, drafted + 1, n)
    lead = np.where((~right).any(1), (~right).argmax(1), n)
    accepted = np.minimum(lead, drafted)
    return float((accepted + 1).sum() / (k0 + d * passes + v * drafted).sum())


def main(argv: list[str]) -> int:
    p = Path(argv[0]) if argv else ROOT / SOURCE
    cond, k0, d, v = read_inputs(p.read_text(encoding="utf-8"))
    print(f"# Phase E predictions (model, not evidence)\n\ninput: {p.relative_to(ROOT) if p.is_absolute() and ROOT in p.parents else p}")
    print(f"conditional acceptance by position {cond[1:]} (depth 1: {cond[0]}), "
          f"k0 {k0}, drafting per pass {d}, verification per drafted token {v:.3f}\n")
    rng = np.random.default_rng(SEED)
    res = {}
    for kappa in KAPPAS:
        for shift in SHIFTS:
            res[kappa, shift] = {name(n, pm): ratio(n, pm, kappa, shift, cond, k0, d, v, rng) for n, pm in ARMS}
    print("| kappa | shift | " + " | ".join(name(n, pm) for n, pm in ARMS) + " |")
    print("|---|---|" + "---|" * len(ARMS))
    for (kappa, shift), r in res.items():
        print(f"| {kappa} | {shift} | " + " | ".join(f"{r[name(n, pm)]:.3f}" for n, pm in ARMS) + " |")
    comps = [(name(n, pm), "spec-mtpe-n1") for n, pm in ARMS if pm > 0]
    comps += [("spec-mtpe-n2-p30", "spec-mtpe-n2"), ("spec-mtpe-n2-p75", "spec-mtpe-n2"),
              ("spec-mtpe-n8-p30", "spec-mtpe-n4-p30"), ("spec-mtpe-n8-p75", "spec-mtpe-n4-p75")]
    print("\nRatios between arms, lowest and highest over the six (kappa, shift) pairs:")
    for a, b in comps:
        xs = [r[a] / r[b] for r in res.values()]
        print(f"- {a} / {b}: {min(xs):.3f} to {max(xs):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
