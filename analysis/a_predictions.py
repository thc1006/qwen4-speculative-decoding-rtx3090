"""The arithmetic behind Phase A's predicted ranges (PREREGISTRATION.md, phase A).

    python3 analysis/a_predictions.py

A speculative step at draft depth N generates 1 + N * a(N) tokens, where a(N) is
the pooled acceptance, accepted over drafted (Leviathan et al., ICML 2023, for
the expectation; here a(N) is taken as given rather than derived from
per-position rates). It costs c(N) plain decode steps. The decode-rate ratio to
no speculation is then (1 + N * a(N)) / c(N).

Inputs, and where they come from:

- a(N) for N = 1, 2, 3: 0.89, 0.68 and 0.50, from "In our greedy tests,
  acceptance was about 89% at depth 1, 68% at depth 2 and 48-51% at depth 3"
  (https://unsloth.ai/docs/models/mtp, read 2026-12-05; the page does not say
  how acceptance is counted); for N = 4, 0.38, an extrapolation. Each is given
  +/-0.05.
- c(N) = k0 + k1 * N. On an RTX 4090 at llama.cpp b12973 (an ancestor of this
  build), Q4_K_M, thinking off, one stream (the page's runs used temperature
  0.7, per its step 10), the published warm decode rates (157.9 tok/s plain;
  177.7, 169.5, 166.9 at N = 1 to 3) with "draft acceptance" 0.77, 0.49, 0.43
  (https://computingforgeeks.com/run-qwen4-35b-a3b-locally/, updated
  2026-12-05) imply c of 1.57, 1.84 and 2.17, a least-squares 1.27 + 0.30 N
  (`implied_4090_costs` and `fit` below). The page's "mean accepted length"
  column, 1.77, 1.98, 2.30, matches 1 + N x acceptance to rounding, which is
  why acceptance is read as accepted over drafted. An RTX 3090 has less compute and a smaller L2, so the
  range runs from about the 4090's cost to higher: k0 from 1.25 to 1.45 and k1
  from 0.30 to 0.45, centre 1.33 and 0.37.

The range for each N takes the most and least favourable corners of those
inputs. It was written after the 2026-12-05 smoke test, whose two first
requests gave 1.232 at depth 1; that number is not an input here.
"""
from __future__ import annotations

A = {1: 0.89, 2: 0.68, 3: 0.50, 4: 0.38}
DA = 0.05
K0 = (1.25, 1.33, 1.45)
K1 = (0.30, 0.37, 0.45)


def ratio(n: int, a: float, k0: float, k1: float) -> float:
    return (1 + n * a) / (k0 + k1 * n)


def implied_4090_costs() -> list[float]:
    base = 157.9
    return [(1 + n * a) / (r / base) for n, r, a in ((1, 177.7, 0.77), (2, 169.5, 0.49), (3, 166.9, 0.43))]


def fit(ys: list[float]) -> tuple[float, float]:
    """Least-squares intercept and slope of ys against N = 1, 2, ..."""
    xs = list(range(1, len(ys) + 1))
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    k1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - k1 * mx, k1


if __name__ == "__main__":
    c = implied_4090_costs()
    k0, k1 = fit(c)
    print("implied RTX 4090 costs, N = 1 to 3: " + ", ".join(f"{x:.2f}" for x in c)
          + f"; least squares {k0:.2f} + {k1:.2f} N")
    print("| depth | a(N) | centre | low | high |")
    print("|---|---|---|---|---|")
    for n, a in A.items():
        lo = ratio(n, a - DA, K0[2], K1[2])
        mid = ratio(n, a, K0[1], K1[1])
        hi = ratio(n, a + DA, K0[0], K1[0])
        print(f"| {n} | {a:.2f} | {mid:.2f} | {lo:.2f} | {hi:.2f} |")
