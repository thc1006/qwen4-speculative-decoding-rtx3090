"""Phase D's prediction for MTP depth 7, from Phase A's counted step cost.

    python3 analysis/d_predictions.py [path to a_more's output]

`analysis/a_more.py` fitted the step cost counted from Phase A's server logs,
in plain-token times per step, as k0 + k1 N over depths 1 to 4 (its line
"n / steps / ratio: k0 ..., k1 ...; ...; largest residual ..."), and measured
tokens per step at each depth. If the cost stays linear and acceptance adds
nothing past depth 3, depth N's ratio to no speculation is T / (k0 + k1 N),
with T the tokens per step.

The registered range for depth 7 takes T from 2.20 to 2.36 and the cost 0.05
either side of the line: low end T = 2.20 over the cost + 0.05, high end
T = 2.36 over the cost - 0.05, rounded to two decimals. Depth 8 verifies nine
tokens, past the width where the expert matmuls leave MMVQ, so its linear
value is printed for description only.

The input is read from `analysis/a_more_a_20261205_144004.md`, or from the
commit that added it when this tree does not hold it.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "analysis/a_more_a_20261205_144004.md"
SOURCE_COMMIT = "32e355b"          # Phase A, more description, recheck
T_RANGE = (2.20, 2.36)
COST_MARGIN = 0.05
DEPTHS = (7, 8)


def read_source(arg: str | None) -> tuple[str, str]:
    """(text, where it came from)."""
    p = Path(arg) if arg else ROOT / SOURCE
    if p.exists():
        return p.read_text(encoding="utf-8"), str(p)
    if arg:
        raise SystemExit(f"{arg} does not exist")
    got = subprocess.run(["git", "-C", str(ROOT), "show", f"{SOURCE_COMMIT}:{SOURCE}"],
                         capture_output=True, text=True)
    if got.returncode != 0:
        raise SystemExit(f"{SOURCE} is not in this tree and git cannot show it from "
                         f"{SOURCE_COMMIT}: {got.stderr.strip()}; give its path")
    return got.stdout, f"git show {SOURCE_COMMIT}:{SOURCE}"


def parse(text: str) -> dict:
    m = re.search(r"^- n / steps / ratio: k0 ([\d.]+), k1 ([\d.]+); at depth 1 [\d.]+; "
                  r"largest residual ([\d.]+)$", text, re.M)
    if not m:
        raise SystemExit("the source has no 'n / steps / ratio' least-squares line")
    head = "| arm | requests | steps | tokens per step, n / steps |"
    if head not in text:
        raise SystemExit("the source has no table of tokens per step")
    table = text[text.index(head):]
    tps = {}
    for d in (1, 2, 3, 4):
        r = re.search(rf"^\| spec-mtpe-n{d} \| \d+ \| \d+ \| ([\d.]+) \|", table, re.M)
        if not r:
            raise SystemExit(f"the source has no table row for depth {d}")
        tps[d] = float(r.group(1))
    return {"k0": float(m.group(1)), "k1": float(m.group(2)), "residual": float(m.group(3)), "tps": tps}


def ratio_range(k0: float, k1: float, n: int) -> tuple[float, float]:
    """The registered range: T 2.20 over cost + 0.05, T 2.36 over cost - 0.05."""
    c = k0 + k1 * n
    return T_RANGE[0] / (c + COST_MARGIN), T_RANGE[1] / (c - COST_MARGIN)


def main(argv: list[str]) -> int:
    text, where = read_source(argv[0] if argv else None)
    f = parse(text)
    k0, k1, res = f["k0"], f["k1"], f["residual"]
    t_hi = (f["tps"][3] + f["tps"][4]) / 2
    print(f"Source: {where}")
    print(f"Counted step cost, least squares over depths 1 to 4: k0 {k0:.3f}, k1 {k1:.3f}, "
          f"largest residual {res:.3f}")
    print("Tokens per step, n / steps: " + ", ".join(f"depth {d} {v:.4f}" for d, v in f["tps"].items())
          + f"; depths 3 and 4 average {t_hi:.4f}")
    print("\nLinear-model ratio T / (k0 + k1 N):")
    print("| depth | cost | at T = depths 3-4 average | at T 2.20, cost + 0.05 | at T 2.36, cost - 0.05 "
          "| range, two decimals |")
    print("|---|---|---|---|---|---|")
    for n in DEPTHS:
        c = k0 + k1 * n
        lo, hi = ratio_range(k0, k1, n)
        rng = f"{lo:.2f} to {hi:.2f}" if n == 7 else "described only"
        print(f"| {n} | {c:.3f} | {t_hi / c:.4f} | {lo:.4f} | {hi:.4f} | {rng} |")
    print(f"\nSensitivity of depth 7 to k0 and k1 each moved by the fit's largest residual ({res:.3f}), "
          f"and T over {T_RANGE[0]:.2f} to {T_RANGE[1]:.2f}:")
    print("| k0 | k1 | T 2.20 | T 2.28 | T 2.36 |")
    print("|---|---|---|---|---|")
    for dk0 in (-res, 0.0, res):
        for dk1 in (-res, 0.0, res):
            c = (k0 + dk0) + (k1 + dk1) * 7
            print(f"| {k0 + dk0:.3f} | {k1 + dk1:.3f} | " + " | ".join(f"{t / c:.4f}" for t in (2.20, 2.28, 2.36))
                  + " |")
    lo, hi = ratio_range(k0, k1, 7)
    print(f"\nPrediction 1's range for depth 7: {lo:.2f} to {hi:.2f}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
