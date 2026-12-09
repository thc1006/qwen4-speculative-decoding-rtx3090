"""Phase H described after its results: MTP's gain and depth 1 over depth 2,
by how far each response ran (PREREGISTRATION.md, "Phase H, described after
the results, 2026-12-09").

    python3 analysis/h_more.py results/h1_<stamp>

Over the counted requests of analysis/h_report.py's `table`:

- by arm, the requests that reached the 512-token cap, those of them with no
  answer text (an empty `content`: cut while thinking), and the mean tokens
  generated;
- by kind of prompt, the prompts at which every arm, no arm, or some arms
  reached the cap (every arm gives a prompt the same length in all six
  blocks, which the script checks, so a prompt's pairs fall in one class);
- each arm's decode rate (predicted_n / predicted_ms), median over the
  requests whose response length falls in each band;
- each MTP arm over its own build's baseline, and depth 1 over depth 2 on each
  build, as geometric means of per-request ratios over the request pairs (same
  block, same prompt) in which both responses reached 512 tokens, both stopped
  before it, or one of each, with the prompts behind the pairs and their mean
  length ratio, and each class's share of the summed log ratio over all pairs;
- the same ratios block by block, over all 100 prompts, beside the baseline's
  arithmetic mean rate.

The classes are chosen by response length, which speculation itself changes;
that is why Phase A's revision rejected the prompts that reach 512 tokens in
every request as its primary analysis, and Phase H registered them as
described, not judged.

Nothing here is judged: these are descriptions written after the run, and the
registered verdicts and decision stand as analysis/h_report.py gives them.
"""
from __future__ import annotations

import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import h_report as H  # noqa: E402

CAP = H.MAX_TOKENS
BANDS = ((1, 127), (128, 255), (256, 383), (384, 511), (512, 512))
CLASSES = ("both at 512", "one at 512", "both below 512")


def rate(row: dict) -> float:
    """Tokens a second while decoding."""
    return row["predicted_n"] / row["predicted_ms"] * 1000.0


def pair_class(x: dict, y: dict) -> str:
    a, b = x["predicted_n"] == CAP, y["predicted_n"] == CAP
    return CLASSES[0] if a and b else CLASSES[2] if not a and not b else CLASSES[1]


def gmean(vals: list[float]) -> float:
    return math.exp(st.mean(math.log(v) for v in vals))


def comparisons() -> list[tuple[str, str, str]]:
    """(label, numerator arm, denominator arm), in the report's order."""
    out = []
    for b in H.BUILDS:
        for arm in H.MTP[b]:
            out.append((f"{arm} over {H.BASE[b]}", arm, H.BASE[b]))
    for b in H.BUILDS:
        out.append((f"{H.MTP[b][0]} over {H.MTP[b][1]}", H.MTP[b][0], H.MTP[b][1]))
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: h_more.py RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    data = H.load(run_dir)
    tab = H.table(data["attempts"])
    rows = {k: a["row"] for k, a in tab.items()}
    blocks = sorted({k[1] for k in rows})
    tags = sorted({k[2] for k in rows})
    # what the description rests on: every request counted, none past the cap, no
    # prompt left out, and each arm's length for a prompt the same in every block
    if tags != sorted(data["order"]):
        raise SystemExit(f"{len(tags)} of the prompt file's {len(data['order'])} prompts have a counted request")
    if len(rows) != len(H.ARMS) * len(blocks) * len(tags) or len(blocks) != H.REPEATS:
        raise SystemExit(f"{len(rows)} counted requests: the description needs the complete square")
    if H.left_out(tab):
        raise SystemExit(f"prompts left out: {sorted(H.left_out(tab))}")
    if any(r["predicted_n"] > CAP for r in rows.values()):
        raise SystemExit(f"a response longer than {CAP} tokens")
    if any(len({rows[(a, b, t)]["predicted_n"] for b in blocks}) != 1 for a in H.ARMS for t in tags):
        raise SystemExit("an arm's response length for a prompt differs between blocks")
    kind = {t: data["meta"][t]["kind"] for t in tags}
    print(f"# Phase H, {run_dir.name}: described after the results\n")
    print(f"{len(rows)} counted requests, {len(tags)} prompts, {len(blocks)} blocks. Nothing here is judged.\n")

    print(f"## Responses at the {CAP}-token cap\n")
    print("| arm | requests | at the cap | at the cap with no answer text | mean tokens |")
    print("|---|---|---|---|---|")
    for arm in H.ARMS:
        xs = [r for k, r in rows.items() if k[0] == arm]
        capped = [r for r in xs if r["predicted_n"] == CAP]
        print(f"| {arm} | {len(xs)} | {len(capped)} | {sum(not r['content'].strip() for r in capped)} | "
              f"{st.mean(r['predicted_n'] for r in xs):.1f} |")

    print("\n## Prompts by kind and class (each prompt's length is the same in every block)\n")
    print("| kind | prompts | every arm at the cap | no arm at the cap | some arms |")
    print("|---|---|---|---|---|")
    for k in sorted(set(kind.values())):
        ts = [t for t in tags if kind[t] == k]
        at = [sum(rows[(a, blocks[0], t)]["predicted_n"] == CAP for a in H.ARMS) for t in ts]
        print(f"| {k} | {len(ts)} | {sum(n == len(H.ARMS) for n in at)} | {sum(n == 0 for n in at)} | "
              f"{sum(0 < n < len(H.ARMS) for n in at)} |")

    print("\n## Decode rate by response length (median tok/s; requests in brackets)\n")
    print("| arm | " + " | ".join(f"{lo} to {hi}" if lo != hi else f"{lo}" for lo, hi in BANDS) + " |")
    print("|---|" + "---|" * len(BANDS))
    for arm in H.ARMS:
        cells = []
        for lo, hi in BANDS:
            xs = [rate(r) for k, r in rows.items() if k[0] == arm and lo <= r["predicted_n"] <= hi]
            cells.append(f"{st.median(xs):.1f} ({len(xs)})" if xs else "-")
        print(f"| {arm} | " + " | ".join(cells) + " |")

    print("\n## Ratios by pair class (geometric mean of per-request ratios; pairs (prompts); mean length ratio)\n")
    print("| comparison | " + " | ".join(CLASSES) + " | all pairs | share of the summed log ratio, "
          + ", ".join(CLASSES) + " |")
    print("|---|" + "---|" * (len(CLASSES) + 2))
    for label, num, den in comparisons():
        groups = {c: [] for c in CLASSES}
        for (arm, blk, tag), x in rows.items():
            if arm != num or (den, blk, tag) not in rows:
                continue
            y = rows[(den, blk, tag)]
            groups[pair_class(x, y)].append((rate(x) / rate(y), x["predicted_n"] / y["predicted_n"]))
        everything = [v for g in groups.values() for v in g]
        cells = [f"{gmean([r for r, _ in g]):.4f}; {len(g)} ({len(g) // len(blocks)}); "
                 f"{st.mean(l for _, l in g):.3f}" if g else "-" for g in (groups[c] for c in CLASSES)]
        cells.append(f"{gmean([r for r, _ in everything]):.4f}; {len(everything)}")
        total = sum(math.log(r) for r, _ in everything)
        cells.append(", ".join(f"{100 * sum(math.log(r) for r, _ in groups[c]) / total:.0f} %" for c in CLASSES))
        print(f"| {label} | " + " | ".join(cells) + " |")

    print("\n## By block (ratios: geometric mean of per-request ratios over the block's prompts)\n")
    print(f"| block | {H.BASE[H.STOCK]} mean tok/s | " + " | ".join(label for label, _, _ in comparisons()) + " |")
    print("|---|---|" + "---|" * len(comparisons()))
    for blk in blocks:
        base = [rate(rows[(H.BASE[H.STOCK], blk, t)]) for t in tags if (H.BASE[H.STOCK], blk, t) in rows]
        cells = []
        for _, num, den in comparisons():
            rs = [rate(rows[(num, blk, t)]) / rate(rows[(den, blk, t)]) for t in tags
                  if (num, blk, t) in rows and (den, blk, t) in rows]
            cells.append(f"{gmean(rs):.4f}")
        print(f"| {blk} | {st.mean(base):.2f} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
