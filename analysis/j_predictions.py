"""Phase J (MTP depth at long context on the #33778 build, each depth read
over the same number of generated tokens): planning figures and predictions.

    python3 analysis/j_predictions.py > analysis/j_predictions_output.md

Nothing here is measured. Every input is read from a file this repository
commits, and the script stops if a file lacks the line it reads or a run does
not have the shape the figures assume. Every output is a derivation under the
assumptions stated with it, not evidence.

Inputs:

- Phase G's run, results/g1_20261208_110258, read with analysis/g_report.py's
  loader (`load`, `table`); in a git work tree the script refuses the run's
  directory if it holds a file git does not track or a tracked file that was
  modified. Only its requests at 65,536 and 113,664 tokens are used.
- Phase G's last load pilot, results/pilot/gload_20261208_101610 (the peak
  memory of each arm at -c 114688), Phase H's load pilot,
  results/pilot/hload_20261209_015633 (the peaks of both builds at -c 16384),
  and Phase G's run telemetry (memory.used every second), for the memory
  margin.
- Phase H's report, analysis/h_report_h1_20261209_021336.md: the #33778
  effect at depths 1 and 2 with its interval and degrees of freedom.
- Phase G's registration: its hang limits (analysis/g_report.py's
  `registered_limits`), and Phase D's description of `ignore_eos`.
- Phase A's and A2's reports, for how far two sessions of one design moved
  (analysis/i_predictions.py's `a_sessions`).

Variance terms: for a contrast's per-(document, block) log ratios x = mu + a_p
+ b_b + e, the two-way mean squares give s2_doc, s2_block and s2_resid, as in
analysis/h_predictions.py, whose `plan`, `half_width`, `mde`,
`blocks_only_half_width` and `pct` are used here unchanged, with documents in
place of prompts.

Python 3 standard library only.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_predictions as GP  # noqa: E402
import g_report as G  # noqa: E402
import h_predictions as HP  # noqa: E402
import i_predictions as IP  # noqa: E402

RUN_G = "results/g1_20261208_110258"
PILOT_G = "results/pilot/gload_20261208_101610"
PILOT_H = "results/pilot/hload_20261209_015633"
H_REPORT = "analysis/h_report_h1_20261209_021336.md"
PREREG = "PREREGISTRATION.md"
MANIFEST = "bench/g_prompts_manifest_114688.json"

CTX = "114688"
TOP = G.TOPS[CTX]                         # 113,664
LEVELS = (G.MID, TOP)                     # 65,536 and 113,664
DOCS = G.DOCS                             # b1 c1 b2 c2 b3 c3 b4 c4
G_ARMS = G.ARMS                           # baseline, spec-mtpe-n1, spec-mtpe-n2
BASE = "baseline-pr33778"
N1, N2 = "spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778"
NOSTREAM = f"{N2}-nostream"
ARMS = (BASE, N1, N2, NOSTREAM)           # one 4 x 4 Williams square
OF_G = {BASE: "baseline", N1: "spec-mtpe-n1", N2: "spec-mtpe-n2", NOSTREAM: "spec-mtpe-n2"}
SEED = 20261218                           # its row order
CHOSEN_B = 4
MIN_BLOCKS = 3                            # of four, for a document kept in a comparison
B_G = G.REPEATS                           # Phase G's six blocks
GEN = G.MAX_TOKENS                        # 512
ALPHA = 0.05
KN_LEVEL = 0.90
PC_LEVEL = 1 - ALPHA / 4                  # two depths x two levels
CHOICE_ONE_SIDED = 1 - ALPHA              # Phase A's: the rule needs both levels (intersection-union)
CHOICE_TWO_SIDED = 1 - 2 * (1 - CHOICE_ONE_SIDED)
G_ONE_SIDED = 1 - ALPHA / 2               # Phase G's: Bonferroni over the two levels, not registered here
G_TWO_SIDED = 1 - 2 * (1 - G_ONE_SIDED)
Q3_LEVEL = 1 - ALPHA / 2                  # two depths
NEAR = 0.98
WORTH = 1.01
EQUIV = 0.01
MARGIN_MIB = GP.MARGIN_MIB                # 512
PILOT_REQUESTS = (("b1", G.MID), ("b1", TOP), ("c1", TOP), ("b1", G.MID))
# Phase G's three load pilots, one at each context it tried (its addenda)
PILOTS_G = {131072: "results/pilot/gload_20261208_074549", 122880: "results/pilot/gload_20261208_094721",
            114688: "results/pilot/gload_20261208_101610"}
# Phase J's memory fallback: the next lower context in Phase G's steps of 8,192 cells, its top level 1,024
# under it, and its manifest, built offline by bench/g_prompts.py from the archived sources
FALLBACK_CTX = 106496
FALLBACK_TOP = FALLBACK_CTX - 1024
FALLBACK_MANIFEST = "bench/g_prompts_manifest_106496.json"
END_GAP = 16                              # the sensitivity reading's window ends at k - 16
FAR = 0.75                                # a cell's k far below its median length, described
CS_SD = 0.01                              # an assumed cell-by-session spread, for the stress column
HANG_PIECES = GP.HANG_CHUNKS                # pieces of 150 to 340 tokens hung in the replay, with the offsets

untracked_or_modified = HP.untracked_or_modified


# ------------------------------------------------------------- reading ----
def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def grab(rel: str, pattern: str) -> re.Match:
    m = re.search(pattern, read(rel), re.M)
    if not m:
        raise SystemExit(f"{rel}: no line matches {pattern!r}")
    return m


def load_g1():
    """Phase G's counted requests at 65,536 and 113,664, {(arm, block, document,
    level): row}, after checking the shape the figures rest on."""
    for rel in (RUN_G, PILOT_G, PILOT_H):
        bad = untracked_or_modified(rel)
        if bad:
            raise SystemExit(f"{rel}: holds files git does not track or that were modified "
                             f"({len(bad)}, first {bad[0]}); the planning figures read tracked results only")
    data = G.load(ROOT / RUN_G)
    if data["ctx"] != CTX or data["top"] != TOP:
        raise SystemExit(f"{RUN_G}: ran at -c {data['ctx']}, not {CTX}")
    tab = G.table(data["attempts"])
    blocks = sorted({k[1] for k in tab})
    rows = {(a, b, p, lv): tab[(a, b, G.tag_of(p, lv))]["row"]
            for a in G_ARMS for b in blocks for p in DOCS for lv in LEVELS if (a, b, G.tag_of(p, lv)) in tab}
    if blocks != list(range(B_G)) or any((a, b, p, lv) not in rows
                                         for a in G_ARMS for b in blocks for p in DOCS for lv in LEVELS):
        raise SystemExit(f"{RUN_G}: the figures need every request at {G.MID:,} and {TOP:,} counted")
    out = {cell for cell in G.left_out(tab) if cell[1] in LEVELS}
    if out:
        raise SystemExit(f"{RUN_G}: (document, level) cells left out: {sorted(out)}")
    if any(len({rows[(a, b, p, lv)]["predicted_n"] for b in blocks}) != 1
           for a in G_ARMS for p in DOCS for lv in LEVELS):
        raise SystemExit(f"{RUN_G}: an arm's response length for a cell differs between blocks")
    return rows, blocks, data


def h_effects() -> dict:
    """{depth: (estimate, lower, upper, df)} of Phase H's #33778 effect, 97.5 %."""
    out = {}
    for n in (1, 2):
        m = grab(H_REPORT, rf"^\| effect \| depth {n} \| \d+ \| \d+ \| ([0-9.]+) \| ([0-9.]+) to ([0-9.]+) "
                           rf"\(97\.50 %\) \| ([0-9.]+) \|")
        out[n] = tuple(float(x) for x in m.groups())
    return out


def d2_ignore_eos() -> tuple[str, str, str, str]:
    """Phase D2's description of `ignore_eos` (PREREGISTRATION.md, Phase D results)."""
    pat = (r"The free-stop ratios were ([0-9.]+) to ([0-9.]+) % above the `ignore_eos` ones, and "
           r"(\d+) to (\d+) % of an `ignore_eos` arm's tokens")
    m = re.search(pat, " ".join(read(PREREG).split()))
    if not m:
        raise SystemExit(f"{PREREG}: no sentence matches {pat!r}")
    return m.groups()


def peaks(rel: str) -> dict:
    """{arm: peak MiB} from a load pilot's records (`load_pilot.peak_mib`)."""
    out = {}
    for f in sorted((ROOT / rel).glob("*/*__rep0.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        p = (r.get("load_pilot") or {}).get("peak_mib")
        if not isinstance(p, int):
            raise SystemExit(f"{rel}/{f.parent.name}/{f.name}: no load_pilot.peak_mib")
        out[r.get("arm") or f.name.split("__")[0]] = p
    if not out:
        raise SystemExit(f"{rel}: no load pilot records")
    return out


def telemetry_peak(rel: str) -> tuple[int, int]:
    """(largest memory.used in MiB, samples) in a run's telemetry.csv."""
    mx, n = 0, 0
    with (ROOT / rel / "telemetry.csv").open(encoding="utf-8") as f:
        r = csv.reader(f)
        head = [h.strip() for h in next(r)]
        i = head.index("memory.used [MiB]")
        for row in r:
            v = row[i].strip()
            if v.endswith(" MiB"):
                mx, n = max(mx, int(v[:-4])), n + 1
    if not n:
        raise SystemExit(f"{rel}/telemetry.csv: no memory.used samples")
    return mx, n


def cuda_total() -> int:
    return int(grab(GP.A_LOG, r"CUDA0   : NVIDIA GeForce RTX 3090 \((\d+) MiB").group(1))


def run_overhead(rows: dict, data: dict) -> tuple[float, float, int]:
    """(seconds an arm-run took beyond its requests, the square's span in seconds,
    arm-runs): from the first server's start to the square's completion, over
    every request of Phase G's run (all four levels)."""
    starts = [s["t_start_unix"] for r in data["records"].values() for s in r.get("servers") or []]
    done = json.loads(read(f"{RUN_G}/sq1/RUN_COMPLETE.json"))["completed_at"]
    end = dt.datetime.strptime(done, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    span = end - min(starts)
    tab = G.table(data["attempts"])
    wall = sum(a["row"]["wall_ms"] for a in tab.values()) / 1000
    runs = len({(k[0], k[1]) for k in tab})
    return (span - wall) / runs, span, runs


# ------------------------------------------------------------ variances ----
def components(x: dict, units, blocks) -> dict:
    """Two-way mean squares of x[(unit, block)] over units and blocks."""
    P, B = len(units), len(blocks)
    g = st.mean(x[(u, b)] for u in units for b in blocks)
    rm = {u: st.mean(x[(u, b)] for b in blocks) for u in units}
    cm = {b: st.mean(x[(u, b)] for u in units) for b in blocks}
    msp = B * sum((rm[u] - g) ** 2 for u in units) / (P - 1)
    msb = P * sum((cm[b] - g) ** 2 for b in blocks) / (B - 1)
    mse = sum((x[(u, b)] - rm[u] - cm[b] + g) ** 2 for u in units for b in blocks) / ((P - 1) * (B - 1))
    return {"P": P, "B": B, "m": g, "sp": (msp - mse) / B, "sb": (msb - mse) / P, "se": mse}


def contrast(rows, a: str, b: str, lv: int, blocks) -> dict:
    x = {(p, k): D.rate(rows[(a, k, p, lv)]) - D.rate(rows[(b, k, p, lv)]) for p in DOCS for k in blocks}
    return components(x, DOCS, blocks)


def session_plan(c: dict, P: int, b_j: int, b_g: int, paired: bool) -> tuple[float, float]:
    """(standard error, df) of a later session's estimate less Phase G's, unit by unit
    (analysis/i_predictions.py's `session_half_width`, before its quantile)."""
    sp, sb, se = (max(c[k], 0.0) for k in ("sp", "sb", "se"))
    vp = ((0.0 if paired else 2 * sp) + se / b_j + se / b_g) / P
    vj, vg = (sb + se / P) / b_j, (sb + se / P) / b_g
    s = math.sqrt(vp + vj + vg)
    den = vp ** 2 / (P - 1) + vj ** 2 / (b_j - 1) + vg ** 2 / (b_g - 1)
    return s, (s ** 4 / den if den > 0 else P - 1)


# ------------------------------------------------------------ the model ----
def k_of(rows, blocks) -> dict:
    """{(document, level): the fewest tokens any of Phase G's three arms generated}."""
    return {(p, lv): min(rows[(a, b, p, lv)]["predicted_n"] for a in G_ARMS for b in blocks)
            for p in DOCS for lv in LEVELS}


def window_lrate(r: dict, k: int) -> float:
    """The log rate over a response's first k tokens, its decode time taken as even over
    tokens 2 to n (the first token's time is in the prompt's): k / (ms (k - 1) / (n - 1))."""
    n, ms = r["predicted_n"], r["predicted_ms"]
    if k == n:
        return D.rate(r)
    return math.log(k * (n - 1) / ((k - 1) * ms))


def model_estimate(rows, a: str, b: str, lv: int, blocks, shift: dict, k: dict | None, level: float) -> dict:
    """Phase G's estimator (g_report.estimate) for arm a against arm b at lv, each
    Phase G arm's log rate moved by shift[arm]; over the first k tokens when k is given."""
    def lr(arm, blk, p):
        r = rows[(arm, blk, p, lv)]
        return (window_lrate(r, k[(p, lv)]) if k else D.rate(r)) + shift.get(arm, 0.0)
    vals = {(p, blk): lr(a, blk, p) - lr(b, blk, p) for p in DOCS for blk in blocks}
    return G.estimate(vals, level, (), min_blocks=len(blocks), min_docs=len(DOCS), units=DOCS)


def corr(xs: list[float], ys: list[float]) -> float:
    mx, my = st.mean(xs), st.mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))


# ------------------------------------------------------------------ main ----
def main() -> int:
    rows, blocks, data = load_g1()
    eff = h_effects()
    sess = IP.a_sessions()
    total = cuda_total()
    limits = G.registered_limits(TOP)
    if not limits or any(lv not in limits for lv in LEVELS):
        raise SystemExit(f"{PREREG}: Phase G's section gives no hang limits at {G.MID:,} and {TOP:,}")
    man_bytes = (ROOT / MANIFEST).read_bytes()
    man = json.loads(man_bytes)
    src = json.loads(read("bench/g_sources.json"))
    books = [d["id"] for d in src["documents"] if d["kind"] == "book"]
    code = [d["id"] for d in src["documents"] if d["kind"] == "code"]
    ids = {**{f"b{i + 1}": x for i, x in enumerate(books)}, **{f"c{i + 1}": x for i, x in enumerate(code)}}
    n_on = {(p, lv): next(x["n_tokens"]["on"] for x in man["prompts"] if x["doc"] == ids[p] and x["length"] == lv)
            for p in DOCS for lv in LEVELS}
    order, _ = G.prompt_meta(TOP, CTX)
    j_order = [t for t in order if int(t.rsplit("_", 1)[1]) in LEVELS]

    print("# Phase J: predictions and planning figures\n")
    print("Written by `analysis/j_predictions.py`. A derivation, not evidence; every input is named "
          "where it is read.\n")

    # ---- inputs
    print("## Inputs from Phase G\n")
    print(f"`{RUN_G}`: -c {int(CTX):,}, {len(blocks)} blocks, every request of `{'`, `'.join(G_ARMS)}` at "
          f"{G.MID:,} and {TOP:,} tokens counted, no cell left out, each arm's length for a (document, level) "
          f"cell the same in every block.\n")
    print(f"`{MANIFEST}`: sha256 {hashlib.sha256(man_bytes).hexdigest()}; prompt tokens with thinking on:\n")
    print("| level | " + " | ".join(DOCS) + " |")
    print("|---|" + "---|" * len(DOCS))
    for lv in LEVELS:
        print(f"| {lv:,} | " + " | ".join(f"{n_on[(p, lv)]:,}" for p in DOCS) + " |")
    print(f"\nEach arm-run's order: Phase G's {len(order)} requests with those at 1,024 and 16,384 left out, "
          f"{len(j_order)} requests: " + ", ".join(f"`{t}`" for t in j_order) + ".")
    first = {}
    for t in j_order:
        doc, lv = t.split("_")[1], int(t.rsplit("_", 1)[1])
        first.setdefault(doc, lv)
    for genre in "bc":
        print(f"- {'books' if genre == 'b' else 'code'}: " + ", ".join(
            f"{lv:,} first in {sum(1 for d, v in first.items() if d[0] == genre and v == lv)}" for lv in LEVELS))

    # ---- equal work
    k = k_of(rows, blocks)
    print("\n## Response lengths and the planned window\n")
    print("Tokens each Phase G arm generated, the same in every block, and k, the fewest of the three: "
          "the length every response reaches, over which Phase J reads each depth's rate.\n")
    print("| level | document | " + " | ".join(f"`{a}`" for a in G_ARMS) + " | k | tokens cut, most |")
    print("|---|---|" + "---|" * len(G_ARMS) + "---|---|")
    cut_share = []
    for lv in LEVELS:
        for p in DOCS:
            ns = [rows[(a, 0, p, lv)]["predicted_n"] for a in G_ARMS]
            kk = k[(p, lv)]
            cut_share += [1 - kk / n for n in ns]
            print(f"| {lv:,} | {p} | " + " | ".join(str(n) for n in ns) + f" | {kk} | "
                  f"{max(ns) - kk} ({100 * (1 - kk / max(ns)):.1f} %) |")
    book_n = [rows[(a, b, p, lv)]["predicted_n"] for a in G_ARMS for b in blocks for p in DOCS if p[0] == "b"
              for lv in LEVELS]
    after = [(GEN - n) / GEN for n in book_n]
    all_after = sum(GEN - rows[key]["predicted_n"] for key in rows) / (GEN * len(rows))
    book_k = [k[(p, lv)] for p in DOCS if p[0] == "b" for lv in LEVELS]
    far = [(p, lv) for p in DOCS for lv in LEVELS
           if k[(p, lv)] < FAR * st.median(rows[(a, 0, p, lv)]["predicted_n"] for a in G_ARMS)]
    print(f"\nOver the {len(rows)} requests at the two levels the window leaves out "
          f"{100 * st.mean(cut_share):.1f} % of a response's tokens on average and {100 * max(cut_share):.1f} % "
          f"at most. Every code response reached the {GEN}-token cap, so there k is {GEN} and the window is the "
          f"whole response; the book responses stopped at {min(book_n)} to {max(book_n)} tokens, and k at the "
          f"book cells is {min(book_k)} to {max(book_k)}. Cut {END_GAP} tokens earlier, at k - {END_GAP}, no window "
          f"would hold a response's end: {min(book_k) - END_GAP} to {max(book_k) - END_GAP} at the book cells. Cells "
          f"whose k is below {FAR} of the median length of their three responses: "
          + (", ".join(f"{p} at {lv:,}" for p, lv in far) if far else "none") + ".")
    lo_r, hi_r, lo_t, hi_t = d2_ignore_eos()
    print(f"\nWith `ignore_eos` every response would run to {GEN} tokens: {100 * st.mean(after):.1f} % of a book "
          f"response's tokens on average ({100 * min(after):.1f} to {100 * max(after):.1f} %), and "
          f"{100 * all_after:.1f} % of all tokens at the two levels, would come after its natural end. "
          f"Phase D2, on MT-Bench with thinking off, found {lo_t} to {hi_t} % of an `ignore_eos` arm's tokens "
          f"after its free-stop length, and the free-stop ratios {lo_r} to {hi_r} % above the `ignore_eos` ones "
          f"(`{PREREG}`, Phase D results).")

    # ---- the counting term
    print("\n## What the window changes, from Phase G's requests\n")
    print("A rate `predicted_n / predicted_ms` counts the first token without its time, so it is n / (n - 1) "
          "above the server's own rate; over the first k tokens of every arm that term is the same for each "
          "arm. With a request's decode time taken as even over its tokens, the window's rate is k (n - 1) / "
          "((k - 1) ms). Phase G's estimator on its own requests, whole responses against that window "
          "(point estimates):\n")
    print("| level | comparison | whole responses | first k tokens |")
    print("|---|---|---|---|")
    pairs = (("depth 1 over no speculation", "spec-mtpe-n1", "baseline"),
             ("depth 2 over no speculation", "spec-mtpe-n2", "baseline"),
             ("depth 1 over depth 2", "spec-mtpe-n1", "spec-mtpe-n2"))
    moved = []
    for lv in LEVELS:
        for label, a, b in pairs:
            w = model_estimate(rows, a, b, lv, blocks, {}, None, 0.95)["m"]
            v = model_estimate(rows, a, b, lv, blocks, {}, k, 0.95)["m"]
            moved.append(abs(v - w))
            print(f"| {lv:,} | {label} | {math.exp(w):.4f} | {math.exp(v):.4f} |")
    print(f"\nThe counting term moves a comparison by at most {100 * (math.exp(max(moved)) - 1):.2f} %. How the "
          "rate runs along a response was not measured in Phase G (no request was streamed), so this is the "
          "window's effect only if the rate is even along a response.")

    # ---- variances
    print("\n## Planning variances (Phase G, whole responses, by document and block)\n")
    comps = {}
    for lv in LEVELS:
        comps[("PC1", lv)] = ("depth 1 against no speculation", contrast(rows, "spec-mtpe-n1", "baseline", lv, blocks))
        comps[("PC2", lv)] = ("depth 2 against no speculation", contrast(rows, "spec-mtpe-n2", "baseline", lv, blocks))
        comps[("CH", lv)] = ("depth 1 against depth 2", contrast(rows, "spec-mtpe-n1", "spec-mtpe-n2", lv, blocks))
    cells = [(p, lv) for p in DOCS for lv in LEVELS]
    one = components({(c, b): D.rate(rows[("spec-mtpe-n2", b, c[0], c[1])]) for c in cells for b in blocks},
                     cells, blocks)
    kn = {"P": len(cells), "B": len(blocks), "m": 0.0, "sp": 0.0, "sb": 2 * max(one["sb"], 0.0),
          "se": 2 * max(one["se"], 0.0)}
    pooled = {n: components({(c, b): D.rate(rows[(a, b, c[0], c[1])]) - D.rate(rows[("baseline", b, c[0], c[1])])
                             for c in cells for b in blocks}, cells, blocks)
              for n, a in ((1, "spec-mtpe-n1"), (2, "spec-mtpe-n2"))}
    print("| key | level | contrast | units | B | estimate | s2_doc | s2_block | s2_resid |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (key, lv), (what, c) in comps.items():
        print(f"| {key} | {lv:,} | {what} | {c['P']} | {c['B']} | {math.exp(c['m']):.4f} | {c['sp']:.3e} | "
              f"{c['sb']:.3e} | {c['se']:.3e} |")
    for n in (1, 2):
        c = pooled[n]
        print(f"| PC{n}x | both | depth {n} against no speculation, the {len(cells)} cells as units | {c['P']} | "
              f"{c['B']} | {math.exp(c['m']):.4f} | {c['sp']:.3e} | {c['sb']:.3e} | {c['se']:.3e} |")
    print(f"| N2 | both | `spec-mtpe-n2`'s own log rate, the {len(cells)} cells as units | {one['P']} | {one['B']} | "
          f"- | {one['sp']:.3e} | {one['sb']:.3e} | {one['se']:.3e} |")
    print("\nNegative components are taken as 0. Nothing has measured a window, so the window's terms are taken "
          "as these. The known negative (the depth-2 server streamed against not streamed, the same text) has "
          "no stand-in in Phase G; its block and residual terms are taken as twice N2's, two independent "
          "arm-runs of one server, which counts the shift of a whole block that a within-block contrast "
          "cancels, and its document term as 0.")

    # ---- precision
    designs = ((4, 4), (4, 8), (3, 6))
    print("\n## Precision, in per cent of the ratio\n")
    print(f"The known negative's {100 * KN_LEVEL:.0f} % interval, blocks only, over the {len(cells)} cells; the "
          f"positive control's {100 * PC_LEVEL:.2f} % half-width, depth 1 / depth 2; the choice's one-sided "
          f"{100 * CHOICE_ONE_SIDED:.0f} % bound above its estimate (and at Phase G's one-sided "
          f"{100 * G_ONE_SIDED:.1f} %); "
          f"by level, with {len(DOCS)} documents.\n")
    print(f"| B | known negative | positive control, {G.MID:,} | positive control, {TOP:,} | choice, {G.MID:,} | "
          f"choice, {TOP:,} |")
    print("|---|---|---|---|---|---|")
    for B in sorted({b for _, b in designs} | {3, 6}):
        kh = HP.pct(HP.blocks_only_half_width(kn, len(cells), B, KN_LEVEL))
        pc = {lv: " / ".join(HP.pct(HP.half_width(comps[(x, lv)][1], len(DOCS), B, PC_LEVEL)) for x in ("PC1", "PC2"))
              for lv in LEVELS}
        ch = {lv: f"{HP.pct(HP.half_width(comps[('CH', lv)][1], len(DOCS), B, CHOICE_TWO_SIDED))} "
                  f"({HP.pct(HP.half_width(comps[('CH', lv)][1], len(DOCS), B, G_TWO_SIDED))})" for lv in LEVELS}
        print(f"| {B} | {kh} | {pc[G.MID]} | {pc[TOP]} | {ch[G.MID]} | {ch[TOP]} |")
    B = CHOSEN_B
    off = {lv: HP.half_width(comps[("CH", lv)][1], len(DOCS), B, CHOICE_TWO_SIDED) for lv in LEVELS}
    thr = {lv: NEAR * math.exp(-o) for lv, o in off.items()}
    elig = {(n, lv): WORTH * math.exp(HP.half_width(comps[(f"PC{n}", lv)][1], len(DOCS), B, PC_LEVEL))
            for n in (1, 2) for lv in LEVELS}
    print(f"\nThe document term carries almost all of every MTP comparison's error, so blocks buy little. At B = "
          f"{B}: depth 1 is shown more than 2 % slower than depth 2 at a level (its one-sided "
          f"{100 * CHOICE_ONE_SIDED:.0f} % upper bound below {NEAR}) when its point estimate is below about "
          + " and ".join(f"{thr[lv]:.4f} at {lv:,}" for lv in LEVELS)
          + "; a depth is eligible at a level (its lower bound above 1.01) when its estimate is above about "
          + "; ".join(f"depth {n} {elig[(n, G.MID)]:.4f} and {elig[(n, TOP)]:.4f}" for n in (1, 2)) + ".")

    # ---- Phase G's own choice at the two levels
    print("\n## Phase G's choice, read at two levels of confidence\n")
    g_at = {}
    for lv in LEVELS:
        gl = model_estimate(rows, "spec-mtpe-n1", "spec-mtpe-n2", lv, blocks, {}, None, G_TWO_SIDED)
        jl = model_estimate(rows, "spec-mtpe-n1", "spec-mtpe-n2", lv, blocks, {}, None, CHOICE_TWO_SIDED)
        g_at[lv] = math.exp(jl["hi"])
        print(f"- {lv:,}: {math.exp(gl['m']):.4f}; one-sided {100 * G_ONE_SIDED:.1f} % upper bound "
              f"{math.exp(gl['hi']):.4f} (Phase G's level), one-sided {100 * CHOICE_ONE_SIDED:.0f} % "
              f"{math.exp(jl['hi']):.4f} (Phase J's)")
    below = all(v < NEAR for v in g_at.values())
    print(f"\nThe rule needs depth 1 shown more than 2 % slower at both levels: an intersection-union test, which "
          f"needs no correction for the two, so Phase J takes Phase A's one-sided {100 * CHOICE_ONE_SIDED:.0f} % "
          f"at each, as Phase I's two-set rule does. Phase G took one-sided {100 * G_ONE_SIDED:.1f} %, a Bonferroni "
          f"correction over the two levels. At one-sided {100 * CHOICE_ONE_SIDED:.0f} % Phase G's own bounds are "
          f"{' and '.join(f'{v:.4f}' for v in g_at.values())}, "
          + ("both below" if below else "not both below") + f" {NEAR}: on Phase G's data, Phase J's level "
          + ("would have given depth 2." if below else "would not have given depth 2."))

    # ---- the model
    sh = {"a": {"spec-mtpe-n1": math.log(eff[1][0]), "spec-mtpe-n2": math.log(eff[2][0])}, "b": {}}
    print("\n## The model's ratios on the #33778 build\n")
    print(f"Phase H's #33778 effect (`{H_REPORT}`), on 100 short prompts: depth 1 {eff[1][0]:.4f} "
          f"({eff[1][1]:.4f} to {eff[1][2]:.4f}), depth 2 {eff[2][0]:.4f} ({eff[2][1]:.4f} to {eff[2][2]:.4f}), "
          "97.5 %. Two scenarios, each applied to Phase G's requests (the window as above, then Phase G's "
          "estimator):\n")
    print("- a: Phase H's effect holds at long context, each MTP arm's rate multiplied by it")
    print("- b: #33778 changes nothing at long context, Phase G's stock-build rates as they are\n")
    print("| level | comparison | a | b |")
    print("|---|---|---|---|")
    est = {}
    for lv in LEVELS:
        for label, a, b in pairs:
            v = {sc: math.exp(model_estimate(rows, a, b, lv, blocks, s, k, 0.95)["m"]) for sc, s in sh.items()}
            est[(label, lv)] = v
            print(f"| {lv:,} | {label} | {v['a']:.4f} | {v['b']:.4f} |")
    plans = {lv: HP.plan(comps[("CH", lv)][1], len(DOCS), B) for lv in LEVELS}
    per_doc = {lv: [st.mean(D.rate(rows[("spec-mtpe-n1", b, p, lv)]) - D.rate(rows[("spec-mtpe-n2", b, p, lv)])
                            for b in blocks) for p in DOCS] for lv in LEVELS}
    rho = corr(per_doc[G.MID], per_doc[TOP])

    def cond_sd(lv, cs_sd=0.0):
        """The spread of Phase J's estimate about the scenario's ratio given Phase G's eight documents: this
        run's and Phase G's block and residual terms, and a cell-by-session term of cs_sd a document."""
        c = comps[("CH", lv)][1]
        sb, se = max(c["sb"], 0.0), max(c["se"], 0.0)
        P = len(DOCS)
        return math.sqrt((sb + se / P) / B + (sb + se / P) / B_G + 2 * cs_sd ** 2 / P)

    print(f"\nHow likely the choice is to show depth 1 more than 2 % slower, at B = {B}, if a scenario holds. "
          "The bound is the one the run computes, its document term included. Two models of "
          "the estimate:\n")
    print(f"- documents drawn anew: normal about the scenario's log ratio with the planning standard error "
          f"({' and '.join(f'{100 * plans[lv][0]:.2f} % at {lv:,}' for lv in LEVELS)}), the two levels "
          f"correlated {rho:.2f}, as Phase G's per-document means of depth 1 over depth 2 were. This treats the "
          "eight documents as a new sample, which they are not.")
    print(f"- Phase G's documents (registered): the same eight documents, whose terms Phase G's run has already "
          f"realised, so the estimate departs from the scenario's ratio only by this run's and Phase G's block "
          f"and residual terms ({' and '.join(f'{100 * cond_sd(lv):.2f} % at {lv:,}' for lv in LEVELS)}), the two "
          f"levels taken as independent, and by a cell-by-session term no run has measured, taken as 0; the last "
          f"column gives it a standard deviation of {100 * CS_SD:.0f} % a document in each session, an assumed "
          "figure, so that the difference of the two sessions carries twice its variance.\n")
    print(f"| scenario | anew: {G.MID:,} / {TOP:,} / both | Phase G's documents: {G.MID:,} / {TOP:,} / both "
          f"| both, cell-by-session {100 * CS_SD:.0f} % |")
    print("|---|---|---|---|")
    p_both, p_anew = {}, {}
    for sc in sh:
        z, zc, zs = {}, {}, {}
        for lv in LEVELS:
            s, df = plans[lv]
            q = A.t_quantile(CHOICE_ONE_SIDED, df)
            gap = math.log(NEAR) - q * s - math.log(est[("depth 1 over depth 2", lv)][sc])
            z[lv], zc[lv], zs[lv] = gap / s, gap / cond_sd(lv), gap / cond_sd(lv, CS_SD)
        p_anew[sc] = IP.phi2(z[G.MID], z[TOP], rho)
        p_both[sc] = IP.phi(zc[G.MID]) * IP.phi(zc[TOP])
        p_cs = IP.phi(zs[G.MID]) * IP.phi(zs[TOP])
        print(f"| {sc} | {IP.phi(z[G.MID]):.3f} / {IP.phi(z[TOP]):.3f} / {p_anew[sc]:.3f} | "
              f"{IP.phi(zc[G.MID]):.3f} / {IP.phi(zc[TOP]):.3f} / {p_both[sc]:.3f} | {p_cs:.3f} |")
    s_top, df_top = plans[TOP]
    q_top = A.t_quantile(CHOICE_ONE_SIDED, df_top)
    need = NEAR * math.exp(-(q_top + IP.norm_quantile(HP.POWER)) * s_top)
    need_c = NEAR * math.exp(-q_top * s_top - IP.norm_quantile(HP.POWER) * cond_sd(TOP))
    print(f"\nAt {TOP:,} the choice is shown with probability {HP.POWER:.2f} when the true ratio on these documents "
          f"is {need_c:.4f} or below (Phase G's documents), or {need:.4f} or below with documents drawn anew. "
          "Rerunning Phase G's eight documents tells nothing about other documents; the bound's document term "
          "still describes them as a sample.")

    # ---- question 3
    print("\n## The #33778 effect at long context, across sessions\n")
    print(f"Phase J's depth-N arm over its baseline, less Phase G's, cell by cell over the {len(cells)} "
          f"(document, level) cells, each session's block term (Phase J {B} blocks, Phase G {B_G}); Phase H's "
          f"effect's standard error, from its 97.5 % interval and degrees of freedom, added. Paired by cell, the "
          "cell-by-session term is taken as 0; unpaired, each session's cell term enters.\n")
    print(f"| depth | Phase H's effect | session difference alone, paired (unpaired) | with Phase H's error, "
          f"{100 * Q3_LEVEL:.1f} % half-width | detects, with probability {HP.POWER:.2f} |")
    print("|---|---|---|---|---|")
    def q3_row(c, P, n):
        e, lo, hi, df_h = eff[n]
        se_h = (math.log(hi) - math.log(lo)) / (2 * A.t_quantile(1 - (1 - Q3_LEVEL) / 2, df_h))
        out = []
        for paired in (True, False):
            s, df = session_plan(c, P, B, B_G, paired)
            tot = math.sqrt(s * s + se_h * se_h)
            dft = tot ** 4 / (s ** 4 / df + se_h ** 4 / df_h)
            q = A.t_quantile(1 - (1 - Q3_LEVEL) / 2, dft)
            out.append((A.t_quantile(1 - (1 - Q3_LEVEL) / 2, df) * s, q * tot, (q + A.t_quantile(HP.POWER, dft)) * tot))
        return (f"| {n} | {e:.4f} | {HP.pct(out[0][0])} ({HP.pct(out[1][0])}) | {HP.pct(out[0][1])} "
                f"({HP.pct(out[1][1])}) | {HP.pct(out[0][2])} ({HP.pct(out[1][2])}) |")

    for n in (1, 2):
        print(q3_row(pooled[n], len(cells), n))
    print(f"\nAt the fallback's top level, which Phase G never ran, question 3 has the {len(DOCS)} cells at "
          f"{G.MID:,} alone, with Phase G's terms there:\n")
    print(f"| depth | Phase H's effect | session difference alone, paired (unpaired) | with Phase H's error, "
          f"{100 * Q3_LEVEL:.1f} % half-width | detects, with probability {HP.POWER:.2f} |")
    print("|---|---|---|---|---|")
    for n in (1, 2):
        print(q3_row(comps[(f"PC{n}", G.MID)][1], len(DOCS), n))
    ch_a = {s: v[0] / v[1] for s, v in sess.items()}
    mv = {"depth 2 over no speculation": abs(math.log(sess["A2"][1] / sess["A"][1])),
          "depth 1 over depth 2": abs(math.log(ch_a["A2"] / ch_a["A"]))}
    print("\nThe session is not separated from the build here. Phase A and A2, the same design on two days, moved "
          + " and ".join(f"{label} by {100 * (math.exp(v) - 1):.3f} %" for label, v in mv.items()) + ".")

    # ---- memory
    pg, ph = peaks(PILOT_G), peaks(PILOT_H)
    tmax, tn = telemetry_peak(RUN_G)
    allowed = total - MARGIN_MIB
    print("\n## Memory at -c 114688\n")
    print(f"CUDA reports {total:,} MiB (`{GP.A_LOG}`); the margin of {MARGIN_MIB} MiB allows a peak of "
          f"{allowed:,}. Phase G's last load pilot (`{PILOT_G}`, stock build, `load_pilot.peak_mib`): "
          + ", ".join(f"`{a}` {v:,}" for a, v in pg.items())
          + f". Phase G's run (`{RUN_G}/telemetry.csv`, memory.used every second, {tn:,} samples): at most "
          f"{tmax:,}. Phase H's load pilot (`{PILOT_H}`, -c 16384, q8_0): "
          + ", ".join(f"`{a}` {v:,}" for a, v in sorted(ph.items())) + ".")
    same = all(ph[f"{a}-pr33778"] == ph[a] for a in G_ARMS)
    mtp = max(pg["spec-mtpe-n1"], pg["spec-mtpe-n2"])
    print(f"\nIn Phase H each #33778 arm peaked {'at exactly' if same else 'NOT at'} its stock arm's figure. "
          f"Taking the #33778 arms at Phase G's peaks, the MTP arms would peak at {mtp:,} MiB, {allowed - mtp} "
          f"under the {allowed:,} allowed, and the baseline at {pg['baseline']:,}, {allowed - pg['baseline']:,} "
          "under it. The non-streamed arm is the depth-2 server.")

    # ---- the fallback
    pk = {c: peaks(rel) for c, rel in PILOTS_G.items()}
    for rel in PILOTS_G.values():
        bad = untracked_or_modified(rel)
        if bad:
            raise SystemExit(f"{rel}: holds files git does not track or that were modified")
    ctxs = sorted(pk)
    fb_bytes = (ROOT / FALLBACK_MANIFEST).read_bytes()
    fb = json.loads(fb_bytes)
    reg_man = json.loads((ROOT / MANIFEST).read_bytes())
    if fb.get("lengths") != [*G.LOW, FALLBACK_TOP]:
        raise SystemExit(f"{FALLBACK_MANIFEST}: levels {fb.get('lengths')}, not {[*G.LOW, FALLBACK_TOP]}")
    low = {(x["doc"], x["length"]): x for x in reg_man["prompts"] if x["length"] in G.LOW}
    if {(x["doc"], x["length"]): x for x in fb["prompts"] if x["length"] in G.LOW} != low:
        raise SystemExit(f"{FALLBACK_MANIFEST}: its prompts below the top level are not {MANIFEST}'s")
    print(f"\n## The memory fallback: -c {FALLBACK_CTX:,}, top level {FALLBACK_TOP:,}\n")
    print("Phase G's three load pilots, one at each context it tried, `load_pilot.peak_mib` (MiB):\n")
    print("| -c | pilot | " + " | ".join(f"`{a}`" for a in G_ARMS) + " |")
    print("|---|---|" + "---|" * len(G_ARMS))
    for c in sorted(pk, reverse=True):
        print(f"| {c:,} | `{PILOTS_G[c]}` | " + " | ".join(f"{pk[c][a]:,}" for a in G_ARMS) + " |")
    step = {a: (pk[ctxs[-1]][a] - pk[ctxs[0]][a]) / ((ctxs[-1] - ctxs[0]) / 8192) for a in G_ARMS}
    exp_fb = {a: pk[ctxs[0]][a] - step[a] * (ctxs[0] - FALLBACK_CTX) / 8192 for a in G_ARMS}
    mtp_fb = max(exp_fb["spec-mtpe-n1"], exp_fb["spec-mtpe-n2"])
    print("\nOver those contexts each 8,192 cells of -c moved the peak by "
          + ", ".join(f"`{a}` {step[a]:.1f}" for a in G_ARMS)
          + f" MiB on average. Carried on linearly to -c {FALLBACK_CTX:,}: "
          + ", ".join(f"`{a}` {exp_fb[a]:,.0f}" for a in G_ARMS)
          + f" MiB, the MTP arms {allowed - mtp_fb:,.0f} MiB under the {allowed:,} allowed.")
    tops = [x for x in fb["prompts"] if x["length"] == FALLBACK_TOP]
    n_fb = [x["n_tokens"]["on"] for x in tops]
    hang = sorted((x["doc"], y) for x in tops for y in x["partial_ubatches"]["on"]
                  if HANG_PIECES[0] <= y <= HANG_PIECES[1])
    print(f"\n`{FALLBACK_MANIFEST}`: sha256 {hashlib.sha256(fb_bytes).hexdigest()}, levels "
          + ", ".join(f"{x:,}" for x in fb["lengths"]) + f"; its 24 prompts below the top level are `{MANIFEST}`'s, "
          f"entry for entry. At {FALLBACK_TOP:,} the prompts hold {min(n_fb):,} to {max(n_fb):,} tokens with "
          f"thinking on; partial pieces of {HANG_PIECES[0]} to {HANG_PIECES[1]} tokens: "
          + (", ".join(f"{d} {y}" for d, y in hang) if hang else "none") + ".")

    # ---- the hang
    pp = json.loads(read(f"{PILOT_G}/pp.json"))
    print("\n## Request times and the hang\n")
    print("| level | limit, s (Phase G's) | longest prompt time, s, pilot / run | slowest request, s, run | "
          "limit over slowest |")
    print("|---|---|---|---|---|")
    for lv in LEVELS:
        pmax = max(v for arm in pp.values() for v in arm.get(str(lv), []))
        prun = max(rows[key]["prompt_ms"] for key in rows if key[3] == lv) / 1000
        slow = max(rows[key]["wall_ms"] for key in rows if key[3] == lv) / 1000
        print(f"| {lv:,} | {limits[lv]} | {pmax:.1f} / {prun:.1f} | {slow:.1f} | {limits[lv] / slow:.1f} |")
    print("\nOn a streamed request the server sends its status line and headers when the slot starts on the "
          "prompt, before processing it (a begin result at SLOT_STATE_STARTED, `tools/server/server-context.cpp` "
          "4302-4309 at 5ad48a079, sent as the headers and status 200 at 5452-5453), and a 30 s ping can follow "
          "while a prompt of 113,664 tokens is processed. The limit therefore runs from the sending of the request "
          "to `data: [DONE]`; neither the headers nor a ping is an answer.")

    # ---- cost
    over, span, runs = run_overhead(rows, data)
    wall = {(a, lv): st.mean(rows[(a, b, p, lv)]["wall_ms"] for b in blocks for p in DOCS) / 1000
            for a in G_ARMS for lv in LEVELS}
    arm_run = {a: len(DOCS) * sum(wall[(OF_G[a], lv)] for lv in LEVELS) + over for a in ARMS}
    print("\n## Cost\n")
    print(f"From Phase G's run: a square of {span:,.0f} s over {runs} arm-runs, of which an arm-run took "
          f"{over:.1f} s beyond its requests (server start, warm-up, teardown and the gaps between requests, "
          f"with 32 requests an arm-run). Mean request wall time, s:\n")
    print(f"| arm | {G.MID:,} | {TOP:,} |")
    print("|---|---|---|")
    for a in G_ARMS:
        print(f"| `{a}` | {wall[(a, G.MID)]:.1f} | {wall[(a, TOP)]:.1f} |")
    print(f"\nA Phase J arm-run sends {len(j_order)} requests: "
          + ", ".join(f"`{a}` {arm_run[a] / 60:.1f} min" for a in ARMS)
          + " (the non-streamed arm as `spec-mtpe-n2`; streaming taken as costing nothing).\n")
    print("| arms | blocks | requests | hours | choice's bound above its estimate at 113,664 | known negative |")
    print("|---|---|---|---|---|---|")
    for na, nb in designs:
        use = ARMS[:na]
        h = nb * sum(arm_run[a] for a in use) / 3600
        kh = HP.pct(HP.blocks_only_half_width(kn, len(cells), nb, KN_LEVEL)) if na == 4 else "none"
        print(f"| {na} | {nb} | {na * nb * len(j_order)} | {h:.2f} | "
              f"{HP.pct(HP.half_width(comps[('CH', TOP)][1], len(DOCS), nb, CHOICE_TWO_SIDED))} | {kh} |")
    pil = sum(over + sum(st.mean(rows[(OF_G[a], b, p, lv)]["wall_ms"] for b in blocks) / 1000
                         for p, lv in PILOT_REQUESTS) for a in ARMS)
    print(f"\nThe design: {len(ARMS)} arms, one {len(ARMS)} x {len(ARMS)} Williams square, B = {B}, "
          f"{len(ARMS) * B * len(j_order)} requests, {B * sum(arm_run.values()) / 3600:.2f} h before the pilot, "
          f"crashes and retries. The load pilot ({', '.join(f'{p} at {lv:,}' for p, lv in PILOT_REQUESTS)}, each "
          f"arm once): about {pil / 60:.1f} min.")

    # ---- predictions
    r2 = D.round2
    print("\n## Predictions, as registered\n")
    print("Ranges are of point estimates over the first k tokens, rounded to two decimals, half up "
          "(analysis/d_report.py's round2), over scenarios a and b.\n")
    print(f"1. The known negative's {100 * KN_LEVEL:.0f} % interval lies inside {1 - EQUIV:.2f} to {1 + EQUIV:.2f} "
          f"(half-width about {HP.pct(HP.blocks_only_half_width(kn, len(cells), B, KN_LEVEL))} at B = {B} with "
          "the stand-in's terms).")
    print(f"2. Both depths are faster than no speculation at both levels ({100 * PC_LEVEL:.2f} % intervals above "
          "1), and both are eligible at both (lower bounds above 1.01).")
    rng = {key: (min(v.values()), max(v.values())) for key, v in est.items()}
    def span(lo, hi):
        return r2(lo) if r2(lo) == r2(hi) else f"{r2(lo)} to {r2(hi)}"
    print("3. " + "; ".join(f"{label} at {lv:,} rounds to {span(*rng[(label, lv)])}"
                            for label, _, _ in pairs for lv in LEVELS) + ".")
    print("4. The choice shows depth 1 more than 2 % slower than depth 2 at both levels, so the rule gives depth 2 "
          "for requests of 65,536 tokens or more (probability " + ", ".join(f"{p_both[sc]:.3f} in {sc}" for sc in sh)
          + ").")
    print("5. The #33778 effect at long context, across sessions, is not shown to differ from Phase H's at either "
          "depth.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
