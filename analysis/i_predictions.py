"""Phase I (responses of up to 2,048 tokens on the #33778 build, read in
windows of the response, as a second session of Phase H): planning figures and
predictions.

    python3 analysis/i_predictions.py > analysis/i_predictions_output.md

Nothing here is measured. Every input is read from a file this repository
commits, and the script stops if a file lacks the line it reads or the run does
not have the shape the figures assume. Every output is a derivation under the
assumptions stated with it, not evidence.

Inputs:

- Phase H's run, results/h1_20261209_021336, read with analysis/h_report.py's
  loader (`load`, `table`); in a git work tree the script refuses the run's
  directory if it holds a file git does not track or a tracked file that was
  modified. Only the #33778 build's three arms are used, except for one
  stand-in (below) that pairs the two builds' depth-2 arms.
- Phase B's report, analysis/b_report_b_20261205_191636.md: the q8_0 decode
  rate at a context of 16,384 tokens over the rate at 0 (tg128). The time a
  token takes is taken as linear in the context, which is how the K/V cache
  enters the windows below.
- Phase A's and A2's reports, for how far two sessions of one design moved.

Variance terms: for a contrast's per-(prompt, block) log ratios x = mu + a_p +
b_b + e, the two-way mean squares give s2_prompt, s2_block and s2_resid, as in
analysis/h_predictions.py, whose `plan`, `half_width`, `mde`,
`blocks_only_half_width` and `pct` are used here unchanged.

Python 3 standard library only.
"""
from __future__ import annotations

import datetime as dt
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
import h_predictions as HP  # noqa: E402
import h_report as H  # noqa: E402

RUN_H = "results/h1_20261209_021336"
B_REPORT = "analysis/b_report_b_20261205_191636.md"
A_REPORTS = {"A": "analysis/a_report_a_20261205_144004.md", "A2": "analysis/a_report_a2_20261206_172812.md"}

ALT = H.ALT
BASE = H.BASE[ALT]
N1, N2 = H.MTP[ALT]
N2_STOCK = H.MTP[H.STOCK][1]
NOSTREAM = f"{N2}-nostream"
ARMS = (BASE, N1, N2, NOSTREAM)          # one 4 x 4 Williams square
SEED = 20261217                          # its row order
CAP_H = H.MAX_TOKENS                     # 512
CAP = 2048
WINDOWS = ((1, 512), (513, 1024), (1025, 2048))
CTX = 16384
HANG_S = 120
DESIGN_B = (3, 4, 5, 6)
CHOSEN_B = 4
BUDGET_H = (4.0, 5.0)
Q2_MIN = 20                              # prompts a window comparison needs to be judged
ALPHA = 0.05
KN_LEVEL = 0.90
PC_LEVEL = 1 - ALPHA / 2                 # two MTP arms against the baseline
CHOICE_TWO_SIDED = 0.90                  # one-sided 95 % bounds: Phase A's rule with two depths
CHOICE_ONE_SIDED = 1 - (1 - CHOICE_TWO_SIDED) / 2
Q2_LEVEL = 1 - ALPHA / 4                 # two depths x two later windows
Q3_LEVEL = 1 - ALPHA / 2                 # two ratios, each against Phase H
H_POS_LEVEL = H.POS_LEVEL                # Phase H's levels, for its verdicts
NEAR = 0.98
EQUIV = 0.01

untracked_or_modified = HP.untracked_or_modified


# ------------------------------------------------------------- reading ----
def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def grab(rel: str, pattern: str) -> re.Match:
    m = re.search(pattern, read(rel), re.M)
    if not m:
        raise SystemExit(f"{rel}: no line matches {pattern!r}")
    return m


def load_h1():
    """Phase H's counted requests, {(arm, block, tag): row}, with the prompt
    order and kinds, after checking the shape the figures rest on."""
    bad = untracked_or_modified(RUN_H)
    if bad:
        raise SystemExit(f"{RUN_H}: holds files git does not track or that were modified "
                         f"({len(bad)}, first {bad[0]}); the planning figures read tracked results only")
    data = H.load(ROOT / RUN_H)
    tab = H.table(data["attempts"])
    rows = {k: a["row"] for k, a in tab.items()}
    order = list(data["order"])
    blocks = sorted({k[1] for k in rows})
    used = (BASE, N1, N2, N2_STOCK)
    if blocks != list(range(H.REPEATS)) or any((a, b, t) not in rows for a in used for b in blocks for t in order):
        raise SystemExit(f"{RUN_H}: the figures need every request of {', '.join(used)} counted")
    if H.left_out(tab):
        raise SystemExit(f"{RUN_H}: prompts left out: {sorted(H.left_out(tab))}")
    if any(len({rows[(a, b, t)]["predicted_n"] for b in blocks}) != 1 for a in used for t in order):
        raise SystemExit(f"{RUN_H}: an arm's response length for a prompt differs between blocks")
    kind = {t: data["meta"][t]["kind"] for t in order}
    return rows, order, blocks, kind, data


def run_overheads(rows: dict, data: dict) -> tuple[float, float, float]:
    """(seconds an arm-run took beyond its requests, seconds a request took beyond its
    decode, the square's span in seconds): from the first server's start to the
    square's completion, over Phase H's 36 arm-runs and 3,600 requests."""
    starts = [s["t_start_unix"] for r in data["records"].values() for s in r.get("servers") or []]
    done = json.loads(read(f"{RUN_H}/sq1/RUN_COMPLETE.json"))["completed_at"]
    end = dt.datetime.strptime(done, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    span = end - min(starts)
    wall = sum(r["wall_ms"] for r in rows.values()) / 1000
    dec = sum(r["predicted_ms"] for r in rows.values()) / 1000
    runs = len({(k[0], k[1]) for k in rows})
    return (span - wall) / runs, (wall - dec) / len(rows), span


def kv_slope() -> tuple[float, float]:
    """(Phase B's q8_0 tg128 retention at 16,384, k): a token's time taken as
    t0 (1 + k d) at a context of d tokens."""
    ret = float(grab(B_REPORT, r"^\| q8_0 \| 16384 \| tg128 \| \d+ \| ([0-9.]+) \|").group(1))
    return ret, (1 / ret - 1) / 16384


def a_sessions() -> dict:
    """{session: (depth 1 ratio, depth 2 ratio)} from Phase A's and A2's reports."""
    out = {}
    for s, rel in A_REPORTS.items():
        out[s] = tuple(float(grab(rel, rf"^\| spec-mtpe-n{n} \| 40 \| \d \| ([0-9.]+) \|").group(1)) for n in (1, 2))
    return out


# ------------------------------------------------------------ variances ----
def lrate(r: dict) -> float:
    return D.rate(r)


def components(rows: dict, a: str, b: str, prompts, blocks) -> dict:
    """Two-way mean squares of log rate(a) - log rate(b) over `prompts` and `blocks`."""
    x = {(t, k): lrate(rows[(a, k, t)]) - lrate(rows[(b, k, t)]) for t in prompts for k in blocks}
    P, B = len(prompts), len(blocks)
    g = st.mean(x.values())
    rm = {t: st.mean(x[(t, k)] for k in blocks) for t in prompts}
    cm = {k: st.mean(x[(t, k)] for t in prompts) for k in blocks}
    msp = B * sum((rm[t] - g) ** 2 for t in prompts) / (P - 1)
    msb = P * sum((cm[k] - g) ** 2 for k in blocks) / (B - 1)
    mse = sum((x[(t, k)] - rm[t] - cm[k] + g) ** 2 for t in prompts for k in blocks) / ((P - 1) * (B - 1))
    return {"P": P, "B": B, "m": g, "sp": (msp - mse) / B, "sb": (msb - mse) / P, "se": mse}


def doubled(c: dict, prompt: bool = True) -> dict:
    """c's terms doubled; without `prompt`, its prompt term taken as 0."""
    out = {k: (2 * max(c[k], 0.0) if k in ("sp", "sb", "se") else v) for k, v in c.items()}
    if not prompt:
        out["sp"] = 0.0
    return out


def session_half_width(c: dict, P: int, b_i: int, b_h: int, level: float, paired: bool) -> float:
    """The half-width of a later session's estimate over Phase H's, prompt by prompt.
    Paired, the prompt-by-session term is taken as 0 (the same prompts, the same
    build and argv); unpaired, each session's prompt term enters."""
    sp, sb, se = (max(c[k], 0.0) for k in ("sp", "sb", "se"))
    vp = ((0.0 if paired else 2 * sp) + se / b_i + se / b_h) / P
    vi, vh = (sb + se / P) / b_i, (sb + se / P) / b_h
    s = math.sqrt(vp + vi + vh)
    den = vp ** 2 / (P - 1) + vi ** 2 / (b_i - 1) + vh ** 2 / (b_h - 1)
    df = s ** 4 / den if den > 0 else P - 1
    return A.t_quantile(1 - (1 - level) / 2, df) * s


def h_estimate(rows: dict, a: str, b: str, prompts, blocks, level: float) -> dict:
    """Phase H's estimator (g_report's, as analysis/h_report.py runs it) for a against b."""
    vals = {(t, k): lrate(rows[(a, k, t)]) - lrate(rows[(b, k, t)]) for t in prompts for k in blocks}
    return H.G.estimate(vals, level, (), min_blocks=H.MIN_BLOCKS, min_docs=len(prompts), units=tuple(prompts))


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def norm_quantile(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if phi(mid) < p else (lo, mid)
    return (lo + hi) / 2


def phi2(a: float, b: float, rho: float, n: int = 4000) -> float:
    """P(Z1 < a, Z2 < b) for standard normals with correlation rho (Simpson's rule over Z1)."""
    lo = -10.0
    if a <= lo:
        return 0.0
    h = (a - lo) / n
    r = math.sqrt(1 - rho * rho)

    def f(z):
        return math.exp(-z * z / 2) / math.sqrt(2 * math.pi) * phi((b - rho * z) / r)
    tot = f(lo) + f(a) + sum((4 if i % 2 else 2) * f(lo + i * h) for i in range(1, n))
    return tot * h / 3


# ------------------------------------------------------------ the model ----
def kv_factor(k: float, pt: float, lo: int, hi: int) -> float:
    """A token's mean time over response tokens lo..hi against tokens 1..512, at a
    prompt of pt tokens, the time linear in the context."""
    return (1 + k * (pt + (lo + hi) / 2)) / (1 + k * (pt + (1 + CAP_H) / 2))


SCENARIOS = {
    "a": "each arm keeps, past 512 tokens, its own rate on that prompt",
    "b": "past 512 tokens depth 2 decodes at depth 1's rate (its margin gone, MTP's gain kept)",
    "c": "past 512 tokens both MTP arms decode at the baseline's rate (MTP's gain gone)",
}


def modelled(rows: dict, arm: str, blk: int, tag: str, sc: str, k: float, length: int) -> tuple[int, float]:
    """(tokens, decode ms) of `arm`'s response in Phase I under scenario `sc`: a response
    Phase H cut at the cap runs to `length` tokens; one that stopped before it is
    the same response."""
    r = rows[(arm, blk, tag)]
    n, ms = r["predicted_n"], r["predicted_ms"]
    if n < CAP_H or length == CAP_H:
        return n, ms
    src = arm
    if sc == "b" and arm == N2:
        src = N1
    if sc == "c" and arm in (N1, N2):
        src = BASE
    s = rows[(src, blk, tag)]
    per = s["predicted_ms"] / s["predicted_n"]
    pt = r["usage_prompt_tokens"]
    return length, ms + (length - CAP_H) * per * kv_factor(k, pt, CAP_H + 1, length)


def model_estimate(rows, a, b, prompts, blocks, sc, k, length=CAP) -> float:
    """exp of the mean over prompts of the mean over blocks of log rate(a) - log rate(b)."""
    def lr(arm, blk, t):
        n, ms = modelled(rows, arm, blk, t, sc, k, length)
        return math.log(n / ms)
    return math.exp(st.mean(st.mean(lr(a, blk, t) - lr(b, blk, t) for blk in blocks) for t in prompts))


def tokens_a_step(rows, arm, prompts, blocks) -> float:
    return st.mean((r["predicted_n"] - 1) / (r["predicted_n"] - 1 - r["draft_n_accepted"])
                   for r in (rows[(arm, b, t)] for t in prompts for b in blocks))


def window_gain(tau: float, gain: float, kd1: float, kd: float, m: int) -> float:
    """MTP's gain at a context kd (in units of k d) over its gain at kd1: a plain
    token costs t0 (1 + k d), a step t0 (c + m k d) with c = tau / gain, m the
    positions whose K/V read a step pays for (1: read once for the step; N + 1:
    once for each verified position)."""
    c = tau / gain
    return ((1 + kd) / (c + m * kd)) / ((1 + kd1) / (c + m * kd1))


# ------------------------------------------------------------------ main ----
def main() -> int:
    rows, order, blocks, kind, data = load_h1()
    ret16k, k = kv_slope()
    sess = a_sessions()
    arm_over, req_over, span = run_overheads(rows, data)
    B_H = len(blocks)
    P_ALL = len(order)
    at_cap = {a: {t for t in order if rows[(a, 0, t)]["predicted_n"] == CAP_H} for a in (BASE, N1, N2)}
    long_set = [t for t in order if all(t in at_cap[a] for a in (BASE, N1, N2))]
    PL = len(long_set)
    if not long_set or PL < Q2_MIN:
        raise SystemExit(f"{PL} prompts at which every #33778 request reached the cap")

    print("# Phase I: predictions and planning figures\n")
    print("Written by `analysis/i_predictions.py`. A derivation, not evidence; every input is named "
          "where it is read.\n")

    print("## Inputs from Phase H\n")
    print(f"`{RUN_H}`: {P_ALL} prompts, {B_H} blocks, every request of `{BASE}`, `{N1}`, `{N2}` and "
          f"`{N2_STOCK}` counted, each arm's length for a prompt the same in every block.\n")
    print("| arm | prompts at the 512-token cap | mean tokens | median rate, tok/s, at the cap | tokens a step |")
    print("|---|---|---|---|---|")
    for a in (BASE, N1, N2):
        rs = [rows[(a, b, t)] for t in order for b in blocks]
        capr = [r["predicted_n"] / r["predicted_ms"] * 1000 for r in rs if r["predicted_n"] == CAP_H]
        tps = f"{tokens_a_step(rows, a, order, blocks):.3f}" if a != BASE else "1"
        print(f"| `{a}` | {len(at_cap[a])} | {st.mean(r['predicted_n'] for r in rs):.1f} | "
              f"{st.median(capr):.1f} | {tps} |")
    kinds = sorted(set(kind.values()))
    print(f"\nThe long set: the {PL} prompts at which all three arms reached the cap in every block, "
          "fixed by Phase H's data before Phase I runs. By kind: "
          + ", ".join(f"{kd} {sum(kind[t] == kd for t in long_set)}" for kd in kinds) + ".")
    print("\nIts prompts, in the prompt file's order: " + ", ".join(f"`{t}`" for t in long_set) + ".")

    print("\n## The server and the request limit\n")
    pt_max = max(r["usage_prompt_tokens"] for r in rows.values())
    slow = min(r["predicted_n"] / r["predicted_ms"] * 1000 for r in rows.values())
    print(f"- The longest prompt in Phase H was {pt_max} tokens; with a response of {CAP:,} it needs "
          f"{pt_max + CAP:,} of the {CTX:,}-token context.")
    print(f"- The slowest request in Phase H decoded at {slow:.1f} tok/s; {CAP:,} tokens at that rate take "
          f"{CAP / slow:.1f} s, {HANG_S / (CAP / slow):.1f} times within {HANG_S} s.")

    print("\n## The K/V cache and the position in a response\n")
    print(f"Phase B (`{B_REPORT}`): q8_0 decode at 16,384 tokens of context ran at {ret16k:.4f} of the rate "
          f"at 0. With a token's time linear in the context, k = {k:.3e} a token. A token in tokens 513 to "
          f"2,048 of a response then takes, at Phase H's median prompt of "
          f"{st.median(r['usage_prompt_tokens'] for r in rows.values()):.0f} tokens, "
          f"{kv_factor(k, st.median(r['usage_prompt_tokens'] for r in rows.values()), CAP_H + 1, CAP):.4f} "
          "times its time in tokens 1 to 512.")

    # ---- variances
    print("\n## Planning variances (Phase H, by prompt and block)\n")
    comps = {
        "KN": ("stand-in for the known negative: the two builds' depth-2 arms, the same text in every pair",
               N2, N2_STOCK, order),
        "K": ("Phase H's known negative: the two builds' baselines", BASE, H.BASE[H.STOCK], order),
        "PC1": ("depth 1 against the baseline", N1, BASE, order),
        "PC2": ("depth 2 against the baseline", N2, BASE, order),
        "CH": ("depth 1 against depth 2", N1, N2, order),
        "PC1L": ("depth 1 against the baseline, the long set", N1, BASE, long_set),
        "PC2L": ("depth 2 against the baseline, the long set", N2, BASE, long_set),
        "CHL": ("depth 1 against depth 2, the long set", N1, N2, long_set),
    }
    c = {key: components(rows, a, b, ps, blocks) for key, (_, a, b, ps) in comps.items()}
    print("| key | contrast | P | B | estimate | s2_prompt | s2_block | s2_resid |")
    print("|---|---|---|---|---|---|---|---|")
    for key, (what, *_r) in comps.items():
        v = c[key]
        print(f"| {key} | {what} | {v['P']} | {v['B']} | {math.exp(v['m']):.4f} | {v['sp']:.3e} | "
              f"{v['sb']:.3e} | {v['se']:.3e} |")
    print("\nNegative components are taken as 0 in the planning figures. Nothing has measured a window "
          "of a response: the window comparison (question 2) is the change in MTP's gain from the first "
          "window to a later one within the same request pairs, and its terms are taken as twice those of "
          "PC1L and PC2L, the two windows treated as independent (the upper stand-in), or the same with no "
          "prompt term (the lower stand-in: the change in gain alike at every prompt). Neither is an "
          "estimate: the block term should largely cancel within an arm-run, and how much the change in "
          "gain varies between prompts is unknown.")

    # ---- precision
    print("\n## Precision by blocks (B), in per cent of the ratio\n")
    print(f"The known negative's 90 % interval, blocks only, over {P_ALL} prompts (KN, and K for "
          f"comparison); the positive control's {100 * PC_LEVEL:.1f} % half-width, depth 1 / depth 2; "
          f"the choice's one-sided {100 * CHOICE_ONE_SIDED:.0f} % bound above its estimate over {P_ALL} prompts "
          f"and over the long set "
          f"({PL}); the window comparison's {100 * Q2_LEVEL:.2f} % half-width at {Q2_MIN} and {PL} prompts, "
          "upper stand-in (lower stand-in); "
          f"the session difference's {100 * Q3_LEVEL:.1f} % half-width against Phase H's {B_H} blocks, "
          "depth 2 against the baseline / depth 1 against depth 2, paired by prompt (and unpaired).\n")
    print("| B | known negative KN (K) | positive control | choice, all / long set | window, "
          f"{Q2_MIN} / {PL} prompts, depth 1 / depth 2 | session difference, paired (unpaired) |")
    print("|---|---|---|---|---|---|")
    for B in DESIGN_B:
        kn = HP.pct(HP.blocks_only_half_width(c["KN"], P_ALL, B, KN_LEVEL))
        kk = HP.pct(HP.blocks_only_half_width(c["K"], P_ALL, B, KN_LEVEL))
        pc = " / ".join(HP.pct(HP.half_width(c[x], P_ALL, B, PC_LEVEL)) for x in ("PC1", "PC2"))
        ch = " / ".join(HP.pct(HP.half_width(c[x], p, B, CHOICE_TWO_SIDED)) for x, p in (("CH", P_ALL), ("CHL", PL)))
        w = "; ".join(" / ".join(f"{HP.pct(HP.half_width(doubled(c[x]), p, B, Q2_LEVEL))} "
                                 f"({HP.pct(HP.half_width(doubled(c[x], False), p, B, Q2_LEVEL))})"
                                 for x in ("PC1L", "PC2L")) for p in (Q2_MIN, PL))
        se = " / ".join(f"{HP.pct(session_half_width(c[x], P_ALL, B, B_H, Q3_LEVEL, True))} "
                        f"({HP.pct(session_half_width(c[x], P_ALL, B, B_H, Q3_LEVEL, False))})" for x in ("PC2", "CH"))
        print(f"| {B} | {kn} ({kk}) | {pc} | {ch} | {w} | {se} |")
    B = CHOSEN_B
    off = {x: HP.half_width(c[x], p, B, CHOICE_TWO_SIDED) for x, p in (("CH", P_ALL), ("CHL", PL))}
    thr = {x: NEAR * math.exp(-o) for x, o in off.items()}
    mde_w = {x: f"{HP.pct(HP.mde(doubled(c[x]), PL, B, Q2_LEVEL))} ({HP.pct(HP.mde(doubled(c[x], False), PL, B, Q2_LEVEL))})"
             for x in ("PC2L", "PC1L")}
    print(f"\nAt B = {B}: depth 1 is shown more than 2 % slower than depth 2 (its one-sided "
          f"{100 * CHOICE_ONE_SIDED:.0f} % upper bound "
          f"below {NEAR}) when its point estimate is below about {thr['CH']:.4f} over all {P_ALL} prompts and "
          f"{thr['CHL']:.4f} over the long set. The window "
          f"comparison over the long set detects, with probability {HP.POWER:.2f}, a change in MTP's gain of "
          f"{mde_w['PC1L']} at depth 1 and {mde_w['PC2L']} at depth 2, upper stand-in (lower stand-in).")

    # ---- cost
    print("\n## Cost\n")
    print(f"From Phase H's run: an arm-run took {arm_over:.1f} s beyond its requests (server start, warm-up, "
          f"teardown), and a request {req_over:.3f} s beyond its decode (prompt processing and HTTP), over a "
          f"square of {span:,.0f} s. Each arm-run sends the {P_ALL} prompts; a response Phase H cut at the cap "
          f"runs to {CAP:,} tokens (the most it can), one that stopped before it is the same response; the "
          f"non-streamed arm costs what `{N2}` does. Scenario a is the fastest past 512 tokens, c the slowest; "
          f"the lower line has every response stop at 512.\n")
    print("| scenario | baseline / depth 1 / depth 2, min an arm-run | a block, min | " +
          " | ".join(f"B = {b}, h" for b in DESIGN_B) + " |")
    print("|---|---|---|" + "---|" * len(DESIGN_B))
    cost = {}
    for sc, length in (("lower", CAP_H), ("a", CAP), ("c", CAP)):
        per = {}
        for a in (BASE, N1, N2):
            t = 0.0
            for tag in order:
                for b in blocks:
                    t += modelled(rows, a, b, tag, "a" if sc == "lower" else sc, k, length)[1] / 1000 + req_over
            per[a] = t / B_H + arm_over
        block = per[BASE] + per[N1] + 2 * per[N2]
        cost[sc] = block
        print(f"| {sc} | " + " / ".join(f"{per[a] / 60:.1f}" for a in (BASE, N1, N2)) + f" | {block / 60:.1f} | "
              + " | ".join(f"{b * block / 3600:.2f}" for b in DESIGN_B) + " |")
    fits = [b for b in DESIGN_B if b * cost["c"] / 3600 <= BUDGET_H[1]]
    print(f"\nThe design: B = {B}, one {len(ARMS)} x {len(ARMS)} Williams square, {len(ARMS) * B * P_ALL:,} requests; "
          f"{B * cost['a'] / 3600:.2f} h in scenario a and {B * cost['c'] / 3600:.2f} h in c, with every response "
          f"Phase H cut running to {CAP:,} tokens, before the pilot, crashes and retries. "
          f"The largest B within {BUDGET_H[1]:.0f} h in scenario c: {max(fits) if fits else 'none'}.")

    # ---- predictions
    print("\n## The model's ratios over whole responses\n")
    print("Each scenario applied to Phase H's requests block by block, the K/V factor on every token past "
          "512, then Phase H's estimator (mean over blocks, then over prompts). Scenario a gives Phase H's "
          "own estimates wherever both responses reached the cap or both stopped before it.\n")
    for sc, what in SCENARIOS.items():
        print(f"- {sc}: {what}")
    print("\n| comparison | prompts | a | b | c |")
    print("|---|---|---|---|---|")
    rng = {}
    for label, a, b_, ps in (("depth 1 over the baseline", N1, BASE, order),
                             ("depth 2 over the baseline", N2, BASE, order),
                             ("depth 1 over depth 2", N1, N2, order),
                             ("depth 1 over depth 2, the long set", N1, N2, long_set)):
        v = {sc: model_estimate(rows, a, b_, ps, blocks, sc, k) for sc in SCENARIOS}
        rng[label] = (min(v.values()), max(v.values()), v)
        print(f"| {label} | {len(ps)} | " + " | ".join(f"{v[sc]:.4f}" for sc in SCENARIOS) + " |")
    print(f"\nAgainst the thresholds at B = {B} ({thr['CH']:.4f} over all prompts, {thr['CHL']:.4f} over "
          "the long set), the choice shows depth 1 more than 2 % slower:")
    for label, key in (("depth 1 over depth 2", "CH"), ("depth 1 over depth 2, the long set", "CHL")):
        v = rng[label][2]
        print(f"- {label}: " + "; ".join(f"{sc} {'yes' if v[sc] < thr[key] else 'no'}" for sc in SCENARIOS))
    sa, sl = (HP.plan(c[x], p, B) for x, p in (("CH", P_ALL), ("CHL", PL)))
    # the 100 prompts' mean holds the long set's mean with weight PL / P_ALL; the rest of the
    # prompts and the per-request residual taken as independent of it, the block term left out
    rho = min(PL / P_ALL * sl[0] / sa[0], 0.999)
    qa, ql = (A.t_quantile(CHOICE_ONE_SIDED, s_[1]) for s_ in (sa, sl))
    p_two = {}
    print(f"\nHow likely the two-set rule is to give depth 2, at B = {B} and the one-sided "
          f"{100 * CHOICE_ONE_SIDED:.0f} % bound, if each scenario's ratios are the true ones: each estimate taken "
          f"as normal about its true log ratio with the planning standard error ({100 * sa[0]:.2f} % over "
          f"{P_ALL} prompts, {100 * sl[0]:.2f} % over the long set), the two correlated through the long set's "
          f"prompts, which the {P_ALL} include: correlation {rho:.2f}, the long set's share of the {P_ALL} "
          "times the ratio of its error to theirs, an approximation that takes the other prompts as "
          "independent of the long set and leaves out the small block term the two share.\n")
    print("| scenario | shown over the 100 prompts | shown over the long set | both: depth 2 |")
    print("|---|---|---|---|")
    for sc in SCENARIOS:
        za = (math.log(NEAR) - qa * sa[0] - math.log(rng["depth 1 over depth 2"][2][sc])) / sa[0]
        zl = (math.log(NEAR) - ql * sl[0] - math.log(rng["depth 1 over depth 2, the long set"][2][sc])) / sl[0]
        p_two[sc] = phi2(za, zl, rho)
        print(f"| {sc} | {phi(za):.3f} | {phi(zl):.3f} | {p_two[sc]:.3f} |")
    need = NEAR * math.exp(-(ql + norm_quantile(HP.POWER)) * sl[0])
    print(f"\nThe long set is shown with probability {HP.POWER:.2f} when its true ratio is {need:.4f} or below; "
          f"over the {P_ALL} prompts every scenario is shown with a probability near 1, so the two-set rule's "
          "chance is close to the long set's alone.")

    print("\n## The window comparison under the K/V model\n")
    pt_l = st.median(rows[(BASE, b, t)]["usage_prompt_tokens"] for t in long_set for b in blocks)
    mids = [(lo + hi) / 2 for lo, hi in WINDOWS]
    print(f"Over the long set: median prompt {pt_l:.0f} tokens; window midpoints "
          + ", ".join(f"{m:.1f}" for m in mids) + ". MTP's gain in a later window over its gain in the first, "
          "with Phase H's tokens a step and gain at the cap over the long set and nothing else changing "
          "with position:\n")
    print("| depth | tokens a step | gain, window 1 | window 2 over 1 | window 3 over 1 |")
    print("|---|---|---|---|---|")
    q2 = []
    for n, arm, key in ((1, N1, "PC1L"), (2, N2, "PC2L")):
        tau = tokens_a_step(rows, arm, long_set, blocks)
        gain = math.exp(c[key]["m"])
        kd = [k * (pt_l + m) for m in mids]
        w = [(window_gain(tau, gain, kd[0], kd[i], 1), window_gain(tau, gain, kd[0], kd[i], n + 1)) for i in (1, 2)]
        q2 += [x for pair in w for x in pair]
        print(f"| {n} | {tau:.3f} | {gain:.4f} | " + " | ".join(f"{lo:.4f} to {hi:.4f}" for hi, lo in w) + " |")
    print("\nThe first figure of each range has the step pay for the K/V cache once for each verified position "
          "(N + 1), the second once for the step. The model sees only the cache's growth; a change in what "
          "the model writes later in a response is not in it.")

    print("\n## Phase H's figures for the second session\n")
    h_pc2 = h_estimate(rows, N2, BASE, order, blocks, H_POS_LEVEL)
    h_ch = h_estimate(rows, N1, N2, order, blocks, H.CHOICE_LEVEL)
    print(f"Phase H, the #33778 build, {P_ALL} prompts and {B_H} blocks: `{N2}` over `{BASE}` "
          f"{math.exp(h_pc2['m']):.4f} ({100 * H_POS_LEVEL:.2f} %: {math.exp(h_pc2['lo']):.4f} to "
          f"{math.exp(h_pc2['hi']):.4f}); `{N1}` over `{N2}` {math.exp(h_ch['m']):.4f} (one-sided 97.5 % upper "
          f"bound {math.exp(h_ch['hi']):.4f}).")
    ch_a = {s: v[0] / v[1] for s, v in sess.items()}
    moved = {"depth 2 over no speculation": abs(math.log(sess["A2"][1] / sess["A"][1])),
             "depth 1 over depth 2": abs(math.log(ch_a["A2"] / ch_a["A"]))}
    print(f"Phase A and A2, the same design on two days: depth 1 {sess['A'][0]:.4f} and {sess['A2'][0]:.4f}, "
          f"depth 2 {sess['A'][1]:.4f} and {sess['A2'][1]:.4f}, depth 1 over depth 2 {ch_a['A']:.4f} and "
          f"{ch_a['A2']:.4f}. The two ratios question 3 compares moved by "
          + " and ".join(f"{100 * (math.exp(v) - 1):.3f} % ({k})" for k, v in moved.items())
          + f"; at most {100 * (math.exp(max(moved.values())) - 1):.2f} %.")

    print("\n## Predictions, as registered\n")
    r2 = D.round2
    print("Ranges are of point estimates rounded to two decimals, half up (analysis/d_report.py's round2).\n")
    print(f"1. The known negative's 90 % interval lies inside {1 - EQUIV:.2f} to {1 + EQUIV:.2f} (half-width "
          f"about {HP.pct(HP.blocks_only_half_width(c['KN'], P_ALL, B, KN_LEVEL))} at B = {B} with the "
          "stand-in's terms).")
    print(f"2. Both MTP arms are faster than the baseline over whole responses ({100 * PC_LEVEL:.1f} % "
          "interval above 1) and eligible (lower bound above 1.01).")
    print("3. Over whole responses, " + "; ".join(
        f"{lab} rounds to {r2(rng[lab][0])} to {r2(rng[lab][1])}" for lab in
        ("depth 1 over the baseline", "depth 2 over the baseline", "depth 1 over depth 2",
         "depth 1 over depth 2, the long set")) + " (scenarios a to c).")
    depth1 = sum(p_two[sc] < 0.5 for sc in SCENARIOS) * 2 > len(SCENARIOS)
    print(f"4. Over all {P_ALL} prompts the choice shows depth 1 more than 2 % slower than depth 2; over the "
          f"long set it {'does not' if depth1 else 'does'}, so the two-set rule gives depth "
          f"{1 if depth1 else 2} (depth 2 with probability " + ", ".join(f"{p_two[sc]:.3f} in {sc}" for sc in SCENARIOS)
          + ").")
    print(f"5. MTP's gain in windows 2 and 3 over window 1, at each depth, rounds to {r2(min(q2))} to "
          f"{r2(max(q2))}, and no change is shown either way.")
    print(f"6. On the first window, `{N2}` over `{BASE}` rounds to {r2(math.exp(h_pc2['m']))} and `{N1}` over "
          f"`{N2}` to {r2(math.exp(h_ch['m']))}, as in Phase H; Phase H's verdicts recur; for neither ratio is "
          "window 1 shown to differ from Phase H's.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
