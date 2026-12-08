"""Phase H (#33778 against the registered build): predictions and planning figures.

    python3 analysis/h_predictions.py > analysis/h_predictions_output.md

Nothing here is measured. Every input is read from a file this repository
commits, or is a figure quoted below from upstream with its source; the script
stops if a file lacks the line it reads. Every output is a derivation under the
assumptions stated with it, not evidence.

The model is Phase A's (analysis/a_predictions.py): an MTP step at depth N
yields tau(N) tokens, tau(N) = 1 + q_0 + ... + q_{N-1}, where q_k is the share
of steps whose draft position k was accepted, and costs c(N) plain-token times;
the decode-rate ratio to no speculation is tau(N) / c(N). #33778 changes the
MTP head's input norm. It adds no step and no pass, so c(N) is taken as
unchanged, and its effect on the decode rate at depth N is tau'(N) / tau(N).

Upstream figures, quoted from the pages as read on 2026-12-08 (arrows, the
multiplication sign and bold written plainly):

- #33723 (https://github.com/ggml-org/llama.cpp/issues/33723), BF16 PyTorch
  evaluation of the MTP layer on a 199-token trajectory, MTP3, 123 rounds:
  "Per-stream grouped (`2048 x 4`) ... 59.9% (`96.7% / 60.2% / 22.8%`)" and
  "Global (`8192`) ... 62.3% (`96.7% / 62.6% / 27.6%`)". The three are read as
  q_0, q_1, q_2: their mean is the stated average (checked below).
- #33723, a 3,730-token C++ verbatim copy-edit workload, MTP3: "`pos 1`
  acceptance from 61.4% -> 70.2%, `pos 2` from 23.5% -> 29.5%, and accepted
  tokens/round from 2.73 -> 3.00". Position 0 is not given; it is taken as
  unchanged, as the BF16 table and the pull request say. With it unchanged the
  per-position figures add 0.148 accepted tokens a round, not the 0.27 the
  last figure states; the per-position figures are used.
- #33778 (https://github.com/ggml-org/llama.cpp/pull/33778), llama.cpp,
  Qwen4-35B-A3B Q4_K_M, draft-mtp at depth 3: "draft acceptance on a code
  copy/edit workload goes from 66.8% to 73.2% (from 46.0% to 47.5% on mixed
  chat). Depth 1 is unchanged, since step 0 is fed by the trunk." At
  a274a3948 the head's input norm also applies at step 0 (src/models/
  qwen4exp.cpp, graph_mtp), and the BF16 table's step-0 decode NLL moves
  (0.1136 to 0.1019) while q_0 stays at 96.7 % of 123 rounds; depth 1 is
  therefore taken as unchanged within one round in 123.

These figures were measured on a GB10 with Q4_K_M (#33778) and on the
unquantised BF16 model (#33723), not on this card or with UD-IQ4_XS. The
check that #33723's three shares average to its stated figure holds whether
they are unconditional shares (q_0, q_1, q_2, as read here) or not, so it
cannot tell the two readings apart: if they were conditional rates (q_1 given
q_0, q_2 given q_1), q_1's relative change would be the same, since q_0 does
not change, and only the share of the depth-3 gain that falls on position 1
would differ, which moves derivation c alone.

Planning variances come from the counted cells of Phases A, A2 and E
(results/a_20261205_144004, results/a2_20261206_172812,
results/e1_20261207_065552, read with analysis/a_report.py's and
analysis/d_report.py's loaders; in a git work tree the script refuses a run
directory holding a file git does not track or a tracked file that was
modified). For a contrast's per-(prompt, block) log ratios x = mu + a_p + b_b
+ e, the two-way mean squares give s2_prompt, s2_block and s2_resid; Phase A's
estimator then has standard error sqrt(s2_prompt / P + s2_block / B +
2 s2_resid / (P B)) with P prompts and B blocks, and Welch-Satterthwaite
degrees of freedom as a_report.combined computes them.

Python 3 standard library only.
"""
from __future__ import annotations

import json
import math
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402

A_MORE = "analysis/a_more_a_20261205_144004.md"
A_REPORT = "analysis/a_report_a_20261205_144004.md"
G_MORE = "analysis/g_more_g1_20261208_110258.md"
G_REPORT = "analysis/g_report_g1_20261208_110258.md"
RUNS_A = ("results/a_20261205_144004", "results/a2_20261206_172812")
RUN_E = "results/e1_20261207_065552"
PROMPTS = "bench/prompts/h_prompts.jsonl"

# #33723's BF16 table (q_0, q_1, q_2 in %, 123 rounds) and the stated averages
BF16 = {"per-stream": ((96.7, 60.2, 22.8), 59.9), "global": ((96.7, 62.6, 27.6), 62.3)}
BF16_ROUNDS = 123
# #33723's copy-edit workload: (q_1, q_2) in %, before and after
COPY_EDIT = ((61.4, 23.5), (70.2, 29.5))
# #33778's depth-3 acceptance (accepted over drafted), in %, before and after
PR_DEPTH3 = {"mixed chat": (46.0, 47.5), "code copy/edit": (66.8, 73.2)}

ARMS = ("baseline", "spec-mtpe-n1", "spec-mtpe-n2",
        "baseline-pr33778", "spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778")
DESIGN_P = (40, 60, 80, 100, 120)
DESIGN_B = (6, 12)
CHOSEN = (100, 6)               # ten kinds of ten prompts; one 6 x 6 Williams square
ALPHA = 0.05
POWER = 0.80
EQUIV = 0.01                    # the known negative: the two baselines within +/-1 %
NEAR = 0.98                     # Phase A's rule: shown more than 2 % slower
GEN = 512
OVERHEAD_ARMRUN = 30.0          # s: start, warm-up, teardown; as analysis/g_predictions.py assumes


# ------------------------------------------------------------- reading ----
def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def grab(rel: str, pattern: str, flags: int = re.M) -> re.Match:
    m = re.search(pattern, read(rel), flags)
    if not m:
        raise SystemExit(f"{rel}: no line matches {pattern!r}")
    return m


def untracked_or_modified(rel: str) -> list[str]:
    """Files under rel that git does not track, or tracks and finds modified. Outside
    a git work tree of its own (a copy of the tracked files, as tests/mutate.py
    makes), none: every file there was tracked, as analysis/g_predictions.py's
    `tracked` reads it."""
    try:
        top = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
                             capture_output=True, check=True, text=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise OSError("ROOT is not the top of its own work tree")
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--others", "--modified",
                              "--exclude-standard", "--", rel], capture_output=True, check=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    return [x for x in out.stdout.splitlines() if x]


def phase_a():
    """Phase A's per-position shares, tokens a step, ratios and step costs, and the
    category means of its ratio at depths 1 and 2."""
    q = {}
    acc = {}
    for n in (1, 2, 3):
        m = grab(A_MORE, rf"^- spec-mtpe-n{n}: (.*); acceptance, accepted over drafted, ([0-9.]+)$")
        q[n] = [float(x) for x in re.findall(r"([0-9.]+) \(", m.group(1))]
        acc[n] = float(m.group(2))
    rows = {a: tuple(float(x) for x in v) for a, *v in re.findall(
        r"^\| (spec-mtpe-n[12]) \| \d+ \| \d+ \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|",
        read(A_MORE), re.M)}
    if set(rows) != {"spec-mtpe-n1", "spec-mtpe-n2"}:
        raise SystemExit(f"{A_MORE}: the step table does not give depths 1 and 2")
    tau = {n: rows[f"spec-mtpe-n{n}"][1] for n in (1, 2)}        # (n - 1) / steps
    ratio = {n: rows[f"spec-mtpe-n{n}"][3] for n in (1, 2)}
    cost = {n: rows[f"spec-mtpe-n{n}"][4] for n in (1, 2)}       # n / steps / ratio
    sec = read(A_REPORT).split("## By category", 1)
    if len(sec) != 2:
        raise SystemExit(f"{A_REPORT}: no section 'By category'")
    cats = {c: (float(a), float(b)) for c, a, b in
            re.findall(r"^\| ([a-z]+) \| ([0-9.]+) \| ([0-9.]+) \| [0-9.]+ \| [0-9.]+ \|$",
                       sec[1].split("\n## ", 1)[0], re.M)}
    if len(cats) != 8:
        raise SystemExit(f"{A_REPORT}: the category table does not give eight categories")
    return q, tau, ratio, cost, cats, acc


def prompt_set() -> tuple[int, int]:
    """(prompts, kinds) in the committed prompt file."""
    rows = [json.loads(x) for x in read(PROMPTS).split("\n") if x]
    return len(rows), len({r["kind"] for r in rows})


def phase_g():
    """Phase G at 1,024 tokens (stock clocks): a plain token's time, and the two
    depths' ratios to no speculation and tokens a step."""
    plain = float(grab(G_MORE, r"^\| baseline \| 1,024 \| \d+ \| ([0-9.]+) \|").group(1))
    ratio = {n: float(grab(G_REPORT, rf"^\| positive \| spec-mtpe-n{n} \| 1,024 \| \d+ \| \d+ \| ([0-9.]+) \|").group(1))
             for n in (1, 2)}
    tau = {n: float(grab(G_MORE, rf"^- spec-mtpe-n{n} 1,024: acceptance \d+/\d+ \([0-9.]+\), "
                                 r"tokens a step ([0-9.]+)$").group(1)) for n in (1, 2)}
    return plain, ratio, tau


# ------------------------------------------------------------ variances ----
def log_tau(r: dict) -> float:
    n, acc = r["predicted_n"], r.get("draft_n_accepted") or 0
    return math.log((n - 1) / (n - 1 - acc))


def components(cells: dict, a: str, b: str, reps, f) -> dict | None:
    """Two-way mean squares of f(a) - f(b) over the kept prompts and the blocks
    where both counted: s2_prompt, s2_block, s2_resid (negative estimates kept
    as computed; `plan` clamps them at 0)."""
    tags = [r["tag"] for r in next(iter(cells.values()))["rows"]]
    short = {r["tag"] for res in cells.values() for r in res["rows"]
             if r["predicted_n"] < A.MIN_TOKENS or r.get("finish_reason") not in ("length", "stop")}
    use = [t for t in tags if t not in short]
    bl = [r for r in reps if (r, a) in cells and (r, b) in cells]
    if len(bl) < 2:
        return None
    x = {(r, t): f(D.row_of(cells, r, a, t)) - f(D.row_of(cells, r, b, t)) for r in bl for t in use}
    P, B = len(use), len(bl)
    g = st.mean(x.values())
    rm = {t: st.mean(x[(r, t)] for r in bl) for t in use}
    cm = {r: st.mean(x[(r, t)] for t in use) for r in bl}
    msp = B * sum((rm[t] - g) ** 2 for t in use) / (P - 1)
    msb = P * sum((cm[r] - g) ** 2 for r in bl) / (B - 1)
    mse = sum((x[(r, t)] - rm[t] - cm[r] + g) ** 2 for r in bl for t in use) / ((P - 1) * (B - 1))
    return {"P": P, "B": B, "m": g, "sp": (msp - mse) / B, "sb": (msb - mse) / P, "se": mse}


def load_runs():
    """{run name: (cells, blocks)} for A, A2 and E, from tracked files only."""
    out = {}
    for rel in (*RUNS_A, RUN_E):
        bad = untracked_or_modified(rel)
        if bad:
            raise SystemExit(f"{rel}: holds files git does not track or that were modified "
                             f"({len(bad)}, first {bad[0]}); the planning figures read tracked results only")
    for rel in RUNS_A:
        _, _, cells, *_ = A.load(ROOT / rel)
        out[Path(rel).name] = (cells, range(A.REPEATS))
    data, problems = D.load(ROOT / RUN_E)
    if data is None:
        raise SystemExit(f"{RUN_E}: {problems}")
    out[Path(RUN_E).name] = (data["cells"], range(data["repeats"]))
    return out


SCENARIOS = {
    # name: (what it stands for, arm, against, quantity, runs)
    "K": ("the two baselines: baseline-b against baseline", "baseline-b", "baseline", "rate", "AA2E"),
    "PC1": ("depth 1 against no speculation", "spec-mtpe-n1", "baseline", "rate", "AA2E"),
    "PC2": ("depth 2 against no speculation", "spec-mtpe-n2", "baseline", "rate", "AA2E"),
    "S1": ("two MTP arms whose drafts differ by depth: depth 2 against depth 1", "spec-mtpe-n2",
           "spec-mtpe-n1", "rate", "AA2E"),
    "S1tau": ("the same, tokens a step", "spec-mtpe-n2", "spec-mtpe-n1", "tau", "AA2E"),
    "S2": ("two MTP arms of one depth whose drafts differ: spec-mtpe-n2-p30 against spec-mtpe-n2 (E)",
           "spec-mtpe-n2-p30", "spec-mtpe-n2", "rate", "E"),
    "S2tau": ("the same, tokens a step", "spec-mtpe-n2-p30", "spec-mtpe-n2", "tau", "E"),
}
# The #33778 effect family is a difference in differences, (n-pr over baseline-pr)
# less (n over baseline): S1's or S2's terms with the two baselines' terms (K's)
# added to them
DID = {"S1d": ("S1", "K"), "S2d": ("S2", "K")}


def scenario_components(runs) -> dict:
    out = {}
    for key, (_, a, b, qty, which) in SCENARIOS.items():
        f = D.rate if qty == "rate" else log_tau
        names = [n for n in runs if which == "AA2E" or n.startswith("e1_")]
        per = {n: components(runs[n][0], a, b, runs[n][1], f) for n in names}
        if any(v is None for v in per.values()):
            raise SystemExit(f"scenario {key}: a run has fewer than two blocks with both arms")
        out[key] = {"per": per, "mean": {k: st.mean(v[k] for v in per.values()) for k in ("sp", "sb", "se")}}
    for key, (a, b) in DID.items():
        out[key] = {"per": {}, "mean": {k: max(out[a]["mean"][k], 0.0) + max(out[b]["mean"][k], 0.0)
                                        for k in ("sp", "sb", "se")}}
    return out


def plan(c: dict, P: int, B: int) -> tuple[float, float]:
    """(standard error, Welch-Satterthwaite df) of Phase A's estimator with P prompts
    and B blocks, the components clamped at 0."""
    sp, sb, se = (max(c[k], 0.0) for k in ("sp", "sb", "se"))
    vp = (sp + se / B) / P
    vb = (sb + se / P) / B
    s = math.sqrt(vp + vb)
    den = vp ** 2 / (P - 1) + vb ** 2 / (B - 1)
    return s, (s ** 4 / den if den > 0 else P - 1)


def half_width(c: dict, P: int, B: int, level: float) -> float:
    s, df = plan(c, P, B)
    return A.t_quantile(1 - (1 - level) / 2, df) * s


def mde(c: dict, P: int, B: int, level: float) -> float:
    """The true log ratio a two-sided test at `level` detects with probability POWER."""
    s, df = plan(c, P, B)
    return (A.t_quantile(1 - (1 - level) / 2, df) + A.t_quantile(POWER, df)) * s


def blocks_only_half_width(c: dict, P: int, B: int, level: float) -> float:
    """Phase A's noise floor: per block over prompts, a t-interval over blocks."""
    sb, se = max(c["sb"], 0.0), max(c["se"], 0.0)
    return A.t_quantile(1 - (1 - level) / 2, B - 1) * math.sqrt((sb + se / P) / B)


def pct(x: float) -> str:
    return f"{100 * (math.exp(x) - 1):.2f} %"


# ---------------------------------------------------------------- model ----
def depth2_effects(q: dict) -> dict:
    """#33778's tau(2) ratio, from each upstream figure applied to Phase A's q_1 at depth 2."""
    q0, q1 = q[2][0], q[2][1]
    tau2 = 1 + q0 + q1
    ps, gl = BF16["per-stream"][0], BF16["global"][0]
    (c1, c2), (d1, d2) = COPY_EDIT
    rel_bf16 = gl[1] / ps[1]
    rel_copy = d1 / c1
    # the share of the depth-3 gain that falls on position 1, in each #33723 workload
    share_bf16 = (gl[1] - ps[1]) / ((gl[1] - ps[1]) + (gl[2] - ps[2]))
    share_copy = (d1 - c1) / ((d1 - c1) + (d2 - c2))
    out = {
        "a: BF16 trajectory, q_1 x " + f"{rel_bf16:.4f}": 1 + q1 * (rel_bf16 - 1) / tau2,
        "b: C++ copy-edit, q_1 x " + f"{rel_copy:.4f}": 1 + q1 * (rel_copy - 1) / tau2,
    }
    lo, hi = PR_DEPTH3["mixed chat"]
    gain = 3 * (hi - lo) / 100
    for name, share in (("BF16", share_bf16), ("copy-edit", share_copy)):
        out[f"c: #33778's mixed chat at depth 3, +{gain:.3f} a step, position 1's share as in {name} "
            f"({share:.3f})"] = 1 + gain * share / tau2
    return out, {"tau2": tau2, "share_bf16": share_bf16, "share_copy": share_copy}


def main() -> int:
    q, tau_a, ratio_a, cost_a, cats, acc_a = phase_a()
    plain_g, ratio_g, tau_g = phase_g()
    n_prompts, n_kinds = prompt_set()
    if n_prompts != CHOSEN[0]:
        raise SystemExit(f"{PROMPTS} holds {n_prompts} prompts, the design {CHOSEN[0]}")
    print("# Phase H: predictions and planning figures\n")
    print("Written by `analysis/h_predictions.py`. A derivation, not evidence; every input is named "
          "where it is read.\n")

    print("## Inputs\n")
    print(f"Phase A (`{A_MORE}`), share of steps accepting position k, depth 1: "
          + ", ".join(f"{x:.3f}" for x in q[1]) + "; depth 2: " + ", ".join(f"{x:.3f}" for x in q[2]))
    for n in (1, 2):
        print(f"- depth {n}: tokens a step {tau_a[n]:.4f}, ratio to no speculation {ratio_a[n]:.4f}, "
              f"step cost {cost_a[n]:.3f} plain-token times")
    print(f"\nPhase A's ratios by MT-Bench category (`{A_REPORT}`, five prompts each), depth 1 / depth 2:")
    for c, (r1, r2) in sorted(cats.items()):
        print(f"- {c}: {r1:.3f} / {r2:.3f}; depth 1 over depth 2 {r1 / r2:.3f}")
    print(f"\nPhase G at 1,024 tokens, stock clocks (`{G_REPORT}`, `{G_MORE}`): ratio to no speculation "
          f"{ratio_g[1]:.4f} and {ratio_g[2]:.4f}, tokens a step {tau_g[1]:.3f} and {tau_g[2]:.3f}; "
          f"a plain token {plain_g:.3f} ms.")
    print()
    for name, (qs, avg) in BF16.items():
        print(f"#33723 BF16, {name}: q = " + ", ".join(f"{x:.1f}" for x in qs)
              + f" %; their mean {st.mean(qs):.1f} %, stated average {avg:.1f} %")
        if abs(st.mean(qs) - avg) > 0.051:
            raise SystemExit(f"#33723 {name}: the three shares do not average to the stated {avg}")
    (c1, c2), (d1, d2) = COPY_EDIT
    print(f"#33723 copy-edit: q_1 {c1} -> {d1} %, q_2 {c2} -> {d2} %; with q_0 unchanged, "
          f"+{(d1 - c1 + d2 - c2) / 100:.3f} accepted tokens a round")
    for k, (lo, hi) in PR_DEPTH3.items():
        print(f"#33778 at depth 3, {k}: acceptance {lo} -> {hi} %, +{3 * (hi - lo) / 100:.3f} accepted tokens a step")

    print("\n## The #33778 effect, tau'(N) / tau(N), step cost unchanged\n")
    one_round = 1 / round(BF16["per-stream"][0][0] / 100 * BF16_ROUNDS)
    d1_res = q[1][0] * one_round / (1 + q[1][0])
    print(f"Depth 1: q_0 is the same in #33723's BF16 table (96.7 % of {BF16_ROUNDS} rounds), so the model's "
          f"effect is 1.0000. One round more or fewer at position 0, a relative {one_round:.4f} of q_0, applied "
          f"to Phase A's q_0 of {q[1][0]:.3f}, moves tau(1) by +/-{100 * d1_res:.2f} %.")
    eff, info = depth2_effects(q)
    print(f"\nDepth 2, applied to Phase A's q_1 of {q[2][1]:.3f} (tau(2) = {info['tau2']:.4f}):")
    for k, v in eff.items():
        print(f"- {k}: {v:.4f}")
    lo2, hi2 = min(eff.values()), max(eff.values())
    print(f"- range: {lo2:.4f} to {hi2:.4f}")
    lo_cc, hi_cc = PR_DEPTH3["code copy/edit"]
    g_cc = 3 * (hi_cc - lo_cc) / 100
    print(f"\nNot in the range: #33778's code copy/edit gain, +{g_cc:.3f} a step at depth 3, would give "
          f"{1 + g_cc * info['share_bf16'] / info['tau2']:.4f} to {1 + g_cc * info['share_copy'] / info['tau2']:.4f} "
          f"as an absolute change on Phase A's q_1; it starts from an acceptance of {lo_cc} % at depth 3, "
          f"against Phase A's {100 * acc_a[3]:.1f} %, and none of these prompts asks for a copy with edits.")

    print("\n## Each arm's ratio to no speculation\n")
    print("Phase A's category means bound the stock arms: a set of new kinds of prompt is taken to fall "
          "inside the range MT-Bench's eight categories span. The #33778 arms are the stock range times the "
          "effect's range. Measured with the clock offsets; ratios are assumed to carry over to stock clocks, "
          "as in Phase G.\n")
    print("| arm | at Phase A's ratio | range |")
    print("|---|---|---|")
    r1 = [v[0] for v in cats.values()]
    r2 = [v[1] for v in cats.values()]
    rng = {"spec-mtpe-n1": (min(r1), max(r1)), "spec-mtpe-n2": (min(r2), max(r2)),
           "spec-mtpe-n1-pr33778": (min(r1), max(r1)),
           "spec-mtpe-n2-pr33778": (min(r2) * lo2, max(r2) * hi2)}
    mid = {"spec-mtpe-n1": ratio_a[1], "spec-mtpe-n2": ratio_a[2], "spec-mtpe-n1-pr33778": ratio_a[1],
           "spec-mtpe-n2-pr33778": (ratio_a[2] * lo2, ratio_a[2] * hi2)}
    for a, (lo, hi) in rng.items():
        m = mid[a]
        ms = f"{m[0]:.4f} to {m[1]:.4f}" if isinstance(m, tuple) else f"{m:.4f}"
        print(f"| `{a}` | {ms} | {lo:.4f} to {hi:.4f} |")

    print("\n## Planning variances (Phases A, A2, E)\n")
    runs = load_runs()
    comps = scenario_components(runs)
    print("| key | contrast | run | P | B | estimate | s2_prompt | s2_block | s2_resid |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, v in comps.items():
        if key in DID:
            continue
        for n, c in v["per"].items():
            print(f"| {key} | {SCENARIOS[key][0]} | {n} | {c['P']} | {c['B']} | {math.exp(c['m']):.4f} | "
                  f"{c['sp']:.3e} | {c['sb']:.3e} | {c['se']:.3e} |")
    print("\nThe planning components are each key's mean over its runs, negative ones taken as 0. "
          "S1 stands for the #33778 comparisons at their largest, S2 for a change of drafts at one depth; "
          "nothing in this repository has measured two MTP arms of one depth that differ only in the head. "
          "The #33778 effect on the decode rate is taken against each build's own baseline, a difference in "
          "differences; its terms are S1's or S2's with the two baselines' (K's) added: "
          + "; ".join(f"{k}: s2_prompt {v['mean']['sp']:.3e}, s2_block {v['mean']['sb']:.3e}, "
                      f"s2_resid {v['mean']['se']:.3e}" for k, v in comps.items() if k in DID) + ".")

    print("\n## Precision by design (P prompts, B blocks)\n")
    lv_q1 = 1 - ALPHA / 2          # two comparisons
    lv_pc = 1 - ALPHA / 4          # four comparisons
    print(f"Half-widths of the registered intervals and the effect each detects with probability {POWER:.2f} "
          f"(two-sided, at the interval's level), in per cent of the ratio.\n")
    print("| P | B | known negative, 90 %, blocks only | positive control 98.75 %, depth 1 / 2 | "
          "#33778 rate, difference in differences, 97.5 %, S1 / S2 | detected, S1 / S2 | "
          "#33778 tokens a step, arm against arm, 97.5 %, S1 / S2 | "
          "detected, S1 / S2 | depth 1 against 2, one-sided 97.5 % bound above the estimate |")
    print("|---|---|---|---|---|---|---|---|---|")
    m = {k: v["mean"] for k, v in comps.items()}
    for B in DESIGN_B:
        for P in DESIGN_P:
            print(f"| {P} | {B} | {pct(blocks_only_half_width(m['K'], P, B, 0.90))} | "
                  f"{pct(half_width(m['PC1'], P, B, lv_pc))} / {pct(half_width(m['PC2'], P, B, lv_pc))} | "
                  f"{pct(half_width(m['S1d'], P, B, lv_q1))} / {pct(half_width(m['S2d'], P, B, lv_q1))} | "
                  f"{pct(mde(m['S1d'], P, B, lv_q1))} / {pct(mde(m['S2d'], P, B, lv_q1))} | "
                  f"{pct(half_width(m['S1tau'], P, B, lv_q1))} / {pct(half_width(m['S2tau'], P, B, lv_q1))} | "
                  f"{pct(mde(m['S1tau'], P, B, lv_q1))} / {pct(mde(m['S2tau'], P, B, lv_q1))} | "
                  f"{pct(half_width(m['S1'], P, B, 1 - 2 * (ALPHA / 2)))} |")
    P, B = CHOSEN
    off = half_width(m["S1"], P, B, 1 - 2 * (ALPHA / 2))
    thr = NEAR * math.exp(-off)
    print(f"\nThe design: P = {P} (`{PROMPTS}`: {n_prompts} prompts of {n_kinds} kinds), B = {B}. Depth 1 is shown more than 2 % slower than depth 2 when its "
          f"point estimate is below about {thr:.4f} (S1's precision).")

    print("\n## The choice of depth, Phase A's rule\n")
    a_ratio = ratio_a[1] / ratio_a[2]
    g_ratio = ratio_g[1] / ratio_g[2]
    cat_r = [v[0] / v[1] for v in cats.values()]
    print(f"- depth 1 over depth 2, Phase A: {a_ratio:.4f}; Phase G at 1,024: {g_ratio:.4f}; "
          f"MT-Bench categories {min(cat_r):.3f} to {max(cat_r):.3f}")
    print(f"- on the #33778 build, Phase A's divided by the effect at depth 2: {a_ratio / hi2:.4f} to "
          f"{a_ratio / lo2:.4f}")
    print(f"- shown more than 2 % slower at P = {P}, B = {B} below about {thr:.4f}: Phase A's value "
          f"{'is' if a_ratio < thr else 'is not'} below it, Phase G's {'is' if g_ratio < thr else 'is not'}")

    print("\n## Predictions, as registered\n")
    print("Ranges are of point estimates rounded to two decimals, half up (analysis/d_report.py's round2).\n")
    r2 = D.round2
    print(f"1. The two baselines' ratio has a 90 % interval inside {1 - EQUIV:.2f} to {1 + EQUIV:.2f} "
          f"(half-width about {pct(blocks_only_half_width(m['K'], P, B, 0.90))} at this design).")
    print("2. Every MTP arm is faster than its own build's baseline (98.75 % interval above 1).")
    print("3. Each arm's ratio to its own build's baseline rounds to: " + "; ".join(
        f"`{a}` {r2(lo)} to {r2(hi)}" for a, (lo, hi) in rng.items()) + ".")
    print(f"4. #33778 at depth 1: tokens a step and the #33778 effect on the decode rate round to {r2(1 - 0.01)} to {r2(1 + 0.01)} "
          f"(model 1.0000; a relative change of {one_round:.4f} in q_0, one round more or fewer at position 0 in #33723's table, "
          f"would move tau by {100 * d1_res:.2f} %).")
    print(f"5. #33778 at depth 2: tokens a step and the #33778 effect on the decode rate round to {r2(lo2)} to {r2(hi2)} "
          f"(model {lo2:.4f} to {hi2:.4f}).")
    print(f"6. On each build depth 1 is shown more than 2 % slower than depth 2 (the choice's one-sided "
          f"97.5 % upper bound lies below {NEAR}), so that Phase A's rule chooses depth 2 where depth 2 is "
          f"eligible; it is scored on the choice alone. The model puts depth 1 over depth 2 at {a_ratio:.4f} on the stock build "
          f"and {a_ratio / hi2:.4f} to {a_ratio / lo2:.4f} on the #33778 build, against about {thr:.4f} at "
          f"this design's precision (S1).")

    print("\n## Cost\n")
    per_req = {n: GEN * plain_g / 1000 / ratio_g[n] for n in (1, 2)}
    per_req[0] = GEN * plain_g / 1000
    block = 2 * sum(P * per_req[n] + OVERHEAD_ARMRUN for n in (0, 1, 2))
    print(f"Every response taken as {GEN} tokens at Phase G's 1,024-level rates (a plain token "
          f"{plain_g:.3f} ms; ratios {ratio_g[1]:.4f}, {ratio_g[2]:.4f}), prompt processing left out, "
          f"{OVERHEAD_ARMRUN:.0f} s an arm-run: a request {per_req[0]:.2f}, {per_req[1]:.2f} and {per_req[2]:.2f} s; "
          f"a block of six arm-runs {block / 60:.1f} min; {B} blocks {B * block / 3600:.2f} h, "
          f"{len(ARMS) * B * P:,} requests, before crashes and retries.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
