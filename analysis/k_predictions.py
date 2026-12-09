"""Phase K (the power limit and board energy, on the #33778 build): planning
figures and predictions.

    python3 analysis/k_predictions.py > analysis/k_predictions_output.md

Nothing here is measured. Every input is read from a file this repository
commits, or is a figure quoted below with its source, and the script stops if
a file lacks what it reads or a run does not have the shape the figures
assume. Every output is a derivation under the assumptions stated with it, not
evidence.

Inputs:

- Phase H's run, results/h1_20261209_021336, read with analysis/h_report.py's
  loader (`load`, `table`), and its 1 s GPU trace (telemetry.csv, read with
  analysis/d_report.py's `telemetry`), with each request's decode window
  placed as analysis/g_more.py's `windows` places it. Only the #33778 build's
  three arms are used, and only blocks 1 to 5: Phase H's first arm-run ran
  from a cold card (below), and Phase K runs a warm-up arm-run first.
- Phase L1's power block, results/l1_20261205_004021: llama-bench tg128 at
  420, 350, 280 and 220 W, two rounds, with the clock offsets, and the 1 s
  trace of that run.
- Figures quoted from the sibling repository qwen3.8-speculative-decoding-
  rtx3090 (another model, build and host state; constants below, with the file
  each is printed in), and from a probe of this card's energy counter on
  2026-12-09 that no file in this repository records.

Variance terms: for a contrast's per-(prompt, block) log values x = mu + a_p +
b_b + e, the two-way mean squares give s2_prompt, s2_block and s2_resid, as in
analysis/h_predictions.py, whose `plan`, `half_width`, `mde` and `pct` are used
here unchanged.

Python 3 standard library only.
"""
from __future__ import annotations

import bisect
import csv
import datetime as dt
import itertools
import json
import math
import random
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_more as GM  # noqa: E402
import h_predictions as HP  # noqa: E402
import h_report as H  # noqa: E402
import i_predictions as IP  # noqa: E402

RUN_H = "results/h1_20261209_021336"
RUN_L1 = "results/l1_20261205_004021"
PROMPTS = "bench/prompts/h_prompts.jsonl"

ALT = H.ALT
BASE = H.BASE[ALT]
N1, N2 = H.MTP[ALT]
ARMS = (BASE, N1, N2)
DEPTH = {N1: 1, N2: 2}
WARM = (1, 2, 3, 4, 5)                   # Phase H's blocks after its first
LIMITS = (420, 350, 280, 220, 160)       # W, in a descending pass
REF = 420
L1_LIMITS = (420, 350, 280, 220)
SEED = 20261219                          # the arm orders within the blocks
PER_KINDS = (10, 5, 4, 3)                # prompts of each kind in a subset
PASSES = (2, 4, 6)                       # passes, alternately descending and ascending
BUDGET_H = 4.0                           # the run, at beta = 1
CEILING_H = 5.0
FLOOR_S = 30                             # the floor window, with no server and the card at P8
P8_WAIT_S = 60                           # the most the driver waits for P8 before it
VERDICT_P = 0.8                          # a direction is predicted where a verdict is this likely
HANG_S = 120
CAP = H.MAX_TOKENS                       # 512
MIN_L1_SAMPLES = 3

ALPHA = 0.05
KN_LEVEL = 0.90
EQUIV = 0.01                             # the known negative: within 0.99 to 1.01
Q1_RATE_LEVEL = 1 - ALPHA / 12           # three arms x four capped limits
Q1_ENERGY_LEVEL = 1 - ALPHA / 12
Q1_GAIN_LEVEL = 1 - ALPHA / 8            # two depths x four capped limits
Q2_LEVEL = 1 - ALPHA / 10                # two depths x five limits
Q3_LEVEL = 0.95
Q3_TOL = 0.01                            # each limit's mean counter / integral within 0.99 to 1.01
Q3_RUN_TOL = 0.03                        # an arm-run's own ratio within 0.97 to 1.03
TEXT_SAME = 0.98
GAP_S = 0.25                             # the longest gap between field-186 samples a window may hold
EDGE_S = 0.1                             # and how far beyond the window the samples must run
WARM_C = 2                               # the card is warm within this of its working temperature
SHORT_S = 1.0                            # decode windows shorter than this are counted
SHIFT_S = 0.05                           # the window ends' shift read as a described figure

# qwen3.8-speculative-decoding-rtx3090 at 705dc22, Qwen3.8-27B on an RTX 3090 at
# stock clocks, nvidia-smi polled at about 10 Hz and the counter read twice a window:
# docs/PHASES.md, Phase E (450 records at 420, 250 and 150 W, windows of 6 to 45 s)
QWEN38_ARM_MEANS = (-0.149, -0.008)      # %, the counter against the instantaneous field's integral
QWEN38_RECORDS = (-1.229, 0.958)         # %, the same, record by record
# analysis/nvml_polling.txt there: an idle card, 8 s windows, the counter's share kept
QWEN38_KEPT = (("twice a window", 99.0), ("at 1 Hz", 96.2), ("at 10 Hz", 54.4), ("at 100 Hz", 7.4))
QWEN38_LOST_MJ = (("at 1 Hz", 1074.84), ("at 10 Hz", 1441.54), ("at 100 Hz", 342.21))
# this card: analysis/diag/nvml_energy_reads.py's output, the counter's share kept when
# read at the window's two ends only and every 10 s, 1 s and 0.1 s, on the idle card
PROBE = "analysis/diag/nvml_energy_reads_output.txt"
PROBE_CONDITIONS = ("the two ends only", "every 10 s", "every 1 s", "every 0.1 s",
                    "the two ends only, field 186 every 0.1 s")

untracked_or_modified = HP.untracked_or_modified


# ------------------------------------------------------------- reading ----
def tracked_only(rel: str) -> None:
    bad = untracked_or_modified(rel)
    if bad:
        raise SystemExit(f"{rel}: holds files git does not track or that were modified "
                         f"({len(bad)}, first {bad[0]}); the planning figures read tracked results only")


def probe_kept() -> dict:
    """{condition: (median, lowest, highest % kept, the most shortfall a read in J and in ms)}
    from the probe's summary table."""
    tracked_only(PROBE)
    text = (ROOT / PROBE).read_text(encoding="utf-8")
    out = {}
    for c in PROBE_CONDITIONS:
        m = re.search(rf"^\| {re.escape(c)} \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| (-?[0-9.]+) \| "
                      r"(-?[0-9.]+) \|$", text, re.M)
        if not m:
            raise SystemExit(f"{PROBE}: no summary row for the counter read {c}")
        out[c] = tuple(float(x) for x in m.groups())
    return out


def load_h1():
    """Phase H's counted requests of the #33778 build's three arms, {(arm, block, tag): row},
    with the run's table, prompt order, kinds and loader data, after checking the shape the
    figures rest on."""
    tracked_only(RUN_H)
    data = H.load(ROOT / RUN_H)
    tab = H.table(data["attempts"])
    rows = {k: a["row"] for k, a in tab.items() if k[0] in ARMS}
    order = list(data["order"])
    blocks = sorted({k[1] for k in rows})
    if blocks != list(range(H.REPEATS)) or any((a, b, t) not in rows for a in ARMS for b in blocks for t in order):
        raise SystemExit(f"{RUN_H}: the figures need every request of {', '.join(ARMS)} counted")
    if H.left_out(tab):
        raise SystemExit(f"{RUN_H}: prompts left out: {sorted(H.left_out(tab))}")
    if any(len({rows[(a, b, t)]["predicted_n"] for b in blocks}) != 1 for a in ARMS for t in order):
        raise SystemExit(f"{RUN_H}: an arm's response length for a prompt differs between blocks")
    kind = {t: data["meta"][t]["kind"] for t in order}
    return rows, tab, order, blocks, kind, data


def subset(order: list, kind: dict, per_kind: int) -> list:
    """The first `per_kind` prompts of each kind in the prompt file's order (its key order)."""
    kinds = sorted(set(kind.values()))
    if len(kinds) != 10 or any(sum(kind[t] == k for t in order) < per_kind for k in kinds):
        raise SystemExit(f"{PROMPTS}: the subset needs ten kinds of at least {per_kind} prompts each")
    seen: dict = {}
    out = []
    for t in order:
        if seen.get(kind[t], 0) < per_kind:
            out.append(t)
            seen[kind[t]] = seen.get(kind[t], 0) + 1
    return out


def h_trace(tab: dict, data: dict):
    """(1 s samples, their times, {key: (decode window, start of the request)}) of Phase H."""
    samples = D.telemetry(ROOT / RUN_H)
    if not samples:
        raise SystemExit(f"{RUN_H}/telemetry.csv: no samples")
    win = GM.windows({k: a for k, a in tab.items() if k[0] in ARMS}, data["records"])
    return samples, [s["t"] for s in samples], {k: (dw, pre[1]) for k, (dw, pre) in win.items()}


def window_samples(samples, ts, lo, hi) -> list:
    i, j = bisect.bisect_left(ts, lo), bisect.bisect_right(ts, hi)
    if j > i:
        return samples[i:j]
    m = (lo + hi) / 2
    c = min((x for x in (i - 1, i) if 0 <= x < len(samples)), key=lambda x: abs(ts[x] - m))
    return [samples[c]]


def integral(samples, ts, lo, hi) -> float:
    """Joules between lo and hi: the trapezoid of the samples, linear between them and
    held flat beyond the first and the last."""
    def at(t):
        i = bisect.bisect_left(ts, t)
        if i <= 0:
            return samples[0]["w"]
        if i >= len(ts):
            return samples[-1]["w"]
        t0, t1 = ts[i - 1], ts[i]
        return samples[i - 1]["w"] + (samples[i]["w"] - samples[i - 1]["w"]) * (t - t0) / (t1 - t0)
    pts = [(lo, at(lo))] + [(t, s["w"]) for t, s in zip(ts[bisect.bisect_right(ts, lo):bisect.bisect_left(ts, hi)],
                                                        samples[bisect.bisect_right(ts, lo):bisect.bisect_left(ts, hi)])]
    pts.append((hi, at(hi)))
    return sum((w0 + w1) / 2 * (t1 - t0) for (t0, w0), (t1, w1) in zip(pts, pts[1:]))


def l1_invocations() -> dict:
    """{(limit, round): (tg128 rate, start, end of its tg128 window)} for each invocation of
    L1's power block that exited 0 with one tg128 record. The window runs from the test's
    start for its five repetitions and a second more."""
    run = ROOT / RUN_L1
    out = {}
    with open(run / "index.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("block") != "power" or r.get("rc") != "0":
                continue
            tag = f"{int(r['seq']):03d}_{r['block']}_r{r['round']}_{r['name']}.jsonl"
            tg = [j for j in (json.loads(x) for x in (run / tag).read_text(encoding="utf-8").splitlines() if x.strip())
                  if j.get("n_gen") == 128]
            if len(tg) != 1:
                continue
            j = tg[0]
            t0 = dt.datetime.strptime(j["test_time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
            out[(int(r["name"].rstrip("W")), int(r["round"]))] = (j["avg_ts"], t0, t0 + sum(j["samples_ns"]) / 1e9 + 1)
    return out


def l1_power():
    """{(limit, round): (tg128 rate, median 1 s power in its tg128 window, median SM clock,
    samples)} from L1's power block."""
    tracked_only(RUN_L1)
    samples = D.telemetry(ROOT / RUN_L1)
    ts = [s["t"] for s in samples]
    out = {}
    for key, (rate, t0, t1) in l1_invocations().items():
        ss = samples[bisect.bisect_left(ts, t0):bisect.bisect_right(ts, t1)]
        if len(ss) < MIN_L1_SAMPLES:
            continue
        out[key] = (rate, st.median(s["w"] for s in ss), st.median(s["sm"] for s in ss), len(ss))
    want = {(lim, rd) for lim in L1_LIMITS for rd in (1, 2)}
    if set(out) != want:
        raise SystemExit(f"{RUN_L1}: the power block needs a tg128 record with at least {MIN_L1_SAMPLES} 1 s "
                         f"samples at each limit in both rounds; missing {sorted(want - set(out))}")
    return out


# ------------------------------------------------------------ the model ----
def l1_model(l1: dict):
    """(P0 by round, kappa, {(limit, round): beta}, pooled beta at 220 W): the rate taken as
    falling with the power the cap leaves as (kappa L / P0) ** beta once kappa L < P0."""
    p0 = {rd: l1[(REF, rd)][1] for rd in (1, 2)}
    capped = [(lim, rd) for lim in L1_LIMITS for rd in (1, 2) if lim < p0[rd]]
    kappa = st.mean(l1[c][1] / c[0] for c in capped)
    beta = {}
    for lim, rd in capped:
        x = kappa * lim / p0[rd]
        beta[(lim, rd)] = math.log(l1[(lim, rd)][0] / l1[(REF, rd)][0]) / math.log(x)
    low = min(L1_LIMITS)
    if any(beta[(low, rd)] <= 0 for rd in (1, 2)):
        raise SystemExit(f"{RUN_L1}: the tg128 rate at {low} W did not fall below 420 W's in both rounds; "
                         "the model has nothing to scale")
    r_low = st.mean(l1[(low, rd)][0] for rd in (1, 2)) / st.mean(l1[(REF, rd)][0] for rd in (1, 2))
    pooled = math.log(r_low) / math.log(kappa * low / st.mean(p0.values()))
    return p0, kappa, beta, pooled, r_low


def share(lim: float, p0: float, kappa: float) -> float:
    """x: the power the cap leaves over the arm's power at 420 W, at most 1."""
    return min(1.0, kappa * lim / p0)


def schedule(passes: int, seed: int = SEED):
    """[(block, pass, limit, arm order)]. The passes alternate descending and ascending. The
    six orders of the three arms fall in three pairs, an order and its reverse; for each
    limit the pairs are taken in an order drawn with the seed, and within each pair which
    comes first is drawn too. Pass 1 takes the first pair's first order, pass 2 its reverse,
    pass 3 the second pair's first order, and so on."""
    if passes % 2 or not 2 <= passes <= 6:
        raise SystemExit(f"{passes} passes: the schedule needs an even number from 2 to 6")
    rng = random.Random(seed)
    perms = list(itertools.permutations(ARMS))
    pairs = [(p, p[::-1]) for p in perms if p < p[::-1]]
    orders = {}
    for lim in LIMITS:
        ps = pairs[:]
        rng.shuffle(ps)
        seq = []
        for a, b in ps:
            seq += [a, b] if rng.random() < 0.5 else [b, a]
        orders[lim] = seq
    out = []
    for p in range(passes):
        for lim in (LIMITS if p % 2 == 0 else LIMITS[::-1]):
            out.append((len(out) + 1, p + 1, lim, list(orders[lim][p])))
    return out


def check_schedule(sched) -> None:
    """Every limit's mean block is the run's middle; within every limit every arm's mean
    position is the block's middle; 420 W stands first and last."""
    mid = (len(sched) + 1) / 2
    bad = []
    for lim in LIMITS:
        pos = [b for b, _, li, _ in sched if li == lim]
        if abs(st.mean(pos) - mid) > 1e-9:
            bad.append(f"{lim} W at mean block {st.mean(pos)}, not {mid}")
        for a in ARMS:
            ap = [o.index(a) + 1 for _, _, li, o in sched if li == lim]
            if abs(st.mean(ap) - 2) > 1e-9:
                bad.append(f"{a} at {lim} W at mean position {st.mean(ap)}, not 2")
    if sched[0][2] != REF or sched[-1][2] != REF:
        bad.append("420 W does not stand first and last")
    if bad:
        raise SystemExit("the schedule is not balanced: " + "; ".join(bad))


# ------------------------------------------------------------ variances ----
def two_way(x: dict, units: list, blocks: list) -> dict:
    P, B = len(units), len(blocks)
    g = st.mean(x.values())
    rm = {t: st.mean(x[(t, k)] for k in blocks) for t in units}
    cm = {k: st.mean(x[(t, k)] for t in units) for k in blocks}
    msp = B * sum((rm[t] - g) ** 2 for t in units) / (P - 1)
    msb = P * sum((cm[k] - g) ** 2 for k in blocks) / (B - 1)
    mse = sum((x[(t, k)] - rm[t] - cm[k] + g) ** 2 for t in units for k in blocks) / ((P - 1) * (B - 1))
    return {"P": P, "B": B, "m": g, "sp": (msp - mse) / B, "sb": (msb - mse) / P, "se": mse}


def across(single: dict, sp: float = 0.0) -> dict:
    """An across-limit comparison of one arm: two of its arm-runs in one pass, the same text, so
    the block and residual terms are twice the arm's own; the prompt term is sp, 0 unless the
    limit's effect is taken to vary by prompt."""
    return {"sp": sp, "sb": 2 * max(single["sb"], 0.0), "se": 2 * max(single["se"], 0.0)}


def did(sa: dict, sb_: dict, sp: float = 0.0) -> dict:
    """MTP's gain at a limit over its gain at 420 W: four arm-runs, prompt term sp."""
    return {"sp": sp, "sb": 2 * (max(sa["sb"], 0.0) + max(sb_["sb"], 0.0)),
            "se": 2 * (max(sa["se"], 0.0) + max(sb_["se"], 0.0))}


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def kn_hold(single: dict, P: int, equiv: float = EQUIV) -> tuple[float, float]:
    """(90 % half-width over prompts, probability the interval lies within 1 - equiv to
    1 + equiv) for one arm's last 420 W arm-run against its first, with no drift: the
    estimate's offset taken as normal with twice the arm's block term, both tails."""
    hw = A.t_quantile(1 - (1 - KN_LEVEL) / 2, P - 1) * math.sqrt(2 * max(single["se"], 0.0) / P)
    hi, lo = math.log(1 + equiv) - hw, math.log(1 - equiv) + hw
    sd = math.sqrt(2 * max(single["sb"], 0.0) + 2 * max(single["se"], 0.0) / P)
    if hi <= lo:
        return hw, 0.0
    return hw, (1.0 if sd == 0 else phi(hi / sd) - phi(lo / sd))


def shown(c: dict, P: int, B: int, level: float, logm: float) -> float:
    """The probability the interval excludes 1 when the true log ratio is logm."""
    s, df = HP.plan(c, P, B)
    q = A.t_quantile(1 - (1 - level) / 2, df)
    return phi((abs(logm) - q * s) / s) if s > 0 else float(abs(logm) > 0)


# ------------------------------------------------------------------ main ----
class Plan:
    """Phase H's rows and trace, read once, and what each design needs from them."""

    def __init__(self, rows, tab, order, blocks, kind, data, samples, ts, win, l1model):
        self.rows, self.tab, self.order, self.blocks, self.kind, self.data = rows, tab, order, blocks, kind, data
        self.samples, self.ts, self.win = samples, ts, win
        self.p0_l1, self.kappa, self.beta, self.beta_pool, self.r_low = l1model
        self.b_lo = min(self.beta[(220, rd)] for rd in (1, 2))
        self.b_hi = max(self.beta[(220, rd)] for rd in (1, 2))
        self.betas = (self.b_lo, self.beta_pool, self.b_hi)
        self.arm_over, self.req_over, _ = IP.run_overheads({k: a["row"] for k, a in tab.items()}, data)
        self.sets = {pk: subset(order, kind, pk) for pk in PER_KINDS}
        self.p0 = {pk: {a: st.mean(self.wpow(a, b, t) for t in ps for b in WARM) for a in ARMS}
                   for pk, ps in self.sets.items()}
        self.comps = {pk: self.components(ps) for pk, ps in self.sets.items()}

    def lrate(self, a, b, t):
        return D.rate(self.rows[(a, b, t)]) + math.log(1000)

    def wpow(self, a, b, t):
        (lo, hi), _ = self.win[(a, b, t)]
        return st.mean(s["w"] for s in window_samples(self.samples, self.ts, lo, hi))

    def lenergy(self, a, b, t):
        return math.log(self.wpow(a, b, t)) - self.lrate(a, b, t)

    def components(self, ps):
        c = {}
        for f, fn in ((self.lrate, "rate"), (self.lenergy, "energy")):
            for a in (N1, N2):
                c[(fn, a)] = two_way({(t, b): f(a, b, t) - f(BASE, b, t) for t in ps for b in WARM}, ps, list(WARM))
            for a in ARMS:
                c[(fn, a, "own")] = two_way({(t, b): f(a, b, t) for t in ps for b in WARM}, ps, list(WARM))
        return c

    def x(self, pk, a, lim):
        return share(lim, self.p0[pk][a], self.kappa)

    def arm_run_s(self, pk, a, lim, b_, prompts=None):
        rr = self.x(pk, a, lim) ** b_
        return self.arm_over + sum(st.mean(self.rows[(a, b, t)]["predicted_ms"] for b in WARM) / 1000 + self.req_over
                                   for t in (self.sets[pk] if prompts is None else prompts)) / rr

    def warmup_s(self):
        """The warm-up arm-run: the baseline at 420 W over all of Phase H's prompts."""
        return self.arm_run_s(PER_KINDS[0], BASE, REF, 1.0, self.order)

    def hours(self, pk, passes, b_):
        blocks_s = passes * sum(self.arm_run_s(pk, a, lim, b_) for a in ARMS for lim in LIMITS)
        extra = self.warmup_s() + 2 * (P8_WAIT_S + FLOOR_S)
        return (blocks_s + extra) / 3600


def main() -> int:
    rows, tab, order, blocks, kind, data = load_h1()
    samples, ts, win = h_trace(tab, data)
    l1 = l1_power()
    pl = Plan(rows, tab, order, blocks, kind, data, samples, ts, win, l1_model(l1))

    # the design: the most passes, then the most prompts, within the budget at beta = 1
    grid = [(pk, n) for n in PASSES for pk in PER_KINDS]
    fits = [(n, pk) for pk, n in grid if pl.hours(pk, n, 1.0) <= BUDGET_H]
    if not fits:
        raise SystemExit(f"no design fits {BUDGET_H} h at beta = 1")
    passes, pk = max(fits)
    sub = pl.sets[pk]
    P = len(sub)
    c = pl.comps[pk]
    sched = schedule(passes)
    check_schedule(sched)

    print("# Phase K: predictions and planning figures\n")
    print("Written by `analysis/k_predictions.py`. A derivation, not evidence; every input is named "
          "where it is read.\n")

    # ---- Phase H
    print("## Inputs from Phase H\n")
    print(f"`{RUN_H}`: {len(order)} prompts, {len(blocks)} blocks, every request of `{BASE}`, `{N1}` and `{N2}` "
          "counted, each arm's length for a prompt the same in every block. Power is the 1 s trace's "
          "`power.draw`: the mean of the samples inside a request's decode window (the sample nearest its "
          "middle when none falls inside), the window placed as `analysis/g_more.py` places it.\n")
    sched_h = json.loads((ROOT / RUN_H / "sq1" / "manifest.json").read_text(encoding="utf-8"))["schedule"]
    print("Phase H's first arm-run ran from a cold card. By block, over all 100 prompts: each arm's position "
          "in its block (1 to 6), and the mean power and temperature in its decode windows.\n")
    print("| arm | " + " | ".join(f"block {b}" for b in blocks) + " |")
    print("|---|" + "---|" * len(blocks))
    for a in ARMS:
        cells = []
        for b in blocks:
            ss = [s for t in order for s in window_samples(samples, ts, *win[(a, b, t)][0])]
            cells.append(f"{sched_h[b].index(a) + 1}: {st.mean(s['w'] for s in ss):.1f} W, "
                         f"{st.mean(s['temp'] for s in ss):.1f} C")
        print(f"| `{a}` | " + " | ".join(cells) + " |")
    t_dec = min(lo for (lo, _), _ in win.values())
    t_work = st.median(s["temp"] for k, ((lo, hi), _) in win.items() if k[1] in WARM
                       for s in window_samples(samples, ts, lo, hi))
    t_warm = next(s["t"] for s in samples if s["t"] >= t_dec and s["temp"] >= t_work - WARM_C)
    print(f"\n`{sched_h[0][0]}` opened the session, from a card at {samples[0]['temp']:.0f} C; its first 1 s "
          f"sample within {WARM_C} C of the median decode-window temperature of blocks 1 to 5 ({t_work:.0f} C) came "
          f"{(t_warm - t_dec) / 60:.1f} min after the first decode window began. Phase K runs a warm-up "
          f"arm-run before its first block, `{BASE}` at 420 W over all {len(order)} prompts, about "
          f"{pl.warmup_s() / 60:.1f} min by Phase H's run; every figure below uses blocks {WARM[0]} to "
          f"{WARM[-1]} only.\n")
    print("| arm | prompts | mean tokens | at the 512-token cap | mean rate, tok/s | power, W | "
          "power cap in, % of samples |")
    print("|---|---|---|---|---|---|---|")
    for a in ARMS:
        for name, ps in (("all", order), ("subset", sub)):
            rs = [rows[(a, b, t)] for t in ps for b in WARM]
            ss = [s for t in ps for b in WARM for s in window_samples(samples, ts, *win[(a, b, t)][0])]
            gm = math.exp(st.mean(pl.lrate(a, b, t) for t in ps for b in WARM))
            pw = st.mean(pl.wpow(a, b, t) for t in ps for b in WARM)
            print(f"| `{a}` | {name}, {len(ps)} | {st.mean(r['predicted_n'] for r in rs):.1f} | "
                  f"{sum(rows[(a, WARM[0], t)]['predicted_n'] == CAP for t in ps)} | {gm:.1f} | {pw:.1f} | "
                  f"{100 * sum(s['cap'] for s in ss) / len(ss):.1f} |")
    print("\nThe rate is the geometric mean of `predicted_n / predicted_ms`; power and the share of samples "
          f"with the power-cap reason (bit 0x4) are over the samples in the windows. The subset is the "
          f"design's below, {P} prompts.")

    # idle, the arm-run and the decode window
    t_first = min(lo for (lo, _), _ in win.values())
    floor = [s["w"] for s in samples if s["mem"] < 100 and s["t"] < t_first]
    t_last = max(hi for (_, hi), _ in win.values())
    during = [s["w"] for s in samples if t_first <= s["t"] <= t_last]
    print("\n## Idle power and the arm-run in Phase H\n")
    print(f"Before the first server started, with nothing on the card (P8), the card drew {st.mean(floor):.1f} W "
          f"over {len(floor)} samples. From the first decode window to the last the lowest sample was "
          f"{min(during):.1f} W: between arm-runs the next server was loading before the card left its working "
          "clocks, so the card never returned to that floor.\n")
    print("Energy per generated token from the 1 s trace, in joules, blocks 1 to 5, each arm-run's 100 "
          "requests: over their decode windows; over the span from the arm-run's first request to its last "
          "response (prefill, decoding and the gaps between requests); and that span less the floor above "
          "times its length, for comparison only.\n")
    print("| arm | decode windows | the span | the span less the floor | span over windows |")
    print("|---|---|---|---|---|")
    span_e, dec_e = {}, {}
    for a in ARMS:
        dec, spn, net = [], [], []
        for b in WARM:
            keys = [(a, b, t) for t in order]
            n = sum(rows[k]["predicted_n"] for k in keys)
            dec.append(sum(math.exp(pl.lenergy(*k)) * rows[k]["predicted_n"] for k in keys) / n)
            lo, hi = min(win[k][1] for k in keys), max(win[k][0][1] for k in keys)
            e = integral(samples, ts, lo, hi)
            spn.append(e / n)
            net.append((e - st.mean(floor) * (hi - lo)) / n)
        span_e[a], dec_e[a] = st.mean(spn), st.mean(dec)
        print(f"| `{a}` | {st.mean(dec):.3f} | {st.mean(spn):.3f} | {st.mean(net):.3f} | "
              f"{st.mean(spn) / st.mean(dec):.4f} |")
    print("\nMTP over the baseline: " + "; ".join(
        f"`{a}` {dec_e[a] / dec_e[BASE]:.4f} over the decode windows and {span_e[a] / span_e[BASE]:.4f} over "
        "the span" for a in (N1, N2)) + ".")

    # ---- L1
    p0_l1, kappa, beta = pl.p0_l1, pl.kappa, pl.beta
    print("\n## Inputs from Phase L1's power block\n")
    print(f"`{RUN_L1}`: llama-bench tg128 on random tokens, with the clock offsets; the median of the 1 s "
          "samples in each tg128 window.\n")
    print("| limit, W | round | tg128, tok/s | power, W | SM clock, MHz | samples |")
    print("|---|---|---|---|---|---|")
    for lim in L1_LIMITS:
        for rd in (1, 2):
            r = l1[(lim, rd)]
            print(f"| {lim} | {rd} | {r[0]:.2f} | {r[1]:.1f} | {r[2]:.0f} | {r[3]} |")
    print(f"\nOver the two rounds tg128 at 220 W kept {pl.r_low:.3f} of its rate at 420 W (ratio of the means). "
          f"At 420 W tg128 drew {p0_l1[1]:.1f} and {p0_l1[2]:.1f} W, below 350 W, so the cap bound at 280 and "
          f"220 W only; there the card drew {kappa:.3f} of the limit (kappa, the mean over those four).")
    print("\nThe model: an arm that draws P0 at 420 W is left x = kappa L / P0 of that power by a cap L "
          "below it (x = 1 otherwise); its rate falls to x ** beta of its rate at 420 W and its energy per "
          "token to x ** (1 - beta). Beta from each round, the rate at L over the rate at 420 W in that round:\n")
    print("| limit, W | round 1 | round 2 |")
    print("|---|---|---|")
    for lim in (280, 220):
        print(f"| {lim} | {beta[(lim, 1)]:.3f} | {beta[(lim, 2)]:.3f} |")
    b_ceiling = 1.0
    while pl.hours(pk, passes, b_ceiling + 0.01) <= CEILING_H and b_ceiling < 5:
        b_ceiling += 0.01
    print(f"\nThe range used is 220 W's two rounds, {pl.b_lo:.3f} to {pl.b_hi:.3f}, the lowest limit L1 ran and "
          f"the one where the effect is largest against L1's noise; from the two rounds' means beta is "
          f"{pl.beta_pool:.3f}. At 280 W one round's rate rose, which L1's results put down to the page cache. "
          "L1 ran llama-bench with the offsets; no cap has run at stock clocks on this card, and 160 W lies "
          "below anything L1 ran, so every figure at 160 W is an extrapolation. The cost takes beta = 1, the "
          f"rate falling as fast as the power, as its pessimistic case; the design below stays within "
          f"{CEILING_H:.0f} h up to beta = {b_ceiling:.2f}.")

    # ---- the counter
    print("\n## The energy counter\n")
    print("Quoted, not computed here. qwen3.8-speculative-decoding-rtx3090 (`docs/PHASES.md`, Phase E: another "
          "model and build, stock clocks, 420, 250 and 150 W): the counter read twice a window against the "
          f"integral of the instantaneous power field, {QWEN38_ARM_MEANS[0]:.3f} to {QWEN38_ARM_MEANS[1]:.3f} % "
          f"on the six arm means and {QWEN38_RECORDS[0]:.3f} to {QWEN38_RECORDS[1]:.3f} % record by record. Its "
          "`analysis/nvml_polling.txt`, on an idle card: the counter's share kept when read "
          + ", ".join(f"{w} {k:.1f} %" for w, k in QWEN38_KEPT) + "; the energy lost a read "
          + ", ".join(f"{w} {mj:.2f} mJ" for w, mj in QWEN38_LOST_MJ) + ".")
    kept = probe_kept()
    print(f"\nOn this card, `{PROBE}` (idle, at P8; medians of the rounds that stayed at P8, lowest to highest "
          "in brackets): the counter kept " + ", ".join(
              f"{kept[c][0]:.1f} % ({kept[c][1]:.1f} to {kept[c][2]:.1f}) read {'at ' if c.startswith('the') else ''}{c}"
              for c in PROBE_CONDITIONS) + " of the energy the reference recorded.")
    j_read = max(v[3] for v in kept.values())
    ms_read = max(v[4] for v in kept.values())
    lim = LIMITS[-1]
    t_low = pl.arm_run_s(pk, N2, lim, pl.b_lo) - pl.arm_over
    e_low = kappa * lim * t_low
    t_short = pl.arm_run_s(pk, N2, REF, pl.b_lo) - pl.arm_over
    print(f"\nThe most the probe's shortfall puts on one read is {j_read:.2f} J, or {ms_read:.1f} ms of the "
          "reference's power; that bound puts the whole shortfall, the two readings' own difference included, on "
          f"the reads. Phase K reads the counter twice an arm-run. If a read loses a fixed number of joules, two "
          f"reads cost the arm-run with the least energy, `{N2}` at {lim} W with the least slowing ({t_low:.0f} s "
          f"at {kappa * lim:.0f} W, {e_low / 1000:.1f} kJ), {100 * 2 * j_read / e_low:.3f} % of it; if a read "
          f"loses a fixed time of power, two reads cost the shortest arm-run, `{N2}` at {REF} W ({t_short:.0f} s), "
          f"{100 * 2 * ms_read / 1000 / t_short:.3f} %. Either is below the check's tolerance, but it is a bias "
          "in one direction, and it enters the instrument check's mean.")
    print(f"\nThe check's tolerances, fixed before any data: at each limit the {100 * Q3_LEVEL:.0f} % interval of "
          f"the mean of log(counter / integral) over its arm-runs within {1 - Q3_TOL:.2f} to {1 + Q3_TOL:.2f}, and "
          f"each arm-run's own ratio within {1 - Q3_RUN_TOL:.2f} to {1 + Q3_RUN_TOL:.2f} for its energy figures to "
          f"count. A decode window counts for energy when the field-186 samples run from {EDGE_S} s before it to "
          f"{EDGE_S} s after it with no gap above {GAP_S} s.")
    under = {a: [win[(a, b, t)][0][1] - win[(a, b, t)][0][0] for t in sub for b in WARM] for a in ARMS}
    print(f"\nDecode windows in Phase H's blocks 1 to 5 over the subset shorter than {SHORT_S:g} s: " + "; ".join(
        f"`{a}` {sum(d < SHORT_S for d in under[a])} of {len(under[a])}, the shortest {min(under[a]):.2f} s"
        for a in ARMS) + f". A shift of {SHIFT_S} s in where a window's ends fall on the sampler's clock is "
        f"{100 * SHIFT_S / min(min(v) for v in under.values()):.0f} % of the shortest window's length; MTP's windows "
        "are shorter than the baseline's for the same response, so a misplaced window does not weigh alike on the "
        "arms.")

    # ---- variances
    print("\n## Planning variances (Phase H, blocks 1 to 5)\n")
    print("Log rate and log decode-window energy per token. A two-arm row is MTP against the baseline in one "
          "block, as Phase K compares them within a limit; a one-arm row is an arm against itself over blocks, "
          "whose block term is how far an arm-run's mean moves from one arm-run to the next.\n")
    print("| prompts | contrast | estimate | s2_prompt | s2_block | s2_resid |")
    print("|---|---|---|---|---|---|")
    for k_, ps in pl.sets.items():
        for key, v in pl.comps[k_].items():
            label = f"{key[0]}, `{key[1]}`" + (" against itself" if len(key) == 3 else f" against `{BASE}`")
            est = f"{math.exp(v['m']):.4f}" if len(key) == 2 else "-"
            print(f"| {len(ps)} | {label} | {est} | {v['sp']:.3e} | {v['sb']:.3e} | {v['se']:.3e} |")
    print("\nNegative components are taken as 0. An across-limit comparison takes an arm's own block and "
          "residual terms twice and no prompt term (the same text at both limits, and the limit's effect taken "
          "as alike at every prompt); MTP's gain at a limit over its gain at 420 W takes both arms' terms twice.")

    # ---- precision and cost
    print("\n## Precision and cost by design\n")
    print(f"Levels from a family-wise {ALPHA}, Bonferroni within each family. "
          f"Half-widths in per cent of the ratio: within a limit, MTP's energy per token against the baseline's "
          f"({100 * Q2_LEVEL:.1f} %); across limits, an arm's rate and energy per token against its own at "
          f"420 W ({100 * Q1_RATE_LEVEL:.2f} %) and MTP's gain against its gain at 420 W "
          f"({100 * Q1_GAIN_LEVEL:.3f} %); the known negative's 90 % half-width, with the probability that it "
          "holds when nothing drifts. Hours: three arms at five limits in each pass, the warm-up arm-run and "
          "two floor windows, at beta mid / high / 1.\n")
    print("| prompts | passes | energy, depth 1 / 2 | rate, baseline / 1 / 2 | energy, baseline / 1 / 2 | "
          "gain, depth 1 / 2 | known negative, baseline / 1 / 2 | hours |")
    print("|---|---|---|---|---|---|---|---|")
    for k_, n in grid:
        cc, Pk = pl.comps[k_], len(pl.sets[k_])
        q2 = " / ".join(HP.pct(HP.half_width(cc[("energy", a)], Pk, n, Q2_LEVEL)) for a in (N1, N2))
        q1r = " / ".join(HP.pct(HP.half_width(across(cc[("rate", a, "own")]), Pk, n, Q1_RATE_LEVEL)) for a in ARMS)
        q1e = " / ".join(HP.pct(HP.half_width(across(cc[("energy", a, "own")]), Pk, n, Q1_ENERGY_LEVEL))
                         for a in ARMS)
        q1g = " / ".join(HP.pct(HP.half_width(did(cc[("rate", a, "own")], cc[("rate", BASE, "own")]), Pk, n,
                                              Q1_GAIN_LEVEL)) for a in (N1, N2))
        kn = " / ".join("{} ({:.3f})".format(HP.pct(h), p) for h, p in (kn_hold(cc[("rate", a, "own")], Pk)
                                                                       for a in ARMS))
        hrs = " / ".join(f"{pl.hours(k_, n, b_):.2f}" for b_ in (pl.beta_pool, pl.b_hi, 1.0))
        print(f"| {Pk} | {n} | {q2} | {q1r} | {q1e} | {q1g} | {kn} | {hrs} |")
    print(f"\nWith two passes an across-limit comparison has one degree of freedom for its block term. The rule: "
          f"the most passes, then the most prompts, within {BUDGET_H:.0f} h at beta = 1. It gives {P} prompts "
          f"({pk} of each kind) and {passes} passes: {len(sched)} blocks, {3 * len(sched)} arm-runs, "
          f"{3 * len(sched) * P:,} requests, {pl.hours(pk, passes, pl.beta_pool):.2f} h at beta mid and "
          f"{pl.hours(pk, passes, 1.0):.2f} h at beta = 1.\n")
    p0p = {a: {t: st.mean(pl.wpow(a, b, t) for b in WARM) for t in sub} for a in ARMS}
    lsd = {a: st.stdev(math.log(v) for v in p0p[a].values()) for a in ARMS}
    gsd = {a: st.stdev(math.log(p0p[BASE][t]) - math.log(p0p[a][t]) for t in sub) for a in (N1, N2)}
    sp_r = {a: (pl.b_hi * lsd[a]) ** 2 for a in ARMS}
    sp_e = {a: ((1 - pl.b_lo) * lsd[a]) ** 2 for a in ARMS}
    sp_g = {a: (pl.b_hi * gsd[a]) ** 2 for a in (N1, N2)}
    print("The model itself does not support a zero prompt term across limits: an arm's decode-window power at "
          "420 W varies by prompt (over the subset, blocks 1 to 5: " + "; ".join(
              f"`{a}` {min(p0p[a].values()):.1f} to {max(p0p[a].values()):.1f} W, log SD {100 * lsd[a]:.2f} %"
              for a in ARMS) + "), so a cap leaves prompts different shares x. Taking the prompt term as beta "
          "high times that SD for the rate, (1 - beta low) times it for the energy and beta high times the SD below "
          "for MTP's gain, each squared, "
          "the design's half-widths become (rate, baseline / 1 / 2; energy, baseline / 1 / 2; gain, depth 1 / 2): "
          + " / ".join(HP.pct(HP.half_width(across(c[("rate", a, "own")], sp_r[a]), P, passes, Q1_RATE_LEVEL))
                       for a in ARMS) + "; "
          + " / ".join(HP.pct(HP.half_width(across(c[("energy", a, "own")], sp_e[a]), P, passes, Q1_ENERGY_LEVEL))
                       for a in ARMS) + "; "
          + " / ".join(HP.pct(HP.half_width(did(c[("rate", a, "own")], c[("rate", BASE, "own")], sp_g[a]), P, passes,
                                            Q1_GAIN_LEVEL)) for a in (N1, N2))
          + ". The probabilities under the predictions use these. The energy half-widths narrow although a term "
          "is added: the prompt term, estimated over 29 prompts, raises the Welch-Satterthwaite degrees of freedom "
          "(energy, baseline / 1 / 2: " + " / ".join(
              f"{HP.plan(across(c[('energy', a, 'own')]), P, passes)[1]:.1f} to "
              f"{HP.plan(across(c[('energy', a, 'own')], sp_e[a]), P, passes)[1]:.1f}" for a in ARMS)
          + "), and at a Bonferroni level the smaller t quantile outweighs the larger variance. The gain's prompt "
          "term uses the SD over prompts of the log of the baseline's power less the MTP arm's, "
          + " and ".join(f"{100 * gsd[a]:.2f} % at depth {DEPTH[a]}" for a in (N1, N2))
          + ", not the arms' own SDs.\n")
    kne = [kn_hold(c[("energy", a, "own")], P, 2 * EQUIV)[1] for a in ARMS]
    print(f"The known negative covers rates. Its energy counterpart, the energy per token at the two 420 W ends "
          f"within {1 - 2 * EQUIV:.2f} to {1 + 2 * EQUIV:.2f}, would hold with no drift with probability only "
          + ", ".join(f"{k:.3f}" for k in kne) + ", since an arm-run's energy moved by about 1 % from one arm-run "
          "to the next in Phase H; it is described, not judged.\n")
    print("Minutes an arm-run and a block at each limit, beta mid / high / 1:\n")
    print("| limit, W | " + " | ".join(f"`{a}`" for a in ARMS) + " | a block |")
    print("|---|---|---|---|---|")
    bset = (pl.beta_pool, pl.b_hi, 1.0)
    for lim in LIMITS:
        cells = [" / ".join(f"{pl.arm_run_s(pk, a, lim, b_) / 60:.1f}" for b_ in bset) for a in ARMS]
        blk = " / ".join(f"{sum(pl.arm_run_s(pk, a, lim, b_) for a in ARMS) / 60:.1f}" for b_ in bset)
        print(f"| {lim} | " + " | ".join(cells) + f" | {blk} |")
    print(f"\nFrom Phase H's run: an arm-run took {pl.arm_over:.1f} s beyond its requests and a request "
          f"{pl.req_over:.3f} s beyond its decode. Below 420 W a request's decode and that overhead are both "
          "divided by the model's rate ratio; the arm-run's overhead is not.")
    slow = max(((rows[(a, b, t)]["predicted_ms"] / 1000 + pl.req_over) / pl.x(pk, a, LIMITS[-1]), a)
               for a in ARMS for t in order for b in WARM)
    print(f"\nThe longest request in Phase H's blocks 1 to 5, taken to {LIMITS[-1]} W at beta = 1, would take "
          f"{slow[0]:.1f} s (`{slow[1]}`), {HANG_S / slow[0]:.1f} times within the {HANG_S} s after which a "
          "request is a hang.")

    # ---- the subset and the model
    print(f"\n## The subset\n\nThe first {pk} prompts of each kind in `{PROMPTS}`'s order, which is its key "
          f"order: " + ", ".join(f"`{t}`" for t in sub) + ".")
    g0 = {a: c[("rate", a)]["m"] for a in (N1, N2)}
    e0 = {a: c[("energy", a)]["m"] for a in (N1, N2)}
    print("\nOver it, Phase H's estimator (blocks 1 to 5): " + "; ".join(
        f"`{a}` over `{BASE}` {math.exp(g0[a]):.4f} in rate and {math.exp(e0[a]):.4f} in decode-window "
        "energy per token" for a in (N1, N2)) + ".")

    print("\n## The model by limit\n")
    p0 = pl.p0[pk]
    print("P0 is each arm's decode-window power over the subset in Phase H: "
          + ", ".join(f"`{a}` {p0[a]:.1f} W" for a in ARMS) + ". Ratios to 420 W, beta low / mid / high:\n")
    print("| limit, W | arm | x | rate | energy per token |")
    print("|---|---|---|---|---|")
    model = {}
    for lim in LIMITS[1:]:
        for a in ARMS:
            x = pl.x(pk, a, lim)
            model[(lim, a)] = (x, [x ** b for b in pl.betas], [x ** (1 - b) for b in pl.betas])
            print(f"| {lim} | `{a}` | {x:.4f} | " + " / ".join(f"{v:.4f}" for v in model[(lim, a)][1]) + " | "
                  + " / ".join(f"{v:.4f}" for v in model[(lim, a)][2]) + " |")
    print("\nMTP's gain at a limit over its gain at 420 W, and MTP's energy per token over the baseline's at "
          "the limit, beta low / mid / high:\n")
    print("| limit, W | depth | gain over its gain at 420 W | energy over the baseline's |")
    print("|---|---|---|---|")
    gainm, q2m = {}, {}
    for lim in LIMITS:
        for a in (N1, N2):
            if lim == REF:
                gl, el = [1.0] * 3, [math.exp(e0[a])] * 3
            else:
                ratio = model[(lim, a)][0] / model[(lim, BASE)][0]
                gl = [ratio ** b for b in pl.betas]
                el = [math.exp(e0[a]) * ratio ** (1 - b) for b in pl.betas]
            gainm[(lim, a)], q2m[(lim, a)] = gl, el
            print(f"| {lim} | {DEPTH[a]} | " + " / ".join(f"{v:.4f}" for v in gl) + " | "
                  + " / ".join(f"{v:.4f}" for v in el) + " |")
    print("\nAt 420 W the energy ratio is Phase H's over the subset; below it the model scales each arm's power "
          "and rate as above. It sees only the power each arm draws at 420 W, not how the arm's work divides "
          "between the card's clocks and its memory.")

    # ---- the schedule
    print("\n## The schedule\n")
    print(f"Seed {SEED}. The passes alternate descending and ascending. The six orders of the three arms fall "
          "in three pairs, an order and its reverse; for each limit the pairs come in an order drawn with the "
          "seed, and within each pair which order comes first is drawn too. Pass 1 takes the first pair's "
          "first order, pass 2 its reverse, pass 3 the second pair's first order, and so on.\n")
    print("| block | pass | limit, W | order |")
    print("|---|---|---|---|")
    for b, p, lim, o in sched:
        print(f"| {b} | {p} | {lim} | " + ", ".join(f"`{a}`" for a in o) + " |")
    counts = {sum(1 for _, _, li, o in sched if li == lim and o.index(a) == i) for lim in LIMITS for a in ARMS
              for i in range(3)}
    times = {1: "once", 2: "twice"}.get(min(counts), f"{min(counts)} times") if len(counts) == 1 else None
    print(f"\nEvery limit's mean block is {(len(sched) + 1) / 2:.1f}, the run's middle, so a drift linear in time "
          "cancels in each limit's mean; at each limit every arm's mean position in its block is 2, the middle"
          + (f", and every arm takes every position {times}" if times else "") + "; 420 W stands first and last.")

    # ---- predictions
    print("\n## Predictions, as registered\n")
    r2 = D.round2
    print(f"Ranges are of point estimates rounded to two decimals, half up (analysis/d_report.py's round2), over "
          f"beta low to high. A direction is predicted where the model at beta mid makes its verdict at least "
          f"{VERDICT_P:.1f} likely at this design's precision; the probabilities follow each item.\n")

    def rng_(v):
        lo, hi = r2(min(v)), r2(max(v))
        return f"{lo}" if lo == hi else f"{lo} to {hi}"

    kn = [kn_hold(c[("rate", a, "own")], P)[1] for a in ARMS]
    print(f"1. The known negative holds for every arm: its rate in the last block (420 W) over its rate in "
          f"the first, 90 % interval within {1 - EQUIV:.2f} to {1 + EQUIV:.2f}; with no drift it holds with "
          "probability " + ", ".join(f"{k:.3f}" for k in kn) + ".")
    same = [sum(rows[(a, b, t)]["content"] == rows[(a, 0, t)]["content"]
                and rows[(a, b, t)]["reasoning_content"] == rows[(a, 0, t)]["reasoning_content"]
                for t in order for b in blocks) for a in ARMS]
    print(f"2. At every capped limit each arm's text equals its text at 420 W in the same pass in at least "
          f"{100 * TEXT_SAME:.0f} % of its (prompt, pass) pairs. In Phase H each arm gave a prompt the same text "
          f"in every block: " + ", ".join(f"{n} of {len(order) * len(blocks)}" for n in same) + " requests.")
    print(f"3. The instrument check holds at every limit: the {100 * Q3_LEVEL:.0f} % interval of the mean of "
          f"log(counter / integral) over the limit's arm-runs lies within {1 - Q3_TOL:.2f} to "
          f"{1 + Q3_TOL:.2f}.")
    l4, l5, l6, l7 = [], [], [], []
    for lim in LIMITS[1:]:
        for a in ARMS:
            _, r, e = model[(lim, a)]
            l4.append((lim, a, rng_(r), shown(across(c[("rate", a, "own")], sp_r[a]), P, passes, Q1_RATE_LEVEL,
                                             math.log(r[1]))))
            l6.append((lim, a, rng_(e), shown(across(c[("energy", a, "own")], sp_e[a]), P, passes, Q1_ENERGY_LEVEL,
                                             math.log(e[1]))))
        for a in (N1, N2):
            g = gainm[(lim, a)]
            l5.append((lim, a, rng_(g), shown(did(c[("rate", a, "own")], c[("rate", BASE, "own")], sp_g[a]), P, passes,
                                             Q1_GAIN_LEVEL, math.log(g[1]))))
    for lim in LIMITS:
        for a in (N1, N2):
            q = q2m[(lim, a)]
            l7.append((lim, a, rng_(q), shown(c[("energy", a)], P, passes, Q2_LEVEL, math.log(q[1]))))

    def directed(lines, word, who):
        yes = [f"{lim} W {who(a)}" for lim, a, _, p in lines if p >= VERDICT_P]
        no = [f"{lim} W {who(a)}" for lim, a, _, p in lines if p < VERDICT_P]
        return (f"{word}: " + ", ".join(yes) if yes else f"{word}: none") + \
            ("; no direction predicted: " + ", ".join(no) if no else "")

    arm_ = lambda a: f"`{a}`"  # noqa: E731
    dep_ = lambda a: f"depth {DEPTH[a]}"  # noqa: E731
    print("4. Each arm's rate at a limit over its rate at 420 W rounds to: " + "; ".join(
        f"{lim} W `{a}` {v}" for lim, a, v, _ in l4) + ". " + directed(l4, "Lower than at 420 W", arm_)
        + ". Probability of the verdict at beta mid: " + "; ".join(f"{lim} W `{a}` {p:.3f}" for lim, a, _, p in l4)
        + ".")
    print("5. MTP's gain at a limit over its gain at 420 W rounds to: " + "; ".join(
        f"{lim} W depth {DEPTH[a]} {v}" for lim, a, v, _ in l5) + ". " + directed(l5, "Falls", dep_)
        + ". Probability of the verdict at beta mid: " + "; ".join(
            f"{lim} W depth {DEPTH[a]} {p:.3f}" for lim, a, _, p in l5) + ".")
    print("6. Each arm's decode-window energy per token at a limit over its own at 420 W rounds to: " + "; ".join(
        f"{lim} W `{a}` {v}" for lim, a, v, _ in l6) + ". " + directed(l6, "Lower than at 420 W", arm_)
        + ". Probability of the verdict at beta mid: " + "; ".join(f"{lim} W `{a}` {p:.3f}" for lim, a, _, p in l6)
        + ".")
    print("7. " + directed(l7, "MTP saves decode-window energy per token", dep_) + ". Probability of the verdict "
          "at beta mid: " + "; ".join(f"{lim} W depth {DEPTH[a]} {p:.3f}" for lim, a, _, p in l7) + ". The model "
          "puts MTP's over the baseline's at: " + "; ".join(f"{lim} W depth {DEPTH[a]} {v}" for lim, a, v, _ in l7)
          + ". These magnitudes are not scored: they rest on Phase H's averaged `power.draw`, which qwen3.8 "
          "found short of the instantaneous field by more on its faster arms, so field 186 may put them higher.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
