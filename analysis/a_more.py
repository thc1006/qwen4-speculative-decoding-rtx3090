"""More description of Phase A, written after the run and after its results;
descriptive only, no decision rests on it.

    python3 analysis/a_more.py results/a_<stamp>

Counted arm-runs only (a_report.load's cells), every prompt the registered
reading keeps.

1. Clocks while decoding. A request's decode window is
   [t_end - predicted_ms / 1000, t_end], with t_end the runner's
   perf_counter at the response, moved to Unix time by the arm-run's
   wall_clock.monotonic_offset_before. The runner times the whole request
   (wall_ms) and the server reports prompt_ms and predicted_ms, so the window
   ends a few milliseconds of HTTP after the last token; that gap is printed.
   A 1 s telemetry sample counts when its timestamp, read in env.txt's zone,
   falls inside a window. Short responses may hold no sample. SM clock, power
   and the power-cap bit (clocks_event_reasons 0x4) are taken over those
   samples, per arm, and each MTP arm's against the baselines' in its block.
2. Drafting from the server logs (-lv 4). After each request the server prints
   `acc per pos = (...)` (per position, steps that accepted at least that many
   draft tokens over verification steps) and a cumulative `statistics
   draft-mtp:` line with `#calls(b,g,a)`, `#gen drafts`, `#gen tokens`,
   `#acc tokens` and `dur(b,g,a)` in ms. A request's verification steps are
   the step in the cumulative accept-call count; the first line of each log is
   the warm-up. Each request's counts are checked against its row in the
   arm-run's JSON. Tokens per step and the step cost they imply are set beside
   the registered derivation (1 + N x acceptance) / ratio and prediction 7,
   with two measured ones: a step's time (predicted_ms over steps) against a
   plain token's in the block's baselines, and the server's timer around the
   draft call (dur g). The decode ratio is recomputed as a_report.py computes
   its estimate, which it does not export.
3. Drift with position. Every arm-run sends the 40 prompts in one order, and
   MT-Bench's ids are grouped by category, so position and category are the
   same variable up to the order inside a category. The slope of the log rate
   on position (1 to 40) is fitted to the per-prompt means over blocks, with
   an interval over prompts; the within-category slope fits category means.
4. Text of the two baselines across blocks, per prompt.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_report as A  # noqa: E402

POWER_CAP = 0x4
THERMAL = 0x20
STEP_COST_1 = (1.55, 1.90)     # prediction 7, depth 1
SLOPE = (0.30, 0.45)           # prediction 7, slope; also k1 of the registered c(N)
K0 = (1.25, 1.45)              # the registered c(N) = k0 + k1 x N

STATS = re.compile(r"statistics\s+draft-mtp: #calls\(b,g,a\) =\s*(\d+)\s+(\d+)\s+(\d+), "
                   r"#gen drafts =\s*(\d+), #acc drafts =\s*(\d+), #gen tokens =\s*(\d+), "
                   r"#acc tokens =\s*(\d+).*dur\(b,g,a\) = ([\d.]+), ([\d.]+), ([\d.]+) ms")
PER_POS = re.compile(r"\| task (\d+) \|\s+acc per pos = \(([^)]*)\)")
ACCEPT = re.compile(r"\| task (\d+) \| draft acceptance = [\d.]+ \(\s*(\d+) accepted /\s*(\d+) generated\)")


def ols(xs, ys):
    """Slope, its standard error and df, with an intercept."""
    n = len(xs)
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    rss = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys))
    return a, b, math.sqrt(rss / (n - 2) / sxx), n - 2


def within(xs, ys, groups):
    """Slope with a fixed effect per group: both variables centred on their group means."""
    cx, cy = {}, {}
    for g in set(groups):
        cx[g] = st.mean(x for x, h in zip(xs, groups) if h == g)
        cy[g] = st.mean(y for y, h in zip(ys, groups) if h == g)
    dx = [x - cx[g] for x, g in zip(xs, groups)]
    dy = [y - cy[g] for y, g in zip(ys, groups)]
    sxx = sum(x * x for x in dx)
    b = sum(x * y for x, y in zip(dx, dy)) / sxx
    df = len(xs) - len(cx) - 1
    rss = sum((y - b * x) ** 2 for x, y in zip(dx, dy))
    return b, math.sqrt(rss / df / sxx), df


def signed(v, digits):
    """+1.23, -1.23, and 0.00 for anything that rounds to zero (no negative zero)."""
    return f"{0:.{digits}f}" if round(v, digits) == 0 else f"{v:+.{digits}f}"


def pct(x, digits=2):
    return f"{signed(100 * (math.exp(x) - 1), digits)} %"


def telemetry(run: Path):
    tz = A.tz_of(run)
    out = []
    with (run / "telemetry.csv").open() as f:
        rd = csv.reader(f)
        head = [h.strip() for h in next(rd)]
        for r in rd:
            if len(r) != len(head):
                continue
            d = dict(zip(head, (x.strip() for x in r)))
            try:
                t = dt.datetime.strptime(d["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
                out.append({"t": t,
                            "util": float(d["utilization.gpu [%]"].split()[0]),
                            "sm": float(d["clocks.current.sm [MHz]"].split()[0]),
                            "w": float(d["power.draw [W]"].split()[0]),
                            "why": int(d["clocks_event_reasons.active"], 16)})
            except (KeyError, ValueError):
                continue
    return sorted(out, key=lambda s: s["t"])


def log_requests(path: Path):
    """Per request after the warm-up: (steps, drafted, accepted, draft ms, per-position counts)."""
    stats, perpos, acc = [], [], []
    for line in path.read_text(errors="replace").splitlines():
        m = STATS.search(line)
        if m:
            stats.append([int(x) for x in m.groups()[:7]] + [float(x) for x in m.groups()[7:]])
            continue
        m = PER_POS.search(line)
        if m:
            perpos.append([float(x) for x in m.group(2).split(",")])
            continue
        m = ACCEPT.search(line)
        if m:
            acc.append((int(m.group(2)), int(m.group(3))))
    out = []
    for i in range(1, len(stats)):
        p, c = stats[i - 1], stats[i]
        steps = c[2] - p[2]                          # accept calls, the server's verification steps
        counts = [round(r * steps) for r in perpos[i]]
        out.append({"steps": steps, "gen_drafts": c[3] - p[3], "drafted": c[5] - p[5],
                    "accepted": c[6] - p[6], "draft_ms": c[8] - p[8], "pos": counts,
                    "line_acc": acc[i]})
    return out


def source_dir(run: Path, rep: int, arm: str, res) -> Path:
    """Where the counted arm-run's file lies: sq1, or its retry if sq1's attempt did not count."""
    f = run / "sq1" / f"{arm}__rep{rep}.json"
    if f.exists() and json.loads(f.read_text()).get("server_pid") == res.get("server_pid"):
        return run / "sq1"
    return run / f"retry_{arm}_rep{rep}"


def main(run: Path) -> int:
    man, phase, cells, failures, notes, problems, xids = A.load(run)
    tags = [r["tag"] for r in next(iter(cells.values()))["rows"]]
    short = {r["tag"] for res in cells.values() for r in res["rows"]
             if r["predicted_n"] < A.MIN_TOKENS or r.get("finish_reason") not in ("length", "stop")}
    use = [t for t in tags if t not in short]
    pos = {t: i + 1 for i, t in enumerate(tags)}
    cat = {t: t.split("_", 1)[1] for t in tags}

    def row(rep, arm, t):
        return next(x for x in cells[(rep, arm)]["rows"] if x["tag"] == t)

    def lr(rep, arm, t):
        r = row(rep, arm, t)
        return math.log(r["predicted_n"] / r["predicted_ms"])

    def ref(rep, t):
        return st.mean(lr(rep, b, t) for b in A.BASES if (rep, b) in cells)

    def blocks_of(arm):
        return [rep for rep in range(A.REPEATS) if (rep, arm) in cells
                and any((rep, b) in cells for b in A.BASES)]

    print(f"# Phase {phase}, more description, {run.name}")
    print(f"\nCounted arm-runs: {len(cells)}. Prompts kept: {len(use)} of {len(tags)}. "
          f"Same prompt order in every counted arm-run: "
          f"{'yes' if all([r['tag'] for r in res['rows']] == tags for res in cells.values()) else 'no'}.")

    # ---- 1. clocks while decoding ------------------------------------------
    tele = telemetry(run)
    gaps = [b["t"] - a["t"] for a, b in zip(tele, tele[1:])]
    print("\n## 1. GPU state inside decode windows")
    print(f"\nTelemetry: {len(tele)} samples, spacing median {st.median(gaps):.3f} s, "
          f"largest {max(gaps):.3f} s.")
    tail, drift = [], []
    win = {}
    for (rep, arm), res in cells.items():
        w = res["wall_clock"]
        drift.append(abs(w.get("offset_drift_s") or 0.0))
        off = w["monotonic_offset_before"]
        for r in res["rows"]:
            if r["tag"] not in use:
                continue
            t1 = r["t_end"] + off
            t0 = t1 - r["predicted_ms"] / 1000
            tail.append(r["wall_ms"] - r["timings"]["prompt_ms"] - r["predicted_ms"])
            win[(rep, arm, r["tag"])] = [s for s in tele if t0 <= s["t"] <= t1]
    print(f"Largest change of the perf_counter-to-Unix offset within an arm-run: {max(drift):.4f} s. "
          f"wall_ms minus prompt_ms minus predicted_ms per request: median {st.median(tail):.1f} ms, "
          f"range {min(tail):.1f} to {max(tail):.1f} ms.")
    print("\n| arm | requests | with no sample | samples | utilisation < 50 % | SM MHz median | SM MHz mean "
          "| power W median | power-cap bit (0x4) | thermal bit (0x20) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    per_arm = {}
    for arm in A.ARMS:
        keys = [k for k in win if k[1] == arm]
        s = [x for k in keys for x in win[k]]
        per_arm[arm] = s
        if not s:
            continue
        print(f"| {arm} | {len(keys)} | {sum(not win[k] for k in keys)} | {len(s)} | "
              f"{sum(x['util'] < 50 for x in s) / len(s):.3f} | {st.median(x['sm'] for x in s):.0f} | "
              f"{st.mean(x['sm'] for x in s):.1f} | {st.median(x['w'] for x in s):.1f} | "
              f"{sum(bool(x['why'] & POWER_CAP) for x in s) / len(s):.3f} | "
              f"{sum(bool(x['why'] & THERMAL) for x in s) / len(s):.3f} |")
    print("\nEach MTP arm against the baselines of its block (both baselines' samples pooled), "
          "then the mean over blocks of the per-block log ratio:")
    print("\n| arm | blocks | SM median, per block | SM mean ratio, mean over blocks | power median ratio, "
          "mean over blocks | power-cap share, MTP minus baselines, mean over blocks |")
    print("|---|---|---|---|---|---|")
    for arm in A.MTP:
        bl, med, smr, pw, cap = [], [], [], [], []
        for rep in blocks_of(arm):
            a = [x for k, v in win.items() if k[0] == rep and k[1] == arm for x in v]
            b = [x for k, v in win.items() if k[0] == rep and k[1] in A.BASES for x in v]
            if not a or not b:
                continue
            bl.append(rep)
            med.append(f"{st.median(x['sm'] for x in a):.0f}/{st.median(x['sm'] for x in b):.0f}")
            smr.append(math.log(st.mean(x["sm"] for x in a) / st.mean(x["sm"] for x in b)))
            pw.append(math.log(st.median(x["w"] for x in a) / st.median(x["w"] for x in b)))
            cap.append(sum(bool(x["why"] & POWER_CAP) for x in a) / len(a)
                       - sum(bool(x["why"] & POWER_CAP) for x in b) / len(b))
        print(f"| {arm} | {len(bl)} | {', '.join(med)} | {pct(st.mean(smr))} "
              f"(blocks {min(smr) * 100:+.2f} to {max(smr) * 100:+.2f} %) | {pct(st.mean(pw))} | "
              f"{signed(st.mean(cap), 3)} |")
    print("\nSM medians per block are written MTP/baselines. SM clocks move in 15 MHz steps, so the "
          "ratio uses means.")

    # ---- 2. drafting from the server logs ----------------------------------
    print("\n## 2. Verification steps and acceptance by position, from the server logs")
    est = {}
    for arm in A.MTP:
        bl = blocks_of(arm)
        pp = [st.mean(lr(rep, arm, t) - ref(rep, t) for rep in bl) for t in use]
        pb = [st.mean(lr(rep, arm, t) - ref(rep, t) for t in use) for rep in bl]
        est[arm] = A.combined(pp, pb)[0]
    agg, direct, mismatch, ends = {}, {}, [], {}
    for arm in A.MTP:
        g = {"n": 0, "steps": 0, "drafted": 0, "accepted": 0, "draft_ms": 0.0,
             "pos": [0] * A.DEPTH[arm], "requests": 0}
        per_p = {t: [] for t in use}
        for rep in blocks_of(arm):
            res = cells[(rep, arm)]
            reqs = log_requests(source_dir(run, rep, arm, res) / res["server_log"])
            if len(reqs) != len(res["rows"]):
                mismatch.append(f"{arm} rep{rep}: {len(reqs)} requests in the log, {len(res['rows'])} rows")
                continue
            for q, r in zip(reqs, res["rows"]):
                if (q["drafted"], q["accepted"]) != (r["draft_n"], r["draft_n_accepted"]) \
                        or q["line_acc"] != (r["draft_n_accepted"], r["draft_n"]) \
                        or sum(q["pos"]) != q["accepted"] or q["gen_drafts"] != q["steps"]:
                    mismatch.append(f"{arm} rep{rep} {r['tag']}")
                # each step yields its accepted drafts and one token of its own; the first
                # token comes from the prompt's batch
                gap = r["predicted_n"] - 1 - q["steps"] - q["accepted"]
                ends[(r["finish_reason"], gap)] = ends.get((r["finish_reason"], gap), 0) + 1
                if r["tag"] not in use:
                    continue
                g["requests"] += 1
                g["n"] += r["predicted_n"]
                g["steps"] += q["steps"]
                g["drafted"] += q["drafted"]
                g["accepted"] += q["accepted"]
                g["draft_ms"] += q["draft_ms"]
                for i, c in enumerate(q["pos"]):
                    g["pos"][i] += c
                # one step's time against one plain token's (n - 1 steps) in the block's baselines
                base = st.mean(math.log(row(rep, b, r["tag"])["predicted_ms"]
                                        / (row(rep, b, r["tag"])["predicted_n"] - 1))
                               for b in A.BASES if (rep, b) in cells)
                per_p[r["tag"]].append(math.log(r["predicted_ms"] / q["steps"]) - base)
        agg[arm] = g
        direct[arm] = st.mean(st.mean(v) for v in per_p.values())
    print("\nEvery request's counts in the log against its JSON row (drafted, accepted, per-position "
          "counts summing to accepted, generated drafts equal to accept calls): "
          + ("all agree" if not mismatch else "differ: " + "; ".join(mismatch)) + ".")
    print("predicted_n - 1 minus (steps + accepted), requests by how they ended: "
          + ", ".join(f"{why} {gap:+d}: {n}" for (why, gap), n in sorted(ends.items())) + ".")
    base_tok_ms = []
    for (rep, arm), res in cells.items():
        if arm in A.BASES:
            base_tok_ms += [r["predicted_ms"] / (r["predicted_n"] - 1) for r in res["rows"] if r["tag"] in use]
    plain_ms = sum(base_tok_ms) / len(base_tok_ms)
    print("\nPer position i, the share of verification steps that accepted at least i draft tokens, "
          "and in brackets the share of those that reached i - 1 (pooled over kept requests):")
    for arm in A.MTP:
        g = agg[arm]
        shares = [c / g["steps"] for c in g["pos"]]
        cond = [g["pos"][0] / g["steps"]] + [g["pos"][i] / g["pos"][i - 1] for i in range(1, len(g["pos"]))]
        print(f"- {arm}: " + ", ".join(f"{s:.3f} ({c:.3f})" for s, c in zip(shares, cond))
              + f"; acceptance, accepted over drafted, {g['accepted'] / g['drafted']:.3f}")
    print("\n| arm | requests | steps | tokens per step, n / steps | (n - 1) / steps | 1 + N x acceptance "
          "| decode ratio | step cost, n / steps / ratio | registered (1 + N x acc) / ratio "
          "| step time against a plain token, per request | drafting per step, in plain tokens |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    fits = {"n / steps / ratio": [], "registered": [], "per request": []}
    for arm in A.MTP:
        g, N, ratio = agg[arm], A.DEPTH[arm], math.exp(est[arm])
        tps = g["n"] / g["steps"]
        reg = 1 + N * g["accepted"] / g["drafted"]
        fits["n / steps / ratio"].append(tps / ratio)
        fits["registered"].append(reg / ratio)
        fits["per request"].append(math.exp(direct[arm]))
        print(f"| {arm} | {g['requests']} | {g['steps']} | {tps:.4f} | {(g['n'] - g['requests']) / g['steps']:.4f} "
              f"| {reg:.4f} | {ratio:.4f} | {tps / ratio:.3f} | {reg / ratio:.3f} | {math.exp(direct[arm]):.3f} "
              f"| {g['draft_ms'] / g['steps'] / plain_ms:.3f} |")
    print(f"\nA plain token takes {plain_ms:.3f} ms on average over the baselines' kept requests "
          f"(predicted_ms over predicted_n - 1). Drafting per step is the server's own timer around "
          f"the draft call (dur g), host time, which waits for the draft's tokens. The per-request "
          f"step time is predicted_ms over steps, against the block's baselines' predicted_ms over "
          f"predicted_n - 1, as a geometric mean over blocks, then prompts.")
    xs = [A.DEPTH[a] for a in A.MTP]
    print(f"\nLeast squares, cost = k0 + k1 x N over depths 1 to 4, against prediction 7 (depth 1 "
          f"{STEP_COST_1[0]:.2f} to {STEP_COST_1[1]:.2f}, slope {SLOPE[0]:.2f} to {SLOPE[1]:.2f}; "
          f"registered c(N): k0 {K0[0]:.2f} to {K0[1]:.2f}, k1 {SLOPE[0]:.2f} to {SLOPE[1]:.2f}):")
    for name, ys in fits.items():
        k0, k1, se, df = ols(xs, ys)
        print(f"- {name}: k0 {k0:.3f}, k1 {k1:.3f}; at depth 1 {ys[0]:.3f}; largest residual "
              f"{max(abs(y - k0 - k1 * x) for x, y in zip(xs, ys)):.3f}")
    dk0, dk1, _, _ = ols(xs, [agg[a]["draft_ms"] / agg[a]["steps"] / plain_ms for a in A.MTP])
    print(f"- drafting alone: k0 {dk0:.3f}, k1 {dk1:.3f}")

    # ---- 3. drift with position ----------------------------------------------
    print("\n## 3. Log decode rate against position in the arm-run (1 to 40)")
    print("\nPer-prompt means over blocks, fitted over prompts; 95 % interval with t. Per position, "
          "and over the 39 steps from the first prompt to the last. Within category: a fixed effect "
          "per category (eight runs of five positions).")
    print("\n| quantity | blocks | slope per position | 95 % interval | first to last | within category, "
          "per position | 95 % interval |")
    print("|---|---|---|---|---|---|---|")
    series = []
    for arm in A.ARMS:
        bl = [rep for rep in range(A.REPEATS) if (rep, arm) in cells]
        series.append((f"{arm}, log rate", bl, [st.mean(lr(rep, arm, t) for rep in bl) for t in use]))
    for arm in A.MTP:
        bl = blocks_of(arm)
        series.append((f"{arm} against the block's baselines", bl,
                       [st.mean(lr(rep, arm, t) - ref(rep, t) for rep in bl) for t in use]))
    xs = [pos[t] for t in use]
    gs = [cat[t] for t in use]
    for name, bl, ys in series:
        _, b, se, df = ols(xs, ys)
        q = A.t_quantile(0.975, df)
        bw, sew, dfw = within(xs, ys, gs)
        qw = A.t_quantile(0.975, dfw)
        print(f"| {name} | {len(bl)} | {pct(b, 3)} | {pct(b - q * se, 3)} to {pct(b + q * se, 3)} | "
              f"{pct(39 * b)} | {pct(bw, 3)} | {pct(bw - qw * sew, 3)} to {pct(bw + qw * sew, 3)} |")

    # ---- 4. text of the baselines ----------------------------------------------
    print("\n## 4. Text of the two baselines across blocks")
    multi = []
    for t in tags:
        outs = [(arm, rep, A.text(row(rep, arm, t))) for arm in A.BASES for rep in range(A.REPEATS)
                if (rep, arm) in cells]
        kinds = {}
        for arm, rep, s in outs:
            kinds.setdefault(s, []).append(f"{arm} rep{rep}")
        if len(kinds) > 1:
            multi.append((t, outs, kinds))
    n_runs = sum(1 for k in cells if k[1] in A.BASES)
    print(f"\nPrompts with more than one text over the {n_runs} counted baseline arm-runs: "
          f"{len(multi)} of {len(tags)}")
    for t, outs, kinds in multi:
        common = max(kinds, key=lambda s: len(kinds[s]))
        print(f"- {t}: {len(kinds)} texts; the most common from {len(kinds[common])} arm-runs")
        for s, who in kinds.items():
            if s is common:
                continue
            print(f"  - {', '.join(who)}: first differs at character {A.first_divergence(s, common)} "
                  f"of {len(common)} (this text {len(s)})")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
