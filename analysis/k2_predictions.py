"""Phase K (the power limit, decode rate and board energy, on the new model file):
planning figures, predictions, and the section's text.

    python3 analysis/k2_predictions.py > analysis/k2_predictions_output.md
    python3 analysis/k2_predictions.py --section

The second form prints PREREGISTRATION.md's "## Phase K:" section whole, up to
its dated addenda; the registration must be it, byte for byte.

Nothing here is measured. Every input is read from a file this repository
commits, and the script stops if a file lacks the line it reads or a run does
not have the shape the figures assume. Every output is a derivation under the
assumptions stated with it, not evidence.

Inputs:

- Phase M's run, results/m1_20261210_164550, read with analysis/m_report.py's
  loader: the new file's four arms (no speculation and depths 1 to 3), their
  rates, their terms by prompt and block, their request and arm-run times, and
  its 1 s telemetry (each arm's power in its decode windows and over its
  arm-runs, and the card's temperature as the session began).
- Phase I's run, results/i1_20261212_075103, and its telemetry: the new file's
  power in decode windows with responses of up to 2,048 tokens, described.
- Phase L1's power block, results/l1_20261205_004021: llama-bench tg128 at
  420, 350, 280 and 220 W, the model of the rate under a cap.
- The loaded probe of this card's energy readings,
  analysis/diag/nvml_energy_reads_loaded/windows.csv and its report, which set
  the tolerance between the counter and the field-186 integral and the length
  a window needs; its stopped first run,
  analysis/diag/nvml_energy_reads_loaded_stopped_20261213/power.txt, which
  shows the enforced limit lagging a change; and the idle probe,
  analysis/diag/nvml_energy_reads_output.txt (what a read of the counter costs).
- The model files' record, docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json,
  checked against Phase M's section (analysis/j2_predictions.py's model_files).

In a git work tree the script refuses a run directory that holds a file git
does not track or a tracked file that was modified. Python 3 standard library
only.
"""
from __future__ import annotations

import bisect
import contextlib
import csv
import datetime as dt
import io
import json
import math
import random
import re
import statistics as st
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_more as GM  # noqa: E402
import g_predictions as GP  # noqa: E402
import h_predictions as HP  # noqa: E402
import j2_predictions as J2  # noqa: E402
import m_predictions as MP  # noqa: E402
import m_report as MR  # noqa: E402

RUN_M = "results/m1_20261210_164550"
RUN_I = "results/i1_20261212_075103"
RUN_L1 = "results/l1_20261205_004021"
PROBE = "analysis/diag/nvml_energy_reads_loaded"
PROBE_STOPPED = "analysis/diag/nvml_energy_reads_loaded_stopped_20261213"
PROBE_IDLE = "analysis/diag/nvml_energy_reads_output.txt"
PROMPTS = "bench/prompts/h_prompts.jsonl"
PREREG = "PREREGISTRATION.md"
HEADING = "## Phase K: the power limit, decode rate and board energy, on the new file"

BASE = MP.NEW_BASE                         # baseline-pr33778-mtp1207
NEW = {n: MP.NEW[n] for n in (1, 2, 3)}    # spec-mtpe-nN-pr33778-mtp1207
ARMS = (BASE, NEW[1], NEW[2], NEW[3])
DEPTH = {BASE: 0, NEW[1]: 1, NEW[2]: 2, NEW[3]: 3}
DEPTHS = (NEW[1], NEW[2], NEW[3])
PAIRS = [(a, BASE) for a in DEPTHS] + [(NEW[2], NEW[1]), (NEW[3], NEW[1]), (NEW[3], NEW[2])]
LIMITS = (420, 350, 280, 250, 220)         # W, in a descending pass
REF = 420
CAPPED = LIMITS[1:]
L1_LIMITS = (420, 350, 280, 220)
SEED = 20261224                            # the Williams rows' order at each limit
PASSES = 4                                 # each limit one 4 x 4 Williams square over the passes
PASS_OPTIONS = (4, 8)
BUDGET_H = 10.0                            # the run at beta = 1, settling at its cap after every change
AIM_H = 9.0                                # what the phase aims for, the probe's settling times at beta = 1
VERDICT_P = 0.8                            # a direction is predicted where a verdict is this likely
CAP = MP.CAP                               # 512
HANG_S = 120
MIN_L1_SAMPLES = 3
FLOOR_S = 30
P8_WAIT_S = 60
WARM_C = 2                                 # the card is warm within this of its working temperature
LIMIT_WAIT_S = 15                          # the most a change waits for the enforced limit, a try
LIMIT_POLL_S = 0.5
LIMIT_TRIES = 3                            # tries of a change of the limit ("three tries in all")
STATE_S = 1                                # the sampler's state record, "once a second"
PILOT_PROMPTS = 2                          # the load pilot's requests an arm, "the first two of the 100 prompts"
MIN_PASSES = 3                             # of four, for a prompt or a window pair kept
MAX_OUT = 10                               # prompts of 100 left out before a comparison is not judged
CRASH_P = 0.05                             # Phase G's crash rule: an MTP arm fails it below this p
FIELD_S = 0.1                              # the sampler reads field 186 this often
F186_PERIOD_S = 0.5                        # field 186 changed this often in the loaded probe
F186_PERIOD_TOL_S = 0.05                   # an interval between changes within this of the period
F186_SHIFTS = (-0.5, -0.2, 0.2, 0.5)       # field 186's times moved by these, the 1 s windows reread
F186_SHIFT_SAID = 0.2                      # the shift the section quotes
GAP_S = 0.25                               # the longest gap between field-186 samples a window may hold
STALL_S = 2                                # the sampler silent this long stops the run
# after a change of the limit: settled when the temperature moved by at most SETTLE_C over the last
# SETTLE_SPAN_S, at least SETTLE_SPAN_S and at most SETTLE_CAP_S after the change
SETTLE_C = 1
SETTLE_SPAN_S = 120
SETTLE_CAP_S = 300                         # from each settling attempt's first request
SETTLE_RESTARTS = 2                        # crashes during a block's settling before a third stops the run
SETTLE_SPAN_SUGGESTED_S = 60               # the shorter span, read on the probe for comparison
SERVER_GAP_S = 60                          # Phase M's arm-runs this close follow each other directly
NVML_H = "`nvml.h` of the CUDA 13.3 toolkit"
# clock event reasons read by bit (nvml.h): the software power cap, software and hardware thermal
# slowdown, the hardware power brake
SW_POWER_CAP, SW_THERMAL, HW_THERMAL, HW_POWER_BRAKE = 0x4, 0x20, 0x40, 0x80

ALPHA = 0.05
KN_LEVEL = 0.90
EQUIV = 0.01
Q1_LEVEL = 1 - ALPHA / (len(PAIRS) * len(LIMITS))          # six pairs x five limits, rate and energy each
Q2_ONE_SIDED = 1 - ALPHA / 2                                # Phase A's one-sided 95 %, over the two others
Q3_ONE_SIDED = 1 - ALPHA / (len(LIMITS) - 1)                # the same over the four other limits
Q3_LEVEL = 1 - ALPHA / (len(ARMS) * len(CAPPED))            # four arms x four capped limits
NEAR = 0.98                                                 # Phase A's form: within 2 %
TEXT_SAME = 0.98
SIM_N = 20000
SIM_SEED = SEED

# the loaded probe: the tolerance is twice the largest distance between the counter and the
# field-186 integral over its windows of at least TOL_FROM_S, rounded up to TOL_STEP
TOL_FROM_S = 60
TOL_FACTOR = 2
TOL_STEP = 0.001
PROBE_LENGTHS = (1, 10, 60, 300)

WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten"}

untracked_or_modified = HP.untracked_or_modified
read, grab = J2.read, J2.grab


def tracked_only(rel: str) -> None:
    bad = untracked_or_modified(rel)
    if bad:
        raise SystemExit(f"{rel}: holds files git does not track or that were modified "
                         f"({len(bad)}, first {bad[0]}); the planning figures read tracked results only")


# ------------------------------------------------------------- reading ----
def load_m1():
    """Phase M's counted requests of the new file's four arms, {(arm, block, tag): row}, with the
    table, prompt order, blocks and the loader's data."""
    tracked_only(RUN_M)
    data = MR.load(ROOT / RUN_M)
    if data["problems"]:
        raise SystemExit(f"{RUN_M}: its loader reports problems ({data['problems'][0]})")
    tab = MR.table(data["attempts"])
    rows = {k: a["row"] for k, a in tab.items() if k[0] in ARMS}
    order = list(data["order"])
    blocks = sorted({k[1] for k in rows})
    if blocks != list(range(MR.REPEATS)) or any((a, b, t) not in rows for a in ARMS for b in blocks for t in order):
        raise SystemExit(f"{RUN_M}: the figures need every request of {', '.join(ARMS)} counted")
    if MR.left_out(tab):
        raise SystemExit(f"{RUN_M}: prompts left out: {sorted(MR.left_out(tab))}")
    return rows, tab, order, blocks, data


def trace(run: str, tab: dict, data: dict, arms) -> tuple[list, list, dict]:
    """(1 s samples, their times, {key: (decode window, the request's start)}) of a run."""
    samples = D.telemetry(ROOT / run)
    if not samples:
        raise SystemExit(f"{run}/telemetry.csv: no samples")
    win = GM.windows({k: a for k, a in tab.items() if k[0] in arms}, data["records"])
    return samples, [s["t"] for s in samples], {k: (dw, pre[1]) for k, (dw, pre) in win.items()}


def window_samples(samples, ts, lo, hi) -> list:
    i, j = bisect.bisect_left(ts, lo), bisect.bisect_right(ts, hi)
    if j > i:
        return samples[i:j]
    m = (lo + hi) / 2
    c = min((x for x in (i - 1, i) if 0 <= x < len(samples)), key=lambda x: abs(ts[x] - m))
    return [samples[c]]


def integral(samples, ts, lo, hi) -> float:
    """Joules between lo and hi: the trapezoid of the samples, linear between them and held
    flat beyond the first and the last."""
    def at(t):
        i = bisect.bisect_left(ts, t)
        if i <= 0:
            return samples[0]["w"]
        if i >= len(ts):
            return samples[-1]["w"]
        t0, t1 = ts[i - 1], ts[i]
        return samples[i - 1]["w"] + (samples[i]["w"] - samples[i - 1]["w"]) * (t - t0) / (t1 - t0)
    i, j = bisect.bisect_right(ts, lo), bisect.bisect_left(ts, hi)
    pts = [(lo, at(lo))] + [(ts[k], samples[k]["w"]) for k in range(i, j)] + [(hi, at(hi))]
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


def l1_power() -> dict:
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


def l1_model(l1: dict):
    """(P0 by round, kappa, {(limit, round): beta}, pooled beta at 220 W, the rate kept at 220 W):
    the rate taken as falling with the power the cap leaves as (kappa L / P0) ** beta once
    kappa L < P0."""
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


def probe_windows() -> list[dict]:
    """The loaded probe's windows, each with its limit, nominal length, whether field 186 was read
    inside it, whether it was kept, and its counter / field 186 and counter / 1 s power in %."""
    tracked_only(PROBE)
    if not (ROOT / PROBE / "PROBE_COMPLETE").exists():
        raise SystemExit(f"{PROBE}: the probe did not complete")
    for marker in ("POWER_NOT_RESTORED", "OFFSETS_NOT_RESTORED", "WATCHDOG_RESTORED"):
        if (ROOT / PROBE / marker).exists():
            raise SystemExit(f"{PROBE}: holds {marker}")
    out = []
    with open(ROOT / PROBE / "windows.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append({"limit": int(r["limit"]), "nominal": float(r["nominal"]), "field": r["field_on"] == "True",
                        "kept": r["steady"] == "True", "seconds": float(r["seconds"]),
                        "c_f": float(r["c_f"]) if r["c_f"] else None, "c_u": float(r["c_u"]) if r["c_u"] else None,
                        "watts": float(r["watts"])})
    lims = sorted({w["limit"] for w in out}, reverse=True)
    if lims != [420, 280, 220] or any(not w["kept"] for w in out):
        raise SystemExit(f"{PROBE}: the figures need every window kept at 420, 280 and 220 W")
    return out


def probe_settle() -> tuple[list, list]:
    """([(to W, seconds)] of the probe's changes, [(set W, power.limit, enforced)] of the stopped
    run's read-backs, which came before the enforced limit followed)."""
    text = read(f"{PROBE}/power.txt")
    done = [(int(w), float(s)) for w, s in re.findall(r"set (\d+) W\ttry 1\trc 0\t.*?read back after ([0-9.]+) s",
                                                       text)]
    lag = [(int(w), float(a), float(b)) for w, a, b in
           re.findall(r"set (\d+) W\ttry \d\trc 0\tpower\.limit, enforced\.power\.limit \(([0-9.]+), ([0-9.]+)\)",
                      read(f"{PROBE_STOPPED}/power.txt"))]
    if not done or not lag or not any(round(b) != w for w, _, b in lag):
        raise SystemExit(f"{PROBE}, {PROBE_STOPPED}: power.txt does not show the changes and the lag")
    return done, lag


def probe_idle() -> tuple[float, float]:
    """(the most a read of the counter lost on the idle card, in J and in ms of its power)."""
    tracked_only(PROBE_IDLE)
    rows = re.findall(r"^\| [^|]+ \| [0-9.]+ \| [0-9.]+ \| [0-9.]+ \| ([0-9.]+) \| ([0-9.]+) \|$", read(PROBE_IDLE),
                      re.M)
    if len(rows) != 5:
        raise SystemExit(f"{PROBE_IDLE}: the summary needs five rows")
    return max(float(a) for a, _ in rows), max(float(b) for _, b in rows)


def probe_header() -> dict:
    """The loaded probe's commit and the card's power limit range, from its report."""
    rel = f"{PROBE}/report.md"
    m = grab(rel, r"^- power limit: default (\d+) mW, minimum (\d+) mW, maximum (\d+) mW \(NVML\)$")
    c = grab(rel, r"^- script at commit ([0-9a-f]{40})$")
    return {"default": int(m.group(1)) // 1000, "min": int(m.group(2)) // 1000, "max": int(m.group(3)) // 1000,
            "commit": c.group(1)[:7]}


def tolerance(ws: list[dict]) -> tuple[float, float]:
    """(the largest |log(counter / field 186)| over the probe's windows of at least TOL_FROM_S,
    the tolerance: that times TOL_FACTOR, rounded up to TOL_STEP)."""
    far = max(abs(math.log(w["c_f"] / 100)) for w in ws if w["field"] and w["nominal"] >= TOL_FROM_S)
    return far, math.ceil(TOL_FACTOR * far / TOL_STEP - 1e-9) * TOL_STEP


def probe_trace() -> tuple[list, list, list]:
    """The loaded probe's readings, each timed at the midpoint of its call: [(time, mW, NVML's
    timestamp in s on the Unix clock less the time on the monotonic one)] of field 186, [(time, mJ)]
    of the counter, and the windows' rows in order."""
    rep = read(f"{PROBE}/report.md")
    m = re.search(r"^- started .*?; the clocks then: Unix ([0-9.]+), monotonic ([0-9.]+) ", rep, re.M)
    if not m:
        raise SystemExit(f"{PROBE}/report.md: no clock pair")
    off = float(m.group(1)) - float(m.group(2))
    field, counter = [], []
    with open(ROOT / PROBE / "samples.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = (float(r["t_before"]) + float(r["t_after"])) / 2
            if r["kind"] == "field186":
                field.append((t, int(r["value"]), int(r["nvml_us"]) / 1e6 - off - t))
            elif r["kind"] == "counter":
                counter.append((t, int(r["value"])))
    with open(ROOT / PROBE / "windows.csv", encoding="utf-8") as f:
        wins = list(csv.DictReader(f))
    if len(counter) != 2 * len(wins):
        raise SystemExit(f"{PROBE}: {len(counter)} counter reads for {len(wins)} windows, not two each")
    return field, counter, wins


def window_ratios(field: list, counter: list, wins: list, shift: float = 0.0) -> list:
    """Each window's counter over its field-186 integral, %, with field 186's times moved by `shift`
    seconds (None without field 186 inside, or without a sample beyond an end), the probe's own
    trapezoid."""
    sys.path.insert(0, str(ROOT / "analysis" / "diag"))
    import nvml_energy_reads as NR
    pts = [(t + shift, mw / 1000) for t, mw, _ in field]
    out = []
    for i, w in enumerate(wins):
        (t0, e0), (t1, e1) = counter[2 * i], counter[2 * i + 1]
        e = NR.trapezoid(pts, t0, t1)[0] if w["field_on"] == "True" else None
        out.append(None if e is None else 100 * (e1 - e0) / 1000 / e)
    return out


def probe_field186() -> dict:
    """How field 186 behaves in the loaded probe: how often a read repeats the one before, the
    interval between changes, NVML's timestamp against the read's midpoint, and the 1 s windows'
    ratios read with field 186 moved in time and without the probe's last window."""
    field, counter, wins = probe_trace()
    same = sum(a[1] == b[1] for a, b in zip(field, field[1:]))
    chg = [field[i + 1][0] for i in range(len(field) - 1) if field[i + 1][1] != field[i][1]]
    gaps = [b - a for a, b in zip(chg, chg[1:])]
    near = sum(abs(g - F186_PERIOD_S) <= F186_PERIOD_TOL_S for g in gaps)
    lag = [x[2] for x in field]
    base = window_ratios(field, counter, wins)
    recomputed = max(abs(r - float(w["c_f"])) for r, w in zip(base, wins) if r is not None)
    if recomputed > 0.001:
        raise SystemExit(f"{PROBE}: the windows' ratios do not recompute from samples.csv ({recomputed:.4f} %)")
    ones = [i for i, w in enumerate(wins) if float(w["nominal"]) == 1 and w["field_on"] == "True"]
    last = max(ones, key=lambda i: int(wins[i]["seq"]))
    rest = [math.log(base[i] / 100) for i in ones if i != last]
    moved = {}
    for sh in F186_SHIFTS:
        v = window_ratios(field, counter, wins, sh)
        moved[sh] = max(abs(math.log(v[i] / base[i])) for i in ones if i != last and v[i] is not None)
    return {"reads": len(field), "same": same, "changes": len(chg), "gaps": len(gaps), "near": near,
            "gap_median": st.median(gaps), "lag_ms": (1000 * min(lag), 1000 * max(lag)),
            "last": (wins[last]["limit"], base[last], float(wins[last]["c_u"])),
            "rest_far": max(abs(x) for x in rest), "rest_sd": st.stdev(rest),
            "all_sd": st.stdev(math.log(base[i] / 100) for i in ones), "rest_median": st.median(rest),
            "moved": moved, "n_one": len(ones)}


def probe_settling(span: float = SETTLE_SPAN_S, rs: list | None = None) -> list[tuple]:
    """[(from W, to W, seconds until settled, temperature at the first sample after the change and
    then, SM MHz then and then, the temperature SETTLE_CAP_S after the change, the last temperature
    before the change, the seconds between that sample and the first after)] for each change in the
    loaded probe's 1 s state: settled at the first sample at least `span` after the change at which the
    1 s temperatures over the last `span` lie within SETTLE_C of each other, max less min. The probe's
    load ran on through the change, so the span starts at the change; in the run it starts at the
    settling's first request."""
    if rs is None:
        with open(ROOT / PROBE / "state.csv", encoding="utf-8") as f:
            rs = list(csv.DictReader(f))
    t = [float(r["t"]) for r in rs]
    out = []
    for i in range(1, len(rs)):
        a, b = int(rs[i - 1]["target_w"]), int(rs[i]["target_w"])
        if a == b:
            continue
        for j in range(i, len(rs)):
            if t[j] - t[i] < span:
                continue
            k = bisect.bisect_left(t, t[j] - span)
            seen = [int(r["temp_c"]) for r in rs[k:j + 1]]
            if max(seen) - min(seen) <= SETTLE_C:
                break
        else:
            raise SystemExit(f"{PROBE}/state.csv: the change to {b} W never settled")
        c = bisect.bisect_left(t, t[i] + SETTLE_CAP_S)
        out.append((a, b, t[j] - t[i], int(rs[i]["temp_c"]), int(rs[j]["temp_c"]), int(rs[i]["sm_mhz"]),
                    int(rs[j]["sm_mhz"]), int(rs[c]["temp_c"]), int(rs[i - 1]["temp_c"]), t[i] - t[i - 1]))
    if not out:
        raise SystemExit(f"{PROBE}/state.csv: no change of the limit")
    return out


def m_thermal(pl) -> dict:
    """{arm: (samples in its decode windows, with software thermal slowdown, hardware thermal
    slowdown, the hardware power brake, the highest temperature)} over Phase M's blocks 1 to 9, read
    from its 1 s trace's clock event reasons."""
    tz = D.tz_of(ROOT / RUN_M)
    rows = []
    with open(ROOT / RUN_M / "telemetry.csv", encoding="utf-8") as f:
        rd = csv.reader(f)
        head = [h.strip() for h in next(rd)]
        for r in rd:
            if len(r) != len(head):
                continue
            d = dict(zip(head, (x.strip() for x in r)))
            try:
                t = dt.datetime.strptime(d["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
                rows.append((t, int(d["clocks_event_reasons.active"], 16), float(d["temperature.gpu"])))
            except (KeyError, ValueError):
                continue
    ts = [r[0] for r in rows]
    out = {}
    for a in ARMS:
        ss = []
        for b in pl.warm:
            for t_ in pl.order:
                (lo, hi), _ = pl.win[(a, b, t_)]
                ss += rows[bisect.bisect_left(ts, lo):bisect.bisect_right(ts, hi)]
        out[a] = (len(ss), sum(bool(r[1] & SW_THERMAL) for r in ss), sum(bool(r[1] & HW_THERMAL) for r in ss),
                  sum(bool(r[1] & HW_POWER_BRAKE) for r in ss), max(r[2] for r in ss))
    return out


def m_server_change(pl) -> tuple[float, int, int, int, int]:
    """(the median gap in seconds, the least, median and most fall in C, the gaps read) between Phase M's adjacent
    arm-runs, all ten arms, a gap of at most SERVER_GAP_S: one server stopped and the next started and
    warmed up. The fall is the 1 s temperature at the end of the first arm-run less the lowest within
    the gap and the minute after it."""
    win = GM.windows(pl.tab, pl.data["records"])
    spans: dict = {}
    for (a, b, _), (dw, pre) in win.items():
        lo, hi = spans.get((a, b), (math.inf, -math.inf))
        spans[(a, b)] = (min(lo, pre[1]), max(hi, dw[1]))
    order = sorted(spans.values())
    gaps, falls = [], []
    for (_, h0), (l1, _) in zip(order, order[1:]):
        if l1 - h0 > SERVER_GAP_S:
            continue
        i, j = bisect.bisect_left(pl.ts, h0), bisect.bisect_right(pl.ts, l1 + 60)
        if i == 0 or j <= i:
            continue
        gaps.append(l1 - h0)
        falls.append(pl.samples[i - 1]["temp"] - min(x["temp"] for x in pl.samples[i:j]))
    if not gaps:
        raise SystemExit(f"{RUN_M}: no adjacent arm-runs")
    return st.median(gaps), int(min(falls)), int(st.median(falls)), int(max(falls)), len(gaps)


def m_text_same(pl) -> dict:
    """{arm: (pairs, pairs whose text is its block-1 text)}: Phase M's blocks 2 to 9 against block 1,
    the text read as Phase A reads it (reasoning and answer)."""
    out = {}
    for a in ARMS:
        first = pl.warm[0]
        pairs = [(b, t) for b in pl.warm[1:] for t in pl.order]
        same = sum(A.text(pl.rows[(a, b, t)]) == A.text(pl.rows[(a, first, t)]) for b, t in pairs)
        out[a] = (len(pairs), same)
    return out


# ------------------------------------------------------------- schedule ----
def ordered(rows: dict, passes: int):
    """[(block, pass, limit, arm order)] from each limit's rows: the passes alternate descending and
    ascending, and a limit's rows are taken one a pass, repeating every four passes."""
    out = []
    for p in range(passes):
        for lim in (LIMITS if p % 2 == 0 else LIMITS[::-1]):
            out.append((len(out) + 1, p + 1, lim, rows[lim][p % len(ARMS)]))
    return out


def draw_rows(rng: random.Random) -> dict:
    """{limit: the four rows of the runner's 4 x 4 Williams square, in an order drawn from rng},
    limit by limit in descending order."""
    base = GP.williams(len(ARMS))
    rows = {}
    for lim in LIMITS:
        r = [list(x) for x in base]
        rng.shuffle(r)
        rows[lim] = [[ARMS[i] for i in x] for x in r]
    return rows


def draw_schedule(passes: int = PASSES, seed: int = SEED):
    """(the schedule, the draws it took). The rows' order is drawn from one generator seeded with
    `seed`, all limits at a time, and drawn again from the same generator until the schedule meets
    `direction_problems`'s rule; the first draw that meets it is the schedule. The rule was set after
    the first draw, the schedule the registration of 6e65710 used, had been seen to put the same pair
    first after every step down, and before any Phase K data."""
    if passes % len(ARMS) or passes < len(ARMS):
        raise SystemExit(f"{passes} passes: each limit needs whole Williams squares of {len(ARMS)} rows")
    rng = random.Random(seed)
    for draw in range(1, 10001):
        sched = ordered(draw_rows(rng), passes)
        if not direction_problems(sched):
            return sched, draw
    raise SystemExit("no draw of 10,000 meets the rule on the arm first after a change")


def schedule(passes: int = PASSES, seed: int = SEED):
    return draw_schedule(passes, seed)[0]


def firsts_after_changes(sched) -> dict:
    """{limit: {"down": [...], "up": [...]}}: at each limit below the highest, the arm that runs first
    in each block entered by a step down and by a step up (the lowest is entered by no step up). Block 1
    follows the warm-up at 420 W and is entered by no change."""
    out = {lim: {"down": [], "up": []} for lim in CAPPED}
    prev = REF
    for _, _, lim, o in sched:
        if lim in out and lim != prev:
            out[lim]["down" if lim < prev else "up"].append(o[0])
        prev = lim
    return out


def direction_problems(sched) -> list[str]:
    """The arm first after a change runs right after the card has settled, which follows a step down
    by cooling and a step up by warming. At the four limits below the highest the pairs of arms first
    after a step down must all differ, and every arm must be first after a step down there exactly
    twice a square, so that no arm takes the same side of a change at every limit."""
    f = firsts_after_changes(sched)
    bad = []
    pairs = [frozenset(v["down"]) for v in f.values()]     # the arms, whatever how often
    if len(set(pairs)) != len(pairs):
        bad.append("after a step down the same pair of arms runs first at two limits: "
                   + "; ".join(f"{lim} W {sorted(v['down'])}" for lim, v in f.items()))
    m = max(1, len(sched) // (len(LIMITS) * len(ARMS)))        # squares at each limit
    for a in ARMS:
        k = sum(v["down"].count(a) for v in f.values())
        if k != 2 * m:
            bad.append(f"{a} runs first after a step down {k} times, not {2 * m}")
    return bad


def check_schedule(sched) -> None:
    """Every limit's mean block is the run's middle; at every limit every arm takes every position
    equally often and every ordered pair of arms is adjacent equally often; 420 W stands first and
    last; and the arms first after a change meet `direction_problems`'s rule."""
    mid = (len(sched) + 1) / 2
    bad = []
    n = len(ARMS)
    for lim in LIMITS:
        rows = [o for _, _, li, o in sched if li == lim]
        pos = [b for b, _, li, _ in sched if li == lim]
        if abs(st.mean(pos) - mid) > 1e-9:
            bad.append(f"{lim} W at mean block {st.mean(pos)}, not {mid}")
        for a in ARMS:
            places = [o.index(a) for o in rows]
            if any(places.count(i) != len(rows) // n for i in range(n)):
                bad.append(f"{a} at {lim} W takes the positions {places}")
        adj = [(o[i], o[i + 1]) for o in rows for i in range(n - 1)]
        if any(adj.count((a, b)) != len(rows) // n for a in ARMS for b in ARMS if a != b):
            bad.append(f"at {lim} W the arms' adjacencies are not balanced")
    if sched[0][2] != REF or sched[-1][2] != REF:
        bad.append("420 W does not stand first and last")
    bad += direction_problems(sched)
    if bad:
        raise SystemExit("the schedule is not balanced: " + "; ".join(bad))


def settled_firsts(sched) -> dict:
    """{limit: the arms that run first in a block entered by a change}: the arm-runs that run on the
    server the card settled with, at every limit."""
    out = {lim: [] for lim in LIMITS}
    prev = REF
    for _, _, lim, o in sched:
        if lim != prev:
            out[lim].append(o[0])
        prev = lim
    return out


def changes(sched) -> int:
    """How many blocks start at a limit other than the block before's (block 1 follows the warm-up
    at 420 W)."""
    prev, n = REF, 0
    for _, _, lim, _ in sched:
        n += lim != prev
        prev = lim
    return n


# ------------------------------------------------------------ variances ----
def two_way(x: dict, units: list, blocks: list) -> dict:
    return J2.components(x, units, blocks)


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def window_hw(var: float, n: int, level: float) -> float:
    """The half-width, in log units, of a mean over n passes of a log ratio with variance var a pass."""
    return A.t_quantile(1 - (1 - level) / 2, n - 1) * math.sqrt(var / n)


def p_shown(logm: float, se: float, q: float, df: float | None = None) -> float:
    """The probability that an interval of half-width q times the estimated standard error excludes
    1 on the side of logm, the estimate normal about logm with standard error se. With df, the
    estimated standard error is se times sqrt(chi2(df) / df), as a t interval's is, and the
    probability is integrated over it; without, it is se."""
    if se <= 0:
        return float(abs(logm) > 0)
    if df is None or df > 1000:
        return phi((abs(logm) - q * se) / se)
    # midpoints of CHI_STEPS equal steps of chi2(df)'s probability, the quantile found by bisection
    total = 0.0
    for k in range(CHI_STEPS):
        v = chi2_quantile((k + 0.5) / CHI_STEPS, df)
        total += phi((abs(logm) - q * se * math.sqrt(v / df)) / se)
    return total / CHI_STEPS


CHI_STEPS = 400


def chi2_cdf(x: float, df: float) -> float:
    """The chi-square distribution function: the regularized lower incomplete gamma P(df / 2, x / 2),
    by its series."""
    if x <= 0:
        return 0.0
    a, z = df / 2, x / 2
    term = total = 1 / a
    n = 0
    while term > 1e-15 * total:
        n += 1
        term *= z / (a + n)
        total += term
        if n > 100000:
            break
    return min(1.0, total * math.exp(-z + a * math.log(z) - math.lgamma(a)))


def chi2_quantile(q: float, df: float) -> float:
    lo, hi = 0.0, df + 50 * math.sqrt(2 * df) + 50
    for _ in range(100):
        mid = (lo + hi) / 2
        if chi2_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def kn_hold(c: dict, P: int, B_end: int = 1) -> tuple[float, float]:
    """(90 % half-width over prompts, probability the interval lies within 0.99 to 1.01) for one
    arm's last 420 W arm-run against its first, with no drift: the estimate's offset taken as normal
    with twice the arm's block term, both tails."""
    hw = A.t_quantile(1 - (1 - KN_LEVEL) / 2, P - 1) * math.sqrt(2 * max(c["se"], 0.0) / P)
    hi, lo = math.log(1 + EQUIV) - hw, math.log(1 - EQUIV) + hw
    sd = math.sqrt(2 * max(c["sb"], 0.0) + 2 * max(c["se"], 0.0) / P)
    if hi <= lo:
        return hw, 0.0
    return hw, (1.0 if sd == 0 else phi(hi / sd) - phi(lo / sd))


# ------------------------------------------------------------ the rules ----
def phase_a(est: dict, bound: dict, lower_better: bool) -> str:
    """Phase A's form over the depths: the reference is the depth with the best estimate (the highest
    rate, or the least energy); a depth is near it unless its ratio to the reference has a one-sided
    bound past 0.98 (rate: an upper bound below 0.98; energy: a lower bound above 1 / 0.98), that is,
    unless it is shown more than 2 % worse; the choice is the smallest near depth. est[a] is a
    depth's log estimate against a common arm; bound[(a, ref)] the one-sided bound of log(a / ref)."""
    ref = (min if lower_better else max)(est, key=lambda a: (est[a], DEPTH[a]))
    near = [a for a in est if a == ref or not (bound[(a, ref)] > -math.log(NEAR) if lower_better
                                               else bound[(a, ref)] < math.log(NEAR))]
    return min(near, key=lambda a: DEPTH[a])


def highest_shown(lower: dict) -> int | None:
    """The bend in the rate: the highest capped limit at which an arm's rate is shown lower than at
    420 W, or None if at none."""
    shown = [lim for lim in CAPPED if lower[lim]]
    return max(shown) if shown else None


def least_energy_limit(est: dict, bound: dict) -> int:
    """The bend in the energy, in Phase A's form over the limits: the reference is the limit with the
    least energy per token (the arm's own at the limit over its own at 420 W, est[lim], 0 at 420 W);
    a limit is near it unless its energy over the reference's has a one-sided lower bound above
    1 / 0.98; the choice is the highest near limit, the one that costs the least rate."""
    ref = min(est, key=lambda lim: (est[lim], -lim))
    near = [lim for lim in est if lim == ref or not bound[(lim, ref)] > -math.log(NEAR)]
    return max(near)


# ------------------------------------------------------------ the text ----
WIDTH = J2.WIDTH
ITEM = J2.ITEM
MARKDOWN = J2.MARKDOWN
UNIT = re.compile(r"(\d) (%|h\b|s\b|ms\b|MiB\b|min\b|W\b|J\b|kJ\b|C\b|MHz\b|x \d)")
fform = J2.fform
prob = J2.prob


def wrap(unit: str) -> str:
    """One paragraph or list item wrapped at WIDTH, a number and its unit on one line (and "4 x 4" whole);
    no later line may start what Markdown reads as a list, heading, table row or quote."""
    if unit.startswith("#"):
        return unit
    m = ITEM.match(unit)
    pre = m.group(1) if m else ""
    body = unit[len(pre):]
    while True:
        new = UNIT.sub(lambda g: g.group(1) + "\u00a0" + g.group(2).replace(" ", "\u00a0"), body)
        if new == body:
            break
        body = new
    lines = textwrap.wrap(body, WIDTH, initial_indent=pre, subsequent_indent=" " * len(pre),
                          break_on_hyphens=False, break_long_words=False)
    for line in lines[1:]:
        if MARKDOWN.match(line[len(pre):]):
            raise SystemExit(f"a wrapped line reads as Markdown: {line[:30]!r}")
    return "\n".join(x.replace("\u00a0", " ") for x in lines)


def render(units: list[str]) -> str:
    """Units as markdown: list items on consecutive lines, anything else a paragraph of its own."""
    out = ""
    for i, u in enumerate(units):
        if i:
            out += "\n" if ITEM.match(u) and ITEM.match(units[i - 1]) else "\n\n"
        out += wrap(u)
    return out + "\n"


def r2(x: float) -> str:
    return str(D.round2(x))


def span(lo: float, hi: float) -> str:
    a, b = r2(lo), r2(hi)
    return a if a == b else f"{a} to {b}"


def pct(x: float, nd: int = 2) -> str:
    return f"{100 * x:.{nd}f} %"


def name(arm: str) -> str:
    return "no speculation" if arm == BASE else f"depth {DEPTH[arm]}"


def listed(xs) -> str:
    return J2.listed(list(xs))


# ------------------------------------------------------------------ plan ----
class Plan:
    """Phase M's rows and trace, read once, and what the design needs from them."""

    def __init__(self):
        self.rows, self.tab, self.order, self.blocks, self.data = load_m1()
        self.samples, self.ts, self.win = trace(RUN_M, self.tab, self.data, ARMS)
        self.sched_m = self.data["man"]["schedule"]
        self.first = self.sched_m[0][0]
        self.warm = self.warm_blocks()
        self.l1 = l1_power()
        self.p0_l1, self.kappa, self.beta, self.beta_pool, self.r_low = l1_model(self.l1)
        self.b_lo = min(self.beta[(220, rd)] for rd in (1, 2))
        self.b_hi = max(self.beta[(220, rd)] for rd in (1, 2))
        self.betas = (self.b_lo, self.beta_pool, self.b_hi)
        allrows = {k: a["row"] for k, a in self.tab.items()}
        self.arm_over, self.m_span, self.m_runs = J2.overhead(RUN_M, allrows, self.data)
        self.req_over = sum(r["wall_ms"] - r["predicted_ms"] for r in allrows.values()) / 1000 / len(allrows)
        W, O = self.warm, self.order
        self.p0 = {a: st.mean(self.wpow(a, b, t) for t in O for b in W) for a in ARMS}
        self.runs = {(a, b): self.arm_run(a, b) for a in ARMS for b in W}
        self.rate_c = {(a, c): two_way({(t, b): self.lrate(a, b, t) - self.lrate(c, b, t) for t in O for b in W}, O, W)
                       for a, c in PAIRS}
        self.own_c = {a: two_way({(t, b): self.lrate(a, b, t) for t in O for b in W}, O, W) for a in ARMS}
        self.e_var = {(a, c): st.variance([math.log(self.runs[(a, b)]["e"] / self.runs[(c, b)]["e"]) for b in W])
                      for a, c in PAIRS}
        self.e_est = {(a, c): st.mean(math.log(self.runs[(a, b)]["e"] / self.runs[(c, b)]["e"]) for b in W)
                      for a, c in PAIRS}
        self.e_own = {a: st.variance([math.log(self.runs[(a, b)]["e"]) for b in W]) for a in ARMS}
        self.s_dec = {a: st.mean(self.runs[(a, b)]["dec"] / self.runs[(a, b)]["e"] for b in W) for a in ARMS}
        p0p = {a: {t: st.mean(self.wpow(a, b, t) for b in W) for t in O} for a in ARMS}
        self.p0_range = {a: (min(p0p[a].values()), max(p0p[a].values())) for a in ARMS}
        self.p0_lsd = {a: st.stdev(math.log(v) for v in p0p[a].values()) for a in ARMS}

    def warm_blocks(self) -> list:
        """Phase M's blocks after the first: its first arm-run started from a cold card."""
        return self.blocks[1:]

    def lrate(self, a, b, t):
        return D.rate(self.rows[(a, b, t)]) + math.log(1000)

    def wpow(self, a, b, t):
        (lo, hi), _ = self.win[(a, b, t)]
        return st.mean(s["w"] for s in window_samples(self.samples, self.ts, lo, hi))

    def arm_run(self, a, b) -> dict:
        """An arm-run's span, from its first request's start to its last response, on the 1 s trace:
        its energy per generated token, the decode windows' share of it, its length and power."""
        keys = [(a, b, t) for t in self.order]
        n = sum(self.rows[k]["predicted_n"] for k in keys)
        lo, hi = min(self.win[k][1] for k in keys), max(self.win[k][0][1] for k in keys)
        e = integral(self.samples, self.ts, lo, hi)
        dec = sum(integral(self.samples, self.ts, *self.win[k][0]) for k in keys)
        return {"e": e / n, "dec": dec / n, "s": hi - lo, "w": e / (hi - lo), "n": n}

    # the model
    def x(self, a, lim):
        return share(lim, self.p0[a], self.kappa)

    def rate_f(self, a, lim, b_):
        return self.x(a, lim) ** b_

    def energy_f(self, a, lim, b_):
        """An arm-run's energy per token at lim over its own at 420 W: the decode windows' share
        scaled by x ** (1 - beta), the rest of the span (prefill and the gaps) taken as unchanged."""
        return self.s_dec[a] * self.x(a, lim) ** (1 - b_) + (1 - self.s_dec[a])

    def rate_m(self, a, c, lim, b_):
        """Model log rate of a over c at lim."""
        base = self.rate_c[(a, c)]["m"]
        return base + math.log(self.rate_f(a, lim, b_) / self.rate_f(c, lim, b_))

    def energy_m(self, a, c, lim, b_):
        return self.e_est[(a, c)] + math.log(self.energy_f(a, lim, b_) / self.energy_f(c, lim, b_))

    # precision
    def rate_se(self, a, c, passes=PASSES):
        return HP.plan(self.rate_c[(a, c)], len(self.order), passes)

    def energy_se(self, a, c, passes=PASSES):
        return math.sqrt(self.e_var[(a, c)] / passes), passes - 1

    def across_rate(self, a, b_, passes=PASSES):
        """An arm's rate at a capped limit over its own at 420 W in the same pass: twice its own block
        and residual terms, and a prompt term of beta times its decode power's log SD over prompts."""
        c = self.own_c[a]
        return HP.plan({"sp": (b_ * self.p0_lsd[a]) ** 2, "sb": 2 * max(c["sb"], 0.0), "se": 2 * max(c["se"], 0.0)},
                       len(self.order), passes)

    def across_energy(self, a, passes=PASSES):
        return math.sqrt(2 * self.e_own[a] / passes), passes - 1

    # cost
    def arm_run_s(self, a, lim, b_):
        rr = self.rate_f(a, lim, b_)
        return self.arm_over + sum(st.mean(self.rows[(a, b, t)]["predicted_ms"] for b in self.warm) / 1000
                                   + self.req_over for t in self.order) / rr

    def warmup_s(self):
        return self.arm_run_s(BASE, REF, 1.0)

    def hours(self, passes, b_, settle_s=0.0):
        """The run: the blocks, the warm-up arm-run, two floor windows, and settle_s of settling load
        after each change of the limit."""
        blocks_s = passes * sum(self.arm_run_s(a, lim, b_) for a in ARMS for lim in LIMITS)
        n = changes(schedule(passes))
        return (blocks_s + self.warmup_s() + 2 * (P8_WAIT_S + FLOOR_S) + n * settle_s) / 3600


def estimated(rng: random.Random, se: float, df: float) -> float:
    """A draw of the standard error a t interval estimates: se times sqrt(chi2(df) / df)."""
    return se * math.sqrt(rng.gammavariate(df / 2, 2) / df)


def simulate_rule(pl: Plan, lim: int, b_: float, metric: str, rng: random.Random) -> dict:
    """{depth arm: share of SIM_N draws in which Phase A's form chooses it} at lim under beta b_.
    Depth 2 over depth 1 and depth 3 over depth 2 are drawn independently, each normal about the
    model's log ratio with its planning standard error, and depth 3 over depth 1 is their sum; each
    pair's one-sided bound takes that pair's t quantile times a draw of its estimated standard error."""
    n1, n2, n3 = DEPTHS
    model = pl.rate_m if metric == "rate" else pl.energy_m
    se_of = pl.rate_se if metric == "rate" else pl.energy_se
    m21, m32 = model(n2, n1, lim, b_), model(n3, n2, lim, b_)
    s21, s32 = se_of(n2, n1)[0], se_of(n3, n2)[0]
    q = {}
    for a, c in ((n2, n1), (n3, n1), (n3, n2)):
        se, df = se_of(a, c)
        q[(a, c)] = (se, A.t_quantile(Q2_ONE_SIDED, df), df)
    sign = -1 if metric == "energy" else 1         # an upper bound for the rate, a lower one for energy
    count = {a: 0 for a in DEPTHS}
    for _ in range(SIM_N):
        d21, d32 = rng.gauss(m21, s21), rng.gauss(m32, s32)
        est = {n1: 0.0, n2: d21, n3: d21 + d32}
        bound = {}
        for (a, c), (se, qq, df) in q.items():
            d = est[a] - est[c]
            se_hat = estimated(rng, se, df)
            bound[(a, c)] = d + sign * qq * se_hat
            bound[(c, a)] = -d + sign * qq * se_hat
        count[phase_a(est, bound, metric == "energy")] += 1
    return {a: n / SIM_N for a, n in count.items()}


def simulate_turn(pl: Plan, a: str, b_: float, rng: random.Random) -> dict:
    """{limit or None: share of SIM_N draws in which it is the highest limit at which the arm's rate is
    shown lower than at 420 W}. Each capped limit's estimate is normal about the model's log ratio with
    the planning standard error, half of whose variance is its 420 W arm-run's, shared by all four
    limits of a pass; the interval is question 3's, its standard error drawn as estimated."""
    se, df = pl.across_rate(a, b_)
    q = A.t_quantile(1 - (1 - Q3_LEVEL) / 2, df)
    mean = {lim: math.log(pl.rate_f(a, lim, b_)) for lim in CAPPED}
    count: dict = {}
    for _ in range(SIM_N):
        c = rng.gauss(0, se / math.sqrt(2))
        lower = {lim: mean[lim] + rng.gauss(0, se / math.sqrt(2)) - c + q * estimated(rng, se, df) < 0
                 for lim in CAPPED}
        turn = highest_shown(lower)
        count[turn] = count.get(turn, 0) + 1
    return {k: n / SIM_N for k, n in count.items()}


def simulate_least(pl: Plan, a: str, b_: float, rng: random.Random) -> float:
    """The share of SIM_N draws in which Phase A's form over the limits gives the lowest limit as the
    limit of least energy per token. Each limit's log energy per token is drawn alone, so that a
    difference of two has the planning error of a ratio of two windows over the passes; the bound is
    one-sided at question 3's energy level, each pair's standard error drawn as estimated."""
    es, edf = pl.across_energy(a)
    q = A.t_quantile(Q3_ONE_SIDED, edf)
    mean = {lim: math.log(pl.energy_f(a, lim, b_)) for lim in LIMITS}
    hit = 0
    for _ in range(SIM_N):
        est = {lim: rng.gauss(mean[lim], es / math.sqrt(2)) for lim in LIMITS}
        se_hat = {frozenset((x, y)): estimated(rng, es, edf) for x in LIMITS for y in LIMITS if x < y}
        bound = {(x, y): est[x] - est[y] - q * se_hat[frozenset((x, y))] for x in LIMITS for y in LIMITS if x != y}
        hit += least_energy_limit(est, bound) == LIMITS[-1]
    return hit / SIM_N


def i_power() -> dict:
    """{arm: (SM MHz, W, samples with the power cap, samples)} in Phase I's decode windows, from its
    report."""
    rel = "analysis/i_report_i1_20261212_075103.md"
    out = {}
    for a in ARMS:
        m = grab(rel, rf"^- {re.escape(a)}, decode windows: SM (\d+) MHz, (\d+) W, power cap in (\d+) of (\d+) samples$")
        out[a] = tuple(int(x) for x in m.groups())
    return out


# ------------------------------------------------------------------ main ----
def main() -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sec = figures()
    sys.stdout.write(sec if "--section" in sys.argv[1:] else buf.getvalue())
    return 0


def figures() -> str:
    pl = Plan()
    rows, order, W = pl.rows, pl.order, pl.warm
    samples, ts, win = pl.samples, pl.ts, pl.win
    files = J2.model_files()
    new_dir = str(Path(files[1][0]).parent)
    file1 = files[1]
    file2 = (f"{new_dir}/{Path(files[2][0]).name}", files[2][1], files[2][2])
    ws = probe_windows()
    far, tol = tolerance(ws)
    settle, lag = probe_settle()
    ph = probe_header()
    j_read, ms_read = probe_idle()
    ip = i_power()
    sched, draws = draw_schedule()
    check_schedule(sched)
    n_changes = changes(sched)
    P = len(order)
    rng = random.Random(SIM_SEED)
    f186 = probe_field186()
    probe_ref_s = float(grab(f"{PROBE}/report.md", r"nvmlDeviceGetPowerUsage every ([0-9.]+) s").group(1))
    settling = probe_settling()
    settling_short = probe_settling(SETTLE_SPAN_SUGGESTED_S)
    settle_s = max(x[2] for x in settling)
    thermal = m_thermal(pl)
    text_same = m_text_same(pl)
    srv_gap, srv_lo, srv_mid, srv_hi, srv_n = m_server_change(pl)
    hours = {(n, b_, k): pl.hours(n, b_, {"none": 0.0, "probe": settle_s, "cap": SETTLE_CAP_S}[k])
             for n in PASS_OPTIONS for b_ in (*pl.betas, 1.0) for k in ("none", "probe", "cap")}
    if hours[(PASSES, 1.0, "cap")] > BUDGET_H:
        raise SystemExit(f"{PASSES} passes take {hours[(PASSES, 1.0, 'cap')]:.2f} h at beta = 1 with settling at "
                         f"its cap, over {BUDGET_H:g} h")

    print("# Phase K: predictions and planning figures\n")
    print("Written by `analysis/k2_predictions.py`. A derivation, not evidence; every input is named where it "
          "is read. `--section` prints PREREGISTRATION.md's Phase K section that these figures support.\n")

    # ---- Phase M
    print("## Inputs from Phase M\n")
    print(f"`{RUN_M}`: {P} prompts, {len(pl.blocks)} blocks, every request of {listed(f'`{a}`' for a in ARMS)} "
          "counted. Power is the 1 s trace's `power.draw`: the mean of the samples inside a request's decode "
          "window (the sample nearest its middle when none falls inside), the window placed as "
          "`analysis/g_more.py` places it.\n")
    print("By block, over all 100 prompts: each arm's position in its block (1 to 10), and the mean power and "
          "temperature in its decode windows.\n")
    print("| arm | " + " | ".join(f"block {b}" for b in pl.blocks) + " |")
    print("|---|" + "---|" * len(pl.blocks))
    temp_b = {}
    for a in ARMS:
        cells = []
        for b in pl.blocks:
            ss = [s for t in order for s in window_samples(samples, ts, *win[(a, b, t)][0])]
            temp_b[(a, b)] = st.mean(s["temp"] for s in ss)
            cells.append(f"{pl.sched_m[b].index(a) + 1}: {st.mean(s['w'] for s in ss):.1f} W, {temp_b[(a, b)]:.1f} C")
        print(f"| `{a}` | " + " | ".join(cells) + " |")
    t_dec = min(lo for (lo, _), _ in win.values())
    t_work = st.median(s["temp"] for k, ((lo, hi), _) in win.items() if k[1] in W
                       for s in window_samples(samples, ts, lo, hi))
    t_warm = next(s["t"] for s in samples if s["t"] >= t_dec and s["temp"] >= t_work - WARM_C)
    cold = pl.first
    cold_t = temp_b.get((cold, 0)) if cold in ARMS else None
    warm_min = (t_warm - t_dec) / 60
    print(f"\nPhase M's session opened with `{cold}` from a card at {samples[0]['temp']:.0f} C; its first 1 s sample "
          f"within {WARM_C} C of the median decode-window temperature of blocks 1 to 9 ({t_work:.0f} C) came "
          f"{warm_min:.1f} min after the first decode window began. Every figure below uses blocks 1 to 9; Phase K "
          f"runs a warm-up arm-run, `{BASE}` at 420 W over the 100 prompts, about {pl.warmup_s() / 60:.1f} min, "
          "before its first block.\n")
    print("| arm | mean tokens | at the 512-token cap | rate, tok/s | decode-window power, W | power cap in, % of "
          "samples | arm-run, min | arm-run power, W | energy per token over the arm-run, J | decode windows' share |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    m_tab = {}
    for a in ARMS:
        rs = [rows[(a, b, t)] for t in order for b in W]
        ss = [s for t in order for b in W for s in window_samples(samples, ts, *win[(a, b, t)][0])]
        gm = math.exp(st.mean(pl.lrate(a, b, t) for t in order for b in W))
        cap_share = sum(s["cap"] for s in ss) / len(ss)
        runs = [pl.runs[(a, b)] for b in W]
        m_tab[a] = {"rate": gm, "p0": pl.p0[a], "cap": cap_share, "min": st.mean(r["s"] for r in runs) / 60,
                    "w": st.mean(r["w"] for r in runs), "e": st.mean(r["e"] for r in runs), "dec": pl.s_dec[a]}
        print(f"| `{a}` | {st.mean(r['predicted_n'] for r in rs):.1f} | "
              f"{sum(rows[(a, W[0], t)]['predicted_n'] == CAP for t in order)} | {gm:.1f} | {pl.p0[a]:.1f} | "
              f"{100 * cap_share:.1f} | {m_tab[a]['min']:.2f} | {m_tab[a]['w']:.1f} | {m_tab[a]['e']:.3f} | "
              f"{pl.s_dec[a]:.3f} |")
    print("\nThe rate is the geometric mean of `predicted_n / predicted_ms`. An arm-run's span runs from its first "
          "request's start to its last response; its energy is the trapezoid of the 1 s samples over it, over the "
          "tokens its requests generated, and the share is the part of it inside decode windows.\n")
    print("Each depth against no speculation and against the others, blocks 1 to 9 (Phase M's estimator on the "
          "rate; the mean over blocks of the log ratio of the arm-runs' energy per token, with its SD over "
          "blocks):\n")
    print("| contrast | rate | s2_prompt | s2_block | s2_resid | energy per token | SD over blocks |")
    print("|---|---|---|---|---|---|---|")
    for a, c in PAIRS:
        rc = pl.rate_c[(a, c)]
        print(f"| `{a}` over `{c}` | {math.exp(rc['m']):.4f} | {rc['sp']:.3e} | {rc['sb']:.3e} | {rc['se']:.3e} | "
              f"{math.exp(pl.e_est[(a, c)]):.4f} | {100 * math.sqrt(pl.e_var[(a, c)]):.2f} % |")
    print("\nOne arm against itself over blocks (the terms an across-limit comparison uses): " + "; ".join(
        f"`{a}` rate s2_block {pl.own_c[a]['sb']:.3e}, s2_resid {pl.own_c[a]['se']:.3e}, energy SD "
        f"{100 * math.sqrt(pl.e_own[a]):.2f} %" for a in ARMS) + ".")
    floor = [s["w"] for s in samples if s["mem"] < 100 and s["t"] < t_dec]
    print(f"\nBefore the first server started, with nothing on the card, it drew {st.mean(floor):.1f} W over "
          f"{len(floor)} samples.")
    print("\nPhase I's report (`analysis/i_report_i1_20261212_075103.md`, responses of up to 2,048 tokens, streamed), "
          "decode windows: " + "; ".join(f"`{a}` {ip[a][1]} W, the power cap in {ip[a][2]} of {ip[a][3]} samples"
                                         for a in ARMS) + ".")
    print("\nPhase M's decode windows, blocks 1 to 9, the 1 s trace's clock event reasons: samples with software "
          "thermal slowdown (0x20), hardware thermal slowdown (0x40) and the hardware power brake (0x80), and the "
          "highest temperature: " + "; ".join(
              f"`{a}` {t[1]}, {t[2]} and {t[3]} of {t[0]}, {t[4]:.0f} C" for a, t in thermal.items())
          + f". Over the four arms, {100 * sum(t[1] for t in thermal.values()) / sum(t[0] for t in thermal.values()):.2f} % "
          "of the samples had software thermal slowdown.")
    print(f"\nBetween Phase M's adjacent arm-runs (all ten arms, a gap of at most {SERVER_GAP_S} s), while one "
          f"server stopped and the next started and warmed up, a median of {srv_gap:.1f} s, the card's 1 s "
          f"temperature fell by {srv_lo} to {srv_hi} C (median {srv_mid} C) from the end of the first arm-run to "
          f"its lowest within the gap and the minute after, over {srv_n} such gaps.")
    print("\nIn Phase M each arm's text (reasoning and answer, as Phase A reads it) in blocks 2 to 9 against its "
          "text in block 1, the same prompt: " + "; ".join(f"`{a}` {n[1]} of {n[0]} the same" for a, n in text_same.items())
          + ".")

    # ---- L1
    l1 = pl.l1
    x280 = {rd: pl.kappa * 280 / pl.p0_l1[rd] for rd in (1, 2)}
    l1_spread = max(abs(math.log(l1[(lim, 1)][0] / l1[(lim, 2)][0])) for lim in (420, 350))
    print("\n## Inputs from Phase L1's power block\n")
    print(f"`{RUN_L1}`: llama-bench tg128 on the old file, with the clock offsets; the median of the 1 s samples "
          "in each tg128 window.\n")
    print("| limit, W | round | tg128, tok/s | power, W | SM clock, MHz | samples |")
    print("|---|---|---|---|---|---|")
    for lim in L1_LIMITS:
        for rd in (1, 2):
            r = l1[(lim, rd)]
            print(f"| {lim} | {rd} | {r[0]:.2f} | {r[1]:.1f} | {r[2]:.0f} | {r[3]} |")
    print(f"\nOver the two rounds tg128 at 220 W kept {pl.r_low:.3f} of its rate at 420 W. Where the cap bound the "
          f"card drew {pl.kappa:.3f} of the limit (kappa). Beta, the rate at L over the rate at 420 W in the same "
          "round against the power the cap left: " + "; ".join(
              f"{lim} W round {rd} {pl.beta[(lim, rd)]:.3f}" for lim in (280, 220) for rd in (1, 2))
          + f". The range used is 220 W's two rounds, {pl.b_lo:.3f} to {pl.b_hi:.3f}, {pl.beta_pool:.3f} from "
          f"their means. At 280 W the cap left x = {x280[1]:.3f} and {x280[2]:.3f} in the two rounds, so log x is "
          f"small, while tg128 moved by {100 * l1_spread:.1f} % between the two rounds at a limit that did not bind "
          "(420 or 350 W, the most of the two): beta at 280 W is that noise over a small log x.")
    print("\nThe model: an arm that draws P0 in its decode windows at 420 W is left x = kappa L / P0 of that power "
          "by a cap L below it (x = 1 otherwise); its rate falls to x ** beta of its rate at 420 W, and its decode "
          "windows' energy per token to x ** (1 - beta); the rest of an arm-run's energy (prefill and the gaps) "
          "is taken as unchanged. 250 W lies between limits L1 ran; L1 ran llama-bench on the old file with the "
          "offsets, no MTP.\n")
    print("| limit, W | " + " | ".join(f"x, `{a}`" for a in ARMS) + " |")
    print("|---|---|---|---|---|")
    for lim in LIMITS:
        print(f"| {lim} | " + " | ".join(f"{pl.x(a, lim):.3f}" for a in ARMS) + " |")

    # ---- the probes
    print("\n## The energy readings: the probes\n")
    print(f"`{PROBE}/report.md` (`analysis/diag/nvml_energy_reads.py --loaded`): the #33778 build's llama-bench on "
          "the new file, decoding, at 420, 280 and 220 W with the clock offsets as booted. Counter over the "
          "field-186 integral, % (median, lowest, highest) and the largest distance from 100 % of the log ratio, "
          "by limit and window length; counter over the 1 s power:\n")
    print("| limit, W | window, s | windows | counter / field 186, % | largest distance, % | counter / 1 s power, % |")
    print("|---|---|---|---|---|---|")
    pfar = {}
    for lim in (420, 280, 220, "all"):
        for n in PROBE_LENGTHS:
            sel = [w for w in ws if (lim == "all" or w["limit"] == lim) and w["nominal"] == n and w["field"]]
            cf = [w["c_f"] for w in sel]
            cu = [w["c_u"] for w in sel]
            d = max(abs(math.log(x / 100)) for x in cf)
            pfar[(lim, n)] = d
            print(f"| {lim} | {n} | {len(sel)} | {st.median(cf):.2f} ({min(cf):.2f} to {max(cf):.2f}) | "
                  f"{100 * d:.2f} | {st.median(cu):.2f} ({min(cu):.2f} to {max(cu):.2f}) |")
    nof = [w["c_u"] for w in ws if not w["field"]]
    far_u = max(abs(math.log(w["c_u"] / 100)) for w in ws if w["nominal"] >= TOL_FROM_S)
    wf60 = [w["c_u"] for w in ws if w["field"] and w["nominal"] == 60]
    print(f"\nThe 60 s windows without field-186 reads: counter over the 1 s power {st.median(nof):.2f} % "
          f"({min(nof):.2f} to {max(nof):.2f}, {len(nof)} windows), against {st.median(wf60):.2f} % "
          f"({min(wf60):.2f} to {max(wf60):.2f}) in the 60 s windows that read it.")
    pw = {lim: st.mean(w["watts"] for w in ws if w["limit"] == lim) for lim in (420, 280, 220)}
    print("Mean power over the windows: " + ", ".join(f"{pw[lim]:.1f} W at {lim} W" for lim in pw) + ".")
    print(f"\nThe counter over the 1 s power, the largest distance of the log ratio over the windows of "
          f"{TOL_FROM_S} s or more, with or without field-186 reads: {100 * far_u:.2f} %.")
    print(f"\nField 186 in the probe: {f186['same']:,} of {f186['reads'] - 1:,} consecutive reads repeated the one "
          f"before; its value changed {f186['changes']:,} times, {f186['near']:,} of the {f186['gaps']:,} intervals "
          f"between changes within {F186_PERIOD_TOL_S} s of {F186_PERIOD_S} s (median {f186['gap_median']:.3f} s). NVML's timestamp of a read lay "
          f"{-f186['lag_ms'][1]:.1f} to {-f186['lag_ms'][0]:.1f} ms before the midpoint of the call: it is the time "
          "of the query, not of the measurement. Over the 1 s windows the largest distance, "
          f"{100 * pfar[('all', 1)]:.2f} %, is one window, the probe's last ({f186['last'][0]} W): the counter "
          f"{f186['last'][1]:.2f} % of the field-186 integral and {f186['last'][2]:.2f} % of the 1 s power. Without it "
          f"the largest is {100 * f186['rest_far']:.2f} %, the SD {100 * f186['rest_sd']:.2f} % (with it "
          f"{100 * f186['all_sd']:.2f} %), the median {100 * f186['rest_median']:.2f} %. Field 186's times moved by "
          + ", ".join(f"{sh:+.1f} s" for sh in f186['moved']) + " move those other 1 s ratios by at most "
          + ", ".join(f"{100 * x:.2f} %" for x in f186['moved'].values()) + " respectively.")
    print(f"\nAfter each change of the limit in the probe (its reads of nvmlDeviceGetPowerUsage every "
          f"{probe_ref_s} s): the last temperature before the change and the first after, the seconds between, "
          f"the time until the 1 s temperatures over the last {SETTLE_SPAN_S} s lay within {SETTLE_C} C of each "
          f"other, the temperature and SM clock then, and the temperature {SETTLE_CAP_S} s after the change: "
          + "; ".join(f"{a} to {b} W {tb} to {t0} C in {gap:.1f} s, settled after {t:.0f} s at {t1} C, {m0} to {m1} "
                      f"MHz, {tc} C" for a, b, t, t0, t1, m0, m1, tc, tb, gap in settling)
          + f". With a span of {SETTLE_SPAN_SUGGESTED_S} s: " + "; ".join(
              f"{a} to {b} W {t:.0f} s, {t0} to {t1} C" for a, b, t, t0, t1, *_ in settling_short)
          + ", after which the temperature still fell.")
    print(f"\nThe tolerance between the two readings of a window: the largest |log(counter / field 186)| over the "
          f"probe's windows of {TOL_FROM_S} s or more, {100 * far:.3f} %, times {TOL_FACTOR}, rounded up to "
          f"{100 * TOL_STEP:.1f} %: {100 * tol:.1f} %.")
    print(f"\nThe probe ran at commit {ph['commit']}; NVML gave the card's power limit as {ph['min']} to {ph['max']} W, "
          f"default {ph['default']} W. {NVML_H} says of nvmlDeviceGetPowerUsage: \"On Ampere (except GA100) or newer "
          "GPUs, the API returns power averaged over 1 sec interval\", and gives an accuracy, +/- 5 %, for Fermi and "
          "Kepler alone; of nvmlDeviceGetTotalEnergyConsumption it gives no accuracy.")
    print("\nThe limit's changes in the probe, from `-pl` until power.limit, enforced.power.limit and NVML's "
          "enforced value all read it: " + ", ".join(f"to {w} W {s:.2f} s" for w, s in settle)
          + f". In its stopped first run (`{PROBE_STOPPED}`) the read-backs that came within the same second "
          "of `-pl` read: " + "; ".join(sorted({f"set {w} W, power.limit {a:.0f}, enforced {b:.0f}"
                                                 for w, a, b in lag})) + ".")
    # the read cost on the idle probe against this design's windows
    t_short = min(pl.arm_run_s(a, REF, pl.b_lo) - pl.arm_over for a in ARMS)
    a_short = min(ARMS, key=lambda a: pl.arm_run_s(a, REF, pl.b_lo))
    lo_lim = LIMITS[-1]
    e_least = min(pl.kappa * lo_lim * (pl.arm_run_s(a, lo_lim, pl.b_lo) - pl.arm_over) for a in ARMS)
    print(f"\nThe idle probe (`{PROBE_IDLE}`) puts at most {j_read:.2f} J, or {ms_read:.1f} ms of the card's power, "
          f"on one read of the counter. Two reads a window cost the window with the least energy here "
          f"({e_least / 1000:.1f} kJ, at {lo_lim} W) {100 * 2 * j_read / e_least:.3f} % of it, or the shortest "
          f"(`{a_short}` at 420 W, {t_short:.0f} s) {100 * 2 * ms_read / 1000 / t_short:.3f} %, both under the "
          "tolerance.")

    # ---- the schedule
    print("\n## The schedule\n")
    print(f"{PASSES} passes, alternately descending and ascending; at each limit the rows of a {len(ARMS)} x "
          f"{len(ARMS)} Williams square, one a pass, in an order drawn with seed {SEED}, drawn again from the same "
          f"generator until the arms first after a change meet the rule: draw {draws} was the first that did. "
          f"{n_changes} blocks start after a change of the limit.\n")
    print("| block | pass | limit, W | arms in order |")
    print("|---|---|---|---|")
    for blk, p_, lim, o in sched:
        print(f"| {blk} | {p_} | {lim} | " + ", ".join(f"`{a}`" for a in o) + " |")
    firsts = firsts_after_changes(sched)
    settled = settled_firsts(sched)
    print("\nThe arm-runs that run on the settled server, first in a block entered by a change: " + "; ".join(
        f"{lim} W {listed(name(a) for a in v)}" for lim, v in settled.items()) + ".")
    print("\nThe arms first in a block entered by a step down and by a step up: " + "; ".join(
        f"{lim} W down {listed(name(a) for a in v['down'])}"
        + (f", up {listed(name(a) for a in v['up'])}" if v["up"] else ", entered by no step up")
        for lim, v in firsts.items()) + ".")

    # ---- precision
    q1_t = A.t_quantile(1 - (1 - Q1_LEVEL) / 2, PASSES - 1)
    print("\n## Precision\n")
    print(f"Levels from a family-wise {ALPHA}, Bonferroni within each family: question 1, "
          f"{100 * Q1_LEVEL:.2f} % ({len(PAIRS)} pairs at {len(LIMITS)} limits, the rate and the energy each a family); "
          f"question 2, one-sided {100 * Q2_ONE_SIDED:.1f} % (Phase A's 95 %, over the two other depths); question 3, "
          f"{100 * Q3_LEVEL:.2f} % ({len(ARMS)} arms at {len(CAPPED)} limits), and for the limit of least energy "
          f"one-sided {100 * Q3_ONE_SIDED:.2f} % (Phase A's 95 %, over the four other limits). Half-widths with {P} prompts and {PASSES} passes; "
          f"the rate by Phase A's estimator with Phase M's terms, the energy over the passes' windows with "
          f"{PASSES - 1} degrees of freedom (t {q1_t:.2f} at question 1's level).\n")
    print("| contrast | rate, question 1 | energy, question 1 |")
    print("|---|---|---|")
    hw1 = {}
    for a, c in PAIRS:
        rs, rdf = pl.rate_se(a, c)
        es, edf = pl.energy_se(a, c)
        hw1[(a, c)] = (A.t_quantile(1 - (1 - Q1_LEVEL) / 2, rdf) * rs, A.t_quantile(1 - (1 - Q1_LEVEL) / 2, edf) * es)
        print(f"| `{a}` over `{c}` | {pct(hw1[(a, c)][0])} | {pct(hw1[(a, c)][1])} |")
    print("\nAcross limits, an arm at a capped limit over itself at 420 W in the same pass (question 3; the rate "
          "with a prompt term of beta high times the log SD of the arm's decode power over prompts):\n")
    print("| arm | log SD of power over prompts | rate | energy |")
    print("|---|---|---|---|")
    hw3 = {}
    for a in ARMS:
        rs, rdf = pl.across_rate(a, pl.b_hi)
        es, edf = pl.across_energy(a)
        hw3[a] = (A.t_quantile(1 - (1 - Q3_LEVEL) / 2, rdf) * rs, A.t_quantile(1 - (1 - Q3_LEVEL) / 2, edf) * es)
        print(f"| `{a}` | {pct(pl.p0_lsd[a])} | {pct(hw3[a][0])} | {pct(hw3[a][1])} |")
    kn = {a: kn_hold(pl.own_c[a], P) for a in ARMS}
    print(f"\nThe known negative, each arm's last 420 W arm-run over its first: {100 * KN_LEVEL:.0f} % half-width and "
          f"the probability that it lies within {1 - EQUIV:.2f} to {1 + EQUIV:.2f} with nothing drifting: " + "; ".join(
              f"`{a}` {pct(kn[a][0])} ({kn[a][1]:.3f})" for a in ARMS) + ".")

    # ---- the model by limit
    print("\n## The model by limit\n")
    print("Each arm at a limit over itself at 420 W (beta low / mid / high):\n")
    print("| arm | limit, W | rate | energy per token |")
    print("|---|---|---|---|")
    for a in ARMS:
        for lim in CAPPED:
            print(f"| `{a}` | {lim} | " + " / ".join(f"{pl.rate_f(a, lim, b_):.4f}" for b_ in pl.betas) + " | "
                  + " / ".join(f"{pl.energy_f(a, lim, b_):.4f}" for b_ in pl.betas) + " |")
    print("\nEach pair at each limit (beta low / mid / high):\n")
    print("| contrast | limit, W | rate | energy per token |")
    print("|---|---|---|---|")
    mod_r, mod_e = {}, {}
    for a, c in PAIRS:
        for lim in LIMITS:
            mod_r[(a, c, lim)] = [pl.rate_m(a, c, lim, b_) for b_ in pl.betas]
            mod_e[(a, c, lim)] = [pl.energy_m(a, c, lim, b_) for b_ in pl.betas]
            print(f"| `{a}` over `{c}` | {lim} | " + " / ".join(f"{math.exp(v):.4f}" for v in mod_r[(a, c, lim)])
                  + " | " + " / ".join(f"{math.exp(v):.4f}" for v in mod_e[(a, c, lim)]) + " |")

    # ---- probabilities
    def p_dir(vals, q, se, df):
        """The least, over the betas, probability that a verdict shows the model's direction."""
        return min(p_shown(v, se, q, df) if v != 0 else 0.0 for v in vals)

    p1r, p1e = {}, {}
    for a, c in PAIRS:
        rs, rdf = pl.rate_se(a, c)
        es, edf = pl.energy_se(a, c)
        qr, qe = A.t_quantile(1 - (1 - Q1_LEVEL) / 2, rdf), A.t_quantile(1 - (1 - Q1_LEVEL) / 2, edf)
        for lim in LIMITS:
            p1r[(a, c, lim)] = p_dir(mod_r[(a, c, lim)], qr, rs, rdf)
            p1e[(a, c, lim)] = p_dir(mod_e[(a, c, lim)], qe, es, edf)
    p3r, p3e = {}, {}
    for a in ARMS:
        for lim in CAPPED:
            p3r[(a, lim)] = min(p_shown(math.log(pl.rate_f(a, lim, b_)), pl.across_rate(a, b_)[0],
                                        A.t_quantile(1 - (1 - Q3_LEVEL) / 2, pl.across_rate(a, b_)[1]),
                                        pl.across_rate(a, b_)[1]) for b_ in pl.betas)
            es, edf = pl.across_energy(a)
            p3e[(a, lim)] = min(p_shown(math.log(pl.energy_f(a, lim, b_)), es,
                                        A.t_quantile(1 - (1 - Q3_LEVEL) / 2, edf), edf) for b_ in pl.betas)
    rules = {(m, lim): [simulate_rule(pl, lim, b_, m, rng) for b_ in pl.betas] for m in ("rate", "energy")
             for lim in LIMITS}
    p_rule2 = {(m, lim): min(r[NEW[2]] for r in rules[(m, lim)]) for m in ("rate", "energy") for lim in LIMITS}
    # the limit of least energy and the turn in the rate, by simulation
    p_least = {a: min(simulate_least(pl, a, b_, rng) for b_ in pl.betas) for a in ARMS}
    turns = {a: [simulate_turn(pl, a, b_, rng) for b_ in pl.betas] for a in ARMS}
    p_turn = {(a, lim): min(t.get(lim, 0.0) for t in turns[a]) for a in ARMS for lim in (*CAPPED, None)}
    print("\n## Probabilities under the model\n")
    print(f"The least over beta low, mid and high of the probability that a verdict shows the model's direction; a "
          f"direction is predicted where it is at least {VERDICT_P}.\n")
    print("| contrast | " + " | ".join(f"{lim} W, rate / energy" for lim in LIMITS) + " |")
    print("|---|" + "---|" * len(LIMITS))
    for a, c in PAIRS:
        print(f"| `{a}` over `{c}` | " + " | ".join(f"{p1r[(a, c, lim)]:.3f} / {p1e[(a, c, lim)]:.3f}"
                                                     for lim in LIMITS) + " |")
    print("\nQuestion 3, each arm at a limit against itself at 420 W, lower (rate / energy):\n")
    print("| arm | " + " | ".join(f"{lim} W" for lim in CAPPED) + " |")
    print("|---|" + "---|" * len(CAPPED))
    for a in ARMS:
        print(f"| `{a}` | " + " | ".join(f"{p3r[(a, lim)]:.3f} / {p3e[(a, lim)]:.3f}" for lim in CAPPED) + " |")
    print("\nQuestion 2, the share of draws in which Phase A's form gives depth 2 (the least over the betas), "
          f"{SIM_N:,} draws: " + "; ".join(f"{lim} W rate {p_rule2[('rate', lim)]:.3f}, energy "
                                           f"{p_rule2[('energy', lim)]:.3f}" for lim in LIMITS) + ".")
    print(f"\nThe least-energy limit by Phase A's form over limits is {LIMITS[-1]} W with probability (the least over "
          "the betas): " + "; ".join(f"`{a}` {p_least[a]:.3f}" for a in ARMS) + ".")
    print(f"\nQuestion 3, the highest limit at which the rate is shown lower than at 420 W, by simulation, "
          f"{SIM_N:,} draws a beta, the share at beta low / mid / high:\n")
    print("| arm | " + " | ".join(f"{lim} W" for lim in CAPPED) + " | none |")
    print("|---|" + "---|" * (len(CAPPED) + 1))
    for a in ARMS:
        print(f"| `{a}` | " + " | ".join(" / ".join(f"{t.get(lim, 0.0):.3f}" for t in turns[a])
                                        for lim in (*CAPPED, None)) + " |")

    # ---- cost
    print("\n## Cost\n")
    print("Minutes an arm-run and a block at each limit, beta mid / high / 1:\n")
    print("| limit, W | " + " | ".join(f"`{a}`" for a in ARMS) + " | a block |")
    print("|---|---|---|---|---|---|")
    bset = (pl.beta_pool, pl.b_hi, 1.0)
    for lim in LIMITS:
        cells = [" / ".join(f"{pl.arm_run_s(a, lim, b_) / 60:.1f}" for b_ in bset) for a in ARMS]
        blk = " / ".join(f"{sum(pl.arm_run_s(a, lim, b_) for a in ARMS) / 60:.1f}" for b_ in bset)
        print(f"| {lim} | " + " | ".join(cells) + f" | {blk} |")
    print(f"\nFrom Phase M's run: an arm-run took {pl.arm_over:.1f} s beyond its requests and a request "
          f"{pl.req_over:.3f} s beyond its decode. Below 420 W both a request's decode and that overhead are "
          "divided by the model's rate ratio; the arm-run's overhead is not.\n")
    print(f"Hours, with no settling, with {settle_s:.0f} s of it after each change (the probe's longest by the rule) "
          f"and with {SETTLE_CAP_S} s (its cap):\n")
    print("| passes | settling | beta low | beta mid | beta high | beta = 1 |")
    print("|---|---|---|---|---|---|")
    for n in PASS_OPTIONS:
        for k in ("none", "probe", "cap"):
            print(f"| {n} | {k} | " + " | ".join(f"{hours[(n, b_, k)]:.2f}" for b_ in (*pl.betas, 1.0)) + " |")
    slow = max(((rows[(a, b, t)]["predicted_ms"] / 1000 + pl.req_over) / pl.x(a, LIMITS[-1]), a)
               for a in ARMS for t in order for b in W)
    t_min = {a: pl.arm_run_s(a, REF, pl.beta_pool) / 60 for a in ARMS}
    print(f"\nThe rule: whole Williams squares at each limit, the most passes within {BUDGET_H:g} h at beta = 1 with "
          "settling at its cap; "
          f"{PASSES} passes, {len(sched)} blocks, {len(sched) * len(ARMS)} arm-runs, "
          f"{len(sched) * len(ARMS) * P:,} requests. The longest request of Phase M's blocks 1 to 9, taken to "
          f"{LIMITS[-1]} W at beta = 1, would take {slow[0]:.1f} s (`{slow[1]}`), {HANG_S / slow[0]:.1f} times "
          f"within the {HANG_S} s after which a request is a hang.")

    print("\n## Fixed in the text\n")
    print(f"Phase A's threshold {NEAR}; the longest gap between field-186 samples a window may hold, {GAP_S} s; "
          f"the enforced limit read every {LIMIT_POLL_S} s for up to {LIMIT_WAIT_S} s a try; every limit's mean "
          f"block {(len(sched) + 1) / 2:.1f}; the share of (prompt, pass) pairs whose text must match, "
          f"{100 * TEXT_SAME:.0f} %, a floor under Phase M's identity above, fixed by hand; the energy model's "
          f"rest of an arm-run left unchanged; the aim of {AIM_H:g} h.")

    # ---- predictions
    v = dict(locals())
    preds = predictions(v)
    print("\n## Predictions, as registered\n")
    print("\n".join(preds))
    v["preds"] = preds
    sec = section(v)
    print(f"\n{sec.count(chr(10) + chr(10)) + 1} blocks of text; `--section` prints them wrapped at {WIDTH} columns.")
    return sec


def lim_list(lims) -> str:
    lims = list(lims)
    if lims == list(LIMITS):
        return "at every limit"
    if lims == list(CAPPED):
        return "at every limit below 420 W"
    return "at " + listed(f"{x}" for x in lims) + " W"


def predictions(v: dict) -> list[str]:
    """The registered predictions: a direction wherever the model makes its verdict at least VERDICT_P
    likely at every beta."""
    p1r, p1e, p3r, p3e = v["p1r"], v["p1e"], v["p3r"], v["p3e"]
    p_rule2, p_least, tol, mod_r, mod_e = v["p_rule2"], v["p_least"], v["tol"], v["mod_r"], v["mod_e"]
    p_turn = v["p_turn"]
    out = ["1. The known negative holds for every arm.",
           f"2. At every limit below 420 W each arm's text, reasoning and answer, equals its text at 420 W in the "
           f"same pass in at least {100 * TEXT_SAME:.0f} % of its (prompt, pass) pairs.",
           f"3. Every window's two readings agree within the tolerance, {100 * tol:.1f} %."]
    items = []
    for a, c in PAIRS:
        parts = []
        for pp, mod, words in ((p1r, mod_r, ("faster", "slower")),
                               (p1e, mod_e, ("more energy per token", "less energy per token"))):
            lims = [lim for lim in LIMITS if pp[(a, c, lim)] >= VERDICT_P]
            for up in (True, False):
                ls = [lim for lim in lims if (mod[(a, c, lim)][1] > 0) == up]
                if ls:
                    parts.append(f"{words[0] if up else words[1]} {lim_list(ls)}")
        if parts:
            items.append(f"{name(a)} against {name(c)}, " + " and ".join(parts))
    out.append("4. Question 1: " + "; ".join(items) + ". No other direction is predicted.")
    r2_l = [lim for lim in LIMITS if p_rule2[("rate", lim)] >= VERDICT_P]
    e2_l = [lim for lim in LIMITS if p_rule2[("energy", lim)] >= VERDICT_P]
    out.append(f"5. Question 2: Phase A's form gives depth 2 on the rate {lim_list(r2_l)} and on the energy per "
               f"token {lim_list(e2_l)}.")
    r3 = {a: [lim for lim in CAPPED if p3r[(a, lim)] >= VERDICT_P] for a in ARMS}
    e3 = {a: [lim for lim in CAPPED if p3e[(a, lim)] >= VERDICT_P] for a in ARMS}
    def arms_words(group):
        return "every arm" if len(group) == len(ARMS) else listed(name(a) for a in group)

    def grouped(key):
        groups = {}
        for a in ARMS:
            groups.setdefault(key(a), []).append(a)
        return groups
    parts = []
    for (lims,), group in grouped(lambda a: (tuple(r3[a]),)).items():
        parts.append(f"the rate of {arms_words(group)} is lower than at 420 W {lim_list(lims)}" if lims
                     else f"no direction is predicted for the rate of {arms_words(group)}")
    for (lims,), group in grouped(lambda a: (tuple(e3[a]),)).items():
        parts.append(f"the energy per token of {arms_words(group)} is lower than at 420 W {lim_list(lims)}" if lims
                     else f"no direction is predicted for the energy per token of {arms_words(group)}")
    out.append("6. Question 3: " + "; ".join(parts) + ".")
    least = [a for a in ARMS if p_least[a] >= VERDICT_P]
    turn = {a: next((lim for lim in (*CAPPED, None) if p_turn[(a, lim)] >= VERDICT_P), "no")
            for a in ARMS}
    named = grouped(lambda a: turn[a])
    said = [f"{'no limit' if lim is None else f'{lim} W'} for {arms_words(g)}" for lim, g in named.items()
            if lim != "no"]
    rest = named.get("no", [])
    out.append("7. The highest limit at which the rate is shown lower than at 420 W is "
               + ("; ".join(said) if said else "predicted for no arm")
               + (f"; it is not predicted for {arms_words(rest)}" if rest and said else "")
               + f". The limit of least energy per token by Phase A's form over the limits is {LIMITS[-1]} W for "
               + (arms_words(least) if least else "no arm") + ".")
    return out


def section(v: dict) -> str:
    """PREREGISTRATION.md's Phase K section, from the figures `figures` computed (its locals)."""
    pl, m_tab, ip = v["pl"], v["m_tab"], v["ip"]
    file1, file2, far, tol, pfar, settle, lag = v["file1"], v["file2"], v["far"], v["tol"], v["pfar"], v["settle"], v["lag"]
    j_read, ms_read, e_least, t_short, a_short = v["j_read"], v["ms_read"], v["e_least"], v["t_short"], v["a_short"]
    hours, hw1, hw3, kn, preds, slow, floor = v["hours"], v["hw1"], v["hw3"], v["kn"], v["preds"], v["slow"], v["floor"]
    warm_min, t_work, nof, wf60, sched = v["warm_min"], v["t_work"], v["nof"], v["wf60"], v["sched"]
    P, q1_t, ph, far_u, f186 = v["P"], v["q1_t"], v["ph"], v["far_u"], v["f186"]
    settling, settling_short, settle_s, draws = v["settling"], v["settling_short"], v["settle_s"], v["draws"]
    thermal, text_same, n_changes, mod_e = v["thermal"], v["text_same"], v["n_changes"], v["mod_e"]
    n1, n2, n3 = DEPTHS
    na = len(ARMS)
    ws = v["ws"]
    probe_lims = sorted({w["limit"] for w in ws}, reverse=True)
    per_s = WORDS[round(1 / FIELD_S)]
    others_d, others_l = WORDS[len(DEPTHS) - 1], WORDS[len(LIMITS) - 1]
    phase_a_lv = f"{100 * (1 - ALPHA):.0f} %"
    settled = v["settled"]
    arms_list = listed(f"`{a}`" for a in ARMS)
    settle_lim = [s_ for _, s_ in settle]
    lag_set = list(dict.fromkeys((w, round(a), round(b)) for w, a, b in lag))
    h = {(b_, k): f"{hours[(PASSES, b_, k)]:.2f}" for b_ in (*pl.betas, 1.0) for k in ("none", "probe", "cap")}
    h8 = f"{hours[(8, 1.0, 'cap')]:.2f}"
    blk_min = {lim: sum(pl.arm_run_s(a, lim, pl.beta_pool) for a in ARMS) / 60 for lim in (REF, LIMITS[-1])}
    pfmt = lambda lim, n: f"{100 * pfar[(lim, n)]:.2f} %"  # noqa: E731
    kn_lv = f"{100 * KN_LEVEL:.0f} %"
    band = f"{1 - EQUIV:.2f} to {1 + EQUIV:.2f}"
    worse = f"{100 * (1 - NEAR):.0f} %"
    n_q1, n_q3 = len(PAIRS) * len(LIMITS), len(ARMS) * len(CAPPED)
    lims_words = listed(str(x) for x in LIMITS)
    th_n = sum(t[0] for t in thermal.values())
    th_sw = sum(t[1] for t in thermal.values())
    th_max = max(t[4] for t in thermal.values())
    e_span = {lim: math.exp(mod_e[(n1, BASE, lim)][1]) for lim in CAPPED}
    units = [
        HEADING,
        "Registered 2026-12-13, after the results of Phases M and I and Phase J's load pilot, and before any Phase "
        "K data: no Phase K run, smoke test or pilot had taken place when this was first committed, and no power "
        "limit other than 420 W had been set on this card at stock clocks in this repository. The loaded probe "
        "below set 280 and 220 W under llama-bench, with the clock offsets as booted, for this text. An earlier "
        "draft of this phase, written for the old file and Phase H's arms and never merged, is replaced by this "
        "text; its instruments, its restore and its idle probe are kept. The harness is written after this text; "
        "what it must do is listed under \"What the harness must do\" and is set out in full in "
        "`bench/K_HARNESS.md` before any of it is written. Every planning figure below is printed by "
        "`analysis/k2_predictions.py`, whose output is `analysis/k2_predictions_output.md`, and `python3 "
        "analysis/k2_predictions.py --section` prints this section whole. Any later revision is listed at the end "
        "of this section with what had run by then.",
        f"**Why.** Every phase so far ran at a power limit of 420 W except L1's power block, which lowered it to "
        f"350, 280 and 220 W under llama-bench, with the clock offsets, two invocations at each, and found that "
        f"tg128 at 220 W kept {pl.r_low:.3f} of its rate at 420 W. In Phase M's decode windows the new file drew "
        f"{m_tab[BASE]['p0']:.1f} W without speculation and {m_tab[n1]['p0']:.1f}, {m_tab[n2]['p0']:.1f} and "
        f"{m_tab[n3]['p0']:.1f} W at depths 1, 2 and 3, under 420 W, and the power-cap reason was set in "
        f"{100 * min(t['cap'] for t in m_tab.values()):.1f} to {100 * max(t['cap'] for t in m_tab.values()):.1f} % "
        "of the samples in them; in Phase I's decode windows, with streamed responses of up to 2,048 tokens, the "
        "same four arms drew " + listed(f"{ip[a][1]} W" for a in ARMS) + ". MTP's gain in rate comes with more "
        "power, and the energy per token is the power over the rate, so a cap could change both MTP's gain and "
        f"which depth costs the least energy. Over Phase M's arm-runs, on the 1 s trace, depths 1, 2 and 3 took "
        f"{math.exp(pl.e_est[(n1, BASE)]):.4f}, {math.exp(pl.e_est[(n2, BASE)]):.4f} and "
        f"{math.exp(pl.e_est[(n3, BASE)]):.4f} of no speculation's energy per generated token at 420 W. Nothing in "
        "this repository has measured energy at a lower limit.",
        f"**Questions.** On the #33778 build and the new file, one request at a time, thinking on, not streamed, "
        f"at stock clocks, on Phase H's 100 prompts with responses of up to {CAP} tokens, at board power limits of "
        f"{lims_words} W:",
        "1. At each limit, the decode rate and the board energy per generated token of depths 1, 2 and 3 against "
        "no speculation and against each other.",
        "2. At each limit, which depth is best on energy per token and which on rate, each by Phase A's rule.",
        "3. How each arm's rate and energy per token change with the limit against its own at 420 W; the highest "
        "limit at which its rate is shown lower than at 420 W; and the limit of least energy per token by Phase "
        "A's rule over the limits.",
        "None of the answers changes a setting of later phases (Decision); what follows each outcome is stated "
        "there.",
        f"**Arms and limits.** {WORDS[na].capitalize()} arms, all on the new file: no speculation and depths 1, 2 "
        f"and 3. Phase M ran exactly these {WORDS[na]} on this file and gives every planning figure below; depth 2 "
        "is later phases' setting (Phases M and I), depth 3 Phase M's fastest depth on short prompts, and depth 1 "
        f"the smallest; {WORDS[na]} arms make one {na} x {na} Williams square at each limit. The old file is not in "
        "this phase. Its remaining settings, thinking off and requests in flight, are not what this phase "
        "measures, and the harness does not need its first file, which may be deleted later and fetched again. "
        "The limits: 420 W, this card's setting in every phase; 350, 280 and 220 W, the limits L1 ran below it; "
        "and 250 W, between L1's 280 and 220 W. 220 W is the lowest L1 ran, and nothing below it is run. The "
        f"loaded probe read the card's range from NVML as {ph['min']} to {ph['max']} W, with a default of "
        f"{ph['default']} W.",
        "**What is measured, and what is not.** The board's energy only. This phase reads nothing but the card: "
        "the CPU, the memory and the rest of the host are not measured, and the model's n-gram table "
        "(`per_layer_token_embd`), read on the CPU for every token, costs energy this phase does not see. The "
        "board's power is read two ways, through NVML in a sampler the driver starts; Phase M's 1 s `nvidia-smi` "
        "trace and 5 s host sampler run as before, and neither reads the counter:",
        "- the energy counter (`nvmlDeviceGetTotalEnergyConsumption`, millijoules since the driver loaded), read "
        "only at the two ends of a window;",
        f"- field 186 (`NVML_FI_DEV_POWER_INSTANT`), read every {FIELD_S} s, and its trapezoid integral over the "
        "same window.",
        f"{NVML_H} says that on Ampere (except GA100) `nvmlDeviceGetPowerUsage`, which is `power.draw`, returns "
        "power averaged over 1 s; it gives an accuracy for that reading, within 5 % of the draw, only for Fermi "
        "and Kepler, and none for the counter. The earlier draft's probe tested the counter on the idle card "
        f"only (`{PROBE_IDLE}`). So this text rests on a probe under load, `{PROBE}/` "
        f"(`analysis/diag/nvml_energy_reads.py --loaded`, commit {ph['commit']}): the #33778 build's llama-bench "
        f"decoding on the new file, at {listed(str(x) for x in probe_lims)} W with the clock offsets as booted (not "
        f"this phase's stock clocks), {len(ws)} windows of {listed(str(x) for x in PROBE_LENGTHS)} s, each reading "
        f"both ways and `nvmlDeviceGetPowerUsage` every {v['probe_ref_s']} s. The counter over the field-186 "
        f"integral, the largest distance of the log ratio from 0 over the {WORDS[len(probe_lims)]} caps: "
        f"{pfmt('all', 1)} over 1 s windows, {pfmt('all', 10)} over 10 s, {pfmt('all', 60)} "
        f"over 60 s and {pfmt('all', 300)} over 300 s. In the 60 s windows without field-186 reads the counter "
        f"over the 1 s power was {st.median(nof):.2f} % (median), as in those that read it ({st.median(wf60):.2f} "
        f"%): reading field 186 {per_s} times a second did not move the counter.",
        f"Field 186 is not read as fresh {per_s} times a second. In the probe {f186['same']:,} of "
        f"{f186['reads'] - 1:,} consecutive reads repeated the one before, and {f186['near']:,} of the "
        f"{f186['gaps']:,} intervals between changes of its value lay within {F186_PERIOD_TOL_S} s of "
        f"{F186_PERIOD_S} s: on this card and driver it changes every {F186_PERIOD_S} s. NVML's timestamp of a read lay {-f186['lag_ms'][1]:.1f} to "
        f"{-f186['lag_ms'][0]:.1f} ms before the middle of the call, the time of the query, not of the "
        "measurement, so the sampler records each read's own time and which reads changed the value. The 1 s "
        f"windows' largest distance, {pfmt('all', 1)}, is one window, the probe's last ({f186['last'][0]} W), in "
        f"which the counter's rise was {f186['last'][1]:.2f} % of the field-186 integral and {f186['last'][2]:.2f} % "
        "of the 1 s power, two readings that agreed with each other; its cause is not known. Without it the largest "
        f"distance over 1 s is {100 * f186['rest_far']:.2f} %, the SD {100 * f186['rest_sd']:.2f} % and the "
        f"median {100 * f186['rest_median']:.2f} %, and moving field 186 by {F186_SHIFT_SAID} s either way changes "
        f"those windows by at most {100 * max(f186['moved'][-F186_SHIFT_SAID], f186['moved'][F186_SHIFT_SAID]):.2f} %.",
        "Three choices follow. Windows last minutes: one window is an arm-run of 100 requests, "
        f"{min(t['min'] for t in m_tab.values()):.2f} to {max(t['min'] for t in m_tab.values()):.2f} min at "
        "420 W in Phase M, longer under a cap; a request lasts seconds, where the two readings parted by up to "
        f"{pfmt('all', 10)} and {pfmt('all', 1)}, so a request's energy is described only. The two readings are "
        "registered side by side, with a tolerance fixed from the probe: twice the largest distance over its "
        f"windows of {TOL_FROM_S} s or more ({100 * far:.3f} %), rounded up to {100 * TOL_STEP:.1f} %, that is "
        f"{100 * tol:.1f} %. Whether that holds for this phase's load, at stock clocks, at 350 and 250 W, which "
        "the probe did not run, and with the gaps between requests, is first tested in the run (prediction 3); "
        "what follows when it does not is under Decision. And the verdicts are on ratios between arms at the same "
        "limit, or of an arm with itself across limits: no external meter is used and NVML gives no accuracy for "
        "this card, and a ratio cancels an error proportional to the power that does not vary with the load or "
        "the limit. An across-limit ratio rests on that last condition, which nothing here tests.",
        f"Reading the counter loses energy. On the idle card one read lost at most {j_read:.2f} J, or "
        f"{ms_read:.1f} ms of the card's power; two reads a window cost the window with the least energy here "
        f"({e_least / 1000:.1f} kJ) {100 * 2 * j_read / e_least:.3f} % of it, or the shortest window "
        f"(`{a_short}` at 420 W) {100 * 2 * ms_read / 1000 / t_short:.3f} %, both under the tolerance.",
        "**Metrics.**",
        "- Rate: `predicted_n / predicted_ms` per request, as in Phase A.",
        "- Energy per token, a window: an arm-run's energy over the tokens its requests generated (the sum of "
        "their `predicted_n`), read two ways, the counter's rise between its two reads and the field-186 "
        "integral over the same span. The first read is taken before the arm-run's first request after its "
        "warm-up, the second after its last response and before its server is stopped; each is beside a "
        "field-186 sample and timed, as a sample is, at the midpoint of the clock readings around the call; the "
        "span holds prefill, decoding, the client's gaps and the card's power between requests, and not the "
        "server's start, warm-up or teardown.",
        "- The window's ends: the runner and the sampler share CLOCK_MONOTONIC. The runner records each "
        "request's send and the receipt of its response on it, and the sampler the clock before and after each "
        "read of the counter. A window has an energy figure only if the first read ended before the first "
        "request was sent, and the second began after the last response came and before the server was told to "
        "stop. Each read is a mark the runner sends and waits for the sampler to confirm, the second before the "
        "server is stopped; a mark not confirmed in time leaves the arm-run without an energy figure and keeps "
        "its rates.",
        "- A window also has a figure only when its arm-run ran without a crash, every request counted at its "
        f"first attempt, and the field-186 reads run across it with no gap above {GAP_S} s.",
        f"- Agreement: a window counts for energy when |log(counter / integral)| is at most {100 * tol:.1f} %; a "
        "window outside it gives no energy figure, its rates still count, and the report gives its readings.",
        "- Described only: each request's decode-window energy, the integral of field 186 over the "
        "`predicted_ms` before its response's end, placed on the wall clock as Phase M's report placed it on the "
        "1 s trace, over its `predicted_n`, and the same with the window's ends moved one update of field 186, "
        f"{F186_PERIOD_S} s, either way; and the floor, the mean of field 186 over {FLOOR_S} s with no server and the card at "
        "P8, before the warm-up arm-run and after the last block, with every energy figure less the floor times "
        f"its span beside it. Phase M's trace gives {st.mean(floor):.1f} W before its first server. The floor is "
        "the bare card's, not its power between requests, so a figure less the floor is not the energy a request "
        "adds.",
        "**Heat.** Each window's record holds the clock event reasons read once a second, among them software "
        "thermal slowdown (0x20), hardware thermal slowdown (0x40) and the hardware power brake (0x80), with the "
        "temperature and the fan's speed, and the report gives them by arm and limit. Thermal slowdown is part "
        "of the condition at a limit: a window that had it is reported, not left out. In Phase M's decode "
        f"windows at 420 W, blocks 1 to 9, {th_sw} of {th_n:,} samples had software thermal slowdown, none "
        f"hardware slowdown or the power brake, and the card reached {th_max:.0f} C.",
        f"**Build and file.** The #33778 build alone, as Phase H registered it: its record is "
        "`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256 "
        "cb2791b91d8e790857fedbbc6a841d125e950688bf8b3e1f4c3537d41e9edf48), its commit "
        "5ad48a0798b5a832a1b480b0031ab4efa3784f65 and its tree 7e0431bce466f98658f06a81b64d7fea40fdebcf, which "
        "the driver checks with the clone's status, the libraries' sha256 and the binary's version line, as for "
        "Phase H; every arm-run's server log must name commit 5ad48a079. Every arm loads the new file of Phase M "
        f"(\"The two files\"), {fform(file1)}, by `-m`, with its second file in the same directory, "
        f"{fform(file2)}, the old revision's second file, which that directory holds as a hard link. The stock "
        "build and the old first file are not used.",
        f"**Arms and server.** {arms_list}, at each limit in one {na} x {na} Williams square over the "
        f"{WORDS[PASSES]} passes, its rows' order drawn with seed {SEED}, which no earlier phase or draft uses "
        "(Schedule). The server is Phase M's: Phase A's argv with Phase E's flags, q8_0 K/V, `-c 16384`, one "
        "slot, the default `-ub`, each arm's argv that of Phase M's arm of the same name; depth 3 is Phase H's "
        "depth-2 argv with `--spec-draft-n-max` 3. An arm's argv is the same at every limit: the limit is the "
        "board's, not the server's. The requests are Phase H's: temperature 0, seed 42, thinking at the "
        f"template's default, `max_tokens` {CAP}, no `logprobs`, `cache_prompt` false, not streamed, one at a "
        "time after a warm-up. Driver `bench/run_d.sh` with `D_RUN=k1`; report `analysis/k_report.py`.",
        "**Prompts.** `bench/prompts/h_prompts.jsonl`, sha256 "
        "`dd35b1ef2d325a3a9289d19b78c52b6e508d57673f9b997abeb7af1ed8b32a04`, Phase H's 100 prompts, sent in the "
        f"file's order with Phase H's system message. Responses stop at {CAP} tokens for three reasons: the 420 W "
        "arm-runs then repeat Phase M's requests on these arms and sit beside them; longer responses would "
        "lengthen every arm-run and leave fewer passes in the budget; and a response's energy per token depends "
        "on its length, through the share of prefill and the size of the K/V cache. Phase I found the tokens a "
        f"step falling past {CAP} tokens, so these figures do not stand for longer responses.",
        "**Stock clocks.** Both clock offsets at 0 for the load pilot and the run, as in Phases G to J, set, read "
        "back, checked and restored as Phase G's \"Clock state\" says.",
        f"**Schedule.** {len(sched)} blocks in {WORDS[PASSES]} passes, alternately descending "
        f"({', '.join(str(x) for x in LIMITS)} W) and ascending. A block holds the {WORDS[na]} arms' arm-runs at "
        f"one limit, one server each. At each limit the {WORDS[na]} arms run in the rows of the runner's "
        f"{na} x {na} Williams square (`bench/retest_runner.py`, `williams_square`), one row a pass, the rows' "
        "order drawn with the seed above for each limit in descending order; "
        "`analysis/k2_predictions_output.md` lists the blocks. Every limit's mean block is "
        f"{(len(sched) + 1) / 2:.1f}, the run's middle, so a drift linear in time cancels in each limit's mean; "
        "at each limit every arm takes every position in its block once and follows every other arm once; "
        "420 W stands first and last.",
        f"The arm first in a block after a change runs right after the card has settled (below), so it follows "
        "a cooling after a step down and a warming after a step up. The draw is held to one more rule: at the "
        f"{WORDS[len(CAPPED)]} limits below 420 W the pairs of arms first after a step down all differ, and each "
        "arm is first after a step down exactly twice there. It was set in two steps, both before any Phase K "
        "data. The first draw, the schedule of this section as first reviewed (commit 6e65710), put no "
        "speculation and depth 3 first after every step down at 350, 280 and 250 W; a rule over those three "
        "limits, each arm first after a step down there once or twice, was then set (commit 0852877), and draw "
        "6 was the first to meet it. On review it was widened to the four limits, each arm exactly twice "
        "(commit 2838132). Drawing again from the seed's own stream until a draw meets a rule changes only how "
        f"the schedule was reached. Draw {draws} was the first that met the wider rule. The draw, which `draw_schedule` and `direction_problems` in `analysis/k2_predictions.py` "
        f"carry out: the runner's base rows over the arms in the order listed above, first row 0, "
        f"{', '.join(str(x) for x in GP.williams(na)[0][1:])}, each next row the previous one plus one modulo "
        f"{na}; one generator, Python's `random.Random({SEED})`; a draw shuffles a copy of the base rows with "
        f"its `shuffle` for each limit in turn, {', '.join(str(x) for x in LIMITS)} W; pass p takes the limit's "
        f"row (p - 1) modulo {na}; a draw that breaks the rule is followed by the next draw from the same "
        "generator.",
        f"Before block 1 the driver runs one warm-up arm-run, `{BASE}` at 420 W over the 100 prompts, about "
        f"{pl.warmup_s() / 60:.1f} min, whose requests are not analysed. Phase M's first arm-run, `{pl.first}`, "
        f"started from a card at {pl.samples[0]['temp']:.0f} C, and the card's first 1 s sample within "
        f"{WARM_C} C of its working temperature ({t_work:.0f} C) came {warm_min:.1f} min after decoding began; "
        "the planning figures use Phase M's blocks 1 to 9 for that reason.",
        f"**Settling after a change.** {n_changes} blocks start at a limit other than the block before's. In the "
        "probe the card's temperature and clocks moved for minutes after a change: "
        + "; ".join(f"after setting {b} W from {a} W it went from {tb} C at the last sample before to {t0} C at "
                    f"the first after, {gap:.1f} s later, then to {t1} C and from {m0} to {m1} MHz in {t:.0f} s, and "
                    f"stood at {tc} C {SETTLE_CAP_S} s after" for a, b, t, t0, t1, m0, m1, tc, tb, gap in settling)
        + ". So after each change and its read-back the block's first arm's server is started, warmed up and "
        "sent Phase H's prompts in the file's order, its responses not analysed, until the 1 s temperatures over "
        f"the last {SETTLE_SPAN_S} s lie within {SETTLE_C} C of each other, highest less lowest, those "
        f"{SETTLE_SPAN_S} s all after the settling's first request; the settling stops at that point or "
        f"{SETTLE_CAP_S} s after its first request, whichever comes first. The arm-run's first mark is sent after the "
        "settling request in flight has returned. The settling's length and its temperatures are recorded, and "
        "a block whose settling stopped at its cap is described with it. The span lies after the server's start "
        "and warm-up because those cool the card and its first requests warm it again: between Phase M's "
        f"adjacent arm-runs, a median of {v['srv_gap']:.1f} s apart, the card cooled by {v['srv_lo']} to "
        f"{v['srv_hi']} C, from its temperature at the end of the first arm-run to its lowest within the gap and "
        "the minute after, and compared at its two ends alone, such a dip and its recovery could read as settled. The probe's load ran on through each change, so "
        f"its times by this rule, " + " and ".join(f"{x[2]:.0f} s" for x in settling)
        + ", do not test that. The span is " f"{SETTLE_SPAN_S} s, not {SETTLE_SPAN_SUGGESTED_S} s: over "
        f"{SETTLE_SPAN_SUGGESTED_S} s the probe would have settled after "
        + " and ".join(f"{x[2]:.0f} s" for x in settling_short) + ", while its temperature still fell.",
        "A crash or a hang while the card settles is recorded and reported by limit, arm and class, outside the "
        "crash rule and outside any arm-run. A hang stops the run, as in Phase M. After a crash the driver runs "
        "the block's crash gate, starts the server again, warms it up and settles from the beginning: the span "
        "and the cap both count from the new attempt's first request, so the arm-run never starts on a server "
        f"just restarted. A block's settling starts again after a crash at most {WORDS[SETTLE_RESTARTS]} times; a "
        "third crash during it stops the run, as a load failure stops Phase M's. An arm-run's first mark is sent "
        "only after one whole settling that nothing interrupted.",
        "So in a block entered by a change the first arm-run runs on the server the card settled with, and the "
        "block's other arm-runs each follow a server's stop and start. At 420 and 220 W that position falls on "
        f"two arms alone ({listed(name(a) for a in sorted(set(settled[REF]), key=ARMS.index))} at 420 W, "
        f"{listed(name(a) for a in sorted(set(settled[LIMITS[-1]]), key=ARMS.index))} at {LIMITS[-1]} W), and "
        "at the other limits on each arm once. The described reading of questions 1 and 3 without each block's "
        "first arm-run covers it.",
        "**The limit.** Set only between arm-runs, with no server of the run alive: the driver runs `sudo -n -k "
        "nvidia-smi -i 0 -pl W` and then reads `power.limit`, `enforced.power.limit` and NVML's enforced limit "
        f"until all three read W. It reads them every {LIMIT_POLL_S} s for up to {LIMIT_WAIT_S} s a try, three "
        "tries in all, and stops the run when they never agree. The wait is needed: in the probe's first run "
        "`power.limit` read the new value at once while the enforced value still read the old one ("
        + "; ".join(f"{a} and {b} after setting {w} W" for w, a, b in lag_set)
        + ", three reads each within one second). In its second run every change agreed within "
        f"{max(settle_lim):.2f} s. Then, still with no server alive, the driver runs `bench/gpu_state.sh "
        "--expect-zeroed GMAX,MMAX` with the block's limit, which reads the enforced value too, so that stock "
        "clocks are checked at every block. The runner reads the enforced value again before each arm-run's "
        "server starts and after it stops, and the sampler records it once a second; an arm-run counts only if "
        "every reading equals its block's limit. The driver records each setting, each read and the time it "
        "took in `power.txt`. `bench/gpu_state.sh --expect` reads `power.limit` and not the enforced value, and "
        "in the probe's first run it passed while the enforced value still read 280 W; every check in this phase "
        "reads both.",
        "**Defaults.** Left as found: no locked clocks and no application clocks, the fan under the driver's "
        "control, persistence mode as found. The boot service sets 450 W at every boot (`HOST_CHANGES.log`), "
        "and every driver in `bench/` refuses to start unless the limit is 420 W; every one but `bench/run_b.sh` "
        "sets 420 W again at its end. Besides the offsets, the limit is the only setting Phase K changes.",
        "**Rules.** Phase M's \"Rules\" apply, with its resume, retry rounds by request, crash classes P, D and O "
        "and crash rule, each MTP arm tested against no speculation, with these changes:",
        "- A request's server must name the #33778 build's commit, have its libraries and name the new file as "
        "the model it loads, and an MTP server must create its draft context against it, as in Phase M.",
        f"- A request unanswered within {HANG_S} s while its server lives is a hang, the same rule as Phase M's. "
        f"Taken to {LIMITS[-1]} W at beta = 1, the longest request of Phase M's blocks 1 to 9 would take "
        f"{slow[0]:.1f} s.",
        "- Each retry runs at its request's limit, set, waited for and checked as above before its runner "
        "invocation starts, with no server alive, and after the same settling.",
        "- After a crash the crash gate is `bench/gpu_state.sh --expect-zeroed` with the block's limit, which "
        "reads the enforced value; a failure stops the run, as in Phase G.",
        "- The crash rule applies at each limit: an MTP arm fails it at a limit when its D and O crashes there, "
        "against no speculation's there, give a one-sided exact binomial p below 0.05, weighted by prompt tokens "
        "as in Phase G. A failing arm's comparisons at that limit are not judged and its predictions there are "
        "not scored. Crashes are reported by limit and class whatever the rule finds. Phases M and I ran at "
        "stock clocks with no Xid line; no cap below 420 W has run at stock clocks.",
        "- A prompt is left out of every rate comparison if any counted request for it fails Phase A's 32-token "
        f"or ending rule. A rate comparison needs, for each prompt kept, {WORDS[MIN_PASSES]} of the "
        f"{WORDS[PASSES]} passes in which all of its requests counted; with more than {WORDS[MAX_OUT]} of the 100 "
        f"prompts left out or short of passes it is not judged. An energy comparison needs {WORDS[MIN_PASSES]} "
        "passes in which every window it uses has a figure; a limit with fewer is not judged for it.",
        "No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a schedule or a retry's manifest "
        "that differs from the registered one, a prompt file whose sha256 differs from the one above, a build "
        "whose tree or libraries differ from its record, a model file whose sha256 differs from the one above or "
        "a server log or draft context that names another file, or a run that wrote `OFFSETS_NOT_RESTORED` or "
        "`POWER_NOT_RESTORED`.",
        "**Analysis.** A comparison within a limit is Phase M's estimator for the rate: the log ratio of two "
        "arms' requests for a prompt in one pass, averaged over the passes where both counted and then over "
        "prompts, with Phase A's prompt and block terms and Welch-Satterthwaite degrees of freedom. For the "
        "energy per token it is the log ratio of two windows in one pass, averaged over the passes, with a t "
        "interval over them, passes less one degrees of freedom: two arms at a limit, or one arm at two limits. "
        "Across limits, an arm at a limit is paired with itself at 420 W, or at the other limit, in the same "
        "pass. Every energy verdict, question 2's choice on energy and question 3's limit of least energy among "
        "them, is computed from the counter and from the integral; it stands when both readings give it, and "
        "when they differ there is no verdict, which the report states. Families, Bonferroni within each, none "
        "across them:",
        f"- **Known negative:** for each arm, its rate in block {len(sched)} (420 W) over its rate in block 1 "
        f"(420 W), per prompt, a {kn_lv} t interval over prompts, which must lie within {band} for every arm "
        f"(no correction: it holds only if all {WORDS[na]} do). It shows that the session's drift and one pair "
        "of arm-runs come to less than 1 %. If it fails for any arm, question 3 gives no verdicts and its "
        "estimates are reported; questions 1 and 2 compare arm-runs within a block and stand. The two ends' "
        "energy per token is described with its interval and gates nothing.",
        f"- **Question 1:** each of the {WORDS[len(PAIRS)]} pairs at each limit, {100 * Q1_LEVEL:.2f} % for the rate and "
        f"the same for the energy per token, each family over its {n_q1} comparisons: higher, lower, or not "
        "shown.",
        f"- **Question 2:** at each limit, Phase A's rule over depths 1 to 3, once on the rate and once on the "
        "energy per token. The reference is the depth with the best estimate, the highest rate or the least "
        f"energy; a depth is near it unless it is shown more than {worse} worse, its ratio to the reference "
        f"having a one-sided {100 * Q2_ONE_SIDED:.1f} % bound (Phase A's {phase_a_lv}, Bonferroni over the "
        f"{others_d} others) "
        f"past {NEAR}, an upper bound below {NEAR} for the rate and a lower bound above 1 / {NEAR} for the "
        "energy; the choice is the smallest near depth. The rule is applied at each limit alone, as a choice "
        "with no correction across the limits. `phase_a` in `analysis/k2_predictions.py` applies it.",
        f"- **Question 3:** each arm at each limit below 420 W over itself at 420 W, {100 * Q3_LEVEL:.2f} % for "
        f"the rate and the same for the energy per token, each over its {n_q3} comparisons: lower, higher, or not "
        "shown. The highest limit at which an arm's rate is shown lower is reported; whether a limit is shown "
        "depends on the arm's precision, which differs between the arms (Size and precision), so the arms are "
        f"not compared on it. The limit of least energy is Phase A's rule over the {WORDS[len(LIMITS)]} limits: "
        "the reference is "
        f"the limit of least energy per token, a limit is near it unless its energy over the reference's has a "
        f"one-sided {100 * Q3_ONE_SIDED:.2f} % lower bound (Phase A's {phase_a_lv}, Bonferroni over the {others_l} "
        f"others) above "
        f"1 / {NEAR}, and the choice is the highest near limit, the one that costs the least rate. "
        "`highest_shown` and `least_energy_limit` there apply them.",
        "- **The readings:** described, not judged: each window's counter over its integral, their mean and "
        "range by limit and arm, and the windows outside the tolerance.",
        "Two controls are described and not judged: whether each arm's text, reasoning and answer, at a limit "
        "equals its text at 420 W in the same pass, which shows that the limit changes the speed and the power "
        f"and not the computation (prediction 2; in Phase M each arm's text in blocks 2 to 9 was its block-1 text "
        f"in {listed(sorted({f'{x[1]} of {x[0]}' for x in text_same.values()}))} pairs); and whether each capped "
        "window's mean field-186 power lies at or below its limit. Described as well: every energy figure less the floor; questions 1 and 3 without "
        "each block's first arm-run, which runs right after the settling; each block's settling; power, SM and "
        "memory clocks, temperature, the fan and the clock event reasons in decode windows, by arm and limit; "
        "acceptance and tokens a step by arm and limit; crashes by limit, arm and class; every Xid line.",
        "**Decision.** None. Later phases keep 420 W, stock clocks, the #33778 build, the new file and the depth "
        "Phases M and I set; their comparisons with Phases G to J rest on 420 W. Every outcome below leaves the "
        "settings as they are, and the README reports it:",
        "- Depth 2 best on both the rate and the energy at every limit: the README says that depth 2 holds under "
        "these caps too.",
        "- Another depth best at some limit, on either, 420 W included, where Phases M and I chose depth 2: the "
        "README reports it with the limit; a later phase that runs under a cap, or that revisits the depth, "
        "registers its choice from it.",
        f"- Question 2 not decided at a limit, by the crash rule, by more than {WORDS[MAX_OUT]} prompts left out, "
        f"by fewer than {WORDS[MIN_PASSES]} passes of energy figures or by readings that disagree: the README says "
        "why.",
        f"- A limit below 420 W whose energy per token is shown lower while its rate is not shown more than "
        f"{worse} lower (the rate's lower bound at question 3's level above {NEAR}): the README reports the "
        "trade-off. Running later phases at that limit would need a phase registered for it, since every "
        "comparison so far rests on 420 W.",
        "- An arm failing the crash rule at a reduced limit: the README reports it with the crashes; nothing "
        "else follows here.",
        "- Windows whose readings differ by more than the tolerance: their energy figures are left out, and a "
        f"comparison left with fewer than {WORDS[MIN_PASSES]} passes is not judged. If the windows of a limit fail it in more "
        "than one pass, the next step is a registered revision with an external meter before energy is read "
        "again at that limit.",
        "- The known negative failing: question 3 gives no verdicts, and the next step is a registered rerun of "
        "the across-limit comparisons before anything else reads them.",
        "**Predictions.** From `analysis/k2_predictions.py`, a derivation and not evidence; the numbered list "
        "below is printed there word for word. Its model takes each arm's decode-window power at 420 W in Phase "
        "M (P0) and L1's power block: below P0 a cap L leaves the arm x = kappa L / P0 of that power, where "
        f"kappa, {pl.kappa:.3f}, is the share of the limit L1's capped invocations drew; the rate falls to "
        "x ** beta and the decode windows' energy per token to x ** (1 - beta) of their values at 420 W, with "
        f"beta {pl.b_lo:.3f} to {pl.b_hi:.3f} from L1's two rounds at 220 W ({pl.beta_pool:.3f} from their "
        "means), the rest of a window's energy taken as unchanged. Beta comes from 220 W and not 280 W because "
        f"at 280 W the cap left x = {v['x280'][1]:.3f} and {v['x280'][2]:.3f}, a small log x against tg128's "
        f"{100 * v['l1_spread']:.1f} % between rounds at an unbound limit. L1 ran llama-bench on the old file with "
        "the offsets, and 250 W lies between its limits. A direction is predicted where the model makes the "
        f"verdict at least {VERDICT_P} likely at every beta, each estimate's standard error drawn as a t "
        "interval estimates it, se times the root of a chi-square over its degrees of freedom, in the "
        "probabilities and in the simulations alike; "
        "`analysis/k2_predictions_output.md` gives each probability.",
        *preds,
        "Predictions 4 to 7 rest on a model fitted to two llama-bench invocations at one limit with the offsets. "
        "The model has no turn within these limits: it puts every arm's least energy per token at the lowest, "
        f"{LIMITS[-1]} W, so a limit of least energy above it refutes it. Under the model the depths' rate ratios to "
        "each other are the same at every limit at which both are capped, since each keeps its own share of its "
        "power, and depth 3, which draws the most, loses the most; their energy ratios move a little, as the "
        f"rest of a window's energy weighs differently (depth 1 over no speculation {e_span[CAPPED[0]]:.4f} at "
        f"{CAPPED[0]} W and {e_span[CAPPED[-1]]:.4f} at {CAPPED[-1]} W at the middle beta). Prediction 7's highest "
        "limit shown lower is predicted only where the model gives that limit, and no other, at least "
        f"{VERDICT_P} likely at every beta, by simulation. Prediction 2 is scored on the counts of (prompt, pass) "
        "pairs in which both requests counted, and prediction 3 on every window with both readings, whatever "
        "the families give. Any other prediction is not scored when a comparison it uses is not judged or gives "
        "no verdict, or when it involves an arm that fails the crash rule at that limit, with one exception: in "
        "a run without verdicts prediction 1 alone is scored, on the known negative's intervals, when the known "
        "negative was judged and the run's prompt file, build and file are the registered ones.",
        f"**Size and precision.** Phase M's terms by prompt and block, over its blocks 1 to 9, stand for this "
        f"run's; the energy terms come from its 1 s trace over each arm-run, `power.draw`, which the probe put "
        f"within {100 * far_u:.2f} % of the counter over windows of {TOL_FROM_S} s or more. With {P} prompts and "
        f"{WORDS[PASSES]} passes, question 1's half-widths are, for the rate, "
        + ", ".join(f"{pct(hw1[(a, c)][0])} ({name(a)} over {name(c)})" for a, c in PAIRS)
        + f"; and for the energy per token, with {WORDS[PASSES - 1]} degrees of freedom (t {q1_t:.2f}), "
        + ", ".join(f"{pct(hw1[(a, c)][1])}" for a, c in PAIRS)
        + " in the same order. Question 3's are, for the rate, "
        + ", ".join(f"{pct(hw3[a][0])}" for a in ARMS)
        + ", and for the energy, "
        + ", ".join(f"{pct(hw3[a][1])}" for a in ARMS)
        + " (no speculation and depths 1, 2 and 3), the rate with a prompt term of beta high times the log SD of "
        f"each arm's decode power over prompts. The known negative's {kn_lv} half-widths are "
        + ", ".join(f"{pct(kn[a][0])}" for a in ARMS)
        + ", and it holds with nothing drifting with probability "
        + ", ".join(f"{kn[a][1]:.3f}" for a in ARMS)
        + ". Energy per token is read per window, so its error has as many degrees of freedom as passes less "
        "one: question 1's energy widths are wide, and the depths' differences in energy are shown only where "
        "they are large.",
        f"**Cost.** {len(sched)} blocks, {len(sched) * na} arm-runs, {len(sched) * na * P:,} requests, a warm-up "
        f"arm-run, two floor windows and {n_changes} settlings: with each settling as long as the probe's longest "
        f"by the rule, {settle_s:.0f} s, {h[(pl.beta_pool, 'probe')]} h at the model's middle beta and "
        f"{h[(1.0, 'probe')]} h at beta = 1, the pessimistic case; with every settling at its cap, "
        f"{h[(1.0, 'cap')]} h at beta = 1. That is over the {AIM_H:.0f} h first aimed for and within the "
        f"budget of {BUDGET_H:.0f} h, and nothing is cut for it. A block takes "
        f"{blk_min[REF]:.1f} min at 420 W and {blk_min[LIMITS[-1]]:.1f} min at {LIMITS[-1]} W at the middle beta, "
        f"before settling. Eight passes, two squares at each limit, would take {h8} h with every settling at its "
        f"cap. The rule: whole squares at each limit, the most passes within {BUDGET_H:.0f} h at beta = 1 with "
        "every settling at its cap. The load pilot, crashes and retries add to it. No crash is planned for: "
        "Phase M's 10,000 requests and Phase I's 3,600 had none at stock clocks, but no cap below 420 W has run "
        "at stock clocks.",
        f"**Load pilot.** Before the run, `D_PILOT=load-k1`, with the offsets at 0. At each of the "
        f"{WORDS[len(LIMITS)]} limits, "
        "in descending order and with no server alive, the driver sets the limit, waits for it and checks the "
        "clocks as above, then starts each of the four arms once with the run's argv, warms it up and sends the "
        "first two of the 100 prompts, with the sampler and the counter's marks as in the run; at the end it "
        "restores 420 W. The pilot does not settle the card. A check then confirms what Phase M's control "
        "confirmed (each server's commit, the libraries' sha256, the model file named in each server's log and "
        "each MTP draft context, the MTP arms' logged `n_max`, `n_min`, `p_min` and `backend_sampling`, a "
        "baseline that drafts nothing, peak memory at least 512 MiB under the 24,123 MiB CUDA reports, and stock "
        "clocks). It also confirms the mechanism of the energy readings: every change of the limit agreed in all "
        "three readings; the enforced value read each block's limit before and after each arm-run and in every "
        "record of the sampler; the counter was read exactly twice an arm-run, never between, and rose by a "
        "positive amount; both marks were confirmed and the window's ends met the rule on CLOCK_MONOTONIC "
        "above; and the card ended at 420 W with both readings and `bench/gpu_state.sh --expect` passing. And "
        f"it confirms that field 186 was read across each arm-run with no gap above {GAP_S} s. A pilot arm-run "
        "lasts seconds, where the probe's two readings parted by up to several per cent, so the pilot's ratio "
        f"of the two readings is described and gates nothing; the {100 * tol:.1f} % tolerance applies to the run's "
        "windows alone. The pilot keeps counts and the checks' outcomes, not the traces or timings, so that "
        "nothing from which a decode rate could be derived is kept. A crash at a limit in the pilot is recorded "
        "and changes nothing else. A failed check is a fault of the harness or the build: it is repaired and the "
        "pilot run again; the pilot changes nothing else. The run accepts a pilot of its own commit, or of an "
        "ancestor whose tree differs from the run's in this file alone.",
        "**Restore.** On every way out but SIGKILL the driver's EXIT trap, in this order: ignores INT, TERM, HUP "
        "and PIPE; stops the runner's session and this run's servers where they are (SIGSTOP); sets the clock "
        "offsets back to 100 and 800 and reads back the offsets alone, up to three tries; sets the limit back to "
        "420 W and waits for it as above, three tries, whether or not the offsets came back; and only then runs "
        "`bench/gpu_state.sh --expect` once, which requires both offsets as booted, the booted maximum clocks, "
        "the fan's state and 420 W, read as power.limit and as the enforced value. The limit's setter refuses "
        "while a server of the run is alive, with one exception: this restore, while the servers are stopped. "
        "If the limit does not read back as 420 W in all three readings, or `--expect` fails on the limit, the "
        "driver writes `POWER_NOT_RESTORED`. If the offsets do not read back, or `--expect` fails on anything "
        "else or does not finish, it writes `OFFSETS_NOT_RESTORED` with the items `--expect` named. Both are "
        "written if both apply, and each holds the command to run by hand. Then it ends the runner, its servers "
        "and the samplers, the sampler last so that its record shows 420 W again, reads the kernel log and "
        "releases the locks; only then, if either file was written, it removes `RUN_COMPLETE` and exits 3. The "
        "restore needs no flag: every run that passed its preflight sets 420 W in its EXIT trap and waits for "
        "it, whatever limit it last set. A restart of the boot service during the run applies 450 W and the "
        "offsets again: the sampler records the change, the arm-run under way does not count, the next check of "
        "the card fails and stops the run, and the restore then sets 420 W. A reboot ends the run with its "
        "driver and brings back 450 W, which the next driver's preflight refuses. A driver killed outright, "
        "SIGKILL included, cannot restore: the sampler checks its driver as the runner does (`BENCH_DRIVER_PID` "
        "and the process's state in `/proc`); finding it gone, it sets 420 W, waits for it as above, and writes "
        "in the run's directory what it did and the command that sets the clock offsets back by hand, which it "
        "does not set itself, then exits, so that the card is not left capped on a host other people use. An "
        "NVML error does not stop the sampler before that restore. A SIGTERM from the driver's own cleanup "
        "changes no limit. A limit set back by hand is recorded in `HOST_CHANGES.log`. `bench/gpu_state.sh` takes "
        "the limit it expects, 420 W unless told otherwise, and reads the enforced value beside `power.limit`.",
        "**What the harness must do.** Written out in `bench/K_HARNESS.md`:",
        f"- `D_RUN=k1` and `D_PILOT=load-k1` in `bench/run_d.sh` beside m1, i1 and j1: the {WORDS[na]} arms on the "
        f"#33778 build and the new file, Phase M's server and requests, the 100 prompts, the schedule ({SEED}, "
        f"{WORDS[PASSES]} passes, the blocks and orders) checked against `analysis/k2_predictions_output.md`'s, a "
        "warm-up arm-run, the settling after each change, one runner invocation per block with the limit set "
        "before it, and retry rounds by request at each request's limit; the prompt file's and the record's "
        "sha256, the new file's form (`` `path`, sha256 `hex`, N bytes ``) and the hang read from this section "
        "alone, from its `## Phase K:` heading to the next `## ` heading, each exactly once or the run refused.",
        "- Check the new file and its second file in the new file's directory against their sha256 and sizes, "
        "without requiring the old first file or its directory.",
        "- One command that sets the limit, `sudo -n -k nvidia-smi -i 0 -pl W`, the same string in the "
        "preflight, the run, the restore and the sampler (-k ignores sudo's cached credentials without "
        "clearing them). The preflight runs it with W = 420 once all three readings show 420 W, which changes "
        "nothing and shows that sudo runs exactly that command without a password, as the probe does: a sudoers "
        "rule matches the arguments too, and `sudo -l` would not show it, since whether listing asks for a "
        "password follows sudoers' listpw. Nothing in sudoers is read or changed.",
        "- A function that sets the limit only when no server of this run is alive (the EXIT trap's restore, "
        "with the servers stopped, the one exception) and waits until `power.limit`, `enforced.power.limit` and "
        "NVML's enforced limit all read it, as above, at every change and at the restore, recording each "
        "reading and the wait in `power.txt`, stops the run when they do not agree, and at every change runs "
        "`bench/gpu_state.sh --expect-zeroed` with the block's limit before any server starts.",
        "- `bench/gpu_state.sh` taking the expected limit, defaulting to 420 W, reading `enforced.power.limit` "
        "beside `power.limit` and naming either when it differs, with every in-run check and crash gate given the "
        "block's limit.",
        "- The settling: after each change, the block's first arm's server, started and warmed up, sent "
        "Phase H's prompts until the rule above holds over a span after the settling's first request or its cap "
        "is reached, the requests kept apart from the arm-run's, the first mark sent after the request in "
        "flight returns, and the settling's length, temperatures and whether it reached its cap recorded with "
        "the block; a crash during it gated, the server restarted and the settling begun again with its span and "
        f"cap counted from the new first request, at most {WORDS[SETTLE_RESTARTS]} times a block, a third crash "
        "and a hang each stopping the run, each recorded by limit, arm and class outside the crash rule.",
        "- The EXIT trap's order above: the offsets' restore reading back the offsets alone, the limit restored "
        "and waited for whether or not they came back, one `--expect` after both, `POWER_NOT_RESTORED` for the "
        "limit and `OFFSETS_NOT_RESTORED` for anything else `--expect` names or for an `--expect` that does not "
        "finish, the exit after the cleanup.",
        "- A sampler in Python with ctypes on `libnvidia-ml.so.1`, on vCPU 11, as "
        "`analysis/diag/nvml_energy_reads.py` reads the card, field 186 read as its valueType says: field 186 "
        f"every {FIELD_S} s on a monotonic schedule, timed at the midpoint of the clock readings around the call, "
        "with NVML's own timestamp kept beside it and each change of the value marked. Once a second it records "
        "the set and enforced values of the cap, the SM and memory clocks, the temperature, the fan's speed, the "
        "performance state, the clock event reasons and the memory in use. It reads the energy counter only when "
        "a mark arrives, at once and beside a field-186 sample, records CLOCK_MONOTONIC before and after the "
        "read with the mark's label, and confirms the mark; line by line into the run's directory. It checks its "
        "driver as the runner does; when the driver is gone it sets 420 W, waits for it, records both and the "
        "manual command for the clock offsets, and exits, an NVML error not ending it first; on a SIGTERM it "
        "only exits.",
        f"- The sampler's 1 s record covering each whole arm-run with no gap over {STALL_S} s, an arm-run with "
        "an empty or broken record counting for nothing; the driver, while it waits for the runner, reads the "
        f"record's last line once a second and stops the run when no line has come for {STALL_S} s, or the "
        "sampler's process is gone.",
        "- The runner: each request's send and response times on CLOCK_MONOTONIC; the two marks around each "
        "arm-run's span, each waited for a bounded time, the second before the server is stopped; an arm-run "
        "whose mark was not confirmed in time kept for its rates and left without energy; the marks, their "
        "times and the enforced value before and after each arm-run in the arm-run's record; the driver writing "
        "the marks for the floor windows, after waiting for P8.",
        "- A guard on this section's addenda narrowed to request limits and the hang: Phase M's guard would "
        "refuse any addendum that names a power limit beside a number of seconds. It refuses a number of seconds "
        "in a sentence of an addendum that also holds \"request\", \"hang\", \"unanswered\", \"time out\", "
        "\"timed out\", \"timeout\", \"give up\" or \"wait\", the seconds written as \"s\", \"second\" or "
        "\"seconds\".",
        f"- `bench/d_argv_check.py` and `analysis/d_report.py`'s `RUNS[\"k1\"]` for the {WORDS[na]} arms, the new "
        f"file, the {len(sched)} blocks and the seed.",
        "- The report, `analysis/k_report.py`, with the metrics, families, rules, controls, described figures and "
        "predictions above, the heat by window and limit and each block's settling among them, which reproduces "
        "its output byte for byte from the run's directory.",
        "- Tests with a fake `nvidia-smi` and a fake NVML that never touch the card: an enforced value that lags "
        "a change by some reads (waited for) and one that never follows (the run stopped); a limit read back "
        "otherwise by `power.limit` alone, by the enforced value alone and by NVML alone; the set refused while a "
        "server lives; the restore on every way out (a normal end, a refusal, INT, TERM, HUP, PIPE, a failed "
        "crash gate, a hang, SIGKILL of the driver) and `POWER_NOT_RESTORED` when it fails; an NVML error in the "
        "sampler's own restore; a crash in block 2 and one in the first capped block after a 420 W block, each "
        "ending with the card back at 420 W; the offsets restored while the card is still capped, without "
        "`OFFSETS_NOT_RESTORED`; the limit restored after a failed offset restore; `bench/gpu_state.sh` at every "
        "limit, with the enforced value lagging; the settling at its rule, at its cap, through a dip and recovery "
        "across the server's start, after a crash during it, and with a prompt that crashes every time it is sent "
        "(the run stopped at the third crash); the marks (two "
        "counter reads an arm-run, none between, each confirmed, the second before the server stops), a mark "
        "not confirmed, and windows whose ends break the rule on CLOCK_MONOTONIC; the sampler's sample times, "
        "a stalled sampler, and its restore of 420 W when its driver dies; a field value of each type and one "
        "refused; the sudo check; the schedule and the prompt list against the output's; every existing run's "
        "argv and requests unchanged. Tests over limits or arms loop over all five or all four, and each new "
        "guard has a mutation in `tests/mutate.py` that the suite kills.",
        "**Not in this phase.** The stock build; the old file; depths above 3; thinking off; requests in flight; "
        f"long prompts; responses past {CAP} tokens; streaming; limits above 420 W and below 220 W; the clock "
        "offsets; locked clocks; the energy of the CPU, the memory and the host; an external power meter, and so "
        "the sensor's own calibration.",
    ]
    return render(units)

if __name__ == "__main__":
    sys.exit(main())
