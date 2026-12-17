"""Phase P (thinking off, and requests in flight, on Phase N's build): planning figures, predictions,
and the section's text.

    python3 analysis/p_predictions.py > analysis/p_predictions_output.md
    python3 analysis/p_predictions.py --section

The second form prints PREREGISTRATION.md's "## Phase P:" section whole, up to its dated addenda;
the registration must be it, byte for byte.

Nothing here is measured. Every input is read from a file this repository commits; the script stops
if a file lacks what it reads or a run does not have the shape the figures assume. Every output is a
derivation under the assumptions stated with it, not evidence.

Inputs:

- Phase N's run, results/n1_20261216_103002, its two Qwen4 arms (no speculation and MTP at depth 2):
  the per-prompt estimator's terms by prompt and block, the times of its requests and arm-runs, the
  lengths of its responses and of their answer text, its prompt tokens, and its 3,600 responses for
  the collapse detector.
- Phase D's D3 run, results/d3_20261207_020901, and its report
  (analysis/d_report_d3_20261207_020901.md): the aggregate rate without speculation at one and at
  four requests in flight, for the time estimate alone, and the per-block spread of depth 2's ratio
  at four in flight, for the probability table.
- PREREGISTRATION.md's D3 text: qwen3.6's per-block spread at four in flight.
- docs/weights/p_rows.json (analysis/diag/p_rows.py): every tensor of Qwen4's new file, its type and
  shape, from the GGUF headers.
- bench/prompts/h_prompts.jsonl: the prompts' order.

The build's dispatch thresholds are copied below from llama.cpp at 4897f076 with their files and
lines; tests/test_p_predictions.py checks each against that tree when it is on the host.

In a git work tree the script refuses a run directory that holds a file git does not track or a
tracked file that was modified. Python 3 standard library only.
"""
from __future__ import annotations

import contextlib
import io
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
import g_predictions as GP  # noqa: E402
import j2_predictions as J2  # noqa: E402
import n_predictions as N  # noqa: E402

RUN_N = "results/n1_20261216_103002"
RUN_D3 = "results/d3_20261207_020901"
D3_REPORT = "analysis/d_report_d3_20261207_020901.md"
ROWS = "docs/weights/p_rows.json"
ROWS_SCRIPT = "analysis/diag/p_rows.py"
PROMPTS = N.PROMPTS
PREREG = "PREREGISTRATION.md"
HEADING = "## Phase P: thinking off, and requests in flight, on Phase N's build"

BUILD_COMMIT = N.BUILD_COMMIT
BASE = N.arm("qwen4", 0)                      # baseline-u4897f07-mtp1207
MTP = N.arm("qwen4", 2)                       # spec-mtpe-n2-u4897f07-mtp1207
THINK_OFF = "-think0"
LEVELS = (1, 2, 4)
DEPTH = 2


def arm(spec: bool, level: int = 1, think: bool = True) -> str:
    """An arm's name: Phase N's Qwen4 arm, `-think0` with thinking off, `-c<N>` with N requests in flight."""
    if level > 1 and not think:
        raise ValueError("thinking off runs at one request in flight alone")
    return (MTP if spec else BASE) + ("" if think else THINK_OFF) + (f"-c{level}" if level > 1 else "")


ARMS = (arm(False), arm(True), arm(False, think=False), arm(True, think=False),
        arm(False, 2), arm(True, 2), arm(False, 4), arm(True, 4))
SEED = 20261228
BLOCKS = len(ARMS)                            # one 8 x 8 Williams square
FALLBACK_BLOCKS = 6
BUDGET_H = 8.0
CAP = N.CAP                                   # 2,048
CTX = 16384                                   # per slot, Phase N's -c
HANG_S = N.HANG_S
MIN_BLOCKS = 5                                # of the 8, for each prompt kept in family T
MAX_OUT = N.MAX_OUT                           # 10
KN_SHARE = N.KN_SHARE                         # 0.01
SHORT = 32                                    # Phase A's 32-token rule
ALPHA = 0.05
T_LEVEL = 1 - ALPHA / 3                       # family T, three comparisons
F_LEVEL = 1 - ALPHA / 4                       # family F, four comparisons
F_MIN_BLOCKS = 4
PRED2_LEVEL = 0.95
VERDICT_P = N.VERDICT_P                       # 0.8
ASSUMED_SD = 0.02                             # the per-block SD the F family's half-width is quoted at
PILOT_PROMPTS = N.PILOT_PROMPTS               # 2, each arm
PILOT_LONG = 20                               # requests of each MTP arm at 2 and 4 in flight
PILOT_LEVEL = 0.95
SLOW_FIRST = 3                                # a first token later than this times its level's median is listed
# the collapse detector
TAIL_TOKENS = 512
UNIT_MAX = 16
RUN_CHARS = 256
ACC_COLLAPSE = 0.95
ACC_MIN_DRAFTED = 256
# the time estimate's assumptions
GAIN_ASSUMED = {2: 1.25, 4: 1.17}              # MTP's aggregate gain at 2 and 4 in flight: assumptions
TAIL_SHARE = 0.5                              # of a cap-length response at the level's per-stream rate
# the gains the probability table is drawn at
TABLE_GAINS = (1.01, 1.02, 1.05, 1.10, 1.20)

# ------------------------------------------- the build's dispatch thresholds (llama.cpp 4897f076) ----
MMVQ_MAX = 8                                  # ggml/src/ggml-cuda/mmvq.cuh 3, MMVQ_MAX_BATCH_SIZE
MMID_LOWER = {"IQ2_S": 7, "IQ3_S": 6, "IQ3_XXS": 7, "MXFP4": 7, "NVFP4": 8, "Q2_K": 7, "Q3_K": 5}
DENSE_FEW = {"Q3_K": 3, "Q5_K": 3, "Q4_K": 4, "IQ4_NL": 4, "Q6_K": 4, "Q8_0": 5, "IQ3_S": 5, "IQ4_XS": 6}
ROW_MIN = 8 * 256                             # mmq-few.cu 1632: no few-row MMQ when ne00 < 8*QK_K
SOURCES = {
    "mmvq_max": ("ggml/src/ggml-cuda/mmvq.cuh", 3),
    "mmid": ("ggml/src/ggml-cuda/mmvq.cu", "193-204"),
    "mmid_few": ("ggml/src/ggml-cuda/mmq-few.cu", "1665-1666"),
    "row_min": ("ggml/src/ggml-cuda/mmq-few.cu", 1632),
    "dense_few": ("ggml/src/ggml-cuda/mmq-few.cu", "1668-1677"),
    "dense_dispatch": ("ggml/src/ggml-cuda/mm.cu", "465, 498"),
    "id_dispatch": ("ggml/src/ggml-cuda/mm.cu", "587-592"),
    "catch_up_call": ("tools/server/server-context.cpp", "4758-4761"),
    "catch_up": ("common/speculative.cpp", "2128"),
    "after_selection": ("src/models/qwen4exp.cpp", "675-687"),
}
MTP_LAYER = "blk.40."
LOOKUPS = ("token_embd.weight", "per_layer_token_embd.weight")
AFTER_SELECTION = ("blk.40.nextn.hc_head_down.weight", "blk.40.nextn.hc_head_up.weight", "output.weight")
UNQUANTISED = ("F32", "F16", "BF16")
# upstream issues, read on 2026-12-17
ISSUES = (("33673", "open", "2026-12-04"), ("34920", "open", "2026-12-16"), ("30368", "open", "2026-10-12"),
          ("34922", "open", "2026-12-16"))

WORDS = N.WORDS
listed = J2.listed
prob = J2.prob
wrap = N.wrap
render = N.render
r2 = N.r2
lv = N.lv
untracked_or_modified = N.untracked_or_modified


def tracked_only(rel: str) -> None:
    bad = untracked_or_modified(rel)
    if bad:
        raise SystemExit(f"{rel}: holds files git does not track or that were modified "
                         f"({len(bad)}, first {bad[0]}); the planning figures read tracked results only")


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f} %"


# ------------------------------------------------------------- reading ----
def load_n() -> dict:
    """Phase N's two Qwen4 arms: {(arm, block, tag): row} over six blocks of 100 prompts, every request
    counted at its first attempt, and the servers of each arm-run."""
    tracked_only(RUN_N)
    rows, runs = {}, []
    for a in (BASE, MTP, N.arm("qwen36", 0), N.arm("qwen36", 2), N.arm("qwen36", 3), N.arm("qwen4", 3)):
        for b in range(N.BLOCKS):
            f = ROOT / RUN_N / "sq1" / f"{a}__rep{b}.json"
            if not f.exists():
                raise SystemExit(f"{RUN_N}: no {f.name}")
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("crashed") or len(d["rows"]) != 100 or len(d["servers"]) != 1:
                raise SystemExit(f"{RUN_N}: {f.name} is not one server's 100 counted requests")
            off = d["servers"][0]["wall_offset"]
            runs.append({"arm": a, "start": min(r["t_start"] for r in d["rows"]) + off,
                         "end": max(r["t_end"] for r in d["rows"]) + off})
            for r in d["rows"]:
                if r.get("attempt") != 1 or not r.get("predicted_ms"):
                    raise SystemExit(f"{RUN_N}: {f.name} {r.get('tag')} is not a first attempt with timings")
                rows[(a, b, r["tag"])] = r
    order = [json.loads(x)["tag"] for x in (ROOT / PROMPTS).read_text(encoding="utf-8").splitlines() if x.strip()]
    for a in (BASE, MTP):
        for b in range(N.BLOCKS):
            if [t for t in order if (a, b, t) not in rows]:
                raise SystemExit(f"{RUN_N}: {a} block {b} lacks prompts of {PROMPTS}")
    return {"rows": rows, "runs": sorted(runs, key=lambda x: x["start"]), "order": order}


D3_ATTEMPTS = (("first", "sq1/{arm}__rep{rep}.json"), ("retry", "retry_{arm}_rep{rep}/{arm}__rep0.json"),
               ("retry2", "retry2_{arm}_rep{rep}/{arm}__rep0.json"))
D3_REQUESTS = 40


def d3_attempt(arm: str, rep: int) -> tuple[str, list[dict]]:
    """A block's arm-run in D3 as its report reads it: the first attempt, else the first retry, else the second,
    whichever did not crash and answered all 40 requests."""
    for name, rel in D3_ATTEMPTS:
        f = ROOT / RUN_D3 / rel.format(arm=arm, rep=rep)
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        rows = d["rows"]
        if not d.get("crashed") and len(rows) == D3_REQUESTS and all(r.get("predicted_n") for r in rows):
            return name, rows
    raise SystemExit(f"{RUN_D3}: no whole arm-run of {arm} in block {rep}")


def load_d3() -> dict:
    """D3's eight blocks of each arm read here: the whole arm-run's aggregate rate without speculation at one and
    four in flight (tokens over the time from the first request sent to the last answered), the rate while full
    of both arms at four in flight, and which attempt each block's arm-run is."""
    tracked_only(RUN_D3)
    out = {"rate": {}, "full": {}, "attempt": {}}
    for a in ("baseline", "baseline-c4", "spec-mtpe-n2-c4"):
        for rep in range(BLOCKS):
            name, rows = d3_attempt(a, rep)
            out["attempt"][(a, rep)] = name
            out["rate"].setdefault(a, []).append(sum(r["predicted_n"] for r in rows)
                                                 / (max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows)))
            out["full"].setdefault(a, []).append(D.full_load_window(rows)["rate"])
    return out


def d3_block_sd(d3: dict) -> tuple[float, list[float]]:
    """The per-block SD of the log of depth 2's ratio at four in flight, rates while full from the records; the
    report's per-block column, three decimals each, must be these ratios rounded."""
    vals = [s / b for s, b in zip(d3["full"]["spec-mtpe-n2-c4"], d3["full"]["baseline-c4"])]
    text = (ROOT / D3_REPORT).read_text(encoding="utf-8")
    m = re.search(r"^\| spec-mtpe-n2-c4 \| baseline-c4 \| 8 \| [\d.]+ \| [\d.]+ to [\d.]+ \| ([\d., ]+) \|", text, re.M)
    if not m or m.group(1).split(", ") != [f"{x:.3f}" for x in vals]:
        raise SystemExit(f"{D3_REPORT}: its per-block ratios of spec-mtpe-n2-c4 against baseline-c4 are not the "
                         "records' rounded")
    return st.stdev(math.log(x) for x in vals), vals


def n_pilot_acceptance() -> dict:
    """Phase N's acceptance floor for its pilot at depth 2, as its planning output prints it."""
    text = (ROOT / "analysis" / "n_predictions_output.md").read_text(encoding="utf-8")
    m = re.findall(r"depth 2 (\d\.\d{3}) over every request and (\d\.\d{3}) over the first (\d) prompts, (\d\.\d) of "
                   r"which is (\d\.\d{3})", text)
    if len(m) != 1 or int(m[0][2]) != PILOT_PROMPTS:
        raise SystemExit("analysis/n_predictions_output.md: Phase I's acceptance at depth 2 over the pilot's prompts "
                         "is not there once")
    return {"share": m[0][1], "half": m[0][3], "floor": m[0][4]}


def qwen36_sd() -> float:
    text = (ROOT / PREREG).read_text(encoding="utf-8")
    found = re.findall(r"qwen3\.6's\s+three repeats per level spread more \(log SD (\d+\.\d) % at\s+four", text)
    if len(found) != 1:
        raise SystemExit(f"{PREREG}: D3's sentence on qwen3.6's spread at four in flight is not there once")
    return float(found[0]) / 100


def sessions() -> dict:
    """What PREREGISTRATION.md says of A against A2 and of Phase I against Phase N."""
    text = " ".join((ROOT / PREREG).read_text(encoding="utf-8").split())
    a2 = re.findall(r"Every depth's ratio is within (\d\.\d+) of Phase A's", text)
    i_n = re.findall(r"Each Qwen4 arm's rate against Phase I's arm of the same depth, per prompt, a change of build "
                     r"and session together \(described\): (\d\.\d{4}) without speculation, (\d\.\d{4}) at depth 2",
                     text)
    if len(a2) != 1 or len(i_n) != 1:
        raise SystemExit(f"{PREREG}: A2's agreement or Phase N's comparison with Phase I is not there once")
    return {"a2_within": a2[0], "i_base": i_n[0][0], "i_d2": i_n[0][1],
            "i_move": float(i_n[0][1]) / float(i_n[0][0])}


def rows_record() -> dict:
    r = json.loads((ROOT / ROWS).read_text(encoding="utf-8"))
    if r.get("tensor_count") != len(r.get("tensors", [])):
        raise SystemExit(f"{ROWS}: tensor_count is not the number of tensors it lists")
    return r


# ------------------------------------------------------------ the rules ----
def answer_tokens(r: dict) -> float:
    """A response's answer length in tokens, estimated by its share of answer characters."""
    c = r["n_content_chars"]
    t = c + r["n_reasoning_chars"]
    return r["predicted_n"] * c / t if t else 0.0


def tail(text: str, predicted_n: int) -> str:
    """The last TAIL_TOKENS tokens, as the records keep no token text: the last len(text) x 512 /
    predicted_n characters of the text given (reasoning and answer joined)."""
    if predicted_n <= TAIL_TOKENS:
        return text
    return text[-math.ceil(len(text) * TAIL_TOKENS / predicted_n):]


def repeat_unit(text: str) -> str | None:
    """The shortest unit of 1 to UNIT_MAX characters that repeats without a break over RUN_CHARS or more
    characters of text, or None."""
    for u in range(1, UNIT_MAX + 1):
        m = re.search(r"(.{%d})\1{%d,}" % (u, math.ceil(RUN_CHARS / u) - 1), text, re.S)
        if m:
            return m.group(1)
    return None


def collapse(r: dict) -> str | None:
    """'repeat' or 'acceptance' if the response collapsed by either rule, else None."""
    text = (r.get("reasoning_content") or "") + (r.get("content") or "")
    if repeat_unit(tail(text, r["predicted_n"])) is not None:
        return "repeat"
    t = r.get("timings") or {}
    dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
    if dn >= ACC_MIN_DRAFTED and da / dn >= ACC_COLLAPSE:
        return "acceptance"
    return None


def same_up_to_rotation(a: str, b: str) -> bool:
    """One unit is a cyclic shift of the other."""
    return len(a) == len(b) and b in a + a


def counts_against(level_hit: dict, one_in_flight: list[dict]) -> bool:
    """A collapse at 2 or 4 in flight counts against its F unless the same prompt collapses in the same way
    in the 1-in-flight thinking-on responses in some block: the same rule, a repeat unit equal up to
    rotation; for the acceptance rule only the MTP arm's responses can show it."""
    for h in one_in_flight:
        if h["rule"] != level_hit["rule"]:
            continue
        if h["rule"] == "repeat" and same_up_to_rotation(h["unit"], level_hit["unit"]):
            return False
        if h["rule"] == "acceptance" and h["arm"] == MTP:
            return False
    return True


def crash_class(xids: list[int], cuda_error: bool, other_fault: bool, n4_lines: list[bool]) -> str:
    """A crash at 2 or 4 in flight, by its server instance: O for any Xid but a lone 109, no Xid, a kernel
    log that could not be read (None), a CUDA error line (with or without a lone Xid 109), or Phase I's
    other O faults; else, with a lone Xid 109, D if there are requests in flight and every one has its
    n - 4 line, P otherwise. `n4_lines` has one entry for each request in flight: a task the server log
    shows launched and not finished, a warm-up's included. With none, as at startup before any warm-up,
    the crash is P, as Phase I's runner classed every crash before a measured request (it read the n - 4
    line only for measured requests); `all` of nothing never makes D. A warm-up in flight is classed by
    its own n - 4 line, a deviation from Phase I, whose runner made a crash in the warm-up P."""
    if not xids or any(x != 109 for x in xids) or cuda_error or other_fault:
        return "O"
    return "D" if n4_lines and all(n4_lines) else "P"


def mmid_limit(t: str) -> int:
    return MMID_LOWER.get(t, MMVQ_MAX)


def moves(t: str, ne00: int, width: int, expert: bool) -> bool:
    """Whether a product of type t and rows of ne00 values leaves MMVQ at a batch of `width` tokens."""
    if width <= 0:
        return False
    if expert:
        return width > mmid_limit(t)
    few = DENSE_FEW.get(t, 0)
    return ne00 >= ROW_MIN and few > 0 and width >= few


def products(rec: dict) -> list[dict]:
    """The quantised products, lookups left out, each with where it is computed."""
    out = []
    for x in rec["tensors"]:
        if x["type"] in UNQUANTISED or x["name"] in LOOKUPS:
            continue
        out.append({**x, "ne00": x["shape"][0], "expert": "_exps." in x["name"],
                    "mtp": x["name"].startswith(MTP_LAYER), "after": x["name"] in AFTER_SELECTION})
    return out


def widths(spec: bool, level: int) -> dict[str, int]:
    """Each pass's batch width: the target's (decode or verification), the MTP catch-up's, the draft steps'."""
    if not spec:
        return {"target": level, "catch-up": 0, "draft": 0}
    return {"target": (DEPTH + 1) * level, "catch-up": (DEPTH + 1) * level, "draft": level}


def crossing(prods: list[dict], spec: bool, level: int) -> dict[str, list[dict]]:
    """The products that leave MMVQ in each pass. The target computes the main layers and output.weight;
    the catch-up the MTP layer before the output selection; the draft steps the MTP layer and output.weight."""
    w = widths(spec, level)
    out = {}
    for p, width in w.items():
        if p == "target":
            sel = [x for x in prods if not x["mtp"]]
        elif p == "catch-up":
            sel = [x for x in prods if x["mtp"] and not x["after"]]
        else:
            sel = [x for x in prods if x["mtp"] or x["name"] == "output.weight"]
        out[p] = [x for x in sel if moves(x["type"], x["ne00"], width, x["expert"])]
    return out


def counted(xs: list[dict]) -> str:
    if not xs:
        return "nothing"
    dense, exp = [x for x in xs if not x["expert"]], [x for x in xs if x["expert"]]
    by = {}
    for x in dense:
        by[x["type"]] = by.get(x["type"], 0) + 1
    parts = [f"{n} {t}" for t, n in sorted(by.items())]
    if exp:
        parts.append(f"{len(exp)} expert tensors")
    return listed(parts)


def nct_sf(c: float, df: int, delta: float, steps: int = 4000) -> float:
    """P(T > c) for a noncentral t with df degrees of freedom and noncentrality delta: the normal tail
    averaged over the chi-square variable, by Simpson's rule."""
    hi = df + 40 * math.sqrt(2 * df) + 50
    h = hi / steps
    lg = math.lgamma(df / 2) + (df / 2) * math.log(2)

    def f(v: float) -> float:
        if v <= 0:
            return 0.0
        dens = math.exp((df / 2 - 1) * math.log(v) - v / 2 - lg)
        return dens * 0.5 * math.erfc((c * math.sqrt(v / df) - delta) / math.sqrt(2))
    s = f(0) + f(hi) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, steps))
    return s * h / 3


def p_faster(gain: float, sd: float, blocks: int, level: float) -> float:
    """The chance that a ratio's interval over `blocks` blocks lies above 1, at a true gain and per-block SD."""
    c = A.t_quantile(1 - (1 - level) / 2, blocks - 1)
    return nct_sf(c, blocks - 1, math.log(gain) / (sd / math.sqrt(blocks)))


def gain_for(p: float, sd: float, blocks: int, level: float) -> float:
    lo, hi = 1.0, 2.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p_faster(mid, sd, blocks, level) < p else (lo, mid)
    return hi


def schedule() -> list[list[str]]:
    """The runner's 8 x 8 Williams square over ARMS (bench/retest_runner.py, williams_square), its rows
    shuffled with random.Random(SEED)."""
    rows = [[ARMS[i] for i in r] for r in GP.williams(len(ARMS))]
    random.Random(SEED).shuffle(rows)
    return rows


def balance_problems(rows: list[list[str]]) -> list[str]:
    bad = []
    n = len(ARMS)
    for a in ARMS:
        if sorted(r.index(a) for r in rows) != list(range(n)):
            bad.append(f"{a} takes positions {[r.index(a) for r in rows]}")
    adj = [(r[i], r[i + 1]) for r in rows for i in range(n - 1)]
    for a in ARMS:
        for b in ARMS:
            if a != b and adj.count((a, b)) != 1:
                bad.append(f"{a} before {b} {adj.count((a, b))} times")
    return bad


def in_range(est: float, lo: float, hi: float) -> bool:
    return N.in_range(est, lo, hi)


def blocks_for(low_h: float) -> int:
    """The fallback's trigger: six blocks if the time estimate's low end exceeds the budget, else eight."""
    return FALLBACK_BLOCKS if low_h > BUDGET_H else BLOCKS


# ------------------------------------------------------------------ main ----
def main() -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sec = figures()
    out = buf.getvalue()
    missing = sorted(set(N.DECIMAL.findall(sec)) - set(N.DECIMAL.findall(out)))
    if missing:
        raise SystemExit(f"the section states decimals the output does not print: {missing}")
    sys.stdout.write(sec if "--section" in sys.argv[1:] else out)
    return 0


def figures() -> str:
    n = load_n()
    rows, order = n["rows"], n["order"]
    P, B = len(order), N.BLOCKS
    v: dict = {}
    print("# Phase P: predictions and planning figures\n")
    print("Written by `analysis/p_predictions.py`. A derivation, not evidence; every input is named where it "
          "is read.\n")

    # ---- Phase N's estimate of T2's comparison
    d = {(t, b): math.log(rows[(MTP, b, t)]["predicted_n"] / rows[(MTP, b, t)]["predicted_ms"])
         - math.log(rows[(BASE, b, t)]["predicted_n"] / rows[(BASE, b, t)]["predicted_ms"])
         for t in order for b in range(B)}
    pp = [st.mean(d[(t, b)] for b in range(B)) for t in order]
    pb = [st.mean(d[(t, b)] for t in order) for b in range(B)]
    m, se, df = A.combined(pp, pb)
    vp, vb = st.variance(pp) / P, st.variance(pb) / B
    q = A.t_quantile(1 - (1 - N.Q2_LEVEL) / 2, df)
    z = st.NormalDist().inv_cdf(1 - (1 - PRED2_LEVEL) / 2)
    w = z * math.sqrt(2) * se
    v.update(n_est=math.exp(m), n_lo=math.exp(m - q * se), n_hi=math.exp(m + q * se), se=se, vp=vp, vb=vb,
             share=vp / (vp + vb), rep_se=math.sqrt(2 * vb), allow=math.sqrt(2) * se,
             p2_lo=math.exp(m - w), p2_hi=math.exp(m + w), z=z)
    print(f"## Phase N's depth 2 against no speculation, Qwen4 (`{RUN_N}`)\n")
    print(f"- Per-prompt estimate {v['n_est']:.4f}, {lv(N.Q2_LEVEL)} % interval {v['n_lo']:.4f} to "
          f"{v['n_hi']:.4f}.")
    sess = sessions()
    v.update(sess)
    print(f"- Phases A and A2, one build, file and prompts: every depth's gain within {sess['a2_within']} of each "
          f"other. Phase I against Phase N, the build changed: {sess['i_base']} without speculation and "
          f"{sess['i_d2']} at depth 2, so depth 2's gain moved by {sess['i_move']:.4f}.")
    print(f"- se_N {se:.5f} on the log scale; of se_N squared ({se ** 2:.3e}) the prompt term is {vp:.3e} and "
          f"the block term {vb:.1e}, a share of {pct(v['share'])} for the prompts.")
    print(f"- A replication on the same prompts has the two block terms alone: {pct(v['rep_se'], 2)} on the log "
          f"scale. The allowance sqrt(2) se_N is {pct(v['allow'])}.")
    print(f"- Prediction 2's range at {lv(PRED2_LEVEL)} % (z {z:.3f}): {v['p2_lo']:.4f} to {v['p2_hi']:.4f}, "
          f"scored on the estimate rounded half up: {r2(v['p2_lo'])} to {r2(v['p2_hi'])}.\n")
    if not in_range(v["n_est"], v["p2_lo"], v["p2_hi"]):
        raise SystemExit("N's own estimate falls outside the range built around it")

    # ---- Phase N's times, lengths and rates
    tim = {}
    for a in (BASE, MTP):
        rs = [rows[(a, b, t)] for b in range(B) for t in order]
        spans = [x["end"] - x["start"] for x in n["runs"] if x["arm"] == a]
        tim[a] = {"wall": st.mean(r["wall_ms"] for r in rs) / 1000, "n": st.mean(r["predicted_n"] for r in rs),
                  "span_min": st.mean(spans) / 60, "rate": sum(r["predicted_n"] for r in rs)
                  / (sum(r["wall_ms"] for r in rs) / 1000),
                  "decode": sum(r["predicted_n"] for r in rs) / (sum(r["predicted_ms"] for r in rs) / 1000),
                  "whole": sum(r["predicted_n"] for r in rs) / sum(spans),
                  "answer": st.mean(answer_tokens(r) for r in rs),
                  "short": [r for r in rs if answer_tokens(r) < SHORT],
                  "short64": sum(answer_tokens(r) < 2 * SHORT for r in rs)}
    runs = n["runs"]
    gaps = [b["start"] - a["end"] for a, b in zip(runs, runs[1:])
            if a["arm"] in (BASE, MTP, N.arm("qwen4", 3)) and b["arm"] in (BASE, MTP, N.arm("qwen4", 3))]
    if len(gaps) < 4:
        raise SystemExit(f"{RUN_N}: fewer than four consecutive pairs of Qwen4 arm-runs")
    v["over_s"] = st.mean(gaps)
    v["gain_wall"] = tim[MTP]["rate"] / tim[BASE]["rate"]
    v["gain_decode"] = tim[MTP]["decode"] / tim[BASE]["decode"]
    v["gain_whole"] = tim[MTP]["whole"] / tim[BASE]["whole"]
    v["bias"] = v["gain_decode"] / v["gain_whole"]
    print("## Phase N's Qwen4 arms: times, lengths and rates\n")
    print("| arm | request wall s | tokens | arm-run requests min | tok/s over request wall time | "
          "tok/s over decode time | tok/s over the arm-run | answer tokens (estimated) | under 32 | under 64 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for a in (BASE, MTP):
        x = tim[a]
        print(f"| {a} | {x['wall']:.2f} | {x['n']:.0f} | {x['span_min']:.1f} | {x['rate']:.1f} | {x['decode']:.1f} | "
              f"{x['whole']:.1f} | {x['answer']:.0f} | {len(x['short'])} | {x['short64']} |")
    zero = {a: sum(r["n_content_chars"] == 0 and r["finish_reason"] == "length" for r in tim[a]["short"])
            for a in (BASE, MTP)}
    zprompts = {a: len({r["tag"] for r in tim[a]["short"]}) for a in (BASE, MTP)}
    v.update(zero=zero, zprompts=zprompts, tim=tim)
    print(f"\nThe gap between consecutive Qwen4 arm-runs (last answer to first request of the next: stop, start, "
          f"load, warm-up), {len(gaps)} pairs: {v['over_s']:.1f} s ({v['over_s'] / 60:.1f} min).")
    shorts = {a: len(tim[a]["short"]) for a in (BASE, MTP)}
    print(f"Of the responses under {SHORT} answer tokens, "
          + listed(f"{zero[a]} of {shorts[a]}" for a in (BASE, MTP))
          + f" reached the cap with no answer text, on {listed(str(zprompts[a]) for a in (BASE, MTP))} prompts.")
    print(f"MTP's gain over request wall time {v['gain_wall']:.3f}, over decode time {v['gain_decode']:.4f}, over "
          f"the whole arm-run {v['gain_whole']:.4f}; their ratio, the bias toward 1 in F3 and F4: "
          f"{v['bias']:.3f}.\n")
    v["long_prompts"] = len({t for (a, b, t), r in rows.items() if a == BASE and r["prompt_n"] > 512})
    v["prompt_max"] = max(r["prompt_n"] for (a, b, t), r in rows.items() if a == BASE)
    v["prompt_min"] = min(r["prompt_n"] for (a, b, t), r in rows.items() if a == BASE)
    tail_code = 0
    for t in reversed(order):
        if not t.startswith("he"):
            break
        tail_code += 1
    v["tail_code"] = tail_code
    print(f"Prompt tokens without speculation: {v['prompt_min']} to {v['prompt_max']}; prompts over 512 tokens: "
          f"{v['long_prompts']}. The file's last {tail_code} prompts are HumanEval's.\n")

    # ---- the collapse detector over N
    hits = []
    acc_max = {}
    for (a, b, t), r in sorted(rows.items()):
        c = collapse(r)
        tm = r.get("timings") or {}
        dn = tm.get("draft_n") or 0
        if dn >= ACC_MIN_DRAFTED:
            acc_max[a] = max(acc_max.get(a, 0), (tm.get("draft_n_accepted") or 0) / dn)
        if c:
            text = (r.get("reasoning_content") or "") + (r.get("content") or "")
            hits.append((a, t, b, c, repeat_unit(tail(text, r["predicted_n"]))))
    v["hits"], v["acc_max"] = hits, acc_max
    print(f"## The collapse detector over Phase N's {len(rows):,} responses\n")
    for a in sorted({h[0] for h in hits}):
        hs = [h for h in hits if h[0] == a]
        print(f"- {a}: {len(hs)} by the {hs[0][3]} rule, at {', '.join(sorted({h[1] for h in hs}))}, "
              f"unit {hs[0][4]!r}")
    for a, x in sorted(acc_max.items()):
        print(f"- highest acceptance over {ACC_MIN_DRAFTED} or more drafted tokens, {a}: {x:.4f}")
    q4hits = [h for h in hits if h[0] in (BASE, MTP, N.arm("qwen4", 3))]
    if q4hits:
        raise SystemExit("the detector fires on Qwen4's responses in Phase N; its thresholds are fixed against them")
    print()

    # ---- the kernel crossings
    rec = rows_record()
    prods = products(rec)
    v["tensors"] = rec["tensor_count"]
    qual = [x for x in prods if not x["expert"] and x["ne00"] >= ROW_MIN and DENSE_FEW.get(x["type"])]
    print(f"## Products that may leave MMVQ (`{ROWS}`, {rec['tensor_count']} tensors over both files)\n")
    print("| pass | arm | in flight | width | leaves MMVQ |")
    print("|---|---|---|---|---|")
    cross = {}
    for spec in (False, True):
        for lvl in LEVELS:
            c = crossing(prods, spec, lvl)
            cross[(spec, lvl)] = c
            for p, xs in c.items():
                if widths(spec, lvl)[p]:
                    print(f"| {p} | {'MTP' if spec else 'no speculation'} | {lvl} | {widths(spec, lvl)[p]} | "
                          f"{counted(xs)} |")
    v["cross"], v["qual"] = cross, qual
    by = {}
    for x in qual:
        k = (x["type"], "MTP layer" if x["mtp"] else "main layers")
        by[k] = by.get(k, 0) + 1
    v["qual_by"] = by
    print("\nQualifying dense products (rows of 2,048 values or more, a type with a few-row width): "
          + "; ".join(f"{t} {where} {n}" for (t, where), n in sorted(by.items())) + "\n")

    # ---- D3: the aggregate factors and the spread
    d3 = load_d3()
    f4 = st.mean(d3["rate"]["baseline-c4"]) / st.mean(d3["rate"]["baseline"])
    v.update(d3_1=st.mean(d3["rate"]["baseline"]), d3_4=st.mean(d3["rate"]["baseline-c4"]), f4=f4, f2=math.sqrt(f4))
    sd3, vals = d3_block_sd(d3)
    sd36 = qwen36_sd()
    v.update(sd3=sd3, sd36=sd36)
    print(f"## D3 (`{RUN_D3}`, `{D3_REPORT}`)\n")
    retried = sorted(f"{a} block {b} ({n})" for (a, b), n in d3["attempt"].items() if n != "first")
    print(f"- Each block's arm-run is its first attempt or, if that crashed, its retry, as D3's report reads them; "
          f"retries read: {listed(retried) if retried else 'none'}.")
    print(f"- Whole-arm-run aggregate rate without speculation over {BLOCKS} blocks: {v['d3_1']:.2f} tok/s at one "
          f"in flight, {v['d3_4']:.2f} at four; factor {f4:.2f} at four, its geometric midpoint {v['f2']:.2f} at two.")
    print(f"- Depth 2's per-block ratios at four in flight, rates while full, {', '.join(f'{x:.4f}' for x in vals)}: "
          f"per-block SD of the log {pct(sd3, 2)}. qwen3.6's at four in flight: {pct(sd36)}.\n")

    # ---- the probability table and half-widths
    tc7 = A.t_quantile(1 - (1 - F_LEVEL) / 2, BLOCKS - 1)
    tc5 = A.t_quantile(1 - (1 - F_LEVEL) / 2, FALLBACK_BLOCKS - 1)
    v.update(tc7=tc7, tc5=tc5, hwf=tc7 / math.sqrt(BLOCKS))
    print(f"## Family F at {BLOCKS} blocks, {lv(F_LEVEL)} %\n")
    print(f"- t {tc7:.3f} at {BLOCKS - 1} df ({tc5:.3f} at {FALLBACK_BLOCKS - 1}); the half-width on the log "
          f"scale is {v['hwf']:.2f} times the per-block SD: {pct(v['hwf'] * sd3, 2)} at {pct(sd3, 2)}, "
          f"{pct(v['hwf'] * sd36)} at {pct(sd36)}, {pct(v['hwf'] * ASSUMED_SD)} at the {pct(ASSUMED_SD, 0)} "
          "assumed.")
    tab = {(g, s): p_faster(g, s, BLOCKS, F_LEVEL) for g in TABLE_GAINS for s in (sd3, sd36)}
    need = {s: gain_for(VERDICT_P, s, BLOCKS, F_LEVEL) for s in (sd3, sd36)}
    v.update(tab=tab, need=need)
    print(f"\nThe probability of a \"faster\" verdict (noncentral t, {BLOCKS - 1} df):\n")
    print(f"| true gain | per-block SD {pct(sd3, 2)} | per-block SD {pct(sd36)} |")
    print("|---|---|---|")
    for g in TABLE_GAINS:
        print(f"| {g:.2f} | {prob(tab[(g, sd3)])} | {prob(tab[(g, sd36)])} |")
    print(f"\nA probability of {VERDICT_P} needs a true gain of {need[sd3]:.3f} at {pct(sd3, 2)} and {need[sd36]:.3f} "
          f"at {pct(sd36)}.")
    v["pilot_rate"] = 1 - (1 - PILOT_LEVEL) ** (1 / PILOT_LONG)
    v["pilot_acc"] = n_pilot_acceptance()
    print(f"\nThe pilot's acceptance floor, from `analysis/n_predictions_output.md`: Qwen4 accepted "
          f"{v['pilot_acc']['share']} of drafted tokens over the first {PILOT_PROMPTS} prompts in Phase I at depth 2, "
          f"{v['pilot_acc']['half']} of which is {v['pilot_acc']['floor']}.")
    print(f"\n{PILOT_LONG} requests without a crash rule out, at {lv(PILOT_LEVEL)} %, a per-request crash rate "
          f"above {v['pilot_rate']:.3f}.\n")

    # ---- time
    base, mtp = tim[BASE], tim[MTP]
    req = P * base["n"]
    rows_t = {}
    rows_t["1 on none"] = (base["span_min"], base["span_min"])
    rows_t["1 on MTP"] = (mtp["span_min"], mtp["span_min"])
    off_lo = P * base["answer"] / base["rate"] / 60
    off_hi = P * base["n"] / base["rate"] / 60
    rows_t["1 off none"] = (off_lo, off_hi)
    rows_t["1 off MTP"] = (off_lo / v["gain_wall"], off_hi / v["gain_wall"])
    for lvl, fac in ((2, v["f2"]), (4, f4)):
        agg = base["rate"] * fac
        t_none = req / agg / 60 + TAIL_SHARE * CAP / (agg / lvl) / 60
        rows_t[f"{lvl} none"] = (t_none, t_none)
        rows_t[f"{lvl} MTP"] = (t_none / GAIN_ASSUMED[lvl], t_none / GAIN_ASSUMED[lvl])
    over = BLOCKS * v["over_s"] / 60
    lo_b = sum(x[0] for x in rows_t.values()) + over
    hi_b = sum(x[1] for x in rows_t.values()) + over
    v.update(rows_t=rows_t, over_b=over, lo_b=lo_b, hi_b=hi_b, lo_h=BLOCKS * lo_b / 60, hi_h=BLOCKS * hi_b / 60,
             lo6=FALLBACK_BLOCKS * lo_b / 60, hi6=FALLBACK_BLOCKS * hi_b / 60, req=req)
    v["blocks"] = blocks_for(v["lo_h"])
    print("## Time\n")
    print("| arm-run | minutes, low | minutes, high |")
    print("|---|---|---|")
    for k, (a, b) in rows_t.items():
        print(f"| {k} | {a:.1f} | {b:.1f} |")
    print(f"| stop, start and warm-up, {BLOCKS} arm-runs | {over:.1f} | {over:.1f} |")
    print(f"\nInputs: N's tokens over request wall time {base['rate']:.1f} tok/s; its mean response "
          f"{base['n']:.0f} tokens and answer {base['answer']:.0f}; its MTP gain over request wall time "
          f"{v['gain_wall']:.3f}; D3's factors {v['f2']:.2f} and {f4:.2f}; the assumed MTP gains "
          f"{GAIN_ASSUMED[2]:.2f} and {GAIN_ASSUMED[4]:.2f}; a tail of {TAIL_SHARE} of a {CAP:,}-token "
          "response at the level's per-stream rate.")
    print(f"Per block {lo_b:.1f} to {hi_b:.1f} min; {BLOCKS} blocks {v['lo_h']:.1f} to {v['hi_h']:.1f} h, "
          f"{FALLBACK_BLOCKS} blocks {v['lo6']:.1f} to {v['hi6']:.1f} h, a saving of "
          f"{v['lo_h'] - v['lo6']:.1f} to {v['hi_h'] - v['hi6']:.1f} h. Blocks run: {v['blocks']}.\n")
    if v["blocks"] != BLOCKS:
        raise SystemExit("the time estimate's low end is past the budget: the section is written for eight blocks")

    # ---- schedule
    sched = schedule()
    bad = balance_problems(sched)
    if bad:
        raise SystemExit("the schedule is not balanced: " + "; ".join(bad))
    print(f"## The blocks (seed {SEED})\n")
    for i, r in enumerate(sched, 1):
        print(f"{i}. " + ", ".join(f"`{a}`" for a in r))
    print()

    print("## Registered constants\n")
    print(f"- Family T {lv(T_LEVEL)} %, family F {lv(F_LEVEL)} %; prediction 2 at {lv(PRED2_LEVEL)} %.")
    print(f"- Collapse: the last {TAIL_TOKENS} tokens; a unit of 1 to {UNIT_MAX} characters over {RUN_CHARS} "
          f"or more; acceptance at least {ACC_COLLAPSE} over at least {ACC_MIN_DRAFTED} drafted tokens.")
    print(f"- Family T: {MIN_BLOCKS} of {BLOCKS} blocks a prompt, at most {MAX_OUT} prompts out; known negative "
          f"{pct(KN_SHARE, 0)}; F: {F_MIN_BLOCKS} blocks.\n")

    preds = predictions(v)
    print("## Predictions, as registered\n")
    print("\n".join(preds) + "\n")
    return section(v, preds)


def predictions(v: dict) -> list[str]:
    return [
        "1. The known negative holds for the four 1-in-flight arms.",
        f"2. T2: depth 2 is faster than no speculation with thinking on, and its estimate rounds to "
        f"{r2(v['p2_lo'])} to {r2(v['p2_hi'])}.",
        "3. T1: depth 2 is faster than no speculation with thinking off.",
        "4. T3: no direction is predicted.",
        "5. F1 and F2: depth 2 is faster than no speculation at two and at four in flight.",
        "6. F4: the gain at four in flight is below the gain at one (its interval below 1).",
        "7. F3: the gain at two in flight is below the gain at one (its interval below 1).",
    ]


def section(v: dict, preds: list[str]) -> str:
    tim, b4 = v["tim"], v["cross"]
    base = tim[BASE]
    qb = v["qual_by"]
    hits36 = sorted({(h[0], h[1], h[3]) for h in v["hits"]})
    rep = [h for h in hits36 if h[2] == "repeat"]
    acc = [h for h in hits36 if h[2] == "acceptance"]
    rt = v["rows_t"]
    issues = {i: (s, dt) for i, s, dt in ISSUES}
    units = [
        HEADING,
        "Registered 2026-12-17, after Phase N's results and before any Phase P data: no Phase P run, smoke "
        "test or pilot had taken place when this was first committed, and no server of this build had run "
        "with more than one slot or with thinking off on this host. The harness is written after this text; "
        "what it must do is listed under \"What the harness must do\". Every planning figure below is printed "
        "by `analysis/p_predictions.py`, whose output is `analysis/p_predictions_output.md`, and `python3 "
        "analysis/p_predictions.py --section` prints this section whole. The row length and type of every "
        f"tensor of Qwen4's new file are read from its GGUF headers by `{ROWS_SCRIPT}`, whose record is "
        f"`{ROWS}`. Any later revision is listed at the end of this section with what had run by then.",
        "**Why.** Every phase so far but D2 and D3, which ran the old file on an older build, ran Qwen4 with "
        "thinking on and one request at a time. Phase N measured the new file's MTP gain at depth 2 on "
        "build 4897f076 one request at a time. This phase asks what that gain becomes with thinking off, and "
        "with two and four requests in flight.",
        "**Questions.** On Phase N's build, file and argv, at stock clocks and 420 W, on Phase H's 100 "
        f"prompts with responses of up to {CAP:,} tokens, streamed:",
        "1. T1: MTP at depth 2 against no speculation with thinking off, one request at a time: thinking "
        "off's gain.",
        "2. T2: the same with thinking on, Phase N's comparison in a new session.",
        "3. T3: T1's ratio over T2's, whether MTP gains more or less when the model answers without "
        "reasoning first.",
        "4. F1 and F2: MTP at depth 2 against no speculation in the aggregate rate with two and with four "
        "requests in flight.",
        "5. F3 and F4: F1's and F2's ratio over the same ratio at one request in flight.",
        "None of the answers changes a setting of later phases (Decision).",
        f"**The build, the file and the server.** Phase N's: upstream llama.cpp at {BUILD_COMMIT}, its "
        "build record and checks as Phase N's section and its addendum give them, and Qwen4's new file, the "
        "two files Phase N's section names with their sha256 and sizes. Every arm runs Phase N's argv for "
        f"its Qwen4 arm of the same speculation (no speculation, or depth 2), with `-c {CTX}` and "
        f"`--parallel 1` at one request in flight. An arm at N in flight adds `--parallel N -cb` and runs "
        f"`-c {CTX}N`, so every slot keeps {CTX:,} tokens, D3's form. No arm passes `-kvu` or "
        "`--kv-unified-per-slot`: with an explicit `--parallel` this build keeps a separate cache for each slot "
        "(`common/common.h` 607, `tools/server/server.cpp` 154).",
        "**Arms.** Eight, in one invocation of the driver:",
        f"- `{arm(False)}` and `{arm(True)}`: Phase N's two Qwen4 arms, one request in flight, thinking on.",
        f"- `{arm(False, think=False)}` and `{arm(True, think=False)}`: the same servers, thinking off.",
        f"- `{arm(False, 2)}` and `{arm(True, 2)}`: two requests in flight, thinking on.",
        f"- `{arm(False, 4)}` and `{arm(True, 4)}`: four requests in flight, thinking on.",
        "Each arm-run starts its own server. Thinking is set per request, but an arm-run is one treatment, "
        "so no server serves both states.",
        "**Thinking off.** Each request of a `-think0` arm carries `chat_template_kwargs "
        "{\"enable_thinking\": false}` (D2's method); the other arms carry no template variable, as in "
        "Phase N. Whether it took effect is read from each response's reasoning text, never from the "
        "prompt: a thinking-off request that returns reasoning text is left out with its prompt (Rules), "
        "and a thinking-on request with none is listed.",
        "**Requests in flight.** Every arm-run sends all 100 prompts once, in the file's order, from one "
        "queue that N client workers draw from; a worker sends its next request when its last one has "
        "ended. Worker w names slot w in every request (`\"id_slot\": w`), its id set once per thread by "
        "the pool's initializer, so the record holds each request's slot. The server log's per-slot "
        "`processing task` lines must agree with the records' counts per slot. The warm-up is N requests "
        "at once, one a slot, so every slot has served a request before the measured ones. An arm-run "
        "whose client never had N requests in flight is refused. A request whose first streamed token "
        f"comes later than {SLOW_FIRST} times its level's median is listed.",
        "**What this build does with more than one slot.** Speculation stays on: one MTP context serves "
        "every slot (`tools/server/server-context.cpp` 1540-1543, 1568-1575). Each slot drafts for "
        "itself, but every drafting slot's step is decoded in one batch (`common/speculative.cpp` 2275 "
        "onwards), the target verifies every slot's tokens in one batch, and acceptance and rollback are "
        "per slot. After every target decode the server passes the whole batch, all slots' tokens, to the "
        f"MTP context (`{SOURCES['catch_up_call'][0]}` {SOURCES['catch_up_call'][1]}), and "
        "`process()` runs it as one batch with no outputs. Upstream issues read on 2026-12-17: "
        f"#33673 ({issues['33673'][0]} since {issues['33673'][1]}), an illegal memory access under CUDA with "
        "MTP at depth 2 or more on this architecture, first reported with two slots, later with one, "
        "reproduced on a host with an RTX 3090 among its cards, with no fix merged; "
        f"#34920 ({issues['34920'][0]} since {issues['34920'][1]}), Qwen4 collapsing into a repeated "
        "character under `-np 4 -kvu` once prompts pass one ubatch, at a commit this build holds; "
        f"#30368 ({issues['30368'][0]} since {issues['30368'][1]}), MTP with `--kv-unified` and more than "
        f"one slot failing on Metal; #34922 ({issues['34922'][0]} since {issues['34922'][1]}), one slot's "
        f"decode stalling while another prefills a long prompt. Of Phase H's prompts {v['long_prompts']} "
        f"pass {512} tokens on Qwen4 (Phase N: {v['prompt_min']} to {v['prompt_max']}).",
        f"**Schedule.** One {BLOCKS} x {BLOCKS} Williams square, {WORDS[BLOCKS]} blocks: the runner's rows "
        "over the arms in the order listed above (`bench/retest_runner.py`, `williams_square`), shuffled "
        f"with Python's `random.Random({SEED})`, a seed no earlier phase or draft uses. "
        "`analysis/p_predictions_output.md` lists the blocks. The square balances position and first-order "
        "carryover over all eight arms, between levels too, which F3 and F4, contrasts within blocks, need. "
        f"If the time estimate's low end (Cost) were past {BUDGET_H:.0f} h the phase would run "
        f"{WORDS[FALLBACK_BLOCKS]} blocks of the square; it is not, so it runs {WORDS[BLOCKS]}.",
        "**Rules.** Phase N's \"Rules\", with Phase I's retry rounds, crash classes P, D and O and crash "
        "rule, apply, each MTP arm tested against its own baseline at the same level and thinking state, "
        "with these changes:",
        "- The runner resends a request on a new server one request at a time, so with an arm at two or four "
        "in flight in the run no request is resumed, at any level: a crashed arm-run is run again whole, in "
        "the retry rounds, as in D3. A retried arm-run is compared with its own block's baseline at the same level, "
        "and the report lists every retried block. At two and four in flight a `Drafts may degrade` line, which "
        "names no task, makes the arm-run not count; it is listed and run again in the retry rounds like a "
        "crashed one, and the report gives the number of such arm-runs per arm.",
        "- At two and four in flight a crash is one event per server instance, however many requests it "
        "ends, and its exposure is the prompt tokens of every request sent in that attempt. It is classed "
        "by the server instance: O if any Xid other than a lone 109 appears, or a CUDA error line, with or "
        "without a lone Xid 109, or any other fault Phase I's class O lists (an abort or signal without an "
        "Xid, an HTTP error from a live server, a server not ready within 300 s with no Xid 109); otherwise, "
        "with a lone Xid 109, P if any request in flight at the crash lacks its `n - 4` line or none is in "
        "flight, and D if there are requests in flight and every one has it. A request is in flight when the "
        "server log shows its task launched and not finished: a warm-up request is one, and a request the "
        "client has sent that the log does not show is not. With none in flight, as at startup before any "
        "warm-up, the crash is P, as Phase I's runner classed every crash before a measured request: it "
        "read the `n - 4` line only for measured requests. Here a warm-up request in flight is classed by its "
        "own `n - 4` line, so a crash during the warm-up can be D, where Phase I's runner would have made it "
        "P; its prompt tokens add nothing to the exposure, as in Phase I. A kernel log "
        "that cannot be read at a crash makes it O, and the report flags the crash; it is left out of a baseline's "
        "count, as in Phase I. Here a CUDA error line beside a lone Xid 109 is O, where Phase I would class it P or D, "
        "since at two and four in flight it cannot be tied to one request. P counts against no arm, D and O "
        "against the arm, as in Phase I. A crash with #33673's signature is reported with that reference.",
        f"- A request unanswered within {HANG_S} s while its server lives is a hang, the same rule as Phase "
        "I's.",
        "- A prompt is left out of every comparison of family T if any counted request for it fails Phase "
        "A's 32-token or ending rule (Phase N's rule), or if a thinking-off request for it returns reasoning "
        f"text. Each comparison needs, for each prompt kept, {MIN_BLOCKS} of the {BLOCKS} blocks in which "
        f"every request it uses counted; with more than {MAX_OUT} of the 100 prompts left out for any of "
        "these reasons or short of blocks, it is not judged. Family F counts every request and leaves none "
        f"out; F1 and F2 are judged only with at least {F_MIN_BLOCKS} blocks counted for both arms, F3 and "
        f"F4 only with {F_MIN_BLOCKS} blocks common to their arms and every arm judged.",
        "- An arm failing the crash rule is not judged, nor any comparison that uses it.",
        "No verdict is computed from a run that Phase N's rules would refuse, read with this section's "
        "arms; and none but the known negative's when the known negative fails or is not judged.",
        "**Collapse.** There is no known negative at two and four in flight, and a collapse, a response "
        "repeating itself to the cap with acceptance near 1, raises MTP's rate. A response collapses when, "
        f"in its last {TAIL_TOKENS} tokens, a unit of 1 to {UNIT_MAX} characters repeats without a break "
        f"over at least {RUN_CHARS} characters, or when it accepted at least {ACC_COLLAPSE} of at least "
        f"{ACC_MIN_DRAFTED} drafted tokens. The records keep no token text, so the last {TAIL_TOKENS} "
        f"tokens are the last `len(text) x {TAIL_TOKENS} / predicted_n` characters of the reasoning and the "
        "answer joined. The thresholds are fixed against Qwen4's 1,800 responses in Phase N, where neither "
        "rule fires (highest acceptance over that many drafted tokens "
        f"{v['acc_max'][MTP]:.4f} at depth 2 and {v['acc_max'][N.arm('qwen4', 3)]:.4f} at depth 3). In "
        "Qwen3.6's both fire, each on one prompt in all six blocks: the repeat rule on its baseline at "
        f"`{rep[0][1]}`, a greedy loop without speculation, and the acceptance rule at depth 2 on "
        f"`{acc[0][1]}` ({v['acc_max'][N.arm('qwen36', 2)]:.4f}), an answer that copies the prompt. A "
        "collapse at two or four in flight is the model's own loop, listed and not counted, only if the same "
        "prompt also collapses in the same way in the 1-in-flight thinking-on responses "
        f"(`{arm(False)}` or `{arm(True)}`) in at least one block: the same rule, and for the repeat rule a "
        "unit equal up to rotation (one is a cyclic shift of the other); for the acceptance rule only "
        f"`{arm(True)}` can supply the evidence, since a baseline drafts nothing. One that appears in the "
        "baseline at the same level but not at one in flight counts. Every collapse in an MTP arm is listed "
        "with its arm-run, and F1 to F4 are given with and without the arm-runs that hold a counted one; an "
        "F is judged only if no counted collapse occurred in its MTP arm.",
        "**Analysis.** Families, Bonferroni within each, none across them:",
        f"- **Known negative:** Phase N's, over the four arms at one request in flight: a pair of arm and "
        f"prompt is judged with at least {MIN_BLOCKS} blocks in which its request counted and differs when "
        f"its texts are not all the same; it holds when at most {pct(KN_SHARE, 0)} of the judged pairs "
        f"differ, and is not judged when more than {MAX_OUT} prompts of an arm are not. At two and four in "
        "flight a request's batch partners change between blocks, so the text need not repeat: the share of "
        "prompts whose text is the same in every block, and the same as the arm's at one in flight, is "
        "described.",
        f"- **T** ({lv(T_LEVEL)} %, three comparisons): T1, T2 and T3 by Phase H's estimator, as Phase N: "
        "each request's decode rate `predicted_n / predicted_ms`, the log ratio of two arms' requests for a "
        "prompt in one block, averaged over blocks and then over prompts, with Phase A's prompt and block "
        "terms; T3 per prompt and block over the blocks in which all four requests counted. Faster, slower, "
        "or not shown.",
        f"- **F** ({lv(F_LEVEL)} %, four comparisons): the arm-run is the unit, since requests in flight "
        "share verification batches. Its measure is D3's rate while the server is full (`analysis/"
        "d_report.py`, `full_load_window`): tokens from the first request sent until the queue is empty and "
        "the first worker goes idle, over that time, a request still running then counted as if its tokens "
        "came evenly over its decode time. For each block, the log ratio of MTP's rate to no speculation's "
        "at the same level; the mean over blocks with a t-interval on blocks - 1 degrees of freedom, which "
        "holds for these 100 prompts. F3 and F4 divide by the same ratio at one in flight, read as the whole "
        "arm-run's rate, prompt processing and the gaps between requests included (D3's choice), whose "
        "window is the arm-run. That time is unmasked at one in flight and partly masked at two and four, "
        f"which moves F3 and F4 toward 1: in Phase N MTP's gain over decode time was {v['gain_decode']:.4f} "
        f"and over the whole arm-run {v['gain_whole']:.4f}, a factor of {v['bias']:.3f}.",
        "- **Thinking off against thinking on**, the rates themselves: described, not judged. The two "
        "generate different text of different length, and a decode rate falls with context length, so a "
        "verdict would be about length. Described: the no-speculation rates off over on, per prompt and over "
        "the first k tokens of both responses (k the fewer, Phase N's reading); the lengths; the time to the "
        "first answer chunk with thinking on against the whole time with thinking off.",
        "Described, not judged: each request's own decode rate at two and four in flight, per prompt and "
        "pooled, a rate that depends on its batch partners, which the queue order sets (the file's last "
        f"{v['tail_code']} prompts are HumanEval's, so the last requests of every arm-run share batches "
        "mostly with code prompts); per arm-run, the window's share of the arm-run's time, the tokens "
        "interpolated at its end and the queue order that ran; the whole arm-run's rate, tail included; "
        "acceptance by draft position, tokens a step and step cost; requests per slot; peak memory; clocks "
        "and power in decode windows; crashes by arm, class and server instance with their exposure; every "
        "Xid line; and Phase N's grading of GSM8K and HumanEval for all eight arms, each MTP arm's passes at "
        "two and four in flight beside its baseline's at the same level.",
        f"**Where the kernels change.** Read in the build at {BUILD_COMMIT[:8]}. An expert product leaves "
        f"MMVQ above {MMVQ_MAX} tokens for every type this file's experts use "
        f"(`{SOURCES['mmvq_max'][0].split('/')[-1]}` {SOURCES['mmvq_max'][1]}, "
        f"`{SOURCES['mmid'][0].split('/')[-1]}` {SOURCES['mmid'][1]}, "
        f"`{SOURCES['mmid_few'][0].split('/')[-1]}` {SOURCES['mmid_few'][1]}). A dense product with rows of "
        f"{ROW_MIN:,} values or more goes to the few-row MMQ from a width of its type "
        f"(`{SOURCES['dense_few'][0].split('/')[-1]}` {SOURCES['row_min'][1]} and {SOURCES['dense_few'][1]}, "
        f"`{SOURCES['dense_dispatch'][0].split('/')[-1]}` {SOURCES['dense_dispatch'][1]}): "
        + listed(f"{t} from {w}" for t, w in sorted(DENSE_FEW.items(), key=lambda x: (x[1], x[0]))) + ". In "
        f"`{ROWS}` ({v['tensors']} tensors over both files) the dense products that qualify are "
        + listed(f"{n} {t} in the {where}" for (t, where), n in sorted(qb.items())) + ". A verification "
        f"batch carries {DEPTH + 1} tokens a sequence, the catch-up as many, a draft step one row a "
        "sequence; the catch-up computes the MTP layer before the output selection, so not "
        "`nextn.hc_head_down` or `output.weight` "
        f"(`{SOURCES['after_selection'][0].split('/')[-1]}` {SOURCES['after_selection'][1]}). What leaves "
        "MMVQ: "
        + "; ".join(
            f"{'MTP' if s else 'no speculation'} at {lvl}, "
            + ", ".join(f"{p} {counted(xs)}" for p, xs in b4[(s, lvl)].items() if widths(s, lvl)[p])
            for s in (False, True) for lvl in LEVELS)
        + ". So the baseline at four and MTP at every level change kernels for some products, and F1 to F4 "
        "each compare arms whose kernels differ in different products; described, not tested.",
        "**Decision.** None. The README's settings for thinking off and requests in flight, the old file at "
        "depth 1, stand; this phase does not run the old file. The README reports each verdict as a "
        "statement about the new file at depth 2 on this build.",
        "**Predictions.** From `analysis/p_predictions.py`, a derivation and not evidence; the numbered list "
        "below is printed there word for word. Prediction 2's range is Phase N's estimate, "
        f"{v['n_est']:.4f}, times exp(+/- z sqrt(2) se_N) at {lv(PRED2_LEVEL)} %, with se_N "
        f"{v['se']:.5f} from Phase N's records: {v['p2_lo']:.4f} to {v['p2_hi']:.4f}. Phase N's interval is "
        "not used as the range: it is wide for the prompt term, which this phase shares with Phase N, and "
        "says nothing of a session effect. Of se_N squared the prompts are "
        f"{pct(v['share'])}, so a replication's own error is about {pct(v['rep_se'], 2)}; sqrt(2) se_N, "
        f"{pct(v['allow'])}, is an allowance for the session and its context. Phases A and A2, one build, "
        f"file and prompts, gave gains within {v['a2_within']} of each other at every depth; Phase I against "
        f"Phase N, a build change in it, moved depth 2's gain by {v['i_move']:.4f}. The allowance is kept because this square, "
        "with arms in flight and thinking off between Phase N's two arms, is not Phase N's. Predictions 3 "
        "and 5 to 7 are directions from D2 and D3, which ran the old file on another build; D3's numbers "
        "enter no prediction. With "
        f"{WORDS[BLOCKS]} blocks at {lv(F_LEVEL)} %, a \"faster\" verdict at two or four in flight comes "
        f"with probability {VERDICT_P} at a true gain of {v['need'][v['sd3']]:.3f} if the per-block spread is "
        f"D3's ({pct(v['sd3'], 2)}) and of {v['need'][v['sd36']]:.3f} if it is qwen3.6's at four in flight "
        f"({pct(v['sd36'])}); at that spread prediction 5 holds only above a gain of "
        f"{v['need'][v['sd36']]:.3f}. The output lists the probabilities at gains from "
        f"{TABLE_GAINS[0]:.2f} to {TABLE_GAINS[-1]:.2f}.",
        *preds,
        "Prediction 1 is scored on the counts, whatever the families give. Any other prediction is not "
        "scored when a comparison it uses is not judged or gives no verdict, or when it involves an arm "
        "that fails the crash rule; prediction 2's range is scored as in Phase N, on the point estimate "
        "rounded half up to two decimals, and a direction on the verdict.",
        f"**Size and precision.** Family F's half-width on the log scale is {v['hwf']:.2f} times the "
        f"per-block SD of the log ratio (t {v['tc7']:.3f}, {BLOCKS - 1} degrees of freedom; "
        f"{v['tc5']:.3f} at {FALLBACK_BLOCKS - 1}): {pct(v['hwf'] * v['sd3'], 2)} at D3's spread, "
        f"{pct(v['hwf'] * v['sd36'])} at qwen3.6's, and {pct(v['hwf'] * ASSUMED_SD)} at the "
        f"{pct(ASSUMED_SD, 0)} assumed for an interaction, as D3 assumed. Of family T, T2 is Phase N's "
        "comparison on the same prompts, whose half-width that section gives; T1 and T3 have none from Phase "
        "N, which ran no arm with thinking off.",
        f"**Cost.** From Phase N's Qwen4 arms: an arm-run's requests took {rt['1 on none'][0]:.1f} min "
        f"without speculation and {rt['1 on MTP'][0]:.1f} min at depth 2, and {v['over_s']:.1f} s passed "
        "between one arm-run's last answer and the next one's first request. With thinking off the 100 "
        f"responses are bounded by Phase N's answers ({base['answer']:.0f} tokens on average, estimated by "
        f"their share of answer characters) and its whole responses ({base['n']:.0f}), at its "
        f"{base['rate']:.1f} tok/s: {rt['1 off none'][0]:.1f} to {rt['1 off none'][1]:.1f} min, and at "
        f"depth 2 that over its gain of {v['gain_wall']:.3f}, {rt['1 off MTP'][0]:.1f} to "
        f"{rt['1 off MTP'][1]:.1f} min. At two and four in flight the rate is Phase N's times D3's "
        f"aggregate factor without speculation, {v['f2']:.2f} at two (the geometric midpoint of 1 and "
        f"{v['f4']:.2f}, two lying midway between one and four on a log scale) and {v['f4']:.2f} at four, "
        f"plus a tail of {TAIL_SHARE} of a {CAP:,}-token response at the level's rate a stream: "
        f"{rt['2 none'][0]:.1f} and {rt['4 none'][0]:.1f} min; at depth 2 these over assumed gains of "
        f"{GAIN_ASSUMED[2]:.2f} and {GAIN_ASSUMED[4]:.2f}, {rt['2 MTP'][0]:.1f} and {rt['4 MTP'][0]:.1f} "
        "min. D3's numbers enter this estimate only. A block takes "
        f"{v['lo_b']:.1f} to {v['hi_b']:.1f} min and the run {v['lo_h']:.1f} to {v['hi_h']:.1f} h; "
        f"{WORDS[FALLBACK_BLOCKS]} blocks would take {v['lo6']:.1f} to {v['hi6']:.1f} h. The high end "
        "takes thinking-off responses as long as thinking-on ones. The build's checks, the pilot, crashes "
        "and retries add to it.",
        "**Load pilot.** Before the run, `D_PILOT=load-p1`, with the offsets at 0, starts each of the eight "
        "arms once with the run's argv and request bodies, warms it up and sends the first "
        f"{WORDS[PILOT_PROMPTS]} prompts, and each MTP arm at two and four in flight {PILOT_LONG} further "
        "prompts, those with the longest responses in Phase N, sent for crashes only. A check then confirms "
        "Phase N's pilot checks for every arm, except that each `-think0` arm's first prompt, rendered with "
        "the template variable (`/apply-template`), ends with an empty think block and its responses carry "
        "no reasoning text, in place of Phase N's opening and reasoning checks; and the acceptance check "
        f"holds each MTP arm, the `-think0` and the in-flight arms too, over its first {WORDS[PILOT_PROMPTS]} "
        f"prompts to Phase N's floor at depth 2: at least {v['pilot_acc']['floor']}, {v['pilot_acc']['half']} "
        f"times Qwen4's {v['pilot_acc']['share']} over the same prompts in Phase I. It also confirms "
        "that each arm at N in flight logs N slots of "
        f"{CTX:,} tokens and no unified cache, that its client reached N requests in flight over its pilot "
        "requests after the warm-up, the further prompts included where the arm sends them (over the "
        "warm-up only for an arm that sends none), that its slots' counts match the log, that the kernel log "
        "can be read, that no response collapses but by Collapse's exemption (the same prompt "
        "collapsing in the same way in the 1-in-flight thinking-on responses of the pilot or of Phase N, "
        "whose arms these are), and that peak memory stays at least "
        f"{N.MARGIN_MIB} MiB under the {N.CUDA_MIB:,} MiB CUDA reports. It keeps counts and the checks' "
        f"outcomes, not the timings of a request. {PILOT_LONG} requests without a crash rule out, at "
        f"{lv(PILOT_LEVEL)} %, only a per-request crash rate above {v['pilot_rate']:.3f}, so a clean pilot "
        "does not show #33673 absent. A failed check is a fault of the harness: it is repaired and the pilot "
        "run again. A crash, a counted collapse or a server that does not start with more than one slot is not "
        "retried past: this phase then does not run as registered, and a dated revision is registered "
        "before any Phase P data.",
        "**What the harness must do.** Beyond what Phase N's harness does:",
        "- `D_RUN=p1` and `D_PILOT=load-p1` in `bench/run_d.sh`, the eight arms in one 8 x 8 Williams "
        f"square, seed {SEED}, the blocks checked against `analysis/p_predictions_output.md`'s.",
        "- A thinking state per arm, the `-think0` suffix, in place of the run-wide `BENCH_THINK`; and Phase "
        "P's own branch of the runner's checks for `BENCH_PROMPTS=h100`, which now refuse `-c<N>` arms, "
        "thinking off and a run without resume, keeping every other part of Phase N's argv and refusing "
        "`-kvu` and `--kv-unified-per-slot`.",
        "- Streamed requests at N in flight, with Phase N's stream records (the first token, the first "
        "answer chunk and the last reasoning chunk), where the runner's `-c<N>` path now sends unstreamed "
        "requests.",
        "- The worker's slot: an id set by the pool's initializer, sent as `id_slot` and recorded per row; "
        "the log's per-slot counts matched against the rows.",
        "- A preflight and a load pilot that confirm the kernel log can be read and refuse the run otherwise.",
        "- The crash classes, exposure and retries of Rules at two and four in flight, and the collapse "
        "detector and its exemption as Collapse states them, each rule in `analysis/p_predictions.py` "
        "(`collapse`, `same_up_to_rotation`, `counts_against`, `crash_class`) applied as it stands there.",
        "- The report, `analysis/p_report.py`, with the families, rules, decision, predictions and the "
        "described figures, reusing `full_load_window`, which reproduces its output byte for byte from the "
        "run's directory.",
        "- Tests that loop over all eight arms, and each new guard with a mutation in `tests/mutate.py` that "
        "the suite kills.",
        "**Not in this phase.** The old file; depths other than 2; thinking off at two or four in flight; "
        "eight or more requests in flight; a unified cache; long prompts; responses past "
        f"{CAP:,} tokens; the power limit; the clock offsets; Qwen3.6; the quality of the text beyond the "
        "described grading.",
    ]
    return render(units)


if __name__ == "__main__":
    raise SystemExit(main())
