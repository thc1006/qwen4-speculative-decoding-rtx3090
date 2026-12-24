"""Phase R's planning figures: thinking off, and two and four requests in flight, at stock clocks on
Phase N's build, with the old file at depth 1, the new file at depths 1 and 2 and no speculation.

    python3 analysis/r_predictions.py              every figure
    python3 analysis/r_predictions.py --section    refused until the registration's text is written

Every figure comes from committed records: the run records of Phases H, I, M, N and P, Phase J's run through
analysis/j_report.py, D3's step table in analysis/d_report_d3_20261207_020901.md, docs/weights/p_rows.json
and the build's dispatch thresholds (llama.cpp 4897f076, SOURCES). A record that is missing, not byte for byte
what HEAD holds, or without a field this reads stops the script, as git giving no answer does; nothing is filled
in.

The families and the decision are functions (family_e, family_c, family_d, family_w, decision) for the
phase's report to import, so that the report judges by the rules these figures were computed under.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import math
import random
import re
import statistics as st
import subprocess
import sys
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_predictions as GP  # noqa: E402
import j_report as JR  # noqa: E402
import n_predictions as NP  # noqa: E402
import p_predictions as PP  # noqa: E402
import q_predictions as QP  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

RUN_H = "results/h1_20261209_021336"
RUN_I = "results/i1_20261212_075103"
RUN_J = "results/j1_20261213_055404"
RUN_M = "results/m1_20261210_164550"
RUN_N = "results/n1_20261216_103002"
RUN_P = "results/p1_20261218_092059"
PILOT_P = "results/pilot/pload_20261218_080049"
CHAIN_P_PILOT = "results/chain_p_20261217/chain_ppilot_20261218_080049/chain.log"
CHAIN_P_RUN = "results/chain_p_20261217/chain_p1_20261218_092029/chain.log"
D3_REPORT = "analysis/d_report_d3_20261207_020901.md"
M_REPORT = "analysis/m_report_m1_20261210_164550.md"
NP_OUTPUT = "analysis/n_predictions_output.md"          # Phase N's pilot floor at depth 2 (p_predictions)
PROMPTS = NP.PROMPTS
PROMPTS_SHA = "dd35b1ef2d325a3a9289d19b78c52b6e508d57673f9b997abeb7af1ed8b32a04"
ROWS = "docs/weights/p_rows.json"
ROWS_SHA = "4792189fc5e7563b954cadfbcb403cabcb58317d71b66b42f3878be4806fd777"
BUILD_RECORD = "docs/builds/4897f0762-upstream.PROVENANCE.txt"
BUILD_RECORD_SHA = "2674f0d7b44dbaf58757d7f196173618cb3c27bed2e227acb30935f27f4196cf"

# ------------------------------------------------------------------ the design ----
SEED = 20261231
CONDITIONS = ("off", "c2", "c4")
COND_TEXT = {"off": "thinking off, one request at a time", "c2": "thinking on, two requests in flight",
             "c4": "thinking on, four requests in flight"}
SUFFIX = {"off": PP.THINK_OFF, "c2": "-c2", "c4": "-c4"}
LEVEL = {"off": 1, "c2": 2, "c4": 4}
KEYS = ("base", "old1", "new1", "new2")
KEY_TEXT = {"base": "no speculation", "old1": "old file, depth 1", "new1": "new file, depth 1",
            "new2": "new file, depth 2"}
PASSES = 2
SUB_BLOCKS = PASSES * len(KEYS)                  # of each condition
SUPER_BLOCKS = SUB_BLOCKS
N_PROMPTS = 100
BLOCKS_H, BLOCKS_I, BLOCKS_M, BLOCKS_N, BLOCKS_P = 6, 6, 10, 6, 8

# ------------------------------------------------------------------ the rules ----
E_LEVEL = 1 - 0.05 / 9                           # family E, nine arms, two-sided
C_LEVEL = 1 - 0.10 / 3                           # families C, D and W, three conditions, two-sided
NEAR = 0.98
WORTH_IT = 1.01
LEFT_OUT_CAP = 15                                # prompts left out of family T before it is not judged
MIN_SUB_OFF = 5                                  # sub-blocks a prompt needs, thinking off
MIN_SUB_F = 4                                    # sub-blocks a comparison in flight needs
KN_SHARE = PP.KN_SHARE
KN_MAX_OUT = 10
REPEAT_MAX = 64                                  # the repeat rule's longest unit
ACC_MIN_DEPTH = 2                                # the acceptance rule applies from this depth
VERDICT_P = 0.8                                  # a verdict is predicted only at this probability or more
RANGE_Z = 1.96
CASCADE_H = 8.0                                  # twelve arms if the square's estimate is at most this

# ------------------------------------------------------------------ the figures' settings ----
PILOT_ASSUMED_MIN = 20.0                         # this phase's pilot: an assumption, not a measurement
TRUE_RATIOS = (0.90, 0.92, 0.94, 0.95, 0.955, 0.96, 0.965, 0.97, 0.975, 0.98, 0.985, 0.99, 1.00)
SIM_TRIALS = 100_000
SETTINGS_TRIALS = 20_000                         # the first draws of each, for the setting's shares
RHOS = (0.0, 0.9, 0.99)                          # the two depth-1 arms' noise in flight: no record sets it
W_C_TRUTHS = (0.96, 0.97, 0.98, 0.99, 1.00, 1.02, 1.05)            # old d1 / new d2, for W's rate
D_C_TRUTHS = (0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00, 1.02, 1.05)  # the same, for D's rate where C moved
D_OLD_GAINS = (1.00, 1.01, 1.02, 1.05)           # old d1 / baseline, for D's rate on the other branch
D_OLD_C = (0.98, 1.00, 1.05)

E_WORDS = {"shown": "faster", "not shown": "not shown faster", "not predicted": "not predicted"}

# ------------------------------------------------------------------ the build's float kernels ----
# llama.cpp 4897f076, a dense BF16 or F32 weight with F32 activations on an Ampere card (cc 860, warp 32)
MMVF_MAX = 8                                     # MMVF_MAX_BATCH_SIZE
MMF_ROWS = 32                                    # MMF_ROWS_PER_BLOCK
MMF_MAX_NCOLS = 16
BUDGET_MIN_K = 1024                              # the few-row branch: rows of at least this many values
BUDGET_MAX_K = 4096
BUDGET_BF16_NCOLS = 5
BUDGET_F32_NCOLS = 8
BF16_MMA_NCOLS = 1                               # BF16 with full row tiles on Ampere: MMVF at one column
F32_MMA_NCOLS = 3
NSM = 82                                         # an RTX 3090's SM count, not recorded by any run
FLOAT_SOURCES = {
    "dispatch": ("ggml/src/ggml-cuda/mm.cu", "465-500"),
    "mmvf": ("ggml/src/ggml-cuda/mmvf.cu", "904-1040"),
    "mmvf_max": ("ggml/src/ggml-cuda/mmvf.cuh", 3),
    "mmf": ("ggml/src/ggml-cuda/mmf.cu", "136-195"),
    "mmf_rows": ("ggml/src/ggml-cuda/mmf.cuh", 10),
    "nsm": ("ggml/src/ggml-cuda/ggml-cuda.cu", 411),
}
KERNELS = ("MMVF", "MMF", "cuBLAS")


class Refused(Exception):
    pass


def need(ok: bool, why: str) -> None:
    if not ok:
        raise Refused(why)


# ------------------------------------------------------------------ reading ----
def git(*args: str, stdin: str = "") -> str:
    """git's answer about this tree; no answer is a refusal."""
    try:
        p = subprocess.run(["git", "-C", str(ROOT), *args], input=stdin, capture_output=True, text=True,
                           timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        raise Refused(f"git {args[0]} did not run: {e}")
    need(p.returncode == 0, f"git {args[0]} failed: {p.stderr.strip()[:200]}")
    return p.stdout


def tracked(paths: list[str]) -> None:
    """Every path there, in the index, and byte for byte what HEAD holds: an untracked file, a staged new one
    and an edit, staged or not, are each refused."""
    for rel in paths:
        need((ROOT / rel).is_file(), f"{rel}: missing")
    if not paths:
        return
    index = set(git("ls-files", "-z", "--", *paths).split("\0"))
    head = {}
    for entry in git("ls-tree", "-r", "-z", "HEAD", "--", *paths).split("\0"):
        if entry:
            meta, name = entry.split("\t", 1)
            head[name] = meta.split()[2]
    got = git("hash-object", "--stdin-paths", stdin="".join(f"{x}\n" for x in paths)).split()
    need(len(got) == len(paths), "git hash-object: not one hash a path")
    for rel, blob in zip(paths, got):
        need(rel in index, f"{rel}: not tracked")
        need(head.get(rel) == blob, f"{rel}: not as HEAD holds it")


def whole(rel_dir: str) -> None:
    """The directory's .json files are those HEAD holds there, each as HEAD holds it: none gone, none more."""
    held = {x for x in git("ls-tree", "-r", "-z", "--name-only", "HEAD", "--", rel_dir).split("\0")
            if x.endswith(".json")}
    there = {f.relative_to(ROOT).as_posix() for f in (ROOT / rel_dir).rglob("*.json")}
    need(bool(held) and held == there, f"{rel_dir}: not the records HEAD holds there: "
                                       f"{', '.join(sorted(held ^ there)[:3]) or 'none held'}")
    tracked(sorted(there))


def pinned(rel: str, sha: str) -> bytes:
    tracked([rel])
    raw = (ROOT / rel).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    need(got == sha, f"{rel}: sha256 {got}, not {sha}")
    return raw


@lru_cache(maxsize=None)
def prompts() -> tuple[tuple[str, str], ...]:
    """(tag, kind) of the prompt file's prompts, in its order."""
    raw = pinned(PROMPTS, PROMPTS_SHA).decode("utf-8")
    out = tuple((x["tag"], x["kind"]) for x in (json.loads(y) for y in raw.splitlines() if y.strip()))
    need(len(out) == N_PROMPTS and len({t for t, _ in out}) == N_PROMPTS, f"{PROMPTS}: not {N_PROMPTS} prompts")
    return out


ROW_KEYS = ("tag", "predicted_n", "predicted_ms", "finish_reason", "content", "reasoning_content", "timings",
            "draft_n", "draft_n_accepted", "log_acc_per_pos", "log_draft_calls", "t_start", "t_end")
# what every row holds, and as what: a field that is not there would read as empty text or as no draft
ROW_HOLDS = {"predicted_n": int, "predicted_ms": (int, float), "finish_reason": str, "content": str,
             "reasoning_content": str, "timings": dict, "draft_n": int, "draft_n_accepted": int,
             "t_start": (int, float), "t_end": (int, float)}
DRAFT_TIMINGS = ("draft_n", "draft_n_accepted")          # the acceptance rule reads them, of an MTP arm


def holds(r: dict, arm_name: str, rel: str) -> None:
    for k, kind in ROW_HOLDS.items():
        need(isinstance(r.get(k), kind) and not isinstance(r.get(k), bool), f"{rel}: {r.get('tag')} has no {k}")
    for k in DRAFT_TIMINGS if arm_name.startswith("spec-") else ():
        need(isinstance(r["timings"].get(k), int), f"{rel}: {r.get('tag')} has no timings.{k}")


def load(run: str, arms: tuple[str, ...], blocks: int) -> dict[str, list[list[dict]]]:
    """{arm: [the rows of block 0, of block 1, ...]}, each block every prompt once at its first attempt."""
    paths = [f"{run}/sq1/{a}__rep{b}.json" for a in arms for b in range(blocks)]
    tracked(paths)
    tags = sorted(t for t, _ in prompts())
    out: dict[str, list[list[dict]]] = {a: [] for a in arms}
    for a in arms:
        for b in range(blocks):
            rel = f"{run}/sq1/{a}__rep{b}.json"
            d = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            need(d.get("arm") == a and d.get("repeat") == b and not d.get("crashed"),
                 f"{rel}: not arm {a}, block {b}, without a crash")
            rows = d.get("rows") or []
            need(sorted(r.get("tag") for r in rows) == tags, f"{rel}: not every prompt once")
            need(all(r.get("attempt") == 1 for r in rows), f"{rel}: a request resent")
            for r in rows:
                holds(r, a, rel)
            out[a].append([{k: r.get(k) for k in ROW_KEYS} for r in rows])
    return out


def by_prompt(data: dict, a: str) -> dict[tuple[str, int], dict]:
    return {(r["tag"], b): r for b, rows in enumerate(data[a]) for r in rows}


def passes(r: dict, think_off: bool) -> bool:
    """Phase A's 32-token and ending rule, and with thinking off no reasoning text."""
    return bool(QP.ok(r)) and not (think_off and (r.get("reasoning_content") or ""))


def left_out(data: dict, arms: tuple[str, ...], think_off: bool = False) -> set:
    return {r["tag"] for a in arms for rows in data[a] for r in rows if not passes(r, think_off)}


def lr(r: dict) -> float:
    return math.log(r["predicted_n"] / r["predicted_ms"])


def contrasts(data: dict, pairs: list[tuple[str, str]], gone: set) -> dict:
    """For each (a, b): per prompt the log ratio averaged over blocks, and per block averaged over prompts."""
    tags = sorted(t for t, _ in prompts() if t not in gone)
    out = {}
    for a, b in pairs:
        ka, kb = by_prompt(data, a), by_prompt(data, b)
        blocks = range(len(data[a]))
        d = {(t, k): lr(ka[(t, k)]) - lr(kb[(t, k)]) for t in tags for k in blocks}
        out[(a, b)] = ([st.fmean(d[(t, k)] for k in blocks) for t in tags],
                       [st.fmean(d[(t, k)] for t in tags) for k in blocks])
    return out


def estimate(data: dict, a: str, b: str, gone: set) -> dict:
    """Phase H's estimator of a over b: Phase A's prompt and block terms."""
    pp, pb = contrasts(data, [(a, b)], gone)[(a, b)]
    m, se, df = A.combined(pp, pb)
    return {"g": math.exp(m), "m": m, "se": se, "df": df, "var_p": st.variance(pp), "var_b": st.variance(pb),
            "prompts": len(pp), "blocks": len(pb)}


def covariance(vectors: list[list[float]]) -> list[list[float]]:
    """The sample covariance of the contrasts given as one list each."""
    return [[st.covariance(x, y) for y in vectors] for x in vectors]


def full_load_logs(data: dict, a: str, b: str) -> list[float]:
    """Per block, the log ratio of the two arms' rates while the server is full (d_report.full_load_window)."""
    out = []
    for k, (ra, rb) in enumerate(zip(data[a], data[b])):
        wa, wb = D.full_load_window(ra), D.full_load_window(rb)
        need(wa is not None and wb is not None, f"no full-load window at block {k} of {a} or {b}")
        out.append(math.log(wa["rate"] / wb["rate"]))
    return out


def t_estimate(xs: list[float]) -> dict:
    n = len(xs)
    m, se = st.fmean(xs), st.stdev(xs) / math.sqrt(n)
    return {"g": math.exp(m), "m": m, "se": se, "df": n - 1, "sd": st.stdev(xs), "blocks": n}


@lru_cache(maxsize=None)
def tq(q: float, df: float) -> float:
    return A.t_quantile(q, df)


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# ------------------------------------------------------------------ the families and the decision ----
def _family(m: float | None, se: float | None, df: float | None, level: float) -> dict:
    if m is None:
        return {"judged": False, "lo": None, "hi": None}
    lo, hi = A.interval(m, se, df, level)
    return {"judged": True, "lo": lo, "hi": hi}


def family_e(m: float | None, se: float | None = None, df: float | None = None) -> dict:
    """An MTP arm over its condition's baseline, on the log scale: faster, and eligible."""
    out = _family(m, se, df, E_LEVEL)
    out["faster"] = out["judged"] and out["lo"] > 0
    out["eligible"] = out["judged"] and out["lo"] > math.log(WORTH_IT)
    return out


def family_c(m: float | None, se: float | None = None, df: float | None = None) -> dict:
    """Old file depth 1 over new file depth 2: shown more than 2 % slower."""
    out = _family(m, se, df, C_LEVEL)
    out["shown"] = out["judged"] and out["hi"] < math.log(NEAR)
    return out


def family_d(m: float | None, se: float | None = None, df: float | None = None) -> dict:
    """New file depth 1 over new file depth 2: shown more than 2 % slower."""
    return family_c(m, se, df)


def family_w(m: float | None, se: float | None = None, df: float | None = None) -> dict:
    """New file depth 1 over old file depth 1: shown not more than 2 % slower."""
    out = _family(m, se, df, C_LEVEL)
    out["shown"] = out["judged"] and out["lo"] > math.log(NEAR)
    return out


def decision(kn_holds: bool | None, c: bool, d: bool, w: bool, eligible: dict[str, bool],
             failing: frozenset = frozenset()) -> str:
    """One condition's setting: "old1", "new1", "new2" or "base" (no speculation).

    kn_holds: the known negative holds (None: not judged, or no verdicts are computed). c, d, w: the
    family's verdict shown; a comparison not judged, or with an arm that fails the crash rule, is False.
    eligible: by arm key; an arm not judged is False. failing: the arm keys that fail the crash rule."""
    if not kn_holds:
        return "base" if "old1" in failing else "old1"
    ok = {k: bool(eligible.get(k)) and k not in failing for k in ("old1", "new1", "new2")}
    c, d, w = (c and not {"old1", "new2"} & failing, d and not {"new1", "new2"} & failing,
               w and not {"new1", "old1"} & failing)
    if c:
        order = [("new1", not d), ("new2", True), ("new1", True), ("old1", True)]
    else:
        order = [("new1", w), ("old1", True), ("new1", not d), ("new2", True), ("new1", True)]
    for arm, cond in order:
        if cond and ok[arm]:
            return arm
    return "base"


# ------------------------------------------------------------------ the schedule ----
def arm(key: str, cond: str) -> str:
    """The arm's name: Phase N's Qwen4 arms, the old file's without -mtp1207, and the condition's suffix."""
    stem = {"base": NP.arm("qwen4", 0), "old1": f"spec-mtpe-n1-{NP.BUILD_TAG}", "new1": NP.arm("qwen4", 1),
            "new2": NP.arm("qwen4", 2)}[key]
    return stem + SUFFIX[cond]


ARMS = tuple(arm(k, c) for c in CONDITIONS for k in KEYS)


def squares(seed: int = SEED) -> dict[str, list[list[str]]]:
    """Each condition's rows: the runner's 4 x 4 Williams square (bench/retest_runner.py, williams_square)
    over its arms, twice, each pass shuffled by the one generator, drawn off, c2, c4, then again."""
    rng = random.Random(seed)
    out: dict[str, list[list[str]]] = {c: [] for c in CONDITIONS}
    for _ in range(PASSES):
        for c in CONDITIONS:
            names = [arm(k, c) for k in KEYS]
            rows = [[names[i] for i in r] for r in GP.williams(len(names))]
            rng.shuffle(rows)
            out[c] += rows
    return out


def schedule(seed: int = SEED) -> list[dict]:
    """Every sub-block in the order it runs: super-block s holds one sub-block of each condition, in
    (off, c2, c4) rotated left by s mod 3; a condition's sub-block s is its square's row s."""
    sq = squares(seed)
    out = []
    for s in range(SUPER_BLOCKS):
        order = CONDITIONS[s % 3:] + CONDITIONS[:s % 3]
        for c in order:
            out.append({"super": s, "cond": c, "sub": s, "arms": sq[c][s],
                        "after": out[-1]["arms"][-1] if out else None, "after_cond": out[-1]["cond"] if out else None})
    return out


def balance(rows: list[list[str]]) -> dict:
    """How often each arm takes each position, and each ordered pair is adjacent, over the rows."""
    arms = sorted(rows[0])
    pos = {(a, i): sum(r[i] == a for r in rows) for a in arms for i in range(len(arms))}
    adj = [(r[i], r[i + 1]) for r in rows for i in range(len(r) - 1)]
    pairs = {(a, b): adj.count((a, b)) for a in arms for b in arms if a != b}
    return {"positions": sorted(set(pos.values())), "pairs": sorted(set(pairs.values())), "n_pairs": len(pairs)}


# ------------------------------------------------------------------ time ----
def arm_runs(run: str) -> list[dict]:
    """q_predictions' arm-runs on the wall clock, from records every one tracked and unmodified."""
    whole(f"{run}/sq1")
    return QP.arm_runs(ROOT / run)


def arm_minutes(run: str, arms: tuple[str, ...], blocks: int) -> dict[str, float]:
    """The mean over blocks of an arm-run: its first request's start to its last answer."""
    got: dict[str, list[float]] = {}
    for x in arm_runs(run):
        got.setdefault(x["arm"], []).append((x["end"] - x["start"]) / 60)
    need(all(len(got.get(a, [])) == blocks for a in arms), f"{run}: not {blocks} arm-runs of each arm")
    return {a: st.fmean(got[a]) for a in arms}


def gaps() -> dict:
    rs = arm_runs(RUN_P)
    need(len(rs) == 8 * BLOCKS_P, f"{RUN_P}: not {8 * BLOCKS_P} arm-runs")
    g = [(b["start"] - a["end"]) / 60 for a, b in zip(rs, rs[1:])]
    block = (rs[-1]["end"] - rs[0]["start"]) / 60 / BLOCKS_P
    spans = sum(x["end"] - x["start"] for x in rs) / 60 / BLOCKS_P
    return {"gap": st.fmean(g), "n": len(g), "block": block, "spans": spans, "rest": (block - spans) / 8}


def sub_block_minutes(p: dict[str, float], cond: str, factor: float | None, gap: float) -> float:
    """One sub-block: P's baseline and depth 2 at the condition, each depth-1 arm a multiple of depth 2's
    (None: as long as no speculation), and a gap an arm-run."""
    base = p[NP.arm("qwen4", 0) + SUFFIX[cond]]
    d2 = p[NP.arm("qwen4", 2) + SUFFIX[cond]]
    d1 = base if factor is None else factor * d2
    return base + d2 + 2 * d1 + len(KEYS) * gap


def square_hours(p: dict[str, float], factor: float | None, gap: float, sub_blocks: int = SUB_BLOCKS) -> float:
    return sub_blocks * sum(sub_block_minutes(p, c, factor, gap) for c in CONDITIONS) / 60


def cascade(hours: float) -> str:
    return (f"twelve arms, {SUB_BLOCKS} sub-blocks a condition" if hours <= CASCADE_H
            else "the design is revised before registration")


def stamp(rel: str, pattern: str) -> dt.datetime:
    tracked([rel])
    m = re.search(pattern, (ROOT / rel).read_text(encoding="utf-8"), re.M)
    need(m is not None, f"{rel}: no line matches {pattern!r}")
    return dt.datetime.strptime(m.group(1).replace("T", " "), "%Y-%m-%d %H:%M:%S")


def p_chain() -> dict:
    """P's two serial preflights and its pilot, from its chain logs and env.txt files."""
    start = stamp(CHAIN_P_PILOT, r"^\[([\d-]+ [\d:]+)\] chain start ")
    pilot_env = stamp(f"{PILOT_P}/env.txt", r"^date: ([\d-]+T[\d:]+)")
    pilot_end = stamp(CHAIN_P_PILOT, r"^\[([\d-]+ [\d:]+)\] load-p1 rc=0 ")
    run_start = stamp(CHAIN_P_RUN, r"^\[([\d-]+ [\d:]+)\] chain start ")
    run_env = stamp(f"{RUN_P}/env.txt", r"^date: ([\d-]+T[\d:]+)")
    return {"preflight_pilot": (pilot_env - start).total_seconds() / 60,
            "pilot": (pilot_end - pilot_env).total_seconds() / 60,
            "preflight_run": (run_env - run_start).total_seconds() / 60}


# ------------------------------------------------------------------ the kernels ----
def widths(depth: int, level: int) -> dict[str, int]:
    """Each pass's batch width: the target's (decode or verification), the MTP catch-up's, a draft step's."""
    if depth == 0:
        return {"target": level, "catch-up": 0, "draft": 0}
    return {"target": (depth + 1) * level, "catch-up": (depth + 1) * level, "draft": level}


def in_pass(x: dict, name: str) -> bool:
    """The target computes the main layers and output.weight; the catch-up the MTP layer before the output
    selection; the draft steps the MTP layer and output.weight."""
    mtp = x["name"].startswith(PP.MTP_LAYER)
    if name == "target":
        return not mtp
    if name == "catch-up":
        return mtp and x["name"] not in PP.AFTER_SELECTION
    return mtp or x["name"] == "output.weight"


def quantised_moves(prods: list[dict], depth: int, level: int) -> dict[str, list[dict]]:
    return {p: [x for x in prods if in_pass(x, p) and PP.moves(x["type"], x["ne00"], w, x["expert"])]
            for p, w in widths(depth, level).items()}


def rows_record() -> dict:
    r = json.loads(pinned(ROWS, ROWS_SHA).decode("utf-8"))
    need(r.get("tensor_count") == len(r.get("tensors", [])), f"{ROWS}: tensor_count is not the number listed")
    pinned(BUILD_RECORD, BUILD_RECORD_SHA)
    return r


def float_products(rec: dict) -> list[dict]:
    """The dense float weights the build multiplies by activations: the BF16 tensors, and the F32 MoE router
    gates (ffn_gate_inp, and the one-row ffn_gate_inp_shexp); F32 norms multiply element-wise, and the F16
    and F32 convolution weights have kernels of their own."""
    out = []
    for x in rec["tensors"]:
        name = x["name"]
        if x["type"] == "BF16" or (x["type"] == "F32" and name.endswith((".ffn_gate_inp.weight",
                                                                         ".ffn_gate_inp_shexp.weight"))):
            need(len(x["shape"]) == (1 if name.endswith("_shexp.weight") else 2),
                 f"{ROWS}: {name} has shape {x['shape']}")
            out.append({"name": name, "type": x["type"], "ne00": x["shape"][0],
                        "ne01": x["shape"][1] if len(x["shape"]) > 1 else 1})
    return out


def float_kernel(t: str, ne00: int, ne01: int, width: int, nsm: int = NSM) -> str:
    """The kernel an Ampere card takes for a BF16 or F32 weight of ne01 rows of ne00 values at `width`
    columns (mm.cu, mmvf.cu, mmf.cu)."""
    need(t in ("BF16", "F32"), f"no float kernel rule for {t}")
    warp_values = 32 * (4 // (2 if t == "BF16" else 4))
    mmf = ne00 % warp_values == 0 and ne01 % MMF_ROWS == 0 and width <= MMF_MAX_NCOLS
    if mmf and ne00 >= BUDGET_MIN_K:
        most = BUDGET_BF16_NCOLS if t == "BF16" else BUDGET_F32_NCOLS
        if width <= most and ne01 * width * 256 <= nsm * min(ne00, BUDGET_MAX_K):
            return "MMVF"
    if t == "F32":
        if width <= F32_MMA_NCOLS:
            return "MMVF"
    else:
        if not mmf and width <= MMVF_MAX:
            return "MMVF"
        if width <= BF16_MMA_NCOLS:
            return "MMVF"
    if ne01 == 1 and width > MMVF_MAX:
        return "MMVF"                            # the transposed vector-matrix product (mm.cu)
    return "MMF" if mmf else "cuBLAS"


def float_table(prods: list[dict], depth: int, level: int, nsm: int = NSM) -> dict[str, dict]:
    """{pass: {tensor kind: kernel counts}} for the float products."""
    out: dict[str, dict] = {}
    for p, w in widths(depth, level).items():
        if w == 0:
            continue
        got: dict = {}
        for x in prods:
            if in_pass(x, p):
                k = float_kernel(x["type"], x["ne00"], x["ne01"], w, nsm)
                got.setdefault(float_kind(x), {}).setdefault(k, 0)
                got[float_kind(x)][k] += 1
        out[p] = got
    return out


def float_kind(x: dict) -> str:
    return f"{x['type']} of {x['ne01']} row{'s' if x['ne01'] > 1 else ''}"


# ------------------------------------------------------------------ the collapse detector ----
def repeat_unit(text: str, longest: int = REPEAT_MAX) -> str | None:
    """The shortest unit of 1 to `longest` characters with at least ceil(256 / u) whole consecutive copies,
    at its leftmost place, or None: what the regular expression (.{u})\\1{ceil(256/u)-1,} finds, u by u
    (p_predictions.repeat_unit for units to 16). A run of copies from i is text[j] == text[j + u] for
    (copies - 1) * u places from i, so each u is one XOR of the text with itself shifted by u."""
    raw = text.encode("utf-32-le", "surrogatepass")
    n = len(text)
    for u in range(1, longest + 1):
        places = (math.ceil(PP.RUN_CHARS / u) - 1) * u
        m = n - u
        if m < places:
            continue
        x = int.from_bytes(raw[:4 * m], "little") ^ int.from_bytes(raw[4 * u:], "little")
        d = x.to_bytes(4 * m, "little")
        flags = (int.from_bytes(d[0::4], "little") | int.from_bytes(d[1::4], "little")
                 | int.from_bytes(d[2::4], "little")).to_bytes(m, "little")
        i = flags.find(bytes(places))
        if i >= 0:
            return text[i:i + u]
    return None


def depth_of(name: str) -> int:
    m = re.search(r"-n(\d+)-", name)
    return int(m.group(1)) if m else 0


def acceptance_fires(r: dict) -> bool:
    t = r.get("timings") or {}
    dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
    return dn >= PP.ACC_MIN_DRAFTED and da / dn >= PP.ACC_COLLAPSE


def tail_of(r: dict) -> str:
    return PP.tail((r.get("reasoning_content") or "") + (r.get("content") or ""), r["predicted_n"])


def collapse(r: dict, depth: int) -> tuple[str, int | None] | None:
    """("repeat", unit length), ("acceptance", None) or None; the acceptance rule from depth 2 alone."""
    unit = repeat_unit(tail_of(r))
    if unit is not None:
        return "repeat", len(unit)
    if depth >= ACC_MIN_DEPTH and acceptance_fires(r):
        return "acceptance", None
    return None


# the synthetic strings: a seeded unit with no shorter period, at exactly the threshold or short of it
ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789 ."
DETECTOR_SEED = f"{SEED}-detector"
FILL = 120
POSITIVE_UNITS = (1, 16, 17, 63, 64)


def copies_needed(u: int) -> int:
    return math.ceil(PP.RUN_CHARS / u)


def synthetic_cases() -> list[dict]:
    """(unit length, whole copies, characters of one more copy, whether the rule must fire)."""
    out = [{"u": u, "copies": copies_needed(u), "extra": 0, "fires": True} for u in POSITIVE_UNITS]
    out += [{"u": u, "copies": copies_needed(u) - 1, "extra": 0, "fires": False} for u in POSITIVE_UNITS]
    out += [{"u": 65, "copies": 8, "extra": 0, "fires": False}, {"u": 255, "copies": 3, "extra": 0, "fires": False},
            {"u": 17, "copies": copies_needed(17) - 1, "extra": 16, "fires": False}]
    return out


def threshold_runs(text: str) -> list[tuple[int, int, int]]:
    """(u, start, end) of every run that reaches the rule's threshold, found character by character: the
    generator's own check, apart from the detector."""
    out = []
    for u in range(1, REPEAT_MAX + 1):
        places = (copies_needed(u) - 1) * u
        i = 0
        while i < len(text) - u:
            j = i
            while j < len(text) - u and text[j] == text[j + u]:
                j += 1
            if j - i >= places:
                out.append((u, i, j + u))
            i = j + 1
    return out


def has_period(s: str) -> bool:
    return any(s[p:] == s[:-p] for p in range(1, len(s)))


def synthetic(case: dict, rng: random.Random) -> dict:
    """The case's string: filler, the run, filler; its neighbours do not continue the run."""
    u = case["u"]
    while True:
        unit = "".join(rng.choice(ALPHABET) for _ in range(u))
        if not has_period(unit):
            break
    run = unit * case["copies"] + unit[:case["extra"]]
    while True:
        pre = "".join(rng.choice(ALPHABET) for _ in range(FILL))
        post = "".join(rng.choice(ALPHABET) for _ in range(FILL))
        text = pre + run + post
        a, b = len(pre), len(pre) + len(run)
        if text[a - 1] != text[a - 1 + u] and text[b] != text[b - u]:
            break
    need(not has_period(unit), "a unit with a shorter period")
    need(text[a - 1] != text[a - 1 + u] and text[b] != text[b - u], "a neighbour continues the run")
    need(all(a <= s and e <= b for _, s, e in threshold_runs(text)), "a run reaches the threshold elsewhere")
    return {**case, "unit": unit, "text": text, "chars": len(run)}


def synthetic_strings() -> list[dict]:
    rng = random.Random(DETECTOR_SEED)
    return [synthetic(c, rng) for c in synthetic_cases()]


# ------------------------------------------------------------------ probabilities and ranges ----
def p_slower(g: float, se: float, df: float) -> float:
    """P(the upper end of the 96.67 % interval lies below 0.98) at a true ratio g: a normal estimate, the t
    quantile for the bound."""
    return phi((math.log(NEAR) - math.log(g)) / se - tq(1 - (1 - C_LEVEL) / 2, round(df, 1)))


def p_not_slower(g: float, se: float, df: float) -> float:
    return phi((math.log(g) - math.log(NEAR)) / se - tq(1 - (1 - C_LEVEL) / 2, round(df, 1)))


def p_faster(g: float, se: float, df: float) -> float:
    return phi(math.log(g) / se - tq(1 - (1 - E_LEVEL) / 2, round(df, 1)))


def half_width(se: float, df: float) -> float:
    """The one-sided 98.33 % bound's distance from the estimate, as a fraction of it."""
    return math.exp(tq(1 - (1 - C_LEVEL) / 2, round(df, 1)) * se) - 1


def range_of(centres: list[dict], runs: list[dict]) -> dict:
    """The range spanning exp(ln g +- (1.96 sqrt(se_standin^2 + se_run^2) + allowance)) over every centre
    stand-in and every variance stand-in of the run."""
    ends = []
    for c in centres:
        for v in runs:
            h = RANGE_Z * math.sqrt(c["se"] ** 2 + v["se"] ** 2) + c["allow"]
            ends.append((math.exp(math.log(c["g"]) - h), math.exp(math.log(c["g"]) + h)))
    return {"lo": min(e[0] for e in ends), "hi": max(e[1] for e in ends)}


def verdict(rng_: dict, runs: list[dict], prob) -> dict:
    """"shown", "not shown" or "not predicted": the same outcome at VERDICT_P or more at both ends of the
    range under every variance stand-in."""
    ps = [prob(g, v["se"], v["df"]) for g in (rng_["lo"], rng_["hi"]) for v in runs]
    out = "shown" if min(ps) >= VERDICT_P else "not shown" if max(ps) <= 1 - VERDICT_P else "not predicted"
    return {"out": out, "p_min": min(ps), "p_max": max(ps)}


# ------------------------------------------------------------------ the simulation ----
# contrasts to the condition's baseline, in this order: old d1, new d1, new d2
def cholesky(s: list[list[float]]) -> list[list[float]]:
    n = len(s)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            x = s[i][j] - sum(out[i][k] * out[j][k] for k in range(j))
            if i == j:
                need(x > 0, "a stand-in covariance is not positive definite")
                out[i][i] = math.sqrt(x)
            else:
                out[i][j] = x / out[j][j]
    return out


def bartlett(rng: random.Random, l: list[list[float]], df: int) -> tuple:
    """The lower triangle T with T T' / df a draw of the sample covariance on df degrees of freedom."""
    a00 = math.sqrt(rng.gammavariate(df / 2, 2))
    a11 = math.sqrt(rng.gammavariate((df - 1) / 2, 2))
    a22 = math.sqrt(rng.gammavariate((df - 2) / 2, 2))
    a10, a20, a21 = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
    return (l[0][0] * a00,
            l[1][0] * a00 + l[1][1] * a10, l[1][1] * a11,
            l[2][0] * a00 + l[2][1] * a10 + l[2][2] * a20, l[2][1] * a11 + l[2][2] * a21, l[2][2] * a22)


def quad(t: tuple) -> tuple:
    """c' T T' c for c = C (old - new2), D (new1 - new2), W (new1 - old), and the three arms."""
    t00, t10, t11, t20, t21, t22 = t
    return ((t00 - t20) ** 2 + t21 ** 2 + t22 ** 2,
            (t10 - t20) ** 2 + (t11 - t21) ** 2 + t22 ** 2,
            (t10 - t00) ** 2 + t11 ** 2,
            t00 ** 2, t10 ** 2 + t11 ** 2, t20 ** 2 + t21 ** 2 + t22 ** 2)


def draws(seed: str, terms: list[tuple[list[list[float]], int]], trials: int) -> dict[str, list[float]]:
    """`trials` draws of the noise: each comparison's estimation error and interval half-width. `terms`: the
    covariance and number of units of each variance term (prompts and sub-blocks, or sub-blocks alone)."""
    rng = random.Random(seed)
    mean_cov = [[sum(s[i][j] / n for s, n in terms) for j in range(3)] for i in range(3)]
    lm = cholesky(mean_cov)
    ls = [(cholesky(s), n) for s, n in terms]
    qc, qe = 1 - (1 - C_LEVEL) / 2, 1 - (1 - E_LEVEL) / 2
    out: dict[str, list[float]] = {k: [] for k in ("uC", "uD", "lW", "lo_old1", "lo_new1", "lo_new2")}
    for _ in range(trials):
        z0, z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
        e0 = lm[0][0] * z0
        e1 = lm[1][0] * z0 + lm[1][1] * z1
        e2 = lm[2][0] * z0 + lm[2][1] * z1 + lm[2][2] * z2
        parts = [[v / (n - 1) / n for v in quad(bartlett(rng, l, n - 1))] for l, n in ls]
        ses, dfs = [], []
        for i in range(6):
            v = sum(p[i] for p in parts)
            ses.append(math.sqrt(v))
            dfs.append(v * v / sum(p[i] ** 2 / (n - 1) for p, (_, n) in zip(parts, ls)))
        h = [tq(qc if i < 3 else qe, round(dfs[i], 1)) * ses[i] for i in range(6)]
        out["uC"].append(e0 - e2 + h[0])
        out["uD"].append(e1 - e2 + h[1])
        out["lW"].append(e1 - e0 - h[2])
        out["lo_old1"].append(e0 - h[3])
        out["lo_new1"].append(e1 - h[4])
        out["lo_new2"].append(e2 - h[5])
    return out


def verdicts_at(d: dict, gains: dict[str, float]) -> tuple[list[bool], list[bool], list[bool], dict]:
    """Each trial's C, D and W verdicts and eligibilities at true gains over the baseline."""
    o, a, b = (math.log(gains[k]) for k in ("old1", "new1", "new2"))
    near, worth = math.log(NEAR), math.log(WORTH_IT)
    c = [u < near - (o - b) for u in d["uC"]]
    dd = [u < near - (a - b) for u in d["uD"]]
    w = [u > near - (a - o) for u in d["lW"]]
    el = {k: [u > worth - math.log(gains[k]) for u in d["lo_" + k]] for k in ("old1", "new1", "new2")}
    return c, dd, w, el


def rate_given(event: list[bool], given: list[bool]) -> dict:
    """The event's rate among the draws given, the share of draws given and their number, and the share with
    both."""
    n = sum(given)
    k = sum(e and g for e, g in zip(event, given))
    return {"read": n / len(given), "n": n, "rate": k / n if n else None, "joint": k / len(given)}


def tree_reads_d(c: bool, w: bool, eligible: dict[str, bool]) -> bool:
    """Whether the decision turns on D here: what it returns differs with D's verdict."""
    return decision(True, c, True, w, eligible) != decision(True, c, False, w, eligible)


def conditional_rates(d: dict) -> dict:
    """W's rate where C did not move; D's where C moved, and where C did not and the decision turns on D; and
    the share of draws in which D is read in either place and shown: each at the boundary of the null (the
    tested ratio exactly 0.98)."""
    out = {"w": [], "d_moved": [], "d_other": [], "d_wrong": []}
    for c_true in W_C_TRUTHS:
        gains = {"new2": 1.3, "old1": 1.3 * c_true, "new1": 1.3 * c_true * NEAR}       # new1 / old1 = 0.98
        c, _, w, _ = verdicts_at(d, gains)
        out["w"].append({"c": c_true, **rate_given(w, [not x for x in c])})
    reads = {(w, o, a, b): tree_reads_d(False, w, {"old1": o, "new1": a, "new2": b})
             for w in (False, True) for o in (False, True) for a in (False, True) for b in (False, True)}
    moved = [(None, c, {"new2": 1.3, "old1": 1.3 * c, "new1": 1.3 * NEAR}) for c in D_C_TRUTHS]   # new1 / new2
    other = [(g, c, {"old1": g, "new2": g / c, "new1": g / c * NEAR}) for g in D_OLD_GAINS for c in D_OLD_C]
    for g_old, c_true, gains in moved + other:
        c, dd, w, el = verdicts_at(d, gains)
        turns = [not ci and reads[wi, o, a, b]
                 for ci, wi, o, a, b in zip(c, w, el["old1"], el["new1"], el["new2"])]
        if g_old is None:
            out["d_moved"].append({"c": c_true, **rate_given(dd, c)})
        out["d_other"].append({"g": g_old, "c": c_true, **rate_given(dd, turns)})
        out["d_wrong"].append(sum(x and (ci or t) for x, ci, t in zip(dd, c, turns)) / len(dd))
    return out


def settings_at(d: dict, gains: dict[str, float]) -> dict[str, float]:
    """The share of trials ending on each setting at true gains."""
    c, dd, w, el = verdicts_at(d, gains)
    got = {"old1": 0, "new1": 0, "new2": 0, "base": 0}
    for i in range(len(c)):
        got[decision(True, c[i], dd[i], w[i], {k: el[k][i] for k in el})] += 1
    return {k: v / len(c) for k, v in got.items()}


# ------------------------------------------------------------------ the figures ----
def m_names() -> dict[str, str]:
    return {"base": "baseline-pr33778-mtp1207", "old1": "spec-mtpe-n1-pr33778",
            "new1": "spec-mtpe-n1-pr33778-mtp1207", "new2": "spec-mtpe-n2-pr33778-mtp1207"}


def m_head() -> str:
    """Phase M's registered head at depth 1, as its report's table prints it."""
    got = re.findall(r"^\| head \| depth 1 \|[^|]*\|[^|]*\| (\d\.\d{4}) \|",
                     (ROOT / M_REPORT).read_text(encoding="utf-8"), re.M)
    need(len(got) == 1, f"{M_REPORT}: no one row of the head at depth 1")
    return got[0]


def figures() -> dict:
    v: dict = {}
    kinds = dict(prompts())
    p_arms = tuple(NP.arm("qwen4", d) + s for d in (0, 2) for s in ("", PP.THINK_OFF, "-c2", "-c4"))
    pdata = load(RUN_P, p_arms, BLOCKS_P)
    n_arms = tuple(NP.arm("qwen4", d) for d in (0, 2, 3))
    ndata = load(RUN_N, n_arms, BLOCKS_N)
    mn = m_names()
    mdata = load(RUN_M, tuple(mn.values()), BLOCKS_M)
    idata = load(RUN_I, (mn["base"], mn["new1"], mn["new2"]), BLOCKS_I)
    h_arms = ("spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778")
    hdata = load(RUN_H, h_arms, BLOCKS_H)

    # ---- the schedule
    v["squares"], v["schedule"] = squares(), schedule()

    # ---- time
    p = arm_minutes(RUN_P, p_arms, BLOCKS_P)
    it = arm_minutes(RUN_I, (mn["new1"], mn["new2"]), BLOCKS_I)
    mt = arm_minutes(RUN_M, ("spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778", mn["new1"], mn["new2"]), BLOCKS_M)
    g = gaps()
    factors = {"i": it[mn["new1"]] / it[mn["new2"]], "m_new": mt[mn["new1"]] / mt[mn["new2"]],
               "m_old": mt["spec-mtpe-n1-pr33778"] / mt["spec-mtpe-n2-pr33778"], "stress": None}
    v["time"] = {"p": p, "i": it, "m": mt, "gap": g, "factors": factors, "chain": p_chain()}

    # ---- P's one-in-flight and in-flight comparisons
    base, mtp = NP.arm("qwen4", 0), NP.arm("qwen4", 2)
    one_flight = (base, mtp, base + PP.THINK_OFF, mtp + PP.THINK_OFF)
    p_gone = {t for a in one_flight for t in left_out(pdata, (a,), a.endswith(PP.THINK_OFF))}
    v["p_left_out"] = sorted(p_gone)
    v["t1"] = estimate(pdata, mtp + PP.THINK_OFF, base + PP.THINK_OFF, p_gone)
    v["t2"] = estimate(pdata, mtp, base, p_gone)
    v["f"] = {c: t_estimate(full_load_logs(pdata, mtp + SUFFIX[c], base + SUFFIX[c])) for c in ("c2", "c4")}

    # ---- allowances
    ses = QP.sessions()
    n_i = {d: math.exp(st.fmean(lr(r) for rows in ndata[NP.arm("qwen4", d)] for r in rows)
                       - st.fmean(lr(r) for rows in idata[a] for r in rows))
           for d, a in ((0, mn["base"]), (2, mn["new2"]))}
    v["allow"] = {"s": ses["s"], "build": math.log(n_i[2] / n_i[0]), "build_ratio": n_i[2] / n_i[0], "n_i": n_i}

    # ---- the stand-ins, thinking on, for thinking off
    m_gone = left_out(mdata, tuple(mn.values()))
    i_gone = left_out(idata, (mn["base"], mn["new1"], mn["new2"]))
    h_gone = left_out(hdata, h_arms)
    v["gone"] = {"m": len(m_gone), "i": len(i_gone), "h": len(h_gone)}
    v["m"] = {k: estimate(mdata, mn[x], mn[y], m_gone) for k, (x, y) in
              {"c": ("old1", "new2"), "d": ("new1", "new2"), "w": ("new1", "old1"), "e_old1": ("old1", "base"),
               "e_new1": ("new1", "base"), "e_new2": ("new2", "base")}.items()}
    v["i"] = {k: estimate(idata, mn[x], mn[y], i_gone) for k, (x, y) in
              {"d": ("new1", "new2"), "e_new1": ("new1", "base"), "e_new2": ("new2", "base")}.items()}
    v["h"] = {"stock": estimate(hdata, "spec-mtpe-n1", "spec-mtpe-n2", h_gone),
              "33778": estimate(hdata, "spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778", h_gone)}
    whole(RUN_J)
    jd = JR.load(ROOT / RUN_J)
    need(not jd["material"] and not jd["problems"], f"{RUN_J}: Phase J's report gives no verdicts")
    tab = JR.table(jd["attempts"])
    top = jd["top"]
    gd = JR.Data(tab, JR.left_out(tab), top, JR.k_of(tab, (JR.MID, top)))
    v["j"] = {}
    for level in (JR.MID, top):
        vals, gone = gd.d(JR.NEW[1], JR.O1, level)
        e = JR.estimate(vals, JR.Q2_LEVEL, gone)
        need(e["judged"], f"{RUN_J}: question 2 not judged")
        v["j"][level] = {"g": math.exp(e["m"]), "se": e["se"], "df": e["df"]}

    # ---- thinking off: the variance stand-ins, scaled to P's prompts kept and eight sub-blocks
    kept = N_PROMPTS - len(p_gone)

    def scaled(e: dict, name: str) -> dict:
        vp, vb = e["var_p"] / kept, e["var_b"] / SUB_BLOCKS
        se = math.sqrt(vp + vb)
        df = se ** 4 / (vp ** 2 / (kept - 1) + vb ** 2 / (SUB_BLOCKS - 1))
        return {"name": name, "se": se, "df": df, "var_p": e["var_p"], "var_b": e["var_b"]}

    vm_c = scaled(v["m"]["c"], "M, old d1 / new d2")
    vi_d = scaled(v["i"]["d"], "I, new d1 / new d2")
    vm_d = scaled(v["m"]["d"], "M, new d1 / new d2")
    vm_w = scaled(v["m"]["w"], "M, new d1 / old d1")
    v["kept"] = kept
    # each comparison's variance from the records that ran its two arms
    v["var"] = {"off": {"c": [vm_c], "d": [vi_d, vm_d], "w": [vm_w]}}
    for c in ("c2", "c4"):
        sd = v["f"][c]["sd"]
        main = {"name": "F's block SD", "se": sd / math.sqrt(SUB_BLOCKS), "df": SUB_BLOCKS - 1, "sd": sd}
        cons = {"name": "sqrt(2) x F's", "se": math.sqrt(2) * sd / math.sqrt(SUB_BLOCKS), "df": SUB_BLOCKS - 1,
                "sd": math.sqrt(2) * sd}
        v["var"][c] = {k: [main, cons] for k in ("c", "d", "w")}

    v["kernels"] = kernels()
    v["detector"] = detector(pdata, ndata, mdata, mn, kinds)
    tracked([NP_OUTPUT])
    v["floors"] = floors(idata, hdata, mn)
    tracked([M_REPORT])
    v["m_head"] = m_head()
    v["kn_p"] = kn_evidence(pdata, (base + PP.THINK_OFF, mtp + PP.THINK_OFF))
    v["kn_h"] = kn_evidence(hdata, ("spec-mtpe-n1-pr33778",))
    v["model"] = step_model(v, pdata)
    v["sim"] = simulate(v, mdata, idata, mn, m_gone, i_gone)
    v["pred"] = predictions(v)
    return v


def kernels() -> dict:
    rec = rows_record()
    quant = PP.products(rec)
    flo = float_products(rec)
    out = {"quant": {}, "float": {}, "flo": flo,
           "bf16": sorted({x["name"] for x in flo if x["type"] == "BF16"})}
    for level in (1, 2, 4):
        for depth in (0, 1, 2):
            out["quant"][(level, depth)] = quantised_moves(quant, depth, level)
            out["float"][(level, depth)] = float_table(flo, depth, level)
            need(out["float"][(level, depth)] == float_table(flo, depth, level, nsm=64),
                 "the float table depends on the SM count")
    return out


def detector(pdata: dict, ndata: dict, mdata: dict, mn: dict, kinds: dict) -> dict:
    out: dict = {"synthetic": []}
    for x in synthetic_strings():
        got = repeat_unit(x["text"])
        need((got is not None) == x["fires"] and (not x["fires"] or got == x["unit"]),
             f"the detector on a synthetic string of unit {x['u']}: {got!r}")
        out["synthetic"].append({k: x[k] for k in ("u", "copies", "extra", "chars", "fires")})
    base, mtp = NP.arm("qwen4", 0), NP.arm("qwen4", 2)
    one_flight = (base, mtp, base + PP.THINK_OFF, mtp + PP.THINK_OFF)
    negative = {"N's Qwen4 arms": [r for a in ndata for rows in ndata[a] for r in rows],
                "P, one in flight": [r for a in one_flight for rows in pdata[a] for r in rows]}
    out["negative"] = {k: (len(rs), sum(repeat_unit(tail_of(r)) is not None for r in rs)) for k, rs in
                       negative.items()}
    hits = []
    for a in sorted(pdata):
        for b, rows in enumerate(pdata[a]):
            for r in rows:
                got = collapse(r, depth_of(a))
                if got:
                    hits.append((a, b, r["tag"], got[0], got[1]))
    out["p_hits"] = hits
    out["m_acc"] = {}
    for k in ("old1", "new1"):
        rows = [r for block in mdata[mn[k]] for r in block]
        fired = [r for r in rows if acceptance_fires(r)]
        out["m_acc"][mn[k]] = {"requests": len(rows), "fired": len(fired),
                               "kinds": sorted({kinds[r["tag"]] for r in fired}),
                               "repeat": sum(repeat_unit(tail_of(r)) is not None for r in fired)}
    # P's F1 and F2 with this detector's counted sub-blocks left out: the MTP arm's collapses alone
    out["p_f"] = {}
    for c in ("c2", "c4"):
        held = sorted({b for a, b, _, _, _ in hits if a == mtp + SUFFIX[c]})
        logs = full_load_logs(pdata, mtp + SUFFIX[c], base + SUFFIX[c])
        out["p_f"][c] = {"held": held, **t_estimate([x for i, x in enumerate(logs) if i not in held])}
    return out


def floors(idata: dict, hdata: dict, mn: dict) -> dict:
    """The pilot's acceptance floors: half of the same file's acceptance over the first two prompts."""
    tags = [t for t, _ in prompts()][:NP.PILOT_PROMPTS]

    def share(data, a):
        rows = [r for block in data[a] for r in block if r["tag"] in tags]
        need(all(r["reasoning_content"] for r in rows), f"{a}: the floors are said to be from thinking on")
        dn = sum(r["draft_n"] for r in rows)
        need(dn > 0, f"{a}: nothing drafted over the pilot's prompts")
        return sum(r["draft_n_accepted"] for r in rows) / dn

    return {"old1": share(hdata, "spec-mtpe-n1-pr33778"), "new1": share(idata, mn["new1"]),
            "new2": PP.n_pilot_acceptance()}


def kn_evidence(data: dict, arms: tuple[str, ...]) -> dict:
    """Pairs of arm and prompt, those whose text was not the same in every block, and how many of the
    requests have reasoning text."""
    pairs = differ = requests = reasoned = 0
    for a in arms:
        texts: dict = {}
        for rows in data[a]:
            for r in rows:
                texts.setdefault(r["tag"], set()).add(NP.text(r))
                requests += 1
                reasoned += bool(r["reasoning_content"])
        pairs += len(texts)
        differ += sum(len(x) > 1 for x in texts.values())
    return {"pairs": pairs, "differ": differ, "requests": requests, "reasoned": reasoned}


def d3_steps() -> dict[str, dict]:
    """D3's step table: tokens a step, ratio and step cost by arm."""
    tracked([D3_REPORT])
    text = (ROOT / D3_REPORT).read_text(encoding="utf-8")
    head = "| arm | drafted | accepted | acceptance | steps | tokens per step | ratio | step cost |"
    need(text.count(head) == 1, f"{D3_REPORT}: the step table is not there once")
    out = {}
    for a, tps, ratio, cost in re.findall(r"^\| (spec-mtpe-n\d(?:-c\d+)?) \| \d+ \| \d+ \| [\d.]+ \| \d+ \| "
                                          r"([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", text.split(head)[1], re.M):
        out.setdefault(a, {"tps": float(tps), "ratio": float(ratio), "cost": float(cost)})
    need({"spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n2-c4", "spec-mtpe-n1-c8"} <= set(out),
         f"{D3_REPORT}: the step table lacks an arm")
    return out


def draft_calls(rows: list[dict], level: int) -> list[float]:
    """Each request's draft calls, the weight of its acceptance by position: the log's count at one in flight;
    at two and four, where the log gives none, its drafted tokens over two (a call at depth 2 drafts two)."""
    if level > 1:
        return [r["draft_n"] / 2 for r in rows]
    need(all(isinstance(r["log_draft_calls"], int) and r["log_draft_calls"] > 0 for r in rows),
         "a request at one in flight without the log's count of draft calls")
    return [r["log_draft_calls"] for r in rows]


def step_model(v: dict, pdata: dict) -> dict:
    """Depth 1 in flight, which no run measured: tokens a step from P's acceptance by draft position, pooled
    over its requests (each weighted by its draft calls, as P's report's tokens a step pools them), step cost
    from P's gain at each level and D3's ratio of depth 1's step cost to depth 2's at one in flight. Depth 1's
    cost may grow with the level as depth 2's did in P, or not at all: the two ends."""
    mtp = NP.arm("qwen4", 2)
    d3 = d3_steps()
    k = d3["spec-mtpe-n1"]["cost"] / d3["spec-mtpe-n2"]["cost"]
    gain = {1: v["t2"]["g"], 2: v["f"]["c2"]["g"], 4: v["f"]["c4"]["g"]}
    out = {"d3": d3, "k": k, "levels": {}}
    for level, suffix in ((1, ""), (2, "-c2"), (4, "-c4")):
        rows = [r for block in pdata[mtp + suffix] for r in block]
        need(all(isinstance(r["log_acc_per_pos"], list) and len(r["log_acc_per_pos"]) == 2
                 and all(isinstance(x, float) for x in r["log_acc_per_pos"]) for r in rows),
             f"{mtp + suffix}: acceptance by position")
        calls = draft_calls(rows, level)
        r1, r2 = (sum(r["log_acc_per_pos"][i] * n for r, n in zip(rows, calls)) / sum(calls) for i in (0, 1))
        c2 = (1 + r1 + r2) / gain[level]
        out["levels"][level] = {"r1": r1, "r2": r2, "gain": gain[level], "c2": c2}
        if level == 1:
            out["tokens_a_step"] = sum(r["predicted_n"] - 1 for r in rows) / sum(calls)
    c21 = out["levels"][1]["c2"]
    old_new = 1 / v["m"]["w"]["g"]
    for level, x in out["levels"].items():
        t1, t2 = 1 + x["r1"], 1 + x["r1"] + x["r2"]
        flat, grown = k * c21, k * x["c2"]
        x["d"] = sorted((t1 / t2 * x["c2"] / grown, t1 / t2 * x["c2"] / flat))
        x["new1"] = sorted((t1 / grown, t1 / flat))
        x["old1"] = [g * old_new for g in x["new1"]]
        x["c"] = [g * old_new for g in x["d"]]
    return out


def in_flight(sd: float, rho: float) -> list[list[float]]:
    """The covariance of old d1's, new d1's and new d2's contrasts to the baseline in flight: each arm's noise
    of variance sd^2 / 2, the two depth-1 arms' correlated rho. At 0 every contrast has SD sd; C and D keep it
    at any rho, and W's is sqrt(1 - rho) times it."""
    v = sd ** 2 / 2
    return [[2 * v, (1 + rho) * v, v], [(1 + rho) * v, 2 * v, v], [v, v, 2 * v]]


def simulate(v: dict, mdata: dict, idata: dict, mn: dict, m_gone: set, i_gone: set) -> dict:
    """The conditional rates and the noise draws, per condition and variance stand-in."""
    base = mn["base"]
    cm = contrasts(mdata, [(mn[k], base) for k in ("old1", "new1", "new2")] + [(mn["new1"], mn["old1"])], m_gone)
    m3 = [cm[(mn[k], base)] for k in ("old1", "new1", "new2")]
    sp_m, sb_m = covariance([x[0] for x in m3]), covariance([x[1] for x in m3])
    ci = contrasts(idata, [(mn[k], base) for k in ("new1", "new2")], i_gone)
    i2 = [ci[(mn[k], base)] for k in ("new1", "new2")]
    wp, wb = (st.variance(cm[(mn["new1"], mn["old1"])][j]) for j in (0, 1))

    def with_old(s2: list[list[float]], w: float) -> list[list[float]]:
        # I has no old file: old d1 as new d1 less an independent difference with M's new d1 / old d1 spread
        return [[s2[0][0] + w, s2[0][0], s2[0][1]], [s2[0][0], s2[0][0], s2[0][1]], [s2[1][0], s2[1][0], s2[1][1]]]

    terms = {("off", "M", None): [(sp_m, v["kept"]), (sb_m, SUB_BLOCKS)],
             ("off", "I, with M's new d1 / old d1", None): [
                 (with_old(covariance([x[0] for x in i2]), wp), v["kept"]),
                 (with_old(covariance([x[1] for x in i2]), wb), SUB_BLOCKS)]}
    for c in ("c2", "c4"):
        for var in v["var"][c]["c"]:
            for rho in RHOS:
                terms[(c, var["name"], rho)] = [(in_flight(var["sd"], rho), SUB_BLOCKS)]
    out = {}
    for key, t in terms.items():
        d = draws(f"{SEED}-sim-{'-'.join(map(str, key))}", t, SIM_TRIALS)
        # the simulator's own check: at the boundary (D and W both 0.98) the unconditional rates are nominal
        _, dd, w, _ = verdicts_at(d, {"old1": 1.3, "new1": 1.3 * NEAR, "new2": 1.3})
        out[key] = {"draws": {k: x[:SETTINGS_TRIALS] for k, x in d.items()}, "rates": conditional_rates(d),
                    "uncond_w": sum(w) / SIM_TRIALS, "uncond_d": sum(dd) / SIM_TRIALS}
    return out


def predictions(v: dict) -> dict:
    s, build = v["allow"]["s"], v["allow"]["build"]
    mi = s + build                               # a stand-in from the #33778 build
    out: dict = {"comparisons": {}, "e": {}, "settings": {}}

    def centre(name, e, allow=mi, g=None):
        return {"name": name, "g": e["g"] if g is None else g, "se": e["se"], "allow": allow}

    m, i = v["m"], v["i"]
    old_new_m = 1 / m["w"]["g"]
    chain_c = {"name": "I x M", "g": i["d"]["g"] * old_new_m, "se": math.hypot(i["d"]["se"], m["w"]["se"]),
               "allow": mi}
    c_centres = [centre("M direct", m["c"]), chain_c]
    d_centres = [centre("I", i["d"]), centre("M", m["d"])]
    w_centres = [centre("M", m["w"])] + [centre(f"J at {lv:,} tokens", x) for lv, x in v["j"].items()]
    for c in CONDITIONS:
        var = v["var"][c]
        if c == "off":
            cr = range_of(c_centres, var["c"])
            dr = range_of(d_centres, var["d"])
        else:
            x = v["model"]["levels"][LEVEL[c]]
            cr, dr = (range_of([{"name": "step model", "g": g, "se": 0.0, "allow": mi} for g in x[k]], var[k])
                      for k in ("c", "d"))
        wr = range_of(w_centres, var["w"])
        out["comparisons"][c] = {
            "c": {"range": cr, **verdict(cr, var["c"], p_slower)},
            "d": {"range": dr, **verdict(dr, var["d"], p_slower)},
            "w": {"range": wr, **verdict(wr, var["w"], p_not_slower)}}

        # family E
        if c == "off":
            def e_var(e, name):
                vp, vb = e["var_p"] / v["kept"], e["var_b"] / SUB_BLOCKS
                se = math.sqrt(vp + vb)
                return {"name": name, "se": se,
                        "df": se ** 4 / (vp ** 2 / (v["kept"] - 1) + vb ** 2 / (SUB_BLOCKS - 1))}
            chain = {"name": "I x M", "g": i["e_new1"]["g"] * old_new_m,
                     "se": math.hypot(i["e_new1"]["se"], m["w"]["se"]), "allow": mi}
            rows = {
                "old1": ([centre("M direct", m["e_old1"]), chain], [e_var(m["e_old1"], "M")]),
                "new1": ([centre("I", i["e_new1"]), centre("M", m["e_new1"])],
                         [e_var(i["e_new1"], "I"), e_var(m["e_new1"], "M")]),
                "new2": ([centre("P's T1", v["t1"], s)], [{"name": "P", "se": v["t1"]["se"], "df": v["t1"]["df"]}])}
        else:
            x = v["model"]["levels"][LEVEL[c]]
            f = v["f"][c]
            f_var = {"name": "F's block SD", "se": f["se"], "df": f["df"]}
            rows = {k: ([{"name": "step model", "g": g, "se": 0.0, "allow": mi} for g in x[k]], var["c"])
                    for k in ("old1", "new1")}
            rows["new2"] = ([centre(f"P's {'F1' if c == 'c2' else 'F2'}", f, s)], [f_var])
        out["e"][c] = {}
        for k, (centres, runs) in rows.items():
            r = range_of(centres, runs)
            out["e"][c][k] = {"range": r, "centres": centres, **verdict(r, runs, p_faster)}

        # the setting: the whole tree at every corner of C's, D's and depth 2's ranges
        co = out["comparisons"][c]
        corners = [{"new2": g2, "old1": cc * g2, "new1": dd * g2}
                   for cc in (co["c"]["range"]["lo"], co["c"]["range"]["hi"])
                   for dd in (co["d"]["range"]["lo"], co["d"]["range"]["hi"])
                   for g2 in (out["e"][c]["new2"]["range"]["lo"], out["e"][c]["new2"]["range"]["hi"])]
        shares = [settings_at(x["draws"], g) for key, x in v["sim"].items() if key[0] == c for g in corners]
        low = {k: min(sh[k] for sh in shares) for k in ("old1", "new1", "new2", "base")}
        best = max(low, key=low.get)
        out["settings"][c] = {"setting": best if low[best] >= VERDICT_P else None, "low": low,
                              "leading": sorted({max(sh, key=sh.get) for sh in shares})}
    out["c_centres"], out["d_centres"], out["w_centres"] = c_centres, d_centres, w_centres
    return out


# ------------------------------------------------------------------ printing ----
def pct(x: float, nd: int = 2) -> str:
    return f"{100 * x:.{nd}f} %"


def rg(r: dict) -> str:
    return f"{r['lo']:.4f} to {r['hi']:.4f}"


def rounded(r: dict) -> str:
    return f"{D.round2(r['lo'])} to {D.round2(r['hi'])}"


def print_schedule(v: dict) -> None:
    print("## Schedule\n")
    print(f"Seed {SEED}. One generator shuffles each condition's Williams rows: off, c2, c4, then the second "
          "pass in the same order. Super-block s holds one sub-block of each condition, in (off, c2, c4) rotated "
          "left by s mod 3.\n")
    print("| condition | row | arms, in order |")
    print("|---|---|---|")
    for c in CONDITIONS:
        for k, row in enumerate(v["squares"][c]):
            key_of = {arm(x, c): x for x in KEYS}
            print(f"| {c} | {k} | {', '.join(key_of[a] for a in row)} |")
    print("\nKeys: " + "; ".join(f"{k}: {KEY_TEXT[k]}" for k in KEYS) + ".\n")
    for c in CONDITIONS:
        b = balance(v["squares"][c])
        print(f"- {c}: each arm takes each position {', '.join(map(str, b['positions']))} times, and each of the "
              f"{b['n_pairs']} ordered pairs of arms is adjacent {', '.join(map(str, b['pairs']))} times, inside "
              f"its {SUB_BLOCKS} sub-blocks.")
    sch = v["schedule"]
    print("\n| super-block | condition | sub-block | arms, in order | the arm before its first |")
    print("|---|---|---|---|---|")
    for x in sch:
        print(f"| {x['super']} | {x['cond']} | {x['sub']} | {', '.join(x['arms'])} | {x['after'] or '-'} |")
    print()
    for c in CONDITIONS:
        at = [sum(sch[3 * s + i]["cond"] == c for s in range(SUPER_BLOCKS)) for i in range(3)]
        print(f"- {c} is first, second and third in its super-block {at[0]}, {at[1]} and {at[2]} times.")
    b = [x for x in sch if x["after"]]
    other = sum(x["after_cond"] != x["cond"] for x in b)
    print(f"- {len(b)} boundaries between sub-blocks, which no square balances; {other} of them follow a "
          "sub-block of another condition.\n")


def print_time(v: dict) -> None:
    t = v["time"]
    g, p, f = t["gap"], t["p"], t["factors"]
    print("## Time\n")
    print("An arm-run is its first request's start to its last answer; minutes, the mean over blocks.\n")
    print("| condition | no speculation | depth 2 (P) |")
    print("|---|---|---|")
    for c, label in (("off", "thinking off, one in flight"), ("c2", "two in flight"), ("c4", "four in flight")):
        print(f"| {label} | {p[NP.arm('qwen4', 0) + SUFFIX[c]]:.3f} | {p[NP.arm('qwen4', 2) + SUFFIX[c]]:.3f} |")
    print(f"| thinking on, one in flight (not run by this phase) | {p[NP.arm('qwen4', 0)]:.3f} | "
          f"{p[NP.arm('qwen4', 2)]:.3f} |")
    print(f"\n- Between arm-runs, P's {g['n']} gaps: mean {g['gap']:.3f} min. P's block: {g['block']:.1f} min over "
          f"arm-runs summing to {g['spans']:.3f}, the rest {g['rest']:.3f} min an arm-run. A block here is the "
          "eight blocks' first request to their last answer, over eight.")
    it, mt, mn = t["i"], t["m"], m_names()
    print(f"- Depth 1's arm-run over depth 2's, both with thinking on: Phase I (new file, cap 2,048) {it[mn['new1']]:.3f} over "
          f"{it[mn['new2']]:.3f}, {f['i']:.3f}, the factor used; Phase M (cap 512) {mt[mn['new1']]:.3f} over "
          f"{mt[mn['new2']]:.3f}, {f['m_new']:.3f}, on the new file and {mt['spec-mtpe-n1-pr33778']:.3f} over "
          f"{mt['spec-mtpe-n2-pr33778']:.3f}, {f['m_old']:.3f}, on the old. Applying a one-in-flight factor at two "
          "and four in flight is an assumption: no depth-1 in-flight time exists.\n")
    print("| depth 1's arm-run | minutes a super-block | 8 sub-blocks | 12 sub-blocks |")
    print("|---|---|---|---|")
    for key, label in (("i", f"x {f['i']:.3f} of depth 2's (I): the cascade's row"),
                       ("m_new", f"x {f['m_new']:.3f} (M, new file)"), ("m_old", f"x {f['m_old']:.3f} (M, old file)"),
                       ("stress", "as long as no speculation's (a reading of one assumption, not a bound)")):
        sb = sum(sub_block_minutes(p, c, f[key], g["gap"]) for c in CONDITIONS)
        print(f"| {label} | {sb:.2f} | {square_hours(p, f[key], g['gap']):.2f} h | "
              f"{square_hours(p, f[key], g['gap'], 12):.2f} h |")
    print("\n- Minutes a sub-block at the cascade's row, arm-runs alone: "
          + ", ".join(f"{c} {sub_block_minutes(p, c, f['i'], 0.0):.1f}" for c in CONDITIONS) + "; with the four gaps: "
          + ", ".join(f"{c} {sub_block_minutes(p, c, f['i'], g['gap']):.1f}" for c in CONDITIONS) + ".")
    hours = square_hours(p, f["i"], g["gap"])
    print(f"- The cascade, on the cascade's row against {CASCADE_H} h: {hours:.2f} h, {cascade(hours)}.")
    ch = t["chain"]
    over = (ch["preflight_pilot"] + ch["preflight_run"] + PILOT_ASSUMED_MIN) / 60
    print(f"- P's serial preflights took {ch['preflight_pilot']:.1f} min (pilot chain) and "
          f"{ch['preflight_run']:.1f} min (run), its pilot {ch['pilot']:.2f} min. With two such preflights and "
          f"{PILOT_ASSUMED_MIN:.0f} min of pilot (assumed), pilot chain start to last answer is "
          f"{hours + over:.1f} h on the cascade's row and {square_hours(p, None, g['gap']) + over:.1f} h on the "
          "last, before retries and before a longer suite.\n")


def print_precision(v: dict) -> None:
    print("## Precision and power\n")
    print("Families C, D and W act on the two-sided 96.67 % interval (one-sided 98.33 %). In flight the "
          "variance stand-in is the SD over P's eight blocks of the log ratio of full-load rates of depth 2 "
          "against no speculation, or sqrt(2) times it for two MTP arms each as noisy as that ratio.\n")
    for c, label in (("c2", "F1"), ("c4", "F2")):
        f = v["f"][c]
        lo, hi = A.interval(f["m"], f["se"], f["df"], PP.F_LEVEL)
        print(f"- P's {label}, recomputed: {f['g']:.4f} ({math.exp(lo):.4f} to {math.exp(hi):.4f}, "
              f"{pct(PP.F_LEVEL)}), block SD {pct(f['sd'])}.")
    print("\n| sub-blocks | two in flight | at sqrt(2) | four in flight | at sqrt(2) |")
    print("|---|---|---|---|---|")
    for n in (8, 5, 4):
        cells = []
        for c in ("c2", "c4"):
            sd = v["f"][c]["sd"]
            cells += [pct(half_width(k * sd / math.sqrt(n), n - 1)) for k in (1, math.sqrt(2))]
        print(f"| {n} | " + " | ".join(cells) + " |")
    print(f"\nThe bound's distance above the estimate. Thinking off, Phase H's estimator, each variance stand-in "
          f"scaled to {v['kept']} prompts (100 less P's left out) and {SUB_BLOCKS} sub-blocks:\n")
    print("| variance stand-in | per-prompt variance | per-block variance | SE | bound's distance |")
    print("|---|---|---|---|---|")
    off = v["var"]["off"]
    for x in [*off["c"], *off["d"], *off["w"]]:
        print(f"| {x['name']} | {x['var_p']:.3g} | {x['var_b']:.3g} | {x['se']:.5f} | "
              f"{pct(half_width(x['se'], x['df']))} |")
    print(f"\nContext, thinking on, one in flight: Phase H's old file depth 1 over depth 2, "
          f"{v['h']['stock']['g']:.4f} on the stock build and {v['h']['33778']['g']:.4f} on #33778's, SE "
          f"{v['h']['stock']['se']:.5f} and {v['h']['33778']['se']:.5f} over 100 prompts and 6 blocks.\n")
    print("Each comparison's thinking-off variance is that of the records that ran its two arms: C's is M's alone "
          "(I ran no old file), D's I's and M's, W's M's. In flight no record ran the two arms that C, D or W "
          "compares: F's block SD stands for each, and for W it is the value at uncorrelated noise, its largest "
          "under a correlation of 0 or more.\n")
    in_flight_cols = {fam: [(f"{c}: {x['name']}", x) for c in ("c2", "c4") for x in v["var"][c][fam]]
                      for fam in ("c", "w")}
    for title, prob, cols in (
            ("C or D shows more than 2 % slower", p_slower,
             [(f"off, C: {x['name']}", x) for x in off["c"]] + [(f"off, D: {x['name']}", x) for x in off["d"]]
             + in_flight_cols["c"]),
            ("W shows not more than 2 % slower", p_not_slower,
             [(f"off: {x['name']}", x) for x in off["w"]] + in_flight_cols["w"])):
        print(f"The probability that {title}, at a true ratio:\n")
        print("| true ratio | " + " | ".join(label for label, _ in cols) + " |")
        print("|---|" + "---|" * len(cols))
        for r in TRUE_RATIOS:
            print(f"| {r:.3f} | " + " | ".join(f"{prob(r, x['se'], x['df']):.3f}" for _, x in cols) + " |")
        print()


def combined_bound() -> tuple[float, float]:
    """C's, D's and W's one-sided levels at a condition and E's over its three arms: per condition, and over
    the three."""
    per = 3 * (1 - C_LEVEL) / 2 + 3 * (1 - E_LEVEL) / 2
    return per, len(CONDITIONS) * per


def print_sim(v: dict) -> None:
    print("## The D and W simulations\n")
    print(f"{SIM_TRIALS:,} draws of each stand-in: each comparison's estimation error, and its standard error "
          "from a draw of the sample covariance. Thinking off takes Phase M's covariance of the three MTP arms' "
          "log ratios to the baseline, over prompts and over blocks; its second stand-in takes I's for the new "
          "file's arms, and old d1 as new d1 plus an independent difference of M's new d1 / old d1 spread. No "
          "record ran the two files' depth-1 arms in flight, so "
          "nothing says how the noise of the two depth-1 arms goes together: each arm's noise has the stand-in's "
          "variance over two, and the two depth-1 arms' is taken at correlations "
          + ", ".join(f"{x:g}" for x in RHOS[:-1]) + f" and {RHOS[-1]:g}: a rate there is given from its least to "
          "its most over these, not as one number. W is read where C did not move; D "
          "where C moved, and on the other branch where the decision turns on it. Each rate is at the null's "
          "boundary, the tested ratio exactly 0.98. The nominal rate is 1.67 %. The unconditional rates do not "
          "depend on the correlation: their spread over it is the draws' own noise.\n")
    groups: dict = {}
    for (c, name, _), x in v["sim"].items():
        groups.setdefault((c, name), []).append(x)
    print("| condition | stand-in | W unconditional | D unconditional |")
    print("|---|---|---|---|")
    for (c, name), xs in groups.items():
        print(f"| {c} | {name} | {spread([x['uncond_w'] for x in xs])} | {spread([x['uncond_d'] for x in xs])} |")
    for key, title in (("w", "W, given C did not move"), ("d_moved", "D, given C moved")):
        print(f"\n{title}, at each true ratio of old d1 over new d2: the rate, and in brackets the share of draws "
              "in which the comparison is read (a dash below 1 in 100).\n")
        truths = [r["c"] for r in next(iter(v["sim"].values()))["rates"][key]]
        print(f"| condition | stand-in | {' | '.join(f'{t:.2f}' for t in truths)} |")
        print("|---|---|" + "---|" * len(truths))
        for (c, name), xs in groups.items():
            print(f"| {c} | {name} | "
                  + " | ".join(share([x["rates"][key][j] for x in xs]) for j in range(len(truths))) + " |")
    reached = max(r["n"] for x in v["sim"].values() for r in x["rates"]["d_other"])
    need(reached == 0, f"{reached} draws reach D on the branch where C did not move: this text says none does")
    print("\n**D on the other branch.** Where C did not move, the decision turns on D only when W's new file is "
          "not taken, the old file is not eligible and the new one is at depth 1 and at depth 2. No draw got "
          "there, under any "
          "stand-in or correlation: not at any true ratio above, nor with old d1's gain over no speculation at "
          f"{', '.join(f'{g:.2f}' for g in D_OLD_GAINS)} and old d1 over new d2 at "
          f"{', '.join(f'{x:.2f}' for x in D_OLD_C)}. There is no rate for that branch.")
    one, e_one = (1 - C_LEVEL) / 2, (1 - E_LEVEL) / 2
    per, total = combined_bound()
    print(f"\n**The combined bound.** C, D and W err in their tested direction at most {pct(one)} each per "
          f"condition and E at most {pct(3 * e_one)} over the condition's three arms: {pct(per)} per condition, "
          f"{pct(total, 1)} over three. It is a union over unconditional events, each at most its nominal rate "
          "whether the comparison is read or not, so a conditional rate above nominal does not enter it. The "
          "simulated rates beside it: each conditional rate the largest over the true ratios above at which the "
          "comparison is read in 1 draw in 100 or more, with that share; then the largest share of draws in which "
          "the comparison is read and wrong, D's on either branch. A range is over the correlations. In flight, D's "
          "rate given C moved rises with the correlation, towards every draw as it nears 1: its range is no bound "
          "and none of it is registered; the union bound is what holds:\n")
    print("| condition | stand-in | W given C did not move | D given C moved | D read and wrong "
          "| W read and wrong |")
    print("|---|---|---|---|---|---|")
    for (c, name), xs in groups.items():
        print(f"| {c} | {name} | {share([most(x['rates']['w']) for x in xs])} | "
              f"{share([most(x['rates']['d_moved']) for x in xs])} | "
              f"{spread([max(x['rates']['d_wrong']) for x in xs])} | "
              f"{spread([max(y['joint'] for y in x['rates']['w']) for x in xs])} |")
    print()


def spread(values: list[float]) -> str:
    """One percentage where the values print alike, else the least to the most."""
    lo, hi = pct(min(values)), pct(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def share(rows: list[dict | None]) -> str:
    """One truth's conditional rate, at each correlation: its spread, and the share of draws it is over; a
    dash where no correlation reads the comparison in 1 draw in 100."""
    got = [r for r in rows if r is not None and r["rate"] is not None and r["read"] >= 0.01]
    return "-" if not got else f"{spread([r['rate'] for r in got])} ({max(r['read'] for r in got):.3f})"


def most(rows: list[dict]) -> dict | None:
    got = [y for y in rows if y["rate"] is not None and y["read"] >= 0.01]
    return max(got, key=lambda y: y["rate"]) if got else None


def print_kernels(v: dict) -> None:
    k = v["kernels"]
    print("## Kernels at depth 1\n")
    print(f"From `{ROWS}` and the build's thresholds. Nominal widths: a verification batch carries depth + 1 "
          "tokens a sequence, the catch-up as many, a draft step one a sequence; prompt processing mixed into a "
          "batch and slots near their cap or stopped change them.\n")
    print("Quantised products that leave MMVQ:\n")
    print("| in flight | arm | decode or verification (target) | catch-up | draft |")
    print("|---|---|---|---|---|")
    for level in (1, 2, 4):
        for depth in (0, 1, 2):
            w, q = widths(depth, level), k["quant"][(level, depth)]
            cells = [f"width {w['target']}: {PP.counted(q['target'])}"]
            cells += ["-", "-"] if depth == 0 else [PP.counted(q["catch-up"]),
                                                    f"width {w['draft']}: {PP.counted(q['draft'])}"]
            print(f"| {level} | {'no speculation' if depth == 0 else f'depth {depth}'} | " + " | ".join(cells) + " |")
    n32 = sum(1 for x in k["flo"] if x["type"] == "F32")
    print(f"\nFloat products, which have their own kernels: {len(k['bf16'])} BF16 tensors "
          f"({sum(not n.startswith(PP.MTP_LAYER) for n in k['bf16'])} in blocks 0 to 39, "
          f"{sum(n.startswith(PP.MTP_LAYER) for n in k['bf16'])} in the MTP layer: the sparse layers' indexer q "
          f"(512 rows) and k (128 rows) projections, and ple_key and ple_value) and {n32} F32 MoE router gates "
          f"(ffn_gate_inp, 256 rows; ffn_gate_inp_shexp, 1 row). Kernel counts by pass:\n")
    print("Against no speculation at the same number in flight, the target pass's float products whose kernel "
          "differs:\n")
    print("| in flight | depth 1 | depth 2 |")
    print("|---|---|---|")
    for level in (1, 2, 4):
        cells = []
        for depth in (1, 2):
            moved: dict = {}
            for x in k["flo"]:
                if not in_pass(x, "target"):
                    continue
                before, after = (float_kernel(x["type"], x["ne00"], x["ne01"], widths(d, level)["target"])
                                 for d in (0, depth))
                if before != after:
                    key = (float_kind(x), before, after)
                    moved[key] = moved.get(key, 0) + 1
            cells.append("; ".join(f"{n} {kind}: {b4} to {af}" for (kind, b4, af), n in sorted(moved.items()))
                         or "none")
        print(f"| {level} | " + " | ".join(cells) + " |")
    print("\nEvery float product's kernel, by pass:\n")
    print("| in flight | arm | target | catch-up | draft |")
    print("|---|---|---|---|---|")
    for level in (1, 2, 4):
        for depth in (0, 1, 2):
            w, t = widths(depth, level), k["float"][(level, depth)]
            cells = []
            for p in ("target", "catch-up", "draft"):
                if p not in t:
                    cells.append("-")
                    continue
                cells.append(f"width {w[p]}: " + ", ".join(
                    f"{kind} " + "/".join(f"{n} {x}" for x, n in sorted(got.items(), key=lambda y: KERNELS.index(y[0])))
                    for kind, got in sorted(t[p].items())))
            print(f"| {level} | {'no speculation' if depth == 0 else f'depth {depth}'} | " + " | ".join(cells) + " |")
    print(f"\nThe BF16 kernels' few-row branch compares rows x width x 256 with the card's SM count x "
          f"{BUDGET_MAX_K}; with {NSM} SMs (an RTX 3090's, which no run records) or any number from 64 the table "
          "is the same. Sources (4897f076): "
          + "; ".join(f"{name} `{f}` {line}" for name, (f, line) in FLOAT_SOURCES.items()) + ".\n")


def print_detector(v: dict) -> None:
    d = v["detector"]
    print("## The collapse detector\n")
    print(f"The repeat rule: at least ceil(256 / u) whole consecutive copies of a unit of 1 to {REPEAT_MAX} "
          f"characters in the last {PP.TAIL_TOKENS} tokens. The acceptance rule, from depth {ACC_MIN_DEPTH} "
          f"alone: at least {PP.ACC_COLLAPSE} of at least {PP.ACC_MIN_DRAFTED} drafted tokens accepted.\n")
    print(f"Synthetic strings, seed `{DETECTOR_SEED}`, each unit with no shorter period, no other run reaching "
          "the threshold, the neighbours not continuing the run:\n")
    print("| unit | whole copies | more characters | characters | must fire | fired |")
    print("|---|---|---|---|---|---|")
    for x in d["synthetic"]:
        yes = "yes" if x["fires"] else "no"
        print(f"| {x['u']} | {x['copies']} | {x['extra']} | {x['chars']} | {yes} | {yes} |")
    print("\nObserved, the repeat rule alone: " + "; ".join(f"{k}: {n} of {r:,} responses fire"
                                                             for k, (r, n) in d["negative"].items()) + ".")
    print("\nP's responses under this detector (consistency, not a known positive: the limit of "
          f"{REPEAT_MAX} characters comes from a search run after P's results):\n")
    print("| arm | block | prompt | rule | unit |")
    print("|---|---|---|---|---|")
    for a, b, t, rule, u in d["p_hits"]:
        print(f"| {a} | {b} | {t} | {rule} | {u or ''} |")
    print()
    for c, label in (("c2", "F1"), ("c4", "F2")):
        x = d["p_f"][c]
        print(f"- P's {label} with the MTP arm's counted sub-blocks left out (blocks "
              f"{', '.join(map(str, x['held'])) or 'none'}): {x['g']:.4f} over {x['blocks']} blocks.")
    print("\nPhase M's depth-1 arms, the acceptance rule that does not apply at depth 1:\n")
    for a, x in d["m_acc"].items():
        print(f"- {a}: {x['fired']} of {x['requests']:,} requests, prompts of kind {', '.join(x['kinds'])}; "
              f"{x['repeat']} of them also fire the repeat rule.")
    print()


def print_floors(v: dict) -> None:
    f = v["floors"]
    print("## The pilot's acceptance floors\n")
    print(f"Over each arm's first {NP.PILOT_PROMPTS} prompts, half of the acceptance the same file and depth had "
          "over them, in runs with thinking on:\n")
    print(f"- old file, depth 1: {NP.PILOT_ACCEPT_SHARE} x {f['old1']:.3f} = {NP.PILOT_ACCEPT_SHARE * f['old1']:.3f} "
          "(Phase H's #33778 depth-1 arm)")
    print(f"- new file, depth 1: {NP.PILOT_ACCEPT_SHARE} x {f['new1']:.3f} = {NP.PILOT_ACCEPT_SHARE * f['new1']:.3f} "
          "(Phase I's depth-1 arm)")
    print(f"- new file, depth 2: {f['new2']['floor']}, P's floor\n")


def print_predictions(v: dict) -> None:
    pr, al, mod = v["pred"], v["allow"], v["model"]
    print("## Predictions\n")
    print(f"A range is exp(ln g +- (1.96 sqrt(se_standin^2 + se_run^2) + s)), spanning every stand-in and every "
          f"variance stand-in; s is added linearly: {al['s']:.4f} for a replication of P on this build (the "
          f"session allowance, N against P), plus ln {al['build_ratio']:.5f} = {al['build']:.4f} (I against N at "
          f"depth 2) for a stand-in from the #33778 build. A direction or a setting is predicted only where the "
          f"same outcome has probability at least {VERDICT_P} at both ends of every range and under each variance "
          "stand-in.\n")
    print("Stand-ins, thinking on (they stand in for thinking off; no adjustment for P's T3):\n")
    print("| stand-in | ratio | se |")
    print("|---|---|---|")
    for label, group in (("old d1 / new d2", pr["c_centres"]), ("new d1 / new d2", pr["d_centres"]),
                         ("new d1 / old d1", pr["w_centres"])):
        for x in group:
            print(f"| {label}: {x['name']} | {x['g']:.4f} | {x['se']:.5f} |")
    print(f"\nPhase M registered its head at depth 1 as {v['m_head']}, taken with both files' baselines; arm "
          f"against arm, which is what W compares and what the ranges use, it is {v['m']['w']['g']:.4f}.\n")
    print("The step model for depth 1 in flight (acceptance by position from P, pooled over requests by their "
          "draft calls, P's gain at the level, D3's step "
          f"cost of depth 1 over depth 2 at one in flight, {mod['d3']['spec-mtpe-n1']['cost']:.3f} / "
          f"{mod['d3']['spec-mtpe-n2']['cost']:.3f} = {mod['k']:.4f}; depth 1's cost either growing with the level "
          "as depth 2's did or not at all):\n")
    print("| in flight | r1 | r2 | depth 2's gain (P) | depth 2's step cost | new d1 gain | new d1 / new d2 |")
    print("|---|---|---|---|---|---|---|")
    for level, x in mod["levels"].items():
        print(f"| {level} | {x['r1']:.3f} | {x['r2']:.3f} | {x['gain']:.4f} | {x['c2']:.3f} | "
              f"{x['new1'][0]:.4f} to {x['new1'][1]:.4f} | {x['d'][0]:.4f} to {x['d'][1]:.4f} |")
    d3 = mod["d3"]
    x = mod["levels"][1]
    at_one, i_d, m_d = x["d"][0], v["i"]["d"]["g"], v["m"]["d"]["g"]
    print(f"\nAt one in flight 1 + r1 + r2 is {1 + x['r1'] + x['r2']:.4f}; the requests' tokens after the first "
          f"over their draft calls, P's report's tokens a step, are {mod['tokens_a_step']:.4f}. There the model "
          f"gives new d1 / new d2 {at_one:.4f} against {i_d:.4f} (I) and {m_d:.4f} (M): {pct(at_one / i_d - 1, 1)} "
          f"and {pct(at_one / m_d - 1, 1)} above what was measured, as large as the 2 % margin that C and D test. "
          "Nothing shows it nearer in flight, and no range adds an error for it. D3's depth-1 step cost grew "
          f"{d3['spec-mtpe-n1-c8']['cost'] / d3['spec-mtpe-n1']['cost']:.3f} times from one to eight in flight, its "
          f"depth 2's {d3['spec-mtpe-n2-c4']['cost'] / d3['spec-mtpe-n2']['cost']:.3f} times from one to four.\n")
    print("| condition | comparison | range | rounded | probability of its verdict, least to most | outcome |")
    print("|---|---|---|---|---|---|")
    for c in CONDITIONS:
        for k, label in (("c", "C: old d1 / new d2, more than 2 % slower"),
                         ("d", "D: new d1 / new d2, more than 2 % slower"),
                         ("w", "W: new d1 / old d1, not more than 2 % slower")):
            x = pr["comparisons"][c][k]
            print(f"| {c} | {label} | {rg(x['range'])} | {rounded(x['range'])} | {x['p_min']:.3f} to "
                  f"{x['p_max']:.3f} | {x['out']} |")
    print("\n| condition | arm over no speculation | stand-ins | range | rounded | P(faster), least | outcome |")
    print("|---|---|---|---|---|---|---|")
    for c in CONDITIONS:
        for k, x in pr["e"][c].items():
            names = "; ".join(sorted({f"{y['name']} {y['g']:.4f}" for y in x["centres"]}))
            print(f"| {c} | {KEY_TEXT[k]} | {names} | {rg(x['range'])} | {rounded(x['range'])} | "
                  f"{x['p_min']:.3f} | {E_WORDS[x['out']]} |")
    print(f"\n| condition | setting | least share of draws, over every corner, stand-in and correlation "
          f"({SETTINGS_TRIALS:,} draws of each) | most frequent setting at some corner |")
    print("|---|---|---|---|")
    for c in CONDITIONS:
        x = pr["settings"][c]
        print(f"| {c} | {KEY_TEXT[x['setting']] if x['setting'] else 'not predicted'} | "
              + ", ".join(f"{KEY_TEXT[k]} {x['low'][k]:.3f}" for k in x["low"]) + " | "
              + "; ".join(KEY_TEXT[k] for k in x["leading"]) + " |")
    print()
    for i, line in enumerate(prediction_lines(v), 1):
        print(f"{i}. {line}")
    print("\nScoring, as P's: a range on the point estimate rounded half up to two decimals, inclusive; a "
          "direction on the verdict; a prediction whose comparison is not judged or not read, or that uses an arm "
          "failing the crash rule, is not scored.")


def prediction_lines(v: dict) -> list[str]:
    """The list, word for word, from the outcomes above."""
    pr = v["pred"]
    kn, kh = v["kn_p"], v["kn_h"]
    need(kn["differ"] == 0 and kh["differ"] == 0, "a text differed between blocks: nothing predicts the known negative")
    need(kh["reasoned"] == kh["requests"] and kn["reasoned"] == 0,
         "Phase H's arm did not run with thinking on, or P's thinking-off arms wrote reasoning text")
    out = [f"The known negative holds over the four thinking-off arms. (P's thinking-off arms: {kn['differ']} of "
           f"{kn['pairs']} pairs of arm and prompt differed over {BLOCKS_P} blocks; Phase H's #33778 depth-1 arm on "
           f"the old file, which ran with thinking on: {kh['differ']} of {kh['pairs']} over {BLOCKS_H}. The old file "
           "has not run on this build.)"]

    faster = [(c, k) for c in CONDITIONS for k, x in pr["e"][c].items() if x["out"] == "shown"]
    rest = [(c, k) for c in CONDITIONS for k in pr["e"][c] if (c, k) not in faster]
    modelled = [c for c, k in faster if c != "off" and k == "new1"]
    text = (f"Family E: {'every one of the nine MTP arms' if not rest else f'{len(faster)} of the nine MTP arms'} "
            "is faster than no speculation at its condition")
    if rest:
        text += " (" + "; ".join(f"{KEY_TEXT[k]} at {c}: {E_WORDS[pr['e'][c][k]['out']]}" for c, k in rest) + ")"
    if modelled:
        text += f" (depth 1 at {' and '.join(modelled)} rests on the step model alone: no run measured it)"
    text += "; the new file at depth 2 over no speculation rounds to " + "; ".join(
        f"{rounded(pr['e'][c]['new2']['range'])} at {c}" for c in CONDITIONS)
    text += " (replications of P's T1, F1 and F2)."
    out.append(text)

    def comparison_line(c: str, k: str, what: str, with_range: bool) -> str:
        x = pr["comparisons"][c][k]
        if x["out"] == "not predicted":
            return f"{what}: not predicted"
        verb = {"shown": "shown", "not shown": "not shown"}[x["out"]]
        line = f"{what}: {verb} more than 2 % slower" if k != "w" else f"{what}: {verb} not more than 2 % slower"
        if with_range:
            line += f", its estimate rounded to two decimals within {rounded(x['range'])}"
        return line

    out.append(comparison_line("off", "c", "C at thinking off, the old file at depth 1 against the new at depth 2",
                               True) + ".")
    out.append(comparison_line("off", "d", "D at thinking off, the new file at depth 1 against depth 2", False) + ".")
    out.append("; ".join(comparison_line(c, k, f"{k.upper()} at {c}", False) for c in ("c2", "c4")
                         for k in ("c", "d")) + ".")
    w = "; ".join(comparison_line(c, "w", f"W at {c}", False) for c in CONDITIONS)
    out.append(w + " (W is read only where C does not move).")
    out.append("The setting: " + "; ".join(
        f"{c}: {KEY_TEXT[pr['settings'][c]['setting']] if pr['settings'][c]['setting'] else 'not predicted'}"
        for c in CONDITIONS) + ".")
    return out


def print_inputs() -> None:
    print("## Inputs\n")
    print(f"- Run records, each as HEAD holds it, every prompt once at its first attempt in every arm-run, with "
          "every field read: "
          f"`{RUN_P}`, `{RUN_N}`, `{RUN_I}`, `{RUN_M}`, `{RUN_H}`; `{RUN_J}` through analysis/j_report.py.")
    print(f"- `{PROMPTS}`, `{ROWS}` and `{BUILD_RECORD}`, each at its sha256.")
    print(f"- `{D3_REPORT}`, its step table; `{M_REPORT}`, its head at depth 1; `{NP_OUTPUT}`, the pilot floor "
          "at depth 2.")
    print(f"- P's chain logs, `{CHAIN_P_PILOT}` and `{CHAIN_P_RUN}`, and env.txt of `{PILOT_P}` and `{RUN_P}`.")


def render(v: dict) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("# Phase R planning figures\n")
        print("Printed by `analysis/r_predictions.py`: thinking off and two and four requests in flight, at 420 W "
              "and stock clocks on llama.cpp 4897f076, Phase H's 100 prompts, cap 2,048, greedy.\n")
        print_schedule(v)
        print_time(v)
        print_precision(v)
        print_sim(v)
        print_kernels(v)
        print_detector(v)
        print_floors(v)
        print_predictions(v)
        print()
        print_inputs()
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--section"]:
        print("REFUSED: the registration's section is not written; run without arguments for its figures",
              file=sys.stderr)
        return 2
    if argv:
        print("usage: r_predictions.py [--section]", file=sys.stderr)
        return 2
    try:
        sys.stdout.write(render(figures()))
    except (Refused, OSError, KeyError, ValueError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
