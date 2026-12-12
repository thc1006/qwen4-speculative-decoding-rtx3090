"""Phase J (MTP at long context on the #33778 build: the old file at depth 1, the
setting for requests of 65,536 tokens or more, against the new file at depths 2
and 3): planning figures, predictions, and the section's text.

    python3 analysis/j2_predictions.py > analysis/j2_predictions_output.md
    python3 analysis/j2_predictions.py --section

The second form prints PREREGISTRATION.md's "## Phase J:" section whole; the
registration must be it, byte for byte.

Nothing here is measured. Every input is read from a file this repository
commits, and the script stops if a file lacks the line it reads or a run does
not have the shape the figures assume. Every output is a derivation under the
assumptions stated with it, not evidence.

Inputs:

- Phase G's run, results/g1_20261208_110258, read with analysis/g_report.py's
  loader: its requests at 1,024, 65,536 and 113,664 tokens (the change of each
  depth's gain from 1,024 to the long levels, the response lengths, the request
  times and the terms by document and block that stand for this run's), its
  telemetry and its three load pilots (peak memory).
- Phase M's run, results/m1_20261210_164550, read with analysis/m_report.py's
  loader: each arm's rate against its own file's baseline on short prompts,
  tokens a step, and the terms that scale Phase G's to depth 3 and to the new
  head at depth 1; its load pilot, results/pilot/mload_20261210_161733 (peak
  memory by depth and file); and its report's known negative.
- Phase H's run through analysis/i_predictions.py (an arm-run's time beyond its
  requests, against Phase M's with two files alternating), and its report,
  analysis/h_report_h1_20261209_021336.md (#33778's effect at depths 1 and 2).
- The model files' record, docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json, and
  Phase M's section, which state each file's path, sha256 and size.
- Phase A's server log named by analysis/g_predictions.py's A_LOG (the memory
  CUDA reports), and bench/g_sources.json through analysis/g_report.py's
  prompt_meta (the documents and their order).
- The manifests of Phase G's prompts at -c 114688 and of the memory fallback at
  -c 106496, and Phase G's registration (its hang limits).

In a git work tree the script refuses a run directory that holds a file git
does not track or a tracked file that was modified. Python 3 standard library
only.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import hashlib
import io
import itertools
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
import g_predictions as GP  # noqa: E402
import g_report as G  # noqa: E402
import h_predictions as HP  # noqa: E402
import i_predictions as IP  # noqa: E402
import m_predictions as MP  # noqa: E402
import m_report as MR  # noqa: E402

RUN_G = "results/g1_20261208_110258"
PILOT_G = "results/pilot/gload_20261208_101610"
RUN_M = "results/m1_20261210_164550"
PILOT_M = "results/pilot/mload_20261210_161733"
M_REPORT = "analysis/m_report_m1_20261210_164550.md"
H_REPORT = "analysis/h_report_h1_20261209_021336.md"
WEIGHTS = "docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json"
OLD_DIR, NEW_DIR = "models/UD-IQ4_XS", "models/UD-IQ4_XS-mtp1207"
PREREG = "PREREGISTRATION.md"
HEADING = "## Phase J: the old file at depth 1 against the new file at long context"

CTX = "114688"
TOP = G.TOPS[CTX]                          # 113,664
LOW = 1024
LEVELS = (G.MID, TOP)                      # 65,536 and 113,664
MANIFEST = str(G.manifest_path(CTX).relative_to(ROOT))
DOCS = G.DOCS                              # b1 c1 b2 c2 b3 c3 b4 c4
G_BASE, G_N1, G_N2 = G.ARMS                # Phase G's arms on the stock build and the old file

BASE = MP.NEW_BASE                         # baseline-pr33778-mtp1207
O1 = MP.OLD[1]                             # spec-mtpe-n1-pr33778: the old file at depth 1, the setting now
NEW = {n: MP.NEW[n] for n in (1, 2, 3)}    # spec-mtpe-nN-pr33778-mtp1207
NOSTREAM = f"{NEW[2]}-nostream"
ARMS = (BASE, O1, NEW[1], NEW[2], NEW[3], NOSTREAM)   # one 6 x 6 Williams square
STREAMED = ARMS[:-1]
CANDIDATES = (NEW[2], NEW[3])              # the settings that may replace O1
SETTINGS = (O1, *CANDIDATES)               # the arms a decision may give
DEPTH = {O1: 1, NEW[1]: 1, NEW[2]: 2, NEW[3]: 3, NOSTREAM: 2}
FILE = {BASE: "new", O1: "old", NEW[1]: "new", NEW[2]: "new", NEW[3]: "new", NOSTREAM: "new"}
G_OF = {BASE: G_BASE, O1: G_N1, NEW[1]: G_N1, NEW[2]: G_N2, NEW[3]: G_N2, NOSTREAM: G_N2}
SEED = 20261223
BLOCKS = len(ARMS)                         # an even number of arms: a block for each
MIN_BLOCKS = 4                             # of the six, for a document kept in a comparison
MAX_DOCS_OUT = G.MAX_DOCS_OUT              # 2 of eight
GEN = G.MAX_TOKENS                         # 512
ALPHA = 0.05
KN_LEVEL = 0.90
PC_LEVEL = 1 - ALPHA / (len(SETTINGS) * len(LEVELS))       # three settings x two levels
CHOICE_ONE_SIDED = 1 - ALPHA / len(CANDIDATES)             # Phase A's one-sided 95 %, Bonferroni over two
CHOICE_TWO_SIDED = 1 - 2 * ALPHA / len(CANDIDATES)
Q2_LEVEL = 1 - ALPHA / len(LEVELS)                         # the new head at depth 1, at two levels
NEAR = 0.98
WORTH = 1.01
EQUIV = 0.01
END_GAP = 16                               # the sensitivity reading's window ends at k - 16
FAR = 0.75                                 # a cell's k far below its median length, described
SIM_N = 20000                              # draws of the rule's outcome under a scenario
SIM_SEED = 20261223
CS_SD = 0.01                               # an assumed cell-by-session spread, for the stress column
MARGIN_MIB = GP.MARGIN_MIB                 # 512
HANG_PIECES = GP.HANG_CHUNKS               # pieces of 150 to 340 tokens hung in the replay, with the offsets
PILOT_REQUESTS = (("b1", G.MID), ("b1", TOP), ("c1", TOP), ("b1", G.MID))
PILOTS_G = {131072: "results/pilot/gload_20261208_074549", 122880: "results/pilot/gload_20261208_094721",
            114688: PILOT_G}
FALLBACK_CTX = 106496
FALLBACK_TOP = FALLBACK_CTX - 1024
FALLBACK_MANIFEST = "bench/g_prompts_manifest_106496.json"
SCENARIOS = {
    "a": "Phase G's ratios on these documents, each depth's times Phase H's #33778 effect at that depth and, on "
         "the new file, Phase M's head effect at that depth",
    "b": "as a, with the new head's effect gone at long context",
    "c": "as b, with #33778's effects gone too: Phase G's ratios as measured on the stock build",
    "d": "each arm's gain over its file's baseline on Phase M's short prompts, changed from 1,024 tokens to the "
         "level as Phase G's arm of the same depth changed",
    "e": "as d, with the new head's change gone",
}
# the scenarios on Phase G's own documents, and those on Phase M's prompts
ON_G = ("a", "b", "c")
# the designs weighed on 2026-12-12: (arms, blocks, what the design loses); the square needs a block for each
# arm, two when the number of arms is odd (tests/test_j2_predictions.py holds each to it)
OPTIONS = {
    "a": ((BASE, O1, NEW[2], NEW[3], NOSTREAM), 10, "the new head at depth 1"),
    "b": ((BASE, O1, NEW[2], NEW[3]), 4, "the known negative and the new head at depth 1"),
    "b8": ((BASE, O1, NEW[2], NEW[3]), 8, "the known negative and the new head at depth 1"),
    "c": (ARMS, BLOCKS, "nothing the decision uses"),
}
REGISTERED = "c"

WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten"}

untracked_or_modified = HP.untracked_or_modified


# ------------------------------------------------------------- reading ----
def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def grab(rel: str, pattern: str) -> re.Match:
    m = re.search(pattern, read(rel), re.M)
    if not m:
        raise SystemExit(f"{rel}: no line matches {pattern!r}")
    return m


def tracked_only(rel: str) -> None:
    bad = untracked_or_modified(rel)
    if bad:
        raise SystemExit(f"{rel}: holds files git does not track or that were modified "
                         f"({len(bad)}, first {bad[0]}); the planning figures read tracked results only")


def load_g1():
    """Phase G's counted requests at 1,024, 65,536 and 113,664, {(arm, block, document, level): row},
    the blocks and the run's data, after checking the shape the figures rest on."""
    tracked_only(RUN_G)
    data = G.load(ROOT / RUN_G)
    if data["ctx"] != CTX or data["top"] != TOP:
        raise SystemExit(f"{RUN_G}: ran at -c {data['ctx']}, not {CTX}")
    tab = G.table(data["attempts"])
    blocks = sorted({k[1] for k in tab})
    used = (LOW, *LEVELS)
    rows = {(a, b, p, lv): tab[(a, b, G.tag_of(p, lv))]["row"]
            for a in G.ARMS for b in blocks for p in DOCS for lv in used if (a, b, G.tag_of(p, lv)) in tab}
    if blocks != list(range(G.REPEATS)) or any((a, b, p, lv) not in rows
                                               for a in G.ARMS for b in blocks for p in DOCS for lv in used):
        raise SystemExit(f"{RUN_G}: the figures need every request at 1,024, {G.MID:,} and {TOP:,} counted")
    out = {cell for cell in G.left_out(tab) if cell[1] in used}
    if out:
        raise SystemExit(f"{RUN_G}: (document, level) cells left out: {sorted(out)}")
    if any(len({rows[(a, b, p, lv)]["predicted_n"] for b in blocks}) != 1
           for a in G.ARMS for p in DOCS for lv in LEVELS):
        raise SystemExit(f"{RUN_G}: an arm's response length for a cell differs between blocks")
    return rows, blocks, data


def load_m1():
    """Phase M's counted requests, {(arm, block, tag): row}, the prompt order and the blocks."""
    tracked_only(RUN_M)
    data = MR.load(ROOT / RUN_M)
    if data["problems"]:
        raise SystemExit(f"{RUN_M}: its loader reports problems ({data['problems'][0]})")
    tab = MR.table(data["attempts"])
    rows = {k: a["row"] for k, a in tab.items()}
    order = list(data["order"])
    blocks = sorted({k[1] for k in rows})
    used = (MP.OLD_BASE, BASE, *(MP.OLD[n] for n in (1, 2, 3)), *NEW.values())
    if blocks != list(range(MR.REPEATS)) or any((a, b, t) not in rows for a in used for b in blocks for t in order):
        raise SystemExit(f"{RUN_M}: the figures need every request of {', '.join(used)} counted")
    if MR.left_out(tab):
        raise SystemExit(f"{RUN_M}: prompts left out: {sorted(MR.left_out(tab))}")
    return rows, order, blocks, data


def m_known_negative() -> tuple[str, str, str]:
    """(estimate, lower, upper) of Phase M's known negative, the two files' baselines, 90 %."""
    m = grab(M_REPORT, rf"^- the known negative, {re.escape(BASE)} against {re.escape(MP.OLD_BASE)}: rate "
                       r"([0-9.]+) \(([0-9.]+) to ([0-9.]+), 90 %, 100 prompts, blocks only\), within 0\.99 to "
                       r"1\.01; text holds")
    return m.groups()


def model_files() -> list[tuple[str, str, int]]:
    """[(path, sha256, bytes)] of the old first file, the new first file and the second file both share,
    from the files' record, each checked against Phase M's section."""
    r = json.loads(read(WEIGHTS))
    if not (r.get("header_identical") and r.get("built_sha256") == r.get("new_oid")
            and (r.get("shard2_link") or {}).get("same_inode")):
        raise SystemExit(f"{WEIGHTS}: the record does not show the new file built and the second file shared")
    first, second = r["path"], r["shard2_link"]["old"]
    old, new = r["listing"][r["old_rev"]], r["listing"][r["new_rev"]]
    if old[second] != new[second] or old[first]["oid"] != r["old_oid"] or new[first]["oid"] != r["new_oid"]:
        raise SystemExit(f"{WEIGHTS}: the listings do not give the files the record names")
    out = [(f"{OLD_DIR}/{Path(first).name}", old[first]["oid"], old[first]["size"]),
           (f"{NEW_DIR}/{Path(first).name}", new[first]["oid"], new[first]["size"]),
           (f"{OLD_DIR}/{Path(second).name}", old[second]["oid"], old[second]["size"])]
    sec = re.search(r"^## Phase M:.*?(?=^## |\Z)", read(PREREG), re.M | re.S)
    if not sec:
        raise SystemExit(f"{PREREG}: no Phase M section")
    m = " ".join(sec.group(0).split())
    for path, sha, size in out:
        if sha not in m or f"{size:,} bytes" not in m:
            raise SystemExit(f"{path}: Phase M's section does not give sha256 {sha} and {size:,} bytes")
    if f"`{out[0][0]}`" not in m or f"`{out[1][0]}`, sha256 `{out[1][1]}`, {out[1][2]:,} bytes" not in m:
        raise SystemExit("Phase M's section does not name the two first files as the record does")
    return out


def peaks(rel: str) -> dict:
    """{arm: peak MiB} from a load pilot's records (`load_pilot.peak_mib`)."""
    tracked_only(rel)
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


def corr_of(a: float, b: float, c: float) -> float:
    """The correlation of x - y and x - z from the variances of x - y (a), x - z (b) and y - z (c)."""
    return (a + b - c) / (2 * math.sqrt(a * b))


def simulate(mod: dict, se_q: dict, thr: dict, which: int, rho: dict) -> dict:
    """{(scenario, "both", arm): the share of draws in which both candidates pass and the rule gives the arm};
    `which` picks the spread: 2 Phase G's documents (block and residual terms), 0 documents drawn anew (the
    planning error); rho[level] the two candidates' correlation at that level."""
    rng = random.Random(SIM_SEED)
    out = {}
    for sc in SCENARIOS:
        n = {x: 0 for x in SETTINGS}
        for _ in range(SIM_N):
            shown, est = {}, {}
            for lv in LEVELS:
                z0 = rng.gauss(0, 1)
                for x in CANDIDATES:
                    z = rho[lv] ** 0.5 * z0 + (1 - rho[lv]) ** 0.5 * rng.gauss(0, 1)
                    v = mod[(O1, x, lv)][sc] * math.exp(z * se_q[(x, lv)][which])
                    shown[(x, lv)] = v < thr[(x, lv)]
                    est[(x, lv)] = 1 / v
            if all(shown.values()):
                n[rule(shown, est)] += 1
        out.update({(sc, "both", x): n[x] / SIM_N for x in CANDIDATES})
    return out


def row_problem(row: dict, pp: dict, sc: str) -> str | None:
    """What is wrong with a scenario's chances of each setting, or None: each between 0 and, for a candidate,
    its chance to pass, and the three, which exclude each other, summing to at most 1."""
    eps = 1e-9
    for x, v in row.items():
        if v < -eps:
            return f"the chance of {name(x)} is below 0"
        if x != O1 and v > pp[(sc, x)] + eps:
            return f"the rule gives {name(x)} more often than it passes"
    if sum(row.values()) > 1 + eps:
        return "the chances of the settings sum to more than 1"
    return None


def g_cost_line() -> str:
    """The hours of Phase G's cost line, from the addendum that recorded its pilot at -c 114688."""
    m = re.search(r"a block at [0-9.]+ min and the six blocks at ([0-9.]+) h, before crashes", " ".join(read(PREREG).split()))
    if not m:
        raise SystemExit(f"{PREREG}: Phase G's addendum gives no cost line")
    return m.group(1)


def overhead(run: str, rows: dict, data: dict) -> tuple[float, float, int]:
    """(seconds an arm-run took beyond its requests, the square's span in seconds, arm-runs):
    from the first server's start to the square's completion."""
    starts = [s["t_start_unix"] for r in data["records"].values() for s in r.get("servers") or []]
    done = json.loads(read(f"{run}/sq1/RUN_COMPLETE.json"))["completed_at"]
    end = dt.datetime.strptime(done, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    span = end - min(starts)
    wall = sum(r["wall_ms"] for r in rows.values()) / 1000
    runs = len({(k[0], k[1]) for k in rows})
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


def g_terms(rows, a: str, b: str, lv: int, blocks) -> dict:
    x = {(p, k): D.rate(rows[(a, k, p, lv)]) - D.rate(rows[(b, k, p, lv)]) for p in DOCS for k in blocks}
    return components(x, DOCS, blocks)


def m_terms(mrows, a: str, b: str, order, blocks) -> dict:
    x = {(t, k): D.rate(mrows[(a, k, t)]) - D.rate(mrows[(b, k, t)]) for t in order for k in blocks}
    return components(x, order, blocks)


def scaled(c: dict, f: float) -> dict:
    """Terms c with every component multiplied by f."""
    return {**c, "sp": f * c["sp"], "sb": f * c["sb"], "se": f * c["se"]}


def plan_var(c: dict, P: int, B: int) -> float:
    return HP.plan(c, P, B)[0] ** 2


# ------------------------------------------------------------ the model ----
def k_of(rows, blocks) -> dict:
    """{(document, level): the fewest tokens any of Phase G's three arms generated}."""
    return {(p, lv): min(rows[(a, b, p, lv)]["predicted_n"] for a in G.ARMS for b in blocks)
            for p in DOCS for lv in LEVELS}


def window_lrate(r: dict, k: int) -> float:
    """The log rate over a response's first k tokens, its decode time taken as even over
    tokens 2 to n (the first token's time is in the prompt's): k / (ms (k - 1) / (n - 1))."""
    n, ms = r["predicted_n"], r["predicted_ms"]
    if k == n:
        return D.rate(r)
    return math.log(k * (n - 1) / ((k - 1) * ms))


def g_estimate(rows, a: str, b: str, lv: int, blocks) -> float:
    """Phase G's estimate, log, of arm a against arm b at lv over whole responses."""
    return st.mean(st.mean(D.rate(rows[(a, k, p, lv)]) - D.rate(rows[(b, k, p, lv)]) for k in blocks) for p in DOCS)


def changes(rows, blocks) -> dict:
    """{(depth, level): log e}: Phase G's change of a depth's gain over no speculation from 1,024 tokens
    to the level; depth 3, which Phase G did not run, carried on linearly in the depth, in logs."""
    e = {}
    for lv in LEVELS:
        for n, arm in ((1, G_N1), (2, G_N2)):
            e[(n, lv)] = g_estimate(rows, arm, G_BASE, lv, blocks) - g_estimate(rows, arm, G_BASE, LOW, blocks)
        e[(3, lv)] = 2 * e[(2, lv)] - e[(1, lv)]
    return e


def m_gains(mrows, order, blocks) -> dict:
    """{(file, depth): log gain over that file's baseline} in Phase M, 100 prompts, ten blocks."""
    out = {}
    for n in (1, 2, 3):
        for f, arm, base in (("old", MP.OLD[n], MP.OLD_BASE), ("new", NEW[n], BASE)):
            out[(f, n)] = st.mean(st.mean(D.rate(mrows[(arm, k, t)]) - D.rate(mrows[(base, k, t)]) for k in blocks)
                                  for t in order)
    return out


def h_effects() -> dict:
    """{depth: log of #33778's effect} at depths 1 and 2, from Phase H's report (97.5 % rows)."""
    out = {}
    for n in (1, 2):
        m = grab(H_REPORT, rf"^\| effect \| depth {n} \| 100 \| 6 \| ([0-9.]+) \| [0-9.]+ to [0-9.]+ \(97\.50 %\) \|")
        out[n] = math.log(float(m.group(1)))
    return out


def shifts(rows, k: dict, blocks, gain: dict, e: dict, h: dict, sc: str) -> dict:
    """{(arm, level): the log by which the scenario moves each request of the arm's Phase G counterpart}.
    On Phase G's documents (a, b, c) the move is the effects the scenario keeps; depth 3, which Phase G
    did not run, is depth 2 on the same build and file times Phase M's depth 3 over depth 2, with its
    change from 1,024 tokens carried on (e3 over e2), so #33778's effect at depth 3, never measured, is
    taken as depth 2's. On Phase M's prompts (d, e) the move puts the arm's estimate against the
    baseline at Phase M's gain changed with the level."""
    def lrate(arm, blk, p, lv):
        return window_lrate(rows[(G_OF[arm], blk, p, lv)], k[(p, lv)])
    out = {}
    for lv in LEVELS:
        for arm in ARMS[1:]:
            n = DEPTH[arm]
            f = FILE[arm]
            if sc in ON_G:
                head = sc == "a"
                build = sc in ("a", "b")
                if n < 3:
                    v = (h[n] if build else 0.0) + (gain[("new", n)] - gain[("old", n)] if head and f == "new" else 0.0)
                else:
                    src = "new" if head else "old"
                    # Phase G's requests are the old file's depth 2: the same file's depth 2 (the head, in a),
                    # then that file's depth 3 over its depth 2
                    v = (h[2] if build else 0.0) + gain[(src, 3)] - gain[("old", 2)] + e[(3, lv)] - e[(2, lv)]
            else:
                src = f if sc == "d" else "old"
                g = st.mean(st.mean(lrate(arm, b, p, lv) - lrate(BASE, b, p, lv) for b in blocks) for p in DOCS)
                v = gain[(src, n)] + e[(n, lv)] - g
            out[(arm, lv)] = v
    return out


def model_ratio(rows, k: dict, blocks, a: str, b: str, lv: int, sh: dict) -> float:
    """Arm a over arm b at lv under the scenario: Phase G's requests of each arm's counterpart over the
    first k tokens, each arm's log rate moved by the scenario (`sh`), then Phase G's estimator."""
    def lr(arm, blk, p):
        return window_lrate(rows[(G_OF[arm], blk, p, lv)], k[(p, lv)]) + (0.0 if arm == BASE else sh[(arm, lv)])
    return math.exp(st.mean(st.mean(lr(a, blk, p) - lr(b, blk, p) for blk in blocks) for p in DOCS))


# -------------------------------------------------------------- the rule ----
def rule(shown: dict, est: dict) -> str:
    """Question 1. shown[(X, L)]: the old file at depth 1 shown more than 2 % slower than candidate X
    at level L; est[(X, L)]: the estimate of X over the old file at depth 1 there. A candidate passes
    when it is shown so at both levels; with none, the old file at depth 1 stays. Among two, Phase A's
    form on point estimates, untested: each taken at its smaller estimate over the two levels, the
    reference the higher, and the choice the smaller depth whose estimate is at least NEAR of the
    reference's."""
    passing = [x for x in CANDIDATES if all(shown.get((x, lv), False) for lv in LEVELS)]
    if len(passing) < 2:
        return passing[0] if passing else O1
    worst = {x: min(est[(x, lv)] for lv in LEVELS) for x in passing}
    ref = max(passing, key=lambda x: worst[x])
    return min((x for x in passing if worst[x] / worst[ref] >= NEAR), key=lambda x: DEPTH[x])


def fallback(chosen: str, passing: list, ok: dict) -> str:
    """The setting once question 1's arm and every arm's eligibility are known: the chosen arm if it is
    eligible, otherwise the other candidate that passed question 1, otherwise the old file at depth 1,
    otherwise the new file at the smaller eligible depth, otherwise no speculation."""
    for x in (chosen, *(y for y in passing if y != chosen), O1, *CANDIDATES):
        if ok[x]:
            return x
    return "none"


def setting(gated: bool, pc_any: bool, failing: set, shown: dict, est: dict, eligible: dict) -> str | None:
    """The setting for requests of 65,536 tokens or more: an arm, "none" for no speculation, or None when
    no decision is taken (the old file at depth 1 stays). `gated`: no verdicts, or the known negative
    failed or was not judged; `pc_any`: some arm of `SETTINGS` shown faster than the baseline at a level
    (a comparison not judged is not shown faster); `failing`: the arms that fail the crash rule.
    shown[(x, L)]: question 1 at level L, True or False when judged and None when not; est[(x, L)]: its
    estimate, None when not judged; eligible[(x, L)]: the arm's lower bound above 1.01 there, True,
    False or None. A comparison not judged is unknown, as in Phase G: a decision is taken when every
    outcome the unknown comparisons could have gives the same setting, and otherwise none is taken. An
    arm that fails the crash rule neither passes nor is eligible. A depth-2 arm of the new file that
    fails leaves the known negative not judged, so it gates the decision whatever `gated` says."""
    if gated or not pc_any or NEW[2] in failing or NOSTREAM in failing:
        return "none" if O1 in failing else None
    # with the old file at depth 1 failing, question 1 has nothing to compare: no candidate passes
    cells = [(x, lv) for x in CANDIDATES for lv in LEVELS
             if x not in failing and O1 not in failing and shown.get((x, lv)) is None]
    elig = {}
    for x in SETTINGS:
        v = [eligible.get((x, lv)) for lv in LEVELS]
        elig[x] = False if x in failing or False in v else (True if all(v) else None)
    open_arms = [x for x in SETTINGS if elig[x] is None]
    got = set()
    for q in itertools.product((True, False), repeat=len(cells)):
        sh = {key: (False if key[0] in failing or O1 in failing else shown.get(key)) for key in shown}
        sh.update(dict(zip(cells, q)))
        passing = [x for x in CANDIDATES if all(sh.get((x, lv)) for lv in LEVELS)]
        if len(passing) == 2 and any(est.get((x, lv)) is None for x in passing for lv in LEVELS):
            chosen = set(passing)
        else:
            chosen = {rule(sh, est)}
        for c in chosen:
            for o in itertools.product((True, False), repeat=len(open_arms)):
                ok = {**elig, **dict(zip(open_arms, o))}
                got.add(fallback(c, passing, ok))
    return got.pop() if len(got) == 1 else ("none" if O1 in failing else None)


# ------------------------------------------------------------ the text ----
WIDTH = 78
ITEM = re.compile(r"^(- |\d+\. )")
MARKDOWN = re.compile(r"(- |\* |\+ |\d+[.)] |#{1,6} |\||>)")


def wrap(unit: str) -> str:
    """One paragraph or list item wrapped at WIDTH, a number and its unit on one line; no later line
    may start what Markdown reads as a list, heading, table row or quote."""
    if unit.startswith("#"):
        return unit
    m = ITEM.match(unit)
    pre = m.group(1) if m else ""
    body = re.sub(r"(\d) (%|h\b|s\b|MiB\b|min\b)", "\\1\u00a0\\2", unit[len(pre):])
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


def lv_pct(x: float) -> str:
    return MP.level(x)


def listed(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def prob(p: float) -> str:
    return "below 0.001" if p < 0.001 else ("above 0.999" if p > 0.999 else f"{p:.3f}")


def r2(x: float) -> str:
    return str(D.round2(x))


def span(lo: float, hi: float) -> str:
    a, b = r2(lo), r2(hi)
    return a if a == b else f"{a} to {b}"


def fform(f: tuple) -> str:
    """A model file as the driver reads it: `path`, sha256 `hex`, N bytes."""
    return f"`{f[0]}`, sha256 `{f[1]}`, {f[2]:,} bytes"


def name(arm: str) -> str:
    """An arm in words."""
    if arm == BASE:
        return "no speculation"
    return f"the {FILE[arm]} file at depth {DEPTH[arm]}"


# ------------------------------------------------------------------ main ----
def main() -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sec = figures()
    sys.stdout.write(sec if "--section" in sys.argv[1:] else buf.getvalue())
    return 0


def figures() -> str:
    rows, blocks, data = load_g1()
    mrows, morder, mblocks, mdata = load_m1()
    hrows, _, _, _, hdata = IP.load_h1()
    kn_m = m_known_negative()
    files = model_files()
    total = cuda_total()
    limits = G.registered_limits(TOP)
    if not limits or any(lv not in limits for lv in LEVELS):
        raise SystemExit(f"{PREREG}: Phase G's section gives no hang limits at {G.MID:,} and {TOP:,}")
    man_bytes = (ROOT / MANIFEST).read_bytes()
    man = json.loads(man_bytes)
    order, meta = G.prompt_meta(TOP, CTX)
    j_order = [t for t in order if meta[t]["level"] in LEVELS]
    n_on = {(meta[t]["doc"], meta[t]["level"]): meta[t]["tokens"] for t in j_order}
    B, BG = BLOCKS, len(blocks)
    P = len(DOCS)
    words = WORDS

    print("# Phase J: predictions and planning figures\n")
    print("Written by `analysis/j2_predictions.py`. A derivation, not evidence; every input is named where it "
          "is read. `--section` prints PREREGISTRATION.md's Phase J section that these figures support.\n")

    # ---- inputs
    print("## Inputs from Phase G\n")
    print(f"`{RUN_G}`: -c {int(CTX):,}, {BG} blocks, every request of `{'`, `'.join(G.ARMS)}` at 1,024, "
          f"{G.MID:,} and {TOP:,} tokens counted, no cell left out, each arm's length for a (document, level) "
          f"cell at {G.MID:,} and {TOP:,} the same in every block.\n")
    print(f"`{MANIFEST}`: sha256 {hashlib.sha256(man_bytes).hexdigest()}; prompt tokens with thinking on:\n")
    print("| level | " + " | ".join(DOCS) + " |")
    print("|---|" + "---|" * len(DOCS))
    for lv in LEVELS:
        print(f"| {lv:,} | " + " | ".join(f"{n_on[(p, lv)]:,}" for p in DOCS) + " |")
    n_lo = {lv: min(n_on[(p, lv)] for p in DOCS) for lv in LEVELS}
    n_hi = {lv: max(n_on[(p, lv)] for p in DOCS) for lv in LEVELS}
    free = int(CTX) - max(n_on.values())
    print(f"\nEach arm-run's order: Phase G's {len(order)} requests with those at 1,024 and 16,384 left out, "
          f"{len(j_order)} requests: " + ", ".join(f"`{t}`" for t in j_order) + ".")
    first = {}
    for t in j_order:
        first.setdefault(meta[t]["doc"], meta[t]["level"])
    for genre in "bc":
        print(f"- {'books' if genre == 'b' else 'code'}: " + ", ".join(
            f"{lv:,} first in {sum(1 for d, v in first.items() if d[0] == genre and v == lv)}" for lv in LEVELS))
    print(f"\nThe longest prompt leaves {free:,} cells of -c {int(CTX):,} for the response.")
    print(f"\nThe model files (`{WEIGHTS}`, each checked against Phase M's section): " + "; ".join(
        fform(f) for f in files) + ".")

    # ---- lengths
    k = k_of(rows, blocks)
    print("\n## How many tokens the responses produce at long context\n")
    print("Tokens each Phase G arm generated, the same in every block, and k, the fewest of the three: the length "
          "every response reaches, over which the run reads each arm's rate.\n")
    print("| level | document | " + " | ".join(f"`{a}`" for a in G.ARMS) + " | k | tokens cut, most |")
    print("|---|---|" + "---|" * len(G.ARMS) + "---|---|")
    cut_share = []
    for lv in LEVELS:
        for p in DOCS:
            ns = [rows[(a, 0, p, lv)]["predicted_n"] for a in G.ARMS]
            kk = k[(p, lv)]
            cut_share += [1 - kk / n for n in ns]
            print(f"| {lv:,} | {p} | " + " | ".join(str(n) for n in ns) + f" | {kk} | "
                  f"{max(ns) - kk} ({100 * (1 - kk / max(ns)):.1f} %) |")
    book_n = [rows[(a, b, p, lv)]["predicted_n"] for a in G.ARMS for b in blocks for p in DOCS if p[0] == "b"
              for lv in LEVELS]
    code_n = [rows[(a, b, p, lv)]["predicted_n"] for a in G.ARMS for b in blocks for p in DOCS if p[0] == "c"
              for lv in LEVELS]
    book_k = [k[(p, lv)] for p in DOCS if p[0] == "b" for lv in LEVELS]
    if set(code_n) != {GEN} or max(book_n) >= GEN:
        raise SystemExit("Phase G's lengths are not what the text says: every code response at the cap, no book "
                         "response at it")
    sum_k = {lv: sum(k[(p, lv)] for p in DOCS) for lv in LEVELS}
    code_share = {lv: sum(k[(p, lv)] for p in DOCS if p[0] == "c") / sum_k[lv] for lv in LEVELS}
    full_docs = {lv: sum(1 for p in DOCS if all(rows[(a, b, p, lv)]["predicted_n"] == GEN
                                                for a in G.ARMS for b in blocks)) for lv in LEVELS}
    # equal at the two levels whenever the lengths' check above passes: the code documents
    if any(v >= P - MAX_DOCS_OUT for v in full_docs.values()):
        raise SystemExit("a reading over the cells whose responses all reach the cap would keep enough documents; "
                         "the text says it would not")
    far = [(p, lv) for p in DOCS for lv in LEVELS
           if k[(p, lv)] < FAR * st.median(rows[(a, 0, p, lv)]["predicted_n"] for a in G.ARMS)]
    print(f"\nEvery code response reached the {GEN}-token cap; the book responses stopped at {min(book_n)} to "
          f"{max(book_n)} tokens, and k at the book cells is {min(book_k)} to {max(book_k)}. The window holds "
          + " and ".join(f"{sum_k[lv]:,} tokens an arm-run at {lv:,} ({100 * code_share[lv]:.1f} % of them in the "
                         f"four code cells)" for lv in LEVELS)
          + f", and leaves out {100 * st.mean(cut_share):.1f} % of a response's tokens on average and "
          f"{100 * max(cut_share):.1f} % at most. A reading over the cells whose every response reached {GEN} tokens "
          f"keeps " + " and ".join(f"{full_docs[lv]} documents at {lv:,}" for lv in LEVELS)
          + f", fewer than the {P - MAX_DOCS_OUT} a level needs. Cut {END_GAP} tokens earlier, at k - {END_GAP}, "
          f"no window would hold a response's end: {min(book_k) - END_GAP} to {max(book_k) - END_GAP} at the book "
          f"cells. Cells whose k is below {FAR} of the median length of their three responses: "
          + (", ".join(f"{p} at {lv:,}" for p, lv in far) if far else "none") + ".")

    # ---- the window changes little
    print("\n## What the window changes, from Phase G's requests\n")
    print("Phase G's estimator on its own requests, whole responses against the first k tokens, each request's "
          "decode time taken as even over its tokens 2 to n (point estimates):\n")
    print("| level | comparison | whole responses | first k tokens |")
    print("|---|---|---|---|")
    moved = []
    for lv in LEVELS:
        for label, a, b in (("depth 1 over no speculation", G_N1, G_BASE), ("depth 2 over no speculation", G_N2, G_BASE),
                            ("depth 1 over depth 2", G_N1, G_N2)):
            w = g_estimate(rows, a, b, lv, blocks)
            v = st.mean(st.mean(window_lrate(rows[(a, x, p, lv)], k[(p, lv)])
                                - window_lrate(rows[(b, x, p, lv)], k[(p, lv)]) for x in blocks) for p in DOCS)
            moved.append(abs(v - w))
            print(f"| {lv:,} | {label} | {math.exp(w):.4f} | {math.exp(v):.4f} |")
    print(f"\nThe window moves a comparison by at most {100 * (math.exp(max(moved)) - 1):.2f} % when the rate is "
          "even along a response; how the rate runs along a response at long context has not been measured.")

    # ---- Phase G's choice and margin by level
    g_choice = {lv: G.estimate({(p, x): D.rate(rows[(G_N1, x, p, lv)]) - D.rate(rows[(G_N2, x, p, lv)])
                                for p in DOCS for x in blocks}, 0.95, min_blocks=BG, units=DOCS) for lv in LEVELS}
    margin = {lv: math.exp(g_estimate(rows, G_N2, G_N1, lv, blocks)) for lv in (LOW, *LEVELS)}
    print("\n## Phase G's choice and depth 2's margin by level\n")
    for lv in LEVELS:
        c = g_choice[lv]
        print(f"- {lv:,}: depth 1 over depth 2 {math.exp(c['m']):.4f}, one-sided 97.5 % upper bound "
              f"{math.exp(c['hi']):.4f}")
    print("- depth 2 over depth 1: " + ", ".join(f"{margin[lv]:.4f} at {lv:,}" for lv in (LOW, *LEVELS)))
    if not (math.exp(g_choice[G.MID]["hi"]) < NEAR <= math.exp(g_choice[TOP]["hi"])):
        raise SystemExit("Phase G's choice is not shown at 65,536 and not at 113,664, as the text says")
    if not margin[LOW] > margin[G.MID] > margin[TOP]:
        raise SystemExit("depth 2's margin over depth 1 does not shrink with the level in Phase G")

    # ---- Phase M's gains and the model
    gain = m_gains(mrows, morder, mblocks)
    e = changes(rows, blocks)
    print("\n## Phase M's gains on short prompts and Phase G's change with the level\n")
    print(f"`{RUN_M}`, {len(morder)} prompts, {len(mblocks)} blocks: each arm over its own file's baseline "
          "(Phase H's estimator's point estimate).\n")
    print("| depth | old file | new file | new over old (the head) |")
    print("|---|---|---|---|")
    for n in (1, 2, 3):
        print(f"| {n} | {math.exp(gain[('old', n)]):.4f} | {math.exp(gain[('new', n)]):.4f} | "
              f"{math.exp(gain[('new', n)] - gain[('old', n)]):.4f} |")
    head = {n: math.exp(gain[("new", n)] - gain[("old", n)]) for n in (1, 2, 3)}
    if not (head[1] < 1 < head[2] < head[3]):
        raise SystemExit("Phase M's head is not slower at depth 1 and faster at depths 2 and 3, as the text says")
    short_ratio = math.exp(gain[("old", 1)] - gain[("new", 2)])
    print(f"\nOn short prompts the old file at depth 1 over the new file at depth 2: {short_ratio:.4f}. Phase M's "
          f"known negative, the new file's baseline over the old one's: {kn_m[0]} ({kn_m[1]} to {kn_m[2]}, 90 %).")
    print(f"\nPhase G (`{RUN_G}`, the stock build, the old file): each depth's gain over no speculation at the "
          "level over its gain at 1,024 tokens (e), whole responses; depth 3, which Phase G did not run, carried "
          "on linearly in the depth, in logs (e3 = e2 squared over e1):\n")
    print("| level | depth 1 | depth 2 | depth 3 |")
    print("|---|---|---|---|")
    for lv in LEVELS:
        print(f"| {lv:,} | " + " | ".join(f"{math.exp(e[(n, lv)]):.4f}" for n in (1, 2, 3)) + " |")

    h = h_effects()
    print(f"\nPhase H's #33778 effect (`{H_REPORT}`), on short prompts: " + ", ".join(
        f"depth {n} {math.exp(h[n]):.4f}" for n in (1, 2)) + ".")
    print(f"\n{WORDS[len(SCENARIOS)].capitalize()} scenarios:\n")
    for sc, w in SCENARIOS.items():
        print(f"- {sc}: {w}")
    tg = {sc: shifts(rows, k, blocks, gain, e, h, sc) for sc in SCENARIOS}
    comps = [(f"{name(a)} over no speculation", a, BASE) for a in ARMS[1:5]]
    comps += [(f"{name(O1)} over {name(x)}", O1, x) for x in CANDIDATES]
    comps += [(f"{name(NEW[1])} over {name(O1)}", NEW[1], O1)]
    mod = {}
    print("\nThe scenarios' ratios over the window on Phase G's requests (each arm read on its Phase G "
          "counterpart's requests: `baseline` for no speculation, `spec-mtpe-n1` at depth 1, `spec-mtpe-n2` at "
          "depths 2 and 3):\n")
    print("| level | comparison | " + " | ".join(SCENARIOS) + " |")
    print("|---|---|" + "---|" * len(SCENARIOS))
    for lv in LEVELS:
        for label, a, b in comps:
            mod[(a, b, lv)] = {sc: model_ratio(rows, k, blocks, a, b, lv, tg[sc]) for sc in SCENARIOS}
            print(f"| {lv:,} | {label} | " + " | ".join(f"{mod[(a, b, lv)][sc]:.4f}" for sc in SCENARIOS) + " |")
    if not all(mod[(O1, NEW[2], lv)][sc] < 1 for lv in LEVELS for sc in SCENARIOS):
        raise SystemExit("in a scenario the old file at depth 1 is not below the new file at depth 2")

    # ---- variances
    t = {}
    for lv in LEVELS:
        t[("CH2", lv)] = g_terms(rows, G_N1, G_N2, lv, blocks)
        t[("PC1", lv)] = g_terms(rows, G_N1, G_BASE, lv, blocks)
        t[("PC2", lv)] = g_terms(rows, G_N2, G_BASE, lv, blocks)
    m_ch2 = m_terms(mrows, MP.OLD[1], NEW[2], morder, mblocks)
    m_ch3 = m_terms(mrows, MP.OLD[1], NEW[3], morder, mblocks)
    m_pc2 = m_terms(mrows, NEW[2], BASE, morder, mblocks)
    m_pc3 = m_terms(mrows, NEW[3], BASE, morder, mblocks)
    m_h1 = m_terms(mrows, NEW[1], MP.OLD[1], morder, mblocks)
    PM, BM = len(morder), len(mblocks)
    f_ch3 = plan_var(m_ch3, PM, BM) / plan_var(m_ch2, PM, BM)
    f_pc3 = plan_var(m_pc3, PM, BM) / plan_var(m_pc2, PM, BM)
    for lv in LEVELS:
        t[("CH3", lv)] = scaled(t[("CH2", lv)], f_ch3)
        t[("PC3", lv)] = scaled(t[("PC2", lv)], f_pc3)
    cells = [(p, lv) for p in DOCS for lv in LEVELS]
    own = components({(c, x): D.rate(rows[(G_N2, x, c[0], c[1])]) for c in cells for x in blocks}, cells, blocks)
    kn = {"P": len(cells), "B": BG, "m": 0.0, "sp": 0.0, "sb": 2 * max(own["sb"], 0.0), "se": 2 * max(own["se"], 0.0)}
    q2t = {"P": P, "B": BM, "m": m_h1["m"], "sp": m_h1["sp"], "sb": m_h1["sb"], "se": m_h1["se"]}
    print("\n## Planning variances\n")
    print("| key | level | contrast | units | B | estimate | s2_unit | s2_block | s2_resid |")
    print("|---|---|---|---|---|---|---|---|---|")
    what = {"CH2": "Phase G, depth 1 against depth 2 (stands for the old file at depth 1 against the new at 2)",
            "PC1": "Phase G, depth 1 against no speculation", "PC2": "Phase G, depth 2 against no speculation",
            "CH3": "the old file at depth 1 against the new at 3: CH2's terms times the factor below",
            "PC3": "the new file at depth 3 against no speculation: PC2's terms times the factor below"}
    for (key, lv), c in sorted(t.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        est = f"{math.exp(c['m']):.4f}" if key in ("CH2", "PC1", "PC2") else "-"
        print(f"| {key} | {lv:,} | {what[key]} | {c['P']} | {c['B']} | {est} | {c['sp']:.3e} | {c['sb']:.3e} | "
              f"{c['se']:.3e} |")
    print(f"| N2 | both | `{G_N2}`'s own log rate, the {len(cells)} cells as units | {own['P']} | {own['B']} | - | "
          f"{own['sp']:.3e} | {own['sb']:.3e} | {own['se']:.3e} |")
    print(f"| H1 | - | Phase M, `{NEW[1]}` against `{MP.OLD[1]}`, by prompt | {m_h1['P']} | {m_h1['B']} | "
          f"{math.exp(m_h1['m']):.4f} | {m_h1['sp']:.3e} | {m_h1['sb']:.3e} | {m_h1['se']:.3e} |")
    print(f"\nNegative components are taken as 0. Scaling to depth 3, from Phase M's terms on short prompts at "
          f"{BM} blocks: the old file at depth 1 against the new at 3 over the same against the new at 2, "
          f"planning variance {f_ch3:.3f} times; the new file at depth 3 against its baseline over depth 2's, "
          f"{f_pc3:.3f} times. The known negative's stand-in takes twice N2's block and residual terms, two "
          f"arm-runs of one server, and no document term. Question 2's stand-in takes Phase M's terms of the new "
          f"head against the old at depth 1 (the same text in every pair there), its prompt term standing for "
          f"the document term, with {P} documents.")

    # ---- thresholds, precision and power
    print(f"\n## Precision and the choice at {B} blocks\n")
    thr, need, need_c, se_q = {}, {}, {}, {}
    for x, key in ((NEW[2], "CH2"), (NEW[3], "CH3")):
        for lv in LEVELS:
            s, df = HP.plan(t[(key, lv)], P, B)
            q = A.t_quantile(CHOICE_ONE_SIDED, df)
            c = t[(key, lv)]
            sd_c = math.sqrt((max(c["sb"], 0) + max(c["se"], 0) / P) / B + (max(c["sb"], 0) + max(c["se"], 0) / P) / BG)
            se_q[(x, lv)] = (s, q, sd_c)
            thr[(x, lv)] = NEAR * math.exp(-q * s)
            need[(x, lv)] = NEAR * math.exp(-(q + IP.norm_quantile(HP.POWER)) * s)
            need_c[(x, lv)] = NEAR * math.exp(-q * s - IP.norm_quantile(HP.POWER) * sd_c)
    print(f"The old file at depth 1 against each candidate, its one-sided {lv_pct(CHOICE_ONE_SIDED)} % upper bound "
          f"(the upper end of the two-sided {lv_pct(CHOICE_TWO_SIDED)} % interval) against {NEAR}: the estimate below "
          f"which it is shown more than 2 % slower, and the true ratio at which it is so shown with probability "
          f"{HP.POWER:.2f}, with documents drawn anew and with Phase G's documents (below).\n")
    print(f"| candidate | level | standard error | threshold | shown with {HP.POWER:.2f} at, anew | at, Phase G's "
          "documents |")
    print("|---|---|---|---|---|---|")
    for x in CANDIDATES:
        for lv in LEVELS:
            print(f"| {name(x)} | {lv:,} | {100 * se_q[(x, lv)][0]:.2f} % | {thr[(x, lv)]:.4f} | "
                  f"{need[(x, lv)]:.4f} | {need_c[(x, lv)]:.4f} |")
    pc_key = {O1: "PC1", NEW[2]: "PC2", NEW[3]: "PC3"}
    pch = {(x, lv): HP.half_width(t[(pc_key[x], lv)], P, B, PC_LEVEL) for x in SETTINGS for lv in LEVELS}
    elig = {(x, lv): WORTH * math.exp(pch[(x, lv)]) for x in SETTINGS for lv in LEVELS}
    knh = HP.blocks_only_half_width(kn, len(cells), B, KN_LEVEL)
    q2h = HP.half_width(q2t, P, B, Q2_LEVEL)
    q2mde = HP.mde(q2t, P, B, Q2_LEVEL)
    print(f"\n- the known negative's {lv_pct(KN_LEVEL)} % half-width, blocks only, over the {len(cells)} cells: "
          f"{HP.pct(knh)}")
    print(f"- the positive control's {lv_pct(PC_LEVEL)} % half-widths, " + "; ".join(
        f"{name(x)} {HP.pct(pch[(x, G.MID)])} and {HP.pct(pch[(x, TOP)])}" for x in SETTINGS)
          + f" at {G.MID:,} and {TOP:,}; eligible at a level when the estimate is above about " + "; ".join(
        f"{name(x)} {elig[(x, G.MID)]:.4f} and {elig[(x, TOP)]:.4f}" for x in SETTINGS))
    print(f"- question 2's {lv_pct(Q2_LEVEL)} % half-width {HP.pct(q2h)}, detecting {HP.pct(q2mde)} with "
          f"probability {HP.POWER:.2f}")
    print(f"\nBlocks buy little: at {B} blocks and at 12, the bound of the old file at depth 1 against the new at "
          f"depth 2 at {TOP:,} lies {HP.pct(HP.half_width(t[('CH2', TOP)], P, B, CHOICE_TWO_SIDED))} and "
          f"{HP.pct(HP.half_width(t[('CH2', TOP)], P, 12, CHOICE_TWO_SIDED))} above its estimate.")

    def z_shown(x, lv, sc, conditional, cs=0.0):
        s, q, sd_c = se_q[(x, lv)]
        gap = math.log(NEAR) - q * s - math.log(mod[(O1, x, lv)][sc])
        sd = math.sqrt(sd_c ** 2 + 2 * cs ** 2 / P) if conditional else s
        return gap / sd

    def p_shown(x, lv, sc, conditional, cs=0.0):
        return IP.phi(z_shown(x, lv, sc, conditional, cs))

    print(f"\nHow likely each candidate is to pass (the old file at depth 1 shown more than 2 % slower at both "
          f"levels), at {B} blocks, if a scenario's ratios are the true ones. The bound is the one the run "
          f"computes, its document term included. Documents drawn anew: normal about the scenario's log ratio with "
          f"the planning standard error, the two levels taken as independent. Phase G's documents (registered): "
          f"the same eight documents, whose terms Phase G's run has realised, so the estimate departs from the "
          f"scenario's ratio only by this run's and Phase G's block and residual terms, and by a cell-by-session "
          f"term no run has measured, taken as 0; the last column gives it {100 * CS_SD:.0f} % a document in each "
          f"session, an assumed figure.\n")
    print("| scenario | candidate | anew: 65,536 / 113,664 / both | Phase G's documents: 65,536 / 113,664 / both | "
          f"both, cell-by-session {100 * CS_SD:.0f} % |")
    print("|---|---|---|---|---|")
    p_pass, p_anew = {}, {}
    for sc in SCENARIOS:
        for x in CANDIDATES:
            a = [p_shown(x, lv, sc, False) for lv in LEVELS]
            c = [p_shown(x, lv, sc, True) for lv in LEVELS]
            s_ = [p_shown(x, lv, sc, True, CS_SD) for lv in LEVELS]
            p_anew[(sc, x)] = a[0] * a[1]
            p_pass[(sc, x)] = c[0] * c[1]
            print(f"| {sc} | {name(x)} | {a[0]:.3f} / {a[1]:.3f} / {a[0] * a[1]:.3f} | {c[0]:.3f} / {c[1]:.3f} / "
                  f"{c[0] * c[1]:.3f} | {s_[0] * s_[1]:.3f} |")
    at_model = {sc: rule({(x, lv): mod[(O1, x, lv)][sc] < thr[(x, lv)] for x in CANDIDATES for lv in LEVELS},
                         {(x, lv): 1 / mod[(O1, x, lv)][sc] for x in CANDIDATES for lv in LEVELS}) for sc in SCENARIOS}
    print("\nThe rule on the scenarios' ratios taken as the estimates: " + "; ".join(
        f"{sc}, {name(at_model[sc])}" for sc in SCENARIOS) + ".")
    # the two candidates' correlation at a level, from Phase M's terms of the three contrasts among the old
    # file at depth 1 and the new file at depths 2 and 3 (planned at this run's documents and blocks)
    m_23 = m_terms(mrows, NEW[2], NEW[3], morder, mblocks)
    pv = {key: plan_var(c, P, B) for key, c in (("12", m_ch2), ("13", m_ch3), ("23", m_23))}
    rho_anew = corr_of(pv["12"], pv["13"], pv["23"])
    dv = {key: max(c["sp"], 0.0) for key, c in (("12", m_ch2), ("13", m_ch3), ("23", m_23))}
    rho_doc = corr_of(dv["12"], dv["13"], dv["23"])
    rv = {key: (max(c["sb"], 0.0) + max(c["se"], 0.0) / P) / B for key, c in (("12", m_ch2), ("13", m_ch3),
                                                                             ("23", m_23))}
    rho_run = corr_of(rv["12"], rv["13"], rv["23"])
    rho_cond = {}
    for lv in LEVELS:
        r = {}
        for x, key in ((NEW[2], "CH2"), (NEW[3], "CH3")):
            c = t[(key, lv)]
            u = max(c["sb"], 0.0) + max(c["se"], 0.0) / P
            r[x] = (u / B, u / BG)                     # this run's part, Phase G's part
        cov = rho_run * math.sqrt(r[NEW[2]][0] * r[NEW[3]][0]) + math.sqrt(r[NEW[2]][1] * r[NEW[3]][1])
        rho_cond[lv] = cov / (se_q[(NEW[2], lv)][2] * se_q[(NEW[3], lv)][2])
    print(f"\nThe two candidates' estimates at a level share the old file at depth 1's requests. From Phase M's "
          f"terms of the old file at depth 1 against the new at 2 and at 3 and of the new at 2 against 3, planned "
          f"at {P} documents and {B} blocks, their correlation is {rho_anew:.3f} with the documents drawn anew "
          f"({rho_doc:.3f} from the document term alone) and {rho_run:.3f} from this run's block and residual "
          "terms; with Phase G's documents the scenario reads both candidates on Phase G's same depth-2 requests, "
          "so Phase G's half of the spread is shared whole, giving " + " and ".join(
              f"{rho_cond[lv]:.3f} at {lv:,}" for lv in LEVELS) + ".")
    if not all(0 < r < 1 for r in (rho_anew, rho_run, *rho_cond.values())):
        raise SystemExit("a derived correlation is not between 0 and 1")
    sim_c = simulate(mod, se_q, thr, 2, rho_cond)
    sim_a = simulate(mod, se_q, thr, 0, {lv: rho_anew for lv in LEVELS})
    p_rule, p_rule_anew, p_both = {}, {}, {}
    for out_, sim, pp, cond, rho in ((p_rule, sim_c, p_pass, True, rho_cond),
                                     (p_rule_anew, sim_a, p_anew, False, {lv: rho_anew for lv in LEVELS})):
        for sc in SCENARIOS:
            # both pass: at each level the two candidates' bivariate normal, the levels independent
            both = math.prod(IP.phi2(z_shown(NEW[2], lv, sc, cond), z_shown(NEW[3], lv, sc, cond), rho[lv])
                             for lv in LEVELS)
            p_both[(sc, cond)] = both
            # of the draws in which both pass, the share the rule gives depth 3 (simulated); the rest depth 2
            n_both = sim[(sc, "both", NEW[2])] + sim[(sc, "both", NEW[3])]
            f3 = sim[(sc, "both", NEW[3])] / n_both if n_both else 0.0
            out_[(sc, NEW[2])] = pp[(sc, NEW[2])] - both * f3
            out_[(sc, NEW[3])] = pp[(sc, NEW[3])] - both * (1 - f3)
            out_[(sc, O1)] = 1 - pp[(sc, NEW[2])] - pp[(sc, NEW[3])] + both
            bad = row_problem({x: out_[(sc, x)] for x in SETTINGS}, pp, sc)
            if bad:
                raise SystemExit(f"{sc}: {bad}")
    print("\nHow likely question 1 and the rule are to give each setting, every comparison judged, every arm "
          "eligible and none failing the crash rule: the chance that both candidates pass, the product over the "
          "levels of the two candidates' bivariate normal with the correlation above, is split between them by "
          f"the share the rule gives each in the draws of a simulation ({SIM_N:,} draws, seed {SIM_SEED}) in which "
          "both pass; a candidate is the rule's when it passes alone or is so given, and the old file at depth 1 "
          "when neither passes. The three exclude each other and sum to 1. Phase G's documents / drawn anew:\n")
    print("| scenario | " + " | ".join(name(x) for x in SETTINGS) + " |")
    print("|---|" + "---|" * len(SETTINGS))
    for sc in SCENARIOS:
        # within the guard's 1e-9 of 0, the numerical integral's error, printed as 0
        print(f"| {sc} | " + " | ".join(f"{max(p_rule[(sc, x)], 0.0):.3f} / {max(p_rule_anew[(sc, x)], 0.0):.3f}"
                                        for x in SETTINGS) + " |")
    a_ratio = (min(1 / mod[(O1, NEW[3], lv)]["a"] for lv in LEVELS)
               / min(1 / mod[(O1, NEW[2], lv)]["a"] for lv in LEVELS))
    a_small = {x: min(1 / mod[(O1, x, lv)]["a"] for lv in LEVELS) for x in CANDIDATES}
    print(f"\nIn a, the smaller estimates over the old file at depth 1: depth 2 {a_small[NEW[2]]:.4f}, depth 3 "
          f"{a_small[NEW[3]]:.4f}, {a_ratio:.4f} of depth 2's; depth 3 would be chosen only above "
          f"{a_small[NEW[2]]:.4f} / {NEAR} = {a_small[NEW[2]] / NEAR:.4f}.")
    if not (a_ratio < 1 and p_pass[("a", NEW[3])] > 0.95):
        raise SystemExit("in a depth 3 does not pass, or its smaller estimate is not below depth 2's; the text "
                         "says it is")
    sure = [sc for sc in SCENARIOS if at_model[sc] == NEW[2] and p_rule[(sc, NEW[2])] > 0.95]
    if sure != ["a", "b", "d"] or any(at_model[sc] != O1 for sc in ("c", "e")):
        raise SystemExit("the model no longer gives the new file at depth 2 almost surely in a, b and d and the old "
                         "file at depth 1 in c and e; prediction 4's words do not fit")
    q2_mod = {sc: mod[(NEW[1], O1, lv)][sc] for sc in SCENARIOS for lv in LEVELS}
    q2_shown_a = all(abs(math.log(mod[(NEW[1], O1, lv)]["a"])) > q2h for lv in LEVELS)
    s2, df2 = HP.plan(q2t, P, B)
    q2pow = IP.phi((abs(math.log(head[1])) - A.t_quantile(1 - (1 - Q2_LEVEL) / 2, df2) * s2) / s2)
    print(f"\nQuestion 2 shows the new file at depth 1 slower at a level with probability {q2pow:.2f} if its "
          f"true ratio there is Phase M's head at depth 1, {head[1]:.4f}.")

    # ---- the rule on patterns
    print("\n## The rule on patterns of verdicts\n")
    print("`rule` in this script, the reference for the report: each row's verdicts (the old file at depth 1 shown "
          "more than 2 % slower than the candidate, at 65,536 / 113,664) and estimates (the candidate over the old "
          "file at depth 1).\n")
    print("| case | the new file at depth 2 | the new file at depth 3 | setting |")
    print("|---|---|---|---|")
    both = {(x, lv): True for x in CANDIDATES for lv in LEVELS}
    cases = [
        ("nothing shown", {}, {}),
        ("depth 2 at 65,536 alone", {(NEW[2], G.MID): True}, {}),
        ("depth 2 at 65,536, depth 3 at 113,664", {(NEW[2], G.MID): True, (NEW[3], TOP): True}, {}),
        ("depth 2 at both", {(NEW[2], lv): True for lv in LEVELS}, {}),
        ("depth 3 at both", {(NEW[3], lv): True for lv in LEVELS}, {}),
        ("both at both, depth 3's smaller estimate 1 % higher", both,
         {(NEW[2], G.MID): 1.08, (NEW[2], TOP): 1.06, (NEW[3], G.MID): 1.09, (NEW[3], TOP): 1.0706}),
        ("both at both, depth 3's smaller estimate 3 % higher", both,
         {(NEW[2], G.MID): 1.08, (NEW[2], TOP): 1.06, (NEW[3], G.MID): 1.11, (NEW[3], TOP): 1.0918}),
    ]
    for label, sh, es in cases:
        est = {(x, lv): es.get((x, lv), 1.0) for x in CANDIDATES for lv in LEVELS}
        cell = {x: " / ".join(("shown " if sh.get((x, lv)) else "") + f"{est[(x, lv)]:.2f}" for lv in LEVELS)
                for x in CANDIDATES}
        print(f"| {label} | {cell[NEW[2]]} | {cell[NEW[3]]} | {name(rule(sh, est))} |")

    # ---- memory
    pg, pm = peaks(PILOT_G), peaks(PILOT_M)
    tmax, tn = telemetry_peak(RUN_G)
    allowed = total - MARGIN_MIB
    print(f"\n## Memory at -c {int(CTX):,}\n")
    print(f"CUDA reports {total:,} MiB (`{GP.A_LOG}`); the margin of {MARGIN_MIB} MiB allows a peak of {allowed:,}. "
          f"Phase G's last load pilot (`{PILOT_G}`, `load_pilot.peak_mib`): "
          + ", ".join(f"`{a}` {v:,}" for a, v in pg.items())
          + f". Phase G's run (`{RUN_G}/telemetry.csv`, {tn:,} samples): at most {tmax:,}. Phase M's load pilot "
          f"(`{PILOT_M}`, -c 16384, q8_0): " + ", ".join(f"`{a}` {v:,}" for a, v in sorted(pm.items())) + ".")
    same_file = all(pm[MP.OLD[n]] == pm[NEW[n]] for n in (1, 2, 3)) and pm[MP.OLD_BASE] == pm[BASE]
    d3 = pm[NEW[3]] - pm[NEW[2]]
    if not same_file or d3 < 0:
        raise SystemExit("Phase M's pilot: the two files' peaks differ at a depth, or depth 3 below depth 2")
    mtp = max(pg[G_N1], pg[G_N2]) + d3
    d3_words = "depth 3 at depth 2's peak" if d3 == 0 else f"depth 3 {d3} MiB above depth 2"
    print(f"\nIn Phase M's pilot the two files peaked alike at each depth, and {d3_words}. Taking "
          f"this run's arms at Phase G's peaks, the MTP arms would peak near {mtp:,} MiB, {allowed - mtp} under the "
          f"{allowed:,} allowed, and the baseline at {pg[G_BASE]:,}.")

    # ---- the fallback
    pk = {c: peaks(rel) for c, rel in PILOTS_G.items()}
    ctxs = sorted(pk)
    fb_bytes = (ROOT / FALLBACK_MANIFEST).read_bytes()
    fb = json.loads(fb_bytes)
    if fb.get("lengths") != [*G.LOW, FALLBACK_TOP]:
        raise SystemExit(f"{FALLBACK_MANIFEST}: levels {fb.get('lengths')}, not {[*G.LOW, FALLBACK_TOP]}")
    low = {(x["doc"], x["length"]): x for x in man["prompts"] if x["length"] in G.LOW}
    if {(x["doc"], x["length"]): x for x in fb["prompts"] if x["length"] in G.LOW} != low:
        raise SystemExit(f"{FALLBACK_MANIFEST}: its prompts below the top level are not {MANIFEST}'s")
    print(f"\n## The memory fallback: -c {FALLBACK_CTX:,}, top level {FALLBACK_TOP:,}\n")
    print("Phase G's three load pilots, `load_pilot.peak_mib` (MiB):\n")
    print("| -c | pilot | " + " | ".join(f"`{a}`" for a in G.ARMS) + " |")
    print("|---|---|" + "---|" * len(G.ARMS))
    for c in sorted(pk, reverse=True):
        print(f"| {c:,} | `{PILOTS_G[c]}` | " + " | ".join(f"{pk[c][a]:,}" for a in G.ARMS) + " |")
    step = {a: (pk[ctxs[-1]][a] - pk[ctxs[0]][a]) / ((ctxs[-1] - ctxs[0]) / 8192) for a in G.ARMS}
    exp_fb = {a: pk[ctxs[0]][a] - step[a] * (ctxs[0] - FALLBACK_CTX) / 8192 for a in G.ARMS}
    mtp_fb = max(exp_fb[G_N1], exp_fb[G_N2]) + d3
    tops = [x for x in fb["prompts"] if x["length"] == FALLBACK_TOP]
    n_fb = [x["n_tokens"]["on"] for x in tops]
    hang = sorted((x["doc"], y) for x in tops for y in x["partial_ubatches"]["on"]
                  if HANG_PIECES[0] <= y <= HANG_PIECES[1])
    print("\nOver those contexts each 8,192 cells of -c moved the peak by "
          + ", ".join(f"`{a}` {step[a]:.1f}" for a in G.ARMS)
          + f" MiB on average; carried on to -c {FALLBACK_CTX:,}, the MTP arms near {mtp_fb:,.0f} MiB, "
          f"{allowed - mtp_fb:,.0f} under the {allowed:,} allowed.")
    print(f"\n`{FALLBACK_MANIFEST}`: sha256 {hashlib.sha256(fb_bytes).hexdigest()}, levels "
          + ", ".join(f"{x:,}" for x in fb["lengths"]) + f"; its 24 prompts below the top level are `{MANIFEST}`'s, "
          f"entry for entry. At {FALLBACK_TOP:,} the prompts hold {min(n_fb):,} to {max(n_fb):,} tokens with "
          f"thinking on; partial pieces of {HANG_PIECES[0]} to {HANG_PIECES[1]} tokens: "
          + (", ".join(f"{d} {y}" for d, y in hang) if hang else "none") + ".")
    fb_sha = hashlib.sha256(fb_bytes).hexdigest()

    # ---- the hang
    pp = json.loads(read(f"{PILOT_G}/pp.json"))
    print("\n## Request times and the hang\n")
    print("| level | limit, s (Phase G's) | longest prompt time, s, pilot / run | slowest request, s, run | "
          "limit over slowest |")
    print("|---|---|---|---|---|")
    slow, prun = {}, {}
    for lv in LEVELS:
        pmax = max(v for arm in pp.values() for v in arm.get(str(lv), []))
        prun[lv] = max(rows[key]["prompt_ms"] for key in rows if key[3] == lv) / 1000
        slow[lv] = max(rows[key]["wall_ms"] for key in rows if key[3] == lv) / 1000
        print(f"| {lv:,} | {limits[lv]} | {pmax:.1f} / {prun[lv]:.1f} | {slow[lv]:.1f} | "
              f"{limits[lv] / slow[lv]:.1f} |")

    pms = {(a, lv): st.mean(rows[(a, b, p, lv)]["prompt_ms"] for b in blocks for p in DOCS)
           for a in G.ARMS for lv in LEVELS}
    print("\nMean prompt time, ms: " + "; ".join(
        f"{lv:,}: " + ", ".join(f"`{a}` {pms[(a, lv)]:,.0f}" for a in G.ARMS) for lv in LEVELS) + ".")
    if not all(abs(math.log(pms[(G_N1, lv)] / pms[(G_N2, lv)])) < 0.01 < math.log(pms[(G_N1, lv)] / pms[(G_BASE, lv)])
               for lv in LEVELS):
        raise SystemExit("in Phase G MTP's prompt time differs between the depths, or is not above the baseline's")

    # ---- cost
    over_g, span_g, runs_g = overhead(RUN_G, {k_: a["row"] for k_, a in G.table(data["attempts"]).items()}, data)
    over_m, _, runs_m = overhead(RUN_M, mrows, mdata)
    over_h = IP.run_overheads(hrows, hdata)[0]
    n_g, n_m = len(G.table(data["attempts"])), len(mrows)
    wall = {(a, lv): st.mean(rows[(a, b, p, lv)]["wall_ms"] for b in blocks for p in DOCS) / 1000
            for a in G.ARMS for lv in LEVELS}
    arm_run = {a: P * sum(wall[(G_OF[a], lv)] for lv in LEVELS) + over_g for a in ARMS}
    print("\n## Cost\n")
    print(f"From Phase G's run: an arm-run took {over_g:.1f} s beyond its requests ({runs_g} arm-runs). Phase M, "
          f"which alternated the two files over its {runs_m} arm-runs, took {over_m:.1f} s, and Phase H, one file, "
          f"{over_h:.1f} s: alternating the files added nothing measurable. Mean request wall time, s:\n")
    print(f"| arm | {G.MID:,} | {TOP:,} |")
    print("|---|---|---|")
    for a in G.ARMS:
        print(f"| `{a}` | {wall[(a, G.MID)]:.1f} | {wall[(a, TOP)]:.1f} |")
    print(f"\nAn arm-run sends {len(j_order)} requests: "
          + ", ".join(f"`{a}` {arm_run[a] / 60:.1f} min" for a in ARMS)
          + " (each arm at its Phase G counterpart's times; streaming taken as costing nothing).\n")
    print("| design | arms | blocks | requests | hours | choice's bound above its estimate at 113,664 | "
          "known negative | loses |")
    print("|---|---|---|---|---|---|---|---|")
    cost = {}
    for key, (arms, nb, loses) in OPTIONS.items():
        h = nb * sum(arm_run[a] for a in arms) / 3600
        cost[key] = h
        kh = HP.pct(HP.blocks_only_half_width(kn, len(cells), nb, KN_LEVEL)) if NOSTREAM in arms else "none"
        print(f"| {key} | {len(arms)} | {nb} | {len(arms) * nb * len(j_order)} | {h:.2f} | "
              f"{HP.pct(HP.half_width(t[('CH2', TOP)], P, nb, CHOICE_TWO_SIDED))} | {kh} | {loses} |")
    pil = sum(over_g + sum(st.mean(rows[(G_OF[a], b, p, lv)]["wall_ms"] for b in blocks) / 1000
                           for p, lv in PILOT_REQUESTS) for a in ARMS)
    reg_h = cost[REGISTERED]
    if not reg_h < 10 or not reg_h < cost["a"]:
        raise SystemExit("the registered design is not under 10 h or not cheaper than five arms")
    print(f"\nThe registered design ({REGISTERED}): {len(ARMS)} arms, one {len(ARMS)} x {len(ARMS)} Williams square, "
          f"{B} blocks, {len(ARMS) * B * len(j_order)} requests, {reg_h:.2f} h before the pilot, crashes and retries. "
          f"The load pilot ({', '.join(f'{p} at {lv:,}' for p, lv in PILOT_REQUESTS)}, each arm once): about "
          f"{pil / 60:.1f} min. The square ran {span_g / 3600:.2f} h in Phase G against the {g_cost_line()} h of its "
          "pilot's cost line.")

    # ---- levels
    print("\n## Levels and thresholds\n")
    print(f"- known negative {lv_pct(KN_LEVEL)} %, within {1 - EQUIV:.2f} to {1 + EQUIV:.2f}")
    print(f"- positive control {lv_pct(PC_LEVEL)} % (three settings at two levels), eligible above {WORTH:.2f}")
    print(f"- question 1, one-sided {lv_pct(CHOICE_ONE_SIDED)} % (two-sided {lv_pct(CHOICE_TWO_SIDED)} %), against "
          f"{NEAR}; at most {lv_pct(1 - CHOICE_ONE_SIDED)} % for a candidate, {lv_pct(len(CANDIDATES) * (1 - CHOICE_ONE_SIDED))} "
          "% over the two")
    print(f"- question 2, {lv_pct(Q2_LEVEL)} %")

    # ---- the predictions, as registered
    rng = {key: (min(v.values()), max(v.values())) for key, v in mod.items()}
    q2_words = ("it is shown slower at both levels in scenario a and not shown either way in b" if q2_shown_a
                else "whether it is shown slower is not predicted: in scenario a its distance from 1 lies within "
                     "question 2's half-width")
    preds = [
        f"1. The known negative holds: its {lv_pct(KN_LEVEL)} % interval lies within {1 - EQUIV:.2f} to "
        f"{1 + EQUIV:.2f}.",
        "2. The old file at depth 1 and the new file at depths 2 and 3 are each faster than no speculation at both "
        "levels, and each is eligible.",
        f"3. Point estimates over the window, rounded to two decimals, over the {WORDS[len(SCENARIOS)]} scenarios: "
        "over no speculation, "
        + "; ".join(f"{name(a)} " + " and ".join(span(*rng[(a, BASE, lv)]) for lv in LEVELS) for a in ARMS[1:5])
        + f" at {G.MID:,} and {TOP:,}; the old file at depth 1 over the new at depth 2 "
        + " and ".join(span(*rng[(O1, NEW[2], lv)]) for lv in LEVELS) + ", and over the new at depth 3 "
        + " and ".join(span(*rng[(O1, NEW[3], lv)]) for lv in LEVELS) + "; the new file at depth 1 over the old "
        + " and ".join(span(*rng[(NEW[1], O1, lv)]) for lv in LEVELS) + ".",
        "4. The old file at depth 1 is shown more than 2 % slower than the new file at depth 2 at both levels, and "
        "the rule gives the new file at depth 2 for requests of 65,536 tokens or more (scored on the setting). "
        "The model gives depth 2 a pass with probability " + ", ".join(
            f"{prob(p_pass[(sc, NEW[2])])} in {sc}" for sc in SCENARIOS) + ", and the rule depth 2 with probability "
        + ", ".join(f"{prob(p_rule[(sc, NEW[2])])} in {sc}" for sc in SCENARIOS) + " (by simulation, "
        + ", ".join(f"{p_rule_anew[(sc, NEW[2])]:.3f}" for sc in SCENARIOS) + " with the documents drawn anew); "
        "whether depth 3 passes is not predicted (probability "
        + ", ".join(f"{prob(p_pass[(sc, NEW[3])])} in {sc}" for sc in SCENARIOS) + ").",
        f"5. The new file at depth 1 over the old rounds to {span(min(q2_mod.values()), max(q2_mod.values()))} at "
        f"each level; {q2_words}.",
    ]
    print("\n## Predictions, as registered\n")
    print("\n".join(preds))

    # ---- the section's text
    sec = section(locals())
    units_n = sec.count("\n\n") + 1
    print(f"\n{units_n} blocks of text; `--section` prints them wrapped at {WIDTH} columns.")
    return sec


def section(v: dict) -> str:
    """PREREGISTRATION.md's Phase J section, from the figures `figures` computed (its locals)."""
    mod, thr, need_c = v["mod"], v["thr"], v["need_c"]
    head, margin, g_choice = v["head"], v["margin"], v["g_choice"]
    pch, elig, knh, q2h, q2mde = v["pch"], v["elig"], v["knh"], v["q2h"], v["q2mde"]
    cost, arm_run, pil, mtp, allowed = v["cost"], v["arm_run"], v["pil"], v["mtp"], v["allowed"]
    mtp_fb, fb_sha, n_fb, hang, limits, slow = v["mtp_fb"], v["fb_sha"], v["n_fb"], v["hang"], v["limits"], v["slow"]
    pg, preds, kn_m, short_ratio = v["pg"], v["preds"], v["kn_m"], v["short_ratio"]
    n_lo, n_hi, free, sum_k, full_docs = v["n_lo"], v["n_hi"], v["free"], v["sum_k"], v["full_docs"]
    book_n, book_k, man_sha = v["book_n"], v["book_k"], hashlib.sha256(v["man_bytes"]).hexdigest()
    over_m, over_h, words, P, B = v["over_m"], v["over_h"], v["words"], v["P"], v["B"]
    f_ch3 = v["f_ch3"]
    top_c = g_choice[TOP]
    mid_c = g_choice[G.MID]
    hours = {key: f"{h:.2f}" for key, h in cost.items()}
    arms_list = listed(f"`{a}`" for a in ARMS)
    mtp_arms = listed(f"`{a}`" for a in ARMS[1:])
    units = [
        HEADING,
        "Registered 2026-12-12, after Phase M's results and Phase I's run, and before any Phase J data: no Phase J "
        "run, smoke test or pilot had taken place when this was first committed, and nothing in this repository "
        "records the #33778 build or the new file serving a context of more than 16,384 tokens. An earlier draft "
        "of this phase, written for the old file alone and never merged, is replaced by this text; its window, "
        "its memory fallback and its pilot are kept. The harness is written after this text; what it must do is "
        "listed under \"What the harness must do\" and is set out in full in `bench/J_HARNESS.md` before any of it "
        "is written. Every planning figure below is printed by `analysis/j2_predictions.py`, whose output is "
        "`analysis/j2_predictions_output.md`, and `python3 analysis/j2_predictions.py --section` prints this "
        "section whole. Any later revision is listed at the end of this section with what had run by then.",
        f"**Why.** Requests of 65,536 tokens or more run MTP at depth 1 on the old file. Phase G chose depth 1 on "
        f"the stock build: depth 1 over depth 2 was {math.exp(mid_c['m']):.4f} at 65,536 tokens and "
        f"{math.exp(top_c['m']):.4f} at 113,664, and at 113,664 its one-sided 97.5 % upper bound, "
        f"{math.exp(top_c['hi']):.4f}, was not below 0.98, so depth 1 was not shown more than 2 % slower at both "
        f"levels; depth 2's margin over depth 1 fell from {margin[LOW]:.4f} at 1,024 tokens to {margin[TOP]:.4f} "
        f"at 113,664. Phase M then kept these requests on the old file at depth 1 because the new head, on short "
        f"prompts, was slower at depth 1 ({head[1]:.4f}), while it was faster at depth 2 ({head[2]:.4f}) and depth "
        f"3 ({head[3]:.4f}). Phase M did not ask whether the new file at a greater depth beats the old file at "
        f"depth 1: on short prompts the old file at depth 1 ran at {short_ratio:.4f} of the new file at depth 2. "
        "Phase I kept the new file at depth 2 below 65,536 tokens. This phase asks that question at long context, "
        "on Phase G's eight documents.",
        "**Questions.** On the #33778 build, one request at a time, thinking on, on Phase G's eight documents at "
        "65,536 tokens and at the top level the run is held to (113,664 tokens, or 105,472 under the memory "
        "fallback below), each arm read over the same number of generated tokens: (1) whether the old file at "
        "depth 1 is shown more than 2 % slower than the new file at depth 2 or at depth 3 at both levels; (2) "
        "whether the new file at depth 1 is slower or faster than the old file at depth 1 there. Question 1, with "
        "each setting's gain over no speculation, sets what later phases run for requests of 65,536 tokens or "
        "more; question 2 is reported with it and changes nothing.",
        "**Build and files.** The #33778 build alone, as Phase H registered it: its record is "
        "`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256 "
        "cb2791b91d8e790857fedbbc6a841d125e950688bf8b3e1f4c3537d41e9edf48), its commit "
        "5ad48a0798b5a832a1b480b0031ab4efa3784f65 and its tree 7e0431bce466f98658f06a81b64d7fea40fdebcf, which the "
        "driver checks with the clone's status, the libraries' sha256 and the binary's version line, as for Phase "
        "H; every arm-run's server log must name commit 5ad48a079. The two files are Phase M's (\"The two files\"): "
        f"`{O1}` loads the old file, {fform(v['files'][0])}, and every other arm the new file, "
        f"{fform(v['files'][1])}, each by `-m`, and both load the second file, {fform(v['files'][2])}, which the "
        "new file's directory holds as a hard link to the old one's. "
        "The two files are the same outside the MTP layer, which a server without MTP does not evaluate; "
        f"in Phase M their baselines ran at {kn_m[0]} of each other (90 %: {kn_m[1]} to {kn_m[2]}) with the same "
        "text at every prompt, so one baseline, on the new file, serves every arm. The stock build is not run.",
        f"**Arms.** Six, in one 6 x 6 Williams square, six blocks, row order shuffled with seed {SEED}, which no "
        f"earlier phase or draft uses: {arms_list}. The first five are streamed; `{NOSTREAM}` is the new file's "
        "depth-2 server again with requests not streamed (the known negative, below). The server is Phase G's as "
        "it ran (`results/g1_20261208_110258`): Phase A's argv with a context of 114,688 tokens (`-c 114688`, or "
        "the memory fallback below) and f16 K/V for the target and the draft, Phase E's flags, one slot, no `-ub` "
        "or `-b`, on the #33778 build's binary. Each MTP arm's argv is that of Phase G's arm at its depth, at "
        "depth 3 Phase G's depth-2 argv with `--spec-draft-n-max` 3, and `-m` naming its file; the two depth-2 "
        "arms have the same argv. Driver `bench/run_d.sh` with `D_RUN=j1`; report `analysis/j_report.py`.",
        "Why these six. The decision compares the old file at depth 1, the setting now, with the new file at "
        "depths 2 and 3, Phase M's setting and its fastest depth on short prompts. The baseline gives the "
        "positive control, eligibility and the crash rule's reference. The known negative tests what streaming "
        "costs, since every other comparison sets streamed arms against each other. The new file at depth 1 asks "
        "whether Phase M's finding at depth 1 holds at long context. The runner's square has one block for each "
        "arm, two for each when the number of arms is odd, and refuses a truncated square: the five arms without "
        f"the new file at depth 1 would take ten blocks ({hours['a']} h), the six take six ({hours['c']} h), and "
        f"four without the known negative and the new file at depth 1 four blocks ({hours['b']} h) or eight "
        f"({hours['b8']} h), without a check of streaming. The document term carries almost all of each "
        "comparison's error, so blocks beyond the square's buy little (\"Size and precision\").",
        "**Stock clocks.** Both clock offsets at 0 for the load pilot and the run, as in Phases G, H, M and I, "
        "set, read back, checked and restored as Phase G's \"Clock state\" says.",
        f"**Prompts.** The 16 prompts at 65,536 and 113,664 tokens of Phase G's run, from `{MANIFEST}`, sha256 "
        f"`{man_sha}`. Their prompt files are not committed; the driver's preflight compares them with the "
        f"manifest (`python3 bench/g_prompts.py check --offline --ctx 114688`), as for Phase G. They hold "
        f"{n_lo[G.MID]:,} to {n_hi[G.MID]:,} and {n_lo[TOP]:,} to {n_hi[TOP]:,} tokens with thinking on. Each "
        "arm-run sends them in Phase G's order with the requests at 1,024 and 16,384 left out: documents b1 c1 b2 "
        "c2 b3 c3 b4 c4, and within each genre two documents start at 65,536 and two at the top level.",
        "**Requests.** Phase G's: temperature 0, seed 42, `max_tokens` 512, no `logprobs`, `cache_prompt` false, "
        "thinking at the template's default (effort \"high\"), one at a time after Phase A's warm-up. The five "
        "streamed arms add `\"stream\": true`, `\"stream_options\": {\"include_usage\": true}` and "
        "`\"timings_per_token\": true`, as in Phase I; the non-streamed arm sends Phase G's body unchanged. A "
        "streamed response's chunks are read as Phase I's \"What a streamed response carries\" describes them, "
        "with its revision of 2026-12-09. The server sends a streamed request's status line and headers when the "
        "slot starts on the prompt, before processing it (`tools/server/server-context.cpp` 4302-4309 and "
        f"5452-5453 at 5ad48a079), and a 30 s ping can come while the prompt is processed: in Phase G's run a "
        f"prompt at 113,664 took up to {v['prun'][TOP]:.1f} s. Neither the headers nor a ping is an answer.",
        f"**How many tokens a response gives.** Phase G's committed lengths at these two levels: every code "
        f"response ran to the 512-token cap, and every book response stopped before it, at {min(book_n)} to "
        f"{max(book_n)} tokens, each arm at a length of its own, the same in all six blocks. Phase G's reading "
        f"over the cells in which every response reached 512 tokens kept {words[full_docs[G.MID]]} documents at "
        f"each level, fewer than the {words[P - MAX_DOCS_OUT]} it needs, and judged nothing; Phase I's reading of "
        "tokens "
        "1,025 to 2,048 was judged at no depth, because few responses ran that long. This design therefore asks "
        "no question of a length the responses may not reach. Each cell is read over the length every response "
        f"to it reaches (the window, below): on Phase G's lengths, {sum_k[G.MID]:,} tokens an arm-run at 65,536 "
        f"and {sum_k[TOP]:,} at 113,664, the book cells {min(book_k)} to {max(book_k)} tokens each. The cap stays "
        f"at 512: the longest prompt leaves {free:,} cells of the context, so a cap of 1,024 would fit, but it "
        "would lengthen only the code responses, by an amount no run has measured at long context, and would "
        "leave the requests no longer Phase G's, on whose lengths and times this plan rests.",
        "**The window.** For document p and level L, k(p, L) is the fewest tokens generated by any counted request "
        f"of the five streamed arms for p at L, over the six blocks. Each streamed request is read over its first "
        "k(p, L) tokens, the window's end placed as Phase I places window 1's, with k(p, L) in place of 512: the "
        "last chunk that carries `timings` with the same `predicted_ms` as the first one whose `predicted_n` "
        "reaches k(p, L), the end of the step that generated token k(p, L) as far as the stream shows it, and the "
        "rate there is `predicted_n / predicted_ms`. A response of k(p, L) tokens is read whole. The same k(p, L) "
        "holds for every streamed arm and block, so each is read over the same number of tokens of its own "
        "response; the texts may differ, since speculation does not preserve the output. k is set by this run's "
        "lengths, which speculation changes, but it cuts every response to a prompt at one point and leaves no "
        f"prompt out. On Phase G's lengths k would be 512 at every code cell and {min(book_k)} to {max(book_k)} "
        f"at the book cells, and the window would leave out {100 * st.mean(v['cut_share']):.1f} % of a "
        f"response's tokens on average and {100 * max(v['cut_share']):.1f} % at most; with a request's time "
        f"taken as even along it, the window moves each of Phase G's comparisons by at most "
        f"{100 * (math.exp(max(v['moved'])) - 1):.2f} %. How the rate runs along a response at long context has "
        "not been measured, and a window's end can fall up to the depth past token k. A sensitivity reading below "
        f"ends every window {END_GAP} tokens earlier.",
        "Why the window. `ignore_eos` would run every response to 512 tokens, about half of a book response's "
        "tokens after its natural end, text no client receives, and would change every request from Phase G's. A "
        "cap at a k taken from Phase G's lengths needs no streaming, but a response that stops before its k "
        "cannot be cut afterwards. Streaming leaves Phase G's prompts and request parameters as they were and "
        "gives the whole response and any k from one request; its cost is the known negative's arm.",
        "**Rules.** Phase G's \"Rules\" apply, with its per-request reading of Phase D's \"What counts\" and "
        "\"Stopped runs\", its checks of the prompt tokens against the manifest, of `n_ubatch`, `n_ctx_seq`, `K "
        "(f16)`, `Drafts may degrade` and the batch starts, its 32-token and ending rule by (document, level) "
        "cell, its resume, retry rounds, crash classes P, D and O and its crash rule, each MTP arm "
        f"({mtp_arms}) tested against `{BASE}`, with these changes:",
        "- A request's server must name the #33778 build's commit and have its libraries, as in Phase H, and name "
        "its arm's file as the model it loads; an MTP server must create its draft context against that file, as "
        "in Phase M.",
        f"- A request unanswered within its level's limit while its server lives is a hang: {limits[G.MID]} s at "
        f"65,536 and {limits[TOP]} s at 113,664. These are Phase G's limits at the two levels, "
        f"{limits[G.MID] / slow[G.MID]:.1f} and {limits[TOP] / slow[TOP]:.1f} times the slowest request of its "
        "run there; at 105,472 the limit of 113,664 holds. A streamed request is answered when `data: [DONE]` "
        "arrives, and its limit runs from the sending of the request. On a hang the run stops without verdicts "
        "and is run once more, as Phase G's \"Hang\" says.",
        "- A streamed request counts only if it was read to its end and its chunks meet Phase I's \"Rules\"; a "
        "stream that breaks, or ends with an error event or a status other than 200, is handled as Phase I says, "
        "with its revision of 2026-12-09.",
        f"- A comparison at a level needs, for each document kept, {words[MIN_BLOCKS]} of the six blocks in which "
        f"every request it uses counted; a level with more than {words[MAX_DOCS_OUT]} of the eight documents left "
        f"out or short of blocks is not judged for that comparison. The known negative needs {words[MIN_BLOCKS]} "
        "blocks in which both depth-2 arms counted at every cell kept.",
        "No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest of the square or a retry "
        "that differs from the registered one, a prompts' manifest or prompt file whose sha256 differs from the "
        "registered one, a build whose tree or libraries differ from its record, or a model file whose sha256 "
        "differs from Phase M's, or a server log or draft context that names another file than its arm's; and none "
        "but the known negative's when the known negative fails or is not judged.",
        "**Analysis.** Rate: `predicted_n / predicted_ms`, at the window's end (the primary reading) or from a "
        "request's final `timings` (whole responses). Each comparison is Phase G's estimator at one level: the log "
        "ratio of two arms' requests for a document in one block, averaged over the blocks in which both counted "
        "and then over documents, with Phase A's document and block terms and Welch-Satterthwaite degrees of "
        "freedom. Families, Bonferroni within each, none across them:",
        f"- **Known negative:** `{NEW[2]}` against `{NOSTREAM}`, whole responses, per block over the 16 (document, "
        f"level) cells, as Phase A's noise floor: the {lv_pct(KN_LEVEL)} % interval must lie within "
        f"{1 - EQUIV:.2f} to {1 + EQUIV:.2f}. It shows that streaming and its reader cost the new file's depth-2 "
        "arm less than 1 % of its rate, and that the block term holds; a cost that rises with the tokens sent a "
        "second could be larger at depth 3, and a cost confined to part of a response it cannot see. If it fails "
        "or is not judged, the run gives no other verdict.",
        f"- **Positive control and eligibility:** `{O1}`, `{NEW[2]}` and `{NEW[3]}`, the three settings a decision "
        f"may give, against `{BASE}` at each level, over the window, {lv_pct(PC_LEVEL)} % (Bonferroni over the six). "
        "An arm is faster at a level when the interval lies above 1; it is eligible when its lower bound is above "
        f"{WORTH:.2f} at both levels.",
        f"- **Question 1, the choice:** `{O1}` against `{NEW[2]}` and against `{NEW[3]}` at each level, over the "
        f"window. The old file at depth 1 is shown more than 2 % slower than a candidate at a level when the "
        f"one-sided {lv_pct(CHOICE_ONE_SIDED)} % upper bound of that ratio (the upper end of the two-sided "
        f"{lv_pct(CHOICE_TWO_SIDED)} % interval) lies below {NEAR}: Phase A's one-sided 95 %, Bonferroni over the "
        "two candidates within a level. A candidate passes when the old file at depth 1 is shown so against it at "
        "both levels. If none passes, the old file at depth 1 stays. If both pass, the choice is made in Phase A's "
        "form on point estimates: each is taken at its smaller estimate over the two levels (the candidate over "
        "the old file at depth 1), the reference is the one with the higher, and the choice is the smaller depth "
        f"whose estimate is at least {NEAR} of the reference's. This choice between two candidates that pass is "
        "not tested, and the README says so.",
        f"- **Question 2, the new head at depth 1:** `{NEW[1]}` against `{O1}` at each level, over the window, "
        f"{lv_pct(Q2_LEVEL)} % (Bonferroni over the two levels): faster, slower, or not shown either way. It is "
        "read arm against arm; the two files' baselines are not both run here, and Phase M's known negative "
        "bounds an offset between them.",
        "Why the rule is so. Leaving the old file at depth 1 is the union, over the two candidates, of an "
        "intersection over the two levels. When the old file at depth 1 is truly within 2 % of a candidate at one "
        f"level or both, that candidate passes with probability at most {lv_pct(1 - CHOICE_ONE_SIDED)} %, the "
        "level at that level, whatever the other shows, so the intersection needs no correction across the "
        f"levels, and the setting is left wrongly with probability at most "
        f"{lv_pct(len(CANDIDATES) * (1 - CHOICE_ONE_SIDED))} %, the sum over the two, which is why the "
        "correction is made within a level. This is Phase I's two-set rule with levels for sets, and Phase G's "
        "need of both levels, with the setting now on the old file and its candidates on the new. Phase G took "
        "one-sided 97.5 % for the two levels themselves; that correction is not needed for an intersection, and "
        "it is spent here on the two candidates instead. Between two that pass, the smaller of a candidate's two "
        "estimates takes it at the level less favourable to it, and Phase A's form keeps the smaller depth unless "
        "the larger is more than 2 % faster, since no test separates them.",
        "**Decision.** For later phases with one request at a time whose requests reach 65,536 tokens or more. No "
        "decision is taken if no verdicts are computed, if the known negative fails or is not judged, or if none "
        "of the three settings is shown faster than no speculation at either level (the positive control; a "
        f"comparison not judged is not shown faster); then the old file at depth 1 stays, unless `{O1}` fails the "
        "crash rule, and then these requests run without speculation until a registered rerun. Otherwise, with D "
        "the arm question 1 chooses, or the old file at depth 1 when none passes: D if it is eligible, otherwise "
        "the other candidate if it passed question 1 and is eligible, otherwise the old file at depth 1 if it is "
        "eligible, otherwise the new file at the smaller eligible depth, otherwise no speculation. An arm that "
        "fails the crash rule neither passes nor is eligible, and its comparisons are not judged; with the old "
        "file at depth 1 failing it, question 1 has nothing to compare and no candidate passes; a failure of "
        f"`{NEW[2]}` or `{NOSTREAM}` leaves the known negative not judged, and no decision is taken. A comparison "
        "the rule needs that is not judged for another reason, its level short of documents, is read as unknown, "
        "as in Phase G: a decision is taken when every outcome the unknown comparisons could have gives the same "
        "setting; otherwise none is taken and the old file at depth 1 stays, unless it fails the crash rule, "
        "when these requests run without speculation until a registered rerun, and the README says that the "
        "setting was not measured at the level not judged. Two candidates that both pass with an estimate not judged "
        "leave either one possible. `setting` in `analysis/j2_predictions.py` applies this rule.",
        "What follows. If the setting moves to the new file, every setting with thinking on and one request at a "
        "time runs on the new file; the old file is still kept on disk for thinking off and requests in flight, "
        "which keep the old file at depth 1 as Phase M decided. If the old file at depth 1 stays, nothing "
        "changes, and the README says that the new file was not shown more than 2 % faster at both levels at "
        "depth 2 or 3, or why the run gave no decision. If the setting is no speculation, the README says that "
        "MTP was not shown more than 1 % faster on prompts of this length on this host, or names the arm that "
        "failed the crash rule. The README states which case it was, with the P crashes "
        "per attempt of the setting and of no speculation, that the setting was measured at stock clocks with "
        "the top level the run was held to and responses of up to 512 tokens, that it rests on the decode rate "
        "alone, and that Phase G found MTP, counting the prompt's time, took longer per generated token than no "
        f"speculation at 65,536 and 113,664 tokens. In Phase G MTP's prompt took about as long at depth 1 as at "
        f"depth 2, {v['pms'][(G_N1, TOP)]:,.0f} and {v['pms'][(G_N2, TOP)]:,.0f} ms at 113,664 against "
        f"{v['pms'][(G_BASE, TOP)]:,.0f} without speculation, and the two files' MTP layers have the same tensors' "
        "shapes, so the prompt's time is not expected to order the settings; the report describes it. Question 2 "
        "changes nothing; the README reports it beside the decision. If it shows the new file at depth 1 faster "
        "than the old at both levels, nothing moves on this run, and whether the depth-1 settings move to the new "
        "file is left to a phase registered for it. If the known negative fails, no decision is taken, and the "
        "next step is a registered revision that reads the arms without streaming, over whole responses, Phase "
        "G's estimand, before anything else changes, except as above when the old file at depth 1 fails the "
        "crash rule.",
        "**Sensitivity readings,** each reported beside the families; no decision rests on them, and the report "
        "says which verdict any of them reverses: every family over whole responses, Phase G's estimand; the "
        f"positive control and questions 1 and 2 over windows that end at k(p, L) - {END_GAP}, a cell whose "
        f"k(p, L) - {END_GAP} is below 32 left out of that reading; and Phase G's other three, without the cells "
        "holding a repetition loop, without the terms that use a request sent within 60 s of its server becoming "
        "ready (instance 1 of each arm-run in the square excepted), and without the terms that use a request "
        "answered in a retry round.",
        "**Described, not judged:** k(p, L) and the arm that set it, against the k Phase G's lengths give; the "
        f"cells whose k is below {FAR} of the median length of their responses; window ends placed more than the "
        "depth past token k, and tokens without a chunk of their own; the new file at depth 1 against no "
        "speculation; Phase A's rule among the new file's depths 1 to 3; whether the texts of the two depth-1 "
        "arms, and of the two depth-2 arms, are the same; the baseline and the old file at depth 1 against Phase "
        "G's runs of them (another build and session, both at stock clocks); acceptance by draft position and "
        "tokens a step by level; prompt processing time by arm and level; clocks and power in decode windows; "
        "crashes by arm and class; every Xid line.",
        "**Predictions.** From `analysis/j2_predictions.py`, a derivation and not evidence; the numbered list "
        "below is printed there word for word. Each arm is read on its Phase G counterpart's requests over the "
        "window (no speculation on Phase G's baseline, depth 1 on its depth 1, depths 2 and 3 on its depth 2), "
        "each request's rate moved by what a scenario keeps, under five scenarios: "
        + "; ".join(f"({sc}) {w}" for sc, w in SCENARIOS.items()) + ". Scenarios a to c rest on Phase G's own "
        "measurements of these documents at these levels; d and e on Phase M's prompts, another set. Depth 3, "
        "which Phase G did not run, is depth 2 on the same build and file times Phase M's depth 3 over depth 2 "
        "on that file, with Phase G's change of the gain from 1,024 tokens carried on from depths 1 and 2 to "
        "depth 3 linearly in logs; so #33778's effect at depth 3, which no run has measured, is taken as depth "
        "2's. The change with the level, measured on the stock build and the old file, is assumed the same on "
        "the #33778 build and either file. How likely an outcome is "
        "takes each estimate as normal about the scenario's ratio with only this run's and Phase G's block and "
        "residual terms, since this run reruns Phase G's documents, the two levels independent and a "
        "cell-by-session term taken as 0; the output also gives the probabilities with the documents drawn anew "
        "and with an assumed cell-by-session term.",
        *preds,
        f"On these eight documents (scenarios a to c), prediction 4 turns on whether both the new head's gain "
        f"and #33778's gain at depth 2 vanish at long context. With either kept the old file at depth 1 over the "
        f"new at depth 2 is {mod[(O1, NEW[2], G.MID)]['b']:.4f} and {mod[(O1, NEW[2], TOP)]['b']:.4f} or below "
        f"(scenario b), and depth 2 passes with probability {prob(v['p_pass'][('b', NEW[2])])} "
        f"({v['p_anew'][('b', NEW[2])]:.3f} with the documents drawn anew); with both gone (c) it is "
        f"{mod[(O1, NEW[2], G.MID)]['c']:.4f} and {mod[(O1, NEW[2], TOP)]['c']:.4f}, Phase G's own choice, and "
        f"depth 2 passes with probability {prob(v['p_pass'][('c', NEW[2])])} "
        f"({v['p_anew'][('c', NEW[2])]:.3f}); at 113,664 it is shown with probability {HP.POWER:.2f} only when the "
        f"true ratio is {need_c[(NEW[2], TOP)]:.4f} or below. On Phase M's prompts (e) removing the new head "
        f"alone, #33778's effect kept, gives {mod[(O1, NEW[2], G.MID)]['e']:.4f} and "
        f"{mod[(O1, NEW[2], TOP)]['e']:.4f}, and depth 2 passes with probability "
        f"{prob(v['p_pass'][('e', NEW[2])])}. In a both candidates pass; depth 2's smaller estimate over the old "
        f"file at depth 1, {v['a_small'][NEW[2]]:.4f}, is the higher, so it is the reference and, the smaller "
        f"depth, the rule's choice; depth 3's, {v['a_small'][NEW[3]]:.4f}, is {v['a_ratio']:.4f} of it, and depth "
        f"3 would be chosen only above {v['a_small'][NEW[2]]:.4f} / {NEAR} = "
        f"{v['a_small'][NEW[2]] / NEAR:.4f}. Depth 3's change "
        "with the level is extrapolated, not measured: Phase G's depth 2 lost more of its gain than depth 1 from "
        "1,024 tokens to 113,664, and the model carries that on to depth 3.",
        "A prediction is not scored when a comparison it uses is not judged or gives no verdict, or when it "
        "involves an arm that fails the crash rule, with one exception: in a run without verdicts prediction 1 "
        "alone is scored, on the known negative's interval, when the known negative was judged and the run's "
        "prompts, build and files are the registered ones. If the run is held to 105,472 tokens, predictions 3 "
        "and 5 are scored at 65,536 alone, and prediction 4 on the setting the rule gives at the two levels the "
        "run has.",
        f"**Size and precision.** Phase G's terms by document and block stand for this run's: depth 1 against "
        f"depth 2 for the old file at depth 1 against the new at depth 2, and the same with every term multiplied "
        f"by {f_ch3:.3f}, the ratio of Phase M's planning variances on short prompts, against the new at depth 3. "
        f"With {words[B]} blocks the old file at depth 1 is shown more than 2 % slower than the new file at depth "
        f"2 when its estimate is below about {thr[(NEW[2], G.MID)]:.4f} at 65,536 and {thr[(NEW[2], TOP)]:.4f} "
        f"at 113,664, and than the new file at depth 3 below {thr[(NEW[3], G.MID)]:.4f} and "
        f"{thr[(NEW[3], TOP)]:.4f}. The positive control's {lv_pct(PC_LEVEL)} % half-widths are "
        + "; ".join(f"{HP.pct(pch[(x, G.MID)])} and {HP.pct(pch[(x, TOP)])} for {name(x)}" for x in SETTINGS)
        + ", and a setting is eligible when its estimates are above about "
        + "; ".join(f"{elig[(x, G.MID)]:.4f} and {elig[(x, TOP)]:.4f} ({name(x)})" for x in SETTINGS)
        + f". The known negative's {lv_pct(KN_LEVEL)} % half-width is {HP.pct(knh)}, with twice the block and "
        f"residual terms of Phase G's depth-2 arm as its stand-in. Question 2's {lv_pct(Q2_LEVEL)} % half-width "
        f"is {HP.pct(q2h)}, detecting {HP.pct(q2mde)} with probability {HP.POWER:.2f}, and it shows the new file "
        f"at depth 1 slower with probability {v['q2pow']:.2f} at a level whose true ratio is Phase M's "
        f"{head[1]:.4f}; its stand-in is Phase M's terms of the two "
        "heads at depth 1. The document term carries almost all of each MTP comparison's error, "
        "so more precision about documents like these would need more documents, not blocks; rerunning these "
        "eight gives none.",
        f"**Cost.** From Phase G's measured times, its run's request wall times at the two levels and "
        f"{v['over_g']:.1f} s an arm-run beyond its requests, each arm at its Phase G counterpart's times: "
        f"arm-runs of {arm_run[BASE] / 60:.1f} min without speculation and {arm_run[O1] / 60:.1f} min with it, "
        f"and {len(ARMS) * B * len(v['j_order'])} requests in {hours['c']} h before the pilot, crashes and retries; "
        f"the load pilot about {pil / 60:.1f} min. Phase M, which alternated the two files, took {over_m:.1f} s "
        f"an arm-run beyond its requests, and Phase H, on one file, {over_h:.1f} s. No crash is planned for: "
        f"Phase G's {v['n_g']:,} requests and Phase M's {v['n_m']:,} had none, at stock clocks.",
        "**Load pilot.** Before the run, `D_PILOT=load-j1`, with the offsets at 0, starts each of the six arms once "
        "with the run's argv and request bodies, warms it up and sends b1 at 65,536, b1 at the top level, c1 at the "
        "top level (a code document, whose response runs to the cap at the deepest context) and b1 at 65,536 again "
        "(no reuse). Phase G's rules for its load pilot apply: a request's limit is 900 s and a request gets up to "
        "four attempts; P and O crashes do not fail the pilot, but every arm needs an answered request at each "
        "level, and a pilot in which an arm has none at a level is run once more, and if the rerun ends the same "
        "way, Phase J does not run under this text; a request unanswered within 900 s while its server lives is a "
        "hang, and a request whose four attempts end in crashes, one of them a load failure, stops the pilot; "
        "either is run once more after the kernel log and the card's state have been read, and if the rerun stops "
        "the same way, Phase J does not run under this text, at either context. The pilot keeps what Phase G's "
        "load pilot keeps, its prompt times among them, and nothing from which a decode rate could be derived; "
        "the runner checks each stream as it reads it and keeps counts and the checks' outcomes, not the timings, "
        "as in Phase I. A check then confirms what Phase G's control confirmed (prompt tokens against the "
        "manifest, no reuse, `n_ubatch`, `n_ctx_seq`, `K (f16)`, no `Drafts may degrade` line, the batch starts, "
        "the memory margin and stock clocks), what Phase H's confirmed of the build (each server's commit, the "
        "libraries' sha256, the MTP arms' logged `n_max`, `n_min`, `p_min` and `backend_sampling`, a baseline that "
        "drafts nothing), what Phase M's confirmed of the files (each server's log names its arm's file and each "
        "MTP server creates its draft context against it), and what Phase I's confirmed of each streamed request, "
        "with its revision of 2026-12-09, and that a window's end can be placed at every length from 32 tokens to "
        "the response's own.",
        f"The memory margin is the check Phase G's pilots failed twice. Phase G's last pilot at this context peaked "
        f"at {pg[G_BASE]:,} MiB without speculation and {pg[G_N1]:,} and {pg[G_N2]:,} MiB with MTP, against the "
        f"{allowed:,} MiB allowed, 512 under the {allowed + MARGIN_MIB:,} MiB CUDA reports. In Phase M's pilot "
        f"the two files peaked alike at each depth, and {v['d3_words']}, so the MTP arms are "
        f"expected near {mtp:,} MiB, {allowed - mtp} under the limit. The pilot must show every arm's peak at or "
        "under the limit and no allocation failure in any server's log.",
        f"**The memory fallback.** If the pilot at a context of 114,688 tokens fails the margin, every arm moves to "
        f"a context of {FALLBACK_CTX:,} tokens with a top level of {FALLBACK_TOP:,}, the next step of 8,192 cells "
        f"below Phase G's, and a new load pilot follows there. Its prompts are built by `bench/g_prompts.py` with "
        f"{FALLBACK_TOP:,} in place of the top level (`--ctx {FALLBACK_CTX}`), offline, from the sources archived "
        f"outside the repository; the manifest `{FALLBACK_MANIFEST}`, sha256 `{fb_sha}`, was built so before this "
        "text, the script's `check --offline` at that context rebuilds it byte for byte, and its 24 prompts "
        f"below the top level are those of Phase G's manifest at 114,688, entry for entry. At {FALLBACK_TOP:,} the "
        f"prompts hold {min(n_fb):,} to {max(n_fb):,} tokens with thinking on; "
        + (f"one, {hang[0][0]}'s, has a partial piece of {hang[0][1]} tokens" if len(hang) == 1 else
           f"{len(hang)} have partial pieces") + f", in the range of {HANG_PIECES[0]} to {HANG_PIECES[1]} named "
        f"under Phase G's \"The Xid 109 hang\". Phase G's three pilots fell by {v['step'][G_N2]:.0f} MiB with MTP for each 8,192 "
        f"cells of context; carried on, the MTP arms would peak near {mtp_fb:,.0f} MiB at {FALLBACK_CTX:,}, "
        f"{allowed - mtp_fb:,.0f} under the limit. The pilot there must show what the first pilot must, the margin "
        f"among it, under the same rules. The run uses the first context whose pilot passes, 114,688 or "
        f"{FALLBACK_CTX:,}; if both pilots fail the margin, Phase J does not run under this text.",
        "**The pilot's addendum.** A dated addendum written before the run records the pilot that passed and gives "
        "the run's context and manifest, each alone on a line of its own in these backticked forms and no other: "
        "`J_CTX=C`, with C 114688 or 106496, and `J_MANIFEST_SHA256=H`, with H the sha256 this section gives for "
        "that context's manifest; the two are given together. If the pilot's longest prompt time at a level "
        "exceeds a third of its limit, that level's limit changes by Phase G's rule under \"Hang\", and the "
        "addendum gives the two levels' limits on a line of their own as `J_REQUEST_LIMITS=65536:A,T:B`, alone on "
        "its line, T the top level in plain digits (C less 1024) and A and B whole seconds of at least 1; "
        "otherwise it gives none, and the limits of the hang's item hold. `D_PILOT=load-j1` runs at a context of "
        "114,688 tokens unless an addendum holds the line `J_FALLBACK=106496`, alone on its line, which an "
        "addendum gives only when it records a pilot at 114,688 that failed the memory margin and no other check; "
        f"then it runs at {FALLBACK_CTX:,}. As the driver's guard reads an addendum, with the form lines left out, "
        "no sentence holds \"limit\" and a number of seconds (\"s\", \"second\" or \"seconds\") in either order, \"a hang: \" or \"unanswered within "
        "\" followed by a number, or a context as a backticked `-c N`. A failed check other than the margin, a hang, a load failure and "
        "a level with no answered request is a fault of the harness, the build or a file: it is repaired and the "
        "pilot run again, and the pilot changes nothing else. The run accepts a pilot of its own commit, or of an "
        "ancestor whose tree differs from the run's in this file alone.",
        "**What the harness must do.** Written out in `bench/J_HARNESS.md`:",
        f"- run the six arms, {arms_list}, on the #33778 build's binary taken from its record as for Phase H, in "
        f"one 6 x 6 Williams square of six blocks shuffled with seed {SEED}, with Phase G's argv at a context of "
        f"114,688 tokens, or of {FALLBACK_CTX:,} under the fallback, f16 K/V, `-m` naming each arm's file, "
        "`--spec-draft-n-max` 3 at depth 3, and the two depth-2 arms with the same argv;",
        "- `bench/retest_runner.py` resolving `-mtp1207` and `-nostream` together under Phase J's settings, "
        "`-nostream` outermost, an arm's file and its stream read from its name, as for Phase I;",
        "- send the 16 prompts at 65,536 and the top level of the manifest named above or the fallback's, in "
        "Phase G's order with the other levels left out and with Phase G's tags, after checking the manifest's "
        "sha256 against this section and the prompt files against the manifest, and check each request as "
        "Phase G's runner does;",
        f"- on the streamed arms, add Phase I's three fields and read the stream with Phase I's reader, keeping "
        f"every step's end with its counters and refusing a stream that breaks Phase I's \"Rules\" with its "
        f"revision of 2026-12-09; `{NOSTREAM}` sends Phase G's body;",
        "- for the hang, run each level's limit from the sending of the request to `data: [DONE]`; the headers, "
        "sent before the prompt is processed, and a ping are not an answer;",
        "- `D_RUN=j1` and `D_PILOT=load-j1` beside g1, m1 and i1: zero and restore the clock offsets as for Phase "
        "G, check the build as for Phase H and the three model files against their sha256 and sizes as for Phase "
        "M, and read from this section alone, from its `## Phase J:` heading to the next `## ` heading, its "
        "addenda included, each of these exactly once or refuse the run: the two manifests' forms (`` `path`, "
        "sha256 `hex` ``), the build record's (`` `path` (sha256 hex) ``), the hang item's \"is a hang: N s at "
        "65,536 and M s at 113,664.\", and each model file's (`` `path`, sha256 `hex`, N bytes ``); and the "
        "addenda's `J_CTX`, `J_MANIFEST_SHA256`, `J_REQUEST_LIMITS` and `J_FALLBACK` lines, refusing an addendum "
        "whose forms disagree with each other or with this section, or that the guard above catches; the "
        "addendum's limits, when given, take precedence over the hang's item, and the runner and the report take "
        "the context and the top level from `J_CTX`;",
        "- refuse a request whose server log does not name its arm's file, or whose MTP draft context names "
        "another, and refuse a pilot or a run unless the new file's directory holds the second file as the same "
        "inode as the old file's, the hard link the new file's arms open;",
        "- `bench/run_d.sh`'s guard of an addendum widened to the form above: a number of seconds written as "
        "\"s\", \"second\" or \"seconds\" (`s(econds?)?\\b`, where it now reads `s\\b`);",
        "- the pilot's checks above, kept without timings, the memory margin among them;",
        "- `bench/d_argv_check.py` and `analysis/d_report.py`'s `RUNS[\"j1\"]` for the six arms, the two files, "
        "the six blocks and the seed;",
        "- the report: k(p, L) for each cell, the window rates, the families, the decision as `setting` in "
        "`analysis/j2_predictions.py` gives it, with question 1's rule as `rule` there and its defaults, the predictions as scored at the "
        "run's top level, the sensitivity readings and the described items; and each new guard with a mutation "
        "the suite kills.",
        "**Not in this phase.** The stock build; the old file at depths 2 and 3; depths above 3; the levels of "
        "1,024 and 16,384 tokens; contexts above 114,688 tokens and below 106,496; responses past 512 tokens, and "
        "`ignore_eos`; documents other than Phase G's eight; thinking off; requests in flight; the card with its "
        "clock offsets.",
    ]
    return render(units)


if __name__ == "__main__":
    sys.exit(main())
