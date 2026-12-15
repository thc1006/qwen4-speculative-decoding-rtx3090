"""Phase D's, Phase E's and Phase F's reading, as PREREGISTRATION.md fixes it.

    python3 analysis/d_report.py results/d1_<stamp>        (d1, d2, d3, e1 or f1, read from the manifest)
    python3 analysis/d_report.py --retries N results/d<k>_<stamp>
        the arm-runs bench/run_d.sh runs again: N = 1 after the square, every
        cell with no counted attempt; N = 2 after that, baselines only

Each run is one Williams square of eight arms over eight blocks, each arm-run a
fresh server answering MT-Bench's 40 first turns, then retries. D1 and D2 are
read as Phase A was: for an arm against no speculation in the same blocks, the
mean over prompts of the per-prompt log ratio, with a prompt term and a block
term and Welch-Satterthwaite degrees of freedom. D3 is read per block from each
arm-run's rate while the server is full. E1 is one square of ten arms over ten
blocks, read as D1 against each other in three families (`read_e1`), and runs
only after its load pilot's positive control passed (bench/e_control.py). F1
is one square of ten arms over ten blocks, read as two contrasts in
milliseconds a step (`read_f1`), and runs only after its own control passed
(bench/f_control.py).

Speculation started, the line this reads (PREREGISTRATION.md, Phase D, "How
every run works", its "What counts" paragraph):
`statistics <type>: #calls(b,g,a) = ...`, printed at `-lv 4` by
`common_speculative_print_stats` (common/speculative.cpp:3715, the line at
:3749) after every request, the warm-up included, once for each
implementation of the server's initialised speculative context and not at all
when there is none. It is the one line that both names the type and exists only
when that type started. The runner records it per arm-run under
`server_log_facts` (`spec_stats_types`), with the other lines it needs: the
type's `adding speculative implementation '<type>'` line (printed before
draft-simple's vocabulary check, so not enough alone), `speculative decoding
context initialized` (which names no type), and the absence of `failed to
initialize speculative decoding context`.

The report never stops on a run it cannot judge: it prints "No verdicts: ..."
with the reasons, and exits 1.
"""
from __future__ import annotations

import bisect
import csv
import datetime as dt
import hashlib
import json
import math
import re
import statistics as st
import sys
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_report as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _h_builds():
    """bench/h_builds.py, or None in a copy of this file without it (the test kits
    and copies made before Phase H, which read no Phase H run)."""
    import importlib.util
    path = ROOT / "bench" / "h_builds.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("d_report_h_builds", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Phase H: an arm on a build other than the stock one carries `-<build>` after
# every other suffix (bench/retest_runner.py's BENCH_BIN_SUFFIX, outermost); the
# names come from bench/h_builds.py, never typed here. Without that file no
# suffix is known: a suffixed name then stays whole and is no registered arm.
_HB = _h_builds()
STOCK_BUILD = _HB.STOCK if _HB else None
BUILD_SUFFIXES = {f"-{b}": b for b in _HB.BUILDS if b != _HB.STOCK} if _HB else {}
# Phase N: every arm runs on one upstream build, named after `-<build>` as Phase H's are; bench/n_plan.py
# holds this name, the second model's suffix below and RUNS["n1"] to analysis/n_predictions.py's,
# which imports this module and so cannot be imported here
N_BUILD = "u4897f07"
if _HB:
    BUILD_SUFFIXES[f"-{N_BUILD}"] = N_BUILD
SPEC_START_LINE = "statistics <type>: #calls(b,g,a) = ... (common/speculative.cpp:3749)"
COMMIT = A.COMMIT
MIN_BLOCKS = 4
MAX_PROMPTS_OUT = 4
MIN_TOKENS = A.MIN_TOKENS
MAX_TOKENS = 512
CTX = 16384
ALPHA = 0.05
COLLAPSE = 0.01
TOST_BOUND = 0.02
P1_RANGE = (0.82, 0.91)      # analysis/d_predictions.py
P4_RANGE = (0.25, 0.60)


def round2(x: float) -> Decimal:
    """A point estimate rounded to two decimals, half up, as predictions 1 and 4
    are judged: 0.815 is 0.82 (Python's round gives 0.81 for that float)."""
    return Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def estimate_text(x: float) -> str:
    """The estimate the rounding reads, cut (not rounded) to six places, so it
    lies on the same side of every 0.xx5 boundary as the estimate: 0.8149996
    prints 0.814999 and rounds to 0.81, never "0.8150 (rounds to 0.81)"."""
    return str(Decimal(str(x)).quantize(Decimal("0.000001"), rounding=ROUND_DOWN))


def rounds_within(x: float, rng) -> bool:
    return Decimal(str(rng[0])) <= round2(x) <= Decimal(str(rng[1]))
DRAFT_NAME = "Qwen3.5-0.8B-Q8_0.gguf"
DRAFT_SHA256 = "49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30"
DRAFT_BYTES = 833590240
CRASH_GATE = ["bash", "bench/gpu_state.sh", "--expect"]
PORT = 18131
BASELINES = ("baseline", "baseline-b")
EXTRA = A.EXTRA
COMMON = A.COMMON


PMIN_FLAG = "--spec-draft-p-min"
# Phase E's truncated arms: p_min by the name's suffix, as argv and the log give it
E_PMIN = {"p30": ("0.3", 0.3), "p75": ("0.75", 0.75)}


def _mtpe(n):
    return ["--spec-draft-n-max", str(n), "--spec-draft-n-min", "1", "--spec-type", "draft-mtp"]


# The registered flags of each server, by base arm, as the runner writes them.
FLAGS = {
    "baseline": [], "baseline-b": [],
    **{f"spec-mtpe-n{n}": _mtpe(n) for n in (1, 2, 3, 4, 5, 7, 8)},
    # Phase E: the same depth with its own p_min, which takes the common
    # `--spec-draft-p-min 0`'s place in argv (`argv_of`)
    **{f"spec-mtpe-n{n}-{t}": _mtpe(n) + [PMIN_FLAG, v[0]] for n in (2, 4, 8) for t, v in E_PMIN.items()},
    "ngram-cache": ["--spec-type", "ngram-cache"],
    "ngram-mod-n24": ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", "64",
                      "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-match", "24"],
    "ngram-map-k4v-m8": ["--spec-type", "ngram-map-k4v", "--spec-ngram-map-k4v-size-n", "12",
                         "--spec-ngram-map-k4v-size-m", "8"],
    "spec-ext-n4": ["-md", "{DRAFT}", "-ngld", "99", "--spec-draft-n-max", "4",
                    "--spec-draft-n-min", "1", "--spec-type", "draft-simple"],
}
# What the server's log must show in effect, by base arm: the registered values.
# Other logged parameters (ngram-cache's draft length, min_hits) are described.
PARAMS = {
    **{f"spec-mtpe-n{n}": {"n_max": n, "n_min": 1, "p_min": 0} for n in (1, 2, 3, 4, 5, 7, 8)},
    **{f"spec-mtpe-n{n}-{t}": {"n_max": n, "n_min": 1, "p_min": v[1]} for n in (2, 4, 8) for t, v in E_PMIN.items()},
    "ngram-mod-n24": {"n_match": 24, "n_min": 48, "n_max": 64},
    "ngram-map-k4v-m8": {"size_key": 12, "size_value": 8},
    "spec-ext-n4": {"n_max": 4, "n_min": 1, "p_min": 0, "gpu_layers": 99},
    "ngram-cache": {},
}
# Phase F: an arm's server environment by the name's suffix, `-g0` the CUDA
# graphs off and `-r0` llama's graph reuse off; its flags and parameters are its
# base arm's. Every other arm's server has neither, nor the pilot's two debug
# variables (PREREGISTRATION.md, Phase F, "Rules").
F_ENV = {"g0": {"GGML_CUDA_DISABLE_GRAPHS": "1"}, "r0": {"LLAMA_GRAPH_REUSE_DISABLE": "1"}}
# The truncated arm is depth 2 at p_min 0.3, whose width stays between 2 and 3
F_TRUNC = "spec-mtpe-n2-p30"
F_G0 = ("baseline", "spec-mtpe-n1", "spec-mtpe-n2", F_TRUNC)
F_R0 = ("spec-mtpe-n2", F_TRUNC)
for _a, _s in [(a, "g0") for a in F_G0] + [(a, "r0") for a in F_R0]:
    FLAGS[f"{_a}-{_s}"] = FLAGS[_a]
    if _a in PARAMS:
        PARAMS[f"{_a}-{_s}"] = PARAMS[_a]

RUNS = {
    "d1": {"seed": 20261209, "think": "on", "hardcap": None, "level": 0.9917, "repeats": 8,
           "arms": ["baseline", "baseline-b", "spec-mtpe-n7", "spec-mtpe-n8", "ngram-cache",
                    "ngram-mod-n24", "ngram-map-k4v-m8", "spec-ext-n4"]},
    "d2": {"seed": 20261210, "think": "off", "hardcap": "-cap", "level": 0.9917, "repeats": 8,
           "arms": ["baseline", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n4", "baseline-cap",
                    "spec-mtpe-n1-cap", "spec-mtpe-n2-cap", "spec-mtpe-n4-cap"]},
    "d3": {"seed": 20261211, "think": "on", "hardcap": None, "level": 0.99375, "repeats": 8,
           "arms": ["baseline", "baseline-c4", "baseline-c8", "spec-mtpe-n2", "spec-mtpe-n2-c4",
                    "spec-mtpe-n2-c8", "spec-mtpe-n1", "spec-mtpe-n1-c8"]},
    # Phase E: one Williams square of ten arms over ten blocks
    "e1": {"seed": 20261213, "think": "on", "hardcap": None, "level": None, "repeats": 10,
           "arms": ["baseline", "baseline-b", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n2-p30",
                    "spec-mtpe-n4-p30", "spec-mtpe-n8-p30", "spec-mtpe-n2-p75", "spec-mtpe-n4-p75",
                    "spec-mtpe-n8-p75"]},
    # Phase F: one Williams square of ten arms over ten blocks
    "f1": {"seed": 20261214, "think": "on", "hardcap": None, "level": None, "repeats": 10,
           "arms": ["baseline", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n2-p30", "baseline-g0",
                    "spec-mtpe-n1-g0", "spec-mtpe-n2-g0", "spec-mtpe-n2-p30-g0", "spec-mtpe-n2-r0",
                    "spec-mtpe-n2-p30-r0"]},
    # Phase H: one Williams square of six arms over six blocks, three on each build;
    # read by analysis/h_report.py, which this report refuses to stand in for (`load`)
    "h1": {"seed": 20261216, "think": "on", "hardcap": None, "level": None, "repeats": 6,
           "arms": ["baseline", "spec-mtpe-n1", "spec-mtpe-n2", "baseline-pr33778", "spec-mtpe-n1-pr33778",
                    "spec-mtpe-n2-pr33778"]},
    # Phase I as its revision of 2026-12-12 registers it: one 6 x 6 Williams square on the
    # #33778 build and the new model file, the last arm the depth-2 server with its requests
    # not streamed; read by analysis/i_report.py
    "i1": {"seed": 20261222, "think": "on", "hardcap": None, "level": None, "repeats": 6,
           "arms": ["baseline-pr33778-mtp1207", "spec-mtpe-n1-pr33778-mtp1207", "spec-mtpe-n2-pr33778-mtp1207",
                    "spec-mtpe-n3-pr33778-mtp1207", "spec-mtpe-n4-pr33778-mtp1207",
                    "spec-mtpe-n2-pr33778-mtp1207-nostream"]},
    # Phase M: one 10 x 10 Williams square on the #33778 build, the arms ending with
    # -mtp1207 on the new model file; read by analysis/m_report.py
    "m1": {"seed": 20261220, "think": "on", "hardcap": None, "level": None, "repeats": 10,
           "arms": ["baseline-pr33778", "spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778", "spec-mtpe-n3-pr33778",
                    "baseline-pr33778-mtp1207", "spec-mtpe-n1-pr33778-mtp1207", "spec-mtpe-n2-pr33778-mtp1207",
                    "spec-mtpe-n3-pr33778-mtp1207", "spec-mtpe-n4-pr33778-mtp1207",
                    "spec-mtpe-n5-pr33778-mtp1207"]},
    # Phase J: one 6 x 6 Williams square on the #33778 build at long context, the old file at
    # depth 1 (`spec-mtpe-n1-pr33778`) against the new file at depths 1 to 3, the last arm the
    # new file's depth-2 server with its requests not streamed; read by analysis/j_report.py
    "j1": {"seed": 20261223, "think": "on", "hardcap": None, "level": None, "repeats": 6,
           "arms": ["baseline-pr33778-mtp1207", "spec-mtpe-n1-pr33778", "spec-mtpe-n1-pr33778-mtp1207",
                    "spec-mtpe-n2-pr33778-mtp1207", "spec-mtpe-n3-pr33778-mtp1207",
                    "spec-mtpe-n2-pr33778-mtp1207-nostream"]},
    # Phase K: the new file's four arms at five power limits, one 4 x 4 Williams square at
    # each, 20 blocks of one limit each (analysis/k2_predictions.py's schedule, which
    # bench/k_plan.py holds to these); read by analysis/k_report.py
    "k1": {"seed": 20261224, "think": "on", "hardcap": None, "level": None, "repeats": 20,
           "arms": ["baseline-pr33778-mtp1207", "spec-mtpe-n1-pr33778-mtp1207", "spec-mtpe-n2-pr33778-mtp1207",
                    "spec-mtpe-n3-pr33778-mtp1207"]},
    # Phase N: one 6 x 6 Williams square on the upstream build, three arms on Qwen3.6's file and
    # three on Qwen4's; read by analysis/n_report.py, held to analysis/n_predictions.py by bench/n_plan.py
    "n1": {"seed": 20261225, "think": "on", "hardcap": None, "level": None, "repeats": 6,
           "arms": ["baseline-u4897f07-qwen36", "spec-mtpe-n2-u4897f07-qwen36", "spec-mtpe-n3-u4897f07-qwen36",
                    "baseline-u4897f07-mtp1207", "spec-mtpe-n2-u4897f07-mtp1207",
                    "spec-mtpe-n3-u4897f07-mtp1207"]},
}
# the runs another report reads: their seed is registered here, their reading is not
READ_ELSEWHERE = {"h1": "analysis/h_report.py", "i1": "analysis/i_report.py"}
READ_ELSEWHERE["m1"] = "analysis/m_report.py"
READ_ELSEWHERE["j1"] = "analysis/j_report.py"
READ_ELSEWHERE["k1"] = "analysis/k_report.py"
READ_ELSEWHERE["n1"] = "analysis/n_report.py"
# the registered levels are rounded in the text; the exact ones are Bonferroni
# over the run's comparisons: six in D1, six in D2, eight in D3
N_COMPARISONS = {"d1": 6, "d2": 6, "d3": 8}
# Phase E's three families, each Bonferroni within it (PREREGISTRATION.md, Phase E):
# (a) the six truncated arms against depth 1 without truncation, shown faster
#     when the lower bound is above 1.02;
# (b) truncation at depth 2, faster, slower or not shown either way;
# (c) the depth cap under truncation, depth 8 against depth 4 at each p_min,
#     within +/-2 % when the 95 % interval is inside 0.98 to 1.02
E_REF = "spec-mtpe-n1"
E_TRUNCATED = [a for a in RUNS["e1"]["arms"] if re.fullmatch(r"spec-mtpe-n\d+-p\d+", a)]
E_FAM_A = [(a, E_REF) for a in E_TRUNCATED]
E_FAM_B = [("spec-mtpe-n2-p30", "spec-mtpe-n2"), ("spec-mtpe-n2-p75", "spec-mtpe-n2")]
E_FAM_C = [("spec-mtpe-n8-p30", "spec-mtpe-n4-p30"), ("spec-mtpe-n8-p75", "spec-mtpe-n4-p75")]
E_LEVEL_A = 1 - ALPHA / len(E_FAM_A)      # 99.17 %
E_LEVEL_B = 1 - ALPHA / len(E_FAM_B)      # 97.5 %
E_LEVEL_C = 0.95                          # two one-sided tests at 2.5 % each
E_SHOWN_FASTER = math.log(1.02)           # Phase A's margin for keeping depth 1
E_WITHIN = 0.02
E_MIN_PER_STEP = 0.05                     # a truncated arm-run drafting less is a collapse
E_P4_RANGE = {0.3: (0.98, 1.01), 0.75: (0.99, 1.01)}   # prediction 4's rounded point estimates
# Phase F's two contrasts in ms a step, one family, Bonferroni over the two
# (PREREGISTRATION.md, Phase F, "Analysis"). z_G: half of spec-mtpe-n2-p30's
# excess over the line through spec-mtpe-n1 and spec-mtpe-n2, less
# spec-mtpe-n2-p30-g0's over the line through their -g0 arms. z_R:
# spec-mtpe-n2-r0's rest less spec-mtpe-n2's, less half of c for the block, c
# being spec-mtpe-n2-p30's excess summed over the block's cells, each request's
# times its steps, over its rebuilt steps over the same requests: four arms,
# since c needs spec-mtpe-n2-p30 and spec-mtpe-n1's line.
F_CONTRASTS = {"z_G": ("spec-mtpe-n1", "spec-mtpe-n2", F_TRUNC,
                       "spec-mtpe-n1-g0", "spec-mtpe-n2-g0", f"{F_TRUNC}-g0"),
               "z_R": ("spec-mtpe-n2", "spec-mtpe-n2-r0", F_TRUNC, "spec-mtpe-n1")}
F_LEVEL = 1 - ALPHA / len(F_CONTRASTS)    # 97.5 %
F_MIN_SPREAD = 0.5                        # the two untruncated requests' widths differ by at least this
F_P1_EXCESS = 0.5                         # prediction 1: spec-mtpe-n2-p30-g0's excess at most this, ms
F_P2_INCREASE = 1.5                       # prediction 2: spec-mtpe-n2-r0's rest over spec-mtpe-n2's at most this
F_P3_RATIO = 0.70                         # prediction 3: spec-mtpe-n2-g0 at no less than this of spec-mtpe-n2
# the reading, by (z_G, z_R); any other pair is not decided
F_READING = {
    ("above 0", "below 0"): "the backend's handling of a changed graph (the eager step, the capture, the "
                            "update) carries most of the excess",
    ("below 0", "above 0"): "llama's rebuild of the graph carries most of it",
    ("above 0", "above 0"): "neither the backend's handling of a changed graph nor llama's rebuild carries most "
                            "of it; how much the comparison carries is in the split described below",
    ("below 0", "below 0"): "the model these readings rest on does not hold; not decided",
}
SEED_RUN = {v["seed"]: k for k, v in RUNS.items()}

# The registration's table: condition, qwen3.6's column "shown slower there?"
# verbatim, the run, the arms that answer it, and the arms whose direction is
# set beside qwen3.6's. That is every arm where qwen3.6 showed the condition
# slower, and for requests in flight MTP depth 2 at eight only, where it showed
# its loss; elsewhere the result is reported without a comparison.
CONDITIONS = [
    ("`ngram-cache`", "yes", "d1", ["ngram-cache"], ["ngram-cache"]),
    ("`ngram-mod`, lookup 24, drafts 48 to 64", "yes", "d1", ["ngram-mod-n24"], ["ngram-mod-n24"]),
    ("`ngram-map-k4v`, drafts of 8", "no", "d1", ["ngram-map-k4v-m8"], []),
    ("external draft model (Qwen3.5-0.8B, Q4_K_M, BOS override)", "yes", "d1", ["spec-ext-n4"], ["spec-ext-n4"]),
    ("MTP depth 8, thinking on", "yes, once", "d1", ["spec-mtpe-n8"], ["spec-mtpe-n8"]),
    ("MTP depth 4, thinking off", "not after matching length", "d2",
     ["spec-mtpe-n4", "spec-mtpe-n4-cap"], []),
    ("MTP depth 2 with requests in flight", "at 8 only, in two of three repeats", "d3",
     ["spec-mtpe-n2", "spec-mtpe-n2-c4", "spec-mtpe-n2-c8", "spec-mtpe-n1-c8"],
     ["spec-mtpe-n2-c8"]),
]
D3_RATIOS = [("spec-mtpe-n2", "baseline"), ("spec-mtpe-n2-c4", "baseline-c4"),
             ("spec-mtpe-n2-c8", "baseline-c8"), ("spec-mtpe-n1", "baseline"),
             ("spec-mtpe-n1-c8", "baseline-c8")]
D3_INTERACTIONS = [("spec-mtpe-n2-c4", "spec-mtpe-n2"), ("spec-mtpe-n2-c8", "spec-mtpe-n2"),
                   ("spec-mtpe-n1-c8", "spec-mtpe-n1")]


def pct(level: float) -> str:
    """A level as the text gives it: 99.375, 99.167."""
    return f"{100 * level:.3f}".rstrip("0").rstrip(".")


# ---- names -----------------------------------------------------------------------
# Phase I: an arm whose requests are not streamed carries `-nostream` after every
# other suffix (bench/retest_runner.py's BENCH_NOSTREAM_SUFFIX, outermost); its
# server is its name's without it
NOSTREAM_SUFFIX = "-nostream"


def split_stream(arm: str) -> tuple[str, bool]:
    """(the name without Phase I's `-nostream`, whether its requests are streamed in
    Phase I): every other name keeps its whole self."""
    if arm.endswith(NOSTREAM_SUFFIX) and len(arm) > len(NOSTREAM_SUFFIX):
        return arm[:-len(NOSTREAM_SUFFIX)], False
    return arm, True


# Phase M: an arm on the new model file carries `-mtp1207` after every other suffix
# (bench/retest_runner.py's BENCH_MODEL_SUFFIX, outermost but for Phase I's -nostream);
# its server is its name's without it, with `-m` naming the new file
MODEL_SUFFIX = "-mtp1207"


def split_model(arm: str) -> tuple[str, bool]:
    """(the name without Phase M's `-mtp1207`, whether it loads the new model file):
    every other name keeps its whole self."""
    if arm.endswith(MODEL_SUFFIX) and len(arm) > len(MODEL_SUFFIX):
        return arm[:-len(MODEL_SUFFIX)], True
    return arm, False


# Phase N: an arm on Qwen3.6's file carries `-qwen36` where Phase M's carry `-mtp1207`; its server is
# its `-mtp1207` counterpart's without MODEL2_DROP, the placement of a tensor Qwen3.6 does not have,
# with `-m` naming the manifest's `alt_target2`
MODEL2_SUFFIX = "-qwen36"
MODEL2_DROP = ["-ot", "per_layer_token_embd=CPU"]


def loads_model2(arm: str) -> bool:
    """Whether an arm's server loads Phase N's second model, Qwen3.6's file."""
    arm = split_stream(arm)[0]
    return arm.endswith(MODEL2_SUFFIX) and len(arm) > len(MODEL2_SUFFIX)


def loads_new_file(arm: str) -> bool:
    """Whether an arm's server loads the new model file: `-mtp1207` read after Phase I's
    `-nostream`, the outermost suffix, is taken off."""
    return split_model(split_stream(arm)[0])[1]


def split_build(arm: str) -> tuple[str, str]:
    """(the name without Phase H's build suffix, the build it runs on): `-pr33778`
    is stripped and names its build; any other name runs on the stock build.
    Phase I's `-nostream` and Phase M's `-mtp1207`, outside it, are stripped first,
    `-nostream` the outermost (Phase I's revision: `spec-mtpe-n2-pr33778-mtp1207-nostream`)."""
    arm = split_stream(arm)[0]
    if loads_model2(arm):
        arm = arm[:-len(MODEL2_SUFFIX)]
    arm = split_model(arm)[0]
    for sfx, b in BUILD_SUFFIXES.items():
        if arm.endswith(sfx) and len(arm) > len(sfx):
            return arm[:-len(sfx)], b
    return arm, STOCK_BUILD


def build_of(arm: str) -> str:
    """The build an arm runs on (Phase H), the stock one for every arm before it."""
    return split_build(arm)[1]


def parse(arm: str):
    """(base, hard-capped, requests in flight) for a registered arm name; Phase H's
    build suffix is stripped first, and `build_of` gives the build."""
    arm = split_build(arm)[0]
    m = re.fullmatch(r"(.+?)(-cap)?(?:-c([48]))?", arm)
    base, cap, n = m.group(1), bool(m.group(2)), int(m.group(3) or 1)
    return base, cap, n


def split_env(base: str):
    """(the arm whose flags it runs, Phase F's environment suffix 'g0' or 'r0' or None)."""
    m = re.fullmatch(r"(.+)-(g0|r0)", base)
    return (m.group(1), m.group(2)) if m else (base, None)


def stem(arm: str) -> str:
    """The base arm without Phase F's environment suffix."""
    return split_env(parse(arm)[0])[0]


def env_of(arm: str) -> dict:
    """The environment Phase F registers for this arm's server: its suffix's, else none."""
    s = split_env(parse(arm)[0])[1]
    return dict(F_ENV[s]) if s else {}


def is_baseline(arm: str) -> bool:
    return stem(arm) in BASELINES


def is_mtp(arm: str) -> bool:
    return parse(arm)[0].startswith("spec-mtpe-")


def depth(arm: str) -> int:
    return int(re.fullmatch(r"spec-mtpe-n(\d+)(?:-p\d+)?", stem(arm)).group(1))


def is_truncated(arm: str) -> bool:
    """Phase E's truncated arms, p_min 0.3 or 0.75, and Phase F's with either environment."""
    return re.fullmatch(r"spec-mtpe-n\d+-p(30|75)", stem(arm)) is not None


def steps_of(rows) -> int:
    """Target forward passes after the first token, n - 1 - accepted per request
    (Phase E, "Steps"): the server's accept calls leave out steps without a draft."""
    return sum(r["predicted_n"] - 1 - (r.get("draft_n_accepted") or 0) for r in rows)


def reference(run: str, arm: str) -> list[str]:
    """The no-speculation arms an arm is compared with in its block."""
    if run in ("d1", "e1"):
        return list(BASELINES)
    if run == "f1":
        # every arm against `baseline`; the -g0 arms against `baseline-g0` too,
        # described apart (`read_f1`)
        return ["baseline"]
    _, cap, n = parse(arm)
    if run == "d2":
        return ["baseline-cap" if cap else "baseline"]
    return ["baseline" if n == 1 else f"baseline-c{n}"]


def flags_of(arm: str) -> list[str]:
    return FLAGS[parse(arm)[0]]


def argv_of(man: dict, arm: str) -> list[str]:
    """The server's whole argv as the runner builds it for the registered run."""
    _, _, n = parse(arm)
    slots = ["--parallel", str(n), "-cb"] if n > 1 else ["--parallel", "1"]
    common = list(COMMON)
    common[common.index("-c") + 1] = str(CTX * n)
    flags = [x.replace("{DRAFT}", str(man.get("draft"))) for x in flags_of(arm)]
    if PMIN_FLAG in flags:
        # an arm's own p_min takes the common flag's place: the flag once, its value
        i = flags.index(PMIN_FLAG)
        common[common.index(PMIN_FLAG) + 1] = flags[i + 1]
        flags = flags[:i] + flags[i + 2:]
    # Phase H's manifests keep one binary per build (`server_bin` by build); every
    # earlier one a single path
    sb = man.get("server_bin")
    if isinstance(sb, dict):
        sb = sb.get(build_of(arm))
    # Phase M: an arm ending with -mtp1207 loads the manifest's second file; Phase I's
    # -nostream, outside it, is stripped first
    model = man.get("alt_target") if loads_new_file(arm) else man.get("target")
    if loads_model2(arm):
        # Phase N: Qwen3.6's file, and its counterpart's argv without the one flag and its value
        model = man.get("alt_target2")
        i = next(i for i in range(len(common) - 1) if common[i:i + 2] == MODEL2_DROP)
        del common[i:i + 2]
    return (["taskset", "-c", "0-7", sb, "-m", model,
             "--host", "127.0.0.1", "--port", str(PORT), "-t", "8", "-tb", "8"]
            + slots + common + flags)


def read_text(p: Path):
    """A file's text, undecodable bytes replaced, or None when it cannot be read."""
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def registered_target() -> dict:
    """{split file name: (bytes, sha256)} from the registration's host section."""
    text = read_text(ROOT / "PREREGISTRATION.md") or ""
    stem = A.TARGET_NAME.replace("-00001-of-00002.gguf", "")
    out = {}
    for part, size, sha in re.findall(r"^\s*- `(-\d{5}-of-\d{5}\.gguf)` ([\d,]+) bytes, `([0-9a-f]{64})`",
                                      text, re.M):
        out[stem + part] = (int(size.replace(",", "")), sha)
    return out


def manifest_problems(man: dict, where: str, run: str, arms: list[str]) -> list[str]:
    """Every field of a manifest that differs from the registered run."""
    R = RUNS[run]
    want = dict(A.MANIFEST)
    want.update({
        "think": R["think"], "hardcap_suffix": R["hardcap"],
        "hardcap_arms": sorted(a for a in arms if parse(a)[1]),
        "arms": {a: flags_of(a) for a in arms},
        "arm_concurrency": {a: parse(a)[2] for a in arms},
        "arm_ctx": {a: str(CTX * parse(a)[2]) for a in arms},
        "load_pilot": False, "crash_gate": CRASH_GATE, "port": PORT,
        # Phase F: the -g0 and -r0 arms' servers' environment; none in other runs
        "arm_env": {a: env_of(a) for a in arms if env_of(a)},
    })
    if run == "f1":
        want["graph_debug"] = False
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}"
           for k, v in want.items() if man.get(k) != v]
    if Path(man.get("target") or "").name != A.TARGET_NAME:
        out.append(f"{where} target is {man.get('target')!r}")
    reg = registered_target()
    got = {Path(x.get("path") or "").name: x.get("sha256") for x in man.get("target_files") or []}
    if not reg or got != {k: v[1] for k, v in reg.items()}:
        out.append(f"{where} target files hash to {got}, the registration {({k: v[1] for k, v in reg.items()})}")
    if any(parse(a)[0] == "spec-ext-n4" for a in arms):
        if Path(man.get("draft") or "").name != DRAFT_NAME:
            out.append(f"{where} drafter is {man.get('draft')!r}, not {DRAFT_NAME}")
        if man.get("draft_sha256") != DRAFT_SHA256:
            out.append(f"{where} drafter sha256 is {man.get('draft_sha256')!r}, the registration {DRAFT_SHA256}")
        if man.get("draft_bytes") != DRAFT_BYTES:
            out.append(f"{where} drafter is {man.get('draft_bytes')!r} bytes, the registration {DRAFT_BYTES}")
    return out


# ---- one arm-run -------------------------------------------------------------------
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def mapped_sig(res: dict):
    """{path: sha256} of what the server mapped, or the error the runner recorded."""
    m = res.get("server_mapped")
    if not isinstance(m, dict) or "error" in m:
        return {"error": (m or {}).get("error") if isinstance(m, dict) else "not recorded"}
    return {p: (e.get("sha256") or e.get("error")) for p, e in m.items() if isinstance(e, dict)}


def armrun(res, man, run: str, lib0, mapped0=None):
    """(counted, why not, failure kind) for one arm-run record.

    The failure kind is 'crash', 'collapse' or None. Only a crash counts
    against an arm (the crash rule); a collapse is an arm-run that does not
    count and is run again, and like a crash it is no common cause. In D3 a
    collapse is no failure: the arm-run counts and is reported. `mapped0` is
    what the run's first arm-run mapped; a server that mapped other shared
    objects (a library swapped, or a different CUDA runtime on its path) does
    not count.
    """
    if res is None:
        return False, "no file", None
    arm = str(res.get("arm"))
    rows = res.get("rows") or []
    if isinstance(res.get("crashed"), list):
        # only a runner under BENCH_RESUME=on (Phase G) writes a list, and this
        # report reads Phases D, E and F; analysis/g_report.py reads that list
        return False, "its crashes are a list, which only BENCH_RESUME=on writes", "crash"
    if res.get("crashed"):
        c = res["crashed"]
        return False, f"crashed at {c.get('tag')}: {c.get('error')}", "crash"
    ident = res.get("server_identity") or {}
    if (ident.get("commit") or "")[:9] != COMMIT:
        return False, f"server log names commit {ident.get('commit')!r}", None
    if Path(ident.get("model_path") or "").name != Path(man.get("target") or "?").name:
        return False, f"server loaded {ident.get('model_path')!r}", None
    if lib0 is not None and res.get("server_lib_sha256") != lib0:
        return False, "its shared libraries differ from those hashed when the run started", None
    if mapped0 is not None and mapped_sig(res) != mapped0:
        return False, "its server mapped other shared objects than the run's first arm-run", None
    argv = res.get("argv") or []
    if run == "f1" and not (argv.count("-lv") == 1 and argv[argv.index("-lv") + 1:argv.index("-lv") + 2] == ["4"]):
        # Phase F: its own rule, before the whole argv's, since its pilot ran at -lv 5
        return False, "its argv does not have -lv 4", None
    if argv != argv_of(man, arm):
        return False, "its argv differs from the registration", None
    if run == "f1":
        # Phase F: the environment its arm sets and no other llama.cpp or ggml variable
        env = res.get("server_env")
        got = ({k: v for k, v in env.items() if k.startswith(F_ENV_PREFIXES)}
               if isinstance(env, dict) and "error" not in env else env)
        if got != env_of(arm):
            return False, (f"its server's environment shows {got!r}, not the registered "
                           f"{env_of(arm)!r}"), None
    if res.get("cpus_allowed") not in ("0-7", "0,1,2,3,4,5,6,7"):
        return False, f"server ran on vCPUs {res.get('cpus_allowed')}", None
    if len(rows) != man.get("n_prompts", 40):
        return False, f"{len(rows)} of {man.get('n_prompts')} prompts answered", None
    if any(not ((r.get("predicted_n") or 0) > 0 and (r.get("predicted_ms") or 0) > 0) for r in rows):
        return False, "a request with no tokens or no decode time", None
    if any(not isinstance(r.get("t_start"), (int, float)) or not isinstance(r.get("t_end"), (int, float))
           for r in rows):
        return False, "a request without its start and end times", None
    facts = res.get("server_log_facts")
    if not isinstance(facts, dict):
        return False, "no facts read from its server log", None
    base, cap, n = parse(arm)
    if (facts.get("n_slots"), facts.get("n_ctx_slot")) != (n, CTX):
        return False, (f"its log shows n_slots {facts.get('n_slots')} and n_ctx_slot "
                       f"{facts.get('n_ctx_slot')}, not {n} and {CTX}"), None
    if n > 1 and (res.get("max_client_requests_in_flight") or 0) < n:
        return False, f"at most {res.get('max_client_requests_in_flight')} requests in flight, not {n}", None
    drafted = sum(r.get("draft_n") or 0 for r in rows)
    accepted = sum(r.get("draft_n_accepted") or 0 for r in rows)
    if stem(arm) in BASELINES:
        if drafted or facts.get("spec_lines"):
            return False, f"a baseline that drafted {drafted} tokens or logged speculation", None
    else:
        spec_type = flags_of(arm)[flags_of(arm).index("--spec-type") + 1]
        if not (facts.get("spec_started") and facts.get("spec_stats_types") == [spec_type]):
            return False, (f"its log does not show {spec_type!r} starting (statistics lines for "
                           f"{facts.get('spec_stats_types')}, error {facts.get('spec_init_error')!r})"), None
        got = facts.get("spec_params") or {}
        # Phase E and F: every speculative arm-run's log shows draft backend sampling on
        want = {**PARAMS[base], **({"backend_sampling": 1} if run in ("e1", "f1") else {})}
        bad = {k: got.get(k) for k, v in want.items() if _num(got.get(k)) != v}
        if bad:
            return False, f"its log shows parameters {bad}, not the registered {want}", None
    if run == "f1":
        why = f_log_problem(res, arm)
        if why:
            return False, why, None
    if cap and any(r.get("predicted_n") != MAX_TOKENS for r in rows):
        return False, f"an ignore_eos request that did not generate {MAX_TOKENS} tokens", None
    # Phase E: a truncated arm-run that drafted fewer than 0.05 tokens per step is
    # handled as one whose acceptance collapsed
    if is_truncated(arm) and run != "d3" and drafted < E_MIN_PER_STEP * steps_of(rows):
        return False, (f"drafted {drafted} tokens over {steps_of(rows)} steps, fewer than "
                       f"{E_MIN_PER_STEP} a step"), "collapse"
    if is_mtp(arm) and run != "d3" and (drafted == 0 or accepted / drafted < COLLAPSE):
        return False, f"acceptance collapsed, {accepted}/{drafted}", "collapse"
    return True, "", None


# Phase F: the target context's count of decodes whose llama graph was reused,
# printed after every request, warm-up first (tools/server/server-context.cpp:806-808)
REUSED = re.compile(r"print_timing: id\s+\d+ \| task\s+-?\d+ \|\s+graphs reused =\s+(\d+)")
# llama's warning when its graph reuse is off (src/llama-context.cpp:381)
F_REUSE_DISABLED = "graph reuse disabled"
# the variables llama.cpp and ggml read, as the runner records them (`_runtime_env`)
F_ENV_PREFIXES = ("GGML_", "LLAMA_")


def f_log_problem(res: dict, arm: str):
    """Why a Phase F arm-run's log does not let it count, or None (PREREGISTRATION.md,
    Phase F, "Rules"): a -r0 arm-run's log shows `graph reuse disabled` and
    `graphs reused = 0` after every request, the warm-up's included; every other
    arm-run's, a count above 0 after its last request. Either way the lines pair
    with the requests, one after each."""
    text = read_text(Path(res.get("_dir", ".")) / str(res.get("server_log") or ""))
    if text is None:
        return "its server log cannot be read"
    v = [int(x) for x in REUSED.findall(text)]
    n = len(res.get("rows") or []) + parse(arm)[2]
    if len(v) != n:
        return f"its log has {len(v)} `graphs reused` lines, not one after each of its {n} requests"
    if split_env(parse(arm)[0])[1] == "r0":
        if F_REUSE_DISABLED not in text:
            return "its log does not show `graph reuse disabled`"
        if any(v):
            return f"its log shows `graphs reused` above 0 after a request ({max(v)})"
    elif not v[-1] > 0:
        return f"its log shows `graphs reused = {v[-1]}` after its last request, not above 0"
    return None


ATTEMPTS = (("first", "sq1"), ("retry", "retry"), ("retry2", "retry2"))


def attempt_dir(run_dir: Path, attempt: str, arm: str, rep: int) -> Path:
    return run_dir / "sq1" if attempt == "first" else run_dir / f"{dict(ATTEMPTS)[attempt]}_{arm}_rep{rep}"


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def kernel_xids(run_dir: Path):
    """Every Xid line as (time, pid, code, line), or None if the kernel log was
    not read (a_report.kernel_xids, reading undecodable bytes as replaced)."""
    txt = read_text(run_dir / "kernel.log")
    if txt is None:
        return None
    if "-- No entries --" not in txt and not re.search(r"^\d{4}-\d\d-\d\dT", txt, re.M):
        return None
    out = []
    for line in txt.splitlines():
        code = re.search(r"Xid \(PCI:[^)]*\): (\d+),", line)
        if "Xid" in line and not code:
            out.append((None, None, None, line))
        elif code:
            m = re.search(r"pid=(\d+)", line)
            try:
                t = dt.datetime.fromisoformat(line.split()[0]).timestamp()
            except (ValueError, IndexError):
                t = None
            out.append((t, int(m.group(1)) if m else None, int(code.group(1)), line))
    return out


def tz_of(run_dir: Path):
    env = read_text(run_dir / "env.txt") or ""
    m = re.search(r"^date: \S+([+-]\d\d:\d\d)$", env, re.M)
    return dt.datetime.strptime(m.group(1).replace(":", ""), "%z").tzinfo if m else None


def execution_order(run_dir: Path, man: dict) -> list[tuple[int, str, str]]:
    """Every attempt in the order it ran: the square's rows, then the retries by
    their manifests' creation time (each retry is its own run, one after another)."""
    order = [(rep, arm, "first") for rep, row in enumerate(man.get("schedule") or []) for arm in row]
    later = []
    for d in run_dir.iterdir() if run_dir.is_dir() else []:
        m = re.fullmatch(r"(retry2?)_(.+)_rep(\d+)", d.name)
        if not (m and d.is_dir()):
            continue
        created = (read_json(d / "manifest.json") or {}).get("created") or ""
        try:
            when = dt.datetime.strptime(created, "%Y-%m-%dT%H:%M:%S%z").timestamp()
        except ValueError:
            when = float("inf")
        later.append((when, d.name, (int(m.group(3)), m.group(2), m.group(1))))
    return order + [x[2] for x in sorted(later)]


def load(run_dir: Path):
    """Everything the reading needs, or (None, problems) when the run cannot be read."""
    problems, notes = [], []
    d = run_dir / "sq1"
    man = read_json(d / "manifest.json")
    if not isinstance(man, dict):
        return None, [f"{d}/manifest.json is missing or not JSON"]
    run = SEED_RUN.get(man.get("schedule_seed"))
    if run is None:
        return None, [f"the manifest's schedule seed {man.get('schedule_seed')!r} is not a "
                      f"registered Phase D run"]
    if run in READ_ELSEWHERE:
        return None, [f"the manifest's schedule seed is {run}'s, which {READ_ELSEWHERE[run]} reads"]
    arms = RUNS[run]["arms"]
    if man.get("load_pilot"):
        problems.append("the manifest is a load pilot's")
    problems += manifest_problems(man, "sq1", run, arms)
    problems += [f"sq1 manifest {k} is {man.get(k)!r}, the registration {v!r}"
                 for k, v in (("order_mode", "williams"), ("repeats", RUNS[run]["repeats"])) if man.get(k) != v]
    runner = ROOT / "bench" / "retest_runner.py"
    if man.get("runner_sha256") != hashlib.sha256(runner.read_bytes()).hexdigest():
        notes.append("the runner that ran is not byte-identical to bench/retest_runner.py in this tree")

    def markers(dd: Path, name: str):
        if (dd / "RUN_FAILED.json").exists():
            for p in (read_json(dd / "RUN_FAILED.json") or {}).get("problems", []):
                notes.append(f"{name} RUN_FAILED: {p}")
                if "model file changed" in p:
                    problems.append(f"{name}: {p}")
        elif not (dd / "RUN_COMPLETE.json").exists():
            problems.append(f"{name} has neither RUN_COMPLETE.json nor RUN_FAILED.json")
    markers(d, "sq1")
    lib0 = man.get("server_lib_sha256")
    if not lib0:
        problems.append("the manifest holds no library hashes to compare arm-runs with")
    raw = {}
    nrep = RUNS[run]["repeats"]
    for rep in range(nrep):
        for arm in arms:
            for attempt, _ in ATTEMPTS:
                ad = attempt_dir(run_dir, attempt, arm, rep)
                f = ad / (f"{arm}__rep{rep}.json" if attempt == "first" else f"{arm}__rep0.json")
                if attempt != "first" and not ad.exists():
                    continue
                res = read_json(f) if f.exists() else None
                if res is not None:
                    res["_dir"] = str(ad)
                if attempt != "first":
                    rman = read_json(ad / "manifest.json") or {}
                    rp = manifest_problems(rman, ad.name, run, [arm])
                    rp += [f"{ad.name} manifest {k} is {rman.get(k)!r}, the registration {v!r}"
                           for k, v in (("order_mode", "cyclic"), ("repeats", 1)) if rman.get(k) != v]
                    if rman.get("server_lib_sha256") != lib0:
                        rp.append(f"{ad.name} hashed other libraries when it started")
                    if (rman.get("target_sha256"), rman.get("target_files")) != \
                            (man.get("target_sha256"), man.get("target_files")):
                        rp.append(f"{ad.name} hashed another target than sq1 did")
                    problems += rp
                    markers(ad, ad.name)
                raw[(rep, arm, attempt)] = res
    order = execution_order(run_dir, man)
    # what the run's first arm-run mapped, the reference for every server after it
    mapped0 = next((mapped_sig(raw[k]) for k in order if raw.get(k)
                    and "error" not in mapped_sig(raw[k])), None)
    if mapped0 is None:
        problems.append("no arm-run records what its server mapped, so the libraries in use are unchecked")
    xids = kernel_xids(run_dir)
    if xids is None:
        notes.append("kernel.log is missing or unreadable: Xid lines were not checked")
        # any crashed arm-run, a baseline's too: a baseline's Xid 109 decides
        # whether the other arms' Xid 109s count
        if any(r and r.get("crashed") for r in raw.values()):
            problems.append("an arm-run crashed and the kernel log could not be read, so "
                            "whether a crash was an Xid 109 against its server cannot be told")
    cells, attempts_of, collapsed, counted_as = {}, {}, [], {}
    for rep in range(nrep):
        for arm in arms:
            for attempt, _ in ATTEMPTS:
                if (rep, arm, attempt) not in raw:
                    continue
                res = raw[(rep, arm, attempt)]
                ok, why, kind = armrun(res, man, run, lib0, mapped0)
                # an Xid 109 against this arm-run's server, whether or not it crashed:
                # a baseline's excuses the other arms' (the registration's "has one")
                host = bool(xids and res and res.get("server_pid")
                            and any(p == res["server_pid"] and c == 109 for _, p, c, _ in xids))
                attempts_of.setdefault((rep, arm), []).append(
                    {"attempt": attempt, "ok": ok, "why": why, "kind": kind, "host": host})
                if not ok:
                    notes.append(f"not counted: rep{rep} {arm} ({attempt}): {why}"
                                 + (" [Xid 109 against its server]" if host else ""))
                elif (rep, arm) not in cells:
                    cells[(rep, arm)] = res
                    counted_as[(rep, arm)] = attempt
                    if run == "d3" and is_mtp(arm):
                        rows = res["rows"]
                        dn = sum(r.get("draft_n") or 0 for r in rows)
                        da = sum(r.get("draft_n_accepted") or 0 for r in rows)
                        if dn == 0 or da / dn < COLLAPSE:
                            collapsed.append(f"rep{rep} {arm}: acceptance {da}/{dn}, counted (D3)")
    return {"man": man, "run": run, "arms": arms, "cells": cells, "attempts": attempts_of,
            "notes": notes, "problems": problems, "xids": xids, "collapsed": collapsed,
            "order": order, "counted_as": counted_as, "repeats": nrep}, problems


def common_reason(data: dict):
    """(reason, count) when one reason not to count, other than a crash or a
    collapse, holds for half the square's first arm-runs or more, baselines
    among them, else None.

    Baselines among them means every baseline arm of the run has a first
    arm-run with that reason. A reason the baselines do not share belongs to
    the arms that have it (D1's speculative types not starting, D2's ignore_eos
    arms short of 512 tokens) and is retried cell by cell. One the baselines
    share (an argv the driver builds wrongly, a library swapped) belongs to the
    run, and a retry would only repeat it; bench/run_d.sh stops and writes it to
    the run's directory.
    """
    why: dict = {}
    for (rep, arm), att in data["attempts"].items():
        first = next((a for a in att if a["attempt"] == "first"), None)
        if first and not first["ok"] and first["kind"] is None and first["why"] != "no file":
            k = re.sub(r"\d+|'[^']*'|\{[^}]*\}|\[[^\]]*\]", "#", first["why"])
            why.setdefault(k, []).append(arm)
    total = data["repeats"] * len(data["arms"])
    bases = [a for a in data["arms"] if is_baseline(a)]
    for k, arms in sorted(why.items(), key=lambda kv: -len(kv[1])):
        if len(arms) * 2 >= total and all(b in arms for b in bases):
            return k, len(arms)
    return None


def retries(run_dir: Path, n: int) -> list[tuple[str, int]]:
    """The (arm, block) cells bench/run_d.sh runs as attempt n + 1."""
    data, _ = load(run_dir)
    if data is None:
        raise SystemExit(f"cannot read {run_dir}")
    common = common_reason(data)
    if common:
        raise SystemExit(f"{common[1]} of the square's {data['repeats'] * len(data['arms'])} first arm-runs, "
                         f"the baselines among them, do not count for one reason, '{common[0]}': it is "
                         f"the run's, and retries would repeat it")
    out = []
    for rep in range(data["repeats"]):
        for arm in data["arms"]:
            if (rep, arm) in data["cells"]:
                continue
            made = [a["attempt"] for a in data["attempts"].get((rep, arm), [])]
            if n == 1 and made in ([], ["first"]):
                out.append((arm, rep))
            elif n == 2 and is_baseline(arm) and "retry" in made and "retry2" not in made:
                out.append((arm, rep))
    return out


def xid_baselines(run: str, arm: str) -> list[str]:
    """The baselines whose own Xid 109 makes an arm's Xid 109 not count: every
    baseline of the run, and in D3 those at the arm's level."""
    if run == "d3":
        return reference("d3", arm)
    return [a for a in RUNS[run]["arms"] if is_baseline(a)]


def crash_rule(data: dict, run: str) -> dict:
    """The registered crash rule, for every arm of every run (D3 per level).

    A crash is a server that died or a request that failed. For each arm, the
    blocks with a crash that counts: any crash that is not an Xid 109 against
    the arm's server, and an Xid 109 against it only when no baseline of the run
    (in D3, at the same level) has one against its own server, in any attempt,
    whether or not that attempt crashed. Returns
    {arm: {"blocks": [...], "xid": whether any counted crash was an Xid 109}}
    for every arm with a counted block.
    """
    # an arm "has one" when any attempt's server had an Xid 109, crashed or not
    had_xid = {a for (rep, a), att in data["attempts"].items() if any(x["host"] for x in att)}
    out = {}
    for arm in data["arms"]:
        base_xid = any(b in had_xid for b in xid_baselines(run, arm))
        blocks, xid = [], False
        for rep in range(data["repeats"]):
            counted = [x for x in data["attempts"].get((rep, arm), [])
                       if x["kind"] == "crash" and (not x["host"] or not base_xid)]
            if counted:
                blocks.append(rep)
                xid = xid or any(x["host"] for x in counted)
        if blocks:
            out[arm] = {"blocks": blocks, "xid": xid}
    return out


def crash_verdicts(data: dict, run: str):
    """(failing, crashing, blocked) under the crash rule.

    failing and crashing: {speculative arm: blocks} with two or more counted
    blocks, crashing when any counted crash was an Xid 109. blocked: {arm:
    failing baselines} for every speculative arm compared with a baseline that
    reached two counted blocks: in D1 both baselines, so either failing blocks
    the arm, whose estimate uses both; in D2 the one of its stopping mode; in D3
    the one at its level (`reference`).
    """
    rule = crash_rule(data, run)
    over = {a: r for a, r in rule.items() if len(r["blocks"]) >= 2}
    base_fail = [a for a in over if is_baseline(a)]
    fail = {a: r["blocks"] for a, r in over.items() if not is_baseline(a) and not r["xid"]}
    crash = {a: r["blocks"] for a, r in over.items() if not is_baseline(a) and r["xid"]}
    blocked = {}
    for arm in data["arms"]:
        if is_baseline(arm):
            continue
        hit = [b for b in base_fail if b in reference(run, arm)]
        if hit:
            blocked[arm] = hit
    return fail, crash, blocked, rule


# ---- measures ---------------------------------------------------------------------
def rate(r) -> float:
    return math.log(r["predicted_n"] / r["predicted_ms"])


def full_load_window(rows: list[dict]):
    """The window while the server is full, or None.

    Tokens generated from the first request sent until the queue is empty and
    the first client worker goes idle, over that time. The queue is empty once
    the last request has been sent, at the latest `t_start`; the first worker
    goes idle at the first response after that, the earliest `t_end` later than
    it. Requests finished by then count whole. A request still running then
    counts as if its tokens came evenly over its decode time, `[t_end -
    predicted_ms / 1000, t_end]`: the server reports only a request's totals.
    `interpolated` is the part of `tokens` counted that way. With one request in
    flight the window is the whole arm-run and nothing is interpolated.
    """
    timed = [r for r in rows if isinstance(r.get("t_start"), (int, float))
             and isinstance(r.get("t_end"), (int, float))]
    if not timed:
        return None
    t0 = min(r["t_start"] for r in timed)
    last_sent = max(r["t_start"] for r in timed)
    later = [r["t_end"] for r in timed if r["t_end"] > last_sent]
    if not later:
        return None
    t_idle = min(later)
    tokens = interp = 0.0
    for r in timed:
        n = r.get("predicted_n") or 0
        if r["t_end"] <= t_idle:
            tokens += n
            continue
        dec = (r.get("predicted_ms") or 0) / 1000.0
        if dec <= 0:
            continue
        part = n * min(max((t_idle - (r["t_end"] - dec)) / dec, 0.0), 1.0)
        tokens += part
        interp += part
    if t_idle <= t0:
        return None
    return {"rate": tokens / (t_idle - t0), "tokens": tokens, "interpolated": interp,
            "start": t0, "end": t_idle}


def full_load_rate(rows: list[dict]):
    w = full_load_window(rows)
    return w["rate"] if w else None


def whole_rate(rows: list[dict]):
    """The arm-run's whole aggregate: tokens over first request sent to last response."""
    timed = [r for r in rows if isinstance(r.get("t_start"), (int, float))
             and isinstance(r.get("t_end"), (int, float))]
    if not timed:
        return None
    t0, t1 = min(r["t_start"] for r in timed), max(r["t_end"] for r in timed)
    return sum(r.get("predicted_n") or 0 for r in timed) / (t1 - t0) if t1 > t0 else None


def t_interval(xs: list[float], level: float):
    m = st.mean(xs)
    se = st.stdev(xs) / math.sqrt(len(xs))
    lo, hi = A.interval(m, se, len(xs) - 1, level)
    return m, lo, hi


STATS = re.compile(r"statistics\s+([A-Za-z0-9_-]+): #calls\(b,g,a\) =\s*(\d+)\s+(\d+)\s+(\d+), "
                   r"#gen drafts =\s*(\d+), #acc drafts =\s*(\d+), #gen tokens =\s*(\d+), "
                   r"#acc tokens =\s*(\d+)(?:, #mean acc len = [\d.]+, #acc rate/pos = \(([^)]*)\))?")


def log_drafting(res: dict, n_warm: int):
    """Measured requests' drafting from the server log's cumulative statistics:
    the last line minus the one after the warm-up's `n_warm` requests. Used for
    MTP only: for the n-gram and draft-model types the logged counts are the
    implementation's and do not match the responses' when the server
    checkpoints (in the smoke test, ngram-cache 189 accepted in the log against
    97 in the responses, draft-simple 420 against 243)."""
    path = Path(res.get("_dir", ".")) / str(res.get("server_log") or "")
    text = read_text(path)
    if text is None:
        return None
    lines = []
    for m in STATS.finditer(text):
        calls = int(m.group(4))
        pos = [float(x) for x in m.group(9).split(",")] if m.group(9) else []
        lines.append({"accept_calls": calls, "gen_tokens": int(m.group(7)), "acc_tokens": int(m.group(8)),
                      "pos": [round(p * calls) for p in pos]})
    if len(lines) <= n_warm:
        return None
    a, b = lines[n_warm - 1], lines[-1]
    pos = [y - x for x, y in zip(a["pos"] + [0] * (len(b["pos"]) - len(a["pos"])), b["pos"])]
    return {"lines": len(lines), "steps": b["accept_calls"] - a["accept_calls"],
            "drafted": b["gen_tokens"] - a["gen_tokens"], "accepted": b["acc_tokens"] - a["acc_tokens"],
            "pos": pos}


PER_POS = re.compile(r"\| task (\d+) \|\s+acc per pos = \(([^)]*)\)")


def log_requests(res: dict):
    """Per measured request, one request in flight: (steps, drafted, accepted,
    counts by position), as analysis/a_more.py's `log_requests` reads them.

    The statistics line after each request is cumulative, so a request's steps,
    drafted and accepted tokens are the differences from the line before; its
    `acc per pos` line gives each position's share of its own verification
    steps, three decimals, which times a request's few hundred steps rounds to
    the exact count. The first line is the warm-up's. None when the log cannot
    be read or its lines do not pair with the requests.
    """
    text = read_text(Path(res.get("_dir", ".")) / str(res.get("server_log") or ""))
    if text is None:
        return None
    stats, perpos = [], []
    for line in text.splitlines():
        m = STATS.search(line)
        if m:
            stats.append((int(m.group(4)), int(m.group(7)), int(m.group(8)), int(m.group(3)), int(m.group(5))))
            continue
        m = PER_POS.search(line)
        if m:
            perpos.append([float(x) for x in m.group(2).split(",")])
    if len(stats) != len(perpos) or len(stats) != len(res.get("rows") or []) + 1:
        return None
    out = []
    for i in range(1, len(stats)):
        (pa, pg, pc, pgc, pgd), (ca, cg, cc, cgc, cgd) = stats[i - 1], stats[i]
        steps = ca - pa
        out.append({"steps": steps, "drafted": cg - pg, "accepted": cc - pc,
                    "pos": [round(r * steps) for r in perpos[i]],
                    "draft_calls": cgc - pgc, "gen_drafts": cgd - pgd})
    return out


def telemetry(run_dir: Path) -> list[dict]:
    """The 1 s GPU samples, in env.txt's zone."""
    tz = tz_of(run_dir)
    text = read_text(run_dir / "telemetry.csv")
    if text is None or tz is None:
        return []
    out = []
    rd = csv.reader(text.splitlines())
    head = [h.strip() for h in next(rd, [])]
    for r in rd:
        if len(r) != len(head):
            continue
        d = dict(zip(head, (x.strip() for x in r)))
        try:
            t = dt.datetime.strptime(d["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
            out.append({"t": t, "temp": float(d["temperature.gpu"]),
                        "sm": float(d["clocks.current.sm [MHz]"].split()[0]),
                        "w": float(d["power.draw [W]"].split()[0]),
                        "mem": float(d["memory.used [MiB]"].split()[0]),
                        "cap": bool(int(d["clocks_event_reasons.active"], 16) & 0x4)})
        except (KeyError, ValueError, IndexError):
            continue
    return out


def fmt(x, spec: str) -> str:
    """A number, or '-' when there is none (no nan in a printed table)."""
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


# ---- the report ---------------------------------------------------------------------
def no_verdicts(why: list[str], run: str | None = None) -> int:
    print("\nNo verdicts: " + "; ".join(why) + ".")
    if run == "e1":
        # Phase E's decision when the run gives no verdicts
        print("\n## Decision\n- the run gives no verdicts; depth 1 without truncation stays")
    if run == "f1":
        print(f"\n## Decision\n- {F_DECISION}")
    return 1


def gates(run_dir: Path, data: dict) -> list[str]:
    """Every registered reason not to compute verdicts, except the prompt count."""
    why = list(data["problems"])
    if not (run_dir / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    env = read_text(run_dir / "env.txt") or ""
    if not re.search(r"^pilot: 0 ", env, re.M) or "pilot" in run_dir.resolve().parts:
        why.append("env.txt does not record a run that is not a pilot")
    m = re.search(r"^run: (\S+) ", env, re.M)
    if not m or m.group(1) != data["run"]:
        why.append(f"env.txt names run {m.group(1) if m else None!r}, the manifest's seed {data['run']}")
    if not (run_dir / "gpu_state_after.txt").exists():
        why.append("the clock-state check at the end of the run is not recorded")
    # Phase E runs only after its load pilot's positive control passed
    if data["run"] == "e1" and not re.search(r"^positive control: pass \S+ commit [0-9a-f]{40}$", env, re.M):
        why.append("env.txt records no passing positive control from a Phase E load pilot")
    # and Phase F only after its own (bench/f_control.py)
    if data["run"] == "f1":
        pc = re.search(r"^positive control: pass \S+ commit ([0-9a-f]{40})$", env, re.M)
        git = re.search(r"^git: ([0-9a-f]{40}) ", env, re.M)
        if not pc:
            why.append("env.txt records no passing positive control from a Phase F load pilot")
        elif not (git and git.group(1) == pc.group(1)):
            why.append(f"env.txt's positive control is of commit {pc.group(1)}, the run's "
                       f"{git.group(1) if git else 'is not recorded'}")
    return why


def main(run_dir: Path) -> int:
    data, problems = load(run_dir)
    if data is None:
        print(f"# Phase D, {run_dir.name}")
        return no_verdicts(problems)
    run, cells, man = data["run"], data["cells"], data["man"]
    arms = data["arms"]
    level = 1 - ALPHA / N_COMPARISONS[run] if run in N_COMPARISONS else None
    data["tele"] = telemetry(run_dir)
    print(f"# Phase {run[0].upper()}, {run.upper()}, {run_dir.name}: {len(cells)} of "
          f"{data['repeats'] * len(arms)} cells counted")
    print(f"\nSpeculation started is read from the line `{SPEC_START_LINE}` naming the arm's type, "
          f"with `adding speculative implementation` for it alone, `speculative decoding context "
          f"initialized`, and no `failed to initialize speculative decoding context`.")
    if run == "e1":
        print(f"Bonferroni within each family: the truncated arms against {E_REF}, {len(E_FAM_A)} "
              f"comparisons, {pct(E_LEVEL_A)} % intervals; truncation at depth 2, {len(E_FAM_B)}, "
              f"{pct(E_LEVEL_B)} %; depth 8 against depth 4 under truncation, two one-sided tests at 2.5 % "
              f"each, {pct(E_LEVEL_C)} % intervals.")
    elif run == "f1":
        print(f"One family, Bonferroni over its {len(F_CONTRASTS)} contrasts in milliseconds a step, "
              f"{', '.join(F_CONTRASTS)}: {pct(F_LEVEL)} % intervals.")
    else:
        print(f"Bonferroni over {N_COMPARISONS[run]} comparisons: {pct(level)} % intervals.")
    for n in data["notes"]:
        print(f"- {n}")
    for c in data["collapsed"]:
        print(f"- collapse: {c}")
    why = gates(run_dir, data)
    if not cells:
        return no_verdicts(why + ["no counted arm-runs"], run)
    tags = [r["tag"] for r in next(iter(cells.values()))["rows"]]
    short = sorted({r["tag"] for res in cells.values() for r in res["rows"]
                    if (r.get("predicted_n") or 0) < MIN_TOKENS
                    or r.get("finish_reason") not in ("length", "stop")})
    # D2: a request that returns reasoning text is left out with its prompt, in
    # every arm; the arm-run itself counts
    thinking = sorted({r["tag"] for res in cells.values() for r in res["rows"]
                       if r.get("reasoning_content")}) if run == "d2" else []
    out = sorted(set(short) | set(thinking))
    use = [t for t in tags if t not in out]
    print(f"\nPrompts: {len(tags)}. Left out (a counted request with fewer than {MIN_TOKENS} tokens or an "
          f"end other than length or stop{', in either stopping mode' if run == 'd2' else ''}): "
          f"{short or 'none'}.")
    if run == "d2":
        print(f"Left out for a request that returned reasoning text with thinking off: {thinking or 'none'}.")
    if run != "d3" and len(out) > MAX_PROMPTS_OUT:
        why.append(f"{len(out)} prompts left out, more than {MAX_PROMPTS_OUT}")
    if run == "d3" and short:
        print("D3's measure is per arm-run, over every request; the rule that leaves prompts out "
              "does not apply, and these prompts are listed only.")
    # the crash rule, the same in every run (D3 per level)
    fail, xid, blocked, rule = crash_verdicts(data, run)
    for a in arms:
        if a in rule:
            r = rule[a]
            print(f"- {a}: a crash that counts in blocks {r['blocks']}"
                  + (", an Xid 109 against its server among them" if r["xid"] else ""))
    # described over the kept prompts in every run; in D3 the measure itself
    # keeps every prompt, and drafting at N in flight is read from cumulative
    # log lines that cannot be split by prompt
    conditions(run_dir, data, man, use)
    if run == "d3":
        verdict = read_d3(data, level, fail, use)
    elif run == "e1":
        verdict = read_e1(data, use, fail, xid, blocked, judged=not why)
    elif run == "f1":
        verdict = read_f1(data, use, fail, xid, blocked, judged=not why)
    else:
        verdict = read_d12(run, data, use, level, fail)
    if verdict is None:
        return no_verdicts(why + ["fewer than two prompts left"], run)
    verdict["crashing"] = xid
    verdict["blocked"] = blocked
    verdict["arms"] = [a for a in arms if not is_baseline(a)]
    if why:
        return no_verdicts(why, run)
    if run == "e1":
        print_e1(verdict, fail, xid)
    elif run == "f1":
        print_f1(verdict, fail, xid)
    else:
        print_verdicts(run, verdict, fail)
    return 0


def blocks_with(cells, arm, refs):
    return [rep for rep in blocks_of(cells) if (rep, arm) in cells and any((rep, b) in cells for b in refs)]


def blocks_of(cells) -> list[int]:
    """The blocks with a counted arm-run, in order."""
    return sorted({rep for rep, _ in cells})


def row_of(cells, rep, arm, tag):
    return next(x for x in cells[(rep, arm)]["rows"] if x["tag"] == tag)


def length_against_baseline(run, cells, arms, use):
    print("\n## Generated length against no speculation (described): per prompt, mean over blocks")
    for arm in arms:
        if is_baseline(arm):
            continue
        refs = reference(run, arm)
        vals = []
        for t in use:
            per = [math.log(row_of(cells, rep, arm, t)["predicted_n"]) - st.mean(
                math.log(row_of(cells, rep, b, t)["predicted_n"]) for b in refs if (rep, b) in cells)
                for rep in blocks_with(cells, arm, refs)]
            if per:
                vals.append(st.mean(per))
        if vals:
            print(f"- {arm}: length ratio {math.exp(st.mean(vals)):.4f}; prompts outside 0.952 to 1.050: "
                  f"{sum(abs(v) > math.log(1.05) for v in vals)}")


def read_d12(run, data, use, level, fail):
    cells = data["cells"]
    arms = data["arms"]
    if len(use) < 2:
        return None

    def row(rep, arm, tag):
        return row_of(cells, rep, arm, tag)

    def ref(rep, tag, refs):
        return st.mean(rate(row(rep, b, tag)) for b in refs if (rep, b) in cells)

    def diffs(arm, prompts, refs):
        bl = blocks_with(cells, arm, refs)
        if not bl:
            return [], [], []
        one = {(rep, t): rate(row(rep, arm, t)) - ref(rep, t, refs) for rep in bl for t in prompts}
        return ([st.mean(one[(rep, t)] for rep in bl) for t in prompts],
                [st.mean(one[(rep, t)] for t in prompts) for rep in bl], bl)

    def paired(a, b):
        bl = [rep for rep in blocks_of(cells) if (rep, a) in cells and (rep, b) in cells]
        if len(bl) < 2:
            return None
        pp = [st.mean(rate(row(rep, a, t)) - rate(row(rep, b, t)) for rep in bl) for t in use]
        pb = [st.mean(rate(row(rep, a, t)) - rate(row(rep, b, t)) for t in use) for rep in bl]
        return A.combined(pp, pb), len(bl)

    spec = [a for a in arms if not is_baseline(a)]
    print(f"\n## Decode-rate ratio to no speculation ({len(use)} prompts)")
    print(f"| arm | against | blocks | ratio | {pct(level)} % interval | 90 % interval | df |")
    print("|---|---|---|---|---|---|---|")
    est = {}
    for arm in spec:
        refs = reference(run, arm)
        pp, pb, bl = diffs(arm, use, refs)
        if len(bl) < 2:
            print(f"| {arm} | {', '.join(refs)} | {len(bl)} | too few | | | |")
            continue
        m, se, df = A.combined(pp, pb)
        lo, hi = A.interval(m, se, df, level)
        lo90, hi90 = A.interval(m, se, df, 0.90)
        est[arm] = {"m": m, "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90, "blocks": len(bl), "pb": pb}
        print(f"| {arm} | {', '.join(refs)} | {len(bl)} | {math.exp(m):.4f} | {math.exp(lo):.4f} to "
              f"{math.exp(hi):.4f} | {math.exp(lo90):.4f} to {math.exp(hi90):.4f} | {df:.1f} |")
    if run == "d1":
        pb = [rep for rep in blocks_of(cells) if (rep, "baseline") in cells and (rep, "baseline-b") in cells]
        if len(pb) >= 2:
            (m, se, df), nb = paired("baseline-b", "baseline")
            lo, hi = A.interval(m, se, df, 0.90)
            print(f"\nbaseline-b against baseline (described), {nb} blocks: {math.exp(m):.4f}, 90 % "
                  f"{math.exp(lo):.4f} to {math.exp(hi):.4f}; identical text in "
                  f"{sum(A.text(row(r, 'baseline', t)) == A.text(row(r, 'baseline-b', t)) for r in pb for t in use)}"
                  f" of {len(pb) * len(use)} requests")
        p = paired("spec-mtpe-n8", "spec-mtpe-n7")
        if p:
            (m, se, df), nb = p
            lo, hi = A.interval(m, se, df, 0.95)
            print(f"Depth 8 against depth 7 (described), {nb} blocks: {math.exp(m):.4f}, 95 % "
                  f"{math.exp(lo):.4f} to {math.exp(hi):.4f}")
    p6 = None
    if run == "d2":
        p = paired("spec-mtpe-n4-cap", "spec-mtpe-n2-cap")
        if p:
            (m, se, df), nb = p
            _, hi = A.interval(m, se, df, 0.90)
            p6 = {"m": m, "hi": hi, "blocks": nb}
            print(f"\nignore_eos depth 4 against depth 2, {nb} blocks: {math.exp(m):.4f}, one-sided 95 % "
                  f"upper bound {math.exp(hi):.4f}")
        print("\nFree stop against ignore_eos (described): ratio with free stop over ratio with ignore_eos")
        for d in (1, 2, 4):
            f, c = f"spec-mtpe-n{d}", f"spec-mtpe-n{d}-cap"
            if f in est and c in est:
                print(f"- depth {d}: {math.exp(est[f]['m']):.4f} / {math.exp(est[c]['m']):.4f} = "
                      f"{math.exp(est[f]['m'] - est[c]['m']):.4f}")
        print("\nShare of each ignore_eos arm's tokens, pooled over its kept prompts and counted blocks, "
              "generated after the same arm's free-stop length for the same prompt in the same block "
              "(described):")
        for arm in ("baseline-cap", "spec-mtpe-n1-cap", "spec-mtpe-n2-cap", "spec-mtpe-n4-cap"):
            free = arm[:-len("-cap")]
            after = total = 0
            for rep in blocks_of(cells):
                if (rep, arm) in cells and (rep, free) in cells:
                    for t in use:
                        n_cap = row(rep, arm, t)["predicted_n"]
                        after += max(n_cap - row(rep, free, t)["predicted_n"], 0)
                        total += n_cap
            print(f"- {arm}: {after / total:.4f} of {total} tokens" if total else f"- {arm}: no pair")
    length_against_baseline(run, cells, arms, use)
    drafting(run, data, use, {a: math.exp(e["m"]) for a, e in est.items()})
    return {"est": est, "p6": p6, "ia": {}, "level": level}


def drafting(run, data, use, ratio):
    """Drafted and accepted tokens, steps, acceptance by position and step cost (described)."""
    cells = data["cells"]
    print("\n## Drafting (described)")
    print("| arm | drafted | accepted | acceptance | steps | tokens per step | ratio | step cost "
          "| steps from | acceptance by position |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    found = {}
    for arm in data["arms"]:
        if is_baseline(arm):
            continue
        keep = (lambda t: True) if run == "d3" else (lambda t: t in use)
        mine = [(rep, res) for (rep, a), res in sorted(cells.items()) if a == arm]
        rows = [r for _, res in mine for r in res["rows"] if keep(r["tag"])]
        if not rows:
            continue
        dn = sum(r.get("draft_n") or 0 for r in rows)
        da = sum(r.get("draft_n_accepted") or 0 for r in rows)
        n = sum(r["predicted_n"] for r in rows)
        steps, n_steps, pos, source, log_dn = None, n, [], "-", None
        if is_mtp(arm) and parse(arm)[2] == 1:
            # per request, from the log, as analysis/a_more.py counts them
            per = [(res, log_requests(res)) for _, res in mine]
            ok = [(res, q) for res, q in per if q]
            steps = (sum(q_["steps"] for res, q in ok for q_, r in zip(q, res["rows"]) if keep(r["tag"]))
                     if ok else None)
            n_steps = sum(r["predicted_n"] for res, q in ok for r in res["rows"] if keep(r["tag"]))
            log_dn = (sum(q_["drafted"] for res, q in ok for q_, r in zip(q, res["rows"]) if keep(r["tag"]))
                      if ok else None)
            width = max((len(q_["pos"]) for _, q in ok for q_ in q), default=0)
            pos = [sum(q_["pos"][i] for res, q in ok for q_, r in zip(q, res["rows"])
                       if keep(r["tag"]) and i < len(q_["pos"])) for i in range(width)]
            source = f"log, per request ({len(ok)} of {len(per)} logs)"
        elif is_mtp(arm):
            # several requests in flight interleave their lines: the cumulative
            # statistics after the warm-up, every request, positions rounded
            logs = [log_drafting(res, parse(arm)[2]) for _, res in mine]
            ok = [x for x in logs if x]
            steps = sum(x["steps"] for x in ok) if ok else None
            n_steps = sum(r["predicted_n"] for (_, res), x in zip(mine, logs) if x for r in res["rows"])
            width = max((len(x["pos"]) for x in ok), default=0)
            pos = [sum(x["pos"][i] for x in ok if i < len(x["pos"])) for i in range(width)]
            source = f"log, cumulative ({len(ok)} of {len(logs)} logs)"
        else:
            steps = sum(r["predicted_n"] - 1 - (r.get("draft_n_accepted") or 0) for r in rows)
            source = "responses, n - 1 - accepted"
        tps = n_steps / steps if steps else None
        r = ratio.get(arm)
        found[arm] = {"drafted": dn, "accepted": da, "steps": steps, "log_drafted": log_dn, "pos": pos}
        print(f"| {arm} | {dn} | {da} | {fmt(da / dn if dn else None, '.3f')} | {fmt(steps, 'd')} | "
              f"{fmt(tps, '.4f')} | {fmt(r, '.4f')} | {fmt(tps / r if (tps and r) else None, '.3f')} | "
              f"{source} | {', '.join(f'{c / steps:.3f}' for c in pos) if (pos and steps) else '-'} |")
    print("\nDrafted and accepted are the responses'. For MTP, steps are verification steps from the "
          "server log and tokens per step is generated tokens over them, as analysis/a_more.py counts "
          "them; acceptance by position is the share of steps that accepted at least i draft tokens. "
          "For the n-gram and draft-model arms the log's counts are the implementation's and do not "
          "match the responses' when the server checkpoints, and the responses carry no counts by "
          "position: steps are the target's forward passes after the first token, n - 1 - accepted. "
          "The step cost is tokens per step over the ratio.")
    params = {}
    for (rep, a), res in cells.items():
        p_ = (res.get("server_log_facts") or {}).get("spec_params")
        if p_:
            params.setdefault(a, p_)
    for a, p_ in params.items():
        print(f"- {a}: parameters in effect from its log: "
              + ", ".join(f"{k}={v}" for k, v in sorted(p_.items())))
    return found


def read_d3(data, level, fail, use):
    cells = data["cells"]
    win = {k: full_load_window(v["rows"]) for k, v in cells.items()}
    full = {k: (w["rate"] if w else None) for k, w in win.items()}
    whole = {k: whole_rate(v["rows"]) for k, v in cells.items()}

    def per_block(arm, base, rates):
        return {rep: math.log(rates[(rep, arm)] / rates[(rep, base)]) for rep in blocks_of(cells)
                if (rep, arm) in cells and (rep, base) in cells and rates[(rep, arm)] and rates[(rep, base)]}

    base_of = dict(D3_RATIOS)
    print("\n## Rate while the server is full, ratio to no speculation at the same level")
    print(f"| arm | against | blocks | ratio | {pct(level)} % interval | per block | whole arm-run, "
          f"described |")
    print("|---|---|---|---|---|---|---|")
    est = {}
    for arm, base in D3_RATIOS:
        pb = per_block(arm, base, full)
        wb = per_block(arm, base, whole)
        w = f"{math.exp(st.mean(wb.values())):.4f}" if wb else "-"
        if len(pb) < 2:
            print(f"| {arm} | {base} | {len(pb)} | too few | | | {w} |")
            continue
        m, lo, hi = t_interval(list(pb.values()), level)
        est[arm] = {"m": m, "lo": lo, "hi": hi, "blocks": len(pb), "pb": pb}
        print(f"| {arm} | {base} | {len(pb)} | {math.exp(m):.4f} | {math.exp(lo):.4f} to {math.exp(hi):.4f} | "
              f"{', '.join(f'{math.exp(x):.3f}' for x in pb.values())} | {w} |")
    print("\n## Interaction: the ratio at N in flight over the ratio at one, per block")
    print(f"| arm | blocks | interaction | {pct(level)} % interval |")
    print("|---|---|---|---|")
    ia = {}
    for arm, one in D3_INTERACTIONS:
        a, b = per_block(arm, base_of[arm], full), per_block(one, base_of[one], full)
        xs = [a[r] - b[r] for r in sorted(set(a) & set(b))]
        if len(xs) < 2:
            print(f"| {arm} / {one} | {len(xs)} | too few | |")
            continue
        m, lo, hi = t_interval(xs, level)
        ia[arm] = {"m": m, "lo": lo, "hi": hi, "blocks": len(xs)}
        print(f"| {arm} / {one} | {len(xs)} | {math.exp(m):.4f} | {math.exp(lo):.4f} to {math.exp(hi):.4f} |")
    print("\nThe intervals are over blocks only, t with blocks - 1 degrees of freedom, so they hold for "
          "these 40 prompts. A request still running when the first worker goes idle counts as if its "
          "tokens came evenly over its decode time.")
    print("\n## The full-load window per arm-run (described): share of its tokens interpolated, "
          "and the window's length over the arm-run's")
    for arm in data["arms"]:
        parts = []
        for rep in blocks_of(cells):
            w = win.get((rep, arm))
            if not w:
                continue
            rows = cells[(rep, arm)]["rows"]
            span = max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows)
            parts.append(f"{w['interpolated'] / w['tokens'] if w['tokens'] else 0:.3f} "
                         f"({(w['end'] - w['start']) / span if span > 0 else 0:.2f})")
        if parts:
            print(f"- {arm}: " + ", ".join(parts))
    print("\n## Peak GPU memory during each arm-run's requests, MiB (described)")
    tele = data.get("tele") or []
    for arm in data["arms"]:
        peaks = []
        for rep in blocks_of(cells):
            res = cells.get((rep, arm))
            off = ((res or {}).get("wall_clock") or {}).get("monotonic_offset_before")
            if res is None or off is None:
                continue
            t0 = min(r["t_start"] for r in res["rows"]) + off
            t1 = max(r["t_end"] for r in res["rows"]) + off
            mem = [x["mem"] for x in tele if t0 <= x["t"] <= t1]   # a few hundred samples per arm-run
            peaks.append(f"{max(mem):.0f}" if mem else "-")
        if peaks:
            print(f"- {arm}: " + ", ".join(peaks))
    print("\n## Acceptance per arm and level (described)")
    for arm in data["arms"]:
        if is_mtp(arm):
            rows = [r for (rep, a), res in cells.items() if a == arm for r in res["rows"]]
            dn = sum(r.get("draft_n") or 0 for r in rows)
            da = sum(r.get("draft_n_accepted") or 0 for r in rows)
            per = []
            for (rep, a), res in sorted(cells.items()):
                if a == arm:
                    d_ = sum(r.get("draft_n") or 0 for r in res["rows"])
                    per.append(fmt(sum(r.get("draft_n_accepted") or 0 for r in res["rows"]) / d_
                                   if d_ else None, ".3f"))
            print(f"- {arm}: {da}/{dn} = {fmt(da / dn if dn else None, '.3f')}; per arm-run " + ", ".join(per))
    length_against_baseline("d3", cells, data["arms"], use)
    drafting("d3", data, [], {a: math.exp(e["m"]) for a, e in est.items()})
    return {"est": est, "ia": ia, "p6": None, "level": level}


def pair_estimate(cells, arm, ref, use, level):
    """`arm` against `ref` in the blocks where both counted, Phase D's estimator:
    the per-prompt log ratio, with a prompt and a block term and Welch-
    Satterthwaite degrees of freedom (a_report.combined)."""
    bl = [rep for rep in blocks_of(cells) if (rep, arm) in cells and (rep, ref) in cells]
    if len(bl) < 2 or len(use) < 2:
        return None
    one = {(rep, t): rate(row_of(cells, rep, arm, t)) - rate(row_of(cells, rep, ref, t)) for rep in bl for t in use}
    pp = [st.mean(one[(rep, t)] for rep in bl) for t in use]
    pb = [st.mean(one[(rep, t)] for t in use) for rep in bl]
    m, se, df = A.combined(pp, pb)
    lo, hi = A.interval(m, se, df, level)
    lo90, hi90 = A.interval(m, se, df, 0.90)
    return {"m": m, "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90, "df": df, "blocks": len(bl), "reps": bl}


def comparable(a, b, e, fail, crashing_) -> str | None:
    """Why `a` against `b` is not judged, or None when it is."""
    out = [x for x in (a, b) if x in fail or x in crashing_]
    if out:
        return f"{', '.join(out)} failing or crashing"
    if e is None or e["blocks"] < MIN_BLOCKS:
        return f"{e['blocks'] if e else 'fewer than two'} blocks with both counted, fewer than {MIN_BLOCKS}"
    return None


def e_steps(cells, arm, use):
    """Phase E's step counts for one arm over its counted arm-runs' kept prompts.

    From the responses: generated n, accepted and drafted tokens, and the steps,
    n - 1 - accepted per request. From the log, per request (`log_requests`):
    draft calls, drafts generated (calls whose draft was not empty), their
    tokens, accept calls and the counts by position, over the requests whose
    log could be read."""
    mine = [res for (rep, a), res in sorted(cells.items()) if a == arm]
    rows = [r for res in mine for r in res["rows"] if r["tag"] in use]
    out = {"n": sum(r["predicted_n"] for r in rows), "accepted": sum(r.get("draft_n_accepted") or 0 for r in rows),
           "drafted": sum(r.get("draft_n") or 0 for r in rows), "steps": steps_of(rows), "logs": 0,
           "runs": len(mine), "calls": 0, "drafts": 0, "log_drafted": 0, "accept_calls": 0, "pos": []}
    for res in mine:
        q = log_requests(res)
        if not q:
            continue
        out["logs"] += 1
        for q_, r in zip(q, res["rows"]):
            if r["tag"] not in use:
                continue
            out["calls"] += q_["draft_calls"]
            out["drafts"] += q_["gen_drafts"]
            out["log_drafted"] += q_["drafted"]
            out["accept_calls"] += q_["steps"]
            pos = out["pos"] + [0] * (len(q_["pos"]) - len(out["pos"]))
            out["pos"] = [x + (q_["pos"][i] if i < len(q_["pos"]) else 0) for i, x in enumerate(pos)]
    return out


def read_e1(data, use, fail, crashing_, blocked, judged=True):
    """Phase E: the three families, the described comparisons and the step counts.

    With judged False (a gate stopped the verdicts of the run) the families
    print their estimates and no verdict word."""
    cells, arms = data["cells"], data["arms"]
    if len(use) < 2:
        return None
    print(f"\n## Decode-rate ratio to no speculation, both baselines (described, {len(use)} prompts)")
    print("| arm | blocks | ratio | 95 % interval |")
    print("|---|---|---|---|")
    against = {}
    for arm in arms:
        if is_baseline(arm):
            continue
        refs = reference("e1", arm)
        bl = blocks_with(cells, arm, refs)
        if len(bl) < 2:
            print(f"| {arm} | {len(bl)} | too few | |")
            continue
        one = {(rep, t): rate(row_of(cells, rep, arm, t)) - st.mean(
            rate(row_of(cells, rep, b, t)) for b in refs if (rep, b) in cells) for rep in bl for t in use}
        m, se, df = A.combined([st.mean(one[(rep, t)] for rep in bl) for t in use],
                               [st.mean(one[(rep, t)] for t in use) for rep in bl])
        lo, hi = A.interval(m, se, df, 0.95)
        against[arm] = math.exp(m)
        print(f"| {arm} | {len(bl)} | {math.exp(m):.4f} | {math.exp(lo):.4f} to {math.exp(hi):.4f} |")
    if blocked:
        print("A baseline failing under the crash rule leaves this table described only: "
              + "; ".join(f"{a}: {', '.join(b)}" for a, b in sorted(blocked.items())))
    for a, b, lv in (("baseline-b", "baseline", 0.90), ("spec-mtpe-n2", E_REF, 0.95)):
        e = pair_estimate(cells, a, b, use, lv)
        if e:
            print(f"\n{a} against {b} (described), {e['blocks']} blocks: {math.exp(e['m']):.4f}, "
                  f"{pct(lv)} % {math.exp(e['lo']):.4f} to {math.exp(e['hi']):.4f}")

    def family(title, pairs, level, head, judge):
        print(f"\n## {title} ({len(pairs)} comparisons, {pct(level)} % intervals)")
        print(f"| arm | against | blocks | ratio | {pct(level)} % interval | df | {head} |")
        print("|---|---|---|---|---|---|---|")
        out = {}
        for arm, ref in pairs:
            e = pair_estimate(cells, arm, ref, use, level)
            why = comparable(arm, ref, e, fail, crashing_)
            word = "no verdicts in this run" if not judged else f"not judged: {why}" if why else judge(e)
            out[arm] = {"e": e, "why": why, "ref": ref, "word": word}
            if e is None:
                print(f"| {arm} | {ref} | 0 | too few | | | {word} |")
            else:
                print(f"| {arm} | {ref} | {e['blocks']} | {math.exp(e['m']):.4f} | {math.exp(e['lo']):.4f} to "
                      f"{math.exp(e['hi']):.4f} | {e['df']:.1f} | {word} |")
        return out

    fam_a = family(f"The truncated arms against {E_REF}, shown faster when the lower bound is above 1.02",
                   E_FAM_A, E_LEVEL_A, "shown faster",
                   lambda e: "shown faster" if e["lo"] > E_SHOWN_FASTER else "not shown faster")
    fam_b = family("Truncation at depth 2, against spec-mtpe-n2", E_FAM_B, E_LEVEL_B, "verdict",
                   lambda e: "faster" if e["lo"] > 0 else "slower" if e["hi"] < 0 else "not shown either way")
    fam_c = family("The depth cap under truncation, depth 8 against depth 4: within +/-2 % when the "
                   "interval is inside 0.98 to 1.02", E_FAM_C, E_LEVEL_C, "within +/-2 %",
                   lambda e: "within +/-2 %" if (e["lo"] > math.log(1 - E_WITHIN) and e["hi"] < math.log(1 + E_WITHIN))
                   else "not shown within +/-2 %")

    length_against_baseline("e1", cells, arms, use)
    print("\n## Steps (described)")
    print("A step is a target forward pass after the first token, n - 1 - accepted per request, from the "
          "responses; the server counts accept calls only for steps with a draft, and calls the drafter on "
          "every step that has room for one. Draft calls with no draft is (draft calls - drafts generated) "
          "over draft calls. Draft calls, drafts generated and acceptance by position are the log's, per "
          "request, over the requests whose log could be read; acceptance by position is over steps with a "
          "draft. The step cost is tokens per step over the ratio to no speculation.")
    print("| arm | steps | draft calls with no draft | drafted per step | per step with a draft | accepted per step "
          "| acceptance | tokens per step | ratio | step cost | logs | acceptance by position |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        if not is_mtp(arm):
            continue
        x = e_steps(cells, arm, use)
        if not x["runs"]:
            continue
        st_ = x["steps"]
        tps = x["n"] / st_ if st_ else None
        r = against.get(arm)
        print(f"| {arm} | {st_} | {fmt((x['calls'] - x['drafts']) / x['calls'] if x['calls'] else None, '.3f')} | "
              f"{fmt(x['drafted'] / st_ if st_ else None, '.3f')} | "
              f"{fmt(x['log_drafted'] / x['drafts'] if x['drafts'] else None, '.3f')} | "
              f"{fmt(x['accepted'] / st_ if st_ else None, '.3f')} | "
              f"{fmt(x['accepted'] / x['drafted'] if x['drafted'] else None, '.3f')} | {fmt(tps, '.4f')} | "
              f"{fmt(r, '.4f')} | {fmt(tps / r if (tps and r) else None, '.3f')} | {x['logs']} of {x['runs']} | "
              + (", ".join(f"{c / x['accept_calls']:.3f}" for c in x["pos"]) if (x["pos"] and x["accept_calls"])
                 else "-") + " |")
    params = {}
    for (rep, a), res in cells.items():
        p_ = (res.get("server_log_facts") or {}).get("spec_params")
        if p_:
            params.setdefault(a, p_)
    for a in arms:
        if a in params:
            print(f"- {a}: parameters in effect from its log: "
                  + ", ".join(f"{k}={v}" for k, v in sorted(params[a].items())))
    return {"fam_a": fam_a, "fam_b": fam_b, "fam_c": fam_c, "est": {}, "ia": {}, "p6": None, "level": None}


def e_decision(fam_a, fam_b, fail, crashing_) -> list[str]:
    """The registered decision, for one request at a time with thinking on.

    Among the truncated arms shown faster than spec-mtpe-n1, leaving out a
    depth-2 arm shown slower than spec-mtpe-n2 in the second family: the
    smallest depth, and at it the higher point estimate. If none remains or
    spec-mtpe-n1 is not judged, depth 1 without truncation stays."""
    if E_REF in fail or E_REF in crashing_:
        return [f"{E_REF} is not judged (failing or crashing); depth 1 without truncation stays"]
    shown = [a for a, f in fam_a.items() if f["word"] == "shown faster"]
    slower = [a for a in shown if depth(a) == 2 and fam_b.get(a, {}).get("word") == "slower"]
    left = [a for a in shown if a not in slower]
    out = []
    if slower:
        out.append(f"left out, shown slower than spec-mtpe-n2: {', '.join(slower)}")
    if not left:
        judged_ = [a for a, f in fam_a.items() if not f["why"]]
        out.append(f"no truncated arm remains shown faster than {E_REF}; depth 1 without truncation stays"
                   + ("" if judged_ else f" (no comparison with {E_REF} could be judged)"))
        return out
    least = min(depth(a) for a in left)
    best = max((a for a in left if depth(a) == least), key=lambda a: fam_a[a]["e"]["m"])
    out.append(f"shown faster than {E_REF}: {', '.join(left)}; for one request at a time with thinking on, "
               f"later phases use {best}: the smallest depth among them ({least}), and at that depth the higher "
               f"point estimate ({math.exp(fam_a[best]['e']['m']):.4f})")
    if least == 2 and fam_b.get(best, {}).get("word") != "faster":
        out.append(f"{best} is not shown faster than spec-mtpe-n2: its gain over depth 1 is not shown to come "
                   f"from truncation")
    return out


def print_e1(v, fail, crashing_):
    """Phase E's verdicts, decision and predictions."""
    fam_a, fam_b, fam_c = v["fam_a"], v["fam_b"], v["fam_c"]
    print("\n## Verdicts")
    for arm in RUNS["e1"]["arms"]:
        if is_baseline(arm):
            continue
        if arm in fail:
            print(f"- {arm}: failing in this run (crashes in blocks {fail[arm]}); predictions not scored")
        elif arm in crashing_:
            print(f"- {arm}: crashing in this run, cause not separable from the host (crashes in blocks "
                  f"{crashing_[arm]}, an Xid 109 against its server among them and none against a "
                  f"baseline's); predictions not scored")
    for fam in (fam_a, fam_b, fam_c):
        for arm, f in fam.items():
            print(f"- {arm} against {f['ref']}: {f['word']}")
    print("\n## Decision")
    for line in e_decision(fam_a, fam_b, fail, crashing_):
        print(f"- {line}")
    print("- phases with requests in flight or with thinking off keep depth 1 without truncation")

    print("\n## Predictions")

    def score(n, f, text, ok):
        if f["why"]:
            print(f"- {n}. not scored: {f['why']}")
        else:
            print(f"- {n}. {text}: {'holds' if ok(f['e']) else 'fails'}")
    a = fam_a["spec-mtpe-n2-p30"]
    score(1, a, f"spec-mtpe-n2-p30 shown faster than {E_REF} ({pct(E_LEVEL_A)} % lower bound "
                f"{math.exp(a['e']['lo']) if a['e'] else float('nan'):.4f} above 1.02)",
          lambda e: e["lo"] > E_SHOWN_FASTER)
    b = fam_b["spec-mtpe-n2-p30"]
    score(2, b, f"spec-mtpe-n2-p30 against spec-mtpe-n2, the point estimate "
                f"{estimate_text(math.exp(b['e']['m'])) if b['e'] else '-'} (rounds to "
                f"{round2(math.exp(b['e']['m'])) if b['e'] else '-'}) rounds to between 1.00 and 1.04",
          lambda e: rounds_within(math.exp(e["m"]), (1.00, 1.04)))
    b = fam_b["spec-mtpe-n2-p75"]
    score(3, b, f"spec-mtpe-n2-p75 not shown faster than spec-mtpe-n2 ({pct(E_LEVEL_B)} % lower bound "
                f"{math.exp(b['e']['lo']) if b['e'] else float('nan'):.4f} not above 1)",
          lambda e: not e["lo"] > 0)
    why = [f"{a}: {f['why']}" for a, f in fam_c.items() if f["why"]]
    if why:
        print(f"- 4. not scored: {'; '.join(why)}")
    else:
        c30, c75 = fam_c["spec-mtpe-n8-p30"], fam_c["spec-mtpe-n8-p75"]
        x30, x75 = math.exp(c30["e"]["m"]), math.exp(c75["e"]["m"])
        part_a = rounds_within(x30, E_P4_RANGE[0.3]) and rounds_within(x75, E_P4_RANGE[0.75])
        part_b = c30["word"] == "not shown within +/-2 %" and c75["word"] == "within +/-2 %"
        print(f"- 4. depth 8 against depth 4: {'holds' if part_a and part_b else 'fails'}, both parts below")
        print(f"- 4a. the point estimates round to between {E_P4_RANGE[0.3][0]:.2f} and {E_P4_RANGE[0.3][1]:.2f} at "
              f"p_min 0.3 ({estimate_text(x30)}, rounds to {round2(x30)}) and between {E_P4_RANGE[0.75][0]:.2f} and "
              f"{E_P4_RANGE[0.75][1]:.2f} at 0.75 ({estimate_text(x75)}, rounds to {round2(x75)}): "
              f"{'holds' if part_a else 'fails'}")
        print(f"- 4b. the test shows within +/-2 % at 0.75 only (0.3: {c30['word']}; 0.75: {c75['word']}): "
              f"{'holds' if part_b else 'fails'}")


# ---- Phase F --------------------------------------------------------------------------
F_DECISION = "none for later phases' settings: depth 1 without truncation stays, as Phase E decided"
# the cumulative statistics line's drafting timer, `dur(b,g,a)`, its g the draft
# calls' (common/speculative.cpp:3749), as analysis/e_more.py reads it
F_DUR = re.compile(r"statistics\s+draft-mtp: #calls\(b,g,a\) =[^\n]*?dur\(b,g,a\) = ([0-9.]+), ([0-9.]+), "
                   r"([0-9.]+) ms")
# what the reading says would have to change before truncation is tested again,
# from the registration's list (PREREGISTRATION.md, Phase F, "Decision"); the
# fourth row decides nothing
F_CHANGE = {
    F_READING[("above 0", "below 0")]: "the backend's handling of a graph whose shape changed",
    F_READING[("below 0", "above 0")]: "llama's rebuild",
    F_READING[("above 0", "above 0")]: "neither",
}


def f_requests(res: dict):
    """Per measured request of a Phase F arm-run, by prompt, or None when its log's
    lines do not pair with its requests.

    From the response: predicted_ms, drafted tokens and the steps, n - 1 -
    accepted. From the log: the drafting time, the statistics line's `dur g`
    differenced per request as analysis/e_more.py's `per_request` reads it (0 for
    a baseline, which drafts nothing), and the target's reused graphs, `graphs
    reused` differenced. From them the rest of the step, (predicted_ms less the
    drafting time) over the steps, and the width, 1 + drafted over the steps.
    A request that reused more graphs than it had steps does not pair either.
    """
    if "_f1" in res:
        return res["_f1"]
    out = None
    rows = res.get("rows") or []
    text = read_text(Path(res.get("_dir", ".")) / str(res.get("server_log") or ""))
    if text is not None:
        reused = [int(x) for x in REUSED.findall(text)]
        durs = [float(m.group(2)) for m in F_DUR.finditer(text)]
        mtp = is_mtp(str(res.get("arm")))
        if len(reused) == len(rows) + 1 and (len(durs) == len(rows) + 1 or not mtp):
            d = [b - a for a, b in zip(durs, durs[1:])] if mtp else [0.0] * len(rows)
            out = {}
            for r, dg, u0, u1 in zip(rows, d, reused, reused[1:]):
                s = r["predicted_n"] - 1 - (r.get("draft_n_accepted") or 0)
                dn = r.get("draft_n") or 0
                if u1 - u0 > s:
                    # more graphs reused than the request had steps: its rebuilt
                    # steps would be negative, so the lines do not pair with it
                    out = None
                    break
                out[r["tag"]] = {"steps": s, "ms": r["predicted_ms"], "dur": dg, "drafted": dn,
                                 "reused": u1 - u0, "n": r["predicted_n"],
                                 "rest": (r["predicted_ms"] - dg) / s if s > 0 else None,
                                 "width": 1 + dn / s if s > 0 else None}
    res["_f1"] = out
    return out


def f_excess(p: dict, a: dict, b: dict):
    """p's rest less the line through a's and b's (width, rest), at p's width;
    None when a's and b's widths differ by less than F_MIN_SPREAD, where the
    cell does not count (PREREGISTRATION.md, Phase F, "Analysis")."""
    if abs(b["width"] - a["width"]) < F_MIN_SPREAD:
        return None
    return p["rest"] - (a["rest"] + (b["rest"] - a["rest"]) * (p["width"] - a["width"]) / (b["width"] - a["width"]))


def f_values(cells, use):
    """Each contrast's value per block and prompt, over the blocks in which all its
    arms counted and every one's log lines pair with its requests, with what the
    predictions read beside it: spec-mtpe-n2-p30-g0's excess (z_G) and
    spec-mtpe-n2-r0's rest less spec-mtpe-n2's (z_R). A cell counts only if its
    untruncated requests' widths are F_MIN_SPREAD apart (`f_excess`), z_R's as
    z_G's. For z_R, c per block: spec-mtpe-n2-p30's excess summed over the
    block's cells, each request's times its steps, over its rebuilt steps
    (steps less `graphs reused` differenced) over the same requests."""
    out = {}
    for name, arms in F_CONTRASTS.items():
        vals, side, unread, undefined, narrow, c_of = {}, {}, [], 0, 0, {}
        counted, no_c = [], []
        for rep in blocks_of(cells):
            if not all((rep, a) in cells for a in arms):
                continue
            counted.append(rep)
            q = {a: f_requests(cells[(rep, a)]) for a in arms}
            if any(v is None for v in q.values()):
                unread.append(rep)
                continue
            x_of = {t: {a: q[a].get(t) for a in arms} for t in use}
            ok = [t for t in use if all(v is not None and v["rest"] is not None for v in x_of[t].values())]
            undefined += len(use) - len(ok)
            if name == "z_G":
                for t in ok:
                    x = x_of[t]
                    e_on = f_excess(x[F_TRUNC], x["spec-mtpe-n1"], x["spec-mtpe-n2"])
                    e_off = f_excess(x[f"{F_TRUNC}-g0"], x["spec-mtpe-n1-g0"], x["spec-mtpe-n2-g0"])
                    if e_on is None or e_off is None:
                        narrow += 1
                        continue
                    vals[(rep, t)] = e_on / 2 - e_off
                    side[(rep, t)] = e_off
            else:
                ex = {t: e for t in ok for e in [f_excess(x_of[t][F_TRUNC], x_of[t]["spec-mtpe-n1"],
                                                          x_of[t]["spec-mtpe-n2"])] if e is not None}
                narrow += len(ok) - len(ex)
                # step-weighted throughout: the excess time over the rebuilt steps
                excess_ms = sum(e * x_of[t][F_TRUNC]["steps"] for t, e in ex.items())
                rebuilt = sum(x_of[t][F_TRUNC]["steps"] - x_of[t][F_TRUNC]["reused"] for t in ex)
                if not ex or rebuilt <= 0:
                    if ex:
                        no_c.append(rep)
                    continue
                c = excess_ms / rebuilt
                c_of[rep] = (excess_ms, rebuilt, c)
                for t in ex:
                    d = x_of[t]["spec-mtpe-n2-r0"]["rest"] - x_of[t]["spec-mtpe-n2"]["rest"]
                    vals[(rep, t)] = d - c / 2
                    side[(rep, t)] = d
        valued = {k[0] for k in vals}
        out[name] = {"vals": vals, "side": side, "unread": unread, "undefined": undefined, "narrow": narrow,
                     "c": c_of, "counted": counted, "no_c": no_c,
                     "no_cell": [rep for rep in counted if rep not in valued and rep not in unread
                                 and rep not in no_c]}
    return out


def f_estimate(v: dict, level: float):
    """Phase A's estimator over {(block, prompt): value}: per prompt the mean over
    its blocks, then the mean over prompts, with a prompt and a block term and
    Welch-Satterthwaite degrees of freedom (a_report.combined)."""
    reps = sorted({k[0] for k in v})
    tags = sorted({k[1] for k in v})
    if len(reps) < 2 or len(tags) < 2:
        return None
    pp = [st.mean(v[(r, t)] for r in reps if (r, t) in v) for t in tags]
    pb = [st.mean(v[(r, t)] for t in tags if (r, t) in v) for r in reps]
    m, se, df = A.combined(pp, pb)
    lo, hi = A.interval(m, se, df, level)
    return {"m": m, "lo": lo, "hi": hi, "df": df, "blocks": len(reps), "prompts": len(tags), "cells": len(v)}


def f_why(name: str, e, fail, crashing_, info=None):
    """Why a contrast is not judged, or None: an arm failing or crashing, or fewer
    than four blocks with a value, with how many blocks had all its arms counted
    and why the others among them gave none (`f_values`)."""
    out = [a for a in F_CONTRASTS[name] if a in fail or a in crashing_]
    if out:
        return f"{', '.join(out)} failing or crashing"
    info = info or {}
    valued = len({k[0] for k in info.get("vals") or {}})
    if e is None or e["blocks"] < MIN_BLOCKS:
        lost = [f"{label} in blocks {info[k]}" for k, label in
                (("unread", "a counted arm-run's log lines not pairing with its requests"),
                 ("no_c", "no c, its rebuilt steps 0 or fewer"),
                 ("no_cell", f"no cell whose untruncated widths are {F_MIN_SPREAD} apart"))
                if info.get(k)]
        return (f"{valued} blocks with a value, fewer than {MIN_BLOCKS} ({len(info.get('counted') or [])} "
                f"in which all its arms counted" + "".join(f"; {x}" for x in lost) + ")")
    return None


def f_verdict(e) -> str:
    return "above 0" if e["lo"] > 0 else "below 0" if e["hi"] < 0 else "neither"


def f_pooled(cells, arm, use):
    """One arm's requests pooled over its counted arm-runs whose logs pair, kept prompts."""
    tot = {"steps": 0, "ms": 0.0, "dur": 0.0, "drafted": 0, "reused": 0, "n": 0, "runs": 0, "logs": 0}
    for (rep, a), res in sorted(cells.items()):
        if a != arm:
            continue
        tot["runs"] += 1
        q = f_requests(res)
        if q is None:
            continue
        tot["logs"] += 1
        for t in use:
            if t in q:
                for k in ("steps", "ms", "dur", "drafted", "reused", "n"):
                    tot[k] += q[t][k]
    s = tot["steps"]
    tot.update(rest=(tot["ms"] - tot["dur"]) / s if s else None, width=1 + tot["drafted"] / s if s else None,
               dps=tot["dur"] / s if s else None, rebuilt=1 - tot["reused"] / s if s else None)
    return tot


def f_crashes(data) -> list[str]:
    """Crashes by arm, and the -g0 arms' share against their graphs-on arms' (described)."""
    out, share = [], {}
    for arm in data["arms"]:
        att = [x for rep in range(data["repeats"]) for x in data["attempts"].get((rep, arm), [])]
        crashed = [x for x in att if x["kind"] == "crash"]
        share[arm] = (len(crashed), len(att))
        if crashed:
            reps = sorted({rep for rep in range(data["repeats"])
                           for x in data["attempts"].get((rep, arm), []) if x["kind"] == "crash"})
            out.append(f"{arm}: {len(crashed)} of {len(att)} attempts crashed, in blocks {reps}; "
                       f"{sum(x['host'] for x in crashed)} with an Xid 109 against its server")
    if not out:
        out.append("no attempt crashed")
    g0 = [a for a in data["arms"] if split_env(parse(a)[0])[1] == "g0"]
    on = [stem(a) for a in g0]

    def frac(arms_):
        k, n = sum(share[a][0] for a in arms_), sum(share[a][1] for a in arms_)
        return k, n, (k / n if n else None)
    kg, ng, fg = frac(g0)
    ko, no, fo = frac(on)
    word = ("less often" if (fg is not None and fo is not None and fg < fo)
            else "not less often" if (fg is not None and fo is not None) else "not comparable")
    out.append(f"the -g0 arms crashed in {kg} of {ng} attempts ({fmt(fg, '.3f')}), their graphs-on arms in {ko} of "
               f"{no} ({fmt(fo, '.3f')}): {word}; by pair, "
               + "; ".join(f"{a} {share[a][0]}/{share[a][1]} against {stem(a)} {share[stem(a)][0]}/"
                           f"{share[stem(a)][1]}" for a in g0))
    return out


def read_f1(data, use, fail, crashing_, blocked, judged=True):
    """Phase F: the two contrasts, the described comparisons, the step accounting.

    With judged False (a gate stopped the verdicts of the run) the contrasts
    print their estimates and no verdict word."""
    cells, arms = data["cells"], data["arms"]
    if len(use) < 2:
        return None
    tg0, tr0 = f"{F_TRUNC}-g0", f"{F_TRUNC}-r0"

    def ratio_table(title, pairs):
        print(f"\n## {title}")
        print("| arm | against | blocks | ratio | 95 % interval |")
        print("|---|---|---|---|---|")
        out = {}
        for a, b in pairs:
            e = pair_estimate(cells, a, b, use, 0.95)
            out[(a, b)] = e
            if e is None:
                print(f"| {a} | {b} | 0 | too few | |")
            else:
                print(f"| {a} | {b} | {e['blocks']} | {math.exp(e['m']):.4f} | {math.exp(e['lo']):.4f} to "
                      f"{math.exp(e['hi']):.4f} |")
        return out

    against = [(a, "baseline") for a in arms if not is_baseline(a)]
    against += [(a, "baseline-g0") for a in arms if not is_baseline(a) and split_env(parse(a)[0])[1] == "g0"]
    ratio_table(f"Decode-rate ratio to no speculation (described, {len(use)} prompts)", against)
    if blocked:
        print("A baseline failing under the crash rule leaves this table described only: "
              + "; ".join(f"{a}: {', '.join(b)}" for a, b in sorted(blocked.items())))
    worth = ratio_table("Graphs off against graphs on, what the graphs are worth here (described)",
                        [("baseline-g0", "baseline"), ("spec-mtpe-n1-g0", "spec-mtpe-n1"),
                         ("spec-mtpe-n2-g0", "spec-mtpe-n2"), (tg0, "spec-mtpe-n2-g0")])

    print("\n## Rate-ratio interactions (described)")
    print("Per prompt and block, the truncated arm's log ratio to spec-mtpe-n2 in the switched condition less "
          "the same with both switches on, over the blocks in which all four arms counted.")
    print("| interaction | blocks | ratio | 95 % interval |")
    print("|---|---|---|---|")
    for title, p_, n_ in ((f"graphs off: ({tg0} / spec-mtpe-n2-g0) / ({F_TRUNC} / spec-mtpe-n2)", tg0,
                           "spec-mtpe-n2-g0"),
                          (f"reuse off: ({tr0} / spec-mtpe-n2-r0) / ({F_TRUNC} / spec-mtpe-n2)", tr0,
                           "spec-mtpe-n2-r0")):
        four = (p_, n_, F_TRUNC, "spec-mtpe-n2")
        v = {(rep, t): (rate(row_of(cells, rep, p_, t)) - rate(row_of(cells, rep, n_, t)))
             - (rate(row_of(cells, rep, F_TRUNC, t)) - rate(row_of(cells, rep, "spec-mtpe-n2", t)))
             for rep in blocks_of(cells) if all((rep, a) in cells for a in four) for t in use}
        e = f_estimate(v, 0.95)
        print(f"| {title} | {e['blocks'] if e else 0} | "
              + (f"{math.exp(e['m']):.4f} | {math.exp(e['lo']):.4f} to {math.exp(e['hi']):.4f} |" if e
                 else "too few | |"))

    fv = f_values(cells, use)
    print(f"\n## The contrasts, ms a step (one family, {len(F_CONTRASTS)} contrasts, {pct(F_LEVEL)} % intervals)")
    print("A request's rest of the step is its predicted_ms less its drafting time from the log (`dur g`, "
          "differenced per request), over its steps, n - 1 - accepted; its width is 1 + drafted tokens over "
          "steps. A truncated request's excess is its rest less the line through the rests, at their widths, of "
          "the two untruncated requests for the same prompt in the same block and condition; a cell counts only "
          f"if their widths differ by at least {F_MIN_SPREAD} and every arm-run it uses has statistics lines that "
          f"pair with its requests. z_G is half of {F_TRUNC}'s excess less {tg0}'s; z_R is spec-mtpe-n2-r0's rest "
          f"less spec-mtpe-n2's, less half of c for the block, c being {F_TRUNC}'s excess summed over the block's "
          "cells, each request's times its steps, over its rebuilt steps over the same requests (steps less "
          "`graphs reused`, differenced). Each per prompt over the blocks in which all "
          "its arms counted, then over prompts, with a prompt and a block term and Welch-Satterthwaite degrees "
          f"of freedom. A contrast needs {MIN_BLOCKS} such blocks: z_G's arms are "
          f"{', '.join(F_CONTRASTS['z_G'])}; z_R's {', '.join(F_CONTRASTS['z_R'])} (spec-mtpe-n1 for c's line).")
    print(f"| contrast | blocks | prompts | estimate, ms | {pct(F_LEVEL)} % interval | df | verdict |")
    print("|---|---|---|---|---|---|---|")
    contrasts = {}
    for name in F_CONTRASTS:
        info = fv[name]
        e = f_estimate(info["vals"], F_LEVEL)
        why = f_why(name, e, fail, crashing_, info)
        word = ("no verdicts in this run" if not judged else f"not judged: {why}" if why else f_verdict(e))
        side = f_estimate(info["side"], F_LEVEL)
        contrasts[name] = {"e": e, "why": why, "word": word, "side": side}
        if e is None:
            print(f"| {name} | {len({k[0] for k in info['vals']})} | - | too few | | | {word} |")
        else:
            print(f"| {name} | {e['blocks']} | {e['prompts']} | {e['m']:.3f} | {e['lo']:.3f} to {e['hi']:.3f} | "
                  f"{e['df']:.1f} | {word} |")
        if info["unread"]:
            print(f"- {name}: blocks {info['unread']} left out: a counted arm-run's log lines do not pair with its "
                  f"requests")
        if info["no_c"]:
            print(f"- {name}: blocks {info['no_c']} left out: no c, {F_TRUNC}'s rebuilt steps 0 or fewer")
        if info["no_cell"]:
            print(f"- {name}: blocks {info['no_cell']} left out: no cell whose untruncated widths are "
                  f"{F_MIN_SPREAD} apart")
        if info["undefined"]:
            print(f"- {name}: {info['undefined']} prompt-block cells without a request of every arm that has steps")
        if info["narrow"]:
            print(f"- {name}: {info['narrow']} prompt-block cells whose untruncated requests' widths differ by less "
                  f"than {F_MIN_SPREAD}")
    for rep, (ex, rebuilt, c) in sorted(fv["z_R"]["c"].items()):
        print(f"- z_R, block {rep}: c = {ex:.1f} ms of excess / {rebuilt} rebuilt steps = {c:.3f} ms")
    g, r = contrasts["z_G"]["side"], contrasts["z_R"]["side"]
    print(f"\n{tg0}'s excess over the line through spec-mtpe-n1-g0 and spec-mtpe-n2-g0, over z_G's cells: "
          f"{fmt(g['m'] if g else None, '.3f')} ms; spec-mtpe-n2-r0's rest less spec-mtpe-n2's, over z_R's cells: "
          f"{fmt(r['m'] if r else None, '.3f')} ms.")

    print("\n## Steps and rebuilt graphs (described)")
    print("As Phase E's step table, over each arm's counted arm-runs and kept prompts, with the share of steps "
          "whose target graph llama rebuilt, 1 - (`graphs reused`, differenced per request) over the steps, and the "
          "drafting time and rest of the step pooled over the requests whose log lines pair. The excess is over "
          "the line through spec-mtpe-n1 and spec-mtpe-n2 in the same condition, pooled.")
    print("| arm | steps | draft calls with no draft | drafted per step | accepted per step | acceptance | "
          "tokens per step | rebuilt share | drafting per step, ms | rest, ms | width | excess, ms | logs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    pooled = {a: f_pooled(cells, a, use) for a in arms}

    def line(a, b):
        pa, pb_ = pooled.get(a), pooled.get(b)
        if not (pa and pb_ and pa["rest"] is not None and pb_["rest"] is not None) or pa["width"] == pb_["width"]:
            return None
        k = (pb_["rest"] - pa["rest"]) / (pb_["width"] - pa["width"])
        return pa["rest"] - k * pa["width"], k
    lines_ = {"on": line("spec-mtpe-n1", "spec-mtpe-n2"), "g0": line("spec-mtpe-n1-g0", "spec-mtpe-n2-g0")}

    def excess(a):
        s_ = split_env(parse(a)[0])[1]
        ln, p_ = lines_.get("on" if s_ is None else s_), pooled[a]
        if ln is None or p_["rest"] is None or not is_mtp(a):
            return None
        return p_["rest"] - (ln[0] + ln[1] * p_["width"])
    for arm in arms:
        x, p_ = e_steps(cells, arm, use), pooled[arm]
        if not x["runs"]:
            continue
        s_ = x["steps"]
        print(f"| {arm} | {s_} | {fmt((x['calls'] - x['drafts']) / x['calls'] if x['calls'] else None, '.3f')} | "
              f"{fmt(x['drafted'] / s_ if s_ else None, '.3f')} | {fmt(x['accepted'] / s_ if s_ else None, '.3f')} | "
              f"{fmt(x['accepted'] / x['drafted'] if x['drafted'] else None, '.3f')} | "
              f"{fmt(x['n'] / s_ if s_ else None, '.4f')} | {fmt(p_['rebuilt'], '.3f')} | {fmt(p_['dps'], '.3f')} | "
              f"{fmt(p_['rest'], '.3f')} | {fmt(p_['width'], '.3f')} | {fmt(excess(arm), '.3f')} | "
              f"{p_['logs']} of {p_['runs']} |")
    for c_, ln in lines_.items():
        if ln:
            sfx = "" if c_ == "on" else "-g0"
            print(f"- the line through spec-mtpe-n1{sfx} and spec-mtpe-n2{sfx}: {ln[0]:.3f} + {ln[1]:.3f} x width, ms")
    if lines_["on"] and lines_["g0"] and lines_["on"][1]:
        print(f"- the graphs-off line's slope over the graphs-on line's: {lines_['g0'][1] / lines_['on'][1]:.3f}")
    params = {}
    for (rep, a), res in cells.items():
        p_ = (res.get("server_log_facts") or {}).get("spec_params")
        if p_:
            params.setdefault(a, p_)
    for a in arms:
        if a in params:
            print(f"- {a}: parameters in effect from its log: "
                  + ", ".join(f"{k}={v}" for k, v in sorted(params[a].items())))

    print("\n## What a rebuilt step costs here, and its split (described)")
    e_on, e_off = excess(F_TRUNC), excess(tg0)
    f_on, f_off = pooled[F_TRUNC]["rebuilt"], pooled[tg0]["rebuilt"]
    n2, n2r = pooled["spec-mtpe-n2"]["rest"], pooled["spec-mtpe-n2-r0"]["rest"]
    pt, ptr = pooled[F_TRUNC]["rest"], pooled[tr0]["rest"]
    c_ = e_on / f_on if (e_on is not None and f_on) else None
    b_ = e_off / f_off if (e_off is not None and f_off) else None
    x_ = n2r - n2 if (n2 is not None and n2r is not None) else None
    print(f"- a rebuilt step's extra time, {F_TRUNC}'s excess over its rebuilt share: {fmt(e_on, '.3f')} / "
          f"{fmt(f_on, '.3f')} = {fmt(c_, '.3f')} ms (Phase E: 5.066)")
    print(f"- llama's rebuild, {tg0}'s excess over its rebuilt share: {fmt(e_off, '.3f')} / {fmt(f_off, '.3f')} = "
          f"{fmt(b_, '.3f')} ms")
    print(f"- the rebuild and the comparison, spec-mtpe-n2-r0's rest less spec-mtpe-n2's: {fmt(x_, '.3f')} ms")
    print(f"- the resets, what remains: {fmt(c_ - x_ if (c_ is not None and x_ is not None) else None, '.3f')} ms")
    model = (1 - f_on) * x_ if (f_on is not None and x_ is not None) else None
    print(f"- {tr0}'s rest less {F_TRUNC}'s: {fmt(ptr - pt if (pt is not None and ptr is not None) else None, '.3f')} "
          f"ms; the model's, the share of steps {F_TRUNC} did not rebuild times spec-mtpe-n2-r0's increase: "
          f"{fmt(model, '.3f')} ms")

    print("\n## Responses with the graphs off against on (described)")
    for g0 in [a for a in arms if split_env(parse(a)[0])[1] == "g0"]:
        on = stem(g0)
        same = total = 0
        for rep in blocks_of(cells):
            if (rep, g0) in cells and (rep, on) in cells:
                for t in use:
                    a_, b_r = row_of(cells, rep, g0, t), row_of(cells, rep, on, t)
                    total += 1
                    same += A.text(a_) == A.text(b_r) and a_["predicted_n"] == b_r["predicted_n"]
        print(f"- {g0} against {on}: the same text and token count in {same} of {total} requests")

    print("\n## Crashes by arm (described)")
    for line_ in f_crashes(data):
        print(f"- {line_}")
    p3 = pair_estimate(cells, "spec-mtpe-n2-g0", "spec-mtpe-n2", use, 0.95)
    return {"f": contrasts, "p3": p3, "p3_why": comparable("spec-mtpe-n2-g0", "spec-mtpe-n2", p3, fail, crashing_),
            "worth": worth, "est": {}, "ia": {}, "p6": None, "level": None}


def f_reading(contrasts) -> str:
    """The reading the registration's table gives for the two contrasts' verdicts."""
    g, r = contrasts["z_G"], contrasts["z_R"]
    if g["why"] or r["why"]:
        return "not decided: " + "; ".join(f"{n} not judged ({c['why']})" for n, c in (("z_G", g), ("z_R", r))
                                           if c["why"])
    return F_READING.get((g["word"], r["word"]), f"not decided (z_G {g['word']}, z_R {r['word']})")


def print_f1(v, fail, crashing_):
    """Phase F's verdicts, reading, decision and predictions."""
    contrasts = v["f"]
    print("\n## Verdicts")
    for arm in RUNS["f1"]["arms"]:
        if is_baseline(arm):
            continue
        if arm in fail:
            print(f"- {arm}: failing in this run (crashes in blocks {fail[arm]}); predictions not scored")
        elif arm in crashing_:
            print(f"- {arm}: crashing in this run, cause not separable from the host (crashes in blocks "
                  f"{crashing_[arm]}, an Xid 109 against its server among them and none against a "
                  f"baseline's); predictions not scored")
    for name, c in contrasts.items():
        print(f"- {name}: {c['word']}")
    reading = f_reading(contrasts)
    print("\n## Reading")
    print("| z_G | z_R | reading |")
    print("|---|---|---|")
    print(f"| {contrasts['z_G']['word']} | {contrasts['z_R']['word']} | {reading} |")
    print("\n## Decision")
    print(f"- {F_DECISION}")
    print(f"- what would have to change before truncation is tested again: "
          f"{F_CHANGE.get(reading, 'not decided by this run')}")

    print("\n## Predictions")
    g = contrasts["z_G"]
    if g["why"]:
        print(f"- 1. not scored: {g['why']}")
    else:
        part_a = g["word"] == "above 0"
        off = g["side"]["m"] if g["side"] else None
        part_b = off is not None and off <= F_P1_EXCESS
        print(f"- 1. z_G shown above 0, and {F_TRUNC}-g0's excess at most {F_P1_EXCESS} ms: "
              f"{'holds' if part_a and part_b else 'fails'}, both parts below")
        print(f"- 1a. z_G is shown above 0 ({g['e']['m']:.3f} ms, {pct(F_LEVEL)} % {g['e']['lo']:.3f} to "
              f"{g['e']['hi']:.3f}): {'holds' if part_a else 'fails'}")
        print(f"- 1b. {F_TRUNC}-g0's excess, point estimate {fmt(off, '.3f')} ms, at most {F_P1_EXCESS} ms: "
              f"{'holds' if part_b else 'fails'}")
    r = contrasts["z_R"]
    if r["why"]:
        print(f"- 2. not scored: {r['why']}")
    else:
        part_a = r["word"] == "below 0"
        inc = r["side"]["m"] if r["side"] else None
        part_b = inc is not None and inc <= F_P2_INCREASE
        print(f"- 2. z_R shown below 0, and spec-mtpe-n2-r0's rest above spec-mtpe-n2's by at most {F_P2_INCREASE} "
              f"ms: {'holds' if part_a and part_b else 'fails'}, both parts below")
        print(f"- 2a. z_R is shown below 0 ({r['e']['m']:.3f} ms, {pct(F_LEVEL)} % {r['e']['lo']:.3f} to "
              f"{r['e']['hi']:.3f}): {'holds' if part_a else 'fails'}")
        print(f"- 2b. spec-mtpe-n2-r0's rest less spec-mtpe-n2's, point estimate {fmt(inc, '.3f')} ms, at most "
              f"{F_P2_INCREASE} ms (read as: the difference's point estimate is at most {F_P2_INCREASE} ms, a "
              f"negative one included): {'holds' if part_b else 'fails'}")
    if v["p3_why"]:
        print(f"- 3. not scored: {v['p3_why']}")
    else:
        x = math.exp(v["p3"]["m"])
        print(f"- 3. spec-mtpe-n2-g0 runs at no less than {F_P3_RATIO:.2f} of spec-mtpe-n2 (decode-rate ratio, point "
              f"estimate {x:.4f}): {'holds' if x >= F_P3_RATIO else 'fails'}")


def judged(arm, est, fail, crashing_=None, blocked=None) -> bool:
    return (arm in est and est[arm]["blocks"] >= MIN_BLOCKS and arm not in fail
            and arm not in (crashing_ or {}) and arm not in (blocked or {}))


def direction(e) -> str:
    return "faster" if e["lo"] > 0 else "slower" if e["hi"] < 0 else "not shown"


def status(arm, est, fail, crashing_, blocked=None) -> str:
    """One arm's result in words: failing, crashing, not judged, or a direction."""
    if arm in fail:
        return "failing"
    if arm in crashing_:
        return "crashing, cause not separable from the host"
    if arm in (blocked or {}):
        return "not judged"
    if arm not in est:
        return "not judged"
    if est[arm]["blocks"] < MIN_BLOCKS:
        return "not judged"
    return direction(est[arm])


def print_verdicts(run, v, fail):
    """`fail` holds the arms reported as failing under the crash rule (applied in main)."""
    est = v["est"]
    xid = v.get("crashing") or {}
    blocked = v.get("blocked") or {}
    arms = v.get("arms") or list(est)
    where = "at its level" if run == "d3" else "in this run"
    print("\n## Verdicts")
    for arm in arms:
        if arm in fail:
            print(f"- {arm}: failing {where} (crashes in blocks {fail[arm]}); predictions not scored")
        elif arm in xid:
            print(f"- {arm}: crashing {where}, cause not separable from the host (crashes in blocks "
                  f"{xid[arm]}, an Xid 109 against its server among them and none against the "
                  f"baselines it is compared with); predictions not scored")
        elif arm in blocked:
            print(f"- {arm}: not judged: compared with {', '.join(blocked[arm])}, failing {where}")
        elif arm not in est:
            print(f"- {arm}: fewer than two counted blocks; not judged")
        elif est[arm]["blocks"] < MIN_BLOCKS:
            print(f"- {arm}: {est[arm]['blocks']} counted blocks, fewer than {MIN_BLOCKS}; not judged")
        elif direction(est[arm]) == "not shown":
            print(f"- {arm}: not shown different from no speculation")
        else:
            print(f"- {arm}: {direction(est[arm])} than no speculation")
    if run == "d3":
        for arm, one in D3_INTERACTIONS:
            e = v["ia"].get(arm)
            if not (e and e["blocks"] >= MIN_BLOCKS and judged(arm, est, fail, xid, blocked)
                    and judged(one, est, fail, xid, blocked)):
                print(f"- interaction {arm}: not judged")
            else:
                print(f"- interaction {arm}: "
                      f"{'below 1' if e['hi'] < 0 else 'above 1' if e['lo'] > 0 else 'not shown either way'}")

    def score(n, arms_, ok, text):
        if not all(judged(a, est, fail, xid, blocked) for a in arms_):
            print(f"- {n}. not scored: {', '.join(a for a in arms_ if not judged(a, est, fail, xid, blocked))} not "
                  f"judged, failing or crashing")
        else:
            print(f"- {n}. {text}: {'holds' if ok() else 'fails'}")

    print("\n## Predictions")
    if run == "d1":
        e7 = est.get("spec-mtpe-n7")
        score(1, ["spec-mtpe-n7"], lambda: est["spec-mtpe-n7"]["hi"] < 0
              and rounds_within(math.exp(est["spec-mtpe-n7"]["m"]), P1_RANGE),
              f"depth 7 slower, point estimate {estimate_text(math.exp(e7['m'])) if e7 else '-'} "
              f"(rounds to {round2(math.exp(e7['m'])) if e7 else '-'}) within {P1_RANGE[0]} to {P1_RANGE[1]}")
        score(2, ["ngram-cache"], lambda: est["ngram-cache"]["hi"] < 0, "ngram-cache slower")
        k = est.get("ngram-map-k4v-m8")
        score(3, ["ngram-map-k4v-m8"],
              lambda: k["lo90"] > math.log(1 - TOST_BOUND) and k["hi90"] < math.log(1 + TOST_BOUND),
              f"ngram-map-k4v within +/-2 %, two one-sided tests at 5 % (90 % interval "
              f"{fmt(math.exp(k['lo90']) if k else None, '.4f')} to {fmt(math.exp(k['hi90']) if k else None, '.4f')})")
        e = est.get("spec-ext-n4")
        score(4, ["spec-ext-n4"], lambda: e["hi"] < 0 and rounds_within(math.exp(e["m"]), P4_RANGE),
              f"external draft model slower, point estimate {estimate_text(math.exp(e['m'])) if e else '-'} "
              f"(rounds to {round2(math.exp(e['m'])) if e else '-'}) within {P4_RANGE[0]} to {P4_RANGE[1]}")
    elif run == "d2":
        score(5, ["spec-mtpe-n1-cap", "spec-mtpe-n2-cap"],
              lambda: est["spec-mtpe-n1-cap"]["lo"] > 0 and est["spec-mtpe-n2-cap"]["lo"] > 0,
              "with ignore_eos, depths 1 and 2 faster")
        p6 = v["p6"]
        if p6 is None or p6["blocks"] < MIN_BLOCKS:
            print(f"- 6. not scored: depth 4 and depth 2 with ignore_eos share "
                  f"{p6['blocks'] if p6 else 'fewer than two'} counted blocks, fewer than {MIN_BLOCKS}")
        else:
            score(6, ["spec-mtpe-n2-cap", "spec-mtpe-n4-cap"], lambda: p6["hi"] < 0,
                  f"with ignore_eos, depth 4 below depth 2 (one-sided 95 % upper bound "
                  f"{math.exp(p6['hi']):.4f})")
    else:
        score(7, ["spec-mtpe-n1", "spec-mtpe-n2"],
              lambda: est["spec-mtpe-n1"]["lo"] > 0 and est["spec-mtpe-n2"]["lo"] > 0,
              "one in flight, depths 1 and 2 faster")
        ia = v["ia"].get("spec-mtpe-n2-c8")
        if not (ia and ia["blocks"] >= MIN_BLOCKS and all(judged(a, est, fail, xid, blocked)
                                                           for a in ("spec-mtpe-n2", "spec-mtpe-n2-c8"))):
            print("- 8. not scored: depth 2 at one or eight in flight not judged, failing or crashing")
        else:
            print(f"- 8. depth 2's interaction at eight in flight below 1 (upper end "
                  f"{math.exp(ia['hi']):.4f}): {'holds' if ia['hi'] < 0 else 'fails'}")
    print("\n## The registration's table of conditions, this run's rows")
    print("| condition | qwen3.6: shown slower there? | here | same direction as qwen3.6 |")
    print("|---|---|---|---|")
    for cond, q36, r, arms_, compared in CONDITIONS:
        if r != run:
            continue
        here = [f"{a}: {status(a, est, fail, xid, blocked)}" for a in arms_]
        same = []
        for a in compared:
            s_ = status(a, est, fail, xid, blocked)
            same.append("yes" if s_ == "slower" else "no, the opposite" if s_ == "faster" else "-")
        print(f"| {cond} | {q36} | {'; '.join(here)} | {'; '.join(same) if same else '-'} |")


def gpu_snapshot(man: dict, snap) -> dict:
    """The runner's nvidia-smi snapshot as {field: value}, by the manifest's field list."""
    fields = [f.strip() for f in str(man.get("gpu_fields") or "").split(",")]
    vals = [v.strip() for v in str(snap or "").split(",")]
    return dict(zip(fields, vals)) if len(fields) == len(vals) else {}


def conditions(run_dir: Path, data: dict, man: dict, use: list[str]) -> None:
    """GPU state inside each counted arm-run's decode windows over the kept
    prompts (a_more.py's method), the attempt that ran before it, the card's
    temperature when the server started (the preceding arm's heat), and Xid lines."""
    tele = sorted(data.get("tele") or [], key=lambda x: x["t"])
    times = [x["t"] for x in tele]

    def between(t0, t1):
        return tele[bisect.bisect_left(times, t0):bisect.bisect_right(times, t1)]
    order = data.get("order") or []
    print("\n## Conditions per counted arm-run (described)")
    print("| block | arm | attempt | preceded by | GPU °C before its server started | samples in decode "
          "windows | SM MHz median | power W median | power-cap bit share | Xid against its server |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    xids = data["xids"]
    for (rep, arm), res in sorted(data["cells"].items()):
        attempt = data["counted_as"].get((rep, arm), "first")
        key = (rep, arm, attempt)
        i = order.index(key) if key in order else -1
        prev = "-" if i <= 0 else f"{order[i - 1][1]} (block {order[i - 1][0]}, {order[i - 1][2]})"
        off = (res.get("wall_clock") or {}).get("monotonic_offset_before")
        s_ = {}
        if off is not None:
            for r in res["rows"]:
                if r["tag"] not in use:
                    continue
                t1 = r["t_end"] + off
                for x in between(t1 - r["predicted_ms"] / 1000, t1):
                    s_[x["t"]] = x
        s_ = list(s_.values())
        before = gpu_snapshot(man, res.get("gpu_before")).get("temperature.gpu", "")
        nx = "-" if xids is None else ",".join(str(c) for _, p_, c, _ in xids if p_ == res.get("server_pid")) or "0"
        temp = before.split()[0] if before and before.split()[0].replace(".", "").isdigit() else "-"
        sm = "%.0f" % st.median(x["sm"] for x in s_) if s_ else "-"
        w = "%.1f" % st.median(x["w"] for x in s_) if s_ else "-"
        cap = "%.3f" % (sum(x["cap"] for x in s_) / len(s_)) if s_ else "-"
        print(f"| {rep} | {arm} | {attempt} | {prev} | {temp} | {len(s_)} | {sm} | {w} | {cap} | {nx} |")
    if xids:
        print("\nKernel Xid lines during the run:")
        for _, _, _, line in xids:
            print(f"- {line}")
    # what bench/quiet_host.py found outside the driver at the start and the end
    ha = read_text(run_dir / "HOST_ACTIVITY.txt")
    if ha is None:
        print("\nHost activity outside the driver: not checked (no HOST_ACTIVITY.txt; the check "
              "came after Phase D)")
    else:
        print("\nHost activity outside the driver (HOST_ACTIVITY.txt):")
        for line in ha.splitlines():
            if line.strip():
                print(f"- {line.strip()}")


def entry(argv: list[str]) -> int:
    try:
        if argv[:1] == ["--retries"]:
            for arm, rep in retries(Path(argv[2]), int(argv[1])):
                print(arm, rep)
            return 0
        return main(Path(argv[0]))
    except SystemExit:
        raise
    except Exception as e:                                   # noqa: BLE001
        # A defect in this file, not in the run: said as such, never as a verdict.
        # With --retries it goes to stderr: stdout is the list the driver reads.
        print(f"\nNo verdicts: the report itself failed (a defect in analysis/d_report.py): "
              f"{type(e).__name__}: {e}", file=sys.stderr if argv[:1] == ["--retries"] else sys.stdout)
        return 3


if __name__ == "__main__":
    sys.exit(entry(sys.argv[1:]))
