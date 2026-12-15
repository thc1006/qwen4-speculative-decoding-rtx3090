"""Phase N (Qwen4 against Qwen3.6, each without speculation and with MTP at depths 2 and 3, on one
upstream build): planning figures, predictions, and the section's text.

    python3 analysis/n_predictions.py > analysis/n_predictions_output.md
    python3 analysis/n_predictions.py --section

The second form prints PREREGISTRATION.md's "## Phase N:" section whole, up to its dated addenda;
the registration must be it, byte for byte.

Nothing here is measured. Every input is read from a file this repository commits, or is a figure
quoted below from another repository with its file and line; the script stops if a file lacks what
it reads or a run does not have the shape the figures assume. Every output is a derivation under the
assumptions stated with it, not evidence.

Inputs:

- Phase I's run, results/i1_20261212_075103, read with analysis/i_report.py's loader: the new file
  without speculation and at depths 2 and 3, streamed, responses of up to 2,048 tokens, on the
  #33778 build: the responses that ended with answer text, the texts of each arm across blocks and of
  the arms against each other, the per-prompt and pooled ratios, the terms by prompt and block, and
  the time of a request and an arm-run.
- Phase M's run, results/m1_20261210_164550, read with analysis/m_report.py's loader: the same arms at
  the 512-token cap, for the same figures there.
- The reports of Phases H, M and J (analysis/h_report_h1_20261209_021336.md,
  analysis/m_report_m1_20261210_164550.md, analysis/j_report_j1_20261213_055404.md): the effects of
  #33778 and of the new MTP head, and Phase J's prompt-processing times.
- docs/weights/n_files.json (analysis/diag/n_files.py): both model files' identifiers and what their
  GGUF headers and chat templates hold.
- The qwen3.6 repository (github.com/thc1006/qwen3.6-speculative-decoding-rtx3090) at commit
  869c5ea784961a1c8a76bda0f51a7ac1d36660c1: the figures in SIBLING_*, each with its file and line,
  copied from that commit. tests/test_n_predictions.py checks each against that commit when a clone
  of the repository is on the host.

In a git work tree the script refuses a run directory that holds a file git does not track or a
tracked file that was modified. Python 3 standard library only.
"""
from __future__ import annotations

import contextlib
import hashlib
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
import g_predictions as GP  # noqa: E402
import h_predictions as HP  # noqa: E402
import i_predictions as IP  # noqa: E402
import i_report as IR  # noqa: E402
import j2_predictions as J2  # noqa: E402
import k2_predictions as K2  # noqa: E402
import m_predictions as MP  # noqa: E402
import m_report as MR  # noqa: E402

RUN_I = "results/i1_20261212_075103"
RUN_M = "results/m1_20261210_164550"
H_REPORT = "analysis/h_report_h1_20261209_021336.md"
M_REPORT = "analysis/m_report_m1_20261210_164550.md"
J_REPORT = "analysis/j_report_j1_20261213_055404.md"
FILES = "docs/weights/n_files.json"
FILES_SCRIPT = "analysis/diag/n_files.py"
WEIGHTS = "docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json"
PROMPTS = "bench/prompts/h_prompts.jsonl"
PREREG = "PREREGISTRATION.md"
HEADING = "## Phase N: Qwen4 against Qwen3.6, with and without MTP, on one build"

# The build: upstream master at this commit, as `gh api repos/ggml-org/llama.cpp/commits/master` gave it
BUILD_COMMIT = "4897f076248f6198d9d1f0679f5c2219156f9aa8"
BUILD_DATE = "2026-12-14"
BUILD_TAG = "u4897f07"
BUILD_RECORD = "docs/builds/4897f0762-upstream.PROVENANCE.txt"   # written by the harness, not yet
# upstream changes the #33778 build lacks that bear on these models: (short commit, pull request, what)
UPSTREAM = (
    ("a105b1924", "#33702", "computes Qwen4's MTP `eh_proj` as one product over all streams and tokens"),
    ("a8fd0643e", "#33707", "fuses three of Qwen4's hyper-connection operations in CUDA"),
    ("e4a2ac751", "#34052", "fuses the hyper-connection pre and post weights in CUDA"),
    ("d820375bd", "#34164", "computes Qwen4's per-layer embedding convolution directly"),
    ("4f9c6e7bf", "#33868", "fuses steps of the Gated DeltaNet layers both models use, in CUDA"),
)

SUFFIX36, SUFFIX4 = "-qwen36", "-mtp1207"
DEPTHS = (2, 3)
MODELS = ("qwen36", "qwen4")
NAME = {"qwen36": "Qwen3.6", "qwen4": "Qwen4"}
SUFFIX = {"qwen36": SUFFIX36, "qwen4": SUFFIX4}


def arm(model: str, depth: int) -> str:
    """The arm of `model` at `depth` (0: no speculation) on this phase's build."""
    stem = "baseline" if depth == 0 else f"spec-mtpe-n{depth}"
    return f"{stem}-{BUILD_TAG}{SUFFIX[model]}"


ARMS = tuple(arm(m, d) for m in MODELS for d in (0, *DEPTHS))
I_ARM = {0: MP.NEW_BASE, **{d: MP.NEW[d] for d in DEPTHS}}     # Phase I's and M's arms on the new file
I_NOSTREAM = f"{MP.NEW[2]}-nostream"
Q4_FLAG = ["-ot", "per_layer_token_embd=CPU"]                  # Qwen4's per-layer token table
EFFORT = "Reasoning effort is set to high."                    # the system turn Qwen4's template writes

CAP = 2048
VOCAB_FILE, VOCAB_LINES, IGNORE_MERGES_LINE = "src/llama-vocab.cpp", (2609, 2616), 2615   # at BUILD_COMMIT
D2T_LOG = "QWEN MTP using d2t draft-vocab trim"   # what qwen35moe.cpp logs when it trims the draft vocabulary
PILOT_ACCEPT_SHARE = 0.5     # of Qwen4's acceptance over the pilot's prompts in Phase I, at the same depth
GSM8K_NUMBER = r"-?[\d,]*\.?\d+"                 # the last match in the answer text, commas removed
LATEX_COMMA = "{,}"                              # LaTeX's thousands comma, read as a comma
PY_OPEN, PY_CLOSE = r"^```python\s*$", r"^```\s*$"  # a fenced Python block's first and last line
# a user, network, mount and PID namespace of its own, its first process a child that dies with unshare
SANDBOX = "unshare -r -n -m -p -f --kill-child --mount-proc"
SANDBOX_COVERED = ("$HOME", "/tmp", "/dev/shm", "/run/user/<uid>")   # each under a read-only empty tmpfs
SANDBOX_WORK_MIB = 64
RLIMIT_AS_GIB, RLIMIT_NPROC, RLIMIT_FSIZE_MIB = 2, 64, 16
ANSWERS = "docs/prompts/n_answers.json"
ANSWERS_SCRIPT = "analysis/diag/n_answers.py"
README = "README.md"
CAP_M = MP.CAP                                 # 512, Phase M's
SEED = 20261225
BLOCKS = len(ARMS)                             # one 6 x 6 Williams square
BUDGET_H = 8.0
HANG_S = 120
MIN_SHARE = 0.75                               # of the blocks, with every request a comparison uses counted
MAX_OUT = 10                                   # prompts of 100 left out before a comparison is not judged
KN_SHARE = 0.01                                # judged (arm, prompt) pairs whose text may differ between blocks
PILOT_PROMPTS = 2
GRADE_TIMEOUT_S = 10
CUDA_MIB = 24123
MARGIN_MIB = 512

ALPHA = 0.05
Q1_LEVEL = 1 - ALPHA                           # one comparison
Q2_LEVEL = 1 - ALPHA / (len(MODELS) * len(DEPTHS))
CHOICE_ONE_SIDED = 1 - ALPHA / len(MODELS)     # Phase A's one-sided 95 %, Bonferroni over the two models
CHOICE_TWO_SIDED = 1 - 2 * ALPHA / len(MODELS)
Q3_LEVEL = 1 - ALPHA
Q4_LEVEL = 1 - ALPHA
WORTH = 1.01
NEAR = 0.98
VERDICT_P = 0.8                                # a direction is predicted where it is at least this likely
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten"}

# The qwen3.6 repository at SIBLING_COMMIT: (figure, file, line, what). Copied from that commit.
SIBLING_REPO = "github.com/thc1006/qwen3.6-speculative-decoding-rtx3090"
SIBLING_COMMIT = "869c5ea784961a1c8a76bda0f51a7ac1d36660c1"
# Each figure: (figure, file, line, what, context, column). `context` stands between the nearest heading
# above the line and the line itself, naming the run or the subject; `column`, when given, heads the table
# column the figure sits in. tests/test_n_predictions.py checks all three against the commit.
SIBLING_MTP2 = (      # Qwen3.6's MTP at depth 2 over no speculation, pooled decode rates
    ("+22.7 %", "README.md", 158, "run O2, Q8_0 head", "run O2", "change"),
    ("+22.1 %", "v4_audit_2026_08_25/README.md", 1170, "run M1, Q8_0 head, three repeats", "Run Q",
     "3 repeats (M1 / M4)"),
    ("+21.6 %", "v4_audit_2026_08_25/README.md", 1170, "run Q, Q8_0 head, five repeats", "Run Q", "5 repeats (run Q)"),
    ("+26.6 %", "v4_audit_2026_08_25/README.md", 1171, "run M4, Q4_K_M head, three repeats", "Run Q",
     "3 repeats (M1 / M4)"),
    ("+27.0 %", "v4_audit_2026_08_25/README.md", 1171, "run Q, Q4_K_M head, five repeats", "Run Q",
     "5 repeats (run Q)"),
)
SIBLING_OTHER = {     # name: (figure, file, line, context, column)
    "span_lo": ("+17.3 %", "README.md", 62, "DFlash", None),   # DFlash at depth 2, twelve times in a day
    "span_hi": ("+26.7 %", "README.md", 62, "DFlash", None),
    "base_low": ("103.3", "v4_audit_2026_08_25/README.md", 845, "Run M", "aggregate"),   # prompt included
    "n2": ("spec-mtp-n2", "v4_audit_2026_08_25/README.md", 841, "Run M", None),
    "n1": ("spec-mtp-n1", "v4_audit_2026_08_25/README.md", 843, "Run M", None),
    "n4": ("spec-mtp-n4", "v4_audit_2026_08_25/README.md", 844, "Run M", None),
    "n8": ("spec-mtp-n8", "v4_audit_2026_08_25/README.md", 846, "Run M", None),
    "n4_q": ("+2.0 %", "v4_audit_2026_08_25/README.md", 1173, "Run Q", "5 repeats (run Q)"),
    "acc2": ("78.4 %", "README.md", 158, "run O2", "acceptance"),
    "dflash2": ("+26.3 %", "README.md", 157, "run O2", "change"),
    "draft_best": ("65.5 %", "ERRATA.md", 659, "A10", None),
    "cap": ("300", "README.md", 40, "thinking-on", None),
    "prompts": ("the same ten prompts", "v4_audit_2026_08_25/README.md", 1087, "Runs P and R", None),
    "build": ("3737e4137", "README.md", 18, "controlled tier", None),
}
# what each run's own manifest.json records, under v4_audit_2026_08_25/data: (run, directory, key, value); the
# card's line ends with its power limit, its default and its maximum
SIBLING_WATTS = "350.00 W, 350.00 W, 350.00 W"
SIBLING_MANIFESTS = (
    ("M1", "matrix_M1_20260826_075816", "nvidia_smi", SIBLING_WATTS),
    ("M1", "matrix_M1_20260826_075816", "max_tokens", 300),
    ("Q", "matrix_Q_q8_20260826_110747", "nvidia_smi", SIBLING_WATTS),
    ("Q", "matrix_Q_q8_20260826_110747", "prompt_set", "v1"),
    ("Q", "matrix_Q_q8_20260826_110747", "n_prompts", 10),
    ("Q", "matrix_Q_q4km_20260826_110747", "nvidia_smi", SIBLING_WATTS),
    ("Q", "matrix_Q_q4km_20260826_110747", "n_prompts", 10),
    ("O2", "matrix_O2_latin_20260826_153711", "nvidia_smi", SIBLING_WATTS),
    ("O2", "matrix_O2_latin_20260826_153711", "n_prompts", 10),
)
SIBLING_DATA = "v4_audit_2026_08_25/data"

untracked_or_modified = HP.untracked_or_modified
read, grab = J2.read, J2.grab


def sha256(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def tracked_only(rel: str) -> None:
    bad = untracked_or_modified(rel)
    if bad:
        raise SystemExit(f"{rel}: holds files git does not track or that were modified "
                         f"({len(bad)}, first {bad[0]}); the planning figures read tracked results only")


def gain(s: str) -> float:
    """'+22.7 %' as the ratio 1.227."""
    m = re.fullmatch(r"([+-]\d+\.\d) %", s)
    if not m:
        raise SystemExit(f"{s!r} is not a change in per cent")
    return 1 + float(m.group(1)) / 100


# ------------------------------------------------------------- reading ----
def load_run(rel: str, mod, arms) -> tuple[dict, list, list, dict]:
    """A run's counted requests, {(arm, block, tag): row}, its prompt order and blocks, and the loader's
    data, after checking that every request of `arms` counted and no prompt was left out."""
    tracked_only(rel)
    data = mod.load(ROOT / rel)
    if data["problems"]:
        raise SystemExit(f"{rel}: its loader reports problems ({data['problems'][0]})")
    tab = mod.table(data["attempts"])
    rows = {k: a["row"] for k, a in tab.items()}
    order = list(data["order"])
    blocks = sorted({k[1] for k in rows})
    if blocks != list(range(mod.REPEATS)) or any((a, b, t) not in rows for a in arms for b in blocks for t in order):
        raise SystemExit(f"{rel}: the figures need every request of {', '.join(arms)} counted")
    if mod.left_out(tab):
        raise SystemExit(f"{rel}: prompts left out: {sorted(mod.left_out(tab))}")
    return rows, order, blocks, data


def load_i1():
    return load_run(RUN_I, IR, (*I_ARM.values(), I_NOSTREAM))


def load_m1():
    return load_run(RUN_M, MR, tuple(I_ARM.values()))


def files() -> dict:
    """docs/weights/n_files.json, checked: Qwen4's file is Phase M's new file as its record gives it, the
    Qwen3.6 file is an MTP file of qwen35moe, both open thinking, Qwen4's template alone writes its own
    system turn, and the two tokenizers are one."""
    r = json.loads(read(FILES))
    rec = json.loads(read(WEIGHTS))
    q4, q36 = r["qwen4"], r["qwen36"]
    if (q4["sha256"], q4["bytes"]) != (rec["new_oid"], rec["listing"][rec["new_rev"]][rec["path"]]["size"]):
        raise SystemExit(f"{FILES}: Qwen4's file is not the new file {WEIGHTS} records")
    if q4["architecture"] != "qwen4exp" or q36["architecture"] != "qwen35moe":
        raise SystemExit(f"{FILES}: the architectures are {q36['architecture']} and {q4['architecture']}")
    for k in MODELS:
        x = r[k]
        if x["nextn_predict_layers"] != 1 or not x["mtp_layer"] or "MTP layer" not in x["groups"]:
            raise SystemExit(f"{FILES}: {k} has no MTP layer")
        if not x["generation_opening"].rstrip("\n").endswith("<think>"):
            raise SystemExit(f"{FILES}: {k}'s template does not open thinking by default")
        if not re.fullmatch(r"[0-9a-f]{64}", x["sha256"]):
            raise SystemExit(f"{FILES}: {k}'s sha256 is not one")
    if f"<|im_start|>system\n{EFFORT}<|im_end|>" not in q4["rendered"] or EFFORT in q36["rendered"]:
        raise SystemExit(f"{FILES}: Qwen4's template does not write its own system turn, or Qwen3.6's does")
    if not r["same_tokenizer"]:
        raise SystemExit(f"{FILES}: the two files' tokenizers differ")
    return r


def bpw(g: dict) -> float:
    """Bits per weight of a group of tensors."""
    return 8 * g["bytes"] / g["elements"]


def report_figure(rel: str, pattern: str) -> float:
    return float(grab(rel, pattern).group(1))


# ------------------------------------------------------------ the runs ----
def text(r: dict) -> tuple[str, str]:
    return (r.get("reasoning_content") or "", r.get("content") or "")


def ended(r: dict) -> bool:
    """A response that ended by itself with answer text: finish_reason stop and content not empty."""
    return r.get("finish_reason") == "stop" and bool((r.get("content") or "").strip())


def per_prompt(rows, a, order, blocks, f) -> dict:
    """{tag: f's value} when it is the same in every block, else SystemExit."""
    out = {}
    for t in order:
        v = {f(rows[(a, b, t)]) for b in blocks}
        if len(v) != 1:
            raise SystemExit(f"{a} {t}: differs between blocks")
        out[t] = v.pop()
    return out


def estimate(rows, a, b, order, blocks) -> float:
    """Phase H's estimate with every request counted: the mean over prompts and blocks of the log ratio."""
    return math.exp(st.mean(D.rate(rows[(a, k, t)]) - D.rate(rows[(b, k, t)]) for t in order for k in blocks))


def pooled(rows, a, b, order, blocks) -> float:
    """Each arm's tokens over its decode time, summed over every request, a over b."""
    def one(x):
        rs = [rows[(x, k, t)] for t in order for k in blocks]
        return sum(r["predicted_n"] for r in rs) / sum(r["predicted_ms"] for r in rs)
    return one(a) / one(b)


def argv_of(data: dict, a: str) -> list[str]:
    """A Phase I server's flags after its binary, without -m, --host and --port, the same in every record."""
    seen = set()
    for (rnd, x, b), rec in data["records"].items():
        if x != a:
            continue
        for s in rec.get("servers") or []:
            v = s["argv"]
            i = next(k for k, y in enumerate(v) if y.endswith("/llama-server"))
            out, k = [], i + 1
            while k < len(v):
                if v[k] in ("-m", "--host", "--port"):
                    k += 2
                    continue
                out.append(v[k])
                k += 1
            seen.add(tuple(out))
    if len(seen) != 1:
        raise SystemExit(f"{RUN_I}: {a}'s servers ran {len(seen)} argvs, not one")
    return list(seen.pop())


def depth_argv(extra: list[str], depth: int) -> list[str]:
    """Depth 2's flags beyond the baseline's with `--spec-draft-n-max` set to `depth`."""
    return [str(depth) if k > 0 and extra[k - 1] == "--spec-draft-n-max" else x for k, x in enumerate(extra)]


def qwen36_argv(argv: list[str]) -> list[str]:
    """Qwen4's argv without the flag that places Qwen4's per-layer token table, which Qwen3.6 lacks."""
    i = next((k for k in range(len(argv) - 1) if argv[k:k + 2] == Q4_FLAG), None)
    if i is None:
        raise SystemExit(f"Phase I's argv lacks {' '.join(Q4_FLAG)}")
    return argv[:i] + argv[i + 2:]


# --------------------------------------------------------------- schedule ----
def schedule() -> list[list[str]]:
    """The runner's 6 x 6 Williams square over ARMS (bench/retest_runner.py, williams_square), its rows
    shuffled with random.Random(SEED)."""
    rows = [[ARMS[i] for i in r] for r in GP.williams(len(ARMS))]
    random.Random(SEED).shuffle(rows)
    return rows


def balance_problems(rows: list[list[str]]) -> list[str]:
    """Every arm takes every position once and every ordered pair of arms is adjacent once."""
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


def check_schedule(sched) -> None:
    bad = balance_problems(sched)
    if bad:
        raise SystemExit("the schedule is not balanced: " + "; ".join(bad))


def switches(sched) -> int:
    """Arm-runs whose model file differs from the arm-run before's, block 1's first one not counted."""
    seq = [a.endswith(SUFFIX36) for r in sched for a in r]
    return sum(x != y for x, y in zip(seq, seq[1:]))


# ------------------------------------------------------------ the rules ----
# The registered rules, for the report to apply as they stand here.
def min_blocks(blocks_run: int) -> int:
    """Blocks a prompt kept needs with every request a comparison uses counted: three quarters of those run."""
    return math.ceil(MIN_SHARE * blocks_run)


def verdict(lo: float, hi: float) -> str:
    """A two-sided interval on a ratio: faster (above 1), slower (below 1), or not shown."""
    return "faster" if lo > 1 else ("slower" if hi < 1 else "not shown")


def eligible(lo: float) -> bool:
    """More than 1 % faster: the interval's lower end above WORTH."""
    return lo > WORTH


def choose(est: dict, elig: dict, upper23: float | None) -> int:
    """A model's setting by Phase A's rule over depths 2 and 3: the reference is the eligible depth with the
    higher estimate against no speculation; depth 2 is chosen unless depth 3 is the reference and depth 2 is
    shown more than 2 % slower than it (the one-sided upper bound of depth 2 over depth 3, `upper23`, below
    NEAR). A depth not eligible takes no part; with neither eligible the setting is no speculation (0)."""
    ok = [d for d in DEPTHS if elig.get(d)]
    if not ok:
        return 0
    if len(ok) == 1:
        return ok[0]
    if est[3] <= est[2]:
        return 2
    return 3 if (upper23 is not None and upper23 < NEAR) else 2


def both(v1: str, v3: str) -> str | None:
    """The intersection-union reading of Q1 and Q3: a statement about both only when both agree."""
    if v1 == v3 and v1 in ("faster", "slower"):
        return v1
    return None


def kn_pair(texts: list, blocks_run: int) -> str:
    """One arm at one prompt: its counted requests' texts, one a block. "not judged" with fewer than
    min_blocks, "differs" when they are not all the same, else "same"."""
    if len(texts) < min_blocks(blocks_run):
        return "not judged"
    return "same" if len(set(texts)) == 1 else "differs"


def kn_holds(states: dict) -> bool | None:
    """The known negative over {arm: [each prompt's state]} for all six arms: None (not judged) when more
    than MAX_OUT prompts of an arm are not judged, else whether the judged (arm, prompt) pairs that differ
    are at most KN_SHARE of those judged."""
    if set(states) != set(ARMS):
        raise SystemExit(f"the known negative reads {sorted(states)}, not the six arms")
    if any(s.count("not judged") > MAX_OUT for s in states.values()):
        return None
    judged = [x for s in states.values() for x in s if x != "not judged"]
    return judged.count("differs") <= KN_SHARE * len(judged)


def gsm8k_numbers(content: str) -> list[float]:
    """Every match of GSM8K_NUMBER in the answer text, LaTeX's `{,}` read as a comma, commas removed."""
    out = []
    for x in re.findall(GSM8K_NUMBER, (content or "").replace(LATEX_COMMA, ",")):
        try:
            out.append(float(x.replace(",", "")))
        except ValueError:
            pass
    return out


def gsm8k_strict(content: str, answer: str) -> bool:
    """The strict reading: the answer text's last number is the dataset's answer."""
    n = gsm8k_numbers(content)
    return bool(n) and n[-1] == float(answer)


def gsm8k_lenient(content: str, answer: str) -> bool:
    """The lenient reading: the dataset's answer is among the answer text's numbers."""
    return float(answer) in gsm8k_numbers(content)


def python_blocks(content: str) -> list[str]:
    """The fenced Python blocks of the answer text: from a line PY_OPEN to the next line PY_CLOSE. A block
    never closed does not count, nor does a fence without the `python` label."""
    out, cur = [], None
    for line in (content or "").split("\n"):
        if cur is None:
            if re.match(PY_OPEN, line):
                cur = []
        elif re.match(PY_CLOSE, line):
            out.append("\n".join(cur))
            cur = None
        else:
            cur.append(line)
    return out


def defines(block: str, entry: str) -> bool:
    return re.search(rf"^\s*def {re.escape(entry)}\(", block, re.M) is not None


def humaneval_code(content: str, entry: str, task_prompt: str) -> str | None:
    """The code a response is graded on, before the task's test: the last Python block that defines the entry
    point, after the task prompt's import lines; if no block defines it, the last Python block appended to the
    task prompt; None without a Python block."""
    blocks = python_blocks(content)
    if not blocks:
        return None
    with_def = [b for b in blocks if defines(b, entry)]
    if with_def:
        imports = [x for x in task_prompt.split("\n") if re.match(r"(import|from) \S", x)]
        return "\n".join(imports + [with_def[-1]]) + "\n"
    return task_prompt + blocks[-1] + "\n"


def in_range(est: float, lo: float, hi: float) -> bool:
    """A range prediction: the point estimate rounded to two decimals, half up, within the rounded range."""
    return D.round2(lo) <= D.round2(est) <= D.round2(hi)


# ------------------------------------------------------------ variances ----
def doubled(c: dict) -> dict:
    return {**c, **{k: 2 * max(c[k], 0.0) for k in ("sp", "sb", "se")}}


def _beyond(mu: float, c: dict, P: int, B: int, t_of, edge: float, above: bool) -> float:
    """The probability that the estimate less (above) or plus (not above) t times its estimated standard error
    lies beyond log `edge`: the estimate normal about mu with the planning error s, and the estimated error s
    times the root of a chi-square over its Welch-Satterthwaite degrees of freedom, as a t interval's is,
    integrated over CHI_STEPS equal steps of its probability (analysis/k2_predictions.py's chi2_quantile)."""
    s_, df = HP.plan(c, P, B)
    t = t_of(df)
    total = 0.0
    for k in range(K2.CHI_STEPS):
        r = math.sqrt(K2.chi2_quantile((k + 0.5) / K2.CHI_STEPS, df) / df)
        if above:
            total += IP.phi((mu - t * s_ * r - math.log(edge)) / s_)
        else:
            total += 1 - IP.phi((math.log(edge) - t * s_ * r - mu) / s_)
    return total / K2.CHI_STEPS


def p_above(mu: float, c: dict, P: int, B: int, level: float, edge: float = 1.0) -> float:
    """P a two-sided interval at `level` lies above `edge`: 1 for "faster", WORTH for eligible."""
    return _beyond(mu, c, P, B, lambda df: A.t_quantile(1 - (1 - level) / 2, df), edge, True)


def p_near(mu: float, c: dict, P: int, B: int) -> float:
    """P depth 2 is not shown more than 2 % slower than depth 3 when its true log ratio to depth 3 is mu: its
    one-sided upper bound at CHOICE_ONE_SIDED at NEAR or above."""
    return _beyond(mu, c, P, B, lambda df: A.t_quantile(CHOICE_ONE_SIDED, df), NEAR, False)


# ------------------------------------------------------------ the text ----
WIDTH = J2.WIDTH
ITEM = J2.ITEM
MARKDOWN = J2.MARKDOWN
UNIT = re.compile(r"(\d) (%|h\b|s\b|ms\b|MiB\b|min\b|W\b|GB\b|pp\b|x \d)")
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
listed = J2.listed
prob = J2.prob
fform = J2.fform


def wrap(unit: str) -> str:
    """One paragraph or list item wrapped at WIDTH, a number and its unit on one line; no later line may
    start what Markdown reads as a list, heading, table row or quote."""
    if unit.startswith("#"):
        return unit
    m = ITEM.match(unit)
    pre = m.group(1) if m else ""
    body = unit[len(pre):]
    while True:
        new = UNIT.sub(lambda g: g.group(1) + " " + g.group(2).replace(" ", " "), body)
        if new == body:
            break
        body = new
    lines = textwrap.wrap(body, WIDTH, initial_indent=pre, subsequent_indent=" " * len(pre),
                          break_on_hyphens=False, break_long_words=False)
    for line in lines[1:]:
        if MARKDOWN.match(line[len(pre):]):
            raise SystemExit(f"a wrapped line reads as Markdown: {line[:30]!r}")
    return "\n".join(x.replace(" ", " ") for x in lines)


def render(units: list[str]) -> str:
    left = [u[:40] for u in units if re.search(r"\{[A-Za-z_]", u)]
    if left:
        raise SystemExit(f"a placeholder was left unfilled in the section: {left[0]!r}")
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


def lv(x: float) -> str:
    return MP.level(x)


def code(argv: list[str]) -> str:
    return "`" + " ".join(argv) + "`"


# ------------------------------------------------------------------ main ----
def main() -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sec = figures()
    out = buf.getvalue()
    missing = sorted(set(DECIMAL.findall(sec)) - set(DECIMAL.findall(out)))
    if missing:
        raise SystemExit(f"the section states decimals the output does not print: {missing}")
    sys.stdout.write(sec if "--section" in sys.argv[1:] else out)
    return 0


def figures() -> str:
    fl = files()
    q36, q4 = fl["qwen36"], fl["qwen4"]
    irows, order, iblocks, idata = load_i1()
    mrows, morder, mblocks, mdata = load_m1()
    if morder != order:
        raise SystemExit(f"{RUN_M} and {RUN_I} sent the prompts in different orders")
    P = len(order)
    meta = idata["meta"]
    n_req, crashes = [], 0
    for d, mod in ((mdata, MR), (idata, IR)):
        n_req.append(len(mod.table(d["attempts"])))
        crashes += sum(a["crash"] is not None for a in d["attempts"])
    if crashes:
        raise SystemExit("Phases M and I recorded crashes; the cost's sentence says they had none")
    v: dict = {"fl": fl, "P": P, "IB": len(iblocks), "MB": len(mblocks), "n_req": n_req}

    print("# Phase N: predictions and planning figures\n")
    print("Written by `analysis/n_predictions.py`. A derivation, not evidence; every input is named where it "
          "is read.\n")

    # ---- the files
    print(f"## The two files (`{FILES}`, written by `{FILES_SCRIPT}`)\n")
    print("| model | file | sha256 | bytes | revision | architecture | blocks | MTP layers | tensors | "
          "template opens the answer with |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in MODELS:
        x = fl[k]
        print(f"| {NAME[k]} | `{x['path']}` | `{x['sha256']}` | {x['bytes']:,} | {x['repo']} at {x['revision']} | "
              f"{x['architecture']} | {x['block_count']} | {x['nextn_predict_layers']} | {x['tensor_count']} | "
              f"`{x['generation_opening']!r}` |")
    print("\nBits per weight by group of tensors, over every split (Qwen4's second file holds the per-layer "
          "token table):\n")
    print("| group | Qwen3.6 bits per weight | Qwen3.6 types | Qwen4 bits per weight | Qwen4 types |")
    print("|---|---|---|---|---|")
    v["bpw"] = {}
    for g in sorted(set(q36["groups"]) | set(q4["groups"])):
        cells = []
        for k in MODELS:
            x = fl[k]["groups"].get(g)
            if x:
                v["bpw"][(k, g)] = bpw(x)
                cells.append(f"{bpw(x):.2f} | {', '.join(f'{t} {n}' for t, n in x['types'].items())}")
            else:
                cells.append(" | ")
        print(f"| {g} | " + " | ".join(cells) + " |")
    v["routed"] = {k: fl[k]["routed_experts_by_layer"] for k in MODELS}
    for k in MODELS:
        print(f"\n{NAME[k]}'s routed experts over its main layers, layers by type: "
              + "; ".join(f"{t}: " + ", ".join(f"{ty} {n}" for ty, n in c.items()) for t, c in v["routed"][k].items())
              + ".")
    v["mtp_types"] = {k: sorted({t["type"] for t in fl[k]["mtp_layer"]}) for k in MODELS}
    tk = q4["tokenizer"]
    print(f"\nThe tokenizers: {tk['model']}, {tk['tokens']:,} tokens and {tk['merges']:,} merges in both, the "
          f"token lists' sha256 {tk['tokens_sha256']} and the merges' {tk['merges_sha256']} the same; the "
          f"pre-tokenizers are named {q36['tokenizer']['pre']} and {tk['pre']}, which this phase's build maps to "
          f"one type (`{VOCAB_FILE}` {VOCAB_LINES[0]} to {VOCAB_LINES[1]} at {BUILD_COMMIT[:9]}), setting "
          f"`ignore_merges` for the second alone (line {IGNORE_MERGES_LINE}).")

    # ---- Phase I's servers
    ia, im, i3 = (argv_of(idata, I_ARM[d]) for d in (0, 2, 3))
    if im[:len(ia)] != ia or i3[:len(ia)] != ia:
        raise SystemExit(f"{RUN_I}: the MTP servers' argv does not extend the baseline's")
    if i3[len(ia):] != depth_argv(im[len(ia):], 3) or "--spec-draft-n-max" not in im[len(ia):]:
        raise SystemExit(f"{RUN_I}: depth 3's argv is not depth 2's with --spec-draft-n-max 3")
    v["argv_base"], v["argv_mtp"] = ia, im[len(ia):]
    v["argv36"] = qwen36_argv(ia)
    print("\n## Phase I's servers\n")
    print(f"Every server of `{I_ARM[0]}` in `{RUN_I}` ran, after the binary and without `-m`, `--host` and "
          f"`--port`: {code(ia)}; every one of `{I_ARM[2]}` added {code(v['argv_mtp'])}, and of `{I_ARM[3]}` the "
          f"same with `--spec-draft-n-max 3`. Without {code(Q4_FLAG)}: {code(v['argv36'])}.")

    # ---- the texts and the responses that ended
    print("\n## The texts, the responses that ended, and two ways of reading a ratio\n")
    print(f"`{RUN_I}` ({len(iblocks)} blocks, {CAP:,} tokens, streamed) and `{RUN_M}` ({len(mblocks)} blocks, "
          f"{CAP_M} tokens), the new file, {P} prompts, the #33778 build. A response ended when its "
          "`finish_reason` is stop and its answer text is not empty; each count below was the same in every "
          "block.\n")
    print("| run | arm | prompts whose text was the same in every block | prompts whose response ended | "
          "prompts whose text equals no speculation's in every block |")
    print("|---|---|---|---|---|")
    v["same"], v["ended"], v["equal_base"] = {}, {}, {}
    for run, rows, blocks in (("i", irows, iblocks), ("m", mrows, mblocks)):
        for d in (0, *DEPTHS):
            a = I_ARM[d]
            same = sum(len({text(rows[(a, b, t)]) for b in blocks}) == 1 for t in order)
            end = sum(per_prompt(rows, a, order, blocks, ended).values())
            eq = sum(all(text(rows[(a, b, t)]) == text(rows[(I_ARM[0], b, t)]) for b in blocks) for t in order)
            v["same"][(run, d)], v["ended"][(run, d)], v["equal_base"][(run, d)] = same, end, eq
            print(f"| {RUN_I if run == 'i' else RUN_M} | {a} | {same} | {end} | {'' if d == 0 else eq} |")
    if any(v["same"][(r, d)] != P for r in ("i", "m") for d in (0, *DEPTHS)):
        raise SystemExit("an arm's text differs between blocks in Phase I or M: the determinism the known "
                         "negative rests on does not hold there")
    kinds = sorted({meta[t]["kind"] for t in order})
    v["ended_kind"] = {(d, k): sum(per_prompt(irows, I_ARM[d], order, iblocks, ended)[t] for t in order
                                   if meta[t]["kind"] == k) for d in (0, 2) for k in kinds}
    print("\nIn Phase I, ended by kind (no speculation / depth 2): "
          + "; ".join(f"{k} {v['ended_kind'][(0, k)]} / {v['ended_kind'][(2, k)]}" for k in kinds) + ".")
    v["est_i"] = {d: estimate(irows, I_ARM[d], I_ARM[0], order, iblocks) for d in DEPTHS}
    v["est_m"] = {d: estimate(mrows, I_ARM[d], I_ARM[0], order, mblocks) for d in DEPTHS}
    v["pool_i"] = {d: pooled(irows, I_ARM[d], I_ARM[0], order, iblocks) for d in DEPTHS}
    v["pool_m"] = {d: pooled(mrows, I_ARM[d], I_ARM[0], order, mblocks) for d in DEPTHS}
    v["est_23_i"] = estimate(irows, I_ARM[2], I_ARM[3], order, iblocks)
    v["pilot_acc"] = {}
    for d in DEPTHS:
        rs = [irows[(I_ARM[d], b, t)] for b in iblocks for t in order[:PILOT_PROMPTS]]
        v["pilot_acc"][d] = sum(r["draft_n_accepted"] for r in rs) / sum(r["draft_n"] for r in rs)
    v["acc_all"] = {d: sum(irows[(I_ARM[d], b, t)]["draft_n_accepted"] for b in iblocks for t in order)
                    / sum(irows[(I_ARM[d], b, t)]["draft_n"] for b in iblocks for t in order) for d in DEPTHS}
    for d in DEPTHS:
        print(f"\nDepth {d} over no speculation, Phase H's estimator (the mean of per-request log ratios, a "
              f"geometric mean over prompts): {v['est_i'][d]:.4f} in Phase I and {v['est_m'][d]:.4f} in Phase M. "
              f"Pooled, each arm's tokens over its decode time summed over every request: {v['pool_i'][d]:.4f} and "
              f"{v['pool_m'][d]:.4f}.")
    print("\nAcceptance, drafted tokens accepted over drafted, in Phase I: "
          + "; ".join(f"depth {d} {v['acc_all'][d]:.3f} over every request and {v['pilot_acc'][d]:.3f} over the first "
                      f"{PILOT_PROMPTS} prompts, {PILOT_ACCEPT_SHARE} of which is {PILOT_ACCEPT_SHARE * v['pilot_acc'][d]:.3f}"
                      for d in DEPTHS) + ".")
    ans = json.loads(read(ANSWERS))
    if (sorted(ans["gsm8k"]) != sorted(t for t in order if meta[t]["kind"] == "math")
            or sorted(ans["humaneval"]) != sorted(t for t in order if meta[t]["kind"] == "code")):
        raise SystemExit(f"{ANSWERS}: not the ten math and the ten code prompts")
    v["grade"], v["disagree"] = {}, {}
    for d in (0, *DEPTHS):
        c = {t: irows[(I_ARM[d], iblocks[0], t)].get("content") or "" for t in (*ans["gsm8k"], *ans["humaneval"])}
        strict = [t for t, a in ans["gsm8k"].items() if gsm8k_strict(c[t], a)]
        le = [t for t, a in ans["gsm8k"].items() if gsm8k_lenient(c[t], a)]
        blocks_ = {t: python_blocks(c[t]) for t in ans["humaneval"]}
        last = sum(bool(b) and defines(b[-1], ans["humaneval"][t]) for t, b in blocks_.items())
        some = sum(any(defines(x, ans["humaneval"][t]) for x in b) for t, b in blocks_.items())
        other = sum(len(re.findall(r"^```", c[t], re.M)) - 2 * len(blocks_[t]) for t in ans["humaneval"])
        v["grade"][d] = {"strict": len(strict), "lenient": len(le), "last": last, "some": some, "other": other}
        v["disagree"][d] = sorted(set(le) ^ set(strict))
    print(f"\nPhase I's responses under the grading's readings (`{ANSWERS}`, written by `{ANSWERS_SCRIPT}`; each "
          "arm's text was the same in every block). No code is run here.\n")
    print("| arm | GSM8K strict, of 10 | GSM8K lenient | the readings disagree at | HumanEval: the last Python "
          "block defines the entry point, of 10 | some Python block does | fences outside Python blocks |")
    print("|---|---|---|---|---|---|---|")
    for d in (0, *DEPTHS):
        g = v["grade"][d]
        print(f"| {I_ARM[d]} | {g['strict']} | {g['lenient']} | {', '.join(v['disagree'][d])} | {g['last']} | "
              f"{g['some']} | {g['other']} |")
    print(f"\nDepth 2 over depth 3 in Phase I: {v['est_23_i']:.4f}. The pooled ratio weighs each prompt by its "
          "decode time and the per-prompt estimate weighs each prompt alike; in both runs the pooled one is "
          "the lower.")

    # ---- the effects of earlier changes, and Phase J's prompt processing
    v["h33778"] = report_figure(H_REPORT, r"^\| effect \| depth 2 \| \d+ \| \d+ \| ([0-9.]+) \|")
    v["head"] = {d: report_figure(M_REPORT, rf"^\| head \| depth {d} \| \d+ \| \d+ \| ([0-9.]+) \|") for d in DEPTHS}
    v["j_pp"] = {k: [float(x) for x in grab(J_REPORT, rf"^- {re.escape(k)}: 65,536: ([0-9.]+); 113,664: ([0-9.]+)$")
                     .groups()] for k in (I_ARM[0], I_ARM[2])}
    print("\n## Earlier effects of one change on MTP's gain, and Phase J's prompt processing\n")
    print(f"Phase M's new MTP head over the old one (`{M_REPORT}`), a difference in differences: "
          + ", ".join(f"depth {d} {v['head'][d]:.4f}" for d in DEPTHS)
          + f". Phase H's #33778 effect at depth 2 (`{H_REPORT}`): {v['h33778']:.4f}.")
    print(f"Phase J's prompt processing, mean over counted requests (`{J_REPORT}`): no speculation "
          f"{v['j_pp'][I_ARM[0]][0]} and {v['j_pp'][I_ARM[0]][1]} s at 65,536 and 113,664 tokens, depth 2 "
          f"{v['j_pp'][I_ARM[2]][0]} and {v['j_pp'][I_ARM[2]][1]} s.")

    # ---- the qwen3.6 repository
    print(f"\n## The qwen3.6 repository's figures ({SIBLING_REPO} at {SIBLING_COMMIT})\n")
    print("| figure | file | line | what |")
    print("|---|---|---|---|")
    for g, f, ln, what, *_ in SIBLING_MTP2:
        print(f"| MTP depth 2 {g} | {f} | {ln} | {what} |")
    for k, (g, f, ln, *_) in SIBLING_OTHER.items():
        print(f"| {k} {g} | {f} | {ln} | |")
    sg = sorted(gain(g) for g, *_ in SIBLING_MTP2)
    spread = gain(SIBLING_OTHER["span_hi"][0]) / gain(SIBLING_OTHER["span_lo"][0])
    v.update(sg_lo=sg[0], sg_hi=sg[-1], sg_n=len(sg), spread=spread)
    v["pp_ratio"] = sorted((v["est_i"][2] / v["pool_i"][2], v["est_m"][2] / v["pool_m"][2]))
    v["q36_lo"] = sg[0] / spread
    v["q36_hi"] = sg[-1] * v["pp_ratio"][1] * spread
    print(f"\nIts {len(sg)} measurements of Qwen3.6's MTP at depth 2 against no speculation, pooled decode rates, "
          f"run from {sg[0]:.3f} to {sg[-1]:.3f}, on Qwen3.6-35B-A3B UD-Q4_K_XL with a head exported and quantised "
          f"apart (Q8_0 or Q4_K_M), build {SIBLING_OTHER['build'][0]}, every response cut at "
          f"{SIBLING_OTHER['cap'][0]} tokens, ten prompts, a power limit of {SIBLING_WATTS.split(',')[0]} in each "
          f"run's manifest ({listed(sorted({r for r, *_ in SIBLING_MANIFESTS}))}), on another RTX 3090 and "
          f"host. Its DFlash at depth 2 measured twelve times in a day spanned {SIBLING_OTHER['span_lo'][0]} to "
          f"{SIBLING_OTHER['span_hi'][0]}, a factor of {spread:.4f}. Here, at depth 2 on the new file, the "
          f"per-prompt estimate over the pooled ratio was {v['pp_ratio'][1]:.4f} in Phase I and "
          f"{v['pp_ratio'][0]:.4f} in Phase M, measured for Qwen4 alone. The range's high end times the larger of "
          f"those, its low end as it is, both widened by the spread: {v['q36_lo']:.4f} to {v['q36_hi']:.4f}.")

    # ---- Qwen4's ranges, widened by the build change
    widen = {2: max(v["head"][2], v["h33778"]), 3: v["head"][3]}
    v["widen"] = widen
    v["q4_rng"] = {d: (min(v["est_i"][d], v["est_m"][d]) / widen[d], max(v["est_i"][d], v["est_m"][d]) * widen[d])
                   for d in DEPTHS}
    v["est_23_m"] = estimate(mrows, I_ARM[2], I_ARM[3], order, mblocks)
    v["widen23"] = max(v["head"][3] / v["head"][2], v["head"][2] / v["head"][3])
    v["rng23"] = (min(v["est_23_i"], v["est_23_m"]) / v["widen23"], max(v["est_23_i"], v["est_23_m"]) * v["widen23"])
    print("\n## Qwen4's ranges on the new build\n")
    print("Each depth's ratio to no speculation in Phases M and I, widened on each side by the largest change "
          "in that depth's ratio one change has made here (the new head, Phase M, or #33778, Phase H): "
          + "; ".join(f"depth {d} by {widen[d]:.4f}, {v['q4_rng'][d][0]:.4f} to {v['q4_rng'][d][1]:.4f}"
                      for d in DEPTHS) + f". Depth 2 over depth 3, {v['est_23_m']:.4f} in Phase M and "
          f"{v['est_23_i']:.4f} in Phase I, widened by the new head's shift of that ratio, {v['widen23']:.4f}: "
          f"{v['rng23'][0]:.4f} to {v['rng23'][1]:.4f}.")

    # ---- variances
    pc = {d: IP.components(irows, I_ARM[d], I_ARM[0], order, iblocks) for d in DEPTHS}
    d23 = IP.components(irows, I_ARM[2], I_ARM[3], order, iblocks)
    kn = IP.components(irows, I_ARM[2], I_NOSTREAM, order, iblocks)
    dd = doubled(pc[2])
    v.update(pc=pc, d23=d23, kn=kn, dd=dd)
    print("\n## Planning variances\n")
    print(f"From `{RUN_I}`, whole responses, {P} prompts, {len(iblocks)} blocks; negative components taken as 0.\n")
    print("| key | contrast | estimate | s2_prompt | s2_block | s2_resid |")
    print("|---|---|---|---|---|---|")
    for k, what, c in (("PC2", "depth 2 against no speculation", pc[2]),
                       ("PC3", "depth 3 against no speculation", pc[3]),
                       ("D23", "depth 2 against depth 3", d23),
                       ("N2", "depth 2 streamed against not streamed (Phase I's known negative)", kn),
                       ("2 PC2", "PC2's terms doubled", dd)):
        print(f"| {k} | {what} | {math.exp(c['m']):.4f} | {c['sp']:.3e} | {c['sb']:.3e} | {c['se']:.3e} |")
    print("\nStand-ins: no Qwen3.6 request has run on this host. Each model's depth against its baseline takes "
          "PC2 or PC3, its choice D23; a comparison of the two models, whose texts differ, takes PC2's terms, the "
          "comparison of two arms with different texts measured at 2,048 tokens; the difference of the gains "
          "adds two such contrasts as if independent, 2 PC2. N2, two servers with the same text, is a floor.\n")
    comps = (("Q1, no speculation", Q1_LEVEL, pc[2]), ("Q2, depth 2", Q2_LEVEL, pc[2]),
             ("Q2, depth 3", Q2_LEVEL, pc[3]), ("the choice, depth 2 over depth 3", CHOICE_TWO_SIDED, d23),
             ("Q3, at the settings", Q3_LEVEL, pc[2]), ("Q4, the difference of the gains", Q4_LEVEL, dd),
             ("floor, N2", Q1_LEVEL, kn))
    print(f"| comparison | level | half-width, B = {BLOCKS} | detects with probability {HP.POWER:.2f} |")
    print("|---|---|---|---|")
    v["hw"] = {}
    for name, lvl, c in comps:
        hw = HP.half_width(c, P, BLOCKS, lvl)
        v["hw"][name] = hw
        print(f"| {name} | {lv(lvl)} % | {HP.pct(hw)} | {HP.pct(HP.mde(c, P, BLOCKS, lvl))} |")
    v["thr23"] = NEAR * math.exp(-v["hw"]["the choice, depth 2 over depth 3"])
    print(f"\nDepth 2 is shown more than 2 % slower than depth 3 when its estimate is below about {v['thr23']:.4f}: "
          f"its one-sided {lv(CHOICE_ONE_SIDED)} % upper bound below {NEAR}.")

    # ---- schedule and cost
    sched = schedule()
    check_schedule(sched)
    v["sched"], v["switches"] = sched, switches(sched)
    print("\n## The schedule\n")
    print(f"One 6 x 6 Williams square, the runner's rows over {', '.join(ARMS)}, its rows shuffled with "
          f"`random.Random({SEED})`: every arm takes every position once and every ordered pair of arms is "
          "adjacent once.\n")
    print("| block | arms in order |")
    print("|---|---|")
    for i, r in enumerate(sched):
        print(f"| {i + 1} | {', '.join(r)} |")
    print(f"\nThe model file changes {v['switches']} times between consecutive arm-runs over the six blocks.")

    over, _, _ = J2.overhead(RUN_I, irows, idata)
    rec = json.loads(read(WEIGHTS))
    v["files_gb"] = (q36["bytes"] + q4["bytes"] + rec["shard2_link"]["size"]) / 1e9
    v["ram_gib"] = int(grab(README, r"^\| Host \| .*?, (\d+) GiB RAM,").group(1))
    t = {}
    for d in (0, *DEPTHS):
        rs = [irows[(I_ARM[d], b, tg)] for b in iblocks for tg in order]
        t[d] = {"wall": st.mean(r["wall_ms"] for r in rs) / 1000, "n": st.mean(r["predicted_n"] for r in rs),
                "dec": st.mean(r["predicted_ms"] for r in rs) / 1000}
        t[d]["extra"] = t[d]["wall"] - t[d]["dec"]
        t[d]["run_min"] = (P * t[d]["wall"] + over) / 60
    v["t"], v["over"] = t, over
    base_low = float(SIBLING_OTHER["base_low"][0])
    rate36 = {0: base_low, **{d: base_low * v["q36_lo"] for d in DEPTHS}}
    mid36 = {d: (P * (t[d]["n"] / rate36[d] + t[d]["extra"]) + over) / 60 for d in (0, *DEPTHS)}
    hi36 = {d: (P * (CAP / rate36[d] + t[d]["extra"]) + over) / 60 for d in (0, *DEPTHS)}
    q4_min = sum(t[d]["run_min"] for d in (0, *DEPTHS))
    bounds = {"low": q4_min * 2, "middle": q4_min + sum(mid36.values()), "high": q4_min + sum(hi36.values())}
    v.update(mid36=mid36, hi36=hi36, run_h={k: BLOCKS * x / 60 for k, x in bounds.items()})
    print("\n## Cost\n")
    print(f"From `{RUN_I}`: an arm-run took {over:.1f} s beyond its requests. On average a request of no "
          f"speculation took {t[0]['wall']:.2f} s and generated {t[0]['n']:.0f} tokens, an arm-run "
          f"{t[0]['run_min']:.1f} min; at depth 2 {t[2]['wall']:.2f} s, {t[2]['n']:.0f} tokens, "
          f"{t[2]['run_min']:.1f} min; at depth 3 {t[3]['wall']:.2f} s, {t[3]['n']:.0f} tokens, "
          f"{t[3]['run_min']:.1f} min. Nothing has measured Qwen3.6's file here. Its arms are bounded three ways: "
          "low, as long and as fast as Qwen4's arm of the same setting on the #33778 build; middle, as long as "
          f"those, at the qwen3.6 repository's lowest rate without speculation, {base_low} tok/s (run M1's "
          "aggregate, prompt processing included, on a larger file of Qwen3.6), and with MTP at that rate times "
          f"the low end of Qwen3.6's range, {v['q36_lo']:.4f}; high, every response running to {CAP:,} tokens at "
          f"those rates: {mid36[0]:.1f}, {mid36[2]:.1f} and {mid36[3]:.1f} min an arm-run in the middle and "
          f"{hi36[0]:.1f}, {hi36[2]:.1f} and {hi36[3]:.1f} min high.\n")
    print("| bound | a block, min | six blocks, h |")
    print("|---|---|---|")
    for k, x in bounds.items():
        print(f"| {k} | {x:.1f} | {v['run_h'][k]:.2f} |")
    print(f"\nThe two models' files hold {v['files_gb']:.1f} GB together; the host has {v['ram_gib']} GiB of "
          f"memory (`{README}`).")
    print(f"\nA second square would take as long again, {2 * v['run_h']['low']:.2f} h even at the low bound, past "
          f"the {BUDGET_H:.0f} h aimed for, so one square is registered. Loading a file not in the page cache "
          "adds to an arm-run's start and is not in these figures.")
    if 2 * v["run_h"]["low"] <= BUDGET_H:
        raise SystemExit("a second square fits the budget at the low bound: the design is not the registered one")

    # ---- probabilities, each at both ends of its range; a direction or setting is predicted only where it
    # is at least VERDICT_P likely at both
    print("\n## Probabilities\n")
    print(f"Each at both ends of its range, {BLOCKS} blocks; the standard error an interval uses is itself an "
          "estimate, and is drawn as one.\n")
    pr = {}
    for d in DEPTHS:
        pr[("q4", d)] = [p_above(math.log(x), pc[d], P, BLOCKS, Q2_LEVEL, WORTH) for x in v["q4_rng"][d]]
    pr[("q36", 2)] = [p_above(math.log(x), pc[2], P, BLOCKS, Q2_LEVEL, WORTH) for x in (v["q36_lo"], v["q36_hi"])]
    pr["choice"] = [p_near(math.log(x), d23, P, BLOCKS) for x in v["rng23"]]
    v["q4d_rng"] = (v["q4_rng"][2][0] / v["q36_hi"], v["q4_rng"][2][1] / v["q36_lo"])
    pr["q4d"] = [p_above(math.log(x), dd, P, BLOCKS, Q4_LEVEL) for x in v["q4d_rng"]]
    v["pr"] = pr
    v["ok"] = {k: min(x) >= VERDICT_P for k, x in pr.items()}
    for d in DEPTHS:
        print(f"Qwen4 at depth {d}, {v['q4_rng'][d][0]:.4f} to {v['q4_rng'][d][1]:.4f}: more than "
              f"{100 * (WORTH - 1):.0f} % faster (the lower end above {WORTH}) with probability "
              f"{prob(pr[('q4', d)][0])} and {prob(pr[('q4', d)][1])}.")
    print(f"Qwen3.6 at depth 2, {v['q36_lo']:.4f} to {v['q36_hi']:.4f}: {prob(pr[('q36', 2)][0])} and "
          f"{prob(pr[('q36', 2)][1])}.")
    print(f"Qwen4's choice, depth 2 over depth 3 from {v['rng23'][0]:.4f} to {v['rng23'][1]:.4f}: depth 2 not shown "
          f"more than 2 % slower, and chosen, with probability {prob(pr['choice'][0])} and {prob(pr['choice'][1])}.")
    print(f"Q4 with both settings at depth 2, the ratio of the gains from {v['q4d_rng'][0]:.4f} to "
          f"{v['q4d_rng'][1]:.4f}: shown above 1 with probability {prob(pr['q4d'][0])} and {prob(pr['q4d'][1])}.")
    print(f"\nA direction or a setting is predicted only where it is at least {VERDICT_P} likely at both ends.")
    preds = predictions(v)
    print("\n## Predictions, as registered\n")
    print("\n".join(preds))
    return section(v, preds)


def predictions(v: dict) -> list[str]:
    """The registered list: each range always, each direction or setting only where `v["ok"]` holds it."""
    worth = f"{100 * (WORTH - 1):.0f} %"
    r, ok = v["q4_rng"], v["ok"]
    q4 = (f"depths 2 and 3 are each more than {worth} faster than no speculation, depth 2"
          if ok[("q4", 2)] and ok[("q4", 3)] else "whether depths 2 and 3 are more than "
          f"{worth} faster than no speculation is not predicted; depth 2")
    return [
        "1. The known negative holds: no arm's text for a prompt differs between blocks beyond the share "
        "allowed.",
        f"2. Q2, Qwen4: {q4} rounds to {span(*r[2])} and depth 3 to {span(*r[3])}.",
        "3. Qwen4's setting by Phase A's rule is depth 2." if ok["choice"] else
        f"3. Qwen4's setting is not predicted: depth 2 over depth 3 rounds to {span(*v['rng23'])}.",
        f"4. Q2, Qwen3.6: depth 2 is more than {worth} faster than no speculation, rounding to "
        f"{span(v['q36_lo'], v['q36_hi'])}." if ok[("q36", 2)] else
        f"4. Q2, Qwen3.6: depth 2 over no speculation rounds to {span(v['q36_lo'], v['q36_hi'])}; whether it is "
        f"more than {worth} faster is not predicted.",
        f"5. Q4, if both settings are depth 2: Qwen4's gain over Qwen3.6's rounds to {span(*v['q4d_rng'])}"
        + (", and is shown larger." if ok["q4d"] else "; its direction is not predicted."),
        "6. Q1 and Q3: no direction is predicted, nor Qwen3.6's gain at depth 3 or its setting.",
    ]


def section(v: dict, preds: list[str]) -> str:
    fl, P = v["fl"], v["P"]
    q36, q4 = fl["qwen36"], fl["qwen4"]
    rec = json.loads(read(WEIGHTS))
    second = (f"`models/{rec['shard2_link']['new']}`, whose sha256 is "
              f"`{rec['listing'][rec['old_rev']][rec['shard2_link']['old']]['oid']}` and size "
              f"{rec['shard2_link']['size']:,} bytes")
    sib = SIBLING_OTHER
    srcs = "; ".join(f"{g} ({f} {ln}, {what})" for g, f, ln, what, *_ in SIBLING_MTP2)
    t, hw, rh, bp = v["t"], v["hw"], v["run_h"], v["bpw"]
    end = v["ended"]
    mt36, mt4 = v["mtp_types"]["qwen36"], v["mtp_types"]["qwen4"]
    rt36, rt4 = v["routed"]["qwen36"], v["routed"]["qwen4"]
    minb = min_blocks(BLOCKS)
    worth = f"{100 * (WORTH - 1):.0f} %"
    a36 = {d: arm("qwen36", d) for d in (0, *DEPTHS)}
    a4 = {d: arm("qwen4", d) for d in (0, *DEPTHS)}
    ups = "; ".join(f"{c} ({pr}), which {what}" for c, pr, what in UPSTREAM)
    eq_i, eq_m = v["equal_base"][("i", 2)], v["equal_base"][("m", 2)]
    jb, j2 = v["j_pp"][I_ARM[0]], v["j_pp"][I_ARM[2]]
    g = v["grade"]
    units = [
        HEADING,
        "Registered 2026-12-15, after the results of Phases M, I and J and before Phase K's were added to this "
        "file, and before any Phase N data: no Phase N run, smoke test or pilot had taken place when this was "
        "first committed, no Qwen3.6 file had been loaded on this host, and the build below had not been made "
        "here. The harness is written after this text; what it must do is listed under \"What the harness must "
        "do\". Every planning figure below is printed by `analysis/n_predictions.py`, whose output is "
        "`analysis/n_predictions_output.md`, and `python3 analysis/n_predictions.py --section` prints this "
        "section whole. What the two model files hold is read from their GGUF headers by "
        f"`{FILES_SCRIPT}`, whose record is `{FILES}`. Any later revision is listed at the end of this section "
        "with what had run by then.",
        "**Why.** Every phase so far measured Qwen4-35B-A3B alone. Its predecessor, Qwen3.6-35B-A3B, was "
        f"measured on another RTX 3090 and host by the qwen3.6 repository ({SIBLING_REPO}, cited here at commit "
        f"{SIBLING_COMMIT}), with another build, file and workload. This phase asks how the two models compare "
        "on this host, on current llama.cpp, each without speculation and with MTP.",
        "**Questions.** On one build, one request at a time, thinking on, streamed, at stock clocks and 420 W, "
        f"on Phase H's {P} prompts with responses of up to {CAP:,} tokens:",
        "1. Q1: Qwen4's decode rate against Qwen3.6's, both without speculation.",
        f"2. Q2: within each model, MTP at depths {DEPTHS[0]} and {DEPTHS[1]} against the same model without "
        "speculation, and each model's setting by Phase A's rule over the two depths.",
        "3. Q3: Qwen4 at its setting against Qwen3.6 at its setting.",
        "4. Q4: the difference of the two models' MTP gains at their settings, a difference in differences. It "
        "compares these two files' MTP layers, which unsloth quantised differently (\"The files\"), not the two "
        "models' heads at equal precision.",
        "None of the answers changes a setting of later phases (Decision).",
        "**The build.** Upstream llama.cpp at commit "
        f"{BUILD_COMMIT} ({BUILD_DATE}), as `gh api repos/ggml-org/llama.cpp/commits/master` gave it, for every "
        "arm of both models; not the #33778 build of Phases H to K. The comparison is meant for current "
        "software, and the #33778 build lacks upstream changes made for these models since, among them "
        f"{ups}. This commit holds #33778 and every flag of the argv below, read in `common/arg.cpp` at it, and "
        "`src/models/qwen35moe.cpp` at it builds Qwen3.6's MTP graph, so `--spec-type draft-mtp` applies to both "
        "files; the load pilot is the first run of either. The harness builds it with Phase H's build steps "
        f"and writes its record, `{BUILD_RECORD}`, before the pilot; a dated addendum to this section gives the "
        "record's sha256 and the build's tree, and the driver reads them from there and refuses without them. "
        "Earlier phases' decisions stand as made on the #33778 build. This phase's Qwen4 rates are not "
        "Phase I's: the build differs, and the two are set side by side only as described below. The results "
        "describe this build; a later build may change each model's rates differently. One reading the build "
        "change may bear on, untested here: Phase J's MTP arms took longer to process the prompt than its "
        f"baseline, {j2[1]} against {jb[1]} s at 113,664 tokens and {j2[0]} against {jb[0]} s at 65,536 "
        f"(`{J_REPORT}`), and a105b1924, absent from that build, changes how Qwen4's MTP layer handles many "
        "tokens at once; whether it accounts for part of that is an inference, not a finding.",
        "**The files.** Both are unsloth's UD-IQ4_XS quantisations, with the MTP layer inside the file. "
        f"Qwen3.6: {fform((q36['path'], q36['sha256'], q36['bytes']))}, `{q36['repo']}` at revision "
        f"{q36['revision']}; its sha256 is the LFS object id Hugging Face records for the file, and its size "
        "the listed one. It has the same name as the file of `unsloth/Qwen3.6-35B-A3B-GGUF`, which has no MTP "
        "layer, and is kept in its own directory. Qwen4: Phase M's new file, "
        f"{fform((q4['path'], q4['sha256'], q4['bytes']))}; its second file, in the same directory, is "
        f"{second}. The headers: architectures {q36['architecture']} and {q4['architecture']}, "
        f"{q4['block_count']} blocks each, of which the last is the MTP layer (`nextn_predict_layers` "
        f"{q36['nextn_predict_layers']} in both).",
        "The name is shared and the recipe is not. Bits per weight, by group of tensors, Qwen3.6 against "
        f"Qwen4: routed experts {bp[('qwen36', 'routed experts')]:.2f} against "
        f"{bp[('qwen4', 'routed experts')]:.2f}; attention and linear attention "
        f"{bp[('qwen36', 'attention and linear attention')]:.2f} against "
        f"{bp[('qwen4', 'attention and linear attention')]:.2f}; shared expert "
        f"{bp[('qwen36', 'shared expert')]:.2f} against {bp[('qwen4', 'shared expert')]:.2f}; embeddings and "
        f"output {bp[('qwen36', 'embeddings and output')]:.2f} against "
        f"{bp[('qwen4', 'embeddings and output')]:.2f}; the MTP layer {bp[('qwen36', 'MTP layer')]:.2f} against "
        f"{bp[('qwen4', 'MTP layer')]:.2f}. Qwen3.6's routed gate and up experts are IQ3_S in "
        f"{rt36['ffn_gate_exps'].get('IQ3_S', 0)} of its {sum(rt36['ffn_gate_exps'].values())} main layers; "
        f"Qwen4's are IQ4_XS in {rt4['ffn_gate_exps'].get('IQ4_XS', 0)} of "
        f"{sum(rt4['ffn_gate_exps'].values())}. Qwen3.6's MTP layer holds {len(q36['mtp_layer'])} tensors in "
        f"{listed(mt36)}, its attention, shared expert and `nextn.eh_proj` in Q8_0 and its routed experts in "
        f"Q3_K and Q4_K; Qwen4's holds {len(q4['mtp_layer'])} in {listed(mt4)}, its routed experts and "
        "`nextn.eh_proj` in Q5_K. Qwen4 also has hyper-connection weights and per-layer embeddings "
        f"({bp[('qwen4', 'per-layer embeddings')]:.2f} bits per weight), whose token table it reads on the CPU "
        "for every token; Qwen3.6 has neither. The two vocabularies are one: the same "
        f"{q4['tokenizer']['tokens']:,} tokens and {q4['tokenizer']['merges']:,} merges, and pre-tokenizers this "
        f"build maps to one type (`{VOCAB_FILE}` {VOCAB_LINES[0]} to {VOCAB_LINES[1]} at its commit), so a "
        "generated token is the same unit in both rates. They do not tokenise alike: for Qwen4 alone the build "
        f"sets `ignore_merges` (line {IGNORE_MERGES_LINE}), so the same prompt may come to a different number of "
        "tokens, and Qwen4's template adds its own system turn; each model's prompt tokens are described.",
        "What the files allow concluding: which of these two files decodes faster on this host, build and "
        "workload, and how much MTP gains on each. Not: which model is faster at equal quantisation, since "
        "Qwen3.6's file spends fewer bits on its routed experts and more on its attention; nor anything about "
        "the quality of either model's text, which no verdict reads; nor how either model's MTP head would do "
        "at another precision.",
        f"**Arms.** {WORDS[len(ARMS)].capitalize()}, every one on the build above: `{a36[0]}`, `{a36[2]}` and "
        f"`{a36[3]}` on Qwen3.6's file, `{a4[0]}`, `{a4[2]}` and `{a4[3]}` on Qwen4's. The server is Phase I's: "
        "q8_0 K/V, `-c 16384`, one slot, the default `-ub`. After the binary and without `-m`, `--host` and "
        f"`--port`, Phase I's Qwen4 servers ran {code(v['argv_base'])}, at depth 2 adding "
        f"{code(v['argv_mtp'])}, and at depth 3 the same with `--spec-draft-n-max 3`. Each Qwen4 arm runs that "
        f"argv; a Qwen3.6 arm runs its Qwen4 counterpart's without {code(Q4_FLAG)}, which places Qwen4's "
        "per-layer token table and names no tensor of Qwen3.6, with `-m` naming Qwen3.6's file; nothing else "
        "differs. Driver `bench/run_d.sh` with `D_RUN=n1`; report `analysis/n_report.py`.",
        "Why depths 2 and 3. Depth 2 is Qwen4's setting (Phases M and I), and depth 3 was the highest estimate "
        "in both, not shown faster than depth 2. For Qwen3.6, the qwen3.6 repository measured depths 1, 2, 4 and "
        f"8 ({sib['n2'][1]} {sib['n2'][2]} to {sib['n8'][2]}) and found depth 2 the fastest of them, depth 4 "
        f"at {sib['n4_q'][0]} in its replication ({sib['n4_q'][1]} {sib['n4_q'][2]}); it did not run depth 3, "
        "which this phase does. Why MTP for Qwen3.6, and not the speculation that repository found "
        f"fastest, DFlash at depth 2 ({sib['dflash2'][0]}, {sib['dflash2'][1]} {sib['dflash2'][2]}): DFlash needs "
        "a converted drafter, and it is not what Qwen4 runs. An external draft model was slower than none in "
        f"that repository's every setting, {sib['draft_best'][0]} slower at its best ({sib['draft_best'][1]} "
        f"{sib['draft_best'][2]}). Its figures here are context and the source of one prediction; they are not "
        "compared with this run's.",
        "**Thinking and the template.** The requests carry no template variable, so each model thinks as its "
        "template does by default, and both templates open the answer with `<think>` (`n_files.json`, "
        "`generation_opening`): thinking is on for both, as in every phase of this repository. Qwen4's template "
        f"also writes a system turn of its own, \"{EFFORT}\", before the request's system message, and Qwen3.6's "
        "does not (`rendered`); that is Qwen4's default too. The prompts, the system message, the request body "
        f"and the cap of {CAP:,} tokens are the same for both, and the cap counts reasoning and answer alike.",
        "**Stock clocks.** As in Phases G to K: both clock offsets at 0 for the load pilot and the run, set, read "
        "back, checked and restored as Phase G's \"Clock state\" says, at the power limit of 420 W.",
        f"**Prompts and requests.** `{PROMPTS}`, sha256 `{sha256(PROMPTS)}`, Phase H's {P} prompts, sent in the "
        "file's order with Phase H's system message. Phase I's request body: temperature 0, seed 42, thinking at "
        f"the template's default, no `logprobs`, `cache_prompt` false, `max_tokens` {CAP}, `\"stream\": true`, "
        "`\"stream_options\": {\"include_usage\": true}` and `\"timings_per_token\": true`, one request at a time "
        "after a warm-up. Phase I's \"What a streamed response carries\" and its first two rules, the hang and "
        "when a streamed request counts, apply as written. They describe the #33778 build's format, and the "
        "server's files that write it have changed since; if the pilot finds this build's format other than "
        f"that, a dated revision says so before the reader changes. Why {CAP:,} tokens: at {CAP_M} the responses of "
        f"{end[('m', 0)]} and {end[('m', 2)]} of Phase M's {P} prompts ended with answer text (no speculation "
        f"and depth 2), at {CAP:,} {end[('i', 0)]} and {end[('i', 2)]} of Phase I's, the same in every block of "
        "each run, so that the time to the answer and the share of responses that end can be read.",
        f"**Schedule.** One 6 x 6 Williams square, {WORDS[BLOCKS]} blocks: the runner's rows over the arms in the order "
        "listed above (`bench/retest_runner.py`, `williams_square`), shuffled with Python's "
        f"`random.Random({SEED})`, a seed no earlier phase or draft uses. `analysis/n_predictions_output.md` "
        "lists the blocks. A second square would take as long again, past the "
        f"{BUDGET_H:.0f} h aimed for at every bound in \"Cost\", so none is run.",
        "**Rules.** Phase I's \"Rules\", as its revision of 2026-12-12 states them, apply, with its resume, "
        "retry rounds, crash classes P, D and O and crash rule, each MTP arm tested against its own model's "
        "baseline, with these changes:",
        "- A request's server must name the build's commit, have its libraries and name its arm's file as the "
        "model it loads, with the architecture that file's header gives; an MTP server must create its draft "
        "context against its arm's file.",
        f"- A request unanswered within {HANG_S} s while its server lives is a hang, the same rule as Phase I's.",
        "- A prompt is left out of every comparison if any counted request for it fails Phase A's 32-token or "
        f"ending rule. A comparison needs, for each prompt kept, {minb} of the {BLOCKS} blocks in which every "
        f"request it uses counted; with more than {MAX_OUT} of the {P} prompts left out or short of blocks it is "
        "not judged.",
        "No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest of the square or a retry "
        "that differs from the registered one, a prompt file whose sha256 differs from the one above, a build "
        "whose commit, tree or libraries differ from its record, a model file whose sha256 differs from the one "
        "above, or a server log or draft context that names another file; and none but the known negative's "
        "when the known negative fails or is not judged.",
        "**Analysis.** Rate: `predicted_n / predicted_ms` from a request's final `timings`, the whole response, "
        "as in Phase I. Each comparison is Phase H's estimator: the log ratio of two arms' requests for a prompt "
        "in one block, averaged over the blocks where both counted and then over prompts, with Phase A's prompt "
        "and block terms and Welch-Satterthwaite degrees of freedom; each prompt weighs the same. At temperature "
        f"0 MTP changes the text: in Phase I {eq_i} of the {P} prompts and in Phase M {eq_m} had the same text "
        "without speculation and at depth 2, so a per-prompt ratio compares two token sequences that differ, as "
        "in every phase since A, and across the two models it always does. Families, Bonferroni within each, "
        "none across them:",
        "- **Known negative:** within each arm, a prompt's text, reasoning and answer, across the blocks where "
        f"its request counted. A pair of arm and prompt is judged with at least {minb} such blocks, and differs "
        "when its texts are not all the same. The known negative holds when the pairs that differ are at most "
        f"{100 * KN_SHARE:.0f} % of those judged, and is not judged when more than {MAX_OUT} prompts of an arm are "
        "not. Under greedy decoding the same server gives the same text: in Phase I and Phase M every arm's "
        "text was the same in every block at every prompt. A failure shows that this build or harness does not "
        "compute the same thing twice, and then no other verdict is computed (Decision).",
        f"- **Q1:** `{a4[0]}` against `{a36[0]}`, {lv(Q1_LEVEL)} %: Qwen4 faster, slower, or not shown.",
        f"- **Q2:** within each model, depth 2 and depth 3 against its own no speculation, {lv(Q2_LEVEL)} % "
        "(Bonferroni over the four): faster, slower, or not shown; a depth is eligible when its lower end lies "
        f"above {WORTH}. Each model's setting by Phase A's rule: the reference is the eligible depth with the "
        "higher estimate; depth 2 is chosen unless depth 3 is the reference and depth 2 is shown more than "
        f"{100 * (1 - NEAR):.0f} % slower than it, its ratio to depth 3 having a one-sided {lv(CHOICE_ONE_SIDED)} % "
        f"upper bound below {NEAR} (Phase A's 95 %, Bonferroni over the two models); one eligible depth alone is "
        "the setting; with neither, the setting is no speculation. `choose` in `analysis/n_predictions.py` "
        "applies it.",
        f"- **Q3:** Qwen4's setting's arm against Qwen3.6's, {lv(Q3_LEVEL)} %: Qwen4 faster, slower, or not "
        "shown. Qwen4 is faster than Qwen3.6 both without speculation and at their settings when Q1 and Q3 both "
        "show it faster, and slower at both when both show it slower, an intersection-union reading that needs "
        "no correction for the two. Each model's setting is chosen on this run's data, which favours the arm "
        "chosen; Q3 is read with that in mind.",
        "- **Q4:** when both settings are MTP depths, per prompt and block, the log ratio of Qwen4's setting's arm "
        "to its no speculation less the same for Qwen3.6, over the blocks in which all four requests counted, "
        f"{lv(Q4_LEVEL)} %: Qwen4's gain larger, smaller, or not shown. Not judged when either setting is no "
        "speculation. The depths compared were chosen on this run's data, which favours each model's gain; the "
        "difference of two gains so chosen is read with that in mind.",
        "A comparison with an arm that fails the crash rule is not judged.",
        "Described, not judged: each comparison over pooled rates, each arm's tokens over its decode time summed "
        "over its requests, beside the per-prompt estimate, since the two differ (depth 2 over no speculation, "
        f"Phase I {v['est_i'][2]:.4f} per prompt and {v['pool_i'][2]:.4f} pooled; Phase M {v['est_m'][2]:.4f} "
        f"and {v['pool_m'][2]:.4f}); the time from sending a request to its first streamed token (from its "
        "steps), to its first answer chunk (the first chunk whose answer text is not empty once whitespace is "
        "stripped, after the last reasoning chunk; none if there is no such chunk) and to its last reasoning "
        "chunk, and its whole time; each model's prompt tokens; because Q1 and Q3 compare responses of different "
        "lengths, each such comparison over the first k tokens of both responses, k the fewer either generated "
        "for that prompt, each response read up to the end of the first step that reaches k, as Phase I places a "
        "window's end, beside each model's response lengths; the responses "
        "that ended with answer text, by arm and kind; for the ten GSM8K prompts, the response's answer under "
        "two readings, and for the ten HumanEval prompts, whether the response's code passes the dataset's "
        "tests (below), and the time per correct response under each reading; the "
        "share of prompts whose text is the same at each depth as without speculation, within each model; "
        "acceptance by draft position and tokens a step; peak memory on the card; each Qwen4 arm's rate against "
        "Phase I's arm of the same depth, per prompt, a change of build and session together; the files' bits "
        "per weight; every comparison by kind and over the prompts whose every response ended; clocks and power "
        "in decode windows; crashes by arm and class; every Xid line.",
        "The grading reads the sources `bench/prompts/H_PROMPTS_SOURCE.txt` pins, each checked against its "
        f"sha256 and each prompt's line against its `source_line_sha256` before use; `{ANSWERS}` "
        f"(`{ANSWERS_SCRIPT}`) holds the ten answers and the ten entry points. GSM8K: the answer text alone, not "
        f"the reasoning, with LaTeX's `{LATEX_COMMA}` read as a comma; its numbers are the matches of "
        f"`{GSM8K_NUMBER}`, commas removed, compared as numbers with the number after `####`. Two mechanical "
        "readings are reported as bounds, and neither alone is called correct: strict, the last number is the "
        "answer; lenient, the answer is among the numbers. A response without answer text fails both. Every "
        "pair of arm and prompt at which the two disagree is listed with the last 200 characters of its answer "
        f"text. On Phase I's responses the strict reading passes {g[0]['strict']}, {g[2]['strict']} and "
        f"{g[3]['strict']} of 10 (no speculation, depths 2 and 3) and the lenient one {g[0]['lenient']}, "
        f"{g[2]['lenient']} and {g[3]['lenient']}: a right answer followed by a check or a remark fails the "
        "strict reading, and differently by arm. HumanEval: a fenced Python block opens with a line "
        "` ```python ` and closes with a line ` ``` `; a block never closed does not count, nor a fence without "
        "the label. The code graded is the last such block of the answer text that holds a `def` of the task's "
        "entry point, after the import lines of the task's prompt; only if no block holds one, the last such "
        "block appended to the task's prompt; then come the task's test and a call of its `check` on the entry "
        "point; a response without such a block fails. The last block alone would not do: in Phase I it "
        f"defines the entry point in {g[0]['last']}, {g[2]['last']} and {g[3]['last']} of 10 responses, the "
        f"others ending with an example or a test, while some block defines it in {g[0]['some']}, "
        f"{g[2]['some']} and {g[3]['some']}. `gsm8k_strict`, `gsm8k_lenient` and `humaneval_code` in "
        "`analysis/n_predictions.py` apply these rules. The code runs after the run, never during it, one "
        f"response at a time: in `{SANDBOX}`, where `/` is remounted read-only (a bind remount), "
        f"{listed(f'`{x}`' for x in SANDBOX_COVERED)} are each covered by a read-only empty tmpfs, the "
        "repository's path too if it still exists after that, and the working directory is a writable tmpfs of "
        f"{SANDBOX_WORK_MIB} MiB; under limits, set inside the namespace, of {RLIMIT_AS_GIB} GiB of address "
        f"space, {RLIMIT_NPROC} processes and {RLIMIT_FSIZE_MIB} MiB a file written; the namespace's first "
        f"process is killed at {GRADE_TIMEOUT_S} s, and every process in it dies with it. It passes when it "
        "exits with 0 in that time.",
        "**Decision.** None. Later phases keep Qwen4's file and the #33778 build, with MTP at depth 2 for one "
        "request at a time, as Phases M and I set them. Every outcome below leaves the settings as they are, and "
        "the README reports it:",
        "- Q1 and Q3 both showing Qwen4 faster, or both slower: the README says so of these two files on this "
        "host and build. Any other outcome: the README gives each verdict and states no comparison of the two "
        "models as a whole; a statement about both is made only when both agree.",
        "- Q2 for Qwen4 not showing depth 2 faster, or choosing depth 3: the README reports it beside Phases M "
        "and I, as a result on another build; whether later phases move to this build or depth is a phase of its "
        "own.",
        "- Q2 for Qwen3.6, either way: the README reports Qwen3.6's gains and setting.",
        "- Q4, either way or not judged: the README reports it, as a statement about these files' MTP layers.",
        "- An arm failing the crash rule: its comparisons are not judged, and the README names it with its "
        "crashes.",
        "- The known negative failing or not judged: no other verdict; the build and harness are examined and "
        "the next step is a registered rerun.",
        "**Predictions.** From `analysis/n_predictions.py`, a derivation and not evidence; the numbered list "
        "below is printed there word for word. Qwen4's from Phases M and I on the #33778 build: depth 2 over no "
        f"speculation {v['est_m'][2]:.4f} at {CAP_M} tokens and {v['est_i'][2]:.4f} at {CAP:,}, depth 3 "
        f"{v['est_m'][3]:.4f} and {v['est_i'][3]:.4f}, and depth 2 over depth 3 {v['est_23_m']:.4f} and "
        f"{v['est_23_i']:.4f}. The build changes, so each range is widened on each side by the largest change "
        f"one change has made here in that ratio: at depth 2 {v['widen'][2]:.4f} and at depth 3 "
        f"{v['widen'][3]:.4f}, Phase M's new head (`{M_REPORT}`), larger than #33778's {v['h33778']:.4f} at "
        f"depth 2 (`{H_REPORT}`), and for depth 2 over depth 3 the new head's {v['widen23']:.4f}. Qwen3.6's "
        f"gain at depth 2 from the qwen3.6 repository's {WORDS[v['sg_n']]} measurements: {srcs}. They are pooled "
        "decode rates, where this phase's verdicts are per-prompt estimates, which at depth 2 on Qwen4 ran "
        f"{v['pp_ratio'][1]:.4f} times the pooled ratio in Phase I and {v['pp_ratio'][0]:.4f} in Phase M; the "
        "range's high end is moved by the larger; its low end is left as it is, since that ratio was never "
        "measured for Qwen3.6 and moving it would narrow the range. They ran on Qwen3.6's UD-Q4_K_XL file with a "
        f"head exported and quantised apart, at a power limit of {SIBLING_WATTS.split(',')[0]} (each run's own "
        f"`manifest.json` under `{SIBLING_DATA}`, runs {listed(sorted({r for r, *_ in SIBLING_MANIFESTS}))}), on "
        f"build {sib['build'][0]}, on {sib['prompts'][0]} ({sib['prompts'][1]} {sib['prompts'][2]}; run Q's "
        "manifests give its prompt set as v1, of 10) with "
        f"every response cut at {sib['cap'][0]} tokens ({sib['cap'][1]} {sib['cap'][2]}), on another host. The "
        "range is then widened on each side by the spread that repository found in its DFlash at depth 2 "
        f"measured twelve times in a day, {sib['span_lo'][0]} to {sib['span_hi'][0]} ({sib['span_lo'][1]} "
        f"{sib['span_lo'][2]}), and still holds none of the other differences: the host, the build, the file, the "
        "head's precision, the cap, the prompts and the estimator beyond the shift above. It is a guess at the "
        "size, wide on purpose. A direction or a setting is predicted only where the stand-ins below make it at "
        f"least {VERDICT_P} likely at both ends of its range. Nothing has measured Qwen3.6 at depth 3 or either "
        "model without speculation on this build, so Q1 and Q3 have no prediction.",
        *preds,
        "Prediction 1 is scored on the counts, whatever the families give. Any other prediction is not scored "
        "when a comparison it uses is not judged or gives no verdict, or when it involves an arm that fails the "
        "crash rule; a range is scored on the point estimate rounded to two decimals, and a direction or a "
        "setting on the verdict. With the stand-ins below, at the low and high ends of each range, and with the "
        f"standard error an interval uses drawn as the estimate it is: Qwen4's depth 2 is more than {worth} faster with probability "
        f"{prob(v['pr'][('q4', 2)][0])} and {prob(v['pr'][('q4', 2)][1])}, depth 3 with "
        f"{prob(v['pr'][('q4', 3)][0])} and {prob(v['pr'][('q4', 3)][1])}, Qwen3.6's depth 2 with "
        f"{prob(v['pr'][('q36', 2)][0])} and {prob(v['pr'][('q36', 2)][1])}; Qwen4's setting is depth 2 with "
        f"{prob(v['pr']['choice'][0])} and {prob(v['pr']['choice'][1])}; and with both settings at depth 2 "
        f"Qwen4's gain is shown larger with {prob(v['pr']['q4d'][0])} and {prob(v['pr']['q4d'][1])}.",
        "**Size and precision.** No Qwen3.6 request has run on this host, so each model's depth against its "
        "baseline takes Phase I's terms by prompt and block for that depth on the new file, its choice Phase I's "
        "depth 2 against depth 3, a comparison of the two models Phase I's depth 2 against no speculation (two "
        "arms whose texts differ), and the difference of the gains two such contrasts added as if independent. "
        f"With {P} prompts and {BLOCKS} blocks the half-widths are "
        f"{HP.pct(hw['Q1, no speculation'])} (Q1), {HP.pct(hw['Q2, depth 2'])} and {HP.pct(hw['Q2, depth 3'])} "
        f"(Q2 at depths 2 and 3), {HP.pct(hw['the choice, depth 2 over depth 3'])} (the choice, two-sided at "
        f"{lv(CHOICE_TWO_SIDED)} %), {HP.pct(hw['Q3, at the settings'])} (Q3) and "
        f"{HP.pct(hw['Q4, the difference of the gains'])} (Q4); depth 2 is shown more than 2 % slower than "
        f"depth 3 when its estimate is below about {v['thr23']:.4f}. Two servers with the same text, Phase I's "
        f"known negative, give {HP.pct(hw['floor, N2'])}, a floor no comparison of two models can go below.",
        f"**Cost.** From Phase I, on the #33778 build: an arm-run took {v['over']:.1f} s beyond its requests; a "
        f"request without speculation took {t[0]['wall']:.2f} s and {t[0]['n']:.0f} tokens on average, an "
        f"arm-run {t[0]['run_min']:.1f} min; at depth 2 {t[2]['wall']:.2f} s, {t[2]['n']:.0f} tokens and "
        f"{t[2]['run_min']:.1f} min; at depth 3 {t[3]['wall']:.2f} s, {t[3]['n']:.0f} tokens and "
        f"{t[3]['run_min']:.1f} min. Nothing has measured Qwen3.6's file here, so its arms are bounded: low, as "
        "long as Qwen4's of the same setting; middle, Qwen4's lengths at the qwen3.6 repository's lowest rate, "
        f"{sib['base_low'][0]} tok/s with prompt processing included ({sib['base_low'][1]} "
        f"{sib['base_low'][2]}), and at the MTP depths that rate times the low end of Qwen3.6's range; high, "
        f"every response to {CAP:,} tokens at those rates. The run takes {rh['low']:.2f} h low, "
        f"{rh['middle']:.2f} h middle and {rh['high']:.2f} h high. The high bound is past the "
        f"{BUDGET_H:.0f} h aimed for, and holds only if Qwen3.6 runs every response to the cap at the lowest "
        "rate its repository measured, prompt processing included, on a larger file. The model file changes "
        f"{v['switches']} times between consecutive arm-runs. The two models' files hold {v['files_gb']:.1f} GB "
        f"together and the host {v['ram_gib']} GiB of memory, so the page cache cannot hold both, and a server "
        "whose file the arm-run before did not load reads it from disk, which adds to its start and is not in "
        "these figures. The build, the pilot, crashes and retries add to it. No "
        f"crash is planned for: Phases M and I had none in {v['n_req'][0]:,} and {v['n_req'][1]:,} requests at "
        "stock clocks, but neither model has run on this build here.",
        "**Load pilot.** Before the run, `D_PILOT=load-n1`, with the offsets at 0, starts each of the six arms "
        f"once with the run's argv and request bodies, warms it up and sends the first {WORDS[PILOT_PROMPTS]} "
        "prompts. A check then confirms what Phase I's control confirmed (each server's commit, the libraries' "
        "sha256, the MTP arms' logged `n_max`, `n_min`, `p_min` and `backend_sampling`, a baseline that drafts "
        f"nothing, peak memory at least {MARGIN_MIB} MiB under the {CUDA_MIB:,} MiB CUDA reports, stock clocks, "
        "and every streamed request read as Phase I's rules require), and that each server's log names its "
        "arm's file and the architecture of its header, each MTP server creates its draft context against its "
        "arm's file, no Qwen3.6 server places a tensor by `-ot`, the prompt each server renders for the first "
        "prompt (`/apply-template`) ends with the opening its header's template gives, and each response "
        "carries reasoning text. And that MTP works, not only drafts: over its "
        f"{WORDS[PILOT_PROMPTS]} prompts each MTP arm accepts at least {PILOT_ACCEPT_SHARE} times Qwen4's share "
        f"of drafted tokens accepted over the same prompts in Phase I at its depth, "
        + listed(f"{PILOT_ACCEPT_SHARE * v['pilot_acc'][d]:.3f} at depth {d}" for d in DEPTHS)
        + f" (Qwen4's {listed(f'{v['pilot_acc'][d]:.3f}' for d in DEPTHS)}; the qwen3.6 repository's "
        f"Qwen3.6 accepted {sib['acc2'][0]} at depth 2, {sib['acc2'][1]} {sib['acc2'][2]}), and no Qwen3.6 "
        f"server's log holds \"{D2T_LOG}\". The pilot also records the Qwen4 server's resident memory and the "
        "host's available memory. It keeps counts and the checks' outcomes, and each server's time from its "
        "start to ready, not the timings of a request, so that nothing from which a decode rate could be derived "
        "is kept. A failed check is a fault of the harness, the build or the files: it is repaired and the pilot "
        "run again. If either file does not load, an MTP server creates no draft context, an MTP arm accepts "
        "less than that share, or a Qwen3.6 server trims its draft vocabulary on this build, this phase does "
        "not run as registered: a dated revision is registered before any Phase N data. The run accepts a pilot of its own commit, or of an ancestor whose tree differs from the "
        "run's in this file alone.",
        "**What the harness must do.** Beyond what Phase I's harness does:",
        f"- Build {BUILD_COMMIT} with Phase H's build steps and checks, write `{BUILD_RECORD}`, and check the "
        "binary's version line and every argv flag against it; the record's sha256 and the tree go into a dated "
        "addendum to this section before the pilot, which the driver reads.",
        f"- `D_RUN=n1` and `D_PILOT=load-n1` in `bench/run_d.sh`, the six arms in one 6 x 6 Williams square, seed "
        f"{SEED}, the blocks checked against `analysis/n_predictions_output.md`'s; the prompt file's sha256, the "
        "hang and both files' forms (`` `path`, sha256 `hex`, N bytes ``) read from this section alone, from its "
        "`## Phase N:` heading to the next heading of its level, each exactly once or the run refused.",
        f"- Two model families in one run: a model suffix, `{SUFFIX36}`, for which the runner gives `-m` "
        f"Qwen3.6's file and drops {code(Q4_FLAG)}, beside `{SUFFIX4}` for Qwen4's file; every other flag the "
        "same; `bench/d_argv_check.py --n1` and `analysis/d_report.py`'s `RUNS[\"n1\"]` holding each arm's argv "
        "as \"Arms\" states it.",
        "- Each file checked against its sha256 and size before a pilot or run (`bench/m_models.py`), Qwen4's "
        "two files as Phase K checks them, Qwen3.6's against this section's; a request refused whose server log "
        "does not name its arm's file and architecture, or whose MTP server's draft context names another file.",
        "- For each streamed request, kept with its row and recorded as the stream is read, since the steps "
        "hold no channel: the client's receive time of the first answer chunk, as \"Analysis\" defines it, and of "
        "the last chunk with reasoning text, beside the steps it keeps already (whose first gives the first "
        "token's time; `bench/i_stream.py` reads each chunk's receive time and channel); the load pilot keeps "
        "none of them.",
        "- The grading, after the run and apart from it, as \"Analysis\" states it, applying the rules of "
        "`analysis/n_predictions.py`: the pinned GSM8K and HumanEval files fetched once and checked against "
        "their sha256, each prompt's source line against its `source_line_sha256`; the grader's results kept "
        "beside the report. Its tests cover each rule: an answer with commas, with LaTeX's comma, a negative and "
        "a decimal number, an answer followed by a check, a number in the reasoning alone, no answer text; a "
        "solution followed by a usage block, a doctest in a block without the label, a block never closed, no "
        "block, and no block with the entry point's `def`; and the sandbox: writes to `$HOME` and to `/tmp` "
        f"fail, a read of the repository fails, a fork bomb is stopped within {RLIMIT_NPROC} processes, an "
        "ordinary child can be created, a connection fails, and a child that calls `setsid` does not survive the "
        "time limit.",
        "- In the sandbox: the writable working tmpfs is mounted on a directory that exists before `/tmp` is "
        "covered, such as `/mnt`, or on one created before then; the code under test is passed in on the "
        "interpreter's command line or its standard input (`python3 -I`), since no file outside the sandbox can "
        "be read; and the test that no process survives the time limit finds processes by the PID namespace or "
        "by a pid file, never by command line.",
        "- The load pilot's checks above, the rendered prompts read with `/apply-template`.",
        "- The report, `analysis/n_report.py`, with the families, rules, decision, predictions and the "
        "described figures, the pooled ratios beside the per-prompt ones, applying `choose` and the other rules "
        "of `analysis/n_predictions.py` as they stand there, which reproduces its output byte for byte from the "
        "run's directory.",
        "- Tests that loop over all six arms, and each new guard with a mutation in `tests/mutate.py` that the "
        "suite kills.",
        "**Not in this phase.** Qwen3.6's file without an MTP layer, or any other quantisation; depths other than "
        "2 and 3; DFlash and external draft models; the #33778 build; thinking off; requests in flight; long "
        f"prompts; responses past {CAP:,} tokens; the power limit; the clock offsets; the quality of the text "
        "beyond the described grading.",
    ]
    return render(units)


if __name__ == "__main__":
    raise SystemExit(main())
