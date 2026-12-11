"""Phase I's revision of 2026-12-12 (the new MTP file of Phase M, depths 1 to 4, a
baseline and the known negative, six arms in six blocks): planning figures,
predictions, and the revision's text.

    python3 analysis/i2_predictions.py > analysis/i2_predictions_output.md
    python3 analysis/i2_predictions.py --section

The second form prints the subsection "### Revision, 2026-12-12, ..." of
PREREGISTRATION.md's Phase I whole; the registration must be it, byte for byte.

Nothing here is measured. Every input is read from a file this repository
commits, and the script stops if a file lacks the line it reads or a run does
not have the shape the figures assume. Every output is a derivation under the
assumptions stated with it, not evidence.

Inputs:

- Phase M's run, results/m1_20261210_164550, read with analysis/m_report.py's
  loader, and its report, analysis/m_report_m1_20261210_164550.md: the new
  file's rates at the 512-token cap, depths 1 to 4 and the baseline, and the
  terms by prompt and block that stand for this run's.
- Phase H's run, results/h1_20261209_021336, through analysis/i_predictions.py:
  the long set (as that script's output lists it), the overheads of an arm-run
  and a request, and how Phase H's gain at the cap was measured.
- Phase I's load pilot on the old file, results/pilot/iload_20261210_001039:
  counts only (it keeps no time), for tokens a step past 512 tokens in its one
  response that ran to 2,048.
- Phase B's report through analysis/i_predictions.py (the K/V cache), and the
  new file's record, docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json.
- PREREGISTRATION.md's Phase M results, for the square's time against its
  estimate.

In a git work tree the script refuses a run directory that holds a file git
does not track or a tracked file that was modified. Python 3 standard library
only.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import re
import statistics as st
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import h_predictions as HP  # noqa: E402
import i_predictions as IP  # noqa: E402
import m_predictions as MP  # noqa: E402
import m_report as MR  # noqa: E402

RUN_M = "results/m1_20261210_164550"
M_REPORT = "analysis/m_report_m1_20261210_164550.md"
PILOT_OLD = "results/pilot/iload_20261210_001039"
RECORD = "docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json"
NEW_DIR = "models/UD-IQ4_XS-mtp1207"
HEADING = "### Revision, 2026-12-12, before any Phase I data: new file, depths 3 and 4"

BASE = MP.NEW_BASE                                       # baseline-pr33778-mtp1207
DEPTHS = (1, 2, 3, 4)
ARM = {n: MP.NEW[n] for n in DEPTHS}
NOSTREAM = f"{ARM[2]}-nostream"
ARMS = (BASE, ARM[1], ARM[2], ARM[3], ARM[4], NOSTREAM)  # one 6 x 6 Williams square
SETTING = 2                                              # Phase M's setting on the new file
ALTS = (1, 3, 4)                                         # the alternatives to depth 2
SETS = ("all", "long")
SEED = 20261222
BLOCKS = len(ARMS)                                       # an even number of arms: a block for each
MIN_BLOCKS = 4
CAP_M = MP.CAP                                           # 512
CAP = IP.CAP                                             # 2048
ALPHA = 0.05
KN_LEVEL = IP.KN_LEVEL                                   # 0.90
PC_LEVEL = 1 - ALPHA / len(ARM)                          # four depths against the baseline
CHOICE_ONE_SIDED = 1 - ALPHA / len(ALTS)                 # Phase A's one-sided 95 %, Bonferroni over three
CHOICE_TWO_SIDED = 1 - 2 * ALPHA / len(ALTS)
Q2_LEVEL = 1 - ALPHA / (len(ARM) * 2)                    # four depths x two later windows
Q3_LEVEL = 1 - ALPHA / len(ARM)                          # four ratios, each against Phase M
NEAR = IP.NEAR                                           # 0.98: more than 2 % slower below it
WORTH = MP.WORTH                                         # 1.01
EQUIV = IP.EQUIV                                         # 0.01
Q2_MIN = IP.Q2_MIN                                       # 20
SCENARIOS = {
    "a": "each arm keeps, past 512 tokens, its own rate on that prompt",
    "b": "past 512 tokens every MTP arm decodes at depth 1's rate (the deeper drafts' margin gone, MTP's gain kept)",
    "c": "past 512 tokens every MTP arm decodes at the baseline's rate (MTP's gain gone)",
}
# the designs considered on 2026-12-11: (arms, blocks); the square needs a block for each arm, two
# when the number of arms is odd (tests/test_i2_predictions.py holds each to it)
OPTIONS = {
    "four arms without the baseline": ((ARM[1], ARM[2], ARM[3], ARM[2]), 4),
    "five arms (no depth 4)": ((BASE, ARM[1], ARM[2], ARM[3], ARM[2]), 10),
    "six arms (registered)": ((BASE, ARM[1], ARM[2], ARM[3], ARM[4], ARM[2]), 6),
}

# the parts of Phase I's text before this revision that stand as written: (as the revision names
# them, the first words of the part, which tests/test_i2_predictions.py finds once in that text)
STANDING = (
    ('"Build"', "**Build.** The #33778 build alone, as Phase H registered it"),
    ('"Stock clocks"', "**Stock clocks.** As in Phases G and H"),
    ('"Prompts"', "**Prompts.** `bench/prompts/h_prompts.jsonl`, sha256"),
    ('"What a streamed response carries"', "**What a streamed response carries.** Read in the #33778 clone"),
    ('the first two items of "Rules", the hang and when a streamed request counts',
     "- A request unanswered within 120 s while its server lives is a hang, as in Phase H."),
    ('', "- A streamed request counts only if it was read to its end"),
    ('the first paragraph of "Analysis", up to its families', "**Analysis.** Rate: `predicted_n / predicted_ms`"),
    ('"Described, not judged"', "Described, not judged: the known negative over the long set"),
    ("the items of the revision of 2026-12-09 but the one on prediction 4",
     "### Revision, 2026-12-09, before any Phase I data Written with the harness"),
)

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


def load_m1():
    """Phase M's counted requests of the new file's arms, {(arm, block, tag): row}, the prompt
    order and the run's data, after checking the shape the figures rest on."""
    tracked_only(RUN_M)
    data = MR.load(ROOT / RUN_M)
    if data["problems"]:
        raise SystemExit(f"{RUN_M}: its loader reports problems ({data['problems'][0]})")
    tab = MR.table(data["attempts"])
    rows = {k: a["row"] for k, a in tab.items()}
    order = list(data["order"])
    blocks = sorted({k[1] for k in rows})
    used = (BASE, *ARM.values(), MP.OLD[2])
    if blocks != list(range(MR.REPEATS)) or any((a, b, t) not in rows for a in used for b in blocks for t in order):
        raise SystemExit(f"{RUN_M}: the figures need every request of {', '.join(used)} counted")
    if MR.left_out(tab):
        raise SystemExit(f"{RUN_M}: prompts left out: {sorted(MR.left_out(tab))}")
    if any(len({rows[(a, b, t)]["predicted_n"] for b in blocks}) != 1 for a in used for t in order):
        raise SystemExit(f"{RUN_M}: an arm's response length for a prompt differs between blocks")
    if any("steps" in r or "stream" in r for r in rows.values()):
        raise SystemExit(f"{RUN_M}: a row was streamed; the figures take every response as read whole")
    return rows, order, blocks, data


def m_figures() -> dict:
    """Phase M's figures as its report prints them: {(family, comparison): (ratio, lo, hi, verdict)},
    the 49-prompt line and the old arms against Phase H's run."""
    text = read(M_REPORT)
    fam = {}
    for m in re.finditer(r"^\| (positive control|choice|post's claim) \| (\S+) against (\S+) \| 100 \| 10 \| "
                         r"([0-9.]+) \| ([0-9.]+) to ([0-9.]+) \(([0-9.]+) %\) \| [0-9.]+ \| ([^|]+?) \|$", text, re.M):
        # (ratio, lower end, upper end, verdict, level in per cent)
        fam[(m.group(1), m.group(2), m.group(3))] = (m.group(4), m.group(5), m.group(6), m.group(8), m.group(7))
    for n in DEPTHS:
        if ("positive control", ARM[n], BASE) not in fam:
            raise SystemExit(f"{M_REPORT}: no positive control row for {ARM[n]}")
    for n in (1, 2, 4, 5):
        if ("choice", MP.NEW[n], ARM[3]) not in fam:
            raise SystemExit(f"{M_REPORT}: no choice row for {MP.NEW[n]}")
    for n in (3, 4, 5):
        if ("post's claim", MP.NEW[n], ARM[2]) not in fam:
            raise SystemExit(f"{M_REPORT}: no post's claim row for {MP.NEW[n]}")
    if ("positive control", MP.NEW[5], BASE) not in fam:
        raise SystemExit(f"{M_REPORT}: no positive control row for {MP.NEW[5]}")
    m = grab(M_REPORT, r"^- the reference: depth (\d); near it: (.*); chosen: depth (\d); the new file's setting: "
                       r"depth (\d)$")
    if (int(m.group(1)), int(m.group(4))) != (3, SETTING):
        raise SystemExit(f"{M_REPORT}: the reference is not depth 3 or the setting not depth {SETTING}")
    if int(m.group(3)) != SETTING:
        raise SystemExit(f"{M_REPORT}: the depth chosen is not depth {SETTING}")
    if [int(x) for x in re.findall(r"depth (\d)", m.group(2))] != [2, 3, 4, 5]:
        raise SystemExit(f"{M_REPORT}: the depths near the reference are not 2, 3, 4 and 5")
    req = grab(M_REPORT, r"^# Phase M, \S+: (\d+) of (\d+) requests counted$")
    counted, total = int(req.group(1)), int(req.group(2))
    if counted != total:
        raise SystemExit(f"{M_REPORT}: {counted} of {total} requests counted, not every one")
    crashes = [(int(a), int(b)) for a, b in re.findall(
        r"^- \S+ against \S+: (\d+) own crashes against the baseline's (\d+);", text, re.M)]
    if len(crashes) != 8:
        raise SystemExit(f"{M_REPORT}: {len(crashes)} lines of the crash rule, not eight")
    if any(a or b for a, b in crashes):
        raise SystemExit(f"{M_REPORT}: a crash in the crash rule's lines")
    cap = grab(M_REPORT, r"^- over only the prompts whose every request reached 512 tokens: \d+ requests, (\d+) "
                         r"prompts left out; .*post's claim " + re.escape(ARM[3]) + " against " + re.escape(ARM[2])
               + r" ([0-9.]+) not judged")
    vs_h = {a: x for a, x in re.findall(r"^- (\S+) against Phase H's run of it: ([0-9.]+) \(", text, re.M)}
    if len(vs_h) != 3:
        raise SystemExit(f"{M_REPORT}: not three arms against Phase H's run")
    head1 = grab(M_REPORT, r"^\| head \| depth 1 \| 100 \| 10 \| ([0-9.]+) \| [^|]+ \| [0-9.]+ \| ([a-z ]+);")
    later = grab(M_REPORT, r"^- later phases: the (\w+) file, depth (\d);")
    depth1 = grab(M_REPORT, r"^- the depth-1 settings: the (\w+) file, depth (\d)$")
    texts2 = grab(M_REPORT, r"^- texts at depth 2, \S+ against \S+: (\d+) of (\d+) pairs differ;")
    return {"fam": fam, "cap_out": int(cap.group(1)), "cap_32": cap.group(2), "vs_h": vs_h, "total": total,
            "crash_lines": len(crashes), "head1": head1.groups(), "later": later.groups(), "depth1": depth1.groups(),
            "texts2": tuple(int(x) for x in texts2.groups())}


def m_square_time() -> tuple[str, str, str]:
    """(the square's hours, the estimate's two ends) from Phase M's results."""
    m = re.search(r"from \d\d:\d\d:\d\d to \d\d:\d\d:\d\d the next day \([0-9,]+ s, or ([0-9.]+) h, against the "
                  r"([0-9.]+) to ([0-9.]+) h of \"Cost\"", " ".join(read("PREREGISTRATION.md").split()))
    if not m:
        raise SystemExit("PREREGISTRATION.md: Phase M's results give no square time against its estimate")
    return m.groups()


def new_file() -> tuple[str, str, int]:
    """(path, sha256, bytes) of the new first file, from its record."""
    r = json.loads(read(RECORD))
    if not (r.get("header_identical") and r.get("built_sha256") == r.get("new_oid")):
        raise SystemExit(f"{RECORD}: the record does not show the built file to be the new revision's")
    size = r["listing"][r["new_rev"]][r["path"]]["size"]
    return f"{NEW_DIR}/{Path(r['path']).name}", r["new_oid"], size


def pilot_steps(hrows: dict, long_set: list) -> dict:
    """{depth: (Phase H's tokens a step over the first 512 tokens, the pilot's over the whole
    response, tokens 513 on taken as the pilot's less Phase H's first 512)} at the pilot's
    long-set prompt that ran to 2,048 tokens, on the old file."""
    tracked_only(PILOT_OLD)
    out = {}
    for n, arm in ((1, IP.N1), (2, IP.N2)):
        rec = json.loads(read(f"{PILOT_OLD}/i1/{arm}__rep0.json"))
        full = [r for r in rec["rows"] if r.get("predicted_n") == CAP and r.get("stream_ok")]
        if len(full) != 1 or full[0]["tag"] not in long_set:
            raise SystemExit(f"{PILOT_OLD}: {arm} has not one long-set response of {CAP} tokens")
        r = full[0]
        h = {(hrows[(arm, b, r["tag"])]["predicted_n"], hrows[(arm, b, r["tag"])]["draft_n_accepted"])
             for b in range(len({k[1] for k in hrows}))}
        if len(h) != 1 or next(iter(h))[0] != CAP_M:
            raise SystemExit(f"{arm}: Phase H's response to {r['tag']} is not one {CAP_M}-token response in every "
                             "block")
        hn, ha = next(iter(h))
        n_, a_ = r["predicted_n"], r["draft_n_accepted"]
        out[n] = (r["tag"], (hn - 1) / (hn - 1 - ha), (n_ - 1) / (n_ - 1 - a_), (n_ - hn) / ((n_ - hn) - (a_ - ha)))
    return out


# ------------------------------------------------------------- the model ----
def modelled(rows: dict, arm: str, blk: int, tag: str, sc: str, k: float, length: int = CAP,
             fast: tuple | None = None) -> tuple[int, float]:
    """(tokens, decode ms) of `arm`'s response in this run under scenario `sc`: a response Phase M
    cut at the cap runs to `length` tokens; one that stopped before it is the same response.
    `fast` (arm, f): that arm's tokens past the cap run f times as fast as the scenario has them."""
    r = rows[(arm, blk, tag)]
    n, ms = r["predicted_n"], r["predicted_ms"]
    if n < CAP_M or length == CAP_M:
        return n, ms
    src = arm
    if sc == "b" and arm != BASE:
        src = ARM[1]
    if sc == "c" and arm != BASE:
        src = BASE
    s = rows[(src, blk, tag)]
    per = s["predicted_ms"] / s["predicted_n"] / (fast[1] if fast and fast[0] == arm else 1.0)
    return length, ms + (length - CAP_M) * per * IP.kv_factor(k, r["usage_prompt_tokens"], CAP_M + 1, length)


def model_estimate(rows, a, b, prompts, blocks, sc, k, fast=None) -> float:
    def lr(arm, blk, t):
        n, ms = modelled(rows, arm, blk, t, sc, k, fast=fast)
        return math.log(n / ms)
    return math.exp(st.mean(st.mean(lr(a, blk, t) - lr(b, blk, t) for blk in blocks) for t in prompts))


def needed(rows, d: int, prompts, blocks, k: float, target: float) -> float:
    """How many times its own rate (scenario a) depth d's tokens past the cap would have to run for
    depth 2 over depth d to fall to `target`."""
    def ratio(f):
        return model_estimate(rows, ARM[SETTING], ARM[d], prompts, blocks, "a", k, fast=(ARM[d], f))
    lo, hi = 1.0, 4.0
    if ratio(lo) <= target or ratio(hi) > target:
        raise SystemExit(f"depth {d}: the speed-up that reaches {target:.4f} is not between {lo} and {hi}")
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ratio(mid) > target else (lo, mid)
    return (lo + hi) / 2


def arm_run_s(rows, arm, order, blocks, sc, k, arm_over, req_over, length=CAP) -> float:
    t = sum(modelled(rows, arm, b, tag, sc, k, length)[1] / 1000 + req_over for tag in order for b in blocks)
    return t / len(blocks) + arm_over


def tokens_a_step(rows, arm, prompts, blocks) -> float:
    return IP.tokens_a_step(rows, arm, prompts, blocks)


def geo_pairs(rows, a, b, blocks, prompts) -> float:
    """The geometric mean of per-request ratios of a to b over `prompts`, every block."""
    return math.exp(st.mean(D.rate(rows[(a, k, t)]) - D.rate(rows[(b, k, t)]) for t in prompts for k in blocks))


# -------------------------------------------------------------- the rule ----
def rule(shown: dict, est: dict) -> int:
    """Question 1. shown[(d, s)]: depth 2 shown more than 2 % slower than alternative d on set s
    ("all", "long"); est[(d, s)]: the estimate of depth d over depth 2 there. Depth 2 is left only
    for an alternative shown so on both sets. Among two or more, Phase A's form on point estimates,
    untested: each alternative taken at its smaller estimate over the two sets, the reference is the
    highest, and the choice the smallest depth whose estimate is at least NEAR of the reference's."""
    passing = [d for d in ALTS if all(shown.get((d, s), False) for s in SETS)]
    if not passing:
        return SETTING
    worst = {d: min(est[(d, s)] for s in SETS) for d in passing}
    ref = max(passing, key=lambda d: worst[d])
    return min(d for d in passing if worst[d] / worst[ref] >= NEAR)


def setting(gated: bool, pc_any: bool, failing: set, chosen: int, eligible: dict) -> tuple | None:
    """The decision as (depth, file): None when none is taken (Phase M's setting stays), (0, None) for
    no speculation, and depth 1 on the old file, where Phase M left the depth-1 settings.
    `gated`: no verdicts, or the known negative failed or was not judged; `pc_any`: some MTP arm
    shown faster than the baseline; `failing`: the arms that fail the crash rule; `chosen`: the
    rule's depth with failing arms taken out; `eligible[n]` with failing arms taken out. A depth-2 arm
    that fails leaves the known negative not judged, so it gates the decision whatever `gated` says."""
    if gated or not pc_any or ARM[2] in failing or NOSTREAM in failing:
        return (0, None) if ARM[2] in failing or NOSTREAM in failing else None
    ok = {n: eligible.get(n, False) and ARM[n] not in failing for n in DEPTHS}
    if ok.get(chosen):
        depth = chosen
    elif ok[SETTING]:
        depth = SETTING
    else:
        depth = min((n for n in DEPTHS if ok[n]), default=0)
    return (0, None) if depth == 0 else (depth, "old" if depth == 1 else "new")


# ------------------------------------------------------------ the text ----
WIDTH = 78
ITEM = re.compile(r"^(- |\d+\. )")
MARKDOWN = re.compile(r"(- |\* |\+ |\d+[.)] |#{1,6} |\||>)")


def wrap(unit: str) -> str:
    """One paragraph or list item wrapped at WIDTH, a number and its per cent sign on one line;
    no later line may start what Markdown reads as a list, heading, table row or quote."""
    if unit.startswith("#"):
        return unit
    m = ITEM.match(unit)
    pre = m.group(1) if m else ""
    body = re.sub(r"(\d) (%|h\b|s\b)", "\\1\u00a0\\2", unit[len(pre):])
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


def lv(x: float) -> str:
    return MP.level(x)


def listed(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def prob(p: float) -> str:
    return "below 0.001" if p < 0.001 else f"{p:.3f}"


def r2(x: float) -> str:
    return str(D.round2(x))


def span(lo: float, hi: float) -> str:
    a, b = r2(lo), r2(hi)
    return a if a == b else f"{a} to {b}"


# ------------------------------------------------------------------ main ----
def main() -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sec = figures()
    sys.stdout.write(sec if "--section" in sys.argv[1:] else buf.getvalue())
    return 0


def figures() -> str:
    rows, order, blocks, data = load_m1()
    hrows, horder, hblocks, _, hdata = IP.load_h1()
    if horder != order:
        raise SystemExit("Phase M's prompts are not Phase H's, in the same order")
    out = read("analysis/i_predictions_output.md")
    m = re.search(r"^Its prompts, in the prompt file's order: (.*)\.$", out, re.M)
    if not m:
        raise SystemExit("analysis/i_predictions_output.md: no list of the long set")
    long_set = re.findall(r"`([^`]+)`", m.group(1))
    PL, P = len(long_set), len(order)
    if PL < Q2_MIN or any(t not in order for t in long_set):
        raise SystemExit(f"the long set is not {PL} of Phase H's prompts")
    others = [t for t in order if t not in long_set]
    mf = m_figures()
    ret16k, k = IP.kv_slope()
    arm_over, req_over, _ = IP.run_overheads(hrows, hdata)
    path, sha, size = new_file()
    pil = pilot_steps(hrows, long_set)
    m_hours = m_square_time()
    B = BLOCKS
    words = {3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten"}

    print("# Phase I on the new file: predictions and planning figures\n")
    print("Written by `analysis/i2_predictions.py`. A derivation, not evidence; every input is named where it "
          "is read. `--section` prints the revision of PREREGISTRATION.md's Phase I that these figures "
          "support.\n")

    # ---- inputs
    print("## Inputs from Phase M\n")
    print(f"`{RUN_M}`: {P} prompts, {len(blocks)} blocks, every request of `{BASE}` and of "
          + listed(f"`{ARM[n]}`" for n in DEPTHS) + " counted, each arm's length for a prompt the same in every "
          "block, no row streamed.\n")
    print("| arm | prompts at the 512-token cap | of the long set | tokens a step, long set |")
    print("|---|---|---|---|")
    at_cap = {}
    for a in (BASE, *ARM.values()):
        at_cap[a] = sum(rows[(a, 0, t)]["predicted_n"] == CAP_M for t in long_set)
        tps = "1" if a == BASE else f"{tokens_a_step(rows, a, long_set, blocks):.3f}"
        print(f"| `{a}` | {sum(rows[(a, 0, t)]['predicted_n'] == CAP_M for t in order)} | {at_cap[a]} | {tps} |")
    full = [n for n in (0, 1, 2, 3) if at_cap[BASE if n == 0 else ARM[n]] == PL]
    if full != [0, 1, 2, 3] or at_cap[ARM[4]] >= PL:
        raise SystemExit("the sentence on the long set at the cap no longer fits Phase M's lengths")
    fam = mf["fam"]
    pcm = {n: fam[("positive control", ARM[n], BASE)] for n in DEPTHS}
    chm = {n: fam[("choice", ARM[n], ARM[3])] for n in (1, 2, 4)}
    clm = {n: fam[("post's claim", MP.NEW[n], ARM[2])] for n in (3, 4, 5)}
    pc5 = fam[("positive control", MP.NEW[5], BASE)]
    # the words below state these of Phase M's verdicts; stop when the report says otherwise
    if any(pcm[n][3] != "faster; eligible" for n in DEPTHS):
        raise SystemExit("Phase M's report: a depth of 1 to 4 not faster and eligible, as question 3(a) says")
    if chm[1][3] != "more than 2 % slower":
        raise SystemExit("Phase M's report: depth 1 not more than 2 % slower than depth 3, as question 3(a) says")
    if not chm[2][3] == chm[4][3] == "near":
        raise SystemExit("Phase M's report: depth 2 or 4 not near depth 3, as question 3(a) says")
    if not clm[3][3] == clm[4][3] == "not shown either way":
        raise SystemExit("Phase M's report: depth 3 or 4 against depth 2 shown, where the text says neither was")
    if not float(pc5[0]) < min(float(pcm[n][0]) for n in (2, 3, 4)):
        raise SystemExit("Phase M's report: depth 5 is not the slowest of depths 2 to 5")
    if not float(pcm[3][0]) > float(pcm[2][0]):
        raise SystemExit("Phase M's report: depth 3 is not faster against the baseline than depth 2")
    if fam[("choice", MP.NEW[5], ARM[3])][3] != "near":
        raise SystemExit("Phase M's report: depth 5 not near depth 3, as the text says")
    if any(pcm[n][4] != f"{100 * MP.PC_LEVEL:.2f}" for n in DEPTHS):
        raise SystemExit(f"Phase M's report: a positive control row not at the {lv(MP.PC_LEVEL)} % the text cites")
    if any(chm[n][4] != f"{100 * MP.CHOICE_TWO_SIDED:.2f}" for n in (1, 2, 4)):
        raise SystemExit("Phase M's report: a choice row not at the two-sided level whose upper end is the "
                         f"one-sided {lv(MP.CHOICE_ONE_SIDED)} % the text cites")
    if mf["head1"][1] != "slower":
        raise SystemExit("Phase M's report: the head at depth 1 not shown slower, as the text says")
    if mf["later"] != ("new", str(SETTING)):
        raise SystemExit(f"Phase M's report: later phases not on the new file at depth {SETTING}, as the text says")
    if mf["depth1"] != ("old", "1"):
        raise SystemExit("Phase M's report: the depth-1 settings not on the old file at depth 1, as the text says")
    if mf["texts2"][0] != 0:
        raise SystemExit("Phase M's report: the two heads' texts at depth 2 differ, where the text says they do not")
    print("\nFrom `" + M_REPORT + "`: the positive control (99 %) " + "; ".join(
        f"depth {n} {pcm[n][0]} ({pcm[n][1]} to {pcm[n][2]}, {pcm[n][3]})" for n in DEPTHS)
        + "; against depth 3, the reference, " + "; ".join(f"depth {n} {chm[n][0]} ({chm[n][3]})" for n in (1, 2, 4))
        + "; against depth 2, " + "; ".join(f"depth {n} {clm[n][0]} ({clm[n][3]})" for n in (3, 4, 5))
        + f"; over the {P - mf['cap_out']} prompts at which every request reached 512 tokens, depth 3 over depth "
        f"2 {mf['cap_32']} (not judged). The old file's arms against Phase H's run of them: "
        + ", ".join(f"`{a}` {x}" for a, x in mf["vs_h"].items()) + f". Depth 5 against the baseline {pc5[0]}, "
        f"against depth 3 {fam[('choice', MP.NEW[5], ARM[3])][0]} ({fam[('choice', MP.NEW[5], ARM[3])][3]}); the "
        f"head at depth 1 {mf['head1'][0]} ({mf['head1'][1]}); later phases on the {mf['later'][0]} file at depth "
        f"{mf['later'][1]}, the depth-1 settings on the {mf['depth1'][0]} file at depth {mf['depth1'][1]}; the two "
        f"heads' texts at depth 2 differ in {mf['texts2'][0]} of {mf['texts2'][1]:,} pairs. "
        f"Phase M chose depth {SETTING} with depths 2, 3, 4 and 5 near depth 3; {mf['total']:,} of {mf['total']:,} "
        f"requests counted, and none of the {mf['crash_lines']} lines of its crash rule has a crash.")
    moved = max(abs(math.log(float(x))) for x in mf["vs_h"].values())
    print(f"\nTwo sessions of the same arms moved by at most {100 * (math.exp(moved) - 1):.2f} %. Phase M's "
          f"square ran {m_hours[0]} h against its estimate of {m_hours[1]} to {m_hours[2]} h.")
    print(f"\nThe new file: `{path}`, sha256 `{sha}`, {size:,} bytes (`{RECORD}`).")

    # ---- where the gain was lower: between prompts
    print("\n## Where the gain was lower at the cap\n")
    h_steps = sum("steps" in r or "stream" in r for r in hrows.values())
    hb, h2 = IP.BASE, IP.N2
    hn = {(a, t): hrows[(a, 0, t)]["predicted_n"] for a in (hb, h2) for t in order}
    both_cap = [t for t in order if hn[(hb, t)] == CAP_M and hn[(h2, t)] == CAP_M]
    both_below = [t for t in order if hn[(hb, t)] < CAP_M and hn[(h2, t)] < CAP_M]
    g_cap, g_below = geo_pairs(hrows, h2, hb, hblocks, both_cap), geo_pairs(hrows, h2, hb, hblocks, both_below)
    print(f"Phase H: {h_steps} of its {len(hrows):,} counted rows were streamed or carry a step, so each rate is "
          "a whole response's; each arm's response to a prompt had the same length in every block "
          "(`analysis/i_predictions.py` checks it), so the class of a prompt's request pairs is the prompt's. "
          f"`{h2}` over `{hb}`, geometric mean of per-request ratios: {g_cap:.4f} over the {len(both_cap)} prompts at "
          f"which both reached the cap, {g_below:.4f} over the {len(both_below)} at which both stopped before it.")
    if h_steps or not g_cap < g_below:
        raise SystemExit("Phase H's lower gain at the cap is not what the text says")
    gl = {n: math.exp(IP.components(rows, ARM[n], BASE, long_set, blocks)["m"]) for n in DEPTHS}
    go = {n: math.exp(IP.components(rows, ARM[n], BASE, others, blocks)["m"]) for n in DEPTHS}
    if not all(gl[n] < go[n] for n in DEPTHS):
        raise SystemExit("on the new file the long set's gain is not lower at every depth")
    print(f"\nPhase M, the new file, Phase H's estimator: MTP over the baseline over the long set's {PL} prompts "
          + ", ".join(f"{gl[n]:.4f}" for n in DEPTHS) + f" at depths 1 to 4, and over the other {len(others)} "
          + ", ".join(f"{go[n]:.4f}" for n in DEPTHS) + ".")

    print("\n## The old file's load pilot past 512 tokens\n")
    tag = pil[1][0]
    print(f"`{PILOT_OLD}` keeps counts and no time. Its response to `{tag}` (in the long set) ran to {CAP:,} tokens "
          "on each streamed arm. Tokens a step, (n - 1) / (n - 1 - accepted):\n")
    print("| depth | Phase H, tokens 1 to 512 (every block) | the pilot, whole response | the pilot, tokens 513 on, "
          "taking its first 512 as Phase H's |")
    print("|---|---|---|---|")
    for n in (1, 2):
        print(f"| {n} | {pil[n][1]:.3f} | {pil[n][2]:.3f} | {pil[n][3]:.3f} |")
    if not all(pil[n][3] >= pil[n][1] for n in (1, 2)):
        raise SystemExit("the pilot's tokens a step fell past 512; the text says they did not")

    # ---- variances
    terms = {}
    for d in ALTS:
        terms[("ch", d, "all")] = IP.components(rows, ARM[SETTING], ARM[d], order, blocks)
        terms[("ch", d, "long")] = IP.components(rows, ARM[SETTING], ARM[d], long_set, blocks)
    for n in DEPTHS:
        terms[("pc", n)] = IP.components(rows, ARM[n], BASE, order, blocks)
        terms[("pcl", n)] = IP.components(rows, ARM[n], BASE, long_set, blocks)
    terms["KN"] = IP.components(rows, ARM[2], MP.OLD[2], order, blocks)
    terms["K"] = IP.components(rows, BASE, MP.OLD_BASE, order, blocks)
    print("\n## Planning variances (Phase M, the new file, by prompt and block)\n")
    print("| key | contrast | P | estimate | s2_prompt | s2_block | s2_resid |")
    print("|---|---|---|---|---|---|---|")
    what = {"KN": f"stand-in for the known negative: `{ARM[2]}` against `{MP.OLD[2]}`, the same text in every pair",
            "K": f"`{BASE}` against `{MP.OLD_BASE}`"}
    for key, v in terms.items():
        lab = what.get(key) if isinstance(key, str) else (
            f"depth 2 against depth {key[1]}, {'the 100 prompts' if key[2] == 'all' else 'the long set'}"
            if key[0] == "ch" else f"depth {key[1]} against the baseline, "
            f"{'the 100 prompts' if key[0] == 'pc' else 'the long set'}")
        print(f"| {key if isinstance(key, str) else '-'.join(map(str, key))} | {lab} | {v['P']} | "
              f"{math.exp(v['m']):.4f} | {v['sp']:.3e} | {v['sb']:.3e} | {v['se']:.3e} |")
    print("\nNegative components are taken as 0. Phase M read responses cut at 512 tokens, not streamed; its terms "
          "stand for this run's. Question 2's terms are twice those of the long set's positive control (the upper "
          "stand-in) or the same with no prompt term (the lower), as in `analysis/i_predictions.py`.")

    # ---- the rule's thresholds and power
    print(f"\n## Question 1 at {B} blocks\n")
    print(f"Depth 2 against each alternative, the one-sided {lv(CHOICE_ONE_SIDED)} % upper bound (the upper end of "
          f"the two-sided {lv(CHOICE_TWO_SIDED)} % interval) against {NEAR}: the estimate of depth 2 over depth d "
          f"below which depth 2 is shown more than 2 % slower, and the true ratio at which it is so shown with "
          f"probability {HP.POWER:.2f}.\n")
    print("| alternative | set | prompts | standard error | threshold | shown with 0.80 at |")
    print("|---|---|---|---|---|---|")
    thr, need, se_q = {}, {}, {}
    for d in ALTS:
        for s, p in (("all", P), ("long", PL)):
            se, df = HP.plan(terms[("ch", d, s)], p, B)
            q = A.t_quantile(CHOICE_ONE_SIDED, df)
            se_q[(d, s)] = (se, q)
            thr[(d, s)] = NEAR * math.exp(-q * se)
            need[(d, s)] = NEAR * math.exp(-(q + A.t_quantile(HP.POWER, df)) * se)
            print(f"| {d} | {s} | {p} | {100 * se:.2f} % | {thr[(d, s)]:.4f} | {need[(d, s)]:.4f} |")

    print("\n## The model's ratios over whole responses\n")
    print("Phase M's requests carried past 512 tokens block by block, the K/V factor on every token past 512 "
          f"(Phase B: q8_0 decode at 16,384 tokens of context ran at {ret16k:.4f} of the rate at 0), then Phase "
          "H's estimator.\n")
    for sc, w in SCENARIOS.items():
        print(f"- {sc}: {w}")
    print("\n| comparison | prompts | a | b | c |")
    print("|---|---|---|---|---|")
    mod = {}
    for n in DEPTHS:
        mod[("pc", n)] = {sc: model_estimate(rows, ARM[n], BASE, order, blocks, sc, k) for sc in SCENARIOS}
        print(f"| depth {n} over the baseline | {P} | " + " | ".join(f"{mod[('pc', n)][sc]:.4f}" for sc in SCENARIOS)
              + " |")
    for d in ALTS:
        for s, ps in (("all", order), ("long", long_set)):
            mod[(d, s)] = {sc: model_estimate(rows, ARM[SETTING], ARM[d], ps, blocks, sc, k) for sc in SCENARIOS}
            print(f"| depth 2 over depth {d} | {len(ps)} | " + " | ".join(f"{mod[(d, s)][sc]:.4f}" for sc in SCENARIOS)
                  + " |")
    rho = {d: min(PL / P * se_q[(d, "long")][0] / se_q[(d, "all")][0], 0.999) for d in ALTS}
    print(f"\nHow likely depth 2 is to be left, at {B} blocks, if a scenario's ratios are the true ones: each "
          "estimate normal about its true log ratio with the planning standard error, the two sets' estimates "
          "correlated through the long set's prompts (correlation " + ", ".join(f"{rho[d]:.2f}" for d in ALTS)
          + " for depths 1, 3 and 4, as `analysis/i_predictions.py` takes it). Depth 2 is left only if an "
          "alternative passes, so the chance is at most the sum over the alternatives and at least the largest.\n")
    print("| scenario | " + " | ".join(f"depth {d}: shown over 100 / long / both" for d in ALTS)
          + " | left, at most |")
    print("|---|" + "---|" * len(ALTS) + "---|")
    p_left, p_set = {}, {}
    for sc in SCENARIOS:
        cells, tot = [], 0.0
        for d in ALTS:
            z = {s: (math.log(NEAR) - se_q[(d, s)][1] * se_q[(d, s)][0] - math.log(mod[(d, s)][sc])) / se_q[(d, s)][0]
                 for s in SETS}
            both = IP.phi2(z["all"], z["long"], rho[d])
            p_set[(sc, d)] = (IP.phi(z["all"]), IP.phi(z["long"]))
            tot += both
            cells.append(f"{IP.phi(z['all']):.3f} / {IP.phi(z['long']):.3f} / {both:.3f}")
        p_left[sc] = tot
        print(f"| {sc} | " + " | ".join(cells) + f" | {tot:.3f} |")
    stays = all(p_left[sc] < 0.5 for sc in SCENARIOS)
    if not stays:
        raise SystemExit("the model no longer keeps depth 2; the predictions' words do not fit")
    p_any_set = max(max(v) for v in p_set.values())
    print("\nEach probability below 0.001 is printed so in the revision. None of the scenarios lets a deeper draft "
          "gain past 512 tokens. In scenario a, the factor by which an alternative's tokens past 512 would have to "
          "run faster than its own Phase M rate for depth 2 over it to reach the threshold:\n")
    print("| alternative | the 100 prompts | the long set |")
    print("|---|---|---|")
    fast = {}
    for d in ALTS:
        for s, ps in (("all", order), ("long", long_set)):
            fast[(d, s)] = needed(rows, d, ps, blocks, k, thr[(d, s)])
        print(f"| {d} | {fast[(d, 'all')]:.4f} ({100 * (fast[(d, 'all')] - 1):.1f} %) | "
              f"{fast[(d, 'long')]:.4f} ({100 * (fast[(d, 'long')] - 1):.1f} %) |")

    print("\n## The rule on patterns of verdicts\n")
    print("`rule` in this script, the reference for `analysis/i_report.py`: each row's verdicts (depth 2 shown more "
          "than 2 % slower than the alternative, on the 100 prompts / the long set) and estimates (the alternative "
          "over depth 2).\n")
    print("| case | depth 1 | depth 3 | depth 4 | depth |")
    print("|---|---|---|---|---|")
    cases = [
        ("nothing shown", {}, {}),
        ("depth 3 on the 100 prompts alone", {(3, "all"): True}, {}),
        ("depth 3 on the long set alone", {(3, "long"): True}, {}),
        ("depth 1 on the 100 prompts, depth 3 on the long set", {(1, "all"): True, (3, "long"): True}, {}),
        ("depth 3 on both", {(3, "all"): True, (3, "long"): True}, {}),
        ("depths 3 and 4 on both, depth 4's smaller estimate 1 % higher",
         {(3, s): True for s in SETS} | {(4, s): True for s in SETS},
         {(3, "all"): 1.06, (3, "long"): 1.03, (4, "all"): 1.05, (4, "long"): 1.04}),
        ("depths 3 and 4 on both, depth 4's smaller estimate 3 % higher",
         {(3, s): True for s in SETS} | {(4, s): True for s in SETS},
         {(3, "all"): 1.06, (3, "long"): 1.03, (4, "all"): 1.07, (4, "long"): 1.06}),
        ("depths 1 and 3 on both, equal smaller estimates",
         {(1, s): True for s in SETS} | {(3, s): True for s in SETS},
         {(1, "all"): 1.04, (1, "long"): 1.03, (3, "all"): 1.05, (3, "long"): 1.03}),
        ("depths 1, 3 and 4 on both at 1.03, 1.04 and 1.06: depth 4 the reference, depth 3 within 2 % of it",
         {(d, s): True for d in ALTS for s in SETS},
         {(1, "all"): 1.03, (1, "long"): 1.03, (3, "all"): 1.04, (3, "long"): 1.04, (4, "all"): 1.06,
          (4, "long"): 1.06}),
    ]
    for name, sh, es in cases:
        est = {(d, s): es.get((d, s), 1.0) for d in ALTS for s in SETS}
        cell = {d: " / ".join(("shown " if sh.get((d, s)) else "") + f"{est[(d, s)]:.2f}" for s in SETS) for d in ALTS}
        print(f"| {name} | {cell[1]} | {cell[3]} | {cell[4]} | {rule(sh, est)} |")

    # ---- windows
    print("\n## The window comparison under the K/V model\n")
    pt_l = st.median(rows[(BASE, b, t)]["usage_prompt_tokens"] for t in long_set for b in blocks)
    mids = [(lo + hi) / 2 for lo, hi in IP.WINDOWS]
    print(f"Over the long set: median prompt {pt_l:.0f} tokens. MTP's gain in a later window over its gain in the "
          "first, with Phase M's tokens a step and gain over the long set and nothing else changing with position; "
          "the first figure of each range has a step pay for the cache once for each verified position, the second "
          "once for the step.\n")
    print("| depth | tokens a step | gain, window 1 | window 2 over 1 | window 3 over 1 |")
    print("|---|---|---|---|---|")
    q2, q2_cells = [], {}
    for n in DEPTHS:
        tau = tokens_a_step(rows, ARM[n], long_set, blocks)
        kd = [k * (pt_l + mm) for mm in mids]
        w = [(IP.window_gain(tau, gl[n], kd[0], kd[i], n + 1), IP.window_gain(tau, gl[n], kd[0], kd[i], 1))
             for i in (1, 2)]
        q2 += [x for pair in w for x in pair]
        q2_cells[n] = w
        print(f"| {n} | {tau:.3f} | {gl[n]:.4f} | " + " | ".join(f"{a:.4f} to {b:.4f}" for a, b in w) + " |")

    # ---- precision
    print(f"\n## Precision at {B} blocks\n")
    kn = HP.pct(HP.blocks_only_half_width(terms["KN"], P, B, KN_LEVEL))
    kk = HP.pct(HP.blocks_only_half_width(terms["K"], P, B, KN_LEVEL))
    pcs = [HP.pct(HP.half_width(terms[("pc", n)], P, B, PC_LEVEL)) for n in DEPTHS]
    q3 = [HP.pct(IP.session_half_width(terms[("pc", n)], P, B, len(blocks), Q3_LEVEL, True)) for n in DEPTHS]
    q3u = [HP.pct(IP.session_half_width(terms[("pc", n)], P, B, len(blocks), Q3_LEVEL, False)) for n in DEPTHS]
    q2w = {(n, p, up): HP.pct(HP.half_width(IP.doubled(terms[("pcl", n)], up), p, B, Q2_LEVEL))
           for n in DEPTHS for p in (Q2_MIN, PL) for up in (True, False)}
    # would the model's change be shown? the end of its range farther from 1 against each stand-in's
    # half-width, over the long set's prompts
    q2_raw = {(n, up): HP.half_width(IP.doubled(terms[("pcl", n)], up), PL, B, Q2_LEVEL)
              for n in DEPTHS for up in (True, False)}
    shown_q2 = {up: [(n, w + 2) for n in DEPTHS for w in (0, 1)
                     if max(abs(math.log(x)) for x in q2_cells[n][w]) > q2_raw[(n, up)]] for up in (True, False)}
    if shown_q2[True]:
        raise SystemExit("with the upper stand-in the model's change in a window would be shown; prediction 5's "
                         "words do not fit")
    if not shown_q2[False]:
        raise SystemExit("with the lower stand-in no window change of the model would be shown; prediction 5's "
                         "words do not fit")
    print(f"- the known negative's {lv(KN_LEVEL)} % half-width, blocks only: {kn} (KN), {kk} (K)")
    print(f"- the positive control's {lv(PC_LEVEL)} % half-widths, depths 1 to 4: " + ", ".join(pcs))
    print(f"- question 3's {lv(Q3_LEVEL)} % half-widths against Phase M's {len(blocks)} blocks, depths 1 to 4: "
          + ", ".join(q3) + " paired by prompt (" + ", ".join(q3u) + " unpaired)")
    print(f"- question 2's {lv(Q2_LEVEL)} % half-widths, lower to upper stand-in: " + "; ".join(
        f"depth {n} {q2w[(n, Q2_MIN, False)]} to {q2w[(n, Q2_MIN, True)]} with {Q2_MIN} prompts and "
        f"{q2w[(n, PL, False)]} to {q2w[(n, PL, True)]} with {PL}" for n in DEPTHS))
    print(f"- the model's change in a window (its range's end farther from 1) beyond question 2's half-width with "
          f"{PL} prompts: with the lower stand-in at " + listed(f"depth {n} window {w}" for n, w in shown_q2[False])
          + "; with the upper stand-in at none")

    # ---- cost
    print("\n## Cost\n")
    print(f"From Phase H's run: an arm-run took {arm_over:.1f} s beyond its requests and a request {req_over:.3f} s "
          "beyond its decode. Each arm-run sends the 100 prompts; the non-streamed arm costs what depth 2 does. The "
          "lower column has every response stop at 512 tokens.\n")
    print("| design | arms x blocks | requests | lower, h | a, h | b, h | c, h |")
    print("|---|---|---|---|---|---|---|")
    cost = {}
    for name, (arms, nb) in OPTIONS.items():
        v = {sc: nb * sum(arm_run_s(rows, a, order, blocks, "a" if sc == "lower" else sc, k, arm_over, req_over,
                                    CAP_M if sc == "lower" else CAP) for a in arms) / 3600
             for sc in ("lower", "a", "b", "c")}
        cost[name] = v
        print(f"| {name} | {len(arms)} x {nb} | {len(arms) * nb * P:,} | " + " | ".join(
            f"{v[sc]:.2f}" for sc in ("lower", "a", "b", "c")) + " |")
    reg = cost["six arms (registered)"]
    up_to = math.ceil(reg["c"])
    print(f"\nThe registered design is planned at up to about {up_to} h before the pilot, crashes and retries.")

    print("\n## Levels and thresholds\n")
    print(f"- known negative {lv(KN_LEVEL)} %, within {1 - EQUIV:.2f} to {1 + EQUIV:.2f}")
    print(f"- positive control {lv(PC_LEVEL)} %, eligible above {WORTH:.2f}")
    print(f"- question 1, one-sided {lv(CHOICE_ONE_SIDED)} % (two-sided {lv(CHOICE_TWO_SIDED)} %), against {NEAR}; "
          f"on one set at most {lv(1 - CHOICE_ONE_SIDED)} % for an alternative, at most "
          f"{lv(len(ALTS) * (1 - CHOICE_ONE_SIDED))} % over the three")
    print(f"- question 2 {lv(Q2_LEVEL)} %; question 3 {lv(Q3_LEVEL)} %, (a) at Phase M's {lv(MP.PC_LEVEL)} % and "
          f"one-sided {lv(MP.CHOICE_ONE_SIDED)} %")

    # ---- the predictions, as registered
    rng = {key: (min(v.values()), max(v.values())) for key, v in mod.items()}
    preds = [
        f"1. The known negative holds: its {lv(KN_LEVEL)} % interval lies within {1 - EQUIV:.2f} to "
        f"{1 + EQUIV:.2f}.",
        "2. Each of the four streamed MTP arms is faster than the baseline over whole responses and eligible.",
        "3. Over whole responses, point estimates rounded to two decimals: over the baseline, " + ", ".join(
            f"depth {n} {span(*rng[('pc', n)])}" for n in DEPTHS) + "; depth 2 over depth 1, 3 and 4, "
        + ", ".join(span(*rng[(d, 'all')]) for d in ALTS) + " over the 100 prompts and "
        + ", ".join(span(*rng[(d, 'long')]) for d in ALTS) + " over the long set.",
        "4. Depth 2 is not shown more than 2 % slower than depth 1, 3 or 4 on either set, so no alternative "
        "passes and the depth stays at 2 (scored on the six verdicts).",
        f"5. MTP's gain in windows 2 and 3 against window 1 rounds to {span(min(q2), max(q2))} at each of depths 1 "
        "to 4 (scored on the point estimates). Whether a change is shown is not predicted: with the lower "
        f"stand-in for question 2's terms, over the long set's {PL} prompts, the end of the model's range farther "
        "from 1 would be shown at "
        + listed(f"depth {n} window {w}" for n, w in shown_q2[False]) + ", and with the upper stand-in at none.",
        "6. On window 1, depths 1 to 4 over the baseline round to " + ", ".join(
            r2(float(pcm[n][0])) for n in DEPTHS) + ", as in Phase M; Phase M's verdicts recur; for no depth is "
        "window 1 shown to differ from Phase M.",
    ]
    print("\n## Predictions, as registered\n")
    print("\n".join(preds))

    # ---- the revision's text
    pt_max = max(r["usage_prompt_tokens"] for r in hrows.values())
    standing = [label for label, _ in STANDING if label]
    streamed = len(ARMS) - 1
    units = [
        HEADING,
        "Written after Phase M's results and before any Phase I data. The only Phase I data so far is the load "
        f"pilot `{PILOT_OLD}`, which ran the four arms registered above on the old file and whose control passed; "
        "no Phase I run or smoke test has taken place. Phase M decided that later phases use the new file at "
        "depth 2, and its \"What the outcome changes next\" said that Phase I's registration would be revised to "
        "run on the new file, before any Phase I data and in a commit of its own; this is that revision. The "
        "text above stays as it was written, as the record of what was registered. Every planning figure below "
        "is printed by `analysis/i2_predictions.py`, whose output is `analysis/i2_predictions_output.md`, and "
        "`python3 analysis/i2_predictions.py --section` prints this subsection whole.",
        "**What stands.** This revision replaces Phase I's registration above and its revision of 2026-12-09, "
        "except the following, which stand as written: " + "; ".join(standing[:-1]) + "; and " + standing[-1]
        + ". No standing part names an arm of this run: the arms \"Prompts\" names are Phase H's, whose run "
        "defines the long set. Every other part of the text above is replaced, and what of it still holds is "
        "restated below.",
        "**Why the depths change.** Phase M chose depth 2 on the new file by Phase A's rule, at the 512-token "
        "cap, with depth 3 the highest estimate and depths 2, 4 and 5 near it: depth 3 over depth 2 was "
        f"{clm[3][0]} and depth 4 over depth 2 {clm[4][0]}, neither shown either way, and depth 5 over depth 2 "
        f"{clm[5][0]}. Over the {P - mf['cap_out']} prompts at which every Phase M request reached 512 tokens "
        f"(described, not judged), depth 3 over depth 2 was {mf['cap_32']}. This run keeps Phase M's depth unless "
        "responses of up to 2,048 tokens show depth 2 more than 2 % slower than another depth on both of Phase "
        "I's prompt sets: the two-set rule of the registration above, with depth 2 now the depth that stays. It "
        "runs depth 1, the depth below, and depths 3 and 4, Phase M's reference and the depth above it, and not "
        "depth 5, the slowest of depths 2 to 5 at 512 tokens.",
        "**Questions.** On the #33778 build and the new file, one request at a time, thinking on: (1) whether "
        "depth 2, Phase M's setting, holds when responses run to 2,048 tokens: whether, over whole responses, it "
        "is shown more than 2 % slower than depth 1, 3 or 4 on Phase H's 100 prompts and on the long set; (2) "
        "whether MTP's gain over no speculation changes from the first 512 tokens of a response to tokens 513 to "
        "1,024 and 1,025 to 2,048, at depths 1 to 4, within the responses that run that far; (3) whether this "
        "run's first 512 tokens reproduce Phase M's ratios on the new file. The answer to (1) sets the depth of "
        "later phases; (2) and (3) are reported with it and change nothing.",
        f"**The file.** Every arm loads the new file, `{path}`, sha256 `{sha}`, {size:,} bytes, with its second "
        "file, as Phase M registers them (\"The two files\"), on the build \"Build\" registers. The old file is "
        "not run. A request's server must name the new file as the model it loads, and each MTP server must "
        "create its draft context against it, as in Phase M.",
        f"**Arms.** {words[len(ARMS)].capitalize()}, in one {len(ARMS)} x {len(ARMS)} Williams square, {words[B]} "
        f"blocks, row order shuffled with seed {SEED}, which no earlier phase or draft uses: `{BASE}` and "
        f"`spec-mtpe-nN-pr33778{MP.SUFFIX}` for N = 1, 2, 3 and 4, whose requests are streamed, and "
        f"`{NOSTREAM}`, the depth-2 server again with requests not streamed (the known negative, below). The "
        "server is Phase A's, with Phase E's flags, as Phases H and M ran it on this build: q8_0 K/V, `-c "
        "16384`, one slot, the default `-ub`. Each arm's argv is that of Phase M's arm of the same name: Phase "
        "H's argv at its depth, at depths 3 and 4 Phase H's depth-2 argv with `--spec-draft-n-max` 3 or 4, and "
        "`-m` naming the new file; the two depth-2 arms have the same argv. Driver `bench/run_d.sh` with "
        "`D_RUN=i1`; report `analysis/i_report.py`. The runner's square has one block for each arm, two for each "
        "when the number of arms is odd, and refuses a truncated square: five arms, without depth 4, would take "
        f"ten blocks ({cost['five arms (no depth 4)']['a']:.2f} to {cost['five arms (no depth 4)']['c']:.2f} h), "
        "and four without the baseline would lose the positive control, eligibility, the crash rule's reference "
        "and question 2, each of which this registration uses.",
        "**Requests.** Phase H's: temperature 0, seed 42, thinking at the template's default, no `logprobs`, "
        "`cache_prompt` false, one request at a time after a warm-up, with `max_tokens` 2048: a response ends "
        f"when the model stops or at 2,048 tokens. The longest prompt in Phase H was {pt_max} tokens, so a "
        f"request needs at most {pt_max + CAP:,} of the 16,384 tokens of context, and `-c 16384` stands. The "
        f"{words[streamed]} streamed arms add `\"stream\": true`, `\"stream_options\": {{\"include_usage\": "
        "true}` and `\"timings_per_token\": true`; the non-streamed arm sends the same body with `\"stream\": "
        "false` and without `stream_options`. On the new file in Phase M, the baseline and depths 1 to 3 reached "
        f"the 512-token cap at all {PL} prompts of the long set in every block, and depth 4 at {at_cap[ARM[4]]}.",
        "**Windows.** This paragraph replaces \"Windows\" above, and the standing first paragraph of "
        "\"Analysis\" reads its \"by window as above\" as this one. Window 1 is tokens 1 to 512 of a response, "
        "window 2 tokens 513 to 1,024, window 3 tokens "
        "1,025 to 2,048. Only chunks that carry `timings` place a window. A window's end is the last such chunk "
        "with the same `predicted_ms` as the first one whose `predicted_n` reaches 512 (1,024): the end of the "
        "step that generated the window's last token, as far as the stream shows it. Window 3 ends at the final "
        "`timings`. Window 1's rate is `predicted_n / predicted_ms` at its end, Phase M's rate for a response "
        "cut there; a later window's rate is the rise in `predicted_n` over the rise in `predicted_ms` since the "
        "previous window's end. A response has a window when it reaches the window's last token, except that "
        "window 1 of a response shorter than 512 tokens is the whole response, as in Phases H and M. Tokens "
        "without a chunk of their own are counted only from the rise in `predicted_n` between consecutive chunks "
        "that carry `timings`. Held-back tokens move a window's end in two ways. When the last tokens of a step "
        "carry no `timings` of their own, the end falls up to the depth's tokens short of the step's end, and "
        "those tokens fall in the next window without their time. When every token of the step that generated "
        "token 512 (1,024) is held back, or a hold runs past the end of that step, the first chunk to reach it "
        "belongs to a later step: the window ends late, at that step's end, and holds more tokens with their "
        "time. The report counts, for each arm and window, the ends placed more than the depth past the "
        "window's last token, and the tokens without a chunk of their own. Window 1 is not exactly what Phase M "
        "measured: near its cap the server shortened the last drafts so that token 512 ended a step "
        "(`get_n_draft_max`, server-context.cpp 609-627), while here the step that generates token 512 may "
        "generate up to the depth's tokens more.",
        "**Streaming and the known negative.** With `stream` on, the server parses the whole message again for "
        "each partial result (`common_chat_session::feed`, `common/chat.cpp` 2072-2080), so its work for each "
        "token grows with the response, on the vCPUs its decoding threads use. Whether it costs decode time is "
        "not known. If it does, the cost grows with the tokens sent a second and with the position in the "
        "response, which is what question 2 compares. On the new file the tokens sent a second are not most at "
        f"depth 2: in Phase M, at the 512-token cap, depth 3 ran at {pcm[3][0]} of the baseline's rate and "
        f"depth 2 at {pcm[2][0]}. The known negative is the depth-2 server, Phase M's setting, with and without "
        f"streaming: `{ARM[2]}` against `{NOSTREAM}`, whole responses, per block over prompts, as Phase A's "
        f"noise floor, its {lv(KN_LEVEL)} % interval within {1 - EQUIV:.2f} to {1 + EQUIV:.2f}. It shows that "
        "streaming and the reader cost the depth-2 arm less than 1 % of its whole-response rate, and that the "
        "estimator's block term holds; a cost that rises with the tokens sent a second would be larger at depth "
        "3, and a cost confined to late windows that averages out over a response it cannot see. If the known "
        "negative fails or is not judged, the run gives no other verdict: every other comparison sets streamed "
        "arms against each other or against Phase M, and a cost that rises with the tokens sent a second would "
        "differ between the depths, while later phases do not stream.",
        f"**Rules.** Phase H's \"Rules\" apply, with its resume, retry rounds, crash classes P, D and O and crash "
        f"rule, each MTP arm, `spec-mtpe-nN-pr33778{MP.SUFFIX}` for N = 1 to 4 and `{NOSTREAM}`, tested against "
        f"`{BASE}`, with the two items of \"Rules\" above that stand and these:",
        "- A request's server must name its build's commit, have its build's libraries and name the new file as "
        "the model it loads, and an MTP server must create its draft context against that file.",
        "- A prompt is left out of every comparison if any counted request for it fails Phase A's 32-token or "
        f"ending rule. A comparison needs, for each prompt kept, {words[MIN_BLOCKS]} of the {words[B]} blocks in "
        "which both of its requests counted. Over the 100 prompts it is not judged with more than ten of them "
        f"left out or short of blocks, over the long set with more than five of its {PL}, and a window "
        f"comparison is not judged with fewer than {Q2_MIN} prompts.",
        "No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest of the square or a retry "
        "that differs from the registered one, a prompt file whose sha256 differs from the one registered, a "
        "build whose tree or libraries differ from its record, a model file whose sha256 differs from the one "
        "above, or a server log or draft context that names another file; and none but the known negative's "
        "when the known negative fails or is not judged.",
        "**Families.** Bonferroni within each family over its comparisons, none across families, as in Phases H "
        "and M:",
        f"- **Known negative:** as \"Streaming and the known negative\" says, {lv(KN_LEVEL)} %.",
        f"- **Positive control and eligibility:** `spec-mtpe-nN-pr33778{MP.SUFFIX}` for N = 1 to 4 against "
        f"`{BASE}`, whole responses, the 100 prompts, {lv(PC_LEVEL)} % (Bonferroni over four depths). An arm is "
        f"faster when the interval lies above 1; a depth is eligible when its lower bound is above {WORTH:.2f}.",
        "- **Question 1, the choice:** for each alternative d of 1, 3 and 4 and each set, the 100 prompts and the "
        f"long set, `{ARM[2]}` against `spec-mtpe-nd-pr33778{MP.SUFFIX}` over whole responses. On a set, depth 2 "
        f"is shown more than 2 % slower than depth d when the one-sided {lv(CHOICE_ONE_SIDED)} % upper bound of "
        f"that ratio (the upper end of the two-sided {lv(CHOICE_TWO_SIDED)} % interval) lies below {NEAR}: Phase "
        "A's one-sided 95 %, Bonferroni over the three alternatives within a set. An alternative passes when depth "
        "2 is shown so against it on both sets. Depth 2 is left only for an alternative that passes; if none "
        "passes, depth 2 stays. If two or more pass, the choice is made in Phase A's form on point estimates: "
        "each is taken at its smaller estimate over the two sets (depth d over depth 2), the reference is the "
        f"one with the highest, and the choice is the smallest depth whose estimate is at least {NEAR} of the "
        "reference's. This choice among alternatives that pass is not tested, and the README says so.",
        f"- **Question 2, the windows:** at depth N (1 to 4) and window w (2 and 3), per prompt and block, the log "
        f"ratio of `spec-mtpe-nN-pr33778{MP.SUFFIX}` to `{BASE}` in window w less the same in window 1, over the "
        "request pairs in which both responses reached window w's last token (1,024 or 2,048), "
        f"{lv(Q2_LEVEL)} % (Bonferroni over eight): MTP's gain falls (the interval lies below 1), rises (above "
        "1), or neither is shown. The prompts are those whose responses reach the window in this run, chosen by "
        "this run's lengths, which speculation changes. Both windows come from the same two responses, so the "
        "position in a response is separated from the kind of prompt, though not from what the model writes at "
        "that position.",
        f"- **Question 3, window 1 against Phase M:** over the 100 prompts, window 1, each "
        f"`spec-mtpe-nN-pr33778{MP.SUFFIX}` over `{BASE}` for N = 1 to 4, against Phase M's run of the same arms "
        f"(`{RUN_M}`: not streamed, the 512-token cap, {words[len(blocks)]} blocks). (a) Phase M's verdicts at "
        f"Phase M's levels: each depth faster than no speculation and eligible ({lv(MP.PC_LEVEL)} %), and against "
        "depth 3, Phase M's reference, depth 1 shown more than 2 % slower and depths 2 and 4 not (one-sided "
        f"{lv(MP.CHOICE_ONE_SIDED)} % upper bound against {NEAR}); each recurs or does not. (b) The difference of "
        "this run's window 1 from Phase M: per prompt, the mean of the log ratio over this run's blocks less its "
        f"mean over Phase M's {words[len(blocks)]}, averaged over prompts, with a prompt term and each run's block "
        f"term and Welch-Satterthwaite degrees of freedom, {lv(Q3_LEVEL)} % (Bonferroni over four): window 1 "
        "differs from Phase M, or no difference is shown. A difference has three possible sources, which this "
        "design does not separate: the session, streaming, which Phase M did not use, and Phase M's shorter "
        "drafts near its cap.",
        "Why the rule is so. Leaving depth 2 is the union, over the three alternatives, of an intersection over "
        "the two sets. When depth 2 is truly within 2 % of an alternative on at least one set, that alternative "
        f"passes with probability at most {lv(1 - CHOICE_ONE_SIDED)} %, the level on that set, whatever the other "
        "set shows, so the intersection needs no correction across the sets; when that holds for every "
        f"alternative, depth 2 is left wrongly with probability at most {lv(len(ALTS) * (1 - CHOICE_ONE_SIDED))} "
        "%, the sum over the three, which is why the correction is made within a set. Requiring the same "
        "alternative on both sets is the two-set rule: one alternative shown faster on one set and another on the "
        "other leave no depth shown faster than depth 2 on both. Every alternative that passes has been shown more "
        "than 2 % faster than depth 2 on both sets, so choosing among two or more changes nothing in that error; "
        "the smaller of an alternative's two estimates takes each at the set less favourable to it, as the rule "
        "asks both sets to agree. Among them the choice is Phase A's: the smallest depth not more than 2 % slower "
        "than the fastest, here on point estimates, since no test separates the alternatives, so that a "
        "difference smaller than the rule's own margin does not move the depth. Two other choices were "
        "considered: the higher estimate over the 100 prompts, which would let the 100 prompts decide alone, "
        "where a prompt whose responses stop early weighs as much as one whose responses run on, which is what "
        "the long set was added against; and the higher of the smaller estimates, which would take the larger "
        "depth for any difference, however small, with nothing tested between them.",
        "**Decision.** No decision is taken, and Phase M's setting, the new file at depth 2, stays, if no "
        "verdicts are computed, if the known negative fails or is not judged, or if no streamed MTP arm is shown "
        f"faster than no speculation over whole responses; then, if `{ARM[2]}` or `{NOSTREAM}` fails the crash "
        "rule, later phases run without speculation until a registered rerun. Otherwise, with D the alternative "
        "question 1 chooses, or depth 2 when none passes: D if it is eligible, otherwise depth 2 if it is "
        "eligible, otherwise the smallest eligible depth, otherwise no speculation. A comparison with an arm that "
        "fails the crash rule is not judged; an alternative whose arm fails it, or that is not judged on a set, "
        "does not pass; a depth not judged, or whose arm fails the crash rule, is not eligible; a failure of "
        "either depth-2 arm leaves the known negative not judged, and no decision is taken. If the setting is "
        "depth 1, later phases run depth 1 on the old file, as Phase M decided for the depth-1 settings, since "
        "the new head was shown slower there; this run does not measure the old file, and the README says so. "
        "The README says which case it was and why.",
        "The setting applies to one request at a time, with thinking on, on prompts below 65,536 tokens, on the "
        "#33778 build and the new file, or the old file at depth 1; responses past 2,048 tokens were not "
        "measured. Requests of 65,536 tokens or more, and phases with thinking off or requests in flight, keep "
        "what Phase M decided for them, the old file at depth 1; this run changes nothing there. Questions 2 and "
        "3 change nothing; the README reports them beside the decision.",
        "Described, not judged, besides the paragraph above that stands: each depth's rate and tokens a step by "
        "window, and every comparison of question 1 by window and by kind.",
        "**Predictions.** From `analysis/i2_predictions.py`, a derivation and not evidence. Phase M's requests on "
        "the new file are carried past 512 tokens block by block: a response Phase M cut at the cap runs to 2,048 "
        "tokens, and one that stopped before it is the same response; past 512 tokens (a) each arm keeps its own "
        "rate on that prompt, (b) every MTP arm decodes at depth 1's rate, the deeper drafts' margin gone, or (c) "
        "every MTP arm decodes at the baseline's rate, MTP's gain gone. Every token past 512 also takes longer as "
        f"the K/V cache grows: Phase B's q8_0 decode at 16,384 tokens of context ran at {ret16k:.4f} of the rate "
        "at 0, and a token's time is taken as linear in the context. Phase M's terms by prompt and block stand "
        "for this run's.",
        *preds,
        "Under the model, depth 2 is left with probability " + (
            f"{prob(max(p_left.values()))} in each scenario" if len({prob(p) for p in p_left.values()}) == 1
            else ", ".join(f"{prob(p_left[sc])} in scenario {sc}" for sc in SCENARIOS))
        + " (at most the sum over the three alternatives of the chance that one passes on both sets); on either "
        f"set alone no alternative is shown with probability above {p_any_set:.3f} in any scenario. None of the "
        "scenarios lets a deeper draft gain past 512 tokens, and the low chance follows from that: in scenario "
        "a, for the model's expected estimate to reach an alternative's threshold, that alternative's tokens "
        "past 512 would have to run faster than its own Phase M rate by about " + "; ".join(
            f"{100 * (fast[(d, 'all')] - 1):.1f} % over the 100 prompts and {100 * (fast[(d, 'long')] - 1):.1f} % "
            f"over the long set at depth {d}" for d in ALTS) + ". Question 1 is therefore expected to leave depth 2 "
        "where it is; what the run measures that no phase has is question 2 and the rates of responses that run "
        "to 2,048 tokens. Where the model's change in a window lies within question 2's half-width, question 2 "
        "may show nothing either way even if the model is right. Prediction 6 may fail, most likely at depths 3 "
        "and 4: here the step that generates token 512 may add up to the depth's tokens to window 1, while "
        "Phase M's server shortened its drafts near the cap.",
        f"What is known of the position in a response. The load pilot on the old file sent `{tag}`, in the long "
        f"set, and each streamed arm's response ran to 2,048 tokens. Its tokens a step over the whole response "
        f"were {pil[1][2]:.3f} at depth 1 and {pil[2][2]:.3f} at depth 2, against {pil[1][1]:.3f} and "
        f"{pil[2][1]:.3f} over the same prompt's first 512 tokens in Phase H, the same in all "
        f"{words[len(hblocks)]} blocks; taking the pilot's first 512 tokens as Phase H's, tokens 513 to 2,048 ran "
        f"at {pil[1][3]:.3f} and {pil[2][3]:.3f}, so tokens a step did not fall after token 512 in this one "
        "response (described). Not checked: that the pilot's first 512 tokens were Phase H's text, since the "
        "pilot keeps a sha256 of the whole text only, and the rate, since it keeps no time; it is one prompt and "
        "one request an arm, on the old file. Phase H's lower gain at the cap was measured between prompts: "
        f"`{h2}` over `{hb}`, geometric means of per-request ratios, was {g_cap:.4f} over the {len(both_cap)} "
        f"prompts at which both reached the cap and {g_below:.4f} over the {len(both_below)} at which both "
        "stopped before it. None of its requests was streamed, so it holds no rate within a response, and the "
        "prompts that reached the cap are also those whose responses ran longest; how much of the difference is "
        "the kind of prompt and how much the position in a response is what question 2 asks. On the new file "
        "Phase M measured the same between prompts: MTP's gain at depths 1 to 4 was " + ", ".join(
            f"{gl[n]:.4f}" for n in DEPTHS) + " over the long set and " + ", ".join(f"{go[n]:.4f}" for n in DEPTHS)
        + f" over the other {len(others)} prompts. The model's windows (prediction 5) take the cache's growth "
        "alone.",
        "A prediction is not scored when a comparison it uses is not judged or gives no verdict, or when it "
        "involves an arm that fails the crash rule, with one exception: in a run without verdicts prediction 1 "
        "alone is scored, on the known negative's interval, when the known negative was judged and the run's "
        "prompt file, build and model file are the registered ones.",
        "**Size and precision.** Phase M's terms by prompt and block on the new file stand for this run's; the "
        "known negative takes those of Phase M's depth-2 arms of the two files, whose texts were the same in "
        "every pair. The prompt term dominates every MTP comparison, so blocks buy little. "
        f"At {words[B]} blocks: the known negative's {lv(KN_LEVEL)} % half-width is {kn} ({kk} with Phase M's two "
        f"baselines' terms); the positive control's {lv(PC_LEVEL)} % half-widths are {listed(pcs)} at depths 1 to "
        "4; depth 2 is shown more than 2 % slower than depth 1, 3 or 4 when its estimate is below about "
        + ", ".join(f"{thr[(d, 'all')]:.4f}" for d in ALTS) + " over the 100 prompts and "
        + ", ".join(f"{thr[(d, 'long')]:.4f}" for d in ALTS) + " over the long set, and is so shown with "
        f"probability {HP.POWER:.2f} when its true ratio is " + ", ".join(f"{need[(d, 'all')]:.4f}" for d in ALTS)
        + " and " + ", ".join(f"{need[(d, 'long')]:.4f}" for d in ALTS) + f"; question 3's {lv(Q3_LEVEL)} % "
        f"half-widths against Phase M, paired by prompt with no prompt-by-run term, are {listed(q3)}. Question "
        f"2's {lv(Q2_LEVEL)} % half-widths rest on stand-ins, its terms taken as twice those of the long set's "
        "positive control (upper) or the same with no prompt term (lower): with "
        f"{Q2_MIN} prompts, " + listed(
            [f"{q2w[(n, Q2_MIN, False)]} to {q2w[(n, Q2_MIN, True)]} at depth {n}" for n in DEPTHS])
        + f"; with {PL}, " + listed(
            [f"{q2w[(n, PL, False)]} to {q2w[(n, PL, True)]} at depth {n}" for n in DEPTHS]) + ".",
        f"**Cost.** {len(ARMS) * B * P:,} requests: {reg['a']:.2f} h (scenario a) to {reg['c']:.2f} h (c) if every "
        f"response Phase M cut runs to 2,048 tokens, and {reg['lower']:.2f} h if none runs past 512, from Phase "
        f"M's rates and Phase H's {arm_over:.1f} s an arm-run and {req_over:.3f} s a request beyond decoding: up "
        f"to about {up_to} h. The pilot, crashes and retries add to it, and so may loading the file from disk: "
        f"Phase M's square ran {m_hours[0]} h against an estimate of {m_hours[1]} to {m_hours[2]} h that left it "
        f"out. No crash is planned for: Phase M's {mf['total']:,} requests had none.",
        "**Load pilot.** Before the run, with both clock offsets at 0 as \"Stock clocks\" says, "
        "`D_PILOT=load-i1` starts each of the "
        f"{words[len(ARMS)]} arms once with the run's argv and request bodies, warms it up and sends the first "
        "two prompts, the first of them in the long set. A check then confirms what Phase H's control confirmed "
        "(each server's commit, the libraries' sha256, the MTP arms' logged `n_max`, `n_min`, `p_min` and "
        "`backend_sampling`, a baseline that drafts nothing, peak memory at least 512 MiB under the 24,123 MiB "
        "CUDA reports, and stock clocks); that each server's log names the new file and each MTP server creates "
        "its draft context against it, as Phase M's pilot checked; that each streamed request meets \"Rules\": "
        "its closing events in order, the fields of every chunk that carries `timings`, no counter falling, only "
        "the chunks named there without `timings`, and the final `predicted_n` equal to the usage's "
        "`completion_tokens`; and that a window's end can be placed at every window the response reaches. The "
        "runner checks the stream as it reads it and the pilot keeps counts and the checks' outcomes, not the "
        "timings, so that nothing from which a decode rate could be derived is kept. Whether the streamed and "
        "non-streamed depth-2 responses have the same text is recorded. A failed check is a fault of the "
        "harness, the build or the file: it is repaired and the pilot run again; the pilot changes nothing else. "
        f"The pilot `{PILOT_OLD}` ran the old file and the four arms registered before this revision, so it does "
        "not let this run start: a new pilot on the new file is required. The run accepts a pilot of its own "
        "commit, or of an ancestor whose tree differs from the run's in this file alone.",
        "**What the harness must do.** Written out in `bench/I_HARNESS.md` before any of it is changed, as the "
        "first harness was:",
        f"- run the {words[len(ARMS)]} arms in one {len(ARMS)} x {len(ARMS)} Williams square of {words[B]} blocks "
        f"shuffled with seed {SEED}, each with `-m` naming the new file and Phase M's argv at its depth, the two "
        "depth-2 arms with the same argv, and `LOAD_I1` the same arms;",
        "- `bench/retest_runner.py` resolving `-mtp1207` and `-nostream` together under Phase I's settings, "
        "`-nostream` outermost, an arm's file and its stream read from its name;",
        "- send `max_tokens` 2048 and the streamed and non-streamed bodies of \"Requests\"; read each streamed "
        "response as server-sent events, skipping comment lines, rebuilding the reasoning and answer text, and "
        "keep for each request the end of every step with its counters, the chunks with and without `timings`, "
        "the tokens without a chunk of their own, the closing events' fields and the client's receive time of "
        "each kept chunk, the client on vCPUs 8 to 10; place the window ends, count those placed late, and "
        "compute window rates and tokens a step; treat a request as answered at `data: [DONE]` for the hang, "
        "and refuse one whose stream breaks \"Rules\", as the harness does now;",
        "- with `D_RUN=i1` and `D_PILOT=load-i1`, read the prompt file's sha256, the record's sha256, the hang, "
        "and the new file's path, sha256 and size from this section alone, the last as m1 reads them from Phase "
        "M's, and check both files against their sha256 before a pilot or a run;",
        "- refuse a request whose server log does not name the new file;",
        "- `bench/d_argv_check.py --i1` and `analysis/d_report.py`'s `RUNS[\"i1\"]` for the six arms, the new "
        "file, the six blocks and the seed;",
        "- `bench/i_control.py` for the six arms, with the pilot's checks above kept without timings and Phase "
        "M's checks of the file: each server's log names it and each MTP server's draft context "
        "(`mtp_draft_model`) is it; a pilot on the old file refused;",
        "- `analysis/i_report.py`: this revision's families, levels, rule, decision with its file, predictions "
        f"and described items; {words[MIN_BLOCKS]} of the {words[B]} blocks a prompt, in place of three of four; "
        "no verdicts from a run whose model file's sha256 differs from the one above or whose server log, or MTP "
        f"draft context, names another file; question 3 read against `{RUN_M}` in place of Phase H's run; the "
        f"crash rule against `{BASE}`; the registered numbers read from this revision's sentences; and each new "
        "guard with a mutation the suite kills.",
        "**Not in this phase.** The old file, which this run does not measure (a setting of depth 1 runs on it, "
        "as Phase M decided); the stock build; depths "
        "above 4; thinking off; requests in flight; long prompts; responses past 2,048 tokens; streaming's cost "
        "on the baseline, which the known negative does not measure; the card with its clock offsets.",
    ]
    print("\n## The revision's units\n")
    print(f"{len(units)} units; `--section` prints them wrapped at {WIDTH} columns.")
    return render(units)


if __name__ == "__main__":
    sys.exit(main())
