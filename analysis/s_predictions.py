#!/usr/bin/env python3
"""Phase S's registration: its design, rules, predictions and the figures they rest on, from committed records.

    python3 analysis/s_predictions.py              the figures, committed as analysis/s_predictions_output.md
    python3 analysis/s_predictions.py --section    PREREGISTRATION.md's Phase S section

Phase S runs depths 1, 2 and 3 against no speculation on 100 prompts that no run of this study has used
(bench/s_prompts.py). `decision` and the families are what analysis/s_report.py imports. Standard library only.
"""
from __future__ import annotations

import io
import json
import math
import random
import statistics as st
import sys
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g_predictions as GP  # noqa: E402
import m_predictions as MP  # noqa: E402
import n_predictions as NP  # noqa: E402
import p_predictions as PP  # noqa: E402
import q_predictions as QP  # noqa: E402
import r_predictions as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

PROMPTS = "bench/prompts/s_prompts.jsonl"
PROMPTS_SHA = "125460a68d13d3c0b14e7e8dce790e525ed0406f81bae3996e8632cfd9b6b4b0"
RUN_R = "results/r1_20261227_091754"
PILOT_R = "results/pilot/rload_20261227_065029"
CHAIN_R_PILOT = "results/chain_r_20261227/chain_rpilot_20261227_065028/chain.log"
CHAIN_R_RUN = "results/chain_r_20261227/chain_r1_20261227_091752/chain.log"
BLOCKS_R = 8

# ------------------------------------------------------------------ the design ----
SEED = 20261232
CONDITIONS = ("on", "off", "c2", "c4")
COND_TEXT = {"on": "thinking on, one request at a time", "off": "thinking off, one request at a time",
             "c2": "thinking on, two requests in flight", "c4": "thinking on, four requests in flight"}
SUFFIX = {"on": "", "off": PP.THINK_OFF, "c2": "-c2", "c4": "-c4"}
LEVEL = {"on": 1, "off": 1, "c2": 2, "c4": 4}
ONE_IN_FLIGHT = ("on", "off")
DEPTHS = (1, 2, 3)
KEYS = (0,) + DEPTHS                                 # 0: no speculation
# one 4 x 4 Williams square where one request is in flight (its precision is set by the prompts, not the
# repeats), two where the arm-run is the unit of the estimate
SQUARES = {"on": 1, "off": 1, "c2": 2, "c4": 2}
SUB_BLOCKS = {c: 4 * SQUARES[c] for c in CONDITIONS}
SUPER_BLOCKS = 8

# ------------------------------------------------------------------ the rules ----
E_LEVEL = 1 - 0.05 / (len(DEPTHS) * len(CONDITIONS))    # family E, twelve arms, two-sided
N_LEVEL = 1 - 0.10 / len(CONDITIONS)                    # families L and U, four each: 98.75 % one-sided
NEAR = 0.98
WORTH_IT = 1.01
LEFT_OUT_CAP = 15
MIN_SUB_ONE = 3                                      # sub-blocks a prompt needs, of 4, one in flight
MIN_SUB_F = 4                                        # sub-blocks a comparison in flight needs, of 8
KN_MAX_OUT = 10
KN_SHARE = PP.KN_SHARE
VERDICT_P = 0.8
RANGE_Z = 1.96
TRUE_RATIOS = (0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00)

Refused = R.Refused
need = R.need


def arm(depth: int, cond: str) -> str:
    return NP.arm("qwen4", depth) + SUFFIX[cond]


ARMS = tuple(arm(d, c) for c in CONDITIONS for d in KEYS)


def squares(seed: int = SEED) -> dict[str, list[list[str]]]:
    """Each condition's sub-blocks: the runner's 4 x 4 Williams square over its arms, its rows shuffled by the
    one generator, drawn on, off, c2, c4, then c2 and c4 again."""
    rng = random.Random(seed)
    out: dict[str, list[list[str]]] = {c: [] for c in CONDITIONS}
    for n in range(max(SQUARES.values())):
        for c in CONDITIONS:
            if n < SQUARES[c]:
                names = [arm(d, c) for d in KEYS]
                rows = [[names[i] for i in r] for r in GP.williams(len(names))]
                rng.shuffle(rows)
                out[c] += rows
    return out


def schedule(seed: int = SEED) -> list[dict]:
    """Every sub-block in the order it runs. Super-block s holds c2's and c4's sub-block s and one of the two
    conditions with one request in flight (on where s is even, off where s is odd, its sub-block s // 2), the
    three in (that one, c2, c4) rotated left by s mod 3."""
    sq = squares(seed)
    out = []
    for s in range(SUPER_BLOCKS):
        one = ONE_IN_FLIGHT[s % 2]
        here = [(one, s // 2), ("c2", s), ("c4", s)]
        here = here[s % 3:] + here[:s % 3]
        for c, k in here:
            out.append({"super": s, "cond": c, "sub": k, "arms": sq[c][k],
                        "after": out[-1]["arms"][-1] if out else None, "after_cond": out[-1]["cond"] if out else None})
    return out


# ------------------------------------------------------------------ the families and the decision ----
def family_e(m: float | None, se: float | None = None, df: float | None = None) -> dict:
    """A depth over its condition's no speculation, on the log scale: faster, and eligible."""
    out = R._family(m, se, df, E_LEVEL)
    out["faster"] = out["lo"] > 0 if out["judged"] else None
    out["eligible"] = out["lo"] > math.log(WORTH_IT) if out["judged"] else None
    return out


def family_n(m: float | None, se: float | None = None, df: float | None = None) -> dict:
    """Families L and U, a depth over the next one: shown more than 2 % slower; and, described, shown not
    more than 2 % slower."""
    out = R._family(m, se, df, N_LEVEL)
    out["shown"] = out["hi"] < math.log(NEAR) if out["judged"] else None
    out["within"] = out["lo"] > math.log(NEAR) if out["judged"] else None
    return out


def chosen(eligible: dict[int, bool], slower: dict[int, bool | None]) -> int:
    """The smallest eligible depth that is not shown more than 2 % slower than an eligible next one; 0 (no
    speculation) if no depth is eligible. `slower[d]` is family L's (d = 1) or U's (d = 2) verdict, None if not
    judged."""
    for d in DEPTHS:
        if eligible.get(d) and not (eligible.get(d + 1) and slower.get(d)):
            return d
    return 0


def decision(kn_holds: bool | None, eligible: dict[int, bool | None], slower: dict[int, bool | None],
             failing: frozenset = frozenset()) -> dict:
    """One condition: the depth the rule gives, and whether it bears the README's depth 2 out. `eligible[d]` is
    family E's "eligible" and `slower[d]` L's or U's "shown", each None if not judged; `failing` holds the depths
    whose arm fails the crash rule, which are not eligible and whose comparisons are not read. Nothing else the
    rule reads may be missing: that is no decision."""
    none = {"depth": None, "borne_out": None}
    if not kn_holds:
        return none
    if any(eligible.get(d) is None and d not in failing for d in DEPTHS):
        return none
    if any(slower.get(d) is None and not {d, d + 1} & failing for d in (1, 2)):
        return none
    eligible = {d: d not in failing and eligible.get(d) for d in DEPTHS}
    slower = {d: None if {d, d + 1} & failing else slower.get(d) for d in (1, 2)}
    depth = chosen(eligible, slower)
    return {"depth": depth, "borne_out": depth == 2 and slower[1] is not None and slower[2] is False}


# ------------------------------------------------------------------ the records ----
@lru_cache(maxsize=None)
def prompts() -> tuple[tuple[str, str], ...]:
    raw = R.pinned(PROMPTS, PROMPTS_SHA).decode("utf-8")
    out = tuple((x["tag"], x["kind"]) for x in (json.loads(y) for y in raw.split("\n") if y))
    need(len(out) == 100 and len({t for t, _ in out}) == 100, f"{PROMPTS}: not 100 prompts")
    need(not {t for t, _ in out} & {t for t, _ in R.prompts()}, f"{PROMPTS}: a prompt of Phase H's")
    return out


def records() -> dict:
    """The arms of earlier runs on Phase H's prompts that this phase's predictions read."""
    m = {0: MP.NEW_BASE, **{d: MP.NEW[d] for d in DEPTHS}}
    i = {0: MP.NEW_BASE, 1: MP.NEW[1], 2: MP.NEW[2]}
    out = {"M": (R.load(R.RUN_M, tuple(m.values()), R.BLOCKS_M), m),
           "I": (R.load(R.RUN_I, tuple(i.values()), R.BLOCKS_I), i),
           "N": (R.load(R.RUN_N, tuple(NP.arm("qwen4", d) for d in (0, 2, 3)), R.BLOCKS_N),
                 {d: NP.arm("qwen4", d) for d in (0, 2, 3)})}
    for c in ("off", "c2", "c4"):
        names = {0: R.arm("base", c), 1: R.arm("new1", c), 2: R.arm("new2", c)}
        out[f"R {c}"] = (R.load(RUN_R, tuple(names.values()), BLOCKS_R), names)
    return out


def within_kind(values: list[float], tags: list[str]) -> float:
    """The pooled within-kind variance of one value a prompt."""
    kinds = dict(R.prompts())
    by: dict[str, list[float]] = {}
    for t, v in zip(tags, values):
        by.setdefault(kinds[t], []).append(v)
    ss = sum((v - st.fmean(g)) ** 2 for g in by.values() for v in g)
    return ss / (len(values) - len(by))


def stand_in(rec: tuple, top: int, bottom: int, cond: str, name: str, build: float) -> dict:
    """One earlier run's figures for depth `top` over depth `bottom` at `cond`, and the variance of this
    phase's estimate around it: the other 100 prompts' within-kind spread (twice: both sets are draws), each
    run's block term, and no build or session term, which the ranges add."""
    data, names = rec
    a, b = names[top], names[bottom]
    think_off = cond == "off"
    gone = R.left_out(data, (a, b), think_off)
    tags = sorted(t for t, _ in R.prompts() if t not in gone)
    pp, _ = R.contrasts(data, [(a, b)], gone)[(a, b)]
    var_w = within_kind(pp, tags)
    new_blocks = SUB_BLOCKS[cond]
    if cond in ONE_IN_FLIGHT:
        e = R.estimate(data, a, b, gone)
        g, old_b, var_b, blocks = e["g"], e["var_b"] / e["blocks"], e["var_b"] / new_blocks, e["blocks"]
        se_run = math.sqrt(e["var_p"] / e["prompts"] + var_b)
        df = se_run ** 4 / ((e["var_p"] / e["prompts"]) ** 2 / (e["prompts"] - 1) + var_b ** 2 / (new_blocks - 1))
    else:
        e = R.t_estimate(R.full_load_logs(data, a, b))
        g, blocks = e["g"], e["blocks"]
        old_b, var_b = e["sd"] ** 2 / blocks, e["sd"] ** 2 / new_blocks
        se_run, df = math.sqrt(var_b), new_blocks - 1
    pred = math.sqrt(2 * var_w / 100 + old_b + var_b)
    return {"name": name, "g": g, "pred": pred, "se_run": se_run, "df": df, "build": build, "left": len(gone),
            "blocks": blocks, "sd_w": math.sqrt(var_w)}


def allowances(recs: dict) -> dict:
    """The session allowance (Phase N against Phase P on one build) and the build allowance (Phase N against
    Phase I, the depth-2 gain on upstream against #33778's build), each a difference of log gains."""
    ses = QP.sessions()
    ndata, n = recs["N"]
    idata, i = recs["I"]

    def mean_log(data, a):
        return st.fmean(R.lr(r) for rows in data[a] for r in rows)

    ratio = {d: math.exp(mean_log(ndata, n[d]) - mean_log(idata, i[d])) for d in (0, 2)}
    return {"session": ses["s"], "build": math.log(ratio[2] / ratio[0]), "build_ratio": ratio[2] / ratio[0]}


# which runs stand in for which comparison: (depth over depth, condition) -> [(run, on #33778's build)]
SOURCES = {
    (1, 0, "on"): (("M", True), ("I", True)),
    (2, 0, "on"): (("N", False), ("M", True)),
    (3, 0, "on"): (("N", False), ("M", True)),
    (1, 2, "on"): (("M", True), ("I", True)),
    (2, 3, "on"): (("N", False), ("M", True)),
    **{(d, 0, c): ((f"R {c}", False),) for c in ("off", "c2", "c4") for d in (1, 2)},
    **{(1, 2, c): ((f"R {c}", False),) for c in ("off", "c2", "c4")},
}


def interval_of(sts: list[dict], session: float) -> dict:
    lo = min(math.log(x["g"]) - RANGE_Z * x["pred"] - session - x["build"] for x in sts)
    hi = max(math.log(x["g"]) + RANGE_Z * x["pred"] + session + x["build"] for x in sts)
    return {"lo": math.exp(lo), "hi": math.exp(hi)}


def q_one_sided() -> float:
    return 1 - (1 - N_LEVEL) / 2


def p_shown(true_log: float, pred: float, se_run: float, df: float) -> float:
    """The probability that the upper end of this phase's interval lies below 0.98."""
    return R.phi((math.log(NEAR) - R.tq(q_one_sided(), df) * se_run - true_log) / pred)


def probabilities(sts: list[dict], session: float) -> dict:
    """The lowest probability, over the stand-ins and the allowances' two signs, of shown and of not shown."""
    ps = [p_shown(math.log(x["g"]) + sign * (session + x["build"]), x["pred"], x["se_run"], x["df"])
          for x in sts for sign in (-1, 1)]
    return {"shown": min(ps), "not shown": 1 - max(ps)}


def p_faster(sts: list[dict], session: float) -> float:
    """The lowest probability, over the stand-ins and the allowances' two signs, that family E's interval lies
    above 1."""
    return min(R.phi((math.log(x["g"]) + sign * (session + x["build"])
                      - R.tq(1 - (1 - E_LEVEL) / 2, x["df"]) * x["se_run"]) / x["pred"])
               for x in sts for sign in (-1, 1))


def floors(recs: dict) -> dict:
    """The load pilot's acceptance floors: half of the same depth's acceptance, over the first two prompts of
    Phase H's file, in a run with thinking on."""
    tags = [t for t, _ in R.prompts()][:NP.PILOT_PROMPTS]
    out = {}
    for d, run in ((1, "I"), (3, "N")):
        data, names = recs[run]
        rows = [r for block in data[names[d]] for r in block if r["tag"] in tags]
        drafted = sum(r["draft_n"] for r in rows)
        need(drafted > 0, f"{run}: nothing drafted over the pilot's prompts")
        out[d] = 0.5 * sum(r["draft_n_accepted"] for r in rows) / drafted
    out[2] = float(PP.n_pilot_acceptance()["floor"])   # already half of the share
    return out


# ------------------------------------------------------------------ time ----
def minutes() -> dict:
    """The mean arm-run, first request's start to last answer, for every arm of this design, from the runs that
    ran it or its nearest form."""
    nmin = R.arm_minutes(R.RUN_N, tuple(NP.arm("qwen4", d) for d in (0, 2, 3)), R.BLOCKS_N)
    imin = R.arm_minutes(R.RUN_I, (MP.NEW[1], MP.NEW[2]), R.BLOCKS_I)
    names = {(d, c): R.arm(k, c) for c in ("off", "c2", "c4") for d, k in ((0, "base"), (1, "new1"), (2, "new2"))}
    rmin = R.arm_minutes(RUN_R, tuple(names.values()), BLOCKS_R)
    out = {(d, "on"): nmin[NP.arm("qwen4", d)] for d in (0, 2, 3)}
    out[(1, "on")] = out[(2, "on")] * imin[MP.NEW[1]] / imin[MP.NEW[2]]
    for c in ("off", "c2", "c4"):
        for d in (0, 1, 2):
            out[(d, c)] = rmin[names[(d, c)]]
        out[(3, c)] = out[(2, c)]
    return out


def preflights() -> dict:
    start = r"^\[([\d-]+ [\d:]+)\] chain start "
    env = r"^date: ([\d-]+T[\d:]+)"
    pilot = R.stamp(f"{PILOT_R}/env.txt", env) - R.stamp(CHAIN_R_PILOT, start)
    run = R.stamp(f"{RUN_R}/env.txt", env) - R.stamp(CHAIN_R_RUN, start)
    return {"pilot": pilot.total_seconds() / 60, "run": run.total_seconds() / 60}


def figures() -> dict:
    recs = records()
    v: dict = {"prompts": prompts(), "squares": squares(), "schedule": schedule()}
    v["allow"] = allowances(recs)
    s = v["allow"]["session"]
    v["stand"] = {}
    for key, runs in SOURCES.items():
        top, bottom, cond = key
        v["stand"][key] = [stand_in(recs[run], top, bottom, cond, run.split()[0],
                                    v["allow"]["build"] if old_build else 0.0) for run, old_build in runs]
    v["range"] = {k: interval_of(x, s) for k, x in v["stand"].items()}
    v["prob"] = {k: probabilities(x, s) for k, x in v["stand"].items() if k[1] != 0}
    v["prob_e"] = {k: p_faster(x, s) for k, x in v["stand"].items() if k[1] == 0}
    v["floors"] = floors(recs)
    mins = minutes()
    gap = R.gaps()["gap"]
    v["hours"] = sum(sum(mins[(d, x["cond"])] + gap for d in KEYS) for x in v["schedule"]) / 60
    v["minutes"] = mins
    v["preflights"] = preflights()
    return v


# ------------------------------------------------------------------ the predictions ----
def predictions(v: dict) -> list[str]:
    """The numbered list, as the section prints it."""
    rg = lambda k: f"{v['range'][k]['lo']:.2f} to {v['range'][k]['hi']:.2f}"
    out = ["The known negative holds over the arms with one request in flight that it can judge."]
    said_e = {(d, c) for (d, _, c), prob in v["prob_e"].items() if prob >= VERDICT_P}
    need(said_e == {(d, c) for d in (1, 2) for c in CONDITIONS} | {(3, "on")},
         "family E's predicted arms are not those the sentence names")
    out.append("Family E: depths 1 and 2 are faster than no speculation at all four conditions, and depth 3 with "
               "thinking on at one request in flight. Depth 3 at the other three conditions is not predicted: no "
               "run has measured it there.")
    out.append("Depth 2 over no speculation rounds to " + "; ".join(
        f"{rg((2, 0, c))} {COND_TEXT[c]}" for c in CONDITIONS) + ".")
    shown = [c for c in CONDITIONS if v["prob"][(1, 2, c)]["shown"] >= VERDICT_P]
    rest = [c for c in CONDITIONS if c not in shown]
    out.append("Family L, depth 1 against depth 2: shown more than 2 % slower "
               + ("at all four conditions" if not rest else ", ".join(COND_TEXT[c] for c in shown)) + ", its "
               + "estimate rounding within " + "; ".join(f"{rg((1, 2, c))} {COND_TEXT[c]}" for c in shown)
               + (f". Not predicted: {', '.join(COND_TEXT[c] for c in rest)}." if rest else "."))
    u = v["prob"][(2, 3, "on")]
    said = ("not shown more than 2 % slower" if u["not shown"] >= VERDICT_P else
            "shown more than 2 % slower" if u["shown"] >= VERDICT_P else None)
    near = f"its estimate rounding within {rg((2, 3, 'on'))}"
    out.append("Family U, depth 2 against depth 3: " + (
        f"{said} with thinking on at one request in flight ({near}); not predicted at the other three conditions."
        if said else "no verdict is predicted at any condition. With thinking on at one request in flight "
        f"the estimate is predicted to round within {rg((2, 3, 'on'))}."))
    borne = said == "not shown more than 2 % slower" and "on" in shown and (
        (1 - v["prob"][(1, 2, "on")]["shown"]) + (1 - u["not shown"]) <= 1 - VERDICT_P)
    out.append("Depth 2 is borne out with thinking on at one request in flight; for no other condition is that "
               "predicted, since each turns on depth 3, which no run has measured there." if borne else
               "For no condition is it predicted that depth 2 is borne out: each turns on depth 3, which no run has "
               "measured with thinking off or in flight, and with thinking on the stand-ins do not all put the "
               f"probability that depth 2 is not shown more than 2 % slower than depth 3 at {VERDICT_P} or more.")
    return out


# ------------------------------------------------------------------ the text ----
def pct(x: float) -> str:
    return f"{100 * x:.2f}"


HEADING = "## Phase S: the README's draft depth on prompts no run has used, at stock clocks on Phase N's build"


def section(v: dict) -> str:
    lines: list[str] = []
    p = lambda text="": lines.append(text)
    on = v["stand"][(2, 3, "on")][0]
    hours, pre = v["hours"], v["preflights"]

    p(HEADING)
    p()
    p("Registered before any Phase S run or load pilot: none had taken place when this was first committed, and no "
      "prompt of its file had been sent to a server. Every planning figure below is printed by "
      "`analysis/s_predictions.py` from committed records, its output is `analysis/s_predictions_output.md`, and "
      "`python3 analysis/s_predictions.py --section` prints this section whole. The harness is written after this "
      "text; what it must do is listed under \"What the harness must do\". Any later revision is listed at the end "
      "of this section with what had run by then.")
    p()
    p("**Why.** The draft depth the README gives for prompts of Phase H's kind was chosen and then measured on Phase "
      "H's 100 prompts, which Phases H, M, I, K, N, P, Q and R all ran. No prompt was held out, so none of those "
      "runs can say whether the choice holds on others. Phase R ran depths 1 and 2 only: depth 3, llama.cpp's "
      "default, has not run with thinking off or with requests in flight.")
    p()
    p("**Questions.** At each of four conditions (thinking on and thinking off with one request in flight; thinking "
      "on with two and with four), on Phase N's build and argv at stock clocks and 420 W, at temperature 0, with "
      "the new file and responses of up to 2,048 tokens, on the prompts below:")
    p()
    p("- E: is each of depths 1, 2 and 3 faster than no speculation, and by more than 1 %?")
    p("- L: is depth 1 more than 2 % slower than depth 2?")
    p("- U: is depth 2 more than 2 % slower than depth 3?")
    p()
    p(f"**The prompts.** `{PROMPTS}` (sha256 `{PROMPTS_SHA}`), which `bench/s_prompts.py` chooses by Phase H's "
      "rule from Phase H's three pinned sources: the same key and seed, the same rendering and length limit, and "
      "where Phase H took the ten eligible items of each of its ten kinds with the lowest keys, Phase S takes the "
      "next ten. An item whose text is one of Phase H's, or one already taken, is passed over. There is no seed or "
      "sample chosen for this phase. The 100 prompts share no tag and no text with Phase H's, and are sent in key "
      "order.")
    p()
    p("**The build, the file and the server.** As Phase R's: upstream llama.cpp at "
      "4897f076248f6198d9d1f0679f5c2219156f9aa8 with its build record and checks, and Phase N's argv for its Qwen4 "
      "arm with `-c 16384` and `--parallel 1` at one request in flight, `--parallel N -cb` and `-c` at N times "
      "16384 at N in flight. The model is the new file of `unsloth/Qwen4-35B-A3B-GGUF` "
      "(`models/UD-IQ4_XS-mtp1207/`, revision 9bf175881f7277a5721b020e78d42b0983b07cb1) alone, its splits checked "
      "against the sha256 and sizes Phase R registered. A depth-n arm is Phase N's argv with "
      "`--spec-draft-n-max n --spec-draft-n-min 1`, greedy drafts, `--spec-draft-p-min 0`.")
    p()
    p("**Arms.** Sixteen, in one invocation of the driver, four for each condition:")
    p()
    for i, a in enumerate(ARMS, 1):
        d, c = [(d, c) for c in CONDITIONS for d in KEYS if arm(d, c) == a][0]
        p(f"{i}. `{a}`: {'no speculation' if d == 0 else f'depth {d}'}, {COND_TEXT[c]}")
    p()
    p("**Schedule.** Every condition's arms run in 4 x 4 Williams squares, so within a condition each arm takes "
      "each position and follows each other arm equally often: one square (4 sub-blocks) with one request in "
      "flight, where the precision is set by the prompts and more repeats barely move it, and two (8 sub-blocks) "
      "with two and with four, where the arm-run is the unit of the estimate. The rows are the runner's "
      f"`williams_square` over each condition's arms in the order listed above, shuffled with one "
      f"`random.Random({SEED})`, drawn for on, off, c2, c4, then c2 and c4 again. The 24 sub-blocks run in eight "
      "super-blocks of three: one in flight (thinking on in the even super-blocks, off in the odd), then two in "
      "flight, then four, rotated left by the super-block's number mod 3. `analysis/s_predictions_output.md` lists them. A comparison's block is the "
      "sub-block, and every judged comparison is within one condition.")
    p()
    p("**Requests.** Phase R's, on the prompts above: each prompt once an arm-run, in the file's order, "
      "temperature 0, `cache_prompt` false, streamed; thinking off by `chat_template_kwargs "
      "{\"enable_thinking\": false}` in a `-think0` arm; at N in flight N client workers draw from one queue, "
      "worker w naming slot w, and the warm-up is N requests at once.")
    p()
    p("**Rules.** Phase R's \"Rules\", \"Collapse\" and \"Rates and estimates\" apply, its crash classes, rule and "
      "retry rounds with them, each MTP arm tested against its own condition's baseline, with these changes. "
      "Thinking on at one in flight is estimated as thinking off is, and a prompt is left out of its comparisons if "
      "any counted request for it in one of that condition's arms fails Phase A's 32-token or ending rule. With "
      f"one request in flight each comparison needs, for each prompt kept, {MIN_SUB_ONE} of the 4 sub-blocks in "
      f"which every request it uses counted, and is not judged with more than {LEFT_OUT_CAP} of the 100 prompts "
      f"left out or short; in flight it needs {MIN_SUB_F} of the 8 sub-blocks counted for both arms. Phase R's "
      "guard that no thinking-on arm runs at one request in flight does not apply to this phase's four arms that "
      "do. L and U compare two MTP arms directly, never through the baseline.")
    p()
    p("**Known negative.** Over the eight arms with one request in flight: a pair of arm and prompt is judged with "
      f"at least {MIN_SUB_ONE} of 4 sub-blocks in which its request counted, and differs when its texts are not "
      f"all the same. An arm with more than {KN_MAX_OUT} prompts not judged is left out of it, and it and the "
      f"comparisons that use it are not judged. It holds when at most {100 * KN_SHARE:.0f} % of the judged pairs "
      "differ; a failure, or no arm that can be judged, withholds every verdict. In flight the text need not "
      "repeat, and the share of prompts whose text is the same in every block is described.")
    p()
    p(f"**Families.** Bonferroni within each, none across them. E: each of the twelve MTP arms against its "
      f"condition's baseline at {pct(E_LEVEL)} % two-sided; faster when the interval lies above 1, eligible when "
      f"its lower end is above {WORTH_IT}. L, depth 1 over depth 2, and U, depth 2 over depth 3, four comparisons "
      f"each, one a condition, with m = 4 fixed: each at {pct(1 - (1 - N_LEVEL) / 2)} % one-sided (the ends of "
      f"the two-sided {pct(N_LEVEL)} % interval). Shown more than 2 % slower when the upper end lies below "
      f"{NEAR}. Where the lower end lies above {NEAR}, the report says the first of the two is shown not more "
      "than 2 % slower than the second (described, not judged).")
    p()
    p("**Decision.** At each condition, Phase A's preference for the smaller depth is applied to the three depths "
      "on these prompts, each compared with the next one only: the smallest eligible depth that is not shown more "
      "than 2 % slower than an eligible next one; no speculation if no depth is eligible. Depth 1 is not judged "
      "against depth 3. An arm that fails the crash rule is not eligible, and a comparison with it reads as not "
      "shown. There is no decision at a condition where a depth that does not fail the crash rule is not judged "
      "against no speculation, or where L or U between two arms that do not fail it is not judged, whether for "
      "want of prompts or sub-blocks or through the known negative. There is none at any condition when no "
      "verdicts are computed or the known negative fails or is not judged.")
    p()
    p("The README's depth 2 is **borne out** at a condition when the rule gives depth 2 there, neither depth 1 nor "
      "depth 3 fails the crash rule, L was judged, and U was judged and does not show depth 2 more than 2 % slower than depth 3. The README then says so, and "
      "whether depth 2 was shown not more than 2 % slower than depth 3. Where there is a decision and it does not "
      "bear depth 2 out, the README keeps its setting, says beside it that prompts not used to choose it did not "
      "bear it out, and gives what they showed, naming any depth that failed the crash rule. Where there is no "
      "decision, it keeps its setting and says the new prompts did not decide it there. This phase changes no "
      "setting by itself: a setting chosen from these prompts would again be chosen on the prompts that judge it.")
    p()
    p("**No verdicts, stopped runs, reruns and activity.** Phase R's paragraphs of those names apply, with "
      "`analysis/s_report.py`, this phase's arms, files and load pilot, and `ACTIVITY.txt` written before the "
      "report first prints a run's report.")
    p()
    p("**Scoring.** Each range and direction in the numbered list, and a prediction that depth 2 is borne out if "
      "there is one, is scored on its own. A range holds when the comparison's estimate, rounded half up to two "
      "decimals, lies within it, ends included; a direction holds when the verdict is it; a prediction that depth "
      "2 is borne out holds when the condition's decision bears it out. The first prediction holds or fails as the known negative does, and is "
      "not scored when it is not judged or the run's build, file, prompts, design or manifest settings are not the "
      "registered ones. No other is scored when no verdicts are computed or the known negative fails or is not "
      "judged; nor a range or direction when its comparison is not judged or uses an arm that fails the crash "
      "rule; nor a prediction that depth 2 is borne out where there is no decision at its condition.")
    p()
    p("**Load pilot.** Before the run, `D_PILOT=load-s1`, with the offsets at 0, starts each of the sixteen arms "
      "once with the run's argv and request bodies, warms it up and sends the first two prompts of Phase H's "
      "file, and each MTP arm at two and four in flight 20 further prompts of that file, those Phase P's pilot "
      "sent. No prompt of Phase S's file reaches a server before the run. A check confirms Phase R's load-pilot "
      "checks for every arm, with these changes: each depth-n arm's logged `n_max` is n, and over its first two "
      f"prompts each MTP arm accepts at least its floor, {v['floors'][1]:.3f} at depth 1, {v['floors'][2]:.3f} at "
      f"depth 2 and {v['floors'][3]:.3f} at depth 3 (half of the same depth's acceptance over those prompts in "
      "earlier runs with thinking on). Phase R's rules on repeating a failed pilot, and on a crash or a hang, "
      "apply.")
    p()
    one_side = (1 - N_LEVEL) / 2
    a_condition = 2 * one_side + len(DEPTHS) * (1 - E_LEVEL) / 2
    p("**Error rates.** At a condition L and U can each err in the direction tested, and E over its three arms in "
      f"the direction of a gain: at the nominal levels at most {100 * a_condition:.3f} % a condition and "
      f"{100 * len(CONDITIONS) * a_condition:.1f} % over the four, by the union bound. Bearing depth 2 out is "
      "not finding it the best of the three: it says depth 1 was shown more "
      "than 2 % slower, or is not eligible, and depth 2 was not shown more than 2 % slower than depth 3.")
    p()
    p("**Predictions.** From `analysis/s_predictions.py`, a derivation and not evidence; the numbered list below is "
      "printed there word for word. Each range is exp(ln g +- (1.96 sd + s)) spanning every stand-in the output "
      "lists, each of which ran at temperature 0. Here sd holds the spread of another 100 prompts of the same kinds "
      "(in flight, from each request's own decode rate) and each run's block term. s "
      f"is {v['allow']['session']:.4f} for another session on this build (Phase N against Phase P), plus "
      f"ln {v['allow']['build_ratio']:.5f} = {v['allow']['build']:.4f} for a stand-in from the #33778 build. A "
      f"direction, or that depth 2 is borne out, is predicted only where that outcome has probability at least {VERDICT_P} "
      "for every stand-in and both signs of s. The new prompts may differ from Phase H's in ways this derivation "
      "does not hold: that is what the phase tests. The stand-ins from Phase R count every sub-block, those its "
      "collapse rule removed included, so some of them at two and four in flight differ from its report in the "
      "third or fourth decimal.")
    p()
    for i, t in enumerate(predictions(v), 1):
        p(f"{i}. {t}")
    p()
    half = R.tq(q_one_sided(), on["df"]) * on["se_run"]
    power = {g: p_shown(math.log(g), on["se_run"], on["se_run"], on["df"]) for g in (0.97, 0.96)}
    p("**Size and precision.** With one request in flight and thinking on, the upper end of U's interval lies "
      f"about {100 * (math.exp(half) - 1):.1f} % above its estimate. From Phase N's spread the probability of "
      f"\"shown\" is {power[0.97]:.2f} where depth 2 truly runs at 0.97 of depth 3's rate and {power[0.96]:.2f} at "
      "0.96; the output lists it over more true ratios. So where depth 2 is borne out at that condition, a loss "
      "of 4 % or more against depth 3 would probably have been shown, and a smaller one need not have been. No run has measured "
      "depth 3 at the other three conditions, so their power is not computed. The in-flight estimator (Phase P's "
      "family F) has no term for the choice of prompts: its verdicts at two and four in flight are about these "
      "100 prompts, and only the ranges above allow for another 100.")
    p()
    p(f"**Cost.** The arm-runs take about {hours:.1f} h, from Phase N's and Phase R's arm-run times, depth 1 with "
      "thinking on timed by Phase I's ratio and depth 3 elsewhere as depth 2. Phase R's two preflights took "
      f"{pre['pilot']:.0f} and {pre['run']:.0f} min. An overrun runs to completion.")
    p()
    p("**Described, not judged.** Every ratio beside the same ratio on Phase H's prompts from Phases M, I, N and R, at "
      "two and four in flight with and without the sub-blocks the collapse rule removes; each ratio by kind; acceptance by draft position; tokens a step and step cost at one in flight; the share of "
      "prompts on which each depth was fastest; peak memory; clocks and power in decode windows; crashes by arm, "
      "class and server instance; every Xid line; and Phase N's grading of GSM8K and HumanEval for all sixteen "
      "arms.")
    p()
    p("**What the harness must do.** Beyond what Phase R's does:")
    p()
    p("- `D_RUN=s1` and `D_PILOT=load-s1` in `bench/run_d.sh`; the sixteen arms; the schedule, checked against "
      "`analysis/s_predictions_output.md`, each record's block index its sub-block.")
    p(f"- The run reads `{PROMPTS}` and refuses any other sha256; the load pilot reads Phase H's file and refuses "
      "this phase's; each with a mutation.")
    p("- The new file as the only model; each depth's argv as above; a refusal of any arm not in the list.")
    p("- `bench/s_prompts.py check` before the run, and a grader for this phase's GSM8K and HumanEval prompts, "
      "their answers committed from the pinned sources and checked as Phase N's grader checks its own: "
      "`analysis/n_grade.py` reads Phase H's prompts and would grade nothing here.")
    p("- The families, the rule and the decision as functions in `analysis/s_predictions.py` (`family_e`, "
      "`family_n`, `chosen`, `decision`), imported by `analysis/s_report.py`, whose committed report is byte for "
      "byte its output from the run's directory.")
    p("- Tests over all sixteen arms, and each new guard with a mutation in `tests/mutate.py` that the suite "
      "kills.")
    p()
    p("**Not in this phase.** Depths above 3; the earlier file; long prompts, whose depth was chosen on Phase G's "
      "and J's documents, which this phase does not replace; prompts from other sources or in other languages; "
      "sampling other than temperature 0; numbers in flight other than one, two and four; thinking off above one "
      "request in flight; the power limit; the clock offsets; the quality of the text beyond the described "
      "grading.")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the output ----
def render(v: dict) -> str:
    out = io.StringIO()
    with redirect_stdout(out):
        print("# Phase S: what the registration rests on\n")
        print("Printed by `analysis/s_predictions.py` from committed records.\n")
        print("## Schedule\n")
        print("| super-block | condition | sub-block | arms, in order |\n|---|---|---|---|")
        for x in v["schedule"]:
            print(f"| {x['super']} | {x['cond']} | {x['sub']} | {', '.join(x['arms'])} |")
        for c in CONDITIONS:
            b = R.balance(v["squares"][c])
            print(f"\n{c}: each arm in each position {b['positions']} times; each of the {b['n_pairs']} ordered "
                  f"pairs adjacent {b['pairs']} times.")
        print("\n## Stand-ins\n")
        print("Each row is one earlier run on Phase H's prompts: its ratio, the spread of one prompt's log ratio "
              "within a kind, the standard deviation expected between it and this phase's estimate, this phase's "
              "own standard error, and the allowance for the build.\n")
        print("| comparison | condition | run | ratio | within-kind sd | sd of the difference | se here | build |")
        print("|---|---|---|---|---|---|---|---|")
        names = lambda t, b: f"depth {t} over {'no speculation' if b == 0 else f'depth {b}'}"
        for (t, b, c), sts in v["stand"].items():
            for x in sts:
                print(f"| {names(t, b)} | {c} | {x['name']} | {x['g']:.4f} | {x['sd_w']:.3f} | {x['pred']:.4f} | "
                      f"{x['se_run']:.4f} | {x['build']:.4f} |")
        print(f"\nSession allowance {v['allow']['session']:.4f}; build allowance {v['allow']['build']:.4f} "
              f"(ratio {v['allow']['build_ratio']:.5f}).")
        print("\n## Ranges and probabilities\n")
        print("| comparison | condition | range | P(shown more than 2 % slower) | P(not shown) |")
        print("|---|---|---|---|---|")
        for (t, b, c), r in v["range"].items():
            pr = v["prob"].get((t, b, c))
            tail = f"{pr['shown']:.3f} | {pr['not shown']:.3f}" if pr else f"- | - (faster: {v['prob_e'][(t, b, c)]:.3f})"
            print(f"| {names(t, b)} | {c} | {r['lo']:.4f} to {r['hi']:.4f} | {tail} |")
        on = v["stand"][(2, 3, "on")][0]
        print("\n## Family U's power, thinking on, from Phase N's spread\n")
        print("| true depth 2 over depth 3 | P(shown more than 2 % slower) |\n|---|---|")
        for g in TRUE_RATIOS:
            print(f"| {g:.2f} | {p_shown(math.log(g), on['se_run'], on['se_run'], on['df']):.3f} |")
        half = R.tq(q_one_sided(), on["df"]) * on["se_run"]
        one_side = (1 - N_LEVEL) / 2
        a_condition = 2 * one_side + len(DEPTHS) * (1 - E_LEVEL) / 2
        print("\n## Levels, error rates and U's precision\n")
        print(f"Family E: {pct(E_LEVEL)} % two-sided. Families L and U: {pct(1 - one_side)} % one-sided, the ends "
              f"of the two-sided {pct(N_LEVEL)} % interval. Error rates, union bound: {100 * a_condition:.3f} % a "
              f"condition, {100 * len(CONDITIONS) * a_condition:.1f} % over the four. U's upper end with thinking on "
              f"lies about {100 * (math.exp(half) - 1):.1f} % above its estimate. The margin is {NEAR}, the gain "
              f"that makes a depth eligible {WORTH_IT}, a range's factor {RANGE_Z} of the standard deviation.")
        at = {g: p_shown(math.log(g), on["se_run"], on["se_run"], on["df"]) for g in (0.97, 0.96)}
        print(f"\nAs the section rounds them: U shown with probability {at[0.97]:.2f} at a true ratio of 0.97 and "
              f"{at[0.96]:.2f} at 0.96; the arm-runs take about {v['hours']:.1f} h in all")
        print("\n## Load pilot floors\n")
        print(", ".join(f"depth {d}: {v['floors'][d]:.3f}" for d in DEPTHS))
        print("\n## Time\n")
        print("| condition | " + " | ".join(f"depth {d}" for d in KEYS) + " |")
        print("|---|" + "---|" * len(KEYS))
        for c in CONDITIONS:
            print(f"| {c} | " + " | ".join(f"{v['minutes'][(d, c)]:.2f}" for d in KEYS) + " |")
        print(f"\nMinutes an arm-run. The schedule: {v['hours']:.2f} h. Phase R's preflights: "
              f"{v['preflights']['pilot']:.1f} and {v['preflights']['run']:.1f} min.")
        print("\n## Predictions\n")
        for i, t in enumerate(predictions(v), 1):
            print(f"{i}. {t}")
    return out.getvalue()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv not in ([], ["--section"]):
        print("usage: s_predictions.py [--section]", file=sys.stderr)
        return 2
    v = figures()
    sys.stdout.write(section(v) if argv else render(v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
