#!/usr/bin/env python3
"""Phase V's judgement: from a run's loaded data to the control, the verdicts, each condition's decision and the
prediction scores of PREREGISTRATION.md, "## Phase V:". No run directory is read and no gate applied here:
analysis/v_report.py loads the run, finds the reasons for no verdicts and calls `judge`. The design, the levels,
the margins and the control's band are analysis/v_predictions.py's, the collapse detector
analysis/r_predictions.py's, the crash rule analysis/s_judge.py's.

judge(data, why_gated=())

data is a dict as analysis/v_report.py's loader returns it (analysis/s_report.py's `load`). The keys read:
  material  every reason the build, files, prompts, design or manifest settings are not the registered ones
  counted   {(arm, sub): round}: the arm-runs that count
  runs      {(round, arm, sub): {"tokens": n, "res": record}}: every arm-run of every round
  crashes   [{"arm", "class", "crash": {"kernel_log_read"}}]
arm is a name in ARM_OF: analysis/v_predictions.py's ARMS and AA_ARMS; sub is the sub-block of its condition.
Every response of a counted arm-run enters its rate, so the repeated-response and short-response rules are read
over every one of them. The reasoning-text rule reads every arm-run the run recorded, counted or not.

It returns a dict:
  gated, why_gated
  crash        {MTP arm: the crash rule's counts, p and outcome}; failing: the arms that fail it
  control      {control condition: {"subs": sub-blocks estimated, "m": log ratio or None, "holds": True, False or
               None (cannot be estimated)}}
  reasoning    [(round, arm, sub, tag)]: responses with thinking off that hold reasoning text
  collapses    every repeated response in a counted arm-run: arm, cond, depth, sub, tag, rule, unit
  short        [(arm, sub, tag, predicted_n)]: responses under 32 tokens
  comparisons  five a condition: family (E, L, U), cond, depths, arms, judged, why, shown (family E: faster),
               eligible (E), within (L and U), m, se, df, lo, hi (log scale, given also where not judged), subs, and
               without (the same over the sub-blocks in which no MTP arm of it holds a repeated response, as Phase S
               removed them; no verdict)
  conditions   {cond: depth (None: no decision; 0: no speculation), borne_out, why, eligible {d}, slower {1: L,
               2: U}, failing, collapses {depth: {rule: n}}}
  predictions  [{n, what, held (True, False, or None: not scored), why, got}]
"""
from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import n_predictions as NP  # noqa: E402
import r_predictions as R  # noqa: E402
import s_judge as SJ  # noqa: E402
import v_predictions as V  # noqa: E402

PREREG = ROOT / "PREREGISTRATION.md"
HEADING = "## Phase V:"
ARM_OF = {**{V.arm(d, c): (c, d) for c in V.CONDITIONS for d in V.KEYS},
          **{V.aa_arm(c, k): (c, 0) for c in V.AA_CONDITIONS for k in (1, 2)}}
ARMS = V.ARMS + V.AA_ARMS
SUBS = {**{c: V.SUB_BLOCKS for c in V.CONDITIONS}, **{c: V.AA_SUB_BLOCKS for c in V.AA_CONDITIONS}}
THINKS = {**V.THINKS, **V.AA_THINKS}
PAIRS = SJ.PAIRS
LEVEL_OF = {"E": V.E_LEVEL, "L": V.N_LEVEL, "U": V.N_LEVEL}
RULES = SJ.RULES
SHORT_TOKENS = D.MIN_TOKENS
MODE_TEXT = {True: "thinking on", False: "thinking off"}
depth_text = SJ.depth_text


def _crash_judge():
    """analysis/s_judge.py's crash rule, over Phase V's arms: that module loaded again with its arm table and its
    predictions replaced, so that no other user of it changes."""
    spec = importlib.util.spec_from_file_location("v_judge_s_judge", ROOT / "analysis" / "s_judge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ARM_OF, mod.S = ARM_OF, V
    return mod


crash_rule = _crash_judge().crash_rule


def check(data: dict) -> None:
    """Every arm and sub-block in the data is one of this phase's: another name would read as a missing one."""
    keys = list(data["counted"]) + [(a, s) for _, a, s in data["runs"]]
    bad = sorted({(a, s) for a, s in keys if a not in ARM_OF or s not in range(SUBS[ARM_OF[a][0]])}, key=str)
    bad += sorted({(c["arm"], None) for c in data["crashes"] if c["arm"] not in ARM_OF}, key=str)
    if bad:
        raise ValueError(f"not an arm and sub-block of Phase V: {bad[:3]}")


def rows_of(data: dict):
    """(arm, sub, row) of every response of every counted arm-run, in the arms' and sub-blocks' order."""
    for (arm, sub), rnd in sorted(data["counted"].items(), key=lambda kv: (ARMS.index(kv[0][0]), kv[0][1])):
        for row in data["runs"][(rnd, arm, sub)]["res"]["rows"]:
            yield arm, sub, row


# ------------------------------------------------------------------ rates and the control ----
def rates(data: dict) -> dict:
    """{(arm, sub): the rate while the server is full} of each counted arm-run, every request of it."""
    out = {}
    for (arm, sub), rnd in data["counted"].items():
        window = D.full_load_window(data["runs"][(rnd, arm, sub)]["res"]["rows"])
        if window is None:                                  # not dropped unsaid
            raise ValueError(f"no full-load window in a counted arm-run: {arm}, sub-block {sub}")
        out[(arm, sub)] = window["rate"]
    return out


def control(rate: dict) -> dict:
    """The control of each thinking mode: the mean over its four sub-blocks of the log ratio of name 2's rate to
    name 1's. With any of the four not counted for both names it cannot be estimated."""
    out = {}
    for c in V.AA_CONDITIONS:
        one, two = V.aa_arm(c, 1), V.aa_arm(c, 2)
        logs = [math.log(rate[(two, s)] / rate[(one, s)]) for s in range(V.AA_SUB_BLOCKS)
                if (one, s) in rate and (two, s) in rate]
        m = sum(logs) / len(logs) if len(logs) == V.AA_SUB_BLOCKS else None
        out[c] = {"subs": len(logs), "m": m, "holds": V.aa_holds(m), "logs": logs}
    return out


def control_of(ctrl: dict, cond: str) -> dict:
    return ctrl["aa" if V.THINKS[cond] else "aa-off"]


# ------------------------------------------------------------------ what is read over every response ----
def reasoning(data: dict) -> list[tuple[str, str, int, str]]:
    """(round, arm, sub, tag) of every response with thinking off that holds reasoning text, of any arm-run the run
    recorded, counted or not."""
    rounds = ("sq1", "retry", "retry2")
    out = []
    for rnd, arm, sub in sorted(data["runs"], key=lambda k: (ARMS.index(k[1]), k[2], rounds.index(k[0]))):
        if THINKS[ARM_OF[arm][0]]:
            continue
        res = data["runs"][(rnd, arm, sub)]["res"]
        out += [(rnd, arm, sub, r.get("tag")) for r in (res or {}).get("rows") or [] if r.get("reasoning_content")]
    return out


def collapses(data: dict) -> list[dict]:
    """Every repeated response in a counted arm-run: counted and listed, and it removes nothing."""
    hits = []
    for arm, sub, row in rows_of(data):
        cond, depth = ARM_OF[arm]
        got = R.collapse(row, depth)
        if got:
            hits.append({"arm": arm, "cond": cond, "depth": depth, "sub": sub, "tag": row.get("tag"),
                         "rule": got[0], "unit": got[1]})
    return hits


def short(data: dict) -> list[tuple[str, int, str, int]]:
    return [(a, s, r.get("tag"), r.get("predicted_n") or 0) for a, s, r in rows_of(data)
            if (r.get("predicted_n") or 0) < SHORT_TOKENS]


# ------------------------------------------------------------------ the estimates ----
def estimate(rate: dict, a: str, b: str, subs: list[int], level: float) -> dict:
    """The mean over sub-blocks of the log ratio of a's rate to b's, with a t interval on one fewer degrees of
    freedom than sub-blocks at `level` two-sided."""
    logs = [math.log(rate[(a, s)] / rate[(b, s)]) for s in subs]
    if len(logs) < 2:
        return {"m": None, "se": None, "df": None, "lo": None, "hi": None, "judged": False}
    e = R.t_estimate(logs)
    f = R._family(e["m"], e["se"], e["df"], level)
    return {"m": e["m"], "se": e["se"], "df": e["df"], "lo": f["lo"], "hi": f["hi"], "judged": f["judged"]}


def read_family(family: str, e: dict) -> dict:
    """What the family's interval shows."""
    if not e["judged"]:
        return {"shown": None, "eligible": None, "within": None}
    if family == "E":
        return {"shown": e["lo"] > 0, "eligible": e["lo"] > math.log(V.WORTH_IT), "within": None}
    return {"shown": e["hi"] < math.log(V.NEAR), "eligible": None, "within": e["lo"] > math.log(V.NEAR)}


def comparisons(rate: dict, gated: bool, failing: set, ctrl: dict, off_reasoning: bool,
                hits: list[dict]) -> list[dict]:
    looped = {(h["arm"], h["sub"]) for h in hits if h["depth"]}     # an MTP arm's, as Phase S removed them
    out = []
    for cond in V.CONDITIONS:
        for family, top, bottom in PAIRS:
            a, b = V.arm(top, cond), V.arm(bottom, cond)
            both = [s for s in range(V.SUB_BLOCKS) if (a, s) in rate and (b, s) in rate]
            e = estimate(rate, a, b, both, LEVEL_OF[family])
            rest = [s for s in both if (a, s) not in looped and (b, s) not in looped]
            w = estimate(rate, a, b, rest, LEVEL_OF[family])
            c = {"family": family, "cond": cond, "depths": (top, bottom), "arms": (a, b), "subs": both,
                 "m": e["m"], "se": e["se"], "df": e["df"], "lo": e["lo"], "hi": e["hi"],
                 "without": {"subs": rest, **{k: w[k] for k in ("m", "lo", "hi")}}}
            held = control_of(ctrl, cond)["holds"]
            if gated:
                why = "no verdicts in this run"
            elif held is not True:
                why = (f"the control with {MODE_TEXT[V.THINKS[cond]]} "
                       f"{'fails' if held is False else 'cannot be estimated'}")
            elif not V.THINKS[cond] and off_reasoning:
                why = "a response with thinking off holds reasoning text"
            elif failing & {a, b}:
                why = f"{', '.join(x for x in (a, b) if x in failing)} failing the crash rule"
            elif len(both) < V.MIN_SUB_F:
                why = f"{len(both)} sub-blocks counted for both arms, fewer than {V.MIN_SUB_F}"
            else:
                why = None
            c.update(judged=why is None, why=why)
            c.update(read_family(family, e) if why is None else {"shown": None, "eligible": None, "within": None})
            out.append(c)
    return out


def find(comps: list[dict], family: str, cond: str, top: int) -> dict:
    return SJ.find(comps, family, cond, top)


# ------------------------------------------------------------------ the decision ----
def conditions(comps: list[dict], ctrl: dict, gated: bool, failing: set, off_reasoning: bool,
               hits: list[dict]) -> dict:
    """Each condition's decision, by s_predictions.decision, whose known negative is the control of the condition's
    thinking mode here."""
    out = {}
    for cond in V.CONDITIONS:
        e = {d: find(comps, "E", cond, d) for d in V.DEPTHS}
        pair = {1: find(comps, "L", cond, 1), 2: find(comps, "U", cond, 2)}
        eligible = {d: e[d]["eligible"] for d in V.DEPTHS}
        slower = {d: pair[d]["shown"] for d in (1, 2)}
        fail = frozenset(d for d in V.DEPTHS if V.arm(d, cond) in failing)
        held = control_of(ctrl, cond)["holds"]
        usable = not gated and held is True and (V.THINKS[cond] or not off_reasoning)
        got = V.decision(usable, eligible, slower, fail)
        why = []
        if got["depth"] is None:
            if gated:
                why = ["no verdicts in this run"]
            elif held is not True:
                why = [f"the control with {MODE_TEXT[V.THINKS[cond]]} "
                       f"{'fails' if held is False else 'cannot be estimated'}"]
            elif not usable:
                why = ["a response with thinking off holds reasoning text"]
            else:
                why = [f"E, depth {d}: {e[d]['why']}" for d in V.DEPTHS if eligible[d] is None and d not in fail]
                why += [f"{c['family']}: {c['why']}" for d, c in pair.items()
                        if slower[d] is None and not {d, d + 1} & fail]
        counts = {d: dict.fromkeys(RULES, 0) for d in V.KEYS}
        for h in hits:
            if h["cond"] == cond:
                counts[h["depth"]][h["rule"]] += 1
        out[cond] = {"depth": got["depth"], "borne_out": got["borne_out"], "why": why, "eligible": eligible,
                     "slower": slower, "failing": set(fail), "collapses": counts}
    return out


# ------------------------------------------------------------------ the predictions ----
_R = r"(\d\.\d\d)"
_ON2, _ON4 = (f"with thinking on at {n} requests in flight" for n in ("two", "four"))
_OFF2, _OFF4 = (f"with thinking off at {n} requests in flight" for n in ("two", "four"))


def _ranges(*wheres: str) -> str:
    return "; ".join(f"{_R} to {_R} {w}" for w in wheres)


# the registration's numbered list; a group is what the scoring reads
PREDICTION_LINES = (
    r"1\. The control holds with thinking on and with thinking off\.",
    r"2\. Family E: depths 1, 2 and 3 are faster than no speculation with thinking on at two and four requests in "
    r"flight and with thinking off at two requests in flight; depths 2 and 3 are faster than no speculation with "
    r"thinking off at four requests in flight\. Not predicted: depth 1 with thinking off at four requests in flight\.",
    rf"3\. Depth 2 over no speculation rounds to {_ranges(_ON2, _ON4, _OFF2, _OFF4)}\.",
    r"4\. Family L, depth 1 against depth 2: depth 1 shown more than 2 % slower with thinking on at two and four "
    rf"requests in flight and with thinking off at four requests in flight, its estimate rounding within "
    rf"{_ranges(_ON2, _ON4, _OFF4)}\. Not predicted: {_OFF2}\.",
    r"5\. Family U, depth 2 against depth 3: depth 2 not shown more than 2 % slower with thinking on at two and four "
    rf"requests in flight and with thinking off at two requests in flight, its estimate rounding within "
    rf"{_ranges(_ON2, _ON4, _OFF2)}\. Not predicted: {_OFF4}\.",
    r"6\. Depth 2 is borne out with thinking on at two and four requests in flight\. Which depth the rule gives with "
    r"thinking off is not predicted\.",
)
FASTER = {"c2": (1, 2, 3), "c4": (1, 2, 3), "c2-off": (1, 2, 3), "c4-off": (2, 3)}
L_SHOWN = ("c2", "c4", "c4-off")
U_NOT_SHOWN = ("c2", "c4", "c2-off")
BORNE = ("c2", "c4")


def registered_predictions(text: str | None = None) -> dict | None:
    """The ranges of the registered list, or None when a line of it does not stand once, word for word."""
    text = PREREG.read_text(encoding="utf-8") if text is None else text
    sec = re.search(rf"^{re.escape(HEADING)}[^\n]*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not sec:
        return None
    got = [re.findall(rf"^{pattern}$", sec.group(1), re.M) for pattern in PREDICTION_LINES]
    if any(len(x) != 1 for x in got):
        return None

    def pairs(found, conds) -> dict:
        x = [float(v) for v in found[0]]
        return {c: (x[2 * i], x[2 * i + 1]) for i, c in enumerate(conds)}

    return {"e": pairs(got[2], V.CONDITIONS), "l": pairs(got[3], L_SHOWN), "u": pairs(got[4], U_NOT_SHOWN)}


def predictions(comps: list[dict], conds: dict, ctrl: dict, material: list[str]) -> list[dict]:
    """Each range and direction of the list, and each prediction that depth 2 is borne out, scored on its own
    ("Scoring")."""
    reg = registered_predictions()
    if reg is None:
        return [{"n": None, "what": "the predictions", "held": None, "got": None,
                 "why": "the registration's numbered list does not read, each line once"}]
    out = []

    def add(n, what, why, held, got):
        out.append({"n": n, "what": what, "why": why, "held": None if why else held(), "got": None if why else got})

    lost = [c for c, x in ctrl.items() if x["holds"] is None]
    why = material[0] if material else (
        f"the control with {' and '.join(MODE_TEXT[THINKS[c]] for c in lost)} cannot be estimated" if lost else None)
    add(1, "the controls hold", why, lambda: all(x["holds"] for x in ctrl.values()),
        ", ".join(f"{MODE_TEXT[THINKS[c]]} {'holds' if x['holds'] else 'fails'}" for c, x in ctrl.items()))
    # a run without verdicts, or a failed control, leaves the comparisons it governs not judged with that as their
    # reason, so from here a comparison's own `why` is every exclusion it has

    def direction(n, family, cond, top, want: bool, what):
        x = find(comps, family, cond, top)
        add(n, what, x["why"], lambda: x["shown"] is want, "shown" if x["shown"] else "not shown")

    def within(n, family, cond, top, rng, what):
        x = find(comps, family, cond, top)
        est = None if x["why"] else math.exp(x["m"])
        add(n, f"{what} within {rng[0]:.2f} to {rng[1]:.2f}", x["why"], lambda: NP.in_range(est, *rng),
            None if x["why"] else f"{D.estimate_text(est)}, rounded {D.round2(est)}")

    for cond in V.CONDITIONS:
        for d in FASTER[cond]:
            direction(2, "E", cond, d, True, f"E at {cond}: depth {d} faster than no speculation")
    add(2, "E at c4-off: depth 1", "not predicted", None, None)
    for cond in V.CONDITIONS:
        within(3, "E", cond, 2, reg["e"][cond], f"at {cond}, depth 2 over no speculation,")
    for cond in L_SHOWN:
        direction(4, "L", cond, 1, True, f"L at {cond}: depth 1 shown more than 2 % slower than depth 2")
        within(4, "L", cond, 1, reg["l"][cond], f"L at {cond}: the estimate")
    add(4, "L at c2-off", "not predicted", None, None)
    for cond in U_NOT_SHOWN:
        direction(5, "U", cond, 2, False, f"U at {cond}: depth 2 not shown more than 2 % slower than depth 3")
        within(5, "U", cond, 2, reg["u"][cond], f"U at {cond}: the estimate")
    add(5, "U at c4-off", "not predicted", None, None)
    for cond in BORNE:
        x = conds[cond]
        add(6, f"depth 2 borne out at {cond}", None if x["depth"] is not None else f"no decision at {cond}",
            lambda: x["borne_out"], "borne out" if x["borne_out"] else "not borne out")
    add(6, "the depth with thinking off", "not predicted", None, None)
    return out


# ------------------------------------------------------------------ the judgement ----
def judge(data: dict, why_gated: list[str] = ()) -> dict:
    """The run's judgement (the module's docstring)."""
    check(data)
    why_gated = list(why_gated) + [x for x in data["material"] if x not in why_gated]
    gated = bool(why_gated)
    crash = crash_rule(data)
    failing = {a for a, x in crash.items() if x["failing"]}
    rate = rates(data)
    ctrl = control(rate)
    held = reasoning(data)
    hits = collapses(data)
    comps = comparisons(rate, gated, failing, ctrl, bool(held), hits)
    conds = conditions(comps, ctrl, gated, failing, bool(held), hits)
    return {"gated": gated, "why_gated": why_gated, "crash": crash, "failing": failing, "control": ctrl,
            "reasoning": held, "collapses": hits, "short": short(data), "comparisons": comps, "conditions": conds,
            "predictions": predictions(comps, conds, ctrl, data["material"])}
