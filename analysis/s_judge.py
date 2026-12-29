#!/usr/bin/env python3
"""Phase S's judgement: from a run's loaded data to the verdicts, each condition's decision and the prediction
scores of PREREGISTRATION.md, "## Phase S:". No run directory is read and no gate applied here:
analysis/s_report.py loads the run, finds the reasons for no verdicts and calls `judge`. The thresholds, the
families and the decision are analysis/s_predictions.py's, the collapse detector analysis/r_predictions.py's.

judge(data, why_gated=())

data is a dict as analysis/s_report.py's load() returns it. The keys read, and no others:
  order     the prompt tags, in the prompt file's order
  material  every reason the build, files, prompts, design or manifest settings are not the registered ones.
            "Scoring" names all five. The report's gates add to the list, so call `judge` after them
  tab       {(arm, sub, tag): {"row": record}}: every counted request. Of a row: predicted_n, predicted_ms,
            finish_reason, content, reasoning_content
  counted   {(arm, sub): round}: the arm-runs that count, a retried one under its round
  runs      {(round, arm, sub): {"tokens": n, "res": record}}: every arm-run of every round. tokens: the prompt
            tokens it sent, the crash rule's exposure. res is read for the counted ones alone: res["rows"]
  crashes   [{"arm", "class", "crash": {"kernel_log_read"}}]
arm is a name in s_predictions.ARMS; sub is the sub-block of the arm's condition, 0 to 3 at one request in
flight and 0 to 7 at two and four.

why_gated  the reasons this run gets no verdicts ("No verdicts"); empty when it gets them. A reason in
           data["material"] gates the run whether or not it is repeated here.

It returns a dict:
  gated, why_gated
  crash        {MTP arm: the crash rule's counts, p and outcome}
  failing      the arms that fail it
  kn           the known negative: state, holds (None: not judged), pairs, differ, arms, left_out
  left_out     {condition with one request in flight: {prompt left out of its comparisons: the requests that put
               it out}}
  collapses    every one in a counted arm-run: arm, cond, depth, sub, tag, rule, unit, counted
  comparisons  five a condition: family (E, L, U), cond, depths (top, bottom), arms, judged, why, shown (None when
               not judged; family E: faster), eligible (E), within (L and U: the top depth shown not more than 2 %
               slower than the bottom one), m, se, df, lo, hi (log scale; the estimate is given also where it is
               not judged), lacks (not judged for want of sub-blocks or prompts, or an arm the known negative
               leaves out), lost (sub-blocks a counted collapse removed); one in flight: prompts, gone, short;
               in flight: subs (those used) and unremoved (m, se, df, lo, hi with the lost ones kept in; it carries
               no verdict)
  conditions   {cond: depth (None: no decision; 0: no speculation), borne_out, why (no decision's reasons),
               eligible {d}, slower {1: L, 2: U}, failing (the depths the decision was told of), collapses
               {depth: {counted, listed}: {rule: n}}, lost {(family, top depth): sub-blocks}}
  predictions  [{n, what, held (True, False, or None: not scored), why, got}]
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import g_predictions as GPR  # noqa: E402
import g_report as G  # noqa: E402
import n_predictions as NP  # noqa: E402
import r_predictions as R  # noqa: E402
import s_predictions as S  # noqa: E402

PREREG = ROOT / "PREREGISTRATION.md"
HEADING = "## Phase S:"
ARM_OF = {S.arm(d, c): (c, d) for c in S.CONDITIONS for d in S.KEYS}
# (family, the top depth, the depth it is set against), the same at every condition
PAIRS = (("E", 1, 0), ("E", 2, 0), ("E", 3, 0), ("L", 1, 2), ("U", 2, 3))
LEVEL_OF = {"E": S.E_LEVEL, "L": S.N_LEVEL, "U": S.N_LEVEL}
RULES = ("repeat", "acceptance")
KN_ARMS = tuple(S.arm(d, c) for c in S.ONE_IN_FLIGHT for d in S.KEYS)


def depth_text(d: int) -> str:
    return "no speculation" if d == 0 else f"depth {d}"


def check(data: dict) -> None:
    """Every arm and sub-block in the data is one of this phase's: another name would read as a missing one."""
    keys = [(a, s) for a, s, _ in data["tab"]] + list(data["counted"]) + [(a, s) for _, a, s in data["runs"]]
    bad = sorted({(a, s) for a, s in keys if a not in ARM_OF or s not in range(S.SUB_BLOCKS[ARM_OF[a][0]])}, key=str)
    bad += sorted({(c["arm"], None) for c in data["crashes"] if c["arm"] not in ARM_OF}, key=str)
    if bad:
        raise ValueError(f"not an arm and sub-block of Phase S: {bad[:3]}")


# ------------------------------------------------------------------ the crash rule ----
def crash_rule(data: dict) -> dict:
    """Each MTP arm against its condition's baseline, Phase R's rule: the D and O crashes of each, the prompt tokens
    of every request each sent over all its arm-runs, and the one-sided exact binomial p of the arm's share of the
    crashes against its share of the tokens. A baseline's crash whose kernel log could not be read is left out of
    its count."""
    tokens = dict.fromkeys(ARM_OF, 0)
    own = dict.fromkeys(ARM_OF, 0)
    unread = dict.fromkeys(ARM_OF, 0)
    for (_, arm, _), x in data["runs"].items():
        tokens[arm] += x["tokens"]
    for c in data["crashes"]:
        read = bool(c["crash"].get("kernel_log_read"))
        if ARM_OF[c["arm"]][1] == 0 and not read:
            continue
        if c["class"] in ("D", "O"):
            own[c["arm"]] += 1
            unread[c["arm"]] += not read

    def p_of(k: int, t: int, kb: int, tb: int) -> float | None:
        return GPR.own_cause_p(k, t, kb, tb) if k + kb == 0 or t + tb > 0 else None

    out = {}
    for cond in S.CONDITIONS:
        ref = S.arm(0, cond)
        for d in S.DEPTHS:
            arm = S.arm(d, cond)
            k, t, kb, tb = own[arm], tokens[arm], own[ref], tokens[ref]
            p, without = p_of(k, t, kb, tb), p_of(k - unread[arm], t, kb, tb)
            failing = p is not None and p < G.CRASH_P
            out[arm] = {"against": ref, "own": k, "base": kb, "tokens": t, "base_tokens": tb, "p": p,
                        "failing": failing, "unreadable": unread[arm],
                        # Phase G's flag: the outcome rests on crashes whose kernel log could not be read
                        "rests_on_unreadable": failing and not (without is not None and without < G.CRASH_P)}
    return out


# ------------------------------------------------------------------ collapse, known negative ----
def collapses(data: dict) -> list[dict]:
    """Every collapse in a counted arm-run's responses. One is counted, and removes its sub-block from the
    comparisons that use its arm, only in an MTP arm at two or four in flight; every other is listed."""
    hits = []
    for (arm, sub), rnd in sorted(data["counted"].items(), key=lambda kv: (S.ARMS.index(kv[0][0]), kv[0][1])):
        cond, depth = ARM_OF[arm]
        for row in data["runs"][(rnd, arm, sub)]["res"]["rows"]:
            got = R.collapse(row, depth)
            if got:
                hits.append({"arm": arm, "cond": cond, "depth": depth, "sub": sub, "tag": row.get("tag"),
                             "rule": got[0], "unit": got[1], "counted": depth > 0 and S.LEVEL[cond] > 1})
    return hits


def known_negative(data: dict) -> dict:
    """Over the eight arms with one request in flight: a pair of arm and prompt judged with at least three of four
    sub-blocks in which its request counted, differing when its texts are not all the same; an arm with more than
    ten prompts not judged is left out; it holds when at most 1 % of the judged pairs of the other arms differ."""
    tab, arms = data["tab"], {}
    for arm in KN_ARMS:
        subs = range(S.SUB_BLOCKS[ARM_OF[arm][0]])
        judged, not_judged, differing = 0, 0, []
        for tag in data["order"]:
            texts = [NP.text(tab[(arm, s, tag)]["row"]) for s in subs if (arm, s, tag) in tab]
            if len(texts) < S.MIN_SUB_ONE:
                not_judged += 1
                continue
            judged += 1
            if len(set(texts)) > 1:
                differing.append(tag)
        arms[arm] = {"judged_pairs": judged, "differing": differing, "not_judged": not_judged,
                     "judged": not_judged <= S.KN_MAX_OUT}
    used = [a for a in arms if arms[a]["judged"]]
    pairs = sum(arms[a]["judged_pairs"] for a in used)
    differ = sum(len(arms[a]["differing"]) for a in used)
    holds = differ <= S.KN_SHARE * pairs if used else None
    return {"arms": arms, "pairs": pairs, "differ": differ, "holds": holds,
            "state": "not judged" if holds is None else "holds" if holds else "fails",
            "left_out": [a for a in arms if not arms[a]["judged"]]}


def left_out(data: dict) -> dict[str, dict[str, list[str]]]:
    """For each condition with one request in flight, the prompts left out of its comparisons: those with a counted
    request, in one of that condition's arms, that fails r_predictions.passes (with thinking off, one that returned
    reasoning text too); each with those requests."""
    out: dict[str, dict[str, list[str]]] = {c: {} for c in S.ONE_IN_FLIGHT}
    for (arm, sub, tag), a in sorted(data["tab"].items(), key=lambda kv: (S.ARMS.index(kv[0][0]), kv[0][1])):
        cond = ARM_OF[arm][0]
        if cond in out and not R.passes(a["row"], cond == "off"):
            out[cond].setdefault(tag, []).append(f"{arm} sub-block {sub}")
    return out


# ------------------------------------------------------------------ the estimates ----
def one_estimate(data: dict, a: str, b: str, gone: dict, level: float) -> dict:
    """Phase H's estimator of a over b at one in flight (analysis/g_report.py `estimate`): each prompt kept needs
    three sub-blocks in which both its requests counted."""
    tab, order = data["tab"], tuple(data["order"])
    subs = range(S.SUB_BLOCKS[ARM_OF[a][0]])
    vals = {(t, s): D.rate(tab[(a, s, t)]["row"]) - D.rate(tab[(b, s, t)]["row"])
            for t in order for s in subs if (a, s, t) in tab and (b, s, t) in tab}
    return G.estimate(vals, level, [t for t in order if t in gone], min_blocks=S.MIN_SUB_ONE,
                      min_docs=len(order) - S.LEFT_OUT_CAP, units=order)


def full_rates(data: dict) -> dict:
    """{(arm, sub): the rate while the server is full} of each counted arm-run in flight, every request of it."""
    out = {}
    for (arm, sub), rnd in data["counted"].items():
        if S.LEVEL[ARM_OF[arm][0]] > 1:
            window = D.full_load_window(data["runs"][(rnd, arm, sub)]["res"]["rows"])
            if window is None:                          # as r_predictions.full_load_logs: not dropped unsaid
                raise ValueError(f"no full-load window in a counted arm-run: {arm}, sub-block {sub}")
            out[(arm, sub)] = window["rate"]
    return out


def f_estimate(rates: dict, a: str, b: str, subs: list[int]) -> dict:
    """The mean over sub-blocks of the log ratio of a's rate to b's, for a t interval on sub-blocks - 1."""
    logs = [math.log(rates[(a, s)] / rates[(b, s)]) for s in subs]
    if len(logs) < 2:
        return {"m": None, "se": None, "df": None}
    e = R.t_estimate(logs)
    return {k: e[k] for k in ("m", "se", "df")}


def read_family(family: str, e: dict) -> dict:
    """An estimate with its family's interval and what the interval shows."""
    f = (S.family_e if family == "E" else S.family_n)(e["m"], e["se"], e["df"])
    return {"m": e["m"], "se": e["se"], "df": e["df"], "lo": f["lo"], "hi": f["hi"],
            "shown": f["faster" if family == "E" else "shown"], "eligible": f.get("eligible"),
            "within": f.get("within")}


def comparisons(data: dict, gated: bool, failing: set, kn: dict, hits: list[dict]) -> list[dict]:
    gone, rates = left_out(data), full_rates(data)
    held = {(h["arm"], h["sub"]) for h in hits if h["counted"]}
    out = []
    for cond in S.CONDITIONS:
        for family, top, bottom in PAIRS:
            a, b = S.arm(top, cond), S.arm(bottom, cond)
            c = {"family": family, "cond": cond, "depths": (top, bottom), "arms": (a, b), "lost": []}
            if cond in S.ONE_IN_FLIGHT:
                e = one_estimate(data, a, b, gone[cond], LEVEL_OF[family])
                c.update(read_family(family, e), prompts=len(e["docs"]), gone=len(e["gone"]), short=e["short"])
                want = None if e["judged"] else (
                    f"{len(e['gone'])} prompts left out and {len(e['short'])} short of {S.MIN_SUB_ONE} sub-blocks, "
                    f"more than {S.LEFT_OUT_CAP} together")
            else:
                both = [s for s in range(S.SUB_BLOCKS[cond]) if (a, s) in rates and (b, s) in rates]
                c["lost"] = [s for s in both if (a, s) in held or (b, s) in held]
                c["subs"] = [s for s in both if s not in c["lost"]]
                c.update(read_family(family, f_estimate(rates, a, b, c["subs"])))
                every = read_family(family, f_estimate(rates, a, b, both))     # its numbers alone: no verdict
                c["unremoved"] = {k: every[k] for k in ("m", "se", "df", "lo", "hi")}
                want = None if len(c["subs"]) >= S.MIN_SUB_F else (
                    f"{len(c['subs'])} sub-blocks counted for both arms, fewer than {S.MIN_SUB_F}")
            dropped = [x for x in (a, b) if x in kn["left_out"]]
            c["lacks"] = bool(want or dropped)
            if gated:
                why = "no verdicts in this run"
            elif failing & {a, b}:
                why = f"{', '.join(x for x in (a, b) if x in failing)} failing the crash rule"
            elif dropped:
                why = f"{', '.join(dropped)} left out of the known negative"
            elif kn["holds"] is not True:
                why = f"the known negative {'fails' if kn['holds'] is False else 'is not judged'}"
            else:
                why = want
            c.update(judged=why is None, why=why)
            if why is not None:
                c.update(shown=None, eligible=None, within=None)
            out.append(c)
    return out


def find(comps: list[dict], family: str, cond: str, top: int) -> dict:
    return next(c for c in comps if (c["family"], c["cond"], c["depths"][0]) == (family, cond, top))


# ------------------------------------------------------------------ the decision ----
def conditions(comps: list[dict], holds: bool | None, gated: bool, failing: set, hits: list[dict]) -> dict:
    """Each condition's decision, by s_predictions.decision, which is given the families' results as they are.
    holds: the known negative's outcome, None also where no verdicts are computed."""
    out = {}
    for cond in S.CONDITIONS:
        e = {d: find(comps, "E", cond, d) for d in S.DEPTHS}
        pair = {1: find(comps, "L", cond, 1), 2: find(comps, "U", cond, 2)}
        eligible = {d: e[d]["eligible"] for d in S.DEPTHS}
        slower = {d: pair[d]["shown"] for d in (1, 2)}
        fail = frozenset(d for d in S.DEPTHS if S.arm(d, cond) in failing)
        got = S.decision(holds, eligible, slower, fail)
        why = []
        if got["depth"] is None:
            if gated:
                why = ["no verdicts in this run"]
            elif holds is not True:
                why = [f"the known negative {'fails' if holds is False else 'is not judged'}"]
            else:
                why = [f"E, depth {d}: {e[d]['why']}" for d in S.DEPTHS if eligible[d] is None and d not in fail]
                why += [f"{c['family']}: {c['why']}" for d, c in pair.items()
                        if slower[d] is None and not {d, d + 1} & fail]
        counts = {d: {"counted": dict.fromkeys(RULES, 0), "listed": dict.fromkeys(RULES, 0)} for d in S.KEYS}
        for h in hits:
            if h["cond"] == cond:
                counts[h["depth"]]["counted" if h["counted"] else "listed"][h["rule"]] += 1
        out[cond] = {"depth": got["depth"], "borne_out": got["borne_out"], "why": why, "eligible": eligible,
                     "slower": slower, "failing": set(fail), "collapses": counts,
                     "lost": {(x["family"], x["depths"][0]): x["lost"] for x in comps if x["cond"] == cond}}
    return out


# ------------------------------------------------------------------ the predictions ----
def _ranges(n: int) -> str:
    """The four conditions' ranges as the list writes them, each a pair of groups."""
    return "; ".join(rf"(\d\.\d\d) to (\d\.\d\d) {re.escape(S.COND_TEXT[c])}" for c in S.CONDITIONS[:n])


# the registration's numbered list; a group is what the scoring reads
PREDICTION_LINES = (
    r"1\. The known negative holds over the arms with one request in flight that it can judge\.",
    r"2\. Family E: depths 1 and 2 are faster than no speculation at all four conditions, and depth 3 with thinking "
    r"on at one request in flight\. Depth 3 at the other three conditions is not predicted: no run has measured it "
    r"there\.",
    rf"3\. Depth 2 over no speculation rounds to {_ranges(4)}\.",
    rf"4\. Family L, depth 1 against depth 2: shown more than 2 % slower at all four conditions, its estimate "
    rf"rounding within {_ranges(4)}\.",
    r"5\. Family U, depth 2 against depth 3: no verdict is predicted at any condition\. With thinking on at one "
    r"request in flight the estimate is predicted to round within (\d\.\d\d) to (\d\.\d\d)\.",
    r"6\. (?:For no condition is it predicted that depth 2 is borne out: |"
    r"(Depth 2 is borne out with thinking on at one request in flight); )[^\n]*",
)


def registered_predictions() -> dict | None:
    """The ranges of the registered list and the conditions it predicts borne out, or None when a line of it does
    not stand once, word for word."""
    text = PREREG.read_text(encoding="utf-8")
    sec = re.search(rf"^{re.escape(HEADING)}[^\n]*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not sec:
        return None
    got = [re.findall(rf"^{pattern}$", sec.group(1), re.M) for pattern in PREDICTION_LINES]
    if any(len(x) != 1 for x in got):
        return None
    e, l_, u = ([float(x) for x in got[i][0]] for i in (2, 3, 4))
    return {"e": {c: (e[2 * i], e[2 * i + 1]) for i, c in enumerate(S.CONDITIONS)},
            "l": {c: (l_[2 * i], l_[2 * i + 1]) for i, c in enumerate(S.CONDITIONS)},
            "u": (u[0], u[1]), "borne": ("on",) if got[5][0] else ()}


def predictions(comps: list[dict], conds: dict, kn: dict, material: list[str]) -> list[dict]:
    """Each range and direction of the list, and a prediction that depth 2 is borne out, scored on its own
    ("Scoring")."""
    reg = registered_predictions()
    if reg is None:
        return [{"n": None, "what": "the predictions", "held": None, "got": None,
                 "why": "the registration's numbered list does not read, each line once"}]
    out = []

    def add(n, what, why, held, got):
        out.append({"n": n, "what": what, "why": why, "held": None if why else held(), "got": None if why else got})

    why = material[0] if material else ("the known negative is not judged" if kn["holds"] is None else None)
    add(1, "the known negative holds", why, lambda: kn["holds"], f"{kn['differ']} of {kn['pairs']} pairs differ")
    # a run without verdicts, or a known negative that fails or is not judged, leaves every comparison not judged
    # with that as its reason, so from here a comparison's own `why` is every exclusion it has

    def direction(n, family, cond, top, what):
        x = find(comps, family, cond, top)
        add(n, what, x["why"], lambda: x["shown"], "shown" if x["shown"] else "not shown")

    def within(n, family, cond, top, rng, what):
        x = find(comps, family, cond, top)
        est = None if x["why"] else math.exp(x["m"])
        add(n, f"{what} within {rng[0]:.2f} to {rng[1]:.2f}", x["why"], lambda: NP.in_range(est, *rng),
            None if x["why"] else f"{D.estimate_text(est)}, rounded {D.round2(est)}")

    for cond in S.CONDITIONS:
        for d in (1, 2) + ((3,) if cond == "on" else ()):
            direction(2, "E", cond, d, f"E at {cond}: depth {d} faster than no speculation")
    add(2, "E at off, c2 and c4: depth 3", "not predicted", None, None)
    for cond in S.CONDITIONS:
        within(3, "E", cond, 2, reg["e"][cond], f"at {cond}, depth 2 over no speculation,")
    for cond in S.CONDITIONS:
        direction(4, "L", cond, 1, f"L at {cond}: depth 1 shown more than 2 % slower than depth 2")
        within(4, "L", cond, 1, reg["l"][cond], f"L at {cond}: the estimate")
    add(5, "U's verdicts", "not predicted", None, None)
    within(5, "U", "on", 2, reg["u"], "U at on: the estimate")
    if not reg["borne"]:
        add(6, "depth 2 borne out", "not predicted", None, None)
    for cond in reg["borne"]:
        x = conds[cond]
        add(6, f"depth 2 borne out at {cond}", None if x["depth"] is not None else f"no decision at {cond}",
            lambda: x["borne_out"], "borne out" if x["borne_out"] else "not borne out")
    return out


# ------------------------------------------------------------------ the judgement ----
def judge(data: dict, why_gated: list[str] = ()) -> dict:
    """The run's judgement (the module's docstring)."""
    check(data)
    why_gated = list(why_gated) + [x for x in data["material"] if x not in why_gated]
    gated = bool(why_gated)
    crash = crash_rule(data)
    failing = {a for a, x in crash.items() if x["failing"]}
    kn = known_negative(data)
    hits = collapses(data)
    comps = comparisons(data, gated, failing, kn, hits)
    conds = conditions(comps, None if gated else kn["holds"], gated, failing, hits)
    return {"gated": gated, "why_gated": why_gated, "crash": crash, "failing": failing, "kn": kn,
            "left_out": left_out(data), "collapses": hits, "comparisons": comps, "conditions": conds,
            "predictions": predictions(comps, conds, kn, data["material"])}
