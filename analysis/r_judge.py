#!/usr/bin/env python3
"""Phase R's judgement: from a run's loaded data to the verdicts, the settings and the prediction scores of
PREREGISTRATION.md, "## Phase R:". No run directory is read and no gate applied here: analysis/r_report.py loads
the run, finds the reasons for no verdicts and calls `judge`. The thresholds, the families, the decision and the
collapse detector are analysis/r_predictions.py's.

judge(data, why_gated=(), elsewhere=())

data is a dict as analysis/p_report.py's load() returns it. The keys read, and no others:
  order     the prompt tags, in the prompt file's order
  material  every reason the build, files, prompts, design or manifest settings are not the registered ones.
            "Scoring" names all five, so the manifest's problems belong here too: p_report's load() puts those
            in "problems" alone. Its gates add to the list, so call `judge` after them
  tab       {(arm, sub, tag): {"row": record}}: every counted request. Of a row: predicted_n, predicted_ms,
            finish_reason, content, reasoning_content
  counted   {(arm, sub): round}: the arm-runs that count, a retried one under its round
  runs      {(round, arm, sub): {"tokens": n, "res": record}}: every arm-run of every round. tokens: the prompt
            tokens it sent, the crash rule's exposure. res is read for the counted ones alone: res["rows"], every
            request's tag, predicted_n, predicted_ms, t_start, t_end, content, reasoning_content, and timings'
            draft_n and draft_n_accepted
  crashes   [{"arm", "class", "crash": {"kernel_log_read"}}]
arm is a name in r_predictions.ARMS; sub is the sub-block of the arm's condition, 0 to 7.

why_gated  the reasons this run gets no verdicts ("No verdicts"); empty when it gets them. A reason in
           data["material"] gates the run whether or not it is repeated here.
elsewhere  the arms that fail the crash rule in another committed run of the phase (crash_rule of each); they
           count only where this run gets no verdicts or its known negative fails or is not judged.

It returns a dict:
  gated, why_gated
  crash        {MTP arm: the crash rule's counts, p and outcome}, for every run
  failing      the arms that fail it in this run
  kn           the known negative: state, holds (None: not judged), pairs, differ, arms, left_out
  left_out     {prompt left out of every thinking-off comparison: the requests that put it out}
  collapses    every one in a counted arm-run: arm, cond, key, sub, tag, rule, unit, counted
  comparisons  one a family, condition and arm (six a condition): family, cond, keys, arms, judged, why, shown
               (None when not judged; family E: faster), eligible (E), m, se, df, lo, hi (log scale; the estimate
               is given also where it is not judged), lacks (not judged for want of sub-blocks or prompts, or an
               arm the known negative leaves out), lost (sub-blocks a counted collapse removed); thinking off:
               prompts, gone, short; in flight: subs (those used) and unremoved (m, se, df, lo, hi with the lost
               ones kept in; it carries no verdict)
  conditions   {cond: setting, decided, c, d, w, eligible, failing (the keys the decision was told of),
               unjudged, w_read, d_read (None without verdicts), collapses {key: {counted, listed}: {rule: n}},
               lost {(family, key): sub-blocks}}. c, d and w are what the decision was given (c and w False also
               where not judged): a verdict is printed from comparisons alone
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

PREREG = ROOT / "PREREGISTRATION.md"
MTP_KEYS = R.KEYS[1:]                                   # old1, new1, new2
ARM_OF = {R.arm(k, c): (c, k) for c in R.CONDITIONS for k in R.KEYS}
# (family, the arm's key, the key it is set against), the same at every condition
PAIRS = (("E", "old1", "base"), ("E", "new1", "base"), ("E", "new2", "base"),
         ("C", "old1", "new2"), ("D", "new1", "new2"), ("W", "new1", "old1"))
FAMILY = {"E": R.family_e, "C": R.family_c, "D": R.family_d, "W": R.family_w}
LEVEL_OF = {"E": R.E_LEVEL, "C": R.C_LEVEL, "D": R.C_LEVEL, "W": R.C_LEVEL}
RULES = ("repeat", "acceptance")


def check(data: dict) -> None:
    """Every arm and sub-block in the data is one of this phase's: another name would read as a missing one."""
    keys = [(a, s) for a, s, _ in data["tab"]] + list(data["counted"]) + [(a, s) for _, a, s in data["runs"]]
    bad = sorted({(a, s) for a, s in keys if a not in ARM_OF or s not in range(R.SUB_BLOCKS)}, key=str)
    bad += sorted({(c["arm"], None) for c in data["crashes"] if c["arm"] not in ARM_OF}, key=str)
    if bad:
        raise ValueError(f"not an arm and sub-block of Phase R: {bad[:3]}")


# ------------------------------------------------------------------ the crash rule ----
def crash_rule(data: dict) -> dict:
    """Each MTP arm against its condition's baseline, Phase I's rule as Phase P changed it: the D and O crashes
    of each, the prompt tokens of every request each sent over all its arm-runs, and the one-sided exact binomial
    p of the arm's share of the crashes against its share of the tokens. A baseline's crash whose kernel log
    could not be read is left out of its count."""
    tokens = dict.fromkeys(ARM_OF, 0)
    own = dict.fromkeys(ARM_OF, 0)
    unread = dict.fromkeys(ARM_OF, 0)
    for (_, arm, _), x in data["runs"].items():
        tokens[arm] += x["tokens"]
    for c in data["crashes"]:
        read = bool(c["crash"].get("kernel_log_read"))
        if ARM_OF[c["arm"]][1] == "base" and not read:
            continue
        if c["class"] in ("D", "O"):
            own[c["arm"]] += 1
            unread[c["arm"]] += not read

    def p_of(k: int, t: int, kb: int, tb: int) -> float | None:
        return GPR.own_cause_p(k, t, kb, tb) if k + kb == 0 or t + tb > 0 else None

    out = {}
    for cond in R.CONDITIONS:
        ref = R.arm("base", cond)
        for key in MTP_KEYS:
            arm = R.arm(key, cond)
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
    for (arm, sub), rnd in sorted(data["counted"].items(), key=lambda kv: (R.ARMS.index(kv[0][0]), kv[0][1])):
        cond, key = ARM_OF[arm]
        for row in data["runs"][(rnd, arm, sub)]["res"]["rows"]:
            got = R.collapse(row, R.depth_of(arm))
            if got:
                hits.append({"arm": arm, "cond": cond, "key": key, "sub": sub, "tag": row.get("tag"),
                             "rule": got[0], "unit": got[1], "counted": key != "base" and R.LEVEL[cond] > 1})
    return hits


def known_negative(data: dict) -> dict:
    """Over the four thinking-off arms: a pair of arm and prompt judged with at least five sub-blocks in which its
    request counted, differing when its texts are not all the same; an arm with more than ten prompts not judged
    is left out; it holds when at most 1 % of the judged pairs of the other arms differ."""
    tab, arms = data["tab"], {}
    for key in R.KEYS:
        arm = R.arm(key, "off")
        judged, not_judged, differing = 0, 0, []
        for tag in data["order"]:
            texts = [NP.text(tab[(arm, s, tag)]["row"]) for s in range(R.SUB_BLOCKS) if (arm, s, tag) in tab]
            if len(texts) < R.MIN_SUB_OFF:
                not_judged += 1
                continue
            judged += 1
            if len(set(texts)) > 1:
                differing.append(tag)
        arms[arm] = {"judged_pairs": judged, "differing": differing, "not_judged": not_judged,
                     "judged": not_judged <= R.KN_MAX_OUT}
    used = [a for a in arms if arms[a]["judged"]]
    pairs = sum(arms[a]["judged_pairs"] for a in used)
    differ = sum(len(arms[a]["differing"]) for a in used)
    holds = differ <= R.KN_SHARE * pairs if used else None
    return {"arms": arms, "pairs": pairs, "differ": differ, "holds": holds,
            "state": "not judged" if holds is None else "holds" if holds else "fails",
            "left_out": [a for a in arms if not arms[a]["judged"]]}


def left_out(data: dict) -> dict[str, list[str]]:
    """The prompts left out of every thinking-off comparison: those with a counted request, in any thinking-off
    arm, that fails r_predictions.passes; each with those requests."""
    out: dict[str, list[str]] = {}
    for (arm, sub, tag), a in sorted(data["tab"].items(), key=lambda kv: (R.ARMS.index(kv[0][0]), kv[0][1])):
        if ARM_OF[arm][0] == "off" and not R.passes(a["row"], True):
            out.setdefault(tag, []).append(f"{arm} sub-block {sub}")
    return out


# ------------------------------------------------------------------ the estimates ----
def off_estimate(data: dict, a: str, b: str, gone: dict, level: float) -> dict:
    """Phase H's estimator of a over b at one in flight (analysis/g_report.py `estimate`): each prompt kept
    needs five sub-blocks in which both its requests counted."""
    tab, order = data["tab"], tuple(data["order"])
    vals = {(t, s): D.rate(tab[(a, s, t)]["row"]) - D.rate(tab[(b, s, t)]["row"])
            for t in order for s in range(R.SUB_BLOCKS) if (a, s, t) in tab and (b, s, t) in tab}
    return G.estimate(vals, level, [t for t in order if t in gone], min_blocks=R.MIN_SUB_OFF,
                      min_docs=len(order) - R.LEFT_OUT_CAP, units=order)


def full_rates(data: dict) -> dict:
    """{(arm, sub): the rate while the server is full} of each counted arm-run in flight, every request of it."""
    out = {}
    for (arm, sub), rnd in data["counted"].items():
        if R.LEVEL[ARM_OF[arm][0]] > 1:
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
    f = FAMILY[family](e["m"], e["se"], e["df"])
    return {"m": e["m"], "se": e["se"], "df": e["df"], "lo": f["lo"], "hi": f["hi"],
            "shown": f["faster" if family == "E" else "shown"], "eligible": f.get("eligible", False)}


def comparisons(data: dict, gated: bool, failing: set, kn: dict, hits: list[dict]) -> list[dict]:
    gone, rates = left_out(data), full_rates(data)
    held = {(h["arm"], h["sub"]) for h in hits if h["counted"]}
    out = []
    for cond in R.CONDITIONS:
        for family, ka, kb in PAIRS:
            a, b = R.arm(ka, cond), R.arm(kb, cond)
            c = {"family": family, "cond": cond, "keys": (ka, kb), "arms": (a, b), "lost": []}
            if cond == "off":
                e = off_estimate(data, a, b, gone, LEVEL_OF[family])
                c.update(read_family(family, e), prompts=len(e["docs"]), gone=len(e["gone"]), short=e["short"])
                want = None if e["judged"] else (
                    f"{len(e['gone'])} prompts left out and {len(e['short'])} short of {R.MIN_SUB_OFF} sub-blocks, "
                    f"more than {R.LEFT_OUT_CAP} together")
            else:
                both = [s for s in range(R.SUB_BLOCKS) if (a, s) in rates and (b, s) in rates]
                c["lost"] = [s for s in both if (a, s) in held or (b, s) in held]
                c["subs"] = [s for s in both if s not in c["lost"]]
                c.update(read_family(family, f_estimate(rates, a, b, c["subs"])))
                every = read_family(family, f_estimate(rates, a, b, both))     # its numbers alone: no verdict
                c["unremoved"] = {k: every[k] for k in ("m", "se", "df", "lo", "hi")}
                want = None if len(c["subs"]) >= R.MIN_SUB_F else (
                    f"{len(c['subs'])} sub-blocks counted for both arms, fewer than {R.MIN_SUB_F}")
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
                c.update(shown=None, eligible=False)
            out.append(c)
    return out


def find(comps: list[dict], family: str, cond: str, key: str) -> dict:
    return next(c for c in comps if (c["family"], c["cond"], c["keys"][0]) == (family, cond, key))


# ------------------------------------------------------------------ the decision ----
def conditions(comps: list[dict], holds: bool | None, failing: set, elsewhere: set, hits: list[dict]) -> dict:
    """Each condition's setting. holds: the known negative's outcome, None also where no verdicts are computed."""
    bad = failing if holds else failing | elsewhere
    out = {}
    for cond in R.CONDITIONS:
        e = {k: find(comps, "E", cond, k) for k in MTP_KEYS}
        eligible = {k: e[k]["eligible"] for k in MTP_KEYS}
        fail = frozenset(k for k in MTP_KEYS if R.arm(k, cond) in bad)
        unjudged = frozenset(k for k in MTP_KEYS if e[k]["lacks"])
        c = find(comps, "C", cond, "old1")["shown"] is True
        d = find(comps, "D", cond, "new1")["shown"]                 # None where D is not judged
        w = find(comps, "W", cond, "new1")["shown"] is True

        def setting(d_is):
            return R.decision(holds, c, d_is, w, eligible, fail, unjudged)

        counts = {k: {"counted": dict.fromkeys(RULES, 0), "listed": dict.fromkeys(RULES, 0)} for k in R.KEYS}
        for h in hits:
            if h["cond"] == cond:
                counts[h["key"]]["counted" if h["counted"] else "listed"][h["rule"]] += 1
        out[cond] = {
            "setting": setting(d), "decided": not R.no_decision(holds, eligible, fail, unjudged),
            "c": c, "d": d, "w": w, "eligible": eligible, "failing": set(fail), "unjudged": set(unjudged),
            # W is read only where C does not show it; D where C does, and else where the decision turns on it
            "w_read": not c if holds else None,
            "d_read": c or setting(True) != setting(False) if holds else None,
            "collapses": counts,
            "lost": {(x["family"], x["keys"][0]): x["lost"] for x in comps if x["cond"] == cond}}
    return out


# ------------------------------------------------------------------ the predictions ----
# the registration's numbered list; a group is a number the scoring reads
PREDICTION_LINES = (
    r"1\. The known negative holds over the thinking-off arms it can judge\. \(P's thinking-off arms: [^\n]*\)",
    r"2\. Family E: every one of the nine MTP arms is faster than no speculation at its condition \(depth 1 at c2 "
    r"and c4 rests on the step model alone: no run measured it\); the new file at depth 2 over no speculation "
    r"rounds to (\d\.\d\d) to (\d\.\d\d) at off; (\d\.\d\d) to (\d\.\d\d) at c2; (\d\.\d\d) to (\d\.\d\d) at c4 "
    r"\(replications of P's T1, F1 and F2\)\.",
    r"3\. C at thinking off, the old file at depth 1 against the new at depth 2: shown more than 2 % slower, its "
    r"estimate rounded to two decimals within (\d\.\d\d) to (\d\.\d\d)\.",
    r"4\. D at thinking off, the new file at depth 1 against depth 2: shown more than 2 % slower\.",
    r"5\. C at c2: not predicted; D at c2: not predicted; C at c4: not predicted; D at c4: not predicted\.",
    r"6\. W at off: not predicted; W at c2: not predicted; W at c4: not predicted \(W is read only where C does "
    r"not move\)\.",
    r"7\. The setting: off: new file, depth 2; c2: not predicted; c4: not predicted\.",
)


def registered_predictions() -> dict | None:
    """The ranges of the registered list, or None when a line of it does not stand once, word for word."""
    text = PREREG.read_text(encoding="utf-8")
    sec = re.search(rf"^{re.escape(R.HEADING)}$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not sec:
        return None
    got = [re.findall(rf"^{pattern}$", sec.group(1), re.M) for pattern in PREDICTION_LINES]
    if any(len(x) != 1 for x in got):
        return None
    e, c = [float(x) for x in got[1][0]], [float(x) for x in got[2][0]]
    return {"e": {cond: (e[2 * i], e[2 * i + 1]) for i, cond in enumerate(R.CONDITIONS)}, "c": (c[0], c[1])}


def predictions(comps: list[dict], conds: dict, kn: dict, material: list[str]) -> list[dict]:
    """Each verdict, direction, range and setting of the list, scored on its own ("Scoring")."""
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

    def direction(n, family, cond, key, what):
        x = find(comps, family, cond, key)
        add(n, what, x["why"], lambda: x["shown"], "shown" if x["shown"] else "not shown")

    def within(n, family, cond, key, rng, what):
        x = find(comps, family, cond, key)
        est = None if x["why"] else math.exp(x["m"])
        add(n, f"{what} within {rng[0]:.2f} to {rng[1]:.2f}", x["why"], lambda: NP.in_range(est, *rng),
            None if x["why"] else f"{D.estimate_text(est)}, rounded {D.round2(est)}")

    for cond in R.CONDITIONS:
        for key in MTP_KEYS:
            direction(2, "E", cond, key, f"E at {cond}: {R.KEY_TEXT[key]} faster than no speculation")
        within(2, "E", cond, "new2", reg["e"][cond], f"at {cond}, new file, depth 2 over no speculation,")
    direction(3, "C", "off", "old1", "C at off: shown more than 2 % slower")
    within(3, "C", "off", "old1", reg["c"], "C at off: the estimate")
    direction(4, "D", "off", "new1", "D at off: shown more than 2 % slower")
    add(5, "C and D at c2 and c4", "not predicted", None, None)
    add(6, "W at off, c2 and c4", "not predicted", None, None)
    x = find(comps, "E", "off", "new2")
    why = x["why"] or (None if conds["off"]["decided"] else "no decision at off")
    add(7, "the setting at off: new file, depth 2", why, lambda: conds["off"]["setting"] == "new2",
        R.KEY_TEXT[conds["off"]["setting"]])
    add(7, "the settings at c2 and c4", "not predicted", None, None)
    return out


# ------------------------------------------------------------------ the judgement ----
def judge(data: dict, why_gated: list[str] = (), elsewhere: set = frozenset()) -> dict:
    """The run's judgement (the module's docstring)."""
    check(data)
    why_gated = list(why_gated) + [x for x in data["material"] if x not in why_gated]
    gated = bool(why_gated)
    crash = crash_rule(data)
    failing = {a for a, x in crash.items() if x["failing"]}
    kn = known_negative(data)
    hits = collapses(data)
    comps = comparisons(data, gated, failing, kn, hits)
    conds = conditions(comps, None if gated else kn["holds"], failing, set(elsewhere), hits)
    return {"gated": gated, "why_gated": why_gated, "crash": crash, "failing": failing, "kn": kn,
            "left_out": left_out(data), "collapses": hits, "comparisons": comps, "conditions": conds,
            "predictions": predictions(comps, conds, kn, data["material"])}
