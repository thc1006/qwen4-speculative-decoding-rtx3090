#!/usr/bin/env python3
"""Phase V's described quantities: what PREREGISTRATION.md, "## Phase V:", lists as described and not judged.
analysis/v_report.py loads the run, judges it (analysis/v_judge.py) and prints what `render` returns; nothing here
gives a verdict, gates a run or counts an arm-run.

    lines = v_described.render(data, run_dir, judgement, beside=None)

Acceptance by draft position, peak memory, clocks and power in decode windows and the crashes are
analysis/s_described.py's, loaded again with Phase V's arms; `beside` is what `earlier` returns, read from the
committed records when not given.
"""
from __future__ import annotations

import importlib.util
import math
import statistics as st
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import v_judge as J  # noqa: E402
import v_predictions as V  # noqa: E402


def _s_described():
    """analysis/s_described.py loaded again under another name, over Phase V's arms and sub-blocks."""
    spec = importlib.util.spec_from_file_location("v_described_s_described", ROOT / "analysis" / "s_described.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.S = types.SimpleNamespace(ARMS=J.ARMS, DEPTHS=V.DEPTHS, arm=V.arm)
    mod.J = J
    mod.MTP_ARMS = tuple(a for a in J.ARMS if J.ARM_OF[a][1])
    mod.subs = lambda arm: range(J.SUBS[J.ARM_OF[arm][0]])
    return mod


SD = _s_described()
X = SD.X                                                   # analysis/r_described.py, as s_described reads it
UNAVAILABLE, num, ratio, interval = X.UNAVAILABLE, X.num, X.ratio, X.interval
table, section = X.table, X.section
THINKING_ARMS = tuple(a for a in J.ARMS if J.THINKS[J.ARM_OF[a][0]])


def level_of(arm: str) -> int:
    cond = J.ARM_OF[arm][0]
    return V.LEVEL.get(cond, V.AA_LEVEL)


LEVEL_ARMS = tuple((f"{n} in flight", tuple(a for a in J.ARMS if level_of(a) == n)) for n in (2, 4))


def comparison_text(c: dict) -> str:
    return f"{J.depth_text(c['depths'][0])} over {J.depth_text(c['depths'][1])}"


def figure(a: dict, b: dict, looped: set) -> tuple[float, float | None, int]:
    """From two arms' rates by sub-block: the ratio over every sub-block, the ratio over those not in `looped`, where
    an MTP arm of the two holds a repeated response (None where none is left), and the number of the latter."""
    subs = sorted(set(a) & set(b))
    logs = {i: math.log(a[i] / b[i]) for i in subs}
    rest = [logs[i] for i in subs if i not in looped]
    return math.exp(st.fmean(logs.values())), math.exp(st.fmean(rest)) if rest else None, len(rest)


def earlier() -> dict:
    """{(top, bottom, condition): {"S": figure, "R": figure or None}} for the thinking-on conditions, from Phase S's
    run and, for the comparisons it ran, Phase R's (analysis/v_predictions.py reads both); or {"why": ...} when the
    records cannot be read."""
    try:
        data = V.s_data()
        rates = V.SJ.full_rates(data)
        hits = {(h["arm"], h["sub"]) for h in V.SJ.collapses(data) if h["counted"]}     # the MTP arms' in flight
        out = {}
        for c in ("c2", "c4"):
            records, names = V.r_records(c)
            for top, bottom in (p[1:] for p in J.PAIRS):
                a, b = V.S.arm(top, c), V.S.arm(bottom, c)
                got = [{i: rates[(x, i)] for i in range(V.S.SUB_BLOCKS[c]) if (x, i) in rates} for x in (a, b)]
                s = figure(*got, {i for x, i in hits if x in (a, b)})
                r = None
                if top in names and bottom in names:
                    got = [{i: D.full_load_window(rows)["rate"] for i, rows in enumerate(records[names[d]])}
                           for d in (top, bottom)]
                    r = figure(*got, {i for d in (top, bottom) if d for i, rows in enumerate(records[names[d]])
                                      if any(V.R.collapse(x, d) for x in rows)})
                out[(top, bottom, c)] = {"S": s, "R": r}
        return out
    except (V.R.Refused, V.S.Refused, OSError, ValueError, KeyError) as e:
        return {"why": f"{type(e).__name__}: {e}"}


def figure_text(x: tuple[float, float | None, int]) -> str:
    every, rest, n = x
    return f"{num(every)} ({num(rest) if rest is not None else 'none'} over {n})"


def beside(judgement: dict, before: dict) -> list[str]:
    rows = []
    for c in judgement["comparisons"]:
        w = c["without"]
        key = (*c["depths"], c["cond"])
        if not V.THINKS[c["cond"]]:
            s = r = "no run had requests in flight with thinking off"
        elif "why" in before or key not in before:
            s = r = UNAVAILABLE
        else:
            s = figure_text(before[key]["S"])
            r = "did not run it" if before[key]["R"] is None else figure_text(before[key]["R"])
        kept = f"{ratio(w['m'])} over {len(w['subs'])}" if w["m"] is not None else f"{len(w['subs'])} sub-blocks left"
        rows.append([c["cond"], comparison_text(c), ratio(c["m"]), interval(c), kept, s, r])
    body = table(["condition", "comparison", "this run", "this run's interval",
                  "without the sub-blocks where an MTP arm of it repeats a response", "Phase S", "Phase R"], rows)
    if "why" in before:
        body += ["", f"- the earlier runs' ratios are {UNAVAILABLE}: {before['why']}"]
    return section("Each ratio beside the same ratio from Phases S and R (their ratios over every sub-block, and "
                   "in brackets over the sub-blocks in which no MTP arm of the comparison repeats a response, with the "
                   "number of those; other prompts, none read as a verdict here)", body)


def by_kind(data: dict, judgement: dict) -> list[str]:
    """In flight: the geometric mean over the kind's prompts of each prompt's ratio, each the mean over the
    comparison's sub-blocks of the two requests' own decode rates."""
    kinds = sorted({m["kind"] for m in data["meta"].values()})
    tab = data["tab"]
    out = []
    for cond in V.CONDITIONS:
        comps = [c for c in judgement["comparisons"] if c["cond"] == cond]
        rows = []
        for k in kinds:
            cells = []
            for c in comps:
                a, b = c["arms"]
                got = []
                for t in data["order"]:
                    if data["meta"][t]["kind"] != k:
                        continue
                    v = [D.rate(tab[(a, s, t)]["row"]) - D.rate(tab[(b, s, t)]["row"])
                         for s in c["subs"] if (a, s, t) in tab and (b, s, t) in tab]
                    if v:
                        got.append(st.fmean(v))
                cells.append(f"{ratio(st.fmean(got))} ({len(got)})" if got else UNAVAILABLE)
            rows.append([k, *cells])
        out += ["", f"{V.COND_TEXT[cond]}:", ""] + table(["kind", *(comparison_text(c) for c in comps)], rows)
    return section("Each ratio by kind (the geometric mean over the kind's prompts of each prompt's ratio, its number "
                   "of prompts in brackets; each request's own decode rate, which depends on its batch partners)",
                   out[1:])


def collapse_listing(judgement: dict) -> list[str]:
    rows = [[h["cond"], h["arm"], h["sub"], h["tag"], h["rule"], h["unit"] if h["unit"] else "-"]
            for h in judgement["collapses"]]
    body = table(["condition", "arm", "sub-block", "prompt", "rule", "unit (characters)"], rows)
    if not rows:
        body = ["- no repeated response in a counted arm-run"]
    return section("Every repeated response in a counted arm-run (analysis/r_predictions.py `collapse`; counted and "
                   "listed, and it removes nothing)", body)


def short_listing(judgement: dict) -> list[str]:
    body = [f"- {a} sub-block {s} {t}: {n} tokens" for a, s, t, n in judgement["short"]]
    return section(f"Responses under {J.SHORT_TOKENS} tokens in a counted arm-run (counted, and in its rate)",
                   body or ["- none"])


def render(data: dict, run_dir: Path, judgement: dict, before: dict | None = None) -> list[str]:
    """The described part of the report (the module's docstring)."""
    run_dir = Path(run_dir)
    samples = D.telemetry(run_dir)
    lines = ["", "## Described, not judged", "",
             "A counted request or arm-run is one the reading counts. `unavailable` is what a record does not give."]
    for part in (beside(judgement, earlier() if before is None else before), by_kind(data, judgement),
                 SD.acceptance(data), collapse_listing(judgement), short_listing(judgement),
                 X.late_first(data, LEVEL_ARMS, "level"), X.no_reasoning(data, THINKING_ARMS),
                 SD.memory(data, samples), SD.clocks(data, samples), SD.crashes(data), X.xids(data)):
        lines += part
    return lines


if __name__ == "__main__":
    sys.exit("analysis/v_described.py prints nothing on its own: analysis/v_report.py calls render")
