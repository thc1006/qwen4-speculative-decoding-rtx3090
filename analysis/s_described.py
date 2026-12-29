#!/usr/bin/env python3
"""Phase S's described quantities: what PREREGISTRATION.md, "## Phase S:", lists as described and not judged, and
the listings its rules ask for. analysis/s_report.py loads the run, judges it (analysis/s_judge.py) and prints
what `render` returns; nothing here gives a verdict, gates a run or counts an arm-run.

    lines, grades_why = s_described.render(data, run_dir, judgement, earlier=None)

data       the dict analysis/s_report.py's load() returns: order, meta, tab, runs, counted, records, crashes,
           xids. An arm-run's block is the sub-block of its condition
run_dir    the run's directory, read for telemetry.csv (with env.txt's zone) and s_grade.json
judgement  s_judge.judge(data, ...)'s return: its comparisons, collapses and left-out prompts are read, not remade
earlier    the same ratios in earlier runs on Phase H's prompts (`earlier_runs`), read from their committed records
           when not given

lines are the report's Markdown lines; grades_why is why RUN_DIR/s_grade.json was refused, or None. What cannot be
computed from a record prints as `unavailable`, with its count or its reason, never as zero.
"""
from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import g_more as GM  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import p_report as PR  # noqa: E402
import r_described as X  # noqa: E402
import r_predictions as R  # noqa: E402
import s_judge as J  # noqa: E402
import s_predictions as S  # noqa: E402

GRADES = "s_grade.json"
WRITER = "analysis/s_grade.py"
MTP_ARMS = tuple(S.arm(d, c) for c in S.CONDITIONS for d in S.DEPTHS)
FLIGHT_ARMS = tuple(S.arm(d, c) for c in S.CONDITIONS if S.LEVEL[c] > 1 for d in S.KEYS)
THINKING_ARMS = tuple(S.arm(d, c) for c in S.CONDITIONS if c != "off" for d in S.KEYS)
# a level is a number in flight, as Phase P's rule and report take it: thinking on and off at one share a median
LEVEL_ARMS = tuple((f"{n} in flight", tuple(S.arm(d, c) for c in S.CONDITIONS if S.LEVEL[c] == n for d in S.KEYS))
                   for n in sorted(set(S.LEVEL.values())))
# the earlier runs read beside each comparison: analysis/s_predictions.py's stand-ins, and Phase I's ratio of depth
# 2 over none, which the section's "Described" names and which is no stand-in (S.SOURCES sets the registered ranges)
RUNS_BESIDE = {**S.SOURCES, (2, 0, "on"): (*S.SOURCES[(2, 0, "on")], ("I", True))}
UNAVAILABLE, num, ratio, interval, pct = X.UNAVAILABLE, X.num, X.ratio, X.interval, X.pct
table, section, is_number, usable = X.table, X.section, X.is_number, X.usable


def subs(arm: str) -> range:
    return range(S.SUB_BLOCKS[J.ARM_OF[arm][0]])


def requests(data: dict, arm: str) -> list[tuple[int, str, dict]]:
    """(sub-block, prompt, record) of an arm's counted requests."""
    tab = data["tab"]
    return [(s, t, tab[(arm, s, t)]["row"]) for s in subs(arm) for t in data["order"] if (arm, s, t) in tab]


def counted_run(data: dict, arm: str, s: int) -> dict | None:
    """The record of the arm-run that counts for an arm and sub-block, or None."""
    rnd = data["counted"].get((arm, s))
    return None if rnd is None else data["runs"][(rnd, arm, s)]["res"]


def comparison_text(c: dict) -> str:
    return f"{J.depth_text(c['depths'][0])} over {J.depth_text(c['depths'][1])}"


# ------------------------------------------------------------------ the estimates ----
def units(c: dict) -> str:
    """What a comparison of the judgement was estimated over."""
    if c["cond"] in S.ONE_IN_FLIGHT:
        return f"{c['prompts']} prompts ({c['gone']} left out, {len(c['short'])} short)"
    lost = f" (without {', '.join(map(str, c['lost']))}: counted collapses)" if c["lost"] else ""
    return f"{len(c['subs'])} sub-blocks{lost}"


def kept_in(c: dict) -> str:
    """A comparison in flight with the sub-blocks its counted collapses removed kept in."""
    if c["cond"] in S.ONE_IN_FLIGHT:
        return "nothing is removed at one in flight"
    if not c["lost"]:
        return "no sub-block removed"
    e = c["unremoved"]
    return f"{ratio(e['m'])} ({interval(e)})"


def earlier_runs() -> dict:
    """{(top depth, bottom depth, condition): [(run, ratio)]}: each comparison's ratio in the earlier runs on
    Phase H's prompts (RUNS_BESIDE), computed as analysis/s_predictions.py computes a stand-in's, from their
    committed records, every sub-block counted; or {"why": ...} when the records cannot be read."""
    try:
        recs = S.records()
        return {key: [(name.split()[0], S.stand_in(recs[name], *key, name.split()[0], 0.0)["g"])
                      for name, _ in runs] for key, runs in RUNS_BESIDE.items()}
    except (R.Refused, OSError, ValueError, KeyError) as e:
        return {"why": f"{type(e).__name__}: {e}"}


def beside(judgement: dict, earlier: dict) -> list[str]:
    rows = []
    for c in judgement["comparisons"]:
        key = (*c["depths"], c["cond"])
        got = (UNAVAILABLE if "why" in earlier else
               "; ".join(f"Phase {run} {num(g)}" for run, g in earlier.get(key, [])) or "no earlier run measured it")
        rows.append([c["cond"], comparison_text(c), ratio(c["m"]), interval(c), units(c), kept_in(c), got])
    body = table(["condition", "comparison", "this run", "this run's interval", "this run over",
                  "this run with the removed sub-blocks kept in", "on Phase H's prompts"], rows)
    if "why" in earlier:
        body += ["", f"- the earlier runs' ratios are {UNAVAILABLE}: {earlier['why']}"]
    return section(
        f"Each ratio beside the same ratio on Phase H's prompts (this run's estimate with its family's interval, "
        f"{pct(S.E_LEVEL)} for no speculation and {pct(S.N_LEVEL)} for a depth over the next, none read as a "
        "verdict here; the earlier ratios are computed as analysis/s_predictions.py computes its stand-ins': Phases "
        "M and I on the #33778 build, Phases N and R on this one, every sub-block counted, Phase R's thinking off "
        "and in flight)", body)


# ------------------------------------------------------------------ by kind ----
def prompt_values(data: dict, judgement: dict, c: dict) -> dict:
    """{prompt: its log ratio of the comparison's two arms}: at one in flight the mean over the sub-blocks in which
    both requests counted, for a prompt kept with three such; in flight the mean over the sub-blocks the estimate
    uses, of each request's own decode rate."""
    tab = data["tab"]
    a, b = c["arms"]
    one = c["cond"] in S.ONE_IN_FLIGHT
    use = subs(a) if one else c["subs"]
    gone = judgement["left_out"].get(c["cond"], {})
    out = {}
    for t in data["order"]:
        got = [D.rate(tab[(a, s, t)]["row"]) - D.rate(tab[(b, s, t)]["row"])
               for s in use if (a, s, t) in tab and (b, s, t) in tab]
        if t not in gone and len(got) >= (S.MIN_SUB_ONE if one else 1):
            out[t] = st.fmean(got)
    return out


def by_kind(data: dict, judgement: dict) -> list[str]:
    kinds = sorted({m["kind"] for m in data["meta"].values()})
    out = []
    for cond in S.CONDITIONS:
        comps = [c for c in judgement["comparisons"] if c["cond"] == cond]
        values = [prompt_values(data, judgement, c) for c in comps]
        rows = []
        for k in kinds:
            cells = []
            for v in values:
                got = [x for t, x in v.items() if data["meta"][t]["kind"] == k]
                cells.append(f"{ratio(st.fmean(got))} ({len(got)})" if got else UNAVAILABLE)
            rows.append([k, *cells])
        out += ["", f"{S.COND_TEXT[cond]}:", ""] + table(["kind", *(comparison_text(c) for c in comps)], rows)
    return section(
        "Each ratio by kind (the geometric mean over the kind's prompts of each prompt's ratio, its number of "
        "prompts in brackets: at one request in flight over the sub-blocks in which both requests counted, the "
        "prompts left out of the comparison left out; in flight over the sub-blocks the estimate uses, of each "
        "request's own decode rate, which depends on its batch partners)", out[1:])


# ------------------------------------------------------------------ drafting ----
def acceptance_row(data: dict, arm: str) -> dict:
    """An MTP arm's acceptance by draft position: the mean over its counted requests of each position of the
    request's `acc per pos` line, over those whose line has as many positions as the arm drafts; and its drafted
    tokens accepted, pooled."""
    depth = J.ARM_OF[arm][1]
    got = [r.get("log_acc_per_pos") for _, _, r in requests(data, arm)]
    read = [x for x in got if isinstance(x, list) and len(x) == depth]
    drafted = [(r["draft_n"], r["draft_n_accepted"]) for _, _, r in requests(data, arm)
               if is_number(r.get("draft_n")) and is_number(r.get("draft_n_accepted"))]
    dn, da = sum(x for x, _ in drafted), sum(y for _, y in drafted)
    return {"depth": depth, "positions": [st.mean(x[i] for x in read) if read else None for i in range(depth)],
            "read": len(read), "not_read": len(got) - len(read), "drafted": dn, "accepted": da,
            "share": da / dn if dn else None, "no_counts": len(got) - len(drafted)}


def acceptance(data: dict) -> list[str]:
    rows = []
    for arm in MTP_ARMS:
        x = acceptance_row(data, arm)
        at = [num(x["positions"][i]) if i < x["depth"] else "-" for i in range(max(S.DEPTHS))]
        rows.append([arm, *at, x["read"], x["not_read"], num(x["share"]), f"{x['accepted']} of {x['drafted']}",
                     x["no_counts"]])
    return section(
        "Acceptance by draft position (each counted request's own `acc per pos` line: per position the mean over "
        "the requests whose line has as many positions as the arm's depth; the share of drafted tokens accepted is "
        "draft_n_accepted over draft_n, both summed over the counted requests that have them)",
        table(["arm", "position 1", "position 2", "position 3", "requests read", "requests not read",
               "share of drafted accepted", "accepted of drafted", "without counts"], rows))


def step_row(data: dict, arm: str) -> dict:
    """Phase N's step (analysis/p_report.py `step_cost`) for an MTP arm at one in flight: tokens a verification
    step, and a step's decode time over no speculation's time per token."""
    rows = [r for _, _, r in requests(data, arm)]
    base = [r for _, _, r in requests(data, S.arm(0, J.ARM_OF[arm][0]))]
    lacks = sum(not isinstance(r.get("log_draft_calls"), int) for r in rows)
    untimed = sum(not usable(r) for r in rows + base)
    if lacks:
        return {"why": f"{lacks} of its {len(rows)} counted requests lack the log's step count"}
    if untimed:
        return {"why": f"{untimed} counted requests, its own or no speculation's, lack a token count or a decode time"}
    calls = sum(r.get("log_draft_calls") or 0 for r in rows)
    if not calls or not base:
        return {"why": f"{len(rows)} counted requests with {calls} draft calls, and {len(base)} of no speculation's"}
    ms = sum(r["predicted_ms"] for r in base)
    n = sum(r["predicted_n"] for r in base)
    return {"requests": len(rows), "calls": calls, "tokens_a_step": sum(r["predicted_n"] - 1 for r in rows) / calls,
            "cost": (sum(r["predicted_ms"] for r in rows) / calls) / (ms / n)}


def steps(data: dict) -> list[str]:
    rows = []
    for arm in (S.arm(d, c) for c in S.ONE_IN_FLIGHT for d in S.DEPTHS):
        x = step_row(data, arm)
        rows.append([arm, UNAVAILABLE, UNAVAILABLE, x["why"]] if "why" in x else
                    [arm, num(x["tokens_a_step"]), num(x["cost"]),
                     f"{x['requests']} requests, {x['calls']} draft calls"])
    return section(
        "Tokens a step and a step's cost at one in flight (over the arm's counted requests: predicted_n less one, "
        "summed, over the log's draft calls summed; the cost is predicted_ms over draft calls, over the same "
        "condition's no-speculation arm's predicted_ms over predicted_n. In flight the log gives no step count "
        "for a request, so there is none there)",
        table(["arm", "tokens a step", "step's cost", "over"], rows))


# ------------------------------------------------------------------ the fastest depth ----
def fastest_row(data: dict, judgement: dict, cond: str) -> dict:
    """Over the prompts counted in all four of a condition's arms, the depth whose mean log decode rate over the
    prompt's counted requests is highest; a tie goes to the smaller depth. At one in flight each arm needs three
    sub-blocks and the prompts left out of the condition are left out."""
    need = S.MIN_SUB_ONE if cond in S.ONE_IN_FLIGHT else 1
    gone = judgement["left_out"].get(cond, {})
    got = dict.fromkeys(S.KEYS, 0)
    used = 0
    for t in data["order"]:
        rates = {}
        for d in S.KEYS:
            arm = S.arm(d, cond)
            v = [D.rate(data["tab"][(arm, s, t)]["row"]) for s in subs(arm) if (arm, s, t) in data["tab"]]
            if len(v) >= need:
                rates[d] = st.fmean(v)
        if t not in gone and len(rates) == len(S.KEYS):
            used += 1
            got[max(S.KEYS, key=lambda d: (rates[d], -d))] += 1
    return {"prompts": used, "count": got}


def fastest(data: dict, judgement: dict) -> list[str]:
    rows = []
    for cond in S.CONDITIONS:
        x = fastest_row(data, judgement, cond)
        rows.append([cond, x["prompts"],
                     *(f"{x['count'][d]} ({num(x['count'][d] / x['prompts'], '.2f')})" if x["prompts"]
                       else UNAVAILABLE for d in S.KEYS)])
    return section(
        "The share of prompts on which each depth was fastest (a prompt's mean log decode rate in each of the "
        "condition's four arms, over its counted requests; a tie goes to the smaller depth)",
        table(["condition", "prompts", *(J.depth_text(d) for d in S.KEYS)], rows))


# ------------------------------------------------------------------ the texts and collapses ----
def same_row(data: dict, arm: str) -> dict:
    """The prompts whose text is the same in every sub-block in which their request counted, among those that
    counted in two or more."""
    texts: dict[str, list] = {}
    for _, t, r in requests(data, arm):
        texts.setdefault(t, []).append(NP.text(r))
    compared = [v for v in texts.values() if len(v) >= 2]
    same = sum(len(set(v)) == 1 for v in compared)
    return {"compared": len(compared), "same": same, "share": same / len(compared) if compared else None,
            "not_compared": len(data["order"]) - len(compared)}


def same_texts(data: dict) -> list[str]:
    rows = []
    for arm in FLIGHT_ARMS:
        x = same_row(data, arm)
        rows.append([arm, x["compared"], x["same"] if x["compared"] else UNAVAILABLE, num(x["share"]),
                     x["not_compared"]])
    return section(
        "At two and four in flight: the share of prompts whose text is the same in every sub-block in which the "
        "request counted (reasoning and answer; over the prompts that counted in two sub-blocks or more)",
        table(["arm", "prompts compared", "same text", "share", "prompts counted fewer than twice"], rows))


def collapse_listing(judgement: dict) -> list[str]:
    rows = [[h["cond"], h["arm"], h["sub"], h["tag"], h["rule"], h["unit"] if h["unit"] else "-",
             "counted" if h["counted"] else "listed"] for h in judgement["collapses"]]
    body = table(["condition", "arm", "sub-block", "prompt", "rule", "unit (characters)", "counted or listed"], rows)
    if not rows:
        body = ["- no collapse in a counted arm-run"]
    return section(
        "Every collapse in a counted arm-run's responses (analysis/r_predictions.py `collapse`; counted only in an "
        "MTP arm at two or four in flight, where it removes its sub-block; a baseline's and every one at one in "
        "flight are listed and remove nothing)", body)


# ------------------------------------------------------------------ telemetry ----
def memory_row(data: dict, samples: list[dict], arm: str) -> dict:
    peaks, unread, none = [], 0, 0
    for s in subs(arm):
        res = counted_run(data, arm, s)
        if res is None:
            none += 1
            continue
        span = X.server_span(res)
        inside = [x["mem"] for x in samples if span and span[0] <= x["t"] <= span[1]]
        if inside:
            peaks.append(max(inside))
        else:
            unread += 1
    return {"peak": max(peaks) if peaks else None, "read": len(peaks), "unread": unread, "none": none}


def memory(data: dict, samples: list[dict]) -> list[str]:
    rows = []
    for arm in S.ARMS:
        x = memory_row(data, samples, arm)
        rows.append([arm, num(x["peak"], ".0f"), x["read"], x["unread"], x["none"]])
    return section(
        "Peak memory on the card, MiB (the highest memory.used sample of telemetry.csv between a counted arm-run's "
        "server start and its last answer; the arm's is the highest of its arm-runs')",
        ([] if samples else X.NO_TELEMETRY + [""])
        + table(["arm", "peak MiB", "arm-runs read", "arm-runs not read", "sub-blocks with none counted"], rows))


def clock_row(data: dict, samples: list[dict], arm: str) -> dict:
    """The telemetry samples in an arm's decode windows, each once an arm-run (analysis/p_report.py
    `decode_samples`)."""
    mine = {k: a for k, a in data["tab"].items() if k[0] == arm}
    timed = {k: a for k, a in mine.items()
             if all(is_number(a["row"].get(x)) for x in ("t_start", "t_end", "predicted_ms"))}
    recs = {k: v for k, v in data["records"].items() if isinstance(v, dict)}
    dec = PR.decode_samples(samples, timed, recs, arm)
    return {"sm": st.mean(x["sm"] for x in dec) if dec else None,
            "w": st.mean(x["w"] for x in dec) if dec else None,
            "cap": sum(x["cap"] for x in dec) if dec else None, "samples": len(dec), "requests": len(mine),
            "unplaced": len(mine) - len(GM.windows(timed, recs))}


def clocks(data: dict, samples: list[dict]) -> list[str]:
    rows = []
    for arm in S.ARMS:
        x = clock_row(data, samples, arm)
        cap = UNAVAILABLE if x["cap"] is None else f"{x['cap']} of {x['samples']}"
        rows.append([arm, num(x["sm"], ".0f"), num(x["w"], ".1f"), cap, x["samples"], x["requests"], x["unplaced"]])
    return section(
        "Clocks and power in decode windows (the telemetry samples inside a counted request's decode time, each "
        "sample once an arm-run however many requests were decoding; means over the arm's samples)",
        ([] if samples else X.NO_TELEMETRY + [""])
        + table(["arm", "SM MHz", "board power W", "power cap set", "samples", "requests", "requests not placed"],
                rows))


# ------------------------------------------------------------------ crashes ----
def crashes(data: dict) -> list[str]:
    missing: dict[str, int] = {}
    for (_, arm, _), x in data["runs"].items():
        missing[arm] = missing.get(arm, 0) + (x["res"] is None)
    rows = [[arm, *(sum(c["arm"] == arm and c["class"] == k for c in data["crashes"]) for k in ("P", "D", "O")),
             missing.get(arm, 0)] for arm in S.ARMS]
    body = table(["arm", "P", "D", "O", "arm-runs without a record (crashes unknown)"], rows) + [""]
    for c in sorted(data["crashes"], key=lambda c: (PR.ROUNDS.index(c["round"]), c["block"], S.ARMS.index(c["arm"]))):
        x = c["crash"]
        sig = (" [#33673's signature: an illegal memory access]"
               if any("illegal memory access" in ln for ln in x.get("cuda_error_lines") or []) else "")
        xid = UNAVAILABLE if x.get("xid_codes") is None else x["xid_codes"]
        flight = UNAVAILABLE if x.get("in_flight") is None else len(x["in_flight"])
        body.append(f"- {c['round']} {c['arm']} sub-block {c['block']}, server instance "
                    f"{x.get('server_instance', UNAVAILABLE)}: class {c['class']}, at {x.get('phase', UNAVAILABLE)}, "
                    f"{flight} in flight, Xid codes {xid}"
                    f"{'' if x.get('kernel_log_read') else ', the kernel log unreadable'}{sig}")
    if not data["crashes"]:
        body.append("- no crash recorded")
    return section("Crashes by arm, class (Phase P's P, D and O) and server instance, every round", body)


# ------------------------------------------------------------------ the grades ----
def read_grades(data: dict, run_dir: Path) -> tuple[dict | None, str | None]:
    """{(arm, sub-block, prompt): grade} of the counted requests, Phase N's reading of RUN_DIR/s_grade.json, or
    why it is refused."""
    g, why = NR.read_grades(run_dir, GRADES, WRITER)
    if g is not None:
        why = NR.grades_problem(g, data["tab"], data["meta"], GRADES)
    return (None, why) if why else (NR.counted_grades(g, data["tab"]), None)


def grades(graded: dict | None, why: str | None) -> list[str]:
    title = ("Phase N's grading of GSM8K and HumanEval (analysis/s_grade.py, RUN_DIR/s_grade.json; passes among "
             "the arm's graded counted requests, every sub-block)")
    if graded is None:
        return section(title, [f"- {UNAVAILABLE}: {why}"])

    def of(arm: str, kind: str, key: str) -> str:
        got = [x for k, x in graded.items() if k[0] == arm and x.get("kind") == kind]
        return f"{sum(bool(x.get(key)) for x in got)} of {len(got)}" if got else UNAVAILABLE

    rows = [[arm, of(arm, "gsm8k", "strict"), of(arm, "gsm8k", "lenient"), of(arm, "humaneval", "passed")]
            for arm in S.ARMS]
    return section(title, table(["arm", "GSM8K strict", "GSM8K lenient", "HumanEval passed"], rows))


# ------------------------------------------------------------------ the whole ----
def render(data: dict, run_dir: Path, judgement: dict, earlier: dict | None = None) -> tuple[list[str], str | None]:
    """The described part of the report (the module's docstring)."""
    run_dir = Path(run_dir)
    samples = D.telemetry(run_dir)
    graded, why = read_grades(data, run_dir)
    lines = ["", "## Described, not judged", "",
             "A counted request or arm-run is one the reading counts. `unavailable` is what a record does not give."]
    for part in (beside(judgement, earlier_runs() if earlier is None else earlier), by_kind(data, judgement),
                 acceptance(data), steps(data), fastest(data, judgement), same_texts(data),
                 collapse_listing(judgement), X.late_first(data, LEVEL_ARMS, "level"),
                 X.no_reasoning(data, THINKING_ARMS), memory(data, samples), clocks(data, samples), crashes(data),
                 X.xids(data), grades(graded, why)):
        lines += part
    return lines, why
