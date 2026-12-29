#!/usr/bin/env python3
"""Phase R's described quantities: what PREREGISTRATION.md, "## Phase R:", lists as described and not judged, and
the listings its rules ask for. analysis/r_report.py loads the run, judges it (analysis/r_judge.py) and prints
what `render` returns; nothing here gives a verdict, gates a run or counts an arm-run.

    lines, grades_why = r_described.render(data, run_dir, judgement, p=None)

data       the dict analysis/p_report.py's load() returns, read for Phase R's arms: order, meta, man (schedule),
           tab (entries with round, arm, block, tag, attempt, instance and row), runs, counted, records, crashes,
           xids. An arm-run's block is its sub-block
run_dir    the run's directory, read for telemetry.csv (with env.txt's zone), n_grade.json and the retry
           directories' manifests (the order the arm-runs ran)
judgement  r_judge.judge(data, ...)'s return: its comparisons, conditions and collapses are printed, not remade
p          Phase P's depth-2 gains (`p_gains`), read from Phase P's committed records when not given

lines are the report's Markdown lines; grades_why is why RUN_DIR/n_grade.json was refused, or None. What cannot be
computed from a record prints as `unavailable`, with its count or its reason, never as zero.
"""
from __future__ import annotations

import math
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_more as GM  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import p_predictions as PP  # noqa: E402
import p_report as PR  # noqa: E402
import r_judge as J  # noqa: E402
import r_predictions as R  # noqa: E402

PREREG = ROOT / "PREREGISTRATION.md"
UNAVAILABLE = "unavailable"
MTP_ARMS = tuple(R.arm(k, c) for c in R.CONDITIONS for k in J.MTP_KEYS)
ONE_ARMS = tuple(R.arm(k, "off") for k in J.MTP_KEYS)                    # the MTP arms at one in flight
FLIGHT = tuple(c for c in R.CONDITIONS if R.LEVEL[c] > 1)
FLIGHT_ARMS = tuple(R.arm(k, c) for c in FLIGHT for k in R.KEYS)
ROUND_OF = dict(D.ATTEMPTS)                                              # first is sq1, retry, retry2
# Phase P's comparison that each condition's depth-2 gain replicates
P_NAMES = {"off": "T1", "c2": "F1", "c4": "F2"}


def is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def num(x, spec: str = ".4f") -> str:
    return UNAVAILABLE if x is None else format(x, spec)


def ratio(log) -> str:
    """A log ratio's ratio."""
    return num(None if log is None else math.exp(log))


def interval(e: dict) -> str:
    return UNAVAILABLE if e.get("lo") is None else f"{ratio(e['lo'])} to {ratio(e['hi'])}"


def pct(level: float) -> str:
    return f"{100 * level:.2f} %"


def table(head: list[str], rows: list[list]) -> list[str]:
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"
    return [line(head), "|" + "---|" * len(head)] + [line(r) for r in rows]


def section(title: str, body: list[str]) -> list[str]:
    return ["", f"### {title}", ""] + body


def requests(data: dict, arm: str) -> list[tuple[int, str, dict]]:
    """(sub-block, prompt, record) of an arm's counted requests."""
    tab = data["tab"]
    return [(s, t, tab[(arm, s, t)]["row"]) for s in range(R.SUB_BLOCKS) for t in data["order"] if (arm, s, t) in tab]


def counted_run(data: dict, arm: str, s: int) -> tuple[str | None, dict | None]:
    """(round, record) of the arm-run that counts for an arm and sub-block, or (None, None)."""
    rnd = data["counted"].get((arm, s))
    return (None, None) if rnd is None else (rnd, data["runs"][(rnd, arm, s)]["res"])


# ------------------------------------------------------------------ the gains ----
def units(c: dict) -> str:
    """What a comparison of the judgement was estimated over."""
    if c["cond"] == "off":
        return f"{c['prompts']} prompts ({c['gone']} left out, {len(c['short'])} short)"
    lost = f" (without {', '.join(map(str, c['lost']))}: counted collapses)" if c["lost"] else ""
    return f"{len(c['subs'])} sub-blocks{lost}"


def kept_in(c: dict) -> str:
    """A comparison in flight with the sub-blocks its counted collapses removed kept in."""
    if c["cond"] == "off":
        return "nothing is removed at one in flight"
    if not c["lost"]:
        return "no sub-block removed"
    e = c["unremoved"]
    return f"{ratio(e['m'])} ({interval(e)})"


GAIN_HEAD = ["condition", "arm", "ratio", "interval", "over", "with the removed sub-blocks kept in"]


def gain_row(c: dict) -> list:
    return [c["cond"], c["arms"][0], ratio(c["m"]), interval(c), units(c), kept_in(c)]


def gains(judgement: dict) -> list[str]:
    rows = [gain_row(c) for c in judgement["comparisons"] if c["family"] == "E"]
    return section(
        "Each MTP arm's gain over no speculation at its condition (family E's estimate and its "
        f"{pct(R.E_LEVEL)} interval, as the judgement computes them: at off Phase H's estimator over the prompts "
        "kept, in flight the mean over sub-blocks of the log ratio of the full-load rates; no verdict is read here)",
        table(GAIN_HEAD, rows))


def pairs(judgement: dict) -> list[str]:
    """The new file at depth 1 against the old file at depth 1 (W's pair) and against its own depth 2 (D's)."""
    rows = []
    for c in judgement["comparisons"]:
        if c["family"] not in ("W", "D"):
            continue
        e = judgement["conditions"][c["cond"]]
        read = e["w_read" if c["family"] == "W" else "d_read"]
        said = ("no verdicts computed" if read is None else f"no decision at {c['cond']}" if not e["decided"]
                else "no" if not read else "yes" if c["shown"] is not None
                # the registered reading of one not judged: what the decision read is not the estimate on this row
                else "yes, as not shown" if c["family"] == "W" else "yes, as not judged")
        row = gain_row(c)
        row[1] = f"{c['arms'][0]} over {c['arms'][1]}"
        rows.append(row + [said])
    return section(
        "Old file against new file at depth 1, and the new file's depth 1 against its depth 2 (the first arm over "
        f"the second, so the new file's depth 1 is the numerator of both; the estimate and {pct(R.C_LEVEL)} interval "
        "of family W or D; no verdict is read here)",
        table(GAIN_HEAD[:1] + ["arms"] + GAIN_HEAD[2:] + ["read by the decision"], rows))


def p_gains() -> dict:
    """Phase P's T1, F1 and F2, the new file at depth 2 over no speculation, from Phase P's committed records by
    analysis/r_predictions.py's reading of them (the one the registration's ranges come from), each with the
    interval at Phase P's level; or {"why": ...} when the records cannot be read."""
    try:
        base, mtp = NP.arm("qwen4", 0), NP.arm("qwen4", 2)
        arms = tuple(a + s for a in (base, mtp) for s in ("", PP.THINK_OFF, "-c2", "-c4"))
        data = R.load(R.RUN_P, arms, R.BLOCKS_P)
        one = (base, mtp, base + PP.THINK_OFF, mtp + PP.THINK_OFF)
        gone = {t for a in one for t in R.left_out(data, (a,), a.endswith(PP.THINK_OFF))}
        got = {"off": R.estimate(data, mtp + PP.THINK_OFF, base + PP.THINK_OFF, gone)}
        for c in FLIGHT:
            got[c] = R.t_estimate(R.full_load_logs(data, mtp + R.SUFFIX[c], base + R.SUFFIX[c]))
    except (R.Refused, OSError, ValueError, KeyError) as e:
        return {"why": f"{type(e).__name__}: {e}"}
    out = {}
    for c, e in got.items():
        level = PP.T_LEVEL if c == "off" else PP.F_LEVEL
        lo, hi = A.interval(e["m"], e["se"], e["df"], level)
        over = f"{e['prompts']} prompts, {e['blocks']} blocks" if c == "off" else f"{e['blocks']} blocks"
        out[c] = {"m": e["m"], "lo": lo, "hi": hi, "level": level, "over": over}
    return out


def beside_p(judgement: dict, p: dict) -> list[str]:
    rows = []
    for cond in R.CONDITIONS:
        c = J.find(judgement["comparisons"], "E", cond, "new2")
        theirs = p.get(cond)
        got = ([ratio(theirs["m"]), f"{interval(theirs)} ({pct(theirs['level'])})", theirs["over"]] if theirs
               else [UNAVAILABLE] * 3)
        rows.append([cond, ratio(c["m"]), f"{interval(c)} ({pct(R.E_LEVEL)})", units(c), kept_in(c), P_NAMES[cond],
                     *got])
    body = table(["condition", "this run", "this run's interval", "this run over",
                  "this run with the removed sub-blocks kept in", "Phase P's comparison", "Phase P",
                  "Phase P's interval", "Phase P over"], rows)
    if "why" in p:
        body += ["", f"- Phase P's figures are unavailable: {p['why']}"]
    return section(
        "The new file's depth-2 gain at each condition beside Phase P's (this run: the row of the table of gains "
        "over no speculation, with the figure that keeps the removed sub-blocks in; Phase P: its T1, F1 and F2 "
        "from its committed records, its own prompts left out and its own interval levels)", body)


# ------------------------------------------------------------------ drafting ----
def acceptance_row(data: dict, arm: str) -> dict:
    """An MTP arm's acceptance by draft position: the mean over its counted requests of each position of the
    request's `acc per pos` line, over those whose line has as many positions as the arm drafts; and its drafted
    tokens accepted, pooled."""
    depth = R.depth_of(arm)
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
        second = num(x["positions"][1]) if x["depth"] > 1 else "no second position"
        rows.append([arm, num(x["positions"][0]), second, x["read"], x["not_read"], num(x["share"]),
                     f"{x['accepted']} of {x['drafted']}", x["no_counts"]])
    return section(
        "Acceptance by draft position (each counted request's own `acc per pos` line: per position the mean over "
        "the requests whose line has as many positions as the arm's depth; the share of drafted tokens accepted is "
        "draft_n_accepted over draft_n, both summed over the counted requests that have them)",
        table(["arm", "position 1", "position 2", "requests read", "requests not read", "share of drafted accepted",
               "accepted of drafted", "without counts"], rows))


def step_row(data: dict, arm: str) -> dict:
    """Phase N's step (analysis/p_report.py `step_cost`) for an MTP arm at one in flight: tokens a verification
    step, and a step's decode time over no speculation's time per token."""
    rows = [r for _, _, r in requests(data, arm)]
    base = [r for _, _, r in requests(data, R.arm("base", J.ARM_OF[arm][0]))]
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
    for arm in ONE_ARMS:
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


# ------------------------------------------------------------------ rates and arm-runs ----
def usable(r: dict) -> bool:
    return all(is_number(r.get(k)) and r[k] > 0 for k in ("predicted_n", "predicted_ms"))


def decode_row(data: dict, arm: str) -> dict:
    """The requests' own decode rates of an arm (analysis/p_report.py's three readings), over its counted requests
    that have a token count and a decode time."""
    all_ = requests(data, arm)
    got = [{"tag": t, "row": r} for _, t, r in all_ if usable(r)]
    rows = [a["row"] for a in got]
    return {"median": PR.request_tok_s(rows), "per_prompt": PR.request_per_prompt_tok_s(got),
            "pooled": PR.request_pooled_tok_s(rows), "used": len(got), "unusable": len(all_) - len(got)}


def decode_rates(data: dict) -> list[str]:
    rows = []
    for arm in FLIGHT_ARMS:
        x = decode_row(data, arm)
        rows.append([arm, num(x["median"], ".2f"), num(x["per_prompt"], ".2f"), num(x["pooled"], ".2f"), x["used"],
                     x["unusable"]])
    return section(
        "Each request's own decode rate at two and four in flight, tokens per second (predicted_n over "
        "predicted_ms of each counted request, which depends on its batch partners; median over requests; per "
        "prompt the geometric mean over prompts of each prompt's mean log rate; pooled the tokens over the "
        "decode time, both summed)",
        table(["arm", "median", "per prompt", "pooled", "requests", "without a count or a time"], rows))


def window_row(res: dict) -> dict:
    """An arm-run's full-load window (analysis/d_report.py `full_load_window`) over every request of it: its share
    of the time from the first request sent to the last answer, and the tokens interpolated at its end."""
    rows = res.get("rows") or []
    bad = sum(not all(is_number(r.get(k)) for k in ("t_start", "t_end", "predicted_ms", "predicted_n")) for r in rows)
    if bad or not rows:
        return {"why": f"{bad} of its {len(rows)} requests lack a time or a token count"}
    w = D.full_load_window(rows)
    if w is None:
        return {"why": "it has no full-load window"}
    span = max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows)
    return {"share": (w["end"] - w["start"]) / span, "interpolated": w["interpolated"], "tokens": w["tokens"]}


def slot_text(res: dict) -> str:
    got = Counter(r.get("slot") for r in res.get("rows") or [])
    named = [f"slot {k}: {got[k]}" for k in sorted(k for k in got if k is not None)]
    if got[None]:
        named.append(f"no slot recorded: {got[None]}")
    return ", ".join(named) or UNAVAILABLE


def arm_runs(data: dict) -> list[str]:
    rows = []
    for arm in R.ARMS:
        for s in range(R.SUB_BLOCKS):
            rnd, res = counted_run(data, arm, s)
            if res is None:
                rows.append([arm, s, "none counted"] + [UNAVAILABLE] * 4)
                continue
            w = window_row(res)
            got = ([f"{UNAVAILABLE}: {w['why']}", UNAVAILABLE, UNAVAILABLE] if "why" in w else
                   [num(w["share"]), num(w["interpolated"], ".1f"), num(w["tokens"], ".1f")])
            rows.append([arm, s, rnd, *got, slot_text(res)])
    return section(
        "Each counted arm-run: the share of its time (first request sent to last answer) that the full-load window "
        "covers, the tokens interpolated at the window's end, the tokens it counts, and the requests its record "
        "gives each slot (at one in flight the window is the whole arm-run)",
        table(["arm", "sub-block", "round", "window's share", "tokens interpolated", "tokens in the window",
               "requests per slot"], rows))


# ------------------------------------------------------------------ telemetry ----
def server_span(res: dict) -> tuple[float, float] | None:
    """An arm-run's server start and its last answer, in Unix seconds, or None."""
    s = (res.get("servers") or [{}])[0]
    rows = res.get("rows") or []
    if not (is_number(s.get("t_start_unix")) and is_number(s.get("wall_offset"))) or not rows:
        return None
    if not all(is_number(r.get("t_end")) for r in rows):
        return None
    return s["t_start_unix"], max(r["t_end"] for r in rows) + s["wall_offset"]


def memory_row(data: dict, samples: list[dict], arm: str) -> dict:
    peaks, unread, none = [], 0, 0
    for sub in range(R.SUB_BLOCKS):
        _, res = counted_run(data, arm, sub)
        if res is None:
            none += 1
            continue
        span = server_span(res)
        inside = [x["mem"] for x in samples if span and span[0] <= x["t"] <= span[1]]
        if inside:
            peaks.append(max(inside))
        else:
            unread += 1
    return {"peak": max(peaks) if peaks else None, "read": len(peaks), "unread": unread, "none": none}


NO_TELEMETRY = ["- unavailable: telemetry.csv, or env.txt's date line that gives its zone, is missing or unreadable"]


def memory(data: dict, samples: list[dict]) -> list[str]:
    rows = []
    for arm in R.ARMS:
        x = memory_row(data, samples, arm)
        rows.append([arm, num(x["peak"], ".0f"), x["read"], x["unread"], x["none"]])
    return section(
        "Peak memory on the card, MiB (the highest memory.used sample of telemetry.csv between a counted arm-run's "
        "server start and its last answer; the arm's is the highest of its arm-runs')",
        ([] if samples else NO_TELEMETRY + [""])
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
    for arm in R.ARMS:
        x = clock_row(data, samples, arm)
        cap = UNAVAILABLE if x["cap"] is None else f"{x['cap']} of {x['samples']}"
        rows.append([arm, num(x["sm"], ".0f"), num(x["w"], ".1f"), cap, x["samples"], x["requests"], x["unplaced"]])
    return section(
        "Clocks and power in decode windows (the telemetry samples inside a counted request's decode time, each "
        "sample once an arm-run however many requests were decoding; means over the arm's samples)",
        ([] if samples else NO_TELEMETRY + [""])
        + table(["arm", "SM MHz", "board power W", "power cap set", "samples", "requests", "requests not placed"],
                rows))


# ------------------------------------------------------------------ the order, and VRAM temperature ----
def attempts(data: dict, run_dir: Path) -> list[dict]:
    """Every arm-run of every round in the order it ran (analysis/d_report.py `execution_order`: the square's rows
    in its manifest's schedule, then the retries by their manifests' creation time), each with the one before it
    and, in the square, the sub-block before its own."""
    out = []
    last, before_last = None, None                  # the square's current and previous sub-blocks
    for rep, arm, attempt in D.execution_order(run_dir, data["man"]):
        rnd, cond = ROUND_OF[attempt], J.ARM_OF[arm][0]
        x = {"round": rnd, "arm": arm, "cond": cond, "sub": rep,
             "record": (data["runs"].get((rnd, arm, rep)) or {}).get("res"),
             "counted": data["counted"].get((arm, rep)) == rnd, "before": out[-1] if out else None}
        if rnd == "sq1":
            if (cond, rep) != last:
                last, before_last = (cond, rep), last
            x["preceding"] = before_last
        out.append(x)
    return out


def vram_reading(res: dict | None) -> tuple[float | None, str | None]:
    """(the VRAM temperature before an arm-run, None) or (None, why there is none)."""
    if res is None:
        return None, "no record"
    v = res.get("vram_temp_before")
    if is_number(v):
        return float(v), None
    if isinstance(v, str):
        return None, re.sub(r"/home/[^/\s]+", "/home/<user>", v)
    return None, "not recorded"


def before_text(a: dict) -> str:
    b = a["before"]
    if b is None:
        return "none: the run's first"
    note = "" if b["record"] is not None else " (no record)"
    return f"{b['arm']}{'' if b['round'] == 'sq1' else ' (' + b['round'] + ')'}{note}"


def preceding_text(a: dict) -> str:
    if a["round"] != "sq1":
        return "a retry round"
    p = a["preceding"]
    return "none: the run's first" if p is None else f"{p[0]} sub-block {p[1]}"


def preceding_group(a: dict) -> str:
    if a["round"] != "sq1":
        return "a retry round"
    return "none: the run's first" if a["preceding"] is None else a["preceding"][0]


def readings(group: list[dict]) -> list:
    """n read, mean, lowest, highest and n not read of some arm-runs' VRAM temperatures."""
    got = [vram_reading(a["record"])[0] for a in group]
    v = [x for x in got if x is not None]
    return [len(v), num(st.mean(v) if v else None, ".1f"), num(min(v) if v else None, ".1f"),
            num(max(v) if v else None, ".1f"), len(got) - len(v)]


NO_SCHEDULE = ["- unavailable: the square's manifest records no schedule, so the order the arm-runs ran is not known"]


def vram(data: dict, run_dir: Path) -> list[str]:
    title = ("VRAM temperature before each arm-run, degrees C (each record's vram_temp_before; every arm-run of "
             "every round, counted or not, in the order of the square's manifest schedule and then of the retries' "
             "creation times)")
    if not data["man"].get("schedule"):
        return section(title, NO_SCHEDULE)
    order = attempts(data, run_dir)
    why: dict[str, int] = {}
    rows = []
    for i, a in enumerate(order):
        v, reason = vram_reading(a["record"])
        if v is None:
            why.setdefault(reason, len(why) + 1)
        rows.append([i + 1, a["round"], a["arm"], a["sub"], "yes" if a["counted"] else "no", before_text(a),
                     preceding_text(a), f"{UNAVAILABLE} [{why[reason]}]" if v is None else f"{v:.1f}"])
    head = ["read", "mean", "lowest", "highest", "not read"]
    body = ["By arm:", ""]
    body += table(["arm", *head], [[arm, *readings([a for a in order if a["arm"] == arm])] for arm in R.ARMS])
    groups = [*R.CONDITIONS, "none: the run's first", "a retry round"]
    body += ["", "By the condition of the preceding sub-block:", ""]
    body += table(["preceding", *head],
                  [[g, *readings([a for a in order if preceding_group(a) == g])] for g in groups])
    body += ["", "Each arm-run:", ""]
    body += table(["#", "round", "arm", "sub-block", "counted", "ran after", "preceding sub-block", "VRAM"], rows)
    body += [f"- [{k}] {reason}" for reason, k in why.items()]
    return section(title, body)


def sub_blocks(data: dict, run_dir: Path) -> list[str]:
    title = ("Each sub-block of the square: the arm that ran before its first, the sub-block before it (by the "
             "square's manifest schedule), and the mean VRAM temperature before its four arm-runs (the square's, not "
             "the retries')")
    if not data["man"].get("schedule"):
        return section(title, NO_SCHEDULE)
    order = [a for a in attempts(data, run_dir) if a["round"] == "sq1"]
    rows = []
    for x in R.schedule():
        mine = [a for a in order if (a["cond"], a["sub"]) == (x["cond"], x["sub"])]
        if not mine:
            rows.append([x["cond"], x["sub"], x["super"]] + [UNAVAILABLE] * 4)
            continue
        n, mean, _, _, unread = readings(mine)
        rows.append([x["cond"], x["sub"], x["super"], before_text(mine[0]), preceding_text(mine[0]), mean,
                     f"{n} read, {unread} not"])
    return section(title, table(["condition", "sub-block", "super-block", "ran before its first",
                                 "preceding sub-block", "mean VRAM", "readings"], rows))


# ------------------------------------------------------------------ the kernels ----
def attention_paragraph() -> str | None:
    """The registration's paragraph on the attention kernels, read in the source and not traced."""
    sec = re.search(rf"^{re.escape(R.HEADING)}$(.*?)(?=^## |\Z)", PREREG.read_text(encoding="utf-8"), re.M | re.S)
    got = re.findall(r"^The attention kernels differ too[^\n]*$", sec.group(1), re.M) if sec else []
    return got[0] if len(got) == 1 else None


def kernels() -> list[str]:
    try:
        k = R.kernels()
        body = (["Quantised products that leave MMVQ:", ""] + R.quantised_rows(k)
                + ["", "Float products whose target-pass kernel differs from no speculation's at the same number in "
                   "flight:", ""] + R.float_rows(k))
    except (R.Refused, OSError, ValueError, KeyError) as e:
        body = [f"- the tables are {UNAVAILABLE}: {e}"]
    para = attention_paragraph()
    body += ["", para if para else f"- the attention kernels' paragraph is {UNAVAILABLE} from the registration"]
    return section("The kernels (analysis/r_predictions.py's tables from docs/weights/p_rows.json and the build's "
                   "thresholds, at nominal widths; described, not tested)", body)


# ------------------------------------------------------------------ crashes ----
def crashes(data: dict) -> list[str]:
    missing = Counter(arm for (_, arm, _), x in data["runs"].items() if x["res"] is None)
    rows = [[arm, *(sum(c["arm"] == arm and c["class"] == k for c in data["crashes"]) for k in ("P", "D", "O")),
             missing[arm]] for arm in R.ARMS]
    body = table(["arm", "P", "D", "O", "arm-runs without a record (crashes unknown)"], rows) + [""]
    for c in sorted(data["crashes"], key=lambda c: (PR.ROUNDS.index(c["round"]), c["block"], R.ARMS.index(c["arm"]))):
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


def xids(data: dict) -> list[str]:
    got = data.get("xids")
    if got is None:
        body = [f"- {UNAVAILABLE}: kernel.log was not read"]
    else:
        body = [f"- {len(got)} lines"]
        body += ["    " + re.sub(r"^(\d{4}-\d\d-\d\dT\S+\s+)\S+(\s)", r"\1<host>\2", line) for *_, line in got]
    return section("Every Xid line of kernel.log (the host's name replaced by <host>)", body)


# ------------------------------------------------------------------ the texts ----
def w_pairs(data: dict, cond: str) -> tuple[int, int]:
    """(pairs, identical) of W's pairs at a condition: a prompt and sub-block in which the request of both the
    old file's and the new file's depth-1 arms counted, identical when reasoning and answer are."""
    old, new = R.arm("old1", cond), R.arm("new1", cond)
    tab = data["tab"]
    both = [(s, t) for s, t, _ in requests(data, new) if (old, s, t) in tab]
    return len(both), sum(NP.text(tab[(old, s, t)]["row"]) == NP.text(tab[(new, s, t)]["row"]) for s, t in both)


def w_texts(data: dict) -> list[str]:
    rows = []
    for cond in R.CONDITIONS:
        n, same = w_pairs(data, cond)
        rows.append([cond, n, same if n else UNAVAILABLE, num(same / n if n else None)])
    return section(
        "The share of identical texts in W's pairs (the old file's and the new file's depth-1 requests for one "
        "prompt in one sub-block, both counted; identical reasoning and identical answer)",
        table(["condition", "pairs", "identical", "share"], rows))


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


def late_first(data: dict, groups: list | None = None, what: str = "condition") -> list[str]:
    """`groups`: [(what a line names, its arms)], each with a median of its own; Phase R's conditions when not
    given. analysis/s_described.py hands in Phase S's levels."""
    body = []
    for where, arms in groups or [(cond, [R.arm(k, cond) for k in R.KEYS]) for cond in R.CONDITIONS]:
        got = [(arm, s, t, PR.first_token_ms(r)) for arm in arms for s, t, r in requests(data, arm)]
        ms = [x[3] for x in got if x[3] is not None]
        med = st.median(ms) if ms else None
        slow = [x for x in got if med is not None and x[3] is not None and x[3] > PP.SLOW_FIRST * med]
        body.append(f"- at {where}: median {num(med, '.1f')} ms over {len(ms)} requests; the first step is "
                    f"{UNAVAILABLE} for {len(got) - len(ms)}; {len(slow) if ms else UNAVAILABLE} later than "
                    f"{PP.SLOW_FIRST} times the median")
        body += [f"  - {arm} sub-block {s} {t}: {x:.1f} ms" for arm, s, t, x in slow]
    return section(
        "Requests whose first streamed token came later than "
        f"{PP.SLOW_FIRST} times its {what}'s median (ms from the request to its first streamed step, over the "
        f"{what}'s counted requests)", body)


def no_reasoning(data: dict, thinking: tuple | None = None) -> list[str]:
    """`thinking`: the arms with thinking on; Phase R's, all in flight, when not given."""
    body = []
    for arm in thinking or FLIGHT_ARMS:
        all_ = requests(data, arm)
        none = [(s, t) for s, t, r in all_ if not r.get("reasoning_content")]
        body.append(f"- {arm}: {len(none) if all_ else UNAVAILABLE} of {len(all_)} counted requests")
        body += [f"  - sub-block {s} {t}" for s, t in none]
    return section("Thinking-on requests that returned no reasoning text", body)


# ------------------------------------------------------------------ the grades ----
def read_grades(data: dict, run_dir: Path) -> tuple[dict | None, str | None]:
    """{(arm, sub-block, prompt): grade} of the counted requests, Phase N's reading of RUN_DIR/n_grade.json, or
    why it is refused."""
    g, why = NR.read_grades(run_dir)
    if g is not None:
        why = NR.grades_problem(g, data["tab"], data["meta"])
    return (None, why) if why else (NR.counted_grades(g, data["tab"]), None)


def grades(data: dict, graded: dict | None, why: str | None) -> list[str]:
    title = ("Phase N's grading of GSM8K and HumanEval (analysis/n_grade.py, RUN_DIR/n_grade.json; passes among "
             "the arm's graded counted requests, every sub-block)")
    if graded is None:
        return section(title, [f"- {UNAVAILABLE}: {why}"])

    def of(arm: str, kind: str, key: str) -> str:
        got = [x for k, x in graded.items() if k[0] == arm and x.get("kind") == kind]
        return f"{sum(bool(x.get(key)) for x in got)} of {len(got)}" if got else UNAVAILABLE

    rows = [[arm, of(arm, "gsm8k", "strict"), of(arm, "gsm8k", "lenient"), of(arm, "humaneval", "passed")]
            for arm in R.ARMS]
    return section(title, table(["arm", "GSM8K strict", "GSM8K lenient", "HumanEval passed"], rows))


# ------------------------------------------------------------------ the whole ----
def render(data: dict, run_dir: Path, judgement: dict, p: dict | None = None) -> tuple[list[str], str | None]:
    """The described part of the report (the module's docstring)."""
    run_dir = Path(run_dir)
    samples = D.telemetry(run_dir)
    graded, why = read_grades(data, run_dir)
    lines = ["", "## Described, not judged", "",
             "A counted request or arm-run is one the reading counts. `unavailable` is what a record does not give."]
    for part in (beside_p(judgement, p_gains() if p is None else p), gains(judgement), pairs(judgement),
                 acceptance(data), steps(data), decode_rates(data), arm_runs(data), memory(data, samples),
                 clocks(data, samples), vram(data, run_dir), sub_blocks(data, run_dir), kernels(), crashes(data),
                 xids(data), w_texts(data), same_texts(data), collapse_listing(judgement), late_first(data),
                 no_reasoning(data), grades(data, graded, why)):
        lines += part
    return lines, why
