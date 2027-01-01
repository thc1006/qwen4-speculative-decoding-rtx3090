"""Phase V's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase V results" subsection and Phase V's
parts of the documents (its page, its row in the table of phases, its item in
"What it found" and its line on crashes), from the run's committed report
(analysis/v_report_<run>.md, analysis/v_report.py's), its records, its
ACTIVITY.txt and its load pilot's kernel log. Every figure comes from them;
where a sentence's shape assumes a direction or a verdict, the script checks
the figures against it and stops when they do not fit.

The note on the window is computed with the report's own judgement
(analysis/v_judge.py), run once as registered and once with the window ended
at the earlier completion.

tests/test_v_results.py holds each committed text to this output byte for byte.

    python3 analysis/v_results.py
"""
from __future__ import annotations

import functools
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import disclosures as DS  # noqa: E402
import layout as LY  # noqa: E402
import r_predictions as RP  # noqa: E402
import s_results as SR  # noqa: E402
import v_judge as J  # noqa: E402
import v_report as VR  # noqa: E402
from k_results import para  # noqa: E402
from r_results import cells, clock, one, section  # noqa: E402

need = DS.need
RUN = ROOT / "results" / DS.V_RUN
PILOT = "results/pilot/vload_20270101_094856"
N_PILOT = "results/pilot/nload_20261215_182733"
REPORT = ROOT / "analysis" / f"v_report_{RUN.name}.md"
DATE = "2027-01-01"
RESULTS = "### Phase V results, "
HEADING = "# V: the draft depth with two and four requests in flight"
ANCHOR = "#v-the-draft-depth-with-two-and-four-requests-in-flight"
CONDITIONS = ("c2", "c4", "c2-off", "c4-off")
HEADS = {"c2": "### Thinking on, two requests in flight", "c4": "### Thinking on, four requests in flight",
         "c2-off": "### Thinking off, two requests in flight", "c4-off": "### Thinking off, four requests in flight"}
COLUMNS = ("thinking on, two in flight", "thinking on, four in flight", "thinking off, two in flight",
           "thinking off, four in flight")
COMPARISONS = SR.COMPARISONS
CAP = 2048


def arm_of(depth: int, cond: str) -> str:
    think = "-think0" if cond.endswith("-off") else ""
    return (SR.BASE if depth == 0 else SR.ARM % depth) + think + "-" + cond.split("-")[0]


def window_note(data: dict) -> dict:
    """The report's judgement with the window ended at the (100 - N + 1)th completion, where that comes before
    the registered window's end, beside the judgement as registered."""
    registered = J.D.full_load_window
    inflight = {id(data["runs"][(rnd, arm, sub)]["res"]["rows"]): data["runs"][(rnd, arm, sub)]["res"]["concurrency"]
                for (arm, sub), rnd in data["counted"].items()}

    def earlier(rows):
        w = registered(rows)
        t1 = sorted(r["t_end"] for r in rows)[len(rows) - inflight[id(rows)]]
        if t1 >= w["end"]:
            return w
        t0, tokens = w["start"], 0.0
        for r in rows:
            dec = r["predicted_ms"] / 1000.0
            share = 1.0 if r["t_end"] <= t1 else min(max((t1 - (r["t_end"] - dec)) / dec, 0.0), 1.0)
            tokens += r["predicted_n"] * share
        return {**w, "rate": tokens / (t1 - t0), "end": t1}

    base = J.judge(data)
    moved = []
    for (arm, sub), rnd in sorted(data["counted"].items()):
        res = data["runs"][(rnd, arm, sub)]["res"]
        rows = res["rows"]
        a, b = registered(rows), earlier(rows)
        if a["end"] != b["end"]:
            last = max(rows, key=lambda r: r["t_start"])
            # the runner takes a prompt from its queue, then reads the clock: ready_perf + since_ready_s
            server, = (x for x in res["servers"] if x["instance"] == last["server_instance"])
            need(server["ready_perf"] + last["since_ready_s"] < b["end"],
                 "the last prompt had not been taken from the queue when the other worker finished")
            before = last["t_start"] - b["end"]
            moved.append((arm, before, a["end"] - b["end"], 1 - a["rate"] / b["rate"]))
    J.D.full_load_window = earlier
    try:
        other = J.judge(data)
    finally:
        J.D.full_load_window = registered
    pairs = list(zip(base["comparisons"], other["comparisons"]))
    need(len(pairs) == 20 and all(x["judged"] == y["judged"] and x.get("shown") == y.get("shown")
                                  and x.get("eligible") == y.get("eligible") and x.get("within") == y.get("within")
                                  for x, y in pairs), "a verdict depends on where the window ends")
    decided = lambda j: {c: (x["depth"], x["borne_out"]) for c, x in j["conditions"].items()}
    scored = lambda j: [(p["n"], p["what"], p["held"], p["why"]) for p in j["predictions"]]
    need(decided(base) == decided(other) and scored(base) == scored(other),
         "a decision or a prediction's score depends on where the window ends")
    # differences between the ratios as the report prints them, to four places
    gap = lambda x, y, k: abs(float(f"{math.exp(x[k]):.4f}") - float(f"{math.exp(y[k]):.4f}"))
    ratios = [gap(x, y, "m") for x, y in pairs if gap(x, y, "m") > 0.00005]
    ends = [max(gap(x, y, "lo"), gap(x, y, "hi")) for x, y in pairs]
    # the text says the ends "of their intervals": of the ratios that moved
    need(all(gap(x, y, "m") > 0.00005 for (x, y), e in zip(pairs, ends) if e > 0.00005),
         "an interval moved where its ratio did not")
    need(moved, "no window ends after a worker was already idle")
    return {"runs": len(moved), "mtp": all(a.startswith("spec-") for a, *_ in moved),
            "before_ms": (1000 * min(m[1] for m in moved), 1000 * max(m[1] for m in moved)),
            "longer_s": (min(m[2] for m in moved), max(m[2] for m in moved)),
            "lower": (min(m[3] for m in moved), max(m[3] for m in moved)),
            "moved": len(ratios), "most": max(ratios, default=0.0), "ends": max(ends)}


@functools.lru_cache(maxsize=None)
def facts() -> dict:
    rep = REPORT.read_text(encoding="utf-8")
    f: dict = {}
    counted = one(rf"^# Phase V, {RUN.name}: (\d+) of (\d+) requests counted$", rep).groups()
    need(counted == ("14400", "14400"), "not every request counted")
    f["requests"] = int(counted[0])
    need("- computed: no reason under \"No verdicts\" holds" in section(rep, "## Verdicts"), "no verdicts")
    arm_runs = section(rep, "## Arm-runs")
    need("(a retried arm-run is compared within its own sub-block):\n- none" in arm_runs
         and "Arm-runs with none counted after both retry rounds: 0" in arm_runs, "a retry")
    rule = cells(section(rep, "## The crash rule"))
    need(len(rule) == 12 and all(r[7] == "does not fail" and r[2] == r[3] == "0" for r in rule), "the crash rule")
    f["control"] = {}
    for mode in ("on", "off"):
        got = one(rf"^- thinking {mode}: holds; ratio ([0-9.]+) over 4 sub-blocks", section(rep, "## The control"))
        f["control"][mode] = got.group(1)

    e = SR.family(rep, "### Family E")
    lo_ = SR.family(rep, "### Family L")
    up = SR.family(rep, "### Family U")
    need(len(e) == 12 and len(lo_) == len(up) == 4, "the families' rows")
    f["table"] = {(c, k): v for t in (e, lo_, up) for (c, k), v in t.items()}
    need(set(f["table"]) == {(c, k) for c in CONDITIONS for k in COMPARISONS}, "the families' comparisons")
    need(all(v[4] == "8" for v in f["table"].values()), "a comparison did not use all 8 sub-blocks")
    f["level_e"] = one(r"^### Family E: .*?, ([0-9.]+) % two-sided", rep).group(1)
    f["level_l"] = one(r"^### Family L: .*?two-sided ([0-9.]+) % interval", rep).group(1)
    f["one_sided"] = f"{100 - (100 - float(f['level_l'])) / 2:.2f}"

    for c in CONDITIONS:
        part = section(rep, HEADS[c])
        need("- the rule gives depth 2\n" in part and "- failing the crash rule: none" in part,
             f"the rule does not give depth 2 at {c}")
        if c.endswith("-off"):
            need("- these prompts chose it for " in part and "the choice has not been tested on others" in part,
                 f"thinking off at {c}")
        else:
            need("- the README's depth 2 is borne out here, and depth 2 was shown not more than 2 % slower than depth 3"
                 in part, f"depth 2 at {c}")
        need(all(e[c, k][3] == SR.FASTER for k in COMPARISONS[:3]) and lo_[c, COMPARISONS[3]][3] == SR.SLOWER,
             f"the verdicts at {c}")
    need([up[c, COMPARISONS[4]][3] for c in CONDITIONS] == [SR.WITHIN] * 3 + [SR.NOT_WITHIN], "family U")
    n2, n3 = e["c4-off", COMPARISONS[1]], e["c4-off", COMPARISONS[2]]
    u = up["c4-off", COMPARISONS[4]]
    need(float(n3[0]) > float(n2[0]) and float(u[0]) < 1 and float(u[1][0]) < 0.98,
         "depth 3's estimate at four in flight with thinking off is not the higher one")

    predictions = [x for x in section(rep, "## Predictions").splitlines() if x.startswith("- ")]
    right = [x for x in predictions if re.search(r": correct \(", x)]
    need(all(x in right or x.endswith(": not predicted") for x in predictions), "a prediction failed or went unscored")
    f["predictions"] = len(right)

    rows_ = cells(section(rep, "### Every repeated response in a counted arm-run"))
    rules = [r[4] for r in rows_]
    need(set(rules) == {"repeat", "acceptance"}, "the repeated responses' rules")
    f["collapses"] = (len(rows_), rules.count("repeat"), rules.count("acceptance"))
    moves = []
    for r in cells(section(rep, "### Each ratio beside the same ratio from Phases S and R")):
        moves.append(abs(float(r[2]) - float(r[4].split()[0])))
    need(len(moves) == 20, "the ratios beside Phases S and R")
    f["kept"] = max(moves)
    peaks = {r[0]: int(r[1]) for r in cells(section(rep, "### Peak memory on the card"))}
    f["peak"] = max(peaks.values())
    need(all(a.endswith("-c4") for a, v in peaks.items() if v == f["peak"]), "the peak was not with four in flight")
    capped = {}
    for r in cells(section(rep, "### Clocks and power in decode windows")):
        of = r[3].split(" of ")
        capped[r[0]] = int(of[0]) / int(of[1])
    f["cap3"] = {c: capped[arm_of(3, c)] for c in CONDITIONS}
    # the other arms at a condition, its controls among them
    f["cap_other"] = {c: max(v for a, v in capped.items()
                             if a.endswith(f"-{c[:2]}") and ("-think0-" in a) == c.endswith("-off")
                             and a != arm_of(3, c)) for c in CONDITIONS}
    need(all(f["cap3"][c] > f["cap_other"][c] for c in CONDITIONS), "depth 3 is not at the power cap most often")

    recs = SR.records(RUN)
    arms = sorted({x["arm"] for x in recs})
    need(len(arms) == 20, "other arms")
    ctx = {x["ctx"] for x in recs if x["concurrency"] == 4}
    need(len(ctx) == 1, "the arms with four in flight ran with different contexts")
    f["ctx4"], = ctx
    SR.no_crash(RUN, recs)
    need(sum(len(x["rows"]) for x in recs) == f["requests"], "the requests in the records")
    need(all(any("/4897f076/" in a for a in x["argv"]) and "UD-IQ4_XS-mtp1207" in x["argv"][x["argv"].index("-m") + 1]
             for x in recs), "an arm ran another build or file")
    need(not any(flag in x["argv"] for x in recs for flag in ("-ub", "--ubatch-size")), "an arm set -ub")
    manifest = json.loads((RUN / "sq1" / "manifest.json").read_text(encoding="utf-8"))
    need((manifest["temperature"], manifest["max_tokens"]) == (0.0, CAP), "the temperature or the cap")
    texts_: dict = {}
    requests_on: dict = {}
    none_: dict = {}
    for x in recs:
        for row in x["rows"]:
            texts_.setdefault((x["arm"], row["tag"]), set()).add(DS.text(row))
            if x["think"] is False:
                need(not row.get("reasoning_content") and row["content"].strip(),
                     "a response with thinking off holds reasoning text or no answer")
                continue
            flight = x["concurrency"]
            requests_on[flight] = requests_on.get(flight, 0) + 1
            if not row["content"].strip():
                need(row["finish_reason"] == "length" and row["predicted_n"] == CAP
                     and row["reasoning_content"].strip(), "a response without an answer stopped before the cap")
                none_[flight] = none_.get(flight, 0) + 1
    need(sorted(requests_on) == sorted(none_) == [2, 4], "the responses without an answer")
    f["no_answer"] = [(none_[n], requests_on[n]) for n in (2, 4)]
    tags = sorted({t for _, t in texts_})
    need(len(tags) == 100, "not 100 prompts")
    same = [sum(len(texts_[a, t]) == 1 for t in tags) for a in arms]
    f["same"] = (min(same), max(same))
    f["mtp_flight"] = sum(len(x["rows"]) for x in recs if x["arm"].startswith("spec-"))

    need("V" in DS.offsets_read_zeroed(), "the clock offsets did not read zero")
    env = (RUN / "env.txt").read_text(encoding="utf-8")
    need(set(re.findall(r"^power_limit_w=(\S+)$", env, re.M)) == {"420.00"}, "the power limit")
    drivers = {DS.S_RUN: None, RUN.name: None}
    kernels = {}
    for name in drivers:
        text = (ROOT / "results" / name / "env.txt").read_text(encoding="utf-8")
        drivers[name] = one(r"^name, driver_version, power\.limit \[W\]\nNVIDIA GeForce RTX 3090, ([0-9.]+),", text
                            ).group(1)
        kernels[name] = one(r"^Linux \S+ (\S+?)\+deb13-amd64 ", text).group(1)
    need(drivers[DS.S_RUN] == drivers[RUN.name], "Phase S ran another driver")
    f["driver"] = drivers[RUN.name]
    f["kernel"] = (kernels[RUN.name], kernels[DS.S_RUN])
    need(f["kernel"][0] != f["kernel"][1], "the kernel did not change")
    changes = (ROOT / "HOST_CHANGES.log").read_text(encoding="utf-8")
    boot = re.findall(rf"^(\d{{4}}-\d\d-\d\d)T\S+ rebooted into kernel {re.escape(f['kernel'][0])}\+deb13-amd64 "
                      rf"\(was {re.escape(f['kernel'][1])};", changes, re.M)
    need(len(boot) == 1, "HOST_CHANGES.log does not give the reboot into the run's kernel")
    f["rebooted"] = boot[0]
    lowered = re.findall(r"^\S+ power limit set (\d+) W -> (\d+) W .*before Phase V's load pilot", changes, re.M)
    raised = re.findall(r"^\S+ power limit set (\d+) W -> (\d+) W .*after Phase V's run", changes, re.M)
    need(len(lowered) == len(raised) == 1 and lowered[0] == raised[0][::-1] and lowered[0][1] == "420",
         "HOST_CHANGES.log does not give the limit lowered to 420 W and set back")
    f["limits"] = lowered[0]
    for d, files in ((RUN, ["env.txt", "offsets.txt", "sq1/manifest.json", "sq1.console"]),
                     (ROOT / PILOT, ["env.txt", "kernel.log", "offsets.txt", "v1/manifest.json", "v1.console"])):
        replaced = [p.relative_to(d).as_posix() for p in sorted(d.rglob("*")) if p.is_file()
                    and p.name != "HOSTNAME.txt" and "<host>" in p.read_text(encoding="utf-8", errors="replace")]
        need(replaced == files, f"the record files with the host's name replaced: {replaced}")
    nvrm = [x for x in (ROOT / PILOT / "kernel.log").read_text(encoding="utf-8").splitlines() if "NVRM" in x]
    need(len(nvrm) == 3 and all("NV_ERR_NO_MEMORY" in x for x in nvrm) and len({x.split()[0] for x in nvrm}) == 1,
         "the load pilot's NVRM lines")
    f["nvrm_at"] = clock(nvrm[0].split()[0])
    before = (ROOT / N_PILOT / "kernel.log").read_text(encoding="utf-8")
    need(before.count("NV_ERR_NO_MEMORY") == 3, "Phase N's first load pilot did not log the same")
    need("NVRM" not in (RUN / "kernel.log").read_text(encoding="utf-8"), "an NVRM line in the run")

    act = " ".join((RUN / "ACTIVITY.txt").read_text(encoding="utf-8").split())
    need("Tool calls in the window: 0." in act and "No subagent ran." in act
         and "No breach of the activity rule was found." in act and "What stopped the run: nothing." in act
         and "SSH logins: none" in act, "the activity reading's findings")

    f["env_date"] = one(r"^date: (\S+)$", env).group(1)
    f["pilot_commit"], f["commit"] = one(r"^positive control: pass \S+ pilot commit ([0-9a-f]{7})[0-9a-f]+ run "
                                         r"commit ([0-9a-f]{7})", env).groups()
    need(f"/{PILOT} pilot commit" in env, "the pilot")
    f["complete"] = (RUN / "RUN_COMPLETE").read_text(encoding="utf-8").strip()
    row = [x for x in DS.order_record()["rows"] if x["phase"] == "V"]
    need(len(row) == 1 and row[0]["run"] == RUN.name and row[0]["merged"][1] < row[0]["start"],
         "Phase V's row in the order record")
    f["merged"], f["start"] = row[0]["merged"][1], clock(row[0]["start"])

    f["window"] = window_note(VR.load(RUN))
    w = f["window"]
    need(w["runs"] == 3 and w["mtp"] and w["moved"] == 7, "the window note's counts")
    return f


def table(f: dict) -> str:
    head = ["| comparison | " + " | ".join(COLUMNS) + " |", "|---|" + "---|" * len(COLUMNS)]
    return "\n".join(head + [f"| {k} | " + " | ".join(SR.cell(f["table"][c, k]) for c in CONDITIONS) + " |"
                             for k in COMPARISONS])


def texts() -> dict[str, str]:
    f = facts()
    t = f["table"]
    d2 = {c: t[c, COMPARISONS[1]][0] for c in CONDITIONS}
    gain = {c: f"{float(d2[c]):.2f}" for c in CONDITIONS}
    off3, u_off = t["c4-off", COMPARISONS[2]][0], t["c4-off", COMPARISONS[4]]
    n_all, n_rep, n_acc = f["collapses"]
    (n2, of2), (n4, of4) = f["no_answer"]
    no_answer = f"{n2 + n4:,} of the {of2 + of4:,} requests"
    w = f["window"]
    env, done, merged = clock(f["env_date"]), clock(f["complete"]), clock(f["merged"])
    kept = f"{math.ceil(1000 * f['kept']) / 1000:.3f}"
    cap2 = (f"{100 * f['cap3']['c2']:.0f}", f"{100 * f['cap3']['c2-off']:.0f}")
    longer = [f"{x:.1f}" for x in w["longer_s"]]
    longer = f"{longer[0]} s" if longer[0] == longer[1] else f"{longer[0]} to {longer[1]} s"
    other = f"{100 * max(f['cap_other']['c2'], f['cap_other']['c2-off']):.0f}"
    cap4 = [f"{100 * f['cap3'][c]:.0f}" for c in ("c4", "c4-off")]
    other4 = [f"{100 * f['cap_other'][c]:.0f}" for c in ("c4", "c4-off")]
    out: dict[str, str] = {}

    out["PREREGISTRATION.md, the results"] = "\n\n".join([
        RESULTS + DATE,
        para(
            f"Run `results/{RUN.name}`, on `{f['commit']}`, after the load pilot `{PILOT}` on",
            f"`{f['pilot_commit']}`, an ancestor of it, which the driver's control accepted (`v_control_check.txt`).",
            f"The registration merged on GitHub at {merged} on {f['merged'][:10]}; the driver started at",
            f"{f['start']}, wrote env.txt at {env} after its preflight, and `RUN_COMPLETE` at {done} (+08:00).",
            f"Report: `analysis/v_report_{RUN.name}.md` (`analysis/v_report.py`), as first printed. The host's name",
            "is replaced by `<host>` in the record files (`HOSTNAME.txt`), and the runner's one file of all the",
            "records, over GitHub's limit for a file, is left out (`ALL_RESULTS.txt`). `analysis/v_results.py`",
            "prints this section."),
        para(
            f"**Before the run.** The power limit was set from {f['limits'][0]} to {f['limits'][1]} W before the load",
            f"pilot and back to {f['limits'][0]} W after the run (`HOST_CHANGES.log`). The host had rebooted into",
            f"kernel {f['kernel'][0]} on {f['rebooted']};",
            f"Phase S ran on {f['kernel'][1]}, with the same driver, {f['driver']}. The load pilot's kernel.log holds",
            f"three NVRM NV_ERR_NO_MEMORY lines at {f['nvrm_at']}, as Phase N's first load pilot's did. The pilot",
            "passed its checks, and the run's kernel log holds no NVRM line."),
        para(
            f"**Requests and crashes.** {f['requests']:,} of {f['requests']:,} requests counted, no arm-run was run",
            "again, no server crashed and the kernel log holds no Xid line. Both controls held, thinking on at",
            f"{f['control']['on']} and thinking off at {f['control']['off']}. No response with thinking off held",
            f"reasoning text. With thinking on, {no_answer} ran to the 2,048-token cap while still reasoning and",
            f"returned no answer: {n2} of {of2:,} at two in flight and {n4} of {of4:,} at four."),
        para(
            "**Verdicts.** The rule gives depth 2 at all four conditions. With thinking on that is the README's",
            "depth, borne out at two and at four requests in flight: depth 1 was shown more than 2 % slower than depth",
            "2, and depth 2 was shown not more than 2 % slower than depth 3; with thinking off these prompts chose",
            "depth 2 at both numbers in flight, and the choice has not been tested on others. At four in flight with",
            f"thinking off depth 3's estimate was higher, {off3} against {d2['c4-off']} times no speculation, and",
            f"depth 2 was not shown to be within 2 % of it (depth 2 over depth 3: {u_off[0]}, {u_off[1][0]} to",
            f"{u_off[1][1]}). All {f['predictions']} scored predictions were correct."),
        table(f),
        para(
            f"Family E's intervals are two-sided {f['level_e']} %; L's and U's two-sided {f['level_l']} %, whose ends",
            f"are the one-sided {f['one_sided']} % bounds. Every comparison used all 8 sub-blocks. As registered, a",
            "collapsed",
            f"response removes nothing: {n_all} collapsed, {n_rep} into repetition and {n_acc} by the acceptance rule",
            f"(from depth {RP.ACC_MIN_DEPTH}, at least {RP.PP.ACC_MIN_DRAFTED} drafted tokens with "
            f"{100 * RP.PP.ACC_COLLAPSE:.0f} % or more accepted). Leaving out the sub-blocks of the",
            f"MTP arms that held one, as Phase S did, moves no estimate by more than {kept} (described, not judged)."),
        para(
            "**The window.** `full_load_window`, the registered measure, ends the window at the first completion",
            "after the last request is sent. In three MTP arm-runs another worker finished",
            f"{w['before_ms'][0]:.1f} to {w['before_ms'][1]:.1f} ms before that send, after the last prompt had been",
            f"taken from the queue, so the window ran {longer} longer with one worker idle, and those arm-runs' rates",
            f"are {100 * w['lower'][0]:.2f} to",
            f"{100 * w['lower'][1]:.2f} % lower than they would be with the window ended at that earlier completion.",
            "Ending it there instead moves seven of the twenty ratios in the fourth decimal, by at most",
            f"{w['most']:.4f}, and the ends of their intervals by at most {w['ends']:.4f}; it changes no verdict,",
            "decision or prediction score."),
        para(
            "**Activity.** `ACTIVITY.txt` records no tool call in the run's measured window, no subagent and no SSH",
            "login. It found no breach of the activity rule."),
    ])

    out["docs/phases/v.md, the Phase V section"] = "\n\n".join([
        HEADING,
        para(
            "Phase S made no decision with two or four requests in flight: MTP arms repeated themselves in some",
            "sub-blocks, and with those left out too few remained. No phase had run thinking off with more than one",
            "request in flight. Phase V ran no speculation and depths 1, 2 and 3 with two and with four requests in",
            "flight, thinking on and off, on 100 prompts no run had used, chosen by Phase H's rule from the same",
            "three sources. It kept every sub-block, a rule changed after Phase S's data had been read. It used the",
            "new file, with Qwen's MTP layer of 2026-12-07, on upstream llama.cpp 4897f0762, at stock clocks and",
            "420 W, with temperature 0 and responses of up to 2,048 tokens."),
        table(f),
        para(
            f"Intervals are {f['level_e']} % against no speculation and {f['level_l']} % between depths, each over 8",
            "sub-blocks. The rates are the whole server's while it was full; in three arm-runs the window ran on for",
            f"{longer} with one worker idle, which changes no verdict."),
        para(
            "The rule, fixed before the run, takes the smallest depth shown more than 1 % faster than no",
            "speculation and not shown more",
            "than 2 % slower than the next such depth. It gives depth 2 at all four conditions. With thinking on that",
            "bears out the setting at two and at four in flight: depth 1 was shown more than 2 % slower than depth 2, and depth 2 was shown not more",
            "than 2 % slower than depth 3; with thinking off these prompts chose depth 2 at both, and the choice has",
            "not been tested on other prompts. At four in flight with thinking off depth 3's estimate was higher,",
            f"{off3} against {d2['c4-off']} times no speculation, and depth 2 was not shown to stay within 2 % of it",
            f"({u_off[1][0]} to {u_off[1][1]} of depth 3's rate)."),
        para(
            f"{n_all} responses collapsed: {n_rep} fell into repetition and {n_acc} met the acceptance rule, which",
            f"applies from depth {RP.ACC_MIN_DEPTH}: at least {RP.PP.ACC_MIN_DRAFTED} drafted tokens with "
            f"{100 * RP.PP.ACC_COLLAPSE:.0f} % or more accepted.",
            "Their sub-blocks are kept, as registered. Leaving out those",
            f"of the MTP arms, as Phase S did, moves no estimate by more than {kept}."),
        para(
            f"At two in flight, depth 3's decode samples had the card's software power cap set {cap2[0]} % of the time",
            f"with thinking on and {cap2[1]} % with it off, against at most {other} % for the other arms there; at",
            f"four in flight, {cap4[0]} % and {cap4[1]} %, against at most {other4[0]} % and {other4[1]} %. The",
            "flag does not measure what the cap costs, and no other power limit was run."),
        para(
            f"All {f['requests']:,} requests counted and none crashed. With thinking on, {no_answer} ran to the",
            "2,048-token cap while still reasoning and returned no answer. An arm gave a prompt the same text in",
            f"every sub-block at only {f['same'][0]} to {f['same'][1]} of 100 prompts. The rates therefore compare",
            f"different text. The card held at most {f['peak']:,} MiB, with four in flight and a context of "
            f"{int(f['ctx4']):,}."),
        para(
            "This phase changes no setting by itself. Its figures are for temperature 0, prompts chosen by Phase H's rule and responses",
            "of up to 2,048 tokens. Depths above 3, the older MTP layer, long prompts, other numbers in flight and",
            "other sampling were not run."),
        para(
            f"[Verdicts and caveats](PREREGISTRATION.md#phase-v-results-{DATE}),",
            f"[report](analysis/v_report_{RUN.name}.md), [raw data](results/{RUN.name}),",
            f"[load pilot]({PILOT})."),
    ])

    out["docs/findings.md, what it found, Phase V"] = para(
        "**With two and four requests in flight, depth 2 held with thinking on and was chosen with it off.** On 100",
        f"prompts no run had used, with the server full, it ran {gain['c2']} and {gain['c4']} times as fast as no",
        "speculation at two and four requests in flight with thinking on, where it was borne out, and",
        f"{gain['c2-off']} and {gain['c4-off']} times with it off, where these prompts chose it, a choice not tested on",
        f"others. At four in flight with thinking off depth 3's estimate was higher, {float(off3):.2f} against",
        f"{gain['c4-off']}, and depth 2 was not shown to be within 2 % of it. Unlike Phase S, this phase left",
        "nothing out for responses that repeated themselves, a rule changed after Phase S's data had been read.",
        f"[V]({ANCHOR})", initial="- ", indent="  ")
    out["docs/phases/README.md, the row of phases, Phase V"] = (
        f"| [V]({ANCHOR}) | Does depth 2 hold with two and four requests in flight, with thinking on and off? | With "
        f"thinking on, yes: {gain['c2']} and {gain['c4']} times no speculation at two and four. With thinking off these "
        f"prompts chose depth 2, not tested on others: {gain['c2-off']} and {gain['c4-off']}. |")
    out["docs/xid_findings.md, Phase V"] = para(
        "Phase V, at stock clocks and the default `-ub`, on upstream 4897f0762 with its own 100 prompts, had no",
        f"crash in its run ({f['requests']:,} requests, {f['mtp_flight']:,} of them with MTP and two or four in",
        f"flight), and its kernel log holds no Xid line (PREREGISTRATION.md, \"Phase V results, {DATE}\").")
    return LY.place(out)


def main(argv: list[str]) -> int:
    if argv:
        print(__doc__, file=sys.stderr)
        return 2
    for name, text in texts().items():
        print(f"<!-- {name} -->\n{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
