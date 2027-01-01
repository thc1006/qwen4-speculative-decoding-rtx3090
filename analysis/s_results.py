"""Phase S's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase S results" subsection and Phase S's
parts of the documents (its page, its row in the table of phases and its item in
"What it found"), from the run's committed report
(analysis/s_report_<run>.md, analysis/s_report.py's), its records and its
ACTIVITY.txt, and what the first run's records say of why it was not judged.
Every figure comes from them; where a sentence's shape assumes a direction or a
verdict, the script checks the figures against it and stops when they do not
fit.

tests/test_s_results.py holds each committed text to this output byte for byte.

    python3 analysis/s_results.py
"""
from __future__ import annotations

import datetime
import functools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import disclosures as DS  # noqa: E402
from k_results import para  # noqa: E402
from r_results import cells, clock, one, section  # noqa: E402
import layout as LY
import p_predictions as PP  # noqa: E402

need = DS.need
RUN = ROOT / "results" / DS.S_RUN
FIRST = ROOT / "results" / DS.RUN_OF["S"]
PILOT = "results/pilot/sload_20261228_093137"
REPORT = ROOT / "analysis" / f"s_report_{RUN.name}.md"
DATE = "2026-12-29"
RESULTS = "### Phase S results, "
README_HEADING = "# S: the draft depth on 100 prompts not used to choose it"
ANCHOR = "#s-the-draft-depth-on-100-prompts-not-used-to-choose-it"
CONDITIONS = ("on", "off", "c2", "c4")
HEADS = {"on": "### Thinking on, one request at a time", "off": "### Thinking off, one request at a time",
         "c2": "### Thinking on, two requests in flight", "c4": "### Thinking on, four requests in flight"}
ARM = "spec-mtpe-n%d-u4897f07-mtp1207"
BASE = "baseline-u4897f07-mtp1207"
SUFFIX = {"on": "", "off": "-think0", "c2": "-c2", "c4": "-c4"}
COMPARISONS = tuple(f"depth {n} over no speculation" for n in (1, 2, 3)) \
    + ("depth 1 over depth 2", "depth 2 over depth 3")
FASTER, SLOWER = "faster, by more than 1 %", "depth 1 is shown more than 2 % slower than depth 2"
WITHIN = "depth 2 is shown not more than 2 % slower than depth 3 (described, not judged)"
NOT_WITHIN = "depth 2 is not shown more than 2 % slower than depth 3"
CAP = 2048


def family(report: str, head: str) -> dict:
    """A family's table: (condition, comparison) -> ratio, its ends (None where unavailable), the figures with the
    removed sub-blocks kept in, the verdict and what the figures are over."""
    out = {}
    for cond, comparison, ratio, interval, over, _df, kept, verdict in cells(section(report, head)):
        ends = None if interval == "unavailable" else tuple(interval.split(" to "))
        out[cond, comparison] = (ratio, ends, kept, verdict, over)
    return out


def judged(v: tuple) -> bool:
    return not v[3].startswith("not judged")


def cell(v: tuple) -> str:
    return f"{v[0]} ({v[1][0]} to {v[1][1]})" if judged(v) else "not judged"


def records(run: Path) -> list:
    return [x for _, _, x in DS.run_records(run.name)]


def no_crash(run: Path, recs: list) -> None:
    need(not any(x.get("crashed") or x.get("left_for_retry") or x.get("unanswered") for x in recs)
         and "Xid" not in (run / "kernel.log").read_text(encoding="utf-8"), f"a crash or an Xid line in {run.name}")


@functools.lru_cache(maxsize=None)
def facts() -> dict:
    rep = REPORT.read_text(encoding="utf-8")
    f: dict = {}
    counted = one(rf"^# Phase S, {RUN.name}: (\d+) of (\d+) requests counted$", rep).groups()
    need(counted == ("9600", "9600"), "not every request counted")
    f["requests"] = int(counted[0])
    need("- computed: no reason under \"No verdicts\" holds" in section(rep, "## Verdicts"), "no verdicts")
    arm_runs = section(rep, "## Arm-runs")
    need("(a retried arm-run is compared within its own sub-block):\n- none" in arm_runs
         and "Arm-runs with none counted after both retry rounds: 0" in arm_runs, "a retry")
    f["left_out"] = {c: int(one(rf"^- prompts left out of the comparisons of thinking {c}, one request at a time: "
                                r"(\d+)$", rep).group(1)) for c in ("on", "off")}
    negative = one(r"^- holds: (\d+) of (\d+) judged pairs of arm and prompt differ", rep).groups()
    need(negative == ("0", "800"), "the known negative")
    f["negative"] = int(negative[1])
    crash = section(rep, "### Crashes by arm, class")
    need("- no crash recorded" in crash and "- 0 lines" in section(rep, "### Every Xid line of kernel.log"),
         "a crash or an Xid line")
    need(f"- {FIRST.name}: fails the crash rule: no arm; reasons for no verdicts: 1, the first: the run has "
         "STOPPED.txt" in rep, "the report does not give the first run as stopped")

    e = family(rep, "### Family E")
    lo_ = family(rep, "### Family L")
    up = family(rep, "### Family U")
    need(len(e) == 12 and len(lo_) == len(up) == 4, "the families' rows")
    f["table"] = {(c, k): v for t in (e, lo_, up) for (c, k), v in t.items()}
    need(set(f["table"]) == {(c, k) for c in CONDITIONS for k in COMPARISONS}, "the families' comparisons")
    f["level_e"] = one(r"^### Family E: .*?, ([0-9.]+) % two-sided", rep).group(1)
    f["level_l"] = one(r"^### Family L: .*?two-sided ([0-9.]+) % interval", rep).group(1)

    # one request at a time: depth 2, thinking on and off
    for c in ("on", "off"):
        part = section(rep, HEADS[c])
        need("- the rule gives depth 2\n" in part and "- failing the crash rule: none" in part,
             f"the rule does not give depth 2 at {c}")
        within = one(r"^- the README's depth 2 is borne out here, and depth 2 was (shown|not shown) not more than "
                     r"2 % slower than depth 3$", part).group(1)
        need(within == ("shown" if c == "on" else "not shown"), f"depth 2 against depth 3 at {c}")
        need(all(e[c, k][3] == FASTER for k in COMPARISONS[:3]) and lo_[c, COMPARISONS[3]][3] == SLOWER
             and up[c, COMPARISONS[4]][3] == (WITHIN if c == "on" else NOT_WITHIN), f"the verdicts at {c}")
    n2, n3 = e["off", COMPARISONS[1]], e["off", COMPARISONS[2]]
    u = up["off", COMPARISONS[4]]
    need(float(n3[0]) > float(n2[0]) and float(u[0]) < 1 and float(u[1][0]) < 0.98,
         "depth 3's estimate with thinking off is not the higher one")

    # in flight: no decision
    for c in ("c2", "c4"):
        need("\n- no decision: the README keeps its setting and says the new prompts did not decide it here ("
             in section(rep, HEADS[c]) and not all(judged(f["table"][c, k]) for k in COMPARISONS),
             f"a decision at {c}")
    f["kept"] = {}
    for k in COMPARISONS[3:]:
        f["kept"][k] = []
        for c in ("c2", "c4"):
            f["kept"][k].append(one(r"^([0-9.]+) \(", f["table"][c, k][2]).group(1))
    rows_ = [r for r in cells(section(rep, "### Every collapse in a counted arm-run's responses"))
             if r[0] in ("c2", "c4")]
    hit = [r for r in rows_ if r[6] == "counted"]
    base = [r for r in rows_ if r[1].startswith("baseline")]
    need(all(r[1].startswith("spec-") and r[4] == "repeat" for r in hit) and base
         and all(r[6] == "listed" and r[4] == "repeat" for r in base), "the collapses in flight")
    prompts = {r[3] for r in hit}
    f["collapses"] = (len(hit), len(prompts), len(prompts & {r[3] for r in base}), len(base))
    used = {int(one(r"^(\d) sub-blocks", f["table"][c, k][4]).group(1))
            for c in ("c2", "c4") for k in COMPARISONS if judged(f["table"][c, k])}
    need(used == {4}, "not every comparison judged in flight used 4 of its 8 sub-blocks")
    need(f["collapses"][2] > 0, "the arm without speculation repeated none of those prompts")

    predictions = [x for x in section(rep, "## Predictions").splitlines() if x.startswith("- ")]
    right = [x for x in predictions if re.search(r": correct \(", x)]
    unscored = [x for x in predictions if ": not scored: " in x]
    need(all(x in right or x in unscored or x.endswith(": not predicted") for x in predictions)
         and all("sub-blocks counted for both arms, fewer than 4" in x for x in unscored), "a prediction failed")
    f["predictions"] = (len(right), len(unscored))

    same = [int(r[2]) for r in cells(section(rep, "### At two and four in flight: the share of prompts"))]
    need(len(same) == 8, "the arms in flight")
    f["same"] = (min(same), max(same))
    peaks = {r[0]: int(r[1]) for r in cells(section(rep, "### Peak memory on the card"))}
    f["peak"] = max(peaks.values())
    need(all(a.endswith("-c4") for a, v in peaks.items() if v == f["peak"]), "the peak was not with four in flight")

    # from the records: text, the prompts left out, the responses at the cap
    recs = records(RUN)
    need({x["arm"] for x in recs} == {a + s for s in SUFFIX.values() for a in (BASE, *(ARM % n for n in (1, 2, 3)))},
         "other arms")
    no_crash(RUN, recs)
    texts_: dict = {}
    shortest: dict = {}
    for x in recs:
        for row in x["rows"]:
            texts_.setdefault((x["arm"], row["tag"]), set()).add(DS.text(row))
            key = (x["arm"], row["tag"])
            shortest[key] = min(row["predicted_n"], shortest.get(key, row["predicted_n"]))
    tags = sorted({t for _, t in texts_})
    need(len(tags) == 100, "not 100 prompts")
    requests = section(rep, "## Requests")
    parts = re.split(r"^- prompts left out of the comparisons of ", requests, flags=re.M)[1:]
    need(len(parts) == 2, "the prompts left out")
    for c, part in zip(("on", "off"), parts):
        left = re.findall(r"^  - (\S+): ", part, re.M)
        need(len(left) == f["left_out"][c]
             and all(min(shortest[a + SUFFIX[c], t] for a in (BASE, *(ARM % n for n in (1, 2, 3)))) < 32
                     for t in left), f"why prompts were left out at {c}")
    f["same_base"] = {}
    for c in ("on", "off"):
        arms = [a + SUFFIX[c] for a in (BASE, *(ARM % n for n in (1, 2, 3)))]
        need(all(len(texts_[a, t]) == 1 for a in arms for t in tags), "an arm did not repeat its own text")
        got = [sum(texts_[a, t] == texts_[arms[0], t] for t in tags) for a in arms[1:]]
        f["same_base"][c] = (min(got), max(got))
    requests_on: dict = {}
    none_: dict = {}
    for x in recs:
        flight = x.get("concurrency") or 1
        for row in x["rows"]:
            empty = not row["content"].strip()
            if x["arm"].endswith("-think0"):
                need(not empty, "a response with thinking off has no answer")
                continue
            requests_on[flight] = requests_on.get(flight, 0) + 1
            if empty:
                need(row["finish_reason"] == "length" and row["predicted_n"] == CAP
                     and row["reasoning_content"].strip(), "a response without an answer stopped before the cap")
                none_[flight] = none_.get(flight, 0) + 1
    need(sorted(requests_on) == sorted(none_) == [1, 2, 4], "the responses without an answer")
    f["no_answer"] = [(none_[n], requests_on[n]) for n in (1, 2, 4)]
    need(not any(flag in x["argv"] for x in recs for flag in ("-ub", "--ubatch-size")), "an arm set -ub")
    need(all(any("/4897f076/" in a for a in x["argv"]) and "UD-IQ4_XS-mtp1207" in x["argv"][x["argv"].index("-m") + 1]
             for x in recs), "an arm ran another build or file")
    manifest = json.loads((RUN / "sq1" / "manifest.json").read_text(encoding="utf-8"))
    need((manifest["temperature"], manifest["max_tokens"]) == (0.0, CAP), "the temperature or the cap")
    f["mtp_flight"] = sum(len(x["rows"]) for x in recs
                          if x["arm"].startswith("spec-") and x["arm"].endswith(("-c2", "-c4")))

    # the first run: completed, stopped by the activity rule, without a crash
    first = records(FIRST)
    no_crash(FIRST, first)
    need(sum(len(x["rows"]) for x in first) == f["requests"]
         and sum(len(x["rows"]) for x in first if x["arm"].startswith("spec-") and x["arm"].endswith(("-c2", "-c4")))
         == f["mtp_flight"], "the first run's requests")
    stopped = " ".join((FIRST / "STOPPED.txt").read_text(encoding="utf-8").split())
    broke = " ".join((FIRST / "ACTIVITY.txt").read_text(encoding="utf-8").split())
    need("The activity rule was broken" in stopped and "The rule was broken." in broke, "why the first run stopped")
    f["read_at"] = one(r"- (\d\d:\d\d:\d\d), a read of the output file of the session's own background task",
                       broke).group(1)
    f["first_done"] = (FIRST / "RUN_COMPLETE").read_text(encoding="utf-8").strip()

    env = (RUN / "env.txt").read_text(encoding="utf-8")
    need(set(re.findall(r"^power_limit_w=(\S+)$", env, re.M)) == {"420.00"}, "the power limit")
    need("S" in DS.offsets_read_zeroed(), "the clock offsets did not read zero")
    replaced = [p.relative_to(RUN).as_posix() for p in sorted(RUN.rglob("*")) if p.is_file() and p.name != "HOSTNAME.txt"
                and "<host>" in p.read_text(encoding="utf-8", errors="replace")]
    need(replaced == ["env.txt", "offsets.txt", "sq1/manifest.json", "sq1.console"],
         f"the record files with the host's name replaced: {replaced}")
    reg = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    need("Phase R's paragraphs of those names apply, with `analysis/s_report.py`" in reg
         and "There is one rerun in all." in reg, "the rerun the registration allows")
    f["env_date"] = one(r"^date: (\S+)$", env).group(1)
    f["pilot_commit"], f["commit"] = one(r"^positive control: pass \S+ pilot commit ([0-9a-f]{7})[0-9a-f]+ run "
                                         r"commit ([0-9a-f]{7})", env).groups()
    need(f"/{PILOT} pilot commit" in env, "the pilot")
    f["first_commit"] = one(r"^git: ([0-9a-f]{7})", (FIRST / "env.txt").read_text(encoding="utf-8")).group(1)
    f["complete"] = (RUN / "RUN_COMPLETE").read_text(encoding="utf-8").strip()
    row = [x for x in DS.order_record()["rows"] if x["phase"] == "S"]
    need(len(row) == 1 and row[0]["run"] == FIRST.name, "Phase S's row in the order record")
    f["merged"], f["first_start"] = row[0]["merged"][1], row[0]["start"]
    f["start"] = datetime.datetime.strptime(RUN.name[3:], "%Y%m%d_%H%M%S").strftime("%H:%M:%S")

    act = " ".join((RUN / "ACTIVITY.txt").read_text(encoding="utf-8").split())
    need("Tool calls in the window: 0." in act and "No subagent ran." in act
         and "No breach of the activity rule was found." in act and "What stopped the run: nothing." in act,
         "the activity reading's findings")
    f["ssh"] = one(r"SSH logins: (\d+), both the operator's own account, by public key, from one source: "
                   r"(\d\d:\d\d):\d\d to \d\d:\d\d:\d\d and (\d\d:\d\d):\d\d to", act).groups()
    return f


def table(f: dict) -> str:
    head = ["| comparison | thinking on, one at a time | thinking off, one at a time | two in flight | "
            "four in flight |", "|---|---|---|---|---|"]
    return "\n".join(head + [f"| {k} | " + " | ".join(cell(f["table"][c, k]) for c in CONDITIONS) + " |"
                             for k in COMPARISONS])


def texts() -> dict[str, str]:
    f = facts()
    t = f["table"]
    on2, off2 = t["on", COMPARISONS[1]][0], t["off", COMPARISONS[1]][0]
    off3, u_off = t["off", COMPARISONS[2]][0], t["off", COMPARISONS[4]]
    (l2, l4), (u2, u4) = f["kept"][COMPARISONS[3]], f["kept"][COMPARISONS[4]]
    hits, prompts, shared, listed_ = f["collapses"]
    (n1, of1), (n2, of2), (n4, of4) = f["no_answer"]
    no_answer = f"{n1 + n2 + n4:,} of the {of1 + of2 + of4:,} requests"
    right, unscored = f["predictions"]
    env, done, merged = clock(f["env_date"]), clock(f["complete"]), clock(f["merged"])
    out: dict[str, str] = {}

    out["PREREGISTRATION.md, the results"] = "\n\n".join([
        RESULTS + DATE,
        para(
            f"Run `results/{RUN.name}`, on `{f['commit']}`, after the load pilot `{PILOT}` on",
            f"`{f['pilot_commit']}`, an ancestor of it, which the driver's control accepted (`s_control_check.txt`).",
            f"The registration merged on GitHub at {merged} on {f['merged'][:10]}; this run's driver started at",
            f"{f['start']} on {DATE}, wrote env.txt at {env} after its preflight, and `RUN_COMPLETE` at {done}",
            f"(+08:00). Report: `analysis/s_report_{RUN.name}.md` (`analysis/s_report.py`), as first printed. The",
            "host's name is replaced by `<host>` in four record files (`HOSTNAME.txt`), and the runner's one file of",
            "all the records, over GitHub's limit for a file, is left out (`ALL_RESULTS.txt`)."),
        para(
            f"**The first run**, `results/{FIRST.name}`, on `{f['first_commit']}`, ran from "
            f"{clock(f['first_start'])} on {f['first_start'][:10]}",
            f"to `RUN_COMPLETE` at {clock(f['first_done'])} on {f['first_done'][:10]}. At {f['read_at']}, inside its "
            "measured window,",
            "the session that had started it read the output file of its own background task (`ACTIVITY.txt`), so it",
            "gets no verdicts (`STOPPED.txt`) and none of its rates is scored. The run above is the phase's one "
            "rerun."),
        para(
            f"**Requests and crashes.** {f['requests']:,} of {f['requests']:,} requests counted, no arm-run was run",
            "again, no server crashed and the kernel log holds no Xid line; the first run had no crash either. The",
            f"known negative held: 0 of {f['negative']} judged pairs of arm and prompt differ between sub-blocks with "
            "one",
            f"request in flight. With thinking on, {no_answer} ran to the 2,048-token cap while still reasoning and",
            f"returned no answer: {n1} of {of1:,} at one request in flight, {n2} of {of2:,} at two and {n4} of "
            f"{of4:,} at four."),
        para(
            "**Verdicts.** With one request in flight, thinking on and off, the rule gives depth 2, and the README's",
            "depth 2 is borne out: with thinking on, depth 2 was shown not more than 2 % slower than depth 3; with",
            "thinking off it was not. With two and four requests in flight there is no decision, since at each a",
            "comparison the rule needs kept fewer than 4 of its 8 sub-blocks. All "
            f"{right} predictions that could be scored",
            f"were correct; {unscored} could not be, their comparisons not judged."),
        table(f),
        para(
            f"Family E's intervals are two-sided {f['level_e']} %; L's and U's two-sided {f['level_l']} %, whose ends",
            "are the one-sided 98.75 % bounds. With one request in flight they are over "
            f"{100 - f['left_out']['on']} prompts with thinking on",
            f"and {100 - f['left_out']['off']} with it off, {f['left_out']['on']} and {f['left_out']['off']} left out. "
            "Each comparison judged in flight used 4 of its 8 sub-blocks, the fewest",
            f"the rule allows. In flight, {hits} counted collapses, on {prompts} prompts, removed sub-blocks,",
            f"and the arm without speculation collapsed on {shared} of those prompts too ({listed_} collapses, listed).",
            f"With the removed sub-blocks kept in (described, not judged), depth 1 over depth 2 is {l2} and {l4}, and",
            f"depth 2 over depth 3 {u2} and {u4}, at two and four in flight. Numbers in flight other than one, two and",
            "four, and thinking off with more than one request in flight, were not measured. No setting changes."),
        para(
            "**Activity.** `ACTIVITY.txt` records no tool call in the run's measured window, no subagent, and",
            f"{f['ssh'][0]} SSH logins of the operator's account, at {f['ssh'][1]} and {f['ssh'][2]}. It found no "
            "breach of the activity rule."),
    ])

    out["docs/phases/s.md, the Phase S section"] = "\n\n".join([
        README_HEADING,
        para(
            "Draft depth 2 was chosen and then measured on Phase H's 100 prompts, which Phases H, M, I, K, N, P, Q",
            "and R all ran, so none of those runs can say whether it holds on other prompts. Phase S ran no",
            "speculation and depths 1, 2 and 3 on 100 others, chosen by Phase H's rule from the same three sources,",
            "under four conditions: thinking on and thinking off with one request at a time, and thinking on with two",
            "and with four in flight. It used the new file on upstream llama.cpp 4897f0762, at stock clocks and",
            "420 W, with temperature 0 and responses of up to 2,048 tokens."),
        table(f),
        para(
            f"Intervals are {f['level_e']} % against no speculation and {f['level_l']} % between depths. With one",
            f"request at a time they are over prompts, {100 - f['left_out']['on']} with thinking on and "
            f"{100 - f['left_out']['off']} with it off: prompts",
            "with a response under 32 tokens are left out, as registered. In flight they are over sub-blocks. A",
            "collapse in an MTP arm removes its sub-block from that arm's comparisons, and a comparison with fewer",
            "than 4 of its 8 sub-blocks left is not judged; each comparison judged in flight had exactly 4. A collapse",
            "is a response that fell into repetition or, from depth 2, one of at least "
            f"{PP.ACC_MIN_DRAFTED} drafted tokens with {PP.ACC_COLLAPSE * 100:.0f} % or more",
            "accepted; every collapse counted here was a repetition."),
        para(
            "With one request at a time depth 2 holds on these prompts, with thinking on and off. Depth 1 was shown",
            "more than 2 % slower than depth 2. Against depth 3 the test asks whether depth 2 is more than 2 % slower,",
            "and in neither case did it show that. With thinking on the result goes further: the whole interval lies",
            "above 0.98, so depth 2 was shown to lose no more than 2 % to depth 3. With thinking off it was not: the",
            f"interval reaches down to {u_off[1][0]}, and depth 3's estimate was higher, {off3} against {off2} times no",
            f"speculation, with depth 2 at {u_off[0]} of depth 3's rate ({u_off[1][0]} to {u_off[1][1]})."),
        para(
            "With two and four requests in flight the phase reaches no decision, and the setting stays at depth 2,",
            "Phase R's.",
            f"{hits} collapses in the MTP arms, on {prompts} prompts, removed sub-blocks. The arm without speculation",
            f"fell into repetition on {shared} of those prompts as well ({listed_} times, listed and not counted). With",
            f"the removed sub-blocks kept in, described and not judged, depth 1 ran at {l2} and {l4} of depth 2's",
            f"rate with two and four in flight, and depth 2 at {u2} and {u4} of depth 3's."),
        para(
            f"All {f['requests']:,} requests counted and none crashed. With one request at a time each arm gave each",
            "prompt the same text in every sub-block, but an MTP arm gave the same text as no speculation at only",
            f"{f['same_base']['on'][0]} to {f['same_base']['on'][1]} of the 100 prompts with thinking on and "
            f"{f['same_base']['off'][0]} to {f['same_base']['off'][1]} with it off. With two and four in flight an",
            f"arm gave a prompt the same text in every sub-block at only {f['same'][0]} to {f['same'][1]} of 100. The "
            "rates therefore compare different text."),
        para(
            f"With thinking on, {no_answer} ran to the 2,048-token cap while still reasoning and returned no answer:",
            f"{n1} of {of1:,} with one request at a time, {n2} of {of2:,} with two in flight and {n4} of {of4:,} with",
            f"four. The card held at most {f['peak']:,} MiB, with four in flight and a context of 65,536."),
        para(
            "The phase ran twice. While the first run was being measured, a file other than the log of its launch",
            "script was read, which the activity rule does not allow, so that run gets no verdicts and none of its",
            "rates is used. The run reported here is the one rerun the registration allows, with the same seed."),
        para(
            "No setting changes. These figures are for temperature 0 and prompts chosen by Phase H's rule. Depths",
            "above 3, the older MTP layer, long prompts, other numbers in flight, and thinking off with more than one",
            "request in flight were not run.",
            "[Phase V](#v-the-draft-depth-with-two-and-four-requests-in-flight) later ran two and four requests in",
            "flight, with thinking on and off, on other prompts."),
        para(
            f"[Verdicts and caveats](PREREGISTRATION.md#phase-s-results-{DATE}),",
            f"[report](analysis/s_report_{RUN.name}.md), [raw data](results/{RUN.name}), [the first",
            f"run](results/{FIRST.name}), [load pilot]({PILOT})."),
    ])

    out["docs/findings.md, what it found, Phase S"] = para(
        "**Depth 2 held on 100 prompts not used to choose it, one request at a time.** At temperature 0 and stock",
        f"clocks it ran {float(on2):.2f} times as fast as no speculation with thinking on and {float(off2):.2f} with it",
        "off, and depth 1 was shown more than 2 % slower than it. It was shown not more than 2 % slower than depth 3",
        "with thinking on, not with it off. With two and four requests in flight these prompts did not decide the",
        f"depth: responses that fell into repetition removed too many sub-blocks to judge it. [S]({ANCHOR})", initial="- ", indent="  ")

    out["docs/phases/README.md, the row of phases, Phase S"] = (
        f"| [S]({ANCHOR}) | Does depth 2 hold on 100 prompts not used to choose it? | With one request at a time, "
        f"yes: {float(on2):.2f} times no speculation with thinking on, {float(off2):.2f} with it off. With two and "
        "four in flight, not decided. |")
    out["docs/xid_findings.md, Phase S"] = para(
        "Phase S, at stock clocks and the default `-ub`, on upstream 4897f0762 with 100 prompts other than Phase",
        f"H's, had no crash in either of its runs ({f['requests']:,} requests each, {f['mtp_flight']:,} of each with "
        "MTP and two or four in",
        f"flight), and neither kernel log holds an Xid line (PREREGISTRATION.md, \"Phase S results, {DATE}\").")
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
