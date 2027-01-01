"""Phase R's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase R results" subsection and Phase R's
parts of the documents (its page, its row in the table of phases and its item in
"What it found"), from the run's committed report
(analysis/r_report_<run>.md, analysis/r_report.py's), its records, its
n_grade.json and its ACTIVITY.txt. Every figure comes from them; where a
sentence's shape assumes a direction or a verdict, the script checks the
figures against it and stops when they do not fit.

tests/test_r_results.py holds each committed text to this output byte for byte.

    python3 analysis/r_results.py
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
import layout as LY

need = DS.need
RUN = ROOT / "results" / "r1_20261227_091754"
PILOT = "results/pilot/rload_20261227_065029"
REPORT = ROOT / "analysis" / f"r_report_{RUN.name}.md"
DATE = "2026-12-27"
RESULTS = "### Phase R results, "
README_HEADING = "# R: thinking off, and two and four requests in flight, at stock clocks"
ANCHOR = "#r-thinking-off-and-two-and-four-requests-in-flight-at-stock-clocks"
CONDITIONS = ("off", "c2", "c4")
D2 = "new file, depth 2"
ARMS = ("baseline-u4897f07-mtp1207", "spec-mtpe-n1-u4897f07", "spec-mtpe-n1-u4897f07-mtp1207",
        "spec-mtpe-n2-u4897f07-mtp1207")
OLD1, NEW1 = "old file, depth 1", "new file, depth 1"


def one(pattern: str, text: str) -> re.Match:
    found = list(re.finditer(pattern, text, re.M))
    need(len(found) == 1, f"{len(found)} matches, not one, of {pattern!r}")
    return found[0]


def section(text: str, head: str) -> str:
    """The lines under the one heading that begins with `head`, up to the next heading."""
    start = one(rf"^{re.escape(head)}.*$", text).end()
    end = re.compile(r"^#{2,3} ", re.M).search(text, start)
    return text[start:end.start() if end else len(text)]


def cells(text: str) -> list[list[str]]:
    """A table's body rows."""
    rows_ = [[c.strip() for c in x.strip("|").split("|")] for x in text.splitlines() if x.startswith("| ")]
    need(len(rows_) > 1, "no table")
    return rows_[1:]


def family(report: str, head: str) -> dict:
    """A family's table: (condition, comparison) -> ratio, ends, the figures with the removed sub-blocks kept in,
    the verdict, and what the figures are over."""
    out = {}
    for cond, comparison, ratio, interval, over, _df, kept, verdict in cells(section(report, head)):
        low, high = interval.split(" to ")
        out[cond, comparison] = (ratio, low, high, kept, verdict, over)
    return out


def default_ubatch(records: list) -> None:
    """docs/xid_findings.md says the run used the default `-ub`."""
    need(not any(flag in x["argv"] for x in records for flag in ("-ub", "--ubatch-size")), "an arm set -ub")


@functools.lru_cache(maxsize=None)
def facts() -> dict:
    rep = REPORT.read_text(encoding="utf-8")
    f: dict = {}
    counted = one(rf"^# Phase R, {RUN.name}: (\d+) of (\d+) requests counted$", rep).groups()
    need(counted == ("9600", "9600"), "not every request counted")
    f["requests"] = int(counted[0])
    need("- computed: no reason under \"No verdicts\" holds" in section(rep, "## Verdicts"), "no verdicts")
    arm_runs = section(rep, "## Arm-runs")
    need("(a retried arm-run is compared within its own sub-block):\n- none" in arm_runs
         and "Arm-runs with none counted after both retry rounds: 0" in arm_runs, "a retry")
    f["left_out"] = int(one(r"^- prompts left out of every thinking-off comparison: (\d+)$", rep).group(1))
    negative = one(r"^- holds: (\d+) of (\d+) judged pairs of arm and prompt differ", rep).groups()
    need(negative == ("0", "400"), "the known negative")
    crash = section(rep, "### Crashes by arm, class")
    need("- no crash recorded" in crash and "- 0 lines" in section(rep, "### Every Xid line of kernel.log"),
         "a crash or an Xid line")

    e = family(rep, "### Family E")
    c = family(rep, "### Family C")
    d = family(rep, "### Family D")
    w = family(rep, "### Family W")
    need(len(e) == 9 and len(c) == len(d) == len(w) == 3, "the families' rows")
    need(all(v[4] == "faster, by more than 1 %" for v in e.values()), "an E verdict")
    need(all(v[4] == "shown more than 2 % slower" for v in list(c.values()) + list(d.values())), "a C or D verdict")
    need(all(v[4] == "shown no more than 2 % slower; not read by the decision" for v in w.values()), "a W verdict")
    # where counted collapses removed sub-blocks, the figures with them kept in give the same verdicts
    in_flight = []
    for t, holds in ((e, lambda lo, hi: lo > 1.01), (c, lambda lo, hi: hi < 0.98), (d, lambda lo, hi: hi < 0.98),
                     (w, lambda lo, hi: lo > 0.98)):
        for (cond, _), v in t.items():
            if cond == "off":
                need(v[5] == "92 prompts (8 left out, 0 short)", "not 92 prompts with thinking off")
                continue
            in_flight.append(int(one(r"^(\d) sub-blocks", v[5]).group(1)))
            if v[3][0].isdigit():
                kept = one(r"^([0-9.]+) \(([0-9.]+) to ([0-9.]+)\)$", v[3])
                need(abs(float(kept.group(1)) - float(v[0])) < 0.003 and holds(float(kept.group(2)),
                                                                              float(kept.group(3))),
                     "a figure or a verdict moves with the removed sub-blocks")
    f["short"] = (sum(n < 8 for n in in_flight), len(in_flight), min(in_flight), max(n for n in in_flight if n < 8))
    f["e"], f["c"], f["d"], f["w"] = e, c, d, w
    settings = rep[one(r"^## The settings$", rep).end():one(r"^## Predictions$", rep).start()]
    need(settings.count(f"- setting: {D2} (decided)") == 3
         and "Every condition ends on the new file" in settings, "the settings")

    predictions = [x for x in section(rep, "## Predictions").splitlines() if x.startswith("- ")]
    right = [x for x in predictions if re.search(r": correct \(", x)]
    need(all(x in right or x.endswith(": not predicted") for x in predictions), "a prediction failed")
    f["predictions"] = len(right)

    p = {}
    for cond, ratio, _a, _b, _c, name, before in re.findall(
            r"^\| (off|c2|c4) \| ([0-9.]+) \| ([^|]+)\| ([^|]+)\| ([^|]+)\| (T1|F1|F2) \| ([0-9.]+) \|", rep, re.M):
        need(ratio == e[cond, D2 + " over no speculation"][0] and abs(float(ratio) - float(before)) < 0.003,
             "depth 2's gain is not within 0.003 of Phase P's")
        p[cond] = before
    need(sorted(p) == sorted(CONDITIONS), "Phase P's figures")
    f["p"] = p

    same = [int(r[2]) for r in cells(section(rep, "### At two and four in flight: the share of prompts"))]
    need(len(same) == 8, "the arms in flight")
    f["same"] = (min(same), max(same))
    peaks = {r[0]: int(r[1]) for r in cells(section(rep, "### Peak memory on the card"))}
    f["peak"] = max(peaks.values())
    need(f["peak"] == peaks["spec-mtpe-n2-u4897f07-mtp1207-c4"], "depth 2 with four in flight did not peak highest")

    collapses = cells(section(rep, "### Every collapse in a counted arm-run's responses"))
    off = {(r[1], r[3], r[6]) for r in collapses if r[0] == "off"}
    need(off == {("spec-mtpe-n2-u4897f07-mtp1207-think0", "he123_code", "listed")}
         and sum(r[0] == "off" for r in collapses) == 8, "the collapses listed with thinking off")
    f["counted"] = sum(r[6] == "counted" for r in collapses)
    grades = json.loads((RUN / "n_grade.json").read_text(encoding="utf-8"))["graded"]
    failed = {}
    for g in grades:
        if g["kind"] == "humaneval" and g["arm"].endswith("-think0") and not g["passed"]:
            failed.setdefault(g["arm"], []).append(g["tag"])
    need({a: sorted(set(v)) for a, v in failed.items()} == {
        "baseline-u4897f07-mtp1207-think0": ["he69_code"],
        "spec-mtpe-n2-u4897f07-mtp1207-think0": ["he69_code"]}, "the HumanEval failures with thinking off")

    # the arms run, what left the prompts out, and whether an MTP arm's text with thinking off was the baseline's
    records = [json.loads(x.read_text(encoding="utf-8")) for x in sorted((RUN / "sq1").glob("*__rep*.json"))]
    need({x["arm"] for x in records} == {a + s for s in ("-think0", "-c2", "-c4") for a in ARMS}, "other arms")
    texts_: dict = {}
    shortest: dict = {}
    for x in records:
        if x["arm"].endswith("-think0"):
            for row in x["rows"]:
                texts_.setdefault((x["arm"], row["tag"]), set()).add(DS.text(row))
                shortest[row["tag"]] = min(row["predicted_n"], shortest.get(row["tag"], row["predicted_n"]))
    left = re.findall(r"^  - (\S+): ", section(rep, "## Requests"), re.M)
    need(len(left) == f["left_out"] == 8 and all(shortest[t] < 32 for t in left), "why prompts were left out")
    same_off = []
    for arm in ARMS[1:]:
        same_off.append(sum(texts_[arm + "-think0", t] == texts_[ARMS[0] + "-think0", t]
                            and len(texts_[arm + "-think0", t]) == 1 for t in shortest))
    f["same_off"] = (min(same_off), max(same_off))
    default_ubatch(records)
    f["mtp_flight"] = sum(len(x["rows"]) for x in records
                          if x["arm"].startswith("spec-") and x["arm"].endswith(("-c2", "-c4")))
    env = (RUN / "env.txt").read_text(encoding="utf-8")
    f["env_date"] = one(r"^date: (\S+)$", env).group(1)
    f["pilot_commit"], f["commit"] = one(r"^positive control: pass \S+ pilot commit ([0-9a-f]{9})[0-9a-f]+ run "
                                         r"commit ([0-9a-f]{9})", env).groups()
    need(f"/{PILOT} pilot commit" in env, "the pilot")
    f["complete"] = (RUN / "RUN_COMPLETE").read_text(encoding="utf-8").strip()
    order = DS.order_record()
    row = [x for x in order["rows"] if x["phase"] == "R"]
    need(len(row) == 1 and row[0]["run"] == RUN.name and row[0]["merged"][0] == f["commit"],
         "Phase R's row in the order record")
    f["merged"], f["start"] = row[0]["merged"][1], row[0]["start"]

    act = " ".join((RUN / "ACTIVITY.txt").read_text(encoding="utf-8").split())
    need("Tool calls in the window: 1, by the session that started the run, reading the chain's log" in act
         and "No subagent ran." in act and "No breach of the activity rule was found." in act
         and "What stopped the run: nothing." in act, "the activity reading's findings")
    f["ssh"] = one(r"SSH logins: (\d+), all the operator's own account, by public key, from one source: "
                   r"(\d\d:\d\d):\d\d to (\d\d:\d\d):\d\d,", act).groups()
    return f


def clock(iso: str) -> str:
    return datetime.datetime.fromisoformat(iso).strftime("%H:%M:%S")


def with_interval(v: tuple) -> str:
    return f"{v[0]} ({v[1]} to {v[2]})"


def table(f: dict) -> str:
    e, c, d, w = f["e"], f["c"], f["d"], f["w"]
    head = ["| comparison | thinking off, one in flight | two in flight | four in flight |", "|---|---|---|---|"]
    lines = [
        ("new file depth 2 over no speculation", e, D2 + " over no speculation"),
        ("new file depth 1 over no speculation", e, NEW1 + " over no speculation"),
        ("old file depth 1 over no speculation", e, OLD1 + " over no speculation"),
        ("old file depth 1 over new file depth 2", c, f"{OLD1} over {D2}"),
        ("new file depth 1 over new file depth 2", d, f"{NEW1} over {D2}"),
        ("new file depth 1 over old file depth 1", w, f"{NEW1} over {OLD1}"),
    ]
    return "\n".join(head + [f"| {name} | " + " | ".join(with_interval(t[cond, key]) for cond in CONDITIONS) + " |"
                             for name, t, key in lines])


def texts() -> dict[str, str]:
    f = facts()
    e = f["e"]
    d2 = [e[cond, D2 + " over no speculation"][0] for cond in CONDITIONS]
    env, done, start, merged = clock(f["env_date"]), clock(f["complete"]), clock(f["start"]), clock(f["merged"])
    out: dict[str, str] = {}

    short, cells_, low, high = f["short"]
    out["PREREGISTRATION.md, the results"] = "\n\n".join([
        RESULTS + DATE,
        para(
            f"Run `results/{RUN.name}`, on main at {f['commit']}, after the load pilot `{PILOT}` on",
            f"{f['pilot_commit']}, an ancestor of it, which the driver's control accepted (`r_control_check.txt`). The",
            f"registration's last change merged at {merged}, the driver started at {start}, wrote env.txt at {env}",
            f"after its preflight, and `RUN_COMPLETE` at {done}, all on {DATE} (+08:00). Report:",
            f"`analysis/r_report_{RUN.name}.md` (`analysis/r_report.py`), as first printed. The host's name is",
            "replaced by `<host>` in eight record files (`HOSTNAME.txt` in the run's directory); the report is the",
            "same bytes before and after."),
        para(
            f"**Requests and crashes.** {f['requests']:,} of {f['requests']:,} requests counted, no arm-run was run",
            "again, no server crashed and the kernel log holds no Xid line. The known negative held: 0 of 400 judged",
            "pairs of arm and prompt differ between sub-blocks with thinking off."),
        para(
            "**Verdicts.** At all three conditions every MTP arm was faster than no speculation by more than 1 %,",
            "and both files at depth 1 were shown more than 2 % slower than the new file at depth 2. The setting",
            "for thinking off and for two and four requests in flight is the new file at depth 2, for temperature",
            "0, prompts of Phase H's kind and responses of up to 2,048 tokens; no setting keeps the old file. All",
            f"{f['predictions']} predictions that were made were correct."),
        table(f),
        para(
            "Family E's intervals are two-sided 99.44 %; those of C, D and W two-sided 96.67 %, whose ends are the",
            "one-sided 98.33 % bounds. W was not read by the decision. With thinking off the figures are over 92",
            f"prompts, {f['left_out']} left out. In flight, {f['counted']} counted collapses removed sub-blocks:",
            f"{short} of the {cells_} comparisons use {low} to {high} of the 8. With the removed sub-blocks kept in,",
            "no verdict changes and no ratio moves by 0.003 or more. Numbers in flight other than one, two and",
            "four, and thinking off with more than one request in flight, were not measured."),
        para(
            "**Activity.** `ACTIVITY.txt` records one tool call in the measured window, the starting session's",
            f"reading of the chain's log, no subagent, and {f['ssh'][0]} SSH logins of the operator's account from",
            f"{f['ssh'][1]} to {f['ssh'][2]}. It found no breach of the activity rule."),
    ])

    out["docs/phases/r.md, the Phase R section"] = "\n\n".join([
        README_HEADING,
        para(
            "Of the MTP settings, Phase P had run only the new file at depth 2 with thinking off and with requests",
            "in flight, and the recorded setting there was the old file at depth 1, which no comparison at those",
            "conditions had chosen. Phase R compared no speculation, the old file at depth 1 and the new file at",
            "depths 1 and 2 at three conditions: thinking off with one request at a time, and thinking on with two",
            "and with four in flight. Depth 3, llama.cpp's default, and the old file at depth 2 were not run. It ran",
            "Phase N's build, upstream llama.cpp at 4897f0762, at stock clocks and 420 W, on Phase H's 100 prompts,",
            "with temperature 0, responses of up to 2,048 tokens and eight sub-blocks a condition. In flight, a",
            "ratio is of the servers' rates while they were full."),
        table(f),
        para(
            "Intervals are 99.44 % against no speculation and 96.67 % between MTP arms. With thinking off the",
            f"figures are over 92 of the prompts: {f['left_out']} on which some request ended under 32 tokens are",
            "left out, as registered. In flight the intervals are over sub-blocks, for these prompts sent in the",
            "file's order, and a counted collapse (a response that fell into repetition) in an MTP arm removes its",
            f"sub-block from that arm's comparisons, so {short} of the {cells_} comparisons in flight use {low} to",
            f"{high} of the 8. With the removed sub-blocks kept in, no verdict changes and no ratio moves by 0.003",
            "or more."),
        para(
            "The new file at depth 2 is the setting at all three conditions: both files at depth 1 were shown",
            "more than 2 % slower than it. The new file at depth 1 was shown no more than 2 % slower than the old",
            "one, which the decision did not read. Depth 2's gain over no speculation was within 0.003 of Phase",
            f"P's ({f['p']['off']}, {f['p']['c2']} and {f['p']['c4']})."),
        para(
            f"All {f['requests']:,} requests counted, none crashed, and the known negative held: with thinking off",
            "each arm gave each prompt the same text in every sub-block.",
            f"An MTP arm with thinking off gave the same text as no speculation at only {f['same_off'][0]} to "
            f"{f['same_off'][1]} of",
            "100 prompts, and with two and four in flight an arm gave a prompt the same text in every sub-block at",
            f"only {f['same'][0]} to {f['same'][1]} of 100, so the rates compare different text. The card held at",
            f"most {f['peak']:,} MiB, with four in flight and a context of 65,536."),
        para(
            "These settings are for temperature 0, prompts of Phase H's kind and responses of up to 2,048 tokens.",
            "Numbers in flight other than one, two and four were not measured, and no setting is recommended for",
            "them. Thinking off with more than one request in flight was not measured in this phase;",
            "[Phase V](#v-the-draft-depth-with-two-and-four-requests-in-flight) ran it on other prompts."),
        para(
            f"[Verdicts and caveats](PREREGISTRATION.md#phase-r-results-{DATE}),",
            f"[report](analysis/r_report_{RUN.name}.md), [raw data](results/{RUN.name}), [load",
            f"pilot]({PILOT})."),
    ])

    out["docs/findings.md, what it found, Phase R"] = para(
        "**Thinking off, and two and four requests in flight, now use the new file at depth 2.** At temperature 0",
        f"and stock clocks it ran {d2[0]} times as fast as no speculation with thinking off, and, with thinking on,",
        f"the full server {d2[1]} and {d2[2]} times as fast with two and four requests in flight. Both files at",
        f"depth 1 were shown more than 2 % slower than it at all three. [R]({ANCHOR})", initial="- ", indent="  ")

    out["docs/phases/README.md, the row of phases, Phase R"] = (
        f"| [R]({ANCHOR}) | Which setting for thinking off, and for two and four requests in flight? | The new file "
        f"at depth 2: {d2[0]} times no speculation with thinking off; with two and four in flight the full server "
        f"ran {d2[1]} and {d2[2]} times as fast. |")
    out["docs/xid_findings.md, Phase R"] = para(
        "Phase R, at stock clocks and the default `-ub`, on upstream 4897f0762 with Phase H's prompts, had no",
        f"crash in its run ({f['requests']:,} requests, {f['mtp_flight']:,} of them with MTP and two or four in",
        f"flight), and the run's kernel log holds no Xid line (PREREGISTRATION.md, \"Phase R results, {DATE}\").")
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
