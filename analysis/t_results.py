"""Phase T's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase T results" subsection and Phase T's parts of the documents (its page, its
row in the table of phases, its item in "What it found" and its line on crashes), from the run's committed report
(analysis/t_report_<run>.md, analysis/t_report.py's), its records, its ACTIVITY.txt and HOST_NOTES.txt, the second
host's build record and, for the figures beside them, analysis/s_results.py's reading of Phase S's. Every figure
comes from them; where a sentence's shape assumes a direction or a verdict, the script checks the figures against it
and stops when they do not fit.

tests/test_t_results.py holds each committed text to this output byte for byte.

    python3 analysis/t_results.py
"""
from __future__ import annotations

import functools
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import disclosures as DS  # noqa: E402
import layout as LY  # noqa: E402
import s_results as SR  # noqa: E402
from k_results import para  # noqa: E402
from r_results import cells, clock, one, section  # noqa: E402

need = DS.need
RUN = ROOT / "results" / "t1_20261231_141350"
PILOT = "results/pilot/tload_20261230_214912"
REPORT = ROOT / "analysis" / f"t_report_{RUN.name}.md"
BUILD = ROOT / "docs" / "builds" / "4897f0762-second-host.PROVENANCE.txt"
DATE = "2027-01-01"
RESULTS = "### Phase T results, "
HEADING = "# T: Phase S's single-request conditions on a second host"
ANCHOR = "#t-phase-ss-single-request-conditions-on-a-second-host"
CONDITIONS = ("on", "off")
COMPARISONS = SR.COMPARISONS
ARMS = tuple(a + s for s in ("", "-think0") for a in (SR.BASE, *(SR.ARM % n for n in (1, 2, 3))))
LEAD = "On a second host (bare metal, its RTX 3090 at 350 W), the same rule on the same prompts "


def readme_sentences(rep: str) -> tuple[str, str]:
    """The sentence the registration gives the README for each condition's outcome, thinking on and off, as the
    report prints them."""
    got = re.findall(rf"^- thinking (on|off): [^:]+: ({re.escape(LEAD)}.*)$", section(rep, "## What the README gets"),
                     re.M)
    need([c for c, _ in got] == list(CONDITIONS), "the README's sentences")
    return got[0][1], got[1][1]


@functools.lru_cache(maxsize=None)
def facts() -> dict:
    rep = REPORT.read_text(encoding="utf-8")
    f: dict = {}
    counted = one(rf"^# Phase T, {RUN.name}: (\d+) of (\d+) requests counted$", rep).groups()
    need(counted == ("3200", "3200"), "not every request counted")
    f["requests"] = int(counted[0])
    need("- computed: no reason under \"No verdicts\" holds" in section(rep, "## Verdicts"), "no verdicts")
    arm_runs = section(rep, "## Arm-runs")
    need("- no arm-run was retried" in arm_runs and "Arm-runs with none counted after both retry rounds: 0"
         in arm_runs, "a retry")
    f["left_out"] = {c: int(one(rf"^- prompts left out of the comparisons of thinking {c}, one request at a time: "
                                r"(\d+)$", rep).group(1)) for c in CONDITIONS}
    negative = one(r"^- holds: (\d+) of (\d+) judged pairs of arm and prompt differ", rep).groups()
    need(negative == ("0", "800"), "the known negative")
    f["negative"] = int(negative[1])
    rule = cells(section(rep, "## The crash rule"))
    need(len(rule) == 6 and all(r[-2] == "does not fail" and r[2] == "0" for r in rule), "the crash rule")

    e = SR.family(rep, "### Family E")
    lo_ = SR.family(rep, "### Family L")
    up = SR.family(rep, "### Family U")
    need(len(e) == 6 and len(lo_) == len(up) == 2, "the families' rows")
    f["table"] = {(c, k): v for t in (e, lo_, up) for (c, k), v in t.items()}
    need(set(f["table"]) == {(c, k) for c in CONDITIONS for k in COMPARISONS}, "the families' comparisons")
    f["level_e"] = one(r"^### Family E: .*?, ([0-9.]+) % two-sided", rep).group(1)
    f["level_l"] = one(r"^### Family L: .*?two-sided ([0-9.]+) % interval", rep).group(1)

    heads = {"on": "### Thinking on, one request at a time", "off": "### Thinking off, one request at a time"}
    for c in CONDITIONS:
        part = section(rep, heads[c])
        need("- the rule gives depth 2\n" in part and "- failing the crash rule: none" in part,
             f"the rule does not give depth 2 at {c}")
        within = one(r"^- depth 2 is borne out here, and depth 2 was (shown|not shown) not more than 2 % slower than "
                     r"depth 3$", part).group(1)
        need(within == ("shown" if c == "on" else "not shown"), f"depth 2 against depth 3 at {c}")
        need(all(e[c, k][3] == SR.FASTER for k in COMPARISONS[:3]) and lo_[c, COMPARISONS[3]][3] == SR.SLOWER
             and up[c, COMPARISONS[4]][3] == (SR.WITHIN if c == "on" else SR.NOT_WITHIN), f"the verdicts at {c}")

    predictions = [x for x in section(rep, "## Predictions").splitlines() if x.startswith("- ")]
    need(predictions and all(re.search(r": correct \(", x) for x in predictions), "a prediction failed")
    f["predictions"] = len(predictions)
    f["readme"] = readme_sentences(rep)

    # Phase S's figures, as its own results script reads them, beside this run's
    s = SR.facts()["table"]
    f["s"] = {k: s[k][0] for k in f["table"]}
    speed = {r[0]: (r[1], r[2], r[3], r[4], r[5]) for r in cells(section(rep, "## Beside Phase S"))
             if r[0] in ARMS}
    need(sorted(speed) == sorted(ARMS), "the arms beside Phase S's")
    need(all(v[3] == v[4] for v in speed.values()), "an arm's accepted or drafted tokens differ from Phase S's")
    ratios = [v[2] for v in speed.values()]
    f["over"] = (min(ratios, key=float), max(ratios, key=float))
    f["tok"] = {a: (speed[a][1], speed[a][0]) for a in (SR.BASE, SR.ARM % 2)}
    same = re.findall(r"^- (\S+): (\d+) of (\d+) prompts the same, (\d+) differ, (\d+) without",
                      section(rep, "## Texts and draft counts against Phase S's"), re.M)
    need(sorted(a for a, *_ in same) == sorted(ARMS) and all(x[1:] == ("100", "100", "0", "0") for x in same),
         "a text or a draft count differs from Phase S's")
    f["pairs"] = sum(int(n) for _, n, *_ in same)

    # the records
    recs = SR.records(RUN)
    need(sorted({x["arm"] for x in recs}) == sorted(ARMS), "other arms")
    SR.no_crash(RUN, recs)
    need(sum(len(x["rows"]) for x in recs) == f["requests"], "the requests in the records")
    need(all(any("/4897f076/" in a for a in x["argv"]) and "UD-IQ4_XS-mtp1207" in x["argv"][x["argv"].index("-m") + 1]
             for x in recs), "an arm ran another build or file")
    manifest = json.loads((RUN / "sq1" / "manifest.json").read_text(encoding="utf-8"))
    need((manifest["temperature"], manifest["max_tokens"]) == (0.0, SR.CAP), "the temperature or the cap")
    foreign = 0
    samples = 0
    for line in (RUN / "watch.jsonl").read_text(encoding="utf-8").splitlines():
        sample = json.loads(line)
        samples += 1
        foreign += sum(not p["ours"] for p in sample["gpu"]["procs"])
    need(samples > 0 and foreign == 0, "a compute process not of the run was on the card")
    watch = section(rep, "## The second host during the run (described)")
    need(int(one(r"^- (\d+) samples, \d+ under load$", watch).group(1)) == samples, "the report's samples")
    f["samples"] = samples
    f["other"] = one(r"^- samples in which a process not of the run used 10 % or more of the card: (\d+), the most "
                     r"(\d+) %, (\d+) of them while a server of the run used 10 % or more too$", watch).groups()

    # what the scrub replaced: the account's home path and the card's UUID, nothing else
    for d in (RUN, ROOT / PILOT):
        lines = [x for x in (d / "SCRUB.txt").read_text(encoding="utf-8").splitlines() if "replaced by" in x]
        got = [re.fullmatch(r"(?:word \d+|card UUIDs): (\d+) replaced by (\S+)", x) for x in lines]
        need(all(got) and all(m[1] == "0" or m[2] in ("/home/<user>", "GPU-<uuid>") for m in got),
             "the scrub replaced something else")
    home = [int(one(r"^word \d+: (\d+) replaced by /home/<user>$", (d / "SCRUB.txt").read_text(encoding="utf-8")).group(1))
            for d in (RUN, ROOT / PILOT)]
    need(home == [(RUN / "preflight_tests.txt").read_text(encoding="utf-8").count("/home/<user>"), 0],
         "a home directory was replaced outside the unit tests' output")

    env = (RUN / "env.txt").read_text(encoding="utf-8")
    card = json.loads(one(r"^card: (\{.*\})$", env).group(1))
    need((card["power_limit_w"], card["graphics_clock_offset"], card["memory_clock_offset"]) == (350.0, 0, 0),
         "the card's limit or offsets")
    f["driver"] = card["driver"]
    f["kernel"] = one(r"^kernel: (\S+)$", env).group(1)
    f["cpu"] = one(r"^cpu: .*?(i9-13900K)$", env).group(1)
    f["env_date"] = one(r"^date: (\S+)$", env).group(1)
    f["pilot_commit"], f["commit"] = one(r"^positive control: pass \S+ pilot commit ([0-9a-f]{7})[0-9a-f]+ run "
                                         r"commit ([0-9a-f]{7})", env).groups()
    need(PILOT.rsplit("/", 1)[1] in one(r"^positive control: (.*)$", env).group(1), "the pilot")
    f["server_cpus"], f["client_cpus"], f["sampler_cpu"] = one(
        r"^server cpus: (\S+)\s+client cpus: (\S+)\s+sampler cpu: (\S+)$", env).groups()
    build = BUILD.read_text(encoding="utf-8")
    f["gcc"] = one(r"^cc: +cc \(Ubuntu [^)]*\) ([0-9.]+)$", build).group(1)
    f["cuda"] = one(r"^ +CMAKE_CUDA_COMPILER:FILEPATH=\S*/cuda-([0-9.]+)/bin/nvcc$", build).group(1)
    f["complete"] = (RUN / "RUN_COMPLETE").read_text(encoding="utf-8").strip()

    log = (RUN / "unit.log").read_text(encoding="utf-8")
    refused = log.find("STOPPED: preflight: less than 24 GiB of memory available")
    first_pilot = log.find("] t1: BENCH_ARMS=")
    need(0 <= refused < first_pilot, "no refusal before the load pilot that passed")
    act = " ".join((RUN / "ACTIVITY.txt").read_text(encoding="utf-8").split())
    need("SSH connections to the second host from the driver's start to its end: 0" in act, "a connection")
    opened, closed = one(r"was opened at (\d\d:\d\d:\d\d), before the window, and stayed open until "
                         r"(\d\d:\d\d:\d\d)", act).groups()
    need(opened < clock(f["env_date"]) < closed, "the starting connection and the start")
    f["closed_after"] = _seconds(closed) - _seconds(clock(f["env_date"]))
    notes = " ".join((RUN / "HOST_NOTES.txt").read_text(encoding="utf-8").split())
    need("`snap refresh --hold=11h`" in notes, "the snap hold")
    need("a job of the operator's for another project" in notes, "the job that left the crash reports")
    f["cleared"] = one(r"had left (\d+) crash reports in /var/crash \(written [^)]*\) and (\d+) apport-gtk crash dialogs",
                       notes).groups()
    need("At 21:48 the operator ended those dialogs with SIGTERM and deleted those reports, touching only the account's "
         "own processes and files." in notes and "the second load pilot, started at 21:49, passed preflight" in notes,
         "the clean-up between the load pilots")

    row = [x for x in DS.order_record()["rows"] if x["phase"] == "T"]
    need(len(row) == 1 and row[0]["run"] == RUN.name and row[0]["merged"][1] < row[0]["start"],
         "Phase T's row in the order record")
    f["merged"] = row[0]["merged"][1]
    f["start"] = clock(row[0]["start"])
    return f


def _seconds(hms: str) -> int:
    h, m, s = (int(x) for x in hms.split(":"))
    return 3600 * h + 60 * m + s


def beside_s() -> Decimal:
    """The largest difference between a figure of this run's table and Phase S's beside it, as printed."""
    f = facts()
    return max(abs(Decimal(f["table"][c, k][0]) - Decimal(f["s"][c, k])) for c in CONDITIONS for k in COMPARISONS)


def table(f: dict) -> str:
    head = ["| comparison | thinking on | Phase S | thinking off | Phase S |", "|---|---|---|---|---|"]
    return "\n".join(head + [f"| {k} | " + " | ".join(
        f"{SR.cell(f['table'][c, k])} | {f['s'][c, k]}" for c in CONDITIONS) + " |" for k in COMPARISONS])


def texts() -> dict[str, str]:
    f = facts()
    t = f["table"]
    on_u = t["on", COMPARISONS[4]]
    off_u = t["off", COMPARISONS[4]]
    n_on, n_off = 100 - f["left_out"]["on"], 100 - f["left_out"]["off"]
    env, done, merged = clock(f["env_date"]), clock(f["complete"]), clock(f["merged"])
    base, two = f["tok"][SR.BASE], f["tok"][SR.ARM % 2]
    out: dict[str, str] = {}

    pilot_on = "on the same commit" if f["pilot_commit"] == f["commit"] else f"on `{f['pilot_commit']}`"
    out["PREREGISTRATION.md, the results"] = "\n\n".join([
        RESULTS + DATE,
        para(
            f"Run `results/{RUN.name}`, on the second host, on `{f['commit']}`, after the load pilot `{PILOT}`,",
            f"{pilot_on}, which the driver's control accepted. The registration merged on GitHub at",
            f"{merged} on {f['merged'][:10]}; the driver started at {env} on {f['env_date'][:10]} and wrote",
            f"`RUN_COMPLETE` at {done} (+08:00). Report: `analysis/t_report_{RUN.name}.md`",
            "(`analysis/t_report.py`), as first printed. `analysis/t_results.py` prints this section."),
        para(
            "**Before the run.** A first load pilot was refused at preflight, less than 24 GiB of memory being",
            "available, and wrote no directory; `unit.log` holds what it read. The operator then closed",
            f"{f['cleared'][1]} crash dialogs and deleted {f['cleared'][0]} crash reports that a job of the",
            "operator's for another project had left on the host, and the next pilot passed. A snap refresh",
            "that fell due during the run was held for 11 hours, with root (`HOST_NOTES.txt` records both)."),
        para(
            f"**Requests and crashes.** {f['requests']:,} of {f['requests']:,} requests counted, no arm-run was run",
            "again, no server crashed and the kernel log holds no Xid line. The known negative held: 0 of",
            f"{f['negative']} judged pairs of arm and prompt differ between sub-blocks."),
        para(
            "**Verdicts.** Thinking on and off, the rule gives depth 2 and the README's depth 2 is borne out: with",
            "thinking on, depth 2 was shown not more than 2 % slower than depth 3; with thinking off it was not. All",
            f"{f['predictions']} predictions were correct, among them that every response's text and draft counts",
            "would be those of Phase S's judged run."),
        table(f),
        para(
            f"Family E's intervals are two-sided {f['level_e']} %; L's and U's two-sided {f['level_l']} %, whose ends",
            f"are the one-sided 98.75 % bounds. They are over {n_on} prompts with thinking on and {n_off} with it off.",
            "No setting changes."),
        para(
            "**The host during the run.** `ACTIVITY.txt` records that the operator's machine opened no SSH connection",
            "to it from the driver's start to its end; the connection that started the driver, opened before it,",
            f"stayed open for {f['closed_after']} seconds after the start. No compute process but the run's was on the",
            f"card. NVML's per-process reading gave a process not of the run 10 % or more of the card in {f['other'][0]}",
            f"of {f['samples']:,} samples, at most {f['other'][1]} %, {f['other'][2]} of them while a server of the run had",
            "10 % or more too, within the interference rules."),
        para(
            "**Records.** Before the commit, `bench/t_scrub.py` replaced the card's UUID in the run's and the load",
            "pilot's records, and the path of the home directory on the first host in `preflight_tests.txt`, the",
            "output of the unit tests run there (`SCRUB.txt` in each)."),
    ])

    out["docs/phases/t.md, the Phase T section"] = "\n\n".join([
        HEADING,
        para(
            "Every earlier phase ran on one host, a KVM guest. Phase T ran Phase S's eight arms with one",
            "request in flight (no speculation and draft depths 1, 2 and 3, each with thinking on and off) on a",
            f"second host: bare metal, an {f['cpu']}, Ubuntu 24.04, NVIDIA driver {f['driver']}, and an RTX 3090 at",
            "its 350 W limit with stock clock offsets. Other people use that host, and it has a desktop session. The",
            "prompts,",
            "model file, llama.cpp commit, server flags and requests were Phase S's; the build was made there with",
            f"gcc {f['gcc']} and CUDA {f['cuda']}."),
        table(f),
        para(
            f"Intervals are {f['level_e']} % against no speculation and {f['level_l']} % between depths, over",
            f"prompts, {n_on} with thinking on and {n_off} with it off: prompts with a response under 32 tokens are",
            "left out, as registered. The \"Phase S\" columns are its estimates on the first host."),
        para(
            "The rule gives depth 2 with thinking on and off and bears it out at both. Depth 1 was shown more than",
            "2 % slower than depth 2. With thinking on, depth 2 was also shown to lose no more than 2 % to depth 3",
            f"({on_u[1][0]} to {on_u[1][1]}); with thinking off that was not shown ({off_u[1][0]} to {off_u[1][1]}).",
            "The first host gave the same verdicts."),
        para(
            f"All {f['pairs']} pairs of arm and prompt got the response text and the drafted and accepted token",
            "counts that Phase S's judged run recorded, so the two hosts' rates are over the same responses. Tokens",
            f"a second, arm by arm, were {f['over'][0]} to {f['over'][1]} of Phase S's ({base[0]} against {base[1]}",
            f"without speculation with thinking on, {two[0]} against {two[1]} at depth 2). The hosts differ in",
            "processor, virtualisation, operating system, driver, kernel, compiler and card, and the runs in power",
            "limit, CPU pinning and memory cap; no part of the difference is put down to any one of these."),
        para(
            f"All {f['requests']:,} requests counted and none crashed. A first load pilot was refused because less",
            "than 24 GiB of memory was available. The operator then closed",
            f"{f['cleared'][1]} crash dialogs and deleted {f['cleared'][0]} crash reports that a job of the",
            "operator's for another project had left on the host; the next pilot passed, and the run started",
            "from it."),
        para(
            "The driver sampled the host every second. NVML's per-process reading gave a process not of the run 10 % or",
            f"more of the card's shader, encoder or decoder time in {f['other'][0]} of {f['samples']:,} samples,",
            f"{f['other'][2]} of them while a server of the run had 10 % or more too. The run stayed within the interference rules,",
            "which allow both at once in at most 5 samples of any 60 s. No compute process but the run's was on the card.",
            "Before the start, a snap refresh",
            "that fell due during the run was held for 11 hours, which needed root. The operator's machine opened no",
            "SSH connection to the host while the run ran; the connection that started the run closed",
            f"{f['closed_after']} seconds after the start."),
        para("No setting changes. These figures are for temperature 0, these 100 prompts and this host."),
        para(
            f"[Verdicts and caveats](PREREGISTRATION.md#phase-t-results-{DATE}),",
            f"[report](analysis/t_report_{RUN.name}.md), [raw data](results/{RUN.name}),",
            f"[load pilot]({PILOT})."),
    ])

    out["docs/limitations.md, not covered: the second host"] = para(
        "Other work on the second host. In Phase T NVML's per-process reading gave a process not of the run 10 % or",
        f"more of the card's shader, encoder or decoder time in {f['other'][0]} of {f['samples']:,} samples,",
        f"{f['other'][2]} of them while a server of the run had 10 % or more too ([Phase T]({ANCHOR})).",
        initial="- ", indent="  ")
    out["docs/findings.md, what it found, Phase T"] = para(
        "**A second host gave the same depth.** Phase T ran Phase S's single-request conditions on a bare-metal",
        "host with an RTX 3090 at 350 W. With thinking on and off the rule gave depth 2 there too, and every",
        f"response was the same text as Phase S's. [T]({ANCHOR})", initial="- ", indent="  ")
    out["docs/phases/README.md, the row of phases, Phase T"] = (
        f"| [T]({ANCHOR}) | Does the same rule give the same depth on a second host? | Yes: depth 2, thinking on and "
        "off, with one request at a time; every response the same text as on the first host. |")
    out["docs/xid_findings.md, Phase T"] = para(
        "Phase T, at stock clock offsets on the second host, on upstream 4897f0762 with Phase S's prompts, had no",
        f"crash in its run ({f['requests']:,} requests), and its kernel log holds no Xid line (PREREGISTRATION.md,",
        f"\"Phase T results, {DATE}\").")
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
