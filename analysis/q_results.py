"""Phase Q's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase Q results" subsection, Phase Q's
parts of the documents (its page, its row in the table of phases, its item in "What
it found" and its item in "What these results do not cover") and
docs/xid_findings.md's paragraph, from four sources: the run's committed report
(analysis/q_report_<run>.md, analysis/q_report.py's), analysis/q_more.py's
committed output, the run's own files and records, and the run's ACTIVITY.txt.
Every figure comes from them, and so does every direction and verdict word:
where a sentence's shape assumes a direction or a verdict, the script checks
the figures against it and stops when they do not fit, rather than print a
sentence the data do not support.

tests/test_q_results.py holds each committed text to this output byte for byte.

    python3 analysis/q_results.py results/q1_20261224_162816
"""
from __future__ import annotations

import datetime
import functools
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import disclosures as DS  # noqa: E402
from k_results import para  # noqa: E402
import layout as LY

DATE = "2026-12-25"
RESULTS = "### Phase Q results, "
README_HEADING = "# Q: MTP at the file's default sampling, on Phase N's build"
ANCHOR = "#q-mtp-at-the-files-default-sampling-on-phase-ns-build"
PREREG_ANCHOR = f"PREREGISTRATION.md#phase-q-results-{DATE}"
PILOT = "results/pilot/qload_20261224_143306"
CHAIN = "results/chain_q_20261224"
FIRST_CHAIN = "chain_qpilot_20261224_140035"
FIXED_AT = "b917c34"        # analysis/q_report.py as the first report ran it
A = "u4897f07-mtp1207-t1"
G = {"depth 1, greedy": f"spec-mtpe-n1-{A}", "depth 2, greedy": f"spec-mtpe-n2-{A}",
     "depth 3, greedy": f"spec-mtpe-n3-{A}", "depth 2, probabilistic": f"spec-mtpe-n2-{A}-prob",
     "depth 3, probabilistic": f"spec-mtpe-n3-{A}-prob"}
SETTING = G["depth 2, greedy"]
NUM = r"([0-9.]+)"
RANGE = rf"{NUM} \({NUM} to {NUM}\)"


def need(ok: bool, why: str) -> None:
    """The words printed assume this; when the figures do not fit them, stop."""
    if not ok:
        raise SystemExit(f"q_results: the text does not fit the data: {why}")


def listed(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def one(pat: str, text: str) -> re.Match:
    m = re.findall(pat, text, re.M)
    need(len(m) == 1, f"{len(m)} matches, not one, of {pat[:60]!r}")
    return re.search(pat, text, re.M)


def table(*rows: str) -> str:
    return "\n".join(rows)


# ---- the report -------------------------------------------------------------------------
def facts(rep: str) -> dict:
    f: dict = {}
    need("\nNo verdicts" not in rep and "Not the registered run" not in rep, "the report gives no verdicts")
    f["kn1"] = one(r"^KN1: (\d+) of (\d+) judged pairs differ, pooled over arms 1 to 7; (\S+)$", rep).groups()
    f["kn1_arm8"] = one(r"^KN1 spec-mtpe-n2-u4897f07-mtp1207: (\d+) of (\d+) pairs differ", rep).groups()
    f["kn2"] = one(rf"^KN2: {RANGE}, (\S+)$", rep).groups()
    f["kn3"] = one(r"^KN3: (\S+), (\d+) of (\d+) judged prompts equal Phase N's$", rep).groups()
    f["g"] = {name: one(rf"^G {re.escape(a)}: {RANGE}, (\S+), (\S+)$", rep).groups() for name, a in G.items()}
    f["r"] = {name: one(rf"^R\d {re.escape(a)}: {NUM} against depth 2 greedy, p {NUM}, (.+)$", rep).groups()
              for name, a in G.items() if a != SETTING}
    f["d"] = {k: one(rf"^{k}: {RANGE}, (.+)$", rep).groups() for k in ("D1", "D2")}
    f["setting"] = one(r"^Setting: (\S+) \((.+)\)$", rep).groups()
    f["preds"] = re.findall(r"^Prediction (.+)$", rep, re.M)
    f["not_counted"] = one(r"^Requests not counted for their sampling: (\d+)$", rep).group(1)
    f["kn1_out"] = one(r"^Requests out of KN1: (\d+)$", rep).group(1)
    f["collapses"] = one(r"^Collapses \(.*\): (\d+)$", rep).group(1)
    f["seed"] = one(r"^Seed check \(described\): arm 2's text differs from arm 1's in (\d+) of (\d+) pairs$",
                    rep).groups()
    f["arm8"] = one(rf"^Arm 8 against Phase N's depth-2 arm \(described\): {NUM} over (\d+) prompts$", rep).groups()
    need(f["kn1"][0] == "0" and f["kn1"][2] == "holds" and f["kn2"][3] == "holds" and f["kn3"][0] == "holds"
         and f["kn3"][1] == f["kn3"][2], "a known negative did not hold")
    need(all(v[3:] == ("faster", "eligible") for v in f["g"].values()), "not every arm is faster and eligible")
    need(all(v[2] == "not shown" for v in f["r"].values()), "an arm is shown more than 2 % faster than the setting")
    need(all(v[3] == "faster" for v in f["d"].values()), "a D comparison is not faster")
    need(f["setting"] == (SETTING, "depth 2 greedy stays"), "the setting changed")
    scored = [p for p in f["preds"] if "nothing to score" not in p]
    need(len(scored) == 8 and all(p.count("correct") >= 1 and "wrong" not in p and "incorrect" not in p
                                  for p in scored), "not every scored prediction was correct")
    return f


# ---- q_more's output ----------------------------------------------------------------------
def more(text: str) -> dict:
    m: dict = {}
    part = text.split("## Over no speculation, four ways")[1].split("\n## ")[0]
    m["ways"] = {r[0].strip(): [c.strip() for c in r[1:]] for r in
                 (x.split("|")[1:-1] for x in part.splitlines() if x.startswith("| depth"))}
    need(len(m["ways"]) == 5, "q_more's four ways are not five arms")
    m["prob"] = one(rf"^Probabilistic over greedy drafts, all tokens over all decode time: {NUM} at depth 2, {NUM} "
                    r"at depth 3\.$", text).groups()
    m["slower"] = [int(x) for x in re.findall(r"slower than no speculation at (\d+) of 100 prompts", text)]
    need(m["slower"] == [0] * 5, "an MTP arm is slower than no speculation at a prompt")
    m["range"] = one(rf"^- depth 2: slower .*?gain from {NUM} to {NUM}, median {NUM}$", text).groups()
    m["prob_faster"] = [int(x) for x in re.findall(r"faster than greedy drafts at (\d+) of 100 prompts", text)]
    kinds = re.findall(rf"^\| ([a-z_]+) \| 10 \| {NUM} \| {NUM} \|$", text, re.M)
    need(len(kinds) == 10 and [float(k[1]) for k in kinds] == sorted((float(k[1]) for k in kinds), reverse=True),
         "q_more's ten kinds")
    m["kinds"] = kinds
    m["corr"] = one(rf"correlation of the log of the gain with the accepted share is {NUM},", text).group(1)
    pt = one(r"^Median prompt tokens (\d+)\. Median prompt time, ms: (.*)\.$", text)
    times = dict(re.findall(r"(no speculation|depth \d(?:, probabilistic)?) ([0-9.]+)(?=, |$)", pt.group(2)))
    m["prompt_tokens"] = pt.group(1)
    m["prompt_ms"] = times
    need(one(r"^Prompts whose mean prompt time is above no speculation's: (.*)\.$", text).group(1).count(
        "100 of 100") == 5, "MTP's prompt time is not above the baseline's at every prompt in every arm")
    m["temp"] = one(rf"at temperature 0, per prompt, decode: {NUM}\.$", text).group(1)
    over = one(r"^Over depth 2 with greedy drafts, all tokens over all decode time: (.*)\.$", text).group(1)
    m["over_g2"] = dict(re.findall(r"(depth \d(?:, probabilistic)?) ([0-9.]+)", over))
    need(len(m["over_g2"]) == 4, "q_more's four arms over depth 2 with greedy drafts")
    resp = {name: (same, length) for name, same, length in
            re.findall(r"^\| ([a-z0-9 ,]+?) \| (–|\d+) \| ([0-9.]+) \|$", text, re.M)}
    need(len(resp) == 8, "q_more's responses table")
    m["responses"] = resp
    acc = one(r"^Drafted tokens accepted: (.*)\.$", text).group(1)
    m["accepted"] = dict(re.findall(r"(depth \d(?:, probabilistic|, temperature 0)?) ([0-9.]+)", acc))
    need(len(m["accepted"]) == 6, "q_more's accepted shares")
    fl = one(r"^Samples with a slowdown flag while requests ran: (\d+) \(software thermal slowdown (\d+)\), at core "
             r"temperatures of (\d+) and (\d+) °C\. In the whole telemetry: (\d+) of \d+ samples \(software thermal "
             r"slowdown (\d+)\)\.$", text).groups()
    need(fl[0] == fl[1] == "2" and fl[4] == fl[5], "the slowdown flags are not two, software thermal, during requests")
    m["flags"] = fl
    cap = dict((name, (float(share), int(deg), int(slow))) for name, share, deg, slow in
               re.findall(r"^\| ([a-z0-9 ,]+?) \| \d+ \| ([0-9.]+)% \| \d+ \| \d+ \| (\d+) \| (\d+) \|$", text, re.M))
    need(len(cap) == 8, "q_more's card table")
    m["card"] = cap
    m["limits"] = one(r"read a 420 W power limit, enforced: (\d+) of (\d+)\.", text).groups()
    m["empty"] = one(r"^Responses at the 2,048-token cap: (\d+) of ([0-9,]+)\. Of them (\d+) gave no answer, all "
                     r"2,048 tokens thinking: \d+ to \d+ per arm\.$", text).groups()
    m["capgap"] = one(r"prompt by prompt: greedy drafts (\d) of 8 arm-runs, ([+-][0-9.]+) %; probabilistic drafts "
                      r"(\d) of 8 arm-runs, ([+-][0-9.]+) %\. Every depth-3 arm-run's mean graphics clock while "
                      r"requests ran was ([0-9.]+) to ([0-9.]+) MHz\.$", text).groups()
    m["first"] = one(r"^Before the first request of the first arm-run \(no speculation\), the last telemetry sample read "
                     r"the core at (\d+) °C; before those of the other 63 arm-runs, (\d+) to (\d+) °C\. The first arm-run's "
                     r"first ten prompts ran \+([0-9.]+) % against the same arm's other blocks, and its 100 prompts "
                     r"\+([0-9.]+) %\.$", text).groups()
    m["vram"] = one(r"^VRAM temperature readings that failed: (\d+) of (\d+)\.$", text).groups()
    return m


# ---- the run's own files --------------------------------------------------------------------
def run_facts(run: Path) -> dict:
    r: dict = {}
    env = (run / "env.txt").read_text(encoding="utf-8")
    r["env_date"] = one(r"^date: (\S+)$", env).group(1)
    r["commit"] = one(r"^git: ([0-9a-f]{9})", env).group(1) if re.search(r"^git: ", env, re.M) else None
    r["complete"] = (run / "RUN_COMPLETE").read_text(encoding="utf-8").strip()
    need((run / "kernel.log").read_text(encoding="utf-8").strip() == "-- No entries --", "the kernel log has entries")
    recs = DS.later_records("Q")
    rows_ = [x for _, _, rec in recs for x in rec["rows"]]
    r["arm_runs"] = len(recs)
    r["requests"] = len(rows_)
    need(r["requests"] == 6400 and r["arm_runs"] == 64 and {x["attempt"] for x in rows_} == {1},
         "not 64 arm-runs of 6,400 requests at their first attempt")
    need(not any(rec.get("crashed") for _, _, rec in recs), "a crash")
    r["t0"] = sum(x["sampling"]["temperature"] == 0 for x in rows_)
    r["default"] = sum(x["sampling"]["temperature"] == 1 for x in rows_)
    need(r["t0"] == 800 and r["default"] == 5600, "the requests by temperature")
    finish = [x["finish_reason"] for x in rows_]
    need(set(finish) == {"length", "stop"}, "a request ended another way")
    r["length"], r["stop"] = finish.count("length"), finish.count("stop")
    chain = (ROOT / CHAIN / FIRST_CHAIN / "chain.log").read_text(encoding="utf-8")
    need(len(re.findall(r"host still not quiet after 30 checks: .*a shell running a while or until loop", chain)) == 1
         and "pilot rc=1 dir=none" in chain, "the first pilot chain did not stop on a host that was not quiet")
    script = (ROOT / CHAIN / "chain_qpilot.sh").read_text(encoding="utf-8")
    need("Started as a systemd unit instead" in script, "the pilot chain's header does not say how it was started")
    need((ROOT / PILOT).is_dir(), "no pilot")
    order = DS.order_record()
    row = [x for x in order["rows"] if x["phase"] == "Q"]
    need(len(row) == 1 and row[0]["run"] == run.name, "Phase Q's row in the order record")
    r["merged"], r["start"] = row[0]["merged"], row[0]["start"]
    manifest = [m for m in order["manifests"] if m["run"] == run.name]
    need(len(manifest) == 1 and manifest[0]["commit"] == r["merged"][0], "the run did not run at the merge commit")
    r["commit"] = manifest[0]["commit"]
    control = (run / "q_control_check.txt").read_text(encoding="utf-8")
    need(PILOT.split("/")[-1] in control and control.startswith("pass "), "the control did not accept the pilot")
    return r


NOT_TRIED = "unavailable: Phase T reads none, as reading it needs root"  # bench/retest_runner.py, on the second host


@functools.lru_cache(maxsize=None)
def vram_runs(until: str | None = None) -> int:
    """The result directories whose llama-server arm-runs tried to read the memory temperature, every one of them
    failing; with `until`, the runs started by that day."""
    runs = set()
    for d in sorted((ROOT / "results").iterdir()):
        if (not d.is_dir() or d.name in ("pilot", "probe", "diag", "set_aside") or DS.pending(d.name)
                or not DS.existed(d.name, until)):
            continue
        for f in d.rglob("*__rep*.json"):
            rec = json.loads(f.read_text(encoding="utf-8"))
            for k in ("vram_temp_before", "vram_temp_after"):
                if k in rec:
                    need(str(rec[k]).startswith("unavailable"), f"{f.name} read a memory temperature")
                    if str(rec[k]) == NOT_TRIED:
                        need(d.name == DS.RUN_OF["T"], f"{f.name} did not try to read the memory temperature")
                        continue
                    need("OSError: [Errno 22]" in str(rec[k]), f"{f.name}'s memory temperature did not fail with Errno 22")
                    runs.add(d.name)
    return len(runs)


def activity(run: Path) -> dict:
    t = (run / "ACTIVITY.txt").read_text(encoding="utf-8")
    flat = " ".join(t.split())
    a: dict = {}
    a["calls"] = one(r"Tool calls in the window: (\d+), both by the session that started the run", flat).group(1)
    a["before"] = one(r"made (\d+) reading calls .*? and ended them at (\d\d:\d\d:\d\d)\.", flat).groups()
    a["messages"] = one(r"The operator sent (\d+) messages", flat).group(1)
    need("No subagent ran." in flat and "No breach of the activity rule was found." in flat
         and "What stopped the run: nothing." in flat and a["calls"] == "2", "the activity reading's findings")
    a["ssh"] = one(r"SSH logins: (\d+), all the operator's own account, from one source, each disconnected: "
                   r"([0-9:, ]+)\.", flat).groups()
    need(int(a["ssh"][0]) == len(a["ssh"][1].split(", ")), "the SSH logins' count and times")
    jobs = one(r"System jobs: (.*?); and the logins' session scopes\.", flat).group(1)
    a["jobs"] = re.findall(r"([a-z-]+)(?:\.service)? (\d\d:\d\d:\d\d)", jobs)
    need(len(a["jobs"]) == 4, "four system jobs")
    a["sudo"] = one(r"sudo: (\d+) commands, all by the operator's account, all the runner's VRAM temperature "
                    r"reading\.", flat).group(1)
    need("No failed login, out-of-memory kill, NVRM or Xid line, segmentation fault, suspend or thermal message."
         in flat, "the journal held a failure")
    return a


APOS = "'"


def heat_text(h: dict, later: tuple[str, ...] = (), later_flagged: tuple[str, ...] = ()) -> str:
    """The slowdown flags in every llama-server run, from disclosures.py's `heat`; `later` and `later_flagged` name
    the phases whose runs started after Phase Q's results' date, without and with a flag while requests ran."""
    order = sorted(h["during"], key=lambda k: (k[0], int(k[1:] or 0)))
    flagged = [(k, h["during"][k]) for k in order if h["during"][k]]
    none = [k for k in order if not h["during"][k]]
    need(len(h["runs"]) == 16 + sum(len(h["dirs"][k]) for k in (*later, *later_flagged))
         and h["hw"] == {"D2": 1, "E": 2, "P": 1} and h["hw_during"] == sum(h["hw"].values())
         and [k for k, _ in flagged] == ["A", "D1", "E", "F", "G", "J", "M", "N", "P", "Q", *later_flagged]
         and none == ["A2", "D2", "D3", "H", "I", "K", *later],
         "the slowdown flags are not in the runs the words give")
    crash = [(k, h["crash"][k]) for k in order if k in h["crash"]]
    need([k for k, v in crash if v] == ["A", "A2", "D1", "D2", "D3", "E", "F"] and len(crash) == 7,
         "the flags before the crashes are not in the runs the words give")
    n = dict(flagged)["N"]
    need(h["n_qwen36"] > n / 2, "Phase N's flags were not mostly in Qwen3.6's arms")
    first = DS.RUN_OF["S"]  # Phase S's first run, which got no verdicts, ran hotter than any other
    need(all(v < (0.07 if run == first else 0.05) for run, v in h["share_by_run"].items())
         and h["share"] == max(h["share_by_run"].values()) and 0 < h["arm_below"] <= h["single_below"] < 0.05,
         "the flagged samples are not a small part of each arm, at clocks within 5 % of the rest")
    up = lambda v: math.ceil(1000 * v) / 10  # a bound is rounded up
    first, *rest = flagged
    return (f"In all {len(h['runs'])} llama-server runs, nvidia-smi's software thermal slowdown flag stood in telemetry "
            f"samples, and its hardware thermal slowdown flag in {sum(h['hw'].values())} samples of Phases "
            f"{listed(h['hw'])}, all while requests ran and with no drop in the SM clock sampled there. Counting the "
            "requests the records hold (requests a crash cut off are not among them), the software flag stood while they "
            f"ran in {first[1]} samples of Phase {first[0]}'s run, "
            + listed(f"{v} of {k}'s" + (f" ({h['n_qwen36']} of them in Qwen3.6's arms)" if k == "N" else "")
                     + (f" ({h['by_run'][h['dirs'][k][0]]} of them in its first run)" if len(h["dirs"][k]) > 1 else "")
                     for k, v in rest)
            + f", and in none of {listed(f'{k}{APOS}s' for k in none)}. Samples under either flag were at most "
            f"{up(h['share'])} % of an arm's samples while those requests ran; in each arm their mean SM clock was no more "
            f"than {up(h['arm_below'])} % below that of its other samples, and single ones up to "
            f"{up(h['single_below'])} % below. The software flag also stood in {sum(v for _, v in crash)} samples between "
            "a crashed arm-run's last answered request and its Xid, in Phases A to F ("
            + listed(f"{k} {v}" for k, v in crash)
            + "). Which temperature raised either flag was not recorded (unregistered).")


def hhmm(iso: str) -> tuple[str, str]:
    d = datetime.datetime.fromisoformat(iso)
    return d.strftime("%H:%M:%S"), d.strftime("%Y-%m-%d")


# ---- the texts ------------------------------------------------------------------------------
def texts(run: Path, rep: str | None = None, more_text: str | None = None) -> dict[str, str]:
    report = ROOT / "analysis" / f"q_report_{run.name}.md"
    if rep is None:
        rep = report.read_text(encoding="utf-8")
    if more_text is None:
        more_text = (ROOT / "analysis" / f"q_more_{run.name}.md").read_text(encoding="utf-8")
    f, m, r, a = facts(rep), more(more_text), run_facts(run), activity(run)
    # the results subsection is dated: it counts the runs that existed at its date; the README counts them all
    then, nruns = vram_runs(DATE), vram_runs()
    need(then == 16, f"{then} runs read the memory temperature by {DATE}, not 16")
    need(nruns == 20, f"{nruns} runs read the memory temperature, not 20")
    need(m["vram"] == ("128", "128") and m["limits"] == ("128", "128") and a["sudo"] == "128",
         "the run's snapshots")
    g, rr, d = f["g"], f["r"], f["d"]
    ways = m["ways"]
    span = lambda i: (min(ways[k][i] for k in ways), max(ways[k][i] for k in ways))
    gs = (min(v[0] for v in g.values()), max(v[0] for v in g.values()))
    rspan = (min(v[0] for v in rr.values()), max(v[0] for v in rr.values()))
    need(min(span(i)[0] for i in (1, 2, 3)) == span(3)[0] and max(span(i)[1] for i in (1, 2, 3)) == span(1)[1],
         "the range of the gains by the other measures")
    mtp_ms = [float(v) for k, v in m["prompt_ms"].items() if k != "no speculation"]
    need(len(mtp_ms) == 5 and min(mtp_ms) > float(m["prompt_ms"]["no speculation"]), "prompt times")
    card = m["card"]
    d3 = [card[k][0] for k in ("depth 3", "depth 3, probabilistic")]
    other = [v[0] for k, v in card.items() if k not in ("depth 3", "depth 3, probabilistic")]
    need(min(d3) > 3 * max(other), "depth 3 is not the arms at the power cap far more often")
    capgap, first, empty = m["capgap"], m["first"], m["empty"]
    need(capgap[0] == capgap[2] and max(abs(float(capgap[1])), abs(float(capgap[3]))) <= 0.15
         and float(capgap[5]) - float(capgap[4]) <= 1,
         "depth 3's arm-runs mostly at the power cap were not within 0.15 % of its others at one clock")
    need(int(first[0]) < int(first[1]) and 0 < float(first[4]) < float(first[3]),
         "the first arm-run did not start cooler and run its first prompts faster")
    need(empty[1] == "6,400" and 0 < int(empty[2]) <= int(empty[0]), "the responses with no answer")
    hot = max(v[1] for v in card.values())
    slow = sum(v[2] for v in card.values())
    need(slow == 2 and card["no speculation"][2] == card["no speculation, seed 43"][2] == 1, "slowdown samples")
    need(all(float(d[k][0]) < 1 / 0.98 < float(d[k][2]) for k in ("D1", "D2")),
         "a D estimate is not under 2 % with its interval reaching past it")
    over = m["over_g2"]
    need(m["prob"][0] == over["depth 2, probabilistic"] and float(over["depth 2, probabilistic"]) > 1 / 0.98
         and all(float(v) < 1 for k, v in over.items() if k != "depth 2, probabilistic"),
         "weighted by tokens, probabilistic drafts at depth 2 are not the one arm past the margin")
    resp = m["responses"]
    mtp_names = ("depth 1", "depth 2", "depth 3", "depth 2, probabilistic", "depth 3, probabilistic")
    same = [int(resp[k][0]) for k in mtp_names]
    need(max(same) <= 2 and float(resp["no speculation"][1]) > max(float(resp[k][1]) for k in mtp_names),
         "MTP's responses do not mostly differ from no speculation's, or are not shorter")
    lengths = (min((resp[k][1] for k in mtp_names), key=float), max((resp[k][1] for k in mtp_names), key=float))
    acc, flags = m["accepted"], m["flags"]
    need(float(m["temp"]) < 1, "temperature 1 is not the slower")
    env_t, env_d = hhmm(r["env_date"])
    done_t, done_d = hhmm(r["complete"])
    merged_t, merged_d = hhmm(r["merged"][1])
    start_t, _ = hhmm(r["start"])
    kind = {k: v for k, v, _ in m["kinds"]}
    top, bottom = m["kinds"][:2], m["kinds"][-2:]
    need([k for k, *_ in top] == ["math", "code"] and [k for k, *_ in bottom] == ["brainstorming",
                                                                               "creative_writing"],
         "the kinds that gained most and least")

    out: dict[str, str] = {}
    res = [RESULTS + DATE]
    res.append(para(
        f"Run `results/{run.name}`, on main at {r['commit']}, after the load pilot `{PILOT}` on the same commit,",
        f"which the driver's control accepted (`q_control_check.txt`). The driver started at {start_t} on",
        f"{env_d}, wrote env.txt at {env_t} after its preflight, and `RUN_COMPLETE` at {done_t} on {done_d}. The",
        f"registration merged at {merged_t} on {merged_d} (+08:00, {r['merged'][0]}), before the first pilot chain.",
        f"Report: `analysis/q_report_{run.name}.md` (`analysis/q_report.py`), as first printed, by the program as",
        f"the note of {DATE} above left it ({FIXED_AT}). Figures the report does not print are",
        f"`analysis/q_more.py`'s (`analysis/q_more_{run.name}.md`), written after the report was printed; none of",
        "them is registered, nothing is judged on them, and what they give is marked (unregistered)."))
    res.append(para(
        "Two pilot chains ran. The first, from 14:00:35, found the host not quiet at each of its 30 checks, a",
        "shell running a wait loop, and started no pilot (`dir=none`). The chain log does not name the shell; by",
        "the chain scripts' headers and the raw records' commit it was the shell of the session that launched it: that",
        "chain was started as a systemd unit, so that shell was not among the processes the driver was started from,",
        "which `bench/quiet_host.py` leaves out.",
        "That is read as no pilot run, so no dated note preceded the second, from 14:33:06 on the same commit,",
        f"which wrote the pilot named above; it passed. The chain scripts and their logs are in `{CHAIN}`."))
    res.append(para(
        f"**Requests and crashes.** {r['requests']:,} of {r['requests']:,} requests counted: eight arms, eight",
        "blocks, 100 prompts, every arm-run at its first attempt, so both retry rounds had nothing to send. No",
        f"server crashed and nothing hung. {r['length']:,} responses reached the cap of 2,048 tokens and",
        f"{r['stop']:,} stopped. Requests not counted for their sampling: {f['not_counted']}; out of KN1:",
        f"{f['kn1_out']}; collapses by Phase P's detector: {f['collapses']}, so G and the setting were not computed",
        "again. The run's `kernel.log` reads `-- No entries --`. Before and after each arm-run nvidia-smi read a",
        "power limit and an enforced limit of 420 W (unregistered)."))
    res.append(para(
        f"**Known negatives.** All hold. KN1: {f['kn1'][0]} of {f['kn1'][1]} judged pairs of arm and prompt",
        f"differ (arm 8's {f['kn1_arm8'][1]}, described, also {f['kn1_arm8'][0]}). KN2: arm 2 against arm 1,",
        f"{f['kn2'][0]} ({f['kn2'][1]} to {f['kn2'][2]}). KN3: arm 8's texts equal Phase N's at {f['kn3'][1]} of",
        f"{f['kn3'][2]} judged prompts."))
    res.append(para(
        "**G** (99 %), each arm against no speculation:",
        "; ".join(f"{name}, {v[0]} ({v[1]} to {v[2]})" for name, v in g.items()) + ": each faster and eligible."))
    res.append(para(
        "**R** (one-sided t against ln(1/0.98), Holm at 0.025), each against depth 2 with greedy drafts:",
        "; ".join(f"{name}, {v[0]} (p {v[1]})" for name, v in rr.items()) + ": none shown more than 2 % faster."))
    res.append(para(
        "**D** (97.5 %), probabilistic against greedy drafts at the same depth: D1, depth 2,",
        f"{d['D1'][0]} ({d['D1'][1]} to {d['D1'][2]}), faster; D2, depth 3, {d['D2'][0]} ({d['D2'][1]} to",
        f"{d['D2'][2]}), faster."))
    res.append(para(
        "**Decision.** For requests at the file's default sampling, one at a time, thinking on, on prompts of",
        "Phase H's kind: depth 2 with greedy drafts stays, no other arm being shown more than 2 % faster."))
    res.append(para(
        "**Predictions.** Every scored one was correct: KN1, KN2, KN3, and G1 to G5 in their ranges and as more",
        "than 1 % faster. No setting and no D direction was predicted. The ranges came from the probe, whose task",
        "prompts are all among the run's 100 and whose timing part sent 20 of them, so they are partly in-sample."))
    res.append(para(
        f"**Described.** Arm 2's text differs from arm 1's in {f['seed'][0]} of {f['seed'][1]} pairs. Arm 8's",
        f"decode rate over Phase N's depth-2 arm's: {f['arm8'][0]} over {f['arm8'][1]} prompts, across two",
        "sessions, with no interval."))
    res.append(para(
        "**After the report** (unregistered). Every MTP arm was faster than no speculation at every one of the",
        f"100 prompts; depth 2's gain ran from {m['range'][0]} to {m['range'][1]} (median {m['range'][2]}), by",
        "kind of prompt from " + f"{m['kinds'][-1][1]} ({m['kinds'][-1][0].replace('_', ' ')}) to "
        f"{m['kinds'][0][1]} ({m['kinds'][0][0]}), and the correlation over prompts of the log of that gain with",
        f"the accepted share of drafted tokens was {m['corr']}. Counted with each request's prompt time, the five gains per prompt are",
        listed(ways[k][1] for k in ways) + "; all tokens over all decode time, " + listed(ways[k][2] for k in ways)
        + "; and all tokens over all prompt and decode time, " + listed(ways[k][3] for k in ways) + " (depths 1,",
        "2 and 3 with greedy drafts, then 2 and 3 probabilistic). Weighted by tokens, against depth 2 with greedy",
        f"drafts, as R compares, the others ran at {over['depth 1']} (depth 1), {over['depth 3']} (depth 3),",
        f"{over['depth 2, probabilistic']} (depth 2, probabilistic) and {over['depth 3, probabilistic']} (depth 3,",
        "probabilistic): one point estimate above 1.02, with no interval and no registered test (probabilistic over",
        f"greedy drafts at the same depth, weighted the same way: {m['prob'][0]} at depth 2, {m['prob'][1]} at depth",
        "3); R was registered",
        "and read on the per-prompt figure, on which no arm was shown more than 2 % faster. Median prompt time was",
        f"{m['prompt_ms']['no speculation']} ms without speculation and {min(mtp_ms):.1f} to {max(mtp_ms):.1f} ms",
        f"with MTP (median prompt {m['prompt_tokens']} tokens), and every MTP arm's mean prompt time was higher at",
        "all 100 prompts. Those times include llama-server's context checkpoints, on by default: each request copied",
        f"the recurrent state to host memory {DS.checkpoint_words()}.",
        f"At depth 2 the file's temperature ran at {m['temp']} of the rate at temperature 0 (arm",
        f"8, the same run), over different responses (drafted tokens accepted {acc['depth 2']} and",
        f"{acc['depth 2, temperature 0']})."))
    res.append(para(
        f"**Responses and limits.** Of the {empty[1]} responses, {empty[0]} reached the 2,048-token cap, and {empty[2]} of",
        "those gave no answer, all their tokens thinking (unregistered). MTP's text was no speculation's in every",
        "block at",
        f"{same[0]}, {same[1]} and {same[2]} of the 100 prompts with greedy drafts of depth 1, 2 and 3, and at",
        f"{same[3]} and {same[4]} with probabilistic ones of depth 2 and 3 (unregistered), so the rates compare",
        f"different responses; their median lengths were {lengths[0]} to {lengths[1]} tokens against",
        f"{resp['no speculation'][1]} without speculation and {resp['no speculation, seed 43'][1]} without it at",
        "seed 43 (unregistered), and none was graded. As registered, arms",
        "1 and 3 to 7 send seed 42 with every prompt, so their blocks repeat the same draws, and the intervals",
        "cover timing and prompts, not another seed. Every prompt follows the same one in every block, so every",
        "MTP arm's accepted drafts and rate, and any arm's text that depends on its predecessor, are for the",
        "file's order. The probe's test of that effect of a predecessor was uninformative by the rule written",
        "before it ran (its known positive failed); the registration above gives its readings beside that rule."))
    res.append(para(
        "**The card** (unregistered). While requests ran, the software power cap held in",
        f"{d3[0]} % of telemetry samples at depth 3 with greedy drafts and {d3[1]} % with probabilistic ones, and",
        f"in {min(other)} to {max(other)} % in the other six arms; the core stayed at or below {hot} °C.",
        f"nvidia-smi's software thermal slowdown flag stood in {flags[0]} samples while requests ran, one in each",
        f"arm without speculation, at core temperatures of {flags[2]} and {flags[3]} °C, and in {flags[4]} samples of",
        "the whole telemetry; no other slowdown flag stood. So depth 3's figures are of a",
        f"card at its 420 W limit part of the time. Within depth 3, {capgap[0]} of each arm's 8 arm-runs had the flag",
        "in over half of their samples while requests ran. Paired by prompt and averaged over the 100, their rates",
        f"differed from the same arm's others by {capgap[1]} % (greedy drafts) and {capgap[3]} % (probabilistic), and every depth-3",
        f"arm-run's mean graphics clock was {capgap[4]} to {capgap[5]} MHz, so this does not measure what the cap",
        "costs. In the last telemetry sample before the first request of the first arm-run (no speculation with seed",
        f"42) the core read {first[0]} °C, against {first[1]} to {first[2]} °C before those of the other 63; its first ten prompts ran {first[3]} % faster than",
        f"in the same arm's other blocks, its 100 prompts {first[4]} %. telemetry.csv records no power limit and no",
        "memory clock. No",
        f"memory temperature was read: all {m['vram'][1]} readings the run tried failed, as did every reading in",
        f"each of the {then} llama-server runs."))
    heat = heat_text(DS.heat(DATE))
    res.append(para(
        "**Heat across the phases** (unregistered). Read after Phase Q's report from every llama-server run's",
        "telemetry.", heat))
    jobs = listed(f"{name} ({t})" for name, t in a["jobs"])
    res.append(para(
        "**Activity on the host.** Read from the sessions' logs and the journal before the first report, and",
        "written to `ACTIVITY.txt`: between env.txt's date and `RUN_COMPLETE` the starting session made",
        f"{a['calls']} tool calls, both reading the chain's log, no subagent ran, and the operator sent",
        f"{a['messages']} messages, which it answered; no breach. Before the window it made {a['before'][0]}",
        f"reading calls, ending at {a['before'][1]}. The journal in the window shows {a['ssh'][0]} SSH logins of",
        f"the operator's account from one source, each disconnected ({a['ssh'][1]}), what ran in them not",
        f"recorded; the system jobs {jobs}; and {a['sudo']} sudo commands, all the runner's VRAM temperature",
        "reading. It shows no failed login, out-of-memory kill, NVRM or Xid line, segmentation fault, suspend or",
        "thermal message. `HOST_ACTIVITY.txt` found no waiting, following or looping process outside the",
        "driver's tree at the end of the run."))
    res.append(para(
        "**Deviations from Phase Q's registration.** None in how the run was made. The report's program was",
        f"changed before its first report, as the note of {DATE} above says."))
    out["PREREGISTRATION.md, the results"] = "\n\n".join(res)

    sec = [README_HEADING]
    sec.append(para(
        "Every phase before this one that sent requests sent temperature 0. The new file's GGUF sets the",
        "server's default sampling to temperature 1.0, top_k 20 and top_p 0.95, and llama.cpp adds min_p 0.05.",
        "Phase Q ran that file on Phase N's build, upstream llama.cpp at 4897f0762. Seven arms ran at that",
        "sampling: no speculation with seed 42 and again with seed 43, and, with seed 42, MTP at depths 1, 2 and 3",
        "with greedy drafts (llama.cpp's default: the draft's most probable token) and at depths 2 and 3 with",
        "probabilistic ones (`--spec-draft-sampling probabilistic`: the draft is sampled and the model verifies it",
        "by rejection sampling). An eighth ran depth 2 with greedy drafts at temperature 0, as Phase N sent it.",
        "Phase H's 100 prompts, streamed, responses of up to 2,048 tokens,",
        "thinking on, one request at a time, eight blocks, at stock clocks and 420 W."))
    rows_ = ["| arm | decode rate over no speculation's (99 %) | over depth 2 with greedy drafts |", "|---|---|---|"]
    for name, v in g.items():
        rows_.append(f"| {name} | {v[0]} ({v[1]} to {v[2]}) | {rr[name][0] if name in rr else '–'} |")
    sec.append(table(*rows_))
    sec.append(para(
        f"All {r['requests']:,} requests counted, none crashed, and the three known negatives held: every arm",
        f"gave a prompt the same text in every block; without speculation seed 43 ran at {f['kn2'][0]} times seed",
        f"42's rate, its 99 % interval ({f['kn2'][1]} to {f['kn2'][2]}) holding 1; and the temperature 0 arm's",
        f"texts equalled Phase N's at all {f['kn3'][2]} prompts. Depth 2 with",
        "greedy drafts stays, for requests at this sampling, one at a time, thinking on, on prompts of Phase H's",
        "kind: no other arm was shown more than 2 % faster than it. Probabilistic drafts were faster than greedy",
        f"ones at the same depth (97.5 %), {d['D1'][0]} ({d['D1'][1]} to {d['D1'][2]}) at depth 2 and",
        f"{d['D2'][0]} ({d['D2'][1]} to {d['D2'][2]}) at depth 3: both point estimates are under 2 %, and both",
        "intervals reach past it. Every prediction scored was correct; the ranges were set from a probe that used",
        "some of the run's prompts, so they are partly in-sample."))
    sec.append(para(
        "These figures weigh each prompt the same and count decoding alone. Counted with prompt processing, or",
        f"weighted by tokens, the gains over no speculation are {span(3)[0]} to {span(1)[1]} (unregistered).",
        f"Weighted by tokens, probabilistic drafts ran at {m['prob'][0]} times the rate of greedy ones at depth 2",
        f"and {m['prob'][1]} at depth 3 (unregistered). Against depth 2 with greedy drafts, the rule's comparison,",
        "only probabilistic drafts at depth 2 are above the 2 % margin weighted by tokens. That is a point estimate",
        "with no registered test, and the rule was read per prompt."))
    sec.append(para(
        "The arms' responses differ: MTP's text was no speculation's at no more than",
        f"{max(same)} of the 100 prompts in any arm (unregistered), and no response was graded. {empty[2]} of the",
        f"{empty[1]} responses gave no answer, all 2,048 tokens spent thinking."))
    sec.append(para(
        "The table's arms, and the no-speculation arm they are compared with, sent seed 42 with every prompt,",
        "so their blocks repeat the same draws: the intervals cover timing and prompts, not another seed. Every",
        "block sent the prompts in the file's order, so the MTP arms' accepted drafts and rates, and any arm's",
        "text that depends on the request before, are for that order. The probe's test of that effect was",
        "uninformative by its own rule."))
    sec.append(para(
        f"MTP made prompt processing longer at every prompt: {min(mtp_ms):.1f} to {max(mtp_ms):.1f} ms against",
        f"{m['prompt_ms']['no speculation']}, median (unregistered). Depth 2's gain ran from {m['range'][0]} to",
        f"{m['range'][1]} by prompt, none slower; math and code gained most ({kind['math']} and {kind['code']})",
        f"and brainstorming and creative writing least ({kind['brainstorming']} and {kind['creative_writing']});",
        "the gain followed the share of drafted tokens accepted (unregistered). Depth 3 ran at the card's",
        f"software power cap in {d3[0]} % (greedy) and {d3[1]} % (probabilistic) of samples while requests ran,",
        f"against {min(other)} to {max(other)} % in the other arms; its arm-runs with the flag in most samples ran",
        "on average within 0.15 % of its others, at the same mean graphics clock to within 1 MHz, so this does not",
        "measure what the cap costs (unregistered). At temperature 0 in the same run",
        f"depth 2 ran faster: at the file's temperature it was {m['temp']} of that rate, over different responses",
        "(unregistered)."))
    sec.append(para(
        "These rates were measured at stock clocks, so they are not comparable with Phases A to F.",
        f"[Verdicts and caveats]({PREREG_ANCHOR}), [report](analysis/q_report_{run.name}.md), [raw",
        f"data](results/{run.name})."))
    out["docs/phases/q.md, the Phase Q section"] = "\n\n".join(sec)

    out["docs/findings.md, what it found, Phase Q"] = para(
        "**At the file's default sampling, depth 2 with greedy drafts stays.** At temperature 1.0, top_k 20,",
        "top_p 0.95 and min_p 0.05, with one request at a time, thinking on, on prompts of Phase H's kind, MTP decoded",
        f"{gs[0]} to {gs[1]} times as fast as without speculation, at depths 1 to 3 with",
        "greedy drafts and at 2 and 3 with probabilistic ones; no arm was shown more than 2 % faster than depth 2",
        "with greedy drafts",
        f"(the others ran at {rspan[0]} to {rspan[1]} times its rate), though probabilistic drafts were faster",
        f"than greedy ones, {d['D1'][0]} times as fast at depth 2 and {d['D2'][0]} at depth 3. The arms' responses",
        f"differ, so these rates compare different text. Measured at stock clocks. [Q]({ANCHOR})",
        initial="- ", indent="  ")
    out["docs/phases/README.md, the row of phases, Phase Q"] = (
        f"| [Q]({ANCHOR}) | What does MTP gain at the file's default sampling, at which depth, and with greedy or "
        f"probabilistic drafts? | {gs[0]} to {gs[1]} times the rate without speculation. Depth 2 with greedy drafts "
        f"stays (one request at a time, thinking on, prompts of Phase H's kind): no other arm shown more than 2 % "
        f"faster; probabilistic drafts {d['D1'][0]} times as fast as greedy "
        f"at depth 2 and {d['D2'][0]} at depth 3. |")
    now = heat_text(DS.heat(), ("R", "V"), ("S",))
    need(now.startswith("In all "), "the heat text's opening")
    now = "On the first host, in all " + now[len("In all "):]
    # Phase T's host sampled with NVML, its reasons bits being nvidia-smi's clocks_event_reasons
    t_bits = [json.loads(x)["gpu"]["reasons"] for x in
              (DS.RES / DS.RUN_OF["T"] / "watch.jsonl").read_text(encoding="utf-8").splitlines()]
    t_sw, t_hw = (sum(bool(b & m) for b in t_bits) for m in (0x20, 0x40))
    need(t_sw > 0 and t_hw == 0, "Phase T's slowdown flags are not as the text says")
    need(not any(b & 0x88 for b in t_bits), "a power brake or a hardware slowdown in Phase T")
    now += (f" On the second host, in Phase T, the software flag stood in {t_sw} of {len(t_bits):,} samples and the "
            "hardware flag in none (unregistered).")
    out["docs/limitations.md, not covered: memory temperature"] = para(
        "The card's memory temperature. Every reading of it that the llama-server runs tried failed",
        f"(`OSError: [Errno 22]`), in all {nruns} of them, so how hot the GDDR6X ran is not known. Phase T's driver,",
        "on the second host, ran without root, as registered, and did not try.",
        now[0].upper() + now[1:],
        initial="- ", indent="  ")
    out["docs/xid_findings.md, Phase Q"] = para(
        "Phase Q, at stock clocks and the default `-ub`, on upstream 4897f0762 with Phase H's prompts,",
        f"{r['default']:,} requests at the file's default sampling and {r['t0']} at temperature 0, had no crash",
        f"in its run ({r['requests']:,} requests), and the run's kernel log",
        f"holds no Xid line (PREREGISTRATION.md, \"Phase Q results, {DATE}\").")
    return LY.place(out)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("usage: q_results.py results/q1_<stamp>")
    run = Path(argv[0])
    run = run if run.is_absolute() else ROOT / run
    for name, text in texts(run).items():
        print(f"<!-- {name} -->\n{text}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
