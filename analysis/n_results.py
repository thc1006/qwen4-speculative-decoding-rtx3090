"""Phase N's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase N results" subsection and Phase N's
parts of the documents (its page, its row in the table of phases and its item in
"What it found"), from three sources: the run's committed report
(analysis/n_report_<run>.md, which analysis/n_report.py reproduces byte for
byte from the run's directory), the run's own files (its grades, records and
env.txt, and the two load pilots' kernel logs) and Phase N's registration.
Every figure comes from them, and so does every direction and verdict word:
where a sentence's shape assumes a direction or a verdict, the script checks
the figures against it and stops when they do not fit, rather than print a
sentence the data do not support.

Phase N takes no decision: nothing here says more than the registered verdicts
and what the registration's "Decision" has the README report. What the report
describes and does not judge is labelled so.

tests/test_n_results.py holds each committed text to this output byte for byte.

    python3 analysis/n_results.py results/n1_20261216_103002
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import textwrap
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import layout as LY  # noqa: E402

DATE = "2026-12-16"
RESULTS = "### Phase N results, "
README_HEADING = "# N: Qwen4 against Qwen3.6 on one build"
ANCHOR = "#n-qwen4-against-qwen36-on-one-build"
FIRST_PILOT = "results/pilot/nload_20261215_182733"
PILOT = "results/pilot/nload_20261215_215608"
# the pull requests merged after the run that changed bench/retest_runner.py, as of RUNNER_AS_OF, so that the report's
# note under its title says the runner that ran is not the tree's (tests/test_n_results.py reads them from the history,
# up to that commit, in a full clone)
RUNNER_CHANGED_AFTER = (("#66", "which changed how the runner stops servers"),
                        ("#68", "which added Phase P's arm-runs to it"),
                        ("#73", "which changed how it starts and stops servers"))
RUNNER_AS_OF = ("2026-12-23", "f17b94e")   # the date the sentence is read at, and main then (PR #73's merge)
CHAIN = "results/chain_n_20261215"
ERRATUM = "### Erratum to Phase N's build record, "
ERRATUM_DATE = "2026-12-17"
UNIT = re.compile(r"(\d) (W|MHz|ms|s|h|%|MiB|GB|tokens\b)")
B36, B4 = NP.arm("qwen36", 0), NP.arm("qwen4", 0)
NAME = {NP.arm(m, d): (NP.NAME[m] + (" without speculation" if d == 0 else f" at depth {d}"))
        for m in NP.MODELS for d in (0, *NP.DEPTHS)}
CAP = NP.CAP


def need(ok: bool, why: str) -> None:
    """The words printed assume this; when the figures do not fit them, stop."""
    if not ok:
        raise SystemExit(f"n_results: the text does not fit the data: {why}")


def para(*sentences: str, initial: str = "", indent: str = "") -> str:
    """Sentences joined and wrapped at 78 columns; no line may start what Markdown reads as a list,
    heading, table row or quote."""
    text = UNIT.sub("\\1\x00\\2", " ".join(sentences))
    text = textwrap.fill(text, 78, initial_indent=initial, subsequent_indent=indent,
                         break_long_words=False, break_on_hyphens=False).replace("\x00", " ")
    for line in text.split("\n")[1:]:
        s = line[len(indent):]
        need(not re.match(r"(- |\* |\+ |\d+[.)] |#{1,6} |\||>)", s), f"a wrapped line reads as Markdown: {s[:30]!r}")
    return text


def listed(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def n(x: int) -> str:
    return f"{x:,}"


# ---- the report -----------------------------------------------------------------------
def facts(rep: str) -> dict:
    """The figures the documents quote, as the report prints them."""
    f: dict = {}

    def one(pat: str, text: str = rep):
        m = re.search(pat, text, re.M)
        need(m is not None, f"the report has no line matching {pat[:70]!r}")
        return m

    f["run"] = one(r"^# Phase N, (\S+): (\d+) of (\d+) requests counted$").groups()
    f["gated"] = "\nNo verdicts" in rep
    f["missing"] = int(one(r"^- requests with no counted attempt after both retry rounds: (\d+)").group(1))
    f["left_out"] = one(r"^- prompts left out for .*?: (.*)$").group(1)
    f["crashes"] = re.findall(r"^- (\S+): P (\d+), D (\d+), O (\d+), unreadable \(baseline\) (\d+)$", rep, re.M)
    f["rule"] = re.findall(r"^- (\S+) against (\S+): (\d+) own crashes against the baseline's (\d+); .*: (FAILING|not failing)$",
                           rep, re.M)
    f["xid"] = one(r"^Every Xid line in kernel\.log: (.*)$").group(1)
    f["kn"] = one(r"^- (holds|fails|not judged): (\d+) of (\d+) judged pairs of arm and prompt differ").groups()
    rows = re.findall(r"^\| (Q1|Q2|the choice|Q3|Q4): (.*?) \| (\d+) \| (\d+) \| ([0-9.]+) \| ([0-9.]+) to ([0-9.]+) "
                      r"\(([0-9.]+) %\) \| [0-9.]+ \| (.*?) \|$", rep, re.M)
    f["rows"] = {(q, lab): {"prompts": int(p), "blocks": int(b), "m": m, "lo": lo, "hi": hi, "level": lv, "v": v}
                 for q, lab, p, b, m, lo, hi, lv, v in rows}
    f["setting"] = dict(re.findall(r"^- (Qwen3\.6|Qwen4): eligible depths .*?; setting (.*)$", rep, re.M))
    f["both"] = one(r"^- Q1 and Q3 together: (.*)$").group(1)
    f["preds"] = dict(re.findall(r"^- (\d), [^:]*: (.*)$", rep[rep.index("## Predictions"):rep.index("## Described")], re.M))
    f["pooled"] = {lab: (pp, po) for lab, pp, po in
                   re.findall(r"^- (?:Q\d|the choice): (.*?): per prompt ([0-9.]+), pooled ([0-9.]+) over \d+ request pairs$",
                              rep, re.M)}
    f["first_k"] = dict(re.findall(r"^- (Q1|Q3): .*?: ([0-9.]+) \([0-9.]+ to [0-9.]+, 95\.00 %\), \d+ prompts$",
                                   rep[rep.index("### Over the first k"):rep.index("### Each arm's requests")], re.M))
    f["arm"] = {a: {"tokens": int(t), "cap": int(c)} for a, t, c in
                re.findall(r"^- (\S+): \d+ counted requests; tokens median (\d+), (\d+) reached 2,048;", rep, re.M)}
    f["accepted"] = {a: s for a, s in re.findall(r"^- (\S+): .*?\n(?:  - .*\n)*?  - drafted tokens accepted: \d+ of \d+ "
                                                  r"\(([0-9.]+)\)$", rep, re.M)}
    f["step"] = {a: (t, c) for a, t, c in re.findall(r"^- (\S+): ([0-9.]+) tokens a verification step, a step costing "
                                                     r"([0-9.]+) times", rep, re.M)}
    f["same"] = {a: int(k) for a, k in re.findall(r"^- (\S+): the same text as \S+ in every block in (\d+) of 100 prompts$",
                                                  rep, re.M)}
    f["no_answer"] = {a: int(k) for a, k in re.findall(r"^- (\S+): \d+ counted requests;.*?to the first answer chunk "
                                                       r"[0-9.]+ \((\d+) with none\)", rep, re.M)}
    f["grades"] = {a: tuple(int(x) for x in g) for a, *g in re.findall(
        r"^- (\S+): GSM8K strict (\d+) and lenient (\d+) of (\d+), .*?; HumanEval passed (\d+) of (\d+),", rep, re.M)}
    f["phase_i"] = {a: m for a, m in re.findall(r"^- (\S+) against \S+: ([0-9.]+) \([0-9.]+ to [0-9.]+, 95\.00 %\), 100 "
                                                r"prompts$", rep[rep.index("### Each Qwen4 arm against Phase I"):], re.M)}
    f["power"] = {a: (int(k), int(t)) for a, k, t in re.findall(r"^- (\S+): SM \d+ MHz, \d+ W, power cap in (\d+) of (\d+) "
                                                                 r"samples", rep, re.M)}
    f["bpw"] = {m: dict(x.rsplit(" ", 1) for x in rest.split("; ")) for m, rest in
                re.findall(r"^- (Qwen3\.6|Qwen4): (MTP layer .*)$", rep, re.M)}
    return f


def run_facts(run: Path) -> dict:
    """What the run's own files give: its start and end, its commit, the cap's part in the grades, and the two
    pilots' NVRM lines."""
    r: dict = {}
    env = (run / "env.txt").read_text(encoding="utf-8")
    r["env_date"] = re.search(r"^date: (\S+)$", env, re.M).group(1)
    r["commit"] = re.search(r"^git: ([0-9a-f]{40}) 0 modified tracked files$", env, re.M).group(1)
    # the run's manifest: the harness commit whose bench/retest_runner.py it records the sha256 of
    man = json.loads((run / "sq1" / "manifest.json").read_text(encoding="utf-8"))
    r["manifest_runner"] = (man["harness_tree_sha"]["sha"], man["runner_sha256"])
    r["done"] = (run / "RUN_COMPLETE").read_text(encoding="utf-8").strip()
    r["retries"] = [(run / f"retries_{k}.txt").read_text(encoding="utf-8") for k in (1, 2)]
    rows = {}
    for f in sorted((run / "sq1").glob("*__rep*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        for x in rec["rows"]:
            rows[(rec["arm"], rec["repeat"], x["tag"], x["attempt"])] = x
    grades = json.loads((run / "n_grade.json").read_text(encoding="utf-8"))["graded"]
    r["he_fail"], r["he_fail_cap"], r["g8_miss"], r["g8_miss_cap"] = {}, {}, {}, {}
    for a in NP.ARMS:
        mine = [(g, rows[(g["arm"], g["block"], g["tag"], g["attempt"])]) for g in grades if g["arm"] == a]

        def at_cap(row):
            return row["predicted_n"] == CAP and not (row.get("content") or "").strip()
        fails = [(g, x) for g, x in mine if g["kind"] == "humaneval" and not g["passed"]]
        r["he_fail"][a] = len(fails)
        r["he_fail_cap"][a] = sum(at_cap(x) and g.get("why") == "no Python block" for g, x in fails)
        miss = [(g, x) for g, x in mine if g["kind"] == "gsm8k" and not g["lenient"]]
        r["g8_miss"][a] = len(miss)
        r["g8_miss_cap"][a] = sum(at_cap(x) for g, x in miss)
    r["code_cap"] = {a: sum(x["predicted_n"] == CAP for (arm, _, tag, _), x in rows.items() if arm == a and tag.endswith("_code"))
                     for a in NP.ARMS}
    code: dict = {}
    for (arm, _, tag, _), x in rows.items():
        if tag.endswith("_code"):  # the HumanEval prompts
            code.setdefault((arm, tag), []).append((x.get("content"), x.get("reasoning_content")))
    r["code_alike"] = (len(code), sorted({(len(v), len(set(v))) for v in code.values()}))
    r["chain"] = {}
    for d in sorted((ROOT / CHAIN).glob("chain_n*_2026*")):
        log = (d / "chain.log").read_text(encoding="utf-8")
        m = re.match(r"\[(\S+ \S+)\] chain start in \S+ at ([0-9a-f]{40})", log)
        need(m is not None, f"{d.name}'s chain log has no start line")
        done = re.search(r"\] done \((?:pilot|n1) rc=(\d+)\)$", log.rstrip("\n"))
        need(done is not None, f"{d.name}'s chain log has no end line")
        used = re.search(r"\] memory \(start\): .*?/tmp used (\d+) MiB$", log, re.M)
        r["chain"][d.name] = (m.group(1), m.group(2), int(done.group(1)), "REFUSED: the runner's tests do not pass" in log,
                              int(used.group(1)) if used else None)
    r["nvrm"] = {p: sum("NVRM" in x for x in (ROOT / p / "kernel.log").read_text(encoding="utf-8").splitlines())
                 for p in (FIRST_PILOT, PILOT)}
    r["oom"] = sum("NVRM" in x and "Out of memory" in x
                   for x in (ROOT / FIRST_PILOT / "kernel.log").read_text(encoding="utf-8").splitlines())
    return r


def row(f: dict, q: str, a: str, b: str) -> dict:
    lab = f"{a} against {b}" if q != "Q4" else f"{a} over {b}"
    key = next((k for k in f["rows"] if k[0] == q and k[1].startswith(lab)), None)
    need(key is not None, f"the report has no {q} row {lab}")
    return f["rows"][key]


def interval(x: dict) -> str:
    return f"{x['m']} ({x['lo']} to {x['hi']})"


# ---- the texts ------------------------------------------------------------------------
def texts(run: Path, rep: str | None = None) -> dict[str, str]:
    """{where: text} for every part of the documents that states Phase N's results; `rep` stands in for the
    committed report's text (the tests' doctored reports)."""
    report = ROOT / "analysis" / f"n_report_{run.name}.md"
    need(report.is_file(), f"no committed report {report.name}")
    rep = report.read_text(encoding="utf-8") if rep is None else rep
    f, r = facts(rep), run_facts(run)
    name, counted, total = f["run"]
    need(name == run.name, "the report is of another run")
    a2_36, a3_36, a2_4, a3_4 = NP.arm("qwen36", 2), NP.arm("qwen36", 3), NP.arm("qwen4", 2), NP.arm("qwen4", 3)

    # ---- what every text leans on
    need(not f["gated"], "the report gives no verdicts")
    need(counted == total == "3600" and f["missing"] == 0 and f["left_out"] == "none" and r["retries"] == ["", ""],
         "not every request counted at its first attempt")
    need(all(x[1:] == ("0", "0", "0", "0") for x in f["crashes"]) and len(f["crashes"]) == 6 and f["xid"] == "0",
         "a crash or an Xid line")
    need(len(f["rule"]) == 4 and all(x[2:] == ("0", "0", "not failing") for x in f["rule"]), "an arm fails the crash rule")
    need(f["kn"] == ("holds", "0", "600"), "the known negative does not hold with no pair differing")
    q1 = row(f, "Q1", B4, B36)
    q2 = {a: row(f, "Q2", a, B36 if a.endswith(NP.SUFFIX36) else B4) for a in (a2_36, a3_36, a2_4, a3_4)}
    ch36, ch4 = row(f, "the choice", a2_36, a3_36), row(f, "the choice", a2_4, a3_4)
    q3, q4 = row(f, "Q3", a2_4, a2_36), row(f, "Q4", a2_4, B4)
    need(q1["v"] == "slower" and float(q1["hi"]) < 1, "Q1: Qwen4 not shown slower")
    need(all(x["v"] == "faster" and float(x["lo"]) > NP.WORTH for x in q2.values()), "Q2: a depth not eligible")
    need(ch36["v"] == ch4["v"] == "not shown more than 2 % slower", "the choice: depth 2 shown more than 2 % slower")
    need(f["setting"] == {"Qwen3.6": "MTP at depth 2", "Qwen4": "MTP at depth 2"}, "a setting is not depth 2")
    need(q3["v"] == "slower" and float(q3["hi"]) < 1 and f["both"] == "slower", "Q3: Qwen4 not shown slower at the settings")
    need(q4["v"] == "smaller" and float(q4["hi"]) < 1, "Q4: Qwen4's gain not shown smaller")
    need(all(x["prompts"] == 100 and x["blocks"] == 6 for x in f["rows"].values()), "a comparison lost a prompt or block")
    # the predictions as the report scores them
    p = f["preds"]
    need(p["1"].startswith("correct: 0 of 600") and "within 1.39 to 1.49: correct" in p["2"]
         and "within 1.30 to 1.62: correct" in p["2"] and p["3"].endswith("within 0.92 to 1.07: correct")
         and re.search(r"outside [0-9.]+ to [0-9.]+: wrong$", p["4"]) and re.search(r"within [0-9.]+ to [0-9.]+: correct$", p["5"])
         and p["6"].startswith("nothing to score"), "the predictions are not scored as the text says")
    # the registered ranges, as the report quotes them
    r4 = re.search(r"outside ([0-9.]+) to ([0-9.]+): wrong$", p["4"]).groups()
    r5 = re.search(r"within ([0-9.]+) to ([0-9.]+): correct$", p["5"]).groups()
    low5 = Decimal(r5[0])
    edge = low5 - Decimal("0.005")                   # the lowest estimate that rounds to the range's low end
    need(Decimal(q4["m"]) >= edge and Decimal(q4["m"]) - edge < Decimal("0.01"), "prediction 5 is not near its edge")
    # lengths: Qwen3.6's responses longer at every depth; first-k in Q1's and Q3's direction
    ar = f["arm"]
    l36 = [ar[NP.arm("qwen36", d)] for d in (0, *NP.DEPTHS)]
    l4 = [ar[NP.arm("qwen4", d)] for d in (0, *NP.DEPTHS)]
    need(min(x["tokens"] for x in l36) > max(x["tokens"] for x in l4) and min(x["cap"] for x in l36) > max(x["cap"] for x in l4),
         "Qwen3.6's responses are not the longer at every depth")
    need(all(float(f["first_k"][q]) < 1 for q in ("Q1", "Q3")), "the first k tokens do not keep Q1's and Q3's direction")
    # the grades: every Qwen3.6 HumanEval failure a response cut at the cap with no answer text, Qwen4's none
    for a in NP.ARMS:
        g = f["grades"][a]
        need(g[3] + r["he_fail"][a] == g[4] == 60 and g[2] == 60 and g[1] + r["g8_miss"][a] == 60,
             f"{a}'s grades are not the run's")
    need(all(r["code_cap"][a] > r["code_cap"][b] for a in (B36, a2_36, a3_36) for b in (B4, a2_4, a3_4)),
         "Qwen3.6's code responses do not reach the cap more often")
    need(all(r["he_fail"][a] == r["he_fail_cap"][a] and r["he_fail"][a] > 0 for a in NP.ARMS if a.endswith(NP.SUFFIX36))
         and all(r["he_fail"][a] == 0 for a in NP.ARMS if a.endswith(NP.SUFFIX4)),
         "a HumanEval failure is not a response cut at the cap, or a Qwen4 response fails")
    need(all(r["g8_miss"][a] == r["g8_miss_cap"][a] for a in NP.ARMS), "a GSM8K miss is not a response cut at the cap")
    need(r["code_alike"] == (10 * len(NP.ARMS), [(6, 1)]), "a HumanEval prompt was not answered alike in every block")
    need(r["g8_miss"][a3_36] > 0 and not any(r["g8_miss"][a] for a in NP.ARMS if a != a3_36),
         "a GSM8K miss in another arm than Qwen3.6's depth 3")
    # the power cap: Qwen3.6's MTP arms at the cap in all but a few samples, every Qwen4 arm in fewer than a third
    pw = f["power"]
    need(all(pw[a][0] > 0.99 * pw[a][1] for a in (a2_36, a3_36)) and all(pw[a][0] < pw[a][1] / 3 for a in NP.ARMS
                                                                           if a.endswith(NP.SUFFIX4)),
         "the power cap in the decode samples is not as the text says")
    ch = r["chain"]
    need(list(ch) == ["chain_n1_20261216_103002", "chain_npilot_20261215_182633", "chain_npilot_20261215_192856",
                      "chain_npilot_20261215_215338"], "the chains are not the four the text names")
    c_run, c_first, c_refused, c_pilot = (ch[k] for k in ch)
    need(r["manifest_runner"][0] == r["commit"], "the manifest's harness commit is not the run's")
    need(rep.splitlines()[1] == "- the runner that ran is not byte-identical to bench/retest_runner.py in this tree",
         "the line under the report's title is not the runner's note")
    need(c_run[1] == c_pilot[1] == r["commit"] and c_first[1] == c_refused[1] != r["commit"]
         and (c_first[2], c_refused[2], c_pilot[2], c_run[2]) == (0, 1, 0, 0) and c_refused[3]
         and not (c_first[3] or c_pilot[3] or c_run[3]), "the chains' commits and ends are not as the text says")
    tmp = [c[4] for c in (c_refused, c_pilot, c_run)]
    need(c_first[4] is None and all(x is not None and x < 1024 for x in tmp),
         "the chains after the first do not log a scratch file system of under 1 GiB")
    need(r["nvrm"][PILOT] == 0 and r["nvrm"][FIRST_PILOT] == r["oom"] > 0, "the pilots' kernel logs are not as the text says")

    out: dict[str, str] = {}
    fails36 = [r["he_fail"][a] for a in (B36, a2_36, a3_36)]
    lens = (f"{listed(n(x['tokens']) for x in l36)} tokens for Qwen3.6 without speculation and at depths 2 and 3, "
            f"{listed(n(x['tokens']) for x in l4)} for Qwen4; {listed(str(x['cap']) for x in l36)} of each Qwen3.6 "
            f"arm's 600 responses reached {n(CAP)} tokens, {listed(str(x['cap']) for x in l4)} of Qwen4's")
    res = [RESULTS + DATE]
    res.append(para(
        f"Run `results/{run.name}`, on main at {r['commit'][:7]}, after the load pilot `{PILOT}` on the same commit,",
        "which the driver's control accepted (`n_control_check.txt`). The driver wrote env.txt at",
        f"{r['env_date'][11:19]} on {r['env_date'][:10]} and `RUN_COMPLETE` at",
        f"{r['done'][11:19]}; its chain started it at {c_run[0][11:]}. Report: `analysis/n_report_{run.name}.md` (`analysis/n_report.py`, which reproduces it",
        "byte for byte from the run's directory). The note under its title, that the runner that ran is not",
        f"byte-identical to bench/retest_runner.py in this tree, refers, as of {RUNNER_AS_OF[0]}, to",
        f"{listed(f'PR {x}' for x, _ in RUNNER_CHANGED_AFTER)},",
        f"merged after the run: {'; '.join(f'PR {x}, {w}' for x, w in RUNNER_CHANGED_AFTER)}; the run's manifest",
        f"records the sha256 of bench/retest_runner.py at {r['manifest_runner'][0][:7]}. Grades: the run's `n_grade.json` (`analysis/n_grade.py`, after the",
        "run). The run gives verdicts."))
    res.append(para(
        f"Three pilot chains ran before it. The first, on {c_first[1][:7]} from {c_first[0][11:]} on",
        f"{c_first[0][:10]}, wrote `{FIRST_PILOT}`, which passed its control; its `kernel.log` holds",
        f"{r['nvrm'][FIRST_PILOT]} NVRM lines, each a `NV_ERR_NO_MEMORY` failure. At the time about 14 GB of agents'",
        "copies of the repository were in the scratch directory, a tmpfs held in the host's memory. The second, on",
        "the same commit, stopped at the driver's preflight before any request: a test of the runner's suite failed",
        "because the first pilot's directory existed in the working tree (fixed in PR #60). The third, on the run's",
        f"commit, wrote `{PILOT}`, the pilot the run names; its `kernel.log` holds {r['nvrm'][PILOT]} NVRM lines. The",
        "copies had been removed before the second chain: it, the third and the run's chain logged `/tmp`, which",
        f"holds the scratch directory, with {listed(str(x) for x in tmp)} MiB in use when they started. The third",
        "pilot, the next to send requests after the removal, logged no NVRM line; no other test of the cause was",
        "made. The first pilot is kept as the record of those lines. The chain",
        f"scripts and their logs are in `{CHAIN}`."))
    res.append(para(
        f"**Requests and crashes.** {n(int(counted))} of {n(int(total))} requests counted: six arms, six blocks,",
        "100 prompts, each at its first attempt, so both retry rounds had nothing to send, and no prompt was left",
        "out by the 32-token or ending rule. No server crashed and nothing hung: no P, D or O crash in any arm, and",
        "`kernel.log` holds no Xid line. The crash rule finds none of the four MTP arms failing (each 0 own",
        "crashes against its own baseline's 0)."))
    res.append(para(
        "**Known negative.** It holds: of the 600 pairs of arm and prompt, each judged on its six blocks, none",
        "had a text, reasoning or answer that differed between blocks."))
    res.append(para(
        f"**Q1.** Qwen4 without speculation against Qwen3.6 without speculation: {interval(q1)}, 95 %: Qwen4's",
        "file is slower."))
    res.append(para(
        "**Q2** (98.75 %). Against its own model's no speculation: Qwen3.6 at depth 2",
        f"{interval(q2[a2_36])}, at depth 3 {interval(q2[a3_36])}; Qwen4 at depth 2 {interval(q2[a2_4])}, at depth 3",
        f"{interval(q2[a3_4])}. Every depth is faster and eligible. Depth 2 over depth 3, its upper bound one-sided",
        f"97.5 %: Qwen3.6 {interval(ch36)}, Qwen4 {interval(ch4)}; neither is shown more than 2 % slower, so by",
        "Phase A's rule both settings are depth 2."))
    res.append(para(
        f"**Q3.** Qwen4 at depth 2 against Qwen3.6 at depth 2: {interval(q3)}, 95 %: Qwen4's file is slower.",
        "With Q1 that reads, as registered, as Qwen4's file slower than Qwen3.6's both without speculation and at",
        "their settings, on this host and build. The settings were chosen on this run's data, which favours the",
        "arm chosen; Q3 is read with that in mind."))
    res.append(para(
        f"**Q4.** Qwen4's gain at depth 2 over Qwen3.6's: {interval(q4)}, 95 %: Qwen4's gain is smaller. It",
        "compares these two files' MTP layers, which unsloth quantised differently, not the two models' heads at",
        "equal precision. The two gains are over responses of different lengths, and a response's first token",
        "belongs to no step, so it weighs more in a short response's rate than in a long one's."))
    res.append(para(
        "**What Q1 and Q3 compare.** Each is a decode rate over each model's own responses, which differ in text and",
        f"length. Median response length: {lens}. Over the first k tokens of both responses, k the fewer either",
        f"generated (described): Q1 {f['first_k']['Q1']}, Q3 {f['first_k']['Q3']}, the same direction. Qwen3.6's file",
        "decodes each token faster here, and its responses are longer. Of each arm's 600 responses, Qwen3.6's had",
        f"no answer chunk in {listed(str(f['no_answer'][a]) for a in (B36, a2_36, a3_36))}, Qwen4's in",
        f"{listed(str(f['no_answer'][a]) for a in (B4, a2_4, a3_4))}. No end-to-end time is judged. The two files spend their",
        f"bits differently: routed experts {f['bpw']['Qwen3.6']['routed experts']} bits per weight in Qwen3.6's file",
        f"and {f['bpw']['Qwen4']['routed experts']} in Qwen4's, attention and linear attention",
        f"{f['bpw']['Qwen3.6']['attention and linear attention']} and {f['bpw']['Qwen4']['attention and linear attention']},",
        f"the MTP layer {f['bpw']['Qwen3.6']['MTP layer']} and {f['bpw']['Qwen4']['MTP layer']}; Q1 and Q3 are",
        "statements about these files, not about the two models at equal quantisation."))
    p4 = re.search(r"([0-9.]+) rounds to ([0-9.]+), outside", p["4"]).groups()
    res.append(para(
        "**Predictions.** 1, the known negative holds: correct. 2, Qwen4's depths 2 and 3 more than 1 % faster",
        f"and in their ranges: correct. 3, Qwen4's depth 2 over depth 3 in its range: correct ({ch4['m']}). 4,",
        f"Qwen3.6's depth 2 rounding to {r4[0]} to {r4[1]}: wrong, {p4[0]} rounds to {p4[1]}; it is more than 1 % faster, as",
        f"predicted. 5, Q4 with both settings at depth 2 rounding to {r5[0]} to {r5[1]}: correct, {q4['m']} rounds to",
        f"{low5}, the range's low end, which every estimate from {edge} up reaches: near the edge. 6: nothing to",
        "score."))
    pooled = [f["pooled"][k] for k in (f"{B4} against {B36}", f"{a2_36} against {B36}", f"{a2_4} against {B4}",
                                       f"{a2_4} against {a2_36}")]
    res.append(para(
        "**Described, not judged.** Pooled beside per prompt, each arm's tokens over its decode time summed: Q1",
        f"{pooled[0][1]} (per prompt {pooled[0][0]}), Qwen3.6's depth 2 {pooled[1][1]} ({pooled[1][0]}), Qwen4's",
        f"depth 2 {pooled[2][1]} ({pooled[2][0]}), Q3 {pooled[3][1]} ({pooled[3][0]}). The same text as without",
        f"speculation in every block: Qwen3.6 at depths 2 and 3 in {f['same'][a2_36]} and {f['same'][a3_36]} of 100",
        f"prompts, Qwen4 in {f['same'][a2_4]} and {f['same'][a3_4]}. Drafted tokens accepted: Qwen3.6",
        f"{f['accepted'][a2_36]} and {f['accepted'][a3_36]}, Qwen4 {f['accepted'][a2_4]} and {f['accepted'][a3_4]}; tokens",
        f"a verification step (the first addendum): Qwen3.6 {f['step'][a2_36][0]} and {f['step'][a3_36][0]}, Qwen4",
        f"{f['step'][a2_4][0]} and {f['step'][a3_4][0]}, a step costing {f['step'][a2_36][1]}, {f['step'][a3_36][1]},",
        f"{f['step'][a2_4][1]} and {f['step'][a3_4][1]} times its model's time per token without speculation."))
    g = f["grades"]
    res.append(para(
        f"**The grades.** HumanEval: Qwen3.6 passed {listed(str(g[a][3]) for a in (B36, a2_36, a3_36))} of 60",
        f"without speculation and at depths 2 and 3, Qwen4 {listed(str(g[a][3]) for a in (B4, a2_4, a3_4))}. Every",
        f"one of Qwen3.6's {listed(str(x) for x in fails36)} failures is a response cut at the cap of {n(CAP)} tokens",
        "with no answer text, so the grader found no Python block: it is the cap, not code written wrong. Of the 60",
        f"code responses, {listed(str(r['code_cap'][a]) for a in (B36, a2_36, a3_36))} of Qwen3.6's reached the cap,",
        f"{listed(str(r['code_cap'][a]) for a in (B4, a2_4, a3_4))} of Qwen4's, and every one of Qwen4's passed. GSM8K,",
        f"strict: Qwen3.6 {listed(str(g[a][0]) for a in (B36, a2_36, a3_36))} of 60, Qwen4",
        f"{listed(str(g[a][0]) for a in (B4, a2_4, a3_4))}; lenient: Qwen3.6 {listed(str(g[a][1]) for a in (B36, a2_36, a3_36))},",
        f"Qwen4 {listed(str(g[a][1]) for a in (B4, a2_4, a3_4))}. Qwen3.6's {r['g8_miss'][a3_36]} misses at depth 3 are",
        "responses cut at the cap with no answer text."))
    res.append(para(
        "**The power cap.** Decode samples with the software power cap among the card's clock event reasons:",
        "Qwen3.6's MTP arms",
        f"{n(pw[a2_36][0])} of {n(pw[a2_36][1])} and {n(pw[a3_36][0])} of {n(pw[a3_36][1])}, its baseline",
        f"{pw[B36][0]} of {n(pw[B36][1])}; Qwen4's arms {pw[B4][0]} of {n(pw[B4][1])}, {pw[a2_4][0]} of",
        f"{n(pw[a2_4][1])} and {pw[a3_4][0]} of {n(pw[a3_4][1])}. Described; what it does to the rates is not measured."))
    res.append(para(
        "**Against Phase I.** Each Qwen4 arm's rate against Phase I's arm of the same depth, per prompt, a change",
        f"of build and session together (described): {f['phase_i'][B4]} without speculation, {f['phase_i'][a2_4]}",
        f"at depth 2, {f['phase_i'][a3_4]} at depth 3."))
    res.append(para(
        "**Decision.** None, as registered: every outcome leaves later phases' settings as they are."))
    out["PREREGISTRATION.md, the results"] = "\n\n".join(res)
    out["PREREGISTRATION.md, erratum to Phase N"] = erratum()

    sec = [README_HEADING]
    sec.append(para(
        "Every phase before this one measured Qwen4 alone. Phase N ran Qwen4's file and Qwen3.6's, both unsloth's",
        "UD-IQ4_XS with the MTP layer inside, each without speculation and with MTP at depths 2 and 3, on upstream",
        f"llama.cpp at {NP.BUILD_COMMIT[:9]}: Phase H's 100 prompts, one request at a time, thinking on, streamed,",
        f"responses of up to {n(CAP)} tokens, six blocks, at stock clocks and 420 W. It was registered to change no",
        "setting."))
    sec.append(para(
        f"All {n(int(counted))} requests counted, none crashed, and the known negative held: each arm gave each",
        "prompt the same text in every block. Qwen4's file decoded",
        f"at {q1['m']} of Qwen3.6's rate without speculation (Q1) and {q3['m']} at their settings, both depth 2 (Q3):",
        "slower at both. MTP's gain over the same model without speculation was",
        f"{q2[a2_36]['m']} and {q2[a3_36]['m']} for Qwen3.6 at depths 2 and 3, {q2[a2_4]['m']} and {q2[a3_4]['m']} for",
        f"Qwen4; Qwen4's gain over Qwen3.6's at depth 2 was {q4['m']}, smaller (Q4). Pooled over tokens instead of",
        f"per prompt: Q1 {pooled[0][1]}, Q3 {pooled[3][1]}, the gains at depth 2 {pooled[1][1]} for Qwen3.6 and",
        f"{pooled[2][1]} for Qwen4."))
    sec.append(para(
        "These are statements about these two files on this host and build: Qwen3.6's file spends fewer bits on",
        f"its routed experts ({f['bpw']['Qwen3.6']['routed experts']} against {f['bpw']['Qwen4']['routed experts']} bits",
        "per weight) and more on its attention. Each rate is over the model's own responses: Qwen3.6's ran a",
        f"median of {listed(n(x['tokens']) for x in l36)} tokens, Qwen4's {listed(n(x['tokens']) for x in l4)} tokens. Over",
        f"the first k tokens of both, Q1 is {f['first_k']['Q1']} and Q3 {f['first_k']['Q3']}. Qwen3.6 decodes each",
        "token faster here, and its responses are longer."))
    sec.append(para(
        "Q4 compares these two files' MTP layers, which unsloth quantised differently",
        f"({f['bpw']['Qwen3.6']['MTP layer']} and {f['bpw']['Qwen4']['MTP layer']} bits per weight), not the two "
        "models' heads at equal precision.",
        "The depths were chosen on this run's data, which favours the chosen setting in Q3 and each model's gain in "
        "Q4."))
    sec.append(para(
        f"Qwen3.6's code responses were cut at {n(CAP)} tokens with no answer in",
        f"{listed(str(x) for x in fails36)} of 60: the cap, not code written wrong. The 60 are 10 HumanEval prompts",
        "in 6 blocks, each answered with the same text in all of them: Qwen3.6 passed",
        f"{listed(str(g[a][3] // 6) for a in (B36, a2_36, a3_36))} of the 10, Qwen4 all 10."))
    sec.append(para(
        "Qwen3.6's MTP arms ran at the power cap in nearly every decode sample",
        f"({n(pw[a2_36][0])} of {n(pw[a2_36][1])} at depth 2, {n(pw[a3_36][0])} of {n(pw[a3_36][1])} at depth 3),",
        f"its baseline in {pw[B36][0]} of {n(pw[B36][1])}; Qwen4's three arms in {pw[B4][0]} of {n(pw[B4][1])},",
        f"{pw[a2_4][0]} of {n(pw[a2_4][1])} and {pw[a3_4][0]} of {n(pw[a3_4][1])}. What the cap does to the rates was "
        "not measured."))
    sec.append(para(
        "Four of the five scored predictions held. The one that missed put Qwen3.6's gain at depth 2 at",
        f"{r4[0]} to {r4[1]}; it was {p4[0]}. Prediction 5, Qwen4's gain over Qwen3.6's of {r5[0]} to {r5[1]}, hit at",
        f"the edge of its range ({q4['m']} rounds to {low5})."))
    sec.append(para(
        "These rates were measured at stock clocks, so they are not comparable with Phases A to F.",
        f"[Verdicts and caveats](PREREGISTRATION.md#phase-n-results-{DATE}),",
        f"[report](analysis/n_report_{run.name}.md), [raw data](results/{run.name})."))
    out["docs/phases/n.md, the Phase N section"] = "\n\n".join(sec)
    out["docs/phases/README.md, the row of phases"] = (
        f"| [N]({ANCHOR}) | How does Qwen4's file compare with Qwen3.6's, each without speculation and with MTP, on "
        f"one build? | Qwen4's file decodes slower: {q1['m']} of Qwen3.6's decode rate without speculation and "
        f"{q3['m']} at depth 2, both models' setting, each over its own responses (median "
        f"{n(min(x['tokens'] for x in l36))} to {n(max(x['tokens'] for x in l36))} tokens for Qwen3.6, "
        f"{n(min(x['tokens'] for x in l4))} to {n(max(x['tokens'] for x in l4))} for Qwen4); Qwen4's MTP gain is "
        f"smaller ({q4['m']}). These files, this host and build; "
        f"no setting changes. |")
    out["docs/findings.md, what it found"] = para(
        "- **Qwen4's file decoded slower than Qwen3.6's, on one upstream build.** Without speculation",
        f"{q1['m']} of Qwen3.6's rate, at depth 2, both models' setting, {q3['m']}; Qwen4's MTP gain was",
        f"{q4['m']} of Qwen3.6's. The files quantise differently and Qwen3.6's responses ran longer; no setting",
        f"changes. [N]({ANCHOR})", indent="  ")
    return LY.place(out)


def erratum(record: bytes | None = None) -> str:
    """The dated erratum after the results: line 2 of the build record names where the script that wrote it
    was. Checked here: line 2 is that sentence, the path is outside the repository and the record is the one
    the registration's sha256 names. `record` stands in for the record's bytes (the tests' doctored ones)."""
    record = (ROOT / NB.RECORD_REL).read_bytes() if record is None else record
    lines = record.decode("utf-8").split("\n")
    m = re.fullmatch(r"Written by (/\S+) from command output on (\S+)\.", lines[1])
    need(m is not None, "line 2 of the build record does not name the script that wrote it")
    path = Path(m.group(1) if m else "/")
    # no git here: the tests run in copies of the tree that are not clones
    need(not path.is_relative_to(ROOT) and not (ROOT / path.name).exists() and not any(ROOT.glob(f"*/{path.name}")),
         "the script line 2 names is in the repository")
    reg, _ = NB.registered((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"))
    need(hashlib.sha256(record).hexdigest() == reg, "the build record is not the one the registration names")
    return "\n\n".join([ERRATUM + ERRATUM_DATE, para(
        f"Line 2 of `{NB.RECORD_REL}` names the local path of the script that wrote the record,",
        f"`{path.name}`, a script in a temporary scratch directory and not in the repository. The path says where",
        "that script was when it ran; it is unrelated to the build's content, and the",
        "record's other lines, from the commands' output, do not depend on it. The file stays as it is: the",
        "dated addendum to this section gives its sha256, and the driver checked the file against it before",
        "the load pilot and the run, so a changed byte would no longer be the record they checked.")])


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("usage: n_results.py results/n1_<stamp>")
    run = Path(argv[0])
    run = run if run.is_absolute() else ROOT / run
    for name, text in texts(run).items():
        print(f"<!-- {name} -->\n{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
