"""Phase I's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase I results" subsection, the README's
Phase I section and every other README part that names Phase I, and
docs/xid_findings.md's Phase I paragraph, from three sources: the run's
committed report (analysis/i_report_<run>.md, which analysis/i_report.py
reproduces byte for byte from the run's directory), the run's own files, and
Phase I's registration (its section of PREREGISTRATION.md before the results).
Phase M's committed report gives the two figures of Phase M that the README's
shared parts quote. Every figure comes from them, and so does every direction
and verdict word: where a sentence's shape assumes a direction, an order or a
verdict, the script checks the figures against it and stops when they do not
fit, rather than print a sentence the data do not support.

The README parts that list the phases run at stock clocks, or their crashes,
name Phase I with the earlier phases; this script prints them, and
analysis/m_results.py prints the parts that name Phase M alone.

tests/test_i_results.py holds each committed text to this output byte for
byte.

    python3 analysis/i_results.py results/i1_20261212_075103
"""
from __future__ import annotations

import json
import re
import sys
import textwrap
from datetime import datetime
from pathlib import Path

import m_results as MR

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-12"
RESULTS = "### Phase I results, "
REVISION = "### Revision, 2026-12-12, "
README_HEADING = "### I: MTP depth on responses of up to 2,048 tokens"
ANCHOR = "#i-mtp-depth-on-responses-of-up-to-2048-tokens"
M_ANCHOR = "#m-the-mtp-head-of-2026-12-07"
M_REPORT = ROOT / "analysis" / "m_report_m1_20261210_164550.md"
M_RUN = ROOT / "results" / "m1_20261210_164550"
PIECES = ROOT / "analysis" / "h_prompts_pieces.md"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
         11: "eleven"}
KIND = {"brainstorming": "brainstorming", "classification": "classification", "closed_qa": "closed questions",
        "code": "code", "creative_writing": "creative writing", "general_qa": "general questions",
        "information_extraction": "information extraction", "math": "maths", "open_qa": "open questions",
        "summarization": "summarisation"}
BASE = "baseline-pr33778-mtp1207"
NOSTREAM = "spec-mtpe-n2-pr33778-mtp1207-nostream"
DEPTHS = (1, 2, 3, 4)
ALTS = (1, 3, 4)
SETS = {"the 100 prompts": "all", "the long set": "long"}


def arm(n: int) -> str:
    return f"spec-mtpe-n{n}-pr33778-mtp1207"


def need(ok: bool, why: str) -> None:
    """The words printed assume this; when the figures do not fit them, stop."""
    if not ok:
        raise SystemExit(f"i_results: the text does not fit the data: {why}")


def joined(text: str) -> str:
    return " ".join(text.split())


def para(*sentences: str, initial: str = "", indent: str = "") -> str:
    """Sentences joined and wrapped at 78 columns; no line may start what Markdown reads as a list,
    heading, table row or quote."""
    text = textwrap.fill(" ".join(sentences), 78, initial_indent=initial, subsequent_indent=indent,
                         break_long_words=False, break_on_hyphens=False)
    for line in text.split("\n")[1:]:
        s = line[len(indent):]
        need(not re.match(r"(- |\* |\+ |\d+[.)] |#{1,6} |\||>)", s), f"a wrapped line reads as Markdown: {s[:30]!r}")
    return text


def listed(xs: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def level(x: str) -> str:
    """A level as the text gives it: 90.00 as 90, 98.75 as is."""
    return x[:-3] if x.endswith(".00") else x


def r2(x: str) -> str:
    return f"{float(x):.2f}"


def near(rounded: str, four: str) -> bool:
    """A figure the report rounded to two decimals is the four-decimal one's, to within half a unit."""
    return abs(float(rounded) - float(four)) <= 0.00505


# ---- the report -----------------------------------------------------------------------
def facts(rep: str) -> dict:
    """The figures the documents quote, as the report prints them."""
    f: dict = {}

    def one(pat: str, text: str = rep, flags: int = re.M):
        m = re.search(pat, text, flags)
        need(m is not None, f"the report has no line matching {pat[:60]!r}")
        return m
    m = one(r"^# Phase I, (\S+): (\d+) of (\d+) requests counted$")
    f["run"], f["counted"] = m.group(1), (int(m.group(2)), int(m.group(3)))
    f["notes"] = rep[rep.index("\n", rep.index("# Phase I, ")) + 1:rep.index("## Requests")].strip()
    f["no_count"] = one(r"^- requests with no counted attempt after both retry rounds: (\d+)$").group(1)
    f["left_out"] = one(r"^- prompts left out for a counted request with fewer than 32 tokens or an end other than "
                        r"length or stop: (.*)$").group(1)
    f["long"] = int(one(r"^- the long set: (\d+) prompts$").group(1))
    crash = rep[rep.index("### The crash rule"):rep.index("## The families")]
    f["crash_lines"] = re.findall(r"^- (\S+) against (\S+): (\d+) own crashes against the baseline's (\d+);.*; p "
                                  r"([0-9.]+): (not failing|failing)$", crash, re.M)
    f["by_class"] = rep[rep.index("By arm and class (as counted):"):rep.index("### The crash rule")].strip()
    f["xid"] = one(r"^Every Xid line in kernel\.log: (\d+)$").group(1)
    fam = rep[rep.index("## The families"):rep.index("## Question 1")]
    rows = []
    for r in fam.splitlines():
        c = r.split(" | ")
        if r.startswith("| ") and len(c) == 8 and c[4] != "ratio" and not c[4].startswith("-"):
            lo, hi = DECIMAL.findall(c[5])[:2]
            rows.append({"family": c[0][2:], "comparison": c[1], "prompts": int(c[2]), "blocks": int(c[3]),
                         "ratio": c[4], "lo": lo, "hi": hi, "level": re.search(r"\(([0-9.]+) %\)", c[5]).group(1),
                         "verdict": c[7].rstrip(" |")})
    f["rows"] = rows
    by: dict = {}
    for r in rows:
        fm, cmp = r["family"], r["comparison"]
        if fm == "known negative":
            key = ()
        elif fm == "positive":
            key = (int(re.match(r"spec-mtpe-n(\d)-", cmp).group(1)),)
        elif fm == "choice":
            m = re.match(rf"{arm(2)} against spec-mtpe-n(\d)-pr33778-mtp1207, (the 100 prompts|the long set)$", cmp)
            key = (int(m.group(1)), SETS[m.group(2)])
        elif fm == "window":
            m = re.match(rf"spec-mtpe-n(\d)-pr33778-mtp1207 against {BASE}, window (\d) over window 1$", cmp)
            key = (int(m.group(1)), int(m.group(2)))
        elif fm == "phase m verdict":
            m = re.match(r"window 1, spec-mtpe-n(\d)-pr33778-mtp1207 against (\S+): (.*)$", cmp)
            ref = "base" if m.group(2) == BASE else int(re.match(r"spec-mtpe-n(\d)-", m.group(2)).group(1))
            key = (int(m.group(1)), ref, m.group(3))
        elif fm == "phase m difference":
            key = (int(re.match(r"window 1, spec-mtpe-n(\d)-", cmp).group(1)),)
        else:
            need(False, f"a family the text does not know: {fm}")
        need((fm, key) not in by, f"two rows for {fm} {key}")
        by[(fm, key)] = r
    f["by"] = by
    q1 = rep[rep.index("## Question 1"):rep.index("## Decision")]
    f["q1"] = {int(d): (a, b, p) for d, a, b, p in re.findall(
        r"^- depth (\d): the 100 prompts (\S+(?: \S+)?) \(depth \d over depth 2 [0-9.]+\); the long set (\S+(?: \S+)?) "
        r"\(depth \d over depth 2 [0-9.]+\); (does not pass|passes)$", q1, re.M)}
    f["q1_outcome"] = one(r"^- (no alternative passes|.*passes.*): depth (\d)$", q1).groups()
    dec = rep[rep.index("## Decision"):rep.index("## Predictions")]
    f["later"] = one(r"^- later phases: the (\S+) build, the (new|old) file at depth (\d); the setting applies to "
                     r"(.*?); (responses past 2,048 tokens were not measured)$", dec).groups()
    f["readme"] = re.findall(r"^- the README says: (.*)$", dec, re.M)
    f["others"] = one(r"^- requests of 65,536 tokens or more, and phases with thinking off or requests in flight, "
                      r"keep what Phase M decided for them, the (old|new) file at depth (\d); this run changes nothing "
                      r"there; questions 2 and 3 change nothing$", dec).groups()
    f["stock"] = "- measured with the card at stock clocks (both offsets at 0)" in dec
    pre = rep[rep.index("## Predictions"):rep.index("## Described")]
    f["predictions"] = [(m.group(1), m.group(2), m.group(3) or "")
                        for m in re.finditer(r"^- (\d)\. .*?: (hit|miss|not scored)(?:(?: \(|: )(.*?)\)?)?$", pre,
                                             re.M)]
    p3 = one(r"^- 3\. .*: miss \((.*)\)$", pre).group(1)
    f["p3"] = re.findall(r"(?:against \S+|the 100 prompts|the long set) ([0-9.]+)(?:,|$)", p3)
    p6 = one(r"^- 6\. .*: (hit|miss) \(([0-9.]+), ([0-9.]+), ([0-9.]+), ([0-9.]+); (.*)\)$", pre).groups()
    f["p6"] = (p6[0], list(p6[1:5]), p6[5].split(", "))
    f["p1"] = one(r"^- 1\. .*: (hit|miss) \(([0-9.]+), ([0-9.]+) to ([0-9.]+)\)$", pre).groups()
    f["p5"] = one(r"^- 5\. .*: (not scored|hit|miss)(?:: (.*))?$", pre).groups()
    des = rep[rep.index("## Described"):]
    m = one(r"^- the known negative over the long set: ([0-9.]+) \(([0-9.]+) to ([0-9.]+), 90 %\), (\d+) prompts$")
    f["kn_long"] = m.groups()
    m = one(r"^- the known negative over the (\d+) request pairs that reached 2,048 tokens: ([0-9.]+) \(([0-9.]+) to "
            r"([0-9.]+), 90 %\)$")
    f["kn_2048"] = m.groups()
    m = one(rf"^- {arm(2)} against {NOSTREAM}: identical text in (\d+) of (\d+) request pairs;")
    f["same_text"] = (int(m.group(1)), int(m.group(2)))
    win = {}
    for m in re.finditer(r"^- (\S+): window 1 (\d+) requests, median ([0-9.]+) tok/s, tokens a step ([0-9.]+); "
                         r"window 2 (\d+) requests, median ([0-9.]+) tok/s, tokens a step ([0-9.]+); window 3 (\d+) "
                         r"requests, median ([0-9.]+) tok/s, tokens a step ([0-9.]+)$", des, re.M):
        g = m.groups()
        win[g[0]] = {w: {"n": int(g[1 + 3 * (w - 1)]), "rate": g[2 + 3 * (w - 1)], "tps": g[3 + 3 * (w - 1)]}
                     for w in (1, 2, 3)}
    f["win"] = win
    f["weighted"] = {(a, b): x for a, b, x in re.findall(
        r"^- weighted by tokens, (\S+) against (\S+): ([0-9.]+) over \d+ request pairs$", des, re.M)}
    q1w = {}
    for m in re.finditer(rf"^- question 1 by window, {arm(2)} against spec-mtpe-n(\d)-pr33778-mtp1207: window 1 "
                         r"([0-9.]+) over (\d+) request pairs; window 2 ([0-9.]+) over (\d+) request pairs; window 3 "
                         r"([0-9.]+) over (\d+) request pairs$", des, re.M):
        g = m.groups()
        q1w[int(g[0])] = {1: (g[1], int(g[2])), 2: (g[3], int(g[4])), 3: (g[5], int(g[6]))}
    f["q1w"] = q1w
    f["reached"] = {a: (int(n), int(x), int(y), int(z)) for a, n, x, y, z in re.findall(
        r"^- (\S+): (\d+) counted requests, (\d+) reached 1,024 tokens, (\d+) reached 2,048, (\d+) cut there with "
        r"no answer text$", des, re.M)}
    kinds = {}
    for m in re.finditer(r"^  - (\w+): (.*)$", des, re.M):
        kinds[m.group(1)] = {
            **{("pos", int(n)): v for n, v in re.findall(
                rf"(?:^|; )spec-mtpe-n(\d)-pr33778-mtp1207 against {BASE} ([0-9.]+)(?=;|$)", m.group(2))},
            **{("q1", int(n)): v for n, v in re.findall(
                rf"{arm(2)} against spec-mtpe-n(\d)-pr33778-mtp1207, the 100 prompts ([0-9.]+)", m.group(2))}}
    f["kinds"] = kinds
    f["late"] = {a: (int(d), int(l1), int(p1), int(l2), int(p2)) for a, d, l1, p1, l2, p2 in re.findall(
        r"^- (\S+): window ends placed more than (\d) tokens past the window's last token: window 1 (\d+) of (\d+), "
        r"window 2 (\d+) of (\d+);", des, re.M)}
    f["receive"] = {a: x for a, x in re.findall(
        r"^- (\S+), the client's receive times: median client span over server span between the first and last step "
        r"ends ([0-9.]+),", des, re.M)}
    f["power"] = {a: (int(s), int(w), int(c), int(n)) for a, s, w, c, n in re.findall(
        r"^- (\S+), decode windows: SM (\d+) MHz, (\d+) W, power cap in (\d+) of (\d+) samples$", des, re.M)}
    return f


def m_facts() -> dict:
    """Phase M's figures the README's shared parts quote: its requests counted, its setting, and the
    requests on the prompts processed in a piece of 150 to 340 tokens, as analysis/m_results.py
    reads them from its run."""
    rep = M_REPORT.read_text(encoding="utf-8")
    m = re.search(r"^# Phase M, \S+: (\d+) of (\d+) requests counted$", rep, re.M)
    need(m is not None and m.group(1) == m.group(2), "Phase M's report did not count every request")
    s = re.search(r"^- the reference: depth \d; .*; chosen: depth (\d); the new file's setting: depth (\d)$", rep, re.M)
    need(s is not None and s.group(1) == s.group(2), "Phase M's report gives no setting")
    mr = MR.run_facts(M_RUN)
    return {"total": int(m.group(1)), "setting": int(s.group(2)), "piece_prompts": mr["piece_prompts"],
            "piece_requests": mr["piece_requests"]}


# ---- the registration and the run --------------------------------------------------------
def registration() -> str:
    """Phase I's section of PREREGISTRATION.md before its results."""
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"^## Phase I:.*?(?=^## |\Z)", text, re.M | re.S)
    need(m is not None, "PREREGISTRATION.md has no Phase I section")
    s = m.group(0)
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def reg_facts(reg: str) -> dict:
    """The registered figures and sentences the results quote, from the revision of 2026-12-12
    (which replaces the text before it but for the parts it names) and, for the long set, the
    text before it, which that part stands in."""
    i = reg.find("\n" + REVISION)
    need(i >= 0, "Phase I has no revision of 2026-12-12")
    earlier, rev = joined(reg[:i]), joined(reg[i:])

    def one(pat: str, text: str = rev):
        m = re.search(pat, text)
        need(m is not None, f"the registration has no sentence matching {pat[:60]!r}")
        return m.groups()
    g: dict = {}
    g["cost"] = one(r"\*\*Cost\.\*\* ([0-9,]+) requests: ([0-9.]+) h \(scenario a\) to ([0-9.]+) h \(c\) if every "
                    r"response Phase M cut runs to 2,048 tokens, and ([0-9.]+) h if none runs past 512")
    g["m_long"] = one(r"On the new file in Phase M, the baseline and depths 1 to 3 reached the 512-token cap at all "
                      r"(\d+) prompts of the long set in every block")[0]
    g["long"] = one(r"The long set is the (\d+) prompts at which", earlier)[0]
    g["min_window"] = int(one(r"a window comparison is not judged with fewer than (\d+) prompts")[0])
    g["min_blocks"] = one(r"A comparison needs, for each prompt kept, (\w+) of the (\w+) blocks in which both of its "
                          r"requests counted")
    g["q1"] = one(r"one-sided ([0-9.]+) % upper bound of that ratio \(the upper end of the two-sided ([0-9.]+) % "
                  r"interval\) lies below ([0-9.]+)")
    num = r"([0-9]+\.[0-9]+)"
    g["p3"] = one(rf"over the baseline, depth 1 {num} to {num}, depth 2 {num} to {num}, depth 3 {num} to {num}, "
                  rf"depth 4 {num} to {num}; depth 2 over depth 1, 3 and 4, {num} to {num}, {num} to {num}, {num} to "
                  rf"{num} over the 100 prompts and {num} to {num}, {num} to {num}, {num} to {num} over the long set")
    g["p5"] = one(rf"MTP's gain in windows 2 and 3 against window 1 rounds to {num} to {num} at each of depths 1 to 4")
    g["p6"] = one(rf"On window 1, depths 1 to 4 over the baseline round to {num}, {num}, {num}, {num}, as in Phase M")
    g["p6_why"] = "Prediction 6 may fail, most likely at depths 3 and 4: here the step that generates token 512 may " \
                  "add up to the depth's tokens to window 1, while Phase M's server shortened its drafts near the " \
                  "cap." in rev
    g["sources"] = "A difference has three possible sources, which this design does not separate: the session, " \
                   "streaming, which Phase M did not use, and Phase M's shorter drafts near its cap." in rev
    g["between"] = "how much of the difference is the kind of prompt and how much the position in a response is " \
                   "what question 2 asks" in rev
    return g


def run_facts(run: Path) -> dict:
    r: dict = {}
    env = (run / "env.txt").read_text(encoding="utf-8")
    r["start"] = datetime.fromisoformat(re.search(r"^date: (\S+)$", env, re.M).group(1))
    r["commit"] = re.search(r"^git: ([0-9a-f]{40}) 0 modified tracked files$", env, re.M).group(1)
    done = json.loads((run / "sq1" / "RUN_COMPLETE.json").read_text(encoding="utf-8"))
    r["end"] = datetime.strptime(done["completed_at"], "%Y-%m-%dT%H:%M:%S%z")
    r["arms"], r["blocks"] = len(done["arms"]), done["repeats"]
    r["prompts"] = done["n_prompts"]
    r["rc"] = datetime.fromisoformat((run / "RUN_COMPLETE").read_text(encoding="utf-8").strip())
    r["driver"] = datetime.strptime(run.name.split("_", 1)[1], "%Y%m%d_%H%M%S")
    r["secs"] = int((r["end"] - r["start"]).total_seconds())
    need(r["end"].date() == r["start"].date() == r["driver"].date() and r["secs"] > 0,
         "the square did not start and end on the driver's day")
    ctl = (run / "i_control_check.txt").read_text(encoding="utf-8").split()
    need(ctl[0] == "pass" and ctl[4] == ctl[7] == r["commit"], "the pilot's control is not a pass on the run's commit")
    r["pilot"] = run.parent / "pilot" / Path(ctl[1]).name
    pilot = json.loads((r["pilot"] / "i_control.json").read_text(encoding="utf-8"))["counts"]
    need(set(pilot) == set(done["arms"]), "the pilot did not run the run's arms")
    need(all(not c["crashes"] for c in pilot.values()), "the pilot had a crash")
    r["pilot_requests"] = sum(c["answered"] for c in pilot.values())
    for d in (run, r["pilot"]):
        need((d / "kernel.log").read_text(encoding="utf-8").strip() == "-- No entries --", f"{d.name}: an Xid line")
    off = (run / "offsets.txt").read_text(encoding="utf-8")
    m = re.search(r"checked before the change: .* read '(\d+) (\d+)'", off)
    r["offsets"] = m.groups()
    need("read back '0 0'" in off, "the offsets were not read back as 0")
    r["max"] = re.search(r"graphics (\d+) MHz, memory (\d+) MHz", off).groups()
    need(f"bench/gpu_state.sh --expect-zeroed {r['max'][0]},{r['max'][1]} passed" in off, "--expect-zeroed")
    need(f"read back '{r['offsets'][0]} {r['offsets'][1]}'" in off and "--expect passed after the restore" in off,
         "the offsets were not restored")
    models = (run / "m_models_check.txt").read_text(encoding="utf-8")
    need(models.count("sha256 ok:") == 4 and "(the same file as " in models and models.startswith("link: "),
         "the model check is not the one described")
    for name in ("retries_1.txt", "retries_2.txt"):
        need((run / name).read_text(encoding="utf-8") == "", f"{name} is not empty")
    tags = set()
    for m in re.finditer(r"^\| (\S+) \| \d+ \| ([0-9, ]+) \|$", PIECES.read_text(encoding="utf-8"), re.M):
        if any(150 <= int(x) <= 340 for x in m.group(2).split(", ")):
            tags.add(m.group(1))
    r["piece_prompts"] = len(tags)
    n = 0
    for rec in sorted((run / "sq1").glob("*__rep*.json")):
        n += sum(1 for row in json.loads(rec.read_text(encoding="utf-8"))["rows"] if row.get("tag") in tags)
    r["piece_requests"] = n
    return r


# ---- the texts ---------------------------------------------------------------------------
def texts(run: Path, rep: str | None = None) -> dict[str, str]:
    """{where: text} for every part of the documents that states Phase I's results; `rep` stands
    in for the committed report's text (the tests' doctored reports)."""
    report = ROOT / "analysis" / f"i_report_{run.name}.md"
    need(report.is_file(), f"no committed report {report.name}")
    rep = report.read_text(encoding="utf-8") if rep is None else rep
    f, g, r, mf = facts(rep), reg_facts(registration()), run_facts(run), m_facts()
    by, k, win, q1w = f["by"], f["kinds"], f["win"], f["q1w"]
    need(f["run"] == run.name, "the report is of another run")
    out: dict[str, str] = {}

    # what every text leans on
    total = f["counted"][1]
    need(f["counted"][0] == total == r["arms"] * r["blocks"] * r["prompts"], "not every request counted")
    need(f["notes"] == "", "the report notes something about the run")
    need(f["no_count"] == "0" and f["left_out"] == "none", "a request or prompt was left out")
    need(len(f["crash_lines"]) == r["arms"] - 1 and {x[1:] for x in f["crash_lines"]}
         == {(BASE, "0", "0", "1.0000", "not failing")}, "an arm crashed")
    need(f["by_class"] == "By arm and class (as counted):" and f["xid"] == "0", "a crash or Xid line")
    need(r["piece_requests"] == r["piece_prompts"] * r["arms"] * r["blocks"], "a piece prompt's request is missing")
    need(str(f["long"]) == g["long"] == g["m_long"], "the long set is not the registration's")
    need(g["min_blocks"] == (WORDS[4], WORDS[r["blocks"]]), "the blocks a prompt needs")
    kn = by[("known negative", ())]
    need(kn["verdict"] == "within 0.99 to 1.01", "the known negative did not hold")
    need(f["same_text"][0] == f["same_text"][1] == r["prompts"] * r["blocks"], "the two depth-2 arms' texts differ")
    pos = {n: by[("positive", (n,))] for n in DEPTHS}
    need({p["verdict"] for p in pos.values()} == {"faster"} and all(float(p["lo"]) > 1.01 for p in pos.values()),
         "a depth not faster and eligible")
    ch = {(d, s): by[("choice", (d, s))] for d in ALTS for s in ("all", "long")}
    q1_bound = g["q1"][2]
    need(all(c["verdict"] == "not shown more than 2 % slower" and float(c["hi"]) >= float(q1_bound)
             for c in ch.values()), "question 1 showed depth 2 slower than an alternative")
    need(all(v == ("not shown", "not shown", "does not pass") for v in f["q1"].values()) and sorted(f["q1"]) == [1, 3, 4]
         and f["q1_outcome"] == ("no alternative passes", "2"), "question 1's outcome")
    best = max(DEPTHS, key=lambda n: float(pos[n]["ratio"]))
    need(best == 3 and float(ch[(3, "all")]["ratio"]) < 1 and all(float(ch[(d, "long")]["ratio"]) > 1 for d in ALTS),
         "the estimates of question 1")
    wd = {(n, w): by[("window", (n, w))] for n in DEPTHS for w in (2, 3)}
    need(all(wd[(n, 2)]["verdict"] == "neither shown" and wd[(n, 2)]["prompts"] >= g["min_window"] for n in DEPTHS),
         "window 2 shown to change, or not judged")
    for n in DEPTHS:
        v = wd[(n, 3)]["verdict"]
        need(v.startswith(f"not judged: {wd[(n, 3)]['prompts']} prompts kept ") and wd[(n, 3)]["prompts"]
             < g["min_window"], f"window 3 judged at depth {n}")
    mv = [x for (fm, _), x in by.items() if fm == "phase m verdict"]
    need(len(mv) == 11 and {x["verdict"] for x in mv} == {"recurs"}, "a Phase M verdict does not recur")
    need([by[("phase m verdict", (d, 3, w))]["verdict"] for d, w in
          ((1, "more than 2 % slower"), (2, "not more than 2 % slower"), (4, "not more than 2 % slower"))]
         == ["recurs"] * 3 and all(by[("phase m verdict", (n, "base", w))]["verdict"] == "recurs"
                                   for n in DEPTHS for w in ("faster", "eligible")), "Phase M's verdicts")
    md = {n: by[("phase m difference", (n,))] for n in DEPTHS}
    need([md[n]["verdict"] for n in DEPTHS] == ["no difference shown"] * 2 + ["differs from Phase M"] * 2
         and all(float(md[n]["ratio"]) > 1 for n in (3, 4)), "the differences from Phase M")
    need(g["p6_why"] and g["sources"] and g["between"], "the registration's reasons are not its sentences")
    need(f["later"] == ("#33778", "new", "2", "one request at a time, with thinking on, on prompts below 65,536 tokens",
                        "responses past 2,048 tokens were not measured")
         and f["others"] == ("old", "1") and f["stock"], "the decision")
    q1_line = ("Question 1: depth 2 was not shown more than 2 % slower than depth 1, 3 or 4 on either set with "
               "responses of up to 2,048 tokens, so no alternative passes and depth 2 stays.")
    d2_line = "Depth 2: the depth question 1 gives, and it is eligible."
    need(f["readme"] == [q1_line, d2_line], "the report's README lines")
    # the predictions
    pred = {n: (v, d) for n, v, d in f["predictions"]}
    need(sorted(pred) == ["1", "2", "3", "4", "5", "6"] and len(f["predictions"]) == 6, "the predictions")
    hits = sorted(n for n, (v, _) in pred.items() if v == "hit")
    need(hits == ["1", "2", "4"] and pred["3"][0] == pred["6"][0] == "miss" and pred["5"][0] == "not scored",
         "the predictions scored")
    need(f["p1"] == ("hit", kn["ratio"], kn["lo"], kn["hi"]), "prediction 1")
    p3_names = [f"depth {n} over the baseline" for n in DEPTHS] + \
               [f"depth 2 over depth {d} on the 100 prompts" for d in ALTS] + \
               [f"depth 2 over depth {d} on the long set" for d in ALTS]
    # the report rounds the unrounded estimate, so a figure ending in 5 at four decimals may round
    # either way: each rounded figure is checked against the four-decimal one to within half a unit
    p3_four = [pos[n]["ratio"] for n in DEPTHS] + [ch[(d, "all")]["ratio"] for d in ALTS] + \
              [ch[(d, "long")]["ratio"] for d in ALTS]
    p3_got = f["p3"]
    need(len(p3_got) == 10 and all(near(x, y) for x, y in zip(p3_got, p3_four)),
         "prediction 3's figures are not the families'")
    p3_ranges = [(g["p3"][2 * i], g["p3"][2 * i + 1]) for i in range(10)]
    p3_miss = [(name, x, lo, hi) for name, x, (lo, hi) in zip(p3_names, p3_got, p3_ranges)
               if not float(lo) <= float(x) <= float(hi)]
    need(p3_miss and all(round(float(x) - float(hi), 2) == 0.01 for _, x, _, hi in p3_miss),
         "prediction 3 missed other than by 0.01 above its ranges")
    p6v, p6x, p6s = f["p6"]
    need(all(near(x, by[("phase m verdict", (n, "base", "faster"))]["ratio"]) for x, n in zip(p6x, DEPTHS))
         and all(round(float(x) - float(p), 2) == 0.01 for x, p in zip(p6x, g["p6"]))
         and p6s == ["recurs"] * 11 + [md[n]["verdict"] for n in DEPTHS], "prediction 6")
    need(f["p5"][1] is not None and all(f"{wd[(n, 3)]['prompts']} prompts kept" in f["p5"][1] for n in DEPTHS),
         "prediction 5 not scored for window 3")
    # the described
    streamed = [BASE] + [arm(n) for n in DEPTHS]
    need(sorted(win) == sorted(streamed), "the windows' arms")
    drop = {}
    for x in ("tps", "rate"):
        for w in (2, 3):
            v = [float(win[arm(n)][w][x]) / float(win[arm(n)][1][x]) for n in DEPTHS]
            need(all(y < 1 for y in v) and all(a > b for a, b in zip(v, v[1:])),
                 f"{x} in window {w} did not fall more at each deeper depth")
            drop[(x, w)] = v
    for w in (2, 3):
        need([win[a][w]["n"] for a in streamed] == [f["reached"][a][1 if w == 2 else 2] for a in streamed],
             "the windows' requests are not those that reached them")
    n1024 = [f["reached"][a][1] for a in f["reached"]]
    n2048 = [f["reached"][a][2] for a in f["reached"]]
    cut = [f["reached"][a][3] for a in f["reached"]]
    need(len(f["reached"]) == r["arms"] and {x[0] for x in f["reached"].values()} == {r["prompts"] * r["blocks"]},
         "an arm's responses")
    for d in (3, 4):
        need(float(q1w[d][1][0]) < 1 < min(float(q1w[d][2][0]), float(q1w[d][3][0])), f"depth {d} by window")
    need(float(q1w[1][1][0]) > max(float(q1w[1][2][0]), float(q1w[1][3][0])) > 1, "depth 1 by window")
    # every kind, grouped by the depth at which its rate against no speculation is highest; those
    # highest at the deepest depth are said to rise at every depth, and depth 2 over depth 3 is above
    # 1 exactly for the kinds highest at depth 2 or below
    need(sorted(k) == sorted(KIND), "the kinds are not the ten the text names")
    groups: dict = {}
    for kd in sorted(k):
        v = [float(k[kd][("pos", n)]) for n in DEPTHS]
        need(len(set(v)) == len(DEPTHS), f"{kd}: two depths tie")
        b = DEPTHS[v.index(max(v))]
        need(b != DEPTHS[0], f"{kd} is highest at depth 1")
        if b == DEPTHS[-1]:
            need(all(a < c for a, c in zip(v, v[1:])), f"{kd} is highest at depth 4 without rising at every depth")
        need((float(k[kd][("q1", 3)]) > 1) == (b <= 2),
             f"{kd}: the depth it is highest at and depth 2 over depth 3 disagree")
        groups.setdefault(b, []).append(kd)
    need(sorted(groups) == [2, 3, 4], "the kinds do not fall into the three groups the text names")

    def by_kind(q1: bool) -> str:
        """The kinds rising at every depth, then those highest at depth 2 and at depth 3."""
        def tail(g):
            return f", and depth 2 over depth 3 was {listed([k[x][('q1', 3)] for x in g])}" if q1 else ""
        g4, g2, g3 = groups[4], groups[2], groups[3]
        return (f"on {listed([KIND[x] for x in g4])} the rate against no speculation rose at every depth from 1 to "
                f"4, from {listed([k[x][('pos', 1)] for x in g4])} at depth 1 to "
                f"{listed([k[x][('pos', 4)] for x in g4])} at depth 4{tail(g4)}; on {listed([KIND[x] for x in g2])} "
                f"it was highest at depth 2, {listed([k[x][('pos', 2)] for x in g2])}{tail(g2)}; and on "
                f"{listed([KIND[x] for x in g3])} at depth 3, {listed([k[x][('pos', 3)] for x in g3])}{tail(g3)}")
    lt = f["late"]
    need(sorted(lt) == sorted(streamed) and all(lt[a][1] == lt[a][3] == 0 for a in streamed if a != BASE)
         and lt[BASE][3] == 0 and lt[BASE][1] > 0, "the window ends placed late")
    need(set(f["receive"].values()) == {"1.0000"} and len(f["receive"]) == len(streamed), "the client's receive times")
    pw = f["power"]
    need(len(pw) == r["arms"], "the decode windows' arms")
    sm = [s for s, _, _, _ in pw.values()]
    mtp_w = [pw[a][1] for a in pw if a != BASE]
    need(min(mtp_w) > pw[BASE][1], "MTP drew no more power than the baseline")
    cap = [pw[a][2] for a in pw if a != BASE]
    pc_lv, ch_lv, w_lv, d_lv = (level(by[x]["level"]) for x in
                                (("positive", (1,)), ("choice", (1, "all")), ("window", (1, 2)),
                                 ("phase m difference", (1,))))
    mv_lv = sorted({level(x["level"]) for x in mv}, key=float, reverse=True)
    need(len(mv_lv) == 2 and ch_lv == g["q1"][1] and level(kn["level"]) == "90", "the levels")
    need({x["blocks"] for x in f["rows"]} == {r["blocks"]}, "a row short of blocks")
    tm = r
    hours = f"{tm['secs'] / 3600:.1f}"
    need(float(g["cost"][3]) < tm["secs"] / 3600 < float(g["cost"][1]), "the square's length against \"Cost\"")
    # "far fewer ran to 2,048 than it took": at the baseline and depths 1 to 3 "Cost" took at least every
    # response to the long set's prompts in every block to run to 2,048
    need(max(n2048) * 2 < f["long"] * r["blocks"], "the responses that ran to 2,048 tokens are not far fewer")
    w2n = [wd[(n, 2)]["prompts"] for n in DEPTHS]
    w3n = [wd[(n, 3)]["prompts"] for n in DEPTHS]
    pcs = [pos[n]["ratio"] for n in DEPTHS]

    # -- PREREGISTRATION.md, the results subsection
    rows = [("known negative", "depth 2 streamed against not streamed", kn["prompts"], kn,
             kn["verdict"])]
    for n in DEPTHS:
        rows.append(("positive control", f"depth {n} against no speculation", pos[n]["prompts"], pos[n],
                     "faster; eligible"))
    for d in ALTS:
        for s, name in (("all", "the 100 prompts"), ("long", "the long set")):
            rows.append(("question 1", f"depth 2 against depth {d}, {name}", ch[(d, s)]["prompts"], ch[(d, s)],
                         ch[(d, s)]["verdict"]))
    for n in DEPTHS:
        for w in (2, 3):
            x = wd[(n, w)]
            v = x["verdict"] if w == 2 else f"not judged: {x['prompts']} prompts, fewer than {g['min_window']}"
            rows.append(("question 2", f"depth {n}, window {w} over window 1", x["prompts"], x, v))
    for (fm, key), x in by.items():
        if fm == "phase m verdict":
            n, ref, what = key
            vs = "no speculation" if ref == "base" else f"depth {ref}"
            rows.append(("question 3(a)", f"window 1, depth {n} against {vs}: {what}", x["prompts"], x, x["verdict"]))
    for n in DEPTHS:
        rows.append(("question 3(b)", f"window 1, depth {n} against no speculation, this run over Phase M",
                     md[n]["prompts"], md[n], md[n]["verdict"]))
    fam_table = "\n".join(["| family | comparison | prompts | ratio | interval | verdict |", "|---|---|---|---|---|---|"]
                          + [f"| {a} | {b} | {c} | {x['ratio']} | {x['lo']} to {x['hi']} | {v} |"
                             for a, b, c, x, v in rows])
    pdesc = {
        "1": "1. the known negative's 90 % interval within 0.99 to 1.01",
        "2": "2. each of the four streamed MTP arms faster than the baseline over whole responses, and eligible",
        "3": f"3. over whole responses, rounded to two decimals: over the baseline, depth 1 {g['p3'][0]} to "
             f"{g['p3'][1]}, depth 2 {g['p3'][2]} to {g['p3'][3]}, depth 3 {g['p3'][4]} to {g['p3'][5]}, depth 4 "
             f"{g['p3'][6]} to {g['p3'][7]}; depth 2 over depth 1, 3 and 4, {g['p3'][8]} to {g['p3'][9]}, "
             f"{g['p3'][10]} to {g['p3'][11]}, {g['p3'][12]} to {g['p3'][13]} over the 100 prompts and "
             f"{g['p3'][14]} to {g['p3'][15]}, {g['p3'][16]} to {g['p3'][17]}, {g['p3'][18]} to {g['p3'][19]} over "
             "the long set",
        "4": "4. depth 2 not shown more than 2 % slower than depth 1, 3 or 4 on either set, so no alternative passes "
             "and the depth stays at 2",
        "5": f"5. MTP's gain in windows 2 and 3 against window 1 rounds to {g['p5'][0]} to {g['p5'][1]} at each of "
             "depths 1 to 4",
        "6": f"6. on window 1, depths 1 to 4 over the baseline round to {listed(list(g['p6']))}, as in Phase M; "
             "Phase M's verdicts recur; for no depth is window 1 shown to differ from Phase M",
    }
    differ = [n for n in DEPTHS if md[n]["verdict"] == "differs from Phase M"]
    pres = {
        "1": f"hit: {kn['ratio']}, {kn['lo']} to {kn['hi']}",
        "2": "hit",
        "3": f"miss: {', '.join(p3_got[:4])}; {', '.join(p3_got[4:7])}; {', '.join(p3_got[7:])}",
        "4": "hit",
        "5": "not scored: window 3 not judged at any depth",
        "6": f"miss: {', '.join(p6x)}; all {WORDS[len(mv)]} verdicts recur; depths {listed([str(n) for n in differ])} "
             "differ from Phase M",
    }
    pred_table = "\n".join(["| prediction | result |", "|---|---|"]
                           + [f"| {pdesc[n]} | {pres[n]} |" for n in ("1", "2", "3", "4", "5", "6")])
    m_pc = [r2(x) for x in g["p6"]]
    res_parts = [
        RESULTS + DATE,
        para(f"Run `results/{run.name}`, on main at {tm['commit'][:7]}, after the load pilot "
             f"`results/pilot/{tm['pilot'].name}` on the same commit and the new file, which the driver's control "
             "accepted (`i_control_check.txt`).",
             f"The driver started at {tm['driver']:%H:%M} on {tm['driver']:%Y-%m-%d}, the square ran from "
             f"{tm['start']:%H:%M:%S} to {tm['end']:%H:%M:%S} ({tm['secs']:,} s, or {hours} h, against the "
             f"{g['cost'][1]} to {g['cost'][2]} h of \"Cost\" if every response Phase M cut at 512 tokens ran on to "
             f"2,048, and {g['cost'][3]} h if none ran past 512), and the driver wrote `RUN_COMPLETE` at "
             f"{tm['rc']:%H:%M:%S}.",
             f"Report: `analysis/{report.name}` (`analysis/i_report.py`, which reproduces it byte for byte from the "
             "run's directory).", "The run gives verdicts."),
        para("The square was shorter than \"Cost\" because far fewer responses ran to 2,048 tokens than it took: of "
             f"each arm's {r['prompts'] * r['blocks']} responses, {min(n1024)} to {max(n1024)} reached 1,024 tokens "
             f"and {min(n2048)} to {max(n2048)} reached 2,048, while \"Cost\" took every response Phase M cut at 512 "
             "tokens to run on to 2,048, and on the new file Phase M had cut every response to the long set's "
             f"{f['long']} prompts at the baseline and depths 1 to 3."),
        para("Before the square the driver checked the old file's two splits and the new first split against their "
             "sha256, and found the new directory's second split to be the old one's file (`m_models_check.txt`).",
             "The card ran at stock clocks throughout.",
             f"The driver read the offsets as {tm['offsets'][0]} and {tm['offsets'][1]}, set both to 0, read back 0 "
             f"and 0, recorded maximum clocks of {int(tm['max'][0]):,} and {int(tm['max'][1]):,} MHz and passed "
             f"`bench/gpu_state.sh --expect-zeroed {tm['max'][0]},{tm['max'][1]}`; at the end it restored "
             f"+{tm['offsets'][0]} and +{tm['offsets'][1]}, read them back and passed `--expect` (`offsets.txt`)."),
        para(f"**Requests and crashes.** {f['counted'][0]:,} of {total:,} requests counted: {WORDS[r['arms']]} arms, "
             f"{WORDS[r['blocks']]} blocks, {r['prompts']} prompts.",
             "Every request counted at its first attempt, so both retry rounds had nothing to send, and no prompt "
             "was left out by the 32-token or ending rule.",
             "No server crashed and nothing hung: no P, D or O crash in any arm, and `kernel.log` holds no Xid line "
             "(\"-- No entries --\").",
             f"The crash rule finds none of the {WORDS[len(f['crash_lines'])]} MTP arms failing (each 0 own crashes "
             "against its baseline's 0, p 1.0000).",
             f"The {tm['piece_prompts']} prompts processed in a piece of 150 to 340 tokens were answered in all "
             f"{tm['piece_requests']:,} of their requests."),
        para(f"**The families** (ratios over whole responses but in questions 2 and 3; {WORDS[r['blocks']]} blocks "
             f"in every row; 90 % interval for the known negative, {pc_lv} % for the positive control, {ch_lv} % for "
             f"question 1, whose upper end is the registered one-sided {g['q1'][0]} % bound, {w_lv} % for question "
             f"2, Phase M's {listed([x + ' %' for x in mv_lv])} for question 3(a), and {d_lv} % for question 3(b); \"prompts\" counts "
             "those kept):"),
        fam_table,
        para("The known negative held: streamed against not streamed, the depth-2 server's 90 % interval, "
             f"{kn['lo']} to {kn['hi']}, lies within 0.99 to 1.01, and the two depth-2 arms gave the same text in "
             f"all {f['same_text'][0]} request pairs (described, not judged).",
             "Each streamed MTP arm was faster than no speculation over whole responses, and each depth eligible, "
             "its lower bound above 1.01."),
        para(f"**Question 1.** Depth 2 was not shown more than 2 % slower than depth 1, 3 or 4 on either set: the "
             f"upper ends of its intervals against them were {listed([ch[(d, 'all')]['hi'] for d in ALTS])} over "
             f"the 100 prompts and {listed([ch[(d, 'long')]['hi'] for d in ALTS])} over the long set, each above "
             f"{q1_bound}.", "No alternative passes, and question 1 leaves depth 2 where it is.",
             f"Over the 100 prompts depth {best} had the highest estimate against no speculation, "
             f"{pos[best]['ratio']}, and depth 2 ran at {ch[(best, 'all')]['ratio']} of it; over the long set depth "
             f"2's estimate was above each alternative's, at {listed([ch[(d, 'long')]['ratio'] for d in ALTS])} of "
             "depths 1, 3 and 4."),
        para(f"**Question 2.** In window 2, tokens 513 to 1,024, MTP's gain over no speculation against window 1 "
             f"was {listed([wd[(n, 2)]['ratio'] for n in DEPTHS])} at depths 1 to 4, over "
             f"{listed([str(x) for x in w2n])} prompts, and at no depth was a fall or a rise shown.",
             f"Window 3, tokens 1,025 to 2,048, was not judged at any depth: {listed([str(x) for x in w3n])} prompts "
             f"had pairs that reached 2,048 tokens in at least {g['min_blocks'][0]} of the {g['min_blocks'][1]} "
             f"blocks, fewer than the {g['min_window']} a window comparison needs.",
             "Question 2 is therefore answered only up to 1,024 tokens, and only on the prompts whose responses "
             "ran that long, which is what Phase H's prompts give."),
        para(f"**Question 3.** On window 1, all {WORDS[len(mv)]} of Phase M's verdicts recur: each depth faster than "
             "no speculation and eligible, and against depth 3, Phase M's reference, depth 1 more than 2 % slower "
             "and depths 2 and 4 not.",
             f"Against Phase M's run, window 1 differs at depths 3 and 4, at {md[3]['ratio']} and {md[4]['ratio']} "
             f"of Phase M's ratio, and no difference is shown at depths 1 and 2, at {md[1]['ratio']} and "
             f"{md[2]['ratio']}.",
             "The registration expected a difference most likely at depths 3 and 4, where the step that generates "
             "token 512 may add up to the depth's tokens to window 1 while Phase M's server shortened its drafts "
             "near the cap; the session and streaming are its other two sources, and the design does not separate "
             "them."),
        para("**Decision.** The known negative held and every streamed MTP arm was shown faster than no "
             "speculation, so the rule applies, and neither depth-2 arm fails the crash rule.",
             f"No alternative passes question 1, so D is depth 2, and depth 2 is eligible: later phases keep the "
             f"{f['later'][1]} file at depth {f['later'][2]}, for {f['later'][3]}, on the {f['later'][0]} build; "
             f"{f['later'][4]}.",
             "Requests of 65,536 tokens or more, and phases with thinking off or requests in flight, keep what "
             f"Phase M decided for them, the {f['others'][0]} file at depth {f['others'][1]}; this run changes "
             "nothing there.", "Questions 2 and 3 change nothing.",
             "The decision was measured with the card at stock clocks."),
        "**Predictions.**",
        pred_table,
        para(f"Prediction 3 missed at {WORDS[len(p3_miss)]} of its ten figures, each 0.01 above its range: "
             + listed([f"{name} at {x} ({lo} to {hi})" for name, x, lo, hi in p3_miss])
             + f"; the other {WORDS[10 - len(p3_miss)]} were in their ranges.",
             "Prediction 6 missed in two ways: each depth's window-1 ratio, "
             f"{listed([by[('phase m verdict', (n, 'base', 'faster'))]['ratio'] for n in DEPTHS])}, rounded to "
             f"{listed(p6x)}, 0.01 above the {listed(m_pc)} predicted from Phase M, and window 1 differed from "
             f"Phase M at depths {listed([str(n) for n in differ])}; Phase M's verdicts recurred.",
             "Prediction 5 was not scored, since window 3 was not judged at any depth."),
        para(f"**Described, not judged.** The known negative over the long set was {f['kn_long'][0]} (90 %: "
             f"{f['kn_long'][1]} to {f['kn_long'][2]}), and over the {f['kn_2048'][0]} request pairs that reached "
             f"2,048 tokens {f['kn_2048'][1]} ({f['kn_2048'][2]} to {f['kn_2048'][3]}).",
             "By window, tokens a step and rates fell after window 1 at every depth, and more at the deeper "
             "depths: tokens a step in windows 1, 2 and 3 were "
             + listed([f"{listed([win[arm(n)][w]['tps'] for w in (1, 2, 3)])} at depth {n}" for n in DEPTHS])
             + ", and the median rates "
             + listed([f"{listed([win[arm(n)][w]['rate'] for w in (1, 2, 3)])} tok/s at depth {n}" for n in DEPTHS])
             + f", against {listed([win[BASE][w]['rate'] for w in (1, 2, 3)])} without speculation.",
             f"Window 1 holds every response and windows 2 and 3 only those that ran that far "
             f"({min(n1024)} to {max(n1024)} and {min(n2048)} to {max(n2048)} of each arm's "
             f"{r['prompts'] * r['blocks']}), so these compare different requests and are confounded with the kind "
             "of prompt, as the registration says of differences between prompts.",
             "Between requests in the same way, depth 2 against depths 3 and 4 was "
             f"{q1w[3][1][0]} and {q1w[4][1][0]} in window 1, {q1w[3][2][0]} and {q1w[4][2][0]} in window 2 and "
             f"{q1w[3][3][0]} and {q1w[4][3][0]} in window 3, and against depth 1 "
             f"{listed([q1w[1][w][0] for w in (1, 2, 3)])}: the deeper depths lost ground to depth 2 after window 1.",
             "Weighted by tokens (each arm's tokens over its decode time, summed over prompts), depths 1 to 4 ran at "
             f"{listed([f['weighted'][(arm(n), BASE)] for n in DEPTHS])} of no speculation, depth 2 at "
             f"{listed([f['weighted'][(arm(2), arm(d))] for d in ALTS])} of depths 1, 3 and 4, and streamed at "
             f"{f['weighted'][(arm(2), NOSTREAM)]} of not streamed.",
             f"Of each arm's responses, {min(cut)} to {max(cut)} reached 2,048 tokens with no answer text.",
             f"By kind of prompt (geometric means of per-request ratios), {by_kind(True)}.",
             f"Of the window ends, {lt[BASE][1]} of the baseline's {lt[BASE][2]} in window 1 were placed late, and "
             "none at any depth with MTP; in the median request of every streamed arm the client's span between "
             f"the first and last step ends was the server's ({f['receive'][BASE]}).",
             f"In decode windows the card ran at a mean SM clock of {min(sm):,} to {max(sm):,} MHz in every arm, at "
             f"{pw[BASE][1]} W without speculation and at {min(mtp_w)} to {max(mtp_w)} W with it, the power cap "
             f"reached in {min(cap)} to {max(cap)} of an MTP arm's samples."),
    ]
    out["PREREGISTRATION.md, the results"] = "\n\n".join(res_parts)

    # -- the README's Phase I section
    table = "\n".join(
        [f"| depth | against no speculation ({pc_lv} %) | depth 2 against it, the 100 prompts ({ch_lv} %) | depth 2 "
         f"against it, the long set ({ch_lv} %) | tokens a step in windows 1, 2 and 3 |", "|---|---|---|---|---|"]
        + [" | ".join([f"| {n}", pos[n]["ratio"]]
                      + ([f"{ch[(n, s)]['ratio']} ({ch[(n, s)]['lo']} to {ch[(n, s)]['hi']})" for s in ("all", "long")]
                         if n != 2 else ["not compared", "not compared"])
                      + [", ".join(win[arm(n)][w]["tps"] for w in (1, 2, 3))]) + " |" for n in DEPTHS])
    sec = [
        README_HEADING,
        para("Phases H and M cut every response at 512 tokens.",
             f"At {f['long']} of the {r['prompts']} prompts every response of Phase H's #33778 build ran to that "
             "cap; these prompts are the long set.",
             "Phase I let responses run to 2,048 tokens and read each one in three windows, tokens 1 to 512, 513 to "
             "1,024 and 1,025 to 2,048, from the timings the server streams with each step.",
             "It ran Phase M's new file without speculation and at depths 1 to 4 on Phase H's server and "
             f"{r['prompts']} prompts, one request at a time, with thinking on, in {WORDS[r['blocks']]} blocks, and "
             "depth 2 a second time without streaming, as the known negative.", "It ran at stock clocks."),
        table,
        para(f"All {total:,} requests counted, and none crashed.",
             f"Streamed against not streamed, depth 2 ran at {kn['ratio']}, its 90 % interval, {kn['lo']} to "
             f"{kn['hi']}, within 0.99 to 1.01, and the two gave the same text in all {f['same_text'][0]} request "
             "pairs, so the known negative held.",
             f"Over whole responses each depth was faster than no speculation, its {pc_lv} % interval above 1.01; "
             "the tokens a step are described, not judged."),
        para(q1_line,
             f"Most responses stopped well before 2,048 tokens: only {min(n1024)} to {max(n1024)} of each arm's "
             f"{r['prompts'] * r['blocks']} reached 1,024 tokens, and {min(n2048)} to {max(n2048)} reached 2,048.",
             f"Depth 2's one-sided upper bounds against depths 1, 3 and 4 were "
             f"{listed([ch[(d, 'all')]['hi'] for d in ALTS])} over the 100 prompts and "
             f"{listed([ch[(d, 'long')]['hi'] for d in ALTS])} over the long set, each above {q1_bound}.",
             f"Depth {best} had the highest estimate against no speculation, {pos[best]['ratio']}, and depth 2 ran at "
             f"{ch[(best, 'all')]['ratio']} of it; over the long set depth 2's estimate was above each "
             "alternative's.", d2_line),
        para(f"In window 2 MTP's gain over no speculation, against the same responses' window 1, was "
             f"{listed([wd[(n, 2)]['ratio'] for n in DEPTHS])} at depths 1 to 4, over the "
             f"{min(w2n)} to {max(w2n)} prompts whose responses reached 1,024 tokens in enough blocks, and no fall "
             "or rise was shown at any depth.",
             f"Window 3 could not be judged: {min(w3n)} to {max(w3n)} prompts reached 2,048 tokens in enough "
             f"blocks, and a window needs {g['min_window']}.",
             "So the question of how MTP's gain runs past 512 tokens was answered only up to 1,024 tokens, and only "
             "on the prompts that ran that long; that is what Phase H's prompts give."),
        para("On the first 512 tokens Phase M's verdicts recur: each depth faster than no speculation and "
             "eligible, depth 1 more than 2 % slower than depth 3 and depths 2 and 4 not.",
             f"Against Phase M's run, window 1 differed at depths 3 and 4, at {md[3]['ratio']} and {md[4]['ratio']} "
             "of Phase M's ratio, and no difference was shown at depths 1 and 2.",
             "The registration expected this most likely at depths 3 and 4: the step that generates token 512 can "
             "add up to the depth's tokens to window 1, while Phase M's server shortened its drafts near the cap; "
             "the session and streaming could also cause it, and this run does not separate them."),
        para("Described, not judged: tokens a step and rates fell after window 1 at every depth, and more at the "
             "deeper depths.",
             "At depth 2, tokens a step went from "
             f"{win[arm(2)][1]['tps']} in window 1 to {win[arm(2)][2]['tps']} and {win[arm(2)][3]['tps']}, and at "
             f"depth 4 from {win[arm(4)][1]['tps']} to {win[arm(4)][2]['tps']} and {win[arm(4)][3]['tps']}.",
             "Against depths 3 and 4, depth 2 ran at "
             f"{q1w[3][1][0]} and {q1w[4][1][0]} in window 1, {q1w[3][2][0]} and {q1w[4][2][0]} in window 2 and "
             f"{q1w[3][3][0]} and {q1w[4][3][0]} in window 3.",
             "These compare different requests: window 1 holds every response, windows 2 and 3 only the "
             f"{min(n1024)} to {max(n1024)} and {min(n2048)} to {max(n2048)} of each arm's "
             f"{r['prompts'] * r['blocks']} that ran that far, so the change is confounded with the kind of prompt, "
             "as the registration says."),
        para(f"By kind of prompt (geometric means of per-request ratios, described, not judged), {by_kind(False)}."),
        para("Weighted by tokens (described, not judged), depths 1 to 4 ran at "
             f"{listed([f['weighted'][(arm(n), BASE)] for n in DEPTHS])} of no speculation.",
             f"In decode windows the card drew {pw[BASE][1]} W without speculation and {min(mtp_w)} to "
             f"{max(mtp_w)} W with it (described)."),
        para(f"Predictions {listed(hits)} hit.",
             f"Prediction 3 missed because {WORDS[len(p3_miss)]} of its ten figures rounded 0.01 above their "
             "ranges: " + listed([f"{name} at {x}" for name, x, _, _ in p3_miss]) + ".",
             "Prediction 5 was not scored, since window 3 was not judged.",
             f"Prediction 6 missed because window 1's ratios rounded to {listed(p6x)}, 0.01 above Phase M's at "
             f"every depth, and differed from Phase M's at depths {listed([str(n) for n in differ])}."),
        para(f"Later phases keep the {f['later'][1]} file at depth {f['later'][2]}, for {f['later'][3]}, on the "
             f"{f['later'][0]} build; {f['later'][4]}.",
             "Requests of 65,536 tokens or more, and phases with thinking off or requests in flight, stay on the "
             f"{f['others'][0]} file at depth {f['others'][1]}, as Phase M decided; this run did not measure them.",
             "Questions 2 and 3 change nothing."),
        para("These rates were measured at stock clocks, so they are not comparable with Phases A to F.",
             f"[Verdicts and caveats](PREREGISTRATION.md#phase-i-results-{DATE}),",
             f"[report](analysis/{report.name}),", f"[raw data](results/{run.name})."),
    ]
    out["README.md, the Phase I section"] = "\n\n".join(sec)

    # -- the README's other parts that name Phase I
    out["README.md, the clocks"] = para(
        "**The card is overclocked.** A service on this host adds 100 MHz to the graphics clock and 800 MT/s to the "
        "memory transfer rate at every boot, and every phase up to F ran in that state.",
        "Phases G, H, M and I and the zeroed half of one diagnostic replay, in [the crashes](#the-crashes), ran with "
        "both offsets at 0, the card's stock clocks.",
        "Compare the numbers of Phases L1 to F with each other, not with those of Phases G, H, M and I or with a "
        "card at stock clocks "
        "([erratum](PREREGISTRATION.md#erratum-the-card-ran-with-clock-offsets-in-every-phase-2026-12-05)).")
    out["README.md, the status"] = para(
        f"**Status, {DATE}:** phases L1 to L3, A, its replication A2, B, D, E, F, G, H, M and I have run.",
        "Phases G, H, M and I ran at stock clocks.")
    out["README.md, what it found"] = para(
        "**On responses of up to 2,048 tokens depth 2 held, and how MTP's gain runs past 512 tokens was answered "
        "only up to 1,024.**",
        f"Over whole responses, decoding ran {listed(pcs)} times as fast as without speculation at depths 1 to 4, "
        f"and depth 2 was not shown more than 2 % slower than depth 1, 3 or 4 on Phase H's {r['prompts']} prompts or "
        f"on the {f['long']} at which every response of Phase H's #33778 build had run to 512 tokens, so it "
        f"stays, though only {min(n1024)} to {max(n1024)} of each arm's {r['prompts'] * r['blocks']} responses "
        "reached 1,024 tokens.",
        f"In tokens 513 to 1,024, at {min(w2n)} to {max(w2n)} prompts, MTP's gain was not shown to change at any "
        "depth; too few responses ran to 2,048 tokens to judge tokens 1,025 to 2,048.",
        f"Later phases keep the {f['later'][1]} file at depth {f['later'][2]} for one request at a time.",
        f"Measured at stock clocks. [I]({ANCHOR})", initial="- ", indent="  ")
    out["README.md, the crashes in what it found"] = para(
        "**In the llama-server phases up to F, 18 to 36 % of runs crashed, all with the card overclocked; at stock "
        "clocks a replay and Phases G, H, M and I produced no crash.**",
        "Each crash came with an Xid 109 while a prompt was being processed, the signature of a GPU hang that a "
        "replay of prompts alone reproduced, and the server exited.",
        "In a later replay, 44 of 821 prompt requests crashed with the clock offsets and none of 9,147 with both "
        "offsets at 0, although the card ran hotter without them.",
        f"Phases G, H, M and I, at stock clocks, had no crash in 576, 3,600, {mf['total']:,} and {total:,} "
        "requests. [Crashes](#the-crashes)", initial="- ", indent="  ")
    out["README.md, the row of phases"] = (
        f"| [I]({ANCHOR}) | Does depth 2 hold when responses run to 2,048 tokens, and does MTP's gain change past 512 "
        f"tokens? | Depth 2 holds: not shown more than 2 % slower than depth 1, 3 or 4 on either set. Tokens 513 to "
        f"1,024: no change shown at {min(w2n)} to {max(w2n)} prompts; tokens 1,025 to 2,048 not judged ({min(w3n)} "
        f"to {max(w3n)} prompts). |")
    out["README.md, Phase H's setting"] = para(
        "Later phases use the #33778 build at depth 2 for one request at a time, with thinking on, on prompts below "
        "65,536 tokens.",
        "Requests of 65,536 tokens or more keep Phase G's depth 1, and phases with thinking off or requests in "
        "flight keep depth 1, as Phase E decided; those depths were chosen on the stock build, and run here on the "
        "#33778 build.",
        f"Phase M kept depth {mf['setting']} and moved it to Qwen's MTP weights of 2026-12-07; the depth-1 settings "
        f"stay on the earlier ones ([M]({M_ANCHOR})).",
        f"Phase I kept depth {f['later'][2]} with responses of up to 2,048 tokens ([I]({ANCHOR})).")
    out["README.md, the crashes"] = para(
        "Phase H, also at stock clocks and the default `-ub`, had no crash in 3,600 requests on short prompts, 612 "
        "of them on the 17 prompts processed in part as 150 to 340 tokens at once; it ran no arm with the offsets "
        "either.",
        f"Phase M, on the same prompts, at stock clocks and the default `-ub`, had no crash in {mf['total']:,} "
        f"requests, {mf['piece_requests']:,} of them on those {mf['piece_prompts']} prompts, and ran no arm with "
        "the offsets.",
        f"Phase I, on the same prompts with responses of up to 2,048 tokens, at stock clocks and the default `-ub`, "
        f"had no crash in {total:,} requests, {tm['piece_requests']:,} of them on those {tm['piece_prompts']} "
        "prompts, and ran no arm with the offsets.")
    out["README.md, not covered: clocks"] = para(
        "One card on one host, overclocked as described above in every phase but G, H, M and I.",
        initial="- ", indent="  ")
    out["README.md, not covered: prompts"] = para(
        "MT-Bench's 40 first turns, short English prompts, in Phases A and D to F, eight documents with one question "
        "each in Phase G, and 100 prompts from dolly, GSM8K and HumanEval in Phases H, M and I; responses up to 512 "
        "tokens, and up to 2,048 in Phase I, thinking on, greedy decoding.", initial="- ", indent="  ")
    out["README.md, not covered: sessions"] = para(
        "Each phase's comparisons ran in one session; only Phase A was repeated, as A2, a day later. Phase M's "
        "old-file arms against Phase H's run of them, and Phase I's first 512 tokens against Phase M's run, compare "
        "two sessions.", initial="- ", indent="  ")
    out["README.md, the GPU row"] = (
        "| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W (the card's default); +100 MHz graphics and +800 "
        "MT/s memory offsets in every phase but G, H, M and I, which ran at stock clocks |")

    # -- docs/xid_findings.md
    out["docs/xid_findings.md, Phase I"] = para(
        "Phase I, at stock clocks and the default `-ub`, on Phase H's server and prompts with responses of up to "
        f"2,048 tokens, had no crash in its load pilot ({tm['pilot_requests']} requests) or its run ({total:,} "
        "requests), and the kernel logs of both hold no Xid line (PREREGISTRATION.md, \"Phase I results, "
        f"{DATE}\").",
        f"The {tm['piece_prompts']} prompts processed in a piece of 150 to 340 tokens had {tm['piece_requests']:,} "
        "requests in the run, all answered.",
        "As with Phases G, H and M, this does not show that the offsets caused the earlier crashes: no arm of Phase "
        "I ran with the offsets.")
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("usage: i_results.py results/i1_<stamp>")
    run = Path(argv[0])
    run = run if run.is_absolute() else ROOT / run
    for name, text in texts(run).items():
        print(f"<!-- {name} -->\n{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
