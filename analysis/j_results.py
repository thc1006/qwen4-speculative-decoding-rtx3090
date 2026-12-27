"""Phase J's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase J results" subsection, the README's
Phase J section and every other README part that names Phase J, and
docs/xid_findings.md's Phase J paragraph, from three sources: the run's
committed report (analysis/j_report_<run>.md, which analysis/j_report.py
reproduces byte for byte from the run's directory), the run's own files, and
Phase J's registration (its section of PREREGISTRATION.md before the results,
its pilot's addendum included). Phase M's and Phase I's committed reports give
the figures of those phases that the shared parts quote. Every figure comes
from them, and so does every direction and verdict word: where a sentence's
shape assumes a direction, an order or a verdict, the script checks the figures
against it and stops when they do not fit, rather than print a sentence the
data do not support.

The README parts that say what later phases use for requests of 65,536 tokens
or more (Phase G's finding, its row and its setting, and Phase H's setting),
and what the results do not cover of sessions and long prompts, name Phase J
with the earlier phases; this script prints them. The parts that list the
phases run at stock clocks, their crashes and the card's row name Phase K too,
and analysis/k_results.py prints them. analysis/i_results.py prints the parts
that name Phase I alone, and analysis/m_results.py those that name Phase M
alone.

tests/test_j_results.py holds each committed text to this output byte for
byte.

    python3 analysis/j_results.py results/j1_20261213_055404
"""
from __future__ import annotations

import json
import re
import sys
import textwrap
from datetime import datetime
from pathlib import Path

import disclosures as DS
import i_results as IR
import j_report as JR
import m_results as MR

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-13"
RESULTS = "### Phase J results, "
README_HEADING = "### J: the old file at depth 1 against the new file at long context"
ANCHOR = "#j-the-old-file-at-depth-1-against-the-new-file-at-long-context"
G_ANCHOR = "#g-mtp-at-long-context"
M_ANCHOR = "#m-the-mtp-head-of-2026-12-07"
I_ANCHOR = "#i-mtp-depth-on-responses-of-up-to-2048-tokens"
M_REPORT = ROOT / "analysis" / "m_report_m1_20261210_164550.md"
I_REPORT = ROOT / "analysis" / "i_report_i1_20261212_075103.md"
I_RUN = ROOT / "results" / "i1_20261212_075103"
G_REPORT = ROOT / "analysis" / "g_report_g1_20261208_110258.md"
J_RUN = ROOT / "results" / "j1_20261213_055404"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
         11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen"}
BASE, O1, NOSTREAM = JR.BASE, JR.O1, JR.NOSTREAM
N1, N2, N3 = JR.NEW[1], JR.NEW[2], JR.NEW[3]
MID = 65536
NAME = {BASE: "no speculation", O1: "the old file at depth 1", N1: "the new file at depth 1",
        N2: "the new file at depth 2", N3: "the new file at depth 3"}
SETTINGS = (O1, N2, N3)          # the three a decision may give: the positive control's arms
CANDIDATES = (N2, N3)
# the README table's rows, the decision's settings first
# the report's sensitivity readings, in its order, as the text names them
SENSITIVITY = ["every family over whole responses", "windows ending at k - 16 (the known negative is the main "
               "reading's)", "without the cells holding a repetition loop", "without requests sent within 60 s of "
               "their server becoming ready", "without requests answered in a retry round"]
ROWS = ((O1, "old file, depth 1"), (N1, "new file, depth 1"), (N2, "new file, depth 2"), (N3, "new file, depth 3"))


def need(ok: bool, why: str) -> None:
    """The words printed assume this; when the figures do not fit them, stop."""
    if not ok:
        raise SystemExit(f"j_results: the text does not fit the data: {why}")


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
    """A level as the text gives it: 90.00 as 90, 97.50 as is."""
    return x[:-3] if x.endswith(".00") else x


def near(rounded: str, four: str) -> bool:
    """A figure the report rounded to two decimals is the four-decimal one's, to within half a unit."""
    return abs(float(rounded) - float(four)) <= 0.00505


def span(xs: list) -> str:
    """'a' when every one is a, else 'least to most'."""
    lo, hi = min(xs, key=float), max(xs, key=float)
    return lo if float(lo) == float(hi) else f"{lo} to {hi}"


def lv_of(x: str) -> int:
    return int(x.replace(",", ""))


# ---- the report -----------------------------------------------------------------------
def facts(rep: str) -> dict:
    """The figures the documents quote, as the report prints them."""
    f: dict = {}

    def one(pat: str, text: str = rep, flags: int = re.M):
        m = re.search(pat, text, flags)
        need(m is not None, f"the report has no line matching {pat[:60]!r}")
        return m

    def part(a: str, b: str | None) -> str:
        need(a in rep and (b is None or b in rep), f"the report has no part {a!r}")
        i = rep.index(a)
        return rep[i:rep.index(b, i)] if b else rep[i:]
    f["run"] = one(r"^# Phase J report: (\S+)$").group(1)
    head = rep[:rep.index("## Families")] if "## Families" in rep else ""
    f["gated"] = "No verdicts" in head
    m = one(r"^Context (\d+), levels 65,536 and ([0-9,]+); limits .*\.$")
    f["ctx"], f["top"] = m.group(1), lv_of(m.group(2))
    rows = []
    for r in part("## Families", "## Crash rule").splitlines():
        c = r.split(" | ")
        if r.startswith("| ") and len(c) == 6 and c[3] != "estimate" and not c[3].startswith("-"):
            lo, hi = DECIMAL.findall(c[4])[:2]
            rows.append({"family": c[0][2:], "comparison": c[1], "level": c[2], "ratio": c[3], "lo": lo, "hi": hi,
                         "pct": re.search(r"\(([0-9.]+) %\)", c[4]).group(1), "verdict": c[5].rstrip(" |")})
    f["rows"] = rows
    by: dict = {}
    for r in rows:
        m = re.fullmatch(r"(\S+) against (\S+)", r["comparison"])
        need(m is not None, f"a comparison the text does not know: {r['comparison']}")
        key = (r["family"], m.group(1), m.group(2), r["level"])
        need(key not in by, f"two rows for {key}")
        by[key] = r
    f["by"] = by
    f["crash"] = re.findall(r"^- (\S+): (\d+) own crashes on ([0-9,]+) prompt tokens against the baseline's (\d+) on "
                            r"([0-9,]+); p (\S+?)( \(fails\))?$", part("## Crash rule", "## Decision"), re.M)
    dec = part("## Decision", "## Predictions")
    f["setting"] = one(r"^Setting for requests of 65,536 tokens or more: (.*)\.$", dec).group(1)
    f["both_pass"] = "\nBoth candidates pass; the choice between them is Phase A's form on point estimates, untested.\n" \
        in dec
    f["readme"] = re.findall(r"^> (.*)$", dec, re.M)
    pre = part("## Predictions", "## Sensitivity readings")
    f["predictions"] = [(m.group(1), m.group(2), m.group(3) or "") for m in re.finditer(
        r"^- (\d)\. .*?: (hit|miss|not scored)(?: \((.*)\))?$", pre, re.M)]
    p3 = one(r"^- 3\. .*: (?:hit|miss) \((.*)\)$", pre).group(1)
    f["p3"] = [(a, b, lv_of(lv), x) for a, b, lv, x in re.findall(r"(\S+) over (\S+) at ([0-9,]+) ([0-9.]+)", p3)]
    f["p5"] = one(r"^- 5\. .*: (?:hit|miss) \(([0-9.]+), ([0-9.]+)\)$", pre).groups()
    f["sens"] = re.findall(r"^- (.*?): (.*)$", part("## Sensitivity readings", "## Described, not judged"), re.M)
    des = part("## Described, not judged", None)
    ks = {}
    for m in re.finditer(r"^\| ([bc]\d) \| ([0-9,]+) \| (\d+) \| ([^|]+) \| (\d+) \| ([0-9.]+) \| (yes|no) \|$", des,
                         re.M):
        ks[(m.group(1), lv_of(m.group(2)))] = {"k": int(m.group(3)), "g": int(m.group(5)), "far": m.group(7)}
    f["k"] = ks
    m = one(r"^Window ends placed more than the depth past token k: (\d+)\. Windows not placed: (\d+)\. Tokens "
            r"without a chunk of their own, over the counted streamed requests: (\d+)\.$", des)
    f["late"], f["unplaced"], f["chunkless"] = (int(x) for x in m.groups())
    f["n1_base"] = {lv_of(lv): (x, lo, hi) for lv, x, lo, hi in re.findall(
        r"^- the new file at depth 1 against no speculation at ([0-9,]+): ([0-9.]+) \(([0-9.]+) to ([0-9.]+), 99\.17 "
        r"%\)$", des, re.M)}
    f["rule_a"] = {lv_of(lv): (int(d), int(h), x) for lv, d, h, x in re.findall(
        r"^- Phase A's rule among the new file's depths 1 to 3 at ([0-9,]+): depth (\d) \(the highest, depth (\d), at "
        r"([0-9.]+)\)$", des, re.M)}
    f["same"] = {(a, b): (int(x), int(n)) for a, b, x, n in re.findall(
        r"^- (\S+) and (\S+): the same text in (\d+) of (\d+) requests both counted$", des, re.M)}
    f["vs_g"] = {(a, lv_of(lv)): x for a, lv, x in re.findall(
        r"^- (\S+) at ([0-9,]+) over Phase G's \S+, whole responses: ([0-9.]+)$", des, re.M)}
    f["acc"] = {(a, lv_of(lv)): v.split(", ") for a, lv, v in re.findall(
        r"^- (\S+) at ([0-9,]+): ([0-9., ]+)$", part("### Acceptance by draft position", "### Clocks and power"), re.M)}
    f["power"] = {(a, lv_of(lv)): (int(s), int(w), int(c), int(n)) for a, lv, s, w, c, n in re.findall(
        r"^- (\S+) at ([0-9,]+): SM (\d+) MHz, (\d+) W, power cap in (\d+) of (\d+) samples$", des, re.M)}
    f["pp"] = {a: (x, y) for a, x, y in re.findall(r"^- (\S+): 65,536: ([0-9.]+); 113,664: ([0-9.]+)$",
                                                   part("### Prompt processing time", "### Tokens a step"), re.M)}
    f["tps"] = {a: (x, y) for a, x, y in re.findall(r"^- (\S+): 65,536: ([0-9.]+); 113,664: ([0-9.]+)$",
                                                    part("### Tokens a step", "### Crashes by arm"), re.M)}
    cr = part("### Crashes by arm", None)
    f["crash_classes"] = re.findall(r"^- (\S+): (.*)$", cr, re.M)
    f["xid"] = one(r"^- Xid lines in the kernel log: (\d+)$", cr).group(1)
    f["notes"] = "## Notes" in rep
    return f


def m_facts() -> dict:
    """Phase M's figures the shared parts quote: its requests counted, the new head at depth 1
    against the old, the new file at depth 2 against no speculation, and the requests on the
    prompts processed in a piece of 150 to 340 tokens, as analysis/i_results.py reads them."""
    f = MR.facts(M_REPORT.read_text(encoding="utf-8"))
    head = f["by"][("head", (1,))]
    need(head["verdict"].startswith("slower;") and float(head["ratio"]) < 1, "Phase M's head at depth 1 is not slower")
    pos2 = f["by"][("positive control", (2,))]
    return {**IR.m_facts(), "head1": head["ratio"], "pos2": pos2["ratio"]}


def i_facts() -> dict:
    """Phase I's requests counted and its requests on the 17 prompts, from its report and run."""
    f = IR.facts(I_REPORT.read_text(encoding="utf-8"))
    need(f["counted"][0] == f["counted"][1], "Phase I's report did not count every request")
    r = IR.run_facts(I_RUN)
    return {"total": f["counted"][1], "piece_prompts": r["piece_prompts"], "piece_requests": r["piece_requests"]}


def g_facts() -> dict:
    """Phase G's depth 2 against no speculation at the two levels, from its committed report's
    decision rows: {level: ratio}."""
    rep = G_REPORT.read_text(encoding="utf-8")
    got = {lv_of(lv): x for lv, x in re.findall(r"^\| decision \| spec-mtpe-n2 \| ([0-9,]+) \| \d+ \| \d+ \| "
                                                r"([0-9.]+) \|", rep, re.M)}
    need(sorted(got) == [MID, JR.REG_TOP], "Phase G's report gives no depth-2 decision row at both levels")
    return got


def moved(rep: str | None = None) -> str:
    """The sentence Phase M's and Phase I's README paragraphs on later phases carry (analysis/m_results.py
    and analysis/i_results.py print it there): where Phase J moved requests of 65,536 tokens or more, as its
    committed report decides."""
    rep = (ROOT / "analysis" / f"j_report_{J_RUN.name}.md").read_text(encoding="utf-8") if rep is None else rep
    m = re.search(r"^Setting for requests of 65,536 tokens or more: (.*)\.$", rep, re.M)
    need(m is not None and m.group(1) == NAME[N2], "Phase J's report does not move these requests to the new file at "
                                                   "depth 2")
    return (f"Phase J later moved requests of 65,536 tokens or more to the new file at depth {JR.DEPTH[N2]} "
            f"([J]({ANCHOR})).")


# ---- the registration and the run --------------------------------------------------------
def registration() -> str:
    """Phase J's section of PREREGISTRATION.md before its results, its addenda included."""
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"^## Phase J:.*?(?=^## |\Z)", text, re.M | re.S)
    need(m is not None, "PREREGISTRATION.md has no Phase J section")
    s = m.group(0)
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def reg_facts(reg: str) -> dict:
    """The registered figures and sentences the results quote."""
    j = joined(reg)

    def one(pat: str):
        m = re.search(pat, j)
        need(m is not None, f"the registration has no sentence matching {pat[:60]!r}")
        return m.groups()
    g: dict = {}
    g["cost"] = one(r"and (\d+) requests in ([0-9.]+) h before the pilot, crashes and retries")
    g["margin"] = one(r"against the ([0-9,]+) MiB allowed")[0]
    g["q1"] = one(r"one-sided ([0-9.]+) % upper bound of that ratio \(the upper end of the two-sided ([0-9.]+) % "
                  r"interval\) lies below ([0-9.]+)")
    g["pc"] = one(r"over the window, ([0-9.]+) % \(Bonferroni over the six\)")[0]
    g["q2"] = one(r"([0-9.]+) % \(Bonferroni over the two levels\)")[0]
    g["q2_power"] = one(r"it shows the new file at depth 1 slower with probability ([0-9.]+) at a level whose true "
                        r"ratio is Phase M's ([0-9.]+)")
    g["short"] = one(r"on short prompts the old file at depth 1 ran at ([0-9.]+) of the new file at depth 2")[0]
    g["head1"] = one(r"was slower at depth 1 \(([0-9.]+)\)")[0]
    p3 = JR.P3.findall(j)
    need(len(p3) == 1, "the registration gives prediction 3's ranges other than once")
    g["p3"] = {}
    for i, (a, b) in enumerate(JR.P3_PAIRS):
        g["p3"][(a, b, MID)] = (p3[0][4 * i], p3[0][4 * i + 1])
        g["p3"][(a, b, JR.REG_TOP)] = (p3[0][4 * i + 2], p3[0][4 * i + 3])
    p5 = JR.P5.findall(j)
    need(len(p5) == 1, "the registration gives prediction 5's range other than once")
    g["p5"] = p5[0]
    g["extrapolated"] = "Depth 3's change with the level is extrapolated, not measured: Phase G's depth 2 lost more " \
                        "of its gain than depth 1 from 1,024 tokens to 113,664, and the model carries that on to " \
                        "depth 3." in j
    g["scenarios"] = "Scenarios a to c rest on Phase G's own measurements of these documents at these levels; d and " \
                     "e on Phase M's prompts, another set." in j
    g["phase_g"] = "that Phase G found MTP, counting the prompt's time, took longer per generated token than no " \
                   "speculation at 65,536 and 113,664 tokens" in j
    g["form"] = "If both pass, the choice is made in Phase A's form on point estimates: each is taken at its smaller " \
                "estimate over the two levels (the candidate over the old file at depth 1), the reference is the one " \
                "with the higher, and the choice is the smaller depth whose estimate is at least 0.98 of the " \
                "reference's." in j
    g["allows"] = "The run accepts a pilot of its own commit, or of an ancestor whose tree differs from the run's in " \
                  "this file alone." in j
    return g


def run_facts(run: Path) -> dict:
    r: dict = {}
    env = (run / "env.txt").read_text(encoding="utf-8")
    r["start"] = datetime.fromisoformat(re.search(r"^date: (\S+)$", env, re.M).group(1))
    r["commit"] = re.search(r"^git: ([0-9a-f]{40}) 0 modified tracked files$", env, re.M).group(1)
    done = json.loads((run / "sq1" / "RUN_COMPLETE.json").read_text(encoding="utf-8"))
    r["end"] = datetime.strptime(done["completed_at"], "%Y-%m-%dT%H:%M:%S%z")
    r["arms"], r["blocks"], r["prompts"] = len(done["arms"]), done["repeats"], done["n_prompts"]
    need(tuple(done["arms"]) == tuple(JR.ARMS), "the run's arms are not Phase J's")
    r["rc"] = datetime.fromisoformat((run / "RUN_COMPLETE").read_text(encoding="utf-8").strip())
    r["driver"] = datetime.strptime(run.name.split("_", 1)[1], "%Y%m%d_%H%M%S")
    r["secs"] = int((r["end"] - r["start"]).total_seconds())
    need(r["end"].date() == r["start"].date() == r["driver"].date() and r["secs"] > 0,
         "the square did not start and end on the driver's day")
    ctl = (run / "j_control_check.txt").read_text(encoding="utf-8").split()
    need(ctl[0] == "pass" and ctl[7] == r["commit"], "the pilot's control is not a pass for the run's commit")
    r["pilot_commit"] = ctl[4]
    r["pilot"] = run.parent / "pilot" / Path(ctl[1]).name
    pc = json.loads((r["pilot"] / "j_control.json").read_text(encoding="utf-8"))
    need(pc["verdict"] == "pass" and pc["commit"] == r["pilot_commit"] and not pc["reasons"] and not pc["margin"],
         "the pilot's control record is not the pass the check names")
    r["pilot_ctx"] = pc["ctx"]
    counts = pc["counts"]
    need(set(counts) == set(done["arms"]), "the pilot did not run the run's arms")
    need(all(not c["crashes"] for c in counts.values()), "the pilot had a crash")
    r["pilot_requests"] = sum(c["answered"] for c in counts.values())
    r["peak_base"] = counts[BASE]["peak_mib"]
    r["peak_mtp"] = sorted(c["peak_mib"] for a, c in counts.items() if a != BASE)
    r["pp"] = {lv: max(max(v[str(lv)]) for v in pc["pp"].values()) for lv in (MID, JR.REG_TOP)}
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
    m = re.fullmatch(r"check: (\d+) prompts rebuilt, 0 differences from g_prompts_manifest_(\d+)\.json\n",
                     (run / "g_prompts_check.txt").read_text(encoding="utf-8"))
    need(m is not None, "the prompts were not rebuilt without a difference")
    r["rebuilt"], r["manifest_ctx"] = int(m.group(1)), m.group(2)
    for name in ("retries_1.txt", "retries_2.txt"):
        need((run / name).read_text(encoding="utf-8") == "", f"{name} is not empty")
    # every request: its attempts and the counted ones, as analysis/j_report.py reads them
    data = JR.load(run)
    tab = JR.table(data["attempts"])
    r["attempts"], r["counted"], r["left_out"] = len(data["attempts"]), len(tab), JR.left_out(tab)
    # the prompts processed in part as 150 to 340 tokens at once: the manifest's partial pieces with
    # thinking on, at the two levels the run sent, and the run's requests on them
    man = json.loads(JR.manifest_path(r["manifest_ctx"]).read_text(encoding="utf-8"))
    src = json.loads((ROOT / "bench" / "g_sources.json").read_text(encoding="utf-8"))
    books = [d["id"] for d in src["documents"] if d["kind"] == "book"]
    code = [d["id"] for d in src["documents"] if d["kind"] == "code"]
    short = {**{b: f"b{i + 1}" for i, b in enumerate(books)}, **{c: f"c{i + 1}" for i, c in enumerate(code)}}
    piece = {}
    for p in man["prompts"]:
        if p["length"] in (MID, JR.TOPS[r["manifest_ctx"]]):
            got = [x for x in p["partial_ubatches"]["on"][1:-1] if 150 <= x <= 340]
            if got:
                piece[JR.G.tag_of(short[p["doc"]], p["length"])] = (short[p["doc"]], p["length"], got)
    r["piece"] = piece
    n = 0
    for rec in sorted((run / "sq1").glob("*__rep*.json")):
        n += sum(1 for row in json.loads(rec.read_text(encoding="utf-8"))["rows"] if row.get("tag") in piece)
    r["piece_requests"] = n
    # the new file at depth 2 against no speculation over whole responses, Phase G's estimand: the
    # report's first sensitivity reading, which it does not print by figure
    d = JR.Data(tab, r["left_out"], JR.TOPS[r["manifest_ctx"]], JR.k_of(tab, (MID, JR.TOPS[r["manifest_ctx"]])))
    r["whole_n2"] = {c["level"]: JR.ratio(c["est"]["m"]) for c in JR.comparisons(d, whole=True)
                     if c["family"] == "positive" and c["arm"] == N2}
    return r


WORDS_J = {2: "two", 6: "six", 9: "nine"}


def t2_repeat() -> dict:
    """Phase P's T2 is Phase N's Qwen4 comparison at depth 2 again: the same two arms, by name and command line
    past the port, on the same build and prompts; the days between the two runs' starts, from their
    directories' names; the other arms of Phase P's square."""
    def argvs(ph: str) -> dict:
        out = {}
        for arm, _, r in DS.later_records(ph):
            a = r["argv"]
            out.setdefault(arm, set()).add(tuple(a[:a.index("--port")] + a[a.index("--port") + 2:]))
        return out
    n, p = argvs("N"), argvs("P")
    pair = ("baseline-u4897f07-mtp1207", "spec-mtpe-n2-u4897f07-mtp1207")
    need(all(len(n[a]) == len(p[a]) == 1 and n[a] == p[a] for a in pair), "Phase P's T2 arms are not Phase N's")
    need(DS.later()["N"]["prompts"] == DS.later()["P"]["prompts"], "Phase P's prompts are not Phase N's")
    day = lambda ph: datetime.strptime(DS.LATER[ph].split("_")[1], "%Y%m%d")
    # the prompts T2 is read over: Phase P's family T leaves eight out, as its report's T2 row gives
    t2 = re.findall(r"^\| T2: [^|]*\| (\d+) \| \d+ \|", (ROOT / "analysis" / f"p_report_{DS.LATER['P']}.md")
                    .read_text(encoding="utf-8"), re.M)
    need(len(t2) == 1, "Phase P's report has no single T2 row")
    return {"days": (day("P") - day("N")).days, "others": len(p) - len(pair), "t2_prompts": int(t2[0]),
            "prompts": len(DS.later()["P"]["prompts"])}


def r_repeat() -> dict:
    """Phase R's arms at Phase P's settings are Phase P's again: depth 2 and no speculation with thinking off and
    with two and four requests in flight, by name and command line past the port, on the same prompts; the days
    between the two runs' starts and the other arms of Phase R's square."""
    def argvs(ph: str) -> dict:
        out = {}
        for arm, _, r in DS.later_records(ph):
            a = r["argv"]
            out.setdefault(arm, set()).add(tuple(a[:a.index("--port")] + a[a.index("--port") + 2:]))
        return out
    p, r = argvs("P"), argvs("R")
    six = [f"{a}-{c}" for a in ("baseline-u4897f07-mtp1207", "spec-mtpe-n2-u4897f07-mtp1207")
           for c in ("think0", "c2", "c4")]
    need(all(len(p.get(a, ())) == len(r.get(a, ())) == 1 and p[a] == r[a] for a in six),
         "Phase R's arms at Phase P's settings are not Phase P's")
    need(DS.later()["P"]["prompts"] == DS.later()["R"]["prompts"], "Phase R's prompts are not Phase P's")
    day = lambda ph: datetime.strptime(DS.LATER[ph].split("_")[1], "%Y%m%d")
    return {"days": (day("R") - day("P")).days, "others": len(r) - len(six)}


# ---- the texts ---------------------------------------------------------------------------
def until_r(lead: str) -> str:
    """The report's lead line with its last sentence in the past: Phase R has since moved the settings it left on the
    old file."""
    then = ("; the old file stays on disk for thinking off and requests in flight, which keep the old file at depth 1 "
            "as Phase M decided.")
    need(lead.endswith(then), "the report's lead line does not end with the settings it left on the old file")
    return lead[:-len(then)] + ". Thinking off and requests in flight then kept the old file at depth 1, as Phase M decided."


def texts(run: Path, rep: str | None = None) -> dict[str, str]:
    """{where: text} for every part of the documents that states Phase J's results; `rep` stands
    in for the committed report's text (the tests' doctored reports)."""
    report = ROOT / "analysis" / f"j_report_{run.name}.md"
    need(report.is_file(), f"no committed report {report.name}")
    rep = report.read_text(encoding="utf-8") if rep is None else rep
    f, g, r, mf, gf = facts(rep), reg_facts(registration()), run_facts(run), m_facts(), g_facts()
    by = f["by"]
    need(f["run"] == run.name, "the report is of another run")
    out: dict[str, str] = {}
    top = f["top"]
    LV = (MID, top)

    def lvs(x: int) -> str:
        return f"{x:,}"

    def row(fam: str, a: str, b: str, lv) -> dict:
        key = (fam, a, b, lv if isinstance(lv, str) else lvs(lv))
        need(key in by, f"the report has no row {key}")
        return by[key]

    # what every text leans on
    need(not f["gated"] and not f["notes"], "the report gives no verdicts, or notes something about the run")
    need(f["ctx"] == r["pilot_ctx"] == r["manifest_ctx"] == "114688" and top == JR.REG_TOP,
         "the run is not at the registered context")
    total = r["arms"] * r["blocks"] * r["prompts"]
    need(r["attempts"] == r["counted"] == total and int(g["cost"][0]) == total and not r["left_out"],
         "not every request counted at its first attempt")
    need(len(f["crash"]) == r["arms"] - 1 and {(x[1], x[3], x[5], x[6]) for x in f["crash"]} == {("0", "0", "1.0", "")},
         "an arm crashed")
    need({c for _, c in f["crash_classes"]} == {"none"} and len(f["crash_classes"]) == r["arms"] and f["xid"] == "0",
         "a crash or Xid line")
    need(len(r["piece"]) == 1 and r["piece_requests"] == r["arms"] * r["blocks"],
         "the prompts processed in a piece of 150 to 340 tokens are not one, answered in every request")
    _, (pdoc, plv, ppiece) = sorted(r["piece"].items())[0]
    kn = row("known negative", N2, NOSTREAM, "16 cells")
    need(kn["verdict"] == "holds" and float(kn["lo"]) > 0.99 and float(kn["hi"]) < 1.01, "the known negative did not hold")
    need(f["same"].get((N2, NOSTREAM)) == f["same"].get((O1, N1)) == (r["blocks"] * r["prompts"],) * 2,
         "the depth-1 or the depth-2 arms' texts differ")
    pos = {(a, lv): row("positive", a, BASE, lv) for a in SETTINGS for lv in LV}
    need(all(p["verdict"] == "faster; eligible" and float(p["lo"]) > 1.01 for p in pos.values()),
         "a setting not faster and eligible at both levels")
    q1 = {(b, lv): row("question 1", O1, b, lv) for b in CANDIDATES for lv in LV}
    bound = g["q1"][2]
    need(all(c["verdict"] == JR.SHOWN and float(c["hi"]) < float(bound) for c in q1.values()),
         "question 1 did not show the old file at depth 1 more than 2 % slower than both candidates at both levels")
    # Phase A's form: each candidate at its smaller estimate over the two levels, the candidate over
    # the old file at depth 1; the reference the higher; the smaller depth within 0.98 of it
    small = {b: 1 / max(float(q1[(b, lv)]["ratio"]) for lv in LV) for b in CANDIDATES}
    need(small[N3] > small[N2] >= JR.JP.NEAR * small[N3], "Phase A's form does not give depth 2 with depth 3 the "
                                                           "reference")
    need(f["setting"] == NAME[N2] and f["both_pass"], "the decision")
    # over whole responses, Phase G's depth 2 and the new file's here each lost gain from 65,536 to 113,664
    wh = r["whole_n2"]
    need(sorted(wh) == [MID, top] and float(gf[MID]) > float(gf[top]) and float(wh[MID]) > float(wh[top]),
         "over whole responses, Phase G's depth 2 or the new file's did not fall from 65,536 to 113,664")
    q2 = {lv: row("question 2", N1, O1, lv) for lv in LV}
    need(all(c["verdict"] == "not shown either way" and float(c["lo"]) < 1 < float(c["hi"]) for c in q2.values()),
         "question 2 showed the new file at depth 1 faster or slower")
    need(g["head1"] == g["q2_power"][1] == mf["head1"], "Phase M's head at depth 1 is not the registration's")
    need(len(f["rows"]) == 13, "the families' rows")
    lv_pc, lv_q1, lv_q2 = (level(row(*k)["pct"]) for k in (("positive", O1, BASE, MID), ("question 1", O1, N2, MID),
                                                             ("question 2", N1, O1, MID)))
    need(level(kn["pct"]) == "90" and lv_pc == g["pc"] and lv_q1 == g["q1"][1]
         and float(lv_q2) == float(g["q2"]), "the levels")
    need({x["pct"] for x in f["rows"] if x["family"] == "positive"} == {g["pc"]}
         and {x["pct"] for x in f["rows"] if x["family"] == "question 1"} == {lv_q1 + ".00"}
         and {x["pct"] for x in f["rows"] if x["family"] == "question 2"} == {lv_q2}, "a row at another level")
    need(g["phase_g"] and g["form"] and g["allows"] and g["extrapolated"] and g["scenarios"],
         "the registration's sentences are not its own")
    # the report's README lines, as "What follows" registers them for this case
    lead = ("For one request at a time whose requests reach 65,536 tokens or more, thinking on, the setting moves "
            "from the old file at depth 1 to the new file at depth 2: the old file at depth 1 was shown more than 2 % "
            "slower than it at both levels. Every setting with thinking on and one request at a time runs on the new "
            "file; the old file stays on disk for thinking off and requests in flight, which keep the old file at "
            "depth 1 as Phase M decided.")
    untested = "Depths 2 and 3 both passed; the choice between them, Phase A's form on point estimates, was not tested."
    pcrash = re.fullmatch(r"P crashes per attempt: (\d+) of (\d+) for the new file at depth 2, (\d+) of (\d+) without "
                          r"speculation\.", f["readme"][2] if len(f["readme"]) > 2 else "")
    need(pcrash is not None and pcrash.groups() == ("0", str(r["blocks"] * r["prompts"]))
         * 2, "the P crashes per attempt")
    measured = (f"The setting was measured at stock clocks, at 65,536 tokens and at the top level the run was held to, "
                f"{top:,}, with responses of up to 512 tokens; it rests on the decode rate alone, and Phase G found MTP, "
                "counting the prompt's time, took longer per generated token than no speculation at 65,536 and "
                "113,664 tokens.")
    q2_line = ("Question 2, beside the decision, changes nothing: the new file at depth 1 against the old at depth 1 "
               "was not shown either way at 65,536 and not shown either way at 113,664.")
    need(f["readme"] == [lead, untested, pcrash.group(0), measured, q2_line], "the report's README lines")
    # the predictions
    pred = {n: (v, d) for n, v, d in f["predictions"]}
    need(sorted(pred) == ["1", "2", "3", "4", "5"] and len(f["predictions"]) == 5, "the predictions")
    hits = sorted(n for n, (v, _) in pred.items() if v == "hit")
    need(hits == ["1", "2", "4", "5"] and pred["3"][0] == "miss", "the predictions scored")
    need(pred["1"][1] == f"{kn['lo']} to {kn['hi']}" and pred["4"][1] == NAME[N2], "predictions 1 and 4")
    # prediction 3: each rounded figure is its comparison's, and the ranges the registration's
    four = {**{(a, BASE, lv): pos[(a, lv)]["ratio"] for a in SETTINGS for lv in LV},
            **{(N1, BASE, lv): f["n1_base"][lv][0] for lv in LV},
            **{(O1, b, lv): q1[(b, lv)]["ratio"] for b in CANDIDATES for lv in LV},
            **{(N1, O1, lv): q2[lv]["ratio"] for lv in LV}}
    p3 = f["p3"]
    need([(a, b, lv) for a, b, lv, _ in p3] == [(a, b, lv) for a, b in JR.P3_PAIRS for lv in LV]
         and all(near(x, four[(a, b, lv)]) for a, b, lv, x in p3), "prediction 3's figures are not the families'")
    miss = [(a, b, lv, x, g["p3"][(a, b, lv)]) for a, b, lv, x in p3
            if not float(g["p3"][(a, b, lv)][0]) <= float(x) <= float(g["p3"][(a, b, lv)][1])]
    need(miss and all((a in CANDIDATES and b == BASE and float(x) > float(rg[1]))
                      or (a == O1 and b in CANDIDATES and float(x) < float(rg[0])) for a, b, lv, x, rg in miss),
         "prediction 3 missed other than on the side of the new file at depths 2 and 3")
    need(f["p5"] == tuple(x for a, b, lv, x in p3 if (a, b) == (N1, O1))
         and all(float(g["p5"][0]) <= float(x) <= float(g["p5"][1]) for x in f["p5"]), "prediction 5")
    # the sensitivity readings
    need([x for x, _ in f["sens"]] == SENSITIVITY and {v for _, v in f["sens"]} == {"no verdict reversed"},
         "a sensitivity reading reversed a verdict, or is not one the text names")
    # the described
    ks = f["k"]
    need(len(ks) == 16 and all(v["far"] == "no" for v in ks.values()), "a cell's k is below 0.75 of its median")
    code_k = {v["k"] for (p, _), v in ks.items() if p.startswith("c")}
    need(code_k == {512}, "a code cell's k is not the cap")
    book = sorted(((p, lv) for p, lv in ks if p.startswith("b")), key=lambda x: (int(x[0][1:]), x[1]))
    below = [x for x in book if ks[x]["k"] < ks[x]["g"]]
    need(all(ks[x]["k"] <= ks[x]["g"] for x in book) and below, "a book cell's k above Phase G's, or none below it")
    need(f["late"] == 0 and f["unplaced"] == 0, "a window end placed late, or a window not placed")
    need({lv: (d, h) for lv, (d, h, _) in f["rule_a"].items()} == {lv: (2, 3) for lv in LV}
         and all(x == pos[(N3, lv)]["ratio"] for lv, (_, _, x) in f["rule_a"].items()),
         "Phase A's rule among the new file's depths")
    need(sorted(f["vs_g"]) == sorted((a, lv) for a in (BASE, O1) for lv in LV), "the arms against Phase G's runs")
    mtp = [a for a in JR.ARMS if a != BASE]
    need(sorted(f["pp"]) == sorted(JR.ARMS), "the prompt times' arms")
    pw = f["power"]
    need(len(pw) == 2 * r["arms"], "the decode windows' arms")
    base_w = sorted(str(pw[(BASE, lv)][1]) for lv in LV)
    mtp_w = [pw[(a, lv)][1] for a in mtp for lv in LV]
    sm = [s for s, _, _, _ in pw.values()]
    caps = [c for _, _, c, _ in pw.values()]
    samples = [n for _, _, _, n in pw.values()]
    need(sorted(f["acc"]) == sorted((a, lv) for a in mtp for lv in LV)
         and all(len(f["acc"][(a, lv)]) == JR.DEPTH[a] for a in mtp for lv in LV), "acceptance by position")
    need(sorted(f["tps"]) == sorted(mtp), "tokens a step")
    tm = r
    hours = f"{tm['secs'] / 3600:.1f}"
    need(max(r["peak_base"], r["peak_mtp"][-1]) <= int(g["margin"].replace(",", "")),
         "the pilot's peaks above the margin")
    pk = r["peak_mtp"]
    pp_s = {lv: f"{r['pp'][lv]:.0f}" for lv in LV}
    mid_s, top_s = "65,536", f"{top:,}"

    def pair(a: str, b: str, fam: str) -> list[str]:
        return [row(fam, a, b, lv)["ratio"] for lv in LV]

    # -- PREREGISTRATION.md, the results subsection
    rows = [("known negative", "the new file at depth 2, streamed against not streamed", kn)]
    for a in SETTINGS:
        for lv in LV:
            rows.append(("positive control", f"{NAME[a]} against no speculation", pos[(a, lv)]))
    for b in CANDIDATES:
        for lv in LV:
            rows.append(("question 1", f"the old file at depth 1 against {NAME[b]}", q1[(b, lv)]))
    for lv in LV:
        rows.append(("question 2", "the new file at depth 1 against the old file at depth 1", q2[lv]))
    fam_table = "\n".join(["| family | comparison | level | ratio | interval | verdict |", "|---|---|---|---|---|---|"]
                          + [f"| {a} | {b} | {x['level']} | {x['ratio']} | {x['lo']} to {x['hi']} | {x['verdict']} |"
                             for a, b, x in rows])
    pdesc = {
        "1": "1. the known negative's 90 % interval within 0.99 to 1.01",
        "2": "2. the old file at depth 1 and the new file at depths 2 and 3 each faster than no speculation at both "
             "levels, and each eligible",
        "3": "3. point estimates over the window, rounded to two decimals, in the ranges the five scenarios give",
        "4": "4. the old file at depth 1 shown more than 2 % slower than the new file at depth 2 at both levels, and "
             "the rule giving the new file at depth 2",
        "5": f"5. at each level, the new file at depth 1 over the old rounding to {g['p5'][0]} to {g['p5'][1]}",
    }
    pres = {
        "1": f"hit: {kn['lo']} to {kn['hi']}",
        "2": "hit",
        "3": "miss: " + "; ".join(", ".join(x for a, b, lv, x in p3 if (a, b) == pair_) for pair_ in JR.P3_PAIRS),
        "4": f"hit: {NAME[N2]}",
        "5": f"hit: {', '.join(f['p5'])}",
    }
    pred_table = "\n".join(["| prediction | result |", "|---|---|"]
                           + [f"| {pdesc[n]} | {pres[n]} |" for n in ("1", "2", "3", "4", "5")])

    def miss_name(a, b, lv, x, rg) -> str:
        what = f"{NAME[a]} over no speculation" if b == BASE else f"the old file at depth 1 over the new at depth " \
                                                                    f"{JR.DEPTH[b]}"
        return f"{what} at {lv:,} at {x} ({rg[0]} to {rg[1]})"
    res_parts = [
        RESULTS + DATE,
        para(f"Run `results/{run.name}`, on main at {tm['commit'][:7]}, after the load pilot "
             f"`results/pilot/{tm['pilot'].name}` on {tm['pilot_commit'][:7]}, an ancestor whose tree differs from "
             "the run's in this file alone, which the driver's control accepted (`j_control_check.txt`).",
             f"The driver started at {tm['driver']:%H:%M} on {tm['driver']:%Y-%m-%d}, the square ran from "
             f"{tm['start']:%H:%M:%S} to {tm['end']:%H:%M:%S} ({tm['secs']:,} s, or {hours} h, against the "
             f"{g['cost'][1]} h of \"Cost\" before the pilot, crashes and retries), and the driver wrote "
             f"`RUN_COMPLETE` at {tm['rc']:%H:%M:%S}.",
             f"Report: `analysis/{report.name}` (`analysis/j_report.py`, which reproduces it byte for byte from the "
             "run's directory and the prompt files; in a tree without them, which are not committed, it adds a note "
             "that it could not compare them with the manifest).", "The run gives verdicts."),
        para(f"The load pilot ran at a context of {int(tm['pilot_ctx']):,} tokens and passed every check: the arms "
             f"peaked at {tm['peak_base']:,} MiB without speculation and {pk[0]:,} to {pk[-1]:,} MiB with MTP, "
             f"against the {g['margin']} MiB allowed, and none of its {tm['pilot_requests']} requests crashed.",
             f"Its longest prompt took {pp_s[MID]} s at 65,536 tokens and {pp_s[top]} s at {top:,} (`pp.json`)."),
        para("Before the square the driver checked the old file's two splits and the new first split against their "
             "sha256, found the new directory's second split to be the old one's file (`m_models_check.txt`), and "
             f"rebuilt the manifest's {tm['rebuilt']} prompts offline with no difference (`g_prompts_check.txt`).",
             "The card ran at stock clocks throughout.",
             f"The driver read the offsets as {tm['offsets'][0]} and {tm['offsets'][1]}, set both to 0, read back 0 "
             f"and 0, recorded maximum clocks of {int(tm['max'][0]):,} and {int(tm['max'][1]):,} MHz and passed "
             f"`bench/gpu_state.sh --expect-zeroed {tm['max'][0]},{tm['max'][1]}`; at the end it restored "
             f"+{tm['offsets'][0]} and +{tm['offsets'][1]}, read them back and passed `--expect` (`offsets.txt`)."),
        para(f"**Requests and crashes.** {tm['counted']} of {total} requests counted: {WORDS[r['arms']]} arms, "
             f"{WORDS[r['blocks']]} blocks, {r['prompts']} prompts.",
             "Every request counted at its first attempt, so both retry rounds had nothing to send, and no cell was "
             "left out by the 32-token or ending rule.",
             "No server crashed and nothing hung: no P, D or O crash in any arm, and `kernel.log` holds no Xid line "
             "(\"-- No entries --\").",
             f"The crash rule finds none of the {WORDS[len(f['crash'])]} MTP arms failing (each 0 own crashes against "
             "its baseline's 0, p 1.0).",
             f"The {tm['piece_requests']} requests on {pdoc} at {plv:,}, the one prompt processed in part as 150 to 340 "
             f"tokens at once ({listed([str(x) for x in ppiece])} tokens), were all answered."),
        para(f"**The families** (ratios over the window, but for the known negative, over whole responses; "
             f"{WORDS[r['blocks']]} blocks in every row; 90 % interval for the known negative, {lv_pc} % for the "
             f"positive control, {lv_q1} % for question 1, whose upper end is the registered one-sided {g['q1'][0]} % "
             f"bound, and {lv_q2} % for question 2):"),
        fam_table,
        para("The known negative held: streamed against not streamed, the new file's depth-2 server ran at "
             f"{kn['ratio']}, its 90 % interval, {kn['lo']} to {kn['hi']}, within 0.99 to 1.01, and the two depth-2 "
             f"arms gave the same text in all {f['same'][(N2, NOSTREAM)][0]} request pairs (described, not judged).",
             "The old file at depth 1 and the new file at depths 2 and 3 were each faster than no speculation at "
             "both levels, and each is eligible, its lower bound above 1.01 at both."),
        para(f"**Question 1.** The old file at depth 1 was shown more than 2 % slower than the new file at depth 2, "
             f"at {listed(pair(O1, N2, 'question 1'))} at {mid_s} and {top_s} tokens, and than the new file at depth "
             f"3, at {listed(pair(O1, N3, 'question 1'))}: the upper ends of its intervals, "
             f"{listed([q1[(N2, lv)]['hi'] for lv in LV])} against depth 2 and "
             f"{listed([q1[(N3, lv)]['hi'] for lv in LV])} against depth 3, each lie below {bound}.",
             "Both candidates pass.",
             "Phase A's form on point estimates takes each at its smaller estimate over the two levels, the "
             "candidate over the old file at depth 1: depth 3's was the higher, so it is the reference, and depth "
             f"2's was at least {bound} of it, so the form gives depth 2, the smaller depth.",
             "This choice between two candidates that pass is not tested."),
        para(f"**Question 2.** The new file at depth 1 against the old file at depth 1 was not shown faster or "
             f"slower at either level: {q2[MID]['ratio']} ({lv_q2} %: {q2[MID]['lo']} to {q2[MID]['hi']}) at "
             f"{mid_s} and {q2[top]['ratio']} ({q2[top]['lo']} to {q2[top]['hi']}) at {top_s}.",
             f"On Phase M's short prompts the new head at depth 1 was shown slower, at {mf['head1']} of the old "
             f"head's rate; the registration gave question 2 a probability of {g['q2_power'][0]} of showing the new "
             "file slower at a level whose true ratio is that one.", "Question 2 changes nothing."),
        para("**Decision.** The known negative held and each of the three settings was shown faster than no "
             "speculation, so the rule applies, and no arm fails the crash rule.",
             "Question 1 gives the new file at depth 2, which is eligible, so for later phases with one request at "
             "a time whose requests reach 65,536 tokens or more, with thinking on, the setting moves from the old "
             "file at depth 1 to the new file at depth 2, on the #33778 build.",
             "As \"What follows\" registers, every setting with thinking on and one request at a time then runs on "
             "the new file; the old file stays on disk for thinking off and requests in flight, which keep the old "
             "file at depth 1 as Phase M decided and which this run did not measure.",
             f"The P crashes per attempt were {pcrash.group(1)} of {pcrash.group(2)} for the new file at depth 2 and "
             f"{pcrash.group(3)} of {pcrash.group(4)} without speculation.",
             f"The setting was measured at stock clocks, at 65,536 tokens and at {top:,}, the top level the run was "
             "held to, with responses of up to 512 tokens; it rests on the decode rate alone, and Phase G found MTP, "
             "counting the prompt's time, took longer per generated token than no speculation at 65,536 and "
             "113,664 tokens."),
        "**Predictions.**",
        pred_table,
        para(f"Prediction 3 missed at {WORDS[len(miss)]} of its {WORDS[len(p3)]} figures: "
             + listed([miss_name(*x) for x in miss])
             + f"; the other {WORDS[len(p3) - len(miss)]} were in their ranges.",
             "Each miss lies on the same side: the new file at depths 2 and 3 ran faster against no speculation, "
             "and the old file at depth 1 slower against them, than the five scenarios gave.",
             "The scenarios take the change of MTP's gain with the prompt's length from Phase G's run of the old "
             "file on the stock build, and carry it on to depth 3, which Phase G did not run.",
             f"There, over whole responses, depth 2 fell from {gf[MID]} at {mid_s} to {gf[top]} at {top_s}; here, "
             f"over whole responses (the first sensitivity reading, described, not judged), the new file at depth 2 "
             f"fell from {wh[MID]} to {wh[top]}.",
             f"Predictions {listed(hits)} hit."),
        para(f"**Sensitivity readings.** None of the {WORDS[len(f['sens'])]} reversed a verdict: every family over "
             f"whole responses, windows that end {JR.END_GAP} tokens earlier, and leaving out the cells holding a "
             "repetition loop, the requests sent within 60 s of their server becoming ready and those answered in a "
             "retry round."),
        para(f"**Described, not judged.** The window's k was 512 at every code cell and {span([str(ks[x]['k']) for x in book])} "
             f"tokens at the book cells, against Phase G's {span([str(ks[x]['g']) for x in book])}; it was below "
             f"Phase G's at {WORDS[len(below)]} book cells, "
             + listed([f"{p} at {lv:,} ({ks[(p, lv)]['k']} against {ks[(p, lv)]['g']})" for p, lv in below])
             + ", and at no cell below 0.75 of the median length of its responses.",
             "No window end was placed more than the depth past token k and every window was placed; "
             f"{f['chunkless']:,} tokens of the counted streamed requests had no chunk of their own.",
             f"Against no speculation the new file at depth 1 ran at {listed([f['n1_base'][lv][0] for lv in LV])} at "
             f"{mid_s} and {top_s}, and Phase A's rule among the new file's depths 1 to 3 gave depth 2 at both "
             "levels, depth 3 having the highest estimate.",
             f"The two depth-1 arms gave the same text in all {f['same'][(O1, N1)][0]} request pairs.",
             "Against Phase G's runs, on the stock build and in another session, the baseline ran at "
             f"{listed([f['vs_g'][(BASE, lv)] for lv in LV])} and the old file at depth 1 at "
             f"{listed([f['vs_g'][(O1, lv)] for lv in LV])} over whole responses.",
             "Acceptance by draft position, the mean share of steps accepting at least that many drafted tokens, "
             f"was at {mid_s} and {top_s}: for {NAME[O1]}, {listed([f['acc'][(O1, lv)][0] for lv in LV])}; for "
             f"{NAME[N1]}, {listed([f['acc'][(N1, lv)][0] for lv in LV])}; for {NAME[N2]}, positions 1 and 2, "
             f"{', and '.join(listed(f['acc'][(N2, lv)]) for lv in LV)}; for {NAME[N3]}, "
             f"positions 1 to 3, {', and '.join(listed(f['acc'][(N3, lv)]) for lv in LV)}.",
             "Tokens a step at the two levels were "
             + listed([f"{' and '.join(f['tps'][a])} for {NAME[a]}" for a in (O1, N1, N2, N3)]) + ".",
             f"A prompt took {listed(list(f['pp'][BASE]))} s on average without speculation at {mid_s} and {top_s} "
             f"tokens, and {span([f['pp'][a][0] for a in mtp])} and {span([f['pp'][a][1] for a in mtp])} s with MTP.",
             f"In decode windows the card ran at a mean SM clock of {min(sm):,} to {max(sm):,} MHz in every arm, at "
             f"{listed(base_w)} W without speculation and {min(mtp_w)} to {max(mtp_w)} W with MTP, the power cap "
             f"reached in {min(caps)} to {max(caps)} of the {min(samples)} to {max(samples)} samples of an arm at a "
             "level."),
    ]
    out["PREREGISTRATION.md, the results"] = "\n\n".join(res_parts)

    # -- the README's Phase J section
    def cells(a: str) -> list[str]:
        vs_base = [pos[(a, lv)]["ratio"] if a in SETTINGS else f["n1_base"][lv][0] for lv in LV]
        vs_old = ([f"{q1[(a, lv)]['ratio']} ({q1[(a, lv)]['lo']} to {q1[(a, lv)]['hi']})" for lv in LV]
                  if a in CANDIDATES else ["not compared", "not compared"])
        return vs_base + vs_old + [", ".join(f["tps"][a])]
    table = "\n".join(
        [f"| setting | against no speculation, {mid_s} ({lv_pc} %) | against no speculation, {top_s} ({lv_pc} %) | the "
         f"old file at depth 1 against it, {mid_s} ({lv_q1} %) | the old file at depth 1 against it, {top_s} "
         f"({lv_q1} %) | tokens a step, pooled, {mid_s} and {top_s} |", "|---|---|---|---|---|---|"]
        + [f"| {label} | " + " | ".join(cells(a)) + " |" for a, label in ROWS])
    direct, _ = DS.m_old1_new2()
    sec = [
        README_HEADING,
        para("Phase G kept MTP at depth 1 for requests of 65,536 tokens or more, and Phase M kept these requests "
             "on the old file, because on short prompts the new MTP head was shown slower than the old at depth 1, "
             f"at {mf['head1']} of its rate.",
             f"On short prompts the old file at depth 1 had run at {DS.f4(direct)} of the new file at depth 2, the "
             f"two compared directly ({g['short']} as each file's ratio to its own baseline; "
             f"[erratum](PREREGISTRATION.md#erratum-to-phase-j-tokens-a-step-and-09081-{DS.ERRATA_DATE})).",
             f"Phase J ran Phase G's eight documents at {mid_s} and {top_s} tokens on the #33778 build with Phase G's "
             "server and requests: no speculation, the old file at depth 1 and the new file at depths 1, 2 and 3, "
             f"one request at a time, with thinking on and responses of up to 512 tokens, in {WORDS[r['blocks']]} "
             "blocks, and the new file at depth 2 a second time without streaming, as the known negative.",
             "Each streamed response was read over its first k tokens, the fewest any streamed arm generated for "
             "that prompt, so the streamed arms are compared over the same number of tokens; the known negative "
             "compares whole responses.", "It ran at stock clocks."),
        table,
        para(f"All {total} requests counted, and none crashed.",
             f"Streamed against not streamed, the new file at depth 2 ran at {kn['ratio']}, its 90 % interval, "
             f"{kn['lo']} to {kn['hi']}, within 0.99 to 1.01, and the two gave the same text in all "
             f"{f['same'][(N2, NOSTREAM)][0]} request pairs, so the known negative held.",
             "The old file at depth 1 and the new file at depths 2 and 3 were each faster than no speculation at "
             f"both lengths, their {lv_pc} % intervals above 1.01; the new file at depth 1 against no speculation and "
             "the tokens a step are described, not judged."),
        para(until_r(lead), DS.r_moved(),
             f"The old file at depth 1's one-sided upper bounds against depth 2 were {listed([q1[(N2, lv)]['hi'] for lv in LV])} at "
             f"{mid_s} and {top_s} tokens, and against depth 3 {listed([q1[(N3, lv)]['hi'] for lv in LV])}, each "
             f"below {bound}.",
             untested,
             "Taking each candidate at its smaller gain over the old file at depth 1, depth 3's was the higher and "
             "depth 2's within 2 % of it, so the form gave depth 2."),
        para(pcrash.group(0), measured),
        para(q2_line,
             f"On Phase M's short prompts the new head at depth 1 had been shown slower, at {mf['head1']}; here it "
             f"ran at {listed([q2[lv]['ratio'] for lv in LV])} of the old head's rate ({lv_q2} %: "
             f"{listed([q2[lv]['lo'] + ' to ' + q2[lv]['hi'] for lv in LV])}).",
             "The depth-1 settings that remained after it, thinking off and requests in flight, stayed on the old "
             "file at depth 1 until Phase R; this run did not measure them."),
        para(f"Described, not judged: the new file at depth 2 ran at {listed(pair(N2, BASE, 'positive'))} of no "
             f"speculation at {mid_s} and {top_s} tokens, against {mf['pos2']} on Phase M's short prompts, and at "
             f"depth 3 at {listed(pair(N3, BASE, 'positive'))}.",
             "The old file at depth 1 ran at "
             f"{listed(pair(O1, BASE, 'positive'))}; against Phase G's run of it, on the stock build, it ran at "
             f"{listed([f['vs_g'][(O1, lv)] for lv in LV])} over whole responses, and the baseline at "
             f"{listed([f['vs_g'][(BASE, lv)] for lv in LV])}.",
             f"A prompt took {listed(list(f['pp'][BASE]))} s on average without speculation and "
             f"{span([f['pp'][a][0] for a in mtp])} and {span([f['pp'][a][1] for a in mtp])} s with MTP, and in "
             f"decode windows the card drew {listed(base_w)} W without speculation and {min(mtp_w)} to "
             f"{max(mtp_w)} W with it."),
        para(f"Predictions {listed(hits)} hit.",
             f"Prediction 3 missed because {WORDS[len(miss)]} of its {WORDS[len(p3)]} figures lay outside their "
             "ranges, each on the side of the new file at depths 2 and 3, which ran faster against no speculation, "
             "and the old file at depth 1 slower against them, than the five scenarios gave; the scenarios take the "
             "change with the prompt's length from Phase G's run of the old file on the stock build.",
             f"There, over whole responses, depth 2 fell from {gf[MID]} at {mid_s} tokens to {gf[top]} at {top_s}; "
             f"here, over whole responses, the new file at depth 2 fell from {wh[MID]} to {wh[top]} (described, not "
             "judged)."),
        para("These rates were measured at stock clocks, so they are not comparable with Phases A to F.",
             f"[Verdicts and caveats](PREREGISTRATION.md#phase-j-results-{DATE}),",
             f"[report](analysis/{report.name}),", f"[raw data](results/{run.name})."),
    ]
    out["README.md, the Phase J section"] = "\n\n".join(sec)

    # -- the README's other parts that name Phase J without Phase K; those that list both, the clocks,
    # the status, the crashes, the card's row and what the results do not cover of clocks and prompts,
    # are analysis/k_results.py's
    out["README.md, Phase G's finding"] = para(
        "**MTP's decode gain was not shown to change on prompts of up to 113,664 tokens.**",
        "At 65,536 and 113,664 tokens, decoding ran 1.32 and 1.31 times as fast as without speculation at depth 1, "
        "and 1.39 and 1.36 at depth 2; at 1,024, 1.32 and 1.41.",
        f"Depth 1 stayed for requests of 65,536 tokens or more until Phase J moved them to depth {JR.DEPTH[N2]} on "
        "Qwen's MTP weights of 2026-12-07.",
        "Counting prompt processing, which MTP made 1.09 to 1.10 times as long, a request of 65,536 or 113,664 "
        "tokens with a response of at most 512 tokens took longer per generated token with MTP than without, on "
        f"average. Measured at stock clocks. [G]({G_ANCHOR})", initial="- ", indent="  ")
    e2e = DS.end_to_end()
    mid, top = sorted(e2e)
    e2e_mid, e2e_top = e2e[mid], e2e[top]
    need(e2e_mid[1] > e2e_mid[0] and e2e_top[1] > e2e_top[0], "the new file at depth 2 is not slower end to end")
    out["README.md, what it found"] = para(
        "**At 65,536 and 113,664 tokens the new MTP weights at depth 2 beat the old ones at depth 1, and requests of "
        "65,536 tokens or more move to them.**",
        "On Phase G's eight documents, each response read over its first k tokens, the fewest any streamed arm "
        f"generated for that prompt, decoding ran {listed(pair(N2, BASE, 'positive'))} times as fast as without "
        f"speculation with the new file at depth 2 and {listed(pair(O1, BASE, 'positive'))} with the old file at "
        f"depth 1, which ran at {listed(pair(O1, N2, 'question 1'))} of the new file at depth 2 and was shown more "
        "than 2 % slower than it at both lengths, and than depth 3.",
        "Phase A's form on point estimates, not tested, chose depth 2 over depth 3.",
        "At depth 1 the new head was not shown faster or slower than the old one at either length.",
        f"Requests of 65,536 tokens or more now use the new file at depth {JR.DEPTH[N2]}; thinking off and two and "
        "four requests in flight stayed on the old file at depth 1 until Phase R.",
        "With the prompt cache off and responses of at most 512 tokens, these requests still took longer end to "
        f"end with MTP, {e2e_mid[1]:.2f} against {e2e_mid[0]:.2f} s at {mid:,} tokens and {e2e_top[1]:.2f} against "
        f"{e2e_top[0]:.2f} s at {top:,}. Measured at stock clocks. [J]({ANCHOR})",
        initial="- ", indent="  ")
    out["README.md, Phase G's row"] = (
        f"| [G]({G_ANCHOR}) | Does MTP's gain change with the length of the prompt? | Not shown to. At 113,664 tokens "
        "MTP decoded 1.31 times as fast as no speculation at depth 1 and 1.36 at depth 2; depth 1 stayed for requests "
        "of 65,536 tokens or more until Phase J. |")
    out["README.md, the row of phases"] = (
        f"| [J]({ANCHOR}) | Should requests of 65,536 tokens or more move from the old file at depth 1 to the new "
        f"file at depth 2 or 3? | Yes, to the new file at depth {JR.DEPTH[N2]}: the old file at depth 1 was shown "
        f"more than 2 % slower than depths 2 and 3 at {mid_s} and {top_s} tokens; Phase A's form, untested, gave "
        "depth 2. |")
    out["README.md, Phase G's setting"] = para(
        "Depth 2's estimate was above depth 1's at every length, 1.0650 times at 1,024 and 1.0408 at 113,664.",
        "The rule fixed before the run keeps depth 1 for requests of 65,536 tokens or more.",
        "Depth 1's lower bounds there, 1.2886 and 1.2687, were above the 1.01 the rule needs.",
        "Depth 1 was shown more than 2 % slower than depth 2 at 65,536 only, and the switch to depth 2 needs both "
        "lengths.",
        "At 65,536 tokens and above, neither depth 1 nor no speculation crashed, 0 of 96 requests each.",
        f"Phase J, on Qwen's MTP weights of 2026-12-07, moved these requests to depth {JR.DEPTH[N2]} ([J]({ANCHOR})).")
    out["README.md, Phase H's setting"] = para(
        "Later phases use the #33778 build at depth 2 for one request at a time, with thinking on, on prompts below "
        "65,536 tokens.",
        "Requests of 65,536 tokens or more kept Phase G's depth 1 until Phase J, and phases with thinking off or "
        "requests in flight kept depth 1, as Phase E decided, until Phase R; those depths were chosen on the stock "
        "build, and before Phase R no phase had run thinking off or requests in flight at depth 1 on a build with "
        "#33778.",
        f"Phase M kept depth {mf['setting']} and moved it to Qwen's MTP weights of 2026-12-07; the depth-1 settings "
        f"stayed on the earlier ones ([M]({M_ANCHOR})).",
        f"Phase I kept depth 2 with responses of up to 2,048 tokens ([I]({I_ANCHOR})).",
        f"Phase J moved requests of 65,536 tokens or more to depth {JR.DEPTH[N2]} on Qwen's MTP weights of "
        f"2026-12-07; thinking off and requests in flight stayed at depth 1 on the earlier ones ([J]({ANCHOR})).",
        DS.r_moved(),
        DS.later_build_sentence())
    tw, rw = t2_repeat(), r_repeat()
    out["README.md, not covered: sessions"] = para(
        "Each phase's comparisons ran in one session. Phase A was repeated whole, as A2, a day later; Phase P's "
        f"T2 ran Phase N's Qwen4 comparison at depth 2 again {WORDS_J[tw['days']]} days later, on the same build, "
        f"file and {tw['prompts']} prompts (T2 is read over {tw['t2_prompts']} of them), in a square with "
        f"{WORDS_J[tw['others']]} other arms, and Phase R ran Phase P's depth-2 comparisons with thinking off and "
        f"with two and four requests in flight again {WORDS_J[rw['days']]} days later, on the same build, file and "
        f"prompts, in a square with {WORDS_J[rw['others']]} other arms. Other comparisons set the figures of two sessions side by side, among "
        "them Phase D2's thinking-off ratios beside Phase A's with thinking on, Phase G's retention at long context "
        "beside Phase B's, Phase H's depths beside Phase A's, Phase M's old-file arms beside Phase H's run of them, "
        "Phase I's first 512 tokens beside Phase M's run, Phase J's baseline and old file at depth 1 beside Phase G's "
        "runs of them, on another build, and Phase J's long-context figures beside Phase M's on short prompts.",
        initial="- ",
        indent="  ")
    out["README.md, not covered: long prompts"] = para(
        "Long prompts only in Phases G and J: four novels and four sets of llama.cpp source files, up to 113,659 "
        "tokens, with an f16 K/V cache, MTP at depths 1 and 2 in Phase G and, in Phase J, the old file at depth 1 "
        "and the new file at depths 1 to 3. Phase B filled the cache to 131,072 tokens with llama-bench's random "
        "tokens.", initial="- ", indent="  ")
    # -- docs/xid_findings.md
    out["docs/xid_findings.md, Phase J"] = para(
        f"Phase J, at stock clocks and the default `-ub`, on Phase G's server on the #33778 build and its "
        f"documents at {mid_s} and {top_s} tokens, had no crash in its load pilot ({tm['pilot_requests']} requests) or its run ({total} "
        f"requests), and the kernel logs of both hold no Xid line (PREREGISTRATION.md, \"Phase J results, {DATE}\").",
        f"Its one prompt with a partial piece of 150 to 340 tokens, {pdoc} at {plv:,} "
        f"({listed([str(x) for x in ppiece])} tokens), had {tm['piece_requests']} requests in the run, all answered.",
        "As with Phases G, H, M and I, this does not show that the offsets caused the earlier crashes: no arm of "
        "Phase J ran with the offsets.")
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("usage: j_results.py results/j1_<stamp>")
    run = Path(argv[0])
    run = run if run.is_absolute() else ROOT / run
    for name, text in texts(run).items():
        print(f"<!-- {name} -->\n{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
