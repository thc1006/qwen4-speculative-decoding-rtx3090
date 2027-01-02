#!/usr/bin/env python3
"""Prints README.md, the front page, whole.

    python3 analysis/front_page.py > README.md

Each figure on the page is read from a committed report, a run's records or a document that another script
prints, and the script stops where one no longer fits its sentence. "What to run" is analysis/summary.py's and
the three figures are analysis/figures.py's. tests/test_front_page.py compares README.md with this output, byte
for byte, so the page is changed here and printed again.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "analysis"
sys.path.insert(0, str(A))

import disclosures as DS  # noqa: E402
import figures as FIG  # noqa: E402
import s_results as SR  # noqa: E402
import summary as SUM  # noqa: E402
import t_results as TR  # noqa: E402
from k_results import para  # noqa: E402

need = DS.need
R_RUN = ROOT / "results" / "r1_20261227_091754"
S_RUN = ROOT / "results" / DS.S_RUN
# the repository's concept DOI at Zenodo, which resolves to its newest archived release
DOI = "10.5281/zenodo.25672528"
# the licences, as README.md has had them; tests/documents.py freezes this section
LICENCE = """Code: MIT ([LICENSE](LICENSE)). Measurement data: CC0 1.0
([DATA_LICENSE](DATA_LICENSE)). The tokenizer port in `bench/g_prompts.py` follows
llama.cpp's code: MIT, The ggml authors ([notice](LICENSES/llama.cpp-MIT.txt)).
The letter shapes in the figures (`analysis/figure_glyphs.json`): DejaVu Sans
([notice](LICENSES/DejaVu-fonts.txt)).
The books in `bench/g_sources/` are Project Gutenberg eBooks, with their
licence in each file. MT-Bench's question file in `bench/prompts/`:
Apache-2.0, from FastChat ([source note](bench/prompts/MT_BENCH_SOURCE.txt)).
Phase H's prompts in `bench/prompts/h_prompts.jsonl`, Phase S's in
`bench/prompts/s_prompts.jsonl` and Phase V's in
`bench/prompts/v_prompts.jsonl`: CC BY-SA 3.0 for the lines from
databricks-dolly-15k, MIT for those from GSM8K and HumanEval (source notes
for [H](bench/prompts/H_PROMPTS_SOURCE.txt),
[S](bench/prompts/S_PROMPTS_SOURCE.txt) and
[V](bench/prompts/V_PROMPTS_SOURCE.txt))."""
PHASE_RE = r"^\| \[([^\]]+)\]\(([^)]+)\) \| (.*?) \| (.*?) \|$"


def doc(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def joined(text: str) -> str:
    return " ".join(text.split())


def one(pattern: str, text: str, what: str) -> tuple:
    found = re.findall(pattern, text, re.M)
    need(len(found) == 1, f"{what}: {len(found)} matches, not one, of {pattern!r}")
    return found[0] if isinstance(found[0], tuple) else (found[0],)


def part(text: str, head: str, end: str) -> str:
    need(head in text and end in text, f"a report has no part {head!r}")
    start = text.index(head)
    return text[start:text.index(end, start + 1)]


def shown(x: float) -> str:
    return f"{x:.2f}"


# ---- what the page states, read and checked ---------------------------------------------------
def facts() -> dict:
    s = SUM.facts()
    d = FIG.read()
    f: dict = {"sum": s, "fig": d}

    findings = joined(doc("docs/findings.md"))
    f["date"], f["ran"], f["stock"] = one(
        r"\*\*Status, (\d{4}-\d\d-\d\d):\*\* phases (.*?) have run\. Phases (.*?) ran at stock clocks\.", findings,
        "the status")
    need(f["stock"].startswith("G, ") and ", F, G, " in f["ran"], "the phases run overclocked are not L1 to F")
    need("100 MHz to the graphics clock and 800 MT/s to the memory transfer rate" in findings,
         "the offsets are not +100 MHz and +800 MT/s")
    need(f"Phases {f['stock']}, at stock clocks, had no crash" in findings, "a stock-clock phase had a crash")

    # thinking on, one request at a time, the new layer at depth 2: every phase at stock clocks that ran it
    n = A.joinpath("n_report_n1_20261216_103002.md").read_text(encoding="utf-8")
    k = A.joinpath("k_report_k1_20261214_155230.md").read_text(encoding="utf-8")
    q1 = part(k, "## Question 1", "## Question 2")
    gain_n = float(one(r"^\| Q2: spec-mtpe-n2-u4897f07-mtp1207 against baseline-u4897f07-mtp1207 \| \d+ \| \d+ "
                       r"\| ([0-9.]+) \|", n, "Phase N")[0])
    at_420 = {}
    for w in (420, 350, 280, 250, 220):
        rate, verdict, energy, eword = one(
            rf"^\| depth 2 against no speculation at {w} W \| ([0-9.]+) \[[^\]]*\] \| ([a-z ]+) \| ([0-9.]+) \["
            r".*?\| ([a-z ]+) \|$", q1, "K question 1")
        need((verdict, eword) == ("faster", "less energy per token"),
             f"at {w} W depth 2 is not faster with less energy per token")
        at_420[w] = (float(rate), float(energy))
    f["k_base"] = at_420[420][1]
    on = [d["m"][0], d["q"][0], d["i"][0], d["t2"][0], d["j65"][0], d["j113"][0], d["son"][0], at_420[420][0], gain_n]
    need(min(on) > 1.3, "a thinking-on gain is under 1.3")
    f["on"] = (shown(min(on)), shown(max(on)))
    levels = [d[x][3] for x in ("m", "q", "i", "t2", "j65", "j113", "son", "off", "soff", "c2", "c4", "s4", "v2", "v4",
                                "voff2", "voff4")]
    f["levels"] = (min(levels), max(levels))

    # weighted by tokens
    rates = s["rates"]
    f["pooled"] = rates["mtp"] / rates["base"]
    need(f["pooled"] < float(s["q2"]), "weighted by tokens the gain is not smaller")

    # Phase R
    r = R_RUN.parent.parent.joinpath("analysis", f"r_report_{R_RUN.name}.md").read_text(encoding="utf-8")
    f["left_out"] = int(one(r"^- prompts left out of every thinking-off comparison: (\d+)$", r, "R")[0])
    slower = [x for x in re.findall(r"^\| (?:off|c2|c4) \| (?:old|new) file, depth 1 over new file, depth 2 \|.*$", r,
                                    re.M) if x.endswith("| shown more than 2 % slower |")]
    need(len(slower) == 6, "a file at depth 1 was not shown more than 2 % slower at all three conditions")

    # long prompts, Phase J
    e2e = sorted(DS.end_to_end().items())
    f["prompt_time"] = [v[3] for _, v in e2e]
    need(all(x > 1.05 for x in f["prompt_time"]), "MTP's prompt did not take longer at long context")
    need(shown(d["j65"][0]) == shown(d["j113"][0]), "Phase J's two gains differ at two decimals")
    held = DS.upstream()["items"]["33702"]["in"]
    need(held["pr33778"] is False and held["4897f0762"] is True, "#33702 is not as the page says in the builds")

    # Qwen4 against Qwen3.6
    for key, label in (("n_base", "Q1"), ("n_mtp", "Q3")):
        ratio, hi = one(rf"^\| {label}: [^|]*\| \d+ \| \d+ \| ([0-9.]+) \| [0-9.]+ to ([0-9.]+) \([0-9.]+ %\)", n,
                        "Phase N")
        need(float(hi) < 1, f"{label} does not show Qwen4 slower")
        f[key] = float(ratio)

    # draft depth, Phase M
    m = A.joinpath("m_report_m1_20261210_164550.md").read_text(encoding="utf-8")
    heads = dict(re.findall(r"^\| head \| depth (\d) \| \d+ \| \d+ \| [0-9.]+ \| [^|]*\| [0-9.]+ \| (\w+);", m, re.M))
    need(heads == {"1": "slower", "2": "faster", "3": "faster"}, "the new layer against the old is not as written")
    reference, chosen = one(r"^- the reference: depth (\d); near it: .*; chosen: depth (\d); the new file's setting",
                            m, "Phase M's choice")
    need((reference, chosen) == ("3", "2"), "Phase M did not choose depth 2 under depth 3")

    # the levels of the depth figure's intervals, and of the power figure's
    m_levels = {row[3] for name in ("new", "old") for row in d[name].values()}
    need(len(m_levels) == 1, "Phase M's plotted intervals are at more than one level")
    f["m_level"] = m_levels.pop()

    # power, Phase K
    for w in (350, 220):
        rate, *_, energy, _, _ = d["power"]["depth 2"][w]
        need(rate < 1 and energy < 1, f"at {w} W a figure is not below that at 420 W")

    # crashes
    crash = A.joinpath("crash_summary_20261207.md").read_text(encoding="utf-8")
    shares = [float(x) for x in re.findall(r"^\| (?:a|d)_report_\S+ \| \d+ \| \d+ \| ([0-9.]+) \|", crash, re.M)]
    need(len(shares) == 7, "the crash summary has not seven runs")
    f["shares"] = (round(100 * min(shares)), round(100 * max(shares)))

    # repeats across sessions
    a1, a2 = (dict(re.findall(r"^\| (spec-mtpe-n[1-4]) \| \d+ \| \d+ \| ([0-9.]+) \|",
                              A.joinpath(x).read_text(encoding="utf-8"), re.M))
              for x in ("a_report_a_20261205_144004.md", "a_report_a2_20261206_172812.md"))
    need(len(a1) == 4 and sorted(a1) == sorted(a2) and all(abs(float(a1[x]) - float(a2[x])) <= 0.001 for x in a1),
         "A2 did not agree with A within 0.001")
    need(abs(d["t2"][0] - gain_n) < 0.007, "Phase P did not agree with Phase N within 0.007")
    before = dict(re.findall(r"^\| (off|c2|c4) \| [0-9.]+ \| [^|]+\| [^|]+\| [^|]+\| (?:T1|F1|F2) \| ([0-9.]+) \|", r,
                             re.M))
    need(sorted(before) == ["c2", "c4", "off"] and all(abs(d[c][0] - float(before[c])) < 0.003 for c in before),
         "Phase R did not agree with Phase P within 0.003")

    # Phase S: the draft depth on prompts not used to choose the depth. SR.facts() stops unless depth 2 is borne out with one
    # request at a time, shown not more than 2 % slower than depth 3 with thinking on alone, depth 3's estimate is the
    # higher with thinking off, and two and four in flight are not decided
    t = SR.facts()["table"]
    f["s_off"] = tuple(shown(float(t["off", f"depth {n} over no speculation"][0])) for n in (2, 3))

    # Phase V: the same depths with two and four in flight; v_decisions() stops unless depth 2 is borne out with
    # thinking on and chosen by its prompts with thinking off
    DS.v_decisions()
    rep = DS.V_REPORT.read_text(encoding="utf-8")
    v, vl, vu = (SR.family(rep, f"### Family {x}") for x in "ELU")
    need(all(vl[c, "depth 1 over depth 2"][3] == SR.SLOWER and vu[c, "depth 2 over depth 3"][3] == SR.WITHIN
             for c in ("c2", "c4")), "depth 2 with thinking on in flight is not shown as the words give it")
    need(vu["c4-off", "depth 2 over depth 3"][3] == SR.NOT_WITHIN,
         "depth 2 at four in flight with thinking off is within 2 % of depth 3 after all")
    f["v_on"] = tuple(shown(float(v[c, "depth 2 over no speculation"][0])) for c in ("c2", "c4"))
    f["v_off"] = tuple(shown(float(v[c, "depth 2 over no speculation"][0])) for c in ("c2-off", "c4-off"))
    f["v_off4_d3"] = shown(float(v["c4-off", "depth 3 over no speculation"][0]))
    need(float(v["c4-off", "depth 3 over no speculation"][0]) > float(v["c4-off", "depth 2 over no speculation"][0]),
         "depth 3's estimate at four in flight with thinking off is not the higher one")

    # Phase T: the same conditions on the second host; TR.facts() stops unless the rule gives depth 2 and bears it
    # out there too, with every response the same text as Phase S's
    f["t"] = TR.facts()
    need(TR.beside_s() <= Decimal("0.020"), "Phase T did not agree with Phase S within 0.020")

    # which registrations were merged on GitHub before their runs, from the record of the order
    order = json.loads(doc("docs/registration_order.json"))["rows"]
    early = ["L1", "L2", "L3", "A", "B"]
    need([x["phase"] for x in order[:5]] == early
         and all((datetime.fromisoformat(x["merged"][1]) < datetime.fromisoformat(x["start"])) == (x["phase"] not in early)
                 for x in order), "the registrations merged before their runs are not those from Phase D on")

    # recomputing Phase S gives the committed report, with one more line when the runner in the tree is not the one
    # that ran (tests/test_reports.py checks that it is that line alone)
    ran = json.loads((S_RUN / "sq1" / "manifest.json").read_text(encoding="utf-8"))["runner_sha256"]
    f["s_runner_changed"] = ran != hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()

    # host, build and weights, from the page that holds them
    host = doc("docs/host.md")
    f["host"] = one(r"^\| Host \| (.*) \|$", host, "the host row")[0]
    ram = int(one(r"(\d+) GiB RAM", f["host"], "the host row")[0])
    env = (R_RUN / "env.txt").read_text(encoding="utf-8")
    total = int(one(r"^Mem: +(\d+) ", env, "Phase R's env.txt")[0])
    need(round(total / 2 ** 30) == ram, "the host's memory is not what Phase R's run read")
    need("| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W" in host, "the GPU row changed")
    need("The first, 20.5 GB, goes on the card. The second, 11.5 GB," in joined(host), "the file sizes changed")
    upstream = joined(doc("docs/upstream.md"))
    need("a274a3948 is the build of Phases L1 to H; the #33778 build, that commit with #33778 cherry-picked, the "
         "build of Phases H to K; and 4897f0762 the upstream build of Phases N, P, Q, R, S, T and V." in upstream,
         "the builds by phase changed")

    # the sentences of "not covered", held to the full list, the prompt files and the runs that were graded
    for page_, said in (
            ("docs/limitations.md", "A shell loop from another project ran through Phases L1 to D3"),
            ("docs/limitations.md", "MT-Bench's 40 first turns, short English prompts, in Phases A and D to F"),
            ("docs/limitations.md", "eight documents with one question each in Phases G and J"),
            ("docs/limitations.md", "Within a response MTP was fastest at the start:"),
            ("docs/limitations.md", "Phases H, M, I, K, N, P, Q and R ran the same 100 prompts"),
            ("docs/phases/q.md", "so their blocks repeat the same draws")):
        need(said in joined(doc(page_)), f"{page_} no longer says: {said}")
    need(len(doc("bench/prompts/h_prompts.jsonl").splitlines()) == 100, "Phase H's prompts are not 100")
    need(len(json.loads(doc("bench/g_sources.json"))["documents"]) == 8, "the long documents are not eight")
    graded = sorted(p.parent.name for g in ("n_grade.json", "s_grade.json") for p in ROOT.glob(f"results/*/{g}"))
    need(graded == sorted([*(DS.RUN_OF[x] for x in ("N", "P", "R")), DS.S_RUN]),
         "the graded runs are not those of N, P, R and S")
    need(sorted(p.name for p in ROOT.glob("results/s1_*")) == [DS.RUN_OF["S"], DS.S_RUN],
         "Phase S's runs are not the two the page speaks of")

    # the phase index, in run order
    f["phases"] = re.findall(PHASE_RE, doc("docs/phases/README.md"), re.M)
    need([x[0] for x in f["phases"]] == ["L1", "L2", "L3", "A", "B", "D", "E", "F", "G", "H", "M", "I", "J", "K",
                                         "N", "P", "Q", "R", "S", "T", "V"], "the phase index lists other phases")
    return f


# ---- the page ---------------------------------------------------------------------------------
def picture(name: str, alt: str) -> str:
    return "\n".join([
        f'<a href="docs/figures/{name}.svg">',
        "<picture>",
        '  <source media="(max-width: 600px), (min-width: 768px) and (max-width: 900px)" '
        f'srcset="docs/figures/{name}_narrow.svg">',
        f'  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/{name}_dark.svg">',
        f'  <img alt="{alt}" src="docs/figures/{name}.svg" width="838">',
        "</picture>",
        "</a>"])


def anchors(*names: str) -> str:
    return "".join(f'<a id="{x}"></a>' for x in names)


# the anchors the README had for each phase's section, kept on its row of the index
PHASE_ANCHORS = {
    "L1": ("l1-baseline-no-speculation", "phase-l1", "l1-results"),
    "L2": ("l2-where-the-n-gram-table-is-read-from", "l2-results"),
    "L3": ("l3-can-other-work-share-the-host", "l3-results"),
    "A": ("a-mtp-speculative-decoding-by-draft-depth", "phase-a-results"),
    "B": ("b-decode-by-context-depth-and-kv-cache-type", "phase-b-results"),
    "D": ("d-qwen36s-speculation-conditions-run-on-qwen4", "phase-d-results"),
    "E": ("e-truncating-mtp-drafts-with-p_min",),
    "F": ("f-cuda-graphs-and-truncated-mtp-drafts",),
    "G": ("g-mtp-at-long-context", "phase-g-results"),
    "H": ("h-33778-and-the-draft-depth-on-new-prompts",),
    "M": ("m-the-mtp-head-of-2026-12-07",),
    "I": ("i-mtp-depth-on-responses-of-up-to-2048-tokens",),
    "J": ("j-the-old-file-at-depth-1-against-the-new-file-at-long-context",),
    "K": ("k-the-power-limit-decode-rate-and-board-energy",),
    "N": ("n-qwen4-against-qwen36-on-one-build",),
    "P": ("p-thinking-off-and-requests-in-flight-on-phase-ns-build",),
    "Q": ("q-mtp-at-the-files-default-sampling-on-phase-ns-build",),
    "R": ("r-thinking-off-and-two-and-four-requests-in-flight-at-stock-clocks",),
    "S": ("s-the-draft-depth-on-100-prompts-not-used-to-choose-it",),
    "T": ("t-phase-ss-single-request-conditions-on-a-second-host",),
    "V": ("v-the-draft-depth-with-two-and-four-requests-in-flight",),
}
# at stock clocks, the page's short question and answer, and the words of the index's answer it rests on
ANSWERS = {
    "G": ("Does MTP's gain change with prompt length?", "No change was shown.", ("Not shown to.",)),
    "H": ("Does llama.cpp's #33778 change MTP, and which depth?",
          "Depth 2 ran about 1 % faster with it; depth 2 is chosen.",
          ("1.0116 times the gain without it", "Depth 2 chosen on both builds")),
    "M": ("Use Qwen's MTP layer of 2026-12-07, and at which depth?", "Yes, at depth 2.", ("Depth 2 chosen",)),
    "I": ("Does depth 2 hold for responses of up to 2,048 tokens?", "Yes.", ("Depth 2 holds:",)),
    "J": ("Which setting for prompts of 65,536 tokens or more?", "The new layer at depth 2.",
          ("Yes, to the new file at depth 2:",)),
    "K": ("Does depth 2 hold under a power limit?", "Yes, from 420 down to 220 W. On energy at 420 W, correcting "
          "for the five limits would give depth 1.",
          ("Depth 2 holds at all five limits, 420 to 220 W", "only without correcting for the five limits")),
    "N": ("How does Qwen4's file compare with Qwen3.6's?", "Qwen4's file decodes slower.",
          ("Qwen4's file decodes slower:",)),
    "P": ("What is MTP's gain with thinking off, and with requests in flight?",
          "Larger with thinking off; smaller in flight, where MTP is still faster.",
          ("Larger with thinking off:", "those gains are 0.8942 and 0.8665 of the gain at one")),
    "Q": ("Which setting at the file's default sampling?", "Depth 2 with greedy drafts stays.",
          ("Depth 2 with greedy drafts stays",)),
    "R": ("Which setting for thinking off, and for two and four requests in flight?", "The new layer at depth 2.",
          ("The new file at depth 2:",)),
    "S": ("Does depth 2 hold on prompts not used to choose it?",
          "Yes, with one request at a time. With two and four in flight: not decided.",
          ("With one request at a time, yes", "With two and four in flight, not decided.")),
    "T": ("Does a second host give the same depth?", "Yes, with one request at a time.",
          ("Yes: depth 2, thinking on and off",)),
    "V": ("Does depth 2 hold with two and four requests in flight?",
          "Yes, with thinking on; with thinking off these prompts chose it.",
          ("With thinking on, yes", "With thinking off these prompts chose depth 2")),
}


def phase_tables(f: dict) -> list[str]:
    stock = [x for x in re.split(r", | and ", f["stock"])]
    need(sorted(ANSWERS) == sorted(stock), "the page answers other phases than those at stock clocks")
    over, at_stock = ["| phase | question |", "|---|---|"], ["| phase | question | answer |", "|---|---|---|"]
    for name, link, question, answer in f["phases"]:
        label = "A, A2" if name == "A" else name
        cell = f"{anchors(*PHASE_ANCHORS[name])}[{label}](docs/phases/{link.split('#')[0]})"
        if name in ANSWERS:
            short_q, short_a, rests = ANSWERS[name]
            need(all(x in answer for x in rests), f"Phase {name}'s answer is not the one the page gives")
            at_stock.append(f"| {cell} | {short_q} | {short_a} |")
        else:
            over.append(f"| {cell} | {question} |")
    return ["\n".join(over), "\n".join(at_stock)]


def page(f: dict) -> str:
    s, d = f["sum"], f["fig"]
    lo, hi = f["on"]
    off, two, four = d["off"][0], d["c2"][0], d["c4"][0]
    both = lambda *keys: " to ".join(sorted({shown(d[x][0]) for x in keys}))
    ons = ("m", "q", "i", "t2", "j65", "j113", "son")
    s2, s3 = f["s_off"]
    jx = d["j65"][0]
    pr1, pr2 = f["prompt_time"]
    even1, even2 = s["even"]
    new, old = d["new"], d["old"]
    p350, p220 = d["power"]["depth 2"][350], d["power"]["depth 2"][220]
    crash_n, crash_on = s["crash"][0]
    crash_z = s["crash"][1][0]
    over_table, stock_table = phase_tables(f)
    level = lambda x: f"{x:g}"
    blocks = [
        "# Qwen4-35B-A3B on one RTX 3090 with llama.cpp",
        f"[![DOI](https://zenodo.org/badge/DOI/{DOI}.svg)](https://doi.org/{DOI})",
        para("How fast Qwen4-35B-A3B generates text on a single 24 GB RTX 3090 under llama.cpp, and which settings",
             "change that speed. Each experiment, called a phase, was written into",
             "[PREREGISTRATION.md](PREREGISTRATION.md) and committed before it ran. The run records and the scripts",
             "that compute the reports from them are in this repository."),
        para(f"To cite it, use the DOI [{DOI}](https://doi.org/{DOI}), which resolves to the newest archived",
             "release, and state the release version, as [CITATION.cff](CITATION.cff) asks."),
        para("**Phases L1 to F ran with the card overclocked** (+100 MHz graphics, +800 MT/s memory).",
             f"Phases {f['stock']} ran at stock clocks. Do not compare rates across the two groups."),
        para(f"**Status, {f['date']}:** phases {f['ran']} have run."),
        "## What it found",
        para("MTP (multi-token prediction) is speculative decoding with a small head inside the model: it drafts up",
             "to a set number of tokens, the draft depth, and the model checks them in one pass."),
        para("**At stock clocks and 420 W, with Qwen's MTP layer of 2026-12-07 at depth 2, one request at a time and",
             f"thinking on, responses decoded {lo} to {hi} times as fast as without speculation, averaged over",
             "prompts.**"),
        picture("headline", (
            "With one request at a time, Qwen4 decoded 1.4 to 1.5 times as fast with MTP as without speculation. "
            f"Estimates with MTP at depth 2: one request at a time, {shown(min(d[x][0] for x in ons))} to "
            f"{shown(max(d[x][0] for x in ons))} "
            f"with thinking on and {both('off', 'soff')} with it off; with the server full and thinking on, "
            f"{both('c2', 'v2')} at two requests in flight and {both('c4', 's4', 'v4')} at four; with thinking off, "
            f"{both('voff2')} at two and {both('voff4')} at four.")),
        para("Each line in the figure compares MTP at depth 2, with Qwen's MTP layer of 2026-12-07, against no",
             "speculation within one run, so two lines from different runs are not a test of one against the other.",
             "Where a later phase measured a setup again, the figure draws it once. The lines for one request at a",
             "time with thinking on differ in response length, sampling, llama.cpp build, prompt length and prompts,",
             "and [the numbers](docs/figures/numbers.md) list each with its phase; Phase S's prompts are 100 that were not used",
             "to choose the depth. A rate is a",
             "response's tokens over its decode time, prompt processing left out, and each prompt weighs the same.",
             "With requests in flight it is the whole server's rate while it was full, and its interval, which",
             "covers only variation between repeats of the same prompts, is narrow for that reason. Intervals are",
             f"at {level(f['levels'][0])} to {level(f['levels'][1])} %.",
             "See also [the findings in full](docs/findings.md)."),
        para("Weighted by tokens instead of by prompt the gain is smaller: in Phase Q, at the file's default",
             f"sampling, {s['rates']['base']:.0f} tok/s without MTP and {s['rates']['mtp']:.0f} with it,",
             f"{f['pooled']:.2f} times."),
        para("In these results, \"shown\" means that a phase's registered test passed, and \"not shown\" does not",
             "mean equal. Intervals are corrected within one question, not across questions or phases."),
        "\n".join([
            para("**With thinking off, and with two or four requests in flight, the setting is the new MTP layer",
                 "at depth 2.** Phase R chose it for thinking off with one request at a time, and for two and four in",
                 f"flight with thinking on. Against no speculation it measured {shown(off)} times the rate with",
                 f"thinking off, over {100 - f['left_out']} of the 100 prompts, and, with thinking on and the server",
                 f"full, {shown(two)} times at two requests in flight and {shown(four)} at four. Depth 1, with either",
                 "MTP layer, was shown more than 2 % slower than depth 2 in all three cases. Depth 3, llama.cpp's",
                 "default, was not in that run; Phases S and V ran it on other prompts ([draft depth](#draft-depth)).",
                 "For thinking off with two or four in flight, which R did not run, Phase V's prompts chose depth 2, a",
                 f"choice not tested on others: {f['v_off'][0]} and {f['v_off'][1]} times no speculation. These are for",
                 "temperature 0, prompts of",
                 "Phase H's kind and responses of up to 2,048 tokens. Other numbers in flight were not measured.",
                 "[R](docs/phases/r.md), [V](docs/phases/v.md)", initial="- ", indent="  "),
            para("**On long prompts MTP at depth 2 decodes faster but takes longer to read the prompt.** At 65,536",
                 f"and 113,664 tokens it decoded {shown(jx)} times as fast as without speculation, and the prompt",
                 f"took {shown(pr1)} and {shown(pr2)} times as long. By calculation, with no prompt reused, a request",
                 f"finishes sooner with MTP only if its response is at least about {even1:,.0f} tokens at the first",
                 f"length or {even2:,.0f} at the second. `-c 114688` leaves room for {114688 - 113664:,} after the",
                 "longer prompt. Phase J's build lacks llama.cpp",
                 "[#33702](https://github.com/ggml-org/llama.cpp/pull/33702). Its description says that before the",
                 "change prompt processing was 9 to 10 % slower with MTP than without, and that the change narrowed",
                 "the gap. These figures were not measured again. [J](docs/phases/j.md)", initial="- ", indent="  "),
            para(f"**Qwen4's file decoded slower than Qwen3.6's** on one build, at {shown(f['n_base'])} of Qwen3.6's",
                 f"rate without speculation and {shown(f['n_mtp'])} with MTP at depth 2. The two files are quantised",
                 "differently, and each rate is over the model's own responses. [N](docs/phases/n.md)",
                 initial="- ", indent="  ")]),
        "### Draft depth",
        para("For one request at a time with thinking on the choice is depth 2. On Phase H's prompts, with responses",
             "of up to 512 tokens, Qwen's MTP layer of 2026-12-07 was faster than the older one at depths 2 and 3 and",
             "slower at depth 1. Depth 3 has the higher estimate,",
             f"{shown(new[3][0])} against {shown(new[2][0])}; the rule fixed before the run takes the smallest depth",
             "not shown more than 2 % slower than the fastest, and that is 2. llama.cpp's default depth is 3, so it",
             "has to be set. [M](docs/phases/m.md)"),
        picture("depth", (
            "On average, drafting beyond 2 tokens added little, or lost speed; code and maths prompts still gained "
            "up to depth 5, and some others gained a little up to depth 3 or 4. Decode rate over no speculation by "
            f"MTP draft depth: new MTP layer, depths 1 to 5: {', '.join(shown(new[n][0]) for n in (1, 2, 3, 4, 5))}. "
            "Older layer, depths 1 to 3: "
            f"{', '.join(shown(old[n][0]) for n in (1, 2, 3))}.")),
        f"Phase M: 100 prompts, responses of up to 512 tokens, {level(f['m_level'])} % intervals.",
        para("The choice was made and then measured on the same 100 prompts. Phase S ran depths 1, 2 and 3 on 100",
             "others. With one request at a time depth 2 is borne out on them, thinking on and off: depth 1 was shown",
             "more than 2 % slower than depth 2, and depth 2 was not shown more than 2 % slower than depth 3. With",
             "thinking on, depth 2 was also shown to lose no more than 2 % to depth 3. With thinking off that was not",
             f"shown, and depth 3's estimate was higher, {s3} against {s2} times no speculation. With two and four",
             "requests in flight Phase S made no decision, and the setting stayed. [S](docs/phases/s.md)"),
        para("Phase T repeated only the conditions with one request at a time.", *f["t"]["readme"],
             "[T](docs/phases/t.md)"),
        para("Phase V ran the same depths with two and four requests in flight on 100 more prompts. Unlike Phase S,",
             "it left nothing out for responses that repeated themselves, a rule changed after Phase S's data had been",
             "read.",
             "With thinking on depth 2 is borne out at two and at four: depth 1 was shown more than 2 % slower than",
             f"depth 2, depth 2 was shown not more than 2 % slower than depth 3, and depth 2 ran {f['v_on'][0]} and",
             f"{f['v_on'][1]} times as fast as no speculation. With thinking off these prompts chose it, a choice not",
             f"tested on others. At four in flight with thinking off depth 3's estimate was higher, {f['v_off4_d3']}",
             f"against {f['v_off'][1]} times no speculation, and depth 2 was not shown to be within 2 % of it.",
             "[V](docs/phases/v.md)"),
        "### Power limit",
        para(f"At 350 W, depth 2 kept {p350[0]:.3f} of its rate at 420 W and used {shown(p350[3])} of the energy per",
             f"token; at 220 W, {shown(p220[0])} and {shown(p220[3])}. At every limit it was faster than no",
             f"speculation and took less energy per token, {shown(f['k_base'])} times as much at 420 W. The energy is",
             "the board's alone, read from NVML with no external meter, in one session. [K](docs/phases/k.md)"),
        picture("power", (
            "At a 220 W limit, about a tenth slower and a third less energy per token than at 420 W. Two line charts "
            "over power limits of 220 to 420 W, each value relative to 420 W, one request at a time with thinking on "
            "and responses up to 512 tokens. At 220 W, decode rate "
            f"is {shown(p220[0])} with MTP at depth 2 and {shown(d['power']['no speculation'][220][0])} without "
            f"speculation; board energy per token is {shown(p220[3])} and "
            f"{shown(d['power']['no speculation'][220][3])}.")),
        f"Phase K, {level(d['k_level'])} % intervals.",
        SUM.front(s),
        "## The crashes",
        para(f"In the llama-server phases up to F, all run overclocked, {f['shares'][0]} to {f['shares'][1]} % of",
             "runs ended in a GPU hang (Xid 109) while processing a prompt. A run here is one setting over the 40",
             f"prompts once. In a later replay of prompts alone, {crash_on} of {crash_n} requests crashed with the clock",
             f"offsets and none of {crash_z} without them. Phases {f['stock']}, at stock clocks, had no crash.",
             "Which of the two offsets matters is not known. [The crashes](docs/crashes.md)."),
        "## What these results do not cover",
        "\n".join(para(*x, initial="- ", indent="  ") for x in (
            ("Two RTX 3090 cards, in two hosts. Every phase but T ran in one virtual machine; Phase T ran Phase",
             "S's single-request conditions on a second, bare-metal host. No other GPU."),
            ("Other work ran on the first host beside some phases, including a shell loop from another project during",
             "Phases L1 to D3; the",
             "[appendix](PREREGISTRATION.md#appendix-2026-12-22-builds-files-and-clock-states-across-phases) and the",
             "phases' errata say what. On the second host, in Phase T, NVML's per-process reading gave a process",
             f"not of the run 10 % or more of the card's shader, encoder or decoder time in {f['t']['other'][0]} of "
             f"{f['t']['samples']:,} samples, {f['t']['other'][2]} of them while a server of the run had 10 % or more too."),
            ("Each phase's comparisons ran in one session. Phase A was repeated whole a day later and agreed within",
             "0.001. Phase P ran one of Phase N's comparisons again, and Phase R three of Phase P's; they agreed",
             "within 0.007 and 0.003. Phase T ran Phase S's ten comparisons with one request at a time again on the",
             "second host; they agreed within 0.020."),
            ("The prompts are MT-Bench's 40 first turns, three sets of 100 from dolly, GSM8K and HumanEval, and eight",
             f"long documents. Phases H, M, I, K, N, P, Q and R all ran the first set ({s['lengths'][0]} to",
             f"{s['lengths'][2]} tokens long, median {s['lengths'][1]}), Phases S and T the second and Phase V the third.",
             "Only the draft depth, at temperature 0, was tested on prompts held out."),
            ("In Phase Q, which sampled at the model file's defaults, the settings compared sent each prompt with one",
             "seed, and each setting gave it the same response in every block. Its intervals therefore cover timing",
             "and the choice of prompts, not what another seed would give."),
            ("Within a response MTP was fastest at the start, so prompts with shorter responses may show a larger",
             "gain; Phases M and K cannot separate this from the kind of prompt."),
            ("MTP changed the generated text, so the rates compare different responses. Only Phases N, P, R and S",
             "graded any of it, and no verdict reads the grades."),
            ("For Phases L1 to B, the order of registration and run rests on commit times set on the author's",
             "machine. From Phase D on, each registration was merged on GitHub before its first run. Phase S's note",
             "on why it ran again was merged after its second run."))),
        "[The full list](docs/limitations.md).",
        "## How to recompute",
        para("No GPU is needed to recompute a report from its run records. Clone the whole history, then, for",
             "Phase S:"),
        "\n".join(["```sh",
                   "git clone https://github.com/thc1006/qwen4-speculative-decoding-rtx3090",
                   "cd qwen4-speculative-decoding-rtx3090",
                   f"python3 analysis/s_report.py results/{S_RUN.name} |",
                   f"  diff - analysis/s_report_{S_RUN.name}.md",
                   "```"]),
        para("The one line it shows says that `bench/retest_runner.py` has changed since Phase S ran; the rest of"
             " the report matches." if f["s_runner_changed"] else "No output means the report matches.",
             "The script uses only the standard library and git, and was run here with Python 3.13. See [every",
             "report's command](docs/reproduce.md) and what running a phase again needs."),
        anchors("continuous-integration") + "\n[CI](docs/ci.md) runs the tests without a GPU.",
        anchors("the-order-of-registrations-and-runs"),
        "## How the measurements are made",
        para("In the llama-server phases each setting ran its own server, in rounds whose order alternates, cycles",
             "or is random, so that drift over a session falls on every setting alike. Requests used temperature 0",
             "and seed 42, except Phase Q's, most of which used the model file's sampling.",
             "See [server settings, estimator, intervals and the times of every registration and run](docs/methods.md)."),
        "## Phases",
        "Listed in the order they ran; A2, a repeat of A, shares A's row.",
        para("**With the card overclocked.** Their rates do not compare with those of the later phases; the",
             "results are on their pages."),
        over_table,
        "**At stock clocks.**",
        stock_table,
        "## Upstream llama.cpp",
        para("The llama.cpp issues and pull requests that bear on these results, with the state of each on",
             f"{DS.AS_OF}, are in [the table](docs/upstream.md)."),
        "## Host, build and weights",
        "The GPU and Host rows describe the first host.",
        "\n".join([
            "| part | detail |",
            "|---|---|",
            "| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W unless a phase set it |",
            f"| Host | {f['host']} |",
            f"| Second host (T) | bare metal, {f['t']['cpu']}, RTX 3090 at 350 W, driver {f['t']['driver']} |",
            "| llama.cpp | a274a3948 (L1 to H); with #33778 (H, M, I, J, K); upstream 4897f0762 (N, P, Q, R, S, T, V) |",
            "| Weights | `unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ4_XS: 20.5 GB on the card and an 11.5 GB n-gram table read "
            "by the CPU |"]),
        para(f"{anchors('other-measurements')}[Revisions, hashes, compiler and CPU pinning](docs/host.md). Earlier",
             "work on [Qwen3.6](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090) and",
             "[Qwen3.8](https://github.com/thc1006/qwen3.8-speculative-decoding-rtx3090), and",
             "[other people's measurements of Qwen4](docs/related.md), used other builds, models or clocks, so their",
             "rates do not compare with these."),
        "## Licence",
        LICENCE,
    ]
    return "\n\n".join(blocks) + "\n"


def main() -> None:
    sys.stdout.write(page(facts()))


if __name__ == "__main__":
    main()
