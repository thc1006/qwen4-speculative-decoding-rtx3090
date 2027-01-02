"""Phase K's results (`### Phase K results, ` in PREREGISTRATION.md), the documents'
Phase K parts and docs/xid_findings.md's Phase K paragraph.

They are held to the run's committed report,
analysis/k_report_k1_20261214_155230.md, which analysis/k_report.py must
reproduce byte for byte from the run's directory: every decimal in them is one
the report prints or the registration states, or one these tests derive from
the report or the run's files; the tables are the report's row by row; and
each sentence that carries a figure, a direction or a verdict is built here
from the report. analysis/k_results.py prints every one of those texts, and
each committed text is its output byte for byte, paragraph boundaries
included; the script stops, printing nothing, when the report's figures do not
fit a sentence's words, and each such check has a test here.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import disclosures as DS  # noqa: E402
import j_results as JRS  # noqa: E402
import k2_predictions as K2  # noqa: E402
import k_report as KR  # noqa: E402
import k_results as KRS  # noqa: E402
import summary as SUM  # noqa: E402
import m_results as MR  # noqa: E402
import q_results as QR  # noqa: E402
import r_results as RRS  # noqa: E402
import s_results as SRS  # noqa: E402
import t_results as TR  # noqa: E402
import v_results as VRS  # noqa: E402
from tests import documents as DOC  # noqa: E402

RESULTS = "### Phase K results, "
RUN = ROOT / "results" / "k1_20261214_155230"
PILOT = ROOT / "results" / "pilot" / "kload_20261214_102906"
REPORT = ROOT / "analysis" / "k_report_k1_20261214_155230.md"
CHAIN = ROOT / "results" / "chain_k_20261214"
I_RUN = ROOT / "results" / "i1_20261212_075103"
M_RUN = ROOT / "results" / "m1_20261210_164550"
J_RUN = ROOT / "results" / "j1_20261213_055404"
README_HEADING = "# K: the power limit, decode rate and board energy"
PAGE, FOUND, INDEX = "docs/phases/k.md", "docs/findings.md", "docs/phases/README.md"
FOUND_LINK = "(phases/k.md#k-the-power-limit-decode-rate-and-board-energy)"
INDEX_LINK = "(k.md#k-the-power-limit-decode-rate-and-board-energy)"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
# a list of phases that ends with K: "Phases G, H, M, I, J and K", "Phases H, M, I and K"
PHASES_WITH_K = re.compile(r"\b[Pp]hases? (?:[A-Z]\w*(?:, | and | to ))+K\b")
# four-decimal figures of Phase K's report that the README states for other phases
ELSEWHERE = ("0.7329", "0.8326", "0.9273", "0.9432", "0.9949", "0.9966", "0.9988", "0.9996", "1.0003",
             "1.0063", "1.0117", "1.3073")
BASE = K2.BASE
N1, N2, N3 = K2.DEPTHS
ARMS = list(K2.ARMS)
NAME = {a: K2.name(a) for a in ARMS}
LIMITS, CAPPED = list(K2.LIMITS), list(K2.CAPPED)
RATIO = r"([0-9.]+) \[([0-9.]+), ([0-9.]+)\]"


def prereg() -> str:
    # bytes decoded, not read_text: universal newlines would read a CRLF line as LF
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def phase_k_section() -> str:
    m = re.search(r"^## Phase K:.*?(?=^## |\Z)", prereg(), re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase K:` section"
    # up to the next phase's heading: the one blank line before it separates the sections
    s = m.group(0)
    return s[:-1] if m.end() < len(prereg()) and s.endswith("\n\n") else s


def registration_part() -> str:
    s = phase_k_section()
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def results_part() -> str:
    s = phase_k_section()
    i = s.find("\n" + RESULTS)
    return "" if i < 0 else s[i:]


def joined(text: str) -> str:
    return " ".join(text.split())


def report() -> str:
    return REPORT.read_text(encoding="utf-8")


def readme() -> str:
    """The front page and every document, one after another."""
    return DOC.everywhere()


def page() -> str:
    return "\n" + DOC.read(PAGE)


def readme_k_section(text: str) -> str:
    """Phase K's section on its page: from its heading to the next heading of level 1 or 2."""
    start = text.index("\n" + README_HEADING)
    ends = [i for i in (text.find("\n## ", start + 1), text.find("\n# ", start + 1)) if i > 0]
    return text[start:min(ends)] if ends else text[start:]


def readme_k_bullet(text: str) -> str:
    """The bullet of "What it found" that links Phase K's page."""
    found = text[text.index("\n## What it found"):]
    got = [b for b in found.split("\n- ") if FOUND_LINK in b]
    assert len(got) == 1, got
    return got[0]


def readme_k_row(text: str) -> str:
    got = [x for x in text.splitlines() if x.startswith(f"| [K]{INDEX_LINK} |")]
    assert len(got) == 1, got
    return got[0]


def part(a: str, b: str) -> str:
    rep = report()
    i = rep.index(a)
    return rep[i:rep.index(b, i)]


def q1_rows() -> list[tuple]:
    """(a, c, limit, rate, lo, hi, verdict, counter (r, lo, hi), field (r, lo, hi), passes, energy verdict),
    read here and not by the script."""
    out = []
    for a, c, lim, *g in re.findall(rf"^\| ([a-z0-9 ]+) against ([a-z0-9 ]+) at (\d+) W \| {RATIO} \| ([^|]+) \| "
                                    rf"{RATIO} \| {RATIO} \| (\d) \| ([^|]+) \|$",
                                    part("## Question 1", "## Question 2"), re.M):
        out.append((a, c, int(lim), g[0], g[1], g[2], g[3], tuple(g[4:7]), tuple(g[7:10]), g[10], g[11]))
    return out


def q3_rows() -> list[tuple]:
    out = []
    for a, lim, *g in re.findall(rf"^\| ([a-z0-9 ]+) at (\d+) W against 420 W \| {RATIO} \| ([^|]+) \| {RATIO} \| "
                                 rf"{RATIO} \| (\d) \| ([^|]+) \|$", part("## Question 3", "## The outcomes"), re.M):
        out.append((a, int(lim), g[0], g[1], g[2], g[3], tuple(g[4:7]), tuple(g[7:10]), g[10], g[11]))
    return out


def times() -> dict:
    """The run's times as its files record them."""
    env = (RUN / "env.txt").read_text(encoding="utf-8")
    start = datetime.fromisoformat(re.search(r"^date: (\S+)$", env, re.M).group(1))
    done = json.loads((RUN / "b20" / "RUN_COMPLETE.json").read_text(encoding="utf-8"))["completed_at"]
    end = datetime.strptime(done, "%Y-%m-%dT%H:%M:%S%z")
    rc = datetime.fromisoformat((RUN / "RUN_COMPLETE").read_text(encoding="utf-8").strip())
    driver = datetime.strptime(RUN.name.split("_", 1)[1], "%Y%m%d_%H%M%S")
    secs = int((end - start).total_seconds())
    return {"driver": driver, "start": start, "end": end, "rc": rc, "secs": secs, "hours": f"{secs / 3600:.1f}"}


def sensitivity_moves() -> tuple[str, str]:
    """The largest move of a rate estimate without each block's first arm-run, in questions 1 and 3."""
    sens = part("Questions 1 and 3 without each block's first arm-run", "Each block's settling:")
    s1 = {(a, c, int(lim)): float(r) for a, c, lim, r in re.findall(
        r"^\| ([a-z0-9 ]+) against ([a-z0-9 ]+) at (\d+) W \| ([0-9.]+) \[", sens, re.M)}
    s3 = {(a, int(lim)): float(r) for a, lim, r in re.findall(
        r"^\| ([a-z0-9 ]+) at (\d+) W against 420 W \| ([0-9.]+) \[", sens, re.M)}
    d1 = max(abs(s1[(a, c, lim)] - float(r)) for a, c, lim, r, *_ in q1_rows())
    d3 = max(abs(s3[(a, lim)] - float(r)) for a, lim, r, *_ in q3_rows())
    return f"{d1:.4f}", f"{d3:.4f}"


def derived() -> set:
    """Decimals the texts carry that neither the report nor the registration prints: the blocks' length in
    hours, the tolerance as a ratio, the pilot's readings, the sensitivity's largest moves."""
    pc = json.loads((PILOT / "k_control.json").read_text(encoding="utf-8"))["counter_over_field_pct"]
    tol = float(re.search(r"the readings' agreement ([0-9.]+) %", report()).group(1))
    return {times()["hours"], f"{1 + tol / 100:.4f}", f"{min(pc.values()):.2f}", f"{max(pc.values()):.2f}",
            *sensitivity_moves()}


def known() -> set:
    return set(DECIMAL.findall(report())) | set(DECIMAL.findall(registration_part())) | derived()


class TheResults(unittest.TestCase):
    """Phase K's results in PREREGISTRATION.md, held to the run's committed report."""

    def test_the_committed_report_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "k_report.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=900, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        self.assertEqual(p.stdout, REPORT.read_bytes())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = KR.main([str(RUN)])
        self.assertEqual((rc, out.getvalue()), (0, report()))

    def test_the_pilot_ran_on_the_runs_commit(self):
        ctl = (RUN / "k_control_check.txt").read_text(encoding="utf-8").split()
        self.assertEqual((ctl[0], Path(ctl[1]).name, ctl[4]), ("pass", PILOT.name, ctl[7]))
        res = joined(results_part())
        self.assertIn(f"Run `results/{RUN.name}`, on main at {ctl[7][:7]}, after the load pilot "
                      f"`results/pilot/{PILOT.name}` on the same commit,", res)
        pc = json.loads((PILOT / "k_control.json").read_text(encoding="utf-8"))
        self.assertEqual((pc["verdict"], pc["commit"]), ("pass", ctl[4]))

    def test_the_two_parts_are_the_whole_section(self):
        self.assertTrue(results_part().startswith("\n" + RESULTS))
        self.assertEqual(registration_part() + results_part(), phase_k_section())
        self.assertEqual(prereg().count(RESULTS), 1)

    def test_the_driver_reads_the_section_with_its_results_as_before(self):
        # bench/run_d.sh and analysis/k_report.py read the whole section, the results included
        self.assertEqual(KR.registered_prompt_sha(), hashlib.sha256(KR.PROMPT_FILE.read_bytes()).hexdigest())
        self.assertIsNotNone(KR.registered_record_sha())
        self.assertEqual(KR.registered_limit(), K2.HANG_S)
        self.assertEqual(len(KR.registered_files() or {}), 2)
        res = joined(results_part())
        for words in ("BENCH_REQUEST_LIMITS", "is a hang", "sha256 `", "Question 1: ", "Question 2: Phase A's form",
                      "Question 3: the rate", "The highest limit at which the rate is shown lower than at 420 W is"):
            self.assertNotIn(words, res)
        reg = KR.registered_predictions()
        self.assertEqual((len(reg["q1"]), len(reg["q2"]), len(reg["q3"])), (26, 10, 13))

    def test_the_driver_does_not_refuse_the_section_with_its_results(self):
        # bench/run_d.sh's own lines: every `### ` part of Phase K's section is an addendum to it, and a
        # sentence there with a number of seconds and a word of a request's limit refuses every k1 run
        src = (ROOT / "bench" / "run_d.sh").read_text(encoding="utf-8")
        awk = "HADD=$(echo \"$HSEC\" | awk '/^### / {on = 1} on' | tr '\\n' ' ' | sed 's/  */ /g')"
        m = re.search(r"      KHANG=\$\(sed .*?\n        \| grep -iE '[^\n]*'\)\n", src, re.S)
        self.assertIn(awk, src)
        self.assertIsNotNone(m)

        def khang(sec: str) -> str:
            p = subprocess.run(["bash", "-c", f"HSEC=$(cat)\n{awk}\n{m.group(0)}printf '%s' \"$KHANG\""],
                               input=sec.encode("utf-8"), capture_output=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
            return p.stdout.decode("utf-8")
        self.assertEqual(khang(phase_k_section()), "")
        # the rule sees a sentence of the results that pairs seconds with a request
        bad = phase_k_section().replace("**Limits.** ", "**Limits.** Each request waited 30 s. ")
        self.assertNotEqual(bad, phase_k_section())
        self.assertIn("Each request waited 30 s.", khang(bad))

    def test_every_decimal_in_phase_ks_results_is_one_the_report_prints_or_the_registration_states(self):
        self.assertEqual(sorted(set(DECIMAL.findall(joined(results_part()))) - known()), [])

    def test_the_blocks_times_are_the_runs(self):
        tm = times()
        res = joined(results_part())
        cost = re.search(r"205 s, ([0-9.]+) h at the model's middle beta .*? with every settling at its cap, ([0-9.]+) h "
                         r"at beta = 1", joined(registration_part()))
        self.assertIn(f"The driver started at {tm['driver']:%H:%M} on {tm['driver']:%Y-%m-%d}; the blocks ran from "
                      f"{tm['start']:%H:%M:%S} that day to {tm['end']:%H:%M:%S} on {tm['end']:%Y-%m-%d} ({tm['secs']:,} "
                      f"seconds, or {tm['hours']} h, against the {cost.group(1)} to {cost.group(2)} h of \"Cost\"), and "
                      f"the driver wrote `RUN_COMPLETE` at {tm['rc']:%H:%M:%S}.", res)
        self.assertEqual(tm["secs"], 29729)

    def test_the_pilot_is_its_record(self):
        pc = json.loads((PILOT / "k_control.json").read_text(encoding="utf-8"))
        n = sum(c["answered"] for v in pc["counts"].values() for c in v.values())
        peak = max(c["peak_mib"] for v in pc["counts"].values() for c in v.values())
        ratios = pc["counter_over_field_pct"].values()
        self.assertEqual((n, pc["mechanism"]["changes"], pc["mechanism"]["windows"]), (40, 6, 20))
        self.assertIn("\nNVIDIA GeForce RTX 3090, 610.43.02, 420.00 W\n", (RUN / "env.txt").read_text(encoding="utf-8"))
        self.assertIn(f"{n} requests answered, two an arm at each of the five limits, none crashed, the memory peaked "
                      f"at {peak:,} MiB, each of its 6 changes of the limit was read back, and its 20 windows each had "
                      f"both marks. Over its windows of a few seconds the counter read {min(ratios):.2f} to "
                      f"{max(ratios):.2f} % of the field-186 integral", joined(results_part()))

    def test_the_results_tables_are_the_reports_row_by_row(self):
        res = results_part()
        tab = res[res.index("**Question 1**"):res.index("On the rate, every depth was faster")]
        got = [x for x in tab.splitlines() if x.startswith("| ") and not x.startswith("| comparison")]
        want = [f"| {a} against {c} at {lim} W | {r} | {lo} to {hi} | {v} | {ec[0]} ({ec[1]} to {ec[2]}) | {ef[0]} "
                f"({ef[1]} to {ef[2]}) | {n} | {ev} |" for a, c, lim, r, lo, hi, v, ec, ef, n, ev in q1_rows()]
        self.assertEqual(len(want), 30)
        self.assertEqual(got, want)
        tab = res[res.index("**Question 3**"):res.index("On the rate, no speculation and depths 1 and 2")]
        got = [x for x in tab.splitlines() if x.startswith("| ") and not x.startswith("| comparison")]
        want = [f"| {a} at {lim} W against 420 W | {r} | {lo} to {hi} | {v} | {ec[0]} ({ec[1]} to {ec[2]}) | {ef[0]} "
                f"({ef[1]} to {ef[2]}) | {n} | {ev} |" for a, lim, r, lo, hi, v, ec, ef, n, ev in q3_rows()]
        self.assertEqual(len(want), 16)
        self.assertEqual(got, want)
        kn = re.findall(rf"^\| ([a-z0-9 ]+) \| (\d+) \| {RATIO} \| (yes|no) \|$",
                        part("## The known negative", "The two ends' energy"), re.M)
        tab = res[res.index("**Known negative.**"):res.index("So question 3 gives verdicts.")]
        self.assertEqual([x for x in tab.splitlines() if x.startswith("| ") and not x.startswith("| arm")],
                         [f"| {a} | {n} | {r} | {lo} to {hi} | {w} |" for a, n, r, lo, hi, w in kn])
        self.assertEqual(len(kn), 4)
        ptab = res[res.index("**Predictions.**"):res.index("Prediction 3 missed on")]
        got_p = re.findall(r"^\| (\d)\. .* \| (hit|missed|not scored)(?::.*)? \|$", ptab, re.M)
        want_p = re.findall(r"^(\d)\. (hit|missed|not scored): ", part("## The predictions", "7. "), re.M) + [("7", "hit")]
        self.assertEqual(got_p, want_p)
        self.assertEqual(len(got_p), 7)

    def test_the_levels_are_the_reports(self):
        head = report()
        self.assertIn("question 1 99.83 %, question 2 one-sided 97.5 %, question 3 99.69 %", head)
        res = joined(results_part())
        self.assertIn("**Question 1** (each pair at each limit; 99.83 % intervals;", res)
        self.assertIn("against itself at 420 W in the same pass; 99.69 % intervals):", res)
        self.assertIn("with its 90 % interval within 0.99 to 1.01:", res)
        self.assertEqual((f"{100 * K2.Q1_LEVEL:.2f}", f"{100 * K2.Q3_LEVEL:.2f}"), ("99.83", "99.69"))

    def test_the_directions_and_verdicts_the_texts_state_are_the_reports(self):
        # read here from the report, apart from the script: what each direction and verdict word asserts
        q1 = {(a, c, lim): (r, lo, hi, v, ec, ef, n, ev) for a, c, lim, r, lo, hi, v, ec, ef, n, ev in q1_rows()}
        nb, d1, d2, d3 = (NAME[a] for a in ARMS)
        for lim in LIMITS:
            for a, c in ((d1, nb), (d2, nb), (d3, nb), (d2, d1), (d3, d1)):
                self.assertEqual(q1[(a, c, lim)][3], "faster")
                self.assertGreater(float(q1[(a, c, lim)][1]), 1)
            self.assertEqual(q1[(d3, d2, lim)][3], "not shown")
            for a in (d1, d2, d3):
                self.assertEqual(q1[(a, nb, lim)][7], "less energy per token")
                self.assertLess(max(float(q1[(a, nb, lim)][4][2]), float(q1[(a, nb, lim)][5][2])), 1)
            for a in (d2, d3):
                self.assertEqual(q1[(a, d1, lim)][7], "not shown" if lim == 420 else "less energy per token")
        self.assertEqual({q1[(d3, d2, lim)][7] for lim in CAPPED}, {"not shown"})
        self.assertEqual(q1[(d3, d2, 420)][7], "the readings differ (counter higher, field 186 not shown)")
        q3 = {(a, lim): (r, lo, hi, v, ec, ef, n, ev) for a, lim, r, lo, hi, v, ec, ef, n, ev in q3_rows()}
        for a in (nb, d1, d2, d3):
            for lim in (280, 250, 220):
                self.assertEqual((q3[(a, lim)][3], q3[(a, lim)][7]), ("slower", "less energy per token"))
            self.assertEqual(q3[(a, 350)][3], "slower" if a == d3 else "not shown")
            self.assertEqual(q3[(a, 350)][7], "less energy per token" if a in (d2, d3) else "not shown")
        self.assertEqual(re.findall(r"^\| (\d+) \| (depth \d) \| (depth \d) \|$", part("## Question 2", "## Question 3"),
                                    re.M), [(str(lim), "depth 2", "depth 2") for lim in LIMITS])
        self.assertIn("| no speculation | 280 W | 220 W |\n| depth 1 | 280 W | 220 W |\n| depth 2 | 280 W | 220 W |\n"
                      "| depth 3 | 350 W | 220 W |\n", report())
        self.assertIn("with the rate not shown more than 2 % lower: depth 2 at 350 W, depth 3 at 350 W.", report())
        for a in (d2, d3):
            self.assertGreater(float(q3[(a, 350)][1]), 0.98)
        self.assertIn("Each arm's rate in block 20 over block 1, both at 420 W, per prompt; holds.", report())
        self.assertNotIn("No verdicts", report())
        self.assertNotIn("## Notes", report())

    def test_the_results_sentences_are_the_reports(self):
        res = joined(results_part())
        q1 = {(a, c, lim): (r, ec, ef) for a, c, lim, r, lo, hi, v, ec, ef, n, ev in q1_rows()}
        q3 = {(a, lim): (r, lo, ec, ef) for a, lim, r, lo, hi, v, ec, ef, n, ev in q3_rows()}
        nb, d1, d2, d3 = (NAME[a] for a in ARMS)

        def sp(xs):
            return f"{min(xs, key=float)} to {max(xs, key=float)}"

        def rates(a, c):
            return sp([q1[(a, c, lim)][0] for lim in LIMITS])

        def en(a, c, lims=LIMITS):
            return sp([q1[(a, c, lim)][1][0] for lim in lims])
        self.assertIn(f"depth 1 at {rates(d1, nb)} of its rate, depth 2 at {rates(d2, nb)} and depth 3 at "
                      f"{rates(d3, nb)}. Depths 2 and 3 were faster than depth 1 at every limit, at {rates(d2, d1)} and "
                      f"{rates(d3, d1)}. Depth 3 against depth 2 was not shown faster or slower at any limit "
                      f"({rates(d3, d2)}).", res)
        self.assertIn(f"by the counter, depth 1 {en(d1, nb)} of it, depth 2 {en(d2, nb)} and depth 3 {en(d3, nb)}. "
                      f"Depths 2 and 3 took less than depth 1 at every limit below 420 W ({en(d2, d1, CAPPED)} and "
                      f"{en(d3, d1, CAPPED)}); at 420 W neither was shown either way ({q1[(d2, d1, 420)][1][0]} and "
                      f"{q1[(d3, d1, 420)][1][0]}). Depth 3 against depth 2 was not shown either way below 420 W "
                      f"({en(d3, d2, CAPPED)}); at 420 W the two readings differ, the counter's interval above 1, "
                      f"{q1[(d3, d2, 420)][1][1]} to {q1[(d3, d2, 420)][1][2]} around {q1[(d3, d2, 420)][1][0]}, and the "
                      f"integral's across it, {q1[(d3, d2, 420)][2][1]} to {q1[(d3, d2, 420)][2][2]} around "
                      f"{q1[(d3, d2, 420)][2][0]}, so there is no verdict.", res)
        arms = (nb, d1, d2, d3)
        self.assertIn(f"At 220 W the arms kept {sp([q3[(a, 220)][0] for a in arms])} of their rate at 420 W.", res)
        self.assertIn(f"at 350 W depths 2 and 3 took less ({q3[(d2, 350)][2][0]} and {q3[(d3, 350)][2][0]} by the "
                      "counter), and no speculation and depth 1 were not shown either way. At 220 W the arms took "
                      f"{sp([q3[(a, 220)][2][0] for a in arms])} of their energy per token at 420 W by the counter and "
                      f"{sp([q3[(a, 220)][3][0] for a in arms])} by field 186.", res)
        self.assertIn(f"its lower bound at question 3's level above 0.98 ({q3[(d2, 350)][1]} and {q3[(d3, 350)][1]}).",
                      res)
        out = re.search(r"^- (b\d\d) (depth \d) at (\d+) W: counter ([0-9.]+) J, field 186 ([0-9.]+) J, counter over "
                        r"field ([0-9.]+)$", report(), re.M).groups()
        self.assertEqual(out[:3], ("b09", "depth 1", "350"))
        self.assertIn(f"**The readings.** 79 of the 80 windows have their counter within 0.4 % of their field-186 "
                      f"integral. One does not: depth 1 at 350 W in block 9, counter {out[3]} J against {out[4]} J, a "
                      f"ratio of {out[5]}.", res)
        means = re.findall(r"^\| \d+ \| [a-z0-9 ]+ \| 4 \| ([-+0-9.]+) % \|", part("## The readings", "## Controls"), re.M)
        self.assertEqual(len(means), 20)
        self.assertIn(f"ran from {min(means, key=float)} to {max(means, key=float)} %.", res)
        d1m, d3m = sensitivity_moves()
        self.assertIn(f"the rate estimates moved by at most {d1m} in question 1 and {d3m} in question 3", res)
        heat = {(int(lim), a): (w, sm, c, int(rows), int(cap)) for lim, a, w, rows, cap, c, sm in re.findall(
            r"^\| (\d+) \| ([a-z0-9 ]+) \| ([0-9.]+) \| (\d+) \| (\d+) \| 0 \| 0 \| 0 \| ([0-9.]+) \| [0-9.]+ \| [0-9.]+ "
            r"\| ([0-9.]+) \| [0-9.]+ \|$", part("The board in the requests' decode windows", "Questions 1 and 3 "
                                                                                               "without"), re.M)}
        self.assertEqual(len(heat), 20)
        m_power = re.search(r"the new file drew ([0-9.]+) W without speculation and ([0-9.]+), ([0-9.]+) and ([0-9.]+) "
                            r"W at depths 1, 2 and 3", joined(registration_part())).groups()
        caps = [heat[(420, a)][4] for a in arms]
        rows = [heat[(420, a)][3] for a in arms]
        self.assertIn(f"the card drew {heat[(420, nb)][0]}, {heat[(420, d1)][0]}, {heat[(420, d2)][0]} and "
                      f"{heat[(420, d3)][0]} W at 420 W for no speculation and depths 1, 2 and 3, against Phase M's "
                      f"{m_power[0]}, {m_power[1]}, {m_power[2]} and {m_power[3]}, with the power-cap reason set in "
                      f"{min(caps)} to {max(caps)} of an arm's {min(rows):,} to {max(rows):,} one-second samples; under "
                      "each lower limit every arm drew within 2 % of the limit, "
                      + ", ".join(f"{sp([heat[(lim, a)][0] for a in arms])} W at {lim}" for lim in (350, 280, 250))
                      + f" and {sp([heat[(220, a)][0] for a in arms])} W at 220. The mean SM clock was "
                      f"{sp([heat[(420, a)][1] for a in arms])} MHz at 420 W and {sp([heat[(220, a)][1] for a in arms])} "
                      f"MHz at 220 W, the lower the deeper the arm; the mean temperature "
                      f"{sp([heat[(420, a)][2] for a in arms])} C at 420 W and {sp([heat[(220, a)][2] for a in arms])} C "
                      "at 220 W", res)
        for lim in CAPPED:
            for a in arms:
                self.assertTrue(0.98 * lim <= float(heat[(lim, a)][0]) <= lim, (lim, a))
        en_tab = dict(((int(lim), a), c) for lim, a, c in re.findall(
            r"^\| (\d+) \| ([a-z0-9 ]+) \| ([0-9.]+) \| [0-9.]+ \| [0-9.]+ \| [0-9.]+ \| [0-9.]+ \| [0-9.]+ \| [0-9.]+ \| "
            r"[0-9.]+ \| [0-9.]+ \| [0-9.]+ \|$", part("Energy per token by limit and arm", "The board in the requests'"),
            re.M))
        self.assertIn(f"By the counter, no speculation took {en_tab[(420, nb)]} J a token at 420 W and "
                      f"{en_tab[(220, nb)]} at 220 W, and depth 2 {en_tab[(420, d2)]} and {en_tab[(220, d2)]}.", res)
        floors = re.search(r"floor 1 ([0-9.]+) W, floor 2 ([0-9.]+) W\.", report()).groups()
        self.assertIn(f"was {floors[0]} W before the warm-up and {floors[1]} W after the last block", res)
        acc = dict(re.findall(r"^\| 420 \| (depth \d) \| ([0-9.]+) \|", part("Acceptance and tokens a step", "Crashes by "
                                                                                                           "limit"), re.M))
        self.assertIn(f"the same at every limit: {acc[d1]} at depth 1, {acc[d2]} at depth 2 and {acc[d3]} at depth 3.",
                      res)
        sett = re.findall(r"^- block \d+ at \d+ W, .*?, (settled|stopped at its cap) after", report(), re.M)
        self.assertEqual((len(sett), sett.count("stopped at its cap")), (16, 5))
        self.assertIn("Of the sixteen settlings after a change of the limit, five stopped at their cap", res)
        l1 = re.search(r"tg128 at 220 W kept ([0-9.]+) of its rate at 420 W", joined(registration_part())).group(1)
        self.assertIn(f"Without speculation the rate at 220 W was {q3[(nb, 220)][0]} of its rate at 420 W; L1's "
                      f"llama-bench, on the old file with the clock offsets, had kept {l1}", res)
        self.assertGreater(float(q3[(nb, 220)][0]), float(l1))

    def test_the_predictions_are_the_reports(self):
        res = joined(results_part())
        pre = dict((n, (v, d)) for n, v, d in re.findall(r"^(\d)\. (hit|missed|not scored): (.*)$", report(), re.M))
        self.assertEqual({n: v for n, (v, _) in pre.items()},
                         {"1": "hit", "2": "hit", "3": "missed", "4": "missed", "5": "hit", "6": "hit", "7": "hit"})
        for n in "34567":
            self.assertIn(f"{pre[n][0]}: {pre[n][1]} |", res)
        self.assertIn("Predictions 1, 2, 5, 6 and 7 hit.", res)
        self.assertEqual(pre["4"][1], "48 hit, 1 missed, 1 not scored: depth 2 against depth 1 at 420 W, energy not shown")
        self.assertIn("Prediction 3 missed on the one window outside the tolerance, by 1.0045 against a bound of 1.0040.",
                      res)

    def test_the_requests_the_piece_prompts_and_the_limits_changes_are_the_runs(self):
        tags = set()
        for m in re.finditer(r"^\| (\S+) \| \d+ \| ([0-9, ]+) \|$", KRS.PIECES.read_text(encoding="utf-8"), re.M):
            if any(150 <= int(x) <= 340 for x in m.group(2).split(", ")):
                tags.add(m.group(1))
        n = total = first = 0
        for rec in sorted(RUN.glob("b[0-9][0-9]/*__rep0.json")):
            rows = json.loads(rec.read_text(encoding="utf-8"))["rows"]
            total += len(rows)
            first += sum(1 for x in rows if x.get("attempt") == 1)
            n += sum(1 for x in rows if x.get("tag") in tags)
        self.assertEqual((len(tags), n, total, first), (17, 1360, 8000, 8000))
        res, text = joined(results_part()), joined(readme())
        xid = joined((ROOT / "docs" / "xid_findings.md").read_text(encoding="utf-8"))
        self.assertIn("**Requests and crashes.** 8,000 of 8,000 requests counted: four arms, twenty blocks, 100 prompts.",
                      res)
        self.assertIn(f"had no crash in {total:,} requests, {n:,} of them on Phase H's 17 prompts with such a piece", text)
        self.assertIn(f"The 17 prompts processed in a piece of 150 to 340 tokens had {n:,} requests in the run, all "
                      "answered.", xid)
        self.assertIn(f"had no crash in its load pilot (40 requests) or its run ({total:,} requests,", xid)
        for d in (RUN, PILOT):
            self.assertEqual((d / "kernel.log").read_text(encoding="utf-8").strip(), "-- No entries --")
        for name in ("retries_1.txt", "retries_2.txt"):
            self.assertEqual((RUN / name).read_text(encoding="utf-8"), "")
        sets = [x.split("\t")[1:3] for x in (RUN / "power.txt").read_text(encoding="utf-8").splitlines() if "\tset " in x]
        self.assertEqual(len(sets), 17)
        self.assertEqual(sets[-1], ["restore", "set 420 W"])
        self.assertIn("The power limit was changed sixteen times,", res)
        off = (RUN / "offsets.txt").read_text(encoding="utf-8")
        self.assertIn("read '100 800'", off)
        self.assertIn("bench/gpu_state.sh --expect-zeroed 2130,9751 --limit 420 passed", off)
        self.assertIn("The driver read the offsets as 100 and 800, set both to 0, read back 0 and 0, recorded maximum "
                      "clocks of 2,130 and 9,751 MHz", res)

    def test_the_chains_logs_are_the_runs(self):
        log = (CHAIN / "chain_k1_20261214_155200" / "chain.log").read_text(encoding="utf-8")
        self.assertIn("k1 rc=0 dir=", log)
        self.assertIn(f"results/{RUN.name}", log)
        self.assertIn("power (after_k1): 420.00 W, 420.00 W", log)
        plog = (CHAIN / "chain_kpilot_20261214_102906" / "chain.log").read_text(encoding="utf-8")
        self.assertIn(f"results/pilot/{PILOT.name}", plog)
        self.assertIn("k_control rc=0", plog)
        for f in ("README.txt", "chain_kpilot.sh", "chain_k1_run.sh", "chain_g_common.sh"):
            self.assertTrue((CHAIN / f).is_file(), f)

    def test_the_results_fit_78_columns_but_the_tables(self):
        self.assertEqual([x for x in results_part().splitlines() if len(x) > 78 and not x.startswith("| ")], [])

    def test_the_results_say_what_is_described_and_what_the_energy_is(self):
        res = joined(results_part())
        for words in ("**Described, not judged.** The energy figures are NVML's, the card's own counter and its power "
                      "field, with no external meter: they are read as ratios between arms and limits within this run, "
                      "and the joules are not calibrated.",
                      "**Controls, described.**",
                      "The two ends' energy per token, described and gating nothing:",
                      "**Limits.** One session, on this card with driver 610.43.02, at stock clocks, with 420 W the card's default limit; the "
                      "board's energy alone, not the CPU's, the memory's or the host's.",
                      "**What follows.** No decision follows from this phase: later phases keep 420 W, stock clocks, "
                      "the #33778 build, the new file and the depth Phases M and I set."):
            self.assertEqual(res.count(words), 1, words)


class TheReadme(unittest.TestCase):
    """The README's Phase K parts: its subsection, its bullet and its row, held to the report."""

    def test_every_decimal_in_the_readmes_phase_k_parts_is_one_the_report_prints_or_the_registration_states(self):
        parts = joined(" ".join((readme_k_section(page()), readme_k_bullet(DOC.read(FOUND)),
                                 readme_k_row(DOC.read(INDEX)))))
        # and the figures analysis/disclosures.py computes from the run for the section
        self.assertEqual(sorted(set(DECIMAL.findall(parts)) - known() - set(DECIMAL.findall(DS.lent()))), [])

    def test_the_readme_section_stops_at_the_next_subsection(self):
        t = f"x\n# J: j\n\nj\n{README_HEADING}\n\nin K\n# N: n\n\nin N\n## Next\n\nlast\n"
        self.assertEqual(readme_k_section(t), f"\n{README_HEADING}\n\nin K")
        self.assertEqual(readme_k_section(t.replace("# N: n\n\nin N\n", "")), f"\n{README_HEADING}\n\nin K")

    def test_the_readme_tables_are_the_reports(self):
        sec = readme_k_section(page())
        q1 = {(a, c, lim): (r, ec[0]) for a, c, lim, r, lo, hi, v, ec, ef, n, ev in q1_rows()}
        q3 = {(a, lim): (r, ec[0]) for a, lim, r, lo, hi, v, ec, ef, n, ev in q3_rows()}
        nb, d1, d2, d3 = (NAME[a] for a in ARMS)
        rows = [x for x in sec.splitlines() if re.match(r"^\| \d+ W \|", x)]
        want = [f"| {lim} W | " + " | ".join(", ".join(q1[(a, nb, lim)]) for a in (d1, d2, d3)) + " |" for lim in LIMITS]
        want += [f"| {lim} W | " + " | ".join(", ".join(q3[(a, lim)]) for a in (nb, d1, d2, d3)) + " |" for lim in CAPPED]
        self.assertEqual(rows, want)
        self.assertIn("| limit | depth 1, rate and energy | depth 2, rate and energy | depth 3, rate and energy |", sec)
        self.assertIn("| limit | no speculation, rate and energy | depth 1, rate and energy | depth 2, rate and energy "
                      "| depth 3, rate and energy |", sec)

    def test_the_readme_says_what_the_energy_is_and_that_nothing_is_decided(self):
        sec = joined(readme_k_section(page()))
        for words in ("The energy figures are NVML's, the card's own counter and its power field, with no external "
                      "meter: they are read as ratios between arms and limits within this run, and the joules are not "
                      "calibrated.", "One session, on this card with driver 610.43.02, at stock clocks, with 420 W the card's default limit;",
                      "It was registered to change no setting.", "No decision follows: later phases on the first host keep 420 W,",
                      "prediction 4 on one direction of 50: depth 2 was predicted to take less energy per token than "
                      "depth 1 at 420 W, which was not shown; 48 hit, and one, depth 3 against depth 2 at 420 W, was not "
                      "scored, the readings differing there.",
                      "Described, not judged:"):
            self.assertEqual(sec.count(words), 1, words)
        bullet = joined(readme_k_bullet(DOC.read(FOUND)))
        self.assertIn("The energy is NVML's reading of the board alone, with no external meter, in one session; no "
                      "setting changes.", bullet)
        self.assertIn("(NVML's readings, ratios only). No setting changes. |", readme_k_row(DOC.read(INDEX)))


class TheTexts(unittest.TestCase):
    """analysis/k_results.py prints every part of the documents that states Phase K's results; each
    committed part is that text byte for byte, in its place, and no other part names Phase K."""

    @classmethod
    def setUpClass(cls):
        # the script's checks stop it with SystemExit, which unittest does not catch in a class's setup
        try:
            cls.t, cls.stopped = KRS.texts(RUN), None
        except SystemExit as e:
            cls.t, cls.stopped = {}, str(e)

    def setUp(self):
        self.assertIsNone(self.stopped, self.stopped)

    def test_the_script_runs_and_prints_each_text(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "k_results.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=900, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        self.assertEqual(p.stdout.decode("utf-8"), "".join(f"<!-- {k} -->\n{v}\n\n" for k, v in self.t.items()))

    def test_the_results_subsection_is_the_scripts(self):
        # from its heading to the end of Phase K's section
        self.assertEqual(results_part(), "\n" + self.t["PREREGISTRATION.md, the results"] + "\n")

    def test_the_readme_section_is_the_scripts(self):
        # the page is the printed section and nothing else
        self.assertEqual(DOC.read(PAGE), self.t["docs/phases/k.md, the Phase K section"] + "\n")
        self.assertEqual(readme_k_section(page()), page())

    def test_every_other_readme_part_is_the_scripts_once(self):
        every = readme()
        kinds = {"paragraph": 0, "bullet": 0, "row": 0}
        for name, block in self.t.items():
            dest = name.split(", ", 1)[0]
            if dest not in DOC.DOCS or dest == PAGE:
                continue
            text = DOC.framed(dest)
            with self.subTest(part=name):
                self.assertEqual(every.count(block), 1)
                if block.startswith("| "):
                    kinds["row"] += 1
                    self.assertEqual(text.count("\n" + block + "\n"), 1)
                elif block.startswith("- "):
                    kinds["bullet"] += 1
                    self.assertEqual(len(re.findall(r"\n" + re.escape(block) + r"\n(?:- |\n)", text)), 1)
                else:
                    kinds["paragraph"] += 1
                    self.assertEqual(text.count("\n\n" + block + "\n\n"), 1)
        self.assertEqual(kinds, {"paragraph": 3, "bullet": 5, "row": 2})

    def test_each_part_stands_where_it_belongs(self):
        jt = JRS.texts(J_RUN)
        t = self.t
        found, index = DOC.read(FOUND), DOC.read(INDEX)
        self.assertEqual(found.count(jt["docs/findings.md, what it found"] + "\n"
                                     + t["docs/findings.md, what it found"] + "\n"), 1)
        self.assertEqual(index.count(jt["docs/phases/README.md, the row of phases"] + "\n"
                                     + t["docs/phases/README.md, the row of phases"] + "\n"), 1)
        self.assertEqual(found.count(t["docs/findings.md, the clocks"] + "\n\n" + t["docs/findings.md, the status"]
                                     + "\n\n" + SUM.texts()["docs/findings.md, the words used"]
                                     + "\n\n## What it found\n"), 1)
        self.assertEqual(DOC.read("docs/limitations.md").count(
            "# What these results do not cover\n\n" + t["docs/limitations.md, not covered: clocks"]
            + "\n" + t["docs/limitations.md, not covered: energy"] + "\n"
            + QR.texts(ROOT / "results" / "q1_20261224_162816")["docs/limitations.md, not covered: memory temperature"]
            + "\n" + MR.texts(M_RUN)["docs/limitations.md, not covered: build and weights"] + "\n"), 1)
        self.assertTrue(DOC.read("docs/crashes.md").endswith("\n\n" + t["docs/crashes.md, the crashes"] + "\n"))
        self.assertTrue(found.endswith("\n" + t["docs/findings.md, the crashes in what it found"] + "\n"))

    def test_the_xid_paragraph_is_the_scripts(self):
        text = (ROOT / "docs" / "xid_findings.md").read_bytes().decode("utf-8")
        block = self.t["docs/xid_findings.md, Phase K"]
        # Phases N and P's paragraph, which this script prints too, follows Phase K's, Phase Q's follows that and
        # Phase R's follows Phase Q's
        self.assertTrue(text.endswith("\n\n" + JRS.texts(J_RUN)["docs/xid_findings.md, Phase J"] + "\n\n" + block
                                      + "\n\n" + self.t["docs/xid_findings.md, Phases N and P"] + "\n\n"
                                      + QR.texts(ROOT / "results" / "q1_20261224_162816")["docs/xid_findings.md, Phase Q"]
                                      + "\n\n" + RRS.texts()["docs/xid_findings.md, Phase R"]
                                      + "\n\n" + SRS.texts()["docs/xid_findings.md, Phase S"]
                                      + "\n\n" + TR.texts()["docs/xid_findings.md, Phase T"]
                                      + "\n\n" + VRS.texts()["docs/xid_findings.md, Phase V"] + "\n"))
        self.assertEqual(text.count("Phase K"), block.count("Phase K"))

    def test_no_other_readme_part_names_phase_k(self):
        text = DOC.hand_text()
        for marker in ("Phase K", "J and K", "I and K", "[K](", "(#k-", "(k.md", "/k.md", "k1_2026", "kload_2026",
                       "2026-12-15", "energy per token", "NVML", "350 W", "250 W"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, text)
        self.assertIsNone(PHASES_WITH_K.search(text))
        figs = {x for x in DECIMAL.findall(report()) if len(x.split(".")[1]) == 4}
        # no four-decimal figure of the report, but those that stand in the text for other phases
        self.assertEqual(sorted(x for x in figs if x in text), sorted(ELSEWHERE))

    def test_the_readme_outside_the_printed_parts_is_frozen(self):
        self.assertEqual(hashlib.sha256(DOC.hand_text().encode("utf-8")).hexdigest(), DOC.HAND_SHA)

    def test_the_xid_findings_name_phase_k_once_and_are_frozen_outside_it(self):
        text = DOC.outside(DOC.XID, DOC.printed())
        for marker in ("Phase K", "J and K", "[K](", "k1_2026", "2026-12-15"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, text)
        self.assertIsNone(PHASES_WITH_K.search(text))
        self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), DOC.XID_SHA)

    def test_the_section_and_the_results_are_whole(self):
        res = results_part()
        self.assertTrue(res.endswith("\n") and not res.endswith("\n\n"))
        self.assertIn("\n" + RESULTS + KRS.DATE + "\n\n", prereg())
        reg = registration_part()
        self.assertTrue(reg.endswith("calibration.\n") and not reg.endswith("\n\n"))
        sec = readme_k_section(page())
        self.assertTrue(sec.startswith("\n" + README_HEADING + "\n"))
        self.assertEqual(sec, page())


class TheLaterPhases(unittest.TestCase):
    """The parts this script prints that list the phases at stock clocks name Phases N, P, Q, R, S and T too, from their
    runs' records; the status line's date is the latest results' or run's."""

    def test_the_phases_at_stock_clocks_are_the_records(self):
        self.assertEqual(KRS.stock_phases(), ["G", "H", "M", "I", "J", "K", "N", "P", "Q", "R", "S", "T", "V"])
        self.assertEqual(KRS.STOCK, "G, H, M, I, J, K, N, P, Q, R, S, T and V")
        for run in ("n1_20261216_103002", "p1_20261218_092059", "q1_20261224_162816", "r1_20261227_091754",
                    "s1_20261228_122242", "s1_20261229_032951"):
            zeroed = {json.loads(f.read_text(encoding="utf-8"))["offsets_zeroed"]
                      for f in (ROOT / "results" / run / "sq1").glob("*__rep*.json")}
            self.assertEqual(zeroed, {"2130,9751"}, run)

    def test_the_second_hosts_offsets_are_its_records(self):
        self.assertTrue(KRS.second_host_at_stock())
        run = ROOT / "results" / KRS.DS.RUN_OF["T"]
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / run.name
            copy.mkdir()
            (copy / "env.txt").write_bytes((run / "env.txt").read_bytes())
            after = (run / "gpu_state_after.txt").read_text(encoding="utf-8")
            doctored = after.replace('"memory_clock_offset": 0', '"memory_clock_offset": 800')
            self.assertNotEqual(doctored, after)
            (copy / "gpu_state_after.txt").write_text(doctored, encoding="utf-8")
            with mock.patch.object(KRS.DS, "RES", Path(d)), self.assertRaises(SystemExit) as e:
                KRS.second_host_at_stock()
        self.assertIn("the second host's offsets", str(e.exception))

    def test_the_status_date_is_the_latest_results(self):
        self.assertEqual(KRS.latest_date(), "2027-01-01")
        self.assertIn("\n### Phase T results, 2027-01-01\n", (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"))
        self.assertTrue(KRS.texts(RUN)["docs/findings.md, the status"].startswith("**Status, 2027-01-01:**"))
        # the results heading gives the date without Phase T's run, and a run later than every heading counts too
        with mock.patch.object(KRS.DS, "RUN_OF", {k: v for k, v in KRS.DS.RUN_OF.items() if k != "T"}):
            self.assertEqual(KRS.latest_date(), "2027-01-01")
        with mock.patch.object(KRS.DS, "RUN_OF", {**KRS.DS.RUN_OF, "U": "u1_20270102_000000"}):
            self.assertEqual(KRS.latest_date(), "2027-01-02")

    def test_the_counts_of_n_and_p_in_the_crash_parts(self):
        t = KRS.texts(RUN)
        self.assertIn("576, 8,000, 3,600, 6,400, 6,400, 9,600, 19,200 (over S's two runs), 3,200 and 14,400 requests.",
                      joined(t["docs/findings.md, the crashes in what it found"]))
        self.assertIn("had no crash in 3,600, 6,400, 6,400 and 9,600 requests and ran no arm with the offsets. Of "
                      "these, 1,600 of Phase P's ran MTP at depth 2 with two or four requests in flight, and 4,800 of "
                      "Phase R's ran MTP at depth 1 or 2 with two or four. Phase S, on 100 other prompts on the same "
                      "build and settings, had no crash in 9,600 requests in either of its two runs, 4,800 of each with "
                      "MTP at depth 1, 2 or 3 in two or four requests in flight, and ran no arm with the offsets.",
                      joined(t["docs/crashes.md, the crashes"]))
        self.assertIn("Phase V, on 100 more prompts on the same build, with both offsets 0 and the default `-ub`, had "
                      "no crash in 14,400 requests, 9,600 of them with MTP at depth 1, 2 or 3 in two or four requests "
                      "in flight, and ran no arm with the offsets.", joined(t["docs/crashes.md, the crashes"]))

    def test_another_phase_at_stock_clocks(self):
        with mock.patch.object(KRS, "stock_phases", lambda: ["G", "H", "M", "I", "J", "K", "N", "P", "Q"]):
            with self.assertRaises(SystemExit) as e:
                KRS.texts(RUN)
        self.assertIn("the phases at stock clocks are", str(e.exception))

    def test_other_depths_in_flight(self):
        lv = {k: dict(v) for k, v in KRS.DS.later().items()}
        lv["R"]["flight_depths"] = {"2": 4800}
        with mock.patch.object(KRS.DS, "later", lambda: lv):
            with self.assertRaises(SystemExit) as e:
                KRS.texts(RUN)
        self.assertIn("the depths of the MTP requests in flight", str(e.exception))

    def test_a_crash_in_phase_n(self):
        real = KRS.DS.later()
        lv = {k: dict(v) for k, v in real.items()}
        lv["N"]["crashed"] = 1
        with mock.patch.object(KRS.DS, "later", lambda: lv):
            with self.assertRaises(SystemExit) as e:
                KRS.texts(RUN)
        self.assertIn("a crash or an `-ub` in N, P, R, S or V", str(e.exception))

    def test_phase_vs_requests_in_flight_at_other_depths(self):
        lv = {k: dict(v) for k, v in KRS.DS.later().items()}
        lv["V"]["flight_depths"] = {"2": 9600}
        with mock.patch.object(KRS.DS, "later", lambda: lv):
            with self.assertRaises(SystemExit) as e:
                KRS.texts(RUN)
        self.assertIn("the depths of the MTP requests in flight of Phase P, R or V", str(e.exception))


class TheTextsRefuse(unittest.TestCase):
    """analysis/k_results.py stops, and prints nothing, when the report's figures or the run's files
    do not fit its words: each direction, order and verdict word it prints is checked."""

    def refused(self, pairs: list[tuple[str, str]], why: str) -> None:
        rep = report()
        for old, new in pairs:
            self.assertEqual(rep.count(old), 1, old)
            rep = rep.replace(old, new)
        with self.assertRaises(SystemExit) as e:
            KRS.texts(RUN, rep)
        self.assertIn(why, str(e.exception))

    def refused_run(self, change: dict, why: str) -> None:
        real = KRS.run_facts
        with mock.patch.object(KRS, "run_facts", lambda run: {**real(run), **change}):
            with self.assertRaises(SystemExit) as e:
                KRS.texts(RUN)
        self.assertIn(why, str(e.exception))

    def test_the_unchanged_report_is_printed(self):
        self.assertEqual(KRS.texts(RUN, report()), KRS.texts(RUN))

    def test_a_crash_or_a_ub_in_phase_t(self):
        real = KRS.DS.run_records
        for name, change in (("a crash", lambda r: dict(r, crashed=True)),
                             ("a retry", lambda r: dict(r, left_for_retry=True)),
                             ("no answer", lambda r: dict(r, unanswered=True)),
                             ("an -ub", lambda r: dict(r, argv=[*r["argv"], "-ub", "128"])),
                             ("an --ubatch-size", lambda r: dict(r, argv=[*r["argv"], "--ubatch-size", "128"]))):
            def doctored(run, change=change):
                got = real(run)
                if run != KRS.DS.RUN_OF["T"]:
                    return got
                return [(got[0][0], got[0][1], change(got[0][2])), *got[1:]]
            with self.subTest(changed=name):
                with mock.patch.object(KRS.DS, "run_records", doctored), self.assertRaises(SystemExit) as e:
                    KRS.texts(RUN)
                self.assertIn("a crash or an `-ub` in Phase T", str(e.exception))

    def test_a_run_without_verdicts(self):
        self.refused([("\n\nRead by `analysis/k_report.py`.", "\n\nNo verdicts: x.\n\nRead by `analysis/k_report.py`.")],
                     "the report gives no verdicts, or notes something about the run")

    def test_a_note_on_the_run(self):
        self.refused([("7. hit: 5 hit, 0 missed, 0 not scored\n", "7. hit: 5 hit, 0 missed, 0 not scored\n\n## Notes\n\n"
                                                                    "- a note\n")],
                     "the report gives no verdicts, or notes something about the run")

    def test_a_crash(self):
        self.refused([("| depth 2 | 280 | 0 | 0 | 0 | 1.0000 | no |", "| depth 2 | 280 | 1 | 0 | 0 | 0.5000 | no |")],
                     "an arm crashed, or fails the crash rule")

    def test_a_crash_listed_or_an_xid_line(self):
        self.refused([("Xid lines: 0", "Xid lines: 1")], "a crash or Xid line")
        self.refused([("(the arm-runs' and the settlings'):\n\n- none", "(the arm-runs' and the settlings'):\n\n- 280 W, "
                       "depth 2, block 3, t: class P")], "a crash or Xid line")

    def test_the_known_negative_failing(self):
        self.refused([("per prompt; holds.", "per prompt; fails.")], "the known negative did not hold for every arm")
        self.refused([("| depth 2 | 100 | 1.0041 [1.0031, 1.0051] | yes |", "| depth 2 | 100 | 1.0041 [1.0031, 1.0151] | "
                                                                             "yes |")],
                     "the known negative did not hold for every arm")

    def test_a_depth_not_faster(self):
        self.refused([("| depth 2 against depth 1 at 250 W | 1.1048 [1.0787, 1.1314] | faster |",
                       "| depth 2 against depth 1 at 250 W | 1.1048 [0.9787, 1.1314] | not shown |")],
                     "question 1: a depth not shown faster")

    def test_depth_3_shown_faster_than_depth_2(self):
        self.refused([("| depth 3 against depth 2 at 280 W | 1.0087 [0.9866, 1.0313] | not shown |",
                       "| depth 3 against depth 2 at 280 W | 1.0087 [1.0066, 1.0313] | faster |")],
                     "question 1: depth 3 against depth 2 shown faster or slower")

    def test_a_depths_energy_not_lower_than_no_speculations(self):
        self.refused([("0.7366 [0.7308, 0.7424] | 0.7371 [0.7309, 0.7433] | 4 | less energy per token |",
                       "0.7366 [0.7308, 1.0424] | 0.7371 [0.7309, 0.7433] | 4 | not shown |")],
                     "question 1: a depth's energy per token not shown lower than no speculation's")

    def test_depth_2s_energy_against_depth_1s_shown_at_420_w(self):
        self.refused([("0.9510 [0.8927, 1.0130] | 0.9491 [0.8818, 1.0215] | 4 | not shown |",
                       "0.9510 [0.8927, 0.9930] | 0.9491 [0.8818, 0.9915] | 4 | less energy per token |")],
                     "question 1: depth 2's or depth 3's energy against depth 1's")

    def test_the_readings_agreeing_on_depth_3_against_depth_2(self):
        self.refused([("1.0378 [1.0037, 1.0730] | 1.0402 [0.9988, 1.0833] | 4 | the readings differ (counter higher, "
                       "field 186 not shown) |", "1.0378 [1.0037, 1.0730] | 1.0402 [1.0008, 1.0833] | 4 | more energy per "
                                                 "token |")],
                     "question 1: depth 3's energy against depth 2's is not as the text says")

    def test_question_2_giving_another_depth(self):
        self.refused([("| 250 | depth 2 | depth 2 |", "| 250 | depth 2 | depth 3 |")],
                     "question 2 does not give depth 2")

    def test_a_rate_not_shown_lower_at_280_w(self):
        self.refused([("| depth 1 at 280 W against 420 W | 0.9693 [0.9593, 0.9794] | slower |",
                       "| depth 1 at 280 W against 420 W | 0.9693 [0.9593, 1.0094] | not shown |")],
                     "question 3: the rates against 420 W are not as the text says")

    def test_an_energy_not_shown_lower_at_250_w(self):
        self.refused([("0.7218 [0.7078, 0.7360] | 0.7233 [0.7123, 0.7345] | 4 | less energy per token |",
                       "0.7218 [0.7078, 1.0360] | 0.7233 [0.7123, 0.7345] | 4 | not shown |")],
                     "question 3: the energies against 420 W are not as the text says")

    def test_an_estimate_rising_with_a_lower_limit(self):
        self.refused([("| depth 3 at 250 W against 420 W | 0.9286 [0.9240, 0.9331] |",
                       "| depth 3 at 250 W against 420 W | 0.8286 [0.8240, 0.8331] |")],
                     "question 3: an arm's estimates do not fall with the limit")

    def test_another_limit_of_least_energy(self):
        self.refused([("| depth 1 | 280 W | 220 W |", "| depth 1 | 280 W | 250 W |")],
                     "the highest limit shown lower or the limit of least energy")

    def test_another_trade_off(self):
        self.refused([("not shown more than 2 % lower: depth 2 at 350 W, depth 3 at 350 W.",
                       "not shown more than 2 % lower: depth 2 at 350 W.")], "the trade-offs")

    def test_another_outcome(self):
        self.refused([("- A trade-off: depth 3 at 350 W has its energy per token shown lower than at 420 W with its rate "
                       "not shown more than 2 % lower.\n", "- depth 3 fails the crash rule at 350 W (1 D and O crashes "
                                                             "against 0); the crashes are listed below.\n")],
                     "the report's outcomes")

    def test_a_second_window_outside_the_tolerance(self):
        self.refused([("left without an energy figure: 1.", "left without an energy figure: 2.")],
                     "the windows outside the tolerance are not one")

    def test_the_window_outside_being_anothers(self):
        self.refused([("- b09 depth 1 at 350 W: counter", "- b09 depth 2 at 350 W: counter")],
                     "the window outside the tolerance is not depth 1's at 350 W")

    def test_a_window_without_an_energy_figure(self):
        self.refused([("Windows without an energy figure: 0.", "Windows without an energy figure: 1.")],
                     "the windows outside the tolerance are not one")

    def test_a_comparison_on_three_passes_elsewhere(self):
        self.refused([("0.7366 [0.7308, 0.7424] | 0.7371 [0.7309, 0.7433] | 4 |",
                       "0.7366 [0.7308, 0.7424] | 0.7371 [0.7309, 0.7433] | 3 |")],
                     "the comparisons with three passes are not depth 1's at 350 W")

    def test_a_text_differing(self):
        self.refused([("- depth 2 at 250 W: 400 of 400", "- depth 2 at 250 W: 399 of 400")], "the controls")

    def test_a_capped_window_above_its_limit(self):
        self.refused([("exceeds their limit: 0.", "exceeds their limit: 1.")], "the controls")

    def test_a_prediction_scored_otherwise(self):
        self.refused([("5. hit: 10 hit, 0 missed, 0 not scored", "5. missed: 9 hit, 1 missed, 0 not scored: x")],
                     "the predictions scored")

    def test_prediction_4_missing_elsewhere(self):
        self.refused([("depth 2 against depth 1 at 420 W, energy not shown\n5.",
                       "depth 3 against depth 1 at 420 W, energy not shown\n5.")],
                     "prediction 4 missed other than on depth 2's energy against depth 1's at 420 W")

    def test_a_settling_that_crashed(self):
        self.refused([("- block 8 at 280 W, depth 2: 1 attempt(s), crashes none,",
                       "- block 8 at 280 W, depth 2: 2 attempt(s), crashes [('settle', 'D')],")],
                     "a settling crashed or started again")

    def test_an_acceptance_differing_between_limits(self):
        self.refused([("| 250 | depth 2 | 0.6375 | 2.2666 |", "| 250 | depth 2 | 0.6475 | 2.2666 |")],
                     "an arm's acceptance differs between limits")

    def test_a_thermal_reason_in_a_decode_window(self):
        self.refused([("| 420 | depth 3 | 382.9 | 935 | 42 | 0 | 0 | 0 |", "| 420 | depth 3 | 382.9 | 935 | 42 | 3 | 0 | 0 |")],
                     "a thermal or power-brake reason was set in a decode window")

    def test_a_decode_power_far_below_its_limit(self):
        self.refused([("| 280 | depth 2 | 278.4 | 974 |", "| 280 | depth 2 | 268.4 | 974 |")],
                     "a decode window's power above its limit, or more than 2 % below it")

    def test_the_power_not_rising_with_depth(self):
        self.refused([("| 420 | depth 1 | 356.3 | 1022 |", "| 420 | depth 1 | 376.3 | 1022 |")],
                     "the arms' power at 420 W does not rise with depth")

    def test_the_sm_clock_not_falling(self):
        self.refused([("| 65.2 | 67.0 | 34.4 | 1518.7 | 9501.0 |", "| 65.2 | 67.0 | 34.4 | 1718.7 | 9501.0 |")],
                     "the SM clock at 220 W is not below 420 W's, the lower the deeper the arm")

    def test_a_sensitivity_estimate_on_the_other_side(self):
        self.refused([("| depth 3 against depth 2 at 250 W | 1.0063 [0.9845, 1.0287] | 2 |",
                       "| depth 3 against depth 2 at 250 W | 0.9963 [0.9845, 1.0287] | 2 |")],
                     "a sensitivity estimate lies on the other side of 1")

    def test_no_speculation_keeping_less_than_l1s(self):
        self.refused([("| no speculation at 220 W against 420 W | 0.9003 [0.8994, 0.9013] | slower |",
                       "| no speculation at 220 W against 420 W | 0.8403 [0.8394, 0.8413] | slower |")],
                     "no speculation at 220 W kept less of its rate than L1's tg128")

    def test_a_floor_that_is_not_an_idle_cards(self):
        self.refused([("floor 1 32.8 W, floor 2 35.7 W.", "floor 1 52.8 W, floor 2 35.7 W.")], "a floor above 50 W")

    def test_prediction_3_counting_other_windows(self):
        self.refused([("3. missed: 79 of 80 windows within 0.4 %", "3. missed: 78 of 80 windows within 0.4 %")],
                     "prediction 3's count")

    def test_not_every_request_counted(self):
        self.refused_run({"counted": 7999}, "not every request counted at its first attempt")
        self.refused_run({"first": 7999}, "not every request counted at its first attempt")
        self.refused_run({"left_out": {"t"}}, "not every request counted at its first attempt")

    def test_a_piece_prompts_request_missing(self):
        self.refused_run({"piece_requests": 1359}, "a piece prompt's request is missing")

    def test_another_number_of_changes(self):
        self.refused_run({"changes": 15}, "the run's blocks and changes of the limit are not the registered")

    def test_the_blocks_length_outside_the_costs_range(self):
        self.refused_run({"secs": 40000}, "the blocks' length is outside the Cost's range")

    def test_a_report_of_another_run(self):
        self.refused([("board energy (k1_20261214_155230)", "board energy (k1_20261214_155231)")],
                     "the report is of another run")

    def test_question_2_corrected_giving_depth_2_or_the_window_moving_a_verdict(self):
        real = DS.k_energy()
        for change in ({"pick": {"counter": K2.NEW[2], "field": K2.NEW[1]}}, {"same": False}, {"move": 0.002},
                       {"field_rank": 2}):
            with self.subTest(change=change), mock.patch.object(DS, "k_energy", lambda: {**real, **change}):
                with self.assertRaises(SystemExit) as e:
                    KRS.texts(RUN)
                self.assertIn("question 2 corrected over the limits, or the window left out", str(e.exception))

    def test_a_wrapped_line_that_reads_as_a_list(self):
        with self.assertRaises(SystemExit) as e:
            KRS.para("x " * 39 + "2. y")
        self.assertIn("a wrapped line reads as Markdown", str(e.exception))
        # a number and its unit stay on one line
        self.assertEqual(KRS.para("x " * 37 + "420 W y").split("\n")[1], "420 W y")


if __name__ == "__main__":
    unittest.main()
