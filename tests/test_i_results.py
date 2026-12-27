"""Phase I's results (`### Phase I results, ` in PREREGISTRATION.md), the README's
Phase I parts and docs/xid_findings.md's Phase I paragraph.

They are held to the run's committed report,
analysis/i_report_i1_20261212_075103.md, which analysis/i_report.py must
reproduce byte for byte: every decimal in them is one the report prints or the
registration states, or one these tests derive from the run's files; the tables
are the report's row by row; and each sentence that carries a figure, a
direction or a verdict is built here from the report. analysis/i_results.py
prints every one of those texts, and each committed text is its output byte
for byte, paragraph boundaries included; the script stops, printing nothing,
when the report's figures do not fit a sentence's words, and each such check
has a test here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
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
import i_results as IR  # noqa: E402
import j_results as JRS  # noqa: E402
import k_results as KRS  # noqa: E402
import summary as SUM  # noqa: E402
import m_results as MR  # noqa: E402
import n_results as NRS  # noqa: E402
import p_results as PRS  # noqa: E402
import q_results as QR  # noqa: E402
import r_results as RRS  # noqa: E402

RESULTS = "### Phase I results, "
RUN = ROOT / "results" / "i1_20261212_075103"
PILOT = ROOT / "results" / "pilot" / "iload_20261212_072020"
REPORT = ROOT / "analysis" / "i_report_i1_20261212_075103.md"
CHAIN_REPORT = ROOT / "results" / "chain_i_20261212" / "chain_i1_20261212_075003" / "i_report.md"
M_RUN = ROOT / "results" / "m1_20261210_164550"
J_RUN = ROOT / "results" / "j1_20261213_055404"
PIECES = ROOT / "analysis" / "h_prompts_pieces.md"
README_HEADING = "### I: MTP depth on responses of up to 2,048 tokens"
README_ANCHOR = "(#i-mtp-depth-on-responses-of-up-to-2048-tokens)"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
# a list of phases that ends with I: "Phases G, H, M and I", "Phases H to I"
PHASES_WITH_I = re.compile(r"\b[Pp]hases? (?:[A-Z]\w*(?:, | and | to ))+I\b")
# four-decimal figures of Phase I's report that the README states for other phases
ELSEWHERE = ("0.8200", "0.9988", "0.9996", "1.0003", "1.3698")
# sha256 of the README and of docs/xid_findings.md with the printed parts taken out (`outside`); updated
# with Phase J's results, whose printed parts took in Phase G's bullet, row and setting and the bullet on
# long prompts, which named Phase G alone until then
# and with the README's section on continuous integration
# and with the README's What to run section, taken out as a printed part, and the sentences corrected
# outside the printed parts
README_OUTSIDE_SHA = "c260c5fdc3eda73b4a05cbb88d1ecddebcaab7f290ba8cfed935aa035e88aa30"
XID_OUTSIDE_SHA = "ccf4f995df48bb54f4aae58ef3f75d1a5a41d17ecbb6a5e7b4acc800dd785ce2"
BASE = "baseline-pr33778-mtp1207"
NOSTREAM = "spec-mtpe-n2-pr33778-mtp1207-nostream"
DEPTHS = (1, 2, 3, 4)
ALTS = (1, 3, 4)


def arm(n: int) -> str:
    return f"spec-mtpe-n{n}-pr33778-mtp1207"


def prereg() -> str:
    # bytes decoded, not read_text: universal newlines would read a CRLF line as LF
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def phase_i_section() -> str:
    m = re.search(r"^## Phase I:.*?(?=^## |\Z)", prereg(), re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase I:` section"
    return m.group(0)


def registration_part() -> str:
    """Phase I's section before its results."""
    s = phase_i_section()
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def errata_part() -> str:
    """The errata added after the results (analysis/disclosures.py prints them; tests/test_disclosures.py
    holds them to it)."""
    s = phase_i_section()
    e = s.find("\n### Erratum")
    return "" if e < 0 else s[e + 1:]


def results_part() -> str:
    """From the results' heading to the section's end, or to the errata added after the results."""
    s = phase_i_section()
    i = s.find("\n" + RESULTS)
    if i < 0:
        return ""
    e = s.find("\n### Erratum", i)
    return s[i:] if e < 0 else s[i:e + 1]


def revision_part() -> str:
    """The revision of 2026-12-12, joined, up to the results."""
    reg = registration_part()
    return joined(reg[reg.index("\n### Revision, 2026-12-12, "):])


def joined(text: str) -> str:
    return " ".join(text.split())


def h_more_readme() -> str:
    """The README paragraph analysis/h_more.py prints, as its committed description holds it
    (tests/test_h_predictions.py holds the two together)."""
    text = (ROOT / "analysis" / "h_more_h1_20261209_021336.md").read_text(encoding="utf-8")
    return text.split("## Text for README.md, Phase H section")[1].strip("\n")


def outside(text: str, i_texts: dict) -> str:
    """`text` with every part analysis/i_results.py, analysis/m_results.py, analysis/j_results.py and the other
    result scripts print taken out, and analysis/h_more.py's paragraph."""
    for block in (list(i_texts.values()) + list(MR.texts(M_RUN).values()) + list(JRS.texts(J_RUN).values())
                  + list(KRS.texts(ROOT / "results" / "k1_20261214_155230").values())
                  + list(NRS.texts(ROOT / "results" / "n1_20261216_103002").values())
                  + list(PRS.printed(ROOT / "results" / "p1_20261218_092059").values()) + list(DS.texts().values())
                  + list(QR.texts(ROOT / "results" / "q1_20261224_162816").values())
                  + list(SUM.texts().values()) + list(RRS.texts().values()) + [h_more_readme()]):
        text = text.replace("\n" + block + "\n", "\n\n")
    return text


def report() -> str:
    return REPORT.read_text(encoding="utf-8")


def readme() -> str:
    return (ROOT / "README.md").read_bytes().decode("utf-8")


def readme_i_section(text: str) -> str:
    """The README's Phase I subsection: from its heading to the next heading of level 2 or 3."""
    start = text.index("\n" + README_HEADING)
    ends = [i for i in (text.find("\n## ", start + 1), text.find("\n### ", start + 1)) if i > 0]
    return text[start:min(ends)]


def readme_i_bullet(text: str) -> str:
    """The bullet of "What it found" that links Phase I's subsection."""
    found = text[text.index("\n## What it found"):text.index("\n## Phases")]
    got = [b for b in found.split("\n- ") if README_ANCHOR in b]
    assert len(got) == 1, got
    return got[0]


def readme_i_row(text: str) -> str:
    got = [x for x in text.splitlines() if x.startswith(f"| [I]{README_ANCHOR} |")]
    assert len(got) == 1, got
    return got[0]


def square_times() -> dict:
    """The run's times as its files record them: the driver's start (the directory's name), the
    square's start (env.txt), its end (sq1/RUN_COMPLETE.json) and RUN_COMPLETE."""
    env = (RUN / "env.txt").read_text(encoding="utf-8")
    start = datetime.fromisoformat(re.search(r"^date: (\S+)$", env, re.M).group(1))
    done = json.loads((RUN / "sq1" / "RUN_COMPLETE.json").read_text(encoding="utf-8"))["completed_at"]
    end = datetime.strptime(done, "%Y-%m-%dT%H:%M:%S%z")
    rc = datetime.fromisoformat((RUN / "RUN_COMPLETE").read_text(encoding="utf-8").strip())
    driver = datetime.strptime(RUN.name.split("_", 1)[1], "%Y%m%d_%H%M%S")
    secs = int((end - start).total_seconds())
    return {"driver": driver, "start": start, "end": end, "rc": rc, "secs": secs, "hours": f"{secs / 3600:.1f}"}


def piece_prompts() -> set[str]:
    tags = set()
    for m in re.finditer(r"^\| (\S+) \| \d+ \| ([0-9, ]+) \|$", PIECES.read_text(encoding="utf-8"), re.M):
        if any(150 <= int(x) <= 340 for x in m.group(2).split(", ")):
            tags.add(m.group(1))
    return tags


def report_rows() -> list[dict]:
    """The report's families table, row by row, read here and not by the script."""
    rep = report()
    fam = rep[rep.index("## The families"):rep.index("## Question 1")]
    rows = []
    for r in fam.splitlines():
        c = r.split(" | ")
        if r.startswith("| ") and len(c) == 8 and c[4] != "ratio" and not c[4].startswith("-"):
            rows.append({"family": c[0][2:], "comparison": c[1], "prompts": c[2], "blocks": c[3], "ratio": c[4],
                         "lo": DECIMAL.findall(c[5])[0], "hi": DECIMAL.findall(c[5])[1],
                         "level": re.search(r"\(([0-9.]+) %\)", c[5]).group(1), "verdict": c[7].rstrip(" |")})
    return rows


def row(family: str, comparison: str) -> dict:
    got = [r for r in report_rows() if r["family"] == family and r["comparison"] == comparison]
    assert len(got) == 1, (family, comparison)
    return got[0]


def described(pattern: str) -> tuple:
    m = re.search(pattern, report(), re.M)
    assert m, pattern
    return m.groups()


def by_window(a: str) -> dict:
    g = described(rf"^- {re.escape(a)}: window 1 (\d+) requests, median ([0-9.]+) tok/s, tokens a step ([0-9.]+); "
                  r"window 2 (\d+) requests, median ([0-9.]+) tok/s, tokens a step ([0-9.]+); window 3 (\d+) "
                  r"requests, median ([0-9.]+) tok/s, tokens a step ([0-9.]+)$")
    return {w: {"n": g[3 * (w - 1)], "rate": g[3 * (w - 1) + 1], "tps": g[3 * (w - 1) + 2]} for w in (1, 2, 3)}


def q1_by_window(d: int) -> dict:
    g = described(rf"^- question 1 by window, {arm(2)} against {arm(d)}: window 1 ([0-9.]+) over \d+ request pairs; "
                  r"window 2 ([0-9.]+) over \d+ request pairs; window 3 ([0-9.]+) over \d+ request pairs$")
    return dict(zip((1, 2, 3), g))


def kind(k: str, label: str) -> str:
    line = described(rf"^  - {k}: (.*)$")[0]
    m = re.search(rf"(?:^|; ){re.escape(label)} ([0-9.]+)(?=;|$)", line)
    assert m, (k, label)
    return m.group(1)


class TheResults(unittest.TestCase):
    """Phase I's results in PREREGISTRATION.md, held to the run's committed report."""

    def report_of(self, run_dir: Path) -> bytes:
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "i_report.py"), str(run_dir)], cwd=ROOT,
                           capture_output=True, timeout=600, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        return p.stdout

    def test_the_committed_report_is_the_scripts(self):
        # bytes on both sides, and the chain's copy, written as the run ended, is the same file; a
        # later runner adds one line noting that the runner in this tree is not the one that ran,
        # exactly once and only then
        out = self.report_of(RUN.relative_to(ROOT))
        note = b"- the runner that ran is not byte-identical to bench/retest_runner.py in this tree\n"
        ran = json.loads((RUN / "sq1" / "manifest.json").read_text())["runner_sha256"]
        if ran != hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest():
            self.assertEqual(out.count(note), 1)
            self.assertTrue(out.startswith(REPORT.read_bytes().split(b"\n", 1)[0] + b"\n" + note))
            out = out.replace(note, b"", 1)
        else:
            self.assertNotIn(note, out)
        self.assertEqual(out, REPORT.read_bytes())
        self.assertEqual(CHAIN_REPORT.read_bytes(), REPORT.read_bytes())

    def test_a_run_whose_runner_is_another_is_noted_and_otherwise_the_same(self):
        """The run's records with its manifest naming another runner: the report is the committed one
        with one line added after its first, noting that."""
        top = Path(tempfile.mkdtemp(prefix="qwen4-irun-"))
        try:
            d = top / RUN.name
            d.mkdir()
            for x in RUN.iterdir():
                if x.name != "sq1":
                    os.symlink(x, d / x.name)
            (d / "sq1").mkdir()
            for x in (RUN / "sq1").iterdir():
                if x.name != "manifest.json":
                    os.symlink(x, d / "sq1" / x.name)
            man = json.loads((RUN / "sq1" / "manifest.json").read_text())
            man["runner_sha256"] = "0" * 64
            (d / "sq1" / "manifest.json").write_text(json.dumps(man))
            out = self.report_of(d)
            first, rest = REPORT.read_bytes().split(b"\n", 1)
            self.assertEqual(out, first + b"\n- the runner that ran is not byte-identical to bench/retest_runner.py in "
                             b"this tree\n" + rest)
            # and the runner in this tree named as the one that ran: no line added, whichever runner ran
            man["runner_sha256"] = hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()
            (d / "sq1" / "manifest.json").write_text(json.dumps(man))
            self.assertEqual(self.report_of(d), REPORT.read_bytes())
        finally:
            shutil.rmtree(top, ignore_errors=True)

    def test_the_two_parts_are_the_whole_section(self):
        self.assertTrue(results_part().startswith("\n" + RESULTS))
        self.assertEqual(registration_part() + results_part() + errata_part(), phase_i_section())
        self.assertEqual(results_part().count(RESULTS), 1)
        self.assertEqual(prereg().count(RESULTS), 1)

    def test_every_decimal_in_phase_is_results_is_one_the_report_prints_or_the_registration_states(self):
        # derived here: the square's length in hours (test_the_squares_times_are_the_runs), and the
        # 0.01 by which prediction 3's and 6's figures missed (test_the_misses_are_the_reports)
        res = joined(results_part())
        tm = square_times()
        derived = f"({tm['secs']:,} s, or {tm['hours']} h,"
        self.assertIn(derived, res)
        res = res.replace(derived, "").replace("each 0.01 above its range", "").replace(", 0.01 above the ", "")
        known = set(DECIMAL.findall(report())) | set(DECIMAL.findall(registration_part()))
        self.assertEqual(sorted(set(DECIMAL.findall(res)) - known), [])

    def test_the_squares_times_are_the_runs(self):
        tm = square_times()
        res = joined(results_part())
        cost = re.search(r"\*\*Cost\.\*\* 3,600 requests: ([0-9.]+) h \(scenario a\) to ([0-9.]+) h \(c\) if every "
                         r"response Phase M cut runs to 2,048 tokens, and ([0-9.]+) h if none", revision_part())
        self.assertIn(f"The driver started at {tm['driver']:%H:%M} on {tm['driver']:%Y-%m-%d}, the square ran from "
                      f"{tm['start']:%H:%M:%S} to {tm['end']:%H:%M:%S} ({tm['secs']:,} s, or {tm['hours']} h, "
                      f"against the {cost.group(1)} to {cost.group(2)} h of \"Cost\" if every response Phase M cut "
                      f"at 512 tokens ran on to 2,048, and {cost.group(3)} h if none ran past 512)", res)
        self.assertEqual(tm["start"].date(), tm["end"].date())
        self.assertTrue(float(cost.group(3)) < tm["secs"] / 3600 < float(cost.group(1)))
        self.assertIn(f"the driver wrote `RUN_COMPLETE` at {tm['rc']:%H:%M:%S}.", res)
        self.assertIn(f"Run `results/{RUN.name}`, on main at ", res)
        self.assertIn(f"after the load pilot `results/pilot/{PILOT.name}` on the same commit", res)
        self.assertTrue((RUN / "i_control_check.txt").read_text(encoding="utf-8").startswith("pass "))
        self.assertIn(f"Report: `analysis/{REPORT.name}`", res)

    def test_why_the_square_was_shorter_is_the_reports(self):
        reached = re.findall(r"^- \S+: 600 counted requests, (\d+) reached 1,024 tokens, (\d+) reached 2,048,",
                             report(), re.M)
        self.assertEqual(len(reached), 6)
        a, b = [int(x) for x, _ in reached], [int(y) for _, y in reached]
        self.assertIn(f"of each arm's 600 responses, {min(a)} to {max(a)} reached 1,024 tokens and {min(b)} to "
                      f"{max(b)} reached 2,048, while \"Cost\" took every response Phase M cut at 512 tokens to run "
                      "on to 2,048", joined(results_part()))
        self.assertEqual((min(a), max(a), min(b), max(b)), (156, 168, 36, 60))
        # the reason is the responses that ran to 2,048, not those past 512: about as many passed 512
        # as Phase M cut there; "Cost" took at least the long set's 51 prompts in all six blocks to run
        # to 2,048 at the baseline and depths 1 to 3, and every arm's count is far below that
        res = joined(results_part())
        self.assertIn("The square was shorter than \"Cost\" because far fewer responses ran to 2,048 tokens than it "
                      "took:", res)
        self.assertNotIn("ran past 512 tokens than it took", res)
        self.assertLess(max(b) * 2, 51 * 6)
        self.assertIn("On the new file in Phase M, the baseline and depths 1 to 3 reached the 512-token cap at all 51 "
                      "prompts of the long set in every block", revision_part())

    def test_the_results_tables_are_the_reports_row_by_row(self):
        # membership in the report's decimals does not catch a figure moved to another row
        res = results_part()
        tab = res[res.index("**The families**"):res.index("The known negative held")]
        got = [c.split(" | ") for c in tab.splitlines() if c.startswith("| ") and not c.startswith("| family")]
        rows = report_rows()
        self.assertEqual(len(got), len(rows))
        self.assertEqual(len(rows), 34)
        for g, r in zip(got, rows):
            with self.subTest(row=r["comparison"]):
                self.assertEqual((g[2], g[3], g[4]), (r["prompts"], r["ratio"], f"{r['lo']} to {r['hi']}"))
                v = g[5].rstrip(" |")
                if r["family"] == "positive":
                    self.assertEqual((r["verdict"], v), ("faster", "faster; eligible"))
                    self.assertGreater(float(r["lo"]), 1.01)
                elif r["verdict"].startswith("not judged: "):
                    self.assertEqual(v, f"not judged: {r['prompts']} prompts, fewer than 20")
                else:
                    self.assertEqual(v, r["verdict"])
                depths = [int(x) for x in re.findall(r"-n(\d)-", r["comparison"])]
                if r["family"] == "known negative":
                    self.assertEqual(g[1], "depth 2 streamed against not streamed")
                elif r["family"] == "choice":
                    self.assertTrue(g[1].startswith(f"depth 2 against depth {depths[1]}, "), g[1])
                    self.assertTrue(g[1].endswith(r["comparison"].split(", ")[-1]))
                else:
                    self.assertTrue(g[1].startswith(f"depth {depths[0]}") or g[1].startswith(
                        f"window 1, depth {depths[0]}"), g[1])
        ptab = res[res.index("**Predictions.**"):res.index("Prediction 3 missed at")]
        got_p = re.findall(r"^\| (\d)\. .* \| (hit|miss|not scored)(?::.*)? \|$", ptab, re.M)
        want_p = re.findall(r"^- (\d)\. .*?: (hit|miss|not scored)", report(), re.M)
        self.assertEqual(got_p, want_p)
        self.assertEqual(len(want_p), 6)

    def test_the_levels_are_the_reports(self):
        lv = {}
        for r in report_rows():
            lv.setdefault(r["family"], set()).add(r["level"])
        self.assertEqual(lv, {"known negative": {"90.00"}, "positive": {"98.75"}, "choice": {"96.67"},
                              "window": {"99.38"}, "phase m verdict": {"99.00", "97.50"},
                              "phase m difference": {"98.75"}})
        self.assertIn("90 % interval for the known negative, 98.75 % for the positive control, 96.67 % for question "
                      "1, whose upper end is the registered one-sided 98.33 % bound, 99.38 % for question 2, Phase "
                      "M's 99 % and 97.50 % for question 3(a), and 98.75 % for question 3(b)",
                      joined(results_part()))
        self.assertIn("upper bound of that ratio (the upper end of the two-sided 96.67 % interval)", revision_part())

    def test_the_results_sentences_are_the_reports(self):
        res = joined(results_part())
        w = {a: by_window(a) for a in [BASE] + [arm(n) for n in DEPTHS]}
        self.assertIn("tokens a step in windows 1, 2 and 3 were " + ", ".join(
            f"{w[arm(n)][1]['tps']}, {w[arm(n)][2]['tps']} and {w[arm(n)][3]['tps']} at depth {n}" for n in (1, 2, 3))
            + f" and {w[arm(4)][1]['tps']}, {w[arm(4)][2]['tps']} and {w[arm(4)][3]['tps']} at depth 4", res)
        self.assertIn(f"against {w[BASE][1]['rate']}, {w[BASE][2]['rate']} and {w[BASE][3]['rate']} without "
                      "speculation", res)
        q = {d: q1_by_window(d) for d in ALTS}
        self.assertIn(f"depth 2 against depths 3 and 4 was {q[3][1]} and {q[4][1]} in window 1, {q[3][2]} and "
                      f"{q[4][2]} in window 2 and {q[3][3]} and {q[4][3]} in window 3, and against depth 1 "
                      f"{q[1][1]}, {q[1][2]} and {q[1][3]}", res)
        wt = dict(re.findall(r"^- weighted by tokens, (\S+ against \S+): ([0-9.]+) over", report(), re.M))
        self.assertIn("depths 1 to 4 ran at " + ", ".join(wt[f"{arm(n)} against {BASE}"] for n in (1, 2, 3))
                      + f" and {wt[f'{arm(4)} against {BASE}']} of no speculation, depth 2 at "
                      f"{wt[f'{arm(2)} against {arm(1)}']}, {wt[f'{arm(2)} against {arm(3)}']} and "
                      f"{wt[f'{arm(2)} against {arm(4)}']} of depths 1, 3 and 4, and streamed at "
                      f"{wt[f'{arm(2)} against {NOSTREAM}']} of not streamed", res)
        def pos(k, n):
            return kind(k, f"{arm(n)} against {BASE}")

        def q3(k):
            return kind(k, f"{arm(2)} against {arm(3)}, the 100 prompts")
        rise = ("closed_qa", "code", "math", "summarization")
        two = ("brainstorming", "classification", "creative_writing", "general_qa")
        three = ("information_extraction", "open_qa")
        self.assertIn("on closed questions, code, maths and summarisation the rate against no speculation rose at "
                      f"every depth from 1 to 4, from {', '.join(pos(k, 1) for k in rise[:3])} and {pos(rise[3], 1)} "
                      f"at depth 1 to {', '.join(pos(k, 4) for k in rise[:3])} and {pos(rise[3], 4)} at depth 4, and "
                      f"depth 2 over depth 3 was {', '.join(q3(k) for k in rise[:3])} and {q3(rise[3])}; on "
                      "brainstorming, classification, creative writing and general questions it was highest at depth "
                      f"2, {', '.join(pos(k, 2) for k in two[:3])} and {pos(two[3], 2)}, and depth 2 over depth 3 was "
                      f"{', '.join(q3(k) for k in two[:3])} and {q3(two[3])}; and on information extraction and open "
                      f"questions at depth 3, {pos(three[0], 3)} and {pos(three[1], 3)}, and depth 2 over depth 3 was "
                      f"{q3(three[0])} and {q3(three[1])}.", res)
        kn = row("known negative", f"{arm(2)} against {NOSTREAM}")
        self.assertIn(f"the depth-2 server's 90 % interval, {kn['lo']} to {kn['hi']}, lies within 0.99 to 1.01", res)
        long_ = described(r"^- the known negative over the long set: ([0-9.]+) \(([0-9.]+) to ([0-9.]+), 90 %\)")
        self.assertIn(f"The known negative over the long set was {long_[0]} (90 %: {long_[1]} to {long_[2]})", res)
        for n in (3, 4):
            r = row("phase m difference", f"window 1, {arm(n)} against {BASE}, this run over Phase M")
            self.assertEqual(r["verdict"], "differs from Phase M")
        self.assertIn("window 1 differs at depths 3 and 4, at 1.0019 and 1.0036 of Phase M's ratio, and no difference "
                      "is shown at depths 1 and 2, at 1.0016 and 1.0032", res)

    def test_the_misses_are_the_reports(self):
        # prediction 3: the figures outside their registered ranges are each 0.01 above the upper end
        rep = report()
        got = re.search(r"^- 3\. .*: miss \((.*)\)$", rep, re.M).group(1)
        figs = re.findall(r"(?:against \S+|the 100 prompts|the long set) ([0-9.]+)(?:,|$)", got)
        rng = re.search(r"over the baseline, depth 1 .*? over the long set", revision_part()).group(0)
        ranges = re.findall(r"([0-9.]+) to ([0-9.]+)", rng)
        self.assertEqual(len(figs), 10)
        self.assertEqual(len(ranges), 10)
        miss = [(i, x, hi) for i, (x, (lo, hi)) in enumerate(zip(figs, ranges)) if not float(lo) <= float(x) <= float(hi)]
        self.assertEqual([i for i, _, _ in miss], [0, 1, 7, 9])
        self.assertEqual({round(float(x) - float(hi), 2) for _, x, hi in miss}, {0.01})
        res = joined(results_part())
        self.assertIn("Prediction 3 missed at four of its ten figures, each 0.01 above its range: depth 1 over the "
                      f"baseline at {figs[0]} ({ranges[0][0]} to {ranges[0][1]}), depth 2 over the baseline at "
                      f"{figs[1]} ({ranges[1][0]} to {ranges[1][1]}), depth 2 over depth 1 on the long set at "
                      f"{figs[7]} ({ranges[7][0]} to {ranges[7][1]}) and depth 2 over depth 4 on the long set at "
                      f"{figs[9]} ({ranges[9][0]} to {ranges[9][1]}); the other six were in their ranges.", res)
        # prediction 6: each rounded figure 0.01 above the registered one, which is Phase M's
        p6 = re.search(r"^- 6\. .*: miss \(([0-9.]+), ([0-9.]+), ([0-9.]+), ([0-9.]+);", rep, re.M).groups()
        reg = re.search(r"On window 1, depths 1 to 4 over the baseline round to ([0-9.]+), ([0-9.]+), ([0-9.]+), "
                        r"([0-9.]+), as in Phase M", revision_part()).groups()
        self.assertEqual({round(float(a) - float(b), 2) for a, b in zip(p6, reg)}, {0.01})
        mrep = (ROOT / "analysis" / "m_report_m1_20261210_164550.md").read_text(encoding="utf-8")
        for n, r in zip(DEPTHS, reg):
            m = re.search(rf"^\| positive control \| {arm(n)} against {BASE} \| 100 \| 10 \| ([0-9.]+) \|", mrep, re.M)
            self.assertLessEqual(abs(float(m.group(1)) - float(r)), 0.005)
        self.assertIn(f"rounded to {p6[0]}, {p6[1]}, {p6[2]} and {p6[3]}, 0.01 above the {reg[0]}, {reg[1]}, "
                      f"{reg[2]} and {reg[3]} predicted from Phase M", res)

    def test_the_directions_the_results_and_the_readme_state_are_the_reports(self):
        # read here from the report, apart from the script: what each direction word asserts
        w = {n: by_window(arm(n)) for n in DEPTHS}
        for x in ("tps", "rate"):
            for k in (2, 3):
                v = [float(w[n][k][x]) / float(w[n][1][x]) for n in DEPTHS]
                self.assertTrue(all(y < 1 for y in v), (x, k, v))
                self.assertEqual(v, sorted(v, reverse=True), (x, k))
        q = {d: q1_by_window(d) for d in ALTS}
        for d in (3, 4):
            self.assertLess(float(q[d][1]), 1)
            self.assertGreater(min(float(q[d][2]), float(q[d][3])), 1)
        self.assertGreater(float(q[1][1]), max(float(q[1][2]), float(q[1][3])))
        # every one of the ten kinds in the group the texts put it in
        kinds = re.findall(r"^  - (\w+): ", report(), re.M)
        self.assertEqual(len(kinds), 10)
        for k in kinds:
            v = [float(kind(k, f"{arm(n)} against {BASE}")) for n in DEPTHS]
            q = float(kind(k, f"{arm(2)} against {arm(3)}, the 100 prompts"))
            self.assertEqual(len(set(v)), 4, k)
            if k in ("closed_qa", "code", "math", "summarization"):
                self.assertEqual(v, sorted(v), k)
                self.assertLess(q, 1, k)
            elif k in ("brainstorming", "classification", "creative_writing", "general_qa"):
                self.assertEqual(max(v), v[1], k)
                self.assertGreater(q, 1, k)
            else:
                self.assertIn(k, ("information_extraction", "open_qa"))
                self.assertEqual(max(v), v[2], k)
                self.assertLess(q, 1, k)
        # question 1: depth 2 not shown slower anywhere; over the long set its estimate above each
        for s in ("the 100 prompts", "the long set"):
            for d in ALTS:
                r = row("choice", f"{arm(2)} against {arm(d)}, {s}")
                self.assertEqual(r["verdict"], "not shown more than 2 % slower")
                self.assertGreaterEqual(float(r["hi"]), 0.98)
                if s == "the long set":
                    self.assertGreater(float(r["ratio"]), 1)
        pos = {n: float(row("positive", f"{arm(n)} against {BASE}")["ratio"]) for n in DEPTHS}
        self.assertEqual(max(pos, key=pos.get), 3)
        self.assertIn("- no alternative passes: depth 2\n", report())
        # question 2: window 2 neither shown with at least 20 prompts, window 3 not judged with fewer
        for n in DEPTHS:
            r2 = row("window", f"{arm(n)} against {BASE}, window 2 over window 1")
            r3 = row("window", f"{arm(n)} against {BASE}, window 3 over window 1")
            self.assertEqual(r2["verdict"], "neither shown")
            self.assertGreaterEqual(int(r2["prompts"]), 20)
            self.assertTrue(r3["verdict"].startswith("not judged: "))
            self.assertLess(int(r3["prompts"]), 20)
        self.assertIn("a window comparison is not judged with fewer than 20 prompts", revision_part())
        # question 3: every verdict recurs; depths 3 and 4 differ from Phase M, 1 and 2 do not
        self.assertEqual({r["verdict"] for r in report_rows() if r["family"] == "phase m verdict"}, {"recurs"})
        self.assertEqual([r["verdict"] for r in report_rows() if r["family"] == "phase m difference"],
                         ["no difference shown"] * 2 + ["differs from Phase M"] * 2)

    def test_the_17_prompts_and_the_pilots_requests_are_the_runs(self):
        tags = piece_prompts()
        self.assertEqual(len(tags), 17)
        n = 0
        for rec in sorted((RUN / "sq1").glob("*__rep*.json")):
            r = json.loads(rec.read_text(encoding="utf-8"))
            n += sum(1 for x in r["rows"] if x.get("tag") in tags)
        self.assertEqual(n, 612)
        res, text = joined(results_part()), joined(readme())
        xid = joined((ROOT / "docs" / "xid_findings.md").read_text(encoding="utf-8"))
        self.assertIn(f"The {len(tags)} prompts processed in a piece of 150 to 340 tokens were answered in all "
                      f"{n:,} of their requests.", res)
        self.assertIn(f"had no crash in 3,600 requests, {n:,} of them on those {len(tags)} prompts, and ran no arm "
                      "with the offsets.", text)
        self.assertIn(f"The {len(tags)} prompts processed in a piece of 150 to 340 tokens had {n:,} requests in "
                      "the run, all answered.", xid)
        pilot = json.loads((PILOT / "i_control.json").read_text(encoding="utf-8"))["counts"]
        self.assertEqual({len(c["crashes"]) for c in pilot.values()}, {0})
        self.assertEqual(len(pilot), 6)
        # Phase H's paragraph has the same counts, so the sentence is read with Phase I's own words
        self.assertIn(f"up to 2,048 tokens, had no crash in its load pilot ({sum(c['answered'] for c in pilot.values())} "
                      "requests) or its run (3,600 requests)", xid)
        for d in (RUN, PILOT):
            self.assertEqual((d / "kernel.log").read_text(encoding="utf-8").strip(), "-- No entries --")

    def test_the_results_fit_78_columns_but_the_tables(self):
        self.assertEqual([x for x in results_part().splitlines() if len(x) > 78 and not x.startswith("| ")], [])


class TheReadme(unittest.TestCase):
    """The README's Phase I parts: its subsection, its bullet and its row, held to the report."""

    def test_every_decimal_in_the_readmes_phase_i_parts_is_one_the_report_prints_or_the_registration_states(self):
        text = readme()
        parts = joined(" ".join((readme_i_section(text), readme_i_bullet(text), readme_i_row(text))))
        parts = parts.replace("rounded 0.01 above their ranges", "").replace(", 0.01 above Phase M's at", "")
        # and the within-prompt figures of the erratum analysis/disclosures.py prints
        known = (set(DECIMAL.findall(report())) | set(DECIMAL.findall(registration_part()))
                 | set(DECIMAL.findall(" ".join(DS.errata().values()))) | set(DECIMAL.findall(DS.lent())))
        self.assertEqual(sorted(set(DECIMAL.findall(parts)) - known), [])

    def test_the_readme_section_stops_at_the_next_subsection(self):
        t = f"x\n### M: m\n\nm\n{README_HEADING}\n\nin I\n### J: j\n\nin J\n## Next\n\nlast\n"
        self.assertEqual(readme_i_section(t), f"\n{README_HEADING}\n\nin I")
        self.assertEqual(readme_i_section(t.replace("### J: j\n\nin J\n", "")), f"\n{README_HEADING}\n\nin I")

    def test_the_readme_table_is_the_reports(self):
        sec = readme_i_section(readme())
        rows = [x for x in sec.splitlines() if re.match(r"^\| \d \|", x)]
        want = []
        for n in DEPTHS:
            cells = [f"| {n}", row("positive", f"{arm(n)} against {BASE}")["ratio"]]
            for s in ("the 100 prompts", "the long set"):
                if n == 2:
                    cells.append("not compared")
                else:
                    r = row("choice", f"{arm(2)} against {arm(n)}, {s}")
                    cells.append(f"{r['ratio']} ({r['lo']} to {r['hi']})")
            w = by_window(arm(n))
            cells.append(f"{w[1]['tps']}, {w[2]['tps']}, {w[3]['tps']}")
            want.append(" | ".join(cells) + " |")
        self.assertEqual(rows, want)
        self.assertIn("| against no speculation (98.75 %) | depth 2 against it, the 100 prompts (96.67 %) | depth 2 "
                      "against it, the long set (96.67 %) |", sec)

    def test_the_reports_readme_lines_are_in_the_section(self):
        lines = re.findall(r"^- the README says: (.*)$", report(), re.M)
        self.assertEqual(len(lines), 2)
        sec = joined(readme_i_section(readme()))
        for x in lines:
            self.assertEqual(sec.count(x), 1, x)


class TheTexts(unittest.TestCase):
    """analysis/i_results.py prints every part of the documents that states Phase I's results; each
    committed part is that text byte for byte, in its place, and no other part names Phase I."""

    @classmethod
    def setUpClass(cls):
        # analysis/i_results.py's checks stop it with SystemExit, which unittest does not catch in a class's setup: it
        # would end the whole run, every later module unrun; it is kept here and fails each test instead
        try:
            cls.t, cls.stopped = IR.texts(RUN), None
        except SystemExit as e:
            cls.t, cls.stopped = {}, str(e)

    def setUp(self):
        self.assertIsNone(self.stopped, self.stopped)

    def test_the_script_runs_and_prints_each_text(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "i_results.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=300, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        self.assertEqual(p.stdout.decode("utf-8"), "".join(f"<!-- {k} -->\n{v}\n\n" for k, v in self.t.items()))

    def test_the_results_subsection_is_the_scripts(self):
        # from its heading to Phase M's section, which follows Phase I's
        text = prereg()
        # up to the errata added after the results, which tests/test_disclosures.py holds
        mine = text[text.index("\n" + RESULTS):text.index("\n### Erratum to Phase I's results")]
        self.assertEqual(mine, "\n" + self.t["PREREGISTRATION.md, the results"] + "\n")

    def test_the_readme_section_is_the_scripts(self):
        self.assertEqual(readme_i_section(readme()), "\n" + self.t["README.md, the Phase I section"] + "\n")

    def test_every_other_readme_part_is_the_scripts_once(self):
        # whole, not inside a longer one: a paragraph stands between blank lines, a bullet ends where
        # the next bullet or a blank line starts, and a table row is its own line; so a line joined
        # before or after a part, in the same paragraph or bullet, fails here
        text = readme()
        kinds = {"paragraph": 0, "bullet": 0, "row": 0}
        for name, block in self.t.items():
            if not name.startswith("README.md, ") or name == "README.md, the Phase I section":
                continue
            with self.subTest(part=name):
                if block.startswith("| "):
                    kinds["row"] += 1
                    self.assertEqual(text.count("\n" + block + "\n"), 1)
                elif block.startswith("- "):
                    kinds["bullet"] += 1
                    self.assertEqual(len(re.findall(r"\n" + re.escape(block) + r"\n(?:- |\n)", text)), 1)
                else:
                    kinds["paragraph"] += 1
                    self.assertEqual(text.count("\n\n" + block + "\n\n"), 1)
        # the parts that list Phase I with Phase J are analysis/j_results.py's (tests/test_j_results.py)
        self.assertEqual(kinds, {"paragraph": 0, "bullet": 1, "row": 1})

    def test_each_part_stands_after_the_one_it_follows(self):
        # Phase I's bullet and row follow Phase M's, and its section follows Phase M's
        text = readme()
        m = MR.texts(M_RUN)
        self.assertEqual(text.count(m["README.md, what it found"] + "\n" + self.t["README.md, what it found"] + "\n"), 1)
        self.assertEqual(text.count(m["README.md, the row of phases"] + "\n" + self.t["README.md, the row of phases"]
                                    + "\n"), 1)
        self.assertEqual(text.count(m["README.md, the Phase M section"] + "\n\n" + self.t["README.md, the Phase I "
                                                                                          "section"] + "\n\n"), 1)

    def test_the_xid_paragraph_is_the_scripts(self):
        # a paragraph of its own, followed by a later phase's or at the end
        text = (ROOT / "docs" / "xid_findings.md").read_bytes().decode("utf-8")
        block = self.t["docs/xid_findings.md, Phase I"]
        self.assertEqual(text.count("\n\n" + block + "\n"), 1)
        self.assertTrue("\n\n" + block + "\n\n" in text or text.endswith("\n\n" + block + "\n"))
        self.assertEqual(text.count("Phase I"), block.count("Phase I"))

    def test_no_other_readme_part_names_phase_i(self):
        # what the scripts do not print cannot name Phase I, its run or its figures: a sentence added
        # outside the printed parts fails here
        text = outside(readme(), self.t)
        for marker in ("Phase I", "M and I", "[I](", "(#i-", "i1_2026", "2026-12-12", "2,048", "window 2",
                       "window 3", "long set", "streamed", "3.091"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, text)
        self.assertIsNone(PHASES_WITH_I.search(text))
        # no four-decimal figure of the report, but five that stand in the text for other phases
        figs = {x for x in DECIMAL.findall(report()) if len(x.split(".")[1]) == 4}
        self.assertEqual(sorted(x for x in figs if x in text), sorted(ELSEWHERE))

    def test_the_readme_outside_the_printed_parts_is_frozen(self):
        # an unmarked sentence added or changed anywhere outside Phase M's, Phase I's and Phase J's
        # printed parts fails here, until this digest is updated on purpose
        text = outside(readme(), self.t)
        self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), README_OUTSIDE_SHA)

    def test_the_xid_findings_name_phase_i_once_and_are_frozen_outside_it(self):
        text = outside((ROOT / "docs" / "xid_findings.md").read_bytes().decode("utf-8"), self.t)
        for marker in ("Phase I", "M and I", "[I](", "(#i-", "i1_2026", "2026-12-12", "2,048"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, text)
        self.assertIsNone(PHASES_WITH_I.search(text))
        self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), XID_OUTSIDE_SHA)

    def test_the_section_and_the_results_are_whole(self):
        # each printed part starts and ends where its neighbours do
        res = results_part()
        self.assertTrue(res.endswith("\n\n") and not res.endswith("\n\n\n"))
        self.assertIn("\n" + RESULTS + IR.DATE + "\n\n", prereg())
        sec = readme_i_section(readme())
        self.assertTrue(sec.startswith("\n" + README_HEADING + "\n"))
        after = readme()[readme().index(sec) + len(sec):]
        # Phase J's section follows Phase I's
        self.assertTrue(after.startswith("\n" + JRS.README_HEADING + "\n"))


class TheTextsRefuse(unittest.TestCase):
    """analysis/i_results.py stops, and prints nothing, when the report's figures do not fit its
    words: each direction, order and verdict word it prints is checked."""

    def refused(self, pairs: list[tuple[str, str]], why: str) -> None:
        rep = report()
        for old, new in pairs:
            self.assertEqual(rep.count(old), 1, old)
            rep = rep.replace(old, new)
        with self.assertRaises(SystemExit) as e:
            IR.texts(RUN, rep)
        self.assertIn(why, str(e.exception))

    def test_the_known_negative_failing(self):
        self.refused([("| 5.0 | within 0.99 to 1.01 |", "| 5.0 | outside 0.99 to 1.01 |")],
                     "the known negative did not hold")

    def test_a_depth_not_eligible(self):
        self.refused([("| 1.2868 | 1.2699 to 1.3040 (98.75 %)", "| 1.2868 | 1.0099 to 1.3040 (98.75 %)")],
                     "a depth not faster and eligible")

    def test_question_1_showing_depth_2_slower(self):
        self.refused([("| 50.2 | not shown more than 2 % slower |", "| 50.2 | depth 2 more than 2 % slower |")],
                     "question 1 showed depth 2 slower")

    def test_an_alternative_passing(self):
        self.refused([("(depth 3 over depth 2 0.9857); does not pass", "(depth 3 over depth 2 0.9857); passes")],
                     "question 1's outcome")

    def test_depth_2_highest_over_the_100_prompts(self):
        self.refused([("| 1.4550 | 1.3980 to 1.5142", "| 1.4350 | 1.3980 to 1.5142")], "the estimates of question 1")

    def test_window_2_shown_to_change(self):
        self.refused([("| 22.1 | neither shown |", "| 22.1 | falls |")], "window 2 shown to change")

    def test_window_3_judged(self):
        self.refused([("| 7.0 | not judged: 8 prompts kept (0 left out, 92 short of 4 blocks or of the pairs it needs) |",
                       "| 7.0 | neither shown |")], "window 3 judged at depth 1")

    def test_a_phase_m_verdict_not_recurring(self):
        self.refused([("| 0.8845 | 0.8610 to 0.9085 (97.50 %) | 99.3 | recurs |",
                       "| 0.8845 | 0.8610 to 0.9085 (97.50 %) | 99.3 | does not recur |")],
                     "a Phase M verdict does not recur")

    def test_depth_1_differing_from_phase_m(self):
        self.refused([("| 15.9 | no difference shown |", "| 15.9 | differs from Phase M |")],
                     "the differences from Phase M")

    def test_tokens_a_step_not_falling_more_at_a_deeper_depth(self):
        self.refused([("tokens a step 2.399;", "tokens a step 2.699;")], "tps in window 2 did not fall more")

    def test_a_rate_not_falling_after_window_1(self):
        self.refused([("window 3 36 requests, median 156.4 tok/s", "window 3 36 requests, median 186.4 tok/s")],
                     "rate in window 3 did not fall more")

    def test_depth_3_not_losing_ground_after_window_1(self):
        self.refused([("window 2 1.0400 over 126", "window 2 0.9400 over 126")], "depth 3 by window")

    def test_depth_1_gaining_ground_after_window_1(self):
        self.refused([("window 2 1.0598 over 150", "window 2 1.1598 over 150")], "depth 1 by window")

    def test_a_kind_highest_at_depth_4_without_rising(self):
        self.refused([("against baseline-pr33778-mtp1207 1.5510;", "against baseline-pr33778-mtp1207 1.4510;")],
                     "closed_qa is highest at depth 4 without rising at every depth")

    def test_a_chat_kind_not_highest_at_depth_2(self):
        self.refused([("against baseline-pr33778-mtp1207 1.2445;", "against baseline-pr33778-mtp1207 1.2945;")],
                     "brainstorming: the depth it is highest at and depth 2 over depth 3 disagree")

    def test_a_prediction_scored_otherwise(self):
        self.refused([("so no alternative passes and the depth stays at 2: hit (",
                       "so no alternative passes and the depth stays at 2: miss (")], "the predictions scored")

    def test_prediction_3_missed_by_more_than_0_01(self):
        self.refused([("| 51 | 6 | 1.0872 | 1.0661 to 1.1087", "| 51 | 6 | 1.0972 | 1.0661 to 1.1087"),
                      ("against spec-mtpe-n1-pr33778-mtp1207, the long set 1.09,",
                       "against spec-mtpe-n1-pr33778-mtp1207, the long set 1.10,")],
                     "prediction 3 missed other than by 0.01")

    def test_prediction_3_quoting_another_figure(self):
        self.refused([("against spec-mtpe-n1-pr33778-mtp1207, the long set 1.09,",
                       "against spec-mtpe-n1-pr33778-mtp1207, the long set 1.08,")],
                     "prediction 3's figures are not the families'")

    def test_prediction_6_with_no_difference_shown(self):
        self.refused([("recurs, no difference shown, no difference shown, differs from Phase M, differs from Phase M)",
                       "recurs, no difference shown, no difference shown, no difference shown, differs from Phase M)")],
                     "prediction 6")

    def test_the_decision_on_the_old_file(self):
        self.refused([("- later phases: the #33778 build, the new file at depth 2;",
                       "- later phases: the #33778 build, the old file at depth 2;")], "the decision")

    def test_a_crash(self):
        self.refused([("- spec-mtpe-n3-pr33778-mtp1207 against baseline-pr33778-mtp1207: 0 own crashes",
                       "- spec-mtpe-n3-pr33778-mtp1207 against baseline-pr33778-mtp1207: 1 own crashes")],
                     "an arm crashed")

    def test_a_note_on_the_run(self):
        self.refused([("requests counted\n\n## Requests", "requests counted\n- a note\n\n## Requests")],
                     "the report notes something about the run")

    def test_a_late_window_end_at_an_mtp_depth(self):
        self.refused([("past the window's last token: window 1 0 of 330, window 2 0 of 162",
                       "past the window's last token: window 1 2 of 330, window 2 0 of 162")],
                     "the window ends placed late")

    def test_mtp_drawing_no_more_power(self):
        self.refused([("- baseline-pr33778-mtp1207, decode windows: SM 1921 MHz, 352 W",
                       "- baseline-pr33778-mtp1207, decode windows: SM 1921 MHz, 362 W")], "MTP drew no more power")

    def test_the_two_depth_2_arms_texts_differing(self):
        self.refused([("identical text in 600 of 600 request pairs", "identical text in 599 of 600 request pairs")],
                     "the two depth-2 arms' texts differ")

    def test_far_fewer_not_far_fewer(self):
        # as many responses ran to 2,048 at one arm as "Cost" took at least: "far fewer" does not hold
        self.refused([("162 reached 1,024 tokens, 60 reached 2,048,", "162 reached 1,024 tokens, 160 reached 2,048,"),
                      ("window 3 60 requests,", "window 3 160 requests,")],
                     "the responses that ran to 2,048 tokens are not far fewer")

    def test_a_square_longer_than_cost(self):
        real = IR.run_facts
        with mock.patch.object(IR, "run_facts", lambda run: {**real(run), "secs": 40000}):
            with self.assertRaises(SystemExit) as e:
                IR.texts(RUN)
        self.assertIn("the square's length against", str(e.exception))

    def test_a_wrapped_line_that_reads_as_a_list(self):
        with self.assertRaises(SystemExit) as e:
            IR.para("x " * 39 + "2. y")
        self.assertIn("a wrapped line reads as Markdown", str(e.exception))
        self.assertEqual(IR.para("x " * 39 + "#33778 y").split("\n")[1], "#33778 y")


if __name__ == "__main__":
    unittest.main()
