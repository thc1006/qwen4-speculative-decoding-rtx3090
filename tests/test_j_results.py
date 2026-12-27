"""Phase J's results (`### Phase J results, ` in PREREGISTRATION.md), the README's
Phase J parts and docs/xid_findings.md's Phase J paragraph.

They are held to the run's committed report,
analysis/j_report_j1_20261213_055404.md, which analysis/j_report.py must
reproduce byte for byte (with a note added in a tree without the prompt files,
which are not committed): every decimal in them is one the report prints or the
registration states, one of Phase G's or Phase M's reports that the text names,
or one these tests derive from the run's files; the tables are the report's row
by row; and each sentence that carries a figure, a direction or a verdict is
built here from the report. analysis/j_results.py prints every one of those
texts, and each committed text is its output byte for byte, paragraph
boundaries included; the script stops, printing nothing, when the report's
figures do not fit a sentence's words, and each such check has a test here.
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
import i_results as IR  # noqa: E402
import j_report as JR  # noqa: E402
import j_results as JRS  # noqa: E402
import k_results as KRS  # noqa: E402
import summary as SUM  # noqa: E402
import m_results as MR  # noqa: E402
import n_results as NRS  # noqa: E402
import p_results as PRS  # noqa: E402
import q_results as QR  # noqa: E402
import r_results as RRS  # noqa: E402

RESULTS = "### Phase J results, "
RUN = ROOT / "results" / "j1_20261213_055404"
PILOT = ROOT / "results" / "pilot" / "jload_20261213_045949"
REPORT = ROOT / "analysis" / "j_report_j1_20261213_055404.md"
CHAIN_REPORT = ROOT / "results" / "chain_j_20261213" / "chain_j1_20261213_055334" / "j_report.md"
I_RUN = ROOT / "results" / "i1_20261212_075103"
K_RUN = ROOT / "results" / "k1_20261214_155230"
M_RUN = ROOT / "results" / "m1_20261210_164550"
G_REPORT = ROOT / "analysis" / "g_report_g1_20261208_110258.md"
M_REPORT = ROOT / "analysis" / "m_report_m1_20261210_164550.md"
MANIFEST = ROOT / "bench" / "g_prompts_manifest_114688.json"
README_HEADING = "### J: the old file at depth 1 against the new file at long context"
README_ANCHOR = "(#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
NOTE = ("\n\n## Notes\n\n- bench/g_build/prompts_114688 is not in this tree: the prompt files were not compared with "
        "the manifest's sha256\n")
# a list of phases that ends with J: "Phases G, H, M, I and J", "Phases G and J"
PHASES_WITH_J = re.compile(r"\b[Pp]hases? (?:[A-Z]\w*(?:, | and | to ))+J\b")
# four-decimal figures of Phase J's report that the README states for other phases
ELSEWHERE = ("0.9996", "1.3536")
# sha256 of the README and of docs/xid_findings.md with the printed parts taken out (`outside`): the
# same text tests/test_i_results.py freezes
# and with the README's section on continuous integration
# and with the README's What to run section, taken out as a printed part, and the sentences corrected
# outside the printed parts
README_OUTSIDE_SHA = "c260c5fdc3eda73b4a05cbb88d1ecddebcaab7f290ba8cfed935aa035e88aa30"
XID_OUTSIDE_SHA = "ccf4f995df48bb54f4aae58ef3f75d1a5a41d17ecbb6a5e7b4acc800dd785ce2"
BASE, O1, NOSTREAM = JR.BASE, JR.O1, JR.NOSTREAM
N1, N2, N3 = JR.NEW[1], JR.NEW[2], JR.NEW[3]
LEVELS = ("65,536", "113,664")


def prereg() -> str:
    # bytes decoded, not read_text: universal newlines would read a CRLF line as LF
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def phase_j_section() -> str:
    m = re.search(r"^## Phase J:.*?(?=^## |\Z)", prereg(), re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase J:` section"
    # up to Phase K's heading: the one blank line before it separates the sections and is not Phase J's
    s = m.group(0)
    return s[:-1] if m.end() < len(prereg()) and s.endswith("\n\n") else s


def registration_part() -> str:
    """Phase J's section before its results, its addenda included."""
    s = phase_j_section()
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def errata_part() -> str:
    """The errata added after the results (analysis/disclosures.py prints them; tests/test_disclosures.py
    holds them to it)."""
    s = phase_j_section()
    e = s.find("\n### Erratum")
    return "" if e < 0 else s[e + 0:]


def results_part() -> str:
    """From the results' heading to the section's end, or to the errata added after the results."""
    s = phase_j_section()
    i = s.find("\n" + RESULTS)
    if i < 0:
        return ""
    # the section's last blank line separates it from the next; before the errata it is theirs
    e = s.find("\n### Erratum", i)
    return s[i:] if e < 0 else s[i:e]


def joined(text: str) -> str:
    return " ".join(text.split())


def h_more_readme() -> str:
    """The README paragraph analysis/h_more.py prints, as its committed description holds it
    (tests/test_h_predictions.py holds the two together)."""
    text = (ROOT / "analysis" / "h_more_h1_20261209_021336.md").read_text(encoding="utf-8")
    return text.split("## Text for README.md, Phase H section")[1].strip("\n")


def outside(text: str) -> str:
    """`text` with every part analysis/i_results.py, analysis/m_results.py, analysis/j_results.py and
    analysis/k_results.py print taken out."""
    for block in (list(IR.texts(I_RUN).values()) + list(MR.texts(M_RUN).values())
                  + list(JRS.texts(RUN).values()) + list(KRS.texts(K_RUN).values())
                  + list(NRS.texts(ROOT / "results" / "n1_20261216_103002").values())
                  + list(PRS.printed(ROOT / "results" / "p1_20261218_092059").values()) + list(DS.texts().values())
                  + list(QR.texts(ROOT / "results" / "q1_20261224_162816").values())
                  + list(SUM.texts().values()) + list(RRS.texts().values()) + [h_more_readme()]):
        text = text.replace("\n" + block + "\n", "\n\n")
    return text


def report() -> str:
    return REPORT.read_text(encoding="utf-8")


RUNNER_NOTE = "- the runner that ran is not byte-identical to bench/retest_runner.py in this tree\n"


def as_the_runs_runner(text: str) -> str:
    """The report as the runner that ran gives it. When the runner in this tree is another (Phase K's
    harness changed it after this run), the report notes that once among its notes, and the note is
    taken out here; with the same runner it must give no such note."""
    ran = json.loads((RUN / "sq1" / "manifest.json").read_text())["runner_sha256"]
    if ran == hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest():
        assert RUNNER_NOTE not in text, "the report notes another runner than the one that ran"
        return text
    assert text.count(RUNNER_NOTE) == 1, "the report does not note the runner in this tree once"
    alone = "\n## Notes\n\n" + RUNNER_NOTE
    return text[:-len(alone)] if text.endswith(alone) else text.replace(RUNNER_NOTE, "", 1)


def readme() -> str:
    return (ROOT / "README.md").read_bytes().decode("utf-8")


def readme_j_section(text: str) -> str:
    """The README's Phase J subsection: from its heading to the next heading of level 2 or 3."""
    start = text.index("\n" + README_HEADING)
    ends = [i for i in (text.find("\n## ", start + 1), text.find("\n### ", start + 1)) if i > 0]
    return text[start:min(ends)]


def readme_j_bullet(text: str) -> str:
    """The bullet of "What it found" that links Phase J's subsection."""
    found = text[text.index("\n## What it found"):text.index("\n## Phases")]
    got = [b for b in found.split("\n- ") if README_ANCHOR in b and b.startswith("**At 65,536")]
    assert len(got) == 1, got
    return got[0]


def readme_j_row(text: str) -> str:
    got = [x for x in text.splitlines() if x.startswith(f"| [J]{README_ANCHOR} |")]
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


def report_rows() -> list[dict]:
    """The report's families table, row by row, read here and not by the script."""
    rep = report()
    fam = rep[rep.index("## Families"):rep.index("## Crash rule")]
    rows = []
    for r in fam.splitlines():
        c = r.split(" | ")
        if r.startswith("| ") and len(c) == 6 and c[3] != "estimate" and not c[3].startswith("-"):
            rows.append({"family": c[0][2:], "comparison": c[1], "level": c[2], "ratio": c[3],
                         "lo": DECIMAL.findall(c[4])[0], "hi": DECIMAL.findall(c[4])[1],
                         "pct": re.search(r"\(([0-9.]+) %\)", c[4]).group(1), "verdict": c[5].rstrip(" |")})
    return rows


def row(family: str, comparison: str, level: str) -> dict:
    got = [r for r in report_rows() if (r["family"], r["comparison"], r["level"]) == (family, comparison, level)]
    assert len(got) == 1, (family, comparison, level)
    return got[0]


def described(pattern: str) -> tuple:
    m = re.search(pattern, report(), re.M)
    assert m, pattern
    return m.groups()


def g_depth2() -> dict:
    rep = G_REPORT.read_text(encoding="utf-8")
    return dict(re.findall(r"^\| decision \| spec-mtpe-n2 \| ([0-9,]+) \| \d+ \| \d+ \| ([0-9.]+) \|", rep, re.M))


def m_figures() -> set:
    """Phase M's figures the texts quote: the new head at depth 1 and the new file at depth 2 against no
    speculation, from its report's families table."""
    rep = M_REPORT.read_text(encoding="utf-8")
    head = re.search(r"^\| head \| depth 1 \| 100 \| 10 \| ([0-9.]+) \|", rep, re.M).group(1)
    pos2 = re.search(rf"^\| positive control \| {N2} against {BASE} \| 100 \| 10 \| ([0-9.]+) \|", rep, re.M).group(1)
    return {head, pos2}


def piece_tags() -> dict:
    """{tag: partial pieces} of the run's prompts processed in part as 150 to 340 tokens at once, from
    the manifest, with thinking on, at the two levels the run sent."""
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    src = json.loads((ROOT / "bench" / "g_sources.json").read_text(encoding="utf-8"))
    books = [d["id"] for d in src["documents"] if d["kind"] == "book"]
    code = [d["id"] for d in src["documents"] if d["kind"] == "code"]
    short = {**{b: f"b{i + 1}" for i, b in enumerate(books)}, **{c: f"c{i + 1}" for i, c in enumerate(code)}}
    out = {}
    for p in man["prompts"]:
        if p["length"] in (65536, 113664):
            got = [x for x in p["partial_ubatches"]["on"][1:-1] if 150 <= x <= 340]
            if got:
                out[f"g_{short[p['doc']]}_{p['length']}"] = got
    return out


def history(*commits: str) -> bool:
    """Whether git can read every one of these commits in this tree."""
    return all(subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{c}^{{commit}}"],
                              capture_output=True).returncode == 0 for c in commits)


def whole_n2() -> dict:
    """The new file at depth 2 against no speculation over whole responses at the two levels, Phase G's
    estimand, as analysis/j_report.py's first sensitivity reading computes it and does not print."""
    data = JR.load(RUN)
    tab = JR.table(data["attempts"])
    d = JR.Data(tab, JR.left_out(tab), 113664, JR.k_of(tab, (65536, 113664)))
    return {f"{c['level']:,}": JR.ratio(c["est"]["m"]) for c in JR.comparisons(d, whole=True)
            if c["family"] == "positive" and c["arm"] == N2}


def p3_figures() -> list[tuple]:
    got = re.search(r"^- 3\. .*: miss \((.*)\)$", report(), re.M).group(1)
    return re.findall(r"(\S+) over (\S+) at ([0-9,]+) ([0-9.]+)", got)


def p3_ranges() -> list[tuple]:
    reg = joined(registration_part())
    rng = re.search(r"over no speculation, the old file at depth 1 .*? the new file at depth 1 over the old \S+ to "
                    r"\S+ and \S+ to \S+\.", reg).group(0)
    return re.findall(r"(\d+\.\d+) to (\d+\.\d+)", rng)


class TheResults(unittest.TestCase):
    """Phase J's results in PREREGISTRATION.md, held to the run's committed report."""

    def report_in_process(self, pdir: Path | None = None) -> str:
        """The report read here, with the prompt directory `pdir` when given, and with the pilot's commit
        taken as an ancestor of the run's whose tree differs in PREREGISTRATION.md alone: what git shows
        in a clone (test_the_pilots_commit_is_an_ancestor_of_the_runs), and cannot in a tree without
        history, such as a mirror of the tracked files."""
        with contextlib.ExitStack() as st_:
            if pdir is not None:
                st_.enter_context(mock.patch.object(JR, "prompt_dir", lambda ctx: pdir))
            st_.enter_context(mock.patch.object(JR.G, "pilot_commit_problems", lambda pilot, head, repo=None: []))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = JR.reading(RUN, JR.load(RUN))
        self.assertEqual(rc, 0)
        return out.getvalue()

    def test_the_pilots_commit_is_an_ancestor_of_the_runs(self):
        # in a clone that holds both commits; a tree without them (a mirror, a shallow clone) cannot say
        ctl = (RUN / "j_control_check.txt").read_text(encoding="utf-8").split()
        pilot, head = ctl[4], ctl[7]
        if not history(pilot, head):
            self.skipTest("this tree holds no git history of the pilot's and the run's commits")
        self.assertEqual(JR.G.pilot_commit_problems(pilot, head, ROOT), [])

    def test_the_committed_report_is_the_scripts(self):
        # bytes on both sides, and the chain's copy, written as the run ended, is the same file; in a
        # tree without the prompt files, which are not committed, the report adds one note at its end,
        # exactly once and only then; in a tree without the two commits' history the pilot's ancestry is
        # read from docs/pilot_ancestry.json (analysis/g_report.py), so the report is the committed one there
        # too
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "j_report.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=600, env=ENV)
        want = REPORT.read_bytes()
        if not JR.prompt_dir("114688").is_dir():
            want = want[:-1] + NOTE.encode("utf-8")
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        self.assertEqual(as_the_runs_runner(p.stdout.decode("utf-8")).encode("utf-8"), want)
        self.assertEqual(as_the_runs_runner(self.report_in_process()).encode("utf-8"), want)
        self.assertEqual(CHAIN_REPORT.read_bytes(), REPORT.read_bytes())

    def test_the_report_with_and_without_the_prompt_files(self):
        # with a prompt directory that holds nothing to compare, the committed report; without one, the
        # committed report and the note, whichever tree this is
        with tempfile.TemporaryDirectory(prefix="qwen4-jres-") as d:
            self.assertEqual(as_the_runs_runner(self.report_in_process(Path(d))), report())
            out = as_the_runs_runner(self.report_in_process(Path(d) / "prompts_114688"))
        self.assertEqual(out, report()[:-1] + NOTE)
        self.assertEqual(out.count("## Notes"), 1)

    def test_the_two_parts_are_the_whole_section(self):
        self.assertTrue(results_part().startswith("\n" + RESULTS))
        self.assertEqual(registration_part() + results_part() + errata_part(), phase_j_section())
        self.assertEqual(results_part().count(RESULTS), 1)
        self.assertEqual(prereg().count(RESULTS), 1)

    def test_the_driver_reads_the_section_with_its_results_as_before(self):
        # bench/run_d.sh and analysis/j_report.py read the whole section, the results included: each form
        # once, no form name, no limit in seconds, and prediction 3's and 5's ranges once
        r = JR.registered(prereg())
        self.assertEqual(r["problems"], [])
        self.assertEqual((r["ctx"], r["limits"]), ("114688", {65536: 180, 113664: 300}))
        self.assertEqual(len(JR.registered_ranges()), 15)
        res = joined(results_part())
        self.assertIsNone(JR.GUARD.search(res))
        for name in JR.FORMS:
            self.assertNotIn(name, res)

    def test_every_decimal_in_phase_js_results_is_one_the_report_prints_or_the_registration_states(self):
        # derived here: the square's length in hours (test_the_squares_times_are_the_runs); Phase G's
        # depth 2 at the two levels is its report's
        res = joined(results_part())
        tm = square_times()
        derived = f"({tm['secs']:,} s, or {tm['hours']} h,"
        self.assertIn(derived, res)
        res = res.replace(derived, "")
        known = (set(DECIMAL.findall(report())) | set(DECIMAL.findall(registration_part()))
                 | set(g_depth2().values()) | m_figures() | set(whole_n2().values())
                 | set(DECIMAL.findall(" ".join(DS.errata().values()))) | set(DECIMAL.findall(DS.lent())))
        self.assertEqual(sorted(set(DECIMAL.findall(res)) - known), [])

    def test_the_squares_times_are_the_runs(self):
        tm = square_times()
        res = joined(results_part())
        cost = re.search(r"and 576 requests in ([0-9.]+) h before the pilot, crashes and retries",
                         joined(registration_part()))
        self.assertIn(f"The driver started at {tm['driver']:%H:%M} on {tm['driver']:%Y-%m-%d}, the square ran from "
                      f"{tm['start']:%H:%M:%S} to {tm['end']:%H:%M:%S} ({tm['secs']:,} s, or {tm['hours']} h, "
                      f"against the {cost.group(1)} h of \"Cost\" before the pilot, crashes and retries)", res)
        self.assertEqual(tm["start"].date(), tm["end"].date())
        self.assertIn(f"the driver wrote `RUN_COMPLETE` at {tm['rc']:%H:%M:%S}.", res)
        self.assertIn(f"Run `results/{RUN.name}`, on main at ", res)
        ctl = (RUN / "j_control_check.txt").read_text(encoding="utf-8").split()
        self.assertEqual((ctl[0], Path(ctl[1]).name), ("pass", PILOT.name))
        self.assertIn(f"after the load pilot `results/pilot/{PILOT.name}` on {ctl[4][:7]}, an ancestor", res)
        self.assertIn(f"Run `results/{RUN.name}`, on main at {ctl[7][:7]},", res)
        self.assertIn(f"Report: `analysis/{REPORT.name}`", res)

    def test_the_pilot_is_its_record(self):
        pc = json.loads((PILOT / "j_control.json").read_text(encoding="utf-8"))
        counts = pc["counts"]
        peaks = sorted(c["peak_mib"] for a, c in counts.items() if a != BASE)
        longest = {lv: max(max(v[lv]) for v in pc["pp"].values()) for lv in ("65536", "113664")}
        self.assertEqual((pc["verdict"], pc["ctx"], len(counts)), ("pass", "114688", 6))
        self.assertIn(f"The load pilot ran at a context of 114,688 tokens and passed every check: the arms peaked at "
                      f"{counts[BASE]['peak_mib']:,} MiB without speculation and {peaks[0]:,} to {peaks[-1]:,} MiB "
                      f"with MTP, against the 23,611 MiB allowed, and none of its "
                      f"{sum(c['answered'] for c in counts.values())} requests crashed. Its longest prompt took "
                      f"{longest['65536']:.0f} s at 65,536 tokens and {longest['113664']:.0f} s at 113,664",
                      joined(results_part()))
        self.assertIn("against the 23,611 MiB allowed", joined(registration_part()))
        self.assertEqual((counts[BASE]["peak_mib"], peaks[0], peaks[-1]), (22183, 23401, 23405))

    def test_the_results_tables_are_the_reports_row_by_row(self):
        # membership in the report's decimals does not catch a figure moved to another row
        res = results_part()
        tab = res[res.index("**The families**"):res.index("The known negative held")]
        got = [c.split(" | ") for c in tab.splitlines() if c.startswith("| ") and not c.startswith("| family")]
        rows = report_rows()
        self.assertEqual(len(got), len(rows))
        self.assertEqual(len(rows), 13)
        names = {BASE: "no speculation", O1: "the old file at depth 1", N1: "the new file at depth 1",
                 N2: "the new file at depth 2", N3: "the new file at depth 3"}
        for g, r in zip(got, rows):
            with self.subTest(row=(r["comparison"], r["level"])):
                self.assertEqual((g[2], g[3], g[4], g[5].rstrip(" |")),
                                 (r["level"], r["ratio"], f"{r['lo']} to {r['hi']}", r["verdict"]))
                a, b = r["comparison"].split(" against ")
                if r["family"] == "known negative":
                    self.assertEqual(g[1], "the new file at depth 2, streamed against not streamed")
                    self.assertEqual((a, b), (N2, NOSTREAM))
                elif r["family"] == "question 2":
                    self.assertEqual(g[1], "the new file at depth 1 against the old file at depth 1")
                else:
                    self.assertEqual(g[1], f"{names[a]} against {names[b]}")
        ptab = res[res.index("**Predictions.**"):res.index("Prediction 3 missed at")]
        got_p = re.findall(r"^\| (\d)\. .* \| (hit|miss|not scored)(?::.*)? \|$", ptab, re.M)
        want_p = re.findall(r"^- (\d)\. .*?: (hit|miss|not scored)", report(), re.M)
        self.assertEqual(got_p, want_p)
        self.assertEqual(len(want_p), 5)
        self.assertIn("| miss: " + "; ".join(", ".join(x for *_, x in p3_figures()[2 * i:2 * i + 2])
                                              for i in range(7)) + " |", ptab)

    def test_the_levels_are_the_reports(self):
        lv = {}
        for r in report_rows():
            lv.setdefault(r["family"], set()).add(r["pct"])
        self.assertEqual(lv, {"known negative": {"90.00"}, "positive": {"99.17"}, "question 1": {"95.00"},
                              "question 2": {"97.50"}})
        self.assertIn("90 % interval for the known negative, 99.17 % for the positive control, 95 % for question 1, "
                      "whose upper end is the registered one-sided 97.5 % bound, and 97.50 % for question 2",
                      joined(results_part()))
        reg = joined(registration_part())
        self.assertIn("one-sided 97.5 % upper bound of that ratio (the upper end of the two-sided 95 % interval)", reg)
        self.assertIn("over the window, 99.17 % (Bonferroni over the six)", reg)
        self.assertIn("97.5 % (Bonferroni over the two levels)", reg)

    def test_the_results_sentences_are_the_reports(self):
        res = joined(results_part())
        q1 = {(b, lv): row("question 1", f"{O1} against {b}", lv) for b in (N2, N3) for lv in LEVELS}
        self.assertIn(f"The old file at depth 1 was shown more than 2 % slower than the new file at depth 2, at "
                      f"{q1[(N2, LEVELS[0])]['ratio']} and {q1[(N2, LEVELS[1])]['ratio']} at 65,536 and 113,664 "
                      f"tokens, and than the new file at depth 3, at {q1[(N3, LEVELS[0])]['ratio']} and "
                      f"{q1[(N3, LEVELS[1])]['ratio']}: the upper ends of its intervals, {q1[(N2, LEVELS[0])]['hi']} "
                      f"and {q1[(N2, LEVELS[1])]['hi']} against depth 2 and {q1[(N3, LEVELS[0])]['hi']} and "
                      f"{q1[(N3, LEVELS[1])]['hi']} against depth 3, each lie below 0.98.", res)
        q2 = {lv: row("question 2", f"{N1} against {O1}", lv) for lv in LEVELS}
        self.assertIn(f"{q2[LEVELS[0]]['ratio']} (97.50 %: {q2[LEVELS[0]]['lo']} to {q2[LEVELS[0]]['hi']}) at 65,536 "
                      f"and {q2[LEVELS[1]]['ratio']} ({q2[LEVELS[1]]['lo']} to {q2[LEVELS[1]]['hi']}) at 113,664", res)
        kn = row("known negative", f"{N2} against {NOSTREAM}", "16 cells")
        self.assertIn(f"the new file's depth-2 server ran at {kn['ratio']}, its 90 % interval, {kn['lo']} to "
                      f"{kn['hi']}, within 0.99 to 1.01", res)
        vs_g = dict(((a, lv), x) for a, lv, x in re.findall(
            r"^- (\S+) at ([0-9,]+) over Phase G's \S+, whole responses: ([0-9.]+)$", report(), re.M))
        self.assertIn(f"the baseline ran at {vs_g[(BASE, LEVELS[0])]} and {vs_g[(BASE, LEVELS[1])]} and the old file "
                      f"at depth 1 at {vs_g[(O1, LEVELS[0])]} and {vs_g[(O1, LEVELS[1])]} over whole responses", res)
        n1 = dict(re.findall(r"^- the new file at depth 1 against no speculation at ([0-9,]+): ([0-9.]+) \(",
                             report(), re.M))
        self.assertIn(f"the new file at depth 1 ran at {n1[LEVELS[0]]} and {n1[LEVELS[1]]} at 65,536 and 113,664",
                      res)
        acc = dict(((a, lv), v) for a, lv, v in re.findall(r"^- (\S+) at ([0-9,]+): ([0-9., ]+)$", report(), re.M)
                   if a in (O1, N1, N2, N3))

        def ls(v):
            x = v.split(", ")
            return x[0] if len(x) == 1 else ", ".join(x[:-1]) + " and " + x[-1]
        self.assertIn(f"for the old file at depth 1, {acc[(O1, LEVELS[0])]} and {acc[(O1, LEVELS[1])]}; for the new "
                      f"file at depth 1, {acc[(N1, LEVELS[0])]} and {acc[(N1, LEVELS[1])]}; for the new file at "
                      f"depth 2, positions 1 and 2, {ls(acc[(N2, LEVELS[0])])}, and {ls(acc[(N2, LEVELS[1])])}; for "
                      f"the new file at depth 3, positions 1 to 3, {ls(acc[(N3, LEVELS[0])])}, and "
                      f"{ls(acc[(N3, LEVELS[1])])}.", res)
        tps = dict((a, (x, y)) for a, x, y in re.findall(r"^- (\S+): 65,536: ([0-9.]+); 113,664: ([0-9.]+)$",
                                                         report()[report().index("### Tokens a step"):], re.M))
        self.assertIn(f"Tokens a step at the two levels were {tps[O1][0]} and {tps[O1][1]} for the old file at depth "
                      f"1, {tps[N1][0]} and {tps[N1][1]} for the new file at depth 1, {tps[N2][0]} and {tps[N2][1]} "
                      f"for the new file at depth 2 and {tps[N3][0]} and {tps[N3][1]} for the new file at depth 3.",
                      res)
        sec = report()[report().index("### Prompt processing time"):report().index("### Tokens a step")]
        pp = dict((a, (x, y)) for a, x, y in re.findall(r"^- (\S+): 65,536: ([0-9.]+); 113,664: ([0-9.]+)$", sec,
                                                        re.M))
        mtp = [a for a in pp if a != BASE]
        self.assertEqual(len(mtp), 5)
        self.assertIn(f"A prompt took {pp[BASE][0]} and {pp[BASE][1]} s on average without speculation at 65,536 and "
                      f"113,664 tokens, and {min(pp[a][0] for a in mtp)} and {min(pp[a][1] for a in mtp)} to "
                      f"{max(pp[a][1] for a in mtp)} s with MTP.", res)
        self.assertEqual({pp[a][0] for a in mtp}, {"19.3"})
        power = re.findall(r"^- (\S+) at ([0-9,]+): SM (\d+) MHz, (\d+) W, power cap in (\d+) of (\d+) samples$",
                           report(), re.M)
        self.assertEqual(len(power), 12)
        base_w = sorted(int(w) for a, _, _, w, _, _ in power if a == BASE)
        mtp_w = [int(w) for a, _, _, w, _, _ in power if a != BASE]
        self.assertIn(f"at {base_w[0]} and {base_w[1]} W without speculation and {min(mtp_w)} to {max(mtp_w)} W with "
                      f"MTP, the power cap reached in {min(int(x[4]) for x in power)} to {max(int(x[4]) for x in power)} "
                      f"of the {min(int(x[5]) for x in power)} to {max(int(x[5]) for x in power)} samples of an arm at "
                      "a level.", res)

    def test_the_misses_are_the_reports(self):
        # prediction 3: the figures outside their registered ranges, each on the side of the new file at
        # depths 2 and 3
        figs, ranges = p3_figures(), p3_ranges()
        self.assertEqual((len(figs), len(ranges)), (14, 14))
        miss = [(i, f, r) for i, (f, r) in enumerate(zip(figs, ranges)) if not float(r[0]) <= float(f[3]) <= float(r[1])]
        self.assertEqual([i for i, _, _ in miss], [5, 6, 7, 9, 10, 11])
        for _, (a, b, _, x), (lo, hi) in miss:
            if b == BASE:
                self.assertIn(a, (N2, N3))
                self.assertGreater(float(x), float(hi))
            else:
                self.assertEqual((a, b in (N2, N3)), (O1, True))
                self.assertLess(float(x), float(lo))
        res = joined(results_part())
        self.assertIn(f"Prediction 3 missed at six of its fourteen figures: the new file at depth 2 over no speculation "
                      f"at 113,664 at {figs[5][3]} ({ranges[5][0]} to {ranges[5][1]}), the new file at depth 3 over no "
                      f"speculation at 65,536 at {figs[6][3]} ({ranges[6][0]} to {ranges[6][1]}), the new file at "
                      f"depth 3 over no speculation at 113,664 at {figs[7][3]} ({ranges[7][0]} to {ranges[7][1]}), the "
                      f"old file at depth 1 over the new at depth 2 at 113,664 at {figs[9][3]} ({ranges[9][0]} to "
                      f"{ranges[9][1]}), the old file at depth 1 over the new at depth 3 at 65,536 at {figs[10][3]} "
                      f"({ranges[10][0]} to {ranges[10][1]}) and the old file at depth 1 over the new at depth 3 at "
                      f"113,664 at {figs[11][3]} ({ranges[11][0]} to {ranges[11][1]}); the other eight were in their "
                      "ranges.", res)
        self.assertIn("Each miss lies on the same side: the new file at depths 2 and 3 ran faster against no "
                      "speculation, and the old file at depth 1 slower against them, than the five scenarios gave.", res)
        # Phase G's depth 2 and the new file's here, each over whole responses, Phase G's estimand: both
        # fell from 65,536 to 113,664
        g, w = g_depth2(), whole_n2()
        self.assertGreater(float(g["65,536"]), float(g["113,664"]))
        self.assertGreater(float(w["65,536"]), float(w["113,664"]))
        self.assertEqual(w, {"65,536": "1.4497", "113,664": "1.4487"})
        self.assertIn(f"There, over whole responses, depth 2 fell from {g['65,536']} at 65,536 to {g['113,664']} at "
                      f"113,664; here, over whole responses (the first sensitivity reading, described, not judged), "
                      f"the new file at depth 2 fell from {w['65,536']} to {w['113,664']}.", res)
        self.assertIn(f"here, over whole responses, the new file at depth 2 fell from {w['65,536']} to "
                      f"{w['113,664']} (described, not judged).", joined(readme_j_section(readme())))
        reg = joined(registration_part())
        self.assertIn("Depth 3's change with the level is extrapolated, not measured", reg)
        self.assertIn("Scenarios a to c rest on Phase G's own measurements of these documents at these levels", reg)

    def test_the_directions_and_verdicts_the_texts_state_are_the_reports(self):
        # read here from the report, apart from the script: what each direction and verdict word asserts
        for lv in LEVELS:
            for a in (O1, N2, N3):
                r = row("positive", f"{a} against {BASE}", lv)
                self.assertEqual(r["verdict"], "faster; eligible")
                self.assertGreater(float(r["lo"]), 1.01)
            for b in (N2, N3):
                r = row("question 1", f"{O1} against {b}", lv)
                self.assertEqual(r["verdict"], "the old file at depth 1 more than 2 % slower")
                self.assertLess(float(r["hi"]), 0.98)
            r = row("question 2", f"{N1} against {O1}", lv)
            self.assertEqual(r["verdict"], "not shown either way")
            self.assertTrue(float(r["lo"]) < 1 < float(r["hi"]))
        # Phase A's form: each candidate at its smaller gain over the old file at depth 1; depth 3 the
        # reference, depth 2 within 0.98 of it
        small = {b: 1 / max(float(row("question 1", f"{O1} against {b}", lv)["ratio"]) for lv in LEVELS)
                 for b in (N2, N3)}
        self.assertGreater(small[N3], small[N2])
        self.assertGreaterEqual(small[N2] / small[N3], 0.98)
        self.assertIn("Setting for requests of 65,536 tokens or more: the new file at depth 2.\nBoth candidates pass;",
                      report())
        # the sensitivity readings reverse nothing
        sens = report()[report().index("## Sensitivity readings"):report().index("## Described")]
        self.assertEqual(re.findall(r"^- .*?: (.*)$", sens, re.M), ["no verdict reversed"] * 5)
        # the window's k: every code cell at the cap, the book cells at or below Phase G's, four below
        ks = re.findall(r"^\| ([bc]\d) \| ([0-9,]+) \| (\d+) \| [^|]+ \| (\d+) \| [0-9.]+ \| (yes|no) \|$", report(),
                        re.M)
        self.assertEqual(len(ks), 16)
        self.assertEqual({k for d, _, k, _, _ in ks if d.startswith("c")}, {"512"})
        below = [(d, lv) for d, lv, k, g, _ in ks if int(k) < int(g)]
        self.assertTrue(all(int(k) <= int(g) for _, _, k, g, _ in ks))
        self.assertEqual(below, [("b1", "113,664"), ("b2", "113,664"), ("b3", "65,536"), ("b4", "65,536")])
        self.assertEqual({x[4] for x in ks}, {"no"})
        self.assertIn("it was below Phase G's at four book cells, b1 at 113,664 (158 against 162), b2 at 113,664 (258 "
                      "against 288), b3 at 65,536 (219 against 249) and b4 at 65,536 (232 against 266), and at no cell "
                      "below 0.75 of the median length of its responses", joined(results_part()))
        self.assertIn("Window ends placed more than the depth past token k: 0. Windows not placed: 0.", report())
        # Phase A's rule among the new file's depths gives depth 2 at both levels, depth 3 the highest
        rule = re.findall(r"^- Phase A's rule among the new file's depths 1 to 3 at ([0-9,]+): depth (\d) \(the "
                          r"highest, depth (\d), at ([0-9.]+)\)$", report(), re.M)
        self.assertEqual([(lv, d, h) for lv, d, h, _ in rule], [(lv, "2", "3") for lv in LEVELS])

    def test_the_requests_the_piece_prompt_and_the_pilots_requests_are_the_runs(self):
        tags = piece_tags()
        self.assertEqual(tags, {"g_b4_113664": [248]})
        n = total = 0
        for rec in sorted((RUN / "sq1").glob("*__rep*.json")):
            rows = json.loads(rec.read_text(encoding="utf-8"))["rows"]
            total += len(rows)
            n += sum(1 for x in rows if x.get("tag") in tags)
        self.assertEqual((n, total), (36, 576))
        data = JR.load(RUN)
        tab = JR.table(data["attempts"])
        self.assertEqual((len(data["attempts"]), len(tab), JR.left_out(tab)), (576, 576, set()))
        res, text = joined(results_part()), joined(readme())
        xid = joined((ROOT / "docs" / "xid_findings.md").read_text(encoding="utf-8"))
        self.assertIn("**Requests and crashes.** 576 of 576 requests counted: six arms, six blocks, 16 prompts.", res)
        self.assertIn(f"The {n} requests on b4 at 113,664, the one prompt processed in part as 150 to 340 tokens at "
                      "once (248 tokens), were all answered.", res)
        self.assertIn(f"had no crash in {total} requests, {n} of them on b4 at 113,664, the one prompt processed in "
                      "part as 150 to 340 tokens at once, and ran no arm with the offsets.", text)
        self.assertIn(f"b4 at 113,664 (248 tokens), had {n} requests in the run, all answered.", xid)
        pilot = json.loads((PILOT / "j_control.json").read_text(encoding="utf-8"))["counts"]
        self.assertEqual({len(c["crashes"]) for c in pilot.values()}, {0})
        self.assertIn(f"had no crash in its load pilot ({sum(c['answered'] for c in pilot.values())} requests) or its "
                      f"run ({total} requests)", xid)
        for d in (RUN, PILOT):
            self.assertEqual((d / "kernel.log").read_text(encoding="utf-8").strip(), "-- No entries --")
        for name in ("retries_1.txt", "retries_2.txt"):
            self.assertEqual((RUN / name).read_text(encoding="utf-8"), "")

    def test_the_results_fit_78_columns_but_the_tables(self):
        self.assertEqual([x for x in results_part().splitlines() if len(x) > 78 and not x.startswith("| ")], [])


class TheReadme(unittest.TestCase):
    """The README's Phase J parts: its subsection, its bullet and its row, held to the report."""

    def test_every_decimal_in_the_readmes_phase_j_parts_is_one_the_report_prints_or_the_registration_states(self):
        text = readme()
        parts = joined(" ".join((readme_j_section(text), readme_j_bullet(text), readme_j_row(text))))
        known = (set(DECIMAL.findall(report())) | set(DECIMAL.findall(registration_part()))
                 | set(g_depth2().values()) | m_figures() | set(whole_n2().values())
                 | set(DECIMAL.findall(" ".join(DS.errata().values()))) | set(DECIMAL.findall(DS.lent())))
        self.assertEqual(sorted(set(DECIMAL.findall(parts)) - known), [])

    def test_the_readme_section_stops_at_the_next_subsection(self):
        t = f"x\n### I: i\n\ni\n{README_HEADING}\n\nin J\n### K: k\n\nin K\n## Next\n\nlast\n"
        self.assertEqual(readme_j_section(t), f"\n{README_HEADING}\n\nin J")
        self.assertEqual(readme_j_section(t.replace("### K: k\n\nin K\n", "")), f"\n{README_HEADING}\n\nin J")

    def test_the_readme_table_is_the_reports(self):
        sec = readme_j_section(readme())
        rows = [x for x in sec.splitlines() if re.match(r"^\| (old|new) file, depth \d \|", x)]
        n1 = dict(re.findall(r"^- the new file at depth 1 against no speculation at ([0-9,]+): ([0-9.]+) \(",
                             report(), re.M))
        tps = dict((a, f"{x}, {y}") for a, x, y in re.findall(r"^- (\S+): 65,536: ([0-9.]+); 113,664: ([0-9.]+)$",
                                                              report()[report().index("### Tokens a step"):], re.M))
        want = []
        for a, label in ((O1, "old file, depth 1"), (N1, "new file, depth 1"), (N2, "new file, depth 2"),
                         (N3, "new file, depth 3")):
            cells = [f"| {label}"]
            cells += [n1[lv] if a == N1 else row("positive", f"{a} against {BASE}", lv)["ratio"] for lv in LEVELS]
            for lv in LEVELS:
                if a in (N2, N3):
                    r = row("question 1", f"{O1} against {a}", lv)
                    cells.append(f"{r['ratio']} ({r['lo']} to {r['hi']})")
                else:
                    cells.append("not compared")
            cells.append(tps[a])
            want.append(" | ".join(cells) + " |")
        self.assertEqual(rows, want)
        self.assertIn("| setting | against no speculation, 65,536 (99.17 %) | against no speculation, 113,664 (99.17 %) "
                      "| the old file at depth 1 against it, 65,536 (95 %) | the old file at depth 1 against it, "
                      "113,664 (95 %) |", sec)

    def test_the_reports_readme_lines_are_in_the_section(self):
        lines = re.findall(r"^> (.*)$", report(), re.M)
        self.assertEqual(len(lines), 5)
        sec = joined(readme_j_section(readme()))
        for x in lines:
            self.assertEqual(sec.count(x), 1, x)


class TheTexts(unittest.TestCase):
    """analysis/j_results.py prints every part of the documents that states Phase J's results; each
    committed part is that text byte for byte, in its place, and no other part names Phase J."""

    @classmethod
    def setUpClass(cls):
        # analysis/j_results.py's checks stop it with SystemExit, which unittest does not catch in a class's setup: it
        # would end the whole run, every later module unrun; it is kept here and fails each test instead
        try:
            cls.t, cls.stopped = JRS.texts(RUN), None
        except SystemExit as e:
            cls.t, cls.stopped = {}, str(e)

    def setUp(self):
        self.assertIsNone(self.stopped, self.stopped)

    def test_the_script_runs_and_prints_each_text(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "j_results.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=300, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        self.assertEqual(p.stdout.decode("utf-8"), "".join(f"<!-- {k} -->\n{v}\n\n" for k, v in self.t.items()))

    def test_the_results_subsection_is_the_scripts(self):
        # from its heading to the end of Phase J's section, which Phase K's section follows
        self.assertEqual(results_part(), "\n" + self.t["PREREGISTRATION.md, the results"] + "\n")
        self.assertEqual(prereg().count(results_part() + errata_part() + "\n## Phase K: "), 1)

    def test_the_readme_section_is_the_scripts(self):
        self.assertEqual(readme_j_section(readme()), "\n" + self.t["README.md, the Phase J section"] + "\n")

    def test_every_other_readme_part_is_the_scripts_once(self):
        # whole, not inside a longer one: a paragraph stands between blank lines, a bullet ends where
        # the next bullet or a blank line starts, and a table row is its own line; so a line joined
        # before or after a part, in the same paragraph or bullet, fails here
        text = readme()
        kinds = {"paragraph": 0, "bullet": 0, "row": 0}
        for name, block in self.t.items():
            if not name.startswith("README.md, ") or name == "README.md, the Phase J section":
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
        # the parts that list Phase J with Phase K are analysis/k_results.py's (tests/test_k_results.py)
        self.assertEqual(kinds, {"paragraph": 2, "bullet": 4, "row": 2})

    def test_each_part_stands_where_it_belongs(self):
        # Phase J's bullet, row and section follow Phase I's; Phase G's bullet, row and setting stand in
        # Phase G's places; Phase H's setting in Phase H's section; the long prompts after the sessions
        text = readme()
        it = IR.texts(I_RUN)
        t = self.t
        self.assertEqual(text.count(it["README.md, what it found"] + "\n" + t["README.md, what it found"] + "\n"), 1)
        self.assertEqual(text.count(it["README.md, the row of phases"] + "\n" + t["README.md, the row of phases"]
                                    + "\n"), 1)
        self.assertEqual(text.count(it["README.md, the Phase I section"] + "\n\n" + t["README.md, the Phase J section"]
                                    + "\n\n" + KRS.README_HEADING + "\n"), 1)
        self.assertEqual(text.count("\n" + t["README.md, Phase G's finding"] + "\n- **llama.cpp pull request #33778"),
                         1)
        self.assertEqual(text.count("\n" + t["README.md, Phase G's row"] + "\n| [H](#h-33778"), 1)
        g = text[text.index("\n### G: "):text.index("\n### H: ")]
        self.assertEqual(g.count("\n\n" + t["README.md, Phase G's setting"] + "\n\n"), 1)
        h = text[text.index("\n### H: "):text.index("\n### M: ")]
        self.assertEqual(h.count("\n\n" + t["README.md, Phase H's setting"] + "\n\n"), 1)
        self.assertEqual(text.count(t["README.md, not covered: sessions"] + "\n" + t["README.md, not covered: long "
                                                                                     "prompts"] + "\n"
                                    + DS.texts()["README.md, not covered: length"] + "\n"), 1)

    def test_phase_ms_and_phase_is_paragraphs_on_later_phases_carry_phase_js_move(self):
        # each says, once, where Phase J moved requests of 65,536 tokens or more, in j_results.py's words,
        # after its own sentence on them (in Phase M's, after the sentence on Phase I's revision of 2026-12-12,
        # which came before Phase J); no other part of those sections names Phase J
        s = JRS.moved()
        self.assertEqual(s, "Phase J later moved requests of 65,536 tokens or more to the new file at depth 2 "
                            f"([J]{README_ANCHOR}).")
        text = readme()
        for mod, run, key, before in ((MR, M_RUN, "README.md, the Phase M section", "requests in flight were not "
                                       "measured in Phase M. Phase I's registration was then revised, before any measured "
                                       "Phase I data, to run on the new file. "), (IR, I_RUN, "README.md, the Phase I section", "this run did not "
                                                       "measure them. ")):
            with self.subTest(section=key):
                sec = joined(mod.texts(run)[key])
                self.assertEqual(sec.count(s), 1)
                self.assertEqual(sec.count(before + s), 1)
                self.assertEqual(sec.count("Phase J"), 1)
                self.assertEqual(text.count("\n" + mod.texts(run)[key] + "\n"), 1)

    def test_the_xid_paragraph_is_the_scripts(self):
        text = (ROOT / "docs" / "xid_findings.md").read_bytes().decode("utf-8")
        block = self.t["docs/xid_findings.md, Phase J"]
        # a paragraph of its own, followed by Phase K's
        self.assertEqual(text.count("\n\n" + block + "\n\n"), 1)
        self.assertEqual(text.count("Phase J"), block.count("Phase J"))

    def test_no_other_readme_part_names_phase_j(self):
        # what the scripts do not print cannot name Phase J, its run or its figures: a sentence added
        # outside the printed parts fails here
        text = outside(readme())
        for marker in ("Phase J", "I and J", "G and J", "[J](", "(#j-", "j1_2026", "jload_2026", "2026-12-13",
                       "until Phase J", "new file at depth 2"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, text)
        self.assertIsNone(PHASES_WITH_J.search(text))
        # no four-decimal figure of the report, but two that stand in the text for other phases
        figs = {x for x in DECIMAL.findall(report()) if len(x.split(".")[1]) == 4}
        self.assertEqual(sorted(x for x in figs if x in text), sorted(ELSEWHERE))

    def test_the_readme_outside_the_printed_parts_is_frozen(self):
        # an unmarked sentence added or changed anywhere outside Phase M's, Phase I's and Phase J's
        # printed parts fails here, until this digest is updated on purpose
        self.assertEqual(hashlib.sha256(outside(readme()).encode("utf-8")).hexdigest(), README_OUTSIDE_SHA)

    def test_the_xid_findings_name_phase_j_once_and_are_frozen_outside_it(self):
        text = outside((ROOT / "docs" / "xid_findings.md").read_bytes().decode("utf-8"))
        for marker in ("Phase J", "I and J", "[J](", "(#j-", "j1_2026", "2026-12-13"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, text)
        self.assertIsNone(PHASES_WITH_J.search(text))
        self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), XID_OUTSIDE_SHA)

    def test_the_section_and_the_results_are_whole(self):
        # each printed part starts and ends where its neighbours do
        res = results_part()
        self.assertTrue(res.endswith("\n") and not res.endswith("\n\n"))
        self.assertIn("\n" + RESULTS + JRS.DATE + "\n\n", prereg())
        reg = registration_part()
        self.assertTrue(reg.endswith("`\n") and not reg.endswith("\n\n"))
        sec = readme_j_section(readme())
        self.assertTrue(sec.startswith("\n" + README_HEADING + "\n"))
        after = readme()[readme().index(sec) + len(sec):]
        # Phase K's section follows Phase J's
        self.assertTrue(after.startswith("\n" + KRS.README_HEADING + "\n"))


class TheSessions(unittest.TestCase):
    """The sessions' limit names Phase P's T2 as Phase N's comparison run again: the same two arms and command
    lines, the days between the two runs and the other arms of Phase P's square, read here again."""

    def test_t2_is_phase_ns_comparison_again(self):
        self.assertEqual(JRS.t2_repeat(), {"days": 2, "others": 6, "t2_prompts": 92, "prompts": 100})
        def argv(run, arm):
            got = set()
            for f in (ROOT / "results" / run / "sq1").glob(f"{arm}__rep*.json"):
                a = json.loads(f.read_text(encoding="utf-8"))["argv"]
                got.add(tuple(a[:a.index("--port")] + a[a.index("--port") + 2:]))
            return got
        for arm in ("baseline-u4897f07-mtp1207", "spec-mtpe-n2-u4897f07-mtp1207"):
            self.assertEqual(argv("n1_20261216_103002", arm), argv("p1_20261218_092059", arm))
        # every block of every T2 arm in both runs holds all 100 prompts; 92 is what T2 is read over
        for run in ("n1_20261216_103002", "p1_20261218_092059"):
            for arm in ("baseline-u4897f07-mtp1207", "spec-mtpe-n2-u4897f07-mtp1207"):
                held = {len({x["tag"] for x in json.loads(f.read_text(encoding="utf-8"))["rows"]})
                        for f in (ROOT / "results" / run / "sq1").glob(f"{arm}__rep*.json")}
                self.assertEqual(held, {100}, (run, arm))
        self.assertIn("again two days later, on the same build, file and 100 prompts (T2 is read over 92 of them)",
                      " ".join(JRS.texts(RUN)["README.md, not covered: sessions"].split()))
        self.assertIn("Phase P's T2 ran Phase N's Qwen4 comparison at depth 2 again two days later",
                      " ".join(JRS.texts(RUN)["README.md, not covered: sessions"].split()))
        got = " ".join(JRS.texts(RUN)["README.md, not covered: sessions"].split())
        self.assertIn("Other comparisons set the figures of two sessions side by side, among them Phase D2's "
                      "thinking-off ratios beside Phase A's with thinking on, Phase G's retention at long context beside "
                      "Phase B's, Phase H's depths beside Phase A's, Phase M's old-file arms beside Phase H's run of "
                      "them", got)
        self.assertIn("on another build, and Phase J's long-context figures beside Phase M's on short prompts.", got)

    def test_phase_r_unlike_phase_p(self):
        real = JRS.DS.later_records
        def fake(ph):
            recs = [(a, b, json.loads(json.dumps(r))) for a, b, r in real(ph)]
            if ph == "R":
                next(r for a, _, r in recs if a == "baseline-u4897f07-mtp1207-c2")["argv"].append("-ub")
            return tuple(recs)
        with mock.patch.object(JRS.DS, "later_records", fake):
            with self.assertRaises(SystemExit) as e:
                JRS.r_repeat()
        self.assertIn("are not Phase P's", str(e.exception))
        lv = {k: dict(v) for k, v in JRS.DS.later().items()}
        lv["R"]["prompts"] = set(list(lv["R"]["prompts"])[1:])
        with mock.patch.object(JRS.DS, "later", lambda: lv):
            with self.assertRaises(SystemExit) as e:
                JRS.r_repeat()
        self.assertIn("Phase R's prompts are not Phase P's", str(e.exception))

    def test_t2_with_another_command_line(self):
        real = JRS.DS.later_records
        def fake(ph):
            recs = [(a, b, json.loads(json.dumps(r))) for a, b, r in real(ph)]
            if ph == "P":
                next(r for a, _, r in recs if a == "baseline-u4897f07-mtp1207")["argv"].append("-ub")
            return tuple(recs)
        with mock.patch.object(JRS.DS, "later_records", fake):
            with self.assertRaises(SystemExit) as e:
                JRS.t2_repeat()
        self.assertIn("Phase P's T2 arms are not Phase N's", str(e.exception))


class TheTextsRefuse(unittest.TestCase):
    """analysis/j_results.py stops, and prints nothing, when the report's figures, the run's files or
    the other phases' figures do not fit its words: each direction, order and verdict word it prints
    is checked."""

    def refused(self, pairs: list[tuple[str, str]], why: str) -> None:
        rep = report()
        for old, new in pairs:
            self.assertEqual(rep.count(old), 1, old)
            rep = rep.replace(old, new)
        with self.assertRaises(SystemExit) as e:
            JRS.texts(RUN, rep)
        self.assertIn(why, str(e.exception))

    def refused_run(self, change: dict, why: str) -> None:
        real = JRS.run_facts
        with mock.patch.object(JRS, "run_facts", lambda run: {**real(run), **change}):
            with self.assertRaises(SystemExit) as e:
                JRS.texts(RUN)
        self.assertIn(why, str(e.exception))

    def test_the_known_negative_failing(self):
        self.refused([("| 1.0000 | 0.9983 to 1.0018 (90.00 %) | holds |", "| 1.0000 | 0.9983 to 1.0018 (90.00 %) | "
                                                                          "fails |")], "the known negative did not hold")

    def test_a_setting_not_eligible(self):
        self.refused([("| 1.3055 | 1.2592 to 1.3536", "| 1.3055 | 1.0092 to 1.3536")],
                     "a setting not faster and eligible at both levels")

    def test_question_1_not_shown_at_one_level(self):
        self.refused([("| 0.8973 | 0.8654 to 0.9305 (95.00 %) | the old file at depth 1 more than 2 % slower |",
                       "| 0.8973 | 0.8654 to 0.9805 (95.00 %) | not shown more than 2 % slower |")],
                     "question 1 did not show the old file at depth 1 more than 2 % slower")

    def test_phase_as_form_giving_depth_3(self):
        self.refused([("| 0.8885 | 0.8520 to 0.9266", "| 0.8685 | 0.8520 to 0.9266"),
                      ("| 0.8883 | 0.8524 to 0.9258", "| 0.8683 | 0.8524 to 0.9258")],
                     "Phase A's form does not give depth 2")

    def test_the_decision_on_the_old_file(self):
        self.refused([("Setting for requests of 65,536 tokens or more: the new file at depth 2.",
                       "Setting for requests of 65,536 tokens or more: the old file at depth 1.")], "the decision")

    def test_question_2_showing_the_new_head_slower(self):
        self.refused([("| 0.9931 | 0.9782 to 1.0082 (97.50 %) | not shown either way |",
                       "| 0.9931 | 0.9782 to 0.9982 (97.50 %) | slower |")],
                     "question 2 showed the new file at depth 1 faster or slower")

    def test_the_new_files_depth_2_not_falling_over_whole_responses(self):
        self.refused_run({"whole_n2": {65536: "1.4487", 113664: "1.4497"}},
                         "over whole responses, Phase G's depth 2 or the new file's did not fall")

    def test_a_crash(self):
        self.refused([("- spec-mtpe-n3-pr33778-mtp1207: 0 own crashes", "- spec-mtpe-n3-pr33778-mtp1207: 1 own crashes")],
                     "an arm crashed")

    def test_a_crash_by_class(self):
        self.refused([("- spec-mtpe-n3-pr33778-mtp1207: none", "- spec-mtpe-n3-pr33778-mtp1207: P 1")],
                     "a crash or Xid line")

    def test_an_xid_line(self):
        self.refused([("- Xid lines in the kernel log: 0", "- Xid lines in the kernel log: 1")], "a crash or Xid line")

    def test_a_note_on_the_run(self):
        self.refused([("- Xid lines in the kernel log: 0", "- Xid lines in the kernel log: 0\n\n## Notes\n\n- a note")],
                     "the report gives no verdicts, or notes something about the run")

    def test_the_p_crashes_per_attempt(self):
        self.refused([("> P crashes per attempt: 0 of 96 for the new file at depth 2",
                       "> P crashes per attempt: 1 of 96 for the new file at depth 2")], "the P crashes per attempt")

    def test_a_prediction_scored_otherwise(self):
        self.refused([("rounds to 0.99 to 1.00 at each level: hit (1.00, 0.99)",
                       "rounds to 0.99 to 1.00 at each level: miss (1.00, 0.99)")], "the predictions scored")

    def test_prediction_3_missing_on_the_other_side(self):
        # the new file at depth 1 above its range: a miss not on the side of depths 2 and 3
        self.refused([("against no speculation at 65,536: 1.3151", "against no speculation at 65,536: 1.3351"),
                      ("spec-mtpe-n1-pr33778-mtp1207 over baseline-pr33778-mtp1207 at 65,536 1.32;",
                       "spec-mtpe-n1-pr33778-mtp1207 over baseline-pr33778-mtp1207 at 65,536 1.34;")],
                     "prediction 3 missed other than on the side of the new file at depths 2 and 3")

    def test_prediction_3_quoting_another_figure(self):
        self.refused([("spec-mtpe-n1-pr33778-mtp1207 over baseline-pr33778-mtp1207 at 65,536 1.32;",
                       "spec-mtpe-n1-pr33778-mtp1207 over baseline-pr33778-mtp1207 at 65,536 1.31;")],
                     "prediction 3's figures are not the families'")

    def test_a_sensitivity_reading_reversing_a_verdict(self):
        self.refused([("- without requests answered in a retry round: no verdict reversed",
                       "- without requests answered in a retry round: question 1 at 113,664: reversed")],
                     "a sensitivity reading reversed a verdict")

    def test_a_k_above_phase_gs(self):
        self.refused([("| b1 | 113,664 | 158 |", "| b1 | 113,664 | 170 |")], "a book cell's k above Phase G's")

    def test_a_k_below_three_quarters_of_its_median(self):
        self.refused([("| 232 | spec-mtpe-n3-pr33778-mtp1207 | 266 | 266.0 | no |",
                       "| 232 | spec-mtpe-n3-pr33778-mtp1207 | 266 | 266.0 | yes |")],
                     "a cell's k is below 0.75 of its median")

    def test_a_code_cells_k_below_the_cap(self):
        self.refused([("| c1 | 65,536 | 512 |", "| c1 | 65,536 | 500 |")], "a code cell's k is not the cap")

    def test_a_window_end_placed_late(self):
        self.refused([("Window ends placed more than the depth past token k: 0.",
                       "Window ends placed more than the depth past token k: 1.")],
                     "a window end placed late, or a window not placed")

    def test_phase_as_rule_among_the_new_depths_otherwise(self):
        self.refused([("depths 1 to 3 at 65,536: depth 2 (the highest", "depths 1 to 3 at 65,536: depth 3 (the highest")],
                     "Phase A's rule among the new file's depths")

    def test_the_depth_1_arms_texts_differing(self):
        self.refused([("- spec-mtpe-n1-pr33778 and spec-mtpe-n1-pr33778-mtp1207: the same text in 96 of 96",
                       "- spec-mtpe-n1-pr33778 and spec-mtpe-n1-pr33778-mtp1207: the same text in 95 of 96")],
                     "the depth-1 or the depth-2 arms' texts differ")

    def test_a_row_at_another_level(self):
        self.refused([("| 1.4697 | 1.3530 to 1.5964 (99.17 %)", "| 1.4697 | 1.3530 to 1.5964 (98.75 %)")],
                     "a row at another level")

    def test_not_every_request_counted(self):
        self.refused_run({"counted": 575}, "not every request counted at its first attempt")

    def test_a_cell_left_out(self):
        self.refused_run({"left_out": {("b1", 65536)}}, "not every request counted at its first attempt")

    def test_a_second_piece_prompt(self):
        self.refused_run({"piece": {"g_b4_113664": ("b4", 113664, [248]), "g_b1_65536": ("b1", 65536, [300])}},
                         "the prompts processed in a piece of 150 to 340 tokens are not one")

    def test_a_pilot_peak_above_the_margin(self):
        self.refused_run({"peak_mtp": [23401, 23700]}, "the pilot's peaks above the margin")

    def test_phase_ms_head_not_the_registrations(self):
        real = JRS.m_facts
        with mock.patch.object(JRS, "m_facts", lambda: {**real(), "head1": "0.9900"}):
            with self.assertRaises(SystemExit) as e:
                JRS.texts(RUN)
        self.assertIn("Phase M's head at depth 1 is not the registration's", str(e.exception))

    def test_phase_gs_depth_2_not_falling(self):
        with mock.patch.object(JRS, "g_facts", lambda: {65536: "1.3641", 113664: "1.3884"}):
            with self.assertRaises(SystemExit) as e:
                JRS.texts(RUN)
        self.assertIn("over whole responses, Phase G's depth 2 or the new file's did not fall", str(e.exception))

    def test_the_later_phases_sentence_on_another_setting(self):
        rep = report()
        self.assertEqual(rep.count("more: the new file at depth 2.\n"), 1)
        with self.assertRaises(SystemExit) as e:
            JRS.moved(rep.replace("more: the new file at depth 2.\n", "more: the new file at depth 3.\n"))
        self.assertIn("Phase J's report does not move these requests", str(e.exception))

    def test_a_wrapped_line_that_reads_as_a_list(self):
        with self.assertRaises(SystemExit) as e:
            JRS.para("x " * 39 + "2. y")
        self.assertIn("a wrapped line reads as Markdown", str(e.exception))
        self.assertEqual(JRS.para("x " * 39 + "#33778 y").split("\n")[1], "#33778 y")


if __name__ == "__main__":
    unittest.main()
