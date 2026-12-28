"""Phase N's results (`### Phase N results, ` in PREREGISTRATION.md) and the README's Phase N parts.

They are held to the run's committed report, analysis/n_report_n1_20261216_103002.md, which
analysis/n_report.py must reproduce byte for byte from the run's directory: every decimal in them is one
the report prints or the registration states, or one derived here; analysis/n_results.py prints every one
of those texts, and each committed text is its output byte for byte; the script stops, printing nothing,
when the report's figures or the run's files do not fit a sentence's words, and each such check has a
test here.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import k_results as KRS  # noqa: E402
sys.path.insert(0, str(ROOT / "bench"))
import n_builds as NB  # noqa: E402
import disclosures as DS  # noqa: E402
import r_results as RRS  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import n_results as NRS  # noqa: E402
import p_results as PRS  # noqa: E402
from tests import documents as DOC  # noqa: E402

RESULTS = NRS.RESULTS
RUN = ROOT / "results" / "n1_20261216_103002"
PILOT = ROOT / NRS.PILOT
FIRST_PILOT = ROOT / NRS.FIRST_PILOT
REPORT = ROOT / "analysis" / "n_report_n1_20261216_103002.md"
CHAIN = ROOT / NRS.CHAIN
K_RUN = ROOT / "results" / "k1_20261214_155230"
J_RUN = ROOT / "results" / "j1_20261213_055404"
PAGE, FOUND, INDEX = "docs/phases/n.md", "docs/findings.md", "docs/phases/README.md"
FOUND_LINK = f"(phases/n.md{NRS.ANCHOR})"
INDEX_LINK = f"(n.md{NRS.ANCHOR})"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
A2_36, A3_36, A2_4, A3_4 = NP.arm("qwen36", 2), NP.arm("qwen36", 3), NP.arm("qwen4", 2), NP.arm("qwen4", 3)


def prereg() -> str:
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def readme() -> str:
    """The front page and every document, one after another."""
    return DOC.everywhere()


def page() -> str:
    return "\n" + DOC.read(PAGE)


def report() -> str:
    return REPORT.read_text(encoding="utf-8")


def phase_n_section() -> str:
    """From Phase N's heading to the next phase's (Phase P's), or the end."""
    text = prereg()
    rest = text[text.index("\n" + NP.HEADING + "\n") + 1:]
    j = rest.find("\n## ")
    return rest if j < 0 else rest[:j]


def registration_part() -> str:
    s = phase_n_section()
    return s[:s.index("\n" + RESULTS)]


def results_part() -> str:
    s = phase_n_section()
    return s[s.index("\n" + RESULTS):s.index("\n" + NRS.ERRATUM)]


def erratum_part() -> str:
    s = phase_n_section()
    return s[s.index("\n" + NRS.ERRATUM):]


def joined(text: str) -> str:
    return " ".join(text.split())


def readme_n_section(text: str) -> str:
    """Phase N's section on its page: from its heading to the next heading of level 1 or 2."""
    start = text.index("\n" + NRS.README_HEADING)
    ends = [i for i in (text.find("\n## ", start + 1), text.find("\n# ", start + 1)) if i > 0]
    return text[start:min(ends)] if ends else text[start:]


def derived() -> set:
    """Decimals the texts carry that neither the report nor the registration prints: the lowest estimate
    that rounds to prediction 5's low end, half a unit of its last place below it."""
    low = re.search(r"^- 5, Q4 .*?, within ([0-9.]+) to [0-9.]+: ", report(), re.M).group(1)
    return {str(Decimal(low) - Decimal("0.005"))}


def known() -> set:
    return set(DECIMAL.findall(report())) | set(DECIMAL.findall(registration_part())) | derived()


def readme_parts(t: dict) -> str:
    return "\n".join(v for k, v in t.items() if k.split(", ", 1)[0] in DOC.DOCS)


def readme_committed() -> str:
    """Phase N's parts as committed: its section, its row of phases and its finding."""
    row = [x for x in DOC.read(INDEX).splitlines() if x.startswith(f"| [N]{INDEX_LINK} |")]
    text = DOC.read(FOUND)
    bullet = [b for b in text[text.index("\n## What it found"):].split("\n- ") if f"[N]{FOUND_LINK}" in b]
    assert len(row) == 1 and len(bullet) == 1, (row, bullet)
    return "\n".join([readme_n_section(page()), row[0], bullet[0]])


def runner_history(case: unittest.TestCase, run_commit: str, runner_sha256: str, as_of: str) -> list[str]:
    """In a full clone: the pull requests whose merges into main after `run_commit` changed bench/retest_runner.py,
    oldest first and up to `as_of`, after checking that `runner_sha256` is the sha256 of the runner at
    `run_commit`. Elsewhere (a mirror of the tracked files, a shallow clone) the test is skipped, and says so."""
    import hashlib
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)
    sh = git("rev-parse", "--is-shallow-repository")
    if sh.returncode != 0 or sh.stdout.strip() != "false":
        sys.stderr.write("\nSKIPPED LOUDLY: the runner's history is not read: this is not a full clone\n")
        case.skipTest("not a full clone: the runner's history is not read")
    blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{run_commit}:bench/retest_runner.py"],
                          capture_output=True, check=True).stdout
    case.assertEqual(hashlib.sha256(blob).hexdigest(), runner_sha256)
    merges = git("rev-list", "--reverse", "--first-parent", f"{run_commit}..{as_of}", "--",
                 "bench/retest_runner.py").stdout.split()
    out = []
    for m in merges:
        subj = git("show", "-s", "--format=%s", m).stdout.strip()
        pr = re.match(r"Merge pull request (#\d+) ", subj)
        if pr:
            out.append(pr.group(1))
    return out


class TheRun(unittest.TestCase):
    """The run, its pilots and its chains as committed."""

    def test_the_committed_report_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "n_report.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=1800, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        self.assertEqual(p.stdout, REPORT.read_bytes())

    def test_the_pilot_ran_on_the_runs_commit(self):
        ctl = (RUN / "n_control_check.txt").read_text(encoding="utf-8").split()
        commit = re.search(r"^git: ([0-9a-f]{40}) 0 modified", (RUN / "env.txt").read_text(encoding="utf-8"), re.M).group(1)
        self.assertEqual((ctl[0], Path(ctl[1]).name, ctl[1].endswith(NRS.PILOT)), ("pass", PILOT.name, True))
        self.assertEqual(ctl[2:], ["pilot", "commit", commit, "run", "commit", commit])
        self.assertIn(f"Run `results/{RUN.name}`, on main at {commit[:7]}, after the load pilot `{NRS.PILOT}` on the "
                      "same commit,", joined(results_part()))

    def test_the_grades_cover_the_counted_graded_requests(self):
        g = json.loads((RUN / "n_grade.json").read_text(encoding="utf-8"))
        self.assertEqual(len(g["graded"]), 720)
        self.assertEqual({x["kind"] for x in g["graded"]}, {"gsm8k", "humaneval"})

    def test_the_chains_are_the_four(self):
        names = sorted(d.name for d in CHAIN.iterdir() if d.is_dir())
        self.assertEqual(names, ["chain_n1_20261216_103002", "chain_npilot_20261215_182633",
                                 "chain_npilot_20261215_192856", "chain_npilot_20261215_215338"])
        for d in names:
            with self.subTest(chain=d):
                self.assertTrue((CHAIN / d / "chain.log").read_text(encoding="utf-8").startswith("["))

    def test_the_first_pilots_kernel_log_is_its_record(self):
        lines = [x for x in (FIRST_PILOT / "kernel.log").read_text(encoding="utf-8").splitlines() if "NVRM" in x]
        self.assertEqual(len(lines), 3)
        self.assertTrue(all("NV_ERR_NO_MEMORY" in x for x in lines))
        self.assertFalse(any("NVRM" in x for x in (PILOT / "kernel.log").read_text(encoding="utf-8").splitlines()))


class TheResults(unittest.TestCase):
    """Phase N's results in PREREGISTRATION.md, held to the run's committed report."""

    def test_the_results_and_the_erratum_end_the_section(self):
        self.assertEqual(prereg().count(RESULTS), 1)
        self.assertEqual(prereg().count(NRS.ERRATUM), 1)
        self.assertEqual(registration_part() + results_part() + erratum_part(), phase_n_section())
        self.assertNotIn("\n## ", results_part())
        self.assertTrue(prereg().endswith("\n") and not prereg().endswith("\n\n"))

    def test_the_registration_is_unchanged_by_the_results(self):
        # the report's readers of the registration read the section, the results included, as before
        self.assertEqual(NR.registered_prompt_sha(), hashlib.sha256(NR.PROMPT_FILE.read_bytes()).hexdigest())
        self.assertEqual(NR.registered_limit(), NP.HANG_S)
        self.assertIsNotNone(NR.registered_files())
        self.assertIsNotNone(NR.registered_predictions())
        self.assertNotIn(RESULTS, registration_part())

    def test_every_decimal_in_the_results_is_one_the_report_prints_or_the_registration_states(self):
        self.assertEqual(sorted(set(DECIMAL.findall(joined(results_part()))) - known()), [])

    def test_the_results_fit_78_columns(self):
        for line in results_part().splitlines():
            with self.subTest(line=line[:40]):
                self.assertLessEqual(len(line), 78)

    def test_the_figures_the_coordinators_list_names_are_stated(self):
        res = joined(results_part())
        for words in ("0.7583 (0.7567 to 0.7599), 95 %: Qwen4's file is slower",
                      "0.7223 (0.7124 to 0.7323), 95 %: Qwen4's file is slower",
                      "so by Phase A's rule both settings are depth 2",
                      "0.9525 (0.9399 to 0.9653), 95 %: Qwen4's gain is smaller",
                      "wrong, 1.5361 rounds to 1.54", "0.9525 rounds to 0.95", "from 0.945 up reaches: near the edge",
                      "Q1 0.7565, Q3 0.7178, the same direction",
                      "Every one of Qwen3.6's 54, 54 and 48 failures is a response cut at the cap of 2,048 tokens",
                      "2,952 of 2,967 and 3,114 of 3,115",
                      "routed experts 3.78 bits per weight in Qwen3.6's file and 4.33 in Qwen4's",
                      "Q1 0.7547 (per prompt 0.7583)", "Qwen3.6 at depths 2 and 3 in 4 and 3 of 100 prompts",
                      "Described; what it does to the rates is not measured.", "No end-to-end time is judged.",
                      "The settings were chosen on this run's data, which favours the arm chosen; Q3 is read with "
                      "that in mind.",
                      "The third pilot, the next to send requests after the removal, logged no NVRM line; no other "
                      "test of the cause was made.",
                      "None, as registered"):
            with self.subTest(words=words):
                self.assertIn(words, res)

    def test_the_ranges_of_predictions_4_and_5_are_the_registrations(self):
        reg = NR.registered_predictions()
        lo4, hi4 = (f"{x:.2f}" for x in reg["q36"])
        lo5, hi5 = (f"{x:.2f}" for x in reg["gain"])
        res = joined(results_part())
        self.assertIn(f"4, Qwen3.6's depth 2 rounding to {lo4} to {hi4}: wrong,", res)
        self.assertIn(f"5, Q4 with both settings at depth 2 rounding to {lo5} to {hi5}: correct,", res)
        self.assertIn(f"rounds to {lo5}, the range's low end, which every estimate from 0.945 up", res)
        self.assertIn(f"The one that missed put Qwen3.6's gain at depth 2 at {lo4} to {hi4}; it was",
                      joined(readme_n_section(page())))

    def test_no_host_name_address_or_scratch_path(self):
        text = results_part() + readme_parts(NRS.texts(RUN))
        self.assertIsNone(re.search(r"debian|\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|/tmp/|/home/", text))


class TheReadme(unittest.TestCase):

    def test_every_decimal_in_the_readmes_phase_n_parts_is_one_the_report_prints_or_the_registration_states(self):
        self.assertEqual(sorted(set(DECIMAL.findall(joined(readme_committed()))) - known()), [])

    def test_the_row_and_the_section_say_what_the_rates_are_over(self):
        row = [x for x in DOC.read(INDEX).splitlines() if x.startswith(f"| [N]{INDEX_LINK} |")][0]
        med = {a: int(t) for a, t in re.findall(r"^- (\S+): \d+ counted requests; tokens median (\d+),", report(), re.M)}
        m36 = [v for a, v in med.items() if a.endswith(NP.SUFFIX36)]
        m4 = [v for a, v in med.items() if a.endswith(NP.SUFFIX4)]
        for words in ("Qwen4's file decodes slower: 0.7583 of Qwen3.6's decode rate without speculation and 0.7223",
                      f"each over its own responses (median {min(m36):,} to {max(m36):,} tokens for Qwen3.6, "
                      f"{min(m4):,} to {max(m4):,} for Qwen4)", "Qwen4's MTP gain is smaller (0.9525)",
                      "These files, this host and build; no setting changes."):
            with self.subTest(words=words):
                self.assertIn(words, row)
        self.assertIn("Prediction 5, Qwen4's gain over Qwen3.6's of 0.95 to 1.32, hit at the edge of its range "
                      "(0.9525 rounds to 0.95).", joined(readme_n_section(page())))

    def test_the_scratch_figures_are_the_chain_logs(self):
        used = []
        for d in ("chain_npilot_20261215_192856", "chain_npilot_20261215_215338", "chain_n1_20261216_103002"):
            log = (CHAIN / d / "chain.log").read_text(encoding="utf-8")
            used.append(re.search(r"\] memory \(start\): .*?/tmp used (\d+) MiB$", log, re.M).group(1))
        self.assertNotIn("memory (start)", (CHAIN / "chain_npilot_20261215_182633" / "chain.log").read_text(encoding="utf-8"))
        self.assertIn(f"with {used[0]}, {used[1]} and {used[2]} MiB in use when they started.", joined(results_part()))

    def test_the_section_fits_78_columns_and_the_row_names_its_anchor(self):
        t = NRS.texts(RUN)
        for line in DOC.as_written(t["docs/phases/n.md, the Phase N section"], PAGE).splitlines():
            self.assertLessEqual(len(line), 78)
        self.assertTrue(t["docs/phases/README.md, the row of phases"].startswith(f"| [N]{INDEX_LINK} |"))
        self.assertIn(f"[N]{FOUND_LINK}", t["docs/findings.md, what it found"])


class TheTexts(unittest.TestCase):
    """analysis/n_results.py prints every part that states Phase N's results; each committed part is that
    text byte for byte, in its place."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.t, cls.stopped = NRS.texts(RUN), None
        except SystemExit as e:
            cls.t, cls.stopped = {}, str(e)

    def setUp(self):
        self.assertIsNone(self.stopped, self.stopped)

    def test_the_script_runs_and_prints_each_text(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "n_results.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=900, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        self.assertEqual(p.stdout.decode("utf-8"), "".join(f"<!-- {k} -->\n{v}\n\n" for k, v in self.t.items()))

    def test_the_results_subsection_is_the_scripts(self):
        self.assertEqual(results_part(), "\n" + self.t["PREREGISTRATION.md, the results"] + "\n")

    def test_the_erratum_is_the_scripts_and_follows_the_results(self):
        self.assertEqual(erratum_part(), "\n" + self.t["PREREGISTRATION.md, erratum to Phase N"] + "\n")
        self.assertTrue(erratum_part().startswith("\n" + NRS.ERRATUM + NRS.ERRATUM_DATE + "\n\n"))
        # the erratum names the script, never the path, and the driver still reads the record's sha256 once
        self.assertNotIn("/tmp/", erratum_part())
        reg, _ = NB.registered(prereg())
        self.assertEqual(reg, hashlib.sha256((ROOT / NB.RECORD_REL).read_bytes()).hexdigest())

    def test_the_readme_section_is_the_scripts(self):
        # the page is the printed section and nothing else
        self.assertEqual(DOC.read(PAGE), self.t["docs/phases/n.md, the Phase N section"] + "\n")
        self.assertEqual(readme_n_section(page()), page())

    def test_each_part_stands_where_it_belongs(self):
        t, kt = self.t, KRS.texts(K_RUN)
        self.assertEqual(DOC.read(INDEX).count(kt["docs/phases/README.md, the row of phases"] + "\n"
                                               + t["docs/phases/README.md, the row of phases"] + "\n| [P]("), 1)
        self.assertEqual(DOC.read(FOUND).count(kt["docs/findings.md, what it found"] + "\n"
                                               + t["docs/findings.md, what it found"] + "\n- "), 1)
        self.assertEqual(len(t), 5)

    def test_no_other_readme_part_names_phase_n(self):
        # the disclosures' parts list Phase N's report among the reports to recompute (analysis/disclosures.py,
        # held by tests/test_disclosures.py), and Phase P's, Q's and R's parts, which ran on Phase N's build, are
        # analysis/p_results.py's, q_results.py's and r_results.py's, held by their own tests
        text = DOC.docs_and_licence()
        # and analysis/j_results.py's sessions, which name Phase N's comparison that Phase P's T2 ran again
        # and analysis/m_results.py's limit on the builds and files and its weights row, which name Qwen3.6's file
        import j_results as JRS
        import m_results as MR
        jt = JRS.texts(ROOT / "results" / "j1_20261213_055404")
        mt = MR.texts(ROOT / "results" / "m1_20261210_164550")
        import q_results as QR
        for block in (list(self.t.values()) + list(PRS.printed(ROOT / "results" / "p1_20261218_092059").values())
                      + list(QR.texts(ROOT / "results" / "q1_20261224_162816").values()) + list(RRS.texts().values())
                      + list(DS.texts().values()) + [jt["docs/limitations.md, not covered: sessions"],
                                                     mt["docs/limitations.md, not covered: build and weights"],
                                                     mt["docs/host.md, the weights row"]]):
            text = text.replace(block, "")
        for marker in ("Phase N", "[N](", "(#n-", "(n.md", "/n.md", "n1_2026", "nload_2026", "2026-12-16"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, text)


class TheTextsRefuse(unittest.TestCase):
    """analysis/n_results.py stops when the report's figures or the run's files do not fit its words."""

    def refused(self, pairs: list[tuple[str, str]], why: str) -> None:
        rep = report()
        for old, new in pairs:
            self.assertEqual(rep.count(old), 1, old)
            rep = rep.replace(old, new)
        with self.assertRaises(SystemExit) as e:
            NRS.texts(RUN, rep)
        self.assertIn(why, str(e.exception))

    def refused_run(self, change, why: str) -> None:
        real = NRS.run_facts
        with mock.patch.object(NRS, "run_facts", lambda run: change(real(run))):
            with self.assertRaises(SystemExit) as e:
                NRS.texts(RUN)
        self.assertIn(why, str(e.exception))

    def test_the_unchanged_report_is_printed(self):
        self.assertEqual(NRS.texts(RUN, report()), NRS.texts(RUN))

    def test_a_report_without_the_runners_note_under_its_title(self):
        self.refused([("- the runner that ran is not byte-identical to bench/retest_runner.py in this tree\n", "")],
                     "the line under the report's title is not the runner's note")

    def test_the_manifest_of_another_commit(self):
        self.refused_run(lambda r: {**r, "manifest_runner": ("0" * 40, r["manifest_runner"][1])},
                         "the manifest's harness commit is not the run's")

    def test_the_runners_note_names_the_pull_requests_and_the_manifests_runner(self):
        man = json.loads((RUN / "sq1" / "manifest.json").read_text(encoding="utf-8"))
        prs = runner_history(self, man["harness_tree_sha"]["sha"], man["runner_sha256"], NRS.RUNNER_AS_OF[1])
        self.assertEqual(prs, [x for x, _ in NRS.RUNNER_CHANGED_AFTER])
        self.assertIn("The note under its title, that the runner that ran is not byte-identical to bench/retest_runner.py "
                      "in this tree, refers, as of 2026-12-23, to PR #66, PR #68 and PR #73, merged after the run: PR #66, "
                      "which changed how the "
                      "runner stops servers; PR #68, which added Phase P's arm-runs to it; PR #73, which changed how it "
                      f"starts and stops servers; the run's manifest records the sha256 of bench/retest_runner.py at "
                      f"{man['harness_tree_sha']['sha'][:7]}.", joined(results_part()))

    def test_a_report_of_another_run(self):
        self.refused([("# Phase N, n1_20261216_103002:", "# Phase N, n1_20261216_103003:")],
                     "the report is of another run")

    def test_a_humaneval_prompt_answered_two_ways(self):
        self.refused_run(lambda r: dict(r, code_alike=(60, [(6, 2)])), "not answered alike in every block")

    def test_a_run_without_verdicts(self):
        self.refused([("\n## Requests\n", "\nNo verdicts: x\n\n## Requests\n")], "the report gives no verdicts")

    def test_a_request_not_counted(self):
        self.refused([("# Phase N, n1_20261216_103002: 3600 of 3600", "# Phase N, n1_20261216_103002: 3599 of 3600")],
                     "not every request counted")
        self.refused([("after both retry rounds: 0", "after both retry rounds: 1")], "not every request counted")

    def test_a_retry(self):
        self.refused_run(lambda r: {**r, "retries": ["x\n", ""]}, "not every request counted")

    def test_a_crash_or_an_xid_line(self):
        self.refused([("- baseline-u4897f07-qwen36: P 0, D 0,", "- baseline-u4897f07-qwen36: P 0, D 1,")],
                     "a crash or an Xid line")
        self.refused([("Every Xid line in kernel.log: 0", "Every Xid line in kernel.log: 1")], "a crash or an Xid line")

    def test_the_crash_rule_failing(self):
        self.refused([("p 1.0000: not failing\n- spec-mtpe-n3-u4897f07-qwen36", "p 1.0000: FAILING\n- spec-mtpe-n3-u4897f07-qwen36")],
                     "an arm fails the crash rule")

    def test_the_known_negative(self):
        self.refused([("- holds: 0 of 600", "- holds: 1 of 600")], "the known negative")

    def test_q1_not_slower(self):
        self.refused([("| 0.7583 | 0.7567 to 0.7599 (95.00 %) | 35.5 | slower |", "| 0.7583 | 0.7567 to 1.0599 (95.00 %) | 35.5 | not shown |")],
                     "Q1: Qwen4 not shown slower")

    def test_a_depth_not_eligible(self):
        self.refused([("| 1.4595 | 1.4021 to 1.5193", "| 1.4595 | 1.0021 to 1.5193")], "Q2: a depth not eligible")

    def test_depth_2_shown_slower(self):
        self.refused([("| 0.9823 | 0.9738 to 0.9908 (95.00 %) | 99.4 | not shown more than 2 % slower |",
                       "| 0.9823 | 0.9738 to 0.9908 (95.00 %) | 99.4 | depth 2 more than 2 % slower |")],
                     "the choice: depth 2 shown more than 2 % slower")

    def test_a_setting_not_depth_2(self):
        self.refused([("- Qwen4: eligible depths 2, 3; the choice not shown more than 2 % slower; setting MTP at depth 2",
                       "- Qwen4: eligible depths 2, 3; the choice not shown more than 2 % slower; setting MTP at depth 3")],
                     "a setting is not depth 2")

    def test_q3_not_slower(self):
        self.refused([("- Q1 and Q3 together: slower", "- Q1 and Q3 together: mixed")], "Q3: Qwen4 not shown slower")

    def test_q4_not_smaller(self):
        self.refused([("| 0.9525 | 0.9399 to 0.9653 (95.00 %) | 103.6 | smaller |", "| 0.9525 | 0.9399 to 1.0653 (95.00 %) | 103.6 | not shown |")],
                     "Q4: Qwen4's gain not shown smaller")

    def test_a_comparison_losing_a_block(self):
        self.refused([("| Q3: spec-mtpe-n2-u4897f07-mtp1207 against spec-mtpe-n2-u4897f07-qwen36 | 100 | 6 |",
                       "| Q3: spec-mtpe-n2-u4897f07-mtp1207 against spec-mtpe-n2-u4897f07-qwen36 | 100 | 5 |")],
                     "a comparison lost a prompt or block")

    def test_a_prediction_scored_otherwise(self):
        # first a prediction whose range the texts do not read, so the check alone stops the script
        self.refused([("within 0.92 to 1.07: correct", "within 0.92 to 1.07: wrong")], "the predictions are not scored")
        self.refused([("outside 1.13 to 1.45: wrong", "outside 1.13 to 1.45: correct")], "the predictions are not scored")
        self.refused([("within 0.95 to 1.32: correct", "within 0.95 to 1.32: wrong")], "the predictions are not scored")

    def test_prediction_5_away_from_its_edge(self):
        self.refused([("| 0.9525 | 0.9399 to 0.9653", "| 0.9625 | 0.9399 to 0.9653")], "prediction 5 is not near its edge")

    def test_qwen36s_responses_not_the_longer(self):
        self.refused([("600 counted requests; tokens median 1268, 144 reached", "600 counted requests; tokens median 600, 144 reached")],
                     "Qwen3.6's responses are not the longer")

    def test_the_first_k_tokens_turning(self):
        self.refused([("- Q3: spec-mtpe-n2-u4897f07-mtp1207 against spec-mtpe-n2-u4897f07-qwen36: 0.7178",
                       "- Q3: spec-mtpe-n2-u4897f07-mtp1207 against spec-mtpe-n2-u4897f07-qwen36: 1.0178")],
                     "the first k tokens do not keep")

    def test_grades_not_the_runs(self):
        self.refused([("baseline-u4897f07-qwen36: GSM8K strict 60 and lenient 60 of 60, time per correct response 7.3 s and "
                       "7.3 s; HumanEval passed 6 of 60", "baseline-u4897f07-qwen36: GSM8K strict 60 and lenient 60 of 60, "
                       "time per correct response 7.3 s and 7.3 s; HumanEval passed 7 of 60")], "grades are not the run's")

    def test_a_failure_not_at_the_cap(self):
        self.refused_run(lambda r: {**r, "he_fail_cap": {**r["he_fail_cap"], A2_36: r["he_fail_cap"][A2_36] - 1}},
                         "a HumanEval failure is not a response cut at the cap")

    def test_qwen4s_code_reaching_the_cap_as_often(self):
        self.refused_run(lambda r: {**r, "code_cap": {**r["code_cap"], A3_4: 54}},
                         "Qwen3.6's code responses do not reach the cap more often")

    def test_a_gsm8k_miss_not_at_the_cap(self):
        self.refused_run(lambda r: {**r, "g8_miss_cap": {**r["g8_miss_cap"], A3_36: 11}}, "a GSM8K miss is not")

    def test_a_gsm8k_miss_elsewhere(self):
        def change(r):
            return {**r, "g8_miss": {**r["g8_miss"], A2_4: 1}, "g8_miss_cap": {**r["g8_miss_cap"], A2_4: 1}}
        with mock.patch.object(NRS, "facts", lambda rep, real=NRS.facts: (lambda f: {**f, "grades": {
                **f["grades"], A2_4: (48, 59, 60, 60, 60)}})(real(rep))):
            self.refused_run(change, "a GSM8K miss in another arm")

    def test_the_power_cap_otherwise(self):
        self.refused([("power cap in 2952 of 2967 samples", "power cap in 2900 of 2967 samples")],
                     "the power cap in the decode samples")
        self.refused([("power cap in 872 of 2712 samples", "power cap in 1872 of 2712 samples")],
                     "the power cap in the decode samples")

    def test_the_chains_otherwise(self):
        def change(r):
            ch = dict(r["chain"])
            k = "chain_npilot_20261215_192856"
            ch[k] = ch[k][:3] + (False,) + ch[k][4:]
            return {**r, "chain": ch}
        self.refused_run(change, "the chains' commits and ends")

    def test_a_scratch_directory_full(self):
        def change(r):
            ch = dict(r["chain"])
            k = "chain_npilot_20261215_215338"
            ch[k] = ch[k][:4] + (14000,)
            return {**r, "chain": ch}
        self.refused_run(change, "a scratch file system of under 1 GiB")

    def test_a_pilot_with_nvrm_lines(self):
        self.refused_run(lambda r: {**r, "nvrm": {**r["nvrm"], NRS.PILOT: 1}}, "the pilots' kernel logs")
        self.refused_run(lambda r: {**r, "oom": 2}, "the pilots' kernel logs")

    def erratum_refused(self, line2: str, why: str) -> None:
        real = (ROOT / NB.RECORD_REL).read_text(encoding="utf-8").split("\n")
        with self.assertRaises(SystemExit) as e:
            NRS.erratum("\n".join(real[:1] + [line2] + real[2:]).encode("utf-8"))
        self.assertIn(why, str(e.exception))

    def test_the_unchanged_record_gives_the_erratum(self):
        self.assertEqual(NRS.erratum((ROOT / NB.RECORD_REL).read_bytes()), NRS.erratum())

    def test_the_erratum_refuses_another_line_2(self):
        self.erratum_refused("Written by hand.", "line 2 of the build record does not name the script")

    def test_the_erratum_refuses_a_script_in_the_repository(self):
        self.erratum_refused(f"Written by {ROOT}/x/n_provenance.sh from command output on x.",
                             "the script line 2 names is in the repository")
        self.erratum_refused("Written by /elsewhere/n_builds.py from command output on x.",
                             "the script line 2 names is in the repository")

    def test_the_erratum_refuses_another_record(self):
        self.erratum_refused("Written by /elsewhere/other.sh from command output on y.",
                             "the build record is not the one the registration names")

    def test_a_wrapped_line_that_reads_as_a_list(self):
        with self.assertRaises(SystemExit) as e:
            NRS.para("x " * 39 + "2. y")
        self.assertIn("a wrapped line reads as Markdown", str(e.exception))
        self.assertEqual(NRS.para("x " * 37 + "420 W y").split("\n")[1], "420 W y")


if __name__ == "__main__":
    unittest.main()
