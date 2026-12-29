"""Phase P's results (`### Phase P results, ` in PREREGISTRATION.md) and the README's Phase P parts.

They are held to the run's committed report, analysis/p_report_p1_20261218_092059.md, which
analysis/p_report.py must reproduce byte for byte from the run's directory: every decimal in them is one
the report prints or the registration states, or one derived here from the run's files (some through
analysis/p_results.py's own computation, each of those held by a test of its own); that script prints every one of those texts, and each committed text is its output
byte for byte; the script stops, printing nothing, when the report's figures or the run's files do not fit a
sentence's words, and each such check has a test here.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import disclosures as DS  # noqa: E402
import r_results as RRS  # noqa: E402
import n_results as NRS  # noqa: E402
import p_predictions as PP  # noqa: E402
import p_report as PR  # noqa: E402
import p_results as PRS  # noqa: E402
import summary as SUM  # noqa: E402
from tests import documents as DOC  # noqa: E402

RESULTS = PRS.RESULTS
RUN = ROOT / "results" / "p1_20261218_092059"
PILOT = ROOT / PRS.PILOT
FIRST_PILOT = ROOT / PRS.FIRST_PILOT
REPORT = ROOT / "analysis" / "p_report_p1_20261218_092059.md"
CHAIN = ROOT / PRS.CHAIN
N_RUN = ROOT / "results" / "n1_20261216_103002"
PAGE, FOUND, INDEX = "docs/phases/p.md", "docs/findings.md", "docs/phases/README.md"
FOUND_LINK = f"(phases/p.md{PRS.ANCHOR})"
INDEX_LINK = f"(p.md{PRS.ANCHOR})"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
B1, M1, B0, M0 = PRS.B1, PRS.M1, PRS.B0, PRS.M0
B2, M2, B4, M4 = PRS.B2, PRS.M2, PRS.B4, PRS.M4
_CACHE: dict = {}


def prereg() -> str:
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def readme() -> str:
    """The front page and every document, one after another."""
    return DOC.everywhere()


def page() -> str:
    return "\n" + DOC.read(PAGE)


def report() -> str:
    return REPORT.read_text(encoding="utf-8")


def phase_p_section() -> str:
    """Phase P's section: from its heading to the next `## `, the cross-phase appendix that ends the file, which
    analysis/disclosures.py prints (tests/test_disclosures.py)."""
    text = prereg()
    rest = text[text.index("\n" + PP.HEADING + "\n") + 1:]
    j = rest.find("\n\n## ")
    return rest if j < 0 else rest[:j + 1]


def registration_part() -> str:
    s = phase_p_section()
    return s[:s.index("\n" + RESULTS)]


def results_part() -> str:
    s = phase_p_section()
    return s[s.index("\n" + RESULTS):]


def joined(text: str) -> str:
    return " ".join(text.split())


def readme_p_section(text: str) -> str:
    """Phase P's section on its page: from its heading to the next heading of level 1 or 2."""
    start = text.index("\n" + PRS.README_HEADING)
    ends = [i for i in (text.find("\n## ", start + 1), text.find("\n# ", start + 1)) if i > 0]
    return text[start:min(ends)] if ends else text[start:]


def records() -> dict:
    """{(arm, block): record} of the run, read here."""
    if "rec" not in _CACHE:
        _CACHE["rec"] = {}
        for f in sorted((RUN / "sq1").glob("*__rep*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            _CACHE["rec"][(r["arm"], r["repeat"])] = r
    return _CACHE["rec"]


def derived() -> set:
    """The decimals the texts carry that neither the report nor the registration prints: computed here from the
    run's files, and the families recomputed by analysis/p_results.py (`computed`), which TheDerived holds to the
    report's own functions and to the records."""
    rec = records()
    out = set()
    # the square's hours, from its first server's start to its last answer
    t0 = min(s["t_start_unix"] for r in rec.values() for s in r["servers"])
    t1 = max(max(x["t_end"] for x in r["rows"]) + r["servers"][-1]["wall_offset_end"] for r in rec.values())
    out.add(f"{(t1 - t0) / 3600:.2f}")
    # the crash bounds: 1 - 0.05 ** (1 / n) over the MTP arms' requests, all and at two and four in flight
    mtp = [x for (a, _), r in rec.items() if PR.is_mtp(a) for x in r["rows"]]
    fl = [x for (a, _), r in rec.items() if PR.is_mtp(a) and PR.level(a) > 1 for x in r["rows"]]
    out |= {f"{1 - 0.05 ** (1 / len(mtp)):.5f}", f"{1 - 0.05 ** (1 / len(fl)):.5f}"}
    out.add("0.05")             # the formula's own constant, 1 - 0.05^(1/n), which gives the registration's 0.139
    # the two loops' acceptance at two and four in flight
    for a, b in ((M2, 6), (M4, 3)):
        x = next(x for x in rec[(a, b)]["rows"] if x["tag"] == "dolly1294_classification")
        out.add(f"{x['timings']['draft_n_accepted'] / x['timings']['draft_n']:.2f}")
    # the gain at one in flight that F3 and F4 divide by, over each whole arm-run: tokens over first request sent
    # to last response, MTP over no speculation, the blocks' geometric mean
    def whole(arm, b):
        rows = rec[(arm, b)]["rows"]
        return sum(x["predicted_n"] for x in rows) / (max(x["t_end"] for x in rows) - min(x["t_start"] for x in rows))
    out.add(f"{math.exp(sum(math.log(whole(M1, k) / whole(B1, k)) for k in range(8)) / 8):.4f}")
    # the per-request rate as the report printed it before the fix: tokens per millisecond
    rep = report()
    for a in (B2, M2, B4, M4):
        v = re.search(rf"^- {re.escape(a)}: median ([0-9.]+) tok/s over", rep, re.M).group(1)
        out.add(f"{float(v) / 1000:.2f}")
    # the time: each arm's mean arm-run in minutes, the parts of a block, against the estimate's table
    est_text = (ROOT / "analysis" / "p_predictions_output.md").read_text(encoding="utf-8")
    table = est_text[est_text.index("\n## Time\n"):est_text.index("\nInputs: ")]
    out |= set(DECIMAL.findall(table))
    low = {lab: float(v) for lab, v in re.findall(r"^\| ([^|]+?) \| ([0-9.]+) \| [0-9.]+ \|$", table, re.M)}
    lab = {B1: "1 on none", M1: "1 on MTP", B0: "1 off none", M0: "1 off MTP", B2: "2 none", M2: "2 MTP",
           B4: "4 none", M4: "4 MTP"}
    mins = {}
    for (a, _), r in rec.items():
        mins.setdefault(a, []).append((max(x["t_end"] for x in r["rows"]) - min(x["t_start"] for x in r["rows"])) / 60)
    mins = {a: sum(v) / len(v) for a, v in mins.items()}
    out |= {f"{v:.2f}" for v in mins.values()}
    block = (t1 - t0) / 60 / 8
    rest = block - sum(mins.values())
    block_lo = float(re.search(r"A block takes ([0-9.]+) to", joined(registration_part())).group(1))
    out |= {f"{block:.1f}", f"{block_lo - block:.1f}", f"{rest:.1f}", f"{sum(low.values()):.1f}",
            f"{sum(low[lab[a]] - mins[a] for a in (B0, M0)):.2f}",
            f"{sum(low[lab[a]] - mins[a] for a in (B2, M2, B4, M4)):.2f}"}
    # the families recomputed (T1 without he123_code, F without the looping blocks): read from the script's own
    # output, which tests below compare with the report's functions
    return out | set(DECIMAL.findall(" ".join(json.dumps(v) for v in computed().values())))


def computed() -> dict:
    if "c" not in _CACHE:
        _CACHE["c"] = PRS.computed(RUN, run_facts())
    return _CACHE["c"]


def run_facts() -> dict:
    if "r" not in _CACHE:
        _CACHE["r"] = PRS.run_facts(RUN)
    return _CACHE["r"]


def known() -> set:
    return set(DECIMAL.findall(report())) | set(DECIMAL.findall(registration_part())) | derived()


def readme_committed() -> str:
    row = [x for x in DOC.read(INDEX).splitlines() if x.startswith(f"| [P]{INDEX_LINK} |")]
    text = DOC.read(FOUND)
    bullet = [b for b in text[text.index("\n## What it found"):].split("\n- ") if f"[P]{FOUND_LINK}" in b]
    assert len(row) == 1 and len(bullet) == 1, (row, bullet)
    return "\n".join([readme_p_section(page()), row[0], bullet[0]])


def texts() -> dict:
    if "t" not in _CACHE:
        _CACHE["t"] = PRS.texts(RUN, rf=run_facts(), cf=computed())
    return _CACHE["t"]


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
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "p_report.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=1800, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        self.assertEqual(p.stdout, REPORT.read_bytes())

    def test_the_pilot_ran_on_the_runs_commit(self):
        ctl = (RUN / "p_control_check.txt").read_text(encoding="utf-8").split()
        commit = re.search(r"^git: ([0-9a-f]{40}) 0 modified", (RUN / "env.txt").read_text(encoding="utf-8"), re.M).group(1)
        self.assertEqual((ctl[0], Path(ctl[1]).name), ("pass", PILOT.name))
        self.assertEqual(ctl[2:], ["pilot", "commit", commit, "run", "commit", commit])

    def test_the_compressed_all_results_is_the_64_records(self):
        # the runner's all_results.json, 130 MB, is committed gzipped (GitHub refuses a file past 100 MB), and no
        # analysis reads it; what is on disk beside it, untracked, is not this test's
        if (ROOT / ".git").exists():
            tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--", str(RUN / "sq1")], capture_output=True,
                                     text=True, check=True).stdout.split()
            self.assertIn(f"results/{RUN.name}/sq1/all_results.json.gz", tracked)
            self.assertNotIn(f"results/{RUN.name}/sq1/all_results.json", tracked)
        for f in sorted((ROOT / "analysis").glob("*.py")):
            with self.subTest(script=f.name):
                self.assertNotIn("all_results.json", f.read_text(encoding="utf-8"))
        allr = json.loads(gzip.decompress((RUN / "sq1" / "all_results.json.gz").read_bytes()).decode("utf-8"))
        self.assertEqual(sorted(json.dumps(x, sort_keys=True) for x in allr),
                         sorted(json.dumps(x, sort_keys=True) for x in records().values()))

    def test_the_grades_cover_the_counted_graded_requests(self):
        g = json.loads((RUN / "n_grade.json").read_text(encoding="utf-8"))
        self.assertEqual(len(g["graded"]), 1280)
        self.assertEqual({x["kind"] for x in g["graded"]}, {"gsm8k", "humaneval"})

    def test_the_chains_are_the_four_and_their_scripts(self):
        names = sorted(d.name for d in CHAIN.iterdir() if d.is_dir())
        self.assertEqual(names, ["chain_p1_20261218_092029", "chain_ppilot_20261217_222615",
                                 "chain_ppilot_20261218_040141", "chain_ppilot_20261218_080049"])
        for f in ("chain_ppilot.sh", "chain_p1_run.sh", "chain_g_common.sh", "README.txt"):
            self.assertTrue((CHAIN / f).is_file(), f)
        self.assertEqual((CHAIN / "chain_g_common.sh").read_bytes(),
                         (ROOT / "results" / "chain_n_20261215" / "chain_g_common.sh").read_bytes())
        for d in names:
            self.assertFalse((CHAIN / d / ".running").exists(), d)

    def test_the_first_pilot_failed_only_on_tasksets_list(self):
        ctl = (CHAIN / "chain_ppilot_20261218_040141" / "p_control.txt").read_text(encoding="utf-8")
        fails = re.findall(r"^- fails: (.*)$", ctl, re.M)
        self.assertEqual(len(fails), 4)
        self.assertTrue(all("-c ['0-7']" in x for x in fails))
        self.assertTrue(ctl.startswith("Phase P load pilot, pload_20261218_040141: fail\n"))


class TheResults(unittest.TestCase):
    """Phase P's results in PREREGISTRATION.md, held to the run's committed report."""

    def test_the_results_end_the_section_before_the_appendix_and_phase_q(self):
        self.assertEqual(prereg().count(RESULTS), 1)
        self.assertEqual(registration_part() + results_part(), phase_p_section())
        self.assertNotIn("\n## ", results_part())
        self.assertTrue(prereg().endswith("\n") and not prereg().endswith("\n\n"))
        app = DS.texts()["PREREGISTRATION.md, the cross-phase appendix"]
        # the appendix, then Phase Q's section, the next phase's
        self.assertEqual(prereg().count(phase_p_section() + "\n" + app + "\n\n## Phase Q: "), 1)

    def test_the_registration_is_unchanged_by_the_results(self):
        # the section's readers read the section, the results included: each reads what it reads without them
        got = (PR.PC.registered_floor(), PR.registered_predictions())
        self.assertIsNone(got[0][1])
        self.assertIsNotNone(got[1])
        without = re.sub(r"\s+", " ", registration_part())
        with mock.patch.object(PR.PC, "section", lambda: without):
            self.assertEqual((PR.PC.registered_floor(), PR.registered_predictions()), got)
        self.assertNotEqual(PR.PC.section(), without)
        self.assertNotIn(RESULTS, registration_part())

    def test_every_decimal_in_the_results_is_one_the_report_prints_the_registration_states_or_derived_here(self):
        self.assertEqual(sorted(set(DECIMAL.findall(joined(results_part()))) - known()), [])

    def test_the_results_fit_78_columns(self):
        # but the rows of the deviations' table, which Markdown reads only on one line each
        lines = results_part().splitlines()
        table = [x for x in lines if x.startswith("|")]
        self.assertEqual(len(table), 2 + 7)
        for line in lines:
            if line in table:
                continue
            with self.subTest(line=line[:40]):
                self.assertLessEqual(len(line), 78)

    def test_the_figures_the_coordinators_list_names_are_stated(self):
        res = joined(results_part())
        for words in ("under the registered estimate of 6.8 to 7.9 h; all 64 arm-runs and 6,400 requests ran",
                      "This does not show #33673 absent.", "only a per-request crash rate above 0.00094",
                      "depth 2 with thinking off on `he123_code` in all eight blocks, by the acceptance rule",
                      "It is not a loop: the same response of 490 tokens (computed, unregistered), ending at stop, in every block",
                      "without it T1 is 1.5008",
                      "One counted: the baseline at four in flight in block 0 on `dolly9377_brainstorming`",
                      "with block 0 left out they are 1.1877 (1.1787 to 1.1969) and 0.8669 (0.8601 to 0.8738)",
                      "F1 is 1.2255 (1.2194 to 1.2316) over 7 blocks, F2 1.1872",
                      "a unit of 17 characters, and at four in block 3, 20",
                      "(fixed in PR #69)", "(fixed in PR #70",
                      "tokens per millisecond labelled tok/s (0.11, 0.14, 0.08 and 0.10)",
                      "102 of 2,915, 176 of 2,326, 111 of 2,001 and 109 of 1,690 samples",
                      "106.50, 106.35 and 105.88 tok/s at two", "whose prompt, 775 and 774 tokens, is the longest",
                      "each a median over all 100 prompts' requests, not T's 92",
                      "the same as the arm's at one in flight: 2, 1, 0 and 1 of 100 prompts",
                      "The same in every block alone: 4, 2, 0 and 1 (computed, unregistered)", "`--\x00No".replace("\x00", " ") + " entries --`",
                      "128 reads over the 64 arm-runs, all at 420 W", "`telemetry.csv` has no power limit column",
                      "by the chain alone, at its start and its end, 420 W both times",
                      "A block's time here is the square's, from its first server's start to its last answer, "
                      "over its eight blocks: 44.6 min, against the estimate's 50.8, 6.2 min less",
                      "thinking-off arms took 3.10 min a block less than estimated",
                      "the four arms in flight 3.26 min less", "units of 35 and 34 characters",
                      "**The harness's reading of a rule changed after the verdicts were printed.**",
                      "None of them is registered, and every sentence that gives a computed measurement is marked "
                      "(computed, unregistered); dates, times of day, commits and the count of pilot chains, read from "
                      "the files, are not.",
                      "The registration (PR #67) merged at 2026-12-17T12:32:12Z, as GitHub records it (5a74060), "
                      "before the first pilot chain started at 22:26:15 on 2026-12-17 (+08:00).",
                      "the board's own readings through NVML (nvidia-smi), with no external meter",
                      "closed-loop at a fixed concurrency: each worker sends its next request when its last one ends; "
                      "it is neither MLPerf's Server scenario, with Poisson arrivals, nor its Offline one.",
                      "**Unregistered: loops the detector did not count.**",
                      "is not registered: it was written after the run, in 0c3e19e.",
                      "against 0.6080 and 0.6102 of all drafted tokens in their arms",
                      "Had the repeat rule read units of up to 20 characters, both MTP loops would have been collapses",
                      "by Collapse no F would have been judged, and predictions 5 to 7 would not have been scored",
                      "The verdicts stand by the rule as registered, units of 1 to 16 characters.",
                      "printed the families, the verdicts and the predictions in the same output as the two lines "
                      "below, and, by the operator's account, that output was read before any fix; no file records "
                      "when, since the fixes and the run's data were committed together in 0c3e19e.",
                      "No verdict or prediction reads either line.",
                      "the operator's agent session, which by the operator's session logs made no tool call during "
                      "the run and posted messages at 15:06:41 and 16:02:00, in answer to prompts the operator entered "
                      "(`docs/session_activity.json`). The host's journal shows 3 SSH logins of the owner's account "
                      "open during the run (`docs/host_journal.json`); what ran in them is not recorded.",
                      "The report at 546b380 prints the families, the verdicts and the predictions the same as the "
                      "committed report.",
                      "the power cap held in 201 of 5,681, 346 of 4,495, 435 of 7,726 and 423 of 6,516 samples",
                      "from 1918 MHz and 376 W to 1917 and 375",
                      "written before any data (e574dfa), read the four arms at one in flight alone",
                      "The sentence of the rule in Rules is unchanged since the registration's first commit, 76f2cab, "
                      "and the registration's text since its merge, 5a74060.",
                      "**Registered contingencies that did not arise.**",
                      "The estimate decided only the number of blocks, eight, before any data; no registered rule "
                      "changed because of the time.",
                      "`HOST_ACTIVITY.txt` found none of the processes it looks for outside the driver's tree",
                      "zeroed the clock offsets at 10:31:15 and restored them at 16:28:45",
                      "#### Deviations from Phase P's registration",
                      "a statement about the new file at depth 2 on Phase N's build", "None, as registered"):
            with self.subTest(words=words):
                self.assertIn(words, res)

    def test_the_readme_says_what_changed_after_and_the_unfavourable_reading_too(self):
        text = joined(readme_committed())
        for words in ("Two lines of the report and the harness's reading of one rule were changed, and five described "
                      "items added, after the verdicts were printed, and the longer-loop search is not registered;",
                      "Had the detector read units of up to 20 characters, both MTP loops would have counted and no F "
                      "would have been judged (unregistered).",
                      "a ratio of 1.0323, each gain over its own state's text."):
            with self.subTest(words=words):
                self.assertIn(words, text)
        # five: the items the results name as added
        added = re.search(r"each defined then: (.*?); none is judged", joined(results_part())).group(1)
        self.assertEqual(len(re.split(r", and |, ", added)), 5, added)

    def test_the_old_wordings_are_gone(self):
        res, text = joined(results_part()), joined(readme_committed())
        for words in ("The registration's text is unchanged since 76f2cab", "the registration's text, unchanged since",
                      "each is marked unregistered where it first appears", "nothing of one at one in flight",
                      "against their arms'", "that output was read before any fix; each fix came after it",
                      "before any change made after the run", "after the verdicts were printed and read |"):
            with self.subTest(words=words):
                self.assertNotIn(words, res + text)

    # every sentence that carries an unregistered mark, in the results subsection (its prose, the deviations' table
    # aside) and the README's Phase P section, in order: what is marked is exactly this
    MARKED = [
        'None of them is registered, and every sentence that gives a computed measurement is marked (computed, unregistered); dates, times of day, commits and the count of pilot chains, read from the files, are not.',
        'By the rule the registration applies to the pilot (20 requests without a crash rule out at 95 % only a rate above 0.139, 1 - 0.05^(1/n) for n requests), the 3,200 requests of the MTP arms rule out only a per-request crash rate above 0.00094, and the 1,600 at two and four in flight only one above 0.00187 (computed, unregistered).',
        "Each arm-run's power limit, nvidia-smi's `power.limit`, was read before and after it, 128 reads over the 64 arm-runs, all at 420 W (computed, unregistered); the limit the driver enforced was read by the chain alone, at its start and its end, 420 W both times; the `gpu_state` files record 420 W; `telemetry.csv` has no power limit column.",
        "A median is the report's: of an even count it can fall on a half, which the report's format rounds to the even integer, not half up as the predictions are scored; thinking off's 230 without speculation is such a median (half up, 231; computed, unregistered).",
        'The same in every block alone: 4, 2, 0 and 1 (computed, unregistered).',
        'Listed and not counted, as every collapse at one request in flight: depth 2 with thinking off on `he123_code` in all eight blocks, by the acceptance rule, 321 of 336 drafted tokens accepted in each block (the counts computed, unregistered).',
        'It is not a loop: the same response of 490 tokens (computed, unregistered), ending at stop, in every block, and in Phase N, with Qwen4\'s file at depth 2, it was the prompt of highest acceptance among requests that drafted at least 256 tokens (0.9048).',
        'It stays in family T; without it T1 is 1.5008 (1.4566 to 1.5464) over 91 prompts, faster (computed, unregistered).',
        'It finds two more loops to the cap in the MTP arms, both on `dolly1294_classification`: at two in flight in block 6, a unit of 17 characters, and at four in block 3, 20; they accepted 0.67 and 0.65 of their drafted tokens, against 0.6080 and 0.6102 of all drafted tokens in their arms (computed, unregistered).',
        'The baseline at four in flight holds 2 more, on the same prompt, in blocks 3 and 5, units of 35 and 34 characters (computed, unregistered).',
        "With every block that holds a loop, counted or not, in one of an F's arms left out, F1 is 1.2255 (1.2194 to 1.2316) over 7 blocks, F2 1.1872 (1.1742 to 1.2003) over 5, F3 0.8944 and F4 0.8664, each with its verdict unchanged (computed, unregistered).",
        'Had the repeat rule read units of up to 20 characters, both MTP loops would have been collapses (computed, unregistered).',
        "At one in flight 11 requests' first streamed token came later than 3 times the median, all at depth 2, 10 of them on `dolly40_summarization`, 6 with thinking off and 4 with it on, whose prompt, 775 and 774 tokens, is the longest, and the rest on `dolly6162_summarization`, the third longest (the prompts' lengths and the split computed, unregistered): prompt processing; none at two or four.",
        "Each request's own decode rate at two and four in flight printed tokens per millisecond labelled tok/s (0.11, 0.14, 0.08 and 0.10; computed, unregistered); it is now tokens per second.",
        "As `analysis/p_report.py` at 546b380 prints them on the run's directory, the power cap held in 201 of 5,681, 346 of 4,495, 435 of 7,726 and 423 of 6,516 samples (computed, unregistered); each sample now counts once in its arm-run, so the power cap holds in 102 of 2,915, 176 of 2,326, 111 of 2,001 and 109 of 1,690 samples (no speculation and depth 2 at two, then at four).",
        "The fix also changed the baseline's clock and power means at four in flight, from 1918 MHz and 376 W to 1917 and 375; the other arms' are the same as printed (computed, unregistered).",
        "**Time.** The square took 5.94 h from its first server's start to its last answer (computed, unregistered), under the registered estimate of 6.8 to 7.9 h; all 64 arm-runs and 6,400 requests ran.",
        "Thinking-off responses ran shorter than the estimate's low end assumed: a mean of 253 and 246 tokens without speculation and at depth 2, against Phase N's answers' 388 (computed, unregistered).",
        "A block's time here is the square's, from its first server's start to its last answer, over its eight blocks: 44.6 min, against the estimate's 50.8, 6.2 min less (computed, unregistered).",
        'The two thinking-off arms took 3.10 min a block less than estimated, 3.50 and 2.40 min an arm-run against 5.2 and 3.8, and the four arms in flight 3.26 min less, 6.08, 4.86, 4.18 and 3.53 min against 7.1, 5.7, 4.9 and 4.2 (no speculation and depth 2 at two, then at four); the two arms with thinking on at one in flight took 10.25 and 7.39 min, as estimated (10.3 and 7.4) (computed, unregistered).',
        "The rest of a block, the time between arm-runs, the servers' stops, starts and warm-ups, took 2.4 min, as estimated (2.4); the estimate's rows, each rounded, add to 51.0 min (computed, unregistered).",
        'No crash in 3,200 requests of the MTP arms rules out at 95 % only a per-request rate above 0.00094 (unregistered), so it does not show #33673 absent.',
        'Without the blocks that hold loops F1 is 1.2255 over 7 blocks and F2 1.1872 over 5 (unregistered), the same verdicts.',
        'Had the detector read units of up to 20 characters, both MTP loops would have counted and no F would have been judged (unregistered).',
        'The square took 5.94 h (unregistered), under the registered 6.8 to 7.9 h.',
    ]

    @staticmethod
    def marked(text: str) -> list[str]:
        out = []
        for para_ in text.split("\n\n"):
            if para_.startswith(("|", "#")):
                continue
            for sent in re.split(r"(?<=[.])\s+(?=[A-Z*`(\[])", " ".join(para_.split())):
                if "unregistered)" in sent:
                    out.append(sent)
        return out

    def test_the_marked_sentences_are_exactly_these(self):
        res = results_part()
        got = self.marked(res[:res.index(PRS.DEVIATIONS)]) + self.marked(readme_p_section(page()))
        self.assertEqual(got, self.MARKED)

    def test_every_sentence_that_gives_a_computed_figure_is_marked(self):
        # a figure is computed when neither the report nor the registration gives it; times of day, dates, commits,
        # code spans and the deviations' table (whose cells say what each is) aside
        def nums(x: str) -> set:
            x = re.sub(r"`[^`]*`", "", x)
            x = re.sub(r"\b[0-9a-f]{7}\b|\d{4}-\d\d-\d\d(T\d\d:\d\d:\d\dZ)?|\d\d:\d\d:\d\d|[+-]\d\d:\d\d", "", x)
            return {m.replace(",", "") for m in re.findall(r"(?<![\w.#-])\d[\d,]*(?:\.\d+)?(?!\w)", x)}
        known = nums(report()) | nums(registration_part())
        body = results_part()[:results_part().index(PRS.DEVIATIONS)]
        unmarked = []
        for para_ in body.split("\n\n")[1:]:
            for sent in re.split(r"(?<=[.;:])\s+(?=[A-Z*`(])", " ".join(para_.split())):
                if nums(sent) - known and not re.search(r"unregistered|not registered", sent):
                    unmarked.append(sent)
        self.assertEqual(unmarked, [])
        # and those a review named, whatever the report happens to print
        for words in ("128 reads over the 64 arm-runs, all at 420 W (computed, unregistered)",
                      "a mean of 253 and 246 tokens", "10 of them on", "3.10 min a block less", "add to 51.0 min"):
            sent = next(x for x in re.split(r"(?<=[.])\s+", joined(results_part())) if words in x)
            self.assertIn("computed, unregistered)", sent, words)

    def test_the_power_limit_read_around_each_arm_run_is_not_called_the_enforced_one(self):
        # the runner reads power.limit before and after each arm-run (GPU_FIELDS); only the chain reads the enforced
        # limit, at its start and its end
        for where, text in (("results", joined(results_part())), ("README", joined(readme_committed()))):
            for clause in re.split(r";|\. ", text):
                with self.subTest(where=where, clause=clause[:50]):
                    self.assertFalse("enforced" in clause and re.search(r"\b128\b|each arm-run|every arm-run", clause))

    def test_no_host_name_address_or_scratch_path(self):
        text = results_part() + "\n".join(v for k, v in texts().items() if k.split(", ", 1)[0] in DOC.DOCS)
        self.assertIsNone(re.search(r"debian|\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|/tmp/|/home/", text))


class TheDerived(unittest.TestCase):
    """The figures the script computes beyond the report, against the report's own functions."""

    def test_the_families_with_nothing_more_left_out_are_the_reports(self):
        c, rep = computed(), report()
        for k in ("F1", "F2", "F3", "F4"):
            self.assertIn(f"| {k}: ", rep)
            self.assertRegex(rep, rf"\n\| {k}: .*? \| - \| 8 \| {re.escape(c[k]['same'])} \|")
        self.assertRegex(rep, rf"\n\| T1: .*? \| 92 \| 8 \| {re.escape(c['T1'])} \|")

    def test_the_loops_past_the_unit(self):
        got = run_facts()["loops"]
        self.assertEqual(sorted((a, b, t, u) for a, b, t, u in got if PR.is_mtp(a)),
                         [(M2, 6, "dolly1294_classification", 17), (M4, 3, "dolly1294_classification", 20)])
        self.assertEqual(sorted((a, b, t, u) for a, b, t, u in got if not PR.is_mtp(a)),
                         [(B4, 3, "dolly1294_classification", 35), (B4, 5, "dolly1294_classification", 34)])

        # recomputed here without a regular expression: the least unit u of 17 to 64 characters whose repeat
        # covers 256 or more, as a run of u * (ceil(256 / u) - 1) positions each equal to the one u before it, in
        # each response, as `loops` reads every one, that holds no loop the registered rule reads
        def period(text: str, u: int) -> bool:
            run, want = 0, u * (-(-PP.RUN_CHARS // u) - 1)
            for j in range(u, len(text)):
                run = run + 1 if text[j] == text[j - u] else 0
                if run >= want:
                    return True
            return False
        mine = []
        for (a, b), r in records().items():
            for x in r["rows"]:
                text = PP.tail((x.get("reasoning_content") or "") + (x.get("content") or ""), x["predicted_n"])
                if PP.repeat_unit(text) is None:
                    u = next((u for u in range(PP.UNIT_MAX + 1, PRS.LOOP_MAX + 1) if period(text, u)), None)
                    if u is not None:
                        mine.append((a, b, x["tag"], u))
        self.assertEqual(sorted(got), sorted(mine))
        # the blocks left out: F1's arms block 6, F2's blocks 0, 3 and 5
        c = computed()
        self.assertEqual(c["F1"]["blocks"], [0, 1, 2, 3, 4, 5, 7])
        self.assertEqual(c["F2"]["blocks"], [1, 2, 4, 6, 7])
        # the registered rule finds none of them but the counted one: its unit is 16 characters or fewer
        rec = records()
        for a, b, t, _ in got:
            x = next(x for x in rec[(a, b)]["rows"] if x["tag"] == t)
            text = (x.get("reasoning_content") or "") + (x.get("content") or "")
            self.assertIsNone(PP.repeat_unit(PP.tail(text, x["predicted_n"])), (a, b, t))

    def test_the_families_without_the_looping_blocks_from_the_records(self):
        # recomputed from each record's own window and whole rates (the runner's `full_load_window` and
        # `aggregate`), the per-block log ratios' mean over the blocks kept
        rec, c = records(), computed()

        def lr(a, b, whole=False):
            r = rec[(a, b)]
            return math.log(r["aggregate"]["tok_s"] if whole else r["full_load_window"]["rate"])
        one = {b: lr(M1, b, True) - lr(B1, b, True) for b in range(8)}
        for k, m, ref in (("F1", M2, B2), ("F2", M4, B4), ("F3", M2, B2), ("F4", M4, B4)):
            with self.subTest(k=k):
                bl = c[k]["blocks"]
                v = [lr(m, b) - lr(ref, b) - (one[b] if k in ("F3", "F4") else 0) for b in bl]
                self.assertEqual(f"{math.exp(sum(v) / len(v)):.4f}", c[k]["m"])
                v = [lr(m, b) - lr(ref, b) - (one[b] if k in ("F3", "F4") else 0) for b in range(8)]
                self.assertEqual(f"{math.exp(sum(v) / len(v)):.4f}", c[k]["same"])

    def test_he123_code_was_phase_ns_highest_acceptance_and_the_text_differs_between_blocks(self):
        best = []
        for f in sorted((N_RUN / "sq1").glob(f"{M1}__rep*.json")):
            for x in json.loads(f.read_text(encoding="utf-8"))["rows"]:
                t = x.get("timings") or {}
                if (t.get("draft_n") or 0) >= 256:
                    best.append((t["draft_n_accepted"] / t["draft_n"], x["tag"]))
        self.assertEqual(max(best)[1], "he123_code")
        self.assertEqual(run_facts()["n_best"], {"he123_code"})
        rec = records()
        tags = sorted({x["tag"] for x in rec[(B1, 0)]["rows"]})

        def text(a, b, t):
            x = next(x for x in rec[(a, b)]["rows"] if x["tag"] == t)
            return ((x.get("reasoning_content") or ""), (x.get("content") or ""))
        want = {a: sum(len({text(a, b, t) for b in range(8)}) == 1 for t in tags) for a in (B2, M2, B4, M4)}
        self.assertEqual(run_facts()["same_blocks"], want)

    def test_each_arms_minutes_are_its_first_requests_start_to_its_last_answer(self):
        got = run_facts()["arm_min"]
        for a in (B1, M1, B0, M0, B2, M2, B4, M4):
            v = [(max(x["t_end"] for x in r["rows"]) - min(x["t_start"] for x in r["rows"])) / 60
                 for (arm, _), r in records().items() if arm == a]
            self.assertEqual(len(v), 8)
            self.assertAlmostEqual(got[a], sum(v) / 8, places=9)

    def test_the_power_limit_reads_and_the_chains_enforced_limit(self):
        r = run_facts()
        fields = json.loads((RUN / "sq1" / "manifest.json").read_text(encoding="utf-8"))["gpu_fields"].split(",")
        self.assertEqual(fields[10], "power.limit")
        reads = {x[k].split(",")[10].strip() for x in records().values() for k in ("gpu_before", "gpu_after")}
        self.assertEqual((r["limits"], r["limit_reads"]), (sorted(reads), 128))
        self.assertEqual(r["limits"], ["420.00 W"])
        self.assertEqual(r["enforced"], [("420", "start"), ("420", "after_p1")])

    def test_he123_code_without_it(self):
        c = computed()
        self.assertEqual((c["T1_he"]["m"], c["T1_he"]["prompts"], c["T1_he"]["v"]), ("1.5008", 91, "faster"))

    def test_a_wider_unit_finds_what_the_registered_one_does_not(self):
        # known positive and negative for the wider search
        def row(text):
            return {("a", 0, "t"): {"predicted_n": 100, "reasoning_content": text, "content": ""}}
        with mock.patch.object(PR, "ARMS", ("a",)):
            self.assertEqual(PRS.loops(row("x" * 10 + "Also \"Beyond\"?! \n" * 20)), [("a", 0, "t", 17)])
            self.assertEqual(PRS.loops(row("abcdefghijklmnopqrstuvwxyz" * 3)), [])
            self.assertEqual(PRS.loops(row("ab" * 200)), [])          # the registered rule's, not counted twice


class TheReadme(unittest.TestCase):

    def test_every_decimal_in_the_readmes_phase_p_parts_is_one_the_report_prints_or_derived_here(self):
        self.assertEqual(sorted(set(DECIMAL.findall(joined(readme_committed()))) - known()), [])

    def test_the_section_fits_78_columns_and_the_row_names_its_anchor(self):
        t = texts()
        for line in DOC.as_written(t["docs/phases/p.md, the Phase P section"], PAGE).splitlines():
            self.assertLessEqual(len(line), 78)
        self.assertTrue(t["docs/phases/README.md, the row of phases"].startswith(f"| [P]{INDEX_LINK} |"))
        self.assertIn(f"[P]{FOUND_LINK}", t["docs/findings.md, what it found"])

    def test_the_row_says_what_the_decision_says(self):
        row = [x for x in DOC.read(INDEX).splitlines() if x.startswith(f"| [P]{INDEX_LINK} |")][0]
        self.assertIn("The new file at depth 2 on Phase N's build; no setting changes.", row)


class TheTexts(unittest.TestCase):
    """analysis/p_results.py prints every part that states Phase P's results; each committed part is that
    text byte for byte, in its place."""

    def test_the_script_runs_and_prints_each_text(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "p_results.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=900, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        self.assertEqual(p.stdout.decode("utf-8"), "".join(f"<!-- {k} -->\n{v}\n\n" for k, v in texts().items()))

    def test_the_results_subsection_is_the_scripts(self):
        self.assertEqual(results_part(), "\n" + texts()["PREREGISTRATION.md, the results"] + "\n")

    def test_the_readme_section_is_the_scripts(self):
        # the page is the printed section and nothing else
        self.assertEqual(DOC.read(PAGE), texts()["docs/phases/p.md, the Phase P section"] + "\n")
        self.assertEqual(readme_p_section(page()), page())

    def test_the_paragraph_on_its_limits_keeps_the_settings_that_stand(self):
        # the paragraph the residuals' deviations and the README audit both wrote to ends on both: the link to the
        # deviations and the settings then for thinking off and requests in flight, which Phase P did not run and
        # Phase R moved later
        paras = [x for x in readme_p_section(page()).split("\n\n") if x.startswith("These are statements about")]
        self.assertEqual(len(paras), 1)
        para_ = " ".join(paras[0].split())
        self.assertIn("list each. No setting changed with this phase: the settings then for thinking off and requests "
                      "in flight, the old file at depth 1, were not run here. Phase R later moved thinking off, and two "
                      "and four requests in flight, to the new file at depth 2 "
                      "([report](../../analysis/r_report_r1_20261227_091754.md)).", para_)

    def test_each_part_stands_where_it_belongs(self):
        import q_results as QR
        t, nt = texts(), NRS.texts(N_RUN)
        qt = QR.texts(ROOT / "results" / "q1_20261224_162816")
        self.assertEqual(DOC.read(INDEX).count(nt["docs/phases/README.md, the row of phases"] + "\n"
                                               + t["docs/phases/README.md, the row of phases"] + "\n"
                                               + qt["docs/phases/README.md, the row of phases, Phase Q"] + "\n"
                                               + RRS.texts()["docs/phases/README.md, the row of phases, Phase R"] + "\n"), 1)
        self.assertEqual(DOC.read(FOUND).count(nt["docs/findings.md, what it found"] + "\n"
                                               + t["docs/findings.md, what it found"] + "\n- "), 1)
        self.assertEqual(len(t), 4)

    def test_no_other_readme_part_names_phase_p(self):
        text = DOC.docs_and_licence()
        # analysis/k_results.py's parts that count Phase P's requests at stock clocks and its arms with thinking
        # off, the status line, analysis/j_results.py's sessions, which name Phase P's T2, and Phase R's parts,
        # which compare with Phase P, are held by their own tests
        import j_results as JRS
        import k_results as KRS
        import r_results as RRS
        kt, jt = KRS.texts(ROOT / "results" / "k1_20261214_155230"), JRS.texts(ROOT / "results" / "j1_20261213_055404")
        for block in (list(texts().values()) + list(DS.texts().values()) + list(SUM.texts().values())
                      + list(RRS.texts().values())
                      + [kt["docs/crashes.md, the crashes"], kt["docs/limitations.md, not covered: prompts"],
                         kt["docs/findings.md, the status"], jt["docs/limitations.md, not covered: sessions"]]):
            text = text.replace(block, "")
        for marker in ("Phase P", "[P](", "(#p-", "(p.md", "/p.md", "p1_2026", "pload_2026", "think0", "2026-12-18"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, text)


class TheTextsRefuse(unittest.TestCase):
    """analysis/p_results.py stops when the report's figures or the run's files do not fit its words."""

    def refused(self, pairs: list[tuple[str, str]], why: str) -> None:
        rep = report()
        for old, new in pairs:
            self.assertEqual(rep.count(old), 1, old)
            rep = rep.replace(old, new)
        with self.assertRaises(SystemExit) as e:
            PRS.texts(RUN, rep, rf=run_facts(), cf=computed())
        self.assertIn(why, str(e.exception))

    def test_a_gain_at_one_that_f3_and_f4_were_not_taken_over(self):
        line = re.search(r"^- sq1 spec-mtpe-n2-u4897f07-mtp1207 rep0: full .*$", report(), re.M).group()
        self.refused([(line, re.sub(r"whole [0-9.]+ tok/s", "whole 199.99 tok/s", line))],
                     "F3 and F4 are not F1 and F2 over the gain at one in flight")

    def test_f3_and_f4_over_another_rate_at_one_in_flight(self):
        rep = report()
        rows_ = re.findall(r"^\| F[34]: .*$", rep, re.M)
        self.assertEqual(len(rows_), 2)
        self.refused([(rows_[0], rows_[0].replace(", the whole arm-run's rate at one in flight |", " |"))],
                     "F3 and F4 are not over the whole arm-run's rate at one in flight")

    def test_the_driver_started_at_the_chains_first_line(self):
        self.refused_run(lambda r: {**r, "p1_start": r["chain"]["chain_p1_20261218_092029"][0]},
                         "the chain's `p1 (try 1) start` is not the run directory's stamp")

    def test_the_manifest_of_another_commit(self):
        self.refused_run(lambda r: {**r, "manifest_runner": ("0" * 40, r["manifest_runner"][1])},
                         "the manifest's harness commit is not the run's")

    def test_a_report_without_the_runners_note_under_its_title(self):
        self.refused([("- the runner that ran is not byte-identical to bench/retest_runner.py in this tree\n", "")],
                     "the line under the report's title is not the runner's note")

    def test_a_median_printed_half_up(self):
        self.refused_run(lambda r: {**r, "half_medians": {}}, "thinking off's median without speculation")

    def refused_run(self, change, why: str) -> None:
        with self.assertRaises(SystemExit) as e:
            PRS.texts(RUN, rf=change(dict(run_facts())), cf=computed())
        self.assertIn(why, str(e.exception))

    def refused_computed(self, change, why: str) -> None:
        with self.assertRaises(SystemExit) as e:
            PRS.texts(RUN, rf=run_facts(), cf=change(dict(computed())))
        self.assertIn(why, str(e.exception))

    def test_the_unchanged_inputs_are_printed(self):
        self.assertEqual(PRS.texts(RUN, report(), rf=run_facts(), cf=computed()), texts())

    def test_a_report_of_another_run(self):
        self.refused([("# Phase P, p1_20261218_092059:", "# Phase P, p1_20261218_092060:")], "the report is of another run")

    def test_a_run_without_verdicts(self):
        self.refused([("\n## Arm-runs\n", "\nNo verdicts: x\n\n## Arm-runs\n")], "the report gives no verdicts")

    def test_an_arm_run_not_counted_or_retried(self):
        self.refused([("6400 of 6400", "6399 of 6400")], "not every arm-run counted")
        self.refused([("after both retry rounds: 0", "after both retry rounds: 1")], "not every arm-run counted")
        self.refused([("baseline-u4897f07-mtp1207-c2 0, spec", "baseline-u4897f07-mtp1207-c2 1, spec")],
                     "not every arm-run counted")
        self.refused_run(lambda r: {**r, "retries": ["x\n", ""]}, "not every arm-run counted")

    def test_a_crash_or_an_xid_line(self):
        self.refused([("- baseline-u4897f07-mtp1207-c4: P 0, D 0, O 0", "- baseline-u4897f07-mtp1207-c4: P 0, D 1, O 0")],
                     "a crash or an Xid line")
        self.refused([("Every Xid line in kernel.log: 0", "Every Xid line in kernel.log: 1")], "a crash or an Xid line")

    def test_the_crash_rule_failing(self):
        self.refused([("p 1.0000: not failing; of its own, 0 with the kernel log unreadable\n- spec-mtpe-n2-u4897f07-mtp1207-c4",
                       "p 1.0000: FAILING; of its own, 0 with the kernel log unreadable\n- spec-mtpe-n2-u4897f07-mtp1207-c4")],
                     "an arm fails the crash rule")

    def test_the_known_negative(self):
        self.refused([("- holds: 0 of 400", "- holds: 1 of 400")], "the known negative")

    def test_a_verdict_otherwise(self):
        self.refused([("| 1.5037 | 1.4594 to 1.5495 (98.33 %) | 91.3 | faster |",
                       "| 1.5037 | 0.9594 to 1.5495 (98.33 %) | 91.3 | not shown |")], "T1 or T2 not faster")
        self.refused([("| 1.0323 | 1.0155 to 1.0494 (98.33 %) | 92.6 | larger |",
                       "| 1.0323 | 0.9155 to 1.0494 (98.33 %) | 92.6 | not shown |")], "T3 not larger")
        self.refused([("| 1.1873 | 1.1797 to 1.1949 (98.75 %) | 7.0 | faster |",
                       "| 1.1873 | 0.9797 to 1.1949 (98.75 %) | 7.0 | not shown |")], "F1 or F2 not faster")
        self.refused([("| 0.8942 | 0.8908 to 0.8976 (98.75 %) | 7.0 | smaller |",
                       "| 0.8942 | 0.8908 to 1.0976 (98.75 %) | 7.0 | not shown |")], "F3 or F4 not smaller")

    def test_a_comparison_losing_a_prompt_or_block(self):
        self.refused([("against baseline-u4897f07-mtp1207-think0 | 92 | 8 |", "against baseline-u4897f07-mtp1207-think0 | 91 | 8 |")],
                     "a comparison lost a prompt or block")

    def test_the_decision_line_otherwise(self):
        self.refused([("the README reports each verdict as a statement about the new file at depth 2 on this build",
                       "the README reports each verdict")], "the report's Decision line")

    def test_a_prediction_scored_otherwise(self):
        self.refused([("- 6, F4 below 1: smaller: correct", "- 6, F4 below 1: smaller: wrong")], "the predictions are not scored")
        self.refused([("within 1.42 to 1.51: correct", "within 1.42 to 1.51: wrong")], "the predictions are not scored")

    def test_a_prompt_left_out_for_another_reason(self):
        self.refused([("  - dolly4294_closed_qa: baseline-u4897f07-mtp1207-think0: fewer than 32 tokens (rep0 30,",
                       "  - dolly4294_closed_qa: baseline-u4897f07-mtp1207-c2: fewer than 32 tokens (rep0 30,")],
                     "a prompt left out of family T for another reason")

    def test_the_square_not_under_the_estimate(self):
        self.refused_run(lambda r: {**r, "hours": 6.9}, "the square did not take less")
        self.refused_run(lambda r: {**r, "think0_mean": {**r["think0_mean"], M0: 400.0}}, "thinking-off responses not shorter")

    def test_the_mtp_requests_the_kernel_log_and_the_limit(self):
        self.refused_run(lambda r: {**r, "mtp_n": 3199}, "the MTP arms' requests")
        self.refused_run(lambda r: {**r, "kernel": "Dec 18 NVRM: Xid 109\n"}, "the run's kernel log holds entries")
        self.refused_run(lambda r: {**r, "limits": ["420.00 W", "350.00 W"]}, "the power limit around the arm-runs")
        self.refused_run(lambda r: {**r, "enforced": [("420", "start")]}, "the power limit around the arm-runs")

    def test_the_collapses_otherwise(self):
        self.refused([("- sq1 spec-mtpe-n2-u4897f07-mtp1207-think0 rep7 he123_code: acceptance: at one in flight, listed\n", "")],
                     "he123_code's collapses are not one in every block")
        self.refused([("dolly9377_brainstorming: repeat, unit 'so \"SIS\"? \\n\\nAl': counted",
                       "dolly9377_brainstorming: repeat, unit 'so \"SIS\"? \\n\\nAl': the model's own loop, listed")],
                     "the counted collapse is not")
        self.refused_run(lambda r: {**r, "he": {**r["he"], "ends": {"length"}}}, "he123_code's response")
        self.refused_run(lambda r: {**r, "n_best": {"dolly1_x"}}, "he123_code's response")
        self.refused_run(lambda r: {**r, "he": {**r["he"], "drafted": {1000}}}, "he123_code does not meet the acceptance rule")
        key = (B4, 0, "dolly9377_brainstorming")
        self.refused_run(lambda r: {**r, "rows_of": {**r["rows_of"], key: {**r["rows_of"][key], "predicted_n": 2047}}},
                         "the counted collapse did not run to the cap")

    def test_the_loops_otherwise(self):
        self.refused_run(lambda r: {**r, "loops": r["loops"] + [(M1, 0, "x", 20)]}, "a loop past the unit at one in flight")
        self.refused_run(lambda r: {**r, "loops": [(a, 5 if a == M2 else b, t, u) for a, b, t, u in r["loops"]]},
                         "the loops past the unit")
        key = (M2, 6, "dolly1294_classification")
        self.refused_run(lambda r: {**r, "rows_of": {**r["rows_of"], key: {**r["rows_of"][key], "predicted_n": 900}}},
                         "did not loop to the cap")
        self.refused_computed(lambda c: {**c, "F2": {**c["F2"], "v": "not shown"}}, "F2 without the looping blocks")
        self.refused_computed(lambda c: {**c, "F3": {**c["F3"], "same": "0.8943"}}, "F3 without the looping blocks")
        self.refused_computed(lambda c: {**c, "T1_he": {**c["T1_he"], "prompts": 92}}, "T1 without he123_code")

    def test_the_slow_first_tokens_otherwise(self):
        self.refused([("- at 2 in flight: median 147.2 ms; 0 later", "- at 2 in flight: median 147.2 ms; 1 later")],
                     "the slow first tokens")
        self.refused_run(lambda r: {**r, "prompt_n": list(reversed(r["prompt_n"]))}, "the slow first tokens")
        self.refused_run(lambda r: {**r, "prompt_n_off": list(reversed(r["prompt_n_off"]))}, "by thinking state")

    def test_an_arm_that_did_not_count_every_prompt(self):
        self.refused_run(lambda r: {**r, "counted": [799, 800]}, "did not count every prompt")

    def test_f2_without_the_looping_blocks_reading_block_0(self):
        self.refused_computed(lambda c: {**c, "F2": {**c["F2"], "blocks": [0, *c["F2"]["blocks"]]}},
                              "still reads block 0")

    def test_another_session_record_of_the_run(self):
        real = PRS.DS.sessions()
        for change in ({"session_calls": {"measurement": {"n": 1}}}, {"unprompted_texts": ["12-18 15:06:41"]}):
            with self.subTest(change=change):
                self.refused_session(real, change)

    def test_a_record_without_the_runs_messages(self):
        self.refused_session(PRS.DS.sessions(), {"session_texts": []})

    def refused_session(self, real: dict, change: dict) -> None:
        with mock.patch.object(PRS.DS, "sessions", return_value={**real, RUN.name: {**real[RUN.name], **change}}):
            with self.assertRaises(SystemExit) as e:
                PRS.texts(RUN, rf=run_facts(), cf=computed())
        self.assertIn("the session's record of the run", str(e.exception))

    def test_one_ssh_login_in_the_run(self):
        real = PRS.DS.journal()
        one = {**real, RUN.name: {**real[RUN.name], "logins": real[RUN.name]["logins"][:1]}}
        with mock.patch.object(PRS.DS, "journal", return_value=one):
            with self.assertRaises(SystemExit) as e:
                PRS.texts(RUN, rf=run_facts(), cf=computed())
        self.assertIn("SSH logins are not more than one", str(e.exception))

    def test_the_time_against_the_estimate_otherwise(self):
        self.refused_run(lambda r: {**r, "arm_min": {**r["arm_min"], B2: 7.5}}, "the arm-runs' time against the estimate")
        self.refused_run(lambda r: {**r, "arm_min": {**r["arm_min"], B1: 11.0}}, "the arm-runs' time against the estimate")
        self.refused_run(lambda r: {**r, "hours": r["hours"] + 0.2}, "the arm-runs' time against the estimate")

    def test_a_square_of_other_than_eight_blocks(self):
        with mock.patch.object(PR, "REPEATS", 7):
            with self.assertRaises(SystemExit) as e:
                PRS.texts(RUN, rf=run_facts(), cf=computed())
        self.assertIn("the square does not have the eight blocks the text names", str(e.exception))

    def test_the_baselines_loops_otherwise(self):
        self.refused_run(lambda r: {**r, "loops": r["loops"] + [(B2, 1, "dolly1294_classification", 30)]},
                         "the loops past the unit are not four on one prompt")
        self.refused_run(lambda r: {**r, "loops": [(a, b, "dolly1_x" if a == B4 and b == 3 else t, u)
                                                   for a, b, t, u in r["loops"]]},
                         "the loops past the unit are not four on one prompt")

    def test_the_text_the_same_in_every_block(self):
        self.refused_run(lambda r: {**r, "same_blocks": {**r["same_blocks"], B2: 50}}, "the same in every block")

    def test_the_chains_otherwise(self):
        def change(r, k, i, v):
            ch = dict(r["chain"])
            ch[k] = ch[k][:i] + (v,) + ch[k][i + 1:]
            return {**r, "chain": ch}
        self.refused_run(lambda r: {**r, "chain": {k.replace("222615", "222616"): v for k, v in r["chain"].items()}},
                         "the chains are not the four")
        self.refused_run(lambda r: change(r, "chain_ppilot_20261217_222615", 3, False), "the chains' commits and ends")
        self.refused_run(lambda r: change(r, "chain_ppilot_20261218_040141", 4, 0), "the chains' commits and ends")
        self.refused_run(lambda r: change(r, "chain_ppilot_20261218_080049", 1, "0" * 40), "the chains' commits and ends")
        self.refused_run(lambda r: {**r, "refused_tests": r["refused_tests"][:1]}, "did not fail two tests")
        self.refused_run(lambda r: {**r, "first_other": ["x"]}, "the first pilot's control failed otherwise")
        self.refused_run(lambda r: {**r, "control": ["fail"] + r["control"][1:]}, "the run's control is not a pass")
        self.refused_run(lambda r: {**r, "nvrm": {**r["nvrm"], PRS.PILOT: 1}}, "a pilot's kernel log")

    def test_the_registrations_figures(self):
        text = prereg().replace("\n" + PP.HEADING + "\n", "\n" + PP.HEADING + "\n\nA block takes 50.8 to 59.5 min "
                                "and the run 6.8 to 7.9 h.\n", 1)
        with mock.patch.object(Path, "read_text", lambda self, encoding=None, t=text, o=Path.read_text:
                               t if self.name == "PREREGISTRATION.md" else o(self, encoding=encoding)):
            with self.assertRaises(SystemExit) as e:
                PRS.registered()
        self.assertIn("times, not once", str(e.exception))
        text = prereg().replace("per-request crash rate above 0.139, so", "per-request crash rate above 0.140, so", 1)
        self.assertNotEqual(text, prereg())
        with mock.patch.object(Path, "read_text", lambda self, encoding=None, t=text, o=Path.read_text:
                               t if self.name == "PREREGISTRATION.md" else o(self, encoding=encoding)):
            with self.assertRaises(SystemExit) as e:
                PRS.registered()
        self.assertIn("the registration's pilot bound", str(e.exception))
        self.assertEqual(f"{PRS.bound(20):.3f}", "0.139")

    def test_the_estimates_table_otherwise(self):
        orig = Path.read_text
        for old, new, why in (("| 2 MTP | 5.7 | 5.7 |\n", "| 2 MTP | 5.7 | 5.7 |\n| 1 none | 1.0 | 1.0 |\n",
                               "the estimate's table is not one row an arm"),
                              ("| stop, start and warm-up, 8 arm-runs | 2.4 | 2.4 |",
                               "| stop, start and warm-up, 8 arm-runs | 2.4 | 2.4 |\n"
                               "| stop, start and warm-up, 8 arm-runs | 2.5 | 2.5 |",
                               "the estimate's table has no one row for the stops and starts")):
            text = (ROOT / "analysis" / "p_predictions_output.md").read_text(encoding="utf-8")
            self.assertEqual(text.count(old), 1)
            text = text.replace(old, new)
            with self.subTest(why=why), mock.patch.object(
                    Path, "read_text", lambda self, encoding=None, t=text: t if self.name == "p_predictions_output.md"
                    else orig(self, encoding=encoding)):
                with self.assertRaises(SystemExit) as e:
                    PRS.registered()
                self.assertIn(why, str(e.exception))

    def test_the_deviations_otherwise(self):
        def tel(c, arm, i, v):
            ot = dict(c["old_tel"])
            ot[arm] = ot[arm][:i] + (v,) + ot[arm][i + 1:]
            return {**c, "old_tel": ot}
        self.refused_computed(lambda c: tel(c, B1, 0, c["old_tel"][B1][0] + 1), "the old telemetry is not the new")
        self.refused_computed(lambda c: tel(c, M4, 1, 1690), "the old telemetry is not the new")
        self.refused_computed(lambda c: tel(c, B2, 2, "1900"), "the telemetry fix did not change the baseline's means")
        self.refused_computed(lambda c: tel(tel(c, B4, 2, "1917"), B4, 3, "375"),
                              "the telemetry fix did not change the baseline's means")
        self.refused_computed(lambda c: {**c, "cf": {**c["cf"], "judged": [True, False, False, False]}},
                              "the counterfactual is not as the text says")
        self.refused_computed(lambda c: {**c, "cf": {**c["cf"], "counted": c["cf"]["counted"][:1]}},
                              "the counterfactual is not as the text says")
        self.refused_computed(lambda c: {**c, "cf": {**c["cf"], "one": [(B1, 0, "dolly1294_classification")]}},
                              "the counterfactual is not as the text says")
        self.refused_computed(lambda c: {**c, "cf": {**c["cf"], "preds": {**c["cf"]["preds"], "6": "smaller: correct"}}},
                              "the counterfactual is not as the text says")
        self.refused([("baseline-u4897f07-mtp1207's in 2 of 100 prompts", "baseline-u4897f07-mtp1207's in 5 of 100 prompts")],
                     "the registered description of the text")
        self.refused_run(lambda r: {**r, "pilot_rows": (112, 111)}, "the pilots' rows do not all keep prompt_ms")
        self.refused_run(lambda r: {**r, "claude": [1, 2]}, "the host's files are not as the text says")
        self.refused_run(lambda r: {**r, "host_activity": "found: sleep 60"}, "the host's files are not as the text says")
        self.refused_run(lambda r: {**r, "restored_at": []}, "the host's files are not as the text says")
        with mock.patch.object(PRS, "REG_MERGE", ("2026-12-17T15:00:00Z", "5a74060")):
            self.refused_run(lambda r: r, "the registration did not merge before the first pilot chain")
        orig = PRS.registered
        with mock.patch.object(PRS, "registered", lambda: {**orig(), "run_lo": "8.1", "run_hi": "9.0"}):
            self.refused_run(lambda r: r, "the estimate's low end was past 8 h")

    def test_a_wrapped_line_that_reads_as_a_list(self):
        with self.assertRaises(SystemExit) as e:
            PRS.para("x " * 39 + "2. y")
        self.assertIn("a wrapped line reads as Markdown", str(e.exception))


class TheAuditsWords(unittest.TestCase):
    """The words a fresh audit of the results text asked for, each read against the files it rests on."""

    def test_the_chain_started_the_driver_after_its_own_start(self):
        log = (ROOT / PRS.CHAIN / "chain_p1_20261218_092029" / "chain.log").read_text(encoding="utf-8")
        first = re.match(r"\[(\S+ \S+)\] chain start", log).group(1)
        go = re.findall(r"^\[(\S+ \S+)\] p1 \(try 1\) start", log, re.M)
        self.assertEqual((first, go), ("2026-12-18 09:20:29", ["2026-12-18 09:20:59"]))
        self.assertEqual(RUN.name, "p1_20261218_092059")
        # the old reading put the chain's own start where the driver's belongs
        self.assertIn("its chain started at 09:20:29 and started it at 09:20:59.", joined(results_part()))
        self.assertNotIn("its chain started it at 09:20:29", joined(results_part()))

    def test_phase_ns_highest_acceptance_is_among_requests_that_drafted_256(self):
        best, all_ = [], []
        for f in sorted((ROOT / PRS.N_RUN / "sq1").glob(f"{PRS.M1}__rep*.json")):
            for x in json.loads(f.read_text(encoding="utf-8"))["rows"]:
                t = x.get("timings") or {}
                if t.get("draft_n"):
                    a = (t["draft_n_accepted"] / t["draft_n"], x["tag"])
                    all_.append(a)
                    if t["draft_n"] >= 256:
                        best.append(a)
        self.assertEqual((max(best)[1], f"{max(best)[0]:.4f}"), ("he123_code", "0.9048"))
        # over every request that drafted, it is not: the claim needs its bound
        self.assertNotEqual(max(all_)[1], "he123_code")
        self.assertIn("in Phase N, with Qwen4's file at depth 2, it was the prompt of highest acceptance among requests "
                      "that drafted at least 256 tokens (0.9048)", joined(results_part()))
        # nor over Phase N's other depth-2 arm, Qwen3.6's: the claim needs the file named
        other = max((t["draft_n_accepted"] / t["draft_n"], x["tag"])
                    for f in (ROOT / PRS.N_RUN / "sq1").glob("spec-mtpe-n2-u4897f07-qwen36__rep*.json")
                    for x in json.loads(f.read_text(encoding="utf-8"))["rows"]
                    for t in [x.get("timings") or {}] if (t.get("draft_n") or 0) >= 256)
        self.assertEqual(other[1], "dolly14035_information_extraction")

    def test_the_runners_note_names_the_pull_requests_and_the_manifests_runner(self):
        man = json.loads((RUN / "sq1" / "manifest.json").read_text(encoding="utf-8"))
        prs = runner_history(self, man["harness_tree_sha"]["sha"], man["runner_sha256"], PRS.RUNNER_AS_OF[1])
        self.assertEqual(prs, [x for x, _ in PRS.RUNNER_CHANGED_AFTER])
        self.assertIn(f"The note under its title, that the runner that ran is not byte-identical to "
                      f"bench/retest_runner.py in this tree, refers, as of 2026-12-23, to PR #73, merged after the run, "
                      f"which changed how the runner starts and stops "
                      f"servers; the run's manifest records the sha256 of bench/retest_runner.py at "
                      f"{man['harness_tree_sha']['sha'][:7]}.", joined(results_part()))

    def test_the_halves_the_report_rounds_to_even(self):
        rows = [x for f in sorted((RUN / "sq1").glob(f"{PRS.B0}__rep*.json"))
                for x in json.loads(f.read_text(encoding="utf-8"))["rows"]]
        ns = sorted(x["predicted_n"] for x in rows)
        self.assertEqual((len(ns) % 2, ns[len(ns) // 2 - 1] + ns[len(ns) // 2]), (0, 461))
        self.assertIn("thinking off's 230 without speculation is such a median (half up, 231; computed, unregistered).",
                      joined(results_part()))

    def test_the_words_on_f_and_the_rule(self):
        res, text = joined(results_part()), joined(readme())
        self.assertIn("Each interval is over blocks alone and, as registered, holds for these 100 prompts in the "
                      "file's order.", res)
        self.assertIn("**The harness's reading of a rule changed after the verdicts were printed.**", res)
        self.assertIn("Two lines of the report and the harness's reading of one rule were changed", text)
        self.assertIn("those gains are 0.8942 and 0.8665 of the gain at one, 1.3701, which is read over the whole "
                      "arm-run.",
                      text)
        self.assertIn("These in-flight verdicts rest on the registered loop detector: reading repeated units of up to 20 "
                      "characters instead of 16, none would be judged (unregistered).", text)
        self.assertIn("321 of 336 drafted tokens accepted in each block", res)


class TheDeviations(unittest.TestCase):
    """The deviations' table and the facts its rows and the results' sentences rest on, each read from the files or,
    where the repository's history is at hand, from it."""

    def git(self, *args: str) -> str:
        if not (ROOT / ".git").exists():
            self.skipTest("the repository's history is not at hand (a copy of the tree)")
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout

    def table(self) -> list[list[str]]:
        rows = [x for x in results_part().splitlines() if x.startswith("|")]
        return [[c.strip() for c in x.strip("|").split("|")] for x in rows]

    AFTER = "after the verdicts were printed and, by the operator's account, read"
    ROWS = [
        ("each request's own decode rate at two and four in flight, per prompt and pooled (described)",
         "its median, printed in tokens per millisecond labelled tok/s (0.11, 0.14, 0.08 and 0.10), now in tokens per "
         "second; the per-prompt and pooled rates added",
         "the exponential of a log rate in tokens per millisecond was not multiplied by 1,000", AFTER, "0c3e19e",
         "none: no verdict or prediction reads it", "yes"),
        ("clocks and power in decode windows (described)",
         "each telemetry sample counted once in its arm-run, not once for every request decoding at that moment",
         "at two and four in flight a sample was counted up to two or four times", AFTER, "0c3e19e",
         "the power cap's counts at two and four in flight and the baseline's means at four; no verdict reads them",
         "yes"),
        ("thinking off against on over the first k tokens; the queue order that ran; "
         "acceptance by draft position, tokens a step and step cost (described)",
         "added, each defined then; tokens a step and step cost at one in flight only: at two and four the log "
         "prints no step count for a request, only its task's mean accepted length, and none was derived",
         "the report at 546b380 lacked them", AFTER, "0c3e19e", "described only",
         "no: the report at 546b380 printed none of them"),
        ("a prompt is left out of family T if any counted request for it fails the 32-token or ending rule (Rules)",
         "every counted request read; the harness at 546b380, written before any data (e574dfa), read the four arms "
         "at one in flight alone", "the harness did not follow Rules, whose sentence is unchanged since 76f2cab",
         AFTER, "0c3e19e", "none: the same eight prompts and the same verdicts either way", "yes"),
        ("none: the repeat rule reads units of 1 to 16 characters (Collapse)",
         "a search with units of 17 to 64 characters, unregistered",
         "a recompute after the run found loops with longer units", AFTER, "0c3e19e",
         "none by the registered rule; read to 20 characters, no F would have been judged", "yes"),
        ("Collapse lists every collapse in an MTP arm and reads the 1-in-flight thinking-on responses only as evidence "
         "for an exemption; it states no effect of a collapse at one in flight on family T",
         "listed, not counted; the registration counts a collapse only at two and four in flight, where it gates F",
         "the registration states no effect of a collapse at one in flight on any family", "before any data",
         "e574dfa", "`he123_code` stays in family T", "yes: T1 with and without it"),
        ("the pilot keeps counts and the checks' outcomes, not the timings of a request (Load pilot)",
         "each pilot row keeps prompt_ms: 112 of the two pilots' 112 rows",
         "Phase G's pilot row, which keeps it to update the cost and the limits, was inherited", "before any data",
         "c95b9c7", "none: the pilot enters no verdict", "not applicable"),
    ]

    def test_the_registrations_collapse_text_is_what_row_6_says(self):
        reg = joined(registration_part())
        self.assertIn("Every collapse in an MTP arm is listed with its arm-run", reg)
        self.assertIn("the same prompt also collapses in the same way in the 1-in-flight thinking-on responses", reg)
        # family T's rules name no collapse
        rules = reg[reg.index("**Rules.**"):reg.index("**Collapse.**")]
        self.assertNotIn("collapse", rules[rules.index("left out of every comparison of family T"):].lower())

    def test_one_row_a_change_seven_columns_each(self):
        t = self.table()
        self.assertEqual(t[0], ["registered text", "what was done", "reason", "timing", "commit", "effect",
                                "both readings shown"])
        self.assertEqual(len(t), 2 + 7)
        self.assertTrue(all(len(x) == 7 for x in t))
        self.assertEqual([x[4] for x in t[2:]], [PRS.AFTER] * 5 + [PRS.HARNESS, PRS.PILOT_ROW])
        self.assertEqual([tuple(x) for x in t[2:]], self.ROWS)
        self.assertTrue(results_part().rstrip("\n").endswith(t[-1][-1] + " |"))
        # the README links to it, and the anchor is the heading's
        self.assertEqual(PRS.DEVIATIONS_ANCHOR, "PREREGISTRATION.md#" + re.sub(
            r"[^a-z0-9 -]", "", PRS.DEVIATIONS[5:].lower()).replace(" ", "-"))
        self.assertEqual(prereg().count("\n" + PRS.DEVIATIONS + "\n"), 1)
        self.assertIn(f"[the deviations](../../{PRS.DEVIATIONS_ANCHOR}) list each", joined(readme_committed()))

    def test_the_commits_named_are_the_historys(self):
        def first(path, text):
            out = self.git("log", "--format=%h", "--abbrev=7", "-S", text, "--", path).split()
            return out[-1] if out else None
        self.assertEqual(first("analysis/p_results.py", "LOOP_MAX"), PRS.AFTER)
        self.assertEqual(first("analysis/p_report.py", "def t_left_out"), PRS.HARNESS)
        # the rule's sentence is unchanged since the registration's first commit: added there, never changed
        self.assertEqual(self.git("log", "--format=%h", "--abbrev=7", "-S", "A prompt is left out of every comparison "
                                  "of family T if any counted request", "--", "PREREGISTRATION.md").split(),
                         [PRS.REGISTERED])
        # and the registration's text is not: it changed between that commit and its merge
        self.assertNotEqual(self.git("log", "--format=%h", f"{PRS.REGISTERED}..{PRS.REG_MERGE[1]}", "--",
                                     "PREREGISTRATION.md").split(), [])
        self.assertEqual(first("bench/retest_runner.py", '"prompt_ms",'), PRS.PILOT_ROW)
        # PR #67's merge commit and its time, as GitHub records the merge (merged_at, in UTC)
        ct, subject = self.git("show", "-s", "--format=%ct%n%s", PRS.REG_MERGE[1]).splitlines()
        import datetime
        self.assertEqual(datetime.datetime.fromtimestamp(int(ct), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                         PRS.REG_MERGE[0])
        self.assertTrue(subject.startswith("Merge pull request #67 "), subject)
        # the left-out rule at the run's commit read the four arms at one in flight, and the registration is the same
        old = self.git("show", f"{run_facts()['commit']}:analysis/p_report.py")
        self.assertIn('t_tab = {k: a for k, a in tab.items() if a["arm"] in T_ARMS}', old)
        self.assertEqual(self.git("diff", PRS.REG_MERGE[1], run_facts()["commit"], "--", "PREREGISTRATION.md"), "")

    def test_the_report_at_the_runs_commit_prints_the_verdicts_and_the_old_lines(self):
        # analysis/p_report.py as it stood at the run's commit, run on the committed run's directory: the families'
        # table and the predictions as the committed report's, and the two lines the text quotes as they were
        commit = run_facts()["commit"]
        self.git("cat-file", "-e", commit)
        d = Path(tempfile.mkdtemp(prefix="p-results-at-run-"))
        self.addCleanup(shutil.rmtree, d, True)
        tar = subprocess.run(["git", "-C", str(ROOT), "archive", commit], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(d)], input=tar, check=True)
        (d / "results" / RUN.name).symlink_to(RUN)
        p = subprocess.run([sys.executable, str(d / "analysis" / "p_report.py"), f"results/{RUN.name}"], cwd=d,
                           capture_output=True, text=True, timeout=900, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        now = report()
        for pat in (r"^\| [TF]\d: .*$", r"^- \d, .*$", r"^- (holds|fails|not judged): .*$"):
            self.assertEqual(re.findall(pat, p.stdout, re.M), re.findall(pat, now, re.M), pat)
        ot = computed()["old_tel"]
        for a in PR.ARMS:
            with self.subTest(arm=a):
                cap, total, sm, w = ot[a]
                self.assertRegex(p.stdout, rf"\n- {re.escape(a)}: SM {sm} MHz, {w} W, power cap in {cap} of {total} "
                                           r"samples, peak memory")
        for a in (B2, M2, B4, M4):
            v = re.search(rf"^- {re.escape(a)}: median ([0-9.]+) tok/s over", now, re.M).group(1)
            self.assertIn(f"- {a}: median {float(v) / 1000:.2f} tok/s over 800 requests\n", p.stdout)

    def test_the_counterfactual_and_the_loops_at_one_in_flight(self):
        c, rec = computed(), records()
        self.assertEqual(c["cf"]["counted"], [(M2, 6, "dolly1294_classification"), (M4, 3, "dolly1294_classification")])
        self.assertEqual(c["cf"]["judged"], [False] * 4)
        # read here: at 20 characters the two loops' tails repeat, and dolly1294 repeats at no level-one response
        with mock.patch.object(PP, "UNIT_MAX", PRS.CF_UNIT):
            for (a, b), r in rec.items():
                for x in r["rows"]:
                    if x["tag"] != "dolly1294_classification":
                        continue
                    text = PP.tail((x.get("reasoning_content") or "") + (x.get("content") or ""), x["predicted_n"])
                    got = PP.repeat_unit(text)
                    with self.subTest(arm=a, block=b):
                        self.assertEqual(got is not None, (a, b) in ((M2, 6), (M4, 3)), got)
                        if PR.level(a) == 1:
                            self.assertIsNone(got)

    def test_the_old_telemetry_counts_a_sample_once_a_request(self):
        # recomputed here: each counted request's decode window, the predicted_ms before its end on the wall clock,
        # and every sample in it, a sample in two windows counted twice
        samples = PR.D.telemetry(RUN)
        got = computed()["old_tel"]
        for a in (B1, B2, M4):
            with self.subTest(arm=a):
                dec = []
                for (arm, b), r in records().items():
                    if arm != a:
                        continue
                    off = r["servers"][0]["wall_offset"]
                    for x in r["rows"]:
                        end = x["t_end"] + off
                        dec += [s for s in samples if end - x["predicted_ms"] / 1000.0 <= s["t"] <= end]
                self.assertEqual(got[a][:2], (sum(s["cap"] for s in dec), len(dec)))
                self.assertEqual(got[a][2:], (f"{sum(s['sm'] for s in dec) / len(dec):.0f}",
                                              f"{sum(s['w'] for s in dec) / len(dec):.0f}"))

    def test_the_pilots_keep_prompt_ms_and_the_host_files(self):
        r = run_facts()
        rows = [x for p in (FIRST_PILOT, PILOT) for f in sorted((p / "p1").glob("*__rep0.json"))
                for x in json.loads(f.read_text(encoding="utf-8"))["rows"]]
        self.assertEqual(r["pilot_rows"], (len(rows), len(rows)))
        self.assertTrue(all(isinstance(x["prompt_ms"], (int, float)) for x in rows))
        self.assertEqual(r["claude"], [1, 1])
        self.assertTrue((RUN / "HOST_ACTIVITY.txt").read_text(encoding="utf-8").startswith("none: "))


class TheRecord(unittest.TestCase):
    def test_the_ancestry_record_holds_phase_ps_run(self):
        rec = json.loads((ROOT / "docs" / "pilot_ancestry.json").read_text(encoding="utf-8"))
        env = (RUN / "env.txt").read_text(encoding="utf-8")
        (pilot, head), = DS.PAIR.findall(env)
        self.assertIn(f"{pilot} {head}", rec)
        self.assertEqual(rec[f"{pilot} {head}"], [])

    def test_the_readme_lists_the_report_to_recompute(self):
        self.assertIn(("analysis/p_report_p1_20261218_092059.md", "analysis/p_report.py results/p1_20261218_092059"),
                      DS.REPORTS)
        self.assertIn("| [`p_report_p1_20261218_092059.md`](../analysis/p_report_p1_20261218_092059.md) | "
                      "`python3 analysis/p_report.py results/p1_20261218_092059` |", DOC.read("docs/reproduce.md"))


if __name__ == "__main__":
    unittest.main()
