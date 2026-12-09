"""Phase H's planning figures (analysis/h_predictions.py) and what the
registration quotes from them.

The script's output is committed as analysis/h_predictions_output.md; these
tests run it again and compare, check its guards, and hold Phase H's section of
PREREGISTRATION.md to three rules: every decimal in the registration, before
its results, is one the output prints (the planning figures come from the
script, not from a hand); every decimal in the results is one the run's
committed report prints or the registration states; and every commit, tree or
sha256 in the section is one a committed file holds or hashes to (none is
typed).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import h_more as HM  # noqa: E402
import h_predictions as HP  # noqa: E402

OUTPUT = ROOT / "analysis" / "h_predictions_output.md"
PROVENANCE = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
REPORT = ROOT / "analysis" / "h_report_h1_20261209_021336.md"
MORE = ROOT / "analysis" / "h_more_h1_20261209_021336.md"
RUN = ROOT / "results" / "h1_20261209_021336"
RESULTS = "### Phase H results, "
DESCRIBED = "### Phase H, described after the results, "
# a number with one decimal point, not part of a version (1.1.1) or a name; a
# full stop after it ends a sentence
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
# decimals in the section that are not planning figures: the licence's version
NOT_FIGURES = {"3.0"}


def phase_h_section() -> str:
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"^## Phase H:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase H:` section"
    return m.group(0)


def registration_part() -> str:
    """Phase H's section before its results: the registration and its pre-data revision."""
    s = phase_h_section()
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def results_part() -> str:
    s = phase_h_section()
    i = s.find("\n" + RESULTS)
    return "" if i < 0 else s[i:]


def registered_results() -> str:
    """The results as written from analysis/h_report.py, before the later description."""
    s = results_part()
    i = s.find("\n" + DESCRIBED)
    return s if i < 0 else s[:i]


def described_part() -> str:
    s = results_part()
    i = s.find("\n" + DESCRIBED)
    return "" if i < 0 else s[i:]


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "h_predictions.py")], cwd=ROOT,
                           capture_output=True, text=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, OUTPUT.read_text(encoding="utf-8"))

    def test_the_committed_description_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "h_more.py"), str(RUN)], cwd=ROOT,
                           capture_output=True, text=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, MORE.read_text(encoding="utf-8"))

    def test_it_refuses_results_git_does_not_track(self):
        with mock.patch.object(HP, "untracked_or_modified", lambda rel: [f"{rel}/sq1/extra.json"]), \
                self.assertRaises(SystemExit) as e:
            HP.load_runs()
        self.assertIn("tracked results only", str(e.exception))

    def test_it_stops_when_upstream_shares_do_not_average_to_the_stated_figure(self):
        bad = dict(HP.BF16, **{"global": ((96.7, 62.6, 27.6), 60.0)})
        with mock.patch.object(HP, "BF16", bad), contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(SystemExit):
            HP.main()

    def test_a_missing_input_line_stops_it(self):
        with mock.patch.object(HP, "A_MORE", "analysis/a_report_a_20261205_144004.md"), \
                self.assertRaises(SystemExit):
            HP.phase_a()


class TheDescriptionsChecks(unittest.TestCase):
    """analysis/h_more.py refuses a run its description does not fit."""

    def refused(self, edit, why):
        real = HM.H.table

        def doctored(attempts, *a, **k):
            tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
            edit(tab)
            return tab
        caught = None
        with mock.patch.object(HM.H, "table", doctored), contextlib.redirect_stdout(io.StringIO()):
            try:
                HM.main([str(RUN)])
            except BaseException as e:  # a crash elsewhere must read as this check failing, not as an error
                caught = e
        self.assertIsInstance(caught, SystemExit, repr(caught))
        self.assertIn(why, str(caught))

    def test_a_prompt_with_no_counted_request(self):
        def drop(tab):
            for key in [k for k in tab if k[2] == "gsm665_math"]:
                del tab[key]
        self.refused(drop, "99 of the prompt file's 100 prompts")

    def test_a_missing_request(self):
        self.refused(lambda tab: tab.pop(("baseline", 0, "gsm665_math")), "the complete square")

    def test_a_prompt_left_out(self):
        self.refused(lambda tab: tab[("baseline", 0, "gsm665_math")]["row"].update(predicted_n=10), "left out")

    def test_a_response_past_the_cap(self):
        def past(tab):
            for b in range(6):
                tab[("baseline", b, "gsm665_math")]["row"].update(predicted_n=513)
        self.refused(past, "longer than 512")

    def test_a_length_that_differs_between_blocks(self):
        self.refused(lambda tab: tab[("baseline", 0, "gsm665_math")]["row"].update(predicted_n=144),
                     "differs between blocks")


class TheRegistration(unittest.TestCase):
    def test_every_decimal_in_phase_h_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        missing = sorted(set(DECIMAL.findall(registration_part())) - out - NOT_FIGURES)
        self.assertEqual(missing, [])

    def test_every_decimal_in_phase_hs_results_is_one_the_report_prints_or_the_registration_states(self):
        # the run's figures come from analysis/h_report.py's committed output; the
        # registration's own (its cost line, its levels) may be quoted. The one
        # derived figure, the run's 10,875 s as 3.0 h, is taken out by its phrase.
        # analysis/h_more.py's figures belong to the later section alone.
        res = " ".join(registered_results().split())
        self.assertIn("10,875 s, or 3.0 h", res)
        # the licence's "3.0" in the registration is not a figure the results may lean on
        known = (set(DECIMAL.findall(REPORT.read_text(encoding="utf-8")))
                 | set(DECIMAL.findall(registration_part().replace("CC BY-SA 3.0", ""))))
        missing = sorted(set(DECIMAL.findall(res.replace("10,875 s, or 3.0 h", ""))) - known)
        self.assertEqual(missing, [])

    def test_the_described_section_and_the_readme_paragraph_are_h_mores_text(self):
        # analysis/h_more.py prints both texts from its own figures, after checking the
        # data have the shape the words describe; the files must carry that text,
        # whitespace aside, so no figure, class or direction can be edited by hand
        more = MORE.read_text(encoding="utf-8")
        flat = lambda t: " ".join(t.split())  # noqa: E731
        reg = more.split(f'## Text for PREREGISTRATION.md, under "{DESCRIBED}2026-12-09"')[1]
        reg, readme = reg.split("## Text for README.md, Phase H section")
        desc = described_part().split("\n", 2)[2]
        self.assertEqual(flat(desc), flat(reg))
        self.assertIn(flat(readme), flat((ROOT / "README.md").read_text(encoding="utf-8")))
        self.assertTrue(flat(readme).startswith("Two limits were described after the results."))

    def test_h_mores_capped_subset_is_the_reports(self):
        # the script computes the results section's subset figures on its own
        rep = REPORT.read_text(encoding="utf-8")
        line = rep.split("over only the prompts whose every request reached")[1].split("\n")[0]
        want = re.findall(r"choice \S+ against \S+ ([0-9.]+)", line)
        got = re.search(r"The results section's ([0-9.]+) and ([0-9.]+) are over",
                        " ".join(MORE.read_text(encoding="utf-8").split())).groups()
        self.assertEqual(list(got), want)

    def test_the_results_split_into_the_registered_and_the_described(self):
        self.assertEqual(registered_results() + described_part(), results_part())
        self.assertNotIn(DESCRIBED, registered_results())

    def test_the_two_parts_are_the_whole_section(self):
        self.assertTrue(results_part())
        self.assertEqual(registration_part() + results_part(), phase_h_section())

    def test_the_results_tables_are_the_reports_row_by_row(self):
        # membership in the report's decimals does not catch a figure moved to
        # another row; the families and the predictions are compared in order
        rep = REPORT.read_text(encoding="utf-8")
        fam = rep[rep.index("## The families"):rep.index("## Decision")]
        want = [(c[4], DECIMAL.findall(c[5])[:2], c[7].rstrip(" |")) for c in
                (r.split(" | ") for r in fam.splitlines() if r.startswith("| ") and r.count(" | ") == 7)
                if c[4] != "ratio"]
        res = results_part()
        tab = res[res.index("**The families**"):res.index("The known negative held")]
        got = [(c[2], DECIMAL.findall(c[3]), c[4].rstrip(" |")) for c in
               (r.split(" | ") for r in tab.splitlines() if r.startswith("| ") and r.count(" | ") == 4)
               if c[2] != "ratio"]
        self.assertEqual(len(want), 11)
        self.assertEqual(got, want)
        pre = rep[rep.index("## Predictions"):rep.index("## Described")]
        want_p = [(m.group(1), m.group(2), DECIMAL.findall(m.group(3) or ""))
                  for m in re.finditer(r"^- (\d)\. .*: (hit|miss|not scored)(?: \((.*)\))?$", pre, re.M)]
        ptab = res[res.index("**Predictions.**"):res.index("Prediction 6 had been")]
        got_p = [(m.group(1), m.group(2), DECIMAL.findall(m.group(3) or ""))
                 for m in re.finditer(r"^\| (\d)\. .* \| (hit|miss|not scored)(?:: (.*))? \|$", ptab, re.M)]
        self.assertEqual(len(want_p), 6)
        self.assertEqual(got_p, want_p)

    def test_every_identifier_in_phase_h_is_in_a_committed_file(self):
        prov = PROVENANCE.read_text(encoding="utf-8")
        hashed = {hashlib.sha256(PROVENANCE.read_bytes()).hexdigest(),
                  hashlib.sha256(PROMPTS.read_bytes()).hexdigest()}
        ids = set(re.findall(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", phase_h_section()))
        self.assertTrue(ids)
        self.assertEqual(sorted(i for i in ids if i not in prov and i not in hashed), [])

    def test_the_provenance_is_the_one_registered(self):
        sha = hashlib.sha256(PROVENANCE.read_bytes()).hexdigest()
        self.assertIn(" ".join(f"`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256 {sha}), a copy of".split()),
                      " ".join(phase_h_section().split()))


if __name__ == "__main__":
    unittest.main()
