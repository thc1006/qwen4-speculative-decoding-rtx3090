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
import h_predictions as HP  # noqa: E402

OUTPUT = ROOT / "analysis" / "h_predictions_output.md"
PROVENANCE = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
REPORT = ROOT / "analysis" / "h_report_h1_20261209_021336.md"
RESULTS = "### Phase H results, "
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


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "h_predictions.py")], cwd=ROOT,
                           capture_output=True, text=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, OUTPUT.read_text(encoding="utf-8"))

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


class TheRegistration(unittest.TestCase):
    def test_every_decimal_in_phase_h_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        missing = sorted(set(DECIMAL.findall(registration_part())) - out - NOT_FIGURES)
        self.assertEqual(missing, [])

    def test_every_decimal_in_phase_hs_results_is_one_the_report_prints_or_the_registration_states(self):
        # the run's figures come from analysis/h_report.py's committed output; the
        # registration's own (its cost line, its levels) may be quoted. The one
        # derived figure, the run's 10,875 s as 3.0 h, is also the licence's
        # version in the registration, and is named here so that it does not
        # pass by that coincidence alone.
        res = results_part()
        self.assertIn("10,875 s, or 3.0 h", " ".join(res.split()))
        known = set(DECIMAL.findall(REPORT.read_text(encoding="utf-8"))) | set(DECIMAL.findall(registration_part()))
        missing = sorted(set(DECIMAL.findall(res)) - known - {"3.0"})
        self.assertEqual(missing, [])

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
