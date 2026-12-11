"""Phase I's planning figures (analysis/i_predictions.py) and what the
registration quotes from them.

The script's output is committed as analysis/i_predictions_output.md; these
tests run it again and compare, check its guards, and hold Phase I's section of
PREREGISTRATION.md to the rules Phase H's is held to: every decimal in the
registration, before its results, is one the output prints; every commit, tree
or sha256 in the section is one a committed file holds or hashes to; and the
parts a driver reads (the prompt file's and the record's sha256, the hang's
sentence) stand once each, with no addendum giving a limit in another form.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import math
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import i_predictions as IP  # noqa: E402

OUTPUT = ROOT / "analysis" / "i_predictions_output.md"
PROVENANCE = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
RESULTS = "### Phase I results, "
REVISED = "### Revision, 2026-12-12, "
WEIGHTS = ROOT / "docs" / "weights" / "UD-IQ4_XS-mtp1207.mtp_verify.json"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")


def phase_i_section() -> str:
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"^## Phase I:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase I:` section"
    return m.group(0)


def registration_part() -> str:
    """Phase I's section before its results and before the revision of 2026-12-12, whose figures
    analysis/i2_predictions.py prints (tests/test_i2_predictions.py)."""
    s = phase_i_section()
    for mark in (RESULTS, REVISED):
        i = s.find("\n" + mark)
        s = s if i < 0 else s[:i]
    return s


def joined(text: str) -> str:
    """The text's lines joined, as bench/run_d.sh joins a section."""
    return " ".join(text.split())


def stops(test: unittest.TestCase, fn, why: str | None = None) -> None:
    """fn must stop with SystemExit; a crash elsewhere reads as this check failing, not as an error."""
    caught = None
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            fn()
        except BaseException as e:
            caught = e
    test.assertIsInstance(caught, SystemExit, repr(caught))
    if why:
        test.assertIn(why, str(caught))


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "i_predictions.py")], cwd=ROOT,
                           capture_output=True, text=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, OUTPUT.read_text(encoding="utf-8"))

    def test_it_refuses_results_git_does_not_track(self):
        with mock.patch.object(IP, "untracked_or_modified", lambda rel: [f"{rel}/sq1/extra.json"]):
            stops(self, IP.load_h1, "tracked results only")

    def test_a_missing_input_line_stops_it(self):
        with mock.patch.object(IP, "B_REPORT", "analysis/a_report_a_20261205_144004.md"):
            stops(self, IP.kv_slope, "no line matches")
        with mock.patch.object(IP, "A_REPORTS", {"A": "analysis/b_report_b_20261205_191636.md"}):
            stops(self, IP.a_sessions, "no line matches")

    USED = (IP.BASE, IP.N1, IP.N2, IP.N2_STOCK)

    def doctor(self, edit):
        """H.table with `edit` applied to a copy of its rows."""
        real = IP.H.table

        def doctored(attempts, *a, **k):
            tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
            edit(tab)
            return tab
        return mock.patch.object(IP.H, "table", doctored)

    def tags(self, arm: str) -> dict:
        """A prompt at which `arm` reached Phase H's cap and one at which it stopped before it."""
        rows, order, *_ = IP.load_h1()
        at = [t for t in order if rows[(arm, 0, t)]["predicted_n"] == IP.CAP_H]
        below = [t for t in order if rows[(arm, 0, t)]["predicted_n"] < IP.CAP_H]
        return {"at the cap": at[len(at) // 2], "below it": below[len(below) // 2]}

    def test_a_length_that_differs_between_blocks_stops_it(self):
        # every arm the figures use, at a prompt at the cap and one below it, in an early and a late block
        for arm in self.USED:
            for where, tag in self.tags(arm).items():
                for blk in (0, 3, 5):
                    with self.subTest(arm=arm, where=where, block=blk), \
                            self.doctor(lambda tab: tab[(arm, blk, tag)]["row"].update(
                                predicted_n=tab[(arm, blk, tag)]["row"]["predicted_n"] - 7)):
                        stops(self, IP.load_h1, "differs between blocks")

    def test_a_missing_request_stops_it(self):
        for arm in self.USED:
            for where, tag in self.tags(arm).items():
                for blk in (0, 3, 5):
                    with self.subTest(arm=arm, where=where, block=blk), \
                            self.doctor(lambda tab: tab.pop((arm, blk, tag))):
                        stops(self, IP.load_h1, "counted")

    def test_a_block_missing_from_every_arm_stops_it(self):
        # the whole block gone, so that no other check sees a request missing
        for blk in (0, 3, 5):
            def drop(tab, blk=blk):
                for key in [k for k in tab if k[1] == blk]:
                    del tab[key]
            with self.subTest(block=blk), self.doctor(drop):
                stops(self, IP.load_h1, "counted")

    def test_a_prompt_left_out_stops_it(self):
        # a counted request under 32 tokens, or ended by neither length nor stop, in every arm used
        for arm in self.USED:
            for where, tag in self.tags(arm).items():
                for change in ({"predicted_n": 10, "finish_reason": "stop"}, {"finish_reason": "abort"}):
                    with self.subTest(arm=arm, where=where, change=change), \
                            self.doctor(lambda tab: tab[(arm, 1, tag)]["row"].update(change)):
                        stops(self, IP.load_h1, "left out")

    def test_a_long_set_too_small_for_a_window_comparison_stops_it(self):
        with mock.patch.object(IP, "Q2_MIN", 52):
            stops(self, IP.main, "reached the cap")

    def test_scenario_a_gives_phase_hs_estimates_where_lengths_agree(self):
        # with every response at the cap or every one before it, scenario a is Phase H
        rows, order, blocks, _, _ = IP.load_h1()
        both = [t for t in order if all(rows[(a, 0, t)]["predicted_n"] == IP.CAP_H for a in (IP.N1, IP.N2))]
        k = IP.kv_slope()[1]
        got = IP.model_estimate(rows, IP.N1, IP.N2, both, blocks, "a", k)
        want = IP.h_estimate(rows, IP.N1, IP.N2, both, blocks, 0.95)["m"]
        self.assertAlmostEqual(got, math.exp(want), places=12)

    def test_the_window_model_is_flat_without_a_cache(self):
        self.assertEqual(IP.window_gain(2.0, 1.3, 0.0, 0.0, 3), 1.0)
        self.assertLess(IP.window_gain(2.0, 1.3, 0.001, 0.01, 3), 1.0)
        self.assertGreater(IP.window_gain(2.0, 1.3, 0.001, 0.01, 1), 1.0)


class TheRegistration(unittest.TestCase):
    def test_every_decimal_in_phase_i_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        missing = sorted(set(DECIMAL.findall(registration_part())) - out)
        self.assertEqual(missing, [])

    def test_every_identifier_in_phase_i_is_in_a_committed_file(self):
        # the new model file's sha256, which the revision of 2026-12-12 names, is its record's
        prov = PROVENANCE.read_text(encoding="utf-8") + WEIGHTS.read_text(encoding="utf-8")
        hashed = {hashlib.sha256(PROVENANCE.read_bytes()).hexdigest(),
                  hashlib.sha256(PROMPTS.read_bytes()).hexdigest()}
        ids = set(re.findall(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", phase_i_section()))
        self.assertTrue(ids)
        self.assertEqual(sorted(i for i in ids if i not in prov and i not in hashed), [])

    def test_the_parts_a_driver_reads_stand_once(self):
        reg = joined(phase_i_section())
        sha = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`", reg), [sha])
        rec = hashlib.sha256(PROVENANCE.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`docs/builds/a274a3948-pr33778\.PROVENANCE\.txt` \(sha256 ([0-9a-f]{64})\)",
                                    reg), [rec])
        self.assertEqual(re.findall(r"A request unanswered within ([0-9]+) s while its server lives is a hang", reg),
                         [str(IP.HANG_S)])
        self.assertNotIn("BENCH_REQUEST_LIMITS", reg)

    def test_no_addendum_gives_a_limit_in_seconds(self):
        # bench/run_d.sh's check of Phase H's addenda, applied to Phase I's
        adds = joined("".join(re.findall(r"^### .*?(?=^### |\Z)", phase_i_section(), re.M | re.S)))
        self.assertIsNone(re.search(r"limit[^.]*[0-9]+ s\b|[0-9]+ s\b[^.]*limit|a hang: [0-9]|unanswered within [0-9]",
                                    adds, re.I))

    def test_the_arms_and_the_long_set_are_the_scripts(self):
        reg = joined(registration_part())
        for arm in IP.ARMS:
            self.assertIn(f"`{arm}`", reg)
        out = OUTPUT.read_text(encoding="utf-8")
        listed = re.search(r"^Its prompts, in the prompt file's order: (.*)\.$", out, re.M).group(1)
        n = len(re.findall(r"`[^`]+`", listed))
        self.assertIn(f"The long set is the {n} prompts", reg)
        self.assertIn(f"the long set with more than five of its {n}", reg)
        self.assertIn(f"max_tokens` {IP.CAP}", reg)
        self.assertIn(f"seed {IP.SEED}", reg)

    def test_the_provenance_is_the_one_registered(self):
        sha = hashlib.sha256(PROVENANCE.read_bytes()).hexdigest()
        self.assertIn(f"`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256 {sha})", joined(phase_i_section()))


if __name__ == "__main__":
    unittest.main()
