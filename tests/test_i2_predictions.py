"""Phase I's revision of 2026-12-12 (analysis/i2_predictions.py) and what the
registration quotes from it.

The script's output is committed as analysis/i2_predictions_output.md, and its
`--section` prints the revision whole: these tests run it again and compare
both byte for byte, paragraph boundaries included; check each of its guards;
hold the revision to the rules Phase I's earlier text is held to (every decimal
one the output prints, the parts a driver reads once each, no sentence pairing
a limit with seconds) and the earlier text to what it was when the revision was
written; and run question 1's rule and the decision over every alternative,
set and direction.
"""
from __future__ import annotations

import contextlib
import copy
import difflib
import hashlib
import io
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import i2_predictions as I2  # noqa: E402

OUTPUT = ROOT / "analysis" / "i2_predictions_output.md"
RECORD = ROOT / "docs" / "weights" / "UD-IQ4_XS-mtp1207.mtp_verify.json"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ADDENDUM = re.compile(r"limit[^.]*[0-9]+ s\b|[0-9]+ s\b[^.]*limit|a hang: [0-9]|unanswered within [0-9]", re.I)
# sha256 of Phase I's section from its heading to this revision, as main held it at 2a62027
EARLIER_SHA = "5298a590f73dc3f649c8701c2c60880e2300987a5b5b38ade4912aa53ec520f2"
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}


def prereg() -> str:
    # bytes decoded, not read_text: universal newlines would read a CRLF line as LF
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def phase_i_section() -> str:
    m = re.search(r"^## Phase I:.*?(?=^## |\Z)", prereg(), re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase I:` section"
    return m.group(0)


def revision() -> str:
    """The revision as it stands: from its heading to the blank line before the next `## `."""
    s = phase_i_section()
    i = s.find("\n" + I2.HEADING + "\n")
    assert i >= 0, "Phase I has no revision with the script's heading"
    return s[i + 1:-1] if s.endswith("\n\n") else s[i + 1:]


def joined(text: str) -> str:
    return " ".join(text.split())


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"\.(?=\s|$)", joined(text)) if s.strip()]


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


def runs(fn) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        fn()


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "i2_predictions.py")], cwd=ROOT,
                           capture_output=True, timeout=300, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        self.assertEqual(p.stdout.decode("utf-8"), OUTPUT.read_bytes().decode("utf-8"))

    def test_it_refuses_results_git_does_not_track(self):
        # each directory it reads, alone
        for rel, fn in ((I2.RUN_M, I2.load_m1), (I2.PILOT_OLD, I2.figures)):
            with self.subTest(dir=rel), mock.patch.object(
                    I2, "untracked_or_modified", lambda r, rel=rel: [f"{r}/extra.json"] if r == rel else []):
                stops(self, fn, f"{rel}: holds files git does not track")

    def test_a_loader_problem_stops_it(self):
        real = I2.MR.load

        def load(run):
            d = real(run)
            d["problems"] = ["a planted problem"]
            return d
        with mock.patch.object(I2.MR, "load", load):
            stops(self, I2.load_m1, "its loader reports problems")


class PhaseMsRun(unittest.TestCase):
    """load_m1's checks of Phase M's run, in every arm the figures use."""

    def doctor(self, edit):
        real = I2.MR.table

        def doctored(attempts, *a, **k):
            tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
            edit(tab)
            return tab
        return mock.patch.object(I2.MR, "table", doctored)

    @classmethod
    def setUpClass(cls):
        cls.rows, cls.order, cls.blocks, _ = I2.load_m1()
        cls.used = (I2.BASE, *I2.ARM.values(), I2.MP.OLD[2])

    def tags(self, arm):
        at = [t for t in self.order if self.rows[(arm, 0, t)]["predicted_n"] == I2.CAP_M]
        below = [t for t in self.order if self.rows[(arm, 0, t)]["predicted_n"] < I2.CAP_M]
        return {"at the cap": at[len(at) // 2], "below it": below[len(below) // 2]}

    def test_a_missing_request_stops_it(self):
        for arm in self.used:
            for where, tag in self.tags(arm).items():
                for blk in (0, 5, 9):
                    with self.subTest(arm=arm, where=where, block=blk), \
                            self.doctor(lambda tab: tab.pop((arm, blk, tag))):
                        stops(self, I2.load_m1, "counted")

    def test_a_block_missing_from_every_arm_stops_it(self):
        for blk in (0, 9):
            def drop(tab, blk=blk):
                for key in [k for k in tab if k[1] == blk]:
                    del tab[key]
            with self.subTest(block=blk), self.doctor(drop):
                stops(self, I2.load_m1, "counted")

    def test_a_length_that_differs_between_blocks_stops_it(self):
        for arm in self.used:
            for where, tag in self.tags(arm).items():
                for blk in (0, 9):
                    with self.subTest(arm=arm, where=where, block=blk), self.doctor(
                            lambda tab: tab[(arm, blk, tag)]["row"].update(
                                predicted_n=tab[(arm, blk, tag)]["row"]["predicted_n"] - 7)):
                        stops(self, I2.load_m1, "differs between blocks")

    def test_a_prompt_left_out_stops_it(self):
        for arm in self.used:
            tag = self.tags(arm)["below it"]
            for change in ({"predicted_n": 10, "finish_reason": "stop"}, {"finish_reason": "abort"}):
                with self.subTest(arm=arm, change=change), \
                        self.doctor(lambda tab: tab[(arm, 3, tag)]["row"].update(change)):
                    stops(self, I2.load_m1, "left out")

    def test_a_streamed_row_stops_it(self):
        for arm in self.used:
            for key in ("steps", "stream"):
                with self.subTest(arm=arm, key=key), \
                        self.doctor(lambda tab: tab[(arm, 4, self.order[-1])]["row"].update({key: []})):
                    stops(self, I2.load_m1, "a row was streamed")


def edited(rel: str, edit):
    real = I2.read

    def fake(r: str) -> str:
        return edit(real(r)) if r == rel else real(r)
    return mock.patch.object(I2, "read", fake)


class TheInputs(unittest.TestCase):
    def test_a_missing_report_row_stops_it(self):
        for n in I2.DEPTHS:
            arm = I2.ARM[n]
            with self.subTest(family="positive control", arm=arm), edited(
                    I2.M_REPORT, lambda t: t.replace(f"| positive control | {arm} against", "| kontrol | x against")):
                stops(self, I2.m_figures, "no positive control row")
        for n in (1, 2, 4):
            arm = I2.ARM[n]
            with self.subTest(family="choice", arm=arm), edited(
                    I2.M_REPORT, lambda t: t.replace(f"| choice | {arm} against", "| choise | x against")):
                stops(self, I2.m_figures, "no choice row")
        for n in (3, 4, 5):
            arm = I2.MP.NEW[n]
            with self.subTest(family="post's claim", arm=arm), edited(
                    I2.M_REPORT, lambda t: t.replace(f"| post's claim | {arm} against", "| claim | x against")):
                stops(self, I2.m_figures, "no post's claim row")

    def test_another_setting_or_reference_stops_it(self):
        for old, new in (("the reference: depth 3", "the reference: depth 4"),
                         ("the new file's setting: depth 2", "the new file's setting: depth 3")):
            with self.subTest(change=new), edited(I2.M_REPORT, lambda t: t.replace(old, new)):
                stops(self, I2.m_figures, "the reference is not depth 3")

    def test_a_record_that_does_not_show_the_new_file_stops_it(self):
        for key, val in (("header_identical", False), ("built_sha256", "0" * 64)):
            def edit(t, key=key, val=val):
                r = json.loads(t)
                r[key] = val
                return json.dumps(r)
            with self.subTest(key=key), edited(I2.RECORD, edit):
                stops(self, I2.new_file, "does not show the built file")

    def test_the_pilot_must_hold_one_long_response_an_arm(self):
        hrows, _, _, _, _ = I2.IP.load_h1()
        long_set = re.findall(r"`([^`]+)`", re.search(r"^Its prompts, in the prompt file's order: (.*)\.$",
                                                      I2.read("analysis/i_predictions_output.md"), re.M).group(1))
        runs(lambda: I2.pilot_steps(hrows, long_set))
        for arm in (I2.IP.N1, I2.IP.N2):
            rel = f"{I2.PILOT_OLD}/i1/{arm}__rep0.json"

            def twice(t):
                r = json.loads(t)
                r["rows"] = r["rows"] + [copy.deepcopy(x) for x in r["rows"]]
                return json.dumps(r)

            def none(t):
                r = json.loads(t)
                r["rows"] = [x for x in r["rows"] if x["predicted_n"] != I2.CAP]
                return json.dumps(r)
            for name, edit in (("twice", twice), ("none", none)):
                with self.subTest(arm=arm, case=name), edited(rel, edit):
                    stops(self, lambda: I2.pilot_steps(hrows, long_set), "has not one long-set response")
            # a long response whose prompt is not in the long set
            short = [t for t in long_set if t != "dolly10712_creative_writing"]
            with self.subTest(arm=arm, case="not in the long set"):
                stops(self, lambda: I2.pilot_steps(hrows, short), "has not one long-set response")

    def test_phase_hs_response_must_be_one_capped_response(self):
        hrows, _, _, _, _ = I2.IP.load_h1()
        long_set = ["dolly10712_creative_writing"]
        for arm in (I2.IP.N1, I2.IP.N2):
            for blk in (0, 5):
                rows = {k: dict(v) for k, v in hrows.items()}
                rows[(arm, blk, long_set[0])]["draft_n_accepted"] += 1
                with self.subTest(arm=arm, block=blk):
                    stops(self, lambda: I2.pilot_steps(rows, long_set), "not one 512-token response")


class TheTextFits(unittest.TestCase):
    """figures() stops rather than print a sentence the figures no longer support."""

    def test_a_pilot_whose_tokens_a_step_fell(self):
        real = I2.pilot_steps
        for n in (1, 2):
            def fell(*a, n=n):
                out = real(*a)
                tag, h, whole, late = out[n]
                out[n] = (tag, h, whole, h - 0.01)
                return out
            with self.subTest(depth=n), mock.patch.object(I2, "pilot_steps", fell):
                stops(self, I2.figures, "the pilot's tokens a step fell")

    def test_phase_hs_gain_not_lower_at_the_cap(self):
        with mock.patch.object(I2, "geo_pairs", lambda rows, a, b, blocks, ps: 1.5 if len(ps) > 50 else 1.3):
            stops(self, I2.figures, "Phase H's lower gain at the cap")

    def test_the_new_files_gain_not_lower_over_the_long_set(self):
        real = I2.IP.components
        for n in I2.DEPTHS:
            def comp(rows, a, b, ps, blocks, n=n):
                c = real(rows, a, b, ps, blocks)
                if a == I2.ARM[n] and b == I2.BASE and len(ps) == 51:
                    c = dict(c, m=c["m"] + 1.0)
                return c
            with self.subTest(depth=n), mock.patch.object(I2.IP, "components", comp):
                stops(self, I2.figures, "the long set's gain is not lower")

    def test_the_long_set_at_the_cap_otherwise(self):
        real = I2.load_m1
        rows0, order, *_ = real()
        long_set = re.findall(r"`([^`]+)`", re.search(r"^Its prompts, in the prompt file's order: (.*)\.$",
                                                      I2.read("analysis/i_predictions_output.md"), re.M).group(1))
        for arm in (I2.BASE, *I2.ARM.values()):
            def lr(arm=arm):
                rows, o, blocks, data = real()
                rows = {k: dict(v) for k, v in rows.items()}
                for t in long_set:
                    for b in blocks:
                        if arm == I2.ARM[4]:
                            rows[(arm, b, t)]["predicted_n"] = I2.CAP_M
                        elif t == long_set[0]:
                            rows[(arm, b, t)]["predicted_n"] = I2.CAP_M - 1
                return rows, o, blocks, data
            with self.subTest(arm=arm), mock.patch.object(I2, "load_m1", lr):
                stops(self, I2.figures, "the sentence on the long set at the cap")

    def test_a_model_that_leaves_depth_2(self):
        with mock.patch.object(I2.IP, "phi2", lambda a, b, rho: 0.2):
            stops(self, I2.figures, "the model no longer keeps depth 2")

    def test_a_wrapped_line_that_reads_as_markdown(self):
        for lead in ("- ", "1. ", "# ", "| ", "> "):
            unit = "x" * 77 + " " + lead + "more words"
            with self.subTest(lead=lead):
                stops(self, lambda: I2.wrap(unit), "reads as Markdown")
        self.assertEqual(I2.wrap("a 5 % b"), "a 5 % b")


def shown_on(*pairs):
    return {p: True for p in pairs}


class TheRule(unittest.TestCase):
    """Question 1's rule over each alternative, each set and both directions."""

    def est(self, **kw):
        e = {(d, s): 1.0 for d in I2.ALTS for s in I2.SETS}
        e.update(kw.get("e", {}))
        return e

    def test_nothing_shown_keeps_depth_2(self):
        self.assertEqual(I2.rule({}, self.est()), 2)

    def test_one_set_alone_keeps_depth_2(self):
        for d in I2.ALTS:
            for s in I2.SETS:
                with self.subTest(alternative=d, set=s):
                    self.assertEqual(I2.rule(shown_on((d, s)), self.est()), 2)

    def test_both_sets_leave_for_that_alternative(self):
        for d in I2.ALTS:
            with self.subTest(alternative=d):
                self.assertEqual(I2.rule(shown_on((d, "all"), (d, "long")), self.est()), d)

    def test_two_alternatives_one_on_each_set_keep_depth_2(self):
        for a in I2.ALTS:
            for b in I2.ALTS:
                if a != b:
                    with self.subTest(on_all=a, on_long=b):
                        self.assertEqual(I2.rule(shown_on((a, "all"), (b, "long")), self.est()), 2)

    def test_among_passing_the_higher_smaller_estimate(self):
        # each pair, each order: the one whose smaller estimate is higher wins, whichever set holds it
        for a in I2.ALTS:
            for b in I2.ALTS:
                if a == b:
                    continue
                sh = shown_on((a, "all"), (a, "long"), (b, "all"), (b, "long"))
                for low in I2.SETS:
                    hi_ = "long" if low == "all" else "all"
                    # a: higher on its better set, lower on its worse; b: even
                    e = self.est(e={(a, low): 1.030, (a, hi_): 1.090, (b, "all"): 1.040, (b, "long"): 1.040})
                    with self.subTest(a=a, b=b, a_low_on=low):
                        self.assertEqual(I2.rule(sh, e), b)
                    e = self.est(e={(a, low): 1.050, (a, hi_): 1.060, (b, "all"): 1.040, (b, "long"): 1.070})
                    with self.subTest(a=a, b=b, a_low_on=low, flipped=True):
                        self.assertEqual(I2.rule(sh, e), a)

    def test_not_the_higher_estimate_over_the_100_prompts(self):
        # the choice considered and not taken
        sh = shown_on((1, "all"), (1, "long"), (3, "all"), (3, "long"))
        e = self.est(e={(1, "all"): 1.08, (1, "long"): 1.025, (3, "all"): 1.04, (3, "long"): 1.04})
        self.assertEqual(I2.rule(sh, e), 3)

    def test_a_tie_goes_to_the_smaller_depth(self):
        for a, b in ((1, 3), (1, 4), (3, 4)):
            sh = shown_on((a, "all"), (a, "long"), (b, "all"), (b, "long"))
            e = self.est(e={(a, "all"): 1.05, (a, "long"): 1.03001, (b, "all"): 1.06, (b, "long"): 1.03004})
            with self.subTest(pair=(a, b)):
                self.assertEqual(I2.rule(sh, e), a)
            e = self.est(e={(b, "all"): 1.05, (b, "long"): 1.03001, (a, "all"): 1.06, (a, "long"): 1.03004})
            with self.subTest(pair=(a, b), swapped=True):
                self.assertEqual(I2.rule(sh, e), a)

    def test_three_passing(self):
        sh = shown_on(*((d, s) for d in I2.ALTS for s in I2.SETS))
        for win in I2.ALTS:
            e = self.est(e={(d, s): (1.06 if d == win else 1.04) for d in I2.ALTS for s in I2.SETS})
            with self.subTest(winner=win):
                self.assertEqual(I2.rule(sh, e), win)


class TheDecision(unittest.TestCase):
    ALL = {n: True for n in I2.DEPTHS}

    def test_no_decision_without_verdicts_or_a_positive_control(self):
        for gated, pc in ((True, True), (False, False), (True, False)):
            with self.subTest(gated=gated, positive_control=pc):
                self.assertIsNone(I2.setting(gated, pc, set(), 3, self.ALL))
                for arm in (I2.ARM[2], I2.NOSTREAM):
                    self.assertEqual(I2.setting(gated, pc, {arm}, 3, self.ALL), 0)
                for arm in (I2.ARM[1], I2.ARM[3], I2.ARM[4], I2.BASE):
                    self.assertIsNone(I2.setting(gated, pc, {arm}, 3, self.ALL))

    def test_the_chosen_depth_when_eligible(self):
        for d in (1, 2, 3, 4):
            with self.subTest(depth=d):
                self.assertEqual(I2.setting(False, True, set(), d, self.ALL), d)

    def test_an_ineligible_choice_falls_to_depth_2_then_the_smallest(self):
        for d in I2.ALTS:
            with self.subTest(depth=d):
                self.assertEqual(I2.setting(False, True, set(), d, dict(self.ALL) | {d: False}), 2)
                el = {n: n not in (d, 2) for n in I2.DEPTHS}
                self.assertEqual(I2.setting(False, True, set(), d, el), min(n for n in I2.DEPTHS if el[n]))
        self.assertEqual(I2.setting(False, True, set(), 2, {1: False, 2: False, 3: True, 4: True}), 3)
        self.assertEqual(I2.setting(False, True, set(), 3, {n: False for n in I2.DEPTHS}), 0)

    def test_an_arm_failing_the_crash_rule_is_not_eligible(self):
        for d in I2.ALTS:
            with self.subTest(depth=d):
                self.assertEqual(I2.setting(False, True, {I2.ARM[d]}, d, self.ALL), 2)
        for arms in ({I2.ARM[1]}, {I2.ARM[1], I2.ARM[4]}):
            with self.subTest(failing=arms):
                self.assertEqual(I2.setting(False, True, arms, 2, {1: True, 2: False, 3: True, 4: True}), 3)

    def test_a_depth_2_arm_failing_takes_no_decision_and_no_speculation(self):
        # the known negative is then not judged, whatever the caller says
        for arm in (I2.ARM[2], I2.NOSTREAM):
            for chosen in (1, 2, 3, 4):
                with self.subTest(arm=arm, chosen=chosen):
                    self.assertEqual(I2.setting(False, True, {arm}, chosen, self.ALL), 0)


class TheRevision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "i2_predictions.py"), "--section"], cwd=ROOT,
                           capture_output=True, timeout=300, env=ENV)
        cls.rc, cls.err, cls.sec = p.returncode, p.stderr.decode("utf-8", "replace"), p.stdout.decode("utf-8")

    def setUp(self):
        # a script that stops fails each test by assertion, not as an error of the class
        self.assertEqual(self.rc, 0, self.err)

    def test_the_revision_is_the_scripts(self):
        # heading to the end of Phase I's section: an insertion, deletion, rewrap, joined or split
        # paragraph, or word change anywhere in it fails here
        mine = revision()
        if mine != self.sec:
            diff = "\n".join(difflib.unified_diff(self.sec.splitlines(), mine.splitlines(), "the script's",
                                                  "PREREGISTRATION.md", lineterm="", n=1))
            self.fail("Phase I's revision is not the script's:\n" + diff)

    def test_the_revision_closes_phase_i_and_stands_apart(self):
        text = prereg()
        i = text.index("\n" + I2.HEADING + "\n")
        self.assertEqual(text[i - 1:i + 1], "\n\n")
        self.assertEqual(text.count(I2.HEADING), 1)
        after = text[i + 1 + len(self.sec):]
        self.assertTrue(after.startswith("\n## Phase M:"), after[:40])

    def test_the_earlier_text_stands_as_written(self):
        s = phase_i_section()
        earlier = s[:s.index(I2.HEADING)]
        self.assertEqual(hashlib.sha256(earlier.encode("utf-8")).hexdigest(), EARLIER_SHA)

    def test_every_decimal_in_the_revision_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        self.assertEqual(sorted(set(DECIMAL.findall(revision())) - out), [])

    def test_the_predictions_are_the_outputs_word_for_word(self):
        out = OUTPUT.read_text(encoding="utf-8")
        listed = re.search(r"^## Predictions, as registered\n\n(1\. .*?)\n\n", out, re.M | re.S).group(1)
        mine = re.search(r"^(1\. The known negative holds.*?)\n\nUnder the model", revision(), re.M | re.S).group(1)
        self.assertEqual(joined(mine), joined(listed))

    def test_the_new_file_is_the_records(self):
        r = json.loads(RECORD.read_text(encoding="utf-8"))
        size = r["listing"][r["new_rev"]][r["path"]]["size"]
        path = f"{I2.NEW_DIR}/{Path(r['path']).name}"
        sec = joined(phase_i_section())
        # bench/run_d.sh's pattern for the new file, as it reads Phase M's: once in Phase I's section
        got = re.findall(r"`models/UD-IQ4_XS-mtp1207/[A-Za-z0-9_.-]+-00001-of-00002\.gguf`, sha256 `[0-9a-f]{64}`, "
                         r"[0-9,]+ bytes", sec)
        self.assertEqual(got, [f"`{path}`, sha256 `{r['new_oid']}`, {size:,} bytes"])
        self.assertEqual(r["new_oid"], r["built_sha256"])

    def test_no_sentence_pairs_a_limit_with_seconds(self):
        bad = [s for s in sentences(revision()) if re.search(r"limit", s, re.I) and re.search(r"[0-9]+ s\b", s)]
        self.assertEqual(bad, [])
        adds = joined("".join(re.findall(r"^### .*?(?=^### |\Z)", phase_i_section(), re.M | re.S)))
        self.assertIsNone(ADDENDUM.search(adds))

    def test_the_parts_a_driver_reads_are_not_restated(self):
        rev = joined(revision())
        self.assertNotIn("A request unanswered within", rev)
        self.assertNotIn("BENCH_REQUEST_LIMITS", rev)
        self.assertNotIn("`bench/prompts/h_prompts.jsonl`, sha256", rev)
        self.assertNotIn("PROVENANCE.txt` (sha256", rev)

    def test_the_revision_fits_78_columns(self):
        self.assertEqual([x for x in revision().splitlines() if len(x) > 78], [])

    def test_the_arms_and_levels_are_the_scripts(self):
        rev = joined(revision())
        self.assertEqual(len(I2.ARMS), 6)
        self.assertEqual(I2.BLOCKS, len(I2.ARMS))
        self.assertIn(f"Six, in one 6 x 6 Williams square, six blocks, row order shuffled with seed {I2.SEED}", rev)
        for arm in (I2.BASE, I2.NOSTREAM, I2.ARM[2]):
            self.assertIn(f"`{arm}`", rev)
        self.assertIn("`spec-mtpe-nN-pr33778-mtp1207` for N = 1, 2, 3 and 4", rev)
        lv = I2.lv
        self.assertEqual((lv(I2.PC_LEVEL), lv(I2.CHOICE_ONE_SIDED), lv(I2.CHOICE_TWO_SIDED), lv(I2.Q2_LEVEL),
                          lv(I2.Q3_LEVEL)), ("98.75", "98.33", "96.67", "99.38", "98.75"))
        self.assertIn(f"{lv(I2.PC_LEVEL)} % (Bonferroni over four depths)", rev)
        self.assertIn(f"one-sided {lv(I2.CHOICE_ONE_SIDED)} % upper bound of that ratio (the upper end of the "
                      f"two-sided {lv(I2.CHOICE_TWO_SIDED)} % interval) lies below 0.98", rev)
        self.assertIn(f"{lv(I2.Q2_LEVEL)} % (Bonferroni over eight)", rev)
        self.assertIn(f"{lv(I2.Q3_LEVEL)} % (Bonferroni over four)", rev)
        self.assertIn("four of the six blocks in which both of its requests counted", rev)

    def test_the_seed_is_new(self):
        # no earlier phase's seed, in the registration or the drivers' table
        others = set(re.findall(r"\bseed (2026\d{4})\b", joined(prereg()[:prereg().index(I2.HEADING)])))
        others |= {str(v["seed"]) for v in D.RUNS.values()}
        self.assertNotIn(str(I2.SEED), others)
        self.assertEqual(re.findall(r"\bseed (2026\d{4})\b", joined(revision())), [str(I2.SEED)] * 2)


if __name__ == "__main__":
    unittest.main()
