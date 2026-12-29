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
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import h_more as HM  # noqa: E402
import h_predictions as HP  # noqa: E402
import layout as LY  # noqa: E402
from tests import documents as DOC  # noqa: E402

OUTPUT = ROOT / "analysis" / "h_predictions_output.md"
PROVENANCE = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
REPORT = ROOT / "analysis" / "h_report_h1_20261209_021336.md"
HP_ARMS = ("baseline", "spec-mtpe-n1", "spec-mtpe-n2", "baseline-pr33778", "spec-mtpe-n1-pr33778",
           "spec-mtpe-n2-pr33778")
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


def errata_part() -> str:
    """The errata added after the results (analysis/disclosures.py prints them; tests/test_disclosures.py
    holds them to it)."""
    s = phase_h_section()
    e = s.find("\n### Erratum")
    return "" if e < 0 else s[e + 1:]


def results_part() -> str:
    """From the results' heading to the section's end, or to the errata added after the results."""
    s = phase_h_section()
    i = s.find("\n" + RESULTS)
    if i < 0:
        return ""
    e = s.find("\n### Erratum", i)
    return s[i:] if e < 0 else s[i:e + 1]


def registered_results() -> str:
    """The results as written from analysis/h_report.py, before the later description."""
    s = results_part()
    i = s.find("\n" + DESCRIBED)
    return s if i < 0 else s[:i]


def described_part() -> str:
    s = results_part()
    i = s.find("\n" + DESCRIBED)
    return "" if i < 0 else s[i:]


def readme_h_section(text: str) -> str:
    """Phase H's section on its page: from `# H: ` to the next heading of level 1 or 2."""
    start = text.index("\n# H: ")
    ends = [i for i in (text.find("\n## ", start + 1), text.find("\n# ", start + 1)) if i > 0]
    return text[start:min(ends)] if ends else text[start:]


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

    def refused(self, edit, why, edit_data=None):
        real, real_load = HM.H.table, HM.H.load

        def loaded(run_dir):
            data = real_load(run_dir)
            if edit_data:
                edit_data(data)
            return data

        def doctored(attempts, *a, **k):
            tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
            edit(tab)
            return tab
        caught = None
        with mock.patch.object(HM.H, "table", doctored), mock.patch.object(HM.H, "load", loaded), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                HM.main([str(RUN)])
            except BaseException as e:  # a crash elsewhere must read as this check failing, not as an error
                caught = e
        self.assertIsInstance(caught, SystemExit, repr(caught))
        self.assertIn(why, str(caught))

    def test_phase_m_did_not_run_the_arms_again(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(HM, "M_RUN", Path(d)):
            self.refused(lambda tab: None, "Phase M did not run the #33778 build's arms again")

    def test_phase_i_measured_nothing_past_the_cap(self):
        with tempfile.TemporaryDirectory() as d:
            arm = Path(d) / "arm.json"
            arm.write_text(json.dumps({"rows": [{"predicted_n": HM.CAP}]}), encoding="utf-8")
            with mock.patch.object(HM, "I_ARM", arm):
                self.refused(lambda tab: None, "Phase I measured no response past 512 tokens")

    def test_a_prompt_with_no_counted_request(self):
        def drop(tab):
            for key in [k for k in tab if k[2] == "gsm665_math"]:
                del tab[key]
        self.refused(drop, "99 of the prompt file's 100 prompts")

    def test_a_missing_request(self):
        self.refused(lambda tab: tab.pop(("baseline", 0, "gsm665_math")), "the complete square")

    def test_a_prompt_left_out(self):
        self.refused(lambda tab: tab[("baseline", 0, "gsm665_math")]["row"].update(predicted_n=10), "left out")

    def one_row(self, arm: str, block: int, tag: str, **change):
        return lambda tab: tab[(arm, block, tag)]["row"].update(**change)

    CLASSES = ("every arm at the cap", "no arm at the cap", "some arms at the cap")

    def prompt_for(self, arm: str, cls: str, cap=None) -> str:
        """The middle prompt of a class (by every arm's length in block 0), where `arm` is at the
        cap or below it if `cap` says which; the middle, so neither the first nor the last."""
        tab = self.tab0()
        at = lambda a, t: tab[(a, 0, t)]["row"]["predicted_n"] == HM.CAP  # noqa: E731
        tags = sorted({k[2] for k in tab})
        pick = {self.CLASSES[0]: lambda t: all(at(a, t) for a in HP_ARMS),
                self.CLASSES[1]: lambda t: not any(at(a, t) for a in HP_ARMS),
                self.CLASSES[2]: lambda t: any(at(a, t) for a in HP_ARMS) and not all(at(a, t) for a in HP_ARMS)}[cls]
        found = [t for t in tags if pick(t) and (cap is None or at(arm, t) == cap)]
        self.assertTrue(found, (arm, cls, cap))
        return found[len(found) // 2]

    def every_case(self, classes, blocks):
        for arm in HP_ARMS:
            for cls in classes:
                for block in blocks:
                    yield arm, cls, block

    def test_a_response_past_the_cap(self):
        # one request of every arm, at a prompt of every class, early, middle and late
        for arm, cls, block in self.every_case(self.CLASSES, (0, 3, 5)):
            with self.subTest(arm=arm, cls=cls, block=block):
                tag = self.prompt_for(arm, cls)
                self.refused(self.one_row(arm, block, tag, predicted_n=HM.CAP + 1, finish_reason="length"),
                             "longer than 512")

    def scale(self, arm: str, cap: bool, by: float):
        """Every request of `arm` at (or below) the cap decoded `by` times as slowly."""
        def edit(tab):
            for (a, _, _), v in tab.items():
                if a == arm and (v["row"]["predicted_n"] == HM.CAP) == cap:
                    v["row"]["predicted_ms"] *= by
        return edit

    def lengths(self, arms, tags, n: int):
        """`tags`' responses from `arms` made `n` tokens long in every block, each at its
        own rate, ended by length at the cap and by stop below it."""
        tags = {tags} if isinstance(tags, str) else set(tags)

        def edit(tab):
            for (a, _, t), v in tab.items():
                if a in arms and t in tags:
                    r = v["row"]
                    r["predicted_ms"] *= n / r["predicted_n"]
                    r.update(predicted_n=n, finish_reason="length" if n == HM.CAP else "stop")
        return edit

    def tab0(self):
        return HM.H.table(HM.H.load(RUN)["attempts"])

    def tags_where(self, pred) -> list:
        tab = self.tab0()
        return [t for t in sorted({k[2] for k in tab}) if pred(t, lambda a: tab[(a, 0, t)]["row"]["predicted_n"])]

    MTP_ARMS = ("spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778")
    DEPTH_2 = ("spec-mtpe-n2", "spec-mtpe-n2-pr33778")

    def each(self, arms, cap: bool, by: float, why: str):
        """The check refuses whichever one of `arms` breaks it, every one in turn."""
        for arm in arms:
            with self.subTest(arm=arm):
                self.refused(self.scale(arm, cap, by), why)

    def test_an_mtp_arm_not_faster_than_its_baseline_at_the_cap(self):
        self.each(self.MTP_ARMS, True, 2.0, "not faster than its baseline at the cap")

    def test_an_mtp_arm_not_faster_than_its_baseline_before_the_cap(self):
        self.each(self.MTP_ARMS, False, 2.0, "not faster than its baseline before the cap")

    def test_mtps_gain_not_smaller_at_the_cap(self):
        # slowed before the cap until its gain there falls below its gain at the cap
        self.each(self.MTP_ARMS, False, 1.15, "MTP's gain is not smaller at the cap")

    def test_depth_1_not_below_depth_2_at_the_cap(self):
        self.each(self.DEPTH_2, True, 1.05, "depth 1 is not below depth 2 at the cap")

    def test_depth_1_not_below_depth_2_before_the_cap(self):
        self.each(self.DEPTH_2, False, 1.12, "depth 1 is not below depth 2 before the cap")

    def test_depth_2s_margin_not_smaller_at_the_cap(self):
        self.each(self.DEPTH_2, True, 0.93, "depth 2's margin is not smaller at the cap")

    def test_a_response_at_the_cap_that_did_not_end_by_length(self):
        # an end of sequence on the 512th token, in every arm, at a prompt every arm or only some reach
        for arm, cls, block in self.every_case((self.CLASSES[0], self.CLASSES[2]), (0, 3, 5)):
            with self.subTest(arm=arm, cls=cls, block=block):
                tag = self.prompt_for(arm, cls, cap=True)
                self.refused(self.one_row(arm, block, tag, finish_reason="stop"), "did not end by length")

    def test_a_response_below_the_cap_that_ended_by_length(self):
        for arm, cls, block in self.every_case((self.CLASSES[1], self.CLASSES[2]), (0, 3, 5)):
            with self.subTest(arm=arm, cls=cls, block=block):
                tag = self.prompt_for(arm, cls, cap=False)
                self.refused(self.one_row(arm, block, tag, finish_reason="length"), "below the cap ended by length")

    BASELINES = ("baseline", "baseline-pr33778")

    def test_a_general_question_below_the_cap(self):
        # every arm below it, and the two baselines alone below it
        tag = next(t for (a, b, t) in self.real_keys() if t.endswith("_general_qa"))
        for arms in (HP_ARMS, self.BASELINES):
            with self.subTest(arms=arms):
                self.refused(self.lengths(arms, tag, 480), "a general question below the cap")

    def test_a_maths_prompt_at_the_cap(self):
        # every arm at it, and the two baselines alone at it
        tag = next(t for (a, b, t) in self.real_keys() if t.endswith("_math"))
        for arms in (HP_ARMS, self.BASELINES):
            with self.subTest(arms=arms):
                self.refused(self.lengths(arms, tag, HM.CAP), "a maths prompt at the cap")

    DEPTH_1 = ("spec-mtpe-n1-pr33778", "spec-mtpe-n1")

    def test_the_two_builds_choices_with_different_counts(self):
        # either build's depth 1 leaving the cap, so that either build has the fewer prompts there
        tag = self.every_arm_at_the_cap("code")
        for arm in self.DEPTH_1:
            with self.subTest(arm=arm):
                self.refused(self.lengths((arm,), tag, 400), "numbers of prompts at the cap")

    def test_the_two_builds_choices_with_different_counts_before_the_cap(self):
        tag = self.tags_where(lambda t, n: t.endswith("_closed_qa") and all(n(a) < HM.CAP for a in HP_ARMS))[0]
        for arm in self.DEPTH_1:
            with self.subTest(arm=arm):
                self.refused(self.lengths((arm,), tag, HM.CAP), "numbers of prompts before the cap")

    def test_no_pair_with_one_response_at_the_cap(self):
        # every arm's response to a prompt as long as the baseline's
        tab = self.tab0()

        def edit(t2):
            for (a, b, t), v in t2.items():
                n = tab[("baseline", b, t)]["row"]["predicted_n"]
                r = v["row"]
                r["predicted_ms"] *= n / r["predicted_n"]
                r.update(predicted_n=n, finish_reason="length" if n == HM.CAP else "stop")
        self.refused(edit, "no pair has one response at the cap")

    def test_a_server_that_answered_in_two_blocks(self):
        # every arm, at a prompt of every class, a server of one block answering in a later one, the
        # next (as a runner keeping a server for the same arm across a block boundary would) or not
        for arm, cls, (first, later) in self.every_case(self.CLASSES, ((0, 4), (2, 5), (4, 5))):
            with self.subTest(arm=arm, cls=cls, blocks=(first, later)):
                tag = self.prompt_for(arm, cls)

                def edit(tab, arm=arm, tag=tag, first=first, later=later):
                    tab[(arm, later, tag)]["row"]["server_pid"] = tab[(arm, first, tag)]["row"]["server_pid"]
                self.refused(edit, "a server answered in two blocks")

    def slow_mixed(self, n1: str, n2: str, by: float):
        """`n2` made `by` times as slow at the prompts where it and `n1` fall on either side of the cap."""
        tab = self.tab0()
        mixed = {t for t in {k[2] for k in tab}
                 if (tab[(n1, 0, t)]["row"]["predicted_n"] == HM.CAP) != (tab[(n2, 0, t)]["row"]["predicted_n"] == HM.CAP)}
        self.assertTrue(mixed)

        def edit(t2):
            for (a, b, t), v in t2.items():
                if a == n2 and t in mixed:
                    v["row"]["predicted_ms"] *= by
        return edit

    BUILD_PAIRS = (("spec-mtpe-n1", "spec-mtpe-n2"), ("spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778"))

    def test_a_share_below_0(self):
        for n1, n2 in self.BUILD_PAIRS:
            with self.subTest(arm=n2):
                self.refused(self.slow_mixed(n1, n2, 5), "below 0 %")

    def test_a_share_above_100(self):
        for n1, n2 in self.BUILD_PAIRS:
            with self.subTest(arm=n2):
                self.refused(self.slow_mixed(n1, n2, 2), "above 100 %")

    def test_no_prompt_with_every_request_at_the_cap(self):
        capped = self.tags_where(lambda t, n: n("spec-mtpe-n2-pr33778") == HM.CAP)
        self.refused(self.lengths(("spec-mtpe-n2-pr33778",), capped, 500), "no prompt at which every request")

    def test_a_kind_the_sentence_names_with_no_prompt(self):
        def edit_data(data):
            for m in data["meta"].values():
                if m["kind"] == "closed_qa":
                    m["kind"] = "other"
        self.refused(lambda tab: None, "a kind the kinds sentence names has no prompt", edit_data)

    def test_an_arm_with_no_response_in_the_shortest_band(self):
        short = self.tags_where(lambda t, n: any(n(a) < 128 for a in HP_ARMS))
        self.refused(self.lengths(HP_ARMS, short, 200), "no response in a band the rate table prints")

    def test_a_comparison_with_no_pair_before_the_cap(self):
        tags = self.tags_where(lambda t, n: True)
        self.refused(self.lengths(HP_ARMS, tags, HM.CAP), "no pair before the cap")

    def test_the_two_baselines_lengths_differ(self):
        tag = self.every_arm_at_the_cap("code")
        self.refused(self.lengths(("baseline-pr33778",), tag, 400), "the two baselines' lengths differ")

    def test_a_counted_request_with_no_content(self):
        self.refused(lambda tab: tab[("baseline", 0, "gsm665_math")]["row"].update(content=None),
                     "no content field")

    def real_keys(self):
        data = HM.H.load(RUN)
        return list(HM.H.table(data["attempts"]))

    def every_arm_at_the_cap(self, kind: str) -> str:
        data = HM.H.load(RUN)
        tab = HM.H.table(data["attempts"])
        return next(t for t in sorted({k[2] for k in tab}) if t.endswith("_" + kind)
                    and all(tab[(a, 0, t)]["row"]["predicted_n"] == HM.CAP for a in HP_ARMS))

    def test_a_length_that_differs_between_blocks(self):
        # one block of every arm a little shorter, at a prompt of every class, the arm at or below the cap
        tab = self.tab0()
        for arm, cls, block in self.every_case(self.CLASSES, (0, 3, 5)):
            for cap in (True, False):
                if (cls, cap) in ((self.CLASSES[0], False), (self.CLASSES[1], True)):
                    continue
                with self.subTest(arm=arm, cls=cls, block=block, cap=cap):
                    tag = self.prompt_for(arm, cls, cap=cap)
                    n = tab[(arm, block, tag)]["row"]["predicted_n"]
                    self.refused(self.one_row(arm, block, tag, predicted_n=n - 7, finish_reason="stop"),
                                 "differs between blocks")

    def test_a_length_at_the_cap_in_one_block_and_below_it_in_another(self):
        # an arm at the cap in block 0 stopping before it in block 3, as MTP may after a new server start
        tab = self.tab0()
        for arm in HP_ARMS:
            with self.subTest(arm=arm):
                tag = sorted(k[2] for k, v in tab.items() if k[0] == arm and k[1] == 0
                             and v["row"]["predicted_n"] == HM.CAP)[-1]
                self.refused(self.one_row(arm, 3, tag, predicted_n=480, finish_reason="stop"), "differs between blocks")


class TheRegisteredSentence(unittest.TestCase):
    """Which comparisons' class at the cap is the registered set, worded from the data."""

    def test_none(self):
        self.assertEqual(HM.registered_sentence({"a over b": {1}, "c over d": {1, 2}}, {3}),
                         "None of the classes here, taken comparison by comparison, was registered.")

    def test_one_and_two_and_three(self):
        tail = ", the class at the cap is that set; the other classes here, taken comparison by comparison, " \
               "were not registered."
        self.assertEqual(HM.registered_sentence({"a over b": {1}, "c over d": {2}}, {2}), "For `c` over `d`" + tail)
        self.assertEqual(HM.registered_sentence({"a over b": {2}, "c over d": {2}, "e over f": {3}}, {2}),
                         "For `a` over `b` and `c` over `d`" + tail)
        self.assertEqual(HM.registered_sentence({"a over b": {2}, "c over d": {2}, "e over f": {2}}, {2}),
                         "For `a` over `b`, `c` over `d` and `e` over `f`" + tail)

    def test_a_name_inside_another_is_named_once(self):
        self.assertEqual(HM.registered_sentence({"n1 over b": {2}, "n1-x over b-x": {2}}, {2}).split(",")[0],
                         "For `n1` over `b` and `n1-x` over `b-x`")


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
        reg = more.split(f'## Text for PREREGISTRATION.md, under "{DESCRIBED}2026-12-09"')[1]
        reg, readme = (t.strip("\n") for t in reg.split("## Text for README.md, Phase H section"))
        # the section after its heading, character for character
        self.assertEqual(described_part().split("\n", 2)[2].strip("\n"), reg)
        # the paragraph, character for character but for its link's path, once, on Phase H's page
        section = readme_h_section("\n" + DOC.read(DOC.H_MORE))
        self.assertTrue(readme.startswith("Two limits were described after the results."))
        paras = [p for p in section.split("\n\n") if p.startswith("Two limits were described")]
        self.assertEqual(paras, [LY.relink(readme, DOC.H_MORE)])
        self.assertEqual(DOC.h_more_paragraph(), LY.relink(readme, DOC.H_MORE))
        self.assertEqual(DOC.everywhere().count("Two limits were described after the results."), 1)

    def test_the_readme_section_stops_at_the_next_subsection(self):
        text = "x\n# G: g\n\ng\n# H: h\n\nin H\n# I: i\n\nin I\n## Next\n\nlast\n"
        self.assertEqual(readme_h_section(text), "\n# H: h\n\nin H")
        self.assertEqual(readme_h_section(text.replace("# I: i\n\nin I\n", "")), "\n# H: h\n\nin H")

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
        self.assertEqual(registration_part() + results_part() + errata_part(), phase_h_section())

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
