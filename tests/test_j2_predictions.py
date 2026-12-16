"""Phase J's planning script (analysis/j2_predictions.py) and the section it prints.

The script's output is committed as analysis/j2_predictions_output.md, and its
`--section` prints PREREGISTRATION.md's "## Phase J:" section whole: these tests
run it again and compare both byte for byte, paragraph boundaries included;
check each of its guards; hold the section to the rules the earlier sections are
held to (every decimal one the output prints, the parts a driver reads once
each, no other sentence pairing a limit with seconds); and run question 1's rule
and the decision over every candidate, level and direction.
"""
from __future__ import annotations

import contextlib
import datetime
import difflib
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import d_report as D  # noqa: E402
import h_builds as HB  # noqa: E402
import i_report as IR  # noqa: E402
import j2_predictions as J2  # noqa: E402
import j_report as JR  # noqa: E402

OUTPUT = ROOT / "analysis" / "j2_predictions_output.md"
BUILD_RECORD = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
G_REPORT = ROOT / "analysis" / "g_report_g1_20261208_110258.md"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
N1, N2, N3 = J2.NEW[1], J2.NEW[2], J2.NEW[3]
MID, TOP = J2.LEVELS
RESULTS = "### Phase J results, "


def prereg() -> str:
    # bytes decoded, not read_text: universal newlines would read a CRLF line as LF
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def section() -> str:
    """Phase J's section as it stands: from its heading to the blank line before the next `## `, or the end."""
    text = prereg()
    i = text.find("\n" + J2.HEADING + "\n")
    assert i >= 0, "PREREGISTRATION.md has no Phase J section with the script's heading"
    rest = text[i + 1:]
    j = rest.find("\n## ", 1)
    return rest if j < 0 else rest[:j]


def registration() -> str:
    """Phase J's section up to its results, its addenda included; the whole section when there are none."""
    s = section()
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


# a Markdown heading, and a dated addendum's, the date right after `### ` (the pilot's addendum, "The pilot's
# addendum"); a wrapped line of the script's text may start with "#33778", which is no heading
HEADING = re.compile(r"#{1,6}( |$)")
ADDENDUM_HEADING = re.compile(r"### (\d{4}-\d\d-\d\d)\b")


def dated(line: str) -> bool:
    m = ADDENDUM_HEADING.match(line)
    if not m:
        return False
    try:
        datetime.date.fromisoformat(m.group(1))
    except ValueError:
        return False
    return True


def unformed(text: str) -> str:
    """The text with an addendum's form lines left out, as bench/run_d.sh's guard reads it."""
    return "\n".join(x for x in text.splitlines() if not JR.FORM_LINE.match(x))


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


def doctor_g(edit):
    """Phase G's table with `edit` applied to a copy of it."""
    real = J2.G.table

    def doctored(attempts, *a, **k):
        tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
        edit(tab)
        return tab
    return mock.patch.object(J2.G, "table", doctored)


def doctor_m(edit):
    real = J2.MR.table

    def doctored(attempts, *a, **k):
        tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
        edit(tab)
        return tab
    return mock.patch.object(J2.MR, "table", doctored)


def gains_with(**change):
    """m_gains with the named (file_depth=log change) entries moved."""
    real = J2.m_gains

    def moved(*a, **k):
        g = dict(real(*a, **k))
        for key, d in change.items():
            f, n = key.split("_")
            g[(f, int(n))] += d
        return g
    return mock.patch.object(J2, "m_gains", moved)


def g_reported(fam: str, label: str, lv: int) -> tuple[str, str, str]:
    """(ratio, lower, upper) of a row of Phase G's committed report, as it prints them."""
    m = re.search(rf"^\| {fam} \| {re.escape(label)} \| {lv:,} \| 8 \| 6 \| ([0-9.]+) \| ([0-9.]+) to ([0-9.]+) \(",
                  G_REPORT.read_text(encoding="utf-8"), re.M)
    assert m, f"Phase G's report has no {fam} row for {label} at {lv:,}"
    return m.groups()


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "j2_predictions.py")], cwd=ROOT,
                           capture_output=True, timeout=300, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        self.assertEqual(p.stdout.decode("utf-8"), OUTPUT.read_bytes().decode("utf-8"))

    def test_it_refuses_results_git_does_not_track(self):
        # each directory it reads, alone: Phase G's run and Phase M's, Phase M's load pilot, and Phase G's three
        # load pilots, its last for the memory margin and all three for the fallback's figures
        dirs = [(J2.RUN_G, J2.load_g1), (J2.RUN_M, J2.load_m1), (J2.PILOT_M, J2.figures),
                *((rel, J2.figures) for rel in J2.PILOTS_G.values())]
        self.assertEqual(len({rel for rel, _ in dirs}), 6)
        self.assertIn(J2.PILOT_G, {rel for rel, _ in dirs})
        for rel, fn in dirs:
            with self.subTest(dir=rel), mock.patch.object(
                    J2, "untracked_or_modified", lambda r, rel=rel: [f"{r}/extra.json"] if r == rel else []):
                stops(self, fn, f"{rel}: holds files git does not track")
        # and Phase H's run, which it reads through Phase I's loader and that loader's own check
        with self.subTest(dir=J2.IP.RUN_H), mock.patch.object(
                J2.IP, "untracked_or_modified", lambda r: [f"{r}/extra.json"] if r == J2.IP.RUN_H else []):
            stops(self, J2.figures, f"{J2.IP.RUN_H}: holds files git does not track")

    def test_a_loader_problem_in_phase_ms_run_stops_it(self):
        real = J2.MR.load

        def load(run):
            d = real(run)
            d["problems"] = ["a planted problem"]
            return d
        with mock.patch.object(J2.MR, "load", load):
            stops(self, J2.load_m1, "its loader reports problems")


class PhaseGsRun(unittest.TestCase):
    """load_g1's checks of Phase G's run, at each level the figures use and in every arm."""

    @classmethod
    def setUpClass(cls):
        cls.rows, cls.blocks, cls.data = J2.load_g1()

    def test_a_missing_request_stops_it(self):
        for arm in J2.G.ARMS:
            for lv in (J2.LOW, *J2.LEVELS):
                for doc, blk in (("b1", 0), ("c4", 5)):
                    key = (arm, blk, J2.G.tag_of(doc, lv))
                    with self.subTest(arm=arm, level=lv, doc=doc), doctor_g(lambda tab, key=key: tab.pop(key)):
                        stops(self, J2.load_g1, "the figures need every request")

    def test_a_cell_left_out_stops_it(self):
        for lv in (J2.LOW, *J2.LEVELS):
            with self.subTest(level=lv), mock.patch.object(J2.G, "left_out", lambda tab, lv=lv: {("c2", lv)}):
                stops(self, J2.load_g1, "cells left out")
        # a cell at a level the figures do not use is not a reason to stop
        with mock.patch.object(J2.G, "left_out", lambda tab: {("c2", 16384)}):
            runs(J2.load_g1)

    def test_a_length_that_differs_between_blocks_stops_it(self):
        # every arm, both levels and every document, in an early, a middle and a late block
        for arm in J2.G.ARMS:
            for lv in J2.LEVELS:
                for i, doc in enumerate(J2.DOCS):
                    key = (arm, (0, 3, 5)[i % 3], J2.G.tag_of(doc, lv))

                    def edit(tab, key=key):
                        tab[key]["row"]["predicted_n"] += 1
                    with self.subTest(arm=arm, level=lv, doc=doc), doctor_g(edit):
                        stops(self, J2.load_g1, "differs between blocks")

    def test_a_block_missing_from_every_arm_stops_it(self):
        # every request of the last block gone: no arm misses a request of the blocks left
        def edit(tab):
            for key in [k_ for k_ in tab if k_[1] == J2.G.REPEATS - 1]:
                tab.pop(key)
        with doctor_g(edit):
            stops(self, J2.load_g1, "the figures need every request")

    def test_another_context_stops_it(self):
        real = J2.G.load

        def load(run):
            d = real(run)
            d["ctx"] = "122880"
            return d
        with mock.patch.object(J2.G, "load", load):
            stops(self, J2.load_g1, "not 114688")


class PhaseMsRun(unittest.TestCase):
    def test_a_missing_request_stops_it(self):
        rows, order, blocks, _ = J2.load_m1()
        used = (J2.MP.OLD_BASE, J2.BASE, *(J2.MP.OLD[n] for n in (1, 2, 3)), *J2.NEW.values())
        for arm in used:
            for blk in (0, 9):
                key = (arm, blk, order[len(order) // 2])
                with self.subTest(arm=arm, block=blk), doctor_m(lambda tab, key=key: tab.pop(key)):
                    stops(self, J2.load_m1, "the figures need every request")

    def test_a_block_missing_from_every_arm_stops_it(self):
        def edit(tab):
            for key in [k_ for k_ in tab if k_[1] == J2.MR.REPEATS - 1]:
                tab.pop(key)
        with doctor_m(edit):
            stops(self, J2.load_m1, "the figures need every request")

    def test_a_prompt_left_out_stops_it(self):
        with mock.patch.object(J2.MR, "left_out", lambda tab: {"some_prompt"}):
            stops(self, J2.load_m1, "prompts left out")


class TheInputs(unittest.TestCase):
    def test_a_pattern_no_line_matches(self):
        stops(self, lambda: J2.grab(J2.M_REPORT, r"^no such line$"), "no line matches")

    def test_phase_ms_known_negative_line_otherwise(self):
        real = J2.read

        def read(rel):
            t = real(rel)
            return t.replace("within 0.99 to 1.01; text holds", "within 0.99 to 1.01; text fails") \
                if rel == J2.M_REPORT else t
        with mock.patch.object(J2, "read", read):
            stops(self, J2.m_known_negative, "no line matches")
        self.assertEqual(J2.m_known_negative(), ("1.0003", "0.9994", "1.0012"))

    def test_no_hang_limits_stops_it(self):
        # none, and each of the two levels missing in turn
        for got in (None, {65536: 180}, {113664: 300}, {1024: 120, 16384: 120, 65536: 180},
                    {1024: 120, 16384: 120, 113664: 300}):
            with self.subTest(limits=got), mock.patch.object(J2.G, "registered_limits", lambda top, got=got: got):
                stops(self, J2.figures, "gives no hang limits")

    def fallback(self, edit):
        man = json.loads((ROOT / J2.FALLBACK_MANIFEST).read_bytes())
        edit(man)
        tmp = tempfile.TemporaryDirectory(prefix="qwen4-j2-")
        self.addCleanup(tmp.cleanup)
        p = Path(tmp.name) / "manifest.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        return mock.patch.object(J2, "FALLBACK_MANIFEST", str(p))

    def test_a_fallback_manifest_with_other_levels(self):
        # each of the four levels in turn, a fifth level, the top level missing
        edits = {f"level {i} as {v}": (lambda man, i=i, v=v: man["lengths"].__setitem__(i, v))
                 for i, v in ((0, 1000), (1, 16383), (2, 65535), (3, 97280))}
        edits["a fifth level"] = lambda man: man["lengths"].append(113664)
        edits["the top level missing"] = lambda man: man["lengths"].pop()
        for what, edit in edits.items():
            with self.subTest(edit=what), self.fallback(edit):
                stops(self, J2.figures, "levels")

    def test_a_fallback_manifest_whose_lower_prompts_differ(self):
        # each document once, the levels below the top in turn and a different field each time: the prompts
        # are the manifest at -c 114688's entry for entry, not at one level or in one field
        docs = sorted({x["doc"] for x in json.loads((ROOT / J2.FALLBACK_MANIFEST).read_bytes())["prompts"]})
        self.assertEqual(len(docs), len(J2.DOCS))
        fields = (("n_tokens", "on"), ("start_char",), ("file_sha256",), ("user_sha256",))
        for i, doc in enumerate(docs):
            lv, path = J2.G.LOW[i % len(J2.G.LOW)], fields[i % len(fields)]

            def edit(man, doc=doc, lv=lv, path=path):
                x = next(x for x in man["prompts"] if x["doc"] == doc and x["length"] == lv)
                for key in path[:-1]:
                    x = x[key]
                x[path[-1]] = x[path[-1]] + 1 if isinstance(x[path[-1]], int) else "0" * len(x[path[-1]])
            with self.subTest(doc=doc, level=lv, field=".".join(path)), self.fallback(edit):
                stops(self, J2.figures, "its prompts below the top level are not")

    def test_telemetry_without_memory_samples(self):
        tmp = tempfile.TemporaryDirectory(prefix="qwen4-j2-")
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / "telemetry.csv").write_text("timestamp, memory.used [MiB]\n2026, [N/A]\n", encoding="utf-8")
        stops(self, lambda: J2.telemetry_peak(tmp.name), "no memory.used samples")

    def record(self, edit):
        r = json.loads((ROOT / J2.WEIGHTS).read_text(encoding="utf-8"))
        edit(r)
        real = J2.read
        return mock.patch.object(J2, "read", lambda rel: json.dumps(r) if rel == J2.WEIGHTS else real(rel))

    def test_a_files_record_otherwise(self):
        def no_link(r):
            r["shard2_link"]["same_inode"] = False

        def other_size(r):
            r["listing"][r["new_rev"]][r["shard2_link"]["old"]]["size"] += 1

        def other_oid(r):
            r["old_oid"] = "0" * 64
        def no_header(r):
            r["header_identical"] = False

        def other_build(r):
            r["built_sha256"] = "0" * 64
        for edit, why in ((no_link, "the record does not show"), (no_header, "the record does not show"),
                          (other_build, "the record does not show"), (other_size, "the listings do not give"),
                          (other_oid, "the listings do not give")):
            with self.subTest(edit=edit.__name__), self.record(edit):
                stops(self, J2.model_files, why)

    def test_phase_ms_section_otherwise(self):
        real = J2.read
        newf = "`models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, sha256\n"
        for old, new, why in (("11,520,258,240 bytes", "11,520,258,241 bytes", "Phase M's section does not give"),
                              # the new file's line alone: its size, then its sha256, as Phase M states them
                              (newf + "`9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`,\n"
                               "20,516,282,464 bytes", newf + "`9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`,\n"
                               "20,516,282,465 bytes", "does not name the two first files"),
                              # its sha256: given nowhere else in Phase M's section
                              (newf + "`9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`",
                               newf + "`9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1833`",
                               "Phase M's section does not give"),
                              # the line's form, its sha256 and size still there
                              (newf, newf.replace("`, sha256", "` (sha256"), "does not name the two first files"),
                              ("`models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`",
                               "`models/UD-IQ4_XS/other.gguf`", "does not name the two first files")):
            def read(rel, old=old, new=new):
                t = real(rel)
                if rel != J2.PREREG:
                    return t
                i = t.index("\n## Phase M:")
                return t[:i] + t[i:].replace(old, new)
            with self.subTest(change=old), mock.patch.object(J2, "read", read):
                stops(self, J2.model_files, why)
        self.assertEqual([f[0] for f in J2.model_files()],
                         ["models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                          "models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                          "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"])

    def test_phase_gs_cost_line_otherwise(self):
        real = J2.read
        with mock.patch.object(J2, "read", lambda rel: real(rel).replace("and the six blocks at 3.30 h",
                                                                         "and six blocks at 3.30 h")):
            stops(self, J2.g_cost_line, "gives no cost line")
        self.assertEqual(J2.g_cost_line(), "3.30")
        with mock.patch.object(J2, "read", lambda rel: real(rel).replace("and the six blocks at 3.30 h",
                                                                         "and the six blocks at 3.31 h")):
            self.assertEqual(J2.g_cost_line(), "3.31")

    def test_a_pilot_record_without_a_peak(self):
        tmp = tempfile.TemporaryDirectory(prefix="qwen4-j2-")
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name) / "m1"
        d.mkdir()
        (d / "arm__rep0.json").write_text(json.dumps({"arm": "arm", "load_pilot": {}}), encoding="utf-8")
        with mock.patch.object(J2, "untracked_or_modified", lambda r: []):
            stops(self, lambda: J2.peaks(tmp.name), "no load_pilot.peak_mib")
        (d / "arm__rep0.json").unlink()
        with mock.patch.object(J2, "untracked_or_modified", lambda r: []):
            stops(self, lambda: J2.peaks(tmp.name), "no load pilot records")


class TheTextFits(unittest.TestCase):
    """figures() stops when Phase G's or Phase M's data no longer fit the words it prints."""

    def test_a_code_response_below_the_cap(self):
        def edit(tab):
            for (a, b, t), v in tab.items():
                if t == J2.G.tag_of("c3", MID):
                    v["row"]["predicted_n"] = 500
        with doctor_g(edit):
            stops(self, J2.figures, "Phase G's lengths are not what the text says")

    def test_a_book_response_at_the_cap(self):
        def edit(tab):
            for (a, b, t), v in tab.items():
                if t == J2.G.tag_of("b2", TOP):
                    v["row"]["predicted_n"] = J2.GEN
        with doctor_g(edit):
            stops(self, J2.figures, "Phase G's lengths are not what the text says")

    def test_mtps_prompt_time_otherwise(self):
        # depth 1's prompt 5 % slower than depth 2's, or no slower than the baseline's, at either level
        for lv in J2.LEVELS:
            for arm, f in ((J2.G_N1, 1.05), (J2.G_BASE, 1.12)):
                def edit(tab, lv=lv, arm=arm, f=f):
                    for (a, b, t), v in tab.items():
                        if a == arm and t.endswith(f"_{lv}"):
                            v["row"]["prompt_ms"] *= f
                with self.subTest(level=lv, arm=arm), doctor_g(edit):
                    stops(self, J2.figures, "MTP's prompt time differs")

    def test_the_capped_cells_would_keep_enough_documents(self):
        with mock.patch.object(J2, "MAX_DOCS_OUT", 5):
            stops(self, J2.figures, "would keep enough documents")

    def test_phase_gs_choice_otherwise(self):
        # shown at both levels, and at neither
        for near in (0.99, 0.96):
            with self.subTest(near=near), mock.patch.object(J2, "NEAR", near):
                stops(self, J2.figures, "Phase G's choice is not shown")

    def test_depth_2s_margin_not_shrinking(self):
        real = J2.g_estimate
        # larger at 113,664 than at 65,536, or at 65,536 than at 1,024
        for lv, d in ((TOP, 0.05), (J2.LOW, -0.05)):
            def g_estimate(rows, a, b, lv_, blocks, lv=lv, d=d):
                v = real(rows, a, b, lv_, blocks)
                return v + d if (a, b, lv_) == (J2.G_N2, J2.G_N1, lv) else v
            with self.subTest(level=lv), mock.patch.object(J2, "g_estimate", g_estimate):
                stops(self, J2.figures, "does not shrink")

    def test_phase_ms_head_otherwise(self):
        for change in ({"new_1": 0.02}, {"new_2": -0.05}, {"new_3": -0.10}):
            with self.subTest(change=change), gains_with(**change):
                stops(self, J2.figures, "Phase M's head is not slower")

    def test_a_scenario_with_the_old_file_at_depth_1_not_below(self):
        with gains_with(old_2=-0.12, new_2=-0.05):
            stops(self, J2.figures, "is not below the new file at depth 2")

    def test_a_model_that_does_not_give_depth_2(self):
        # the rule's chance of depth 2 no longer near 1 in a, b or d: in a and d by giving depth 3 every draw
        # in which both pass; in b, where depth 3 never passes, by depth 2's rate 3 % lower there alone
        real = J2.simulate
        for sc in ("a", "d"):
            def simulate(mod, se_q, thr, which, rho, sc=sc):
                p = dict(real(mod, se_q, thr, which, rho))
                p[(sc, "both", J2.NEW[2])], p[(sc, "both", J2.NEW[3])] = 0.0, 1.0
                return p
            with self.subTest(scenario=sc), mock.patch.object(J2, "simulate", simulate):
                stops(self, J2.figures, "prediction 4's words do not fit")
        real_sh = J2.shifts

        def shifts(rows, k, blocks, gain, e, h, sc):
            sh = dict(real_sh(rows, k, blocks, gain, e, h, sc))
            if sc == "b":
                for lv in J2.LEVELS:
                    sh[(J2.NEW[2], lv)] -= 0.03
            return sh
        with self.subTest(scenario="b"), mock.patch.object(J2, "shifts", shifts):
            stops(self, J2.figures, "prediction 4's words do not fit")

    def test_a_model_that_gives_depth_2_where_both_gains_are_gone(self):
        # the rule on the scenarios' point ratios gives depth 2 in every scenario, the simulation as it was
        real_rule, real_sim = J2.rule, J2.simulate

        def simulate(*a):
            with mock.patch.object(J2, "rule", real_rule):
                return real_sim(*a)
        with mock.patch.object(J2, "rule", lambda shown, est: J2.NEW[2]), \
                mock.patch.object(J2, "simulate", simulate):
            stops(self, J2.figures, "prediction 4's words do not fit")

    def test_depth_3_in_a_not_passing_below_depth_2(self):
        # each condition alone: depth 3 below depth 2 but not passing; depth 3 passing but above depth 2
        for change in (-0.05, 0.03):
            with self.subTest(new_3=change), gains_with(new_3=change):
                stops(self, J2.figures, "in a depth 3 does not pass")

    def test_a_row_of_the_rules_chances_otherwise(self):
        pp = {("a", N2): 1.0, ("a", N3): 0.9}
        self.assertIsNone(J2.row_problem({J2.O1: 0.0, N2: 0.99, N3: 0.01}, pp, "a"))
        for row, why in (({J2.O1: 0.0, N2: 1.0, N3: 0.003}, "sum to more than 1"),
                         ({J2.O1: -0.01, N2: 1.0, N3: 0.0}, "below 0"),
                         ({J2.O1: 0.0, N2: 0.05, N3: 0.95}, "more often than it passes")):
            with self.subTest(row=row):
                self.assertIn(why, J2.row_problem(row, pp, "a") or "")

    def test_a_chance_of_both_passing_above_either_stops_it(self):
        with mock.patch.object(J2.IP, "phi2", lambda a, b, rho, n=4000: 1.0):
            stops(self, J2.figures, "below 0")

    def test_a_correlation_out_of_range(self):
        for v in (1.2, -0.1):
            with self.subTest(value=v), mock.patch.object(J2, "corr_of", lambda a, b, c, v=v: v):
                stops(self, J2.figures, "a derived correlation is not between 0 and 1")

    def test_the_two_files_peaking_apart(self):
        real = J2.peaks
        # one file's arm moved, or depth 3 below depth 2 on both files alike
        for arms, d in (((N1,), 2), ((J2.BASE,), -2), ((N3,), -4), ((N3, J2.MP.OLD[3]), -4)):
            def peaks(rel, arms=arms, d=d):
                p = dict(real(rel))
                if rel == J2.PILOT_M:
                    for arm in arms:
                        p[arm] += d
                return p
            with self.subTest(arms=arms), mock.patch.object(J2, "peaks", peaks):
                stops(self, J2.figures, "the two files' peaks differ")

    def test_the_registered_design_dearer(self):
        arms, _, loses = J2.OPTIONS["a"]
        with mock.patch.dict(J2.OPTIONS, {"a": (arms, 4, loses)}):
            stops(self, J2.figures, "not cheaper than five arms")
        # 10 h or more, though still cheaper than five arms
        reg, _, rl = J2.OPTIONS["c"]
        with mock.patch.dict(J2.OPTIONS, {"a": (arms, 30, loses), "c": (reg, 18, rl)}):
            stops(self, J2.figures, "not under 10 h")

    def test_a_wrapped_line_that_reads_as_markdown(self):
        for lead in ("- ", "1. ", "# ", "| ", "> "):
            unit = "x" * 77 + " " + lead + "more words"
            with self.subTest(lead=lead):
                stops(self, lambda: J2.wrap(unit), "reads as Markdown")
        self.assertEqual(J2.wrap("a 5 % b"), "a 5 % b")


def at(*pairs):
    return {p: True for p in pairs}


class TheModel(unittest.TestCase):
    def test_depth_3_over_depth_2_is_the_files_own_in_each_scenario(self):
        # the new file at depth 3 over the new file at depth 2 is the source file's Phase M ratio of depth 3 to
        # depth 2, times Phase G's change carried on: new in a and d, old in b, c and e
        rows, blocks, _ = J2.load_g1()
        mrows, order, mblocks, _ = J2.load_m1()
        k = J2.k_of(rows, blocks)
        gain, e, h = J2.m_gains(mrows, order, mblocks), J2.changes(rows, blocks), J2.h_effects()
        for sc, src in (("a", "new"), ("b", "old"), ("c", "old"), ("d", "new"), ("e", "old")):
            sh = J2.shifts(rows, k, blocks, gain, e, h, sc)
            for lv in J2.LEVELS:
                with self.subTest(scenario=sc, level=lv):
                    got = J2.model_ratio(rows, k, blocks, N3, N2, lv, sh)
                    want = math.exp(gain[(src, 3)] - gain[(src, 2)] + e[(3, lv)] - e[(2, lv)])
                    self.assertAlmostEqual(got, want, places=12)

    def test_phase_gs_estimates_are_its_reports(self):
        # the estimates the model starts from: Phase G's committed report's decision rows at the two levels and
        # its positive rows at 1,024, to the four decimals it prints
        rows, blocks, _ = J2.load_g1()
        for fam, levels in (("decision", J2.LEVELS), ("positive", (J2.LOW,))):
            for arm in (J2.G_N1, J2.G_N2):
                for lv in levels:
                    with self.subTest(family=fam, arm=arm, level=lv):
                        self.assertEqual(f"{math.exp(J2.g_estimate(rows, arm, J2.G_BASE, lv, blocks)):.4f}",
                                         g_reported(fam, arm, lv)[0])

    def test_the_window_is_the_shortest_response_and_reads_it_whole(self):
        rows, blocks, _ = J2.load_g1()
        k = J2.k_of(rows, blocks)
        for lv in J2.LEVELS:
            for p in J2.DOCS:
                with self.subTest(level=lv, doc=p):
                    self.assertEqual(k[(p, lv)], min(rows[(a, b, p, lv)]["predicted_n"]
                                                     for a in J2.G.ARMS for b in blocks))
                    for a in J2.G.ARMS:
                        r = rows[(a, 0, p, lv)]
                        n, ms = r["predicted_n"], r["predicted_ms"]
                        # a response of k tokens is read whole; over fewer, k tokens in the time of tokens 2 to
                        # k, its decode time taken as even over tokens 2 to n (the first token's is the prompt's)
                        self.assertEqual(J2.window_lrate(r, n), D.rate(r))
                        self.assertAlmostEqual(J2.window_lrate(r, 32), math.log(32 / (ms * 31 / (n - 1))), places=12)
                        self.assertGreater(J2.window_lrate(r, 32), D.rate(r))
        # whichever arm gives the shortest response, in whichever block, sets k
        for i, arm in enumerate(J2.G.ARMS):
            for lv in J2.LEVELS:
                for j, doc in enumerate(J2.DOCS):
                    key = (arm, blocks[(i + 2 * j) % len(blocks)], doc, lv)
                    short = dict(rows)
                    short[key] = dict(rows[key], predicted_n=40)
                    with self.subTest(shortest=key):
                        self.assertEqual(J2.k_of(short, blocks)[(doc, lv)], 40)


class TheRule(unittest.TestCase):
    """Question 1's rule over each candidate, each level and both directions."""

    def est(self, e=None):
        out = {(x, lv): 1.0 for x in J2.CANDIDATES for lv in J2.LEVELS}
        out.update(e or {})
        return out

    def test_nothing_shown_keeps_the_old_file_at_depth_1(self):
        self.assertEqual(J2.rule({}, self.est()), J2.O1)

    def test_one_level_alone_keeps_the_old_file_at_depth_1(self):
        for x in J2.CANDIDATES:
            for lv in J2.LEVELS:
                with self.subTest(candidate=x, level=lv):
                    self.assertEqual(J2.rule(at((x, lv)), self.est({(x, lv): 1.08})), J2.O1)

    def test_both_levels_leave_for_that_candidate(self):
        for x in J2.CANDIDATES:
            with self.subTest(candidate=x):
                self.assertEqual(J2.rule(at((x, MID), (x, TOP)), self.est()), x)

    def test_one_candidate_at_each_level_keeps_the_old_file(self):
        for a, b in ((N2, N3), (N3, N2)):
            with self.subTest(at_mid=a):
                self.assertEqual(J2.rule(at((a, MID), (b, TOP)), self.est()), J2.O1)

    def test_the_smaller_depth_unless_the_larger_is_more_than_2_percent_faster(self):
        both = at(*((x, lv) for x in J2.CANDIDATES for lv in J2.LEVELS))
        # depth 3 faster by 1 %: depth 2; by 3 %: depth 3; depth 2 the faster: depth 2
        self.assertEqual(J2.rule(both, self.est({(N2, MID): 1.06, (N2, TOP): 1.06, (N3, MID): 1.0706,
                                                 (N3, TOP): 1.0706})), N2)
        self.assertEqual(J2.rule(both, self.est({(N2, MID): 1.06, (N2, TOP): 1.06, (N3, MID): 1.0918,
                                                 (N3, TOP): 1.0918})), N3)
        self.assertEqual(J2.rule(both, self.est({(N2, MID): 1.10, (N2, TOP): 1.10, (N3, MID): 1.06,
                                                 (N3, TOP): 1.06})), N2)

    def test_at_exactly_2_percent_the_smaller_depth_stays(self):
        both = at(*((x, lv) for x in J2.CANDIDATES for lv in J2.LEVELS))
        self.assertEqual(J2.rule(both, self.est({(N2, MID): 0.98, (N2, TOP): 0.98, (N3, MID): 1.0,
                                                 (N3, TOP): 1.0})), N2)

    def test_just_beyond_2_percent_the_larger_depth(self):
        both = at(*((x, lv) for x in J2.CANDIDATES for lv in J2.LEVELS))
        self.assertEqual(J2.rule(both, self.est({(N2, MID): 0.9795, (N2, TOP): 0.9795, (N3, MID): 1.0,
                                                 (N3, TOP): 1.0})), N3)

    def test_each_candidate_is_taken_at_its_smaller_estimate(self):
        # depth 3 the higher at 65,536 by far, but lower at 113,664: its smaller estimate decides
        both = at(*((x, lv) for x in J2.CANDIDATES for lv in J2.LEVELS))
        for lo_at in J2.LEVELS:
            hi_at = TOP if lo_at == MID else MID
            e = {(N2, MID): 1.06, (N2, TOP): 1.06, (N3, hi_at): 1.20, (N3, lo_at): 1.05}
            with self.subTest(depth_3_low_at=lo_at):
                self.assertEqual(J2.rule(both, self.est(e)), N2)
            e = {(N3, MID): 1.10, (N3, TOP): 1.10, (N2, hi_at): 1.20, (N2, lo_at): 1.05}
            with self.subTest(depth_2_low_at=lo_at):
                self.assertEqual(J2.rule(both, self.est(e)), N3)

    def test_the_reference_is_the_higher_smaller_estimate(self):
        # depth 2 the reference: depth 3 near it is not chosen over it; a passing depth 3 alone is
        both = at(*((x, lv) for x in J2.CANDIDATES for lv in J2.LEVELS))
        self.assertEqual(J2.rule(both, self.est({(N2, MID): 1.12, (N2, TOP): 1.12, (N3, MID): 1.05,
                                                 (N3, TOP): 1.05})), N2)
        self.assertEqual(J2.rule(at((N3, MID), (N3, TOP)), self.est({(N2, MID): 1.12, (N2, TOP): 1.12})), N3)


class TheDecision(unittest.TestCase):
    """The decision with every comparison judged, with crash-rule failures, and with comparisons not judged,
    each read as unknown: a setting only when every outcome they could have gives the same one."""

    def q1(self, passing=(), unknown=()):
        """Question 1's verdicts: True at both levels for each candidate in `passing`, None at the cells in
        `unknown`, False elsewhere."""
        sh = {(x, lv): x in passing for x in J2.CANDIDATES for lv in J2.LEVELS}
        sh.update({c: None for c in unknown})
        return sh

    def est(self, **kw):
        e = {(x, lv): 1.08 for x in J2.CANDIDATES for lv in J2.LEVELS}
        e.update(kw)
        return e

    def elig(self, yes=J2.SETTINGS, unknown=()):
        """Eligibility at each level: True for the arms in `yes`, None at the cells in `unknown`, False else."""
        el = {(x, lv): x in yes for x in J2.SETTINGS for lv in J2.LEVELS}
        el.update({c: None for c in unknown})
        return el

    def decide(self, failing=(), q1=None, est=None, elig=None, gated=False, pc=True):
        return J2.setting(gated, pc, set(failing), self.q1() if q1 is None else q1,
                          self.est() if est is None else est, self.elig() if elig is None else elig)

    def test_no_decision_without_verdicts_or_a_positive_control(self):
        for gated, pc in ((True, True), (False, False), (True, False)):
            with self.subTest(gated=gated, pc=pc):
                self.assertIsNone(self.decide(gated=gated, pc=pc, q1=self.q1((N2,))))
                self.assertEqual(self.decide(failing={J2.O1}, gated=gated, pc=pc), "none")

    def test_the_rules_arm_when_eligible(self):
        self.assertEqual(self.decide(), J2.O1)
        for x in J2.CANDIDATES:
            with self.subTest(passes=x):
                self.assertEqual(self.decide(q1=self.q1((x,))), x)

    def test_an_ineligible_choice_falls_to_the_other_passing_candidate_then_the_old_file(self):
        both = self.q1(J2.CANDIDATES)
        for chosen, other in ((N2, N3), (N3, N2)):
            e = self.est(**{}) if chosen == N2 else {(x, lv): (1.20 if x == N3 else 1.08)
                                                     for x in J2.CANDIDATES for lv in J2.LEVELS}
            with self.subTest(chosen=chosen):
                self.assertEqual(self.decide(q1=both, est=e), chosen)
                self.assertEqual(self.decide(q1=both, est=e, elig=self.elig((J2.O1, other))), other)
                self.assertEqual(self.decide(q1=both, est=e, elig=self.elig((J2.O1,))), J2.O1)
        # one candidate passes and is not eligible: the old file at depth 1, then the other candidate
        self.assertEqual(self.decide(q1=self.q1((N3,)), elig=self.elig((J2.O1, N2))), J2.O1)
        self.assertEqual(self.decide(q1=self.q1((N3,)), elig=self.elig((N2,))), N2)
        self.assertEqual(self.decide(q1=self.q1((N2,)), elig=self.elig((N3,))), N3)
        self.assertEqual(self.decide(q1=self.q1((N2,)), elig=self.elig(())), "none")

    def test_an_arm_failing_the_crash_rule_neither_passes_nor_is_eligible(self):
        self.assertEqual(self.decide(failing={N3}, q1=self.q1((N3,))), J2.O1)
        self.assertEqual(self.decide(failing={J2.O1}), N2)
        self.assertEqual(self.decide(failing={J2.O1, N3}, elig=self.elig((J2.O1, N3))), "none")

    def test_an_arm_not_eligible_at_one_level_is_not_eligible(self):
        for lv in J2.LEVELS:
            el = self.elig()
            el[(N2, lv)] = False
            with self.subTest(level=lv):
                self.assertEqual(self.decide(q1=self.q1((N2,)), elig=el), J2.O1)

    def test_the_old_file_failing_with_question_1_unknown(self):
        # nothing to compare: no candidate passes, and the fallback gives the new file at depth 2
        unk = [(x, lv) for x in J2.CANDIDATES for lv in J2.LEVELS]
        e = {key: None for key in unk}
        self.assertEqual(self.decide(failing={J2.O1}, q1=self.q1(unknown=unk), est=e), N2)
        # a candidate shown against the failing old file does not pass either
        self.assertEqual(self.decide(failing={J2.O1}, q1=self.q1((N3,))), N2)
        # and with every setting's eligibility unknown too: no speculation, not the failing old file
        self.assertEqual(self.decide(failing={J2.O1}, q1=self.q1(unknown=unk), est=e,
                                     elig=self.elig(unknown=[(x, lv) for x in J2.CANDIDATES for lv in J2.LEVELS])),
                         "none")

    def test_a_depth_2_arm_failing_takes_no_decision(self):
        for arm in (N2, J2.NOSTREAM):
            with self.subTest(arm=arm):
                self.assertIsNone(self.decide(failing={arm}, q1=self.q1((N3,))))
                self.assertEqual(self.decide(failing={arm, J2.O1}, q1=self.q1((N3,))), "none")

    def test_a_comparison_not_judged_that_could_change_the_setting_takes_no_decision(self):
        # the baseline short at the top level: every arm's eligibility unknown there
        for lv in J2.LEVELS:
            unk = [(x, lv) for x in J2.SETTINGS]
            with self.subTest(eligibility_unknown_at=lv):
                self.assertIsNone(self.decide(elig=self.elig(unknown=unk)))
                self.assertIsNone(self.decide(q1=self.q1((N2,)), elig=self.elig(unknown=unk)))
        # the old file at depth 1 short at a level: question 1 unknown there for both candidates
        for x in J2.CANDIDATES:
            for lv in J2.LEVELS:
                other = TOP if lv == MID else MID
                q = self.q1()
                q[(x, other)] = True
                q[(x, lv)] = None
                with self.subTest(candidate=x, unknown_at=lv):
                    self.assertIsNone(self.decide(q1=q))

    def test_a_comparison_not_judged_that_cannot_change_the_setting_is_decided(self):
        # a candidate not shown at its other level cannot pass whatever the unknown cell is
        for x in J2.CANDIDATES:
            for lv in J2.LEVELS:
                with self.subTest(candidate=x, unknown_at=lv):
                    self.assertEqual(self.decide(q1=self.q1(unknown=[(x, lv)])), J2.O1)
        # the passing candidate eligible: another arm's eligibility unknown changes nothing
        for arm in (J2.O1, N3):
            for lv in J2.LEVELS:
                with self.subTest(eligibility_unknown=arm, at=lv):
                    self.assertEqual(self.decide(q1=self.q1((N2,)), elig=self.elig(unknown=[(arm, lv)])), N2)
        # an arm failing the crash rule: its unknown cells are no outcome at all
        self.assertEqual(self.decide(failing={N3}, q1=self.q1(unknown=[(N3, MID)])), J2.O1)

    def test_two_passing_candidates_with_an_estimate_not_judged(self):
        # either could be chosen: the same setting only if both lead to it
        e = self.est()
        e[(N3, TOP)] = None
        both = self.q1(J2.CANDIDATES)
        self.assertIsNone(self.decide(q1=both, est=e))
        self.assertEqual(self.decide(q1=both, est=e, elig=self.elig((N2,))), N2)


class TheConstants(unittest.TestCase):
    def test_every_design_has_the_blocks_the_square_needs(self):
        for key, (arms, nb, _) in J2.OPTIONS.items():
            with self.subTest(design=key):
                need = len(arms) if len(arms) % 2 == 0 else 2 * len(arms)
                self.assertEqual(nb % need, 0)
                self.assertEqual(len(set(arms)), len(arms))
        self.assertEqual(J2.OPTIONS[J2.REGISTERED][:2], (J2.ARMS, J2.BLOCKS))

    def test_the_levels(self):
        lv = J2.lv_pct
        self.assertEqual((lv(J2.KN_LEVEL), lv(J2.PC_LEVEL), lv(J2.CHOICE_ONE_SIDED), lv(J2.CHOICE_TWO_SIDED),
                          lv(J2.Q2_LEVEL)), ("90", "99.17", "97.5", "95", "97.5"))
        self.assertEqual(J2.SETTINGS, (J2.O1, N2, N3))
        self.assertEqual(J2.ARMS, (J2.BASE, J2.O1, N1, N2, N3, J2.NOSTREAM))


class TheSection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "j2_predictions.py"), "--section"], cwd=ROOT,
                           capture_output=True, timeout=300, env=ENV)
        cls.rc, cls.err, cls.sec = p.returncode, p.stderr.decode("utf-8", "replace"), p.stdout.decode("utf-8")

    def setUp(self):
        # a script that stops fails each test by assertion, not as an error of the class
        self.assertEqual(self.rc, 0, self.err)

    def test_the_section_is_the_scripts(self):
        # heading to the end of the script's text: an insertion, deletion, rewrap, joined or split paragraph,
        # or word change anywhere in it fails here; after it, dated `### ` addenda alone, which the tests below
        # read as bench/run_d.sh reads them, and then the results, the section's last part
        # (tests/test_j_results.py)
        mine = registration()[:len(self.sec)]
        rest = registration()[len(self.sec):]
        if rest:
            self.assertTrue(rest.startswith("\n### "), rest[:60])
            heads = [x for x in rest.splitlines() if HEADING.match(x)]
            self.assertTrue(heads and dated(heads[0]), heads[:1])
            self.assertEqual([x for x in heads if not dated(x)], [])
        if mine != self.sec:
            diff = "\n".join(difflib.unified_diff(self.sec.splitlines(), mine.splitlines(), "the script's",
                                                  "PREREGISTRATION.md", lineterm="", n=1))
            self.fail("Phase J's section is not the script's:\n" + diff)

    def test_the_section_follows_phase_m_and_stands_apart(self):
        text = prereg()
        i = text.index("\n" + J2.HEADING + "\n")
        self.assertEqual(text[i - 1:i + 1], "\n\n")
        self.assertNotEqual(text[i - 2:i - 1], "\n")
        self.assertEqual(text.count("\n## Phase J:"), 1)
        before = text[:i]
        self.assertGreater(before.rfind("\n## Phase M:"), before.rfind("\n## Phase I:"))
        self.assertEqual(before.rfind("\n## "), before.rfind("\n## Phase M:"))
        after = text[i + 1 + len(section()):]
        # Phase K's section after it, from its own heading: tests/test_k2_predictions.py holds the rest
        self.assertTrue(after.startswith("\n## Phase K: "), after[:40])

    def test_the_results_are_the_sections_last_part(self):
        # one results subsection, after every addendum, and nothing after it but the section's end
        s, reg = section(), registration()
        self.assertEqual(s.count("\n" + RESULTS), 1 if reg != s else 0)
        self.assertTrue(s.startswith(reg))
        res = s[len(reg):]
        if res:
            self.assertTrue(res.startswith("\n" + RESULTS), res[:60])
            # an erratum added after the results is the only other subsection (tests/test_disclosures.py)
            self.assertEqual([x for x in res.splitlines() if HEADING.match(x) and not x.startswith("### Erratum")],
                             [res.splitlines()[1]])
            self.assertTrue(reg.endswith("\n") and not reg.endswith("\n\n"))

    def test_every_decimal_in_the_section_is_one_the_output_prints(self):
        # up to the results, whose decimals are the run's (tests/test_j_results.py)
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        self.assertEqual(sorted(set(DECIMAL.findall(registration())) - out), [])

    def test_the_predictions_are_the_outputs_word_for_word(self):
        out = OUTPUT.read_text(encoding="utf-8")
        listed = re.search(r"^## Predictions, as registered\n\n(1\. .*?)\n\n", out, re.M | re.S)
        mine = re.search(r"^(1\. The known negative holds.*?)\n\nOn these eight documents", section(), re.M | re.S)
        self.assertIsNotNone(listed)
        self.assertIsNotNone(mine)
        self.assertEqual(joined(mine.group(1)), joined(listed.group(1)))
        self.assertEqual(len(re.findall(r"^\d\. ", mine.group(1), re.M)), 5)

    def test_the_manifests_and_the_build_record_are_the_files(self):
        sec = joined(section())
        for rel in (J2.MANIFEST, J2.FALLBACK_MANIFEST):
            sha = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            with self.subTest(manifest=rel):
                self.assertEqual(re.findall(rf"`{re.escape(rel)}`, sha256 `([0-9a-f]{{64}})`", sec), [sha])
        rec = hashlib.sha256(BUILD_RECORD.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"PROVENANCE\.txt` \(sha256 ([0-9a-f]{64})\)", sec), [rec])

    def test_the_hang_is_stated_once_and_no_other_sentence_pairs_a_limit_with_seconds(self):
        sec = joined(section())
        self.assertEqual(re.findall(r"is a hang: (\d+) s at 65,536 and (\d+) s at 113,664\.", sec),
                         [("180", "300")])
        self.assertEqual({k: v for k, v in J2.G.registered_limits(TOP).items() if k in J2.LEVELS},
                         {MID: 180, TOP: 300})
        pairs = [s.strip() for s in sentences(unformed(section()))
                 if re.search(r"limit", s, re.I) and re.search(r"[0-9]+ s\b", s)]
        self.assertEqual(len(pairs), 2, pairs)
        self.assertTrue(pairs[0].startswith("- A request unanswered within its level's limit while its server "
                                            "lives is a hang: 180 s"), pairs[0])
        self.assertIn("a request's limit is 900 s", pairs[1])

    def test_each_model_file_is_stated_once_as_the_record_gives_it(self):
        sec = joined(section())
        r = json.loads((ROOT / J2.WEIGHTS).read_text(encoding="utf-8"))
        first, second = Path(r["path"]).name, Path(r["shard2_link"]["old"]).name
        want = [(f"models/UD-IQ4_XS/{first}", r["old_oid"], r["listing"][r["old_rev"]][r["path"]]["size"]),
                (f"models/UD-IQ4_XS-mtp1207/{first}", r["new_oid"], r["listing"][r["new_rev"]][r["path"]]["size"]),
                (f"models/UD-IQ4_XS/{second}", r["listing"][r["old_rev"]][r["shard2_link"]["old"]]["oid"],
                 r["shard2_link"]["size"])]
        got = re.findall(r"`(models/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.gguf)`, sha256 `([0-9a-f]{64})`, ([0-9,]+) bytes", sec)
        self.assertEqual([(p, h, int(n.replace(",", ""))) for p, h, n in got], want)
        # bench/run_d.sh's pattern for the new file, as it reads Phase M's and Phase I's: once
        self.assertEqual(len(re.findall(r"`models/UD-IQ4_XS-mtp1207/[A-Za-z0-9_.-]+-00001-of-00002\.gguf`, sha256 "
                                        r"`[0-9a-f]{64}`, [0-9,]+ bytes", sec)), 1)

    def test_every_identifier_in_phase_j_is_in_a_committed_file(self):
        held = "".join((ROOT / rel).read_text(encoding="utf-8") for rel in (
            "docs/builds/a274a3948-pr33778.PROVENANCE.txt", J2.WEIGHTS, "PROVENANCE.txt"))
        hashed = {hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in (
            "docs/builds/a274a3948-pr33778.PROVENANCE.txt", J2.MANIFEST, J2.FALLBACK_MANIFEST)}
        ids = set(re.findall(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", section()))
        self.assertGreaterEqual(len(ids), 8)
        self.assertEqual(sorted(i for i in ids if i not in held and i not in hashed), [])

    def test_no_addendum_gives_a_limit_in_seconds_or_a_context(self):
        # bench/run_d.sh's check of an addendum, applied to Phase J's "### " parts; the main text's pilot
        # sentence ("a request's limit is 900 s") is not an addendum's
        adds = joined(unformed("".join(re.findall(r"^### .*?(?=^### |\Z)", section(), re.M | re.S))))
        self.assertIsNone(re.search(r"limit[^.]*[0-9]+ s(econds?)?\b|[0-9]+ s(econds?)?\b[^.]*limit|a hang: [0-9]|"
                                    r"unanswered within [0-9]", adds, re.I))
        self.assertIsNone(re.search(r"`-c [0-9]+`", adds))

    def test_the_addendum_forms_appear_once(self):
        # in the script's text: an addendum gives its own forms, which the test above reads
        sec = joined(section()[:len(self.sec)])
        for form in ("`J_CTX=C`", "`J_MANIFEST_SHA256=H`", "`J_REQUEST_LIMITS=65536:A,T:B`", "`J_FALLBACK=106496`"):
            with self.subTest(form=form):
                self.assertEqual(sec.count(form), 1)
        self.assertNotIn("BENCH_REQUEST_LIMITS", sec)

    def test_the_readers_of_earlier_phases_take_what_they_took_without_it(self):
        # each reader of an earlier phase's registered values, given the registration with Phase J's section
        # and without it: the same value, and the file's own where it names a file. Two scan the whole file:
        # Phase G's manifest at -c 122880 or 114688, from any line naming `-c N` beside a backticked sha256
        # (bench/run_d.sh's grep), and the target's split files, from every host-section bullet
        text = prereg()
        sec = section()
        without = text.replace(sec, "", 1)
        self.assertNotIn(J2.HEADING, without)
        real = D.read_text

        def readers(reg):
            with mock.patch.object(D, "read_text", lambda p: reg if Path(p).name == "PREREGISTRATION.md" else real(p)):
                return {**{f"Phase G's manifest at -c {c}": J2.G.registered_manifest_sha(c) for c in J2.G.TOPS},
                        "Phase G's limits": J2.G.registered_limits(TOP),
                        "Phase G's retention range": J2.G.registered_retention_range(),
                        "the target's files": D.registered_target(),
                        "Phase H's build record": HB.registered_record_sha(reg),
                        "Phase M's build record": J2.MR.registered_record_sha(),
                        "Phase M's prompts": J2.MR.registered_prompt_sha(),
                        "Phase M's limit": J2.MR.registered_limit(),
                        "Phase M's new file": J2.MR.registered_new_file(),
                        "Phase I's build record": IR.registered_record_sha(),
                        "Phase I's prompts": IR.registered_prompt_sha(),
                        "Phase I's limit": IR.registered_limit(),
                        "Phase I's new file": IR.registered_new_file()}
        got, before = readers(text), readers(without)
        for what, v in before.items():
            with self.subTest(reader=what):
                self.assertTrue(v)
                self.assertEqual(got[what], v)
        for c in J2.G.TOPS:
            self.assertEqual(got[f"Phase G's manifest at -c {c}"],
                             hashlib.sha256(J2.G.manifest_path(c).read_bytes()).hexdigest())
        self.assertEqual(got["Phase H's build record"], hashlib.sha256(BUILD_RECORD.read_bytes()).hexdigest())
        # as bench/run_d.sh reads lines: none of Phase J's names `-c N` beside a backticked sha256, and none is
        # a host-section bullet of a split file
        for line in sec.splitlines():
            with self.subTest(line=line):
                self.assertFalse(re.search(r"`-c [0-9]+`", line) and re.search(r"`[0-9a-f]{64}`", line))
                self.assertIsNone(re.match(r"\s*- `-[0-9]{5}-of-[0-9]{5}\.gguf` [0-9,]+ bytes, `[0-9a-f]{64}`", line))

    def test_the_why_quotes_phase_gs_report(self):
        # Phase G's choice rows, the bound at 113,664 the upper end of the 95 % interval, and depth 2's margin
        # over depth 1 from the estimates the model starts from (TheModel holds those to the report)
        ch = {lv: g_reported("choice", f"{J2.G_N1} against {J2.G_N2}", lv) for lv in J2.LEVELS}
        why = joined(self.sec)
        m = re.search(r"depth 1 over depth 2 was ([0-9.]+) at 65,536 tokens and ([0-9.]+) at 113,664, and at "
                      r"113,664 its one-sided 97\.5 % upper bound, ([0-9.]+), was not below 0\.98", why)
        self.assertIsNotNone(m)
        self.assertEqual(m.groups(), (ch[MID][0], ch[TOP][0], ch[TOP][2]))
        rows, blocks, _ = J2.load_g1()

        def est(a, lv):
            return J2.g_estimate(rows, a, J2.G_BASE, lv, blocks)
        m = re.search(r"depth 2's margin over depth 1 fell from ([0-9.]+) at 1,024 tokens to ([0-9.]+) at 113,664",
                      why)
        self.assertIsNotNone(m)
        self.assertEqual(list(m.groups()),
                         [f"{math.exp(est(J2.G_N2, lv) - est(J2.G_N1, lv)):.4f}" for lv in (J2.LOW, TOP)])

    def test_the_section_fits_78_columns(self):
        # an addendum's form lines stand alone on their lines, whatever their length; the results' tables are
        # held by tests/test_j_results.py
        self.assertEqual([x for x in registration().splitlines()[1:] if len(x) > 78 and not JR.FORM_LINE.match(x)],
                         [])

    def test_the_addenda_are_read_as_the_driver_reads_them(self):
        # each form once, alone on its line, the guard, and the forms against each other and the section
        self.assertEqual(JR.registered(prereg())["problems"], [])

    def test_the_arms_and_levels_are_the_scripts(self):
        sec = joined(section())
        self.assertIn(f"Six, in one 6 x 6 Williams square, six blocks, row order shuffled with seed {J2.SEED}", sec)
        for arm in J2.ARMS:
            with self.subTest(arm=arm):
                self.assertIn(f"`{arm}`", sec)
        lv = J2.lv_pct
        self.assertIn(f"over the window, {lv(J2.PC_LEVEL)} % (Bonferroni over the six)", sec)
        self.assertIn(f"one-sided {lv(J2.CHOICE_ONE_SIDED)} % upper bound of that ratio (the upper end of the "
                      f"two-sided {lv(J2.CHOICE_TWO_SIDED)} % interval) lies below 0.98", sec)
        self.assertIn(f"{lv(J2.Q2_LEVEL)} % (Bonferroni over the two levels)", sec)
        self.assertIn("four of the six blocks in which every request it uses counted", sec)
        self.assertIn("`max_tokens` 512", sec)

    def test_the_seed_is_new(self):
        text = prereg()
        others = set(re.findall(r"\bseed (2026\d{4})\b", joined(text[:text.index(J2.HEADING)])))
        # every run but Phase J's own, which its harness registers under j1
        others |= {str(v["seed"]) for r, v in D.RUNS.items() if r != "j1"}
        self.assertEqual(D.RUNS["j1"]["seed"], J2.SEED)
        self.assertNotIn(str(J2.SEED), others)
        self.assertEqual(re.findall(r"\bseed (2026\d{4})\b", joined(section())), [str(J2.SEED)] * 2)


def cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


class TheSectionAndTheOutput(unittest.TestCase):
    """The model's figures the section states are the output's own cells, both printed by one run of the
    script: a figure the section takes from another scenario, level, column or table stands out, though both
    texts print it and every decimal of the section is still one the output prints."""

    @classmethod
    def setUpClass(cls):
        buf = io.StringIO()
        cls.err, cls.sec = None, ""
        try:
            with contextlib.redirect_stdout(buf):
                cls.sec = J2.figures()
        except BaseException as e:
            cls.err = repr(e)
        cls.out = buf.getvalue()

    def setUp(self):
        # a script that stops fails each test by assertion, not as an error of the class
        self.assertIsNone(self.err)

    def rows(self, n: int) -> list[list[str]]:
        """The output's table rows of n cells."""
        return [cells(x) for x in self.out.splitlines()
                if x.startswith("| ") and len(cells(x)) == n]

    def chance(self, cell: str) -> str:
        """The words `prob` gives a chance the output prints to three decimals; 0.999 and 0.001 would be
        either of two."""
        self.assertNotIn(cell, ("0.999", "0.001"))
        return J2.prob(float(cell))

    def test_the_scenarios_figures_after_the_predictions_are_the_outputs(self):
        lv = {MID: "65,536", TOP: "113,664"}
        d2 = J2.name(N2)
        ratio = {(c[0], sc): c[2 + i] for c in self.rows(7) if c[1] == f"{J2.name(J2.O1)} over {d2}"
                 for i, sc in enumerate(J2.SCENARIOS)}
        # (documents drawn anew, Phase G's documents): the chance that depth 2 passes at both levels
        both = {c[0]: (c[2].split(" / ")[2], c[3].split(" / ")[2]) for c in self.rows(5)
                if c[0] in J2.SCENARIOS and c[1] == d2}
        need = {c[1]: c[5] for c in self.rows(6) if c[0] == d2}
        a = re.search(r"^In a, the smaller estimates over the old file at depth 1: depth 2 ([0-9.]+), depth 3 "
                      r"([0-9.]+), ([0-9.]+) of depth 2's; depth 3 would be chosen only above \1 / 0\.98 = "
                      r"([0-9.]+)\.$", self.out, re.M)
        self.assertEqual((len(ratio), sorted(both), len(need)), (10, sorted(J2.SCENARIOS), 2))
        self.assertIsNotNone(a)
        want = (f"With either kept the old file at depth 1 over the new at depth 2 is {ratio[(lv[MID], 'b')]} and "
                f"{ratio[(lv[TOP], 'b')]} or below (scenario b), and depth 2 passes with probability "
                f"{self.chance(both['b'][1])} ({both['b'][0]} with the documents drawn anew); with both gone (c) it "
                f"is {ratio[(lv[MID], 'c')]} and {ratio[(lv[TOP], 'c')]}, Phase G's own choice, and depth 2 passes "
                f"with probability {self.chance(both['c'][1])} ({both['c'][0]}); at 113,664 it is shown with "
                f"probability 0.80 only when the true ratio is {need[lv[TOP]]} or below. On Phase M's prompts (e) "
                f"removing the new head alone, #33778's effect kept, gives {ratio[(lv[MID], 'e')]} and "
                f"{ratio[(lv[TOP], 'e')]}, and depth 2 passes with probability {self.chance(both['e'][1])}. In a "
                f"both candidates pass; depth 2's smaller estimate over the old file at depth 1, {a.group(1)}, is "
                f"the higher, so it is the reference and, the smaller depth, the rule's choice; depth 3's, "
                f"{a.group(2)}, is {a.group(3)} of it, and depth 3 would be chosen only above {a.group(1)} / 0.98 = "
                f"{a.group(4)}.")
        self.assertIn(want, joined(self.sec))

    def test_size_and_precision_are_the_outputs(self):
        sec = joined(self.sec)
        thr = {(c[0], c[1]): c[3] for c in self.rows(6) if c[0] in (J2.name(N2), J2.name(N3))}
        self.assertIn(f"shown more than 2 % slower than the new file at depth 2 when its estimate is below about "
                      f"{thr[(J2.name(N2), '65,536')]} at 65,536 and {thr[(J2.name(N2), '113,664')]} at 113,664, and "
                      f"than the new file at depth 3 below {thr[(J2.name(N3), '65,536')]} and "
                      f"{thr[(J2.name(N3), '113,664')]}.", sec)
        pc = re.search(r"^- the positive control's 99\.17 % half-widths, (.*) at 65,536 and 113,664; eligible at a "
                       r"level when the estimate is above about (.*)$", self.out, re.M)
        self.assertIsNotNone(pc)
        hw = {x: (a, b) for x, a, b in re.findall(r"(the \w+ file at depth \d) ([0-9.]+) % and ([0-9.]+) %", pc.group(1))}
        el = {x: (a, b) for x, a, b in re.findall(r"(the \w+ file at depth \d) ([0-9.]+) and ([0-9.]+)", pc.group(2))}
        names = [J2.name(x) for x in J2.SETTINGS]
        self.assertEqual((sorted(hw), sorted(el)), (sorted(names), sorted(names)))
        self.assertIn("The positive control's 99.17 % half-widths are "
                      + "; ".join(f"{hw[x][0]} % and {hw[x][1]} % for {x}" for x in names)
                      + ", and a setting is eligible when its estimates are above about "
                      + "; ".join(f"{el[x][0]} and {el[x][1]} ({x})" for x in names) + ".", sec)
        kn = re.search(r"^- the known negative's 90 % half-width, blocks only, over the 16 cells: ([0-9.]+) %$",
                       self.out, re.M)
        q2 = re.search(r"^- question 2's 97\.5 % half-width ([0-9.]+) %, detecting ([0-9.]+) % with probability "
                       r"0\.80$", self.out, re.M)
        q2p = re.search(r"^Question 2 shows the new file at depth 1 slower at a level with probability ([0-9.]+) if "
                        r"its true ratio there is Phase M's head at depth 1, ([0-9.]+)\.$", self.out, re.M)
        f3 = re.search(r"the old file at depth 1 against the new at 3 over the same against the new at 2, planning "
                       r"variance ([0-9.]+) times;", self.out)
        for m in (kn, q2, q2p, f3):
            self.assertIsNotNone(m)
        self.assertIn(f"The known negative's 90 % half-width is {kn.group(1)} %,", sec)
        self.assertIn(f"Question 2's 97.5 % half-width is {q2.group(1)} %, detecting {q2.group(2)} % with "
                      f"probability 0.80, and it shows the new file at depth 1 slower with probability "
                      f"{q2p.group(1)} at a level whose true ratio is Phase M's {q2p.group(2)};", sec)
        self.assertIn(f"multiplied by {f3.group(1)}, the ratio of Phase M's planning variances", sec)

    def test_ignore_eos_would_put_about_half_of_a_book_response_after_its_end(self):
        # "Why the window" says so without a figure; from Phase G's lengths at the two levels it is 51.6 %
        rows, blocks, _ = J2.load_g1()
        after = [(J2.GEN - rows[(a, b, p, lv)]["predicted_n"]) / J2.GEN
                 for a in J2.G.ARMS for b in blocks for p in J2.DOCS if p[0] == "b" for lv in J2.LEVELS]
        self.assertEqual(len(after), 3 * 6 * 4 * 2)
        self.assertTrue(0.4 <= sum(after) / len(after) <= 0.6, sum(after) / len(after))
        self.assertIn("`ignore_eos` would run every response to 512 tokens, about half of a book response's tokens "
                      "after its natural end", joined(self.sec))


if __name__ == "__main__":
    unittest.main()
