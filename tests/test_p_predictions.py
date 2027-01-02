"""Phase P's planning script (analysis/p_predictions.py), the record it reads (docs/weights/p_rows.json)
and the section it prints.

The script's output is committed as analysis/p_predictions_output.md, and its `--section` prints
PREREGISTRATION.md's "## Phase P:" section whole: these tests run it again and compare both byte for
byte; run the registered rules (the collapse detector and its exemption, the crash classes, the
kernel crossings, the fallback's trigger, the scoring of a range) over every case, each in both
directions; and hold the section to the rules the earlier sections are held to (every decimal one
the output prints, 78 columns, a new seed, the predictions word for word). Two checks read files
outside this repository and are skipped where those are absent: the record against the model files'
headers, and the build's thresholds against its source tree.
"""
from __future__ import annotations

import contextlib
import difflib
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
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import p_predictions as P  # noqa: E402

OUTPUT = ROOT / "analysis" / "p_predictions_output.md"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
HEADING = re.compile(r"#{1,6}( |$)")
BUILD = Path.home() / "dev/qwen4-builds/4897f076/llama.cpp"
MAIN = Path.home() / "dev/qwen4-speculative-decoding-rtx3090"
DRAFT_SEEDS = {"20261218", "20261219"}


RESULTS = "### Phase P results, "


def prereg() -> str:
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def section() -> str:
    """Phase P's section as it stands: from its heading to the next `## `, or the end, and up to its results;
    the results' figures are the run's, held by tests/test_p_results.py."""
    text = prereg()
    i = text.find("\n" + P.HEADING + "\n")
    assert i >= 0, "PREREGISTRATION.md has no Phase P section with the script's heading"
    rest = text[i + 1:]
    j = rest.find("\n## ", 1)
    rest = rest if j < 0 else rest[:j + 1]
    k = rest.find("\n" + RESULTS)
    return rest if k < 0 else rest[:k]


def loud_skip(test: unittest.TestCase, why: str) -> None:
    sys.stderr.write(f"\nSKIPPED LOUDLY: {why}\n")
    test.skipTest(why)


def joined(text: str) -> str:
    return " ".join(text.split())


def stops(test: unittest.TestCase, fn, why: str | None = None) -> None:
    caught = None
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            fn()
        except BaseException as e:
            caught = e
    test.assertIsInstance(caught, SystemExit, repr(caught))
    if why:
        test.assertIn(why, str(caught))


def row(text: str = "", reasoning: str = "", n: int = 600, drafted: int = 0, accepted: int = 0) -> dict:
    return {"content": text, "reasoning_content": reasoning, "predicted_n": n,
            "timings": {"draft_n": drafted, "draft_n_accepted": accepted}}


PROSE = ("The committee met on Tuesday to review the budget, and after a long discussion about the cost of the "
         "new roof, the members agreed to ask three contractors for written quotes before the next meeting. ") * 4
CODE = ("def check(candidate):\n    assert candidate([1, 2, 3]) == 6\n    assert candidate([]) == 0\n"
        "    assert candidate([-1, 1]) == 0\n\n\ndef total(xs):\n    s = 0\n    for x in xs:\n        s += x\n"
        "    return s\n")


class TheOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "p_predictions.py")], cwd=ROOT,
                           capture_output=True, timeout=300, env=ENV)
        cls.rc, cls.err, cls.out = p.returncode, p.stderr.decode("utf-8", "replace"), p.stdout.decode("utf-8")

    def test_the_committed_output_is_the_scripts(self):
        self.assertEqual(self.rc, 0, self.err)
        self.assertEqual(self.out, OUTPUT.read_text(encoding="utf-8"))

    def test_the_section_states_no_decimal_the_output_lacks(self):
        with mock.patch.object(P, "section", lambda v, preds: "a figure the output lacks: 9.876\n"):
            stops(self, P.main, "the section states decimals the output does not print")

    def test_a_placeholder_left_in_the_text_stops_it(self):
        stops(self, lambda: P.render(["text with {left_over} in it"]), "placeholder")

    def test_it_refuses_results_git_does_not_track(self):
        for run in (P.RUN_N, P.RUN_D3):
            with self.subTest(run=run):
                with mock.patch.object(P, "untracked_or_modified",
                                       lambda rel, run=run: [rel + "/x"] if rel == run else []):
                    stops(self, P.figures, f"{run}: holds files git does not track")

    def test_a_missing_or_crashed_arm_run_stops_it(self):
        real = P.json.loads

        def drop(s, *a, **k):
            d = real(s, *a, **k)
            if isinstance(d, dict) and d.get("arm") == P.MTP and d.get("repeat") == 3:
                d["crashed"] = {"tag": "x"}
            return d
        with mock.patch.object(P.json, "loads", drop):
            stops(self, P.load_n, "is not one server's 100 counted requests")

    def test_the_spread_sentences_must_stand_once(self):
        with mock.patch.object(P, "PREREG", "README.md"):
            stops(self, P.qwen36_sd, "not there once")
            stops(self, P.sessions, "not there once")

    def test_the_d3_report_must_hold_the_records_ratios(self):
        d3 = P.load_d3()
        self.assertEqual(sorted(k for k, n in d3["attempt"].items() if n != "first"),
                         [("baseline", 0), ("baseline", 4), ("baseline", 6), ("baseline", 7), ("baseline-c4", 2)])
        self.assertEqual(len(P.d3_block_sd(d3)[1]), 8)
        with mock.patch.object(P, "D3_REPORT", "README.md"):
            stops(self, lambda: P.d3_block_sd(d3), "are not the records' rounded")
        moved = {**d3, "full": {**d3["full"], "baseline-c4": [x * 1.001 for x in d3["full"]["baseline-c4"]]}}
        stops(self, lambda: P.d3_block_sd(moved), "are not the records' rounded")

    def test_a_block_without_a_whole_arm_run_in_d3_stops_it(self):
        with mock.patch.object(P, "D3_ATTEMPTS", P.D3_ATTEMPTS[:1]):
            stops(self, P.load_d3, "no whole arm-run of baseline in block 0")

    def test_the_pilots_floor_must_stand_once(self):
        self.assertEqual(P.n_pilot_acceptance(), {"share": "0.513", "half": "0.5", "floor": "0.256"})
        with mock.patch.object(P, "PILOT_PROMPTS", 3):
            stops(self, P.n_pilot_acceptance, "is not there once")

    def test_a_detector_that_fires_on_qwen4_in_phase_n_stops_it(self):
        with mock.patch.object(P, "ACC_COLLAPSE", 0.5):
            stops(self, P.figures, "the detector fires on Qwen4's responses in Phase N")

    def test_the_figures_the_section_quotes(self):
        out = self.out
        self.assertIn("Per-prompt estimate 1.4631, 98.75 % interval 1.4235 to 1.5040.", out)
        self.assertIn("se_N 0.01081 on the log scale", out)
        self.assertIn("1.4199 to 1.5077, scored on the estimate rounded half up: 1.42 to 1.51", out)
        self.assertIn("18 of 18 and 24 of 24 reached the cap with no answer text, on 3 and 4 prompts", out)
        self.assertIn("prompts over 512 tokens: 5. The file's last 7 prompts are HumanEval's", out)


class TheRules(unittest.TestCase):
    def test_the_repeat_rule_fires_on_loops_and_not_on_text(self):
        for name, text in (("slashes", "Let me think. " + "/" * 600), ("a word", PROSE[:300] + "ok, " * 200),
                           ("a line", PROSE[:300] + "- [ ] item\n" * 60)):
            with self.subTest(case=name):
                self.assertEqual(P.collapse(row(text)), "repeat")
        for name, text in (("prose", PROSE), ("code", CODE * 3)):
            with self.subTest(case=name):
                self.assertIsNone(P.collapse(row(text)))
        # the run's length, at a response short enough that the tail is the whole text
        self.assertIsNone(P.collapse(row(PROSE + "a" * 255, n=300)))
        self.assertEqual(P.collapse(row(PROSE + "a" * 256, n=300)), "repeat")
        self.assertIsNone(P.collapse(row(PROSE + "ab" * 127, n=300)))
        self.assertEqual(P.collapse(row(PROSE + "ab" * 128, n=300)), "repeat")

    def test_the_repeat_rule_reads_the_last_512_tokens_of_reasoning_and_answer(self):
        # a loop early in a long response is outside the tail
        loop = "/" * 400
        self.assertIsNone(P.collapse(row(loop + PROSE * 10, n=2048)))
        self.assertEqual(P.collapse(row(PROSE * 10 + loop, n=2048)), "repeat")
        # the reasoning and the answer are joined: a loop across the join is one
        self.assertEqual(P.collapse(row("/" * 200, reasoning=PROSE + "/" * 200, n=300)), "repeat")
        text = "x" * 1000
        self.assertEqual(len(P.tail(text, 1024)), 500)
        self.assertEqual(P.tail(text, 512), text)

    def test_the_acceptance_rule(self):
        self.assertEqual(P.collapse(row(PROSE, drafted=256, accepted=244)), "acceptance")
        self.assertIsNone(P.collapse(row(PROSE, drafted=256, accepted=243)))
        self.assertIsNone(P.collapse(row(PROSE, drafted=255, accepted=255)))

    def test_rotation(self):
        self.assertTrue(P.same_up_to_rotation("ng, sideloadi", "sideloading, "))
        self.assertTrue(P.same_up_to_rotation("ab", "ab"))
        self.assertFalse(P.same_up_to_rotation("ab", "abc"))
        self.assertFalse(P.same_up_to_rotation("abc", "acb"))

    def test_only_one_in_flight_evidence_exempts_a_collapse(self):
        hit = {"rule": "repeat", "unit": "sideloading, ", "arm": P.arm(True, 4)}
        self.assertTrue(P.counts_against(hit, []))
        self.assertFalse(P.counts_against(hit, [{"rule": "repeat", "unit": "ng, sideloadi", "arm": P.BASE}]))
        self.assertTrue(P.counts_against(hit, [{"rule": "repeat", "unit": "other unit", "arm": P.BASE}]))
        self.assertTrue(P.counts_against(hit, [{"rule": "acceptance", "unit": None, "arm": P.MTP}]))
        acc = {"rule": "acceptance", "unit": None, "arm": P.arm(True, 2)}
        self.assertFalse(P.counts_against(acc, [{"rule": "acceptance", "unit": None, "arm": P.MTP}]))
        # a baseline drafts nothing, so it cannot show the acceptance rule
        self.assertTrue(P.counts_against(acc, [{"rule": "acceptance", "unit": None, "arm": P.BASE}]))

    def test_the_crash_classes_in_flight(self):
        self.assertEqual(P.crash_class([109], False, False, [False, True]), "P")
        self.assertEqual(P.crash_class([109], False, False, [True, True]), "D")
        self.assertEqual(P.crash_class([109], True, False, [True, True]), "O")
        self.assertEqual(P.crash_class([109], True, False, [False, True]), "O")
        self.assertEqual(P.crash_class([109, 13], False, False, [True]), "O")
        self.assertEqual(P.crash_class([31], False, False, [False]), "O")
        self.assertEqual(P.crash_class([], False, True, [False]), "O")
        self.assertEqual(P.crash_class([], True, False, [True]), "O")
        self.assertEqual(P.crash_class([109, 109], False, False, [False]), "P")
        # no request in flight (at startup): P, as Phase I's runner classed a crash before a measured request; never a
        # vacuous D, and O for anything O already covers
        self.assertEqual(P.crash_class([109], False, False, []), "P")
        self.assertEqual(P.crash_class([109], True, False, []), "O")
        self.assertEqual(P.crash_class([109], False, True, []), "O")
        self.assertEqual(P.crash_class([109, 13], False, False, []), "O")
        # a kernel log that could not be read is O whatever the requests in flight
        for n4 in ([], [True], [False], [True, True]):
            self.assertEqual(P.crash_class(None, False, False, n4), "O")

    def test_the_thresholds(self):
        self.assertFalse(P.moves("IQ4_XS", 2048, 8, True))
        self.assertTrue(P.moves("IQ4_XS", 2048, 9, True))
        self.assertTrue(P.moves("Q3_K", 2048, 6, True))
        self.assertFalse(P.moves("Q3_K", 2048, 5, True))
        self.assertFalse(P.moves("Q5_K", 2048, 2, False))
        self.assertTrue(P.moves("Q5_K", 2048, 3, False))
        self.assertFalse(P.moves("Q5_K", 2047, 12, False))
        self.assertFalse(P.moves("Q6_K", 2048, 3, False))
        self.assertTrue(P.moves("Q6_K", 2048, 4, False))
        self.assertFalse(P.moves("Q8_0", 4096, 4, False))
        self.assertTrue(P.moves("Q8_0", 4096, 5, False))
        self.assertFalse(P.moves("IQ4_XS", 2048, 5, False))
        self.assertTrue(P.moves("IQ4_XS", 2048, 6, False))
        self.assertFalse(P.moves("IQ4_NL", 128, 12, False))
        self.assertFalse(P.moves("Q5_K", 2048, 0, False))

    def test_the_crossings_per_level(self):
        prods = P.products(P.rows_record())

        def got(spec, lvl):
            c = P.crossing(prods, spec, lvl)
            return {p: P.counted(xs) for p, xs in c.items() if P.widths(spec, lvl)[p]}
        self.assertEqual(got(False, 1), {"target": "nothing"})
        self.assertEqual(got(False, 2), {"target": "nothing"})
        self.assertEqual(got(False, 4), {"target": "30 Q5_K and 1 Q6_K"})
        self.assertEqual(got(True, 1), {"target": "30 Q5_K", "catch-up": "9 Q5_K", "draft": "nothing"})
        self.assertEqual(got(True, 2), {"target": "30 Q5_K, 1 Q6_K and 261 Q8_0", "catch-up": "9 Q5_K",
                                        "draft": "nothing"})
        self.assertEqual(got(True, 4), {"target": "30 Q5_K, 1 Q6_K, 261 Q8_0 and 120 expert tensors",
                                        "catch-up": "9 Q5_K and 3 expert tensors", "draft": "10 Q5_K and 1 Q6_K"})
        names = {x["name"] for x in P.crossing(prods, False, 4)["target"] if x["type"] == "Q6_K"}
        self.assertEqual(names, {"output.weight"})
        cu = {x["name"] for x in P.crossing(prods, True, 4)["catch-up"]}
        self.assertNotIn("blk.40.nextn.hc_head_down.weight", cu)
        self.assertIn("blk.40.nextn.hc_head_down.weight", {x["name"] for x in P.crossing(prods, True, 4)["draft"]})
        self.assertFalse({x["name"] for x in prods} & set(P.LOOKUPS))

    def test_the_fallback_trigger(self):
        self.assertEqual(P.blocks_for(P.BUDGET_H), 8)
        self.assertEqual(P.blocks_for(P.BUDGET_H + 0.01), 6)
        self.assertEqual(P.blocks_for(7.0), 8)

    def test_a_range_is_scored_on_the_rounded_estimate(self):
        self.assertTrue(P.in_range(1.4150, 1.4199, 1.5077))
        self.assertFalse(P.in_range(1.4149, 1.4199, 1.5077))
        self.assertTrue(P.in_range(1.5149, 1.4199, 1.5077))
        self.assertFalse(P.in_range(1.515, 1.4199, 1.5077))

    def test_arm_names(self):
        self.assertEqual(P.ARMS, ("baseline-u4897f07-mtp1207", "spec-mtpe-n2-u4897f07-mtp1207",
                                  "baseline-u4897f07-mtp1207-think0", "spec-mtpe-n2-u4897f07-mtp1207-think0",
                                  "baseline-u4897f07-mtp1207-c2", "spec-mtpe-n2-u4897f07-mtp1207-c2",
                                  "baseline-u4897f07-mtp1207-c4", "spec-mtpe-n2-u4897f07-mtp1207-c4"))
        with self.assertRaises(ValueError):
            P.arm(True, 2, think=False)


class TheProbabilities(unittest.TestCase):
    def test_the_noncentral_t_against_independent_values(self):
        # scipy.stats.nct.sf(3.3353, 7, delta), computed apart from this script
        c = A.t_quantile(1 - 0.0125 / 2, 7)
        for gain, sd, want in ((1.05, 0.038, 0.6267), (1.02, 0.038, 0.0927), (1.01, 0.038, 0.0285)):
            with self.subTest(gain=gain):
                got = P.nct_sf(c, 7, math.log(gain) / (sd / math.sqrt(8)))
                self.assertAlmostEqual(got, want, places=3)

    def test_with_no_noncentrality_it_is_the_t_tail(self):
        for c in (0.5, 1.5, 3.0):
            with self.subTest(c=c):
                self.assertAlmostEqual(P.nct_sf(c, 7, 0.0), 1 - A.t_cdf(c, 7), places=5)

    def test_the_gain_for_a_probability_inverts_it(self):
        g = P.gain_for(0.8, 0.038, 8, P.F_LEVEL)
        self.assertAlmostEqual(P.p_faster(g, 0.038, 8, P.F_LEVEL), 0.8, places=3)
        self.assertGreater(P.p_faster(g * 1.01, 0.038, 8, P.F_LEVEL), 0.8)


class TheSchedule(unittest.TestCase):
    def test_the_square_is_balanced_and_its_check_sees_each_imbalance(self):
        s = P.schedule()
        self.assertEqual(len(s), 8)
        self.assertEqual(P.balance_problems(s), [])
        bad = [list(r) for r in s]
        bad[0][0], bad[0][1] = bad[0][1], bad[0][0]
        self.assertNotEqual(P.balance_problems(bad), [])

    def test_the_square_is_the_runners(self):
        import importlib.util
        import os
        keep = {k: v for k, v in os.environ.items()
                if not k.startswith(("BENCH_", "OMP_", "GOMP_", "KMP_", "MODEL_", "LLAMA_"))}
        with mock.patch.dict(os.environ, {**keep, "LLAMA_SERVER_BIN": "/bin/true", "MODEL_TARGET": "/dev/null"},
                             clear=True):
            spec = importlib.util.spec_from_file_location("rr_p", ROOT / "bench" / "retest_runner.py")
            rr = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rr)
        self.assertEqual(rr.williams_square(list(P.ARMS), P.SEED), P.schedule())

    def test_the_output_lists_the_blocks(self):
        out = OUTPUT.read_text(encoding="utf-8")
        for i, r in enumerate(P.schedule(), 1):
            with self.subTest(block=i):
                self.assertIn(f"{i}. " + ", ".join(f"`{a}`" for a in r) + "\n", out)


class TheRecord(unittest.TestCase):
    def test_the_record_holds_both_files(self):
        r = P.rows_record()
        self.assertEqual(r["tensor_count"], 912)
        self.assertEqual({x["file"] for x in r["tensors"]}, set(r["files"]))
        self.assertTrue(all(len(x["shape"]) >= 1 for x in r["tensors"]))

    def test_a_record_whose_count_disagrees_stops_it(self):
        real = P.json.loads
        with mock.patch.object(P.json, "loads", lambda s, *a, **k: {**real(s, *a, **k), "tensor_count": 911}):
            stops(self, P.rows_record, "tensor_count is not the number")

    def test_the_record_is_what_the_headers_hold(self):
        files = [MAIN / "models/UD-IQ4_XS-mtp1207" / n for n in P.json.loads(
            (ROOT / P.ROWS).read_text(encoding="utf-8"))["files"]]
        if not all(f.exists() for f in files) or not (BUILD / "gguf-py").exists():
            loud_skip(self, "docs/weights/p_rows.json is not checked against the GGUF headers: the model files or "
                            "the build's gguf-py are not on this host")
        sys.path.insert(0, str(ROOT / "analysis" / "diag"))
        import p_rows as PR
        got = [{"file": f.name, **t} for f in files for t in PR.tensors(f)]
        self.assertEqual(got, P.rows_record()["tensors"])


def out_line(pattern: str) -> re.Match:
    found = list(re.finditer(pattern, OUTPUT.read_text(encoding="utf-8"), re.M))
    assert len(found) == 1, f"{pattern!r} matches {len(found)} lines of the output"
    return found[0]


class TheSentences(unittest.TestCase):
    """Each figure the section quotes stands in its sentence where the output's labelled line puts it: the census
    passes two decimals swapped between template slots, and the section is the script's whatever the script
    swaps, so only this ties a slot to its meaning."""
    N = r"(\d+\.\d+)"

    def sec(self) -> str:
        return joined(section())

    def time_row(self, label: str) -> tuple[str, str]:
        m = out_line(rf"^\| {re.escape(label)} \| {self.N} \| {self.N} \|$")
        return m.group(1), m.group(2)

    def test_the_decisions_on_crashes_and_the_pilots_checks_are_stated(self):
        # in the registered section and in the section the script prints, each once
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "p_predictions.py"), "--section"], cwd=ROOT,
                           capture_output=True, timeout=300, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        for where, s in (("PREREGISTRATION.md", self.sec()), ("the script", joined(p.stdout.decode("utf-8")))):
            with self.subTest(where=where):
                self.stated(s)

    def stated(self, s: str) -> None:
        for phrase in ("A request is in flight when the server log shows its task launched and not finished: a "
                       "warm-up request is one, and a request the client has sent that the log does not show is not.",
                       "With none in flight, as at startup before any warm-up, the crash is P, as Phase I's runner "
                       "classed every crash before a measured request: it read the `n - 4` line only for measured "
                       "requests.",
                       "Here a warm-up request in flight is classed by its own `n - 4` line, so a crash during the "
                       "warm-up can be D, where Phase I's runner would have made it P; its prompt tokens add nothing "
                       "to the exposure, as in Phase I.",
                       "A kernel log that cannot be read at a crash makes it O, and the report flags the crash; it "
                       "is left out of a baseline's count, as in Phase I.",
                       "At two and four in flight a `Drafts may degrade` line, which names no task, makes the "
                       "arm-run not count; it is listed and run again in the retry rounds like a crashed one, and "
                       "the report gives the number of such arm-runs per arm.",
                       "that its client reached N requests in flight over its pilot requests after the warm-up, the "
                       "further prompts included where the arm sends them (over the warm-up only for an arm that "
                       "sends none),",
                       "that the kernel log can be read,",
                       "- A preflight and a load pilot that confirm the kernel log can be read and refuse the run "
                       "otherwise."):
            with self.subTest(phrase=phrase[:40]):
                self.assertEqual(s.count(phrase), 1)

    def test_the_time_sentences(self):
        n = self.N
        on_none, on_mtp = self.time_row("1 on none")[0], self.time_row("1 on MTP")[0]
        gap = out_line(rf"^The gap between consecutive Qwen4 arm-runs .*?, \d+ pairs: {n} s").group(1)
        self.assertIn(f"an arm-run's requests took {on_none} min without speculation and {on_mtp} min at depth 2, "
                      f"and {gap} s passed between", self.sec())
        inp = out_line(rf"^Inputs: N's tokens over request wall time {n} tok/s; its mean response (\d+) tokens and "
                       rf"answer (\d+); its MTP gain over request wall time {n}; D3's factors {n} and {n}; the "
                       rf"assumed MTP gains {n} and {n}; a tail of {n} of a ([\d,]+)-token")
        rate, resp, ans, gain, f2, f4, g2, g4, tail, cap = inp.groups()
        off = self.time_row("1 off none")
        offm = self.time_row("1 off MTP")
        self.assertIn(f"bounded by Phase N's answers ({ans} tokens on average, estimated by their share of answer "
                      f"characters) and its whole responses ({resp}), at its {rate} tok/s: {off[0]} to {off[1]} min, "
                      f"and at depth 2 that over its gain of {gain}, {offm[0]} to {offm[1]} min", self.sec())
        self.assertIn(f"D3's aggregate factor without speculation, {f2} at two (the geometric midpoint of 1 and {f4}, "
                      f"two lying midway between one and four on a log scale) and {f4} at four, plus a tail of {tail} "
                      f"of a {cap}-token response at the level's rate a stream: {self.time_row('2 none')[0]} and "
                      f"{self.time_row('4 none')[0]} min; at depth 2 these over assumed gains of {g2} and {g4}, "
                      f"{self.time_row('2 MTP')[0]} and {self.time_row('4 MTP')[0]} min", self.sec())
        tot = out_line(rf"^Per block {n} to {n} min; 8 blocks {n} to {n} h, 6 blocks {n} to {n} h,").groups()
        self.assertIn(f"A block takes {tot[0]} to {tot[1]} min and the run {tot[2]} to {tot[3]} h; six blocks would "
                      f"take {tot[4]} to {tot[5]} h", self.sec())

    def test_the_probability_and_precision_sentences(self):
        n = self.N
        need = out_line(rf"^A probability of {n} needs a true gain of {n} at {n} % and {n} at {n} %\.$").groups()
        p, g3, s3, g36, s36 = need
        self.assertIn(f"comes with probability {p} at a true gain of {g3} if the per-block spread is D3's ({s3} %) "
                      f"and of {g36} if it is qwen3.6's at four in flight ({s36} %); at that spread prediction 5 "
                      f"holds only above a gain of {g36}", self.sec())
        hw = out_line(rf"^- t {n} at 7 df \({n} at 5\); the half-width on the log scale is {n} times the per-block "
                      rf"SD: {n} % at {n} %, {n} % at {n} %, {n} % at the (\d+) % assumed\.$").groups()
        t7, t5, f, h3, s3b, h36, s36b, ha, sa = hw
        self.assertEqual((s3b, s36b), (s3, s36))
        self.assertIn(f"Family F's half-width on the log scale is {f} times the per-block SD of the log ratio (t {t7}, "
                      f"7 degrees of freedom; {t5} at 5): {h3} % at D3's spread, {h36} % at qwen3.6's, and {ha} % at "
                      f"the {sa} % assumed", self.sec())
        rows = [m.groups() for m in re.finditer(rf"^\| {n} \| (above 0\.999|{n[1:-1]}) \| (above 0\.999|{n[1:-1]}) \|$",
                                                 OUTPUT.read_text(encoding="utf-8"), re.M)]
        self.assertEqual([r[0] for r in rows], [f"{g:.2f}" for g in P.TABLE_GAINS])
        self.assertIn(f"probabilities at gains from {rows[0][0]} to {rows[-1][0]}", self.sec())

    def test_the_range_and_its_allowance(self):
        n = self.N
        se = out_line(rf"^- se_N (\d\.\d{{5}}) on the log scale; .*? a share of {n} % for the prompts\.$").groups()
        rep_ = out_line(rf"^- A replication on the same prompts has the two block terms alone: {n} % on the log "
                        rf"scale\. The allowance sqrt\(2\) se_N is {n} %\.$").groups()
        est = out_line(rf"^- Per-prompt estimate {n}, ").group(1)
        rng = out_line(rf"^- Prediction 2's range at 95 % \(z {n}\): {n} to {n}, ").groups()
        self.assertIn(f"Phase N's estimate, {est}, times exp(+/- z sqrt(2) se_N) at 95 %, with se_N {se[0]} from "
                      f"Phase N's records: {rng[1]} to {rng[2]}", self.sec())
        self.assertIn(f"Of se_N squared the prompts are {se[1]} %, so a replication's own error is about {rep_[0]} %; "
                      f"sqrt(2) se_N, {rep_[1]} %, is an allowance", self.sec())
        acc = out_line(rf"^The pilot's acceptance floor, .*? accepted {n} of drafted tokens over the first 2 prompts in "
                       rf"Phase I at depth 2, {n} of which is {n}\.$").groups()
        self.assertIn(f"at least {acc[2]}, {acc[1]} times Qwen4's {acc[0]} over the same prompts in Phase I", self.sec())

    def test_the_bias_sentence(self):
        n = self.N
        b = out_line(rf"^MTP's gain over request wall time {n}, over decode time {n}, over the whole arm-run {n}; "
                     rf"their ratio, the bias toward 1 in F3 and F4: {n}\.$").groups()
        self.assertIn(f"in Phase N MTP's gain over decode time was {b[1]} and over the whole arm-run {b[2]}, a factor "
                      f"of {b[3]}", self.sec())


class TheBuild(unittest.TestCase):
    def line(self, rel: str, n: int) -> str:
        return (BUILD / rel).read_text(encoding="utf-8").splitlines()[n - 1]

    def setUp(self):
        if not (BUILD / "ggml").exists():
            loud_skip(self, "the dispatch thresholds are not checked against the build's source: its tree is not "
                            "on this host")

    def test_the_tree_is_the_builds_commit_unmodified(self):
        head = subprocess.run(["git", "-C", str(BUILD), "rev-parse", "HEAD"], capture_output=True, text=True)
        self.assertEqual(head.stdout.strip(), P.BUILD_COMMIT)
        st = subprocess.run(["git", "-C", str(BUILD), "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True)
        self.assertEqual((st.returncode, st.stdout), (0, ""))

    def test_each_threshold_is_on_its_line(self):
        self.assertIn("#define MMVQ_MAX_BATCH_SIZE 8", self.line("ggml/src/ggml-cuda/mmvq.cuh", 3))
        self.assertIn("ne00 < 8*QK_K", self.line("ggml/src/ggml-cuda/mmq-few.cu", 1632))
        self.assertIn("get_mmvq_mmid_max_batch(type, cc) + 1", self.line("ggml/src/ggml-cuda/mmq-few.cu", 1666))
        # every type the file's experts use leaves MMVQ above 8 tokens
        experts = {x["type"] for x in P.rows_record()["tensors"] if "_exps." in x["name"]}
        self.assertEqual(experts, {"IQ4_XS", "Q4_K", "Q5_K"})
        self.assertEqual({P.mmid_limit(t) for t in experts}, {P.MMVQ_MAX})
        table = "\n".join(self.line("ggml/src/ggml-cuda/mmq-few.cu", n) for n in range(1668, 1678))
        got = dict(re.findall(r"case GGML_TYPE_(\w+):\s+return (\d+);", table))
        self.assertEqual({k: int(v) for k, v in got.items()}, P.DENSE_FEW)
        lower = "\n".join(self.line("ggml/src/ggml-cuda/mmvq.cu", n) for n in range(193, 205))
        self.assertIn("get_mmvq_mmid_max_batch_turing_plus", lower)
        got = dict(re.findall(r"case GGML_TYPE_(\w+):\s+return (\d+);", lower))
        self.assertEqual({k: int(v) for k, v in got.items()}, P.MMID_LOWER)
        self.assertIn("use_mmq_few = ggml_cuda_should_use_mmq_few", self.line("ggml/src/ggml-cuda/mm.cu", 465))
        self.assertIn("ggml_cuda_should_use_mmvq(src0->type, cc, ne11)", self.line("ggml/src/ggml-cuda/mm.cu", 498))

    def test_the_catch_up_and_the_output_selection(self):
        self.assertIn("common_speculative_process(spec.get(), batch.view)",
                      self.line("tools/server/server-context.cpp", 4761))
        self.assertIn("bool process(const common_batch & batch_in) override",
                      self.line("common/speculative.cpp", 2128))
        src = "\n".join(self.line("src/models/qwen4exp.cpp", n) for n in range(675, 688))
        self.assertLess(src.index("flat_out"), src.index("layer.nextn.hc_head_down"))
        self.assertIn("cur = build_lora_mm(model.output, cur);", self.line("src/models/qwen4exp.cpp", 687))
        self.assertIn("bool kv_unified        = false;", self.line("common/common.h", 607))


class TheSection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "p_predictions.py"), "--section"], cwd=ROOT,
                           capture_output=True, timeout=300, env=ENV)
        cls.rc, cls.err, cls.sec = p.returncode, p.stderr.decode("utf-8", "replace"), p.stdout.decode("utf-8")

    def setUp(self):
        self.assertEqual(self.rc, 0, self.err)

    def test_the_section_is_the_scripts(self):
        mine = section()[:len(self.sec)]
        rest = section()[len(self.sec):]
        if rest:
            self.assertTrue(rest.startswith("\n### "), rest[:60])
        if mine != self.sec:
            diff = "\n".join(difflib.unified_diff(self.sec.splitlines(), mine.splitlines(), "the script's",
                                                  "PREREGISTRATION.md", lineterm="", n=1))
            self.fail("Phase P's section is not the script's:\n" + diff)

    def test_the_section_follows_phase_ns_erratum_before_the_appendix_and_phase_q(self):
        text = prereg()
        i = text.index("\n" + P.HEADING + "\n")
        self.assertEqual(text[i - 1:i + 1], "\n\n")
        self.assertNotEqual(text[i - 2:i - 1], "\n")
        self.assertEqual(text.count("\n## Phase P:"), 1)
        before = text[:i]
        self.assertGreaterEqual(before.rfind("\n## Phase N:"), 0)
        self.assertGreaterEqual(before.rfind("\n### Erratum to Phase N's build record"), 0)
        self.assertEqual(before.rfind("\n## "), before.rfind("\n## Phase N:"))
        self.assertGreater(i, before.rfind("\n### Erratum to Phase N's build record"))
        # after it the cross-phase appendix analysis/disclosures.py prints, then the next phases' sections
        after = re.findall(r"\n(## .*)", text[i + 1:])
        self.assertEqual(after, ["## Appendix, 2026-12-22: builds, files and clock states across phases",
                                 "## Phase Q: MTP at the file's default sampling, on Phase N's build",
                                 "## Phase R: the settings for thinking off and for requests in flight, at stock clocks on Phase N's build",
                                 "## Phase S: the README's draft depth on prompts no run has used, at stock clocks on Phase N's build",
                                "## Phase T: Phase S's single-request conditions on a second host",
                                 "## Phase V: draft depth with two and four requests in flight, thinking on and off, on prompts no run has used",
                                 "## Phase W: draft depth across the card's clocks (registered before the run)"])

    def test_every_decimal_in_the_section_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        self.assertEqual(sorted(set(DECIMAL.findall(section())) - out), [])

    def test_the_predictions_are_the_outputs_word_for_word(self):
        out = OUTPUT.read_text(encoding="utf-8")
        listed = re.search(r"^## Predictions, as registered\n\n(1\. .*?)\n*\Z", out, re.M | re.S)
        mine = re.search(r"^(1\. The known negative holds.*?)\n\nPrediction 1 is scored", section(), re.M | re.S)
        self.assertIsNotNone(listed)
        self.assertIsNotNone(mine)
        self.assertEqual(joined(mine.group(1)), joined(listed.group(1)))
        self.assertEqual(len(re.findall(r"^\d\. ", mine.group(1), re.M)), 7)

    def test_the_section_fits_78_columns(self):
        self.assertEqual([x for x in section().splitlines()[1:] if len(x) > 78], [])

    def test_the_seed_is_new(self):
        text = prereg()
        others = set(re.findall(r"\bseed (2026\d{4})\b", joined(text[:text.index(P.HEADING)])))
        others |= {str(v["seed"]) for v in D.RUNS.values()} | DRAFT_SEEDS
        self.assertNotIn(str(P.SEED), others)
        self.assertNotIn(f"Random({P.SEED})", text[:text.index(P.HEADING)])
        self.assertIn(f"`random.Random({P.SEED})`", joined(section()))

    def test_the_arms_levels_and_rules_are_the_scripts(self):
        sec = joined(section())
        for a in P.ARMS:
            with self.subTest(arm=a):
                self.assertIn(f"`{a}`", sec)
        self.assertIn(f"**T** ({P.lv(P.T_LEVEL)} %, three comparisons)", sec)
        self.assertIn(f"**F** ({P.lv(P.F_LEVEL)} %, four comparisons)", sec)
        self.assertIn(f"A request unanswered within {P.HANG_S} s while its server lives is a hang", sec)
        self.assertIn(f"{P.MIN_BLOCKS} of the {P.BLOCKS} blocks", sec)
        self.assertIn("No arm passes `-kvu` or `--kv-unified-per-slot`", sec)
        self.assertIn(f"a unit of 1 to {P.UNIT_MAX} characters repeats without a break over at least "
                      f"{P.RUN_CHARS} characters, or when it accepted at least {P.ACC_COLLAPSE} of at least "
                      f"{P.ACC_MIN_DRAFTED} drafted tokens", sec)
        self.assertIn("Here a CUDA error line beside a lone Xid 109 is O, where Phase I would class it P or D", sec)
        self.assertIn("One that appears in the baseline at the same level but not at one in flight counts", sec)
        self.assertIn("**Decision.** None.", sec)

    def test_each_prediction_is_printed_as_the_script_derives_it(self):
        sec = joined(section())
        out = OUTPUT.read_text(encoding="utf-8")
        m = re.search(r"Prediction 2's range at 95 % \(z [\d.]+\): ([\d.]+) to ([\d.]+), scored on the estimate "
                      r"rounded half up: ([\d.]+) to ([\d.]+)\.", out)
        self.assertIsNotNone(m)
        lo, hi = float(m.group(1)), float(m.group(2))
        self.assertEqual((str(D.round2(lo)), str(D.round2(hi))), (m.group(3), m.group(4)))
        self.assertIn(f"its estimate rounds to {m.group(3)} to {m.group(4)}", sec)
        self.assertIn(f"{m.group(1)} to {m.group(2)}. Phase N's interval is not used as the range", sec)

    def test_no_identifier_but_the_builds_commit(self):
        ids = set(re.findall(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", section()))
        self.assertEqual(ids, {P.BUILD_COMMIT})


if __name__ == "__main__":
    unittest.main()
