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


def prereg() -> str:
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def section() -> str:
    """Phase P's section as it stands: from its heading to the next `## `, or the end."""
    text = prereg()
    i = text.find("\n" + P.HEADING + "\n")
    assert i >= 0, "PREREGISTRATION.md has no Phase P section with the script's heading"
    rest = text[i + 1:]
    j = rest.find("\n## ", 1)
    return rest if j < 0 else rest[:j + 1]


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

    def test_the_d3_report_row_must_be_there(self):
        with mock.patch.object(P, "D3_REPORT", "README.md"):
            stops(self, P.d3_block_sd, "no per-block ratios")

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
            self.skipTest("the model files or the build's gguf-py are not on this host")
        sys.path.insert(0, str(ROOT / "analysis" / "diag"))
        import p_rows as PR
        got = [{"file": f.name, **t} for f in files for t in PR.tensors(f)]
        self.assertEqual(got, P.rows_record()["tensors"])


class TheBuild(unittest.TestCase):
    def line(self, rel: str, n: int) -> str:
        return (BUILD / rel).read_text(encoding="utf-8").splitlines()[n - 1]

    def setUp(self):
        if not (BUILD / "ggml").exists():
            self.skipTest("the build's source tree is not on this host")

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

    def test_the_section_follows_phase_ns_erratum_and_stands_last(self):
        text = prereg()
        i = text.index("\n" + P.HEADING + "\n")
        self.assertEqual(text[i - 1:i + 1], "\n\n")
        self.assertNotEqual(text[i - 2:i - 1], "\n")
        self.assertEqual(text.count("\n## Phase P:"), 1)
        before = text[:i]
        self.assertEqual(before.rfind("\n## "), before.rfind("\n## Phase N:"))
        self.assertGreater(i, before.rfind("\n### Erratum to Phase N's build record"))
        self.assertNotIn("\n## ", text[i + 1:])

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
