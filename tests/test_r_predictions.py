"""Phase R's planning script (analysis/r_predictions.py): its figures against the committed reports and the
registration, its rules over every case, its detector against the regular expression it stands for, and its
refusals. One check reads the build's source tree and is skipped, loudly, where that is absent.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import importlib.util
import io
import itertools
import json
import math
import os
import random
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import p_predictions as P  # noqa: E402
import r_predictions as R  # noqa: E402

SCRIPT = ROOT / "analysis" / "r_predictions.py"
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
BUILD = Path.home() / "dev/qwen4-builds/4897f076/llama.cpp"
ARM_NAMES = [
    "baseline-u4897f07-mtp1207-think0", "spec-mtpe-n1-u4897f07-think0", "spec-mtpe-n1-u4897f07-mtp1207-think0",
    "spec-mtpe-n2-u4897f07-mtp1207-think0", "baseline-u4897f07-mtp1207-c2", "spec-mtpe-n1-u4897f07-c2",
    "spec-mtpe-n1-u4897f07-mtp1207-c2", "spec-mtpe-n2-u4897f07-mtp1207-c2", "baseline-u4897f07-mtp1207-c4",
    "spec-mtpe-n1-u4897f07-c4", "spec-mtpe-n1-u4897f07-mtp1207-c4", "spec-mtpe-n2-u4897f07-mtp1207-c4"]


NO_HISTORY = not (ROOT / ".git").exists()


@lru_cache(maxsize=None)
def figures() -> dict:
    return R.figures()


@lru_cache(maxsize=None)
def output() -> str:
    return R.render(figures())


@lru_cache(maxsize=None)
def section() -> str:
    return R.section(figures())


P_REPORT = "analysis/p_report_p1_20261218_092059.md"
P_SQ = "results/p1_20261218_092059/sq1"
CHAIN_PILOT = "results/chain_p_20261217/chain_ppilot_20261218_080049/chain.log"
CHAIN_RUN = "results/chain_p_20261217/chain_p1_20261218_092029/chain.log"


def rows_of(rel: str, arm: str, blocks: int) -> list[dict]:
    return [r for b in range(blocks) for r in json.loads(text(f"{rel}/{arm}__rep{b}.json"))["rows"]]


def t_quantile(q: float, df: float) -> float:
    """Student's t quantile by bisection on Simpson's integral of the density, apart from the script's."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def density(t):
        return c * (1 + t * t / df) ** (-(df + 1) / 2)

    lo, hi = 0.0, 10.0
    for _ in range(50):
        x = (lo + hi) / 2
        h = x / 400
        area = density(0) + density(x) + sum((4 if i % 2 else 2) * density(i * h) for i in range(1, 400))
        lo, hi = (x, hi) if 0.5 + area * h / 3 < q else (lo, x)
    return lo


def phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def joined(s: str) -> str:
    return " ".join(s.split())


class TheScript(unittest.TestCase):
    def test_it_prints_from_elsewhere_what_it_renders_here(self):
        with tempfile.TemporaryDirectory(prefix="r-elsewhere-") as d:
            p = subprocess.run([sys.executable, "-B", str(SCRIPT)], cwd=d, capture_output=True, env=ENV,
                               timeout=900)
        self.assertEqual((p.returncode, p.stderr), (0, b""))
        self.assertEqual(p.stdout.decode("utf-8"), output())

    def test_section_prints_the_registrations_section_and_other_arguments_are_refused(self):
        v = figures()                       # before the patch: figures() asks R.figures
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(R, "figures", lambda: v), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            self.assertEqual(R.main(["--section"]), 0)
        self.assertEqual((out.getvalue(), err.getvalue()), (section(), ""))
        for argv in (["--all"], ["--section", "--all"]):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(R.main(argv), 2)
            self.assertEqual(out.getvalue(), "")
            self.assertIn("usage", err.getvalue())

    def test_a_refusal_prints_no_figure(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(R, "figures", side_effect=R.Refused("a record is gone")), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(R.main([]), 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("a record is gone", err.getvalue())


DECIMAL = r"(?<![\w.])\d+\.\d+(?![\w.])"


class TheSection(unittest.TestCase):
    """The registration's section: what it says is what the script computes, and it is what was registered."""

    def test_every_decimal_is_one_the_output_prints(self):
        printed = set(re.findall(DECIMAL, output()))
        found = re.findall(DECIMAL, section())
        self.assertGreater(len(found), 30)
        self.assertEqual(sorted({x for x in found if x not in printed}), [])

    def test_the_output_file_is_what_the_script_prints(self):
        self.assertEqual(text("analysis/r_predictions_output.md"), output())

    def test_the_registration_holds_it_word_for_word(self):
        registered = text("PREREGISTRATION.md")
        self.assertEqual(registered.count(R.HEADING + "\n"), 1)
        self.assertIn(section(), registered)

    def test_the_twelve_arms_in_their_order(self):
        self.assertEqual(re.findall(r"(?m)^\d+\. `((?:baseline|spec)[^`]*)`:", section()), ARM_NAMES)

    def test_the_predictions_stand_word_for_word(self):
        lines = R.prediction_lines(figures())
        self.assertEqual(len(lines), 7)
        for i, line in enumerate(lines, 1):
            self.assertIn(f"\n{i}. {line}\n", section())
            self.assertIn(f"\n{i}. {line}\n", output())

    def test_the_kernel_tables_are_the_outputs(self):
        k = figures()["kernels"]
        for rows in (R.quantised_rows(k), R.float_rows(k)):
            table = "\n".join(rows)
            self.assertIn(table, section())
            self.assertIn(table, output())

    def test_the_decision_it_words_is_the_tree(self):
        said = joined(section())
        self.assertIn("the new file at depth 1 if D is judged and does not show it more than 2 % slower than depth "
                      "2, and it is eligible; else the new file at depth 2 if eligible; else the new file at depth 1 if eligible; "
                      "else the old file at depth 1 if eligible; else no speculation", said)
        self.assertIn("- otherwise: the new file at depth 1 if W shows it not more than 2 % slower, D does not show it "
                      "more than 2 % slower than depth 2, and it is eligible; else the old file at depth 1 if eligible; "
                      "else the new file at depth 1 "
                      "if D is judged and does not show it more than 2 % slower than depth 2, and it is eligible; else the new file at depth 2 if eligible; else the new file at depth 1 if "
                      "eligible; else no speculation", said)

    def test_the_short_responses_it_counts_are_the_records(self):
        rows = [r for b in range(8) for r in json.loads(text(
            f"results/p1_20261218_092059/sq1/spec-mtpe-n2-u4897f07-mtp1207-think0__rep{b}.json"))["rows"]]
        short = sum(r["predicted_n"] <= 100 for r in rows)
        self.assertEqual((len(rows), short), (800, 232))
        self.assertIn(f"{short} of its {len(rows)} responses had 100 tokens or fewer", joined(section()))

    def test_the_stand_ins_it_gives_as_why_are_the_reports(self):
        said = joined(section())
        m, i = figures()["m"], figures()["i"]
        self.assertIn(f"Phase M's old file at depth 1 running at {m['c']['g']:.4f} of the new file at depth 2 and "
                      f"Phase I's new file at depth 1 at {i['d']['g']:.4f} of its depth 2", said)


class TheSchedule(unittest.TestCase):
    def runner(self):
        keep = {k: v for k, v in os.environ.items()
                if not k.startswith(("BENCH_", "OMP_", "GOMP_", "KMP_", "MODEL_", "LLAMA_"))}
        with mock.patch.dict(os.environ, {**keep, "LLAMA_SERVER_BIN": "/bin/true", "MODEL_TARGET": "/dev/null"},
                             clear=True):
            spec = importlib.util.spec_from_file_location("rr_r", ROOT / "bench" / "retest_runner.py")
            rr = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rr)
        return rr

    def test_the_twelve_arms(self):
        self.assertEqual(list(R.ARMS), ARM_NAMES)

    def test_the_rows_are_the_runners_shuffled_by_one_generator(self):
        rr = self.runner()
        conds = (ARM_NAMES[0:4], ARM_NAMES[4:8], ARM_NAMES[8:12])
        rng = random.Random(20261231)
        want = {c: [] for c in ("off", "c2", "c4")}
        for _ in range(2):
            for c, names in zip(want, conds):
                rows = [[names[i] for i in r] for r in rr.williams_base_rows(4)]
                rng.shuffle(rows)
                want[c] += rows
        self.assertEqual(R.squares(), want)
        # the first draw alone is the runner's own square at the seed
        self.assertEqual(R.squares()["off"][:4], rr.williams_square(ARM_NAMES[0:4], 20261231))

    def test_each_condition_is_balanced_over_its_sub_blocks(self):
        for c, rows in R.squares().items():
            arms = sorted(rows[0])
            self.assertEqual(len(rows), 8)
            for a in arms:
                self.assertEqual(sorted(r.index(a) for r in rows), [0, 0, 1, 1, 2, 2, 3, 3], (c, a))
            pairs = [(r[i], r[i + 1]) for r in rows for i in range(3)]
            for a, b in itertools.permutations(arms, 2):
                self.assertEqual(pairs.count((a, b)), 2, (c, a, b))
            self.assertEqual(R.balance(rows), {"positions": [2], "pairs": [2], "n_pairs": 12})
        bad = [rows[0]] * 8
        self.assertNotEqual(R.balance(bad)["positions"], [2])

    def test_the_super_blocks_rotate_and_name_the_arm_before(self):
        sch, sq = R.schedule(), R.squares()
        self.assertEqual(len(sch), 24)
        orders = (("off", "c2", "c4"), ("c2", "c4", "off"), ("c4", "off", "c2"))
        for s in range(8):
            got = sch[3 * s:3 * s + 3]
            self.assertEqual(tuple(x["cond"] for x in got), orders[s % 3])
            for x in got:
                self.assertEqual((x["super"], x["sub"], x["arms"]), (s, s, sq[x["cond"]][s]))
        self.assertIsNone(sch[0]["after"])
        for a, b in zip(sch, sch[1:]):
            self.assertEqual((b["after"], b["after_cond"]), (a["arms"][-1], a["cond"]))
            self.assertNotEqual(b["after_cond"], b["cond"])

    def test_the_seed_is_new(self):
        """No earlier phase, draft, harness file or other script names it: the registration's own section and this
        script's output are where it belongs."""
        files = [*(ROOT / "registration_drafts").glob("*"), *(ROOT / "bench").glob("*.py"),
                 *(ROOT / "bench").glob("*.sh"), *(ROOT / "analysis").glob("*.py"), *(ROOT / "analysis").glob("*.md")]
        own = ("r_predictions.py", "r_predictions_output.md", "r_report.py")
        files = [f for f in files if f.is_file() and f.name not in own]
        self.assertGreater(len(files), 100)
        # a run directory's name carries its date and time, as Phase T's t1_20261231_141350: no seed
        stamp = re.compile(r"[a-z]+\d*_\d{8}_\d{6}")
        self.assertEqual([f.name for f in files
                          if "20261231" in stamp.sub("", f.read_text(encoding="utf-8", errors="replace"))], [])
        earlier = text("PREREGISTRATION.md").split(R.HEADING + "\n")[0]
        self.assertIn("## Phase Q:", earlier)
        self.assertNotIn("20261231", earlier)


class TheStandInsAreTheRegisteredOnes(unittest.TestCase):
    """Each estimate the script computes from records, against the figure committed for it."""

    def test_phase_m(self):
        m = figures()["m"]
        self.assertEqual(f"{m['c']['g']:.4f}", "0.9079")
        self.assertIn("0.9079", text("PREREGISTRATION.md"))
        self.assertIn(f"arm against arm {m['w']['g']:.4f}", text("analysis/m_report_m1_20261210_164550.md"))
        self.assertEqual(figures()["m_head"], "0.9868")

    def test_phases_i_and_h(self):
        v = figures()
        self.assertEqual(f"{1 / v['i']['d']['g']:.4f}", "1.1184")
        self.assertIn("| 1.1184 | 1.1032 to 1.1339 (96.67 %) |", text("analysis/i_report_i1_20261212_075103.md"))
        self.assertEqual((f"{v['h']['stock']['g']:.4f}", f"{v['h']['33778']['g']:.4f}"), ("0.9543", "0.9402"))

    def test_phase_j(self):
        v = figures()
        rows = re.findall(r"^\| question 2 \| \S+ against \S+ \| ([\d,]+) \| (\d\.\d{4}) \|",
                          text("analysis/j_report_j1_20261213_055404.md"), re.M)
        self.assertEqual({int(lv.replace(",", "")): g for lv, g in rows},
                         {lv: f"{x['g']:.4f}" for lv, x in v["j"].items()})

    def test_phase_p(self):
        v, rep = figures(), text("analysis/p_report_p1_20261218_092059.md")
        self.assertIn(f"{v['t1']['g']:.4f}", rep)
        self.assertEqual((f"{v['t1']['g']:.4f}", f"{v['t2']['g']:.4f}"), ("1.5037", "1.4567"))
        for c, want in (("c2", ("1.2252", "1.2200", "1.2303")), ("c4", ("1.1873", "1.1797", "1.1949"))):
            f = v["f"][c]
            lo, hi = R.A.interval(f["m"], f["se"], f["df"], P.F_LEVEL)
            self.assertEqual((f"{f['g']:.4f}", f"{math.exp(lo):.4f}", f"{math.exp(hi):.4f}"), want)
        self.assertEqual(len(v["p_left_out"]), 8)
        self.assertEqual([t for t in v["p_left_out"] if t not in rep], [])

    def test_the_allowances(self):
        a = figures()["allow"]
        self.assertEqual(a["s"], 0.0044)
        self.assertEqual((f"{a['n_i'][0]:.4f}", f"{a['n_i'][2]:.4f}"), ("1.0319", "1.0491"))
        self.assertIn("1.0319 without speculation, 1.0491 at depth 2", joined(text("PREREGISTRATION.md")))
        self.assertAlmostEqual(a["build"], math.log(1.0167), delta=1e-4)


class TheTime(unittest.TestCase):
    def test_the_arm_runs_and_the_square(self):
        t = figures()["time"]
        means = {}
        for a in ("baseline-u4897f07-mtp1207-think0", "spec-mtpe-n2-u4897f07-mtp1207-think0"):
            spans = []
            for b in range(8):
                rows = json.loads(text(f"results/p1_20261218_092059/sq1/{a}__rep{b}.json"))["rows"]
                spans.append((max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows)) / 60)
            means[a] = st.fmean(spans)
            # the script reads the wall clock, a server's offset added to each time
            self.assertAlmostEqual(t["p"][a], means[a], places=6)
        # the registered arm-run means, in the section's order
        self.assertEqual([f"{t['p'][a]:.2f}" for a in sorted(t["p"])], ["10.25", "6.08", "4.18", "3.50", "7.39",
                                                                         "4.86", "3.53", "2.40"])
        p, gap = t["p"], t["gap"]["gap"]
        total = 0.0
        for s in ("-think0", "-c2", "-c4"):
            base, d2 = p["baseline-u4897f07-mtp1207" + s], p["spec-mtpe-n2-u4897f07-mtp1207" + s]
            total += base + d2 + 2 * t["factors"]["i"] * d2 + 4 * gap
        self.assertAlmostEqual(R.square_hours(p, t["factors"]["i"], gap), 8 * total / 60, places=9)
        self.assertEqual((f"{gap:.3f}", f"{t['factors']['i']:.3f}", f"{total:.2f}", f"{8 * total / 60:.2f}"),
                         ("0.299", "1.108", "52.03", "6.94"))
        # without a depth-1 factor, depth 1 takes as long as no speculation
        self.assertGreater(R.square_hours(p, None, gap), R.square_hours(p, t["factors"]["i"], gap))

    def test_the_preflights_from_the_chain_logs(self):
        def at(rel, pattern):
            return dt.datetime.fromisoformat(re.search(pattern, text(rel), re.M).group(1))

        start = r"^\[([\d-]+ [\d:]+)\] chain start "
        env = r"^date: ([\d-]+T[\d:]+)"
        pilot_env = at("results/pilot/pload_20261218_080049/env.txt", env)
        want = {"preflight_pilot": pilot_env - at(CHAIN_PILOT, start),
                "pilot": at(CHAIN_PILOT, r"^\[([\d-]+ [\d:]+)\] load-p1 rc=0 ") - pilot_env,
                "preflight_run": at("results/p1_20261218_092059/env.txt", env) - at(CHAIN_RUN, start)}
        got = figures()["time"]["chain"]
        for k, d in want.items():
            self.assertAlmostEqual(got[k], d.total_seconds() / 60, places=9, msg=k)
        q = {"preflight_pilot": at("results/pilot/qload_20261224_143306/env.txt", env)
             - at("results/chain_q_20261224/chain_qpilot_20261224_143306/chain.log", start),
             "preflight_run": at("results/q1_20261224_162816/env.txt", env)
             - at("results/chain_q_20261224/chain_q1_20261224_162745/chain.log", start)}
        got = figures()["time"]["chain_q"]
        for k, d in q.items():
            self.assertAlmostEqual(got[k], d.total_seconds() / 60, places=9, msg=k)
        self.assertIn("took 70.6 min (pilot chain) and 70.8 min (run), its pilot 8.55 min", output())
        self.assertIn("is 10.8 h on the cascade's row and 11.2 h on the last", output())

    def test_the_cascade(self):
        self.assertIn("twelve arms", R.cascade(8.0))
        self.assertIn("revised", R.cascade(8.01))


class TheKernels(unittest.TestCase):
    def test_the_quantised_table(self):
        k = figures()["kernels"]
        prods = P.products(P.rows_record())
        for level in (1, 2, 4):
            # no speculation and depth 2 are Phase P's own crossings
            self.assertEqual(k["quant"][(level, 2)], P.crossing(prods, True, level))
            self.assertEqual(k["quant"][(level, 0)]["target"], P.crossing(prods, False, level)["target"])

        def got(level, name):
            xs = k["quant"][(level, 1)][name]
            types = [x["type"] for x in xs if not x["expert"]]
            return ({t: types.count(t) for t in sorted(set(types))}, sum(x["expert"] for x in xs))

        for name in ("target", "catch-up", "draft"):
            self.assertEqual(got(1, name), ({}, 0))
        self.assertEqual(got(2, "target"), ({"Q5_K": 30, "Q6_K": 1}, 0))
        self.assertEqual(got(2, "catch-up"), ({"Q5_K": 9}, 0))
        self.assertEqual(got(2, "draft"), ({}, 0))
        self.assertEqual(got(4, "target"), ({"Q5_K": 30, "Q6_K": 1, "Q8_0": 261}, 0))
        self.assertEqual(got(4, "catch-up"), ({"Q5_K": 9}, 0))
        self.assertEqual(got(4, "draft"), ({"Q5_K": 10, "Q6_K": 1}, 0))
        self.assertIn("output.weight", [x["name"] for x in k["quant"][(2, 1)]["target"]])

    def test_the_float_products(self):
        flo = figures()["kernels"]["flo"]
        bf16 = [x for x in flo if x["type"] == "BF16"]
        self.assertEqual((sum(not x["name"].startswith("blk.40.") for x in bf16),
                          sum(x["name"].startswith("blk.40.") for x in bf16)), (22, 2))
        self.assertEqual(sorted({(x["type"], x["ne00"], x["ne01"]) for x in flo}),
                         [("BF16", 2048, 128), ("BF16", 2048, 512), ("BF16", 2048, 2048), ("BF16", 2048, 8192),
                          ("F32", 2048, 1), ("F32", 2048, 256)])
        self.assertEqual(sum(x["type"] == "F32" for x in flo), 82)

    def test_each_float_shape_by_width(self):
        widths = (1, 2, 3, 4, 5, 6, 8, 9, 12, 16, 17)
        v, f, c = "MMVF", "MMF", "cuBLAS"
        want = {("BF16", 128): (v, v, v, v, v, f, f, f, f, f, c),
                ("BF16", 512): (v, f, f, f, f, f, f, f, f, f, c),
                ("BF16", 2048): (v, f, f, f, f, f, f, f, f, f, c),
                ("BF16", 8192): (v, f, f, f, f, f, f, f, f, f, c),
                ("F32", 256): (v, v, v, f, f, f, f, f, f, f, c),
                ("F32", 1): (v, v, v, c, c, c, c, v, v, v, v)}
        for (t, rows), ks in want.items():
            self.assertEqual(tuple(R.float_kernel(t, 2048, rows, w) for w in widths), ks, (t, rows))
        with self.assertRaises(R.Refused):
            R.float_kernel("F16", 2048, 128, 2)


class TheBuild(unittest.TestCase):
    def setUp(self):
        if not (BUILD / "ggml").exists():
            why = "the float kernels' thresholds are not checked against the build's source: its tree is not on this host"
            sys.stderr.write(f"\nSKIPPED LOUDLY: {why}\n")
            self.skipTest(why)

    def lines(self, rel: str, a: int, b: int) -> str:
        return "\n".join((BUILD / rel).read_text(encoding="utf-8").splitlines()[a - 1:b])

    def source(self, key: str) -> str:
        rel, at = R.FLOAT_SOURCES[key]
        a, _, b = str(at).partition("-")
        return self.lines(rel, int(a), int(b or a))

    def test_the_tree_is_the_builds_commit_unmodified(self):
        head = subprocess.run(["git", "-C", str(BUILD), "rev-parse", "HEAD"], capture_output=True, text=True)
        self.assertEqual(head.stdout.strip(), P.BUILD_COMMIT)
        state = subprocess.run(["git", "-C", str(BUILD), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True)
        self.assertEqual((state.returncode, state.stdout), (0, ""))

    def test_each_threshold_is_where_the_script_says(self):
        self.assertIn(f"#define MMVF_MAX_BATCH_SIZE {R.MMVF_MAX} ", self.source("mmvf_max"))
        self.assertIn(f"#define MMF_ROWS_PER_BLOCK {R.MMF_ROWS}", self.source("mmf_rows"))
        mmvf = joined(self.source("mmvf"))
        for want in (f"src0_ne[0] >= {R.BUDGET_MIN_K}",
                     f"? MMVF_MAX_BATCH_SIZE : {R.BUDGET_BF16_NCOLS};",
                     f"blackwell ? 6144 : {R.BUDGET_MAX_K};",
                     "ne11 <= max_ncols && src0_ne[1]*ne11*256 <= nsm*std::min(src0_ne[0], max_k)",
                     f"if (ampere_mma_available(cc)) {{ return ne11 <= {R.F32_MMA_NCOLS}; }}",
                     "if (src0_small && !src0_mmf) { return ne11 <= MMVF_MAX_BATCH_SIZE; } "
                     f"if (ampere_mma_available(cc)) {{ return src0_small && ne11 == {R.BF16_MMA_NCOLS}; }}"):
            self.assertIn(want, mmvf)
        mmf = self.source("mmf")
        for want in ("src0_ne[0] % (warp_size * (4/ts)) != 0", "src0_ne[1] % mmf_get_rows_per_block(cc) != 0",
                     f"src1_ncols > {R.MMF_MAX_NCOLS}"):
            self.assertIn(want, mmf)
        mm = joined(self.source("dispatch"))
        self.assertIn("if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE", mm)
        self.assertIn("src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type", mm)
        self.assertIn("nsm = prop.multiProcessorCount;", joined(self.source("nsm")))


class TheDetector(unittest.TestCase):
    def regex(self, s: str, longest: int = 64) -> str | None:
        for u in range(1, longest + 1):
            m = re.search(r"(.{%d})\1{%d,}" % (u, math.ceil(256 / u) - 1), s, re.S)
            if m:
                return m.group(1)
        return None

    def test_it_finds_what_the_regular_expression_finds(self):
        rng = random.Random(7)
        hits = misses = 0
        for i in range(60):
            alphabet = ("ab", "abc \n", "a中\U0001F600b")[i % 3]
            u = rng.choice((1, 2, 3, 5, 16, 17, 31, 63, 64, 65))
            unit = "".join(rng.choice(alphabet) for _ in range(u))
            k = math.ceil(256 / u) + rng.choice((-2, -1, 0, 1))
            s = ("".join(rng.choice(alphabet + "xyzw") for _ in range(rng.randrange(0, 300))) + unit * max(k, 1)
                 + unit[:rng.randrange(u)] + "".join(rng.choice("xyzw") for _ in range(rng.randrange(0, 80))))
            got = R.repeat_unit(s)
            self.assertEqual(got, self.regex(s), (i, u, k))
            self.assertEqual(R.repeat_unit(s, P.UNIT_MAX), P.repeat_unit(s), (i, u, k))
            hits, misses = hits + (got is not None), misses + (got is None)
        self.assertGreater(min(hits, misses), 10)

    def test_exactly_at_the_threshold_and_one_short(self):
        letters = [chr(0x100 + i) for i in range(255)]
        for u, copies in ((1, 256), (16, 16), (17, 16), (63, 5), (64, 4)):
            unit = "".join(letters[:u])
            self.assertEqual(R.repeat_unit("<" + unit * copies + ">"), unit, u)
            self.assertIsNone(R.repeat_unit("<" + unit * (copies - 1) + ">"), u)
        for u, copies in ((65, 8), (255, 3)):
            self.assertIsNone(R.repeat_unit("".join(letters[:u]) * copies), u)
        unit = "".join(letters[:17])
        self.assertIsNone(R.repeat_unit(unit * 15 + unit[:16]))
        self.assertIsNone(R.repeat_unit(""))

    def test_the_synthetic_strings(self):
        xs = R.synthetic_strings()
        self.assertEqual([(x["u"], x["copies"], x["extra"], x["chars"], x["fires"]) for x in xs],
                         [(1, 256, 0, 256, True), (16, 16, 0, 256, True), (17, 16, 0, 272, True),
                          (63, 5, 0, 315, True), (64, 4, 0, 256, True), (1, 255, 0, 255, False),
                          (16, 15, 0, 240, False), (17, 15, 0, 255, False), (63, 4, 0, 252, False),
                          (64, 3, 0, 192, False), (65, 8, 0, 520, False), (255, 3, 0, 765, False),
                          (17, 15, 16, 271, False)])
        for x in xs:
            self.assertEqual(self.regex(x["text"]), x["unit"] if x["fires"] else None, x["u"])
        self.assertEqual([x["text"] for x in xs], [x["text"] for x in R.synthetic_strings()])
        # the generator's own run finder sees a run that the string was not meant to hold
        self.assertEqual(R.threshold_runs("q" + "z" * 256 + "q")[0], (1, 1, 257))
        self.assertEqual(R.threshold_runs("q" + "z" * 255 + "q"), [])

    def test_the_acceptance_rule_starts_at_depth_two(self):
        r = {"reasoning_content": "", "content": "abcdefgh", "predicted_n": 8,
             "timings": {"draft_n": 256, "draft_n_accepted": 244}}
        self.assertEqual(R.collapse(r, 2), ("acceptance", None))
        self.assertIsNone(R.collapse(r, 1))
        for short in ({"draft_n": 255, "draft_n_accepted": 255}, {"draft_n": 256, "draft_n_accepted": 243}):
            self.assertIsNone(R.collapse({**r, "timings": short}, 2))
        loop = {**r, "content": "ab" * 200, "predicted_n": 100}
        self.assertEqual((R.collapse(loop, 1), R.collapse(loop, 0)), (("repeat", 2), ("repeat", 2)))
        # only the last 512 tokens are read
        early = {**r, "timings": {}, "content": "a" * 300 + "".join(chr(0x4E00 + i) for i in range(5000)),
                 "predicted_n": 5300}
        self.assertIsNone(R.collapse(early, 2))

    def test_the_observed_checks(self):
        d = figures()["detector"]
        self.assertEqual(d["negative"], {"N's Qwen4 arms": (1800, 0), "P, one in flight": (3200, 0)})
        self.assertEqual(sorted(u for _, _, _, rule, u in d["p_hits"] if rule == "repeat"), [14, 17, 20, 34, 35])
        self.assertEqual({(a, t) for a, _, t, rule, _ in d["p_hits"] if rule == "acceptance"},
                         {("spec-mtpe-n2-u4897f07-mtp1207-think0", "he123_code")})
        self.assertEqual(sum(rule == "acceptance" for *_, rule, _ in d["p_hits"]), 8)
        self.assertEqual({a: (x["fired"], x["requests"], x["kinds"], x["repeat"]) for a, x in d["m_acc"].items()},
                         {"spec-mtpe-n1-pr33778": (40, 1000, ["code"], 0),
                          "spec-mtpe-n1-pr33778-mtp1207": (20, 1000, ["code"], 0)})
        # the MTP arm's collapsed sub-blocks leave its comparison; the baseline's stay
        self.assertEqual({c: (x["held"], x["blocks"], f"{x['g']:.4f}") for c, x in d["p_f"].items()},
                         {"c2": ([6], 7, "1.2255"), "c4": ([3], 7, "1.1879")})


def tree(kn, c, d, w, eligible, failing, unjudged=frozenset()):
    """The decision as the phase states it, written out apart from the script's."""
    kept = "base" if "old1" in failing else "old1"
    lacking = unjudged - failing
    if not kn or "old1" in lacking:
        return kept
    c = c and not failing & {"old1", "new2"}
    d = None if failing & {"new1", "new2"} else d
    w = w and not failing & {"new1", "old1"}

    def ok(a):
        return eligible[a] and a not in failing and a not in lacking
    if c:
        if d is False and ok("new1"):
            return "new1"
        if ok("new2"):
            return "new2"
        if ok("new1"):
            return "new1"
        if ok("old1"):
            return "old1"
    else:
        if w and d is not True and ok("new1"):
            return "new1"
        if ok("old1"):
            return "old1"
        if d is False and ok("new1"):
            return "new1"
        if ok("new2"):
            return "new2"
        if ok("new1"):
            return "new1"
    return kept if lacking else "base"


class TheRules(unittest.TestCase):
    def test_the_decision_over_every_case(self):
        arms = ("old1", "new1", "new2")
        sets = [frozenset(x) for n in range(4) for x in itertools.combinations(arms, n)]
        seen = set()
        for kn, c, d, w, a, b, e, failing, unjudged in itertools.product(
                (True, False, None), (True, False), (True, False, None), (True, False), *[(True, False)] * 3,
                sets, sets):
            eligible = dict(zip(arms, (a, b, e)))
            got = R.decision(kn, c, d, w, eligible, failing, unjudged)
            # "no decision" as the section words it
            lacking = {x for x in unjudged if x not in failing}
            left = [x for x in arms if eligible[x] and x not in failing and x not in lacking]
            self.assertEqual(R.no_decision(kn, eligible, failing, unjudged),
                             not kn or "old1" in lacking or bool(lacking) and not left)
            self.assertEqual(got, tree(kn, c, d, w, eligible, failing, unjudged),
                             (kn, c, d, w, eligible, failing, unjudged))
            seen.add(got)
        self.assertEqual(seen, {"old1", "new1", "new2", "base"})

    def test_the_cases_by_name(self):
        all_ok = {"old1": True, "new1": True, "new2": True}
        none_ok = {"old1": False, "new1": False, "new2": False}
        no = frozenset()
        self.assertEqual(R.decision(True, True, True, False, all_ok), "new2")
        self.assertEqual(R.decision(True, True, False, False, all_ok), "new1")
        self.assertEqual(R.decision(True, False, True, False, all_ok), "old1")
        self.assertEqual(R.decision(True, False, False, True, all_ok), "new1")
        self.assertEqual(R.decision(False, True, True, True, all_ok), "old1")
        self.assertEqual(R.decision(None, True, True, True, all_ok, frozenset({"old1"})), "base")
        self.assertEqual(R.decision(True, False, True, False, {**all_ok, "old1": False}), "new2")
        # D vetoes the file switch, and depth 1 is taken ahead of depth 2 only where D is judged
        self.assertEqual(R.decision(True, False, True, True, all_ok), "old1")
        self.assertEqual(R.decision(True, True, None, False, all_ok), "new2")
        self.assertEqual(R.decision(True, False, None, False, {**all_ok, "old1": False}), "new2")
        self.assertEqual(R.decision(True, False, None, True, all_ok), "new1")
        # no decision: the current arm lacks data, or nothing is eligible and something lacks it
        self.assertEqual(R.decision(True, True, False, False, all_ok, no, frozenset({"old1"})), "old1")
        self.assertEqual(R.decision(True, False, None, False, none_ok, no, frozenset({"new2"})), "old1")
        self.assertEqual(R.decision(True, False, False, False, none_ok), "base")
        self.assertEqual(R.decision(True, False, False, False, none_ok, frozenset({"new2"}), frozenset({"new2"})),
                         "base")
        # an arm that fails the crash rule is not one that wants data, though it may lack it too
        old = frozenset({"old1"})
        self.assertEqual(R.decision(True, False, False, False, {**all_ok, "old1": False}, old, old), "new1")

    def test_the_families_at_their_thresholds(self):
        def at(edge, family, key, side):
            half = R.A.interval(0.0, 0.01, 50, level)[1]
            centre = math.log(edge) + (half if side == "lo" else -half)
            return family(centre - 1e-9, 0.01, 50)[key], family(centre + 1e-9, 0.01, 50)[key]

        level = R.C_LEVEL
        self.assertEqual(at(0.98, R.family_c, "shown", "hi"), (True, False))
        self.assertEqual(at(0.98, R.family_d, "shown", "hi"), (True, False))
        self.assertEqual(at(0.98, R.family_w, "shown", "lo"), (False, True))
        level = R.E_LEVEL
        self.assertEqual(at(1.01, R.family_e, "eligible", "lo"), (False, True))
        self.assertEqual(at(1.0, R.family_e, "faster", "lo"), (False, True))
        self.assertEqual((R.E_LEVEL, R.C_LEVEL), (1 - 0.05 / 9, 1 - 0.10 / 3))
        for family in (R.family_c, R.family_d, R.family_w):
            self.assertEqual((family(None)["judged"], family(None)["shown"]), (False, False))
        self.assertEqual((R.family_e(None)["faster"], R.family_e(None)["eligible"]), (False, False))

    def test_a_verdict_is_predicted_only_at_both_ends_under_every_stand_in(self):
        small, big = {"se": 0.002, "df": 20}, {"se": 0.02, "df": 20}
        clear = {"lo": 0.90, "hi": 0.93}
        self.assertEqual(R.verdict(clear, [small], R.p_slower)["out"], "shown")
        self.assertEqual(R.verdict({"lo": 0.90, "hi": 0.99}, [small], R.p_slower)["out"], "not predicted")
        self.assertEqual(R.verdict({"lo": 0.99, "hi": 1.02}, [small], R.p_slower)["out"], "not shown")
        self.assertEqual(R.verdict({"lo": 0.90, "hi": 0.95}, [small], R.p_slower)["out"], "shown")
        self.assertEqual(R.verdict({"lo": 0.90, "hi": 0.95}, [small, big], R.p_slower)["out"], "not predicted")
        self.assertEqual(R.verdict({"lo": 1.02, "hi": 1.05}, [small], R.p_not_slower)["out"], "shown")

    def test_the_range_at_thinking_off(self):
        v = figures()
        al = v["allow"]
        m, i = v["m"], v["i"]
        centres = [(m["c"]["g"], m["c"]["se"]),
                   (i["d"]["g"] / m["w"]["g"], math.sqrt(i["d"]["se"] ** 2 + m["w"]["se"] ** 2))]
        kept, ends = 92, []
        for g, se in centres:
            for e in (m["c"],):                        # C's own two arms ran in M alone
                run = math.sqrt(e["var_p"] / kept + e["var_b"] / 8)
                h = 1.96 * math.sqrt(se ** 2 + run ** 2) + al["s"] + al["build"]
                ends += [g * math.exp(-h), g * math.exp(h)]
        got = v["pred"]["comparisons"]["off"]["c"]["range"]
        self.assertAlmostEqual(got["lo"], min(ends), places=12)
        self.assertAlmostEqual(got["hi"], max(ends), places=12)


class TheProbabilities(unittest.TestCase):
    def test_the_bounds_quantiles(self):
        for se, df in ((0.00127, 7.0), (0.00756, 91.0)):
            one = t_quantile(1 - (0.10 / 3) / 2, df)          # C, D and W: one-sided 98.33 %
            nine = t_quantile(1 - (0.05 / 9) / 2, df)         # E: one-sided 99.72 %
            self.assertAlmostEqual(R.half_width(se, df), math.exp(one * se) - 1, places=8)
            for g in (0.96, 0.975, 0.985):
                self.assertAlmostEqual(R.p_slower(g, se, df), phi(math.log(0.98 / g) / se - one), places=6)
                self.assertAlmostEqual(R.p_not_slower(g, se, df), phi(math.log(g / 0.98) / se - one), places=6)
            for g in (1.0, 1.01):
                self.assertAlmostEqual(R.p_faster(g, se, df), phi(math.log(g) / se - nine), places=6)
        self.assertIn("| 8 | 0.33 % | 0.47 % | 0.51 % | 0.72 % |", output())

    def test_the_combined_bound(self):
        per, total = R.combined_bound()
        self.assertAlmostEqual(per, 3 * (0.10 / 3 / 2) + 3 * (0.05 / 9 / 2), places=12)
        self.assertAlmostEqual(total, 0.175, places=12)
        self.assertIn("5.83 % per condition, 17.5 % over three", output())


class TheStandInsOfEachRange(unittest.TestCase):
    def range_of(self, centres, runs):
        v = figures()
        allow = v["allow"]["s"] + v["allow"]["build"]
        ends = [g * math.exp(sign * (1.96 * math.hypot(se, run) + allow))
                for g, se in centres for run in runs for sign in (-1, 1)]
        return min(ends), max(ends)

    def own_se(self, e):
        return math.sqrt(e["var_p"] / 92 + e["var_b"] / 8)

    def test_each_comparison_has_its_own_arms_variance(self):
        off = figures()["var"]["off"]
        self.assertEqual([x["name"] for x in off["c"]], ["M, old d1 / new d2"])
        self.assertEqual([x["name"] for x in off["d"]], ["I, new d1 / new d2", "M, new d1 / new d2"])
        self.assertEqual([x["name"] for x in off["w"]], ["M, new d1 / old d1"])
        self.assertIn("| 0.985 | 0.689 |", output())

    def test_d_spans_i_and_m(self):
        v = figures()
        self.assertEqual([x["name"] for x in v["pred"]["d_centres"]], ["I", "M"])
        i, m = v["i"]["d"], v["m"]["d"]
        lo, hi = self.range_of([(i["g"], i["se"]), (m["g"], m["se"])], [self.own_se(i), self.own_se(m)])
        got = v["pred"]["comparisons"]["off"]["d"]["range"]
        self.assertAlmostEqual(got["lo"], lo, places=12)
        self.assertAlmostEqual(got["hi"], hi, places=12)
        self.assertEqual(f"{got['hi']:.4f}", "0.9339")

    def test_w_spans_m_and_both_of_js_contexts(self):
        v = figures()
        self.assertEqual([x["name"] for x in v["pred"]["w_centres"]],
                         ["M", "J at 65,536 tokens", "J at 113,664 tokens"])
        m = v["m"]["w"]
        lo, hi = self.range_of([(m["g"], m["se"])] + [(x["g"], x["se"]) for x in v["j"].values()], [self.own_se(m)])
        got = v["pred"]["comparisons"]["off"]["w"]["range"]
        self.assertAlmostEqual(got["lo"], lo, places=12)
        self.assertAlmostEqual(got["hi"], hi, places=12)
        self.assertEqual((f"{got['lo']:.3f}", f"{got['hi']:.3f}"), ("0.962", "1.038"))

    def test_the_depth_2_ranges_are_replications_of_p(self):
        v = figures()
        s = v["allow"]["s"]
        stand = {"off": (v["t1"], v["t1"]["se"]),
                 "c2": (v["f"]["c2"], v["f"]["c2"]["sd"] / math.sqrt(8)),
                 "c4": (v["f"]["c4"], v["f"]["c4"]["sd"] / math.sqrt(8))}
        for c, (e, run) in stand.items():
            # the session allowance alone: the same build, no stand-in from #33778's
            half = 1.96 * math.hypot(e["se"], run) + s
            got = v["pred"]["e"][c]["new2"]["range"]
            self.assertAlmostEqual(got["lo"], e["g"] * math.exp(-half), places=12, msg=c)
            self.assertAlmostEqual(got["hi"], e["g"] * math.exp(half), places=12, msg=c)


class TheStepModel(unittest.TestCase):
    def test_acceptance_is_pooled_over_the_draft_calls(self):
        m = figures()["model"]["levels"]
        for level, suffix in ((1, ""), (2, "-c2"), (4, "-c4")):
            rows = rows_of(P_SQ, "spec-mtpe-n2-u4897f07-mtp1207" + suffix, 8)
            # the steps after the first token, a weight apart from the script's
            steps = [r["predicted_n"] - 1 - r["draft_n_accepted"] for r in rows]
            for i, key in enumerate(("r1", "r2")):
                want = sum(r["log_acc_per_pos"][i] * n for r, n in zip(rows, steps)) / sum(steps)
                self.assertAlmostEqual(m[level][key], want, delta=5e-4, msg=(level, key))

    def test_it_gives_back_ps_tokens_a_step(self):
        mod = figures()["model"]
        got = re.search(r"^- spec-mtpe-n2-u4897f07-mtp1207: (\d\.\d{4}) tokens a verification step",
                        text(P_REPORT), re.M)
        self.assertEqual(f"{mod['tokens_a_step']:.4f}", got.group(1))
        one = mod["levels"][1]
        self.assertAlmostEqual(1 + one["r1"] + one["r2"], float(got.group(1)), delta=0.002)

    def test_its_miss_is_printed_beside_it(self):
        self.assertEqual(f"{figures()['model']['levels'][1]['d'][0]:.3f}", "0.913")
        self.assertIn("2.1 % and 1.9 % above what was measured, as large as the 2 % margin", output())


class ThePredictions(unittest.TestCase):
    def test_the_outcomes(self):
        pr = figures()["pred"]
        co = pr["comparisons"]
        self.assertEqual((co["off"]["c"]["out"], co["off"]["d"]["out"], co["off"]["w"]["out"]),
                         ("shown", "shown", "not predicted"))
        for c in ("c2", "c4"):
            self.assertEqual([co[c][k]["out"] for k in "cdw"], ["not predicted"] * 3, c)
        self.assertEqual({(c, k) for c in pr["e"] for k, x in pr["e"][c].items() if x["out"] == "shown"},
                         {(c, k) for c in ("off", "c2", "c4") for k in ("old1", "new1", "new2")})
        self.assertEqual({c: x["setting"] for c, x in pr["settings"].items()},
                         {"off": "new2", "c2": None, "c4": None})

    def test_the_list(self):
        lines = R.prediction_lines(figures())
        self.assertEqual(len(lines), 7)
        self.assertTrue(lines[0].startswith("The known negative holds over the thinking-off arms it can judge."))
        self.assertIn("on the old file, which ran with thinking on: 0 of 100 over 6.", lines[0])
        self.assertIn("within 0.87 to 0.95", lines[2])
        self.assertEqual(lines[6], "The setting: off: new file, depth 2; c2: not predicted; c4: not predicted.")

    def test_the_pilots_floors(self):
        tags = [json.loads(x)["tag"] for x in text("bench/prompts/h_prompts.jsonl").splitlines()[:2]]

        def share(run, arm):
            rows = [r for r in rows_of(f"results/{run}/sq1", arm, 6) if r["tag"] in tags]
            return sum(r["draft_n_accepted"] for r in rows) / sum(r["draft_n"] for r in rows)

        old1 = share("h1_20261209_021336", "spec-mtpe-n1-pr33778")
        new1 = share("i1_20261212_075103", "spec-mtpe-n1-pr33778-mtp1207")
        got = figures()["floors"]
        self.assertAlmostEqual(got["old1"], old1, places=12)
        self.assertAlmostEqual(got["new1"], new1, places=12)
        self.assertEqual(got["new2"]["floor"], "0.256")
        out = output()
        self.assertIn("in runs with thinking on:", out)
        self.assertIn(f"- old file, depth 1: 0.5 x {old1:.3f} = {old1 / 2:.3f} ", out)
        self.assertIn(f"- new file, depth 1: 0.5 x {new1:.3f} = {new1 / 2:.3f} ", out)
        self.assertIn("- new file, depth 2: 0.256, P's floor", out)

    def test_the_step_model_ends(self):
        m = figures()["model"]["levels"]
        self.assertAlmostEqual(m[1]["d"][0], m[1]["d"][1], places=12)
        for level in (2, 4):
            x = m[level]
            # depth 1's cost growing with the level leaves the one-in-flight ratio of the two step costs
            self.assertAlmostEqual(x["d"][0], (1 + x["r1"]) / (1 + x["r1"] + x["r2"]) * 1.661 / 1.416, places=12)
            self.assertLess(x["d"][0], 0.98)
            self.assertGreater(x["d"][1], 0.98)


class TheSimulation(unittest.TestCase):
    def test_the_unconditional_rates_are_nominal(self):
        for key, x in figures()["sim"].items():
            for k in ("uncond_w", "uncond_d"):
                self.assertTrue(0.0145 < x[k] < 0.0190, (key, k, x[k]))

    def test_w_is_conservative_and_d_is_not(self):
        for key, x in figures()["sim"].items():
            for r in x["rates"]["w"]:
                if r["read"] > 0.5:
                    self.assertLess(r["rate"], 0.019, key)
            moved = {r["c"]: r for r in x["rates"]["d_moved"]}
            self.assertGreater(moved[0.98]["rate"], 0.05, key)
            self.assertLess(moved[0.98]["joint"], 0.019, key)
            self.assertLess(abs(moved[0.94]["rate"] - moved[0.94]["joint"]), 1e-4, key)

    def test_the_drawn_covariance_is_the_one_given(self):
        s = [[4.0, 2.0, 1.0], [2.0, 3.0, 0.5], [1.0, 0.5, 2.0]]
        l = R.cholesky(s)
        rng, n, df = random.Random(3), 20000, 7
        total = [0.0] * 6
        for _ in range(n):
            total = [a + b / df / n for a, b in zip(total, R.quad(R.bartlett(rng, l, df)))]
        want = [s[0][0] + s[2][2] - 2 * s[0][2], s[1][1] + s[2][2] - 2 * s[1][2],
                s[0][0] + s[1][1] - 2 * s[0][1], s[0][0], s[1][1], s[2][2]]
        for got, exact in zip(total, want):
            self.assertAlmostEqual(got / exact, 1.0, delta=0.03)
        with self.assertRaises(R.Refused):
            R.cholesky([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    def test_a_rate_is_over_the_draws_it_is_given(self):
        self.assertEqual(R.rate_given([True, True, False, False], [True, False, True, False]),
                         {"read": 0.5, "n": 2, "rate": 0.5, "joint": 0.25})
        self.assertIsNone(R.rate_given([True], [False])["rate"])
        self.assertEqual(R.share([{"rate": 0.5, "read": 0.005}]), "-")
        self.assertEqual(R.share([{"rate": 0.1, "read": 0.5}, {"rate": 0.8, "read": 0.5}]),
                         "10.00 % to 80.00 % (0.500)")

    def test_the_decision_turns_on_d_only_there(self):
        for w, o, a, b in itertools.product((False, True), repeat=4):
            eligible = {"old1": o, "new1": a, "new2": b}
            # C did not move and depth 1's new file is eligible: D vetoes W's switch to it where another arm is
            # eligible, and where W does not take it, decides between it and depth 2 once the old file is not
            turns = a and ((o or b) if w else (not o and b))
            self.assertEqual(R.tree_reads_d(False, w, eligible), turns, (w, o, a, b))

    def test_d_is_read_where_the_decision_turns_on_it_and_counted_in_both_places(self):
        inf = math.inf
        # each draw's uC, uD, lW, lo_old1, lo_new1, lo_new2: an infinite error sets each verdict at any gains
        three = [(inf, -inf, -inf, -inf, inf, inf),      # C not moved, the decision turns on D
                 (inf, -inf, -inf, -inf, -inf, inf),     # C not moved, depth 1's file not eligible, D not turned on
                 (-inf, -inf, -inf, -inf, inf, inf)]     # C moved
        d = dict(zip(("uC", "uD", "lW", "lo_old1", "lo_new1", "lo_new2"), map(list, zip(*three))))
        got = R.conditional_rates(d)
        self.assertEqual({r["n"] for r in got["d_other"]}, {1})
        self.assertEqual({r["n"] for r in got["d_moved"]}, {1})
        self.assertEqual(set(got["d_wrong"]), {2 / 3})

    def test_the_other_branch_is_reached_and_its_largest_rate_is_the_sections(self):
        rows = [r for x in figures()["sim"].values() for r in x["rates"]["d_other"] if r["read"] >= 0.01]
        self.assertGreater(len(rows), 0)
        most = max(r["rate"] for r in rows)
        self.assertIn(f"where the decision turns on D, D's at most {R.pct(most)}", joined(section()))
        self.assertIn("**D on the other branch.**", output())

    def test_in_flight_the_two_depth_1_arms_correlation_is_open(self):
        for rho in (0.0, 0.9):
            s = R.in_flight(0.02, rho)
            var = {k: s[i][i] + s[j][j] - 2 * s[i][j] for k, i, j in (("c", 0, 2), ("d", 1, 2), ("w", 1, 0))}
            for k, want in (("c", 0.0004), ("d", 0.0004), ("w", 0.0004 * (1 - rho))):
                self.assertAlmostEqual(var[k], want, places=15, msg=(rho, k))
        sim = figures()["sim"]
        self.assertEqual({k[2] for k in sim if k[0] != "off"}, {0.0, 0.9, 0.99})
        for key in {k[:2] for k in sim if k[0] != "off"}:
            at = [next(r for r in sim[(*key, rho)]["rates"]["d_moved"] if r["c"] == 0.98)["rate"]
                  for rho in (0.0, 0.9, 0.99)]
            self.assertLess(at[0], 0.15, key)
            self.assertGreater(at[1], 0.55, key)
            self.assertGreater(at[2], 0.80, key)
        bound = output().split("**The combined bound.**")[1]
        row = next(line for line in bound.splitlines() if line.startswith("| c2 | F's block SD |"))
        self.assertRegex(row.split("|")[4], r"^ \d+\.\d\d % to \d+\.\d\d % \(0\.0\d\d\) $")
        self.assertIn("none of it is registered; the union bound is what holds", output())


class TheTracking(unittest.TestCase):
    """tracked() and whole() against a repository made here, in each state git can hold a record in."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="r-tracking-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        for patch in (mock.patch.dict(os.environ, env, clear=True), mock.patch.object(R, "ROOT", self.root)):
            patch.start()
            self.addCleanup(patch.stop)
        self.git("init", "-q")
        (self.root / "run").mkdir()
        self.write("run/a.json", "{}")
        self.write("run/b.json", "[]")
        self.git("add", "run")
        self.git("commit", "-q", "-m", "records")

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)

    def write(self, rel: str, what: str):
        (self.root / rel).write_text(what)

    def refused(self, why: str, rel: str = "run/a.json"):
        with self.assertRaisesRegex(R.Refused, why):
            R.tracked([rel])

    def test_committed_and_untouched_passes(self):
        R.tracked(["run/a.json", "run/b.json"])
        R.whole("run")

    def test_an_edit_staged_or_not(self):
        self.write("run/a.json", "{ }")
        self.refused("run/a.json: not as HEAD holds it")
        self.git("add", "run/a.json")
        self.refused("run/a.json: not as HEAD holds it")

    def test_a_file_head_does_not_hold(self):
        self.write("run/c.json", "{}")
        self.refused("run/c.json: not tracked", "run/c.json")
        self.git("add", "run/c.json")                       # staged, not committed
        self.refused("run/c.json: not as HEAD holds it", "run/c.json")

    def test_a_file_out_of_the_index_or_gone(self):
        self.git("rm", "-q", "--cached", "run/a.json")
        self.refused("run/a.json: not tracked")
        (self.root / "run/a.json").unlink()
        self.refused("run/a.json: missing")

    def test_the_directory_holds_heads_records_and_no_other(self):
        self.write("run/c.json", "{}")
        with self.assertRaisesRegex(R.Refused, "not the records HEAD holds there: run/c.json"):
            R.whole("run")
        (self.root / "run/c.json").unlink()
        (self.root / "run/b.json").unlink()
        with self.assertRaisesRegex(R.Refused, "not the records HEAD holds there: run/b.json"):
            R.whole("run")
        (self.root / "none").mkdir()
        with self.assertRaisesRegex(R.Refused, "none held"):
            R.whole("none")

    def test_a_copy_without_history_has_only_to_hold_the_files(self):
        shutil.rmtree(self.root / ".git")
        self.write("run/c.json", "{}")
        try:
            R.tracked(["run/a.json", "run/c.json"])
            R.whole("run")
        except R.Refused as e:
            self.fail(f"a tree with no history is refused: {e}")
        self.refused("run/z.json: missing", "run/z.json")
        (self.root / "none").mkdir()
        with self.assertRaisesRegex(R.Refused, "none: no records"):
            R.whole("none")

    def test_no_answer_from_git_stops_it(self):
        with mock.patch.object(R.subprocess, "run", side_effect=OSError("no such program")):
            self.refused("git ls-files did not run")
        shutil.rmtree(self.root / ".git")
        self.write(".git", "gitdir: /nonexistent\n")           # and no repository above is asked instead
        self.refused("git ls-files failed")


class TheRefusals(unittest.TestCase):
    ARM = "baseline-pr33778-mtp1207"

    def load(self):
        return R.load(R.RUN_I, (self.ARM,), 1)

    def changed(self, edit, arm: str | None = None):
        plain = json.loads

        def loads(s, *a, **k):
            d = plain(s, *a, **k)
            if isinstance(d, dict) and "rows" in d:
                edit(d)
            return d
        R.prompts()
        with mock.patch.object(R.json, "loads", loads):
            return R.load(R.RUN_I, (arm or self.ARM,), 1)

    def test_the_record_as_committed_loads(self):
        self.assertEqual(len(self.load()[self.ARM][0]), 100)
        self.assertEqual(len(self.changed(lambda d: None)[self.ARM][0]), 100)

    def test_a_record_that_is_not_as_read_stops_it(self):
        for why, edit in (("resent", lambda d: d["rows"][3].update(attempt=2)),
                          ("not every prompt", lambda d: d["rows"].pop()),
                          ("not every prompt", lambda d: d["rows"].__setitem__(0, dict(d["rows"][1]))),
                          ("without a crash", lambda d: d.update(crashed=True)),
                          ("not arm", lambda d: d.update(arm="other")),
                          ("not arm", lambda d: d.update(repeat=1))):
            with self.assertRaisesRegex(R.Refused, why):
                self.changed(edit)

    def test_a_row_without_a_field_stops_it(self):
        fields = ("predicted_n", "predicted_ms", "finish_reason", "content", "reasoning_content", "timings",
                  "draft_n", "draft_n_accepted", "t_start", "t_end")
        self.assertEqual(sorted(R.ROW_HOLDS), sorted(fields))
        for k in fields:
            for edit in (lambda d, k=k: d["rows"][3].pop(k), lambda d, k=k: d["rows"][3].update({k: None})):
                with self.assertRaisesRegex(R.Refused, f"has no {k}$"):
                    self.changed(edit)
        mtp = "spec-mtpe-n1-pr33778-mtp1207"
        for k in ("draft_n", "draft_n_accepted"):
            with self.assertRaisesRegex(R.Refused, rf"has no timings\.{k}$"):
                self.changed(lambda d, k=k: d["rows"][3]["timings"].pop(k), mtp)

    def test_a_request_at_one_in_flight_without_its_draft_calls_stops_it(self):
        with self.assertRaisesRegex(R.Refused, "draft calls"):
            R.draft_calls([{"log_draft_calls": 3, "draft_n": 6}, {"log_draft_calls": None, "draft_n": 6}], 1)
        self.assertEqual(R.draft_calls([{"log_draft_calls": None, "draft_n": 6}], 2), [3.0])

    def test_a_report_without_the_row_stops_it(self):
        with mock.patch.object(R, "M_REPORT", "analysis/d_report_d3_20261207_020901.md"):
            with self.assertRaisesRegex(R.Refused, "no one row"):
                R.m_head()

    def test_a_record_not_as_head_holds_it_gives_no_figure(self):
        if NO_HISTORY:
            self.skipTest("a copy of the tree without .git: the check against HEAD is what this holds")
        real = R.git
        # a record of a time alone, and one Phase J's report reads for itself
        for rel in (f"{R.RUN_M}/sq1/spec-mtpe-n2-pr33778__rep0.json", f"{R.RUN_J}/sq1/manifest.json"):
            def lied(*args, stdin="", rel=rel):
                out = real(*args, stdin=stdin)
                if args[0] != "hash-object":
                    return out
                return "\n".join("0" * 40 if p == rel else h for p, h in zip(stdin.split("\n"), out.split()))
            with mock.patch.object(R, "git", lied), mock.patch.object(R, "detector", side_effect=AssertionError):
                with self.assertRaisesRegex(R.Refused, f"{re.escape(rel)}: not as HEAD holds it"):
                    R.figures()

    def test_a_file_at_another_sha256_stops_it(self):
        for name, fn in (("ROWS_SHA", R.rows_record), ("BUILD_RECORD_SHA", R.rows_record),
                         ("PROMPTS_SHA", R.prompts.__wrapped__)):
            with mock.patch.object(R, name, "0" * 64):
                with self.assertRaisesRegex(R.Refused, "sha256"):
                    fn()

    def test_a_step_table_that_is_not_there_stops_it(self):
        with mock.patch.object(R, "D3_REPORT", "analysis/d_report_e1_20261207_065552.md"):
            with self.assertRaises(R.Refused):
                R.d3_steps()
        self.assertEqual(R.d3_steps()["spec-mtpe-n1"]["cost"], 1.416)

    def test_a_missing_line_in_a_chain_log_stops_it(self):
        with self.assertRaisesRegex(R.Refused, "no line matches"):
            R.stamp(R.CHAIN_P_PILOT, r"^\[([\d-]+ [\d:]+)\] no such step ")


if __name__ == "__main__":
    unittest.main()
