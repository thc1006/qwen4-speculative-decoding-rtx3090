"""bench/q_probe.py: Phase Q's probes. Each part's
known positive and known negative both ways on tests/fake_q_server.py, the launch path held
to Phase P's recorded argv, the statistics, the gates and the plan. No GPU."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("q_probe_t", ROOT / "bench" / "q_probe.py")
Q = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Q)  # type: ignore[union-attr]

ENV = Q.base_env()
PS = Q.prompts(ENV["BENCH_PROMPT_FILE_SHA"])
TAGS = [p["tag"] for p in PS]
TM = Q.n_times()
PLAN = Q.plan(PS, TM["pred_n"]["base"])
_SCRATCH: list[Path] = []


def tearDownModule():
    for d in _SCRATCH:
        shutil.rmtree(d, ignore_errors=True)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def recorded_argv(run: Path, arm: str) -> list[str]:
    return json.loads((run / "sq1" / f"{arm}__rep0.json").read_text(encoding="utf-8"))["argv"]


class TheLaunchPathIsPhasePs(unittest.TestCase):
    """The probe's servers start on the argv Phase P's runner built, and a variant changes only what it names."""

    @classmethod
    def setUpClass(cls):
        cls.rr = Q.load_runner({**ENV, "BENCH_OUT": tempfile.mkdtemp()})
        _SCRATCH.append(Path(cls.rr.OUT))
        cls.bin = cls.rr.arm_server_bin(Q.ARM["n2"])

    def test_the_greedy_arms_argv_are_the_recorded_ones(self):
        self.assertEqual(Q.argv_for(self.rr, "base"), recorded_argv(Q.P_RUN, Q.ARM["base"]))
        self.assertEqual(Q.argv_for(self.rr, "n2"), recorded_argv(Q.P_RUN, Q.ARM["n2"]))
        self.assertEqual(Q.argv_for(self.rr, "n3"), recorded_argv(Q.N_RUN, Q.ARM["n3"]))
        self.assertEqual(Q.argv_for(self.rr, "n2t0"), recorded_argv(Q.N_RUN, Q.ARM["n2"]))

    def diff(self, a: list[str], b: list[str]) -> list[tuple[int, str, str]]:
        self.assertEqual(len(a), len(b))
        return [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]

    def test_probabilistic_changes_the_draft_sampling_alone(self):
        d = self.diff(Q.argv_for(self.rr, "n2"), Q.argv_for(self.rr, "n2p"))
        self.assertEqual([(x, y) for _, x, y in d], [("greedy", "probabilistic")])
        g = Q.argv_for(self.rr, "n2p")
        self.assertEqual(g[g.index("--spec-draft-sampling") + 1], "probabilistic")
        self.assertEqual(self.diff(Q.argv_for(self.rr, "n3"), Q.argv_for(self.rr, "n3p"))[0][2], "probabilistic")

    def test_part_fs_variants_change_the_context_and_the_cache_alone(self):
        base = Q.argv_for(self.rr, "base")
        c = Q.argv_for(self.rr, "base", "cache")
        self.assertEqual(sorted((x, y) for _, x, y in self.diff(base, c)),
                         [("--no-cache-prompt", "--cache-prompt"), ("16384", "32768")])
        k = Q.argv_for(self.rr, "base", "ctx32k")
        self.assertEqual([(x, y) for _, x, y in self.diff(base, k)], [("16384", "32768")])
        # taskset's own -c is before the binary and is left alone
        self.assertEqual(c[:3], base[:3])

    def test_loading_the_runner_leaves_the_environment_as_it_was(self):
        before = dict(os.environ)
        Q.load_runner({**ENV, "BENCH_OUT": tempfile.mkdtemp(), "BENCH_PORT": "17777"})
        self.assertEqual(dict(os.environ), before)


class TheBodies(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rr = Q.load_runner({**ENV, "BENCH_OUT": tempfile.mkdtemp()})
        _SCRATCH.append(Path(cls.rr.OUT))

    def test_arm_8s_body_is_the_one_the_runner_sends(self):
        got = {}

        def cap(body, timeout):
            got["b"] = body
            return {}
        with mock.patch.object(self.rr, "chat_stream", cap):
            self.rr.chat("S", "U", hardcap=False, stream=True)
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        self.assertEqual(Q.body_for(self.rr, "n2t0", msgs), got["b"])

    def test_temperature_one_sends_the_files_defaults_and_the_seed(self):
        b = Q.body_for(self.rr, "n2p", [], seed=44)
        for k, v in {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.05, "seed": 44}.items():
            self.assertEqual(b.get(k), v, k)
        self.assertIs(b["cache_prompt"], False)
        self.assertEqual(Q.body_for(self.rr, "base_s43", [])["seed"], 43)
        self.assertNotIn("top_k", Q.body_for(self.rr, "n2t0", []))

    def test_the_options(self):
        b = Q.body_for(self.rr, "n2", [], n_probs=1, top_k=19, max_tokens=32, cache_prompt=True)
        self.assertEqual((b["n_probs"], b["top_k"], b["max_tokens"], b["cache_prompt"]), (1, 19, 32, True))


class ThePlan(unittest.TestCase):

    def part(self, p):
        return [s for s in PLAN if s["part"] == p]

    def test_the_counts(self):
        c = Q.counts(PLAN)["by_part"]
        self.assertEqual((c["A"]["servers"], c["A"]["requests"]), (3, 13))
        self.assertEqual(c["B"]["servers"], 3 * (5 * 4 + 1) + 10)
        self.assertEqual((c["C"]["servers"], c["C"]["requests"]), (12, 12 * 21))
        self.assertEqual((c["D"]["servers"], c["D"]["requests"]), (15, 45))
        self.assertEqual((c["E"]["servers"], c["E"]["requests"]), (1, 11))
        self.assertEqual((c["F"]["servers"], c["F"]["requests"]), (7, 21))

    def test_part_cs_prompts_are_the_first_two_of_each_kind_in_file_order(self):
        tags = Q.part_c_tags(PS)
        kinds = [p["kind"] for p in PS if p["tag"] in tags]
        self.assertEqual(len(tags), 20)
        self.assertEqual(sorted(set(kinds)), sorted({p["kind"] for p in PS}))
        self.assertTrue(all(kinds.count(k) == 2 for k in kinds))
        order = [t for t in TAGS if t in tags]
        for s in self.part("C"):
            self.assertEqual([r["tag"] for r in s["requests"] if r["role"] == "measured"], order)
        for k in set(kinds):
            first_two = [p["tag"] for p in PS if p["kind"] == k][:2]
            self.assertTrue(all(t in tags for t in first_two))

    def test_part_bs_targets_lie_at_positions_2_to_25(self):
        tg = Q.part_b_targets(PS, TM["pred_n"]["base"])
        self.assertEqual(len(tg), 5)
        for i, j in tg:
            self.assertTrue(1 <= i <= 24 and 1 <= j <= 24)
            self.assertNotIn(j, (i, i - 1))

    def test_the_first_prompt_is_never_a_target(self):
        # the first prompt has no predecessor but the warm-up: made the nearest to the median, it is passed over
        lens = {t: [1000] for t in TAGS}
        lens[TAGS[0]] = [500]
        for t in TAGS[5:30]:
            lens[t] = [500]
        tg = Q.part_b_targets(PS, lens)
        self.assertNotIn(0, [i for i, _ in tg])

    def test_the_known_positives_are_planned(self):
        kp = [r for s in self.part("A") for r in s["requests"] if r["role"] == "param_kp"]
        self.assertEqual([(r.get("top_k"), r["type"]) for r in kp], [(Q.PARAM_KP_TOP_K, "n2")])
        bk = [s for s in self.part("B") if s.get("cond", "").startswith("kp_")]
        self.assertEqual(len(bk), 10)
        self.assertTrue(all(r["n_probs"] == 1 and Q.TYPES[r["type"]][2] == "t1" and r["type"] == "n2"
                            for s in bk for r in s["requests"] if r["role"] == "measured"))
        self.assertEqual([s["seed"] for s in self.part("D") if s.get("kp")], [43])
        self.assertTrue(all(s["trace"] for s in self.part("A") + self.part("F")))
        self.assertFalse(any(s["trace"] for p in "BCDE" for s in self.part(p)))
        kn = [s for s in self.part("F") if s.get("kn")]
        self.assertEqual([s["variant"] for s in kn], ["ctx32k"])

    def test_the_dry_run_prints_the_plan_and_its_time(self):
        p = subprocess.run([sys.executable, "bench/q_probe.py", "plan"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(f"requests {Q.counts(PLAN)['requests']}", p.stdout)
        self.assertIn("estimated GPU time:", p.stdout)


class TheStatistics(unittest.TestCase):

    def test_the_chi2_quantiles(self):
        self.assertAlmostEqual(Q.chi2_ppf(0.05, 19), 10.117, places=2)
        self.assertAlmostEqual(Q.chi2_ppf(0.95, 19), 30.144, places=2)

    def test_the_upper_limit_uses_the_lower_quantile(self):
        try:
            one, small = Q.sigma2_ucl(1.0, 19), Q.sigma2_ucl(0.01, 19)
        except AssertionError as e:     # the function's own check of its limit: this test's failure, not an error
            self.fail(f"the upper limit refused itself: {e}")
        self.assertAlmostEqual(one, 1.878, places=2)
        self.assertGreater(small, 0.01)

    def test_the_t_quantile(self):
        self.assertAlmostEqual(Q.t_ppf(0.995, 19), 2.861, places=2)
        self.assertAlmostEqual(Q.t_ppf(0.975, 19), 2.093, places=2)

    def test_the_within_seed_variance_is_between_prompts_under_one_seed(self):
        d = {42: [0.0, 0.2, 0.4], 43: [0.1, 0.1, 0.1]}
        self.assertAlmostEqual(Q.within_seed_var(d), (0.04 + 0.0) / 2)
        self.assertAlmostEqual(Q.between_seed_var(d), (0.005 + 0.005 + 0.045) / 3)

    def test_the_bootstrap_limit_is_fixed_and_above_the_estimate(self):
        d = {42: [0.01 * i for i in range(20)], 43: [0.02 * (i % 5) for i in range(20)]}
        a, b = Q.boot_ucl(d), Q.boot_ucl(d)
        self.assertEqual(a, b)
        self.assertGreater(a, Q.within_seed_var(d))

    def test_the_interval_is_closed(self):
        self.assertTrue(Q.contains_one(1.0, 1.2))
        self.assertTrue(Q.contains_one(0.9, 1.0))
        self.assertFalse(Q.contains_one(1.0000001, 1.2))

    def test_the_aa_level(self):
        self.assertEqual(Q.AA_LEVEL, 0.99)
        d = [0.01, -0.01, 0.02, -0.02, 0.0] * 4
        r, lo, hi = Q.aa_interval(d)
        se = Q.statistics.stdev(d) / math.sqrt(20)
        self.assertAlmostEqual(math.log(hi), Q.t_ppf(0.995, 19) * se, places=6)


class TheLogParser(unittest.TestCase):
    LOG = ("slot launch_slot_: id  0 | task 1 | sampler params: \n\trepeat_last_n = 64\n"
           "\ttop_k = 20, top_p = 0.950, min_p = 0.050, xtc_probability = 0.000, temp = 1.000\n"
           "slot update_slots: id  0 | task 1 | accepted  1/ 2 draft tokens\n"
           "slot update_slots: id  0 | task 1 | accepted  0/ 2 draft tokens (restore checkpoint)\n"
           "slot update_slots: id  0 | task 1 | accepted  2/ 2 draft tokens\n"
           "slot update_slots: id  0 | task 1 | created context checkpoint 1 of 32\n"
           "slot launch_slot_: id  0 | task 2 | sampler params: \n"
           "\ttop_k = 20, top_p = 0.950, min_p = 0.050, xtc_probability = 0.000, temp = 1.000\n"
           "slot update_slots: id  0 | task 2 | restored context checkpoint (pos_min = 0, pos_max = 9)\n"
           "slot update_slots: id  0 | task 2 | erasing old context checkpoint (pos_min = 0)\n"
           "slot update_slots: id  0 | task 2 | superseding context checkpoint at n_tokens = 9\n"
           "slot update_slots: id  0 | task 2 | erased invalidated context checkpoint (pos_min = 0)\n")

    def test_the_synthetic_lines_are_counted(self):
        f = Q.log_facts("srv load_model: context checkpoints enabled, max = 32\n" + self.LOG)
        self.assertEqual((f["accepted_lines"], f["restore_lines"]), (2, 1))
        self.assertEqual(f["sampler_params"], [{"top_k": 20, "top_p": 0.95, "min_p": 0.05, "temp": 1.0}] * 2)
        z = dict.fromkeys(("enabled", "created", "erasing", "superseding", "restored"), 0)
        self.assertEqual(f["checkpoints"], [{**z, "enabled": 1}, {**z, "created": 1},
                                            {**z, "restored": 1, "erasing": 2, "superseding": 1}])

    def test_the_parameter_check_both_ways(self):
        logged = {"top_k": 20, "top_p": 0.95, "min_p": 0.05, "temp": 1.0}
        b = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.05}
        self.assertEqual(Q.param_mismatch(b, logged), [])
        self.assertTrue(Q.param_mismatch({**b, "top_k": 19}, logged))
        self.assertTrue(Q.param_mismatch({**b, "min_p": 0.1}, logged))
        self.assertTrue(Q.param_mismatch(b, None))
        self.assertEqual(Q.param_mismatch({"temperature": 0.0}, {**logged, "temp": 0.0}), [])


class Fake:
    """The probe's executor on tests/fake_q_server.py, a server binary of its own."""

    def __init__(self):
        self.t = Path(tempfile.mkdtemp(prefix="qprobe-"))
        _SCRATCH.append(self.t)
        self.conf = self.t / "conf.json"
        self.conf.write_text("{}")
        binary = self.t / "llama-server"
        binary.write_text(f"#!{sys.executable} -I\nimport os, sys\n"
                          f"os.execv(sys.executable, [sys.executable, '-I', {str(ROOT / 'tests' / 'fake_q_server.py')!r}, "
                          f"'--conf', {str(self.conf)!r}, *sys.argv[1:]])\n")
        binary.chmod(0o755)
        model = self.t / "model.gguf"
        model.write_text("")
        self.env = {**ENV, "LLAMA_SERVER_BIN": str(binary), "BENCH_ALT_SERVER_BIN": str(binary),
                    "MODEL_TARGET": str(model), "BENCH_ALT_MODEL": str(model), "BENCH_PORT": str(free_port()),
                    "BENCH_OUT": str(self.t / "rr_out")}
        self.rr = Q.load_runner(self.env)
        self.rr.gpu_mem_used_mib = lambda: None
        self.launch = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], **self.env}

    def run(self, ids, conf=None, doc=None):
        self.conf.write_text(json.dumps(conf or {}))
        pl = [s for s in PLAN if s["id"] in ids]
        self.assertion = len(pl) == len(ids)
        out = Path(tempfile.mkdtemp(dir=self.t))
        rows, servers = Q.execute(pl, self.rr, self.launch, out, {p["tag"]: p for p in PS}, doc, timeout=30)
        return rows, servers


_FAKE: Fake | None = None


def fake() -> Fake:
    global _FAKE
    if _FAKE is None:
        _FAKE = Fake()
    return _FAKE


A_IDS = ["A-n2", "A-n3p", "A-base"]
D_IDS = ["D-n2p-a", "D-n2p-b", "D-n2p-s43", "D-base-a", "D-base-b"]


class PartA(unittest.TestCase):

    def test_clean_both_ways(self):
        rows, sv = fake().run(A_IDS)
        a = Q.check_a(rows, sv)
        self.assertTrue(a["ok"], a)
        self.assertEqual(a["reading_restore_lines"], {"A-n2": 0, "A-n3p": 0})

    def test_a_dead_detector_is_seen(self):
        rows, sv = fake().run(A_IDS, {"trace_dead": True})
        self.assertFalse(Q.check_a(rows, sv)["kp_detector_live"])

    def test_lines_on_the_baseline_are_seen(self):
        rows, sv = fake().run(A_IDS, {"trace_on_base": True})
        self.assertFalse(Q.check_a(rows, sv)["kn_baseline_silent"])

    def test_restore_lines_are_read(self):
        rows, sv = fake().run(["A-n2"], {"restore_lines": 2})
        self.assertEqual(Q.check_a(rows, sv)["reading_restore_lines"]["A-n2"], 2 * 5)

    def test_a_server_that_logs_other_parameters_is_seen(self):
        rows, sv = fake().run(["A-n2"], {"params_lie": True})
        self.assertFalse(Q.check_a(rows, sv)["kn_params_match"])

    def test_a_check_blind_to_top_k_is_seen(self):
        rows, sv = fake().run(["A-n2"], {"params_fixed": True})
        self.assertFalse(Q.check_a(rows, sv)["kp_param_caught"])

    def test_the_trace_variable_reaches_the_traced_servers_alone(self):
        rows, sv = fake().run(["A-base", "D-base-a"])
        env = {s["id"]: s["server_env"] for s in sv}
        self.assertEqual(env["A-base"].get(Q.TRACE_ENV), "1")
        self.assertNotIn(Q.TRACE_ENV, env["D-base-a"])


class PartB(unittest.TestCase):

    def ids(self, typ="n2p"):
        i, _ = Q.part_b_targets(PS, TM["pred_n"]["base"])[0]
        ti = TAGS[i]
        return [f"B1-{typ}-{ti}", f"B2a-{typ}-{ti}", f"B2b-{typ}-{ti}", f"B3-{typ}-{ti}",
                f"BK-cold-{ti}", f"BK-warm-{ti}"], ti

    def test_clean(self):
        ids, ti = self.ids()
        rows, sv = fake().run(ids, {"cold_effect": True})
        b = Q.check_b(rows, sv)
        self.assertTrue(b["kn_ok"], b)
        self.assertTrue(b["kp_ok"], b)
        self.assertIs(b["readings"][f"n2p/{ti}"]["different_predecessor_equals_same"], True)

    def test_without_a_cold_effect_the_known_positive_fails(self):
        ids, _ = self.ids()
        rows, sv = fake().run(ids, {})
        b = Q.check_b(rows, sv)
        self.assertFalse(b["kp_ok"])
        self.assertFalse(b["informative"])

    def test_a_server_that_does_not_repeat_itself_is_seen(self):
        ids, _ = self.ids()
        rows, sv = fake().run(ids, {"nondeterministic": True})
        self.assertFalse(Q.check_b(rows, sv)["kn_ok"])

    def test_a_predecessor_effect_is_read(self):
        ids, ti = self.ids()
        rows, sv = fake().run(ids, {"pred_effect": ["prob"]})
        self.assertIs(Q.check_b(rows, sv)["readings"][f"n2p/{ti}"]["different_predecessor_equals_same"], False)


class PartC(unittest.TestCase):
    IDS = [f"C-{t}-s{s}" for t in ("base", "n2", "n2p") for s in (42, 43, 44)]

    def test_clean(self):
        rows, sv = fake().run(self.IDS)
        c = Q.check_c(rows)
        self.assertTrue(c["ok"], c["kn_aa"])
        v = c["variance"]["n2/base"]
        self.assertEqual(v["n_prompts"], 20)
        self.assertAlmostEqual(v["ucl_chi2"] / v["within_seed_var"], 19 / Q.chi2_ppf(0.05, 19))
        self.assertIsNone(c["variance"]["n1/base"])

    def test_a_slower_seed_fails_the_aa(self):
        rows, sv = fake().run(["C-base-s42", "C-base-s43"], {"seed43_slow": True})
        self.assertFalse(Q.check_c(rows)["kn_aa"]["holds"])

    def test_a_seed_that_changes_nothing_fails_the_known_positive(self):
        rows, sv = fake().run(self.IDS, {"ignore_seed": True})
        self.assertFalse(Q.check_c(rows)["kp_ok"])


class PartD(unittest.TestCase):

    def test_clean(self):
        rows, sv = fake().run(D_IDS)
        d = Q.check_d(rows, sv)
        self.assertTrue(d["kn_reproducible"]["n2p"] and d["kn_reproducible"]["base"], d)
        self.assertTrue(d["kp_seed_differs"])

    def test_a_server_that_does_not_repeat_itself_is_seen(self):
        rows, sv = fake().run(D_IDS, {"nondeterministic": True})
        self.assertFalse(Q.check_d(rows, sv)["kn_reproducible"]["n2p"])

    def test_a_seed_that_changes_nothing_fails_the_known_positive(self):
        rows, sv = fake().run(D_IDS, {"ignore_seed": True})
        self.assertFalse(Q.check_d(rows, sv)["kp_seed_differs"])


class PartE(unittest.TestCase):
    """Rows made from Phase N's own texts: its depth-2 text passes, its baseline's is caught."""

    def rows(self, texts):
        return [{"server": "E-n2t0", "role": "measured", "tag": t, "error": None,
                 "text_sha256": Q.hashlib.sha256(texts[t].encode()).hexdigest()} for t in TAGS[:10]]

    def test_both_ways(self):
        n2, base = Q.n_texts("n2"), Q.n_texts("base")
        e = Q.check_e(self.rows(n2), n2, base)
        self.assertTrue(e["ok"], e)
        self.assertEqual(len(e["differ_from_n_baseline"]), 10)
        e = Q.check_e(self.rows(base), n2, base)
        self.assertFalse(e["kn_ok"])
        # one text in ten unlike Phase N's is a failure, however many agree
        mixed = self.rows(n2)
        mixed[3] = self.rows(base)[3]
        e = Q.check_e(mixed, n2, base)
        self.assertEqual(len(e["equal_to_n"]), 9)
        self.assertFalse(e["kn_ok"])
        # a prompt missing is not judged as a pass
        e = Q.check_e(self.rows(n2)[:9], n2, base)
        self.assertFalse(e["kn_ok"])


class PartF(unittest.TestCase):
    IDS = ["F1-base", "F-kn-base"]
    DOC = {"system": "You are a helpful assistant.", "question": "What did the cabman say?",
           "user": "Below is an excerpt. " + "word " * 200 + "\n\nWhat did the cabman say?"}

    def test_clean(self):
        rows, sv = fake().run(self.IDS, doc=self.DOC)
        f = Q.check_f(rows, sv)
        self.assertTrue(f["kn_no_reuse"], f)
        self.assertEqual(f["reading_layout1"], "reuse seen")

    def test_reuse_without_the_cache_is_seen(self):
        rows, sv = fake().run(self.IDS, {"cache_leak": True}, doc=self.DOC)
        self.assertFalse(Q.check_f(rows, sv)["kn_no_reuse"])

    def test_tokens_reused_without_the_cache_are_seen(self):
        rows, sv = fake().run(self.IDS, {"tokens_leak": True}, doc=self.DOC)
        f = Q.check_f(rows, sv)
        self.assertEqual(f["readings"]["F-kn-base"]["requests"][-1]["checkpoints"]["restored"], 0)
        self.assertFalse(f["kn_no_reuse"])

    def test_a_restored_checkpoint_without_the_cache_is_seen(self):
        rows, sv = fake().run(self.IDS, {"restored_leak": True}, doc=self.DOC)
        f = Q.check_f(rows, sv)
        self.assertEqual([q["cache_n"] for q in f["readings"]["F-kn-base"]["requests"]], [0, 0, 0])
        self.assertFalse(f["kn_no_reuse"])

    def test_misaligned_segments_are_not_read(self):
        rows, sv = fake().run(self.IDS, doc=self.DOC)
        for s in sv:
            s["log"]["segments_aligned"] = False
        f = Q.check_f(rows, sv)
        self.assertFalse(f["kn_no_reuse"])
        self.assertEqual(f["reading_layout1"], "no reuse seen; the detector is not shown live")
        self.assertIn("cache_n", f["layout1"][0])

    def test_the_layouts(self):
        m2 = Q.f_messages(self.DOC, "__f2b__")
        self.assertEqual([m["role"] for m in m2], ["system", "user", "assistant", "user"])
        self.assertEqual(m2[-1]["content"], Q.F_SECOND_QUESTION)
        self.assertNotIn("cabman", m2[1]["content"][-30:])
        self.assertTrue(Q.f_messages(self.DOC, "__f3a__")[-1]["content"].endswith("What did the cabman say?"))


class TheStop(unittest.TestCase):
    """A server is stopped through the pidfd of this process's own child, and nothing else is."""

    class RR:
        PORT, GPU, GRAPH_ENV_NAMES = 1, "0", ()

        @staticmethod
        def port_is_free(_):
            return True

    def test_only_the_child_stops(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        env = {"PATH": os.environ["PATH"], Q.TRACE_ENV: "1"}
        a = Q.Server(self.RR, ["sh", "-c", "echo T=${LLAMA_TRACE-unset}; exec sleep 30"], d / "a.log", env, False)
        b = Q.Server(self.RR, ["sh", "-c", "echo T=${LLAMA_TRACE-unset}; exec sleep 30"], d / "b.log", env, True)
        try:
            time.sleep(0.3)
            r = a.stop()
            self.assertEqual(r["signal"], "SIGTERM")
            self.assertIsNotNone(a.proc.poll())
            self.assertIsNone(b.proc.poll())
        finally:
            b.stop()
        self.assertEqual((d / "a.log").read_text().strip(), "T=unset")
        self.assertEqual((d / "b.log").read_text().strip(), "T=1")


class TheGates(unittest.TestCase):

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        _SCRATCH.append(self.d)
        self.p = mock.patch.object(Q, "PROBE_DIR", self.d)
        self.p.start()
        self.addCleanup(self.p.stop)

    def write(self, text):
        Q.preflight_path("abc").write_text(text)

    def test_the_preflight(self):
        with self.assertRaises(Q.Refused):
            Q.check_preflight("abc")
        self.write("commit abd\nmode serial\nexit 0\nOK\n")
        with self.assertRaises(Q.Refused):
            Q.check_preflight("abc")
        self.write("commit abc\nmode parallel\nexit 0\nOK\n")
        with self.assertRaises(Q.Refused):
            Q.check_preflight("abc")
        self.write("commit abc\nmode serial\nexit 1\nFAILED (failures=1)\n")
        with self.assertRaises(Q.Refused):
            Q.check_preflight("abc")
        self.write("commit abc\nmode serial\nexit 0\nRan 9 tests in 1s\nOK (skipped=2)\n")
        self.assertEqual(Q.check_preflight("abc").name, "preflight_abc.txt")

    def test_the_locks(self):
        locks = (self.d / "a.lock", self.d / "b.lock")
        (self.d / "b.lock").write_text("pid=1")
        with self.assertRaises(Q.Refused):
            Q.take_locks(locks)
        self.assertFalse((self.d / "a.lock").exists())

    def test_a_loud_host_refuses_before_anything(self):
        calls = []

        def run(cmd, timeout=60):
            calls.append(cmd)
            if cmd[:2] == ["git", "rev-parse"]:
                return 0, "abc\n"
            if cmd[:2] == ["git", "status"]:
                return 0, ""
            if "bench/quiet_host.py" in cmd:
                return 1, "sleep 1 (pid 9)"
            return 0, ""
        self.write("commit abc\nmode serial\nexit 0\nOK\n")
        with self.assertRaisesRegex(Q.Refused, "not quiet"):
            Q.gates(ENV, TheStop.RR, run)
        self.assertFalse(any("nvidia" in " ".join(c) or "m_models" in " ".join(c) for c in calls))

    def test_modified_tracked_files_refuse(self):
        def run(cmd, timeout=60):
            return (0, "abc\n") if cmd[:2] == ["git", "rev-parse"] else (0, " M bench/q_probe.py")
        with self.assertRaises(Q.Refused):
            Q.gates(ENV, TheStop.RR, run)


class Card:
    """nvidia-settings, nvidia-smi and bench/gpu_state.sh as the clocks see them."""

    def __init__(self, booted=True, restore_fails=False, state_ok=True, set_fails=False, fail_zeroed_from=None,
                 on_restore=None):
        self.core, self.mem = (100, 800) if booted else (0, 0)
        self.restore_fails, self.state_ok, self.set_fails = restore_fails, state_ok, set_fails
        self.fail_zeroed_from, self.zeroed_reads, self.on_restore = fail_zeroed_from, 0, on_restore
        self.calls: list[list[str]] = []

    def __call__(self, cmd, timeout=60, stdout_only=False):
        self.calls.append(cmd)
        if self.on_restore is not None and "nvidia-settings" in cmd and "-a" in cmd and not cmd[cmd.index("-a") + 1].endswith("=0"):
            self.on_restore()
        if cmd[:2] == ["bash", "bench/gpu_state.sh"] and cmd[2] == "--expect-zeroed":
            self.zeroed_reads += 1
            if self.fail_zeroed_from is not None and self.zeroed_reads >= self.fail_zeroed_from:
                return 1, "not as expected: power_limit_w=450 (want 420)"
        if self.set_fails and "nvidia-settings" in cmd and "-a" in cmd:
            return 1, "failed"
        if "nvidia-settings" in cmd and "-q" in cmd:
            return 0, f"{self.core}\n{self.mem}\n"
        if "nvidia-settings" in cmd and "-a" in cmd:
            core = int(cmd[cmd.index("-a") + 1].split("=")[1])
            if self.restore_fails and core != 0:
                return 1, "failed"
            self.core, self.mem = core, int(cmd[cmd.index("-a", cmd.index("-a") + 1) + 1].split("=")[1])
            return 0, ""
        if cmd[0] == "nvidia-smi":
            return 0, "2130, 9751\n"
        if cmd[:2] == ["bash", "bench/gpu_state.sh"]:
            if cmd[2] == "--expect":
                return (0, "ok") if (self.core, self.mem) == (100, 800) and self.state_ok else (1, "not as expected")
            return (0, "ok") if (self.core, self.mem) == (0, 0) and cmd[3] == "2130,9751" else (1, "not as expected")
        return 0, ""


class TheClocks(unittest.TestCase):

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        _SCRATCH.append(self.d)

    def test_zeroed_then_restored(self):
        card = Card()
        c = Q.Clocks(self.d, card)
        self.assertEqual(c.zero(), "2130,9751")
        self.assertEqual((card.core, card.mem), (0, 0))
        self.assertIn(["bash", "bench/gpu_state.sh", "--expect-zeroed", "2130,9751", "--limit", "420"], card.calls)
        with mock.patch.object(Q.time, "sleep", lambda s: None):
            self.assertTrue(c.restore())
        self.assertEqual((card.core, card.mem), (100, 800))
        self.assertFalse((self.d / "OFFSETS_NOT_RESTORED").exists())

    def test_a_card_not_as_booted_refuses_and_nothing_is_set(self):
        card = Card(booted=False)
        c = Q.Clocks(self.d, card)
        with self.assertRaises(Q.Refused):
            c.zero()
        self.assertFalse(any("-a" in x for x in card.calls))
        self.assertTrue(c.restore())

    def test_a_card_as_booted_but_at_another_limit_refuses_and_nothing_is_set(self):
        card = Card(state_ok=False)
        with self.assertRaisesRegex(Q.Refused, "gpu_state.sh --expect --limit 420"):
            Q.Clocks(self.d, card).zero()
        self.assertFalse(any("-a" in x for x in card.calls))

    def test_a_failed_restore_leaves_its_mark(self):
        card = Card(restore_fails=True)
        c = Q.Clocks(self.d, card)
        c.zero()
        with mock.patch.object(Q.time, "sleep", lambda s: None):
            self.assertFalse(c.restore())
        self.assertTrue((self.d / "OFFSETS_NOT_RESTORED").exists())


class TheRunPath(unittest.TestCase):
    """bench/q_probe.py's whole `run` on the fake server, with the gates and the card stood in:
    the end of a complete run, a refusal, an exception, signals at each step of the cleanup, a
    crash, a hang and a failed read-back."""

    IDS = ["A-base", "D-base-a"]

    def setUp(self):
        self.k = fake()
        self.d = Path(tempfile.mkdtemp(dir=self.k.t))
        self.locks = [self.d / "x.lock", self.d / "y.lock"]
        self.card = Card()
        self.p = mock.patch.object(Q, "STOP_TIMEOUT", 2.0)
        self.p.start()
        self.addCleanup(self.p.stop)

    def gate(self, env, rr, run):
        return {"git": {"head": "f" * 40, "tracked_changes": ""}}

    def run_probe(self, ids=None, conf=None, hooks=None, gate=None, timeout="20"):
        self.k.conf.write_text(json.dumps(conf or {}))
        args = argparse.Namespace(parts="ABCDEF", g_build=None, timeout=timeout)

        def patch(rr):
            rr.gpu_mem_used_mib = lambda: None
        code = Q.run_probe(args, env=self.k.env, gate=gate or self.gate,
                           make_clocks=lambda out, run: Q.Clocks(out, self.card), locks=self.locks,
                           pin=lambda: [8, 9, 10], run=self.card, probe_dir=self.d, ids=ids or self.IDS,
                           hooks=hooks, tm=TM, runner_patch=patch)
        outs = sorted(self.d.glob("qprobe_*"))
        return code, (outs[-1] if outs else None)

    def common_end(self, out):
        self.assertEqual((self.card.core, self.card.mem), (100, 800), "the offsets are back")
        self.assertFalse(any(x.exists() for x in self.locks), "the locks are released")
        self.assertEqual(list(self.d.glob(".pre_*")), [])

    def stopped(self, out) -> str:
        self.assertTrue((out / "STOPPED.txt").exists(), "STOPPED.txt is written")
        return (out / "STOPPED.txt").read_text()

    def lines(self, out, name):
        return [json.loads(x) for x in (out / name).read_text().splitlines() if x.strip()]

    def test_a_complete_run(self):
        code, out = self.run_probe()
        self.assertEqual(code, 0)
        self.common_end(out)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertFalse((out / "STOPPED.txt").exists())
        self.assertEqual(len(self.lines(out, "requests.jsonl")), 4 + 3)
        self.assertEqual([s["id"] for s in self.lines(out, "servers.jsonl")], self.IDS)
        m = json.loads((out / "manifest.json").read_text())
        self.assertEqual(m["client_cpus"], [8, 9, 10])
        s = json.loads((out / "summary.json").read_text())
        self.assertEqual(s["records"]["requests.jsonl"], Q.sha256_file(out / "requests.jsonl"))
        self.assertEqual(Q.main(["summarize", str(out)]), 0)

    def test_a_refusal_leaves_nothing_and_sets_nothing(self):
        def refuse(env, rr, run):
            raise Q.Refused("the host is not quiet")
        code, out = self.run_probe(gate=refuse)
        self.assertEqual(code, 2)
        self.assertIsNone(out)
        self.common_end(out)
        self.assertFalse(any("-a" in c for c in self.card.calls))

    def test_a_failed_final_read_stops_with_the_records_kept(self):
        self.card.fail_zeroed_from = 2
        code, out = self.run_probe()
        self.assertEqual(code, 1)
        self.common_end(out)
        self.assertFalse((out / "RUN_COMPLETE").exists())
        self.assertIn("refused", self.stopped(out))
        self.assertEqual(len(self.lines(out, "requests.jsonl")), 7)
        self.assertEqual(Q.main(["summarize", str(out)]), 2)

    def test_a_port_in_use_stops_the_run(self):
        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", int(self.k.env["BENCH_PORT"])))
        sock.listen()
        try:
            code, out = self.run_probe()
        finally:
            sock.close()
        self.assertEqual(code, 1)
        self.common_end(out)
        self.assertIn("listener", self.stopped(out))
        self.assertEqual(self.lines(out, "servers.jsonl"), [])

    def test_a_signal_during_a_request(self):
        def hook(spec, k):
            if spec["id"] == "D-base-a" and k == 1:
                os.kill(os.getpid(), signal.SIGINT)
        code, out = self.run_probe(hooks={"request": hook})
        self.assertEqual(code, 130)
        self.common_end(out)
        self.assertIn("KeyboardInterrupt", self.stopped(out))
        sv = self.lines(out, "servers.jsonl")
        self.assertEqual([s["id"] for s in sv], self.IDS)
        self.assertIn("aborted", sv[1])
        self.assertEqual(len(self.lines(out, "requests.jsonl")), 4 + 1)

    def test_a_signal_during_a_stop_still_kills_a_server_that_ignores_term(self):
        pids = []

        def hook():
            os.kill(os.getpid(), signal.SIGINT)
        code, out = self.run_probe(ids=["A-base"], conf={"ignore_term": True}, hooks={"stop": hook})
        self.assertEqual(code, 130)
        self.common_end(out)
        sv = self.lines(out, "servers.jsonl")
        pids = [s["pid"] for s in sv]
        self.assertEqual(sv[0].get("stop", {}).get("signal"), "SIGKILL")
        for p in pids:
            self.assertFalse(Path(f"/proc/{p}").exists() and "Z" not in Path(f"/proc/{p}/stat").read_text().split()[2])

    def test_a_signal_during_the_restore_waits_for_it(self):
        self.card.on_restore = lambda: os.kill(os.getpid(), signal.SIGINT)
        code, out = self.run_probe(ids=["A-base"])
        self.common_end(out)
        # the cleanup ran once, whole: one restore, not one cut off and one more
        restores = [c for c in self.card.calls if "nvidia-settings" in c and "-a" in c and f"{Q.NVS_CORE}={Q.BOOT_CORE}" in c]
        self.assertEqual(len(restores), 1)
        self.assertFalse((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertEqual(code, 0)

    def test_a_crash_is_decided_and_the_card_checked_before_the_next_server(self):
        tag = TAGS[1]
        code, out = self.run_probe(ids=["A-base", "D-base-a"], conf={"die_on": PS[1]["user"][:40]})
        self.assertEqual(code, 0)
        sv = self.lines(out, "servers.jsonl")
        self.assertTrue(sv[0]["crashed"])
        self.assertEqual(sv[0]["stopped_at"], 2)
        self.assertTrue((out / "gpu_state_after_A-base.txt").exists())
        self.assertEqual(json.loads((out / "summary.json").read_text())["crashes"], ["A-base", "D-base-a"])
        del tag

    def test_a_card_not_as_zeroed_after_a_crash_stops_the_run(self):
        self.card.fail_zeroed_from = 2
        code, out = self.run_probe(ids=["A-base", "D-base-a"], conf={"die_on": PS[1]["user"][:40]})
        self.assertEqual(code, 1)
        self.common_end(out)
        self.assertEqual([s["id"] for s in self.lines(out, "servers.jsonl")], ["A-base"])

    def test_a_hang_is_not_a_crash(self):
        code, out = self.run_probe(ids=["A-base"], conf={"hang_on": PS[1]["user"][:40]}, timeout="2")
        self.assertEqual(code, 0)
        sv = self.lines(out, "servers.jsonl")
        self.assertFalse(sv[0]["crashed"])
        self.assertIn("hang", self.lines(out, "requests.jsonl")[-1]["error"])

    def test_a_failed_read_back(self):
        self.card.restore_fails = True
        with mock.patch.object(Q.time, "sleep", lambda s: None):
            code, out = self.run_probe(ids=["A-base"])
        self.assertEqual(code, 3)
        self.assertTrue((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertFalse((out / "RUN_COMPLETE").exists())
        self.assertIn("not restored", self.stopped(out))
        self.assertFalse(any(x.exists() for x in self.locks))


    def test_a_signal_before_the_cleanups_mask_still_cleans_up(self):
        code, out = self.run_probe(ids=["A-base"], hooks={"before_cleanup": lambda: os.kill(os.getpid(), signal.SIGINT)})
        self.common_end(out)
        self.assertTrue((out / "RUN_COMPLETE").exists() or (out / "STOPPED.txt").exists())
        self.assertTrue((out / "offsets.txt").exists())

    def test_a_signal_during_a_servers_last_steps_keeps_its_line(self):
        def settle(rr):
            def f(mem0):
                os.kill(os.getpid(), signal.SIGINT)
                return {"settled": None}
            return f
        with mock.patch.object(Q, "settle_mem", settle):
            code, out = self.run_probe()
        self.assertEqual(code, 130)
        self.common_end(out)
        self.assertEqual([s["id"] for s in self.lines(out, "servers.jsonl")], ["A-base"])

    def test_sigpipe_keeps_pythons_disposition(self):
        before = signal.getsignal(signal.SIGPIPE)
        seen = []
        code, out = self.run_probe(ids=["A-base"], hooks={"request": lambda spec, k: seen.append(
            signal.getsignal(signal.SIGPIPE))})
        self.assertEqual(code, 0)
        self.assertTrue(seen and all(x == before for x in seen))

    def test_a_signal_during_the_spawn_leaves_no_server_behind(self):
        pids = []

        def hook(proc):
            pids.append(proc.pid)
            os.kill(os.getpid(), signal.SIGINT)
        code, out = self.run_probe(ids=["A-base"], hooks={"spawn": hook})
        self.assertEqual(code, 130)
        self.common_end(out)
        self.assertEqual(len(pids), 1)
        self.assertFalse(Path(f"/proc/{pids[0]}").exists(), "the server started at the signal is gone")

    def test_an_unwritable_marker_is_named_in_the_exit_code(self):
        out = self.d / "qprobe_unwritable"
        out.mkdir()
        (out / "STOPPED.txt").mkdir()
        state = {"live": None, "armed": True, "taken": [], "reason": "RuntimeError: x"}
        code = Q.cleanup(state, Q.Clocks(out, self.card), out, self.d / ".pre_y", self.card, time.time(), TM)
        self.assertEqual(code, 4)
        self.assertTrue((out / "kernel.log").exists())

    def test_a_server_that_cannot_be_stopped_keeps_the_locks(self):
        class Stuck:
            class proc:
                pid = 4242

            def stop(self):
                raise subprocess.TimeoutExpired("llama-server", 15)
        out = self.d / "qprobe_stuck"
        out.mkdir()
        for lk in self.locks:
            lk.write_text("pid=1")
        state = {"live": Stuck(), "armed": True, "taken": list(self.locks), "reason": "KeyboardInterrupt"}
        code = Q.cleanup(state, Q.Clocks(out, self.card), out, self.d / ".pre_x", self.card, time.time(), TM)
        self.assertNotEqual(code, 0)
        self.assertTrue(all(x.exists() for x in self.locks))
        self.assertIn("could not be stopped", self.stopped(out))
        for lk in self.locks:
            lk.unlink()


class TheSignalMask(unittest.TestCase):

    def test_the_first_signal_holds_back_the_rest(self):
        start = signal.pthread_sigmask(signal.SIG_BLOCK, [])
        state = {}
        try:
            with self.assertRaises(KeyboardInterrupt):
                Q.signal_handler(state)(signal.SIGTERM, None)
            held = signal.pthread_sigmask(signal.SIG_BLOCK, [])
            self.assertTrue({signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGPIPE} <= held, held)
            self.assertEqual(state["signal"], "SIGTERM")
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, start)

    def test_a_child_under_the_mask_still_ends_at_its_timeout(self):
        t0 = time.monotonic()
        with Q.masked():
            rc, _ = Q.sh(["sh", "-c", "trap '' TERM INT; exec sleep 30"], timeout=1)
        self.assertEqual(rc, 124)
        self.assertLess(time.monotonic() - t0, 10)

    def test_no_server_starts_under_the_mask(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        with Q.masked():
            with self.assertRaises(RuntimeError):
                Q.Server(TheStop.RR, ["sleep", "30"], d / "x.log", {"PATH": os.environ["PATH"]}, False)

    def test_a_stop_holds_back_a_signal_until_its_kill(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        srv = Q.Server(TheStop.RR, ["sh", "-c", "trap '' TERM; exec sleep 30"], d / "x.log",
                       {"PATH": os.environ["PATH"]}, False)
        time.sleep(0.3)
        srv.hook = lambda: os.kill(os.getpid(), signal.SIGINT)
        try:
            with self.assertRaises(KeyboardInterrupt):
                srv.stop(timeout=1)
            self.assertIsNotNone(srv.proc.poll(), "the server is gone")
            self.assertEqual(srv.result["signal"], "SIGKILL")
        finally:
            if srv.proc.poll() is None:
                srv.proc.kill()
                srv.proc.wait()

    def test_a_server_starts_with_no_signal_held_back(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        # grep itself, not under a shell: dash clears the mask it starts with, which would hide an inherited one
        srv = Q.Server(TheStop.RR, ["grep", "SigBlk", "/proc/self/status"], d / "x.log",
                       {"PATH": os.environ["PATH"]}, False)
        try:
            srv.proc.wait(timeout=10)
        finally:
            srv.stop()
        self.assertEqual((d / "x.log").read_text().split(), ["SigBlk:", "0000000000000000"])

    def test_a_closed_pidfd_is_opened_again_for_a_live_child(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        srv = Q.Server(TheStop.RR, ["sleep", "30"], d / "x.log", {"PATH": os.environ["PATH"]}, False)
        os.close(srv.pidfd)
        srv.pidfd = -1
        try:
            r = srv.stop()
        except OSError as e:
            srv.proc.kill()
            srv.proc.wait()
            self.fail(f"the stop did not open the pidfd again: {e}")
        self.assertEqual(r["signal"], "SIGTERM")
        self.assertIsNotNone(srv.proc.poll())
        self.assertEqual(srv.pidfd, -1)


class ThePin(unittest.TestCase):

    def test_the_client_is_pinned_to_8_to_10(self):
        if (os.cpu_count() or 0) < 11:
            print(f"\nSKIPPED LOUDLY: this host has {os.cpu_count()} cpus, no 8 to 10 to pin to", file=sys.stderr)
            self.skipTest(f"this host has {os.cpu_count()} cpus")
        code = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('q', sys.argv[1]); "
                "q = importlib.util.module_from_spec(s); s.loader.exec_module(q); print(q.pin_client()); "
                "print(open('/proc/self/status').read().split('Cpus_allowed_list:')[1].split()[0])")
        p = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT / "bench" / "q_probe.py")],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.split(), ["[8,", "9,", "10]", "8-10"])

    def test_cpus_that_do_not_exist_refuse(self):
        with self.assertRaises(Q.Refused):
            Q.pin_client((4095,))


class TheLockPaths(unittest.TestCase):

    def test_each_once_where_its_directory_exists(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        (d / "a").mkdir()
        (d / "link").symlink_to(d / "a")
        got = Q.lock_paths((d / "a" / "l.lock", d / "link" / "l.lock", d / "none" / "l.lock", d / "l.lock"))
        self.assertEqual(got, [d / "a" / "l.lock", d / "l.lock"])
        self.assertEqual(len(Q.LOCK_CANDIDATES), 4)


class TheWarmups(unittest.TestCase):

    def test_a_server_with_its_own_seed_warms_up_with_it(self):
        sv = {s["id"]: s for s in PLAN}
        for sid, seed in (("D-n2p-s43", 43), ("C-base-s44", 44), ("C-n2-s43", 43)):
            self.assertEqual(sv[sid]["requests"][0]["role"], "warmup")
            self.assertEqual(sv[sid]["requests"][0].get("seed"), seed, sid)
        self.assertNotIn("seed", sv["A-base"]["requests"][0])


class TheSamplingChecks(unittest.TestCase):

    def server(self, sid, part, temp=1.0):
        return {"id": sid, "part": part, "props": {"default_generation_settings": {"params": {
            "temperature": temp, "top_k": 20, "top_p": 0.95, "min_p": 0.05}}}}

    def test_a_mismatch_or_other_defaults_fail_the_part(self):
        rows = [{"server": "D-x", "part": "D", "index": 0, "param_mismatch": [], "error": None}]
        self.assertTrue(Q.sampling_ok(rows, [self.server("D-x", "D")], "D")["ok"])
        rows[0]["param_mismatch"] = ["top_k 19 for 20"]
        self.assertFalse(Q.sampling_ok(rows, [self.server("D-x", "D")], "D")["ok"])
        rows[0]["param_mismatch"] = []
        self.assertFalse(Q.sampling_ok(rows, [self.server("D-x", "D", temp=0.8)], "D")["ok"])

    def test_part_d_reads_it(self):
        sv = [dict(x, props=self.server(x["id"], "D")["props"]) for x in PLAN if x["part"] == "D"]
        rows = []
        for x in sv:
            for k, r in enumerate(x["requests"]):
                txt = r["tag"] + ("-s43" if x.get("seed") == 43 else "") + x["type"]
                rows.append({"server": x["id"], "part": "D", "index": k, "role": r["role"], "tag": r["tag"],
                             "error": None, "text_sha256": txt, "param_mismatch": []})
        self.assertTrue(Q.check_d(rows, sv)["ok"])
        rows[1]["param_mismatch"] = ["top_k 19 for 20"]
        self.assertFalse(Q.check_d(rows, sv)["ok"])


class ThePartCAlignment(unittest.TestCase):

    def row(self, typ, seed, tag, n=100, ms=1000.0, fin="length"):
        return {"server": f"C-{typ}-s{seed}", "part": "C", "type": typ, "role": "measured", "tag": tag,
                "predicted_n": n, "predicted_ms": ms, "finish_reason": fin, "error": None, "text_sha256": tag,
                "row_problem": None}

    def test_by_prompt_and_by_the_32_token_rule(self):
        rows = []
        for s in (42, 43):
            for t, ms in (("a", 1000.0), ("b", 1100.0), ("c", 900.0)):
                rows += [self.row("base", s, t), self.row("n2", s, t, ms=ms)]
        rows = [r for r in rows if not (r["server"] == "C-n2-s43" and r["tag"] == "c")]
        d = Q.part_c_d(rows, "n2", "base", (42, 43))
        self.assertEqual(d[42], [0.0, math.log(1000 / 1100)])
        for r in rows:
            if r["server"] == "C-base-s42" and r["tag"] == "b":
                r["predicted_n"] = 31
        self.assertIsNone(Q.part_c_d(rows, "n2", "base", (42, 43)))
        self.assertIsNone(Q.rate({"predicted_n": 5, "predicted_ms": 0}))

    def test_a_row_problem_leaves_the_request_out(self):
        rows = [self.row(t, s, g) for t in ("base", "n2") for s in (42,) for g in ("a", "b", "c")]
        self.assertEqual(len(Q.part_c_d(rows, "n2", "base", (42,))[42]), 3)
        rows[0]["row_problem"] = "its stream breaks the registration's rules: x"
        self.assertEqual(len(Q.part_c_d(rows, "n2", "base", (42,))[42]), 2)
        self.assertFalse(Q.counted({k: v for k, v in rows[1].items() if k != "row_problem"}))

    def test_the_row_problem_rule(self):
        ok = {"degrade_lines": 0, "predicted_n": 40, "predicted_ms": 100.0, "streamed": True, "stream_answered": True,
              "stream_problems": [], "final_timings_match": True, "steps_end_at_final": True}
        self.assertIsNone(Q.row_problem(ok))
        for k, v in (("degrade_lines", None), ("degrade_lines", 1), ("streamed", False), ("stream_answered", False),
                     ("stream_problems", ["x"]), ("final_timings_match", False), ("steps_end_at_final", False)):
            self.assertIsNotNone(Q.row_problem({**ok, k: v}), k)

    def test_the_pairs_arms_and_seeds(self):
        self.assertEqual(Q.C_PAIRS["n2/base"], ("n2", "base", (42, 43, 44)))
        self.assertEqual(Q.C_PAIRS["n2p/n2"], ("n2p", "n2", (42, 43, 44)))
        for k in ("n1/n2", "n3/n2", "n3p/n2", "n3p/n3", "n1/base", "n3/base", "n3p/base"):
            a, ref = k.split("/")
            self.assertEqual(Q.C_PAIRS[k], (a, ref, (42,)), k)

    def test_the_summary_holds_families_r_and_d(self):
        self.assertEqual({k for k in Q.C_PAIRS if k.endswith("/n2")}, {"n1/n2", "n3/n2", "n2p/n2", "n3p/n2"})
        self.assertIn("n3p/n3", Q.C_PAIRS)


class TheSetDone(unittest.TestCase):

    def test_a_failed_set_is_still_restored(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        card = Card(set_fails=True)
        c = Q.Clocks(d, card)
        with self.assertRaises(Q.Refused):
            c.zero()
        self.assertTrue(c.set_done)
        card.set_fails = False
        with mock.patch.object(Q.time, "sleep", lambda s: None):
            self.assertTrue(c.restore())
        self.assertIn(f"{Q.NVS_CORE}={Q.BOOT_CORE}", sum(card.calls, []))

    def test_nothing_set_nothing_restored(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        card = Card()
        self.assertTrue(Q.Clocks(d, card).restore())
        self.assertEqual(card.calls, [])

    def test_the_offsets_are_read_from_stdout(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        seen = []

        def run(cmd, timeout=60, stdout_only=False):
            seen.append(stdout_only)
            return 0, "100\n800\n"
        self.assertEqual(Q.Clocks(d, run).offsets_now(), "100 800")
        self.assertEqual(seen, [True])


class TheReadyWait(unittest.TestCase):
    """The probe waits for its own server by the pidfd it holds (bench-descent's `wait_health` reads only a
    server `own_spawn` started): a server that exits before it is healthy ends the wait at once."""

    def test_a_server_that_exits_while_starting_ends_the_wait(self):
        f = Fake()
        binary = Path(f.env["LLAMA_SERVER_BIN"])
        real = binary.read_text()
        binary.write_text("#!/bin/sh\nexit 3\n")
        try:
            with mock.patch.object(Q, "READY_TIMEOUT", 20.0):
                t0 = time.monotonic()
                _, servers = f.run(["A-base"])
                waited = time.monotonic() - t0
        finally:
            binary.write_text(real)
        self.assertIn("exited after", servers[0]["start_error"])
        self.assertLess(waited, 15.0)
        # the same kit with its server: ready, no start error
        _, servers = f.run(["A-base"])
        self.assertNotIn("start_error", servers[0])
        self.assertIsInstance(servers[0]["ready_s"], float)


PROBE_HOLDER = """import importlib.util, os, signal, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("q_probe_holder", sys.argv[1])
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)
class RR:
    PORT, GPU, GRAPH_ENV_NAMES = 1, "0", ()
    @staticmethod
    def port_is_free(_):
        return True
d = Path(sys.argv[2])
bypass = sys.argv[3] == "bypass"
if bypass:
    Q.launcher = lambda owned: []
srv = Q.Server(RR, ["sleep", "300"], d / "srv.log", {"PATH": os.environ["PATH"]}, False,
               owned=None if bypass else d / "owned")
print(srv.proc.pid, flush=True)
signal.pause()
"""


class TheProbeKilled(unittest.TestCase):
    """The probe's servers start as the runner's do (bench/retest_runner.py `own_spawn`): through
    bench/pdeath_exec.py, recorded, so a probe killed by SIGKILL takes its server with it."""

    def ended(self, fd: int, timeout: float) -> bool:
        p = select.poll()
        p.register(fd, select.POLLIN)
        return bool(p.poll(int(timeout * 1000)))

    def start(self, d: Path, mode: str):
        script = d / "holder.py"
        script.write_text(PROBE_HOLDER)
        p = subprocess.Popen([sys.executable, str(script), str(ROOT / "bench" / "q_probe.py"), str(d), mode],
                             stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (p.kill(), p.wait()))
        probe_fd = os.pidfd_open(p.pid)
        self.addCleanup(os.close, probe_fd)
        ready, _, _ = select.select([p.stdout], [], [], 60)
        self.assertTrue(ready, "the probe started no server")
        line = p.stdout.readline().strip()
        self.assertTrue(line.isdigit(), f"the probe printed {line!r}, not its server's pid")
        server_fd = os.pidfd_open(int(line))
        self.addCleanup(os.close, server_fd)
        self.addCleanup(lambda: signal.pidfd_send_signal(server_fd, signal.SIGKILL)
                        if not self.ended(server_fd, 0) else None)
        return int(line), probe_fd, server_fd

    def test_a_probe_killed_takes_its_server_with_it(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        # bypassed: the server outlives its killed probe (the counterexample)
        _, probe_fd, server_fd = self.start(d, "bypass")
        signal.pidfd_send_signal(probe_fd, signal.SIGKILL)
        self.assertTrue(self.ended(probe_fd, 10))
        self.assertFalse(self.ended(server_fd, 1.0), "the server died without the wrapper")
        # through the wrapper: recorded before the probe went on, and dead within a second of the probe
        pid, probe_fd, server_fd = self.start(d, "wrapped")
        rec = (d / "owned").read_text().split()
        self.assertEqual((rec[0], rec[2]), (str(pid), "server"))
        self.assertFalse(self.ended(server_fd, 0.2))
        signal.pidfd_send_signal(probe_fd, signal.SIGKILL)
        self.assertTrue(self.ended(probe_fd, 10))
        self.assertTrue(self.ended(server_fd, 1.0), "the server outlived its probe by more than a second")

    def test_a_server_that_never_records_itself_is_refused_and_killed(self):
        d = Path(tempfile.mkdtemp())
        _SCRATCH.append(d)
        real = Q.launcher
        with mock.patch.object(Q, "launcher", lambda owned: real(None)), mock.patch.object(Q, "RECORD_WAIT_S", 1.0):
            with self.assertRaisesRegex(RuntimeError, "did not record itself"):
                Q.Server(TheStop.RR, ["sleep", "300"], d / "x.log", {"PATH": os.environ["PATH"]}, False,
                         owned=d / "owned")
        # recorded: no refusal
        srv = Q.Server(TheStop.RR, ["sleep", "300"], d / "y.log", {"PATH": os.environ["PATH"]}, False,
                       owned=d / "owned")
        self.assertEqual(srv.stop()["signal"], "SIGTERM")


class TheSeed(unittest.TestCase):
    """The candidate seed of the square is used by no earlier phase or draft: Phase Q's own
    planning script, analysis/q_predictions.py, is the one file of these that names it, once, as its SEED."""

    def test_20261230_is_unused(self):
        for p in ["PREREGISTRATION.md", *map(str, (ROOT / "registration_drafts").glob("*")),
                  *map(str, (ROOT / "analysis").glob("*_predictions.py"))]:
            # a run directory's name carries its date and time, as Phase T's load pilot tload_20261230_214912: no seed
            text = re.sub(r"[a-z]+\d*_\d{8}_\d{6}", "", (ROOT / p).read_text(encoding="utf-8", errors="replace"))
            if Path(p).name == "q_predictions.py":
                self.assertEqual(re.findall(r"20261230", text), ["20261230"], p)
                self.assertIn("\nSEED = 20261230\n", text, p)
                continue
            if p == "PREREGISTRATION.md" and "\n## Phase Q: " in text:
                # Phase Q's section registers it: the script's part names it once, and its dated notes may
                before, _, after = text.partition("\n## Phase Q: ")
                own = after.split("\n## ")[0]
                self.assertEqual(own.split("\n### ")[0].count("20261230"), 1, p)
                text = before + after[len(own):]
            self.assertNotIn("20261230", text, p)


if __name__ == "__main__":
    unittest.main()
