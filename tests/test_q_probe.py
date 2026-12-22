"""bench/q_probe.py: Phase Q's probes (~/qwen4-design/phase_q_memo.md, section 3). Each part's
known positive and known negative both ways on tests/fake_q_server.py, the launch path held
to Phase P's recorded argv, the statistics, the gates and the plan. No GPU."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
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
        self.assertAlmostEqual(Q.sigma2_ucl(1.0, 19), 1.878, places=2)
        self.assertGreater(Q.sigma2_ucl(0.01, 19), 0.01)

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
           "slot update_slots: id  0 | task 1 | created context checkpoint 1 of 32\n")

    def test_the_synthetic_lines_are_counted(self):
        f = Q.log_facts(self.LOG)
        self.assertEqual((f["accepted_lines"], f["restore_lines"], f["checkpoint_lines"]), (2, 1, 1))
        self.assertEqual(f["sampler_params"], [{"top_k": 20, "top_p": 0.95, "min_p": 0.05, "temp": 1.0}])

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

    def __init__(self, booted=True, restore_fails=False, state_ok=True):
        self.core, self.mem = (100, 800) if booted else (0, 0)
        self.restore_fails, self.state_ok = restore_fails, state_ok
        self.calls: list[list[str]] = []

    def __call__(self, cmd, timeout=60):
        self.calls.append(cmd)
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


class TheSeed(unittest.TestCase):
    """The candidate seed of the square (memo, section 4) is used by no earlier phase or draft."""

    def test_20261230_is_unused(self):
        for p in ["PREREGISTRATION.md", *map(str, (ROOT / "registration_drafts").glob("*")),
                  *map(str, (ROOT / "analysis").glob("*_predictions.py"))]:
            self.assertNotIn("20261230", (ROOT / p).read_text(encoding="utf-8", errors="replace"), p)


if __name__ == "__main__":
    unittest.main()
