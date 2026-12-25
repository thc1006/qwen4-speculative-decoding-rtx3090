"""Phase D: the runner's new paths and analysis/d_report.py on synthetic runs.

The runner is loaded the way a run loads it, from a cleared environment; the
report is run on run directories built here, complete and broken in the ways
the registration names.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.descent import Adopted, end_session, stat

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "bench" / "retest_runner.py"


# Every scratch directory a test makes is removed when the module's tests end:
# /tmp is a tmpfs on the bench host, and the driver's preflight and
# tests/mutate.py run these tests again and again.
_SCRATCH: list[str] = []


def scratch() -> str:
    d = tempfile.mkdtemp(prefix="qwen4-test-")
    _SCRATCH.append(d)
    return d


def tearDownModule():
    import shutil
    for d in _SCRATCH:
        shutil.rmtree(d, ignore_errors=True)
    _SCRATCH.clear()
FIX = ROOT / "tests" / "fixtures" / "phase_d_logs"
A_LOGS = ROOT / "results" / "a_20261205_144004" / "sq1" / "server_logs"
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402

# what bench/run_d.sh exports, without the paths
DRIVER_ENV = {"BENCH_GPU": "0", "BENCH_PORT": "18131", "BENCH_MAX_TOKENS": "512",
              "BENCH_FLAVOR": "master", "BENCH_PROMPTS": "mtbench40", "BENCH_CTX": "16384",
              "BENCH_ENGRAM": "copy", "BENCH_PIN_CPUS": "0-7", "BENCH_THREADS": "8",
              "BENCH_THINK": "on", "BENCH_CONCURRENCY": "1", "BENCH_LOGPROBS": "off",
              "BENCH_CACHE_PROMPT": "off", "BENCH_LOG_VERBOSITY": "4",
              "BENCH_SERVER_EXTRA": "-cram 0 --no-cache-prompt -ctkd f16 -ctvd f16 "
                                    "--spec-draft-p-min 0 --spec-draft-sampling greedy",
              "BENCH_PIN_SLOTS": "on"}


def load(**env):
    base = {"LLAMA_SERVER_BIN": "/bin/true", "MODEL_TARGET": "/dev/null"}
    base.update(env)
    keep = {k: v for k, v in os.environ.items()
            if not k.startswith(("BENCH_", "OMP_", "GOMP_", "KMP_", "MODEL_", "LLAMA_"))}
    with mock.patch.dict(os.environ, {**keep, **base}, clear=True):
        spec = importlib.util.spec_from_file_location("rr_d", RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def argv(m, arm):
    """The server argv start_server builds for an arm, without starting anything."""
    seen = {}

    # the server's own argv, which the runner records: what own_spawn is given, the wrapper apart
    with mock.patch.object(m, "own_spawn", lambda cmd, env, log: seen.setdefault("cmd", cmd)), \
            mock.patch.object(m, "port_is_free", lambda port: True):
        m.start_server(m.ARMS[m.arm_base(arm)], Path(scratch()) / "x.log",
                       args_of_arm=m.ARMS[m.arm_base(arm)], cpus=m.arm_cpus(arm),
                       n_parallel=m.arm_own_concurrency(arm))
    return seen["cmd"]


def ctx_of(cmd):
    """The value of the server's own `-c`, after `-m` (taskset has a `-c` too)."""
    tail = cmd[cmd.index("-m"):]
    assert tail.count("-c") == 1, tail
    return tail[tail.index("-c") + 1]


def pairs(flags):
    """A flag list as {flag: value}, order aside."""
    return {flags[i]: flags[i + 1] for i in range(0, len(flags), 2)} if len(flags) % 2 == 0 else None


# ---------------------------------------------------------------- runner ---------
class TheNewArmsAreTheRegisteredOnes(unittest.TestCase):

    def test_mtp_depths_7_and_8_are_embedded_draft_mtp(self):
        m = load()
        for n in (7, 8):
            self.assertEqual(m.ARMS[f"spec-mtpe-n{n}"],
                             ["--spec-draft-n-max", str(n), "--spec-draft-n-min", "1",
                              "--spec-type", "draft-mtp"])

    def test_the_external_drafter_is_draft_simple_without_a_bos_override(self):
        m = load()
        a = m.ARMS["spec-ext-n4"]
        self.assertEqual(a, ["-md", "{DRAFT}", "-ngld", "99", "--spec-draft-n-max", "4",
                             "--spec-draft-n-min", "1", "--spec-type", "draft-simple"])
        self.assertNotIn("--override-kv", a)

    def test_the_spelling_is_masters_even_under_legacy(self):
        m = load(BENCH_FLAVOR="legacy")
        self.assertIn("--spec-draft-n-max", m.ARMS["spec-ext-n4"])

    def test_the_ngram_arms_carry_the_registered_flags(self):
        m = load()
        self.assertEqual(m.ARMS["ngram-cache"], ["--spec-type", "ngram-cache"])
        self.assertEqual(pairs(m.ARMS["ngram-mod-n24"]),
                         {"--spec-type": "ngram-mod", "--spec-ngram-mod-n-match": "24",
                          "--spec-ngram-mod-n-min": "48", "--spec-ngram-mod-n-max": "64"})
        self.assertEqual(pairs(m.ARMS["ngram-map-k4v-m8"]),
                         {"--spec-type": "ngram-map-k4v", "--spec-ngram-map-k4v-size-n": "12",
                          "--spec-ngram-map-k4v-size-m": "8"})

    def test_the_report_validates_the_same_flags(self):
        m = load()
        for arm in D.FLAGS:
            self.assertEqual(D.FLAGS[arm], m.ARMS[arm], arm)

    def test_each_arm_names_its_speculative_type(self):
        m = load()
        self.assertEqual(m.arm_spec_type("spec-ext-n4"), "draft-simple")
        self.assertEqual(m.arm_spec_type("spec-mtpe-n7"), "draft-mtp")
        self.assertEqual(m.arm_spec_type("ngram-map-k4v-m8"), "ngram-map-k4v")
        self.assertIsNone(m.arm_spec_type("baseline"))


class ArmNamesResolveOneWay(unittest.TestCase):

    def test_a_concurrency_suffix(self):
        m = load()
        self.assertEqual(m.parse_arm("spec-mtpe-n2-c8"),
                         {"base": "spec-mtpe-n2", "hardcap": False, "concurrency": 8, "alt_pin": False})
        self.assertEqual(m.arm_concurrency("baseline-c4"), 4)
        self.assertEqual(m.arm_concurrency("baseline"), 1)
        self.assertIsNone(m.arm_own_concurrency("baseline"))

    def test_the_three_suffixes_compose_in_one_order(self):
        m = load(BENCH_HARDCAP_SUFFIX="-cap", BENCH_PIN_SUFFIX="-alt", BENCH_PIN_CPUS="0-7",
                 BENCH_PIN_ALT_CPUS="8-15", BENCH_THREADS="8")
        self.assertEqual(m.parse_arm("spec-mtpe-n1-cap-c4-alt"),
                         {"base": "spec-mtpe-n1", "hardcap": True, "concurrency": 4, "alt_pin": True})
        self.assertTrue(m.arm_is_hardcap("spec-mtpe-n1-cap-c4-alt"))
        self.assertTrue(m.arm_is_alt_pin("spec-mtpe-n1-cap-c4-alt"))
        self.assertEqual(m.arm_base("spec-mtpe-n1-cap-c4-alt"), "spec-mtpe-n1")
        self.assertIsNone(m.parse_arm("spec-mtpe-n1-c4-cap"))

    def test_a_hard_cap_with_a_level(self):
        m = load(BENCH_HARDCAP_SUFFIX="-cap")
        self.assertEqual(m.parse_arm("baseline-cap-c4"),
                         {"base": "baseline", "hardcap": True, "concurrency": 4, "alt_pin": False})
        self.assertTrue(m.arm_is_hardcap("baseline-cap"))
        self.assertEqual(m.arm_concurrency("baseline-cap"), 1)

    def test_a_level_that_is_not_2_to_16_without_a_leading_zero_is_refused(self):
        m = load()
        for a in ("baseline-c1", "baseline-c0", "baseline-c04", "baseline-c17", "baseline-c"):
            with self.subTest(a=a):
                self.assertIsNone(m.parse_arm(a))
                self.assertTrue(m.arm_problems([a]))

    def test_an_unknown_base_is_refused(self):
        m = load()
        self.assertIsNone(m.parse_arm("spec-mtpe-n9-c4"))

    def test_a_real_arm_wins(self):
        m = load(BENCH_PIN_SUFFIX="-alt", BENCH_PIN_CPUS="0-7", BENCH_PIN_ALT_CPUS="8-15",
                 BENCH_THREADS="8")
        with mock.patch.dict(m.ARMS, {"x-c4": ["--spec-type", "ngram-cache"], "x": []}):
            self.assertEqual(m.parse_arm("x-c4")["concurrency"], None)
            self.assertEqual(m.parse_arm("x-c4")["base"], "x-c4")
            # and inside a pin suffix
            self.assertEqual(m.parse_arm("x-c4-alt"),
                             {"base": "x-c4", "hardcap": False, "concurrency": None, "alt_pin": True})

    def test_two_suffixes_that_end_alike_are_refused(self):
        with self.assertRaises(SystemExit):
            load(BENCH_HARDCAP_SUFFIX="-x", BENCH_PIN_SUFFIX="-y-x", BENCH_PIN_CPUS="0-7",
                 BENCH_PIN_ALT_CPUS="8-15", BENCH_THREADS="8")

    def test_a_suffix_that_reads_as_a_level_is_refused(self):
        with self.assertRaises(SystemExit):
            load(BENCH_HARDCAP_SUFFIX="-c4")
        with self.assertRaises(SystemExit):
            load(BENCH_PIN_SUFFIX="-x-c8", BENCH_PIN_CPUS="0-7", BENCH_PIN_ALT_CPUS="8-15",
                 BENCH_THREADS="8")


class ALevelNeedsTheOneSlotServerBesideIt(unittest.TestCase):

    def test_the_driver_settings_pass(self):
        m = load(**DRIVER_ENV)
        self.assertEqual(m.arm_problems(["baseline", "baseline-c4", "spec-mtpe-n2-c8"]), [])

    def test_a_global_concurrency_is_refused(self):
        m = load(**{**DRIVER_ENV, "BENCH_CONCURRENCY": "2"})
        self.assertTrue(any("two sources" in p for p in m.arm_problems(["baseline", "baseline-c4"])))

    def test_unpinned_slots_are_refused(self):
        m = load(**{**DRIVER_ENV, "BENCH_PIN_SLOTS": "off"})
        self.assertTrue(any("PIN_SLOTS" in p for p in m.arm_problems(["baseline", "baseline-c4"])))

    def test_a_context_that_cannot_be_scaled_is_refused(self):
        m = load(**{**DRIVER_ENV, "BENCH_CTX": "16k"})
        self.assertTrue(any("BENCH_CTX" in p for p in m.arm_problems(["baseline-c4"])))

    def test_none_of_it_without_a_level(self):
        m = load(**{**DRIVER_ENV, "BENCH_CONCURRENCY": "2", "BENCH_PIN_SLOTS": "off"})
        self.assertEqual(m.arm_problems(["baseline"]), [])


class EachLevelScalesItsServer(unittest.TestCase):

    def test_one_in_flight_is_phase_as_one_slot(self):
        cmd = argv(load(**DRIVER_ENV), "spec-mtpe-n2")
        self.assertEqual(cmd[cmd.index("--parallel") + 1], "1")
        self.assertNotIn("-cb", cmd)
        self.assertEqual(ctx_of(cmd), "16384")

    def test_four_and_eight_in_flight(self):
        m = load(**DRIVER_ENV)
        for n, ctx in ((4, "65536"), (8, "131072")):
            cmd = argv(m, f"spec-mtpe-n2-c{n}")
            self.assertEqual(cmd[cmd.index("--parallel") + 1], str(n))
            self.assertIn("-cb", cmd)
            self.assertEqual(ctx_of(cmd), ctx)
            self.assertEqual(m.arm_ctx(f"spec-mtpe-n2-c{n}"), ctx)

    def test_the_runner_builds_the_argv_the_report_requires(self):
        m = load(**DRIVER_ENV, MODEL_DRAFT="/m/d.gguf")
        man = {"server_bin": "/bin/true", "target": "/dev/null", "draft": "/m/d.gguf"}
        for arm in ("baseline", "baseline-c8", "spec-mtpe-n7", "spec-ext-n4", "ngram-mod-n24",
                    "spec-mtpe-n1-c8", "spec-mtpe-n2-c4"):
            with self.subTest(arm=arm):
                self.assertEqual(argv(m, arm), D.argv_of(man, arm))

    def test_the_client_keeps_the_arms_level_in_flight(self):
        m = load(**DRIVER_ENV)
        seen = {}

        class Pool:
            def __init__(self, max_workers, **kw):
                seen["workers"] = max_workers

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def shutdown(self, **kw):
                pass

            def submit(self, *a, **k):
                raise RuntimeError("stop")

        class Proc:
            def poll(self):
                return None

        def chat(*a, **k):
            raise RuntimeError("no server")
        with mock.patch.object(m.cf, "ThreadPoolExecutor", Pool), mock.patch.object(m, "chat", chat), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                m.run_prompt_set("spec-mtpe-n2-c8", 0, Proc())
            except RuntimeError:
                pass
        self.assertEqual(seen.get("workers"), 8)


class RunArmUsesTheArmsLevel(unittest.TestCase):

    def run_arm(self, arm, **env):
        m = load(**{**DRIVER_ENV, **env})
        seen = {"warm": 0, "kw": None}

        class P:
            pid = 4242
            _cmd = ["srv"]

            def poll(self):
                return None

        def start_server(*a, **k):
            seen["kw"] = k
            return P()

        def chat(system, user, *, hardcap):
            if "Warm up" in user:
                seen["warm"] += 1
            return {}
        out = Path(scratch())
        with mock.patch.object(m, "OUT", out), \
                mock.patch.object(m, "start_server", start_server), \
                mock.patch.object(m, "nvidia_smi", lambda: ""), \
                mock.patch.object(m, "vram_temp", lambda: None), \
                mock.patch.object(m, "gpu_mem_used_mib", lambda: 0), \
                mock.patch.object(m, "stop_server", lambda *a, **k: None), \
                mock.patch.object(m, "wait_health", lambda *a, **k: 1.0), \
                mock.patch.object(m, "server_props", lambda port: {}), \
                mock.patch.object(m, "chat", chat), \
                mock.patch.object(m, "run_prompt_set", lambda *a: ([], None, 1.0)), \
                mock.patch.object(m, "_thread_times", lambda pid: {}), \
                mock.patch.object(m, "_mapped_objects", lambda pid: {}), \
                mock.patch.object(m, "_server_lib_hashes", lambda *_: {}):
            rec = m.run_arm(arm, 0)
        return seen, rec

    def test_eight_in_flight(self):
        seen, rec = self.run_arm("spec-mtpe-n2-c8")
        self.assertEqual(seen["kw"].get("n_parallel"), 8)
        self.assertEqual(seen["warm"], 8)
        self.assertEqual(rec.get("concurrency"), 8)
        self.assertEqual(rec.get("ctx"), "131072")

    def test_one_in_flight(self):
        seen, rec = self.run_arm("spec-mtpe-n2")
        self.assertIsNone(seen["kw"].get("n_parallel"))
        self.assertEqual(seen["warm"], 1)
        self.assertEqual(rec.get("concurrency"), 1)


class TheAggregateRateIsFirstSentToLastResponse(unittest.TestCase):

    def test_from_the_rows_windows(self):
        m = load()
        rows = [{"t_start": 10.0, "t_end": 12.0, "predicted_n": 100},
                {"t_start": 10.5, "t_end": 14.0, "predicted_n": 300}]
        got = m.aggregate_rate(rows)
        self.assertEqual(got["tokens"], 400)
        self.assertAlmostEqual(got["wall_s"], 4.0)
        self.assertAlmostEqual(got["tok_s"], 100.0)

    def test_no_rows(self):
        self.assertIsNone(load().aggregate_rate([])["tok_s"])

    def test_a_row_without_times_is_not_counted(self):
        got = load().aggregate_rate([{"t_start": 0.0, "t_end": 2.0, "predicted_n": 100},
                                     {"predicted_n": 900}])
        self.assertEqual((got["tokens"], got["requests"]), (100, 1))

    def test_run_arm_records_it(self):
        self.assertIn('"aggregate" : aggregate_rate ( rows )', code(RUNNER))


def code(path):
    """Source without comments, so a line kept only in a comment does not count."""
    import tokenize
    toks = tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline)
    return " ".join(t.string for t in toks if t.type not in (
        tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT))


class SpeculationStartedIsReadFromTheLog(unittest.TestCase):

    def test_real_logs_of_each_new_type(self):
        m = load()
        for arm, typ, slots in (("spec-ext-n4", "draft-simple", 1), ("ngram-cache", "ngram-cache", 1),
                                ("ngram-mod-n24", "ngram-mod", 1), ("ngram-map-k4v-m8", "ngram-map-k4v", 1),
                                ("spec-mtpe-n2-c4", "draft-mtp", 4)):
            with self.subTest(arm=arm):
                f = m.server_log_facts((FIX / f"{arm}.log").read_text(), typ)
                self.assertTrue(f["spec_started"], f)
                self.assertEqual(f["spec_stats_types"], [typ])
                self.assertEqual((f["n_slots"], f["n_ctx_slot"]), (slots, 16384))

    def test_a_real_phase_a_log_and_its_baseline(self):
        m = load()
        f = m.server_log_facts((A_LOGS / "spec-mtpe-n2__rep0.log").read_text(), "draft-mtp")
        self.assertTrue(f["spec_started"])
        b = m.server_log_facts((A_LOGS / "baseline__rep0.log").read_text(), None)
        self.assertFalse(b["spec_started"])
        self.assertFalse(b["spec_lines"])
        self.assertEqual(b["n_slots"], 1)

    def test_the_wrong_type_is_not_a_start(self):
        m = load()
        f = m.server_log_facts((FIX / "ngram-cache.log").read_text(), "ngram-mod")
        self.assertFalse(f["spec_started"])

    def test_the_vocabulary_failure_is_not_a_start(self):
        m = load()
        text = "\n".join([
            "0.13.4 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 16384, kv_unified = 'false'",
            "0.13.4 I spec common_specu: adding speculative implementation 'draft-simple'",
            "0.13.4 I spec common_specu: - n_max=4, n_min=1, p_min=0.000000",
            "0.13.4 E spec common_specu: the target and draft vocabs are not compatible",
            "0.13.4 E srv    load_model: failed to initialize speculative decoding context: "
            "draft model vocab type must match target model to use speculation"])
        f = m.server_log_facts(text, "draft-simple")
        self.assertFalse(f["spec_started"])
        self.assertIn("vocab", f["spec_init_error"])
        self.assertTrue(f["spec_lines"])

    def test_the_lines_without_the_statistics_line_are_not_a_start(self):
        m = load()
        text = "\n".join(x for x in (FIX / "spec-ext-n4.log").read_text().splitlines()
                         if "statistics" not in x)
        self.assertFalse(m.server_log_facts(text, "draft-simple")["spec_started"])

    def test_a_real_server_whose_type_failed_and_which_then_answered(self):
        # a server given --spec-type draft-dflash with a drafter that is not one,
        # started on this host, sent one request, then stopped
        m = load()
        text = (FIX / "failed-init-draft-dflash.log").read_text()
        self.assertIn("stop processing", text)
        for typ in ("draft-dflash", "draft-simple"):
            f = m.server_log_facts(text, typ)
            self.assertFalse(f["spec_started"])
            self.assertEqual(f["spec_stats_types"], [])
            self.assertIn("requires a DFlash draft model", f["spec_init_error"])

    def test_another_type_added_is_not_a_start(self):
        m = load()
        text = (FIX / "spec-ext-n4.log").read_text() + (
            "I spec common_specu: adding speculative implementation 'ngram-cache'\n")
        self.assertFalse(m.server_log_facts(text, "draft-simple")["spec_started"])

    def test_a_context_that_cannot_speculate_is_not_a_start(self):
        m = load()
        text = (FIX / "spec-ext-n4.log").read_text() + (
            "W srv    load_model: speculative decoding not supported by this context\n")
        self.assertFalse(m.server_log_facts(text, "draft-simple")["spec_started"])

    def test_a_logged_failure_is_not_a_start_whatever_else_is_there(self):
        m = load()
        text = (FIX / "spec-ext-n4.log").read_text() + (
            "E srv    load_model: failed to initialize speculative decoding context: x\n")
        self.assertFalse(m.server_log_facts(text, "draft-simple")["spec_started"])

    def test_the_statistics_line_without_the_initialised_context_is_not_a_start(self):
        m = load()
        text = "\n".join(x for x in (FIX / "spec-ext-n4.log").read_text().splitlines()
                         if "context initialized" not in x)
        self.assertFalse(m.server_log_facts(text, "draft-simple")["spec_started"])

    def test_the_parameters_in_effect(self):
        m = load()
        self.assertEqual(m.server_log_facts((FIX / "ngram-mod-n24.log").read_text(), "ngram-mod")
                         ["spec_params"], {"n_match": "24", "n_max": "64", "n_min": "48"})
        p = m.server_log_facts((FIX / "ngram-map-k4v-m8.log").read_text(), "ngram-map-k4v")["spec_params"]
        self.assertEqual((p["size_key"], p["size_value"], p["min_hits"]), ("12", "8", "1"))
        self.assertEqual(m.server_log_facts((FIX / "ngram-cache.log").read_text(), "ngram-cache")
                         ["spec_params"]["n_draft"], "8")

    def test_two_initialising_lines_are_not_one_server(self):
        m = load()
        line = "I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 16384, kv_unified = 'false'\n"
        self.assertIsNone(m.server_log_facts(line * 2, None)["n_slots"])


class TheRunRefusesWhatTheLogContradicts(unittest.TestCase):

    def rec(self, arm, **facts):
        base = {"spec_started": True, "spec_lines": True, "n_slots": 1, "n_ctx_slot": 16384}
        base.update(facts)
        return {"arm": arm, "repeat": 0, "server_log_facts": base, "max_client_requests_in_flight": 1}

    def test_a_type_that_did_not_start(self):
        m = load(**DRIVER_ENV)
        self.assertEqual(m.log_problems(self.rec("spec-mtpe-n7")), [])
        self.assertTrue(m.log_problems(self.rec("spec-mtpe-n7", spec_started=False)))

    def test_a_baseline_with_speculation_lines(self):
        m = load(**DRIVER_ENV)
        self.assertTrue(m.log_problems(self.rec("baseline", spec_started=False)))
        self.assertEqual(m.log_problems(self.rec("baseline", spec_started=False, spec_lines=False)), [])

    def test_a_level_with_the_wrong_slots_or_too_few_in_flight(self):
        m = load(**DRIVER_ENV)
        r = self.rec("baseline-c4", spec_lines=False, n_slots=4)
        r["max_client_requests_in_flight"] = 4
        self.assertEqual(m.log_problems(r), [])
        self.assertTrue(m.log_problems({**r, "server_log_facts": {**r["server_log_facts"], "n_ctx_slot": 65536}}))
        self.assertTrue(m.log_problems({**r, "max_client_requests_in_flight": 3}))

    def test_one_slot_beside_them(self):
        m = load(**DRIVER_ENV)
        self.assertTrue(m.log_problems(self.rec("baseline", spec_lines=False, n_slots=4)))

    def test_validate_run_asks(self):
        self.assertIn("problems += log_problems ( res )", code(RUNNER))


class FakeServerRun:
    """main() with every server call replaced; returns the manifest and records."""

    def __init__(self, m, arms, crashed=False, gate=None):
        self.m, self.arms, self.crashed, self.gate = m, arms, crashed, gate

    def __call__(self):
        m = self.m
        out = Path(scratch())

        def run_arm(arm, rep):
            (out / "server_logs").mkdir(exist_ok=True)
            (out / "server_logs" / f"{arm}__rep{rep}.log").write_text(
                (FIX / "spec-mtpe-n2-c4.log").read_text())
            return {"arm": arm, "repeat": rep, "server_pid": 7, "rows": [],
                    "server_log": f"server_logs/{arm}__rep{rep}.log",
                    "crashed": {"tag": "__startup__", "error": "x"} if self.crashed else None}
        env = {"BENCH_ARMS": ",".join(self.arms)}
        patches = [mock.patch.object(m, "OUT", out), mock.patch.object(m, "run_arm", run_arm),
                   mock.patch.object(m, "REPEATS", 1), mock.patch.object(m, "ORDER_MODE", "cyclic"),
                   mock.patch.object(m, "nvidia_smi", lambda: ""),
                   mock.patch.dict(os.environ, env)]
        if self.gate is not None:
            patches.append(mock.patch.object(m, "CRASH_GATE", self.gate))
        code_ = None
        with contextlib.ExitStack() as st_, contextlib.redirect_stdout(io.StringIO()):
            for p in patches:
                st_.enter_context(p)
            try:
                m.main()
            except SystemExit as e:
                code_ = e.code
        man = json.loads((out / "manifest.json").read_text())
        recs = {f.name: json.loads(f.read_text()) for f in out.glob("*__rep*.json")}
        return code_, man, recs, out


class TheManifestRecordsEachArmsLevel(unittest.TestCase):

    def test_fields(self):
        m = load(**DRIVER_ENV)
        _, man, recs, _ = FakeServerRun(m, ["baseline", "spec-mtpe-n2-c4"])()
        self.assertEqual(man.get("arm_concurrency"), {"baseline": 1, "spec-mtpe-n2-c4": 4})
        self.assertEqual(man.get("arm_ctx"), {"baseline": "16384", "spec-mtpe-n2-c4": "65536"})
        self.assertEqual(man.get("arm_spec_type"), {"baseline": None, "spec-mtpe-n2-c4": "draft-mtp"})
        self.assertEqual((man.get("arm_names") or {}).get("spec-mtpe-n2-c4", {}).get("concurrency"), 4)
        self.assertIs(man.get("load_pilot"), False)
        self.assertEqual(man.get("crash_gate"), [])

    def test_each_record_carries_its_log_facts(self):
        m = load(**DRIVER_ENV)
        _, _, recs, _ = FakeServerRun(m, ["spec-mtpe-n2-c4"])()
        f = recs["spec-mtpe-n2-c4__rep0.json"].get("server_log_facts") or {}
        self.assertTrue(f.get("spec_started"))
        self.assertEqual(f.get("n_slots"), 4)

    def test_the_drafters_size(self):
        m = load(**DRIVER_ENV, MODEL_DRAFT=str(RUNNER))
        _, man, _, _ = FakeServerRun(m, ["baseline"])()
        self.assertEqual(man.get("draft_bytes"), RUNNER.stat().st_size)


class AFailedStateCheckAfterACrashStopsTheRun(unittest.TestCase):

    def test_a_failing_check_stops_it(self):
        m = load(**DRIVER_ENV)
        rc, _, recs, out = FakeServerRun(m, ["baseline", "baseline-b"], crashed=True, gate=["false"])()
        self.assertEqual(rc, 3)
        self.assertTrue((out / "CRASH_GATE_FAILED").exists())
        self.assertEqual(len(recs), 1)
        self.assertTrue(json.loads((out / "RUN_FAILED.json").read_text())["stopped_by_crash_gate"])

    def test_a_passing_check_goes_on(self):
        m = load(**DRIVER_ENV)
        rc, _, recs, out = FakeServerRun(m, ["baseline", "baseline-b"], crashed=True, gate=["true"])()
        self.assertEqual(rc, 1)
        self.assertFalse((out / "CRASH_GATE_FAILED").exists())
        self.assertEqual(len(recs), 2)
        self.assertEqual((recs["baseline__rep0.json"].get("crash_gate") or {}).get("returncode"), 0)

    def test_no_crash_no_check(self):
        m = load(**DRIVER_ENV)
        _, _, recs, _ = FakeServerRun(m, ["baseline"], gate=["false"])()
        self.assertNotIn("crash_gate", recs["baseline__rep0.json"])

    def test_the_driver_gives_the_state_check(self):
        self.assertIn('BENCH_CRASH_GATE="bash bench/gpu_state.sh --expect"',
                      (ROOT / "bench" / "run_d.sh").read_text())


class TheLoadPilotKeepsNoRate(unittest.TestCase):

    def test_two_prompts(self):
        m = load(**{**DRIVER_ENV, "BENCH_LOAD_PILOT": "on"})
        self.assertEqual(len(m.PROMPTS), 2)

    def test_a_row_keeps_counts_only(self):
        m = load(BENCH_LOAD_PILOT="on")
        r = m.load_pilot_row({"tag": "t", "predicted_n": 64, "predicted_ms": 500.0, "wall_ms": 600.0,
                              "t_start": 1.0, "t_end": 1.6, "predicted_per_second": 128.0,
                              "timings": {"predicted_ms": 500.0}, "draft_n": 3,
                              "finish_reason": "length", "thinking_suppressed": True})
        self.assertEqual(set(r), set(m.LOAD_PILOT_ROW) | {"drafted_any"})
        self.assertNotIn("ms", json.dumps(r))
        self.assertTrue(r["drafted_any"])

    def test_the_console_line_has_no_rate(self):
        m = load(BENCH_LOAD_PILOT="on")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            m._report("a", 0, {"tag": "t", "predicted_n": 64, "finish_reason": "length",
                               "thinking_suppressed": True, "drafted_any": False, "draft_n": 0,
                               "draft_n_accepted": 0, "predicted_per_second": 99.0})
        self.assertNotIn("tok/s", buf.getvalue())

    def test_rows_are_stripped_as_they_arrive(self):
        m = load(**{**DRIVER_ENV, "BENCH_LOAD_PILOT": "on"})
        full = {"predicted_n": 64, "predicted_ms": 500.0, "predicted_per_second": 128.0, "wall_ms": 1.0,
                "t_start": 0.0, "t_end": 1.0, "draft_n": 2, "draft_n_accepted": 1,
                "finish_reason": "length", "thinking_suppressed": True, "timings": {}}
        with mock.patch.object(m, "chat", lambda *a, **k: dict(full)), \
                mock.patch.object(m, "_report", lambda *a: None):
            rows, _, _ = m.run_prompt_set("spec-mtpe-n7", 0, None)
            rows8, _, _ = m.run_prompt_set("spec-mtpe-n2-c8", 0, None)
        for r in rows + rows8:
            self.assertNotIn("predicted_ms", r)
            self.assertNotIn("t_end", r)
        self.assertEqual(len(rows), 2)

    def test_the_log_keeps_errors_and_spec_lines_and_loses_every_timing(self):
        m = load(BENCH_LOAD_PILOT="on")
        p = Path(scratch()) / "x.log"
        p.write_text("0.00.100.001 I startup line\n"
                     "0.13.464.185 I spec common_specu: adding speculative implementation 'draft-mtp'\n"
                     "0.13.500.000 I slot launch_slot_: id 0 | task 0 | processing\n"
                     "0.14.000.000 I slot print_timing: id 0 | task 0 | eval time = 700 ms / 110 tokens\n"
                     "0.14.000.001 I spec common_specu: statistics draft-mtp: #calls(b,g,a) = 1 2 2, x\n"
                     "0.14.100.000 W srv  update: a warning\n"
                     "0.14.200.000 E CUDA error: unspecified launch failure\n"
                     "/x/libggml-base.so.1(ggml_abort+0x11e) [0x7f]\n"
                     "0.14.300.000 I slot release: id 0 | task 0 | stop processing: n_tokens = 150\n")
        self.assertEqual(m.scrub_pilot_log(p), 1)
        text = p.read_text()
        self.assertIn("0.00.100.001 I startup line", text)
        self.assertIn("adding speculative implementation 'draft-mtp'", text)
        self.assertIn("W srv  update: a warning", text)
        self.assertIn("E CUDA error: unspecified launch failure", text)
        self.assertIn("ggml_abort", text)
        self.assertNotIn("eval time", text)
        self.assertIn("statistics draft-mtp: #calls(b,g,a) = 1 2 2", text)
        later = text[text.index("launch_slot_"):].splitlines()
        self.assertFalse([x for x in later if re.match(r"\d+\.\d+", x)], later)

    def test_a_crashed_arm_runs_log_keeps_its_crash(self):
        # Phase A's depth 2, block 0, which crashed at its 26th prompt
        m = load(BENCH_LOAD_PILOT="on")
        src = (A_LOGS / "spec-mtpe-n2__rep0.log").read_text(errors="replace")
        p = Path(scratch()) / "x.log"
        p.write_text(src)
        m.scrub_pilot_log(p)
        text = p.read_text(errors="replace")
        for k in ("CUDA error", "ggml_abort", "adding speculative implementation", "statistics "):
            self.assertEqual(text.count(k), src.count(k), k)
        later = text[text.index("launch_slot_"):]
        for k in ("tokens per second", "draft acceptance", "acc per pos", "dur(b,g,a)"):
            self.assertNotIn(k, later)
        self.assertIsNone(re.search(r"\d ?(ms|us)\b", later))
        self.assertTrue(m.server_log_facts(text, "draft-mtp")["spec_started"])

    def test_a_pilot_record_holds_nothing_a_rate_could_come_from(self):
        m = load(**{**DRIVER_ENV, "BENCH_LOAD_PILOT": "on"})
        out = Path(scratch())

        def run_arm(arm, rep):
            (out / "server_logs").mkdir(exist_ok=True)
            (out / "server_logs" / f"{arm}__rep{rep}.log").write_text((FIX / "spec-mtpe-n2-c4.log").read_text())
            m.TEARDOWN[(arm, rep)] = {"settled": True, "mib_after": 1, "mib_before": 1, "wait_s": 3.2,
                                      "readings": 4}
            m.LOAD_FACTS[(arm, rep)] = {"peak_mib": 21000, "samples": 40, "arm_run_s": 21.7}
            row = {"tag": "t", "predicted_n": 512, "predicted_ms": 4000.0, "wall_ms": 4100.0, "t_start": 1.0,
                   "t_end": 5.1, "timings": {"predicted_ms": 4000.0, "prompt_ms": 30.0},
                   "predicted_per_second": 128.0, "request_tok_s": 128.0, "draft_n": 3, "draft_n_accepted": 1,
                   "finish_reason": "length", "thinking_suppressed": True, "n_reasoning_chars": 9,
                   "n_content_chars": 9, "usage": {"completion_tokens": 512}, "content": "x",
                   "reasoning_content": "y"}
            return {"arm": arm, "repeat": rep, "ready_s": 13.5, "server_pid": 7, "argv": ["x"],
                    "server_threads": {"clk_tck": 100, "threads": [{"tid": 7, "ticks": 2100}]},
                    "wall_s": 9.0, "aggregate_tok_s": 113.0, "aggregate": {"tok_s": 113.0, "wall_s": 9.0},
                    "wall_clock": {"requests_started_unix": 1.0}, "server_log": f"server_logs/{arm}__rep{rep}.log",
                    "rows": [row, dict(row, tag="u")], "crashed": None, "concurrency": 4, "ctx": "65536",
                    "max_client_requests_in_flight": 2, "server_identity": {"model_path": "/dev/null"}}
        with mock.patch.object(m, "OUT", out), mock.patch.object(m, "run_arm", run_arm), \
                mock.patch.object(m, "REPEATS", 1), mock.patch.object(m, "ORDER_MODE", "cyclic"), \
                mock.patch.object(m, "nvidia_smi", lambda: ""), \
                mock.patch.dict(os.environ, {"BENCH_ARMS": "spec-mtpe-n2-c4"}), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                m.main()
            except SystemExit:
                pass
        rec = json.loads((out / "spec-mtpe-n2-c4__rep0.json").read_text())
        allowed = json.loads((out / "all_results.json").read_text())[0]
        self.assertEqual(rec, allowed)
        self.assertLessEqual(set(rec), set(m.LOAD_PILOT_KEEP) | {"server_log_sha256", "crash_gate"})
        timed = re.compile(r"_ms$|_s$|^t_(start|end)$|wall|tick|ready|unix|per_second|tok_s|timings|thread"
                           r"|^requests_(started|ended)")

        def keys(x, path=""):
            if isinstance(x, dict):
                for k, v in x.items():
                    yield f"{path}.{k}", k
                    yield from keys(v, f"{path}.{k}")
            elif isinstance(x, list):
                for v in x:
                    yield from keys(v, path)
        bad = [p_ for p_, k in keys(rec) if timed.search(k)]
        self.assertEqual(bad, [])
        self.assertEqual(rec["load_pilot"], {"peak_mib": 21000, "arm_run_min": 0})
        self.assertTrue(rec["server_log_facts"]["spec_started"])
        log = (out / rec["server_log"]).read_text()
        self.assertNotIn("dur(b,g,a)", log)


# ---------------------------------------------------------------- report ---------
TAGS = [f"mt{81 + i}_c{i // 5}" for i in range(40)]
# env.txt's date, 2026-12-06T10:00:00+08:00, as a Unix time: the synthetic clock's zero
T0_UNIX = __import__("datetime").datetime.fromisoformat("2026-12-06T10:00:00+08:00").timestamp()
EFFECT = {"baseline": 1.0, "baseline-b": 1.0, "spec-mtpe-n7": 0.86, "spec-mtpe-n8": 0.78,
          "ngram-cache": 0.80, "ngram-mod-n24": 0.90, "ngram-map-k4v-m8": 1.0, "spec-ext-n4": 0.40,
          "spec-mtpe-n1": 1.30, "spec-mtpe-n2": 1.35, "spec-mtpe-n4": 1.15,
          # Phase E: p_min 0.3 helps at every depth, depth 8 about 2 % below depth 4; 0.75 a
          # little, depth 8 as depth 4
          "spec-mtpe-n2-p30": 1.40, "spec-mtpe-n4-p30": 1.39, "spec-mtpe-n8-p30": 1.39 * 0.978,
          "spec-mtpe-n2-p75": 1.33, "spec-mtpe-n4-p75": 1.335, "spec-mtpe-n8-p75": 1.335}
# Phase E's drafting: tokens drafted per generated token, the share of them
# accepted, and the share of steps without a draft
DRAFTS = {"spec-mtpe-n1": (0.55, 0.78, 0.0), "spec-mtpe-n2": (0.9, 0.55, 0.0),
          "spec-mtpe-n2-p30": (0.7, 0.65, 0.1), "spec-mtpe-n4-p30": (1.0, 0.55, 0.12),
          "spec-mtpe-n8-p30": (1.1, 0.52, 0.12), "spec-mtpe-n2-p75": (0.4, 0.8, 0.45),
          "spec-mtpe-n4-p75": (0.45, 0.78, 0.45), "spec-mtpe-n8-p75": (0.46, 0.78, 0.45)}
SPEC = {"draft-mtp": "spec-mtpe", "ngram-cache": "ngram-cache", "ngram-mod": "ngram-mod-n24",
        "ngram-map-k4v": "ngram-map-k4v-m8", "draft-simple": "spec-ext-n4"}


def effect(arm, n, effects=None):
    base = D.parse(arm)[0]
    e = (effects or EFFECT)[base]
    # the gain shrinks with requests in flight
    return 1 + (e - 1) * (1.0 if n == 1 else 0.5 if n == 4 else 0.2)


def mtp_log(rows, n_warm, extra_drafts=0, empty=0.0):
    """A server log as an MTP arm-run writes it at -lv 4: after each request, warm-up
    first, its `acc per pos` line and the cumulative statistics line. With
    `extra_drafts`, `#gen drafts` runs ahead of the accept calls by that many a request,
    as it does when several sequences draft in one call. With `empty`, that share of
    a request's steps drafts nothing (Phase E's truncation): every step is a draft
    call, and only the others are drafts generated and accept calls."""
    reqs = [(11, 10, 20, 5)] * n_warm + [
        (r["predicted_n"] - 1 - r["draft_n_accepted"], r["predicted_n"] - 1 - r["draft_n_accepted"],
         r["draft_n"], r["draft_n_accepted"]) for r in rows]
    out, G, AC, GD, GT, AT = [], 0, 0, 0, 0, 0
    for i, (steps, calls, drafted, acc) in enumerate(reqs):
        with_draft = calls - round(calls * empty)
        G, AC, GD, GT, AT = G + calls, AC + with_draft, GD + with_draft + extra_drafts, GT + drafted, AT + acc
        out.append(f"0.01.{i:03d}.000 I slot print_timing: id  0 | task {i} |      acc per pos = "
                   f"({acc / with_draft:.3f}, 0.000)\n")
        out.append(f"0.01.{i:03d}.001 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) = "
                   f"{i + 1} {G} {AC}, #gen drafts = {GD}, #acc drafts = {AT}, #gen tokens = {GT}, "
                   f"#acc tokens = {AT}, #mean acc len = 1.50, #acc rate/pos = ({AT / AC:.3f}, 0.000), "
                   f"dur(b,g,a) = 0.001, 0.100, 0.010 ms\n")
    return "".join(out)


def pid_of(run, arm, rep, attempt="first"):
    """The server pid build() gives one arm-run: its own for every (arm, block, attempt)."""
    return 20000 + 1000 * D.RUNS[run]["arms"].index(arm) + 10 * rep + ("first", "retry", "retry2").index(attempt)


def build(run, d: Path, *, complete=True, pilot=False, skip=(), crash=(), retried=(),
          reasoning=(), seed=1, logs=False, extra_drafts=0, effects=None, drafts=None):
    """A synthetic run directory as bench/run_d.sh leaves it.

    skip: (arm, rep) with no file; crash: (arm, rep, attempt) that crashed;
    retried: (arm, rep, attempt) to write in a retry directory; reasoning:
    (arm, rep) with reasoning text in one request.
    """
    rng = random.Random(seed)
    R = D.RUNS[run]
    arms = R["arms"]
    nrep = R["repeats"]
    effects = {**EFFECT, **(effects or {})}
    drafts = {**DRAFTS, **(drafts or {})}
    man = dict(D.A.MANIFEST)
    man.update({"server_bin": "/x/llama-server", "target": f"/m/{D.A.TARGET_NAME}",
                "draft": f"/m/{D.DRAFT_NAME}" if run == "d1" else None,
                "draft_sha256": D.DRAFT_SHA256 if run == "d1" else None,
                "draft_bytes": D.DRAFT_BYTES if run == "d1" else None,
                "think": R["think"], "hardcap_suffix": R["hardcap"], "load_pilot": False,
                "crash_gate": D.CRASH_GATE, "server_lib_sha256": {"libllama.so": "l" * 64},
                "schedule_seed": R["seed"], "order_mode": "williams", "repeats": nrep,
                "runner_sha256": "x", "schedule": [list(arms) for _ in range(nrep)],
                "target_files": [{"path": f"/m/{name}", "sha256": sha}
                                 for name, (_, sha) in sorted(D.registered_target().items())],
                "created": "2026-12-06T10:00:00+0800", "port": 18131,
                "gpu_fields": "index,name,memory.used,temperature.gpu,uuid"})
    man["target_sha256"] = man["target_files"][0]["sha256"]

    def manifest(sub):
        m = dict(man)
        m.update({"hardcap_arms": sorted(a for a in sub if D.parse(a)[1]),
                  "arms": {a: D.flags_of(a) for a in sub},
                  "arm_concurrency": {a: D.parse(a)[2] for a in sub},
                  "arm_ctx": {a: str(16384 * D.parse(a)[2]) for a in sub},
                  # Phase F: the -g0 and -r0 arms' servers' environment
                  "arm_env": {a: D.env_of(a) for a in sub if D.env_of(a)}})
        if run == "f1":
            m["graph_debug"] = False
        return m

    base_rate = {t: rng.uniform(90, 150) for t in TAGS}
    stop_len = {t: rng.choice([512, 512, 300, 200]) for t in TAGS}

    def record(arm, rep, attempt):
        _, cap, n = D.parse(arm)
        typ = None if D.is_baseline(arm) else D.flags_of(arm)[D.flags_of(arm).index("--spec-type") + 1]
        facts = {"spec_started": typ is not None, "spec_lines": typ is not None,
                 "spec_stats_types": [typ] if typ else [], "spec_types_added": [typ] if typ else [],
                 "spec_params": {**{k: str(v) for k, v in D.PARAMS.get(D.parse(arm)[0], {}).items()},
                                 **({"backend_sampling": "1"} if typ else {})},
                 "n_slots": n, "n_ctx_slot": 16384}
        rows, free = [], [0.0] * n
        block = rng.gauss(0, 0.01)
        for tag in TAGS:
            r = base_rate[tag] * effect(arm, n, effects) * math.exp(block + rng.gauss(0, 0.005)) / (1 + 0.1 * (n - 1))
            # lengths vary by prompt, thinking on or off; in D3 the MTP arms stop a
            # fifth earlier on every seventh prompt, so length is a described difference
            pn = 512 if cap else stop_len[tag]
            if run == "d3" and D.is_mtp(arm) and TAGS.index(tag) % 7 == 0:
                pn = int(pn * 0.8)
            ms = 1000 * pn / r
            w = min(range(n), key=lambda i: free[i])
            t0 = free[w]
            t1 = t0 + ms / 1000 + 0.05
            free[w] = t1
            if run == "e1" and typ is not None:
                fd, fa, _ = drafts[D.parse(arm)[0]]
                dn = int(pn * fd)
                da = int(dn * fa)
            else:
                dn = 0 if typ is None else pn // 2
                da = dn // 2
            rows.append({"tag": tag, "predicted_n": pn, "predicted_ms": ms, "finish_reason":
                         "length" if pn == 512 else "stop", "t_start": t0, "t_end": t1, "wall_ms": (t1 - t0) * 1000,
                         "timings": {"prompt_ms": 30.0}, "draft_n": dn, "draft_n_accepted": da,
                         "content": f"text {tag}", "reasoning_content":
                         "thinking" if (arm, rep) in reasoning and tag == TAGS[3] else ""})
        return {"arm": arm, "repeat": rep if attempt == "first" else 0, "server_pid": pid_of(run, arm, rep, attempt),
                "gpu_before": f"0, NVIDIA GeForce RTX 3090, 17 MiB, {40 + rep}, GPU-x",
                "crashed": {"tag": "mt85_c0", "error": "RemoteDisconnected"} if (arm, rep, attempt) in crash else None,
                "server_identity": {"commit": "a274a3948", "model_path": f"/m/{D.A.TARGET_NAME}"},
                "server_lib_sha256": {"libllama.so": "l" * 64}, "argv": D.argv_of(man, arm),
                "server_mapped": {"/usr/lib/libcuda.so.1": {"size": 1, "sha256": "c" * 64}},
                "cpus_allowed": "0-7", "rows": rows, "server_log_facts": facts,
                "max_client_requests_in_flight": n, "server_log": f"server_logs/{arm}__rep{rep}.log",
                # each arm-run at its own time: a minute per arm, ten per block
                "wall_clock": {"monotonic_offset_before": T0_UNIX + 600 * rep + 60 * arms.index(arm)},
                "_log": mtp_log(rows, n, extra_drafts, drafts.get(D.parse(arm)[0], (0, 0, 0.0))[2]
                                if run == "e1" else 0.0) if (logs and D.is_mtp(arm)) else None}

    def write(dd, name, rec):
        log = rec.pop("_log")
        if log is not None:
            (dd / "server_logs").mkdir(exist_ok=True)
            (dd / rec["server_log"]).write_text(log)
        (dd / name).write_text(json.dumps(rec))

    sq = d / "sq1"
    sq.mkdir(parents=True)
    (sq / "manifest.json").write_text(json.dumps(manifest(arms)))
    (sq / "RUN_COMPLETE.json").write_text("{}")
    for rep in range(nrep):
        for arm in arms:
            if (arm, rep) not in skip:
                write(sq, f"{arm}__rep{rep}.json", record(arm, rep, "first"))
    for i, (arm, rep, attempt) in enumerate(sorted(retried, key=lambda x: (x[2], x[1], x[0]))):
        rd = d / f"{dict(D.ATTEMPTS)[attempt]}_{arm}_rep{rep}"
        rd.mkdir()
        (rd / "manifest.json").write_text(json.dumps({**manifest([arm]), "order_mode": "cyclic", "repeats": 1,
                                                      "created": f"2026-12-06T11:{i:02d}:00+0800"}))
        write(rd, f"{arm}__rep0.json", record(arm, rep, attempt))
        (rd / ("RUN_FAILED.json" if (arm, rep, attempt) in crash else "RUN_COMPLETE.json")).write_text("{}")
    (d / "env.txt").write_text(f"date: 2026-12-06T10:00:00+08:00\nrun: {run}  seed: {R['seed']}\n"
                               f"pilot: {1 if pilot else 0}  client cpus: 8-10\n"
                               + (f"positive control: pass /r/results/pilot/eload_x commit {'a' * 40}\n"
                                  if run == "e1" else ""))
    (d / "kernel.log").write_text("-- No entries --\n")
    # one sample a second from the synthetic clock's zero for two hours, SM 1800 MHz,
    # the cap bit on every other, and memory falling a MiB a second, so a window's
    # peak is the memory at its start
    import datetime as dt_
    zero = dt_.datetime(2026, 12, 6, 10, 0, 0)
    head = ("timestamp, index, memory.used [MiB], utilization.gpu [%], clocks.current.graphics [MHz], "
            "clocks.current.sm [MHz], power.draw [W], temperature.gpu, pstate, clocks_event_reasons.active")
    lines = [head] + [f"{zero + dt_.timedelta(seconds=i):%Y/%m/%d %H:%M:%S}.000, 0, {30000 - i} MiB, 99 %, "
                      f"1800 MHz, 1800 MHz, 350.00 W, 60, P2, "
                      f"{'0x0000000000000004' if i % 2 else '0x0000000000000000'}"
                      for i in range(7200)]
    (d / "telemetry.csv").write_text("\n".join(lines) + "\n")
    (d / "gpu_state_after.txt").write_text("graphics_clock_offset=100\n")
    if complete:
        (d / "RUN_COMPLETE").write_text("2026-12-06\n")
    return d


def report(d: Path, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = D.entry([*args, str(d)])
    return rc, buf.getvalue()


class TheReportReadsACompleteRun(unittest.TestCase):

    def test_d1(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d1", Path(t) / "d1_x"))
        self.assertEqual(rc, 0, out)
        self.assertNotIn("No verdicts", out)
        self.assertIn("64 of 64 cells counted", out)
        self.assertIn("- spec-ext-n4: slower than no speculation", out)
        self.assertIn("- 1. depth 7 slower", out)
        self.assertIn("- 3. ngram-map-k4v within +/-2 %", out)
        self.assertRegex(out, r"- 3\. .*: holds")
        self.assertRegex(out, r"- 4\. .*: holds")
        self.assertIn("99.167 % intervals", out)
        self.assertIn("| `ngram-cache` | yes | ngram-cache: slower | yes |", out)
        self.assertIn("| `ngram-map-k4v`, drafts of 8 | no | ngram-map-k4v-m8: not shown | - |", out)
        self.assertIn(D.SPEC_START_LINE, out)
        self.assertRegex(out, r"\| 0 \| spec-mtpe-n8 \| first \| spec-mtpe-n7 \(block 0, first\) \| 40 \| \d+ "
                              r"\| 1800 \| 350\.0 \| 0\.\d+ \| 0 \|")

    def test_d2(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d2", Path(t) / "d2_x"))
        self.assertEqual(rc, 0, out)
        self.assertIn("99.167 % intervals", out)
        self.assertRegex(out, r"- 5\. .*: holds")
        self.assertRegex(out, r"- 6\. .*: holds")
        self.assertIn("Share of each ignore_eos arm's tokens, pooled", out)
        self.assertIn("- spec-mtpe-n1-cap:", out)

    def test_d3(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d3", Path(t) / "d3_x"))
        self.assertEqual(rc, 0, out)
        self.assertIn("99.375 % intervals", out)
        self.assertRegex(out, r"- 7\. .*: holds")
        self.assertRegex(out, r"- 8\. .*: holds")
        self.assertIn("| MTP depth 2 with requests in flight | at 8 only, in two of three repeats |", out)


class TheReportRefusesWhatItCannotJudge(unittest.TestCase):

    def check(self, run, **kw):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build(run, Path(t) / f"{run}_x", **kw))
        self.assertEqual(rc, 1, out)
        self.assertIn("No verdicts", out)
        self.assertNotIn("report itself failed", out)
        return out

    def test_an_incomplete_run(self):
        self.assertIn("RUN_COMPLETE", self.check("d1", complete=False))

    def test_a_pilot(self):
        self.assertIn("not a pilot", self.check("d2", pilot=True))

    def test_a_directory_under_pilot(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d3", Path(t) / "pilot" / "d3_x"))
        self.assertEqual(rc, 1)
        self.assertIn("not a pilot", out)

    def test_no_manifest_and_garbage(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(Path(t))
            self.assertEqual(rc, 1)
            self.assertIn("No verdicts", out)
            (Path(t) / "sq1").mkdir()
            (Path(t) / "sq1" / "manifest.json").write_text("{not json")
            rc, out = report(Path(t))
            self.assertEqual(rc, 1)
            self.assertIn("No verdicts", out)

    def test_a_manifest_that_differs(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            man = json.loads((d / "sq1" / "manifest.json").read_text())
            man["draft_sha256"] = "0" * 64
            (d / "sq1" / "manifest.json").write_text(json.dumps(man))
            rc, out = report(d)
        self.assertEqual(rc, 1)
        self.assertIn("drafter sha256", out)

    def test_a_crashed_speculative_arm_run_and_no_kernel_log(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", crash={("spec-mtpe-n8", 2, "first")},
                      retried={("spec-mtpe-n8", 2, "retry")})
            (d / "kernel.log").write_text("KERNEL LOG UNAVAILABLE\n")
            rc, out = report(d)
        self.assertEqual(rc, 1)
        self.assertIn("kernel log could not be read", out)

    def test_a_crashed_baseline_arm_run_and_no_kernel_log(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", crash={("baseline", 2, "first")},
                      retried={("baseline", 2, "retry")})
            (d / "kernel.log").write_text("KERNEL LOG UNAVAILABLE\n")
            rc, out = report(d)
        self.assertEqual(rc, 1)
        self.assertIn("an arm-run crashed and the kernel log could not be read", out)

    def test_an_unrecorded_end_state(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            (d / "gpu_state_after.txt").unlink()
            rc, out = report(d)
        self.assertEqual(rc, 1)
        self.assertIn("clock-state check at the end", out)

    def test_more_than_four_prompts_left_out(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d2", Path(t) / "d2_x")
            f = d / "sq1" / "baseline__rep0.json"
            r = json.loads(f.read_text())
            for row in r["rows"][:5]:
                row["predicted_n"] = 20
                row["finish_reason"] = "stop"
            f.write_text(json.dumps(r))
            rc, out = report(d)
        self.assertEqual(rc, 1)
        self.assertIn("5 prompts left out", out)


class CountingAndRetries(unittest.TestCase):

    def test_a_crash_then_its_retry_counts(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", crash={("spec-mtpe-n8", 3, "first")})
            self.assertEqual(D.retries(d, 1), [("spec-mtpe-n8", 3)])
            rd = d / "retry_spec-mtpe-n8_rep3"
            d2 = build("d1", Path(t) / "d1_y", crash={("spec-mtpe-n8", 3, "first")},
                       retried={("spec-mtpe-n8", 3, "retry")})
            self.assertFalse(rd.exists())
            self.assertEqual(D.retries(d2, 1), [])
            rc, out = report(d2)
        self.assertEqual(rc, 0, out)
        self.assertIn("64 of 64 cells counted", out)
        self.assertIn("not counted: rep3 spec-mtpe-n8 (first): crashed", out)

    def test_a_missing_file_is_retried(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d3", Path(t) / "d3_x", skip={("baseline-c8", 5)})
            self.assertEqual(D.retries(d, 1), [("baseline-c8", 5)])

    def test_a_baseline_gets_a_second_retry_and_an_mtp_arm_does_not(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x",
                      crash={("baseline", 1, "first"), ("baseline", 1, "retry"),
                             ("spec-mtpe-n7", 1, "first"), ("spec-mtpe-n7", 1, "retry")},
                      retried={("baseline", 1, "retry"), ("spec-mtpe-n7", 1, "retry")})
            self.assertEqual(D.retries(d, 2), [("baseline", 1)])

    def test_an_arm_short_of_blocks_is_not_judged(self):
        skip = {("ngram-cache", r) for r in range(5)}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d1", Path(t) / "d1_x", skip=skip))
        self.assertEqual(rc, 0, out)
        self.assertIn("- ngram-cache: 3 counted blocks, fewer than 4; not judged", out)
        self.assertIn("- 2. not scored: ngram-cache", out)

    def test_a_d2_request_with_reasoning_text_leaves_its_prompt_out_of_every_arm(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d2", Path(t) / "d2_x", reasoning={("spec-mtpe-n2", 4)})
            self.assertEqual(D.retries(d, 1), [])
            rc, out = report(d)
        self.assertEqual(rc, 0, out)
        self.assertIn("64 of 64 cells counted", out)
        self.assertIn(f"thinking off: ['{TAGS[3]}']", out)
        self.assertIn("## Decode-rate ratio to no speculation (39 prompts)", out)

    def test_five_prompts_with_reasoning_text_give_no_verdicts(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d2", Path(t) / "d2_x")
            f = d / "sq1" / "baseline-cap__rep2.json"
            r = json.loads(f.read_text())
            for row in r["rows"][:5]:
                row["reasoning_content"] = "x"
            f.write_text(json.dumps(r))
            rc, out = report(d)
        self.assertEqual(rc, 1, out)
        self.assertIn("5 prompts left out", out)

    def test_a_d3_crash_at_four_in_flight_on_both_attempts_in_two_blocks_is_failing(self):
        crash = {("spec-mtpe-n2-c4", r, a) for r in (1, 6) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            d = build("d3", Path(t) / "d3_x", crash=crash,
                      retried={("spec-mtpe-n2-c4", r, "retry") for r in (1, 6)})
            rc, out = report(d)
        self.assertEqual(rc, 0, out)
        self.assertIn("- spec-mtpe-n2-c4: failing at its level (crashes in blocks [1, 6])", out)
        self.assertIn("spec-mtpe-n2-c4: failing", out)

    def test_one_failed_block_in_d3_is_not_failing(self):
        crash = {("spec-mtpe-n2-c4", 1, a) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d3", Path(t) / "d3_x", crash=crash,
                                   retried={("spec-mtpe-n2-c4", 1, "retry")}))
        self.assertEqual(rc, 0, out)
        self.assertIn("- spec-mtpe-n2-c4: a crash that counts in blocks [1]", out)
        self.assertNotIn("failing at its level", out)

    def test_a_crash_in_two_blocks_retried_successfully_is_still_failing(self):
        # the rule counts blocks with a crash that is not a host fault, on any attempt
        crash = {("spec-mtpe-n2-c8", r, "first") for r in (2, 5)}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d3", Path(t) / "d3_x", crash=crash,
                                   retried={("spec-mtpe-n2-c8", r, "retry") for r in (2, 5)}))
        self.assertEqual(rc, 0, out)
        self.assertIn("64 of 64 cells counted", out)
        self.assertIn("- spec-mtpe-n2-c8: failing at its level", out)

    def test_a_level_arm_run_with_too_few_in_flight_does_not_count(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d3", Path(t) / "d3_x")
            f = d / "sq1" / "baseline-c8__rep2.json"
            r = json.loads(f.read_text())
            r["max_client_requests_in_flight"] = 5
            f.write_text(json.dumps(r))
            self.assertEqual(D.retries(d, 1), [("baseline-c8", 2)])

    def test_a_d3_collapse_counts_and_a_d1_collapse_does_not(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d3", Path(t) / "d3_x")
            f = d / "sq1" / "spec-mtpe-n1__rep2.json"
            r = json.loads(f.read_text())
            for row in r["rows"]:
                row["draft_n_accepted"] = 0
            f.write_text(json.dumps(r))
            rc, out = report(d)
            self.assertIn("64 of 64 cells counted", out)
            self.assertIn("collapse: rep2 spec-mtpe-n1", out)
            d1 = build("d1", Path(t) / "d1_x")
            f = d1 / "sq1" / "spec-mtpe-n7__rep2.json"
            r = json.loads(f.read_text())
            for row in r["rows"]:
                row["draft_n_accepted"] = 0
            f.write_text(json.dumps(r))
            self.assertEqual(D.retries(d1, 1), [("spec-mtpe-n7", 2)])

    def test_the_crash_rule_applies_in_d1_too(self):
        crash = {("spec-mtpe-n8", r, a) for r in (1, 6) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d1", Path(t) / "d1_x", crash=crash,
                                   retried={("spec-mtpe-n8", r, "retry") for r in (1, 6)}))
        self.assertEqual(rc, 0, out)
        self.assertIn("- spec-mtpe-n8: failing in this run (crashes in blocks [1, 6])", out)
        self.assertIn("| MTP depth 8, thinking on | yes, once | spec-mtpe-n8: failing | - |", out)

    def test_an_ignore_eos_request_short_of_512_loses_its_arm_run(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d2", Path(t) / "d2_x")
            f = d / "sq1" / "spec-mtpe-n2-cap__rep3.json"
            r = json.loads(f.read_text())
            r["rows"][7]["predicted_n"] = 511
            f.write_text(json.dumps(r))
            self.assertEqual(D.retries(d, 1), [("spec-mtpe-n2-cap", 3)])

    def test_each_registered_gate_of_an_arm_run(self):
        man = {"server_bin": "/x/llama-server", "target": f"/m/{D.A.TARGET_NAME}",
               "draft": f"/m/{D.DRAFT_NAME}", "n_prompts": 40}
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            good = json.loads((d / "sq1" / "spec-ext-n4__rep0.json").read_text())
            base = json.loads((d / "sq1" / "baseline__rep0.json").read_text())
        man["draft"] = "/m/" + D.DRAFT_NAME
        good["argv"] = D.argv_of(man, "spec-ext-n4")
        self.assertTrue(D.armrun(good, man, "d1", None)[0])

        def bad(rec, **f):
            r = json.loads(json.dumps(rec))
            r["server_log_facts"].update(f)
            return D.armrun(r, man, "d1", None)
        self.assertFalse(bad(good, spec_started=False)[0])
        self.assertFalse(bad(good, spec_stats_types=["draft-mtp"])[0])
        self.assertFalse(bad(good, spec_params={"n_max": "8", "n_min": "1", "p_min": "0", "gpu_layers": "99"})[0])
        self.assertFalse(bad(good, n_ctx_slot=8192)[0])
        base["argv"] = D.argv_of(man, "baseline")
        self.assertTrue(D.armrun(base, man, "d1", None)[0])
        self.assertFalse(bad(base, spec_lines=True)[0])
        r = json.loads(json.dumps(good))
        r["argv"] = r["argv"][:-1] + ["draft-mtp"]
        self.assertFalse(D.armrun(r, man, "d1", None)[0])
        r = json.loads(json.dumps(good))
        del r["rows"][0]["t_start"]
        self.assertFalse(D.armrun(r, man, "d1", None)[0])


class ThePredictionsAreScoredAsRegistered(unittest.TestCase):

    def run_with(self, run, **effects):
        with mock.patch.dict(EFFECT, effects), tempfile.TemporaryDirectory() as t:
            return report(build(run, Path(t) / f"{run}_x"))

    def test_k4v_outside_two_percent_fails_the_equivalence(self):
        rc, out = self.run_with("d1", **{"ngram-map-k4v-m8": 1.03})
        self.assertRegex(out, r"- 3\. .*: fails")

    def test_depth_7_outside_its_range_fails(self):
        rc, out = self.run_with("d1", **{"spec-mtpe-n7": 0.94})
        self.assertRegex(out, r"- 1\. .*: fails")
        rc, out = self.run_with("d1", **{"spec-mtpe-n7": 0.80})
        self.assertRegex(out, r"- 1\. .*: fails")

    def test_the_drafter_outside_its_range_fails(self):
        rc, out = self.run_with("d1", **{"spec-ext-n4": 0.65})
        self.assertRegex(out, r"- 4\. .*: fails")

    def test_d2_compares_each_mode_with_its_own_baseline(self):
        rc, out = self.run_with("d2")
        self.assertIn("| spec-mtpe-n1-cap | baseline-cap | 8 |", out)
        self.assertIn("| spec-mtpe-n4 | baseline | 8 |", out)

    def test_d2_depth_4_above_depth_2_fails_prediction_6(self):
        rc, out = self.run_with("d2", **{"spec-mtpe-n4": 1.40})
        self.assertRegex(out, r"- 6\. .*: fails")

    def test_d2_depth_4_between_depths_1_and_2_holds_prediction_6(self):
        # below depth 2 (1.35), above depth 1 (1.30): only the depth-2 comparison holds
        rc, out = self.run_with("d2", **{"spec-mtpe-n4": 1.33})
        self.assertRegex(out, r"- 6\. .*: holds")

    def test_d3_depth_2_not_faster_at_one_fails_prediction_7(self):
        rc, out = self.run_with("d3", **{"spec-mtpe-n2": 1.0})
        self.assertRegex(out, r"- 7\. .*: fails")

    def test_the_range_is_d_predictions_output(self):
        import d_predictions as P
        text, _ = P.read_source(None)
        f = P.parse(text)
        lo, hi = P.ratio_range(f["k0"], f["k1"], 7)
        self.assertEqual((round(lo, 2), round(hi, 2)), D.P1_RANGE)


class TheFullLoadWindow(unittest.TestCase):

    def test_one_in_flight_is_the_whole_arm_run(self):
        rows = [{"t_start": 0.0, "t_end": 2.0, "predicted_n": 100, "predicted_ms": 1900.0},
                {"t_start": 2.0, "t_end": 5.0, "predicted_n": 200, "predicted_ms": 2900.0}]
        self.assertAlmostEqual(D.full_load_rate(rows), 300 / 5.0)
        self.assertAlmostEqual(D.whole_rate(rows), 300 / 5.0)

    def test_two_in_flight_stops_when_the_first_worker_goes_idle(self):
        # last request sent at 4; the first response after it is at 6, when
        # the request sent at 3 is half way through its 4 s decode window
        rows = [{"t_start": 0.0, "t_end": 3.0, "predicted_n": 300, "predicted_ms": 3000.0},
                {"t_start": 0.0, "t_end": 4.0, "predicted_n": 400, "predicted_ms": 4000.0},
                {"t_start": 3.0, "t_end": 8.0, "predicted_n": 400, "predicted_ms": 4000.0},
                {"t_start": 4.0, "t_end": 6.0, "predicted_n": 200, "predicted_ms": 2000.0}]
        self.assertAlmostEqual(D.full_load_rate(rows), (300 + 400 + 200 + 400 * 0.5) / 6.0)
        self.assertAlmostEqual(D.whole_rate(rows), 1300 / 8.0)


class TheLogsDraftingAgreesWithTheRows(unittest.TestCase):

    def test_a_real_phase_a_arm_run(self):
        d = ROOT / "results" / "a_20261205_144004" / "sq1"
        r = json.loads((d / "spec-mtpe-n2__rep0.json").read_text())
        r["_dir"] = str(d)
        got = D.log_drafting(r, 1)
        self.assertEqual(got["lines"], len(r["rows"]) + 1)
        self.assertEqual(got["drafted"], sum(x["draft_n"] for x in r["rows"]))
        self.assertEqual(got["accepted"], sum(x["draft_n_accepted"] for x in r["rows"]))
        self.assertEqual(len(got["pos"]), 2)

    def test_the_warm_up_of_n_requests_is_left_out(self):
        line = ("I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    {c}     1    {c}, "
                "#gen drafts =    1, #acc drafts =    1, #gen tokens =   {g}, #acc tokens =   {a}, "
                "#mean acc len = 1.5, #acc rate/pos = (0.500)\n")
        p = Path(scratch())
        (p / "x.log").write_text(line.format(c=10, g=20, a=5) + line.format(c=20, g=40, a=10)
                                 + line.format(c=50, g=100, a=25))
        got = D.log_drafting({"_dir": str(p), "server_log": "x.log"}, 2)
        self.assertEqual((got["steps"], got["drafted"], got["accepted"]), (30, 60, 15))


class ThePinnedDrafter(unittest.TestCase):

    def test_script_report_and_registration_agree(self):
        s = (ROOT / "bench" / "fetch_drafter.sh").read_text()
        self.assertIn(f"SHA256={D.DRAFT_SHA256}\n", s)
        self.assertIn(f"SIZE={D.DRAFT_BYTES}\n", s)
        self.assertIn("REV=1c0b5292de5ccd62235595d1557c0d70d46c3d9d\n", s)
        reg = (ROOT / "PREREGISTRATION.md").read_text()
        self.assertIn(D.DRAFT_SHA256, reg)
        self.assertIn(f"{D.DRAFT_BYTES:,}", reg)

    def test_the_driver_reads_the_script(self):
        d = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn("DRAFT_SHA=$(sed -n 's/^SHA256=//p' bench/fetch_drafter.sh)", d)
        self.assertRegex(d, r'\[ "\$\(cut -d\' \' -f1 "\$DRAFT\.sha256ok" 2>/dev/null\)" = "\$DRAFT_SHA" \]')


class TheDriverRunsTheRegisteredRuns(unittest.TestCase):

    def test_arms_and_seeds(self):
        d = (ROOT / "bench" / "run_d.sh").read_text()
        for run, R in D.RUNS.items():
            m = re.search(rf"^  {run}\) SEED=(\d+)\n      ARMS=([^\s;]+)", d, re.M)
            self.assertIsNotNone(m, run)
            self.assertEqual(int(m.group(1)), R["seed"])
            self.assertEqual(m.group(2).split(","), R["arms"])
        self.assertIn("RUN_ENV=(BENCH_THINK=off BENCH_HARDCAP_SUFFIX=-cap)", d)

    def test_the_square_then_two_retry_rounds(self):
        d = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn('BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"', d)
        # each run's blocks are the report's
        self.assertIn("RUN_ENV=()\nREPEATS=8\ncase $RUN in", d)
        self.assertEqual(D.RUNS["e1"]["repeats"], 10)
        self.assertIn("  e1) SEED=20261213\n      ARMS=", d)
        self.assertRegex(d, r"\n      REPEATS=10 ;;\n")
        self.assertTrue(all(R["repeats"] == 8 for r, R in D.RUNS.items() if r.startswith("d")))
        # d1 to d3 keep the default 8: no branch before e1's sets REPEATS
        block = d[d.index("case $RUN in"):d.index("  e1) SEED=")]
        self.assertNotIn("REPEATS=", block)
        self.assertIn("    retry_round 1 retry\n    retry_round 2 retry2\n    retries_ran ;;", d)
        self.assertIn('python3 analysis/d_report.py --retries "$n" "$OUT"', d)

    def test_the_state_check_before_and_after(self):
        d = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn('expect_state "$PRE/gpu_state.txt" "before the run"', d)
        self.assertLess(d.index('expect_state "$OUT/gpu_state_after.txt" "at the end"'),
                        d.index('date -Iseconds > "$OUT/RUN_COMPLETE"'))


# ============================================================= after the reviews ===
def edit(f: Path, fn):
    r = json.loads(f.read_text())
    fn(r)
    f.write_text(json.dumps(r))


def sentinel_interval(m, se, df, level):
    # the half-width is the level itself, so an estimate shows which level was used
    return m - level, m + level


def verdicts(run, est, fail=None, p6=None, ia=None, crashing=None):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        D.print_verdicts(run, {"est": est, "p6": p6, "ia": ia or {}, "crashing": crashing or {}},
                         fail or {})
    return buf.getvalue()


def E(r, lo, hi, lo90=None, hi90=None, blocks=8):
    m = math.log(r)
    return {"m": m, "lo": lo, "hi": hi, "lo90": lo if lo90 is None else lo90,
            "hi90": hi if hi90 is None else hi90, "blocks": blocks}


class TheLevelsAreTheRegisteredOnes(unittest.TestCase):

    def test_d1_d2_ratio_and_prediction_6(self):
        for run, n in (("d1", 6), ("d2", 6)):
            with tempfile.TemporaryDirectory() as t:
                data, _ = D.load(build(run, Path(t) / f"{run}_x"))
                use = [x["tag"] for x in next(iter(data["cells"].values()))["rows"]]
                with mock.patch.object(D.A, "interval", sentinel_interval), \
                        contextlib.redirect_stdout(io.StringIO()):
                    v = D.read_d12(run, data, use, 1 - 0.05 / n, {})
            for a, e in v["est"].items():
                self.assertAlmostEqual(e["hi"] - e["m"], 1 - 0.05 / n, msg=a)
                self.assertAlmostEqual(e["hi90"] - e["m"], 0.90, msg=a)
            if run == "d2":
                self.assertAlmostEqual(v["p6"]["hi"] - v["p6"]["m"], 0.90)

    def test_d3(self):
        with tempfile.TemporaryDirectory() as t:
            data, _ = D.load(build("d3", Path(t) / "d3_x"))
            with mock.patch.object(D.A, "interval", sentinel_interval), \
                    contextlib.redirect_stdout(io.StringIO()):
                v = D.read_d3(data, 1 - 0.05 / 8, {}, [])
        for a, e in list(v["est"].items()) + list(v["ia"].items()):
            self.assertAlmostEqual(e["hi"] - e["m"], 1 - 0.05 / 8, msg=a)

    def test_printed_exactly(self):
        self.assertEqual(D.pct(1 - 0.05 / 8), "99.375")
        self.assertEqual(D.pct(1 - 0.05 / 6), "99.167")


class EachClauseOfEachPrediction(unittest.TestCase):

    def test_tost_uses_the_90_interval(self):
        self.assertRegex(verdicts("d1", {"ngram-map-k4v-m8": E(1.0, -0.03, 0.03, -0.01, 0.01)}),
                         r"- 3\. .*: holds")

    def test_point_estimates_print_four_decimals_and_are_judged_rounded(self):
        out = verdicts("d1", {"spec-mtpe-n7": E(0.9104, -0.3, -0.01), "spec-ext-n4": E(0.6049, -1.5, -0.5)})
        self.assertIn("point estimate 0.910400 (rounds to 0.91) within 0.82 to 0.91: holds", out)
        self.assertIn("point estimate 0.604900 (rounds to 0.60) within 0.25 to 0.6: holds", out)
        out = verdicts("d1", {"spec-mtpe-n7": E(0.9151, -0.3, -0.01), "spec-ext-n4": E(0.6051, -1.5, -0.5)})
        self.assertIn("point estimate 0.915100 (rounds to 0.92) within 0.82 to 0.91: fails", out)
        self.assertIn("point estimate 0.605100 (rounds to 0.61) within 0.25 to 0.6: fails", out)

    def test_the_edges_round_half_up(self):
        # Python's round(0.815, 2) is 0.81; the registration's rounding is half up
        for x, holds in ((0.8149, False), (0.8150, True), (0.9149, True), (0.9150, False)):
            out = verdicts("d1", {"spec-mtpe-n7": E(x, -0.3, -0.01)})
            self.assertIn(f"point estimate {x:.6f} (rounds to {D.round2(x)}) within 0.82 to 0.91: "
                          f"{'holds' if holds else 'fails'}", out)
        for x, holds in ((0.2449, False), (0.2450, True), (0.6049, True), (0.6050, False)):
            out = verdicts("d1", {"spec-ext-n4": E(x, -1.5, -0.5)})
            self.assertIn(f"point estimate {x:.6f} (rounds to {D.round2(x)}) within 0.25 to 0.6: "
                          f"{'holds' if holds else 'fails'}", out)
        self.assertEqual(str(D.round2(0.815)), "0.82")
        self.assertEqual(str(D.round2(0.245)), "0.25")

    def test_the_printed_estimate_is_on_the_same_side_of_the_boundary(self):
        # a float just below 0.815 must not print as 0.8150 beside "rounds to 0.81"
        for x, shown, r in ((0.8149996, "0.814999", "0.81"), (0.8150004, "0.815000", "0.82"),
                            (0.6049999, "0.604999", "0.60")):
            self.assertEqual((D.estimate_text(x), str(D.round2(x))), (shown, r))
        out = verdicts("d1", {"spec-mtpe-n7": E(0.8149996, -0.3, -0.01)})
        self.assertIn("point estimate 0.814999 (rounds to 0.81) within 0.82 to 0.91: fails", out)

    def test_p1_needs_slower(self):
        self.assertRegex(verdicts("d1", {"spec-mtpe-n7": E(0.86, -0.3, 0.01)}), r"- 1\. .*: fails")

    def test_p4_needs_slower(self):
        self.assertRegex(verdicts("d1", {"spec-ext-n4": E(0.40, -1.5, 0.01)}), r"- 4\. .*: fails")

    def test_p5_needs_both(self):
        out = verdicts("d2", {"spec-mtpe-n1-cap": E(1.3, 0.1, 0.4), "spec-mtpe-n2-cap": E(1.0, -0.1, 0.1)})
        self.assertRegex(out, r"- 5\. .*: fails")

    def test_p6_is_not_scored_without_four_common_blocks(self):
        est = {"spec-mtpe-n2-cap": E(1.3, 0.1, 0.4), "spec-mtpe-n4-cap": E(1.1, 0.01, 0.2)}
        self.assertIn("- 6. not scored", verdicts("d2", est, p6=None))
        self.assertIn("- 6. not scored", verdicts("d2", est, p6={"m": -0.2, "hi": -0.1, "blocks": 3}))
        self.assertRegex(verdicts("d2", est, p6={"m": -0.2, "hi": -0.1, "blocks": 4}), r"- 6\. .*: holds")

    def test_p7_needs_both(self):
        out = verdicts("d3", {"spec-mtpe-n1": E(1.0, -0.1, 0.1), "spec-mtpe-n2": E(1.3, 0.1, 0.4),
                              "spec-mtpe-n2-c8": E(1.0, -0.1, 0.1)},
                       ia={"spec-mtpe-n2-c8": E(0.8, -0.4, -0.1)})
        self.assertRegex(out, r"- 7\. .*: fails")

    def test_a_failing_arm_is_not_scored(self):
        out = verdicts("d3", {"spec-mtpe-n1": E(1.3, 0.1, 0.4), "spec-mtpe-n2": E(1.3, 0.1, 0.4),
                              "spec-mtpe-n2-c8": E(1.0, -0.1, 0.1)},
                       fail={"spec-mtpe-n2": [1, 4]}, ia={"spec-mtpe-n2-c8": E(0.8, -0.4, -0.1)})
        self.assertIn("- 7. not scored", out)
        self.assertIn("- 8. not scored", out)

    def test_a_crashing_arm_is_not_scored(self):
        out = verdicts("d3", {"spec-mtpe-n1": E(1.3, 0.1, 0.4), "spec-mtpe-n2": E(1.3, 0.1, 0.4),
                              "spec-mtpe-n2-c8": E(1.0, -0.1, 0.1)},
                       ia={"spec-mtpe-n2-c8": E(0.8, -0.4, -0.1)}, crashing={"spec-mtpe-n2-c8": [2, 3]})
        self.assertRegex(out, r"- 7\. .*: holds")
        self.assertIn("- 8. not scored", out)
        self.assertIn("- spec-mtpe-n2-c8: crashing at its level, cause not separable from the host", out)

    def test_four_blocks_are_judged(self):
        out = verdicts("d1", {"ngram-cache": E(0.8, -0.4, -0.1, blocks=4)})
        self.assertRegex(out, r"- 2\. ngram-cache slower: holds")
        self.assertIn("| `ngram-cache` | yes | ngram-cache: slower | yes |", out)
        out = verdicts("d1", {"ngram-cache": E(0.8, -0.4, -0.1, blocks=3)})
        self.assertIn("| `ngram-cache` | yes | ngram-cache: not judged | - |", out)

    def test_faster_where_qwen36_was_slower_is_the_opposite(self):
        self.assertIn("| `ngram-cache` | yes | ngram-cache: faster | no, the opposite |",
                      verdicts("d1", {"ngram-cache": E(1.2, 0.1, 0.3)}))

    def test_an_interaction_needs_four_blocks_and_both_arms_judged(self):
        est = {"spec-mtpe-n2": E(1.3, 0.1, 0.4), "spec-mtpe-n2-c8": E(1.0, -0.1, 0.1)}
        self.assertIn("- interaction spec-mtpe-n2-c8: below 1",
                      verdicts("d3", est, ia={"spec-mtpe-n2-c8": E(0.8, -0.4, -0.1)}))
        self.assertIn("- interaction spec-mtpe-n2-c8: not judged",
                      verdicts("d3", est, ia={"spec-mtpe-n2-c8": E(0.8, -0.4, -0.1, blocks=3)}))
        self.assertIn("- interaction spec-mtpe-n2-c8: not judged",
                      verdicts("d3", {"spec-mtpe-n2-c8": E(1.0, -0.1, 0.1)},
                               ia={"spec-mtpe-n2-c8": E(0.8, -0.4, -0.1)}))
        self.assertIn("- interaction spec-mtpe-n2-c4: not judged", verdicts("d3", est))

    def test_requests_in_flight_are_set_beside_qwen36_at_eight_only(self):
        out = verdicts("d3", {"spec-mtpe-n2": E(0.8, -0.4, -0.1), "spec-mtpe-n2-c4": E(0.8, -0.4, -0.1),
                              "spec-mtpe-n2-c8": E(0.8, -0.4, -0.1), "spec-mtpe-n1-c8": E(1.2, 0.1, 0.3)})
        self.assertIn("| MTP depth 2 with requests in flight | at 8 only, in two of three repeats | spec-mtpe-n2: slower; "
                      "spec-mtpe-n2-c4: slower; spec-mtpe-n2-c8: slower; spec-mtpe-n1-c8: faster | yes |", out)


class WhatIsComparedWithWhat(unittest.TestCase):

    def test_d1_against_both_baselines(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            for rep in range(8):
                edit(d / "sq1" / f"baseline-b__rep{rep}.json",
                     lambda r: [x.update(predicted_ms=x["predicted_ms"] / 1.10) for x in r["rows"]])
            rc, out = report(d)
        m = re.search(r"\| ngram-map-k4v-m8 \| baseline, baseline-b \| 8 \| ([\d.]+) \|", out)
        self.assertIsNotNone(m, out)
        self.assertAlmostEqual(float(m.group(1)), 1 / math.sqrt(1.10), delta=0.01)

    def test_d3_references_and_full_load_measure(self):
        with tempfile.TemporaryDirectory() as t:
            data, _ = D.load(build("d3", Path(t) / "d3_x"))
            with contextlib.redirect_stdout(io.StringIO()):
                v = D.read_d3(data, 1 - 0.05 / 8, {}, [])
        cells = data["cells"]

        def lr(a, b):
            xs = [math.log(D.full_load_rate(cells[(r, a)]["rows"]) / D.full_load_rate(cells[(r, b)]["rows"]))
                  for r in range(8)]
            return sum(xs) / len(xs)
        for a, b in D.D3_RATIOS:
            self.assertAlmostEqual(v["est"][a]["m"], lr(a, b), places=9, msg=a)
        self.assertAlmostEqual(v["ia"]["spec-mtpe-n2-c8"]["m"],
                               lr("spec-mtpe-n2-c8", "baseline-c8") - lr("spec-mtpe-n2", "baseline"), places=9)
        self.assertEqual(D.D3_RATIOS, [("spec-mtpe-n2", "baseline"), ("spec-mtpe-n2-c4", "baseline-c4"),
                                       ("spec-mtpe-n2-c8", "baseline-c8"), ("spec-mtpe-n1", "baseline"),
                                       ("spec-mtpe-n1-c8", "baseline-c8")])
        self.assertEqual(D.D3_INTERACTIONS, [("spec-mtpe-n2-c4", "spec-mtpe-n2"),
                                             ("spec-mtpe-n2-c8", "spec-mtpe-n2"),
                                             ("spec-mtpe-n1-c8", "spec-mtpe-n1")])


class TheCommonPromptSet(unittest.TestCase):

    def test_d2_a_prompt_left_out_in_ignore_eos_mode_is_left_out_of_free_stop(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d2", Path(t) / "d2_x")
            edit(d / "sq1" / "spec-mtpe-n1-cap__rep0.json", lambda r: r["rows"][9].update(finish_reason="abort"))
            rc, out = report(d)
        self.assertIn(f"['{TAGS[9]}']", out)
        self.assertIn("## Decode-rate ratio to no speculation (39 prompts)", out)

    def test_four_left_out_still_get_verdicts(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d2", Path(t) / "d2_x")
            edit(d / "sq1" / "baseline__rep0.json",
                 lambda r: [x.update(predicted_n=20, finish_reason="stop") for x in r["rows"][:4]])
            rc, out = report(d)
        self.assertEqual(rc, 0, out)


class Xid109(unittest.TestCase):
    """A real Xid 109 line from this host, against a synthetic run's servers."""

    LINE = (FIX / "kernel_xid109.log").read_text()

    def kernel(self, pids):
        return "".join(self.LINE.replace("pid=2796053", f"pid={p}") for p in pids)

    def run_with(self, run, arm, blocks, *, code=None, base_too=False):
        crash = {(arm, r, a) for r in blocks for a in ("first", "retry")}
        retried = {(arm, r, "retry") for r in blocks}
        with tempfile.TemporaryDirectory() as t:
            d = build(run, Path(t) / f"{run}_x", crash=crash, retried=retried)
            pids = [pid_of(run, arm, r) for r in blocks]
            text = self.kernel(pids)
            if code is not None:
                text = text.replace("): 109,", f"): {code},")
            if base_too:
                edit(d / "sq1" / "baseline-c4__rep5.json",
                     lambda r: r.update(crashed={"tag": "x", "error": "RemoteDisconnected"}, server_pid=7777))
                text += self.kernel([7777])
            (d / "kernel.log").write_text(text)
            return report(d)

    def test_the_fixture_is_the_registered_code(self):
        self.assertRegex(self.LINE, r"Xid \(PCI:[^)]*\): 109, pid=\d+")

    def test_d1_depth_8_with_xid_109_in_two_blocks_is_crashing(self):
        rc, out = self.run_with("d1", "spec-mtpe-n8", (1, 6))
        self.assertEqual(rc, 0, out)
        self.assertIn("[Xid 109 against its server]", out)
        self.assertNotIn("host fault", out)
        self.assertIn("- spec-mtpe-n8: crashing in this run, cause not separable from the host", out)
        self.assertIn("spec-mtpe-n8: crashing, cause not separable from the host | - |", out)

    def test_d2_too(self):
        rc, out = self.run_with("d2", "spec-mtpe-n2-cap", (1, 6))
        self.assertEqual(rc, 0, out)
        self.assertIn("- spec-mtpe-n2-cap: crashing in this run", out)
        self.assertIn("- 5. not scored", out)

    def test_d3_xid_109_in_two_blocks_is_crashing_at_that_level(self):
        rc, out = self.run_with("d3", "spec-mtpe-n2-c4", (1, 6))
        self.assertEqual(rc, 0, out)
        self.assertIn("- spec-mtpe-n2-c4: crashing at its level, cause not separable from the host", out)
        self.assertNotIn("failing at its level", out)

    def test_d3_not_when_the_baseline_at_that_level_has_one(self):
        rc, out = self.run_with("d3", "spec-mtpe-n2-c4", (1, 6), base_too=True)
        self.assertNotIn("crashing at that level", out)

    def test_d3_not_in_one_block(self):
        rc, out = self.run_with("d3", "spec-mtpe-n2-c4", (1,))
        self.assertNotIn("crashing at that level", out)

    def test_d3_another_code_is_failing(self):
        rc, out = self.run_with("d3", "spec-mtpe-n2-c4", (1, 6), code=13)
        self.assertIn("- spec-mtpe-n2-c4: failing at its level", out)


class TheReportsGates(unittest.TestCase):

    def counted_after(self, run, arm, rep, fn):
        with tempfile.TemporaryDirectory() as t:
            d = build(run, Path(t) / f"{run}_x")
            edit(d / "sq1" / f"{arm}__rep{rep}.json", fn)
            return (arm, rep) not in D.retries(d, 1)

    def test_low_but_not_collapsed_acceptance_counts(self):
        self.assertTrue(self.counted_after("d1", "spec-mtpe-n7", 2,
                        lambda r: [x.update(draft_n=100, draft_n_accepted=5) for x in r["rows"]]))

    def test_other_libraries_do_not_count(self):
        self.assertFalse(self.counted_after("d1", "spec-mtpe-n7", 2,
                         lambda r: r.update(server_lib_sha256={"libllama.so": "m" * 64})))

    def test_other_mapped_libraries_do_not_count(self):
        self.assertFalse(self.counted_after("d1", "spec-mtpe-n7", 2, lambda r: r.update(
            server_mapped={"/usr/lib/libcuda.so.1": {"size": 1, "sha256": "d" * 64}})))
        self.assertFalse(self.counted_after("d1", "spec-mtpe-n7", 2,
                         lambda r: r.update(server_mapped={"error": "unreadable"})))

    def test_39_rows_do_not_count(self):
        self.assertFalse(self.counted_after("d1", "spec-mtpe-n7", 2, lambda r: r["rows"].pop()))

    def test_a_parameter_missing_from_the_log_does_not_count(self):
        self.assertFalse(self.counted_after("d1", "spec-mtpe-n7", 2,
                         lambda r: r["server_log_facts"]["spec_params"].pop("n_max")))

    def test_another_commit_does_not_count(self):
        self.assertFalse(self.counted_after("d1", "spec-mtpe-n7", 2,
                         lambda r: r["server_identity"].update(commit="deadbeef0")))

    def test_other_vcpus_do_not_count(self):
        self.assertFalse(self.counted_after("d1", "spec-mtpe-n7", 2, lambda r: r.update(cpus_allowed="8-15")))

    def test_a_null_token_count_does_not_crash_the_report(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            edit(d / "sq1" / "spec-mtpe-n7__rep2.json", lambda r: r["rows"][0].update(predicted_n=None))
            rc, out = report(d)
        self.assertNotIn("report itself failed", out)
        self.assertIn("not counted: rep2 spec-mtpe-n7 (first): a request with no tokens", out)

    def no_verdicts(self, d):
        rc, out = report(d)
        self.assertEqual(rc, 1, out)
        self.assertIn("No verdicts", out)
        self.assertNotIn("report itself failed", out)
        return out

    def test_a_retry_with_another_setting(self):
        for k, v in (("think", "off"), ("order_mode", "williams")):
            with self.subTest(k=k), tempfile.TemporaryDirectory() as t:
                d = build("d1", Path(t) / "d1_x", crash={("spec-mtpe-n8", 3, "first")},
                          retried={("spec-mtpe-n8", 3, "retry")})
                edit(d / "retry_spec-mtpe-n8_rep3" / "manifest.json", lambda m: m.update({k: v}))
                self.no_verdicts(d)

    def test_a_retry_that_hashed_another_target(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", crash={("spec-mtpe-n8", 3, "first")},
                      retried={("spec-mtpe-n8", 3, "retry")})
            edit(d / "retry_spec-mtpe-n8_rep3" / "manifest.json", lambda m: m.update(target_sha256="0" * 64))
            self.assertIn("hashed another target than sq1", self.no_verdicts(d))

    def test_a_model_change_in_a_retrys_run_failed(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", crash={("spec-mtpe-n8", 3, "first")},
                      retried={("spec-mtpe-n8", 3, "retry")})
            rd = d / "retry_spec-mtpe-n8_rep3"
            (rd / "RUN_COMPLETE.json").unlink()
            (rd / "RUN_FAILED.json").write_text(json.dumps(
                {"problems": ["a model file changed while the matrix ran: x"]}))
            self.assertIn("retry_spec-mtpe-n8_rep3: a model file changed", self.no_verdicts(d))

    def test_a_target_not_the_registered_one(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            edit(d / "sq1" / "manifest.json", lambda m: m["target_files"][1].update(sha256="0" * 64))
            self.assertIn("target files hash to", self.no_verdicts(d))

    def test_a_square_not_williams(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            edit(d / "sq1" / "manifest.json", lambda m: m.update(order_mode="cyclic"))
            self.no_verdicts(d)

    def test_env_names_another_run(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            (d / "env.txt").write_text((d / "env.txt").read_text().replace("run: d1 ", "run: d2 "))
            self.no_verdicts(d)

    def test_a_model_change_in_run_failed(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            (d / "sq1" / "RUN_COMPLETE.json").unlink()
            (d / "sq1" / "RUN_FAILED.json").write_text(json.dumps(
                {"problems": ["a model file changed while the matrix ran"]}))
            self.no_verdicts(d)

    def test_undecodable_bytes_in_the_kernel_log_and_env(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            (d / "kernel.log").write_bytes(b"-- No entries --\n\xff\xfe\n")
            (d / "env.txt").write_bytes((d / "env.txt").read_bytes() + b"\xff\n")
            rc, out = report(d)
        self.assertEqual(rc, 0, out)


class TheReportDescribes(unittest.TestCase):

    def test_no_nan_anywhere(self):
        for run in ("d1", "d2", "d3"):
            with self.subTest(run=run), tempfile.TemporaryDirectory() as t:
                d = build(run, Path(t) / f"{run}_x")
                if run == "d1":
                    for rep in range(8):
                        edit(d / "sq1" / f"ngram-mod-n24__rep{rep}.json",
                             lambda r: [x.update(draft_n=0, draft_n_accepted=0) for x in r["rows"]])
                rc, out = report(d)
            self.assertEqual(rc, 0, out)
            self.assertNotIn("nan", out.lower())

    def test_acceptance_by_position_for_mtp_only(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d1", Path(t) / "d1_x"))
        self.assertRegex(out, r"\| ngram-cache \| [^\n]* \| responses, n - 1 - accepted \| - \|\n")
        self.assertRegex(out, r"\| spec-ext-n4 \| [^\n]* \| responses, n - 1 - accepted \| - \|\n")
        self.assertRegex(out, r"\| spec-mtpe-n7 \| \d+ \| \d+ \| [\d.]+ \| - \| - \| [^\n]* \| log, per request "
                              r"\(0 of 8 logs\) \| - \|\n")

    def test_d3_describes_the_window_memory_and_length(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d3", Path(t) / "d3_x"))
        self.assertEqual(rc, 0, out)
        self.assertIn("share of its tokens interpolated", out)
        m = re.search(r"share of its tokens interpolated[^\n]*\n(?:- [^\n]*\n)*?- spec-mtpe-n2-c8: ([^\n]*)", out)
        self.assertIsNotNone(m, out)
        shares = [float(x.split()[0]) for x in m.group(1).split(", ")]
        self.assertEqual(len(shares), 8)
        self.assertTrue(all(0 < x < 0.5 for x in shares), shares)
        self.assertIn("- baseline: 0.000 (1.00)", out)
        # baseline is the first arm: its arm-runs start ten minutes apart, block by block
        self.assertRegex(out, r"Peak GPU memory[^\n]*\n- baseline: 30000, 29400, 28800,")
        self.assertIn("## Generated length against no speculation", out)
        self.assertIn("99.375 % intervals", out)

    def test_a_failing_arm_with_no_estimate_is_still_reported_failing(self):
        crash = {("spec-mtpe-n2-c8", r, a) for r in range(8) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d3", Path(t) / "d3_x", crash=crash,
                                   retried={("spec-mtpe-n2-c8", r, "retry") for r in range(8)}))
        self.assertEqual(rc, 0, out)
        self.assertIn("- spec-mtpe-n2-c8: failing at its level", out)
        self.assertIn("spec-mtpe-n2-c8: failing", out[out.index("table of conditions"):])
        self.assertIn("- 8. not scored", out)

    def test_preceded_by_is_the_order_things_ran(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", crash={("spec-mtpe-n8", 3, "first")},
                      retried={("spec-mtpe-n8", 3, "retry")})
            rc, out = report(d)
        # block 1's first arm follows block 0's last; the retry follows the square's last
        self.assertRegex(out, r"\| 1 \| baseline \| first \| spec-ext-n4 \(block 0, first\) \|")
        self.assertRegex(out, r"\| 0 \| baseline \| first \| - \|")
        self.assertRegex(out, r"\| 3 \| spec-mtpe-n8 \| retry \| spec-ext-n4 \(block 7, first\) \|")


class TheRunnersCrashGate(unittest.TestCase):

    def run_gate(self, gate_behaviour):
        m = load(**DRIVER_ENV)
        out = Path(scratch())
        seen = {}
        order = []

        def run_arm(arm, rep):
            return {"arm": arm, "repeat": rep, "server_pid": 4242, "rows": [],
                    "server_log": f"server_logs/{arm}__rep{rep}.log",
                    "crashed": {"tag": "__startup__", "error": "x"}}

        def fake_run(argv, **kw):
            seen["record_on_disk"] = (out / "baseline__rep0.json").exists()
            seen["pid"] = json.loads((out / "baseline__rep0.json").read_text()).get("server_pid")
            return gate_behaviour()
        real_write = Path.write_text

        def spy(self_, *a, **k):
            order.append(self_.name)
            return real_write(self_, *a, **k)
        with mock.patch.object(m, "OUT", out), mock.patch.object(m, "run_arm", run_arm), \
                mock.patch.object(m, "REPEATS", 1), mock.patch.object(m, "ORDER_MODE", "cyclic"), \
                mock.patch.object(m, "nvidia_smi", lambda: ""), \
                mock.patch.object(m, "CRASH_GATE", ["gate"]), \
                mock.patch.object(m.subprocess, "run", fake_run), \
                mock.patch.object(Path, "write_text", spy), \
                mock.patch.dict(os.environ, {"BENCH_ARMS": "baseline,baseline-b"}), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                m.main()
                rc = 0
            except SystemExit as e:
                rc = e.code
            except Exception as e:                       # noqa: BLE001 - a raise is what is tested
                rc = f"raised {type(e).__name__}"
        return rc, out, seen, order

    def test_the_record_is_on_disk_before_the_gate_runs(self):
        rc, out, seen, order = self.run_gate(lambda: m_completed(1))
        self.assertTrue(seen["record_on_disk"])
        self.assertEqual(seen["pid"], 4242)

    def test_a_gate_that_times_out_or_cannot_start_is_a_failure(self):
        import subprocess as sp
        for exc in (sp.TimeoutExpired("gate", 120), OSError("no such file")):
            with self.subTest(exc=type(exc).__name__):
                def boom(exc=exc):
                    raise exc
                rc, out, seen, order = self.run_gate(boom)
                self.assertEqual(rc, 3)
                self.assertTrue((out / "CRASH_GATE_FAILED").exists())
                g = json.loads((out / "baseline__rep0.json").read_text())["crash_gate"]
                self.assertEqual(g["returncode"], -1)
                self.assertIn(type(exc).__name__, g["error"])

    def test_the_marker_is_written_before_run_failed(self):
        rc, out, seen, order = self.run_gate(lambda: m_completed(1))
        self.assertEqual(rc, 3)
        self.assertIn("CRASH_GATE_FAILED", order)
        self.assertIn("RUN_FAILED.json", order)
        self.assertLess(order.index("CRASH_GATE_FAILED"), order.index("RUN_FAILED.json"))


def m_completed(rc):
    import subprocess as sp
    return sp.CompletedProcess(["gate"], rc, "out", "")


class TheRunnerByBehaviour(unittest.TestCase):

    def test_validate_run_reports_a_type_that_did_not_start(self):
        m = load(**DRIVER_ENV)
        res = {"arm": "spec-mtpe-n7", "repeat": 0, "rows": [], "teardown": {"settled": True},
               "server_identity": {"model_path": "/dev/null"},
               "server_log_facts": {"spec_started": False, "n_slots": 1, "n_ctx_slot": 16384}}
        probs = m.validate_run(Path(scratch()), ["spec-mtpe-n7"], 1, [res])
        self.assertTrue(any("does not show 'draft-mtp'" in p_ for p_ in probs), probs)

    def test_a_load_pilot_run_reads_facts_first_and_completes(self):
        m = load(**{**DRIVER_ENV, "BENCH_LOAD_PILOT": "on"})
        out = Path(scratch())
        log = (FIX / "spec-mtpe-n2-c4.log").read_text().splitlines(keepends=True)
        log.insert(-1, "0.14.000.000 I slot launch_slot_: id 0 | task 0 | processing task\n")

        def run_arm(arm, rep):
            (out / "server_logs").mkdir(exist_ok=True)
            (out / "server_logs" / f"{arm}__rep{rep}.log").write_text("".join(log))
            m.TEARDOWN[(arm, rep)] = {"settled": True}
            return {"arm": arm, "repeat": rep, "server_pid": 7, "server_log": f"server_logs/{arm}__rep{rep}.log",
                    "rows": [{"tag": t_, "predicted_n": 64, "finish_reason": "length", "thinking_suppressed": True,
                              "drafted_any": True} for t_, _, _ in m.PROMPTS],
                    "crashed": None, "wall_s": 1.0, "aggregate": {"tok_s": 9.0}, "aggregate_tok_s": 9.0,
                    "wall_clock": {}, "max_client_requests_in_flight": 0, "concurrency": 4,
                    "server_identity": {"model_path": "/dev/null"}}
        with mock.patch.object(m, "OUT", out), mock.patch.object(m, "run_arm", run_arm), \
                mock.patch.object(m, "REPEATS", 1), mock.patch.object(m, "ORDER_MODE", "cyclic"), \
                mock.patch.object(m, "nvidia_smi", lambda: ""), \
                mock.patch.dict(os.environ, {"BENCH_ARMS": "spec-mtpe-n2-c4"}), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                m.main()
            except SystemExit:
                pass
        r = json.loads((out / "spec-mtpe-n2-c4__rep0.json").read_text())
        self.assertTrue(r["server_log_facts"]["spec_started"])
        for k in ("wall_s", "aggregate", "aggregate_tok_s", "wall_clock"):
            self.assertNotIn(k, r)
        log = (out / r["server_log"]).read_text()
        self.assertIn("statistics", log)
        self.assertNotIn("dur(b,g,a)", log)
        self.assertTrue((out / "RUN_COMPLETE.json").exists(),
                        (out / "RUN_FAILED.json").read_text() if (out / "RUN_FAILED.json").exists() else "")

    def test_the_record_has_the_aggregate_of_its_rows(self):
        m = load(**DRIVER_ENV)
        rows = [{"tag": "a", "t_start": 0.0, "t_end": 2.0, "predicted_n": 100, "predicted_ms": 1.0,
                 "draft_n": 0, "draft_n_accepted": 0, "predicted_per_second": 1.0, "thinking_suppressed": True}]

        class P:
            pid = 1
            _cmd = ["x"]

            def poll(self):
                return None
        with mock.patch.object(m, "OUT", Path(scratch())), \
                mock.patch.object(m, "start_server", lambda *a, **k: P()), \
                mock.patch.object(m, "nvidia_smi", lambda: ""), mock.patch.object(m, "vram_temp", lambda: None), \
                mock.patch.object(m, "gpu_mem_used_mib", lambda: 0), \
                mock.patch.object(m, "stop_server", lambda *a, **k: None), \
                mock.patch.object(m, "wait_health", lambda *a, **k: 1.0), \
                mock.patch.object(m, "server_props", lambda p_: {}), mock.patch.object(m, "chat", lambda *a, **k: {}), \
                mock.patch.object(m, "run_prompt_set", lambda *a: (rows, None, 2.0)), \
                mock.patch.object(m, "_thread_times", lambda pid: {}), \
                mock.patch.object(m, "_mapped_objects", lambda pid: {}), \
                mock.patch.object(m, "_server_lib_hashes", lambda *_: {}), contextlib.redirect_stdout(io.StringIO()):
            rec = m.run_arm("baseline", 0)
        self.assertAlmostEqual((rec.get("aggregate") or {}).get("tok_s") or 0, 50.0)

    def test_run_square_dies_on_a_failed_crash_gate(self):
        src = (ROOT / "bench" / "run_d.sh").read_text()
        body = src[src.index("run_square() {"):src.index("\n}\n", src.index("run_square() {")) + 3]
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "sq1").mkdir()
            (Path(t) / "sq1" / "CRASH_GATE_FAILED").write_text("x rep0\n")
            (Path(t) / "sq1" / "RUN_FAILED.json").write_text("{}")
            script = ("set -u\ndeclare -A WAITPID=()\nPIDS=$OUT\nCLIENT_CPUS=0\n"
                      "die() { echo DIED; exit 2; }\nsamplers_alive() { :; }\n"
                      "spawn() { local n=$1; ( exit 1 ) & WAITPID[$n]=$!; }\n" + body
                      + "\nrun_square sq1 X=1\necho CONTINUED\n")
            p_ = subprocess.run(["bash", "-c", script], env={"OUT": t, "PATH": "/usr/bin:/bin"},
                                capture_output=True, text=True)
        self.assertIn("DIED", p_.stdout)
        self.assertNotIn("CONTINUED", p_.stdout)


class TheStartCheckIsExact(unittest.TestCase):

    def test_phase_as_42_real_arm_runs_are_unchanged(self):
        env = {**DRIVER_ENV, "LLAMA_SERVER_BIN": "/x/llama-server", "MODEL_TARGET": "/x/t.gguf"}
        m = load(**env)
        root = ROOT / "results" / "a_20261205_144004"
        total = flagged = 0
        for d in [root / "sq1"] + sorted(p for p in root.glob("retry_*") if p.is_dir()):
            with mock.patch.object(m, "OUT", d):
                for f in sorted(d.glob("*__rep*.json")):
                    res = json.loads(f.read_text())
                    total += 1
                    res["server_log_facts"] = m.log_facts_of(res)
                    if res.get("crashed"):
                        continue
                    flagged += bool(m.log_problems(res))
        self.assertEqual((total, flagged), (42, 0))

    def test_an_unmapped_type_is_not_checked(self):
        m = load(**DRIVER_ENV)
        self.assertIsNone(m.arm_spec_check("spec-dflash-n2"))
        self.assertEqual(m.arm_spec_check("spec-ext-n4"), "draft-simple")
        r = {"arm": "spec-dflash-n2", "repeat": 0, "max_client_requests_in_flight": 1,
             "server_log_facts": {"spec_started": False, "spec_lines": True, "n_slots": 1, "n_ctx_slot": 16384}}
        self.assertEqual(m.log_problems(r), [])

    def test_the_legacy_flavour_is_not_checked(self):
        m = load(**{**DRIVER_ENV, "BENCH_FLAVOR": "legacy"})
        self.assertIsNone(m.arm_spec_check("ngram-cache"))
        r = {"arm": "spec-draft-n4", "repeat": 0, "server_log_facts": {"spec_lines": True, "n_slots": 4}}
        self.assertEqual(m.log_problems(r), [])


# ------------------------------------------------------------ the driver, stubbed --
def kit_tmpdir(argv, env: dict) -> dict:
    """`env` with TMPDIR in the kit that holds the driver (`<kit>/repo/bench/<x>.sh`)
    unless it is set, so that a driver whose cleanup a mutation broke leaves
    its `mktemp -d` inside the kit, removed with it, not in /tmp."""
    if "TMPDIR" in env:
        return env
    script = next((Path(a) for a in argv if str(a).endswith(".sh")), None)
    if script is None or script.parents[1].name != "repo":
        return env
    tmp = script.parents[2] / "tmp"
    tmp.mkdir(exist_ok=True)
    return {**env, "TMPDIR": str(tmp)}


def run_bounded(argv, env, limit):
    """Run the driver in a session of its own and kill that session when it
    ends or times out, so a stub left hanging by a defect does not outlive the test.
    Returns the CompletedProcess, or None when the limit was reached."""
    p_ = subprocess.Popen(argv, env=kit_tmpdir(argv, env), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True)
    # SIGKILL: the driver's children may ignore TERM; the group before the driver is reaped, while its id
    # is still the driver's
    out, err, timed_out = end_session(p_, limit)
    return None if timed_out else subprocess.CompletedProcess(argv, p_.returncode, out, err)


STUB = {
    "python3": '''#!/bin/bash
case "$1" in
  -m) env | sort > "@STATE@/env_preflight"
      [ -e "@STATE@/tests_fail" ] && { echo "FAIL: test_x (tests.test_y.Z.test_x)"; echo "AssertionError: x"; exit 1; }; exit 0 ;;
  -c) exec /usr/bin/python3 "$@" ;;
  bench/retest_runner.py) exec bash "@STATE@/../fake_runner.sh" ;;
  bench/quiet_host.py) exec /usr/bin/python3 "$@" --only-env "QWEN4_KIT=@STATE@" ;;
  # the preflight's refusal by name: the host's own llama-servers are not this test's
  bench/own_signal.py) if [ "$2" = --any-named ]; then [ -e "@STATE@/server_running" ] && { echo 1; exit 1; }; exit 0; fi ;;
  analysis/d_report.py) echo "d_report $*" >> "@STATE@/dreport.log"
    [ -e "@STATE@/common_reason" ] && { cat "@STATE@/common_reason" >&2; exit 1; }
    [ -e "@STATE@/reason_on_stdout" ] && { cat "@STATE@/reason_on_stdout"; exit 3; }
    cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
esac
exec /usr/bin/python3 "$@"
''',
    "sudo": '''#!/bin/bash
[ "$1" = -n ] && shift
case "$1" in
  true) exit 0 ;;
  journalctl) [ -e "@STATE@/journal_hang" ] && exec sleep 1000
              [ -e "@STATE@/journal" ] && { cat "@STATE@/journal"; exit 0; }; echo "-- No entries --"; exit 0 ;;
  nvidia-smi) [ -e "@STATE@/smi_hang" ] && exec sleep 1000; exit 0 ;;
  env) [ -e "@STATE@/settings_hang" ] && exec sleep 1000
       [ -e "@STATE@/clock_bad" ] && { echo 0; exit 0; }
       case "$*" in *GraphicsClockOffset*) echo 100;; *MemoryTransferRate*) echo 800;; *FanControl*) echo 0;; esac; exit 0 ;;
esac
exit 1
''',
    "nvidia-smi": '''#!/bin/bash
case "$*" in
  *-l*) echo "timestamp, index, memory.used [MiB]"; while :; do echo "$(date '+%Y/%m/%d %T.000'), 0, 17 MiB"; sleep 1; done ;;
  *query-compute-apps*) exit 0 ;;
  *clocks.max.graphics,clocks.max.memory,power.limit*) echo "2220, 10151, 420.00" ;;
  *query-gpu=power.limit*) echo "420.00" ;;
  *) echo "fake nvidia-smi" ;;
esac
''',
    "taskset": '#!/bin/bash\n[ "$1" = -c ] && shift 2\nexec "$@"\n',
    "chrt": '#!/bin/bash\nshift 2\nexec "$@"\n',
    # the host's own llama-servers and port 18131 are not this test's: another
    # worktree or a reviewer's kit may hold them, and the driver would refuse
    # every stub run
    "ss": ('#!/bin/bash\n[ -e "@STATE@/port_busy" ] && '
           'echo "LISTEN 0 512 127.0.0.1:18131 0.0.0.0:*"\nexit 0\n'),
    "pgrep": ('#!/bin/bash\n[ "$*" = "-x llama-server" ] && { [ -e "@STATE@/server_running" ] && echo 1; '
              '[ -e "@STATE@/server_running" ]; exit; }\nexec /usr/bin/pgrep "$@"\n'),
}
FAKE_RUNNER = '''#!/bin/bash
b=$(basename "$BENCH_OUT")
mode=$(cat "@STATE@/mode_$b" 2>/dev/null || echo complete)
echo "$b $mode" >> "@STATE@/runs.log"
env | sort > "@STATE@/env_$b"
mkdir -p "$BENCH_OUT"
case $mode in
  complete) echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
  failed) echo '{}' > "$BENCH_OUT/RUN_FAILED.json"; exit 1 ;;
  gatefail) echo x > "$BENCH_OUT/CRASH_GATE_FAILED"; echo '{}' > "$BENCH_OUT/RUN_FAILED.json"; exit 3 ;;
  rc3) echo '{}' > "$BENCH_OUT/RUN_FAILED.json"; exit 3 ;;
  neither) exit 1 ;;
  clockbad) touch "@STATE@/clock_bad"; echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
  killsamplers) R=$(dirname "$BENCH_OUT"); python3 bench/own_signal.py --tree KILL "$R/.pids/tele" "$R/.pids/host" > /dev/null;
                sleep 1; echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
  hangafter) touch "@STATE@/settings_hang" "@STATE@/journal_hang" "@STATE@/smi_hang"
             echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
  hang) touch "@STATE@/runner_hanging"; exec sleep 1000 ;;
  stamped) echo '{}' > "$BENCH_OUT/arm__rep0.json"; touch -d "2001-02-03 04:05:06" "$BENCH_OUT/arm__rep0.json"
           echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
  readstdin) read -r line; echo "stdin: $line" >> "@STATE@/runs.log"; echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
  e1pilot) /usr/bin/python3 "@STATE@/../write_pilot.py" "$BENCH_OUT" || exit 1 ;;
  f1pilot) /usr/bin/python3 "@STATE@/../write_fpilot.py" "$BENCH_OUT" || exit 1 ;;
  stray) QWEN4_KIT="@STATE@" setsid -f bash -c 'echo $$ > "$0"; while true; do sleep 5; done' "@STATE@/stray.pid" \
           < /dev/null > /dev/null 2>&1
         for i in $(seq 1 50); do [ -s "@STATE@/stray.pid" ] && break; sleep 0.1; done
         echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
esac
exit 0
'''


class TheDriverUnderStubs(unittest.TestCase):
    """bench/run_d.sh against stub binaries: no GPU, no server, no real lock."""

    limit = 240

    def kit(self, t: Path) -> Path:
        repo = t / "repo"
        (repo / "bench").mkdir(parents=True)
        for f in ("run_d.sh", "gpu_state.sh", "gpu_telemetry.sh", "fetch_drafter.sh", "d_argv_check.py",
                  "retest_runner.py", "pdeath_exec.py", "own_signal.py", "vram_temp.py", "e_control.py", "f_control.py",
                  "quiet_host.py",
                  "prompts/mt_bench_question.jsonl"):
            (repo / "bench" / f).parent.mkdir(parents=True, exist_ok=True)
            (repo / "bench" / f).write_text((ROOT / "bench" / f).read_text())
        (repo / "analysis").mkdir()
        for f in ("d_report.py", "a_report.py"):
            (repo / "analysis" / f).write_text((ROOT / "analysis" / f).read_text())
        src = (repo / "bench" / "run_d.sh").read_text()
        self.assertEqual(src.count("/proc/loadavg"), 2)
        # observations bounded at 3 s here, so a hang is a short test
        self.assertEqual(src.count("OBS_TIMEOUT=60\n"), 1)
        src = src.replace("OBS_TIMEOUT=60\n", "OBS_TIMEOUT=3\n")
        (t / "loadavg").write_text("0.10 0.10 0.10 1/1 1\n")
        (repo / "bench" / "run_d.sh").write_text(src.replace("/proc/loadavg", str(t / "loadavg")))
        (repo / "PREREGISTRATION.md").write_text((ROOT / "PREREGISTRATION.md").read_text())
        models = repo / "models" / "UD-IQ4_XS"
        models.mkdir(parents=True)
        for name, (size, sha) in D.registered_target().items():
            with open(models / name, "wb") as fh:
                fh.truncate(size)
            (models / f"{name}.sha256ok").write_text(f"{sha}  UD-IQ4_XS/{name}\n")
        dr = repo / "models" / "drafter"
        dr.mkdir()
        with open(dr / D.DRAFT_NAME, "wb") as fh:
            fh.truncate(D.DRAFT_BYTES)
        (dr / f"{D.DRAFT_NAME}.sha256ok").write_text(f"{D.DRAFT_SHA256}  {D.DRAFT_NAME}\n")
        srv = repo / "llama.cpp" / "build" / "bin"
        srv.mkdir(parents=True)
        (srv / "llama-server").write_text('#!/bin/bash\necho "version: 1 (build 1, commit a274a3948)"\n')
        (srv / "llama-server").chmod(0o755)
        b = t / "bin"
        b.mkdir()
        for k, v in STUB.items():
            (b / k).write_text(v.replace("@STATE@", str(t / "state")))
            (b / k).chmod(0o755)
        (t / "fake_runner.sh").write_text(FAKE_RUNNER.replace("@STATE@", str(t / "state")))
        (t / "state").mkdir()
        (t / "home" / ".claude").mkdir(parents=True)
        (t / "home" / ".claude" / "settings.json").write_text('{"idleCompaction": false}')
        return t

    def drive(self, modes=None, retries=None, **env):
        t = Path(scratch())
        self.kit(t)
        for k, v in (modes or {}).items():
            (t / "state" / f"mode_{k}").write_text(v)
        for k, v in (retries or {}).items():
            (t / "state" / f"retries_{k}").write_text(v)
        e = {"HOME": str(t / "home"), "PATH": f"{t / 'bin'}:/usr/bin:/bin", "FAKE_STATE": str(t / "state"),
             "D_RUN": "d1", **env}
        p = run_bounded(["bash", str(t / "repo" / "bench" / "run_d.sh")], e, self.limit)
        if p is None:
            self.fail(f"the driver did not finish within {self.limit} s")
        runs = sorted((t / "repo" / "results").glob("d1_*")) + sorted((t / "repo" / "results").glob("pilot/*"))
        out = runs[0] if runs else None
        log = (t / "state" / "runs.log").read_text() if (t / "state" / "runs.log").exists() else ""
        return p, out, log, t

    def test_a_complete_run_is_complete(self):
        p, out, log, t = self.drive()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertFalse((out / "STOPPED.txt").exists())
        # process names, not command lines: the driver's own argv is not there
        for f in ("ps_start.txt", "ps_end.txt"):
            self.assertTrue((out / f).exists(), f)
            text = (out / f).read_text()
            self.assertIn("COMMAND", text.splitlines()[0])
            self.assertNotIn("bench/run_d.sh", text)
        for f in ("ps_start.txt", "ps_end.txt", "gpu_state.txt", "gpu_state_after.txt", "kernel.log"):
            self.assertTrue((out / f).exists(), f)
        self.assertFalse((t / "home" / ".gpu-in-use.lock").exists())

    def no_complete(self, p, out, text):
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(text, p.stderr)
        self.assertFalse(out is not None and (out / "RUN_COMPLETE").exists())

    def test_a_failed_crash_gate_stops_the_run(self):
        p, out, log, t = self.drive(modes={"sq1": "gatefail"}, retries={"1": "ngram-cache 1\n"})
        self.no_complete(p, out, "failed after a crash")
        self.assertNotIn("retry_", log)

    def test_a_runner_that_stopped_with_3_stops_the_run(self):
        p, out, log, t = self.drive(modes={"sq1": "rc3"})
        self.no_complete(p, out, "stopped the run (exit 3)")

    def test_a_runner_with_neither_marker_stops_the_run(self):
        p, out, log, t = self.drive(modes={"sq1": "neither"})
        self.no_complete(p, out, "wrote neither")

    def test_a_retry_does_not_swallow_the_next(self):
        p, out, log, t = self.drive(modes={"retry_ngram-cache_rep1": "readstdin"},
                                    retries={"1": "ngram-cache 1\nspec-ext-n4 2\n"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("retry_spec-ext-n4_rep2 complete", log)
        self.assertTrue((out / "RUN_COMPLETE").exists())

    def test_a_dead_sampler_stops_the_run(self):
        p, out, log, t = self.drive(modes={"sq1": "killsamplers"})
        self.no_complete(p, out, "sampler died")

    def test_a_clock_state_changed_by_the_end_stops_the_run(self):
        p, out, log, t = self.drive(modes={"sq1": "clockbad"})
        self.no_complete(p, out, "clock state is not the one every phase ran in (at the end)")

    def test_a_target_not_the_registered_one_is_refused(self):
        t = Path(scratch())
        self.kit(t)
        f = next((t / "repo" / "models" / "UD-IQ4_XS").glob("*00002-of-00002.gguf.sha256ok"))
        f.write_text("0" * 64 + "  x\n")
        e = {"HOME": str(t / "home"), "PATH": f"{t / 'bin'}:/usr/bin:/bin", "FAKE_STATE": str(t / "state"),
             "D_RUN": "d1"}
        e = kit_tmpdir([str(t / "repo" / "bench" / "run_d.sh")], e)
        p = subprocess.run(["bash", str(t / "repo" / "bench" / "run_d.sh")], env=e, capture_output=True,
                           text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("matching the registered", p.stderr)

    def test_a_retry_runs_cyclic_with_the_runs_settings(self):
        p, out, log, t = self.drive(retries={"1": "ngram-cache 1\n"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("retry_ngram-cache_rep1 complete", log)
        self.assertIn("--retries 2", (t / "state" / "dreport.log").read_text())
        env = (t / "state" / "env_retry_ngram-cache_rep1").read_text().splitlines()
        for k in ("BENCH_ARMS=ngram-cache", "BENCH_REPEATS=1", "BENCH_ORDER=cyclic", "BENCH_THINK=on",
                  "BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect"):
            self.assertIn(k, env)
        self.assertTrue(any(x.startswith("MODEL_DRAFT=") for x in env), env)
        sq = (t / "state" / "env_sq1").read_text().splitlines()
        for k in ("BENCH_REPEATS=8", "BENCH_ORDER=williams", "BENCH_SCHEDULE_SEED=20261209"):
            self.assertIn(k, sq)

    def test_the_operators_variables_do_not_reach_the_runner(self):
        p, out, log, t = self.drive(LD_PRELOAD="", LD_LIBRARY_PATH="/x", PYTHONPATH="/x",
                                    NVIDIA_TF32_OVERRIDE="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                                    GGML_CUDA_X="1", BENCH_MAX_TOKENS="9")
        self.assertEqual(p.returncode, 0, p.stderr)
        env = (t / "state" / "env_sq1").read_text()
        self.assertIn("BENCH_MAX_TOKENS=512", env)
        # the driver's own children too: the preflight's tests, the argv check
        pre = (t / "state" / "env_preflight").read_text()
        for k in ("LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH", "NVIDIA_TF32_OVERRIDE", "CUBLAS_", "GGML_CUDA_X"):
            self.assertNotIn(k, env)
            self.assertNotIn(k, pre)

    def test_the_load_pilot(self):
        p, out, log, t = self.drive(D_RUN="", D_PILOT="load")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([x.split()[0] for x in log.splitlines()], ["on", "off"])
        off = (t / "state" / "env_off").read_text().splitlines()
        for k in ("BENCH_LOAD_PILOT=on", "BENCH_THINK=off", "BENCH_HARDCAP_SUFFIX=-cap"):
            self.assertIn(k, off)
        self.assertIn("BENCH_LOAD_PILOT=on", (t / "state" / "env_on").read_text())

    def refused(self, t, text):
        e = {"HOME": str(t / "home"), "PATH": f"{t / 'bin'}:/usr/bin:/bin", "FAKE_STATE": str(t / "state"),
             "D_RUN": "d1"}
        e = kit_tmpdir([str(t / "repo" / "bench" / "run_d.sh")], e)
        p = subprocess.run(["bash", str(t / "repo" / "bench" / "run_d.sh")], env=e, capture_output=True,
                           text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(text, p.stderr)
        self.assertFalse(list((t / "repo" / "results").glob("d1_*/RUN_COMPLETE")))
        return p

    def test_failing_tests_refuse_the_run(self):
        t = self.kit(Path(scratch()))
        (t / "state" / "tests_fail").write_text("")
        # the refusal names the failing test
        p = self.refused(t, "the runner's tests do not pass: FAIL: test_x (tests.test_y.Z.test_x)")
        # the whole output reaches the console, since the refusal removes the preflight directory
        self.assertIn("AssertionError: x", p.stderr)

    def test_a_lock_in_home_refuses_the_run(self):
        t = self.kit(Path(scratch()))
        (t / "home" / ".gpu-in-use.lock").write_text("pid=1 another run\n")
        self.refused(t, "another run")
        self.assertEqual((t / "home" / ".gpu-in-use.lock").read_text(), "pid=1 another run\n")

    def test_an_existing_output_directory_is_refused(self):
        import datetime as dt_
        t = self.kit(Path(scratch()))
        now = dt_.datetime.now()
        for i in range(0, 30):
            (t / "repo" / "results" / f"d1_{(now + dt_.timedelta(seconds=i)):%Y%m%d_%H%M%S}").mkdir(
                parents=True, exist_ok=True)
        p_ = self.refused(t, "exists")
        # the early refusal, before any lock, not mkdir's own complaint later
        self.assertRegex(p_.stderr, r"REFUSED: \S+/results/d1_\d{8}_\d{6} exists\n")

    def test_model_files_reached_through_links_are_measured_at_their_targets(self):
        t = self.kit(Path(scratch()))
        models = t / "repo" / "models" / "UD-IQ4_XS"
        store = t / "store"
        store.mkdir()
        for f in list(models.glob("*.gguf")):
            f.rename(store / f.name)
            f.symlink_to(store / f.name)
        e = {"HOME": str(t / "home"), "PATH": f"{t / 'bin'}:/usr/bin:/bin", "FAKE_STATE": str(t / "state"),
             "D_RUN": "d1"}
        e = kit_tmpdir([str(t / "repo" / "bench" / "run_d.sh")], e)
        p = subprocess.run(["bash", str(t / "repo" / "bench" / "run_d.sh")], env=e, capture_output=True,
                           text=True, timeout=240)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_the_removed_pilot_mode_is_refused(self):
        p, out, log, t = self.drive(D_PILOT="1")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("is not 0, load, load-e1 or load-f1", p.stderr)



class AStopReachesTheServersStop(unittest.TestCase):
    """C1, C10: a TERM during an arm-run must reach run_arm's `finally`."""

    def test_an_interrupt_at_eight_in_flight_does_not_wait_for_the_queue(self):
        import threading
        import time
        m = load(**DRIVER_ENV)
        calls = []
        lock = threading.Lock()

        def chat(*a, **k):
            with lock:
                calls.append(1)
                n = len(calls)
            if n == 10:
                raise KeyboardInterrupt("TERM")
            time.sleep(0.2)
            return {"predicted_n": 1, "thinking_suppressed": True, "draft_n": 0, "draft_n_accepted": 0,
                    "predicted_per_second": 1.0}

        class Proc:
            def poll(self):
                return None
        t0 = time.perf_counter()
        with mock.patch.object(m, "chat", chat), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                m.run_prompt_set("spec-mtpe-n2-c8", 0, Proc())
        # the bound is loose (several mirrors may share the host); the count is the check
        self.assertLess(time.perf_counter() - t0, 5.0)
        time.sleep(0.5)
        self.assertLess(len(calls), 30)

    def test_pool_workers_and_the_memory_sampler_never_take_a_term(self):
        import signal as sg
        m = load(**DRIVER_ENV)
        pool = m._pool(2)
        try:
            mask = pool.submit(lambda: sg.pthread_sigmask(sg.SIG_BLOCK, [])).result()
        finally:
            pool.shutdown()
        self.assertIn(sg.SIGTERM, mask)
        self.assertIn(sg.SIGINT, mask)

    def test_a_term_while_the_server_is_stopped_waits_for_the_stop(self):
        import os as os_
        import signal as sg
        import time
        m = load(**DRIVER_ENV)
        log = []

        def handler(signum, frame):
            raise KeyboardInterrupt(f"signal {signum}")
        old = sg.signal(sg.SIGTERM, handler)
        try:
            with mock.patch.object(m, "gpu_mem_used_mib", lambda: (time.sleep(0.05), 1)[1]):
                peak = m.PeakMemory().start()
                time.sleep(0.2)
                try:
                    held = sg.pthread_sigmask(sg.SIG_BLOCK, {sg.SIGINT, sg.SIGTERM})
                    try:
                        os_.kill(os_.getpid(), sg.SIGTERM)
                        time.sleep(0.3)
                        peak.stop()
                        log.append("sampler stopped")
                        time.sleep(0.1)
                        log.append("server stopped")
                    finally:
                        sg.pthread_sigmask(sg.SIG_SETMASK, held)
                except KeyboardInterrupt:
                    log.append("interrupted")
        finally:
            sg.signal(sg.SIGTERM, old)
        self.assertEqual(log, ["sampler stopped", "server stopped", "interrupted"])


class TheContextIsOneLlamaCppKeeps(unittest.TestCase):
    """C9: llama.cpp pads each slot's context to a multiple of 256."""

    def test_a_context_it_would_pad_is_refused(self):
        m = load(**{**DRIVER_ENV, "BENCH_CTX": "16000"})
        self.assertTrue(any("multiple of 256" in p_ for p_ in m.arm_problems(["baseline"])))
        self.assertTrue(any("multiple of 256" in p_ for p_ in m.arm_problems(["baseline-c4"])))

    def test_the_registered_one_passes(self):
        self.assertEqual(load(**DRIVER_ENV).arm_problems(["baseline", "baseline-c8"]), [])


class ARunWideReasonStopsTheRetries(unittest.TestCase):
    """C2: a reason common to the run is not retried cell by cell."""

    def test_every_argv_wrong_stops(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            for f in (d / "sq1").glob("*__rep*.json"):
                edit(f, lambda r: r["argv"].__setitem__(r["argv"].index("--port") + 1, "18132"))
            with self.assertRaises(SystemExit) as cm:
                D.retries(d, 1)
        self.assertIn("argv differs", str(cm.exception))

    def test_a_few_do_not(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            for f in sorted((d / "sq1").glob("*__rep*.json"))[:5]:
                edit(f, lambda r: r.update(cpus_allowed="8-15"))
            self.assertEqual(len(D.retries(d, 1)), 5)

    def test_the_port_is_recorded_and_compared(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            edit(d / "sq1" / "manifest.json", lambda m_: m_.update(port=18132))
            rc, out = report(d)
        self.assertIn("manifest port is 18132", out)

    def test_the_driver_refuses_a_port_the_report_does_not_expect(self):
        k = TheDriverUnderStubs()
        t = k.kit(Path(scratch()))
        f = t / "repo" / "bench" / "run_d.sh"
        f.write_text(f.read_text().replace("BENCH_PORT=18131", "BENCH_PORT=18132"))
        e = {"HOME": str(t / "home"), "PATH": f"{t / 'bin'}:/usr/bin:/bin", "FAKE_STATE": str(t / "state"),
             "D_RUN": "d1"}
        p_ = subprocess.run(["bash", str(f)], env=e, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(p_.returncode, 0)
        self.assertIn("argv is not the one analysis/d_report.py requires", p_.stderr)
        self.assertFalse((t / "state" / "runs.log").exists())


class TheLogIsReadAsAMoreReadsIt(unittest.TestCase):
    """C4: MTP steps and positions per request, against Phase A's a_more output."""

    def test_phase_as_depth_1_and_2(self):
        sys.path.insert(0, str(ROOT / "analysis"))
        import a_more as AM
        run = ROOT / "results" / "a_20261205_144004"
        with contextlib.redirect_stdout(io.StringIO()):
            man, phase, cells, failures, notes, problems, xids = D.A.load(run)
        tags = [r["tag"] for r in next(iter(cells.values()))["rows"]]
        short = {r["tag"] for res in cells.values() for r in res["rows"]
                 if r["predicted_n"] < D.A.MIN_TOKENS or r.get("finish_reason") not in ("length", "stop")}
        use = [t_ for t_ in tags if t_ not in short]
        table = (ROOT / "analysis" / "a_more_a_20261205_144004.md").read_text()
        table = table[table.index("| arm | requests | steps | tokens per step"):]
        for arm in ("spec-mtpe-n1", "spec-mtpe-n2"):
            steps = accepted = pos0 = 0
            for (rep, a), res in cells.items():
                if a != arm:
                    continue
                res = dict(res, _dir=str(AM.source_dir(run, rep, arm, res)))
                q = D.log_requests(res)
                self.assertIsNotNone(q, (arm, rep))
                for x, r in zip(q, res["rows"]):
                    if r["tag"] in use:
                        steps += x["steps"]
                        accepted += r["draft_n_accepted"]
                        pos0 += x["pos"][0]
            m = re.search(rf"^\| {arm} \| \d+ \| (\d+) \|", table, re.M)
            self.assertEqual(steps, int(m.group(1)), arm)
            if arm == "spec-mtpe-n1":
                self.assertEqual(pos0, accepted)


class TheConditionsAreOverTheKeptPrompts(unittest.TestCase):
    """C3, C5: decode windows of kept prompts only; the temperature before the server started."""

    def test_a_left_out_prompt_adds_no_samples(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            # a left-out request whose decode window would span most of the telemetry
            edit(d / "sq1" / "spec-mtpe-n8__rep0.json",
                 lambda r: r["rows"][0].update(predicted_n=20, finish_reason="stop", t_end=3000.0,
                                               predicted_ms=2.9e6))
            rc, out = report(d)
        m = re.search(r"\| 0 \| spec-mtpe-n8 \| first \| [^|]+ \| 40 \| (\d+) \|", out)
        self.assertIsNotNone(m, out)
        self.assertLess(int(m.group(1)), 1000)


class D3DescribesLength(unittest.TestCase):
    """C7."""

    def test_the_mtp_arms_shorter_answers_show(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d3", Path(t) / "d3_x"))
        m = re.search(r"- spec-mtpe-n2: length ratio ([\d.]+); prompts outside 0\.952 to 1\.050: (\d+)", out)
        self.assertIsNotNone(m, out)
        self.assertLess(float(m.group(1)), 1.0)
        self.assertEqual(int(m.group(2)), 6)


class FetchingTheDrafter(unittest.TestCase):
    """C8: a download that is not the pinned file never takes its name."""

    def test_a_wrong_download_is_removed_and_refused(self):
        t = Path(scratch())
        (t / "bench").mkdir()
        (t / "bench" / "fetch_drafter.sh").write_text((ROOT / "bench" / "fetch_drafter.sh").read_text())
        (t / "bin").mkdir()
        (t / "bin" / "curl").write_text(f'''#!/bin/bash
for a in "$@"; do case $a in *api/models*) api=1;; esac; done
if [ -n "${{api:-}}" ]; then
  echo '[{{"type": "file", "path": "{D.DRAFT_NAME}", "size": {D.DRAFT_BYTES}, "lfs": {{"oid": "{D.DRAFT_SHA256}"}}}}]'
  exit 0
fi
while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; [ "$1" = -C ] && echo "resumed" >&2; shift; done
echo "not the drafter" > "$out"
''')
        (t / "bin" / "curl").chmod(0o755)
        (t / "models" / "drafter").mkdir(parents=True)
        (t / "models" / "drafter" / D.DRAFT_NAME).write_text("an old file of the same name")
        p_ = subprocess.run(["bash", str(t / "bench" / "fetch_drafter.sh")],
                            env={"PATH": f"{t / 'bin'}:/usr/bin:/bin"}, capture_output=True, text=True)
        self.assertNotEqual(p_.returncode, 0)
        self.assertIn("SIZE MISMATCH", p_.stderr)
        self.assertNotIn("resumed", p_.stderr)
        self.assertFalse((t / "models" / "drafter" / f"{D.DRAFT_NAME}.part").exists())
        self.assertFalse((t / "models" / "drafter" / f"{D.DRAFT_NAME}.sha256ok").exists())
        old = t / "models" / "drafter" / D.DRAFT_NAME
        self.assertTrue(old.exists())
        self.assertEqual(old.read_text(), "an old file of the same name")


class TheRegisteredFlagsAndParameters(unittest.TestCase):
    """C11: FLAGS and PARAMS against the registration's text and real logs, not themselves."""

    def phase_d_text(self):
        reg = (ROOT / "PREREGISTRATION.md").read_text()
        return " ".join(reg[reg.index("## Phase D"):].replace("`", " ").split())

    def test_each_ngram_and_drafter_flag_is_in_the_registration(self):
        text = self.phase_d_text()
        for arm in ("ngram-mod-n24", "ngram-map-k4v-m8", "spec-ext-n4"):
            f = D.FLAGS[arm]
            for i in range(len(f)):
                if f[i].startswith("-") and f[i] not in ("-md",) and i + 1 < len(f) \
                        and not f[i + 1].startswith("{") and f[i] != "--spec-type":
                    with self.subTest(arm=arm, flag=f[i]):
                        self.assertIn(f"{f[i]} {f[i + 1]}", text)
        self.assertIn("--spec-type draft-simple", text)
        self.assertIn("ngram-cache", text)

    def test_params_are_the_registered_numbers(self):
        text = self.phase_d_text()
        for arm, flag, key in (("ngram-mod-n24", "--spec-ngram-mod-n-match", "n_match"),
                               ("ngram-mod-n24", "--spec-ngram-mod-n-min", "n_min"),
                               ("ngram-mod-n24", "--spec-ngram-mod-n-max", "n_max"),
                               ("ngram-map-k4v-m8", "--spec-ngram-map-k4v-size-n", "size_key"),
                               ("ngram-map-k4v-m8", "--spec-ngram-map-k4v-size-m", "size_value"),
                               ("spec-ext-n4", "--spec-draft-n-max", "n_max"),
                               ("spec-ext-n4", "--spec-draft-n-min", "n_min"),
                               ("spec-ext-n4", "-ngld", "gpu_layers")):
            with self.subTest(arm=arm, key=key):
                m = re.search(rf"{re.escape(flag)} (\d+)", text)
                self.assertEqual(D.PARAMS[arm].get(key), int(m.group(1)))

    def test_params_hold_on_real_logs(self):
        m = load(**DRIVER_ENV)
        for arm, fix, typ in (("ngram-mod-n24", "ngram-mod-n24", "ngram-mod"),
                              ("ngram-map-k4v-m8", "ngram-map-k4v-m8", "ngram-map-k4v"),
                              ("spec-ext-n4", "spec-ext-n4", "draft-simple"),
                              ("spec-mtpe-n2", "spec-mtpe-n2-c4", "draft-mtp")):
            got = m.server_log_facts((FIX / f"{fix}.log").read_text(), typ)["spec_params"]
            with self.subTest(arm=arm):
                self.assertEqual({k: v for k, v in D.PARAMS[arm].items() if D._num(got.get(k)) != v}, {})

    def test_a_real_arm_wins_at_the_hard_cap_too(self):
        m = load(BENCH_HARDCAP_SUFFIX="-cap")
        with mock.patch.dict(m.ARMS, {"x-cap": ["--spec-type", "ngram-cache"], "x": []}):
            self.assertEqual(m.parse_arm("x-cap")["base"], "x-cap")
            self.assertEqual(m.parse_arm("x-cap-c4"),
                             {"base": "x-cap", "hardcap": False, "concurrency": 4, "alt_pin": False})



class TheCrashRuleAsRegistered(unittest.TestCase):
    """The final review's crash patterns: the report against a reading of the
    registration's text written apart from analysis/d_report.py.

    A crash is any attempt of a cell that crashed. An arm's crash in a block
    counts unless it is an Xid 109 against its own server and a baseline of the
    run (in D3, at the arm's level; a baseline's own Xids are excused by itself)
    has an Xid 109 against its own server in any attempt, crashed or not. Two
    counted blocks make an arm failing, or crashing when any counted crash is an
    Xid 109. A baseline that fails blocks the arms compared with it.
    """

    LINE = (FIX / "kernel_xid109.log").read_text()
    B3 = ("first", "retry", "retry2")

    @staticmethod
    def compared_with(run, arm):
        return D.reference(run, arm)

    def oracle(self, run, crash, xid):
        arms = D.RUNS[run]["arms"]
        att = {}
        for arm in arms:
            for rep in range(8):
                for a in self.B3:
                    if (arm, rep, a) in crash or (arm, rep, a) in xid:
                        att.setdefault((arm, rep), []).append(((arm, rep, a) in crash, (arm, rep, a) in xid))

        def has_xid(b):
            return any(x for (a, _), L in att.items() if a == b for _, x in L)

        counted = {}
        for arm in arms:
            if run == "d3":
                bases = [arm] if D.is_baseline(arm) else self.compared_with(run, arm)
            else:
                bases = [a for a in arms if D.is_baseline(a)]
            excused = any(has_xid(b) for b in bases)
            blocks, anyxid = set(), False
            for rep in range(8):
                for c, x in att.get((arm, rep), []):
                    if c and (not x or not excused):
                        blocks.add(rep)
                        anyxid |= x
            counted[arm] = (blocks, anyxid)
        out = {}
        for arm in arms:
            if D.is_baseline(arm):
                continue
            b, x = counted[arm]
            if len(b) >= 2:
                out[arm] = "crashing" if x else "failing"
            elif any(len(counted[bb][0]) >= 2 for bb in self.compared_with(run, arm)):
                out[arm] = "blocked"
            else:
                out[arm] = "ok"
        return out

    @staticmethod
    def verdicts(out, run):
        sec = out[out.index("## Verdicts"):]
        v = {}
        for arm in D.RUNS[run]["arms"]:
            if D.is_baseline(arm):
                continue
            m = re.search(rf"^- {re.escape(arm)}: (.*)$", sec, re.M)
            s_ = m.group(1) if m else "MISSING"
            v[arm] = ("failing" if s_.startswith("failing") else "crashing" if s_.startswith("crashing")
                      else "blocked" if s_.startswith("not judged: compared with")
                      else "ok" if re.match(r"(faster|slower|not shown)", s_) else "?" + s_)
        return v

    def scenario(self, run, crash=(), retried=(), xid=()):
        crash, xid = set(crash), set(xid)
        with tempfile.TemporaryDirectory() as t:
            d = build(run, Path(t) / f"{run}_x", crash=crash, retried=set(retried))
            pids = [pid_of(run, *k) for k in xid]
            (d / "kernel.log").write_text("".join(self.LINE.replace("pid=2796053", f"pid={p_}") for p_ in pids)
                                          or "-- No entries --\n")
            rc, out = report(d)
        self.assertEqual(rc, 0, out)
        got = self.verdicts(out, run)
        self.assertEqual(got, self.oracle(run, crash, xid))
        return {a: v for a, v in got.items() if v != "ok"}

    @staticmethod
    def cells(arm, reps, atts=("first", "retry")):
        return {(arm, r, a) for r in reps for a in atts}

    def test_d2_3_a_free_baselines_xid_excuses_an_ignore_eos_arms(self):
        # every baseline of D2 excuses, not only the one the arm is compared with
        got = self.scenario("d2", crash=self.cells("spec-mtpe-n2-cap", (1, 6), ("first",)) | {("baseline", 3, "first")},
                            retried=self.cells("spec-mtpe-n2-cap", (1, 6), ("retry",)) | {("baseline", 3, "retry")},
                            xid={("spec-mtpe-n2-cap", 1, "first"), ("spec-mtpe-n2-cap", 6, "first"),
                                 ("baseline", 3, "first")})
        self.assertEqual(got, {})

    def test_d1_2_one_xid_among_ordinary_crashes_makes_crashing(self):
        got = self.scenario("d1", crash=self.cells("spec-ext-n4", (1, 4)),
                            retried=self.cells("spec-ext-n4", (1, 4), ("retry",)),
                            xid={("spec-ext-n4", 1, "first")})
        self.assertEqual(got, {"spec-ext-n4": "crashing"})

    def test_d3_9_a_baselines_ordinary_crash_excuses_nothing(self):
        got = self.scenario("d3", crash=self.cells("spec-mtpe-n2-c8", (2, 5), ("first",)) | {("baseline-c8", 3, "first")},
                            retried=self.cells("spec-mtpe-n2-c8", (2, 5), ("retry",)) | {("baseline-c8", 3, "retry")},
                            xid={("spec-mtpe-n2-c8", 2, "first"), ("spec-mtpe-n2-c8", 5, "first")})
        self.assertEqual(got, {"spec-mtpe-n2-c8": "crashing"})

    def test_d1_6_a_baselines_own_xids_never_count_against_it(self):
        got = self.scenario("d1", crash=self.cells("baseline", (2, 5), ("first",)) | self.cells("spec-mtpe-n8", (1, 6), ("first",)),
                            retried=self.cells("baseline", (2, 5), ("retry",)) | self.cells("spec-mtpe-n8", (1, 6), ("retry",)),
                            xid={("baseline", 2, "first"), ("baseline", 5, "first"),
                                 ("spec-mtpe-n8", 1, "first"), ("spec-mtpe-n8", 6, "first")})
        self.assertEqual(got, {})

    def test_d3_5_a_baseline_with_two_xid_blocks_and_one_ordinary_does_not_fail(self):
        got = self.scenario("d3", crash=self.cells("baseline-c8", (1, 2, 3), ("first",)),
                            retried=self.cells("baseline-c8", (1, 2, 3), ("retry",)),
                            xid={("baseline-c8", 1, "first"), ("baseline-c8", 2, "first")})
        self.assertEqual(got, {})

    def test_edge_1_d3_a_baselines_xid_excuses_even_when_it_did_not_crash(self):
        got = self.scenario("d3", crash=self.cells("spec-mtpe-n2-c8", (2, 5), ("first",)),
                            retried=self.cells("spec-mtpe-n2-c8", (2, 5), ("retry",)),
                            xid={("spec-mtpe-n2-c8", 2, "first"), ("spec-mtpe-n2-c8", 5, "first"),
                                 ("baseline-c8", 3, "first")})
        self.assertEqual(got, {})

    def test_edge_2_d1_the_same(self):
        got = self.scenario("d1", crash=self.cells("spec-ext-n4", (1, 6), ("first",)),
                            retried=self.cells("spec-ext-n4", (1, 6), ("retry",)),
                            xid={("spec-ext-n4", 1, "first"), ("spec-ext-n4", 6, "first"), ("baseline", 0, "first")})
        self.assertEqual(got, {})

    def test_the_other_patterns_of_the_review(self):
        S, c, B3 = self.scenario, self.cells, self.B3
        self.assertEqual(S("d1", crash=c("spec-mtpe-n7", (0, 4), ("first",)),
                           retried=c("spec-mtpe-n7", (0, 4), ("retry",))), {"spec-mtpe-n7": "failing"})
        self.assertEqual(S("d1", crash=c("ngram-cache", (3,)), retried=c("ngram-cache", (3,), ("retry",))), {})
        S("d1", crash=c("baseline", (2, 5), B3) | c("ngram-mod-n24", (0, 7), ("first",)),
          retried=c("baseline", (2, 5), ("retry", "retry2")) | c("ngram-mod-n24", (0, 7), ("retry",)))
        S("d1", crash=c("baseline", (3,), B3) | {("baseline", 5, "first")},
          retried=c("baseline", (3,), ("retry", "retry2")) | {("baseline", 5, "retry")})
        S("d2", crash=c("baseline-cap", (2, 5), B3), retried=c("baseline-cap", (2, 5), ("retry", "retry2")))
        S("d2", crash=c("spec-mtpe-n4-cap", (1, 6), ("first",)), retried=c("spec-mtpe-n4-cap", (1, 6), ("retry",)),
          xid={("spec-mtpe-n4-cap", 1, "first"), ("spec-mtpe-n4-cap", 6, "first")})
        S("d3", crash=c("spec-mtpe-n2-c8", (2, 5), ("first",)) | {("baseline-c4", 3, "first")},
          retried=c("spec-mtpe-n2-c8", (2, 5), ("retry",)) | {("baseline-c4", 3, "retry")},
          xid={("spec-mtpe-n2-c8", 2, "first"), ("spec-mtpe-n2-c8", 5, "first"), ("baseline-c4", 3, "first")})
        S("d3", crash=c("baseline-c4", (0, 6), B3), retried=c("baseline-c4", (0, 6), ("retry", "retry2")))
        S("d3", crash=c("spec-mtpe-n1-c8", (4,)), retried=c("spec-mtpe-n1-c8", (4,), ("retry",)),
          xid={("spec-mtpe-n1-c8", 4, "first")})
        S("d3", crash=c("spec-mtpe-n2-c8", (2, 5), ("first",)) | {("baseline-c8", 3, "first"), ("baseline-c8", 3, "retry")},
          retried=c("spec-mtpe-n2-c8", (2, 5), ("retry",)) | {("baseline-c8", 3, "retry"), ("baseline-c8", 3, "retry2")},
          xid={("spec-mtpe-n2-c8", 2, "first"), ("spec-mtpe-n2-c8", 5, "first"), ("baseline-c8", 3, "retry")})
        S("d1", crash=c("spec-mtpe-n7", (1, 6)), retried=c("spec-mtpe-n7", (1, 6), ("retry",)),
          xid={("spec-mtpe-n7", 1, "first")})

    def test_nc_1_xid_lines_on_attempts_that_did_not_crash_are_no_crash(self):
        got = self.scenario("d1", xid={("spec-mtpe-n8", 1, "first"), ("spec-mtpe-n8", 6, "first")})
        self.assertEqual(got, {})

    def test_nc_2_an_xid_on_a_retry_that_did_not_crash_does_not_make_crashing(self):
        got = self.scenario("d1", crash={("spec-mtpe-n8", 1, "first"), ("spec-mtpe-n8", 6, "first")},
                            retried={("spec-mtpe-n8", 1, "retry"), ("spec-mtpe-n8", 6, "retry")},
                            xid={("spec-mtpe-n8", 1, "retry")})
        self.assertEqual(got, {"spec-mtpe-n8": "failing"})

    def test_nc_3_the_same_at_eight_in_d3(self):
        got = self.scenario("d3", crash={("spec-mtpe-n2-c8", 2, "first"), ("spec-mtpe-n2-c8", 5, "first")},
                            retried={("spec-mtpe-n2-c8", 2, "retry"), ("spec-mtpe-n2-c8", 5, "retry")},
                            xid={("spec-mtpe-n2-c8", 2, "retry")})
        self.assertEqual(got, {"spec-mtpe-n2-c8": "failing"})

    def test_a_collapse_in_two_blocks_is_not_a_crash(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", retried={("spec-mtpe-n7", 1, "retry"), ("spec-mtpe-n7", 4, "retry")})
            for r in (1, 4):
                edit(d / "sq1" / f"spec-mtpe-n7__rep{r}.json",
                     lambda x: [row.update(draft_n_accepted=0) for row in x["rows"]])
            rc, out = report(d)
        self.assertEqual(rc, 0, out)
        self.assertIn("acceptance collapsed", out)
        self.assertEqual(self.verdicts(out, "d1")["spec-mtpe-n7"], "ok")

class OneCrashRuleInEveryRun(unittest.TestCase):
    """K1: the registered crash rule, the same in D1, D2 and D3 (per level)."""

    LINE = (FIX / "kernel_xid109.log").read_text()

    def run_d3(self, crash, retried, xid=(), xid_pids=(), kernel_extra=""):
        """xid: (arm, rep, attempt) whose server gets an Xid 109; xid_pids: other pids."""
        pids = [pid_of("d3", *k) for k in xid] + list(xid_pids)
        with tempfile.TemporaryDirectory() as t:
            d = build("d3", Path(t) / "d3_x", crash=crash, retried=retried)
            (d / "kernel.log").write_text("".join(self.LINE.replace("pid=2796053", f"pid={p_}")
                                                  for p_ in pids) + kernel_extra or "-- No entries --\n")
            return report(d)

    def test_an_xid_block_and_an_ordinary_crash_block_are_crashing(self):
        # recheck probe5's S4
        crash = {("spec-mtpe-n2-c8", r, a) for r in (1, 6) for a in ("first", "retry")}
        rc, out = self.run_d3(crash, {("spec-mtpe-n2-c8", r, "retry") for r in (1, 6)}, xid={("spec-mtpe-n2-c8", 1, "first")})
        self.assertEqual(rc, 0, out)
        self.assertIn("- spec-mtpe-n2-c8: crashing at its level, cause not separable from the host "
                      "(crashes in blocks [1, 6]", out)
        self.assertIn("- 8. not scored", out)
        self.assertIn("- interaction spec-mtpe-n2-c8: not judged", out)
        self.assertRegex(out, r"\| MTP depth 2 with requests in flight \| at 8 only, in two of three repeats \| [^|]*"
                              r"spec-mtpe-n2-c8: crashing, cause not separable from the host;[^|]* \| - \|")

    def test_an_xid_against_another_pid_does_not_count_as_one(self):
        crash = {("spec-mtpe-n2-c8", r, a) for r in (1, 6) for a in ("first", "retry")}
        rc, out = self.run_d3(crash, {("spec-mtpe-n2-c8", r, "retry") for r in (1, 6)}, xid_pids=(4242, 4343))
        self.assertIn("- spec-mtpe-n2-c8: failing at its level (crashes in blocks [1, 6])", out)
        self.assertNotIn("crashing at its level", out)
        self.assertNotIn("[Xid 109 against its server]", out)

    def test_an_xid_on_the_first_attempt_with_a_counted_retry_still_counts_its_block(self):
        crash = {("spec-mtpe-n2-c8", r, "first") for r in (1, 6)}
        rc, out = self.run_d3(crash, {("spec-mtpe-n2-c8", r, "retry") for r in (1, 6)}, xid={("spec-mtpe-n2-c8", 1, "first"), ("spec-mtpe-n2-c8", 6, "first")})
        self.assertEqual(rc, 0, out)
        self.assertIn("64 of 64 cells counted", out)
        self.assertIn("- spec-mtpe-n2-c8: crashing at its level", out)

    def test_an_xid_where_a_baseline_at_that_level_has_one_costs_only_its_block(self):
        crash = {("spec-mtpe-n2-c8", r, a) for r in (1, 6) for a in ("first", "retry")} | \
            {("baseline-c8", 3, "first")}
        retried = {("spec-mtpe-n2-c8", r, "retry") for r in (1, 6)} | {("baseline-c8", 3, "retry")}
        # every crash of the arm an Xid 109: the first attempts and their retries
        rc, out = self.run_d3(crash, retried, xid={("spec-mtpe-n2-c8", r, a) for r in (1, 6) for a in ("first", "retry")}
                              | {("baseline-c8", 3, "first")})
        self.assertEqual(rc, 0, out)
        self.assertNotIn("spec-mtpe-n2-c8: crashing", out)
        self.assertNotIn("spec-mtpe-n2-c8: failing", out)
        self.assertNotIn("- spec-mtpe-n2-c8: a crash that counts", out)

    def test_an_xid_at_another_level_does_not_excuse_one_at_eight(self):
        # recheck probe5's S7: the one-slot baseline's Xid 109 is at another level
        crash = {("spec-mtpe-n2-c8", r, a) for r in (2, 5) for a in ("first", "retry")} | {("baseline", 3, "first")}
        retried = {("spec-mtpe-n2-c8", r, "retry") for r in (2, 5)} | {("baseline", 3, "retry")}
        rc, out = self.run_d3(crash, retried, xid={("spec-mtpe-n2-c8", 2, "first"), ("spec-mtpe-n2-c8", 5, "first"),
                                                       ("baseline", 3, "first")})
        self.assertEqual(rc, 0, out)
        self.assertIn("- spec-mtpe-n2-c8: crashing at its level", out)

    def test_a_baseline_crashing_at_eight_leaves_that_level_not_judged(self):
        crash = {("baseline-c8", r, a) for r in (2, 5) for a in ("first", "retry", "retry2")}
        retried = {("baseline-c8", r, a) for r in (2, 5) for a in ("retry", "retry2")}
        rc, out = self.run_d3(crash, retried)
        self.assertEqual(rc, 0, out)
        for arm in ("spec-mtpe-n2-c8", "spec-mtpe-n1-c8"):
            self.assertIn(f"- {arm}: not judged: compared with baseline-c8, failing at its level", out)
        self.assertIn("- interaction spec-mtpe-n2-c8: not judged", out)
        self.assertIn("- 8. not scored", out)
        self.assertRegex(out, r"- spec-mtpe-n2-c4: (faster|slower|not shown)")
        self.assertIn("spec-mtpe-n2-c8: not judged", out[out.index("table of conditions"):])

    def test_a_failing_baseline_in_d1_leaves_every_arm_not_judged(self):
        crash = {("baseline", r, a) for r in (2, 5) for a in ("first", "retry", "retry2")}
        retried = {("baseline", r, a) for r in (2, 5) for a in ("retry", "retry2")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d1", Path(t) / "d1_x", crash=crash, retried=retried))
        self.assertIn("- spec-ext-n4: not judged: compared with baseline, failing in this run", out)
        self.assertIn("- 4. not scored", out)

    def test_in_d1_either_baseline_failing_blocks_every_arm(self):
        # an arm's estimate uses both baselines, so either one failing blocks it
        crash = {("baseline-b", r, a) for r in (2, 5) for a in ("first", "retry", "retry2")}
        retried = {("baseline-b", r, a) for r in (2, 5) for a in ("retry", "retry2")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d1", Path(t) / "d1_x", crash=crash, retried=retried))
        self.assertEqual(rc, 0, out)
        for arm in D.RUNS["d1"]["arms"]:
            if not D.is_baseline(arm):
                self.assertIn(f"- {arm}: not judged: compared with baseline-b, failing in this run", out)

    def test_in_d2_a_failing_baseline_blocks_only_its_stopping_mode(self):
        crash = {("baseline-cap", r, a) for r in (2, 5) for a in ("first", "retry", "retry2")}
        retried = {("baseline-cap", r, a) for r in (2, 5) for a in ("retry", "retry2")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d2", Path(t) / "d2_x", crash=crash, retried=retried))
        self.assertEqual(rc, 0, out)
        for d_ in (1, 2, 4):
            self.assertIn(f"- spec-mtpe-n{d_}-cap: not judged: compared with baseline-cap, failing in this run", out)
            self.assertRegex(out, rf"- spec-mtpe-n{d_}: (faster|slower|not shown)")
        self.assertIn("- 5. not scored", out)

    def test_an_interaction_is_not_judged_when_an_arm_is_crashing(self):
        out = verdicts("d3", {"spec-mtpe-n2": E(1.3, 0.1, 0.4), "spec-mtpe-n2-c8": E(1.0, -0.1, 0.1)},
                       ia={"spec-mtpe-n2-c8": E(0.8, -0.4, -0.1)}, crashing={"spec-mtpe-n2-c8": [1, 2]})
        self.assertIn("- interaction spec-mtpe-n2-c8: not judged", out)


class TheReportsFurtherGuards(unittest.TestCase):
    """The recheck's surviving mutants, each with a test that fails under it."""

    def test_a_failing_retry_list_says_why_on_stderr(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(D, "retries", side_effect=KeyError("x")), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = D.entry(["--retries", "1", "nowhere"])
        self.assertEqual(rc, 3)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("KeyError: 'x'", err.getvalue())

    def test_the_conditions_table_is_the_registrations_verbatim(self):
        text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        part = text.split("\n## Phase D", 1)[1].split("\n### D1", 1)[0]
        rows = {}
        for line in part.splitlines():
            if line.startswith("| ") and not line.startswith("|---"):
                c = [x.strip() for x in line.strip("|").split("|")]
                rows[c[0]] = c[-1]
        for cond, cell, *_ in D.CONDITIONS:
            self.assertIn(cond, rows, "a condition the registration's table does not name")
            self.assertEqual(cell, rows[cond], cond)
        self.assertEqual(len(D.CONDITIONS), len(rows) - 1)

    def retries(self, d):
        """D.retries, a refusal turned into a test failure rather than an error."""
        try:
            return D.retries(d, 1)
        except SystemExit as e:
            self.fail(f"the retries were refused: {e}")

    def test_retries_run_in_the_order_they_were_created(self):
        # created: spec-mtpe-n8 rep3's retry, then baseline rep5's; names sort the other way
        crash = {("spec-mtpe-n8", 3, "first"), ("baseline", 5, "first")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d1", Path(t) / "d1_x", crash=crash,
                                   retried={("spec-mtpe-n8", 3, "retry"), ("baseline", 5, "retry")}))
        self.assertRegex(out, r"\| 5 \| baseline \| retry \| spec-mtpe-n8 \(block 3, retry\) \|")

    def drafting_row(self, out, arm):
        m = re.search(rf"^\| {arm} \| (\d+) \| (\d+) \| [^|]+ \| (\S+) \|", out, re.M)
        self.assertIsNotNone(m, out)
        return int(m.group(1)), int(m.group(2)), m.group(3)

    def test_drafting_in_d1_counts_only_the_kept_prompts_from_the_log(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", logs=True)
            # the first prompt left out, by one short baseline request
            edit(d / "sq1" / "baseline__rep0.json",
                 lambda r: r["rows"][0].update(predicted_n=20, finish_reason="stop"))
            data, _ = D.load(d)
            rc, out = report(d)
        rows = [r for (rep_, a), res in data["cells"].items() if a == "spec-mtpe-n7" for r in res["rows"]
                if r["tag"] != TAGS[0]]
        drafted, accepted, steps = self.drafting_row(out, "spec-mtpe-n7")
        self.assertEqual(drafted, sum(r["draft_n"] for r in rows))
        self.assertEqual(accepted, sum(r["draft_n_accepted"] for r in rows))
        self.assertEqual(int(steps), sum(r["predicted_n"] - 1 - r["draft_n_accepted"] for r in rows))

    def test_steps_are_accept_calls_not_drafts_generated(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", logs=True, extra_drafts=3)
            data, _ = D.load(d)
            rc, out = report(d)
        rows = [r for (rep_, a), res in data["cells"].items() if a == "spec-mtpe-n7" for r in res["rows"]]
        drafted, accepted, steps = self.drafting_row(out, "spec-mtpe-n7")
        self.assertEqual(int(steps), sum(r["predicted_n"] - 1 - r["draft_n_accepted"] for r in rows))

    def test_a_log_whose_lines_do_not_pair_with_the_requests_is_not_read(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", logs=True)
            data, _ = D.load(d)
            res = data["cells"][(0, "spec-mtpe-n7")]
            self.assertIsNotNone(D.log_requests(res))
            lp = Path(res["_dir"]) / res["server_log"]
            lp.write_text(lp.read_text() + lp.read_text().splitlines(keepends=True)[-1])
            try:
                got = D.log_requests(res)
            except Exception as e:                       # noqa: BLE001 - a raise is a failure here
                self.fail(f"log_requests raised {type(e).__name__} on a log that does not pair")
            self.assertIsNone(got)

    def test_a_retry_with_neither_marker_gives_no_verdicts(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", crash={("spec-mtpe-n8", 3, "first")},
                      retried={("spec-mtpe-n8", 3, "retry")})
            (d / "retry_spec-mtpe-n8_rep3" / "RUN_COMPLETE.json").unlink()
            rc, out = report(d)
        self.assertEqual(rc, 1)
        self.assertIn("retry_spec-mtpe-n8_rep3 has neither RUN_COMPLETE.json nor RUN_FAILED.json", out)

    def test_a_retry_with_other_target_files_gives_no_verdicts(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", crash={("spec-mtpe-n8", 3, "first")},
                      retried={("spec-mtpe-n8", 3, "retry")})
            edit(d / "retry_spec-mtpe-n8_rep3" / "manifest.json",
                 lambda m_: m_["target_files"][1].update(sha256="0" * 64))
            rc, out = report(d)
        self.assertEqual(rc, 1)
        self.assertIn("hashed another target than sq1", out)

    def test_a_retry_with_other_libraries_gives_no_verdicts(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", crash={("spec-mtpe-n8", 3, "first")},
                      retried={("spec-mtpe-n8", 3, "retry")})
            edit(d / "retry_spec-mtpe-n8_rep3" / "manifest.json",
                 lambda m_: m_.update(server_lib_sha256={"libllama.so": "z" * 64}))
            rc, out = report(d)
        self.assertEqual(rc, 1)
        self.assertIn("hashed other libraries when it started", out)

    def test_the_mapped_reference_is_the_first_arm_run(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            # the last arm-run of the square maps another CUDA library
            edit(d / "sq1" / "spec-ext-n4__rep7.json",
                 lambda r: r.update(server_mapped={"/usr/lib/libcuda.so.1": {"size": 1, "sha256": "e" * 64}}))
            self.assertEqual(self.retries(d), [("spec-ext-n4", 7)])

    def test_d2s_ignore_eos_arms_short_of_512_are_not_run_wide(self):
        # 32 of 64, every ignore_eos arm, baseline-cap among them, but not the free-stop baseline
        with tempfile.TemporaryDirectory() as t:
            d = build("d2", Path(t) / "d2_x")
            for f in (d / "sq1").glob("*-cap__rep*.json"):
                edit(f, lambda r: r["rows"][3].update(predicted_n=511))
            self.assertEqual(len(self.retries(d)), 32)

    def test_d1s_speculative_types_not_starting_are_not_run_wide(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            for f in (d / "sq1").glob("*__rep*.json"):
                if not D.is_baseline(f.name.split("__")[0]):
                    edit(f, lambda r: r["server_log_facts"].update(spec_started=False))
            self.assertEqual(len(self.retries(d)), 48)

    def test_a_reason_the_baselines_share_is_run_wide(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d2", Path(t) / "d2_x")
            for f in (d / "sq1").glob("*__rep*.json"):
                if "-cap" in f.name or "baseline__" in f.name:
                    edit(f, lambda r: r.update(cpus_allowed="8-15"))
            with self.assertRaises(SystemExit) as cm:
                D.retries(d, 1)
        self.assertIn("the baselines among them", str(cm.exception))

    def test_a_crash_is_not_a_run_wide_reason(self):
        crash = {(a, r, "first") for r in range(5) for a in D.RUNS["d1"]["arms"]}
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x", crash=crash)
            self.assertEqual(len(self.retries(d)), 40)

    def test_a_quarter_of_the_square_is_not_run_wide(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d1", Path(t) / "d1_x")
            for f in sorted((d / "sq1").glob("*__rep*.json"))[:20]:
                edit(f, lambda r: r.update(cpus_allowed="8-15"))
            self.assertEqual(len(self.retries(d)), 20)


class TheDriverStopsAndLeavesItsReason(unittest.TestCase):
    """F3, F5, F6 and the bounded cleanup, under the stub kit."""

    def kit(self):
        return TheDriverUnderStubs().kit(Path(scratch()))

    def drive(self, t, limit=120, **env):
        e = {"HOME": str(t / "home"), "PATH": f"{t / 'bin'}:/usr/bin:/bin", "D_RUN": "d1", **env}
        t0 = __import__("time").monotonic()
        p_ = run_bounded(["bash", str(t / "repo" / "bench" / "run_d.sh")], e, limit)
        if p_ is None:
            self.fail(f"the driver did not finish within {limit} s")
        runs = sorted((t / "repo" / "results").glob("d1_*")) if (t / "repo" / "results").exists() else []
        return p_, (runs[0] if runs else None), __import__("time").monotonic() - t0

    def test_a_run_wide_reason_stops_the_run_and_is_written_down(self):
        t = self.kit()
        (t / "state" / "common_reason").write_text("64 of the square's 64 first arm-runs do not count\n")
        p_, out, _ = self.drive(t)
        self.assertNotEqual(p_.returncode, 0)
        self.assertIn("64 of the square's 64 first arm-runs do not count", p_.stderr)
        self.assertTrue((out / "STOPPED.txt").exists())
        self.assertIn("64 of the square's 64", (out / "STOPPED.txt").read_text())
        self.assertFalse((out / "RUN_COMPLETE").exists())

    def test_a_refusal_before_the_run_leaves_no_directory(self):
        t = self.kit()
        f = next((t / "repo" / "models" / "UD-IQ4_XS").glob("*00002-of-00002.gguf.sha256ok"))
        f.write_text("0" * 64 + "  x\n")
        p_, out, _ = self.drive(t)
        self.assertNotEqual(p_.returncode, 0)
        self.assertIsNone(out)
        self.assertEqual(list((t / "home").glob(".gpu-in-use.lock")), [])

    def test_a_running_llama_server_is_refused(self):
        t = self.kit()
        (t / "state" / "server_running").write_text("")
        p_, out, _ = self.drive(t)
        self.assertIn("REFUSED: a llama-server is running", p_.stderr)
        self.assertIsNone(out)

    def test_a_port_in_use_is_refused(self):
        t = self.kit()
        (t / "state" / "port_busy").write_text("")
        p_, out, _ = self.drive(t)
        self.assertIn("REFUSED: port 18131 is in use", p_.stderr)
        self.assertIsNone(out)

    def test_a_split_of_another_size_is_refused(self):
        t = self.kit()
        f = next((t / "repo" / "models" / "UD-IQ4_XS").glob("*00002-of-00002.gguf"))
        with open(f, "r+b") as fh:
            fh.truncate(f.stat().st_size - 1)
        p_, out, _ = self.drive(t)
        self.assertIn("is not the registered 11520258240 bytes", p_.stderr)
        self.assertIsNone(out)

    def test_a_clock_check_that_hangs_says_so_and_leaves_nothing(self):
        t = self.kit()
        (t / "state" / "settings_hang").write_text("")
        p_, out, elapsed = self.drive(t)
        self.assertIn("timed out after 3 s (before the run)", p_.stderr)
        self.assertIsNone(out)
        self.assertLess(elapsed, 30)

    def test_a_cleanup_whose_observations_hang_is_bounded(self):
        t = self.kit()
        (t / "state" / "mode_sq1").write_text("hangafter")
        p_, out, elapsed = self.drive(t, limit=60)
        self.assertIn("timed out after 3 s (at the end)", p_.stderr)
        self.assertTrue((out / "STOPPED.txt").exists())
        self.assertIn("timed out", (out / "STOPPED.txt").read_text())
        self.assertEqual((out / "kernel.log").read_text().strip(), "KERNEL LOG UNAVAILABLE")
        self.assertFalse((out / "RUN_COMPLETE").exists())
        self.assertEqual(list((t / "home").glob(".gpu-in-use.lock")), [])
        self.assertLess(elapsed, 40)

    def test_a_run_stopped_by_a_signal_says_so(self):
        import signal as sg
        import time
        t = self.kit()
        (t / "state" / "mode_sq1").write_text("hang")
        e = {"HOME": str(t / "home"), "PATH": f"{t / 'bin'}:/usr/bin:/bin", "D_RUN": "d1"}
        e = kit_tmpdir([str(t / "repo" / "bench" / "run_d.sh")], e)
        p_ = subprocess.Popen(["bash", str(t / "repo" / "bench" / "run_d.sh")], env=e, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)

        def term_once_running(proc):
            t0 = time.monotonic()
            while not (t / "state" / "runner_hanging").exists():
                if time.monotonic() - t0 > 60 or proc.poll() is not None:
                    self.fail("the stub runner never started")
                time.sleep(0.2)
            proc.send_signal(sg.SIGTERM)
        # the driver's group is killed before the driver is reaped, while its id is still the driver's
        _, err, timed_out = end_session(p_, 60, term_once_running)
        self.assertFalse(timed_out, "the driver did not end within 60 s of a TERM")
        self.assertEqual(p_.returncode, 143)
        out = next((t / "repo" / "results").glob("d1_*"))
        # a TERM during spawn's wait for the pid file runs the trap under the
        # runner's console redirect, so the line is in one or the other
        console = (out / "sq1.console").read_text() if (out / "sq1.console").exists() else ""
        self.assertIn("stopped by signal SIGTERM", err + console)
        self.assertTrue((out / "STOPPED.txt").exists())
        self.assertIn("stopped by signal SIGTERM", (out / "STOPPED.txt").read_text())
        self.assertFalse((out / "RUN_COMPLETE").exists())
        self.assertEqual(list((t / "home").glob(".gpu-in-use.lock")), [])

    def test_a_retry_list_that_failed_on_stdout_still_gives_its_reason(self):
        t = self.kit()
        (t / "state" / "reason_on_stdout").write_text("No verdicts: the report itself failed: KeyError: 'x'\n")
        p_, out, _ = self.drive(t)
        self.assertNotEqual(p_.returncode, 0)
        self.assertTrue((out / "STOPPED.txt").exists())
        self.assertIn("KeyError: 'x'", (out / "STOPPED.txt").read_text())

    def test_the_runner_gets_a_whitelisted_environment(self):
        t = self.kit()
        p_, out, _ = self.drive(t, GLIBC_TUNABLES="glibc.malloc.arena_max=2", MALLOC_ARENA_MAX="2",
                                LD_AUDIT="", SOMETHING_NOBODY_LISTED="1")
        self.assertEqual(p_.returncode, 0, p_.stderr)
        keys = {x.split("=", 1)[0] for x in (t / "state" / "env_sq1").read_text().splitlines() if "=" in x}
        for k in ("GLIBC_TUNABLES", "MALLOC_ARENA_MAX", "LD_AUDIT", "SOMETHING_NOBODY_LISTED"):
            self.assertNotIn(k, keys)
        allowed = {"PATH", "HOME", "LANG", "LC_ALL", "TZ", "USER", "LLAMA_SERVER_BIN", "PYTHONDONTWRITEBYTECODE",
                   "PWD", "SHLVL", "_", "OLDPWD"}
        extra = sorted(k for k in keys if k not in allowed and not k.startswith(("BENCH_", "MODEL_")))
        self.assertEqual(extra, [])


class TheLoadPilotRunsNoSampler(unittest.TestCase):
    """K2: the GPU and host samplers do not run during the load pilot."""

    def test_no_trace_and_no_host_log(self):
        k = TheDriverUnderStubs()
        p_, out, log, t = k.drive(D_RUN="", D_PILOT="load")
        self.assertEqual(p_.returncode, 0, p_.stderr)
        self.assertFalse((out / "telemetry.csv").exists())
        self.assertFalse((out / "host.log").exists())
        self.assertTrue((out / "RUN_COMPLETE").exists())

    def test_every_file_carries_the_runs_start_as_its_time(self):
        p_, out, log, _ = TheDriverUnderStubs().drive(modes={"on": "stamped"}, D_RUN="", D_PILOT="load")
        self.assertEqual(p_.returncode, 0, p_.stderr)
        self.assertTrue((out / "on" / "arm__rep0.json").exists())
        times = {os.lstat(x).st_mtime for x in [out, *out.rglob("*")]}
        self.assertEqual(len(times), 1, sorted(times))


class TheDriversTmpdirIsInTheKit(unittest.TestCase):
    def test_kit_tmpdir(self):
        t = Path(scratch())
        drv = str(t / "repo" / "bench" / "run_d.sh")
        e = kit_tmpdir(["bash", drv], {"PATH": "/usr/bin"})
        self.assertEqual(e, {"PATH": "/usr/bin", "TMPDIR": str(t / "tmp")})
        self.assertTrue((t / "tmp").is_dir())
        self.assertEqual(kit_tmpdir(["bash", drv], {"TMPDIR": "/x"}), {"TMPDIR": "/x"})
        self.assertEqual(kit_tmpdir(["bash", str(ROOT / "bench" / "gpu_state.sh")], {}), {})


class TheSpawnedAreStoppedByIdentity(unittest.TestCase):
    """tests/descent.py stop-spawned: a pid read from a file is stopped, with what is below it, only when it
    leads its group below the driver; a pid that names another process is left alone and named. The stub
    runner no longer uses it: the drivers record each job's identity, and the stub kills the samplers from
    those records with bench/own_signal.py --tree KILL."""

    def test_a_group_below_the_driver_is_stopped_and_another_process_is_not(self):
        d = Path(scratch())
        mine, theirs = d / "mine.pid", d / "theirs.pid"
        # the known negative: a group leader of the test's own, not below the stand-in driver
        other = subprocess.Popen(["sleep", "60"], start_new_session=True)
        theirs.write_text(f"{other.pid}\n")
        leader = ("import os, sys, time; os.setsid(); open(sys.argv[1] + '.tmp', 'w').write(str(os.getpid())); "
                  "os.rename(sys.argv[1] + '.tmp', sys.argv[1]); time.sleep(60)")
        script = (f'{sys.executable} -c "{leader}" {mine} & '
                  f'while [ ! -s {mine} ]; do sleep 0.01; done; '
                  f'{sys.executable} {ROOT / "tests" / "descent.py"} stop-spawned stand-in-driver {mine} {theirs}; '
                  'echo "rc=$?"')
        try:
            with Adopted() as adopted:
                try:
                    p = subprocess.run(["bash", "-c", script, "stand-in-driver"], capture_output=True, text=True,
                                       timeout=60)
                    pid = int(mine.read_text())
                    gone = until_true(lambda: (stat(pid) or ["Z"])[0] == "Z", 10)
                    other_alive = other.poll() is None
                finally:
                    adopted.stop()
        finally:
            other.kill()
            other.wait()
        self.assertIn("rc=1", p.stdout, p.stderr)
        self.assertTrue(gone, "the group below the driver was not stopped")
        self.assertTrue(other_alive, "a process not below the driver was stopped")
        self.assertIn(f"pid {other.pid} ({theirs}) is not a group leader below stand-in-driver", p.stderr)


def until_true(cond, limit: float) -> bool:
    import time
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


class TheMutationRunner(unittest.TestCase):
    """tests/mutate.py itself: its worker count and a test that does not end."""

    @staticmethod
    def mutate():
        spec = importlib.util.spec_from_file_location("mutate_under_test", ROOT / "tests" / "mutate.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def test_mutate_jobs_must_be_a_positive_whole_number(self):
        m = self.mutate()
        for bad in ("x", "0", "-1", "2.5", "1e3", "\u0663", "\u00b2"):
            with mock.patch.dict(os.environ, {"MUTATE_JOBS": bad}):
                with self.assertRaises(SystemExit) as cm:
                    m.jobs()
            self.assertIn("positive whole number", str(cm.exception))
        with mock.patch.dict(os.environ, {"MUTATE_JOBS": "3"}):
            self.assertEqual(m.jobs(), 3)
        with mock.patch.dict(os.environ, {"MUTATE_JOBS": ""}):
            self.assertEqual(m.jobs(), max(1, (os.cpu_count() or 1) - 2))

    def test_a_test_that_does_not_end_is_errored_and_its_children_killed(self):
        import time
        m = self.mutate()
        d = Path(scratch())
        # The child outlives any wait below by far, so a group kill that missed
        # it is seen; the wait ends as soon as it is gone. It once outlived a
        # 5 s wait on a loaded host (once in 508 runs), and the hung test needs
        # time to start before the timeout, or it writes no pid.
        (d / "t_hang.py").write_text(
            "import subprocess, time, unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test(self):\n"
            # outside the mirror: the run's parent finds it by descent, whatever its working directory
            "        c = subprocess.Popen(['sleep', '3600'], cwd='/')\n"
            "        open('child.pid', 'w').write(str(c.pid))\n"
            "        time.sleep(120)\n")
        m.TIMEOUT = 10

        def running(child: int) -> bool:
            # gone or a zombie; the process can be reaped between two reads
            try:
                return "Z" not in Path(f"/proc/{child}/stat").read_text().split()[2]
            except OSError:
                return False
        # what the run's parent fails to kill comes up to this process and is stopped from here, by
        # descent: a recorded pid, once reaped, can be another process's
        with Adopted() as adopted:
            try:
                t0 = time.monotonic()
                got = m.run("t_hang", d)
                took = time.monotonic() - t0
                child = int((d / "child.pid").read_text())
                t1 = time.monotonic()
                while running(child) and time.monotonic() - t1 < 60:
                    time.sleep(0.1)
                alive = running(child)
            finally:
                stopped, rest = adopted.stop()
        self.assertEqual(got, "timeout")
        self.assertLess(took, 60)
        self.assertFalse(alive, "the hung test's child outlived it")
        self.assertEqual((stopped, rest), ([], []), "the run's parent left processes")
        (d / "x.txt").write_text("good\n")
        with mock.patch.object(m, "run", lambda test, cwd, killed=None, alive=None, errs=None: "timeout"):
            line, k = m.one(("x", "x.txt", "good", "bad", "t"), d)
        self.assertEqual((d / "x.txt").read_text(), "good\n")
        self.assertEqual((line, k), ("ERRORED  x: the test did not finish within 10 s", 1))

    def test_each_run_has_its_own_tmpdir_and_no_stdin(self):
        m = self.mutate()
        d = Path(scratch())
        (d / "t_env.py").write_text(
            "import os, sys, tempfile, unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test(self):\n"
            "        open('seen.txt', 'w').write(os.environ.get('TMPDIR', '') + '\\n' + tempfile.gettempdir()\n"
            "                                    + '\\n' + repr(sys.stdin.read()))\n")
        self.assertEqual(m.run("t_env", d), "ok")
        tmpdir, gettemp, stdin = (d / "seen.txt").read_text().split("\n")
        self.assertEqual(Path(tmpdir).parent, d.parent)
        self.assertEqual(gettemp, tmpdir)
        self.assertFalse(Path(tmpdir).exists(), "the run's TMPDIR was left behind")
        self.assertEqual(stdin, "''")

    def test_what_the_run_left_is_killed_by_descent_and_a_bystander_in_the_mirror_is_not(self):
        import signal as sg
        import time
        m = self.mutate()
        d = Path(scratch())
        outside = Path(scratch())
        loop = "while :; do sleep 1; done"
        # the run leaves three loops, each in a session of its own: in the mirror, in its TMPDIR, and
        # beside both; all three are its, whatever their working directory
        (d / "t_leak.py").write_text(
            "import os, subprocess, unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test(self):\n"
            "        def loop(cwd):\n"
            f"            return subprocess.Popen(['bash', '-c', {loop!r}], cwd=cwd, start_new_session=True,\n"
            "                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,\n"
            "                                    stderr=subprocess.DEVNULL).pid\n"
            f"        pids = [loop('.'), loop(os.environ['TMPDIR']), loop({str(outside)!r})]\n"
            "        open('pids', 'w').write(' '.join(map(str, pids)))\n")

        def running(pid: int) -> bool:
            try:
                return "Z" not in Path(f"/proc/{pid}/stat").read_text().split()[2]
            except OSError:
                return False
        # the known negative: the same loop in the mirror, started here and not by the run
        bystander = subprocess.Popen(["bash", "-c", loop], cwd=d, start_new_session=True,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        killed: list[int] = []
        pids: list[int] = []
        try:
            # the run's loops, if its parent fails to kill them, come up to this process and are stopped
            # from here, by descent; the bystander was here before, and is the test's to end
            with Adopted() as adopted:
                try:
                    got = m.run("t_leak", d, killed)
                    pids = [int(x) for x in (d / "pids").read_text().split()]
                    t0 = time.monotonic()
                    while any(running(x) for x in pids) and time.monotonic() - t0 < 10:
                        time.sleep(0.05)
                    alive = [running(x) for x in pids]
                    # read, not poll(): reaped, its group's id would no longer be its own for the kill below
                    bystander_alive = running(bystander.pid)
                finally:
                    stopped, rest = adopted.stop()
        finally:
            # its group, its loop's sleep with it; not yet reaped, so the group's id is still its own
            with contextlib.suppress(ProcessLookupError):
                os.killpg(bystander.pid, sg.SIGKILL)
            bystander.wait()
        self.assertEqual((stopped, rest), ([], []), "the run's parent left processes")
        self.assertEqual(got, "ok")
        self.assertEqual(alive, [False, False, False], "a process the run left outlived it")
        for pid in pids:
            self.assertIn(pid, killed)
        self.assertTrue(bystander_alive, "a process the run did not start was killed")
        # a mutation's line says what was killed after its run
        (d / "x.txt").write_text("good\n")
        with mock.patch.object(m, "run", lambda test, cwd, k=None, alive=None, errs=None: (k.extend([1, 2]), "failed")[1]):
            line, n = m.one(("x", "x.txt", "good", "bad", "t"), d)
        self.assertEqual((line, n), ("caught   x (killed 2 processes it left)", 0))

    def test_a_control_that_fails_is_printed_with_its_traceback(self):
        m = self.mutate()
        d = Path(scratch())
        (d / "t_fails.py").write_text(
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test(self):\n"
            "        self.assertEqual('seen', 'the line that failed')\n")
        errs: list[str] = []
        self.assertEqual(m.run("t_fails", d, errs=errs), "failed")
        lines = m.failed_control("t_fails", errs)
        self.assertEqual(lines[0], "CONTROL FAILED t_fails: it does not pass on the unmutated tree")
        self.assertTrue(any("AssertionError: 'seen' != 'the line that failed'" in x for x in lines), lines)
        self.assertTrue(all(x.startswith("    ") for x in lines[1:]), lines)
        # a run that did not finish wrote nothing it kept
        self.assertEqual(m.failed_control("t", []),
                         ["CONTROL FAILED t: it does not pass on the unmutated tree",
                          "    (nothing on stderr: the run did not finish)"])

    def test_the_census_holds_the_registered_list_to_the_source(self):
        m = self.mutate()
        self.assertEqual(m.census_problems(m.REGISTERED), [])
        self.assertEqual(m.registered_by_ast(ROOT / "tests" / "mutate.py"), len(m.REGISTERED))
        # one lost, and one registered twice
        self.assertEqual(m.census_problems(m.REGISTERED[:-1]),
                         [f"CENSUS: the source constructs {len(m.REGISTERED)} mutations, the registered list "
                          f"holds {len(m.REGISTERED) - 1}"])
        twice = m.census_problems([*m.REGISTERED[:-1], m.REGISTERED[0]])
        self.assertIn(f"CENSUS: the ID {m.REGISTERED[0][0]!r} is registered 2 times", twice)
        # a list built some other way than by tuples is not counted, and says so
        d = Path(scratch())
        (d / "mut.py").write_text("MUTATIONS = [('a', 'f', 'g', 'd', 't')]\nMUTATIONS += make()\n")
        with self.assertRaisesRegex(SystemExit, "line 2 adds to MUTATIONS other than by a list of tuples"):
            m.registered_by_ast(d / "mut.py")
        # the same tuples once for each name of a written list: two names, two tuples, four more
        nested = "MUTATIONS = [('a', 'f', 'g', 'd', 't')]\nMUTATIONS += [m for n in ('x', 'y') for m in [(n, 1), (n, 2)]]\n"
        (d / "mut.py").write_text(nested)
        self.assertEqual(m.registered_by_ast(d / "mut.py"), 5)
        # a list the top level names once, as written there; not one added to afterwards
        named = "MUTATIONS = [('a', 'f', 'g', 'd', 't')]\n_X = [('b',), ('c',)]\nMUTATIONS += _X\n"
        (d / "mut.py").write_text(named)
        self.assertEqual(m.registered_by_ast(d / "mut.py"), 3)
        (d / "mut.py").write_text(named.replace("MUTATIONS += _X\n", "_X += [('d',)]\nMUTATIONS += _X\n"))
        with self.assertRaisesRegex(SystemExit, "other than by a list of tuples"):
            m.registered_by_ast(d / "mut.py")
        # not with a condition, which would leave some out, nor over names or tuples made by a call
        for other in (nested.replace("]]\n", "] if n]\n"), nested.replace("('x', 'y')", "names()"),
                      nested.replace("[(n, 1), (n, 2)]", "make(n)")):
            (d / "mut.py").write_text(other)
            with self.subTest(other=other), self.assertRaisesRegex(SystemExit, "other than by a list of tuples"):
                m.registered_by_ast(d / "mut.py")

    def test_a_kill_counts_only_when_its_assertion_was_raised_in_a_test(self):
        m = self.mutate()
        tb = ('Traceback (most recent call last):\n  File "/x/w0/tests/test_a.py", line 9, in test\n'
              '    self.check()\n  File "/x/w0/analysis/a.py", line 4, in check\n    assert n > 0\nAssertionError\n')
        self.assertEqual(m.raised_outside_tests(tb), "/x/w0/analysis/a.py:4")
        self.assertIsNone(m.raised_outside_tests(tb.replace("analysis/a.py", "tests/kit.py")))
        self.assertIsNone(m.raised_outside_tests(""))
        # end to end: the same defect, an assert in the code under test, then a test's assertion
        d = Path(scratch())
        (d / "lib.py").write_text("def f():\n    return 1\n")
        (d / "tests").mkdir()
        (d / "tests" / "__init__.py").write_text("")
        (d / "tests" / "t_lib.py").write_text(
            "import sys, unittest\nsys.path.insert(0, '.')\nimport lib\n"
            "class T(unittest.TestCase):\n    def test(self):\n        self.assertEqual(lib.f(), 1)\n")
        line, n = m.one(("in code", "lib.py", "    return 1\n", "    assert False\n", "tests.t_lib"), d)
        self.assertEqual(n, 1)
        self.assertRegex(line, r"^ERRORED  in code: the AssertionError was raised outside tests/, at .*/lib\.py:2$")
        self.assertEqual(m.bucket(line), "error kill")
        line, n = m.one(("in value", "lib.py", "    return 1\n", "    return 2\n", "tests.t_lib"), d)
        self.assertEqual((line, n, m.bucket(line)), ("caught   in value", 0, "assertion kill"))
        self.assertEqual([m.bucket(x) for x in ("SURVIVED x", "ERRORED  x: the test did not finish within 600 s",
                                                 "ANCHOR x: ...", "TCE      x: ...")],
                         ["survived", "timeout", "not executed", "not executed"])

    def test_unittests_own_frames_are_read_through_to_their_caller(self):
        m = self.mutate()

        def tb(*frames, exc="AssertionError: expected call not found."):
            return ("Traceback (most recent call last):\n"
                    + "".join(f'  File "{f}", line {n}, in f\n    x\n' for f, n in frames) + exc + "\n")
        mock_py = "/usr/lib/python3.13/unittest/mock.py"
        case_py = "/usr/lib/python3.13/unittest/case.py"
        # a mock's assert_called_with, and a self.assert*, called by a test: the test's assertion
        self.assertIsNone(m.raised_outside_tests(tb(("/x/w0/tests/test_a.py", 9), (mock_py, 1234))))
        self.assertIsNone(m.raised_outside_tests(tb(("/x/w0/tests/test_a.py", 9), (case_py, 900), (case_py, 1200))))
        # the same, called by the code under test: the code's, an error kill
        self.assertEqual(m.raised_outside_tests(tb(("/x/w0/tests/test_a.py", 9), ("/x/w0/bench/b.py", 40),
                                                   (mock_py, 1234))), "/x/w0/bench/b.py:40")
        # a bare assert in the code under test
        self.assertEqual(m.raised_outside_tests(tb(("/x/w0/tests/test_a.py", 9), ("/x/w0/analysis/a.py", 4))),
                         "/x/w0/analysis/a.py:4")
        # end to end: a mock's assertion in a test is caught; a mock's assertion in the code is not
        d = Path(scratch())
        (d / "lib.py").write_text("def f(cb):\n    cb(1)\n\ndef g(cb):\n    cb.assert_called_with(1)\n")
        (d / "tests").mkdir()
        (d / "tests" / "__init__.py").write_text("")
        (d / "tests" / "t_mock.py").write_text(
            "import sys, unittest\nfrom unittest import mock\nsys.path.insert(0, '.')\nimport lib\n"
            "class T(unittest.TestCase):\n    def test(self):\n        cb = mock.Mock()\n        lib.f(cb)\n"
            "        cb.assert_called_with(1)\n")
        line, n = m.one(("calls", "lib.py", "    cb(1)\n", "    cb(2)\n", "tests.t_mock"), d)
        self.assertEqual((line, n, m.bucket(line)), ("caught   calls", 0, "assertion kill"))
        (d / "tests" / "t_code.py").write_text(
            "import sys, unittest\nfrom unittest import mock\nsys.path.insert(0, '.')\nimport lib\n"
            "class T(unittest.TestCase):\n    def test(self):\n        cb = mock.Mock()\n        cb(1)\n"
            "        lib.g(cb)\n")
        line, n = m.one(("asks", "lib.py", "    cb.assert_called_with(1)\n", "    cb.assert_called_with(2)\n",
                         "tests.t_code"), d)
        self.assertEqual(n, 1)
        self.assertRegex(line, r"^ERRORED  asks: the AssertionError was raised outside tests/, at .*/lib\.py:5$")

    def test_an_error_kill_names_what_the_test_raised(self):
        m = self.mutate()
        tb = ('ERROR: test_x (tests.test_p.T.test_x)\n' + '-' * 70 + '\nTraceback (most recent call last):\n'
              '  File "/x/w0/tests/test_p.py", line 9, in test_x\n    p = k.run()\n'
              '  File "/x/w0/tests/test_p.py", line 60, in run\n    raise FakeServerTimeout(text)\n'
              'tests.test_p.FakeServerTimeout: the barrier held 1 of 2 warm-ups\n')
        self.assertEqual(m.raised_what(tb), "tests.test_p.FakeServerTimeout at /x/w0/tests/test_p.py:60")
        self.assertIsNone(m.raised_what(""))
        # an AssertionError is a failure's, not what an error raised
        self.assertIsNone(m.raised_what('Traceback (most recent call last):\n  File "/x/a.py", line 1, in f\n'
                                        'AssertionError: x\n'))
        # end to end: a test that raises, whose line names it
        d = Path(scratch())
        (d / "lib.py").write_text("def f():\n    return 1\n")
        (d / "tests").mkdir()
        (d / "tests" / "__init__.py").write_text("")
        (d / "tests" / "t_raise.py").write_text(
            "import sys, unittest\nsys.path.insert(0, '.')\nimport lib\n"
            "class Waited(TimeoutError):\n    pass\n"
            "class T(unittest.TestCase):\n    def test(self):\n        if lib.f() != 1:\n"
            "            raise Waited('the barrier ran out')\n")
        line, n = m.one(("waits", "lib.py", "    return 1\n", "    return 2\n", "tests.t_raise"), d)
        self.assertEqual(n, 1)
        self.assertRegex(line, r"^ERRORED  waits: the test raised tests\.t_raise\.Waited at .*/tests/t_raise\.py:9 "
                               r"instead of failing an assertion$")
        self.assertEqual(m.bucket(line), "error kill")

    def test_a_mutant_that_changes_no_ast_or_repeats_another_is_a_problem(self):
        m = self.mutate()
        d = Path(scratch())
        (d / "lib.py").write_text("def f():\n    return 1  # one\n")
        reg = [("comment", "lib.py", "# one", "# two", "t"),
               ("value", "lib.py", "return 1", "return 2", "t"),
               ("value again", "lib.py", "return 1  #", "return 2  #", "t"),
               ("value, another test", "lib.py", "return 1  #", "return 2  #", "u"),
               ("prose", "notes.md", "a", "b", "t")]
        got = m.tce_problems(reg, reg, d)
        self.assertEqual(got, {"comment": "TCE      comment: the defect leaves lib.py's AST as it was",
                               "value again": "TCE      value again: its AST of lib.py is 'value''s, run by the "
                                              "same test"})

    def test_the_census_gives_every_id_a_final_state(self):
        m = self.mutate()
        ids = [desc for desc, *_ in m.REGISTERED]
        legend = "(caught: assertion kills alone; any error in a run makes it an error kill)"
        # a shard as ci's picked() takes it: every ID has a state, the other shards' not selected
        sel = [mu for k, mu in enumerate(m.REGISTERED) if k % 3 == 1]
        lines = {d: "caught   " + d for d, *_ in sel}
        lines[sel[0][0]] = f"UNCHECKED {sel[0][0]}: its test is skipped here, with the defect in and without (t)"
        with mock.patch.object(tempfile, "gettempdir", return_value=scratch()):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                bad = m.census_end(sel, lines, (1, 3))
            self.assertEqual(bad, 0)
            states = json.loads((Path(tempfile.gettempdir()) / "mutate-census-1-of-3.json").read_text())
        self.assertEqual(set(states), set(ids))
        self.assertEqual(states[sel[0][0]], "unchecked")
        self.assertEqual({states[d] for d, *_ in sel[1:]}, {"assertion kill"})
        self.assertEqual(sum(1 for v in states.values() if v == "not selected"), len(ids) - len(sel))
        self.assertIn(f"buckets: assertion kill {len(sel) - 1}, error kill 0, timeout 0, survived 0, unchecked 1, "
                      f"not executed 0 {legend}", out.getvalue())
        # the whole list, unsharded: its census is 0 of 1, and nothing is not selected
        with mock.patch.object(tempfile, "gettempdir", return_value=scratch()):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(m.census_end(m.REGISTERED, {d: "caught   " + d for d in ids}, None), 0)
            states = json.loads((Path(tempfile.gettempdir()) / "mutate-census-0-of-1.json").read_text())
        self.assertEqual(set(states.values()), {"assertion kill"})
        # one selected and never run is a problem
        with mock.patch.object(tempfile, "gettempdir", return_value=scratch()), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(m.census_end(sel, {d: "caught   " + d for d, *_ in sel[1:]}, (1, 3)), 1)

    def test_a_process_that_outlives_the_kill_is_recorded(self):
        # a SIGKILL that does nothing stands in for a process in state D, which outlives one
        d = Path(scratch())
        rec, pidf = d / "record", d / "sleep.pid"
        code = ("import signal, sys; sys.path.insert(0, sys.argv[3]); import mutate as M; "
                "signal.pidfd_send_signal = lambda *a: None; M.KILL_SECS = 0.5; "
                "sys.exit(M.descend(sys.argv[1], ['sh', '-c', 'setsid sleep 30 </dev/null >/dev/null 2>&1 & "
                "echo $! > ' + sys.argv[2]]))")
        # the sleep outlives its parent too, comes up to this process, and is stopped from here; it holds
        # none of the pipes, or the run would wait for it to end
        with Adopted() as adopted:
            try:
                p = subprocess.run([sys.executable, "-B", "-c", code, str(rec), str(pidf), str(ROOT / "tests")],
                                   capture_output=True, text=True, timeout=60)
            finally:
                stopped, _ = adopted.stop()
        self.assertEqual(p.returncode, 0, p.stderr)
        pid = int(pidf.read_text())
        self.assertIn(f"alive {pid}", rec.read_text().splitlines())
        self.assertEqual(stopped, ["sleep 30"])

    def test_a_run_whose_parent_could_not_kill_what_it_left_is_errored(self):
        m = self.mutate()
        d = Path(scratch())
        fake = d / "fake_descend.py"
        (d / "x.txt").write_text("good\n")
        for record, want in (("4242\n", "ok"), ("4242\nalive 4243\n", "errored")):
            # the run's parent as far as run() sees it: its record, and a run whose tests passed
            fake.write_text(f"import sys\nopen(sys.argv[2], 'w').write({record!r})\nsys.stderr.write('\\nOK\\n')\n")
            killed: list[int] = []
            alive: list[int] = []
            with mock.patch.object(m, "__file__", str(fake)):
                self.assertEqual(m.run("t_none", d, killed, alive), want, record)
                line, n = m.one(("x", "x.txt", "good", "bad", "t_none"), d)
            self.assertEqual(killed, [4242])
            self.assertEqual(alive, [4243] if want == "errored" else [])
            if want == "errored":
                self.assertEqual((line, n), ("ERRORED  x: 1 processes it left still lived after the kill "
                                             "(killed 1 processes it left)", 1))
            else:
                self.assertEqual((line, n), ("SURVIVED x (killed 1 processes it left)", 1))

    def test_a_grandchild_holding_the_pipes_does_not_stall_a_timeout(self):
        import time
        m = self.mutate()
        d = Path(scratch())
        (d / "t_hold.py").write_text(
            "import subprocess, time, unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test(self):\n"
            "        c = subprocess.Popen(['sleep', '40'], start_new_session=True)\n"
            "        open('grandchild.pid', 'w').write(str(c.pid))\n"
            "        time.sleep(120)\n")
        m.TIMEOUT = 2
        # the grandchild, if the run's parent fails to kill it, comes up to this process and is stopped
        # from here, by descent
        with Adopted() as adopted:
            try:
                t0 = time.monotonic()
                got = m.run("t_hold", d)
                elapsed = time.monotonic() - t0
            finally:
                stopped, rest = adopted.stop()
        self.assertEqual(got, "timeout")
        self.assertLess(elapsed, 30)
        self.assertEqual((stopped, rest), ([], []), "the run's parent left processes")


if __name__ == "__main__":
    unittest.main()
