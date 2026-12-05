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
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "bench" / "retest_runner.py"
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

    class P:
        pid = 1

        def __init__(self, cmd, **kw):
            seen["cmd"] = cmd

    with mock.patch.object(m.subprocess, "Popen", P), \
            mock.patch.object(m, "port_is_free", lambda port: True):
        m.start_server(m.ARMS[m.arm_base(arm)], Path(tempfile.mkdtemp()) / "x.log",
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
            def __init__(self, max_workers):
                seen["workers"] = max_workers

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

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
        out = Path(tempfile.mkdtemp())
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
                mock.patch.object(m, "_server_lib_hashes", lambda: {}):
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
        out = Path(tempfile.mkdtemp())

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

    def test_the_log_is_cut_where_the_first_request_begins(self):
        m = load(BENCH_LOAD_PILOT="on")
        p = Path(tempfile.mkdtemp()) / "x.log"
        p.write_text("a startup line\nslot launch_slot_: id 0\nprint_timing: 100 tokens per second\n")
        self.assertEqual(m.cut_log_at_first_request(p), 2)
        self.assertNotIn("per second", p.read_text())
        self.assertIn("a startup line", p.read_text())

    def test_the_record_drops_every_timed_field(self):
        src = code(RUNNER)
        self.assertIn('LOAD_PILOT_DROPPED = ( "wall_s" , "aggregate_tok_s" , "aggregate" , "wall_clock" )', src)
        self.assertIn("for k in LOAD_PILOT_DROPPED : res . pop ( k , None )", src)
        self.assertIn("res [ \"server_log_lines_cut\" ] = cut_log_at_first_request ( _lp )", src)


# ---------------------------------------------------------------- report ---------
TAGS = [f"mt{81 + i}_c{i // 5}" for i in range(40)]
# env.txt's date, 2026-12-06T10:00:00+08:00, as a Unix time: the synthetic clock's zero
T0_UNIX = __import__("datetime").datetime.fromisoformat("2026-12-06T10:00:00+08:00").timestamp()
EFFECT = {"baseline": 1.0, "baseline-b": 1.0, "spec-mtpe-n7": 0.86, "spec-mtpe-n8": 0.78,
          "ngram-cache": 0.80, "ngram-mod-n24": 0.90, "ngram-map-k4v-m8": 1.0, "spec-ext-n4": 0.40,
          "spec-mtpe-n1": 1.30, "spec-mtpe-n2": 1.35, "spec-mtpe-n4": 1.15}
SPEC = {"draft-mtp": "spec-mtpe", "ngram-cache": "ngram-cache", "ngram-mod": "ngram-mod-n24",
        "ngram-map-k4v": "ngram-map-k4v-m8", "draft-simple": "spec-ext-n4"}


def effect(arm, n):
    base = D.parse(arm)[0]
    e = EFFECT[base]
    # the gain shrinks with requests in flight
    return 1 + (e - 1) * (1.0 if n == 1 else 0.5 if n == 4 else 0.2)


def build(run, d: Path, *, complete=True, pilot=False, skip=(), crash=(), retried=(),
          reasoning=(), seed=1):
    """A synthetic run directory as bench/run_d.sh leaves it.

    skip: (arm, rep) with no file; crash: (arm, rep, attempt) that crashed;
    retried: (arm, rep, attempt) to write in a retry directory; reasoning:
    (arm, rep) with reasoning text in one request.
    """
    rng = random.Random(seed)
    R = D.RUNS[run]
    arms = R["arms"]
    man = dict(D.A.MANIFEST)
    man.update({"server_bin": "/x/llama-server", "target": f"/m/{D.A.TARGET_NAME}",
                "draft": f"/m/{D.DRAFT_NAME}" if run == "d1" else None,
                "draft_sha256": D.DRAFT_SHA256 if run == "d1" else None,
                "draft_bytes": D.DRAFT_BYTES if run == "d1" else None,
                "think": R["think"], "hardcap_suffix": R["hardcap"], "load_pilot": False,
                "crash_gate": D.CRASH_GATE, "server_lib_sha256": {"libllama.so": "l" * 64},
                "schedule_seed": R["seed"], "order_mode": "williams", "repeats": 8,
                "runner_sha256": "x", "schedule": [list(arms) for _ in range(8)]})

    def manifest(sub):
        m = dict(man)
        m.update({"hardcap_arms": sorted(a for a in sub if D.parse(a)[1]),
                  "arms": {a: D.flags_of(a) for a in sub},
                  "arm_concurrency": {a: D.parse(a)[2] for a in sub},
                  "arm_ctx": {a: str(16384 * D.parse(a)[2]) for a in sub}})
        return m

    base_rate = {t: rng.uniform(90, 150) for t in TAGS}
    stop_len = {t: rng.choice([512, 512, 300, 200]) for t in TAGS}

    def record(arm, rep, attempt):
        _, cap, n = D.parse(arm)
        typ = None if D.is_baseline(arm) else D.flags_of(arm)[D.flags_of(arm).index("--spec-type") + 1]
        facts = {"spec_started": typ is not None, "spec_lines": typ is not None,
                 "spec_stats_types": [typ] if typ else [], "spec_types_added": [typ] if typ else [],
                 "spec_params": {k: str(v) for k, v in D.PARAMS.get(D.parse(arm)[0], {}).items()},
                 "n_slots": n, "n_ctx_slot": 16384}
        rows, free = [], [0.0] * n
        block = rng.gauss(0, 0.01)
        for tag in TAGS:
            r = base_rate[tag] * effect(arm, n) * math.exp(block + rng.gauss(0, 0.005)) / (1 + 0.1 * (n - 1))
            pn = 512 if (cap or R["think"] == "on") else stop_len[tag]
            ms = 1000 * pn / r
            w = min(range(n), key=lambda i: free[i])
            t0 = free[w]
            t1 = t0 + ms / 1000 + 0.05
            free[w] = t1
            dn = 0 if typ is None else pn // 2
            rows.append({"tag": tag, "predicted_n": pn, "predicted_ms": ms, "finish_reason":
                         "length" if pn == 512 else "stop", "t_start": t0, "t_end": t1, "wall_ms": (t1 - t0) * 1000,
                         "timings": {"prompt_ms": 30.0}, "draft_n": dn, "draft_n_accepted": dn // 2,
                         "content": f"text {tag}", "reasoning_content":
                         "thinking" if (arm, rep) in reasoning and tag == TAGS[3] else ""})
        return {"arm": arm, "repeat": rep if attempt == "first" else 0, "server_pid": 1000 + rep,
                "crashed": {"tag": "mt85_c0", "error": "RemoteDisconnected"} if (arm, rep, attempt) in crash else None,
                "server_identity": {"commit": "a274a3948", "model_path": f"/m/{D.A.TARGET_NAME}"},
                "server_lib_sha256": {"libllama.so": "l" * 64}, "argv": D.argv_of(man, arm),
                "cpus_allowed": "0-7", "rows": rows, "server_log_facts": facts,
                "max_client_requests_in_flight": n, "server_log": "server_logs/none.log",
                "wall_clock": {"monotonic_offset_before": T0_UNIX}}

    sq = d / "sq1"
    sq.mkdir(parents=True)
    (sq / "manifest.json").write_text(json.dumps(manifest(arms)))
    (sq / "RUN_COMPLETE.json").write_text("{}")
    for rep in range(8):
        for arm in arms:
            if (arm, rep) not in skip:
                (sq / f"{arm}__rep{rep}.json").write_text(json.dumps(record(arm, rep, "first")))
    for arm, rep, attempt in retried:
        rd = d / f"{dict(D.ATTEMPTS)[attempt]}_{arm}_rep{rep}"
        rd.mkdir()
        (rd / "manifest.json").write_text(json.dumps({**manifest([arm]), "order_mode": "cyclic", "repeats": 1}))
        (rd / f"{arm}__rep0.json").write_text(json.dumps(record(arm, rep, attempt)))
    (d / "env.txt").write_text(f"date: 2026-12-06T10:00:00+08:00\nrun: {run}  seed: {R['seed']}\n"
                               f"pilot: {1 if pilot else 0}  client cpus: 8-10\n")
    (d / "kernel.log").write_text("-- No entries --\n")
    # one sample a second from the synthetic clock's zero, SM 1800 MHz, the cap bit on every other
    head = ("timestamp, index, memory.used [MiB], utilization.gpu [%], clocks.current.graphics [MHz], "
            "clocks.current.sm [MHz], power.draw [W], temperature.gpu, pstate, clocks_event_reasons.active")
    lines = [head] + [f"2026/12/06 10:{i // 60:02d}:{i % 60:02d}.000, 0, 20000 MiB, 99 %, 1800 MHz, 1800 MHz, "
                      f"350.00 W, 60, P2, {'0x0000000000000004' if i % 2 else '0x0000000000000000'}"
                      for i in range(3600)]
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
        self.assertIn("99.286 % intervals", out)
        self.assertIn("| `ngram-cache` | yes | ngram-cache: slower | yes |", out)
        self.assertIn("| `ngram-map-k4v`, drafts of 8 | no | ngram-map-k4v-m8: not shown | - |", out)
        self.assertIn(D.SPEC_START_LINE, out)
        self.assertRegex(out, r"\| 0 \| spec-mtpe-n8 \| spec-mtpe-n7 \| 60 \| \d+ \| 1800 \| 350\.0 \| 0\.\d+ \| 0 \|")

    def test_d2(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d2", Path(t) / "d2_x"))
        self.assertEqual(rc, 0, out)
        self.assertIn("99.167 % intervals", out)
        self.assertRegex(out, r"- 5\. .*: holds")
        self.assertRegex(out, r"- 6\. .*: holds")
        self.assertIn("Share of each ignore_eos request", out)
        self.assertIn("- spec-mtpe-n1-cap:", out)

    def test_d3(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d3", Path(t) / "d3_x"))
        self.assertEqual(rc, 0, out)
        self.assertIn("99.375 % intervals", out)
        self.assertRegex(out, r"- 7\. .*: holds")
        self.assertRegex(out, r"- 8\. .*: holds")
        self.assertIn("| MTP depth 2 with requests in flight | at 8 only, weakly |", out)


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
        crash = {("ngram-cache", r, "first") for r in range(5)}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d1", Path(t) / "d1_x", crash=crash))
        self.assertEqual(rc, 0, out)
        self.assertIn("- ngram-cache: 3 counted blocks, fewer than 4; not judged", out)
        self.assertIn("- 2. not scored: ngram-cache", out)

    def test_a_d2_request_with_reasoning_text_loses_its_arm_run(self):
        with tempfile.TemporaryDirectory() as t:
            d = build("d2", Path(t) / "d2_x", reasoning={("spec-mtpe-n2", 4)})
            self.assertEqual(D.retries(d, 1), [("spec-mtpe-n2", 4)])
            rc, out = report(d)
        self.assertIn("not counted: rep4 spec-mtpe-n2 (first): 1 requests returned reasoning text", out)
        self.assertIn("63 of 64 cells counted", out)

    def test_a_d3_crash_at_four_in_flight_on_both_attempts_in_two_blocks_is_failing(self):
        crash = {("spec-mtpe-n2-c4", r, a) for r in (1, 6) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            d = build("d3", Path(t) / "d3_x", crash=crash,
                      retried={("spec-mtpe-n2-c4", r, "retry") for r in (1, 6)})
            rc, out = report(d)
        self.assertEqual(rc, 0, out)
        self.assertIn("- spec-mtpe-n2-c4: failing at its level (crashed in blocks [1, 6]); no ratio", out)
        self.assertIn("spec-mtpe-n2-c4: failing", out)

    def test_one_failed_block_in_d3_is_not_failing(self):
        crash = {("spec-mtpe-n2-c4", 1, a) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d3", Path(t) / "d3_x", crash=crash,
                                   retried={("spec-mtpe-n2-c4", 1, "retry")}))
        self.assertNotIn("failing at its level", out)

    def test_a_crash_retried_successfully_in_two_blocks_is_not_failing(self):
        crash = {("spec-mtpe-n2-c8", r, "first") for r in (2, 5)}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d3", Path(t) / "d3_x", crash=crash,
                                   retried={("spec-mtpe-n2-c8", r, "retry") for r in (2, 5)}))
        self.assertEqual(rc, 0, out)
        self.assertNotIn("failing at its level", out)
        self.assertIn("64 of 64 cells counted", out)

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

    def test_the_failing_rule_is_d3s(self):
        crash = {("spec-mtpe-n8", r, a) for r in (1, 6) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build("d1", Path(t) / "d1_x", crash=crash,
                                   retried={("spec-mtpe-n8", r, "retry") for r in (1, 6)}))
        self.assertNotIn("failing at its level", out)
        self.assertIn("- spec-mtpe-n8: slower than no speculation", out)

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
        try:
            text, _ = P.read_source(None)
        except SystemExit as e:
            self.skipTest(f"Phase A's a_more output is not reachable here: {e}")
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
        p = Path(tempfile.mkdtemp())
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
        self.assertIn('BENCH_REPEATS=8 BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"', d)
        self.assertIn("    retry_round 1 retry\n    retry_round 2 retry2 ;;", d)
        self.assertIn('python3 analysis/d_report.py --retries "$n" "$OUT"', d)

    def test_the_state_check_before_and_after(self):
        d = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn('bash bench/gpu_state.sh --expect > "$OUT/gpu_state.txt"', d)
        self.assertIn('bash bench/gpu_state.sh --expect > "$OUT/gpu_state_after.txt"', d)
        self.assertLess(d.index('gpu_state_after.txt" 2>&1 \\\n  || die'),
                        d.index('date -Iseconds > "$OUT/RUN_COMPLETE"'))


if __name__ == "__main__":
    unittest.main()
