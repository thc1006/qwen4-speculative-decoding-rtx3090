"""The serial run's suite (tests/gate_suite.py): its order, its record of each test, and its environment
check at module boundaries; and tests/compare_gates.py. Synthetic modules, run by unittest as discover
would hand them over."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests import compare_gates as CG  # noqa: E402
from tests import gate_suite as GS  # noqa: E402
from tests import run_parallel as RP  # noqa: E402


def module(name: str, body: str) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__file__ = f"<{name}>"
    exec(body, m.__dict__)
    sys.modules[name] = m
    return m


TWO = """
import unittest
class C1(unittest.TestCase):
    def test_a(self): pass
    def test_b(self): pass
class C2(unittest.TestCase):
    def test_a(self): pass
"""


def run(found: unittest.TestSuite, **env) -> tuple[unittest.TestResult, dict | None]:
    """`found` wrapped as load_tests wraps it, under `env`, inside an outer suite as discover's; the result,
    and what QWEN4_TEST_RESULTS got."""
    d = tempfile.mkdtemp()
    out = Path(d) / "results.json"
    keep = {k: v for k, v in os.environ.items() if not k.startswith("QWEN4_")}
    with mock.patch.dict(os.environ, {**keep, "QWEN4_TEST_RESULTS": str(out), **env}, clear=True), \
            contextlib.redirect_stderr(io.StringIO()):
        res = unittest.TestResult()
        unittest.TestSuite([GS.wrap(found)]).run(res)
    got = json.loads(out.read_text()) if out.exists() else None
    out.unlink(missing_ok=True)
    os.rmdir(d)
    return res, got


def load(*mods) -> unittest.TestSuite:
    loader = unittest.TestLoader()
    return unittest.TestSuite([loader.loadTestsFromModule(m) for m in mods])


class TheOrder(unittest.TestCase):
    def setUp(self):
        self.a, self.b = module("gr_mod_a", TWO), module("gr_mod_b", TWO)

    def test_reversed_at_every_level(self):
        _, got = run(load(self.a, self.b), QWEN4_TEST_ORDER="reverse")
        self.assertEqual(got["order"], [f"gr_mod_{m}.{t}" for m in "ba"
                                        for t in ("C2.test_a", "C1.test_b", "C1.test_a")])

    def test_a_seed_gives_one_order_and_keeps_each_class_together(self):
        mods = [module(f"gr_mod_s{i}", TWO) for i in range(6)]
        _, one = run(load(*mods), QWEN4_TEST_ORDER="seed:7")
        _, two = run(load(*mods), QWEN4_TEST_ORDER="seed:7")
        _, plain = run(load(*mods))
        self.assertEqual(one["order"], two["order"])
        self.assertEqual(one["seed"], 7)
        self.assertNotEqual(one["order"], plain["order"])
        self.assertEqual(sorted(one["order"]), sorted(plain["order"]))
        # each class's methods, and each module's classes, one run each
        for depth in (1, 2):
            groups = [".".join(x.split(".")[:depth]) for x in one["order"]]
            runs = [g for i, g in enumerate(groups) if i == 0 or groups[i - 1] != g]
            self.assertEqual(len(runs), len(set(runs)), runs)

    def test_an_order_it_does_not_know_is_refused(self):
        with self.assertRaises(SystemExit):
            run(load(self.a), QWEN4_TEST_ORDER="sideways")


class TheRecord(unittest.TestCase):
    def test_each_test_has_its_worst_outcome(self):
        m = module("gr_mod_r", """
import unittest
class C(unittest.TestCase):
    def test_pass(self): pass
    def test_fail(self): self.assertEqual(1, 2)
    def test_error(self): raise KeyError
    @unittest.skip("no")
    def test_skip(self): pass
    def test_sub(self):
        for i in range(2):
            with self.subTest(i=i):
                self.assertEqual(i, 0)
class D(unittest.TestCase):
    @classmethod
    def setUpClass(cls): raise RuntimeError
    def test_never(self): pass
""")
        _, got = run(load(m))
        self.assertEqual(got["results"], {
            "gr_mod_r.C.test_error": "error", "gr_mod_r.C.test_fail": "fail", "gr_mod_r.C.test_pass": "pass",
            "gr_mod_r.C.test_skip": "skip", "gr_mod_r.C.test_sub": "fail", "gr_mod_r.D.test_never": "not run"})

    def test_the_parallel_run_records_the_same_outcomes(self):
        module("gr_mod_p", """
import unittest
class C(unittest.TestCase):
    def test_pass(self): pass
    def test_fail(self): self.assertEqual(1, 2)
""")
        out = Path(tempfile.mkdtemp()) / "r.json"
        cwd = os.getcwd()
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                RP.run_class("gr_mod_p.C", out)
        finally:
            os.chdir(cwd)
        self.assertEqual(json.loads(out.read_text())["outcomes"],
                         {"gr_mod_p.C.test_fail": "fail", "gr_mod_p.C.test_pass": "pass"})


class TheEnvironmentCheck(unittest.TestCase):
    def test_the_module_that_changed_it_is_named_teardown_included(self):
        leak = module("gr_mod_leak", """
import os, unittest
class C(unittest.TestCase):
    def test(self): os.environ["GR_LEFT"] = "1"
""")
        late = module("gr_mod_late", """
import os, unittest
def tearDownModule(): os.environ["GR_LATE"] = "1"
class C(unittest.TestCase):
    def test(self): pass
""")
        clean = module("gr_mod_clean", "import unittest\nclass C(unittest.TestCase):\n    def test(self): pass\n")
        try:
            res, _ = run(load(clean, leak, late, clean), QWEN4_ENV_CHECK="1")
        finally:
            os.environ.pop("GR_LEFT", None)
            os.environ.pop("GR_LATE", None)
        named = {str(t): str(e) for t, e in res.errors}
        self.assertEqual(sorted(named), ["environment changed by gr_mod_late", "environment changed by gr_mod_leak"])
        self.assertIn("GR_LEFT", named["environment changed by gr_mod_leak"])
        self.assertIn("GR_LATE", named["environment changed by gr_mod_late"])
        self.assertEqual(res.failures, [])

    def test_off_unless_asked(self):
        leak = module("gr_mod_leak2", """
import os, unittest
class C(unittest.TestCase):
    def test(self): os.environ["GR_LEFT2"] = "1"
""")
        try:
            res, _ = run(load(leak, module("gr_mod_c2", "import unittest\nclass C(unittest.TestCase):\n    def test(self): pass\n")))
        finally:
            os.environ.pop("GR_LEFT2", None)
        self.assertEqual(res.errors, [])

    def test_a_cache_whose_scratch_is_gone_is_named(self):
        held = {"ok": True}
        GS.CACHES.append(("gr.cache", lambda: held["ok"]))
        try:
            gone = module("gr_mod_gone", """
import unittest
class C(unittest.TestCase):
    def test(self): HELD["ok"] = False
""")
            gone.HELD = held
            res, _ = run(load(gone, module("gr_mod_c3", "import unittest\nclass C(unittest.TestCase):\n    def test(self): pass\n")),
                         QWEN4_ENV_CHECK="1")
        finally:
            GS.CACHES.pop()
        self.assertEqual([str(t) for t, _ in res.errors], ["environment changed by gr_mod_gone"])
        self.assertIn("gr.cache", res.errors[0][1])


class TheComparison(unittest.TestCase):
    def test_victims_brittle_and_missing_are_named(self):
        s = {"a": "pass", "b": "fail", "c": "pass", "d": "pass", "e": "skip"}
        p = {"a": "pass", "b": "pass", "c": "error", "e": "skip", "f": "pass"}
        self.assertEqual(CG.disagreements(s, p), [
            "victim: b (fail serially, pass in its class's process)",
            "brittle: c (pass serially, error in its class's process)",
            "only in the serial run: d (pass)",
            "only in the parallel run: f (pass)"])
        d = Path(tempfile.mkdtemp())
        (d / "s.json").write_text(json.dumps({"results": s}))
        (d / "p.json").write_text(json.dumps({"results": s}))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(CG.main([str(d / "s.json"), str(d / "p.json")]), 0)
        self.assertIn("5 tests, 0 disagreements", out.getvalue())
        (d / "p.json").write_text(json.dumps({"results": p}))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(CG.main([str(d / "s.json"), str(d / "p.json")]), 1)


# ---- time.sleep in tests/ ------------------------------------------------------------------------------
POLL = "a poll's interval: the loop ends on its condition, not on the clock"
FAKE = "the fake's own behaviour, a delay its rule or configuration asks for"
FIXED = "a fixed wait standing in for an event: to be converted"
# every time.sleep in tests/, by file and enclosing function: (how many, why)
SLEEPS = {
    ("descent.py", "Adopted.stop"): (2, POLL),
    ("mutate.py", "kill_below"): (1, POLL),
    ("fake_g_server.py", "Server.write_xid"): (1, FAKE),
    ("fake_g_server.py", "make_handler.H.chat"): (4, FAKE),
    ("fake_g_server.py", "make_handler.H.stream"): (4, FAKE),
    ("fake_replay_server.py", "make_handler.H.chat"): (4, FAKE),
    ("test_phase_g.py", "GKit.alive_fakes"): (1, POLL),
    ("test_phase_g.py", "released_in_the_grace.pause"): (1, "stands in for descent's own pause, which it wraps"),
    ("test_phase_g.py", "wait_until"): (1, POLL),
    ("test_prefill_replay.py", "alive_fakes"): (1, POLL),
    ("test_prefill_replay.py", "wait_for"): (1, POLL),
    ("test_prefill_replay.py", "released_in_the_grace.pause"): (1, "stands in for descent's own pause, which it wraps"),
    ("test_phase_d.py", "until_true"): (1, POLL),
    ("test_phase_d.py", "TheDriverStopsAndLeavesItsReason.test_a_run_stopped_by_a_signal_says_so.term_once_running"):
        (1, POLL),
    ("test_phase_d.py", "TheMutationRunner.test_a_test_that_does_not_end_is_errored_and_its_children_killed"):
        (1, POLL),
    ("test_phase_d.py", "TheMutationRunner.test_what_the_run_left_is_killed_by_descent_and_a_bystander_in_the_mirror_is_not"):
        (1, POLL),
    ("test_phase_d.py", "AStopReachesTheServersStop.test_an_interrupt_at_eight_in_flight_does_not_wait_for_the_queue.chat"):
        (1, "a stand-in server's answer that takes time, the condition under test"),
    ("test_phase_d.py", "AStopReachesTheServersStop.test_an_interrupt_at_eight_in_flight_does_not_wait_for_the_queue"):
        (1, FIXED),
    ("test_phase_d.py", "AStopReachesTheServersStop.test_a_term_while_the_server_is_stopped_waits_for_the_stop"):
        (4, FIXED),
    ("test_phase_e.py", "TheHostIsQuiet.test_a_script_started_by_its_shebang_is_a_shell_and_its_loop_is_read"):
        (1, FIXED),
    ("test_phase_e.py", "TheDriverRefusesABusyHost.test_a_loop_started_before_the_driver_refuses_it"): (1, FIXED),
    ("test_phase_f.py", "TheServersEnvironment.test_the_record_shows_llama_and_ggml_variables_but_not_the_runners_own"):
        (1, FIXED),
    ("test_phase_f.py", "TheDriverRunsF1.test_f1_is_refused_without_a_passing_control_of_this_clean_commit"):
        (1, "the next second's stamp, which names the run's directory: the clock is the condition"),
    ("test_phase_k.py", "TheSampler.run_sampler"): (2, FIXED),
    ("test_phase_k.py", "KKit.stop_sampler"): (1, FIXED),
    ("test_phase_k.py", "TheOrphanedSet.test_the_samplers_restore_ends_a_set_left_running_and_confirms_420_w"):
        (1, FIXED),
    ("test_phase_k.py", "TheTrapKilledMidRestore.test_the_marker_stays_and_the_stopped_runner_and_server_are_ended.go"):
        (1, FIXED),
    ("test_phase_k.py",
     "TheAdoptedReaper.test_an_orphan_born_and_ended_between_two_looks_is_reaped_and_popens_keep_their_codes"):
        (1, "longer than the reaper's interval, so that it has looked: the time is the condition under test"),
    ("test_phase_k.py", "TheAdoptedReaper.test_a_popen_not_yet_waited_for_keeps_its_returncode"):
        (1, "longer than the reaper's interval, so that it has looked: the time is the condition under test"),
    ("test_phase_k.py",
     "TheAdoptedReaper.test_an_orphan_leading_its_own_session_born_and_ended_between_two_looks_is_reaped"):
        (1, "longer than the reaper's interval, so that it has looked: the time is the condition under test"),
    ("test_prefill_replay.py", "TheReplayAgainstAFakeServer.test_a_term_stops_the_server"): (1, POLL),
    ("test_n_grade.py", "TheSandbox.test_a_child_that_calls_setsid_does_not_survive_the_time_limit"): (1, POLL),
    ("test_qwen4_runner.py",
     "TheServersGroupIsStoppedAfterTheServerIsReaped.test_a_child_in_the_servers_group_is_stopped_when_the_server_died_first"):
        (1, POLL),
    ("test_run_parallel.py", "closed"): (1, POLL),
    ("test_run_parallel.py", "written"): (1, POLL),
    ("test_run_parallel.py", "outer_first"): (1, POLL),
    ("fake_q_server.py", "make_handler.H.answer"): (1, FAKE),
    ("test_bench_descent.py", "sweep"): (1, POLL),
    ("test_bench_descent.py", "written"): (1, POLL),
    ("test_bench_descent.py", "TheRecordedIdentity.test_the_tree_is_the_recorded_process_and_its_descendants_in_its_session"):
        (1, POLL),
    ("test_bench_descent.py", "TheRefusalByName.test_a_process_of_the_name_is_found_and_none_once_it_ends"): (2, POLL),
    ("test_bench_descent.py", "TheWalkWaitsForTheStop.test_the_scan_waits_until_the_stopped_process_has_stopped.later"):
        (2, "a SIGSTOP delivered late, the condition under test"),
    ("test_bench_descent.py", "TheRunnersServers.runner"): (1, POLL),
    ("test_bench_descent.py", "TheServerIsSignalledOnce.test_a_server_ending_on_one_term_is_sent_one"):
        (2, FIXED),      # a poll for the exec, then the fixed wait
    ("test_bench_descent.py", "TheServerIsSignalledOnce.test_each_signal_reaches_the_leader_by_one_send"): (1, FIXED),
    ("test_bench_descent.py", "TheDriversCleanupLines.test_the_leak_check_writes_what_still_runs_and_nothing_when_none_does"):
        (1, FIXED),
    ("test_q_probe.py", "TheStop.test_only_the_child_stops"): (1, FIXED),
    ("test_q_probe.py", "TheSignalMask.test_a_stop_holds_back_a_signal_until_its_kill"): (1, FIXED),
}


def sleeps(source: str) -> dict[str, int]:
    """The time.sleep calls in `source` (`time.sleep(...)` or a bare `sleep(...)`), by enclosing function."""
    found: dict[str, int] = {}

    def visit(node, stack):
        for c in ast.iter_child_nodes(node):
            inner = stack + [c.name] if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else stack
            if isinstance(c, ast.Call):
                f = c.func
                if (isinstance(f, ast.Attribute) and f.attr == "sleep" and isinstance(f.value, ast.Name)
                        and f.value.id == "time") or (isinstance(f, ast.Name) and f.id == "sleep"):
                    key = ".".join(stack) or "<module>"
                    found[key] = found.get(key, 0) + 1
            visit(c, inner)
    visit(ast.parse(source), [])
    return found


def unlisted_sleeps(files: dict[str, str], listed: dict) -> list[str]:
    out = []
    for name, source in sorted(files.items()):
        for where, n in sleeps(source).items():
            allowed = listed.get((name, where), (0, ""))[0]
            if n > allowed:
                out.append(f"{name}: {where} sleeps {n} times, {allowed} listed")
    return out


class TheSleepLint(unittest.TestCase):
    """No time.sleep in tests/ but those SLEEPS names, each with its reason: a sleep waits on the clock
    where a test should wait on the event it means."""

    def test_every_sleep_in_tests_is_listed(self):
        files = {f.name: f.read_text(encoding="utf-8") for f in (ROOT / "tests").glob("*.py")}
        self.assertEqual(unlisted_sleeps(files, SLEEPS), [])
        # and the list names no sleep that is gone
        found = {(name, where): n for name, src in files.items() for where, n in sleeps(src).items()}
        self.assertEqual(sorted(k for k in SLEEPS if found.get(k, 0) != SLEEPS[k][0]), [])

    def test_a_sleep_it_does_not_list_is_named(self):
        src = "import time\nfrom time import sleep\ndef f():\n    time.sleep(1)\nclass C:\n    def g(self):\n        sleep(2)\n"
        self.assertEqual(unlisted_sleeps({"x.py": src}, {("x.py", "f"): (1, POLL)}),
                         ["x.py: C.g sleeps 1 times, 0 listed"])
        self.assertEqual(unlisted_sleeps({"x.py": src}, {("x.py", "f"): (1, POLL), ("x.py", "C.g"): (1, POLL)}), [])
