"""Phase W's schedule, prompts, units, watcher and driver (bench/w_run.py, bench/w_units.py, bench/w_watch.py,
bench/w_prompts.py, analysis/w_predictions.py)."""
from __future__ import annotations

import collections
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import t_predictions as T  # noqa: E402
import t_run  # noqa: E402
import w_control  # noqa: E402
import w_predictions as W  # noqa: E402
import w_prompts  # noqa: E402
import w_run  # noqa: E402
import w_units  # noqa: E402
import w_watch  # noqa: E402


def scratch(case: unittest.TestCase) -> Path:
    d = tempfile.TemporaryDirectory(prefix="qwen4-w-run-")
    case.addCleanup(d.cleanup)
    return Path(d.name)


class TheSchedule(unittest.TestCase):
    def test_each_round_holds_each_clock_pair_once_and_each_block_each_arm_once(self):
        s = W.schedule()
        self.assertEqual(len(s), W.ROUNDS * len(W.CLOCKS))
        for r in range(1, W.ROUNDS + 1):
            self.assertEqual(sorted(x["clock"] for x in s if x["round"] == r), sorted(W.CLOCKS))
            self.assertEqual([x["block"] for x in s if x["round"] == r], [1, 2, 3, 4])
        for x in s:
            self.assertEqual(sorted(x["arms"]), sorted(W.ARMS))

    def test_a_rounds_blocks_run_the_arms_in_one_order_and_no_arm_holds_a_place_twice(self):
        """So that what an arm's place does to its rate cancels in the comparisons of one round."""
        orders = []
        for r in range(1, W.ROUNDS + 1):
            got = {x["arms"] for x in W.schedule() if x["round"] == r}
            self.assertEqual(len(got), 1, r)
            orders.append(got.pop())
        for place in range(len(W.ARMS)):
            self.assertEqual(len({o[place] for o in orders}), W.ROUNDS, place)

    def test_the_clock_pairs_hold_each_place_once_over_the_rounds(self):
        places = collections.Counter((x["clock"], x["block"]) for x in W.schedule())
        self.assertEqual(set(places.values()), {1})

    def test_the_arms_are_the_registered_seven(self):
        self.assertEqual(W.ARMS, ("baseline-u4897f07-mtp1207", "spec-mtpe-n1-u4897f07-mtp1207",
                                  "spec-mtpe-n2-u4897f07-mtp1207", "spec-mtpe-n3-u4897f07-mtp1207",
                                  "spec-mtpe-n4-u4897f07-mtp1207", "spec-mtpe-n2-u4897f07-mtp1207-think0",
                                  "spec-mtpe-n3-u4897f07-mtp1207-think0"))
        self.assertEqual(W.CLOCKS, ((1695, 9501), (1200, 9501), (1695, 5001), (1200, 5001)))

    def test_fifteen_comparisons_each_against_depth_2_and_the_reference(self):
        self.assertEqual(len(W.COMPARISONS), 15)
        self.assertNotIn(W.REF, {c for c, _, _ in W.COMPARISONS})
        self.assertNotIn(2, {d for _, _, d in W.COMPARISONS})
        self.assertAlmostEqual(W.LEVEL, 1 - 0.05 / 15)

    def test_the_verdicts(self):
        for lo, hi, want in ((-0.005, 0.005, "not clearly changed"), (0.011, 0.02, "changed, higher"),
                             (-0.02, -0.011, "changed, lower"), (0.005, 0.02, "undecided"),
                             (-0.02, 0.02, "undecided"), (-0.02, -0.01001, "undecided"),
                             (-0.02, -0.01006, "changed, lower"), (-0.01001, 0.005, "not clearly changed")):
            with self.subTest(lo=lo, hi=hi):
                self.assertEqual(W.verdict(lo, hi), want)

    def test_the_predictions_come_from_phase_ks_report(self):
        e = W.k_elasticity()
        self.assertEqual(sorted(e), [0, 1, 2, 3])
        self.assertLess(e[3], e[2])
        self.assertLess(e[2], e[1])
        self.assertLess(e[1], e[0])
        self.assertLess(W.predicted_change(0, 1200), 1)
        self.assertGreater(W.predicted_change(3, 1200), 1)

    def test_the_section_is_in_the_registration_once(self):
        text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        self.assertEqual(text.count(W.section().rstrip("\n")), 1)
        self.assertEqual(len(re.findall(r"^## Phase W:", text, re.M)), 1)

    def test_the_planning_output_is_current(self):
        out = subprocess.run([sys.executable, "analysis/w_predictions.py"], cwd=ROOT, capture_output=True, text=True,
                             timeout=120, check=True).stdout
        self.assertEqual(out, (ROOT / "analysis" / "w_predictions_output.md").read_text(encoding="utf-8"))


class ThePrompts(unittest.TestCase):
    def test_the_file_is_the_one_bench_w_prompts_writes(self):
        self.assertEqual(w_prompts.main(["check"]), 0)
        lines = (ROOT / W.PROMPTS).read_bytes().split(b"\n")
        self.assertEqual(len([x for x in lines if x]), W.N_PROMPTS)


class TheWatcher(unittest.TestCase):
    def sample(self, gr, mem):
        return {"t": 0.0, "gpu": {"procs": [{"pid": 7, "mib": 20000, "ours": True}], "used_mib": [20500, 20500],
                                  "util": 90, "mem_mhz": mem, "gr_mhz": gr, "power_w": 200.0, "temp_c": 60,
                                  "limit_w": 350.0, "enforced_w": 350.0, "reasons": 0,
                                  "proc_use": {"ours": 90, "other": 0}},
                "swap_kb": 0, "busy_s": 0.0, "unit_usec": 0.0, "stop_file": False}

    def test_either_clock_other_than_the_blocks_is_off(self):
        c = w_watch.Checker(None, (1200, 5001))
        for gr, mem, off in ((1200, 5001, False), (1215, 5001, True), (1200, 9501, True), (2100, 9751, True)):
            with self.subTest(gr=gr, mem=mem):
                self.assertIs(c.off_clock(self.sample(gr, mem)["gpu"]), off)

    def test_the_share_voids_a_block_over_one_percent(self):
        for off, broken in ((1, False), (2, True)):
            with self.subTest(off=off):
                c = w_watch.Checker(None, (1695, 9501))
                for i in range(100):
                    s = self.sample(1700 if i < off else 1695, 9501)
                    s["t"] = float(i)
                    c.feed(s)
                c.end()
                self.assertEqual("clock" in c.broken, broken, c.broken)

    def test_its_stop_file_is_phase_ws(self):
        class Sampled(Exception):
            pass
        seen = []

        def one_sample(card, cgroup, pids, started, slow, stop):
            seen.append(stop)
            raise Sampled

        out = scratch(self)
        with mock.patch.object(w_watch.t_watch, "Card", lambda: None), \
                mock.patch.object(w_watch.t_watch, "one_sample", one_sample), self.assertRaises(Sampled):
            w_watch.main([str(out), "--cgroup", "/cg", "--core", "1200", "--mem", "5001"])
        self.assertEqual(seen, [Path("/var/tmp/qwen4w-stop")])


class TheUnits(unittest.TestCase):
    PILOT = "/var/tmp/qwen4w/home/dev/qwen4-speculative-decoding-rtx3090/results/pilot/wload_20270102_210000"

    def test_a_rounds_units_lock_each_blocks_clocks_and_chain(self):
        for rnd in range(1, W.ROUNDS + 1):
            units = w_units.session_units("acct", rnd, "20270102_220000", self.PILOT)
            blocks = [g for g, x in enumerate(W.schedule()) if x["round"] == rnd]
            self.assertEqual(list(units), [f"qwen4w-b{g:02d}.service" for g in blocks])
            for i, g in enumerate(blocks):
                text = units[f"qwen4w-b{g:02d}.service"]
                core, mem = W.schedule()[g]["clock"]
                with self.subTest(g=g):
                    self.assertIn(f"ExecStartPre=+/usr/bin/nvidia-smi -lgc {core},{core}\n", text)
                    self.assertIn(f"ExecStartPre=+/usr/bin/nvidia-smi -lmc {mem},{mem}\n", text)
                    self.assertIn(f"--block {g} --session 20270102_220000 --pilot-dir {self.PILOT}\n", text)
                    want = [f"OnSuccess=qwen4w-b{blocks[i + 1]:02d}.service"] if i + 1 < len(blocks) else []
                    self.assertEqual(re.findall(r"^OnSuccess=.*$", text, re.M), want)
                    self.assertNotIn("@", text)

    def test_every_unit_unlocks_and_runs_unprivileged(self):
        units = w_units.pilot_unit("acct") | w_units.session_units("acct", 1, "20270102_220000", self.PILOT)
        for name, text in units.items():
            lines = text.split("\n")
            post = [x for x in lines if x.startswith("ExecStopPost=")]
            with self.subTest(name=name):
                self.assertEqual(post[:2], ["ExecStopPost=-+/usr/bin/timeout 30 /usr/bin/nvidia-smi -rgc",
                                            "ExecStopPost=-+/usr/bin/timeout 30 /usr/bin/nvidia-smi -rmc"])
                self.assertEqual(len(post), 3)
                self.assertIn("User=acct", lines)
                self.assertIn("NoNewPrivileges=yes", lines)
                self.assertIn("StandardOutput=append:/run/qwen4w.log", lines)

    def shell(self, line: str, d: Path, **env: str) -> str:
        """A unit's `+/bin/sh -c` line run by sh, its root programs replaced by names that only say they ran."""
        script = re.fullmatch(r"Exec(?:StopPost|StartPre)=-?\+/bin/sh -c '(.*)'", line).group(1).replace("$$", "$")
        script = (script.replace("/run/qwen4w.timers", str(d / "timers"))
                  .replace("/usr/bin/xargs -r /usr/bin/systemctl start <", "echo started; cat")
                  .replace("/usr/bin/systemctl is-active -q", "test -n")
                  .replace("/usr/bin/systemctl", "echo systemctl").replace("/usr/bin/rm", "rm"))
        return subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=30, check=True,
                              stdin=subprocess.DEVNULL,
                              env={"PATH": "/usr/bin:/bin", **env}).stdout

    def test_the_boot_service_and_timers_are_restored_after_the_last_block_or_a_failed_one(self):
        units = w_units.session_units("acct", 1, "20270102_220000", self.PILOT)
        first, last = list(units)[0], list(units)[-1]
        d = scratch(self)
        for name, result, restored in ((first, "success", False), (first, "exit-code", True),
                                       (first, "timeout", True), (last, "success", True)):
            line = next(x for x in units[name].split("\n") if x.startswith("ExecStopPost=-+/bin/sh"))
            with self.subTest(name=name, result=result):
                (d / "timers").write_text("apt-daily.timer\n", encoding="utf-8")
                said = self.shell(line, d, SERVICE_RESULT=result)
                self.assertEqual("try-restart nvidia-overclock.service" in said, restored, said)
                self.assertEqual("apt-daily.timer" in said, restored, said)
                self.assertEqual((d / "timers").exists(), not restored)

    def test_the_timers_are_noted_once_a_session(self):
        text = w_units.pilot_unit("acct")["qwen4w-pilot.service"]
        line = next(x for x in text.split("\n") if x.startswith("ExecStartPre=+/bin/sh"))
        d = scratch(self)
        self.shell(line, d)
        self.assertEqual((d / "timers").read_text(encoding="utf-8").split(),
                         ["apt-daily.timer", "apt-daily-upgrade.timer"])
        (d / "timers").write_text("kept\n", encoding="utf-8")
        self.shell(line, d)
        self.assertEqual((d / "timers").read_text(encoding="utf-8"), "kept\n")

    def test_the_pilot_locks_the_reference_clocks(self):
        text = w_units.pilot_unit("acct")["qwen4w-pilot.service"]
        self.assertIn("-lgc 1695,1695\n", text)
        self.assertIn("-lmc 9501,9501\n", text)
        self.assertIn("bench/w_run.py --pilot\n", text)

    def test_an_argument_that_could_reach_a_root_command_is_refused(self):
        for account, stamp, path in (("a b", "20270102_220000", self.PILOT), ("root;x", "20270102_220000", self.PILOT),
                                     ("acct", "now", self.PILOT), ("acct", "20270102_220000", "results/pilot/x"),
                                     ("acct", "20270102_220000", "/x y")):
            with self.subTest(account=account, stamp=stamp, path=path), self.assertRaises(ValueError):
                w_units.session_units(account, 1, stamp, path)


class TheDriver(unittest.TestCase):
    def test_it_runs_only_in_its_blocks_unit(self):
        self.assertEqual(w_run.unit_of(None), "qwen4w-pilot.service")
        self.assertEqual(w_run.unit_of(3), "qwen4w-b03.service")
        got = w_run.own_cgroup("qwen4w-b03.service", "0::/system.slice/qwen4w-b03.service\n")
        self.assertEqual(got, Path("/sys/fs/cgroup/system.slice/qwen4w-b03.service"))
        for text in ("0::/system.slice/qwen4w-b04.service\n", "0::/user.slice/x.scope\n", "1:x:/a\n"):
            with self.subTest(text=text), self.assertRaises(t_run.Stop):
                w_run.own_cgroup("qwen4w-b03.service", text)

    def test_a_block_waits_for_the_rounds_earlier_blocks(self):
        d = scratch(self)
        self.assertEqual(w_run.earlier_blocks(d, 4), [])
        self.assertEqual(w_run.earlier_blocks(d, 6),
                         ["block b04 of this session is not complete", "block b05 of this session is not complete"])
        (d / "b04").mkdir()
        (d / "b04" / "BLOCK_COMPLETE").write_text("x", encoding="utf-8")
        self.assertEqual(w_run.earlier_blocks(d, 6), ["block b05 of this session is not complete"])

    def test_a_blocks_one_invocation_and_the_pilots(self):
        x = W.schedule()[5]
        self.assertEqual(w_run.arms_env(5), {"BENCH_ARMS": ",".join(x["arms"]), "BENCH_REPEATS": "1",
                                             "BENCH_ORDER": "cyclic", "BENCH_BLOCK": "5"})
        self.assertEqual(w_run.arms_env(None), {"BENCH_ARMS": ",".join(W.schedule()[0]["arms"]),
                                                "BENCH_REPEATS": "1", "BENCH_ORDER": "cyclic",
                                                "BENCH_LOAD_PILOT": "on"})

    def test_the_watcher_is_told_the_blocks_clocks(self):
        d = w_run.Driver(Path("/o"), {}, Path("/cg"), (1200, 5001))
        argv = d.watcher_argv(0.25)
        self.assertEqual(argv[:4], ["taskset", "-c", W.SAMPLER_CPU, sys.executable])
        self.assertEqual(argv[4:], ["bench/w_watch.py", "/o", "--cgroup", "/cg", "--core", "1200", "--mem", "5001",
                                    "--cpu-median", "0.25"])

    def test_the_environment_is_phase_ts_with_phase_ws_switch(self):
        base = {"BENCH_S_RUN": "on", "BENCH_T_RUN": "on", "BENCH_PROMPT_FILE_SHA": "s", "LLAMA_SERVER_BIN": "/b",
                "LD_LIBRARY_PATH": "/t", "BENCH_BUILD_RECORD_SHA": "t"}
        for pilot, sha in ((False, W.PROMPTS_SHA), (True, "s")):
            with self.subTest(pilot=pilot), mock.patch.object(t_run, "runner_env", return_value=dict(base)):
                e = w_run.runner_env(pilot, {}, "/b")
                self.assertNotIn("BENCH_S_RUN", e)
                self.assertNotIn("BENCH_T_RUN", e)
                self.assertEqual((e["BENCH_W_RUN"], e["BENCH_PROMPT_FILE_SHA"], e["BENCH_BUILD_RECORD_SHA"],
                                  e["LD_LIBRARY_PATH"], e["BENCH_PIN_CPUS"]),
                                 ("on", sha, W.BUILD_RECORD_SHA, w_run.CUDA_LIB, T.SERVER_CPUS))


class TheWaits(unittest.TestCase):
    def test_a_block_waits_for_the_load_to_fall(self):
        said = []
        loads = iter([1.4, 1.1, 0.8, 0.8])
        with mock.patch.object(t_run, "loadavg", lambda: next(loads)), mock.patch.object(w_run.time, "sleep") as sl:
            w_run.settle(said.append)
        self.assertEqual(sl.call_count, 2)
        self.assertIn("for the load average", said[0])

    def test_the_wait_ends_at_its_limit(self):
        clock = iter(range(0, 1000, 60))
        with mock.patch.object(t_run, "loadavg", lambda: 2.0), mock.patch.object(w_run.time, "sleep") as sl, \
                mock.patch.object(w_run.time, "monotonic", lambda: next(clock)):
            w_run.settle(lambda x: None, limit_s=300)
        self.assertEqual(sl.call_count, 4)          # at 60, 120, 180 and 240 s; at 300 it gives up

    def said(self, timer: str, units: str):
        def run(argv, **kw):
            out = timer if argv[1] == "is-active" else units
            return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")
        return mock.patch.object(w_run.subprocess, "run", run)

    def test_the_restore_timer_is_set_and_no_other_unit_runs(self):
        own = "qwen4w-b01.service loaded active running Phase W\n"
        with self.said("active\n", own):
            self.assertEqual(w_run.unit_problems("qwen4w-b01.service"), [])
        with self.said("inactive\n", own + "qwen4w-b00.service loaded activating start Phase W\n"):
            got = w_run.unit_problems("qwen4w-b01.service")
        self.assertEqual(len(got), 2)
        self.assertIn("qwen4w-restore.timer is inactive", got[0])
        self.assertIn("another unit of this phase is running: qwen4w-b00.service", got[1])

    def test_a_pilot_elsewhere_is_refused(self):
        with self.assertRaises(SystemExit), mock.patch.object(sys, "stderr"):
            w_run.main(["--block", "0", "--session", "20270102_220000", "--pilot-dir", "/tmp/wload_20270102_210000"])


class TheEndOfABlock(unittest.TestCase):
    """`main` with the host's parts stood in for: what it writes when the report's checks of the block pass or not."""

    def run_block(self, problems: list[str]) -> tuple[int, Path, list]:
        root = scratch(self)
        (root / "results").mkdir()
        order = []

        class Fake:
            def __init__(self, out, env, cg, clock):
                self.out, self.pids = out, out / "pids"

            def start_watcher(self, median):
                pass

            def run_square(self, name, **extra):
                pass

            def retry(self, n, block):
                pass

            def interference(self):
                return None

            def stop_watcher(self):
                order.append("watcher stopped")

            def end_runners(self):
                pass

        def gate(bdir, median, end):
            order.append("gate")
            self.assertTrue((bdir / "kernel.log").is_file())
            self.assertFalse((bdir / "BLOCK_COMPLETE").exists())
            return problems

        handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
        self.addCleanup(lambda: [signal.signal(s, h) for s, h in handlers.items()])
        patches = [mock.patch.object(w_run, "ROOT", root), mock.patch.object(w_run, "Driver", Fake),
                   mock.patch.object(w_run, "own_cgroup", lambda unit: root),
                   mock.patch.object(w_run.NB, "read_record", lambda *a, **k: {"server": "/s"}),
                   mock.patch.object(w_run, "runner_env", lambda *a: {}),
                   mock.patch.object(w_run, "preflight", lambda *a: {"head": "a" * 40, "service": "s"}),
                   mock.patch.object(w_run, "pilot_passed", lambda *a: 0.1),
                   mock.patch.object(w_run, "earlier_blocks", lambda *a: []),
                   mock.patch.object(w_run.time, "sleep", lambda s: None),
                   mock.patch.object(w_run.t_watch, "Card", lambda: None),
                   mock.patch.object(w_run.t_watch, "service_started", lambda: "s"),
                   mock.patch.object(w_run.t_watch, "packages_changed", lambda start: False),
                   mock.patch.object(w_run.t_run, "card_state", lambda card: ({}, [])),
                   mock.patch.object(w_run.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(
                       argv, 0, stdout="no entries\n", stderr="")),
                   mock.patch.object(w_run.w_report, "block_gate", gate), mock.patch.object(sys, "stdout"),
                   mock.patch.object(sys, "stderr")]
        for x in patches:
            x.start()
            self.addCleanup(x.stop)
        rc = w_run.main(["--block", "0", "--session", "20270102_220000", "--pilot-dir",
                         str(root / "results" / "pilot" / "wload_20270102_210000")])
        return rc, root / "results" / "w1_20270102_220000" / "b00", order

    def test_a_block_that_passes_is_marked_complete_after_the_watcher_stops_and_the_checks_run(self):
        rc, out, order = self.run_block([])
        self.assertEqual(rc, 0)
        self.assertTrue((out / "BLOCK_COMPLETE").is_file())
        self.assertEqual(order[:2], ["watcher stopped", "gate"])

    def test_a_block_the_report_would_not_count_stops_with_no_mark(self):
        rc, out, _ = self.run_block(["no counted spec-mtpe-n3-u4897f07-mtp1207"])
        self.assertEqual(rc, 3)
        self.assertFalse((out / "BLOCK_COMPLETE").exists())
        self.assertIn("the block would not count: no counted", (out / "STOPPED.txt").read_text(encoding="utf-8"))
        self.assertTrue((out / "kernel.log").is_file())


class TheControl(unittest.TestCase):
    def test_depth_4s_floor_and_phase_ss_at_1_to_3(self):
        self.assertAlmostEqual(W.FLOORS[4], 0.191 * 0.191 / 0.256)
        import s_control as SC
        floors, why = SC.registered_floors()
        self.assertIsNone(why)
        self.assertEqual(w_control.floor_problems(floors), [])
        self.assertTrue(w_control.floor_problems({**floors, 1: 0.3}))

    def test_the_pilots_manifest_is_phase_ts_with_this_phases_values(self):
        m = w_control.manifest_expected({}, "tree", "/new", ["p1", "p2"])
        for k in ("s_run", "t_run", "s_sub_blocks"):
            self.assertNotIn(k, m)
        self.assertEqual((m["w_run"], m["build_record"]["sha256"], sorted(m["arms"])),
                         (True, W.BUILD_RECORD_SHA, sorted(W.ARMS)))


if __name__ == "__main__":
    unittest.main()
