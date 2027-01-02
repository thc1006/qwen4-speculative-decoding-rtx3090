"""Phase W's schedule, prompts, units, watcher and driver (bench/w_run.py, bench/w_units.py, bench/w_watch.py,
bench/w_prompts.py, analysis/w_predictions.py)."""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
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
import s_plan  # noqa: E402
import t_gate  # noqa: E402
import t_predictions as T  # noqa: E402
import t_run  # noqa: E402
import w_control  # noqa: E402
import w_predictions as W  # noqa: E402
import w_prompts  # noqa: E402
import w_run  # noqa: E402
import w_units  # noqa: E402
import w_watch  # noqa: E402
import tests.test_t_driver as TD  # noqa: E402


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

    def test_the_restore_timers_command_runs_as_the_document_gives_it(self):
        text = (ROOT / "bench" / "W_HARNESS.md").read_text(encoding="utf-8")
        found = re.findall(r"^    systemd-run --on-active=8h --unit=qwen4w-restore /bin/sh -c '([^']*)'", text, re.M)
        self.assertEqual(len(found), 1)
        d = scratch(self)
        for name in ("systemctl", "nvidia-smi"):
            (d / name).write_text(f'#!/bin/sh\necho {name} "$@"\n', encoding="utf-8")
            (d / name).chmod(0o755)
        (d / "timers").write_text("apt-daily.timer\napt-daily-upgrade.timer\n", encoding="utf-8")
        script = (found[0].replace("/usr/bin/systemctl", f"{d}/systemctl")
                  .replace("/usr/bin/nvidia-smi", f"{d}/nvidia-smi").replace("/run/qwen4w.timers", f"{d}/timers"))
        said = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=30,
                              stdin=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"}).stdout.splitlines()
        self.assertEqual(said, ["nvidia-smi -rgc", "nvidia-smi -rmc", "systemctl try-restart nvidia-overclock.service",
                                "systemctl start apt-daily.timer apt-daily-upgrade.timer"])
        self.assertFalse((d / "timers").exists())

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

    def test_a_session_directory_of_another_round_is_refused(self):
        d = scratch(self)
        for name in ("b00", "b01", "b05"):
            (d / name).mkdir()
        self.assertEqual(w_run.other_rounds(d, 6), ["b00 of this session is another round's block",
                                                    "b01 of this session is another round's block"])
        self.assertEqual(w_run.other_rounds(d, 1), ["b05 of this session is another round's block"])
        self.assertEqual(w_run.other_rounds(d / "none", 0), [])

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

    NOW = 100_000.0     # a monotonic clock, well past the times the timer is set back to

    def said(self, timer: str = "active\n", units: str = "", age_h: float = 0.1, after: str = "8h",
             load: str = "loaded"):
        """systemctl's answers: the restore timer set `age_h` hours ago for `after`, and the next unit's LoadState."""
        def run(argv, **kw):
            if argv[1] == "is-active":
                out = timer
            elif argv[1] == "list-units":
                out = units
            elif argv[2] == "qwen4w-restore.timer":
                out = (f"TimersMonotonic={{ OnActiveUSec={after} ; next_elapse=1d 2h }}\n"
                       f"ActiveEnterTimestampMonotonic={int((self.NOW - age_h * 3600) * 1e6)}\n")
            else:
                out = load + "\n"
            return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")
        for p in (mock.patch.object(w_run.subprocess, "run", run),
                  mock.patch.object(w_run.time, "monotonic", lambda: self.NOW)):
            p.start()
            self.addCleanup(p.stop)

    def test_the_restore_timer_is_set_and_no_other_unit_runs(self):
        own = "qwen4w-b01.service loaded active running Phase W\n"
        self.said("active\n", own)
        self.assertEqual(w_run.unit_problems(1), [])
        self.said("inactive\n", own + "qwen4w-b00.service loaded activating start Phase W\n")
        got = w_run.unit_problems(1)
        self.assertEqual(len(got), 2, got)
        self.assertIn("qwen4w-restore.timer is inactive", got[0])
        self.assertIn("another unit of this phase is running: qwen4w-b00.service", got[1])

    def test_the_restore_timer_outlasts_the_blocks_left(self):
        self.said(age_h=4.5)                    # 3.5 h left: too little for four blocks, enough for three and the pilot
        self.assertEqual(w_run.unit_problems(4), ["qwen4w-restore.timer fires in 3.5 h, before the 4 h the blocks "
                                                  "left may take"])
        self.assertEqual((w_run.unit_problems(5), w_run.unit_problems(None)), ([], []))

    def test_the_restore_timer_is_the_one_set_for_eight_hours(self):
        self.said(after="30min")
        got = w_run.unit_problems(None)
        self.assertEqual(len(got), 1, got)
        self.assertIn("qwen4w-restore.timer is not set for 8h: { OnActiveUSec=30min", got[0])

    def test_the_unit_that_starts_next_is_loaded(self):
        self.said(load="not-found")
        self.assertEqual(w_run.unit_problems(2), ["qwen4w-b03.service, which starts when this block succeeds, is "
                                                  "not-found"])
        self.assertEqual((w_run.unit_problems(3), w_run.unit_problems(None)), ([], []))   # nothing starts after them

    def test_a_pilot_elsewhere_is_refused(self):
        with self.assertRaises(SystemExit), mock.patch.object(sys, "stderr"):
            w_run.main(["--block", "0", "--session", "20270102_220000", "--pilot-dir", "/tmp/wload_20270102_210000"])

    def refused(self, argv: list[str], **stub) -> None:
        """main refuses before it does anything else."""
        handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
        self.addCleanup(lambda: [signal.signal(s, h) for s, h in handlers.items()])
        root = scratch(self)
        (root / "results" / "w1_20270102_220000" / "b00").mkdir(parents=True)
        patches = [mock.patch.object(w_run, "ROOT", root), mock.patch.object(sys, "stderr"),
                   *[mock.patch.object(w_run, k, v) for k, v in stub.items()],
                   mock.patch.object(w_run, "own_cgroup", side_effect=AssertionError("went past the refusal"))]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        if argv[0] == "--block":
            argv = argv + ["--pilot-dir", str(root / "results" / "pilot" / "wload_20270102_210000")]
        self.assertEqual(w_run.main(argv), 2)       # 3 if it went past the refusal: own_cgroup fails there

    def test_a_block_of_another_round_does_not_start_in_this_session(self):
        self.refused(["--block", "4", "--session", "20270102_220000"])

    def test_a_pilot_does_not_start_when_the_pilots_history_refuses(self):
        self.refused(["--pilot"], pilot_history=lambda: ["two load pilots here failed"])


class ThePilot(unittest.TestCase):
    """`pilot_passed`: the load pilot that lets a run go, and the CPU baseline it gives."""

    def passed(self, verdict: str = "pass", commit_why: tuple = (), history: tuple = ()):
        got = {"verdict": verdict, "reasons": ["a depth-2 server logged n_max 1"], "commit": "a" * 40}
        with mock.patch.object(w_run.w_control, "control", lambda d: got), \
                mock.patch.object(w_run.G, "pilot_commit_problems", lambda *a: list(commit_why)), \
                mock.patch.object(w_run, "pilot_history", lambda: list(history)), \
                mock.patch.object(w_run.w_watch, "cpu_median", lambda *a: 0.12345):
            return w_run.pilot_passed(Path("/p/wload_20270102_210000"), "b" * 40, lambda x: None)

    def test_a_passing_pilot_gives_its_median_as_env_txt_records_it(self):
        self.assertEqual(self.passed(), 0.123)

    def test_a_failed_control_another_commit_or_the_history_stops_the_run(self):
        for what, kw, why in (("control", {"verdict": "fail"}, "control does not pass: a depth-2 server"),
                              ("commit", {"commit_why": ("the pilot's commit is not in the run's history",)},
                               "does not let this run go: the pilot's commit"),
                              ("history", {"history": ("two load pilots here failed",)},
                               "does not let this run go: two load pilots")):
            with self.subTest(what=what):
                with self.assertRaises(t_run.Stop) as e:
                    self.passed(**kw)
                self.assertIn(why, str(e.exception))


class ThePreflight(unittest.TestCase):
    """`preflight` with the host's parts stood in for: what it refuses, and that it refuses."""

    def run_preflight(self, **change):
        d = scratch(self)
        splits = []
        for i in range(2):
            f = d / f"split{i}"
            f.write_bytes(b"x" * (i + 1))
            splits.append(("qwen4", str(f), hashlib.sha256(f.read_bytes()).hexdigest(), i + 1))
        build = w_run.NB.read_record(W.BUILD_RECORD_SHA, ROOT, rel=W.BUILD_RECORD)

        def run(argv, **kw):
            if argv[0] == "systemctl":
                if argv[1] == "is-active":
                    out = "active\n"
                elif argv[1] == "show" and argv[2] == "qwen4w-restore.timer":
                    out = "TimersMonotonic={ OnActiveUSec=8h ; next_elapse=1d }\nActiveEnterTimestampMonotonic=999000\n"
                else:
                    out = "loaded\n" if argv[1] == "show" else ""
            elif argv[-1] == "--version":
                out = f"version: 1.1.1-dev (build 13296, commit {build['version_commit']})\n"
            else:
                out = "CUDA0: NVIDIA GeForce RTX 3090 (24115 MiB, 23000 MiB free)\n"
            return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

        # the checks are asked for this phase's kernel and driver, not Phase T's
        stubs = {"host_checks": lambda record, **kw: [] if kw == {"kernel": W.KERNEL} else [f"asked {kw}"],
                 "card_state": lambda card, **kw: ({}, [] if kw == {"driver": W.DRIVER} else [f"asked {kw}"]),
                 "kernel_log_readable": lambda: None, "git_state": lambda: ("a" * 40, 0),
                 "clone_problems": lambda *a: [], "loadavg": lambda: 0.1}
        section = change.get("section", W.section())    # before STOP_FILE, which the section prints, is changed
        patches = [mock.patch.object(t_run, k, v) for k, v in stubs.items()]
        patches += [mock.patch.object(w_run.subprocess, "run", run),
                    mock.patch.object(w_run.time, "monotonic", lambda: 1.0),
                    mock.patch.object(w_run.t_watch, "Card", lambda: None),
                    mock.patch.object(w_run.t_watch, "service_started", lambda: "123"),
                    mock.patch.object(w_run.HB, "file_problems", lambda *a: []),
                    mock.patch.object(s_plan, "files", lambda: change.get("files", splits)),
                    mock.patch.object(W, "STOP_FILE", change.get("stop_file", str(d / "stop"))),
                    mock.patch.object(W, "section", lambda: section)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return w_run.preflight({"LLAMA_SERVER_BIN": build["server"]}, build, lambda x: None, 0)

    def test_a_clean_host_passes(self):
        try:
            got = self.run_preflight()
        except t_run.Stop as e:
            self.fail(str(e))
        self.assertEqual(got, {"head": "a" * 40, "service": "123"})

    def test_the_stop_file_the_model_files_and_the_registration_each_refuse(self):
        d = scratch(self)
        (d / "stop").write_text("", encoding="utf-8")
        wrong = [("qwen4", str(d / "stop"), "0" * 64, 0)]
        for what, change, why in (("stop", {"stop_file": str(d / "stop")}, "a file at "),
                                  ("model", {"files": wrong}, "is not the registered file"),
                                  ("section", {"section": "## Phase W: other text"},
                                   "does not hold Phase W's section")):
            with self.subTest(what=what):
                with self.assertRaises(t_run.Stop) as e:
                    self.run_preflight(**change)
                self.assertIn(why, str(e.exception))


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
            self.end = end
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
                   mock.patch.object(w_run.t_run, "card_state",
                                     lambda card, **kw: ({}, [] if kw == {"driver": W.DRIVER} else [f"asked {kw}"])),
                   mock.patch.object(w_run.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(
                       argv, 0, stdout="no entries\n", stderr="")),
                   mock.patch.object(w_run.w_report, "block_gate", gate), mock.patch.object(sys, "stdout"),
                   mock.patch.object(w_run, "now", lambda: "1999-01-01T00:00:00+00:00"),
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
        self.assertEqual((out / "BLOCK_COMPLETE").read_text(encoding="utf-8").strip(),
                         dt.datetime.fromtimestamp(self.end).astimezone().isoformat(timespec="seconds"))

    def test_a_block_the_report_would_not_count_stops_with_no_mark(self):
        rc, out, _ = self.run_block(["no counted spec-mtpe-n3-u4897f07-mtp1207"])
        self.assertEqual(rc, 3)
        self.assertFalse((out / "BLOCK_COMPLETE").exists())
        self.assertIn("the block would not count: no counted", (out / "STOPPED.txt").read_text(encoding="utf-8"))
        self.assertTrue((out / "kernel.log").is_file())


class TheSecondHostsVersions(unittest.TestCase):
    def test_the_card_is_held_to_this_phases_driver(self):
        self.assertNotEqual((W.KERNEL, W.DRIVER), (T.KERNEL, T.DRIVER))
        state, bad = t_run.card_state(TD.FakeCard(driver=W.DRIVER), driver=W.DRIVER)
        self.assertEqual(bad, [])
        self.assertTrue(t_gate.recorded_ok(json.dumps(state), driver=W.DRIVER))
        self.assertFalse(t_gate.recorded_ok(json.dumps(state)), "Phase T's check")
        self.assertIn(f"driver {T.DRIVER}, not the registered {W.DRIVER}",
                      t_run.card_state(TD.FakeCard(), driver=W.DRIVER)[1])

    def test_the_host_is_held_to_this_phases_kernel(self):
        with mock.patch.object(t_run, "host_facts", lambda: []), \
                mock.patch.object(t_run, "kernel_release", lambda: W.KERNEL), \
                mock.patch.object(t_run, "meminfo", lambda key: 30 << 20), \
                mock.patch.object(t_run, "loadavg", lambda: 0.1), \
                mock.patch.object(T, "STOP_FILE", str(scratch(self) / "stop")), \
                mock.patch.object(t_run.subprocess, "run", lambda a, **k: subprocess.CompletedProcess(
                    a, 0, stdout="active\n" if a[-1] == t_run.t_watch.BOOT_SERVICE else "inactive\n")):
            self.assertEqual(t_run.host_checks(lambda line: None, kernel=W.KERNEL), [])
            self.assertEqual(t_run.host_checks(lambda line: None),
                             [f"kernel {W.KERNEL}, not the registered {T.KERNEL}"])

    def test_the_pilots_control_reads_the_card_against_this_phases_driver(self):
        pilot = scratch(self) / "wload_20270102_210000"
        pilot.mkdir()
        card = {"graphics_clock_offset": 0, "memory_clock_offset": 0, "power_limit_w": T.POWER_LIMIT_W,
                "enforced_power_limit_w": T.POWER_LIMIT_W, "default_limit_w": T.POWER_LIMIT_W,
                "card": "NVIDIA GeForce RTX 3090"}
        why = "the card at offsets 0 and 350 W on the registered driver at the end of the pilot is not recorded"
        for driver, refused in ((W.DRIVER, False), (T.DRIVER, True)):
            with self.subTest(driver=driver):
                (pilot / "gpu_state_after.txt").write_text(json.dumps(dict(card, driver=driver)), encoding="utf-8")
                self.assertEqual(why in w_control.control(pilot)["reasons"], refused)


class TheControl(unittest.TestCase):
    def test_depth_4s_floor_and_phase_ss_at_1_to_3(self):
        self.assertEqual(W.FLOORS[4], 0.143)                    # as the section states it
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
