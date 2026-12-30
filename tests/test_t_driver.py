"""Phase T's second-host programs (bench/T_HARNESS.md): the kernel log reader, the card check, the watcher and its
interference rules, the driver, and the scrub of a record before its commit. No card, NVML, journal or systemd: each
is a stand-in, and every process started here is a child of the test.
"""
from __future__ import annotations

import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import k_nvml  # noqa: E402
import t_gate  # noqa: E402
import t_klog  # noqa: E402
import t_predictions as T  # noqa: E402
import t_run  # noqa: E402
import t_scrub  # noqa: E402
import t_watch  # noqa: E402


def scratch(case: unittest.TestCase) -> Path:
    d = tempfile.TemporaryDirectory(prefix="qwen4-t-driver-")
    case.addCleanup(d.cleanup)
    return Path(d.name)


def done(rc: int = 0, out: str = "", err: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], rc, out, err)


class TheKernelLog(unittest.TestCase):
    LINE = ("2026-12-30T01:02:03+0800 labhost kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=12, name=%s, "
            "Ch 00000008, Serial Number: 1320821000000, GPU-0123abcd-0123-4567-89ab-0123456789ab")

    def test_the_hosts_name_and_others_processes_are_not_kept(self):
        for name in ("python3", "Web Content", "llama-server"):
            with self.subTest(name=name):
                got = t_klog.clean(self.LINE % name)
                self.assertIn(" <host> kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=12, name=<name>, Ch", got)
                self.assertNotIn("labhost", got)
                self.assertIn("Serial Number: <serial>", got)
                self.assertIn("GPU-<uuid>", got)
        self.assertEqual(t_klog.clean("x name=llama-server"), "x name=<name>")

    def test_the_command_reads_nvrm_lines_since_the_start(self):
        self.assertEqual(t_klog.command(5), ["journalctl", "-k", "--no-pager", "-o", "short-iso", "-g", "NVRM",
                                             "--since", "@5"])

    def test_no_entries_is_a_read_log_and_anything_else_unread_is_not(self):
        cases = (((done(1, "-- No entries --\n")), (0, t_klog.NONE)),
                 ((done(0, self.LINE % "x")), (0, t_klog.clean(self.LINE % "x"))),
                 ((done(1, "-- No entries --\n", "Hint: You are currently not seeing messages from other users")),
                  (2, "journalctl: the kernel log is not readable by this account")),
                 ((done(0, "", "No journal files were opened due to insufficient permissions.")),
                  (2, "journalctl: the kernel log is not readable by this account")),
                 ((done(1, "")), (2, "journalctl: exit 1")))
        for got, want in cases:
            with self.subTest(want=want):
                self.assertEqual(t_klog.read(5, run=lambda *a, **k: got), want)

        def gone(*a, **k):
            raise FileNotFoundError("journalctl")
        self.assertEqual(t_klog.read(5, run=gone), (2, "journalctl: FileNotFoundError"))

    def test_an_argument_that_is_no_time_is_refused(self):
        with mock.patch.object(sys, "stderr"):
            self.assertEqual(t_klog.main(["1; rm"]), 2)


class Fn:
    """A stand-in NVML library for t_watch.Card: the process list, the memory and the clock offsets."""

    def __init__(self, procs=(), core=0, mem=0, rc=0, used=0, reserved=0, use=(), use_rc=None):
        self.procs, self.core, self.mem, self.rc = list(procs), core, mem, rc
        self.used, self.reserved = used, reserved
        self.use, self.use_rc = list(use), use_rc             # (pid, sm, enc, dec, NVML time)

    def nvmlDeviceGetProcessUtilization(self, h, buf, n, since):
        if self.use_rc is not None:
            return self.use_rc
        if buf is None:                                        # the count, asked even of an idle card
            n._obj.value = 72
            return 7
        new = [x for x in self.use if x[4] > since.value]
        if not new:
            return 6
        for i, (pid, sm, enc, dec, at) in enumerate(new):
            buf[i].pid, buf[i].smUtil, buf[i].encUtil, buf[i].decUtil, buf[i].timeStamp = pid, sm, enc, dec, at
        n._obj.value = len(new)
        return 0

    def nvmlDeviceGetMemoryInfo(self, h, m):
        m._obj.used = (self.used + self.reserved) << 20        # v1 counts the driver's reservation
        return 0

    def nvmlDeviceGetMemoryInfo_v2(self, h, m):
        if m._obj.version != 0x02000028:                        # not NVML_STRUCT_VERSION(Memory, 2): as v1 answers
            m._obj.used = (self.used + self.reserved) << 20
            return 0
        m._obj.used, m._obj.reserved = self.used << 20, self.reserved << 20
        return self.rc

    def nvmlInit_v2(self):
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, i, h):
        return 0

    def nvmlErrorString(self, rc):
        return b"stand-in"

    def nvmlDeviceGetComputeRunningProcesses_v3(self, h, n, buf):
        n._obj.value = len(self.procs)
        for i, (pid, mib) in enumerate(self.procs):
            buf[i].pid = pid
            buf[i].usedGpuMemory = t_watch.NOT_AVAILABLE if mib is None else mib << 20
        return self.rc

    def nvmlDeviceGetGpcClkVfOffset(self, h, v):
        v._obj.value = self.core
        return 0

    def nvmlDeviceGetMemClkVfOffset(self, h, v):
        v._obj.value = self.mem
        return 0


class TheCard(unittest.TestCase):
    def test_each_processs_use_since_the_last_reading(self):
        def use(card):
            try:
                return card.process_use()
            except k_nvml.NvmlError as e:
                self.fail(f"a reading of samples, or of none, raised: {e}")
        lib = Fn(use=[(7, 93, 0, 0, 100), (8, 0, 40, 0, 200), (9, 5, 0, 4294967295, 200), (0, 90, 0, 0, 300)])
        c = t_watch.Card(lib)
        self.assertEqual(use(c), [], "samples from before the card was opened are not read")
        c.stamp = 50
        self.assertEqual(use(c), [(7, 93), (8, 40), (9, 5)])
        self.assertEqual((c.stamp, use(c)), (200, []))
        lib.use.append((7, 30, 0, 0, 400))
        self.assertEqual(use(c), [(7, 30)])
        self.assertEqual(use(t_watch.Card(Fn())), [], "an idle card gives no sample")
        with self.assertRaises(k_nvml.NvmlError):
            t_watch.Card(Fn(use_rc=3)).process_use()

    def test_the_processes_and_the_offsets(self):
        c = t_watch.Card(Fn(procs=[(7, 100), (8, None)], core=0, mem=-200))
        self.assertEqual(c.processes(), [(7, 100), (8, None)])
        self.assertEqual(c.offsets(), (0, -200))

    def test_a_failed_query_is_an_error_not_an_idle_card(self):
        with self.assertRaises(Exception):
            t_watch.Card(Fn(rc=999)).processes()
        with self.assertRaises(Exception):
            t_watch.Card(Fn(rc=999)).used_mib()

    def test_the_memory_in_use_leaves_the_drivers_reservation_out(self):
        self.assertEqual(t_watch.Card(Fn(used=234, reserved=461)).used_mib(), 234)


class K:
    """A stand-in for bench/k_nvml.Card's readings."""

    def __init__(self, **kw):
        self.v = {"limit": 350000, "enforced": 350000, "default": 350000, "mem": 500, "gr": 2100, "mm": 9751,
                  "card": "NVIDIA GeForce RTX 3090", **kw}

    def limit_mw(self):
        return self.v["limit"]

    def enforced_mw(self):
        return self.v["enforced"]

    def limits_mw(self):
        return self.v["default"], 100000, 350000

    def mem_used_mib(self):                         # NVML's v1 reading: the driver's reservation counted in
        return self.v["mem"] + T.RESERVED_MIB

    def uint(self, name, *a):
        return {"nvmlDeviceGetMaxClockInfo": {0: self.v["gr"], 2: self.v["mm"]}.get(a[0] if a else 0),
                "nvmlDeviceGetCurrPcieLinkGeneration": 4, "nvmlDeviceGetCurrPcieLinkWidth": 16}[name]

    def identity(self):
        return {"card": self.v["card"], "uuid": "GPU-secret", "vbios": "x", "driver": self.v.get("driver", T.DRIVER)}


class FakeCard:
    def __init__(self, procs=(), offsets=(0, 0), **kw):
        self.k, self._procs, self._offsets = K(**kw), list(procs), offsets

    def processes(self):
        return self._procs

    def used_mib(self):
        return self.k.v["mem"]

    def offsets(self):
        return self._offsets


class TheGate(unittest.TestCase):
    def test_offsets_0_and_350_w(self):
        self.assertEqual(t_gate.problems(t_gate.state(FakeCard())), [])
        for kw, text in (({"offsets": (0, 800)}, "memory_clock_offset=800"),
                         ({"offsets": (100, 0)}, "graphics_clock_offset=100"),
                         ({"limit": 420000}, "power_limit_w=420"),
                         ({"enforced": 300000}, "enforced_power_limit_w=300")):
            with self.subTest(text):
                self.assertIn(text, " ".join(t_gate.problems(t_gate.state(FakeCard(**kw)))))

    def test_its_exit(self):
        for card, rc in ((FakeCard(), 0), (FakeCard(offsets=(0, 800)), 1)):
            with mock.patch.object(t_watch, "Card", lambda card=card: card), mock.patch.object(sys, "stdout"), \
                    mock.patch.object(sys, "stderr"):
                self.assertEqual(t_gate.main([]), rc)

        def broken():
            raise OSError("no NVML")
        with mock.patch.object(t_watch, "Card", broken), mock.patch.object(sys, "stderr"):
            self.assertEqual(t_gate.main([]), 1)

    def test_a_recorded_state(self):
        ok = {"graphics_clock_offset": 0, "memory_clock_offset": 0, "power_limit_w": 350.0,
              "enforced_power_limit_w": 350.0, "default_limit_w": 350.0, "card": "NVIDIA GeForce RTX 3090",
              "driver": T.DRIVER}
        self.assertTrue(t_gate.recorded_ok(json.dumps(ok)))
        for key in ok:
            with self.subTest(key=key):
                self.assertFalse(t_gate.recorded_ok(json.dumps(dict(ok, **{key: 1}))))
        self.assertFalse(t_gate.recorded_ok(""))
        self.assertFalse(t_gate.recorded_ok("[]"))


def sample(t: float, **kw) -> dict:
    gpu = {"procs": [{"pid": 7, "mib": 20000, "ours": True}], "used_mib": [20500, 20500], "util": 90,
           "mem_mhz": T.MEMORY_CLOCK_MHZ, "gr_mhz": 2100, "power_w": 340.0, "temp_c": 70, "limit_w": 350.0,
           "enforced_w": 350.0, "reasons": 0, "proc_use": {"ours": 90, "other": 0}}
    gpu.update(kw.pop("gpu", {}))
    return {"t": t, "gpu": gpu, "swap_kb": 0, "busy_s": kw.pop("busy_s", t * 0.3), "unit_usec": t * 2e5,
            "stop_file": False, **kw}


def broken(*samples, median=None) -> list[str]:
    c = t_watch.Checker(median)
    for s in samples:
        c.feed(s)
    c.end()
    return sorted(c.broken)


class TheRules(unittest.TestCase):
    def test_a_quiet_run_breaks_none(self):
        self.assertEqual(broken(*[sample(float(i)) for i in range(400)], median=0.1), [])

    def test_each_rule(self):
        cases = {"process": {"gpu": {"procs": [{"pid": 7, "mib": 20000, "ours": True},
                                               {"pid": None, "mib": 10, "ours": False}]}},
                 "memory": {"gpu": {"used_mib": [25000, 21100]}},
                 "use": {"gpu": {"proc_use": {"ours": 90, "other": 99}}},
                 "swap": {"swap_kb": 4},
                 "limit": {"gpu": {"enforced_w": 300.0}},
                 "stop": {"stop_file": True}}
        for rule, kw in cases.items():
            with self.subTest(rule=rule):
                n = T.OTHER_UTIL_SAMPLES + 1 if rule == "use" else 1
                self.assertEqual(broken(sample(0.0), *[sample(1.0 + i, **kw) for i in range(n)]), [rule])

    def test_anothers_use_of_the_card_over_a_minute(self):
        def at(t, ours=90, other=0):
            return sample(float(t), gpu={"proc_use": {"ours": ours, "other": other}})
        five = [at(i, other=T.OTHER_UTIL) for i in range(T.OTHER_UTIL_SAMPLES)]
        self.assertEqual(broken(*five), [])
        self.assertEqual(broken(*five, at(5, other=T.OTHER_UTIL)), ["use"])
        later = [at(i) for i in range(5, 65)] + [at(65, other=99)]
        self.assertEqual(broken(*five, *later), [], "the first five have left the window")
        self.assertEqual(broken(*[at(i, other=T.OTHER_UTIL - 1) for i in range(20)]), [])

        self.assertEqual(broken(*[at(i, ours=T.OTHER_UTIL - 1, other=99) for i in range(20)]), [],
                         "a server reading its model in")
        six = [at(i, ours=T.OTHER_UTIL, other=T.OTHER_UTIL) for i in range(T.OTHER_UTIL_SAMPLES + 1)]
        self.assertEqual(broken(*six), ["use"])
        c = t_watch.Checker(None)
        c.feed(at(0, ours=T.LOAD_UTIL - 1))
        c.feed(at(1, ours=T.LOAD_UTIL))
        self.assertEqual(c.own_use, 1)

    def test_the_card_memory_of_the_runs_own_unread_is_a_break(self):
        s = sample(1.0, gpu={"procs": [{"pid": 7, "mib": None, "ours": True}]})
        self.assertEqual(broken(sample(0.0), s), ["memory"])

    def test_the_memory_rule_takes_the_lower_of_the_two_readings(self):
        # the server loading between the two readings: the lower one counts
        self.assertEqual(broken(sample(0.0, gpu={"used_mib": [20500, 25000]})), [])

    def test_the_sampler_silent(self):
        self.assertEqual(broken(sample(0.0), sample(30.0)), [])
        self.assertEqual(broken(sample(0.0), sample(31.0)), ["gap"])

    def test_another_memory_clock_over_one_percent_of_the_load(self):
        other = {"mem_mhz": 9751}
        run = [sample(float(i)) for i in range(299)] + [sample(299.0 + i, gpu=other) for i in range(3)]
        self.assertEqual(broken(*run), [], "3 of 302 is under 1 %")
        run.append(sample(302.0, gpu=other))
        self.assertEqual(broken(*run), ["clock"])
        # under the running threshold's 300 samples, the end judges the share
        c = t_watch.Checker(None)
        for i in range(50):
            self.assertEqual(c.feed(sample(float(i), gpu=other)), [])
        said = c.end()
        self.assertEqual(list(c.broken), ["clock"])
        self.assertEqual(said, [c.broken["clock"]])
        # while the run goes: from 300 loaded samples on, more than half at another clock stops it at once
        c = t_watch.Checker(None)
        said = [x for i in range(299) for x in c.feed(sample(float(i), gpu=other))]
        self.assertEqual(said, [])
        said = c.feed(sample(299.0, gpu=other))
        self.assertEqual(len(said), 1)
        self.assertIn("the memory clock", said[0])
        c = t_watch.Checker(None)
        said = [x for i in range(300) for x in c.feed(sample(float(i), gpu=other if i % 2 else {}))]
        self.assertEqual(said, [], "half is not more than half")
        self.assertEqual(len(c.feed(sample(300.0, gpu=other))), 1)
        # a few at the start stop nothing while the run goes; the end judges their share
        c = t_watch.Checker(None)
        said = [x for i in range(400) for x in c.feed(sample(float(i), gpu=other if i < 5 else {}))]
        self.assertEqual(said, [])
        self.assertEqual(len(c.end()), 1)
        # an idle card's clock is not the load's, nor a desktop's redraw while no server of the run is on the card
        self.assertEqual(broken(*[sample(float(i), gpu={"mem_mhz": 405, "util": 49}) for i in range(400)]), [])
        desktop = {"procs": [], "used_mib": [500, 500], "mem_mhz": 810}
        self.assertEqual(broken(*[sample(float(i), gpu=desktop) for i in range(400)]), [])

    def test_the_service_and_the_packages(self):
        self.assertEqual(broken(sample(0.0, service="5", packages=False), sample(1.0, service="5", packages=False)), [])
        self.assertEqual(broken(sample(0.0, service="unreadable: exit 1", packages=False)), ["service"])
        for later, rule in (({"service": "6"}, "service"), ({"service": "unreadable: exit 1"}, "service"),
                            ({"packages": True}, "packages"), ({"packages": None}, "packages")):
            with self.subTest(later=later):
                self.assertEqual(broken(sample(0.0, service="5", packages=False), sample(1.0, **later)), [rule])

    def test_other_processes_over_the_pilots_median(self):
        def run(other: float) -> list[dict]:
            return [sample(float(i), busy_s=i * (other + 0.2)) for i in range(120)]
        self.assertEqual(broken(*run(0.55), median=0.1), [])
        self.assertEqual(broken(*run(0.65), median=0.1), ["cpu"])
        self.assertEqual(broken(*run(3.0)), [], "a pilot has no median to compare with")
        c = t_watch.Checker(None)
        for s in run(0.4):
            c.feed(s)
        self.assertTrue(c.cpu_windows)
        for w in c.cpu_windows:
            self.assertAlmostEqual(w, 0.4)

    def test_a_window_is_60_s(self):
        c = t_watch.Checker(None)
        for i in range(60):
            c.feed(sample(float(i)))
        self.assertEqual(c.cpu_windows, [])
        c.feed(sample(60.0))
        self.assertEqual(len(c.cpu_windows), 1)

    def test_a_files_median_and_its_bad_lines(self):
        d = scratch(self)
        f = d / "watch.jsonl"
        f.write_text("".join(json.dumps(sample(float(i), busy_s=i * 0.5)) + "\n" for i in range(100)) + "[1]\nx\n",
                     encoding="utf-8")
        self.assertEqual(t_watch.read_samples(f)[1], 2)
        self.assertAlmostEqual(t_watch.cpu_median(f), 0.3)
        f.write_text(json.dumps(sample(0.0)) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            t_watch.cpu_median(f)


class TheUnit(unittest.TestCase):
    """bench/qwen4t.service.in's own commands, with a stand-in systemctl."""

    def lines(self, key: str) -> list[str]:
        text = (ROOT / "bench" / "qwen4t.service.in").read_text(encoding="utf-8")
        return [x.split("=", 1)[1] for x in text.splitlines() if x.startswith(key + "=")]

    def test_only_the_timers_that_ran_are_started_again(self):
        d = scratch(self)
        log, noted = d / "log", d / "timers"
        fake = d / "systemctl"
        fake.write_text(f'#!/bin/sh\necho "$@" >> {log}\n'
                        '[ "$1" = is-active ] && [ "$3" = apt-daily-upgrade.timer ] && exit 3\nexit 0\n',
                        encoding="utf-8")
        fake.chmod(0o755)
        for line in self.lines("ExecStartPre") + self.lines("ExecStopPost"):
            m = re.match(r"^\S*/bin/sh -c '(.*)'$", line)
            if m:
                body = m.group(1).replace("$$", "$").replace("/run/qwen4t.timers", str(noted))
                body = body.replace("/usr/bin/systemctl", str(fake))
                subprocess.run(["sh", "-c", body], env={"PATH": f"{d}:/usr/bin:/bin"}, check=True)
        self.assertEqual(log.read_text(encoding="utf-8").splitlines()[-1], "start apt-daily.timer")
        self.assertFalse(noted.exists())

    def test_the_root_commands_search_no_directory_the_run_writes(self):
        for line in self.lines("Environment"):
            self.assertNotRegex(line, r"\b(PATH|HOME)=")
        roots = [x for key in ("ExecStartPre", "ExecStopPost") for x in self.lines(key)]
        self.assertEqual(len(roots), 6)
        for line in roots:
            with self.subTest(line=line):
                self.assertRegex(line, r"^-?\+/(usr/bin|bin)/\S+ ")
                self.assertNotRegex(line, r"(?<![\w./-])(systemctl|xargs|rm|nvidia-smi|sh)(?![\w.-])")

    def test_a_server_killed_for_memory_does_not_end_the_run(self):
        self.assertEqual(self.lines("OOMPolicy"), ["continue"])

    def test_one_failed_restore_does_not_skip_the_next(self):
        self.assertTrue(self.lines("ExecStopPost"))
        for line in self.lines("ExecStopPost"):
            self.assertTrue(line.startswith("-+"), line)


class TheHostReadings(unittest.TestCase):
    def test_the_processors_busy_time(self):
        self.assertEqual(t_watch.busy_ticks("cpu  1 2 4 8 16 32 64 128 256 512\ncpu0 9 9 9 9 9 9 9\n"),
                         1 + 2 + 4 + 32 + 64 + 128)

    def test_the_units_processes_and_time(self):
        d = scratch(self)
        (d / "cgroup.procs").write_text(f"{os.getpid()}\n99999999\n", encoding="utf-8")
        (d / "cpu.stat").write_text("usage_usec 1234\nuser_usec 1\n", encoding="utf-8")
        self.assertEqual(t_watch.cgroup_pids(d), {os.getpid(), 99999999})
        self.assertEqual(t_watch.cgroup_usec(d), 1234)
        self.assertGreaterEqual(t_watch.swap_kb([os.getpid(), 99999999]), 0)
        (d / "cpu.stat").write_text("user_usec 1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            t_watch.cgroup_usec(d)

    def test_a_package_since_the_start(self):
        log = scratch(self) / "dpkg.log"
        log.write_text("2026-12-30 01:00:00 upgrade libc6:amd64 1 2\n2026-12-30 02:00:00 install nvidia-driver:amd64 "
                       "<none> 1\n", encoding="utf-8")
        os.utime(log, (2000000000, 2000000000))
        since = t_watch.dt.datetime(2026, 12, 30, 1, 30).timestamp()
        self.assertIs(t_watch.packages_changed(since, log), True)
        self.assertIs(t_watch.packages_changed(since + 3600, log), False)
        log.write_text("2026-12-30 02:00:00 install cuda-toolkit:amd64 <none> 1\n", encoding="utf-8")
        os.utime(log, (2000000000, 2000000000))
        self.assertIs(t_watch.packages_changed(since, log), True)
        log.write_text("2026-12-30 02:00:00 upgrade libc6:amd64 1 2\n", encoding="utf-8")
        os.utime(log, (2000000000, 2000000000))
        self.assertIs(t_watch.packages_changed(since, log), False, "not an NVIDIA or CUDA package")
        os.utime(log, (since - 100, since - 100))
        self.assertIs(t_watch.packages_changed(since, log), False, "not written since the start")
        self.assertIsNone(t_watch.packages_changed(since, log.parent / "none"))

    def test_one_sample_names_no_one_else(self):
        d = scratch(self)
        (d / "cgroup.procs").write_text("7\n", encoding="utf-8")
        (d / "cpu.stat").write_text("usage_usec 5\n", encoding="utf-8")

        class Sampled:
            def sample(self):
                return {"procs": [(7, 100), (4242, 50), (8, 10)], "used_mib": [160, 160], "util": 0, "mem_mhz": 405,
                        "gr_mhz": 210, "power_w": 20.0, "temp_c": 30, "limit_w": 350.0, "enforced_w": 350.0,
                        "reasons": 1, "use": [(7, 80), (4242, 12), (8, 3)]}
        seen = {8}                                  # in the unit at the last sample, gone since
        with mock.patch.object(t_watch, "service_started", lambda: "5"), \
                mock.patch.object(t_watch, "packages_changed", lambda since: False):
            s = t_watch.one_sample(Sampled(), d, seen, 0.0, True, d / "stop")
        self.assertEqual(s["gpu"]["procs"], [{"pid": 7, "mib": 100, "ours": True},
                                             {"pid": None, "mib": 50, "ours": False},
                                             {"pid": 8, "mib": 10, "ours": True}])
        self.assertEqual((seen, s["service"], s["packages"], s["stop_file"], s["unit_usec"]),
                         ({7}, "5", False, False, 5))
        self.assertNotIn("4242", json.dumps(s))
        self.assertEqual(s["gpu"]["proc_use"], {"ours": 80, "other": 12})


class TheDriversReadings(unittest.TestCase):
    def test_the_unit_alone(self):
        self.assertEqual(t_run.own_cgroup("0::/system.slice/qwen4t.service\n"),
                         Path("/sys/fs/cgroup/system.slice/qwen4t.service"))
        for text in ("0::/user.slice/user-1000.slice/session-2.scope\n", "1:name=x:/\n"):
            with self.subTest(text=text), self.assertRaises(t_run.Stop):
                t_run.own_cgroup(text)

    def test_the_registration_holds_the_printed_section(self):
        self.assertEqual(t_run.registration_problems((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")), [])
        self.assertTrue(t_run.registration_problems("## Phase T: something else\n"))

    def test_the_card_before_and_after(self):
        state, bad = t_run.card_state(FakeCard())
        self.assertEqual(bad, [])
        self.assertTrue(t_gate.recorded_ok(json.dumps(state)))
        self.assertNotIn("secret", json.dumps(state))
        self.assertEqual(state["memory_used_mib"], 500)
        self.assertEqual(t_run.card_state(FakeCard(mem=1000))[1], [], "the driver's reservation is not counted")
        for card, text in ((FakeCard(card="NVIDIA GeForce RTX 4090"), "card NVIDIA GeForce RTX 4090"),
                           (FakeCard(default=420000), "default limit 420"),
                           (FakeCard(driver="590.1"), "driver 590.1"),
                           (FakeCard(procs=[(1, 5)]), "a compute process is on the card"),
                           (FakeCard(mem=2000), "2000 MiB")):
            with self.subTest(text=text):
                self.assertIn(text, " ".join(t_run.card_state(card)[1]))

    def test_the_host_before_anything_heavy(self):
        d = scratch(self)

        def checks(load=0.1, kb=30 << 20, timers="inactive", stop=False, kernel=T.KERNEL, upgrade="inactive",
                   boot="active"):
            flag = d / "stop"
            flag.unlink(missing_ok=True)
            if stop:
                flag.write_text("x", encoding="utf-8")
            lines = []
            with mock.patch.object(t_run, "host_facts", lambda: ["kernel: x"]), \
                    mock.patch.object(t_run, "kernel_release", lambda: kernel), \
                    mock.patch.object(t_run, "meminfo", lambda key: kb), \
                    mock.patch.object(t_run, "loadavg", lambda: load), \
                    mock.patch.object(T, "STOP_FILE", str(flag)), \
                    mock.patch.object(t_run.subprocess, "run", lambda a, **k: done(
                        3, (boot if a[-1] == t_watch.BOOT_SERVICE
                            else upgrade if a[-1].endswith(".service") else timers) + "\n")):
                return t_run.host_checks(lines.append), lines
        bad, lines = checks()
        self.assertEqual(bad, [])
        self.assertIn("apt-daily.timer: inactive", lines)
        self.assertIn("apt-daily-upgrade.service: inactive", lines)
        self.assertEqual(checks(upgrade="failed")[0], [])
        for kw, text in (({"load": 1.5}, "load average is 1.5"), ({"kb": 10 << 20}, "of memory available"),
                         ({"kernel": "7.0.0-45-generic"}, "kernel 7.0.0-45-generic"),
                         ({"timers": "active"}, "is active, not stopped"), ({"stop": True}, "a file at"),
                         ({"upgrade": "activating"}, "apt-daily.service is activating"),
                         ({"boot": "inactive"}, "nvidia-overclock.service is inactive, so the unit would not")):
            with self.subTest(text=text):
                self.assertIn(text, " ".join(checks(**kw)[0]))

    def test_the_builds_clone(self):
        d = scratch(self)
        g = ["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run([*g, "init", "-q"], check=True)
        (d / "a").write_text("1", encoding="utf-8")
        subprocess.run([*g, "add", "a"], check=True)
        subprocess.run([*g, "commit", "-qm", "a"], check=True)
        out = subprocess.run([*g, "rev-parse", "HEAD", "HEAD^{tree}"], check=True, capture_output=True,
                             text=True).stdout.split()
        build = {"clone": str(d), "commit": out[0], "tree": out[1]}
        lines = []
        self.assertEqual(t_run.clone_problems(build, lines.append), [])
        self.assertEqual(lines, [f"build's clone: {d}  HEAD {out[0]}  tree {out[1]}  status: clean"])
        (d / "new").write_text("x", encoding="utf-8")
        self.assertTrue(t_run.clone_problems(build, lines.append))
        self.assertIn("status: modified", lines[-1])
        (d / "new").unlink()
        self.assertTrue(t_run.clone_problems(dict(build, commit="0" * 40), lines.append))


# what the driver would reach for past its D_ENV_ONLY exit: each, were it called, only says so and fails
STUBBED = ("sudo", "nvidia-smi", "systemctl", "journalctl", "setsid", "mktemp")


class TheRunnersEnvironment(unittest.TestCase):
    """bench/run_d.sh's D_ENV_ONLY, run as the driver runs it: it prints and stops before touching anything."""

    def env(self, pilot: bool) -> dict:
        home = scratch(self)
        stubs = home / "stubs"
        stubs.mkdir()
        for name in STUBBED:
            (stubs / name).write_text(f"#!/bin/sh\necho {name} >> '{home}/called'\nexit 99\n", encoding="utf-8")
            (stubs / name).chmod(0o755)
        try:
            base = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(home), "USER": "someone"}
            got = t_run.runner_env(pilot, base, "/b/llama-server")
        except t_run.Stop as e:
            self.fail(f"D_ENV_ONLY did not print and exit: {e}")
        self.assertFalse((home / "called").exists(), "the environment was printed after a program was run")
        return got

    def test_phase_ss_with_this_hosts_values(self):
        e = self.env(False)
        for k, v in (("BENCH_S_RUN", "on"), ("BENCH_T_RUN", "on"), ("BENCH_PIN_CPUS", T.SERVER_CPUS),
                     ("BENCH_KERNEL_LOG_CMD", T.KERNEL_LOG_CMD), ("BENCH_BUILD_RECORD_SHA", T.BUILD_RECORD_SHA),
                     ("LLAMA_SERVER_BIN", "/b/llama-server"), ("BENCH_ALT_SERVER_BIN", "/b/llama-server"),
                     ("LD_LIBRARY_PATH", t_run.CUDA_LIB), ("BENCH_MAX_TOKENS", "2048"), ("BENCH_RESUME", "off")):
            with self.subTest(k=k):
                self.assertEqual(e.get(k), v)
        self.assertNotIn("USER", e)
        self.assertNotIn("BENCH_CRASH_GATE", e)
        self.assertEqual(e["BENCH_PROMPT_FILE_SHA"], t_run.S.PROMPTS_SHA)

    def test_the_pilot_reads_phase_hs_file(self):
        e = self.env(True)
        self.assertEqual(e["BENCH_S_RUN"], "on")
        self.assertNotEqual(e["BENCH_PROMPT_FILE_SHA"], t_run.S.PROMPTS_SHA)


class FakeWatcher:
    def __init__(self, rc=None):
        self.rc = rc

    def poll(self):
        return self.rc


RUNNER = '''import json, os, signal, sys
out = os.environ["BENCH_OUT"]
os.makedirs(out, exist_ok=True)
mode = os.environ.get("MODE", "ok")
with open(out + "/env.json", "w") as f:
    json.dump({"pid": os.getpid(), "cpus": sorted(os.sched_getaffinity(0)),
               "env": {k: v for k, v in os.environ.items() if k.startswith("BENCH_")}}, f)
if mode == "ok":
    open(out + "/RUN_COMPLETE.json", "w").write("{}")
elif mode in ("HANG.json", "CRASH_GATE_FAILED", "LOAD_STOPPED.json", "NO_WARMUP.json"):
    open(out + "/" + mode, "w").write("{}")
    open(out + "/RUN_COMPLETE.json", "w").write("{}")
elif mode == "exit3":
    sys.exit(3)
elif mode == "wait":
    # ends without a marker if the driver does not stop for what it waits on
    signal.alarm(20)
    signal.pause()
elif mode == "slow":
    # ends with a marker after two seconds, long enough for the driver to look at it twice
    signal.signal(signal.SIGALRM, lambda *a: None)
    signal.alarm(2)
    signal.pause()
    open(out + "/RUN_COMPLETE.json", "w").write("{}")
'''
WATCHER = '''import signal, sys
from pathlib import Path
if Path(sys.argv[1], "fail").exists():
    sys.exit(1)
Path(sys.argv[1], "watch.jsonl").write_text(" ".join(sys.argv[2:]) + "\\n")
signal.pause()
'''


class Driven(unittest.TestCase):
    """A driver over stand-ins for the runner, the watcher and the report, in a directory of its own."""

    def setUp(self):
        self.d = scratch(self)
        (self.d / "bench").mkdir()
        (self.d / "analysis").mkdir()
        (self.d / "bench" / "retest_runner.py").write_text(RUNNER, encoding="utf-8")
        (self.d / "bench" / "t_watch.py").write_text(WATCHER, encoding="utf-8")
        self.out = self.d / "out"
        self.out.mkdir()
        for patch in (mock.patch.object(t_run, "ROOT", self.d), mock.patch.object(T, "CLIENT_CPUS", "0"),
                      mock.patch.object(T, "SAMPLER_CPU", "0"), mock.patch.object(sys, "stdout")):
            patch.start()
            self.addCleanup(patch.stop)
        self.drv = t_run.Driver(self.out, {"PATH": "/usr/bin:/bin"}, self.d / "cg")
        self.drv.watcher = FakeWatcher()


class TheSquares(Driven):
    def test_the_runner_runs_on_the_client_cpus_with_the_drivers_settings(self):
        self.drv.run_square("sq1", BENCH_ARMS="a")
        got = json.loads((self.out / "sq1" / "env.json").read_text(encoding="utf-8"))
        self.assertEqual(got["cpus"], [0])
        self.assertEqual({k: got["env"].get(k) for k in ("BENCH_OUT", "BENCH_CRASH_GATE", "BENCH_DRIVER_PID",
                                                          "BENCH_ARMS", "BENCH_OWNED")},
                         {"BENCH_OUT": str(self.out / "sq1"), "BENCH_CRASH_GATE": T.CRASH_GATE,
                          "BENCH_DRIVER_PID": str(os.getpid()), "BENCH_ARMS": "a",
                          "BENCH_OWNED": str(self.out / ".pids" / "servers")})

    def test_a_marker_a_fatal_exit_or_no_marker_stops_the_run(self):
        for mode, text in (("HANG.json", "a hang"), ("CRASH_GATE_FAILED", "the crash gate failed"),
                           ("LOAD_STOPPED.json", "a load failure"), ("NO_WARMUP.json", "no warm-up"),
                           ("exit3", "the runner exited 3"), ("none", "neither marker")):
            with self.subTest(mode=mode), self.assertRaisesRegex(t_run.Stop, text):
                self.drv.env["MODE"] = mode
                self.drv.run_square(f"sq_{mode}")

    def test_an_interference_or_a_dead_watcher_stops_a_running_square(self):
        started, popen = [], subprocess.Popen

        def kept(*a, **k):
            started.append(popen(*a, **k))
            return started[-1]
        patch = mock.patch.object(t_run.subprocess, "Popen", kept)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(lambda: [(p.kill(), p.wait()) for p in started])
        self.drv.env["MODE"] = "wait"
        (self.out / "INTERFERENCE.json").write_text('{"rules": ["swap"]}', encoding="utf-8")
        with self.assertRaisesRegex(t_run.Stop, "interference"):
            self.drv.run_square("sq0")
        (self.out / "INTERFERENCE.json").unlink()
        self.drv.watcher = FakeWatcher(rc=1)
        with self.assertRaisesRegex(t_run.Stop, "the watcher is gone"):
            self.drv.run_square("sq1")
        self.assertEqual([p.poll() for p in started], [None, None], "both runners were running when it stopped")

    def test_a_silent_watcher_stops_a_running_square(self):
        started, popen = [], subprocess.Popen

        def kept(*a, **k):
            started.append(popen(*a, **k))
            return started[-1]
        patch = mock.patch.object(t_run.subprocess, "Popen", kept)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(lambda: [(p.kill(), p.wait()) for p in started])
        f = self.out / "watch.jsonl"
        f.write_text("{}\n", encoding="utf-8")
        self.drv.env["MODE"] = "slow"
        try:
            self.drv.run_square("sq1")                          # a sample just written
        except t_run.Stop as e:
            self.fail(f"a sample just written stopped the run: {e}")
        os.utime(f, (time.time() - T.GAP_S - 5,) * 2)
        self.drv.env["MODE"] = "wait"
        with self.assertRaisesRegex(t_run.Stop, "the watcher wrote nothing for more than"):
            self.drv.run_square("sq2")

    def test_the_retries_the_report_names(self):
        def report(text: str, rc: int = 0) -> None:
            (self.d / "analysis" / "t_report.py").write_text(
                f"import sys\nsys.stdout.write({text!r})\nsys.exit({rc})\n", encoding="utf-8")
        ran = []
        self.drv.run_square = lambda name, **kw: ran.append((name, kw))
        report(f"{T.ARMS[1]} 2\n")
        self.drv.retry_round(1, "retry")
        self.assertEqual(ran, [(f"retry_{T.ARMS[1]}_rep2",
                                {"BENCH_ARMS": T.ARMS[1], "BENCH_ORDER": "cyclic", "BENCH_BLOCK": "2",
                                 "BENCH_REPEATS": "1"})])
        for text, rc, why in (("other-arm 1\n", 0, "not ARM SUBBLOCK"), (f"{T.ARMS[0]} 4\n", 0, "not ARM SUBBLOCK"),
                              ("", 1, "no retries chosen")):
            report(text, rc)
            with self.subTest(text=text), self.assertRaisesRegex(t_run.Stop, why):
                self.drv.retry_round(2, "retry2")

    def test_every_process_of_the_unit_but_the_driver_is_ended(self):
        alive = {os.getpid(), 111, 222}
        sent = []

        def kill(pid, sig):
            sent.append((pid, sig))
            if pid == 111 or sig == signal.SIGKILL:
                alive.discard(pid)
        with mock.patch.object(t_run.t_watch, "cgroup_pids", lambda cg: set(alive)), \
                mock.patch.object(t_run.os, "kill", kill), mock.patch.object(t_run.time, "sleep", lambda s: None):
            self.drv.end_runners()
        self.assertEqual(alive, {os.getpid()})
        self.assertEqual({p for p, s in sent if s == signal.SIGTERM}, {111, 222})
        self.assertEqual({p for p, s in sent if s == signal.SIGKILL}, {222})

    def test_the_watcher_starts_writing_or_the_run_stops(self):
        self.drv.watcher = None
        self.drv.start_watcher(0.25)
        self.addCleanup(self.drv.stop_watcher)
        argv = (self.out / "watch.jsonl").read_text(encoding="utf-8").split()
        self.assertEqual(argv, ["--cgroup", str(self.d / "cg"), "--cpu-median", "0.25"])
        self.drv.stop_watcher()
        self.assertIsNotNone(self.drv.watcher.poll())
        (self.out / "watch.jsonl").unlink()
        (self.out / "fail").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(t_run.Stop, "the watcher wrote nothing"):
            self.drv.start_watcher(None)


class TheMainFlow(unittest.TestCase):
    """t_run.main over stand-ins for every check and program it runs."""

    def setUp(self):
        self.d = scratch(self)
        self.calls = []
        self.fail_at = None
        calls = self.calls

        def preflight(env, build, record):
            record("preflight read")
            if self.fail_at == "preflight":
                raise t_run.Stop("preflight: nope")
            return {"head": "ab" * 20, "service": "5"}

        def square(drv, name, **kw):
            calls.append(("square", name, kw.get("BENCH_ORDER"), kw.get("BENCH_LOAD_PILOT")))
            if self.fail_at == "interference":
                (drv.out / "INTERFERENCE.json").write_text('{"rules": ["swap"]}', encoding="utf-8")
            if self.fail_at == "square":
                raise t_run.Stop("interference: x")
            if self.fail_at == "crash":
                raise RuntimeError("boom")

        patches = (mock.patch.object(t_run, "ROOT", self.d), mock.patch.object(t_run, "own_cgroup", lambda: self.d),
                   mock.patch.object(t_run.NB, "read_record", lambda *a, **k: {"server": "/s"}),
                   mock.patch.object(t_run, "runner_env", lambda p, b, s: {"BENCH_S_RUN": "on", "PATH": "/x"}),
                   mock.patch.object(t_run, "preflight", preflight),
                   mock.patch.object(t_run, "pilot_history", lambda: ["no more"] if self.fail_at == "history" else []),
                   mock.patch.object(t_run, "pilot_passed", lambda d, head, record: 0.2),
                   mock.patch.object(t_run.Driver, "start_watcher", lambda drv, m: calls.append(("watch", m))),
                   mock.patch.object(t_run.Driver, "run_square", square),
                   mock.patch.object(t_run.Driver, "retry_round", lambda drv, n, p: calls.append(("retry", n, p))),
                   mock.patch.object(t_run.Driver, "stop_watcher", lambda drv: calls.append(("stop_watcher",))),
                   mock.patch.object(t_run.Driver, "end_runners", lambda drv: calls.append(("end_runners",))),
                   mock.patch.object(t_run.t_watch, "service_started", lambda: "5"),
                   mock.patch.object(t_run.t_watch, "packages_changed",
                                     lambda since: self.fail_at == "packages"),
                   mock.patch.object(t_run.t_watch, "Card", self.card), mock.patch.object(t_run.t_watch, "EVERY_S", 0),
                   mock.patch.object(t_run.signal, "signal", lambda *a: None),
                   mock.patch.object(sys, "stdout"), mock.patch.object(sys, "stderr"))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def card(self):
        return FakeCard(offsets=(0, 800)) if self.fail_at == "card" else FakeCard()

    def dirs(self) -> list[Path]:
        return sorted(p for p in (self.d / "results").rglob("*") if p.is_dir() and p.name.startswith(("t1_", "tload_")))

    def test_a_refused_check_writes_no_directory(self):
        self.fail_at = "preflight"
        self.assertEqual(t_run.main(["--pilot"]), 3)
        self.assertFalse((self.d / "results").exists())
        self.assertEqual(self.calls, [])

    def test_a_pilot(self):
        self.assertEqual(t_run.main(["--pilot"]), 0)
        (out,) = self.dirs()
        self.assertEqual(out.parent.name, "pilot")
        env = (out / "env.txt").read_text(encoding="utf-8")
        for line in ("preflight read", f"pilot: load-t1  run: t1  seed: {T.SEED}",
                     "at the end: the boot service not started again, no NVIDIA or CUDA package changed"):
            self.assertIn(line + "\n", env)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(t_gate.recorded_ok((out / "gpu_state_after.txt").read_text(encoding="utf-8")))
        self.assertIn("KERNEL LOG UNAVAILABLE", (out / "kernel.log").read_text(encoding="utf-8"))
        self.assertEqual(self.calls, [("watch", None), ("square", "t1", "cyclic", "on"), ("stop_watcher",),
                                      ("end_runners",)])

    def test_a_run_and_its_retry_rounds(self):
        self.assertEqual(t_run.main(["--pilot-dir", str(self.d / "p")]), 0)
        (out,) = self.dirs()
        self.assertIn(f"pilot: 0  run: t1  seed: {T.SEED}\n", (out / "env.txt").read_text(encoding="utf-8"))
        self.assertEqual(self.calls, [("watch", 0.2), ("square", "sq1", "williams", None), ("retry", 1, "retry"),
                                      ("retry", 2, "retry2"), ("stop_watcher",), ("end_runners",)])

    def test_a_stop_or_a_crash_ends_the_watcher_before_the_runners(self):
        for fail_at, text in (("square", "interference: x"), ("crash", "the driver crashed"),
                              ("packages", "a package changed"), ("interference", "interference: {"),
                              ("card", "the card at the end: memory_clock_offset=800")):
            with self.subTest(fail_at=fail_at):
                self.fail_at = fail_at
                self.calls.clear()
                with mock.patch.object(t_run.dt, "datetime", wraps=t_run.dt.datetime) as clock:
                    clock.now.return_value = t_run.dt.datetime(2026, 12, 30, 1, 0, len(self.dirs()))
                    self.assertEqual(t_run.main(["--pilot"]), 3)
                out = self.dirs()[-1]
                self.assertIn(text, (out / "STOPPED.txt").read_text(encoding="utf-8"))
                self.assertFalse((out / "RUN_COMPLETE").exists())
                self.assertEqual(self.calls[-2:], [("stop_watcher",), ("end_runners",)])

    def test_no_pilot_where_the_pilots_leave_no_room(self):
        self.fail_at = "history"
        self.assertEqual(t_run.main(["--pilot"]), 2)
        self.assertFalse((self.d / "results").exists())


class TheScrub(unittest.TestCase):
    def test_a_word_is_taken_on_its_own(self):
        d = scratch(self)
        rec = d / "rec"
        rec.mkdir()
        (rec / "a.txt").write_text("jake jakes Jake: /var/jake/x n_ctx_jake jake_x\n", encoding="utf-8")
        (rec / "b.json").write_text(json.dumps({"rows": [{"content": "jake says"}], "peer": "10.1.2.3"}),
                                    encoding="utf-8")
        (rec / "c.json").write_text(json.dumps({"rows": [{"content": ["jake says"]}], "peer": "10.1.2.3"}),
                                    encoding="utf-8")            # a text the replacement cannot step around
        words = d / "words"
        words.write_text("jake\tuser2\n", encoding="utf-8")
        with mock.patch.object(sys, "stderr", io.StringIO()) as err:
            self.assertEqual(t_scrub.main([str(rec), "--words", str(words)]), 1)
        self.assertEqual((rec / "a.txt").read_text(encoding="utf-8"),
                         "user2 jakes user2: /var/user2/x n_ctx_jake jake_x\n")
        said = err.getvalue()
        for part in ("b.json: a private address", "c.json: a replacement would change", "c.json: a private address",
                     "c.json: word 1"):
            self.assertIn(part, said)
        for part in ("b.json: word 1", "b.json: a replacement"):
            self.assertNotIn(part, said)
        self.assertEqual(json.loads((rec / "b.json").read_text(encoding="utf-8"))["rows"][0]["content"], "jake says")

    def test_words_and_uuids_replaced_and_what_remains_named(self):
        d = scratch(self)
        rec = d / "rec"
        rec.mkdir()
        (rec / "a.txt").write_text("LabHost said GPU-0123abcd-0123-4567-89ab-0123456789ab to labacct\n",
                                   encoding="utf-8")
        (rec / "b.json").write_text('{"x": "127.0.0.1", "v": "13.6.0.2", "p": "/var/tmp/qwen4t/home/dev/m.gguf"}',
                                    encoding="utf-8")
        words = d / "words"
        words.write_text("# the second host\nlabhost\t<host>\nlabacct\t<account>\n", encoding="utf-8")
        self.assertEqual(t_scrub.main([str(rec), "--words", str(words)]), 0)
        self.assertEqual((rec / "a.txt").read_text(encoding="utf-8"), "<host> said GPU-<uuid> to <account>\n")
        note = (rec / "SCRUB.txt").read_text(encoding="utf-8")
        self.assertIn("word 1: 1 replaced by <host>", note)
        self.assertIn("card UUIDs: 1 replaced", note)

    def test_what_is_left_fails(self):
        d = scratch(self)
        rec = d / "rec"
        rec.mkdir()
        words = d / "words"
        words.write_text("labhost\t<host>\n", encoding="utf-8")
        # a replacement that still holds the word leaves it
        words.write_text("labhost\t<labhost>\n", encoding="utf-8")
        (rec / "a.txt").write_text("labhost\n", encoding="utf-8")
        with mock.patch.object(sys, "stderr") as err:
            self.assertEqual(t_scrub.main([str(rec), "--words", str(words)]), 1)
        self.assertIn("rec/a.txt: word 1 of the words file", "".join(c.args[0] for c in err.write.call_args_list))
        words.write_text("labhost\t<host>\n", encoding="utf-8")
        for text, what in (("a@example.org", "an e-mail address"), ("/home/alice/x", "a home directory"),
                           ("10.1.2.3", "a private address"), ("192.168.0.9", "a private address"),
                           ("100.64.0.1", "a private address")):
            (rec / "a.txt").write_text(text + "\n", encoding="utf-8")
            with self.subTest(text=text), mock.patch.object(sys, "stderr") as err:
                self.assertEqual(t_scrub.main([str(rec), "--words", str(words)]), 1)
                said = "".join(c.args[0] for c in err.write.call_args_list)
                self.assertIn(f"rec/a.txt: {what}", said)
                self.assertNotIn(text, said)

    def test_a_logs_times_are_not_addresses(self):
        d = scratch(self)
        rec = d / "rec"
        rec.mkdir()
        (rec / "a.log").write_text("10.02.595.817 I slot\n10.15.123.200 W x\nt=10.02.595.817\n13.6.0.2 127.0.0.1:8080\n",
                                   encoding="utf-8")
        words = d / "words"
        words.write_text("labhost\t<host>\n", encoding="utf-8")
        self.assertEqual(t_scrub.main([str(rec), "--words", str(words)]), 0)

    def test_a_responses_text_is_never_rewritten(self):
        d = scratch(self)
        rec = d / "rec"
        rec.mkdir()
        record = {"rows": [{"content": "an answer", "reasoning_content": 'labhost, it said "labhost"'}],
                  "host": "labhost", "card": "GPU-0123abcd-0123-4567-89ab-0123456789ab"}
        (rec / "a.json").write_text(json.dumps(record), encoding="utf-8")
        words = d / "words"
        words.write_text("labhost\t<host>\n", encoding="utf-8")
        self.assertEqual(t_scrub.main([str(rec), "--words", str(words)]), 0)
        got = json.loads((rec / "a.json").read_text(encoding="utf-8"))
        self.assertEqual(got, dict(record, host="<host>", card="GPU-<uuid>"))
        log = 'I body "content": "labhost, truncated\nI srv labhost "up"\n'
        (rec / "a.log").write_text(log, encoding="utf-8")                        # not a record: every word goes
        self.assertEqual(t_scrub.main([str(rec), "--words", str(words)]), 0)
        self.assertEqual((rec / "a.log").read_text(encoding="utf-8"), log.replace("labhost", "<host>"))
        (rec / "a.log").unlink()
        record = {"rows": [{"content": ["labhost"]}], "host": "labhost"}      # not a string under the key
        (rec / "a.json").write_text(json.dumps(record), encoding="utf-8")
        with mock.patch.object(sys, "stderr") as err:
            self.assertEqual(t_scrub.main([str(rec), "--words", str(words)]), 1)
        self.assertIn("rec/a.json: a replacement would change", "".join(c.args[0] for c in err.write.call_args_list))
        self.assertEqual(json.loads((rec / "a.json").read_text(encoding="utf-8")), record)

    def test_the_words_file(self):
        for text in ("", "# only a comment\n", "ab\t<x>\n", "labhost <host>\n", "labhost\t\n", "4321\t<x>\n"):
            with self.subTest(text=text), self.assertRaises(SystemExit):
                t_scrub.words(text)


if __name__ == "__main__":
    unittest.main()
