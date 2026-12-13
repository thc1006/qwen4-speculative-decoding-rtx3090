"""The loaded mode of analysis/diag/nvml_energy_reads.py, run whole against a fake card.

Nothing here touches the card, NVML, sudo or nvidia-smi: the probe's outside
commands are methods, and these tests replace every one of them. They check the
order of the limits and the restore on each way out (finished, the load gone, a
signal, a limit that does not read back, `bench/gpu_state.sh --expect` naming
the limit or an offset), the refusals before anything is set, and the window
arithmetic.
"""
from __future__ import annotations

import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "diag"))
import nvml_energy_reads as P  # noqa: E402

WATTS = 300.0


class FakeNvml:
    """A card that draws WATTS whenever it is busy, 30 W otherwise; its counter integrates
    exactly that, so every ratio is 100 % but for the timing of the reads."""

    def __init__(self, probe):
        self.probe, self.t0, self.mj0 = probe, time.monotonic(), 0
        self.enforced = 420000
        self.closed = False

    def busy(self):
        return self.probe.load is not None and self.probe.load.poll() is None

    def w(self):
        return WATTS if self.busy() else 30.0

    def energy_mj(self):
        now = time.monotonic()
        self.mj0 += self.w() * (now - self.t0) * 1000
        self.t0 = now
        return int(self.mj0)

    def power_mw(self):
        return int(self.w() * 1000)

    def field(self):
        return int(self.w() * 1000), int(time.time() * 1e6)

    def pstate(self):
        return 2 if self.busy() else 8

    def processes(self):
        return 0

    def enforced_mw(self):
        return self.enforced

    def temp_c(self):
        return 60

    def sm_mhz(self):
        return 1700

    def reasons(self):
        return P.SW_POWER_CAP

    def utilization(self):
        return 100 if self.busy() else 0

    def mem_used_mib(self):
        return 20000 if self.busy() else 5

    def limits_mw(self):
        return 420000, 100000, 450000

    def identity(self):
        return {"card": "fake", "uuid": "GPU-fake", "vbios": "0", "driver": "0", "nvml": "0"}

    def close(self):
        self.closed = True


class FakeProbe(P.Probe):
    LIMITS = (420, 280, 220)
    ORDER = ((0.05, True), (0.2, True), (0.15, False))
    ROUNDS = 2
    REST = 0.1
    SETTLE = 1.1         # a state sample before the change is within STATE_S of a window otherwise
    WARM = 0.1
    DECODE_WAIT = 10.0
    BUSY_RUN = 2
    LIMIT_WAIT = 0.3
    LIMIT_POLL = 0.01

    def __init__(self, out, tmp, **kw):
        super().__init__(out, locks=[Path(tmp) / "a.lock", Path(tmp) / "b.lock"])
        self.limit = 420
        self.sets, self.reads_ok, self.expect = [], kw.get("reads_ok", lambda w: True), kw.get("expect", (0, "", ""))
        self.checks, self.check_rc, self.check_moves = [], kw.get("check_rc", 0), kw.get("check_moves")
        self.load_life = kw.get("load_life", 120)
        self.read_off = kw.get("read_off")      # a limit at which nvidia-smi alone reads 5 W more
        self.nvml_off = kw.get("nvml_off")      # one at which NVML's enforced limit alone does
        # the enforced limit keeps its old value for this many reads after each change
        self.lag, self.lag_left, self.enforced_w = kw.get("lag", 0), 0, 420
        self.watch_cmds = kw.get("watch_cmds", [["true"], ["echo", "420.00, 420.00"], 0.3, 0.01])
        self.fake = None
        for k in ("LIMITS", "ROUNDS"):
            if k in kw:
                setattr(self, k, kw[k])

    def nvml(self):
        self.fake = FakeNvml(self)
        return self.fake

    def host_checks(self):
        return {"bench": "version: fake (commit 5ad48a079)", "model_check": "fake"}

    def set_limit_cmd(self, w):
        if self.load is None and not self.out.exists():
            # the preflight's check: the set command at the limit the card has
            self.checks.append(w)
            if self.check_rc:
                return self.check_rc
            if self.check_moves:
                self.limit = self.check_moves
            return 0
        self.sets.append(w)
        if self.reads_ok(w):
            if not self.lag:
                self.enforced_w = w
            self.limit, self.lag_left = w, self.lag
            self.follow()
        return 0

    def follow(self):
        if self.fake is not None:
            self.fake.enforced = (self.enforced_w + (5 if self.limit == self.nvml_off else 0)) * 1000

    def read_limits(self):
        if self.lag_left:
            self.lag_left -= 1
        else:
            self.enforced_w = self.limit
        self.follow()
        return float(self.limit), float(self.enforced_w) + (5 if self.limit == self.read_off else 0)

    def gpu_state(self):
        return self.expect if self.load is not None else (0, "power_limit_w=420.00", "")

    def load_argv(self):
        return [sys.executable, "-c", f"import time; time.sleep({self.load_life})"]

    def watchdog_cmds(self):
        return self.watch_cmds

    def say(self, msg):
        pass


class LoadedProbe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="qwen4-nvml-probe-")
        self.out = Path(self.tmp) / "out"

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_probe(self, **kw):
        p = FakeProbe(self.out, self.tmp, **kw)
        rc = p.main()
        return p, rc

    def test_a_full_run_sets_each_limit_in_turn_and_ends_at_420_w(self):
        p, rc = self.run_probe()
        self.assertEqual(rc, 0)
        self.assertEqual(p.sets, [280, 220, 420])
        self.assertTrue((self.out / "PROBE_COMPLETE").exists())
        self.assertEqual(len(p.windows), 3 * 2 * 3)
        self.assertEqual([w["limit"] for w in p.windows], [420] * 6 + [280] * 6 + [220] * 6)
        # the second round reversed
        self.assertEqual([w["nominal"] for w in p.windows[:6]], [0.05, 0.2, 0.15, 0.15, 0.2, 0.05])
        for w in p.windows:
            self.assertTrue(w["steady"], w)
            if w["usage_n"]:        # a window shorter than REF_S may hold no 1 s power sample
                self.assertAlmostEqual(w["c_u"], 100, delta=2)
            if w["field_on"]:
                self.assertAlmostEqual(w["c_f"], 100, delta=2)
            else:
                self.assertIsNone(w["field_j"])
        for name in ("report.md", "windows.csv", "samples.csv", "state.csv", "power.txt", "load.err"):
            self.assertTrue((self.out / name).exists(), name)
        self.assertFalse(any((Path(self.tmp) / n).exists() for n in ("a.lock", "b.lock")))
        self.assertFalse((self.out / "WATCHDOG_RESTORED").exists())
        self.assertEqual(p.watchdog.returncode, 0)
        self.assertEqual(p.load.poll() is not None, True)
        self.assertTrue(p.fake.closed)
        rep = (self.out / "report.md").read_text()
        self.assertIn("uuid GPU-fake", rep)
        self.assertNotIn("stopped early", rep)

    def test_a_load_that_dies_stops_the_probe_and_restores_420_w(self):
        p, rc = self.run_probe(load_life=1.5)
        self.assertEqual(rc, 1)
        self.assertIn("the load exited", p.stopped)
        self.assertEqual(p.sets, [420])
        self.assertEqual(p.limit, 420)
        self.assertFalse((self.out / "PROBE_COMPLETE").exists())
        self.assertIn("stopped early", (self.out / "report.md").read_text())

    def test_a_signal_stops_the_probe_and_restores_420_w(self):
        threading.Timer(1.2, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
        p, rc = self.run_probe()
        self.assertEqual(rc, 1)
        self.assertEqual(p.stopped, "signal SIGTERM")
        self.assertEqual(p.limit, 420)
        self.assertEqual(p.sets[-1], 420)
        self.assertNotEqual(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)

    def test_a_signal_the_caller_ignores_stays_ignored(self):
        before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            threading.Timer(1.2, lambda: os.kill(os.getpid(), signal.SIGHUP)).start()
            p, rc = self.run_probe(LIMITS=(420,), ROUNDS=1)
            self.assertEqual((rc, p.stopped), (0, None))
            self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
        finally:
            signal.signal(signal.SIGHUP, before)

    def test_an_enforced_limit_that_lags_is_waited_for_and_its_time_recorded(self):
        p, rc = self.run_probe(lag=3, ROUNDS=1)
        self.assertEqual(rc, 0)
        self.assertEqual(p.sets, [280, 220, 420])
        self.assertEqual([(w, a, n) for w, a, _, n in p.settled], [(280, 1, 4), (220, 1, 4), (420, 1, 4)])
        self.assertTrue(all(t >= 3 * p.LIMIT_POLL for *_, t, _ in p.settled))
        self.assertIn("read back after", (self.out / "power.txt").read_text())
        self.assertIn("| 280 | 1 |", (self.out / "report.md").read_text())
        self.assertEqual([w["limit"] for w in p.windows], [420] * 3 + [280] * 3 + [220] * 3)
        # an enforced limit that never follows stops it after three tries; it still reads
        # 420 W, so the restore reads back at once
        self.tearDown()
        self.setUp()
        p, rc = self.run_probe(lag=10 ** 6, ROUNDS=1)
        self.assertEqual((rc, p.sets, p.markers), (1, [280, 280, 280, 420], []))
        self.assertIn("did not read back as 280 W", p.stopped)
        self.assertEqual([a for _, a, _, _ in p.settled], [None, 1])

    def test_the_watchdog_waits_for_the_enforced_limit_too(self):
        count = Path(self.tmp) / "reads"
        read = [sys.executable, "-c", "import pathlib; p = pathlib.Path(%r); n = int(p.read_text() or 0) "
                "if p.exists() else 0; p.write_text(str(n + 1)); print('420.00, 280.00' if n < 2 "
                "else '420.00, 420.00')" % str(count)]
        p, rc = self.run_probe(reads_ok=lambda w: w != 420, ROUNDS=1, LIMITS=(420, 280),
                               watch_cmds=[["true"], read, 5, 0.01])
        self.assertEqual(rc, 3)
        text = (self.out / "WATCHDOG_RESTORED").read_text()
        self.assertIn("try 1:", text)
        self.assertIn("(3 reads)", text)
        self.assertNotIn("try 2:", text)

    def test_a_limit_that_does_not_read_back_stops_it(self):
        p, rc = self.run_probe(reads_ok=lambda w: w != 220, ROUNDS=1)
        self.assertEqual(rc, 1)
        self.assertEqual(p.sets, [280, 220, 220, 220, 420])
        self.assertEqual([w["limit"] for w in p.windows], [420] * 3 + [280] * 3)
        self.assertIn("did not read back as 220 W", p.stopped)
        # NVML reads it right and nvidia-smi does not, or the other way: either stops it too
        for kw in ({"read_off": 220}, {"nvml_off": 220}):
            with self.subTest(**kw):
                self.tearDown()
                self.setUp()
                p, rc = self.run_probe(ROUNDS=1, **kw)
                self.assertEqual((rc, p.sets), (1, [280, 220, 220, 220, 420]))
                self.assertIn("did not read back as 220 W", p.stopped)

    def test_a_restore_that_does_not_read_back_marks_it_and_the_watchdog_tries(self):
        p, rc = self.run_probe(reads_ok=lambda w: w != 420, ROUNDS=1)
        self.assertEqual(rc, 3)
        self.assertEqual(p.sets, [280, 220, 420, 420, 420])
        self.assertIn("POWER_NOT_RESTORED", p.markers)
        self.assertTrue((self.out / "POWER_NOT_RESTORED").exists())
        # the probe did not say "done", so the watchdog ran its commands
        self.assertTrue((self.out / "WATCHDOG_RESTORED").exists())
        self.assertFalse((self.out / "PROBE_COMPLETE").exists())

    def test_expect_naming_the_limit_or_an_offset_writes_its_own_file(self):
        cases = {"power_limit_w=280 (want 420)": ["POWER_NOT_RESTORED"],
                 "graphics_clock_offset=0 (want 100)": ["OFFSETS_NOT_RESTORED"],
                 "graphics_clock_offset=0 (want 100); power_limit_w=280 (want 420)":
                     ["OFFSETS_NOT_RESTORED", "POWER_NOT_RESTORED"]}
        for named, want in cases.items():
            with self.subTest(named=named):
                self.tearDown()
                self.setUp()
                p, rc = self.run_probe(expect=(1, "", f"not as expected: {named}"), LIMITS=(420, 280), ROUNDS=1)
                self.assertEqual(rc, 3)
                self.assertEqual(sorted(p.markers), want)
                for m in want:
                    self.assertIn(named, (self.out / m).read_text())
        self.tearDown()
        self.setUp()
        p, rc = self.run_probe(expect=(None, "", "did not finish"), LIMITS=(420, 280), ROUNDS=1)
        self.assertEqual((rc, p.markers), (3, ["OFFSETS_NOT_RESTORED"]))

    def test_a_held_lock_or_an_existing_directory_refuses_before_anything(self):
        (Path(self.tmp) / "b.lock").write_text("pid=1\n")
        p = FakeProbe(self.out, self.tmp)
        with self.assertRaises(SystemExit) as e:
            p.main()
        self.assertIn("is held", str(e.exception))
        self.assertEqual(p.sets, [])
        self.assertFalse((Path(self.tmp) / "a.lock").exists())
        self.assertFalse(self.out.exists())
        (Path(self.tmp) / "b.lock").unlink()
        self.out.mkdir()
        with self.assertRaises(SystemExit) as e:
            FakeProbe(self.out, self.tmp).main()
        self.assertIn("exists", str(e.exception))

    def test_a_card_not_at_420_w_or_busy_is_refused(self):
        for attr, val, msg in (("limit", 450, "not 420 W"), ("processes", 1, "compute process")):
            with self.subTest(attr=attr):
                p = FakeProbe(self.out, self.tmp)
                if attr == "limit":
                    p.limit = val
                else:
                    orig = p.nvml

                    def nvml(orig=orig):
                        f = orig()
                        f.processes = lambda: 1
                        return f
                    p.nvml = nvml
                with self.assertRaises(SystemExit) as e:
                    p.main()
                self.assertIn(msg, str(e.exception))
                self.assertEqual(p.sets, [])
                self.assertFalse(any((Path(self.tmp) / n).exists() for n in ("a.lock", "b.lock")))


class TheChecks(unittest.TestCase):
    def test_a_field_value_is_read_as_its_type_says(self):
        # each integer type nvml.h lists, from a union whose other bytes are set
        raw = (0xDEADBEEF << 32) | 300000
        self.assertEqual(P.field_value(1, raw), 300000)
        self.assertEqual(P.field_value(6, raw), 300000 & 0xFFFF)
        self.assertEqual(P.field_value(3, raw), raw)
        self.assertEqual(P.field_value(2, raw), raw)
        self.assertEqual(P.field_value(5, 0xFFFFFFFF), -1)
        self.assertEqual(P.field_value(4, (1 << 64) - 2), -2)
        # a double, or a type nvml.h does not list, is refused
        for vt in (0, 7, 99):
            with self.subTest(value_type=vt), self.assertRaises(SystemExit):
                P.field_value(vt, raw)

    def test_the_set_command_is_checked_before_anything_and_is_the_runs_own(self):
        # one command string for the check, the run, the restore and the watchdog, the cache ignored
        self.assertEqual(P.SET_CMD, ("sudo", "-n", "-k", "nvidia-smi", "-i", "0", "-pl"))
        p = P.Probe(Path("/nonexistent/out"), locks=[])
        self.assertEqual(p.watchdog_cmds()[0], list(P.SET_CMD) + ["420"])
        seen = []

        class Done:
            returncode, stdout, stderr = 0, "", ""
        p.run = lambda argv, timeout=60: seen.append(list(argv)) or Done()
        p.set_limit_cmd(280)
        self.assertEqual(seen, [list(P.SET_CMD) + ["280"]])
        import tempfile
        for kw, why in (({"check_rc": 1}, "does not run without a password"), ({"check_moves": 450}, "the limit reads")):
            with self.subTest(**kw), tempfile.TemporaryDirectory() as tmp:
                fp = FakeProbe(Path(tmp) / "out", tmp, **kw)
                with self.assertRaises(SystemExit) as e:
                    fp.main()
                self.assertIn(why, str(e.exception))
                self.assertEqual((fp.checks, fp.sets), ([420], []))
                self.assertFalse(fp.out.exists())
        with tempfile.TemporaryDirectory() as tmp:
            fp = FakeProbe(Path(tmp) / "out", tmp, LIMITS=(420,), ROUNDS=1)
            self.assertEqual(fp.main(), 0)
            self.assertEqual(fp.checks, [420])


class Arithmetic(unittest.TestCase):
    def test_the_trapezoid_interpolates_its_ends(self):
        s = [(0.0, 100.0), (1.0, 200.0), (2.0, 200.0)]
        e, gap = P.trapezoid(s, 0.5, 1.5)
        self.assertAlmostEqual(e, 0.5 * (150 + 200) / 2 + 0.5 * 200)
        self.assertAlmostEqual(gap, 0.5)
        self.assertEqual(P.trapezoid(s, -0.1, 1.0), (None, None))
        self.assertEqual(P.trapezoid(s, 1.0, 2.1), (None, None))

    def test_a_window_is_kept_only_at_its_limit_busy_and_with_its_load(self):
        class Rec:
            field = [(t / 10, 300.0) for t in range(0, 40)]
            usage = [(t / 4, 300.0) for t in range(0, 16)]
        good = {"enforced": 280000, "pstate": 2, "alive": True, "util": 95, "sm": 1500, "temp": 70, "reasons": 4}
        for change, kept in (({}, True), ({"enforced": 420000}, False), ({"pstate": 8}, False),
                             ({"alive": False}, False), ({"util": 10}, False)):
            with self.subTest(change=change):
                # two of three changed: utilization is judged by its median, the rest by every sample
                Rec.state = [dict(good, t=1.0), dict(good, t=2.0, **change), dict(good, t=3.0, **change)]
                w = P.window_figures(Rec, 280, 1, 1, 1.0, True, (1.5, 0), (2.5, 300000))
                self.assertEqual(w["steady"], kept)
                self.assertAlmostEqual(w["c_f"], 100)
                self.assertAlmostEqual(w["c_u"], 100)

    def test_a_missed_slot_is_skipped(self):
        self.assertAlmostEqual(P.advance(1.0, 0.1, 1.05), 1.1)
        self.assertAlmostEqual(P.advance(1.0, 0.1, 1.55), 1.6)

    def test_a_failed_process_query_is_an_error_not_an_idle_card(self):
        class Lib:
            def __init__(self, rc, n):
                self.rc, self.n = rc, n
                self.nvmlErrorString = lambda rc: b"fake"

            def nvmlDeviceGetComputeRunningProcesses_v3(self, h, n, buf):
                n._obj.value = self.n
                return self.rc
        nv = P.Nvml.__new__(P.Nvml)
        nv.h = None
        for rc, n, want in ((0, 0, 0), (P.NVML_ERROR_INSUFFICIENT_SIZE, 2, 2)):
            nv.nv = Lib(rc, n)
            self.assertEqual(nv.processes(), want)
        nv.nv = Lib(3, 0)
        with self.assertRaises(SystemExit):
            nv.processes()


if __name__ == "__main__":
    unittest.main()
