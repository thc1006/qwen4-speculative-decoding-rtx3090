"""Phase K's harness (bench/K_HARNESS.md): bench/gpu_state.sh --limit, bench/k_power.py,
bench/k_marks.py, bench/k_sampler.py, bench/k_plan.py, bench/k_control.py, bench/retest_runner.py
under BENCH_K_LIMIT, bench/d_argv_check.py --k1, analysis/k_report.py's windows and retries,
and bench/run_d.sh with D_RUN=k1 and D_PILOT=load-k1.

Nothing here touches the card, NVML, sudo or nvidia-smi: tests/fake_k_card.py is the card
(bench/k_nvml.py's interface over files in a state directory), and the fake `sudo` and
`nvidia-smi` below read and write the same files, with an enforced limit that can lag a
change by some reads or never follow it, and each reading that can read 5 W off alone.
tests/fake_g_server.py stands in for llama-server. Tests over limits or arms loop over all
five or all four.
"""
from __future__ import annotations

import contextlib
import ctypes
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_g as TG
import tests.test_phase_h as TH
import tests.test_phase_m as TM
import tests.test_prefill_replay as TR
from tests.descent import Adopted, adopted_ancestor, holds_mark, signal_descendant, stat

ROOT = Path(__file__).resolve().parents[1]
PY = TG.PY
FAKE = ROOT / "tests" / "fake_k_card.py"
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tests"))
import d_report as D  # noqa: E402
import fake_k_card as FC  # noqa: E402
import k2_predictions as K2  # noqa: E402
import k_control as KC  # noqa: E402
import k_marks as KM  # noqa: E402
import own_signal as OWNS  # noqa: E402
import k_nvml as KN  # noqa: E402
import k_plan as KP  # noqa: E402
import k_power as KPW  # noqa: E402
import k_report as KR  # noqa: E402
import k_sampler as KS  # noqa: E402

ARMS = list(K2.ARMS)
LIMITS = list(K2.LIMITS)
CAPPED = list(K2.CAPPED)
BASE = K2.BASE
ZG = "2120,9751"


def gate(lim: int, zg: str = ZG) -> str:
    return f"bash bench/gpu_state.sh --expect-zeroed {zg} --limit {lim}"


# ---- the fake sudo and nvidia-smi ---------------------------------------------------
# sudo: `-n -k nvidia-smi -i 0 -pl W`, the one command string of the preflight, every set and
# every restore, sets the fake card's limit (`sudo_fails`: no password; `pl_fails`: it exits 1);
# any other `-n -k nvidia-smi ...` runs the fake nvidia-smi. Each set is appended to order.log,
# as each offsets' assignment is, so a test reads their order.
K_SUDO = TR.SUDO_STUB.replace('''case "$1" in
  true) exit 0 ;;
''', '''case "$1" in
  true) exit 0 ;;
  -k) shift; [ "$1" = nvidia-smi ] || exit 1
      [ -e "@STATE@/sudo_fails" ] && { echo "sudo: a password is required" >&2; exit 1; }
      echo "-k $*" >> "@STATE@/sudo_k.log"; shift
      case "$*" in
        *-pl\\ *) [ -e "@STATE@/pl_fails" ] && exit 1
                # a set of 420 W that hangs, once
                [ "${@: -1}" = 420 ] && [ -e "@STATE@/pl_hang_420_once" ] && { rm -f "@STATE@/pl_hang_420_once"; sleep 60; }
                echo "pl ${@: -1}" >> "@STATE@/order.log"
                exec "@PY@" "@FAKECARD@" set "${@: -1}" ;;
      esac
      exec "@BIN@/nvidia-smi" "$@" ;;
''', 1)
assert K_SUDO.count("@FAKECARD@") == 1 and K_SUDO.count("sudo_fails") == 1 and K_SUDO.count("pl_fails") == 1
K_NVS = TR.NVS_STUB.replace('''        echo "$kind $2" >> "$S/nvs_assign.log"
''', '''        echo "$kind $2" >> "$S/nvs_assign.log"
        echo "$kind $2" >> "$S/order.log"
        # the offsets' restore that hangs
        [ "$kind" = restore ] && [ -e "$S/nvs_restore_hangs" ] && { touch "$S/nvs_restore_hanging"; sleep 60; }
''', 1)
assert K_NVS != TR.NVS_STUB
K_NVSMI = r'''#!/bin/bash
S="@STATE@"
# the two limits side by side are read together, under the fake card's lock
case "$*" in
  *enforced.power.limit*) read -r pl e0 <<< "$("@PY@" "@FAKECARD@" limits)" ;;
  *) pl=$(cat "$S/power_limit" 2>/dev/null || echo 420.00) ;;
esac
[ -e "$S/pl_off_${pl%.*}" ] && pl="$(( ${pl%.*} + 5 )).00"
epl() { local e=$e0; [ -e "$S/smi_off_${e%.*}" ] && e="$(( ${e%.*} + 5 )).00"; echo "$e"; }
echo "$*" >> "$S/nvsmi.log"
case "$*" in
  *-l\ *|*-l) echo "timestamp, index, memory.used [MiB], utilization.gpu [%], clocks.current.graphics [MHz], clocks.current.sm [MHz], power.draw [W], temperature.gpu, pstate, clocks_event_reasons.active"
       while :; do echo "$(date '+%Y/%m/%d %T.000'), 0, 17 MiB, 0 %, 210 MHz, 210 MHz, 30.00 W, 41, P8, 0x1"; sleep 1; done ;;
  *query-compute-apps*) exit 0 ;;
  *clocks.max.graphics,clocks.max.memory*)
       if [ "$(cat "$S/offsets" 2>/dev/null)" = "0 0" ]; then m=$(cat "$S/zeroed_max" 2>/dev/null || echo "2120, 9751")
       else m="2220, 10151"; fi
       case "$*" in *enforced.power.limit*) echo "$m, $pl, $(epl)" ;; *power.limit*) echo "$m, $pl" ;; *) echo "$m" ;; esac ;;
  *query-gpu=power.limit,enforced.power.limit*) echo "$pl, $(epl)" ;;
  *query-gpu=power.limit*) echo "$pl" ;;
  *) exit 1 ;;
esac
'''


def write_stubs(bindir: Path, state: Path, fakecard: Path, repo: Path) -> None:
    for name, text in (("sudo", K_SUDO), ("nvidia-settings", K_NVS), ("nvidia-smi", K_NVSMI)):
        (bindir / name).write_text(text.replace("@STATE@", str(state)).replace("@BIN@", str(bindir))
                                   .replace("@REPO@", str(repo)).replace("@PY@", PY)
                                   .replace("@FAKECARD@", str(fakecard)))
        (bindir / name).chmod(0o755)


def add_to_phase_k(reg: str, text: str) -> str:
    """The registration with `text` at the end of Phase K's section, before the next section's heading."""
    m = re.search(r"^## Phase K:.*?(?=^## |\Z)", reg, re.M | re.S)
    head, tail = reg[:m.end()], reg[m.end():]
    return head.rstrip("\n") + "\n" + text + ("\n" + tail if tail else "\n")



def tearDownModule():
    # the kits here are other modules': their scratch directories go when this module ends too, or a
    # run of this module alone leaves them
    for mod in (TG, TH, TM, TR):
        with contextlib.suppress(AttributeError):
            mod.tearDownModule()


class Card:
    """A scratch directory with the fake card's state and the stubs on PATH."""

    def __init__(self):
        self.t = TG.scratch()
        self.state = self.t / "state"
        self.state.mkdir()
        self.bin = self.t / "bin"
        self.bin.mkdir()
        write_stubs(self.bin, self.state, FAKE, self.t)

    def env(self, **kw) -> dict:
        e = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.t), "FAKE_CARD_STATE": str(self.state),
             "PYTHONDONTWRITEBYTECODE": "1", **kw}
        return {k: v for k, v in e.items() if v is not None}

    def put(self, **files) -> None:
        for k, v in files.items():
            (self.state / k).write_text(f"{v}\n")

    def get(self, name: str) -> str:
        f = self.state / name
        return f.read_text().strip() if f.exists() else ""

    @contextlib.contextmanager
    def active(self):
        with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(self.state)}):
            yield FC.Card()


# ---- the fake card under readers in other processes ---------------------------------------
class TheFakeCardsFilesUnderConcurrentReaders(unittest.TestCase):
    """The sampler, bench/k_power.py and the fake nvidia-smi read and write the card's files at once. A
    reader that comes while one is written reads a whole value, and the enforced limit's
    read-modify-write runs one process at a time. The whole suite run in two worktrees at once failed in
    both on a limit that never follows reading back as followed: an empty `enforced` file, caught in the
    middle of an in-place write, is read as its default, the limit just set, and the read writes that
    back. The write in progress is stood in for by opening the file for writing and holding it there."""

    def mid_write(self, then):
        """Each write of a card file opened (emptied, as an in-place write leaves it) and held while
        `then` runs, once."""
        real, done = Path.write_text, []

        def write_text(path, data, *a, **kw):
            with open(path, "w"):
                if not done:
                    done.append(then())
            return real(path, data, *a, **kw)
        return mock.patch.object(Path, "write_text", write_text), done

    def test_a_read_in_the_middle_of_a_write_reads_a_whole_value(self):
        c = Card()
        c.put(power_limit="350.00", enforced="420.00", lag_left=0, never_350="")
        patch, seen = self.mid_write(lambda: (c.state / "enforced").read_text())
        with c.active(), patch:
            got = FC.enforced_w()
        self.assertEqual((got, seen), (420.0, ["420.00\n"]))
        self.assertEqual(c.get("enforced"), "420.00")

    def test_the_two_limits_are_read_under_one_hold_of_the_lock(self):
        # the fake nvidia-smi prints power.limit and enforced.power.limit side by side: another process
        # asks for the lock, without waiting, as the limit set is read, and is refused
        probe = ("import fcntl, sys\nf = open(sys.argv[1], 'a')\n"
                 "try:\n    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\nexcept BlockingIOError:\n    sys.exit(3)\n")
        c = Card()
        c.put(power_limit="350.00", enforced="420.00", lag_left=0)
        real, rc = FC._get, []

        def get(name, default):
            if name == "power_limit" and not rc:
                rc.append(subprocess.run([PY, "-c", probe, str(c.state / ".lock")], timeout=60).returncode)
            return real(name, default)
        with c.active(), mock.patch.object(FC, "_get", get):
            got = FC.limits()
        self.assertEqual(rc, [3], "another process took the card's lock as the limit set was read")
        self.assertEqual(got, "350.00 350.00")
        # and the fake nvidia-smi prints that one reading
        p = subprocess.run(["bash", str(c.bin / "nvidia-smi"), "--query-gpu=power.limit,enforced.power.limit",
                            "--format=csv,noheader,nounits"], env=c.env(), capture_output=True, text=True, timeout=60)
        self.assertEqual(p.stdout, "350.00, 350.00\n", p.stderr)

    def test_another_thread_waits_for_the_lock_one_thread_holds(self):
        c = Card()
        held, release, got = threading.Event(), threading.Event(), []

        def holder():
            with FC._locked():
                held.set()
                release.wait(60)

        def other():
            # asks for the lock without waiting: refused while the first thread holds it, entered at once
            # if a hold of another thread's were taken for its own
            try:
                with FC._locked():
                    got.append("entered")
            except BlockingIOError:
                got.append("refused")
        real = fcntl.flock
        no_wait = types.SimpleNamespace(**{k: getattr(fcntl, k) for k in dir(fcntl) if k.isupper()},
                                        flock=lambda f, op: real(f, op | fcntl.LOCK_NB if op & fcntl.LOCK_EX else op))
        with c.active():
            a = threading.Thread(target=holder)
            a.start()
            try:
                self.assertTrue(held.wait(60))
                with mock.patch.object(FC, "fcntl", no_wait):
                    b = threading.Thread(target=other)
                    b.start()
                    b.join(60)
            finally:
                release.set()
                a.join(60)
        self.assertEqual(got, ["refused"], "a second thread took the card's lock while the first held it")

    def test_a_read_modify_write_holds_the_cards_lock(self):
        # another process, asking for the lock without waiting, while the read or the set writes
        probe = ("import fcntl, sys\nf = open(sys.argv[1], 'a')\n"
                 "try:\n    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\nexcept BlockingIOError:\n    sys.exit(3)\n")
        for step in ("enforced_w", "set_limit"):
            with self.subTest(step=step):
                c = Card()
                c.put(power_limit="350.00", enforced="420.00", lag_left=2, lag=2)
                patch, rc = self.mid_write(
                    lambda: subprocess.run([PY, "-c", probe, str(c.state / ".lock")], timeout=60).returncode)
                with c.active(), patch:
                    FC.enforced_w() if step == "enforced_w" else FC.set_limit(300)
                self.assertEqual(rc, [3], "another process took the card's lock in the middle of a write")


# ---- bench/gpu_state.sh --limit --------------------------------------------------------
class TheGpuState(unittest.TestCase):
    """Item 5: the limit expected, default 420 W, the enforced limit read beside power.limit and
    named when it differs; without --limit, what every earlier phase's check read and expected."""

    def state(self, c: Card, *args) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(ROOT / "bench" / "gpu_state.sh"), *args], env=c.env(),
                              capture_output=True, text=True, timeout=60)

    def test_every_limit_read_both_ways(self):
        c = Card()
        c.put(offsets="0 0")
        for lim in LIMITS:
            with self.subTest(lim=lim):
                c.put(power_limit=f"{lim}.00", enforced=f"{lim}.00", lag_left=0)
                p = self.state(c, "--expect-zeroed", ZG, "--limit", str(lim))
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertIn(f"power_limit_w={lim}.00\nenforced_power_limit_w={lim}.00\n", p.stdout)
                # another limit expected than the card's names both readings
                other = 420 if lim != 420 else 220
                p = self.state(c, "--expect-zeroed", ZG, "--limit", str(other))
                self.assertEqual(p.returncode, 1)
                self.assertIn(f"power_limit_w={lim} (want {other}); enforced_power_limit_w={lim} (want {other})",
                              p.stderr)
        c.put(offsets="100 800", power_limit="420.00", enforced="420.00")
        p = self.state(c, "--expect", "--limit", "420")
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_an_enforced_limit_that_lags_is_named_alone(self):
        c = Card()
        c.put(offsets="0 0")
        for lim in CAPPED:
            with self.subTest(lim=lim):
                c.put(power_limit=f"{lim}.00", enforced="420.00", lag_left=50)
                p = self.state(c, "--expect-zeroed", ZG, "--limit", str(lim))
                self.assertEqual(p.returncode, 1)
                self.assertIn(f"not as expected: enforced_power_limit_w=420 (want {lim})", p.stderr)
                self.assertNotIn("power_limit_w=", p.stderr.replace("enforced_power_limit_w", ""))
                # and power.limit alone, off by 5 W
                c.put(enforced=f"{lim}.00", lag_left=0)
                (c.state / f"pl_off_{lim}").write_text("")
                p = self.state(c, "--expect-zeroed", ZG, "--limit", str(lim))
                (c.state / f"pl_off_{lim}").unlink()
                self.assertEqual(p.returncode, 1)
                self.assertIn(f"not as expected: power_limit_w={lim + 5} (want {lim})", p.stderr)

    def test_without_the_limit_the_check_is_every_earlier_phases(self):
        c = Card()
        # the enforced limit lags and nothing reads it: the six lines, and 420 by power.limit alone
        c.put(power_limit="420.00", enforced="280.00", lag_left=50)
        p = self.state(c, "--expect")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([x.split("=")[0] for x in p.stdout.splitlines()],
                         ["graphics_clock_offset", "memory_transfer_rate_offset", "fan_control_state",
                          "clocks_max_graphics_mhz", "clocks_max_memory_mhz", "power_limit_w"])
        self.assertNotIn("enforced", (c.state / "nvsmi.log").read_text())
        c.put(power_limit="350.00")
        p = self.state(c, "--expect")
        self.assertIn("not as expected: power_limit_w=350 (want 420)", p.stderr)
        # --limit 420 reads the lagging enforced value
        c.put(power_limit="420.00")
        p = self.state(c, "--expect", "--limit", "420")
        self.assertEqual(p.returncode, 1)
        self.assertIn("enforced_power_limit_w=280 (want 420)", p.stderr)

    def test_a_limit_that_is_not_a_number_or_trailing_words_are_refused(self):
        c = Card()
        for args in (["--limit"], ["--limit", "x"], ["--expect", "--limit", "0"], ["--expect", "--limit", "420", "x"],
                     ["--expect", "x"], ["--expect-zeroed", ZG, "--limit"]):
            with self.subTest(args=args):
                self.assertEqual(self.state(c, *args).returncode, 2)


# ---- bench/k_power.py ------------------------------------------------------------------
class FakeRun:
    """subprocess.run for bench/k_power.py, over a Card's state: the set and nvidia-smi's read."""

    def __init__(self, c: Card, rc: int = 0):
        self.c, self.rc, self.calls = c, rc, []

    def __call__(self, argv, **kw):
        self.calls.append(list(argv))
        with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(self.c.state)}):
            if argv[:len(KPW.SET)] == list(KPW.SET) and len(argv) == len(KPW.SET) + 1:
                FC.set_limit(int(argv[-1]))
                return subprocess.CompletedProcess(argv, self.rc, "", "")
            if argv == list(KPW.READ):
                p = subprocess.run(["bash", str(self.c.bin / "nvidia-smi"), *argv[1:]], env=self.c.env(),
                                   capture_output=True, text=True, timeout=30)
                return subprocess.CompletedProcess(argv, p.returncode, p.stdout, p.stderr)
        raise AssertionError(f"unexpected command {argv}")


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class ThePower(unittest.TestCase):
    """Items 3 and 7: the set, the wait for all three readings, and the sudo check."""

    def wait(self, c: Card, w: int, rc: int = 0, card="fake"):
        clk = Clock()
        log: list[str] = []
        with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(c.state)}):
            res = KPW.set_and_wait(w, FC.Card() if card == "fake" else card, "t", log, run=FakeRun(c, rc),
                                   clock=clk, sleep=clk.sleep)
        return res, log

    def test_an_enforced_limit_that_lags_is_waited_for_at_every_limit(self):
        for lim in CAPPED + [420]:
            with self.subTest(lim=lim):
                c = Card()
                c.put(power_limit="300.00", enforced="300.00", lag=3)
                res, log = self.wait(c, lim)
                self.assertTrue(res["ok"], log)
                # each poll reads the enforced limit twice (nvidia-smi and NVML): two polls lag
                self.assertEqual((res["tries"], res["reads"]), (1, 3), log)
                self.assertAlmostEqual(res["seconds"], 2 * KPW.LIMIT_POLL_S)
                self.assertEqual(res["t_set"], 1000.0)
                self.assertEqual(len(log), 1)
                self.assertIn(f"\tset {lim} W\ttry 1\trc 0\tpower.limit, enforced.power.limit {lim}.00, {lim}.00\t"
                              f"NVML enforced {lim * 1000} mW\tread back after", log[0])

    def test_one_that_never_follows_fails_after_three_tries_of_the_wait(self):
        for lim in CAPPED:
            with self.subTest(lim=lim):
                c = Card()
                c.put(power_limit="420.00", enforced="420.00")
                (c.state / f"never_{lim}").write_text("")
                res, log = self.wait(c, lim)
                self.assertFalse(res["ok"])
                self.assertEqual(len(log), KPW.TRIES)
                self.assertTrue(all("not read back after" in x for x in log), log)
                polls = int(KPW.LIMIT_WAIT_S / KPW.LIMIT_POLL_S) + 1
                self.assertTrue(all(f"({polls} reads)" in x for x in log), log)

    def test_each_reading_alone_off_is_not_read_back(self):
        for lim in CAPPED:
            for flag in ("pl_off", "smi_off", "nvml_off"):
                with self.subTest(lim=lim, flag=flag):
                    c = Card()
                    (c.state / f"{flag}_{lim}").write_text("")
                    res, log = self.wait(c, lim)
                    self.assertFalse(res["ok"], log)
                    with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(c.state)}):
                        r = KPW.reads(lim, FC.Card(), FakeRun(c))
                    self.assertFalse(r["ok"])

    def test_nvml_unreadable_or_a_failed_set_is_not_read_back(self):
        c = Card()
        c.put(nvml_fail_enforced="")
        res, log = self.wait(c, 350)
        self.assertFalse(res["ok"])
        self.assertIn("NVML enforced unreadable (NvmlError", log[0])
        res, log = self.wait(Card(), 350, card=None)
        self.assertFalse(res["ok"])
        self.assertIn("NVML enforced unreadable (NVML not initialised)", log[0])
        res, log = self.wait(Card(), 350, rc=1)
        self.assertFalse(res["ok"])
        self.assertIn("\trc 1\t", log[0])

    def test_the_sudo_check_is_the_sets_own_command_at_420_w_without_the_cache(self):
        calls = []
        for rc, ok in ((0, True), (1, False)):
            with self.subTest(rc=rc):
                def run(argv, **kw):
                    calls.append(list(argv))
                    return subprocess.CompletedProcess(argv, rc, "", "")
                self.assertEqual(KPW.sudo_check(run) is None, ok)
        want = ["sudo", "-n", "-k", "nvidia-smi", "-i", "0", "-pl", "420"]
        self.assertEqual(calls, [want, want])
        self.assertEqual(list(KPW.SET) + ["420"], want)
        # the sampler's restore runs the same command string, the probe's
        self.assertIs(KS.k_power.SET, KPW.SET)
        self.assertEqual(KPW.SET, KPW.PROBE.SET_CMD)

    def test_the_preflight_sets_420_w_only_where_all_three_read_it(self):
        c = Card()
        with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(c.state)}):
            run = FakeRun(c)
            self.assertEqual(KPW.preflight(FC.Card(), run), [])
            self.assertEqual([x for x in run.calls if x[0] == "sudo"], [list(KPW.SET) + ["420"]])
            for flag in ("pl_off_420", "smi_off_420", "nvml_off_420"):
                with self.subTest(flag=flag):
                    c.put(**{flag: ""})
                    run = FakeRun(c)
                    self.assertTrue(any("not 420 W in all three" in x for x in KPW.preflight(FC.Card(), run)))
                    self.assertEqual([x for x in run.calls if x[0] == "sudo"], [])
                    (c.state / flag).unlink()
            self.assertTrue(any("may not run under sudo" in x for x in KPW.preflight(FC.Card(), FakeRun(c, rc=1))))
            card = FC.Card()
            card.limits_mw = lambda: (420000, 250000, 450000)
            self.assertTrue(any("do not hold 220 to 420 W" in x for x in KPW.preflight(card, FakeRun(c))))

    def test_the_set_is_refused_while_a_server_of_the_run_lives(self):
        c = Card()
        run = c.t / "run"
        run.mkdir()
        for alive, restore, refused in (([(7, "S")], False, True), ([(7, "R")], True, True), ([(7, "T")], True, False),
                                        ([(7, "T")], False, True), ([], False, False)):
            with self.subTest(alive=alive, restore=restore):
                setter = mock.Mock(return_value={"ok": True, "tries": 1, "seconds": 0.1, "reads": 1, "t_set": 5.0})
                with mock.patch.object(KPW, "run_servers", return_value=alive), \
                        mock.patch.object(KPW, "restorable", side_effect=lambda r, a, *x, **y: a), \
                        mock.patch.object(KPW, "set_and_wait", setter), \
                        mock.patch.object(KPW.k_nvml, "open_card", return_value=(None, "fake")), \
                        contextlib.redirect_stdout(open(os.devnull, "w")), \
                        contextlib.redirect_stderr(open(os.devnull, "w")):
                    rc = KPW.main(["set", "350", "--run", str(run), "--label", "x", *(["--restore"] if restore else [])])
                self.assertEqual((rc, setter.called), (2, False) if refused else (0, True))
        self.assertIn("refused: a server of this run is alive", (run / "power.txt").read_text())

    def test_this_runs_servers_are_the_runners_records_that_still_run(self):
        # what the runner recorded as it started each (BENCH_OWNED), with the state read with the pid pinned;
        # one that ended and one whose recorded inode is not its own are not this run's (a decoy the runner did not
        # record, of the same name and BENCH_OUT, is tests/test_bench_descent.py's)
        t = TG.scratch()
        owned = t / "servers"
        procs = [subprocess.Popen(["sleep", "300"], start_new_session=True) for _ in range(4)]
        fds = [os.pidfd_open(x.pid) for x in procs]
        try:
            live, stopped, ended, stale = procs
            for x in (live, stopped, ended):
                OWNS.record(owned, "server", x.pid)
            with open(owned, "a") as f:
                f.write(f"{stale.pid} {os.fstat(fds[3]).st_ino + 1} server\n")
            signal.pidfd_send_signal(fds[1], signal.SIGSTOP)
            signal.pidfd_send_signal(fds[2], signal.SIGKILL)
            ended.wait(10)
            TG.wait_until(lambda: open(f"/proc/{stopped.pid}/stat").read().split(") ")[1][0] == "T", 10)
            self.assertEqual(sorted(KPW.run_servers(t / "run", owned=str(owned))), sorted([(live.pid, "S"), (stopped.pid, "T")]))
            with mock.patch.dict(os.environ, {"BENCH_OWNED": str(owned)}):
                self.assertEqual(len(KPW.run_servers(t / "run")), 2)
            with mock.patch.dict(os.environ, {"BENCH_OWNED": ""}):
                self.assertEqual(KPW.run_servers(t / "run"), [])
        finally:
            for x, fd in zip(procs, fds):
                with contextlib.suppress(ProcessLookupError):
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                os.close(fd)
                x.wait(10)

    def test_a_read_that_could_not_be_made_exits_3(self):
        c = Card()
        run = c.t / "run"
        run.mkdir()
        for flags, rc in (({}, 0), ({"power_limit": "350.00", "enforced": "350.00"}, 1), ({"nvml_fail_enforced": ""}, 3)):
            with self.subTest(flags=flags):
                c.put(power_limit="420.00", enforced="420.00")
                for f in ("nvml_fail_enforced",):
                    (c.state / f).unlink(missing_ok=True)
                c.put(**flags)
                p = subprocess.run([PY, str(FAKE), "power", "read", "420", "--run", str(run), "--label", "x"],
                                   env=c.env(), capture_output=True, text=True, timeout=60)
                self.assertEqual(p.returncode, rc, p.stdout + p.stderr)

    def test_p8_is_waited_for(self):
        c = Card()
        clk = Clock()
        log: list[str] = []
        with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(c.state)}):
            c.put(pstate=2)
            self.assertFalse(KPW.wait_p8(FC.Card(), "f", log, clock=clk, sleep=clk.sleep, wait_s=5))
            c.put(pstate=8)
            self.assertTrue(KPW.wait_p8(FC.Card(), "f", log, clock=clk, sleep=clk.sleep, wait_s=5))
        self.assertIn("P2 after 5.00 s", log[0])
        self.assertIn("at P8", log[1])


# ---- bench/k_nvml.py --------------------------------------------------------------------
class FieldLib:
    """A fake libnvidia-ml: init, the handle and nvmlDeviceGetFieldValues with a valueType."""

    def __init__(self, value_type: int, raw: int):
        self.value_type, self.raw = value_type, raw
        self.nvmlErrorString = lambda rc: b"fake"

    def nvmlInit_v2(self):
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, i, h):
        return 0

    def nvmlDeviceGetFieldValues(self, h, n, fv):
        v = fv._obj
        v.valueType, v.nvmlReturn, v.value, v.timestamp = self.value_type, 0, self.raw, 123
        return 0


class TheField(unittest.TestCase):
    def test_a_field_value_of_each_integer_type_and_one_refused(self):
        raw = (0xDEADBEEF << 32) | 300000
        for vt, want in ((1, 300000), (2, raw), (3, raw), (4, raw - (1 << 64)), (5, 300000), (6, 300000 & 0xFFFF)):
            with self.subTest(vt=vt):
                self.assertEqual(KN.Card(FieldLib(vt, raw)).field(), (want, 123))
        for vt in (0, 7, 99):
            with self.subTest(vt=vt):
                try:
                    KN.Card(FieldLib(vt, raw)).field()
                    got = None
                except BaseException as e:  # noqa: BLE001 - an exit is not the error asked for
                    got = e
                self.assertIsInstance(got, KN.NvmlError)

    def test_an_nvml_error_is_an_exception_not_an_exit(self):
        lib = FieldLib(1, 1)
        lib.nvmlInit_v2 = lambda: 9
        try:
            KN.Card(lib)
            got = None
        except BaseException as e:  # noqa: BLE001
            got = e
        self.assertIsInstance(got, KN.NvmlError)


# ---- bench/k_marks.py ---------------------------------------------------------------------
class TheMarks(unittest.TestCase):
    def test_a_mark_with_no_sampler_reading_is_not_confirmed_at_once(self):
        d = TG.scratch()
        os.mkfifo(d / KM.FIFO)
        t0 = time.monotonic()
        r = KM.send(d, "x__start", wait_s=5)
        self.assertFalse(r["confirmed"])
        self.assertIn("the sampler is not reading its FIFO (ENXIO)", r["why"])
        self.assertLess(time.monotonic() - t0, 2)

    def test_a_label_is_used_once_and_must_be_a_name(self):
        d = TG.scratch()
        os.mkfifo(d / KM.FIFO)
        # a reader that holds the FIFO and never confirms
        fd = os.open(d / KM.FIFO, os.O_RDWR | os.O_NONBLOCK)
        try:
            r = KM.send(d, "a__start", wait_s=0.2)
            self.assertEqual(r["why"], "not confirmed within 0.2 s")
            self.assertIn("was requested before", KM.send(d, "a__start", wait_s=0.2)["why"])
            for bad in ("a/b", "..", "", "a b"):
                self.assertIn("is not a name", KM.send(d, bad)["why"])
        finally:
            os.close(fd)


# ---- bench/k_sampler.py --------------------------------------------------------------------
def lines(p: Path) -> list[list[str]]:
    return [x.split(",") for x in p.read_text().splitlines()[1:]] if p.exists() else []


class TheSampler(unittest.TestCase):
    """Item 6: field 186 on a monotonic schedule with its change marked, the 1 s record, the marks,
    the driver's death and the restore, an NVML error, SIGTERM."""

    def run_sampler(self, c: Card, seconds: float, driver: int | None = None, marks=(), **kw):
        run = c.t / "run"
        run.mkdir(exist_ok=True)
        with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(c.state)}):
            s = KS.Sampler(run, driver or os.getpid(), FC.Card(), **kw)
            got = {}

            def loop():
                got["rc"] = s.loop()
            th = threading.Thread(target=loop)
            th.start()
            time.sleep(0.3)
            for m in marks:
                got[m] = KM.send(run / "sampler", m, wait_s=3)
            time.sleep(seconds)
            s.stopping = True
            th.join(30)
            s.close()
        return s, run / "sampler", got

    def test_field_186_every_tenth_of_a_second_its_changes_the_state_and_the_marks(self):
        c = Card()
        s, d, got = self.run_sampler(c, 1.6, marks=("w__start", "w__end"))
        self.assertEqual(got["rc"], 0)
        f = lines(d / "field186.csv")
        mid = [(float(x[0]) + float(x[1])) / 2 for x in f if not x[5]]
        steps = sorted(b - a for a, b in zip(mid, mid[1:]))
        self.assertGreater(len(mid), 12)
        self.assertAlmostEqual(steps[len(steps) // 2], K2.FIELD_S, delta=0.02)
        self.assertTrue(all(float(x[0]) <= float(x[1]) and x[3].isdigit() for x in f))
        self.assertGreaterEqual(sum(x[4] == "1" for x in f), 2)
        # the value changes every 0.5 s: a change marked exactly where the value differs from the read before
        vals = [x[2] for x in f]
        self.assertEqual([x[4] for x in f[1:]], ["1" if a != b else "0" for a, b in zip(vals, vals[1:])])
        st = lines(d / "state.csv")
        self.assertGreaterEqual(len(st), 2)
        self.assertTrue(all(len(x) == 11 and all(v != "" for v in x) for x in st), st)
        self.assertEqual([x[2] for x in st], ["420000"] * len(st))
        mk = lines(d / "marks.csv")
        self.assertEqual([x[0] for x in mk], ["w__start", "w__end"])
        for x, m in zip(mk, ("w__start", "w__end")):
            self.assertLess(float(x[1]), float(x[2]))
            self.assertTrue(got[m]["confirmed"])
            self.assertEqual((round(got[m]["t_before"], 6), got[m]["energy_mj"]), (float(x[1]), int(x[3])))
            # beside a field-186 sample taken for it
            self.assertEqual(sum(1 for y in f if y[5] == m), 1)
        self.assertGreater(int(mk[1][3]), int(mk[0][3]))

    def test_an_nvml_error_is_recorded_and_sampling_goes_on(self):
        c = Card()
        c.put(nvml_fail_field="")
        _, d, _ = self.run_sampler(c, 1.2)
        self.assertEqual(lines(d / "field186.csv"), [])
        self.assertIn("field 186\tNvmlError", (d / "errors.txt").read_text())
        self.assertGreaterEqual(len(lines(d / "state.csv")), 1)
        c = Card()
        c.put(field_type=0)
        _, d, _ = self.run_sampler(c, 0.6)
        self.assertEqual(lines(d / "field186.csv"), [])
        self.assertIn("valueType 0", (d / "errors.txt").read_text())
        c = Card()
        c.put(nvml_fail_energy="")
        _, d, got = self.run_sampler(c, 0.3, marks=("e__start",))
        self.assertFalse(got["e__start"]["confirmed"])
        self.assertIn("could not read the counter", got["e__start"]["why"])

    def gone_driver(self) -> int:
        p = subprocess.Popen([PY, "-c", "pass"])
        p.wait()
        return p.pid

    def test_a_driver_gone_has_420_w_set_and_waited_for_and_the_offsets_command_written(self):
        for lim in CAPPED:
            with self.subTest(lim=lim):
                c = Card()
                c.put(power_limit=f"{lim}.00", enforced=f"{lim}.00", lag=2)
                run = FakeRun(c)
                s, d, got = self.run_sampler(c, 3.0, driver=self.gone_driver(), run=run,
                                             power_kw={"wait_s": 2, "poll_s": 0.01})
                self.assertEqual(got["rc"], 0)
                self.assertTrue(s.restored)
                self.assertEqual((c.get("power_limit"), c.get("enforced")), ("420.00", "420.00"))
                text = (d.parent / "SAMPLER_RESTORED").read_text()
                self.assertIn(KS.OFFSETS_BY_HAND, text)
                self.assertIn("nvidia-settings -c :0 -a '[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels=100'", text)
                self.assertIn("\tset 420 W\ttry 1\t", (d.parent / "power.txt").read_text())
                self.assertFalse((d.parent / "POWER_NOT_RESTORED").exists())
                self.assertEqual([x for x in run.calls if x[0] == "sudo"], [list(KPW.SET) + ["420"]])

    def test_an_nvml_error_in_the_restore_does_not_stop_it(self):
        c = Card()
        c.put(power_limit="250.00", enforced="250.00")
        run = FakeRun(c)
        # NVML answers while the sampler samples, and fails from the restore's first step on
        def failing(*a, **kw):
            c.put(nvml_fail="")
            return []
        with mock.patch.object(KS.k_power, "run_servers", failing):
            s, d, got = self.run_sampler(c, 2.5, driver=self.gone_driver(), run=run,
                                         power_kw={"wait_s": 0.2, "poll_s": 0.01})
        self.assertEqual(got.get("rc"), 3)
        self.assertEqual(c.get("power_limit"), "420.00")
        self.assertEqual(sum(1 for x in run.calls if x[0] == "sudo"), KPW.TRIES)
        text = (d.parent / "POWER_NOT_RESTORED").read_text()
        self.assertIn("NVML enforced unreadable", text)
        self.assertIn(KS.LIMIT_BY_HAND, text)
        self.assertIn(KS.OFFSETS_BY_HAND, text)

    def test_sigkill_of_the_driver_and_sigterm_end_to_end(self):
        c = Card()
        c.put(power_limit="280.00", enforced="280.00", lag=1)
        for sig in (signal.SIGKILL, signal.SIGTERM):
            with self.subTest(sig=sig):
                run = c.t / f"run_{sig.name}"
                run.mkdir()
                drv = subprocess.Popen([PY, "-c", "import time; time.sleep(60)"])
                smp = subprocess.Popen([PY, str(FAKE), "sampler", "--run", str(run), "--driver", str(drv.pid)],
                                       env=c.env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                       start_new_session=True)
                try:
                    self.assertTrue(TG.wait_until(lambda: len(lines(run / "sampler" / "state.csv")) >= 1, 20))
                    (drv if sig == signal.SIGKILL else smp).send_signal(sig)
                    rc = smp.wait(60)
                finally:
                    for p in (drv, smp):
                        with contextlib.suppress(ProcessLookupError):
                            p.kill()
                        p.wait()
                if sig == signal.SIGKILL:
                    self.assertEqual(rc, 0, smp.stderr.read())
                    self.assertEqual((c.get("power_limit"), c.get("enforced")), ("420.00", "420.00"))
                    self.assertIn(KS.OFFSETS_BY_HAND, (run / "SAMPLER_RESTORED").read_text())
                    c.put(power_limit="280.00", enforced="280.00")
                    (run / "SAMPLER_RESTORED").unlink()
                else:
                    self.assertEqual(rc, 0, smp.stderr.read())
                    self.assertEqual(c.get("power_limit"), "280.00")
                    self.assertFalse((run / "SAMPLER_RESTORED").exists())
                    self.assertFalse((run / "POWER_NOT_RESTORED").exists())


# ---- analysis/k_report.py: the windows ------------------------------------------------------
def synthetic(limit: int = 350, label: str = "b02", arm: str = BASE, t0: float = 100.0, n: int = 4) -> tuple:
    """(the runner's record of a window, the sampler's record) for a clean arm-run of n requests."""
    reqs = [{"tag": f"he{i}_x", "attempt": 1, "instance": 1, "t_send": t0 + 10 + 2 * i, "t_recv": t0 + 11 + 2 * i,
             "answered": True} for i in range(n)]
    end_t = t0 + 10 + 2 * n
    kside = {"arm": arm, "repeat": 0, "block": 2, "limit": limit, "dir": label, "window_instance": 1,
             "marks": {"start": {"confirmed": True}, "end": {"confirmed": True}}, "requests": reqs,
             "starts": [{"instance": 1, "t": t0}], "stops": [{"instance": 1, "t": end_t + 1, "why": "end"}],
             "limit_reads": [{"t": t0 - 0.5, "ok": True}, {"t": end_t + 3, "ok": True}]}
    lab = f"{label}__{arm}__rep0__"
    marks = {lab + "start": [{"t_before": t0 + 9.0, "t_after": t0 + 9.001, "mj": 1_000_000, "error": None}],
             lab + "end": [{"t_before": end_t + 0.5, "t_after": end_t + 0.501, "mj": 1_000_000 + 300 * 1000 *
                            (end_t + 0.5 - t0 - 9.0), "error": None}]}
    # each mark as bench/k_sampler.py's `mark` takes it: field 186 read just before the counter
    for xs in marks.values():
        xs[0].update(field_mw=300000.0, field_t_mid=xs[0]["t_before"] - 0.001)
    field = [(t0 - 1 + 0.1 * i, 300.0, i % 5 == 0, "") for i in range(int((end_t + 4 - t0) * 10))]
    state = [{"t": t0 - 1 + i, "enforced_mw": limit * 1000.0, "reasons": float(K2.SW_THERMAL | K2.SW_POWER_CAP),
              "temp_c": 70.0, "fan_pct": 60.0, "sm_mhz": 1800.0, "mem_mhz": 9501.0, "pstate": 2.0}
             for i in range(int(end_t + 6 - t0))]
    return kside, {"field": field, "state": state, "marks": marks}


class TheWindows(unittest.TestCase):
    """Item 3: a window has an energy figure only when its ends meet the rule on CLOCK_MONOTONIC,
    and the rest of the module's list holds."""

    def test_a_clean_window_at_every_limit(self):
        for lim in LIMITS:
            for arm in ARMS:
                with self.subTest(lim=lim, arm=arm):
                    k, smp = synthetic(lim, arm=arm)
                    w = KR.window(k, smp, lim)
                    self.assertEqual(w["why"], [])
                    self.assertTrue(w["energy"])
                    self.assertAlmostEqual(w["counter_j"], w["field_j"], delta=1)
                    self.assertLess(abs(w["log_counter_over_field"]), 0.01)
                    h = w["heat"]
                    self.assertEqual((h["sw_thermal"], h["sw_power_cap"], h["hw_thermal"], h["hw_power_brake"]),
                                     (h["rows"], h["rows"], 0, 0))
                    self.assertEqual(h["pstates"], [2])
                    self.assertGreater(w["field_changes"], 10)

    def broken(self, change, why: str) -> None:
        k, smp = synthetic()
        lab = "b02__" + BASE + "__rep0__"
        change(k, smp, lab)
        w = KR.window(k, smp, 350)
        self.assertFalse(w["energy"])
        self.assertTrue(any(why in x for x in w["why"]), w["why"])

    def test_each_end_that_breaks_the_rule(self):
        def late_first(k, smp, lab):
            smp["marks"][lab + "start"][0]["t_after"] = k["requests"][0]["t_send"] + 0.01

        def early_second(k, smp, lab):
            smp["marks"][lab + "end"][0]["t_before"] = k["requests"][-1]["t_recv"] - 0.01

        def after_stop(k, smp, lab):
            smp["marks"][lab + "end"][0]["t_before"] = k["stops"][0]["t"] + 0.01

        def second_missing(k, smp, lab):
            del smp["marks"][lab + "end"]

        def not_confirmed(k, smp, lab):
            k["marks"]["end"] = {"confirmed": False, "why": "not confirmed within 5 s"}

        def read_twice(k, smp, lab):
            smp["marks"][lab + "start"].append(dict(smp["marks"][lab + "start"][0]))

        def between(k, smp, lab):
            smp["marks"]["floor1__start"] = [{"t_before": k["requests"][1]["t_send"], "t_after": 0, "mj": 1,
                                              "error": None}]

        def no_rise(k, smp, lab):
            smp["marks"][lab + "end"][0]["mj"] = smp["marks"][lab + "start"][0]["mj"]

        def unreadable(k, smp, lab):
            smp["marks"][lab + "start"][0].update(mj=None, error="NvmlError: x")

        def crash(k, smp, lab):
            k["stops"].insert(0, {"instance": 1, "t": 105.0, "why": "request"})

        def second_attempt(k, smp, lab):
            k["requests"][1]["attempt"] = 2

        def field_gap(k, smp, lab):
            smp["field"] = [x for x in smp["field"] if not 112 < x[0] < 112.4]

        def state_gap(k, smp, lab):
            smp["state"] = [x for x in smp["state"] if not 105 < x["t"] < 108]

        def no_state(k, smp, lab):
            smp["state"] = []

        def enforced_off(k, smp, lab):
            smp["state"][5]["enforced_mw"] = 420000.0

        def enforced_empty(k, smp, lab):
            smp["state"][5]["enforced_mw"] = None

        def limit_read(k, smp, lab):
            k["limit_reads"][1]["ok"] = False

        for fn, why in ((late_first, "the first read ended after the first request was sent"),
                        (early_second, "the second read began before the last response came"),
                        (after_stop, "the second read began after the server was told to stop"),
                        (second_missing, "read 0 times at the end mark"),
                        (not_confirmed, "the end mark was not confirmed in time"),
                        (read_twice, "read 2 times at the start mark"),
                        (between, "read inside the window for another mark"),
                        (no_rise, "the counter did not rise"),
                        (unreadable, "could not be read at the start mark"),
                        (crash, "the arm-run had a crash"), (second_attempt, "the arm-run had a crash"),
                        (field_gap, "field 186 has a gap of"), (state_gap, "1 s record has a gap of"),
                        (no_state, "1 s record has a gap of"), (enforced_off, "read the enforced limit as [420000.0] mW"),
                        (enforced_empty, "read the enforced limit as [None] mW"),
                        (limit_read, "a reading of the limit around the arm-run was not")):
            with self.subTest(why=why):
                self.broken(fn, why)

    def test_a_crash_while_the_card_settled_ends_no_window(self):
        k, smp = synthetic()
        # the settling's server crashed and its second one is the window's
        k["window_instance"] = 2
        k["starts"] = [{"instance": 1, "t": 99.6}, {"instance": 2, "t": 99.8}]
        k["stops"].insert(0, {"instance": 1, "t": 99.7, "why": "settling request"})
        for r in k["requests"]:
            r["instance"] = 2
        k["stops"][-1]["instance"] = 2
        self.assertEqual(KR.window(k, smp, 350)["why"], [])
        k["requests"][0]["instance"] = 1
        self.assertTrue(any(KC.CRASH_WHY in x for x in KR.window(k, smp, 350)["why"]))


# ---- bench/k_plan.py, bench/d_argv_check.py --k1, analysis/k_report.py's retries -------------
class ThePlan(unittest.TestCase):
    """Item 1: the schedule and the prompt list against the planning output's."""

    def test_the_blocks_are_the_outputs_table_and_the_registered_run(self):
        b = KP.blocks()
        self.assertEqual([(x, p, lim, tuple(o)) for x, p, lim, o in b],
                         [(x, p, lim, tuple(o)) for x, p, lim, o in K2.schedule()])
        self.assertEqual(len(b), D.RUNS["k1"]["repeats"])
        self.assertEqual({lim for _, _, lim, _ in b}, set(LIMITS))
        self.assertEqual((b[0][2], b[-1][2]), (420, 420))
        c = KP.constants()
        self.assertEqual((c["SEED"], c["ARMS"], c["LIMITS"]), (K2.SEED, ",".join(ARMS), ",".join(map(str, LIMITS))))
        self.assertEqual(c["SETTLE"], f"{K2.SETTLE_C},{K2.SETTLE_SPAN_S},{K2.SETTLE_CAP_S},{K2.STALL_S},"
                                      f"{K2.SETTLE_RESTARTS}")
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn(f"  k1) SEED={K2.SEED}\n      ARMS={','.join(ARMS)}\n      REPEATS={len(b)} ;;", src)

    def test_a_table_or_a_registered_run_that_differs_is_refused(self):
        text = KP.OUTPUT.read_text()
        row = next(x for x in text.splitlines() if x.startswith("| 2 | 1 | "))
        bad = text.replace(row, row.replace("| 2 | 1 | 350 |", "| 2 | 1 | 280 |"))
        with mock.patch.object(KP, "OUTPUT", TG.scratch() / "o.md"):
            KP.OUTPUT.write_text(bad)
            with self.assertRaises(SystemExit) as e:
                KP.blocks()
            self.assertIn("is not k2_predictions_output.md's table", str(e.exception).replace("o.md", "k2_predictions_output.md"))
        for key, val in (("seed", 1), ("arms", ARMS[::-1]), ("repeats", 19)):
            with self.subTest(key=key), mock.patch.dict(D.RUNS, {"k1": {**D.RUNS["k1"], key: val}}):
                with self.assertRaises(SystemExit):
                    KP.blocks()
        # every prompt the settling and the runs send is the file's, in its order
        self.assertEqual(KR.registered_prompt_sha(), TH.sha256_bytes((ROOT / KR.PROMPT_REL).read_bytes()))


class TheRetries(unittest.TestCase):
    def test_by_request_in_the_files_order_at_their_blocks(self):
        order = [f"he{i}_x" for i in range(5)]
        sched = KR.schedule()
        att = []
        for b, _, _, row in sched:
            for a in row:
                for t in order:
                    ok = not ((a, b, t) in {(ARMS[1], 3, "he1_x"), (ARMS[1], 3, "he3_x"), (BASE, 12, "he0_x")})
                    att.append({"round": "sq1", "arm": a, "block": b, "tag": t, "ok": ok, "answered": ok,
                                "attempt": 1, "why": "" if ok else "crashed"})
        run = TG.scratch()
        with mock.patch.object(KR, "load", return_value={"attempts": att, "order": order}):
            self.assertEqual(KR.retries(run, 1), [(ARMS[1], 3, ["he1_x", "he3_x"]), (BASE, 12, ["he0_x"])])
            (run / f"retry_{BASE}_rep12").mkdir()
            self.assertEqual(KR.retries(run, 1), [(ARMS[1], 3, ["he1_x", "he3_x"])])


class TheArgvCheck(unittest.TestCase):
    """bench/d_argv_check.py --k1: the four arms on the new file alone."""

    def check(self, k, arms, **env):
        return subprocess.run([PY, str(k.repo / "bench" / "d_argv_check.py"), "--k1", arms], cwd=k.repo,
                              env=k.env(**{"MODEL_TARGET": str(k.new1), "BENCH_PORT": "18131", "BENCH_PIN_CPUS": "0-7",
                                           "BENCH_THREADS": "8", **env}),
                              capture_output=True, text=True, timeout=120)

    def test_the_four_arms_pass_and_other_lists_or_files_are_refused(self):
        k = TM.MKit()
        shutil.copy(ROOT / "bench" / "h_builds.py", k.repo / "bench" / "h_builds.py")
        p = self.check(k, ",".join(ARMS))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("4 arms, 0 differences", p.stdout)
        for arms in (",".join(ARMS[:3]), ",".join(ARMS + ["spec-mtpe-n4-pr33778-mtp1207"])):
            p = self.check(k, arms)
            self.assertEqual(p.returncode, 1)
            self.assertIn("--k1 checks Phase K's four arms", p.stdout)
        p = self.check(k, ",".join(ARMS), MODEL_TARGET=str(k.old1))
        self.assertEqual(p.returncode, 1)
        self.assertIn("MODEL_TARGET and BENCH_ALT_MODEL both the new file", p.stdout)
        # depth 3 must be Phase H's depth-2 argv with --spec-draft-n-max 3
        src = (k.repo / "bench" / "retest_runner.py").read_text()
        bad = src.replace("def _mtpe(nmax: int, nmin: int = 1) -> list[str]:",
                          "def _mtpe(nmax: int, nmin: int = 1) -> list[str]:\n    nmax = 2 if nmax == 3 else nmax", 1)
        self.assertNotEqual(bad, src)
        (k.repo / "bench" / "retest_runner.py").write_text(bad)
        p = self.check(k, ",".join(ARMS))
        self.assertEqual(p.returncode, 1, p.stdout)


# ---- bench/k_control.py --mechanism ---------------------------------------------------------
def write_pilot(root: Path) -> Path:
    """A pilot directory whose mechanism holds: every limit's four windows, power.txt, the restore."""
    pilot = root / "kload_20000101_000000"
    smp = pilot / "sampler"
    smp.mkdir(parents=True)
    field, state, marks = ["t_before,t_after,mw,nvml_us,changed,mark"], [KS.STATE_HEAD], [KS.MARKS_HEAD]
    t = 100.0
    plines = []
    for i, lim in enumerate(LIMITS):
        if i:
            plines.append(f"2000-01-01T00:00:00+00:00\tpilot_{lim}\tset {lim} W\ttry 1\trc 0\tpower.limit, "
                          f"enforced.power.limit {lim}.00, {lim}.00\tNVML enforced {lim * 1000} mW\tread back after "
                          f"0.50 s (2 reads)")
        for arm in ARMS:
            k, s = synthetic(lim, label=f"k1_{lim}", arm=arm, t0=t, n=2)
            d = pilot / f"k1_{lim}" / "k"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{arm}__rep0.json").write_text(json.dumps(k))
            for tm, w, ch, _ in s["field"]:
                field.append(f"{tm:.6f},{tm:.6f},{int(w * 1000)},1,{int(ch)},")
            for r in s["state"]:
                state.append(f"{r['t']:.6f},{lim * 1000},{int(r['enforced_mw'])},1800,1800,9501,70,60,2,36,5")
            for lab, xs in s["marks"].items():
                x = xs[0]
                marks.append(f"{lab},{x['t_before']:.6f},{x['t_after']:.6f},{int(x['mj'])},{int(x['field_mw'])},{x['field_t_mid']:.6f},")
            t += 40
    plines.append("2000-01-01T00:00:00+00:00\tpilot_end\tset 420 W\ttry 1\trc 0\tpower.limit, enforced.power.limit "
                  "420.00, 420.00\tNVML enforced 420000 mW\tread back after 0.50 s (2 reads)")
    plines.append(plines[-1].replace("pilot_end", "restore"))
    (smp / "field186.csv").write_text("\n".join(field) + "\n")
    (smp / "state.csv").write_text("\n".join(state) + "\n")
    (smp / "marks.csv").write_text("\n".join(marks) + "\n")
    (pilot / "power.txt").write_text("\n".join(plines) + "\n")
    (pilot / "gpu_state_after_restore.txt").write_text("power_limit_w=420.00\nenforced_power_limit_w=420.00\n")
    (pilot / "offsets.txt").write_text("bench/gpu_state.sh --expect --limit 420 passed after the restore\n")
    return pilot


class ThePilotsMechanism(unittest.TestCase):
    """Item 9: the load pilot's checks of the mechanism, kept as counts and outcomes."""

    def test_a_clean_pilot_passes_and_keeps_no_time(self):
        pilot = write_pilot(TG.scratch())
        v = KC.mechanism(pilot)
        self.assertEqual(v["reasons"], [])
        self.assertEqual(v["counts"]["arm_runs"], len(LIMITS) * len(ARMS))
        self.assertEqual(v["counts"]["windows"], len(LIMITS) * len(ARMS))
        self.assertEqual(v["counts"]["counter_reads"], 2 * len(LIMITS) * len(ARMS))
        self.assertEqual(len(v["counter_over_field_pct"]), len(LIMITS) * len(ARMS))
        self.assertNotIn("t_before", json.dumps(v))

    def test_each_failure_of_the_mechanism(self):
        def edit(name, old, new):
            def f(p):
                q = p / name
                q.write_text(q.read_text().replace(old, new, 1))
            return f

        def unlink(name):
            return lambda p: (p / name).unlink()
        lim = CAPPED[1]
        for fn, why in ((edit("power.txt", f"pilot_{lim}\tset {lim} W\ttry 1\trc 0\tpower.limit, enforced.power.limit "
                                           f"{lim}.00, {lim}.00\tNVML enforced {lim * 1000} mW\tread back",
                              f"pilot_{lim}\tset {lim} W\ttry 3\trc 0\tpower.limit, enforced.power.limit {lim}.00, "
                              f"420.00\tNVML enforced {lim * 1000} mW\tnot read back"), "never agreed"),
                        (edit("power.txt", "\trestore\tset 420 W", "\tx\tset 420 W"), "the EXIT trap's restore"),
                        (edit("gpu_state_after_restore.txt", "enforced_power_limit_w=420.00", "x"), "did not pass"),
                        (lambda p: (p / "SAMPLER_RESTORED").write_text(""), "the pilot wrote SAMPLER_RESTORED"),
                        (edit("power.txt", f"\tpilot_{CAPPED[0]}\tset {CAPPED[0]} W", f"\tpilot_{CAPPED[0]}\tset "
                                                                                       f"{CAPPED[1]} W"),
                         "not each limit below 420 W in descending order"),
                        (unlink(f"k1_{lim}/k/{BASE}__rep0.json"), "the runner kept no record of its window"),
                        (edit("sampler/marks.csv", f"k1_{lim}__{BASE}__rep0__end,", "x__end,"), "read # times at the end mark"),
                        (edit("sampler/state.csv", f"{100 + 160 * LIMITS.index(lim) + 5:.6f},{lim * 1000},{lim * 1000},",
                              f"{100 + 160 * LIMITS.index(lim) + 5:.6f},{lim * 1000},420000,"),
                         "read the enforced limit as"),
                        (lambda p: (p / "sampler" / "field186.csv").write_text("t_before\n"), "the sampler's record is empty")):
            with self.subTest(why=why):
                pilot = write_pilot(TG.scratch())
                fn(pilot)
                v = KC.mechanism(pilot)
                self.assertEqual(v["verdict"], "fail")
                self.assertTrue(any(why in x for x in v["reasons"]), v["reasons"])
                self.assertFalse(any(re.search(r"\d\.\d", x) for x in v["reasons"] if x.startswith("k1_")), v["reasons"])

    def test_the_control_refuses_kept_traces_and_a_failed_mechanism(self):
        pilot = write_pilot(TG.scratch())
        (pilot / KC.MECHANISM).write_text(json.dumps(KC.mechanism(pilot)))
        why = KC.control(pilot)["reasons"]
        self.assertTrue(any("kept traces or timed records" in x for x in why))
        self.assertFalse(any("mechanism's checks did not pass" in x for x in why))
        shutil.rmtree(pilot / "sampler")
        (pilot / "power.txt").unlink()
        for lim in LIMITS:
            shutil.rmtree(pilot / f"k1_{lim}" / "k")
        (pilot / KC.MECHANISM).write_text(json.dumps({"verdict": "fail", "reasons": ["x"]}))
        why = KC.control(pilot)["reasons"]
        self.assertFalse(any("kept traces" in x for x in why))
        self.assertIn("the mechanism's checks did not pass: x", why)


# ---- bench/retest_runner.py under BENCH_K_LIMIT -------------------------------------------------
K_POWER_STUB = """import pathlib, sys
S = pathlib.Path("@STATE@")
with open(S / "kpower.log", "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
print("read " + sys.argv[2] + " W")
# kpower_unmade: so many reads that could not be made (exit 3) before the reads are made
n = S / "kpower_unmade"
if n.exists() and int(n.read_text() or 0) > 0:
    n.write_text(str(int(n.read_text()) - 1))
    sys.exit(3)
sys.exit(1 if (S / "kpower_fail").exists() else 0)
"""
RZG = "2130,9751"          # the runner kits' zeroed clocks (tests.test_phase_g's GATE)


class KKit(TM.MKit):
    """tests.test_phase_m.MKit with Phase K's: the new file alone, bench/k_marks.py, a stub of
    bench/k_power.py that logs each read, and the real sampler on a fake card at the block's limit."""

    def __init__(self, conf: dict | None = None, limit: int = 350):
        super().__init__(conf)
        shutil.copy(ROOT / "bench" / "k_marks.py", self.repo / "bench" / "k_marks.py")
        (self.repo / "bench" / "k_power.py").write_text(K_POWER_STUB.replace("@STATE@", str(self.state)))
        self.limit = limit
        self.card = Card()
        self.card.put(power_limit=f"{limit}.00", enforced=f"{limit}.00")
        self.rundir = self.t / "run"
        self.rundir.mkdir()
        self.sampler = None

    def start_sampler(self) -> None:
        self.sampler = subprocess.Popen([PY, str(FAKE), "sampler", "--run", str(self.rundir), "--driver",
                                         str(os.getpid())], env=self.card.env(), stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, start_new_session=True)
        assert TG.wait_until(lambda: len(lines(self.rundir / "sampler" / "state.csv")) >= 1, 20)

    def stop_sampler(self) -> None:
        if self.sampler is not None:
            # field 186 read on past the last mark, as the run's sampler reads on past an arm-run
            time.sleep(0.5)
            self.sampler.terminate()
            self.sampler.wait(30)
            self.sampler = None

    def env(self, **env) -> dict:
        return super().env(**{"MODEL_TARGET": str(self.new1), "BENCH_ALT_MODEL": str(self.new1),
                              "BENCH_K_LIMIT": str(self.limit), "BENCH_K_SAMPLER": str(self.rundir / "sampler"),
                              "BENCH_K_RUN": str(self.rundir), "BENCH_CRASH_GATE": gate(self.limit, RZG), **env})

    def kside(self, arm: str) -> dict:
        return json.loads((self.out / "k" / f"{arm}__rep0.json").read_text())

    def window(self, arm: str) -> dict:
        return KR.window(self.kside(arm), KR.sampler(self.rundir), self.limit)


class TheRunnersWindows(unittest.TestCase):
    """Items 3 and 7: two marks an arm-run around its requests, the times on CLOCK_MONOTONIC, the
    limit read before each server starts and after it stops, the arm-run's record unchanged."""

    def run_k(self, k: KKit, sampler: bool = True, **env) -> subprocess.CompletedProcess:
        if sampler:
            k.start_sampler()
        else:
            (k.rundir / "sampler").mkdir()
            os.mkfifo(k.rundir / "sampler" / KM.FIFO)
        try:
            return k.run(**env)
        finally:
            k.stop_sampler()

    def test_each_arm_runs_window_and_its_limit_at_every_arm(self):
        k = KKit()
        tags = k.tags(2)
        p = self.run_k(k, BENCH_ARMS=",".join(ARMS), BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue((k.out / "RUN_COMPLETE.json").exists())
        man = json.loads((k.out / "manifest.json").read_text())
        self.assertEqual((man["k"]["limit"], man["k"]["settle_from"], man["target"], man["alt_target"]),
                         (350, None, str(k.new1), str(k.new1)))
        smp = KR.sampler(k.rundir)
        log = (k.state / "kpower.log").read_text().splitlines()
        for arm in ARMS:
            with self.subTest(arm=arm):
                ks = k.kside(arm)
                w = k.window(arm)
                self.assertEqual(w["why"], [])
                self.assertTrue(w["energy"])
                self.assertEqual(ks["window_instance"], 1)
                self.assertEqual([r["tag"] for r in ks["requests"]], tags)
                lab = f"out__{arm}__rep0__"
                self.assertEqual(sorted(x for x in smp["marks"] if x.startswith(lab)), [lab + "end", lab + "start"])
                s0, s1 = smp["marks"][lab + "start"][0], smp["marks"][lab + "end"][0]
                self.assertLess(s0["t_after"], ks["requests"][0]["t_send"])
                self.assertGreater(s1["t_before"], ks["requests"][-1]["t_recv"])
                self.assertLess(s1["t_before"], ks["stops"][-1]["t"])
                self.assertEqual([x["label"] for x in ks["limit_reads"]],
                                 [f"out {arm} rep0 s1 before its start", f"out {arm} rep0 s1 after its stop"])
                self.assertIn(f"read 350 --run {k.rundir} --label out {arm} rep0 s1 before its start", log)
                self.assertLess(ks["limit_reads"][0]["t"], ks["starts"][0]["t"])
                self.assertGreater(ks["limit_reads"][1]["t"], ks["stops"][-1]["t"])
                # the record is the one every run writes
                r = k.record(arm)
                self.assertTrue(all("t_send" not in x and "k" not in x for x in r["rows"]))
                self.assertNotIn("k", r)
        self.assertEqual(sum(len(v) for v in smp["marks"].values()), 2 * len(ARMS))

    def test_a_crash_reads_the_limit_after_its_servers_stop(self):
        k = KKit()
        first = k.tags(1)[0]
        k.set_conf(rules=[{"match": k.user(first), "times": 1, "do": "crash"}])
        p = self.run_k(k, BENCH_ARMS=BASE, BENCH_ONLY_TAGS=first)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        labels = [x["label"] for x in k.kside(BASE)["limit_reads"]]
        self.assertEqual(labels, [f"out {BASE} rep0 s1 before its start", f"out {BASE} rep0 s1 after its stop",
                                  f"out {BASE} rep0 s2 before its start", f"out {BASE} rep0 s2 after its stop"])

    def test_marks_not_confirmed_keep_the_rates_and_give_no_energy(self):
        k = KKit()
        p = self.run_k(k, sampler=False, BENCH_ARMS=BASE, BENCH_ONLY_TAGS=k.tags(1)[0])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue((k.out / "RUN_COMPLETE.json").exists())
        self.assertEqual(len(k.record(BASE)["rows"]), 1)
        ks = k.kside(BASE)
        self.assertFalse(ks["marks"]["start"]["confirmed"])
        w = k.window(BASE)
        self.assertFalse(w["energy"])
        self.assertIn("the start mark was not confirmed in time: the sampler is not reading its FIFO (ENXIO)", w["why"])


class TheSettling(unittest.TestCase):
    """Item 2: after a change, the first arm-run's warmed-up server sent Phase H's prompts until the
    temperature moved by at most C over the last SPAN seconds, all after the first settling request,
    or CAP seconds after that request; the first mark after the last settling request returned. A
    crash there is the settling's, and it starts again on a new server, at most twice; a third
    stops the run as a load failure; a hang stops the run."""

    RULE = f"1,3,6,1.5,{K2.SETTLE_RESTARTS}"

    def settle(self, k: KKit, **env) -> subprocess.CompletedProcess:
        k.start_sampler()
        try:
            return k.run(BENCH_K_SETTLE_FROM=f"{time.monotonic():.6f}", BENCH_K_SETTLE=self.RULE, **env)
        finally:
            k.stop_sampler()

    def test_at_its_rule_and_only_the_first_arm_run(self):
        k = KKit()
        p = self.settle(k, BENCH_ARMS=f"{ARMS[3]},{BASE}", BENCH_ONLY_TAGS=k.tags(1)[0])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        ks = k.kside(ARMS[3])
        st = ks["settling"]
        self.assertTrue(st["settled"] and not st["capped"], st)
        self.assertGreaterEqual(len(st["rows"]), 1)
        self.assertEqual(st["rows"][0]["tag"], k.tags(1)[0])
        self.assertLess(st["ended_after_s"], 6)
        self.assertTrue(st["last"]["after_first_request"])
        smp = KR.sampler(k.rundir)
        s0 = smp["marks"][f"out__{ARMS[3]}__rep0__start"][0]
        self.assertGreater(s0["t_before"], st["rows"][-1]["t_recv"])
        self.assertGreaterEqual(s0["t_before"], st["first_request"] + 3)
        self.assertTrue(k.window(ARMS[3])["energy"], k.window(ARMS[3])["why"])
        self.assertIsNone(k.kside(BASE)["settling"])
        self.assertEqual(k.kside(BASE)["settlings"], [])

    def test_at_its_cap(self):
        k = KKit()
        k.card.put(temps="rising")
        p = self.settle(k, BENCH_ARMS=BASE, BENCH_ONLY_TAGS=k.tags(1)[0])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        st = k.kside(BASE)["settling"]
        self.assertTrue(st["capped"] and not st["settled"], st)
        # the cap counts from the settling's first request, not from the change
        self.assertGreaterEqual(st["ended_after_first_s"], 6)
        self.assertLess(st["ended_after_first_s"], 7)
        self.assertGreater(st["ended_after_s"] - st["ended_after_first_s"], 0.3)

    def test_a_crash_while_it_settles_is_the_settlings_and_it_starts_again(self):
        k = KKit()
        first = k.tags(1)[0]
        k.set_conf(rules=[{"match": k.user(first), "times": 1, "do": "crash"}])
        p = self.settle(k, BENCH_ARMS=BASE, BENCH_ONLY_TAGS=first)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        ks = k.kside(BASE)
        self.assertEqual(len(ks["settling_crashes"]), 1, ks["settling_crashes"])
        c = ks["settling_crashes"][0]
        self.assertEqual((c["limit"], c["arm"], c["instance"], c["phase"]), (350, BASE, 1, "request"))
        self.assertIn(c["class"], ("P", "D", "O"))
        self.assertEqual((c.get("crash_gate") or {}).get("returncode"), 0)
        # the limit read after the settling's server stopped, before the next one started
        self.assertIn(f"out {BASE} rep0 s1 after its stop", [x["label"] for x in ks["limit_reads"]])
        self.assertEqual(len(ks["settlings"]), 2)
        self.assertTrue(ks["settling"]["settled"])
        self.assertEqual(ks["window_instance"], 2)
        r = k.record(BASE)
        self.assertEqual(r["crashed"], [])
        self.assertEqual([(x["tag"], x["attempt"], x["server_instance"]) for x in r["rows"]], [(first, 1, 2)])
        self.assertTrue(k.window(BASE)["energy"], k.window(BASE)["why"])

    def test_a_server_that_does_not_start_while_it_settles_is_the_settlings_crash(self):
        k = KKit()
        k.set_conf(starts={"1": "exit"})
        p = self.settle(k, BENCH_ARMS=BASE, BENCH_ONLY_TAGS=k.tags(1)[0])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        ks = k.kside(BASE)
        self.assertEqual([(c["instance"], c["phase"]) for c in ks["settling_crashes"]], [(1, "startup")])
        self.assertEqual(k.record(BASE)["crashed"], [])
        self.assertEqual(ks["window_instance"], 2)

    def test_a_prompt_that_crashes_every_time_stops_the_run_at_the_third_crash(self):
        k = KKit()
        first = k.tags(1)[0]
        k.set_conf(rules=[{"match": k.user(first), "times": 100, "do": "crash"}])
        p = self.settle(k, BENCH_ARMS=BASE, BENCH_ONLY_TAGS=first)
        self.assertEqual(p.returncode, 5, p.stdout + p.stderr)
        stopped = json.loads((k.out / "LOAD_STOPPED.json").read_text())
        n = K2.SETTLE_RESTARTS + 1
        self.assertEqual((stopped["tag"], len(stopped["attempts"])), ("__settling__", n))
        ks = k.kside(BASE)
        self.assertEqual([c["instance"] for c in ks["settling_crashes"]], list(range(1, n + 1)))
        self.assertTrue(all((c.get("crash_gate") or {}).get("returncode") == 0 for c in ks["settling_crashes"]))
        self.assertNotIn("start", ks["marks"])
        self.assertEqual(k.servers_started(), n)

    def test_a_failed_gate_after_a_settling_crash_or_a_hang_stops_the_run(self):
        k = KKit()
        first = k.tags(1)[0]
        k.set_conf(rules=[{"match": k.user(first), "times": 1, "do": "crash"}])
        (k.state / "gate_fail").write_text("")
        p = self.settle(k, BENCH_ARMS=BASE, BENCH_ONLY_TAGS=first)
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        self.assertTrue((k.out / "CRASH_GATE_FAILED").exists())
        k = KKit()
        k.set_conf(rules=[{"match": k.user(first), "times": 1, "do": "hang"}])
        p = self.settle(k, BENCH_ARMS=BASE, BENCH_ONLY_TAGS=first, BENCH_REQUEST_LIMITS="all:3")
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        self.assertEqual(json.loads((k.out / "HANG.json").read_text())["tag"], "__settling__")
        self.assertEqual(len(k.kside(BASE)["settlings"]), 1)


class TheRunnersRefusals(unittest.TestCase):
    """k_problems: Phase K's settings, and every earlier run as it was."""

    def problems(self, k: KKit, **env) -> list[str]:
        (k.rundir / "sampler").mkdir(exist_ok=True)
        if not (k.rundir / "sampler" / KM.FIFO).exists():
            os.mkfifo(k.rundir / "sampler" / KM.FIFO)
        m = k.load(**env)
        return m.arm_problems(ARMS)

    def test_each_setting(self):
        k = KKit()
        self.assertEqual(self.problems(k), [])
        for env, why in (({"BENCH_CRASH_GATE": TG.GATE}, "BENCH_K_LIMIT=350: the crash gate must be"),
                         ({"BENCH_CRASH_GATE": gate(280, RZG)}, "BENCH_K_LIMIT=350: the crash gate must be"),
                         ({"MODEL_TARGET": str(k.old1)}, "BENCH_ALT_MODEL and MODEL_TARGET both name it"),
                         ({"BENCH_DRIVER_PID": None}, "needs BENCH_DRIVER_PID"),
                         ({"BENCH_K_SAMPLER": str(k.t)}, "is not a running sampler's directory"),
                         ({"BENCH_K_RUN": str(k.t / "none")}, "is not the run's directory"),
                         ({"BENCH_LOAD_PILOT": "on", "BENCH_K_SETTLE_FROM": "1.0", "BENCH_K_SETTLE": "1,2,5,2,2"},
                          "the load pilot does not settle the card")):
            with self.subTest(why=why):
                self.assertTrue(any(why in x for x in self.problems(k, **env)), self.problems(k, **env))
        for env in ({"BENCH_K_SETTLE_FROM": "1.0"}, {"BENCH_K_SETTLE": "1,2,5,2,2"}, {"BENCH_K_SETTLE": "1,9,5,2,2"},
                    {"BENCH_K_SETTLE_FROM": "1.0", "BENCH_K_SETTLE": "1,2,5,2"},
                    {"BENCH_K_LIMIT": None}):
            with self.subTest(env=env), self.assertRaises(SystemExit):
                k.load(**env)

    def test_every_earlier_run_is_as_it_was(self):
        k = KKit()
        m = k.load(BENCH_K_LIMIT=None, BENCH_K_SAMPLER=None, BENCH_K_RUN=None, BENCH_CRASH_GATE=TG.GATE,
                   MODEL_TARGET=str(k.old1))
        self.assertEqual(m.zeroed_gate_clocks(TG.GATE.split()), RZG)
        self.assertIsNone(m.zeroed_gate_clocks(gate(350, RZG).split()))
        self.assertEqual(m.k_problems(ARMS), [])
        m = k.load(BENCH_K_LIMIT=None, BENCH_K_SAMPLER=None, BENCH_K_RUN=None, BENCH_CRASH_GATE=TG.GATE)
        self.assertTrue(any("is MODEL_TARGET itself" in x for x in m.m_problems(ARMS)))
        m = TM.MKit()
        p = m.run(BENCH_ARMS=TM.NB, BENCH_ONLY_TAGS=m.tags(1)[0])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse((m.out / "k").exists())
        self.assertNotIn("k", json.loads((m.out / "manifest.json").read_text()))


class TheSettlingsRule(unittest.TestCase):
    """k_settled: the highest less the lowest of the 1 s temperatures over the last SPAN seconds, all
    after the settling's first request; a dip and recovery across the server's start never reads as
    settled, as its two ends alone would."""

    def test_a_dip_and_recovery_across_the_servers_start(self):
        k = KKit()
        (k.rundir / "sampler").mkdir()
        os.mkfifo(k.rundir / "sampler" / KM.FIFO)
        m = k.load()
        rule = (K2.SETTLE_C, K2.SETTLE_SPAN_S, K2.SETTLE_CAP_S, K2.STALL_S, K2.SETTLE_RESTARTS)
        first = 1000.0
        # 75 C under load, a dip to 64 C while the server starts and warms up, back to 75 C 40 s after
        # the first settling request, steady after
        temps = [(t, 75.0 if t < first - 30 else 64.0 + 11 * min(1.0, max(0.0, (t - first) / 40)))
                 for t in range(int(first) - 200, int(first) + 400)]
        temps = [(float(t), c) for t, c in temps]
        ends = first - 30 + rule[1]                   # a span whose two ends read the same, 75 C and 75 C
        self.assertFalse(m.k_settled(temps, ends, first, rule)[0])
        self.assertFalse(m.k_settled(temps, first + rule[1] - 1, first, rule)[0])
        # steady throughout, and still not settled before SPAN seconds after the first request
        flat = [(float(t), 70.0) for t in range(int(first) - 200, int(first) + 400)]
        self.assertFalse(m.k_settled(flat, first + rule[1] - 10, first, rule)[0])
        self.assertTrue(m.k_settled(flat, first + rule[1], first, rule)[0])
        ok, seen = m.k_settled(temps, first + 40 + rule[1], first, rule)
        self.assertTrue(ok, seen)
        # one second more than C over the span is not settled; C itself is
        for moved, want in ((rule[0], True), (rule[0] + 1, False)):
            flat = [(float(t), 70.0 + (moved if t == 1100 else 0)) for t in range(900, 1300)]
            self.assertEqual(m.k_settled(flat, 1150.0, 1000.0, rule)[0], want)
        # a gap in the record over the span is not settled
        holes = [(float(t), 70.0) for t in range(900, 1300) if not 1100 < t < 1104]
        self.assertFalse(m.k_settled(holes, 1150.0, 1000.0, rule)[0])


# ---- the reviews of 79cca65 -----------------------------------------------------------------
ORPHAN_SET = """import importlib.util, sys
sys.path.insert(0, "@TESTS@")
import fake_k_card
sys.modules["k_nvml"] = fake_k_card
spec = importlib.util.spec_from_file_location("k_power", "@BENCH@/k_power.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
sys.exit(m.main(sys.argv[1:]))
"""


class LateSetRun(FakeRun):
    """FakeRun, and after the first set of 420 W and `after` reads, a set of 280 W that ran on regardless."""

    def __init__(self, c, after: int):
        super().__init__(c)
        self.after, self.reads_since = after, None

    def __call__(self, argv, **kw):
        r = super().__call__(argv, **kw)
        if argv[:len(KPW.SET)] == list(KPW.SET) and argv[-1] == "420" and self.reads_since is None:
            self.reads_since = 0
        elif argv == list(KPW.READ) and self.reads_since is not None:
            self.reads_since += 1
            if self.reads_since == self.after:
                with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(self.c.state)}):
                    FC.set_limit(280)
                    self.c.put(enforced="280.00", lag_left=0)
        return r


class TheOrphanedSet(unittest.TestCase):
    """H1: a set left running by a driver killed mid-change cannot follow the sampler's restore."""

    def test_a_restore_does_not_record_itself_and_a_set_does(self):
        # the sampler ends the sets of the run that recorded themselves (`end_sets`): a restore, the driver's own
        # or the sampler's, must not be one of them, or the sampler would end the driver's restore in progress
        c = Card()
        c.put(power_limit="420.00", enforced="420.00")
        run_dir = c.t / "run"
        run_dir.mkdir()
        p = subprocess.run([PY, str(FAKE), "power", "set", "420", "--run", str(run_dir), "--label", "restore",
                            "--restore"], env=c.env(), capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse(KPW.sets_file(run_dir).exists(), "a restore recorded itself as a set")
        q = subprocess.Popen([PY, str(FAKE), "power", "set", "420", "--run", str(run_dir), "--label", "b"],
                             env=c.env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = q.communicate(timeout=60)
        self.assertEqual(q.returncode, 0, out + err)
        recs = OWNS.read([KPW.sets_file(run_dir)])
        self.assertEqual([(pid, what) for pid, _, what in recs], [(q.pid, "set")])

    def test_a_set_checks_its_driver_before_each_try(self):
        c = Card()
        clk = Clock()
        for flips, sets in ((0, 0), (1, 1)):
            with self.subTest(flips=flips):
                left = [True] * flips + [False] * 10
                run = FakeRun(c)
                c.put(power_limit="420.00", enforced="420.00", never_280="")
                with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(c.state)}):
                    res = KPW.set_and_wait(280, FC.Card(), "t", [], run=run, clock=clk, sleep=clk.sleep,
                                           alive=lambda: left.pop(0))
                self.assertTrue(res.get("driver_gone"))
                self.assertEqual(sum(1 for x in run.calls if x[0] == "sudo"), sets)
        # the command line, with a driver that is gone: no set at all, exit 4
        run_dir = c.t / "run"
        run_dir.mkdir()
        dead = subprocess.Popen([PY, "-c", "pass"])
        dead.wait()
        (c.state / "order.log").unlink(missing_ok=True)
        p = subprocess.run([PY, str(FAKE), "power", "set", "280", "--run", str(run_dir), "--label", "x",
                            "--driver", str(dead.pid)], env=c.env(), capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 4, p.stderr)
        self.assertFalse((c.state / "order.log").exists() and "pl 280" in (c.state / "order.log").read_text())
        self.assertIn("not run: the driver is gone", (run_dir / "power.txt").read_text())

    def test_the_samplers_restore_ends_a_set_left_running_and_confirms_420_w(self):
        c = Card()
        c.put(power_limit="420.00", enforced="420.00", lag=2, never_280="")
        run_dir = c.t / "run"
        run_dir.mkdir()
        wrap = c.t / "k_power.py"
        wrap.write_text(ORPHAN_SET.replace("@TESTS@", str(ROOT / "tests")).replace("@BENCH@", str(ROOT / "bench")))
        orphan = subprocess.Popen([PY, str(wrap), "set", "280", "--run", str(run_dir), "--label", "orphan"],
                                  env=c.env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.assertTrue(TG.wait_until(lambda: "pl 280" in c.get("order.log"), 30))
            self.assertIn(orphan.pid, [p for p, _, _ in KPW.run_sets(run_dir)])
            with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(c.state)}):
                s = KS.Sampler(run_dir, TheSampler.gone_driver(self), FC.Card(), run=FakeRun(c),
                               power_kw={"wait_s": 2, "poll_s": 0.01})
                rc = s.restore()
                s.close()
            self.assertEqual(rc, 0)
            self.assertIsNotNone(orphan.poll())
            time.sleep(1.0)
            self.assertEqual((c.get("power_limit"), c.get("enforced")), ("420.00", "420.00"))
            text = (run_dir / "SAMPLER_RESTORED").read_text()
            self.assertIn(f"ended the sets of this run left running: pids [{orphan.pid}", text)
            self.assertIn("\tsampler confirm\tread 420 W", text)
        finally:
            with contextlib.suppress(ProcessLookupError):
                orphan.kill()
            orphan.wait()

    def test_a_set_that_runs_on_after_the_restore_is_caught_by_the_second_read(self):
        c = Card()
        c.put(power_limit="280.00", enforced="280.00")
        run_dir = c.t / "run"
        run_dir.mkdir()
        with mock.patch.dict(os.environ, {"FAKE_CARD_STATE": str(c.state)}):
            s = KS.Sampler(run_dir, TheSampler.gone_driver(self), FC.Card(), run=LateSetRun(c, 2),
                           power_kw={"wait_s": 1, "poll_s": 0.01})
            self.assertEqual(s.restore(), 0)
            s.close()
        self.assertEqual(c.get("power_limit"), "420.00")
        self.assertIn("sampler restore again", (run_dir / "SAMPLER_RESTORED").read_text())

    def test_the_sets_are_those_that_recorded_themselves_and_still_run(self):
        # a set records its own identity as it starts (`sets_file`); one that ended is not a set left running,
        # and a process whose command line reads as a set of this run, unrecorded, is not one
        t = TG.scratch()
        run = t / "run"
        run.mkdir()
        procs = [subprocess.Popen(["sleep", "300"], start_new_session=True) for _ in range(2)]
        fds = [os.pidfd_open(x.pid) for x in procs]
        try:
            live, ended = procs
            for x in procs:
                OWNS.record(KPW.sets_file(run), "set", x.pid)
            signal.pidfd_send_signal(fds[1], signal.SIGKILL)
            ended.wait(10)
            self.assertEqual([p for p, _, _ in KPW.run_sets(run)], [live.pid])
            self.assertEqual(KPW.run_sets(t / "other"), [])
        finally:
            for x, fd in zip(procs, fds):
                with contextlib.suppress(ProcessLookupError):
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                os.close(fd)
                x.wait(10)


class TheArmRunsCount(unittest.TestCase):
    """H3, H5, H6: the arm-run's span from its servers' start and stop, the limit read on both sides,
    the 1 s record and the enforced limit over the span alone; an arm-run that fails them counts for
    nothing, its requests sent again by the retry rounds."""

    def test_a_change_right_after_the_arm_run_takes_nothing_from_it(self):
        for lim in CAPPED:
            with self.subTest(lim=lim):
                k, smp = synthetic(lim)
                a1 = k["stops"][-1]["t"]
                # the next block's limit, read by the sampler 1 s after this arm-run's server stopped
                smp["state"] = [r for r in smp["state"] if r["t"] <= a1] + [
                    dict(smp["state"][-1], t=a1 + 1.0, enforced_mw=420000.0)]
                w = KR.window(k, smp, lim)
                self.assertEqual(w["why"], [])

    def test_the_limit_read_before_the_start_and_after_the_stop(self):
        for which, why in ((0, "not read before the arm-run's first server started"),
                           (1, "not read after the arm-run's last server stopped")):
            with self.subTest(why=why):
                k, smp = synthetic()
                del k["limit_reads"][which]
                self.assertIn(f"the limit was {why}", KR.window(k, smp, 350)["why"])
        k, smp = synthetic()
        self.assertIn("the runner's record names 350 W, not the block's 280 W",
                      KR.window(k, synthetic(280)[1], 280)["why"])

    def test_an_arm_run_that_fails_them_counts_for_nothing(self):
        run = TG.scratch()
        d = run / "b02"
        (d / "k").mkdir(parents=True)
        lim = KR.limit_of(2)
        good, smp = synthetic(lim, label="b02")
        bad = json.loads(json.dumps(good))
        bad["limit_reads"][1]["ok"] = False
        (d / "k" / f"{ARMS[0]}__rep0.json").write_text(json.dumps(good))
        (d / "k" / f"{ARMS[1]}__rep0.json").write_text(json.dumps(bad))
        recs = {("sq1", a, 2): {"_dir": str(d)} for a in ARMS[:3]}
        att = [{"round": "sq1", "arm": a, "block": 2, "tag": t, "ok": True, "why": ""}
               for a in ARMS[:3] for t in ("x", "y")]
        notes = []
        KR.armrun_checks(att, recs, smp, notes)
        self.assertEqual([(a["arm"], a["ok"]) for a in att],
                         [(ARMS[0], True)] * 2 + [(ARMS[1], False)] * 2 + [(ARMS[2], False)] * 2)
        self.assertIn("a reading of the limit around the arm-run was not", att[2]["why"])
        self.assertIn("kept no record", att[4]["why"])
        # and load() applies them to every attempt it reads
        with mock.patch.object(KR, "armrun_checks") as m:
            KR.load(TG.scratch())
        self.assertTrue(m.called)


class TheCrashInThePilot(unittest.TestCase):
    """H4: a crash after the first mark is recorded and is no fault of the mechanism."""

    def crashed(self, end_on_new_server: bool):
        k, smp = synthetic(350, n=4)
        t = k["requests"][1]["t_send"]
        k["requests"][1].update(answered=False)
        k["stops"] = [{"instance": 1, "t": t + 0.5, "why": "request"}]
        k["starts"].append({"instance": 2, "t": t + 0.6})
        for r in k["requests"][2:]:
            r["instance"] = 2
        if end_on_new_server:
            k["stops"].append({"instance": 2, "t": k["requests"][-1]["t_recv"] + 2.0, "why": "end"})
        else:
            k["requests"][-1].update(answered=False)
        return k, smp

    def test_the_window_names_the_crash_and_nothing_of_the_stop(self):
        for end in (True, False):
            with self.subTest(end_on_new_server=end):
                k, smp = self.crashed(end)
                w = KR.window(k, smp, 350)
                self.assertFalse(w["energy"])
                self.assertTrue(any(x.startswith(KC.CRASH_WHY) for x in w["why"]), w["why"])
                self.assertFalse(any("told to stop" in x for x in w["why"]), w["why"])
        # after a crash, a second read after the last server's stop is named
        k, smp = self.crashed(True)
        smp["marks"]["b02__" + BASE + "__rep0__end"][0]["t_before"] = k["stops"][-1]["t"] + 0.1
        self.assertIn("the second read began after the server was told to stop", KR.window(k, smp, 350)["why"])
        # without a crash, a second read after the stop is still named
        k, smp = synthetic()
        smp["marks"]["b02__" + BASE + "__rep0__end"][0]["t_before"] = k["stops"][-1]["t"] + 0.1
        self.assertIn("the second read began after the server was told to stop", KR.window(k, smp, 350)["why"])

    def test_the_pilots_mechanism_passes_with_a_crash(self):
        pilot = write_pilot(TG.scratch())
        lim = CAPPED[0]
        f = pilot / f"k1_{lim}" / "k" / f"{BASE}__rep0.json"
        k = json.loads(f.read_text())
        t = k["requests"][0]["t_recv"]
        k["requests"][1].update(answered=False)
        k["stops"] = [{"instance": 1, "t": t + 0.2, "why": "request"},
                      {"instance": 2, "t": k["stops"][-1]["t"], "why": "end"}]
        k["starts"].append({"instance": 2, "t": t + 0.3})
        k["requests"][1]["instance"] = 2
        f.write_text(json.dumps(k))
        v = KC.mechanism(pilot)
        self.assertEqual(v["reasons"], [])
        self.assertEqual(v["counts"]["crashed_arm_runs"], 1)


class TheRunnerStopsOnAWrongLimit(unittest.TestCase):
    def test_a_reading_other_than_the_blocks_stops_the_run_at_once(self):
        k = KKit()
        (k.state / "kpower_fail").write_text("")
        k.start_sampler()
        try:
            p = k.run(BENCH_ARMS=f"{BASE},{ARMS[1]}", BENCH_ONLY_TAGS=k.tags(1)[0])
        finally:
            k.stop_sampler()
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        body = json.loads((k.out / "LIMIT_CHANGED.json").read_text())
        self.assertEqual((body["arm"], body["limit"]), (BASE, 350))
        self.assertEqual(k.servers_started(), 0)
        self.assertFalse((k.out / "k" / f"{ARMS[1]}__rep0.json").exists())


# ---- bench/run_d.sh with D_RUN=k1 and D_PILOT=load-k1 -----------------------------------------
K_CASES = """  bench/k_control.py) echo "k_control $*" >> "@STATE@/kcontrol.log"
    [ "$2" = --mechanism ] || [ "$1" = --mechanism ] && { echo mechanism > "$3/k_mechanism.json" 2>/dev/null; exit 0; }
    [ -e "@STATE@/kcontrol_fail" ] && { echo "the pilot stopped"; exit 1; }; echo "control passes"; exit 0 ;;
  analysis/k_report.py) echo "k_report $*" >> "@STATE@/kreport.log"; cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
"""
K_PY_STUB = TM.M_PY_STUB.replace("  analysis/d_report.py)", K_CASES + "  analysis/d_report.py)", 1)
assert K_PY_STUB != TM.M_PY_STUB
# the kit's bench/k_power.py: a server of the run that reads as running (R) for so many reads of
# the servers, once a runner mode has set the count
FAKE_RUNNING = """    _f = Path("@STATE@") / "fake_running_server"
    if _f.exists() and int(_f.read_text() or 0) > 0:
        _f.write_text(str(int(_f.read_text()) - 1))
        return [(1, "R")]
"""
# the kit's bench/gpu_state.sh, once a runner mode has set the flag: an --expect that does not
# finish, or one that exits 1 naming nothing
GS_FLAGS = """[ -e "@STATE@/gs_hang" ] && sleep 30
[ -e "@STATE@/gs_named_hang" ] && { echo "not as expected: enforced_power_limit_w=420 (want 420)" >&2; sleep 30; }
[ -e "@STATE@/gs_silent" ] && exit 1
"""
ORPHAN = """  fakesrv) echo 2 > "@STATE@/fake_running_server"; exit 1 ;;
  gshang) touch "@STATE@/gs_hang"; exit 1 ;;
  gsnamedhang) touch "@STATE@/gs_named_hang"; exit 1 ;;
  gssilent) touch "@STATE@/gs_silent"; exit 1 ;;
  orphan) setsid "@STATE@/../fakebin/llama-server" orphan < /dev/null > /dev/null 2>&1 &
          for i in $(seq 1 50); do [ -s "@STATE@/orphan_pid" ] && break; sleep 0.1; done
          # recorded, as the runner records each server it starts (BENCH_OWNED)
          python3 bench/own_signal.py --record "$BENCH_OWNED" server "$(cat "@STATE@/orphan_pid")"
          echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
"""


class KDKit(TM.MDKit):
    """tests.test_phase_m.MDKit with Phase K's: the record's sha256 replaced in Phase K's section
    too, bench/k_*.py and analysis/ copied, bench/k_nvml.py the fake card, the fake sudo and
    nvidia-smi, the floor's 30 s and the limit's 15 s wait shortened, and stubs of the control
    and the report."""

    def __init__(self):
        super().__init__()
        repo = self.repo
        reg = (repo / "PREREGISTRATION.md").read_text()
        sec = KR.phase_k_section(reg)
        assert sec.count(TH.REAL_RECORD_SHA) == 1
        (repo / "PREREGISTRATION.md").write_text(reg.replace(sec, sec.replace(TH.REAL_RECORD_SHA, self.rec_sha)))
        for f in [*(ROOT / "analysis").glob("*.py"), ROOT / "analysis" / "k2_predictions_output.md",
                  ROOT / "analysis" / "diag" / "nvml_energy_reads.py",
                  *(ROOT / "bench").glob("k_*.py"), ROOT / "bench" / "g_control.py", ROOT / "bench" / "h_control.py",
                  ROOT / "bench" / "m_control.py"]:
            (repo / f.relative_to(ROOT)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, repo / f.relative_to(ROOT))
        self.fakecard = repo / "bench" / "k_nvml.py"
        self.fakecard.write_text(FAKE.read_text().replace("@STATE@", str(self.state)))
        for rel, old, new in (("bench/run_d.sh", "K_FLOOR_S=$(kp FLOOR_S)", "K_FLOOR_S=0.2"),
                              ("bench/k_power.py", "P8_WAIT_S = K2.P8_WAIT_S", "P8_WAIT_S = 1.0"),
                              ("bench/k_power.py", "RESTORE_WAIT_S = 30.0", "RESTORE_WAIT_S = 1.0"),
                              ("bench/k_power.py", '    path = owned or os.environ.get("BENCH_OWNED", "").strip()\n',
                               FAKE_RUNNING.replace("@STATE@", str(self.state))
                               + '    path = owned or os.environ.get("BENCH_OWNED", "").strip()\n'),
                              ("bench/gpu_state.sh", "set -u\n", "set -u\n" + GS_FLAGS.replace("@STATE@", str(self.state))),
                              ("bench/k_power.py", "LIMIT_WAIT_S = K2.LIMIT_WAIT_S", "LIMIT_WAIT_S = 1.0"),
                              ("bench/k_power.py", "LIMIT_POLL_S = K2.LIMIT_POLL_S", "LIMIT_POLL_S = 0.1")):
            f = repo / rel
            text = f.read_text()
            assert text.count(old) == 1, (rel, old)
            f.write_text(text.replace(old, new))
        write_stubs(self.bin, self.state, self.fakecard, repo)
        (self.bin / "python3").write_text(K_PY_STUB.replace("@STATE@", str(self.state)))
        TG.stubs_shadow(self.bin, ("sudo", "nvidia-smi", "nvidia-settings", "python3", "git"))
        runner = self.t / "fake_runner.sh"
        text = runner.read_text()
        runner.write_text(text.replace("  sleep) ", ORPHAN.replace("@STATE@", str(self.state)) + "  sleep) ", 1))
        fb = self.t / "fakebin"
        fb.mkdir()
        (fb / "llama-server").write_text(TG.FAKE_SERVER.replace("@STATE@", str(self.state)))
        (fb / "llama-server").chmod(0o755)
        (repo / "results" / "pilot" / "kload_20000101_000000").mkdir(parents=True)
        self.commit("phase k")

    def card(self, **files) -> None:
        for k, v in files.items():
            (self.state / k).write_text(f"{v}\n")

    def get(self, name: str) -> str:
        f = self.state / name
        return f.read_text().strip() if f.exists() else ""

    def order(self) -> list[str]:
        f = self.state / "order.log"
        return f.read_text().splitlines() if f.exists() else []

    def sets(self) -> list[int]:
        return [int(x.split()[1]) for x in self.order() if x.startswith("pl ")]


def k_samplers(k: KDKit) -> list[int]:
    """The kit's energy samplers still running, found by /proc (never by name)."""
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            with contextlib.suppress(OSError):
                c = (d / "cmdline").read_bytes()
                if b"k_sampler.py" in c and str(k.repo).encode() in c:
                    out.append(int(d.name))
    return out


def blocks():
    return [(b, lim, order) for b, _, lim, order in K2.schedule()]


class TheDriverRunsK1(unittest.TestCase):
    """Items 1 to 8: bench/run_d.sh with D_RUN=k1 and D_PILOT=load-k1."""

    limit = 600
    RUN = "k1"

    def drive(self, k, **kw):
        # phase G's: whatever the driver leaves (a sampler, an orphaned fake server) is stopped from below
        # and kept in self.drive_stopped; nothing is looked for by name
        return TG.TheDriverZeroesTheOffsets.drive(self, k, **kw)

    def when_running(self, k, then):
        def go(proc):
            TG.wait_until(lambda: (k.state / "runner_running").exists(), 300)
            then(proc)
        return go

    def restored(self, k, p, out):
        self.assertEqual((k.get("power_limit"), k.get("enforced")), ("420.00", "420.00"))
        self.assertFalse((out / "POWER_NOT_RESTORED").exists())
        self.assertFalse((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertEqual(k.offsets(), "100 800")
        rec = (out / "offsets.txt").read_text()
        self.assertIn("restored: nvidia-settings -a 100, 800 exited 0 and read back '100 800'", rec)
        self.assertIn("bench/gpu_state.sh --expect --limit 420 passed after the restore", rec)
        st = (out / "gpu_state_after_restore.txt").read_text()
        self.assertIn("power_limit_w=420.00\nenforced_power_limit_w=420.00\n", st)
        self.assertIn("\trestore\tset 420 W\ttry 1\trc 0\t", (out / "power.txt").read_text())
        # the offsets first, then the limit, whatever it was
        o = k.order()
        self.assertLess(max(i for i, x in enumerate(o) if x.startswith("restore ")), len(o) - 1 - o[::-1].index("pl 420"))
        self.assertEqual(k_samplers(k), [])
        self.assertFalse((k.repo / ".gpu-in-use.lock").exists())

    def refused(self, k, p, out, text):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(text, p.stderr)
        self.assertIsNone(out)
        self.assertEqual((k.assigns(), k.sets()), ([], []))
        self.assertEqual(k.runs_log(), "")

    def test_k1_runs_every_block_at_its_limit_settles_after_each_change_and_ends_at_420_w(self):
        k = KDKit()
        k.card(lag=2)
        t1, t2 = k.tags(2) if hasattr(k, "tags") else [json.loads(x)["tag"] for x in
                                                         (k.repo / "bench" / "prompts" / "h_prompts.jsonl")
                                                         .read_text().splitlines()[:2]]
        # a crash in block 2 and in the first reduced-limit block after a 420 W block, each gate passing
        later = next(b for b, lim, _ in blocks() if b > 2 and lim != 420 and KR.limit_of(b - 1) == 420)
        p, out = self.drive(k, modes={"b02": "failed", f"b{later:02d}": "failed"},
                            retries={"1": f"{ARMS[1]} 3 {t1}\n{BASE} 20 {t2}\n", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        dirs = [x.split()[0] for x in k.runs_log().splitlines()]
        self.assertEqual(dirs, ["warmup"] + [f"b{b:02d}" for b, _, _ in blocks()]
                         + [f"retry_{ARMS[1]}_rep3", f"retry_{BASE}_rep20"])
        e = k.runner_env("warmup")
        self.assertEqual((e["BENCH_ARMS"], e["BENCH_K_LIMIT"], e["BENCH_BLOCK"], e.get("BENCH_K_SETTLE_FROM")),
                         (BASE, "420", "0", None))
        prev, changes = 420, []
        for b, lim, order in blocks():
            with self.subTest(block=b):
                e = k.runner_env(f"b{b:02d}")
                self.assertEqual((e["BENCH_ARMS"], e["BENCH_K_LIMIT"], e["BENCH_BLOCK"], e["BENCH_REPEATS"],
                                  e["BENCH_ORDER"]), (",".join(order), str(lim), str(b), "1", "cyclic"))
                self.assertEqual(e["BENCH_CRASH_GATE"], gate(lim))
                self.assertEqual((e["BENCH_K_SAMPLER"], e["BENCH_K_RUN"]), (str(out / "sampler"), str(out)))
                self.assertEqual((e["MODEL_TARGET"], e["BENCH_ALT_MODEL"]), (str(k.new), str(k.new)))
                self.assertRegex(e["BENCH_DRIVER_PID"], r"^[0-9]+$")
                if lim != prev:
                    changes.append(lim)
                    self.assertRegex(e.get("BENCH_K_SETTLE_FROM", ""), r"^[0-9]+\.[0-9]+$")
                    self.assertEqual(e.get("BENCH_K_SETTLE"), f"{K2.SETTLE_C},{K2.SETTLE_SPAN_S},{K2.SETTLE_CAP_S},"
                                                              f"{K2.STALL_S},{K2.SETTLE_RESTARTS}")
                else:
                    self.assertNotIn("BENCH_K_SETTLE_FROM", e)
                self.assertTrue((out / f"gpu_state_block{b}.txt").exists())
                st = (out / f"gpu_state_block{b}.txt").read_text()
                self.assertIn(f"power_limit_w={lim}.00\nenforced_power_limit_w={lim}.00\n", st)
                self.assertIn("graphics_clock_offset=0\n", st)
                prev = lim
        self.assertEqual(len(changes), K2.changes(K2.schedule()))
        # the retries at their blocks' limits, each after its change settled, and 420 W at the end
        r3, r20 = k.runner_env(f"retry_{ARMS[1]}_rep3"), k.runner_env(f"retry_{BASE}_rep20")
        lim3 = KR.limit_of(3)
        self.assertEqual((r3["BENCH_K_LIMIT"], r3["BENCH_ONLY_TAGS"], r3["BENCH_CRASH_GATE"]), (str(lim3), t1, gate(lim3)))
        self.assertIn("BENCH_K_SETTLE_FROM", r3)
        self.assertEqual((r20["BENCH_K_LIMIT"], r20["BENCH_ONLY_TAGS"]), ("420", t2))
        self.assertIn("BENCH_K_SETTLE_FROM", r20)
        self.assertEqual(k.sets(), [420] + changes + [lim3, 420, 420])
        pw = (out / "power.txt").read_text()
        # every change waited for its lagging enforced limit: two reads of the enforced limit a poll
        self.assertEqual(pw.count("\tset "), len(changes) + 3)
        self.assertNotIn("not read back", pw)
        self.assertEqual(len(re.findall(r"read back after [0-9.]+ s \(2 reads\)", pw)), len(changes) + 2)
        fl = (out / "floor_marks.txt").read_text()
        self.assertEqual(fl.count('"confirmed": true'), 4, fl)
        self.assertEqual((fl.count("floor1: at P8\n"), fl.count("floor2: at P8\n")), (1, 1), fl)
        marks = [x.split(",")[0] for x in (out / "sampler" / "marks.csv").read_text().splitlines()[1:]]
        self.assertEqual(marks, ["floor1__start", "floor1__end", "floor2__start", "floor2__end"])
        self.assertEqual(pw.count("\tfloor1\twait for P8\tat P8"), 1)
        self.assertIn("energy sampler: bench/k_sampler.py on vCPU 11", (out / "env.txt").read_text())
        self.assertIn(f"--require {k.repo}/results/pilot/kload_20000101_000000", k.get("kcontrol.log"))
        self.assertIn("4 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertIn(f"gpu_state.sh --expect-zeroed {ZG} --limit 420", (out / "env.txt").read_text())
        self.restored(k, p, out)

    def test_every_way_out_restores_420_w_after_the_offsets(self):
        sig = {"INT": signal.SIGINT, "TERM": signal.SIGTERM, "HUP": signal.SIGHUP, "PIPE": signal.SIGPIPE}
        cases = [(f"signal {n}", {"b02": "sleep"}, self.when_running, s, 128 + s) for n, s in sig.items()]
        cases += [("a failed crash gate in block 2", {"b02": "gatefail"}, None, None, 2),
                  ("a hang in block 2", {"b02": "hang4"}, None, None, 2),
                  ("no end marker in block 2", {"b02": "neither"}, None, None, 2),
                  ("a failed crash gate in the first capped block after a 420 W block",
                   {f"b{next(b for b, lim, _ in blocks() if b > 2 and lim != 420 and KR.limit_of(b - 1) == 420):02d}":
                    "gatefail"}, None, None, 2)]
        lim2 = KR.limit_of(2)

        def capped_row(k):
            rows = [x.split(",") for run in k.runs() if (run / "sampler" / "state.csv").exists()
                    for x in (run / "sampler" / "state.csv").read_text().splitlines()[1:]]
            return any(r[1:3] == [str(lim2 * 1000)] * 2 for r in rows)

        for name, modes, start, s, rc in cases:
            with self.subTest(name=name):
                k = KDKit()

                def sig_when_capped(proc, s=s, k=k):
                    # the sampler's record shows block 2's limit before the signal
                    TG.wait_until(lambda: capped_row(k), 30)
                    proc.send_signal(s)
                on = start(k, sig_when_capped) if start else None
                p, out = self.drive(k, modes=modes, on_start=on)
                self.assertEqual(p.returncode, rc, p.stderr)
                self.assertFalse((out / "RUN_COMPLETE").exists())
                self.assertIn(next(iter(modes)), k.runs_log())
                self.restored(k, p, out)
                if start:
                    # the energy sampler stopped last: its record, which showed the reduced limit, ends
                    # at 420 W, both ways
                    self.assertTrue(capped_row(k))
                    last = (out / "sampler" / "state.csv").read_text().splitlines()[-1].split(",")
                    self.assertEqual(last[1:3], ["420000", "420000"], name)

    def test_a_driver_killed_outright_leaves_the_sampler_to_set_420_w(self):
        k = KDKit()
        (k.state / "mode_b02").write_text("sleep")
        p = None
        # the driver is killed on purpose: what it left becomes this process's, is stopped, and none may be left
        with Adopted() as adopted:
            try:
                p = TR.run_bounded(["bash", str(k.repo / "bench" / "run_d.sh")], k.env(D_RUN="k1"), 300,
                                   self.when_running(k, lambda proc: proc.kill()))
                self.assertIsNotNone(p)
                self.assertEqual(p.returncode, -signal.SIGKILL)
                out = k.runs()[0]
                self.assertTrue(TG.wait_until(lambda: (out / "SAMPLER_RESTORED").exists(), 60))
                self.assertTrue(TG.wait_until(lambda: k_samplers(k) == [], 30))
            finally:
                # what the killed driver left: its runner's session and its 1 s and 5 s samplers
                stopped, left = adopted.stop()
        self.assertEqual(left, [], "processes the killed driver started are still running")
        self.assertTrue(any("gpu_telemetry.sh" in c for c in stopped), stopped)
        self.assertTrue(any("/proc/pressure/cpu" in c for c in stopped), stopped)
        self.assertEqual(TR.samplers(k.repo / "results") + k_samplers(k), [])
        self.assertEqual((k.get("power_limit"), k.get("enforced")), ("420.00", "420.00"))
        text = (out / "SAMPLER_RESTORED").read_text()
        self.assertIn(KS.OFFSETS_BY_HAND, text)
        self.assertEqual(k.offsets(), "0 0")     # the sampler never sets the offsets
        # and the runner the EXIT trap never reached was told to end
        self.assertTrue(TG.wait_until(lambda: (k.state / "runner_termed").exists(), 10))
        self.assertEqual(k.sets(), [420, K2.schedule()[1][2], 420])

    def test_a_limit_not_restored_writes_power_not_restored_and_exits_3(self):
        k = KDKit()
        # the enforced limit follows the change to 350 W and never the restore's to 420 W
        k.card(never_420="")
        p, out = self.drive(k, modes={"b02": "neither"})
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("WARNING: the power limit was NOT restored to 420 W", p.stderr)
        text = (out / "POWER_NOT_RESTORED").read_text()
        self.assertIn("sudo -k nvidia-smi -i 0 -pl 420 && bash", text)
        self.assertIn("names the limit: enforced_power_limit_w=350 (want 420)", text)
        self.assertFalse((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertFalse((out / "RUN_COMPLETE").exists())
        self.assertEqual(k.offsets(), "100 800")

    def test_a_limit_that_never_follows_stops_the_run_before_its_block(self):
        lim = K2.schedule()[1][2]
        k = KDKit()
        k.card(**{f"never_{lim}": ""}, pstate=2)
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(f"the power limit did not read back as {lim} W", (out / "STOPPED.txt").read_text())
        self.assertNotIn("b02", k.runs_log())
        self.assertEqual(k.sets(), [420] + [lim] * KPW.TRIES + [420])
        self.restored(k, p, out)
        # the card was not at P8 for the floor: recorded so
        self.assertIn("floor1: not at P8 within the wait", (out / "floor_marks.txt").read_text())

    def test_an_expect_after_the_restore_that_hangs_names_nothing_or_names_another_item(self):
        for mode, flag, why in (("gshang", None, "did not finish within"), ("gssilent", None, "exit 1, nothing named"),
                                ("neither", "nvs_restore_breaks_fan", "fan_control_state=1 (want 0)")):
            with self.subTest(mode=mode, flag=flag):
                k = KDKit()
                if flag:
                    k.card(**{flag: ""})
                p, out = self.drive(k, modes={"b02": mode})
                self.assertEqual(p.returncode, 3, p.stderr)
                self.assertTrue((out / "OFFSETS_NOT_RESTORED").exists())
                self.assertIn(why, (out / "OFFSETS_NOT_RESTORED").read_text())
                self.assertFalse((out / "POWER_NOT_RESTORED").exists())
                self.assertEqual((k.get("power_limit"), k.get("enforced")), ("420.00", "420.00"))
                self.assertFalse((out / "RUN_COMPLETE").exists())
        # an --expect that named the limit and then did not finish: both markers
        k = KDKit()
        p, out = self.drive(k, modes={"b02": "gsnamedhang"})
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertTrue((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertIn("did not finish within", (out / "OFFSETS_NOT_RESTORED").read_text())
        self.assertIn("names the limit: enforced_power_limit_w=420", (out / "POWER_NOT_RESTORED").read_text())

    def test_the_limit_is_restored_after_a_failed_offsets_restore(self):
        k = KDKit()
        k.card(nvs_restore_fails="")
        p, out = self.drive(k, modes={"b02": "sleep"}, on_start=self.when_running(k, lambda pr: pr.terminate()))
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertTrue((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertFalse((out / "POWER_NOT_RESTORED").exists())
        self.assertEqual((k.get("power_limit"), k.get("enforced")), ("420.00", "420.00"))
        self.assertIn("graphics_clock_offset=0 (want 100)", (out / "OFFSETS_NOT_RESTORED").read_text())

    def test_a_stalled_or_gone_sampler_stops_the_run(self):
        for sig, why in ((signal.SIGSTOP, "the energy sampler wrote no line of its 1 s record for 2 s"),
                         (signal.SIGKILL, "the energy sampler is gone")):
            with self.subTest(why=why):
                k = KDKit()
                # without the watch the driver would wait on the sleeping runner: a failure, not a timeout
                self.limit = 90

                def then(proc, sig=sig, k=k):
                    out = TG.wait_until(lambda: k.runs(), 5) and k.runs()[0]
                    OWNS.send(*(out / ".pids" / "ksampler").read_text().split()[:2], sig)
                p, out = self.drive(k, modes={"b02": "sleep"}, on_start=self.when_running(k, then))
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(why, (out / "STOPPED.txt").read_text())
                self.assertEqual((k.get("power_limit"), k.get("enforced")), ("420.00", "420.00"))
                self.assertFalse((out / "POWER_NOT_RESTORED").exists())

    def test_the_limit_is_not_set_while_a_server_of_the_run_lives(self):
        k = KDKit()
        # the fake runner records the orphaned server as the runner records each server it starts (BENCH_OWNED);
        # the driver refuses the limit while it lives and its cleanup ends it from that record
        p, out = self.drive(k, modes={"b01": "orphan"})
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("a llama-server of this run is alive; the limit is set only with none",
                      (out / "STOPPED.txt").read_text())
        self.assertNotIn("b02", k.runs_log())
        self.assertNotIn(K2.schedule()[1][2], k.sets())
        self.restored(k, p, out)
        # the orphaned server, which the runner recorded, was ended by the driver's cleanup from that record:
        # nothing of it was left for drive to stop
        self.assertFalse(any("llama-server orphan" in c for c in self.drive_stopped), self.drive_stopped)
        self.assertIsNone(OWNS.identity(int((k.state / "orphan_pid").read_text())))

    def test_the_preflight_refuses_before_anything_is_set(self):
        k = KDKit()
        k.card(sudo_fails="")
        p, out = self.drive(k)
        self.refused(k, p, out, "nvidia-smi may not run under sudo without a password")
        k = KDKit()
        k.card(power_limit="420.00", enforced="280.00", never_420="")
        p, out = self.drive(k)
        self.refused(k, p, out, "the power limit cannot be set and read as Phase K needs")
        k = KDKit()
        (k.state / "kcontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the load pilot's control does not let Phase K run: the pilot stopped")
        # the seed typed in the driver must be the planning script's
        k = KDKit()
        f = k.repo / "bench" / "run_d.sh"
        f.write_text(f.read_text().replace(f"  k1) SEED={K2.SEED}\n", f"  k1) SEED={K2.SEED + 1}\n"))
        k.commit("another seed")
        p, out = self.drive(k)
        self.refused(k, p, out, "k1's seed, arms and blocks here are not analysis/k2_predictions.py's")

    def test_the_addenda_guard_is_narrowed_to_a_requests_limit_and_the_hang(self):
        for text, refused in (("A request unanswered within 150 s while its server lives is a hang.", True),
                              ("Requests time out after 90 s.", True), ("The hang is now 200 seconds.", True),
                              ("The runner waits 10 s for a mark.", True), ("Each request gives up after 60 s.", True),
                              ("A timeout of 30 s applies.", True),
                              ("After a change of the limit the card settles for 300 s at most.", False),
                              ("The enforced limit is read every 0.5 s for up to 15 s a try at 250 W.", False)):
            with self.subTest(text=text):
                k = KDKit()
                k.card(sudo_fails="")
                k.edit_reg(lambda r: add_to_phase_k(r, f"\n### Addendum to Phase K\n\n{text}\n"))
                p, out = self.drive(k)
                why = ("an addendum to Phase K gives a number of seconds in a sentence about a request's limit"
                       if refused else "nvidia-smi may not run under sudo without a password")
                self.refused(k, p, out, why)

    def test_the_pilot_at_each_limit_descending_keeps_no_trace(self):
        k = KDKit()
        # Phase K needs neither the old first file nor its check file
        old = k.repo / "models" / "UD-IQ4_XS" / TM.OLD_NAME
        old.unlink()
        Path(f"{old}.sha256ok").unlink()
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-k1")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue(out.name.startswith("kload_"))
        self.assertEqual([x.split()[0] for x in k.runs_log().splitlines()], [f"k1_{lim}" for lim in LIMITS])
        for lim in LIMITS:
            e = k.runner_env(f"k1_{lim}")
            self.assertEqual((e["BENCH_ARMS"], e["BENCH_K_LIMIT"], e["BENCH_LOAD_PILOT"], e["BENCH_CRASH_GATE"]),
                             (",".join(ARMS), str(lim), "on", gate(lim)))
            self.assertNotIn("BENCH_K_SETTLE_FROM", e)
        self.assertEqual(k.sets(), [420] + CAPPED + [420, 420])
        self.assertIn(f"k_control bench/k_control.py --mechanism {out}", k.get("kcontrol.log"))
        for gone in ("sampler", "power.txt", "sampler.console"):
            self.assertFalse((out / gone).exists(), gone)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertEqual((k.get("power_limit"), k.get("enforced")), ("420.00", "420.00"))
        self.assertEqual(k.offsets(), "100 800")



# ---- the second review of 41940f7 -------------------------------------------------------------
class TheTrapKilledMidRestore(unittest.TestCase):
    """R1 (a), (b): the driver killed while its EXIT trap's restore hangs, after the trap stopped the
    runner and its server: the marker was written first, and the sampler continues and ends both."""

    def test_the_marker_stays_and_the_stopped_runner_and_server_are_ended(self):
        k = KDKit()
        (k.state / "mode_b02").write_text("server")

        def go(proc):
            TG.wait_until(lambda: (k.state / "runner_running").exists() and (k.state / "server_pid").exists(), 300)
            (k.state / "pl_hang_420_once").write_text("")
            proc.send_signal(signal.SIGTERM)
            # the restore's set of 420 W hangs (the flag taken), the trap waiting on it
            TG.wait_until(lambda: not (k.state / "pl_hang_420_once").exists(), 60)
            time.sleep(0.5)
            proc.kill()
        # the driver is killed on purpose: what it left becomes this process's, is stopped, and none may be left
        with Adopted() as adopted:
            try:
                p = TR.run_bounded(["bash", str(k.repo / "bench" / "run_d.sh")], k.env(D_RUN="k1"), 300, go)
                self.assertIsNotNone(p)
                self.assertEqual(p.returncode, -signal.SIGKILL)
                out = k.runs()[0]
                self.assertTrue(TG.wait_until(lambda: (out / "SAMPLER_RESTORED").exists(), 60))
                self.assertTrue((out / "POWER_NOT_RESTORED").exists())
                self.assertIn("the restore of 420 W began and did not finish",
                              (out / "POWER_NOT_RESTORED").read_text())
                # stopped by the trap, continued and terminated by the sampler
                self.assertTrue(TG.wait_until(lambda: (k.state / "runner_termed").exists(), 30))
                self.assertTrue(TG.wait_until(lambda: (k.state / "server_termed").exists(), 30))
                self.assertEqual(k.get("power_limit"), "420.00")
            finally:
                stopped, left = adopted.stop()
        self.assertEqual(left, [], "processes the killed driver started are still running")
        # and they were found: the pressure sampler at least, which the trap never reaches
        self.assertTrue(any("/proc/pressure/cpu" in c for c in stopped), stopped)
        self.assertEqual(TR.samplers(k.repo / "results") + k_samplers(k), [])


K_SET_ALONE = """set -u
OUT=@OUT@
die() { echo "DIED $*"; exit 2; }
samplers_alive() { die "the energy sampler died ($1)"; }
run_servers() { :; }
k_state() { :; }
"""


class TheAdoptedReaper(unittest.TestCase):
    """Adopted reaps an orphan that ended, even one it first saw as its own child, and never a child this
    process forked: those report their own exit codes to their Popen."""

    def test_an_orphan_born_and_ended_between_two_looks_is_reaped_and_popens_keep_their_codes(self):
        d = TG.scratch()
        pidf = d / "orphan.pid"
        # one look a second: the orphan is born, orphaned and ended before the first
        with Adopted(interval=1.0) as adopted:
            # a session leader that leaves a sleep in its session and exits at once
            lead = subprocess.Popen(["sh", "-c", f'sleep 0.3 & echo $! > {pidf}'], start_new_session=True)
            self.assertEqual(lead.wait(10), 0)
            own = subprocess.Popen(["sh", "-c", "sleep 0.5; exit 7"], start_new_session=True)
            mine = subprocess.Popen(["sh", "-c", "sleep 0.5; exit 9"])
            orphan = int(pidf.read_text())
            time.sleep(3)
            # the Popens' children: never reaped by the thread, so each gives its own code
            self.assertEqual((own.wait(10), mine.wait(10)), (7, 9))
            gone = not Path(f"/proc/{orphan}").exists()
            adopted.stop()
        self.assertTrue(gone, "the orphan, first seen as this process's child, was left a zombie")

    def test_only_a_process_the_test_names_in_keep_is_spared(self):
        d = TG.scratch()
        pidf = d / "orphan.pid"
        keep: list[int] = []
        with Adopted(keep=keep) as adopted:
            # the test's own, in a session of its own, with a child below it, named after the span opened
            own = subprocess.Popen(["sh", "-c", "sleep 60 & wait"], start_new_session=True)
            keep.append(own.pid)
            # also the test's own, also in a session of its own, but not named: stopped
            other = subprocess.Popen(["sh", "-c", "sleep 61 & wait"], start_new_session=True)
            # an orphan leading a session of its own, never seen below another parent
            lead = subprocess.Popen(["sh", "-c", f"setsid sleep 62 & echo $! > {pidf}"])
            self.assertEqual(lead.wait(10), 0)
            orphan = int(pidf.read_text())
            stopped, left = adopted.stop()
        try:
            self.assertEqual(left, [])
            self.assertIn(orphan, adopted.stopped, stopped)
            self.assertNotIn(own.pid, adopted.stopped, stopped)
            self.assertFalse(Path(f"/proc/{orphan}").exists() and "Z" not in Path(f"/proc/{orphan}/stat").read_text(),
                             "the orphan the test did not start was left")
            self.assertIn(other.pid, adopted.stopped, "a process the test did not name was spared")
            self.assertIsNone(own.poll(), "the process the test named was stopped")
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(own.pid, signal.SIGKILL)
            own.wait()

    def test_what_ends_within_the_grace_is_not_stopped(self):
        d = TG.scratch()
        pidf = d / "pids"
        with Adopted() as adopted:
            lead = subprocess.Popen(["sh", "-c", f"setsid sleep 0.5 & a=$!; setsid sleep 60 & echo $a $! > {pidf}"])
            self.assertEqual(lead.wait(10), 0)
            ending, staying = (int(x) for x in pidf.read_text().split())
            stopped, left = adopted.stop(grace=3.0)
        self.assertEqual(left, [])
        self.assertEqual(sorted(adopted.stopped), [staying], adopted.stopped)
        self.assertEqual(stopped, ["sleep 60"])
        self.assertNotIn(ending, adopted.stopped)

    def test_a_popen_not_yet_waited_for_keeps_its_returncode(self):
        with Adopted() as adopted:
            ended = subprocess.Popen(["sh", "-c", "exit 7"])
            running = subprocess.Popen(["sleep", "60"])
            # the first has ended, unreaped, before stop(); the reaper has had time to look at it
            self.assertTrue(TG.wait_until(lambda: (stat(ended.pid) or ["Z"])[0] == "Z", 10))
            time.sleep(0.2)
            stopped, left = adopted.stop()
        self.assertEqual(left, [])
        self.assertIn("sleep 60", stopped)
        # each Popen reaps its own child, with its real code
        self.assertEqual((ended.wait(10), running.wait(10)), (7, -signal.SIGKILL))

    def test_a_span_left_by_an_exception_stops_what_is_left(self):
        d = TG.scratch()
        pidf = d / "orphan.pid"
        with self.assertRaisesRegex(RuntimeError, "mid-span"):
            with Adopted() as adopted:
                lead = subprocess.Popen(["sh", "-c", f"setsid sleep 60 & echo $! > {pidf}"])
                self.assertEqual(lead.wait(10), 0)
                raise RuntimeError("mid-span")
        orphan = int(pidf.read_text())
        self.assertIn(orphan, adopted.stopped)
        self.assertEqual(adopted.stopped_at_exit[1], [])
        self.assertFalse((stat(orphan) or ["Z"])[0] != "Z", "the orphan outlived the span")

    def test_a_span_that_cannot_bind_its_mark_leaves_nothing_open(self):
        libc = ctypes.CDLL(None, use_errno=True)

        def flag():
            v = ctypes.c_int()
            libc.prctl(Adopted.PR_GET_CHILD_SUBREAPER, ctypes.byref(v), 0, 0, 0)
            return v.value
        was = flag()
        with mock.patch("tests.descent.socket.socket.bind", side_effect=OSError("bind refused")):
            with self.assertRaisesRegex(OSError, "bind refused"):
                Adopted().__enter__()
        self.assertEqual((flag(), Adopted._spans, Adopted._mark), (was, 0, None))
        self.assertFalse(holds_mark(os.getpid()))

    def test_a_fork_inside_a_span_does_not_keep_the_mark(self):
        r, w = os.pipe()
        keep: list[int] = []
        with Adopted(keep=keep) as span:
            child = os.fork()
            if child == 0:
                # the child holds the pipe until the parent closes it: alive while the span ends
                os.close(w)
                os.read(r, 1)
                os._exit(0)
            os.close(r)
            # the test's own child, alive past the span's end
            keep.append(child)
            span.stop()
        try:
            self.assertFalse(holds_mark(os.getpid()), "a forked child kept the mark of a span that ended")
            # and the next span binds it again
            with Adopted() as again:
                self.assertTrue(holds_mark(os.getpid()))
                again.stop()
        finally:
            os.close(w)
            os.waitpid(child, 0)

    def test_a_span_from_another_thread_is_refused_while_one_is_open(self):
        got = []

        def other():
            try:
                with Adopted():
                    got.append("opened")
            except RuntimeError as e:
                got.append(str(e))
        with Adopted() as span:
            t = threading.Thread(target=other)
            t.start()
            t.join(30)
            span.stop()
        self.assertEqual(got, ["a span of Adopted is open in another thread of this process"])

    def test_an_orphan_leading_its_own_session_born_and_ended_between_two_looks_is_reaped(self):
        d = TG.scratch()
        pidf = d / "orphan.pid"
        with Adopted(interval=1.0) as adopted:
            lead = subprocess.Popen(["sh", "-c", f"setsid sleep 0.3 & echo $! > {pidf}"])
            self.assertEqual(lead.wait(10), 0)
            orphan = int(pidf.read_text())
            time.sleep(3)
            gone = not Path(f"/proc/{orphan}").exists()
            adopted.stop()
        self.assertTrue(gone, "an orphan in a session of its own, first seen as this process's child, stayed a zombie")

    def test_a_reaper_that_ended_early_is_listed_as_left(self):
        with Adopted() as adopted:
            with mock.patch("tests.descent.stat", side_effect=RuntimeError("the reaper's look failed")):
                q = subprocess.Popen(["sleep", "1"])
                self.assertTrue(TG.wait_until(lambda: not adopted.reaper.is_alive(), 10))
            q.wait()
            _, left = adopted.stop()
        self.assertIn("the reaper ended early: RuntimeError(\"the reaper's look failed\")", left)

    def test_the_mark_is_held_while_a_span_is_open_and_only_then(self):
        me = os.getpid()
        self.assertFalse(holds_mark(me))
        with Adopted() as outer:
            with Adopted() as inner:
                self.assertTrue(holds_mark(me))
                inner.stop()
            # the outer span is still open
            self.assertTrue(holds_mark(me))
            outer.stop()
        self.assertFalse(holds_mark(me))

    def test_the_mark_is_found_without_reading_the_socket_table(self):
        # a read of /proc/net/unix that skipped the mark's line, as one in pages does while sockets churn
        real = Path.read_text

        def read_text(path, *a, **kw):
            text = real(path, *a, **kw)
            return text.splitlines(keepends=True)[0] if str(path) == "/proc/net/unix" else text
        with Adopted() as span, mock.patch.object(Path, "read_text", read_text), \
                mock.patch("tests.descent.os.getppid", return_value=os.getpid()):
            found = adopted_ancestor()
            span.stop()
        self.assertEqual(found, os.getpid())

    def test_a_signal_reaches_only_a_process_below_this_one(self):
        q = subprocess.Popen(["sleep", "60"])
        try:
            signal_descendant(q.pid, 0)
            with self.assertRaisesRegex(AssertionError, "is not below this process"):
                signal_descendant(os.getppid(), 0)
        finally:
            q.kill()
            q.wait()


class TheModuleAloneLeavesNoScratch(unittest.TestCase):
    """This module's kits are other modules'; run alone, it still removes their scratch directories."""

    def test_a_class_run_alone_leaves_none(self):
        t = TG.scratch()
        tmp = t / "tmp"
        tmp.mkdir()
        p = subprocess.run([sys.executable, "-B", "-m", "unittest", "tests.test_phase_k.TheAdoptedReaper"], cwd=ROOT,
                           env=dict(os.environ, TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1"), capture_output=True,
                           text=True, timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        self.assertEqual(sorted(x.name for x in tmp.iterdir()), [])


class TheTrapKilledInTheOffsetsRestore(unittest.TestCase):
    """The marker at the EXIT trap's start: the driver killed while the offsets' restore hangs, before
    the limit's restore began, leaves POWER_NOT_RESTORED."""

    def test_the_marker_is_there_before_the_offsets_restore(self):
        k = KDKit()
        (k.state / "mode_b02").write_text("sleep")

        def go(proc):
            TG.wait_until(lambda: (k.state / "runner_running").exists(), 300)
            (k.state / "nvs_restore_hangs").write_text("")
            proc.send_signal(signal.SIGTERM)
            TG.wait_until(lambda: (k.state / "nvs_restore_hanging").exists(), 60)
            proc.kill()
        # the driver is killed on purpose, so what it started and would have stopped is left: its 1 s GPU
        # sampler and 5 s pressure sampler, each in a session of its own. They become this process's
        # children, are stopped from here, and none may be left.
        with Adopted() as adopted:
            try:
                p = TR.run_bounded(["bash", str(k.repo / "bench" / "run_d.sh")], k.env(D_RUN="k1"), 300, go)
                self.assertIsNotNone(p)
                self.assertEqual(p.returncode, -signal.SIGKILL)
                out = k.runs()[0]
                # the limit's restore never began: the marker is the trap's own
                self.assertNotIn("\trestore\tset 420 W", (out / "power.txt").read_text())
                self.assertTrue((out / "POWER_NOT_RESTORED").exists())
                self.assertIn("the restore of 420 W began and did not finish",
                              (out / "POWER_NOT_RESTORED").read_text())
                # the sampler sets 420 W all the same, and says so beside it
                self.assertTrue(TG.wait_until(lambda: (out / "SAMPLER_RESTORED").exists(), 60))
            finally:
                stopped, left = adopted.stop()
        self.assertEqual(left, [], "processes the killed driver started are still running")
        # and they were found: the two samplers the killed driver left
        self.assertTrue(any("gpu_telemetry.sh" in c for c in stopped), stopped)
        self.assertTrue(any("/proc/pressure/cpu" in c for c in stopped), stopped)
        self.assertEqual(TR.samplers(k.repo / "results") + k_samplers(k), [])


class TheSetChecksTheSamplers(unittest.TestCase):
    """R1 (c): k_set checks the samplers before it changes the limit."""

    def test_a_dead_sampler_stops_the_set_before_it_runs(self):
        src = (ROOT / "bench" / "run_d.sh").read_text()
        body = src[src.index("k_set() {"):src.index("\n}\n", src.index("k_set() {")) + 3]
        t = TG.scratch()
        b = t / "bin"
        b.mkdir()
        (b / "python3").write_text(f'#!/bin/bash\necho "$*" >> {t}/sets.log\necho t_set=1.0\n')
        (b / "python3").chmod(0o755)
        p = subprocess.run(["bash", "-c", K_SET_ALONE.replace("@OUT@", str(t)) + body + "\nk_set 350 block2\necho SET\n"],
                           env={"PATH": f"{b}:/usr/bin:/bin"}, capture_output=True, text=True, timeout=60)
        self.assertIn("DIED the energy sampler died (before setting 350 W (block2))", p.stdout)
        self.assertNotIn("SET", p.stdout.replace("SETTING", ""))
        self.assertFalse((t / "sets.log").exists())


class TheRestoreWithAStuckServer(unittest.TestCase):
    """R2: the restore reads the servers again while one is not stopped; one stuck in an uninterruptible
    call is recorded and the limit set all the same; a refusal is retried once the servers are ended."""

    limit = 600
    RUN = "k1"

    def test_a_server_in_d_then_stopped_and_one_that_stays_in_d(self):
        clk = Clock()
        for seq, want, stuck in (([[(7, "D")], [(7, "D")], [(7, "T")]], [(7, "T")], False),
                                 ([[(7, "D")]] * 100, [(7, "D")], True),
                                 ([[(7, "R")]] * 100, [(7, "R")], False)):
            with self.subTest(seq=seq[0], last=seq[-1]):
                reads = iter(seq[1:])
                log = []
                got = KPW.restorable(Path("/nonexistent"), seq[0], "restore", log, sleep=clk.sleep, clock=clk,
                                     read=lambda: next(reads))
                self.assertEqual(got, want)
                self.assertEqual(any("still in an uninterruptible call" in x for x in log), stuck)
        # the command line: a server stuck in D is no refusal of the restore, a running one is
        run = TG.scratch() / "run"
        run.mkdir()
        for state, refused in (("D", False), ("R", True)):
            with self.subTest(state=state):
                setter = mock.Mock(return_value={"ok": True, "tries": 1, "seconds": 0.1, "reads": 1, "t_set": 5.0})
                with mock.patch.object(KPW, "run_servers", return_value=[(7, state)]), \
                        mock.patch.object(KPW, "restorable", side_effect=lambda r, a, *x, **y: a), \
                        mock.patch.object(KPW, "set_and_wait", setter), \
                        mock.patch.object(KPW.k_nvml, "open_card", return_value=(None, "fake")), \
                        contextlib.redirect_stdout(open(os.devnull, "w")), \
                        contextlib.redirect_stderr(open(os.devnull, "w")):
                    rc = KPW.main(["set", "420", "--run", str(run), "--label", "restore", "--restore"])
                self.assertEqual((rc, setter.called), (2, False) if refused else (0, True))

    def test_the_drivers_restore_runs_again_once_the_servers_are_ended(self):
        k = KDKit()
        # what the driver leaves, drive stops from below
        p, out = TheDriverRunsK1.drive(self, k, modes={"b02": "fakesrv"})
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("set 420 W refused: a server of this run is alive", (out / "power.txt").read_text())
        self.assertIn("the limit's restore was refused for a server of the run; again, with the servers ended",
                      (out / "offsets.txt").read_text())
        self.assertFalse((out / "POWER_NOT_RESTORED").exists())
        self.assertEqual((k.get("power_limit"), k.get("enforced")), ("420.00", "420.00"))


class TheUnmadeReads(unittest.TestCase):
    """A reading of the limit that could not be made is made again, three times at most; the arm-run
    with one does not count; one that never comes stops the run."""

    def test_made_on_a_later_try_and_never_made(self):
        k = KKit()
        (k.state / "kpower_unmade").write_text("1")
        k.start_sampler()
        try:
            p = k.run(BENCH_ARMS=BASE, BENCH_ONLY_TAGS=k.tags(1)[0])
        finally:
            k.stop_sampler()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r0 = k.kside(BASE)["limit_reads"][0]
        self.assertEqual((r0["returncode"], len(r0["failed_reads"]), r0["ok"]), (0, 1, False))
        self.assertIn("a reading of the limit around the arm-run was not the block's limit in all three readings",
                      k.window(BASE)["why"])
        k = KKit()
        (k.state / "kpower_unmade").write_text("9")
        k.start_sampler()
        try:
            p = k.run(BENCH_ARMS=BASE, BENCH_ONLY_TAGS=k.tags(1)[0])
        finally:
            k.stop_sampler()
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        self.assertTrue((k.out / "LIMIT_CHANGED.json").exists())


class TheWindowsByTheSchedule(unittest.TestCase):
    """windows(): each record held to its block's limit from the schedule and to its own directory."""

    def run_dir(self, kside: dict, smp: dict, d: str) -> Path:
        run = TG.scratch() / "run"
        (run / "sampler").mkdir(parents=True)
        (run / "sampler" / "field186.csv").write_text(
            "t_before,t_after,mw,nvml_us,changed,mark\n"
            + "".join(f"{t:.6f},{t:.6f},{int(w * 1000)},1,{int(c)},\n" for t, w, c, _ in smp["field"]))
        (run / "sampler" / "state.csv").write_text(
            KS.STATE_HEAD + "\n" + "".join(f"{r['t']:.6f},0,{int(r['enforced_mw'])},0,0,0,70,60,2,0,5\n"
                                           for r in smp["state"]))
        (run / "sampler" / "marks.csv").write_text(
            KS.MARKS_HEAD + "\n" + "".join(f"{lb},{x['t_before']:.6f},{x['t_after']:.6f},{int(x['mj'])},"
                                           f"{'' if x.get('field_mw') is None else int(x['field_mw'])},"
                                           f"{'' if x.get('field_t_mid') is None else format(x['field_t_mid'], '.6f')},\n"
                                           for lb, xs in smp["marks"].items() for x in xs))
        (run / d / "k").mkdir(parents=True)
        (run / d / "k" / f"{kside['arm']}__rep0.json").write_text(json.dumps(kside))
        return run

    def test_the_blocks_limit_and_the_records_directory(self):
        lim = KR.limit_of(2)
        k, smp = synthetic(lim, label="b02")
        self.assertEqual(KR.windows(self.run_dir(k, smp, "b02"))[0]["why"], [])
        bad = dict(k, limit=420)
        self.assertIn(f"the runner's record names 420 W, not the block's {lim} W",
                      KR.windows(self.run_dir(bad, smp, "b02"))[0]["why"])
        self.assertIn("the runner's record names the directory 'b02', not 'b03'",
                      KR.windows(self.run_dir(k, smp, "b03"))[0]["why"])


if __name__ == "__main__":
    unittest.main()
