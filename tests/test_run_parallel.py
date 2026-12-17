"""tests/run_parallel.py: its verdict both ways, what each class's process is given, and what it kills.

Each test copies the runner into a tree of its own whose tests/ holds only the probes written here,
runs it there and reads its last lines: OK only when every probe passed, and FAILED, with the class
named, for a failure, an error, a crash, a module that does not import and a count of tests run that
differs from the count discovered. Two probes serve the same fixed port at once, each in its own
network namespace; one reads a file made unreadable, which must stay unreadable; one leaves an
orphan that ends, which must be reaped.

The runner under test runs only inside an outer user, network and PID namespace the test makes, with
an outsider in it: a sleep the runner did not start, which must outlive every run; a runner made to
kill every process it sees kills the outsider and no process on the host.

What the runner kills: a process a class leaves, one that ignores SIGTERM, is gone after the run (a
fifo it holds open reads as closed) and is named by its pid in the namespace; a class that runs past
the timeout is gone with its namespace, and so is a class of a run stopped with SIGINT, SIGTERM,
SIGHUP or SIGKILL. With --kill-child taken out, the runner says the namespace's first process
did not end. Where `unshare` fails, is missing or does not isolate, or the run's directory would be on
a tmpfs, the runner refuses and no class runs. A class ends when its runner does, by the pipe only the
runner holds with no setpriv, and by setpriv's parent-death signal with the pipe held open; a setpriv
on PATH is not the one run.
"""
from __future__ import annotations

import functools
import importlib.util
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "tests" / "run_parallel.py"

PASS = '''
import unittest
class Passes(unittest.TestCase):
    def test_a(self):
        pass
    def test_b(self):
        pass
    @unittest.skip("a skip is counted, not failed")
    def test_c(self):
        pass
'''
PORT = '''
import socket, time, unittest
class TakesThePort@N@(unittest.TestCase):
    def test_serves_18131_for_a_while(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 18131))
            s.listen()
            with socket.create_connection(("127.0.0.1", 18131), timeout=5):
                s.accept()[0].close()
            time.sleep(1.5)
'''
UNREADABLE = '''
import os, tempfile, unittest
class StaysUnreadable(unittest.TestCase):
    def test_a_file_without_read_permission_cannot_be_read(self):
        fd, f = tempfile.mkstemp()
        os.close(fd)
        os.chmod(f, 0)
        with self.assertRaises(PermissionError):
            open(f).read()
    def test_its_tmpdir_is_its_own(self):
        self.assertIn("/u-", os.environ["TMPDIR"])
'''
REAPS = '''
import os, subprocess, time, unittest
class ReapsAnOrphan(unittest.TestCase):
    def test_an_orphan_that_ends_is_gone_soon_after(self):
        pid = int(subprocess.run(["sh", "-c", "sleep 0.2 >/dev/null 2>&1 & echo $!"], capture_output=True,
                                 text=True).stdout)
        deadline = time.monotonic() + 10
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            self.assertLess(time.monotonic(), deadline, "an orphan that ended stayed a zombie")
            time.sleep(0.05)
'''
FAIL = '''
import unittest
class Fails(unittest.TestCase):
    def test_fails(self):
        self.assertEqual(1, 2)
'''
ERROR = '''
import unittest
class Errs(unittest.TestCase):
    def test_raises(self):
        raise RuntimeError("an error, not a failure")
'''
CRASH = '''
import os, unittest
class Crashes(unittest.TestCase):
    def test_takes_the_process_down(self):
        os._exit(7)
'''
BROKEN = '''
import a_module_that_does_not_exist
'''
# a process that ignores SIGTERM, holds the fifo's write end, writes its pid in the namespace and sleeps
LEAVES = '''
import os, subprocess, sys, time, unittest
CODE = """import os, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
fd = os.open(@FIFO@, os.O_WRONLY)
os.write(fd, b"s")
open(@PIDFILE@ + ".tmp", "w").write(str(os.getpid()))
os.rename(@PIDFILE@ + ".tmp", @PIDFILE@)
time.sleep(300)
"""
class LeavesAProcess(unittest.TestCase):
    def test_starts_a_process_that_ignores_sigterm_and_outlives_it(self):
        subprocess.Popen([sys.executable, "-c", CODE], start_new_session=True)
        deadline = time.monotonic() + 30
        while not os.path.exists(@PIDFILE@):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)
'''
# holds the fifo's write end itself and sleeps past the runner's timeout
HANGS = '''
import os, time, unittest
class Hangs(unittest.TestCase):
    def test_sleeps(self):
        self.fd = os.open(@FIFO@, os.O_WRONLY)
        os.write(self.fd, b"h")
        time.sleep(@SLEEP@)
'''
MARKER = '''
import unittest
from pathlib import Path
class RunsAtAll(unittest.TestCase):
    def test_leaves_a_mark(self):
        (Path(__file__).resolve().parents[1] / "a-class-ran").write_text("")
'''
KILL = """def kill(pidfd: int) -> None:
    try:
        signal.pidfd_send_signal(pidfd, signal.SIGKILL)
    except ProcessLookupError:
        pass
"""
KILL_ALL = """def kill(pidfd: int) -> None:
    for d in os.listdir("/proc"):
        if d.isdigit() and int(d) not in (1, os.getpid()):
            try:
                os.kill(int(d), signal.SIGKILL)
            except OSError:
                pass
"""
# a class started by hand, Hangs, with the runner's two ways to end it taken one at a time: "runner-ends"
# starts it with no setpriv and closes the pipe only this script holds, as the runner's exit would;
# "launcher-killed" starts it under setpriv from a launcher that is then SIGKILLed while this script holds
# the pipe open. Prints whether the class started, whether it ended (the fifo it holds read as closed),
# and in "runner-ends" how its first process exited.
TWO_WAYS = r"""
import os, subprocess, sys, time
sys.path.insert(0, sys.argv[1])
import run_parallel as R
tests, mode, d = sys.argv[1], sys.argv[2], sys.argv[3]
os.mkfifo(d + "/fifo")
rd = os.open(d + "/fifo", os.O_RDONLY | os.O_NONBLOCK)
alive, w = os.pipe()
life_r, life_w = os.pipe()
cls = [sys.executable, "-B", tests + "/run_parallel.py", "--unit", "tests.test_hangs.Hangs", d + "/result.json",
       str(life_w), str(alive), R.identity()]
unshare = R.shutil.which("unshare")
if mode == "runner-ends":
    q = subprocess.Popen([unshare, *R.UNSHARE_FLAGS, *cls], pass_fds=(life_w, alive), stderr=subprocess.PIPE,
                         text=True)
else:
    q = subprocess.Popen([sys.executable, "-c", "import subprocess, sys; subprocess.run(sys.argv[3:], "
                          "pass_fds=(int(sys.argv[1]), int(sys.argv[2])))", str(life_w), str(alive),
                          *R.class_argv(R.SETPRIV, unshare), *cls], pass_fds=(life_w, alive))
os.close(life_w)
os.close(alive)
started, end = False, time.monotonic() + 60
while not started and time.monotonic() < end:
    try:
        started = os.read(rd, 1) == b"h"
    except BlockingIOError:
        time.sleep(0.05)
print("STARTED", started, flush=True)
if mode == "runner-ends":
    os.close(w)
else:
    q.kill()
ended, end = False, time.monotonic() + 15
while not ended and time.monotonic() < end:
    try:
        ended = os.read(rd, 64) == b""
    except BlockingIOError:
        time.sleep(0.05)
print("ENDED" if ended else "HELD", flush=True)
if mode == "runner-ends":
    try:
        q.wait(15)
        print("RC", q.returncode, q.stderr.read().strip().splitlines()[-1:], flush=True)
    except subprocess.TimeoutExpired:
        print("RC none", flush=True)
"""
# a setpriv that leaves a mark and runs the real one
STUB_SETPRIV = '#!/bin/sh\ntouch "$RP_STUB_MARK"\nexec /usr/bin/setpriv "$@"\n'
STUB_FAILS = "#!/bin/sh\necho 'unshare: unshare failed: Operation not permitted' >&2\nexit 1\n"
# runs the command with every option dropped: no namespace at all
STUB_UNISOLATED = '#!/bin/sh\nwhile [ "${1#-}" != "$1" ]; do shift; done\nexec "$@"\n'


# the runner under test runs only in an outer user, network and PID namespace of the test's own, never
# on the host: if a change made it kill what it should not, the harm stops at that namespace
OUTER = ("/usr/bin/unshare", "--map-current-user", "--net", "--pid", "--fork", "--kill-child", "--mount-proc")
# the outer namespace's first process: refuses unless it is PID 1 with a /proc of its own; starts the
# outsider, a sleep the runner did not start; runs the runner, passing on the signals the tests send it
# (USR1 as INT, USR2 as TERM, HUP as HUP, ALRM as KILL); and says whether the outsider outlived the run
OUTER_SH = r"""
for d in /proc/[0-9]*; do [ "$d" = /proc/1 ] || { echo "OUTER: /proc is not this namespace's own" >&2; exit 99; }; done
[ $$ = 1 ] || { echo "OUTER: not PID 1" >&2; exit 99; }
"$RP_SLEEP" 300 & S=$!
"$@" & R=$!
trap 'kill -INT $R' USR1
trap 'kill -TERM $R' USR2
trap 'kill -HUP $R' HUP
trap 'kill -KILL $R' ALRM
while :; do wait $R; rc=$?; kill -0 $R 2>/dev/null || break; done
st=
read -r _ _ st _ 2>/dev/null </proc/$S/stat
if [ -n "$st" ] && [ "$st" != Z ]; then echo "OUTSIDER alive" >&2; else echo "OUTSIDER gone" >&2; fi
# held open until the test has looked, so that the end of this namespace does not end what the runner left
if [ -n "$RP_HOLD" ]; then read -r _ <"$RP_HOLD"; fi
exit $rc
"""
FORWARD = {"SIGINT": signal.SIGUSR1, "SIGTERM": signal.SIGUSR2, "SIGHUP": signal.SIGHUP, "SIGKILL": signal.SIGALRM}
SLEEP = shutil.which("sleep") or "/bin/sleep"


def outer(cmd: list[str]) -> list[str]:
    return [*OUTER, "/bin/sh", "-c", OUTER_SH, "sh", *cmd]


@functools.cache
def userns_permitted() -> bool:
    """Whether the outer namespace can be made here, and a class's inside it; asked of `unshare` itself,
    not of the runner under test, so that a broken runner fails its tests instead of skipping them."""
    try:
        p = subprocess.run([*OUTER, *OUTER, "/bin/true"], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return p.returncode == 0


class NeedsUserns(unittest.TestCase):
    """Skipped, each test counted, where this host permits no unprivileged user namespace; the runner
    refuses there, as TheRefusal shows."""

    def setUp(self):
        if not userns_permitted():
            self.skipTest("this host does not permit unprivileged user namespaces")


def on_disk(case: unittest.TestCase) -> Path:
    """A directory on disk, whatever TMPDIR is: under ~/.cache, where the runner's own default goes, and checked
    with the runner's `fs_type`; the test fails, never passes or skips, if it is a memory file system."""
    base = Path.home() / ".cache" / "qwen4-suite"
    base.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="qwen4-rp-disk-", dir=base))
    case.addCleanup(shutil.rmtree, d, ignore_errors=True)
    spec = importlib.util.spec_from_file_location("rp_fs_type", RUNNER)
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    kind = rp.fs_type(str(d))
    if kind in ("tmpfs", "ramfs", "?"):
        case.fail(f"{d} is meant to be on disk and is a {kind}: the test cannot tell a disk from memory here")
    return d


def tree(case: unittest.TestCase, probes: dict[str, str], runner_edits: dict[str, str] | None = None) -> Path:
    d = Path(tempfile.mkdtemp(prefix="qwen4-rp-"))
    case.addCleanup(shutil.rmtree, d, ignore_errors=True)
    (d / "tests").mkdir()
    (d / "tests" / "__init__.py").write_text("")
    src = RUNNER.read_text()
    for old, new in (runner_edits or {}).items():
        case.assertEqual(src.count(old), 1, old)
        src = src.replace(old, new)
    (d / "tests" / "run_parallel.py").write_text(src)
    subs = {"@FIFO@": repr(str(d / "fifo")), "@PIDFILE@": repr(str(d / "leaver.pid"))}
    for name, text in probes.items():
        for k, v in subs.items():
            text = text.replace(k, v)
        (d / "tests" / f"test_{name}.py").write_text(textwrap.dedent(text))
    return d


def fifo(case: unittest.TestCase, d: Path) -> int:
    """The read end of the tree's fifo, opened before the run so that a writer's open does not block."""
    os.mkfifo(d / "fifo")
    rd = os.open(d / "fifo", os.O_RDONLY | os.O_NONBLOCK)
    case.addCleanup(os.close, rd)
    return rd


def closed(rd: int, secs: float = 0.0) -> bool:
    """Whether no process holds the fifo's write end (within `secs`), the bytes written read first."""
    deadline = time.monotonic() + secs
    while True:
        try:
            if os.read(rd, 64) == b"":
                return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)


def written(rd: int, secs: float) -> bool:
    """Whether a byte arrives on the fifo within `secs`."""
    deadline = time.monotonic() + secs
    while time.monotonic() < deadline:
        try:
            if os.read(rd, 1):
                return True
        except BlockingIOError:
            pass
        time.sleep(0.05)
    return False


def env(d: Path, path: str | None = None, tmpdir: str | None = None) -> dict:
    e = dict(os.environ, XDG_CACHE_HOME=str(d / "cache"), TMPDIR=tmpdir or str(d), PYTHONDONTWRITEBYTECODE="1",
             RP_SLEEP=SLEEP)
    if path is not None:
        e["PATH"] = path
    return e


def runner_argv(d: Path, *args: str, allow_tmpfs: bool = True) -> list[str]:
    # the trees are small: a test's TMPDIR on a tmpfs is no reason to refuse, except where that is the test
    return outer([sys.executable, "-B", str(d / "tests" / "run_parallel.py"), "-j", "4",
                  *(["--allow-tmpfs"] if allow_tmpfs else []), *args])


def run(case: unittest.TestCase, d: Path, *args: str, path: str | None = None, tmpdir: str | None = None,
        allow_tmpfs: bool = True, outsider: str = "alive") -> subprocess.CompletedProcess:
    """The tree's runner in the outer namespace; the outsider found as `outsider` says, alive by default."""
    p = subprocess.run(runner_argv(d, *args, allow_tmpfs=allow_tmpfs), cwd=d, env=env(d, path, tmpdir),
                       capture_output=True, text=True, timeout=300)
    case.assertNotIn("OUTER:", p.stderr)
    case.assertIn(f"OUTSIDER {outsider}", p.stderr, p.stdout + p.stderr)
    return p


def until_outsider(p: subprocess.Popen, secs: float) -> str:
    """The outer namespace's standard error up to its OUTSIDER line, or what came within `secs`."""
    deadline, got = time.monotonic() + secs, b""
    while b"OUTSIDER" not in got and time.monotonic() < deadline:
        if select.select([p.stderr], [], [], max(0.0, deadline - time.monotonic()))[0]:
            chunk = os.read(p.stderr.fileno(), 65536)
            if not chunk:
                break
            got += chunk
    return got.decode(errors="replace")


def outer_first(p: subprocess.Popen, secs: float = 30) -> int:
    """A pidfd for the outer namespace's first process, the child of the `unshare` this test started: the
    pid read from its children is opened, then checked to be that child still, so no reused pid is reached."""
    deadline = time.monotonic() + secs
    while time.monotonic() < deadline:
        try:
            kids = Path(f"/proc/{p.pid}/task/{p.pid}/children").read_text().split()
        except OSError:
            kids = []
        if kids:
            fd = os.pidfd_open(int(kids[0]))
            try:
                ppid = int(Path(f"/proc/{kids[0]}/stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                ppid = None
            if ppid == p.pid:
                return fd
            os.close(fd)
        time.sleep(0.05)
    raise AssertionError("the outer namespace has no first process")


def signal_outer(p: subprocess.Popen, sig: int) -> None:
    fd = outer_first(p)
    try:
        signal.pidfd_send_signal(fd, sig)
    finally:
        os.close(fd)


def in_outer(case: unittest.TestCase, cmd: list[str], cwd: Path, e: dict) -> subprocess.CompletedProcess:
    """`cmd` in the outer namespace, the outsider alive after it."""
    p = subprocess.run(outer(cmd), cwd=cwd, env=dict(e, RP_SLEEP=SLEEP), capture_output=True, text=True, timeout=300)
    case.assertNotIn("OUTER:", p.stderr)
    case.assertIn("OUTSIDER alive", p.stderr, p.stdout + p.stderr)
    return p


def last(p: subprocess.CompletedProcess) -> list[str]:
    return [x for x in p.stdout.splitlines() if x.strip()][-2:]


class TheVerdict(NeedsUserns):

    def test_all_passing_is_ok_with_the_skip_counted(self):
        d = tree(self, {"pass": PASS, "port1": PORT.replace("@N@", "1"), "port2": PORT.replace("@N@", "2"),
                        "perm": UNREADABLE, "reaps": REAPS})
        p = run(self, d)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertRegex(last(p)[0], r"^Ran 8 tests in \d+\.\d{3}s$")
        self.assertEqual(last(p)[1], "OK (skipped=1)")

    def test_a_failure_an_error_and_a_crash_each_fail_it(self):
        for name, src, word in (("fail", FAIL, "failures=1"), ("error", ERROR, "errors=1"),
                                ("crash", CRASH, "errors=1")):
            with self.subTest(probe=name):
                d = tree(self, {"pass": PASS, name: src})
                p = run(self, d)
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertTrue(last(p)[1].startswith("FAILED (") and word in last(p)[1], last(p))
                self.assertIn(f"failing classes: tests.test_{name}.", p.stdout)
        self.assertIn("CRASHED: tests.test_crash.Crashes", p.stdout)
        self.assertIn("COUNT: discovered 4 tests, ran 3", p.stdout)

    def test_a_module_that_does_not_import_fails_it(self):
        d = tree(self, {"pass": PASS, "broken": BROKEN})
        p = run(self, d)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("errors=1", last(p)[1])
        self.assertIn("IMPORT ERROR: tests.test_broken", p.stdout)

    def test_only_narrows_the_classes_and_the_count(self):
        d = tree(self, {"pass": PASS, "fail": FAIL})
        p = run(self, d, "--only", "test_pass")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertRegex(last(p)[0], r"^Ran 3 tests in ")


class WhatItKills(NeedsUserns):

    def test_a_process_a_class_left_is_gone_after_the_run_and_named_by_its_pid(self):
        d = tree(self, {"pass": PASS, "leaves": LEAVES})
        rd = fifo(self, d)
        p = run(self, d)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        pid = (d / "leaver.pid").read_text()
        self.assertIn(f"LEFT 1 processes, killed: tests.test_leaves.LeavesAProcess (pid {pid}: ", p.stdout)
        self.assertNotIn("had not ended", p.stdout)
        self.assertEqual(os.read(rd, 64), b"s")
        self.assertTrue(closed(rd, 10), "the process the class left still holds the fifo")

    def test_a_process_the_runner_did_not_start_is_alive_after_its_run(self):
        # the outsider shares the runner's namespaces, and a timeout makes the runner kill: it must kill
        # its own `unshare` and nothing else
        d = tree(self, {"pass": PASS, "leaves": LEAVES, "hangs": HANGS.replace("@SLEEP@", "120")},
                 {"UNIT_TIMEOUT = 2400": "UNIT_TIMEOUT = 2"})
        fifo(self, d)
        p = run(self, d, outsider="alive")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("it did not end within 2 s", p.stdout)
        self.assertIn("LEFT 1 processes, killed: tests.test_leaves.LeavesAProcess", p.stdout)

    def test_a_runner_that_kills_every_process_it_sees_is_seen_and_stops_at_the_outer_namespace(self):
        # the known positive for the outsider: kill() made to kill every process of its PID namespace
        d = tree(self, {"pass": PASS, "leaves": LEAVES, "hangs": HANGS.replace("@SLEEP@", "120")},
                 {"UNIT_TIMEOUT = 2400": "UNIT_TIMEOUT = 2", KILL: KILL_ALL})
        fifo(self, d)
        host = subprocess.Popen([SLEEP, "300"], cwd=d)
        self.addCleanup(host.wait)
        self.addCleanup(host.kill)
        run(self, d, outsider="gone")
        self.assertIsNone(host.poll(), "a process on the host died")

    def test_a_class_past_the_timeout_is_gone_with_its_namespace(self):
        d = tree(self, {"pass": PASS, "hangs": HANGS.replace("@SLEEP@", "120")},
                 {"UNIT_TIMEOUT = 2400": "UNIT_TIMEOUT = 2"})
        rd = fifo(self, d)
        t0 = time.monotonic()
        p = run(self, d)
        self.assertLess(time.monotonic() - t0, 60, "the runner waited for the class instead of killing it")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("CRASHED: tests.test_hangs.Hangs (1 tests): it did not end within 2 s", p.stdout)
        self.assertNotIn("had not ended", p.stdout)
        self.assertEqual(os.read(rd, 64), b"h")
        self.assertTrue(closed(rd, 10), "the class that ran past the timeout still holds the fifo")

    def test_a_stopped_run_kills_the_classes_it_started(self):
        # INT, TERM and HUP take the runner's way out; KILL leaves it none, and the classes' parent-death
        # signal takes them
        for name, said in (("SIGINT", "STOPPED by signal 2"), ("SIGTERM", "STOPPED by signal 15"),
                           ("SIGHUP", "STOPPED by signal 1"), ("SIGKILL", "")):
            with self.subTest(signal=name):
                d = tree(self, {"hangs": HANGS.replace("@SLEEP@", "120")})
                rd = fifo(self, d)
                hold = d / "hold"
                os.mkfifo(hold)
                p = subprocess.Popen(runner_argv(d), cwd=d, env=dict(env(d), RP_HOLD=str(hold)),
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                self.addCleanup(p.communicate)
                self.addCleanup(p.kill)
                self.assertTrue(written(rd, 60), "the class did not start")
                t0 = time.monotonic()
                signal_outer(p, FORWARD[name])
                err = until_outsider(p, 60)
                self.assertIn("OUTSIDER", err, "the stopped runner waited for the class")
                self.assertLess(time.monotonic() - t0, 30, "the stopped runner waited for the class")
                self.assertIn(said, err)
                self.assertIn("OUTSIDER alive", err)
                # the outer namespace is still there: what ends the class now is the runner's doing
                self.assertTrue(closed(rd, 10), "the class of a stopped run still holds the fifo")
                with open(hold, "w") as h:
                    h.write("\n")
                p.wait(30)
                self.assertNotEqual(p.returncode, 0)

    def test_without_kill_child_it_says_the_first_process_did_not_end(self):
        # the known positive for the pipe the namespace's first process holds; the class ends by itself
        d = tree(self, {"hangs": HANGS.replace("@SLEEP@", "8")},
                 {"UNIT_TIMEOUT = 2400": "UNIT_TIMEOUT = 2", "END_WAIT = 30": "END_WAIT = 2",
                  '"--fork", "--kill-child", ': '"--fork", '})
        rd = fifo(self, d)
        p = run(self, d)
        self.assertIn("its namespace's first process had not ended 2 s after unshare", p.stdout)
        self.assertTrue(closed(rd, 60), "the class did not end by itself")


class TheWayOut(NeedsUserns):

    def test_a_second_signal_cannot_interrupt_the_way_out(self):
        d = tree(self, {"pass": PASS})
        code = ("import signal, sys; sys.path.insert(0, sys.argv[1]); import run_parallel as R\n"
                "for s in R.STOP_SIGNALS: signal.signal(s, R.stopped)\n"
                "try:\n    R.stopped(signal.SIGTERM, None)\nexcept R.Stopped:\n    pass\n"
                "print(sorted(int(s) for s in R.STOP_SIGNALS if signal.getsignal(s) is signal.SIG_IGN))")
        p = in_outer(self, [sys.executable, "-B", "-c", code, str(d / "tests")], d, env(d))
        self.assertEqual(p.stdout.splitlines()[-1], "[1, 2, 15]", p.stdout + p.stderr)

    def test_the_handlers_are_given_back_after_a_run_so_no_stopped_line_follows_a_verdict(self):
        d = tree(self, {"pass": PASS})
        code = ("import signal, sys; sys.path.insert(0, sys.argv[1]); import run_parallel as R\n"
                "before = [signal.getsignal(s) for s in R.STOP_SIGNALS]\n"
                "rc = R.main(['-j', '1', '--allow-tmpfs'])\n"
                "print('GIVEN BACK', rc, [signal.getsignal(s) for s in R.STOP_SIGNALS] == before)")
        p = in_outer(self, [sys.executable, "-B", "-c", code, str(d / "tests")], d, env(d))
        self.assertEqual(p.stdout.splitlines()[-1], "GIVEN BACK 0 True", p.stdout + p.stderr)

    def test_a_class_whose_runner_had_ended_runs_nothing(self):
        # the runner gone before setpriv set the parent-death signal: the pipe only it held reads as closed
        d = tree(self, {"marker": MARKER})
        code = ("import os, shutil, subprocess, sys; sys.path.insert(0, sys.argv[1]); import run_parallel as R\n"
                "alive, w = os.pipe(); os.close(w); life_r, life_w = os.pipe()\n"
                "argv = [*R.class_argv(R.SETPRIV, shutil.which('unshare')), sys.executable, '-B',\n"
                "        sys.argv[1] + '/run_parallel.py', '--unit', 'tests.test_marker.RunsAtAll',\n"
                "        sys.argv[2], str(life_w), str(alive), R.identity()]\n"
                "q = subprocess.run(argv, pass_fds=(life_w, alive), capture_output=True, text=True)\n"
                "print('RC', q.returncode, q.stderr.strip().splitlines()[-1:])")
        p = in_outer(self, [sys.executable, "-B", "-c", code, str(d / "tests"), str(d / "result.json")], d, env(d))
        self.assertIn("RC 96 ['the runner had ended before this class started']", p.stdout, p.stdout + p.stderr)
        self.assertFalse((d / "a-class-ran").exists(), "a class ran after its runner had ended")
        self.assertFalse((d / "result.json").exists())

    def test_a_class_whose_runner_ends_while_it_runs_is_ended_without_setpriv(self):
        d = tree(self, {"hangs": HANGS.replace("@SLEEP@", "120")})
        t0 = time.monotonic()
        p = in_outer(self, [sys.executable, "-B", "-c", TWO_WAYS, str(d / "tests"), "runner-ends", str(d)], d, env(d))
        out = p.stdout + p.stderr
        self.assertIn("STARTED True", p.stdout, out)
        self.assertIn("ENDED", p.stdout, "the class ran on after its runner had ended: " + out)
        self.assertIn("RC 96 ['the runner ended while this class ran']", p.stdout, out)
        self.assertLess(time.monotonic() - t0, 60, out)

    def test_a_class_whose_launcher_is_killed_is_ended_by_setpriv_alone(self):
        # the pipe held open: only the parent-death signal can end it
        d = tree(self, {"hangs": HANGS.replace("@SLEEP@", "120")})
        p = in_outer(self, [sys.executable, "-B", "-c", TWO_WAYS, str(d / "tests"), "launcher-killed", str(d)], d,
                     env(d))
        out = p.stdout + p.stderr
        self.assertIn("STARTED True", p.stdout, out)
        self.assertIn("ENDED", p.stdout, "the class ran on after its launcher was killed: " + out)

    def test_a_setpriv_on_path_is_not_the_one_used(self):
        d = tree(self, {"pass": PASS})
        stubs = d / "stubs"
        stubs.mkdir()
        (stubs / "setpriv").write_text(STUB_SETPRIV)
        (stubs / "setpriv").chmod(0o755)
        mark = d / "stub-setpriv-ran"
        p = subprocess.run(runner_argv(d), cwd=d, env=dict(env(d, f"{stubs}:/usr/bin:/bin"), RP_STUB_MARK=str(mark)),
                           capture_output=True, text=True, timeout=300)
        self.assertIn("OUTSIDER alive", p.stderr, p.stdout + p.stderr)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("setpriv: /usr/bin/setpriv", p.stdout)
        self.assertFalse(mark.exists(), "the runner ran the setpriv found on PATH")


class TheRefusalWithoutNamespaces(unittest.TestCase):
    """Where unshare fails or is missing the runner refuses before any class or kill: run in the outer
    namespace where one can be made, and as it is where none can, but never skipped."""

    def test_it_refuses_when_unshare_fails_or_is_missing(self):
        for name, stub, said in (("fails", STUB_FAILS, "Operation not permitted"), ("missing", None, "no unshare on PATH")):
            with self.subTest(unshare=name):
                d = tree(self, {"pass": PASS, "marker": MARKER})
                stubs = d / "stubs"
                stubs.mkdir()
                if stub is not None:
                    (stubs / "unshare").write_text(stub)
                    (stubs / "unshare").chmod(0o755)
                path = str(stubs) if stub is None else f"{stubs}:/usr/bin:/bin"
                if userns_permitted():
                    p = run(self, d, path=path)
                else:
                    p = subprocess.run([sys.executable, "-B", str(d / "tests" / "run_parallel.py"), "-j", "4",
                                        "--allow-tmpfs"], cwd=d, env=env(d, path), capture_output=True, text=True,
                                       timeout=300)
                self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                self.assertIn("REFUSED: a class's namespace cannot be made here", p.stderr)
                self.assertIn(said, p.stderr)
                self.assertNotIn("Ran ", p.stdout)
                self.assertFalse((d / "a-class-ran").exists(), "a class ran without its namespace")


class TheRefusal(NeedsUserns):

    def test_memory_filesystems_are_named_as_mounted_and_refused(self):
        # a tmpfs and a ramfs mounted, in a user and mount namespace of the test's, on directories whose
        # names /proc/self/mounts escapes (a space, a backslash) or holds as UTF-8 (a letter outside ASCII)
        d = tree(self, {"pass": PASS, "marker": MARKER})
        a, b = d / "é b", d / "r\\x"
        a.mkdir()
        b.mkdir()
        code = ("import json, subprocess, sys; sys.path.insert(0, sys.argv[1]); import run_parallel as R; "
                "q = subprocess.run([sys.executable, '-B', sys.argv[1] + '/run_parallel.py', '-j', '1'], "
                "env=dict(__import__('os').environ, TMPDIR=sys.argv[3]), capture_output=True, text=True); "
                "print(json.dumps({'a': R.fs_type(sys.argv[2]), 'b': R.fs_type(sys.argv[3]), "
                "'d': R.fs_type(sys.argv[4]), 'rc': q.returncode, 'err': q.stderr}))")
        script = 'mount -t tmpfs none "$1" && mount -t ramfs none "$2" || exit 98; ' \
                 'exec "$3" -B -c "$4" "$5" "$1" "$2" "$6"'
        # the third directory is known to be on disk: TMPDIR, where the tree is, may be a tmpfs (a serial
        # `unittest discover` with TMPDIR unset puts it under /tmp)
        disk = on_disk(self)
        p = in_outer(self, ["/usr/bin/unshare", "--map-root-user", "--mount", "/bin/sh", "-c", script, "sh",
                            str(a), str(b), sys.executable, code, str(d / "tests"), str(disk)], d, env(d))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        got = json.loads(p.stdout.splitlines()[-1])
        self.assertEqual((got["a"], got["b"]), ("tmpfs", "ramfs"), got)
        self.assertNotIn(got["d"], ("tmpfs", "ramfs", "?"), got)
        self.assertEqual(got["rc"], 2, got)
        self.assertIn(f"REFUSED: the run's directory would be under {b}, a ramfs (memory)", got["err"])
        self.assertFalse((d / "a-class-ran").exists(), "a class ran on a ramfs")

    def test_it_refuses_a_run_directory_on_a_tmpfs(self):
        if " /dev/shm tmpfs " not in Path("/proc/self/mounts").read_text():
            self.skipTest("/dev/shm is not a tmpfs here")
        d = tree(self, {"pass": PASS, "marker": MARKER})
        p = run(self, d, tmpdir="/dev/shm", allow_tmpfs=False)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("REFUSED: the run's directory would be under /dev/shm, a tmpfs (memory)", p.stderr)
        self.assertNotIn("Ran ", p.stdout)
        self.assertFalse((d / "a-class-ran").exists(), "a class ran on a tmpfs")

    def test_it_refuses_an_unshare_that_does_not_isolate(self):
        for name, stub, said in (("unisolated", STUB_UNISOLATED, "not isolated"),):
            with self.subTest(unshare=name):
                d = tree(self, {"pass": PASS, "marker": MARKER})
                stubs = d / "stubs"
                stubs.mkdir()
                if stub is not None:
                    (stubs / "unshare").write_text(stub)
                    (stubs / "unshare").chmod(0o755)
                p = run(self, d, path=str(stubs) if stub is None else f"{stubs}:/usr/bin:/bin")
                self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                self.assertIn("REFUSED: a class's namespace cannot be made here", p.stderr)
                self.assertIn(said, p.stderr)
                self.assertNotIn("Ran ", p.stdout)
                self.assertFalse((d / "a-class-ran").exists(), "a class ran without its namespace")


class TheSuitesCount(unittest.TestCase):

    def test_the_runner_discovers_what_unittest_discover_runs(self):
        # the same loader and start directory as `python3 -m unittest discover -s tests -t .`; --list returns
        # before any namespace or kill, and runs in the outer namespace all the same where one can be made
        cmd = [sys.executable, "-B", str(RUNNER), "--list"]
        e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        if userns_permitted():
            p = in_outer(self, cmd, ROOT, e)
        else:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600, env=e)
        self.assertEqual(p.returncode, 0, p.stderr)
        n = int(p.stdout.splitlines()[-1].split()[0])
        loader = unittest.TestLoader()
        self.assertEqual(n, loader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT)).countTestCases())


if __name__ == "__main__":
    unittest.main()
