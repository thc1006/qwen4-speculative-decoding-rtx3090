"""Stopping what a run started, by identity and descent, never by a name, an environment, a session or a process
group searched over the host (bench/own_signal.py, bench/pdeath_exec.py, bench/retest_runner.py `own_spawn`, the
drivers' spawn and stop, bench/k_power.py and bench/k_sampler.py).

Each test first runs the old selection on the same setup and shows it reaches the decoy, then the new one, which
must spare it and still stop what the run started: a verifier read both ways. Every process a test starts is
stopped at its end through a pidfd it opened on it, never by its pid alone.
"""
from __future__ import annotations

import contextlib
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import own_signal as OWN  # noqa: E402

OWN_PY = ROOT / "bench" / "own_signal.py"
PY = sys.executable


def scratch(test: unittest.TestCase) -> Path:
    d = Path(tempfile.mkdtemp(prefix="descent-"))
    test.addCleanup(shutil.rmtree, d, True)
    return d


class Procs:
    """Processes a test started, each pinned by a pidfd at once, ended with SIGKILL at cleanup."""

    def __init__(self, test: unittest.TestCase):
        self.fds: list[int] = []
        test.addCleanup(self.end)

    def pin(self, pid: int) -> int:
        fd = os.pidfd_open(pid)
        self.fds.append(fd)
        return fd

    def end(self) -> None:
        for fd in self.fds:
            try:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.close(fd)


def ended(fd: int, within: float = 5.0) -> bool:
    return bool(select.select([fd], [], [], within)[0])


def wait_file(path: Path, within: float = 10.0) -> str:
    end = time.monotonic() + within
    while time.monotonic() < end:
        if path.exists() and path.read_text().strip():
            return path.read_text().strip()
        time.sleep(0.02)
    raise TimeoutError(f"{path} was not written within {within} s")


def named_sleeper(d: Path) -> Path:
    """`sleep` copied as `llama-server`: comm llama-server, as the old selection looked for."""
    p = d / "llama-server"
    if not p.exists():
        shutil.copy("/usr/bin/sleep", p)
    return p


def start(argv: list[str], procs: Procs, env: dict | None = None, session: bool = True) -> tuple[int, int]:
    """Start argv (a process this test reaps itself), pinned; (pid, pidfd)."""
    p = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=session)
    fd = procs.pin(p.pid)
    threading.Thread(target=p.wait, daemon=True).start()
    return p.pid, fd


# the old drivers' cleanup of a server, as bench/run_d.sh had it: by name, then by BENCH_OUT in the environment
OLD_SERVER_CLEANUP = textwrap.dedent('''\
    for p in $(pgrep -x llama-server); do
      if tr '\\0' '\\n' < "/proc/$p/environ" 2>/dev/null | grep -q "^BENCH_OUT=$OUT/"; then
        kill -TERM "$p" 2>/dev/null
      fi
    done
''')


class TheRecordedIdentity(unittest.TestCase):
    def test_a_decoy_of_the_same_name_and_environment_survives(self):
        d, procs = scratch(self), Procs(self)
        out = d / "run"
        env = {**os.environ, "BENCH_OUT": f"{out}/sq1"}
        name = named_sleeper(d)
        for old in (True, False):
            with self.subTest(selection="old" if old else "new"):
                real, real_fd = start([str(name), "300"], procs, env)
                decoy, decoy_fd = start([str(name), "300"], procs, env)
                owned = d / f"servers_{old}"
                self.assertEqual(OWN.main(["--record", str(owned), "server", str(real)]), 0)
                if old:
                    subprocess.run(["bash", "-c", OLD_SERVER_CLEANUP], env={**os.environ, "OUT": str(out)}, timeout=30)
                    # the old selection reaches the decoy: the verifier's known positive
                    self.assertTrue(ended(decoy_fd), "the old selection spared the decoy")
                else:
                    p = subprocess.run([PY, str(OWN_PY), "--stop", "5", str(owned)], capture_output=True, text=True,
                                       timeout=60)
                    self.assertEqual(p.returncode, 0, p.stderr)
                    self.assertTrue(ended(real_fd), "the recorded server was not stopped")
                    self.assertFalse(ended(decoy_fd, 0.5), "the decoy was signalled")

    def test_a_pid_taken_by_another_process_is_not_signalled(self):
        # the recorded process ended and its pid went to another: simulated by an inode that is not the live
        # process's, never by writing ns_last_pid
        d, procs = scratch(self), Procs(self)
        pid, fd = start(["sleep", "300"], procs)
        ino = os.fstat(fd).st_ino
        stale = d / "stale"
        stale.write_text(f"{pid} {ino + 1} server\n")
        # the old way, a kill by the recorded pid, reaches it (on a copy: the one under test stays)
        pid2, fd2 = start(["sleep", "300"], procs)
        os.kill(pid2, signal.SIGTERM)
        self.assertTrue(ended(fd2), "a kill by pid did not reach the process")
        # the new one: gone, and nothing signalled
        self.assertEqual(OWN.main([str(pid), str(ino + 1), "TERM"]), OWN.GONE)
        self.assertEqual(OWN.main(["--alive", str(pid), str(ino + 1)]), OWN.GONE)
        p = subprocess.run([PY, str(OWN_PY), "--stop", "2", str(stale)], capture_output=True, text=True, timeout=60)
        self.assertIn("server " + str(pid) + ": gone", p.stdout)
        self.assertFalse(ended(fd, 0.5), "a process whose pid matched a stale record was signalled")
        # with its own inode it is signalled
        self.assertEqual(OWN.main([str(pid), str(ino), "TERM"]), 0)
        self.assertTrue(ended(fd))

    def test_an_empty_or_zero_record_is_refused_and_the_drivers_session_survives(self):
        # inside a session of its own, a stand-in driver with a decoy in its session stops a record of "0" the old
        # way, `pkill -TERM -s 0`, which is its own session, and the new way, which refuses
        d, procs = scratch(self), Procs(self)
        for old in (True, False):
            with self.subTest(selection="old" if old else "new"):
                rec = d / f"runner_{old}"
                rec.write_text("0 5 runner\n" if not old else "0\n")
                stop = (f'pkill -TERM -s "$(cat {rec})"' if old
                        else f'python3 {OWN_PY} --stop 2 {rec}; echo "rc $?" > {d}/rc_{old}')
                # the stop waits until the test has pinned the decoy (the file `go`)
                script = (f'sleep 300 & echo $! > {d}/decoy_{old}; '
                          f'while [ ! -e {d}/go_{old} ]; do sleep 0.02; done; {stop}; '
                          f'echo done > {d}/done_{old}; sleep 300')
                driver, driver_fd = start(["bash", "-c", script], procs)
                decoy_fd = procs.pin(int(wait_file(d / f"decoy_{old}")))
                (d / f"go_{old}").write_text("go")
                if old:
                    # the decoy in the driver's own session is reached, and the driver with it
                    self.assertTrue(ended(decoy_fd), "pkill -s 0 spared the decoy")
                else:
                    wait_file(d / f"done_{old}")
                    self.assertEqual(wait_file(d / f"rc_{old}"), "rc 2")
                    self.assertFalse(ended(decoy_fd, 0.5), "a refused record reached the decoy")
                    self.assertFalse(ended(driver_fd, 0.1))
        for bad in (["0", "5", "TERM"], ["1", "5", "TERM"], ["", "5", "TERM"], ["-1", "5", "TERM"],
                    ["--alive", "0", "5"], ["--record", str(d / "x"), "w", "0"], ["2", "0", "TERM"]):
            with self.subTest(argv=bad):
                self.assertEqual(OWN.main(bad), OWN.REFUSED)
        (d / "torn").write_text("123\n")
        self.assertEqual(OWN.main(["--file", "TERM", str(d / "torn")]), OWN.REFUSED)

    def test_the_tree_is_the_recorded_process_and_its_descendants_in_its_session(self):
        # a descendant that left the session (as the runner's servers do) is its own record's, not the tree's
        d, procs = scratch(self), Procs(self)
        script = (f'python3 {OWN_PY} --record {d}/rec job $$ || exit 125; '
                  f'sleep 300 & echo $! > {d}/kid; setsid sleep 300 & echo $! > {d}/away; wait')
        leader, leader_fd = start(["bash", "-c", script], procs)
        kid_fd = procs.pin(int(wait_file(d / "kid")))
        away_fd = procs.pin(int(wait_file(d / "away")))
        wait_file(d / "rec")
        p = subprocess.run([PY, str(OWN_PY), "--stop", "5", str(d / "rec")], capture_output=True, text=True, timeout=60)
        self.assertIn("job", p.stdout)
        self.assertTrue(ended(leader_fd) and ended(kid_fd), "the tree was not stopped")
        self.assertFalse(ended(away_fd, 0.5), "a descendant in another session was signalled")


# a process that ignores TERM and forks a child every 50 ms, each child ignoring TERM too; their pids to the file
FORKER = textwrap.dedent('''\
    import os, signal, sys, time
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    life = float(sys.argv[4]) if len(sys.argv) > 4 else 300
    if life < 300:
        signal.signal(signal.SIGCHLD, signal.SIG_IGN)   # short-lived children reaped as they end
    os.makedirs(sys.argv[1], exist_ok=True)
    open(os.path.join(sys.argv[1], "leader"), "w").write(str(os.getpid()))
    for i in range(int(sys.argv[2])):
        if os.fork() == 0:
            open(os.path.join(sys.argv[1], f"kid{i}"), "w").write(str(os.getpid()))
            time.sleep(life)
            os._exit(0)
        time.sleep(float(sys.argv[3]))
    time.sleep(300)
''')


class TheStopEscalates(unittest.TestCase):
    """--stop: TERM, a bounded wait, then KILL to what is left and to what the survivors forked meanwhile."""

    def test_a_process_that_ignores_term_and_forks_is_killed_with_its_children(self):
        d, procs = scratch(self), Procs(self)
        rec, kids = d / "rec", d / "kids"
        (d / "forker.py").write_text(FORKER)
        script = f'{PY} {OWN_PY} --record {rec} forker $$ || exit 125; exec {PY} {d}/forker.py {kids} 200 0.05'
        leader, leader_fd = start(["bash", "-c", script], procs)
        wait_file(rec)
        wait_file(kids / "kid0")
        p = subprocess.run([PY, str(OWN_PY), "--stop", "1", str(rec)], capture_output=True, text=True, timeout=60)
        self.assertRegex(p.stdout, r"forker \d+: KILL to \d+ after 1 s")
        self.assertTrue(ended(leader_fd, 5), "the leader that ignores TERM was not killed")
        # every child it forked, those of the wait too, is gone: read with a bounded wait
        for f in sorted(kids.glob("kid*")):
            with self.subTest(kid=f.name):
                try:
                    fd = procs.pin(int(f.read_text()))
                except ProcessLookupError:
                    continue
                self.assertTrue(ended(fd, 5), f"{f.name} outlived the stop")


class TheRefusalByName(unittest.TestCase):
    def test_a_process_of_the_name_is_found_and_none_once_it_ends(self):
        d, procs = scratch(self), Procs(self)
        name = f"descent-{os.getpid()}"[:15]
        exe = d / name
        shutil.copy("/usr/bin/sleep", exe)
        self.assertEqual(OWN.named(name), [])
        self.assertEqual(OWN.main(["--any-named", name]), 0)
        pid, fd = start([str(exe), "300"], procs)
        end = time.monotonic() + 10
        while OWN.named(name) != [pid] and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual(OWN.named(name), [pid])
        self.assertEqual(OWN.main(["--any-named", name]), 1)
        signal.pidfd_send_signal(fd, signal.SIGKILL)
        self.assertTrue(ended(fd))
        end = time.monotonic() + 10
        while OWN.named(name) and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual(OWN.named(name), [])


class TheTreeFreezesWhatItFinds(unittest.TestCase):
    def test_a_process_forking_in_a_loop_leaves_no_child_behind(self):
        # stopped as it is found, the forker cannot fork a child the walk has passed; without the stop one forked
        # between the walk and the TERM would outlive its parent under another one
        d, procs = scratch(self), Procs(self)
        rec, kids = d / "rec", d / "kids"
        (d / "forker.py").write_text(FORKER)
        # children that live 0.05 s, one forked every 2 ms for up to 200 s: unstopped, the walk always finds more
        script = f'{PY} {OWN_PY} --record {rec} forker $$ || exit 125; exec {PY} {d}/forker.py {kids} 100000 0.002 0.05'
        leader, leader_fd = start(["bash", "-c", script], procs)
        wait_file(rec)
        wait_file(kids / "kid20")
        pid, ino, _ = OWN.read([rec])[0]
        # pinned as `--stop` and `--tree` pin, each stopped as it is found; the leader, still stopped, is killed
        # before it could fork again, then every child is read
        got: list = []
        walk = threading.Thread(target=lambda: got.append(OWN.pin_tree(pid, ino)), daemon=True)
        walk.start()
        walk.join(10)
        # unstopped, the forker keeps adding children and the walk does not end while it forks
        self.assertTrue(got, "the walk did not end while the forker forked")
        pinned = got[0]
        for fd in pinned.values():
            os.close(fd)
        signal.pidfd_send_signal(leader_fd, signal.SIGKILL)
        self.assertTrue(ended(leader_fd, 5))
        seen = sorted(kids.glob("kid*"), key=lambda f: int(f.name[3:]))
        pinned_pids = set(pinned)
        left = []
        for f in seen:
            try:
                procs.pin(int(f.read_text()))
            except (ProcessLookupError, ValueError):
                continue
            if int(f.read_text()) not in pinned_pids:
                left.append(f.name)
        self.assertEqual(left, [], "a child forked after the walk began was not pinned")


class TheRunnersServers(unittest.TestCase):
    """bench/retest_runner.py starts each server from its main thread through bench/pdeath_exec.py: the server
    dies with the runner, and its recorded argv is its own."""

    CHILD = textwrap.dedent('''\
        import os, sys, time
        sys.path.insert(0, {root!r})
        import tests.test_qwen4_runner as T
        m = T.load()
        if {bypass!r}:
            # the counterexample: the same server, started without the wrapper
            proc = m.subprocess.Popen(["sleep", "300"], start_new_session=True)
        else:
            proc = m.own_spawn(["sleep", "300"], dict(os.environ), __import__("pathlib").Path({log!r}))
        open({pidf!r} + ".tmp", "w").write(str(proc.pid))
        os.rename({pidf!r} + ".tmp", {pidf!r})
        time.sleep(300)
    ''')

    def runner(self, d: Path, procs: Procs, bypass: bool) -> tuple[int, int]:
        pidf = d / f"server_{bypass}"
        src = self.CHILD.format(root=str(ROOT), bypass=bypass, log=str(d / "log"), pidf=str(pidf))
        runner, runner_fd = start([PY, "-c", src], procs, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        pid = int(wait_file(pidf, 60))
        server_fd = procs.pin(pid)
        # the wrapper has exec'd the server: its comm is the server's, not python's, before the runner is killed
        end = time.monotonic() + 30
        while Path(f"/proc/{pid}/comm").read_text().strip() != "sleep":
            self.assertLess(time.monotonic(), end, "the wrapper did not exec the server")
            time.sleep(0.01)
        return runner_fd, server_fd

    def test_a_runner_killed_takes_its_servers_with_it(self):
        d, procs = scratch(self), Procs(self)
        # bypassed: the server outlives its killed runner (the counterexample)
        runner_fd, server_fd = self.runner(d, procs, bypass=True)
        signal.pidfd_send_signal(runner_fd, signal.SIGKILL)
        self.assertTrue(ended(runner_fd))
        self.assertFalse(ended(server_fd, 1.0), "the server died without the wrapper")
        # through the wrapper: it dies within a second of the runner
        runner_fd, server_fd = self.runner(d, procs, bypass=False)
        self.assertFalse(ended(server_fd, 0.2))
        signal.pidfd_send_signal(runner_fd, signal.SIGKILL)
        self.assertTrue(ended(runner_fd))
        self.assertTrue(ended(server_fd, 1.0), "the server outlived its runner by more than a second")

    def test_a_run_records_the_launcher_apart_from_its_argv(self):
        import hashlib
        import tests.test_phase_g as TG
        k = TG.GKit()
        p = k.run(BENCH_ONLY_TAGS="g_c1_16384")
        self.assertEqual(p.returncode, 0, p.stdout[-800:] + p.stderr[-800:])
        self.assertTrue((k.out / "server_launcher.txt").exists(), "the launcher was not recorded")
        text = (k.out / "server_launcher.txt").read_text()
        self.assertEqual(text.splitlines(), [
            f"{Path(PY).name} -I -S bench/pdeath_exec.py RUNNER_PID -- SERVER_ARGV",
            "sha256 " + hashlib.sha256((ROOT / "bench" / "pdeath_exec.py").read_bytes()).hexdigest()])
        self.assertNotIn("server_launcher", (k.out / "manifest.json").read_text())

    def test_a_server_is_started_from_the_main_thread_only(self):
        import tests.test_qwen4_runner as T
        m = T.load()
        d = scratch(self)
        got = []

        def other():
            try:
                m.own_spawn(["true"], dict(os.environ), d / "log")
                got.append(None)
            except RuntimeError as e:
                got.append(str(e))
        t = threading.Thread(target=other, name="worker-1")
        t.start()
        t.join(30)
        self.assertEqual(len(got), 1)
        self.assertIn("is started from thread 'worker-1'", got[0] or "")

    def test_the_wrapper_exits_when_its_parent_is_not_the_one_it_was_given(self):
        p = subprocess.run([PY, "-I", "-S", str(ROOT / "bench" / "pdeath_exec.py"), "1", "--", "true"])
        self.assertEqual(p.returncode, 125)
        p = subprocess.run([PY, "-I", "-S", str(ROOT / "bench" / "pdeath_exec.py"), str(os.getpid()), "--", "true"])
        self.assertEqual(p.returncode, 0)

    def test_the_recorded_argv_is_the_servers_own_and_its_identity_is_recorded(self):
        import tests.test_qwen4_runner as T
        d = scratch(self)
        owned = d / "servers"
        m = T.load()
        m.OWNED = str(owned)   # BENCH_OWNED, as a driver gives it
        procs = Procs(self)
        proc = m.own_spawn(["sleep", "300"], dict(os.environ), d / "log")
        procs.fds.append(os.dup(proc._pidfd))
        self.assertEqual(proc._cmd, ["sleep", "300"])
        self.assertEqual(proc.args[-2:], ["sleep", "300"])
        self.assertEqual(proc.args[:len(m.SERVER_LAUNCHER)], m.SERVER_LAUNCHER)
        self.assertTrue(owned.exists(), "the server's identity was not recorded")
        self.assertEqual(owned.read_text(), f"{proc.pid} {proc._ino} server\n")
        # what it records is its pidfd's
        self.assertEqual(OWN.identity(proc.pid), proc._ino)
        with mock.patch.object(m, "gpu_mem_used_mib", lambda: None):
            m.stop_server(proc, settle_timeout=1)
        self.assertTrue(proc._reaped)


class TheGroupIsEndedBeforeTheReap(unittest.TestCase):
    """reap_server ends the server's group only while the leader is the runner's exited, unreaped child in a session
    of its own (its pid, the group's id, held by the zombie), and never once Popen.wait() has reaped it."""

    def test_killpg_comes_before_the_reap_and_only_then(self):
        import tests.test_qwen4_runner as T
        m = T.load()
        d = scratch(self)
        pidf = d / "holder.pid"
        proc = m.own_spawn([PY, "-c", T.DIES_AND_LEAVES, str(pidf)], dict(os.environ), d / "log")
        procs = Procs(self)
        procs.pin(int(wait_file(pidf, 30)))
        self.assertTrue(m.server_exited(proc, 30))
        calls = []
        real = m.os.killpg

        def spy(pgid, sig):
            calls.append((pgid, sig, proc.returncode))
            return real(pgid, sig)
        with mock.patch.object(m.os, "killpg", spy), mock.patch.object(m, "gpu_mem_used_mib", lambda: None):
            m.stop_server(proc, settle_timeout=1)
            # reaped: nothing more is sent to its group
            m.stop_server(proc, settle_timeout=1)
            self.assertEqual(m.reap_server(proc), 134)
        self.assertEqual(calls, [(proc.pid, signal.SIGKILL, None)])
        self.assertEqual((proc._reaped, proc.returncode), (True, 134))

    def test_the_group_is_not_ended_for_a_live_server_or_one_not_in_a_session_of_its_own(self):
        import tests.test_qwen4_runner as T
        m = T.load()
        d = scratch(self)
        proc = m.own_spawn(["sleep", "300"], dict(os.environ), d / "log")
        procs = Procs(self)
        procs.fds.append(os.dup(proc._pidfd))
        with self.assertRaises(RuntimeError) as e:
            m.reap_server(proc)
        self.assertIn("only while its leader is an exited, unreaped child", str(e.exception))
        signal.pidfd_send_signal(proc._pidfd, signal.SIGKILL)
        self.assertTrue(m.server_exited(proc, 10))
        proc._own_session = False
        with self.assertRaises(RuntimeError):
            m.reap_server(proc)
        proc._own_session = True
        self.assertEqual(m.reap_server(proc), -signal.SIGKILL)


class TheEnergySamplersSelection(unittest.TestCase):
    """bench/k_power.py and bench/k_sampler.py: this run's servers and runner from their records."""

    def test_a_decoy_server_of_the_run_by_name_and_environment_is_not_this_runs(self):
        import k_power
        import k_sampler
        d, procs = scratch(self), Procs(self)
        run = d / "run"
        run.mkdir()
        env = {**os.environ, "BENCH_OUT": f"{run}/sq1"}
        name = named_sleeper(d)
        real, real_fd = start([str(name), "300"], procs, env)
        decoy, decoy_fd = start([str(name), "300"], procs, env)
        owned, pids = d / "servers", d / "pids"
        pids.mkdir()
        OWN.record(owned, "server", real)
        # the old selection: by name and BENCH_OUT, or by BENCH_OUT alone
        old_servers = []
        for p in Path("/proc").iterdir():
            if p.name.isdigit():
                try:
                    if (p / "comm").read_text().strip() == "llama-server" and \
                            f"BENCH_OUT={run}/".encode() in (p / "environ").read_bytes():
                        old_servers.append(int(p.name))
                except OSError:
                    pass
        self.assertIn(decoy, old_servers)
        with mock.patch.dict(os.environ, {"BENCH_OWNED": str(owned), "BENCH_PIDS": str(pids)}):
            self.assertEqual([p for p, _ in k_power.run_servers(run)], [real])
            self.assertEqual([p for p, _, _ in k_sampler.bench_processes(run)], [real])
        with mock.patch.dict(os.environ, {"BENCH_OWNED": "", "BENCH_PIDS": ""}):
            self.assertEqual(k_power.run_servers(run), [])
            self.assertEqual(k_sampler.bench_processes(run), [])
        self.assertFalse(ended(decoy_fd, 0.1) or ended(real_fd, 0.1))

    def test_a_set_left_running_is_ended_by_its_record_and_a_decoy_set_is_not(self):
        import k_power
        d, procs = scratch(self), Procs(self)
        run = d / "run"
        run.mkdir()
        # a decoy whose argv reads as a set of this run: the old selection (argv by position, `run_sets` before)
        # took it
        fake = d / "k_power.py"
        fake.write_text("import time\ntime.sleep(300)\n")
        decoy, decoy_fd = start([PY, str(fake), "set", "280", "--run", str(run)], procs, session=False)
        old = []
        for q in Path("/proc").iterdir():
            if q.name.isdigit():
                try:
                    argv = (q / "cmdline").read_bytes().decode(errors="replace").split("\0")
                except OSError:
                    continue
                if len(argv) > 5 and argv[1].endswith("k_power.py") and argv[2] == "set" and argv[4:6] == ["--run", str(run)]:
                    old.append(int(q.name))
        self.assertEqual(old, [decoy])
        script = f'python3 {OWN_PY} --record {k_power.sets_file(run)} set $$ || exit 125; sleep 300 & wait'
        real, real_fd = start(["bash", "-c", script], procs)
        wait_file(k_power.sets_file(run))
        log: list = []
        got = k_power.end_sets(run, log, wait_s=5)
        self.assertEqual([p for p, _, _ in got], [real])
        self.assertTrue(ended(real_fd), "the recorded set was not ended")
        self.assertFalse(ended(decoy_fd, 0.5), "a decoy set was signalled")
        self.assertIn("ended the sets of this run left running", log[0])


DRIVERS = ("run_a.sh", "run_b.sh", "run_d.sh", "run_l3.sh", "run_replay.sh")


def driver_functions(name: str) -> str:
    """A driver's own spawn, alive, pid_of and stop (and run_d.sh's run_servers), as it defines them."""
    src = (ROOT / "bench" / name).read_text()
    i = src.index("OWN=bench/own_signal.py\n")
    j = src.index("\n}\n", src.index("stop() {", i)) + 3
    return src[i:j]


class TheDriversStop(unittest.TestCase):
    """Each driver's spawn records the identity of what it starts, and its stop signals that identity's tree and
    nothing else: a decoy in the driver's own session survives a record of 0, which `pkill -s 0` would have
    reached, and the job is stopped."""

    def test_each_drivers_stop_ends_its_job_and_refuses_a_record_of_zero(self):
        for name in DRIVERS:
            with self.subTest(driver=name):
                d, procs = scratch(self), Procs(self)
                body = textwrap.dedent(f"""\
                    # neither holds the test's pipe: the test reads the driver's output to its end
                    sleep 300 > /dev/null 2>&1 & echo $! > {d}/decoy
                    spawn job bash -c 'sleep 300 & echo $! > {d}/kid; wait' > /dev/null 2>&1 || exit 3
                    while [ ! -s {d}/kid ]; do sleep 0.02; done
                    alive job && echo alive-before
                    cp "$PIDS/job" {d}/job_record
                    while [ ! -e {d}/go ]; do sleep 0.02; done
                    stop job
                    alive job || echo gone-after
                    # a torn record, and one of 0: refused, nothing signalled
                    echo "0 5 job" > "$PIDS/zero"; stop zero; echo "zero-done"
                    echo "" > "$PIDS/empty"; stop empty; echo "empty-done"
                    """)
                # the decoy and the job's child are pinned while the driver waits for `go`
                p = subprocess.Popen(["bash", "-c", "set -u\ndeclare -A WAITPID=()\nPIDS=" + str(d / "pids")
                                      + "\nmkdir -p \"$PIDS\"\ncd " + str(ROOT) + "\n" + driver_functions(name)
                                      + "\n" + body], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     start_new_session=True)
                procs.pin(p.pid)
                decoy_fd = procs.pin(int(wait_file(d / "decoy")))
                kid_fd = procs.pin(int(wait_file(d / "kid")))
                wait_file(d / "job_record")
                (d / "go").write_text("go")
                out, err = p.communicate(timeout=60)
                self.assertEqual(p.returncode, 0, err)
                self.assertIn("alive-before", out)
                self.assertIn("gone-after", out)
                self.assertIn("zero-done", out)
                self.assertIn("empty-done", out)
                self.assertEqual((d / "job_record").read_text().split()[2], "job")
                self.assertTrue(ended(kid_fd), "the job's child was not stopped")
                self.assertFalse(ended(decoy_fd, 0.3), "a decoy in the driver's session was signalled")


    # the drivers' stop before this branch: a session's id from the record, signalled with pkill -s
    OLD_STOP = textwrap.dedent("""\
        stop() {
          local name=$1 sid i
          if [ -s "$PIDS/$name" ]; then
            sid=$(cat "$PIDS/$name")
            pkill -TERM -s "$sid" 2>/dev/null
            for i in $(seq 1 20); do pgrep -s "$sid" >/dev/null 2>&1 || break; sleep 0.1; done
            pkill -KILL -s "$sid" 2>/dev/null
          fi
          rm -f "$PIDS/$name"
        }
        """)

    def test_the_old_stop_reaches_a_decoy_in_the_drivers_session_on_a_record_of_zero(self):
        # the verifier's known positive, in the test: the old stop given a record of 0 signals its own session
        d, procs = scratch(self), Procs(self)
        body = textwrap.dedent(f"""\
            sleep 300 > /dev/null 2>&1 & echo $! > {d}/decoy
            while [ ! -e {d}/go ]; do sleep 0.02; done
            echo 0 > "$PIDS/zero"; stop zero
            sleep 300
            """)
        p = subprocess.Popen(["bash", "-c", "PIDS=" + str(d / "pids") + "\nmkdir -p \"$PIDS\"\n" + self.OLD_STOP + body],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        procs.pin(p.pid)
        decoy_fd = procs.pin(int(wait_file(d / "decoy")))
        (d / "go").write_text("go")
        self.assertTrue(ended(decoy_fd, 10), "the old stop spared the decoy")
        p.wait(10)

    def test_a_spawn_whose_record_does_not_come_kills_its_job(self):
        # the record's helper hangs: after 5 s spawn fails, and the job it started, still this shell's, is killed
        for name in DRIVERS:
            with self.subTest(driver=name):
                d, procs = scratch(self), Procs(self)
                # the hanging helper writes its pid, so the test ends it (the job's kill does not reach it)
                (d / "hang.py").write_text(f"import os, time\nopen({str(d / 'hang')!r}, 'w').write(str(os.getpid()))\n"
                                           "time.sleep(300)\n")
                body = textwrap.dedent(f"""\
                    OWN={d}/hang.py
                    spawn job sleep 300 > /dev/null 2>&1 && echo spawned || echo refused
                    echo "${{WAITPID[job]}}" > {d}/job
                    # the job, this shell's unreaped child, dead (a zombie) within 2 s of spawn's return, or left running
                    j=${{WAITPID[job]}}; dead=0
                    for i in $(seq 1 200); do
                      st=$(cut -d')' -f2 "/proc/$j/stat" 2>/dev/null | cut -d' ' -f2)
                      case "$st" in Z|"") dead=1; break ;; esac; sleep 0.01
                    done
                    [ "$dead" = 1 ] || {{ echo left-running; kill -KILL "$j"; }}
                    wait "${{WAITPID[job]}}" 2>/dev/null; echo "waited $?"
                    """)
                p = subprocess.run(["bash", "-c", "set -u\ndeclare -A WAITPID=()\nPIDS=" + str(d / "pids")
                                    + "\nmkdir -p \"$PIDS\"\ncd " + str(ROOT) + "\n" + driver_functions(name) + "\n"
                                    + body], capture_output=True, text=True, timeout=60, start_new_session=True)
                with contextlib.suppress(ProcessLookupError):
                    procs.pin(int(wait_file(d / "hang")))
                self.assertIn("refused", p.stdout)
                # the job was killed by spawn (SIGKILL, 128 + 9), not left to run
                self.assertNotIn("left-running", p.stdout)
                self.assertIn("waited 137", p.stdout, p.stderr)


def driver_lines(name: str, pattern: str) -> str:
    """The driver's own lines that match pattern (a regular expression over its text), as it has them."""
    import re
    src = (ROOT / "bench" / name).read_text()
    m = re.search(pattern, src, re.M | re.S)
    assert m, (name, pattern)
    return textwrap.dedent(m.group(0))


LEAK = r"^\s*# the leak check: any process a record here names that still runs\n.*?^\s*fi\n"
SERVERS_STOP = r"^\s*\[ -e \"\$PIDS/servers\" \] && python3 \"\$OWN\" --stop 10 \"\$PIDS/servers\" >&2\n"


class TheDriversCleanupLines(unittest.TestCase):
    """The cleanup's lines that read the records: the servers the runner recorded are stopped from that record
    (run_a, run_d, run_replay), and the leak check lists what a record names that still runs (all five)."""

    def sandbox(self, d: Path, lines: str) -> subprocess.CompletedProcess:
        script = f"set -u\nPIDS={d}/pids\nOUT={d}/out\nmkdir -p \"$PIDS\" \"$OUT\"\nOWN={OWN_PY}\n" + lines
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                              start_new_session=True)

    def test_the_recorded_servers_are_stopped_and_a_decoy_is_not(self):
        for name in ("run_a.sh", "run_d.sh", "run_replay.sh"):
            with self.subTest(driver=name):
                d, procs = scratch(self), Procs(self)
                (d / "pids").mkdir()
                server, server_fd = start(["sleep", "300"], procs)
                decoy, decoy_fd = start(["sleep", "300"], procs)
                OWN.record(d / "pids" / "servers", "server", server)
                p = self.sandbox(d, driver_lines(name, SERVERS_STOP))
                self.assertIn(f"server {server}: TERM", p.stderr)
                self.assertTrue(ended(server_fd), "the recorded server was not stopped")
                self.assertFalse(ended(decoy_fd, 0.3))

    def test_the_leak_check_writes_what_still_runs_and_nothing_when_none_does(self):
        for name in DRIVERS:
            with self.subTest(driver=name):
                d, procs = scratch(self), Procs(self)
                (d / "pids").mkdir()
                lines = driver_lines(name, LEAK)
                p = self.sandbox(d, lines)
                self.assertFalse((d / "out" / "LEAKED.txt").exists(), p.stderr)
                left, left_fd = start(["sleep", "300"], procs)
                gone, gone_fd = start(["sleep", "300"], procs)
                OWN.record(d / "pids" / "tele", "tele", left)
                OWN.record(d / "pids" / "host", "host", gone)
                signal.pidfd_send_signal(gone_fd, signal.SIGKILL)
                self.assertTrue(ended(gone_fd))
                time.sleep(0.05)
                p = self.sandbox(d, lines)
                self.assertTrue((d / "out" / "LEAKED.txt").exists(), "the leak check wrote nothing")
                self.assertEqual((d / "out" / "LEAKED.txt").read_text().split(),
                                 ["tele", str(left), str(OWN.identity(left))])
                self.assertIn("still running after the cleanup", p.stderr)


# run_l1.sh and run_l2.sh: their cleanup, as each has it, with the card's commands stubbed
L_STUBS = "sudo() { :; }\nnvidia-smi() { echo 420; }\nTAKEN=()\n"


def l_cleanup(name: str) -> str:
    src = (ROOT / "bench" / name).read_text()
    i = src.index("TELE=")
    j = src.index("\n}\n", src.index("cleanup() {", i)) + 3
    return src[i:j]


class TheLDriversCleanup(unittest.TestCase):
    def run_l(self, name: str, d: Path, body: str) -> subprocess.CompletedProcess:
        script = (f"set -u\nOUT={d}/out\nmkdir -p \"$OUT\"\ncd {ROOT}\n" + L_STUBS + l_cleanup(name) + "\n" + body)
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                              start_new_session=True)

    REC = "bash -c 'python3 bench/own_signal.py --record \"$0\" \"$1\" $$ || exit 125; shift; exec \"$@\"'"

    def test_l2_a_normal_end_writes_no_interrupted_row(self):
        d = scratch(self)
        p = self.run_l("run_l2.sh", d, "cleanup\n")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("interrupted", (d / "out" / "index.tsv").read_text() if (d / "out" / "index.tsv").exists()
                         else "")

    def test_l2_a_child_that_ended_writes_no_interrupted_row(self):
        d = scratch(self)
        body = (f"setsid {self.REC} \"$IDS/child\" child true & CHILD=$!; CUR=x; wait \"$CHILD\"\ncleanup\n")
        p = self.run_l("run_l2.sh", d, body)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse((d / "out" / "index.tsv").exists() and "interrupted" in (d / "out" / "index.tsv").read_text())

    def test_l2_a_running_child_is_stopped_and_its_row_written(self):
        d, procs = scratch(self), Procs(self)
        body = (f"setsid {self.REC} \"$IDS/child\" child bash -c 'sleep 300 & echo $! > {d}/kid; wait' "
                f"> /dev/null 2>&1 & CHILD=$!; "
                f"CUR=tag1\nwhile [ ! -s {d}/kid ]; do sleep 0.02; done\nwhile [ ! -e {d}/go ]; do sleep 0.02; done\n"
                "cleanup\n")
        script = (f"set -u\nOUT={d}/out\nmkdir -p \"$OUT\"\ncd {ROOT}\n" + L_STUBS + l_cleanup("run_l2.sh") + "\n" + body)
        p = subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=True)
        procs.pin(p.pid)
        kid_fd = procs.pin(int(wait_file(d / "kid")))
        (d / "go").write_text("go")
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 0, err)
        self.assertTrue(ended(kid_fd), "the running child's tree was not stopped")
        self.assertRegex((d / "out" / "index.tsv").read_text(), r"^interrupted\ttag1\t")

    def test_l1_and_l2_stop_the_telemetry_by_its_record(self):
        for name in ("run_l1.sh", "run_l2.sh"):
            with self.subTest(driver=name):
                d, procs = scratch(self), Procs(self)
                decoy, decoy_fd = start(["sleep", "300"], procs)
                body = (f"{self.REC} \"$IDS/tele\" tele bash -c 'echo $$ > {d}/tele; exec sleep 300' > /dev/null 2>&1 & "
                        "TELE=$!\n"
                        f"while [ ! -s {d}/tele ] || [ ! -s \"$IDS/tele\" ]; do sleep 0.02; done\n"
                        f"while [ ! -e {d}/go ]; do sleep 0.02; done\ncleanup\n")
                script = (f"set -u\nOUT={d}/out\nmkdir -p \"$OUT\"\ncd {ROOT}\n" + L_STUBS + l_cleanup(name) + "\n" + body)
                p = subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, start_new_session=True)
                procs.pin(p.pid)
                tele_fd = procs.pin(int(wait_file(d / "tele")))
                (d / "go").write_text("go")
                out, err = p.communicate(timeout=60)
                self.assertEqual(p.returncode, 0, err)
                self.assertTrue(ended(tele_fd), "the telemetry was not stopped")
                self.assertFalse(ended(decoy_fd, 0.3))


if __name__ == "__main__":
    unittest.main()
