"""tests/run_parallel.py: its verdict both ways, and what each of its processes is given.

Each test copies the runner into a tree of its own whose tests/ holds only the probes written here,
runs it there and reads its last lines: OK only when every probe passed, and FAILED, with the class
named, for a failure, an error, a crash, a module that does not import and a count of tests run that
differs from the count discovered. Two probes take the same fixed port at once, each in its own
process's network namespace; one reads a file made unreadable, which must stay unreadable.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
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
class TakesThePort{n}(unittest.TestCase):
    def test_holds_18131_for_a_while(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 18131))
            s.listen()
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
LEAVES = '''
import subprocess, unittest
class LeavesAProcess(unittest.TestCase):
    def test_starts_a_sleep_it_does_not_stop(self):
        subprocess.Popen(["sleep", "300"], start_new_session=True)
'''


def tree(case: unittest.TestCase, probes: dict[str, str]) -> Path:
    d = Path(tempfile.mkdtemp(prefix="qwen4-rp-"))
    case.addCleanup(shutil.rmtree, d, ignore_errors=True)
    (d / "tests").mkdir()
    (d / "tests" / "__init__.py").write_text("")
    (d / "tests" / "run_parallel.py").write_text(RUNNER.read_text())
    for name, src in probes.items():
        (d / "tests" / f"test_{name}.py").write_text(textwrap.dedent(src))
    return d


def run(d: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, XDG_CACHE_HOME=str(d / "cache"), TMPDIR=str(d), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", str(d / "tests" / "run_parallel.py"), "-j", "4", *args],
                          cwd=d, env=env, capture_output=True, text=True, timeout=300)


def last(p: subprocess.CompletedProcess) -> list[str]:
    return [x for x in p.stdout.splitlines() if x.strip()][-2:]


class TheVerdict(unittest.TestCase):

    def test_all_passing_is_ok_with_the_skip_counted(self):
        d = tree(self, {"pass": PASS, "port1": PORT.format(n=1), "port2": PORT.format(n=2), "perm": UNREADABLE})
        p = run(d)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertRegex(last(p)[0], r"^Ran 7 tests in \d+\.\d{3}s$")
        self.assertEqual(last(p)[1], "OK (skipped=1)")

    def test_a_failure_an_error_and_a_crash_each_fail_it(self):
        for name, src, word in (("fail", FAIL, "failures=1"), ("error", ERROR, "errors=1"),
                                ("crash", CRASH, "errors=1")):
            with self.subTest(probe=name):
                d = tree(self, {"pass": PASS, name: src})
                p = run(d)
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertTrue(last(p)[1].startswith("FAILED (") and word in last(p)[1], last(p))
                self.assertIn(f"failing classes: tests.test_{name}.", p.stdout)
        self.assertIn("CRASHED: tests.test_crash.Crashes", p.stdout)
        self.assertIn("COUNT: discovered 4 tests, ran 3", p.stdout)

    def test_a_module_that_does_not_import_fails_it(self):
        d = tree(self, {"pass": PASS, "broken": BROKEN})
        p = run(d)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("errors=1", last(p)[1])
        self.assertIn("IMPORT ERROR: tests.test_broken", p.stdout)

    def test_a_process_left_behind_is_killed_and_named(self):
        d = tree(self, {"pass": PASS, "leaves": LEAVES})
        p = run(d)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("LEFT 1 processes, killed: tests.test_leaves.LeavesAProcess", p.stdout)

    def test_only_narrows_the_classes_and_the_count(self):
        d = tree(self, {"pass": PASS, "fail": FAIL})
        p = run(d, "--only", "test_pass")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertRegex(last(p)[0], r"^Ran 3 tests in ")


class TheSuitesCount(unittest.TestCase):

    def test_the_runner_discovers_what_unittest_discover_runs(self):
        # the same loader and start directory as `python3 -m unittest discover -s tests -t .`
        p = subprocess.run([sys.executable, "-B", str(RUNNER), "--list"], cwd=ROOT, capture_output=True, text=True,
                           timeout=600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(p.returncode, 0, p.stderr)
        n = int(p.stdout.splitlines()[-1].split()[0])
        loader = unittest.TestLoader()
        self.assertEqual(n, loader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT)).countTestCases())


if __name__ == "__main__":
    unittest.main()
