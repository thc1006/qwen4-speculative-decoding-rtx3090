"""The CI workflow and the options of tests/mutate.py that its mutation job uses.

Shards 0 to N-1 of tests/mutate.py take every mutation once, so the matrix in
.github/workflows/ci.yml is the whole run only when it lists every shard of the
N its command divides by. A list one short would leave a sixteenth of the
mutations unrun and every job green.

A runner lacks the model files, the llama.cpp clone and the sibling
repositories, so some tests are skipped there and their mutations would read as
SURVIVED; with --unchecked-if-skipped a mutation whose test is skipped with its
defect in and without is UNCHECKED, counted apart from the problems.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def mutate():
    spec = importlib.util.spec_from_file_location("mutate_for_ci", ROOT / "tests" / "mutate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def workflow() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


# mutate.py's bucket line, before the last line: assertion kills, survived, unchecked
BUCKETS = ("buckets: assertion kill {}, error kill 0, timeout 0, survived {}, unchecked {}, not executed 0 "
           "(caught: assertion kills alone; any error in a run makes it an error kill)")


class TheShards(unittest.TestCase):

    def test_the_arguments_are_one_shard_of_n_and_the_flag(self):
        m = mutate()
        flag = "--unchecked-if-skipped"
        self.assertEqual(m.options([]), (None, False))
        self.assertEqual(m.options(["--shard=0/16"]), ((0, 16), False))
        self.assertEqual(m.options(["--shard=15/16"]), ((15, 16), False))
        self.assertEqual(m.options(["--shard=0/1"]), ((0, 1), False))
        self.assertEqual(m.options([flag]), (None, True))
        self.assertEqual(m.options(["--shard=1/2", flag]), ((1, 2), True))
        self.assertEqual(m.options([flag, "--shard=1/2"]), ((1, 2), True))
        for bad in (["--shard=16/16"], ["--shard=17/16"], ["--shard=-1/4"], ["--shard=1/0"], ["--shard=0/0"],
                    ["--shard=a/b"], ["--shard=1"], ["--shard=1/2/3"], ["--shard=\u0663/4"], ["--shard=1/\u0664"],
                    ["--shard= 1/2"], ["--shard=1/2", "--shard=0/2"], ["--shards=1/2"], ["x"], ["--shard="],
                    [flag, flag], [flag, "x"], ["--unchecked-if-skipped=1"]):
            with self.subTest(argv=bad):
                with self.assertRaises(SystemExit) as cm:
                    m.options(bad)
                self.assertIn("--shard=I/N", str(cm.exception))

    def test_the_shards_of_one_n_take_every_mutation_once(self):
        m = mutate()
        whole = m.MUTATIONS
        self.assertEqual([id(x) for x in m.picked(None)], [id(x) for x in whole])
        for n in (1, 2, 3, 16, 17):
            with self.subTest(n=n):
                seen = [id(x) for i in range(n) for x in m.picked((i, n))]
                self.assertEqual(sorted(seen), sorted(id(x) for x in whole))
                self.assertEqual(len(seen), len(set(seen)))
                # each shard in the list's order, the index leaving i when divided by n
                for i in range(n):
                    self.assertEqual([id(x) for x in m.picked((i, n))], [id(x) for x in whole[i::n]])

    @staticmethod
    def stubbed(m, mutations, skips=(), skipped_mutated=()):
        """main() with mirrors of one file, x.txt, and no test run: run() answers "skipped" for a test in
        `skips` on the unmutated file and for one in `skipped_mutated` with the defect in, "ok" for the
        others unmutated and "failed" with the defect in. The controls and the mutations run are recorded."""
        m.MUTATIONS = mutations
        log = {"controls": [], "mutations": [], "mirrors": 0}

        def mirror(dst):
            log["mirrors"] += 1
            (dst / "x.txt").write_text("good\n")

        def run(test, cwd, killed=None, alive=None, errs=None):
            if (cwd / "x.txt").read_text() == "good\n":
                log["controls"].append(test)
                return "skipped" if test in skips else "ok"
            log["mutations"].append(test)
            return "skipped" if test in skipped_mutated else "failed"
        m.mirror, m.run = mirror, run
        return log

    def main(self, m, argv, jobs):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"MUTATE_JOBS": jobs}), contextlib.redirect_stdout(out):
            rc = m.main(argv)
        return rc, out.getvalue().splitlines()

    def test_a_shard_runs_its_mutations_and_their_controls_alone(self):
        muts = [(f"m{k}", "x.txt", "good", "bad", f"t{k % 3}") for k in range(7)]
        for jobs in ("1", "2"):
            with self.subTest(jobs=jobs):
                m = mutate()
                log = self.stubbed(m, muts)
                rc, lines = self.main(m, ["--shard=1/3"], jobs)
                self.assertEqual(rc, 0)
                # a pool takes them in any order; the lines are printed in the list's
                self.assertEqual(sorted(log["mutations"]), ["t1", "t1"])
                self.assertEqual(sorted(log["controls"]), ["t1"])
                self.assertEqual(lines, ["caught   m1", "caught   m4", BUCKETS.format(2, 0, 0),
                                         "shard 1/3: 2 of 7 mutations, 0 problems"])

    def test_the_whole_run_keeps_its_line(self):
        muts = [(f"m{k}", "x.txt", "good", "bad", f"t{k % 3}") for k in range(7)]
        for jobs in ("1", "2"):
            with self.subTest(jobs=jobs):
                m = mutate()
                log = self.stubbed(m, muts)
                rc, lines = self.main(m, [], jobs)
                self.assertEqual(rc, 0)
                self.assertEqual(sorted(log["mutations"]), sorted(f"t{k % 3}" for k in range(7)))
                self.assertEqual(sorted(log["controls"]), ["t0", "t1", "t2"])
                self.assertEqual(lines, [f"caught   m{k}" for k in range(7)]
                                 + [BUCKETS.format(7, 0, 0), "7 mutations, 0 problems"])

    def test_a_skipped_control_leaves_its_mutations_unchecked_only_when_asked(self):
        # t1 is skipped with its defect in and without; t2 is skipped without, and with the defect in it
        # fails an assertion before it would skip, which catches the defect
        muts = [(f"m{k}", "x.txt", "good", "bad", f"t{k % 3}") for k in range(7)]
        why = "its test is skipped here, with the defect in and without (t1)"
        for jobs in ("1", "2"):
            with self.subTest(jobs=jobs):
                m = mutate()
                log = self.stubbed(m, muts, skips={"t1", "t2"}, skipped_mutated={"t1"})
                rc, lines = self.main(m, ["--unchecked-if-skipped"], jobs)
                self.assertEqual(rc, 0)
                # every mutation is run, the skipped controls' too
                self.assertEqual(sorted(log["mutations"]), sorted(f"t{k % 3}" for k in range(7)))
                self.assertEqual(lines, ["caught   m0", f"UNCHECKED m1: {why}", "caught   m2", "caught   m3",
                                         f"UNCHECKED m4: {why}", "caught   m5", "caught   m6", BUCKETS.format(5, 0, 2),
                                         "7 mutations, 2 unchecked (their tests are skipped here), 0 problems"])
                rc, lines = self.main(m, ["--shard=1/3", "--unchecked-if-skipped"], jobs)
                self.assertEqual(rc, 0)
                self.assertEqual(lines[-1], "shard 1/3: 2 of 7 mutations, 2 unchecked (their tests are skipped here), "
                                            "0 problems")
                # without the flag, they survive as before
                rc, lines = self.main(m, ["--shard=1/3"], jobs)
                self.assertEqual(rc, 1)
                self.assertEqual(lines, ["SURVIVED m1", "SURVIVED m4", BUCKETS.format(0, 2, 0),
                                         "shard 1/3: 2 of 7 mutations, 2 problems"])
                # a test that runs and passes with the defect in survived, its control skipped or not
                m = mutate()
                self.stubbed(m, muts, skips={"t1"})
                m.run = (lambda run: lambda test, cwd, killed=None, alive=None, errs=None: "ok" if test == "t1" and
                         (cwd / "x.txt").read_text() == "bad\n" else run(test, cwd, killed, alive, errs))(m.run)
                rc, lines = self.main(m, ["--shard=1/3", "--unchecked-if-skipped"], jobs)
                self.assertEqual((rc, lines[0]), (1, "SURVIVED m1"))

    def test_a_test_skipped_whole_is_skipped_and_one_skipped_in_part_is_ok(self):
        m = mutate()
        d = Path(tempfile.mkdtemp(prefix="qwen4-test-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "t_skip.py").write_text(
            "import unittest\n"
            "class All(unittest.TestCase):\n"
            "    def test_a(self):\n        self.skipTest('not here')\n"
            "class Part(unittest.TestCase):\n"
            "    def test_a(self):\n        self.skipTest('not here')\n"
            "    def test_b(self):\n        pass\n"
            "class Sub(unittest.TestCase):\n"
            "    def test_one_of_two(self):\n"
            "        for i in range(2):\n"
            "            with self.subTest(i=i):\n"
            "                if i == 0:\n                    self.skipTest('not here')\n"
            "    def test_both(self):\n"
            "        for i in range(2):\n"
            "            with self.subTest(i=i):\n                self.skipTest('not here')\n")
        self.assertEqual(m.run("t_skip.All", d), "skipped")
        self.assertEqual(m.run("t_skip.All.test_a", d), "skipped")
        self.assertEqual(m.run("t_skip.Part", d), "ok")
        self.assertEqual(m.run("t_skip.Part.test_b", d), "ok")
        # unittest prints "Ran 1 test" and "OK (skipped=1)" for both: a subtest that passed is a test that ran
        self.assertEqual(m.run("t_skip.Sub.test_one_of_two", d), "ok")
        self.assertEqual(m.run("t_skip.Sub.test_both", d), "skipped")
        # a mutation whose test is skipped once the defect is in survived: nothing checked it; when its
        # control was skipped too, it is unchecked
        (d / "x.txt").write_text("good\n")
        with mock.patch.object(m, "run", lambda test, cwd, killed=None, alive=None, errs=None: "skipped"):
            self.assertEqual(m.one(("x", "x.txt", "good", "bad", "t"), d), ("SURVIVED x", 1))
            self.assertEqual(m.one(("x", "x.txt", "good", "bad", "t"), d, True),
                             ("UNCHECKED x: its test is skipped here, with the defect in and without (t)", 0))
        with mock.patch.object(m, "run", lambda test, cwd, killed=None, alive=None, errs=None: "failed"):
            self.assertEqual(m.one(("x", "x.txt", "good", "bad", "t"), d, True), ("caught   x", 0))
        # a process that outlived the kill is a problem, the test skipped or not
        with mock.patch.object(m, "run", lambda test, cwd, killed=None, alive=None, errs=None:
                               (alive.append(7), "skipped")[1]):
            self.assertEqual(m.one(("x", "x.txt", "good", "bad", "t"), d, True),
                             ("ERRORED  x: 1 processes it left still lived after the kill", 1))
        self.assertEqual((d / "x.txt").read_text(), "good\n")

    def test_an_empty_shard_is_refused(self):
        m = mutate()
        log = self.stubbed(m, [(f"m{k}", "x.txt", "good", "bad", "t") for k in range(5)])
        rc, lines = self.main(m, ["--shard=6/9"], "1")
        self.assertEqual(rc, 1)
        self.assertEqual(lines, ["shard 6/9: no mutation in this shard of 5"])
        self.assertEqual(log, {"controls": [], "mutations": [], "mirrors": 0})


class TheWorkflow(unittest.TestCase):

    def test_the_matrix_is_every_shard_of_the_divisor(self):
        text = workflow()
        lists = re.findall(r"^ +shard: \[([0-9, ]*)\]$", text, re.M)
        divisors = re.findall(r"python3 tests/mutate\.py --unchecked-if-skipped --shard=\$\{\{ matrix\.shard \}\}/([0-9]+) "
                              r'\| tee "\$RUNNER_TEMP/mutate\.log"$', text, re.M)
        # the shard's UNCHECKED are checked against the same N
        checked = re.findall(r'python3 tests/ci_expected\.py unchecked \$\{\{ matrix\.shard \}\}/([0-9]+) '
                             r'"\$RUNNER_TEMP/mutate\.log"$', text, re.M)
        self.assertEqual(checked, divisors)
        self.assertEqual(len(lists), 1, lists)
        self.assertEqual(len(divisors), 1, divisors)
        n = int(divisors[0])
        self.assertEqual([int(x) for x in lists[0].split(",")], list(range(n)))
        self.assertGreater(n, 1)
        # one test at a time: a control of Phase K's driver failed with two
        self.assertEqual(text.count('\n          MUTATE_JOBS: "1"\n'), 1)

    def test_no_step_ignores_a_failure(self):
        # a job's verdict is the exit status of what it checks
        text = workflow()
        for bad in ("|| true", "|| :", "continue-on-error", "set +e"):
            with self.subTest(text=bad):
                self.assertNotIn(bad, text)
        # a job or step skipped by `if:` counts as passed; a `shell:` of its own could drop pipefail
        self.assertEqual(re.findall(r"^ *(?:- )?if:.*$", text, re.M), [])
        self.assertEqual(re.findall(r"^ *(?:- )?shell:.*$", text, re.M), ["    shell: bash"])
        self.assertIn("defaults:\n  run:\n    shell: bash\n", text)

    def test_each_job_runs_on_a_pinned_label_with_what_its_tests_need(self):
        text = workflow()
        jobs = re.split(r"^  (?=[a-z]+:\n)", text.split("\njobs:\n", 1)[1], flags=re.M)
        jobs = {j.split(":", 1)[0]: j for j in jobs if j.strip()}
        self.assertEqual(sorted(jobs), ["mutation", "static", "total", "unit"])
        checkout = "      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1\n        with:\n"
        for name, body in jobs.items():
            with self.subTest(job=name):
                self.assertEqual(re.findall(r"^    runs-on: (.*)$", body, re.M), ["ubuntu-24.04"])
                self.assertRegex(body, r"\n    timeout-minutes: [0-9]+\n")
                # the token is not left in the checkout's git config for the tests to read
                self.assertEqual(body.count("actions/checkout@"), 1)
                depth = "          fetch-depth: 0\n" if name == "unit" else ""
                self.assertIn(checkout + depth + "          persist-credentials: false\n", body)
                setup = "      - name: user namespaces, and no snap mounted\n        run: bash .github/runner_setup.sh\n"
                if name in ("unit", "mutation"):
                    # tests/run_parallel.py and analysis/n_grade.py make user namespaces, which AppArmor
                    # restricts on this image, before the step that runs tests
                    self.assertEqual(body.count(setup), 1)
                    self.assertLess(body.index(setup), body.index("python3 tests/"))
                else:
                    self.assertNotIn(setup, body)
        # tests read past commits, in the unit job; the mutation job's mirrors have no .git
        self.assertEqual(text.count("fetch-depth"), 1)
        self.assertIn("    needs: mutation\n", jobs["total"])
        self.assertIn('        run: python3 tests/ci_expected.py total "$RUNNER_TEMP/shards"\n', jobs["total"])
        self.assertIn("          name: mutate-log-${{ matrix.shard }}\n          path: ${{ runner.temp }}/mutate.log\n",
                      jobs["mutation"])

    def test_the_runner_setup_lifts_the_restriction_and_leaves_no_snap(self):
        text = (ROOT / ".github" / "runner_setup.sh").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("#!/bin/bash\n"))
        self.assertIn("\nset -euo pipefail\n", text)
        # nowhere but on a GitHub-hosted runner, and before anything else it does
        guard = ('\nif [ "${GITHUB_ACTIONS:-}" != true ] || [ "${RUNNER_ENVIRONMENT:-}" != github-hosted ]; then\n')
        self.assertIn(guard, text)
        self.assertLess(text.index(guard), text.index("sudo"))
        self.assertIn("\n  sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0\n", text)
        for units in ("disable --now", "mask"):
            with self.subTest(units=units):
                self.assertIn(f"\nsudo systemctl {units} snapd.socket snapd.service lxd-installer.socket\n", text)
        # the type from findmnt, not from a field of mountinfo, whose place moves with the optional fields
        self.assertIn("\n  findmnt -rn -t squashfs -o TARGET || rc=$?\n  [ \"$rc\" -le 1 ]\n", text)
        self.assertNotIn("$9", text)
        self.assertIn('\nif [ -n "$left" ]; then\n  echo "squashfs mounts left: $left" >&2\n  exit 1\nfi\n', text)
        self.assertIn("\nif ! unshare -r -n -m -p -f --mount-proc true; then\n", text)

    def setup_run(self, findmnt_rc=0, mounted=False, umount_works=True, unshare_rc=0):
        """runner_setup.sh past its guard, every command that would change the host a stand-in that writes
        down that it ran: sudo runs nothing (its umount removes the stand-in mount when umount_works),
        findmnt prints the stand-in mount while it is there and exits findmnt_rc, 1 when there is none,
        and unshare exits unshare_rc. (exit code, stdout, stderr, the log)"""
        d = Path(tempfile.mkdtemp(prefix="qwen4-test-"))
        self.addCleanup(shutil.rmtree, d, True)
        log, mount = d / "ran.log", d / "mounted"
        if mounted:
            mount.write_text("/snap/core22/1\n")
        rm = f"rm -f {mount}" if umount_works else ":"
        stubs = {
            "sudo": f'echo "sudo $*" >> {log}\n[ "$1" = umount ] && {rm}\nexit 0\n',
            "systemctl": f'echo "systemctl $*" >> {log}\nexit 0\n',
            "findmnt": (f'echo "findmnt $*" >> {log}\n[ {findmnt_rc} -ne 0 ] && exit {findmnt_rc}\n'
                        f'[ -e {mount} ] || exit 1\ncat {mount}\nexit 0\n'),
            "unshare": f'echo "unshare $*" >> {log}\n[ "$1" = --version ] && exit 0\nexit {unshare_rc}\n',
        }
        for name, body in stubs.items():
            (d / name).write_text("#!/bin/sh\n" + body)
            (d / name).chmod(0o755)
        env = {"PATH": f"{d}:/usr/bin:/bin", "HOME": str(d), "GITHUB_ACTIONS": "true",
               "RUNNER_ENVIRONMENT": "github-hosted"}
        p = subprocess.run(["bash", str(ROOT / ".github" / "runner_setup.sh")], env=env, capture_output=True,
                           text=True, timeout=60)
        return p.returncode, p.stdout, p.stderr, (log.read_text() if log.exists() else "")

    def test_the_runner_setup_past_its_guard(self):
        rc, out, err, log = self.setup_run()
        self.assertEqual(rc, 0, err)
        self.assertIn("sudo systemctl mask snapd.socket snapd.service lxd-installer.socket\n", log)
        self.assertIn("unshare -r -n -m -p -f --mount-proc true\n", log)
        self.assertNotIn("sudo umount", log)
        # a squashfs mount is unmounted, and the check after finds none
        rc, out, err, log = self.setup_run(mounted=True)
        self.assertEqual(rc, 0, err)
        self.assertIn("sudo umount /snap/core22/1\n", log)
        # one that stays mounted fails it
        rc, out, err, log = self.setup_run(mounted=True, umount_works=False)
        self.assertEqual(rc, 1)
        self.assertIn("squashfs mounts left: /snap/core22/1", err)
        # findmnt failing is not "none found"
        rc, out, err, log = self.setup_run(findmnt_rc=2)
        self.assertEqual(rc, 1)
        self.assertNotIn("unshare -r", log)
        # the namespaces not made fails it
        rc, out, err, log = self.setup_run(unshare_rc=1)
        self.assertEqual(rc, 1)
        self.assertIn("an unprivileged user namespace with network, mount and PID namespaces cannot be made here", err)

    def test_the_runner_setup_refuses_off_a_github_hosted_runner(self):
        # sudo, systemctl, sysctl, findmnt and unshare are stand-ins that only write down that they ran: a
        # setup whose guard let it through changes nothing on the host that runs this test
        d = Path(tempfile.mkdtemp(prefix="qwen4-test-"))
        self.addCleanup(shutil.rmtree, d, True)
        log = d / "ran.log"
        for name in ("sudo", "systemctl", "sysctl", "findmnt", "unshare"):
            (d / name).write_text(f'#!/bin/sh\necho "{name} $*" >> {log}\nexit 0\n')
            (d / name).chmod(0o755)
        env = {"PATH": f"{d}:/usr/bin:/bin", "HOME": str(d)}
        for extra in ({}, {"GITHUB_ACTIONS": "true"}, {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "self-hosted"},
                      {"RUNNER_ENVIRONMENT": "github-hosted"}):
            with self.subTest(env=extra):
                p = subprocess.run(["bash", str(ROOT / ".github" / "runner_setup.sh")], env={**env, **extra},
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(p.returncode, 1, p.stderr)
                self.assertIn("refused: not a GitHub-hosted runner", p.stderr)
                self.assertEqual(p.stdout, "")
                self.assertFalse(log.exists(), log.read_text() if log.exists() else "")

def ci_expected():
    spec = importlib.util.spec_from_file_location("ci_expected_under_test", ROOT / "tests" / "ci_expected.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class TheExpectedList(unittest.TestCase):
    """tests/ci_expected.json names what a runner cannot check, and tests/ci_expected.py holds a run to it."""

    def test_the_list_names_tests_and_mutations_that_exist(self):
        e = ci_expected().expected()
        self.assertEqual((len(e["skips"]), len(e["unchecked"])), (18, 14))
        ids = [t for t, _ in e["skips"]]
        self.assertEqual(len(ids), len(set(ids)))
        for t in ids:
            with self.subTest(test=t):
                _, mod, cls, meth = t.split(".")
                text = (ROOT / "tests" / f"{mod}.py").read_text(encoding="utf-8")
                self.assertIn(f"\nclass {cls}(", text)
                self.assertIn(f"    def {meth}(self", text)
        self.assertEqual(len(e["unchecked"]), len(set(e["unchecked"])))
        # an ID is a description's first word, which many mutations share: each listed one names exactly one
        firsts = [x[0].split(" ", 1)[0] for x in mutate().MUTATIONS]
        self.assertEqual({i: firsts.count(i) for i in e["unchecked"]}, {i: 1 for i in e["unchecked"]})

    def test_a_skip_more_or_fewer_or_for_another_reason_is_named(self):
        ce = ci_expected()
        want = [["tests.a.B.test_c", "not here"], ["tests.a.B.test_d", "needs /r/x"]]
        self.assertEqual(ce.check_skips([["tests.a.B.test_d", "needs /root/co/x"], ["tests.a.B.test_c", "not here"]],
                                        [["tests.a.B.test_c", "not here"], ["tests.a.B.test_d", "needs <repo>/x"]],
                                        "/root/co"), [])
        self.assertEqual(ce.check_skips(want + [["tests.a.B.test_e", "new"]], want, "/nowhere"),
                         ["skip seen and not expected: ('tests.a.B.test_e', 'new')"])
        self.assertEqual(ce.check_skips(want[:1], want, "/nowhere"),
                         ["skip expected and not seen: ('tests.a.B.test_d', 'needs /r/x')"])
        self.assertEqual(len(ce.check_skips([["tests.a.B.test_c", "other"], want[1]], want, "/nowhere")), 2)

    def test_an_unchecked_more_or_fewer_in_a_shard_is_named(self):
        ce = ci_expected()
        m = mutate()
        m.MUTATIONS = [(f"X-{k} what", "f", "g", "d", "t") for k in range(6)]
        log = "caught   X-0 what\nUNCHECKED X-2 what: its test is skipped here\nshard 0/2: 3 of 6 mutations\n"
        # shard 0 of 2 holds X-0, X-2 and X-4; X-3 is in the other shard
        self.assertEqual(ce.check_unchecked(log, (0, 2), ["X-2", "X-3"], m), [])
        self.assertEqual(ce.check_unchecked(log, (0, 2), ["X-3"], m), ["unchecked seen and not expected: X-2"])
        self.assertEqual(ce.check_unchecked(log, (0, 2), ["X-2", "X-4"], m), ["unchecked expected and not seen: X-4"])
        self.assertEqual(ce.check_unchecked(log, (0, 2), ["X-2", "Y-1"], m),
                         ["unchecked: Y-1 is not a registered mutation"])

    @staticmethod
    def shard_log(i, n, k, total, unchecked=(), problems=0):
        return "".join(f"UNCHECKED {u} what: its test is skipped here\n" for u in unchecked) + (
            f"shard {i}/{n}: {k} of {total} mutations, {len(unchecked)} unchecked (their tests are skipped here), "
            f"{problems} problems\n")

    def test_the_total_adds_up_every_shard(self):
        ce = ci_expected()
        L = self.shard_log
        good = [L(0, 3, 4, 10, ["X-1"]), L(1, 3, 3, 10), L(2, 3, 3, 10, ["X-2"])]
        self.assertEqual(ce.check_total(good, ["X-1", "X-2"], 10), [])
        cases = {
            "a shard missing": (good[:2], "total: shards [0, 1], not 0 to 2 once each"),
            "a shard twice": (good + [good[1]], "total: shards [0, 1, 1, 2], not 0 to 2 once each"),
            "a count short": ([L(0, 3, 3, 10, ["X-1"]), good[1], good[2]], "total: the shards ran 9 mutations of 10"),
            "another whole": ([L(0, 3, 4, 11, ["X-1"]), good[1], good[2]], "total: the shards' whole list is [10, 11], registered 10"),
            "another N": ([L(0, 2, 4, 10, ["X-1"]), good[1], good[2]], "total: the shards divide by [2, 3], not one N"),
            "a problem": ([L(0, 3, 4, 10, ["X-1"], 1), good[1], good[2]], "total: 1 problems"),
            "no last line": ([good[0], "caught   X-0\n", good[2]], "total: a shard's output has 0 last lines"),
            "an UNCHECKED more": ([L(0, 3, 4, 10, ["X-1", "X-3"]), good[1], good[2]], "unchecked seen and not expected: X-3"),
            "an UNCHECKED fewer": ([L(0, 3, 4, 10), good[1], good[2]], "unchecked expected and not seen: X-1"),
            "a count unlike the lines": ([good[0].replace(", 1 unchecked", ", 2 unchecked"), good[1], good[2]],
                                         "total: the last lines count 3 unchecked, the lines 2"),
        }
        for why, (logs, line) in cases.items():
            with self.subTest(case=why):
                self.assertIn(line, ce.check_total(logs, ["X-1", "X-2"], 10))
        self.assertTrue(ce.check_total([], ["X-1"], 10))

    def test_the_command_exits_1_on_a_difference_and_0_on_none(self):
        ce = ci_expected()
        d = Path(tempfile.mkdtemp(prefix="qwen4-test-"))
        self.addCleanup(shutil.rmtree, d, True)
        want = ce.expected()["skips"]
        exact = [[t, r.replace("<repo>", str(ROOT))] for t, r in want]
        for seen, code in ((exact, 0), (exact[1:], 1), (exact + [["tests.x.Y.test_z", "new"]], 1)):
            with self.subTest(n=len(seen)):
                (d / "s.json").write_text(json.dumps(seen))
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(ce.main(["skips", str(d / "s.json")]), code)

    def test_run_parallel_records_each_skip_with_its_reason(self):
        spec = importlib.util.spec_from_file_location("run_parallel_under_test", ROOT / "tests" / "run_parallel.py")
        rp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rp)
        d = Path(tempfile.mkdtemp(prefix="qwen4-test-"))
        self.addCleanup(shutil.rmtree, d, True)
        mod = types.ModuleType("qwen4_ci_skip_fixture")
        exec("import unittest\nclass T(unittest.TestCase):\n"
             "    def test_a(self):\n        self.skipTest('not here')\n"
             "    def test_b(self):\n        pass\n", mod.__dict__)
        self.addCleanup(sys.modules.pop, mod.__name__, None)
        sys.modules[mod.__name__] = mod
        self.addCleanup(os.chdir, os.getcwd())
        with contextlib.redirect_stderr(io.StringIO()):
            rp.run_class(f"{mod.__name__}.T", d / "r.json")
        res = json.loads((d / "r.json").read_text())
        self.assertEqual(res["skip_list"], [[f"{mod.__name__}.T.test_a", "not here"]])
        rp.write_skips([res, {"unit": "crashed", "crash": "x"}, {"skip_list": [["a.B.test_0", "first"]]}], d / "s.json")
        self.assertEqual(json.loads((d / "s.json").read_text()),
                         [["a.B.test_0", "first"], [f"{mod.__name__}.T.test_a", "not here"]])

    def test_the_unit_job_checks_its_skips(self):
        text = workflow()
        self.assertIn('        run: python3 tests/run_parallel.py --skips "$RUNNER_TEMP/skips.json"\n'
                      '      - name: the tests skipped are tests/ci_expected.json\'s, no more and no fewer\n'
                      '        run: python3 tests/ci_expected.py skips "$RUNNER_TEMP/skips.json"\n', text)


if __name__ == "__main__":
    unittest.main()
