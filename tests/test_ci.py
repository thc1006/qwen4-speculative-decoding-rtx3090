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
                self.assertEqual(lines, ["caught   m1", "caught   m4", "shard 1/3: 2 of 7 mutations, 0 problems"])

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
                self.assertEqual(lines, [f"caught   m{k}" for k in range(7)] + ["7 mutations, 0 problems"])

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
                                         f"UNCHECKED m4: {why}", "caught   m5", "caught   m6",
                                         "7 mutations, 2 unchecked (their tests are skipped here), 0 problems"])
                rc, lines = self.main(m, ["--shard=1/3", "--unchecked-if-skipped"], jobs)
                self.assertEqual(rc, 0)
                self.assertEqual(lines[-1], "shard 1/3: 2 of 7 mutations, 2 unchecked (their tests are skipped here), "
                                            "0 problems")
                # without the flag, they survive as before
                rc, lines = self.main(m, ["--shard=1/3"], jobs)
                self.assertEqual(rc, 1)
                self.assertEqual(lines, ["SURVIVED m1", "SURVIVED m4", "shard 1/3: 2 of 7 mutations, 2 problems"])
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
            "    def test_b(self):\n        pass\n")
        self.assertEqual(m.run("t_skip.All", d), "skipped")
        self.assertEqual(m.run("t_skip.All.test_a", d), "skipped")
        self.assertEqual(m.run("t_skip.Part", d), "ok")
        self.assertEqual(m.run("t_skip.Part.test_b", d), "ok")
        # a mutation whose test is skipped once the defect is in survived: nothing checked it; when its
        # control was skipped too, it is unchecked
        (d / "x.txt").write_text("good\n")
        with mock.patch.object(m, "run", lambda test, cwd, killed=None, alive=None, errs=None: "skipped"):
            self.assertEqual(m.one(("x", "x.txt", "good", "bad", "t"), d), ("SURVIVED x", 1))
            self.assertEqual(m.one(("x", "x.txt", "good", "bad", "t"), d, True),
                             ("UNCHECKED x: its test is skipped here, with the defect in and without (t)", 0))
        with mock.patch.object(m, "run", lambda test, cwd, killed=None, alive=None, errs=None: "failed"):
            self.assertEqual(m.one(("x", "x.txt", "good", "bad", "t"), d, True), ("caught   x", 0))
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
        for bad in ("|| true", "|| :", "continue-on-error", "set +e", "if: always()", "if: failure()"):
            with self.subTest(text=bad):
                self.assertNotIn(bad, text)
        self.assertIn("defaults:\n  run:\n    shell: bash\n", text)

    def test_each_job_runs_on_a_pinned_image_with_the_whole_history_where_tests_run(self):
        text = workflow()
        jobs = re.split(r"^  (?=[a-z]+:\n)", text.split("\njobs:\n", 1)[1], flags=re.M)
        jobs = {j.split(":", 1)[0]: j for j in jobs if j.strip()}
        self.assertEqual(sorted(jobs), ["mutation", "static", "unit"])
        for name, body in jobs.items():
            with self.subTest(job=name):
                self.assertEqual(re.findall(r"^    runs-on: (.*)$", body, re.M), ["ubuntu-24.04"])
                self.assertRegex(body, r"\n    timeout-minutes: [0-9]+\n")
                if name != "static":
                    # tests/run_parallel.py and analysis/n_grade.py make user namespaces, which AppArmor
                    # restricts on this image, before the step that runs tests
                    setup = "      - name: user namespaces, and no snap mounted\n        run: bash .github/runner_setup.sh\n"
                    self.assertEqual(body.count(setup), 1)
                    self.assertLess(body.index(setup), body.index("python3 tests/"))
                    # tests read past commits; a shallow clone would skip or fail them
                    self.assertIn("uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4\n"
                                  "        with:\n          fetch-depth: 0\n", body)

    def test_the_runner_setup_lifts_the_restriction_and_leaves_no_snap(self):
        text = (ROOT / ".github" / "runner_setup.sh").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("#!/bin/bash\n"))
        self.assertIn("\nset -euo pipefail\n", text)
        self.assertIn("\n  sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0\n", text)
        for units in ("disable --now", "mask"):
            with self.subTest(units=units):
                self.assertIn(f"\nsudo systemctl {units} snapd.socket snapd.service lxd-installer.socket\n", text)
        self.assertIn('\nif [ -n "$left" ]; then\n  echo "squashfs mounts left: $left" >&2\n  exit 1\nfi\n', text)


def ci_expected():
    spec = importlib.util.spec_from_file_location("ci_expected_under_test", ROOT / "tests" / "ci_expected.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class TheExpectedList(unittest.TestCase):
    """tests/ci_expected.json names what a runner cannot check, and tests/ci_expected.py holds a run to it."""

    def test_the_list_names_tests_and_mutations_that_exist(self):
        e = ci_expected().expected()
        self.assertEqual((len(e["skips"]), len(e["unchecked"])), (13, 12))
        ids = [t for t, _ in e["skips"]]
        self.assertEqual(len(ids), len(set(ids)))
        for t in ids:
            with self.subTest(test=t):
                _, mod, cls, meth = t.split(".")
                text = (ROOT / "tests" / f"{mod}.py").read_text(encoding="utf-8")
                self.assertIn(f"\nclass {cls}(", text)
                self.assertIn(f"    def {meth}(self", text)
        self.assertEqual(len(e["unchecked"]), len(set(e["unchecked"])))
        registered = {x[0].split(" ", 1)[0] for x in mutate().MUTATIONS}
        self.assertEqual(sorted(set(e["unchecked"]) - registered), [])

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
