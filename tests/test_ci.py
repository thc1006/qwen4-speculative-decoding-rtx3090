"""The CI workflow and the sharding of tests/mutate.py that its mutation job uses.

Shards 0 to N-1 of tests/mutate.py take every mutation once, so the matrix in
.github/workflows/ci.yml is the whole run only when it lists every shard of the
N its command divides by. A list one short would leave a sixteenth of the
mutations unrun and every job green.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import re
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

    def test_the_argument_is_none_or_one_shard_of_n(self):
        m = mutate()
        self.assertIsNone(m.shard_arg([]))
        self.assertEqual(m.shard_arg(["--shard=0/16"]), (0, 16))
        self.assertEqual(m.shard_arg(["--shard=15/16"]), (15, 16))
        self.assertEqual(m.shard_arg(["--shard=0/1"]), (0, 1))
        for bad in (["--shard=16/16"], ["--shard=17/16"], ["--shard=-1/4"], ["--shard=1/0"], ["--shard=0/0"],
                    ["--shard=a/b"], ["--shard=1"], ["--shard=1/2/3"], ["--shard=\u0663/4"], ["--shard=1/\u0664"],
                    ["--shard= 1/2"], ["--shard=1/2", "--shard=0/2"], ["--shards=1/2"], ["x"], ["--shard="]):
            with self.subTest(argv=bad):
                with self.assertRaises(SystemExit) as cm:
                    m.shard_arg(bad)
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
    def stubbed(m, mutations):
        """main() with no mirror copied and no test run: the controls run and the mutations taken are recorded."""
        m.MUTATIONS = mutations
        log = {"controls": [], "mutations": [], "mirrors": 0}

        def mirror(dst):
            log["mirrors"] += 1

        def run(test, cwd, killed=None, alive=None, errs=None):
            log["controls"].append(test)
            return "ok"

        def one(mu, mirror_dir):
            log["mutations"].append(mu[0])
            return f"caught   {mu[0]}", 0
        m.mirror, m.run, m.one = mirror, run, one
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
                self.assertEqual(sorted(log["mutations"]), ["m1", "m4"])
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
                self.assertEqual(sorted(log["mutations"]), [f"m{k}" for k in range(7)])
                self.assertEqual(sorted(log["controls"]), ["t0", "t1", "t2"])
                self.assertEqual(lines, [f"caught   m{k}" for k in range(7)] + ["7 mutations, 0 problems"])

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
        divisors = re.findall(r"python3 tests/mutate\.py --shard=\$\{\{ matrix\.shard \}\}/([0-9]+)$", text, re.M)
        self.assertEqual(len(lists), 1, lists)
        self.assertEqual(len(divisors), 1, divisors)
        n = int(divisors[0])
        self.assertEqual([int(x) for x in lists[0].split(",")], list(range(n)))
        self.assertGreater(n, 1)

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


if __name__ == "__main__":
    unittest.main()
