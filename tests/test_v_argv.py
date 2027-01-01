"""bench/d_argv_check.py --v1: each of Phase V's twenty arms' argv is Phase P's registered one of its number in
flight (the depth-1 and depth-3 arms' the depth-2 arm's with `--spec-draft-n-max` 1 or 3, a -think0 arm its
thinking-on arm's, each of the control's names the baseline's at four), on the new file, and the runner starts no
arm any other way.

No GPU and no llama-server: as tests.test_s_argv, on tests.test_phase_v's kit."""
from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path

import tests.test_phase_v as TV
import tests.test_r_argv as TRA

ROOT = Path(__file__).resolve().parents[1]
TP, TN = TV.TP, TV.TP.TN
VP, PP = TV.VP, TV.VP.PP
ARMS = TV.ARMS
NAMED, LEVEL = TV.NAMED, TV.LEVEL


def tearDownModule():
    TP.tearDownModule()


class ArgvKit(TV.VKit):
    """tests.test_phase_v.VKit with the record bench/n_predictions.py's `files` holds docs/weights/n_files.json to,
    which bench/v_plan.py reads for the new file's path."""

    def __init__(self):
        super().__init__()
        shutil.copy(ROOT / TN.NP.WEIGHTS, self.repo / TN.NP.WEIGHTS)

    def append(self, code: str) -> None:
        """Code at the end of the copy's runner: a runner that starts an arm's server another way."""
        f = self.repo / "bench" / "retest_runner.py"
        f.write_text(f.read_text() + "\n\n" + code)


def check(k: ArgvKit, *args, **env) -> subprocess.CompletedProcess:
    return subprocess.run([TN.PY, "-B", str(k.repo / "bench" / "d_argv_check.py"), *args], cwd=k.repo,
                          env=k.env(**{"BENCH_PORT": "18131", "BENCH_ARMS": None, **env}), capture_output=True,
                          text=True, timeout=120)


class Case(unittest.TestCase):
    def failed(self, p: subprocess.CompletedProcess, count: int) -> list[str]:
        """The check refused with `count` differences; the arms named, one each difference."""
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn(f"20 arms, {count} differences", p.stdout, p.stdout + p.stderr)
        return re.findall(r"^([a-z][A-Za-z0-9_.-]+): ", p.stdout, re.M)


class TheRegisteredArgv(Case):
    def test_each_of_the_twenty_arms(self):
        text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        n = TN.AC.registered_n_argv(TN.NP, text)
        got = TN.AC.registered_v_argv(TN.NP, PP, VP, text)
        self.assertEqual(len(ARMS), 20)
        self.assertEqual(sorted(got), sorted(ARMS))
        for arm in ARMS:
            with self.subTest(arm=arm):
                depth, cond = NAMED[arm]
                level = LEVEL[cond]
                want = list(n[PP.MTP if depth else PP.BASE])
                if depth:
                    i = want.index("--spec-draft-n-max")
                    want[i + 1] = str(depth)
                i = want.index("--parallel")
                want[want.index("-c") + 1] = str(16384 * level)
                want[i:i + 2] = ["--parallel", str(level), "-cb"]
                self.assertEqual(got[arm], want)
                self.assertFalse(set(got[arm]) & {"-kvu", "--kv-unified", "--kv-unified-per-slot"})


class TheCheck(Case):
    @classmethod
    def setUpClass(cls):
        cls.kit = ArgvKit()    # for the cases that change the environment alone; those that write make their own

    def test_the_twenty_arms_pass(self):
        for arms in (ARMS, list(reversed(ARMS))):
            p = check(self.kit, "--v1", ",".join(arms))
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertEqual(p.stdout.strip(), "20 arms, 0 differences")

    def test_another_set_of_arms_is_refused(self):
        for what, arms in (("one short", ARMS[:-1]), ("phase s's", list(TV.TS.ARMS)), ("one twice", ARMS + ARMS[:1])):
            with self.subTest(what=what):
                p = check(self.kit, "--v1", ",".join(arms))
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn("--v1 checks Phase V's twenty arms", p.stdout)
        p = check(self.kit, "--v1")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("usage: python3 bench/d_argv_check.py --v1 ARM[,ARM...]", p.stderr)

    def test_another_environment_is_refused(self):
        for env in ({"BENCH_V_RUN": None}, {"BENCH_V_RUN": "off"}, {"BENCH_MODEL_SUFFIX": "-x"}):
            with self.subTest(env=env):
                p = check(self.kit, "--v1", ",".join(ARMS), BENCH_PROMPT_FILE_SHA=self.kit.s_sha, **env) \
                    if env.get("BENCH_V_RUN", "on") != "on" else check(self.kit, "--v1", ",".join(ARMS), **env)
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn("--v1 checks Phase V's environment: BENCH_V_RUN=on, BENCH_S_RUN=on,", p.stdout,
                              p.stdout + p.stderr)
                self.assertNotIn("20 arms", p.stdout)

    def test_each_arm_must_load_the_new_file(self):
        k = self.kit
        p = check(k, "--v1", ",".join(ARMS), BENCH_ALT_MODEL=str(k.old1))
        self.assertEqual(sorted(self.failed(p, 20)), sorted(ARMS))

    def test_an_arm_that_starts_another_way_is_counted(self):
        arm = VP.aa_arm("aa-off", 2)
        k = ArgvKit()
        k.append(TRA.wrapped("arm_server_cmd", arm, "out[out.index('--parallel') + 1] = '2'"))
        p = check(k, "--v1", ",".join(ARMS))
        self.assertEqual(self.failed(p, 1), [arm])
        arm = VP.arm(3, "c4-off")
        k = ArgvKit()
        k.append(TRA.wrapped("arm_env_of", arm, "out = {'LLAMA_TRACE': '1'}"))
        p = check(k, "--v1", ",".join(ARMS))
        self.assertEqual(self.failed(p, 1), [arm])

    def test_another_port(self):
        p = check(self.kit, "--v1", ",".join(ARMS), BENCH_PORT="18199")
        self.failed(p, 1)
        self.assertIn("the runner's port is 18199, the report's 18131", p.stdout)


if __name__ == "__main__":
    unittest.main()
