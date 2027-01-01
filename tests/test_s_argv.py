"""bench/d_argv_check.py --s1: each of Phase S's sixteen arms' argv is Phase P's registered one of its condition
(the depth-1 and depth-3 arms' the depth-2 arm's with `--spec-draft-n-max` 1 or 3), on the new file, and the
runner starts no arm any other way.

No GPU and no llama-server: the check builds each argv from the runner in a copy of the repository, as
tests.test_phase_s's kit sets it up, on fake model files of a few bytes at the registered paths."""
from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path

import tests.test_phase_s as TS
import tests.test_r_argv as TRA

ROOT = Path(__file__).resolve().parents[1]
TP, TN = TS.TP, TS.TP.TN
SP, PP = TS.SP, TS.SP.PP
ARMS = TS.ARMS
NAMED = TS.NAMED


def tearDownModule():
    TP.tearDownModule()


class ArgvKit(TS.SKit):
    """tests.test_phase_s.SKit with the record bench/n_predictions.py's `files` holds docs/weights/n_files.json to,
    which bench/s_plan.py reads for the new file's path."""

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
        self.assertIn(f"16 arms, {count} differences", p.stdout, p.stdout + p.stderr)
        return re.findall(r"^([a-z][A-Za-z0-9_.-]+): ", p.stdout, re.M)


class TheRegisteredArgv(Case):
    def test_each_of_the_sixteen_arms(self):
        text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        n = TN.AC.registered_n_argv(TN.NP, text)
        got = TN.AC.registered_s_argv(TN.NP, PP, SP, text)
        self.assertEqual(len(ARMS), 16)
        self.assertEqual(sorted(got), sorted(ARMS))
        for arm in ARMS:
            with self.subTest(arm=arm):
                depth, cond = NAMED[arm]
                level = SP.LEVEL[cond]
                want = list(n[PP.MTP if depth else PP.BASE])
                if depth:
                    i = want.index("--spec-draft-n-max")
                    self.assertEqual(want[i + 1], "2")
                    want[i + 1] = str(depth)
                if level > 1:
                    i = want.index("--parallel")
                    want[want.index("-c") + 1] = str(16384 * level)
                    want[i:i + 2] = ["--parallel", str(level), "-cb"]
                a = got[arm]
                self.assertEqual(a, want)
                self.assertEqual(a[a.index("-c") + 1], str(16384 * level))
                self.assertEqual(a[a.index("--parallel") + 1], str(level))
                self.assertEqual("-cb" in a, level > 1)
                self.assertFalse(set(a) & {"-kvu", "--kv-unified", "--kv-unified-per-slot"})
                self.assertEqual(a[a.index("--spec-draft-p-min") + 1], "0")
                self.assertEqual(a[a.index("--spec-draft-sampling") + 1], "greedy")
                if depth:
                    self.assertEqual(a[a.index("--spec-draft-n-max") + 1], str(depth))
                    self.assertEqual(a[a.index("--spec-draft-n-min") + 1], "1")
                else:
                    self.assertNotIn("--spec-type", a)


class TheCheck(Case):
    @classmethod
    def setUpClass(cls):
        cls.kit = ArgvKit()    # for the cases that change the environment alone; those that write make their own

    def test_the_sixteen_arms_pass(self):
        p = check(self.kit, "--s1", ",".join(ARMS))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.strip(), "16 arms, 0 differences")
        p = check(self.kit, "--s1", ",".join(reversed(ARMS)))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_another_set_of_arms_is_refused(self):
        for what, arms in (("one short", ARMS[:-1]), ("phase p's", list(PP.ARMS)), ("one twice", ARMS + ARMS[:1])):
            with self.subTest(what=what):
                p = check(self.kit, "--s1", ",".join(arms))
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn("--s1 checks Phase S's sixteen arms", p.stdout)
        p = check(self.kit, "--s1")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("usage: python3 bench/d_argv_check.py --s1 ARM[,ARM...]", p.stderr)

    def test_another_environment_is_refused(self):
        for env in ({"BENCH_S_RUN": None}, {"BENCH_S_RUN": "off"}, {"BENCH_MODEL_SUFFIX": "-x"}):
            with self.subTest(env=env):
                p = check(self.kit, "--s1", ",".join(ARMS), **env)
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn("--s1 checks Phase S's environment: BENCH_S_RUN=on, BENCH_P_RUN=on,", p.stdout,
                              p.stdout + p.stderr)
                self.assertNotIn("16 arms", p.stdout)

    def test_each_arm_must_load_the_new_file(self):
        k = self.kit
        other = str(k.repo / "other.gguf")
        for what, env in (("another new file", {"BENCH_ALT_MODEL": other}),
                          ("the old file", {"BENCH_ALT_MODEL": str(k.old1)})):
            with self.subTest(what=what):
                p = check(k, "--s1", ",".join(ARMS), **env)
                self.assertEqual(sorted(self.failed(p, 16)), sorted(ARMS))
                for arm in ARMS:
                    line = next(x for x in p.stdout.splitlines() if x.startswith(f"{arm}: "))
                    self.assertTrue(line.endswith(f"not the build's server on {k.new1}"), line)

    def test_an_m_that_is_not_the_arms_file_and_another_binary(self):
        arm = SP.arm(3, "c4")
        k = ArgvKit()
        k.append(TRA.wrapped("arm_server_cmd", arm, "out[out.index('-m') + 1] = '/elsewhere/model.gguf'"))
        p = check(k, "--s1", ",".join(ARMS))
        self.assertEqual(self.failed(p, 1), [arm])
        self.assertIn(f"not the build's server on {k.new1}", p.stdout)
        k = ArgvKit()
        k.append(TRA.wrapped("arm_server_cmd", arm,
                             "out[out.index(arm_server_bin(arm))] = '/elsewhere/llama-server'"))
        p = check(k, "--s1", ",".join(ARMS))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn(f"{arm}: the runner would start ['taskset', '-c'], not the build's server on", p.stdout)

    def test_an_arm_the_runner_does_not_know_and_a_section_that_names_another_file(self):
        arm = SP.arm(1, "off")
        k = ArgvKit()
        k.append(TRA.wrapped("parse_arm", arm, "out = None"))
        p = check(k, "--s1", ",".join(ARMS))
        self.assertEqual(self.failed(p, 1), [arm])
        self.assertIn(f"{arm}: not an arm the runner knows", p.stdout)
        k = ArgvKit()
        f = k.repo / "PREREGISTRATION.md"
        reg = f.read_text()
        head = reg.index("## Phase S:")
        end = reg.find("\n## ", head + 1)          # Phase S's section alone; later ones name the file too
        end = len(reg) if end < 0 else end
        new, count = re.subn(r"UD-IQ4_XS-mtp1207/", "UD-IQ4_XS-other/", reg[head:end])
        self.assertEqual(count, 1)
        f.write_text(reg[:head] + new + reg[end:])
        p = check(k, "--s1", ",".join(ARMS))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("refused: REFUSED: Phase S's section names the model file", p.stdout, p.stdout + p.stderr)

    def test_each_flag_the_section_does_not_state_is_counted(self):
        k = self.kit
        p = check(k, "--s1", ",".join(ARMS), BENCH_THREADS="7")
        self.assertEqual(sorted(self.failed(p, 16)), sorted(ARMS))
        for arm in ARMS:
            self.assertIn(f"{arm}: the runner would start, after its binary,", p.stdout)
        self.assertIn("and Phase S's section states", p.stdout)
        p = check(k, "--s1", ",".join(ARMS), BENCH_SERVER_EXTRA=TN.TG.EXTRA + " -kvu")
        self.assertEqual(sorted(self.failed(p, 16)), sorted(ARMS))

    def test_a_flag_the_build_does_not_list(self):
        k = ArgvKit()
        flags = re.search(r"^== Flags .*?\n(.*?)(?=^== |\Z)", TN.REAL_RECORD, re.M | re.S).group(1)
        self.assertEqual(len(re.findall(r"(?<=\s)-cb(?=\s)", flags)), 1)
        k.write_record(flags=re.sub(r"(?<=\s)-cb(?=\s)", "", flags))
        p = check(k, "--s1", ",".join(ARMS), BENCH_BUILD_RECORD_SHA=k.nrec_sha)
        flight = [a for a in ARMS if SP.LEVEL[NAMED[a][1]] > 1]
        self.assertEqual(len(flight), 8)
        self.assertEqual(sorted(self.failed(p, 8)), sorted(flight))
        for arm in ARMS:
            self.assertEqual(f"{arm}: {TN.NB.BUILD}: llama-server --help does not list -cb" in p.stdout,
                             arm in flight)

    def test_another_port(self):
        p = check(self.kit, "--s1", ",".join(ARMS), BENCH_PORT="18199")
        self.failed(p, 1)
        self.assertIn("the runner's port is 18199, the report's 18131", p.stdout)

    def test_a_server_environment_is_counted(self):
        arm = SP.arm(3, "c2")
        k = ArgvKit()
        k.append(TRA.wrapped("arm_env_of", arm, "out = {'LLAMA_TRACE': '1'}"))
        p = check(k, "--s1", ",".join(ARMS))
        self.assertEqual(self.failed(p, 1), [arm])
        self.assertIn(f"{arm}: its server would get {{'LLAMA_TRACE': '1'}} beyond the runner's environment", p.stdout)


if __name__ == "__main__":
    unittest.main()
