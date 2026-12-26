"""bench/d_argv_check.py --r1: each of Phase R's twelve arms' argv is Phase P's registered one of its condition
(the depth-1 arms' with `--spec-draft-n-max 1`), on the arm's own file, the old one or the new one, and an
old-file arm's is its new-file twin's but for `-m`.

No GPU and no llama-server: the check builds each argv from the runner in a copy of the repository, as
tests.test_phase_p's kit sets it up, on fake model files of a few bytes at the registered paths."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import tests.test_phase_n as TN
import tests.test_phase_p as TP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import p_predictions as PP  # noqa: E402
import r_predictions as RP  # noqa: E402

ARMS = list(RP.ARMS)
OLD = [RP.arm("old1", c) for c in RP.CONDITIONS]
LEVEL = {RP.arm(k, c): RP.LEVEL[c] for c in RP.CONDITIONS for k in RP.KEYS}
KEY = {RP.arm(k, c): k for c in RP.CONDITIONS for k in RP.KEYS}


def tearDownModule():
    TP.tearDownModule()


class RKit(TP.PKit):
    """tests.test_phase_p.PKit for Phase R: BENCH_R_RUN=on on top of Phase P's settings, the old file as
    MODEL_TARGET and the new one as BENCH_ALT_MODEL."""

    def __init__(self):
        super().__init__()
        # the record bench/n_predictions.py's `files` holds docs/weights/n_files.json to
        shutil.copy(ROOT / TN.NP.WEIGHTS, self.repo / TN.NP.WEIGHTS)

    def env(self, **env) -> dict:
        return super().env(**{"BENCH_R_RUN": "on", "MODEL_TARGET": str(self.old1),
                              "BENCH_ALT_MODEL": str(self.new1), **env})

    def append(self, code: str) -> None:
        """Code at the end of the copy's runner: a runner that starts an arm's server another way."""
        f = self.repo / "bench" / "retest_runner.py"
        f.write_text(f.read_text() + "\n\n" + code)


def check(k: RKit, *args, **env) -> subprocess.CompletedProcess:
    return subprocess.run([TN.PY, "-B", str(k.repo / "bench" / "d_argv_check.py"), *args], cwd=k.repo,
                          env=k.env(**{"BENCH_PORT": "18131", "BENCH_ARMS": None, **env}), capture_output=True,
                          text=True, timeout=120)


def wrapped(name: str, arm: str, body: str) -> str:
    """`name` of the runner, for `arm` changed by `body` (which changes `out`)."""
    return (f"_r_{name} = {name}\n\n\ndef {name}(arm):\n    out = _r_{name}(arm)\n    if arm == {arm!r}:\n"
            f"        {body}\n    return out\n")


class Case(unittest.TestCase):
    def failed(self, p: subprocess.CompletedProcess, count: int) -> list[str]:
        """The check refused with `count` differences; the arms named, one each difference."""
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn(f"12 arms, {count} differences", p.stdout, p.stdout + p.stderr)
        return re.findall(r"^([a-z][A-Za-z0-9_.-]+): ", p.stdout, re.M)


class TheRegisteredArgv(Case):
    def test_each_of_the_twelve_arms(self):
        text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        n = TN.AC.registered_n_argv(TN.NP, text)
        got = TN.AC.registered_r_argv(TN.NP, PP, RP, text)
        self.assertEqual(len(ARMS), 12)
        self.assertEqual(sorted(got), sorted(ARMS))
        for arm in ARMS:
            with self.subTest(arm=arm):
                key, level = KEY[arm], LEVEL[arm]
                want = list(n[PP.BASE if key == "base" else PP.MTP])
                if key in ("old1", "new1"):
                    i = want.index("--spec-draft-n-max")
                    self.assertEqual(want[i + 1], "2")
                    want[i + 1] = "1"
                if level > 1:
                    i = want.index("--parallel")
                    want[want.index("-c") + 1] = str(16384 * level)
                    want[i:i + 2] = ["--parallel", str(level), "-cb"]
                self.assertEqual(got[arm], want)
                a = got[arm]
                self.assertEqual(a[a.index("-c") + 1], str(16384 * level))
                self.assertEqual(a[a.index("--parallel") + 1], str(level))
                self.assertEqual("-cb" in a, level > 1)
                self.assertFalse(set(a) & {"-kvu", "--kv-unified", "--kv-unified-per-slot"})
                if key in ("old1", "new1", "new2"):
                    self.assertEqual(a[a.index("--spec-draft-n-max") + 1], "2" if key == "new2" else "1")
                    self.assertEqual(a[a.index("--spec-draft-n-min") + 1], "1")
                else:
                    self.assertNotIn("--spec-type", a)
        for c in RP.CONDITIONS:
            self.assertEqual(got[RP.arm("old1", c)], got[RP.arm("new1", c)])


class TheCheck(Case):
    @classmethod
    def setUpClass(cls):
        cls.kit = RKit()    # for the cases that change the environment alone; those that write make their own

    def test_the_twelve_arms_pass(self):
        p = check(self.kit, "--r1", ",".join(ARMS))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.strip(), "12 arms, 0 differences")
        p = check(self.kit, "--r1", ",".join(reversed(ARMS)))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_another_set_of_arms_is_refused(self):
        for what, arms in (("one short", ARMS[:-1]), ("phase p's", list(PP.ARMS)), ("one twice", ARMS + ARMS[:1])):
            with self.subTest(what=what):
                p = check(self.kit, "--r1", ",".join(arms))
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn("--r1 checks Phase R's twelve arms", p.stdout)
        p = check(self.kit, "--r1")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("usage: python3 bench/d_argv_check.py --r1 ARM[,ARM...]", p.stderr)

    def test_another_environment_is_refused(self):
        for env in ({"BENCH_R_RUN": None}, {"BENCH_R_RUN": "off"}, {"BENCH_MODEL_SUFFIX": "-x"}):
            with self.subTest(env=env):
                p = check(self.kit, "--r1", ",".join(ARMS), **env)
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn("--r1 checks Phase R's environment: BENCH_R_RUN=on, BENCH_P_RUN=on,", p.stdout)
                self.assertNotIn("12 arms", p.stdout)

    def test_each_arm_must_load_its_own_file(self):
        k = self.kit
        other = str(k.repo / "other.gguf")
        new = [a for a in ARMS if a not in OLD]
        for what, env, named in (
                # Phase P's form, both the new file: the old file's arms would run the new one
                ("both new", {"MODEL_TARGET": str(k.new1)}, OLD),
                ("both old", {"BENCH_ALT_MODEL": str(k.old1)}, new),
                ("swapped", {"MODEL_TARGET": str(k.new1), "BENCH_ALT_MODEL": str(k.old1)}, ARMS),
                ("another old file", {"MODEL_TARGET": other}, OLD),
                ("another new file", {"BENCH_ALT_MODEL": other}, new)):
            with self.subTest(what=what):
                p = check(k, "--r1", ",".join(ARMS), **env)
                self.assertEqual(sorted(self.failed(p, len(named))), sorted(named))
                for arm in named:
                    want = k.old1 if arm in OLD else k.new1
                    line = next(x for x in p.stdout.splitlines() if x.startswith(f"{arm}: "))
                    self.assertTrue(line.endswith(f"not the build's server on {want}"), line)

    def test_an_m_that_is_not_the_arms_file_and_another_binary(self):
        arm = RP.arm("new2", "c4")
        k = RKit()
        k.append(wrapped("arm_server_cmd", arm, "out[out.index('-m') + 1] = str(TARGET)"))
        p = check(k, "--r1", ",".join(ARMS))
        self.assertEqual(self.failed(p, 1), [arm])
        self.assertIn(f"not the build's server on {k.new1}", p.stdout)
        k = RKit()
        k.append(wrapped("arm_server_cmd", arm, "out[out.index(arm_server_bin(arm))] = '/elsewhere/llama-server'"))
        p = check(k, "--r1", ",".join(ARMS))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn(f"{arm}: the runner would start ['taskset', '-c'], not the build's server on", p.stdout)

    def test_an_arm_the_runner_does_not_know_and_a_section_without_the_argv(self):
        arm = RP.arm("new1", "c4")
        k = RKit()
        k.append(wrapped("parse_arm", arm, "out = None"))
        p = check(k, "--r1", ",".join(ARMS))
        self.assertEqual(self.failed(p, 1), [arm])
        self.assertIn(f"{arm}: not an arm the runner knows", p.stdout)
        k = RKit()
        f = k.repo / "PREREGISTRATION.md"
        reg = f.read_text()
        new, count = re.subn(r"and at depth 3 the same with\s+`--spec-draft-n-max 3`", "and no more", reg)
        self.assertEqual(count, 1)
        f.write_text(new)
        p = check(k, "--r1", ",".join(ARMS))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("refused: Phase N's section states its servers' argv 0 times, not once", p.stdout,
                      p.stdout + p.stderr)

    def test_each_flag_the_section_does_not_state_is_counted(self):
        k = self.kit
        p = check(k, "--r1", ",".join(ARMS), BENCH_THREADS="7")
        self.assertEqual(sorted(self.failed(p, 12)), sorted(ARMS))
        for arm in ARMS:
            self.assertIn(f"{arm}: the runner would start, after its binary,", p.stdout)
        self.assertIn("and Phase R's section states", p.stdout)
        p = check(k, "--r1", ",".join(ARMS), BENCH_SERVER_EXTRA=TN.TG.EXTRA + " -kvu")
        self.assertEqual(sorted(self.failed(p, 12)), sorted(ARMS))
        k = RKit()
        f = k.repo / "PREREGISTRATION.md"
        reg = f.read_text()
        new = re.sub(r"(at depth 2 adding\s+`--spec-draft-n-max 2\s+--spec-draft-n-min) 1", r"\1 2", reg, count=1)
        self.assertNotEqual(new, reg)
        f.write_text(new)
        p = check(k, "--r1", ",".join(ARMS))
        self.assertEqual(sorted(self.failed(p, 9)), sorted(a for a in ARMS if KEY[a] != "base"))

    def test_a_flag_the_build_does_not_list(self):
        k = RKit()
        flags = re.search(r"^== Flags .*?\n(.*?)(?=^== |\Z)", TN.REAL_RECORD, re.M | re.S).group(1)
        self.assertEqual(len(re.findall(r"(?<=\s)-cb(?=\s)", flags)), 1)
        k.write_record(flags=re.sub(r"(?<=\s)-cb(?=\s)", "", flags))
        p = check(k, "--r1", ",".join(ARMS), BENCH_BUILD_RECORD_SHA=k.nrec_sha)
        self.assertEqual(sorted(self.failed(p, 8)), sorted(a for a in ARMS if LEVEL[a] > 1))
        for arm in ARMS:
            self.assertEqual(f"{arm}: {TN.NB.BUILD}: llama-server --help does not list -cb" in p.stdout, LEVEL[arm] > 1)

    def test_another_port(self):
        p = check(self.kit, "--r1", ",".join(ARMS), BENCH_PORT="18199")
        self.failed(p, 1)
        self.assertIn("the runner's port is 18199, the report's 18131", p.stdout)

    def test_a_server_environment_is_counted(self):
        arm = RP.arm("old1", "c2")
        k = RKit()
        k.append(wrapped("arm_env_of", arm, "out = {'LLAMA_TRACE': '1'}"))
        p = check(k, "--r1", ",".join(ARMS))
        self.assertEqual(self.failed(p, 1), [arm])
        self.assertIn(f"{arm}: its server would get {{'LLAMA_TRACE': '1'}} beyond the runner's environment", p.stdout)


class TheTwins(Case):
    def test_an_old_arm_that_differs_from_its_twin_beyond_m_is_named(self):
        # --port is not a flag the section states, so only the twins' whole argvs show it
        arm = RP.arm("old1", "c2")
        k = RKit()
        k.append(wrapped("arm_server_cmd", arm, "out[out.index('--port') + 1] = '1'"))
        p = check(k, "--r1", ",".join(ARMS))
        self.assertEqual(self.failed(p, 1), [arm])
        self.assertIn(f"{arm}: its argv differs from its new-file twin's beyond -m", p.stdout)

    def test_each_conditions_twins_are_compared_whole_but_for_m(self):
        def cmd(model: str) -> list[str]:
            return ["taskset", "-c", "0-7", "/b/llama-server", "-m", model, "--host", "local", "--port", "1",
                    "-ngl", "99"]
        cmds = {a: cmd("/old" if a in OLD else "/new") for a in ARMS}
        self.assertEqual(TN.AC.twin_problems(RP, cmds), [])
        for c in RP.CONDITIONS:
            old, new = RP.arm("old1", c), RP.arm("new1", c)
            for k, value in ((2, "0-3"), (3, "/other/llama-server"), (7, "every"), (9, "2"), (11, "0")):
                with self.subTest(cond=c, at=k):
                    changed = list(cmds[old])
                    changed[k] = value
                    for one in ({**cmds, old: changed}, {**cmds, new: changed[:5] + ["/new"] + changed[6:]}):
                        got = TN.AC.twin_problems(RP, one)
                        self.assertEqual([x.split(":")[0] for x in got], [old], got)
        # an arm the runner does not know has no argv to compare
        self.assertEqual(TN.AC.twin_problems(RP, {a: v for a, v in cmds.items() if a not in OLD}), [])


if __name__ == "__main__":
    unittest.main()
