"""Phase Q's harness (bench/Q_HARNESS.md): the arms' names, sampling, seeds and draft sampling, the request
bodies and the warm-up's, the server argv against Phase N's registered argv, the refusals, the schedule and the
design, KN1's exclusion rule as each row records it, and LLAMA_TRACE in the load pilot alone.

No GPU and no real llama-server: the runner starts tests/fake_g_server.py (its `q` behaviour) in a copy of the
repository, as tests.test_phase_n does, on Phase N's fake build and Qwen4's fake file, on a port of the test's
own. Every test that concerns the arms loops over all eight. No test waits by sleeping.
"""
from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
import unittest
import unittest.mock
from pathlib import Path

import tests.test_phase_n as TN

ROOT = Path(__file__).resolve().parents[1]
QPL = TN.TH._load(ROOT / "bench" / "q_plan.py", "q_plan_t")
QPRED = QPL.Q
NP = TN.NP
D = TN.D
AC = TN.AC

ARMS = list(QPL.ARMS)
FALLBACK = list(QPL.FALLBACK_ARMS)
DEPTH = {a: QPL.arm_spec(a)["depth"] for a in ARMS}
MTP = [a for a in ARMS if DEPTH[a]]
PROB = [a for a in ARMS if a.endswith("-prob")]
T0 = [a for a in ARMS if not a.endswith(("-t1", "-t1-s43", "-t1-prob"))]
SEED = {a: 43 if "-s43" in a else 42 for a in ARMS}
T1 = QPRED.QP.T1
WARM_UP = TN.WARM_UP
HANG = NP.HANG_S


def tearDownModule():
    TN.tearDownModule()


def sampling_of(arm: str) -> dict:
    """What every request of the arm must send, written out here: the file's defaults and the arm's seed, or
    Phase N's body at temperature 0."""
    if arm in T0:
        return {"temperature": 0.0, "seed": 42}
    return {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.05, "seed": SEED[arm]}


def without_q(text: str) -> str:
    """The registration without its Phase Q section, if it has one: the kits write their own, or none."""
    return re.sub(r"^## Phase Q:.*?(?=^## |\Z)", "", text, flags=re.M | re.S).rstrip("\n") + "\n"


class QKit(TN.NKit):
    """tests.test_phase_n.NKit for Phase Q: Qwen4's file alone, BENCH_Q_RUN=on, Phase N's resume, the fake
    server's Phase Q behaviour, and a registration with no Phase Q section."""

    def __init__(self, conf: dict | None = None):
        super().__init__({"q": True, "max_tokens": 40, **(conf or {})})
        f = self.repo / "PREREGISTRATION.md"
        f.write_text(without_q(f.read_text(encoding="utf-8")), encoding="utf-8")

    def env(self, **env) -> dict:
        return super().env(**{"BENCH_Q_RUN": "on", "BENCH_ALT_MODEL2": None, "BENCH_MODEL2_SUFFIX": None,
                              "BENCH_MODEL2_DROP": None, "BENCH_MODEL_ARCH": None, "BENCH_MODEL2_ARCH": None,
                              "BENCH_D2T_LOG": None, "BENCH_ARMS": ARMS[0], "BENCH_Q_ROUND": "0",
                              "BENCH_REQUEST_LIMITS": f"all:{HANG}", **env})

    def bodies_of(self, pid: int) -> list[dict]:
        return [b for b in TN.TG.jsonl(self.state / "bodies.jsonl") if b.get("pid") == pid]

    def log_of(self, s: dict) -> str:
        return (self.out / s["server_log"]).read_text()


_CACHE = TN.TG.Cached(lambda: QKit())


def kit() -> QKit:
    return _CACHE.kit()


def module():
    return _CACHE.value()


def user_of(b: dict) -> str:
    return next(m["content"] for m in b["messages"] if m["role"] == "user")


def raised(fn, *a, **kw) -> str | None:
    try:
        fn(*a, **kw)
    except (Exception, SystemExit) as e:  # noqa: BLE001 - the test asserts which; a refusal is a SystemExit
        return f"{type(e).__name__}: {e}"
    return None


# ------------------------------------------------------------------ names --
class TheNames(unittest.TestCase):
    def test_each_arm_reads_with_its_depth_sampling_seed_and_draft_sampling(self):
        want = {ARMS[0]: (0, "t1", 42, None), ARMS[1]: (0, "t1", 43, None), ARMS[2]: (1, "t1", 42, "greedy"),
                ARMS[3]: (2, "t1", 42, "greedy"), ARMS[4]: (3, "t1", 42, "greedy"),
                ARMS[5]: (2, "t1", 42, "probabilistic"), ARMS[6]: (3, "t1", 42, "probabilistic"),
                ARMS[7]: (2, "t0", 42, "greedy")}
        m = module()
        for arm in ARMS:
            with self.subTest(arm=arm):
                s = QPL.arm_spec(arm)
                self.assertEqual((s["depth"], s["sampling"], s["seed"], s["draft_sampling"]), want[arm])
                self.assertEqual(s["n_arm"], NP.arm("qwen4", want[arm][0]) if want[arm][0] != 1 else
                                 f"spec-mtpe-n1-{NP.BUILD_TAG}{NP.SUFFIX4}")
                self.assertEqual(QPL.body_fields(arm), sampling_of(arm))
                p = m.parse_arm(arm)
                self.assertIsNotNone(p)
                self.assertTrue(p["alt_model"] and p["alt_bin"] and p["streamed"])
                self.assertEqual((p["sampling"], p["seed"], p["draft_sampling"]), want[arm][1:])
                self.assertEqual(m.q_sampling(arm), sampling_of(arm))
                self.assertEqual(m.arm_draft_sampling(arm), "probabilistic" if arm in PROB else None)
        self.assertEqual(len(ARMS), 8)
        self.assertEqual(FALLBACK, [a for a in ARMS if a not in (ARMS[6], ARMS[7])])

    def test_a_name_that_does_not_read_one_way_is_refused(self):
        m = module()
        n2 = NP.arm("qwen4", 2)
        base = NP.arm("qwen4", 0)
        for bad, why in ((base + "-t1-prob", "-prob is an MTP arm's"), (n2 + "-prob", "need -t1"),
                         (n2 + "-s43", "need -t1"), (n2 + "-prob-t1", "not Phase N's Qwen4 arm"),
                         (n2 + "-t1-s0", "not Phase N's Qwen4 arm"), (n2 + "-t1-s043", "not Phase N's Qwen4 arm"),
                         (n2 + "-t2", "not Phase N's Qwen4 arm"), ("spec-mtpe-n2-u4897f07-t1", "not Phase N's Qwen4"),
                         (NP.arm("qwen36", 2) + "-t1", "not Phase N's Qwen4 arm"),
                         (n2 + "-c2-t1", "not Phase N's Qwen4 arm")):
            with self.subTest(name=bad):
                self.assertIn(why, raised(QPL.arm_spec, bad) or "")
                self.assertIsNone(m.parse_arm(bad))
        # a seed of its own reads on any t1 arm, and is then that arm's
        self.assertEqual(QPL.arm_spec(n2 + "-t1-s7-prob")["seed"], 7)

    def test_outside_phase_q_its_suffixes_name_no_arm_and_its_sampling_is_refused(self):
        n = TN.module()
        for arm in ARMS:
            with self.subTest(arm=arm):
                if arm not in T0:
                    self.assertIsNone(n.parse_arm(arm))
                self.assertIsNone(n.arm_draft_sampling(arm))
        self.assertIn("a request's own sampling is Phase Q's",
                      raised(n.chat, "s", "u", hardcap=False, sampling={"temperature": 1.0}) or "")


# --------------------------------------------------------------- refusals --
class TheRefusals(unittest.TestCase):
    def test_phase_q_needs_phase_ns_build_and_qwen4_alone(self):
        k = kit()
        k.refused(self, "BENCH_Q_RUN=on is Phase Q's, on Phase N's build", BENCH_N_BUILD="off")
        k.refused(self, "BENCH_Q_RUN=on runs Qwen4's file alone", BENCH_ALT_MODEL2=str(k.q36),
                  BENCH_MODEL2_SUFFIX=NP.SUFFIX36, BENCH_MODEL2_DROP=" ".join(NP.Q4_FLAG),
                  BENCH_MODEL_ARCH="a", BENCH_MODEL2_ARCH="b")
        k.refused(self, "two phases' runs", BENCH_P_RUN="on")
        k.refused(self, "BENCH_Q_RUN='maybe' is not on or off", BENCH_Q_RUN="maybe")
        k.refused(self, "BENCH_Q_ROUND is Phase Q's", BENCH_Q_RUN=None, BENCH_Q_ROUND="1",
                  BENCH_ALT_MODEL2=str(k.q36), BENCH_MODEL2_SUFFIX=NP.SUFFIX36,
                  BENCH_MODEL2_DROP=" ".join(NP.Q4_FLAG), BENCH_MODEL_ARCH="a", BENCH_MODEL2_ARCH="b")
        k.refused(self, "BENCH_Q_ROUND='3' is not 0, 1 or 2", BENCH_Q_ROUND="3")
        k.refused(self, "BENCH_Q_DESIGN is Phase Q's", BENCH_Q_RUN=None, BENCH_Q_ROUND=None, BENCH_Q_DESIGN="8x8",
                  BENCH_ALT_MODEL2=str(k.q36), BENCH_MODEL2_SUFFIX=NP.SUFFIX36,
                  BENCH_MODEL2_DROP=" ".join(NP.Q4_FLAG), BENCH_MODEL_ARCH="a", BENCH_MODEL2_ARCH="b")
        k.refused(self, "BENCH_Q_DESIGN='6x8' is not 8x8, 8x6 or 6x6", BENCH_Q_DESIGN="6x8")
        # LLAMA_TRACE in the invocation's environment: refused as the runner loads, with Phase F's variables
        k.refused(self, "LLAMA_TRACE set in the environment this runner was started with", LLAMA_TRACE="1")
        for env in ({}, {"BENCH_Q_ROUND": "2"}, {"BENCH_Q_DESIGN": "8x6"}):
            with self.subTest(env=env):
                self.assertTrue(k.load(**env).Q_RUN)

    def test_each_setting_phase_q_needs(self):
        k = kit()
        extra = TN.TG.EXTRA
        cases = [({"BENCH_RESUME": "off"}, "BENCH_Q_RUN=on needs BENCH_RESUME=on"),
                 ({"BENCH_PIN_SLOTS": "off"}, "one request at a time on one slot"),
                 ({"BENCH_THINK": "off"}, "BENCH_Q_RUN=on runs Phase N's requests, thinking on"),
                 ({"BENCH_SERVER_EXTRA": extra.replace(" --spec-draft-sampling greedy", "")},
                  "does not hold `--spec-draft-sampling greedy` once"),
                 ({"BENCH_SERVER_EXTRA": extra.replace("sampling greedy", "sampling probabilistic")},
                  "does not hold `--spec-draft-sampling greedy` once"),
                 ({"BENCH_REQUEST_LIMITS": None}, f"so BENCH_REQUEST_LIMITS=all:{HANG}, not unset"),
                 ({"BENCH_REQUEST_LIMITS": "all:900"}, f"so BENCH_REQUEST_LIMITS=all:{HANG}, not all:900"),
                 ({"BENCH_ORDER": "williams", "BENCH_REPEATS": "8", "BENCH_SCHEDULE_SEED": str(QPRED.SEED)},
                  "the square names its design"),
                 ({"BENCH_ORDER": "williams", "BENCH_REPEATS": "8", "BENCH_SCHEDULE_SEED": "1",
                   "BENCH_Q_DESIGN": "8x8"}, f"the square's seed is {QPRED.SEED}, not 1"),
                 ({"BENCH_ORDER": "williams", "BENCH_REPEATS": "8", "BENCH_SCHEDULE_SEED": str(QPRED.SEED),
                   "BENCH_Q_DESIGN": "6x6"}, "BENCH_Q_DESIGN=6x6 runs"),
                 ({"BENCH_ORDER": "williams", "BENCH_REPEATS": "8", "BENCH_SCHEDULE_SEED": str(QPRED.SEED),
                   "BENCH_Q_DESIGN": "8x8", "BENCH_Q_ROUND": "1"}, "the square is round 0"),
                 ({"BENCH_LOAD_PILOT": "on", "BENCH_Q_DESIGN": "8x8"}, "has no design and no retry round"),
                 ({"BENCH_LOAD_PILOT": "on", "BENCH_Q_ROUND": "1"}, "has no design and no retry round"),
                 ({"BENCH_Q_ROUND": None}, "a run's invocation names its round"),
                 ({"BENCH_Q_ROUND": None, "BENCH_ORDER": "williams", "BENCH_REPEATS": "8",
                   "BENCH_SCHEDULE_SEED": str(QPRED.SEED), "BENCH_Q_DESIGN": "8x8"}, "a run's invocation names its round")]
        for env, why in cases:
            with self.subTest(env=env):
                m = k.load(**env)
                self.assertIn(why, "\n".join(m.arm_problems(ARMS)))
        # the known negatives: the run's square, a retry round's invocation, the pilot
        for env in ({}, {"BENCH_ORDER": "williams", "BENCH_REPEATS": "8", "BENCH_SCHEDULE_SEED": str(QPRED.SEED),
                         "BENCH_Q_DESIGN": "8x8", "BENCH_Q_ROUND": "0"},
                    {"BENCH_Q_DESIGN": "8x8", "BENCH_Q_ROUND": "2", "BENCH_ORDER": "cyclic"},
                    {"BENCH_LOAD_PILOT": "on"}, {"BENCH_LOAD_PILOT": "on", "BENCH_Q_ROUND": None}):
            with self.subTest(clean=env):
                self.assertEqual(k.load(**env).arm_problems(ARMS), [])
        m = k.load(BENCH_ORDER="williams", BENCH_REPEATS="6", BENCH_SCHEDULE_SEED=str(QPRED.SEED),
                   BENCH_Q_DESIGN="6x6")
        self.assertEqual(m.arm_problems(FALLBACK), [])
        self.assertIn("runs", "\n".join(m.arm_problems(ARMS)))
        # the arms of no other phase
        m = k.load()
        self.assertIn("unknown arm 'baseline-u4897f07'", "\n".join(m.arm_problems(["baseline-u4897f07"])))

    def test_the_other_phases_refusals_stand(self):
        k = TN.kit()
        k.refused(self, "BENCH_N_BUILD=on is Phase N's: it needs BENCH_MODEL2_SUFFIX", BENCH_ALT_MODEL2=None,
                  BENCH_MODEL2_SUFFIX=None, BENCH_MODEL2_DROP=None, BENCH_MODEL_ARCH=None, BENCH_MODEL2_ARCH=None)
        self.assertEqual(TN.module().arm_problems([NP.arm("qwen4", 0)]), [])


# ---------------------------------------------------------------- the body --
class TheBody(unittest.TestCase):
    def test_a_phase_q_request_names_its_sampling_and_nothing_else_does(self):
        m = module()
        self.assertIn("names its arm's sampling", raised(m.chat, "s", "u", hardcap=False) or "")
        self.assertIn("a request's own sampling is Phase Q's",
                      raised(TN.module().chat, "s", "u", hardcap=False, sampling={"seed": 1}) or "")


# --------------------------------------------------------------- the argv --
class TheArgv(unittest.TestCase):
    def check(self, k, *args, **env) -> subprocess.CompletedProcess:
        return subprocess.run([TN.PY, str(k.repo / "bench" / "d_argv_check.py"), *args], cwd=k.repo,
                              env=k.env(**{"BENCH_PIN_CPUS": "0-7", "BENCH_THREADS": "8", "BENCH_PORT": "18131",
                                           "BENCH_ARMS": None, **env}), capture_output=True, text=True, timeout=120)

    def test_each_arms_server_runs_its_depth_and_draft_sampling_once(self):
        k = kit()
        m = k.load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131")
        man = {"server_bin": {TN.NB.BUILD: str(k.nserver)}, "target": str(k.new1), "alt_target": str(k.new1),
               "draft": None}
        for arm in ARMS:
            with self.subTest(arm=arm):
                cmd = m.arm_server_cmd(arm)
                srv = cmd[cmd.index(str(k.nserver)) + 1:]
                at = [i for i, x in enumerate(srv) if x == "--spec-draft-sampling"]
                self.assertEqual(len(at), 1)
                self.assertEqual(srv[at[0] + 1], "probabilistic" if arm in PROB else "greedy")
                n = [srv[i + 1] for i, x in enumerate(srv) if x == "--spec-draft-n-max"]
                self.assertEqual(n, [str(DEPTH[arm])] if DEPTH[arm] else [])
                self.assertEqual("draft-mtp" in srv, arm in MTP)
                # read back to greedy, the argv is the report's for the arm's Phase N arm at its depth
                back = list(cmd)
                back[back.index("--spec-draft-sampling") + 1] = "greedy"
                self.assertEqual(back, D.argv_of(man, QPL.arm_spec(arm)["n_arm"]))
                self.assertEqual(m.arm_env_of(arm), {})
        p = k.load(BENCH_LOAD_PILOT="on")
        for arm in ARMS:
            self.assertEqual(p.arm_env_of(arm), {"LLAMA_TRACE": "1"}, arm)
        # the runner's one place for the value: a common argv without the flag gives a -prob arm none
        m0 = k.load(BENCH_SERVER_EXTRA=TN.TG.EXTRA.replace(" --spec-draft-sampling greedy", ""))
        self.assertIn("--spec-draft-sampling is in the server's argv 0 times, not once",
                      raised(m0.server_cmd, ["--spec-type", "draft-mtp"], draft_sampling="probabilistic") or "")
        self.assertNotIn("--spec-draft-sampling", m0.server_cmd(["--spec-type", "draft-mtp"]))

    def test_the_registered_argv_of_each_arm(self):
        text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        n = AC.registered_n_argv(NP, text)
        got = AC.registered_q_argv(NP, QPL, text, ARMS)
        for arm in ARMS:
            with self.subTest(arm=arm):
                d = DEPTH[arm]
                want = list(n[NP.arm("qwen4", 2 if d else 0)])
                if d:
                    want[want.index("--spec-draft-n-max") + 1] = str(d)
                if arm in PROB:
                    want[want.index("--spec-draft-sampling") + 1] = "probabilistic"
                self.assertEqual(got[arm], want)
                if d in (2, 3) and arm not in PROB:
                    self.assertEqual(got[arm], n[NP.arm("qwen4", d)])

    def test_the_arms_pass_and_each_difference_is_counted(self):
        k = QKit()
        p = self.check(k, "--q1", ",".join(ARMS))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("8 arms, 0 differences", p.stdout)
        p = self.check(k, "--q1", ",".join(ARMS), BENCH_LOAD_PILOT="on")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        p = self.check(k, "--q1", ",".join(FALLBACK), BENCH_Q_DESIGN="6x6")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("6 arms, 0 differences", p.stdout)
        p = self.check(k, "--q1", ",".join(FALLBACK), BENCH_LOAD_PILOT="on")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        for arms, env in ((ARMS[:7], {}), (FALLBACK, {"BENCH_Q_DESIGN": "8x8"}), (ARMS, {"BENCH_Q_DESIGN": "6x6"}),
                          (FALLBACK, {"BENCH_Q_DESIGN": "8x6"})):
            with self.subTest(arms=len(arms), env=env):
                p = self.check(k, "--q1", ",".join(arms), **env)
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn("--q1 checks Phase Q's arms", p.stdout)
        for env, why in (({"BENCH_Q_RUN": None, "BENCH_Q_ROUND": None}, "it needs BENCH_MODEL2_SUFFIX"),
                         ({"BENCH_MODEL_SUFFIX": "-x"}, "--q1 checks Phase Q's environment"),
                         ({"BENCH_RESUME": "off"}, "--q1 checks Phase Q's environment")):
            with self.subTest(env=env):
                p = self.check(k, "--q1", ",".join(ARMS), **env)
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn(why, p.stdout + p.stderr)
        p = self.check(k, "--q1", ",".join(ARMS), BENCH_THREADS="7")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("8 arms, 8 differences", p.stdout)
        p = self.check(k, "--q1", ",".join(ARMS), BENCH_PORT="18199")
        self.assertIn("the runner's port is 18199, the report's 18131", p.stdout)
        # the section's depth-2 flags changed: every MTP arm differs, no baseline
        f = k.repo / "PREREGISTRATION.md"
        reg = f.read_text()
        new = re.sub(r"(at depth 2 adding\s+`--spec-draft-n-max 2\s+--spec-draft-n-min) 1", r"\1 2", reg, count=1)
        self.assertNotEqual(new, reg)
        f.write_text(new)
        p = self.check(k, "--q1", ",".join(ARMS))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn(f"8 arms, {len(MTP)} differences", p.stdout)
        for arm in ARMS:
            self.assertEqual(f"{arm}: the runner would start, after its binary," in p.stdout, arm in MTP, arm)
        f.write_text(reg)
        # a flag the build's --help does not list
        flags = re.search(r"^== Flags .*?\n(.*?)(?=^== |\Z)", TN.REAL_RECORD, re.M | re.S).group(1)
        self.assertEqual(len(re.findall(r"(?<=\s)--spec-draft-sampling(?=\s)", flags)), 1)
        k.write_record(flags=re.sub(r"(?<=\s)--spec-draft-sampling(?=\s)", "", flags))
        p = self.check(k, "--q1", ",".join(ARMS), BENCH_BUILD_RECORD_SHA=k.nrec_sha)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("8 arms, 8 differences", p.stdout)

    def test_the_sections_design_and_qwen4s_file(self):
        k = QKit()
        f = k.repo / "PREREGISTRATION.md"
        reg = f.read_text()
        f.write_text(reg.rstrip("\n") + "\n\n" + fixture_section().replace(
            "The design is 8 arms in 8 blocks", "The design is 6 arms in 6 blocks", 1))
        p = self.check(k, "--q1", ",".join(ARMS), BENCH_LOAD_PILOT="on")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("--q1 checks Phase Q's arms", p.stdout)
        p = self.check(k, "--q1", ",".join(FALLBACK), BENCH_LOAD_PILOT="on")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        f.write_text(reg)
        p = self.check(k, "--q1", ",".join(ARMS), MODEL_TARGET=str(k.repo / "other.gguf"))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        for arm in ARMS:
            self.assertIn(f"{arm}: the runner would start", p.stdout)
            self.assertIn("not the build's server on Qwen4's file", p.stdout)

    def test_a_server_environment_beyond_the_trace_is_a_difference(self):
        k = QKit()
        m_env = {"BENCH_LOAD_PILOT": "on"}
        p = self.check(k, "--q1", ",".join(ARMS), **m_env)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        # the runner without its pilot's trace: every arm differs
        src = k.repo / "bench" / "retest_runner.py"
        text = src.read_text()
        old = "    if Q_RUN and LOAD_PILOT:\n        return {**ARM_ENV.get(arm_base(arm), {}), TRACE_ENV: \"1\"}\n"
        self.assertEqual(text.count(old), 1)
        src.write_text(text.replace(old, ""))
        p = self.check(k, "--q1", ",".join(ARMS), **m_env)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("8 arms, 8 differences", p.stdout)
        self.assertIn("beyond the runner's environment, not {'LLAMA_TRACE': '1'}", p.stdout)


# ----------------------------------------------------- schedule and design --
class TheSchedule(unittest.TestCase):
    def test_each_design_is_the_seeds_square(self):
        k = kit()
        full = QPL.blocks("8x8")
        six = QPL.blocks("6x6")
        self.assertEqual(QPL.blocks("8x6"), full[:6])
        self.assertEqual(len(full), 8)
        self.assertEqual(len(six), 6)
        self.assertEqual(QPL.balance_problems(full, ARMS), [])
        self.assertEqual(QPL.balance_problems(six, FALLBACK), [])
        self.assertNotEqual(QPL.balance_problems(full[:6], ARMS), [])
        for design, arms, rows in (("8x8", ARMS, full), ("8x6", ARMS, full[:6]), ("6x6", FALLBACK, six)):
            with self.subTest(design=design):
                m = k.load(BENCH_ORDER="williams", BENCH_REPEATS=str(len(rows)), BENCH_SCHEDULE_SEED=str(QPRED.SEED),
                           BENCH_Q_DESIGN=design)
                self.assertEqual(m.build_schedule(arms, len(rows), "williams"), rows)
                self.assertEqual(m.williams_square(arms, QPRED.SEED)[:len(rows)], rows)
        m = k.load(BENCH_ORDER="williams", BENCH_REPEATS="6", BENCH_SCHEDULE_SEED=str(QPRED.SEED), BENCH_Q_DESIGN="8x8")
        self.assertIn("is 8 arms in 8 blocks, not 8 in 6", raised(m.build_schedule, ARMS, 6, "williams") or "")
        # without a design, a square is whole, as before
        m = k.load()
        self.assertIn("BENCH_REPEATS must be 8, not 6", raised(m.build_schedule, ARMS, 6, "williams") or "")
        self.assertIn("the design is one of 8x8, 8x6, 6x6, not '7x7'", raised(QPL.blocks, "7x7") or "")

    def test_an_unbalanced_or_short_square_is_refused(self):
        real = QPL.Q.schedule
        try:
            QPL.Q.schedule = lambda arms: [list(arms)] * len(arms)
            self.assertIn("is not balanced", raised(QPL.blocks, "8x8") or "")
            QPL.Q.schedule = lambda arms: [list(r) for r in real(arms)][:-1]
            self.assertIn("is not 8 blocks of the 8 arms each once", raised(QPL.blocks, "8x8") or "")
        finally:
            QPL.Q.schedule = real
        self.assertEqual(len(QPL.blocks("8x8")), 8)

    def test_the_design_is_the_sections_one_sentence(self):
        sec = fixture_section()
        self.assertIn("The design is 8 arms in 8 blocks", sec)
        text = "# Registration\n\n" + sec
        self.assertEqual(QPL.design(text), "8x8")
        for old, new, why in (("The design is 8 arms in 8 blocks", "The design is 8 arms in 6 blocks", None),
                              ("The design is 8 arms in 8 blocks", "The design is 6 arms in 6 blocks", None),
                              ("The design is 8 arms in 8 blocks", "The design is 6 arms in 8 blocks", "not one of"),
                              ("The design is 8 arms in 8 blocks", "The design is a revision", "0 times, not once"),
                              ("**Not in this phase.**", "The design is 8 arms in 8 blocks. **Not in this phase.**",
                               "2 times, not once")):
            with self.subTest(new=new):
                t = text.replace(old, new, 1)
                if why is None:
                    self.assertEqual(QPL.design(t), new.split("is ")[1].replace(" arms in ", "x").replace(" blocks", ""))
                else:
                    self.assertIn(why, raised(QPL.design, t) or "")
        self.assertIn("has no `## Phase Q:` section", raised(QPL.design, "# Registration\n\n## Phase P: x\n") or "")
        # the heading exactly q_predictions'; once; never a fixture's section
        head = QPRED.HEADING
        for t, why in ((text.replace(head, head + " (draft)"), "not analysis/q_predictions.py's"),
                       (text + "\n" + head + "\n", "not analysis/q_predictions.py's"),
                       (re.sub(r"in `[^`]+`\)", "in `tests/fixtures/q_probe_fixture`)", text, count=1),
                        "names a probe summary under tests/")):
            with self.subTest(why=why):
                self.assertIn(why, raised(QPL.section, t) or "")
        # another section's sentence is not Phase Q's, before it or alone
        other = "## Phase P: x\n\nThe design is 6 arms in 6 blocks.\n\n"
        self.assertEqual(QPL.design("# Registration\n\n" + other + sec), "8x8")
        self.assertIn("has no `## Phase Q:` section",
                      raised(QPL.design, "## Phase P: x\n\nThe design is 8 arms in 8 blocks.\n") or "")

    def test_the_plans_constants_are_imported(self):
        c = QPL.constants()
        self.assertEqual((c["SEED"], c["BLOCKS"], c["FALLBACK_BLOCKS"]), (QPRED.SEED, 8, 6))
        self.assertEqual(c["ARMS"], ",".join(ARMS))
        self.assertEqual(c["FALLBACK_ARMS"], ",".join(FALLBACK))
        self.assertEqual((c["TEMPERATURE"], c["TOP_K"], c["TOP_P"], c["MIN_P"]),
                         (T1["temperature"], T1["top_k"], T1["top_p"], T1["min_p"]))
        self.assertEqual((c["HANG_S"], c["CAP"], c["BIN_SUFFIX"], c["MODEL_SUFFIX"]),
                         (NP.HANG_S, NP.CAP, "-" + NP.BUILD_TAG, NP.SUFFIX4))
        order = [json.loads(x)["tag"] for x in (ROOT / NP.PROMPTS).read_text().splitlines() if x.strip()]
        self.assertEqual(QPL.pilot(), order[:2])


# --------------------------------------------------------------- arm-runs --
class TheArmRuns(unittest.TestCase):
    """The eight arms end to end on the fake server, one invocation: every body the arm's sampling, the
    warm-up's too; every row records it; the servers' draft sampling, environment and /props."""

    @classmethod
    def setUpClass(cls):
        cls.k = QKit()
        cls.tags = cls.k.tags(2)
        cls.p = cls.k.run(timeout=600, BENCH_ARMS=",".join(ARMS), BENCH_ONLY_TAGS=",".join(cls.tags))

    def test_the_run_completes(self):
        self.assertEqual(self.p.returncode, 0, self.p.stdout[-1500:] + self.p.stderr[-1500:])
        self.assertTrue((self.k.out / "RUN_COMPLETE.json").exists())

    def test_every_body_and_row_carries_its_arms_sampling(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                r = self.k.record(arm, 0)
                self.assertEqual(len(r["servers"]), 1)
                s = r["servers"][0]
                bodies = self.k.bodies_of(s["server_pid"])
                self.assertEqual([user_of(b) for b in bodies], [WARM_UP] + [self.k.user(t) for t in self.tags])
                for b in bodies:
                    got = {x: b[x] for x in ("temperature", "seed", "top_k", "top_p", "min_p") if x in b}
                    self.assertEqual(got, sampling_of(arm))
                    self.assertTrue(b["stream"])
                for x in r["rows"]:
                    self.assertEqual((x["sampling"], x["draft_sampling"], x["q_round"], x["kn1_excluded"],
                                      x["kn1_why"]),
                                     (sampling_of(arm), QPL.arm_spec(arm)["draft_sampling"], 0, False, None))
                    self.assertEqual((x["attempt"], x["server_instance"]), (1, 1))
                argv = s["argv"]
                self.assertEqual(argv[argv.index("--spec-draft-sampling") + 1],
                                 "probabilistic" if arm in PROB else "greedy")
                self.assertEqual(s.get("server_env"), {})
                four = ("temperature", "top_k", "top_p", "min_p")
                self.assertEqual({k: (s.get("props_sampling") or {}).get(k) for k in four}, {k: T1[k] for k in four})
                log = self.k.log_of(s)
                self.assertEqual(log.count("sampler params:"), 1 + len(self.tags))
                # each request's own -lv 4 sampling line, and the warm-up's, as the log gives them
                want = {"top_k": sampling_of(arm).get("top_k", 20), "top_p": 0.95, "min_p": 0.05,
                        "temp": sampling_of(arm)["temperature"]}
                self.assertEqual([x.get("log_sampling") for x in r["rows"]], [want] * len(self.tags))
                self.assertEqual(s.get("log_sampling_warmup"), want)
                self.assertEqual({k: s["props_sampling"].get(k) for k in QPL.OFF_DEFAULTS}, QPL.OFF_DEFAULTS)
                self.assertNotIn("draft tokens", log)

    def test_one_request_in_flight_is_recorded(self):
        for arm in ARMS:
            self.assertEqual(self.k.record(arm, 0).get("max_client_requests_in_flight"), 1, arm)

    def test_the_manifest_records_each_arms_sampling(self):
        man = json.loads((self.k.out / "manifest.json").read_text())
        self.assertEqual((man["q_run"], man["q_design"], man["q_round"], man["llama_trace"]), (True, None, 0, False))
        self.assertEqual((man["temperature"], man["seed"]), (None, None))
        self.assertEqual(man["arm_sampling"], {a: sampling_of(a) for a in ARMS})
        self.assertEqual(man["arm_draft_sampling"], {a: QPL.arm_spec(a)["draft_sampling"] for a in ARMS})
        self.assertEqual(man["arm_env"], {})

    def test_a_sampling_line_off_its_body_is_recorded_as_logged(self):
        k = QKit({"q_params_lie": True})
        p = k.run(BENCH_ARMS=ARMS[3], BENCH_ONLY_TAGS=",".join(self.tags))
        self.assertEqual(p.returncode, 0, p.stdout[-800:] + p.stderr[-800:])
        rows = k.record(ARMS[3], 0)["rows"]
        self.assertEqual([x["log_sampling"]["top_k"] for x in rows], [21, 21])
        R = TN.TH._load(ROOT / "analysis" / "q_report.py", "q_report_lie_t")
        srv = k.record(ARMS[3], 0)["servers"][0]
        self.assertEqual(srv["log_sampling_warmup"]["top_k"], 21)
        # the server's warm-up line is read first, then the request's own
        self.assertEqual(R.sampling_problem(rows[0], ARMS[3], srv),
                         "sampling: its server's warm-up sampling line is not the arm's body's: top_k 21 for 20")
        srv["log_sampling_warmup"]["top_k"] = 20
        self.assertEqual(R.sampling_problem(rows[0], ARMS[3], srv),
                         "sampling: its -lv 4 sampling line is not its body's: top_k 21 for 20")

    def test_after_a_broken_stream_every_later_request_is_out_of_kn1(self):
        k = QKit()
        t1, t2, t3, t4 = k.tags(4)
        k.set_conf(rules=[k.rule(t2, "stream_error", at=3)])
        k.run(BENCH_ARMS=ARMS[3], BENCH_ONLY_TAGS=f"{t1},{t2},{t3},{t4}")
        rows = {x["tag"]: x for x in k.record(ARMS[3], 0)["rows"]}
        self.assertFalse(rows[t2]["stream_ok"])
        # before the broken stream: in; after it, every request of the arm-run: out
        self.assertEqual((rows[t1]["kn1_excluded"], rows[t1]["kn1_why"]), (False, None))
        for t in (t3, t4):
            self.assertEqual((rows[t]["kn1_excluded"], rows[t]["kn1_why"]),
                             (True, "a request before it in its arm-run was a broken stream"), t)

    def test_the_texts_follow_seed_temperature_and_draft_sampling(self):
        # the fake answers by its body and draft sampling, so a body that did not reach the server would show
        text = {a: [x["content"] for x in self.k.record(a, 0)["rows"]] for a in ARMS}
        self.assertNotEqual(text[ARMS[0]], text[ARMS[1]])         # the seed
        self.assertNotEqual(text[ARMS[3]], text[ARMS[5]])         # the draft sampling at 1.0
        self.assertNotEqual(text[ARMS[3]], text[ARMS[7]])         # the temperature


class TheLoadPilot(unittest.TestCase):
    """The load pilot: LLAMA_TRACE=1 for every server, its `accepted` lines in every MTP server's log and in no
    baseline's, each arm twice on its own server."""

    @classmethod
    def setUpClass(cls):
        cls.k = QKit()
        cls.p = cls.k.run(timeout=900, BENCH_ARMS=",".join(ARMS), BENCH_LOAD_PILOT="on",
                          BENCH_REPEATS=str(QPL.PILOT_REPEATS))

    def test_the_trace_reaches_every_pilot_server_and_shows_on_mtp_alone(self):
        self.assertEqual(self.p.returncode, 0, self.p.stdout[-1500:] + self.p.stderr[-1500:])
        man = json.loads((self.k.out / "manifest.json").read_text())
        self.assertEqual(man["arm_env"], {a: {"LLAMA_TRACE": "1"} for a in ARMS})
        self.assertTrue(man["llama_trace"])
        for arm in ARMS:
            for rep in range(QPL.PILOT_REPEATS):
                with self.subTest(arm=arm, rep=rep):
                    r = self.k.record(arm, rep)
                    s = r["servers"][0]
                    self.assertEqual(s["server_env"], {"LLAMA_TRACE": "1"})
                    self.assertEqual([x["tag"] for x in r["rows"]], QPL.pilot())
                    log = self.k.log_of(s)
                    self.assertEqual(len(re.findall(r"accepted\s+\d+/\s*\d+ draft tokens", log)) > 0, arm in MTP)
                    for x in r["rows"]:
                        self.assertEqual((x["sampling"], x["kn1_excluded"]), (sampling_of(arm), False))


# ------------------------------------------------------------ KN1's rule --
class TheKN1Rule(unittest.TestCase):
    def test_the_rule(self):
        m = module()
        self.assertEqual(m.q_kn1(1, 1), (False, None))
        self.assertEqual(m.q_kn1(2, 2), (True, "attempt 2"))
        self.assertEqual(m.q_kn1(1, 2), (True, "server instance 2, after a crash"))
        r = kit().load(BENCH_Q_ROUND="1")
        self.assertEqual(r.q_kn1(1, 1), (True, "retry round 1"))

    def test_a_crash_excludes_the_request_resumed_and_every_later_one_in_every_arm(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                k = QKit()
                t1, t2, t3 = k.tags(3)
                k.set_conf(rules=[k.rule(t2, "crash")])
                p = k.run(BENCH_ARMS=arm, BENCH_ONLY_TAGS=f"{t1},{t2},{t3}")
                self.assertEqual(p.returncode, 0, p.stdout[-800:] + p.stderr[-800:])
                r = k.record(arm, 0)
                got = [(x["tag"], x["attempt"], x["server_instance"], x["kn1_excluded"], x["kn1_why"])
                       for x in r["rows"]]
                self.assertEqual(got, [(t1, 1, 1, False, None), (t2, 2, 2, True, "attempt 2"),
                                       (t3, 1, 2, True, "server instance 2, after a crash")])
                # the new server's warm-up and requests carry the arm's sampling
                for s in r["servers"]:
                    for b in k.bodies_of(s["server_pid"]):
                        self.assertEqual({x: b[x] for x in ("temperature", "seed", "top_k", "top_p", "min_p")
                                          if x in b}, sampling_of(arm))
                # a retry round's invocation: every row out of KN1
                p = k.run(BENCH_ARMS=arm, BENCH_ONLY_TAGS=t1, BENCH_Q_ROUND="1", BENCH_BLOCK="0",
                          BENCH_OUT=str(k.t / "retry"))
                self.assertEqual(p.returncode, 0, p.stdout[-800:] + p.stderr[-800:])
                rr = json.loads((k.t / "retry" / f"{arm}__rep0.json").read_text())
                self.assertEqual([(x["q_round"], x["kn1_excluded"], x["kn1_why"]) for x in rr["rows"]],
                                 [(1, True, "retry round 1")])



# ------------------------------------------------------- the report reads --
def gate_patched(k: QKit, R, run: Path):
    """The patches that make the kit's build, argv and CPUs the registered ones in the report's server gate: the
    build the kit's record gives, each Phase N arm's argv the kit's greedy arm's at that depth, the kit's CPUs."""
    argv, cpus = {}, set()
    for f in sorted(run.glob("*/*__rep*.json")):
        r = json.loads(f.read_text())
        arm = r["arm"]
        for srv in r.get("servers") or []:
            cpus.add(srv.get("cpus_allowed"))
            if not arm.endswith("-prob"):
                argv.setdefault(QPL.arm_spec(arm)["n_arm"], srv["argv"])
    s = contextlib.ExitStack()
    s.enter_context(unittest.mock.patch.object(R.NR, "read_build", lambda: (k.nbuild, k.nrec_sha, None)))
    s.enter_context(unittest.mock.patch.object(R.H, "h_argv", lambda man, arm: argv.get(arm)))
    s.enter_context(unittest.mock.patch.object(R.H, "CPUS", tuple(cpus - {None})))
    return s


class TheRealArgv(unittest.TestCase):
    """The server gate's argv check against the registered argv itself (Phase H's `h_argv`, unpatched), on the
    argv the driver recorded in Phase P's load pilot (tests/fixtures/p_pilot_argv.json): Phase N's Qwen4 baseline
    and depth-2 server at one request in flight, `taskset -c 0-7 SERVER ...`."""

    FIX = json.loads((ROOT / "tests" / "fixtures" / "p_pilot_argv.json").read_text())

    def check(self, R, srv, arm):
        real = R.H.h_argv

        def argv_only(one, arm_, man, want, mapped0):
            return None if one.get("argv") == real(man, arm_) else "its argv differs from the registration"
        with unittest.mock.patch.object(R.H, "server_problem", argv_only):
            return R.server_problem(srv, arm, self.FIX["manifest"], None, None)

    def test_the_driver_argv_passes_and_another_depth_does_not(self):
        R = TN.TH._load(ROOT / "analysis" / "q_report.py", "q_report_argv_t")
        ident = {"model_path": self.FIX["manifest"]["alt_target"], "arch": NP.files()["qwen4"]["architecture"]}
        base = dict(self.FIX["servers"][NP.arm("qwen4", 0)], warmup={"ok": True}, server_identity=ident)
        mtp = dict(self.FIX["servers"][NP.arm("qwen4", 2)], warmup={"ok": True},
                   server_identity=dict(ident, mtp_draft_model=ident["model_path"]))

        def prob(srv):
            a = list(srv["argv"])
            a[a.index("--spec-draft-sampling") + 1] = "probabilistic"
            return dict(srv, argv=a)
        for arm, srv in ((ARMS[0], base), (ARMS[1], base), (ARMS[3], mtp), (ARMS[7], mtp), (ARMS[5], prob(mtp))):
            with self.subTest(arm=arm):
                self.assertEqual(srv["argv"][:3], ["taskset", "-c", "0-7"])
                self.assertIsNone(self.check(R, srv, arm))
        for arm, srv, why in ((ARMS[2], mtp, "its argv differs from the registration"),
                              (ARMS[4], mtp, "its argv differs from the registration"),
                              (ARMS[3], base, "its argv differs from the registration"),
                              (ARMS[3], prob(mtp), "does not run --spec-draft-sampling greedy once")):
            with self.subTest(arm=arm, why=why):
                self.assertIn(why, self.check(R, srv, arm) or "")


class TheReportReadsTheRun(unittest.TestCase):
    """analysis/q_report.py on a run the runner wrote: the square's rows and a retry round's, the first counted
    attempt in round order, KN1 by each row's record, and the retries by request."""

    @classmethod
    def setUpClass(cls):
        cls.k = k = QKit()
        cls.R = TN.TH._load(ROOT / "analysis" / "q_report.py", "q_report_run_t")
        cls.arms = [ARMS[0], ARMS[3]]
        cls.t1, cls.t2 = k.tags(2)
        cls.rundir = k.t / "q1_run"
        # the square: one block, the second prompt's stream broken in the depth-2 arm (a row that does not count)
        k.set_conf(rules=[k.rule(cls.t2, "stream_error", at=3)])
        cls.p1 = k.run(BENCH_ARMS=",".join(cls.arms), BENCH_ONLY_TAGS=f"{cls.t1},{cls.t2}", BENCH_Q_ROUND="0",
                       BENCH_OUT=str(cls.rundir / "sq1"))
        with gate_patched(k, cls.R, cls.rundir):
            cls.first = cls.R.retries(cls.rundir, 1)
        k.set_conf(rules=[])
        cls.p2 = k.run(BENCH_ARMS=cls.arms[0], BENCH_ONLY_TAGS=cls.t2, BENCH_Q_ROUND="1", BENCH_BLOCK="0",
                       BENCH_OUT=str(cls.rundir / f"retry_{cls.arms[0]}_rep0"))

    def setUp(self):
        self.patches = gate_patched(self.k, self.R, self.rundir)
        self.patches.__enter__()
        self.addCleanup(self.patches.__exit__, None, None, None)

    def test_the_runs_end_as_the_driver_reads_them(self):
        # the square leaves the broken request for the retry rounds: RUN_FAILED.json naming it, which the driver
        # reads as finished; the retry completes
        self.assertEqual(self.p1.returncode, 1, self.p1.stdout[-800:] + self.p1.stderr[-800:])
        probs = json.loads((self.rundir / "sq1" / "RUN_FAILED.json").read_text())["problems"]
        self.assertTrue(probs and all(f"{self.arms[0]} rep0 prompt {self.t2}" in x for x in probs), probs)
        self.assertEqual(self.p2.returncode, 0, self.p2.stdout[-800:] + self.p2.stderr[-800:])

    def test_the_runners_own_manifests_pass_the_fields_phase_n_compares(self):
        # the report's expectations against what the runner writes, the square's and a retry round's
        keys = ("arm_concurrency", "arm_ctx", "registered_tags", "arm_server_bin", "arm_target")
        for where, arms, square_, block, rnd in (("sq1", self.arms, True, None, 0),
                                                 (f"retry_{self.arms[0]}_rep0", self.arms[:1], False, 0, 1)):
            man = json.loads((self.rundir / where / "manifest.json").read_text())
            got = self.R.manifest_problems(man, where, arms, "8x8", square_, block, rnd)
            with self.subTest(where=where):
                for key in keys:
                    self.assertFalse([x for x in got if f"manifest {key} is" in x], got)
                    self.assertIn(key, man)
                if not square_:
                    self.assertFalse([x for x in got if "only_tags" in x], got)

    def test_a_row_that_does_not_count_is_retried_and_the_retry_counts_out_of_kn1(self):
        order = [json.loads(x)["tag"] for x in (ROOT / NP.PROMPTS).read_text().splitlines() if x.strip()]
        broken = json.loads((self.rundir / "sq1" / f"{self.arms[0]}__rep0.json").read_text())
        self.assertEqual([x["tag"] for x in broken["rows"]], [self.t1, self.t2])
        # before the retry: the broken request is listed with every prompt the square did not send
        self.assertEqual(self.first, [(self.arms[0], 0, [t for t in order if t != self.t1]),
                                      (self.arms[1], 0, [t for t in order if t not in (self.t1, self.t2)])])
        tab, blocks = self.R.load(self.rundir)
        self.assertEqual(blocks, 1)
        self.assertEqual(sorted(tab), sorted([(self.arms[0], 0, self.t1), (self.arms[0], 0, self.t2),
                                              (self.arms[1], 0, self.t1), (self.arms[1], 0, self.t2)]))
        row = tab[(self.arms[0], 0, self.t2)]
        self.assertEqual((row["q_round"], row["kn1_excluded"], row["kn1_why"]), (1, True, "retry round 1"))
        self.assertEqual(tab[(self.arms[0], 0, self.t1)]["kn1_excluded"], False)
        # after it: that arm-run is not listed for round 1 again, and round 2 lists what is still missing
        self.assertEqual([x[0] for x in self.R.retries(self.rundir, 1)], [self.arms[1]])
        self.assertEqual(self.R.retries(self.rundir, 2)[0], (self.arms[0], 0, [t for t in order
                                                                           if t not in (self.t1, self.t2)]))

    def test_a_request_on_a_server_with_no_warm_up_does_not_count(self):
        d = TN.TG.scratch() / "run"
        shutil.copytree(self.rundir, d)
        f = d / "sq1" / f"{self.arms[1]}__rep0.json"
        r = json.loads(f.read_text())
        r["servers"][0]["warmup"] = {"ok": False, "error": "x"}
        f.write_text(json.dumps(r))
        tab, _ = self.R.load(d)
        self.assertNotIn((self.arms[1], 0, self.t1), tab)
        self.assertIn((self.arms[0], 0, self.t1), tab)

    def test_a_reason_common_to_half_the_square_stops_the_retries(self):
        with unittest.mock.patch.object(self.R, "common_reason", lambda att: ("x", 2, 2)):
            self.assertIn("for one reason, 'x'", raised(self.R.retries, self.rundir, 1) or "")
        att = [{"round": "sq1", "attempt": 1, "ok": False, "why": "its stream was not answered (x)", "arm": a}
               for a in self.arms] + [{"round": "sq1", "attempt": 1, "ok": True, "why": "", "arm": self.arms[1]}]
        self.assertIsNotNone(self.R.common_reason(att))
        att[0]["arm"] = att[1]["arm"] = self.arms[1]
        self.assertIsNone(self.R.common_reason(att))


class TheReportsGates(unittest.TestCase):
    """analysis/q_report.py's server gate, crash rule, material and scoring on a run the runner wrote: a crash in
    the depth-2 arm, resumed; each check both ways."""

    @classmethod
    def setUpClass(cls):
        cls.k = k = QKit()
        cls.R = TN.TH._load(ROOT / "analysis" / "q_report.py", "q_report_gate_t")
        cls.arms = [ARMS[3], ARMS[0], ARMS[5]]
        cls.tags = k.tags(3)
        k.set_conf(rules=[k.rule(cls.tags[1], "crash", xid=[109], n4=True)])
        cls.rundir = k.t / "q1_gate"
        cls.p = k.run(BENCH_ARMS=",".join(cls.arms), BENCH_ONLY_TAGS=",".join(cls.tags), BENCH_Q_ROUND="0",
                      BENCH_OUT=str(cls.rundir / "sq1"))

    def copy(self) -> Path:
        d = TN.TG.scratch() / "run"
        shutil.copytree(self.rundir, d)
        return d

    def edit(self, d: Path, arm: str, fn) -> None:
        f = d / "sq1" / f"{arm}__rep0.json"
        r = json.loads(f.read_text())
        fn(r)
        f.write_text(json.dumps(r))

    def att(self, d: Path) -> list[dict]:
        # the registered argv: the unedited run's
        with gate_patched(self.k, self.R, self.rundir):
            return self.R.attempts(d)

    def test_every_server_passes_the_gate_and_the_crash_is_an_attempt(self):
        self.assertEqual(self.p.returncode, 0, self.p.stdout[-800:] + self.p.stderr[-800:])
        a = self.att(self.rundir)
        answered = [x for x in a if x["answered"]]
        self.assertEqual(len(answered), 3 * len(self.tags))
        self.assertTrue(all(x["ok"] for x in answered), [x["why"] for x in answered if not x["ok"]])
        crashed = [x for x in a if not x["answered"]]
        self.assertEqual([(x["arm"], x["tag"]) for x in crashed], [(ARMS[3], self.tags[1])])
        self.assertGreater(crashed[0]["tokens"], 0)
        c = self.R.crash_rule(a)
        self.assertEqual((c[ARMS[3]]["own"], c[ARMS[3]]["base"]), (1, 0))
        self.assertEqual(self.R.crash_classes(a), {ARMS[3]: {"D": 1}})

    def test_a_server_off_the_registration_does_not_count(self):
        def ds(r):
            s = r["servers"][0]["argv"]
            s[s.index("--spec-draft-sampling") + 1] = "greedy"
        for arm, fn, why in ((ARMS[5], ds, "its argv does not run --spec-draft-sampling probabilistic once"),
                             (ARMS[0], lambda r: r["servers"][0]["server_env"].update(LLAMA_TRACE="1"),
                              "its server's environment shows"),
                             (ARMS[0], lambda r: r["servers"][0].update(server_lib_sha256={}),
                              "its shared libraries are not"),
                             (ARMS[0], lambda r: r["servers"][0]["argv"].__setitem__(
                                 r["servers"][0]["argv"].index("-ngl") + 1, "998"),
                              "its argv differs from the registration"),
                             (ARMS[0], lambda r: r["servers"][0]["server_identity"].update(arch="x"),
                              "the architecture 'x'")):
            with self.subTest(why=why):
                d = self.copy()
                self.edit(d, arm, fn)
                bad = [x for x in self.att(d) if x["answered"] and not x["ok"]]
                self.assertEqual({x["arm"] for x in bad}, {arm})
                self.assertTrue(all(why in x["why"] for x in bad), [x["why"] for x in bad])

    def test_a_request_off_its_sampling_does_not_count_and_is_counted(self):
        def lie(r):
            r["rows"][0]["log_sampling"]["top_k"] = 21
        for arm, fn, why in ((ARMS[0], lie, "sampling: its -lv 4 sampling line is not its body's: top_k 21 for 20"),
                             (ARMS[0], lambda r: r["rows"][0]["sampling"].update(seed=7),
                              "sampling: its row records the body {'temperature': 1.0, 'top_k': 20, 'top_p': 0.95, "
                              "'min_p': 0.05, 'seed': 7}, not its arm's {'temperature': 1.0, 'top_k': 20, "
                              "'top_p': 0.95, 'min_p': 0.05, 'seed': 42}"),
                             (ARMS[0], lambda r: r["rows"][1].update(log_sampling=None),
                              "sampling: its -lv 4 sampling line is not its body's: no sampler params line"),
                             (ARMS[3], lambda r: r["servers"][0]["log_sampling_warmup"].update(top_k=21),
                              "sampling: its server's warm-up sampling line is not the arm's body's: top_k 21 for 20"),
                             (ARMS[3], lambda r: r["servers"][0]["props_sampling"].update(repeat_penalty=1.1),
                              "sampling: its /props gives repeat_penalty 1.1, not the registered defaults")):
            with self.subTest(why=why):
                d = self.copy()
                self.edit(d, arm, fn)
                bad = [x for x in self.att(d) if x["answered"] and not x["ok"]]
                self.assertTrue(bad and all(x["arm"] == arm and x["why"] == why for x in bad),
                                [(x["arm"], x["why"]) for x in bad])
        d = self.copy()
        self.edit(d, ARMS[0], lie)
        with gate_patched(self.k, self.R, self.rundir), \
                unittest.mock.patch.object(self.R.q_plan(), "design", lambda: "8x8"), \
                unittest.mock.patch.object(self.R.q_plan(), "section", lambda text=None: ""):
            out = self.R.analyse(d)
        self.assertIn("Requests not counted for their sampling: 1\n", out)
        self.assertIn(f"- sq1 {ARMS[0]} rep0 {self.tags[0]}: sampling: its -lv 4", out)

    def test_the_material_of_a_run(self):
        d = self.copy()
        man = json.loads((d / "sq1" / "manifest.json").read_text())
        good = {**man, **self.R.manifest_want(self.arms, "8x8", True),
                "crash_gate": ["bash", "bench/gpu_state.sh", "--expect-zeroed", man.get("offsets_zeroed")]}
        self.assertEqual(self.R.manifest_problems(good, "sq1", self.arms, "8x8", True), [])
        for key, val in (("q_design", None), ("q_round", 1), ("llama_trace", True), ("arm_env", {"x": {}}),
                         ("arm_concurrency", {}), ("arm_ctx", {}), ("registered_tags", []), ("arm_server_bin", {}),
                         ("arm_target", {}), ("schedule_seed", 1), ("arm_sampling", {}), ("temperature", 0.0), ("order_mode", "cyclic"),
                         ("request_limits", {"all": 900}), ("schedule", [])):
            with self.subTest(key=key):
                got = self.R.manifest_problems({**good, key: val}, "sq1", self.arms, "8x8", True)
                self.assertTrue(got and all(f"manifest {key} is" in x for x in got), got)
        self.assertIn("names another phase's setting (p_run)",
                      " ".join(self.R.manifest_problems({**good, "p_run": True}, "sq1", self.arms, "8x8", True)))
        self.assertIn("crash gate is ['x'], not the zeroed check",
                      " ".join(self.R.manifest_problems({**good, "crash_gate": ["x"]}, "sq1", self.arms, "8x8", True)))
        retry = {**good, **self.R.manifest_want([ARMS[0]], "8x8", False, 2, 1), "only_tags": [self.tags[0]],
                 **{k: {ARMS[0]: good[k][ARMS[0]]} for k in ("arm_server_bin", "arm_target")}}
        self.assertEqual(self.R.manifest_problems(retry, "retry_x_rep2", [ARMS[0]], "8x8", False, 2, 1), [])
        for tags in (None, [], ["no-such-tag"]):
            with self.subTest(only_tags=tags):
                got = self.R.manifest_problems({**retry, "only_tags": tags}, "retry_x_rep2", [ARMS[0]], "8x8",
                                               False, 2, 1)
                self.assertEqual(got, [f"retry_x_rep2 manifest only_tags is {tags!r}, not tags of the registered list"])
        self.assertTrue(self.R.manifest_problems(retry, "retry_x_rep2", [ARMS[0]], "8x8", False, 2, 2))
        # the whole run: the design, each manifest, the prompt file, the build and Qwen4's files
        with gate_patched(self.k, self.R, self.rundir), \
                unittest.mock.patch.object(self.R.q_plan(), "design", lambda: "8x8"):
            m = self.R.material(d)
            self.assertTrue(any("sq1 manifest q_design is None" in x for x in m), m)
            self.assertTrue(any("target_files hash to" in x for x in m), m)
            (d / "sq1" / "manifest.json").write_text(json.dumps({**man, "prompt_file_sha256": "0" * 64}))
            self.assertTrue(any("ran the prompt file of sha256 '0000" in x for x in self.R.material(d)))
        with unittest.mock.patch.object(self.R.q_plan(), "design", lambda: (_ for _ in ()).throw(SystemExit("x"))):
            self.assertEqual(self.R.material(d), ["the registered design cannot be read: x"])

    def test_a_server_that_loaded_another_file_is_the_runs_material(self):
        for what, key in (("the model", "model_path"), ("its MTP draft context", "mtp_draft_model")):
            with self.subTest(what=what):
                d = self.copy()
                self.edit(d, ARMS[3], lambda r, k=key: r["servers"][0]["server_identity"].update(
                    {k: "/elsewhere/other.gguf"}))
                with gate_patched(self.k, self.R, self.rundir):
                    why, material = self.R.gates(d, [])
                said = f"its log names {what} '/elsewhere/other.gguf', not Qwen4's file"
                self.assertEqual(sum(said in x for x in material), 1, material)
                self.assertEqual(sum(said in x for x in why), 1, why)

    def test_the_crash_rule_and_the_material_reach_the_families(self):
        seen = {}

        def fam(tab, blocks, **kw):
            seen.update(kw)
            return real(tab, blocks, **kw)
        real = self.R.families
        crashes = {a: {"own": 0, "base": 0, "against": ARMS[0], "p": 1.0, "failing": a == ARMS[3]} for a in ARMS[2:7]}
        with gate_patched(self.k, self.R, self.rundir), \
                unittest.mock.patch.object(self.R, "material", lambda run: ["m"]), \
                unittest.mock.patch.object(self.R, "gates", lambda run, att: ([], [])), \
                unittest.mock.patch.object(self.R, "crash_rule", lambda att: crashes), \
                unittest.mock.patch.object(self.R, "families", fam), \
                unittest.mock.patch.object(self.R, "n_texts", lambda: {"x": None}), \
                unittest.mock.patch.object(self.R.q_plan(), "section", lambda text=None: ""):
            self.R.analyse(self.rundir)
            self.assertEqual((seen["failing"], seen["gated"], seen["n_texts"], seen["fallback"]),
                             ({ARMS[3]}, ["m"], {"x": None}, False))
            self.R.analyse(self.rundir, design="6x6")
            self.assertTrue(seen["fallback"])

    def env_txt(self, d: Path) -> None:
        """The driver's files of a complete q1 run, every line the gates read."""
        k = self.k
        man = json.loads((d / "sq1" / "manifest.json").read_text())
        reg = self.reg()
        q4, q4b = reg["qwen4"], reg["qwen4-second"]
        b = k.nbuild
        (d / "env.txt").write_text(
            "run: q1  seed: 20261230  arms: x\npilot: 0  client cpus: 8-10  sampler cpu: 11\n"
            f"build's clone: /x  HEAD {b['commit']}  tree {b['tree']}  status: clean\n"
            f"build's record: {TN.NB.RECORD_REL} sha256 {k.nrec_sha}; 15 files of 1 build, 0 differences\n"
            f"new model file: {q4[0]} sha256 {q4[1]} ({q4[2]} bytes)\n"
            f"its second file: {q4b[0]} sha256 {q4b[1]} ({q4b[2]} bytes)\n"
            "model check: checked: 2 files, 2 distinct, 20.0 s\n"
            "kernel log: read by sudo -n journalctl -k before the run\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0)\n"
            "crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed "
            f"{man.get('offsets_zeroed')}\n"
            f"positive control: pass /r/results/pilot/qload_20261223_000000 pilot commit {'a' * 40} run commit "
            f"{'b' * 40}\ngit: {'b' * 40} 0 modified tracked files\n")
        (d / "RUN_COMPLETE").write_text("x\n")
        (d / "gpu_state_after.txt").write_text("x\n")
        (d / "ACTIVITY.txt").write_text("no tool call during the run\n")

    def reg(self) -> dict:
        k = self.k
        return {"qwen4": (TN.FILES["qwen4"]["path"], TN.TM.sha_of(k.new1), k.new1.stat().st_size),
                "qwen4-second": (TN.FILES["qwen4"]["path"].replace("00001-of", "00002-of"), TN.TM.sha_of(k.new2),
                                 k.new2.stat().st_size)}

    def gates(self, d: Path) -> tuple[list[str], list[str]]:
        with gate_patched(self.k, self.R, self.rundir), \
                unittest.mock.patch.object(self.R.NR, "registered_files", self.reg), \
                unittest.mock.patch.object(self.R.G, "pilot_commit_problems", lambda a, b: []):
            return self.R.gates(d, self.R.attempts(d))

    def test_the_whole_run_gates(self):
        d = self.copy()
        self.env_txt(d)
        self.assertEqual(self.gates(d), ([], []))

        def env(old, new):
            def edit(d):
                t = (d / "env.txt").read_text()
                self.assertIn(old, t)
                (d / "env.txt").write_text(t.replace(old, new))
            return edit
        cases = [(lambda d: (d / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE", False),
                 (env("pilot: 0 ", "pilot: load-q1 "), "does not record a run that is not a pilot", False),
                 (env("run: q1 ", "run: p1 "), "names run 'p1', not q1", False),
                 (env("/qload_", "/pload_"), "records no passing control from a Phase Q load pilot", False),
                 (env(f"run commit {'b' * 40}", f"run commit {'c' * 40}"), "the run's", False),
                 (env(" 0 modified tracked", " 2 modified tracked"), "no tracked file modified", False),
                 (env("offsets_zeroed: yes", "offsets_zeroed: no"), "the offsets zeroed", False),
                 (env("kernel log: read", "kernel log: unread"), "the kernel log was read", False),
                 (env("status: clean", "status: dirty"), "the build's clone", True),
                 (env("0 differences", "1 differences"), "every file of the build", True),
                 (env("2 distinct", "1 distinct"), "Qwen4's two files", True),
                 (lambda d: (d / "gpu_state_after.txt").unlink(), "the clock-state check", False),
                 (lambda d: (d / "STOPPED.txt").write_text("x"), "the run has STOPPED.txt", False),
                 (lambda d: (d / "OFFSETS_NOT_RESTORED").write_text("x"), "the run has OFFSETS_NOT_RESTORED", False),
                 (lambda d: (d / "ACTIVITY.txt").unlink(), "no reading of the activity rule is recorded", False)]
        cases += [(lambda d, n=n: (d / "sq1" / n).write_text("{}"), f"sq1 has {n}", False) for n in self.R.MARKERS]
        cases.append((lambda d: self.edit(d, ARMS[0], lambda r: r.update(crashed={})), "its crashes are not a list",
                      False))
        for edit, why, material in cases:
            with self.subTest(why=why):
                d = self.copy()
                self.env_txt(d)
                edit(d)
                g, m = self.gates(d)
                self.assertTrue(any(why in x for x in g), g)
                self.assertEqual(any(why in x for x in m), material, m)
        d = self.copy()
        self.env_txt(d)
        with unittest.mock.patch.object(self.R, "common_reason", lambda att: ("x", 2, 2)):
            self.assertTrue(any("do not count for one reason, 'x'" in x for x in self.gates(d)[0]))
        # a pilot's directory is refused, whatever its env.txt says
        p = TN.TG.scratch() / "results" / "pilot" / "q1_x"
        shutil.copytree(self.rundir, p)
        self.env_txt(p)
        self.assertIn("env.txt does not record a run that is not a pilot", self.gates(p)[0])

    def test_each_arm_runs_record(self):
        def two(r):
            r["servers"].append(dict(r["servers"][0]))
        cases = ((ARMS[0], two, "two server records share an instance"),
                 (ARMS[0], lambda r: r["servers"][0]["server_identity"].update(model_path="/x/other.gguf"),
                  "its log names the model '/x/other.gguf', not Qwen4's file"),
                 (ARMS[0], lambda r: r.update(crashed={}), "its crashes are not a list"),
                 (ARMS[0], lambda r: r.update(repeat=3), "its record names repeat 3"),
                 (ARMS[0], lambda r: r.update(max_client_requests_in_flight=2), "2 requests in flight"),
                 (ARMS[0], lambda r: r.pop("max_client_requests_in_flight"), "None requests in flight, not 1"),
                 (ARMS[0], lambda r: r.update(rows=[], max_client_requests_in_flight=1), "1 requests in flight, not 0"))
        man = json.loads((self.rundir / "sq1" / "manifest.json").read_text())
        self.assertEqual(self.R.record_problems(self.rundir, man, []), [])
        # an arm-run that answered nothing had no request in flight: 0, not 1
        d = self.copy()
        self.edit(d, ARMS[0], lambda r: r.update(rows=[], max_client_requests_in_flight=0))
        self.assertEqual(self.R.record_problems(d, man, []), [])
        for arm, fn, why in cases:
            with self.subTest(why=why):
                d = self.copy()
                self.edit(d, arm, fn)
                material: list[str] = []
                got = self.R.record_problems(d, man, material)
                # a server that loaded another file is the run's material, not one of the returned problems
                self.assertEqual(bool(material), "its log names" in why, material)
                self.assertTrue(any(why in x for x in got + material), (got, material))
        d = self.copy()
        self.R.record_path(d, "sq1", ARMS[0], 0).unlink()
        self.assertIn(f"sq1 {ARMS[0]} rep0: it has no record", self.R.record_problems(d, man, []))

    def test_the_same_directory_gives_the_same_bytes(self):
        with gate_patched(self.k, self.R, self.rundir), \
                unittest.mock.patch.object(self.R.q_plan(), "design", lambda: "8x8"), \
                unittest.mock.patch.object(self.R.q_plan(), "section", lambda text=None: ""):
            a, b = self.R.analyse(self.rundir), self.R.analyse(self.rundir)
        self.assertEqual(a, b)
        self.assertIn("Requests out of KN1: ", a)
        self.assertIn("Collapses (Phase P's detector", a)
        self.assertIn("Arm 8 against Phase N's depth-2 arm (described): ", a)
        self.assertIn("Prediction the predictions: not scored", a)

    def test_the_report_puts_it_together(self):
        with gate_patched(self.k, self.R, self.rundir), \
                unittest.mock.patch.object(self.R.q_plan(), "design", lambda: "8x8"), \
                unittest.mock.patch.object(self.R.q_plan(), "section", lambda text=None: ""):
            out = self.R.analyse(self.rundir)
        self.assertIn(f"Crash rule {ARMS[3]}: 1 own crashes against 0 of {ARMS[0]}", out)
        self.assertIn("Verdicts withheld. verdicts withheld: the run is not the registered one", out)
        self.assertIn("Not the registered run: sq1 manifest", out)
        self.assertIn(f"Crashes of {ARMS[3]}, by class: {{'D': 1}}", out)


# ----------------------------------------------------------------- driver --
Q_CASES = '''  bench/q_control.py) echo "q_control $*" >> "@STATE@/qcontrol.log"
    [ -e "@STATE@/qcontrol_fail" ] && { echo "the pilot stopped"; exit 1; }; echo "control passes"; exit 0 ;;
  analysis/q_report.py) echo "q_report $*" >> "@STATE@/qreport.log"; cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
'''
Q_PY_STUB = TN.N_PY_STUB.replace("  analysis/d_report.py)", Q_CASES + "  analysis/d_report.py)", 1)
assert Q_PY_STUB != TN.N_PY_STUB
_SECTION: list[str] = []
_SECTION_DIR: list[Path] = []


def probe_copy() -> Path:
    """The synthetic fixture's summary without its `fixture` field, in a scratch directory outside tests/: a
    summary analysis/q_predictions.py reads as a probe's, for the tests' registration."""
    import hashlib
    d = TN.TG.scratch() / "probe"
    d.mkdir()
    summary = json.loads((ROOT / "tests" / "fixtures" / "q_probe_fixture" / "summary.json").read_text())
    del summary["fixture"]
    raw = json.dumps(summary).encode()
    (d / "summary.json").write_bytes(raw)
    (d / "summary.sha256").write_text(hashlib.sha256(raw).hexdigest() + "  summary.json\n")
    shutil.copy(ROOT / "tests" / "fixtures" / "q_probe_fixture" / "requests.jsonl", d)
    return d


def fixture_section() -> str:
    """Phase Q's section as analysis/q_predictions.py prints it from the synthetic probe fixture's values (a
    scratch copy without the fixture's flag, `probe_copy`): the kit's registration, until the probe's own is
    committed."""
    if _SECTION and not _SECTION_DIR[0].is_dir():
        # its probe copy went with a module's scratch: printed again
        _SECTION.clear()
    if not _SECTION:
        _SECTION_DIR[:] = [probe_copy()]
        p = subprocess.run([TN.PY, str(ROOT / "analysis" / "q_predictions.py"), "--probe",
                            str(_SECTION_DIR[0]), "--section"],
                           capture_output=True, text=True, timeout=300, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        _SECTION.append(p.stdout)
    return _SECTION[0]


class QDKit(TN.NDKit):
    """tests.test_phase_n.NDKit with Phase Q's: a Phase Q section, the one the fixture's probe gives, at the
    registration's end; the stubs of its control and its report (bench/q_plan.py and bench/d_argv_check.py run
    as they are); a kernel log that can be made unreadable; and its pilot."""

    def __init__(self, design: str | None = None):
        super().__init__()
        repo = self.repo
        (self.bin / "python3").write_text(Q_PY_STUB.replace("@STATE@", str(self.state)))
        sudo = self.bin / "sudo"
        text = sudo.read_text()
        old = "  journalctl) cat"
        assert text.count(old) == 1
        sudo.write_text(text.replace(old, f'  journalctl) [ -e "{self.state}/klog_fail" ] && exit 1; cat'))
        sec = fixture_section()
        if design:
            a, b = design.split("x")
            sec = sec.replace("The design is 8 arms in 8 blocks", f"The design is {a} arms in {b} blocks", 1)
        f = repo / "PREREGISTRATION.md"
        f.write_text(without_q(f.read_text()) + "\n" + sec)
        (repo / "results" / "pilot" / "qload_20000101_000000").mkdir(parents=True)
        self.commit("phase q")


class TheDriverRunsQ1(unittest.TestCase):
    """bench/run_d.sh D_RUN=q1 and D_PILOT=load-q1: what it runs, and what it refuses for the run and the pilot."""

    limit = 240
    RUN = "q1"
    drive = TN.TG.TheDriverZeroesTheOffsets.drive
    restored = TN.TG.TheDriverZeroesTheOffsets.restored
    BOTH = ({}, {"D_RUN": None, "D_PILOT": "load-q1"})

    def refused(self, k, p, out, text):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(text, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        self.assertEqual(k.runs_log(), "")

    def each(self, setup, why):
        for env in self.BOTH:
            with self.subTest(why=why, env=env):
                k = QDKit()
                setup(k)
                p, out = self.drive(k, **env)
                self.refused(k, p, out, why)

    def common(self, e: dict, k: QDKit) -> None:
        server = str(k.nbin / "llama-server")
        for kv in ("BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2105,9501", "BENCH_PROMPTS=h100",
                   "BENCH_CTX=16384", "BENCH_RESUME=on", f"BENCH_REQUEST_LIMITS=all:{HANG}", "BENCH_Q_RUN=on",
                   f"BENCH_PROMPT_FILE_SHA={k.file_sha}", f"BENCH_BUILD_RECORD_SHA={k.nrec_sha}",
                   f"BENCH_ALT_SERVER_BIN={server}", f"LLAMA_SERVER_BIN={server}", f"BENCH_BIN_SUFFIX={TN.NB.SUFFIX}",
                   "BENCH_MAX_TOKENS=2048", "BENCH_STREAM=on", f"BENCH_ALT_MODEL={k.new}", f"MODEL_TARGET={k.new}",
                   f"BENCH_MODEL_SUFFIX={NP.SUFFIX4}", "BENCH_N_BUILD=on", "BENCH_THINK=on", "BENCH_PIN_SLOTS=on",
                   "BENCH_LOGPROBS=off", "BENCH_CACHE_PROMPT=off", "BENCH_LOG_VERBOSITY=4"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        for key in ("BENCH_ALT_MODEL2", "BENCH_MODEL2_SUFFIX", "BENCH_MODEL2_DROP", "BENCH_MODEL_ARCH",
                    "BENCH_MODEL2_ARCH", "BENCH_D2T_LOG", "BENCH_P_RUN", "LLAMA_TRACE"):
            self.assertNotIn(key, e)

    def test_q1_runs_the_square_and_request_retries_each_told_its_round(self):
        k = QDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        t1, t2 = (json.loads(x)["tag"] for x in (ROOT / NP.PROMPTS).read_text().splitlines()[:2])
        p, out = self.drive(k, retries={"1": f"{ARMS[5]} 5 {t1},{t2}\n{ARMS[0]} 2 {t2}\n", "2": f"{ARMS[0]} 2 {t2}\n"})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("q1_"))
        self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
        self.restored(k, p, out)
        dirs = ("sq1", f"retry_{ARMS[5]}_rep5", f"retry_{ARMS[0]}_rep2", f"retry2_{ARMS[0]}_rep2")
        for d in dirs:
            self.assertIn(f"{d} complete", k.runs_log())
            e = k.runner_env(d)
            self.common(e, k)
            self.assertEqual(e.get("BENCH_Q_DESIGN"), "8x8", d)
            self.assertNotIn("BENCH_LOAD_PILOT", e)
        sq = k.runner_env("sq1")
        self.assertEqual(tuple(sq.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_SCHEDULE_SEED",
                                                    "BENCH_Q_ROUND")),
                         (",".join(ARMS), "8", "williams", str(QPRED.SEED), "0"))
        self.assertNotIn("BENCH_ONLY_TAGS", sq)
        for d, arm, rep, tags, n in ((dirs[1], ARMS[5], "5", f"{t1},{t2}", "1"), (dirs[2], ARMS[0], "2", t2, "1"),
                                     (dirs[3], ARMS[0], "2", t2, "2")):
            e = k.runner_env(d)
            self.assertEqual(tuple(e.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_BLOCK",
                                                      "BENCH_ONLY_TAGS", "BENCH_Q_ROUND")),
                             (arm, "1", "cyclic", rep, tags, n), d)
        self.assertEqual((k.state / "qreport.log").read_text().split("\n")[:2],
                         [f"q_report analysis/q_report.py --retries 1 {out}",
                          f"q_report analysis/q_report.py --retries 2 {out}"])
        for other in ("nreport.log", "ncontrol.log", "preport.log", "pcontrol.log"):
            self.assertFalse((k.state / other).exists(), other)
        self.assertIn(f"--require {k.repo}/results/pilot/qload_20000101_000000 --commit ",
                      (k.state / "qcontrol.log").read_text())
        envtxt = (out / "env.txt").read_text()
        self.assertIn(f"run: q1  seed: {QPRED.SEED}", envtxt)
        self.assertRegex(envtxt, rf"(?m)^Phase Q plan: SEED={QPRED.SEED} ")
        self.assertIn("Phase Q design: 8x8\n", envtxt)
        self.assertIn("positive control: control passes", envtxt)
        self.assertNotIn("Qwen3.6's file", envtxt)
        self.assertIn("8 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertEqual((out / "q_blocks.txt").read_text().splitlines(),
                         [f"{i} {','.join(r)}" for i, r in enumerate(QPL.blocks("8x8"), 1)])

    def test_each_design_runs_its_arms_and_blocks(self):
        for design, arms, blocks in (("8x6", ARMS, "6"), ("6x6", FALLBACK, "6")):
            with self.subTest(design=design):
                k = QDKit(design)
                p, out = self.drive(k, retries={"1": "", "2": ""})
                self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
                sq = k.runner_env("sq1")
                self.assertEqual((sq.get("BENCH_ARMS"), sq.get("BENCH_REPEATS"), sq.get("BENCH_Q_DESIGN")),
                                 (",".join(arms), blocks, design))
                self.assertIn(f"{len(arms)} arms, 0 differences", (out / "argv_check.txt").read_text())
                self.assertEqual((out / "q_blocks.txt").read_text().splitlines(),
                                 [f"{i} {','.join(r)}" for i, r in enumerate(QPL.blocks(design), 1)])
                k = QDKit(design)
                p, out = self.drive(k, D_RUN=None, D_PILOT="load-q1")
                self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
                e = k.runner_env("q1")
                self.assertEqual(e.get("BENCH_ARMS"), ",".join(arms))
                self.assertNotIn("BENCH_Q_DESIGN", e)

    def test_the_load_pilot_runs_each_arm_twice_with_no_control(self):
        k = QDKit()
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-q1")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue(out.name.startswith("qload_"))
        self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
        self.restored(k, p, out)
        self.assertEqual(k.runs_log(), "q1 complete\n")
        e = k.runner_env("q1")
        self.assertEqual(e.get("BENCH_CRASH_GATE"), "bash bench/gpu_state.sh --expect-zeroed 2120,9751")
        for kv in (f"BENCH_ARMS={','.join(ARMS)}", f"BENCH_REPEATS={QPL.PILOT_REPEATS}", "BENCH_ORDER=cyclic",
                   "BENCH_LOAD_PILOT=on", "BENCH_Q_RUN=on", "BENCH_RESUME=on"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        for key in ("BENCH_ALT_MODEL2", "BENCH_Q_DESIGN", "BENCH_Q_ROUND", "LLAMA_TRACE", "BENCH_ONLY_TAGS"):
            self.assertNotIn(key, e)
        self.assertFalse((k.state / "qcontrol.log").exists())
        envtxt = (out / "env.txt").read_text()
        self.assertRegex(envtxt, r"(?m)^pilot: load-q1 ")
        self.assertIn(f"Phase Q pilot's prompts: {','.join(QPL.pilot())}, each arm {QPL.PILOT_REPEATS} times\n", envtxt)
        self.assertIn("kernel log: read by sudo -n journalctl -k before the run\n", envtxt)
        self.assertIn("8 arms, 0 differences", (out / "argv_check.txt").read_text())

    def test_the_pilots_argv_check_runs_with_the_pilots_setting(self):
        def no_trace(k):
            f = k.repo / "bench" / "retest_runner.py"
            old = "    if Q_RUN and LOAD_PILOT:\n        return {**ARM_ENV.get(arm_base(arm), {}), TRACE_ENV: \"1\"}\n"
            self.assertEqual(f.read_text().count(old), 1)
            f.write_text(f.read_text().replace(old, ""))
            k.commit("no trace")
        k = QDKit()
        no_trace(k)
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-q1")
        self.refused(k, p, out, "an arm's server argv is not the one Phase Q registers: ")
        self.assertIn("beyond the runner's environment, not {'LLAMA_TRACE': '1'}", p.stderr)
        k = QDKit()
        no_trace(k)
        p, out = self.drive(k, retries={"1": "", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_the_mode_names(self):
        k = QDKit()
        p, out = self.drive(k, D_PILOT="load-q1")
        self.refused(k, p, out, "D_PILOT=load-q1 is a pilot of its own; unset D_RUN")
        p, out = self.drive(k, D_RUN="q2")
        self.refused(k, p, out, "D_RUN=q2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1, j1, k1, n1, p1 or q1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-q2")
        self.refused(k, p, out, "D_PILOT=load-q2 is not 0, load, load-e1 or load-f1, nor load-g1, load-h1, load-i1, "
                                "load-m1, load-j1, load-k1, load-n1, load-p1 or load-q1")

    def test_the_seed_and_the_arms_are_q_predictions(self):
        line = f"  q1) SEED={QPRED.SEED}\n      ARMS={','.join(ARMS)}\n      REPEATS={QPRED.BLOCKS} ;;"
        self.assertEqual((ROOT / "bench" / "run_d.sh").read_text().count(line), 1)
        for new in (line.replace(f"SEED={QPRED.SEED}", "SEED=20261229"),
                    line.replace(",".join(ARMS), ",".join(ARMS[::-1])),
                    line.replace(f"REPEATS={QPRED.BLOCKS}", "REPEATS=6")):
            with self.subTest(new=new[:40]):
                k = QDKit()
                f = k.repo / "bench" / "run_d.sh"
                f.write_text(f.read_text().replace(line, new))
                k.commit("another plan")
                p, out = self.drive(k)
                self.refused(k, p, out, "q1's seed, arms and blocks here are not analysis/q_predictions.py's")

    def test_no_section_a_kernel_log_that_cannot_be_read_the_hang_the_design_and_the_argv_refuse(self):
        def no_section(k):
            f = k.repo / "PREREGISTRATION.md"
            text = f.read_text()
            f.write_text(text[:text.index("## Phase Q:")])
            k.commit("no phase q")

        def hang(k):
            f = k.repo / "PREREGISTRATION.md"
            text = f.read_text()
            head, sec = text[:text.index("## Phase Q:")], text[text.index("## Phase Q:"):]
            old = f"A request unanswered within {HANG} s while its server lives is a hang"
            self.assertEqual(sec.count(old), 1)
            f.write_text(head + sec.replace(old, old.replace(f"{HANG} s", "150 s")))
            k.commit("another hang")

        def design(k):
            f = k.repo / "PREREGISTRATION.md"
            f.write_text(f.read_text().replace("The design is 8 arms in 8 blocks", "The design is to revise", 1))
            k.commit("no design")

        def argv(k):
            f = k.repo / "PREREGISTRATION.md"
            reg = f.read_text()
            new = re.sub(r"(at depth 2 adding\s+`--spec-draft-n-max 2\s+--spec-draft-n-min) 1", r"\1 2", reg, count=1)
            self.assertNotEqual(new, reg)
            f.write_text(new)
            k.commit("another argv")
        self.each(no_section, "PREREGISTRATION.md has no `## Phase Q:` section")
        self.each(lambda k: (k.state / "klog_fail").write_text(""),
                  "the kernel log cannot be read (sudo -n journalctl -k): Phase Q classes a crash from it")
        self.each(hang, f"Phase Q's section gives the hang as 150 s, bench/q_plan.py as {HANG}")
        self.each(design, "Phase Q's section gives its design 0 times, not once")
        self.each(argv, "an arm's server argv is not the one Phase Q registers: ")

    def test_q1_needs_a_passing_control_of_this_clean_commit(self):
        k = QDKit()
        (k.state / "qcontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the load pilot's control does not let Phase Q run: the pilot stopped")
        k = QDKit()
        (k.repo / "results" / "pilot" / "qload_20000101_000000").rmdir()
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase Q load pilot: run D_PILOT=load-q1 and bench/q_control.py on it first")
        k = QDKit()
        (k.repo / "results" / "pilot" / "qload_20000102_000000").mkdir()
        (k.repo / "results" / "pilot" / "pload_20000103_000000").mkdir()
        p, out = self.drive(k, retries={"1": "", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("qload_20000102_000000", (k.state / "qcontrol.log").read_text())
        # an older pilot cannot be named over a newer one
        k = QDKit()
        (k.repo / "results" / "pilot" / "qload_20000102_000000").mkdir()
        p, out = self.drive(k, retries={"1": "", "2": ""},
                            Q_PILOT=str(k.repo / "results" / "pilot" / "qload_20000101_000000"))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("qload_20000102_000000", (k.state / "qcontrol.log").read_text())
        self.assertNotIn("qload_20000101_000000", (k.state / "qcontrol.log").read_text())

    def test_a_retry_line_that_is_not_arm_block_tags_of_q1_stops_the_run(self):
        t1 = json.loads((ROOT / NP.PROMPTS).read_text().splitlines()[0])["tag"]
        for line in (f"{ARMS[1]} 2", f"{ARMS[1]} x {t1}", f"baseline 2 {t1}", f"{ARMS[1]};touch_x 2 {t1}",
                     f"{ARMS[1]} 2 {t1};x"):
            with self.subTest(line=line):
                k = QDKit()
                p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
                self.assertEqual(p.returncode, 2, (line, p.stderr))
                self.assertIn("retries_1.txt holds a line that is not ARM BLOCK TAGS of this q1 run",
                              (out / "STOPPED.txt").read_text())
                self.assertNotIn("retry", k.runs_log())
                self.restored(k, p, out)


if __name__ == "__main__":
    unittest.main()
