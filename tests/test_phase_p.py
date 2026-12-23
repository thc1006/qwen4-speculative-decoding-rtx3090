"""Phase P's harness (bench/P_HARNESS.md): the runner's Phase P arms, request bodies, workers and
slots, the log's tasks, the crash classes, the hang and the load pilot's rows.

No GPU and no real llama-server: the runner starts tests/fake_g_server.py (its `p` behaviour) in a
copy of the repository, as tests.test_phase_n does, on Phase N's fake build and Qwen4's fake file,
on a port of the test's own. Every test that concerns the arms loops over all eight.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import tests.test_phase_n as TN

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import p_predictions as PP  # noqa: E402

ARMS = list(PP.ARMS)
MTP = [a for a in ARMS if a.startswith("spec-")]
LEVEL = {a: int(a.rsplit("-c", 1)[1]) if a.rsplit("-", 1)[1] in ("c2", "c4") else 1 for a in ARMS}
THINK0 = [a for a in ARMS if a.endswith("-think0")]
WARM_UP = TN.WARM_UP


def tearDownModule():
    TN.tearDownModule()


# the fake server's barrier (`p_hold`): the warm-ups held until all have arrived, then the first requests until
# as many as the server has slots (or as the queue holds) have, so each group is in flight at once whatever the
# scheduling; a test that asserts an overlap sets it, never a sleep
HOLD = {"warmup": WARM_UP, "order": "fifo"}
# the warm-ups alone: every kit's default. An arm-run at two or four in flight warms each slot on a worker thread
# of its own, and a fake that answered a warm-up at once could free a thread to take a second warm-up before the
# pool had started the next thread: two warm-ups on one slot, which the runner refuses (NO_WARMUP), a refusal
# no test asked for. The barrier keeps every warm-up in flight until all have arrived (the sleep it replaces,
# p_delay_s, held every request)
WARM_HOLD = {**HOLD, "first": False}


class FakeServerTimeout(TimeoutError):
    """A bounded wait of the fake server ran out (its `fake_timeout`, every thread's stack): an error, never an
    assertion's failure."""


class PKit(TN.NKit):
    """tests.test_phase_n.NKit for Phase P: Qwen4's file alone, BENCH_P_RUN=on, no resume and the fake server's
    Phase P behaviour. No request is held by a sleep: an overlap a test needs is the barrier's (HOLD) or a rule's
    event."""

    def __init__(self, conf: dict | None = None):
        super().__init__({"p": True, "max_tokens": 16, "p_hold": WARM_HOLD, **(conf or {})})

    def run(self, timeout: float = 240, wrapper: str | None = None, **env) -> subprocess.CompletedProcess:
        p = super().run(timeout=timeout, wrapper=wrapper, **env)
        f = self.state / "fake_timeout"
        if f.exists():
            text = f.read_text()
            # its first line says why; the stacks follow
            raise FakeServerTimeout(text if len(text) <= 8000 else text[:2000] + "\n...\n" + text[-6000:])
        return p

    def env(self, **env) -> dict:
        # the driver's pinning (bench/run_d.sh): the server runs as `taskset -c 0-7 SERVER ...`, whose -c is not
        # the server's, and a check that reads the argv must meet it
        return super().env(**{"BENCH_P_RUN": "on", "BENCH_RESUME": "off", "BENCH_ALT_MODEL2": None,
                              "BENCH_PIN_CPUS": "0-7", "BENCH_THREADS": "8",
                              "BENCH_MODEL2_SUFFIX": None, "BENCH_MODEL2_DROP": None, "BENCH_MODEL_ARCH": None,
                              "BENCH_MODEL2_ARCH": None, "BENCH_D2T_LOG": None, "BENCH_ARMS": ARMS[0],
                              "BENCH_REQUEST_LIMITS": f"all:{PP.HANG_S}", **env})

    def bodies_of(self, pid: int) -> list[dict]:
        """The bodies one fake server received, in the order it received them."""
        f = self.state / "bodies.jsonl"
        return [b for b in map(json.loads, f.read_text().splitlines()) if b.get("pid") == pid] if f.exists() else []


# A bounded wait of the fake server can run out because the runner did not do what the test asserts: a barrier's
# group short of its size (the runner never had those requests in flight at once: it sent them one after another,
# or never sent some), or a request held for `stop_set` that the runner never wrote (it never set its arm-run's
# stop event). That is the runner's failure, and the test says so as an assertion naming what never came. Any
# other wait that runs out (a full group never answered, a file the kit's own rule names and nothing the runner
# owes) stays FakeServerTimeout, an error.
GROUP_SHORT = re.compile(r"^fake server \d+: the (warmup|first) group: (\d+) of (\d+) arrived, \d+ answered$")
STOP_UNSET = re.compile(r"^fake server \d+: held until stop_set, which was not written$")


def runners_failure(e: FakeServerTimeout) -> str | None:
    """What the runner never did, when the wait that ran out was its to end; else None."""
    first = str(e).split("\n", 1)[0]
    m = GROUP_SHORT.match(first)
    if m and int(m.group(2)) < int(m.group(3)):
        return (f"the runner never had the {m.group(1)} group's {m.group(3)} requests in flight at once: only "
                f"{m.group(2)} arrived before the fake server's wait ran out ({first})")
    if STOP_UNSET.match(first):
        return ("the runner never set its arm-run's stop event, so the requests held for it were never answered "
                f"({first})")
    return None


def run_held(case: unittest.TestCase, k: PKit, **kw) -> subprocess.CompletedProcess:
    """k.run(**kw), a wait the runner left unended its failure (runners_failure), any other an error."""
    try:
        return k.run(**kw)
    except FakeServerTimeout as e:
        why = runners_failure(e)
        if why is None:
            raise
        case.fail(why)


_CACHE = TN.TG.Cached(lambda: PKit())


def kit() -> PKit:
    return _CACHE.kit()


def module():
    return _CACHE.value()


def user_of(b: dict) -> str:
    return next(m["content"] for m in b["messages"] if m["role"] == "user")


# ------------------------------------------------------------- argv check --
class TheArgvCheck(unittest.TestCase):
    """bench/d_argv_check.py --p1: each arm's argv is Phase N's registered one of its Qwen4 arm of the
    same speculation, at N in flight with `--parallel N -cb` and `-c 16384N`, on the build and Qwen4's file."""

    def check(self, k, *args, **env) -> subprocess.CompletedProcess:
        return subprocess.run([TN.PY, str(k.repo / "bench" / "d_argv_check.py"), *args], cwd=k.repo,
                              env=k.env(**{"BENCH_PIN_CPUS": "0-7", "BENCH_THREADS": "8", "BENCH_PORT": "18131",
                                           "BENCH_ARMS": None, **env}), capture_output=True, text=True, timeout=120)

    def test_the_registered_argv_of_each_arm(self):
        n = TN.AC.registered_n_argv(TN.NP, (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"))
        got = TN.AC.registered_p_argv(TN.NP, PP, (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"))
        self.assertEqual(sorted(got), sorted(ARMS))
        for arm in ARMS:
            with self.subTest(arm=arm):
                base = n[PP.MTP if arm in MTP else PP.BASE]
                level = LEVEL[arm]
                want = list(base)
                if level > 1:
                    i = want.index("--parallel")
                    want[want.index("-c") + 1] = str(16384 * level)
                    want[i:i + 2] = ["--parallel", str(level), "-cb"]
                self.assertEqual(got[arm], want)
                self.assertNotIn("-kvu", got[arm])
                self.assertEqual("-cb" in got[arm], level > 1)

    def test_the_eight_arms_pass_and_each_difference_is_counted(self):
        k = PKit()
        p = self.check(k, "--p1", ",".join(ARMS))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("8 arms, 0 differences", p.stdout)
        p = self.check(k, "--p1", ",".join(ARMS[:7]))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("--p1 checks Phase P's eight arms", p.stdout)
        # the runner refuses most other environments as it loads; what it accepts, the check refuses
        for env, why in (({"BENCH_P_RUN": None}, "it needs BENCH_MODEL2_SUFFIX"),
                         ({"BENCH_N_BUILD": None}, "BENCH_P_RUN=on is Phase P's, on Phase N's build"),
                         ({"BENCH_MODEL_SUFFIX": "-x"}, "--p1 checks Phase P's environment")):
            with self.subTest(env=env):
                p = self.check(k, "--p1", ",".join(ARMS), **env)
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn(why, p.stdout + p.stderr)
        p = self.check(k, "--p1", ",".join(ARMS), BENCH_THREADS="7")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("8 arms, 8 differences", p.stdout)
        for arm in ARMS:
            self.assertIn(f"{arm}: the runner would start, after its binary,", p.stdout)
        p = self.check(k, "--p1", ",".join(ARMS), BENCH_PORT="18199")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("the runner's port is 18199, the report's 18131", p.stdout)

    def test_another_file_an_argv_the_section_does_not_state_and_a_flag_the_build_does_not_list(self):
        k = PKit()
        p = self.check(k, "--p1", ",".join(ARMS), MODEL_TARGET=str(k.repo / "other.gguf"))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        for arm in ARMS:
            self.assertIn(f"{arm}: the runner would start", p.stdout)
            self.assertIn("not the build's server on Qwen4's file", p.stdout)
        f = k.repo / "PREREGISTRATION.md"
        reg = f.read_text()
        new = re.sub(r"(at depth 2 adding\s+`--spec-draft-n-max 2\s+--spec-draft-n-min) 1", r"\1 2", reg, count=1)
        self.assertNotEqual(new, reg)
        f.write_text(new)
        p = self.check(k, "--p1", ",".join(ARMS))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("8 arms, 4 differences", p.stdout)
        for arm in MTP:
            self.assertIn(f"{arm}: the runner would start, after its binary,", p.stdout)
        k = PKit()
        flags = re.search(r"^== Flags .*?\n(.*?)(?=^== |\Z)", TN.REAL_RECORD, re.M | re.S).group(1)
        self.assertEqual(len(re.findall(r"(?<=\s)-cb(?=\s)", flags)), 1)
        flags = re.sub(r"(?<=\s)-cb(?=\s)", "", flags)
        k.write_record(flags=flags)
        p = self.check(k, "--p1", ",".join(ARMS), BENCH_BUILD_RECORD_SHA=k.nrec_sha)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("8 arms, 4 differences", p.stdout)
        for arm in ARMS:
            self.assertEqual(f"{arm}: {TN.NB.BUILD}: llama-server --help does not list -cb" in p.stdout, LEVEL[arm] > 1)


# ------------------------------------------------------------------ names --
class TheNames(unittest.TestCase):
    def test_each_arm_resolves_with_its_level_thinking_and_argv(self):
        m = module()
        for arm in ARMS:
            with self.subTest(arm=arm):
                p = m.parse_arm(arm)
                n = LEVEL[arm]
                self.assertIsNotNone(p)
                self.assertEqual(p["concurrency"], n if n > 1 else None)
                self.assertEqual(p["think"], arm not in THINK0)
                self.assertEqual(m.arm_thinks(arm), arm not in THINK0)
                self.assertTrue(p["alt_model"] and p["alt_bin"] and p["streamed"])
                self.assertEqual(m.arm_concurrency(arm), n)
                self.assertEqual(m.arm_ctx(arm), str(PP.CTX * n))
                cmd = m.arm_server_cmd(arm)
                # the server's flags, after its binary: the driver's `taskset -c 0-7` comes first
                self.assertEqual(cmd[:3], ["taskset", "-c", "0-7"])
                srv = cmd[cmd.index(m.arm_server_bin(arm)) + 1:]
                i = srv.index("--parallel")
                self.assertEqual(srv[i + 1], str(n))
                self.assertEqual(srv[i + 2:i + 3] == ["-cb"], n > 1)
                self.assertEqual(srv[srv.index("-c") + 1], str(PP.CTX * n))
                self.assertFalse(set(cmd) & {"-kvu", "--kv-unified", "--kv-unified-per-slot"})
                self.assertEqual(m.arm_base(arm), "spec-mtpe-n2" if arm in MTP else "baseline")

    def test_a_name_that_does_not_read_one_way_is_refused(self):
        m = module()
        base = PP.BASE
        for bad in (base + "-c1", base + "-c04", base + "-think0-c2", base + "-c2-think0", base + "-c17",
                    "baseline-c2-u4897f07-mtp1207", base + "-think1"):
            with self.subTest(name=bad):
                self.assertIsNone(m.parse_arm(bad))
        # a name that reads but is not one Phase P runs
        self.assertIn("streams every arm: baseline-u4897f07-mtp1207-nostream-c2 would not be",
                      "\n".join(m.arm_problems([base + "-nostream-c2"])))
        self.assertIn(f"unknown arm '{base}-c1'", "\n".join(m.arm_problems([base + "-c1"])))

    def test_outside_phase_p_its_suffixes_name_no_arm(self):
        m = TN.module()
        for arm in ARMS:
            with self.subTest(arm=arm):
                if arm != PP.BASE and arm != PP.MTP:
                    self.assertIsNone(m.parse_arm(arm))
                self.assertTrue(m.arm_thinks(arm))


# -------------------------------------------------------------- refusals --
class TheRefusals(unittest.TestCase):
    def test_phase_p_needs_phase_ns_build_and_qwen4_alone(self):
        k = kit()
        k.refused(self, "BENCH_P_RUN=on is Phase P's, on Phase N's build", BENCH_N_BUILD="off")
        k.refused(self, "BENCH_P_RUN=on runs Qwen4's file alone", BENCH_ALT_MODEL2=str(k.q36),
                  BENCH_MODEL2_SUFFIX=TN.NP.SUFFIX36, BENCH_MODEL2_DROP=" ".join(TN.NP.Q4_FLAG),
                  BENCH_MODEL_ARCH="a", BENCH_MODEL2_ARCH="b")
        k.refused(self, "BENCH_P_RUN='maybe' is not on or off", BENCH_P_RUN="maybe")
        k.refused(self, "BENCH_P_PILOT_LONG is Phase P's load pilot's list", BENCH_P_PILOT_LONG=k.tags(3)[2])

    def test_each_setting_phase_p_needs(self):
        k = kit()
        cases = [({"BENCH_RESUME": "on"}, "BENCH_P_RUN=on runs without BENCH_RESUME"),
                 ({"BENCH_PIN_SLOTS": "off"}, "an arm without -c<N> runs one slot"),
                 ({"BENCH_THINK": "off"}, "BENCH_P_RUN=on sets thinking per arm"),
                 ({"BENCH_SERVER_EXTRA": TN.TG.EXTRA + " -kvu"}, "BENCH_P_RUN=on runs a cache a slot: -kvu"),
                 ({"BENCH_SERVER_EXTRA": TN.TG.EXTRA + " --kv-unified-per-slot"},
                  "--kv-unified-per-slot would unify it"),
                 ({"BENCH_LOAD_PILOT": "on"},
                  "sends each MTP arm at N in flight BENCH_P_PILOT_LONG's prompts too"),
                 ({"BENCH_LOAD_PILOT": "on", "BENCH_P_PILOT_LONG": "nosuch"},
                  "BENCH_P_PILOT_LONG names nosuch, not in the prompt file"),
                 ({"BENCH_LOAD_PILOT": "on",
                   "BENCH_P_PILOT_LONG": f"{k.tags(3)[2]},{k.tags(3)[2]}"}, "BENCH_P_PILOT_LONG names a prompt twice"),
                 # the registered hang, in the run and in its load pilot
                 ({"BENCH_REQUEST_LIMITS": None}, f"so BENCH_REQUEST_LIMITS=all:{PP.HANG_S}, not unset"),
                 ({"BENCH_REQUEST_LIMITS": "all:900"}, f"so BENCH_REQUEST_LIMITS=all:{PP.HANG_S}, not all:900"),
                 ({"BENCH_LOAD_PILOT": "on", "BENCH_REQUEST_LIMITS": None, "BENCH_P_PILOT_LONG": k.tags(3)[2]},
                  f"so BENCH_REQUEST_LIMITS=all:{PP.HANG_S}, not unset")]
        for env, why in cases:
            with self.subTest(env=env):
                m = k.load(**env)
                self.assertIn(why, "\n".join(m.arm_problems(ARMS)))
        self.assertEqual(k.load().arm_problems(ARMS), [])
        # the arms of no other phase
        m = k.load()
        self.assertIn("is not Phase N's Qwen4 arm", "\n".join(m.p_problems(["baseline-u4897f07"])))

    def test_the_other_phases_refusals_stand(self):
        # Phase N's runner still refuses no resume, its h100 runs still refuse -c<N> arms and no resume, and
        # Phase N's build without its second model is still refused outside Phase P
        n = TN.module()
        probs = "\n".join(n.arm_problems([TN.NP.arm("qwen4", 0)]))
        self.assertEqual(probs, "")
        k = TN.kit()
        m = k.load(BENCH_RESUME="off")
        self.assertIn("BENCH_PROMPTS=h100 needs BENCH_RESUME=on", "\n".join(m.arm_problems([TN.NP.arm("qwen4", 0)])))
        self.assertIn("BENCH_N_BUILD=on needs BENCH_RESUME=on", "\n".join(m.arm_problems([TN.NP.arm("qwen4", 0)])))
        m = k.load()
        self.assertIn("no -c<N> arm", "\n".join(m.h_problems(["baseline-c2-u4897f07-mtp1207"])))
        k.refused(self, "BENCH_N_BUILD=on is Phase N's: it needs BENCH_MODEL2_SUFFIX", BENCH_ALT_MODEL2=None,
                  BENCH_MODEL2_SUFFIX=None, BENCH_MODEL2_DROP=None, BENCH_MODEL_ARCH=None, BENCH_MODEL2_ARCH=None)


# ------------------------------------------------------------------ body --
class TheBody(unittest.TestCase):
    def raised(self, fn, *a, **kw):
        try:
            fn(*a, **kw)
        except Exception as e:  # noqa: BLE001 - the test asserts which
            return e
        return None

    def test_thinking_off_and_a_slot_are_phase_ps_alone(self):
        n = TN.module()
        for why, call in (("a prompt rendered with thinking off is Phase P's", lambda: n.n_pilot_facts(1, False)),
                          ("thinking off per request is Phase P's",
                           lambda: n.chat("s", "u", hardcap=False, think=False, timeout=2)),
                          ("a request's slot is Phase P's", lambda: n.chat("s", "u", hardcap=False, slot=0, timeout=2))):
            with self.subTest(why=why):
                e = self.raised(call)
                self.assertIsInstance(e, ValueError, repr(e))
                self.assertIn(why, str(e))


# ------------------------------------------------------------- the log --
LOG = """\
0.01 I srv          init: initializing, n_slots = 2, n_ctx_slot = 16384, kv_unified = 'false'
0.02 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0
0.02 I slot launch_slot_: id  1 | task 1 | processing task, is_child = 0
0.03 I slot   operator(): id  1 | task 1 | new prompt, n_ctx_slot = 16384, n_keep = 0, task.n_tokens = 30
0.03 I slot   operator(): id  0 | task 0 | new prompt, n_ctx_slot = 16384, n_keep = 0, task.n_tokens = 31
0.04 I slot create_check: id  0 | task 0 | created context checkpoint 1 of 32 (pos_min = 26, pos_max = 26, n_tokens = 27, size = 1 MiB)
0.05 I slot launch_slot_: id  0 | task 7 | processing task, is_child = 0
0.05 I slot   operator(): id  0 | task 7 | new prompt, n_ctx_slot = 16384, n_keep = 0, task.n_tokens = 100
0.05 I slot   operator(): id  0 | task 7 | cached n_tokens = 0, memory_seq_rm [0, end)
0.06 I slot launch_slot_: id  1 | task 9 | processing task, is_child = 0
0.06 I slot   operator(): id  1 | task 9 | new prompt, n_ctx_slot = 16384, n_keep = 0, task.n_tokens = 200
0.07 I slot create_check: id  1 | task 9 | created context checkpoint 2 of 32 (pos_min = 195, pos_max = 195, n_tokens = 196, size = 1 MiB)
0.08 I slot print_timing: id  0 | task 7 | draft acceptance = 0.50000 (   10 accepted /    20 generated), mean len =  1.80
0.08 I slot print_timing: id  0 | task 7 |      acc per pos = (0.700, 0.300)
0.08 I spec common_specu: Drafts may degrade: task 9 | the draft context missed prompt positions
0.09 I slot      release: id  0 | task 0 | stop processing: n_tokens = 47, truncated = 0
0.09 I slot      release: id  0 | task 7 | stop processing: n_tokens = 140, truncated = 0
"""


class TheLogsTasks(unittest.TestCase):
    def test_each_task_with_its_slot_and_lines(self):
        m = module()
        t = m.p_log_tasks(LOG)
        self.assertEqual([(x["slot"], x["task"], x["n_tokens"]) for x in t], [(0, 0, 31), (1, 1, 30), (0, 7, 100),
                                                                              (1, 9, 200)])
        self.assertEqual(t[0]["checkpoints"], [27])
        self.assertEqual(t[2]["batch_starts"], [0])
        self.assertEqual((t[2]["draft_accepted"], t[2]["draft_generated"], t[2]["acc_per_pos"]), (10, 20, [0.7, 0.3]))
        self.assertEqual(t[3]["checkpoints"], [196])
        # the line names no task: it is the instance's, never a task's
        self.assertEqual({x["degrade_lines"] for x in t}, {None})
        self.assertEqual(t[1]["checkpoints"], [])
        # finished: the tasks with a `stop processing` line
        self.assertEqual([x["released"] for x in t], [True, False, True, False])

    def test_at_one_in_flight_a_degrade_line_is_the_running_tasks(self):
        """Phase N's rule per request at one in flight: the line between a task's `processing task` line and its
        release is that task's, the warm-up's too; a line while no task runs is none's."""
        m = module()
        log = (
            "0.01 I spec common_specu: Drafts may degrade: at startup\n"
            "0.02 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0\n"
            "0.03 I spec common_specu: Drafts may degrade: the warm-up's\n"
            "0.04 I slot      release: id  0 | task 0 | stop processing: n_tokens = 40, truncated = 0\n"
            "0.05 I spec common_specu: Drafts may degrade: between tasks\n"
            "0.06 I slot launch_slot_: id  0 | task 2 | processing task, is_child = 0\n"
            "0.07 I slot      release: id  0 | task 2 | stop processing: n_tokens = 50, truncated = 0\n"
            "0.08 I slot launch_slot_: id  0 | task 4 | processing task, is_child = 0\n"
            "0.09 I spec common_specu: Drafts may degrade: one\n"
            "0.10 I spec common_specu: Drafts may degrade: two\n"
            "0.11 I slot      release: id  0 | task 4 | stop processing: n_tokens = 60, truncated = 0\n")
        t = m.p_log_tasks(log, one=True)
        self.assertEqual([(x["task"], x["degrade_lines"]) for x in t], [(0, 1), (2, 0), (4, 2)])
        self.assertEqual({x["degrade_lines"] for x in m.p_log_tasks(log)}, {None})

    def test_rows_and_failed_requests_find_their_tasks_by_slot(self):
        m = module()
        t = m.p_log_tasks(LOG)
        rows = [{"tag": "b", "slot": 1, "t_start": 2.0}, {"tag": "a", "slot": 0, "t_start": 1.0}]
        rt, ft = m.p_match_tasks(t, rows, [])
        self.assertEqual({rows[i]["tag"]: x["task"] for i, x in rt.items()}, {"a": 7, "b": 9})
        rt, ft = m.p_match_tasks(t, [rows[1]], [{"tag": "b", "slot": 1}])
        self.assertEqual((rt[0]["task"], ft[0]["task"]), (7, 9))
        rt, ft = m.p_match_tasks(t, rows, [{"tag": "c", "slot": 0}])
        self.assertEqual(ft, {})

    def test_the_slots_count_against_the_record_both_ways(self):
        m = module()
        t = m.p_log_tasks(LOG)
        rows = [{"tag": "a", "slot": 0}, {"tag": "b", "slot": 1}]
        self.assertEqual(m.p_slot_problems(t, rows, [], 2), [])
        self.assertEqual(m.p_slot_problems(t, rows[:1], [{"tag": "b", "slot": 1}], 2), [])
        self.assertIn("are not the record's", "\n".join(m.p_slot_problems(t, [rows[0], {"tag": "b", "slot": 0}], [], 2)))
        self.assertIn("are not the record's", "\n".join(m.p_slot_problems(t, rows[:1], [], 2)))
        self.assertIn("names slot 2, not one of the 2 slots", "\n".join(m.p_slot_problems(t, [{"tag": "x", "slot": 2}],
                                                                                           [], 2)))
        self.assertIn("names slot None", "\n".join(m.p_slot_problems(t, [{"tag": "x"}], [], 2)))

    def test_the_crash_class_is_the_registered_rule(self):
        m = module()
        for xids in ([], [109], [109, 109], [13], [109, 13], [31]):
            for cuda in (False, True):
                for n4 in ([], [True], [False], [True, False], [True, True], [False, False]):
                    with self.subTest(xids=xids, cuda=cuda, n4=n4):
                        for other in (False, True):
                            self.assertEqual(m.p_crash_class(xids, cuda, other, n4),
                                             PP.crash_class(xids, cuda, other, n4))
        self.assertEqual(m.p_crash_class(None, False, False, [True]), "O")
        # an HTTP error from a live server beside a lone Xid 109: O, as the report classes it
        self.assertEqual(m.p_crash_class([109], False, True, [True, True]), "O")
        # none in flight: P, as Phase I's runner classed every crash before a measured request; never a vacuous D
        self.assertEqual(m.p_crash_class([109], False, False, []), "P")
        self.assertEqual(m.p_crash_class([109], True, False, []), "O")
        self.assertEqual(m.p_crash_class([109], False, False, [True, False]), "P")
        self.assertEqual(m.p_crash_class([109], False, False, [True, True]), "D")
        self.assertEqual(m.p_crash_class([109], True, False, [True, True]), "O")


# --------------------------------------------------------------- arm-runs --
class TheArmRuns(unittest.TestCase):
    """The eight arms end to end on the fake server: thinking per arm, the queue, the workers' slots, the
    warm-up a slot, the requests in flight and the log's tasks per slot."""

    @classmethod
    def setUpClass(cls):
        cls.k = PKit({"p_hold": HOLD})
        cls.tags = cls.k.tags(6)
        # a wait the runner left unended is each test's failure, not the class's error (runners_failure)
        try:
            cls.p, cls.unended = cls.k.run(timeout=600, BENCH_ARMS=",".join(ARMS),
                                           BENCH_ONLY_TAGS=",".join(cls.tags)), None
        except FakeServerTimeout as e:
            cls.p, cls.unended = None, runners_failure(e)
            if cls.unended is None:
                raise

    def setUp(self):
        self.assertIsNone(self.unended, self.unended)

    def test_the_run_completes(self):
        self.assertEqual(self.p.returncode, 0, self.p.stdout[-1500:] + self.p.stderr[-1500:])
        self.assertTrue((self.k.out / "RUN_COMPLETE.json").exists())

    def test_each_arm_sends_its_queue_in_the_files_order_with_its_thinking_and_slots(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                n = LEVEL[arm]
                r = self.k.record(arm, 0)
                self.assertEqual((r.get("concurrency"), r.get("think"), r.get("p_run"), r.get("resume")), (n, arm not in THINK0,
                                                                                          True, False))
                self.assertEqual(r["queued"], self.tags)
                self.assertEqual(sorted(x["tag"] for x in r["rows"]), sorted(self.tags))
                self.assertEqual(r["crashed"], [])
                self.assertEqual({x["think"] for x in r["rows"]}, {arm not in THINK0})
                self.assertTrue(all(isinstance(x["slot"], int) and 0 <= x["slot"] < n for x in r["rows"]))
                if n > 1:
                    self.assertEqual({x["slot"] for x in r["rows"]}, set(range(n)))
                s = r["servers"][0]
                self.assertEqual(s["warmup"], {"ok": True, "slots": list(range(n)), "requests": n, "in_flight": n})
                self.assertEqual(r["max_client_requests_in_flight"], n)
                # the arm-run's aggregate and full-server window, each from its rows by its own definition
                self.assertEqual(r["aggregate"]["requests"], len(self.tags))
                self.assertEqual(r["aggregate"]["tokens"], sum(x["predicted_n"] for x in r["rows"]))
                self.assertEqual(r.get("full_load_window"), TN.D.full_load_window(r["rows"]))
                self.assertEqual(r["full_load_window"]["start"], min(x["t_start"] for x in r["rows"]))
                if n == 1:
                    self.assertEqual(r["full_load_window"]["interpolated"], 0)
                self.assertEqual(s["slot_problems"], [])
                self.assertEqual(s["kv_unified"], "false")
                self.assertEqual(sum(s["slot_counts"].values()), n + len(self.tags))
                # every row found its own task, and an MTP row its own draft counts
                self.assertTrue(all(x["log_task"] is not None for x in r["rows"]))
                self.assertTrue(all((x["log_draft_generated"] is not None) == (arm in MTP) for x in r["rows"]))
                if n == 1 and arm in MTP:
                    self.assertTrue(all(x.get("log_drafted") is not None for x in r["rows"]))
                bodies = self.k.bodies_of(s["server_pid"])
                self.assertEqual([user_of(b) for b in bodies[:n]], [WARM_UP] * n)
                self.assertEqual(sorted(b.get("id_slot", -1) for b in bodies[:n]), list(range(n)))
                self.assertEqual(sorted(user_of(b) for b in bodies[n:]), sorted(self.k.user(t) for t in self.tags))
                # one queue in the file's order: at one in flight exactly that order, at N the first N together
                sent = [user_of(b) for b in bodies[n:]]
                want = [self.k.user(t) for t in self.tags]
                if n == 1:
                    self.assertEqual(sent, want)
                else:
                    self.assertEqual(set(sent[:n]), set(want[:n]))
                    self.assertEqual(set(sent[-1:]) <= set(want[-n:]), True)
                for b in bodies:
                    self.assertEqual(b.get("chat_template_kwargs"),
                                     {"enable_thinking": False} if arm in THINK0 else None)
                    self.assertTrue(b["stream"])
                    self.assertIn(b.get("id_slot"), range(n))
                by_user = {user_of(b): b.get("id_slot") for b in bodies[n:]}
                self.assertEqual({x["tag"]: x["slot"] for x in r["rows"]},
                                 {t: by_user[self.k.user(t)] for t in self.tags})
                # a thinking-off response carries no reasoning, a thinking-on one does
                self.assertEqual({x["n_reasoning_chars"] > 0 for x in r["rows"]}, {arm not in THINK0})


    def test_the_validator_passes_the_run_and_refuses_each_fault(self):
        m = self.k.load(BENCH_ARMS=",".join(ARMS), BENCH_ONLY_TAGS=",".join(self.tags))
        clean = [self.k.record(a, 0) for a in ARMS]
        self.assertEqual(m.validate_p_run(self.k.out, ARMS, 1, clean), [])
        t0, c2, c4 = ARMS.index(THINK0[0]), ARMS.index(PP.BASE + "-c2"), ARMS.index(PP.MTP + "-c4")

        def flip_think(rs):
            rs[t0]["rows"][1]["think"] = True

        def kv(rs):
            rs[c2]["servers"][0]["kv_unified"] = "true"

        def slots(rs):
            rs[c4]["servers"][0]["slot_problems"] = ["slot 3 logged 2 tasks"]

        def warm(rs):
            rs[c2]["servers"][0]["warmup"]["slots"] = [0, 0]

        def warm_serial(rs):
            rs[c4]["servers"][0]["warmup"]["in_flight"] = 1

        def crashed(rs):
            rs[c4]["crashed"] = [{"phase": "request", "class": "D"}]

        def in_flight(rs):
            rs[c4]["max_client_requests_in_flight"] = 3

        def row(rs):
            rs[c2]["rows"].pop()

        def ctx(rs):
            rs[c2]["servers"][0]["server_log_facts"]["n_slots"] = 1

        cases = [(flip_think, f"arm-run {THINK0[0]} rep0 prompt {clean[t0]['rows'][1]['tag']}: sent with thinking on"),
                 (kv, f"arm-run {ARMS[c2]} rep0: its log shows kv_unified 'true', not 'false'"),
                 (slots, f"arm-run {ARMS[c4]} rep0: slot 3 logged 2 tasks"),
                 (warm, f"arm-run {ARMS[c2]} rep0: its warm-ups went to slots [0, 0], not one to each of the 2"),
                 (warm_serial, f"arm-run {ARMS[c4]} rep0: at most 1 of its 4 warm-ups were in flight at once"),
                 (crashed, f"arm-run {ARMS[c4]} rep0 crashed (request, class D)"),
                 (in_flight, f"arm-run {ARMS[c4]} rep0: at most 3 client requests were in flight, not 4"),
                 (row, f"arm-run {ARMS[c2]} rep0: its rows are"),
                 (ctx, f"arm-run {ARMS[c2]} rep0: its server log shows n_slots 1")]
        for fault, why in cases:
            with self.subTest(fault=fault.__name__):
                rs = json.loads(json.dumps(clean))
                fault(rs)
                self.assertIn(why, "\n".join(m.validate_p_run(self.k.out, ARMS, 1, rs)))


class TheLogAgainstTheRecord(unittest.TestCase):
    """A server whose log does not match what the client sent: the run is refused."""

    def test_a_unified_cache_in_the_log_is_refused(self):
        k = PKit({"p_kv_unified": "true"})
        p = k.run(timeout=300, BENCH_ARMS=PP.BASE + "-c2", BENCH_ONLY_TAGS=",".join(k.tags(3)))
        self.assertEqual(p.returncode, 1, p.stdout[-800:] + p.stderr[-800:])
        self.assertEqual(k.record(PP.BASE + "-c2", 0)["servers"][0]["kv_unified"], "true")
        self.assertIn(f"arm-run {PP.BASE}-c2 rep0: its log shows kv_unified 'true', not 'false'", p.stdout)

    def test_a_server_that_puts_requests_on_other_slots_is_refused(self):
        for arm in (PP.BASE + "-c2", PP.MTP + "-c4"):
            with self.subTest(arm=arm):
                k = PKit({"p_slot_ignore": True})
                p = k.run(timeout=300, BENCH_ARMS=arm, BENCH_ONLY_TAGS=",".join(k.tags(5)))
                self.assertEqual(p.returncode, 1, p.stdout[-800:] + p.stderr[-800:])
                n = LEVEL[arm]
                s = k.record(arm, 0)["servers"][0]
                self.assertEqual(s["slot_counts"], {"0": n + 5})
                self.assertIn(f"arm-run {arm} rep0: the log's tasks per slot {{0: {n + 5}}} are not the record's",
                              p.stdout)


class TheDegradeLines(unittest.TestCase):
    """A `Drafts may degrade` line: at one in flight the row of the request it falls in, a warm-up's counting for
    no row; at two and four in flight no row's, the instance's count alone."""

    def test_by_level(self):
        for arm in (PP.MTP, PP.MTP + "-c2"):
            with self.subTest(arm=arm):
                k = PKit({"p_hold": HOLD})
                tags = k.tags(4)
                k.set_conf(rules=[k.rule(tags[1], "degrade"), {"match": WARM_UP, "times": 1, "do": "degrade"}])
                p = run_held(self, k, timeout=300, BENCH_ARMS=arm, BENCH_ONLY_TAGS=",".join(tags))
                self.assertEqual(p.returncode, 0, p.stdout[-800:] + p.stderr[-800:])
                r = k.record(arm, 0)
                man = json.loads((k.out / "manifest.json").read_text())
                self.assertEqual({x: man.get(x, "absent") for x in ("request_limits", "only_tags", "pilot_set",
                                                                    "request_timeout_s")},
                                 {"request_limits": {"all": PP.HANG_S}, "only_tags": tags, "pilot_set": None,
                                  "request_timeout_s": None})
                self.assertEqual(r["servers"][0]["degrade_lines"], 2)
                got = {x["tag"]: x["degrade_lines"] for x in r["rows"]}
                if LEVEL[arm] == 1:
                    self.assertEqual(got, {t: int(t == tags[1]) for t in tags})
                else:
                    self.assertEqual(got, {t: None for t in tags})


class TheCrashes(unittest.TestCase):
    """A crash at any level: one event for the server instance; in flight, every task the log shows launched
    and not finished, a warm-up's included, read for its n - 4 line; the class as registered, the exposure and
    the arm-run left to be run again whole."""

    # the requests that share the server with tags[2] when it crashes, held in flight so that every worker has
    # one there whatever the host's load: at two in flight the other worker's first, at four the other three
    HOLD = {1: [], 2: [1], 4: [0, 1, 3]}

    @staticmethod
    def before(n: int, quiet: int = 0) -> int:
        """The requests the server takes before tags[2] when the others' first ones are held: the N warm-ups and
        tags[0] and tags[1] (at four in flight tags[3] too), less those held unlogged (`quiet`)."""
        return n + (3 if n == 4 else 2) - quiet

    def crash(self, arm: str, *more, **rule) -> tuple:
        k = PKit()
        tags = k.tags(6)
        n = LEVEL[arm]
        # the crash waits until the server has received the N warm-ups and N requests, so none is sent after it,
        # and until every other one has logged its lines; the others are held until the server dies
        quiet = sum(do == "quiet" for _, do in more)
        k.set_conf(rules=[k.rule(tags[2], "crash", wait_received=2 * n, wait_logged=self.before(n, quiet), **rule),
                          *[k.rule(tags[i], do) for i, do in more],
                          *[k.rule(tags[i], "hold") for i in self.HOLD[n]]])
        p = k.run(timeout=300, BENCH_ARMS=arm, BENCH_ONLY_TAGS=",".join(tags))
        return k, tags, p, k.record(arm, 0)

    def one(self, r: dict) -> dict:
        self.assertEqual(len(r["crashed"]), 1, r["crashed"])
        return r["crashed"][0]

    def test_every_arm_a_crash_with_the_cuda_line_is_class_o(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                k, tags, p, r = self.crash(arm, xid=[109], n4=True)
                self.assertEqual(p.returncode, 1, p.stdout[-800:] + p.stderr[-800:])
                self.assertIn(f"arm-run {arm} rep0 crashed (request, class O)",
                              (k.out / "RUN_FAILED.json").read_text())
                c = self.one(r)
                self.assertEqual((c["class"], c["cuda_error_line"], c["xid_codes"], c["kernel_log_read"]),
                                 ("O", True, [109], True))
                self.assertTrue(any(x.endswith("CUDA error: unspecified launch failure") for x in c["cuda_error_lines"]))
                n = LEVEL[arm]
                client = c["client_in_flight"]
                self.assertEqual(len(client), n)
                self.assertEqual({x["slot"] for x in client}, set(range(n)))
                # the requests in flight are the crashing one and the ones held, as the helper set them
                self.assertEqual({x["tag"] for x in client}, {tags[2]} | {tags[i] for i in self.HOLD[n]})
                # the arm-run is run again whole, recorded once and not as each of its prompts
                self.assertEqual((r["left_for_retry"], r["run_again_whole"]), ([], True))
                failed_run = json.loads((k.out / "RUN_FAILED.json").read_text())["problems"]
                self.assertEqual([x for x in failed_run if f"arm-run {arm} rep0" in x and "left for retry" in x], [])
                self.assertEqual(sum(f"arm-run {arm} rep0 crashed" in x for x in failed_run), 1)
                # a request sent and never logged is named, for the report to add its prompt tokens
                self.assertEqual(sorted(c["sent_unlogged"]), sorted(x["tag"] for x in client if x["task"] is None))
                # in flight is the log's: tasks launched and not finished, each a request the client sent; a
                # request the client sent that the log does not show is not in flight
                fl = c["in_flight"]
                self.assertIn(tags[2], [x["tag"] for x in fl])
                self.assertTrue(all(x["task"] is not None and x["tag"] in {y["tag"] for y in client} for x in fl))
                self.assertEqual({x["tag"] for x in fl}, {x["tag"] for x in client if x["task"] is not None})
                # no request was sent after the crash
                self.assertEqual(c["requests_sent"], len(r["rows"]) + n)
                self.assertEqual(sorted(r["unsent"]), sorted(set(tags) - {x["tag"] for x in r["rows"]}
                                                             - {x["tag"] for x in client}))
                self.assertEqual(c["requests_logged"], len(r["rows"]) + len(fl))
                # a task launched whose prompt's size the log does not show yet adds nothing (and has no
                # `n - 4` line)
                self.assertTrue(all(x["n4_checkpoint"] is False for x in fl if x["log_n_tokens"] is None))
                self.assertEqual(c["exposure_prompt_tokens"],
                                 sum(x["log_n_tokens"] for x in r["rows"]) + sum(x["log_n_tokens"] or 0 for x in fl))

    def test_at_two_and_four_in_flight_the_classes_p_and_d(self):
        for arm in [a for a in ARMS if LEVEL[a] > 1]:
            with self.subTest(arm=arm, cls="D"):
                k, tags, p, r = self.crash(arm, xid=[109], n4=True, cuda=False)
                c = self.one(r)
                self.assertEqual([x["n4_checkpoint"] for x in c["in_flight"]], [True] * LEVEL[arm])
                self.assertEqual((c["class"], c["cuda_error_line"], c["cuda_error_lines"]), ("D", False, []))
            with self.subTest(arm=arm, cls="P"):
                k, tags, p, r = self.crash(arm, xid=[109], n4=False, cuda=False)
                c = self.one(r)
                self.assertEqual(len(c["in_flight"]), LEVEL[arm])
                hit = next(x for x in c["in_flight"] if x["tag"] == tags[2])
                self.assertFalse(hit["n4_checkpoint"])
                self.assertEqual(c["class"], "P")
            with self.subTest(arm=arm, cls="O"):
                k, tags, p, r = self.crash(arm, xid=[109, 13], n4=True, cuda=False)
                self.assertEqual(self.one(r)["class"], "O")

    def test_a_request_the_log_does_not_show_is_not_in_flight(self):
        # at four in flight one request is sent and not yet taken when another's server hangs after n - 4: the
        # crash is D, not P by the request the server never began
        for arm in (PP.BASE + "-c4", PP.MTP + "-c4"):
            with self.subTest(arm=arm):
                k, tags, p, r = self.crash(arm, (3, "quiet"), xid=[109], n4=True, cuda=False)
                c = self.one(r)
                self.assertEqual(sorted(x["tag"] for x in c["in_flight"]), sorted(tags[:3]))
                self.assertEqual(next(x["task"] for x in c["client_in_flight"] if x["tag"] == tags[3]), None)
                self.assertEqual(c["class"], "D")
                # named, for the report to add its prompt tokens from another arm-run
                self.assertEqual(c["sent_unlogged"], [tags[3]])

    def test_an_answered_request_with_no_task_matched_is_not_unlogged(self):
        # the log names every task slot 0, so the second slot's answered rows match no task: they were answered,
        # and the log shows them, so they are not sent-and-unlogged
        arm = PP.BASE + "-c2"
        k = PKit({"p_hold": HOLD, "p_slot_ignore": True})
        tags = k.tags(6)
        # the barrier answers both first requests, one a slot; the crash waits for the other worker's next request
        # (two warm-ups, tags[0] and tags[1], the crashing one and the next): the second slot's row is answered
        k.set_conf(rules=[k.rule(tags[2], "crash", xid=[109], n4=True, cuda=False, wait_received=6)])
        run_held(self, k, timeout=300, BENCH_ARMS=arm, BENCH_ONLY_TAGS=",".join(tags))
        r = k.record(arm, 0)
        c = self.one(r)
        answered = {x["tag"] for x in r["rows"]}
        self.assertTrue(answered)
        self.assertTrue(any(x.get("log_n_tokens") is None for x in r["rows"]), r["rows"])
        self.assertEqual(sorted(c["sent_unlogged"]),
                         sorted(x["tag"] for x in c["client_in_flight"] if x["task"] is None))
        self.assertFalse(answered & set(c["sent_unlogged"]))

    def test_warm_up_requests_are_in_flight(self):
        for arm in (PP.BASE + "-c2", PP.MTP + "-c4"):
            for n4, cls in ((True, "D"), (False, "P")):
                with self.subTest(arm=arm, cls=cls):
                    k = PKit()
                    n = LEVEL[arm]
                    # the first warm-up to arrive crashes once the others have logged their lines; they are held
                    # until the server dies
                    k.set_conf(rules=[{"match": WARM_UP, "times": 1, "do": "crash", "xid": [109], "n4": n4,
                                       "cuda": False, "wait_received": n, "wait_logged": n - 1},
                                      {"match": WARM_UP, "times": n - 1, "do": "hold"}])
                    p = k.run(timeout=300, BENCH_ARMS=arm, BENCH_ONLY_TAGS=",".join(k.tags(3)))
                    self.assertEqual(p.returncode, 1, p.stdout[-800:] + p.stderr[-800:])
                    c = self.one(k.record(arm, 0))
                    self.assertEqual(c["phase"], "warmup")
                    self.assertEqual([x["tag"] for x in c["in_flight"]], ["__warmup__"] * LEVEL[arm])
                    self.assertEqual(sorted(x["slot"] for x in c["in_flight"]), list(range(LEVEL[arm])))
                    self.assertEqual(c["class"], cls)
                    # a warm-up's prompt tokens add nothing to the exposure, as in Phase I, though the log shows them
                    self.assertTrue(all(x["log_n_tokens"] for x in c["in_flight"]), c["in_flight"])
                    self.assertEqual((c["requests_sent"], c["requests_logged"], c["exposure_prompt_tokens"]), (0, 0, 0))

    def test_a_crash_with_no_request_in_flight_is_p_as_phase_i_classed_it(self):
        for arm in (PP.BASE, PP.MTP + "-c4"):
            for cuda, cls in ((False, "P"), (True, "O")):
                with self.subTest(arm=arm, cuda=cuda):
                    k = PKit({"p_startup_crash": {"xid": [109], "cuda": cuda}})
                    p = k.run(timeout=300, BENCH_ARMS=arm, BENCH_ONLY_TAGS=",".join(k.tags(3)))
                    self.assertEqual(p.returncode, 1, p.stdout[-800:] + p.stderr[-800:])
                    c = self.one(k.record(arm, 0))
                    self.assertEqual((c["phase"], c["in_flight"], c["xid_codes"]), ("startup", [], [109]))
                    self.assertEqual(c["class"], cls)

    def test_a_kernel_log_that_cannot_be_read(self):
        # before the run: refused, no server started
        k = PKit()
        p = k.run(timeout=120, BENCH_ARMS=PP.BASE, BENCH_ONLY_TAGS=",".join(k.tags(2)), BENCH_KERNEL_LOG_CMD="false")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("BENCH_P_RUN=on needs a kernel log it can read, to class a crash: 'false' failed (exit 1",
                      p.stderr)
        self.assertEqual(k.servers_started(), 0)
        # at a crash: O, whatever the n - 4 lines, and the record says the kernel log was not read
        for arm in (PP.BASE + "-c2", PP.MTP + "-c4"):
            with self.subTest(arm=arm):
                k = PKit()
                tags = k.tags(6)
                n = LEVEL[arm]
                k.set_conf(rules=[k.rule(tags[2], "crash", xid=[109], n4=True, cuda=False, klog_off=True,
                                         wait_received=2 * n, wait_logged=self.before(n)),
                                  *[k.rule(tags[i], "hold") for i in self.HOLD[n]]])
                cmd = f"sh -c 'test ! -e {k.state / 'klog_off'} && cat {k.state / 'xid.log'}'"
                p = k.run(timeout=300, BENCH_ARMS=arm, BENCH_ONLY_TAGS=",".join(tags), BENCH_KERNEL_LOG_CMD=cmd,
                          BENCH_XID_WAIT_S="1")
                c = self.one(k.record(arm, 0))
                self.assertEqual([x["n4_checkpoint"] for x in c["in_flight"]], [True] * LEVEL[arm])
                self.assertEqual((c["kernel_log_read"], c["xid_codes"], c["class"]), (False, None, "O"))

    def test_an_error_from_a_live_server_ends_the_arm_run_and_nothing_more_is_sent(self):
        for arm in (PP.BASE, PP.BASE + "-c2", PP.MTP + "-c4"):
            with self.subTest(arm=arm):
                k = PKit()
                tags = k.tags(8)
                # the error once every worker has sent its first request; those others answered only once the
                # runner's stop event is set (the wrapper writes `stop_set`), so none can send another first; within
        # 30 s, well under the runner's own request limit, so a runner that never sets it meets the fake's wait
        # first, its failure (run_held)
                k.set_conf(rules=[k.rule(tags[1], "status_500", wait_received=2 * LEVEL[arm]),
                                  *[k.rule(t, "hold", until_file="stop_set", limit_s=30) for t in tags[:LEVEL[arm]]
                                    if t != tags[1] and LEVEL[arm] > 1]])
                p = run_held(self, k, timeout=300, wrapper=stop_noted(k), BENCH_ARMS=arm,
                             BENCH_ONLY_TAGS=",".join(tags))
                self.assertEqual(p.returncode, 1, p.stdout[-800:] + p.stderr[-800:])
                # the others were stopped before the runner waited up to STREAM_EXIT_WAIT_S to tell whether the
                # server died: an order read when it asks, not a race against the held requests' answers
                self.assertEqual((k.state / "gone_asked").read_text().split(), ["stop_set"],
                                 "the runner asked whether the server died before it set its stop event")
                r = k.record(arm, 0)
                c = self.one(r)
                self.assertEqual((c["class"], c["xid_codes"]), ("O", []))
                self.assertEqual([(x["tag"], x["server_alive"]) for x in c["client_in_flight"]], [(tags[1], True)])
                self.assertIn("HTTP 500", c["client_in_flight"][0]["error"])
                # the workers in flight finish their requests and send no other
                # (at one in flight the first request is answered before the second is sent)
                n = max(LEVEL[arm], 2)
                self.assertEqual(sorted(x["tag"] for x in r["rows"]), sorted(set(tags[:n]) - {tags[1]}))
                self.assertEqual(r["unsent"], tags[n:])
                self.assertEqual(c["requests_sent"], n)

    def test_an_error_from_a_live_server_beside_a_lone_xid_109_is_o(self):
        # one of Phase I's other O faults: the runner's class is the report's
        import p_report as PR
        for arm in (PP.BASE + "-c2", PP.MTP + "-c4"):
            with self.subTest(arm=arm):
                k = PKit()
                tags = k.tags(6)
                k.set_conf(rules=[k.rule(tags[1], "status_500", xid=[109])])
                p = k.run(timeout=300, BENCH_ARMS=arm, BENCH_ONLY_TAGS=",".join(tags))
                self.assertEqual(p.returncode, 1, p.stdout[-800:] + p.stderr[-800:])
                c = self.one(k.record(arm, 0))
                self.assertEqual((c["class"], c["xid_codes"], c["kernel_log_read"]), ("O", [109], True))
                self.assertEqual(c["class"], PR.counted_class(c))


# the runner with the registered hang at 3 s, so a test need not wait the section's limit: the runner reads it
# from the kit copy's own analysis/p_predictions.py (@ANALYSIS@), imported here first
SHORT_HANG = ("import sys\nsys.argv = ['@RUNNER@']\n"
              "sys.path.insert(0, '@ANALYSIS@')\nimport p_predictions\np_predictions.HANG_S = 3\n"
              "exec(compile(open('@RUNNER@').read(), '@RUNNER@', 'exec'), "
              "{'__name__': '__main__', '__file__': '@RUNNER@'})\n")
# a load pilot's queue: its first two prompts, and the further ones in an MTP arm at two and four in flight
PILOT_HOLD = {**HOLD, "queue": {"base2": 2, "base4": 2}}


def stop_noted(k: PKit, wrapper: str | None = None) -> str:
    """A wrapper (`wrapper`, else the runner as it is) in which a Phase P arm-run's stop event, once set, writes
    `stop_set` in the fake server's state directory: the event a held request waits for."""
    src = wrapper or ("import sys\nsys.argv = ['@RUNNER@']\nsrc = open('@RUNNER@').read()\n"
                      "exec(compile(src, '@RUNNER@', 'exec'), {'__name__': '__main__', '__file__': '@RUNNER@'})\n")
    i = src.rindex("exec(compile(")
    # and, each time the runner asks whether a server died after a broken stream (stream_server_gone), appends
    # to `gone_asked` whether the arm-run's stop event was set by then: `stop_set` or `unset`
    asked = (f"    open({str(k.state / 'gone_asked')!r}, 'a').write(('stop_set' if _Stop.last is not None and "
             "_Stop.last.is_set() else 'unset') + '\\n')\n")
    note = ("import threading as _t\n"
            "class _Stop(_t.Event):\n"
            "    last = None\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        _Stop.last = self\n"
            "    def set(self):\n"
            "        super().set()\n"
            f"        open({str(k.state / 'stop_set')!r}, 'w').close()\n"
            "_old = '    stop = threading.Event()\\n'\n"
            "assert src.count(_old) == 1\n"
            "src = src.replace(_old, '    stop = _Stop()\\n')\n"
            "_gone = 'def stream_server_gone(proc: subprocess.Popen) -> bool:\\n'\n"
            "assert src.count(_gone) == 1\n"
            f"src = src.replace(_gone, _gone + {asked!r})\n")
    out = src[:i] + note + src[i:]
    assert out.count("'__file__': '@RUNNER@'}") == 1
    return out.replace("'__file__': '@RUNNER@'}", "'__file__': '@RUNNER@', '_Stop': _Stop}")


# a worker's exception outside its request's own handling, on the first prompt's answer
RAISES = ("import sys\nsys.argv = ['@RUNNER@']\nsrc = open('@RUNNER@').read()\n"
          "old = '                    r.update(tag=tag, slot=slot, think=think, concurrency=n'\n"
          "assert src.count(old) == 1\n"
          "new = '                    if tag == \"@TAG@\":\\n                        raise RuntimeError(\"boom\")\\n' + old\n"
          "exec(compile(src.replace(old, new), '@RUNNER@', 'exec'), {'__name__': '__main__', '__file__': '@RUNNER@'})\n")


class TheHang(unittest.TestCase):
    def test_a_request_unanswered_within_its_limit_on_a_live_server_stops_the_run(self):
        for arm in [a for a in ARMS if LEVEL[a] > 1] + [ARMS[0]]:
            with self.subTest(arm=arm):
                k = PKit()
                tags = k.tags(4)
                k.set_conf(rules=[k.rule(tags[1], "hang")])
                p = k.run(timeout=300, wrapper=SHORT_HANG.replace("@ANALYSIS@", str(k.repo / "analysis")), BENCH_ARMS=arm, BENCH_ONLY_TAGS=",".join(tags),
                          BENCH_REQUEST_LIMITS="all:3")
                self.assertEqual(p.returncode, 4, p.stdout[-800:] + p.stderr[-800:])
                h = json.loads((k.out / "HANG.json").read_text())
                self.assertEqual((h["arm"], h["tag"], h["limit_s"]), (arm, tags[1], 3))
                r = k.record(arm, 0)
                self.assertEqual(r["hang"]["tag"], tags[1])
                # the hung request holds its slot's task: read with the failed requests, the slots match the log
                self.assertEqual(r["servers"][0]["slot_problems"], [])

    def test_the_registered_limit_is_required(self):
        k = PKit()
        p = k.run(timeout=120, BENCH_ONLY_TAGS=",".join(k.tags(2)), BENCH_REQUEST_LIMITS="all:3")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(f"so BENCH_REQUEST_LIMITS=all:{PP.HANG_S}, not all:3", p.stdout + p.stderr)


class TheWorkers(unittest.TestCase):
    def test_an_exception_outside_a_requests_handling_stops_the_others_first(self):
        arm = PP.BASE + "-c2"
        # the server serves on for a while after the runner's SIGTERM, so a worker that was not stopped would send
        # again whichever future the runner waits on first
        # and notes, at the SIGTERM, whether the stop event had been set (`stop_set`) by then
        k = PKit({"term_delay_s": 4, "term_note": ["stop_set"]})
        tags = k.tags(6)
        # the other worker's request is in flight when the first answer raises: the first is answered once the
        # server has both (two warm-ups and two requests), the other once the runner's stop event is set; a
        # runner that never sets it leaves that request held, its failure (run_held), within 30 s
        k.set_conf(rules=[k.rule(tags[0], "after", wait_received=4),
                          k.rule(tags[1], "hold", until_file="stop_set", limit_s=30)])
        p = run_held(self, k, timeout=300, wrapper=stop_noted(k, RAISES.replace("@TAG@", tags[0])), BENCH_ARMS=arm,
                     BENCH_ONLY_TAGS=",".join(tags))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("RuntimeError: boom", p.stderr)
        # the worker that raised set the stop event before the exception reached the runner, which then stopped
        # the server: an order, whichever worker's future the runner waits on first
        notes = [json.loads(f.read_text()) for f in sorted(k.state.glob("sigterm_*.json"))]
        self.assertEqual(notes, [{"stop_set": True}], "the runner stopped the server before its stop event was set")
        sent = [b for b in map(json.loads, (k.state / "bodies.jsonl").read_text().splitlines())
                if WARM_UP not in json.dumps(b)]
        self.assertEqual(len(sent), 2, [b["messages"][-1]["content"][:30] for b in sent])
        # the server slow to stop was stopped by the runner, not left for the kit to kill
        self.assertEqual(k.alive_fakes(), [])
        # and stopped by the runner's SIGTERM: a server it left running would not outlive it either, since it dies
        # with the runner (bench/pdeath_exec.py), but by SIGKILL, with no SIGTERM recorded
        servers = [int(f.stem.split("_")[1]) for f in k.state.glob("argv_*.json")]
        self.assertTrue(servers)
        self.assertEqual(sorted(int(f.name.split("_")[1]) for f in k.state.glob("term_*")), sorted(servers))


# every slot but the first sends each request LATE_S late: what a slow thread, a busy host or a scheduler's choice
# could do to the overlaps the tests above rest on (the sleep is the adversary's, not the overlap's)
LATE_S = 2
LATE = ("import sys\nsys.argv = ['@RUNNER@']\nsrc = open('@RUNNER@').read()\n"
        # each request, before chat_stream takes its send time, and each warm-up, before warm() takes its own
        "for old, pad in (('    t0 = time.perf_counter()\\n    deadline = t0 + timeout\\n', '    '),\n"
        "                 ('                t0 = time.perf_counter()\\n                try:\\n', '                ')):\n"
        "    assert src.count(old) == 1\n"
        f"    src = src.replace(old, pad + 'time.sleep({LATE_S} if getattr(P_LOCAL, \"slot\", 0) else 0)\\n' + old)\n"
        "exec(compile(src, '@RUNNER@', 'exec'), {'__name__': '__main__', '__file__': '@RUNNER@'})\n")
# the same lateness for each measured request alone
LATE_REQ = ("import sys\nsys.argv = ['@RUNNER@']\nsrc = open('@RUNNER@').read()\n"
            "old = '    t0 = time.perf_counter()\\n    deadline = t0 + timeout\\n'\n"
            "assert src.count(old) == 1\n"
            f"src = src.replace(old, '    time.sleep({LATE_S} if getattr(P_LOCAL, \"slot\", 0) else 0)\\n' + old)\n"
            "exec(compile(src, '@RUNNER@', 'exec'), {'__name__': '__main__', '__file__': '@RUNNER@'})\n")
# the same lateness for each warm-up alone
LATE_WARM = ("import sys\nsys.argv = ['@RUNNER@']\nsrc = open('@RUNNER@').read()\n"
             "old = '                t0 = time.perf_counter()\\n                try:\\n'\n"
             "assert src.count(old) == 1\n"
             f"src = src.replace(old, '                time.sleep({LATE_S} if getattr(P_LOCAL, \"slot\", 0) else 0)\\n' "
             "+ old)\n"
             "exec(compile(src, '@RUNNER@', 'exec'), {'__name__': '__main__', '__file__': '@RUNNER@'})\n")


class TheFakeServersWaits(unittest.TestCase):
    def test_a_wait_that_runs_out_is_an_error_with_every_threads_stack(self):
        # a held request whose event never comes: the fake server writes its threads' stacks and exits, and the kit
        # raises FakeServerTimeout, a TimeoutError, which unittest reads as an error and never as a failure
        self.assertTrue(issubclass(FakeServerTimeout, TimeoutError))
        self.assertFalse(issubclass(FakeServerTimeout, AssertionError))
        k = PKit()
        tags = k.tags(2)
        k.set_conf(rules=[k.rule(tags[0], "hold", until_file="never_written", limit_s=1)])
        with self.assertRaises(FakeServerTimeout) as e:
            k.run(timeout=300, BENCH_ARMS=PP.BASE, BENCH_ONLY_TAGS=",".join(tags))
        self.assertIn("held until never_written, which was not written", str(e.exception))
        self.assertIn("Thread 0x", str(e.exception))
        # a file no runner owes: an error still, through run_held as through run
        self.assertIsNone(runners_failure(e.exception))

    def test_only_a_wait_the_runner_left_unended_is_its_failure(self):
        # read from the first line the fake server writes: a group short of its size, or a request held for the
        # stop event the runner never set, is the runner's; a full group never answered is the fake's, an error
        stack = "\nThread 0x0001 (most recent call first):\n"
        cases = {"fake server 7: the warmup group: 1 of 2 arrived, 0 answered": "warmup group's 2 requests",
                 "fake server 7: the first group: 2 of 4 arrived, 0 answered": "first group's 4 requests",
                 "fake server 7: held until stop_set, which was not written": "never set its arm-run's stop event",
                 "fake server 7: the warmup group: 2 of 2 arrived, 0 answered": None,
                 "fake server 7: the first group: 4 of 4 arrived, 3 answered": None,
                 "fake server 7: held until never_written, which was not written": None,
                 "fake server 7: held until the server died, which it did not": None,
                 "fake server 7: received 3 of the 4 waited for": None}
        for first, want in cases.items():
            with self.subTest(first=first):
                got = runners_failure(FakeServerTimeout(first + stack))
                if want is None:
                    self.assertIsNone(got)
                else:
                    self.assertIn(want, got)
                    self.assertIn(first, got)


class TheOverlapIsAnEvent(unittest.TestCase):
    """The fake server's barrier, not a sleep, puts each arm-run's warm-ups and its first requests in flight
    together: with every slot but the first sending late, both release orders still give N in flight and every slot
    a request, at two and four in flight; without the barrier the same lateness breaks the overlap, so the check
    reads it (its known negative). At two in flight the two orders are every order; at four, the first-in and the
    last-in first of the 24."""

    ARMS = (PP.BASE + "-c2", PP.MTP + "-c4")

    def overlaps(self, k: PKit) -> dict:
        out = {}
        for arm in self.ARMS:
            r = k.record(arm, 0)
            out[arm] = (r["servers"][0]["warmup"]["in_flight"], r["max_client_requests_in_flight"],
                        sorted({x["slot"] for x in r["rows"]}))
        return out

    def test_both_release_orders_hold_against_late_senders(self):
        for order in ("fifo", "lifo"):
            with self.subTest(order=order):
                k = PKit({"p_hold": {**HOLD, "order": order}})
                p = run_held(self, k, timeout=600, wrapper=LATE, BENCH_ARMS=",".join(self.ARMS),
                             BENCH_ONLY_TAGS=",".join(k.tags(6)))
                self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
                self.assertEqual(self.overlaps(k), {a: (LEVEL[a], LEVEL[a], list(range(LEVEL[a]))) for a in self.ARMS})
                # the order the fake server answered each group in, as it wrote it: the order of arrival, or its
                # reverse (read from the server, not from the client's clock)
                held = [json.loads(x) for x in (k.state / "held.jsonl").read_text().splitlines()]
                for arm in self.ARMS:
                    pid = k.record(arm, 0)["servers"][0]["server_pid"]
                    for group in ("warmup", "first"):
                        got = [x["answers"] for x in held if x["pid"] == pid and x["group"] == group and "answers" in x]
                        want = list(range(LEVEL[arm]))
                        self.assertEqual(got, want if order == "fifo" else want[::-1], (arm, group, order))

    def test_every_kit_holds_its_warm_ups_together(self):
        # the default kit (WARM_HOLD): with every slot but the first sending its warm-up late, the warm-ups are in
        # flight together, one a slot; without it the first slot's would be answered before the others were sent
        k = PKit()
        run_held(self, k, timeout=600, wrapper=LATE_WARM, BENCH_ARMS=",".join(self.ARMS),
                 BENCH_ONLY_TAGS=",".join(k.tags(6)))
        for arm in self.ARMS:
            with self.subTest(arm=arm):
                w = k.record(arm, 0)["servers"][0]["warmup"]
                self.assertEqual((w["ok"], w["in_flight"], w["slots"]), (True, LEVEL[arm], list(range(LEVEL[arm]))))

    def test_without_the_barrier_late_senders_break_the_overlap(self):
        # the first requests' barrier off (the default kit holds the warm-ups alone) and every slot but the first
        # sending its measured requests late: the warm-ups are in flight together, one a slot, so the run is not
        # stopped before its requests (no NO_WARMUP: a warm-up without its barrier can share a slot, a refusal this
        # test does not ask for), and the requests' overlap breaks, as the validator says
        k = PKit()
        p = k.run(timeout=600, wrapper=LATE_REQ, BENCH_ARMS=",".join(self.ARMS), BENCH_ONLY_TAGS=",".join(k.tags(6)))
        self.assertEqual(p.returncode, 1, p.stdout[-1500:] + p.stderr[-1500:])
        self.assertTrue((k.out / "RUN_FAILED.json").exists())
        got = self.overlaps(k)
        for arm in self.ARMS:
            with self.subTest(arm=arm):
                r = k.record(arm, 0)
                self.assertTrue(r["servers"][0]["warmup"]["ok"])
                self.assertEqual(sorted(x["tag"] for x in r["rows"]), sorted(k.tags(6)))
                self.assertEqual(got[arm][0], LEVEL[arm], got)
                self.assertLess(got[arm][1], LEVEL[arm], got)
                self.assertIn(f"arm-run {arm} rep0: at most {got[arm][1]} client requests were in flight, not "
                              f"{LEVEL[arm]}", p.stdout + p.stderr + (k.out / "RUN_FAILED.json").read_text())


class ThePilot(unittest.TestCase):
    def test_the_in_flight_check_reads_the_requests_after_the_warm_up_where_the_arm_sends_more(self):
        k = PKit({"p_hold": PILOT_HOLD})
        long_ = k.tags(8)[5:8]
        env = {"BENCH_ARMS": ",".join(ARMS), "BENCH_LOAD_PILOT": "on",
               "BENCH_P_PILOT_LONG": ",".join(long_)}
        p = run_held(self, k, timeout=600, **env)
        self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
        m = k.load(**env)
        clean = [k.record(a, 0) for a in ARMS]
        self.assertEqual(m.validate_p_run(k.out, ARMS, 1, clean), [])
        for arm in ARMS:
            with self.subTest(arm=arm):
                rs = json.loads(json.dumps(clean))
                rs[ARMS.index(arm)]["max_client_requests_in_flight"] = 1
                got = "\n".join(m.validate_p_run(k.out, ARMS, 1, rs))
                # held only where the arm sends the further prompts; the others read their warm-up
                self.assertEqual(f"arm-run {arm} rep0: its pilot requests after the warm-up reached at most 1 in "
                                 f"flight, not {LEVEL[arm]}" in got, arm in MTP and LEVEL[arm] > 1, got)
                rs = json.loads(json.dumps(clean))
                rs[ARMS.index(arm)]["servers"][0]["warmup"]["in_flight"] = 0
                self.assertIn(f"arm-run {arm} rep0: at most 0 of its {LEVEL[arm]} warm-ups were in flight at once",
                              "\n".join(m.validate_p_run(k.out, ARMS, 1, rs)))

    def test_the_pilots_requests_and_rows_in_every_arm(self):
        k = PKit({"p_hold": PILOT_HOLD})
        long_ = k.tags(8)[5:8]
        p = run_held(self, k, timeout=600, BENCH_ARMS=",".join(ARMS), BENCH_LOAD_PILOT="on",
                     BENCH_P_PILOT_LONG=",".join(long_))
        self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
        first = k.tags(2)
        for arm in ARMS:
            with self.subTest(arm=arm):
                r = k.record(arm, 0)
                self.assertEqual((r.get("p_run"), r.get("resume"), r.get("concurrency"), r.get("think"), r.get("unsent")),
                                 (True, False, LEVEL[arm], arm not in THINK0, []))
                self.assertNotIn("aggregate", r)
                want = first + (long_ if arm in MTP and LEVEL[arm] > 1 else [])
                self.assertEqual(r["queued"], want)
                self.assertEqual(sorted(x["tag"] for x in r["rows"]), sorted(want))
                for x in r["rows"]:
                    self.assertEqual((x["think"], x["concurrency"], x["collapse"], x["collapse_unit"]),
                                     (arm not in THINK0, LEVEL[arm], None, None))
                    self.assertIn(x["slot"], range(LEVEL[arm]))
                    self.assertFalse({"wall_ms", "t_start", "t_end", "predicted_ms", "since_ready_s"} & set(x))
                # the requests after the warm-up: N in flight where the arm sends the further prompts
                if arm in MTP and LEVEL[arm] > 1:
                    self.assertEqual(r.get("max_client_requests_in_flight"), LEVEL[arm])
                s = r["servers"][0]
                self.assertEqual(s["warmup"]["in_flight"], LEVEL[arm])
                # the first prompt rendered as the arm's requests are: an empty think block with thinking off
                np_ = s.get("n_pilot") or {}
                self.assertEqual(np_.get("rendered_think"), arm not in THINK0)
                self.assertTrue(np_["rendered_tail"].endswith("<|im_start|>assistant\n<think></think>" if arm in THINK0
                                                              else "<|im_start|>assistant\n<think>"))
                self.assertEqual(s["slot_problems"], [])


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------------------------------- driver --
P_CASES = '''  bench/p_control.py) echo "p_control $*" >> "@STATE@/pcontrol.log"
    [ -e "@STATE@/pcontrol_fail" ] && { echo "the pilot stopped"; exit 1; }; echo "control passes"; exit 0 ;;
  analysis/p_report.py) echo "p_report $*" >> "@STATE@/preport.log"; cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
  bench/p_plan.py) if [ "$2" = pilot ]; then echo "p_plan $*" >> "@STATE@/pplan.log"
      [ -e "@STATE@/pplan_fail" ] && { echo "REFUSED: no Phase N run"; exit 1; }; echo "dolly1_open_qa,dolly2_brainstorming"; exit 0
    fi ;;
'''
P_PY_STUB = TN.N_PY_STUB.replace("  analysis/d_report.py)", P_CASES + "  analysis/d_report.py)", 1)
assert P_PY_STUB != TN.N_PY_STUB
PILOT_LONG = "dolly1_open_qa,dolly2_brainstorming"


class PDKit(TN.NDKit):
    """tests.test_phase_n.NDKit with Phase P's: the planning output, the stubs of its control, its report and
    its pilot's list (bench/p_plan.py's own commands run), a kernel log that can be made unreadable, and its
    pilot."""

    def __init__(self, addendum: bool = True):
        super().__init__(addendum=addendum)
        repo = self.repo
        shutil.copy(ROOT / "analysis" / "p_predictions_output.md", repo / "analysis" / "p_predictions_output.md")
        (self.bin / "python3").write_text(P_PY_STUB.replace("@STATE@", str(self.state)))
        sudo = self.bin / "sudo"
        text = sudo.read_text()
        old = "  journalctl) cat"
        assert text.count(old) == 1
        sudo.write_text(text.replace(old, f'  journalctl) [ -e "{self.state}/klog_fail" ] && exit 1; cat'))
        (repo / "results" / "pilot" / "pload_20000101_000000").mkdir(parents=True)
        self.commit("phase p")


class TheDriverRunsP1(unittest.TestCase):
    """bench/run_d.sh D_RUN=p1 and D_PILOT=load-p1: what it runs, and what it refuses for the run and the pilot."""

    limit = 240
    RUN = "p1"
    drive = TN.TG.TheDriverZeroesTheOffsets.drive
    restored = TN.TG.TheDriverZeroesTheOffsets.restored
    BOTH = ({}, {"D_RUN": None, "D_PILOT": "load-p1"})

    def refused(self, k, p, out, text):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(text, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        self.assertEqual(k.runs_log(), "")

    def each(self, setup, why):
        for env in self.BOTH:
            with self.subTest(why=why, env=env):
                k = PDKit()
                setup(k)
                p, out = self.drive(k, **env)
                self.refused(k, p, out, why)

    def common(self, e: dict, k: PDKit) -> None:
        server = str(k.nbin / "llama-server")
        for kv in ("BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2105,9501", "BENCH_PROMPTS=h100",
                   "BENCH_CTX=16384", "BENCH_RESUME=off", "BENCH_REQUEST_LIMITS=all:120", "BENCH_P_RUN=on",
                   f"BENCH_PROMPT_FILE_SHA={k.file_sha}", f"BENCH_BUILD_RECORD_SHA={k.nrec_sha}",
                   f"BENCH_ALT_SERVER_BIN={server}", f"LLAMA_SERVER_BIN={server}", f"BENCH_BIN_SUFFIX={TN.NB.SUFFIX}",
                   "BENCH_MAX_TOKENS=2048", "BENCH_STREAM=on", f"BENCH_ALT_MODEL={k.new}", f"MODEL_TARGET={k.new}",
                   f"BENCH_MODEL_SUFFIX={TN.NP.SUFFIX4}", "BENCH_N_BUILD=on", "BENCH_THINK=on",
                   "BENCH_LOGPROBS=off", "BENCH_CACHE_PROMPT=off"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        for key in ("BENCH_ALT_MODEL2", "BENCH_MODEL2_SUFFIX", "BENCH_MODEL2_DROP", "BENCH_MODEL_ARCH",
                    "BENCH_MODEL2_ARCH", "BENCH_D2T_LOG", "BENCH_ONLY_TAGS"):
            self.assertNotIn(key, e)

    def test_p1_runs_the_square_and_whole_arm_run_retries_on_qwen4s_file_alone(self):
        k = PDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        p, out = self.drive(k, retries={"1": f"{ARMS[5]} 5\n{ARMS[0]} 2\n", "2": f"{ARMS[0]} 2\n"})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("p1_"))
        # zeroed for the whole run and restored at its end, every runner's gate the zeroed check
        self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
        self.assertIn("read back '0 0'", (out / "offsets.txt").read_text())
        self.restored(k, p, out)
        for d in ("sq1", f"retry_{ARMS[5]}_rep5", f"retry_{ARMS[0]}_rep2", f"retry2_{ARMS[0]}_rep2"):
            self.assertIn(f"{d} complete", k.runs_log())
        for d in ("sq1", f"retry_{ARMS[5]}_rep5", f"retry_{ARMS[0]}_rep2", f"retry2_{ARMS[0]}_rep2"):
            e = k.runner_env(d)
            self.common(e, k)
            self.assertNotIn("BENCH_P_PILOT_LONG", e)
            self.assertNotIn("BENCH_LOAD_PILOT", e)
        sq = k.runner_env("sq1")
        self.assertEqual((sq["BENCH_ARMS"], sq["BENCH_REPEATS"], sq["BENCH_ORDER"], sq["BENCH_SCHEDULE_SEED"]),
                         (",".join(ARMS), "8", "williams", str(PP.SEED)))
        rt = k.runner_env(f"retry_{ARMS[5]}_rep5")
        self.assertEqual(tuple(rt.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_BLOCK")),
                         (ARMS[5], "1", "cyclic", "5"))
        self.assertEqual((k.state / "preport.log").read_text().split("\n")[:2],
                         [f"p_report analysis/p_report.py --retries 1 {out}",
                          f"p_report analysis/p_report.py --retries 2 {out}"])
        for other in ("nreport.log", "ncontrol.log", "ireport.log", "icontrol.log", "hreport.log"):
            self.assertFalse((k.state / other).exists(), other)
        q4 = TN.FILES["qwen4"]
        second = [x for x in TN.PLAN.files() if x[0] == "qwen4-second"][0]
        self.assertEqual((k.state / "mmodels.log").read_text().split(),
                         ["m_models", "bench/m_models.py", "--file", str(k.new), q4["sha256"], str(q4["bytes"]),
                          "--file", str(k.new.parent / TN.TM.OLD2_NAME), second[2], str(second[3])])
        self.assertIn(f"--require {k.repo}/results/pilot/pload_20000101_000000 --commit ",
                      (k.state / "pcontrol.log").read_text())
        envtxt = (out / "env.txt").read_text()
        self.assertIn(f"run: p1  seed: {PP.SEED}", envtxt)
        self.assertIn("llama-server (the stock build, which no arm of Phase P runs): ", envtxt)
        self.assertRegex(envtxt, r"(?m)^Phase P plan: SEED=20261228 ")
        self.assertIn("positive control: control passes", envtxt)
        self.assertNotIn("Qwen3.6's file", envtxt)
        self.assertIn("8 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertEqual((out / "p_blocks.txt").read_text().splitlines(),
                         [f"{i} {','.join(r)}" for i, r in enumerate(PP.schedule(), 1)])

    def test_the_load_pilot_sends_the_further_prompts_and_needs_no_control(self):
        k = PDKit()
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-p1")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue(out.name.startswith("pload_"))
        self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
        self.assertIn("read back '0 0'", (out / "offsets.txt").read_text())
        self.restored(k, p, out)
        self.assertEqual(k.runs_log(), "p1 complete\n")
        e = k.runner_env("p1")
        self.assertEqual(e.get("BENCH_CRASH_GATE"), "bash bench/gpu_state.sh --expect-zeroed 2120,9751")
        self.assertIn("BENCH_DRIVER_PID", e)
        for kv in (f"BENCH_ARMS={','.join(ARMS)}", "BENCH_REPEATS=1", "BENCH_ORDER=cyclic", "BENCH_LOAD_PILOT=on",
                   f"BENCH_P_PILOT_LONG={PILOT_LONG}", "BENCH_P_RUN=on", "BENCH_RESUME=off"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        self.assertNotIn("BENCH_ALT_MODEL2", e)
        self.assertFalse((k.state / "pcontrol.log").exists())
        self.assertEqual((k.state / "pplan.log").read_text(), "p_plan bench/p_plan.py pilot\n")
        envtxt = (out / "env.txt").read_text()
        self.assertRegex(envtxt, r"(?m)^pilot: load-p1 ")
        self.assertIn(f"Phase P pilot's further prompts: {PILOT_LONG}\n", envtxt)
        self.assertIn("8 arms, 0 differences", (out / "argv_check.txt").read_text())

    def test_offsets_that_do_not_read_back_0_0_or_a_failed_zeroed_gate_stop_p1_and_load_p1(self):
        # the offsets are set to 0 on both paths: one that reads back otherwise starts nothing
        for env in self.BOTH:
            with self.subTest(env=env):
                k = PDKit()
                (k.state / "nvs_set_ignored").write_text("")
                p, out = self.drive(k, **env)
                why = "the offsets read back '100 800' after they were set to 0"
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(why, (out / "STOPPED.txt").read_text())
                self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
                self.assertEqual(k.runs_log(), "")
                self.restored(k, p, out)
        # the zeroed check after a crash fails: the run stops there
        for env, d in (({}, "sq1"), (self.BOTH[1], "p1")):
            with self.subTest(env=env, gate=True):
                k = PDKit()
                p, out = self.drive(k, modes={d: "gatefail"}, **env)
                why = "--expect-zeroed 2120,9751 failed after a crash"
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(why, (out / "STOPPED.txt").read_text())
                self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
                self.restored(k, p, out)
                self.assertFalse((out / "RUN_COMPLETE").exists())

    def test_the_mode_names(self):
        k = PDKit()
        p, out = self.drive(k, D_PILOT="load-p1")
        self.refused(k, p, out, "D_PILOT=load-p1 is a pilot of its own; unset D_RUN")
        p, out = self.drive(k, D_RUN="p2")
        self.refused(k, p, out, "D_RUN=p2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1, j1, k1, n1, p1 or q1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-p2")
        self.refused(k, p, out, "D_PILOT=load-p2 is not 0, load, load-e1 or load-f1, nor load-g1, load-h1, load-i1, "
                                "load-m1, load-j1, load-k1, load-n1, load-p1 or load-q1")

    def test_the_seed_the_arms_and_the_blocks_are_p_predictions(self):
        line = f"  p1) SEED={PP.SEED}\n      ARMS={','.join(ARMS)}\n      REPEATS={PP.BLOCKS} ;;"
        self.assertEqual((ROOT / "bench" / "run_d.sh").read_text().count(line), 1)
        for new in (line.replace(f"SEED={PP.SEED}", "SEED=20261229"),
                    line.replace(",".join(ARMS), ",".join(ARMS[::-1])),
                    line.replace(f"REPEATS={PP.BLOCKS}", "REPEATS=6")):
            with self.subTest(new=new[:40]):
                k = PDKit()
                f = k.repo / "bench" / "run_d.sh"
                f.write_text(f.read_text().replace(line, new))
                k.commit("another plan")
                p, out = self.drive(k)
                self.refused(k, p, out, "p1's seed, arms and blocks here are not analysis/p_predictions.py's")

    def test_a_kernel_log_that_cannot_be_read_refuses_the_run_and_the_pilot(self):
        self.each(lambda k: (k.state / "klog_fail").write_text(""),
                  "the kernel log cannot be read (sudo -n journalctl -k): Phase P classes a crash from it")

    def test_the_pilots_list_the_hang_the_argv_and_the_blocks_are_checked(self):
        def hang(k):
            f = k.repo / "PREREGISTRATION.md"
            reg = f.read_text()
            m = re.search(r"^## Phase P:.*?(?=^## |\Z)", reg, re.M | re.S)
            sec = m.group(0)
            old = "A request unanswered within 120 s while its server lives is a hang"
            self.assertEqual(re.sub(r"\s+", " ", sec).count(old), 1)
            new = re.sub(r"A request unanswered within 120 s", "A request unanswered within 150 s", sec, count=1)
            f.write_text(reg.replace(sec, new))
            k.commit("another hang")

        def argv(k):
            f = k.repo / "PREREGISTRATION.md"
            reg = f.read_text()
            new = re.sub(r"(at depth 2 adding\s+`--spec-draft-n-max 2\s+--spec-draft-n-min) 1", r"\1 2", reg, count=1)
            self.assertNotEqual(new, reg)
            f.write_text(new)
            k.commit("another argv")

        def blocks(k):
            f = k.repo / "analysis" / "p_predictions_output.md"
            sched = PP.schedule()
            one = "1. " + ", ".join(f"`{a}`" for a in sched[0])
            two = "1. " + ", ".join(f"`{a}`" for a in [sched[0][1], sched[0][0], *sched[0][2:]])
            self.assertEqual(f.read_text().count(one + "\n"), 1)
            f.write_text(f.read_text().replace(one + "\n", two + "\n"))
            k.commit("another square")
        self.each(lambda k: (k.state / "pplan_fail").write_text(""), "REFUSED: bench/p_plan.py: REFUSED: no Phase N run")
        self.each(hang, "Phase P's section gives the hang as 150 s, analysis/p_predictions.py as 120")
        self.each(argv, "an arm's server argv is not the one Phase P registers: ")
        self.each(blocks, "Phase P's blocks are not the registered ones: REFUSED: the square drawn with seed")

    def test_p1_needs_a_passing_control_of_this_clean_commit(self):
        k = PDKit()
        (k.state / "pcontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the load pilot's control does not let Phase P run: the pilot stopped")
        k = PDKit()
        (k.repo / "results" / "pilot" / "pload_20000101_000000").rmdir()
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase P load pilot: run D_PILOT=load-p1 and bench/p_control.py on it first")
        # the pilot P_PILOT names, else the newest; never Phase N's
        k = PDKit()
        (k.repo / "results" / "pilot" / "pload_20000102_000000").mkdir()
        (k.repo / "results" / "pilot" / "nload_20000103_000000").mkdir()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("pload_20000102_000000", (k.state / "pcontrol.log").read_text())
        k = PDKit()
        (k.repo / "results" / "pilot" / "pload_20000102_000000").mkdir()
        p, out = self.drive(k, P_PILOT=str(k.repo / "results" / "pilot" / "pload_20000101_000000"))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("pload_20000101_000000", (k.state / "pcontrol.log").read_text())
        self.assertNotIn("pload_20000102_000000", (k.state / "pcontrol.log").read_text())

    def test_a_retry_line_that_is_not_arm_block_of_p1_stops_the_run(self):
        t1 = json.loads((ROOT / "bench" / "prompts" / "h_prompts.jsonl").read_text().splitlines()[0])["tag"]
        for line in (f"{ARMS[1]} 2 {t1}", f"{ARMS[1]} x", "baseline 2", f"{ARMS[1]};touch_x 2", ARMS[1]):
            with self.subTest(line=line):
                k = PDKit()
                p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
                self.assertEqual(p.returncode, 2, (line, p.stderr))
                self.assertIn(f"retries_1.txt holds a line that is not ARM BLOCK of this p1 run: '{line}",
                              (out / "STOPPED.txt").read_text())
                self.assertNotIn("retry", k.runs_log())
                self.restored(k, p, out)
