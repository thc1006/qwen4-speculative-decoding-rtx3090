"""Phase T's runner (bench/T_HARNESS.md): BENCH_T_RUN on Phase S's harness, its build record, the refusals that keep
root and other arms out, no VRAM temperature, and the eight arms' square, whose manifest must be the one
analysis/t_report.py expects.

No GPU, no real llama-server and no journal: the runner starts tests/fake_g_server.py in a copy of the repository,
as tests.test_phase_s does, with stand-ins for this phase's kernel log reader and crash gate. The copy's
analysis/t_predictions.py names the copy's fake build record and two CPUs that any machine has.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_s as TS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import n_builds as NB  # noqa: E402
import t_predictions as T  # noqa: E402
import t_report as TR  # noqa: E402

TP = TS.TP
TN = TP.TN
TG = TN.TG
ARMS = list(T.ARMS)
CPUS = "0-1"
UNREAD = "unavailable: Phase T reads none, as reading it needs root"
KLOG = '''import sys
sys.stdout.write(open("@STATE@/xid.log", encoding="utf-8").read())
'''
GATE = '''with open("@STATE@/gate.log", "a", encoding="utf-8") as f:
    f.write("t_gate\\n")
'''


def tearDownModule():
    TS.tearDownModule()


class TKit(TS.SKit):
    """tests.test_phase_s.SKit for Phase T: BENCH_T_RUN=on and the second host's settings, a fake build record at
    Phase T's path, two CPUs, and stand-ins for bench/t_klog.py and bench/t_gate.py."""

    def __init__(self, conf: dict | None = None):
        super().__init__(conf)
        raw = (TN.record_text(self.nclone) + "\nthe second host's\n").encode()
        (self.repo / T.BUILD_RECORD).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / T.BUILD_RECORD).write_bytes(raw)
        self.trec_sha = hashlib.sha256(raw).hexdigest()
        path = self.repo / "analysis" / "t_predictions.py"
        text = path.read_text(encoding="utf-8")
        for old, new in ((f'BUILD_RECORD_SHA = "{T.BUILD_RECORD_SHA}"', f'BUILD_RECORD_SHA = "{self.trec_sha}"'),
                         (f'SERVER_CPUS = "{T.SERVER_CPUS}"', f'SERVER_CPUS = "{CPUS}"')):
            assert text.count(old) == 1, old
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")
        (self.repo / "bench" / "t_klog.py").write_text(KLOG.replace("@STATE@", str(self.state)), encoding="utf-8")
        (self.repo / "bench" / "t_gate.py").write_text(GATE.replace("@STATE@", str(self.state)), encoding="utf-8")

    def env(self, **env) -> dict:
        return super().env(**{"BENCH_T_RUN": "on", "BENCH_BUILD_RECORD_SHA": self.trec_sha, "BENCH_PIN_CPUS": CPUS,
                              "BENCH_KERNEL_LOG_CMD": T.KERNEL_LOG_CMD, "BENCH_CRASH_GATE": T.CRASH_GATE,
                              "BENCH_MAX_TOKENS": "2048", "BENCH_ARMS": ARMS[0], **env})


_CACHE = TG.Cached(lambda: TKit())


def kit() -> TKit:
    return _CACHE.kit()


def module():
    return _CACHE.value()


def refusal(k: TKit, **env) -> str:
    """The reason the runner refuses to load under this environment, '' when it loads."""
    try:
        k.load(**env)
    except SystemExit as e:
        return str(e)
    return ""


class TheSwitch(unittest.TestCase):
    def test_it_is_on_off_or_unset(self):
        self.assertIn("BENCH_T_RUN='yes' is not on or off", refusal(kit(), BENCH_T_RUN="yes"))

    def test_it_needs_phase_ss_harness(self):
        self.assertIn("BENCH_T_RUN=on is Phase T's, on Phase S's harness: it needs BENCH_S_RUN=on",
                      refusal(kit(), BENCH_S_RUN=None))


class TheBuild(unittest.TestCase):
    def test_the_run_reads_the_second_hosts_record(self):
        self.assertEqual(refusal(kit()), "")
        m = module()
        self.assertEqual((m.H_RECORD_REL, m.H_RECORD_SHA), (T.BUILD_RECORD, kit().trec_sha))

    def test_another_record_is_refused(self):
        k = kit()
        self.assertIn(f"BENCH_T_RUN=on: the second host's build record is sha256 {k.trec_sha}",
                      refusal(k, BENCH_BUILD_RECORD_SHA=k.nrec_sha))


class TheRefusals(unittest.TestCase):
    def test_the_eight_arms_pass(self):
        m = module()
        self.assertEqual(len(ARMS), 8)
        self.assertEqual(m.arm_problems(ARMS), [])

    def test_phase_ss_other_arms_are_refused(self):
        m = module()
        for arm in ("baseline-u4897f07-mtp1207-c2", "spec-mtpe-n2-u4897f07-mtp1207-c4"):
            with self.subTest(arm=arm):
                self.assertIn(f"BENCH_T_RUN=on: {arm} is not one of Phase T's 8 arms", m.arm_problems([arm]))

    def test_nothing_that_asks_for_root_or_other_cpus(self):
        k = kit()
        for name, value in (("BENCH_KERNEL_LOG_CMD", "sudo -n journalctl -k --since @{since}"),
                            ("BENCH_CRASH_GATE", "bash bench/gpu_state.sh --expect-zeroed 2130,9751"),
                            ("BENCH_PIN_CPUS", "0-7")):
            with self.subTest(name=name):
                problems = TS.loaded(self, k, **{name: value}).arm_problems(ARMS)
                self.assertEqual([x.split(" is ")[0] for x in problems], [f"BENCH_T_RUN=on: {name}"])

    def test_no_vram_temperature_is_read(self):
        m = module()
        with mock.patch.object(m, "_gpu_pci", lambda: "0000:01:00.0"), \
                mock.patch.object(m.subprocess, "check_output", lambda *a, **k: "55.0"):
            self.assertEqual(m.vram_temp(), UNREAD)

    def test_the_gate_is_phase_ts_alone(self):
        zeroed = "the crash gate must be"
        self.assertEqual([x for x in module().h_problems(ARMS) if zeroed in x], [])
        m = TS.loaded(self, kit(), BENCH_T_RUN="off", BENCH_BUILD_RECORD_SHA=kit().nrec_sha)
        self.assertEqual(len([x for x in m.h_problems(ARMS) if zeroed in x]), 1)

    def test_a_load_pilot_needs_no_long_prompts(self):
        m = TS.loaded(self, kit(), BENCH_LOAD_PILOT="on")
        self.assertEqual([x for x in m.p_problems(ARMS) if "BENCH_P_PILOT_LONG's prompts too" in x], [])


class TheSchedule(unittest.TestCase):
    def test_a_row_is_a_super_block_of_one_sub_block(self):
        m = TS.loaded(self, kit(), BENCH_SCHEDULE_SEED=str(T.SEED))
        rows = m.build_schedule(ARMS, T.SUPER_BLOCKS, "williams")
        self.assertEqual(rows, TR.t_rows())
        self.assertEqual([len(r) for r in rows], [4] * 8)
        for x in T.schedule():
            self.assertEqual(rows[x["super"]], x["arms"])
            for arm in x["arms"]:
                self.assertEqual(m.s_sub_block(arm, x["super"]), x["sub"])

    def test_phase_ss_arms_are_not_the_square(self):
        m = TS.loaded(self, kit(), BENCH_SCHEDULE_SEED=str(T.SEED))
        with self.assertRaises(SystemExit) as got:
            m.build_schedule(list(TS.ARMS), T.SUPER_BLOCKS, "williams")
        self.assertIn("the square is Phase T's 8 arms", str(got.exception))


def as_the_second_host(k: TKit, man: dict, template: dict) -> dict:
    """The fake run's manifest with the kit's stand-ins written as the second host's: its paths, its model files'
    sha256 and port, the test's short stream-exit and Xid waits, and the prompts the test did not send."""
    home = f"{T.HOME_DIR}/dev/"
    text = json.dumps(man)
    for old, new in ((str(k.repo), home + "qwen4-speculative-decoding-rtx3090"),
                     (str(k.nclone), home + "qwen4-builds/4897f076/llama.cpp"),
                     (TN.TM.sha_of(k.new1), template["target_files"][0]["sha256"]),
                     (TN.TM.sha_of(k.new2), template["target_files"][1]["sha256"])):
        text = text.replace(old, new)
    out = json.loads(text)
    out.update({x: template[x] for x in ("port", "only_tags", "prompt_tags", "n_prompts", "prompt_set_sha256",
                                         "xid_wait_s", "stream_exit_wait_s")})
    return out


class TheSquare(unittest.TestCase):
    """The eight arms in their 32 arm-runs on the fake server, one prompt each."""

    @classmethod
    def setUpClass(cls):
        cls.k = TKit()
        try:
            cls.p, cls.unended = cls.k.run(timeout=580, BENCH_ARMS=",".join(ARMS), BENCH_REPEATS=str(T.SUPER_BLOCKS),
                                           BENCH_ORDER="williams", BENCH_SCHEDULE_SEED=str(T.SEED),
                                           BENCH_ONLY_TAGS=cls.k.tags(1)[0]), None
        except TP.FakeServerTimeout as e:
            cls.p, cls.unended = None, TP.runners_failure(e)
            if cls.unended is None:
                raise

    def manifest(self) -> dict:
        self.assertIsNone(self.unended, self.unended)
        self.assertEqual(self.p.returncode, 0, self.p.stdout[-1500:] + self.p.stderr[-1500:])
        return TS.manifest(self.k)

    def test_the_arms_run_in_their_sub_blocks_without_the_vram_temperature(self):
        man = self.manifest()
        done = json.loads((self.k.out / "RUN_COMPLETE.json").read_text(encoding="utf-8"))
        self.assertEqual((done.get("expected_arm_runs"), done.get("observed_arm_runs")), (32, 32))
        self.assertEqual(sorted(f.name for f in self.k.out.glob("*__rep*.json")),
                         sorted(f"{a}__rep{s}.json" for a in ARMS for s in range(4)))
        self.assertEqual((man.get("t_run"), man.get("host"), man.get("ordering")), (True, "<host>", T.ORDERING))
        for arm in ARMS:
            for s in range(4):
                r = self.k.record(arm, s)
                self.assertEqual(r["argv"][:3], ["taskset", "-c", CPUS], (arm, s))
                self.assertEqual({r.get("vram_temp_before"), r.get("vram_temp_after")}, {UNREAD}, (arm, s))
        self.assertFalse((self.k.state / "gate.log").exists(), "no crash, so the gate did not run")

    def test_the_manifest_is_the_one_the_report_expects(self):
        man = self.manifest()
        k = self.k
        build = NB.read_record(k.trec_sha, k.repo, rel=T.BUILD_RECORD)
        template = json.loads(TR.S_MANIFEST.read_text(encoding="utf-8"))
        got = as_the_second_host(k, man, template)
        with mock.patch.object(TR.T, "BUILD_RECORD_SHA", k.trec_sha), \
                mock.patch.object(TR.T, "SERVER_CPUS", CPUS), \
                mock.patch.object(TR.TC, "CLIENT_CPUS", sorted(os.sched_getaffinity(0))):
            host = TR.second_host(build)
            expected = TR.expected_manifest(template, host, ARMS, None)
        self.assertEqual(TR.manifest_problems(got, "sq1", expected, retry=False), [])


class TheTeardown(unittest.TestCase):
    def test_every_stop_of_a_server_allows_the_desktop_to_move(self):
        for env, want in (({}, {"headroom_mib": T.TEARDOWN_HEADROOM_MIB}),
                          ({"BENCH_T_RUN": "off", "BENCH_BUILD_RECORD_SHA": kit().nrec_sha}, {})):
            m, got = TS.loaded(self, kit(), **env), []
            with mock.patch.object(m, "stop_server", lambda proc, **kw: got.append(kw) or {}):
                m._g_stop(None, 100)
            self.assertEqual(got, [dict(want, baseline_mib=100)])


class ThePhaseIsPending(unittest.TestCase):
    def test_t_is_pending_until_its_report(self):
        import disclosures as DS
        self.assertEqual("T" in DS.PENDING, "T" not in DS.RUN_OF)


if __name__ == "__main__":
    unittest.main()
