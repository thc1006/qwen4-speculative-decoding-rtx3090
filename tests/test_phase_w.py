"""Phase W's runner (bench/W_HARNESS.md): BENCH_W_RUN on Phase S's harness, its build record and prompts, and the
refusals that keep root and other arms out.

No GPU, no real llama-server and no journal, as tests.test_phase_t: the copy's analysis/t_predictions.py names two
CPUs any machine has, and analysis/w_predictions.py the copy's fake build record.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_s as TS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import n_builds as NB  # noqa: E402
import t_predictions as T  # noqa: E402
import w_predictions as W  # noqa: E402
import w_report as WR  # noqa: E402

TP = TS.TP
TN = TP.TN
TG = TN.TG
ARMS = list(W.ARMS)
CPUS = "0-1"
UNREAD = "unavailable: Phase W reads none, as reading it needs root"


def tearDownModule():
    TS.tearDownModule()


class WKit(TS.SKit):
    """tests.test_phase_s.SKit for Phase W: BENCH_W_RUN=on and the second host's settings, a fake build record at
    Phase W's path and two CPUs."""

    def __init__(self, conf: dict | None = None):
        super().__init__({"max_tokens": 40, **(conf or {})})          # over Phase A's 32 tokens
        raw = (TN.record_text(self.nclone) + "\nPhase W's record\n").encode()
        (self.repo / W.BUILD_RECORD).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / W.BUILD_RECORD).write_bytes(raw)
        self.wrec_sha = hashlib.sha256(raw).hexdigest()
        for name, pairs in (("w_predictions.py", ((f'BUILD_RECORD_SHA = "{W.BUILD_RECORD_SHA}"',
                                                   f'BUILD_RECORD_SHA = "{self.wrec_sha}"'),
                                                  ("S_SERVER_CPUS = T.SERVER_CPUS,",
                                                   f'S_SERVER_CPUS = "{CPUS}",'))),
                            ("t_predictions.py", ((f'SERVER_CPUS = "{T.SERVER_CPUS}"', f'SERVER_CPUS = "{CPUS}"'),))):
            path = self.repo / "analysis" / name
            text = path.read_text(encoding="utf-8")
            for old, new in pairs:
                assert text.count(old) == 1, old
                text = text.replace(old, new)
            path.write_text(text, encoding="utf-8")
        shutil.copy(ROOT / W.PROMPTS, self.repo / W.PROMPTS)

    def env(self, **env) -> dict:
        return super().env(**{"BENCH_W_RUN": "on", "BENCH_S_RUN": "off", "BENCH_BUILD_RECORD_SHA": self.wrec_sha, "BENCH_PIN_CPUS": CPUS,
                              "BENCH_KERNEL_LOG_CMD": T.KERNEL_LOG_CMD, "BENCH_CRASH_GATE": T.CRASH_GATE,
                              "BENCH_MAX_TOKENS": "2048", "BENCH_PROMPT_FILE_SHA": W.PROMPTS_SHA,
                              "BENCH_ARMS": ARMS[0], "BENCH_BLOCK": "0", "BENCH_ORDER": "cyclic",
                              "BENCH_REPEATS": "1", **env})


_CACHE = TG.Cached(lambda: WKit())


def kit() -> WKit:
    return _CACHE.kit()


def module():
    return _CACHE.value()


def refusal(k: WKit, **env) -> str:
    """The reason the runner refuses to load under this environment, '' when it loads."""
    try:
        k.load(**env)
    except SystemExit as e:
        return str(e)
    return ""


class TheSwitch(unittest.TestCase):
    def test_it_is_on_off_or_unset(self):
        self.assertIn("BENCH_W_RUN='yes' is not on or off",
                      refusal(kit(), BENCH_W_RUN="yes", BENCH_PROMPT_FILE_SHA=kit().h_sha))

    def test_it_needs_phase_ps_harness_alone(self):
        for env in ({"BENCH_P_RUN": "off"}, {"BENCH_S_RUN": "on"}):
            with self.subTest(env=env):
                self.assertIn("BENCH_W_RUN=on", refusal(kit(), **env))

    def test_off_reads_no_phase_w_value(self):
        m = TS.loaded(self, kit(), BENCH_W_RUN="off", BENCH_BUILD_RECORD_SHA=kit().nrec_sha,
                      BENCH_PROMPT_FILE_SHA=kit().h_sha)
        self.assertEqual((m.W_RUN, m.PROMPT_FILE_REL), (False, m.H_PROMPT_FILE))


class TheCollapse(unittest.TestCase):
    def test_the_load_pilots_rows_are_read_by_phase_rs_detector(self):
        # as tests.test_phase_s: nearly every draft accepted over more than 256 drafted tokens, which Phase P's
        # detector calls collapsed at depth 1 and Phase R's, which Phase W keeps, only from depth 2
        arms = [W.arm(d) for d in (1, 2, 3)]     # the pattern's steps of 4 are all that depth 3 drafts
        k = WKit({"max_tokens": 600, "stream": {"pattern": [4] * 400 + [3] * 20 + [2]}})
        p = TP.run_held(self, k, timeout=600, BENCH_ARMS=",".join(arms), BENCH_LOAD_PILOT="on",
                        BENCH_PROMPT_FILE_SHA=k.h_sha)
        self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
        for arm, rule in zip(arms, [None, "acceptance", "acceptance"]):
            self.assertEqual([x.get("collapse") for x in k.record(arm, 0)["rows"]], [rule, rule], arm)


class TheLoadPilot(unittest.TestCase):
    def test_no_prompt_of_the_run_reaches_it(self):
        k = WKit()
        shutil.copy(ROOT / W.PROMPTS, k.repo / "bench" / "prompts" / "h_prompts.jsonl")
        m = TS.loaded(self, k, BENCH_LOAD_PILOT="on", BENCH_PROMPT_FILE_SHA=W.PROMPTS_SHA)
        self.assertIn(f"BENCH_W_RUN=on: a load pilot reads Phase H's file: no prompt of {W.PROMPTS} reaches a server "
                      "before the run", m.w_problems(ARMS))


class TheMaterial(unittest.TestCase):
    def test_the_run_reads_phase_ws_record_and_prompts(self):
        self.assertEqual(refusal(kit()), "")
        m = module()
        self.assertEqual((m.H_RECORD_REL, m.H_RECORD_SHA), (W.BUILD_RECORD, kit().wrec_sha))
        self.assertEqual(m.PROMPT_FILE_REL, W.PROMPTS)
        self.assertEqual(len(m.PROMPTS), W.N_PROMPTS)
        self.assertEqual(m.prompt_set_sha256(), WR.prompt_set_sha(ROOT / W.PROMPTS, W.PROMPTS_SHA))

    def test_another_record_or_prompt_file_is_refused(self):
        k = kit()
        self.assertIn(f"BENCH_W_RUN=on: the second host's build record is sha256 {k.wrec_sha}",
                      refusal(k, BENCH_BUILD_RECORD_SHA=k.nrec_sha))
        self.assertIn(f"{W.PROMPTS} has sha256 {W.PROMPTS_SHA}, not the registered",
                      refusal(k, BENCH_PROMPT_FILE_SHA=TS.SP.PROMPTS_SHA))


class TheRefusals(unittest.TestCase):
    def test_the_seven_arms_pass(self):
        m = module()
        self.assertEqual(len(ARMS), 7)
        self.assertEqual(m.arm_problems(ARMS), [])
        self.assertEqual(m.p_problems(ARMS), [])

    def test_phase_ps_refusals_include_this_phases(self):
        self.assertIn("BENCH_W_RUN=on: spec-mtpe-n2-u4897f07-mtp1207-c2 is not one of Phase W's 7 arms",
                      module().p_problems(["spec-mtpe-n2-u4897f07-mtp1207-c2"]))

    def test_the_gate_and_the_pilot_without_further_prompts_are_taken(self):
        m = module()
        self.assertEqual([x for x in m.h_problems(ARMS) if "the crash gate must be" in x], [])
        m = TS.loaded(self, kit(), BENCH_LOAD_PILOT="on", BENCH_PROMPT_FILE_SHA=kit().h_sha)
        self.assertEqual([x for x in m.p_problems(ARMS) if "BENCH_P_PILOT_LONG's prompts too" in x], [])

    def test_every_stop_of_a_server_allows_the_desktop_to_move(self):
        m, got = module(), []
        with mock.patch.object(m, "stop_server", lambda proc, **kw: got.append(kw) or {}):
            m._g_stop(None, 100)
        self.assertEqual(got, [{"headroom_mib": T.TEARDOWN_HEADROOM_MIB, "baseline_mib": 100}])

    def test_other_arms_are_refused(self):
        m = module()
        for arm in ("spec-mtpe-n1-u4897f07-mtp1207-think0", "baseline-u4897f07-mtp1207-think0",
                    "spec-mtpe-n2-u4897f07-mtp1207-c2"):
            with self.subTest(arm=arm):
                self.assertIn(f"BENCH_W_RUN=on: {arm} is not one of Phase W's 7 arms", m.w_problems([arm]))

    def test_one_cyclic_repeat(self):
        for name, value in (("BENCH_REPEATS", "2"), ("BENCH_ORDER", "williams")):
            with self.subTest(name=name):
                got = TS.loaded(self, kit(), **{name: value}).w_problems(ARMS)
                self.assertEqual(len(got), 1, got)

    def test_nothing_that_asks_for_root_or_other_cpus(self):
        k = kit()
        for name, value in (("BENCH_KERNEL_LOG_CMD", "sudo -n journalctl -k --since @{since}"),
                            ("BENCH_CRASH_GATE", "bash bench/gpu_state.sh --expect-zeroed 2130,9751"),
                            ("BENCH_PIN_CPUS", "0-7")):
            with self.subTest(name=name):
                problems = TS.loaded(self, k, **{name: value}).w_problems(ARMS)
                self.assertEqual([x.split(" is ")[0] for x in problems], [f"BENCH_W_RUN=on: {name}"])

    def test_no_vram_temperature_is_read(self):
        m = module()
        with mock.patch.object(m, "_gpu_pci", lambda: "0000:01:00.0"), \
                mock.patch.object(m.subprocess, "check_output", lambda *a, **k: "55.0"):
            self.assertEqual(m.vram_temp(), UNREAD)


def as_the_second_host(k: WKit, man: dict, template: dict, expected: dict) -> dict:
    """The fake run's manifest with the kit's stand-ins written as the second host's: its paths, its model files'
    sha256 and port, the test's short stream-exit and Xid waits, and the prompt the test sent."""
    home = f"{W.HOME_DIR}/dev/"
    text = json.dumps(man)
    for old, new in ((str(k.repo), home + "qwen4-speculative-decoding-rtx3090"),
                     (str(k.nclone), home + "qwen4-builds/4897f076/llama.cpp"),
                     (TN.TM.sha_of(k.new1), template["target_files"][0]["sha256"]),
                     (TN.TM.sha_of(k.new2), template["target_files"][1]["sha256"])):
        text = text.replace(old, new)
    out = json.loads(text)
    out.update({x: expected[x] for x in ("port", "only_tags", "prompt_tags", "n_prompts", "prompt_set_sha256",
                                         "xid_wait_s", "stream_exit_wait_s")})
    return out


class ABlock(unittest.TestCase):
    """Block 0's seven arms on the fake server, one prompt each."""

    G = 0

    @classmethod
    def setUpClass(cls):
        cls.k = WKit()
        cls.arms = list(W.schedule()[cls.G]["arms"])
        cls.tag = WR.order_and_meta()[0][0]
        try:
            cls.p, cls.unended = cls.k.run(timeout=580, BENCH_ARMS=",".join(cls.arms), BENCH_BLOCK=str(cls.G),
                                           BENCH_ONLY_TAGS=cls.tag), None
        except TP.FakeServerTimeout as e:
            cls.p, cls.unended = None, TP.runners_failure(e)
            if cls.unended is None:
                raise

    def manifest(self) -> dict:
        self.assertIsNone(self.unended, self.unended)
        self.assertEqual(self.p.returncode, 0, self.p.stdout[-1500:] + self.p.stderr[-1500:])
        return TS.manifest(self.k)

    def test_the_manifest_is_the_one_the_report_expects(self):
        man = self.manifest()
        k = self.k
        build = NB.read_record(k.wrec_sha, k.repo, rel=W.BUILD_RECORD)
        template = json.loads(WR.T_MANIFEST.read_text(encoding="utf-8"))
        with mock.patch.object(WR.W, "BUILD_RECORD_SHA", k.wrec_sha), mock.patch.object(WR.W, "SERVER_CPUS", CPUS):
            expected = WR.expected_manifest(template, build, [self.tag], self.arms, self.G)
        expected.update(only_tags=[self.tag], client_cpus=sorted(os.sched_getaffinity(0)))
        got = as_the_second_host(k, man, template, expected)
        self.assertEqual(WR.manifest_problems(got, "run", expected), [])
        self.assertEqual((man["w_run"], man["w_block"], man["host"], man["ordering"]),
                         (True, self.G, "<host>", W.ORDERING))

    def test_each_arm_is_sent_what_the_report_reads(self):
        self.manifest()
        meta = WR.order_and_meta()[1]
        for arm in self.arms:
            with self.subTest(arm=arm):
                r = self.k.record(arm, 0)
                self.assertEqual(r["block"], self.G)
                argv = r["servers"][0]["argv"]
                d = WR.depth_of(arm)
                if d:
                    self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], str(d))
                    self.assertEqual(argv[argv.index("--spec-type") + 1], "draft-mtp")
                else:
                    self.assertNotIn("--spec-type", argv)
                self.assertEqual([x["think"] for x in r["rows"]], [WR.thinks(arm)])
                x = r["rows"][0]
                self.assertIsNone(WR.row_why(x, arm, meta), (x.get("predicted_n"), x.get("finish_reason")))
                # every request this server was sent: the run's cap and the arm's thinking
                sent = [b for b in map(json.loads, (self.k.state / "bodies.jsonl").read_text().splitlines())
                        if b["pid"] == r["servers"][0]["server_pid"]]
                self.assertEqual({b.get("max_tokens") for b in sent}, {2048})
                self.assertEqual({(b.get("chat_template_kwargs") or {}).get("enable_thinking") for b in sent},
                                 {None if WR.thinks(arm) else False})


class ThePhaseIsPending(unittest.TestCase):
    def test_w_is_pending_until_its_report(self):
        import disclosures as DS
        self.assertEqual("W" in DS.PENDING, "W" not in DS.RUN_OF)


if __name__ == "__main__":
    unittest.main()
