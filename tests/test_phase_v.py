"""Phase V's runner (bench/V_HARNESS.md): BENCH_V_RUN, the run's own prompt file and the load pilot's, the twenty
arms on the new file alone, the forty sub-blocks and each record's index, each arm's argv and the manifest.

No GPU and no real llama-server: as tests.test_phase_s, whose kit this extends with Phase V's prompt file beside
Phase H's. Every test that concerns the arms loops over all twenty.
"""
from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path

import tests.test_phase_s as TS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import v_predictions as VP  # noqa: E402

TP = TS.TP
ARMS = list(VP.ARMS) + list(VP.AA_ARMS)
NAMED = {**{VP.arm(d, c): (d, c) for c in VP.CONDITIONS for d in VP.KEYS},
         **{VP.aa_arm(c, k): (0, c) for c in VP.AA_CONDITIONS for k in (1, 2)}}
LEVEL = {**VP.LEVEL, **{c: VP.AA_LEVEL for c in VP.AA_CONDITIONS}}
THINKS = {**VP.THINKS, **VP.AA_THINKS}
SUBS = {**{c: VP.SUB_BLOCKS for c in VP.CONDITIONS}, **{c: VP.AA_SUB_BLOCKS for c in VP.AA_CONDITIONS}}
V_FILE = VP.PROMPTS
H_FILE = TS.H_FILE


def tearDownModule():
    TS.tearDownModule()


class VKit(TS.SKit):
    """tests.test_phase_s.SKit for Phase V: BENCH_V_RUN=on over Phase S's harness and Phase V's prompt file in the
    copy. `prompts` and `tags` are the run's (Phase V's file), `h_prompts` the load pilot's."""

    def __init__(self, conf: dict | None = None):
        super().__init__(conf)
        shutil.copy(ROOT / V_FILE, self.repo / V_FILE)
        raw = (self.repo / V_FILE).read_bytes()
        self.v_sha = TP.TN.TH.sha256_bytes(raw)
        self.prompts = [json.loads(x) for x in raw.decode().splitlines()]

    def env(self, **env) -> dict:
        v_run = str(env.get("BENCH_V_RUN", "on") or "").lower() == "on"
        sha = self.h_sha if env.get("BENCH_LOAD_PILOT") == "on" else self.v_sha if v_run else self.s_sha
        return super().env(**{"BENCH_V_RUN": "on", "BENCH_ARMS": ARMS[0], "BENCH_PROMPT_FILE_SHA": sha, **env})


_CACHE = TS.TG.Cached(lambda: VKit())


def kit() -> VKit:
    return _CACHE.kit()


def module():
    return _CACHE.value()


def of_s(problems: list[str]) -> list[str]:
    return [x for x in problems if x.startswith("BENCH_S_RUN=on: ")]


def manifest(k) -> dict:
    return json.loads((k.out / "manifest.json").read_text())


def sub_blocks() -> list[dict]:
    """The registered sub-blocks as a manifest holds them."""
    return json.loads(json.dumps(VP.schedule()))


def output_rows() -> list[list[str]]:
    """analysis/v_predictions_output.md's table of sub-blocks, each super-block's five joined."""
    text = (ROOT / "analysis" / "v_predictions_output.md").read_text(encoding="utf-8")
    table = text.split("| super-block | condition | sub-block | arms, in order |\n", 1)[1]
    cells = [x.split("|") for x in table.split("\n\n", 1)[0].splitlines()[1:]]
    rows: dict[int, list[str]] = {}
    for c in cells:
        rows.setdefault(int(c[1]), []).extend(a.strip() for a in c[4].split(","))
    return [rows[s] for s in sorted(rows)]


def output_sub_blocks() -> dict[tuple[str, int], int]:
    """{(arm, super-block): its sub-block}, from the same table of analysis/v_predictions_output.md."""
    text = (ROOT / "analysis" / "v_predictions_output.md").read_text(encoding="utf-8")
    table = text.split("| super-block | condition | sub-block | arms, in order |\n", 1)[1]
    cells = [x.split("|") for x in table.split("\n\n", 1)[0].splitlines()[1:]]
    return {(a.strip(), int(c[1])): int(c[3]) for c in cells for a in c[4].split(",")}


class TheSwitch(unittest.TestCase):
    def test_it_is_on_off_or_unset(self):
        for raw in ("yes", "1"):
            with self.subTest(raw=raw):
                kit().refused(self, f"BENCH_V_RUN={raw!r} is not on or off", BENCH_V_RUN=raw)
        for raw, want in ((None, False), ("", False), ("off", False), ("on", True), ("ON", True)):
            with self.subTest(raw=raw):
                self.assertIs(TS.loaded(self, kit(), BENCH_V_RUN=raw).V_RUN, want)

    def test_it_needs_phase_ss_harness(self):
        for raw in (None, "off"):
            with self.subTest(s_run=raw):
                kit().refused(self, "BENCH_V_RUN=on is Phase V's, on Phase S's harness: it needs BENCH_S_RUN=on",
                              BENCH_S_RUN=raw)

    def test_it_is_not_phase_t_too(self):
        kit().refused(self, "BENCH_V_RUN=on and BENCH_T_RUN=on are two phases' runs: set one", BENCH_T_RUN="on")


class TheNames(unittest.TestCase):
    def test_each_name_is_its_condition_its_depth_and_the_controls_are_their_baselines(self):
        m = module()
        for arm in ARMS:
            with self.subTest(arm=arm):
                depth, cond = NAMED[arm]
                p = m.parse_arm(arm)
                self.assertIsNotNone(p, arm)
                self.assertEqual((p["concurrency"], p["think"]), (LEVEL[cond], THINKS[cond]))
                want = m.parse_stream_arm(VP.base_name(depth))
                self.assertIsNotNone(want, VP.base_name(depth))
                self.assertEqual({k: v for k, v in p.items() if k not in ("concurrency", "think")},
                                 {k: v for k, v in want.items() if k != "concurrency"})
        for c in VP.AA_CONDITIONS:
            base = m.parse_arm(VP.arm(0, "c4" if THINKS[c] else "c4-off"))
            self.assertIsNotNone(base, c)
            for k in (1, 2):
                with self.subTest(cond=c, k=k):
                    self.assertEqual(m.parse_arm(VP.aa_arm(c, k)), base)
                    self.assertEqual(m.arm_server_cmd(VP.aa_arm(c, k)),
                                     m.arm_server_cmd(VP.arm(0, "c4" if THINKS[c] else "c4-off")))

    def test_a_name_without_a_level_or_with_another_is_not_an_arm(self):
        m = module()
        for arm in ("baseline-u4897f07-mtp1207", "baseline-u4897f07-mtp1207-think0", "baseline-u4897f07-mtp1207-c8",
                    "baseline-u4897f07-mtp1207-aa3-c4", "baseline-u4897f07-mtp1207-c4-aa1"):
            with self.subTest(arm=arm):
                self.assertIsNone(m.parse_arm(arm))

    def test_the_twenty_arms_pass_together_and_one_at_a_time(self):
        m = module()
        self.assertEqual((len(ARMS), len(set(ARMS))), (20, 20))
        self.assertEqual(m.arm_problems(ARMS), [])
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(m.arm_problems([arm]), [])

    def test_an_arm_that_is_not_one_of_the_twenty_is_refused(self):
        m = module()
        for arm in ("spec-mtpe-n4-u4897f07-mtp1207-c2", "spec-mtpe-n2-u4897f07-mtp1207-aa1-c4",
                    "baseline-u4897f07-mtp1207-aa1-c2"):
            with self.subTest(arm=arm):
                self.assertIsNotNone(m.parse_arm(arm))
                self.assertIn(f"BENCH_S_RUN=on: {arm} is not one of Phase V's 20 arms", m.arm_problems([arm]))


class ThePromptFile(unittest.TestCase):
    """The run reads Phase V's file and no other; the load pilot reads Phase H's and never Phase V's."""

    def test_the_run_reads_phase_vs_file_and_the_load_pilot_phase_hs(self):
        k = kit()
        self.assertEqual(k.v_sha, VP.PROMPTS_SHA)
        m = TS.loaded(self, k)
        self.assertEqual((m.PROMPT_FILE_REL, m.H_FILE_SHA), (V_FILE, VP.PROMPTS_SHA))
        self.assertEqual([t for t, _, _ in m.PROMPTS], k.tags())
        self.assertEqual(len(m.PROMPTS), 100)
        m = TS.loaded(self, k, BENCH_LOAD_PILOT="on", BENCH_P_PILOT_LONG=k.h_tags(3)[2])
        self.assertEqual((m.PROMPT_FILE_REL, m.H_FILE_SHA), (H_FILE, k.h_sha))
        self.assertEqual(of_s(m.arm_problems(ARMS)), [])
        # without Phase V, the same environment reads Phase S's
        m = TS.loaded(self, k, BENCH_V_RUN=None, BENCH_ARMS=TS.ARMS[0], BENCH_PROMPT_FILE_SHA=k.s_sha)
        self.assertEqual((m.PROMPT_FILE_REL, m.H_FILE_SHA), (TS.S_FILE, TS.SP.PROMPTS_SHA))

    def test_the_run_refuses_another_file(self):
        k = kit()
        k.refused(self, f"{V_FILE} has sha256 {k.v_sha}, not the registered {k.s_sha}", BENCH_PROMPT_FILE_SHA=k.s_sha)

    def test_the_load_pilot_refuses_phase_vs_prompts(self):
        k = VKit()
        shutil.copy(k.repo / V_FILE, k.repo / H_FILE)          # Phase V's prompts where Phase H's should be
        m = TS.loaded(self, k, BENCH_LOAD_PILOT="on", BENCH_PROMPT_FILE_SHA=k.v_sha, BENCH_P_PILOT_LONG=k.tags(3)[2])
        why = (f"BENCH_S_RUN=on: a load pilot reads Phase H's file: no prompt of {V_FILE} reaches a server before "
               f"the run")
        self.assertEqual(of_s(m.arm_problems(ARMS)), [why])


class TheSchedule(unittest.TestCase):
    def load(self, **env):
        return TS.loaded(self, kit(), **{"BENCH_SCHEDULE_SEED": str(VP.SEED), **env})

    def build(self, m, arms: list[str], repeats: int, mode: str) -> list[list[str]]:
        try:
            return m.build_schedule(list(arms), repeats, mode)
        except SystemExit as e:
            self.fail(f"the schedule was refused: {e}")

    def test_a_row_is_a_super_block_of_the_registered_sub_blocks(self):
        rows = self.build(self.load(), ARMS, VP.SUB_BLOCKS, "williams")
        self.assertEqual(rows, output_rows())
        self.assertEqual((len(rows), {len(r) for r in rows}), (8, {18}))

    def test_a_records_index_is_its_arms_sub_block(self):
        m = self.load()
        rows = self.build(m, ARMS, VP.SUB_BLOCKS, "williams")
        got = {}
        for s, row in enumerate(rows):
            for arm in row:
                try:
                    got.setdefault(arm, []).append(m.s_sub_block(arm, s))
                except StopIteration:
                    self.fail(f"the schedule has no sub-block of {arm} in super-block {s}")
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(sorted(got[arm]), list(range(SUBS[NAMED[arm][1]])))
        # each arm's index in each super-block, not only the set of them: a swap within an arm would mispair the
        # judge's comparisons
        table = output_sub_blocks()
        self.assertEqual({(arm, s): m.s_sub_block(arm, s) for s, row in enumerate(rows) for arm in row}, table)

    def test_the_square_takes_the_registered_arms_order_repeats_and_seed(self):
        for what, arms, repeats, seed in (("another order", ARMS[::-1], 8, VP.SEED),
                                          ("an arm short", ARMS[:-1], 8, VP.SEED),
                                          ("seven super-blocks", ARMS, 7, VP.SEED),
                                          ("another seed", ARMS, 8, TS.SP.SEED)):
            with self.subTest(what=what):
                m = self.load(BENCH_SCHEDULE_SEED=str(seed))
                with self.assertRaises(SystemExit) as e:
                    m.build_schedule(list(arms), repeats, "williams")
                self.assertIn("BENCH_S_RUN=on: the square is Phase V's 20 arms in the order ", str(e.exception))

    def test_a_retry_and_the_pilot_are_not_held_to_the_square(self):
        m = self.load()
        self.assertEqual(self.build(m, [ARMS[-1]], 1, "cyclic"), [[ARMS[-1]]])
        self.assertEqual(self.build(m, ARMS, 1, "cyclic"), [ARMS])


class TheArgv(unittest.TestCase):
    def test_each_arms_file_level_and_depth(self):
        k, m = kit(), module()
        for arm in ARMS:
            with self.subTest(arm=arm):
                depth, cond = NAMED[arm]
                n = LEVEL[cond]
                cmd = m.arm_server_cmd(arm)
                cmd = cmd[cmd.index(str(k.nserver)):]  # taskset's own -c is before the binary

                def value(flag: str) -> str | None:
                    return cmd[cmd.index(flag) + 1] if flag in cmd else None

                self.assertEqual(value("-m"), str(k.new1))
                self.assertEqual((value("--parallel"), value("-c"), "-cb" in cmd), (str(n), str(16384 * n), True))
                self.assertEqual((value("--spec-draft-n-max"), value("--spec-type")),
                                 (str(depth), "draft-mtp") if depth else (None, None))


class TheManifest(unittest.TestCase):
    def run_one(self, k: VKit, arm: str, **env) -> dict:
        p = TP.run_held(self, k, timeout=300, **{"BENCH_ARMS": arm, "BENCH_ONLY_TAGS": k.tags(1)[0], **env})
        self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
        return manifest(k)

    def test_a_retrys_manifest_names_phase_v_its_sub_blocks_and_file(self):
        k = VKit({"p_hold": TP.HOLD})
        arm = VP.arm(3, "c4-off")
        man = self.run_one(k, arm, BENCH_BLOCK="5", BENCH_ONLY_TAGS=",".join(k.tags(4)))
        self.assertEqual((man.get("s_run"), man.get("v_run")), (True, True))
        self.assertEqual(man.get("s_sub_blocks"), sub_blocks())
        self.assertEqual((man.get("prompt_file"), man.get("prompt_file_sha256")), (V_FILE, VP.PROMPTS_SHA))
        self.assertEqual((man.get("arm_concurrency"), man.get("arm_think")), ({arm: 4}, {arm: False}))
        r = k.record(arm, 0)
        self.assertEqual((r.get("repeat"), r.get("block"), r.get("think"), r.get("concurrency")), (0, 5, False, 4))

    def test_phase_ss_manifest_does_not_name_phase_v(self):
        k = VKit()
        s_tag = json.loads((ROOT / TS.S_FILE).read_text(encoding="utf-8").splitlines()[0])["tag"]
        man = self.run_one(k, TS.ARMS[0], BENCH_V_RUN=None, BENCH_PROMPT_FILE_SHA=k.s_sha, BENCH_ONLY_TAGS=s_tag)
        self.assertIs(man.get("s_run"), True)
        self.assertNotIn("v_run", man)


class TheSquare(unittest.TestCase):
    """The twenty arms in the forty sub-blocks, end to end on the fake server, four prompts an arm-run, so an arm at
    four in flight can reach it."""

    @classmethod
    def setUpClass(cls):
        cls.k = VKit({"p_hold": TP.HOLD})
        try:
            cls.p, cls.unended = cls.k.run(timeout=900, BENCH_ARMS=",".join(ARMS), BENCH_REPEATS="8",
                                           BENCH_ORDER="williams", BENCH_SCHEDULE_SEED=str(VP.SEED),
                                           BENCH_ONLY_TAGS=",".join(cls.k.tags(4))), None
        except TP.FakeServerTimeout as e:  # a wait the runner left unended is the test's failure
            cls.p, cls.unended = None, TP.runners_failure(e)
            if cls.unended is None:
                raise

    def test_the_square_runs_in_its_sub_blocks_and_records_each_arms(self):
        k = self.k
        self.assertIsNone(self.unended, self.unended)
        self.assertEqual(self.p.returncode, 0, self.p.stdout[-1500:] + self.p.stderr[-1500:])
        done = json.loads((k.out / "RUN_COMPLETE.json").read_text())
        self.assertEqual((done.get("expected_arm_runs"), done.get("observed_arm_runs")), (144, 144))
        man = manifest(k)
        self.assertEqual((man.get("v_run"), man.get("repeats"), man.get("schedule_seed")), (True, 8, VP.SEED))
        self.assertEqual(man.get("schedule"), output_rows())
        records = sorted(f.name for f in k.out.glob("*__rep*.json"))
        self.assertEqual(records, sorted(f"{arm}__rep{s}.json" for arm in ARMS for s in range(SUBS[NAMED[arm][1]])))
        for arm in ARMS:
            depth, cond = NAMED[arm]
            for s in range(SUBS[cond]):
                r = k.record(arm, s)
                self.assertEqual((r.get("repeat"), r.get("concurrency"), r.get("think"), r.get("crashed")),
                                 (s, LEVEL[cond], THINKS[cond], []), (arm, s))


if __name__ == "__main__":
    unittest.main()
