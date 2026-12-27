"""Phase S's runner (bench/S_HARNESS.md): BENCH_S_RUN, the run's own prompt file and the load pilot's, the
sixteen arms on the new file alone, the sub-blocks and each record's index, each arm's argv, the load pilot's
collapse detector and the manifest.

No GPU and no real llama-server: the runner starts tests/fake_g_server.py in a copy of the repository, as
tests.test_phase_p does, with the new file as MODEL_TARGET and BENCH_ALT_MODEL alike, Phase S's prompt file
beside Phase H's. Every test that concerns the arms loops over all sixteen.
"""
from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path

import tests.test_phase_p as TP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import s_predictions as SP  # noqa: E402

TG = TP.TN.TG
RP = SP.R

ARMS = list(SP.ARMS)
NAMED = {SP.arm(d, c): (d, c) for c in SP.CONDITIONS for d in SP.KEYS}
S_FILE = SP.PROMPTS
H_FILE = "bench/prompts/h_prompts.jsonl"


def tearDownModule():
    TP.tearDownModule()


class SKit(TP.PKit):
    """tests.test_phase_p.PKit for Phase S: BENCH_S_RUN=on, the new file as the only model, and Phase S's
    prompt file in the copy. `prompts` and `tags` are the run's (Phase S's file), `h_prompts` the load pilot's."""

    def __init__(self, conf: dict | None = None):
        super().__init__(conf)
        shutil.copy(ROOT / S_FILE, self.repo / S_FILE)
        raw = (self.repo / S_FILE).read_bytes()
        self.h_sha, self.h_prompts = self.file_sha, self.prompts
        self.s_sha = TP.TN.TH.sha256_bytes(raw)
        self.prompts = [json.loads(x) for x in raw.decode().splitlines()]

    def env(self, **env) -> dict:
        s_run = str(env.get("BENCH_S_RUN", "on") or "").lower() == "on"
        pilot = env.get("BENCH_LOAD_PILOT") == "on"
        return super().env(**{"BENCH_S_RUN": "on", "MODEL_TARGET": str(self.new1),
                              "BENCH_ALT_MODEL": str(self.new1), "BENCH_ARMS": ARMS[0],
                              "BENCH_PROMPT_FILE_SHA": self.s_sha if s_run and not pilot else self.h_sha, **env})

    def h_tags(self, n: int) -> list[str]:
        return [p["tag"] for p in self.h_prompts][:n]


_CACHE = TG.Cached(lambda: SKit())


def kit() -> SKit:
    return _CACHE.kit()


def module():
    return _CACHE.value()


def loaded(case: unittest.TestCase, k: TP.PKit, **env):
    """k.load, the runner's refusal to load the test's failure."""
    try:
        return k.load(**env)
    except SystemExit as e:
        case.fail(f"the runner refused to load: {e}")


def of_s(problems: list[str]) -> list[str]:
    return [x for x in problems if x.startswith("BENCH_S_RUN=on: ")]


def manifest(k: TP.PKit) -> dict:
    return json.loads((k.out / "manifest.json").read_text())


def sub_blocks() -> list[dict]:
    """The registered sub-blocks as a manifest holds them."""
    return json.loads(json.dumps(SP.schedule()))


def output_rows() -> list[list[str]]:
    """analysis/s_predictions_output.md's table of sub-blocks, each super-block's three joined."""
    text = (ROOT / "analysis" / "s_predictions_output.md").read_text(encoding="utf-8")
    table = text.split("| super-block | condition | sub-block | arms, in order |\n", 1)[1]
    cells = [x.split("|") for x in table.split("\n\n", 1)[0].splitlines()[1:]]
    rows: dict[int, list[str]] = {}
    for c in cells:
        rows.setdefault(int(c[1]), []).extend(a.strip() for a in c[4].split(","))
    return [rows[s] for s in sorted(rows)]


# ------------------------------------------------------------------ the switch --
class TheSwitch(unittest.TestCase):
    def test_it_is_on_off_or_unset(self):
        for raw in ("yes", "1"):
            with self.subTest(raw=raw):
                kit().refused(self, f"BENCH_S_RUN={raw!r} is not on or off", BENCH_S_RUN=raw)
        for raw, want in ((None, False), ("", False), ("off", False), ("on", True), ("ON", True)):
            with self.subTest(raw=raw):
                self.assertIs(loaded(self, kit(), BENCH_S_RUN=raw).S_RUN, want)

    def test_it_needs_phase_ps_harness(self):
        for raw in (None, "off"):
            with self.subTest(p_run=raw):
                kit().refused(self, "BENCH_S_RUN=on is Phase S's, on Phase P's harness: it needs BENCH_P_RUN=on",
                              BENCH_P_RUN=raw)

    def test_it_is_not_phase_r_too(self):
        kit().refused(self, "BENCH_S_RUN=on and BENCH_R_RUN=on are two phases' runs: set one", BENCH_R_RUN="on")


# ------------------------------------------------------------------ the prompt file --
class ThePromptFile(unittest.TestCase):
    """The run reads Phase S's file and no other; the load pilot reads Phase H's and never Phase S's."""

    def test_the_run_reads_phase_ss_file_and_the_load_pilot_phase_hs(self):
        k = kit()
        self.assertEqual(k.s_sha, SP.PROMPTS_SHA)
        m = loaded(self, k)
        self.assertEqual((m.PROMPT_FILE_REL, m.H_FILE_SHA), (S_FILE, SP.PROMPTS_SHA))
        self.assertEqual([t for t, _, _ in m.PROMPTS], k.tags())
        self.assertEqual(len(m.PROMPTS), 100)
        m = loaded(self, k, BENCH_LOAD_PILOT="on", BENCH_P_PILOT_LONG=k.h_tags(3)[2])
        self.assertEqual((m.PROMPT_FILE_REL, m.H_FILE_SHA), (H_FILE, k.h_sha))
        self.assertEqual([t for t, _, _ in m.PROMPTS], k.h_tags(2))
        self.assertEqual(of_s(m.arm_problems(ARMS)), [])
        # without Phase S, the run reads Phase H's
        m = loaded(self, k, BENCH_S_RUN=None)
        self.assertEqual((m.PROMPT_FILE_REL, m.H_FILE_SHA), (H_FILE, k.h_sha))

    def test_the_run_refuses_another_sha256(self):
        k = kit()
        k.refused(self, f"{S_FILE} has sha256 {k.s_sha}, not the registered {k.h_sha}",
                  BENCH_PROMPT_FILE_SHA=k.h_sha)
        k.refused(self, f"BENCH_PROMPTS=h100 needs BENCH_PROMPT_FILE_SHA, the registered sha256 of {S_FILE}",
                  BENCH_PROMPT_FILE_SHA=None)
        # a file of another content whose sha256 the environment gives: Phase S's own is the registered one
        k = SKit()
        raw = (k.repo / S_FILE).read_bytes()
        (k.repo / S_FILE).write_bytes(raw[:raw.rindex(b"\n", 0, -1) + 1])
        other = TP.TN.TH.sha256_bytes((k.repo / S_FILE).read_bytes())
        m = loaded(self, k, BENCH_PROMPT_FILE_SHA=other)
        self.assertEqual(of_s(m.arm_problems(ARMS)), [
            f"BENCH_S_RUN=on: the run reads {S_FILE}, sha256 {SP.PROMPTS_SHA}, not a file of sha256 {other}"])

    def test_the_load_pilot_refuses_phase_ss_prompts(self):
        k = SKit()
        shutil.copy(k.repo / S_FILE, k.repo / H_FILE)          # Phase S's prompts where Phase H's should be
        m = loaded(self, k, BENCH_LOAD_PILOT="on", BENCH_PROMPT_FILE_SHA=k.s_sha,
                   BENCH_P_PILOT_LONG=k.tags(3)[2])
        why = (f"BENCH_S_RUN=on: a load pilot reads Phase H's file: no prompt of {S_FILE} reaches a server before "
               f"the run")
        self.assertEqual(of_s(m.arm_problems(ARMS)), [why])
        p = TP.run_held(self, k, BENCH_LOAD_PILOT="on", BENCH_PROMPT_FILE_SHA=k.s_sha,
                        BENCH_P_PILOT_LONG=k.tags(3)[2])
        self.assertNotEqual(p.returncode, 0, p.stdout[-1500:])
        self.assertIn(why, p.stdout + p.stderr)
        self.assertEqual((k.servers_started(), k.bodies()), (0, []))


# ------------------------------------------------------------------ refusals --
class TheRefusals(unittest.TestCase):
    def test_the_sixteen_arms_pass_together_and_one_at_a_time(self):
        m = module()
        self.assertEqual(len(ARMS), 16)
        self.assertEqual(m.arm_problems(ARMS), [])
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(m.arm_problems([arm]), [])

    def test_an_arm_that_is_not_one_of_the_sixteen_is_refused(self):
        m = module()
        for arm in ("spec-mtpe-n4-u4897f07-mtp1207", "baseline-u4897f07-mtp1207-c8",
                    "spec-mtpe-n2-u4897f07-mtp1207-c3", "spec-mtpe-n3-u4897f07-mtp1207-c8",
                    "spec-mtpe-n5-u4897f07-mtp1207-think0"):
            with self.subTest(arm=arm):
                self.assertIsNotNone(m.parse_arm(arm))
                self.assertIn(f"BENCH_S_RUN=on: {arm} is not one of Phase S's 16 arms", m.arm_problems([arm]))
        got = m.arm_problems(["no-such-arm"])
        self.assertTrue(got)
        self.assertEqual(of_s(got), [])

    def test_the_new_file_is_the_only_model(self):
        k = kit()
        m = loaded(self, k, MODEL_TARGET=str(k.old1))
        self.assertIn("BENCH_P_RUN=on: MODEL_TARGET and BENCH_ALT_MODEL both name Qwen4's file",
                      m.arm_problems(ARMS))


# ------------------------------------------------------------------ the schedule --
class TheSchedule(unittest.TestCase):
    def load(self, **env):
        return loaded(self, kit(), **{"BENCH_SCHEDULE_SEED": str(SP.SEED), **env})

    def build(self, m, arms: list[str], repeats: int, mode: str) -> list[list[str]]:
        try:
            return m.build_schedule(list(arms), repeats, mode)
        except SystemExit as e:
            self.fail(f"the schedule was refused: {e}")

    def test_a_row_is_a_super_block_of_the_registered_sub_blocks(self):
        rows = self.build(self.load(), ARMS, 8, "williams")
        self.assertEqual(rows, output_rows())
        self.assertEqual((len(rows), {len(r) for r in rows}), (8, {12}))
        for s, row in enumerate(rows):
            with self.subTest(super=s):
                conds = sorted({NAMED[a][1] for a in row})
                self.assertEqual(conds, sorted(("c2", "c4", "on" if s % 2 == 0 else "off")))

    def test_each_condition_is_balanced_over_its_sub_blocks(self):
        rows = self.build(self.load(), ARMS, 8, "williams")
        for cond in SP.CONDITIONS:
            names = {SP.arm(d, cond) for d in SP.KEYS}
            mine = [row[i:i + 4] for row in rows for i in (0, 4, 8) if row[i] in names]
            self.assertEqual(len(mine), SP.SUB_BLOCKS[cond], cond)
            self.assertEqual({frozenset(x) for x in mine}, {frozenset(names)}, cond)
            times = SP.SQUARES[cond]
            self.assertEqual(RP.balance(mine), {"positions": [times], "pairs": [times], "n_pairs": 12}, cond)

    def test_a_records_index_is_its_arms_sub_block(self):
        m = self.load()
        rows = self.build(m, ARMS, 8, "williams")
        got = {}
        for s, row in enumerate(rows):
            for arm in row:
                got.setdefault(arm, []).append(m.s_sub_block(arm, s))
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(sorted(got[arm]), list(range(SP.SUB_BLOCKS[NAMED[arm][1]])))
        for x in SP.schedule():
            for arm in x["arms"]:
                self.assertEqual(m.s_sub_block(arm, x["super"]), x["sub"])

    def test_the_positions_hold_every_arm_of_every_row(self):
        m = self.load()
        rows = self.build(m, ARMS, 8, "williams")
        try:
            got = m.position_counts(rows)
        except KeyError as e:
            self.fail(f"an arm of a later row is not counted: {e}")
        self.assertEqual(sorted(got), sorted(ARMS))
        self.assertEqual(sum(len(v) for v in got.values()), 96)
        self.assertFalse(m.is_position_balanced(got))

    def test_the_square_takes_the_registered_arms_order_repeats_and_seed(self):
        for what, arms, repeats, seed in (("another order", ARMS[::-1], 8, SP.SEED),
                                          ("an arm short", ARMS[:-1], 8, SP.SEED),
                                          ("seven super-blocks", ARMS, 7, SP.SEED),
                                          ("a row an arm", ARMS, 16, SP.SEED),
                                          ("another seed", ARMS, 8, SP.SEED - 1)):
            with self.subTest(what=what):
                m = self.load(BENCH_SCHEDULE_SEED=str(seed))
                with self.assertRaises(SystemExit) as e:
                    m.build_schedule(list(arms), repeats, "williams")
                self.assertIn("BENCH_S_RUN=on: the square is Phase S's 16 arms in the order ", str(e.exception))

    def test_a_retry_and_the_pilot_are_not_held_to_the_square(self):
        m = self.load()
        self.assertEqual(self.build(m, [ARMS[5]], 1, "cyclic"), [[ARMS[5]]])
        self.assertEqual(self.build(m, ARMS, 1, "cyclic"), [ARMS])

    def test_more_than_one_repeat_is_the_square(self):
        m = self.load()
        for mode, repeats in (("cyclic", 8), ("mirrored", 8), ("latin", 16), ("cyclic", 2)):
            with self.subTest(mode=mode, repeats=repeats):
                try:
                    got = m.build_schedule(list(ARMS), repeats, mode)
                except SystemExit as e:
                    self.assertIn("BENCH_S_RUN=on: more than one repeat is Phase S's square", str(e))
                else:
                    self.fail(f"{len(got)} unregistered rows were taken")
        other = self.load(BENCH_S_RUN=None)
        self.assertEqual(len(self.build(other, ARMS, 8, "cyclic")), 8)

    def test_without_s_the_square_is_the_runners(self):
        m = self.load(BENCH_S_RUN=None)
        with self.assertRaises(SystemExit) as e:
            m.build_schedule(list(ARMS), 8, "williams")
        self.assertIn("BENCH_ORDER=williams is one row per arm", str(e.exception))


# ------------------------------------------------------------------ each arm's argv --
class TheArgv(unittest.TestCase):
    def test_each_arms_file_level_and_depth(self):
        k, m = kit(), module()
        for arm in ARMS:
            with self.subTest(arm=arm):
                depth, cond = NAMED[arm]
                n = SP.LEVEL[cond]
                cmd = m.arm_server_cmd(arm)
                cmd = cmd[cmd.index(str(k.nserver)):]  # taskset's own -c is before the binary

                def value(flag: str) -> str | None:
                    return cmd[cmd.index(flag) + 1] if flag in cmd else None

                self.assertEqual(value("-m"), str(k.new1))
                self.assertEqual((value("--parallel"), value("-c"), "-cb" in cmd), (str(n), str(16384 * n), n > 1))
                self.assertEqual((value("--spec-draft-n-max"), value("--spec-draft-n-min"), value("--spec-type")),
                                 (str(depth), "1", "draft-mtp") if depth else (None, None, None))
                self.assertNotIn("-kvu", cmd)


# ------------------------------------------------------------------ the collapse detector --
class TheCollapse(unittest.TestCase):
    def test_the_load_pilots_rows_are_read_by_phase_rs_detector(self):
        # every draft accepted, or all but one in twenty, over more than 256 drafted tokens: Phase P's detector
        # calls a depth-1 response collapsed, Phase R's, which Phase S keeps, only from depth 2. The fake keeps
        # the pattern's sizes up to depth + 1, so each depth's first 600 tokens are nearly all accepted
        conf = {"max_tokens": 600, "stream": {"pattern": [4] * 400 + [3] * 20 + [2]}}
        arms = [SP.arm(d, "off") for d in SP.DEPTHS]
        for s_run, want in (("on", [None, "acceptance", "acceptance"]), (None, ["acceptance"] * 3)):
            with self.subTest(s_run=s_run):
                k = SKit(conf)
                env = {"BENCH_ARMS": ",".join(arms), "BENCH_LOAD_PILOT": "on", "BENCH_P_PILOT_LONG": k.h_tags(3)[2]}
                if s_run is None:  # Phase P's pilot
                    env.update(BENCH_S_RUN=None)
                p = TP.run_held(self, k, timeout=600, **env)
                self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
                for arm, rule in zip(arms, want):
                    rows = k.record(arm, 0)["rows"]
                    self.assertEqual([x.get("collapse") for x in rows], [rule, rule], arm)


# ------------------------------------------------------------------ the manifest and the run --
class TheManifest(unittest.TestCase):
    """One arm-run as a retry's invocation runs it, and one of Phase P's and of the load pilot's."""

    def run_one(self, k: SKit, arm: str, **env) -> dict:
        p = TP.run_held(self, k, timeout=300, **{"BENCH_ARMS": arm, "BENCH_ONLY_TAGS": k.tags(1)[0], **env})
        self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
        return manifest(k)

    def test_a_retrys_manifest_holds_the_registered_sub_blocks_and_the_runs_file(self):
        k = SKit()
        arm = SP.arm(3, "off")
        man = self.run_one(k, arm, BENCH_BLOCK="3")
        self.assertIs(man.get("s_run"), True)
        self.assertEqual(man.get("s_sub_blocks"), sub_blocks())
        self.assertEqual((man.get("prompt_file"), man.get("prompt_file_sha256")), (S_FILE, SP.PROMPTS_SHA))
        self.assertEqual(man.get("schedule"), [[arm]])
        self.assertEqual(man.get("ordering"), "cyclic rotation; NOT position-balanced and not claimed to be")
        self.assertEqual(man.get("arm_target"), {arm: str(k.new1)})
        r = k.record(arm, 0)
        self.assertEqual((r.get("repeat"), r.get("block")), (0, 3))

    def test_the_load_pilots_manifest_names_phase_hs_file(self):
        k = SKit()
        arm = SP.arm(1, "c2")
        p = TP.run_held(self, k, timeout=300, BENCH_ARMS=arm, BENCH_LOAD_PILOT="on",
                        BENCH_P_PILOT_LONG=k.h_tags(3)[2])
        self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
        man = manifest(k)
        self.assertEqual((man.get("s_run"), man.get("prompt_file"), man.get("prompt_file_sha256")),
                         (True, H_FILE, k.h_sha))
        sent = {next(x["content"] for x in b["messages"] if x["role"] == "user") for b in k.bodies()}
        self.assertFalse(sent & {p["user"] for p in k.prompts}, "a prompt of Phase S's reached a server")

    def test_phase_ps_manifest_has_neither_key(self):
        k = SKit()
        man = self.run_one(k, TP.ARMS[0], BENCH_S_RUN=None, BENCH_ONLY_TAGS=k.h_tags(1)[0])
        self.assertIs(man.get("p_run"), True)
        self.assertEqual({"s_run", "s_sub_blocks"} & set(man), set())
        self.assertEqual(man.get("prompt_file"), H_FILE)


class TheSquare(unittest.TestCase):
    """The sixteen arms in the 24 sub-blocks, end to end on the fake server, four prompts an arm-run, so an arm
    at four in flight can reach it: the fake holds the first requests until the server's slots are full."""

    @classmethod
    def setUpClass(cls):
        cls.k = SKit({"p_hold": TP.HOLD})
        try:
            cls.p, cls.unended = cls.k.run(timeout=580, BENCH_ARMS=",".join(ARMS), BENCH_REPEATS="8",
                                           BENCH_ORDER="williams", BENCH_SCHEDULE_SEED=str(SP.SEED),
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
        self.assertEqual((done.get("expected_arm_runs"), done.get("observed_arm_runs")), (96, 96))
        man = manifest(k)
        self.assertEqual((man.get("s_run"), man.get("repeats"), man.get("schedule_seed")), (True, 8, SP.SEED))
        self.assertEqual(man.get("schedule"), output_rows())
        self.assertEqual(man.get("s_sub_blocks"), sub_blocks())
        self.assertIs(man.get("schedule_is_position_balanced"), False)
        self.assertIn("balanced within each condition's sub-blocks, not within a repeat", man.get("ordering", ""))
        records = sorted(f.name for f in k.out.glob("*__rep*.json"))
        self.assertEqual(records, sorted(f"{arm}__rep{s}.json" for arm in ARMS
                                         for s in range(SP.SUB_BLOCKS[NAMED[arm][1]])))
        began = []
        for arm in ARMS:
            depth, cond = NAMED[arm]
            for s in range(SP.SUB_BLOCKS[cond]):
                r = k.record(arm, s)
                self.assertEqual((r.get("repeat"), r.get("block"), r.get("concurrency"), r.get("think"),
                                  r.get("crashed")), (s, None, SP.LEVEL[cond], cond != "off", []), (arm, s))
                self.assertEqual(r["argv"][r["argv"].index("-m") + 1], str(k.new1))
                log = r["servers"][0].get("server_log") or ""
                self.assertEqual(log.rsplit("/", 1)[-1], f"{arm}__rep{s}__s1.log", (arm, s))
                began.append((r["servers"][0]["t_start_unix"], arm, s))
        # the servers started in the sub-blocks' order, so the arm before each one's first is the manifest's
        order = [(arm, s) for _, arm, s in sorted(began)]
        for x in man.get("s_sub_blocks") or []:
            at = order.index((x["arms"][0], x["sub"]))
            self.assertEqual(order[at:at + 4], [(a, x["sub"]) for a in x["arms"]])
            self.assertEqual(order[at - 1][0] if at else None, x["after"])


if __name__ == "__main__":
    unittest.main()
