"""Phase R's runner (bench/R_HARNESS.md): BENCH_R_RUN, the two files and the twelve arms, the refusals
that replace Phase P's and Phase I's, the square of sub-blocks, each arm's argv, the load pilot's collapse
detector and the manifest.

No GPU and no real llama-server: the runner starts tests/fake_g_server.py in a copy of the repository, as
tests.test_phase_p does, with the old file as MODEL_TARGET and the new one, of the same name and with the
same second split, as BENCH_ALT_MODEL. Every test that concerns the arms loops over all twelve.
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_p as TP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import r_predictions as RP  # noqa: E402

TG = TP.TN.TG

ARMS = list(RP.ARMS)
OLD = [RP.arm("old1", c) for c in RP.CONDITIONS]
DEPTH = {"base": 0, "old1": 1, "new1": 1, "new2": 2}
NAMED = {RP.arm(k, c): (k, c) for c in RP.CONDITIONS for k in RP.KEYS}


def tearDownModule():
    TP.tearDownModule()


class RKit(TP.PKit):
    """tests.test_phase_p.PKit for Phase R: BENCH_R_RUN=on, the old file as MODEL_TARGET and the new one as
    BENCH_ALT_MODEL (tests.test_phase_m.write_models: one name, the second split a hard link)."""

    def env(self, **env) -> dict:
        return super().env(**{"BENCH_R_RUN": "on", "MODEL_TARGET": str(self.old1),
                              "BENCH_ALT_MODEL": str(self.new1), "BENCH_ARMS": ARMS[0], **env})


_CACHE = TG.Cached(lambda: RKit())


def kit() -> RKit:
    return _CACHE.kit()


def module():
    return _CACHE.value()


def loaded(case: unittest.TestCase, k: TP.PKit, **env):
    """k.load, the runner's refusal to load the test's failure."""
    try:
        return k.load(**env)
    except SystemExit as e:
        case.fail(f"the runner refused to load: {e}")


def of_r(problems: list[str]) -> list[str]:
    return [x for x in problems if x.startswith("BENCH_R_RUN=on: ")]


def manifest(k: TP.PKit) -> dict:
    return json.loads((k.out / "manifest.json").read_text())


def sub_blocks() -> list[dict]:
    """The registered sub-blocks as a manifest holds them."""
    return json.loads(json.dumps(RP.schedule()))


def output_rows() -> list[list[str]]:
    """analysis/r_predictions_output.md's table of sub-blocks, each super-block's three joined."""
    text = (ROOT / "analysis" / "r_predictions_output.md").read_text(encoding="utf-8")
    table = text.split("| super-block | condition | sub-block | arms, in order | the arm before its first |\n", 1)[1]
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
                kit().refused(self, f"BENCH_R_RUN={raw!r} is not on or off", BENCH_R_RUN=raw)
        for raw, want in ((None, False), ("", False), ("off", False), ("on", True), ("ON", True)):
            with self.subTest(raw=raw):
                self.assertIs(loaded(self, kit(), BENCH_R_RUN=raw).R_RUN, want)

    def test_it_needs_phase_ps_harness(self):
        for raw in (None, "off"):
            with self.subTest(p_run=raw):
                kit().refused(self, "BENCH_R_RUN=on is Phase R's, on Phase P's harness: it needs BENCH_P_RUN=on",
                              BENCH_P_RUN=raw)


# ------------------------------------------------------------------ refusals --
class TheRefusals(unittest.TestCase):
    """Phase P's one file and Qwen4 arm, and Phase I's new file alone, each replaced by Phase R's own."""

    def test_the_twelve_arms_pass_together_and_one_at_a_time(self):
        m = module()
        self.assertEqual(m.arm_problems(ARMS), [])
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(m.arm_problems([arm]), [])

    def test_without_r_phase_ps_and_phase_is_refusals_stand(self):
        m = loaded(self, kit(), BENCH_R_RUN=None)
        got = m.arm_problems(ARMS)
        self.assertIn("BENCH_P_RUN=on: MODEL_TARGET and BENCH_ALT_MODEL both name Qwen4's file", got)
        for arm in OLD:
            self.assertIn(f"BENCH_P_RUN=on: {arm} is not Phase N's Qwen4 arm (ending -u4897f07-mtp1207) with a "
                          f"Phase P suffix", got)
        self.assertIn(f"BENCH_STREAM=on with BENCH_MODEL_SUFFIX runs the new file alone: {', '.join(sorted(OLD))} "
                      f"would load MODEL_TARGET", got)
        self.assertEqual(of_r(got), [])
        # on the one file Phase P runs, an arm without -mtp1207 is still not its arm
        m = loaded(self, kit(), BENCH_R_RUN=None, MODEL_TARGET=str(kit().new1))
        for arm in OLD:
            with self.subTest(arm=arm):
                self.assertIn(f"BENCH_P_RUN=on: {arm} is not Phase N's Qwen4 arm (ending -u4897f07-mtp1207) with a "
                              f"Phase P suffix", m.arm_problems([arm]))

    def test_two_files_of_one_name_with_one_second_split(self):
        k = RKit()
        first, second = k.new1.name, k.new2.name

        def pair(name: str, one: str = first, two: str = second, link: bool = True) -> Path:
            d = k.repo / "models" / name
            d.mkdir()
            (d / one).write_bytes(b"GGUF another first split\n")
            if link:
                os.link(k.old2, d / two)
            else:
                (d / two).write_bytes(k.old2.read_bytes())
            return d / one

        linked = k.repo / "models" / "linked"
        linked.mkdir()
        os.link(k.old1, linked / first)
        os.link(k.old2, linked / second)
        renamed = pair("renamed", "other-00001-of-00002.gguf", "other-00002-of-00002.gguf")
        copied = pair("copied", link=False)
        halved = pair("halved")
        (halved.parent / second).unlink()
        singles = []
        for d in ("single_old", "single_new"):
            (k.repo / "models" / d).mkdir()
            singles.append(k.repo / "models" / d / "m.gguf")
            singles[-1].write_bytes(f"GGUF {d}\n".encode())
        apart = ("BENCH_R_RUN=on: the new file's second split is not the old file's second split (one device and "
                 "inode)")
        one_file = ("BENCH_R_RUN=on: MODEL_TARGET is the old file and BENCH_ALT_MODEL the new one, and both are one "
                    "file, {}")
        cases = [("the same path", k.old1, k.old1, one_file.format(k.old1)),
                 ("a hard link", k.old1, linked / first, one_file.format(k.old1)),
                 ("another file name", k.old1, renamed,
                  f"BENCH_R_RUN=on: the old and new files do not share a file name: {k.old1} and {renamed}"),
                 ("a copy of the second split", k.old1, copied, apart),
                 ("one split each", singles[0], singles[1], apart)]
        for what, old, new, why in cases:
            with self.subTest(what=what):
                m = loaded(self, k, MODEL_TARGET=str(old), BENCH_ALT_MODEL=str(new))
                self.assertEqual(of_r(m.arm_problems(ARMS)), [why])
        m = loaded(self, k, BENCH_ALT_MODEL=str(halved))
        got = of_r(m.arm_problems(ARMS))
        self.assertEqual(len(got), 1, got)
        self.assertIn("BENCH_R_RUN=on: the old and new files cannot be compared: ", got[0])
        self.assertIn(str(halved.parent / second), got[0])
        self.assertEqual(of_r(loaded(self, k).arm_problems(ARMS)), [])

    def test_an_arm_that_is_not_one_of_the_twelve_is_refused(self):
        m = module()
        for arm in ("baseline-u4897f07-mtp1207-c8", "spec-mtpe-n3-u4897f07-mtp1207-c2",
                    "spec-mtpe-n3-u4897f07-mtp1207-think0", "baseline-u4897f07-think0",
                    "spec-mtpe-n2-u4897f07-think0", "spec-mtpe-n2-u4897f07-c4", "spec-mtpe-n2-u4897f07-mtp1207"):
            with self.subTest(arm=arm):
                self.assertIsNotNone(m.parse_arm(arm))
                self.assertIn(f"BENCH_R_RUN=on: {arm} is not one of Phase R's 12 arms", m.arm_problems([arm]))
        # a name that does not parse is the runner's unknown arm, and Phase R says nothing more of it
        got = m.arm_problems(["no-such-arm"])
        self.assertTrue(got)
        self.assertEqual(of_r(got), [])

    def test_only_the_old_file_arms_load_the_old_file(self):
        m = module()
        # an arm on the old file that the phase does not have meets Phase I's refusal in Phase R's form
        for arm in ("spec-mtpe-n2-u4897f07-think0", "baseline-u4897f07-c2", "spec-mtpe-n2-u4897f07-c4"):
            with self.subTest(arm=arm):
                self.assertIn(f"BENCH_STREAM=on with BENCH_MODEL_SUFFIX and BENCH_R_RUN=on loads the old file in "
                              f"Phase R's old-file arms alone: {arm} would load MODEL_TARGET", m.arm_problems([arm]))
        # each of the twelve on the other file is refused, both ways round
        for arm in ARMS:
            with self.subTest(arm=arm):
                wrong = str(kit().new1 if arm in OLD else kit().old1)
                with mock.patch.object(m, "arm_target", lambda _: wrong):
                    got = m.arm_problems([arm])
                self.assertIn(f"BENCH_R_RUN=on: {arm} would load {wrong}; an old-file arm loads MODEL_TARGET, every "
                              f"other arm BENCH_ALT_MODEL", got)

    def test_no_thinking_on_arm_runs_at_one_request_in_flight(self):
        m = module()
        stems = sorted({re.sub(r"-(think0|c[24])$", "", arm) for arm in ARMS})
        self.assertEqual(len(stems), 4)
        for arm in stems:
            with self.subTest(arm=arm):
                self.assertEqual((m.arm_thinks(arm), m.arm_concurrency(arm)), (True, 1))
                self.assertIn(f"BENCH_R_RUN=on: {arm} would think with one request in flight; Phase R runs thinking "
                              f"on only at two and four in flight", m.arm_problems([arm]))


# ------------------------------------------------------------------ the schedule --
class TheSchedule(unittest.TestCase):
    def load(self, **env):
        return loaded(self, kit(), **{"BENCH_SCHEDULE_SEED": str(RP.SEED), **env})

    def build(self, m, arms: list[str], repeats: int, mode: str) -> list[list[str]]:
        try:
            return m.build_schedule(list(arms), repeats, mode)
        except SystemExit as e:
            self.fail(f"the schedule was refused: {e}")

    def test_a_row_is_a_super_block_of_the_registered_sub_blocks(self):
        rows = self.build(self.load(), ARMS, 8, "williams")
        self.assertEqual(rows, output_rows())
        self.assertEqual((len(rows), {len(r) for r in rows}), (8, {12}))
        for row in rows:
            self.assertEqual(sorted(row), sorted(ARMS))
        # a row is a repeat, and its index is the sub-block of the three it holds
        for x in RP.schedule():
            at = rows[x["sub"]].index(x["arms"][0])
            self.assertEqual((at % 4, rows[x["sub"]][at:at + 4]), (0, x["arms"]))

    def test_each_condition_is_balanced_over_its_sub_blocks(self):
        rows = self.build(self.load(), ARMS, 8, "williams")
        for cond in RP.CONDITIONS:
            names = {RP.arm(k, cond) for k in RP.KEYS}
            mine = [row[i:i + 4] for row in rows for i in (0, 4, 8) if row[i] in names]
            self.assertEqual(len(mine), 8, cond)
            self.assertEqual({frozenset(x) for x in mine}, {frozenset(names)}, cond)
            self.assertEqual(RP.balance(mine), {"positions": [2], "pairs": [2], "n_pairs": 12}, cond)

    def test_the_square_takes_the_registered_arms_order_sub_blocks_and_seed(self):
        for what, arms, repeats, seed in (("another order", ARMS[::-1], 8, RP.SEED),
                                          ("an arm short", ARMS[:-1], 8, RP.SEED),
                                          ("seven sub-blocks", ARMS, 7, RP.SEED),
                                          ("a row an arm", ARMS, 12, RP.SEED),
                                          ("another seed", ARMS, 8, RP.SEED - 1)):
            with self.subTest(what=what):
                m = self.load(BENCH_SCHEDULE_SEED=str(seed))
                with self.assertRaises(SystemExit) as e:
                    m.build_schedule(list(arms), repeats, "williams")
                self.assertIn("BENCH_R_RUN=on: the square is Phase R's 12 arms in the order ", str(e.exception))

    def test_a_retry_and_the_pilot_are_not_held_to_the_square(self):
        m = self.load()
        self.assertEqual(self.build(m, [ARMS[5]], 1, "cyclic"), [[ARMS[5]]])
        self.assertEqual(self.build(m, ARMS, 1, "cyclic"), [ARMS])

    def test_more_than_one_repeat_is_the_square(self):
        m = self.load()
        for mode, repeats in (("cyclic", 8), ("mirrored", 8), ("latin", 12), ("cyclic", 2)):
            with self.subTest(mode=mode, repeats=repeats):
                try:
                    got = m.build_schedule(list(ARMS), repeats, mode)
                except SystemExit as e:
                    self.assertIn("BENCH_R_RUN=on: more than one repeat is Phase R's square", str(e))
                else:
                    self.fail(f"{len(got)} unregistered rows were taken")
        other = self.load(BENCH_R_RUN=None)
        self.assertEqual(len(self.build(other, ARMS, 8, "cyclic")), 8)

    def test_without_r_the_square_is_the_runners(self):
        m = self.load(BENCH_R_RUN=None)
        with self.assertRaises(SystemExit) as e:
            m.build_schedule(list(ARMS), 8, "williams")
        self.assertIn("BENCH_ORDER=williams is one row per arm", str(e.exception))


# ------------------------------------------------------------------ each arm's argv --
class TheArgv(unittest.TestCase):
    def test_each_arms_file_level_and_depth(self):
        k, m = kit(), module()
        cmds = {}
        for arm in ARMS:
            with self.subTest(arm=arm):
                key, cond = NAMED[arm]
                n, depth = RP.LEVEL[cond], DEPTH[key]
                cmd = m.arm_server_cmd(arm)
                cmds[arm] = cmd = cmd[cmd.index(str(k.nserver)):]  # taskset's own -c is before the binary

                def value(flag: str) -> str | None:
                    return cmd[cmd.index(flag) + 1] if flag in cmd else None

                self.assertEqual(value("-m"), str(k.old1 if key == "old1" else k.new1))
                self.assertEqual((value("--parallel"), value("-c"), "-cb" in cmd), (str(n), str(16384 * n), n > 1))
                self.assertEqual((value("--spec-draft-n-max"), value("--spec-draft-n-min"), value("--spec-type")),
                                 (str(depth), "1", "draft-mtp") if depth else (None, None, None))
                self.assertNotIn("-kvu", cmd)
        # an old-file arm differs from its new-file twin in -m alone
        for cond in RP.CONDITIONS:
            with self.subTest(cond=cond):
                old, new = cmds[RP.arm("old1", cond)], cmds[RP.arm("new1", cond)]
                self.assertEqual(len(old), len(new))
                self.assertEqual([(a, b) for a, b in zip(old, new) if a != b], [(str(k.old1), str(k.new1))])


# ------------------------------------------------------------------ the collapse detector --
def response(text: str, drafted: int = 0, accepted: int = 0) -> dict:
    timings = {"draft_n": drafted, "draft_n_accepted": accepted} if drafted else {}
    return {"content": text, "reasoning_content": "", "predicted_n": 400, "timings": timings}


class TheCollapse(unittest.TestCase):
    def test_the_synthetic_strings_in_every_arm(self):
        m = module()
        for x in RP.synthetic_strings():
            want = {"collapse": "repeat", "collapse_unit": x["unit"]} if x["fires"] \
                else {"collapse": None, "collapse_unit": None}
            for arm in ARMS:
                with self.subTest(u=x["u"], copies=x["copies"], arm=arm):
                    self.assertEqual(m.r_collapse_facts(arm, response(x["text"])), want)

    def test_the_acceptance_rule_from_depth_two_alone(self):
        m = module()
        for arm in ARMS:
            with self.subTest(arm=arm):
                got = m.r_collapse_facts(arm, response("no loop here", 400, 400))
                self.assertEqual(got, {"collapse": "acceptance" if DEPTH[NAMED[arm][0]] == 2 else None,
                                       "collapse_unit": None})

    def test_the_load_pilots_rows_are_read_by_the_phases_own_detector(self):
        # every draft accepted over more than 256 drafted tokens: Phase P's detector calls a depth-1
        # response collapsed, Phase R's does not
        conf = {"max_tokens": 600, "stream": {"pattern": [3] * 19 + [2]}}
        arms = [RP.arm(key, "off") for key in ("old1", "new1", "new2")]
        for r_run, mine, want in (("on", arms, [None, None, "acceptance"]),
                                  (None, arms[1:], ["acceptance", "acceptance"])):
            with self.subTest(r_run=r_run):
                k = RKit(conf)
                env = {"BENCH_ARMS": ",".join(mine), "BENCH_LOAD_PILOT": "on", "BENCH_P_PILOT_LONG": k.tags(3)[2]}
                if r_run is None:  # Phase P's pilot, on its one file
                    env.update(BENCH_R_RUN=None, MODEL_TARGET=str(k.new1))
                p = TP.run_held(self, k, timeout=600, **env)
                self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
                for arm, rule in zip(mine, want):
                    rows = k.record(arm, 0)["rows"]
                    self.assertEqual([x.get("collapse") for x in rows], [rule, rule], arm)


# ------------------------------------------------------------------ the manifest and the run --
class TheManifest(unittest.TestCase):
    """One arm-run as a retry's invocation runs it, and one of Phase P's."""

    def run_one(self, k: RKit, arm: str, **env) -> dict:
        p = k.run(timeout=300, BENCH_ARMS=arm, BENCH_ONLY_TAGS=k.tags(1)[0], **env)
        self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
        return manifest(k)

    def test_a_retrys_manifest_holds_the_registered_sub_blocks(self):
        k = RKit()
        man = self.run_one(k, OLD[0], BENCH_BLOCK="5")
        self.assertIs(man.get("r_run"), True)
        self.assertEqual(man.get("r_sub_blocks"), sub_blocks())
        self.assertIsNone(man.get("r_sub_blocks", [{}])[0].get("after", 0))
        self.assertEqual(man.get("schedule"), [[OLD[0]]])
        self.assertEqual(man.get("ordering"), "cyclic rotation; NOT position-balanced and not claimed to be")
        self.assertEqual(man.get("arm_target"), {OLD[0]: str(k.old1)})
        self.assertEqual(k.record(OLD[0], 0).get("block"), 5)

    def test_phase_ps_manifest_has_neither_key(self):
        k = RKit()
        man = self.run_one(k, TP.ARMS[0], BENCH_R_RUN=None, MODEL_TARGET=str(k.new1))
        self.assertIs(man.get("p_run"), True)
        self.assertEqual({"r_run", "r_sub_blocks"} & set(man), set())


class TheSquare(unittest.TestCase):
    """The twelve arms in the eight sub-blocks, end to end on the fake server, four prompts an arm-run, so an
    arm at four in flight can reach it: the fake holds the first requests until the server's slots are full."""

    @classmethod
    def setUpClass(cls):
        cls.k = RKit({"p_hold": TP.HOLD})
        try:
            cls.p, cls.unended = cls.k.run(timeout=580, BENCH_ARMS=",".join(ARMS), BENCH_REPEATS="8",
                                           BENCH_ORDER="williams", BENCH_SCHEDULE_SEED=str(RP.SEED),
                                           BENCH_ONLY_TAGS=",".join(cls.k.tags(4))), None
        except TP.FakeServerTimeout as e:  # a wait the runner left unended is the test's failure
            cls.p, cls.unended = None, TP.runners_failure(e)
            if cls.unended is None:
                raise

    def test_the_square_runs_in_its_sub_blocks_and_records_them(self):
        k = self.k
        self.assertIsNone(self.unended, self.unended)
        self.assertEqual(self.p.returncode, 0, self.p.stdout[-1500:] + self.p.stderr[-1500:])
        self.assertTrue((k.out / "RUN_COMPLETE.json").exists())
        man = manifest(k)
        self.assertEqual((man.get("r_run"), man.get("repeats"), man.get("schedule_seed")), (True, 8, RP.SEED))
        self.assertEqual(man.get("schedule"), output_rows())
        self.assertEqual(man.get("r_sub_blocks"), sub_blocks())
        self.assertIn("balanced within each condition's sub-blocks, not within a repeat", man.get("ordering", ""))
        self.assertEqual(man.get("arm_target"), {a: str(k.old1 if a in OLD else k.new1) for a in ARMS})
        old, new = man.get("target_files") or [], man.get("alt_target_files") or []
        self.assertEqual(([x.get("path") for x in old], [x.get("path") for x in new]),
                         ([str(k.old1), str(k.old2)], [str(k.new1), str(k.new2)]))
        self.assertNotEqual(old[0].get("sha256"), new[0].get("sha256"))
        self.assertEqual(old[1].get("sha256"), new[1].get("sha256"))
        began = []
        for arm in ARMS:
            for s in range(8):
                r = k.record(arm, s)
                key, cond = NAMED[arm]
                self.assertEqual((r.get("repeat"), r.get("concurrency"), r.get("think"), r.get("crashed")),
                                 (s, RP.LEVEL[cond], cond != "off", []), (arm, s))
                self.assertEqual(r["argv"][r["argv"].index("-m") + 1], str(k.old1 if key == "old1" else k.new1))
                began.append((r["servers"][0]["t_start_unix"], arm, s))
        # the servers started in the sub-blocks' order, so the arm before each one's first is the manifest's
        order = [(arm, s) for _, arm, s in sorted(began)]
        for x in man.get("r_sub_blocks") or []:
            at = order.index((x["arms"][0], x["sub"]))
            self.assertEqual(order[at:at + 4], [(a, x["sub"]) for a in x["arms"]])
            self.assertEqual(order[at - 1][0] if at else None, x["after"])


if __name__ == "__main__":
    unittest.main()
