"""analysis/v_report.py on what the runner writes: a square of Phase V and a retry's arm-run against the fake build's
server, with the driver's files around them, loaded and judged with the real checks of each server, request and
manifest; and the run's gates and retries on edited copies. analysis/v_judge.py's rules are tests.test_v_judge's.

The square runs the first four prompts of each arm-run (four, so that an arm at four in flight reaches four); the one
field edited is only_tags, which a full run records as null.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import re
import shutil
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_v as TV

TP = TV.TP
TN = TP.TN
TG = TN.TG
ROOT = Path(__file__).resolve().parents[1]

import tests.test_s_report as TSR  # noqa: E402  (its env.txt and record helpers, on the shared sys.path)
import tests.test_v_judge as TVJ  # noqa: E402
import v_report as VR  # noqa: E402

SR, X, D, NR, VC, V, J = VR.SR, VR.X, TSR.D, TSR.NR, VR.VC, VR.V, VR.J
ARMS = list(TV.ARMS)
NAME = "v1_20270102_000000"
RETRIED = (V.arm(3, "c4"), 5)


def tearDownModule():
    TV.tearDownModule()


class VRKit:
    def __init__(self):
        self.k = k = TV.VKit({"max_tokens": 64, "p_hold": TP.HOLD})
        self.tags = [p["tag"] for p in k.prompts][:4]
        common = {"BENCH_ONLY_TAGS": ",".join(self.tags), "BENCH_SCHEDULE_SEED": str(V.SEED), "timeout": 900}
        self.proc = k.run(BENCH_ARMS=",".join(ARMS), BENCH_ORDER="williams", BENCH_REPEATS=str(V.SUB_BLOCKS),
                          **common)
        self.dir = k.t / "results" / NAME
        self.dir.mkdir(parents=True)
        shutil.move(str(k.out), str(self.dir / "sq1"))
        arm, s = RETRIED
        self.again = k.run(BENCH_ARMS=arm, BENCH_ORDER="cyclic", BENCH_REPEATS="1", BENCH_BLOCK=str(s), **common)
        shutil.move(str(k.out), str(self.dir / f"retry_{arm}_rep{s}"))
        self.man = json.loads((self.dir / "sq1" / "manifest.json").read_text())
        here = {"qwen4": k.new1, "qwen4-second": k.new2}
        self.files = [(m, path, TN.TM.sha_of(here[m]), here[m].stat().st_size) for m, path, _, _ in VC.VPL.files()]
        for f in self.dir.glob("*/manifest.json"):
            man = json.loads(f.read_text())
            man["only_tags"] = None
            f.write_text(json.dumps(man))
        self.cpus = {s.get("cpus_allowed") for f in self.dir.glob("*/*__rep*.json")
                     for s in json.loads(f.read_text())["servers"]}
        self.sha = "ab" * 20
        reg = {m: f"{path} sha256 {sha} ({size} bytes)" for m, path, sha, size in self.files}
        env = TSR.env_text()
        env = env.replace("run: s1  seed: 20261232", f"run: v1  seed: {V.SEED}")
        env = env.replace("/sload_20261228_000000", "/vload_20270102_000000")
        for head, model in (("new model file", "qwen4"), ("its second file", "qwen4-second")):
            env = re.sub(rf"^{head}: .*$", f"{head}: {reg[model]}", env, flags=re.M)
        env = env.replace(f"HEAD {TSR.COMMIT}  tree {TSR.TREE}", f"HEAD {k.nbuild['commit']}  tree {k.nbuild['tree']}")
        env = env.replace(f"sha256 {TSR.REC};", f"sha256 {k.nrec_sha};")
        env = env.replace(f"--expect-zeroed {TSR.ZG}", f"--expect-zeroed {self.man['offsets_zeroed']}")
        for f, text in (("env.txt", env), ("offsets.txt", TSR.OFFSETS), ("RUN_COMPLETE", "x\n"),
                        ("gpu_state_after.txt", TG.ZEROED_STATE), ("ACTIVITY.txt", "no activity found\n"),
                        ("kernel.log", "-- No entries --\n")):
            (self.dir / f).write_text(text)

    def patched(self):
        meta = SR.H.prompt_meta(SR.PROMPT_FILE)[1]
        s = contextlib.ExitStack()
        for obj, name, value in (
                (VC.VPL, "files", lambda *a: self.files), (D, "PORT", self.man["port"]),
                (SR.H, "CPUS", tuple(self.cpus)), (NR, "CLIENT_CPUS", self.man["client_cpus"]),
                (NR, "read_build", lambda: (self.k.nbuild, self.k.nrec_sha, None)),
                (SR.SC, "KERNEL_LOG_CMD", self.man["kernel_log_cmd"]), (SR.SC, "XID_WAIT_S", self.man["xid_wait_s"]),
                (VC.SC, "KERNEL_LOG_CMD", self.man["kernel_log_cmd"]), (VC.SC, "XID_WAIT_S", self.man["xid_wait_s"]),
                (SR.H, "prompt_meta", lambda *a, **k: (list(self.tags), {t: meta[t] for t in self.tags})),
                (SR, "committed_runs", lambda *a: []), (X, "earlier", lambda: {})):
            s.enter_context(mock.patch.object(obj, name, value))
        return s

    def copy(self) -> Path:
        d = TG.scratch() / "results" / NAME
        shutil.copytree(self.dir, d, symlinks=True)
        return d


_CACHE = TG.Cached(lambda: VRKit())


def edit_json(f: Path, fn) -> None:
    got = json.loads(f.read_text())
    fn(got)
    f.write_text(json.dumps(got))


def block(text: str, cond: str) -> str:
    """One condition's part of the decisions."""
    head = f"### {V.COND_TEXT[cond][0].upper()}{V.COND_TEXT[cond][1:]}"
    got = text.split(head, 1)[1]
    return got.split("\n### ", 1)[0]


class TheDecisionLines(unittest.TestCase):
    def test_borne_out_with_thinking_on_and_chosen_with_it_off(self):
        text = "\n".join(VR.decision_lines(J.judge(TVJ.make())))
        self.assertIn("- the rule gives depth 2", block(text, "c2"))
        self.assertIn("- the README's depth 2 is borne out here, and depth 2 was shown not more than 2 % slower "
                      "than depth 3", block(text, "c2"))
        self.assertIn("- these prompts chose it for two requests in flight with thinking off; the choice has not been "
                      "tested on others", block(text, "c2-off"))
        self.assertNotIn("borne out", block(text, "c2-off"))

    def test_not_borne_out_and_no_decision(self):
        text = "\n".join(VR.decision_lines(J.judge(TVJ.make(tokens={1: 1500, 2: 1510, 3: 1400}))))
        self.assertIn("- the rule gives depth 1", block(text, "c4"))
        self.assertIn("the README's depth 2 is not borne out here", block(text, "c4"))
        one, two = TVJ.AA["aa"]
        off_one, off_two = TVJ.AA["aa-off"]
        per = {**{(two, s): 1100 for s in range(4)}, **{(off_two, s): 1100 for s in range(4)}}
        text = "\n".join(VR.decision_lines(J.judge(TVJ.make(per_arm=per))))
        self.assertIn("- no decision: the README keeps its setting and says the new prompts did not decide it here "
                      "(the control with thinking on fails)", block(text, "c2"))
        self.assertIn("- no decision: the phase did not decide it (the control with thinking off fails)",
                      block(text, "c4-off"))


def table_rows(text: str, family: str) -> list[list[str]]:
    """The cells of the rows of one family's table in `family_lines`."""
    part = text.split(f"### Family {family}:", 1)[1].split("\n### ", 1)[0]
    return [[c.strip() for c in line.strip("|").split("|")] for line in part.splitlines()
            if re.match(r"\| (?:c2|c4)(?:-off)? \|", line)]


class TheSectionsOfTheReport(unittest.TestCase):
    def test_the_control_says_whether_each_mode_holds(self):
        text = "\n".join(VR.control_lines(J.judge(TVJ.make(per_arm={(TVJ.AA["aa"][1], s): 1100 for s in range(4)}))))
        self.assertIn("- thinking on: fails; ratio 1.1000 over 4 sub-blocks (1.1000, 1.1000, 1.1000, 1.1000)", text)
        self.assertIn("- thinking off: holds; ratio 1.0000 over 4 sub-blocks (1.0000, 1.0000, 1.0000, 1.0000)", text)

    def test_every_family_has_its_rows_and_verdicts(self):
        d = TVJ.make(tokens={1: 990})
        for r in TVJ.rows(d, V.arm(2, "c2"), 0):
            r["content"] = TVJ.LOOP
        text = "\n".join(VR.family_lines(J.judge(d)))
        e, lower, upper = (table_rows(text, f) for f in "ELU")
        self.assertEqual((len(e), len(lower), len(upper)), (12, 4, 4))
        by = {(r[0], r[1]): r for r in e + lower + upper}
        self.assertEqual(by[("c4", "depth 1 over no speculation")][2:],
                         ["0.9900", "0.9900 to 0.9900", "8", "7.0", "0.9900 (0.9900 to 0.9900) over 8",
                          "not shown faster, not shown by more than 1 %"])
        self.assertEqual(by[("c4", "depth 2 over no speculation")][7], "faster, by more than 1 %")
        self.assertEqual(by[("c2", "depth 2 over no speculation")][6], "1.5000 (1.5000 to 1.5000) over 7")
        self.assertEqual(by[("c4", "depth 1 over depth 2")][7], "depth 1 is shown more than 2 % slower than depth 2")

    def test_eligibility_is_not_read_where_a_depth_is_not_judged(self):
        text = "\n".join(VR.decision_lines(J.judge(TVJ.make(per_arm={(TVJ.AA["aa"][1], s): 1100 for s in range(4)}))))
        self.assertIn("- eligible: not read, as not every depth is judged against no speculation", block(text, "c2"))
        self.assertIn("- eligible: depth 1, depth 2, depth 3", block(text, "c2-off"))
        d = TVJ.make()
        d["crashes"] = TVJ.crashes(V.arm(3, "c4"), 6)
        self.assertIn("- eligible: depth 1, depth 2\n", block("\n".join(VR.decision_lines(J.judge(d))), "c4"))

    def test_a_request_not_counted_is_said_to_stay_in_the_rate(self):
        data = {"not_counted": [{"round": "sq1", "arm": "a", "block": 3, "tag": "t", "why": "w"}]}
        self.assertIn("- not counted per request, and still in its arm-run's rate: sq1 a sub-block 3 t: w",
                      VR.request_lines(data, {"reasoning": [("retry", "b", 1, "u")]}))
        self.assertIn("- reasoning text with thinking off: retry b sub-block 1 u",
                      VR.request_lines(data, {"reasoning": [("retry", "b", 1, "u")]}))


class TheEarlierRuns(unittest.TestCase):
    """The ratios of Phases S and R that the report sets beside this run's, from their committed records."""

    @classmethod
    def setUpClass(cls):
        cls.got = VR.X.earlier()
        cls.s = V.s_data()
        cls.judged = {(c["depths"], c["cond"]): c for c in V.SJ.judge(cls.s)["comparisons"] if c["cond"] in ("c2", "c4")}

    def test_phase_ss_figures_are_its_estimate_over_every_sub_block_and_its_judged_one(self):
        self.assertNotIn("why", self.got)
        self.assertEqual(len(self.got), 10)
        for (top, bottom, cond), x in self.got.items():
            with self.subTest(top=top, bottom=bottom, cond=cond):
                every, rest, n = x["S"]
                want = {y["name"]: y["g"] for y in V.stand_ins(top, bottom, cond)}
                self.assertAlmostEqual(every, want["S"], places=12)
                judged = self.judged[((top, bottom), cond)]
                self.assertEqual(n, len(judged["subs"]))
                if n >= 2:
                    self.assertAlmostEqual(rest, math.exp(judged["m"]), places=12)
                self.assertEqual(rest is None, n == 0)

    def test_phase_r_ran_three_of_the_comparisons(self):
        ran = {k for k, x in self.got.items() if x["R"] is not None}
        self.assertEqual(ran, {(t, b, c) for c in ("c2", "c4") for t, b in ((1, 0), (2, 0), (1, 2))})
        for top, bottom, cond in sorted(ran):
            with self.subTest(top=top, bottom=bottom, cond=cond):
                want = {y["name"]: y["g"] for y in V.stand_ins(top, bottom, cond)}
                self.assertAlmostEqual(self.got[(top, bottom, cond)]["R"][0], want["R"], places=12)
        # the blocks in which no MTP arm of the comparison repeats, counted apart from the code over Phase R's records
        # (its baseline repeated in two blocks at four in flight, which drop nothing)
        self.assertEqual({k: x["R"][2] for k, x in self.got.items() if x["R"]},
                         {(1, 0, "c2"): 5, (2, 0, "c2"): 8, (1, 2, "c2"): 5,
                          (1, 0, "c4"): 7, (2, 0, "c4"): 6, (1, 2, "c4"): 5})

    def test_the_table_puts_phase_s_then_phase_r(self):
        before = {(2, 0, "c2"): {"S": (1.1, 1.11, 3), "R": (1.3, None, 0)}}
        row = next(x for x in VR.X.beside(J.judge(TVJ.make()), before) if x.startswith("| c2 | depth 2 over no"))
        self.assertTrue(row.endswith("| 1.1000 (1.1100 over 3) | 1.3000 (none over 0) |"), row)


class TheRunnersSquare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kit = _CACHE.kit()

    def why(self, d: Path) -> list[str]:
        with self.kit.patched():
            data = SR.load(d)
            return SR.gates(d, data)

    def main(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with self.kit.patched(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = VR.main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_the_square_and_a_retry_load_with_no_reason_and_every_arm_run_counted(self):
        for proc in (self.kit.proc, self.kit.again):
            self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])
        with self.kit.patched():
            data = SR.load(self.kit.dir)
            why = SR.gates(self.kit.dir, data)
        self.assertEqual(why, [])
        self.assertEqual((data["material"], data["not_counted"]), ([], []))
        self.assertEqual((len(data["counted"]), len(data["tab"])), (144, 144 * 4))
        arm, s = RETRIED
        self.assertEqual(data["runs"][("retry", arm, s)]["why"], None)
        self.assertEqual(data["counted"][(arm, s)], "sq1")

    def test_the_driver_gets_no_retry_and_the_report_prints(self):
        rc1 = self.main("--retries", "1", str(self.kit.dir))
        rc2 = self.main("--retries", "2", str(self.kit.dir))
        self.assertEqual([(rc1[0], rc1[1]), (rc2[0], rc2[1])], [(0, ""), (0, "")], rc1[2] + rc2[2])
        rc, text, err = self.main(str(self.kit.dir))
        self.assertEqual(rc, 0, err[-2000:] + text[:3000])
        for want in ("## Verdicts", "## The control", "## The families", "### Thinking off, four requests in flight",
                     "## Predictions", "## Described, not judged", "- no repeated response"):
            self.assertIn(want, text)
        self.assertNotIn("Phase S's run", text)
        self.assertIn("no run had requests in flight with thinking off", text)
        self.assertEqual(len(re.findall(r"^\| (?:c2|c4|c2-off|c4-off) \| depth", text, re.M)) % 5, 0)

    def test_the_same_files_give_the_same_bytes(self):
        a = self.main(str(self.kit.dir))[1]
        self.assertEqual(self.main(str(self.kit.dir))[1], a)

    def test_nothing_is_printed_before_the_activity_is_read(self):
        d = self.kit.copy()
        (d / "ACTIVITY.txt").unlink()
        rc, text, err = self.main(str(d))
        self.assertEqual((rc, text), (1, ""))
        self.assertIn("has no ACTIVITY.txt", err)

    def test_each_record_the_gates_need_is_a_reason(self):
        for what, edit, why in (
                ("phase s's run name", lambda d: (d / "env.txt").write_text(
                    (d / "env.txt").read_text().replace("run: v1 ", "run: s1 ")), "env.txt names run 's1', not v1"),
                ("phase s's pilot", lambda d: (d / "env.txt").write_text(
                    (d / "env.txt").read_text().replace("/vload_", "/sload_")),
                 "env.txt records no passing control from a Phase V load pilot"),
                ("no v_run", lambda d: edit_json(d / "sq1" / "manifest.json", lambda m: m.pop("v_run")),
                 "sq1 manifest does not record a Phase V run (v_run)"),
                ("an arm-run missing", lambda d: (d / "sq1" / f"{V.aa_arm('aa', 1)}__rep2.json").unlink(),
                 "1 of the schedule's 144 arm-runs have no record"),
                ("no run complete", lambda d: (d / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE")):
            with self.subTest(what=what):
                d = self.kit.copy()
                edit(d)
                got = self.why(d)
                self.assertTrue([x for x in got if why in x], (why, got[:5]))

    def test_a_missing_arm_run_is_retried_by_its_name_and_sub_block(self):
        d = self.kit.copy()
        arm = V.aa_arm("aa-off", 2)
        (d / "sq1" / f"{arm}__rep3.json").unlink()
        rc, out, err = self.main("--retries", "1", str(d))
        self.assertEqual((rc, out), (0, f"{arm} 3\n"), err)

    def test_a_run_whose_control_failed_or_cannot_be_estimated_is_not_run_again(self):
        with self.kit.patched():
            data = SR.load(self.kit.dir)
            self.assertEqual(SR.gates(self.kit.dir, data), [])
            for held, final in (((True, True), False), ((False, True), True), ((True, None), True)):
                ctrl = {c: {"holds": h} for c, h in zip(V.AA_CONDITIONS, held)}
                with self.subTest(held=held), mock.patch.object(J, "control", lambda rate, ctrl=ctrl: ctrl):
                    self.assertIs(SR.not_run_again(self.kit.dir, data), final)

    def test_a_run_with_material_reasons_or_stopped_or_not_complete_may_run_again(self):
        with self.kit.patched():
            data = SR.load(self.kit.dir)
            SR.gates(self.kit.dir, data)
        failed = {c: {"holds": False} for c in V.AA_CONDITIONS}
        stopped = self.kit.copy()
        (stopped / "STOPPED.txt").write_text("x\n")
        open_ = self.kit.copy()
        (open_ / "RUN_COMPLETE").unlink()
        with self.kit.patched(), mock.patch.object(J, "control", lambda rate: failed):
            self.assertIs(SR.not_run_again(self.kit.dir, data), True)
            for what, d, material in (("material", self.kit.dir, ["the build is not the registered one"]),
                                      ("stopped", stopped, []), ("not complete", open_, [])):
                with self.subTest(what=what):
                    self.assertIs(SR.not_run_again(d, dict(data, material=material)), False)

    def test_a_gated_run_is_reported_and_exits_1(self):
        d = self.kit.copy()
        (d / "RUN_COMPLETE").unlink()
        rc, text, err = self.main(str(d))
        self.assertEqual(rc, 1, err[-2000:])
        self.assertIn("## No verdicts\n\n- the driver did not write RUN_COMPLETE", text)

    def test_the_reasons_phase_ss_report_words_are_phase_vs(self):
        got = SR.rerun_why("v1_20270103_000000", {"v1_20270102_000000": {"why": ["x"], "final": True}})
        self.assertIn("a control that failed or could not be estimated", " ".join(got))
        with self.kit.patched(), mock.patch.object(VC.VPL, "files", side_effect=V.R.Refused("no rows")):
            data = SR.load(self.kit.dir)
        self.assertIn("Phase V's model file cannot be read: no rows", data["material"])

    def test_the_phases_other_committed_runs_are_v1s_alone(self):
        root = TG.scratch()
        for name in (NAME, "s1_20270102_000000", "v1_20270103_000000"):
            (root / "results" / name / "sq1").mkdir(parents=True)
            (root / "results" / name / "sq1" / "x.json").write_text("{}")
        self.assertEqual([p.name for p in SR.committed_runs(root)], [NAME, "v1_20270103_000000"])


if __name__ == "__main__":
    unittest.main()
