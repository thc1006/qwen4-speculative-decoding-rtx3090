"""bench/v_control.py on a load pilot the runner wrote (bench/V_HARNESS.md): the pilot passes, and each thing
bench/v_control.py replaces in Phase S's control (the twenty arms and their names, the depths and the control's
baselines, the directory, the file names, the floors' sentence, env.txt's lines, the manifest's mark) is checked
both ways. Phase S's own tests (tests.test_s_control) hold the checks it takes unchanged. The runner runs on
tests/fake_g_server.py's Phase P behaviour with Phase V's file as the run's and Phase H's as the pilot's.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_v as TV

ROOT = Path(__file__).resolve().parents[1]
TP = TV.TP
TN = TP.TN
TG = TN.TG
VC = TN.TH._load(ROOT / "bench" / "v_control.py", "v_control_t")
SC = VC.SC
VP = VC.V
ARMS = list(TV.ARMS)
NAMED = TV.NAMED
DEPTH = {a: d for a, (d, _) in NAMED.items()}
LEVEL = {a: TV.LEVEL[c] for a, (_, c) in NAMED.items()}
THINK0 = [a for a, (_, c) in NAMED.items() if not TV.THINKS[c]]
MTP = [a for a in ARMS if DEPTH[a]]
FLOORS = {1: 0.341, 2: 0.256, 3: 0.191}
NAME = "vload_20270102_000000"


def tearDownModule():
    TV.tearDownModule()


class VPilotKit:
    """A Phase V load pilot the runner wrote into a pilot directory with the driver's files around it, and the
    patches that make the kit's build, file, port and CPUs the registered ones in the checks."""

    def __init__(self):
        self.k = TV.VKit({"max_tokens": 1100, "p_hold": TP.PILOT_HOLD, "stream": {"pattern": [2]}})
        self.t = self.k.t
        self.long = VC.VPL.pilot()
        self.proc = self.k.run(timeout=900, BENCH_LOAD_PILOT="on", BENCH_ARMS=",".join(ARMS),
                               BENCH_P_PILOT_LONG=",".join(self.long))
        self.dir = self.t / "results" / "pilot" / NAME
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / "v1"))
        self.sha = "cd" * 20
        k = self.k
        here = {"qwen4": k.new1, "qwen4-second": k.new2}
        self.files = [(m, path, TN.TM.sha_of(here[m]), here[m].stat().st_size) for m, path, _, _ in VC.VPL.files()]
        line = {m: f"{path} sha256 {sha} ({size} bytes)" for m, path, sha, size in self.files}
        (self.dir / "env.txt").write_text(
            "date: 2027-01-02T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-v1  client cpus: 8-10  sampler cpu: 11\n"
            f"new model file: {line['qwen4']}\n"
            f"its second file: {line['qwen4-second']}\n"
            "model check: checked: 2 files, 2 distinct, 20.0 s\n"
            f"Phase V pilot's further prompts: {','.join(self.long)}\n"
            "kernel log: read by sudo -n journalctl -k before the run\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(TG.ZGATE)}\n"
            f"git: {self.sha} 0 modified tracked files\n")
        (self.dir / "offsets.txt").write_text(TG.OFFSETS_TXT)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            (self.dir / f).write_text(TG.ZEROED_STATE)
        (self.dir / "RUN_COMPLETE").write_text("2027-01-02T10:00:00+08:00\n")
        for arm in ARMS:
            f = self.dir / "v1" / f"{arm}__rep0.json"
            if f.exists():
                r = json.loads(f.read_text())
                r["load_pilot"]["peak_mib"] = 23000
                f.write_text(json.dumps(r))
        man = json.loads((self.dir / "v1" / "manifest.json").read_text())
        self.port, self.client = man["port"], man["client_cpus"]
        self.cpus = {s.get("cpus_allowed") for a in ARMS for s in self.record(a)["servers"]} - {None}
        self.klog = (man["kernel_log_cmd"], man["xid_wait_s"])

    def record(self, arm: str, d: Path | None = None) -> dict:
        return json.loads(((d or self.dir) / "v1" / f"{arm}__rep0.json").read_text())

    def copy(self, root: Path | None = None, name: str = NAME) -> Path:
        d = (root or TG.scratch() / "results" / "pilot") / name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, fn) -> None:
        r = self.record(arm, d)
        fn(r)
        (d / "v1" / f"{arm}__rep0.json").write_text(json.dumps(r))

    def patched(self):
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(VC.VPL, "files", lambda: self.files))
        s.enter_context(mock.patch.object(SC.D, "PORT", self.port))
        s.enter_context(mock.patch.object(SC.H, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(SC.NR, "CLIENT_CPUS", self.client))
        s.enter_context(mock.patch.object(SC.NR, "read_build", lambda: (self.k.nbuild, self.k.nrec_sha, None)))
        s.enter_context(mock.patch.object(SC, "KERNEL_LOG_CMD", self.klog[0]))
        s.enter_context(mock.patch.object(SC, "XID_WAIT_S", self.klog[1]))
        return s

    def control(self, d: Path | None = None) -> dict:
        with self.patched():
            return VC.control(d or self.dir)

    def main(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with self.patched(), contextlib.redirect_stdout(buf):
            rc = VC.main(list(argv))
        return rc, buf.getvalue()


_CACHE = TG.Cached(lambda: VPilotKit())


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kit = _CACHE.kit()

    def verdict(self, edit, what: str) -> dict:
        d = self.kit.copy()
        edit(d)
        try:
            return self.kit.control(d)
        except Exception as e:  # noqa: BLE001 - a control that crashes has not refused the pilot
            self.fail(f"the control crashed instead of failing ({what}): {type(e).__name__}: {e}")

    def fails(self, edit, why: str, kind: str = "") -> None:
        """The edited pilot fails for `why`, a reason of `kind`: "final", "spends" or neither ("")."""
        v = self.verdict(edit, why)
        self.assertEqual(v["verdict"], "fail", why)
        got = [x for x in v["reasons"] if why in x]
        self.assertTrue(got, (why, v["reasons"]))
        for x in got:
            self.assertEqual((x in v["final"], x in v["spends"]), (kind == "final", kind == "spends"), x)

    def env(self, old: str, new: str):
        def edit(d):
            f = d / "env.txt"
            text = f.read_text()
            assert text.count(old) == 1, old
            f.write_text(text.replace(old, new))
        return edit

    def rows(self, arm, fn):
        return lambda d: self.kit.edit(d, arm, lambda r: [fn(x) for x in r["rows"]])

    def man(self, fn):
        def edit(d):
            f = d / "v1" / "manifest.json"
            m = json.loads(f.read_text())
            fn(m)
            f.write_text(json.dumps(m))
        return edit


class TheNames(unittest.TestCase):
    def test_each_arms_base_level_thinking_and_depth(self):
        self.assertEqual(VC.ARMS, tuple(ARMS))
        self.assertEqual(VC.DEPTH, DEPTH)
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual((VC.level(arm), VC.thinks(arm)), (LEVEL[arm], arm not in THINK0))
                self.assertEqual(VC.base(arm), VP.base_name(DEPTH[arm]))

    def test_the_shared_module_is_a_copy_of_its_own(self):
        other = TN.TH._load(ROOT / "bench" / "s_control.py", "s_control_again")
        self.assertEqual((len(other.ARMS), other.VERDICT, other.SUB), (16, "s_control.json", "s1"))
        self.assertEqual((len(SC.ARMS), SC.VERDICT, SC.SUB), (20, "v_control.json", "v1"))


class TheCleanPilot(Pilot):
    def test_it_passes_on_the_new_file_with_each_arms_depth(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stdout[-2000:] + self.kit.proc.stderr[-2000:])
        v = self.kit.control()
        self.assertEqual((v["verdict"], v["reasons"], v["final"], v["spends"]), ("pass", [], [], []))
        self.assertEqual(list(v["counts"]), ARMS)
        self.assertEqual(v["floors"], {str(d): f for d, f in FLOORS.items()})
        for arm in ARMS:
            with self.subTest(arm=arm):
                c = v["counts"][arm]
                self.assertEqual((c["answered"], c["level"], c["think"], c["instances"]),
                                 (2 + (20 if arm in MTP else 0), LEVEL[arm], arm not in THINK0, 1))


class TheReplacedChecks(Pilot):
    def test_the_floors_are_the_sections_and_the_planning_scripts(self):
        with self.kit.patched():
            floors, why = VC.registered_floors()
        self.assertEqual((floors, why), (FLOORS, None))
        for arm in MTP:
            with self.subTest(arm=arm):
                self.fails(self.rows(arm, lambda x: x.update(draft_n_accepted=0)),
                           f"{arm}: over its first two prompts it accepted 0 of", "spends")

    def test_env_txt_is_a_phase_v_pilots(self):
        for old, new, why in (
                ("pilot: load-v1 ", "pilot: load-s1 ", "env.txt does not record a Phase V load pilot"),
                ("Phase V pilot's further prompts:", "Phase S pilot's further prompts:",
                 "env.txt does not record bench/v_plan.py's further prompts"),
                ("new model file:", "old model file:", "env.txt records old model file, which Phase V does not run"),
                ("kernel log: read", "kernel log: not read", "env.txt does not record that the kernel log was read")):
            with self.subTest(why=why):
                self.fails(self.env(old, new), why)

    def test_the_manifest_is_a_phase_v_pilots(self):
        self.fails(self.man(lambda m: m.pop("v_run")), "v1/manifest.json does not record a Phase V run (v_run)")
        self.fails(self.man(lambda m: m.__setitem__("s_sub_blocks", [])),
                   "v1/manifest.json is not the registered pilot: ['s_sub_blocks']")
        self.fails(self.man(lambda m: m.__setitem__("arm_think", {})),
                   "v1/manifest.json is not the registered pilot: ['arm_think']")

    def test_thinking_off_reads_without_reasoning_in_each_of_its_arms(self):
        self.assertEqual(len(THINK0), 10)
        for arm in ARMS:
            with self.subTest(arm=arm):
                if arm in THINK0:
                    self.fails(self.rows(arm, lambda x: x.__setitem__("n_reasoning_chars", 5)),
                               "thinking off, its response carries reasoning text (5 characters)")
                else:
                    self.fails(self.rows(arm, lambda x: x.__setitem__("n_reasoning_chars", 0)),
                               "its response carries no reasoning text")

    def test_each_controls_name_is_checked_as_a_baseline_at_four(self):
        for arm in (VP.aa_arm(c, k) for c in VP.AA_CONDITIONS for k in (1, 2)):
            with self.subTest(arm=arm):
                self.fails(self.rows(arm, lambda x: x.__setitem__("draft_n", 3)),
                           f"{arm}: a baseline whose request drafted tokens")
                self.fails(self.rows(arm, lambda x: x.__setitem__("slot", 4)), "sent to slot")
                self.fails(lambda d, a=arm: (d / "v1" / f"{a}__rep0.json").unlink(), f"{arm}: no record")


class TheCommands(Pilot):
    def test_the_verdict_and_the_require_line_a_report_reads(self):
        d = self.kit.copy()
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        self.assertIn("Phase V load pilot", out)
        self.assertEqual(json.loads((d / "v_control.json").read_text())["verdict"], "pass")
        with mock.patch.object(VC.G, "pilot_commit_problems", lambda a, b: []):
            rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
            self.assertEqual(rc, 0, out)
            env = f"git: {self.kit.sha} 0 modified tracked files\npositive control: {out}"
            self.assertEqual(VC.report_problems(env), [])
        self.assertEqual(VC.report_problems("positive control: " + out.replace("vload_", "sload_")),
                         ["env.txt records no passing control from a Phase V load pilot"])

    def required(self, d: Path, sha: str | None = None) -> tuple[int, str]:
        with mock.patch.object(VC.G, "pilot_commit_problems", lambda a, b: []):
            return self.kit.main("--require", str(d), "--commit", sha or self.kit.sha)

    def passed(self, root: Path | None = None) -> Path:
        d = self.kit.copy(root)
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        return d

    def test_a_pilot_of_a_modified_tree_is_not_required(self):
        d = self.kit.copy()
        self.env(f"git: {self.kit.sha} 0 modified", f"git: {self.kit.sha} 1 modified")(d)
        self.kit.main(str(d))
        rc, out = self.required(d)
        self.assertEqual(rc, 1, out)
        self.assertIn("the pilot ran with 1 modified tracked files", out)

    def test_a_saved_verdict_the_records_no_longer_give_is_not_required(self):
        d = self.passed()
        self.kit.edit(d, ARMS[0], lambda r: r["load_pilot"].__setitem__("peak_mib", 23001))
        rc, out = self.required(d)
        self.assertEqual(rc, 1, out)
        self.assertIn("v_control.json is not what the records give now", out)

    def test_another_failed_pilot_beside_it_refuses_the_require(self):
        root = TG.scratch() / "results" / "pilot"
        d = self.passed(root)
        other = self.kit.copy(root, "vload_20270102_000001")
        self.env("pilot: load-v1 ", "pilot: load-s1 ")(other)
        rc, out = self.required(d)
        self.assertEqual(rc, 1, out)
        self.assertIn("vload_20270102_000001 failed and has no dated note of its cause", out)

    def test_the_runs_env_is_held_to_its_commit_and_a_clean_tree(self):
        line = f"positive control: pass /x/vload_20270102_000000 pilot commit {self.kit.sha} run commit "
        with mock.patch.object(VC.G, "pilot_commit_problems", lambda a, b: []):
            got = VC.report_problems(f"git: {self.kit.sha} 2 modified tracked files\n{line}{self.kit.sha}\n")
            self.assertEqual(got, ["env.txt records the run with 2 modified tracked files"])
            got = VC.report_problems(f"git: {self.kit.sha} 0 modified tracked files\n{line}{'ef' * 20}\n")
        self.assertEqual(got, [f"env.txt's control was required at commit {'ef' * 20}, the run's {self.kit.sha}"])

    def test_a_section_whose_floors_are_not_the_planning_scripts_has_none(self):
        text = VC.section()
        self.assertEqual(text.count("0.341 at depth 1"), 1)
        with self.kit.patched(), mock.patch.object(VC, "section", lambda: text.replace("0.341 at depth 1",
                                                                                      "0.340 at depth 1")):
            floors, why = VC.registered_floors()
        self.assertIsNone(floors)
        self.assertIn("Phase V's section gives the floors as", why)

    def test_a_failed_pilot_needs_its_note_and_only_vload_pilots_count(self):
        root = TG.scratch() / "results" / "pilot"
        d = self.kit.copy(root)
        self.env("pilot: load-v1 ", "pilot: load-s1 ")(d)
        shutil.copytree(d, root / "sload_20270102_000001")           # another phase's pilot: not read
        with self.kit.patched():
            why = SC.history(root)
        self.assertEqual(len(why), 1, why)
        self.assertIn(f"{NAME} failed and has no dated note", why[0])
        (d / "CAUSE.txt").write_text("date: 2027-01-02\nkind: fault\ncause: an env.txt line was edited\n")
        rc, out = self.kit.main("--may-pilot", str(root))
        self.assertEqual(rc, 0, out)


if __name__ == "__main__":
    unittest.main()
