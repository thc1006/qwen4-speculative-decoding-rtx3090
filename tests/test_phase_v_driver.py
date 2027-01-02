"""bench/run_d.sh's Phase V: D_RUN=v1 and D_PILOT=load-v1 (bench/V_HARNESS.md).

The driver runs in tests.test_phase_s_driver.SDKit's copy of the repository, its runner and its stand-ins, with
Phase V's prompt file and planning output beside Phase S's. The stand-in for python3 answers for Phase V's control,
report and prompt check and for the two parts of bench/v_plan.py that read the committed records; bench/v_plan.py's
files and blocks, bench/d_argv_check.py --v1, and, where a case says so, bench/v_control.py and analysis/v_report.py
run as they are.
"""
from __future__ import annotations

import contextlib
import functools
import shutil
import subprocess
import unittest
import unittest.mock
from pathlib import Path

import tests.test_phase_s_driver as TPSD

TN = TPSD.TN
ROOT = Path(__file__).resolve().parents[1]
VPL = TN.TH._load(ROOT / "bench" / "v_plan.py", "v_plan_drv_t")
V = VPL.V
NP = TN.NP

ARMS = list(V.ARMS + V.AA_ARMS)
AA1, C2, C4 = V.aa_arm("aa", 1), V.arm(1, "c2"), V.arm(2, "c4")
C2_OFF = V.arm(3, "c2-off")
PREREG = TPSD.PREREG
REGISTERED = TPSD.REGISTERED
OLD_PILOT = "vload_20000101_000000"

V_CASES = '''  bench/v_plan.py) case "$2" in
      constants) cat "@STATE@/v_constants"; exit ;;
      pilot) cat "@STATE@/v_pilot"; exit ;;
    esac ;;
  bench/v_prompts.py) echo "v_prompts $*" >> "@STATE@/vprompts.log"
    [ -e "@STATE@/vprompts_fail" ] && { echo "line 7 differs"; exit 1; }; echo "same: 100 prompts"; exit 0 ;;
  bench/v_control.py) echo "v_control $*" >> "@STATE@/vcontrol.log"
    [ -e "@STATE@/vcontrol_real" ] && exec /usr/bin/python3 "$@"
    if [ "$2" = --may-pilot ]; then
      [ -e "@STATE@/vmaypilot_fail" ] && { echo "refused: the one further pilot is used"; exit 1; }; echo pass; exit 0
    fi
    [ -e "@STATE@/vcontrol_fail" ] && { echo "refused: the control fails"; exit 1; }
    echo "pass $3 pilot commit $5 run commit $5"; exit 0 ;;
  analysis/v_report.py) echo "v_report $*" >> "@STATE@/vreport.log"
    [ -e "@STATE@/vreport_real" ] && exec /usr/bin/python3 "$@"
    cat "@STATE@/retries_$3" 2>/dev/null
    [ -e "@STATE@/vreport_rc_$3" ] && { echo "no retries: one reason keeps half" >&2; exit "$(cat "@STATE@/vreport_rc_$3")"; }
    exit 0 ;;
'''
V_PY_STUB = TPSD.S_PY_STUB.replace("  bench/m_models.py)", V_CASES + "  bench/m_models.py)", 1)
assert V_PY_STUB != TPSD.S_PY_STUB


def tearDownModule():
    TPSD.tearDownModule()


@functools.cache
def planned(what: str) -> str:
    """bench/v_plan.py `what` of this repository, once a module: its constants and the pilot's prompts read the
    committed records, which a kit does not hold."""
    p = subprocess.run([TN.PY, str(ROOT / "bench" / "v_plan.py"), what], cwd=ROOT, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return p.stdout


class VDKit(TPSD.SDKit):
    def __init__(self):
        super().__init__()
        repo = self.repo
        for rel in ("analysis/v_predictions_output.md", V.PROMPTS):
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, repo / rel)
        (self.state / "v_constants").write_text(planned("constants"))
        (self.state / "v_pilot").write_text(planned("pilot"))
        (self.bin / "python3").write_text(V_PY_STUB.replace("@STATE@", str(self.state)))
        (repo / "results" / "pilot" / OLD_PILOT).mkdir(parents=True)
        self.commit("phase v")

    def constant(self, name: str, value: str) -> None:
        f = self.state / "v_constants"
        lines = f.read_text().splitlines(keepends=True)
        at = [i for i, x in enumerate(lines) if x.startswith(f"{name}=")]
        assert len(at) == 1, name
        lines[at[0]] = f"{name}={value}\n"
        f.write_text("".join(lines))


class Driving(TPSD.Driving):
    """What bench/run_d.sh runs for D_RUN=v1 and D_PILOT=load-v1, and what it refuses: the classes below."""

    RUN = "v1"
    PILOT = {"D_RUN": None, "D_PILOT": "load-v1"}
    BOTH = ({}, PILOT)

    def each(self, setup, why, envs=BOTH):
        for env in envs:
            with self.subTest(why=why, env=env):
                k = VDKit()
                setup(k)
                p, out = self.drive(k, **env)
                self.refused(k, p, out, why)

    def env_lines(self, k: VDKit, envtxt: str) -> None:
        for head, model, path in (("new model file", "qwen4", k.new1), ("its second file", "qwen4-second", k.new2)):
            sha, size = REGISTERED[model]
            self.assertIn(f"\n{head}: {path.relative_to(k.repo)} sha256 {sha} ({size} bytes)\n", envtxt)
        self.assertIn("\nmodel check: checked: 2 files, 2 distinct, ", envtxt)
        self.assertIn("\nkernel log: read by sudo -n journalctl -k before the run\n", envtxt)
        self.assertRegex(envtxt, rf"(?m)^Phase V plan: SEED={V.SEED} ")
        self.assertRegex(envtxt, rf"(?m)^git: {k.commit_sha()} 0 modified tracked files$")
        self.assertIn("\noffsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2105, 9501 MHz)\n",
                      envtxt)
        self.assertNotIn("Phase S", envtxt)


class TheDriverRunsV1(Driving):
    def test_v1_runs_the_square_and_whole_arm_run_retries(self):
        k = VDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        # the control's names have sub-blocks 0 to 3, a condition's arms 0 to 7
        first = f"{AA1} 3\n{C4} 7\n"
        p, out = self.drive(k, retries={"1": first, "2": f"{C2_OFF} 7\n"})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("v1_"), out.name)
        self.assertEqual(out.parent, k.repo / "results")
        self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
        self.restored(k, p, out)
        dirs = ("sq1", f"retry_{AA1}_rep3", f"retry_{C4}_rep7", f"retry2_{C2_OFF}_rep7")
        self.assertEqual(k.runs_log(), "".join(f"{d} complete\n" for d in dirs))
        for d in dirs:
            e = k.runner_env(d)
            self.common(e, k, V.PROMPTS_SHA)
            self.assertEqual(e.get("BENCH_V_RUN"), "on", d)
            self.assertNotIn("BENCH_LOAD_PILOT", e)
            self.assertNotIn("BENCH_P_PILOT_LONG", e)
        sq = k.runner_env("sq1")
        self.assertEqual(tuple(sq.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER",
                                                   "BENCH_SCHEDULE_SEED")),
                         (",".join(ARMS), "8", "williams", str(V.SEED)))
        for d, arm, sub in ((dirs[1], AA1, "3"), (dirs[2], C4, "7"), (dirs[3], C2_OFF, "7")):
            e = k.runner_env(d)
            self.assertEqual(tuple(e.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_BLOCK")),
                             (arm, "1", "cyclic", sub), d)
        self.assertEqual(k.log("vreport.log"), [f"v_report analysis/v_report.py --retries {n} {out}" for n in (1, 2)])
        self.assertEqual(k.log("vcontrol.log"),
                         [f"v_control bench/v_control.py --require {k.repo}/results/pilot/{OLD_PILOT} "
                          f"--commit {k.commit_sha()}"])
        self.assertEqual(k.log("vprompts.log"), ["v_prompts bench/v_prompts.py check --offline"])
        for other in ("sreport.log", "scontrol.log", "sprompts.log", "rreport.log", "rcontrol.log"):
            self.assertFalse((k.state / other).exists(), other)
        args = []
        for model, path in (("qwen4", k.new1), ("qwen4-second", k.new2)):
            args += ["--file", str(path), REGISTERED[model][0], str(REGISTERED[model][1])]
        self.assertEqual(k.log("mmodels.log"), [" ".join(["m_models", "bench/m_models.py", *args])])
        envtxt = (out / "env.txt").read_text()
        self.env_lines(k, envtxt)
        self.assertIn(f"\nrun: v1  seed: {V.SEED}  arms: {','.join(ARMS)}\n", envtxt)
        self.assertIn(f"  prompt file sha256: {V.PROMPTS_SHA}\n", envtxt)
        self.assertIn(f"\npositive control: pass {k.repo}/results/pilot/{OLD_PILOT} pilot commit {k.commit_sha()} run "
                      f"commit {k.commit_sha()}\n", envtxt)
        self.assertNotIn("further prompts", envtxt)
        self.assertIn("20 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertEqual((out / "v_blocks.txt").read_text().splitlines(),
                         [f"{i} {','.join(row)}" for i, row in enumerate(VPL.blocks(), 1)])
        self.report_reads_it(k, out)

    def report_reads_it(self, k: VDKit, out: Path) -> None:
        """analysis/v_report.py's checks of the driver's files find nothing, the runner's records given as whole."""
        VR = TN.TH._load(ROOT / "analysis" / "v_report.py", "v_report_drv_t")
        SR = VR.SR
        (out / "ACTIVITY.txt").write_text("no activity found\n")
        data = {"problems": [], "material": [], "man": {"offsets_zeroed": "2105,9501"},
                "build": {"commit": NP.BUILD_COMMIT, "tree": TN.REAL_TREE},
                "records": {("sq1", a, s): {} for a in ARMS for s in SR.subs(a)}}
        with contextlib.ExitStack() as patches:
            for obj, name, value in ((SR.NR, "read_build", lambda: (None, k.nrec_sha, None)),
                                     (SR.SPL, "files", lambda *a: VPL.files(PREREG)),
                                     (SR, "one_reason", lambda data: None)):
                patches.enter_context(unittest.mock.patch.object(obj, name, value))
            self.assertEqual(SR.gates(out, data), [])

    def test_the_load_pilot_runs_the_twenty_arms_once_with_the_further_prompts(self):
        k = VDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        p, out = self.drive(k, **self.PILOT)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("vload_"), out.name)
        self.assertEqual(out.parent, k.repo / "results" / "pilot")
        self.restored(k, p, out)
        self.assertEqual(k.runs_log(), "v1 complete\n")
        e = k.runner_env("v1")
        self.common(e, k, k.file_sha)
        self.assertEqual(e.get("BENCH_V_RUN"), "on")
        further = planned("pilot").strip()
        self.assertEqual(tuple(e.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_LOAD_PILOT",
                                                  "BENCH_P_PILOT_LONG")),
                         (",".join(ARMS), "1", "cyclic", "on", further))
        self.assertNotIn("BENCH_SCHEDULE_SEED", e)
        self.assertEqual(k.log("vcontrol.log"), [f"v_control bench/v_control.py --may-pilot {k.repo}/results/pilot"])
        self.assertFalse((k.state / "vreport.log").exists())
        envtxt = (out / "env.txt").read_text()
        self.env_lines(k, envtxt)
        self.assertRegex(envtxt, r"(?m)^pilot: load-v1 ")
        self.assertIn(f"\nPhase V pilot's further prompts: {further}\n", envtxt)
        self.assertNotIn("positive control:", envtxt)
        self.assertIn("20 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertEqual(len((out / "v_blocks.txt").read_text().splitlines()), 40)
        # the control's own checks of a pilot's env.txt find nothing
        VC = TN.TH._load(ROOT / "bench" / "v_control.py", "v_control_drv_t")
        self.assertEqual(VC.env_problems(envtxt, VPL.files(PREREG), further.split(",")), [])

    def test_the_mode_names(self):
        k = VDKit()
        p, out = self.drive(k, D_PILOT="load-v1")
        self.refused(k, p, out, "D_PILOT=load-v1 is a pilot of its own; unset D_RUN")


class TheDriverHoldsV1ToThePlan(Driving):
    def test_the_arms_and_the_super_blocks_are_v_predictions(self):
        line = f"  v1) ARMS={','.join(ARMS)}\n      REPEATS={V.SUB_BLOCKS} ;;"
        self.assertEqual((ROOT / "bench" / "run_d.sh").read_text().count(line), 1)
        for new in (line.replace(",".join(ARMS), ",".join(ARMS[::-1])),
                    line.replace(f"REPEATS={V.SUB_BLOCKS}", "REPEATS=4")):
            with self.subTest(new=new[:40]):
                k = VDKit()
                k.edit("bench/run_d.sh", line, new)
                p, out = self.drive(k)
                self.refused(k, p, out, "v1's arms and super-blocks here are not analysis/v_predictions.py's")

    def test_the_seed_is_the_plans_and_no_other(self):
        k = VDKit()
        k.constant("SEED", "17")
        p, out = self.drive(k, SEED="5")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_SCHEDULE_SEED"], "17")
        k = VDKit()
        k.constant("SEED", "x")
        p, out = self.drive(k)
        self.refused(k, p, out, "bench/v_plan.py gives no seed for v1: 'x'")

    def test_the_hang_the_build_and_the_prompt_file(self):
        self.assertNotIn("is a hang", TPSD.section(PREREG, "V"))
        self.each(lambda k: k.constant("HANG_S", "150"),
                  "Phase R's section gives the hang as 120 s, analysis/v_predictions.py as 150")
        self.each(lambda k: k.constant("BIN_SUFFIX", "-u0000000"), "Phase V's build is not Phase N's: -u0000000 ")
        line = f"`bench/prompts/v_prompts.jsonl` (sha256 `{V.PROMPTS_SHA}`)"
        self.assertEqual(" ".join(TPSD.section(PREREG, "V").split()).count(line), 1)
        self.each(lambda k: k.edit_section("V", line, "the prompt file"),
                  "Phase V's section gives its prompt file's sha256 0 times, not once", envs=({},))
        self.each(lambda k: k.constant("PROMPTS_SHA", "0" * 64),
                  f"Phase V's section gives the prompt file's sha256 as {V.PROMPTS_SHA}, "
                  f"analysis/v_predictions.py as {'0' * 64}", envs=({},))

    def test_a_plan_or_a_section_that_cannot_be_read_refuses(self):
        def no_section(k):
            f = k.repo / "PREREGISTRATION.md"
            f.write_text(f.read_text().replace(TPSD.section(f.read_text(), "V"), ""))
            k.commit("no phase v")

        self.each(no_section, "PREREGISTRATION.md has no `## Phase V:` section")
        self.each(lambda k: (k.state / "v_constants").unlink(), "state/v_constants: No such file")
        self.each(lambda k: (k.state / "v_pilot").unlink(), "state/v_pilot: No such file")
        self.each(lambda k: k.edit_section("V", "The model is the new file of", "The model is the old file of"),
                  "REFUSED: bench/v_plan.py: REFUSED: Phase V's sentence naming the model file")


class TheDriverChecksBeforeV1(Driving):
    def test_the_prompts_and_the_kernel_log_are_checked_before_anything(self):
        self.each(lambda k: (k.state / "vprompts_fail").write_text(""),
                  "python3 bench/v_prompts.py check --offline fails: line 7 differs")
        self.each(lambda k: (k.state / "klog_fail").write_text(""),
                  "the kernel log cannot be read (sudo -n journalctl -k): Phase V classes a crash from it")

    def test_other_sub_blocks_than_the_planning_outputs_refuse(self):
        def another(k):
            f = k.repo / "analysis" / "v_predictions_output.md"
            lines = f.read_text().splitlines()
            at = lines.index(VPL.SPL.SCHEDULE_HEAD) + 2
            lines[at], lines[at + 1] = lines[at + 1], lines[at]
            f.write_text("\n".join(lines) + "\n")
            k.commit("another order")
        self.each(another, "Phase V's sub-blocks are not the registered ones: REFUSED: the run order")

    def test_another_argv_than_phase_vs_refuses(self):
        def depth_three(k):
            f = k.repo / "bench" / "retest_runner.py"
            f.write_text(f.read_text() + "\n\n_as_built = arm_server_cmd\n\n\ndef arm_server_cmd(arm, *a, **kw):\n"
                         "    got = _as_built(arm, *a, **kw)\n"
                         f"    return got + [\"--no-mmap\"] if arm == {C2_OFF!r} else got\n")
            k.commit("another argv")
        self.each(depth_three, "an arm's server argv is not the one Phase V registers: ")


class TheDriverAdmitsV1(Driving):
    def test_v1_needs_a_passing_control_of_this_clean_commit_from_a_v_pilot(self):
        k = VDKit()
        (k.state / "vcontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the load pilot's control does not let Phase V run: refused: the control fails")
        # Phase S's load pilot does not admit Phase V's run
        k = VDKit()
        (k.repo / "results" / "pilot" / OLD_PILOT).rmdir()
        self.assertTrue((k.repo / "results" / "pilot" / TPSD.OLD_PILOT).is_dir())
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase V load pilot: run D_PILOT=load-v1 and bench/v_control.py on it first")
        k = VDKit()
        k.edit("PREREGISTRATION.md", "## Phase V:", "\n## Phase V:", commit=False)
        p, out = self.drive(k)
        self.refused(k, p, out, "tracked files are modified: the control's commit would not describe this tree")

    def test_the_load_pilot_is_refused_when_none_may_run(self):
        k = VDKit()
        (k.state / "vmaypilot_fail").write_text("")
        p, out = self.drive(k, **self.PILOT)
        self.refused(k, p, out, "no further Phase V load pilot may run: refused: the one further pilot is used")
        k = VDKit()
        k.edit("PREREGISTRATION.md", "## Phase V:", "\n## Phase V:", commit=False)
        p, out = self.drive(k, **self.PILOT)
        self.refused(k, p, out, "tracked files are modified: a Phase V load pilot run now would admit no run")

    def test_the_controls_own_reading_of_the_earlier_pilots_is_obeyed(self):
        k = VDKit()
        (k.state / "vcontrol_real").write_text("")
        (k.repo / "results" / "pilot" / OLD_PILOT).rmdir()
        p, out = self.drive(k, **self.PILOT)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual((out / "v_may_pilot.txt").read_text(),
                         f"pass: the load pilots under {k.repo}/results/pilot leave room for another\n")
        k = VDKit()
        (k.state / "vcontrol_real").write_text("")
        hung = k.repo / "results" / "pilot" / OLD_PILOT / "v1"
        hung.mkdir()
        (hung / "HANG.json").write_text("{}")
        p, out = self.drive(k, **self.PILOT)
        self.refused(k, p, out, f"no further Phase V load pilot may run: refused: {OLD_PILOT}: ")
        self.assertIn("this phase does not run as registered", p.stderr)


class TheDriverStopsV1(Driving):
    def test_a_retry_line_that_is_not_an_arm_and_a_sub_block_of_v1_stops_the_run(self):
        lines = (AA1, f"{AA1} 4", f"{C2} 8", f"{C2_OFF} 8", "baseline-u4897f07-mtp1207 2", f"{C2} x", f"{C2} -1",
                 f"{C2} 2 3", f"{C2},{C4} 2", f"{C2};touch_x 2", f"{C2} 2;x")
        for line in lines:
            with self.subTest(line=line):
                k = VDKit()
                p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
                self.assertEqual(p.returncode, 2, (line, p.stderr))
                self.assertIn("retries_1.txt holds a line that is not ARM SUBBLOCK of this v1 run",
                              (out / "STOPPED.txt").read_text())
                self.assertEqual(k.runs_log(), "sq1 complete\n")
                self.restored(k, p, out)

    def test_a_report_that_does_not_exit_0_stops_the_run(self):
        k = VDKit()
        (k.state / "vreport_rc_1").write_text("3")
        p, out = self.drive(k, retries={"1": "", "2": ""})
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("no retries chosen for Phase V (1): no retries: one reason keeps half ",
                      (out / "STOPPED.txt").read_text())
        self.restored(k, p, out)

    def test_the_reports_own_refusal_of_the_square_stops_the_run(self):
        k = VDKit()
        (k.state / "vreport_real").write_text("")
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertRegex((out / "STOPPED.txt").read_text(),
                         r"no retries chosen for Phase V \(1\): no retries: \S*sq1/manifest\.json is missing")
        self.restored(k, p, out)


if __name__ == "__main__":
    unittest.main()
