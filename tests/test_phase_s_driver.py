"""bench/run_d.sh's Phase S: D_RUN=s1 and D_PILOT=load-s1 (bench/S_HARNESS.md).

The driver runs in tests.test_phase_n.NDKit's copy of the repository, its runner, sudo, nvidia-settings,
nvidia-smi and python3 stand-ins. The stand-in for python3 answers for Phase S's control, report and prompt
check, and for the two parts of bench/s_plan.py that read the committed records (its constants and the
pilot's prompts, taken once from this repository's own); bench/s_plan.py's files and blocks,
bench/d_argv_check.py --s1, and, where a case says so, bench/s_control.py and analysis/s_report.py run as
they are.
"""
from __future__ import annotations

import contextlib
import functools
import re
import shutil
import subprocess
import unittest
import unittest.mock
from pathlib import Path

import tests.test_phase_n as TN

ROOT = Path(__file__).resolve().parents[1]
SPL = TN.TH._load(ROOT / "bench" / "s_plan.py", "s_plan_drv_t")
SP = SPL.S
NP = TN.NP

ARMS = list(SP.ARMS)
ON2, C2 = SP.arm(2, "on"), SP.arm(1, "c2")
PREREG = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
REAL_RECORD = TN.NB.registered(PREREG)[0]
# the new file's two splits as Phase R's section gives them, {model: (sha256, bytes)}
REGISTERED = {model: (sha, size) for model, _, sha, size in SPL.files(PREREG)}
OLD2_NAME = TN.TM.OLD2_NAME
OLD_PILOT = "sload_20000101_000000"

S_CASES = '''  bench/s_plan.py) case "$2" in
      constants) cat "@STATE@/s_constants"; exit ;;
      pilot) cat "@STATE@/s_pilot"; exit ;;
    esac ;;
  bench/s_prompts.py) echo "s_prompts $*" >> "@STATE@/sprompts.log"
    [ -e "@STATE@/sprompts_fail" ] && { echo "line 7 differs"; exit 1; }; echo "same: 100 prompts"; exit 0 ;;
  bench/s_control.py) echo "s_control $*" >> "@STATE@/scontrol.log"
    [ -e "@STATE@/scontrol_real" ] && exec /usr/bin/python3 "$@"
    if [ "$2" = --may-pilot ]; then
      [ -e "@STATE@/smaypilot_fail" ] && { echo "refused: the one further pilot is used"; exit 1; }; echo pass; exit 0
    fi
    [ -e "@STATE@/scontrol_fail" ] && { echo "refused: the control fails"; exit 1; }
    echo "pass $3 pilot commit $5 run commit $5"; exit 0 ;;
  analysis/s_report.py) echo "s_report $*" >> "@STATE@/sreport.log"
    [ -e "@STATE@/sreport_real" ] && exec /usr/bin/python3 "$@"
    cat "@STATE@/retries_$3" 2>/dev/null
    [ -e "@STATE@/sreport_rc_$3" ] && { echo "no retries: one reason keeps half" >&2; exit "$(cat "@STATE@/sreport_rc_$3")"; }
    exit 0 ;;
  bench/m_models.py) echo "m_models $*" >> "@STATE@/mmodels.log"
    [ -e "@STATE@/mmodels_fail" ] && { echo "REFUSED: x has sha256 y, not the registered z"; exit 1; }
    n=0; for a in "$@"; do [ "$a" = --file ] && n=$((n + 1)); done
    echo "sha256 ok: x"; echo "checked: $n files, $n distinct, 30.0 s"; exit 0 ;;
'''
S_PY_STUB = TN.N_PY_STUB.replace("  bench/m_models.py)", S_CASES + "  bench/m_models.py)", 1)
assert S_PY_STUB != TN.N_PY_STUB


def tearDownModule():
    TN.tearDownModule()


@functools.cache
def planned(what: str) -> str:
    """bench/s_plan.py `what` of this repository, once a module: its constants and the pilot's prompts read the
    committed records, which a kit does not hold."""
    p = subprocess.run([TN.PY, str(ROOT / "bench" / "s_plan.py"), what], cwd=ROOT, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return p.stdout


def section(text: str, phase: str) -> str:
    m = re.search(rf"^## Phase {phase}:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, f"PREREGISTRATION.md has no `## Phase {phase}:` section"
    return m.group(0)


class SDKit(TN.NDKit):
    """tests.test_phase_n.NDKit with Phase S's: the build's record Phase R's section names replaced by the
    kit's, Phase S's prompt file and planning output, the stand-ins of the control, the report and the prompt
    check, a kernel log that can be made unreadable, and a load pilot's directory."""

    def __init__(self):
        super().__init__()
        repo = self.repo
        for rel in ("analysis/s_predictions_output.md", SP.PROMPTS):
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, repo / rel)
        reg = (repo / "PREREGISTRATION.md").read_text()
        sec = section(reg, "R")
        assert sec.count(REAL_RECORD) == 1
        (repo / "PREREGISTRATION.md").write_text(reg.replace(sec, sec.replace(REAL_RECORD, self.nrec_sha)))
        (self.state / "s_constants").write_text(planned("constants"))
        (self.state / "s_pilot").write_text(planned("pilot"))
        (self.bin / "python3").write_text(S_PY_STUB.replace("@STATE@", str(self.state)))
        sudo = self.bin / "sudo"
        text = sudo.read_text()
        old = "  journalctl) cat"
        assert text.count(old) == 1
        sudo.write_text(text.replace(old, f'  journalctl) [ -e "{self.state}/klog_fail" ] && exit 1; cat'))
        (repo / "results" / "pilot" / OLD_PILOT).mkdir(parents=True)
        self.new1, self.new2 = self.new, self.new.parent / OLD2_NAME
        self.commit("phase s")

    def commit_sha(self) -> str:
        return subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()

    def log(self, name: str) -> list[str]:
        f = self.state / name
        return f.read_text().splitlines() if f.exists() else []

    def edit(self, rel: str, old: str, new: str, commit: bool = True) -> None:
        f = self.repo / rel
        text = f.read_text()
        assert text.count(old) == 1, (rel, old, text.count(old))
        f.write_text(text.replace(old, new))
        if commit:
            self.commit("edit")

    def edit_section(self, phase: str, old: str, new: str) -> None:
        """`old` replaced once in Phase `phase`'s section of the kit's registration, `\\s+` between its words."""
        f = self.repo / "PREREGISTRATION.md"
        text = f.read_text()
        sec = section(text, phase)
        rx = r"\s+".join(re.escape(w) for w in old.split())
        got, n = re.subn(rx, lambda m: new, sec)
        assert n == 1, (phase, old, n)
        f.write_text(text.replace(sec, got))
        self.commit("edit")

    def constant(self, name: str, value: str) -> None:
        f = self.state / "s_constants"
        text, n = re.subn(rf"(?m)^{name}=.*$", f"{name}={value}", f.read_text())
        assert n == 1, name
        f.write_text(text)


class Driving(unittest.TestCase):
    """What bench/run_d.sh runs for D_RUN=s1 and D_PILOT=load-s1, and what it refuses: the classes below."""

    limit = 240
    RUN = "s1"
    drive = TN.TG.TheDriverZeroesTheOffsets.drive
    restored = TN.TG.TheDriverZeroesTheOffsets.restored
    PILOT = {"D_RUN": None, "D_PILOT": "load-s1"}
    BOTH = ({}, PILOT)

    def refused(self, k, p, out, text):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(text, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        self.assertEqual(k.runs_log(), "")

    def each(self, setup, why, envs=BOTH):
        for env in envs:
            with self.subTest(why=why, env=env):
                k = SDKit()
                setup(k)
                p, out = self.drive(k, **env)
                self.refused(k, p, out, why)

    def common(self, e: dict, k: SDKit, sha: str) -> None:
        server = str(k.nbin / "llama-server")
        for kv in ("BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2105,9501", "BENCH_PROMPTS=h100",
                   "BENCH_CTX=16384", "BENCH_RESUME=off", "BENCH_REQUEST_LIMITS=all:120",
                   f"BENCH_PROMPT_FILE_SHA={sha}", f"BENCH_BUILD_RECORD_SHA={k.nrec_sha}",
                   f"BENCH_ALT_SERVER_BIN={server}", f"LLAMA_SERVER_BIN={server}", f"BENCH_BIN_SUFFIX={TN.NB.SUFFIX}",
                   "BENCH_MAX_TOKENS=2048", "BENCH_STREAM=on", "BENCH_NOSTREAM_SUFFIX=-nostream",
                   f"MODEL_TARGET={k.new1}", f"BENCH_ALT_MODEL={k.new1}", "BENCH_MODEL_SUFFIX=-mtp1207",
                   "BENCH_N_BUILD=on", "BENCH_P_RUN=on", "BENCH_S_RUN=on", "BENCH_THINK=on", "BENCH_PIN_SLOTS=on",
                   "BENCH_CONCURRENCY=1", "BENCH_LOGPROBS=off", "BENCH_CACHE_PROMPT=off", "BENCH_LOG_VERBOSITY=4",
                   "BENCH_ENGRAM=copy", "BENCH_PIN_CPUS=0-7", "BENCH_THREADS=8"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        for key in ("BENCH_R_RUN", "BENCH_ALT_MODEL2", "BENCH_MODEL2_SUFFIX", "BENCH_MODEL2_DROP",
                    "BENCH_MODEL_ARCH", "BENCH_MODEL2_ARCH", "BENCH_D2T_LOG", "BENCH_Q_RUN", "BENCH_ONLY_TAGS",
                    "MODEL_DRAFT", "LLAMA_TRACE"):
            self.assertNotIn(key, e)

    def env_lines(self, k: SDKit, envtxt: str) -> None:
        """env.txt's lines the run and the pilot share."""
        for head, model, path in (("new model file", "qwen4", k.new1), ("its second file", "qwen4-second", k.new2)):
            sha, size = REGISTERED[model]
            self.assertIn(f"\n{head}: {path.relative_to(k.repo)} sha256 {sha} ({size} bytes)\n", envtxt)
        self.assertIn("\nmodel check: checked: 2 files, 2 distinct, ", envtxt)
        self.assertIn("\nkernel log: read by sudo -n journalctl -k before the run\n", envtxt)
        self.assertIn(f"\nbuild's clone: {k.nclone}  HEAD {NP.BUILD_COMMIT}  tree {TN.REAL_TREE}  status: clean\n",
                      envtxt)
        self.assertIn(f"\nbuild's record: {TN.NB.RECORD_REL} sha256 {k.nrec_sha}; {len(TN.TH.NAMES)} files of 1 "
                      f"build, 0 differences\n", envtxt)
        self.assertRegex(envtxt, rf"(?m)^Phase S plan: SEED={SP.SEED} ")
        self.assertRegex(envtxt, rf"(?m)^git: {k.commit_sha()} 0 modified tracked files$")
        self.assertIn("\noffsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2105, 9501 MHz)\n",
                      envtxt)
        self.assertNotIn("Qwen3.6's file", envtxt)
        self.assertNotIn("old model file", envtxt)



class TheDriverRunsS1(Driving):
    """The run and the load pilot as they are."""

    def test_s1_runs_the_square_and_whole_arm_run_retries(self):
        k = SDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        # an arm at one request in flight has sub-blocks 0 to 3, at two and four 0 to 7
        first = f"{ON2} 3\n{C2} 7\n"
        p, out = self.drive(k, retries={"1": first, "2": f"{C2} 7\n"})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("s1_"))
        self.assertEqual(out.parent, k.repo / "results")
        self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
        self.restored(k, p, out)
        dirs = ("sq1", f"retry_{ON2}_rep3", f"retry_{C2}_rep7", f"retry2_{C2}_rep7")
        self.assertEqual(k.runs_log(), "".join(f"{d} complete\n" for d in dirs))
        for d in dirs:
            e = k.runner_env(d)
            self.common(e, k, SP.PROMPTS_SHA)
            self.assertNotIn("BENCH_LOAD_PILOT", e)
            self.assertNotIn("BENCH_P_PILOT_LONG", e)
        sq = k.runner_env("sq1")
        self.assertEqual(tuple(sq.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER",
                                                   "BENCH_SCHEDULE_SEED")),
                         (",".join(ARMS), "8", "williams", str(SP.SEED)))
        self.assertNotIn("BENCH_BLOCK", sq)
        for d, arm, sub in ((dirs[1], ON2, "3"), (dirs[2], C2, "7"), (dirs[3], C2, "7")):
            e = k.runner_env(d)
            self.assertEqual(tuple(e.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_BLOCK")),
                             (arm, "1", "cyclic", sub), d)
        self.assertEqual(k.log("sreport.log"), [f"s_report analysis/s_report.py --retries {n} {out}" for n in (1, 2)])
        self.assertEqual(k.log("scontrol.log"),
                         [f"s_control bench/s_control.py --require {k.repo}/results/pilot/{OLD_PILOT} "
                          f"--commit {k.commit_sha()}"])
        self.assertEqual(k.log("sprompts.log"), ["s_prompts bench/s_prompts.py check --offline"])
        for other in ("rreport.log", "rcontrol.log", "preport.log", "pcontrol.log", "nreport.log", "ncontrol.log"):
            self.assertFalse((k.state / other).exists(), other)
        # the new file's two splits alone, each against Phase R's sha256 and size
        args = []
        for model, path in (("qwen4", k.new1), ("qwen4-second", k.new2)):
            args += ["--file", str(path), REGISTERED[model][0], str(REGISTERED[model][1])]
        self.assertEqual(k.log("mmodels.log"), [" ".join(["m_models", "bench/m_models.py", *args])])
        envtxt = (out / "env.txt").read_text()
        self.env_lines(k, envtxt)
        self.assertIn(f"\nrun: s1  seed: {SP.SEED}  arms: {','.join(ARMS)}\n", envtxt)
        self.assertIn(f"  prompt file sha256: {SP.PROMPTS_SHA}\n", envtxt)
        self.assertIn(f"\npositive control: pass {k.repo}/results/pilot/{OLD_PILOT} pilot commit {k.commit_sha()} run "
                      f"commit {k.commit_sha()}\n", envtxt)
        self.assertNotIn("further prompts", envtxt)
        self.assertIn("16 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertEqual((out / "s_blocks.txt").read_text().splitlines(),
                         [f"{i} {','.join(row)}" for i, row in enumerate(SPL.blocks(), 1)])
        self.report_reads_it(k, out)

    def report_reads_it(self, k: SDKit, out: Path) -> None:
        """analysis/s_report.py's checks of the driver's files find nothing, the runner's records given as whole:
        env.txt's lines, offsets.txt, the end markers and the card's state after the run."""
        SR = TN.TH._load(ROOT / "analysis" / "s_report.py", "s_report_drv_t")
        (out / "ACTIVITY.txt").write_text("no activity found\n")
        data = {"problems": [], "material": [], "man": {"offsets_zeroed": "2105,9501"},
                "build": {"commit": NP.BUILD_COMMIT, "tree": TN.REAL_TREE},
                "records": {("sq1", a, s): {} for a in ARMS for s in SR.subs(a)}}
        with contextlib.ExitStack() as patches:
            for obj, name, value in ((SR.NR, "read_build", lambda: (None, k.nrec_sha, None)),
                                     (SR.SPL, "files", lambda *a: SPL.files(PREREG)),
                                     (SR, "one_reason", lambda data: None)):
                patches.enter_context(unittest.mock.patch.object(obj, name, value))
            self.assertEqual(SR.gates(out, data), [])

    def test_the_load_pilot_runs_the_sixteen_arms_once_with_the_further_prompts(self):
        k = SDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        p, out = self.drive(k, **self.PILOT)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("sload_"), out.name)
        self.assertEqual(out.parent, k.repo / "results" / "pilot")
        self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
        self.restored(k, p, out)
        self.assertEqual(k.runs_log(), "s1 complete\n")
        e = k.runner_env("s1")
        # the pilot reads Phase H's prompt file, whose sha256 Phase N's section gives
        self.common(e, k, k.file_sha)
        further = planned("pilot").strip()
        self.assertEqual(tuple(e.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_LOAD_PILOT",
                                                  "BENCH_P_PILOT_LONG")),
                         (",".join(ARMS), "1", "cyclic", "on", further))
        self.assertNotIn("BENCH_SCHEDULE_SEED", e)
        # the earlier pilots are read before this one's directory is made, and no run's control is asked for
        self.assertEqual(k.log("scontrol.log"), [f"s_control bench/s_control.py --may-pilot {k.repo}/results/pilot"])
        self.assertFalse((k.state / "sreport.log").exists())
        self.assertEqual(k.log("sprompts.log"), ["s_prompts bench/s_prompts.py check --offline"])
        envtxt = (out / "env.txt").read_text()
        self.env_lines(k, envtxt)
        self.assertRegex(envtxt, r"(?m)^pilot: load-s1 ")
        self.assertIn(f"\nPhase S pilot's further prompts: {further}\n", envtxt)
        self.assertNotIn("positive control:", envtxt)
        self.assertIn("16 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertEqual(len((out / "s_blocks.txt").read_text().splitlines()), 24)
        # the control's own checks of a pilot's env.txt find nothing
        SC = TN.TH._load(ROOT / "bench" / "s_control.py", "s_control_drv_t")
        self.assertEqual(SC.env_problems(envtxt, SPL.files(PREREG), further.split(",")), [])

    def test_the_mode_names(self):
        k = SDKit()
        p, out = self.drive(k, D_PILOT="load-s1")
        self.refused(k, p, out, "D_PILOT=load-s1 is a pilot of its own; unset D_RUN")
        p, out = self.drive(k, D_RUN="s2")
        self.refused(k, p, out, "D_RUN=s2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1, j1, k1, n1, p1 or q1, "
                                "nor r1 or s1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-s2")
        self.refused(k, p, out, "load-k1, load-n1, load-p1 or load-q1, nor load-r1 or load-s1")
        p, out = self.drive(k, D_RUN=None)
        self.refused(k, p, out, "set D_RUN to d1, d2, d3, e1, f1, g1, h1, i1, m1, j1, k1, n1, p1 or q1, or r1 or s1")


class TheDriverHoldsItToThePlan(Driving):
    """The arms, the seed, the hang, the build and the prompt file, against bench/s_plan.py and the sections."""

    def test_the_arms_and_the_super_blocks_are_s_predictions(self):
        line = f"  s1) ARMS={','.join(ARMS)}\n      REPEATS={SP.SUPER_BLOCKS} ;;"
        self.assertEqual((ROOT / "bench" / "run_d.sh").read_text().count(line), 1)
        for new in (line.replace(",".join(ARMS), ",".join(ARMS[::-1])),
                    line.replace(f"REPEATS={SP.SUPER_BLOCKS}", "REPEATS=6")):
            with self.subTest(new=new[:40]):
                k = SDKit()
                k.edit("bench/run_d.sh", line, new)
                p, out = self.drive(k)
                self.refused(k, p, out, "s1's arms and super-blocks here are not analysis/s_predictions.py's")

    def test_the_seed_is_the_plans_and_no_other(self):
        # the driver writes no seed of its own: it passes the plan's, whatever SEED it was started with
        k = SDKit()
        k.constant("SEED", "17")
        p, out = self.drive(k, SEED="5")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_SCHEDULE_SEED"], "17")
        self.assertIn("\nrun: s1  seed: 17  arms: ", (out / "env.txt").read_text())
        for bad in ("", "x", "1 2"):
            with self.subTest(seed=bad):
                k = SDKit()
                k.constant("SEED", bad)
                p, out = self.drive(k)
                self.refused(k, p, out, f"bench/s_plan.py gives no seed for s1: '{bad}'")

    def test_the_hang_is_phase_rs_and_the_build_the_plans(self):
        # Phase S's section has no hang sentence; the harness takes Phase R's
        self.assertNotIn("is a hang", section(PREREG, "S"))
        self.each(lambda k: k.constant("HANG_S", "150"),
                  "Phase R's section gives the hang as 120 s, analysis/s_predictions.py as 150")
        sentence = "A request unanswered within 120 s while its server lives is a hang."
        self.each(lambda k: k.edit_section("R", sentence, f"{sentence} {sentence}"),
                  "Phase R's section gives the hang's sentence 2 times, not once")
        self.each(lambda k: k.edit_section("R", sentence, "No hang."),
                  "Phase R's section gives the hang's sentence 0 times, not once")
        # a sentence of Phase S's own would be the one read
        rules = "As Phase R's: upstream llama.cpp at"
        self.each(lambda k: k.edit_section("S", rules, f"{sentence.replace('120', '150')} {rules}"),
                  "Phase S's section gives the hang as 150 s, analysis/s_predictions.py as 120")
        self.each(lambda k: k.constant("BIN_SUFFIX", "-u0000000"), "Phase S's build is not Phase N's: -u0000000 ")
        self.each(lambda k: k.constant("BUILD_RECORD", "docs/builds/other.txt"), "Phase S's build is not Phase N's: ")

    def test_the_prompt_files_sha_is_phase_ss_once_and_the_plans(self):
        line = f"`bench/prompts/s_prompts.jsonl` (sha256 `{SP.PROMPTS_SHA}`)"
        self.assertEqual(" ".join(section(PREREG, "S").split()).count(line), 1)
        self.each(lambda k: k.edit_section("S", line, "the prompt file"),
                  "Phase S's section gives its prompt file's sha256 0 times, not once", envs=({},))
        self.each(lambda k: k.edit_section("S", line, f"{line} {line}"),
                  "Phase S's section gives its prompt file's sha256 2 times, not once", envs=({},))
        self.each(lambda k: k.constant("PROMPTS_SHA", "0" * 64),
                  f"Phase S's section gives the prompt file's sha256 as {SP.PROMPTS_SHA}, "
                  f"analysis/s_predictions.py as {'0' * 64}", envs=({},))

    def test_a_plan_or_a_section_that_cannot_be_read_refuses(self):
        def no_section(k):
            f = k.repo / "PREREGISTRATION.md"
            f.write_text(f.read_text().replace(section(f.read_text(), "S"), ""))
            k.commit("no phase s")

        self.each(no_section, "PREREGISTRATION.md has no `## Phase S:` section")
        self.each(lambda k: (k.state / "s_constants").unlink(), "state/s_constants: No such file")
        self.each(lambda k: (k.state / "s_pilot").unlink(), "state/s_pilot: No such file")
        self.each(lambda k: k.edit_section("S", "The model is the new file of", "The model is the old file of"),
                  "REFUSED: bench/s_plan.py: REFUSED: Phase S's sentence naming the model file")


class TheDriverChecksBeforeS1(Driving):
    """The checks before anything of the card or a server."""

    def test_the_prompts_are_checked_before_anything(self):
        self.each(lambda k: (k.state / "sprompts_fail").write_text(""),
                  "python3 bench/s_prompts.py check --offline fails: line 7 differs")
        self.each(lambda k: (k.state / "hprompts_fail").write_text(""),
                  "python3 bench/h_prompts.py check --offline fails: line 7 differs")

    def test_an_unreadable_kernel_log_refuses(self):
        self.each(lambda k: (k.state / "klog_fail").write_text(""),
                  "the kernel log cannot be read (sudo -n journalctl -k): Phase S classes a crash from it")

    def test_other_sub_blocks_than_the_planning_outputs_refuse(self):
        def another(k):
            f = k.repo / "analysis" / "s_predictions_output.md"
            lines = f.read_text().splitlines()
            at = lines.index(SPL.SCHEDULE_HEAD) + 2
            lines[at], lines[at + 1] = lines[at + 1], lines[at]
            f.write_text("\n".join(lines) + "\n")
            k.commit("another order")
        self.each(another, "Phase S's sub-blocks are not the registered ones: REFUSED: the run order")

    def test_another_argv_than_phase_ss_refuses(self):
        def depth_three(k):
            # the copy's runner starts the depth-3 arm at two in flight with another flag
            f = k.repo / "bench" / "retest_runner.py"
            arm = SP.arm(3, "c2")
            f.write_text(f.read_text() + "\n\n_as_built = arm_server_cmd\n\n\ndef arm_server_cmd(arm, *a, **kw):\n"
                         "    got = _as_built(arm, *a, **kw)\n"
                         f"    return got + [\"--no-mmap\"] if arm == {arm!r} else got\n")
            k.commit("another argv")
        self.each(depth_three, "an arm's server argv is not the one Phase S registers: ")

    def test_each_split_needs_its_fetch_scripts_check_file(self):
        for text in (None, "0" * 64 + "  x\n"):
            for env in self.BOTH:
                with self.subTest(text=text, env=env):
                    k = SDKit()
                    f = Path(f"{k.new1}.sha256ok")
                    f.unlink()
                    if text:
                        f.write_text(text)
                    p, out = self.drive(k, **env)
                    self.refused(k, p, out, f"{k.new1} has no check file from bench/fetch_mtp1207.py matching the "
                                            f"registered ")

    def test_a_refusal_of_the_hash_stops_before_anything(self):
        self.each(lambda k: (k.state / "mmodels_fail").write_text(""),
                  "the model files are not the registered ones: REFUSED: x has sha256 y, not the registered z")


class TheDriverAdmitsS1(Driving):
    """The load pilot's control, and which load pilot may run."""

    def test_s1_needs_a_passing_control_of_this_clean_commit(self):
        k = SDKit()
        (k.state / "scontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the load pilot's control does not let Phase S run: refused: the control fails")
        k = SDKit()
        (k.repo / "results" / "pilot" / OLD_PILOT).rmdir()
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase S load pilot: run D_PILOT=load-s1 and bench/s_control.py on it first")
        k = SDKit()
        k.edit("PREREGISTRATION.md", "## Phase S:", "\n## Phase S:", commit=False)
        p, out = self.drive(k)
        self.refused(k, p, out, "tracked files are modified: the control's commit would not describe this tree")

    def test_the_control_reads_the_newest_load_pilot_and_no_other_can_be_named(self):
        k = SDKit()
        newest = k.repo / "results" / "pilot" / "sload_20000102_000000"
        newest.mkdir()
        (k.repo / "results" / "pilot" / "rload_20000103_000000").mkdir()
        older = str(k.repo / "results" / "pilot" / OLD_PILOT)
        p, out = self.drive(k, retries={"1": "", "2": ""}, SPILOT=older)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([x.split()[2:4] for x in k.log("scontrol.log")], [["--require", str(newest)]])

    def test_the_load_pilot_is_refused_when_none_may_run_or_the_tree_is_modified(self):
        k = SDKit()
        (k.state / "smaypilot_fail").write_text("")
        p, out = self.drive(k, **self.PILOT)
        self.refused(k, p, out, "no further Phase S load pilot may run: refused: the one further pilot is used")
        k = SDKit()
        k.edit("PREREGISTRATION.md", "## Phase S:", "\n## Phase S:", commit=False)
        p, out = self.drive(k, **self.PILOT)
        self.refused(k, p, out, "tracked files are modified: a Phase S load pilot run now would admit no run")

    def test_the_controls_own_reading_of_the_earlier_pilots_is_obeyed(self):
        # bench/s_control.py itself, on the copy's results/pilot
        k = SDKit()
        (k.state / "scontrol_real").write_text("")
        (k.repo / "results" / "pilot" / OLD_PILOT).rmdir()
        p, out = self.drive(k, **self.PILOT)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual((out / "s_may_pilot.txt").read_text(),
                         f"pass: the load pilots under {k.repo}/results/pilot leave room for another\n")
        k = SDKit()
        (k.state / "scontrol_real").write_text("")
        hung = k.repo / "results" / "pilot" / OLD_PILOT / "s1"
        hung.mkdir()
        (hung / "HANG.json").write_text("{}")
        p, out = self.drive(k, **self.PILOT)
        self.refused(k, p, out, f"no further Phase S load pilot may run: refused: {OLD_PILOT}: ")
        self.assertIn("this phase does not run as registered", p.stderr)


class TheDriverStopsS1(Driving):
    """What stops a run after it began."""

    def test_a_retry_line_that_is_not_an_arm_and_a_sub_block_of_s1_stops_the_run(self):
        a, b = SP.arm(1, "on"), SP.arm(2, "on")
        lines = (a, f"{a} 4", f"{SP.arm(0, 'off')} 4", f"{C2} 8", f"{SP.arm(3, 'c4')} 8", f"{a} x", f"{a} -1",
                 "baseline 2", f"{a} 2 3", f"{a},{b} 2", f"{a};touch_x 2", f"{a} 2;x")
        for line in lines:
            with self.subTest(line=line):
                k = SDKit()
                p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
                self.assertEqual(p.returncode, 2, (line, p.stderr))
                self.assertIn("retries_1.txt holds a line that is not ARM SUBBLOCK of this s1 run",
                              (out / "STOPPED.txt").read_text())
                self.assertEqual(k.runs_log(), "sq1 complete\n")
                self.restored(k, p, out)

    def test_a_report_that_does_not_exit_0_stops_the_run(self):
        for n, rc, ran in (("1", "1", ["sq1"]), ("1", "3", ["sq1"]), ("2", "1", ["sq1", f"retry_{C2}_rep7"])):
            with self.subTest(round=n, rc=rc):
                k = SDKit()
                (k.state / f"sreport_rc_{n}").write_text(rc)
                p, out = self.drive(k, retries={"1": f"{C2} 7\n", "2": f"{C2} 7\n"} if n == "2" else
                                    {"1": "", "2": ""})
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(f"no retries chosen for Phase S ({n}): no retries: one reason keeps half ",
                              (out / "STOPPED.txt").read_text())
                self.assertEqual(k.runs_log(), "".join(f"{d} complete\n" for d in ran))
                self.assertFalse((out / "RUN_COMPLETE").exists())
                self.restored(k, p, out)

    def test_the_reports_own_refusal_of_the_square_stops_the_run(self):
        # analysis/s_report.py itself: the stand-in runner writes no manifest
        k = SDKit()
        (k.state / "sreport_real").write_text("")
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertRegex((out / "STOPPED.txt").read_text(),
                         r"no retries chosen for Phase S \(1\): no retries: \S*sq1/manifest\.json is missing")
        self.assertEqual(k.runs_log(), "sq1 complete\n")
        self.restored(k, p, out)

    def test_a_hang_no_warm_up_a_failed_check_or_no_marker_stops_the_run_and_the_pilot(self):
        retry = f"retry_{ON2}_rep0"
        for env, d, mode, why, ran in (
                ({}, "sq1", "hang4", "hang: sq1: ", ["sq1 hang4"]),
                ({}, "sq1", "nowarm", "no warm-up: sq1: ", ["sq1 nowarm"]),
                ({}, "sq1", "gatefail", "failed after a crash", ["sq1 gatefail"]),
                ({}, "sq1", "neither", "sq1 wrote neither RUN_COMPLETE.json nor RUN_FAILED.json", ["sq1 neither"]),
                ({}, retry, "hang4", f"hang: {retry}: ", ["sq1 complete", f"{retry} hang4"]),
                (self.PILOT, "s1", "hang4", "hang: s1: ", ["s1 hang4"]),
                (self.PILOT, "s1", "nowarm", "no warm-up: s1: ", ["s1 nowarm"])):
            with self.subTest(dir=d, mode=mode):
                k = SDKit()
                p, out = self.drive(k, modes={d: mode}, retries={"1": f"{ON2} 0\n", "2": ""}, **env)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(why, (out / "STOPPED.txt").read_text())
                self.assertEqual(k.runs_log().splitlines(), ran)
                self.assertFalse((out / "RUN_COMPLETE").exists())
                self.restored(k, p, out)


if __name__ == "__main__":
    unittest.main()
