"""bench/run_d.sh's Phase R: D_RUN=r1 and D_PILOT=load-r1 (bench/R_HARNESS.md).

The driver runs in tests.test_phase_n.NDKit's copy of the repository, its runner, sudo, nvidia-settings,
nvidia-smi and python3 stand-ins. The stand-in for python3 answers for Phase R's control and report, and
for the two parts of bench/r_plan.py that read the committed records (its constants and the pilot's
prompts, taken once from this repository's own); bench/r_plan.py's files and blocks,
bench/d_argv_check.py --r1, and, where a case says so, bench/r_control.py, analysis/r_report.py and
bench/m_models.py run as they are.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import re
import shutil
import subprocess
import unittest
import unittest.mock
from pathlib import Path

import tests.test_phase_n as TN

ROOT = Path(__file__).resolve().parents[1]
RPL = TN.TH._load(ROOT / "bench" / "r_plan.py", "r_plan_drv_t")
RP = RPL.R
NP = TN.NP

ARMS = list(RP.ARMS)
PREREG = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
REAL_RECORD = TN.NB.registered(PREREG)[0]
# the four splits as the registration gives them, {model: (sha256, bytes)}
REGISTERED = {model: (sha, size) for model, _, sha, size in RPL.files(PREREG)}
OLD_NAME, OLD2_NAME = TN.TM.OLD_NAME, TN.TM.OLD2_NAME
OLD_PILOT = "rload_20000101_000000"

R_CASES = '''  bench/r_plan.py) case "$2" in
      constants) cat "@STATE@/r_constants"; exit ;;
      pilot) cat "@STATE@/r_pilot"; exit ;;
    esac ;;
  bench/r_control.py) echo "r_control $*" >> "@STATE@/rcontrol.log"
    [ -e "@STATE@/rcontrol_real" ] && exec /usr/bin/python3 "$@"
    if [ "$2" = --may-pilot ]; then
      [ -e "@STATE@/rmaypilot_fail" ] && { echo "refused: the one further pilot is used"; exit 1; }; echo pass; exit 0
    fi
    [ -e "@STATE@/rcontrol_fail" ] && { echo "refused: the control fails"; exit 1; }
    echo "pass $3 pilot commit $5 run commit $5"; exit 0 ;;
  analysis/r_report.py) echo "r_report $*" >> "@STATE@/rreport.log"
    [ -e "@STATE@/rreport_real" ] && exec /usr/bin/python3 "$@"
    cat "@STATE@/retries_$3" 2>/dev/null
    [ -e "@STATE@/rreport_rc_$3" ] && { echo "no retries: one reason keeps half" >&2; exit "$(cat "@STATE@/rreport_rc_$3")"; }
    exit 0 ;;
  bench/m_models.py) [ -e "@STATE@/mmodels_real" ] && { echo "m_models $*" >> "@STATE@/mmodels.log"; exec /usr/bin/python3 "$@"; } ;;&
'''
R_PY_STUB = TN.N_PY_STUB.replace("  bench/m_models.py)", R_CASES + "  bench/m_models.py)", 1)
assert R_PY_STUB != TN.N_PY_STUB


def tearDownModule():
    TN.tearDownModule()


@functools.cache
def planned(what: str) -> str:
    """bench/r_plan.py `what` of this repository, once a module: its constants and the pilot's prompts read the
    committed records, which a kit does not hold."""
    p = subprocess.run([TN.PY, str(ROOT / "bench" / "r_plan.py"), what], cwd=ROOT, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return p.stdout


def phase_r_section(text: str) -> str:
    m = re.search(r"^## Phase R:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase R:` section"
    return m.group(0)


class RDKit(TN.NDKit):
    """tests.test_phase_n.NDKit with Phase R's: the build's record Phase R's section names replaced by the
    kit's, the planning output, the stand-ins of the control and the report, a kernel log that can be made
    unreadable, and a load pilot's directory."""

    def __init__(self):
        super().__init__()
        repo = self.repo
        shutil.copy(ROOT / "analysis" / "r_predictions_output.md", repo / "analysis" / "r_predictions_output.md")
        reg = (repo / "PREREGISTRATION.md").read_text()
        sec = phase_r_section(reg)
        assert sec.count(REAL_RECORD) == 1
        (repo / "PREREGISTRATION.md").write_text(reg.replace(sec, sec.replace(REAL_RECORD, self.nrec_sha)))
        (self.state / "r_constants").write_text(planned("constants"))
        (self.state / "r_pilot").write_text(planned("pilot"))
        (self.bin / "python3").write_text(R_PY_STUB.replace("@STATE@", str(self.state)))
        sudo = self.bin / "sudo"
        text = sudo.read_text()
        old = "  journalctl) cat"
        assert text.count(old) == 1
        sudo.write_text(text.replace(old, f'  journalctl) [ -e "{self.state}/klog_fail" ] && exit 1; cat'))
        (repo / "results" / "pilot" / OLD_PILOT).mkdir(parents=True)
        first = repo / "models" / "UD-IQ4_XS"
        self.old1, self.old2 = first / OLD_NAME, first / OLD2_NAME
        self.new1, self.new2 = self.new, self.new.parent / OLD2_NAME
        self.commit("phase r")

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

    def constant(self, name: str, value: str) -> None:
        f = self.state / "r_constants"
        text, n = re.subn(rf"(?m)^{name}=.*$", f"{name}={value}", f.read_text())
        assert n == 1, name
        f.write_text(text)

    def small_files(self) -> None:
        """The four splits as a few bytes each, the two first splits one size, and the registration and the
        records naming their sha256 and sizes: bench/m_models.py hashes these whole."""
        data = {"qwen4-old": b"GGUF the old first split\n", "qwen4": b"GGUF the new first split\n",
                "qwen4-old-second": b"GGUF second split\n"}
        assert len(data["qwen4-old"]) == len(data["qwen4"])
        self.old1.write_bytes(data["qwen4-old"])
        self.old2.write_bytes(data["qwen4-old-second"])
        self.new1.write_bytes(data["qwen4"])
        self.new2.unlink()
        os.link(self.old2, self.new2)
        new = {m: (hashlib.sha256(b).hexdigest(), len(b)) for m, b in data.items()}
        for f in ("PREREGISTRATION.md", "docs/weights/n_files.json", "docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json"):
            text = (self.repo / f).read_text()
            for m, (sha, size) in new.items():
                was, big = REGISTERED[m]
                text = text.replace(was, sha).replace(f"{big:,}", f"{size:,}")
                text = re.sub(rf"(?<![0-9]){big}(?![0-9])", str(size), text)
            (self.repo / f).write_text(text)
        for path, m in ((self.old1, "qwen4-old"), (self.old2, "qwen4-old-second"), (self.new1, "qwen4")):
            Path(f"{path}.sha256ok").write_text(f"{new[m][0]}  {path.parent.name}/{path.name}\n")
        self.shas = {m: sha for m, (sha, _) in new.items()}
        (self.state / "mmodels_real").write_text("")
        self.commit("small files")


class TheDriverRunsR1(unittest.TestCase):
    """What bench/run_d.sh runs for D_RUN=r1 and D_PILOT=load-r1, and what it refuses."""

    limit = 240
    RUN = "r1"
    drive = TN.TG.TheDriverZeroesTheOffsets.drive
    restored = TN.TG.TheDriverZeroesTheOffsets.restored
    PILOT = {"D_RUN": None, "D_PILOT": "load-r1"}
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
                k = RDKit()
                setup(k)
                p, out = self.drive(k, **env)
                self.refused(k, p, out, why)

    def common(self, e: dict, k: RDKit) -> None:
        server = str(k.nbin / "llama-server")
        for kv in ("BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2105,9501", "BENCH_PROMPTS=h100",
                   "BENCH_CTX=16384", "BENCH_RESUME=off", "BENCH_REQUEST_LIMITS=all:120",
                   f"BENCH_PROMPT_FILE_SHA={k.file_sha}", f"BENCH_BUILD_RECORD_SHA={k.nrec_sha}",
                   f"BENCH_ALT_SERVER_BIN={server}", f"LLAMA_SERVER_BIN={server}", f"BENCH_BIN_SUFFIX={TN.NB.SUFFIX}",
                   "BENCH_MAX_TOKENS=2048", "BENCH_STREAM=on", "BENCH_NOSTREAM_SUFFIX=-nostream",
                   f"MODEL_TARGET={k.old1}", f"BENCH_ALT_MODEL={k.new1}", "BENCH_MODEL_SUFFIX=-mtp1207",
                   "BENCH_N_BUILD=on", "BENCH_P_RUN=on", "BENCH_R_RUN=on", "BENCH_THINK=on", "BENCH_PIN_SLOTS=on",
                   "BENCH_CONCURRENCY=1", "BENCH_LOGPROBS=off", "BENCH_CACHE_PROMPT=off", "BENCH_LOG_VERBOSITY=4",
                   "BENCH_ENGRAM=copy", "BENCH_PIN_CPUS=0-7", "BENCH_THREADS=8"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        for key in ("BENCH_ALT_MODEL2", "BENCH_MODEL2_SUFFIX", "BENCH_MODEL2_DROP", "BENCH_MODEL_ARCH",
                    "BENCH_MODEL2_ARCH", "BENCH_D2T_LOG", "BENCH_Q_RUN", "BENCH_ONLY_TAGS", "MODEL_DRAFT",
                    "LLAMA_TRACE"):
            self.assertNotIn(key, e)

    def env_lines(self, k: RDKit, envtxt: str) -> None:
        """env.txt's lines the run and the pilot share."""
        for head, model, path in (("old model file", "qwen4-old", k.old1), ("new model file", "qwen4", k.new1),
                                  ("its second file", "qwen4-second", k.new2)):
            sha, size = REGISTERED[model]
            self.assertIn(f"\n{head}: {path.relative_to(k.repo)} sha256 {sha} ({size} bytes)\n", envtxt)
        self.assertIn("\nmodel check: checked: 4 files, 3 distinct, ", envtxt)
        self.assertIn("\nkernel log: read by sudo -n journalctl -k before the run\n", envtxt)
        self.assertIn(f"\nbuild's clone: {k.nclone}  HEAD {NP.BUILD_COMMIT}  tree {TN.REAL_TREE}  status: clean\n",
                      envtxt)
        self.assertIn(f"\nbuild's record: {TN.NB.RECORD_REL} sha256 {k.nrec_sha}; {len(TN.TH.NAMES)} files of 1 "
                      f"build, 0 differences\n", envtxt)
        self.assertRegex(envtxt, r"(?m)^Phase R plan: SEED=20261231 ")
        self.assertRegex(envtxt, rf"(?m)^git: {k.commit_sha()} 0 modified tracked files$")
        self.assertIn("\noffsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2105, 9501 MHz)\n",
                      envtxt)
        self.assertNotIn("Qwen3.6's file", envtxt)

    def test_r1_runs_the_square_and_whole_arm_run_retries(self):
        k = RDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        p, out = self.drive(k, retries={"1": f"{ARMS[5]} 5\n{ARMS[0]} 2\n", "2": f"{ARMS[0]} 2\n"})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("r1_"))
        self.assertEqual(out.parent, k.repo / "results")
        self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
        self.restored(k, p, out)
        dirs = ("sq1", f"retry_{ARMS[5]}_rep5", f"retry_{ARMS[0]}_rep2", f"retry2_{ARMS[0]}_rep2")
        self.assertEqual(k.runs_log(), "".join(f"{d} complete\n" for d in dirs))
        for d in dirs:
            e = k.runner_env(d)
            self.common(e, k)
            self.assertNotIn("BENCH_LOAD_PILOT", e)
            self.assertNotIn("BENCH_P_PILOT_LONG", e)
        sq = k.runner_env("sq1")
        self.assertEqual(tuple(sq.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER",
                                                   "BENCH_SCHEDULE_SEED")),
                         (",".join(ARMS), "8", "williams", "20261231"))
        self.assertNotIn("BENCH_BLOCK", sq)
        for d, arm, sub in ((dirs[1], ARMS[5], "5"), (dirs[2], ARMS[0], "2"), (dirs[3], ARMS[0], "2")):
            e = k.runner_env(d)
            self.assertEqual(tuple(e.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_BLOCK")),
                             (arm, "1", "cyclic", sub), d)
        self.assertEqual(k.log("rreport.log"), [f"r_report analysis/r_report.py --retries {n} {out}" for n in (1, 2)])
        self.assertEqual(k.log("rcontrol.log"),
                         [f"r_control bench/r_control.py --require {k.repo}/results/pilot/{OLD_PILOT} "
                          f"--commit {k.commit_sha()}"])
        for other in ("preport.log", "pcontrol.log", "nreport.log", "ncontrol.log", "qreport.log", "qcontrol.log"):
            self.assertFalse((k.state / other).exists(), other)
        # both first splits and the second split under both directories, each with Phase R's sha256 and size, the
        # new directory's second split the old one's file
        args = []
        for model, path in (("qwen4-old", k.old1), ("qwen4-old-second", k.old2), ("qwen4-second", k.new2),
                            ("qwen4", k.new1)):
            args += ["--file", str(path), REGISTERED[model][0], str(REGISTERED[model][1])]
        self.assertEqual(k.log("mmodels.log"),
                         [" ".join(["m_models", "bench/m_models.py", *args, "--link", str(k.new2), str(k.old2)])])
        envtxt = (out / "env.txt").read_text()
        self.env_lines(k, envtxt)
        self.assertIn(f"\nrun: r1  seed: 20261231  arms: {','.join(ARMS)}\n", envtxt)
        self.assertIn(f"\npositive control: pass {k.repo}/results/pilot/{OLD_PILOT} pilot commit {k.commit_sha()} run "
                      f"commit {k.commit_sha()}\n", envtxt)
        self.assertNotIn("further prompts", envtxt)
        self.assertIn("12 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertEqual((out / "r_blocks.txt").read_text().splitlines(),
                         [f"{i} {','.join(row)}" for i, row in enumerate(RPL.blocks(), 1)])
        self.report_reads_it(k, out)

    def report_reads_it(self, k: RDKit, out: Path) -> None:
        """analysis/r_report.py's checks of the driver's files find nothing, the runner's records given as whole:
        env.txt's lines, offsets.txt, the end markers and the card's state after the run."""
        RR = TN.TH._load(ROOT / "analysis" / "r_report.py", "r_report_drv_t")
        (out / "ACTIVITY.txt").write_text("no activity found\n")
        data = {"problems": [], "material": [], "man": {"offsets_zeroed": "2105,9501"},
                "build": {"commit": NP.BUILD_COMMIT, "tree": TN.REAL_TREE},
                "records": {("sq1", a, s): {} for a in ARMS for s in range(8)}}
        with contextlib.ExitStack() as patches:
            for obj, name, value in ((RR.NR, "read_build", lambda: (None, k.nrec_sha, None)),
                                     (RR.RPL, "files", lambda *a: RPL.files(PREREG)),
                                     (RR, "one_reason", lambda data: None)):
                patches.enter_context(unittest.mock.patch.object(obj, name, value))
            self.assertEqual(RR.gates(out, data), [])

    def test_the_load_pilot_runs_the_twelve_arms_once_with_the_further_prompts(self):
        k = RDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        p, out = self.drive(k, **self.PILOT)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("rload_"), out.name)
        self.assertEqual(out.parent, k.repo / "results" / "pilot")
        self.assertEqual(k.assigns(), TN.TG.SET + TN.TG.RESTORE)
        self.restored(k, p, out)
        self.assertEqual(k.runs_log(), "r1 complete\n")
        e = k.runner_env("r1")
        self.common(e, k)
        further = planned("pilot").strip()
        self.assertEqual(tuple(e.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_LOAD_PILOT",
                                                  "BENCH_P_PILOT_LONG")),
                         (",".join(ARMS), "1", "cyclic", "on", further))
        self.assertNotIn("BENCH_SCHEDULE_SEED", e)
        # the earlier pilots are read before this one's directory is made, and no run's control is asked for
        self.assertEqual(k.log("rcontrol.log"), ["r_control bench/r_control.py --may-pilot results/pilot"])
        self.assertFalse((k.state / "rreport.log").exists())
        envtxt = (out / "env.txt").read_text()
        self.env_lines(k, envtxt)
        self.assertRegex(envtxt, r"(?m)^pilot: load-r1 ")
        self.assertIn(f"\nPhase R pilot's further prompts: {further}\n", envtxt)
        self.assertNotIn("positive control:", envtxt)
        self.assertIn("12 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertEqual(len((out / "r_blocks.txt").read_text().splitlines()), 24)
        # the control's own checks of a pilot's env.txt find nothing
        RC = TN.TH._load(ROOT / "bench" / "r_control.py", "r_control_drv_t")
        self.assertEqual(RC.env_problems(envtxt, RPL.files(PREREG), further.split(",")), [])

    def test_the_mode_names(self):
        k = RDKit()
        p, out = self.drive(k, D_PILOT="load-r1")
        self.refused(k, p, out, "D_PILOT=load-r1 is a pilot of its own; unset D_RUN")
        p, out = self.drive(k, D_RUN="r2")
        self.refused(k, p, out, "D_RUN=r2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1, j1, k1, n1, p1 or q1, nor r1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-r2")
        self.refused(k, p, out, "load-k1, load-n1, load-p1 or load-q1, nor load-r1")
        p, out = self.drive(k, D_RUN=None)
        self.refused(k, p, out, "set D_RUN to d1, d2, d3, e1, f1, g1, h1, i1, m1, j1, k1, n1, p1 or q1, or r1")

    def test_the_arms_and_the_sub_blocks_are_r_predictions(self):
        line = f"  r1) ARMS={','.join(ARMS)}\n      REPEATS={RP.SUB_BLOCKS} ;;"
        self.assertEqual((ROOT / "bench" / "run_d.sh").read_text().count(line), 1)
        for new in (line.replace(",".join(ARMS), ",".join(ARMS[::-1])),
                    line.replace(f"REPEATS={RP.SUB_BLOCKS}", "REPEATS=6")):
            with self.subTest(new=new[:40]):
                k = RDKit()
                k.edit("bench/run_d.sh", line, new)
                p, out = self.drive(k)
                self.refused(k, p, out, "r1's arms and sub-blocks here are not analysis/r_predictions.py's")

    def test_the_seed_is_the_plans_and_no_other(self):
        # the driver writes no seed of its own: it passes the plan's, whatever SEED it was started with
        k = RDKit()
        k.constant("SEED", "17")
        p, out = self.drive(k, SEED="5")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_SCHEDULE_SEED"], "17")
        self.assertIn("\nrun: r1  seed: 17  arms: ", (out / "env.txt").read_text())
        for bad in ("", "x", "1 2"):
            with self.subTest(seed=bad):
                k = RDKit()
                k.constant("SEED", bad)
                p, out = self.drive(k)
                self.refused(k, p, out, f"bench/r_plan.py gives no seed for r1: '{bad}'")

    def test_the_hang_and_the_build_must_be_the_plans(self):
        self.each(lambda k: k.constant("HANG_S", "150"),
                  "Phase R's section gives the hang as 120 s, analysis/r_predictions.py as 150")
        self.each(lambda k: k.constant("BIN_SUFFIX", "-u0000000"), "Phase R's build is not Phase N's: -u0000000 ")
        self.each(lambda k: k.constant("BUILD_RECORD", "docs/builds/other.txt"), "Phase R's build is not Phase N's: ")

    def test_a_plan_or_a_section_that_cannot_be_read_refuses(self):
        def no_section(k):
            f = k.repo / "PREREGISTRATION.md"
            f.write_text(f.read_text().replace(phase_r_section(f.read_text()), ""))
            k.commit("no phase r")

        def other_old_file(k):
            sha = REGISTERED["qwen4-old"][0]
            f = k.repo / "PREREGISTRATION.md"
            text = f.read_text()
            sec = phase_r_section(text)
            self.assertEqual(sec.count(sha), 1)
            f.write_text(text.replace(sec, sec.replace(sha, "0" * 64)))
            k.commit("another old file")
        self.each(no_section, "PREREGISTRATION.md has no `## Phase R:` section")
        self.each(lambda k: (k.state / "r_constants").unlink(), "state/r_constants: No such file")
        self.each(lambda k: (k.state / "r_pilot").unlink(), "state/r_pilot: No such file")
        self.each(other_old_file, "REFUSED: bench/r_plan.py: REFUSED: Phase R's section gives the old file's first split")

    def test_an_unreadable_kernel_log_refuses(self):
        self.each(lambda k: (k.state / "klog_fail").write_text(""),
                  "the kernel log cannot be read (sudo -n journalctl -k): Phase R classes a crash from it")

    def test_other_sub_blocks_than_the_planning_outputs_refuse(self):
        def another(k):
            f = k.repo / "analysis" / "r_predictions_output.md"
            lines = f.read_text().splitlines()
            at = lines.index(RPL.SCHEDULE_HEAD) + 2
            lines[at], lines[at + 1] = lines[at + 1], lines[at]
            f.write_text("\n".join(lines) + "\n")
            k.commit("another order")
        self.each(another, "Phase R's sub-blocks are not the registered ones: REFUSED: the run order")

    def test_another_argv_than_phase_rs_refuses(self):
        def depth_one(k):
            # the copy's runner starts the old file's depth-1 arm with another draft sampling minimum
            f = k.repo / "bench" / "retest_runner.py"
            arm = RP.arm("old1", "c2")
            f.write_text(f.read_text() + "\n\n_as_built = arm_server_cmd\n\n\ndef arm_server_cmd(arm, *a, **kw):\n"
                         "    got = _as_built(arm, *a, **kw)\n"
                         f"    return got + [\"--no-mmap\"] if arm == {arm!r} else got\n")
            k.commit("another argv")
        self.each(depth_one, "an arm's server argv is not the one Phase R registers: ")

    def test_each_split_needs_its_fetch_scripts_check_file(self):
        for attr, by in (("old1", "fetch_quant.sh"), ("old2", "fetch_quant.sh"), ("new1", "bench/fetch_mtp1207.py")):
            for text in (None, "0" * 64 + "  x\n"):
                for env in self.BOTH:
                    with self.subTest(file=attr, text=text, env=env):
                        k = RDKit()
                        f = Path(f"{getattr(k, attr)}.sha256ok")
                        f.unlink()
                        if text:
                            f.write_text(text)
                        p, out = self.drive(k, **env)
                        self.refused(k, p, out, f"{getattr(k, attr)} has no check file from {by} matching the "
                                                f"registered ")

    def test_a_refusal_of_the_hash_stops_before_anything(self):
        self.each(lambda k: (k.state / "mmodels_fail").write_text(""),
                  "Phase R's model files are not the registered ones: REFUSED: x has sha256 y, not the registered z")

    def test_the_real_hash_passes_the_four_splits_it_is_given(self):
        k = RDKit()
        k.small_files()
        p, out = self.drive(k, retries={"1": "", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        envtxt = (out / "env.txt").read_text()
        self.assertIn("\nmodel check: checked: 4 files, 3 distinct, ", envtxt)
        for path, m in ((k.old1, "qwen4-old"), (k.old2, "qwen4-old-second"), (k.new1, "qwen4"),
                        (k.new2, "qwen4-old-second")):
            self.assertIn(f"\nmodel check: sha256 ok: {path} {k.shas[m]} ", envtxt)

    def test_the_two_files_swapped_are_refused(self):
        # one name and one size: only the bytes tell them apart, and the check files stay as fetched
        def swap(k):
            a, b = k.old1.read_bytes(), k.new1.read_bytes()
            k.old1.write_bytes(b)
            k.new1.write_bytes(a)
        for env in self.BOTH:
            with self.subTest(env=env):
                k = RDKit()
                k.small_files()
                swap(k)
                p, out = self.drive(k, **env)
                self.refused(k, p, out, "Phase R's model files are not the registered ones: ")
                for path, m in ((k.old1, "qwen4"), (k.new1, "qwen4-old")):
                    self.assertIn(f"{path} has sha256 {k.shas[m]}, not the registered ", p.stderr)

    def test_a_split_of_other_bytes_or_a_second_split_of_its_own_is_refused(self):
        def one_file(k):
            shutil.copy(k.old1, k.new1)

        def longer(k):
            k.new1.write_bytes(k.new1.read_bytes() + b"x")

        def second(k):
            k.old2.write_bytes(k.old2.read_bytes().replace(b"second", b"SECOND"))

        def its_own(k):
            data = k.new2.read_bytes()
            k.new2.unlink()
            k.new2.write_bytes(data)
        for setup, why in ((one_file, "{k.new1} has sha256 "), (longer, "{k.new1} is 26 bytes, not the registered 25"),
                           (second, "{k.old2} has sha256 "), (its_own, "{k.new2} is not a hard link to {k.old2}")):
            with self.subTest(setup=setup.__name__):
                k = RDKit()
                k.small_files()
                setup(k)
                p, out = self.drive(k)
                self.refused(k, p, out, "Phase R's model files are not the registered ones: ")
                self.assertIn(why.format(k=k), p.stderr)

    def test_r1_needs_a_passing_control_of_this_clean_commit(self):
        k = RDKit()
        (k.state / "rcontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the load pilot's control does not let Phase R run: refused: the control fails")
        k = RDKit()
        (k.repo / "results" / "pilot" / OLD_PILOT).rmdir()
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase R load pilot: run D_PILOT=load-r1 and bench/r_control.py on it first")
        k = RDKit()
        k.edit("PREREGISTRATION.md", "## Phase R:", "\n## Phase R:", commit=False)
        p, out = self.drive(k)
        self.refused(k, p, out, "tracked files are modified: the control's commit would not describe this tree")

    def test_the_control_reads_the_newest_load_pilot_and_no_other_can_be_named(self):
        k = RDKit()
        newest = k.repo / "results" / "pilot" / "rload_20000102_000000"
        newest.mkdir()
        (k.repo / "results" / "pilot" / "pload_20000103_000000").mkdir()
        older = str(k.repo / "results" / "pilot" / OLD_PILOT)
        p, out = self.drive(k, retries={"1": "", "2": ""}, R_PILOT=older)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([x.split()[2:4] for x in k.log("rcontrol.log")], [["--require", str(newest)]])

    def test_the_load_pilot_is_refused_when_none_may_run_or_the_tree_is_modified(self):
        k = RDKit()
        (k.state / "rmaypilot_fail").write_text("")
        p, out = self.drive(k, **self.PILOT)
        self.refused(k, p, out, "no further Phase R load pilot may run: refused: the one further pilot is used")
        k = RDKit()
        k.edit("PREREGISTRATION.md", "## Phase R:", "\n## Phase R:", commit=False)
        p, out = self.drive(k, **self.PILOT)
        self.refused(k, p, out, "tracked files are modified: a load pilot run now would admit no run")

    def test_the_controls_own_reading_of_the_earlier_pilots_is_obeyed(self):
        # bench/r_control.py itself, on the copy's results/pilot
        k = RDKit()
        (k.state / "rcontrol_real").write_text("")
        (k.repo / "results" / "pilot" / OLD_PILOT).rmdir()
        p, out = self.drive(k, **self.PILOT)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual((out / "r_may_pilot.txt").read_text(),
                         "pass: the load pilots under results/pilot leave room for another\n")
        k = RDKit()
        (k.state / "rcontrol_real").write_text("")
        hung = k.repo / "results" / "pilot" / OLD_PILOT / "r1"
        hung.mkdir()
        (hung / "HANG.json").write_text("{}")
        p, out = self.drive(k, **self.PILOT)
        self.refused(k, p, out, f"no further Phase R load pilot may run: refused: {OLD_PILOT}: ")
        self.assertIn("this phase does not run as registered", p.stderr)

    def test_a_retry_line_that_is_not_an_arm_and_a_sub_block_of_r1_stops_the_run(self):
        a, b = ARMS[1], ARMS[2]
        for line in (a, f"{a} 8", f"{a} x", f"{a} -1", "baseline 2", f"{a} 2 3", f"{a},{b} 2", f"{a};touch_x 2",
                     f"{a} 2;x"):
            with self.subTest(line=line):
                k = RDKit()
                p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
                self.assertEqual(p.returncode, 2, (line, p.stderr))
                self.assertIn("retries_1.txt holds a line that is not ARM SUBBLOCK of this r1 run",
                              (out / "STOPPED.txt").read_text())
                self.assertEqual(k.runs_log(), "sq1 complete\n")
                self.restored(k, p, out)

    def test_a_report_that_does_not_exit_0_stops_the_run(self):
        for n, rc, ran in (("1", "1", ["sq1"]), ("1", "2", ["sq1"]), ("1", "3", ["sq1"]),
                           ("2", "1", ["sq1", f"retry_{ARMS[0]}_rep7"])):
            with self.subTest(round=n, rc=rc):
                k = RDKit()
                (k.state / f"rreport_rc_{n}").write_text(rc)
                p, out = self.drive(k, retries={"1": f"{ARMS[0]} 7\n", "2": f"{ARMS[0]} 7\n"} if n == "2" else
                                    {"1": "", "2": ""})
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(f"no retries chosen for Phase R ({n}): no retries: one reason keeps half ",
                              (out / "STOPPED.txt").read_text())
                self.assertEqual(k.runs_log(), "".join(f"{d} complete\n" for d in ran))
                self.assertFalse((out / "RUN_COMPLETE").exists())
                self.restored(k, p, out)

    def test_the_reports_own_refusal_of_the_square_stops_the_run(self):
        # analysis/r_report.py itself: the stand-in runner writes no manifest
        k = RDKit()
        (k.state / "rreport_real").write_text("")
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertRegex((out / "STOPPED.txt").read_text(),
                         r"no retries chosen for Phase R \(1\): no retries: \S*sq1/manifest\.json is missing")
        self.assertEqual(k.runs_log(), "sq1 complete\n")
        self.restored(k, p, out)

    def test_a_hang_no_warm_up_a_failed_check_or_no_marker_stops_the_run_and_the_pilot(self):
        retry = f"retry_{ARMS[0]}_rep0"
        for env, d, mode, why, ran in (
                ({}, "sq1", "hang4", "hang: sq1: ", ["sq1 hang4"]),
                ({}, "sq1", "nowarm", "no warm-up: sq1: ", ["sq1 nowarm"]),
                ({}, "sq1", "gatefail", "failed after a crash", ["sq1 gatefail"]),
                ({}, "sq1", "neither", "sq1 wrote neither RUN_COMPLETE.json nor RUN_FAILED.json", ["sq1 neither"]),
                ({}, retry, "hang4", f"hang: {retry}: ", ["sq1 complete", f"{retry} hang4"]),
                ({}, retry, "neither", f"{retry} wrote neither", ["sq1 complete", f"{retry} neither"]),
                (self.PILOT, "r1", "hang4", "hang: r1: ", ["r1 hang4"]),
                (self.PILOT, "r1", "nowarm", "no warm-up: r1: ", ["r1 nowarm"])):
            with self.subTest(dir=d, mode=mode):
                k = RDKit()
                p, out = self.drive(k, modes={d: mode}, retries={"1": f"{ARMS[0]} 0\n", "2": ""}, **env)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(why, (out / "STOPPED.txt").read_text())
                self.assertEqual(k.runs_log().splitlines(), ran)
                self.assertFalse((out / "RUN_COMPLETE").exists())
                self.restored(k, p, out)


if __name__ == "__main__":
    unittest.main()
