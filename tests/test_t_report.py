"""analysis/t_report.py end to end: a run directory that bench/t_run.py writes (its host checks and preflight real,
every program, card and journal a stand-in) holding Phase S's judged records as the second host's, read by the
report. The records are S's, so what the report computes for this phase's conditions must be what S's report
computed for them; each gate is then broken in turn.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_t as TT
import tests.test_t_driver as TD

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import g_report as G  # noqa: E402
import n_report as NR  # noqa: E402
import s_judge as J  # noqa: E402
import s_plan  # noqa: E402
import s_report as SR  # noqa: E402
import t_report as R  # noqa: E402
import t_run  # noqa: E402

T = R.T
TC = R.TC
ARMS = list(T.ARMS)
S_DIR = ROOT / T.S_RUN
HEAD = "cd" * 20
PILOT = "tload_20261230_000000"
QUIET = "SSH connections to the second host from the driver's start to its end: 0\n"


def swapper():
    """Phase S's strings as the second host's: its home, and the S build's file hashes as this host's build's."""
    study, _, why = NR.read_build()
    host, host_why = TC.build()
    assert study and host, (why, host_why)
    shas = {sha: host["files"][name] for name, sha in study["files"].items() if name in host["files"]}

    def swap(v):
        if isinstance(v, str):
            return shas.get(v, v).replace(R.S_HOME, T.HOME_DIR + "/")
        if isinstance(v, list):
            return [swap(x) for x in v]
        if isinstance(v, dict):
            return {swap(k): (x if k == "server_log" else swap(x)) for k, x in v.items()}
        return v
    return swap, host


def s_record(arm: str, s: int, swap) -> dict:
    res = swap(json.loads((S_DIR / "sq1" / f"{arm}__rep{s}.json").read_text(encoding="utf-8")))
    for srv in res["servers"]:
        srv["argv"][2] = T.SERVER_CPUS
        srv["cpus_allowed"] = T.SERVER_CPUS
    return res


def manifest(host: dict, arms: list[str], block: int | None) -> dict:
    """The manifest the runner is to write on the second host, with what the registration leaves free."""
    template = json.loads((S_DIR / "sq1" / "manifest.json").read_text(encoding="utf-8"))
    man = R.expected_manifest(template, R.second_host(host), arms, block)
    man.update({k: template[k] for k in R.FREE if k in template})
    man["created"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    man["runner_sha256"] = R.PR.runner_sha256()
    return man


def write_square(d: Path, host: dict, swap, arms: list[str], block: int | None, subs, edit=None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(manifest(host, arms, block)), encoding="utf-8")
    for arm in arms:
        for s in subs(arm):
            res = s_record(arm, s, swap)
            if block is not None:
                res.update(block=s)
                res.pop("repeat", None)
            if edit:
                edit(arm, s, res)
            # a retry's one repetition is its rep0 (analysis/g_report.py record_path)
            name = f"{arm}__rep{s if block is None else 0}.json"
            (d / name).write_text(json.dumps(res), encoding="utf-8")


class Stand:
    """The programs bench/t_run.py runs on the second host, answered as they would there. `answers` replaces what
    one of them prints, by name."""

    def __init__(self, build: dict, answers: dict | None = None):
        self.build, self.answers = build, answers or {}

    def __call__(self, argv, **kw):
        a = [str(x) for x in argv]
        for name, text in self.answers.items():
            if name in a:
                return subprocess.CompletedProcess(a, 0, text, "")
        out = ""
        if a[:2] == ["systemctl", "is-active"]:
            if a[-1] == t_run.t_watch.BOOT_SERVICE:
                return subprocess.CompletedProcess(a, 0, "active\n", "")
            return subprocess.CompletedProcess(a, 3, "inactive\n", "")
        if a[0] == "journalctl":
            out = "2026-12-30T00:00:00+0800 h kernel: x\n"
        elif a[1:2] == ["bench/t_klog.py"]:
            out = "-- No entries --\n"
        elif a[0] == "git" and a[1] == "-C":
            out = {"HEAD": self.build["commit"], "HEAD^{tree}": self.build["tree"]}.get(a[-1], "") + "\n"
            if a[3] == "status":
                out = ""
        elif a[:2] == ["git", "rev-parse"]:
            out = HEAD + "\n"
        elif a[:2] == ["git", "status"]:
            out = ""
        elif a[-1] == "--version":
            out = f"version: 1 (commit {self.build['version_commit']})\n"
        elif a[-1] == "--list-devices":
            out = f"  CUDA0: NVIDIA GeForce RTX 3090 ({T.CUDA_TOTAL_MIB} MiB, 23000 MiB free)\n"
        else:
            raise AssertionError(f"an unexpected program: {a}")
        return subprocess.CompletedProcess(a, 0, out, "")


def samples(start: float) -> list[dict]:
    return [TD.sample(start + i) for i in range(-10, 40)]


class Run:
    """One run directory as bench/t_run.py writes it. `edit` may change a record of sq1 (arm, sub-block, record);
    each retry round the report's own `retries` names is then run from S's records. `refused` expects the driver
    to stop before its directory, with `answers` and `mocks` making the host fail a check."""

    def __init__(self, edit=None, refused: bool = False, answers: dict | None = None, mocks=()):
        self.answers, self.mocks = answers, mocks
        self.tmp = tempfile.TemporaryDirectory(prefix="qwen4-t-report-")
        self.d = Path(self.tmp.name)
        self.swap, self.build = swapper()
        self.edit = edit
        self.retried: list[tuple[int, str, int]] = []
        for rel in ("PREREGISTRATION.md", T.BUILD_RECORD):
            (self.d / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, self.d / rel)
        self.files = []
        self.shas = {}
        for m, rel, sha, _ in s_plan.files():
            p = self.d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
            self.files.append((m, rel, sha, 1))
            self.shas[p] = sha
        self.shas[self.d / t_run.S.PROMPTS] = t_run.S.PROMPTS_SHA
        for rel, sha in (answers or {}).pop("sha256", {}).items():
            self.shas[self.d / rel] = sha
        # the registered section as printed with the real file list and stop file: its figures are Phase S's
        # analysis, and it names the stop file, both of which are replaced below
        self.section = T.section()
        with self.patched():
            rc = t_run.main(["--pilot-dir", str(self.d / "results" / "pilot" / PILOT)])
        if refused:
            self.rc = rc
            return
        if rc != 0:
            raise AssertionError(f"t_run.main returned {rc}: {self.said.getvalue()[-2000:]}")
        (self.out,) = (self.d / "results").glob("t1_*")
        (self.out / "ACTIVITY.txt").write_text("No other work on the host. (/home/someone/log)\n" + QUIET,
                                               encoding="utf-8")

    def square(self, drv, name: str) -> None:
        write_square(drv.out / name, self.build, self.swap, ARMS, None, SR.subs, self.edit)

    def retry(self, drv, n: int, prefix: str) -> None:
        for arm, s in R.retries(drv.out, n):
            self.retried.append((n, arm, s))
            write_square(drv.out / f"{prefix}_{arm}_rep{s}", self.build, self.swap, [arm], s, lambda a, s=s: [s])

    def watcher(self, drv, median) -> None:
        (drv.out / "watch.jsonl").write_text("".join(json.dumps(x) + "\n" for x in samples(time.time())),
                                             encoding="utf-8")

    @contextlib.contextmanager
    def patched(self):
        self.said = io.StringIO()
        stand = Stand(self.build, self.answers)
        patches = [mock.patch.object(t_run, "ROOT", self.d), mock.patch.object(t_run, "own_cgroup", lambda: self.d),
                   mock.patch.object(t_run, "runner_env", lambda p, b, s: {"BENCH_S_RUN": "on", "PATH": "/x",
                                                                           "LLAMA_SERVER_BIN": s}),
                   mock.patch.object(t_run, "host_facts", lambda: [f"kernel: {T.KERNEL}"]),
                   mock.patch.object(t_run, "kernel_release", lambda: T.KERNEL),
                   mock.patch.object(t_run, "meminfo", lambda key: 30 << 20),
                   mock.patch.object(t_run, "loadavg", lambda: 0.1),
                   mock.patch.object(T, "STOP_FILE", str(self.d / "stop")),
                   mock.patch.object(T, "section", lambda: self.section),
                   mock.patch.object(t_run.subprocess, "run", stand),
                   mock.patch.object(t_run, "sha256", lambda p: self.shas[Path(p)]),
                   mock.patch.object(t_run.HB, "file_problems", lambda *a: []),
                   mock.patch.object(s_plan, "files", lambda: self.files),
                   mock.patch.object(t_run.t_watch, "Card", TD.FakeCard),
                   mock.patch.object(t_run.t_watch, "service_started", lambda: "5"),
                   mock.patch.object(t_run.t_watch, "packages_changed", lambda since: False),
                   mock.patch.object(t_run.t_watch, "cpu_median", lambda f: 0.3),
                   mock.patch.object(t_run.t_watch, "EVERY_S", 0),
                   mock.patch.object(t_run.signal, "signal", lambda *a: None),
                   mock.patch.object(t_run, "pilot_history", lambda: []),
                   mock.patch.object(t_run.Driver, "start_watcher", lambda drv, m: self.watcher(drv, m)),
                   mock.patch.object(t_run.Driver, "run_square", lambda drv, name, **kw: self.square(drv, name)),
                   mock.patch.object(t_run.Driver, "retry_round", lambda drv, n, pre: self.retry(drv, n, pre)),
                   mock.patch.object(t_run.Driver, "stop_watcher", lambda drv: None),
                   mock.patch.object(t_run.Driver, "end_runners", lambda drv: None),
                   mock.patch.object(sys, "stdout", self.said), mock.patch.object(sys, "stderr", self.said),
                   *self.mocks]
        with self.passing():
            for p in patches:
                p.start()
            try:
                yield
            finally:
                for p in reversed(patches):
                    p.stop()

    @contextlib.contextmanager
    def passing(self):
        """The load pilot's control, its history and its commit, which tests.test_t_control holds."""
        verdict = {"verdict": "pass", "reasons": [], "commit": HEAD, "cpu_median_cores": 0.3}
        with mock.patch.object(TC, "control", lambda d: verdict), mock.patch.object(TC, "history", lambda r: []), \
                mock.patch.object(G, "pilot_commit_problems", lambda *a: []):
            yield

    def analyse(self) -> dict:
        with self.passing():
            return R.analyse(self.out)


_RUN: list = []


def clean() -> Run:
    if not _RUN:
        _RUN.append(Run())
    return _RUN[0]


def tearDownModule():
    for r in _RUN:
        r.tmp.cleanup()
    _RUN.clear()
    TT.tearDownModule()


class TheCleanRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_ = clean()
        cls.got = cls.run_.analyse()

    def test_the_drivers_directory_passes_every_gate(self):
        data, j = self.got["data"], self.got["judgement"]
        self.assertEqual((j["gated"], j["why_gated"]), (False, []))
        self.assertEqual(data["material"], [])
        self.assertEqual(self.run_.retried, [])
        self.assertEqual(len(data["counted"]), sum(len(SR.subs(a)) for a in ARMS))

    def test_the_conditions_come_out_as_phase_ss(self):
        j = R.of_this_phase(self.got["judgement"])
        study = R.of_this_phase(J.judge(R.s_data(), []))

        def by_key(judgement: dict) -> dict:
            return {(c["cond"], c["family"], tuple(c["depths"])): c["m"] for c in judgement["comparisons"]}
        here, there = by_key(j), by_key(study)
        self.assertEqual(sorted(here), sorted(there))
        for key, m in here.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(m, there[key], places=12)
        self.assertEqual({c: (j["conditions"][c]["depth"], j["conditions"][c]["borne_out"]) for c in T.CONDITIONS},
                         {c: (2, True) for c in T.CONDITIONS})
        self.assertEqual(sorted(j["crash"]), sorted(a for a in ARMS if not a.startswith("baseline")))

    def test_the_predictions_and_the_readmes_rows(self):
        j = R.of_this_phase(self.got["judgement"])
        data = self.got["data"]
        pairs = R.pairs_against_s(data, R.s_data())
        self.assertEqual([(p["n"], p["why"], p["held"]) for p in R.predictions(j, data, pairs)],
                         [(n, None, True) for n in (1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4)])
        rows = {key: (text, sentence) for key, text, sentence in T.outcomes()}
        for cond in T.CONDITIONS:
            within = J.find(j["comparisons"], "U", cond, 2)["within"]
            label, sentence = rows["within" if within else "not shown"]
            self.assertEqual(R.outcome_of(j, cond), f"{label}: {sentence.replace('{on|off}', cond)}")

    def test_the_report_is_printed_and_names_no_home(self):
        out, err = io.StringIO(), io.StringIO()
        with self.run_.passing(), contextlib.redirect_stdout(out), mock.patch.object(sys, "stderr", err):
            rc = R.main([str(self.run_.out)])
        text = out.getvalue()
        self.assertEqual(rc, 0, err.getvalue()[-3000:] + text[-3000:])
        for part in (f"# Phase T, {self.run_.out.name}: ", "## Predictions", "## Beside Phase S",
                     "## Texts and draft counts", "## The second host during the run", "No other work on the host.",
                     "- depth 2 is borne out here", "- 3, thinking off: depth 3 over no speculation within "):
            self.assertIn(part, text)
        self.assertNotIn("the README keeps its setting and says", text)
        self.assertNotIn("/home/thc1006", text)
        self.assertIn("(/home/<user>/log)", text)

    def test_no_activity_no_report(self):
        d = self.run_.d / "copy-no-activity"
        shutil.copytree(self.run_.out, d / self.run_.out.name)
        f = d / self.run_.out.name / "ACTIVITY.txt"
        for text in (None, "No other work on the host.\n", QUIET + QUIET, "  " + QUIET):
            with self.subTest(text=text):
                f.unlink(missing_ok=True)
                if text is not None:
                    f.write_text(text, encoding="utf-8")
                with mock.patch.object(sys, "stderr", io.StringIO()), \
                        contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(R.main([str(d / self.run_.out.name)]), 1)
                self.assertEqual(out.getvalue(), "")


class TheGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_ = clean()
        with cls.run_.passing():
            cls.data = R.load(cls.run_.out)

    def why(self, edit=None, data=None) -> tuple[list[str], list[str]]:
        """gates() on a copy of the run after `edit` changes it; (every reason, the material ones)."""
        d = Path(tempfile.mkdtemp(dir=self.run_.d)) / self.run_.out.name
        shutil.copytree(self.run_.out, d, ignore=shutil.ignore_patterns("*__rep*.json"))
        self.addCleanup(shutil.rmtree, d.parent)
        if edit:
            edit(d)
        base = data or self.data
        one = dict(base, material=list(base["material"]), problems=list(base["problems"]))
        with self.run_.passing():
            return R.gates(d, one), one["material"]

    def gated(self, edit, text: str, material: bool = False) -> None:
        why, mat = self.why(edit)
        self.assertTrue(any(text in x for x in why), (text, why[:5]))
        self.assertEqual(any(text in x for x in mat), material, (text, mat[:5]))

    def test_the_run_as_written_has_none(self):
        self.assertEqual(self.why()[0], [])

    def test_each_line_of_env_txt(self):
        def without(start: str):
            def edit(d: Path) -> None:
                env = (d / "env.txt").read_text(encoding="utf-8").splitlines()
                kept = [x for x in env if not x.startswith(start)]
                self.assertLess(len(kept), len(env), start)
                (d / "env.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
            return edit
        for start, text, material in (("pilot: ", "not a pilot", False), ("git: ", "one commit", False),
                                      ("positive control: ", "one commit", False),
                                      ("positive control: ", "names no load pilot that passed", False),
                                      ("kernel log: ", "kernel log was read before", False),
                                      ("kernel: ", "the registered kernel", False),
                                      ("build's record: ", "every file of the build", True),
                                      ("build's clone: ", "build's clone", True),
                                      ("model file ", "two splits hashed", True),
                                      ("at the end: ", "unchanged at the run's end", False),
                                      ("card: ", "offsets 0 and the limit 350 W", False)):
            with self.subTest(start=start):
                self.gated(without(start), text, material)

    def test_the_card_and_the_markers(self):
        self.gated(lambda d: (d / "gpu_state_after.txt").write_text("{}\n", encoding="utf-8"), "offsets 0")
        self.gated(lambda d: (d / "RUN_COMPLETE").unlink(), "did not write RUN_COMPLETE")
        for name in ("STOPPED.txt", "INTERFERENCE.json", "sq1/HANG.json"):
            with self.subTest(name=name):
                self.gated(lambda d, n=name: (d / n).write_text("{}", encoding="utf-8"), name.split("/")[-1])
        self.gated(lambda d: (d / "ACTIVITY.txt").unlink(), "ACTIVITY.txt")
        self.gated(lambda d: (d / "ACTIVITY.txt").write_text(QUIET.replace(": 0", ": 2"), encoding="utf-8"),
                   "records 2 SSH connections to the second host")

    def test_what_leaves_every_prediction_unscored(self):
        def stopped(d: Path) -> None:
            (d / "STOPPED.txt").write_text("x\n", encoding="utf-8")

        def connected(d: Path) -> None:
            (d / "ACTIVITY.txt").write_text(QUIET.replace(": 0", ": 1"), encoding="utf-8")

        start = R.epoch(self.data["man"]["created"])

        def clock(d: Path) -> None:
            (d / "watch.jsonl").write_text("".join(json.dumps(TD.sample(start + i, gpu={"mem_mhz": 9751})) + "\n"
                                                   for i in range(-10, 40)), encoding="utf-8")

        def cut_off(d: Path) -> None:
            (d / "RUN_COMPLETE").unlink()
        for edit, text in ((stopped, "STOPPED.txt"), (connected, "1 SSH connections"), (clock, "memory clock"),
                           (cut_off, "did not write RUN_COMPLETE"),
                           (None, None)):
            with self.subTest(text=text):
                d = Path(tempfile.mkdtemp(dir=self.run_.d)) / self.run_.out.name
                shutil.copytree(self.run_.out, d, ignore=shutil.ignore_patterns("*__rep*.json"))
                self.addCleanup(shutil.rmtree, d.parent)
                if edit:
                    edit(d)
                one = dict(self.data, material=[], problems=[])
                with self.run_.passing():
                    R.gates(d, one)
                if text is None:
                    self.assertEqual(one["interference"], [])
                else:
                    self.assertTrue(any(text in x for x in one["interference"]), one["interference"])

    def test_the_load_pilot(self):
        def edit(d: Path) -> None:
            env = (d / "env.txt").read_text(encoding="utf-8").replace(f"pilot commit {HEAD}", "pilot commit " + "ef" * 20)
            (d / "env.txt").write_text(env, encoding="utf-8")
        self.gated(edit, "not the commit env.txt gives")
        d = Path(tempfile.mkdtemp(dir=self.run_.d)) / self.run_.out.name
        shutil.copytree(self.run_.out, d, ignore=shutil.ignore_patterns("*__rep*.json"))
        self.addCleanup(shutil.rmtree, d.parent)
        verdict = {"verdict": "fail", "reasons": ["a hang"], "commit": HEAD, "cpu_median_cores": 0.3}
        with mock.patch.object(TC, "control", lambda p: verdict):
            self.assertIn("does not pass its control: a hang", " ".join(R.watch_problems(
                d, (d / "env.txt").read_text(encoding="utf-8"), self.data["man"])[0]))

    def test_the_watch(self):
        start = R.epoch(self.data["man"]["created"])

        def watch(rows):
            return lambda d: (d / "watch.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows),
                                                            encoding="utf-8")
        self.gated(watch([TD.sample(start + i, gpu={"mem_mhz": 9751}) for i in range(-10, 40)]), "memory clock")
        self.gated(watch([TD.sample(start + i, gpu={"util": 0}) for i in range(-10, 40)]), "no sample under load")
        self.gated(watch([TD.sample(start + i, gpu={"proc_use": {"ours": 0, "other": 0}}) for i in range(-10, 40)]),
                   "no sample in which NVML's per-process reading gives a run server")
        self.gated(watch([TD.sample(start + i) for i in range(5, 40)]), "does not cover the run")
        self.gated(watch([TD.sample(start + i) for i in range(-100, -40)]), "does not cover the run")
        self.gated(lambda d: (d / "watch.jsonl").write_text("x\n", encoding="utf-8"), "are not samples")

    def test_a_manifest_that_differs_and_a_pilot_directory(self):
        for key, value in (("client_cpus", [8, 9, 10]), ("host", "somewhere")):
            d = Path(tempfile.mkdtemp(dir=self.run_.d)) / self.run_.out.name
            shutil.copytree(self.run_.out, d)
            self.addCleanup(shutil.rmtree, d.parent)
            man = json.loads((d / "sq1" / "manifest.json").read_text(encoding="utf-8"))
            man[key] = value
            (d / "sq1" / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
            with self.run_.passing():
                got = R.load(d)["material"]
            with self.subTest(key=key):
                if key in R.FREE:
                    self.assertEqual(got, [])
                else:
                    self.assertTrue(any(f"manifest {key} is" in x for x in got), got[:3])
        pilot = self.run_.d / "results" / "pilot" / self.run_.out.name
        shutil.copytree(self.run_.out, pilot, ignore=shutil.ignore_patterns("*__rep*.json"))
        self.addCleanup(shutil.rmtree, pilot)
        with self.run_.passing():
            self.assertIn("env.txt does not record a run of this phase that is not a pilot",
                          R.gates(pilot, dict(self.data, material=[], problems=[])))


class TheRetries(unittest.TestCase):
    def test_a_crashed_arm_run_is_run_again_and_counted(self):
        arm = ARMS[1]

        def crash(a: str, s: int, res: dict) -> None:
            if (a, s) == (arm, 2):
                res["crashed"] = [{"class": "X", "phase": "measure", "exposure_prompt_tokens": 0}]
                res["rows"] = []
        run = Run(edit=crash)
        self.addCleanup(run.tmp.cleanup)
        self.assertEqual(run.retried, [(1, arm, 2)])
        got = run.analyse()
        self.assertEqual(got["data"]["counted"].get((arm, 2)), "retry",
                         {k: x["why"] for k, x in got["data"]["runs"].items() if k[1:] == (arm, 2)})
        self.assertEqual(got["judgement"]["why_gated"], [])
        lines = "\n".join(R.arm_run_lines(got["data"]))
        self.assertIn(f"- retry {arm} sub-block 2: counted", lines)


class TheScoring(unittest.TestCase):
    """Each of the registration's predictions, scored or not, and the README's row, on a clean run's judgement."""

    @classmethod
    def setUpClass(cls):
        cls.run_ = clean()
        cls.got = cls.run_.analyse()
        cls.data = cls.got["data"]
        cls.j = R.of_this_phase(cls.got["judgement"])
        cls.pairs = R.pairs_against_s(cls.data, R.s_data())

    def scores(self, j=None, pairs=None, **data) -> list[dict]:
        return R.predictions(j or self.j, dict(self.data, **data), pairs or self.pairs)

    def test_interference_or_material_scores_nothing(self):
        for kw in ({"interference": ["the run has INTERFERENCE.json"]}, {"material": ["a manifest differs"]}):
            with self.subTest(kw=list(kw)):
                got = self.scores(**kw)
                self.assertEqual({p["why"] for p in got}, {next(iter(kw.values()))[0]})
                self.assertEqual({p["held"] for p in got}, {None})

    def test_a_run_without_verdicts_scores_the_known_negative_alone(self):
        got = self.scores(dict(self.j, gated=True, why_gated=["a missing record"]))
        self.assertEqual((got[0]["n"], got[0]["why"], got[0]["held"]), (1, None, True))
        self.assertEqual({p["why"] for p in got[1:]}, {"a missing record"})

    def test_a_failed_known_negative_scores_the_first_alone(self):
        got = self.scores(dict(self.j, kn=dict(self.j["kn"], holds=False)))
        self.assertEqual((got[0]["why"], got[0]["held"]), (None, False))
        self.assertEqual({p["why"] for p in got[1:]}, {"the known negative fails"})
        got = self.scores(dict(self.j, kn=dict(self.j["kn"], holds=None)))
        self.assertEqual({p["why"] for p in got}, {"the known negative is not judged"})

    def test_each_direction_and_range_on_its_own(self):
        conds = dict(self.j["conditions"], off=dict(self.j["conditions"]["off"], depth=None))
        got = {p["what"]: p for p in self.scores(dict(self.j, conditions=conds))}
        self.assertEqual(got["thinking off: the rule gives depth 2 and bears it out"]["why"], "no decision at off")
        self.assertTrue(got["thinking on: the rule gives depth 2 and bears it out"]["held"])
        comps = [dict(c, why="not judged here") if (c["family"], c["cond"], c["depths"][0]) == ("E", "on", 3) else c
                 for c in self.j["comparisons"]]
        got = self.scores(dict(self.j, comparisons=comps))
        self.assertEqual([p["why"] for p in got if p["why"]], ["not judged here"])

    def test_each_can_be_wrong(self):
        lo, hi = T.e_range(T.s_figures()["e"]["off", 2])
        comps = [dict(c, shown=False) if (c["family"], c["cond"]) == ("L", "on") else
                 dict(c, m=math.log(10)) if (c["family"], c["cond"], c["depths"][0]) == ("E", "off", 2) else c
                 for c in self.j["comparisons"]]
        conds = dict(self.j["conditions"], on=dict(self.j["conditions"]["on"], borne_out=False),
                     off=dict(self.j["conditions"]["off"], depth=3))
        got = self.scores(dict(self.j, comparisons=comps, conditions=conds))
        self.assertEqual(sorted(p["what"] for p in got if p["held"] is False), sorted([
            "thinking on: the rule gives depth 2 and bears it out",
            "thinking off: the rule gives depth 2 and bears it out",
            "thinking on: depth 1 shown more than 2 % slower than depth 2",
            f"thinking off: depth 2 over no speculation within {lo} to {hi}"]))

    def test_a_connection_lets_a_run_be_run_again(self):
        d = Path(tempfile.mkdtemp(dir=self.run_.d)) / self.run_.out.name
        shutil.copytree(self.run_.out, d, ignore=shutil.ignore_patterns("*__rep*.json"))
        self.addCleanup(shutil.rmtree, d.parent)
        with mock.patch.object(SR, "not_run_again", lambda run_dir, data: True):
            for text, final in ((QUIET, True), (QUIET.replace(": 0", ": 1"), False), (None, True)):
                with self.subTest(text=text):
                    (d / "ACTIVITY.txt").unlink(missing_ok=True)
                    if text is not None:
                        (d / "ACTIVITY.txt").write_text(text, encoding="utf-8")
                    self.assertEqual(R.not_run_again(d, self.data), final)
            (d / "ACTIVITY.txt").write_text(QUIET.replace(": 0", ": 1"), encoding="utf-8")
            with mock.patch.object(R, "committed_runs", lambda: [d]), self.run_.passing():
                self.assertFalse(R.other_runs(self.run_.d / "t1_00000000_000000")[d.name]["final"])

    def test_the_fourth_prediction(self):
        first, second = list(self.pairs)[:2]
        for changed, held, why in (({}, True, None), ({first: False}, False, None),
                                   ({first: None}, None, "1 arm-and-prompt pairs have no counted response"),
                                   ({first: False, second: None}, False, None)):
            with self.subTest(changed=changed):
                p = self.scores(pairs={**self.pairs, **changed})[-1]
                self.assertEqual((p["n"], p["held"], p["why"]), (4, held, why))

    def test_the_readmes_row(self):
        conds = self.j["conditions"]
        for depth, borne, text in ((3, False, "gave depth 3 with thinking on; the README's setting stays."),
                                   (0, False, "gave no speculation with thinking on; the README's setting stays."),
                                   (2, False, "gave depth 2 with thinking on without bearing it out"),
                                   (None, False, "A second host reached no decision with thinking on.")):
            with self.subTest(depth=depth, borne=borne):
                one = dict(self.j, conditions=dict(conds, on=dict(conds["on"], depth=depth, borne_out=borne)))
                self.assertIn(text, R.outcome_of(one, "on"))
        gated = dict(self.j, gated=True, why_gated=["a hang"])
        self.assertEqual(R.outcome_of(gated, "on"),
                         "no verdicts after the one rerun: A run on a second host gave no verdicts: a hang.")
        self.assertEqual(R.outcome_of(gated, "on", "none yet"), "none yet")

    def test_a_run_without_verdicts_and_the_rerun(self):
        d = clean().out
        earlier = "t1_00000000_000000"
        with mock.patch.object(SR, "not_run_again", lambda run_dir, data: False):
            self.assertTrue(R.standing(d, self.data, {}).startswith("none yet"))
            self.assertEqual(R.standing(d, self.data, {earlier: {"why": ["a hang"], "final": False}}), "")
            self.assertTrue(R.standing(d, self.data, {earlier: {"why": [], "final": False}}).startswith("not judged"))
        with mock.patch.object(SR, "not_run_again", lambda run_dir, data: True):
            self.assertEqual(R.standing(d, self.data, {}), "")


class TheRunnersManifests(unittest.TestCase):
    """What the runner itself writes for a retry round is what the report expects (this module's other run
    directories take their manifests from the report's own function)."""

    def test_a_retrys(self):
        k, arm = TT.kit(), ARMS[2]
        out = k.t / f"retry-{time.monotonic_ns()}"
        p = k.run(timeout=900, BENCH_OUT=str(out), BENCH_ARMS=arm, BENCH_ORDER="cyclic", BENCH_BLOCK="1",
                  BENCH_REPEATS="1")
        self.assertTrue((out / "manifest.json").exists(), p.stdout[-2000:] + p.stderr[-2000:])
        man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        template = json.loads((S_DIR / "sq1" / "manifest.json").read_text(encoding="utf-8"))
        build = TC.NB.read_record(k.trec_sha, k.repo, rel=T.BUILD_RECORD)
        got = TT.as_the_second_host(k, man, template)
        with mock.patch.object(T, "BUILD_RECORD_SHA", k.trec_sha), mock.patch.object(T, "SERVER_CPUS", TT.CPUS), \
                mock.patch.object(TC, "CLIENT_CPUS", man["client_cpus"]):
            expected = R.expected_manifest(template, R.second_host(build), [arm], 1)
        self.assertEqual(R.manifest_problems(got, "retry", expected, retry=True), [])
        self.assertEqual(sorted(got["pin_arms"]), [arm])


class ThePreflight(unittest.TestCase):
    """Each check of the driver's before anything is sent: a refused one writes no directory."""

    def refused(self, text: str, **kw) -> None:
        run = Run(refused=True, **kw)
        self.addCleanup(run.tmp.cleanup)
        said = run.said.getvalue()
        self.assertEqual(run.rc, 3, said[-2000:])
        self.assertEqual(list((run.d / "results").glob("t1_*")), [])
        why = next(x for x in said.splitlines() if x.startswith("STOPPED: "))
        self.assertIn(text, why)

    def test_the_build(self):
        _, build = swapper()
        for name, value, text in (("--version", "version: 1 (commit 0000000)\n", "llama-server --version names"),
                                  ("--list-devices", "CUDA0: x (24123 MiB, 1 MiB free)\n", "does not give 24115"),
                                  ("status", "?? x\n", "nothing modified"),
                                  ("HEAD", "0" * 40 + "\n", "nothing modified")):
            with self.subTest(name=name):
                self.refused(text, answers={name: value})
        with self.subTest("a file of the build differs"):
            self.refused("differs", mocks=[mock.patch.object(t_run.HB, "file_problems", lambda *a: ["x differs"])])

    def test_the_files_and_the_tree(self):
        first = s_plan.files()[0][1]
        self.refused(f"{first} is not the registered file", answers={"sha256": {first: "0" * 64}})
        self.refused(f"{t_run.S.PROMPTS} is not the registered file",
                     answers={"sha256": {t_run.S.PROMPTS: "0" * 64}})
        # git status --porcelain --untracked-files=no of the run's clone, then the build clone's
        real = Stand.__call__

        def modified(stand, argv, **kw):
            if [str(x) for x in argv][:3] == ["git", "status", "--porcelain"]:
                return subprocess.CompletedProcess(argv, 0, " M bench/x.py\n", "")
            return real(stand, argv, **kw)
        self.refused("1 modified tracked files", mocks=[mock.patch.object(Stand, "__call__", modified)])

    def test_the_host(self):
        for mocks, text in (([mock.patch.object(t_run, "loadavg", lambda: 2.0)], "the load average is 2.0"),
                            ([mock.patch.object(t_run.t_watch, "service_started", lambda: "unreadable: exit 1")],
                             "the boot service's start is unreadable"),
                            ([mock.patch.object(t_run, "registration_problems", lambda t: ["no section"])],
                             "no section")):
            with self.subTest(text=text):
                self.refused(text, mocks=mocks)
        self.refused("the kernel log is not readable", answers={"-n": "-- No entries --\n"})


class TheHostLines(unittest.TestCase):
    def test_anothers_use_says_how_much_of_it_was_under_load(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        def at(t, util, other, procs=None):
            gpu = {"util": util, "proc_use": {"ours": 0, "other": other}}
            if procs is not None:
                gpu["procs"] = procs
            return TD.sample(float(t), gpu=gpu)
        samples = [at(1, T.LOAD_UTIL, 20), at(2, T.LOAD_UTIL - 1, 30), at(3, 90, 20, []),
                   at(4, 90, T.OTHER_UTIL - 1)]
        (d / "watch.jsonl").write_text("".join(json.dumps(x) + "\n" for x in samples), encoding="utf-8")
        self.assertIn("used 10 % or more of the card: 3, the most 30 %, 1 of them under load with a server of the run",
                      "\n".join(R.host_lines(d)))


class TheCommandLine(unittest.TestCase):
    def test_the_retries_it_prints_and_its_refusals(self):
        run = clean()
        out = io.StringIO()
        with run.passing(), contextlib.redirect_stdout(out):
            self.assertEqual(R.main(["--retries", "1", str(run.out)]), 0)
        self.assertEqual(out.getvalue(), "")
        with mock.patch.object(sys, "stderr", io.StringIO()):
            self.assertEqual(R.main(["--retries", "3", str(run.out)]), 2)
            self.assertEqual(R.main([]), 2)
            self.assertEqual(R.main(["--retries", "1", str(run.d / "none")]), 1)

    def test_a_report_that_crashes_is_not_a_result(self):
        run = clean()
        with mock.patch.object(R, "analyse", mock.Mock(side_effect=KeyError("x"))), \
                mock.patch.object(sys, "stderr", io.StringIO()), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(R.main([str(run.out)]), R.CRASHED)
        self.assertEqual(out.getvalue(), "")


class TheHostsDifferences(unittest.TestCase):
    def test_what_is_moved_and_set(self):
        self.assertEqual(R.moved({"a": ["/home/thc1006/x", "y/home/thc1006/"]}, "/home/thc1006/", "/h/"),
                         {"a": ["/h/x", "y/home/thc1006/"]})
        _, build = swapper()
        template = json.loads((S_DIR / "sq1" / "manifest.json").read_text(encoding="utf-8"))
        host = R.second_host(build)
        retry = R.expected_manifest(template, host, [ARMS[0]], 3)
        self.assertEqual((retry["order_mode"], retry["repeats"], retry["block"], retry["pin_arms"]),
                         ("cyclic", 1, 3, {ARMS[0]: T.SERVER_CPUS}))
        for k in R.SQUARE_ONLY:
            self.assertNotIn(k, retry)
        self.assertEqual(list(retry["arms"]), [ARMS[0]])
        square = R.expected_manifest(template, host, ARMS, None)
        self.assertEqual((square["schedule_seed"], square["repeats"], square["block"]),
                         (T.SEED, T.SUPER_BLOCKS, None))
        self.assertEqual(len(square["schedule"]), T.SUPER_BLOCKS)
        self.assertEqual(R.manifest_problems(dict(square, extra=1), "sq1", square, retry=False),
                         ["sq1 manifest records extra, which this run's should not"])

    def test_a_server_not_pinned_to_this_host_is_not_counted(self):
        swap, _ = swapper()
        res = s_record(ARMS[0], 0, swap)
        res["servers"][0]["argv"][2] = "0-7"
        data = R.as_study_record(res)
        self.assertIsNotNone(data[1])
        self.assertEqual(R.armrun_problem(res, ARMS[0], {}, None, None, []),
                         f"its server: its argv does not pin it to CPUs {T.SERVER_CPUS}: ['taskset', '-c', '0-7']")
        crashed = dict(res, crashed=[{"class": "X"}])
        self.assertEqual(R.armrun_problem(crashed, ARMS[0], {}, None, None, []), "crashed")


class TheRate(unittest.TestCase):
    def test_the_geometric_mean(self):
        rows = [{"predicted_n": 10, "predicted_ms": 100.0}, {"predicted_n": 40, "predicted_ms": 100.0}]
        self.assertAlmostEqual(R.rate(rows), math.sqrt(100.0 * 400.0))


if __name__ == "__main__":
    unittest.main()
