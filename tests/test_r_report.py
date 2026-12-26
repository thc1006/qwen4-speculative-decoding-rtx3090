"""analysis/r_report.py: Phase R's report, its loader, run gates, retries and printing (PREREGISTRATION.md, Phase
R; bench/R_HARNESS.md).

Most tests write a run directory in the runner's layout over tests.test_r_described's six made-up prompts, with the
manifest written out here from the registered values, and read it with the checks that need the card, the build's
record and the models' files replaced. TheRunnersSquare reads a square and a retry the runner wrote against the
fake server, with the real checks of each server, request and manifest.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_r as TR
import tests.test_r_described as TD

TP = TR.TP
TN = TP.TN
TG = TN.TG
ROOT = Path(__file__).resolve().parents[1]

import r_report as RR  # noqa: E402  (tests.test_r_described put analysis/ and bench/ on sys.path)

R, J, X, D, NB, NR, PR, RC, A = RR.R, RR.J, RR.X, RR.D, RR.NB, RR.NR, RR.PR, RR.RC, RR.A
ARMS = list(R.ARMS)
TAGS, META = TD.TAGS, TD.META
BUILD = "u4897f07"
COMMIT, TREE, REC = "c" * 40, "e" * 40, "7" * 64
SHA = "ab" * 20
WANT = {BUILD: {"commit": COMMIT, "server_sha256": "5" * 64, "lib_sha256": {"libggml.so": "6" * 64}}}
FILES = [("qwen4-old", "models/UD-IQ4_XS/q-00001-of-00002.gguf", "1" * 64, 100),
         ("qwen4-old-second", "models/UD-IQ4_XS/q-00002-of-00002.gguf", "2" * 64, 50),
         ("qwen4", "models/UD-IQ4_XS-mtp1207/q-00001-of-00002.gguf", "3" * 64, 101),
         ("qwen4-second", "models/UD-IQ4_XS-mtp1207/q-00002-of-00002.gguf", "2" * 64, 50)]
OLD, OLD2, NEW, NEW2 = (f"/m/{path}" for _, path, _, _ in FILES)
ZG = "2130,9751"
NAME = "r1_20261227_000000"
# each key's arm name without the condition: the base of its flags, and its file by -mtp1207
NAMES = {"base": "baseline-u4897f07-mtp1207", "old1": "spec-mtpe-n1-u4897f07",
         "new1": "spec-mtpe-n1-u4897f07-mtp1207", "new2": "spec-mtpe-n2-u4897f07-mtp1207"}
KEY = {R.arm(k, c): k for c in R.CONDITIONS for k in R.KEYS}
COND = {R.arm(k, c): c for c in R.CONDITIONS for k in R.KEYS}
LEVEL = {a: {"off": 1, "c2": 2, "c4": 4}[COND[a]] for a in ARMS}
OLDS = [R.arm("old1", c) for c in R.CONDITIONS]
A_ = R.arm                                              # (key, cond) -> the arm


# the driver dates every line of offsets.txt
OFFSETS = "".join(f"2026-12-27T10:00:00+08:00 {line}" for line in TG.OFFSETS_TXT.splitlines(True))


def tearDownModule():
    TR.tearDownModule()


def arm_file(arm: str) -> str:
    return OLD if KEY[arm] == "old1" else NEW


def manifest(arms: list[str] = ARMS, square: bool = True, block: int | None = None) -> dict:
    """The registered run's manifest, or a retry's of one arm-run, as the registration gives each value."""
    m = {"prompt_set": "h100", "prompt_file": "bench/prompts/h_prompts.jsonl",
         "prompt_file_sha256": NR.registered_prompt_sha(), "max_tokens": 2048, "logprobs": False,
         "cache_prompt": "off", "concurrency": 1, "think": "on", "ignore_eos": False, "temperature": 0.0,
         "seed": 42, "log_args": ["-lv", "4"], "common_args": list(A.COMMON), "hardcap_suffix": None,
         "load_pilot": False, "graph_debug": False, "port": D.PORT, "pilot_set": None, "p_run": True,
         "p_pilot_long": [], "r_run": True, "r_sub_blocks": json.loads(json.dumps(R.schedule())),
         "prompt_tags": list(TAGS), "arms": {a: D.flags_of(NAMES[KEY[a]]) for a in arms},
         "arm_concurrency": {a: None if COND[a] == "off" else LEVEL[a] for a in arms},
         "arm_think": {a: COND[a] != "off" for a in arms}, "bin_suffix": "-u4897f07",
         "arm_build": {a: BUILD for a in arms}, "server_bin": {BUILD: "/b/llama-server"},
         "arm_server_bin": {a: "/b/llama-server" for a in arms}, "stream": True, "nostream_suffix": "-nostream",
         "arm_streamed": {a: True for a in arms}, "request_body": NR.REQUEST_BODY, "client_cpus": NR.CLIENT_CPUS,
         "model_suffix": "-mtp1207", "target": OLD, "alt_target": NEW, "target_sha256": "1" * 64,
         "target_files": [{"path": OLD, "sha256": "1" * 64}, {"path": OLD2, "sha256": "2" * 64}],
         "alt_target_files": [{"path": NEW, "sha256": "3" * 64}, {"path": NEW2, "sha256": "2" * 64}],
         "arm_target": {a: arm_file(a) for a in arms}, "kernel_log_cmd": RC.KERNEL_LOG_CMD,
         "xid_wait_s": RC.XID_WAIT_S, "request_limits": {"all": 120}, "request_timeout_s": None, "only_tags": None,
         "block": block, "crash_gate": ["bash", "bench/gpu_state.sh", "--expect-zeroed", ZG], "offsets_zeroed": ZG,
         "build_record": {"path": NB.RECORD_REL, "sha256": REC}, "build_expect": WANT, "build_tree": TREE,
         "server_sha256": {BUILD: "5" * 64}, "server_lib_sha256": {BUILD: WANT[BUILD]["lib_sha256"]},
         "runner_sha256": PR.runner_sha256()}
    if square:
        m.update({"schedule_seed": 20261231, "order_mode": "williams", "repeats": 8, "schedule": TD.schedule_rows()})
    else:
        m.update({"order_mode": "cyclic", "repeats": 1})
    return json.loads(json.dumps(m))


def complete(arm: str, res: dict) -> dict:
    """What the loader's checks read of a record beyond tests.test_r_described's."""
    n, f = LEVEL[arm], arm_file(arm)
    res["max_client_requests_in_flight"] = n
    res["servers"][0].update({"warmup": {"ok": True, "slots": list(range(n)), "requests": n}, "slot_problems": [],
                              "degrade_lines": 0, "server_mapped": {"/b/libggml.so": {"sha256": "6" * 64}},
                              "server_identity": {"model_path": f,
                                                  "mtp_draft_model": None if KEY[arm] == "base" else f}})
    return res


def crash(**kw) -> dict:
    """A crash the runner records, of class O: a lone Xid 31."""
    c = {"class": "O", "kernel_log_read": True, "xid_codes": [31], "client_in_flight": [], "in_flight": [],
         "exposure_prompt_tokens": 600, "sent_unlogged": []}
    c.update(kw)
    return c


def speeds(**by_key: int) -> dict:
    """tests.test_r_described.make's tokens a request, the same at every condition."""
    return {(k, c): v for k, v in by_key.items() for c in R.CONDITIONS}


def env_text() -> str:
    reg = {m: f"{path} sha256 {sha} ({size} bytes)" for m, path, sha, size in FILES}
    return ("date: 2026-12-27T10:00:00+08:00\n"
            "run: r1  seed: 20261231  arms: x\n"
            "pilot: 0  client cpus: 8-10  sampler cpu: 11\n"
            f"old model file: {reg['qwen4-old']}\n"
            f"new model file: {reg['qwen4']}\n"
            f"its second file: {reg['qwen4-second']}\n"
            "model check: checked: 4 files, 3 distinct, 20.0 s\n"
            f"build's clone: /c  HEAD {COMMIT}  tree {TREE}  status: clean\n"
            f"build's record: {NB.RECORD_REL} sha256 {REC}; 12 files of 1 build, 0 differences\n"
            "kernel log: read by sudo -n journalctl -k before the run\n"
            f"positive control: pass results/pilot/rload_20261227_000000 pilot commit {SHA} run commit {SHA}\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed {ZG}\n"
            f"git: {SHA} 0 modified tracked files\n")


class Run:
    """A run directory in the runner's and the driver's layout, written from in-memory data (tests.test_r_described
    `make`); `write` again after a change to the data."""

    def __init__(self, n: dict | None = None, name: str = NAME, root: Path | None = None):
        self.data = TD.make(n)
        for (rnd, arm, s), res in self.data["records"].items():
            complete(arm, res)
        self.dir = (root or TG.scratch() / "results") / name
        self.man = manifest()
        self.write()

    def res(self, arm: str, s: int, rnd: str = "sq1") -> dict:
        return self.data["records"][(rnd, arm, s)]

    def retry(self, arm: str, s: int, rnd: str = "retry") -> dict:
        """A retry round's record of an arm-run, the square's copied."""
        res = json.loads(json.dumps(self.res(arm, s)))
        res.update({"repeat": 0, "block": s, "crashed": []})
        self.data["records"][(rnd, arm, s)] = res
        return res

    def crashed(self, arm: str, s: int, rnd: str = "sq1", **kw) -> None:
        self.res(arm, s, rnd)["crashed"] = [crash(**kw)]

    def write(self) -> "Run":
        shutil.rmtree(self.dir, ignore_errors=True)
        (self.dir / "sq1").mkdir(parents=True)
        (self.dir / "sq1" / "manifest.json").write_text(json.dumps(self.man))
        for (rnd, arm, s), res in self.data["records"].items():
            if rnd == "sq1":
                (self.dir / "sq1" / f"{arm}__rep{s}.json").write_text(json.dumps(res))
                continue
            d = self.dir / f"{rnd}_{arm}_rep{s}"
            d.mkdir()
            (d / "manifest.json").write_text(json.dumps(manifest([arm], square=False, block=s)))
            (d / f"{arm}__rep0.json").write_text(json.dumps(res))
        for f, text in (("env.txt", env_text()), ("offsets.txt", OFFSETS), ("RUN_COMPLETE", "x\n"),
                        ("gpu_state_after.txt", TG.ZEROED_STATE), ("ACTIVITY.txt", "no activity found\n"),
                        ("kernel.log", "-- No entries --\n")):
            (self.dir / f).write_text(text)
        return self

    def edit(self, rel: str, fn) -> None:
        f = self.dir / rel
        got = json.loads(f.read_text())
        fn(got)
        f.write_text(json.dumps(got))

    def drop(self, rel: str, part: str) -> None:
        """Every line of the file that holds `part`, taken out."""
        f = self.dir / rel
        lines = f.read_text().splitlines(True)
        assert any(part in x for x in lines), (rel, part)
        f.write_text("".join(x for x in lines if part not in x))

    def sub(self, rel: str, old: str, new: str) -> None:
        f = self.dir / rel
        text = f.read_text()
        assert old in text, (rel, old)
        f.write_text(text.replace(old, new))


def patched(*more, grades: bool = True):
    """The checks that need the card, the build's record and the models replaced: a server or a request fails
    where the test says so under "bad"."""
    s = contextlib.ExitStack()
    for obj, name, value in (
            (RC, "server_problem", lambda srv, arm, man, want, mapped0: srv.get("bad")),
            (NR, "row_problem",
             lambda row, stem, meta: "a degrade line inside it" if row.get("degrade_lines") else row.get("bad")),
            (RR.H, "prompt_meta", lambda *a, **k: (list(TAGS), META)),
            (NR, "read_build", lambda: ({"commit": COMMIT, "tree": TREE}, REC, None)),
            (NR, "expected", lambda build: WANT), (RR.RPL, "files", lambda *a: list(FILES)),
            (RR, "committed_runs", lambda *a: [])) + tuple(more):
        s.enter_context(mock.patch.object(obj, name, value))
    if grades:
        s.enter_context(mock.patch.object(X, "read_grades", lambda data, run_dir: ({}, None)))
    return s


def run_main(*argv: str, more=(), grades: bool = True) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with patched(*more, grades=grades), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = RR.main([str(x) for x in argv])
    return rc, out.getvalue(), err.getvalue()


def part(text: str, title: str) -> str:
    """The report's `## title` or `### title` part, to the next heading of its level or above."""
    lines = text.splitlines()
    at = [i for i, x in enumerate(lines) if re.match(rf"##+ {re.escape(title)}($| \(|, | requests)", x)]
    assert len(at) == 1, (title, len(at))
    depth = len(lines[at[0]]) - len(lines[at[0]].lstrip("#"))
    end = next((j for j in range(at[0] + 1, len(lines))
                if lines[j].startswith("#") and len(lines[j]) - len(lines[j].lstrip("#")) <= depth), len(lines))
    return "\n".join(lines[at[0]:end])


class Case(unittest.TestCase):
    def load(self, run: Run, *more) -> dict:
        with patched(*more):
            return RR.load(run.dir)

    def has(self, items: list[str], want: str) -> None:
        self.assertTrue(any(want in x for x in items), (want, items[:6]))

    def lacks(self, items: list[str], want: str) -> None:
        self.assertFalse([x for x in items if want in x], want)


# ------------------------------------------------------------------ the manifests ----
class TheManifest(Case):
    def problems(self, man: dict, arms=ARMS, square: bool = True, block: int | None = None) -> list[str]:
        with patched():
            return RR.manifest_problems(man, "sq1", list(arms), square, block)

    def test_the_registered_square_and_each_arms_retry_pass(self):
        self.assertEqual(self.problems(manifest()), [])
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(self.problems(manifest([arm], False, 3), [arm], False, 3), [])

    def test_each_value_is_held_to_the_registration(self):
        sched = json.loads(json.dumps(R.schedule()))
        rows = TD.schedule_rows()
        changes = {"prompt_set": "h8", "prompt_file": "x.jsonl", "max_tokens": 4096, "logprobs": True,
                   "cache_prompt": "on", "concurrency": 2, "think": "off", "ignore_eos": True, "temperature": 0.8,
                   "seed": 1, "log_args": [], "common_args": [], "hardcap_suffix": "-x", "load_pilot": True,
                   "graph_debug": True, "port": 1, "pilot_set": "g", "p_run": False, "p_pilot_long": ["a"],
                   "r_run": None, "r_sub_blocks": sched[1:], "prompt_tags": TAGS[:-1], "bin_suffix": "-x",
                   "stream": False, "nostream_suffix": "-x", "request_body": {}, "client_cpus": [0],
                   "model_suffix": "-x", "kernel_log_cmd": "true", "xid_wait_s": 0, "request_limits": {"all": 60},
                   "request_timeout_s": 5, "block": 2, "only_tags": TAGS[:1], "schedule_seed": 1,
                   "order_mode": "latin", "repeats": 7, "schedule": rows[1:]}
        for key, value in changes.items():
            with self.subTest(key=key):
                man = manifest()
                self.assertNotEqual(man.get(key), value)
                man[key] = value
                got = self.problems(man)
                self.assertEqual(len(got), 1, got)
                self.assertTrue(got[0].startswith(f"sq1 manifest {key} is "), got)
        for key, value in (("order_mode", "williams"), ("repeats", 8), ("block", 4)):
            with self.subTest(retry=key):
                man = manifest([ARMS[0]], False, 3)
                man[key] = value
                self.has(self.problems(man, [ARMS[0]], False, 3), f"manifest {key} is ")

    def test_each_of_the_twelve_arms_is_held_to_its_own_settings(self):
        for arm in ARMS:
            other = OLD if arm_file(arm) == NEW else NEW
            wrong = {"arms": ["--x"], "arm_concurrency": 8, "arm_think": COND[arm] == "off", "arm_build": "x",
                     "arm_server_bin": "/x", "arm_streamed": False, "arm_target": other}
            for key, value in wrong.items():
                with self.subTest(arm=arm, key=key):
                    man = manifest()
                    man[key][arm] = value
                    got = self.problems(man)
                    self.assertEqual(len(got), 1, got)
                    self.assertTrue(got[0].startswith(f"sq1 manifest {key} is "), got)
        # one request in flight records no concurrency of its own, and 1 is not that
        man = manifest()
        man["arm_concurrency"][A_("base", "off")] = 1
        self.has(self.problems(man), "arm_concurrency")

    def test_fields_the_runner_must_write_and_must_not(self):
        for key in ("only_tags", "pilot_set", "request_timeout_s"):
            with self.subTest(missing=key):
                man = manifest()
                del man[key]
                self.assertEqual(self.problems(man), [f"sq1 manifest does not record {key}"])
        man = manifest()
        man["server_bin"] = dict(man["server_bin"], other="/y")
        self.has(self.problems(man), "server_bin is")
        for key in ("n_build", "model2_suffix", "alt_target2"):
            with self.subTest(extra=key):
                self.assertEqual(self.problems(dict(manifest(), **{key: "x"})),
                                 [f"sq1 manifest names Phase N's second model ({key})"])
        for gate in (["bash", "bench/gpu_state.sh", "--expect-zeroed", "1,2"], ["true"],
                     ["bash", "bench/gpu_state.sh", "--expect", ZG]):
            with self.subTest(gate=gate):
                got = self.problems(dict(manifest(), crash_gate=gate))
                self.assertEqual(len(got), 1, got)
                self.assertIn("sq1 crash gate is ", got[0])

    def test_the_two_files_by_directory_and_name_and_sha256(self):
        with patched():
            self.assertEqual(RR.file_problems(manifest(), "sq1", FILES), [])
            man = manifest()
            man["target"], man["target_files"] = NEW, man["alt_target_files"]
            self.assertEqual(RR.file_problems(man, "sq1", FILES),
                             ["sq1 manifest: target and target_files are not the registered old file, its two splits "
                              "at their paths with their sha256"])
            man = manifest()
            man["alt_target"], man["alt_target_files"] = OLD, man["target_files"]
            self.has(RR.file_problems(man, "retry_a", FILES), "retry_a manifest: alt_target and alt_target_files")
            for listed in ("target_files", "alt_target_files"):
                for i in (0, 1):
                    with self.subTest(listed=listed, split=i):
                        man = manifest()
                        man[listed][i]["sha256"] = "9" * 64
                        self.assertEqual(len(RR.file_problems(man, "sq1", FILES)), 1)
            self.assertEqual(RR.file_problems(man, "sq1", None), [])


# ------------------------------------------------------------------ arm-runs and requests ----
class TheArmRuns(Case):
    def res(self, arm: str) -> dict:
        n = LEVEL[arm]
        return {"crashed": [], "max_client_requests_in_flight": n,
                "servers": [{"warmup": {"ok": True, "slots": list(range(n)), "requests": n}, "slot_problems": [],
                             "degrade_lines": 0}],
                "rows": [{"tag": t} for t in TAGS]}

    def problem(self, res, arm: str) -> str | None:
        with patched():
            return RR.armrun_problem(res, arm, {}, None, None, TAGS)

    def test_each_reason_in_every_arm(self):
        for arm in ARMS:
            n = LEVEL[arm]
            with self.subTest(arm=arm):
                self.assertIsNone(self.problem(self.res(arm), arm))
                self.assertEqual(self.problem(None, arm), "no record")
                self.assertEqual(self.problem(dict(self.res(arm), crashed=[{}]), arm), "crashed")
                r = self.res(arm)
                r["servers"][0]["bad"] = "x"
                self.assertEqual(self.problem(r, arm), "its server: x")
                r = self.res(arm)
                r["servers"].append(dict(r["servers"][0]))
                self.assertEqual(self.problem(r, arm), "2 server instances, not one")
                for key, value in (("ok", False), ("slots", [n] * n), ("requests", n + 1)):
                    r = self.res(arm)
                    r["servers"][0]["warmup"][key] = value
                    self.assertEqual(self.problem(r, arm), f"its warm-up is not {n} requests, one to each slot", key)
                r = dict(self.res(arm), max_client_requests_in_flight=n - 1)
                self.assertEqual(self.problem(r, arm), f"its client reached {n - 1} requests in flight, not {n}")
                r = self.res(arm)
                r["servers"][0]["slot_problems"] = ["slot 0"]
                self.assertEqual(self.problem(r, arm), "its slots' counts do not match its log: ['slot 0']")
                # at one in flight the line is a request's; at two and four it names no task, and the arm-run
                # does not count and is run again
                r = self.res(arm)
                r["servers"][0]["degrade_lines"] = 1
                if n == 1:
                    self.assertIsNone(self.problem(r, arm))
                else:
                    self.assertEqual(self.problem(r, arm), "its log shows 1 `Drafts may degrade` lines, which name "
                                                           "no task with requests in flight")
                r = dict(self.res(arm), rows=[{"tag": t} for t in TAGS[:-1]])
                self.assertEqual(self.problem(r, arm), "it answered 5 of the 6 prompts once each")
                r = dict(self.res(arm), rows=[{"tag": t} for t in TAGS + TAGS[:1]])
                self.assertEqual(self.problem(r, arm), "it answered 7 of the 6 prompts once each")

    def test_a_degrade_line_drops_its_request_at_one_in_flight_alone(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                row = {"tag": TAGS[0], "degrade_lines": 1}
                with patched():
                    got = RR.row_why(row, arm, META)
                self.assertEqual(got, "a degrade line inside it" if LEVEL[arm] == 1 else None)


# ------------------------------------------------------------------ the loader ----
class TheLoader(Case):
    def test_a_registered_run_loads_whole(self):
        data = self.load(Run())
        self.assertEqual((data["material"], data["problems"], data["crashes"], data["not_counted"]), ([], [], [], []))
        self.assertEqual((len(data["counted"]), len(data["tab"]), len(data["runs"])), (96, 96 * len(TAGS), 96))
        self.assertEqual(set(data["counted"].values()), {"sq1"})
        self.assertEqual({data["runs"][k]["tokens"] for k in data["runs"]}, {600})
        self.assertEqual(data["order"], TAGS)
        self.assertEqual(data["xids"], [])

    def test_no_manifest_is_material_and_the_crashes_are_still_counted(self):
        run = Run()
        for s in range(8):
            run.crashed(A_("new1", "c2"), s)
        run.write()
        (run.dir / "sq1" / "manifest.json").unlink()
        try:
            data = self.load(run)
        except (Exception, SystemExit) as e:  # noqa: BLE001 - the crash rule is owed for every run
            self.fail(f"the loader refused a run without a manifest: {type(e).__name__}: {e}")
        self.has(data["material"], "sq1/manifest.json is missing or not JSON")
        self.assertTrue(J.crash_rule(data)[A_("new1", "c2")]["failing"])

    def test_manifest_problems_are_material(self):
        run = Run()
        run.man["max_tokens"] = 4096
        data = self.load(run.write())
        self.has(data["material"], "sq1 manifest max_tokens is 4096")
        self.has(data["problems"], "sq1 manifest max_tokens is 4096")

    def test_the_build_the_prompt_the_files_and_the_schedule_are_material(self):
        def refused(*a):
            raise RR.RPL.Refused("x")
        run = Run()
        for what, more, want in (
                ("files", ((RR.RPL, "files", refused),), "Phase R's two files cannot be read"),
                ("schedule", ((RR.RPL, "blocks", refused),), "the registered schedule does not check"),
                ("build", ((NR, "read_build", lambda: (None, None, "no record of the build")),),
                 "no record of the build"),
                ("prompt", ((NR, "registered_prompt_sha", lambda: "0" * 64),), "is not the registered file"),
                ("no sha", ((NR, "registered_prompt_sha", lambda: None),), "gives the prompt file's sha256 other")):
            with self.subTest(what=what):
                try:
                    data = self.load(run, *more)
                except (Exception, SystemExit) as e:  # noqa: BLE001
                    self.fail(f"the loader crashed instead of recording it: {type(e).__name__}: {e}")
                self.has(data["material"], want)
        run.man["build_expect"] = {}
        self.has(self.load(run.write())["material"], "sq1 held its servers to another build than the record's")
        run.man = manifest()
        run.man["target_files"][0]["sha256"] = "9" * 64
        self.has(self.load(run.write())["material"], "sq1 manifest: target and target_files")

    def test_each_records_index_is_its_sub_block(self):
        run = Run()
        arm = A_("new2", "c4")
        run.res(arm, 2)["repeat"] = 3
        run.crashed(arm, 5)
        run.retry(arm, 5)["block"] = None
        data = self.load(run.write())
        self.has(data["material"], f"sq1/{arm}__rep2.json records repeat 3, not sub-block 2")
        self.has(data["material"], f"retry_{arm}_rep5/{arm}__rep0.json records block None, not sub-block 5")
        self.assertEqual(len(data["material"]), 2, data["material"])

    def test_a_retried_arm_run_counts_in_its_own_sub_block_under_its_first_good_round(self):
        run = Run()
        a, b = A_("new1", "c4"), A_("base", "off")
        run.crashed(a, 6)
        run.retry(a, 6)
        run.crashed(b, 1)
        run.retry(b, 1)["crashed"] = [crash()]
        run.retry(b, 1, "retry2")
        data = self.load(run.write())
        self.assertEqual(data["material"], [])
        self.assertEqual((data["counted"][(a, 6)], data["counted"][(b, 1)]), ("retry", "retry2"))
        self.assertEqual(data["tab"][(a, 6, TAGS[0])]["round"], "retry")
        self.assertEqual([(c["round"], c["arm"], c["block"], c["class"]) for c in data["crashes"]],
                         [("sq1", b, 1, "O"), ("sq1", a, 6, "O"), ("retry", b, 1, "O")])

    def test_a_retry_counts_only_where_the_retry_rule_makes_it(self):
        run = Run()
        mtp, bad, base, skipped = A_("new1", "c2"), A_("old1", "off"), A_("base", "c4"), A_("base", "off")
        # an MTP arm is run again once: a second retry's record does not count
        run.crashed(mtp, 0)
        run.retry(mtp, 0)["crashed"] = [crash()]
        run.retry(mtp, 0, "retry2")
        # an arm-run not counted for its server is not run again
        run.res(bad, 1)["servers"][0]["bad"] = "its argv"
        run.retry(bad, 1)["servers"][0].pop("bad")
        # a baseline's second retry stands only behind a first one
        run.crashed(base, 2)
        run.retry(base, 2, "retry2")
        run.crashed(skipped, 3)
        run.retry(skipped, 3)["servers"][0]["bad"] = "its argv"
        run.retry(skipped, 3, "retry2")
        data = self.load(run.write())
        self.assertEqual([k for k in ((mtp, 0), (bad, 1), (base, 2), (skipped, 3)) if k in data["counted"]], [])
        out = run_main(run.dir)[1]
        self.assertIn(f"- retry2 {mtp} sub-block 0: not counted (the retry rule does not make this arm-run)", out)
        self.assertIn(f"- retry {bad} sub-block 1: not counted (the retry rule does not make this arm-run)", out)

    def test_a_retrys_manifest_is_held_to_the_registration_and_to_the_square(self):
        arm = A_("old1", "c2")
        d = f"retry_{arm}_rep3"

        def made(fn) -> list[str]:
            run = Run()
            run.crashed(arm, 3)
            run.retry(arm, 3)
            run.write()
            run.edit(f"{d}/manifest.json", fn)
            return self.load(run)["material"]
        self.assertEqual(made(lambda m: None), [])
        for fn, want in ((lambda m: m.update(max_tokens=1), f"{d} manifest max_tokens is 1"),
                         (lambda m: m.update(build_tree="f"), f"{d} names the build's tree"),
                         (lambda m: m["target_files"][0].update(sha256="9" * 64), f"{d} manifest: target and"),
                         (lambda m: m.update(target_sha256="9" * 64), f"{d} hashed other model files than sq1"),
                         (lambda m: m.update(offsets_zeroed="1,2",
                                             crash_gate=["bash", "bench/gpu_state.sh", "--expect-zeroed", "1,2"]),
                          f"{d} ran against other zeroed clocks than sq1")):
            with self.subTest(want=want):
                self.has(made(fn), want)

    def test_a_log_that_names_another_file_is_material_in_every_arm(self):
        run = Run()
        for arm in ARMS:
            other = OLD if arm_file(arm) == NEW else NEW
            keys = ("model_path",) if KEY[arm] == "base" else ("model_path", "mtp_draft_model")
            for key in keys:
                with self.subTest(arm=arm, key=key):
                    # the file of the same name in the other directory
                    data = {("sq1", arm, 0): json.loads(json.dumps(run.res(arm, 0)))}
                    self.assertEqual(RR.named_problems(data, run.man), [])
                    data[("sq1", arm, 0)]["servers"][0]["server_identity"][key] = other
                    got = RR.named_problems(data, run.man)
                    self.assertEqual(len(got), 1, got)
                    self.assertIn(f"sq1 {arm} rep0: its log names ", got[0])
        for rnd in ("retry", "retry2"):
            with self.subTest(round=rnd):
                got = json.loads(json.dumps(run.res(A_("base", "c4"), 0)))
                got["servers"][0]["server_identity"]["model_path"] = OLD
                self.has(RR.named_problems({(rnd, A_("base", "c4"), 0): got}, run.man),
                         f"{rnd} {A_('base', 'c4')} rep0: its log names the model")
        run.res(A_("new2", "c2"), 4)["servers"][0]["server_identity"]["model_path"] = OLD
        self.has(self.load(run.write())["material"], "name another file than their arm's")
        run = Run()
        arm = A_("new1", "c4")
        run.crashed(arm, 2)
        run.retry(arm, 2)["servers"][0]["server_identity"]["mtp_draft_model"] = OLD
        self.has(self.load(run.write())["material"], f"retry {arm} rep2: its log names its MTP draft context")

    def test_a_model_file_that_changed_while_a_runner_ran_is_material(self):
        changed = "a model file changed while the matrix ran: alt_target_files abc -> def"
        other = "arm-run x rep0 crashed (measured, class O)"
        run = Run()
        arm = A_("old1", "off")
        run.crashed(arm, 3)
        run.retry(arm, 3)
        run.write()
        for d in ("sq1", f"retry_{arm}_rep3"):
            with self.subTest(directory=d):
                f = run.dir / d / "RUN_FAILED.json"
                f.write_text(json.dumps({"problems": [other]}))
                self.assertEqual(self.load(run)["material"], [])
                f.write_text(json.dumps({"problems": [other, changed]}))
                self.assertEqual(self.load(run)["material"], [f"{d}: {changed}"])
                for text in ("{", "{}"):
                    f.write_text(text)
                    got = self.load(run)["material"]
                    self.has(got, f"{d}/RUN_FAILED.json is not readable")
                    self.assertEqual(len(got), 1, got)
                f.unlink()

    def test_requests_that_do_not_count_are_listed_and_left_out(self):
        run = Run()
        a, b = A_("base", "off"), A_("new1", "c2")
        run.res(a, 0)["rows"][1]["bad"] = "no tokens"
        run.res(a, 0)["rows"][2]["degrade_lines"] = 1
        run.res(b, 0)["rows"][1]["degrade_lines"] = 1
        data = self.load(run.write())
        self.assertEqual([(x["arm"], x["tag"], x["why"]) for x in data["not_counted"]],
                         [(a, TAGS[1], "no tokens"), (a, TAGS[2], "a degrade line inside it")])
        self.assertNotIn((a, 0, TAGS[1]), data["tab"])
        self.assertIn((b, 0, TAGS[1]), data["tab"])

    def test_the_exposure_of_a_crashed_arm_run(self):
        run = Run()
        a, b = A_("new2", "off"), A_("old1", "off")
        for t, r in enumerate(run.res(a, 0)["rows"]):
            r["prompt_n"] = 100 + t
        run.crashed(a, 1, exposure_prompt_tokens=250, sent_unlogged=[TAGS[2]])
        # a prompt the arm itself never answered takes the count from an arm with its thinking state
        for s in range(8):
            run.res(b, s)["rows"] = [r for r in run.res(b, s)["rows"] if r["tag"] != TAGS[3]]
        run.crashed(b, 1, exposure_prompt_tokens=10, sent_unlogged=[TAGS[3], "nobody"])
        data = self.load(run.write())
        self.assertEqual(data["runs"][("sq1", a, 1)]["tokens"], 352)
        self.assertEqual(data["runs"][("sq1", b, 1)]["tokens"], 110)
        self.has(data["notes"], "nobody was sent and not logged")

    def test_a_crash_is_classed_from_its_records_and_noted_where_the_runner_differed(self):
        run = Run()
        arm = A_("new1", "off")
        run.crashed(arm, 0, kernel_log_read=False)
        run.res(arm, 0)["crashed"][0]["class"] = "P"
        data = self.load(run.write())
        self.assertEqual(data["crashes"][0]["class"], "O")
        self.has(data["notes"], "the runner classed its crash P, its records give O")

    def test_faults_in_a_record_are_reasons(self):
        run = Run()
        arm = A_("base", "c2")
        run.res(arm, 0)["crashed"] = "no"
        data = self.load(run.write())
        self.has(data["problems"], f"sq1/{arm}__rep0.json: its crashes are not a list")
        (run.dir / "sq1" / f"{arm}__rep7.json").write_text("{")
        data = self.load(run)
        self.has(data["notes"], f"sq1/{arm}__rep7.json is missing or not JSON")
        self.assertEqual(data["runs"][("sq1", arm, 7)]["why"], "no record")
        run = Run()
        for res in run.data["records"].values():
            del res["servers"][0]["server_mapped"]
        self.has(self.load(run.write())["problems"], "no u4897f07 server records what it mapped")

    def test_the_kernel_logs_xids_are_read(self):
        run = Run()
        (run.dir / "kernel.log").write_text("2026-12-27T10:00:00+08:00 host kernel: NVRM: Xid (PCI:0000:01:00): 31, "
                                            "pid=1, x\n")
        self.assertEqual([x[2] for x in self.load(run)["xids"]], [31])


# ------------------------------------------------------------------ the retries ----
class TheRetries(Case):
    def retries(self, run: Run, n: int) -> list[tuple[str, int]]:
        with patched():
            try:
                return RR.retries(run.dir, n)
            except SystemExit as e:
                self.fail(f"the retries stopped: {e}")

    def stops(self, run: Run, want: str) -> None:
        with patched():
            with self.assertRaises(SystemExit, msg=want) as got:
                RR.retries(run.dir, 1)
        self.assertIn(want, str(got.exception))

    def test_round_one_every_crashed_recordless_or_degraded_arm_run(self):
        run = Run()
        crashed, gone, degraded = A_("new2", "c4"), A_("base", "off"), A_("old1", "c2")
        run.crashed(crashed, 2)
        run.res(degraded, 0)["servers"][0]["degrade_lines"] = 3
        run.res(A_("new1", "off"), 1)["servers"][0]["degrade_lines"] = 3      # a request's line at one in flight
        run.res(A_("new1", "c4"), 3)["servers"][0]["bad"] = "its argv"         # not run again
        run.write()
        (run.dir / "sq1" / f"{gone}__rep5.json").unlink()
        self.assertEqual(self.retries(run, 1), [(degraded, 0), (crashed, 2), (gone, 5)])
        (run.dir / f"retry_{crashed}_rep2").mkdir()
        self.assertEqual(self.retries(run, 1), [(degraded, 0), (gone, 5)])

    def test_round_two_a_baselines_again_alone(self):
        run = Run()
        base, mtp, done = A_("base", "c2"), A_("new1", "c2"), A_("base", "c4")
        for arm in (base, mtp, done):
            run.crashed(arm, 4)
            run.retry(arm, 4)["crashed"] = [] if arm == done else [crash()]
        run.write()
        self.assertEqual(self.retries(run, 2), [(base, 4)])
        # nothing is run a third time in round one, nor a round's directory twice
        self.assertEqual(self.retries(run, 1), [])
        (run.dir / f"retry2_{base}_rep4").mkdir()
        self.assertEqual(self.retries(run, 2), [])

    def test_a_baseline_with_no_first_retry_is_not_run_in_round_two(self):
        run = Run()
        run.crashed(A_("base", "off"), 0)
        self.assertEqual(self.retries(run.write(), 2), [])

    def test_one_reason_over_half_the_first_answered_attempts_stops_the_run(self):
        run = Run()
        for res in run.data["records"].values():
            res["servers"][0]["bad"] = "its argv differs"
        self.stops(run.write(), "576 of the schedule's 576 first answered attempts")
        # without a baseline among them it is not the run's
        run = Run()
        for (_, arm, s), res in run.data["records"].items():
            if KEY[arm] != "base":
                res["servers"][0]["bad"] = "its argv differs"
        self.assertEqual(self.retries(run.write(), 1), [])
        # a request's reason counts as an arm-run's does
        run = Run()
        for res in run.data["records"].values():
            for r in res["rows"][:3]:
                r["bad"] = "no tokens"
        self.stops(run.write(), "do not count for one reason, 'no tokens'")

    def test_a_crashed_arm_runs_answered_attempts_stay_in_the_count(self):
        run = Run()
        keys = list(run.data["records"])
        for _, arm, s in keys[:48]:
            run.crashed(arm, s)
        # thirty more arm-runs, baselines among them, fail for one reason: 180 of the 576 attempts, and 180 of the
        # 288 that the crashed arm-runs leave
        for key in keys[48:78]:
            run.data["records"][key]["servers"][0]["bad"] = "its argv differs"
        self.assertIn("base", {KEY[arm] for _, arm, _ in keys[48:78]})
        self.assertEqual(len(self.retries(run.write(), 1)), 48)

    def test_first_attempts_and_crashes(self):
        run = Run()
        for res in run.data["records"].values():
            for r in res["rows"]:
                r.update({"attempt": 2, "bad": "no tokens"})
        self.assertEqual(self.retries(run.write(), 1), [])
        # a crash is no reason of the run's: its arm-runs are retried
        run = Run()
        for (_, arm, s) in list(run.data["records"]):
            run.crashed(arm, s)
        self.assertEqual(len(self.retries(run.write(), 1)), 96)

    def test_the_command_prints_arm_sub_block_lines(self):
        run = Run()
        run.crashed(A_("new2", "c4"), 6)
        run.crashed(A_("base", "off"), 1)
        rc, out, err = run_main("--retries", "1", run.write().dir)
        self.assertEqual((rc, out, err), (0, f"{A_('base', 'off')} 1\n{A_('new2', 'c4')} 6\n", ""))
        # no ACTIVITY.txt is needed for the driver's calls
        (run.dir / "ACTIVITY.txt").unlink()
        self.assertEqual(run_main("--retries", "1", run.dir)[:2], (0, out))
        (run.dir / "sq1" / "manifest.json").unlink()
        rc, out, err = run_main("--retries", "1", run.dir)
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("sq1/manifest.json is missing or not JSON", err)
        for argv in (("--retries", "3", "x"), ("--retries", "1"), (), ("--x",), ("a", "b")):
            with self.subTest(argv=argv):
                self.assertEqual(run_main(*argv)[0], 2)


# ------------------------------------------------------------------ the gates ----
class TheGates(Case):
    def why(self, edit=None, run: Run | None = None) -> tuple[list[str], list[str]]:
        run = (run or Run()).write()
        if edit:
            edit(run)
        with patched():
            data = RR.load(run.dir)
            return RR.gates(run.dir, data), data["material"]

    def test_a_registered_run_has_no_reason(self):
        self.assertEqual(self.why(), ([], []))

    def only(self, edit, want: str, material: bool = False) -> None:
        why, mat = self.why(edit)
        self.assertEqual(len(why), 1, (want, why))
        self.assertIn(want, why[0])
        self.assertEqual(mat, why if material else [], want)

    def test_the_drivers_end_and_the_pilot(self):
        self.only(lambda r: (r.dir / "RUN_COMPLETE").unlink(), "did not write RUN_COMPLETE")
        self.only(lambda r: r.sub("env.txt", "pilot: 0 ", "pilot: load-r1 "), "not a pilot")
        self.only(lambda r: r.sub("env.txt", "run: r1 ", "run: p1 "), "env.txt names run 'p1', not r1")
        run = Run(root=TG.scratch() / "results" / "pilot")
        why, _ = self.why(run=run)
        self.assertEqual(why, ["env.txt does not record a run that is not a pilot"])

    def test_the_load_pilots_control_at_the_runs_commit(self):
        line = f"positive control: pass results/pilot/rload_20261227_000000 pilot commit {SHA} run commit {SHA}\n"
        self.only(lambda r: r.sub("env.txt", line, ""), "no passing control from a Phase R load pilot")
        self.only(lambda r: r.sub("env.txt", "rload_", "pload_"), "no passing control from a Phase R load pilot")
        self.only(lambda r: r.sub("env.txt", f"git: {SHA} 0 ", f"git: {SHA} 2 "), "with 2 modified tracked files")
        self.only(lambda r: r.sub("env.txt", f"git: {SHA} ", f"git: {'cd' * 20} "), "control was required at commit")

    def test_the_clock_offsets_zeroed_and_restored(self):
        zeroed = "offsets zeroed and every check of the card as the zeroed one"
        self.only(lambda r: r.sub("env.txt", "offsets_zeroed: yes ", "offsets_zeroed: no "), zeroed)
        self.only(lambda r: r.sub("env.txt", f"--expect-zeroed {ZG}\n", "--expect\n"), zeroed)
        # the clocks are the manifest's, the whole line: neither others nor a longer number
        for clocks in ("1,2", f"{ZG}0"):
            with self.subTest(clocks=clocks):
                self.only(lambda r: r.sub("env.txt", f"--expect-zeroed {ZG}\n", f"--expect-zeroed {clocks}\n"), zeroed)
        restored = "offsets restored after the run"
        self.only(lambda r: r.drop("offsets.txt", "restored: nvidia-settings"), restored)
        self.only(lambda r: r.sub("offsets.txt", "--expect passed after the restore", "--expect FAILED after the restore"),
                  restored)
        self.only(lambda r: (r.dir / "gpu_state_after.txt").unlink(), "at the end of the run is not recorded")
        self.only(lambda r: (r.dir / "OFFSETS_NOT_RESTORED").write_text("x"), "the run has OFFSETS_NOT_RESTORED")

    def test_the_kernel_log_was_read(self):
        self.only(lambda r: r.sub("env.txt", "kernel log: read by sudo -n journalctl -k before the run\n", ""),
                  "the kernel log was read")

    def test_the_build_and_the_model_files_in_env_txt_are_material(self):
        clone = "the build's clone at the record's commit and tree"
        for old, new in ((f"HEAD {COMMIT}", f"HEAD {'d' * 40}"), (f"tree {TREE}", "tree x"),
                         ("status: clean", "status: 2 modified")):
            with self.subTest(old=old):
                self.only(lambda r: r.sub("env.txt", old, new), clone, material=True)
        record = "every file of the build with its record's sha256"
        for old, new in ((f"sha256 {REC};", "sha256 x;"), ("0 differences", "1 differences")):
            with self.subTest(old=old):
                self.only(lambda r: r.sub("env.txt", old, new), record, material=True)
        files = "four splits in three distinct files"
        for old, new in (("old model file: models/UD-IQ4_XS/", "old model file: models/UD-IQ4_XS-mtp1207/"),
                         (f"sha256 {'3' * 64}", f"sha256 {'9' * 64}"),
                         ("its second file: ", "its other file: "),
                         ("4 files, 3 distinct", "2 files, 2 distinct")):
            with self.subTest(old=old):
                self.only(lambda r: r.sub("env.txt", old, new), files, material=True)

    def test_a_stop_a_marker_and_a_missing_record(self):
        self.only(lambda r: (r.dir / "STOPPED.txt").write_text("x"), "the run has STOPPED.txt")
        base = A_("base", "off")
        for name in ("HANG.json", "DRIVER_GONE.json", "NO_WARMUP.json", "LOAD_STOPPED.json", "CRASH_GATE_FAILED"):
            for d in ("sq1", f"retry_{base}_rep0", f"retry2_{base}_rep0"):
                with self.subTest(name=name, directory=d):
                    run = Run()
                    run.retry(base, 0)
                    run.retry(base, 0, "retry2")
                    why, _ = self.why(lambda r: (r.dir / d / name).write_text("{}"), run)
                    self.assertEqual(why, [f"{d} has {name}"])
        arm = A_("new1", "off")
        why, _ = self.why(lambda r: (r.dir / "sq1" / f"{arm}__rep3.json").unlink())
        self.assertEqual(why, [f"1 of the schedule's 96 arm-runs have no record, the first {arm} rep3"])

    def test_one_reason_and_the_activity_reading(self):
        run = Run()
        for res in run.data["records"].values():
            res["servers"][0]["bad"] = "its argv differs"
        why, mat = self.why(run=run)
        self.has(why, "first answered attempts, a baseline's among them, do not count for one reason")
        self.assertEqual(mat, [])
        self.only(lambda r: (r.dir / "ACTIVITY.txt").unlink(), "no reading of the activity rule is recorded")

    def test_the_loaders_faults_are_reasons(self):
        run = Run()
        run.res(A_("base", "off"), 0)["crashed"] = "no"
        why, _ = self.why(run=run)
        self.has(why, "its crashes are not a list")


# ------------------------------------------------------------------ the phase's other runs ----
class TheOtherRuns(Case):
    def test_the_committed_runs_of_the_phase(self):
        d = TG.scratch()
        for name in ("r1_20261228_000000", "r1_20261227_000000", "p1_20261218_000000", "r1_old", "r1_20261229_000000"):
            (d / "results" / name / "sq1").mkdir(parents=True)
            (d / "results" / name / "sq1" / "x.json").write_text("{}")
        names = [x.name for x in RR.committed_runs(d)]
        self.assertEqual(names, ["r1_20261227_000000", "r1_20261228_000000", "r1_20261229_000000"])
        git = ["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=" + "@".join("tt"),
               "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "results/r1_20261227_000000", "results/p1_20261218_000000"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
        subprocess.run([*git, "add", "results/r1_20261228_000000"], check=True)   # staged, not committed
        self.assertEqual(RR.committed_runs(d), [d / "results" / "r1_20261227_000000"])

    def others(self, *runs: Run):
        return (RR, "committed_runs", lambda *a: [r.dir for r in runs])

    def test_each_other_runs_crash_rule_and_reasons_never_the_runs_own(self):
        arm = A_("old1", "c4")
        here, there = Run(), Run(name="r1_20261226_000000")
        for s in range(8):
            there.crashed(arm, s)
        there.write()
        with patched(self.others(here, there)):
            got = RR.other_runs(here.dir)
        self.assertEqual(list(got), ["r1_20261226_000000"])
        self.assertEqual(got["r1_20261226_000000"]["failing"], [arm])
        self.assertEqual(got["r1_20261226_000000"]["unreadable"], [])
        self.assertEqual(got["r1_20261226_000000"]["why"], [])
        (there.dir / "STOPPED.txt").write_text("x")
        with patched(self.others(there)):
            self.assertEqual(RR.other_runs(here.dir)["r1_20261226_000000"]["why"], ["the run has STOPPED.txt"])

    def test_their_failing_arms_count_only_without_verdicts_or_a_known_negative_that_holds(self):
        arm = A_("old1", "c4")
        here = Run(speeds(old1=1500, new1=1500, new2=1800))
        there = Run(name="r1_20261226_000000")
        for s in range(8):
            there.crashed(arm, s)
        there.write()
        (there.dir / "STOPPED.txt").write_text("x")
        later, other = Run(name="r1_20261228_000000"), A_("old1", "c2")
        for s in range(8):
            later.crashed(other, s)
        later.write()
        (here.dir / "STOPPED.txt").write_text("x")
        with patched(self.others(later)):
            got = RR.analyse(here.dir)["judgement"]
        # "any committed run of the phase counts", one of a later stamp among them
        self.assertEqual(got["conditions"]["c2"]["failing"], {"old1"})
        (here.dir / "STOPPED.txt").unlink()
        with patched(self.others(there)):
            got = RR.analyse(here.dir)["judgement"]
            self.assertEqual(got["gated"], False)
            self.assertEqual(got["conditions"]["c4"]["failing"], set())
            (here.dir / "STOPPED.txt").write_text("x")
            got = RR.analyse(here.dir)["judgement"]
        self.assertEqual(got["conditions"]["c4"]["failing"], {"old1"})
        self.assertEqual(got["conditions"]["c4"]["setting"], "base")

    def test_the_run_judged_is_the_first_that_completes_and_there_is_one_rerun(self):
        def x(*why, final=False):
            return {"why": list(why), "failing": [], "final": final}
        no_activity = "no reading of the activity rule is recorded (ACTIVITY.txt)"
        first, second, third = "r1_20261201_000000", "r1_20261202_000000", "r1_20261203_000000"
        self.assertEqual(RR.rerun_why(second, {first: x("a stop")}), [])
        self.assertEqual(RR.rerun_why(first, {second: x()}), [])
        got = RR.rerun_why(second, {first: x()})
        self.assertEqual(len(got), 1)
        self.assertIn(f"the run judged is {first}", got[0])
        # a missing activity reading is no cause to run again
        self.has(RR.rerun_why(second, {first: x(no_activity)}), f"the run judged is {first}")
        # one whose known negative ended it is not run again, though another reason withheld its verdicts
        got = RR.rerun_why(second, {first: x("a clock state", final=True)})
        self.assertEqual(len(got), 1)
        self.assertIn(f"{first}, an earlier run, completed", got[0])
        self.assertEqual(len(RR.rerun_why(second, {first: x(final=True)})), 1)
        self.assertEqual(RR.rerun_why(first, {second: x("a", final=True)}), [])
        got = RR.rerun_why(third, {first: x("a"), second: x("b")})
        self.assertEqual(len(got), 1)
        self.assertIn(f"2 earlier runs of the phase are committed ({first}, {second})", got[0])

    def test_what_is_not_run_again(self):
        run = Run()
        for holds, want in ((False, True), (None, True), (True, False)):
            with self.subTest(holds=holds), mock.patch.object(J, "known_negative", lambda d: {"holds": holds}):
                self.assertIs(RR.not_run_again(run.dir, {"material": []}), want)
        with mock.patch.object(J, "known_negative", lambda d: {"holds": False}):
            self.assertFalse(RR.not_run_again(run.dir, {"material": ["another build"]}))
            (run.dir / "STOPPED.txt").write_text("x")
            self.assertFalse(RR.not_run_again(run.dir, {"material": []}))
            (run.dir / "STOPPED.txt").unlink()
            (run.dir / "RUN_COMPLETE").unlink()
            self.assertFalse(RR.not_run_again(run.dir, {"material": []}))

    def test_no_rerun_after_a_completed_run_whose_known_negative_failed(self):
        def earlier(edit=None, differs: bool = True) -> Run:
            run = Run(name="r1_20261226_000000")
            if differs:
                for arm in [A_(k, "off") for k in R.KEYS]:
                    for r in run.res(arm, 2)["rows"]:
                        r["content"] = "another answer"
            run.write()
            # one other reason for no verdicts, so that it is not the run judged
            (run.dir / "gpu_state_after.txt").unlink()
            if edit:
                edit(run)
            return run
        later = Run()

        def why(run: Run) -> list[str]:
            with patched(self.others(run)):
                return RR.analyse(later.dir)["judgement"]["why_gated"]
        got = why(earlier())
        self.assertEqual(len(got), 1, got)
        self.assertIn("r1_20261226_000000, an earlier run, completed with no breach of the activity rule", got[0])
        for what, run in (("the known negative holds", earlier(differs=False)),
                          ("not completed", earlier(lambda r: (r.dir / "RUN_COMPLETE").unlink())),
                          ("a breach", earlier(lambda r: (r.dir / "STOPPED.txt").write_text("x"))),
                          ("another build", earlier(lambda r: r.sub("env.txt", "0 differences", "1 differences")))):
            with self.subTest(what=what):
                self.assertEqual(why(run), [])

    def test_a_rerun_that_is_not_the_judged_run_gets_no_verdicts(self):
        earlier = Run(name="r1_20261226_000000")
        later = Run()
        with patched(self.others(earlier, later)):
            got = RR.analyse(later.dir)["judgement"]
            self.assertTrue(got["gated"])
            self.has(got["why_gated"], "the run judged is r1_20261226_000000")
            self.assertEqual(RR.analyse(earlier.dir)["judgement"]["why_gated"], [])


# ------------------------------------------------------------------ the report ----
class TheReport(Case):
    """The printed report on runs in the real layout."""

    def report(self, run: Run, rc: int = 0, more=()) -> str:
        got, out, err = run_main(run.dir, more=more)
        self.assertEqual(got, rc, err[-2000:] + out[-500:])
        return out

    def test_a_clean_runs_parts(self):
        out = self.report(Run(speeds(old1=1500, new1=1500, new2=1800)))
        self.assertTrue(out.startswith(f"# Phase R, {NAME}: {96 * len(TAGS)} of {96 * len(TAGS)} requests counted"))
        heads = [x for x in out.splitlines() if x.startswith("## ")]
        self.assertEqual(heads, ["## Verdicts", "## Activity on the host (ACTIVITY.txt, as written)", "## Arm-runs",
                                 "## Requests", "## The crash rule (each MTP arm against its condition's baseline, "
                                 "every round)", "## The known negative (the four thinking-off arms)",
                                 "## The families", "## The settings", "## Predictions", "## Described, not judged"])
        self.assertIn("    no activity found", part(out, "Activity on the host"))
        runs = part(out, "Arm-runs")
        self.assertIn("Arm-runs with none counted after both retry rounds: 0", runs)
        for arm in ARMS:
            self.assertEqual(f"- {arm}: 0" in runs, LEVEL[arm] > 1, arm)
        self.assertIn("prompts left out of every thinking-off comparison: 0", part(out, "Requests"))
        crash_table = TD.tables(part(out, "The crash rule").splitlines())[0]
        self.assertEqual([r["arm"] for r in crash_table],
                         [A_(k, c) for c in R.CONDITIONS for k in ("old1", "new1", "new2")])
        self.assertEqual({r["outcome"] for r in crash_table}, {"does not fail"})
        self.assertIn("count in no setting of this run", part(out, "The crash rule"))
        self.assertIn("- holds: 0 of ", part(out, "The known negative"))
        tables = TD.tables(part(out, "The families").splitlines())
        self.assertEqual([len(t) for t in tables], [9, 3, 3, 3])
        self.assertEqual(tables[1][0]["comparison"], "old file, depth 1 over new file, depth 2")
        self.assertEqual((tables[1][0]["condition"], tables[1][0]["ratio"], tables[1][0]["verdict"]),
                         ("off", "0.8333", "shown more than 2 % slower"))
        self.assertEqual(tables[0][0]["verdict"], "faster, by more than 1 %")
        self.assertEqual(tables[3][0]["verdict"], "shown no more than 2 % slower; not read by the decision")
        for c in ("Thinking off", "Thinking on, two", "Thinking on, four"):
            got = part(out, c)
            self.assertIn("- setting: new file, depth 2 (decided)", got)
            self.assertIn("- eligible: old file, depth 1, new file, depth 1, new file, depth 2", got)
            self.assertIn("- failing the crash rule, as the decision was told: none", got)
        settings = part(out, "The settings")
        self.assertIn("temperature 0, prompts of Phase H's kind and responses of up to 2,048 tokens", settings)
        self.assertIn("thinking off above one request in flight, were not measured", settings)
        self.assertIn("Every condition ends on the new file", settings)
        predictions = part(out, "Predictions")
        self.assertIn("- 1, the known negative holds: correct (0 of ", predictions)
        self.assertIn("- 5, C and D at c2 and c4: not predicted", predictions)
        self.assertIn("- 7, the setting at off: new file, depth 2: correct (new file, depth 2)", predictions)
        self.assertIn("- 4, D at off: shown more than 2 % slower: correct (shown)", predictions)

    def test_the_new_file_at_depth_1_and_the_reads(self):
        out = self.report(Run(speeds(old1=1500, new1=1600, new2=1600)))
        got = part(out, "Thinking off")
        self.assertIn("- setting: new file, depth 1 (decided)", got)
        self.assertIn("does not show it within 2 % of depth 2", got)
        self.assertIn("- D: not shown more than 2 % slower\n", got)
        self.assertIn("Every condition ends on the new file", part(out, "The settings"))
        out = self.report(Run(speeds(old1=1600, new1=1600, new2=1600)))
        got = part(out, "Thinking off")
        self.assertIn("- C: not shown more than 2 % slower\n", got)
        self.assertIn("- W: shown no more than 2 % slower\n", got)
        self.assertNotIn("new file, depth 2 (decided)", got)
        # D is read where C does not show, only where the decision turns on it: the switch of file does not
        out = self.report(Run(speeds(old1=1600, new1=1700, new2=1900)))
        self.assertIn("- D: shown more than 2 % slower", part(out, "Thinking on, two"))

    def test_when_every_condition_ends_on_the_new_file(self):
        line = "Every condition ends on the new file"
        # no speculation is the new file's baseline
        out = self.report(Run())
        self.assertIn(line, part(out, "The settings"))
        out = self.report(Run(speeds(old1=1500)))
        self.assertIn("- setting: old file, depth 1 (decided)", part(out, "Thinking off"))
        self.assertNotIn(line, out)
        # no decision, though requests then run without speculation
        run = Run()
        for c in R.CONDITIONS:
            for s in range(8):
                run.crashed(A_("old1", c), s)
        run.write()
        (run.dir / "STOPPED.txt").write_text("x")
        out = self.report(run, rc=1)
        self.assertIn("requests run without speculation until a registered rerun", part(out, "Thinking off"))
        self.assertNotIn(line, out)

    def test_no_speculation_where_nothing_is_eligible(self):
        out = self.report(Run())
        got = part(out, "Thinking off")
        self.assertIn("- setting: no speculation (decided)", got)
        self.assertIn("- eligible: none", got)
        self.assertEqual(TD.tables(part(out, "The families").splitlines())[0][0]["verdict"],
                         "not shown faster, not shown by more than 1 %")
        # faster, and yet by no more than 1 %: not eligible
        out = self.report(Run(speeds(old1=1005, new1=1005, new2=1005)))
        self.assertEqual(TD.tables(part(out, "The families").splitlines())[0][0]["verdict"],
                         "faster, not shown by more than 1 %")
        self.assertIn("- setting: no speculation (decided)", part(out, "Thinking off"))

    def test_a_run_without_verdicts(self):
        run = Run(speeds(old1=1500, new1=1500, new2=1800))
        (run.dir / "STOPPED.txt").write_text("x")
        out = self.report(run, rc=1)
        self.assertIn("## No verdicts\n\n- the run has STOPPED.txt", out)
        self.assertNotIn("## Verdicts", out)
        self.assertIn("count in the settings below", part(out, "The crash rule"))
        self.assertEqual(len(TD.tables(part(out, "The crash rule").splitlines())[0]), 9)
        got = part(out, "Thinking on, four")
        self.assertIn("- no decision: the old file at depth 1 stays, and the setting was not decided here", got)
        self.assertNotIn("(decided)", out)
        self.assertNotIn("shown more than 2 % slower:", part(out, "The settings"))
        self.assertIn("- C: not judged, read as not shown: ", got)
        self.assertIn("- D: not judged, read as not judged: ", got)
        self.assertIn("- 7, the setting at off: new file, depth 2: not scored: ", part(out, "Predictions"))

    def test_a_run_stopped_early_still_gets_its_crash_rule(self):
        run = Run()
        arm = A_("new1", "off")
        for s in range(8):
            run.crashed(arm, s)
        run.write()
        # stopped early: of the other arms' records only the first twenty stay; the crashed arm and its baseline
        # keep theirs, so that the two sent as many prompt tokens
        ran = [(a, s) for s, row in enumerate(TD.schedule_rows()) for a in row]
        for a, s in ran[20:]:
            if a not in (arm, A_("base", "off")):
                (run.dir / "sq1" / f"{a}__rep{s}.json").unlink()
        for f in ("RUN_COMPLETE", "gpu_state_after.txt"):
            (run.dir / f).unlink()
        (run.dir / "STOPPED.txt").write_text("x\n")
        for what in ("partial records", "no manifest"):
            with self.subTest(what=what):
                out = self.report(run, rc=1)
                self.assertIn("arm-runs have no record", part(out, "No verdicts"))
                rows = TD.tables(part(out, "The crash rule").splitlines())[0]
                self.assertEqual([r["arm"] for r in rows if r["outcome"] == "fails"], [arm])
                (run.dir / "sq1" / "manifest.json").unlink(missing_ok=True)

    def test_the_old_file_failing_the_crash_rule_without_a_decision(self):
        run = Run()
        arm = A_("old1", "c2")
        for s in range(8):
            run.crashed(arm, s, kernel_log_read=False)
        run.write()
        (run.dir / "STOPPED.txt").write_text("x")
        out = self.report(run, rc=1)
        self.assertIn("requests run without speculation until a registered rerun", part(out, "Thinking on, two"))
        self.assertIn("- failing the crash rule, as the decision was told: old file, depth 1",
                      part(out, "Thinking on, two"))
        self.assertIn("the old file at depth 1 stays", part(out, "Thinking off"))
        self.assertIn("- not judged against no speculation for want of sub-blocks or prompts: old file, depth 1",
                      part(out, "Thinking on, two"))
        row = next(r for r in TD.tables(part(out, "The crash rule").splitlines())[0] if r["arm"] == arm)
        self.assertEqual((row["own D and O"], row["baseline's D and O"], row["outcome"],
                          row["own with the kernel log unreadable"]),
                         ("8", "0", "fails (rests only on crashes whose kernel log could not be read)", "8"))
        runs = part(out, "Arm-runs")
        self.assertIn(f"Arm-runs with none counted after both retry rounds: 8 ({arm} sub-block 0, ", runs)

    def test_collapses_lost_sub_blocks_and_the_comparisons_with_them_kept(self):
        run = Run(speeds(old1=1500, new1=1500, new2=1800))
        new1, base = A_("new1", "c2"), A_("base", "c2")
        for arm, s in ((new1, 3), (base, 4)):
            run.res(arm, s)["rows"][0]["content"] = TD.LOOP
        run.res(new1, 3)["rows"][1]["predicted_n"] = 9000
        out = self.report(run.write())
        got = part(out, "Thinking on, two")
        rows = {r["arm"]: r for r in TD.tables(got.splitlines())[0]}
        self.assertEqual((rows["new file, depth 1"]["counted, repeat"], rows["new file, depth 1"]["listed, repeat"]),
                         ("1", "0"))
        self.assertEqual((rows["no speculation"]["counted, repeat"], rows["no speculation"]["listed, repeat"]),
                         ("0", "1"))
        for family, lost in (("E (new file, depth 1)", "3"), ("D (new file, depth 1)", "3"),
                             ("W (new file, depth 1)", "3"), ("C (old file, depth 1)", "none"),
                             ("E (old file, depth 1)", "none")):
            self.assertIn(f"- {family}: {lost}\n", got + "\n")
        tables = TD.tables(part(out, "The families").splitlines())
        d = next(r for r in tables[2] if r["condition"] == "c2")
        self.assertNotEqual(d["with the removed sub-blocks kept in"], "")
        self.assertIn("sub-block", d["over"])
        kept = d["with the removed sub-blocks kept in"]
        self.assertNotEqual(kept.split()[0], d["ratio"], kept)

    def test_the_known_negative_fails_and_withholds(self):
        run = Run()
        for arm in [A_(k, "off") for k in R.KEYS]:
            for r in run.res(arm, 2)["rows"]:
                r["content"] = "another answer"
        out = self.report(run.write())
        got = part(out, "The known negative")
        self.assertIn("- fails: 24 of 24 judged pairs of arm and prompt differ", got)
        self.assertIn(f"  - differs: {TAGS[0]}", got)
        self.assertIn("the setting was not decided here", part(out, "Thinking on, two"))
        self.assertIn("count in the settings below", part(out, "The crash rule"))

    def test_retried_arm_runs_and_requests_are_listed(self):
        run = Run()
        arm = A_("new2", "c4")
        run.crashed(arm, 6)
        run.retry(arm, 6)
        run.res(A_("new1", "c2"), 1)["servers"][0]["degrade_lines"] = 2
        a = A_("base", "off")
        run.res(a, 0)["rows"][1]["bad"] = "no tokens"
        out = self.report(run.write())
        runs = part(out, "Arm-runs")
        self.assertIn(f"- retry {arm} sub-block 6: counted", runs)
        self.assertIn(f"- {A_('new1', 'c2')}: 1", runs)
        self.assertIn(f"Arm-runs with none counted after both retry rounds: 1 ({A_('new1', 'c2')} sub-block 1)", runs)
        self.assertIn(f"- not counted: sq1 {a} sub-block 0 {TAGS[1]}: no tokens", part(out, "Requests"))
        run.retry(arm, 6, "retry2")["rows"] = []
        out = self.report(run.write())
        self.assertIn(f"- retry2 {arm} sub-block 6: not counted (it answered 0 of the 6 prompts once each)",
                      part(out, "Arm-runs"))

    def test_the_prompts_left_out_are_named(self):
        run = Run()
        arm = A_("new2", "off")
        row = run.res(arm, 5)["rows"][4]
        row["predicted_n"], row["finish_reason"] = 10, "stop"
        got = part(self.report(run.write()), "Requests")
        self.assertIn("- prompts left out of every thinking-off comparison: 1", got)
        self.assertIn(f"  - {TAGS[4]}: {arm} sub-block 5", got)

    def test_the_other_committed_runs_are_listed(self):
        there = Run(name="r1_20261226_000000")
        for s in range(8):
            there.crashed(A_("new2", "off"), s)
        there.write()
        (there.dir / "STOPPED.txt").write_text("x")
        out = self.report(Run(), more=((RR, "committed_runs", lambda *a: [there.dir]),))
        self.assertIn(f"- r1_20261226_000000: fails the crash rule: {A_('new2', 'off')}; reasons for no verdicts: 1, "
                      "the first: the run has STOPPED.txt", part(out, "The crash rule"))
        for s in range(8):
            there.crashed(A_("new2", "off"), s, kernel_log_read=False)
        there.write()
        # the earlier run now completes with no reason, so it is the judged one and this run gets no verdicts
        out = self.report(Run(), rc=1, more=((RR, "committed_runs", lambda *a: [there.dir]),))
        self.assertIn("- the run judged is r1_20261226_000000", part(out, "No verdicts"))
        self.assertIn(f"- r1_20261226_000000: fails the crash rule: {A_('new2', 'off')} (resting only on crashes "
                      f"whose kernel log could not be read: {A_('new2', 'off')}); reasons for no verdicts: 0",
                      part(out, "The crash rule"))

    def test_the_same_files_give_the_same_bytes(self):
        run = Run(speeds(old1=1500, new1=1500, new2=1800))
        first = self.report(run)
        self.assertEqual(self.report(run), first)
        other = TG.scratch() / "results" / NAME
        shutil.copytree(run.dir, other)
        got, out, _ = run_main(other)
        self.assertEqual((got, out), (0, first))
        self.assertNotIn(str(run.dir), first)

    def test_nothing_is_printed_without_the_activity_reading(self):
        run = Run()
        (run.dir / "ACTIVITY.txt").unlink()
        rc, out, err = run_main(run.dir)
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("ACTIVITY.txt", err)

    def test_what_the_logs_hold_is_scrubbed(self):
        run = Run()
        # made-up values, put together here so that the file holds no address
        address, mail, home = ".".join(["10", "1", "2", "3"]), "@".join(["a.b", "example.org"]), "/home/" + "someone"
        (run.dir / "ACTIVITY.txt").write_text(f"ssh from {address} by {mail} in {home}/x\n")
        out = self.report(run)
        self.assertIn("    ssh from <address> by <e-mail> in /home/<user>/x", out)
        for x in (address, "example.org", "someone"):
            self.assertNotIn(x, out)

    def test_refused_grades_and_a_crash_of_the_report(self):
        run = Run()
        rc, out, _ = run_main(run.dir, grades=False)
        self.assertEqual(rc, 1)
        self.assertIn("The grades were refused: ", out)

        def broken(*a):
            raise KeyError("x")
        rc, out, err = run_main(run.dir, more=((J, "judge", broken),))
        self.assertEqual((rc, out), (3, ""))
        self.assertIn("crashed", err)


# ------------------------------------------------------------------ the runner's own records ----
class RRKit:
    """A Phase R square the runner wrote against the fake build's server, over the first four prompts of each
    arm-run (four, so that an arm at four in flight reaches four), with one retry round's arm-run and the driver's
    files around them. The one field edited is only_tags, which a full run records as null."""

    RETRIED = (R.arm("new1", "c4"), 3)

    def __init__(self):
        self.k = k = TR.RKit({"max_tokens": 64, "p_hold": TP.HOLD})
        self.tags = k.tags(4)
        common = {"BENCH_ONLY_TAGS": ",".join(self.tags), "BENCH_SCHEDULE_SEED": str(R.SEED), "timeout": 900}
        self.proc = k.run(BENCH_ARMS=",".join(ARMS), BENCH_ORDER="williams", BENCH_REPEATS=str(R.SUB_BLOCKS), **common)
        self.dir = k.t / "results" / NAME
        self.dir.mkdir(parents=True)
        arm, s = self.RETRIED
        shutil.move(str(k.out), str(self.dir / "sq1"))
        self.again = k.run(BENCH_ARMS=arm, BENCH_ORDER="cyclic", BENCH_REPEATS="1", BENCH_BLOCK=str(s), **common)
        shutil.move(str(k.out), str(self.dir / f"retry_{arm}_rep{s}"))
        self.man = json.loads((self.dir / "sq1" / "manifest.json").read_text())
        here = {"qwen4-old": k.old1, "qwen4-old-second": k.old2, "qwen4": k.new1, "qwen4-second": k.new2}
        self.files = [(m, path, TN.TM.sha_of(here[m]), here[m].stat().st_size) for m, path, _, _ in RR.RPL.files()]
        for f in self.dir.glob("*/manifest.json"):
            man = json.loads(f.read_text())
            man["only_tags"] = None
            f.write_text(json.dumps(man))
        self.cpus = {s.get("cpus_allowed") for f in self.dir.glob("*/*__rep*.json")
                     for s in json.loads(f.read_text())["servers"]}
        reg = {m: f"{path} sha256 {sha} ({size} bytes)" for m, path, sha, size in self.files}
        env = env_text()
        for head, model in (("old model file", "qwen4-old"), ("new model file", "qwen4"),
                            ("its second file", "qwen4-second")):
            env = re.sub(rf"^{head}: .*$", f"{head}: {reg[model]}", env, flags=re.M)
        env = env.replace(f"HEAD {COMMIT}  tree {TREE}", f"HEAD {k.nbuild['commit']}  tree {k.nbuild['tree']}")
        env = env.replace(f"sha256 {REC};", f"sha256 {k.nrec_sha};")
        env = env.replace(f"--expect-zeroed {ZG}", f"--expect-zeroed {self.man['offsets_zeroed']}")
        for f, text in (("env.txt", env), ("offsets.txt", OFFSETS), ("RUN_COMPLETE", "x\n"),
                        ("gpu_state_after.txt", TG.ZEROED_STATE), ("ACTIVITY.txt", "no activity found\n"),
                        ("kernel.log", "-- No entries --\n")):
            (self.dir / f).write_text(text)

    def patched(self):
        meta = RR.H.prompt_meta()[1]
        s = contextlib.ExitStack()
        for obj, name, value in (
                (RR.RPL, "files", lambda *a: self.files), (D, "PORT", self.man["port"]),
                (RR.H, "CPUS", tuple(self.cpus)), (NR, "CLIENT_CPUS", self.man["client_cpus"]),
                (NR, "read_build", lambda: (self.k.nbuild, self.k.nrec_sha, None)),
                (RC, "KERNEL_LOG_CMD", self.man["kernel_log_cmd"]), (RC, "XID_WAIT_S", self.man["xid_wait_s"]),
                (RR.H, "prompt_meta", lambda *a, **k: (list(self.tags), {t: meta[t] for t in self.tags})),
                (RR, "committed_runs", lambda *a: []), (X, "read_grades", lambda data, run_dir: ({}, None))):
            s.enter_context(mock.patch.object(obj, name, value))
        return s


_CACHE = TG.Cached(lambda: RRKit())


class TheRunnersSquare(Case):
    """The loader and the report on what the runner writes: a field it names otherwise, or a check that refuses
    its records, shows here."""

    @classmethod
    def setUpClass(cls):
        cls.kit = _CACHE.kit()

    def test_the_square_and_a_retry_load_with_no_reason_and_every_arm_run_counted(self):
        for proc in (self.kit.proc, self.kit.again):
            self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])
        with self.kit.patched():
            data = RR.load(self.kit.dir)
            why = RR.gates(self.kit.dir, data)
        self.assertEqual(why, [])
        self.assertEqual((data["material"], data["not_counted"]), ([], []))
        self.assertEqual((len(data["counted"]), len(data["tab"])), (96, 96 * 4))
        # the retried arm-run counted in the square: the retry's record is loaded and held, and not used
        arm, s = self.kit.RETRIED
        self.assertEqual(data["runs"][("retry", arm, s)]["why"], None)
        self.assertEqual(data["counted"][(arm, s)], "sq1")

    def test_the_driver_gets_no_retry_and_the_report_prints(self):
        out, err = io.StringIO(), io.StringIO()
        with self.kit.patched(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = (RR.main(["--retries", "1", str(self.kit.dir)]), RR.main(["--retries", "2", str(self.kit.dir)]))
        self.assertEqual((rc, out.getvalue()), ((0, 0), ""), err.getvalue())
        with self.kit.patched(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = RR.main([str(self.kit.dir)])
        text = out.getvalue()
        self.assertEqual(rc, 0, err.getvalue()[-2000:] + text[:2000])
        self.assertIn("## Verdicts", text)
        self.assertIn("- holds: 0 of 16 judged pairs", text)
        self.assertEqual([len(t) for t in TD.tables(part(text, "The families").splitlines())], [9, 3, 3, 3])
        self.assertNotIn("not judged", part(text, "The families"))

    def test_a_filtered_run_is_refused_by_the_field_the_fixture_edits(self):
        d = TG.scratch() / "results" / NAME
        shutil.copytree(self.kit.dir, d, symlinks=True)
        man = json.loads((d / "sq1" / "manifest.json").read_text())
        man["only_tags"] = self.kit.tags
        (d / "sq1" / "manifest.json").write_text(json.dumps(man))
        with self.kit.patched():
            got = RR.load(d)["material"]
        self.assertEqual(len(got), 1, got)
        self.assertTrue(got[0].startswith("sq1 manifest only_tags is "), got)


if __name__ == "__main__":
    unittest.main()
