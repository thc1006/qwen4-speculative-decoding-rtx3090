"""analysis/s_report.py: Phase S's report, its loader, run gates, retries and printing (PREREGISTRATION.md, Phase
S; bench/S_HARNESS.md).

Most tests write a run directory in the runner's layout over tests.test_s_judge's six made-up prompts, with the
manifest written out here from the registered values, and read it with the checks that need the card, the build's
record and the model file replaced. TheRunnersSquare reads a square and a retry the runner wrote against the fake
server, with the real checks of each server, request and manifest.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_s as TS
import tests.test_s_judge as TJ

TP = TS.TP
TN = TP.TN
TG = TN.TG
ROOT = Path(__file__).resolve().parents[1]

import s_report as SR  # noqa: E402  (tests.test_s_judge put analysis/ and bench/ on sys.path)

S, J, X, D, NB, NR, PR, SC, A = SR.S, SR.J, SR.X, SR.D, SR.NB, SR.NR, SR.PR, SR.SC, SR.A
ARMS = list(S.ARMS)
TAGS, META = TJ.TAGS, TJ.META
BUILD = "u4897f07"
COMMIT, TREE, REC = "c" * 40, "e" * 40, "7" * 64
SHA = "ab" * 20
WANT = {BUILD: {"commit": COMMIT, "server_sha256": "5" * 64, "lib_sha256": {"libggml.so": "6" * 64}}}
FILES = [("qwen4", "models/UD-IQ4_XS-mtp1207/q-00001-of-00002.gguf", "3" * 64, 101),
         ("qwen4-second", "models/UD-IQ4_XS-mtp1207/q-00002-of-00002.gguf", "2" * 64, 50)]
NEW, NEW2 = (f"/m/{path}" for _, path, _, _ in FILES)
ZG = "2130,9751"
NAME = "s1_20261228_000000"
COND = {a: c for a, (c, _) in J.ARM_OF.items()}
DEPTH = {a: d for a, (_, d) in J.ARM_OF.items()}
LEVEL = {a: S.LEVEL[COND[a]] for a in ARMS}


def A_(depth: int, cond: str = "on") -> str:
    return S.arm(depth, cond)


# the driver dates every line of offsets.txt
OFFSETS = "".join(f"2026-12-28T10:00:00+08:00 {line}" for line in TG.OFFSETS_TXT.splitlines(True))


def tearDownModule():
    TS.tearDownModule()


def manifest(arms: list[str] = ARMS, square: bool = True, block: int | None = None) -> dict:
    """The registered run's manifest, or a retry's of one arm-run, as the registration gives each value."""
    m = {"prompt_set": "h100", "prompt_file": "bench/prompts/s_prompts.jsonl",
         "prompt_file_sha256": S.PROMPTS_SHA, "max_tokens": 2048, "logprobs": False,
         "cache_prompt": "off", "concurrency": 1, "think": "on", "ignore_eos": False, "temperature": 0.0,
         "seed": 42, "log_args": ["-lv", "4"], "common_args": list(A.COMMON), "hardcap_suffix": None,
         "load_pilot": False, "graph_debug": False, "port": D.PORT, "pilot_set": None, "p_run": True,
         "p_pilot_long": [], "s_run": True, "s_sub_blocks": json.loads(json.dumps(S.schedule())),
         "prompt_tags": list(TAGS), "arms": {a: D.flags_of(SC.base(a)) for a in arms},
         "arm_concurrency": {a: None if LEVEL[a] == 1 else LEVEL[a] for a in arms},
         "arm_think": {a: COND[a] != "off" for a in arms}, "bin_suffix": "-u4897f07",
         "arm_build": {a: BUILD for a in arms}, "server_bin": {BUILD: "/b/llama-server"},
         "arm_server_bin": {a: "/b/llama-server" for a in arms}, "stream": True, "nostream_suffix": "-nostream",
         "arm_streamed": {a: True for a in arms}, "request_body": NR.REQUEST_BODY, "client_cpus": NR.CLIENT_CPUS,
         "model_suffix": "-mtp1207", "target": NEW, "alt_target": NEW, "target_sha256": "3" * 64,
         "target_files": [{"path": NEW, "sha256": "3" * 64}, {"path": NEW2, "sha256": "2" * 64}],
         "alt_target_files": [{"path": NEW, "sha256": "3" * 64}, {"path": NEW2, "sha256": "2" * 64}],
         "arm_target": {a: NEW for a in arms}, "kernel_log_cmd": SC.KERNEL_LOG_CMD,
         "xid_wait_s": SC.XID_WAIT_S, "request_limits": {"all": 120}, "request_timeout_s": None, "only_tags": None,
         "block": block, "crash_gate": ["bash", "bench/gpu_state.sh", "--expect-zeroed", ZG], "offsets_zeroed": ZG,
         "build_record": {"path": NB.RECORD_REL, "sha256": REC}, "build_expect": WANT, "build_tree": TREE,
         "server_sha256": {BUILD: "5" * 64}, "server_lib_sha256": {BUILD: WANT[BUILD]["lib_sha256"]},
         "runner_sha256": PR.runner_sha256()}
    if square:
        m.update({"schedule_seed": 20261232, "order_mode": "williams", "repeats": 8, "schedule": TJ.schedule_rows()})
    else:
        m.update({"order_mode": "cyclic", "repeats": 1})
    return json.loads(json.dumps(m))


def complete(arm: str, res: dict) -> dict:
    """What the loader's checks read of a record beyond tests.test_s_judge's."""
    n = LEVEL[arm]
    res["max_client_requests_in_flight"] = n
    res["servers"][0].update({"warmup": {"ok": True, "slots": list(range(n)), "requests": n}, "slot_problems": [],
                              "degrade_lines": 0, "server_mapped": {"/b/libggml.so": {"sha256": "6" * 64}},
                              "server_identity": {"model_path": NEW,
                                                  "mtp_draft_model": None if DEPTH[arm] == 0 else NEW}})
    return res


def crash(**kw) -> dict:
    """A crash the runner records, of class O: a lone Xid 31."""
    c = {"class": "O", "kernel_log_read": True, "xid_codes": [31], "client_in_flight": [], "in_flight": [],
         "exposure_prompt_tokens": 600, "sent_unlogged": []}
    c.update(kw)
    return c


def env_text() -> str:
    reg = {m: f"{path} sha256 {sha} ({size} bytes)" for m, path, sha, size in FILES}
    return ("date: 2026-12-28T10:00:00+08:00\n"
            "run: s1  seed: 20261232  arms: x\n"
            "pilot: 0  client cpus: 8-10  sampler cpu: 11\n"
            f"new model file: {reg['qwen4']}\n"
            f"its second file: {reg['qwen4-second']}\n"
            "model check: checked: 2 files, 2 distinct, 20.0 s\n"
            f"build's clone: /c  HEAD {COMMIT}  tree {TREE}  status: clean\n"
            f"build's record: {NB.RECORD_REL} sha256 {REC}; 12 files of 1 build, 0 differences\n"
            "kernel log: read by sudo -n journalctl -k before the run\n"
            f"positive control: pass results/pilot/sload_20261228_000000 pilot commit {SHA} run commit {SHA}\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed {ZG}\n"
            f"git: {SHA} 0 modified tracked files\n")


class Run:
    """A run directory in the runner's and the driver's layout, written from in-memory data (tests.test_s_judge
    `make`); `write` again after a change to the data."""

    def __init__(self, tokens: dict | None = None, per_cond: dict | None = None, name: str = NAME,
                 root: Path | None = None):
        self.data = TJ.make(tokens, per_cond)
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
    """The checks that need the card, the build's record and the model file replaced: a server or a request fails
    where the test says so under "bad"."""
    s = contextlib.ExitStack()
    for obj, name, value in (
            (SC, "server_problem", lambda srv, arm, man, want, mapped0: srv.get("bad")),
            (NR, "row_problem",
             lambda row, stem, meta: "a degrade line inside it" if row.get("degrade_lines") else row.get("bad")),
            (SR.H, "prompt_meta", lambda *a, **k: (list(TAGS), META)),
            (NR, "read_build", lambda: ({"commit": COMMIT, "tree": TREE}, REC, None)),
            (NR, "expected", lambda build: WANT), (SR.SPL, "files", lambda *a: list(FILES)),
            (SR, "committed_runs", lambda *a: [])) + tuple(more):
        s.enter_context(mock.patch.object(obj, name, value))
    if grades:
        s.enter_context(mock.patch.object(X, "read_grades", lambda data, run_dir: ({}, None)))
        s.enter_context(mock.patch.object(X, "earlier_runs", lambda: {}))
    return s


def run_main(*argv: str, more=(), grades: bool = True) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with patched(*more, grades=grades), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = SR.main([str(x) for x in argv])
    return rc, out.getvalue(), err.getvalue()


def part(text: str, title: str) -> str:
    """The report's `## title` or `### title` part, to the next heading of its level or above."""
    lines = text.splitlines()
    at = [i for i, x in enumerate(lines) if re.match(rf"##+ {re.escape(title)}($| \(|:)", x)]
    assert len(at) == 1, (title, len(at))
    depth = len(lines[at[0]]) - len(lines[at[0]].lstrip("#"))
    end = next((j for j in range(at[0] + 1, len(lines))
                if lines[j].startswith("#") and len(lines[j]) - len(lines[j].lstrip("#")) <= depth), len(lines))
    return "\n".join(lines[at[0]:end])


class Case(unittest.TestCase):
    def load(self, run: Run, *more) -> dict:
        with patched(*more):
            return SR.load(run.dir)

    def why(self, run: Run, *more) -> list[str]:
        with patched(*more):
            return SR.gates(run.dir, SR.load(run.dir))

    def has(self, items: list[str], want: str) -> None:
        self.assertTrue(any(want in x for x in items), (want, items[:6]))

    def lacks(self, items: list[str], want: str) -> None:
        self.assertFalse([x for x in items if want in x], want)


# ------------------------------------------------------------------ the manifests ----
class TheManifest(Case):
    def problems(self, man: dict, arms=ARMS, square: bool = True, block: int | None = None) -> list[str]:
        with patched():
            return SR.manifest_problems(man, "sq1", list(arms), square, block)

    def test_the_registered_square_and_each_arms_retry_pass(self):
        self.assertEqual(self.problems(manifest()), [])
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(self.problems(manifest([arm], False, 3), [arm], False, 3), [])

    def test_each_value_is_held_to_the_registration(self):
        sched = json.loads(json.dumps(S.schedule()))
        rows = TJ.schedule_rows()
        changes = {"prompt_set": "h8", "prompt_file": "bench/prompts/h_prompts.jsonl", "max_tokens": 4096,
                   "logprobs": True, "cache_prompt": "on", "concurrency": 2, "think": "off", "ignore_eos": True,
                   "temperature": 0.8, "seed": 1, "log_args": [], "common_args": [], "hardcap_suffix": "-x",
                   "load_pilot": True, "graph_debug": True, "port": 1, "pilot_set": "g", "p_run": False,
                   "p_pilot_long": ["a"], "s_run": None, "s_sub_blocks": sched[1:], "prompt_tags": TAGS[:-1],
                   "bin_suffix": "-x", "stream": False, "nostream_suffix": "-x", "request_body": {},
                   "client_cpus": [0], "model_suffix": "-x", "kernel_log_cmd": "true", "xid_wait_s": 0,
                   "request_limits": {"all": 60}, "request_timeout_s": 5, "block": 2, "only_tags": TAGS[:1],
                   "schedule_seed": 1, "order_mode": "latin", "repeats": 7, "schedule": rows[1:]}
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

    def test_each_of_the_sixteen_arms_is_held_to_its_own_settings(self):
        for arm in ARMS:
            wrong = {"arms": ["--x"], "arm_concurrency": 8, "arm_think": COND[arm] == "off", "arm_build": "x",
                     "arm_server_bin": "/x", "arm_streamed": False, "arm_target": "/m/other.gguf"}
            for key, value in wrong.items():
                with self.subTest(arm=arm, key=key):
                    man = manifest()
                    man[key][arm] = value
                    got = self.problems(man)
                    self.assertEqual(len(got), 1, got)
                    self.assertTrue(got[0].startswith(f"sq1 manifest {key} is "), got)
        # one request in flight records no concurrency of its own, and 1 is not that
        man = manifest()
        man["arm_concurrency"][A_(0, "off")] = 1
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
        for key in ("n_build", "model2_suffix", "alt_target2", "r_run"):
            with self.subTest(extra=key):
                self.assertEqual(self.problems(dict(manifest(), **{key: "x"})),
                                 [f"sq1 manifest names another phase's run ({key})"])
        for gate in (["bash", "bench/gpu_state.sh", "--expect-zeroed", "1,2"], ["true"],
                     ["bash", "bench/gpu_state.sh", "--expect", ZG]):
            with self.subTest(gate=gate):
                got = self.problems(dict(manifest(), crash_gate=gate))
                self.assertEqual(len(got), 1, got)
                self.assertIn("sq1 crash gate is ", got[0])

    def test_both_of_the_manifests_files_are_the_new_one(self):
        with patched():
            self.assertEqual(SR.file_problems(manifest(), "sq1", FILES), [])
            for key, listed in (("target", "target_files"), ("alt_target", "alt_target_files")):
                for i in (0, 1):
                    with self.subTest(listed=listed, split=i):
                        man = manifest()
                        man[listed][i]["sha256"] = "9" * 64
                        self.assertEqual(SR.file_problems(man, "retry_a", FILES),
                                         [f"retry_a manifest: {key} and {listed} are not the registered new file, its "
                                          f"two splits at their paths with their sha256"])
            self.assertEqual(SR.file_problems(man, "sq1", None), [])

    def test_a_log_naming_another_file_is_listed(self):
        man = manifest()
        records = {("sq1", A_(2, "c2"), 1): {"servers": [{"server_identity": {"model_path": "/x.gguf",
                                                                               "mtp_draft_model": NEW}}]},
                   ("sq1", A_(0, "c2"), 1): {"servers": [{"server_identity": {"model_path": NEW}}]}}
        self.assertEqual(SR.named_problems(records, man),
                         [f"1 server logs or draft contexts name another file than the new one, the first: sq1 "
                          f"{A_(2, 'c2')} rep1: its log names the model '/x.gguf', not the new file {NEW!r}"])
        records[("sq1", A_(2, "c2"), 1)]["servers"][0]["server_identity"] = {"model_path": NEW,
                                                                            "mtp_draft_model": "/y.gguf"}
        self.has(SR.named_problems(records, man), "its MTP draft context '/y.gguf'")

    def test_the_prompt_files_sha_is_the_sections_once(self):
        section = f"## Phase S:\n\nThe prompts: `{S.PROMPTS}` (sha256 `{S.PROMPTS_SHA}`).\n"
        self.assertEqual(SR.prompt_sha(section), S.PROMPTS_SHA)
        self.assertEqual(SR.prompt_sha(), S.PROMPTS_SHA)
        for text in (section + section.split("\n\n")[1], "## Phase S:\n\nno prompts\n", "no section"):
            with self.subTest(text=text[:30]):
                self.assertIsNone(SR.prompt_sha(text))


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
            return SR.armrun_problem(res, arm, {}, None, None, TAGS)

    def test_each_reason_in_every_arm(self):
        for arm in ARMS:
            n = LEVEL[arm]
            with self.subTest(arm=arm):
                self.assertIsNone(self.problem(self.res(arm), arm))
                cases = {
                    "no record": None,
                    "crashed": {"crashed": [{}]},
                    "2 server instances, not one": {"servers": self.res(arm)["servers"] * 2},
                    "its server: not the file": {"servers": [dict(self.res(arm)["servers"][0], bad="not the file")]},
                    f"its warm-up is not {n} requests, one to each slot":
                        {"servers": [dict(self.res(arm)["servers"][0], warmup={"ok": False})]},
                    f"its client reached {n + 1} requests in flight, not {n}":
                        {"max_client_requests_in_flight": n + 1},
                    "its slots' counts do not match its log: ['x']":
                        {"servers": [dict(self.res(arm)["servers"][0], slot_problems=["x"])]},
                    f"it answered {len(TAGS) - 1} of the {len(TAGS)} prompts once each":
                        {"rows": [{"tag": t} for t in TAGS[1:]]}}
                for want, change in cases.items():
                    res = None if change is None else dict(self.res(arm), **change)
                    self.assertEqual(self.problem(res, arm), want, change)
                degraded = dict(self.res(arm), servers=[dict(self.res(arm)["servers"][0], degrade_lines=2)])
                self.assertEqual(self.problem(degraded, arm), None if n == 1 else PR.DEGRADE_WHY.format(2))

    def test_a_degrade_line_drops_one_in_flight_requests_alone(self):
        with patched():
            for arm in ARMS:
                with self.subTest(arm=arm):
                    self.assertEqual(SR.row_why({"degrade_lines": 1}, arm, META),
                                     "a degrade line inside it" if LEVEL[arm] == 1 else None)

    def test_a_baseline_has_two_retry_rounds_and_an_mtp_arm_one(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(SR.rounds_of(arm), ("sq1", "retry", "retry2") if DEPTH[arm] == 0 else
                                 ("sq1", "retry"))
        bad = {"ok": False, "why": "crashed"}
        good = {"ok": True, "why": None}
        base, mtp = A_(0), A_(2)
        runs = {(r, a, 0): x for a in (base, mtp) for r, x in (("sq1", bad), ("retry", bad), ("retry2", good))}
        self.assertEqual((SR.counted_round(runs, base, 0), SR.counted_round(runs, mtp, 0)), ("retry2", None))
        runs[("sq1", base, 0)] = {"ok": False, "why": "its server: x"}
        self.assertIsNone(SR.counted_round(runs, base, 0))


# ------------------------------------------------------------------ the loader ----
class TheLoader(Case):
    def test_every_arm_run_of_the_schedule_is_read_and_counted(self):
        data = self.load(Run())
        self.assertEqual((len(data["counted"]), len(data["tab"]), data["material"], data["not_counted"]),
                         (96, 96 * len(TAGS), [], []))
        self.assertEqual({s for (a, s) in data["counted"] if LEVEL[a] == 1}, {0, 1, 2, 3})
        self.assertEqual({s for (a, s) in data["counted"] if LEVEL[a] > 1}, set(range(8)))

    def test_each_manifest_and_record_is_held(self):
        arm = A_(3, "c4")
        cases = [
            (lambda r: r.man.update(seed=1), "sq1 manifest seed is 1"),
            (lambda r: r.man.update(prompt_file_sha256="0" * 64), "sq1 ran the prompt file of sha256"),
            (lambda r: r.man["target_files"][0].update(sha256="0" * 64), "sq1 manifest: target and target_files"),
            (lambda r: r.res(arm, 5).update(repeat=4), f"sq1/{arm}__rep5.json records repeat 4, not sub-block 5"),
        ]
        for change, want in cases:
            with self.subTest(want=want):
                run = Run()
                change(run)
                run.write()
                self.has(self.load(run)["material"], want)
        run = Run()
        run.retry(arm, 5)
        run.write()
        self.assertEqual(self.load(run)["material"], [])
        for change, want in (
                (lambda m: m.update(seed=1), f"retry_{arm}_rep5 manifest seed is 1"),
                (lambda m: m["target_files"][1].update(sha256="0" * 64), "hashed other model files than sq1 did"),
                (lambda m: m["target_files"][1].update(sha256="0" * 64),
                 f"retry_{arm}_rep5 manifest: target and target_files"),
                (lambda m: m.update(offsets_zeroed="1,2", crash_gate=m["crash_gate"][:3] + ["1,2"]),
                 "ran against other zeroed clocks than sq1")):
            with self.subTest(want=want):
                run.write()
                run.edit(f"retry_{arm}_rep5/manifest.json", change)
                self.has(self.load(run)["material"], want)

    def test_another_file_in_a_log_or_changed_while_it_ran(self):
        run = Run()
        arm = A_(3, "c4")
        run.res(arm, 5)["servers"][0]["server_identity"]["model_path"] = "/x.gguf"
        run.write()
        self.has(self.load(run)["material"], "1 server logs or draft contexts name another file than the new one")
        run = Run()
        (run.dir / "sq1" / "RUN_FAILED.json").write_text(json.dumps({"problems": ["a model file changed: x"]}))
        self.has(self.load(run)["material"], "sq1: a model file changed: x")

    def test_the_prompt_file_in_the_tree_and_the_sections_sha(self):
        run = Run()
        self.has(self.load(run, (SR, "prompt_sha", lambda *a: "0" * 64))["material"],
                 "Phase S's section does not give the prompt file's sha256")
        self.has(self.load(run, (SR, "PROMPT_FILE", ROOT / "bench" / "prompts" / "h_prompts.jsonl"))["material"],
                 "bench/prompts/s_prompts.jsonl in this tree is not the registered file")

    def test_a_crashed_arm_runs_exposure_and_crashes(self):
        run = Run()
        arm = A_(2, "c2")
        run.crashed(arm, 1, sent_unlogged=[TAGS[0]])
        run.res(arm, 2)["rows"][0]["prompt_n"] = 100
        run.write()
        data = self.load(run)
        self.assertEqual(data["runs"][("sq1", arm, 1)]["tokens"], 700)
        self.assertEqual([(c["arm"], c["block"], c["class"]) for c in data["crashes"]], [(arm, 1, "O")])
        self.assertNotIn((arm, 1), data["counted"])


# ------------------------------------------------------------------ the retries ----
class TheRetries(Case):
    def retries(self, run: Run, n: int) -> list:
        with patched():
            return SR.retries(run.dir, n)

    def test_round_one_takes_every_crashed_missing_or_degraded_arm_run_and_round_two_baselines(self):
        run = Run()
        mtp, base, degraded, one = A_(3, "on"), A_(0, "c4"), A_(1, "c2"), A_(1, "off")
        run.crashed(mtp, 3)
        run.crashed(base, 7)
        run.res(degraded, 2)["servers"][0]["degrade_lines"] = 1
        run.res(one, 0)["servers"][0]["degrade_lines"] = 1       # one in flight: the request alone
        gone = run.data["records"].pop(("sq1", A_(2, "on"), 1))
        run.write()
        self.assertEqual(self.retries(run, 1), [(A_(2, "on"), 1), (degraded, 2), (mtp, 3), (base, 7)])
        run.retry(mtp, 3)["crashed"] = [crash()]
        run.retry(base, 7)["crashed"] = [crash()]
        run.retry(degraded, 2)
        run.data["records"][("retry", A_(2, "on"), 1)] = dict(gone, repeat=0, block=1)
        run.write()
        self.assertEqual(self.retries(run, 2), [(base, 7)])
        self.assertEqual(self.retries(run, 1), [])           # already run again

    def test_one_reason_over_half_the_first_attempts_stops_the_retries(self):
        run = Run()
        for (rnd, arm, s), res in run.data["records"].items():
            for r in res["rows"]:
                r["bad"] = "its text is cut"
        run.write()
        with patched(), self.assertRaisesRegex(SystemExit, "for one reason, 'its text is cut'"):
            SR.retries(run.dir, 1)
        rc, out, err = run_main("--retries", "1", run.dir)
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("no retries: ", err)

    def test_the_command(self):
        run = Run()
        arm = A_(1, "c4")
        run.crashed(arm, 6)
        run.write()
        self.assertEqual(run_main("--retries", "1", run.dir)[:2], (0, f"{arm} 6\n"))
        self.assertEqual(run_main("--retries", "3", run.dir)[0], 2)
        self.assertEqual(run_main("--retries", "1")[0], 2)
        shutil.rmtree(run.dir / "sq1")
        rc, out, err = run_main("--retries", "1", run.dir)
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("sq1/manifest.json is missing or not JSON", err)


# ------------------------------------------------------------------ the gates ----
class TheGates(Case):
    def test_the_clean_run_has_no_reason(self):
        self.assertEqual(self.why(Run()), [])

    def test_each_missing_record_is_a_reason(self):
        marker = A_(1, "c2")
        cases = [
            (lambda r: (r.dir / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE"),
            (lambda r: r.drop("env.txt", "pilot: 0"), "env.txt does not record a run that is not a pilot"),
            (lambda r: r.sub("env.txt", "run: s1 ", "run: r1 "), "env.txt names run 'r1', not s1"),
            (lambda r: r.drop("env.txt", "positive control:"),
             "env.txt records no passing control from a Phase S load pilot"),
            (lambda r: r.drop("env.txt", "offsets_zeroed:"), "env.txt does not record the offsets zeroed"),
            (lambda r: r.drop("offsets.txt", "restored:"), "offsets.txt does not record the clock offsets restored"),
            (lambda r: r.drop("env.txt", "kernel log:"), "env.txt does not record that the kernel log was read"),
            (lambda r: r.drop("env.txt", "build's clone:"), "env.txt does not record the build's clone"),
            (lambda r: r.drop("env.txt", "build's record:"), "env.txt does not record every file of the build"),
            (lambda r: r.drop("env.txt", "new model file:"), "env.txt does not record the new file"),
            (lambda r: r.drop("env.txt", "its second file:"), "env.txt does not record the new file"),
            (lambda r: r.sub("env.txt", "checked: 2 files, 2 distinct", "checked: 4 files, 3 distinct"),
             "env.txt does not record the new file"),
            (lambda r: r.drop("env.txt", "crash gate and every check"),
             "env.txt does not record the offsets zeroed"),
            (lambda r: r.drop("offsets.txt", "passed after the restore"),
             "offsets.txt does not record the clock offsets restored"),
            (lambda r: (r.dir / "gpu_state_after.txt").unlink(), "the clock-state check at the end of the run"),
            (lambda r: (r.dir / "STOPPED.txt").write_text("x\n"), "the run has STOPPED.txt"),
            (lambda r: (r.dir / "OFFSETS_NOT_RESTORED").write_text("x\n"), "the run has OFFSETS_NOT_RESTORED"),
            (lambda r: (r.dir / "sq1" / "HANG.json").write_text("{}"), "sq1 has HANG.json"),
            (lambda r: (r.dir / "sq1" / f"{marker}__rep3.json").unlink(),
             f"1 of the schedule's 96 arm-runs have no record, the first {marker} rep3"),
            (lambda r: (r.dir / "ACTIVITY.txt").unlink(), SR.NO_ACTIVITY),
        ]
        for change, want in cases:
            with self.subTest(want=want):
                run = Run()
                change(run)
                self.has(self.why(run), want)

    def test_a_pilots_directory_and_one_reason_are_reasons(self):
        run = Run(root=TG.scratch() / "results" / "pilot")
        self.has(self.why(run), "env.txt does not record a run that is not a pilot")
        run = Run()
        for res in run.data["records"].values():
            for r in res["rows"]:
                r["bad"] = "its text is cut"
        self.has(self.why(run.write()), "for one reason, 'its text is cut'")


# ------------------------------------------------------------------ the other runs ----
class TheOtherRuns(Case):
    def test_the_phases_committed_runs(self):
        root = TG.scratch()
        for name in ("s1_20261228_000001", "s1_20261228_000002", "r1_20261227_000000", "s1_x", "pilot"):
            (root / "results" / name / "sq1").mkdir(parents=True)
            (root / "results" / name / "sq1" / "manifest.json").write_text("{}")
        (root / "results" / "s1_20261228_000003").mkdir()
        self.assertEqual([d.name for d in SR.committed_runs(root)], ["s1_20261228_000001", "s1_20261228_000002"])

    def test_the_run_judged_is_the_first_that_completes_with_nothing_under_no_verdicts(self):
        clean = {"why": [SR.NO_ACTIVITY], "failing": [], "final": False}
        bad = {"why": ["x"], "failing": [], "final": False}
        self.assertEqual(SR.rerun_why("s1_2", {"s1_1": bad}), [])
        self.assertIn("the run judged is s1_1", "\n".join(SR.rerun_why("s1_2", {"s1_1": clean})))
        self.assertIn("s1_1, an earlier run, completed",
                      "\n".join(SR.rerun_why("s1_2", {"s1_1": dict(bad, final=True)})))
        self.assertEqual(len(SR.rerun_why("s1_3", {"s1_1": bad, "s1_2": bad})), 1)
        self.assertEqual(SR.rerun_why("s1_0", {"s1_1": clean}), [])

    def test_a_run_whose_known_negative_failed_is_not_run_again(self):
        run = Run()
        with patched():
            self.assertFalse(SR.not_run_again(run.dir, SR.load(run.dir)))
        run.res(A_(3, "off"), 1)["rows"][0]["content"] = "other"
        run.write()
        with patched():
            data = SR.load(run.dir)
            self.assertTrue(SR.not_run_again(run.dir, data))
            (run.dir / "STOPPED.txt").write_text("x\n")
            self.assertFalse(SR.not_run_again(run.dir, data))

    def test_an_earlier_completed_run_withholds_a_later_ones_verdicts(self):
        first = Run(name="s1_20261228_000001")
        second = Run(name="s1_20261228_000002", root=first.dir.parent)
        with patched((SR, "committed_runs", lambda *a: [first.dir, second.dir])):
            got = SR.analyse(second.dir)
        self.assertEqual(got["judgement"]["why_gated"],
                         ['the run judged is s1_20261228_000001, an earlier one that completes with nothing under "No '
                          'verdicts"'])


# ------------------------------------------------------------------ the report ----
# depth 2 against depth 3 at c2 by sub-block: a mean a little above 1 with a wide interval
NOISY = (1650, 1350, 1700, 1300, 1650, 1350, 1700, 1300)


def noisy_run() -> Run:
    run = Run()
    for s, n in enumerate(NOISY):
        for r in run.res(A_(3, "c2"), s)["rows"]:
            r["predicted_n"] = n
    return run.write()


class TheReport(Case):
    def test_the_report_of_a_clean_run(self):
        rc, out, err = run_main(Run().dir)
        self.assertEqual(rc, 0, err[-2000:])
        self.assertTrue(out.startswith(f"# Phase S, {NAME}: {96 * 6} of {96 * 6} requests counted\n"), out[:200])
        self.assertIn("- computed: no reason under \"No verdicts\" holds", part(out, "Verdicts"))
        self.assertIn("    no activity found", part(out, "Activity on the host"))
        self.assertIn("- holds: 0 of 48 judged pairs", part(out, "The known negative"))
        fam = part(out, "The families")
        for family, n in (("E", 12), ("L", 4), ("U", 4)):
            body = fam.split(f"### Family {family}:", 1)[1].split("###", 1)[0]
            self.assertEqual(len([x for x in body.splitlines() if x.startswith("| ")]) - 1, n, family)
        for cond in S.CONDITIONS:
            text = part(out, S.COND_TEXT[cond][0].upper() + S.COND_TEXT[cond][1:])
            self.assertIn("- the rule gives depth 2\n- the README's depth 2 is borne out here, and depth 2 was shown "
                          "not more than 2 % slower than depth 3\n", text)
            self.assertIn("- L, depth 1 over depth 2: depth 1 is shown more than 2 % slower than depth 2", text)
            self.assertIn("- U, depth 2 over depth 3: depth 2 is shown not more than 2 % slower than depth 3 "
                          "(described, not judged)", text)
            self.assertIn("- E, depth 1 over no speculation: faster, by more than 1 %", text)
            self.assertIn("- eligible: depth 1, depth 2, depth 3\n- failing the crash rule: none", text)
        self.assertNotIn("within 2 %", out)
        self.assertIn("## Predictions", out)
        self.assertIn("## Described, not judged", out)
        self.assertEqual(run_main(Run().dir)[1].replace(NAME, ""), out.replace(NAME, ""))

    def test_the_same_files_give_the_same_bytes(self):
        run = Run()
        self.assertEqual(run_main(run.dir)[1], run_main(run.dir)[1])

    def test_a_difference_neither_way_is_borne_out_and_not_shown_within(self):
        rc, out, _ = run_main(noisy_run().dir)
        self.assertEqual(rc, 0)
        text = part(out, "Thinking on, two requests in flight")
        self.assertIn("- U, depth 2 over depth 3: depth 2 is not shown more than 2 % slower than depth 3", text)
        self.assertIn("- the README's depth 2 is borne out here, and depth 2 was not shown not more than 2 % slower "
                      "than depth 3", text)

    def test_a_decision_that_does_not_bear_depth_two_out_says_so(self):
        rc, out, _ = run_main(Run({3: 1600}).dir)
        self.assertEqual(rc, 0)
        text = part(out, "Thinking on, one request at a time")
        self.assertIn("- the rule gives depth 3\n- the README's depth 2 is not borne out here: the README keeps its "
                      "setting and says beside it that prompts not used to choose it did not bear it out\n", text)
        self.assertIn("- U, depth 2 over depth 3: depth 2 is shown more than 2 % slower than depth 3", text)
        run = Run()
        for s in range(8):
            run.crashed(A_(1, "c4"), s)
        out = run_main(run.write().dir)[1]
        text = part(out, "Thinking on, four requests in flight")
        self.assertIn("- failing the crash rule: depth 1", text)
        self.assertIn("is not borne out here", text)

    def test_no_decision_says_the_new_prompts_did_not_decide_it(self):
        run = Run()
        for s in range(5):
            (run.data["records"]).pop(("sq1", A_(3, "c4"), s))
        rc, out, _ = run_main(run.write().dir)
        self.assertEqual(rc, 1)                                  # a missing arm-run is "No verdicts"
        text = part(out, "Thinking on, four requests in flight")
        self.assertIn("- no decision: the README keeps its setting and says the new prompts did not decide it here "
                      "(no verdicts in this run)", text)
        self.assertIn("## No verdicts", out)

    def test_the_collapses_and_lost_sub_blocks_beside_each_decision(self):
        run = Run()
        arm = A_(2, "c2")
        for r in run.res(arm, 3)["rows"]:
            r.update(content=TJ.LOOP, predicted_n=2600)
        out = run_main(run.write().dir)[1]
        text = part(out, "Thinking on, two requests in flight")
        self.assertIn("| depth 2 | 6 | 0 | 0 | 0 |", text)
        self.assertIn("- E (depth 2 over no speculation): 3\n", text)
        self.assertIn("- U (depth 2 over depth 3): 3", text)

    def test_nothing_is_printed_before_the_activity_is_read(self):
        run = Run()
        (run.dir / "ACTIVITY.txt").unlink()
        rc, out, err = run_main(run.dir)
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("has no ACTIVITY.txt", err)
        self.assertEqual(run_main("--retries", "1", run.dir)[0], 0)

    def test_the_grades_refused_exit_1_and_say_so(self):
        rc, out, _ = run_main(Run().dir, more=((X, "earlier_runs", lambda: {}),), grades=False)
        self.assertEqual(rc, 1)
        self.assertIn("\nThe grades were refused: s_grade.json is missing", out)

    def test_published_text_names_no_home_address_or_ip(self):
        run = Run()
        (run.dir / "ACTIVITY.txt").write_text("read /home/someone/x from 10.1.2.3 by a@b.example\n")
        out = run_main(run.dir)[1]
        self.assertIn("    read /home/<user>/x from <address> by <e-mail>", out)

    def test_usage_and_a_crash(self):
        self.assertEqual(run_main()[0], 2)
        self.assertEqual(run_main("--x")[0], 2)
        run = Run()

        def broken(*a, **k):
            raise KeyError("x")
        rc, out, err = run_main(run.dir, more=((J, "judge", broken),))
        self.assertEqual((rc, out), (3, ""))
        self.assertIn("crashed", err)


# ------------------------------------------------------------------ the runner's own records ----
class SRKit:
    """A Phase S square the runner wrote against the fake build's server, over the first four prompts of each
    arm-run (four, so that an arm at four in flight reaches four), with one retry round's arm-run and the driver's
    files around them. The one field edited is only_tags, which a full run records as null."""

    RETRIED = (A_(3, "c4"), 5)

    def __init__(self):
        self.k = k = TS.SKit({"max_tokens": 64, "p_hold": TP.HOLD})
        self.tags = [p["tag"] for p in k.prompts][:4]
        common = {"BENCH_ONLY_TAGS": ",".join(self.tags), "BENCH_SCHEDULE_SEED": str(S.SEED), "timeout": 900}
        self.proc = k.run(BENCH_ARMS=",".join(ARMS), BENCH_ORDER="williams", BENCH_REPEATS=str(S.SUPER_BLOCKS),
                          **common)
        self.dir = k.t / "results" / NAME
        self.dir.mkdir(parents=True)
        arm, s = self.RETRIED
        shutil.move(str(k.out), str(self.dir / "sq1"))
        self.again = k.run(BENCH_ARMS=arm, BENCH_ORDER="cyclic", BENCH_REPEATS="1", BENCH_BLOCK=str(s), **common)
        shutil.move(str(k.out), str(self.dir / f"retry_{arm}_rep{s}"))
        self.man = json.loads((self.dir / "sq1" / "manifest.json").read_text())
        here = {"qwen4": k.new1, "qwen4-second": k.new2}
        self.files = [(m, path, TN.TM.sha_of(here[m]), here[m].stat().st_size) for m, path, _, _ in SR.SPL.files()]
        for f in self.dir.glob("*/manifest.json"):
            man = json.loads(f.read_text())
            man["only_tags"] = None
            f.write_text(json.dumps(man))
        self.cpus = {s.get("cpus_allowed") for f in self.dir.glob("*/*__rep*.json")
                     for s in json.loads(f.read_text())["servers"]}
        reg = {m: f"{path} sha256 {sha} ({size} bytes)" for m, path, sha, size in self.files}
        env = env_text()
        for head, model in (("new model file", "qwen4"), ("its second file", "qwen4-second")):
            env = re.sub(rf"^{head}: .*$", f"{head}: {reg[model]}", env, flags=re.M)
        env = env.replace(f"HEAD {COMMIT}  tree {TREE}", f"HEAD {k.nbuild['commit']}  tree {k.nbuild['tree']}")
        env = env.replace(f"sha256 {REC};", f"sha256 {k.nrec_sha};")
        env = env.replace(f"--expect-zeroed {ZG}", f"--expect-zeroed {self.man['offsets_zeroed']}")
        for f, text in (("env.txt", env), ("offsets.txt", OFFSETS), ("RUN_COMPLETE", "x\n"),
                        ("gpu_state_after.txt", TG.ZEROED_STATE), ("ACTIVITY.txt", "no activity found\n"),
                        ("kernel.log", "-- No entries --\n")):
            (self.dir / f).write_text(text)

    def patched(self):
        meta = SR.H.prompt_meta(SR.PROMPT_FILE)[1]
        s = contextlib.ExitStack()
        for obj, name, value in (
                (SR.SPL, "files", lambda *a: self.files), (D, "PORT", self.man["port"]),
                (SR.H, "CPUS", tuple(self.cpus)), (NR, "CLIENT_CPUS", self.man["client_cpus"]),
                (NR, "read_build", lambda: (self.k.nbuild, self.k.nrec_sha, None)),
                (SC, "KERNEL_LOG_CMD", self.man["kernel_log_cmd"]), (SC, "XID_WAIT_S", self.man["xid_wait_s"]),
                (SR.H, "prompt_meta", lambda *a, **k: (list(self.tags), {t: meta[t] for t in self.tags})),
                (SR, "committed_runs", lambda *a: []), (X, "read_grades", lambda data, run_dir: ({}, None)),
                (X, "earlier_runs", lambda: {})):
            s.enter_context(mock.patch.object(obj, name, value))
        return s


_CACHE = TG.Cached(lambda: SRKit())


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
            data = SR.load(self.kit.dir)
            why = SR.gates(self.kit.dir, data)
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
            rc = (SR.main(["--retries", "1", str(self.kit.dir)]), SR.main(["--retries", "2", str(self.kit.dir)]))
        self.assertEqual((rc, out.getvalue()), ((0, 0), ""), err.getvalue())
        with self.kit.patched(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = SR.main([str(self.kit.dir)])
        text = out.getvalue()
        self.assertEqual(rc, 0, err.getvalue()[-2000:] + text[:2000])
        self.assertIn("## Verdicts", text)
        self.assertIn("- holds: 0 of 32 judged pairs", text)
        self.assertNotIn("not judged: ", part(text, "The families"))

    def test_a_filtered_run_is_refused_by_the_field_the_fixture_edits(self):
        d = TG.scratch() / "results" / NAME
        shutil.copytree(self.kit.dir, d, symlinks=True)
        man = json.loads((d / "sq1" / "manifest.json").read_text())
        man["only_tags"] = self.kit.tags
        (d / "sq1" / "manifest.json").write_text(json.dumps(man))
        with self.kit.patched():
            got = SR.load(d)["material"]
        self.assertEqual(len(got), 1, got)
        self.assertTrue(got[0].startswith("sq1 manifest only_tags is "), got)


if __name__ == "__main__":
    unittest.main()
