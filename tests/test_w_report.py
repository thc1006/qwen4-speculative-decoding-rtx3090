"""analysis/w_report.py on sessions made from Phase T's run: its arm-runs, moved to Phase W's paths and build record,
with the rates of each arm at each clock pair set by factors the test knows."""
from __future__ import annotations

import datetime as dt
import functools
import hashlib
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import d_report as D  # noqa: E402
import n_builds as NB  # noqa: E402
import s_plan  # noqa: E402
import t_klog  # noqa: E402
import t_predictions as T  # noqa: E402
import w_control  # noqa: E402
import w_predictions as W  # noqa: E402
import w_report as WR  # noqa: E402

T_RUN = ROOT / W.T_RUN
COMMIT = "a" * 40
CREATED = "2027-01-02T00:00:00+0800"
START = dt.datetime.fromisoformat(CREATED).timestamp()
END = START + 400                                          # the block's completion, and its watcher's end
PASSED = {"verdict": "pass", "reasons": [], "commit": COMMIT, "cpu_median_cores": 0.1}
PATCHES: list = []


def setUpModule():
    """The load pilot and its commit are held by tests.test_w_run and the report's env checks below."""
    PATCHES.extend([mock.patch.object(w_control, "control", lambda pilot: dict(PASSED)),
                    mock.patch.object(w_control, "history", lambda root: []),
                    mock.patch.object(WR.G, "pilot_commit_problems", lambda *a: [])])
    for x in PATCHES:
        x.start()


def tearDownModule():
    while PATCHES:
        PATCHES.pop().stop()
ARM_OF_T = {a: a for a in T.ARMS}
ARM_OF_T[W.arm(4)] = W.arm(2)                              # depth 4 from depth 2's record


@functools.cache
def build() -> dict:
    got, why = WR.build_record()
    assert got, why
    return got


@functools.cache
def lib_map() -> dict:
    """Phase T's server and library hashes to Phase W's, so that T's records hold W's."""
    t = NB.read_record(T.BUILD_RECORD_SHA, ROOT, rel=T.BUILD_RECORD)
    out = {t["files"]["llama-server"]: build()["files"]["llama-server"]}
    for name, sha in NB.expected_lib_hashes(t).items():
        out[sha] = NB.expected_lib_hashes(build())[name]
    return out


@functools.cache
def t_record(arm: str) -> str:
    """Phase T's first arm-run of `arm`, as W's record: its paths and hashes W's, its rows' texts cut short."""
    name = sorted((T_RUN / "sq1").glob(f"{ARM_OF_T[arm]}__rep*.json"))[0]
    r = json.loads(name.read_text(encoding="utf-8"))
    tags = set(WR.order_and_meta()[0])
    r["rows"] = [x for x in r["rows"] if x["tag"] in tags]
    for x in r["rows"]:
        x.pop("tokens", None)
        for k in ("content", "reasoning_content"):
            if x.get(k):
                x[k] = x[k][:60]
    r["arm"] = arm
    if arm == W.arm(4):
        for s in r["servers"]:
            i = s["argv"].index("--spec-draft-n-max")
            s["argv"][i + 1] = "4"
            s["server_log_facts"]["spec_params"]["n_max"] = 4
    text = json.dumps(r).replace(T.HOME_DIR + "/", W.HOME_DIR + "/")
    for old, new in lib_map().items():
        text = text.replace(old, new)
    return text


@functools.cache
def template() -> dict:
    return D.read_json(WR.T_MANIFEST)


def noise(tag: str, rnd: int, arm: str, clock) -> float:
    """A small deterministic term per request, so that no interval is of zero width."""
    h = hashlib.sha256(f"{tag}/{rnd}/{arm}/{clock}".encode()).digest()
    return (h[0] - 127.5) / 127.5 * 0.001


def block(bdir: Path, g: int, factor, edit=None, clocks_off: int = 0, connections_ok=True):
    """One block's directory as bench/w_run.py writes it, `factor(clock, arm)` multiplying the arm's rate there."""
    x = W.schedule()[g]
    order = WR.order_and_meta()[0]
    run = bdir / "run"
    run.mkdir(parents=True)
    man = WR.expected_manifest(template(), build(), order, list(x["arms"]), g)
    # the fields the check does not compare, as a manifest the runner wrote holds them: objects among them
    man = {**{k: template()[k] for k in WR.FREE if k in template()}, **man}
    man["created"] = CREATED
    records = {}
    for i, arm in enumerate(x["arms"]):
        r = json.loads(t_record(arm))
        r["block"] = g
        for j, row in enumerate(r["rows"]):
            k = factor(x["clock"], arm) * math.exp(noise(row["tag"], x["round"], arm, x["clock"]))
            ms = row["predicted_ms"] / k
            row["predicted_ms"] = ms
            row["timings"]["predicted_ms"] = ms
            row["stream"]["closing"]["timings"]["predicted_ms"] = ms
            row["stream"]["steps"][-1][1] = ms
            row["t_start"] = 1000.0 * i + j
        records[arm] = r
    if edit:
        edit(man, records)
    (run / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    for arm, r in records.items():
        (run / f"{arm}__rep0.json").write_text(json.dumps(r), encoding="utf-8")
    write_block_files(bdir, g, clocks_off)


def write_block_files(bdir: Path, g: int, clocks_off: int = 0) -> None:
    x = W.schedule()[g]
    card = {"graphics_clock_offset": 0, "memory_clock_offset": 0, "power_limit_w": T.POWER_LIMIT_W,
            "enforced_power_limit_w": T.POWER_LIMIT_W, "default_limit_w": T.POWER_LIMIT_W,
            "card": "NVIDIA GeForce RTX 3090", "driver": W.DRIVER}
    env = [f"git: {COMMIT} 0 modified tracked files", f"kernel: {W.KERNEL}",
           "kernel log: read by journalctl -k before the run",
           f"build's record: {W.BUILD_RECORD} sha256 {W.BUILD_RECORD_SHA}; 15 files, 0 differences",
           "card: " + json.dumps(card), f"pilot: 0  run: w1  seed: {W.SEED}",
           f"positive control: pass wload_20270101_000000 pilot commit {COMMIT} run commit {COMMIT}",
           "other processes' cores, median of the pilot's windows: 0.100"]
    env += [f"model file {path}: sha256 {sha}" for _, path, sha, _ in s_plan.files()]
    (bdir / "env.txt").write_text("\n".join(env) + "\n", encoding="utf-8")
    (bdir / "gpu_state_after.txt").write_text(json.dumps(card) + "\n", encoding="utf-8")
    (bdir / "kernel.log").write_text(t_klog.NONE, encoding="utf-8")
    (bdir / "BLOCK_COMPLETE").write_text("2027-01-02T00:06:40+08:00\n", encoding="utf-8")
    gpu = {"procs": [{"pid": 7, "mib": 20000, "ours": True}], "used_mib": [20500, 20500], "util": 90,
           "mem_mhz": x["clock"][1], "gr_mhz": x["clock"][0], "power_w": 200.0, "temp_c": 60, "limit_w": 350.0,
           "enforced_w": 350.0, "reasons": 0, "proc_use": {"ours": 90, "other": 0}}
    lines = []
    for i in range(200):
        g_ = dict(gpu, gr_mhz=2100) if i < clocks_off else gpu
        lines.append(json.dumps({"t": START - 2 + 2 * i, "gpu": g_, "swap_kb": 0, "busy_s": i * 0.1, "unit_usec": i * 1e5,
                                 "stop_file": False}))
    (bdir / "watch.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def session(root: Path, stamp: str, rnd: int, factor, connections: int = 0, **kw) -> Path:
    d = root / f"w1_{stamp}"
    for g, x in enumerate(W.schedule()):
        if x["round"] == rnd:
            block(d / f"b{g:02d}", g, factor, **kw.get(f"b{g:02d}", {}))
    (d / "ACTIVITY.txt").write_text(
        f"SSH connections to the second host from the driver's start to its end: {connections}\n", encoding="utf-8")
    return d


def known_factor(clock, arm) -> float:
    """At core 1200 and memory 9501: no speculation 2 % slower against depth 2, depth 3 2 % faster; elsewhere
    nothing moves."""
    if clock == (1200, 9501):
        return {W.arm(0): 0.98, W.arm(3): 1.02}.get(arm, 1.0)
    return 1.0


class Sessions(unittest.TestCase):
    """Sessions written once for the class."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="qwen4-w-report-")
        cls.root = Path(cls.tmp.name)
        cls.dirs = [session(cls.root, f"2027010{r}_000000", r, known_factor) for r in range(1, 5)]
        order, meta = WR.order_and_meta()
        cls.order = order
        cls.loaded = [WR.load_session(d, template(), build(), order, meta) for d in cls.dirs]
        cls.chosen = WR.chosen_sessions(cls.loaded)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_block_passes(self):
        for s in self.loaded:
            for b in s["blocks"]:
                with self.subTest(block=b["g"]):
                    self.assertEqual((b["problems"], b["missing"], len(b["not_counted"])), ([], [], 0))
                    self.assertEqual(len(b["rows"]), 7 * 40)
        self.assertEqual(sorted(self.chosen), [1, 2, 3, 4])

    def test_the_known_factors_are_the_verdicts(self):
        tab = WR.table(self.chosen)
        self.assertEqual(len(tab), 4 * 4 * 7 * 40)
        kn = WR.known_negative(WR.answered(self.chosen), self.order)
        self.assertEqual((kn["holds"], kn["differing"], kn["judged"], kn["complete"]), (True, [], 7 * 40, True))
        est = {(e["clock"], e["think"], e["depth"]): e for e in WR.estimates(tab, self.order, kn["holds"], 4)}
        self.assertEqual(len(est), 15)
        low = (1200, 9501)
        for key, verdict, change in (((low, True, 0), "changed, lower", 0.98), ((low, True, 3), "changed, higher", 1.02),
                                     ((low, True, 1), "not clearly changed", 1.0),
                                     ((low, True, 4), "not clearly changed", 1.0),
                                     (((1695, 5001), True, 3), "not clearly changed", 1.0),
                                     (((1200, 5001), False, 3), "not clearly changed", 1.0)):
            with self.subTest(key=key):
                self.assertEqual(est[key]["verdict"], verdict)
                self.assertAlmostEqual(math.exp(est[key]["m"]), change, delta=0.001)
        held = [h for _, h in WR.predictions_held(list(est.values()), kn)]
        self.assertEqual(held, [True, False, True, True])      # depth 4 and off depth 3 did not move here

    def test_the_report_reads_the_four_sessions(self):
        text = "\n".join(WR.lines(self.loaded, self.chosen, self.order))
        self.assertIn("Rounds read: 4 of 4. Counted requests: 4480.", text)
        self.assertIn("| g1200m9501 | on | 0 | -2.0", text)
        self.assertIn("Depth with the highest rate, thinking on (a point estimate that no test stands behind):", text)
        self.assertIn("## Each depth against depth 2 at each pair", text)
        self.assertIn("| g1200m9501 | on | 0 | 0.", text.split("## Each depth against depth 2 at each pair")[1])
        self.assertNotIn("No comparison is judged until", text)

    def test_a_block_read_from_its_record(self):
        got = WR.retries(self.dirs[0] / "b00")
        self.assertEqual(got, [])

    def test_no_comparison_is_judged_until_all_four_rounds_are_read(self):
        chosen = {r: s for r, s in self.chosen.items() if r != 4}
        kn = WR.known_negative(WR.answered(chosen), self.order)
        self.assertIs(kn["complete"], False)
        est = WR.estimates(WR.table(chosen), self.order, kn["holds"], len(chosen))
        self.assertEqual({e["verdict"] for e in est}, {"not judged"})
        self.assertEqual([h for _, h in WR.predictions_held(est, kn)], [None, None, None, None])
        self.assertIn("No comparison is judged until all 4 rounds are read.",
                      "\n".join(WR.lines(self.loaded[:3], chosen, self.order)))

    def test_every_session_there_is_must_be_given(self):
        with self.assertRaises(SystemExit) as e:
            WR.reading(self.dirs[:3])
        self.assertIn(f"also holds {self.dirs[3].name}: the report is given every session", str(e.exception))

    def test_a_blocks_harness_identity_can_be_compared(self):
        """The runner writes harness_tree_sha as an object, and the report compares the blocks' in a set."""
        self.assertIsInstance(template()["harness_tree_sha"], dict)
        for b in self.loaded[0]["blocks"]:
            self.assertIsInstance(b["harness"][1], str)
            self.assertIn(template()["harness_tree_sha"]["sha"], b["harness"][1])


class Refused(unittest.TestCase):
    """One session at a time, each with one thing wrong."""

    def load(self, **kw):
        tmp = tempfile.TemporaryDirectory(prefix="qwen4-w-report-")
        self.addCleanup(tmp.cleanup)
        d = session(Path(tmp.name), "20270101_000000", 1, lambda c, a: 1.0, **kw)
        order, meta = WR.order_and_meta()
        return d, WR.load_session(d, template(), build(), order, meta)

    def first_block(self):
        return next(g for g, x in enumerate(W.schedule()) if x["round"] == 1)

    def one_block(self, change, **kw):
        """The first block of a fresh session after `change(bdir)`, as the report reads it."""
        d, _ = self.load(**kw)
        bdir = d / f"b{self.first_block():02d}"
        change(bdir)
        order, meta = WR.order_and_meta()
        return WR.load_block(bdir, template(), build(), order, meta, 0.1)

    def test_a_model_file_that_changed_while_it_ran(self):
        def changed(bdir):
            (bdir / "run" / "RUN_FAILED.json").write_text(json.dumps({"problems": ["a model file changed: x"]}),
                                                          encoding="utf-8")
        self.assertIn("run: a model file changed: x", self.one_block(changed)["problems"])

    def test_a_model_file_that_changed_while_a_retry_ran(self):
        g = self.first_block()
        arm = W.schedule()[g]["arms"][0]

        def edit(man, records):
            records[arm]["crashed"] = [{"class": "O", "phase": "x"}]
        d, _ = self.load(**{f"b{g:02d}": {"edit": edit}})
        bdir = d / f"b{g:02d}"
        order, meta = WR.order_and_meta()
        rd = bdir / f"retry1_{arm}"
        rd.mkdir()
        man = WR.expected_manifest(template(), build(), order, [arm], g)
        (rd / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
        r = json.loads(t_record(arm))
        r["block"] = g
        (rd / f"{arm}__rep0.json").write_text(json.dumps(r), encoding="utf-8")
        (rd / "RUN_FAILED.json").write_text(json.dumps({"problems": ["a model file changed: y"]}), encoding="utf-8")
        got = WR.load_block(bdir, template(), build(), order, meta, 0.1)
        self.assertIn(f"retry1_{arm}: a model file changed: y", got["problems"])

    def test_a_session_short_of_blocks_says_so_and_names_no_other(self):
        d, _ = self.load()
        shutil.rmtree(d / f"b{max(g for g, x in enumerate(W.schedule()) if x['round'] == 1):02d}")
        order, meta = WR.order_and_meta()
        s = WR.load_session(d, template(), build(), order, meta)
        text = "\n".join(WR.lines([s], WR.chosen_sessions([s]), order))
        self.assertIn(f"| {d.name} | 1 | no | 3 of its 4 blocks |", text)

    def test_blocks_of_other_harness_trees_are_named(self):
        g = self.first_block()
        tree = dict(template()["harness_tree_sha"], sha="d" * 40)
        for field, value in (("runner_sha256", "d" * 64), ("harness_tree_sha", tree)):
            with self.subTest(field=field):
                def edit(man, records):
                    man[field] = value
                _, s = self.load(**{f"b{g:02d}": {"edit": edit}})
                order, _ = WR.order_and_meta()
                text = "\n".join(WR.lines([s], {1: s}, order))
                self.assertIn("The blocks read ran 2 different harness trees", text)

    def test_a_stops_reason_stays_in_its_row(self):
        g = self.first_block()
        d, _ = self.load()
        (d / f"b{g:02d}" / "STOPPED.txt").write_text("2027-01-02T00:00:00+08:00 OSError: a | b\nsecond line\n",
                                                     encoding="utf-8")
        order, meta = WR.order_and_meta()
        s = WR.load_session(d, template(), build(), order, meta)
        row = next(x for x in WR.lines([s], WR.chosen_sessions([s]), order) if x.startswith(f"| {d.name} |"))
        self.assertNotIn("\n", row)
        self.assertIn("OSError: a \\| b second line", row)
        self.assertEqual(row.replace("\\|", "").count("|"), 5)

    def test_an_arm_run_not_counted_is_named_with_its_session(self):
        g = self.first_block()
        arm = W.schedule()[g]["arms"][2]

        def edit(man, records):
            records[arm]["crashed"] = [{"class": "O", "phase": "x"}]
        d, s = self.load(**{f"b{g:02d}": {"edit": edit}})
        order, _ = WR.order_and_meta()
        out = WR.lines([s], WR.chosen_sessions([s]), order)
        self.assertTrue(any(x.startswith(f"- {d.name} b{g:02d} run {arm}: not counted, ") for x in out),
                        [x for x in out if x.startswith("- ")])

    def test_a_record_without_its_list_of_crashes_is_not_counted(self):
        arm = W.schedule()[self.first_block()]["arms"][0]

        def edit(man, records):
            records[arm]["crashed"] = None
        got = self.one_block(lambda bdir: None, **{f"b{self.first_block():02d}": {"edit": edit}})
        self.assertEqual(got["missing"], [arm])
        self.assertTrue(any("its crashes are not a list" in x for x in got["notes"]), got["notes"])

    def test_the_watchers_samples_cover_the_block_and_show_a_servers_use(self):
        def cut(bdir):
            lines = (bdir / "watch.jsonl").read_text(encoding="utf-8").splitlines()
            (bdir / "watch.jsonl").write_text("\n".join(lines[:150]) + "\n", encoding="utf-8")

        def garbled(bdir):
            with open(bdir / "watch.jsonl", "a", encoding="utf-8") as f:
                f.write("{half\n")

        def late(bdir):
            lines = (bdir / "watch.jsonl").read_text(encoding="utf-8").splitlines()
            (bdir / "watch.jsonl").write_text("\n".join(lines[5:]) + "\n", encoding="utf-8")

        def unused(bdir):
            lines = (bdir / "watch.jsonl").read_text(encoding="utf-8").splitlines()
            out = [json.dumps(dict(s, gpu=dict(s["gpu"], proc_use={"ours": 0, "other": 0})))
                   for s in map(json.loads, lines)]
            (bdir / "watch.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")

        for change, want in ((cut, "does not cover the block"), (late, "does not cover the block"),
                             (garbled, "1 lines of watch.jsonl are not samples"),
                             (unused, "per-process reading")):
            with self.subTest(want=want):
                got = self.one_block(change)
                self.assertTrue(any(want in x for x in got["problems"]), got["problems"])

    def test_the_load_pilot_the_block_names(self):
        def drop(prefix):
            def change(bdir):
                lines = (bdir / "env.txt").read_text(encoding="utf-8").splitlines()
                (bdir / "env.txt").write_text("".join(x + "\n" for x in lines if not x.startswith(prefix)),
                                              encoding="utf-8")
            return change

        for prefix, want in (("positive control:", "names no load pilot that passed"),
                             ("pilot: 0", "does not record a block of this run"),
                             ("model file ", "hashed to its registered sha256")):
            with self.subTest(prefix=prefix):
                got = self.one_block(drop(prefix))
                self.assertTrue(any(want in x for x in got["problems"]), got["problems"])
        for verdict, want in ((dict(PASSED, verdict="fail", reasons=["a hang"]), "does not pass its control: a hang"),
                              (dict(PASSED, commit="b" * 40), "not the commit env.txt gives"),
                              (dict(PASSED, cpu_median_cores=0.2), "CPU median is not the load pilot's")):
            with self.subTest(want=want), mock.patch.object(w_control, "control", lambda p, v=verdict: v):
                got = self.one_block(lambda bdir: None)
                self.assertTrue(any(want in x for x in got["problems"]), got["problems"])
        def other_commit(bdir):
            env = (bdir / "env.txt").read_text(encoding="utf-8")
            (bdir / "env.txt").write_text(env.replace(f"git: {COMMIT}", "git: " + "c" * 40), encoding="utf-8")
        self.assertIn("env.txt's control line names another run commit than its git line",
                      self.one_block(other_commit)["problems"])
        with mock.patch.object(WR.G, "pilot_commit_problems", lambda *a: ["the trees differ"]):
            self.assertIn("env.txt's control: the trees differ", self.one_block(lambda bdir: None)["problems"])
        with mock.patch.object(w_control, "history", lambda root: ["two pilots failed"]):
            self.assertIn("two pilots failed", self.one_block(lambda bdir: None)["problems"])

    def test_the_drivers_gate_is_the_reports_checks_before_the_mark(self):
        d, _ = self.load()
        bdir = d / f"b{self.first_block():02d}"
        (bdir / "BLOCK_COMPLETE").unlink()
        self.assertEqual(WR.block_gate(bdir, 0.1, END), [])
        arm = W.schedule()[self.first_block()]["arms"][1]
        (bdir / "run" / f"{arm}__rep0.json").unlink()
        self.assertIn(f"no counted {arm}", WR.block_gate(bdir, 0.1, END))

    def test_a_connection_in_the_session(self):
        _, s = self.load(connections=1)
        self.assertFalse(s["valid"])
        self.assertIn("1 SSH connections", s["breach"][0])

    def test_no_activity_file_prints_nothing(self):
        d, _ = self.load()
        (d / "ACTIVITY.txt").unlink()
        order, meta = WR.order_and_meta()
        with self.assertRaises(SystemExit):
            WR.load_session(d, template(), build(), order, meta)

    def test_other_clocks_over_one_percent_of_the_load(self):
        g = self.first_block()
        for off, ok in ((2, True), (3, False)):
            with self.subTest(off=off):
                _, s = self.load(**{f"b{g:02d}": {"clocks_off": off}})
                b = next(b for b in s["blocks"] if b["g"] == g)
                self.assertEqual(s["valid"], ok, b["problems"])

    def test_what_a_block_must_record(self):
        g = self.first_block()
        d, s = self.load()
        bdir = d / f"b{g:02d}"
        order, meta = WR.order_and_meta()
        for name, text, want in (
                ("STOPPED.txt", "stopped by the stop file", "STOPPED.txt"),
                ("kernel.log", "2027-01-02T01:00:00+0800 <host> kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=1, "
                               "name=<name>\n", "Xid in the kernel log"),
                ("kernel.log", "KERNEL LOG UNAVAILABLE", "no readable kernel log"),
                ("kernel.log", "Failed to add match: Permission denied\n", "no readable kernel log"),
                ("gpu_state_after.txt", "{}", "the card at offsets 0 and 350 W"),
                ("env.txt", "git: " + "a" * 40 + " 2 modified tracked files\n", "env.txt")):
            with self.subTest(name=name, want=want):
                f = bdir / name
                before = f.read_text(encoding="utf-8") if f.exists() else None
                f.write_text(text, encoding="utf-8")
                got = WR.load_block(bdir, template(), build(), order, meta, None)
                self.assertTrue(any(want in p for p in got["problems"]), got["problems"])
                if before is None:
                    f.unlink()
                else:
                    f.write_text(before, encoding="utf-8")
        (bdir / "BLOCK_COMPLETE").unlink()
        got = WR.load_block(bdir, template(), build(), order, meta, None)
        self.assertIn("no BLOCK_COMPLETE", got["problems"])

    def test_phase_ts_kernel_and_driver_do_not_count(self):
        g = self.first_block()
        d, s = self.load()
        bdir = d / f"b{g:02d}"
        order, meta = WR.order_and_meta()
        for name, old, new, want in (
                ("env.txt", f"kernel: {W.KERNEL}", f"kernel: {T.KERNEL}", "the registered kernel"),
                ("env.txt", W.DRIVER, T.DRIVER, "on the registered driver before the block"),
                ("gpu_state_after.txt", W.DRIVER, T.DRIVER, "on the registered driver after the block")):
            with self.subTest(want=want):
                f = bdir / name
                before = f.read_text(encoding="utf-8")
                self.assertIn(old, before)
                f.write_text(before.replace(old, new), encoding="utf-8")
                got = WR.load_block(bdir, template(), build(), order, meta, None)
                self.assertTrue(any(want in p for p in got["problems"]), got["problems"])
                f.write_text(before, encoding="utf-8")

    def test_a_manifest_field_other_than_registered(self):
        g = self.first_block()

        def edit(man, records):
            man["temperature"] = 0.1
        _, s = self.load(**{f"b{g:02d}": {"edit": edit}})
        self.assertFalse(s["valid"])
        self.assertTrue(any("temperature" in p for b in s["blocks"] for p in b["problems"]))

    def test_an_arm_run_of_another_block_is_not_counted(self):
        g = self.first_block()
        arm = W.schedule()[g]["arms"][0]

        def edit(man, records):
            records[arm]["block"] = g + 1
        _, s = self.load(**{f"b{g:02d}": {"edit": edit}})
        b = next(b for b in s["blocks"] if b["g"] == g)
        self.assertEqual(b["missing"], [arm])
        self.assertFalse(s["valid"])

    def test_thinking_sent_other_than_the_arms(self):
        g = self.first_block()
        arm = W.arm(2, False)

        def edit(man, records):
            records[arm]["rows"][0]["think"] = True
        _, s = self.load(**{f"b{g:02d}": {"edit": edit}})
        b = next(b for b in s["blocks"] if b["g"] == g)
        self.assertEqual([x["why"] for x in b["not_counted"]], ["sent with thinking True"])

    def test_reasoning_with_thinking_off_is_not_counted(self):
        g = self.first_block()
        arm = W.arm(3, False)

        def edit(man, records):
            records[arm]["rows"][0]["reasoning_content"] = "so"
        _, s = self.load(**{f"b{g:02d}": {"edit": edit}})
        b = next(b for b in s["blocks"] if b["g"] == g)
        self.assertEqual(len(b["not_counted"]), 1)

    def test_a_crashed_arm_run_is_run_again_and_then_given_up(self):
        g = self.first_block()
        arm = W.schedule()[g]["arms"][2]

        def edit(man, records):
            records[arm]["crashed"] = [{"class": "O", "phase": "x"}]
        d, _ = self.load(**{f"b{g:02d}": {"edit": edit}})
        bdir = d / f"b{g:02d}"
        self.assertEqual(WR.retries(bdir), [arm])
        order, _ = WR.order_and_meta()
        for n in (1, 2):
            rd = bdir / f"retry{n}_{arm}"
            rd.mkdir()
            man = WR.expected_manifest(template(), build(), order, [arm], g)
            (rd / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
            r = json.loads(t_record(arm))
            r.update(block=g, crashed=[{"class": "O", "phase": "x"}])
            (rd / f"{arm}__rep0.json").write_text(json.dumps(r), encoding="utf-8")
            self.assertEqual(WR.retries(bdir), [arm] if n < W.RETRIES else [])

    def test_the_first_session_of_a_round_that_passes_is_read(self):
        a = {"name": "w1_20270101_000000", "round": 1, "valid": False}
        b = {"name": "w1_20270103_000000", "round": 1, "valid": True}
        c = {"name": "w1_20270102_000000", "round": 1, "valid": True}
        self.assertIs(WR.chosen_sessions([b, a, c])[1], c)


class TheKnownNegative(unittest.TestCase):
    def test_more_than_one_percent_differing_judges_nothing(self):
        order = [f"t{i}" for i in range(40)]
        row = {"predicted_n": 40, "predicted_ms": 1000.0, "content": "a", "reasoning_content": ""}
        tab = {(c, a, t, r): dict(row) for c in W.CLOCKS for a in W.ARMS for t in order for r in (1, 2, 3, 4)}
        self.assertTrue(WR.known_negative(tab, order)["holds"])
        for t in order[:3]:
            tab[(W.REF, W.arm(0), t, 1)] = dict(row, content="b")
        kn = WR.known_negative(tab, order)
        self.assertEqual((len(kn["differing"]), kn["holds"]), (3, False))
        est = WR.estimates(tab, order, kn["holds"], 4)
        self.assertEqual({e["verdict"] for e in est}, {"not judged"})
        self.assertEqual([h for _, h in WR.predictions_held(est, kn)], [None, None, None, False])

    def test_a_prompt_needs_twelve_responses(self):
        order = ["t0"]
        row = {"content": "a"}
        tab = {(c, W.arm(0), "t0", r): row for c in W.CLOCKS for r in (1, 2, 3)}
        self.assertEqual(WR.known_negative(tab, order)["judged"], 1)
        tab.popitem()
        got = WR.known_negative(tab, order)
        self.assertEqual((got["judged"], got["complete"], got["any_differ"]), (0, False, []))
        tab[(W.REF, W.arm(0), "t0", 1)] = {"content": "b"}
        self.assertEqual(WR.known_negative(tab, order)["any_differ"], [(W.arm(0), "t0")])

    def test_a_response_too_short_to_count_is_still_compared(self):
        """A response that diverged and stopped early is left out of the rates, and seen by the known negative."""
        tmp = tempfile.TemporaryDirectory(prefix="qwen4-w-report-")
        self.addCleanup(tmp.cleanup)
        g = next(g for g, x in enumerate(W.schedule()) if x["round"] == 1)
        arm = W.schedule()[g]["arms"][0]

        def edit(man, records):
            row = records[arm]["rows"][0]
            row.update(content="other", reasoning_content="", predicted_n=20, completion_tokens=20)
            row["timings"]["predicted_n"] = 20
        d = session(Path(tmp.name), "20270101_000000", 1, lambda c, a: 1.0, **{f"b{g:02d}": {"edit": edit}})
        order, meta = WR.order_and_meta()
        s = WR.load_session(d, template(), build(), order, meta)
        block_ = next(b for b in s["blocks"] if b["g"] == g)
        short = [x for x in block_["not_counted"] if x["arm"] == arm]
        self.assertEqual(len(short), 1, (block_["not_counted"], block_["notes"]))
        self.assertIn((arm, short[0]["tag"]), WR.known_negative(WR.answered({1: s}), order)["any_differ"])


class TheRates(unittest.TestCase):
    def test_every_arm_of_a_pair_is_averaged_over_the_same_prompts(self):
        def row(ms):
            return {"predicted_n": 100, "predicted_ms": ms}
        order = ["a", "b"]
        tab = {(W.REF, arm, "a", 1): row(1000.0) for arm in W.ARMS}
        tab.update({(W.REF, arm, "b", 1): row(100.0) for arm in W.ARMS if arm != W.arm(3)})
        got = WR.rates(tab, order)
        for arm in W.ARMS:
            self.assertEqual(got[(W.REF, arm)][1], 1)
            self.assertAlmostEqual(got[(W.REF, arm)][0], 100.0)


class TheValues(unittest.TestCase):
    def test_the_change_of_a_ratio_against_the_reference(self):
        def row(ms):
            return {"predicted_n": 100, "predicted_ms": ms}
        order = ["t"]
        clock = (1200, 9501)
        tab = {(clock, W.arm(3), "t", 1): row(400.0), (clock, W.arm(2), "t", 1): row(500.0),
               (W.REF, W.arm(3), "t", 1): row(300.0), (W.REF, W.arm(2), "t", 1): row(330.0),
               (clock, W.arm(3), "t", 2): row(400.0)}
        got = WR.values(tab, clock, True, 3, order)
        self.assertEqual(list(got), [("t", 1)])
        self.assertAlmostEqual(got[("t", 1)], math.log(500 / 400) - math.log(330 / 300))


if __name__ == "__main__":
    unittest.main()
