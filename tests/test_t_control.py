"""bench/t_control.py on a load pilot the runner wrote (bench/T_HARNESS.md): each check both ways, which failures are
final or use the one further pilot, the pilots' history, and t_run.pilot_passed. The runner runs on
tests/fake_g_server.py as tests.test_phase_t's does; the pilot reads Phase H's prompts.
"""
from __future__ import annotations

import contextlib
import json
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_t as TT

ROOT = Path(__file__).resolve().parents[1]
TG = TT.TG
TP = TT.TP
sys.path.insert(0, str(ROOT / "bench"))
import t_control as TC  # noqa: E402

T = TC.T
ARMS = list(T.ARMS)
NAME = "tload_20261230_000000"
SHA = "ab" * 20


def tearDownModule():
    TT.tearDownModule()


def card_line(**kw) -> str:
    """A card state as bench/t_run.py records it, the registered one unless `kw` says otherwise."""
    state = {"graphics_clock_offset": 0, "memory_clock_offset": 0, "power_limit_w": 350.0,
             "enforced_power_limit_w": 350.0, "default_limit_w": 350.0, "card": "NVIDIA GeForce RTX 3090",
             "max_graphics_mhz": 2100, "max_memory_mhz": 9751, "memory_used_mib": 500, "driver": "580.196.07"}
    state.update(kw)
    return json.dumps(state, sort_keys=True)


def samples(n: int = 200, start: float = 1.0e9, other: float = 0.1, **gpu) -> list[dict]:
    """n samples a second apart, under load, breaking no rule unless `gpu` overrides a reading."""
    out = []
    for i in range(n):
        g = {"procs": [{"pid": 7, "mib": 20000, "ours": True}], "used_mib": [20500, 20500], "util": 90,
             "mem_mhz": T.MEMORY_CLOCK_MHZ, "gr_mhz": 1900,
             "power_w": 340.0, "temp_c": 70, "limit_w": 350.0, "enforced_w": 350.0, "reasons": 0,
             "proc_use": {"ours": 90, "other": 0}}
        g.update(gpu)
        out.append({"t": start + i, "gpu": g, "swap_kb": 0, "busy_s": i * (other + 0.2), "unit_usec": i * 200000,
                    "stop_file": False})
    return out


def write_watch(d: Path, rows: list[dict]) -> None:
    (d / "watch.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")


class TPilotKit:
    """A load pilot the runner wrote into a pilot directory, with the driver's files around it, and the patches that
    make the kit's build, files, port and CPUs the registered ones in the checks."""

    def __init__(self):
        # two tokens a step, so that each depth's acceptance is over its floor (tests.test_s_control's)
        self.k = TT.TKit({"max_tokens": 1100, "p_hold": TP.PILOT_HOLD, "stream": {"pattern": [2]},
                          "cuda_total_mib": T.CUDA_TOTAL_MIB})
        self.t = self.k.t
        self.proc = self.k.run(timeout=900, BENCH_LOAD_PILOT="on", BENCH_ARMS=",".join(ARMS))
        self.dir = self.t / "results" / "pilot" / NAME
        self.dir.mkdir(parents=True)
        if not self.k.out.is_dir():
            raise AssertionError(f"the runner wrote nothing: {self.proc.stdout[-800:]} {self.proc.stderr[-800:]}")
        shutil.move(str(self.k.out), str(self.dir / "t1"))
        k = self.k
        here = {"qwen4": k.new1, "qwen4-second": k.new2}
        self.files = [(m, path, TT.TN.TM.sha_of(here[m]), here[m].stat().st_size) for m, path, _, _ in
                      TC.SC.SPL.files()]
        env = ["date: 2026-12-30T10:00:00+08:00", "host: <host>, Phase T's second host", f"kernel: {T.KERNEL}",
               f"card: {card_line()}", "kernel log: read by journalctl -k before the run",
               f"git: {SHA} 0 modified tracked files",
               f"build's record: {T.BUILD_RECORD} sha256 {k.trec_sha}; 29 files, 0 differences"]
        env += [f"model file {path}: sha256 {sha}" for _, path, sha, _ in self.files]
        env += [f"pilot: load-t1  run: t1  seed: {T.SEED}"]
        (self.dir / "env.txt").write_text("\n".join(env) + "\n", encoding="utf-8")
        (self.dir / "gpu_state_after.txt").write_text(card_line() + "\n", encoding="utf-8")
        (self.dir / "RUN_COMPLETE").write_text("2026-12-30T10:10:00+08:00\n", encoding="utf-8")
        write_watch(self.dir, samples())
        for arm in ARMS:
            f = self.dir / "t1" / f"{arm}__rep0.json"
            if f.exists():
                r = json.loads(f.read_text(encoding="utf-8"))
                r["load_pilot"]["peak_mib"] = 23000
                f.write_text(json.dumps(r), encoding="utf-8")
        self.man = json.loads((self.dir / "t1" / "manifest.json").read_text(encoding="utf-8"))

    def copy(self, root: Path | None = None, name: str = NAME) -> Path:
        d = (root or TG.scratch() / "results" / "pilot") / name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def record(self, arm: str, d: Path) -> dict:
        return json.loads((d / "t1" / f"{arm}__rep0.json").read_text(encoding="utf-8"))

    def edit(self, d: Path, arm: str, fn) -> None:
        r = self.record(arm, d)
        fn(r)
        (d / "t1" / f"{arm}__rep0.json").write_text(json.dumps(r), encoding="utf-8")

    @contextlib.contextmanager
    def patched(self):
        k = self.k
        build = TC.NB.read_record(k.trec_sha, k.repo, rel=T.BUILD_RECORD)
        with mock.patch.object(TC.SC.SPL, "files", lambda: self.files), \
                mock.patch.object(TC.SC.D, "PORT", self.man["port"]), \
                mock.patch.object(TC, "build", lambda: (build, None)), \
                mock.patch.object(T, "BUILD_RECORD_SHA", k.trec_sha), \
                mock.patch.object(T, "SERVER_CPUS", TT.CPUS), \
                mock.patch.object(TC, "CLIENT_CPUS", self.man["client_cpus"]), \
                mock.patch.object(TC.SC, "XID_WAIT_S", self.man["xid_wait_s"]):
            yield

    def control(self, d: Path | None = None) -> dict:
        with self.patched():
            return TC.control(d or self.dir)

    def history(self, root: Path) -> list[str]:
        with self.patched():
            return TC.history(root)


_CACHE = TG.Cached(lambda: TPilotKit())


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kit = _CACHE.kit()

    def verdict(self, edit) -> dict:
        d = self.kit.copy()
        edit(d)
        return self.kit.control(d)

    def fails(self, edit, *texts: str) -> dict:
        v = self.verdict(edit)
        self.assertEqual(v["verdict"], "fail")
        for text in texts:
            self.assertTrue(any(text in x for x in v["reasons"]), (text, v["reasons"][:6]))
        return v


class TheCleanPilot(Pilot):
    def test_it_passes(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stdout[-1500:] + self.kit.proc.stderr[-1500:])
        v = self.kit.control()
        self.assertEqual((v["verdict"], v["reasons"], v["final"], v["spends"]), ("pass", [], [], []))
        self.assertEqual((v["commit"], v["modified"]), (SHA, 0))
        self.assertAlmostEqual(v["cpu_median_cores"], 0.1, places=6)
        self.assertEqual(sorted(v["counts"]), sorted(ARMS))


class TheDriversRecords(Pilot):
    def test_env_txt(self):
        def without(line: str):
            def edit(d: Path) -> None:
                env = (d / "env.txt").read_text(encoding="utf-8")
                kept = [x for x in env.splitlines() if not x.startswith(line)]
                self.assertLess(len(kept), len(env.splitlines()), line)
                (d / "env.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
            return edit
        for line, text in (("pilot:", "does not record a Phase T load pilot"),
                           ("kernel:", "the registered kernel"),
                           ("git:", "no tracked file modified"),
                           ("build's record:", "every file of the build"),
                           ("kernel log:", "the kernel log was read"),
                           ("card:", "before the pilot")):
            with self.subTest(line=line):
                self.fails(without(line), text)
        with self.subTest("a model file"):
            self.fails(without(f"model file {self.kit.files[1][1]}"), "hashed to its registered sha256")

    def test_the_card_at_the_start_and_end(self):
        def start(d: Path) -> None:
            env = (d / "env.txt").read_text(encoding="utf-8").replace(card_line(), card_line(memory_clock_offset=800))
            (d / "env.txt").write_text(env, encoding="utf-8")
        self.fails(start, "before the pilot")
        self.fails(lambda d: (d / "gpu_state_after.txt").write_text(card_line(power_limit_w=420.0), encoding="utf-8"),
                   "at the end of the pilot")

    def test_the_markers(self):
        for name, text in (("STOPPED.txt", "the pilot was stopped"), ("INTERFERENCE.json", "an interference")):
            with self.subTest(name=name):
                self.fails(lambda d, n=name: (d / n).write_text("x\n", encoding="utf-8"), text)
        with self.subTest("RUN_COMPLETE"):
            self.fails(lambda d: (d / "RUN_COMPLETE").unlink(), "did not write RUN_COMPLETE")

    def test_the_manifest(self):
        for key, value in (("t_run", None), ("kernel_log_cmd", "sudo -n journalctl -k"), ("client_cpus", [8, 9, 10]),
                           ("s_sub_blocks", []), ("host", "somewhere")):
            def edit(d: Path, key=key, value=value) -> None:
                man = json.loads((d / "t1" / "manifest.json").read_text(encoding="utf-8"))
                man[key] = value
                (d / "t1" / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
            with self.subTest(key=key):
                self.fails(edit, "is not the registered pilot", key)


class TheServers(Pilot):
    def test_a_stopped_servers_memory_may_move_with_the_desktop(self):
        td = self.kit.record(ARMS[0], self.kit.dir)["servers"][0]["teardown"]
        self.assertEqual(td["ceiling_mib"] - (td["mib_before"] or 0), T.TEARDOWN_HEADROOM_MIB)

    def test_each_server_is_pinned_to_this_hosts_cpus(self):
        def argv(d: Path) -> None:
            self.kit.edit(d, ARMS[1], lambda r: r["servers"][0]["argv"].__setitem__(2, "0-7"))
        self.fails(argv, "does not pin it to CPUs")

        def cpus(d: Path) -> None:
            self.kit.edit(d, ARMS[1], lambda r: r["servers"][0].__setitem__("cpus_allowed", "0-7"))
        self.fails(cpus, "it ran on CPUs")


class TheFailures(Pilot):
    def test_a_crash_or_a_hang_is_final(self):
        for name, fn in (("crash", lambda r: r.__setitem__("crashed", [{"class": "X", "phase": "measure"}])),
                         ("hang", lambda r: r.__setitem__("hang", {"tag": "a"}))):
            with self.subTest(name):
                v = self.fails(lambda d, f=fn: self.kit.edit(d, ARMS[0], f), name)
                self.assertTrue(v["final"])

    def test_an_acceptance_floor_or_the_memory_margin_uses_the_one_further_pilot(self):
        def peak(d: Path) -> None:
            self.kit.edit(d, ARMS[0], lambda r: r["load_pilot"].__setitem__("peak_mib", T.CUDA_TOTAL_MIB - 100))
        v = self.fails(peak, "MiB under")
        self.assertEqual((v["final"], len(v["spends"])), ([], 1))

        def floor(d: Path) -> None:
            def fn(r: dict) -> None:
                for x in r["rows"]:
                    x["draft_n_accepted"] = 0
            self.kit.edit(d, ARMS[1], fn)
        v = self.fails(floor, "below the floor")
        self.assertEqual((v["final"], len(v["spends"])), ([], 1))


class TheWatchsRules(Pilot):
    def test_a_broken_rule_fails_the_pilot_and_no_window_gives_no_median(self):
        def clock(d: Path) -> None:
            write_watch(d, samples(mem_mhz=9751))
        self.fails(clock, "the memory clock was not")

        def short(d: Path) -> None:
            write_watch(d, samples(n=30))
        v = self.fails(short, "there is no baseline of other processes")
        self.assertIsNone(v["cpu_median_cores"])

        def busy(d: Path) -> None:
            write_watch(d, samples(other=0.6))
        v = self.fails(busy, "other processes' median over the pilot is 0.60 cores, more than 0.5")
        self.assertEqual(v["final"], [])

        def unseen(d: Path) -> None:
            write_watch(d, samples(proc_use={"ours": 0, "other": 0}))
        self.fails(unseen, "no sample in which NVML's per-process reading gives a run server")

        def idle(d: Path) -> None:
            write_watch(d, samples(util=0))
        self.fails(idle, "no sample under load")
        self.fails(lambda d: (d / "watch.jsonl").unlink(), "no watch.jsonl")


class TheHistory(Pilot):
    """Phase S's rules over the pilots under results/pilot."""

    def pilots(self, *edits) -> Path:
        root = TG.scratch() / "results" / "pilot"
        for i, edit in enumerate(edits):
            d = self.kit.copy(root, f"tload_20261230_00000{i}")
            if edit:
                edit(d)
        return root

    def spend(self, d: Path) -> None:
        self.kit.edit(d, ARMS[0], lambda r: r["load_pilot"].__setitem__("peak_mib", T.CUDA_TOTAL_MIB))

    def fault(self, d: Path, kind: str = "fault") -> None:
        (d / "STOPPED.txt").write_text("x\n", encoding="utf-8")
        (d / "CAUSE.txt").write_text(f"date: 2026-12-30\nkind: {kind}\ncause: x\n", encoding="utf-8")

    def test_a_pass_and_one_further_failure_leave_room(self):
        self.assertEqual(self.kit.history(self.pilots(None)), [])

        def noted(d: Path) -> None:
            self.spend(d)
            (d / "CAUSE.txt").write_text("date: 2026-12-30\nkind: fault\ncause: x\n", encoding="utf-8")
        self.assertEqual(self.kit.history(self.pilots(noted)), [])
        self.assertEqual(self.kit.history(self.pilots(self.fault, self.fault)), [])

    def test_two_that_use_the_further_pilot_leave_no_room(self):
        def noted(d: Path) -> None:
            self.spend(d)
            (d / "CAUSE.txt").write_text("date: 2026-12-30\nkind: fault\ncause: x\n", encoding="utf-8")
        got = self.kit.history(self.pilots(noted, lambda d: self.fault(d, "other")))
        self.assertEqual(len(got), 1)
        self.assertIn("the one further pilot is used", got[0])

    def test_a_failure_without_its_note_or_a_final_one(self):
        got = self.kit.history(self.pilots(self.spend))
        self.assertIn("has no dated note", got[0])

        def crash(d: Path) -> None:
            self.kit.edit(d, ARMS[0], lambda r: r.__setitem__("crashed", [{"class": "X", "phase": "measure"}]))
        got = self.kit.history(self.pilots(crash))
        self.assertIn("this phase does not run as registered", got[0])


class TheDriversGate(Pilot):
    """bench/t_run.py lets the run go from a passing pilot alone."""

    def passed(self, d: Path, why=(), history=None) -> tuple[list[str], float]:
        import t_run
        lines: list[str] = []
        held = (lambda: list(history)) if history is not None else (lambda: TC.history(d.parent))
        with self.kit.patched(), mock.patch.object(t_run.G, "pilot_commit_problems", lambda *a: list(why)), \
                mock.patch.object(t_run, "pilot_history", held):
            median = t_run.pilot_passed(d, "cd" * 20, lines.append)
        return lines, median

    def test_a_passing_pilot_gives_its_median(self):
        lines, median = self.passed(self.kit.copy())
        self.assertAlmostEqual(median, 0.1, places=6)
        self.assertIn(f"positive control: pass {NAME} pilot commit {SHA} run commit {'cd' * 20}", lines)

    def test_a_failing_pilot_or_a_commit_apart_stops_the_run(self):
        import t_run
        d = self.kit.copy()
        (d / "STOPPED.txt").write_text("x\n", encoding="utf-8")
        with self.assertRaisesRegex(t_run.Stop, "control does not pass"):
            self.passed(d)
        with self.assertRaisesRegex(t_run.Stop, "does not let this run go"):
            self.passed(self.kit.copy(), why=["differs in bench/x.py"])
        with self.assertRaisesRegex(t_run.Stop, "the one further pilot is used"):
            self.passed(self.kit.copy(), history=["the one further pilot is used"])


if __name__ == "__main__":
    unittest.main()
