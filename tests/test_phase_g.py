"""Phase G's harness (bench/G_HARNESS.md). Stage 1: bench/retest_runner.py under
BENCH_PROMPTS=longctx and BENCH_RESUME=on, bench/d_argv_check.py --g1-ctx, and
bench/run_d.sh with D_RUN=g1 and D_PILOT=load-g1. Stage 2: bench/g_control.py on
load pilots the runner wrote against the fake server, analysis/g_report.py and
analysis/g_more.py on run directories written here.

No GPU and no llama-server: tests/fake_g_server.py stands in for the server,
and stub binaries for sudo, nvidia-smi and nvidia-settings shadow the real ones
on PATH (each kit checks that they do before it runs anything). The prompts are
synthetic files beside a manifest written for the test, never the built ones.
Every fake server a test started is stopped when the test ends.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import statistics as st
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.descent import Adopted

ROOT = Path(__file__).resolve().parents[1]
PY = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
_SCRATCH: list[str] = []

GATE = "bash bench/gpu_state.sh --expect-zeroed 2130,9751"
EXTRA = "-cram 0 --no-cache-prompt -ctkd f16 -ctvd f16 --spec-draft-p-min 0 --spec-draft-sampling greedy"
# the 4 x 4 Williams square's rows, written out: first row 0, 3, 1, 2, each next one shifted by one
W4 = [[0, 3, 1, 2], [1, 0, 2, 3], [2, 1, 3, 0], [3, 2, 0, 1]]
ROWS = (0, 2, 1, 3, 2, 0, 3, 1)
DOCS = ("b1", "c1", "b2", "c2", "b3", "c3", "b4", "c4")
LEVELS = (1024, 16384, 65536, 130048)


def scratch() -> Path:
    d = tempfile.mkdtemp(prefix="qwen4-replay-test-")
    _SCRATCH.append(d)
    return Path(d)


def tearDownModule():
    for d in _SCRATCH:
        shutil.rmtree(d, ignore_errors=True)
    _SCRATCH.clear()


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def registered_tags(top: int = 130048) -> list[str]:
    """The registered order, from the table above, not from the runner."""
    levels = (*LEVELS[:3], top)
    return [f"g_{d}_{levels[li]}" for d, r in zip(DOCS, ROWS) for li in W4[r]]


def doc_ids() -> dict[str, str]:
    src = json.loads((ROOT / "bench" / "g_sources.json").read_text())
    books = [d["id"] for d in src["documents"] if d["kind"] == "book"]
    code = [d["id"] for d in src["documents"] if d["kind"] == "code"]
    return {**{f"b{i + 1}": b for i, b in enumerate(books)}, **{f"c{i + 1}": c for i, c in enumerate(code)}}


def marker(doc_id: str, level: int) -> str:
    return f"PROMPT[{doc_id}__{level}]"


# ---------------------------------------------------------------------- kit --
STUB_NVSMI = "#!/bin/bash\nexit 1\n"
STUB_SUDO = "#!/bin/bash\nexit 1\n"
GATE_STUB = '''#!/bin/bash
echo "$*" >> "@STATE@/gate.log"
[ -e "@STATE@/gate_fail" ] && { echo "not as expected: graphics_clock_offset=100 (want 0)" >&2; exit 1; }
exit 0
'''


# the memory fallback's contexts and their top levels (PREREGISTRATION.md, Phase G)
FALLBACK = {"122880": 121856, "114688": 113664}


def write_prompts(repo: Path, ctx: str = "131072", drop: tuple = ()) -> tuple[str, dict]:
    """A manifest of synthetic prompt files with the real manifest's counts and
    server model; returns (its sha256, {marker: tokens}). A fallback context's
    manifest and files are its own, as bench/g_prompts.py writes them
    (bench/g_prompts_manifest_<ctx>.json and bench/g_build/prompts_<ctx>/), with
    the counts of the real one committed beside the registered manifest."""
    name = "g_prompts_manifest.json" if ctx == "131072" else f"g_prompts_manifest_{ctx}.json"
    real = json.loads((ROOT / "bench" / name).read_text())
    pdir = repo / "bench" / "g_build" / ("prompts" if ctx == "131072" else f"prompts_{ctx}")
    pdir.mkdir(parents=True, exist_ok=True)
    man = {k: v for k, v in real.items() if k != "prompts"}
    man["prompts"] = []
    counts = {}
    for p in real["prompts"]:
        lv = p["length"]
        q = dict(p, file=f"{p['doc']}__{lv}.json")
        n = p["n_tokens"]["on"]
        q["n_tokens"] = {"on": n, "off": n + 1}
        body = {"doc": p["doc"], "length": lv, "system": "You are a helpful assistant.",
                "user": f"Below is an excerpt. {marker(p['doc'], lv)} Question: what?"}
        raw = (json.dumps(body, sort_keys=True, indent=1) + "\n").encode()
        if (p["doc"], lv) not in drop:
            (pdir / q["file"]).write_bytes(raw)
        q["file_sha256"] = hashlib.sha256(raw).hexdigest()
        man["prompts"].append(q)
        counts[marker(p["doc"], lv)] = n
    raw = (json.dumps(man, indent=1, sort_keys=True) + "\n").encode()
    (repo / "bench" / name).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest(), counts


def stubs_shadow(bindir: Path, names=("nvidia-smi", "sudo")) -> None:
    """Every named binary resolves to the stub on the kit's PATH, or the test stops here."""
    path = f"{bindir}:/usr/bin:/bin"
    for n in names:
        got = shutil.which(n, path=path)
        if got != str(bindir / n):
            raise AssertionError(f"{n} resolves to {got}, not the stub in {bindir}")


class GKit:
    """A repo copy with the runner, a synthetic manifest and prompts, the fake
    server behind a llama-server wrapper, a crash gate stub, and stub binaries."""

    def __init__(self, conf: dict | None = None, ctx: str = "131072"):
        self.t = scratch()
        self.repo = self.t / "repo"
        (self.repo / "bench").mkdir(parents=True)
        for f in ("bench/retest_runner.py", "bench/pdeath_exec.py", "bench/own_signal.py", "bench/g_sources.json",
                  "bench/vram_temp.py",
                  "bench/prompts/mt_bench_question.jsonl",
                  "bench/d_argv_check.py", "analysis/d_report.py", "analysis/a_report.py"):
            (self.repo / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, self.repo / f)
        self.sha, self.counts = write_prompts(self.repo)
        # a fallback context: its own manifest and files beside the registered ones
        self.ctx = ctx
        if ctx != "131072":
            self.sha, more = write_prompts(self.repo, ctx)
            self.counts.update(more)
        self.state = self.t / "state"
        self.state.mkdir()
        (self.state / "xid.log").write_text("")
        self.bin = self.t / "bin"
        self.bin.mkdir()
        self.out = self.t / "out"
        self.port = free_port()
        self.conf = {"state": str(self.state), "token_counts": self.counts, "max_tokens": 40, **(conf or {})}
        (self.t / "conf.json").write_text(json.dumps(self.conf))
        self.server = self.bin / "llama-server"
        self.server.write_text(f'#!/bin/bash\nexec {PY} {ROOT / "tests" / "fake_g_server.py"} '
                               f'--conf {self.t / "conf.json"} "$@"\n')
        (self.bin / "nvidia-smi").write_text(STUB_NVSMI)
        (self.bin / "sudo").write_text(STUB_SUDO)
        for f in self.bin.iterdir():
            f.chmod(0o755)
        stubs_shadow(self.bin)
        (self.repo / "bench" / "gpu_state.sh").write_text(GATE_STUB.replace("@STATE@", str(self.state)))
        (self.repo / "models").mkdir()
        self.target = self.repo / "models" / "m.gguf"
        self.target.write_bytes(b"GGUF fake\n")

    def set_conf(self, **kw) -> None:
        self.conf.update(kw)
        (self.t / "conf.json").write_text(json.dumps(self.conf))

    def env(self, **env) -> dict:
        e = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.t), "PYTHONDONTWRITEBYTECODE": "1",
             "LLAMA_SERVER_BIN": str(self.server), "MODEL_TARGET": str(self.target),
             "BENCH_OUT": str(self.out), "BENCH_PORT": str(self.port), "BENCH_GPU": "0",
             "BENCH_MAX_TOKENS": "512", "BENCH_FLAVOR": "master", "BENCH_PROMPTS": "longctx",
             "BENCH_CTX": self.ctx, "BENCH_KV": "f16", "BENCH_RESUME": "on", "BENCH_ENGRAM": "copy",
             "BENCH_THINK": "on", "BENCH_CONCURRENCY": "1", "BENCH_LOGPROBS": "off",
             "BENCH_CACHE_PROMPT": "off", "BENCH_LOG_VERBOSITY": "4", "BENCH_SERVER_EXTRA": EXTRA,
             "BENCH_PIN_SLOTS": "on", "BENCH_CRASH_GATE": GATE, "BENCH_DRIVER_PID": str(os.getpid()),
             "BENCH_PROMPT_MANIFEST_SHA": self.sha, "BENCH_ARMS": "baseline", "BENCH_REPEATS": "1",
             "BENCH_ORDER": "cyclic", "BENCH_KERNEL_LOG_CMD": f"cat {self.state / 'xid.log'}",
             "BENCH_XID_WAIT_S": "1"}
        e.update(env)
        return {k: v for k, v in e.items() if v is not None}

    def load(self, **env):
        """The runner as a module, under this kit's environment."""
        keep = {k: v for k, v in os.environ.items()
                if not k.startswith(("BENCH_", "OMP_", "GOMP_", "KMP_", "MODEL_", "LLAMA_"))}
        with mock.patch.dict(os.environ, {**keep, **self.env(**env)}, clear=True):
            return _load(self.repo / "bench" / "retest_runner.py", f"rr_g_{id(self)}_{time.monotonic_ns()}")

    def run(self, timeout: float = 240, wrapper: str | None = None, **env) -> subprocess.CompletedProcess:
        argv = [PY, str(self.repo / "bench" / "retest_runner.py")]
        if wrapper:
            w = self.t / "wrap.py"
            w.write_text(wrapper.replace("@RUNNER@", str(self.repo / "bench" / "retest_runner.py")))
            argv = [PY, str(w)]
        # what the runner leaves becomes this process's child, and is stopped from below it
        with Adopted() as adopted:
            try:
                return subprocess.run(argv, cwd=self.repo, env=self.env(**env), capture_output=True, text=True,
                                      timeout=timeout)
            finally:
                self.stop_fakes(adopted)

    def popen(self, **env) -> subprocess.Popen:
        return subprocess.Popen([PY, str(self.repo / "bench" / "retest_runner.py")], cwd=self.repo,
                                env=self.env(**env), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def fake_pids(self) -> list[int]:
        """Every fake server's pid, and every child an `orphan` rule forked."""
        holders = self.state / "holders"
        return ([int(f.stem.split("_")[1]) for f in self.state.glob("argv_*.json")]
                + ([int(x) for x in holders.read_text().split()] if holders.exists() else []))

    # a fake still running when the run has ended is given this long to end by itself, as one its runner
    # has just killed does; one that still runs then, the run left
    GRACE = 5.0
    # a fake this kit killed with SIGKILL dies when it next runs, which on a loaded host is not at once:
    # alive_fakes waits this long for it before it fails
    KILL_WAIT = 10.0

    def stop_fakes(self, adopted: Adopted) -> list[int]:
        """What the run left below this process, given GRACE seconds to end by itself, is stopped by
        `adopted`, by descent, never by pid file or name; the fake servers among it are kept in
        `left_by_run`, which alive_fakes reports as left by the run. The fakes' pids."""
        adopted.stop(grace=self.GRACE)
        killed = sorted(pid for pid, cmd in adopted.stopped.items() if "fake_g_server" in cmd)
        with (self.state / "left_by_run").open("a") as f:
            f.write("".join(f"{pid}\n" for pid in killed))
        return killed

    @staticmethod
    def fake_runs(pid: int) -> bool:
        """A fake server with this pid runs: there, and not a zombie."""
        try:
            st = Path(f"/proc/{pid}/stat").read_text()
            return "fake_g_server" in Path(f"/proc/{pid}/cmdline").read_text(errors="replace") \
                and st[st.rindex(")") + 2] != "Z"
        except OSError:
            return False

    def alive_fakes(self) -> list[int]:
        """The fakes the run left: those that still run, those stop_fakes had to kill, and those that
        refused to start with no Adopted span above them. One it killed is given KILL_WAIT seconds to die
        (gone, or a zombie); one that still runs after that fails the test."""
        f = self.state / "left_by_run"
        killed = {int(x) for x in f.read_text().split()} if f.exists() else set()
        killed |= {int(u.name.split("_")[1]) for u in self.state.glob("unadopted_*")}
        out = [pid for pid in self.fake_pids() if self.fake_runs(pid)]
        slow = [pid for pid in out if pid in killed]
        deadline = time.monotonic() + self.KILL_WAIT
        while slow and time.monotonic() < deadline:
            time.sleep(0.05)
            slow = [pid for pid in slow if self.fake_runs(pid)]
        if slow:
            raise AssertionError(f"fakes {slow} were killed and still run {self.KILL_WAIT:.0f} s later")
        return sorted(set(out) | killed)

    def record(self, arm: str = "baseline", rep: int = 0) -> dict:
        return json.loads((self.out / f"{arm}__rep{rep}.json").read_text())

    def bodies(self) -> list[dict]:
        return jsonl(self.state / "bodies.jsonl")

    def servers_started(self) -> int:
        return len(list(self.state.glob("argv_*.json")))

    @staticmethod
    def m(tag: str) -> str:
        """The text that marks a tag's prompt, for a fake server's rule."""
        _, d, lv = tag.split("_")[:3]
        return marker(doc_ids()[d], int(lv))


class Cached:
    """A kit and what is loaded from it, made again once the kit's scratch is gone. A serial `unittest discover`
    keeps every test module for the whole run, so a module-level cache outlives the tearDownModule (this
    module's, which other modules call as their own) that removes its kit's scratch; a runner loaded there reads
    paths that no longer exist."""

    def __init__(self, make, load=lambda k: k.load()):
        self.make, self.load = make, load
        self.k = self.v = None
        # the serial run's environment check names a cache whose kit's scratch another module removed
        from tests import gate_suite
        gate_suite.CACHES.append((f"{sys._getframe(1).f_globals.get('__name__')}.Cached#{len(gate_suite.CACHES)}",
                                  lambda: self.k is None or self.k.t.exists()))

    def kit(self):
        if self.k is None or not self.k.t.exists():
            self.k, self.v = self.make(), None
        return self.k

    def value(self):
        k = self.kit()
        if self.v is None:
            self.v = self.load(k)
        return self.v


_RUNNER = Cached(lambda: GKit())


def runner_module():
    """One loaded runner of a plain kit, for the pure functions."""
    return _RUNNER.value()


class TheCachedKit(unittest.TestCase):
    def test_a_cached_kit_is_made_again_once_its_scratch_is_removed(self):
        made = []
        c = Cached(lambda: made.append(GKit()) or made[-1])
        k1, m1 = c.kit(), c.value()
        self.assertIs(c.kit(), k1)
        self.assertIs(c.value(), m1)
        # as a tearDownModule removes it, in a serial run, while this cache lives on
        shutil.rmtree(k1.t)
        k2 = c.kit()
        self.assertIsNot(k2, k1)
        self.assertTrue(k2.t.exists())
        self.assertIsNot(c.value(), m1)
        self.assertEqual(len(made), 2)


# --------------------------------------------------------------- the prompts --
class TheKitWaitsForAFakeItKilled(unittest.TestCase):
    """alive_fakes: a fake stop_fakes had to kill is one the run left, given time to die, and one that does
    not die fails loudly; a fake that still runs is alive. The kit's fakes stood in for by a pid and its
    successive states."""

    def kit(self, states: list[bool], killed: bool, wait: float = 10.0):
        state = scratch()
        if killed:
            (state / "left_by_run").write_text("4242\n")
        seq = iter(states)
        return mock.Mock(state=state, fake_pids=lambda: [4242], fake_runs=lambda pid: next(seq, False),
                         KILL_WAIT=wait)

    def test_a_killed_fake_still_dying_is_waited_for(self):
        self.assertEqual(GKit.alive_fakes(self.kit([True, True, True, False], killed=True)), [4242])

    def test_a_killed_fake_that_never_dies_fails_loudly(self):
        k = self.kit([True] * 1000, killed=True, wait=0.3)
        with self.assertRaisesRegex(AssertionError, r"fakes \[4242\] were killed and still run"):
            GKit.alive_fakes(k)

    def test_a_fake_the_kit_did_not_kill_is_alive(self):
        self.assertEqual(GKit.alive_fakes(self.kit([True] * 1000, killed=False)), [4242])

    def test_none_left_is_none(self):
        self.assertEqual(GKit.alive_fakes(self.kit([False], killed=False)), [])


def released_in_the_grace(w: int):
    """The fake reading the pipe whose write end is `w` is let go at stop()'s first pause, which in its
    grace comes before any kill: so it is alive when stop() begins and ends by itself within the grace.
    With no grace, the first pause comes after the kills, and it is killed first."""
    import types
    import tests.descent as DS
    let_go = []

    def pause(secs):
        if not let_go:
            let_go.append(True)
            os.close(w)
        time.sleep(secs)
    return mock.patch.object(DS, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=pause))


class TheKitReportsAFakeItHadToKill(unittest.TestCase):
    """stop_fakes: what the run left is found by descent; a fake that ends within the grace is not killed,
    one that still runs after it is, and alive_fakes names it; a fake the run did not start is not
    touched, though its pid is among the kit's. Real processes, whose command lines name the fake server."""

    def test_a_fake_left_running_is_killed_and_named_and_one_ending_by_itself_is_not(self):
        state = scratch()
        pidf = state / "pids"
        code = "import sys, time; time.sleep(float(sys.argv[1]))"
        # the fake that ends by itself reads a pipe whose write end only this process holds, until stop()
        # is in its grace and closes it
        r, w = os.pipe()
        wait = "import os, sys; os.read(int(sys.argv[1]), 1)"
        # the known negative: a fake by name and by the kit's pid list, started by the test before the run
        bystander = subprocess.Popen([PY, "-c", code, "60", "fake_g_server"])
        try:
            with Adopted() as adopted:
                # the run: it leaves two fakes and exits
                run = subprocess.Popen(["sh", "-c", f'{PY} -c "{code}" 60 fake_g_server & a=$!; '
                                                    f'{PY} -c "{wait}" {r} fake_g_server & echo $a $! > {pidf}'], pass_fds=(r,))
                os.close(r)
                self.assertEqual(run.wait(10), 0)
                left, ending = (int(x) for x in pidf.read_text().split())
                k = mock.Mock(state=state, fake_pids=lambda: [left, ending, bystander.pid],
                              fake_runs=GKit.fake_runs, GRACE=5.0, KILL_WAIT=10.0)
                self.assertTrue(wait_until(lambda: GKit.fake_runs(left), 10))
                with released_in_the_grace(w):
                    self.assertEqual(GKit.stop_fakes(k, adopted), [left])
            self.assertFalse(GKit.fake_runs(left))
            self.assertNotIn(ending, adopted.stopped)
            self.assertTrue(GKit.fake_runs(bystander.pid), "a fake the run did not start was killed")
        finally:
            bystander.kill()
            bystander.wait()
        self.assertEqual(GKit.alive_fakes(k), [left])


class TheFakeRefusesWithNoSpanAbove(unittest.TestCase):
    """fake_g_server starts only below a process with an Adopted span open, which stops what it leaves;
    one with none above it refuses, and alive_fakes names it. The known negative: the same server below
    a span, with a shell between, so that the span is a grandparent, as the runner is between them."""

    def test_a_fake_with_no_span_above_refuses_and_is_named(self):
        k = GKit()
        p = subprocess.Popen([str(k.server), "--port", str(free_port())], stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, text=True)
        try:
            _, err = p.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            # this process's own child, not yet reaped: its pid is still its own
            p.kill()
            p.communicate()
            self.fail("the fake with no span above it ran on")
        self.assertEqual(p.returncode, 3, err)
        self.assertIn("refused", err)
        (u,) = k.state.glob("unadopted_*")
        self.assertEqual(k.alive_fakes(), [int(u.name.split("_")[1])])
        self.assertEqual(list(k.state.glob("argv_*.json")), [])

    def test_a_fake_below_a_span_starts(self):
        k = GKit()
        with Adopted() as adopted:
            try:
                q = subprocess.Popen(["sh", "-c", f'"{k.server}" --port {free_port()}; :'],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                started = wait_until(lambda: list(k.state.glob("argv_*.json")) != [], 30)
            finally:
                adopted.stop()
                q.wait()
        self.assertTrue(started, "the fake below a span did not start")
        self.assertEqual(list(k.state.glob("unadopted_*")), [])


class TheLongPromptsAreTheManifests(unittest.TestCase):
    """Item 1: the built files, checked against the registered manifest, in the registered order."""

    def test_the_registered_order(self):
        m = runner_module()
        self.assertEqual([t for t, _, _ in m.PROMPTS], registered_tags())
        self.assertEqual(len(m.PROMPTS), 32)
        ids = doc_ids()
        for tag, system, user in m.PROMPTS:
            meta = m.G_META[tag]
            self.assertEqual(tag, f"g_{meta['doc']}_{meta['level']}")
            self.assertEqual(meta["doc_id"], ids[meta["doc"]])
            self.assertIn(marker(meta["doc_id"], meta["level"]), user)
            self.assertEqual(system, "You are a helpful assistant.")
        self.assertEqual(m.PROMPT_SET_NAME, "longctx")

    def test_each_request_carries_the_manifests_count_and_its_limit(self):
        k = GKit()
        real = json.loads((ROOT / "bench" / "g_prompts_manifest.json").read_text())
        want = {(p["doc"], p["length"]): p["n_tokens"]["on"] for p in real["prompts"]}
        m = k.load(BENCH_REQUEST_LIMITS="1024:120,16384:120,65536:180,130048:300")
        for tag, meta in m.G_META.items():
            self.assertEqual(meta["expected_tokens"], want[(meta["doc_id"], meta["level"])], tag)
            self.assertEqual(meta["limit_s"], {1024: 120, 16384: 120, 65536: 180, 130048: 300}[meta["level"]])
        m = k.load()
        self.assertEqual({x["limit_s"] for x in m.G_META.values()}, {900})

    def test_no_template_kwargs_are_sent(self):
        k = GKit()
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        bodies = k.bodies()
        self.assertEqual(len(bodies), 2)
        b = bodies[1]
        self.assertNotIn("chat_template_kwargs", b)
        self.assertEqual([x["role"] for x in b["messages"]], ["system", "user"])
        self.assertIn(k.m("g_b1_1024"), b["messages"][1]["content"])

    def test_a_changed_byte_in_a_prompt_file_refuses(self):
        k = GKit()
        f = k.repo / "bench" / "g_build" / "prompts" / f"{doc_ids()['c2']}__65536.json"
        f.write_text(f.read_text().replace("excerpt", "Excerpt"))
        p = k.run()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("does not have the manifest's sha256", p.stderr)
        self.assertEqual(k.servers_started(), 0)

    def test_a_changed_manifest_refuses(self):
        k = GKit()
        f = k.repo / "bench" / "g_prompts_manifest.json"
        f.write_text(f.read_text().replace('"format": 1', '"format": 2'))
        p = k.run()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not the registered", p.stderr)
        self.assertEqual(k.servers_started(), 0)
        # and the known negative: the same manifest, unchanged, loads
        self.assertEqual(len(GKit().load().PROMPTS), 32)

    def test_a_prompt_file_not_in_the_manifest_or_not_built_refuses(self):
        k = GKit()
        (k.repo / "bench" / "g_build" / "prompts" / "stray__1024.json").write_text("{}")
        p = k.run()
        self.assertIn("is not in bench/g_prompts_manifest.json", p.stderr)
        k = GKit()
        (k.repo / "bench" / "g_build" / "prompts" / f"{doc_ids()['b3']}__16384.json").unlink()
        p = k.run()
        self.assertIn("is not built", p.stderr)

    def test_the_manifest_sha_must_be_given(self):
        k = GKit()
        for v in (None, "", "cc15"):
            p = k.run(BENCH_PROMPT_MANIFEST_SHA=v)
            self.assertIn("needs BENCH_PROMPT_MANIFEST_SHA", p.stderr, v)

    def test_the_top_level_follows_the_context(self):
        k = GKit()
        p = k.run(BENCH_CTX="122880")
        self.assertIn("bench/g_prompts_manifest_122880.json does not exist", p.stderr)
        self.assertEqual(k.servers_started(), 0)
        p = k.run(BENCH_CTX="65536")
        self.assertIn("is not one of 131072, 122880, 114688", p.stderr)
        for ctx, top in FALLBACK.items():
            k = GKit(ctx=ctx)
            m = k.load()
            self.assertEqual([t for t, _, _ in m.PROMPTS], registered_tags(top), ctx)
            want = json.loads((k.repo / "bench" / f"g_prompts_manifest_{ctx}.json").read_text())
            n = {(p["doc"], p["length"]): p["n_tokens"]["on"] for p in want["prompts"]}
            self.assertEqual({t: x["expected_tokens"] for t, x in m.G_META.items()},
                             {t: n[(x["doc_id"], x["level"])] for t, x in m.G_META.items()}, ctx)
            self.assertEqual(m.G_MANIFEST_SHA, k.sha)
            m = k.load(BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="g1",
                       BENCH_REQUEST_LIMITS=f"1024:120,16384:120,65536:180,{top}:300")
            self.assertEqual([t for t, _, _ in m.PROMPTS],
                             ["g_b1_1024", "g_b1_16384", "g_b1_65536", f"g_b1_{top}", f"g_c1_{top}",
                              f"g_b2_{top}", "g_b1_16384_r2"])
            self.assertEqual(m.G_META[f"g_c1_{top}"]["limit_s"], 300)

    def test_a_fallback_context_reads_its_own_manifest_and_files(self):
        k = GKit(ctx="122880")
        # the registered manifest's sha does not open the fallback's
        reg = hashlib.sha256((k.repo / "bench" / "g_prompts_manifest.json").read_bytes()).hexdigest()
        p = k.run(BENCH_PROMPT_MANIFEST_SHA=reg)
        self.assertIn(f"bench/g_prompts_manifest_122880.json has sha256 {k.sha}, not the registered {reg}", p.stderr)
        self.assertEqual(k.servers_started(), 0)
        # and the fallback's own sha does not open the registered set
        p = k.run(BENCH_CTX="131072")
        self.assertIn("bench/g_prompts_manifest.json has sha256", p.stderr)
        # a changed byte in one of its files refuses, in its own directory
        f = k.repo / "bench" / "g_build" / "prompts_122880" / f"{doc_ids()['c2']}__121856.json"
        f.write_text(f.read_text().replace("excerpt", "Excerpt"))
        p = k.run()
        self.assertIn("does not have the manifest's sha256", p.stderr)
        self.assertEqual(k.servers_started(), 0)
        # a file of the registered set beside them is not in its manifest
        k = GKit(ctx="122880")
        shutil.copy(k.repo / "bench" / "g_build" / "prompts" / f"{doc_ids()['b1']}__130048.json",
                    k.repo / "bench" / "g_build" / "prompts_122880")
        p = k.run()
        self.assertIn("is not in bench/g_prompts_manifest_122880.json", p.stderr)
        k = GKit(ctx="122880")
        (k.repo / "bench" / "g_build" / "prompts_122880" / f"{doc_ids()['b3']}__121856.json").unlink()
        p = k.run()
        self.assertIn("is not built: run python3 bench/g_prompts.py build --ctx 122880", p.stderr)
        # the known negative: the same kit, untouched, sends the fallback's prompts
        k = GKit(ctx="122880")
        p = k.run(BENCH_ONLY_TAGS="g_c1_121856")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn(k.m("g_c1_121856"), k.bodies()[1]["messages"][1]["content"])

    def test_the_runner_names_the_files_bench_g_prompts_writes(self):
        m = runner_module()
        GP = _load(ROOT / "bench" / "g_prompts.py", "g_prompts_names")
        for ctx in ("131072", *FALLBACK):
            self.assertEqual(m.g_manifest_name(ctx), GP.manifest_path(int(ctx)).name)
            self.assertEqual(m.g_prompts_dirname(ctx), GP.prompts_dir(int(ctx)).name)
            self.assertEqual(GR.manifest_path(ctx), GP.manifest_path(int(ctx)))
            self.assertEqual(GR.prompt_dir(ctx), GP.prompts_dir(int(ctx)))
            self.assertEqual(m.G_TOP[ctx], GP.lengths_for(int(ctx))[-1])
            self.assertEqual(GR.TOPS[ctx], GP.lengths_for(int(ctx))[-1])

    def test_the_load_pilots_list_is_whole(self):
        m = GKit().load(BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="g1")
        tags = [t for t, _, _ in m.PROMPTS]
        self.assertEqual(tags, ["g_b1_1024", "g_b1_16384", "g_b1_65536", "g_b1_130048", "g_c1_130048",
                                "g_b2_130048", "g_b1_16384_r2"])
        by = {t: (s, u) for t, s, u in m.PROMPTS}
        self.assertEqual(by["g_b1_16384_r2"], by["g_b1_16384"])
        self.assertEqual(m.G_META["g_b1_16384_r2"]["expected_tokens"], m.G_META["g_b1_16384"]["expected_tokens"])
        self.assertGreater(len(tags), m.LOAD_PILOT_PROMPTS)

    def test_retry_invocations_send_only_their_tags_in_registered_order(self):
        k = GKit()
        m = k.load(BENCH_ONLY_TAGS="g_c4_1024,g_b1_65536", BENCH_BLOCK="3")
        self.assertEqual([t for t, _, _ in m.PROMPTS], ["g_b1_65536", "g_c4_1024"])
        self.assertEqual(m.BLOCK, 3)
        self.assertEqual(len(m.G_ALL_TAGS), 32)
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024,g_b9_1024")
        self.assertIn("BENCH_ONLY_TAGS names g_b9_1024, not in this run's manifest list", p.stderr)
        p = k.run(BENCH_PROMPTS="mtbench40", BENCH_ONLY_TAGS="g_b1_1024")
        self.assertIn("BENCH_ONLY_TAGS is Phase G's", p.stderr)

    def test_the_prompt_sets_hash_covers_the_manifest(self):
        k = GKit()
        a = k.load().prompt_set_sha256()
        f = k.repo / "bench" / "g_prompts_manifest.json"
        f.write_text(f.read_text().replace('"generator": "bench/g_prompts.py"', '"generator": "elsewhere"'))
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        b = k.load(BENCH_PROMPT_MANIFEST_SHA=sha).prompt_set_sha256()
        self.assertNotEqual(a, b)

    def test_request_limits_name_every_level_and_no_other(self):
        k = GKit()
        for bad in ("1024:120,16384:120,65536:180", "1024:120,16384:120,65536:180,130048:300,2:1",
                    "1024:0,16384:120,65536:180,130048:300", "1024:x"):
            p = k.run(BENCH_REQUEST_LIMITS=bad)
            self.assertIn("BENCH_REQUEST_LIMITS", p.stderr, bad)
            self.assertNotEqual(p.returncode, 0, bad)


# ------------------------------------------------------------------ the argv --
def phase_env(run_dir: str) -> dict:
    """The environment a recorded run's driver exported (its env.txt)."""
    out = {}
    for ln in (ROOT / "results" / run_dir / "env.txt").read_text().splitlines():
        if re.match(r"^(BENCH_[A-Z_]+|MODEL_[A-Z_]+|LLAMA_SERVER_BIN)=", ln):
            k, _, v = ln.partition("=")
            out[k] = v
    return out


def load_root_runner(env: dict):
    keep = {k: v for k, v in os.environ.items()
            if not k.startswith(("BENCH_", "OMP_", "GOMP_", "KMP_", "MODEL_", "LLAMA_"))}
    with mock.patch.dict(os.environ, {**keep, **env}, clear=True):
        return _load(ROOT / "bench" / "retest_runner.py", f"rr_root_{time.monotonic_ns()}")


class TheArgvIsRegistered(unittest.TestCase):
    """Items 2, 3 and 12, and bench/run_d.sh item 4's argv check."""

    def test_g1s_arms_carry_the_registered_context_and_f16(self):
        # the server's flags are read after its binary: pinned, the runner starts `taskset -c CPUS SERVER ...`,
        # and taskset's -c is not the server's context
        for pinned, m in ((False, runner_module()), (True, GKit().load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8"))):
            for arm in ("baseline", "spec-mtpe-n1", "spec-mtpe-n2"):
                with self.subTest(pinned=pinned, arm=arm):
                    cmd = m.arm_server_cmd(arm)
                    self.assertEqual(cmd[:3] == ["taskset", "-c", "0-7"], pinned, cmd[:4])
                    srv = cmd[cmd.index(m.arm_server_bin(arm)) + 1:]
                    self.assertEqual(srv.count("-c"), 1, srv)
                    i = srv.index("-c")
                    self.assertEqual(srv[i:i + 2], ["-c", "131072"])
                    self.assertEqual(srv[srv.index("-ctk"):srv.index("-ctk") + 4], ["-ctk", "f16", "-ctv", "f16"])
                    for f in ("-ub", "-b", "--ubatch-size", "--batch-size"):
                        self.assertNotIn(f, srv)
                    self.assertEqual(m.arm_problems([arm]), [])

    def test_an_argv_with_a_ubatch_is_refused(self):
        k = GKit()
        for extra in ("-ub 128", "--ubatch-size=128", "-b 512", "--batch-size 512"):
            m = k.load(BENCH_SERVER_EXTRA=f"{EXTRA} {extra}")
            probs = m.arm_problems(["baseline"])
            self.assertTrue(any("default -ub and -b" in x for x in probs), (extra, probs))
            p = k.run(BENCH_SERVER_EXTRA=f"{EXTRA} {extra}")
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("default -ub and -b", p.stderr)
        self.assertEqual(k.servers_started(), 0)

    def test_every_earlier_run_starts_its_servers_with_the_recorded_argv_and_requests(self):
        # byte for byte against the records of d1, d2, d3, e1 and f1, BENCH_KV unset
        for run in ("d1_20261206_191559", "d2_20261206_230950", "d3_20261207_020901", "e1_20261207_065552",
                    "f1_20261207_163236"):
            env = phase_env(run)
            self.assertNotIn("BENCH_KV", env)
            m = load_root_runner(env)
            man = json.loads((ROOT / "results" / run / "sq1" / "manifest.json").read_text())
            self.assertEqual(m.prompt_set_sha256(), man["prompt_set_sha256"], run)
            self.assertEqual(m.COMMON_ARGS, man["common_args"], run)
            recs = sorted((ROOT / "results" / run / "sq1").glob("*__rep0.json"))
            self.assertGreaterEqual(len(recs), 8, run)
            for f in recs:
                r = json.loads(f.read_text())
                self.assertEqual(m.arm_server_cmd(r["arm"]), r["argv"], (run, r["arm"]))

    def test_the_argv_check_requires_g1s_argv(self):
        k = GKit()

        def check(*args, **env):
            return subprocess.run([PY, str(k.repo / "bench" / "d_argv_check.py"), *args], cwd=k.repo,
                                  env=k.env(**{"BENCH_PIN_CPUS": "0-7", "BENCH_THREADS": "8",
                                               "BENCH_PORT": "18131", **env}),
                                  capture_output=True, text=True, timeout=120)
        p = check("--g1-ctx", "131072", "baseline,spec-mtpe-n1,spec-mtpe-n2")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("3 arms, 0 differences", p.stdout)
        p = check("--g1-ctx", "131072", "baseline", BENCH_SERVER_EXTRA=f"{EXTRA} -ub 128")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("Phase G runs at the default -ub and -b", p.stdout)
        p = check("--g1-ctx", "131072", "baseline", BENCH_KV="q8_0")
        self.assertEqual(p.returncode, 1, p.stdout)
        p = check("--g1-ctx", "122880", "baseline")
        self.assertEqual(p.returncode, 1, p.stdout)
        p = check("--g1-ctx", "65536", "baseline")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--g1-ctx takes one of", p.stderr)
        # and without --g1-ctx a g1 environment is not Phase D's argv
        p = check("baseline")
        self.assertEqual(p.returncode, 1, p.stdout)

    def test_longctx_needs_its_settings(self):
        k = GKit()
        cases = {"BENCH_KV": ("q8_0", "runs the target's K/V at f16"),
                 "BENCH_RESUME": ("off", "needs BENCH_RESUME=on"),
                 "BENCH_PIN_SLOTS": ("off", "one slot, one request at a time"),
                 "BENCH_LOG_VERBOSITY": (None, "-lv 4 or above"),
                 "BENCH_CRASH_GATE": ("bash bench/gpu_state.sh --expect", "the crash gate must be"),
                 "BENCH_DRIVER_PID": (None, "needs BENCH_DRIVER_PID")}
        self.assertEqual(k.load().arm_problems(["baseline", "spec-mtpe-n1"]), [])
        for var, (val, why) in cases.items():
            probs = k.load(**{var: val}).arm_problems(["baseline"])
            self.assertTrue(any(why in x for x in probs), (var, probs))
        for gate in ("bash bench/gpu_state.sh --expect-zeroed 2130", "bash bench/gpu_state.sh --expect-zeroed 2130,9751 x",
                     "sh bench/gpu_state.sh --expect-zeroed 2130,9751", ""):
            probs = k.load(BENCH_CRASH_GATE=gate).arm_problems(["baseline"])
            self.assertTrue(any("the crash gate must be" in x for x in probs), gate)
        self.assertTrue(any("one in flight" in x for x in k.load().arm_problems(["baseline-c4"])))
        # a load pilot sends g1's list, and g1's list is a load pilot's
        probs = k.load(BENCH_LOAD_PILOT="on").arm_problems(["baseline"])
        self.assertTrue(any("sends BENCH_PILOT_SET=g1's list" in x for x in probs), probs)
        probs = k.load(BENCH_PILOT_SET="g1").arm_problems(["baseline"])
        self.assertTrue(any("it needs BENCH_LOAD_PILOT=on" in x for x in probs), probs)
        self.assertEqual(k.load(BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="g1").arm_problems(["baseline"]), [])

    def test_the_runner_refuses_to_start_without_the_drivers_pid(self):
        k = GKit()
        p = k.run(BENCH_DRIVER_PID=None)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("needs BENCH_DRIVER_PID", p.stderr)
        self.assertEqual(k.servers_started(), 0)
        self.assertFalse(k.out.exists())


# ---------------------------------------------------------------- the resume --
class TheResume(unittest.TestCase):
    """Items 5, 6, 7 and 13 against the fake server."""

    def test_no_crash_is_one_instance(self):
        k = GKit()
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024,g_b1_65536,g_c1_16384")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue((k.out / "RUN_COMPLETE.json").exists())
        r = k.record()
        self.assertEqual(r["crashed"], [])
        self.assertEqual([s["instance"] for s in r["servers"]], [1])
        self.assertEqual([x["tag"] for x in r["rows"]], ["g_b1_1024", "g_b1_65536", "g_c1_16384"])
        for row in r["rows"]:
            self.assertEqual((row["server_instance"], row["attempt"]), (1, 1))
            self.assertGreaterEqual(row["since_ready_s"], 0)
            self.assertEqual(row["server_pid"], r["servers"][0]["server_pid"])
            # item 13: the gate and the zeroed clocks in each row's record
            self.assertEqual(row["offsets_zeroed"], "2130,9751")
            self.assertEqual(row["crash_gate"], GATE.split())
        self.assertEqual(r["servers"][0]["server_log"], "server_logs/baseline__rep0__s1.log")
        self.assertTrue((k.out / "server_logs" / "baseline__rep0__s1.log").exists())
        man = json.loads((k.out / "manifest.json").read_text())
        self.assertEqual(man["prompt_manifest_sha256"], k.sha)
        self.assertEqual(man["offsets_zeroed"], "2130,9751")
        self.assertFalse((k.state / "gate.log").exists())
        self.assertEqual(k.alive_fakes(), [])

    def test_a_crash_once_resends_the_request_on_instance_2(self):
        k = GKit({"rules": [{"match": GKit.m("g_b1_1024"), "times": 1, "do": "crash"}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024,g_b1_65536,g_c1_16384")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.record()
        self.assertEqual(len(r["crashed"]), 1)
        c = r["crashed"][0]
        self.assertEqual((c["tag"], c["attempt"], c["server_instance"], c["class"], c["phase"]),
                         ("g_b1_1024", 1, 1, "P", "request"))
        self.assertEqual(c["location"], "prefill")
        self.assertTrue(c["sent"])
        self.assertEqual(c["prompt_tokens_sent"], k.counts[k.m("g_b1_1024")])
        self.assertEqual([x["tag"] for x in r["rows"]], ["g_b1_1024", "g_b1_65536", "g_c1_16384"])
        row = next(x for x in r["rows"] if x["tag"] == "g_b1_1024")
        self.assertEqual((row["server_instance"], row["attempt"]), (2, 2))
        self.assertEqual([s["instance"] for s in r["servers"]], [1, 2])
        self.assertEqual((k.state / "gate.log").read_text().split("\n")[0], "--expect-zeroed 2130,9751")
        self.assertEqual(r["left_for_retry"], [])
        self.assertTrue((k.out / "RUN_COMPLETE.json").exists())
        self.assertEqual(k.servers_started(), 2)

    def test_a_second_crash_leaves_the_request_for_retry_and_goes_on(self):
        k = GKit({"rules": [{"match": GKit.m("g_b1_1024"), "times": 2, "do": "crash"}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024,g_b1_65536,g_c1_16384")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        r = k.record()
        self.assertEqual(r["left_for_retry"], ["g_b1_1024"])
        self.assertEqual([(c["attempt"], c["server_instance"]) for c in r["crashed"]], [(1, 1), (2, 2)])
        nxt = next(x for x in r["rows"] if x["tag"] == "g_b1_65536")
        self.assertEqual((nxt["server_instance"], nxt["attempt"]), (3, 1))
        self.assertEqual(len(r["rows"]), 2)
        failed = json.loads((k.out / "RUN_FAILED.json").read_text())
        self.assertTrue(any("g_b1_1024 was left for retry" in x for x in failed["problems"]))

    def test_the_fifth_crash_of_an_arm_run_leaves_its_rest_and_the_next_starts_on_instance_1(self):
        tags = "g_b1_1024,g_b1_65536,g_b1_16384,g_c1_16384,g_c1_1024"
        k = GKit({"rules": [{"match": GKit.m("g_b1_1024"), "times": 2, "do": "crash"},
                            {"match": GKit.m("g_b1_16384"), "times": 2, "do": "crash"},
                            {"match": GKit.m("g_b1_65536"), "times": 1, "do": "crash"}]})
        p = k.run(BENCH_ONLY_TAGS=tags, BENCH_ARMS="baseline,spec-mtpe-n1")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        r = k.record("baseline")
        self.assertEqual(len(r["crashed"]), 5)
        order = [t for t in registered_tags() if t in tags.split(",")]
        self.assertEqual(order, ["g_b1_1024", "g_b1_16384", "g_b1_65536", "g_c1_16384", "g_c1_1024"])
        self.assertEqual(r["left_for_retry"], order)
        self.assertEqual(r["rows"], [])
        s = k.record("spec-mtpe-n1")
        self.assertEqual([x["instance"] for x in s["servers"]], [1])
        self.assertEqual(s["servers"][0]["server_log"], "server_logs/spec-mtpe-n1__rep0__s1.log")
        self.assertEqual(len(s["rows"]), 5)

    def test_four_crashes_do_not_end_an_arm_run(self):
        # the control for the test above: one crash short of the cap
        k = GKit({"rules": [{"match": GKit.m("g_b1_1024"), "times": 2, "do": "crash"},
                            {"match": GKit.m("g_b1_16384"), "times": 2, "do": "crash"}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024,g_b1_65536,g_b1_16384")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        r = k.record()
        self.assertEqual(len(r["crashed"]), 4)
        self.assertEqual(r["left_for_retry"], ["g_b1_1024", "g_b1_16384"])
        self.assertEqual([x["tag"] for x in r["rows"]], ["g_b1_65536"])

    def test_a_failing_crash_gate_still_exits_3(self):
        k = GKit({"rules": [{"match": GKit.m("g_b1_1024"), "times": 1, "do": "crash"}]})
        (k.state / "gate_fail").write_text("")
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024,g_c1_16384")
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        self.assertTrue((k.out / "CRASH_GATE_FAILED").exists())
        self.assertFalse((k.out / "RUN_COMPLETE.json").exists())
        r = k.record()
        self.assertEqual(len(r["crashed"]), 1)
        self.assertEqual(r["crashed"][0]["crash_gate"]["returncode"], 1)
        self.assertEqual(k.servers_started(), 1)

    def test_the_statistics_are_read_per_instance(self):
        k = GKit({"rules": [{"match": GKit.m("g_b1_1024"), "times": 1, "do": "crash"}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024,g_b1_65536,g_c1_16384", BENCH_ARMS="spec-mtpe-n2")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.record("spec-mtpe-n2")
        g = 40 // 2
        for row in r["rows"]:
            self.assertEqual((row.get("log_draft_calls"), row.get("log_drafted"), row.get("log_accepted")),
                             (g, g * 2, g * 3 // 4), row["tag"])
        self.assertEqual([s["log_request_counts_paired"] for s in r["servers"]], [True, True])

    def test_the_end_of_an_arm_run_runs_no_second_gate(self):
        k = GKit({"rules": [{"match": GKit.m("g_b1_1024"), "times": 1, "do": "crash"}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024,g_c1_16384")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(len((k.state / "gate.log").read_text().splitlines()), 1)
        self.assertEqual(sorted(x.name for x in k.out.glob("crash_gate_*")), ["crash_gate_baseline__rep0__s1.txt"])


# ------------------------------------------------------------------ the hang --
# the runner with REQUEST_TIMEOUT_DEFAULT shortened to @T@ s, every stop_server
# call's server pid appended to @STOPS@
WRAP_STOPS = ("import importlib.util, sys\nsys.argv = ['@RUNNER@']\n"
              "spec = importlib.util.spec_from_file_location('rr', '@RUNNER@')\n"
              "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
              "m.REQUEST_TIMEOUT_DEFAULT = @T@\n"
              "_stop = m.stop_server\n"
              "def stop_server(proc, *a, **kw):\n"
              "    with open('@STOPS@', 'a') as f:\n"
              "        f.write(f'{proc.pid}\\n')\n"
              "    return _stop(proc, *a, **kw)\n"
              "m.stop_server = stop_server\nm.main()\n")
# what a load pilot's files and console must not hold: the timing lines a
# server log has, and HANG.json's times
PILOT_GONE = ("prompt processing", "n_gen =", "dur(b,g,a)", "tg = ", " t/s", "since_request", "since_ready")


def wrap_stops(k: "GKit", t: int) -> tuple[str, Path]:
    stops = k.t / "stops"
    return WRAP_STOPS.replace("@T@", str(t)).replace("@STOPS@", str(stops)), stops


def pilot_hang(test: unittest.TestCase) -> tuple["GKit", subprocess.CompletedProcess]:
    """A load pilot of spec-mtpe-n1 whose third request hangs, its timeout 3 s."""
    k = GKit({"rules": [{"match": GKit.m("g_b1_65536"), "times": 1, "do": "hang"}]})
    wrap, _ = wrap_stops(k, 3)
    p = k.run(wrapper=wrap, BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="g1",
              BENCH_REQUEST_LIMITS="1024:600,16384:600,65536:600,130048:600", BENCH_ARMS="spec-mtpe-n1")
    test.assertEqual(p.returncode, 4, p.stdout + p.stderr)
    test.assertTrue((k.out / "HANG.json").exists())
    return k, p


class TheHang(unittest.TestCase):
    """Item 4: a request unanswered within its limit while its server lives."""

    LIM = "1024:2,16384:2,65536:2,130048:2"

    def test_a_hang_writes_hang_json_and_exits_4(self):
        k = GKit({"rules": [{"match": GKit.m("g_c1_16384"), "times": 1, "do": "hang"}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024,g_c1_16384,g_c1_1024", BENCH_REQUEST_LIMITS=self.LIM)
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        h = json.loads((k.out / "HANG.json").read_text())
        self.assertEqual((h["arm"], h["repeat"], h["tag"], h["attempt"], h["instance"], h["limit_s"]),
                         ("baseline", 0, "g_c1_16384", 1, 1, 2))
        # a run's HANG.json keeps both times
        self.assertIn("since_request_s", h)
        self.assertIn("since_ready_s", h)
        self.assertGreaterEqual(h["since_request_s"], 2)
        self.assertLess(h["since_request_s"], 3.5)
        self.assertGreaterEqual(h["since_ready_s"], h["since_request_s"])
        self.assertEqual(h["crash_gate"]["returncode"], 0)
        self.assertEqual((k.state / "gate.log").read_text().strip(), "--expect-zeroed 2130,9751")
        for f in ("RUN_COMPLETE.json", "RUN_FAILED.json"):
            self.assertFalse((k.out / f).exists(), f)
        self.assertEqual(len(k.bodies()), 3)        # the warm-up, the first request and the hung one
        self.assertEqual(k.alive_fakes(), [])
        # the hung instance's log is read as any other's, and a run's keeps its timing lines
        (s,) = k.record()["servers"]
        self.assertIn("server_log_facts", s)
        self.assertIn("tg = ", (k.out / s["server_log"]).read_text())

    def test_a_warmup_unanswered_while_its_server_lives_is_a_hang(self):
        k = GKit({"rules": [{"match": "Warm up with a few sentences", "times": 1, "do": "hang"}]})
        wrap, stops = wrap_stops(k, 3)
        p = k.run(wrapper=wrap, BENCH_ONLY_TAGS="g_b1_1024", BENCH_REQUEST_LIMITS=self.LIM)
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        self.assertTrue((k.out / "HANG.json").exists())
        h = json.loads((k.out / "HANG.json").read_text())
        self.assertEqual((h["tag"], h["instance"], h["timeout_s"]), ("__warmup__", 1, 3))
        self.assertIn("since_request_s", h)
        self.assertGreaterEqual(h["since_request_s"], 3)
        self.assertEqual(len(k.bodies()), 1)
        (s,) = k.record()["servers"]
        self.assertIn("server_log_facts", s)
        # stopped once: g_hang stops it, and the arm-run's `finally` finds no server left
        self.assertEqual(stops.read_text().split(), [str(s["server_pid"])])
        self.assertEqual(k.alive_fakes(), [])

    def test_a_timeout_whose_server_died_is_a_crash_not_a_hang(self):
        # the server dies; a child it forked holds the connection, so the request times out
        k = GKit({"rules": [{"match": GKit.m("g_c1_16384"), "times": 1, "do": "orphan", "hold_s": 30}]})
        p = k.run(BENCH_ONLY_TAGS="g_c1_16384", BENCH_REQUEST_LIMITS=self.LIM)
        self.assertTrue((k.state / "holders").exists())
        self.assertFalse((k.out / "HANG.json").exists(), p.stdout + p.stderr)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.record()
        (c,) = r["crashed"]
        self.assertEqual((c["phase"], c["returncode"]), ("request", 134))
        self.assertTrue(c["error"].startswith("TimeoutError"), c["error"])
        self.assertEqual([(x["tag"], x["attempt"]) for x in r["rows"]], [("g_c1_16384", 2)])
        self.assertEqual(k.alive_fakes(), [])

    def test_a_pilots_hang_leaves_no_time_in_its_files_or_console(self):
        k, p = pilot_hang(self)
        text = (k.out / "HANG.json").read_text()
        self.assertEqual(json.loads(text)["tag"], "g_b1_65536")
        console = p.stdout + p.stderr
        for gone in PILOT_GONE:
            self.assertNotIn(gone, text)
            self.assertNotIn(gone, console)
        logs = sorted((k.out / "server_logs").glob("*.log"))
        self.assertEqual(len(logs), 1)
        for lp in logs:
            log = lp.read_text()
            for gone in PILOT_GONE:
                self.assertNotIn(gone, log, lp.name)
            self.assertIn("scrubbed by the load pilot", log)
            self.assertIn("cached n_tokens", log)
        r = k.record("spec-mtpe-n1")
        (s,) = r["servers"]
        self.assertIn("server_log_facts", s)
        self.assertEqual([x["tag"] for x in r["rows"]], ["g_b1_1024", "g_b1_16384"])
        self.assertTrue(all(x.get("batch_starts") for x in r["rows"]))
        self.assertEqual((k.t / "stops").read_text().split(), [str(s["server_pid"])])
        self.assertEqual(k.alive_fakes(), [])

    def test_a_slow_answer_within_the_limit_is_no_hang(self):
        k = GKit({"rules": [{"match": GKit.m("g_c1_16384"), "times": 1, "do": "delay", "delay_s": 1}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024,g_c1_16384", BENCH_REQUEST_LIMITS="1024:4,16384:4,65536:4,130048:4")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse((k.out / "HANG.json").exists())
        self.assertTrue(all(r["within_limit"] for r in k.record()["rows"]))

    def test_a_dead_server_is_a_crash_not_a_hang(self):
        k = GKit({"rules": [{"match": GKit.m("g_c1_16384"), "times": 1, "do": "crash"}]})
        p = k.run(BENCH_ONLY_TAGS="g_c1_16384", BENCH_REQUEST_LIMITS=self.LIM)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse((k.out / "HANG.json").exists())
        self.assertEqual(len(k.record()["crashed"]), 1)

    def test_a_pilots_timeout_is_900_s_whatever_the_limits(self):
        m = runner_module()
        self.assertEqual(m.REQUEST_TIMEOUT_DEFAULT, 900)
        # and a crash's kernel log is read for up to 10 s while it names no Xid of the server
        self.assertEqual(GKit().load(BENCH_XID_WAIT_S=None).XID_WAIT_S, 10)
        # the pilot waits REQUEST_TIMEOUT_DEFAULT (shortened to 6 s here), not the 2 s limit
        wrap = ("import importlib.util, sys\nsys.argv = ['@RUNNER@']\n"
                "spec = importlib.util.spec_from_file_location('rr', '@RUNNER@')\n"
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                "m.REQUEST_TIMEOUT_DEFAULT = @T@\nm.main()\n")
        k = GKit({"rules": [{"match": GKit.m("g_b1_16384"), "times": 1, "do": "delay", "delay_s": 3}]})
        p = k.run(wrapper=wrap.replace("@T@", "6"), BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="g1",
                  BENCH_REQUEST_LIMITS=self.LIM, BENCH_ARMS="baseline")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(json.loads((k.out / "manifest.json").read_text())["request_timeout_s"], 6)
        rows = {r["tag"]: r for r in k.record()["rows"]}
        self.assertEqual(len(rows), 7)
        self.assertFalse(rows["g_b1_16384"]["within_limit"])
        self.assertTrue(rows["g_b1_1024"]["within_limit"])
        self.assertTrue(rows["g_b1_16384_r2"]["within_limit"])
        # and a pilot request past that timeout, its server alive, stops the pilot as a hang
        k = GKit({"rules": [{"match": GKit.m("g_b1_16384"), "times": 1, "do": "hang"}]})
        p = k.run(wrapper=wrap.replace("@T@", "3"), BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="g1",
                  BENCH_REQUEST_LIMITS="1024:600,16384:600,65536:600,130048:600", BENCH_ARMS="baseline")
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        h = json.loads((k.out / "HANG.json").read_text())
        self.assertEqual((h["tag"], h["timeout_s"], h["limit_s"]), ("g_b1_16384", 3, 600))
        self.assertNotIn("since_request_s", k.record()["hang"])


# --------------------------------------------------------------- crash class --
def xid(code, pid=None, t="2026-12-08T10:00:05+08:00"):
    who = f", pid={pid}, name=llama-server, channel 0x4, errorString x" if pid else ", GPU has fallen off the bus."
    return f"{t} host kernel: NVRM: Xid (PCI:0000:01:00): {code}{who}"


class TheCrashClass(unittest.TestCase):
    """Item 6: P, D and O from the kernel's Xid lines and the n - 4 checkpoint line."""

    def test_the_classes(self):
        m = runner_module()
        self.assertEqual(m.crash_class([109], False), "P")
        self.assertEqual(m.crash_class([109], True), "D")
        self.assertEqual(m.crash_class([13, 109], False), "O")
        self.assertEqual(m.crash_class([13, 109], True), "O")
        self.assertEqual(m.crash_class([], False), "O")
        self.assertEqual(m.crash_class([31], False), "O")
        self.assertEqual(m.crash_class(None, False), "O")

    def test_the_xid_lines_of_a_server(self):
        m = runner_module()
        import datetime
        t0 = datetime.datetime.fromisoformat("2026-12-08T10:00:00+08:00").timestamp()
        text = "\n".join([xid(109, 77), xid(109, 78), xid(79), xid(13, 77, "2026-12-08T09:00:00+08:00"),
                          "2026-12-08T10:00:06+08:00 host kernel: something else", xid(43, 77, "garbled")])
        got = m.xid_lines_for(text, 77, t0, t0 + 10)
        self.assertEqual(got, [xid(109, 77), xid(79), xid(43, 77, "garbled")])

    def crashed(self, **rule):
        k = GKit({"rules": [{"match": GKit.m("g_b1_65536"), "times": 1, "do": "crash", **rule}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_65536")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        (c,) = k.record()["crashed"]
        return c, k

    def test_p_d_and_o_from_the_server(self):
        c, k = self.crashed()
        self.assertEqual((c["class"], c["location"], c["n4_checkpoint"], c["xid_codes"]), ("P", "prefill", False, [109]))
        n = k.counts[k.m("g_b1_65536")]
        self.assertLess(c["last_batch_start"], n - 516)
        c, _ = self.crashed(n4=True)
        self.assertEqual((c["class"], c["location"], c["n4_checkpoint"]), ("D", "after n - 4", True))
        self.assertEqual(c["last_batch_start"], n - 4)
        c, _ = self.crashed(xid=[109, 13])
        self.assertEqual(c["class"], "O")
        c, _ = self.crashed(xid=[])
        self.assertEqual((c["class"], c["xid_codes"]), ("O", []))
        # an Xid of another process is not this server's; one naming no pid is
        c, _ = self.crashed(xid=[109], xid_pid="other")
        self.assertEqual((c["class"], c["xid_codes"]), ("O", []))
        c, _ = self.crashed(xid=[109], xid_pid="none")
        self.assertEqual(c["class"], "P")

    def test_an_xid_line_the_journal_writes_late_is_waited_for(self):
        k = GKit({"rules": [{"match": GKit.m("g_b1_65536"), "times": 1, "do": "crash", "xid_delay_s": 2}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_65536", BENCH_XID_WAIT_S="6")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        (c,) = k.record()["crashed"]
        self.assertEqual((c["class"], c["xid_codes"]), ("P", [109]))
        # the known negative: not waited for, the same crash reads as O
        k = GKit({"rules": [{"match": GKit.m("g_b1_65536"), "times": 1, "do": "crash", "xid_delay_s": 2}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_65536", BENCH_XID_WAIT_S="0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        (c,) = k.record()["crashed"]
        self.assertEqual((c["class"], c["xid_codes"]), ("O", []))
        self.assertTrue(wait_until(lambda: "109" in (k.state / "xid.log").read_text(), 10))

    def test_an_n_gen_line_without_the_checkpoint_still_reads_as_p(self):
        c, _ = self.crashed(n_gen=True)
        self.assertEqual((c["class"], c["location"]), ("P", "prefill"))

    def test_a_kernel_log_that_cannot_be_read_is_marked(self):
        k = GKit({"rules": [{"match": GKit.m("g_b1_65536"), "times": 1, "do": "crash"}]})
        p = k.run(BENCH_ONLY_TAGS="g_b1_65536", BENCH_KERNEL_LOG_CMD="false")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        (c,) = k.record()["crashed"]
        self.assertEqual((c["class"], c["kernel_log_read"], c["xid_lines"]), ("O", False, None))
        self.assertIn("exit 1", c["kernel_log_error"])


# ------------------------------------------------------------------ the pilot --
class TheLoadPilot(unittest.TestCase):
    """Items 5 and 11 under BENCH_LOAD_PILOT=on."""

    def pilot(self, conf=None, **env):
        k = GKit(conf)
        p = k.run(**{"BENCH_LOAD_PILOT": "on", "BENCH_PILOT_SET": "g1", "BENCH_ARMS": "baseline", **env})
        return k, p

    def test_four_p_crashed_attempts_do_not_stop_it_and_five_crashes_do_not_end_the_arm_run(self):
        k, p = self.pilot({"rules": [{"match": GKit.m("g_b1_1024"), "times": 4, "do": "crash"},
                                     {"match": GKit.m("g_b1_65536"), "times": 1, "do": "crash"}]})
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertFalse((k.out / "LOAD_STOPPED.json").exists())
        r = k.record()
        self.assertEqual(r["unanswered"], ["g_b1_1024"])
        self.assertEqual(r["left_for_retry"], [])
        self.assertEqual(len(r["crashed"]), 5)
        self.assertEqual({c["class"] for c in r["crashed"]}, {"P"})
        self.assertEqual(len(r["rows"]), 6)
        self.assertEqual(next(x for x in r["rows"] if x["tag"] == "g_b1_65536")["attempt"], 2)

    def test_four_o_crashes_none_a_load_failure_do_not_stop_it(self):
        k, p = self.pilot({"rules": [{"match": GKit.m("g_b1_1024"), "times": 4, "do": "crash", "xid": [13]}]})
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertFalse((k.out / "LOAD_STOPPED.json").exists())
        r = k.record()
        self.assertEqual(({c["class"] for c in r["crashed"]}, {c["load_failure"] for c in r["crashed"]}),
                         ({"O"}, {False}))

    def test_four_load_failures_stop_it(self):
        k, p = self.pilot({"starts": {str(i): "exit" for i in (1, 2, 3, 4)}})
        self.assertEqual(p.returncode, 5, p.stdout + p.stderr)
        s = json.loads((k.out / "LOAD_STOPPED.json").read_text())
        self.assertEqual((s["arm"], s["tag"]), ("baseline", "g_b1_1024"))
        self.assertEqual([a["load_failure"] for a in s["attempts"]], [True] * 4)
        self.assertEqual([a["attempt"] for a in s["attempts"]], [1, 2, 3, 4])
        self.assertEqual([a.get("kernel_log_read") for a in s["attempts"]], [True] * 4)
        for f in ("RUN_COMPLETE.json", "RUN_FAILED.json"):
            self.assertFalse((k.out / f).exists())
        self.assertEqual(k.bodies(), [])
        # each attempt says whether its kernel log was read
        k, p = self.pilot({"starts": {str(i): "exit" for i in (1, 2, 3, 4)}}, BENCH_KERNEL_LOG_CMD="false")
        self.assertEqual(p.returncode, 5, p.stdout + p.stderr)
        s = json.loads((k.out / "LOAD_STOPPED.json").read_text())
        self.assertEqual([a.get("kernel_log_read") for a in s["attempts"]], [False] * 4)

    def test_a_start_that_fails_with_an_xid_109_of_its_server_is_not_a_load_failure(self):
        k, p = self.pilot({"starts": {str(i): "xid" for i in (1, 2, 3, 4)}})
        self.assertFalse((k.out / "LOAD_STOPPED.json").exists(), p.stdout + p.stderr)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        r = k.record()
        self.assertEqual([(c["phase"], c["xid_codes"], c["load_failure"]) for c in r["crashed"]],
                         [("startup", [109], False)] * 4)
        self.assertEqual(r["unanswered"], ["g_b1_1024"])
        self.assertEqual(k.alive_fakes(), [])

    def test_one_load_failure_and_three_other_crashes_stop_it(self):
        k, p = self.pilot({"starts": {"1": "exit"},
                           "rules": [{"match": GKit.m("g_b1_1024"), "times": 3, "do": "crash"}]})
        self.assertEqual(p.returncode, 5, p.stdout + p.stderr)
        s = json.loads((k.out / "LOAD_STOPPED.json").read_text())
        self.assertEqual([a["load_failure"] for a in s["attempts"]], [True, False, False, False])
        self.assertEqual([a["class"] for a in s["attempts"]], ["O", "P", "P", "P"])

    def test_an_allocation_failure_is_a_margin_not_a_load_failure(self):
        k, p = self.pilot({"starts": {"1": "oom"}})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        (c,) = k.record()["crashed"]
        self.assertEqual((c["phase"], c["alloc_failure"], c["load_failure"], c["sent"], c["prompt_tokens_sent"]),
                         ("startup", True, False, False, 0))
        # and a load that fails without one is a load failure
        k, p = self.pilot({"starts": {"1": "exit"}})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        (c,) = k.record()["crashed"]
        self.assertEqual((c["alloc_failure"], c["load_failure"]), (False, True))

    def test_the_pilot_keeps_counts_and_prompt_time_only(self):
        k, p = self.pilot({"rules": [{"match": GKit.m("g_b1_65536"), "times": 1, "do": "crash"}]},
                          BENCH_ARMS="spec-mtpe-n1")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.record("spec-mtpe-n1")
        for row in r["rows"]:
            for f in ("predicted_ms", "wall_ms", "t_start", "t_end", "since_ready_s", "timings",
                      "predicted_per_second", "request_tok_s"):
                self.assertNotIn(f, row)
            for f in ("prompt_n", "usage_prompt_tokens", "expected_tokens", "prompt_ms", "batch_starts",
                      "checkpoints", "degrade_lines", "within_limit", "attempt", "server_instance",
                      "n_reasoning_chars"):
                self.assertIn(f, row)
            self.assertEqual(row["prompt_ms"], 12.5)
        for s in r["servers"]:
            for f in ("ready_s", "ready_perf", "t_start_unix", "wall_offset", "wall_offset_end"):
                self.assertNotIn(f, s)
        for c in r["crashed"]:
            for f in ("t_request_s", "since_ready_s"):
                self.assertNotIn(f, c)
        self.assertEqual(r["load_pilot"].get("peak_interval_s"), 0.5)
        self.assertNotIn("samples", r["load_pilot"])
        # each log is scrubbed once, after its facts are read: the count is the lines it lost
        self.assertEqual(len(r["servers"]), 2)
        for s in r["servers"]:
            self.assertGreater(s.get("server_log_lines_scrubbed") or 0, 0, s["server_log"])
        for lp in (k.out / "server_logs").glob("*.log"):
            text = lp.read_text()
            for gone in ("prompt processing", "n_gen =", "dur(b,g,a)", "tg = "):
                self.assertNotIn(gone, text, lp.name)
            self.assertIn("cached n_tokens", text)
            self.assertIn("created context checkpoint", text)
        allr = json.loads((k.out / "all_results.json").read_text())
        self.assertNotIn("predicted_ms", json.dumps(allr))

    def test_the_scrub_on_a_fixture(self):
        m = runner_module()
        t = scratch() / "log"
        t.write_text("0.01.000 I llama_context: n_ubatch              = 512\n"
                     "0.02.000 I slot   operator(): id  0 | task 0 | new prompt, n_ctx_slot = 1, n_keep = 0, "
                     "task.n_tokens = 41\n"
                     "0.02.100 I slot update_slots: id  0 | task 0 | prompt processing progress, n_tokens = 41, "
                     "batch.n_tokens = 41, progress = 1.000000\n"
                     "0.02.200 I slot init_sampler: id  0 | task 0 | init sampler, took 0.01 ms\n"
                     "0.03.000 I slot print_timing: id  0 | task 0 | n_gen =    390, tg = 129.38 t/s\n"
                     "0.03.100 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     85     85, "
                     "#gen drafts =     85, #acc drafts =    68, #gen tokens =     85, #acc tokens =    68, "
                     "dur(b,g,a) = 0.007, 82.188, 0.262 ms\n"
                     "0.03.200 I slot      release: id  0 | task 0 | stop processing: n_tokens = 431\n")
        n = m.g_scrub_pilot_log(t)
        text = t.read_text()
        self.assertEqual(n, 2)
        for gone in ("prompt processing", "n_gen", "tg =", "dur(b,g,a)", "0.03.100", "took 0.01 ms"):
            self.assertNotIn(gone, text)
        for kept in ("n_ubatch              = 512", "#acc tokens =    68", "stop processing"):
            self.assertIn(kept, text)
        row = m.g_pilot_row({"tag": "g_b1_1024", "predicted_ms": 5.0, "prompt_ms": 7.0, "wall_ms": 9.0,
                             "predicted_n": 3})
        self.assertNotIn("predicted_ms", row)
        self.assertNotIn("wall_ms", row)
        self.assertEqual(row["prompt_ms"], 7.0)


# ------------------------------------------------------------- the detectors --
class TheDetectorsFireBothWays(unittest.TestCase):
    """Item 8: a reused prefix, a batch start off the computed ones, a `Drafts may
    degrade` line inside a request and n_ubatch, each against a case that should not fire."""

    def test_the_expected_batch_starts(self):
        m = runner_module()
        sm = {"n_batch": 2048, "n_ubatch": 512, "checkpoint_offsets": [516, 4]}
        self.assertEqual(m.g_expected_batch_starts(960, 24, sm), [0, 24, 444, 956])
        n = 65532
        want = [0, 24] + [24 + 2048 * i for i in range(1, 40) if 24 + 2048 * i < n - 516] + [n - 516, n - 4]
        self.assertEqual(m.g_expected_batch_starts(n, 24, sm), want)
        self.assertEqual(m.g_expected_batch_starts(n, 24, {**sm, "checkpoint_offsets": [132, 4]})[-2], n - 132)

    def test_on_the_fake_servers_logs(self):
        tags = ("g_b1_1024", "g_b1_65536", "g_c1_16384", "g_c1_1024")
        k = GKit({"degrade_outside": True,
                  "rules": [{"match": GKit.m("g_b1_1024"), "times": 1, "do": "reuse"},
                            {"match": GKit.m("g_b1_65536"), "times": 1, "do": "batch_off"},
                            {"match": GKit.m("g_c1_16384"), "times": 1, "do": "degrade"}]})
        p = k.run(BENCH_ONLY_TAGS=",".join(tags), BENCH_ARMS="spec-mtpe-n1")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.record("spec-mtpe-n1")
        rows = {x["tag"]: x for x in r["rows"]}
        self.assertEqual({t: rows[t]["prompt_n_ok"] for t in tags},
                         {"g_b1_1024": False, "g_b1_65536": True, "g_c1_16384": True, "g_c1_1024": True})
        self.assertEqual(rows["g_b1_1024"]["prompt_n"], k.counts[k.m("g_b1_1024")] - 100)
        # a cached prefix shows in timings.prompt_n alone: usage.prompt_tokens counts the whole prompt
        self.assertEqual(rows["g_b1_1024"]["usage_prompt_tokens"], k.counts[k.m("g_b1_1024")])
        self.assertEqual({t: rows[t]["batch_starts_ok"] for t in tags},
                         {"g_b1_1024": True, "g_b1_65536": False, "g_c1_16384": True, "g_c1_1024": True})
        self.assertEqual({t: rows[t]["degrade_lines"] for t in tags},
                         {"g_b1_1024": 0, "g_b1_65536": 0, "g_c1_16384": 1, "g_c1_1024": 0})
        n = k.counts[k.m("g_c1_1024")]
        self.assertEqual(rows["g_c1_1024"]["checkpoints"], [24, n - 516, n - 4])
        f = r["servers"][0]["ctx_facts"]
        self.assertEqual((f["n_ubatch"], f["n_ubatch_ok"], f["n_ctx_seq"], f["n_ctx_seq_ok"], f["target_k_f16"]),
                         ([512, 512], True, [131072, 131072], True, True))
        k = GKit({"n_ubatch_log": 128})
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        f = k.record()["servers"][0]["ctx_facts"]
        self.assertEqual((f["n_ubatch"], f["n_ubatch_ok"]), ([128], False))


# ---------------------------------------------------------------- odd Williams --
def old_williams(arms, seed):
    """The even-n construction as it was before Phase G, copied here."""
    import random
    n = len(arms)
    first, lo, hi = [], 0, n - 1
    while lo <= hi:
        first.append(lo)
        lo += 1
        if lo <= hi:
            first.append(hi)
            hi -= 1
    rows = [[arms[(x + i) % n] for x in first] for i in range(n)]
    random.Random(seed).shuffle(rows)
    return rows


class OddWilliams(unittest.TestCase):
    """Item 9."""

    def test_three_arms_six_rows_each_ordered_pair_twice(self):
        m = runner_module()
        arms = ["baseline", "spec-mtpe-n1", "spec-mtpe-n2"]
        sched = m.williams_square(arms, 20261215)
        self.assertEqual(len(sched), 6)
        for row in sched:
            self.assertEqual(sorted(row), sorted(arms))
        pairs = {}
        for row in sched:
            for a, b in zip(row, row[1:]):
                pairs[(a, b)] = pairs.get((a, b), 0) + 1
        self.assertEqual(pairs, {(a, b): 2 for a in arms for b in arms if a != b})
        self.assertTrue(m.is_carryover_balanced(sched, arms))
        self.assertFalse(m.is_carryover_balanced(sched[:3], arms))
        with mock.patch.object(m, "SCHEDULE_SEED", 20261215):
            try:
                got = m.build_schedule(arms, 6, "williams")
            except SystemExit as e:
                self.fail(f"six blocks of three arms are refused: {e}")
            self.assertEqual(got, sched)
            with self.assertRaises(SystemExit):
                m.build_schedule(arms, 3, "williams")

    def test_an_even_square_is_as_it_was(self):
        m = runner_module()
        for arms in (["a", "b"], ["a", "b", "c", "d"], [f"x{i}" for i in range(10)]):
            for seed in (0, 20261213, 20261214):
                self.assertEqual(m.williams_square(arms, seed), old_williams(arms, seed))
                self.assertTrue(m.is_carryover_balanced(m.williams_square(arms, seed), arms))


# ---------------------------------------------------------- the driver is alive --
class TheDriverIsAlive(unittest.TestCase):
    """Item 14."""

    def test_check_driver(self):
        m = runner_module()
        self.assertIsNone(m.check_driver())        # this process
        p = subprocess.Popen(["true"])
        p.wait()
        with mock.patch.object(m, "DRIVER_PID", p.pid):
            with self.assertRaises(m.DriverGone):
                m.check_driver()
        z = subprocess.Popen(["true"])
        self.assertTrue(wait_until(lambda: Path(f"/proc/{z.pid}/stat").read_text().split(") ")[1][0] == "Z"))
        try:
            with mock.patch.object(m, "DRIVER_PID", z.pid):
                with self.assertRaises(m.DriverGone):
                    m.check_driver()
        finally:
            z.wait()
        with mock.patch.object(m, "DRIVER_PID", None):
            self.assertIsNone(m.check_driver())

    def test_a_driver_killed_outright_stops_the_runner_before_its_next_request(self):
        k = GKit({"rules": [{"match": GKit.m("g_b1_1024"), "times": 1, "do": "delay", "delay_s": 2}]})
        drv = subprocess.Popen(["sleep", "300"])
        with Adopted() as adopted:
            try:
                p = k.popen(BENCH_DRIVER_PID=str(drv.pid), BENCH_ONLY_TAGS="g_b1_1024,g_c1_16384,g_c1_1024")
                # the first measured request is in flight: the driver goes
                self.assertTrue(wait_until(lambda: len(k.bodies()) >= 2, 60))
                drv.kill()
                drv.wait()
                out, err = p.communicate(timeout=120)
            finally:
                with contextlib.suppress(ProcessLookupError):
                    drv.kill()
                drv.wait()
                k.stop_fakes(adopted)
        self.assertEqual(p.returncode, 6, out + err)
        self.assertIn("is gone", json.loads((k.out / "DRIVER_GONE.json").read_text())["reason"])
        self.assertEqual(len(k.bodies()), 2)
        self.assertEqual(k.alive_fakes(), [])
        self.assertFalse((k.out / "RUN_COMPLETE.json").exists())

    def test_a_driver_gone_before_a_server_starts_starts_none(self):
        # a model is never loaded for a driver that is gone: the check comes before the server, not only
        # before the warm-up's request
        k = GKit()
        drv = subprocess.Popen(["true"])
        drv.wait()
        p = k.run(BENCH_DRIVER_PID=str(drv.pid))
        self.assertEqual(p.returncode, 6, p.stdout + p.stderr)
        self.assertIn("is gone", json.loads((k.out / "DRIVER_GONE.json").read_text())["reason"])
        self.assertEqual(k.servers_started(), 0)
        self.assertEqual(k.bodies(), [])
        # the known negative: a driver that is there gets its server
        k = GKit()
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(k.servers_started(), 1)

    def stopped_pilot(self, rule: dict, stop) -> tuple[GKit, subprocess.Popen, str]:
        """A load pilot of spec-mtpe-n1, stopped by `stop(proc)` once its second
        request is in flight; (kit, process, console)."""
        k = GKit({"rules": [{"match": GKit.m("g_b1_16384"), "times": 1, **rule}]})
        drv = subprocess.Popen(["sleep", "300"])
        p = None
        with Adopted() as adopted:
            try:
                p = k.popen(BENCH_DRIVER_PID=str(drv.pid), BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="g1",
                            BENCH_ARMS="spec-mtpe-n1")
                self.assertTrue(wait_until(lambda: len(k.bodies()) >= 3, 60))
                stop(p, drv)
                out, err = p.communicate(timeout=120)
            finally:
                if p is not None and p.poll() is None:
                    p.kill()
                    p.communicate()
                with contextlib.suppress(ProcessLookupError):
                    drv.kill()
                drv.wait()
                k.stop_fakes(adopted)
        return k, p, out + err

    def assert_no_time(self, k: GKit, console: str) -> None:
        for gone in PILOT_GONE:
            self.assertNotIn(gone, console)
        logs = sorted((k.out / "server_logs").glob("*.log"))
        self.assertEqual(len(logs), 1)
        for lp in logs:
            log = lp.read_text()
            for gone in PILOT_GONE:
                self.assertNotIn(gone, log, lp.name)
            self.assertIn("scrubbed by the load pilot", log)
        self.assertEqual(k.alive_fakes(), [])

    def test_a_pilot_its_driver_left_keeps_no_time_in_its_log(self):
        def kill_driver(p, drv):
            drv.kill()
            drv.wait()
        k, p, console = self.stopped_pilot({"do": "delay", "delay_s": 2}, kill_driver)
        self.assertEqual(p.returncode, 6, console)
        self.assertTrue((k.out / "DRIVER_GONE.json").exists())
        self.assertEqual(len(k.bodies()), 3)
        self.assert_no_time(k, console)

    def test_a_pilot_ended_by_term_keeps_no_time_in_its_log(self):
        k, p, console = self.stopped_pilot({"do": "hang"}, lambda p, drv: p.send_signal(signal.SIGTERM))
        self.assertNotEqual(p.returncode, 0, console)
        self.assertIn("KeyboardInterrupt", console)
        self.assertEqual(len(k.bodies()), 3)
        self.assert_no_time(k, console)

    def test_a_run_without_the_variable_behaves_as_before(self):
        m = load_root_runner(phase_env("e1_20261207_065552"))
        self.assertIsNone(m.DRIVER_PID)
        self.assertIsNone(m.check_driver())
        self.assertEqual(m.arm_problems(["baseline", "spec-mtpe-n1"]), [])


# ------------------------------------------------------------------ the driver --
import tests.test_phase_d as TD                      # noqa: E402  the stub kit of bench/run_d.sh
import tests.test_prefill_replay as TR               # noqa: E402  the stub nvidia-settings of --zero-offsets

CORE = "[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels"
MEM = "[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels"
SET = [f"set {CORE}=0", f"set {MEM}=0"]
RESTORE = [f"restore {CORE}=100", f"restore {MEM}=800"]
REAL_SHA = "cc152802026602ead73b0b80b6c77d88157768287d64a9e5488436e77368824d"

PY_STUB = '''#!/bin/bash
case "$1" in
  -m) env | sort > "@STATE@/env_preflight"; exit 0 ;;
  -c) exec /usr/bin/python3 "$@" ;;
  bench/retest_runner.py) exec bash "@STATE@/../fake_runner.sh" ;;
  bench/quiet_host.py) exec /usr/bin/python3 "$@" --only-env "QWEN4_KIT=@STATE@" ;;
  # the preflight's refusal by name: the host's own llama-servers are not this test's
  bench/own_signal.py) if [ "$2" = --any-named ]; then [ -e "@STATE@/server_running" ] && { echo 1; exit 1; }; exit 0; fi ;;
  bench/g_prompts.py) echo "g_prompts $*" >> "@STATE@/gprompts.log"
    [ -e "@STATE@/gprompts_fail" ] && { echo "book-armadale__65536.json differs"; exit 1; }; echo "check: 32 prompts as the manifest"; exit 0 ;;
  bench/g_control.py) echo "g_control $*" >> "@STATE@/gcontrol.log"
    [ -e "@STATE@/gcontrol_real" ] && exec /usr/bin/python3 "$@"
    [ -e "@STATE@/gcontrol_fail" ] && { echo "the pilot stopped"; exit 1; }; echo "control passes"; exit 0 ;;
  bench/e_control.py|bench/f_control.py) [ "$2" = --retries ] && exit 0; echo "control passes"; exit 0 ;;
  analysis/g_report.py) echo "g_report $*" >> "@STATE@/greport.log"; cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
  analysis/d_report.py) cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
esac
exec /usr/bin/python3 "$@"
'''
G_RUNNER = '''#!/bin/bash
b=$(basename "$BENCH_OUT")
mode=$(cat "@STATE@/mode_$b" 2>/dev/null || echo complete)
echo "$b $mode" >> "@STATE@/runs.log"
env | sort > "@STATE@/env_$b"
[ -n "${BENCH_DRIVER_PID:-}" ] && tr '\\0' ' ' < "/proc/$BENCH_DRIVER_PID/cmdline" > "@STATE@/driver_$b" 2>/dev/null
mkdir -p "$BENCH_OUT"
case $mode in
  complete) echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
  failed) echo '{}' > "$BENCH_OUT/RUN_FAILED.json"; exit 1 ;;
  neither) exit 1 ;;
  gatefail) echo x > "$BENCH_OUT/CRASH_GATE_FAILED"; echo '{}' > "$BENCH_OUT/RUN_FAILED.json"; exit 3 ;;
  hang4) echo '{"tag": "g_b1_65536"}' > "$BENCH_OUT/HANG.json"; exit 4 ;;
  rc4) exit 4 ;;
  copyhang) cp "@STATE@/hang_src/HANG.json" "$BENCH_OUT/HANG.json"; cat "@STATE@/hang_src/console"; exit 4 ;;
  hangfile) echo '{"tag": "g_b1_65536"}' > "$BENCH_OUT/HANG.json"; echo '{}' > "$BENCH_OUT/RUN_FAILED.json"; exit 1 ;;
  load5) echo '{"tag": "g_b1_130048"}' > "$BENCH_OUT/LOAD_STOPPED.json"; exit 5 ;;
  loadfile) echo '{"tag": "g_b1_130048"}' > "$BENCH_OUT/LOAD_STOPPED.json"; echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
  sleep) trap 'echo TERM >> "@STATE@/runner_termed"; exit 143' TERM
         touch "@STATE@/runner_running"; while :; do sleep 0.2; done ;;
  # a server in a session of its own, as the runner's os.setsid gives it; on a
  # TERM the runner TERMs it and waits, then KILLs it, as stop_server does
  server) setsid "@STATE@/../fakebin/llama-server" server < /dev/null > /dev/null 2>&1 &
          for i in $(seq 1 100); do [ -s "@STATE@/server_pid" ] && break; sleep 0.1; done
          srv=$(cat "@STATE@/server_pid")
          # recorded, as the runner records each server it starts (BENCH_OWNED)
          python3 bench/own_signal.py --record "$BENCH_OWNED" server "$srv"
          trap 'echo TERM >> "@STATE@/runner_termed"; kill -TERM "$srv"
                for i in $(seq 1 100); do kill -0 "$srv" 2>/dev/null || exit 143; sleep 0.1; done
                echo KILL >> "@STATE@/server_killed"; kill -KILL "$srv"; exit 143' TERM
          touch "@STATE@/runner_running"; while :; do sleep 0.2; done ;;
esac
exit 0
'''
FAKE_SERVER = '''#!/bin/bash
# named llama-server, so the driver's cleanup can find it by name and environment
trap 'echo TERM >> "@STATE@/$1_termed"; exit 0' TERM
echo $$ > "@STATE@/$1_pid"
while :; do sleep 0.1; done
'''
# the nvidia-settings stub, at the restore: each fake server's state
SERVER_STATE = '''        if [ "$kind" = restore ] && [ -e "$S/record_server_state" ]; then
          for n in server other prefix; do
            [ -s "$S/${n}_pid" ] && ps -o stat= -p "$(cat "$S/${n}_pid")" >> "$S/${n}_state_at_restore"
          done
        fi
'''


def add_to_phase_g(reg: str, text: str) -> str:
    """The registration with `text` at the end of Phase G's section, where an
    addendum to Phase G goes: before the next phase's `## ` heading, or at the
    end of the file when Phase G is the last phase."""
    m = re.search(r"^## Phase G:.*?(?=^## |\Z)", reg, re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase G:` section"
    head, tail = reg[:m.end()], reg[m.end():]
    return head.rstrip("\n") + "\n" + text + ("\n" + tail if tail else "")


class DKit:
    """bench/run_d.sh in a repo copy, with the runner, the controls and the
    reports replaced by stubs, and sudo, nvidia-settings and nvidia-smi by
    tests.test_prefill_replay's stubs, which keep the offsets in a file."""

    def __init__(self):
        t = self.t = scratch()
        repo = self.repo = t / "repo"
        for f in ("bench/run_d.sh", "bench/gpu_state.sh", "bench/gpu_telemetry.sh", "bench/fetch_drafter.sh",
                  "bench/d_argv_check.py", "bench/retest_runner.py", "bench/pdeath_exec.py", "bench/own_signal.py",
                  "bench/vram_temp.py", "bench/e_control.py",
                  "bench/f_control.py", "bench/quiet_host.py", "bench/prompts/mt_bench_question.jsonl",
                  "bench/g_sources.json", "analysis/d_report.py", "analysis/a_report.py"):
            (repo / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, repo / f)
        self.sha, _ = write_prompts(repo)
        reg = (ROOT / "PREREGISTRATION.md").read_text()
        assert reg.count(REAL_SHA) == 1
        # the memory fallback's lines (`-c N` and a sha256 on one line) are each test's own
        reg = "".join(x for x in reg.splitlines(keepends=True)
                      if not re.search(r"`-c \d+`.*`[0-9a-f]{64}`", x))
        (repo / "PREREGISTRATION.md").write_text(reg.replace(REAL_SHA, self.sha))
        src = (repo / "bench" / "run_d.sh").read_text()
        for old, new in (("/proc/loadavg", str(t / "loadavg")), ("OBS_TIMEOUT=60\n", "OBS_TIMEOUT=5\n")):
            assert src.count(old) >= 1, old
            src = src.replace(old, new)
        (repo / "bench" / "run_d.sh").write_text(src)
        (t / "loadavg").write_text("0.10 0.10 0.10 1/1 1\n")
        models = repo / "models" / "UD-IQ4_XS"
        models.mkdir(parents=True)
        for name, (size, sha) in TD.D.registered_target().items():
            with open(models / name, "wb") as fh:
                fh.truncate(size)
            (models / f"{name}.sha256ok").write_text(f"{sha}  UD-IQ4_XS/{name}\n")
        dr = repo / "models" / "drafter"
        dr.mkdir()
        with open(dr / TD.D.DRAFT_NAME, "wb") as fh:
            fh.truncate(TD.D.DRAFT_BYTES)
        (dr / f"{TD.D.DRAFT_NAME}.sha256ok").write_text(f"{TD.D.DRAFT_SHA256}  {TD.D.DRAFT_NAME}\n")
        srv = repo / "llama.cpp" / "build" / "bin"
        srv.mkdir(parents=True)
        (srv / "llama-server").write_text('#!/bin/bash\necho "version: 1 (build 1, commit a274a3948)"\n')
        (srv / "llama-server").chmod(0o755)
        self.state = t / "state"
        self.state.mkdir()
        self.bin = t / "bin"
        self.bin.mkdir()
        runner_glob = f"{repo}/results/*/.pids/runner {repo}/results/pilot/*/.pids/runner"
        stubs = {k: TD.STUB[k] for k in ("taskset", "chrt", "ss", "pgrep")}
        stubs.update({"python3": PY_STUB, "sudo": TR.SUDO_STUB, "nvidia-settings": TR.NVS_STUB,
                      "nvidia-smi": TR.NVSMI_STUB})
        for k, v in stubs.items():
            v = v.replace("@REPO@/results/diag/*/.pids/replay", runner_glob)
            (self.bin / k).write_text(v.replace("@STATE@", str(self.state)).replace("@BIN@", str(self.bin))
                                      .replace("@REPO@", str(repo)))
            (self.bin / k).chmod(0o755)
        stubs_shadow(self.bin, ("sudo", "nvidia-smi", "nvidia-settings", "python3"))
        (t / "fake_runner.sh").write_text(G_RUNNER.replace("@STATE@", str(self.state)))
        (t / "home" / ".claude").mkdir(parents=True)
        (t / "home" / ".claude" / "settings.json").write_text('{"idleCompaction": false}')
        # the model files are sparse and tens of GB long: git never reads them
        (repo / ".gitignore").write_text("models/\nllama.cpp/\nresults/\n")
        g = ["git", "-C", str(repo)]
        subprocess.run([*g, "init", "-q"], check=True)
        subprocess.run([*g, "add", "-A"], check=True)
        subprocess.run([*g, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "kit"],
                       check=True)
        (repo / "results" / "pilot" / "gload_20000101_000000").mkdir(parents=True)

    def env(self, **env) -> dict:
        # the driver's mktemp writes under the kit, so a run whose cleanup a mutation broke leaves nothing in /tmp
        (self.t / "tmp").mkdir(exist_ok=True)
        e = {"HOME": str(self.t / "home"), "PATH": f"{self.bin}:/usr/bin:/bin", "TMPDIR": str(self.t / "tmp"), **env}
        return {k: v for k, v in e.items() if v is not None}

    def runs(self) -> list[Path]:
        return sorted(p for p in (*self.repo.glob("results/*_*"), *self.repo.glob("results/pilot/*"))
                      if not p.name.endswith("_20000101_000000") and p.is_dir())

    def assigns(self) -> list[str]:
        f = self.state / "nvs_assign.log"
        return f.read_text().splitlines() if f.exists() else []

    def offsets(self) -> str:
        f = self.state / "offsets"
        return f.read_text().strip() if f.exists() else "100 800"

    def runner_env(self, d: str) -> dict:
        f = self.state / f"env_{d}"
        return dict(x.split("=", 1) for x in f.read_text().splitlines() if "=" in x) if f.exists() else {}

    def runs_log(self) -> str:
        f = self.state / "runs.log"
        return f.read_text() if f.exists() else ""


class TheDriverZeroesTheOffsets(unittest.TestCase):
    """bench/run_d.sh item 7, with tests.test_prefill_replay.TheZeroedOffsets's cases carried over.
    tests.test_phase_h runs the cases that name no run's own settings for h1 and load-h1 (RUN, PILOT,
    PILOT_DIR and KIT, below)."""

    limit = 240
    RUN, PILOT, PILOT_DIR = "g1", "load-g1", "g1"

    def kit(self) -> "DKit":
        return DKit()

    def drive(self, k: DKit, modes=None, retries=None, on_start=None, stderr=subprocess.PIPE,
              stdout=subprocess.PIPE, keep=(), **env):
        for d, mode in (modes or {}).items():
            (k.state / f"mode_{d}").write_text(mode)
        for n, text in (retries or {}).items():
            (k.state / f"retries_{n}").write_text(text)
        env = {"D_RUN": getattr(self, "RUN", "g1"), **env}
        # whatever the driver leaves, a sampler in a session of its own or an orphaned server, becomes this
        # process's child and is stopped from here, its command line kept in self.drive_stopped; a process
        # the test started itself meanwhile and put in `keep` is its own to end. Asserted after the stop,
        # so that a failure inside is the one reported.
        with Adopted(keep=keep) as adopted:
            try:
                p = TR.run_bounded(["bash", str(k.repo / "bench" / "run_d.sh")], k.env(**env), self.limit,
                                   on_start, stderr=stderr, stdout=stdout)
            finally:
                self.drive_stopped, rest = adopted.stop()
        left = TR.outlived(adopted, k.repo / "results")
        if p is None:
            self.fail(f"the driver did not finish within {self.limit} s")
        self.assertEqual(rest, [], "processes the driver started are still running")
        self.assertEqual(left, [], "the GPU sampler outlived the driver")
        runs = k.runs()
        return p, (runs[0] if runs else None)

    def restored(self, k, p, out):
        self.assertEqual(k.offsets(), "100 800")
        self.assertFalse((out / "OFFSETS_NOT_RESTORED").exists())
        rec = (out / "offsets.txt").read_text()
        self.assertIn("restored: nvidia-settings -a 100, 800 exited 0 and read back '100 800'", rec)
        self.assertIn("bench/gpu_state.sh --expect passed after the restore", rec)
        self.assertIn("graphics_clock_offset=100", (out / "gpu_state_after_restore.txt").read_text())
        if p.stderr is not None:
            self.assertNotIn("WARNING", p.stderr)
        self.assertFalse((k.repo / ".gpu-in-use.lock").exists())

    def not_restored(self, k, p, out, why, head="WARNING: the clock offsets were NOT restored to +100 / +800: "):
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn(head, p.stderr)
        text = (out / "OFFSETS_NOT_RESTORED").read_text()
        self.assertIn(why, text)
        self.assertIn(f"sudo env DISPLAY=:0 nvidia-settings -c :0 -a '{CORE}=100' -a '{MEM}=800'", text)
        self.assertIn("RESTORE FAILED", (out / "offsets.txt").read_text())
        self.assertFalse((out / "RUN_COMPLETE").exists())

    def nothing_ran(self, k, p, out):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        self.assertEqual(k.runs_log(), "")
        self.assertFalse((k.repo / ".gpu-in-use.lock").exists())

    def term_when_running(self, k, sig=signal.SIGTERM):
        def go(proc):
            wait_until(lambda: (k.state / "runner_running").exists(), 120)
            proc.send_signal(sig)
        return go

    def test_g1_is_zeroed_its_gate_is_the_zeroed_check_and_the_offsets_are_restored(self):
        k = self.kit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")    # read from the card, not assumed
        p, out = self.drive(k, retries={"1": "spec-mtpe-n1 2 g_b1_1024,g_c1_65536\n", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("g1_"))
        self.assertEqual(k.assigns(), SET + RESTORE)
        self.restored(k, p, out)
        gate = "bash bench/gpu_state.sh --expect-zeroed 2105,9501"
        for d in ("sq1", "retry_spec-mtpe-n1_rep2"):
            e = k.runner_env(d)
            # both reach the runner, on its env -i line, and the pid is this driver's
            self.assertEqual(e.get("BENCH_CRASH_GATE"), gate, d)
            self.assertRegex(e.get("BENCH_DRIVER_PID", ""), r"^[0-9]+$", d)
            self.assertIn("bench/run_d.sh", (k.state / f"driver_{d}").read_text(), d)
            for kv in ("BENCH_PROMPTS=longctx", "BENCH_CTX=131072", "BENCH_KV=f16", "BENCH_RESUME=on",
                       "BENCH_REQUEST_LIMITS=1024:120,16384:120,65536:180,130048:300",
                       f"BENCH_PROMPT_MANIFEST_SHA={k.sha}", f"BENCH_SERVER_EXTRA={EXTRA}"):
                key, _, v = kv.partition("=")
                self.assertEqual(e.get(key), v, (d, key))
        sq = k.runner_env("sq1")
        self.assertEqual((sq["BENCH_ARMS"], sq["BENCH_REPEATS"], sq["BENCH_ORDER"], sq["BENCH_SCHEDULE_SEED"]),
                         ("baseline,spec-mtpe-n1,spec-mtpe-n2", "6", "williams", "20261215"))
        rt = k.runner_env("retry_spec-mtpe-n1_rep2")
        self.assertEqual(tuple(rt.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_ONLY_TAGS",
                                                   "BENCH_BLOCK")),
                         ("spec-mtpe-n1", "1", "cyclic", "g_b1_1024,g_c1_65536", "2"))
        self.assertEqual((k.state / "greport.log").read_text().split("\n")[:2],
                         [f"g_report analysis/g_report.py --retries 1 {out}",
                          f"g_report analysis/g_report.py --retries 2 {out}"])
        self.assertIn(f"--require {k.repo}/results/pilot/gload_20000101_000000", (k.state / "gcontrol.log").read_text())
        self.assertIn("--ctx 131072", (k.state / "gcontrol.log").read_text())
        self.assertIn("check --offline", (k.state / "gprompts.log").read_text())
        envtxt = (out / "env.txt").read_text()
        self.assertIn("offsets_zeroed: yes", envtxt)
        self.assertIn(f"crash gate and every check of the card in the run: {gate}", envtxt)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            st = (out / f).read_text()
            self.assertIn("graphics_clock_offset=0\nmemory_transfer_rate_offset=0\n", st, f)
            self.assertIn("clocks_max_graphics_mhz=2105\nclocks_max_memory_mhz=9501\n", st, f)
        self.assertIn("graphics_clock_offset=100", (out / "gpu_state.txt").read_text())
        rec = (out / "offsets.txt").read_text()
        for line in ("checked before the change", "read back '0 0'", "graphics 2105 MHz, memory 9501 MHz",
                     "--expect-zeroed 2105,9501 passed"):
            self.assertIn(line, rec)
        # a registered run's lines carry their time
        self.assertTrue(all(re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", x) for x in rec.splitlines()))
        # the preflight's unit tests ran without either
        pre = (k.state / "env_preflight").read_text()
        self.assertNotIn("BENCH_DRIVER_PID", pre)
        self.assertNotIn("--expect-zeroed", pre)

    def test_the_load_pilot_is_zeroed_and_its_record_has_no_clock_time(self):
        k = self.kit()
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-g1")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue(out.name.startswith("gload_"))
        self.assertEqual(k.assigns(), SET + RESTORE)
        self.restored(k, p, out)
        e = k.runner_env("g1")
        for kv in ("BENCH_ARMS=baseline,spec-mtpe-n1,spec-mtpe-n2", "BENCH_REPEATS=1", "BENCH_ORDER=cyclic",
                   "BENCH_LOAD_PILOT=on", "BENCH_PILOT_SET=g1", "BENCH_PROMPTS=longctx", "BENCH_KV=f16",
                   "BENCH_RESUME=on", "BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2120,9751"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        self.assertIn("BENCH_DRIVER_PID", e)
        self.assertFalse((out / "telemetry.csv").exists())
        self.assertFalse((k.state / "gcontrol.log").exists())
        rec = (out / "offsets.txt").read_text()
        self.assertIn("read back '0 0'", rec)
        self.assertIn("restored:", rec)
        self.assertNotRegex(rec, r"\d\d:\d\d:\d\d")
        self.assertNotRegex(rec, r"\d{4}-\d\d-\d\d")

    def test_a_booted_gate_would_have_stopped_it(self):
        # the control for the two tests above: zeroed, --expect fails and --expect-zeroed passes
        k = self.kit()
        e = k.env()

        def state(*args):
            return subprocess.run(["bash", str(k.repo / "bench" / "gpu_state.sh"), *args], env=e,
                                  capture_output=True, text=True, timeout=30).returncode
        self.assertEqual((state("--expect"), state("--expect-zeroed", "2120,9751")), (0, 1))
        (k.state / "offsets").write_text("0 0\n")
        self.assertEqual((state("--expect"), state("--expect-zeroed", "2120,9751")), (1, 0))

    def test_a_runner_that_fails_mid_run_restores(self):
        for mode, why in (("neither", "wrote neither RUN_COMPLETE.json nor RUN_FAILED.json"),
                          ("gatefail", "--expect-zeroed 2120,9751 failed after a crash")):
            k = self.kit()
            p, out = self.drive(k, modes={"sq1": mode})
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn(why, p.stderr)
            self.assertIn(why, (out / "STOPPED.txt").read_text())
            self.assertEqual(k.assigns(), SET + RESTORE, mode)
            self.restored(k, p, out)
            self.assertFalse((out / "RUN_COMPLETE").exists())

    def test_a_hang_or_a_stopped_pilot_stops_the_run_before_the_end_markers(self):
        pilot = {"D_RUN": None, "D_PILOT": self.PILOT}
        for mode, env, why in (("hang4", {}, "hang: sq1"), ("rc4", {}, "hang: sq1"), ("hangfile", {}, "hang: sq1"),
                               ("load5", pilot, f"load failure: {self.PILOT_DIR}"),
                               ("loadfile", pilot, f"load failure: {self.PILOT_DIR}")):
            k = self.kit()
            d = self.PILOT_DIR if env else "sq1"
            p, out = self.drive(k, modes={d: mode}, **env)
            self.assertEqual(p.returncode, 2, (mode, p.stderr))
            self.assertIn(why, p.stderr, mode)
            self.assertIn(why, (out / "STOPPED.txt").read_text(), mode)
            self.assertFalse((out / "RUN_COMPLETE").exists(), mode)
            self.assertEqual(k.assigns(), SET + RESTORE, mode)
            self.restored(k, p, out)
            self.assertNotIn("retry", k.runs_log(), mode)

    def test_a_retry_line_that_is_not_arm_block_tags_of_this_run_stops_the_run(self):
        for line in ("spec-ext-n4 2 g_b1_1024",              # an arm this run does not have
                     "spec-mtpe-n1 x g_b1_1024",             # a block that is not a number
                     "spec-mtpe-n1 2 g_b1_1024;touch_x",     # tags that are not tags
                     "spec-mtpe-n1 2"):                      # no tags
            k = self.kit()
            p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
            why = f"retries_1.txt holds a line that is not ARM BLOCK TAGS of this run: '{line}"
            self.assertEqual(p.returncode, 2, (line, p.stderr))
            self.assertIn(why, p.stderr, line)
            self.assertIn(why, (out / "STOPPED.txt").read_text(), line)
            self.assertNotIn("retry", k.runs_log(), line)
            self.assertFalse((out / "RUN_COMPLETE").exists(), line)
            self.assertEqual(k.assigns(), SET + RESTORE, line)
            self.restored(k, p, out)
        # the known negative: a line of this run is run
        k = self.kit()
        p, out = self.drive(k, retries={"1": "spec-mtpe-n1 2 g_b1_1024,g_c1_65536\n", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("retry_spec-mtpe-n1_rep2 complete", k.runs_log())

    def test_a_pilots_hang_reaches_stopped_txt_and_the_console_without_its_times(self):
        # the runner's own HANG.json and console, from a pilot whose request hung, through the driver
        hk, hp = pilot_hang(self)
        k = self.kit()
        (k.state / "hang_src").mkdir()
        shutil.copy(hk.out / "HANG.json", k.state / "hang_src" / "HANG.json")
        (k.state / "hang_src" / "console").write_text(hp.stdout + hp.stderr)
        p, out = self.drive(k, modes={"g1": "copyhang"}, D_RUN=None, D_PILOT="load-g1")
        self.assertEqual(p.returncode, 2, p.stderr)
        stopped = (out / "STOPPED.txt").read_text()
        self.assertIn("hang: g1", stopped)
        self.assertIn('"tag": "g_b1_65536"', stopped)
        console = (out / "g1.console").read_text()
        self.assertIn("HANG: unanswered after 3 s", console)
        for gone in PILOT_GONE:
            for name, text in (("STOPPED.txt", stopped), ("g1.console", console), ("stderr", p.stderr)):
                self.assertNotIn(gone, text, name)
        self.restored(k, p, out)
        # the known positive: a run's HANG.json keeps its times, and they reach STOPPED.txt the same way
        hk = GKit({"rules": [{"match": GKit.m("g_c1_16384"), "times": 1, "do": "hang"}]})
        hp = hk.run(BENCH_ONLY_TAGS="g_c1_16384", BENCH_REQUEST_LIMITS=TheHang.LIM)
        self.assertEqual(hp.returncode, 4, hp.stdout + hp.stderr)
        k = self.kit()
        (k.state / "hang_src").mkdir()
        shutil.copy(hk.out / "HANG.json", k.state / "hang_src" / "HANG.json")
        (k.state / "hang_src" / "console").write_text(hp.stdout + hp.stderr)
        p, out = self.drive(k, modes={"sq1": "copyhang"})
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("since_request_s", (out / "STOPPED.txt").read_text())

    def test_a_signal_restores(self):
        for sig, code in ((signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, 129)):
            k = self.kit()
            p, out = self.drive(k, modes={"sq1": "sleep"}, on_start=self.term_when_running(k, sig))
            self.assertEqual(p.returncode, code, p.stderr)
            self.assertEqual(k.assigns(), SET + RESTORE, sig)
            self.restored(k, p, out)
            self.assertIn(f"stopped by signal {sig.name}", (out / "STOPPED.txt").read_text())
            self.assertFalse((out / "RUN_COMPLETE").exists())

    def test_the_runner_is_stopped_before_the_restore_and_ended_after_it(self):
        k = self.kit()
        (k.state / "record_replay_state").write_text("")
        p, out = self.drive(k, modes={"sq1": "sleep"}, on_start=self.term_when_running(k))
        self.assertEqual(p.returncode, 143, p.stderr)
        seen = k.state / "replay_state_at_restore"
        states = seen.read_text().split() if seen.exists() else []
        self.assertTrue(states, "no runner process was seen at the restore")
        self.assertTrue(all(x.startswith("T") for x in states), states)
        self.assertEqual((k.state / "runner_termed").read_text().strip(), "TERM")
        self.assertEqual(k.assigns(), SET + RESTORE)
        self.restored(k, p, out)

    def test_the_runners_server_is_stopped_before_the_restore_and_another_runs_server_is_not(self):
        k = self.kit()
        fb = k.t / "fakebin"
        fb.mkdir()
        (fb / "llama-server").write_text(FAKE_SERVER.replace("@STATE@", str(k.state)))
        (fb / "llama-server").chmod(0o755)
        nvs = k.bin / "nvidia-settings"
        text = nvs.read_text()
        anchor = '        if [ "$kind" = restore ] && [ -e "$S/record_replay_state" ]; then\n'
        self.assertEqual(text.count(anchor), 1)
        nvs.write_text(text.replace(anchor, SERVER_STATE + anchor))
        (k.state / "record_server_state").write_text("")
        # another run's server, by the same name: its BENCH_OUT is under another run's directory
        other = subprocess.Popen([str(fb / "llama-server"), "other"], start_new_session=True,
                                 env={"PATH": "/usr/bin:/bin",
                                      "BENCH_OUT": str(k.repo / "results" / "g1_20000101_000000" / "sq1")},
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pids = []
        prefix = []
        keep: list[int] = []

        def start_prefix_then_term(proc):
            # a server whose BENCH_OUT shares this run's directory name as a prefix:
            # only the "/" after $OUT keeps it out of the match
            def run_dir():
                found = [d for d in (k.repo / "results").glob(f"{self.RUN}_*") if d.name != "g1_20000101_000000"]
                return found[0] if found else None
            wait_until(lambda: run_dir() is not None, 120)
            prefix.append(subprocess.Popen(
                [str(fb / "llama-server"), "prefix"], start_new_session=True,
                env={"PATH": "/usr/bin:/bin", "BENCH_OUT": str(run_dir()) + "x/sq1"},
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            keep.append(prefix[0].pid)
            wait_until(lambda: (k.state / "prefix_pid").exists(), 30)
            self.term_when_running(k)(proc)
        try:
            self.assertTrue(wait_until(lambda: (k.state / "other_pid").exists(), 30))
            p, out = self.drive(k, modes={"sq1": "server"}, on_start=start_prefix_then_term, keep=keep)
            if (k.state / "server_pid").exists():
                pids.append(int((k.state / "server_pid").read_text()))
            self.assertEqual(p.returncode, 143, p.stderr)
            seen = (k.state / "server_state_at_restore")
            states = seen.read_text().split() if seen.exists() else []
            self.assertTrue(states, "no server was seen at the restore")
            self.assertTrue(all(x.startswith("T") for x in states), states)
            # continued once the runner had its TERM: the server acted on the runner's, not on a KILL
            self.assertFalse((k.state / "server_killed").exists(), "the server was left stopped until its KILL")
            self.assertTrue((k.state / "server_termed").exists(), "the server never acted on a TERM")
            self.assertEqual((k.state / "server_termed").read_text().strip(), "TERM")

            def running(pid: int) -> bool:
                try:
                    return Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] != "Z"
                except (OSError, IndexError):
                    return False
            self.assertFalse(running(pids[0]), "the server outlived the driver")
            # the known negative: the other run's server ran on, untouched
            states = (k.state / "other_state_at_restore").read_text().split()
            self.assertTrue(states and not any(x.startswith("T") for x in states), states)
            self.assertIsNone(other.poll())
            self.assertFalse((k.state / "other_termed").exists())
            # and the server whose BENCH_OUT only starts with this run's directory name
            states = (k.state / "prefix_state_at_restore").read_text().split()
            self.assertTrue(states and not any(x.startswith("T") for x in states), states)
            self.assertIsNone(prefix[0].poll())
            self.assertFalse((k.state / "prefix_termed").exists())
            self.assertEqual(k.assigns(), SET + RESTORE)
            self.restored(k, p, out)
        finally:
            # the test's own two servers, each by its group, its loop's sleep with it, before it is reaped
            # (so the group's id is still its own); the run's server, drive stopped from below
            for q in [other, *prefix]:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(q.pid, signal.SIGKILL)
                q.wait()

    def test_an_interrupt_during_the_set_still_restores(self):
        k = self.kit()
        (k.state / "nvs_set_slow").write_text("")

        def term_while_setting(proc):
            wait_until(lambda: (k.state / "setting").exists(), 120)
            proc.send_signal(signal.SIGTERM)
        p, out = self.drive(k, on_start=term_while_setting)
        self.assertEqual(p.returncode, 143, p.stderr)
        self.assertEqual(k.assigns(), SET + RESTORE)
        self.restored(k, p, out)
        self.assertEqual(k.runs_log(), "")

    def test_a_set_that_fails_or_does_not_read_back_0_0_restores_and_starts_nothing(self):
        for setup, why, assigned in (("nvs_set_fails", "nvidia-settings -a 0, 0 failed", SET[:1] + RESTORE),
                                     ("nvs_set_ignored", "the offsets read back '100 800' after they were set to 0",
                                      SET + RESTORE),
                                     ("nvs_set_half", "the offsets read back '0 800' after they were set to 0, "
                                                      "not '0 0'", SET + RESTORE)):
            k = self.kit()
            (k.state / setup).write_text("")
            p, out = self.drive(k)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn(why, p.stderr, setup)
            self.assertIn(why, (out / "STOPPED.txt").read_text(), setup)
            self.assertEqual(k.assigns(), assigned, setup)
            self.restored(k, p, out)
            self.assertEqual(k.runs_log(), "", setup)
            self.assertFalse((out / "telemetry.csv").exists(), setup)

    def test_a_restore_that_fails_exits_3(self):
        cases = (("nvs_restore_fails", "failed three times (last exit 1, read back '0 0')", RESTORE[:1] * 3, "0 0",
                  None),
                 ("nvs_restore_ignored", "the offsets read back '0 0' after three restores, not '100 800'",
                  RESTORE * 3, "0 0", None),
                 ("nvs_restore_half", "the offsets read back '100 0' after three restores, not '100 800'",
                  RESTORE * 3, "100 0", None),
                 ("nvs_restore_exits_1", "on the last of three tries nvidia-settings -a 100, 800 exited 1, "
                                         "although the offsets read back '100 800'", RESTORE * 3, "100 800",
                  "WARNING: the clock offsets read back +100 / +800, but the restore is not confirmed: "),
                 ("nvs_restore_breaks_fan", "bench/gpu_state.sh --expect failed after the restore: ", RESTORE,
                  "100 800", "WARNING: the clock offsets read back +100 / +800, but bench/gpu_state.sh --expect "
                             "failed after the restore, not as expected: fan_control_state=1 (want 0)\n"),
                 ("nvs_restore_breaks_power", "bench/gpu_state.sh --expect failed after the restore: ", RESTORE,
                  "100 800", "WARNING: the clock offsets read back +100 / +800, but bench/gpu_state.sh --expect "
                             "failed after the restore, not as expected: power_limit_w=450 (want 420)\n"))
        for setup, why, restores, left, head in cases:
            k = self.kit()
            (k.state / setup).write_text("")
            p, out = self.drive(k)
            if head:
                self.not_restored(k, p, out, why, head=head)
                self.assertNotIn("NOT restored", p.stderr, setup)
            else:
                self.not_restored(k, p, out, why)
            self.assertEqual(k.assigns(), SET + restores, setup)
            self.assertEqual(k.offsets(), left, setup)
            # the run itself finished; the failed restore takes its RUN_COMPLETE away
            self.assertIn("sq1 complete", k.runs_log(), setup)

    def dead_pipe(self, k, which: str, **kw):
        r, w = os.pipe()
        os.close(r)
        try:
            return self.drive(k, **{which: w}, **kw)
        finally:
            os.close(w)

    def test_a_stderr_or_stdout_without_a_reader_still_restores(self):
        k = self.kit()
        (k.state / "nvs_restore_fails").write_text("")
        p, out = self.dead_pipe(k, "stderr")
        self.assertEqual(p.returncode, 3, p.stdout)
        self.assertTrue((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertFalse((out / "RUN_COMPLETE").exists())
        self.assertFalse((k.repo / ".gpu-in-use.lock").exists())
        self.assertTrue((out / "kernel.log").exists())
        self.assertIn("-i 0 -pl 420", (k.state / "smi.log").read_text().splitlines())
        k = self.kit()
        p, out = self.dead_pipe(k, "stdout")
        self.assertEqual(p.returncode, 141, p.stderr)
        self.assertIn("stopped by signal SIGPIPE", (out / "STOPPED.txt").read_text())
        self.assertEqual(k.assigns(), SET + RESTORE)
        self.assertEqual(k.offsets(), "100 800")
        self.assertFalse((out / "OFFSETS_NOT_RESTORED").exists())
        k = self.kit()
        (k.state / "nvs_restore_fails").write_text("")
        p, out = self.dead_pipe(k, "stdout")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertTrue((out / "OFFSETS_NOT_RESTORED").exists())

    def test_a_signal_with_stderr_on_a_pipe_without_a_reader_exits_as_a_signal(self):
        k = self.kit()
        p, out = self.dead_pipe(k, "stderr", modes={"sq1": "sleep"},
                                on_start=self.term_when_running(k, signal.SIGINT))
        self.assertEqual(p.returncode, 130, p.stdout)
        self.assertIn("stopped by signal SIGINT", (out / "STOPPED.txt").read_text())
        self.assertEqual(k.assigns(), SET + RESTORE)
        self.assertEqual(k.offsets(), "100 800")
        self.assertFalse((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertFalse((k.repo / ".gpu-in-use.lock").exists())

    def test_a_stop_with_stderr_on_a_pipe_without_a_reader_still_says_why(self):
        # die ignores PIPE before its message: the reason reaches STOPPED.txt and the exit is die's 2
        k = self.kit()
        p, out = self.dead_pipe(k, "stderr", modes={"sq1": "hang4"})
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn("hang: sq1", (out / "STOPPED.txt").read_text())
        self.assertEqual(k.assigns(), SET + RESTORE)
        self.assertEqual(k.offsets(), "100 800")

    def test_nothing_is_changed_unless_100_800_is_read_first(self):
        for setup, content, text in (("nvs_query_fails", "", "reads the offsets as '', not '100 800'; nothing was changed"),
                                     ("offsets", "50 800\n", "reads the offsets as '50 800', not '100 800'"),
                                     ("offsets", "0 0\n", "reads the offsets as '0 0', not '100 800'"),
                                     ("fan_bad", "", "not the one every phase ran in (before the run)")):
            k = self.kit()
            (k.state / setup).write_text(content)
            for env in ({}, {"D_RUN": None, "D_PILOT": self.PILOT}):
                p, out = self.drive(k, **env)
                self.assertIn(text, p.stderr, setup)
                self.nothing_ran(k, p, out)

    def test_no_other_run_assigns_the_offsets(self):
        for env in ({"D_RUN": "d1"}, {"D_RUN": "d2"}, {"D_RUN": "d3"}, {"D_RUN": "e1"}, {"D_RUN": "f1"},
                    {"D_RUN": None, "D_PILOT": "load"}, {"D_RUN": None, "D_PILOT": "load-e1"},
                    {"D_RUN": None, "D_PILOT": "load-f1"}):
            k = self.kit()
            for d in ("results/pilot/eload_20000101_000000", "results/pilot/fload_20000101_000000"):
                (k.repo / d).mkdir(parents=True)
            p, out = self.drive(k, retries={"1": "", "2": ""}, **env)
            self.assertEqual(p.returncode, 0, (env, p.stderr))
            self.assertTrue((out / "RUN_COMPLETE").exists(), env)
            self.assertEqual(k.assigns(), [], env)
            self.assertFalse((out / "offsets.txt").exists(), env)
            self.assertIn("offsets_zeroed: no", (out / "env.txt").read_text())
            for f in k.state.glob("env_*"):
                if f.name == "env_preflight":
                    continue
                e = dict(x.split("=", 1) for x in f.read_text().splitlines() if "=" in x)
                self.assertEqual(e.get("BENCH_CRASH_GATE"), "bash bench/gpu_state.sh --expect", (env, f.name))
                self.assertNotIn("BENCH_DRIVER_PID", e, (env, f.name))
                self.assertNotEqual(e.get("BENCH_PROMPTS"), "longctx", (env, f.name))
            self.assertNotIn("set ", "".join(k.assigns()))
            nvs = k.state / "nvs.log"
            self.assertNotIn("-a", nvs.read_text().split() if nvs.exists() else [], env)


class TheDriverRunsG1(unittest.TestCase):
    """bench/run_d.sh items 1 to 6."""

    limit = 240
    drive = TheDriverZeroesTheOffsets.drive

    def refused(self, k, p, out, text):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(text, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        self.assertEqual(k.runs_log(), "")

    def test_the_mode_names(self):
        k = DKit()
        p, out = self.drive(k, D_PILOT="load-g1")
        self.refused(k, p, out, "D_PILOT=load-g1 is a pilot of its own; unset D_RUN")
        p, out = self.drive(k, D_RUN="g2")
        self.refused(k, p, out, "D_RUN=g2 is not d1, d2, d3, e1 or f1, nor g1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-g2")
        self.refused(k, p, out, "D_PILOT=load-g2 is not 0, load, load-e1 or load-f1, nor load-g1")
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn("  g1) SEED=20261215\n      ARMS=baseline,spec-mtpe-n1,spec-mtpe-n2\n      REPEATS=6 ;;", src)
        # the preflight runs the whole suite, Phase G's tests among it (bench/H_HARNESS.md, item 11)
        self.assertIn('\npython3 -m unittest discover -q -s tests -t . > "$PRE/preflight_tests.txt" 2>&1 \\\n', src)
        self.assertTrue((ROOT / "tests" / "__init__.py").is_file())

    def test_g1_needs_a_passing_control_of_this_clean_commit(self):
        k = DKit()
        (k.state / "gcontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the positive control does not let Phase G run: the pilot stopped")
        k = DKit()
        (k.repo / "results" / "pilot" / "gload_20000101_000000").rmdir()
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase G load pilot")
        k = DKit()
        f = k.repo / "bench" / "g_sources.json"
        f.write_text(f.read_text() + " ")
        p, out = self.drive(k)
        self.refused(k, p, out, "tracked files are modified")

    def test_the_real_control_takes_a_pilot_whose_later_commit_changed_the_registration_alone(self):
        # bench/g_control.py itself, not the stub, on a pilot that fails the control for want of records
        k = DKit()
        for f in [*ROOT.glob("bench/*.py"), *ROOT.glob("bench/*.json"), *ROOT.glob("analysis/*.py")]:
            dst = k.repo / f.relative_to(ROOT)
            if not dst.exists():
                shutil.copy(f, dst)
        g = ["git", "-C", str(k.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]

        def commit(msg: str) -> str:
            subprocess.run([*g, "add", "-A"], check=True)
            subprocess.run([*g, "commit", "-qm", msg], check=True)
            return subprocess.run([*g, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        pilot = commit("the pilot's commit")
        pdir = k.repo / "results" / "pilot" / "gload_20000101_000000"
        (pdir / "env.txt").write_text(f"pilot: load-g1  client cpus: 8-10\ngit: {pilot} 0 modified tracked files\n")
        (k.state / "gcontrol_real").write_text("")
        reg = k.repo / "PREREGISTRATION.md"
        reg.write_text(add_to_phase_g(reg.read_text(), "\n### Addendum to Phase G, after the load pilot\n\nThe cost.\n"))
        commit("the pilot's addendum")
        p, out = self.drive(k)
        self.refused(k, p, out, "the positive control does not let Phase G run: refused: ")
        self.assertIn("has no g_control.json", p.stderr)
        self.assertNotIn("not an ancestor", p.stderr)
        self.assertNotIn("PREREGISTRATION.md alone", p.stderr)
        (k.repo / "bench" / "x.txt").write_text("x\n")
        commit("another file")
        p, out = self.drive(k)
        self.refused(k, p, out, "the positive control does not let Phase G run: refused: ")
        self.assertIn("bench/x.txt changed, not PREREGISTRATION.md alone", p.stderr)

    def test_the_prompts_are_checked_before_anything(self):
        k = DKit()
        (k.state / "gprompts_fail").write_text("")
        for env in ({}, {"D_RUN": None, "D_PILOT": "load-g1"}):
            p, out = self.drive(k, **env)
            self.refused(k, p, out, "python3 bench/g_prompts.py check --offline fails: ")

    def test_the_manifest_and_the_limits_come_from_the_registration(self):
        k = DKit()
        reg = (k.repo / "PREREGISTRATION.md").read_text()
        (k.repo / "PREREGISTRATION.md").write_text(reg.replace(k.sha, "0" * 64))
        p, out = self.drive(k, BENCH_PROMPT_MANIFEST_SHA=k.sha, BENCH_REQUEST_LIMITS="1024:9")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        # the argv check loads the runner with the registration's sha, not the shell's, and refuses
        self.assertIn("an arm's server argv is not the one Phase G registers", p.stderr)
        k = DKit()
        reg = (k.repo / "PREREGISTRATION.md").read_text()
        add = "\n`BENCH_REQUEST_LIMITS=1024:200,16384:200,65536:400,130048:700`\n"
        (k.repo / "PREREGISTRATION.md").write_text(add_to_phase_g(reg, add))
        subprocess.run(["git", "-C", str(k.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "commit", "-qam", "addendum"], check=True)
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], "1024:200,16384:200,65536:400,130048:700")

    def with_text(self, text: str) -> DKit:
        k = DKit()
        reg = (k.repo / "PREREGISTRATION.md").read_text()
        (k.repo / "PREREGISTRATION.md").write_text(add_to_phase_g(reg, text))
        subprocess.run(["git", "-C", str(k.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "commit", "-qam", "addendum"], check=True)
        return k

    def test_the_limits_are_read_from_phase_gs_section_and_in_one_form(self):
        registered = "1024:120,16384:120,65536:180,130048:300"
        line = "`BENCH_REQUEST_LIMITS=1024:120,16384:120,65536:240,130048:300`"
        # a line in a later phase's section is not Phase G's
        k = self.with_text(f"\n## Phase H: later\n\n{line}\n")
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], registered)
        # an addendum giving limits in seconds in prose alone is refused, not passed over
        k = self.with_text("\n### Addendum to Phase G, after the load pilot\n\nThe limit at 65,536 becomes 240 s.\n")
        p, out = self.drive(k)
        self.refused(k, p, out, "an addendum to Phase G gives request limits in seconds")
        # so is the variable named in another form
        k = self.with_text("\n### Addendum\n\nBENCH_REQUEST_LIMITS = 1024:120,16384:120,65536:240,130048:300\n")
        p, out = self.drive(k)
        self.refused(k, p, out, "names BENCH_REQUEST_LIMITS 1 times, 0 of them as a backticked")
        # the known negative: prose beside the line is read as the line
        k = self.with_text(f"\n### Addendum to Phase G, after the load pilot\n\nThe limit at 65,536 becomes 240 s:\n"
                           f"\n{line}\n")
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], line.strip("`").split("=", 1)[1])

    def test_the_report_reads_the_limits_the_driver_reads(self):
        line = "`BENCH_REQUEST_LIMITS=1024:120,16384:120,65536:240,130048:300`"
        other = "`BENCH_REQUEST_LIMITS=1024:200,16384:200,65536:400,130048:700`"
        for text, at in (("", 180),
                         # a later phase's line is not Phase G's, for either
                         (f"\n## Phase H: later\n\n{other}\n", 180),
                         (f"\n### Addendum to Phase G, after the load pilot\n\nThe limits:\n\n{line}\n"
                          f"\n## Phase H: later\n\n{other}\n", 240)):
            k = self.with_text(text) if text else DKit()
            p, out = self.drive(k)
            self.assertEqual(p.returncode, 0, p.stderr)
            with mock.patch.object(GR, "ROOT", k.repo):
                got = GR.registered_limits(130048)
            self.assertEqual(",".join(f"{a}:{b}" for a, b in got.items()), k.runner_env("sq1")["BENCH_REQUEST_LIMITS"],
                             text)
            self.assertEqual(got[65536], at, text)

    def test_the_line_g_predictions_pp_prints_is_the_line_the_driver_reads(self):
        t = scratch()
        pp = {a: {"1024": [1.0], "16384": [10.0], "65536": [50.0], "130048": [200.0]}
              for a in ("baseline", "spec-mtpe-n1", "spec-mtpe-n2")}
        (t / "pp.json").write_text(json.dumps(pp))
        g = subprocess.run([PY, str(ROOT / "analysis" / "g_predictions.py"), "--pp", str(t / "pp.json")], cwd=ROOT,
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(g.returncode, 0, g.stderr)
        lines = [x for x in g.stdout.splitlines() if "BENCH_REQUEST_LIMITS" in x]
        self.assertEqual(len(lines), 1, lines)
        self.assertRegex(lines[0], r"^`BENCH_REQUEST_LIMITS=1024:[0-9]+,16384:[0-9]+,65536:[0-9]+,130048:[0-9]+`$")
        got = lines[0].strip("`").split("=", 1)[1]
        # a top-level prompt time of 200 s is above a third of 300 s, so the rule moves that limit
        self.assertNotEqual(got, "1024:120,16384:120,65536:180,130048:300")
        k = self.with_text(f"\n### Addendum to Phase G, after the load pilot\n\nThe limits by the rule:\n\n{lines[0]}\n")
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], got)
        # without --pp, no line: the registered limits stand until the pilot's addendum
        g = subprocess.run([PY, str(ROOT / "analysis" / "g_predictions.py")], cwd=ROOT, capture_output=True,
                           text=True, timeout=120)
        self.assertEqual(g.returncode, 0, g.stderr)
        self.assertNotIn("BENCH_REQUEST_LIMITS", g.stdout)

    def fallback_kit(self, ctx: str, line: str | None = None) -> tuple["DKit", str]:
        """A kit with the fallback's manifest and prompts committed and, unless
        `line` is "", the addendum's line naming `-c ctx` and its sha256."""
        k = DKit()
        sha, _ = write_prompts(k.repo, ctx)
        g = ["git", "-C", str(k.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run([*g, "add", "bench"], check=True)
        subprocess.run([*g, "commit", "-qm", "the fallback's prompts"], check=True)
        if line != "":
            reg = k.repo / "PREREGISTRATION.md"
            reg.write_text(add_to_phase_g(reg.read_text(), "\n### Addendum to Phase G, the memory fallback\n\n"
                                          + (line if line is not None else f"`-c {ctx}` `{sha}`") + "\n"))
            subprocess.run([*g, "commit", "-qam", "addendum"], check=True)
        return k, sha

    def test_a_fallback_context_with_its_addendum_runs_at_its_own_top_level(self):
        for ctx, top in FALLBACK.items():
            for mode in ({}, {"D_RUN": None, "D_PILOT": "load-g1"}):
                with self.subTest(ctx=ctx, mode=mode):
                    k, sha = self.fallback_kit(ctx)
                    p, out = self.drive(k, G_CTX=ctx, **mode)
                    self.assertEqual(p.returncode, 0, p.stderr)
                    d = "sq1" if not mode else "g1"
                    env = k.runner_env(d)
                    self.assertEqual(env["BENCH_CTX"], ctx)
                    self.assertEqual(env["BENCH_PROMPT_MANIFEST_SHA"], sha)
                    self.assertEqual(env["BENCH_REQUEST_LIMITS"], f"1024:120,16384:120,65536:180,{top}:300")
                    self.assertEqual((k.state / "gprompts.log").read_text(),
                                     f"g_prompts bench/g_prompts.py check --offline --ctx {ctx}\n")
                    if not mode:
                        self.assertIn(f"--ctx {ctx}", (k.state / "gcontrol.log").read_text())
                    # the report reads the registration as the driver does
                    with mock.patch.object(GR, "ROOT", k.repo):
                        self.assertEqual(GR.registered_manifest_sha(ctx), sha)
        # the registered context's check is the registered set's, as before
        k = DKit()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual((k.state / "gprompts.log").read_text(), "g_prompts bench/g_prompts.py check --offline\n")

    def test_a_fallback_line_with_another_sha_or_none_refuses(self):
        k, sha = self.fallback_kit("122880", line="")
        p, out = self.drive(k, G_CTX="122880")
        self.refused(k, p, out, "G_CTX=122880 needs the fallback's addendum")
        # the line names the context and a sha256 on one line; the sha must open the manifest
        k, sha = self.fallback_kit("122880", line=f"`-c 122880` `{'0' * 64}`")
        p, out = self.drive(k, G_CTX="122880")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("an arm's server argv is not the one Phase G registers", p.stderr)
        self.assertEqual(k.assigns(), [])
        # another context's line does not open this one
        k, sha = self.fallback_kit("122880", line=f"`-c 114688` `{'0' * 64}`")
        p, out = self.drive(k, G_CTX="122880")
        self.refused(k, p, out, "G_CTX=122880 needs the fallback's addendum")

    def test_g_predictions_takes_the_top_level_from_the_fallbacks_manifest(self):
        script = str(ROOT / "analysis" / "g_predictions.py")
        g = subprocess.run([PY, script, "--ctx", "122880"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(g.returncode, 0, g.stderr)
        # the committed output is what the script prints for -c 122880
        self.assertEqual(g.stdout, (ROOT / "analysis" / "g_predictions_output_122880.md").read_text())
        self.assertIn("| model | depth | R at 1,024 | R at 16,384 | R at 65,536 | R at 121,856 |", g.stdout)
        self.assertNotIn("130,048", g.stdout.split("## Memory")[0])
        g = subprocess.run([PY, script, "--ctx", "114688"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(g.returncode, 0, g.stderr)
        # and the committed output for -c 114688, which the report reads at that context
        self.assertEqual(g.stdout, (ROOT / "analysis" / "g_predictions_output_114688.md").read_text())
        self.assertIn("| model | depth | S at 1,024 | S at 65,536 | S at 113,664 | S(113,664) / S(1,024) |", g.stdout)
        g = subprocess.run([PY, script, "--ctx", "65536"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(g.returncode, 0)
        self.assertIn("--ctx 65536 is not one of 131072, 122880, 114688", g.stderr)
        # --pp at the fallback's levels prints the line the driver reads at that context
        t = scratch()
        pp = {a: {"1024": [1.0], "16384": [10.0], "65536": [50.0], "121856": [200.0]}
              for a in ("baseline", "spec-mtpe-n1", "spec-mtpe-n2")}
        (t / "pp.json").write_text(json.dumps(pp))
        g = subprocess.run([PY, script, "--ctx", "122880", "--pp", str(t / "pp.json")], cwd=ROOT,
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(g.returncode, 0, g.stderr)
        lines = [x for x in g.stdout.splitlines() if "BENCH_REQUEST_LIMITS" in x]
        self.assertEqual(len(lines), 1, lines)
        self.assertRegex(lines[0], r"^`BENCH_REQUEST_LIMITS=1024:[0-9]+,16384:[0-9]+,65536:[0-9]+,121856:[0-9]+`$")
        k, _ = self.fallback_kit("122880")
        reg = k.repo / "PREREGISTRATION.md"
        reg.write_text(add_to_phase_g(reg.read_text(), f"\nThe limits by the rule:\n\n{lines[0]}\n"))
        subprocess.run(["git", "-C", str(k.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "commit", "-qam", "limits"], check=True)
        p, out = self.drive(k, G_CTX="122880")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], lines[0].strip("`").split("=", 1)[1])

    def test_g_predictions_reads_only_the_results_git_tracks(self):
        # a load pilot's directory sits untracked in the checkout until the run is
        # committed; the output must follow the commit, not what lies on disk
        gp = _load(ROOT / "analysis" / "g_predictions.py", "g_predictions_tracked_t")
        t = scratch()
        try:
            git = ["git", "-C", str(t), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run(git[:3] + ["init", "-q"], check=True)
            logs = t / "results" / "a" / "server_logs"
            logs.mkdir(parents=True)
            (logs / "x.log").write_text("task.n_tokens = 448\n")
            subprocess.run(git + ["add", "results/a/server_logs/x.log"], check=True)
            subprocess.run(git + ["commit", "-q", "-m", "t"], check=True)
            untracked = t / "results" / "pilot" / "gload_x" / "sq1" / "server_logs"
            untracked.mkdir(parents=True)
            (untracked / "y.log").write_text("task.n_tokens = 130044\n")
            with mock.patch.object(gp, "ROOT", t):
                self.assertEqual(gp.tracked("results/*server_logs/*.log"), [str(logs / "x.log")])
            # the known positive: outside a git tree every matching file counts
            shutil.rmtree(t / ".git")
            with mock.patch.object(gp, "ROOT", t):
                self.assertEqual(len(gp.tracked("results/*server_logs/*.log")), 2)
        finally:
            shutil.rmtree(t, ignore_errors=True)

    def test_g_predictions_says_what_the_logged_batches_show_once_a_prompt_is_long_enough(self):
        # the sentence follows the longest logged prompt, not a fixed count
        gp = _load(ROOT / "analysis" / "g_predictions.py", "g_predictions_batches_t")
        t = scratch()
        short, long_ = t / "short.log", t / "long.log"
        short.write_text("task.n_tokens = 448\n")
        long_.write_text("task.n_tokens = 448\ntask.n_tokens = 113659\n")
        rec = t / "baseline__rep0.json"
        rec.write_text(json.dumps({"arm": "baseline", "rows": [
            {"batch_starts": [0, 24], "batch_starts_ok": True, "expected_tokens": 1000},
            {"batch_starts": [0, 24, 2072], "batch_starts_ok": True, "expected_tokens": 16000},
            {"batch_starts": [0, 24, 2072], "batch_starts_ok": False, "expected_tokens": 65000},
            {"batch_starts": None, "batch_starts_ok": False, "expected_tokens": 65000}]}))
        old = t / "a__rep0.json"
        old.write_text(json.dumps({"rows": [{"tokens": 512}]}))
        # the known negative: a 448-token prompt shows neither split, and the records are not read
        s = gp.logged_batches([short], [rec, old])
        self.assertIn("has 448 tokens: no logged prompt is long enough to show the split at n - 516", s)
        self.assertNotIn("of 3 requests", s)
        # the known positive: a long prompt shows both, and the records are counted, the
        # row without logged starts left out
        s = gp.logged_batches([short, long_], [rec, old])
        self.assertIn("has 113659 tokens, long enough to show the split at n - 516 (it needs more than 540) "
                      "and a 2048-token batch (more than 2588)", s)
        self.assertIn("2 of 3 requests logged the batch starts read from the source, 1 of the 2 with more than "
                      "2588 tokens among them", s)
        self.assertNotIn("no logged prompt", s)
        # the same rows on an arm of another phase's, such as Phase J's on Phase G's prompts: not counted
        other = t / "baseline-pr33778-mtp1207__rep0.json"
        other.write_text(json.dumps(dict(json.loads(rec.read_text()), arm="baseline-pr33778-mtp1207")))
        s = gp.logged_batches([short, long_], [other, old])
        self.assertIn("No tracked request record compares its logged batch starts with the computed ones.", s)
        # between the two thresholds: the split only; no record, no count
        mid = t / "mid.log"
        mid.write_text("task.n_tokens = 1000\n")
        s = gp.logged_batches([mid], [old])
        self.assertIn("has 1000 tokens, long enough to show the split at n - 516 (it needs more than 540) "
                      "but not a 2048-token batch", s)
        self.assertIn("No tracked request record compares", s)

    def test_g_predictions_refuses_a_manifest_whose_top_level_is_not_the_contexts(self):
        gp = _load(ROOT / "analysis" / "g_predictions.py", "g_predictions_top_t")
        for ctx, other in (("122880", "bench/g_prompts_manifest.json"),
                           ("131072", "bench/g_prompts_manifest_122880.json")):
            with mock.patch.object(gp, "manifest_for", lambda c, o=other: o), \
                    contextlib.redirect_stdout(__import__("io").StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    gp.main(["--ctx", ctx])
            self.assertIn(f"the top level of -c {ctx}", str(cm.exception))
        # the known negative: each context with its own manifest
        with contextlib.redirect_stdout(__import__("io").StringIO()):
            self.assertEqual(gp.main(["--ctx", "122880"]), 0)

    def test_a_fallback_context_needs_its_addendum(self):
        k = DKit()
        p, out = self.drive(k, G_CTX="122880")
        self.refused(k, p, out, "G_CTX=122880 needs the fallback's addendum")
        p, out = self.drive(k, G_CTX="100000")
        self.refused(k, p, out, "G_CTX=100000 is not 131072, 122880 or 114688")


class TheResumedRecordIsNotPhaseDs(unittest.TestCase):
    """Item 5: `crashed` is a list only under BENCH_RESUME=on; the readers of
    Phases D to F refuse one, and read a dict as before."""

    def test_d_report_and_validate_run_refuse_a_list(self):
        D = _load(ROOT / "analysis" / "d_report.py", "d_report_g")
        lst = {"arm": "baseline", "repeat": 0, "crashed": [{"tag": "g_b1_1024", "class": "P"}], "rows": []}
        try:
            ok, why, kind = D.armrun(lst, {}, "e1", None)
        except AttributeError as e:
            self.fail(f"analysis/d_report.py reads a list of crashes as a dict: {e}")
        self.assertEqual((ok, kind), (False, "crash"))
        self.assertIn("only BENCH_RESUME=on writes", why)
        ok, why, kind = D.armrun({**lst, "crashed": {"tag": "mt81_writing", "error": "x"}}, {}, "e1", None)
        self.assertEqual((ok, why, kind), (False, "crashed at mt81_writing: x", "crash"))
        m = load_root_runner(phase_env("e1_20261207_065552"))
        t = scratch()
        try:
            probs = m.validate_run(t, ["baseline"], 1, [{**lst, "teardown": {"settled": True}}])
        except AttributeError as e:
            self.fail(f"validate_run reads a list of crashes as a dict: {e}")
        self.assertTrue(any("its crashes are a list" in x for x in probs), probs)
        probs = m.validate_run(t, ["baseline"], 1, [{**lst, "crashed": {"tag": "a", "error": "b"},
                                                     "teardown": {"settled": True}}])
        self.assertTrue(any("crashed at a: b" in x for x in probs), probs)


class TheResumedRunIsValidated(unittest.TestCase):
    """validate_resume_run: what validate_run checks of the arm-runs and their
    files, and identity problems that name the instance."""

    def record(self, arm="baseline", rep=0, **kw) -> dict:
        return {"arm": arm, "repeat": rep, "crashed": [], "servers": [], "rows": [], **kw}

    def test_an_arm_run_not_scheduled_and_a_file_named_for_another_are_problems(self):
        m = runner_module()
        t = scratch()
        good = [self.record()]
        (t / "baseline__rep0.json").write_text(json.dumps(good[0]))
        probs = m.validate_resume_run(t, ["baseline"], 1, good)
        self.assertFalse(any("not scheduled" in x or "contains arm=" in x for x in probs), probs)
        probs = m.validate_resume_run(t, ["baseline"], 1, good + [self.record(rep=1)])
        self.assertIn("arm-run baseline rep1 was not scheduled", probs)
        (t / "baseline__rep0.json").write_text(json.dumps(self.record(arm="spec-mtpe-n1")))
        probs = m.validate_resume_run(t, ["baseline"], 1, good)
        self.assertIn("baseline__rep0.json contains arm='spec-mtpe-n1' repeat=0", probs)

    def test_an_identity_problem_names_the_arm_run_and_the_instance(self):
        m = runner_module()
        t = scratch()
        srv = {"instance": 2, "server_identity": {"model_path": "/elsewhere/m.gguf"}, "teardown": {"settled": True}}
        rec = self.record(rep=3, servers=[srv], rows=[{"tag": "g_b1_1024", "server_instance": 2}])
        probs = m.validate_resume_run(t, ["baseline"], 4, [rec])
        self.assertTrue(any(x.startswith("baseline rep3 instance 2: startup log says the target is") for x in probs),
                        probs)
        # and as each instance is finished, in its record
        inst = {"instance": 2, "server_log": "server_logs/none.log", "server_identity": srv["server_identity"]}
        m._g_finish_instance("baseline", 3, inst, [{"tag": "g_b1_1024"}])
        self.assertTrue(any(x.startswith("baseline rep3 instance 2: startup log says the target is")
                            for x in inst["identity_problems"]), inst["identity_problems"])


def wait_until(cond, limit: float = 30.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        with contextlib.suppress(OSError, ValueError, IndexError):
            if cond():
                return True
        time.sleep(0.05)
    return False


# ===================================================================== stage 2 ==
# bench/g_control.py, analysis/g_report.py and analysis/g_more.py (bench/G_HARNESS.md,
# "New files"): the pilot's checks on pilots the runner wrote against the fake
# server, and the report's estimator, placebo, crash rule, sensitivity windows
# and retry lists on run directories written here.
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as AR                                 # noqa: E402
import g_report as GR                                 # noqa: E402

GC = _load(ROOT / "bench" / "g_control.py", "g_control_t")
GM = _load(ROOT / "analysis" / "g_more.py", "g_more_t")
ZG = "2130,9751"
ZGATE = ["bash", "bench/gpu_state.sh", "--expect-zeroed", ZG]
OFFSETS_TXT = (
    "checked before the change: sudo -n env DISPLAY=:0 nvidia-settings -t -q read '100 800'\n"
    f"zeroed: sudo -n env DISPLAY=:0 nvidia-settings -c :0 -a {CORE}=0 -a {MEM}=0, read back '0 0': \n"
    "maximum clocks nvidia-smi reports with the offsets at 0: graphics 2130 MHz, memory 9751 MHz\n"
    f"bench/gpu_state.sh --expect-zeroed {ZG} passed\n"
    "restored: nvidia-settings -a 100, 800 exited 0 and read back '100 800'\n"
    "bench/gpu_state.sh --expect passed after the restore\n")
ZEROED_STATE = ("graphics_clock_offset=0\nmemory_transfer_rate_offset=0\nfan_control_state=0\n"
                "clocks_max_graphics_mhz=2130\nclocks_max_memory_mhz=9751\npower_limit_w=420.00\n")
PILOT_ARMS = "baseline,spec-mtpe-n1,spec-mtpe-n2"


class PilotKit:
    """A load pilot as bench/run_d.sh leaves it: g1/ written by the runner against
    the fake server (BENCH_LOAD_PILOT=on, BENCH_PILOT_SET=g1, the three arms), and
    the driver's env.txt, offsets.txt, state files and RUN_COMPLETE around it.
    The stub nvidia-smi reads no memory, so each record's peak is set to `peak`."""

    def __init__(self, conf: dict | None = None, peak: int | None = 23000, ctx: str = "131072", **env):
        self.k = GKit(conf, ctx=ctx)
        self.proc = self.k.run(BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="g1", BENCH_ARMS=PILOT_ARMS, **env)
        self.dir = self.k.t / "results" / "pilot" / "gload_20261208_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / "g1"))
        self.sub = self.dir / "g1"
        self.sha = "ab" * 20
        (self.dir / "env.txt").write_text(
            "date: 2026-12-08T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-g1  client cpus: 8-10  sampler cpu: 11\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(ZGATE)}\n"
            f"git: {self.sha} 0 modified tracked files\n")
        (self.dir / "offsets.txt").write_text(OFFSETS_TXT)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            (self.dir / f).write_text(ZEROED_STATE)
        (self.dir / "RUN_COMPLETE").write_text("2026-12-08T10:00:00+08:00\n")
        self.argv = {}
        for arm in PILOT_ARMS.split(","):
            f = self.sub / f"{arm}__rep0.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            if peak is not None:
                r["load_pilot"]["peak_mib"] = peak
            f.write_text(json.dumps(r))
            self.argv[arm] = next((s["argv"] for s in r["servers"] if s.get("argv")), None)
        self.cpus = {s.get("cpus_allowed") for a in self.argv for s in self.record(a)["servers"]} - {None}

    def record(self, arm: str) -> dict:
        return json.loads((self.sub / f"{arm}__rep0.json").read_text())

    def edit(self, arm: str, fn) -> None:
        r = self.record(arm)
        fn(r)
        (self.sub / f"{arm}__rep0.json").write_text(json.dumps(r))

    def log(self, arm: str, k: int = 1) -> Path:
        return self.sub / "server_logs" / f"{arm}__rep0__s{k}.log"

    def patched(self):
        """The kit's server is not at the registered path and port, nor pinned to
        vCPUs 0-7, and its prompts' manifest is the kit's: those, and only those,
        are the kit's in the checks."""
        st_ = contextlib.ExitStack()
        st_.enter_context(mock.patch.object(GR, "g_argv", lambda man, arm, ctx: self.argv.get(arm)))
        st_.enter_context(mock.patch.object(GR, "CPUS", tuple(self.cpus)))
        st_.enter_context(mock.patch.object(GR, "registered_manifest_sha", lambda ctx: self.k.sha))
        return st_

    def control(self) -> dict:
        with self.patched():
            return GC.control(self.dir)

    def main(self, *argv: str) -> tuple[int, str]:
        buf = __import__("io").StringIO()
        with self.patched(), contextlib.redirect_stdout(buf):
            rc = GC.main(list(argv))
        return rc, buf.getvalue()


def git_repo() -> tuple[Path, list[str]]:
    """A repository whose commits are: the pilot's (0), the pilot's addendum to
    PREREGISTRATION.md (1), another file changed (2), and a commit on a branch
    from 0 (3); returns (repo, their shas)."""
    r = scratch() / "git"
    r.mkdir()
    g = ["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*g, "init", "-q", "-b", "main"], check=True)
    shas = []

    def commit(f: str, text: str, msg: str) -> None:
        (r / f).write_text(text)
        subprocess.run([*g, "add", f], check=True)
        subprocess.run([*g, "commit", "-qm", msg], check=True)
        shas.append(subprocess.run([*g, "rev-parse", "HEAD"], capture_output=True, text=True,
                                   check=True).stdout.strip())
    commit("PREREGISTRATION.md", "registration\n", "pilot")
    (r / "bench").mkdir()
    (r / "bench" / "x.py").write_text("x = 1\n")
    subprocess.run([*g, "add", "bench/x.py"], check=True)
    subprocess.run([*g, "commit", "-q", "--amend", "--no-edit"], check=True)
    shas[0] = subprocess.run([*g, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    commit("PREREGISTRATION.md", "registration\naddendum\n", "addendum")
    commit("bench/x.py", "x = 2\n", "another file")
    subprocess.run([*g, "checkout", "-q", "-b", "side", shas[0]], check=True)
    commit("PREREGISTRATION.md", "registration\nelsewhere\n", "side")
    return r, shas


class ThePilotsCommit(unittest.TestCase):
    """A load pilot lets a run go on its own commit, or on a later one whose tree
    differs in PREREGISTRATION.md alone: its addendum is committed after it."""

    @classmethod
    def setUpClass(cls):
        cls.repo, cls.shas = git_repo()

    def test_the_rule(self):
        p, add, other, side = self.shas
        f = lambda a, b: GR.pilot_commit_problems(a, b, self.repo)   # noqa: E731
        self.assertEqual(f(p, p), [])
        self.assertEqual(f(p, add), [])
        self.assertEqual(f(p, other), [f"the pilot ran on commit {p}, and between it and the run's {other} "
                                       f"bench/x.py changed, not PREREGISTRATION.md alone"])
        self.assertEqual(f(p, side), [])
        self.assertEqual(f(side, add), [f"the pilot ran on commit {side}, which is not an ancestor of the run's {add}"])
        why = f(add, p)
        self.assertTrue(len(why) == 1 and "is not an ancestor" in why[0], why)
        why = f("cd" * 20, add)
        self.assertTrue(len(why) == 1 and "is not an ancestor" in why[0], why)
        self.assertEqual(len(f(None, add)), 1)

    def test_require_takes_a_pilot_whose_later_commit_changed_the_registration_alone(self):
        k = PilotKit()
        p, add, other, side = self.shas
        env = (k.dir / "env.txt").read_text()
        (k.dir / "env.txt").write_text(env.replace(k.sha, p))
        with mock.patch.object(GR, "GIT_ROOT", self.repo):
            rc, out = k.main(str(k.dir))
            self.assertEqual(rc, 0, out)
            rc, out = k.main("--require", str(k.dir), "--commit", add, "--ctx", "131072")
            self.assertEqual(rc, 0, out)
            self.assertEqual(out.strip(), f"pass {k.dir} pilot commit {p} run commit {add}")
            rc, out = k.main("--require", str(k.dir), "--commit", other, "--ctx", "131072")
            self.assertEqual(rc, 1, out)
            self.assertIn("bench/x.py changed, not PREREGISTRATION.md alone", out)
            (k.dir / "env.txt").write_text(env.replace(k.sha, side))
            rc, out = k.main(str(k.dir))
            rc, out = k.main("--require", str(k.dir), "--commit", add, "--ctx", "131072")
            self.assertEqual(rc, 1, out)
            self.assertIn("is not an ancestor", out)

    def test_the_report_applies_the_same_rule(self):
        p, add, other, side = self.shas
        for pilot, run, why in ((p, add, None), (p, other, "bench/x.py changed, not PREREGISTRATION.md alone"),
                                (side, add, "is not an ancestor")):
            g = GRun()
            env = (g.dir / "env.txt").read_text()
            sha = "ab" * 20
            env = env.replace(f"pilot commit {sha} run commit {sha}", f"pilot commit {pilot} run commit {run}")
            (g.dir / "env.txt").write_text(env.replace(f"git: {sha} ", f"git: {run} "))
            with mock.patch.object(GR, "GIT_ROOT", self.repo):
                problems = GR.gates(g.save(), {"problems": [], "man": g.man})
            if why is None:
                self.assertEqual(problems, [])
            else:
                self.assertTrue(any(why in x for x in problems), problems)
        # and the control must have been required at the run's own commit
        g = GRun()
        env = (g.dir / "env.txt").read_text()
        (g.dir / "env.txt").write_text(env.replace(f"git: {'ab' * 20} ", f"git: {'cd' * 20} "))
        problems = GR.gates(g.save(), {"problems": [], "man": g.man})
        self.assertTrue(any(f"was required at commit {'ab' * 20}, the run's {'cd' * 20}" in x for x in problems),
                        problems)


def reasons(v: dict) -> str:
    return "\n".join(v["reasons"])


class ThePilotControl(unittest.TestCase):
    """bench/g_control.py on pilots the runner wrote: each check both ways."""

    limit = 240

    @classmethod
    def setUpClass(cls):
        cls.clean = PilotKit()

    def copy(self) -> PilotKit:
        """The clean pilot, copied, to change one file of."""
        k = PilotKit.__new__(PilotKit)
        k.__dict__.update(self.clean.__dict__)
        t = scratch()
        shutil.copytree(self.clean.dir, t / self.clean.dir.name)
        k.dir = t / self.clean.dir.name
        k.sub = k.dir / "g1"
        return k

    def test_a_clean_pilot_passes_and_writes_its_prompt_times(self):
        k = self.clean
        self.assertEqual(k.proc.returncode, 0, k.proc.stderr[-2000:])
        v = k.control()
        self.assertEqual(v["reasons"], [])
        self.assertEqual(v["verdict"], "pass")
        rc, out = k.main(str(k.dir))
        self.assertEqual(rc, 0, out)
        pp = json.loads((k.dir / "pp.json").read_text())
        self.assertEqual(sorted(pp), sorted(PILOT_ARMS.split(",")))
        for arm, by in pp.items():
            # the four levels, each answered; b1 at 16,384 twice
            self.assertEqual(sorted(by, key=int), ["1024", "16384", "65536", "130048"])
            self.assertEqual([len(by[x]) for x in ("1024", "16384", "65536", "130048")], [1, 2, 1, 3])
            self.assertTrue(all(abs(s - 0.0125) < 1e-9 for xs in by.values() for s in xs), by)
        saved = json.loads((k.dir / "g_control.json").read_text())
        self.assertEqual(saved["verdict"], "pass")
        rc, out = k.main("--require", str(k.dir), "--commit", k.sha, "--ctx", "131072")
        self.assertEqual(rc, 0, out)
        rc, out = k.main("--require", str(k.dir), "--commit", "cd" * 20, "--ctx", "131072")
        self.assertEqual(rc, 1)
        self.assertIn("the pilot ran on commit", out)
        rc, out = k.main("--require", str(k.dir), "--commit", k.sha, "--ctx", "122880")
        self.assertEqual(rc, 1)
        self.assertIn("the pilot ran at -c 131072, this run at -c 122880", out)

    def test_a_fallback_pilot_is_checked_at_its_own_top_level(self):
        for ctx, top in FALLBACK.items():
            with self.subTest(ctx=ctx):
                k = PilotKit(ctx=ctx)
                self.assertEqual(k.proc.returncode, 0, k.proc.stderr[-2000:])
                self.assertEqual(GC.pilot_tags(top)[3:6], [f"g_b1_{top}", f"g_c1_{top}", f"g_b2_{top}"])
                v = k.control()
                self.assertEqual(v["reasons"], [])
                rc, out = k.main(str(k.dir))
                self.assertEqual(rc, 0, out)
                pp = json.loads((k.dir / "pp.json").read_text())
                for arm, by in pp.items():
                    self.assertEqual(sorted(by, key=int), ["1024", "16384", "65536", str(top)])
                    self.assertEqual([len(by[x]) for x in ("1024", "16384", "65536", str(top))], [1, 2, 1, 3])
                rc, out = k.main("--require", str(k.dir), "--commit", k.sha, "--ctx", ctx)
                self.assertEqual(rc, 0, out)
                rc, out = k.main("--require", str(k.dir), "--commit", k.sha, "--ctx", "131072")
                self.assertEqual(rc, 1)
                self.assertIn(f"the pilot ran at -c {ctx}, this run at -c 131072", out)
        # the counts are the fallback manifest's: one prompt short of its count there fails the pilot
        k = PilotKit(ctx="122880")
        k.edit("baseline", lambda r: r["rows"][3].update(prompt_n=r["rows"][3]["prompt_n"] - 1))
        self.assertIn("prompt_n", reasons(k.control()))

    def test_require_refuses_a_saved_verdict_the_records_do_not_give(self):
        k = self.copy()
        rc, out = k.main(str(k.dir))
        self.assertEqual(rc, 0, out)
        saved = json.loads((k.dir / "g_control.json").read_text())
        saved["counts"]["baseline"]["answered"] = 99
        (k.dir / "g_control.json").write_text(json.dumps(saved))
        rc, out = k.main("--require", str(k.dir), "--commit", k.sha, "--ctx", "131072")
        self.assertEqual(rc, 1)
        self.assertIn("g_control.json is not what the records give now", out)
        env = (k.dir / "env.txt").read_text()
        (k.dir / "env.txt").write_text(env.replace(" 0 modified tracked files", " 2 modified tracked files"))
        rc, out = k.main(str(k.dir))
        rc, out = k.main("--require", str(k.dir), "--commit", k.sha, "--ctx", "131072")
        self.assertEqual(rc, 1)
        self.assertIn("the pilot ran with 2 modified tracked files", out)

    def test_four_p_crashed_attempts_do_not_fail_it_and_five_crashes_do_not_end_the_arm_run(self):
        k = PilotKit({"rules": [{"match": GKit.m("g_c1_130048"), "times": 4, "do": "crash", "xid": [109]},
                                {"match": GKit.m("g_b2_130048"), "times": 1, "do": "crash", "xid": [109]}]})
        r = k.record("baseline")
        self.assertEqual(len(r["crashed"]), 5)
        self.assertEqual(r["unanswered"], ["g_c1_130048"])
        self.assertIn("g_b2_130048", [x["tag"] for x in r["rows"]])
        v = k.control()
        self.assertEqual(v["reasons"], [])
        self.assertEqual([(x["arm"], x["tag"], [a["class"] for a in x["attempts"]]) for x in v["excepted"]],
                         [("baseline", "g_c1_130048", ["P"] * 4)])

    def test_four_o_crashed_attempts_none_a_load_failure_do_not_fail_it(self):
        k = PilotKit({"rules": [{"match": GKit.m("g_c1_130048"), "times": 4, "do": "crash", "xid": [13]}]})
        v = k.control()
        self.assertEqual(v["reasons"], [])
        self.assertEqual([a["class"] for a in v["excepted"][0]["attempts"]], ["O"] * 4)

    def test_four_d_crashed_attempts_fail_it(self):
        k = PilotKit({"rules": [{"match": GKit.m("g_c1_130048"), "times": 4, "do": "crash", "xid": [109],
                                 "n4": True}]})
        v = k.control()
        self.assertIn("baseline g_c1_130048: not answered within 4 attempts and 900 s (crashes ['D', 'D', 'D', 'D'])",
                      reasons(v))
        self.assertEqual(v["excepted"], [])

    def test_an_arm_with_no_answer_at_a_level_fails_it(self):
        # b1 is the pilot's only request at 65,536: four P crashes leave the baseline none there
        k = PilotKit({"rules": [{"match": GKit.m("g_b1_65536"), "times": 4, "do": "crash", "xid": [109]}]})
        v = k.control()
        self.assertEqual(v["reasons"], ["baseline: no request answered at 65,536"])

    def test_an_allocation_failure_fails_the_margin_and_a_load_failure_without_one_does_not(self):
        k = PilotKit({"starts": {"2": "oom"}})
        v = k.control()
        self.assertIn("spec-mtpe-n1 instance 1: its log shows an allocation failure, a failed memory margin",
                      reasons(v))
        self.assertIn("spec-mtpe-n1: a crash with an allocation failure, a failed memory margin", reasons(v))
        k = PilotKit({"starts": {"2": "exit"}})
        r = k.record("spec-mtpe-n1")
        self.assertTrue(r["crashed"][0]["load_failure"])
        v = k.control()
        self.assertEqual(v["reasons"], [])

    def test_four_load_failures_stop_it_and_require_refuses(self):
        k = PilotKit({"starts": {"2": "exit", "3": "exit", "4": "exit", "5": "exit"}})
        self.assertEqual(k.proc.returncode, 5, k.proc.stdout[-1500:])
        v = k.control()
        self.assertIn("the pilot stopped: four attempts of a request crashed, a load failure among them "
                      "(LOAD_STOPPED.json)", reasons(v))
        rc, out = k.main(str(k.dir))
        self.assertEqual(rc, 1)
        rc, out = k.main("--require", str(k.dir), "--commit", k.sha, "--ctx", "131072")
        self.assertEqual(rc, 1)
        self.assertIn("the control fails: the pilot stopped", out)

    def test_a_hang_stops_it(self):
        k = self.copy()
        (k.sub / "HANG.json").write_text('{"tag": "g_b1_130048"}\n')
        v = k.control()
        self.assertIn("the pilot stopped: a request went unanswered within 900 s while its server was alive "
                      "(HANG.json)", reasons(v))

    def test_the_memory_margin_is_512_mib_under_cudas_total(self):
        for peak, ok in ((23611, True), (23612, False), (None, False)):
            k = self.copy()
            k.edit("spec-mtpe-n2", lambda r: r["load_pilot"].update(peak_mib=peak))
            v = k.control()
            bad = [x for x in v["reasons"] if "peak" in x]
            self.assertEqual(bad, [] if ok else [f"spec-mtpe-n2: peak {peak} MiB, not at least 512 MiB under the "
                                                 f"24123 MiB CUDA reports"], peak)
        # the total is the one the server's log gives, not a number of the control's
        k = PilotKit({"cuda_total_mib": 23500})
        why = reasons(k.control())
        self.assertIn("baseline: peak 23000 MiB, not at least 512 MiB under the 23500 MiB CUDA reports", why)
        # and a total other than the registered 24,123 fails the control, margin or not
        self.assertIn("baseline: its server logs give CUDA's total as 23500 MiB, not the registered 24123", why)
        k = PilotKit({"cuda_total_mib": 25000})
        why = reasons(k.control())
        self.assertIn("baseline: its server logs give CUDA's total as 25000 MiB, not the registered 24123", why)
        self.assertNotIn("peak", why)

    def test_detectors_fire_on_their_fixtures_and_not_on_the_clean_one(self):
        self.assertEqual(self.clean.control()["reasons"], [])
        k = PilotKit({"rules": [{"match": GKit.m("g_b1_16384"), "times": 4, "do": "reuse"}]})
        # the pilot's second 16,384-token request of b1 reused a prefix in every arm
        self.assertIn("baseline g_b1_16384_r2: prompt_n", reasons(k.control()))
        k = PilotKit({"rules": [{"match": GKit.m("g_b1_65536"), "times": 1, "do": "batch_off"}]})
        self.assertRegex(reasons(k.control()), r"baseline g_b1_65536: batch starts \[0, 24, 2073, ")
        k = PilotKit({"rules": [{"match": GKit.m("g_b1_1024"), "times": 1, "do": "degrade"}]})
        got = reasons(k.control())
        self.assertIn("baseline g_b1_1024: `Drafts may degrade` lines inside it: 1", got)
        self.assertIn("baseline instance 1: its log shows `Drafts may degrade`", got)
        k = PilotKit({"degrade_outside": True})
        got = reasons(k.control())
        # outside every request: the pilot's check is of the whole log, not of a request
        self.assertNotIn("lines inside it", got)
        self.assertIn("baseline instance 1: its log shows `Drafts may degrade`", got)
        k = PilotKit({"n_ubatch_log": 128})
        self.assertIn("baseline instance 1: its log shows n_ubatch [128], not 512 for each of its 1 contexts",
                      reasons(k.control()))
        k = PilotKit({"n_ubatch_log": 512})
        self.assertEqual(k.control()["reasons"], [])

    def test_the_pilot_ran_zeroed(self):
        cases = [
            ("offsets.txt", lambda s: s.replace("read back '0 0'", "read back '0 800'"), "does not show `read back '0 0'`"),
            ("offsets.txt", lambda s: s.replace("restored: ", "restore: "), "does not show `restored: nvidia-settings"),
            ("offsets.txt", lambda s: s.replace("bench/gpu_state.sh --expect passed after the restore\n", ""),
             "does not show `bench/gpu_state.sh --expect passed after the restore`"),
            ("offsets.txt", lambda s: s + "RESTORE FAILED: x\n", "the offsets were not restored"),
            ("offsets.txt", lambda s: "2026-12-08T10:00:00+08:00 " + s, "offsets.txt carries a clock time"),
            ("env.txt", lambda s: s.replace("--expect-zeroed 2130,9751", "--expect"), "env.txt does not record"),
            ("gpu_state_after.txt", lambda s: s.replace("graphics_clock_offset=0", "graphics_clock_offset=100"),
             "gpu_state_after.txt does not show both offsets at 0"),
        ]
        for f, fn, want in cases:
            k = self.copy()
            (k.dir / f).write_text(fn((k.dir / f).read_text()))
            self.assertIn(want, reasons(k.control()), (f, want))
        k = self.copy()
        (k.dir / "OFFSETS_NOT_RESTORED").write_text("x\n")
        self.assertIn("the offsets were not restored", reasons(k.control()))
        k = self.copy()
        k.edit("spec-mtpe-n1", lambda r: r.update(crash_gate=["bash", "bench/gpu_state.sh", "--expect"]))
        self.assertIn("spec-mtpe-n1: its record's crash gate is ['bash', 'bench/gpu_state.sh', '--expect']",
                      reasons(k.control()))

    def test_the_zeroing_the_driver_records_reads_as_zeroed(self):
        """The driver's own offsets.txt and env.txt of a load-g1 pilot, against the
        same check: what bench/run_d.sh writes is what g_control reads."""
        d = DKit()
        p, out = TheDriverZeroesTheOffsets.drive(self, d, D_RUN=None, D_PILOT="load-g1")
        self.assertEqual(p.returncode, 0, p.stderr)
        gate = ["bash", "bench/gpu_state.sh", "--expect-zeroed", "2120,9751"]
        man = {"crash_gate": gate, "offsets_zeroed": "2120,9751"}
        self.assertEqual(GC.zeroed_problems(out, man, [{"arm": "baseline", "crash_gate": gate,
                                                        "offsets_zeroed": "2120,9751", "rows": []}]), [])
        rec = (out / "offsets.txt").read_text()
        (out / "offsets.txt").write_text(rec.replace("read back '0 0'", "read back '0 0 '"))
        self.assertIn("offsets.txt does not show `read back '0 0'`", "\n".join(GC.zeroed_problems(out, man, [])))

    def test_the_pilot_keeps_no_decode_time(self):
        k = self.copy()
        k.edit("baseline", lambda r: r["rows"][0].update(predicted_ms=812.5))
        self.assertIn("baseline g_b1_1024: the row keeps ['predicted_ms']", reasons(k.control()))
        # a key no list of times names fails it too: a row may keep only the pilot row's keys
        k = self.copy()
        k.edit("baseline", lambda r: r["rows"][0].update(since_ready_s=40.0))
        self.assertIn("baseline g_b1_1024: the row keeps ['since_ready_s']", reasons(k.control()))
        # the list is the runner's
        m = runner_module()
        self.assertEqual(GC.PILOT_ROW_KEYS, frozenset(m.G_PILOT_ROW) | {"drafted_any"})
        self.assertEqual(set(m.g_pilot_row({"tag": "x"})), GC.PILOT_ROW_KEYS)
        for line in ("slot update_slots: id  0 | task 3 | prompt processing progress, n_tokens = 960",
                     "slot print_timing: id  0 | task 3 | n_gen =    100, tg = 129.38 t/s"):
            k = self.copy()
            with k.log("spec-mtpe-n1").open("a") as f:
                f.write(line + "\n")
            self.assertIn("spec-mtpe-n1 instance 1: its log keeps a timing line", reasons(k.control()), line)
        k = self.copy()
        with k.log("spec-mtpe-n2").open("a") as f:
            f.write("0.13.497.448 I slot   operator(): id  0 | task 9 | stop processing\n")
        self.assertIn("spec-mtpe-n2 instance 1: its log keeps the time stamps of lines after the first request",
                      reasons(k.control()))
        # the one time a pilot keeps
        self.assertTrue(all(isinstance(x.get("prompt_ms"), (int, float)) for x in self.clean.record("baseline")["rows"]))


# ------------------------------------------------------------- the report's runs --
RATE0 = math.log(0.127)          # tokens a millisecond, Phase A's baseline rate


def g_order() -> list[str]:
    return GR.prompt_meta(130048)[0]


class GRun:
    """A g1 run directory as bench/run_d.sh and the runner leave it, for the fields
    analysis/g_report.py reads: the square's manifest and 18 records of 32 requests
    each, every server passing the run's checks, and the driver's files.

    `rate(arm, block, doc, level)` gives each request's log rate (tokens a ms)."""

    def __init__(self, rate=None, gates=True, ctx="131072"):
        self.t = scratch()
        self.dir = self.t / "results" / "g1_20261215_000000"
        (self.dir / "sq1").mkdir(parents=True)
        # a fallback context's run reads its own manifest, at its own top level
        self.ctx, self.top = ctx, GR.TOPS[ctx]
        self.order, self.meta = GR.prompt_meta(self.top, ctx)
        self.rate = rate or (lambda arm, b, p, lv: RATE0)
        self.man = self.manifest(square=True)
        self.recs = {}
        for b in range(6):
            for arm in GR.ARMS:
                rec = {"arm": arm, "repeat": b, "block": None, "resume": True, "crash_gate": ZGATE,
                       "offsets_zeroed": ZG, "servers": [self.server(arm, 1)], "crashed": [], "left_for_retry": [],
                       "unanswered": [], "rows": [self.row(arm, b, t) for t in self.order]}
                self.recs[("sq1", arm, b)] = rec
        if gates:
            self.write_gates()

    def manifest(self, square: bool, block=None, tags=None) -> dict:
        man = {k: v for k, v in AR.MANIFEST.items() if k != "prompt_set_sha256"}
        reg = TD.D.registered_target()
        man.update({"prompt_set": "longctx", "ctx": self.ctx, "common_args": GR.ARGV.g1_argv(list(AR.COMMON), self.ctx),
                    "hardcap_suffix": None, "arms": {a: TD.D.flags_of(a) for a in GR.ARMS},
                    "arm_concurrency": {a: 1 for a in GR.ARMS}, "arm_ctx": {a: self.ctx for a in GR.ARMS},
                    "load_pilot": False, "port": TD.D.PORT, "kv": "f16", "resume": True, "graph_debug": False,
                    "prompt_manifest_sha256": GR.registered_manifest_sha(self.ctx), "pilot_set": None,
                    "registered_tags": self.order, "crash_gate": ZGATE, "offsets_zeroed": ZG,
                    "request_limits": {str(k): v for k, v in GR.registered_limits(self.top).items()},
                    "target": "/r/models/UD-IQ4_XS/" + AR.TARGET_NAME, "server_bin": "/r/llama.cpp/build/bin/llama-server",
                    "draft": None, "target_files": [{"path": n, "sha256": s} for n, (_, s) in reg.items()],
                    "target_sha256": "t", "server_lib_sha256": {"libggml.so": "1" * 64},
                    "runner_sha256": hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()})
        if square:
            man.update({"schedule_seed": 20261215, "order_mode": "williams", "repeats": 6, "only_tags": None,
                        "block": None, "n_prompts": 32, "schedule": [list(GR.ARMS)] * 6})
        else:
            man.update({"order_mode": "cyclic", "repeats": 1, "block": block, "only_tags": tags,
                        "n_prompts": len(tags)})
        return man

    def server(self, arm: str, k: int) -> dict:
        mtp = TD.D.is_mtp(arm)
        n = 2 if mtp else 1
        return {"instance": k, "server_pid": 1000 + k, "argv": GR.g_argv(self.man, arm, self.ctx),
                "server_log": f"server_logs/{arm}__rep0__s{k}.log",
                "server_identity": {"commit": "a274a3948", "model_path": self.man["target"]},
                "server_lib_sha256": self.man["server_lib_sha256"], "server_mapped": {}, "server_env": {},
                "cpus_allowed": "0-7", "wall_offset": 1.7e9,
                "server_log_facts": {"n_slots": 1, "n_ctx_slot": int(self.ctx), "spec_started": mtp,
                                     "spec_stats_types": ["draft-mtp"] if mtp else [], "spec_lines": mtp,
                                     "spec_params": ({"n_max": str(TD.D.depth(arm)), "n_min": "1", "p_min": "0.00",
                                                      "backend_sampling": "1"} if mtp else {})},
                "ctx_facts": {"n_ubatch": [512] * n, "n_ctx_seq": [int(self.ctx)] * n, "kv_k_types": ["f16"] * (2 * n)}}

    def row(self, arm: str, b: int, tag: str, attempt=1, k=1, since=100.0, **kw) -> dict:
        m = self.meta[tag]
        lr = self.rate(arm, b, m["doc"], m["level"])
        n = 512
        out = {"tag": tag, "doc": m["doc"], "level": m["level"], "attempt": attempt, "server_instance": k,
               "since_ready_s": since, "predicted_n": n, "predicted_ms": n / math.exp(lr), "finish_reason": "length",
               "timings": {"prompt_n": m["tokens"], "prompt_ms": 1000.0, "predicted_n": n},
               "usage": {"prompt_tokens": m["tokens"]}, "degrade_lines": 0, "content": f"answer {tag} {b}",
               "reasoning_content": "", "draft_n": 300 if TD.D.is_mtp(arm) else 0,
               "draft_n_accepted": 240 if TD.D.is_mtp(arm) else 0,
               "log_accepted": 240 if TD.D.is_mtp(arm) else 0, "t_start": 10.0, "t_end": 20.0}
        out.update(kw)
        return out

    @staticmethod
    def crash(tag: str, attempt=1, k=1, codes=(109,), n4=False, read=True, sent=True, cls=None) -> dict:
        codes = list(codes) if codes is not None else None
        return {"tag": tag, "attempt": attempt, "server_instance": k, "xid_codes": codes if read else None,
                "n4_checkpoint": n4, "kernel_log_read": read, "sent": sent, "phase": "request" if sent else "startup",
                "error": "RemoteDisconnected: x", "t_request_s": 5.0, "since_ready_s": 3.0,
                "class": cls or GR.crash_class(codes if read else None, n4), "xid_lines": []}

    def drop(self, arm, b, tag, rnd="sq1") -> None:
        rec = self.recs[(rnd, arm, b)]
        rec["rows"] = [r for r in rec["rows"] if r["tag"] != tag]

    def retry(self, rnd: str, arm: str, b: int, tags: list[str], answered=None) -> dict:
        rec = {"arm": arm, "repeat": 0, "block": b, "resume": True, "crash_gate": ZGATE, "offsets_zeroed": ZG,
               "servers": [self.server(arm, 1)], "crashed": [], "left_for_retry": [], "unanswered": [],
               "rows": [self.row(arm, b, t) for t in tags if answered is None or t in answered]}
        self.recs[(rnd, arm, b)] = rec
        return rec

    def write_gates(self) -> None:
        (self.dir / "RUN_COMPLETE").write_text("x\n")
        (self.dir / "gpu_state_after.txt").write_text(ZEROED_STATE)
        sha = "ab" * 20
        (self.dir / "env.txt").write_text(
            "date: 2026-12-15T10:00:00+08:00\nrun: g1  seed: 20261215  arms: baseline,spec-mtpe-n1,spec-mtpe-n2\n"
            "pilot: 0  client cpus: 8-10  sampler cpu: 11\n"
            f"positive control: pass results/pilot/gload_x pilot commit {sha} run commit {sha}\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(ZGATE)}\n"
            f"git: {sha} 0 modified tracked files\n")
        (self.dir / "kernel.log").write_text("-- No entries --\n")

    def save(self) -> Path:
        (self.dir / "sq1" / "manifest.json").write_text(json.dumps(self.man))
        for (rnd, arm, b), rec in self.recs.items():
            if rnd == "sq1":
                d = self.dir / "sq1"
                f = d / f"{arm}__rep{b}.json"
            else:
                d = self.dir / f"{rnd}_{arm}_rep{b}"
                d.mkdir(exist_ok=True)
                f = d / f"{arm}__rep0.json"
                tags = sorted({r["tag"] for r in rec["rows"]} | {c["tag"] for c in rec["crashed"]},
                              key=self.order.index)
                m = self.manifest(square=False, block=b, tags=tags)
                m["arms"] = {arm: TD.D.flags_of(arm)}
                m["arm_concurrency"], m["arm_ctx"] = {arm: 1}, {arm: self.ctx}
                (d / "manifest.json").write_text(json.dumps(m))
            f.write_text(json.dumps(rec))
        return self.dir

    def data(self) -> dict:
        return GR.load(self.save())

    def report(self) -> tuple[int, str]:
        buf = __import__("io").StringIO()
        with contextlib.redirect_stdout(buf):
            rc = GR.main([str(self.save())])
        return rc, buf.getvalue()


def noisy(effects=None, sd=0.01, seed=7, run_sd=0.0, drift=None):
    """A rate function: Phase A's rate, a term per document and per arm-run, the
    `effects` {(arm, level): log ratio}, a `drift` (block, level) -> log term on
    the baseline, and noise of sd `sd` per request, fixed by `seed`."""
    rnd = random.Random(seed)
    doc = {p: rnd.gauss(0, 0.05) for p in DOCS}
    run = {(a, b): rnd.gauss(0, run_sd) for a in GR.ARMS for b in range(6)}
    noise: dict = {}

    def rate(arm, b, p, lv):
        key = (arm, b, p, lv)
        if key not in noise:
            noise[key] = rnd.gauss(0, sd)
        x = RATE0 + doc[p] + run[(arm, b)] + noise[key] + (effects or {}).get((arm, lv), 0.0)
        if drift and arm == "baseline":
            x += drift(b, lv)
        return x
    return rate


GAIN = {("spec-mtpe-n1", lv): math.log(1.30) for lv in (1024, 16384, 65536, 130048)}
GAIN.update({("spec-mtpe-n2", lv): math.log(1.35) for lv in (1024, 16384, 65536, 130048)})


def by_family(comps):
    return {(c["family"], c["arm"], c["level"]): c for c in comps}


class TheEstimator(unittest.TestCase):
    """The per-level estimator on synthetic runs: a planted interaction is found and
    none is not; it is Phase A's (a_report.combined) on Phase A's terms."""

    def judged(self, run: GRun):
        data = run.data()
        tab = GR.table(data["attempts"])
        gd = GR.Data(tab, GR.left_out(tab), 130048)
        comps = GR.comparisons(gd)
        GR.judge(comps, set(), GR.placebo(gd), False)
        return gd, by_family(comps)

    def test_a_planted_interaction_is_found(self):
        eff = dict(GAIN)
        eff[("spec-mtpe-n1", 130048)] = math.log(1.30 * 0.88)
        eff[("spec-mtpe-n1", 65536)] = math.log(1.30 * 0.93)
        _, c = self.judged(GRun(noisy(eff, run_sd=0.02)))
        q = c[("question", "spec-mtpe-n1", 130048)]
        self.assertEqual(q["verdict"], "shrinks")
        self.assertAlmostEqual(math.exp(q["est"]["m"]), 0.88, delta=0.01)
        self.assertEqual(c[("question", "spec-mtpe-n1", 65536)]["verdict"], "shrinks")
        self.assertEqual(c[("question", "spec-mtpe-n2", 130048)]["verdict"], "not shown to change")
        self.assertEqual(c[("positive", "spec-mtpe-n1", 1024)]["verdict"], "faster")

    def test_none_is_not_found(self):
        _, c = self.judged(GRun(noisy(GAIN, run_sd=0.02)))
        for arm in GR.MTP:
            for lv in (65536, 130048):
                self.assertEqual(c[("question", arm, lv)]["verdict"], "not shown to change", (arm, lv))
                # d carries the gain, and the arm-run terms that e cancels
                self.assertEqual(c[("decision", arm, lv)]["verdict"], "above 1.01", (arm, lv))

    def test_it_is_phase_as_estimator(self):
        """Per document the mean over blocks, per block the mean over documents,
        a_report.combined and a_report.interval: written out here by hand."""
        run = GRun(noisy(GAIN, run_sd=0.02))
        gd, c = self.judged(run)
        vals, _ = gd.d("spec-mtpe-n2", "baseline", 65536)
        pp = [st.mean(v for (p, b), v in vals.items() if p == d) for d in DOCS]
        pb = [st.mean(v for (p, b), v in vals.items() if b == k) for k in range(6)]
        m, se, df = AR.combined(pp, pb)
        lo, hi = AR.interval(m, se, df, 1 - 0.05 / 4)
        e = c[("decision", "spec-mtpe-n2", 65536)]["est"]
        self.assertEqual((e["m"], e["lo"], e["hi"], e["df"]), (m, lo, hi, df))
        self.assertGreater(se, 0)
        # the choice and the step are one-sided at 97.5 %: the two-sided 95 % interval's bounds
        self.assertEqual(GR.one_sided(GR.ONE_SIDED), 0.95)

    def test_the_step_cost_rises_when_the_plain_token_does_not_explain_it(self):
        eff = dict(GAIN)
        run = GRun(noisy(eff, run_sd=0.02))
        for (rnd, arm, b), rec in run.recs.items():
            if arm == "spec-mtpe-n2":
                for r in rec["rows"]:
                    if r["level"] == 130048:
                        r["predicted_ms"] *= 1.2        # each step 1.2 times as long, the accepted count the same
        _, c = self.judged(run)
        self.assertEqual(c[("step", "spec-mtpe-n2", 130048)]["verdict"], "rises")
        self.assertEqual(c[("step", "spec-mtpe-n1", 130048)]["verdict"], "not shown to rise")
        self.assertAlmostEqual(math.exp(c[("step", "spec-mtpe-n2", 130048)]["est"]["m"]), 1.2, delta=0.02)

    def test_the_step_cost_takes_the_accepted_tokens_out(self):
        # depth 2 accepts fewer at the top level and takes as much longer as its extra steps: each step costs the same
        run = GRun(noisy(GAIN, run_sd=0.02))
        for (rnd, arm, b), rec in run.recs.items():
            if arm == "spec-mtpe-n2":
                for r in rec["rows"]:
                    if r["level"] == 130048:
                        r["log_accepted"] = 200
                        r["predicted_ms"] *= (511 - 200) / (511 - 240)
        _, c = self.judged(run)
        s = c[("step", "spec-mtpe-n2", 130048)]
        self.assertEqual(s["verdict"], "not shown to rise")
        self.assertAlmostEqual(math.exp(s["est"]["m"]), 1.0, delta=0.02)

    def test_a_comparisons_document_needs_four_blocks_and_a_level_six_documents(self):
        run = GRun(noisy(GAIN))
        for b in (0, 1, 2):
            run.drop("spec-mtpe-n1", b, "g_b1_130048")
        _, c = self.judged(run)
        e = c[("decision", "spec-mtpe-n1", 130048)]["est"]
        self.assertEqual(e["short"], ["b1"])
        self.assertTrue(c[("decision", "spec-mtpe-n1", 130048)]["judged"])
        for doc in ("c1", "b2"):
            for b in (0, 1, 2):
                run.drop("spec-mtpe-n1", b, f"g_{doc}_130048")
        _, c = self.judged(run)
        self.assertFalse(c[("decision", "spec-mtpe-n1", 130048)]["judged"])
        self.assertIn("5 documents kept", c[("decision", "spec-mtpe-n1", 130048)]["why"])
        self.assertTrue(c[("decision", "spec-mtpe-n1", 65536)]["judged"])
        # four blocks are enough
        run = GRun(noisy(GAIN))
        for doc in ("b1", "c1", "b2"):
            for b in (0, 1):
                run.drop("spec-mtpe-n1", b, f"g_{doc}_130048")
        _, c = self.judged(run)
        self.assertEqual(c[("decision", "spec-mtpe-n1", 130048)]["est"]["short"], [])

    def test_a_cell_with_a_short_or_unended_answer_is_left_out(self):
        run = GRun(noisy(GAIN))
        run.recs[("sq1", "spec-mtpe-n2", 3)]["rows"][0].update(predicted_n=31)
        run.recs[("sq1", "baseline", 1)]["rows"][5].update(finish_reason="abort")
        data = run.data()
        tab = GR.table(data["attempts"])
        t0 = run.recs[("sq1", "spec-mtpe-n2", 3)]["rows"][0]["tag"]
        t5 = run.recs[("sq1", "baseline", 1)]["rows"][5]["tag"]
        self.assertEqual(GR.left_out(tab), {(run.meta[t]["doc"], run.meta[t]["level"]) for t in (t0, t5)})

    def test_a_request_counts_only_with_its_prompt_and_no_degrade_line_inside_it(self):
        run = GRun()
        m = run.meta["g_b1_1024"]
        r = run.row("baseline", 0, "g_b1_1024")
        self.assertIsNone(GR.row_problem(r, run.meta))
        r2 = run.row("baseline", 0, "g_b1_1024", timings={"prompt_n": m["tokens"] - 100})
        self.assertIn("prompt_n", GR.row_problem(r2, run.meta) or "")
        self.assertIn("inside it", GR.row_problem(run.row("baseline", 0, "g_b1_1024", degrade_lines=1), run.meta) or "")
        srv = run.server("spec-mtpe-n1", 1)
        args = (srv, "spec-mtpe-n1", run.man, "131072", run.man["server_lib_sha256"], {}, 512)
        self.assertIsNone(GR.server_problem(*args))
        srv["ctx_facts"]["n_ubatch"] = [512, 128]
        self.assertIn("n_ubatch [512, 128]", GR.server_problem(*args) or "")
        srv = run.server("spec-mtpe-n1", 1)
        srv["ctx_facts"]["n_ctx_seq"] = [131072]
        self.assertIn("n_ctx_seq [131072], not 131072 for each of its 2 contexts",
                      GR.server_problem(srv, *args[1:]) or "")
        srv = run.server("baseline", 1)
        srv["ctx_facts"]["kv_k_types"] = ["q8_0", "q8_0"]
        self.assertIn("not K (f16)", GR.server_problem(srv, "baseline", *args[2:]) or "")


class ThePlacebo(unittest.TestCase):
    """The placebo e: a block drift that differs by level fails it, a uniform one
    cancels, none passes; and its thresholds."""

    def placebo(self, run: GRun):
        data = run.data()
        tab = GR.table(data["attempts"])
        return GR.placebo(GR.Data(tab, GR.left_out(tab), 130048))

    def test_a_drift_that_differs_by_level_fails_it(self):
        run = GRun(noisy(GAIN, sd=0.003, drift=lambda b, lv: 0.02 * b if lv == 130048 else 0.0))
        p = self.placebo(run)
        self.assertTrue(p[130048]["fails"])
        self.assertFalse(p[65536]["fails"])
        rc, out = run.report()
        self.assertEqual(rc, 1)
        self.assertIn("No verdicts: the placebo e excludes 1", out)
        self.assertNotIn("| shrinks |", out)

    def test_a_uniform_drift_cancels_and_none_passes(self):
        for drift in (lambda b, lv: 0.02 * b, None):
            p = self.placebo(GRun(noisy(GAIN, sd=0.003, drift=drift)))
            for lv in (65536, 130048):
                self.assertTrue(p[lv]["computed"] and p[lv]["passes"], (lv, p[lv]["est"]))
        # the placebo d sees the uniform drift that e cancels
        run = GRun(noisy(GAIN, sd=0.003, drift=lambda b, lv: 0.02 * b))
        tab = GR.table(run.data()["attempts"])
        vals, _ = GR.Data(tab, set(), 130048).placebo(130048, e=False)
        self.assertAlmostEqual(st.mean(vals.values()), -0.02, delta=0.003)

    def test_a_run_passing_every_gate_gives_verdicts(self):
        eff = dict(GAIN)
        eff[("spec-mtpe-n1", 130048)] = math.log(1.30 * 0.88)
        eff.update({("spec-mtpe-n2", lv): math.log(1.40) for lv in (1024, 16384, 65536, 130048)})
        rc, out = GRun(noisy(eff, run_sd=0.02)).report()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("No verdicts", out)
        self.assertRegex(out, r"\| question \| spec-mtpe-n1 \| 130,048 \| 8 \| 6 \| 0\.8\d+ \| .* \| shrinks \|")
        self.assertIn("for requests of 65,536 tokens or more: depth 2", out)
        self.assertRegex(out, r"\| choice \| spec-mtpe-n1 against spec-mtpe-n2 \| 65,536 \| .* \| depth 1 more than 2 % slower \|")

    def test_without_the_positive_control_no_decision_is_taken(self):
        flat = {("spec-mtpe-n1", lv): 0.0 for lv in (1024, 16384, 65536, 130048)}
        rc, out = GRun(noisy({**GAIN, **flat}, run_sd=0.02)).report()
        self.assertIn("| positive | spec-mtpe-n1 | 1,024 |", out)
        self.assertIn("| positive | spec-mtpe-n2 | 1,024 |", out)
        self.assertNotIn("Neither depth is shown faster", out)
        self.assertIn("for requests of 65,536 tokens or more: depth 2", out)
        flat.update({("spec-mtpe-n2", lv): 0.0 for lv in (1024, 16384, 65536, 130048)})
        rc, out = GRun(noisy(flat, run_sd=0.02)).report()
        self.assertIn("Neither depth is shown faster than no speculation at 1,024: the positive control fails", out)
        self.assertIn("- the positive control did not show either depth faster at 1,024: no decision; depth 1 stays, "
                      "labelled untested above 65,536 tokens", out)
        self.assertNotIn("for requests of 65,536 tokens or more", out)

    def test_a_document_with_one_pair_is_left_out_and_a_level_with_five_documents_gets_no_verdicts(self):
        run = GRun(noisy(GAIN))
        for b in (2, 4):
            run.drop("baseline", b, "g_b1_130048")
        p = self.placebo(run)
        self.assertEqual(p[130048]["est"]["short"], ["b1"])
        self.assertTrue(p[130048]["computed"])
        run = GRun(noisy(GAIN))
        for doc in ("b1", "c1", "b2"):
            for b in (0, 2):
                run.drop("baseline", b, f"g_{doc}_130048")
        p = self.placebo(run)
        self.assertEqual(len(p[130048]["est"]["docs"]), 5)
        self.assertFalse(p[130048]["computed"])
        self.assertTrue(p[65536]["computed"])
        data = run.data()
        tab = GR.table(data["attempts"])
        gd = GR.Data(tab, GR.left_out(tab), 130048)
        comps = GR.comparisons(gd)
        GR.judge(comps, set(), p, False)
        c = by_family(comps)
        # each document still has four blocks for the comparisons: the placebo alone withholds them
        self.assertTrue(c[("decision", "spec-mtpe-n1", 130048)]["est"]["judged"])
        self.assertEqual(c[("decision", "spec-mtpe-n1", 130048)]["why"], "the placebo at 130,048 is not computed")
        self.assertEqual(c[("step", "spec-mtpe-n2", 130048)]["why"], "the placebo at 130,048 is not computed")
        self.assertTrue(c[("decision", "spec-mtpe-n1", 65536)]["judged"])


def att(arm: str, tokens: int, crash: dict | None = None, level: int = 130048) -> dict:
    return {"arm": arm, "tokens": tokens, "crash": crash, "level": level, "round": "sq1"}


def cr(cls_codes=(109,), n4=False, read=True) -> dict:
    return {"xid_codes": list(cls_codes) if read and cls_codes is not None else None, "n4_checkpoint": n4,
            "kernel_log_read": read}


class TheCrashRule(unittest.TestCase):
    """An MTP arm fails at 5 own crashes against none and not at 4, P crashes fail
    none, the share is of prompt tokens sent, and an unreadable kernel log reads O
    in an MTP arm and is left out of the baseline's count."""

    def rule(self, own: list, base: list, t_arm=1000, t_base=1000, arm="spec-mtpe-n1"):
        a = [att(arm, t_arm)] + [att(arm, 0, c) for c in own]
        b = [att("baseline", t_base)] + [att("baseline", 0, c) for c in base]
        return GR.crash_rule(a + b)[arm]

    def test_five_own_crashes_against_none_fail_and_four_do_not(self):
        o, d = cr((13,)), cr((109,), n4=True)
        r = self.rule([o, o, d, d, o], [])
        self.assertEqual((r["own"], r["base"]), (5, 0))
        self.assertAlmostEqual(r["p"], 0.5 ** 5)
        self.assertTrue(r["failing"])
        r = self.rule([o, d, d, o], [])
        self.assertAlmostEqual(r["p"], 0.5 ** 4)
        self.assertFalse(r["failing"])
        # 7 against 1 fails, 6 against 1 does not (the registration's figures)
        self.assertTrue(self.rule([o] * 7, [o])["failing"])
        self.assertFalse(self.rule([o] * 6, [o])["failing"])

    def test_p_crashes_in_any_number_fail_none(self):
        p = cr((109,))
        r = self.rule([p] * 30, [])
        self.assertEqual(r["own"], 0)
        self.assertFalse(r["failing"])
        self.assertEqual(GR.crash_class([109], False), "P")
        self.assertEqual(GR.crash_class([109], True), "D")
        self.assertEqual(GR.crash_class([109, 13], False), "O")
        self.assertEqual(GR.crash_class(None, False), "O")

    def test_unequal_prompt_tokens_sent_move_the_share(self):
        o = cr((13,))
        self.assertFalse(self.rule([o] * 4, [], 1000, 1000)["failing"])
        r = self.rule([o] * 4, [], 400, 600)
        self.assertAlmostEqual(r["share"], 0.4)
        self.assertAlmostEqual(r["p"], 0.4 ** 4)
        self.assertTrue(r["failing"])

    def test_a_crashed_attempt_counts_its_whole_prompt_and_one_before_its_request_none(self):
        run = GRun()
        rec = run.recs[("sq1", "spec-mtpe-n1", 0)]
        run.drop("spec-mtpe-n1", 0, "g_b1_130048")
        rec["crashed"] = [GRun.crash("g_b1_130048", 1, sent=True), GRun.crash("g_b1_130048", 2, sent=False)]
        rec["left_for_retry"] = ["g_b1_130048"]
        data = run.data()
        got = [a["tokens"] for a in data["attempts"] if a["crash"] is not None]
        self.assertEqual(got, [run.meta["g_b1_130048"]["tokens"], 0])
        tot = GR.crash_rule(data["attempts"])["spec-mtpe-n1"]["tokens"]
        self.assertEqual(tot, sum(m["tokens"] for m in run.meta.values()) * 6)

    def test_an_unreadable_kernel_log_reads_o_in_an_mtp_arm_and_is_left_out_of_the_baselines_count(self):
        u = cr(None, read=False)
        self.assertEqual(GR.crash_counts_as(u, "spec-mtpe-n2"), "O")
        self.assertIsNone(GR.crash_counts_as(u, "baseline"))
        r = self.rule([u] * 4 + [cr((13,))], [u] * 3)
        self.assertEqual((r["own"], r["base"], r["unreadable"]), (5, 0, 4))
        self.assertTrue(r["failing"])
        self.assertTrue(r["rests_on_unreadable"])
        r = self.rule([cr((13,))] * 5, [u] * 3)
        self.assertTrue(r["failing"])
        self.assertFalse(r["rests_on_unreadable"])

    def test_p_crashes_are_compared_with_the_same_test_described(self):
        a = [att("spec-mtpe-n1", 500, cr((109,)), 130048), att("spec-mtpe-n1", 500, cr((109,)), 1024),
             att("baseline", 1000)]
        got = GR.p_crashes(a, [1024, 130048])
        self.assertEqual((got[("spec-mtpe-n1", None)]["k"], got[("spec-mtpe-n1", None)]["kb"]), (2, 0))
        self.assertAlmostEqual(got[("spec-mtpe-n1", None)]["p"], 0.25)
        # by level, each arm's tokens at that level: at 1,024 the baseline sent none
        self.assertAlmostEqual(got[("spec-mtpe-n1", 130048)]["p"], 1 / 3)
        self.assertAlmostEqual(got[("spec-mtpe-n1", 1024)]["p"], 1.0)

    def test_a_failing_arm_is_not_judged_and_its_predictions_are_not_scored(self):
        run = GRun(noisy(GAIN, run_sd=0.02))
        rec = run.recs[("sq1", "spec-mtpe-n2", 0)]
        rec["crashed"] = [GRun.crash(t, 1, codes=(13,)) for t in run.order[:5]]
        rc, out = run.report()
        self.assertIn("spec-mtpe-n2: 5 own crashes against the baseline's 0", out)
        self.assertIn("FAILING", out)
        self.assertIn("| decision | spec-mtpe-n2 | 65,536 | 8 | 6 |", out)
        self.assertIn("not judged: spec-mtpe-n2 failing the crash rule", out)
        self.assertIn("2. depths 1 and 2 faster at 1,024 (98.75 % lower bound above 1): not scored: an arm failing",
                      out)

    def test_depth_1_failing_is_not_kept_by_default(self):
        # "If depth 1 fails the crash rule, it is not kept by default: requests of
        # 65,536 tokens or more run without speculation until a registered rerun"
        run = GRun(noisy(GAIN, run_sd=0.02))
        rec = run.recs[("sq1", "spec-mtpe-n1", 0)]
        rec["crashed"] = [GRun.crash(t, 1, codes=(13,)) for t in run.order[:5]]
        rc, out = run.report()
        self.assertIn("spec-mtpe-n1: 5 own crashes against the baseline's 0", out)
        dec = out.split("\n## Decision\n", 1)[1].split("\n## ", 1)[0]
        self.assertIn("- none can be taken (the comparisons it needs are not all judged): spec-mtpe-n1 fails the "
                      "crash rule, so depth 1 is not kept: requests of 65,536 tokens or more run without speculation "
                      "until a registered rerun; below 65,536, Phase A's depth 1", dec)
        self.assertNotIn("depth 1 stays", dec)
        # without a verdict in the run, the same default
        with mock.patch.object(GR, "gates", lambda run_dir, data: ["a gate"]):
            rc, out = run.report()
        dec = out.split("\n## Decision\n", 1)[1].split("\n## ", 1)[0]
        self.assertIn("- no verdicts: spec-mtpe-n1 fails the crash rule, so depth 1 is not kept", dec)
        # a decision the rule takes stands
        with mock.patch.object(GR, "decision", lambda comps, top: ("depth 2", "")):
            rc, out = run.report()
        dec = out.split("\n## Decision\n", 1)[1].split("\n## ", 1)[0]
        self.assertIn("- for requests of 65,536 tokens or more: depth 2; below 65,536, Phase A's depth 1", dec)
        self.assertNotIn("not kept", dec)
        # the known negative: depth 2 failing leaves depth 1's default as it was
        run = GRun(noisy(GAIN, run_sd=0.02))
        rec = run.recs[("sq1", "spec-mtpe-n2", 0)]
        rec["crashed"] = [GRun.crash(t, 1, codes=(13,)) for t in run.order[:5]]
        rc, out = run.report()
        dec = out.split("\n## Decision\n", 1)[1].split("\n## ", 1)[0]
        self.assertIn("- none can be taken (the comparisons it needs are not all judged): depth 1 stays, labelled "
                      "untested above 65,536 tokens", dec)
        self.assertNotIn("not kept", dec)


class TheSensitivityWindows(unittest.TestCase):
    """The 60 s window drops a restarted instance's early requests and a retry
    invocation's first instance's, and none of instance 1's in the square; the
    retry-round analysis drops only retry rows."""

    def test_the_windows(self):
        run = GRun()
        rows = run.recs[("sq1", "spec-mtpe-n1", 0)]["rows"]
        run.recs[("sq1", "spec-mtpe-n1", 0)]["servers"].append(run.server("spec-mtpe-n1", 2))
        rows[0].update(server_instance=1, since_ready_s=5.0)       # instance 1 of the square: kept
        rows[1].update(server_instance=2, since_ready_s=5.0)       # a restart: dropped
        rows[2].update(server_instance=2, since_ready_s=61.0)      # a restart, later: kept
        run.drop("spec-mtpe-n1", 1, "g_b1_1024")
        r = run.retry("retry", "spec-mtpe-n1", 1, ["g_b1_1024"])
        r["rows"][0].update(since_ready_s=5.0)                     # a retry's instance 1: dropped
        data = run.data()
        tab = GR.table(data["attempts"])
        sens = GR.sensitivity(tab, set())
        win = sens["without requests sent within 60 s of a restart"][0]
        gone = set(tab) - set(win)
        self.assertEqual(gone, {("spec-mtpe-n1", 0, rows[1]["tag"]), ("spec-mtpe-n1", 1, "g_b1_1024")})
        retry = sens["without requests answered in a retry round"][0]
        self.assertEqual(set(tab) - set(retry), {("spec-mtpe-n1", 1, "g_b1_1024")})
        self.assertEqual(len(tab), 18 * 32)

    def test_repetition_and_512_cells(self):
        run = GRun()
        run.recs[("sq1", "baseline", 2)]["rows"][3]["content"] = "abcd" * 160      # a loop: 200 characters three times
        run.recs[("sq1", "spec-mtpe-n2", 4)]["rows"][7]["predicted_n"] = 400
        tab = GR.table(run.data()["attempts"])
        sens = GR.sensitivity(tab, set())
        t3 = run.recs[("sq1", "baseline", 2)]["rows"][3]["tag"]
        t7 = run.recs[("sq1", "spec-mtpe-n2", 4)]["rows"][7]["tag"]
        self.assertEqual(sens["without repetition loops"][1], {(run.meta[t3]["doc"], run.meta[t3]["level"])})
        self.assertEqual(sens["cells where every request reached 512 tokens"][1],
                         {(run.meta[t7]["doc"], run.meta[t7]["level"])})
        self.assertFalse(GR.repeats_span("x" * 201))
        self.assertTrue(GR.repeats_span("x" * 202))

    def test_a_level_an_analysis_leaves_unjudged_is_not_reached_not_reversed(self):
        main = [{"family": "question", "arm": "a", "level": 1, "judged": True, "verdict": "shrinks"}] * 3
        other = [{"judged": False, "verdict": None}, {"judged": True, "verdict": "shrinks"},
                 {"judged": True, "verdict": "not shown to change"}]
        self.assertEqual([s for _, s in GR.compare(main, other)],
                         ["not reached", "same", "reverses (shrinks -> not shown to change)"])


class TheRetryLists(unittest.TestCase):
    """analysis/g_report.py --retries N, in the format bench/run_d.sh reads."""

    def lines(self, d: Path, n: int) -> tuple[int, str, str]:
        p = subprocess.run([PY, str(ROOT / "analysis" / "g_report.py"), "--retries", str(n), str(d)],
                           capture_output=True, text=True, timeout=120)
        return p.returncode, p.stdout, p.stderr

    def run_d_accepts(self, text: str, ok: bool = True) -> None:
        """Each line through the test bench/run_d.sh applies before a retry invocation."""
        src = (ROOT / "bench" / "run_d.sh").read_text()
        # the condition, without the line's continuation into its `|| die`
        cond = next(x.strip() for x in src.splitlines() if x.strip().startswith("[[ ,$ARMS, ==")).rstrip("\\").rstrip()
        f = scratch() / "retries.txt"
        f.write_text(text)
        p = subprocess.run(["bash", "-c", f'ARMS={PILOT_ARMS}; while read -r -u 3 arm rep tags; do {cond} || '
                                          f'exit 1; echo "$arm|$rep|$tags"; done 3< "{f}"'],
                           capture_output=True, text=True, timeout=30)
        if not ok:
            self.assertEqual(p.returncode, 1, (text, p.stderr))
            return
        self.assertEqual(p.returncode, 0, (text, p.stderr))
        self.assertEqual(len(p.stdout.splitlines()), len(text.splitlines()))

    def test_round_1_lists_each_arm_runs_missing_requests_in_registered_order(self):
        run = GRun()
        for t in ("g_c1_65536", "g_b1_1024"):
            run.drop("spec-mtpe-n1", 2, t)
        rec = run.recs[("sq1", "spec-mtpe-n1", 2)]
        rec["crashed"] = [GRun.crash(t, a) for t in ("g_b1_1024", "g_c1_65536") for a in (1, 2)]
        rec["left_for_retry"] = ["g_b1_1024", "g_c1_65536"]
        rows = run.recs[("sq1", "baseline", 4)]["rows"]
        bad = next(r for r in rows if r["tag"] == "g_b3_16384")
        bad["timings"]["prompt_n"] -= 100                          # answered, a reused prefix: not counted
        rc, out, err = self.lines(run.save(), 1)
        self.assertEqual(rc, 0, err)
        self.assertEqual(out, "spec-mtpe-n1 2 g_b1_1024,g_c1_65536\nbaseline 4 g_b3_16384\n")
        self.run_d_accepts(out)
        # and the test refuses what is not a line of this run's
        for bad in ("spec-mtpe-n4 2 g_b1_1024\n", "baseline x g_b1_1024\n", "baseline 4 g_b1_1024 g_c1_65536\n"):
            self.run_d_accepts(bad, ok=False)
        # the runner takes each line's tags as its list, in that order, and the block as its label
        for line in out.splitlines():
            arm, rep, tags = line.split()
            m = GKit().load(BENCH_ARMS=arm, BENCH_ONLY_TAGS=tags, BENCH_BLOCK=rep)
            self.assertEqual([t for t, _, _ in m.PROMPTS], tags.split(","))
            self.assertEqual(m.BLOCK, int(rep))

    def test_round_2_lists_what_round_1_left_and_skips_an_arm_run_it_already_ran(self):
        run = GRun()
        for t in ("g_c1_65536", "g_b1_1024"):
            run.drop("spec-mtpe-n1", 2, t)
        run.recs[("sq1", "spec-mtpe-n1", 2)]["left_for_retry"] = ["g_b1_1024", "g_c1_65536"]
        r = run.retry("retry", "spec-mtpe-n1", 2, ["g_b1_1024", "g_c1_65536"], answered=["g_b1_1024"])
        r["crashed"] = [GRun.crash("g_c1_65536", a) for a in (1, 2)]
        r["left_for_retry"] = ["g_c1_65536"]
        d = run.save()
        self.assertEqual(self.lines(d, 2)[1], "spec-mtpe-n1 2 g_c1_65536\n")
        # round 1's directory exists: round 1 lists nothing for that arm-run again
        self.assertEqual(self.lines(d, 1)[1], "")
        (d / "retry2_spec-mtpe-n1_rep2").mkdir()
        self.assertEqual(self.lines(d, 2)[1], "")

    def test_a_reason_the_baseline_shares_on_half_the_first_attempts_stops_the_retries(self):
        run = GRun()
        for rec in run.recs.values():
            for s in rec["servers"]:
                s["argv"] = s["argv"] + ["-ub", "128"]
        rc, out, err = self.lines(run.save(), 1)
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn("'its argv differs from the registration': it is the run's", err)
        # fewer than half: retried
        run = GRun()
        for (rnd, arm, b), rec in run.recs.items():
            if b < 2:
                for s in rec["servers"]:
                    s["argv"] = s["argv"] + ["-ub", "128"]
        rc, out, err = self.lines(run.save(), 1)
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(out.splitlines()), 6)


def reading(run: "GRun"):
    """The report's reading of a saved run: (data, comparisons judged with no gate, the Data)."""
    data = GR.load(run.save())
    tab = GR.table(data["attempts"])
    gd = GR.Data(tab, GR.left_out(tab), data["top"])
    comps = GR.comparisons(gd)
    GR.judge(comps, set(), GR.placebo(gd), False)
    return data, comps, gd


class TheReportsGates(unittest.TestCase):
    """Each registered reason for no verdicts, one at a time, on a run that
    passes every other: exit 1 and a `No verdicts:` line naming it."""

    def gated(self, text: str, before=None, after=None) -> None:
        run = GRun(noisy(GAIN, run_sd=0.02))
        if before:
            before(run)
        d = run.save()
        if after:
            after(d)
        buf = __import__("io").StringIO()
        with contextlib.redirect_stdout(buf):
            rc = GR.main([str(d)])
        out = buf.getvalue()
        line = next((x for x in out.splitlines() if x.startswith("No verdicts: ")), "")
        self.assertIn(text, line, out[-3000:])
        self.assertEqual(rc, 1, out[-3000:])

    @staticmethod
    def env(d: Path, old: str, new: str) -> None:
        e = (d / "env.txt").read_text()
        assert e.count(old) == 1, old
        (d / "env.txt").write_text(e.replace(old, new))

    def test_the_run_without_a_change_passes(self):
        rc, out = GRun(noisy(GAIN, run_sd=0.02)).report()
        self.assertEqual(rc, 0, out[-3000:])
        self.assertNotIn("No verdicts", out)

    def test_run_complete(self):
        self.gated("the driver did not write RUN_COMPLETE", after=lambda d: (d / "RUN_COMPLETE").unlink())

    def test_the_pilot_line(self):
        self.gated("env.txt does not record a run that is not a pilot",
                   after=lambda d: self.env(d, "pilot: 0 ", "pilot: load-g1 "))

    def test_the_positive_control_line(self):
        self.gated("env.txt records no passing positive control from a Phase G load pilot",
                   after=lambda d: self.env(d, "positive control: pass", "positive control: refused"))

    def test_offsets_not_restored(self):
        self.gated("the run has OFFSETS_NOT_RESTORED", after=lambda d: (d / "OFFSETS_NOT_RESTORED").write_text("x\n"))

    def test_stopped_txt(self):
        self.gated("the run has STOPPED.txt", after=lambda d: (d / "STOPPED.txt").write_text("x\n"))

    def test_hang_json(self):
        self.gated("sq1 has HANG.json", after=lambda d: (d / "sq1" / "HANG.json").write_text("{}\n"))

    def test_driver_gone_json(self):
        self.gated("sq1 has DRIVER_GONE.json", after=lambda d: (d / "sq1" / "DRIVER_GONE.json").write_text("{}\n"))

    def test_the_manifests_crash_gate(self):
        def gate(run):
            run.man["crash_gate"] = ["bash", "bench/gpu_state.sh", "--expect"]
        self.gated("sq1 crash gate is ['bash', 'bench/gpu_state.sh', '--expect'], not the zeroed check", before=gate)

    def test_a_tree_without_the_built_prompts_says_so(self):
        run = GRun(noisy(GAIN, run_sd=0.02))
        note = "is not in this tree: the prompt files were not compared with the manifest's sha256"
        for pdir, said in ((scratch() / "none", True), (scratch(), False)):
            with mock.patch.object(GR, "PROMPT_DIR", pdir):
                rc, out = run.report()
            self.assertEqual(rc, 0, out[-2000:])
            self.assertEqual(note in out, said, out[-2000:])

    @staticmethod
    def retried(run) -> None:
        run.drop("spec-mtpe-n1", 2, "g_c1_65536")
        rec = run.recs[("sq1", "spec-mtpe-n1", 2)]
        rec["crashed"] = [GRun.crash("g_c1_65536", a) for a in (1, 2)]
        rec["left_for_retry"] = ["g_c1_65536"]
        run.retry("retry", "spec-mtpe-n1", 2, ["g_c1_65536"])

    def test_a_retrys_manifest(self):
        def kv(d):
            f = d / "retry_spec-mtpe-n1_rep2" / "manifest.json"
            m = json.loads(f.read_text())
            m["kv"] = "q8_0"
            f.write_text(json.dumps(m))
        self.gated("retry_spec-mtpe-n1_rep2 manifest kv is 'q8_0', the registration 'f16'", before=self.retried,
                   after=kv)

    def test_a_retry_records_block(self):
        def block(d):
            f = d / "retry_spec-mtpe-n1_rep2" / "spec-mtpe-n1__rep0.json"
            r = json.loads(f.read_text())
            r["block"] = 3
            f.write_text(json.dumps(r))
        self.gated("retry_spec-mtpe-n1_rep2/spec-mtpe-n1__rep0.json records block 3, not 2", before=self.retried,
                   after=block)


class TheReportAtAFallbackContext(unittest.TestCase):
    """analysis/g_report.py on a run at -c 122880 or 114688: the fallback's own
    manifest, its top level and its predictions' output."""

    def run_at(self, ctx: str, rate=None):
        sha = hashlib.sha256(GR.manifest_path(ctx).read_bytes()).hexdigest()
        with mock.patch.object(GR, "registered_manifest_sha", lambda c: sha if c == ctx else None):
            run = GRun(rate or noisy(GAIN, run_sd=0.02), ctx=ctx)
            data = run.data()
            rc, out = run.report()
        return data, out

    def test_each_fallback_run_is_read_at_its_own_top_level(self):
        for ctx, top in FALLBACK.items():
            with self.subTest(ctx=ctx):
                data, out = self.run_at(ctx)
                self.assertEqual(data["problems"], [])
                self.assertEqual((data["top"], data["levels"]), (top, [1024, 16384, 65536, top]))
                man = json.loads(GR.manifest_path(ctx).read_text())
                n = {(p["doc"], p["length"]): p["n_tokens"]["on"] for p in man["prompts"]}
                self.assertEqual(data["order"], registered_tags(top))
                self.assertEqual({t: m["tokens"] for t, m in data["meta"].items()},
                                 {t: n[(m["doc_id"], m["level"])] for t, m in data["meta"].items()})
                self.assertTrue(out.startswith("# Phase G, g1_20261215_000000: 576 of 576 requests counted"), out[:200])
                self.assertIn(f"| question | spec-mtpe-n1 | {top:,} |", out)
                self.assertNotIn("130,048", out)

    def test_a_fallback_run_reads_its_own_predictions_and_not_another_levels(self):
        self.assertEqual(GR.predictions_output("131072"), ROOT / "analysis" / "g_predictions_output.md")
        self.assertEqual(GR.predictions_output("122880"), ROOT / "analysis" / "g_predictions_output_122880.md")
        got = GR.model_values("122880")
        self.assertEqual(sorted(got), ["M1 shared", "M2 per query", "M3 per pass"])
        self.assertIn(("e", 1, 121856), got["M2 per query"])
        self.assertNotIn(("e", 1, 130048), got["M2 per query"])
        self.assertIn(("e", 1, 130048), GR.model_values("131072")["M2 per query"])
        # another context's output is not read as this one's
        with mock.patch.object(GR, "predictions_output", lambda ctx: ROOT / "analysis" / "g_predictions_output.md"):
            self.assertEqual(GR.model_values("122880"), {})
        _, out = self.run_at("122880")
        # each described value at the top level is set beside a model of this context's predictions
        for arm in GR.MTP:
            self.assertRegex(out, rf"- described: {arm} question at 121,856: \S+, nearest M\d ")
        self.assertRegex(out, r"the baseline's retention at 121,856 against 1,024: .*random token ids, with the "
                              r"offsets: 0\.\d+")

    def test_g_more_reads_a_fallback_runs_own_prompt_files(self):
        t = scratch()
        man = GR.read_manifest("122880")
        (t / "prompts_122880").mkdir()
        for p in man["prompts"]:
            (t / "prompts_122880" / p["file"]).write_text(json.dumps({"user": f"{p['doc']} {p['length']}"}))
        _, meta = GR.prompt_meta(121856, "122880")
        with mock.patch.object(GR, "PROMPT_DIR", t / "prompts"):
            got = GM.prompt_tokens(str.split, meta, "122880")
            self.assertEqual(len(got), 32)
            self.assertEqual(got["g_c1_121856"], [doc_ids()["c1"], "121856"])
            # the registered context's directory and manifest are not the fallback's
            self.assertEqual(GM.prompt_tokens(str.split, meta, "131072"), {})

    def test_a_manifest_whose_top_level_is_not_the_contexts_is_refused(self):
        t = scratch()
        (t / "bench").mkdir()
        shutil.copy(GR.manifest_path("131072"), t / "bench" / "g_prompts_manifest_122880.json")
        shutil.copy(ROOT / "bench" / "g_sources.json", t / "bench" / "g_sources.json")
        with mock.patch.object(GR, "ROOT", t):
            with self.assertRaises(SystemExit) as cm:
                GR.prompt_meta(121856, "122880")
            self.assertIn("not a top level of 121856 for -c 122880", str(cm.exception))
            (t / "bench" / "g_prompts_manifest_122880.json").unlink()
            with self.assertRaises(SystemExit) as cm:
                GR.server_model("122880")
            self.assertIn("bench/g_prompts_manifest_122880.json cannot be read", str(cm.exception))


class TheBoundsAndPredictions(unittest.TestCase):
    """The choice and the step at one-sided 97.5 % bounds, the others at 98.75 %
    two-sided; each prediction scored hit and miss; the retries stopped only
    for a reason the baseline shares."""

    def test_the_choice_and_the_step_use_one_sided_bounds(self):
        _, comps, gd = reading(GRun(noisy(GAIN, run_sd=0.02)))
        seen = set()
        for c in comps:
            if c["family"] == "choice":
                vals, gone = gd.d(GR.MTP[0], GR.MTP[1], c["level"])
            elif c["family"] == "step":
                vals, gone = gd.step(c["arm"])
            else:
                continue
            seen.add(c["family"])
            one = GR.estimate(vals, 0.95, gone)
            two = GR.estimate(vals, GR.LEVEL4, gone)
            self.assertEqual((c["est"]["lo"], c["est"]["hi"]), (one["lo"], one["hi"]), c["family"])
            self.assertNotEqual((c["est"]["lo"], c["est"]["hi"]), (two["lo"], two["hi"]), c["family"])
        self.assertEqual(seen, {"choice", "step"})
        for c in comps:
            if c["family"] in ("question", "decision", "positive"):
                self.assertEqual(c["est"]["level"], GR.LEVEL4, c["family"])

    def scored(self, effects) -> dict:
        data, comps, gd = reading(GRun(noisy(effects, run_sd=0.02)))
        return {k.split(".")[0]: v for k, v in GR.predictions(gd, comps, set(), False)}

    def test_each_prediction_hit_and_missed(self):
        lo, hi = GR.registered_retention_range()
        top = 130048
        # every arm decodes at the baseline's retention at the top level, times its own gain there
        ret = (lo + hi) / 2
        hit = dict(GAIN)
        hit[("baseline", top)] = math.log(ret)
        hit[("spec-mtpe-n1", top)] = math.log(1.30 * 0.85 * ret)
        hit[("spec-mtpe-n2", top)] = math.log(1.35 * 0.80 * ret)
        got = self.scored(hit)
        for n in ("1", "3", "4", "5"):
            self.assertTrue(got[n].startswith("hit"), (n, got[n]))
        ret = min(1.0, hi * 1.1)
        miss = dict(GAIN)
        miss[("baseline", top)] = math.log(ret)
        miss[("spec-mtpe-n1", top)] = math.log(1.30 * ret)
        miss[("spec-mtpe-n2", top)] = math.log(1.35 * 1.10 * ret)
        got = self.scored(miss)
        for n in ("1", "3", "4", "5"):
            self.assertTrue(got[n].startswith("miss"), (n, got[n]))

    def test_the_retries_stop_only_for_a_reason_the_baseline_shares(self):
        def att(arm, ok):
            return {"round": "sq1", "answered": True, "attempt": 1, "ok": ok, "arm": arm,
                    "why": "" if ok else "its argv differs from the registration"}
        mtp_only = [att(a, False) for a in GR.MTP for _ in range(3)] + [att(GR.BASE, True) for _ in range(6)]
        self.assertIsNone(GR.common_reason(mtp_only))
        shared = [att(a, False) for a in GR.MTP for _ in range(3)] + [att(GR.BASE, False)] + \
            [att(GR.BASE, True) for _ in range(5)]
        self.assertEqual(GR.common_reason(shared), ("its argv differs from the registration", 7, 12))


class TheDecision(unittest.TestCase):
    """The registered rule over judged comparisons; a comparison not judged gives
    no decision unless every way it could go gives the same one."""

    def comps(self, d1, d2, ch, judged=None):
        judged = judged or {}
        out = []
        for lv, (a, b, c) in zip((65536, 130048), zip(d1, d2, ch)):
            for fam, arm, lo, hi in (("decision", "spec-mtpe-n1", a, a + 0.1), ("decision", "spec-mtpe-n2", b, b + 0.1),
                                     ("choice", "spec-mtpe-n1 against spec-mtpe-n2", c - 0.1, c)):
                out.append({"family": fam, "arm": arm, "level": lv, "est": {"lo": lo, "hi": hi},
                            "judged": judged.get((fam, arm, lv), True)})
        return out

    def test_the_rule(self):
        up, flat, slow, even = 0.02, 0.0, -0.03, 0.0
        cases = [((up, up), (flat, flat), (even, even), "depth 1"),
                 ((up, up), (up, up), (slow, slow), "depth 2"),
                 ((up, up), (up, up), (slow, even), "depth 1"),
                 ((flat, up), (up, up), (even, even), "depth 2"),
                 ((flat, up), (flat, up), (even, even), "no speculation")]
        for d1, d2, ch, want in cases:
            self.assertEqual(GR.decision(self.comps(d1, d2, ch), 130048), (want, ""), (d1, d2, ch))
        # depth 1's bound at 65,536 not judged, and its other below 1.01: no speculation either way
        c = self.comps((up, flat), (flat, flat), (even, even), {("decision", "spec-mtpe-n1", 65536): False})
        self.assertEqual(GR.decision(c, 130048)[0], "no speculation")
        # depth 1 above 1.01 at both, the choice at the top level not judged: depth 1 or depth 2
        c = self.comps((up, up), (up, up), (slow, slow), {("choice", "spec-mtpe-n1 against spec-mtpe-n2", 130048): False})
        self.assertIsNone(GR.decision(c, 130048)[0])


class TheDescribedMeasures(unittest.TestCase):
    """analysis/g_more.py: drafting differenced per instance, the copy measure, rho."""

    def test_drafting_is_differenced_per_instance_with_the_warmup_first(self):
        t = scratch()
        line = ("spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1  {g}  {g}, #gen drafts =  {g}, "
                "#acc drafts = 1, #gen tokens = 1, #acc tokens = 1, dur(b,g,a) = 0.007, {d}, 0.262 ms\n")
        (t / "s1.log").write_text("".join(line.format(g=g, d=d) for g, d in ((1, 10.0), (5, 30.0), (9, 70.0))))
        (t / "s2.log").write_text("".join(line.format(g=g, d=d) for g, d in ((1, 1.0), (3, 6.0))))
        rec = {"_dir": str(t), "servers": [{"instance": 1, "server_log": "s1.log"}, {"instance": 2, "server_log": "s2.log"}],
               "rows": [{"tag": "a", "server_instance": 1}, {"tag": "b", "server_instance": 1},
                        {"tag": "c", "server_instance": 2}]}
        self.assertEqual(GM.drafting_by_instance(rec), {(1, "a"): 20.0, (1, "b"): 40.0, (2, "c"): 5.0})
        # a log whose lines do not pair with its answered requests gives nothing for that instance
        rec["rows"].append({"tag": "d", "server_instance": 2})
        self.assertEqual(GM.drafting_by_instance(rec), {(1, "a"): 20.0, (1, "b"): 40.0})

    def test_acceptance_by_position_is_read_per_instance_with_the_warmup_first(self):
        t = scratch()
        line = "slot print_timing: id  0 | task {k} |      acc per pos = ({p})\n"
        (t / "s1.log").write_text("".join(line.format(k=k, p=p) for k, p in
                                          ((0, "0.500, 0.100"), (1, "0.800, 0.300"), (2, "0.700, 0.200"))))
        (t / "s2.log").write_text("".join(line.format(k=k, p=p) for k, p in ((0, "0.400"), (1, "0.900"))))
        rec = {"_dir": str(t), "servers": [{"instance": 1, "server_log": "s1.log"}, {"instance": 2, "server_log": "s2.log"}],
               "rows": [{"tag": "a", "server_instance": 1}, {"tag": "b", "server_instance": 1},
                        {"tag": "c", "server_instance": 2}]}
        self.assertEqual(GM.acceptance_by_position(rec),
                         {(1, "a"): [0.8, 0.3], (1, "b"): [0.7, 0.2], (2, "c"): [0.9]})
        rec["rows"].append({"tag": "d", "server_instance": 2})
        self.assertEqual(GM.acceptance_by_position(rec), {(1, "a"): [0.8, 0.3], (1, "b"): [0.7, 0.2]})

    def test_the_step_and_drafting_are_means_over_the_same_requests(self):
        def att(arm, tag, ms, acc, k=1):
            return {"arm": arm, "level": 1024, "round": "sq1", "block": 0, "instance": k, "tag": tag,
                    "row": {"predicted_ms": ms, "predicted_n": 101, "log_accepted": acc}}
        tab = {1: att("baseline", "a", 500.0, 0), 2: att("spec-mtpe-n1", "a", 600.0, 50),
               3: att("spec-mtpe-n1", "b", 900.0, 50)}
        # drafting is read for request a only; b's step is left out with it
        with mock.patch.object(GM, "drafting_by_instance", lambda rec: {(1, "a"): 100.0}):
            split = GM.step_split(tab, {("sq1", "spec-mtpe-n1", 0): {}}, [1024])
        got = split[("spec-mtpe-n1", 1024)]
        self.assertEqual((got["n"], got["step"], got["draft"], got["rest"]), (1, 12.0, 2.0, 10.0))
        self.assertEqual(split[("baseline", 1024)]["plain"], 5.0)

    def test_a_requests_place_since_a_restart_counts_every_request_of_its_server(self):
        def att(tag, t):
            return {"arm": "baseline", "level": 1024, "round": "sq1", "block": 0, "instance": 1, "tag": tag,
                    "row": {"predicted_ms": 100.0, "predicted_n": 11, "t_start": t}}
        tab = {(i, tag): att(tag, i) for i, tag in enumerate(("a", "b", "c"))}
        self.assertEqual(sorted(k for k, xs in GM.since_restart(tab).items()), [("baseline", "0"), ("baseline", "1"),
                                                                                ("baseline", "2")])
        self.assertEqual(sorted(GM.since_restart(tab, only={(2, "c")})), [("baseline", "2")])

    def test_the_copy_measure_and_rho(self):
        prompt = list(range(100))
        gen = [500, 501] + list(range(10, 18)) + [600] + list(range(30, 37))
        # eight tokens copied of 18; the run of seven is too short
        self.assertAlmostEqual(GM.copy_share(gen, prompt), 8 / 18)
        split = {("spec-mtpe-n1", 1024): {"plain": 7.0, "step": 10.0, "draft": 1.0, "rest": 9.0},
                 ("spec-mtpe-n1", 130048): {"plain": 9.0, "step": 14.0, "draft": 2.0, "rest": 12.0}}
        self.assertEqual(GM.rho(split, "spec-mtpe-n1", 130048), (0.5, 1.5))
        self.assertEqual(sorted(GM.model_rho()), ["M1 shared", "M2 per query", "M3 per pass"])
        self.assertTrue(GM.names_answer("He walked as far as Oxford street, then left.", "Oxford Street."))
        self.assertFalse(GM.names_answer("Bond Street", "Oxford Street."))

    def test_it_reads_a_run(self):
        run = GRun(noisy(GAIN))
        d = run.save()
        p = subprocess.run([PY, str(ROOT / "analysis" / "g_more.py"), str(d), "--gguf", str(d / "none.gguf")],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("## The step split", p.stdout)
        self.assertIn("not counted: ", p.stdout)        # no tokenizer in the test
        # every result by arm and level, and again for each genre
        for part in ("", " (book)", " (code)"):
            for head in ("## The step split", "## Clocks and power", "## Prompt time and wall time",
                         "## Acceptance and tokens a step", "## Acceptance by draft position", "## Text against the baseline",
                         "## Answers", "## Tokens before and after </think>, and the copy measure",
                         "## Rate against requests since a restart"):
                self.assertTrue(re.search("^" + re.escape(head + part) + r"(?: \(|$)", p.stdout, re.M), head + part)


if __name__ == "__main__":
    unittest.main()
