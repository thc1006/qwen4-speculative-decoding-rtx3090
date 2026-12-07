"""Phase G's harness, stage 1: bench/retest_runner.py under BENCH_PROMPTS=longctx
and BENCH_RESUME=on, bench/d_argv_check.py --g1-ctx, and bench/run_d.sh with
D_RUN=g1 and D_PILOT=load-g1 (bench/G_HARNESS.md).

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
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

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


def write_prompts(repo: Path, extra_levels: tuple = (), drop: tuple = ()) -> tuple[str, dict]:
    """A manifest of synthetic prompt files with the real manifest's counts and
    server model; returns (its sha256, {marker: tokens})."""
    real = json.loads((ROOT / "bench" / "g_prompts_manifest.json").read_text())
    pdir = repo / "bench" / "g_build" / "prompts"
    pdir.mkdir(parents=True, exist_ok=True)
    man = {k: v for k, v in real.items() if k != "prompts"}
    man["prompts"] = []
    counts = {}
    for p in real["prompts"]:
        for lv in (p["length"], *([x for x in extra_levels] if p["length"] == 130048 else [])):
            q = dict(p, length=lv, file=f"{p['doc']}__{lv}.json")
            n = p["n_tokens"]["on"] - (130048 - lv if lv in extra_levels else 0)
            q["n_tokens"] = {"on": n, "off": n + 1}
            body = {"doc": p["doc"], "length": lv, "system": "You are a helpful assistant.",
                    "user": f"Below is an excerpt. {marker(p['doc'], lv)} Question: what?"}
            raw = (json.dumps(body, sort_keys=True, indent=1) + "\n").encode()
            if (p["doc"], lv) not in drop:
                (pdir / q["file"]).write_bytes(raw)
            q["file_sha256"] = hashlib.sha256(raw).hexdigest()
            man["prompts"].append(q)
            counts[marker(p["doc"], lv)] = n
    if extra_levels:
        man["lengths"] = sorted(set(man["lengths"]) | set(extra_levels))
    raw = (json.dumps(man, indent=1, sort_keys=True) + "\n").encode()
    (repo / "bench" / "g_prompts_manifest.json").write_bytes(raw)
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

    def __init__(self, conf: dict | None = None, extra_levels: tuple = ()):
        self.t = scratch()
        self.repo = self.t / "repo"
        (self.repo / "bench").mkdir(parents=True)
        for f in ("bench/retest_runner.py", "bench/g_sources.json", "bench/vram_temp.py",
                  "bench/prompts/mt_bench_question.jsonl",
                  "bench/d_argv_check.py", "analysis/d_report.py", "analysis/a_report.py"):
            (self.repo / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, self.repo / f)
        self.sha, self.counts = write_prompts(self.repo, extra_levels)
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
             "BENCH_CTX": "131072", "BENCH_KV": "f16", "BENCH_RESUME": "on", "BENCH_ENGRAM": "copy",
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
        try:
            return subprocess.run(argv, cwd=self.repo, env=self.env(**env), capture_output=True, text=True,
                                  timeout=timeout)
        finally:
            self.stop_fakes()

    def popen(self, **env) -> subprocess.Popen:
        return subprocess.Popen([PY, str(self.repo / "bench" / "retest_runner.py")], cwd=self.repo,
                                env=self.env(**env), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def stop_fakes(self) -> None:
        for f in self.state.glob("argv_*.json"):
            pid = int(f.stem.split("_")[1])
            with contextlib.suppress(OSError, ProcessLookupError):
                if "fake_g_server" in Path(f"/proc/{pid}/cmdline").read_text(errors="replace"):
                    os.kill(pid, signal.SIGKILL)

    def alive_fakes(self) -> list[int]:
        out = []
        for f in self.state.glob("argv_*.json"):
            pid = int(f.stem.split("_")[1])
            with contextlib.suppress(OSError):
                st = Path(f"/proc/{pid}/stat").read_text()
                if "fake_g_server" in Path(f"/proc/{pid}/cmdline").read_text(errors="replace") \
                        and st[st.rindex(")") + 2] != "Z":
                    out.append(pid)
        return out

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


_KIT_MOD = None


def runner_module():
    """One loaded runner of a plain kit, for the pure functions."""
    global _KIT_MOD
    if _KIT_MOD is None:
        _KIT_MOD = GKit().load()
    return _KIT_MOD


# --------------------------------------------------------------- the prompts --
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
        self.assertIn("has no prompt for", p.stderr)
        self.assertIn("at 121856", p.stderr)
        p = k.run(BENCH_CTX="65536")
        self.assertIn("is not one of 131072, 122880, 114688", p.stderr)
        k = GKit(extra_levels=(121856,))
        m = k.load(BENCH_CTX="122880")
        self.assertEqual([t for t, _, _ in m.PROMPTS], registered_tags(121856))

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
        m = runner_module()
        for arm in ("baseline", "spec-mtpe-n1", "spec-mtpe-n2"):
            cmd = m.arm_server_cmd(arm)
            i = cmd.index("-c")
            self.assertEqual(cmd[i:i + 2], ["-c", "131072"], arm)
            self.assertEqual(cmd[cmd.index("-ctk"):cmd.index("-ctk") + 4], ["-ctk", "f16", "-ctv", "f16"], arm)
            for f in ("-ub", "-b", "--ubatch-size", "--batch-size"):
                self.assertNotIn(f, cmd, arm)
            self.assertEqual(m.arm_problems([arm]), [], arm)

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
        self.assertGreaterEqual(h["since_request_s"], 2)
        self.assertLess(h["since_request_s"], 3.5)
        self.assertGreaterEqual(h["since_ready_s"], h["since_request_s"])
        self.assertEqual(h["crash_gate"]["returncode"], 0)
        self.assertEqual((k.state / "gate.log").read_text().strip(), "--expect-zeroed 2130,9751")
        for f in ("RUN_COMPLETE.json", "RUN_FAILED.json"):
            self.assertFalse((k.out / f).exists(), f)
        self.assertEqual(len(k.bodies()), 3)        # the warm-up, the first request and the hung one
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
        for f in ("RUN_COMPLETE.json", "RUN_FAILED.json"):
            self.assertFalse((k.out / f).exists())
        self.assertEqual(k.bodies(), [])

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
            k.stop_fakes()
        self.assertEqual(p.returncode, 6, out + err)
        self.assertIn("is gone", json.loads((k.out / "DRIVER_GONE.json").read_text())["reason"])
        self.assertEqual(len(k.bodies()), 2)
        self.assertEqual(k.alive_fakes(), [])
        self.assertFalse((k.out / "RUN_COMPLETE.json").exists())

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
  bench/g_prompts.py) echo "g_prompts $*" >> "@STATE@/gprompts.log"
    [ -e "@STATE@/gprompts_fail" ] && { echo "book-armadale__65536.json differs"; exit 1; }; echo "check: 32 prompts as the manifest"; exit 0 ;;
  bench/g_control.py) echo "g_control $*" >> "@STATE@/gcontrol.log"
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
  hangfile) echo '{"tag": "g_b1_65536"}' > "$BENCH_OUT/HANG.json"; echo '{}' > "$BENCH_OUT/RUN_FAILED.json"; exit 1 ;;
  load5) echo '{"tag": "g_b1_130048"}' > "$BENCH_OUT/LOAD_STOPPED.json"; exit 5 ;;
  loadfile) echo '{"tag": "g_b1_130048"}' > "$BENCH_OUT/LOAD_STOPPED.json"; echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
  sleep) trap 'echo TERM >> "@STATE@/runner_termed"; exit 143' TERM
         touch "@STATE@/runner_running"; while :; do sleep 0.2; done ;;
esac
exit 0
'''


class DKit:
    """bench/run_d.sh in a repo copy, with the runner, the controls and the
    reports replaced by stubs, and sudo, nvidia-settings and nvidia-smi by
    tests.test_prefill_replay's stubs, which keep the offsets in a file."""

    def __init__(self):
        t = self.t = scratch()
        repo = self.repo = t / "repo"
        for f in ("bench/run_d.sh", "bench/gpu_state.sh", "bench/gpu_telemetry.sh", "bench/fetch_drafter.sh",
                  "bench/d_argv_check.py", "bench/retest_runner.py", "bench/vram_temp.py", "bench/e_control.py",
                  "bench/f_control.py", "bench/quiet_host.py", "bench/prompts/mt_bench_question.jsonl",
                  "bench/g_sources.json", "analysis/d_report.py", "analysis/a_report.py"):
            (repo / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, repo / f)
        self.sha, _ = write_prompts(repo)
        reg = (ROOT / "PREREGISTRATION.md").read_text()
        assert reg.count(REAL_SHA) == 1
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
    """bench/run_d.sh item 7, with tests.test_prefill_replay.TheZeroedOffsets's cases carried over."""

    limit = 240

    def drive(self, k: DKit, modes=None, retries=None, on_start=None, stderr=subprocess.PIPE,
              stdout=subprocess.PIPE, **env):
        for d, mode in (modes or {}).items():
            (k.state / f"mode_{d}").write_text(mode)
        for n, text in (retries or {}).items():
            (k.state / f"retries_{n}").write_text(text)
        env = {"D_RUN": "g1", **env}
        try:
            p = TR.run_bounded(["bash", str(k.repo / "bench" / "run_d.sh")], k.env(**env), self.limit, on_start,
                               stderr=stderr, stdout=stdout)
        finally:
            # the GPU sampler stub runs in a session of its own: whatever the driver did, none is left
            left = TR.samplers(k.repo / "results")
            for pid in left:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
        if p is None:
            self.fail(f"the driver did not finish within {self.limit} s")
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
        k = DKit()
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
        k = DKit()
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
        k = DKit()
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
            k = DKit()
            p, out = self.drive(k, modes={"sq1": mode})
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn(why, p.stderr)
            self.assertIn(why, (out / "STOPPED.txt").read_text())
            self.assertEqual(k.assigns(), SET + RESTORE, mode)
            self.restored(k, p, out)
            self.assertFalse((out / "RUN_COMPLETE").exists())

    def test_a_hang_or_a_stopped_pilot_stops_the_run_before_the_end_markers(self):
        for mode, env, why in (("hang4", {}, "hang: sq1"), ("rc4", {}, "hang: sq1"), ("hangfile", {}, "hang: sq1"),
                               ("load5", {"D_RUN": None, "D_PILOT": "load-g1"}, "load failure: g1"),
                               ("loadfile", {"D_RUN": None, "D_PILOT": "load-g1"}, "load failure: g1")):
            k = DKit()
            d = "g1" if env else "sq1"
            p, out = self.drive(k, modes={d: mode}, **env)
            self.assertEqual(p.returncode, 2, (mode, p.stderr))
            self.assertIn(why, p.stderr, mode)
            self.assertIn(why, (out / "STOPPED.txt").read_text(), mode)
            self.assertFalse((out / "RUN_COMPLETE").exists(), mode)
            self.assertEqual(k.assigns(), SET + RESTORE, mode)
            self.restored(k, p, out)
            self.assertNotIn("retry", k.runs_log(), mode)

    def test_a_signal_restores(self):
        for sig, code in ((signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, 129)):
            k = DKit()
            p, out = self.drive(k, modes={"sq1": "sleep"}, on_start=self.term_when_running(k, sig))
            self.assertEqual(p.returncode, code, p.stderr)
            self.assertEqual(k.assigns(), SET + RESTORE, sig)
            self.restored(k, p, out)
            self.assertIn(f"stopped by signal {sig.name}", (out / "STOPPED.txt").read_text())
            self.assertFalse((out / "RUN_COMPLETE").exists())

    def test_the_runner_is_stopped_before_the_restore_and_ended_after_it(self):
        k = DKit()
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

    def test_an_interrupt_during_the_set_still_restores(self):
        k = DKit()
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
            k = DKit()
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
            k = DKit()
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
        k = DKit()
        (k.state / "nvs_restore_fails").write_text("")
        p, out = self.dead_pipe(k, "stderr")
        self.assertEqual(p.returncode, 3, p.stdout)
        self.assertTrue((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertFalse((out / "RUN_COMPLETE").exists())
        self.assertFalse((k.repo / ".gpu-in-use.lock").exists())
        self.assertTrue((out / "kernel.log").exists())
        self.assertIn("-i 0 -pl 420", (k.state / "smi.log").read_text().splitlines())
        k = DKit()
        p, out = self.dead_pipe(k, "stdout")
        self.assertEqual(p.returncode, 141, p.stderr)
        self.assertIn("stopped by signal SIGPIPE", (out / "STOPPED.txt").read_text())
        self.assertEqual(k.assigns(), SET + RESTORE)
        self.assertEqual(k.offsets(), "100 800")
        self.assertFalse((out / "OFFSETS_NOT_RESTORED").exists())
        k = DKit()
        (k.state / "nvs_restore_fails").write_text("")
        p, out = self.dead_pipe(k, "stdout")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertTrue((out / "OFFSETS_NOT_RESTORED").exists())

    def test_a_signal_with_stderr_on_a_pipe_without_a_reader_exits_as_a_signal(self):
        k = DKit()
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
        k = DKit()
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
            k = DKit()
            (k.state / setup).write_text(content)
            for env in ({}, {"D_RUN": None, "D_PILOT": "load-g1"}):
                p, out = self.drive(k, **env)
                self.assertIn(text, p.stderr, setup)
                self.nothing_ran(k, p, out)

    def test_no_other_run_assigns_the_offsets(self):
        for env in ({"D_RUN": "d1"}, {"D_RUN": "d2"}, {"D_RUN": "d3"}, {"D_RUN": "e1"}, {"D_RUN": "f1"},
                    {"D_RUN": None, "D_PILOT": "load"}, {"D_RUN": None, "D_PILOT": "load-e1"},
                    {"D_RUN": None, "D_PILOT": "load-f1"}):
            k = DKit()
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
        self.assertIn("tests.test_phase_g", src)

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
        (k.repo / "PREREGISTRATION.md").write_text(reg + add)
        subprocess.run(["git", "-C", str(k.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "commit", "-qam", "addendum"], check=True)
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], "1024:200,16384:200,65536:400,130048:700")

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


def wait_until(cond, limit: float = 30.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        with contextlib.suppress(OSError, ValueError, IndexError):
            if cond():
                return True
        time.sleep(0.05)
    return False


if __name__ == "__main__":
    unittest.main()
