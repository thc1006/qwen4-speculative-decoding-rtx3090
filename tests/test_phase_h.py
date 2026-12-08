"""Phase H's harness (bench/H_HARNESS.md), stage 1: bench/h_builds.py, bench/retest_runner.py
under BENCH_PROMPTS=h100 with a second binary, bench/d_argv_check.py --h1, and bench/run_d.sh
with D_RUN=h1 and D_PILOT=load-h1.

No GPU and no llama-server: tests/fake_g_server.py stands in for both builds' servers (the
#33778 one names its own commit), each behind a llama-server wrapper in a directory that holds
every file the record lists, with fake contents; the record is written for the test, in the
committed record's format, with those files' sha256. Stub binaries for sudo, nvidia-smi and
nvidia-settings shadow the real ones on PATH (each kit checks that they do before it runs
anything). Every fake server a test started is stopped when the test ends.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import tests.test_phase_g as TG

ROOT = Path(__file__).resolve().parents[1]
PY = TG.PY
GATE = TG.GATE
EXTRA = TG.EXTRA
RECORD_REL = "docs/builds/a274a3948-pr33778.PROVENANCE.txt"
H1_ARMS = ["baseline", "spec-mtpe-n1", "spec-mtpe-n2", "baseline-pr33778", "spec-mtpe-n1-pr33778",
           "spec-mtpe-n2-pr33778"]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HB = _load(ROOT / "bench" / "h_builds.py", "h_builds_under_test")
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402


def tearDownModule():
    # the kits come from tests.test_phase_g's scratch(), which that module's teardown alone would remove
    TG.tearDownModule()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def phase_h_section(text: str | None = None) -> str:
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8") if text is None else text
    m = re.search(r"^## Phase H:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase H:` section"
    return m.group(0)


def add_to_phase_h(reg: str, text: str) -> str:
    """The registration with `text` at the end of Phase H's section."""
    m = re.search(r"^## Phase H:.*?(?=^## |\Z)", reg, re.M | re.S)
    assert m
    head, tail = reg[:m.end()], reg[m.end():]
    return head.rstrip("\n") + "\n" + text + ("\n" + tail if tail else "\n")


# --------------------------------------------------------------- fake builds --
# the committed record's names: its regular files and its symlinks, read, not typed
REAL = HB.read_record(None)
NAMES = sorted(REAL["stock"]["files"])
LINKS = dict(REAL["stock"]["links"])
REAL_RECORD_SHA = HB.registered_record_sha((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"))


def make_bin(d: Path, build: str, server_text: str | None) -> None:
    """Every regular file and symlink the record lists, in `d`, with contents of this build's own;
    llama-server is `server_text`, or the file already there when that is None."""
    d.mkdir(parents=True, exist_ok=True)
    for n in NAMES:
        if n == "llama-server" and server_text is None:
            continue
        (d / n).write_text(server_text if n == "llama-server" else f"{build} {n}\n")
        (d / n).chmod(0o755)
    for n, target in LINKS.items():
        os.symlink(target, d / n)


def make_clone(t: Path) -> tuple[Path, str, str]:
    """A git repository standing in for the #33778 clone, its build/ ignored: (clone, HEAD, tree)."""
    clone = t / "pr" / "llama.cpp"
    clone.mkdir(parents=True)
    g = ["git", "-C", str(clone), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*g, "init", "-q"], check=True)
    (clone / ".gitignore").write_text("build/\n")
    (clone / "qwen4exp.cpp").write_text("// the patched source\n")
    subprocess.run([*g, "add", "-A"], check=True)
    subprocess.run([*g, "commit", "-qm", "the cherry-pick"], check=True)

    def rev(x: str) -> str:
        return subprocess.run([*g, "rev-parse", x], capture_output=True, text=True, check=True).stdout.strip()
    return clone, rev("HEAD"), rev("HEAD^{tree}")


def record_text(clone: Path, head: str, tree: str, stock_dir: Path, base: str | None = None,
                runpath: Path | None = None, this_commit: str | None = None) -> str:
    """A record in the committed one's format for the two fake builds: the stock build's base
    commit is the committed record's, the #33778 build's HEAD and tree are the fake clone's."""
    base = base or REAL["stock"]["commit"]
    alt = clone / "build" / "bin"
    runpath = runpath or alt
    this_commit = this_commit or head[:9]
    lines = ["PROVENANCE: llama.cpp, two fake builds for tests/test_phase_h.py", "",
             "== Source tree ==", f"directory: {clone}",
             f"base commit:        {base}  the stock build's",
             f"result HEAD:        {head}  (parent {base})", f"result HEAD tree:   {tree}", "",
             "== Version ==",
             f"this:  version: 1.1.1-dev (build 12993, commit {this_commit}) built with GNU 14.2.0 for Linux x86_64 ",
             f"stock: version: 1.1.1-dev (build 12992, commit {base[:9]}) built with GNU 14.2.0 for Linux x86_64 ",
             "", "== Linked libraries (ldd, build directory replaced by <BIN>) ==", f"RUNPATH: {runpath}:", "",
             "== sha256 (files, symlinks resolved; stock build alongside) ==",
             "  file                                     this build                                                        "
             "stock build (same)"]
    for n in sorted([*NAMES, *LINKS]):
        if n in LINKS:
            lines.append(f"  {n:40s} -> {LINKS[n]}")
        else:
            this = sha256_bytes((alt / n).read_bytes())
            stock = sha256_bytes((stock_dir / n).read_bytes())
            lines.append(f"  {n:40s} {this}  differs: {stock}")
    lines += ["", "== Main clone untouched ==", ""]
    return "\n".join(lines)


def write_record(repo: Path, clone: Path, head: str, tree: str, **kw) -> str:
    raw = record_text(clone, head, tree, repo / "llama.cpp" / "build" / "bin", **kw).encode()
    (repo / RECORD_REL).parent.mkdir(parents=True, exist_ok=True)
    (repo / RECORD_REL).write_bytes(raw)
    return sha256_bytes(raw)


def wrapper(conf: Path) -> str:
    return f'#!/bin/bash\nexec {PY} {ROOT / "tests" / "fake_g_server.py"} --conf {conf} "$@"\n'


# ---------------------------------------------------------------- the runner --
class HKit(TG.GKit):
    """tests.test_phase_g.GKit with Phase H's two builds: the stock one under the copy's
    llama.cpp/build/bin, the #33778 one in a fake clone's build/bin, each llama-server the fake
    server (the #33778 one naming the clone's commit), their record, and h_prompts.jsonl."""

    def __init__(self, conf: dict | None = None, pr_conf: dict | None = None):
        super().__init__(conf)
        for f in ("bench/h_builds.py", "bench/prompts/h_prompts.jsonl"):
            (self.repo / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, self.repo / f)
        raw = (self.repo / "bench" / "prompts" / "h_prompts.jsonl").read_bytes()
        self.file_sha = sha256_bytes(raw)
        self.prompts = [json.loads(x) for x in raw.decode().splitlines()]
        self.stock = self.repo / "llama.cpp" / "build" / "bin"
        self.clone, self.head, self.tree = make_clone(self.t)
        self.alt_dir = self.clone / "build" / "bin"
        self.pr_conf = {**self.conf, "build": f"12993 ({self.head[:9]})", **(pr_conf or {})}
        (self.t / "conf_pr.json").write_text(json.dumps(self.pr_conf))
        make_bin(self.stock, "stock", wrapper(self.t / "conf.json"))
        make_bin(self.alt_dir, "pr33778", wrapper(self.t / "conf_pr.json"))
        self.server = self.stock / "llama-server"
        self.alt = self.alt_dir / "llama-server"
        self.rec_sha = write_record(self.repo, self.clone, self.head, self.tree)
        self.builds = HB.read_record(self.rec_sha, self.repo)

    def set_conf(self, **kw) -> None:
        super().set_conf(**kw)
        self.pr_conf.update(kw)
        (self.t / "conf_pr.json").write_text(json.dumps(self.pr_conf))

    def env(self, **env) -> dict:
        return super().env(**{"BENCH_PROMPTS": "h100", "BENCH_CTX": "16384", "BENCH_KV": None,
                              "BENCH_PROMPT_MANIFEST_SHA": None, "LLAMA_SERVER_BIN": str(self.server),
                              "BENCH_PROMPT_FILE_SHA": self.file_sha, "BENCH_ALT_SERVER_BIN": str(self.alt),
                              "BENCH_BIN_SUFFIX": "-pr33778", "BENCH_BUILD_RECORD_SHA": self.rec_sha, **env})

    def tags(self, n: int | None = None) -> list[str]:
        return [p["tag"] for p in self.prompts][:n]

    def user(self, tag: str) -> str:
        return next(p["user"] for p in self.prompts if p["tag"] == tag)

    def lib(self, build: str) -> dict:
        return HB.expected_lib_hashes(self.builds[build])


_HKIT_MOD = None


def h_module():
    """One loaded runner of a plain kit, for the pure functions."""
    global _HKIT_MOD
    if _HKIT_MOD is None:
        _HKIT_MOD = HKit().load()
    return _HKIT_MOD


class TheBuilds(unittest.TestCase):
    """Item 1: bench/h_builds.py."""

    def test_the_committed_record_parses_to_15_files_per_build_with_the_hashes_it_prints(self):
        text = (ROOT / RECORD_REL).read_text(encoding="utf-8")
        # the record's own lines, read here with another pattern
        rows = re.findall(r"^  (\S+)\s+([0-9a-f]{64})  differs: ([0-9a-f]{64})$", text, re.M)
        self.assertEqual(len(rows), 15)
        b = HB.read_record(None)
        for build in ("stock", "pr33778"):
            self.assertEqual(len(b[build]["files"]), 15, build)
        self.assertEqual(b["pr33778"]["files"], {n: this for n, this, _ in rows})
        self.assertEqual(b["stock"]["files"], {n: stock for n, _, stock in rows})
        self.assertEqual(len(b["stock"]["links"]), len(re.findall(r"^  \S+\s+-> \S+$", text, re.M)))
        # the two the registration names, as it names them
        sec = HB.joined(phase_h_section())
        server = re.search(r"`llama-server` ([0-9a-f]{64})", sec).group(1)
        lib = re.search(r"`libllama\.so\.1\.1\.1`, the library whose source changed, ([0-9a-f]{64})", sec).group(1)
        self.assertEqual(b["pr33778"]["files"]["llama-server"], server)
        self.assertEqual(b["pr33778"]["files"]["libllama.so.1.1.1"], lib)
        self.assertEqual(b["pr33778"]["tree"], re.search(r"its tree, which identifies the content, is ([0-9a-f]{40})",
                                                          sec).group(1))
        self.assertEqual(b["pr33778"]["commit"], re.search(r"Its commit is ([0-9a-f]{40})", sec).group(1))
        self.assertEqual((b["stock"]["version_commit"], b["pr33778"]["version_commit"]),
                         (re.search(r"stock:\s+version: .*?commit ([0-9a-f]+)\)", text).group(1),
                          re.search(r"this:\s+version: .*?commit ([0-9a-f]+)\)", text).group(1)))
        self.assertIn(f"`llama-server --version` prints `commit {b['pr33778']['version_commit']}`", sec)
        # the stock build's directory is the checkout's, as bench/run_d.sh has it; the other the record's
        self.assertEqual(b["stock"]["server"], str(ROOT / "llama.cpp" / "build" / "bin" / "llama-server"))
        directory = re.search(r"^directory: (\S+)$", text, re.M).group(1)
        self.assertEqual(b["pr33778"]["server"], f"{directory}/build/bin/llama-server")
        self.assertEqual(b["pr33778"]["clone"], directory)

    def test_a_record_with_one_byte_changed_is_refused(self):
        t = TG.scratch()
        (t / RECORD_REL).parent.mkdir(parents=True)
        raw = (ROOT / RECORD_REL).read_bytes()
        (t / RECORD_REL).write_bytes(raw)
        self.assertEqual(HB.read_record(REAL_RECORD_SHA, t)["pr33778"]["tree"], REAL["pr33778"]["tree"])
        i = raw.index(b"result HEAD tree:")
        (t / RECORD_REL).write_bytes(raw[:i] + b"R" + raw[i + 1:])
        with self.assertRaises(HB.RecordError) as cm:
            HB.read_record(REAL_RECORD_SHA, t)
        self.assertIn("not the registered", str(cm.exception))
        # and the CLI refuses with it
        p = subprocess.run([PY, str(ROOT / "bench" / "h_builds.py"), "--record-sha", "0" * 64, "show"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertIn("not the registered", p.stderr)

    def test_the_registered_sha_is_read_once_from_phase_hs_section(self):
        reg = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        self.assertEqual(HB.registered_record_sha(reg), sha256_bytes((ROOT / RECORD_REL).read_bytes()))
        line = f"`{RECORD_REL}` (sha256 {'1' * 64})"
        with self.assertRaises(HB.RecordError):
            HB.registered_record_sha(add_to_phase_h(reg, f"\n### Addendum\n\n{line}\n"))
        with self.assertRaises(HB.RecordError):
            HB.registered_record_sha(reg.replace(REAL_RECORD_SHA, "x"))
        # a pattern in another phase's section is not Phase H's
        g = TG.add_to_phase_g(reg, f"\n{line}\n")
        try:
            got = HB.registered_record_sha(g)
        except HB.RecordError as e:
            got = f"refused: {e}"
        self.assertEqual(got, REAL_RECORD_SHA)

    def test_a_record_whose_runpath_or_version_line_does_not_agree_is_refused(self):
        k = HKit()
        self.assertEqual(HB.parse_record(record_text(k.clone, k.head, k.tree, k.stock), k.repo)["pr33778"]["commit"],
                         k.head)
        for kw, why in (({"runpath": k.t / "elsewhere"}, "is not its directory's build/bin"),
                        ({"this_commit": "123456789"}, "not a prefix of")):
            try:
                HB.parse_record(record_text(k.clone, k.head, k.tree, k.stock, **kw), k.repo)
                got = "parsed"
            except HB.RecordError as e:
                got = str(e)
            self.assertIn(why, got, kw)

    def test_the_cli_gives_each_field(self):
        def get(*a):
            return subprocess.run([PY, str(ROOT / "bench" / "h_builds.py"), "get", *a], capture_output=True, text=True,
                                  timeout=60)
        p = get("pr33778", "version_commit")
        self.assertEqual((p.returncode, p.stdout), (0, REAL["pr33778"]["version_commit"] + "\n"))
        self.assertEqual(get("stock", "server").stdout.strip(), REAL["stock"]["server"])
        for bad in (("stock", "tree"), ("other", "server"), ("pr33778",)):
            self.assertEqual(get(*bad).returncode, 2, bad)

    def test_a_file_or_link_that_is_not_the_records_is_found_and_the_records_are_not(self):
        k = HKit()
        for b in ("stock", "pr33778"):
            self.assertEqual(HB.file_problems(b, k.builds[b]), [], b)
        p = subprocess.run([PY, str(k.repo / "bench" / "h_builds.py"), "--record-sha", k.rec_sha, "check-files"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("30 files of 2 builds, 0 differences", p.stdout)
        lib = next(n for n in NAMES if n.startswith("libllama.so"))
        (k.alt_dir / lib).write_text("another build\n")
        self.assertEqual(len(HB.file_problems("pr33778", k.builds["pr33778"])), 1)
        self.assertEqual(HB.file_problems("stock", k.builds["stock"]), [])
        link = next(n for n in LINKS if n.startswith("libggml-cuda"))
        (k.stock / link).unlink()
        os.symlink(lib, k.stock / link)
        self.assertIn("points to", " ".join(HB.file_problems("stock", k.builds["stock"])))
        p = subprocess.run([PY, str(k.repo / "bench" / "h_builds.py"), "--record-sha", k.rec_sha, "check-files"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 1, p.stdout)

    def test_the_runners_library_map_is_the_one_the_record_gives(self):
        k = HKit()
        m = k.load()
        for b, d in (("stock", k.stock), ("pr33778", k.alt_dir)):
            got = m._server_lib_hashes(str(d / "llama-server"))
            self.assertEqual(got, HB.expected_lib_hashes(k.builds[b]), b)
            self.assertEqual(len(got), len([n for n in NAMES if ".so" in n]), b)
        self.assertNotEqual(k.lib("stock"), k.lib("pr33778"))


class TheArgv(unittest.TestCase):
    """Items 2 and 3, and bench/d_argv_check.py --h1 (item 11)."""

    def test_each_h1_arm_is_phase_as_argv_with_its_own_binary(self):
        k = HKit()
        m = k.load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131")
        self.assertEqual(m.arm_problems(H1_ARMS), [])
        for arm in H1_ARMS:
            alt = arm.endswith("-pr33778")
            base = arm[:-len("-pr33778")] if alt else arm
            server = str(k.alt if alt else k.server)
            want = D.argv_of({"server_bin": server, "target": str(k.target)}, base)
            self.assertEqual(m.arm_server_cmd(arm), want, arm)
            self.assertEqual(m.arm_server_bin(arm), server, arm)
            self.assertEqual(m.arm_build(arm), "pr33778" if alt else "stock", arm)
            # the two builds' argv differ in the binary alone
            other = m.arm_server_cmd(base)
            self.assertEqual([i for i, (a, b) in enumerate(zip(m.arm_server_cmd(arm), other)) if a != b],
                             [3] if alt else [], arm)
            # Phase A's: q8_0 K/V at 16384, one slot, no ubatch
            cmd = m.arm_server_cmd(arm)
            self.assertEqual(cmd[cmd.index("-ngl"):cmd.index("-ngl") + 4], ["-ngl", "999", "-c", "16384"], arm)
            self.assertEqual(cmd[cmd.index("-ctk"):cmd.index("-ctk") + 4], ["-ctk", "q8_0", "-ctv", "q8_0"], arm)

    def test_the_names_resolve_with_the_suffix_outermost_and_without_it_as_before(self):
        m = h_module()
        self.assertEqual(m.parse_arm("spec-mtpe-n2-pr33778"),
                         {"base": "spec-mtpe-n2", "hardcap": False, "concurrency": None, "alt_pin": False,
                          "alt_bin": True})
        self.assertEqual(m.parse_arm("spec-mtpe-n2-p30")["base"], "spec-mtpe-n2-p30")
        self.assertFalse(m.parse_arm("spec-mtpe-n2-p30")["alt_bin"])
        self.assertIsNone(m.parse_arm("nope-pr33778"))
        self.assertIsNone(m.parse_arm("baseline-pr33778-pr33778"))
        # without the suffix a name's dict is what every manifest before Phase H recorded
        g = TG.runner_module()
        self.assertEqual(g.parse_arm("spec-mtpe-n2"), {"base": "spec-mtpe-n2", "hardcap": False,
                                                       "concurrency": None, "alt_pin": False})
        self.assertIsNone(g.parse_arm("spec-mtpe-n2-pr33778"))
        self.assertEqual(g.arm_server_bin("spec-mtpe-n2"), g.SERVER)

    def test_the_suffix_and_the_second_binary_are_phase_hs_and_go_together(self):
        k = HKit()
        for env, why in (({"BENCH_BIN_SUFFIX": None}, "go together"),
                         ({"BENCH_ALT_SERVER_BIN": None}, "go together"),
                         ({"BENCH_BIN_SUFFIX": "-c4"}, "ends like the concurrency suffix"),
                         ({"BENCH_BIN_SUFFIX": "-x/y"}, "not a name an arm may have"),
                         ({"BENCH_PIN_SUFFIX": "-pr33778", "BENCH_PIN_CPUS": "0-7", "BENCH_PIN_ALT_CPUS": "8-15",
                           "BENCH_THREADS": "8"}, "one ends with the other"),
                         ({"BENCH_BIN_SUFFIX": "-pr1"}, "not '-' and the name of the record's other build"),
                         ({"BENCH_BUILD_RECORD_SHA": None}, "needs BENCH_BUILD_RECORD_SHA"),
                         ({"BENCH_BUILD_RECORD_SHA": "0" * 64}, "refuses the builds' record"),
                         ({"BENCH_EXPECT_COMMIT": "a274a3948"}, "single values"),
                         ({"BENCH_EXPECT_LIB_SHA256": "0" * 64}, "single values"),
                         ({"BENCH_PROMPTS": "mtbench40", "BENCH_REQUEST_LIMITS": None},
                          "is Phase H's (BENCH_PROMPTS=h100), not mtbench40's")):
            p = k.run(**env)
            self.assertNotEqual(p.returncode, 0, env)
            self.assertIn(why, p.stderr, env)
        self.assertEqual(k.servers_started(), 0)

    def test_a_binary_that_is_not_its_builds_is_refused(self):
        k = HKit()
        # the two swapped: every arm would run the other build's binary
        m = k.load(LLAMA_SERVER_BIN=str(k.alt), BENCH_ALT_SERVER_BIN=str(k.server))
        probs = " ".join(m.arm_problems(["baseline", "baseline-pr33778"]))
        self.assertIn(f"LLAMA_SERVER_BIN={k.alt} is not the stock build's llama-server", probs)
        self.assertIn(f"BENCH_ALT_SERVER_BIN={k.server} is not the pr33778 build's llama-server", probs)
        p = k.run(LLAMA_SERVER_BIN=str(k.alt), BENCH_ALT_SERVER_BIN=str(k.server))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("is not the stock build's llama-server", p.stderr)
        self.assertEqual(k.load().arm_problems(["baseline", "baseline-pr33778"]), [])
        self.assertEqual(k.servers_started(), 0)

    def test_repeated_flags_cuts_the_argv_at_the_arms_own_binary(self):
        m = h_module()
        alt = ["taskset", "-c", "0-7", m.ALT_SERVER, "-c", "16384", "--x", "1"]
        self.assertEqual(m.repeated_flags(alt, m.ALT_SERVER), [])
        # cut at LLAMA_SERVER_BIN, which this argv does not hold, taskset's -c and the server's read as one
        self.assertEqual(m.repeated_flags(alt), ["-c"])
        k = HKit()
        m = k.load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8")
        # pinned, the argv starts with taskset -c, and the arm must still start
        self.assertEqual(m.arm_problems(["spec-mtpe-n1-pr33778"]), [])
        cmd = m.arm_server_cmd("spec-mtpe-n1-pr33778")
        self.assertEqual(cmd[:4], ["taskset", "-c", "0-7", str(k.alt)])

    def check(self, k: HKit, *args, **env) -> subprocess.CompletedProcess:
        return subprocess.run([PY, str(k.repo / "bench" / "d_argv_check.py"), *args], cwd=k.repo,
                              env=k.env(**{"BENCH_PIN_CPUS": "0-7", "BENCH_THREADS": "8", "BENCH_PORT": "18131",
                                           **env}),
                              capture_output=True, text=True, timeout=120)

    def test_the_argv_check_requires_each_arms_own_binary_and_phase_as_argv(self):
        k = HKit()
        p = self.check(k, "--h1", ",".join(H1_ARMS))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("6 arms, 0 differences", p.stdout)
        # the binaries swapped: the check takes each arm's binary from the record, not from the runner
        p = self.check(k, "--h1", ",".join(H1_ARMS), LLAMA_SERVER_BIN=str(k.alt), BENCH_ALT_SERVER_BIN=str(k.server))
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("6 arms, 6 differences", p.stdout)
        # Phase G's context, or f16 K/V, is not Phase A's argv
        for env in ({"BENCH_KV": "f16"}, {"BENCH_CTX": "131072"}):
            p = self.check(k, "--h1", "baseline-pr33778", **env)
            self.assertEqual(p.returncode, 1, (env, p.stdout))
        # without --h1 a suffixed arm is not an arm the report knows, and --h1 is Phase H's alone
        p = self.check(k, "--h1", "baseline", BENCH_PROMPTS="mtbench40", BENCH_PROMPT_FILE_SHA=None,
                       BENCH_ALT_SERVER_BIN=None, BENCH_BIN_SUFFIX=None, BENCH_BUILD_RECORD_SHA=None,
                       BENCH_RESUME=None)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("--h1 checks Phase H's environment", p.stdout)

    def test_every_earlier_run_starts_with_its_recorded_argv_and_requests(self):
        # A and A2 beside tests.test_phase_g's d1 to f1, byte for byte against their records
        for run in ("a_20261205_144004", "a2_20261206_172812"):
            env = TG.phase_env(run)
            m = TG.load_root_runner(env)
            man = json.loads((ROOT / "results" / run / "sq1" / "manifest.json").read_text())
            self.assertEqual(m.prompt_set_sha256(), man["prompt_set_sha256"], run)
            self.assertEqual(m.COMMON_ARGS, man["common_args"], run)
            recs = sorted((ROOT / "results" / run / "sq1").glob("*__rep0.json"))
            self.assertGreaterEqual(len(recs), 6, run)
            for f in recs:
                r = json.loads(f.read_text())
                self.assertEqual(m.arm_server_cmd(r["arm"]), r["argv"], (run, r["arm"]))
        # and g1, at its fallback context, every instance's argv from its records
        run = "g1_20261208_110258"
        env = TG.phase_env(run)
        k = TG.GKit(ctx=env["BENCH_CTX"])
        m = k.load(**{**env, "BENCH_PROMPT_MANIFEST_SHA": k.sha, "BENCH_OUT": str(k.out),
                      "BENCH_DRIVER_PID": str(os.getpid()), "BENCH_CRASH_GATE": GATE})
        recs = json.loads((ROOT / "results" / run / "sq1" / "all_results.json").read_text())
        self.assertEqual(len(recs), 18)
        for r in recs:
            self.assertEqual(m.arm_server_cmd(r["arm"]), r["argv"], r["arm"])
            for s in r["servers"]:
                self.assertEqual(s["argv"], r["argv"], r["arm"])

    def test_manifests_before_phase_h_keep_their_fields(self):
        # a Phase G run's manifest now, against the last committed Phase G manifest
        k = TG.GKit()
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        got = json.loads((k.out / "manifest.json").read_text())
        old = json.loads((ROOT / "results" / "pilot" / "gload_20261208_101610" / "g1" / "manifest.json").read_text())
        self.assertEqual(sorted(got), sorted(old))
        self.assertIsInstance(got["server_bin"], str)
        self.assertIsInstance(got["server_sha256"], str)
        self.assertTrue(all(isinstance(v, str) for v in got["server_lib_sha256"].values()))
        self.assertEqual(got["arm_names"]["baseline"], old["arm_names"]["baseline"])


class TheIdentity(unittest.TestCase):
    """Item 4: each binary's commit and libraries, against its own build's record."""

    def ident(self, k: HKit, build: str) -> dict:
        return {"commit": k.builds[build]["version_commit"], "model_path": str(k.target)}

    def test_each_arm_run_is_held_to_its_own_build(self):
        k = HKit()
        m = k.load()
        s, a = self.ident(k, "stock"), self.ident(k, "pr33778")
        # the two builds' maps, alternately, flag nothing: one map per binary
        for arm, ident, libs in (("baseline", s, k.lib("stock")), ("baseline-pr33778", a, k.lib("pr33778")),
                                 ("spec-mtpe-n1", s, k.lib("stock")), ("spec-mtpe-n1-pr33778", a, k.lib("pr33778"))):
            self.assertEqual(m.check_identity(arm, 0, ident, libs), [], arm)
        # a stock arm-run whose log names the #33778 commit, and the reverse
        self.assertIn("not the stock build's", " ".join(m.check_identity("baseline", 1, a, k.lib("stock"))))
        self.assertIn("not the pr33778 build's", " ".join(m.check_identity("baseline-pr33778", 1, s,
                                                                             k.lib("pr33778"))))
        # a library whose hash is not its record's
        bad = dict(k.lib("pr33778"))
        bad[sorted(bad)[0]] = "0" * 64
        probs = " ".join(m.check_identity("spec-mtpe-n2-pr33778", 1, a, bad))
        self.assertIn("are not the pr33778 build's record's", probs)
        # a stock arm-run with the #33778 build's libraries
        self.assertIn("are not the stock build's record's", " ".join(m.check_identity("baseline", 2, s,
                                                                                        k.lib("pr33778"))))

    def test_a_crash_before_the_log_is_the_finding_and_rows_without_it_are_a_problem(self):
        m = HKit().load()
        self.assertEqual(m.check_identity("baseline-pr33778", 0, {}, {}, healthy=False), [])
        probs = " ".join(m.check_identity("baseline-pr33778", 0, {}, {}, healthy=True))
        self.assertIn("server reports commit ''", probs)
        self.assertIn("libraries beside its binary are not", probs)

    def test_a_server_naming_the_other_build_is_not_counted_end_to_end(self):
        k = HKit()
        # the #33778 binary's server names the stock commit
        k.pr_conf["build"] = "12992 (a274a3948)"
        (k.t / "conf_pr.json").write_text(json.dumps(k.pr_conf))
        p = k.run(BENCH_ARMS="baseline,baseline-pr33778", BENCH_ONLY_TAGS=k.tags(1)[0])
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        failed = json.loads((k.out / "RUN_FAILED.json").read_text())["problems"]
        self.assertTrue(any("baseline-pr33778 rep0 instance 1: server reports commit 'a274a3948', not the pr33778"
                            in x for x in failed), failed)
        self.assertFalse(any(x.startswith("baseline rep0") for x in failed), failed)
        self.assertEqual(k.alive_fakes(), [])

    def test_a_library_changed_after_the_record_stops_the_run_before_any_server(self):
        k = HKit()
        lib = next(n for n in NAMES if n.startswith("libggml-base"))
        (k.alt_dir / lib).write_text("rebuilt\n")
        p = k.run()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("the libraries beside the pr33778 build's", p.stderr)
        self.assertEqual(k.servers_started(), 0)
        k = HKit()
        (k.server).write_text(k.server.read_text() + "# another launcher\n")
        p = k.run()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("the stock build's", p.stderr)
        self.assertIn("not its record's", p.stderr)
        self.assertEqual(k.servers_started(), 0)


class ThePrompts(unittest.TestCase):
    """Item 5: BENCH_PROMPTS=h100."""

    def test_the_requests_are_the_files_in_its_order(self):
        k = HKit()
        p = k.run()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        bodies = k.bodies()
        self.assertEqual(len(bodies), 101)
        self.assertIn("Warm up", bodies[0]["messages"][1]["content"])
        for b, want in zip(bodies[1:], k.prompts):
            self.assertEqual(b["messages"], [{"role": "system", "content": want["system"]},
                                             {"role": "user", "content": want["user"]}])
            self.assertNotIn("chat_template_kwargs", b)
            self.assertEqual(b["max_tokens"], 512)
        r = k.record()
        self.assertEqual([x["tag"] for x in r["rows"]], k.tags())
        self.assertTrue(all(x["limit_s"] == 900 for x in r["rows"]))
        man = json.loads((k.out / "manifest.json").read_text())
        self.assertEqual((man["prompt_set"], man["prompt_file_sha256"], man["prompt_tags"]),
                         ("h100", k.file_sha, k.tags()))
        self.assertTrue((k.out / "RUN_COMPLETE.json").exists())

    def test_a_prompt_file_with_one_byte_changed_refuses(self):
        k = HKit()
        f = k.repo / "bench" / "prompts" / "h_prompts.jsonl"
        raw = f.read_bytes()
        f.write_bytes(raw.replace(b"helpful", b"Helpful", 1))
        p = k.run()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(f"not the registered {k.file_sha}", p.stderr)
        f.write_bytes(raw)
        p = k.run(BENCH_PROMPT_FILE_SHA=None)
        self.assertIn("needs BENCH_PROMPT_FILE_SHA", p.stderr)
        self.assertEqual(k.servers_started(), 0)

    def test_the_load_pilot_sends_the_first_two(self):
        k = HKit()
        p = k.run(BENCH_LOAD_PILOT="on", BENCH_ARMS="spec-mtpe-n1-pr33778")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual([b["messages"][1]["content"] for b in k.bodies()[1:]], [k.user(t) for t in k.tags(2)])
        r = k.record("spec-mtpe-n1-pr33778")
        self.assertEqual([x["tag"] for x in r["rows"]], k.tags(2))
        # the pilot's servers ran the arm's own binary
        self.assertEqual(r["servers"][0]["argv"][0], str(k.alt))
        # with BENCH_ONLY_TAGS, or Phase G's list, it is refused
        self.assertIn("not BENCH_ONLY_TAGS", " ".join(k.load(BENCH_LOAD_PILOT="on", BENCH_ONLY_TAGS=k.tags(1)[0])
                                                     .arm_problems(["baseline"])))
        p = k.run(BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="g1")
        self.assertIn("BENCH_PILOT_SET is Phase G's list", p.stderr)

    def test_retry_invocations_send_their_tags_in_the_files_order(self):
        k = HKit()
        tags = k.tags()
        want = [tags[40], tags[7], tags[99]]
        m = k.load(BENCH_ONLY_TAGS=",".join(want), BENCH_BLOCK="3")
        self.assertEqual([t for t, _, _ in m.PROMPTS], [tags[7], tags[40], tags[99]])
        self.assertEqual(m.G_ALL_TAGS, tags)
        for bad, why in (("nope_tag", "not in bench/prompts/h_prompts.jsonl"), (f"{tags[0]},{tags[0]}", "twice")):
            p = k.run(BENCH_ONLY_TAGS=bad)
            self.assertIn(why, p.stderr, bad)
        self.assertEqual(k.servers_started(), 0)

    def test_the_limit_is_one_for_every_request(self):
        k = HKit()
        m = k.load(BENCH_REQUEST_LIMITS="all:120")
        self.assertEqual(m.REQUEST_LIMITS, {"all": 120})
        self.assertTrue(all(x["limit_s"] == 120 for x in m.G_META.values()))
        self.assertEqual(len(m.G_META), 100)
        for raw in ("1024:120", "all:0", "all:120,all:60", "all:1.5", "120"):
            p = k.run(BENCH_REQUEST_LIMITS=raw)
            self.assertNotEqual(p.returncode, 0, raw)
            self.assertIn("one limit for every request, all:SECONDS", p.stderr, raw)
        self.assertEqual(k.servers_started(), 0)

    def test_the_prompt_sets_hash_covers_the_file_and_the_limits(self):
        k = HKit()
        a = k.load().prompt_set_sha256()
        self.assertEqual(a, k.load().prompt_set_sha256())
        self.assertNotEqual(a, k.load(BENCH_REQUEST_LIMITS="all:120").prompt_set_sha256())
        m = k.load()
        m.H_FILE_SHA = "0" * 64
        self.assertNotEqual(a, m.prompt_set_sha256())


class TheSettings(unittest.TestCase):
    """Item 6: Phase G's per-request machinery at Phase A's argv."""

    def test_h100_needs_its_settings(self):
        k = HKit()
        self.assertEqual(k.load().arm_problems(H1_ARMS), [])
        cases = {"BENCH_KV": ("f16", "Phase A's argv: BENCH_KV=q8_0 at BENCH_CTX=16384"),
                 "BENCH_CTX": ("131072", "Phase A's argv: BENCH_KV=q8_0 at BENCH_CTX=16384"),
                 "BENCH_RESUME": ("off", "needs BENCH_RESUME=on"),
                 "BENCH_PIN_SLOTS": ("off", "one slot, one request at a time"),
                 "BENCH_LOG_VERBOSITY": (None, "-lv 4 or above"),
                 "BENCH_THINK": ("off", "thinking at the template's default"),
                 "BENCH_CRASH_GATE": ("bash bench/gpu_state.sh --expect", "the crash gate must be"),
                 "BENCH_DRIVER_PID": (None, "needs BENCH_DRIVER_PID"),
                 "BENCH_SERVER_EXTRA": (f"{EXTRA} -ub 128", "at the default -ub and -b")}
        for var, (val, why) in cases.items():
            probs = k.load(**{var: val}).arm_problems(["baseline"])
            self.assertTrue(any(why in x for x in probs), (var, probs))
        self.assertTrue(any("one in flight" in x for x in k.load().arm_problems(["baseline-c4"])))
        p = k.run(BENCH_DRIVER_PID=None)
        self.assertIn("needs BENCH_DRIVER_PID", p.stderr)
        self.assertEqual(k.servers_started(), 0)


class TheResume(unittest.TestCase):
    """Item 6: resume, hang and crash class, as Phase G's, on h100's prompts and two binaries."""

    def test_both_builds_in_one_invocation_and_the_manifest_by_build(self):
        k = HKit()
        tags = k.tags(2)
        p = k.run(BENCH_ARMS=",".join(H1_ARMS), BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue((k.out / "RUN_COMPLETE.json").exists())
        man = json.loads((k.out / "manifest.json").read_text())
        self.assertEqual(man["server_bin"], {"stock": str(k.server), "pr33778": str(k.alt)})
        self.assertEqual(man["server_sha256"], {b: k.builds[b]["files"]["llama-server"] for b in ("stock", "pr33778")})
        self.assertEqual(man["server_lib_sha256"], {b: k.lib(b) for b in ("stock", "pr33778")})
        self.assertEqual(man["arm_build"], {a: "pr33778" if a.endswith("-pr33778") else "stock" for a in H1_ARMS})
        self.assertEqual(man["arm_server_bin"],
                         {a: str(k.alt if a.endswith("-pr33778") else k.server) for a in H1_ARMS})
        self.assertEqual(man["build_record"], {"path": RECORD_REL, "sha256": k.rec_sha})
        self.assertEqual(man["build_expect"]["pr33778"]["commit"], k.head)
        self.assertEqual(man["build_tree"], k.tree)
        for arm in H1_ARMS:
            r = k.record(arm)
            b = "pr33778" if arm.endswith("-pr33778") else "stock"
            (s,) = r["servers"]
            self.assertEqual(s["argv"][0], str(k.alt if b == "pr33778" else k.server), arm)
            self.assertEqual(s["server_lib_sha256"], k.lib(b), arm)
            self.assertEqual(s["server_identity"]["commit"], k.builds[b]["version_commit"], arm)
            self.assertEqual(s["identity_problems"], [], arm)
            self.assertEqual([x["tag"] for x in r["rows"]], tags, arm)
        self.assertEqual(k.alive_fakes(), [])

    def test_a_crash_once_resends_the_request_on_the_arms_own_binary(self):
        k = HKit()
        tags = k.tags(3)
        k.set_conf(rules=[{"match": k.user(tags[1]), "times": 1, "do": "crash", "n4": True}])
        p = k.run(BENCH_ARMS="spec-mtpe-n2-pr33778", BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.record("spec-mtpe-n2-pr33778")
        (c,) = r["crashed"]
        self.assertEqual((c["tag"], c["attempt"], c["server_instance"], c["class"], c["phase"]),
                         (tags[1], 1, 1, "D", "request"))
        self.assertEqual(c["log_n_tokens"], len(f"You are a helpful assistant.\n{k.user(tags[1])}".split()))
        self.assertEqual([s["instance"] for s in r["servers"]], [1, 2])
        self.assertTrue(all(s["argv"][0] == str(k.alt) for s in r["servers"]))
        row = next(x for x in r["rows"] if x["tag"] == tags[1])
        self.assertEqual((row["server_instance"], row["attempt"]), (2, 2))
        self.assertEqual((k.state / "gate.log").read_text().split("\n")[0], "--expect-zeroed 2130,9751")
        self.assertTrue((k.out / "RUN_COMPLETE.json").exists())

    def test_the_crash_classes_and_a_second_crash_left_for_retry(self):
        k = HKit()
        tags = k.tags(3)
        k.set_conf(rules=[{"match": k.user(tags[0]), "times": 2, "do": "crash"},
                          {"match": k.user(tags[2]), "times": 1, "do": "crash", "xid": [109, 13]}])
        p = k.run(BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        r = k.record()
        self.assertEqual([(c["tag"], c["attempt"], c["class"]) for c in r["crashed"]],
                         [(tags[0], 1, "P"), (tags[0], 2, "P"), (tags[2], 1, "O")])
        self.assertEqual(r["left_for_retry"], [tags[0]])
        failed = json.loads((k.out / "RUN_FAILED.json").read_text())
        self.assertTrue(any(f"{tags[0]} was left for retry" in x for x in failed["problems"]))

    def test_a_request_unanswered_within_the_limit_is_a_hang(self):
        k = HKit()
        tags = k.tags(3)
        k.set_conf(rules=[{"match": k.user(tags[1]), "times": 1, "do": "hang"}])
        p = k.run(BENCH_ARMS="baseline-pr33778", BENCH_ONLY_TAGS=",".join(tags), BENCH_REQUEST_LIMITS="all:2")
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        h = json.loads((k.out / "HANG.json").read_text())
        self.assertEqual((h["arm"], h["tag"], h["limit_s"], h["instance"]), ("baseline-pr33778", tags[1], 2, 1))
        self.assertGreaterEqual(h["since_request_s"], 2)
        self.assertLess(h["since_request_s"], 3.5)
        for f in ("RUN_COMPLETE.json", "RUN_FAILED.json"):
            self.assertFalse((k.out / f).exists(), f)
        self.assertEqual(k.alive_fakes(), [])
        # the known negative: a slow answer within the limit
        k = HKit()
        k.set_conf(rules=[{"match": k.user(tags[1]), "times": 1, "do": "delay", "delay_s": 1}])
        p = k.run(BENCH_ONLY_TAGS=",".join(tags), BENCH_REQUEST_LIMITS="all:3")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse((k.out / "HANG.json").exists())

    def test_a_driver_gone_stops_the_runner(self):
        k = HKit()
        gone = subprocess.Popen(["true"])
        gone.wait()
        p = k.run(BENCH_DRIVER_PID=str(gone.pid), BENCH_ONLY_TAGS=k.tags(1)[0])
        self.assertEqual(p.returncode, 6, p.stdout + p.stderr)
        self.assertTrue((k.out / "DRIVER_GONE.json").exists())
        self.assertEqual(k.servers_started(), 0)


# ---------------------------------------------------------------- the driver --
H_CASES = '''  bench/h_prompts.py) echo "h_prompts $*" >> "@STATE@/hprompts.log"
    [ -e "@STATE@/hprompts_fail" ] && { echo "line 7 differs"; exit 1; }; echo "same: 100 prompts"; exit 0 ;;
  bench/h_control.py) echo "h_control $*" >> "@STATE@/hcontrol.log"
    [ -e "@STATE@/hcontrol_fail" ] && { echo "the pilot stopped"; exit 1; }; echo "control passes"; exit 0 ;;
  analysis/h_report.py) echo "h_report $*" >> "@STATE@/hreport.log"; cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
'''
# git as the driver runs it, each call's two variables logged
GIT_STUB = '''#!/bin/bash
echo "${GIT_OPTIONAL_LOCKS:-unset} ${GIT_NO_LAZY_FETCH:-unset} $*" >> "@STATE@/git.log"
exec /usr/bin/git "$@"
'''
H_PY_STUB = TG.PY_STUB.replace("  analysis/d_report.py)", H_CASES + "  analysis/d_report.py)", 1)
assert H_PY_STUB != TG.PY_STUB


class HDKit(TG.DKit):
    """tests.test_phase_g.DKit with Phase H's builds, record, prompts and stubs, committed."""

    def __init__(self):
        super().__init__()
        repo = self.repo
        for f in ("bench/h_builds.py", "bench/prompts/h_prompts.jsonl"):
            (repo / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, repo / f)
        self.stock = repo / "llama.cpp" / "build" / "bin"
        make_bin(self.stock, "stock", None)
        self.clone, self.head, self.tree = make_clone(self.t)
        self.alt_dir = self.clone / "build" / "bin"
        make_bin(self.alt_dir, "pr33778", f'#!/bin/bash\necho "version: 1.1.1-dev (build 12993, commit '
                                          f'{self.head[:9]}) built with GNU 14.2.0"\n')
        self.rec_sha = write_record(repo, self.clone, self.head, self.tree)
        reg = (repo / "PREREGISTRATION.md").read_text()
        assert reg.count(REAL_RECORD_SHA) == 1
        (repo / "PREREGISTRATION.md").write_text(reg.replace(REAL_RECORD_SHA, self.rec_sha))
        (self.bin / "python3").write_text(H_PY_STUB.replace("@STATE@", str(self.state)))
        (self.bin / "git").write_text(GIT_STUB.replace("@STATE@", str(self.state)))
        (self.bin / "git").chmod(0o755)
        TG.stubs_shadow(self.bin, ("sudo", "nvidia-smi", "nvidia-settings", "python3", "git"))
        (repo / "results" / "pilot" / "hload_20000101_000000").mkdir(parents=True)
        self.commit("phase h")
        self.file_sha = sha256_bytes((repo / "bench" / "prompts" / "h_prompts.jsonl").read_bytes())

    def rewrite_record(self, **kw) -> None:
        """Another record for the same builds, registered in its place."""
        old = self.rec_sha
        self.rec_sha = write_record(self.repo, self.clone, self.head, self.tree, **kw)
        self.edit_reg(lambda r: r.replace(old, self.rec_sha))

    def clone_git(self) -> list[str]:
        """Every git command the driver ran in the #33778 clone: 'LOCKS LAZY ARGS'."""
        f = self.state / "git.log"
        return [x for x in (f.read_text().splitlines() if f.exists() else []) if f"-C {self.clone} " in x]

    def commit(self, msg: str) -> None:
        g = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run([*g, "add", "-A"], check=True)
        subprocess.run([*g, "commit", "-qm", msg], check=True)

    def runs(self) -> list[Path]:
        return [p for p in super().runs() if not p.name.endswith("_20000101_000000")]

    def edit_reg(self, fn) -> None:
        f = self.repo / "PREREGISTRATION.md"
        f.write_text(fn(f.read_text()))
        self.commit("addendum")


class TheDriverZeroesTheOffsetsForH1(TG.TheDriverZeroesTheOffsets):
    """Item 9: tests.test_phase_g's cases of the zeroing that name no run's own settings, for h1
    and load-h1 (each of theirs for g1 is replaced below by h1's)."""

    RUN, PILOT, PILOT_DIR = "h1", "load-h1", "h1"

    def kit(self) -> HDKit:
        return HDKit()

    # g1's own settings, its pilot's list and its retry tags; h1's are below
    test_g1_is_zeroed_its_gate_is_the_zeroed_check_and_the_offsets_are_restored = None
    test_a_retry_line_that_is_not_arm_block_tags_of_this_run_stops_the_run = None
    test_a_pilots_hang_reaches_stopped_txt_and_the_console_without_its_times = None
    test_no_other_run_assigns_the_offsets = None

    def test_h1_is_zeroed_its_gate_is_the_zeroed_check_and_the_offsets_are_restored(self):
        k = HDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        t1, t2 = [json.loads(x)["tag"] for x in (k.repo / "bench" / "prompts" / "h_prompts.jsonl")
                  .read_text().splitlines()[:2]]
        p, out = self.drive(k, retries={"1": f"spec-mtpe-n1-pr33778 2 {t1},{t2}\n", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("h1_"))
        self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
        self.restored(k, p, out)
        gate = "bash bench/gpu_state.sh --expect-zeroed 2105,9501"
        for d in ("sq1", "retry_spec-mtpe-n1-pr33778_rep2"):
            e = k.runner_env(d)
            self.assertEqual(e.get("BENCH_CRASH_GATE"), gate, d)
            self.assertRegex(e.get("BENCH_DRIVER_PID", ""), r"^[0-9]+$", d)
            for kv in ("BENCH_PROMPTS=h100", "BENCH_CTX=16384", "BENCH_RESUME=on", "BENCH_REQUEST_LIMITS=all:120",
                       f"BENCH_PROMPT_FILE_SHA={k.file_sha}", f"BENCH_BUILD_RECORD_SHA={k.rec_sha}",
                       f"BENCH_ALT_SERVER_BIN={k.alt_dir / 'llama-server'}", "BENCH_BIN_SUFFIX=-pr33778",
                       f"BENCH_SERVER_EXTRA={EXTRA}", f"LLAMA_SERVER_BIN={k.stock / 'llama-server'}"):
                key, _, v = kv.partition("=")
                self.assertEqual(e.get(key), v, (d, key))
            self.assertNotIn("BENCH_KV", e, d)
        sq = k.runner_env("sq1")
        self.assertEqual((sq["BENCH_ARMS"], sq["BENCH_REPEATS"], sq["BENCH_ORDER"], sq["BENCH_SCHEDULE_SEED"]),
                         (",".join(H1_ARMS), "6", "williams", "20261216"))
        rt = k.runner_env("retry_spec-mtpe-n1-pr33778_rep2")
        self.assertEqual(tuple(rt.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_ONLY_TAGS",
                                                   "BENCH_BLOCK")),
                         ("spec-mtpe-n1-pr33778", "1", "cyclic", f"{t1},{t2}", "2"))
        self.assertEqual((k.state / "hreport.log").read_text().split("\n")[:2],
                         [f"h_report analysis/h_report.py --retries 1 {out}",
                          f"h_report analysis/h_report.py --retries 2 {out}"])
        self.assertFalse((k.state / "greport.log").exists())
        self.assertIn(f"--require {k.repo}/results/pilot/hload_20000101_000000",
                      (k.state / "hcontrol.log").read_text())
        self.assertIn("check --offline", (k.state / "hprompts.log").read_text())
        self.assertFalse((k.state / "gprompts.log").exists())
        self.assertFalse((k.state / "gcontrol.log").exists())
        envtxt = (out / "env.txt").read_text()
        self.assertIn("llama-server: version: 1 (build 1, commit a274a3948)", envtxt)
        self.assertIn(f"llama-server (#33778, {k.alt_dir / 'llama-server'}): version: 1.1.1-dev (build 12993, "
                      f"commit {k.head[:9]})", envtxt)
        self.assertIn(f"#33778 clone: {k.clone}  HEAD {k.head}  tree {k.tree}  status: clean", envtxt)
        self.assertIn("30 files of 2 builds, 0 differences", envtxt)
        self.assertIn(f"request limit: all:120  prompt file sha256: {k.file_sha}", envtxt)
        self.assertIn("positive control: control passes", envtxt)
        self.assertIn("offsets_zeroed: yes", envtxt)
        self.assertIn("6 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertIn("30 files of 2 builds, 0 differences", (out / "h_builds_check.txt").read_text())
        self.assertIn("same: 100 prompts", (out / "h_prompts_check.txt").read_text())
        pre = (k.state / "env_preflight").read_text()
        self.assertNotIn("BENCH_DRIVER_PID", pre)

    def test_the_load_pilot_is_zeroed_and_its_record_has_no_clock_time(self):
        k = HDKit()
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-h1")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue(out.name.startswith("hload_"))
        self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
        self.restored(k, p, out)
        e = k.runner_env("h1")
        for kv in (f"BENCH_ARMS={','.join(H1_ARMS)}", "BENCH_REPEATS=1", "BENCH_ORDER=cyclic", "BENCH_LOAD_PILOT=on",
                   "BENCH_PROMPTS=h100", "BENCH_RESUME=on", "BENCH_BIN_SUFFIX=-pr33778",
                   "BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2120,9751"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        self.assertNotIn("BENCH_PILOT_SET", e)
        self.assertIn("BENCH_DRIVER_PID", e)
        self.assertFalse((out / "telemetry.csv").exists())
        self.assertFalse((k.state / "hcontrol.log").exists())
        self.assertIn("6 arms, 0 differences", (out / "argv_check.txt").read_text())
        rec = (out / "offsets.txt").read_text()
        self.assertIn("read back '0 0'", rec)
        self.assertNotRegex(rec, r"\d\d:\d\d:\d\d")

    def test_a_retry_line_that_is_not_arm_block_tags_of_h1_stops_the_run(self):
        k0 = HDKit()
        t1 = json.loads((k0.repo / "bench" / "prompts" / "h_prompts.jsonl").read_text().splitlines()[0])["tag"]
        for line in (f"spec-ext-n4 2 {t1}", f"spec-mtpe-n1 x {t1}", f"spec-mtpe-n1 2 {t1};touch_x",
                     "spec-mtpe-n1 2 g_b1_1024", "spec-mtpe-n1 2"):
            k = HDKit()
            p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
            why = f"retries_1.txt holds a line that is not ARM BLOCK TAGS of this h1 run: '{line}"
            self.assertEqual(p.returncode, 2, (line, p.stderr))
            self.assertIn(why, (out / "STOPPED.txt").read_text(), line)
            self.assertNotIn("retry", k.runs_log(), line)
            self.restored(k, p, out)
        p, out = self.drive(k0, retries={"1": f"baseline-pr33778 4 {t1}\n", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("retry_baseline-pr33778_rep4 complete", k0.runs_log())


class TheDriverRunsH1(unittest.TestCase):
    """Items 7, 8, 10, 11 and 12."""

    limit = 240
    RUN = "h1"
    drive = TG.TheDriverZeroesTheOffsets.drive

    def refused(self, k, p, out, text):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(text, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        self.assertEqual(k.runs_log(), "")

    def test_the_mode_names(self):
        k = HDKit()
        p, out = self.drive(k, D_PILOT="load-h1")
        self.refused(k, p, out, "D_PILOT=load-h1 is a pilot of its own; unset D_RUN")
        p, out = self.drive(k, D_RUN="h2")
        self.refused(k, p, out, "D_RUN=h2 is not d1, d2, d3, e1 or f1, nor g1 or h1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-h2")
        self.refused(k, p, out, "D_PILOT=load-h2 is not 0, load, load-e1 or load-f1, nor load-g1 or load-h1")
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn(f"  h1) SEED=20261216\n      ARMS={','.join(H1_ARMS)}\n      REPEATS=6 ;;", src)
        self.assertIn(f"LOAD_H1={','.join(H1_ARMS)}\n", src)
        # the registration's seed, arms and blocks
        sec = HB.joined(phase_h_section())
        self.assertIn("shuffled with seed 20261216", sec)
        self.assertIn("One 6 x 6 Williams square, six blocks", sec)

    def test_h1_needs_a_passing_control_of_this_clean_commit(self):
        k = HDKit()
        (k.state / "hcontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the positive control does not let Phase H run: the pilot stopped")
        k = HDKit()
        (k.repo / "results" / "pilot" / "hload_20000101_000000").rmdir()
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase H load pilot")
        k = HDKit()
        f = k.repo / "bench" / "g_sources.json"
        f.write_text(f.read_text() + " ")
        p, out = self.drive(k)
        self.refused(k, p, out, "tracked files are modified")
        # the pilot H_PILOT names, else the newest
        k = HDKit()
        (k.repo / "results" / "pilot" / "hload_20000102_000000").mkdir()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("hload_20000102_000000", (k.state / "hcontrol.log").read_text())

    def test_the_prompts_are_checked_before_anything(self):
        k = HDKit()
        (k.state / "hprompts_fail").write_text("")
        for env in ({}, {"D_RUN": None, "D_PILOT": "load-h1"}):
            p, out = self.drive(k, **env)
            self.refused(k, p, out, "python3 bench/h_prompts.py check --offline fails: line 7 differs")

    def test_the_builds_are_checked_before_anything(self):
        def commit_in_clone(k):
            g = ["git", "-C", str(k.clone), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
            (k.clone / "qwen4exp.cpp").write_text("// another patch\n")
            subprocess.run([*g, "commit", "-qam", "another"], check=True)
        cases = (
            (commit_in_clone, "the #33778 clone's tree is "),
            (lambda k: (k.clone / "stray.cpp").write_text("x\n"), "the #33778 clone has modified or untracked files: "
                                                                  "?? stray.cpp"),
            (lambda k: (k.clone / "qwen4exp.cpp").write_text("// edited\n"),
             "the #33778 clone has modified or untracked files:  M qwen4exp.cpp"),
            (lambda k: (k.alt_dir / "llama-server").write_text('#!/bin/bash\necho "version: 1 (build 9, commit '
                                                               'a274a3948)"\n'),
             "the #33778 llama-server is not commit "),
            (lambda k: (k.alt_dir / next(n for n in NAMES if n.startswith("libllama.so"))).write_text("x\n"),
             "a file of the two builds is not its record's: pr33778: "),
            (lambda k: (k.stock / next(n for n in NAMES if n.startswith("libggml-cuda"))).write_text("x\n"),
             "a file of the two builds is not its record's: stock: "),
            # the same tree under another commit: the record's HEAD is the build's
            (lambda k: subprocess.run(["git", "-C", str(k.clone), "-c", "user.name=t", "-c",
                                       "user.email=t@example.invalid", "commit", "-q", "--amend", "-m", "again"],
                                      check=True), "the #33778 clone's HEAD is "),
            # a record whose stock build is another commit than the driver's
            (lambda k: k.rewrite_record(base="0" * 40), "the record's stock build is commit 000000000, not a274a3948"),
        )
        for setup, why in cases:
            k = HDKit()
            setup(k)
            for env in ({}, {"D_RUN": None, "D_PILOT": "load-h1"}):
                p, out = self.drive(k, **env)
                self.refused(k, p, out, why)
        # the known negative: an untouched clone and builds run
        k = HDKit()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        # the clone's checks may neither write there nor fetch: every git command in it carries both
        calls = k.clone_git()
        self.assertEqual(len(calls), 3, calls)
        self.assertTrue(all(x.startswith("0 1 -C ") for x in calls), calls)
        self.assertEqual([x.split(" ", 4)[4] for x in calls], ["rev-parse HEAD^{tree}", "rev-parse HEAD",
                                                               "status --porcelain"])

    def test_the_limit_is_read_from_phase_hs_section_and_in_one_form(self):
        line = "`BENCH_REQUEST_LIMITS=all:150`"
        # the registered sentence
        k = HDKit()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], "all:120")
        # a backticked line in Phase H's addendum is read
        k = HDKit()
        k.edit_reg(lambda r: add_to_phase_h(r, f"\n### Addendum to Phase H, after the load pilot\n\nThe limit:\n\n"
                                               f"{line}\n"))
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], "all:150")
        # one in Phase G's section is not Phase H's
        k = HDKit()
        k.edit_reg(lambda r: TG.add_to_phase_g(r, f"\n{line}\n"))
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], "all:120")
        # an addendum giving the limit in prose alone, or the variable in another form, is refused
        for text, why in (("The limit becomes 150 s.", "an addendum to Phase H gives a request limit in seconds"),
                          ("A request unanswered within 150 s is a hang.", "an addendum to Phase H gives a request "
                                                                           "limit in seconds"),
                          ("BENCH_REQUEST_LIMITS = all:150", "names BENCH_REQUEST_LIMITS 1 times, 0 of them")):
            k = HDKit()
            k.edit_reg(lambda r: add_to_phase_h(r, f"\n### Addendum to Phase H\n\n{text}\n"))
            p, out = self.drive(k)
            self.refused(k, p, out, why)
        # the sentence given twice is refused
        k = HDKit()
        k.edit_reg(lambda r: add_to_phase_h(r, "\nA request unanswered within 60 s while its server lives is a hang.\n"))
        p, out = self.drive(k)
        self.refused(k, p, out, "gives the hang's sentence 2 times, not once")

    def test_a_limits_line_in_phase_hs_section_changes_nothing_for_g1(self):
        k = TG.DKit()
        reg = (k.repo / "PREREGISTRATION.md").read_text()
        (k.repo / "PREREGISTRATION.md").write_text(add_to_phase_h(
            reg, "\n### Addendum to Phase H\n\n`BENCH_REQUEST_LIMITS=1024:200,16384:200,65536:400,130048:700`\n"))
        subprocess.run(["git", "-C", str(k.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "commit", "-qam", "addendum"], check=True)
        p, out = self.drive(k, D_RUN="g1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], "1024:120,16384:120,65536:180,130048:300")

    def test_the_prompt_file_and_the_record_are_read_once_from_phase_hs_section(self):
        k = HDKit()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        e = k.runner_env("sq1")
        # the shell's reading of the record's sha256 and bench/h_builds.py's are one
        self.assertEqual(e["BENCH_BUILD_RECORD_SHA"],
                         HB.registered_record_sha((k.repo / "PREREGISTRATION.md").read_text()))
        self.assertEqual(e["BENCH_PROMPT_FILE_SHA"], k.file_sha)
        pline = f"`bench/prompts/h_prompts.jsonl`, sha256 `{'1' * 64}`"
        rline = f"`{RECORD_REL}` (sha256 {'1' * 64})"
        for fn, why in (
                (lambda r: add_to_phase_h(r, f"\n### Addendum\n\n{pline}\n"),
                 "gives the prompt file's sha256 2 times, not once"),
                (lambda r: r.replace(f"`bench/prompts/h_prompts.jsonl`, sha256\n`{k.file_sha}`", "the file"),
                 "gives the prompt file's sha256 0 times, not once"),
                (lambda r: add_to_phase_h(r, f"\n### Addendum\n\n{rline}\n"),
                 "gives the builds' record's sha256 2 times, not once"),
                # each kit's record is its own: the registered sha256 of this one's, replaced
                (lambda r: r.replace(HB.registered_record_sha(r), "0" * 64), "bench/h_builds.py: refused: ")):
            k2 = HDKit()
            reg = (k2.repo / "PREREGISTRATION.md").read_text()
            self.assertNotEqual(fn(reg), reg, why)
            k2.edit_reg(fn)
            p, out = self.drive(k2)
            self.refused(k2, p, out, why)
        # a line in Phase G's section is not Phase H's
        k = HDKit()
        k.edit_reg(lambda r: TG.add_to_phase_g(r, f"\n{pline}\n\n{rline}\n"))
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_PROMPT_FILE_SHA"], k.file_sha)


class ThePreflight(unittest.TestCase):
    """Item 11: the whole suite, through unittest discover."""

    def test_discover_finds_every_test_file(self):
        self.assertTrue((ROOT / "tests" / "__init__.py").is_file())
        self.assertEqual((ROOT / "tests" / "__init__.py").read_text(), "")
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn('\npython3 -m unittest discover -q -s tests -t . > "$PRE/preflight_tests.txt" 2>&1 \\\n', src)
        self.assertNotIn("python3 -m unittest -q tests.", src)
        files = sorted(f.stem for f in (ROOT / "tests").glob("test*.py"))
        self.assertIn("test_phase_h", files)
        p = subprocess.run([PY, "-c", "import unittest, sys\n"
                                      "s = unittest.TestLoader().discover('tests', top_level_dir='.')\n"
                                      "def mods(x):\n"
                                      "    for t in x:\n"
                                      "        yield from mods(t) if isinstance(t, unittest.TestSuite) "
                                      "else [type(t).__module__]\n"
                                      "print('\\n'.join(sorted(set(mods(s)))))\n"],
                           cwd=ROOT, capture_output=True, text=True, timeout=300,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.split(), [f"tests.{f}" for f in files])


if __name__ == "__main__":
    unittest.main()
