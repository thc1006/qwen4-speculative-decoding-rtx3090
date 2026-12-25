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
import tempfile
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


def add_to_phase_h_text(reg: str, text: str) -> str:
    """The registration with `text` in Phase H's text proper, before its first `### ` addendum."""
    m = re.search(r"^## Phase H:.*?(?=^## |\Z)", reg, re.M | re.S)
    assert m
    a = re.search(r"^### ", reg[m.start():m.end()], re.M)
    at = m.start() + a.start() if a else m.end()
    return reg[:at].rstrip("\n") + "\n" + text + "\n" + reg[at:]


def add_to_phase_h(reg: str, text: str) -> str:
    """The registration with `text` at the end of Phase H's section."""
    m = re.search(r"^## Phase H:.*?(?=^## |\Z)", reg, re.M | re.S)
    assert m
    head, tail = reg[:m.end()], reg[m.end():]
    return head.rstrip("\n") + "\n" + text + ("\n" + tail if tail else "\n")


# --------------------------------------------------------------- fake builds --
# the committed record's names: its regular files and its symlinks, read, not typed
# The committed record's sha256, computed here and not read through bench/h_builds.py, so that
# a fault in how that module reads the registration fails a test instead of the import;
# TheBuilds checks that the registration gives this value.
REAL_RECORD_SHA = hashlib.sha256((ROOT / RECORD_REL).read_bytes()).hexdigest()
REAL = HB.read_record(REAL_RECORD_SHA)
NAMES = sorted(REAL["stock"]["files"])
LINKS = dict(REAL["stock"]["links"])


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


_HKIT_MOD = TG.Cached(lambda: HKit())


def h_module():
    """One loaded runner of a plain kit, for the pure functions."""
    return _HKIT_MOD.value()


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
        # a later phase cites the same record in its own section; read from more than Phase H's,
        # the sha256 would be found twice and refused, which must fail here, not raise
        try:
            got = HB.registered_record_sha(reg)
        except HB.RecordError as e:
            got = f"refused: {e}"
        self.assertEqual(got, sha256_bytes((ROOT / RECORD_REL).read_bytes()))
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
        # the record's sha256 replaced in Phase H's section, the one the driver reads; a later
        # phase may cite the same record in its own section
        reg = (repo / "PREREGISTRATION.md").read_text()
        h = phase_h_section(reg)
        assert h.count(REAL_RECORD_SHA) == 1
        (repo / "PREREGISTRATION.md").write_text(reg.replace(h, h.replace(REAL_RECORD_SHA, self.rec_sha)))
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
        self.refused(k, p, out, "D_RUN=h2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1, j1, k1, n1, p1 or q1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-h2")
        self.refused(k, p, out, "D_PILOT=load-h2 is not 0, load, load-e1 or load-f1, nor load-g1, load-h1, load-i1, load-m1, load-j1, load-k1, load-n1, load-p1 or load-q1")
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
        # the sentence given twice in the section's text proper (an addendum's is refused above) is refused
        k = HDKit()
        k.edit_reg(lambda r: add_to_phase_h_text(r, "\nA request unanswered within 60 s while its server lives is a hang.\n"))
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

    @staticmethod
    def discovered(root: Path) -> subprocess.CompletedProcess:
        """The modules the preflight's discover finds under `root`, as unittest hands them over: through
        tests/__init__.py's load_tests, which tests/gate_suite.py's suite wraps."""
        return subprocess.run([PY, "-c", "import unittest, sys\n"
                                         "s = unittest.TestLoader().discover('tests', top_level_dir='.')\n"
                                         "def mods(x):\n"
                                         "    for t in x:\n"
                                         "        yield from mods(t) if isinstance(t, unittest.TestSuite) "
                                         "else [type(t).__module__]\n"
                                         "print('\\n'.join(sorted(set(mods(s)))))\n"],
                              cwd=root, capture_output=True, text=True, timeout=300,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})

    def test_discover_finds_every_test_file(self):
        self.assertTrue((ROOT / "tests" / "__init__.py").is_file())
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn('\npython3 -m unittest discover -q -s tests -t . > "$PRE/preflight_tests.txt" 2>&1 \\\n', src)
        self.assertNotIn("python3 -m unittest -q tests.", src)
        files = sorted(f.stem for f in (ROOT / "tests").glob("test*.py"))
        self.assertIn("test_phase_h", files)
        # every test file's module, through the package's load_tests
        p = self.discovered(ROOT)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.split(), [f"tests.{f}" for f in files])

    def test_a_load_tests_that_drops_a_file_is_seen(self):
        # the known positive: the package's own load_tests, and one that leaves a module out, over two files
        t = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, t, True)
        (t / "tests").mkdir()
        for f in ("__init__.py", "gate_suite.py", "run_parallel.py"):
            shutil.copy(ROOT / "tests" / f, t / "tests" / f)
        for name in ("test_a", "test_b"):
            (t / "tests" / f"{name}.py").write_text("import unittest\nclass T(unittest.TestCase):\n"
                                                    "    def test(self): pass\n")
        self.assertEqual(self.discovered(t).stdout.split(), ["tests.test_a", "tests.test_b"])
        init = (t / "tests" / "__init__.py").read_text()
        anchor = "    standard_tests.addTests(gate_suite.wrap(found))\n"
        self.assertEqual(init.count(anchor), 1)
        (t / "tests" / "__init__.py").write_text(init.replace(anchor, (
            "    found = unittest.TestSuite([s for s in found if 'test_b' not in str(s)])\n" + anchor)).replace(
            "import os\n", "import os\nimport unittest\n", 1))
        self.assertEqual(self.discovered(t).stdout.split(), ["tests.test_a"])


# ===================================================================== stage 2 ==
# analysis/d_report.py's -pr33778 names, analysis/h_report.py on run directories
# written here, and bench/h_control.py on pilots the runner wrote against the fake
# servers (bench/H_HARNESS.md, "New files").
import contextlib  # noqa: E402
import io  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import statistics as st  # noqa: E402
from unittest import mock  # noqa: E402

import a_report as AR  # noqa: E402
import g_report as GR  # noqa: E402
import h_report as HR  # noqa: E402

HC = _load(ROOT / "bench" / "h_control.py", "h_control_t")
# the builds from the committed record directly: a fault in how the registration is read
# must fail the tests that read it (TheBuilds, TheReport), not this module's import
BUILDS = HB.read_record(REAL_RECORD_SHA)
WANT = HR.expected(BUILDS)
ORDER, META = HR.prompt_meta()
RATE0 = math.log(0.127)            # tokens a millisecond, Phase A's baseline rate
ZG = TG.ZG
ZGATE = TG.ZGATE
ALT, STOCK = HR.ALT, HR.STOCK
N1, N2 = HR.MTP[STOCK]
N1P, N2P = HR.MTP[ALT]
B0, BP = HR.BASE[STOCK], HR.BASE[ALT]


class TheRunnerRecordsNoTokenChecksForH100(unittest.TestCase):
    """h100 has no manifest of token counts: the runner records the checks that need
    one, and a sent crash's prompt tokens, as None, so no reader takes them at face value."""

    def test_the_fields_are_none_under_h100_and_phase_gs_otherwise(self):
        k = HKit()
        tags = k.tags(3)
        k.set_conf(rules=[{"match": k.user(tags[1]), "times": 1, "do": "crash", "n4": True}])
        p = k.run(BENCH_ARMS="spec-mtpe-n1-pr33778", BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.record("spec-mtpe-n1-pr33778")
        (c,) = r["crashed"]
        self.assertTrue(c["sent"])
        self.assertIsNone(c["prompt_tokens_sent"])
        self.assertIsInstance(c["log_n_tokens"], int)
        self.assertEqual(len(r["rows"]), 3)
        for row in r["rows"]:
            self.assertIsNone(row["prompt_n_ok"], row["tag"])
            self.assertIsNone(row["batch_starts_ok"], row["tag"])
            self.assertIsInstance(row["log_n_tokens"], int)
        # a crash before the request was sent counts 0, as in Phase G
        k = HKit()
        k.set_conf(rules=[{"match": "Warm up", "times": 1, "do": "crash"}])
        p = k.run(BENCH_ONLY_TAGS=k.tags(1)[0])
        cs = k.record()["crashed"]
        self.assertTrue(cs and not cs[0]["sent"], p.stdout + p.stderr)
        self.assertEqual(cs[0]["prompt_tokens_sent"], 0)
        # Phase G's runs keep their checks and counts
        g = TG.GKit()
        g.set_conf(rules=[{"match": g.m("g_b1_16384"), "times": 1, "do": "crash"}])
        p = g.run(BENCH_ONLY_TAGS="g_b1_1024,g_b1_16384")
        rec = g.record()
        self.assertEqual(rec["crashed"][0]["prompt_tokens_sent"], g.counts[g.m("g_b1_16384")])
        self.assertTrue(all(isinstance(x["prompt_n_ok"], bool) and isinstance(x["batch_starts_ok"], bool)
                            for x in rec["rows"]), rec["rows"])


class PhaseGsPredictionsIgnoreH100Records(unittest.TestCase):
    """analysis/g_predictions.py counts the batch starts of the runs that check them, Phase G's arms
    alone: h100's rows, whose batch_starts_ok is None, and Phase J's, on arms of its own, leave its
    three outputs byte-identical."""

    def outputs(self, extra_rows: list[dict], arm: str = "baseline") -> dict:
        gp = _load(ROOT / "analysis" / "g_predictions.py", f"g_predictions_h100_{len(extra_rows)}_{arm}")
        t = TG.scratch()
        rec = t / "h1_x" / "sq1" / "baseline__rep0.json"
        rec.parent.mkdir(parents=True)
        rec.write_text(json.dumps({"arm": arm, "rows": extra_rows}))
        log = t / "h1_x" / "sq1" / "server_logs" / "baseline__rep0__s1.log"
        log.parent.mkdir()
        log.write_text("task.n_tokens = 120\n" * 3)
        orig = gp.tracked

        def tracked(pattern):
            got = orig(pattern)
            if pattern == "results/*__rep*.json":
                return got + [str(rec)]
            if pattern == "results/*server_logs/*.log":
                return got + [str(log)]
            return got
        out = {}
        with mock.patch.object(gp, "tracked", tracked):
            for ctx, name in (("131072", "g_predictions_output.md"), ("122880", "g_predictions_output_122880.md"),
                              ("114688", "g_predictions_output_114688.md")):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(gp.main(["--ctx", ctx]), 0)
                out[name] = buf.getvalue()
        return out

    def test_the_three_outputs_stay_byte_identical_with_h100_records_present(self):
        rows = [{"tag": t, "batch_starts": [0, 9], "batch_starts_ok": None, "expected_tokens": None,
                 "prompt_n_ok": None} for t in ORDER] * 6
        for name, text in self.outputs(rows).items():
            self.assertEqual(text, (ROOT / "analysis" / name).read_text(), name)
        # the known positive: rows recorded as False, as the runner wrote them before, do move the count
        rows = [dict(r, batch_starts_ok=False) for r in rows]
        moved = self.outputs(rows)
        self.assertNotEqual(moved["g_predictions_output_122880.md"],
                            (ROOT / "analysis" / "g_predictions_output_122880.md").read_text())
        # the same rows on an arm of Phase J's, which checks batch starts on Phase G's prompts too: not counted
        for name, text in self.outputs(rows, arm="baseline-pr33778-mtp1207").items():
            self.assertEqual(text, (ROOT / "analysis" / name).read_text(), name)


class TheReportReadsTheBuildSuffix(unittest.TestCase):
    """analysis/d_report.py: the -pr33778 arms parse, each gets Phase A's argv with its
    own build's binary, and d1 to g1 are read as before."""

    def test_every_h1_arm_parses_and_gets_phase_as_argv_with_its_own_binary(self):
        man = {"server_bin": {b: BUILDS[b]["server"] for b in HR.BUILDS}, "target": "/m/t.gguf"}
        for arm in H1_ARMS:
            base, build = D.split_build(arm)
            self.assertEqual(build, ALT if arm.endswith("-pr33778") else STOCK, arm)
            self.assertEqual(D.parse(arm), D.parse(base), arm)
            self.assertEqual(D.stem(arm), base, arm)
            self.assertEqual(D.is_baseline(arm), base == "baseline", arm)
            self.assertEqual(D.is_mtp(arm), base != "baseline", arm)
            self.assertEqual(D.flags_of(arm), D.flags_of(base), arm)
            self.assertEqual(D.env_of(arm), {}, arm)
            if D.is_mtp(arm):
                self.assertEqual(D.depth(arm), int(base[-1]), arm)
            want = D.argv_of({"server_bin": BUILDS[build]["server"], "target": "/m/t.gguf"}, base)
            self.assertEqual(D.argv_of(man, arm), want, arm)
            self.assertEqual(want[3], BUILDS[build]["server"], arm)
            # Phase A's argv, which differs from its stock twin's in the binary alone
            twin = D.argv_of(man, base)
            self.assertEqual([i for i, (x, y) in enumerate(zip(want, twin)) if x != y],
                             [3] if build != STOCK else [], arm)
            self.assertEqual(want[want.index("-ngl"):want.index("-ngl") + len(AR.COMMON)], AR.COMMON, arm)
        self.assertEqual(D.RUNS["h1"]["arms"], H1_ARMS)

    def test_d1_to_g1_are_read_as_before(self):
        for run in ("d1_20261206_191559", "d2_20261206_230950", "d3_20261207_020901", "e1_20261207_065552",
                    "f1_20261207_163236"):
            man = json.loads((ROOT / "results" / run / "sq1" / "manifest.json").read_text())
            self.assertIsInstance(man["server_bin"], str, run)
            recs = sorted((ROOT / "results" / run / "sq1").glob("*__rep0.json"))
            seen = 0
            for f in recs:
                r = json.loads(f.read_text())
                if r.get("argv"):
                    seen += 1
                    self.assertEqual(D.argv_of(man, r["arm"]), r["argv"], (run, r["arm"]))
                    self.assertEqual(D.build_of(r["arm"]), STOCK, (run, r["arm"]))
            self.assertGreaterEqual(seen, 8, run)
        run = ROOT / "results" / "g1_20261208_110258"
        man = json.loads((run / "sq1" / "manifest.json").read_text())
        for r in json.loads((run / "sq1" / "all_results.json").read_text()):
            for s in r["servers"]:
                self.assertEqual(GR.g_argv(man, r["arm"], str(man["ctx"])), s["argv"], r["arm"])

    def test_h1_is_the_drivers_seed_arms_and_blocks(self):
        src = (ROOT / "bench" / "run_d.sh").read_text()
        m = re.search(r"^  h1\) SEED=(\d+)\n      ARMS=([^\s;]+)\n      REPEATS=(\d+) ;;", src, re.M)
        self.assertIsNotNone(m)
        R = D.RUNS["h1"]
        self.assertEqual((int(m.group(1)), m.group(2).split(","), int(m.group(3))),
                         (R["seed"], R["arms"], R["repeats"]))
        self.assertEqual((HR.SEED, list(HR.ARMS), HR.REPEATS), (R["seed"], R["arms"], R["repeats"]))

    def test_a_copy_without_h_builds_reads_every_earlier_arm_as_before(self):
        t = TG.scratch()
        (t / "analysis").mkdir()
        for f in ("d_report.py", "a_report.py"):
            shutil.copy(ROOT / "analysis" / f, t / "analysis" / f)
        p = subprocess.run([PY, "-c", "import sys; sys.path.insert(0, 'analysis'); import d_report as D\n"
                                      "print(D.split_build('spec-mtpe-n2-pr33778'), D.split_build('spec-mtpe-n2-p30-g0'), "
                                      "D.parse('spec-mtpe-n2-c8'))"],
                           cwd=t, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), "('spec-mtpe-n2-pr33778', None) ('spec-mtpe-n2-p30-g0', None) "
                                           "('spec-mtpe-n2', False, 8)")

    def test_d_report_leaves_h1_to_its_own_report(self):
        t = TG.scratch()
        (t / "sq1").mkdir()
        (t / "sq1" / "manifest.json").write_text(json.dumps({"schedule_seed": D.RUNS["h1"]["seed"]}))
        try:
            data, why = D.load(t)
        except Exception as e:                       # noqa: BLE001
            self.fail(f"d_report.load read an h1 manifest and raised {e!r}")
        self.assertIsNone(data)
        self.assertEqual(why, ["the manifest's schedule seed is h1's, which analysis/h_report.py reads"])


# --------------------------------------------------------------- the report --
def noisy(effects=None, sd=0.01, seed=7, run_sd=0.005, offset=None):
    """A rate function: Phase A's rate, a term per prompt and per arm-run, the
    `effects` {arm: log ratio}, an `offset(build, block)` on both arms of a build,
    and noise of sd `sd` per request, fixed by `seed`."""
    rnd = random.Random(seed)
    pt = {p: rnd.gauss(0, 0.05) for p in ORDER}
    run = {(a, b): rnd.gauss(0, run_sd) for a in HR.ARMS for b in range(6)}
    noise: dict = {}

    def rate(arm, b, p):
        if (arm, b, p) not in noise:
            noise[(arm, b, p)] = rnd.gauss(0, sd)
        x = RATE0 + pt[p] + run[(arm, b)] + noise[(arm, b, p)] + (effects or {}).get(arm, 0.0)
        if offset:
            x += offset(D.build_of(arm), b)
        return x
    return rate


GAIN = {N1: math.log(1.30), N2: math.log(1.35), N1P: math.log(1.30), N2P: math.log(1.35)}


def accepted(seed=11, more=None):
    """Accepted tokens per request: about 240 of 511 steps' worth, with noise, and
    `more` {arm: extra} on top."""
    rnd = random.Random(seed)
    cache: dict = {}

    def acc(arm, b, p):
        if not D.is_mtp(arm):
            return 0
        if (arm, b, p) not in cache:
            cache[(arm, b, p)] = 240 + int(rnd.gauss(0, 6)) + (more or {}).get(arm, 0)
        return cache[(arm, b, p)]
    return acc


class HRun:
    """An h1 run directory as bench/run_d.sh and the runner leave it, for the fields
    analysis/h_report.py reads: the square's manifest and 36 records of 100 requests,
    every server its own build's as the committed record gives it, and the driver's
    files."""

    def __init__(self, rate=None, acc=None, gates=True):
        self.t = TG.scratch()
        self.dir = self.t / "results" / "h1_20261216_000000"
        (self.dir / "sq1").mkdir(parents=True)
        self.rate = rate or noisy(GAIN)
        self.acc = acc or accepted()
        self.man = self.manifest(square=True)
        self.recs = {}
        for b in range(6):
            for arm in HR.ARMS:
                self.recs[("sq1", arm, b)] = {
                    "arm": arm, "repeat": b, "block": None, "resume": True, "crash_gate": ZGATE,
                    "offsets_zeroed": ZG, "servers": [self.server(arm, 1)], "crashed": [], "left_for_retry": [],
                    "unanswered": [], "rows": [self.row(arm, b, t) for t in ORDER]}
        if gates:
            self.write_gates()

    def manifest(self, square: bool, block=None, tags=None) -> dict:
        man = {k: v for k, v in AR.MANIFEST.items() if k != "prompt_set_sha256"}
        reg = D.registered_target()
        sb = {b: BUILDS[b]["server"] for b in HR.BUILDS}
        man.update({"prompt_set": "h100", "ctx": "16384", "common_args": list(AR.COMMON), "hardcap_suffix": None,
                    "arms": {a: D.flags_of(a) for a in HR.ARMS}, "arm_concurrency": {a: 1 for a in HR.ARMS},
                    "arm_ctx": {a: "16384" for a in HR.ARMS}, "load_pilot": False, "port": D.PORT, "kv": "q8_0",
                    "resume": True, "graph_debug": False, "pilot_set": None, "registered_tags": ORDER,
                    "prompt_file": HR.PROMPT_REL, "prompt_file_sha256": HR.registered_prompt_sha(),
                    "bin_suffix": f"-{ALT}", "arm_build": {a: D.build_of(a) for a in HR.ARMS}, "server_bin": sb,
                    "arm_server_bin": {a: sb[D.build_of(a)] for a in HR.ARMS},
                    "build_record": {"path": RECORD_REL, "sha256": HR.registered_record_sha()},
                    "build_expect": WANT, "build_tree": BUILDS[ALT]["tree"],
                    "server_sha256": {b: WANT[b]["server_sha256"] for b in HR.BUILDS},
                    "server_lib_sha256": {b: WANT[b]["lib_sha256"] for b in HR.BUILDS},
                    "request_limits": {"all": HR.registered_limit()}, "crash_gate": ZGATE, "offsets_zeroed": ZG,
                    "target": "/r/models/UD-IQ4_XS/" + AR.TARGET_NAME, "draft": None,
                    "target_files": [{"path": n, "sha256": s} for n, (_, s) in reg.items()], "target_sha256": "t",
                    "runner_sha256": hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()})
        if square:
            man.update({"schedule_seed": HR.SEED, "order_mode": "williams", "repeats": 6, "only_tags": None,
                        "block": None, "n_prompts": len(ORDER), "schedule": [list(HR.ARMS)] * 6})
        else:
            man.update({"order_mode": "cyclic", "repeats": 1, "block": block, "only_tags": tags,
                        "n_prompts": len(tags)})
        return man

    def server(self, arm: str, k: int) -> dict:
        mtp = D.is_mtp(arm)
        b = D.build_of(arm)
        return {"instance": k, "server_pid": 1000 + k, "argv": HR.h_argv(self.man, arm),
                "server_log": f"server_logs/{arm}__rep0__s{k}.log",
                "server_identity": {"commit": BUILDS[b]["version_commit"], "model_path": self.man["target"]},
                "server_lib_sha256": WANT[b]["lib_sha256"], "server_mapped": {}, "server_env": {},
                "cpus_allowed": "0-7", "wall_offset": 1.7e9,
                "server_log_facts": {"n_slots": 1, "n_ctx_slot": 16384, "spec_started": mtp,
                                     "spec_stats_types": ["draft-mtp"] if mtp else [], "spec_lines": mtp,
                                     "spec_params": ({"n_max": str(D.depth(arm)), "n_min": "1", "p_min": "0.00",
                                                      "backend_sampling": "1"} if mtp else {})}}

    def row(self, arm: str, b: int, tag: str, attempt=1, k=1, **kw) -> dict:
        lr = self.rate(arm, b, tag)
        n, tok = 512, 100 + ORDER.index(tag)
        acc = self.acc(arm, b, tag)
        out = {"tag": tag, "attempt": attempt, "server_instance": k, "since_ready_s": 100.0, "predicted_n": n,
               "predicted_ms": n / math.exp(lr), "finish_reason": "length",
               "timings": {"prompt_n": tok, "prompt_ms": 50.0, "predicted_n": n}, "prompt_n": tok,
               "usage": {"prompt_tokens": tok, "completion_tokens": n},
               "log_n_tokens": tok, "degrade_lines": 0, "content": f"answer {tag} {D.parse(arm)[0]}",
               "reasoning_content": "", "draft_n": 300 if acc else 0, "draft_n_accepted": acc, "log_accepted": acc,
               "t_start": 10.0, "t_end": 20.0}
        out.update(kw)
        return out

    @staticmethod
    def crash(tag: str, attempt=1, k=1, codes=(109,), n4=False, read=True, sent=True, log_n=None) -> dict:
        codes = list(codes) if codes is not None else None
        return {"tag": tag, "attempt": attempt, "server_instance": k, "xid_codes": codes if read else None,
                "n4_checkpoint": n4, "kernel_log_read": read, "sent": sent, "phase": "request" if sent else "startup",
                "error": "RemoteDisconnected: x", "t_request_s": 5.0, "since_ready_s": 3.0, "prompt_tokens_sent": 0,
                "log_n_tokens": log_n, "class": GR.crash_class(codes if read else None, n4), "xid_lines": []}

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
        (self.dir / "gpu_state_after.txt").write_text(TG.ZEROED_STATE)
        sha = "ab" * 20
        n = sum(len(BUILDS[b]["files"]) for b in HR.BUILDS)
        (self.dir / "env.txt").write_text(
            "date: 2026-12-16T10:00:00+08:00\n"
            f"#33778 clone: {BUILDS[ALT]['clone']}  HEAD {BUILDS[ALT]['commit']}  tree {BUILDS[ALT]['tree']}  "
            "status: clean\n"
            f"builds' record: {RECORD_REL} sha256 {HR.registered_record_sha()}; {n} files of 2 builds, 0 differences\n"
            f"run: h1  seed: {HR.SEED}  arms: {','.join(HR.ARMS)}\n"
            "pilot: 0  client cpus: 8-10  sampler cpu: 11\n"
            f"positive control: pass results/pilot/hload_x pilot commit {sha} run commit {sha}\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"request limit: all:{HR.registered_limit()}  prompt file sha256: {HR.registered_prompt_sha()}\n"
            f"crash gate and every check of the card in the run: {' '.join(ZGATE)}\n"
            f"git: {sha} 0 modified tracked files\n")
        (self.dir / "kernel.log").write_text("-- No entries --\n")

    def save(self) -> Path:
        (self.dir / "sq1" / "manifest.json").write_text(json.dumps(self.man))
        for (rnd, arm, b), rec in self.recs.items():
            if rnd == "sq1":
                f = self.dir / "sq1" / f"{arm}__rep{b}.json"
            else:
                d = self.dir / f"{rnd}_{arm}_rep{b}"
                d.mkdir(exist_ok=True)
                f = d / f"{arm}__rep0.json"
                tags = sorted({r["tag"] for r in rec["rows"]} | {c["tag"] for c in rec["crashed"]}, key=ORDER.index)
                m = self.manifest(square=False, block=b, tags=tags)
                m["arms"] = {arm: D.flags_of(arm)}
                m["arm_concurrency"], m["arm_ctx"] = {arm: 1}, {arm: "16384"}
                m["arm_build"], m["arm_server_bin"] = {arm: D.build_of(arm)}, {arm: m["server_bin"][D.build_of(arm)]}
                (d / "manifest.json").write_text(json.dumps(m))
            f.write_text(json.dumps(rec))
        return self.dir

    def data(self) -> dict:
        return HR.load(self.save())

    def report(self) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = HR.main([str(self.save())])
        return rc, buf.getvalue()


def judged(run: HRun, failing=frozenset(), gated=False):
    data = run.data()
    tab = HR.table(data["attempts"])
    gd = HR.Data(tab, HR.left_out(tab), data["order"])
    comps = HR.comparisons(gd)
    kn = HR.judge(comps, set(failing), gated)
    return gd, HR.by_key(comps), kn, data


KN = f"{BP} against {B0}"
EFF1, EFF2 = "depth 1", "depth 2"
TOK1, TOK2 = f"{N1P} against {N1}", f"{N2P} against {N2}"
CH_S, CH_P = f"{N1} against {N2}", f"{N1P} against {N2P}"


class TheEstimator(unittest.TestCase):
    """g_report's estimator with prompts in place of documents: a planted #33778 effect
    is found and none is not; a build's shared offset cancels in the difference in
    differences; a missing request leaves its block out of the effect only."""

    def test_a_planted_33778_effect_is_found(self):
        eff = dict(GAIN)
        eff[N2P] = math.log(1.35 * 1.03)
        _, c, kn, _ = judged(HRun(noisy(eff)))
        self.assertEqual(kn, "holds")
        e = c[("effect", EFF2)]
        self.assertEqual(e["verdict"], "faster")
        self.assertTrue(e["est"]["lo"] < math.log(1.03) < e["est"]["hi"], e["est"])
        self.assertAlmostEqual(math.exp(e["est"]["m"]), 1.03, delta=0.01)
        self.assertEqual(c[("effect", EFF1)]["verdict"], "not shown either way")
        self.assertEqual(c[("positive", N2P)]["verdict"], "faster")
        # slower, the other way
        eff[N2P] = math.log(1.35 / 1.03)
        _, c, _, _ = judged(HRun(noisy(eff)))
        self.assertEqual(c[("effect", EFF2)]["verdict"], "slower")

    def test_none_is_not_found(self):
        _, c, kn, _ = judged(HRun())
        self.assertEqual(kn, "holds")
        for k in (("effect", EFF1), ("effect", EFF2), ("tokens", TOK1), ("tokens", TOK2)):
            self.assertEqual(c[k]["verdict"], "not shown either way", k)
        for arm in (N1, N2, N1P, N2P):
            self.assertEqual(c[("positive", arm)]["verdict"], "faster", arm)
        for k in (CH_S, CH_P):
            self.assertEqual(c[("choice", k)]["verdict"], "depth 1 more than 2 % slower", k)

    def test_tokens_a_step_arm_against_arm(self):
        _, c, _, _ = judged(HRun(acc=accepted(more={N2P: 30})))
        t = c[("tokens", TOK2)]
        self.assertEqual(t["verdict"], "higher")
        # (n - 1) / (n - 1 - accepted): 511 / 241 against 511 / 271, about
        self.assertAlmostEqual(math.exp(t["est"]["m"]), (511 - 240) / (511 - 270), delta=0.01)
        self.assertEqual(c[("tokens", TOK1)]["verdict"], "not shown either way")

    def test_an_offset_shared_by_both_arms_of_one_build_cancels_in_the_difference_in_differences(self):
        sign = (1, -1, 1, -1, 1, -1)
        plain = judged(HRun(noisy(GAIN, seed=5)))[1]
        moved = judged(HRun(noisy(GAIN, seed=5, offset=lambda bd, b: 0.04 * sign[b] if bd == ALT else 0.0)))[1]
        for k in (("effect", EFF1), ("effect", EFF2)):
            self.assertAlmostEqual(moved[k]["est"]["m"], plain[k]["est"]["m"], places=9)
            self.assertAlmostEqual(moved[k]["est"]["se"], plain[k]["est"]["se"], places=9)
        # arm against arm it does not cancel: the block term carries it
        gd_p = judged(HRun(noisy(GAIN, seed=5)))[0]
        gd_m = judged(HRun(noisy(GAIN, seed=5, offset=lambda bd, b: 0.04 * sign[b] if bd == ALT else 0.0)))[0]
        ep = HR.estimate(gd_p.d(N1P, N1)[0], HR.EFFECT_LEVEL, [], ORDER)
        em = HR.estimate(gd_m.d(N1P, N1)[0], HR.EFFECT_LEVEL, [], ORDER)
        self.assertGreater(em["se"], 3 * ep["se"])

    def test_a_block_missing_one_of_its_four_requests_is_left_out_of_the_effect_only(self):
        run = HRun()
        p = ORDER[3]
        run.drop(B0, 0, p)
        gd, c, _, _ = judged(run)
        for n in (1, 2):
            vals, _ = gd.effect(n)
            self.assertNotIn((p, 0), vals)
            self.assertIn((p, 1), vals)
        for vals in (gd.tokens(N1P, N1)[0], gd.tokens(N2P, N2)[0], gd.d(N1P, BP)[0], gd.d(N1, N2)[0]):
            self.assertIn((p, 0), vals)
        self.assertNotIn((p, 0), gd.d(N1, B0)[0])
        self.assertTrue(c[("effect", EFF1)]["judged"])
        self.assertEqual(c[("effect", EFF1)]["est"]["short"], [])

    def test_four_blocks_a_prompt_and_ten_prompts_out_at_most(self):
        run = HRun()
        for p in ORDER[:10]:
            for b in (0, 1, 2):
                run.drop(N1, b, p)
        _, c, _, _ = judged(run)
        e = c[("positive", N1)]
        self.assertEqual(e["est"]["short"], ORDER[:10])
        self.assertTrue(e["judged"])
        run.drop(N1, 0, ORDER[10])
        run.drop(N1, 1, ORDER[10])
        run.drop(N1, 2, ORDER[10])
        _, c, _, _ = judged(run)
        self.assertFalse(c[("positive", N1)]["judged"])
        self.assertIn("89 prompts kept", c[("positive", N1)]["why"])
        # four blocks are enough
        run = HRun()
        for b in (0, 1):
            run.drop(N1, b, ORDER[0])
        _, c, _, _ = judged(run)
        self.assertEqual(c[("positive", N1)]["est"]["short"], [])

    def test_a_prompt_with_a_short_or_unended_answer_is_left_out_of_every_comparison(self):
        run = HRun()
        run.recs[("sq1", N2P, 3)]["rows"][4].update(predicted_n=31)
        run.recs[("sq1", B0, 1)]["rows"][9].update(finish_reason="abort")
        run.recs[("sq1", N1, 2)]["rows"][7].update(predicted_n=32, finish_reason="stop")
        gd, c, _, _ = judged(run)
        self.assertEqual(gd.out, {ORDER[4], ORDER[9]})
        for x in c.values():
            self.assertEqual(sorted(x["est"]["gone"]), sorted([ORDER[4], ORDER[9]]), x["family"])

    def test_two_baselines_2_percent_apart_fail_the_known_negative_and_withhold_only_cross_build_verdicts(self):
        eff = dict(GAIN)
        eff[BP] = math.log(1.02)
        eff[N1P] += math.log(1.02)
        eff[N2P] += math.log(1.02)
        _, c, kn, _ = judged(HRun(noisy(eff)))
        self.assertEqual(kn, "fails")
        self.assertEqual(c[("known negative", KN)]["verdict"], "not within 0.99 to 1.01")
        self.assertAlmostEqual(math.exp(c[("known negative", KN)]["est"]["m"]), 1.02, delta=0.003)
        for k in (("effect", EFF1), ("effect", EFF2), ("tokens", TOK1), ("tokens", TOK2)):
            self.assertIsNone(c[k]["verdict"], k)
            self.assertEqual(c[k]["why"], "the known negative fails: no verdicts across builds", k)
        for k in [("positive", a) for a in (N1, N2, N1P, N2P)] + [("choice", CH_S), ("choice", CH_P)]:
            self.assertTrue(c[k]["judged"], k)
        # 2 % slower fails it as well
        eff[BP] = math.log(0.98)
        _, c, kn, _ = judged(HRun(noisy(eff)))
        self.assertEqual(kn, "fails")
        # within 1 % it holds
        eff[BP] = math.log(1.002)
        _, c, kn, _ = judged(HRun(noisy(eff)))
        self.assertEqual(kn, "holds")
        self.assertTrue(c[("effect", EFF1)]["judged"])

    def test_the_known_negative_is_per_block_over_prompts_at_90_percent(self):
        gd, c, _, _ = judged(HRun())
        e = c[("known negative", KN)]["est"]
        vals, _ = gd.d(BP, B0)
        pb = [st.mean(v for (p, b), v in vals.items() if b == k) for k in range(6)]
        lo, hi = AR.interval(st.mean(pb), st.stdev(pb) / math.sqrt(6), 5, 0.90)
        self.assertEqual((e["m"], e["lo"], e["hi"], e["df"]), (st.mean(pb), lo, hi, 5))
        self.assertEqual(HR.KN_LEVEL, 0.90)
        self.assertEqual(HR.CHOICE_LEVEL, 0.95)

    def test_on_phase_as_data_it_gives_phase_as_published_numbers(self):
        """Phase A's run read through this estimator: depth 1 against the mean of the two
        baselines, the two baselines (baseline-b as the second build's), and depth 1
        against depth 2, each against analysis/a_report_a_20261205_144004.md."""
        with contextlib.redirect_stdout(io.StringIO()):
            man, phase, cells, failures, notes, problems, xids = AR.load(ROOT / "results" / "a_20261205_144004")
        tags = [r["tag"] for r in next(iter(cells.values()))["rows"]]
        name = {"baseline": B0, "baseline-b": BP, "spec-mtpe-n1": N1, "spec-mtpe-n2": N2}
        tab = {(name[a], rep, r["tag"]): {"row": r} for (rep, a), res in cells.items() if a in name
               for r in res["rows"]}
        gd = HR.Data(tab, set(), tags)
        pub = (ROOT / "analysis" / "a_report_a_20261205_144004.md").read_text()
        m = re.search(r"^\| spec-mtpe-n1 \| 40 \| (\d) \| ([0-9.]+) \| [0-9.]+ to [0-9.]+ \| ([0-9.]+) to ([0-9.]+) \| "
                      r"([0-9.]+) \|", pub, re.M)
        lr = {k: math.log(a["row"]["predicted_n"] / a["row"]["predicted_ms"]) for k, a in tab.items()}
        vals = {}
        for t in tags:
            for rep in range(6):
                have = [lr[(x, rep, t)] for x in (B0, BP) if (x, rep, t) in lr]
                if (N1, rep, t) in lr and have:
                    vals[(t, rep)] = lr[(N1, rep, t)] - st.mean(have)
        e = HR.estimate(vals, HR.POS_LEVEL, [], tags)
        self.assertEqual((f"{math.exp(e['m']):.4f}", f"{math.exp(e['lo']):.4f}", f"{math.exp(e['hi']):.4f}",
                          f"{e['df']:.1f}", e["blocks"]), (m.group(2), m.group(3), m.group(4), m.group(5),
                                                          int(m.group(1))))
        m = re.search(r"^- (\d) blocks, ratio ([0-9.]+), ([0-9.]+) to ([0-9.]+); within \+/-1 %: yes$", pub, re.M)
        k = HR.known_negative_est(*gd.d(BP, B0), tags)
        self.assertEqual((f"{math.exp(k['m']):.4f}", f"{math.exp(k['lo']):.4f}", f"{math.exp(k['hi']):.4f}",
                          k["blocks"]), (m.group(2), m.group(3), m.group(4), int(m.group(1))))
        self.assertEqual(HR.verdict("known negative", k), "within 0.99 to 1.01")
        # the choice: Phase A bounded it one-sided at 95 % over its three other depths
        m = re.search(r"^- spec-mtpe-n1 against the highest mean \(spec-mtpe-n2\): ([0-9.]+), one-sided upper bound "
                      r"([0-9.]+)$", pub, re.M)
        c = HR.estimate(gd.d(N1, N2)[0], 1 - 2 * 0.05 / 3, [], tags)
        self.assertEqual((f"{math.exp(c['m']):.4f}", f"{math.exp(c['hi']):.4f}"), (m.group(1), m.group(2)))


# a comparison's estimate as the decision and scoring read it
def comps_with(est: dict, failing=frozenset(), gated=False):
    """Every comparison, its estimate (m, lo, hi) from `est` by key, judged on 100
    prompts; a key given None is not judged (too few prompts)."""
    comps = HR.comparisons(HR.Data({}, set(), ORDER))
    base = {("known negative", KN): (0.0, -0.003, 0.003), ("effect", EFF1): (0.0, -0.01, 0.01),
            ("effect", EFF2): (0.0, -0.01, 0.01), ("tokens", TOK1): (0.0, -0.01, 0.01),
            ("tokens", TOK2): (0.0, -0.01, 0.01), ("choice", CH_S): (math.log(0.96), -0.06, math.log(0.97)),
            ("choice", CH_P): (math.log(0.96), -0.06, math.log(0.97))}
    for a in (N1, N2, N1P, N2P):
        base[("positive", a)] = (math.log(1.3), math.log(1.25), math.log(1.35))
    base.update(est)
    for c in comps:
        v = base[(c["family"], c["arm"])]
        if v is None:
            c["est"].update(judged=False, docs=ORDER[:80], gone=[], short=ORDER[80:])
        else:
            c["est"].update(m=v[0], lo=v[1], hi=v[2], judged=True, docs=list(ORDER), gone=[], short=[], df=50.0)
    kn = HR.judge(comps, set(failing), gated)
    return comps, kn


def decide(est=None, failing=frozenset(), gated=False, kn=None):
    comps, k = comps_with(est or {}, failing, gated)
    return HR.decision(comps, set(failing), gated, kn or k)


LOG = math.log


class TheDecision(unittest.TestCase):
    """The registered decision, one case per branch, with its defaults."""

    def test_no_verdicts_keeps_the_stock_build_and_depth_1(self):
        d = decide(gated=True)
        self.assertEqual((d["taken"], d["build"], d["setting"], d["readme"]), (False, STOCK, "depth 1", []))

    def test_spec_mtpe_n1_failing_the_crash_rule_with_no_verdicts_runs_later_phases_without_speculation(self):
        d = decide(gated=True, failing={N1})
        self.assertEqual((d["taken"], d["build"], d["setting"]), (False, STOCK, "no speculation"))
        self.assertEqual(len(d["readme"]), 1)
        self.assertIn(f"{N1} fails the crash rule", d["readme"][0])
        self.assertIn("until a registered rerun", d["readme"][0])
        # another arm failing keeps depth 1
        self.assertEqual(decide(gated=True, failing={N2})["setting"], "depth 1")

    def test_neither_stock_mtp_arm_shown_faster_takes_no_decision(self):
        slow = (0.0, -0.01, 0.01)
        d = decide({("positive", N1): slow, ("positive", N2): slow})
        self.assertEqual((d["taken"], d["setting"]), (False, "depth 1"))
        d = decide({("positive", N1): None, ("positive", N2): slow})
        self.assertFalse(d["taken"])
        # one of them faster is enough
        self.assertTrue(decide({("positive", N1): slow})["taken"])

    def test_the_choice_shown_takes_depth_2_when_it_is_eligible(self):
        d = decide()
        self.assertEqual(d["settings"], {STOCK: "depth 2", ALT: "depth 2"})
        self.assertEqual((d["build"], d["setting"]), (STOCK, "depth 2"))
        # depth 2 shown faster but not above 1.01: not eligible, so depth 1, which is
        d = decide({("positive", N2): (LOG(1.02), LOG(1.005), LOG(1.03))})
        self.assertEqual(d["settings"][STOCK], "depth 1")
        self.assertEqual(d["readme"], [])
        # neither eligible: no speculation, and the README says why
        d = decide({("positive", N2): (LOG(1.02), LOG(1.005), LOG(1.03)),
                    ("positive", N1): (LOG(1.02), LOG(1.005), LOG(1.03))})
        self.assertEqual(d["settings"][STOCK], "no speculation")
        self.assertEqual(d["readme"], ["Later phases run without speculation: MTP was not shown more than 1 % faster "
                                       "on these prompts on this host, on the stock build."])

    def test_every_case_of_the_rule_as_registered(self):
        """Phase H's "Decision", its two branches written out: shown, depth 2 if eligible,
        otherwise depth 1 if eligible, otherwise none; not shown, depth 1, depth 2, none."""
        shown, near = (LOG(0.96), -0.06, LOG(0.97)), (LOG(0.99), LOG(0.975), LOG(1.005))
        yes, no = (LOG(1.3), LOG(1.25), LOG(1.35)), (LOG(1.02), LOG(1.005), LOG(1.03))
        for ch in (True, False):
            for e1 in (True, False):
                for e2 in (True, False):
                    comps, _ = comps_with({("choice", CH_S): shown if ch else near,
                                           ("positive", N1): yes if e1 else no, ("positive", N2): yes if e2 else no})
                    order = (("depth 2", e2), ("depth 1", e1)) if ch else (("depth 1", e1), ("depth 2", e2))
                    want = next((x for x, ok in order if ok), "no speculation")
                    self.assertEqual(HR.setting(comps, STOCK, set()), want, (ch, e1, e2))

    def test_the_choice_not_shown_takes_depth_1_then_depth_2(self):
        near = (LOG(0.99), LOG(0.975), LOG(1.005))
        d = decide({("choice", CH_S): near})
        self.assertEqual(d["settings"][STOCK], "depth 1")
        d = decide({("choice", CH_S): near, ("positive", N1): (LOG(1.02), LOG(1.005), LOG(1.03))})
        self.assertEqual(d["settings"][STOCK], "depth 2")
        d = decide({("choice", CH_S): near, ("positive", N1): None})
        self.assertEqual(d["settings"][STOCK], "depth 2")
        d = decide({("choice", CH_S): near, ("positive", N1): None, ("positive", N2): None})
        self.assertFalse(d["taken"])

    def test_a_choice_not_judged_reads_as_not_shown(self):
        self.assertEqual(decide({("choice", CH_S): None})["settings"][STOCK], "depth 1")

    def test_a_choice_with_an_arm_failing_the_crash_rule_reads_as_not_shown_and_falls_back_to_depth_1(self):
        d = decide(failing={N2})
        self.assertEqual(d["settings"][STOCK], "depth 1")
        self.assertEqual(d["settings"][ALT], "depth 2")
        # from the setting alone, whatever the verdicts: a failing depth 2 leaves depth 1
        comps, kn = comps_with({}, set(), False)
        self.assertEqual(HR.setting(comps, STOCK, {N2}), "depth 1")
        self.assertEqual(HR.setting(comps, STOCK, set()), "depth 2")

    def test_a_depth_failing_the_crash_rule_is_not_eligible(self):
        comps, _ = comps_with({("choice", CH_S): (LOG(0.99), LOG(0.975), LOG(1.005))})
        self.assertEqual(HR.setting(comps, STOCK, set()), "depth 1")
        self.assertEqual(HR.setting(comps, STOCK, {N1}), "depth 2")
        self.assertEqual(HR.setting(comps, STOCK, {N1, N2}), "no speculation")

    def test_the_33778_build_when_the_effect_is_faster_and_slower_at_neither(self):
        fast = (LOG(1.02), LOG(1.01), LOG(1.03))
        d = decide({("effect", EFF1): fast})
        self.assertEqual((d["build"], d["setting"]), (ALT, "depth 2"))
        self.assertEqual(len(d["readme"]), 1)
        self.assertIn("chosen on the stock build", d["readme"][0])
        # an effect not judged is neither faster nor slower
        d = decide({("effect", EFF1): fast, ("effect", EFF2): None})
        self.assertEqual(d["build"], ALT)
        # slower at the other depth
        d = decide({("effect", EFF1): fast, ("effect", EFF2): (LOG(0.98), LOG(0.97), LOG(0.99))})
        self.assertEqual(d["build"], STOCK)
        # neither faster
        self.assertEqual(decide()["build"], STOCK)

    def test_a_33778_arm_failing_the_crash_rule_keeps_the_stock_build(self):
        fast = (LOG(1.02), LOG(1.01), LOG(1.03))
        for arm in (N1P, N2P):
            d = decide({("effect", EFF1): fast, ("effect", EFF2): fast}, failing={arm})
            self.assertEqual(d["build"], STOCK, arm)

    def test_a_failed_or_unjudged_known_negative_keeps_the_stock_build(self):
        fast = (LOG(1.02), LOG(1.01), LOG(1.03))
        d = decide({("effect", EFF1): fast, ("known negative", KN): (LOG(1.02), LOG(1.015), LOG(1.025))})
        self.assertEqual(d["build"], STOCK)
        self.assertEqual(d["setting"], "depth 2")
        d = decide({("effect", EFF1): fast, ("known negative", KN): None})
        self.assertEqual(d["build"], STOCK)
        # the decision reads the known negative itself, not only the verdicts it withheld
        comps, _ = comps_with({("effect", EFF1): fast})
        self.assertEqual(HR.decision(comps, set(), False, "fails")["build"], STOCK)
        self.assertEqual(HR.decision(comps, set(), False, "holds")["build"], ALT)

    def test_the_33778_build_with_no_speculation_keeps_the_stock_build(self):
        fast = (LOG(1.02), LOG(1.01), LOG(1.03))
        d = decide({("effect", EFF1): fast, ("positive", N1P): None, ("positive", N2P): None})
        self.assertEqual(d["settings"][ALT], "no speculation")
        self.assertEqual(d["build"], STOCK)

    def test_no_speculation_for_an_arm_failing_the_crash_rule_says_so(self):
        d = decide({("positive", N1): (LOG(1.02), LOG(1.005), LOG(1.03))}, failing={N2})
        self.assertEqual((d["taken"], d["setting"]), (True, "no speculation"))
        self.assertEqual(d["readme"], ["Later phases run without speculation: MTP was not shown more than 1 % faster "
                                       f"on these prompts on this host, on the stock build; {N2} failed the crash "
                                       "rule."])
        # both failing: neither is shown faster, so no decision, and depth 1 failing ends speculation
        d = decide(failing={N1, N2})
        self.assertEqual((d["taken"], d["setting"]), (False, "no speculation"))
        self.assertIn("until a registered rerun", d["readme"][0])


class TheScoring(unittest.TestCase):
    """Prediction scoring with its exceptions."""

    def score(self, est=None, failing=frozenset(), gated=False, material=()):
        comps, kn = comps_with(est or {}, failing, gated)
        return dict(HR.predictions(comps, set(failing), gated, kn, list(material)))

    def by_number(self, got: dict) -> dict:
        return {k.split(".")[0]: v for k, v in got.items()}

    def test_a_run_without_verdicts_scores_prediction_1_alone(self):
        got = self.by_number(self.score(gated=True))
        self.assertTrue(got["1"].startswith("hit ("), got["1"])
        for k in ("2", "3", "4", "5", "6"):
            self.assertEqual(got[k], "not scored: no verdicts in this run", k)
        got = self.by_number(self.score({("known negative", KN): (LOG(1.02), LOG(1.015), LOG(1.025))}, gated=True))
        self.assertTrue(got["1"].startswith("miss ("), got["1"])
        # only when the run's prompt file and #33778 build are the registered ones, and the known negative judged
        got = self.by_number(self.score(gated=True, material=["the prompt file differs"]))
        self.assertTrue(got["1"].startswith("not scored"), got["1"])
        got = self.by_number(self.score({("known negative", KN): None}, gated=True))
        self.assertEqual(got["1"], "not scored: the known negative is not judged")
        # the rule is the scoring's own, not only the verdicts the gates withheld
        comps, kn = comps_with({}, set(), False)
        got = self.by_number(dict(HR.predictions(comps, set(), True, kn, [])))
        for k in ("2", "3", "4", "5", "6"):
            self.assertEqual(got[k], "not scored: no verdicts in this run", k)

    def test_with_the_known_negative_failed_or_not_judged_the_predictions_across_builds_are_not_scored(self):
        for kn in ((LOG(1.02), LOG(1.015), LOG(1.025)), None):
            got = self.by_number(self.score({("known negative", KN): kn}))
            for k in ("4", "5"):
                self.assertTrue(got[k].startswith("not scored: the known negative"), (kn, got[k]))
            for k in ("2", "3", "6"):
                self.assertTrue(got[k].startswith(("hit", "miss")), (kn, k, got[k]))
            self.assertTrue(got["1"].startswith("miss" if kn else "not scored"), got["1"])

    def test_each_prediction_hit_and_missed(self):
        got = self.by_number(self.score())
        self.assertEqual(got["2"], "hit")
        self.assertTrue(got["3"].startswith("hit ("), got["3"])
        self.assertTrue(got["4"].startswith("hit ("), got["4"])
        self.assertTrue(got["5"].startswith("miss ("), got["5"])
        self.assertEqual(got["6"], "hit")
        r = HR.registered_ranges()
        got = self.by_number(self.score({("positive", N2P): (LOG(r[3][N2P][1] + 0.006), LOG(1.4), LOG(1.6)),
                                         ("effect", EFF2): (LOG(1.015), -0.01, 0.03),
                                         ("tokens", TOK2): (LOG(1.0149), -0.01, 0.03),
                                         ("choice", CH_P): (LOG(0.99), LOG(0.97), LOG(1.01))}))
        self.assertTrue(got["3"].startswith("miss ("), got["3"])
        self.assertTrue(got["5"].startswith("hit ("), got["5"])
        self.assertEqual(got["6"], "miss")
        got = self.by_number(self.score({("positive", N1): (0.0, -0.01, 0.01)}))
        self.assertEqual(got["2"], "miss")

    def test_a_prediction_with_an_arm_failing_the_crash_rule_or_a_comparison_not_judged_is_not_scored(self):
        got = self.by_number(self.score(failing={N2P}))
        for k in ("2", "3", "5", "6"):
            self.assertEqual(got[k], "not scored: an arm failing the crash rule", k)
        self.assertTrue(got["4"].startswith("hit"), got["4"])
        got = self.by_number(self.score({("effect", EFF1): None}))
        self.assertTrue(got["4"].startswith("not scored: 80 prompts kept"), got["4"])
        self.assertTrue(got["5"].startswith(("hit", "miss")), got["5"])

    def test_the_ranges_are_the_registrations(self):
        r = HR.registered_ranges()
        # printed with the registration's two decimals
        comps, kn = comps_with({})
        names = [n for n, _ in HR.predictions(comps, set(), False, kn, [])]
        self.assertIn(f"{N1} {r[3][N1][0]:.2f} to {r[3][N1][1]:.2f}", names[2])
        self.assertTrue(re.search(r" 1\.40[ ,]|1\.40$", names[2]) or "1.40" not in HR.section(), names[2])
        self.assertNotRegex(names[2], r"\b\d\.\d(?!\d)")
        self.assertNotRegex(names[3] + names[4], r"\b\d\.\d(?!\d)")
        # a range whose decimals end in 0 keeps them
        with mock.patch.object(HR, "registered_ranges", lambda: {**r, 4: (1.0, 1.1), 5: (0.9, 1.0)}):
            names = [n for n, _ in HR.predictions(comps, set(), False, kn, [])]
        self.assertIn("round to 1.00 to 1.10", names[3])
        self.assertIn("round to 0.90 to 1.00", names[4])
        reg = HR.section()
        self.assertIn(f"`spec-mtpe-n1` and `spec-mtpe-n1-pr33778` {r[3][N1][0]:.2f} to {r[3][N1][1]:.2f}", reg)
        self.assertIn(f"`spec-mtpe-n2-pr33778` {r[3][N2P][0]:.2f} to {r[3][N2P][1]:.2f}", reg)
        self.assertIn(f"round to {r[5][0]:.2f} to {r[5][1]:.2f}", reg)
        self.assertEqual(r[3][N1], r[3][N1P])


def att(arm: str, tokens: int, crash: dict | None = None) -> dict:
    return {"arm": arm, "tokens": tokens, "crash": crash, "round": "sq1"}


class TheCrashRule(unittest.TestCase):
    """g_report's crash rule, each MTP arm against its own build's baseline, weighted
    by the prompt tokens actually sent."""

    def test_each_mtp_arm_is_tested_against_its_own_builds_baseline(self):
        o = TG.cr((13,))
        xs = [att(a, 1000) for a in HR.ARMS]
        # the #33778 baseline crashed as often as its depth-1 arm; the stock baseline never
        xs += [att(BP, 0, o) for _ in range(6)] + [att(N1P, 0, o) for _ in range(6)]
        xs += [att(N1, 0, o) for _ in range(6)]
        r = HR.crash_rule(xs)
        self.assertEqual(sorted(r), sorted([N1, N2, N1P, N2P]))
        self.assertEqual((r[N1]["against"], r[N1P]["against"]), (B0, BP))
        self.assertEqual((r[N1]["own"], r[N1]["base"]), (6, 0))
        self.assertTrue(r[N1]["failing"])
        self.assertEqual((r[N1P]["own"], r[N1P]["base"]), (6, 6))
        self.assertFalse(r[N1P]["failing"])
        self.assertEqual((r[N2]["own"], r[N2]["base"], r[N2P]["base"]), (0, 0, 6))
        self.assertEqual((r[N1]["tokens"], r[N1]["base_tokens"]), (1000, 1000))

    def test_an_unreadable_kernel_log_is_o_in_an_mtp_arm_and_left_out_of_either_baseline(self):
        u = TG.cr(read=False)
        xs = [att(a, 1000) for a in HR.ARMS] + [att(BP, 0, u) for _ in range(5)] + [att(N2P, 0, u)
                                                                                    for _ in range(5)]
        r = HR.crash_rule(xs)
        self.assertEqual((r[N2P]["own"], r[N2P]["base"], r[N2P]["unreadable"]), (5, 0, 5))
        self.assertTrue(r[N2P]["failing"] and r[N2P]["rests_on_unreadable"])
        self.assertIsNone(HR.crash_counts_as(u, BP))
        self.assertEqual(HR.crash_counts_as(u, N2P), "O")

    def test_the_tokens_are_the_ones_actually_sent(self):
        run = HRun()
        p, q, r_, u = ORDER[5], ORDER[6], ORDER[7], ORDER[8]
        # q and r_ answered by no request of this arm in any block: only other arms give their count
        for b in range(6):
            run.drop(N2P, b, q)
            run.drop(N2P, b, r_)
        rec = run.recs[("sq1", N2P, 2)]
        rec["rows"] = [x for x in rec["rows"] if x["tag"] not in (p, u)]
        rec["crashed"] = [run.crash(p, log_n=77), run.crash(q, log_n=77), run.crash(r_, log_n=None),
                          run.crash(u, sent=False, log_n=None)]
        run.recs[("sq1", N1, 4)]["crashed"] = [run.crash("nope_tag", log_n=None)]
        data = run.data()
        got = {x["tag"]: x["tokens"] for x in data["attempts"] if x["crash"] is not None}
        # an answered request of the same prompt and arm first, whatever the log says
        self.assertEqual(got[p], 100 + ORDER.index(p))
        # then the log's count
        self.assertEqual(got[q], 77)
        # then unknown: other arms' answered requests of the prompt, and said so
        self.assertEqual(got[r_], 100 + ORDER.index(r_))
        self.assertTrue(any(f"{r_} attempt 1: its prompt tokens are unknown" in n and n.endswith(
            str(100 + ORDER.index(r_))) for n in data["notes"]), data["notes"])
        # never sent, or a prompt no arm answered: nothing
        self.assertEqual(got[u], 0)
        self.assertEqual(got["nope_tag"], 0)
        self.assertTrue(any("no arm answered this prompt" in n for n in data["notes"]))
        ans = [x for x in data["attempts"] if x["answered"] and x["arm"] == B0 and x["block"] == 0]
        self.assertEqual(sum(x["tokens"] for x in ans), sum(100 + i for i in range(100)))
        # an answered request counts its usage.prompt_tokens, then its timings' prompt_n
        row = run.recs[("sq1", B0, 0)]["rows"][0]
        row["usage"]["prompt_tokens"] = 6
        row["timings"]["prompt_n"] = 5
        a = next(x for x in run.data()["attempts"] if x["answered"] and x["arm"] == B0 and x["block"] == 0
                 and x["tag"] == ORDER[0])
        self.assertEqual(a["tokens"], 6)
        del row["usage"]
        a = next(x for x in run.data()["attempts"] if x["answered"] and x["arm"] == B0 and x["block"] == 0
                 and x["tag"] == ORDER[0])
        self.assertEqual(a["tokens"], 5)

    def test_the_report_runs_the_rule_by_build(self):
        run = HRun()
        for b in range(6):
            rec = run.recs[("sq1", N1P, b)]
            rec["crashed"] = [run.crash(ORDER[0], codes=(13,), log_n=100)]
        rc, out = run.report()
        self.assertIn(f"- {N1P} against {BP}: 6 own crashes against the baseline's 0", out)
        self.assertIn("FAILING", out)
        self.assertIn(f"- {N1} against {B0}: 0 own crashes", out)


class TheReportsGates(unittest.TestCase):
    """What gives no verdicts, and what withholds less."""

    def problems(self, run: HRun) -> list[str]:
        d = run.data()
        return HR.gates(run.dir, d)

    def test_a_clean_run_has_none(self):
        run = HRun()
        self.assertEqual(self.problems(run), [])
        rc, out = run.report()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("No verdicts", out)
        self.assertIn(f"- later phases: the {STOCK} build, depth 2", out)

    def test_run_complete_and_the_markers(self):
        run = HRun()
        (run.dir / "RUN_COMPLETE").unlink()
        self.assertIn("the driver did not write RUN_COMPLETE", self.problems(run))
        run = HRun()
        (run.dir / "STOPPED.txt").write_text("x\n")
        self.assertIn("the run has STOPPED.txt", self.problems(run))
        run = HRun()
        run.save()
        (run.dir / "retry_baseline_rep0").mkdir()
        (run.dir / "retry_baseline_rep0" / "HANG.json").write_text("{}")
        self.assertTrue(any("has HANG.json" in x for x in self.problems(run)))

    def test_the_prompt_file_and_the_builds_are_the_registered_ones(self):
        run = HRun()
        run.man["prompt_file_sha256"] = "0" * 64
        d = run.data()
        self.assertTrue(any("ran the prompt file of sha256" in x for x in d["material"]))
        self.assertTrue(any("ran the prompt file of sha256" in x for x in d["problems"]))
        run = HRun()
        run.man["build_tree"] = "0" * 40
        self.assertTrue(any("names the #33778 tree" in x for x in run.data()["material"]))
        run = HRun()
        run.man["server_lib_sha256"] = {**run.man["server_lib_sha256"], ALT: WANT[STOCK]["lib_sha256"]}
        self.assertTrue(any("other libraries than the record's" in x for x in run.data()["material"]))
        run = HRun()
        run.man["build_record"] = {"path": RECORD_REL, "sha256": "0" * 64}
        self.assertTrue(any("read the builds' record" in x for x in run.data()["material"]))

    def test_a_prompt_file_with_one_byte_changed_is_not_the_registered_one(self):
        f = TG.scratch() / "h_prompts.jsonl"
        raw = HR.PROMPT_FILE.read_bytes()
        f.write_bytes(raw.replace(b"helpful", b"Helpful", 1))
        run = HRun()
        with mock.patch.object(HR, "PROMPT_FILE", f):
            d = run.data()
        self.assertIn(f"{HR.PROMPT_REL} in this tree is not the registered file", d["material"])
        self.assertEqual([x for x in run.data()["material"]], [])

    def test_env_txt_names_the_records_tree_and_every_file_checked(self):
        run = HRun()
        env = (run.dir / "env.txt").read_text()
        (run.dir / "env.txt").write_text(env.replace(f"tree {BUILDS[ALT]['tree']}", "tree " + "0" * 40))
        d = run.data()
        self.assertIn("env.txt does not record the #33778 clone at the record's tree with no file modified",
                      HR.gates(run.dir, d))
        self.assertTrue(d["material"])
        run = HRun()
        (run.dir / "env.txt").write_text(env.replace("0 differences", "1 differences"))
        d = run.data()
        self.assertIn("env.txt does not record every file of both builds with its record's sha256",
                      HR.gates(run.dir, d))

    def test_a_retrys_manifest_and_block(self):
        run = HRun()
        run.drop(N1, 2, ORDER[0])
        rec = run.retry("retry", N1, 2, [ORDER[0]])
        run.save()
        m = json.loads((run.dir / f"retry_{N1}_rep2" / "manifest.json").read_text())
        m["order_mode"] = "williams"
        (run.dir / f"retry_{N1}_rep2" / "manifest.json").write_text(json.dumps(m))
        d = HR.load(run.dir)
        self.assertTrue(any(f"retry_{N1}_rep2 manifest order_mode" in x for x in d["problems"]))
        run = HRun()
        run.drop(N1, 2, ORDER[0])
        rec = run.retry("retry", N1, 2, [ORDER[0]])
        rec["block"] = 3
        self.assertTrue(any("records block 3, not 2" in x for x in run.data()["problems"]))

    def test_a_server_of_the_other_build_or_other_libraries_is_not_counted(self):
        run = HRun()
        run.recs[("sq1", N1P, 0)]["servers"][0]["server_identity"]["commit"] = BUILDS[STOCK]["version_commit"]
        run.recs[("sq1", N1, 1)]["servers"][0]["server_identity"]["commit"] = BUILDS[ALT]["version_commit"]
        lib = dict(WANT[ALT]["lib_sha256"])
        lib["libllama.so"] = "0" * 64
        run.recs[("sq1", BP, 2)]["servers"][0]["server_lib_sha256"] = lib
        run.recs[("sq1", B0, 3)]["servers"][0]["server_lib_sha256"] = WANT[ALT]["lib_sha256"]
        d = run.data()
        bad = {(a["arm"], a["block"]): a["why"] for a in d["attempts"] if not a["ok"]}
        self.assertEqual(set(bad), {(N1P, 0), (N1, 1), (BP, 2), (B0, 3)})
        self.assertIn(f"not the {ALT} build's", bad[(N1P, 0)])
        self.assertIn(f"not the {STOCK} build's", bad[(N1, 1)])
        self.assertIn(f"not the {ALT} build's record's", bad[(BP, 2)])
        self.assertIn(f"not the {STOCK} build's record's", bad[(B0, 3)])

    def test_mapped_objects_by_build_and_the_same_outside_both(self):
        run = HRun()
        dirs = {b: BUILDS[b]["bindir"] for b in HR.BUILDS}
        for (rnd, arm, b), rec in run.recs.items():
            bd = D.build_of(arm)
            rec["servers"][0]["server_mapped"] = {f"{dirs[bd]}/libllama.so.1.1.1": {"sha256": bd},
                                                  "/usr/lib/libc.so.6": {"sha256": "c"}}
        d = run.data()
        self.assertTrue(all(a["ok"] for a in d["attempts"]), [a["why"] for a in d["attempts"] if not a["ok"]][:3])
        self.assertEqual([x for x in d["problems"] if "mapped" in x], [])
        run.recs[("sq1", BP, 4)]["servers"][0]["server_mapped"][f"{dirs[ALT]}/libllama.so.1.1.1"] = {"sha256": "x"}
        d = run.data()
        self.assertEqual({(a["arm"], a["block"]) for a in d["attempts"] if not a["ok"]}, {(BP, 4)})
        for rec in [r for (rnd, arm, b), r in run.recs.items() if D.build_of(arm) == ALT]:
            rec["servers"][0]["server_mapped"]["/usr/lib/libc.so.6"] = {"sha256": "other"}
        self.assertIn("the two builds' first servers mapped different objects outside their build directories",
                      run.data()["problems"])

    def test_the_positive_control_lines_pilot_commit_rule(self):
        repo, shas = TG.git_repo()
        p, add, other, side = shas
        for pilot, run_sha, why in ((p, add, None), (p, other, "bench/x.py changed, not PREREGISTRATION.md alone"),
                                    (side, add, "is not an ancestor")):
            run = HRun()
            env = (run.dir / "env.txt").read_text()
            sha = "ab" * 20
            env = env.replace(f"pilot commit {sha} run commit {sha}", f"pilot commit {pilot} run commit {run_sha}")
            (run.dir / "env.txt").write_text(env.replace(f"git: {sha} ", f"git: {run_sha} "))
            with mock.patch.object(GR, "GIT_ROOT", repo):
                problems = self.problems(run)
            if why is None:
                self.assertEqual(problems, [])
            else:
                self.assertTrue(any(why in x for x in problems), problems)

    def test_no_verdicts_still_scores_prediction_1_and_says_why(self):
        run = HRun()
        (run.dir / "RUN_COMPLETE").unlink()
        rc, out = run.report()
        self.assertEqual(rc, 1)
        self.assertIn("No verdicts: the driver did not write RUN_COMPLETE.", out)
        self.assertRegex(out, r"- 1\. the known negative holds[^\n]*: hit \(")
        self.assertIn("- 2. every MTP arm faster than its own build's baseline: not scored: no verdicts in this run",
                      out)
        self.assertIn("- no decision (no verdicts in this run): the stock build, and Phase A's depth 1, stay", out)


class TheRetryLists(unittest.TestCase):
    """--retries: by request, in the file's order, in the line format bench/run_d.sh checks."""

    def lines(self, run: HRun, n: int) -> list[str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = HR.main(["--retries", str(n), str(run.save())])
        self.assertEqual(rc, 0)
        return buf.getvalue().splitlines()

    def driver_check(self, lines: list[str]) -> subprocess.CompletedProcess:
        """bench/run_d.sh's own condition on each line, cut from h_retry_round."""
        src = (ROOT / "bench" / "run_d.sh").read_text()
        body = src[src.index("h_retry_round() {"):]
        m = re.search(r"(\[\[ ,\$ARMS, == .*?\]\]) \\\n\s*\|\| die \"retries_\$n\.txt holds a line that is not ARM "
                      r"BLOCK TAGS of this h1 run", body, re.S)
        self.assertIsNotNone(m)
        f = TG.scratch() / "retries.txt"
        f.write_text("".join(x + "\n" for x in lines))
        script = (f"ARMS={','.join(HR.ARMS)}\nwhile read -r -u 3 arm rep tags; do\n  {m.group(1)} "
                  "|| { echo \"bad: $arm $rep $tags\"; exit 1; }\ndone 3< \"$1\"\necho ok\n")
        return subprocess.run(["bash", "-c", script, "check", str(f)], capture_output=True, text=True, timeout=60)

    def test_by_request_in_the_files_order_and_in_the_drivers_format(self):
        run = HRun()
        run.drop(N2P, 4, ORDER[50])
        run.drop(N2P, 4, ORDER[3])
        run.drop(B0, 0, ORDER[99])
        got = self.lines(run, 1)
        self.assertEqual(got, [f"{B0} 0 {ORDER[99]}", f"{N2P} 4 {ORDER[3]},{ORDER[50]}"])
        p = self.driver_check(got)
        self.assertEqual((p.returncode, p.stdout.strip()), (0, "ok"), p.stdout + p.stderr)
        # the check is not empty: another run's line fails it
        p = self.driver_check(["baseline 0 g_b1_1024"])
        self.assertEqual(p.returncode, 1, p.stdout)
        # every request of an arm-run, the longest line there is
        run = HRun()
        run.recs[("sq1", N1P, 5)]["rows"] = []
        got = self.lines(run, 1)
        self.assertEqual(got, [f"{N1P} 5 {','.join(ORDER)}"])
        self.assertEqual(self.driver_check(got).returncode, 0)

    def test_a_round_already_run_is_not_listed_again(self):
        run = HRun()
        run.drop(N1, 1, ORDER[2])
        run.retry("retry", N1, 1, [ORDER[2]], answered=[])
        self.assertEqual(self.lines(run, 1), [])
        self.assertEqual(self.lines(run, 2), [f"{N1} 1 {ORDER[2]}"])


class TheReportDescribes(unittest.TestCase):
    """The described items, and the README's wording."""

    def test_the_described_items_are_printed(self):
        rc, out = HRun().report()
        part = out[out.index("## Described, not judged"):]
        for want in (f"- {N1P}: acceptance by draft position", "step cost (tokens a step over the rate ratio)",
                     f"- decode rate, {N1P} against {N1} (no baselines)", f"- {BP} against {B0}: identical text in "
                     "600 of 600 request pairs", f"- {N2P} against {N2}: identical text in 600 of 600",
                     "- every comparison by kind", "  - math: ", "over only the prompts whose every request reached "
                     "512 tokens", "without requests answered in a retry round",
                     "- clocks and power: telemetry.csv is missing or unreadable"):
            self.assertIn(want, part)
        self.assertIn("Every Xid line in kernel.log: 0", out)

    def test_the_readme_says_why_when_the_33778_build_is_chosen(self):
        eff = dict(GAIN)
        eff[N1P] = math.log(1.30 * 1.03)
        eff[N2P] = math.log(1.35 * 1.03)
        rc, out = HRun(noisy(eff)).report()
        self.assertEqual(rc, 0, out)
        self.assertIn(f"- later phases: the {ALT} build, depth 2", out)
        self.assertIn("- the README says: Requests of 65,536 tokens or more keep Phase G's depth 1", out)


# ---------------------------------------------------------------- the pilot --
class HPilotKit:
    """A Phase H load pilot as bench/run_d.sh leaves it: h1/ written by the runner
    against the two fake builds (BENCH_LOAD_PILOT=on, the six arms), and the
    driver's env.txt, offsets.txt, state files and RUN_COMPLETE around it."""

    def __init__(self, peak: int | None = 23000):
        self.k = HKit()
        self.proc = self.k.run(BENCH_LOAD_PILOT="on", BENCH_ARMS=",".join(H1_ARMS))
        self.dir = self.k.t / "results" / "pilot" / "hload_20261216_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / "h1"))
        self.sub = self.dir / "h1"
        self.sha = "ab" * 20
        (self.dir / "env.txt").write_text(
            "date: 2026-12-16T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-h1  client cpus: 8-10  sampler cpu: 11\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(ZGATE)}\n"
            f"git: {self.sha} 0 modified tracked files\n")
        (self.dir / "offsets.txt").write_text(TG.OFFSETS_TXT)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            (self.dir / f).write_text(TG.ZEROED_STATE)
        (self.dir / "RUN_COMPLETE").write_text("2026-12-16T10:00:00+08:00\n")
        self.argv = {}
        for arm in H1_ARMS:
            f = self.sub / f"{arm}__rep0.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            if peak is not None:
                r["load_pilot"]["peak_mib"] = peak
            f.write_text(json.dumps(r))
            self.argv[arm] = next((s["argv"] for s in r["servers"] if s.get("argv")), None)
        self.cpus = {s.get("cpus_allowed") for a in self.argv for s in self.record(a)["servers"]} - {None}

    def record(self, arm: str, d: Path | None = None) -> dict:
        return json.loads(((d or self.dir) / "h1" / f"{arm}__rep0.json").read_text())

    def copy(self) -> Path:
        d = TG.scratch() / "results" / "pilot" / self.dir.name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, fn) -> None:
        r = self.record(arm, d)
        fn(r)
        (d / "h1" / f"{arm}__rep0.json").write_text(json.dumps(r))

    def patched(self):
        """The kit's servers are not at the registered path and port, nor pinned to
        vCPUs 0-7, and its builds' record is the kit's: those, and only those, are
        the kit's in the checks."""
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(HR, "h_argv", lambda man, arm: self.argv.get(arm)))
        s.enter_context(mock.patch.object(HR, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(HR, "read_builds", lambda: (self.k.builds, None)))
        s.enter_context(mock.patch.object(HR, "registered_record_sha", lambda: self.k.rec_sha))
        return s

    def control(self, d: Path | None = None) -> dict:
        with self.patched():
            return HC.control(d or self.dir)

    def main(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with self.patched(), contextlib.redirect_stdout(buf):
            rc = HC.main(list(argv))
        return rc, buf.getvalue()


class ThePilotControl(unittest.TestCase):
    """bench/h_control.py on a pilot the runner wrote: each registered check both ways."""

    @classmethod
    def setUpClass(cls):
        cls.kit = HPilotKit()

    def fails(self, edit, why: str) -> None:
        d = self.kit.copy()
        edit(d)
        v = self.kit.control(d)
        self.assertEqual(v["verdict"], "fail", why)
        self.assertTrue(any(why in x for x in v["reasons"]), (why, v["reasons"]))

    def test_the_clean_pilot_passes(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stdout + self.kit.proc.stderr)
        v = self.kit.control()
        self.assertEqual((v["verdict"], v["reasons"]), ("pass", []))
        self.assertEqual(sorted(v["counts"]), sorted(H1_ARMS))
        self.assertTrue(all(c["answered"] == 2 for c in v["counts"].values()), v["counts"])
        # each arm on its own build's binary
        for arm in H1_ARMS:
            self.assertIn(str(self.kit.k.alt if arm.endswith("-pr33778") else self.kit.k.server),
                          self.kit.argv[arm][:4], arm)

    def test_each_servers_log_names_its_builds_commit(self):
        def other(arm, commit):
            return lambda d: self.kit.edit(d, arm, lambda r: r["servers"][0]["server_identity"].update(commit=commit))
        self.fails(other(N1P, BUILDS[STOCK]["version_commit"]), f"names commit '{BUILDS[STOCK]['version_commit']}'")
        self.fails(other(B0, self.kit.k.head[:9]), f"names commit '{self.kit.k.head[:9]}'")

        # a server that answered nothing, a second instance of the arm-run
        def idle(d):
            def add(r):
                s = json.loads(json.dumps(r["servers"][0]))
                s["instance"] = 2
                s["server_identity"]["commit"] = BUILDS[STOCK]["version_commit"]
                r["servers"].append(s)
            self.kit.edit(d, N2P, add)
        self.fails(idle, f"{N2P} instance 2: its server log names commit '{BUILDS[STOCK]['version_commit']}'")

    def test_each_builds_libraries_have_its_records_sha256(self):
        def lib(d):
            self.kit.edit(d, BP, lambda r: r["servers"][0]["server_lib_sha256"].update({"libllama.so": "0" * 64}))
        self.fails(lib, "shared libraries are not the pr33778 build's record's")

        def man(d):
            m = json.loads((d / "h1" / "manifest.json").read_text())
            m["server_lib_sha256"]["stock"]["libllama.so"] = "0" * 64
            (d / "h1" / "manifest.json").write_text(json.dumps(m))
        self.fails(man, "the libraries beside the two binaries are not the record's")

    def test_each_mtp_arm_logs_the_registered_parameters(self):
        for k, v in (("n_max", "2"), ("n_min", "2"), ("p_min", "0.30"), ("backend_sampling", "0")):
            def ed(d, k=k, v=v):
                self.kit.edit(d, N1P, lambda r: r["servers"][0]["server_log_facts"]["spec_params"].update({k: v}))
            self.fails(ed, "its log shows parameters")

    def test_an_arm_that_answered_nothing_fails(self):
        # every request crashed in warm-up, four times each, all P: Phase G's exception for one
        # request, but an arm with no answer has shown none of the registered checks
        def warm(d):
            def ed(r):
                r["rows"] = []
                r["crashed"] = [{"tag": t, "attempt": i, "server_instance": i, "phase": "startup", "sent": False,
                                 "kernel_log_read": True, "xid_codes": [109], "n4_checkpoint": False, "class": "P",
                                 "error": "RemoteDisconnected: x", "alloc_failure": False}
                                for t in ORDER[:2] for i in range(1, 5)]
                r["unanswered"] = ORDER[:2]
            self.kit.edit(d, N1P, ed)
        self.fails(warm, f"{N1P}: answered no request")
        d = self.kit.copy()
        warm(d)
        v = self.kit.control(d)
        # the two prompts themselves read as excepted, as Phase G's rule has it: the new check is what fails it
        self.assertEqual(sorted(x["tag"] for x in v["excepted"] if x["arm"] == N1P), sorted(ORDER[:2]))

    def test_a_server_that_answered_nothing_shows_the_registered_parameters_too(self):
        def extra(arm, **facts):
            def ed(d):
                def add(r):
                    s = json.loads(json.dumps(r["servers"][0]))
                    s["instance"] = 2
                    s["server_log_facts"].update(facts)
                    r["servers"].append(s)
                self.kit.edit(d, arm, add)
            return ed
        self.fails(extra(N1P, spec_params={"n_max": "2", "n_min": "1", "p_min": "0.00", "backend_sampling": "1"}),
                   f"{N1P} instance 2: its log shows parameters")
        self.fails(extra(BP, spec_lines=True), f"{BP} instance 2: a baseline whose log shows speculation lines")
        # the same server with the registered facts passes
        d = self.kit.copy()
        extra(N1P)(d)
        self.assertEqual(self.kit.control(d)["verdict"], "pass", self.kit.control(d)["reasons"])

    def test_a_request_answered_by_a_server_the_record_does_not_list_fails(self):
        def ed(d):
            def lose(r):
                for x in r["rows"]:
                    x["server_instance"] = 99
            self.kit.edit(d, N1P, lose)
        self.fails(ed, f"{N1P}: requests answered by server instance 99, which the record does not list")

    def test_each_baseline_drafted_nothing(self):
        def ed(d):
            self.kit.edit(d, BP, lambda r: r["rows"][0].update(draft_n=3, drafted_any=True))
        self.fails(ed, "a baseline whose request drafted tokens")

        def spec(d):
            self.kit.edit(d, B0, lambda r: r["servers"][0]["server_log_facts"].update(spec_lines=True))
        self.fails(spec, "a baseline whose log shows speculation lines")

    def test_the_memory_margin_is_512_mib_under_cudas_total(self):
        for peak, ok in ((24123 - 512, True), (24123 - 511, False)):
            d = self.kit.copy()
            self.kit.edit(d, N2P, lambda r: r["load_pilot"].update(peak_mib=peak))
            v = self.kit.control(d)
            self.assertEqual(v["verdict"] == "pass", ok, (peak, v["reasons"]))

    def test_the_pilot_ran_at_stock_clocks(self):
        def ed(d):
            t = (d / "offsets.txt").read_text()
            (d / "offsets.txt").write_text(t.replace("bench/gpu_state.sh --expect passed after the restore\n", ""))
        self.fails(ed, "offsets.txt does not show `bench/gpu_state.sh --expect passed after the restore`")

        def gate(d):
            self.kit.edit(d, N1, lambda r: r.update(crash_gate=["bash", "bench/gpu_state.sh", "--expect"]))
        self.fails(gate, "its record's crash gate is")

    def test_the_pilot_is_the_registered_one_and_answered_both_prompts(self):
        def man(d):
            m = json.loads((d / "h1" / "manifest.json").read_text())
            m["prompt_file_sha256"] = "0" * 64
            (d / "h1" / "manifest.json").write_text(json.dumps(m))
        self.fails(man, "is not the registered pilot: ['prompt_file_sha256']")

        def drop(d):
            self.kit.edit(d, N2, lambda r: r.update(rows=r["rows"][:1]))
        self.fails(drop, f"{N2} {ORDER[1]}: not answered within 4 attempts")

        def keep(d):
            self.kit.edit(d, N2, lambda r: r["rows"][0].update(predicted_ms=100.0))
        self.fails(keep, "the row keeps ['predicted_ms']")

    def test_require_takes_its_own_commit_and_an_ancestor_differing_in_the_registration_alone(self):
        d = self.kit.copy()
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual((rc, out.strip()), (0, f"pass {d} pilot commit {self.kit.sha} run commit {self.kit.sha}"))
        # the pass line is what the report's gate reads from env.txt
        self.assertRegex(f"positive control: {out.strip()}",
                         r"^positive control: pass \S+ pilot commit ([0-9a-f]{40}) run commit ([0-9a-f]{40})$")
        repo, shas = TG.git_repo()
        p, add, other, side = shas
        env = (d / "env.txt").read_text()
        (d / "env.txt").write_text(env.replace(self.kit.sha, p))
        with mock.patch.object(GR, "GIT_ROOT", repo):
            rc, out = self.kit.main(str(d))
            rc, out = self.kit.main("--require", str(d), "--commit", add)
            self.assertEqual(rc, 0, out)
            rc, out = self.kit.main("--require", str(d), "--commit", other)
            self.assertEqual(rc, 1, out)
            self.assertIn("bench/x.py changed, not PREREGISTRATION.md alone", out)
        # a saved verdict the records no longer give
        self.kit.edit(d, N1, lambda r: r["load_pilot"].update(peak_mib=24000))
        with mock.patch.object(GR, "GIT_ROOT", repo):
            rc, out = self.kit.main("--require", str(d), "--commit", add)
        self.assertEqual(rc, 1, out)
        self.assertIn("h_control.json is not what the records give now", out)
        # none saved
        d = self.kit.copy()
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual(rc, 1, out)
        self.assertIn("has no h_control.json", out)

if __name__ == "__main__":
    unittest.main()
