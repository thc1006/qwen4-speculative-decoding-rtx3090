"""Phase N's harness (bench/N_HARNESS.md): bench/n_builds.py, bench/n_plan.py, the runner's
second model family and one build, the stream's channel times, bench/d_argv_check.py --n1,
bench/n_control.py and analysis/n_report.py's loader and retries.

No GPU and no real llama-server: the runner starts tests/fake_g_server.py behind a wrapper in a
copy of the repository, as tests.test_phase_i does, on fake model files of a few bytes and a
fake build's record in bench/n_builds.py's format. Every test that concerns the arms loops over
all six.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_g as TG
import tests.test_phase_h as TH
import tests.test_phase_i as TI
import tests.test_phase_m as TM

ROOT = Path(__file__).resolve().parents[1]
PY = TG.PY
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import d_report as D  # noqa: E402
import n_builds as NB  # noqa: E402
import n_plan as PLAN  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402

NC = TH._load(ROOT / "bench" / "n_control.py", "n_control_t")
AC = TH._load(ROOT / "bench" / "d_argv_check.py", "d_argv_check_n_t")
IS = TH._load(ROOT / "bench" / "i_stream.py", "i_stream_n_t")

ARMS = list(NP.ARMS)
Q36 = [a for a in ARMS if a.endswith(NP.SUFFIX36)]
Q4 = [a for a in ARMS if a.endswith(NP.SUFFIX4)]
MTP = [a for a in ARMS if D.is_mtp(a)]
FILES = NP.files()
Q36_NAME = Path(FILES["qwen36"]["path"]).name
Q4_NAME = Path(FILES["qwen4"]["path"]).name
REAL_RECORD = (ROOT / NB.RECORD_REL).read_text(encoding="utf-8")
REAL_TREE = re.search(r"^tree:\s+([0-9a-f]{40})", REAL_RECORD, re.M).group(1)
ADDENDUM = ("### 2026-12-15: the build\n\nThe build's record is `{rel}` (sha256 {sha}), and the build's tree is "
            "`{tree}`.\n")


def tearDownModule():
    TG.tearDownModule()


def record_text(clone: Path, commit: str = NP.BUILD_COMMIT, tree: str = REAL_TREE, runpath: Path | None = None,
                version: str | None = None, flags: str | None = None) -> str:
    """A record in bench/n_builds.py's format for the fake build under `clone`/build/bin."""
    bindir = clone / "build" / "bin"
    lines = ["PROVENANCE: a fake build for tests/test_phase_n.py", "", "== Source tree ==", f"directory: {clone}",
             f"commit:  {commit}  the registered commit", f"tree:    {tree}", "", "== Version ==",
             f"version:  version: 1.1.1-dev (build 13296, commit {version or commit[:9]})", "",
             "== Linked libraries (ldd) ==", f"RUNPATH: {runpath or bindir}:", "",
             "== sha256 (files, symlinks resolved) ==", "  file                                     sha256"]
    for n in sorted([*TH.NAMES, *TH.LINKS]):
        if n in TH.LINKS:
            lines.append(f"  {n:40s} -> {TH.LINKS[n]}")
        else:
            lines.append(f"  {n:40s} {hashlib.sha256((bindir / n).read_bytes()).hexdigest()}")
    real_flags = re.search(r"^== Flags .*?\n(.*?)(?=^== |\Z)", REAL_RECORD, re.M | re.S).group(1)
    if flags is not None:
        real_flags = flags
    lines += ["", "== Flags (every option llama-server --help lists, in its order) ==", real_flags.rstrip("\n"),
              "", "== Main clone untouched ==", ""]
    return "\n".join(lines)


def into_n(text: str, extra: str) -> str:
    """PREREGISTRATION.md with `extra` at the end of Phase N's section: a later phase's section follows
    it, so text added at the end of the file is not Phase N's."""
    m = re.search(r"^## Phase N:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m
    return text[:m.end()].rstrip("\n") + "\n\n" + extra.strip("\n") + "\n\n" + text[m.end():]


def without_build_addendum(text: str) -> str:
    """The registration without the build's dated addendum (`### 2026-12-15: the build's record`), so a
    test can give the record of a fake build of its own."""
    return re.sub(r"\n### 2026-12-15: the build's record\n.*?(?=\n### |\n## |\Z)", "", text, flags=re.S)


def with_addendum(text: str, sha: str, tree: str) -> str:
    """PREREGISTRATION.md with the build's addendum replaced by a test's own, at the end of Phase N's section."""
    text = without_build_addendum(text)
    m = re.search(r"^## Phase N:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m
    add = ADDENDUM.format(rel=NB.RECORD_REL, sha=sha, tree=tree)
    return text[:m.end()].rstrip("\n") + "\n\n" + add + ("\n" + text[m.end():] if text[m.end():] else "")


class NKit(TI.IKit):
    """tests.test_phase_i.IKit with Phase N's: one fake build in bench/n_builds.py's format, whose
    llama-server is the fake server naming the registered commit, Qwen4's fake file and Qwen3.6's,
    each with its architecture and its template's opening, and a PREREGISTRATION.md whose Phase N
    section ends with the addendum that names the fake record."""

    def __init__(self, conf: dict | None = None):
        base = {"build": f"13296 ({NP.BUILD_COMMIT[:9]})",
                "arch_of": {Q4_NAME: FILES["qwen4"]["architecture"], Q36_NAME: FILES["qwen36"]["architecture"]},
                "opening_of": {Q4_NAME: FILES["qwen4"]["generation_opening"],
                               Q36_NAME: FILES["qwen36"]["generation_opening"]}}
        super().__init__({**base, **(conf or {})})
        for d in ("analysis", "bench"):
            for f in (ROOT / d).glob("*.py"):
                if not (self.repo / d / f.name).exists():
                    shutil.copy(f, self.repo / d / f.name)
        for f in (NP.FILES, "analysis/n_predictions_output.md"):
            (self.repo / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, self.repo / f)
        self.q36 = self.repo / FILES["qwen36"]["path"]
        self.q36.parent.mkdir(parents=True, exist_ok=True)
        self.q36.write_bytes(b"GGUF the other model\n")
        assert self.new1.name == Q4_NAME
        self.nclone = self.t / "up" / "llama.cpp"
        self.nbin = self.nclone / "build" / "bin"
        TH.make_bin(self.nbin, NB.BUILD, TH.wrapper(self.t / "conf.json"))
        self.nserver = self.nbin / "llama-server"
        self.write_record()

    def write_record(self, **kw) -> None:
        raw = record_text(self.nclone, **kw).encode()
        (self.repo / NB.RECORD_REL).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / NB.RECORD_REL).write_bytes(raw)
        self.nrec_sha = hashlib.sha256(raw).hexdigest()
        self.tree = kw.get("tree", REAL_TREE)
        (self.repo / "PREREGISTRATION.md").write_text(
            with_addendum((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"), self.nrec_sha, self.tree),
            encoding="utf-8")
        self.nbuild = NB.read_record(self.nrec_sha, self.repo)

    def env(self, **env) -> dict:
        return super().env(**{"LLAMA_SERVER_BIN": str(self.nserver), "BENCH_ALT_SERVER_BIN": str(self.nserver),
                              "BENCH_BIN_SUFFIX": NB.SUFFIX, "BENCH_BUILD_RECORD_SHA": self.nrec_sha,
                              "MODEL_TARGET": str(self.new1), "BENCH_ALT_MODEL": str(self.new1),
                              "BENCH_MODEL_SUFFIX": NP.SUFFIX4, "BENCH_N_BUILD": "on",
                              "BENCH_ALT_MODEL2": str(self.q36), "BENCH_MODEL2_SUFFIX": NP.SUFFIX36,
                              "BENCH_MODEL2_DROP": " ".join(NP.Q4_FLAG),
                              "BENCH_MODEL_ARCH": FILES["qwen4"]["architecture"],
                              "BENCH_MODEL2_ARCH": FILES["qwen36"]["architecture"], "BENCH_D2T_LOG": NP.D2T_LOG,
                              "BENCH_ARMS": NP.arm("qwen4", 0), **env})

    def man(self) -> dict:
        return {"server_bin": {NB.BUILD: str(self.nserver)}, "target": str(self.new1), "alt_target": str(self.new1),
                "alt_target2": str(self.q36), "draft": None}

    def refused(self, test: unittest.TestCase, why: str, **env) -> None:
        """The runner must refuse to load under this environment, by SystemExit and for this reason."""
        caught = None
        try:
            self.load(**env)
        except SystemExit as e:
            caught = str(e)
        test.assertIsNotNone(caught, f"the runner loaded under {env}")
        test.assertIn(why, caught)


_KIT = None
_MOD = None


def kit() -> NKit:
    global _KIT
    if _KIT is None:
        _KIT = NKit()
    return _KIT


def module():
    """One loaded runner of a plain kit, for the pure functions."""
    global _MOD
    if _MOD is None:
        _MOD = kit().load()
    return _MOD


# ---------------------------------------------------------------- the build --
class TheBuildsRecord(unittest.TestCase):
    """bench/n_builds.py: the record's fields, its pin in the registration, its files and flags."""

    def parse(self, **kw):
        k = kit()
        return NB.parse_record(record_text(k.nclone, **kw), kw.get("want_tree"))

    def test_the_committed_record_reads_and_names_the_registered_commit(self):
        b = NB.parse_record(REAL_RECORD, REAL_TREE)
        self.assertEqual((b["commit"], b["version_commit"], b["tree"]), (NP.BUILD_COMMIT, NP.BUILD_COMMIT[:9], REAL_TREE))
        self.assertEqual(b["server"], b["bindir"] + "/llama-server")
        self.assertEqual((len(b["files"]), len(b["links"])), (15, 14))
        self.assertEqual(NB.RECORD_REL, NP.BUILD_RECORD)
        self.assertEqual((NB.BUILD, NB.SUFFIX), (NP.BUILD_TAG, "-" + NP.BUILD_TAG))
        # every flag of every arm's registered argv is one its --help lists
        reg = AC.registered_n_argv(NP, (ROOT / NP.PREREG).read_text(encoding="utf-8"))
        for arm in ARMS:
            flags = [x for x in reg[arm] if re.fullmatch(r"--?[A-Za-z][A-Za-z0-9-]*", x)] + ["-m", "--host", "--port"]
            self.assertEqual(NB.flag_problems(b, flags), [], arm)
        self.assertEqual(NB.flag_problems(b, ["--no-such-flag"]), [f"{NB.BUILD}: llama-server --help does not list "
                                                                    f"--no-such-flag"])

    def test_a_record_of_another_commit_tree_or_directory_is_refused(self):
        k = kit()
        for kw, why in (({"commit": "ab" * 20}, "not the registered"),
                        ({"version": "abcdef012"}, "version line names commit abcdef012"),
                        ({"runpath": k.t / "elsewhere"}, "is not its directory's build/bin"),
                        ({"flags": ""}, None)):
            with self.subTest(kw=kw):
                if why is None:
                    self.assertEqual(NB.parse_record(record_text(k.nclone, **kw))["flags"], [])
                    continue
                with self.assertRaises(NB.RecordError) as e:
                    NB.parse_record(record_text(k.nclone, **kw))
                self.assertIn(why, str(e.exception))
        with self.assertRaises(NB.RecordError) as e:
            NB.parse_record(record_text(k.nclone), "cd" * 20)
        self.assertIn("not the registered", str(e.exception))
        self.assertEqual(NB.parse_record(record_text(k.nclone), REAL_TREE)["tree"], REAL_TREE)
        bad = record_text(k.nclone).replace("== sha256 (files, symlinks resolved) ==\n",
                                            "== sha256 (files, symlinks resolved) ==\n  odd line here now\n")
        with self.assertRaises(NB.RecordError) as e:
            NB.parse_record(bad)
        self.assertIn("is not NAME HEX or NAME -> TARGET", str(e.exception))

    def test_the_registration_must_give_the_records_sha256_and_the_tree_once(self):
        # the registration without the two sentences, whether or not its addendum is merged yet
        text = (ROOT / NP.PREREG).read_text(encoding="utf-8")
        text = without_build_addendum(text)
        self.assertEqual(NB.REGISTERED.findall(" ".join(text.split())), [])
        with self.assertRaises(NB.RecordError) as e:
            NB.registered(text)
        self.assertIn("gives the build record's sha256 0 times, not once", str(e.exception))
        sha, tree = "12" * 32, "34" * 20
        once = with_addendum(text, sha, tree)
        self.assertEqual(NB.registered(once), (sha, tree))
        with self.assertRaises(NB.RecordError) as e:
            NB.registered(with_addendum(once, "56" * 32, tree).replace(f"the build's tree is `{tree}`", "x", 1))
        self.assertIn("gives the build record's sha256 2 times, not once", str(e.exception))
        with self.assertRaises(NB.RecordError) as e:
            NB.registered(into_n(once, f"And the build's tree is `{'78' * 20}`."))
        self.assertIn("gives the build's tree 2 times, not once", str(e.exception))
        with self.assertRaises(NB.RecordError) as e:
            NB.registered(once.replace(f"the build's tree is `{tree}`", "x"))
        self.assertIn("gives the build's tree 0 times, not once", str(e.exception))
        # a sentence after Phase N's section is not Phase N's
        try:
            got = NB.registered(once + f"\n## Phase O: next\n\nthe build's tree is `{'78' * 20}`\n")
        except NB.RecordError as e:
            self.fail(f"a later section's sentence was read as Phase N's: {e}")
        self.assertEqual(got, (sha, tree))

    def test_a_record_of_another_sha256_is_refused_and_its_files_are_checked(self):
        k = kit()
        self.assertEqual(NB.read_record(None, k.repo), k.nbuild)
        with self.assertRaises(NB.RecordError) as e:
            NB.read_record("0" * 64, k.repo)
        self.assertIn("not the registered", str(e.exception))
        self.assertEqual(NB.file_problems(k.nbuild), [])
        k2 = NKit()
        (k2.nbin / "libllama.so.1.1.1").write_text("another library\n")
        got = NB.file_problems(k2.nbuild)
        self.assertEqual(len(got), 1)
        self.assertIn("libllama.so.1.1.1 has sha256", got[0])


ADDENDUM_HEAD = "### 2026-12-15: the build's record"


def prepared_addendum() -> str:
    """The build's addendum as bench/N_HARNESS.md prepares it: the fenced block that starts with its heading."""
    doc = (ROOT / "bench" / "N_HARNESS.md").read_text(encoding="utf-8")
    m = re.search(r"^```\n(" + re.escape(ADDENDUM_HEAD) + r"\n.*?)^```$", doc, re.M | re.S)
    assert m, "bench/N_HARNESS.md holds no prepared addendum"
    return m.group(1)


SANDBOX_HEAD = "### 2026-12-15: the grader's sandbox"


def sandbox_addendum() -> str:
    """The sandbox's addendum as the registration holds it, from its heading to the next heading."""
    text = (ROOT / NP.PREREG).read_text(encoding="utf-8")
    m = re.search(r"^" + re.escape(SANDBOX_HEAD) + r"\n.*?(?=^#{2,3} |\Z)", text, re.M | re.S)
    assert m, "the registration has no addendum on the sandbox"
    return m.group(0).rstrip("\n") + "\n"


class TheBuildsAddendum(unittest.TestCase):
    """The addendum bench/N_HARNESS.md prepares gives the committed record's sha256 and the record's tree
    in the forms bench/n_builds.py reads, by the registration's rules for an addendum; once the
    registration holds one, it is that text."""

    def test_the_prepared_text_registers_the_committed_record(self):
        add = prepared_addendum()
        text = (ROOT / NP.PREREG).read_text(encoding="utf-8")
        if ADDENDUM_HEAD not in text:
            m = re.search(r"^## Phase N:.*?(?=^## |\Z)", text, re.M | re.S)
            text = text[:m.end()].rstrip("\n") + "\n\n" + add + text[m.end():]
        sha = hashlib.sha256((ROOT / NB.RECORD_REL).read_bytes()).hexdigest()
        self.assertEqual(NB.registered(text), (sha, REAL_TREE))
        root = TG.scratch()
        (root / NB.RECORD_REL).parent.mkdir(parents=True)
        shutil.copy(ROOT / NB.RECORD_REL, root / NB.RECORD_REL)
        (root / "PREREGISTRATION.md").write_text(text, encoding="utf-8")
        b = NB.read_record(None, root)
        self.assertEqual((b["commit"], b["tree"], b["files"]), (NP.BUILD_COMMIT, REAL_TREE, NB.parse_record(REAL_RECORD)["files"]))

    def test_the_house_rules_for_an_addendum(self):
        for add in (prepared_addendum(), sandbox_addendum()):
            with self.subTest(head=add.splitlines()[0]):
                self.house_rules(add)

    def house_rules(self, add: str):
        self.assertRegex(add.splitlines()[0], r"^### \d{4}-\d\d-\d\d: \S")
        self.assertEqual([x for x in add.splitlines() if len(x) > 78], [])
        self.assertEqual(re.findall(r"(?<![A-Za-z0-9.])\d+\.\d+", add), [])
        flat = " ".join(add.split())
        self.assertIsNone(re.search(r"limit[^.]*[0-9]+ s(econds?)?\b|[0-9]+ s(econds?)?\b[^.]*limit", flat, re.I))
        self.assertNotIn(".gguf", add)
        self.assertTrue("No verdict, level, arm, schedule, rule or prediction above changes." in flat
                        or "No verdict, level, arm, schedule or prediction above changes, and no rule but the "
                           "grading's sandbox and its pass rule, which follow." in flat, flat[:300])

    def test_a_merged_addendum_is_the_prepared_one(self):
        text = (ROOT / NP.PREREG).read_text(encoding="utf-8")
        sec = NB.phase_n_section(text)
        if "PROVENANCE.txt` (sha256" not in " ".join(sec.split()):
            self.assertNotIn(ADDENDUM_HEAD, sec)
            return
        self.assertEqual(sec.count(ADDENDUM_HEAD + "\n"), 1)
        self.assertIn(prepared_addendum(), sec)
        sha = hashlib.sha256((ROOT / NB.RECORD_REL).read_bytes()).hexdigest()
        self.assertEqual(NB.registered(text), (sha, REAL_TREE))


# ----------------------------------------------------------------- the plan --
class ThePlan(unittest.TestCase):
    """bench/n_plan.py: the blocks, the constants and the files, each held to its source."""

    def test_the_blocks_are_the_registered_square(self):
        got = PLAN.blocks()
        self.assertEqual(got, [list(r) for r in NP.schedule()])
        self.assertEqual((len(got), {len(r) for r in got}), (6, {6}))
        self.assertEqual(sorted(got[0]), sorted(ARMS))
        self.assertEqual(NP.balance_problems(got), [])
        text = PLAN.OUTPUT.read_text(encoding="utf-8")
        self.assertEqual(PLAN.output_blocks(text), got)
        # a table whose rows are in another order is refused
        rows = [x for x in text.splitlines() if re.match(r"^\| \d \| ", x)]
        swapped = text.replace(rows[0], "@").replace(rows[1], rows[0].replace("| 1 |", "| 2 |")).replace(
            "@", rows[1].replace("| 2 |", "| 1 |"))
        with mock.patch.object(Path, "read_text", lambda self, **kw: swapped):
            with self.assertRaises(SystemExit) as e:
                PLAN.blocks()
        self.assertIn("is not n_predictions_output.md's table of blocks", str(e.exception))

    def test_d_reports_names_are_held_to_n_predictions(self):
        self.assertEqual(PLAN.names_problems(), [])
        for attr, other in (("N_BUILD", "u0000000"), ("MODEL2_SUFFIX", "-qwen35"), ("MODEL_SUFFIX", "-mtp"),
                            ("MODEL2_DROP", ["-ot", "x=CPU"])):
            with self.subTest(attr=attr), mock.patch.object(D, attr, other):
                self.assertEqual(len(PLAN.names_problems()), 1)
                with self.assertRaises(SystemExit):
                    PLAN.blocks()
        for key, other in (("seed", 1), ("arms", ARMS[::-1]), ("repeats", 5)):
            with self.subTest(key=key), mock.patch.dict(D.RUNS[PLAN.RUN], {key: other}):
                self.assertEqual(len(PLAN.names_problems()), 1)

    def test_the_constants_are_n_predictions(self):
        c = PLAN.constants()
        self.assertEqual((c["SEED"], c["ARMS"], c["BLOCKS"]), (NP.SEED, ",".join(ARMS), 6))
        self.assertEqual((c["MODEL_SUFFIX"], c["MODEL2_SUFFIX"], c["BIN_SUFFIX"]), (NP.SUFFIX4, NP.SUFFIX36, NB.SUFFIX))
        self.assertEqual(c["MODEL2_DROP"].split(), NP.Q4_FLAG)
        self.assertEqual((c["MODEL_ARCH"], c["MODEL2_ARCH"]), ("qwen4exp", "qwen35moe"))
        self.assertEqual((c["D2T_LOG"], c["CAP"], c["HANG_S"]), (NP.D2T_LOG, 2048, 120))

    def test_the_files_are_read_from_the_section_each_once(self):
        got = {m: (p, s, n) for m, p, s, n in PLAN.files()}
        self.assertEqual(sorted(got), ["qwen36", "qwen4", "qwen4-second"])
        for m in ("qwen36", "qwen4"):
            self.assertEqual(got[m], (FILES[m]["path"], FILES[m]["sha256"], FILES[m]["bytes"]))
        self.assertEqual(got["qwen4-second"][0], FILES["qwen4"]["path"].replace("00001-of", "00002-of"))
        text = (ROOT / NP.PREREG).read_text(encoding="utf-8")
        line = f"`{FILES['qwen36']['path']}`, sha256 `{FILES['qwen36']['sha256']}`, 18,209,036,576 bytes"
        self.assertEqual(PLAN.section(text).count(line), 1)
        with self.assertRaises(SystemExit) as e:
            PLAN.files(into_n(text, f"### 2026-12-16: again\n\n{line}."))
        self.assertIn("2 times, not once", str(e.exception))
        other = text.replace(FILES["qwen36"]["sha256"], "0" * 64)
        with self.assertRaises(SystemExit) as e:
            PLAN.files(other)
        self.assertIn("not docs/weights/n_files.json's", str(e.exception))
        # a section that follows Phase N's is not read
        after = text + f"\n## Phase O: another\n\n{line}.\n"
        try:
            self.assertEqual(len(PLAN.files(after)), 3)
        except SystemExit as e:
            self.fail(f"a later section's text was read as Phase N's: {e}")
        with mock.patch.object(PLAN.NP, "BLOCKS", 5):
            with self.assertRaises(SystemExit) as e:
                PLAN.blocks()
        self.assertIn("the square has 6 blocks, not 5", str(e.exception))


# ---------------------------------------------------------------- the names --
class TheNames(unittest.TestCase):
    """The runner under Phase N's environment: each arm's build, file, architecture and argv."""

    def test_each_arm_runs_on_the_build_and_loads_its_models_file(self):
        m, k = module(), kit()
        for arm in ARMS:
            with self.subTest(arm=arm):
                p = m.parse_arm(arm)
                self.assertIsNotNone(p)
                self.assertTrue(p["alt_bin"])
                self.assertEqual((p["model2"], p["alt_model"]), (arm in Q36, arm in Q4))
                self.assertEqual(m.arm_server_bin(arm), str(k.nserver))
                self.assertEqual(m.arm_build(arm), NB.BUILD)
                self.assertEqual(m.arm_target(arm), str(k.q36 if arm in Q36 else k.new1))
                self.assertEqual(m.arm_arch(arm), FILES["qwen36" if arm in Q36 else "qwen4"]["architecture"])
                self.assertTrue(m.arm_is_streamed(arm))
                self.assertEqual(m.arm_is_model2(arm), arm in Q36)
        self.assertIsNone(m.parse_arm("baseline-u4897f07-qwen35"))
        self.assertEqual(m.n_problems(ARMS), [])
        self.assertEqual(m.arm_problems(ARMS), [])

    def test_each_arms_argv_is_the_reports_and_the_sections(self):
        k = kit()
        m = k.load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131")
        reg = AC.registered_n_argv(NP, (ROOT / NP.PREREG).read_text(encoding="utf-8"))
        for arm in ARMS:
            with self.subTest(arm=arm):
                got = m.arm_server_cmd(arm)
                self.assertEqual(got, D.argv_of(k.man(), arm))
                own = str(k.q36 if arm in Q36 else k.new1)
                self.assertEqual(got[got.index("-m") + 1], own)
                i = got.index(str(k.nserver)) + 1
                rest = [x for j, x in enumerate(got[i:]) if x not in ("-m", "--host", "--port")
                        and got[i:][j - 1] not in ("-m", "--host", "--port")]
                self.assertEqual(rest, reg[arm])
                self.assertEqual("-ot" in got, arm in Q4)
        # a Qwen3.6 arm's argv is its Qwen4 counterpart's without the one flag and its value, -m aside
        for a36, a4 in zip(Q36, Q4):
            x, y = m.arm_server_cmd(a36), m.arm_server_cmd(a4)
            i = y.index("-ot")
            self.assertEqual(y[i:i + 2], NP.Q4_FLAG)
            y = y[:i] + y[i + 2:]
            y[y.index("-m") + 1] = x[x.index("-m") + 1]
            self.assertEqual(x, y)

    def test_the_sections_argv_is_the_one_its_arms_paragraph_states(self):
        reg = AC.registered_n_argv(NP, (ROOT / NP.PREREG).read_text(encoding="utf-8"))
        self.assertEqual(sorted(reg), sorted(ARMS))
        self.assertEqual(reg[NP.arm("qwen4", 3)][-6:], ["--spec-draft-n-max", "3", "--spec-draft-n-min", "1",
                                                        "--spec-type", "draft-mtp"])
        self.assertNotIn("--spec-type", reg[NP.arm("qwen36", 0)])
        text = (ROOT / NP.PREREG).read_text(encoding="utf-8")
        for other, count in (("## Phase N: x\n\nno argv here\n", 0), (into_n(text, NB.phase_n_section(text)[3:]), 2)):
            try:
                got = AC.registered_n_argv(NP, other)
                self.fail(f"an argv stated {count} times was read: {sorted(got)}")
            except ValueError as e:
                self.assertIn(f"states its servers' argv {count} times, not once", str(e))
            except Exception as e:  # noqa: BLE001 - any other failure is not the refusal
                self.fail(f"{type(e).__name__}: {e}")

    def test_settings_that_are_not_phase_ns_are_refused(self):
        k = kit()
        k.refused(self, "BENCH_MODEL2_SUFFIX is Phase N's", BENCH_N_BUILD=None, BENCH_D2T_LOG=None)
        k.refused(self, "BENCH_N_BUILD=on is Phase N's: it needs BENCH_MODEL2_SUFFIX", BENCH_ALT_MODEL2=None,
                  BENCH_MODEL2_SUFFIX=None, BENCH_MODEL2_DROP=None, BENCH_MODEL_ARCH=None, BENCH_MODEL2_ARCH=None)
        k.refused(self, "go together", BENCH_ALT_MODEL2=None)
        k.refused(self, "is not one flag and its value", BENCH_MODEL2_DROP="-ot")
        k.refused(self, "needs BENCH_MODEL_ARCH and BENCH_MODEL2_ARCH", BENCH_MODEL2_ARCH=None)
        k.refused(self, "one ends with the other", BENCH_MODEL2_SUFFIX="-x" + NP.SUFFIX4)
        k.refused(self, "is not on or off", BENCH_N_BUILD="yes")
        k.refused(self, "is not the build's", BENCH_BIN_SUFFIX="-pr33778")
        k.refused(self, "bench/n_builds.py refuses the build's record", BENCH_BUILD_RECORD_SHA="0" * 64)
        k.refused(self, "are Phase N's: they need BENCH_MODEL2_SUFFIX", BENCH_ALT_MODEL2=None, BENCH_MODEL2_SUFFIX=None)
        k.refused(self, "BENCH_D2T_LOG is Phase N's", BENCH_N_BUILD=None, BENCH_ALT_MODEL2=None,
                  BENCH_MODEL2_SUFFIX=None, BENCH_MODEL2_DROP=None, BENCH_MODEL_ARCH=None, BENCH_MODEL2_ARCH=None)

    def test_the_settings_checks(self):
        k = kit()
        for env, why, arms in (
                ({"LLAMA_SERVER_BIN": str(k.server)}, "runs one build", ARMS),
                ({"MODEL_TARGET": str(k.old1)}, "both name the first model's file", ARMS),
                ({"BENCH_ALT_MODEL2": str(k.t / "missing.gguf")}, "is not a file", ARMS),
                ({"BENCH_ALT_MODEL2": str(k.new1)}, "is BENCH_ALT_MODEL itself", ARMS),
                ({"BENCH_D2T_LOG": None}, "needs BENCH_D2T_LOG", ARMS),
                ({"BENCH_RESUME": "off"}, "needs BENCH_RESUME=on", ARMS),
                ({"BENCH_MODEL2_DROP": "-ot nothing=CPU"}, "does not hold -ot nothing=CPU once", ARMS),
                ({}, "every arm ends with", ARMS + ["baseline" + NB.SUFFIX]),
                ({}, "streams every arm", ARMS + [ARMS[0] + "-nostream"])):
            with self.subTest(why=why):
                got = k.load(**env).n_problems(arms)
                self.assertEqual(len([x for x in got if why in x]), 1, got)
        self.assertEqual(k.load().n_problems(ARMS), [])

    def test_an_argv_without_the_flag_to_drop_is_refused(self):
        m = module()
        with mock.patch.object(m, "MODEL2_DROP", ["-ot", "other=CPU"]):
            try:
                got = m.arm_server_cmd(Q36[0])
                self.fail(f"an argv without the flag was accepted: {got}")
            except ValueError as e:
                self.assertIn("0 times, not once", str(e))
            except Exception as e:  # noqa: BLE001 - any other failure is not the refusal
                self.fail(f"{type(e).__name__}: {e}")
        self.assertIn("-ot", m.arm_server_cmd(Q4[0]))


class TheArgvCheck(unittest.TestCase):
    """bench/d_argv_check.py --n1: the runner's argv of each arm is the report's and the section's."""

    def check(self, k, *args, **env) -> subprocess.CompletedProcess:
        return subprocess.run([PY, str(k.repo / "bench" / "d_argv_check.py"), *args], cwd=k.repo,
                              env=k.env(**{"BENCH_PIN_CPUS": "0-7", "BENCH_THREADS": "8", "BENCH_PORT": "18131",
                                           **env}), capture_output=True, text=True, timeout=120)

    def test_the_six_arms_pass_and_each_difference_is_counted(self):
        k = NKit()
        p = self.check(k, "--n1", ",".join(ARMS))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("6 arms, 0 differences", p.stdout)
        p = self.check(k, "--n1", ",".join(ARMS[:5]))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("--n1 checks Phase N's six arms", p.stdout)
        p = self.check(k, "--n1", ",".join(ARMS), BENCH_MODEL2_DROP="-ot other=CPU")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("--n1 checks Phase N's environment", p.stdout)
        # another thread count: every arm's argv is neither the report's nor the section's
        p = self.check(k, "--n1", ",".join(ARMS), BENCH_THREADS="7")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("6 arms, 12 differences", p.stdout)
        for arm in ARMS:
            self.assertIn(f"{arm}: the runner would start\n", p.stdout)
            self.assertIn(f"{arm}: the runner would start, after its binary,", p.stdout)
        p = self.check(k, "--n1", ",".join(ARMS), BENCH_PORT="18199")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("the runner's port is 18199, the report's 18131", p.stdout)

    def test_an_argv_the_section_does_not_state_and_a_flag_the_build_does_not_list(self):
        k = NKit()
        f = k.repo / "PREREGISTRATION.md"
        reg = f.read_text()
        new = re.sub(r"(at depth 2 adding\s+`--spec-draft-n-max 2\s+--spec-draft-n-min) 1", r"\1 2", reg, count=1)
        self.assertNotEqual(new, reg)
        f.write_text(new)
        p = self.check(k, "--n1", ",".join(ARMS))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("6 arms, 4 differences", p.stdout)
        for arm in MTP:
            self.assertIn(f"{arm}: the runner would start, after its binary,", p.stdout)
        k = NKit()
        flags = "\n".join(x for x in re.search(r"^== Flags .*?\n(.*?)(?=^== |\Z)", REAL_RECORD, re.M | re.S)
                          .group(1).splitlines() if "--spec-type" not in x)
        k.write_record(flags=flags)
        p = self.check(k, "--n1", ",".join(ARMS), BENCH_BUILD_RECORD_SHA=k.nrec_sha)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("6 arms, 4 differences", p.stdout)
        for arm in MTP:
            self.assertIn(f"{arm}: {NB.BUILD}: llama-server --help does not list --spec-type", p.stdout)
        k = NKit()
        f = k.repo / "PREREGISTRATION.md"
        f.write_text(re.sub(r"Phase I's Qwen4 servers ran", "Phase I's servers ran", f.read_text(), count=1))
        p = self.check(k, "--n1", ",".join(ARMS))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("refused: Phase N's section states its servers' argv 0 times, not once", p.stdout)


class TheReportReadsTheNames(unittest.TestCase):
    """analysis/d_report.py: n1's names, each arm's build, model and file, and n1 left to its own report."""

    def test_each_arm_splits_into_its_build_model_and_depth(self):
        man = {"server_bin": {NB.BUILD: "/s"}, "target": "/q4", "alt_target": "/q4", "alt_target2": "/q36", "draft": None}
        for arm in ARMS:
            with self.subTest(arm=arm):
                argv = D.argv_of(man, arm)
                self.assertEqual(argv[argv.index("-m") + 1], "/q36" if arm in Q36 else "/q4")
                self.assertEqual(D.loads_model2(arm), arm in Q36)
                self.assertEqual("-ot" in argv, arm in Q4)
                self.assertEqual(D.is_mtp(arm), arm in MTP)
                if arm in MTP:
                    self.assertEqual(D.depth(arm), int(arm.split("-n")[1][0]))

    def test_d_report_leaves_n1_to_its_own_report(self):
        t = TG.scratch()
        (t / "sq1").mkdir()
        (t / "sq1" / "manifest.json").write_text(json.dumps({"schedule_seed": NP.SEED}))
        res, problems = D.load(t)
        self.assertIsNone(res)
        self.assertIn("analysis/n_report.py", problems[0])


class TheIdentity(unittest.TestCase):
    """A server must name its arm's file, the architecture of its header and, with MTP, the file
    its draft context is created against."""

    def ident(self, arm: str, **kw) -> dict:
        k = kit()
        f = str(k.q36 if arm in Q36 else k.new1)
        base = {"commit": NP.BUILD_COMMIT[:9], "model_path": f, "props": {"model_path": f},
                "arch": FILES["qwen36" if arm in Q36 else "qwen4"]["architecture"],
                "mtp_draft_model": f if D.is_mtp(arm) else None}
        return {**base, **kw}

    def problems(self, arm: str, **kw) -> list[str]:
        m = module()
        with mock.patch.object(m, "_LIB_BASELINES", {}):
            return m.check_identity(arm, 0, self.ident(arm, **kw), NB.expected_lib_hashes(kit().nbuild))

    def test_each_arms_own_server_passes_and_anothers_does_not(self):
        k = kit()
        for arm in ARMS:
            other_arch = FILES["qwen4" if arm in Q36 else "qwen36"]["architecture"]
            other_file = str(k.new1 if arm in Q36 else k.q36)
            with self.subTest(arm=arm):
                self.assertEqual(self.problems(arm), [])
                got = self.problems(arm, arch=other_arch)
                self.assertEqual(len(got), 1, got)
                self.assertIn(f"names the architecture {other_arch!r}, not its file's", got[0])
                self.assertEqual(len(self.problems(arm, arch=None)), 1)
                got = self.problems(arm, model_path=other_file, props={"model_path": other_file})
                self.assertEqual(len([x for x in got if "says the target is" in x]), 2, got)
                self.assertIn("BENCH_ALT_MODEL2" if arm in Q36 else "MODEL_TARGET", got[0])
                got = self.problems(arm, commit="abcdef012")
                self.assertEqual(len([x for x in got if "server reports commit" in x]), 1, got)
                if D.is_mtp(arm):
                    got = self.problems(arm, mtp_draft_model=other_file)
                    self.assertEqual(len([x for x in got if "creates the MTP draft context against" in x]), 1, got)
                else:
                    got = self.problems(arm, mtp_draft_model=other_file)
                    self.assertEqual(len([x for x in got if "a server without MTP creates" in x]), 1, got)

    def test_the_log_names_the_architecture(self):
        k = NKit()
        p = k.run(BENCH_ARMS=f"{Q36[1]},{Q4[0]}", BENCH_ONLY_TAGS=None, BENCH_LOAD_PILOT="on",
                  BENCH_REQUEST_LIMITS=None)
        self.assertEqual(p.returncode, 0, p.stdout[-800:] + p.stderr[-800:])
        for arm in (Q36[1], Q4[0]):
            s = k.record(arm, 0)["servers"][0]
            self.assertEqual(s["server_identity"]["arch"], FILES["qwen36" if arm in Q36 else "qwen4"]["architecture"])
            self.assertEqual(s["server_identity"]["model_path"], str(k.q36 if arm in Q36 else k.new1))


# -------------------------------------------------------------- the stream --
def chunk(t: float, **delta) -> tuple[dict, float]:
    return {"choices": [{"delta": delta, "finish_reason": None}]}, t


class TheChannelTimes(unittest.TestCase):
    """The first answer chunk is the first whose answer text is not empty once whitespace is stripped,
    after the last reasoning chunk; none if there is no such chunk."""

    def times(self, *chunks) -> tuple:
        got = IS.channel_times({"chunks": list(chunks)})
        self.assertEqual(sorted(got), ["first_answer_ms", "last_reasoning_ms"])
        return got["last_reasoning_ms"], got["first_answer_ms"]

    def test_reasoning_then_an_answer(self):
        self.assertEqual(self.times(chunk(1, role="assistant", content=None), chunk(2, reasoning_content="a"),
                                    chunk(3, reasoning_content="b"), chunk(4, content="\n\n"), chunk(5, content="The"),
                                    chunk(6, content=" end")), (3, 5))

    def test_an_answer_of_whitespace_alone_is_none(self):
        self.assertEqual(self.times(chunk(2, reasoning_content="a"), chunk(4, content="\n"), chunk(5, content="  ")),
                         (2, None))

    def test_no_reasoning_and_no_answer(self):
        self.assertEqual(self.times(chunk(2, content="x"), chunk(3, content="y")), (None, 2))
        self.assertEqual(self.times(chunk(2, reasoning_content="a")), (2, None))
        self.assertEqual(self.times(), (None, None))

    def test_answer_text_before_the_last_reasoning_chunk_is_not_the_answers_first(self):
        self.assertEqual(self.times(chunk(1, reasoning_content="a"), chunk(2, content="early"),
                                    chunk(3, reasoning_content="b"), chunk(4, content="late")), (3, 4))
        self.assertEqual(self.times(chunk(1, reasoning_content="a"), chunk(2, content="early"),
                                    chunk(3, reasoning_content="b")), (3, None))

    def test_an_empty_reasoning_delta_is_no_reasoning_chunk(self):
        self.assertEqual(self.times(chunk(1, reasoning_content="a"), chunk(2, content="x"),
                                    chunk(3, reasoning_content="")), (1, 2))

    def test_the_closing_chunks_are_not_read(self):
        fin = ({"choices": [{"delta": {}, "finish_reason": "stop"}]}, 9.0)
        use = ({"choices": [], "usage": {}}, 10.0)
        self.assertEqual(self.times(chunk(1, reasoning_content="a"), chunk(2, content="x"), fin, use), (1, 2))


class TheRowsKeepTheChannelTimes(unittest.TestCase):
    """A run's streamed rows keep the two times with their stream; a pilot's keep neither."""

    @classmethod
    def setUpClass(cls):
        cls.k = NKit()
        tags = cls.k.tags(2)
        cls.tags = tags
        cls.p = cls.k.run(BENCH_ARMS=f"{Q36[0]},{Q4[1]}", BENCH_ONLY_TAGS=",".join(tags))

    def test_a_runs_rows(self):
        self.assertEqual(self.p.returncode, 0, self.p.stdout[-800:] + self.p.stderr[-800:])
        for arm in (Q36[0], Q4[1]):
            for t in self.tags:
                s = self.k.row(arm, t)["stream"]
                with self.subTest(arm=arm, tag=t):
                    self.assertIsInstance(s.get("last_reasoning_ms"), float)
                    self.assertIsInstance(s.get("first_answer_ms"), float)
                    self.assertLessEqual(s["last_reasoning_ms"], s["first_answer_ms"])
                    self.assertLessEqual(s["first_answer_ms"], s["steps"][-1][4])
        man = json.loads((self.k.out / "manifest.json").read_text())
        self.assertEqual((man["n_build"], man["model2_suffix"], man["model2_drop"], man["d2t_log"]),
                         (True, NP.SUFFIX36, NP.Q4_FLAG, NP.D2T_LOG))
        self.assertEqual(man["arm_arch"], {Q36[0]: "qwen35moe", Q4[1]: "qwen4exp"})
        self.assertEqual(man["alt_target2_files"], [{"path": str(self.k.q36), "sha256": TM.sha_of(self.k.q36)}])
        self.assertEqual(man["arm_target"], {Q36[0]: str(self.k.q36), Q4[1]: str(self.k.new1)})
        self.assertEqual(sorted(man["server_bin"]), [NB.BUILD])
        self.assertEqual(man["build_record"], {"path": NB.RECORD_REL, "sha256": self.k.nrec_sha})
        self.assertEqual(man["build_tree"], self.k.tree)
        done = json.loads((self.k.out / "RUN_COMPLETE.json").read_text())
        self.assertEqual(done["model_sha256_after"]["alt_target2_files"], man["alt_target2_files"])


# ---------------------------------------------------------------- the pilot --
class NPilotKit:
    """A Phase N load pilot as bench/run_d.sh leaves it: n1/ written by the runner against the fake
    build's server (BENCH_LOAD_PILOT=on, the six arms), and the driver's env.txt, offsets.txt,
    state files and RUN_COMPLETE around it."""

    def __init__(self, peak: int | None = 23000, conf: dict | None = None, arms: list[str] | None = None):
        self.k = NKit(conf={"max_tokens": 1100, **(conf or {})})
        self.proc = self.k.run(BENCH_LOAD_PILOT="on", BENCH_ARMS=",".join(arms or ARMS), BENCH_REQUEST_LIMITS=None)
        self.dir = self.k.t / "results" / "pilot" / "nload_20261217_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / "n1"))
        self.sub = self.dir / "n1"
        self.sha = "ab" * 20
        k = self.k
        self.reg = {"qwen4": (FILES["qwen4"]["path"], TM.sha_of(k.new1), k.new1.stat().st_size),
                    "qwen36": (FILES["qwen36"]["path"], TM.sha_of(k.q36), k.q36.stat().st_size),
                    "qwen4-second": (FILES["qwen4"]["path"].replace("00001-of", "00002-of"), TM.sha_of(k.new2),
                                     k.new2.stat().st_size)}
        q4, q36 = self.reg["qwen4"], self.reg["qwen36"]
        (self.dir / "env.txt").write_text(
            "date: 2026-12-17T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-n1  client cpus: 8-10  sampler cpu: 11\n"
            f"new model file: {q4[0]} sha256 {q4[1]} ({q4[2]} bytes)\n"
            f"Qwen3.6's file: {q36[0]} sha256 {q36[1]} ({q36[2]} bytes)\n"
            "model check: checked: 3 files, 3 distinct, 30.0 s\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(TG.ZGATE)}\n"
            f"git: {self.sha} 0 modified tracked files\n")
        (self.dir / "offsets.txt").write_text(TG.OFFSETS_TXT)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            (self.dir / f).write_text(TG.ZEROED_STATE)
        (self.dir / "RUN_COMPLETE").write_text("2026-12-17T10:00:00+08:00\n")
        self.argv = {}
        for arm in ARMS:
            f = self.sub / f"{arm}__rep0.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            if peak is not None:
                r["load_pilot"]["peak_mib"] = peak
            f.write_text(json.dumps(r))
            self.argv[arm] = next((s["argv"] for s in r["servers"] if s.get("argv")), None)
        self.cpus = {s.get("cpus_allowed") for a in self.argv for s in self.record(a)["servers"]} - {None}
        self.client = json.loads((self.sub / "manifest.json").read_text())["client_cpus"]

    def record(self, arm: str, d: Path | None = None) -> dict:
        return json.loads(((d or self.dir) / "n1" / f"{arm}__rep0.json").read_text())

    def copy(self) -> Path:
        d = TG.scratch() / "results" / "pilot" / self.dir.name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, fn) -> None:
        r = self.record(arm, d)
        fn(r)
        (d / "n1" / f"{arm}__rep0.json").write_text(json.dumps(r))

    def log(self, d: Path, arm: str) -> Path:
        return d / "n1" / self.record(arm, d)["servers"][0]["server_log"]

    def patched(self):
        """The kit's servers are not at the registered path and port, nor pinned to vCPUs 0-7, its
        client not on 8 to 10, and its build's record and model files are the kit's: those, and only
        those, are the kit's in the checks. Phase I's shares are read first, from Phase I's own records,
        which the patches below would change."""
        NC.phase_i_shares()
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(NR, "registered_files", lambda: self.reg))
        s.enter_context(mock.patch.object(NR.H, "h_argv", lambda man, arm: self.argv.get(arm)))
        s.enter_context(mock.patch.object(NR.H, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(NR, "CLIENT_CPUS", self.client))
        s.enter_context(mock.patch.object(NR, "read_build", lambda: (self.k.nbuild, self.k.nrec_sha, None)))
        return s

    def control(self, d: Path | None = None) -> dict:
        with self.patched():
            return NC.control(d or self.dir)

    def main(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with self.patched(), contextlib.redirect_stdout(buf):
            rc = NC.main(list(argv))
        return rc, buf.getvalue()


class TheNPilotControl(unittest.TestCase):
    """bench/n_control.py on a pilot the runner wrote: each registered check both ways, in every arm."""

    @classmethod
    def setUpClass(cls):
        cls.kit = NPilotKit()

    def fails(self, edit, why: str) -> None:
        d = self.kit.copy()
        edit(d)
        try:
            v = self.kit.control(d)
        except Exception as e:  # noqa: BLE001 - a control that crashes has not refused the pilot
            self.fail(f"the control crashed instead of failing ({why}): {type(e).__name__}: {e}")
        self.assertEqual(v["verdict"], "fail", why)
        self.assertTrue(any(why in x for x in v["reasons"]), (why, v["reasons"]))

    def srv(self, arm, fn):
        return lambda d: self.kit.edit(d, arm, lambda r: fn(r["servers"][0]))

    def idle(self, arm, fn):
        """A second server instance of the arm that answered nothing, a copy of the first, changed by fn."""
        def edit(r):
            s = json.loads(json.dumps(r["servers"][0]))
            s["instance"] = 2
            fn(s)
            r["servers"].append(s)
        return lambda d: self.kit.edit(d, arm, edit)

    def rows(self, arm, fn):
        return lambda d: self.kit.edit(d, arm, lambda r: [fn(x) for x in r["rows"]])

    def other(self, arm: str) -> tuple[str, str]:
        k = self.kit.k
        m = "qwen4" if arm in Q36 else "qwen36"
        return str(k.new1 if arm in Q36 else k.q36), FILES[m]["architecture"]

    def test_the_clean_pilot_passes_and_records_memory_and_start_times(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stdout + self.kit.proc.stderr)
        v = self.kit.control()
        self.assertEqual((v["verdict"], v["reasons"]), ("pass", []))
        self.assertEqual(list(v["counts"]), ARMS)
        self.assertEqual(v["shares"], {2: 0.256, 3: 0.203})
        for arm in ARMS:
            c = v["counts"][arm]
            self.assertEqual((c["answered"], c["instances"], c["peak_mib"]), (2, 1, 23000), arm)
            self.assertEqual(len(c["memory"]), 1, arm)
            m = c["memory"][0]
            self.assertIsInstance(m["rss_mib"], int, arm)
            self.assertIsInstance(m["host_available_mib"], int, arm)
            self.assertGreater(m["ready_s"], 0, arm)
            self.assertEqual(c["drafted"] > 0, D.is_mtp(arm), arm)
            for x in self.kit.record(arm)["rows"]:
                self.assertEqual(sorted(k for k in x if k not in NC.ROW_KEYS), [], arm)
                self.assertNotIn("stream", x)

    def test_the_shares_are_the_sections_and_half_of_phase_is(self):
        self.assertEqual(NC.registered_shares(), {2: 0.256, 3: 0.203})
        self.assertEqual(NP.PILOT_ACCEPT_SHARE, 0.5)
        sec = NR.section()
        with mock.patch.object(NR, "section", lambda: sec.replace("0.256 at depth 2", "0.2 at depth 2 ")):
            self.assertIsNone(NC.registered_shares())
        with mock.patch.object(NR, "section", lambda: sec + sec):
            self.assertIsNone(NC.registered_shares())
        with mock.patch.object(NC.NP, "PILOT_ACCEPT_SHARE", 0.6):
            self.assertIsNone(NC.registered_shares())
        # the values are the factor of Phase I's own shares over the pilot's prompts, as n_predictions computes them
        self.assertEqual(NC.phase_i_shares(), {2: 0.256, 3: 0.203})
        with mock.patch.object(NR, "section", lambda: sec.replace("0.256 at depth 2", "0.255 at depth 2")):
            self.assertIsNone(NC.registered_shares())
        with mock.patch.object(NR, "section", lambda: sec.replace("0.203 at depth 3", "0.204 at depth 3")):
            self.assertIsNone(NC.registered_shares())
        for text, why in ((sec + sec, "Phase N's section does not give the share of drafted tokens an MTP arm must "
                                      "accept, once"),
                          (sec.replace("0.256 at depth 2", "0.255 at depth 2"),
                           "Phase N's section's thresholds 0.255 and 0.203 are not 0.5 times Phase I's acceptance over "
                           "the pilot's prompts, 0.256 and 0.203"),
                          (sec.replace("at least 0.5 times Qwen4's share", "at least 0.6 times Qwen4's share"),
                           "Phase N's section gives the pilot's factor as 0.6, not analysis/n_predictions.py's 0.5")):
            with self.subTest(why=why), mock.patch.object(NR, "section", lambda text=text: text):
                v = self.kit.control()
                self.assertIn(why, v["reasons"])

    def test_an_mtp_arm_that_accepts_less_than_its_depths_share_fails(self):
        for arm in MTP:
            least = {2: 0.256, 3: 0.203}[D.depth(arm)]
            drafted = sum(x["draft_n"] for x in self.kit.record(arm)["rows"])
            just = -(-int(least * 1000) * drafted // 1000)            # the least count that reaches the share
            with self.subTest(arm=arm):
                self.assertGreaterEqual(just / drafted, least)
                self.assertLess((just - 1) / drafted, least)

                def put(n, r):
                    r["rows"][0]["draft_n_accepted"], r["rows"][1]["draft_n_accepted"] = n, 0
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: put(just - 1, r)),
                           f"{arm}: over its 2 prompts it accepted {just - 1} of {drafted} drafted tokens, less than "
                           f"the registered share {least}")
                d = self.kit.copy()
                self.kit.edit(d, arm, lambda r: put(just, r))
                self.assertEqual(self.kit.control(d)["reasons"], [])
                self.fails(self.rows(arm, lambda x: x.update(draft_n=0, draft_n_accepted=0)),
                           f"{arm}: over its 2 prompts it accepted 0 of 0 drafted tokens")
        # depth 3's share would not pass depth 2
        a2 = NP.arm("qwen36", 2)
        drafted = sum(x["draft_n"] for x in self.kit.record(a2)["rows"])
        n = int(0.21 * drafted)
        self.fails(lambda d: self.kit.edit(d, a2, lambda r: (r["rows"][0].update(draft_n_accepted=n),
                                                             r["rows"][1].update(draft_n_accepted=0))),
                   f"{a2}: over its 2 prompts it accepted {n} of {drafted}")

    def test_a_qwen36_server_that_trims_its_draft_vocabulary_fails(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                def add(d, a=arm):
                    f = self.kit.log(d, a)
                    f.write_text(f.read_text() + f"load_tensors: {NP.D2T_LOG}\n")
                if arm in Q36:
                    self.fails(add, f"{arm} instance 1: its log holds \"{NP.D2T_LOG}\"")
                    self.fails(self.srv(arm, lambda s: s["server_log_facts"].update(d2t_trim=True)),
                               f"{arm} instance 1: its log's facts do not say that it did not trim its draft "
                               f"vocabulary (True)")
                    self.fails(self.srv(arm, lambda s: s["server_log_facts"].pop("d2t_trim")),
                               f"{arm} instance 1: its log's facts do not say")
                else:
                    d = self.kit.copy()
                    add(d)
                    self.kit.edit(d, arm, lambda r: r["servers"][0]["server_log_facts"].update(d2t_trim=True))
                    self.assertEqual(self.kit.control(d)["reasons"], [])

    def test_the_runner_reads_the_trim_line_from_the_log(self):
        k = NPilotKit(conf={"d2t_line": NP.D2T_LOG, "d2t_models": [Q36_NAME]})
        v = k.control()
        got = {a: k.record(a)["servers"][0]["server_log_facts"]["d2t_trim"] for a in ARMS}
        self.assertEqual(got, {a: a in Q36 and D.is_mtp(a) for a in ARMS})
        for arm in Q36[1:]:
            self.assertIn(f"{arm} instance 1: its log holds \"{NP.D2T_LOG}\"", v["reasons"])
        self.assertEqual(len(v["reasons"]), 4, v["reasons"])

    def test_each_server_names_its_arms_file_architecture_and_draft_context(self):
        for arm in ARMS:
            f, arch = self.other(arm)
            with self.subTest(arm=arm):
                self.fails(self.srv(arm, lambda s: s["server_identity"].update(model_path=f)),
                           f"{arm} instance 1: its server loaded {f!r}")
                self.fails(self.srv(arm, lambda s: s["server_identity"].update(arch=arch)),
                           f"{arm} instance 1: its server log names the architecture {arch!r}, not its file's")
                # the same name in another directory, as Qwen4's earlier file has, is another file
                own = self.kit.record(arm)["servers"][0]["server_identity"]["model_path"]
                twin = str(Path(own).parent.parent / "elsewhere" / Path(own).name)
                self.fails(self.srv(arm, lambda s: s["server_identity"].update(model_path=twin)),
                           f"{arm} instance 1: its server log names the model {twin!r}, not its arm's file")
                self.fails(self.srv(arm, lambda s: s["server_identity"].update(arch=None)),
                           f"{arm} instance 1: its server log names the architecture None")
                if D.is_mtp(arm):
                    self.fails(self.srv(arm, lambda s: s["server_identity"].update(mtp_draft_model=f)),
                               f"{arm} instance 1: its log creates the MTP draft context against {f!r}")
                    self.fails(self.srv(arm, lambda s: s["server_identity"].update(mtp_draft_model=None)),
                               f"{arm} instance 1: its log creates the MTP draft context against None")
                else:
                    self.fails(self.srv(arm, lambda s: s["server_identity"].update(mtp_draft_model=f)),
                               f"{arm} instance 1: a baseline whose log creates an MTP draft context")
                self.fails(self.srv(arm, lambda s: s["server_identity"].update(commit="abcdef012")),
                           f"{arm} instance 1:")

    def test_a_server_that_answered_nothing_still_names_its_arms_file(self):
        for arm in ARMS:
            f, arch = self.other(arm)

            def extra(r, **ident):
                s = json.loads(json.dumps(r["servers"][0]))
                s["instance"] = 2
                s["server_identity"].update(ident)
                r["servers"].append(s)
            with self.subTest(arm=arm):
                d = self.kit.copy()
                self.kit.edit(d, arm, extra)
                self.assertEqual(self.kit.control(d)["reasons"], [])
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: extra(r, model_path=f)),
                           f"{arm} instance 2: its server log names the model {f!r}, not its arm's file")
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: extra(r, arch=arch)),
                           f"{arm} instance 2: its server log names the architecture {arch!r}")
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: extra(r, commit="abcdef012")),
                           f"{arm} instance 2: its server log names commit 'abcdef012', not the build's")
                if D.is_mtp(arm):
                    self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: extra(r, mtp_draft_model=None)),
                               f"{arm} instance 2: its log creates the MTP draft context against None")

    def test_no_qwen36_server_places_a_tensor(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                argv = self.kit.record(arm)["servers"][0]["argv"]
                self.assertEqual("-ot" in argv, arm in Q4)
                if arm in Q36:
                    for flag in ("-ot", "--override-tensor"):
                        def put(d, a=arm, flag=flag):
                            self.kit.edit(d, a, lambda r: r["servers"][0]["argv"].extend([flag, "x=CPU"]))
                        self.fails(put, f"{arm} instance 1: a Qwen3.6 server that places a tensor by -ot")
                else:
                    def drop(d, a=arm):
                        def f(r):
                            av = r["servers"][0]["argv"]
                            i = av.index("-ot")
                            del av[i:i + 2]
                        self.kit.edit(d, a, f)
                    self.fails(drop, f"{arm} instance 1:")

    def test_the_rendered_prompt_ends_with_the_templates_opening(self):
        for arm in ARMS:
            m = "qwen36" if arm in Q36 else "qwen4"
            opening = FILES[m]["generation_opening"]
            with self.subTest(arm=arm):
                self.assertTrue(self.kit.record(arm)["servers"][0]["n_pilot"]["rendered_tail"].endswith(opening))
                self.fails(self.srv(arm, lambda s: s["n_pilot"].update(rendered_tail="<|im_start|>assistant\n")),
                           f"{arm} instance 1: the prompt it renders for the first prompt ends with")
                self.fails(self.srv(arm, lambda s: s["n_pilot"].update(rendered_tail=None)),
                           f"{arm} instance 1: the prompt it renders for the first prompt ends with")
                self.fails(self.srv(arm, lambda s: s["n_pilot"].update(rendered_tail=opening + " ")),
                           f"{arm} instance 1: the prompt it renders for the first prompt ends with")
                self.fails(self.srv(arm, lambda s: s.pop("n_pilot")),
                           f"{arm} instance 1: the prompt it renders for the first prompt ends with")
        # Qwen3.6's opening ends with a newline that Qwen4's does not have: one is not the other
        self.assertNotEqual(FILES["qwen36"]["generation_opening"], FILES["qwen4"]["generation_opening"])
        a36 = Q36[0]
        self.fails(self.srv(a36, lambda s: s["n_pilot"].update(rendered_tail="x" + FILES["qwen4"]["generation_opening"])),
                   f"{a36} instance 1: the prompt it renders")

    def test_memory_and_the_start_time_are_recorded(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.fails(self.srv(arm, lambda s: s["n_pilot"].update(rss_mib=None)),
                           f"{arm} instance 1: its resident memory and the host's available memory are not recorded")
                self.fails(self.srv(arm, lambda s: s["n_pilot"].update(host_available_mib=None)),
                           f"{arm} instance 1: its resident memory and the host's available memory are not recorded")
                self.fails(self.srv(arm, lambda s: s.pop("n_ready_s")),
                           f"{arm} instance 1: its time from start to ready is not recorded")

    def test_every_server_completed_its_warm_up(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(self.kit.record(arm)["servers"][0]["warmup"], {"ok": True})
                for w in ({"ok": False, "error": "x"}, None):
                    self.fails(self.srv(arm, lambda s: s.update(warmup=w)),
                               f"{arm} instance 1: its server completed no warm-up request before it")

    def test_each_mtp_row_keeps_the_logs_step_counts_in_both_families(self):
        self.assertEqual({a.endswith(NP.SUFFIX36) for a in MTP}, {True, False})
        for arm in ARMS:
            rows = self.kit.record(arm)["rows"]
            tag = rows[0]["tag"]
            with self.subTest(arm=arm):
                if not D.is_mtp(arm):
                    self.assertTrue(all(x.get(c) is None for x in rows for c in NR.STEP_COUNTS))
                    continue
                for c in NR.STEP_COUNTS:
                    self.assertTrue(all(isinstance(x[c], int) for x in rows), (arm, c))
                    self.fails(lambda d, a=arm, c=c: self.kit.edit(d, a, lambda r: r["rows"][0].pop(c)),
                               f"{arm} {tag}: its row lacks the log's step counts ['{c}']")
                    self.fails(lambda d, a=arm, c=c: self.kit.edit(d, a, lambda r: r["rows"][0].update({c: None})),
                               f"{arm} {tag}: its row lacks the log's step counts ['{c}']")
                self.assertTrue(all(x["log_draft_calls"] > 0 for x in rows))
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["rows"][0].update(log_draft_calls=0)),
                           f"{arm} {tag}: the log counts no draft step for it")

    def test_a_crash_at_depth_3_answered_again_passes_and_is_listed_with_its_class(self):
        tag2 = json.loads((ROOT / "bench" / "prompts" / "h_prompts.jsonl").read_text().splitlines()[1])
        for first in (Q4[2], Q36[1]):
            with self.subTest(arm=first):
                kit = NPilotKit(conf={"rules": [{"match": tag2["user"], "times": 1, "do": "crash", "xid": [31]}]},
                                arms=[first] + [a for a in ARMS if a != first])
                self.assertEqual(kit.proc.returncode, 0, kit.proc.stdout[-800:] + kit.proc.stderr[-800:])
                v = kit.control()
                self.assertEqual((v["verdict"], v["reasons"]), ("pass", []))
                c = v["counts"][first]
                self.assertEqual((c["answered"], c["instances"], len(c["crashes"])), (2, 2, 1))
                self.assertEqual((c["crashes"][0]["tag"], c["crashes"][0]["attempt"]), (tag2["tag"], 1))
                self.assertIn(c["crashes"][0]["class"], ("P", "D", "O"))
                self.assertEqual(kit.record(first)["crashed"][0]["xid_codes"], [31])
                self.assertEqual(sum(len(x["crashes"]) for x in v["counts"].values()), 1)

    def test_each_response_carries_reasoning_text(self):
        for arm in ARMS:
            tag = self.kit.record(arm)["rows"][1]["tag"]
            with self.subTest(arm=arm):
                for v in (0, None):
                    self.fails(lambda d, a=arm, v=v: self.kit.edit(d, a, lambda r: r["rows"][1].update(n_reasoning_chars=v)),
                               f"{arm} {tag}: its response carries no reasoning text")

    def test_the_parameters_the_baseline_and_the_margin(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                if D.is_mtp(arm):
                    for key in ("n_max", "n_min", "p_min", "backend_sampling"):
                        self.fails(self.srv(arm, lambda s: s["server_log_facts"]["spec_params"].update({key: "7"})),
                                   f"{arm} instance 1: its log shows parameters {{'{key}': '7'}}, not the registered")
                        # a server that answered nothing is read by the control alone
                        self.fails(self.idle(arm, lambda s: s["server_log_facts"]["spec_params"].update({key: "7"})),
                                   f"{arm} instance 2: its log shows parameters {{'{key}': '7'}}, not the registered")
                else:
                    self.fails(self.rows(arm, lambda x: x.update(draft_n=4)),
                               f"{arm}: a baseline whose request drafted tokens")
                    self.fails(self.srv(arm, lambda s: s["server_log_facts"].update(spec_lines=3)),
                               f"{arm} instance 1: a baseline whose log shows speculation lines")
                    self.fails(self.idle(arm, lambda s: s["server_log_facts"].update(spec_lines=3)),
                               f"{arm} instance 2: a baseline whose log shows speculation lines")
                top = NP.CUDA_MIB - NP.MARGIN_MIB
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["load_pilot"].update(peak_mib=top + 1)),
                           f"{arm}: peak {top + 1} MiB, not at least 512 MiB under the 24123 MiB CUDA reports")
                d = self.kit.copy()
                self.kit.edit(d, arm, lambda r: r["load_pilot"].update(peak_mib=top))
                self.assertEqual(self.kit.control(d)["reasons"], [])
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["load_pilot"].update(peak_mib=None)),
                           f"{arm}: peak None MiB")

    def test_the_stream_the_kept_keys_and_the_prompts(self):
        for arm in ARMS:
            tag = self.kit.record(arm)["rows"][0]["tag"]
            with self.subTest(arm=arm):
                def one(fn, a=arm):
                    return lambda d: self.kit.edit(d, a, lambda r: fn(r["rows"][0]))
                self.fails(one(lambda x: x.update(stream_ok=False)),
                           f"{arm} {tag}: its stream breaks the registration's rules")
                self.fails(one(lambda x: x.update(streamed=False)),
                           f"{arm} {tag}: a request of a streamed arm was not streamed")
                self.fails(one(lambda x: x.update(predicted_ms=12.5)), f"{arm} {tag}: the row keeps ['predicted_ms']")
                self.fails(one(lambda x: x.update(stream={"first_answer_ms": 3.0})),
                           f"{arm} {tag}: the row keeps ['stream']")
                self.fails(one(lambda x: x.update(tag="another")), f"{arm}: another is not a request of the pilot's list")
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["rows"].pop()),
                           f"{arm} {self.kit.record(arm)['rows'][1]['tag']}: not answered within")
                self.fails(lambda d, a=arm: (d / "n1" / f"{a}__rep0.json").unlink(), f"{arm}: no record")

    def test_the_checks_of_the_card_the_logs_and_the_attempts(self):
        for arm in ARMS:
            t1, t2 = [x["tag"] for x in self.kit.record(arm)["rows"]]

            def log(fn, a=arm):
                def f(d):
                    p = self.kit.log(d, a)
                    p.write_text(fn(p.read_text()))
                return f

            def crashes(n, cls_codes, answered, a=arm, t=t2):
                def f(r):
                    r["crashed"] = [{"tag": t, "attempt": i + 1, "kernel_log_read": True, "xid_codes": cls_codes,
                                     "class": NR.G.crash_class(cls_codes, False), "error": "x", "phase": "request",
                                     "crash_gate": {"argv": r["crash_gate"]}}
                                    for i in range(n)]
                    if not answered:
                        r["rows"] = [x for x in r["rows"] if x["tag"] != t]
                        r["unanswered"] = [t]
                return lambda d: self.kit.edit(d, a, f)
            with self.subTest(arm=arm):
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r.update(rows=[])),
                           f"{arm}: answered no request, so its server's checks were never made")
                self.fails(self.rows(arm, lambda x: x.update(server_instance=7)),
                           f"{arm}: requests answered by server instance 7, which the record does not list")
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r.update(crashed=[
                    {"tag": t1, "attempt": 1, "alloc_failure": True}])),
                    f"{arm}: a crash with an allocation failure, a failed memory margin")
                self.fails(log(lambda x: x.replace("(24123 MiB", "(24000 MiB")),
                           f"{arm}: its server logs give CUDA's total as 24000 MiB, not the registered 24123")
                self.fails(log(lambda x: x.replace("(24123 MiB", "(no total")),
                           f"{arm}: its server logs give CUDA's total as [], not one value")
                self.fails(log(lambda x: x + "spec common_specu: Drafts may degrade: the draft context missed\n"),
                           f"{arm} instance 1: its log shows `Drafts may degrade`")
                self.fails(log(lambda x: x + "ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate\n"),
                           f"{arm} instance 1: its log shows an allocation failure")
                self.fails(lambda d, a=arm: self.kit.log(d, a).unlink(),
                           f"{arm} instance 1: its server log cannot be read")
                self.fails(self.rows(arm, lambda x: x.update(degrade_lines=1)),
                           f"{arm} {t1}: `Drafts may degrade` lines inside it: 1")
                # four attempts: answered on none after four P or O crashes is listed, not a failure;
                # three, or a D crash among them, or an answer after four, fails
                # in an MTP arm the excused prompt leaves its acceptance unmeasured, which fails the pilot
                d = self.kit.copy()
                crashes(4, [109], False)(d)
                v = self.kit.control(d)
                self.assertEqual([(x["arm"], x["tag"]) for x in v["excepted"]], [(arm, t2)])
                self.assertEqual([x["class"] for x in v["excepted"][0]["attempts"]], ["P"] * 4)
                self.assertEqual(v["reasons"], [f"{arm}: acceptance not measured on both prompts (answered {[t1]})"]
                                 if D.is_mtp(arm) else [])
                self.fails(crashes(3, [109], False), f"{arm} {t2}: not answered within 4 attempts")
                self.fails(crashes(4, [109], True), f"{arm} {t2}: answered after 4 crashes, more than 4 attempts")

                def with_d(dd, a=arm):
                    crashes(4, [109], False)(dd)
                    self.kit.edit(dd, a, lambda r: r["crashed"][2].update(n4_checkpoint=True))
                self.fails(with_d, f"{arm} {t2}: not answered within 4 attempts")
        self.fails(lambda d: (d / "offsets.txt").unlink(), "the pilot has no offsets.txt")
        with mock.patch.object(NR, "read_build", lambda: (None, None, "the build's record: gone")):
            with mock.patch.object(NR, "registered_files", lambda: self.kit.reg), \
                    mock.patch.object(NR.H, "h_argv", lambda man, arm: self.kit.argv.get(arm)):
                v = NC.control(self.kit.dir)
        self.assertIn("the build's record: gone", v["reasons"])
        with self.kit.patched(), mock.patch.object(NR, "registered_files", lambda: None):
            v = NC.control(self.kit.dir)
        # the control's own check of env.txt's files and the manifest's (n_report's model_problems), each
        self.assertEqual(v["reasons"].count("Phase N's section gives a model file's path, sha256 and size other than "
                                            "once"), 2, v["reasons"])

    def test_the_drivers_records(self):
        def env(a, b):
            return lambda d: (d / "env.txt").write_text((d / "env.txt").read_text().replace(a, b))
        self.fails(env("pilot: load-n1 ", "pilot: load-i1 "), "env.txt does not record a Phase N load pilot")
        self.fails(env("Qwen3.6's file: ", "Qwen3.5's file: "), "env.txt does not record the three model files")
        self.fails(env("checked: 3 files", "checked: 2 files"), "env.txt does not record the three model files")
        self.fails(env("git: ", "got: "), "env.txt records no commit")
        self.fails(lambda d: (d / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE")
        self.fails(lambda d: (d / "STOPPED.txt").write_text("a hang\n"), "the pilot was stopped: a hang")
        for f in ("LOAD_STOPPED.json", "HANG.json", "DRIVER_GONE.json", "CRASH_GATE_FAILED"):
            self.fails(lambda d, f=f: (d / "n1" / f).write_text("{}"), f"({f})")
        self.fails(lambda d: (d / "n1" / "RUN_COMPLETE.json").unlink(), "the runner wrote neither")

        def man(**kw):
            def f(d):
                p = d / "n1" / "manifest.json"
                m = json.loads(p.read_text())
                m.update(kw)
                p.write_text(json.dumps(m))
            return f
        for kw, key in (({"n_build": False}, "n_build"), ({"d2t_log": "another line"}, "d2t_log"),
                        ({"model2_drop": []}, "model2_drop"), ({"model2_suffix": "-q"}, "model2_suffix"),
                        ({"max_tokens": 1024}, "max_tokens"), ({"load_pilot": False}, "load_pilot"),
                        ({"stream": False}, "stream"), ({"build_tree": "0" * 40}, "build_tree"),
                        ({"arm_arch": {}}, "arm_arch"), ({"kv": "f16"}, "kv")):
            self.fails(man(**kw), f"n1/manifest.json is not the registered pilot: ['{key}']")
        self.fails(man(alt_target2_files=[]), "n1/manifest.json: alt_target2_files hash to {}")
        self.fails(man(server_lib_sha256={}), "n1/manifest.json: the libraries beside the binary are not the record's")

    def test_require_reads_the_control_again(self):
        d = self.kit.copy()
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual(rc, 1)
        self.assertIn("has no n_control.json: run bench/n_control.py on it", out)
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        self.assertIn("Phase N load pilot, nload_20261217_000000: pass", out)
        self.assertEqual(json.loads((d / "n_control.json").read_text())["verdict"], "pass")
        with mock.patch.object(NC.G, "pilot_commit_problems", lambda a, b: [] if a == b else [f"{a} is not {b}"]):
            rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
            self.assertEqual((rc, out.split()[0]), (0, "pass"), out)
            rc, out = self.kit.main("--require", str(d), "--commit", "cd" * 20)
            self.assertEqual(rc, 1)
            self.assertIn("refused: " + "ab" * 20 + " is not " + "cd" * 20, out)
            self.kit.edit(d, Q36[1], lambda r: r["rows"][0].update(n_reasoning_chars=0))
            rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
            self.assertEqual(rc, 1)
            self.assertIn("n_control.json is not what the records give now", out)
            self.assertIn("the control fails: ", out)
            rc, out = self.kit.main(str(d))
            self.assertEqual(rc, 1)
            self.assertIn("- fails: ", out)
            rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
            self.assertEqual(rc, 1)
            self.assertNotIn("is not what the records give now", out)
            d2 = self.kit.copy()
            (d2 / "env.txt").write_text((d2 / "env.txt").read_text().replace(" 0 modified", " 2 modified"))
            self.kit.main(str(d2))
            rc, out = self.kit.main("--require", str(d2), "--commit", self.kit.sha)
            self.assertEqual(rc, 1)
            self.assertIn("the pilot ran with 2 modified tracked files", out)
        self.assertEqual(self.kit.main("--require", str(d))[0], 2)
        self.assertEqual(self.kit.main()[0], 2)


# -------------------------------------------------------------- the warm-up --
# the runner with a defect put in: a warm-up that was answered is recorded as not completed
NO_WARMUP = ("import sys\nsys.argv = ['@RUNNER@']\nsrc = open('@RUNNER@').read()\n"
             "old = 'inst[\"warmup\"] = {\"ok\": True}'\nassert src.count(old) == 1\n"
             "exec(compile(src.replace(old, 'inst[\"warmup\"] = {\"ok\": False}'), '@RUNNER@', 'exec'), "
             "{'__name__': '__main__', '__file__': '@RUNNER@'})\n")
WARM_UP = "Warm up with a few sentences about the weather."


def users(k) -> list[str]:
    """The user text of every request the fake servers received, in order."""
    f = k.state / "bodies.jsonl"
    out = []
    for x in f.read_text().splitlines() if f.exists() else []:
        b = json.loads(x)
        b = b.get("body", b)
        out.append(next(m["content"] for m in b["messages"] if m["role"] == "user"))
    return out


class TheWarmUp(unittest.TestCase):
    """With draft-mtp at the registered commit a request's output depends on whether its server has
    served a request (llama.cpp issue 34210): no measured request without a completed warm-up."""

    def test_the_rule(self):
        m = module()
        self.assertIsNone(m.n_warmup_problem({"instance": 1, "warmup": {"ok": True}}))
        for w in ({}, {"warmup": None}, {"warmup": {"ok": False, "error": "x"}}, {"warmup": {"ok": 1}},
                  {"warmup": {}}, {"warmup": True}):
            with self.subTest(w=w):
                self.assertIn("server instance 3 has completed no warm-up request",
                              m.n_warmup_problem({"instance": 3, **w}) or "")

    def test_every_measured_request_follows_its_servers_warm_up_in_every_arm(self):
        k = NKit(conf={"max_tokens": 64})
        tags = k.tags(2)
        p = k.run(BENCH_ARMS=",".join(ARMS), BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout[-800:] + p.stderr[-800:])
        self.assertEqual(users(k), [WARM_UP, k.user(tags[0]), k.user(tags[1])] * 6)
        for arm in ARMS:
            r = k.record(arm, 0)
            self.assertEqual([s["warmup"] for s in r["servers"]], [{"ok": True}], arm)
        self.assertFalse((k.out / "NO_WARMUP.json").exists())

    def test_a_server_without_a_completed_warm_up_is_sent_no_measured_request(self):
        for pilot in (False, True):
            for arm in ARMS:
                with self.subTest(arm=arm, pilot=pilot):
                    k = NKit(conf={"max_tokens": 64})
                    env = {"BENCH_LOAD_PILOT": "on", "BENCH_REQUEST_LIMITS": None} if pilot else \
                        {"BENCH_ONLY_TAGS": ",".join(k.tags(2))}
                    p = k.run(wrapper=NO_WARMUP, BENCH_ARMS=arm, **env)
                    self.assertEqual(p.returncode, 6, p.stdout[-800:] + p.stderr[-800:])
                    self.assertEqual(users(k), [WARM_UP])
                    stop = json.loads((k.out / "NO_WARMUP.json").read_text())
                    self.assertEqual((stop["arm"], stop["tag"], stop["instance"]), (arm, k.tags(1)[0], 1))
                    self.assertIn("has completed no warm-up request", stop["why"])
                    self.assertEqual(k.record(arm, 0)["rows"], [])
                    self.assertFalse((k.out / "RUN_COMPLETE.json").exists())

    def test_after_a_crash_the_new_server_is_warmed_up_before_the_request_is_sent_again(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                k = NKit(conf={"max_tokens": 64})
                t1, t2 = k.tags(2)
                k.set_conf(rules=[k.rule(t2, "crash")])
                p = k.run(BENCH_ARMS=arm, BENCH_ONLY_TAGS=f"{t1},{t2}")
                self.assertEqual(p.returncode, 0, p.stdout[-800:] + p.stderr[-800:])
                self.assertEqual(users(k), [WARM_UP, k.user(t1), k.user(t2), WARM_UP, k.user(t2)])
                r = k.record(arm, 0)
                self.assertEqual([(s["instance"], s["warmup"]) for s in r["servers"]],
                                 [(1, {"ok": True}), (2, {"ok": True})])
                self.assertEqual([(x["tag"], x["server_instance"]) for x in r["rows"]], [(t1, 1), (t2, 2)])


class TheCrashes(unittest.TestCase):
    """A crash with draft-mtp at depth 2 or 3 (llama.cpp issue 33673 reports an illegal memory access
    there on qwen4exp) is the run's crash as Phase M registers it: the kernel log's Xid lines kept,
    the class from them, the request sent again on a new server, in either model family."""

    def crash(self, arm: str, pilot: bool, **rule):
        k = NKit(conf={"max_tokens": 64})
        t1, t2 = k.tags(2)
        k.set_conf(rules=[k.rule(t2, "crash", **rule)])
        env = {"BENCH_LOAD_PILOT": "on", "BENCH_REQUEST_LIMITS": None} if pilot else {"BENCH_ONLY_TAGS": f"{t1},{t2}"}
        p = k.run(BENCH_ARMS=arm, **env)
        return k, p, t2

    def test_a_crash_in_a_run_keeps_its_xid_lines_and_class_in_every_arm(self):
        G = NR.G
        for arm in ARMS:
            for rule, codes in (({"xid": [31, 109]}, [31, 109]), ({"n4": True, "xid": [109]}, [109]),
                                ({"xid": []}, [])):
                with self.subTest(arm=arm, rule=rule):
                    k, p, t2 = self.crash(arm, False, **rule)
                    self.assertEqual(p.returncode, 0, p.stdout[-800:] + p.stderr[-800:])
                    r = k.record(arm, 0)
                    self.assertEqual(len(r["crashed"]), 1)
                    c = r["crashed"][0]
                    self.assertEqual((c["tag"], c["attempt"], c["server_instance"], c["kernel_log_read"]),
                                     (t2, 1, 1, True))
                    self.assertEqual(c["xid_codes"], codes)
                    self.assertEqual(len(c["xid_lines"]), len(codes))
                    for code, line in zip(codes, c["xid_lines"]):
                        self.assertIn(f"NVRM: Xid (PCI:0000:01:00): {code}, pid={c['server_pid']}", line)
                    self.assertEqual(c["class"], G.crash_class(codes, bool(rule.get("n4"))))
                    self.assertIn(c["class"], ("P", "D", "O"))
                    row = k.row(arm, t2)
                    self.assertEqual((row["attempt"], row["server_instance"]), (2, 2))
                    self.assertTrue((k.out / f"crash_gate_{arm}__rep0__s1.txt").exists())

    def test_a_crash_in_the_pilot_is_recorded_and_the_prompt_answered_again(self):
        for arm in MTP:
            with self.subTest(arm=arm):
                k, p, t2 = self.crash(arm, True, xid=[31])
                self.assertEqual(p.returncode, 0, p.stdout[-800:] + p.stderr[-800:])
                r = k.record(arm, 0)
                self.assertEqual([(c["tag"], c["attempt"], c["xid_codes"]) for c in r["crashed"]], [(t2, 1, [31])])
                self.assertEqual(sorted(x["tag"] for x in r["rows"]), sorted(k.tags(2)))
                self.assertEqual([s["warmup"] for s in r["servers"]], [{"ok": True}, {"ok": True}])


# ---------------------------------------------------------------- the loader --
class NRunKit:
    """A square the runner wrote against the fake build's server: the six arms in the registered
    square's order, six blocks, the first two prompts of each arm-run, as results/n1_x/sq1."""

    KIT_ONLY = ("threads", "pin_cpus", "port", "only_tags", "n_prompts")      # the kit's, not the registered run's

    def __init__(self):
        self.k = k = NKit(conf={"max_tokens": 64})
        self.tags = k.tags(2)
        self.proc = k.run(BENCH_ARMS=",".join(ARMS), BENCH_ONLY_TAGS=",".join(self.tags), BENCH_ORDER="williams",
                          BENCH_REPEATS=str(NP.BLOCKS), BENCH_SCHEDULE_SEED=str(NP.SEED),
                          BENCH_REQUEST_LIMITS="all:120", timeout=600)
        self.dir = k.t / "results" / "n1_20261217_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(k.out), str(self.dir / "sq1"))
        self.man = json.loads((self.dir / "sq1" / "manifest.json").read_text())
        recs = {a: self.record(a, 0) for a in ARMS}
        self.argv = {a: r["servers"][0]["argv"] for a, r in recs.items()}
        self.cpus = {s.get("cpus_allowed") for r in recs.values() for s in r["servers"]}
        self.reg = {"qwen4": (FILES["qwen4"]["path"], TM.sha_of(k.new1), k.new1.stat().st_size),
                    "qwen36": (FILES["qwen36"]["path"], TM.sha_of(k.q36), k.q36.stat().st_size),
                    "qwen4-second": (FILES["qwen4"]["path"].replace("00001-of", "00002-of"), TM.sha_of(k.new2),
                                     k.new2.stat().st_size)}

    def record(self, arm: str, b: int, d: Path | None = None, sub: str = "sq1") -> dict:
        return json.loads(((d or self.dir) / sub / f"{arm}__rep{b}.json").read_text())

    def copy(self) -> Path:
        d = TG.scratch() / "results" / self.dir.name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, b: int, fn) -> None:
        r = self.record(arm, b, d)
        fn(r)
        (d / "sq1" / f"{arm}__rep{b}.json").write_text(json.dumps(r))

    def edit_man(self, d: Path, **kw) -> None:
        f = d / "sq1" / "manifest.json"
        m = json.loads(f.read_text())
        m.update(kw)
        f.write_text(json.dumps(m))

    def patched(self):
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(NR, "registered_files", lambda: self.reg))
        s.enter_context(mock.patch.object(NR.H, "h_argv", lambda man, arm: self.argv.get(arm)))
        s.enter_context(mock.patch.object(NR.H, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(NR, "CLIENT_CPUS", self.man["client_cpus"]))
        s.enter_context(mock.patch.object(NR, "read_build", lambda: (self.k.nbuild, self.k.nrec_sha, None)))
        return s

    def load(self, d: Path | None = None) -> dict:
        with self.patched():
            return NR.load(d or self.dir)

    def retries(self, n: int, d: Path | None = None):
        with self.patched():
            return NR.retries(d or self.dir, n)


class TheLoader(unittest.TestCase):
    """analysis/n_report.py: which requests count, and which are sent again."""

    @classmethod
    def setUpClass(cls):
        cls.kit = NRunKit()

    def other_problems(self, data: dict) -> list[str]:
        """The run's problems that are not the kit's own five fields."""
        mine = tuple(f"sq1 manifest {x} is " for x in NRunKit.KIT_ONLY)
        return [x for x in data["problems"] if not x.startswith(mine)]

    def test_the_clean_square_counts_every_request_in_every_arm(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stdout[-800:] + self.kit.proc.stderr[-800:])
        d = self.kit.load()
        self.assertEqual(self.other_problems(d), [])
        self.assertEqual(len(d["problems"]), len(NRunKit.KIT_ONLY), d["problems"])
        self.assertEqual((d["material"], d["notes"]), ([], []))
        self.assertEqual(self.kit.man["schedule"], [list(r) for r in NP.schedule()])
        self.assertEqual(len(d["attempts"]), 6 * 6 * 2)
        self.assertTrue(all(a["ok"] for a in d["attempts"]), {a["why"] for a in d["attempts"]})
        tab = NR.table(d["attempts"])
        for arm in ARMS:
            for b in range(NP.BLOCKS):
                for t in self.kit.tags:
                    self.assertIn((arm, b, t), tab)
                    row = tab[(arm, b, t)]["row"]
                    self.assertIn("first_answer_ms", row["stream"])
                    self.assertIn("last_reasoning_ms", row["stream"])

    def test_the_retries_are_each_arm_runs_requests_without_a_counted_attempt(self):
        d = self.kit.load()
        rest = [t for t in d["order"] if t not in self.kit.tags]
        got = self.kit.retries(1)
        self.assertEqual(got, [(arm, b, rest) for b in range(NP.BLOCKS) for arm in ARMS])
        for arm in ARMS:
            f, arch = (str(self.kit.k.new1), "qwen4exp") if arm in Q36 else (str(self.kit.k.q36), "qwen35moe")
            edits = [("stream", lambda r: r["rows"][0]["stream"].update(problems=["chunk 9 carries no timings"])),
                     ("unanswered", lambda r: r["rows"][0]["stream"].update(answered=False)),
                     ("not streamed", lambda r: r["rows"][0].update(streamed=False)),
                     ("file", lambda r: r["servers"][0]["server_identity"].update(model_path=f)),
                     ("arch", lambda r: r["servers"][0]["server_identity"].update(arch=arch)),
                     ("commit", lambda r: r["servers"][0]["server_identity"].update(commit="abcdef012")),
                     ("argv", lambda r: r["servers"][0]["argv"].append("--flash-attn")),
                     ("warm-up failed", lambda r: r["servers"][0].update(warmup={"ok": False, "error": "x"})),
                     ("no warm-up", lambda r: r["servers"][0].pop("warmup"))]
            # the draft context: another file's in an MTP arm, any at all in a baseline
            edits.append(("draft", lambda r: r["servers"][0]["server_identity"].update(mtp_draft_model=f)))
            if D.is_mtp(arm):
                edits.append(("no draft", lambda r: r["servers"][0]["server_identity"].update(mtp_draft_model=None)))
            for name, fn in edits:
                with self.subTest(arm=arm, edit=name):
                    c = self.kit.copy()
                    self.kit.edit(c, arm, 3, fn)
                    got = dict(((a, b), t) for a, b, t in self.kit.retries(1, c))
                    first = self.kit.record(arm, 3)["rows"][0]["tag"]
                    lost = [first] if name in ("stream", "unanswered", "not streamed") else self.kit.tags
                    self.assertEqual(got[(arm, 3)], [t for t in d["order"] if t in lost or t in rest])
                    self.assertEqual(got[(arm, 2)], rest)
                    self.assertEqual(len(got), 36)

    def test_each_mtp_arms_rows_keep_the_logs_step_counts_and_a_row_without_them_is_noted(self):
        for arm in ARMS:
            rows = [x for b in range(NP.BLOCKS) for x in self.kit.record(arm, b)["rows"]]
            with self.subTest(arm=arm):
                self.assertEqual(len(rows), 12)
                if not D.is_mtp(arm):
                    self.assertEqual(NR.step_counts_missing(rows[0], arm), [])
                    continue
                for c in NR.STEP_COUNTS:
                    self.assertTrue(all(isinstance(x.get(c), int) for x in rows), (arm, c))
                self.assertTrue(all(x["log_draft_calls"] > 0 and x["log_drafted"] > 0 for x in rows))
                self.assertEqual(NR.step_counts_missing(dict(rows[0], log_accept_calls=None), arm), ["log_accept_calls"])
                self.assertEqual(NR.step_counts_missing(dict(rows[0], log_drafted=True), arm), ["log_drafted"])
                c = self.kit.copy()
                tag = self.kit.record(arm, 4)["rows"][1]["tag"]
                self.kit.edit(c, arm, 4, lambda r: r["rows"][1].pop("log_gen_drafts"))
                self.assertEqual(self.kit.load(c)["notes"],
                                 [f"sq1 {arm} rep4 {tag}: a counted request without the log's step counts "
                                  f"['log_gen_drafts']"])

    def test_a_round_that_ran_is_not_listed_again(self):
        c = self.kit.copy()
        (c / f"retry_{ARMS[4]}_rep2").mkdir()
        got = [(a, b) for a, b, _ in self.kit.retries(1, c)]
        self.assertEqual(len(got), 35)
        self.assertNotIn((ARMS[4], 2), got)
        self.assertEqual(len(self.kit.retries(2, c)), 36)
        buf = io.StringIO()
        with self.kit.patched(), contextlib.redirect_stdout(buf):
            self.assertEqual(NR.main(["--retries", "1", str(self.kit.dir)]), 0)
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), 36)
        self.assertRegex(lines[0], rf"^{re.escape(ARMS[0])} 0 [a-z0-9_]+(,[a-z0-9_]+){{97}}$")
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            for argv in (["--retries", "3", str(self.kit.dir)], ["--retries", "0", str(self.kit.dir)], []):
                try:
                    rc = NR.main(argv)
                except (Exception, SystemExit) as e:  # noqa: BLE001 - a crash or a stop is not the usage refusal
                    self.fail(f"{argv}: {type(e).__name__}: {e}")
                self.assertEqual(rc, 2, argv)

    def test_one_reason_across_the_square_is_the_runs_and_stops_the_retries(self):
        c = self.kit.copy()
        for arm in ARMS:
            for b in range(NP.BLOCKS):
                self.kit.edit(c, arm, b, lambda r: [x["stream"].update(problems=["chunk 9 carries no timings"])
                                                    for x in r["rows"]])
        with self.assertRaises(SystemExit) as e:
            self.kit.retries(1, c)
        self.assertIn("it is the run's, and retries would repeat it", str(e.exception))

    def test_a_manifest_that_is_not_the_registered_run(self):
        for kw, why in (({"n_build": False}, "sq1 manifest n_build is False"),
                        ({"model2_suffix": "-q"}, "sq1 manifest model2_suffix is '-q'"),
                        ({"model2_drop": []}, "sq1 manifest model2_drop is []"),
                        ({"d2t_log": "x"}, "sq1 manifest d2t_log is 'x'"),
                        ({"max_tokens": 1024}, "sq1 manifest max_tokens is 1024, the registration 2048"),
                        ({"schedule_seed": 1}, "sq1 manifest schedule_seed is 1"),
                        ({"schedule": [list(r) for r in NP.schedule()][::-1]}, "sq1 manifest schedule is "),
                        ({"stream": False}, "sq1 manifest stream is False"),
                        ({"kv": "f16"}, "sq1 manifest kv is 'f16'"),
                        ({"arm_arch": {}}, "sq1 manifest arm_arch is {}"),
                        ({"bin_suffix": "-pr33778"}, "sq1 manifest bin_suffix is '-pr33778'"),
                        ({"server_bin": {NB.BUILD: "/x", "stock": "/y"}}, "not the one binary of u4897f07"),
                        ({"crash_gate": ["bash", "bench/gpu_state.sh", "--expect"]}, "sq1 crash gate is ")):
            with self.subTest(kw=kw):
                c = self.kit.copy()
                self.kit.edit_man(c, **kw)
                got = self.other_problems(self.kit.load(c))
                self.assertTrue(any(why in x for x in got), (why, got))
        for kw, why in (({"prompt_file_sha256": "0" * 64}, "sq1 ran the prompt file of sha256"),
                        ({"build_record": {"path": NB.RECORD_REL, "sha256": "0" * 64}}, "sq1 read the build's record"),
                        ({"build_tree": "0" * 40}, "sq1 names the build's tree"),
                        ({"server_sha256": {NB.BUILD: "0" * 64}}, "sq1 hashed llama-server as"),
                        ({"server_lib_sha256": {}}, "sq1 hashed other libraries than the record's"),
                        ({"build_expect": {}}, "sq1 held its servers to another build than the record's"),
                        ({"alt_target2_files": []}, "sq1 alt_target2_files hash to {}"),
                        ({"alt_target2": "/r/models/other/x.gguf"}, "sq1 alt_target2 is '/r/models/other/x.gguf'"),
                        ({"alt_target_files": []}, "sq1 alt_target_files hash to {}"),
                        ({"target": "/r/models/UD-IQ4_XS/" + Q4_NAME}, "sq1 target is ")):
            with self.subTest(kw=kw):
                c = self.kit.copy()
                self.kit.edit_man(c, **kw)
                got = self.kit.load(c)["material"]
                self.assertTrue(any(why in x for x in got), (why, got))

    def test_a_server_that_names_another_file_is_material_answered_or_not(self):
        for arm in ARMS:
            f = str(self.kit.k.new1 if arm in Q36 else self.kit.k.q36)
            with self.subTest(arm=arm):
                c = self.kit.copy()
                self.kit.edit(c, arm, 1, lambda r: r["servers"][0]["server_identity"].update(model_path=f))
                got = self.kit.load(c)["material"]
                self.assertEqual(got, [f"sq1 {arm} rep1 instance 1: its server log names the model {f!r}, not its arm's "
                                       f"file"])

    def test_a_missing_square_is_refused(self):
        try:
            NR.load(self.kit.k.t / "nothing")
            self.fail("a run without a square was read")
        except SystemExit as e:
            self.assertIn("sq1/manifest.json is missing or not JSON", str(e))
        except Exception as e:  # noqa: BLE001 - a crash is not the refusal
            self.fail(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------- the driver --
N_CASES = '''  bench/n_control.py) echo "n_control $*" >> "@STATE@/ncontrol.log"
    [ -e "@STATE@/ncontrol_fail" ] && { echo "the pilot stopped"; exit 1; }; echo "control passes"; exit 0 ;;
  analysis/n_report.py) echo "n_report $*" >> "@STATE@/nreport.log"; cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
'''
N_PY_STUB = TI.I_PY_STUB.replace("  analysis/d_report.py)", N_CASES + "  analysis/d_report.py)", 1)
assert N_PY_STUB != TI.I_PY_STUB
# git as the driver runs it: a fake clone cannot have the registered commit as its HEAD, so the
# build's clone's HEAD and tree are the kit's files; every other call is git's own
N_GIT_STUB = '''#!/bin/bash
echo "${GIT_OPTIONAL_LOCKS:-unset} ${GIT_NO_LAZY_FETCH:-unset} $*" >> "@STATE@/git.log"
if [ "$1" = -C ] && [ "$2" = "@CLONE@" ] && [ "$3" = rev-parse ]; then
  case "$4" in HEAD) cat "@STATE@/n_head" || exit 128; exit 0 ;; "HEAD^{tree}") cat "@STATE@/n_tree" || exit 128; exit 0 ;; esac
fi
exec /usr/bin/git "$@"
'''
VERSION = '#!/bin/bash\necho "version: 1.1.1-dev (build 13296, commit {c}) built with GNU 14.2.0"\n'


class NDKit(TI.IDKit):
    """tests.test_phase_i.IDKit with Phase N's: the fake build in a clone of its own with its record
    committed and named by a dated addendum in Phase N's section, Qwen3.6's file sparse at its
    registered size, the plan's modules, the stubs of the control and the report, and a pilot."""

    def __init__(self, addendum: bool = True):
        super().__init__()
        repo = self.repo
        for d in ("analysis", "bench"):
            for f in (ROOT / d).glob("*.py"):
                if not (repo / d / f.name).exists():
                    shutil.copy(f, repo / d / f.name)
        shutil.copy(ROOT / "analysis" / "n_predictions_output.md", repo / "analysis" / "n_predictions_output.md")
        shutil.copytree(ROOT / "docs" / "weights", repo / "docs" / "weights", dirs_exist_ok=True)
        self.q36 = repo / FILES["qwen36"]["path"]
        self.q36.parent.mkdir(parents=True)
        with open(self.q36, "wb") as fh:
            fh.truncate(FILES["qwen36"]["bytes"])
        self.nclone = self.t / "up" / "llama.cpp"
        self.nclone.mkdir(parents=True)
        g = ["git", "-C", str(self.nclone), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run([*g, "init", "-q"], check=True)
        (self.nclone / ".gitignore").write_text("build/\n")
        subprocess.run([*g, "add", "-A"], check=True)
        subprocess.run([*g, "commit", "-qm", "upstream"], check=True)
        self.nbin = self.nclone / "build" / "bin"
        TH.make_bin(self.nbin, NB.BUILD, VERSION.format(c=NP.BUILD_COMMIT[:9]))
        (self.state / "n_head").write_text(NP.BUILD_COMMIT + "\n")
        (self.state / "n_tree").write_text(REAL_TREE + "\n")
        (self.bin / "python3").write_text(N_PY_STUB.replace("@STATE@", str(self.state)))
        (self.bin / "git").write_text(N_GIT_STUB.replace("@STATE@", str(self.state)).replace("@CLONE@", str(self.nclone)))
        (repo / "results" / "pilot" / "nload_20000101_000000").mkdir(parents=True)
        fr = self.t / "fake_runner.sh"
        old = "  rc4) exit 4 ;;\n"
        assert fr.read_text().count(old) == 1
        fr.write_text(fr.read_text().replace(old, old + '''  nowarm) echo '{"why": "instance 1"}' > "$BENCH_OUT/NO_WARMUP.json"; exit 6 ;;
  rc6) exit 6 ;;
  nowarmfile) echo '{"why": "instance 1"}' > "$BENCH_OUT/NO_WARMUP.json"; echo '{}' > "$BENCH_OUT/RUN_COMPLETE.json" ;;
'''))
        self.write_record(addendum=addendum)

    def write_record(self, addendum: bool = True, tree: str = REAL_TREE, **kw) -> None:
        raw = record_text(self.nclone, tree=tree, **kw).encode()
        (self.repo / NB.RECORD_REL).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / NB.RECORD_REL).write_bytes(raw)
        self.nrec_sha = hashlib.sha256(raw).hexdigest()
        reg = (self.repo / "PREREGISTRATION.md").read_text()
        reg = re.sub(r"\n### 2026-12-15: the build\n.*?\n(?=\n## |\Z)", "", reg, flags=re.S)
        (self.repo / "PREREGISTRATION.md").write_text(with_addendum(reg, self.nrec_sha, tree) if addendum
                                                      else without_build_addendum(reg))
        self.commit("phase n")


class TheDriverZeroesTheOffsetsForN1(TG.TheDriverZeroesTheOffsets):
    """tests.test_phase_g's cases of the zeroing that name no run's own settings, for n1 and load-n1
    (each of theirs for g1 is replaced below by n1's)."""

    RUN, PILOT, PILOT_DIR = "n1", "load-n1", "n1"

    def kit(self) -> NDKit:
        return NDKit()

    test_g1_is_zeroed_its_gate_is_the_zeroed_check_and_the_offsets_are_restored = None
    test_a_retry_line_that_is_not_arm_block_tags_of_this_run_stops_the_run = None
    test_a_pilots_hang_reaches_stopped_txt_and_the_console_without_its_times = None
    test_no_other_run_assigns_the_offsets = None

    def test_n1_is_zeroed_runs_the_six_arms_on_one_build_and_the_offsets_are_restored(self):
        k = NDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        t1, t2 = [json.loads(x)["tag"] for x in (k.repo / "bench" / "prompts" / "h_prompts.jsonl")
                  .read_text().splitlines()[:2]]
        p, out = self.drive(k, retries={"1": f"{Q36[2]} 5 {t1},{t2}\n", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("n1_"))
        self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
        self.restored(k, p, out)
        server = str(k.nbin / "llama-server")
        for d in ("sq1", f"retry_{Q36[2]}_rep5"):
            e = k.runner_env(d)
            for kv in ("BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2105,9501", "BENCH_PROMPTS=h100",
                       "BENCH_CTX=16384", "BENCH_RESUME=on", "BENCH_REQUEST_LIMITS=all:120",
                       f"BENCH_PROMPT_FILE_SHA={k.file_sha}", f"BENCH_BUILD_RECORD_SHA={k.nrec_sha}",
                       f"BENCH_ALT_SERVER_BIN={server}", f"LLAMA_SERVER_BIN={server}", f"BENCH_BIN_SUFFIX={NB.SUFFIX}",
                       "BENCH_MAX_TOKENS=2048", "BENCH_STREAM=on", f"BENCH_ALT_MODEL={k.new}", f"MODEL_TARGET={k.new}",
                       f"BENCH_MODEL_SUFFIX={NP.SUFFIX4}", "BENCH_N_BUILD=on", f"BENCH_ALT_MODEL2={k.q36}",
                       f"BENCH_MODEL2_SUFFIX={NP.SUFFIX36}", f"BENCH_MODEL2_DROP={' '.join(NP.Q4_FLAG)}",
                       "BENCH_MODEL_ARCH=qwen4exp", "BENCH_MODEL2_ARCH=qwen35moe", f"BENCH_D2T_LOG={NP.D2T_LOG}",
                       "BENCH_LOGPROBS=off", "BENCH_CACHE_PROMPT=off"):
                key, _, v = kv.partition("=")
                self.assertEqual(e.get(key), v, (d, key))
        sq = k.runner_env("sq1")
        self.assertEqual((sq["BENCH_ARMS"], sq["BENCH_REPEATS"], sq["BENCH_ORDER"], sq["BENCH_SCHEDULE_SEED"]),
                         (",".join(ARMS), "6", "williams", str(NP.SEED)))
        rt = k.runner_env(f"retry_{Q36[2]}_rep5")
        self.assertEqual(tuple(rt.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_ONLY_TAGS",
                                                   "BENCH_BLOCK")), (Q36[2], "1", "cyclic", f"{t1},{t2}", "5"))
        self.assertEqual((k.state / "nreport.log").read_text().split("\n")[:2],
                         [f"n_report analysis/n_report.py --retries 1 {out}",
                          f"n_report analysis/n_report.py --retries 2 {out}"])
        for other in ("hreport.log", "greport.log", "hcontrol.log", "gcontrol.log", "mreport.log", "mcontrol.log",
                      "ireport.log", "icontrol.log"):
            self.assertFalse((k.state / other).exists(), other)
        q4, q36 = FILES["qwen4"], FILES["qwen36"]
        second = [x for x in PLAN.files() if x[0] == "qwen4-second"][0]
        self.assertEqual((k.state / "mmodels.log").read_text().split(),
                         ["m_models", "bench/m_models.py", "--file", str(k.new), q4["sha256"], str(q4["bytes"]),
                          "--file", str(k.new.parent / TM.OLD2_NAME), second[2], str(second[3]),
                          "--file", str(k.q36), q36["sha256"], str(q36["bytes"])])
        self.assertIn(f"--require {k.repo}/results/pilot/nload_20000101_000000 --commit ",
                      (k.state / "ncontrol.log").read_text())
        envtxt = (out / "env.txt").read_text()
        self.assertIn(f"build's clone: {k.nclone}  HEAD {NP.BUILD_COMMIT}  tree {REAL_TREE}  status: clean", envtxt)
        self.assertIn(f"build's record: {NB.RECORD_REL} sha256 {k.nrec_sha}; {len(TH.NAMES)} files of 1 build, 0 differences", envtxt)
        self.assertIn("llama-server (the stock build, which no arm of Phase N runs): version: 1 ", envtxt)
        self.assertNotRegex(envtxt, r"(?m)^llama-server: ")
        self.assertIn(f"llama-server (Phase N's build, {server}): version: 1.1.1-dev (build 13296, commit "
                      f"{NP.BUILD_COMMIT[:9]})", envtxt)
        self.assertIn("positive control: control passes", envtxt)
        self.assertIn(f"run: n1  seed: {NP.SEED}", envtxt)
        self.assertIn(f"new model file: {q4['path']} sha256 {q4['sha256']} ({q4['bytes']} bytes)\n", envtxt)
        self.assertIn(f"Qwen3.6's file: {q36['path']} sha256 {q36['sha256']} ({q36['bytes']} bytes)\n", envtxt)
        self.assertIn(f"its second file: {second[1]} sha256 {second[2]} ({second[3]} bytes)\n", envtxt)
        self.assertIn("6 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertEqual((out / "n_blocks.txt").read_text().splitlines(),
                         [f"{i} {','.join(r)}" for i, r in enumerate(NP.schedule(), 1)])
        # the build's clone is read with git's two variables set
        log = [x for x in (k.state / "git.log").read_text().splitlines() if f"-C {k.nclone}" in x]
        self.assertEqual(len(log), 3, log)
        self.assertTrue(all(x.startswith("0 1 ") for x in log), log)

    def test_the_load_pilot_runs_each_arm_once_and_its_record_has_no_clock_time(self):
        k = NDKit()
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-n1")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue(out.name.startswith("nload_"))
        self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
        self.restored(k, p, out)
        e = k.runner_env("n1")
        for kv in (f"BENCH_ARMS={','.join(ARMS)}", "BENCH_REPEATS=1", "BENCH_ORDER=cyclic", "BENCH_LOAD_PILOT=on",
                   "BENCH_PROMPTS=h100", "BENCH_RESUME=on", f"BENCH_BIN_SUFFIX={NB.SUFFIX}", "BENCH_MAX_TOKENS=2048",
                   "BENCH_STREAM=on", f"BENCH_ALT_MODEL={k.new}", "BENCH_N_BUILD=on", f"BENCH_ALT_MODEL2={k.q36}",
                   f"BENCH_MODEL_SUFFIX={NP.SUFFIX4}", "BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2120,9751"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        self.assertFalse((out / "telemetry.csv").exists())
        self.assertFalse((k.state / "ncontrol.log").exists())
        envtxt = (out / "env.txt").read_text()
        self.assertRegex(envtxt, r"(?m)^pilot: load-n1 ")
        self.assertIn("model check: checked: ", envtxt)
        self.assertIn("6 arms, 0 differences", (out / "argv_check.txt").read_text())
        rec = (out / "offsets.txt").read_text()
        self.assertIn("read back '0 0'", rec)
        self.assertNotRegex(rec, r"\d\d:\d\d:\d\d")

    def test_a_retry_line_that_is_not_arm_block_tags_of_n1_stops_the_run(self):
        k0 = NDKit()
        t1 = json.loads((k0.repo / "bench" / "prompts" / "h_prompts.jsonl").read_text().splitlines()[0])["tag"]
        for line in (f"spec-mtpe-n2 2 {t1}", f"baseline{NB.SUFFIX} 2 {t1}", f"{TI.N2} 2 {t1}", f"{Q4[1]} x {t1}",
                     f"{Q4[1]} 2 {t1};touch_x", f"{Q36[1]} 2 g_b1_1024", f"{Q36[1]} 2"):
            k = NDKit()
            p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
            why = f"retries_1.txt holds a line that is not ARM BLOCK TAGS of this n1 run: '{line}"
            self.assertEqual(p.returncode, 2, (line, p.stderr))
            self.assertIn(why, (out / "STOPPED.txt").read_text(), line)
            self.assertNotIn("retry", k.runs_log(), line)
            self.restored(k, p, out)
        p, out = self.drive(k0, retries={"1": f"{Q36[0]} 3 {t1}\n", "2": f"{Q4[2]} 0 {t1}\n"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(f"retry_{Q36[0]}_rep3 complete", k0.runs_log())
        self.assertIn(f"retry2_{Q4[2]}_rep0 complete", k0.runs_log())


class TheDriverRunsN1(unittest.TestCase):
    """bench/run_d.sh D_RUN=n1 and D_PILOT=load-n1: what it refuses, for the run and for the pilot."""

    limit = 240
    RUN = "n1"
    drive = TG.TheDriverZeroesTheOffsets.drive
    BOTH = ({}, {"D_RUN": None, "D_PILOT": "load-n1"})

    def refused(self, k, p, out, text):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(text, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        self.assertEqual(k.runs_log(), "")

    def each(self, setup, why, kit=None):
        for env in self.BOTH:
            with self.subTest(why=why, env=env):
                k = (kit or NDKit)()
                setup(k)
                p, out = self.drive(k, **env)
                self.refused(k, p, out, why)

    def test_the_mode_names(self):
        k = NDKit()
        p, out = self.drive(k, D_PILOT="load-n1")
        self.refused(k, p, out, "D_PILOT=load-n1 is a pilot of its own; unset D_RUN")
        p, out = self.drive(k, D_RUN="n2")
        self.refused(k, p, out, "D_RUN=n2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1, j1, k1, n1 or p1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-n2")
        self.refused(k, p, out, "D_PILOT=load-n2 is not 0, load, load-e1 or load-f1, nor load-g1, load-h1, load-i1, "
                                "load-m1, load-j1, load-k1, load-n1 or load-p1")
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn(f"  n1) SEED={NP.SEED}\n      ARMS={','.join(ARMS)}\n      REPEATS={NP.BLOCKS} ;;", src)

    def test_the_seed_the_arms_and_the_blocks_are_n_predictions(self):
        for old, new in ((f"n1) SEED={NP.SEED}", "n1) SEED=20261226"),
                         (f"ARMS={','.join(ARMS)}\n      REPEATS=6", f"ARMS={','.join(ARMS[::-1])}\n      REPEATS=6"),
                         (f"ARMS={','.join(ARMS)}\n      REPEATS=6", f"ARMS={','.join(ARMS)}\n      REPEATS=5")):
            def setup(k):
                f = k.repo / "bench" / "run_d.sh"
                src = f.read_text()
                self.assertEqual(src.count(old), 1)
                f.write_text(src.replace(old, new))
                k.commit("another plan")
            with self.subTest(new=new):
                k = NDKit()
                setup(k)
                p, out = self.drive(k)
                self.refused(k, p, out, "n1's seed, arms and blocks here are not analysis/n_predictions.py's")

    def test_without_the_dated_addendum_nothing_runs(self):
        self.each(lambda k: None, "Phase N's dated addendum with the build's record's sha256 and tree is needed",
                  kit=lambda: NDKit(addendum=False))

    def test_the_record_must_be_the_registered_one(self):
        def other(k):
            f = k.repo / NB.RECORD_REL
            f.write_text(f.read_text() + "\n")
            k.commit("another record")
        self.each(other, "bench/n_builds.py: ")

    def test_the_build_must_be_its_records(self):
        def version(k):
            (k.nbin / "llama-server").write_text(VERSION.format(c="abcdef012"))
            k.write_record()

        def lib(k):
            (k.nbin / "libllama.so.1.1.1").write_text("another library\n")

        def dirty(k):
            (k.nclone / "new.cpp").write_text("// not the commit's\n")
        for setup, why in (
                (lambda k: (k.state / "n_head").write_text("ab" * 20 + "\n"),
                 f"the build's clone's HEAD is {'ab' * 20}, not the record's {NP.BUILD_COMMIT}"),
                (lambda k: (k.state / "n_tree").write_text("cd" * 20 + "\n"),
                 f"the build's clone's tree is {'cd' * 20}, not the registered {REAL_TREE}"),
                (dirty, "the build's clone has modified or untracked files: ?? new.cpp"),
                (lambda k: (k.state / "n_head").unlink(), "git rev-parse in the build's clone"),
                (lambda k: (k.state / "n_tree").unlink(), "git rev-parse in the build's clone"),
                (lambda k: shutil.rmtree(k.nclone / ".git"), "git status in the build's clone"),
                (version, f"Phase N's llama-server is not commit {NP.BUILD_COMMIT[:9]}: version: 1.1.1-dev (build 13296, "
                          f"commit abcdef012)"),
                (lib, "a file of Phase N's build is not its record's: ")):
            self.each(setup, why)
        # a record whose tree is not the addendum's is refused when it is read
        k = NDKit()
        reg = (k.repo / "PREREGISTRATION.md").read_text()
        (k.repo / "PREREGISTRATION.md").write_text(reg.replace(f"the build's tree is `{REAL_TREE}`",
                                                               f"the build's tree is `{'ef' * 20}`"))
        k.commit("another tree")
        p, out = self.drive(k)
        self.refused(k, p, out, "bench/n_builds.py: ")

    def test_the_three_files_are_checked_before_anything(self):
        def unlink_check(k):
            Path(f"{k.new}.sha256ok").unlink()
        self.each(lambda k: (k.state / "mmodels_fail").write_text(""),
                  "the model files are not the registered ones: REFUSED: x has sha256 y, not the registered z")
        self.each(unlink_check, f"has no check file from bench/fetch_mtp1207.py matching the registered "
                                f"{FILES['qwen4']['sha256']}")

    def test_each_file_is_given_once_in_the_section_and_is_the_recorded_one(self):
        q36 = FILES["qwen36"]
        line = f"`{q36['path']}`, sha256 `{q36['sha256']}`, {q36['bytes']:,} bytes"

        def twice(k):
            reg = (k.repo / "PREREGISTRATION.md").read_text()
            self.assertEqual(PLAN.section(reg).count(line), 1)
            m = re.search(r"^### 2026-12-15: the build$", reg, re.M)
            (k.repo / "PREREGISTRATION.md").write_text(reg[:m.end()] + f"\n\nAgain: {line}.\n" + reg[m.end():])
            k.commit("twice")

        def other(k):
            f = k.repo / NP.FILES
            f.write_text(f.read_text().replace(q36["sha256"], "0" * 64))
            k.commit("another file recorded")
        self.each(twice, "2 times, not once")
        self.each(other, f"not {NP.FILES}'s")

    def test_the_argv_and_the_blocks_are_checked(self):
        def argv(k):
            reg = (k.repo / "PREREGISTRATION.md").read_text()
            old = "and at depth 3 the same with `--spec-draft-n-max 3`"
            self.assertEqual(re.sub(r"\s+", " ", PLAN.section(reg)).count(old), 1)
            new = re.sub(r"and\s+at\s+depth\s+3\s+the\s+same\s+with\s+`--spec-draft-n-max\s+3`",
                         "and at depth 3 the same with `--spec-draft-n-max 4`", reg, count=1)
            self.assertNotEqual(new, reg)
            (k.repo / "PREREGISTRATION.md").write_text(new)
            k.commit("another argv")

        def table(k):
            f = k.repo / "analysis" / "n_predictions_output.md"
            rows = [x for x in f.read_text().splitlines() if re.match(r"^\| 1 \| ", x)]
            self.assertEqual(len(rows), 1)
            f.write_text(f.read_text().replace(rows[0], rows[0].replace(ARMS[0], "@").replace(ARMS[1], ARMS[0])
                                               .replace("@", ARMS[1])))
            k.commit("another table")
        self.each(argv, "an arm's server argv is not the one Phase N registers: refused: Phase N's section states its "
                        "servers' argv 0 times, not once")
        self.each(table, "is not n_predictions_output.md's table of blocks")

    def test_n1_needs_a_passing_control_of_this_clean_commit(self):
        k = NDKit()
        (k.state / "ncontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the load pilot's control does not let Phase N run: the pilot stopped")
        k = NDKit()
        (k.repo / "results" / "pilot" / "nload_20000101_000000").rmdir()
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase N load pilot")
        k = NDKit()
        f = k.repo / "bench" / "g_sources.json"
        f.write_text(f.read_text() + " ")
        p, out = self.drive(k)
        self.refused(k, p, out, "tracked files are modified")
        # the pilot N_PILOT names, else the newest; never Phase I's
        k = NDKit()
        (k.repo / "results" / "pilot" / "nload_20000102_000000").mkdir()
        (k.repo / "results" / "pilot" / "iload_20000103_000000").mkdir()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("nload_20000102_000000", (k.state / "ncontrol.log").read_text())
        k = NDKit()
        (k.repo / "results" / "pilot" / "nload_20000102_000000").mkdir()
        p, out = self.drive(k, N_PILOT=str(k.repo / "results" / "pilot" / "nload_20000101_000000"))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("nload_20000101_000000", (k.state / "ncontrol.log").read_text())
        self.assertNotIn("nload_20000102_000000", (k.state / "ncontrol.log").read_text())
        # the pilot itself needs no control
        k = NDKit()
        (k.state / "ncontrol_fail").write_text("")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-n1")
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_a_missing_warm_up_stops_the_run_and_the_pilot(self):
        for env, sub in (({}, "sq1"), ({"D_RUN": None, "D_PILOT": "load-n1"}, "n1")):
            for mode in ("nowarm", "rc6", "nowarmfile"):
                with self.subTest(env=env, mode=mode):
                    k = NDKit()
                    p, out = self.drive(k, modes={sub: mode}, **env)
                    self.assertEqual(p.returncode, 2, p.stderr)
                    stopped = (out / "STOPPED.txt").read_text()
                    # exit 6 alone is also the runner's when its driver is gone: NO_WARMUP.json decides
                    self.assertEqual(f"no warm-up: {sub}: a measured request was about to reach a server that had "
                                     f"completed no warm-up" in stopped, mode != "rc6", stopped)
                    if mode == "rc6":
                        self.assertIn(f"{sub} wrote neither RUN_COMPLETE.json nor RUN_FAILED.json (exit 6)", stopped)
                    self.assertFalse((out / "RUN_COMPLETE").exists())
                    self.assertEqual(k.offsets(), "100 800")

    def test_the_hang_is_n_predictions(self):
        def other(k):
            f = k.repo / "analysis" / "n_predictions.py"
            src = f.read_text()
            self.assertEqual(len(re.findall(r"^HANG_S = 120\b", src, re.M)), 1)
            f.write_text(re.sub(r"^HANG_S = 120\b", "HANG_S = 121", src, flags=re.M))
            k.commit("another hang")
        self.each(other, "Phase N's section gives the hang as 120 s, analysis/n_predictions.py as 121")

    def test_every_variable_the_runner_needs_passes_the_drivers_list(self):
        # the driver starts the runner with a list of what may pass: Phase N's names carry a digit
        k = NDKit()
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-n1")
        self.assertEqual(p.returncode, 0, p.stderr)
        e = k.runner_env("n1")
        for key in ("BENCH_ALT_MODEL2", "BENCH_MODEL2_SUFFIX", "BENCH_MODEL2_DROP", "BENCH_MODEL2_ARCH",
                    "BENCH_MODEL_ARCH", "BENCH_D2T_LOG", "BENCH_N_BUILD"):
            self.assertIn(key, e)
        self.assertNotIn("GLIBC_TUNABLES", e)


if __name__ == "__main__":
    unittest.main()
