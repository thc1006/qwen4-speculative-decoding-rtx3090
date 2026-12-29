"""Every committed report is its script's output, from this tree and from a copy of it at another path.

analysis/disclosures.py's REPORTS lists each committed report with the command that writes it, the
docs/reproduce.md prints the same list, and this module runs each command, in a test of its own,
and compares its output with the committed file byte for byte. Two differences are expected and taken
out, each only where its cause holds:

- a run whose runner (its manifest's runner_sha256) is not bench/retest_runner.py in this tree gets one
  note saying so, which the report committed when the two were the same does not have;
- Phases G and J read the prompt files bench/g_prompts.py builds into bench/g_build, which git does not
  track; without them their reports say, one note line for each, that they could not compare them, and
  those lines are taken out.

analysis/g_more.py also tokenizes the prompts: it needs bench/g_build, the model's first GGUF file, the
llama.cpp clone's gguf-py and numpy and jinja2; without them its test is skipped, with the reason.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "tests"))
import disclosures as DS  # noqa: E402
import layout as LY  # noqa: E402

ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
RUNNER_NOTE = b"- the runner that ran is not byte-identical to bench/retest_runner.py in this tree\n"
G_BUILD_NOTE = re.compile(rb"^- bench/g_build/\S+ is not in this tree: the prompt files were not compared with the "
                          rb"manifest's sha256\n", re.M)


def g_more_missing() -> str | None:
    """Why analysis/g_more.py cannot read the prompts here, or None."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("g_prompts_for_test", ROOT / "bench" / "g_prompts.py")
    gp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gp)
    need = {"bench/g_build/prompts_114688": (ROOT / "bench" / "g_build" / "prompts_114688").exists(),
            str(gp.default_gguf()): gp.default_gguf().exists(),
            "gguf-py in the llama.cpp clone": (gp.default_llama_cpp() / "gguf-py").exists(),
            "numpy": importlib.util.find_spec("numpy") is not None,
            "jinja2": importlib.util.find_spec("jinja2") is not None}
    gone = [k for k, ok in need.items() if not ok]
    return f"analysis/g_more.py needs {', '.join(gone)}" if gone else None


def run_of(cmd: str) -> Path | None:
    m = re.search(r"\bresults/([a-z0-9]+_\d{8}_\d{6})\b", cmd)
    return ROOT / "results" / m.group(1) if m else None


def runner_differs(run: Path | None) -> bool:
    if run is None:
        return False
    man = run / "sq1" / "manifest.json"
    if not man.exists():
        man = run / "b01" / "manifest.json"
    if not man.exists():
        return False
    ran = json.loads(man.read_text(encoding="utf-8")).get("runner_sha256")
    return ran != hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()


def as_committed(out: bytes, committed: bytes, run: Path | None) -> bytes:
    """`out` with the runner note taken out when the run's runner is not this tree's and the committed
    report, written when it was, has none; and the notes on prompt files this tree has not built, when
    bench/g_build is missing and the committed report, written where it was built, has none."""
    if not (ROOT / "bench" / "g_build").exists() and not G_BUILD_NOTE.search(committed):
        out = G_BUILD_NOTE.sub(b"", out)
        if out.endswith(b"\n## Notes\n\n"):
            out = out[:-len(b"\n## Notes\n\n")]
    # a script that does not read the run's manifest gives no note at all
    if RUNNER_NOTE in out and RUNNER_NOTE not in committed and runner_differs(run):
        assert out.count(RUNNER_NOTE) == 1, "the report notes the runner in this tree more than once"
        alone = b"\n## Notes\n\n" + RUNNER_NOTE
        return out[:-len(alone)] if out.endswith(alone) else out.replace(RUNNER_NOTE, b"", 1)
    return out


def regenerate(rep: str, cmd: str, root: Path) -> bytes:
    p = subprocess.run([sys.executable, "-B", *cmd.split()], cwd=root, capture_output=True, timeout=900, env=ENV)
    assert p.returncode in (0, 1), p.stderr.decode("utf-8", "replace")[-400:]
    return p.stdout


class EveryReportIsItsScripts(unittest.TestCase):

    def test_the_list_is_every_committed_report(self):
        listed = {r for r, _ in DS.REPORTS}
        on_disk = {str(p.relative_to(ROOT)) for p in (ROOT / "analysis").glob("*.md")
                   if re.search(r"_(report|more|extra|dips|precision|predictions|reuse)_|crash_summary_|"
                                r"_predictions_output", p.name)}
        # a run report of a pending phase is listed when that phase's report adds the phase
        on_disk = {r for r in on_disk if not DS.pending(Path(r).stem.split("_report_")[-1])}
        self.assertEqual(sorted(on_disk - listed), [])
        self.assertEqual(sorted(listed - on_disk), [])

    def test_every_report_has_a_test_of_its_own(self):
        names = [name_of(r) for r, _ in REGENERATED]
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(sorted(n for n in dir(self) if n.startswith("test_report_")), sorted(names))

    def test_g_more_is_its_scripts_output(self):
        why = g_more_missing()
        if why:
            self.skipTest(why)
        rep, cmd = next((r, c) for r, c in DS.REPORTS if "/g_more_" in r)
        committed = (ROOT / rep).read_bytes()
        self.assertEqual(as_committed(regenerate(rep, cmd, ROOT), committed, run_of(cmd)), committed)

    def test_every_relative_link_in_the_readme_resolves(self):
        # the front page's and each document's, from the file that writes it
        local = set()
        for name in ("README.md", *LY.DOCS):
            text = (ROOT / name).read_text(encoding="utf-8")
            links = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text) + re.findall(r'(?:src|srcset|href)="([^"#:]+)"', text)
            local |= {(name, x) for x in links if "://" not in x and not x.startswith("mailto:")}
        self.assertGreater(len(local), 40)
        self.assertEqual(sorted(x for x in local if not ((ROOT / x[0]).parent / x[1]).exists()), [])

    def test_the_h_report_is_the_same_from_another_path(self):
        # bench/h_builds.py places the stock build under the checkout; the report reads the directory the
        # run recorded, so a checkout elsewhere gives the committed report too
        rep, cmd = next((r, c) for r, c in DS.REPORTS if "h_report_" in r)
        with tempfile.TemporaryDirectory(prefix="elsewhere-") as d:
            other = Path(d) / "a" / "checkout"
            # the tree as it stands, without the history and what .gitignore keeps out of it
            skip = {".git", "models", "llama.cpp", "__pycache__", "g_build", "h_build"}
            shutil.copytree(ROOT, other, symlinks=True, ignore=lambda _d, names: [n for n in names if n in skip])
            committed = (ROOT / rep).read_bytes()
            out = regenerate(rep, cmd, other)
            shutil.rmtree(other, ignore_errors=True)
        self.assertNotIn(b"No verdicts", out)
        self.assertEqual(as_committed(out, committed, run_of(cmd)), committed)


class TheHistoryIsNotNeeded(unittest.TestCase):
    """analysis/g_report.py reads the committed runs' ancestry from docs/pilot_ancestry.json when git cannot
    answer, and says what is missing when the record has no answer."""

    def test_the_record_is_what_the_history_gives(self):
        shallow = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--is-shallow-repository"],
                                 capture_output=True, text=True)
        if shallow.returncode != 0 or shallow.stdout.strip() != "false":
            sys.stderr.write("\nSKIPPED LOUDLY: docs/pilot_ancestry.json is not checked against the history: this "
                             "is not a full clone\n")
            self.skipTest("not a full clone")
        self.assertEqual(DS.pilot_ancestry(), json.loads((ROOT / "docs" / "pilot_ancestry.json").read_text()))

    def test_without_history_the_record_answers(self):
        import g_report as G
        rec = G.recorded_ancestry()
        self.assertGreaterEqual(len(rec), 2)
        with tempfile.TemporaryDirectory(prefix="nogit-") as d:
            for pair, want in rec.items():
                pilot, head = pair.split()
                self.assertEqual(G.pilot_commit_problems(pilot, head, Path(d)), want)
            # G's and J's pairs are not the same commit: they are the ones that need the history
            self.assertTrue(any(a != b for a, b in (k.split() for k in rec)))
            got = G.pilot_commit_problems("1" * 40, "2" * 40, Path(d))
        self.assertEqual(len(got), 1)
        self.assertIn("needs a full clone", got[0])


class TheUnknownCommit(unittest.TestCase):

    def test_with_the_whole_history_an_unknown_commit_is_refused_as_before(self):
        # a repository of its own with its whole history, so that this holds in any copy of the tree too
        import g_report as G
        with tempfile.TemporaryDirectory(prefix="fullgit-") as d:
            env = {**ENV, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
            for cmd in (["init", "-q"], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q",
                                         "--allow-empty",
                                         "-m", "x"]):
                subprocess.run(["git", "-C", d, *cmd], check=True, capture_output=True, env=env)
            got = G.pilot_commit_problems("1" * 40, "2" * 40, Path(d))
        # refused as before the record existed: the pilot's commit is not an ancestor of the run's
        self.assertEqual(len(got), 1)
        self.assertIn(f"the pilot ran on commit {'1' * 40}, which is not an ancestor", got[0])
        self.assertNotIn("full clone", got[0])


class TheFilesBesideTheReports(unittest.TestCase):

    def test_the_book_copies_are_the_pinned_bytes(self):
        import gzip
        docs = json.loads((ROOT / "bench" / "g_sources.json").read_text(encoding="utf-8"))["documents"]
        books = [x for x in docs if x["kind"] == "book"]
        self.assertEqual(len(books), 4)
        for b in books:
            with self.subTest(book=b["id"]):
                raw = gzip.decompress((ROOT / "bench" / "g_sources" / (b["url"].rsplit("/", 1)[1] + ".gz")).read_bytes())
                self.assertEqual((len(raw), hashlib.sha256(raw).hexdigest()), (b["bytes"], b["sha256"]))
                self.assertIn(b"Project Gutenberg License", raw)

    def test_the_build_script_pins_the_records_objects(self):
        rec = (ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt").read_text(encoding="utf-8")
        sh = (ROOT / "bench" / "build_pr33778.sh").read_text(encoding="utf-8")
        base = re.search(r"^base commit:\s+([0-9a-f]{40})", rec, re.M).group(1)
        pick = re.search(r"^picked commit:\s+([0-9a-f]{40})", rec, re.M).group(1)
        tree = re.search(r"^result HEAD tree:\s+([0-9a-f]{40})", rec, re.M).group(1)
        self.assertIn(f"\nBASE={base}\n", sh)
        self.assertIn(f"\nPICK={pick}\n", sh)
        self.assertIn(f"\nTREE={tree}\n", sh)
        self.assertIn('git cherry-pick -n "$PICK"', sh)
        self.assertIn('got=$(git write-tree)\nif [ "$got" != "$TREE" ]; then', sh)

    def test_the_tokenizer_port_carries_llamacpps_notice(self):
        src = (ROOT / "bench" / "g_prompts.py").read_text(encoding="utf-8")
        lic = (ROOT / "LICENSES" / "llama.cpp-MIT.txt").read_text(encoding="utf-8")
        self.assertTrue(lic.startswith("MIT License\n\nCopyright (c) 2023-2026 The ggml authors\n"))
        self.assertIn("Permission is hereby granted, free of charge", lic)
        i = src.index("# tokenizer: llama.cpp's BPE")
        self.assertIn("MIT License", src[i:i + 400])
        self.assertIn("LICENSES/llama.cpp-MIT.txt", src[i:i + 400])


class TheRunnerNote(unittest.TestCase):

    def test_the_note_is_taken_out_only_once_and_only_when_the_runner_differs(self):
        run = ROOT / "results" / "h1_20261209_021336"
        self.assertTrue(runner_differs(run))
        body = b"# r\n\nx\n"
        self.assertEqual(as_committed(body + b"\n## Notes\n\n" + RUNNER_NOTE, body, run), body)
        self.assertEqual(as_committed(body, body, run), body)
        # without a run whose runner differs the note stays, and the comparison fails on it
        noted = body.replace(b"x\n", b"x\n" + RUNNER_NOTE)
        self.assertEqual(as_committed(noted, body, None), noted)
        with self.assertRaises(AssertionError):
            as_committed(noted + RUNNER_NOTE, body, run)


# One test a report, not one test for all of them: together they take several minutes, and the mutation
# gate gives a test run 600 s, its control on a CI runner among them. g_more.py's is test_g_more above.
REGENERATED = [(r, c) for r, c in DS.REPORTS if "/g_more_" not in r]


def name_of(rep: str) -> str:
    return f"test_report_{Path(rep).stem}"


def one_report(rep: str, cmd: str):
    def test(self):
        committed = (ROOT / rep).read_bytes()
        out = regenerate(rep, cmd, ROOT)
        self.assertEqual(as_committed(out, committed, run_of(cmd)), committed)
    return test


for _rep, _cmd in REGENERATED:
    setattr(EveryReportIsItsScripts, name_of(_rep), one_report(_rep, _cmd))


if __name__ == "__main__":
    unittest.main()
