"""The changes made to the qwen3.6 runner for Qwen4, each with a test.

Loads `bench/retest_runner.py` as a module under a controlled environment, the
way a run would, and reads what it would pass to the server.
"""
from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "bench" / "retest_runner.py"


def load(**env):
    base = {"LLAMA_SERVER_BIN": "/bin/true", "MODEL_TARGET": "/dev/null"}
    base.update(env)
    keep = {k: v for k, v in os.environ.items()
            if not k.startswith(("BENCH_", "OMP_", "GOMP_", "KMP_", "MODEL_", "LLAMA_"))}
    with mock.patch.dict(os.environ, {**keep, **base}, clear=True):
        spec = importlib.util.spec_from_file_location("rr_q4", RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class TheFitterIsOffUnlessAsked(unittest.TestCase):
    """At a274a3948 `--fit` defaults to on and moves whatever argv leaves unset."""

    def test_a_pinned_run_says_fit_off(self):
        m = load()
        i = m.COMMON_ARGS.index("--fit")
        self.assertEqual(m.COMMON_ARGS[i + 1], "off")

    def test_a_fitted_run_does_not_also_say_off(self):
        m = load(BENCH_FIT="on")
        self.assertNotIn("off", [m.COMMON_ARGS[i + 1] for i, a in enumerate(m.COMMON_ARGS)
                                 if a == "--fit"])
        self.assertNotIn("-ngl", m.COMMON_ARGS)


class TheEngramPlacementIsAChoiceThatFailsClosed(unittest.TestCase):

    def test_ram_keeps_the_table_resident_on_the_cpu(self):
        m = load(BENCH_ENGRAM="ram")
        self.assertEqual(m.ENGRAM_ARGS,
                         ["-ot", "per_layer_token_embd=CPU", "--lazy-mode", "off"])
        self.assertEqual(m.COMMON_ARGS[-4:], m.ENGRAM_ARGS)

    def test_lazy_reads_rows_on_demand(self):
        m = load(BENCH_ENGRAM="lazy")
        self.assertEqual(m.ENGRAM_ARGS,
                         ["-ot", "per_layer_token_embd=CPU", "--lazy-mode", "on"])

    def test_unset_passes_neither_flag(self):
        m = load()
        self.assertEqual(m.ENGRAM, "none")
        self.assertNotIn("-ot", m.COMMON_ARGS)
        self.assertNotIn("--lazy-mode", m.COMMON_ARGS)

    def test_an_unknown_value_is_refused(self):
        with self.assertRaises(SystemExit) as cm:
            load(BENCH_ENGRAM="ssd")
        self.assertIn("BENCH_ENGRAM", str(cm.exception))


class TheEmbeddedMtpArmsLoadNoDrafter(unittest.TestCase):

    def test_each_depth_is_draft_mtp_without_a_model(self):
        m = load()
        for n in (1, 2, 3, 4):
            a = m.ARMS[f"spec-mtpe-n{n}"]
            self.assertNotIn("-md", a)
            self.assertEqual(a[a.index("--spec-type") + 1], "draft-mtp")
            self.assertEqual(a[a.index("--spec-draft-n-max") + 1], str(n))
            self.assertEqual(a[a.index("--spec-draft-n-min") + 1], "1")

    def test_the_spelling_is_masters_even_under_legacy(self):
        m = load(BENCH_FLAVOR="legacy")
        a = m.ARMS["spec-mtpe-n2"]
        self.assertNotIn("--draft-max", a)
        self.assertIn("--spec-draft-n-max", a)


class EverySplitOfTheTargetIsHashed(unittest.TestCase):

    def test_both_files_of_a_two_way_split(self):
        m = load()
        with tempfile.TemporaryDirectory() as d:
            for i in (1, 2):
                Path(d, f"q-0000{i}-of-00002.gguf").write_bytes(b"x" * i)
            got = m.target_files(str(Path(d, "q-00001-of-00002.gguf")))
            self.assertEqual([Path(p).name for p in got],
                             ["q-00001-of-00002.gguf", "q-00002-of-00002.gguf"])

    def test_a_missing_split_is_refused(self):
        m = load()
        with tempfile.TemporaryDirectory() as d:
            Path(d, "q-00001-of-00002.gguf").write_bytes(b"x")
            with self.assertRaises(SystemExit) as cm:
                m.target_files(str(Path(d, "q-00001-of-00002.gguf")))
            self.assertIn("q-00002-of-00002.gguf", str(cm.exception))

    def test_an_unsplit_file_is_itself(self):
        m = load()
        self.assertEqual(m.target_files("/x/model.gguf"), ["/x/model.gguf"])

    def _code(self):
        """The runner's source without comments, so a line kept only in a comment
        does not satisfy these checks."""
        import io
        import tokenize
        toks = tokenize.generate_tokens(io.StringIO(RUNNER.read_text(encoding="utf-8")).readline)
        return " ".join(t.string for t in toks if t.type not in (tokenize.COMMENT, tokenize.NL))

    def test_the_manifest_lists_every_file_with_its_hash(self):
        code = self._code()
        self.assertIn('"target_files" : TARGET_FILES_AT_START', code)
        self.assertIn('TARGET_FILES_AT_START = [ { "path" : f , "sha256" : sha256 ( f ) } '
                      'for f in target_files ( TARGET ) ]', code)

    def test_every_file_is_hashed_again_at_the_end(self):
        code = self._code()
        self.assertIn('"target_files" : files_after', code)
        self.assertIn('files_after = [ { "path" : f , "sha256" : sha256 ( f ) } '
                      'for f in target_files ( TARGET ) ]', code)


if __name__ == "__main__":
    unittest.main()
