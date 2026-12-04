"""The runner copied from qwen3.6-speculative-decoding-rtx3090 loads here.

It is configured entirely from the environment and refuses inherited OpenMP
variables, so these tests load it the way a run would: a cleared environment
with only the variables it needs.
"""
from __future__ import annotations

import importlib.util
import os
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
        spec = importlib.util.spec_from_file_location("rr_vendored", RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class TheVendoredRunnerLoads(unittest.TestCase):

    def test_it_loads_with_the_defaults_the_qwen36_runs_used(self):
        m = load()
        self.assertEqual(len(m.PROMPTS), 10)
        self.assertEqual(m.MAX_TOKENS, 300)
        self.assertIn("baseline", m.ARMS)
        self.assertEqual(m.ARMS["baseline"], [])

    def test_the_master_flag_spelling_is_selectable(self):
        m = load(BENCH_FLAVOR="master")
        self.assertIn("--spec-draft-n-max", m.ARMS["spec-draft-n4"])
        self.assertNotIn("--draft-max", m.ARMS["spec-draft-n4"])

    def test_an_inherited_openmp_variable_is_refused(self):
        with self.assertRaises(SystemExit):
            load(OMP_WAIT_POLICY="passive")

    def test_the_memory_reader_it_calls_is_beside_it(self):
        self.assertTrue((ROOT / "bench" / "vram_temp.py").is_file())


if __name__ == "__main__":
    unittest.main()
