"""Phase S's prompts (bench/s_prompts.py), offline.

Toy source files stand in for the three pinned ones, as in tests/test_h_prompts.py;
`python3 bench/s_prompts.py check` against the real files is what shows that
bench/prompts/s_prompts.jsonl is the rule's output. The committed file is read
against the rule's own properties.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tests"))
import h_prompts as H  # noqa: E402
import s_prompts as S  # noqa: E402
import test_h_prompts as TH  # noqa: E402

setUpModule = TH.setUpModule
tearDownModule = TH.tearDownModule


def ranked(raws: dict, kind: str) -> list[dict]:
    pool = [it for src in H.SOURCES for it in H.items(src, raws[src])]
    ok = [it for it in pool if it["kind"] == kind and it["user"].strip() and len(it["user"]) <= H.MAX_CHARS]
    return sorted(ok, key=lambda it: H.order_key(it["source"], it["source_id"]))


class TheRule(unittest.TestCase):
    """One prompt a kind, so that three dolly items of each kind are enough."""

    def setUp(self):
        patched = mock.patch.object(H, "PER_KIND", 1)
        patched.start()
        self.addCleanup(patched.stop)

    def test_it_takes_the_next_ones_after_phase_hs(self):
        raws = TH.toy_raws()
        h, s = H.select(raws), S.select(raws)
        self.assertEqual(Counter(r["kind"] for r in s), Counter(H.KINDS))
        for r in s:
            self.assertEqual((r["source"], r["source_id"]),
                             tuple(ranked(raws, r["kind"])[1][k] for k in ("source", "source_id")))
        self.assertFalse({r["tag"] for r in h} & {r["tag"] for r in s})
        self.assertEqual([r["order_key"] for r in s], sorted(r["order_key"] for r in s))

    def test_an_item_with_a_text_of_phase_hs_is_passed_over(self):
        raws = TH.toy_raws()
        first, second, third = ranked(raws, "open_qa")[:3]
        lines = raws["dolly"].split(b"\n")
        twin = json.loads(lines[second["source_id"]])
        kept = json.loads(lines[first["source_id"]])
        twin["instruction"], twin["context"] = kept["instruction"], kept["context"]
        lines[second["source_id"]] = json.dumps(twin).encode("utf-8")
        raws = dict(raws, dolly=b"\n".join(lines))
        got = [r for r in S.select(raws) if r["kind"] == "open_qa"]
        self.assertEqual([r["source_id"] for r in got], [third["source_id"]])

    def test_too_few_items_after_phase_hs_is_refused(self):
        with mock.patch.object(H, "PER_KIND", 3), self.assertRaises(SystemExit) as e:
            S.select(TH.toy_raws())
        self.assertIn("fewer than 3", str(e.exception))

    def test_check_compares_byte_for_byte(self):
        raws = TH.toy_raws()
        with tempfile.TemporaryDirectory() as d:
            for name, raw in raws.items():
                (Path(d) / H.SOURCES[name]["file"]).write_bytes(raw)
            out_file = Path(d) / "s.jsonl"
            with mock.patch.object(H, "SOURCES", TH.toy_sources(raws)), mock.patch.object(S, "OUT", out_file), \
                    mock.patch.object(S, "ROOT", Path(d)):
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    self.assertEqual(S.main(["build", "--cache", d]), 0)
                    self.assertEqual(S.main(["check", "--offline", "--cache", d]), 0)
                    out_file.write_bytes(out_file.read_bytes() + b"\n")
                    self.assertEqual(S.main(["check", "--offline", "--cache", d]), 1)
                self.assertIn("DIFFERS", said.getvalue())


def rows(name: str) -> list[dict]:
    return [json.loads(x) for x in (ROOT / "bench" / "prompts" / name).read_bytes().decode("utf-8").split("\n") if x]


class TheCommittedFile(unittest.TestCase):
    def test_it_holds_ten_of_each_kind_and_nothing_of_phase_hs(self):
        h, s = rows("h_prompts.jsonl"), rows("s_prompts.jsonl")
        self.assertEqual(Counter(r["kind"] for r in s), Counter({k: 10 for k in H.KINDS}))
        for field in ("tag", "user"):
            self.assertEqual(len({r[field] for r in s}), 100)
            self.assertFalse({r[field] for r in h} & {r[field] for r in s})

    def test_every_key_is_the_rules_and_ranks_after_phase_hs_of_its_kind(self):
        h, s = rows("h_prompts.jsonl"), rows("s_prompts.jsonl")
        self.assertEqual([r["order_key"] for r in s], sorted(r["order_key"] for r in s))
        last = {k: max(r["order_key"] for r in h if r["kind"] == k) for k in H.KINDS}
        for r in s:
            self.assertEqual(r["order_key"], H.order_key(r["source"], r["source_id"]))
            self.assertGreater(r["order_key"], last[r["kind"]], r["tag"])
            self.assertEqual(r["system"], H.SYSTEM)
            self.assertLessEqual(len(r["user"]), H.MAX_CHARS)
            self.assertEqual(r["license"], H.SOURCES[r["source"]]["license"])


if __name__ == "__main__":
    unittest.main()
