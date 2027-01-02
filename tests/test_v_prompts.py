"""Phase V's prompts (bench/v_prompts.py), offline.

Toy source files stand in for the three pinned ones, as in tests/test_h_prompts.py;
`python3 bench/v_prompts.py check` against the real files is what shows that
bench/prompts/v_prompts.jsonl is the rule's output. The committed file is read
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
import v_prompts as V  # noqa: E402

setUpModule = TH.setUpModule
tearDownModule = TH.tearDownModule


def ranked(raws: dict, kind: str) -> list[dict]:
    pool = [it for src in H.SOURCES for it in H.items(src, raws[src])]
    ok = [it for it in pool if it["kind"] == kind and it["user"].strip() and len(it["user"]) <= H.MAX_CHARS]
    return sorted(ok, key=lambda it: H.order_key(it["source"], it["source_id"]))


class TheRule(unittest.TestCase):
    """One prompt a kind, so that three dolly items of each kind are enough. toy_raws(long_ctx=False): with the
    long context, one of summarization's three items is over the cap."""

    def setUp(self):
        patched = mock.patch.object(H, "PER_KIND", 1)
        patched.start()
        self.addCleanup(patched.stop)

    def test_it_takes_the_next_ones_after_phase_ss(self):
        raws = TH.toy_raws(long_ctx=False)
        h, s, v = H.select(raws), S.select(raws), V.select(raws)
        self.assertEqual(Counter(r["kind"] for r in v), Counter(H.KINDS))
        for r in v:
            self.assertEqual((r["source"], r["source_id"]),
                             tuple(ranked(raws, r["kind"])[2][k] for k in ("source", "source_id")))
        self.assertFalse({r["tag"] for r in h + s} & {r["tag"] for r in v})
        self.assertEqual([r["order_key"] for r in v], sorted(r["order_key"] for r in v))

    def test_an_item_with_a_text_of_an_earlier_phases_is_passed_over(self):
        raws = TH.toy_raws(long_ctx=False)
        more = json.dumps({"instruction": "Do open_qa 3.", "context": "", "response": "r",
                           "category": "open_qa"}).encode("utf-8")
        raws = dict(raws, dolly=raws["dolly"] + b"\n" + more)
        order = ranked(raws, "open_qa")
        for earlier, phase in ((0, "H"), (1, "S")):
            with self.subTest(phase):
                lines = raws["dolly"].split(b"\n")
                twin = json.loads(lines[order[2]["source_id"]])
                kept = json.loads(lines[order[earlier]["source_id"]])
                twin["instruction"], twin["context"] = kept["instruction"], kept["context"]
                lines[order[2]["source_id"]] = json.dumps(twin).encode("utf-8")
                got = [r for r in V.select(dict(raws, dolly=b"\n".join(lines))) if r["kind"] == "open_qa"]
                self.assertEqual([r["source_id"] for r in got], [order[3]["source_id"]])

    def test_too_few_items_after_phase_ss_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            V.select(TH.toy_raws())
        self.assertIn("summarization: 0 eligible items after Phase S's, fewer than 1", str(e.exception))

    def test_check_compares_byte_for_byte(self):
        raws = TH.toy_raws(long_ctx=False)
        with tempfile.TemporaryDirectory() as d:
            for name, raw in raws.items():
                (Path(d) / H.SOURCES[name]["file"]).write_bytes(raw)
            out_file = Path(d) / "v.jsonl"
            with mock.patch.object(H, "SOURCES", TH.toy_sources(raws)), mock.patch.object(V, "OUT", out_file), \
                    mock.patch.object(V, "ROOT", Path(d)):
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    self.assertEqual(V.main(["build", "--cache", d]), 0)
                    self.assertEqual(V.main(["check", "--offline", "--cache", d]), 0)
                    out_file.write_bytes(out_file.read_bytes() + b"\n")
                    self.assertEqual(V.main(["check", "--offline", "--cache", d]), 1)
                self.assertIn("DIFFERS", said.getvalue())


def rows(name: str) -> list[dict]:
    return [json.loads(x) for x in (ROOT / "bench" / "prompts" / name).read_bytes().decode("utf-8").split("\n") if x]


class TheCommittedFile(unittest.TestCase):
    def test_it_holds_ten_of_each_kind_and_nothing_of_the_earlier_phases(self):
        v = rows("v_prompts.jsonl")
        self.assertEqual(Counter(r["kind"] for r in v), Counter({k: 10 for k in H.KINDS}))
        for field in ("tag", "user"):
            self.assertEqual(len({r[field] for r in v}), 100)
            for name in ("h_prompts.jsonl", "s_prompts.jsonl"):
                self.assertFalse({r[field] for r in rows(name)} & {r[field] for r in v}, name)

    def test_every_key_is_the_rules_and_ranks_after_phase_ss_of_its_kind(self):
        s, v = rows("s_prompts.jsonl"), rows("v_prompts.jsonl")
        self.assertEqual([r["order_key"] for r in v], sorted(r["order_key"] for r in v))
        last = {k: max(r["order_key"] for r in s if r["kind"] == k) for k in H.KINDS}
        for r in v:
            self.assertEqual(r["order_key"], H.order_key(r["source"], r["source_id"]))
            self.assertGreater(r["order_key"], last[r["kind"]], r["tag"])
            self.assertEqual(r["system"], H.SYSTEM)
            self.assertLessEqual(len(r["user"]), H.MAX_CHARS)
            self.assertEqual(r["license"], H.SOURCES[r["source"]]["license"])


if __name__ == "__main__":
    unittest.main()
