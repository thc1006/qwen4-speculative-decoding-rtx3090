"""Phase H's prompts (bench/h_prompts.py), offline.

No network (every socket is refused for the module). Toy source files stand in
for the three pinned ones, so the rule, the rendering and the checks run here;
`python3 bench/h_prompts.py check` against the real files is what shows that
bench/prompts/h_prompts.jsonl is the rule's output. The committed file is read
against the rule's own properties, and its sha256 against the pins written in
bench/prompts/H_PROMPTS_SOURCE.txt and in PREREGISTRATION.md's Phase H.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import h_prompts as H  # noqa: E402

_PATCHES = []


def _no_network(*a, **k):
    raise AssertionError("a test touched the network")


def setUpModule():
    for target in ("socket.socket.connect", "socket.create_connection", "urllib.request.urlopen"):
        p = mock.patch(target, _no_network)
        p.start()
        _PATCHES.append(p)


def tearDownModule():
    for p in _PATCHES:
        p.stop()


def phase_h_section() -> str:
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"^## Phase H:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase H:` section"
    return m.group(0)


def toy_raws(long_ctx: bool = True) -> dict[str, bytes]:
    """Three items of every dolly kind (the second with a context, the third, in
    summarization, over the cap when long_ctx), five GSM8K questions and five
    HumanEval prompts, one of which has no final newline."""
    dolly = []
    for kind in H.DOLLY_KINDS:
        for j in range(3):
            ctx = ""
            if j == 1:
                ctx = f"Context {kind} {j}."
            if j == 2 and kind == "summarization" and long_ctx:
                ctx = "x" * H.MAX_CHARS
            dolly.append({"instruction": f"Do {kind} {j}.", "context": ctx, "response": "r", "category": kind})
    gsm = [{"question": f"Question {i}?", "answer": "#### 1"} for i in range(5)]
    he = [{"task_id": f"HumanEval/{i}", "prompt": f"def f{i}():\n    pass" + ("" if i == 3 else "\n"),
           "entry_point": f"f{i}", "canonical_solution": "", "test": ""} for i in range(5)]
    line = lambda rows: "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")  # noqa: E731
    return {"dolly": line(dolly).rstrip(b"\n"), "gsm8k": line(gsm),
            "humaneval": gzip.compress(line(he), mtime=0)}


def toy_sources(raws: dict[str, bytes]) -> dict:
    return {n: {**H.SOURCES[n], "sha256": hashlib.sha256(b).hexdigest()} for n, b in raws.items()}


class TheRule(unittest.TestCase):
    def test_each_kind_takes_its_lowest_keys_and_all_go_in_key_order(self):
        raws = toy_raws(long_ctx=False)
        with mock.patch.object(H, "PER_KIND", 2):
            got = H.select(raws)
        want = []
        for kind in H.KINDS:
            src = "dolly" if kind in H.DOLLY_KINDS else ("gsm8k" if kind == "math" else "humaneval")
            ids = range(len(H.DOLLY_KINDS) * 3) if src == "dolly" else range(5)
            if src == "dolly":
                ids = [i for i in ids if H.DOLLY_KINDS[i // 3] == kind]
            keys = sorted((hashlib.sha256(f"20261216 {src} {i}".encode()).hexdigest(), src, i) for i in ids)
            want += keys[:2]
        want.sort()
        self.assertEqual([(r["order_key"], r["source"], r["source_id"]) for r in got], want)
        self.assertEqual(Counter(r["kind"] for r in got), Counter({k: 2 for k in H.KINDS}))

    def test_an_item_over_the_cap_is_not_eligible(self):
        raws = toy_raws(long_ctx=True)
        with mock.patch.object(H, "PER_KIND", 2):
            got = H.select(raws)
        summ = [r for r in got if r["kind"] == "summarization"]
        self.assertEqual(sorted(r["source_id"] for r in summ),
                         [i for i in range(24) if H.DOLLY_KINDS[i // 3] == "summarization"][:2])
        self.assertTrue(all(len(r["user"]) <= H.MAX_CHARS for r in got))

    def test_a_kind_with_too_few_eligible_items_stops(self):
        with mock.patch.object(H, "PER_KIND", 3), self.assertRaises(SystemExit):
            H.select(toy_raws(long_ctx=True))

    def test_the_key_is_the_seeded_sha256(self):
        self.assertEqual(H.order_key("gsm8k", 7), hashlib.sha256(b"20261216 gsm8k 7").hexdigest())

    def test_rendering(self):
        self.assertEqual(H.render_dolly({"instruction": "Say.", "context": ""}), "Say.")
        self.assertEqual(H.render_dolly({"instruction": "Say.", "context": " \n"}), "Say.")
        self.assertEqual(H.render_dolly({"instruction": "Say.", "context": "Text."}), "Say.\n\nText.")
        self.assertEqual(H.render_humaneval({"prompt": "def f():\n"}),
                         "Complete the following Python function.\n\n```python\ndef f():\n```")
        self.assertEqual(H.render_humaneval({"prompt": "def f():"}),
                         "Complete the following Python function.\n\n```python\ndef f():\n```")
        gsm = H.items("gsm8k", b'{"question": "  Two\\nlines  ", "answer": ""}\n')
        self.assertEqual(gsm[0]["user"], "  Two\nlines  ")

    def test_a_line_holding_u2028_is_one_record(self):
        raw = json.dumps({"question": "a\u2028b", "answer": ""}, ensure_ascii=False).encode() + b"\n"
        self.assertIn("\u2028".encode("utf-8"), raw)
        try:
            got = H.items("gsm8k", raw)
        except ValueError:          # a split inside the string leaves JSON that does not parse
            got = None
        self.assertIsNotNone(got)
        self.assertEqual([g["user"] for g in got], ["a\u2028b"])

    def test_an_unknown_dolly_kind_stops(self):
        raw = json.dumps({"instruction": "i", "context": "", "response": "", "category": "other"}).encode()
        with self.assertRaises(SystemExit):
            H.items("dolly", raw)


class TheSources(unittest.TestCase):
    def test_a_source_with_another_hash_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / H.SOURCES["gsm8k"]["file"]).write_bytes(b'{"question": "q", "answer": ""}\n')
            with self.assertRaises(SystemExit) as e:
                H.source_bytes("gsm8k", Path(d), offline=True)
            self.assertIn("pinned", str(e.exception))

    def test_offline_without_the_file_refuses_and_never_downloads(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit) as e:
            H.source_bytes("dolly", Path(d), offline=True)
        self.assertIn("--offline", str(e.exception))

    def test_check_compares_byte_for_byte(self):
        raws = toy_raws(long_ctx=False)
        with tempfile.TemporaryDirectory() as d:
            cache, out = Path(d) / "c", Path(d) / "h_prompts.jsonl"
            cache.mkdir()
            for n, b in raws.items():
                (cache / H.SOURCES[n]["file"]).write_bytes(b)
            with mock.patch.object(H, "SOURCES", toy_sources(raws)), mock.patch.object(H, "PER_KIND", 2), \
                    mock.patch.object(H, "OUT", out), mock.patch.object(H, "ROOT", Path(d)), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(H.main(["build", "--offline", "--cache", str(cache)]), 0)
                self.assertEqual(H.main(["check", "--offline", "--cache", str(cache)]), 0)
                out.write_bytes(out.read_bytes().replace(b"Do ", b"Do  ", 1))
                self.assertEqual(H.main(["check", "--offline", "--cache", str(cache)]), 1)

    def test_the_pins_are_the_source_notes(self):
        note = (ROOT / "bench" / "prompts" / "H_PROMPTS_SOURCE.txt").read_text(encoding="utf-8")
        for s in H.SOURCES.values():
            self.assertIn(s["url"], note)
            self.assertIn(f"sha256 {s['sha256']}", note)


class TheCommittedFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = H.OUT.read_bytes()
        cls.rows = [json.loads(x) for x in cls.raw.decode("utf-8").split("\n") if x]

    def test_its_sha256_is_the_one_the_note_and_the_registration_pin(self):
        sha = hashlib.sha256(self.raw).hexdigest()
        note = (ROOT / "bench" / "prompts" / "H_PROMPTS_SOURCE.txt").read_text(encoding="utf-8")
        self.assertIn(f"h_prompts.jsonl sha256 {sha}", note)
        self.assertEqual(re.findall(r"`bench/prompts/h_prompts\.jsonl`, sha256\s+`([0-9a-f]{64})`",
                                    phase_h_section()), [sha])

    def test_ten_of_each_kind_in_key_order(self):
        self.assertEqual(len(self.rows), H.PER_KIND * len(H.KINDS))
        self.assertEqual(Counter(r["kind"] for r in self.rows), Counter({k: H.PER_KIND for k in H.KINDS}))
        keys = [r["order_key"] for r in self.rows]
        self.assertEqual(keys, sorted(keys))
        for r in self.rows:
            self.assertEqual(r["order_key"], H.order_key(r["source"], r["source_id"]))

    def test_every_line_is_written_as_the_rule_writes_it(self):
        self.assertEqual(H.dumps(self.rows), self.raw)
        self.assertEqual(len({r["tag"] for r in self.rows}), len(self.rows))
        for r in self.rows:
            self.assertEqual(r["tag"], f"{H.TAG_PREFIX[r['source']]}{r['source_id']}_{r['kind']}")
            self.assertEqual(r["system"], H.SYSTEM)
            self.assertEqual(r["license"], H.SOURCES[r["source"]]["license"])
            self.assertLessEqual(len(r["user"]), H.MAX_CHARS)
            self.assertEqual(r["kind"] in H.DOLLY_KINDS, r["source"] == "dolly")
            if r["source"] == "humaneval":
                self.assertTrue(r["user"].startswith(f"{H.CODE_LEAD}\n\n```python\n"))
                self.assertTrue(r["user"].endswith("\n```"))


class ThePieces(unittest.TestCase):
    """analysis/h_prompts_pieces.md (`bench/h_prompts.py pieces`, which needs the
    GGUF's vocabulary) read against itself, the prompt file and the registration."""

    def test_the_summary_is_the_tables_and_the_registration_quotes_it(self):
        text = (ROOT / "analysis" / "h_prompts_pieces.md").read_text(encoding="utf-8")
        rows = re.findall(r"^\| (\S+) \| (\d+) \| ([0-9, ]+) \|$", text, re.M)
        tags = [json.loads(x)["tag"] for x in H.OUT.read_text(encoding="utf-8").splitlines() if x]
        self.assertEqual([r[0] for r in rows], tags)
        lo, hi = H.HANG_PIECES
        hit = sum(any(lo <= int(k) <= hi for k in r[2].split(", ")) for r in rows)
        ns = [int(r[1]) for r in rows]
        m = re.search(r"^(\d+) prompts of (\d+) to (\d+) tokens; (\d+) are processed in a piece of "
                      r"(\d+) to (\d+) tokens", text, re.M)
        self.assertEqual(tuple(int(x) for x in m.groups()), (len(rows), min(ns), max(ns), hit, lo, hi))
        self.assertIn(f"{hit} of these {len(rows)} prompts are processed in a piece of {lo} to {hi} tokens",
                      " ".join(phase_h_section().split()))


if __name__ == "__main__":
    unittest.main()
