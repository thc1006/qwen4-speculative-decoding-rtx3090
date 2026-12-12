"""Phase G's prompt material (bench/g_prompts.py), offline.

No network (every socket is refused for the module), no GGUF, no llama.cpp:
a byte-level toy vocabulary stands in for the model's, so a count is the
UTF-8 bytes outside the template's special tokens plus one per special token.
What needs the real tokenizer is `g_prompts.py check`, `tokcheck` and
`llamacheck`; here are the pieces they rest on: the pre-tokenizer port, the
server's batch split, the cut at a paragraph or line, the end anchor, the
ubatch rule, the manifest comparison, the Gutenberg stripping, the source
pins, and the committed manifest read against its own rules.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import g_prompts as G  # noqa: E402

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


SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]


def toy_tokenizer() -> G.Tokenizer:
    tokens = [G.BYTE_ENC[b] for b in range(256)] + SPECIALS
    types = [G.TOKEN_TYPE_NORMAL] * 256 + [G.TOKEN_TYPE_CONTROL] * len(SPECIALS)
    return G.Tokenizer(tokens, types, [], "qwen4", False, "")


def toy_count(text: str) -> int:
    n = 0
    for s in SPECIALS:
        n += text.count(s)
        text = text.replace(s, "")
    return n + len(text.encode("utf-8"))


def toy_book(n_paras: int = 400) -> str:
    """Paragraphs of 1 to 6 lines, a few indented, all lines distinct."""
    paras = []
    for i in range(n_paras):
        lines = [f"Line {i}.{j} of the book, with words and a comma, it\u2019s said."
                 for j in range(1 + (i * 7) % 6)]
        if i % 17 == 5:
            lines = ["    " + ln for ln in lines]
        paras.append("\n".join(lines))
    paras.append("The passage begins here, and the cabman proved immovable.\n"
                 "He pointed to the empty shop window.\n\n"
                 "It ended with the number in a pocket-book.")
    paras.append("Text after the passage, which no prompt may hold.")
    return "\n\n".join(paras)


def toy_code(n_funcs: int = 300) -> str:
    out = []
    for i in range(n_funcs):
        out.append(f"static int f{i}(int x) {{\n    // step {i}\n    if (x > {i}) {{\n"
                   f"        return x - {i};\n    }}\n\n    return x + {i};\n}}\n")
    out.append("void last_function(int * p) {\n    *p = 0;\n}\n")
    out.append("int after(void) {\n    return 1;\n}\n")
    return G.code_concat([("a/one.cpp", "".join(out[:150])), ("b/two.cpp", "".join(out[150:]))])


BOOK_SPEC = {"id": "toy-book", "kind": "book",
             "passage": {"start": "The passage begins here, and the cabman proved immovable.",
                         "end": "It ended with the number in a pocket-book."},
             "question": "What did the cabman point to?", "answer": "The empty shop window."}
CODE_SPEC = {"id": "toy-code", "kind": "code",
             "passage": {"start": "void last_function(int * p) {", "end": "}"},
             "question": "What does last_function do?", "answer": "Sets *p to zero."}
TOY_LENGTHS = (400, 2048, 6000)


class ThePreTokenizerIsLlamaCppsQwen35Split(unittest.TestCase):
    """Pieces of unicode_regex_split_custom_qwen35 at a274a3948, by its rules."""

    def test_pieces(self):
        cases = {
            "Hello there, how's it going?": ["Hello", " there", ",", " how", "'s", " it", " going", "?"],
            "    return x;\n": ["   ", " return", " x", ";\n"],
            "a\n\n  b": ["a", "\n\n", " ", " b"],
            "x  ": ["x", "  "],
            "123": ["1", "2", "3"],
            "It\u2019s": ["It", "\u2019s"],
            "I'LL": ["I", "'LL"],
            "a\t\tb": ["a", "\t", "\tb"],
            "end. ": ["end", ".", " "],
            " (x)": [" (", "x", ")"],
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual(G.pretokenize(text), want)

    def test_pieces_cover_the_text(self):
        t = toy_book(40) + toy_code(20)
        self.assertEqual("".join(G.pretokenize(t)), t)

    def test_a_non_blank_line_start_is_a_boundary(self):
        # what select() relies on to add counts: the pieces from a line start
        # are the same whether or not the text before it is there
        head = G.pretokenize(G.INTRO + "\n\n")
        for t, kind in ((toy_code(30), "code"), (toy_book(60), "book")):
            pieces, at = [], 0
            for piece in G.pretokenize(t):
                pieces.append((at, piece))
                at += len(piece)
            starts = {a for a, _ in pieces}
            for c in G.cut_points(t, kind, len(t)):
                with self.subTest(kind=kind, cut=c):
                    self.assertIn(c, starts)
                    self.assertEqual(G.pretokenize(G.INTRO + "\n\n" + t[c:]),
                                     head + [p for a, p in pieces if a >= c])


class TheToyTokenizerCountsBytes(unittest.TestCase):
    def test_count(self):
        tok = toy_tokenizer()
        for text in ("plain", "\u2019 quote", G.render_chat("S", "U \u2014 v", "off")):
            self.assertEqual(tok.count(text), toy_count(text))

    def test_specials_are_single_tokens_and_split_first(self):
        tok = toy_tokenizer()
        ids = tok.encode("a<|im_start|>b<think>")
        self.assertEqual(ids, [tok.vocab["a"], tok.vocab["<|im_start|>"], tok.vocab["b"], tok.vocab["<think>"]])

    def test_piece_counts_refuses_a_special_string(self):
        with self.assertRaises(ValueError):
            toy_tokenizer().piece_counts("text with <think> in it")


class TheServerSplitIsTheUpdateSlotsLoop(unittest.TestCase):
    def test_a_logged_mt_bench_request(self):
        # results/e1_20261207_065552, task 140: task.n_tokens = 55, batches
        # started at 0, 24 and 51
        self.assertEqual(G.server_batches(55, 24), [24, 27, 4])

    def test_long_prompt(self):
        b = G.server_batches(130045, 24)
        self.assertEqual(sum(b), 130045)
        self.assertEqual(b[0], 24)
        self.assertEqual(b[-2:], [512, 4])
        self.assertTrue(all(x <= G.N_BATCH for x in b))
        self.assertEqual(b[1:-3], [2048] * len(b[1:-3]))

    def test_closed_form(self):
        for u in (24, 30):
            for n in range(u + 517, u + 517 + 2 * G.N_BATCH + 3):
                with self.subTest(n=n, u=u):
                    parts = G.partial_ubatches(n, u)
                    tail = G.last_batch_tail(n, u)
                    self.assertEqual(parts, [u] + ([tail] if tail != G.N_UBATCH else []) + [4])

    def test_the_loop_is_the_one_it_replaced(self):
        # server_batches tested `any(n == pos + o for o in offsets)` before this change; the reference
        # below keeps that test as a plain loop, over every n up to a few batches and the edge cases
        def reference(n, user_start, n_batch=G.N_BATCH, n_ubatch=G.N_UBATCH):
            offsets = [min(n_batch, o) for o in (4 + n_ubatch, 4)]
            out, pos = [], 0
            while pos < n:
                start = pos
                while pos < n and pos - start < n_batch:
                    pos += 1
                    if pos == user_start:
                        break
                    hit = False
                    for o in offsets:
                        if n == pos + o:
                            hit = True
                    if hit:
                        break
                out.append(pos - start)
            return out
        for u in (0, 1, 24, 30, 600):
            for n in list(range(1, 3 * G.N_BATCH + 40)) + [65536, 105472, 113664]:
                with self.subTest(n=n, u=u):
                    self.assertEqual(G.server_batches(n, u), reference(n, u))
        for n_batch, n_ubatch in ((128, 128), (512, 128), (4, 4), (2, 512)):
            for n in range(1, 700):
                with self.subTest(n=n, n_batch=n_batch, n_ubatch=n_ubatch):
                    self.assertEqual(G.server_batches(n, 24, n_batch, n_ubatch),
                                     reference(n, 24, n_batch, n_ubatch))

    def test_ubatches(self):
        self.assertEqual(G.ubatches([24, 2048, 1300, 512, 4]), [24, 512, 512, 512, 512, 512, 512, 276, 512, 4])

    def test_avoid_is_inclusive(self):
        self.assertTrue(G.in_avoid(160) and G.in_avoid(230))
        self.assertFalse(G.in_avoid(159) or G.in_avoid(231))


def _select(spec, text, lengths=TOY_LENGTHS):
    tok = toy_tokenizer()
    doc, q = G.document(spec, text)
    return tok, doc, q, G.select(tok, doc, q, spec["kind"], spec["question"], lengths)


class TheExcerptIsCutAtAParagraphOrLine(unittest.TestCase):
    def test_book_cuts_are_paragraph_starts(self):
        tok, doc, q, sel = _select(BOOK_SPEC, toy_book())
        for length, s in sel.items():
            c = s["start"]
            with self.subTest(length=length):
                self.assertLessEqual(c, q)
                self.assertTrue(c == 0 or doc[c - 2:c] == "\n\n", repr(doc[c - 5:c + 5]))
                self.assertNotIn(doc[c], " \n")
                self.assertNotEqual(doc[c], " ")

    def test_book_cut_may_be_an_indented_paragraph_only_after_a_blank_line(self):
        doc = "a\n\n    b\nc\n\nd"
        self.assertEqual(G.cut_points(doc, "book", len(doc)), [0, 3, 12])
        self.assertEqual(G.cut_points(doc, "code", len(doc)), [0, 3, 9, 12])
        self.assertEqual(G.cut_points(doc, "code", 9), [0, 3, 9])

    def test_code_cuts_are_non_blank_line_starts(self):
        tok, doc, q, sel = _select(CODE_SPEC, toy_code())
        for s in sel.values():
            c = s["start"]
            self.assertTrue(c == 0 or doc[c - 1] == "\n")
            self.assertNotEqual(doc[c], "\n")

    def test_the_cut_is_the_longest_that_fits(self):
        for spec, text in ((BOOK_SPEC, toy_book()), (CODE_SPEC, toy_code())):
            tok, doc, q, sel = _select(spec, text)
            cuts = G.cut_points(doc, spec["kind"], q)
            for length, s in sel.items():
                with self.subTest(doc=spec["id"], length=length):
                    for m in G.THINK_MODES:
                        user = G.user_message(doc[s["start"]:], spec["question"])
                        n = toy_count(G.render_chat(G.SYSTEM, user, m))
                        self.assertEqual(n, s["n_tokens"][m])
                        self.assertLessEqual(n, length)
                    k = cuts.index(s["start"])
                    self.assertGreater(k, 0)
                    earlier = G.user_message(doc[cuts[k - 1]:], spec["question"])
                    self.assertGreater(toy_count(G.render_chat(G.SYSTEM, earlier, "off")), length)


class EveryLengthEndsWithTheSamePassage(unittest.TestCase):
    def test_end_anchor(self):
        for spec, text in ((BOOK_SPEC, toy_book()), (CODE_SPEC, toy_code())):
            tok, doc, q, sel = _select(spec, text)
            passage = doc[q:]
            self.assertTrue(passage.startswith(spec["passage"]["start"]))
            self.assertTrue(passage.endswith(spec["passage"]["end"]))
            self.assertNotIn("after", passage)
            tail = G.user_message(passage, spec["question"])[len(G.INTRO) + 2:]
            ids = []
            for length, s in sel.items():
                user = G.user_message(doc[s["start"]:], spec["question"])
                self.assertTrue(user.endswith(tail))
                text = G.render_chat(G.SYSTEM, user, "on")
                ids.append(tok.encode(text)[-s["anchored_tokens"]["on"]:])
            self.assertTrue(all(x == ids[0] for x in ids))
            self.assertEqual(len(ids[0]), toy_count(tail + "<|im_end|>\n<|im_start|>assistant\n<think>"))

    def test_text_after_the_passage_is_dropped(self):
        doc, q = G.document(BOOK_SPEC, toy_book())
        self.assertTrue(doc.endswith(BOOK_SPEC["passage"]["end"]))
        self.assertNotIn("Text after the passage", doc)

    def test_passage_start_must_be_unique(self):
        text = toy_book() + "\n\n" + BOOK_SPEC["passage"]["start"]
        with self.assertRaises(SystemExit):
            G.document(BOOK_SPEC, text)

    def test_passage_end_must_follow_its_start(self):
        spec = dict(BOOK_SPEC, passage={"start": BOOK_SPEC["passage"]["start"], "end": "Line 3.0 of the "
                                        "book, with words and a comma, it\u2019s said."})
        with self.assertRaises(SystemExit):
            G.document(spec, toy_book())


class NoPartialUbatchFallsInTheHangRange(unittest.TestCase):
    def test_selected_prompts_avoid_the_range(self):
        for spec, text in ((BOOK_SPEC, toy_book()), (CODE_SPEC, toy_code())):
            tok, doc, q, sel = _select(spec, text)
            for s in sel.values():
                for m in G.THINK_MODES:
                    self.assertEqual(s["partial_ubatches"][m],
                                     G.partial_ubatches(s["n_tokens"][m], s["user_start"][m]))
                    self.assertFalse(any(G.in_avoid(t) for t in s["partial_ubatches"][m]))

    def test_a_cut_whose_tail_is_in_the_range_is_skipped(self):
        tok, doc, q, free = _select(CODE_SPEC, toy_code(), lengths=(6000,))
        t = G.last_batch_tail(free[6000]["n_tokens"]["on"], free[6000]["user_start"]["on"])
        self.assertEqual(free[6000]["skipped_for_avoid"], [])
        with mock.patch.object(G, "AVOID", (t - 2, t + 2)):
            tok, doc, q, sel = _select(CODE_SPEC, toy_code(), lengths=(6000,))
        s = sel[6000]
        self.assertEqual(s["skipped_for_avoid"][0], free[6000]["n_tokens"]["on"])
        self.assertLess(s["n_tokens"]["on"], free[6000]["n_tokens"]["on"])
        for m in G.THINK_MODES:
            self.assertFalse(any(t - 2 <= x <= t + 2 for x in s["partial_ubatches"][m]))

    def test_a_document_too_short_fails(self):
        with self.assertRaises(SystemExit):
            _select(BOOK_SPEC, toy_book(20), lengths=(6000,))


def _toy_build(out=None):
    tok = toy_tokenizer()
    sources = {"llama_cpp_commit": "0" * 40, "documents": [BOOK_SPEC, CODE_SPEC]}
    texts = {"toy-book": toy_book(), "toy-code": toy_code()}
    return G.build(tok, sources, texts, out, TOY_LENGTHS)


class TheManifestCheckFindsAnyDifference(unittest.TestCase):
    def test_same_build_same_manifest(self):
        a, b = _toy_build(), _toy_build()
        self.assertEqual(G.manifest_bytes(a), G.manifest_bytes(b))
        self.assertEqual(G.compare_manifests(a, b), [])
        self.assertEqual(len(a["prompts"]), 2 * len(TOY_LENGTHS))

    def test_a_changed_prompt_is_reported(self):
        a = _toy_build()
        b = json.loads(G.manifest_bytes(a))
        b["prompts"][3]["user_sha256"] = "0" * 64
        d = G.compare_manifests(a, b)
        self.assertEqual(len(d), 1)
        self.assertIn("user_sha256", d[0])

    def test_a_changed_setting_is_reported(self):
        a = _toy_build()
        b = json.loads(G.manifest_bytes(a))
        b["avoid_partial_ubatch"] = [150, 230]
        self.assertEqual(len(G.compare_manifests(a, b)), 1)
        c = json.loads(G.manifest_bytes(a))
        del c["prompts"][0]
        self.assertEqual(len(G.compare_manifests(a, c)), 1)

    def test_built_files_are_checked_against_the_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            man = _toy_build(out)
            self.assertEqual(G.built_file_diffs(man, out), [])
            f = out / man["prompts"][0]["file"]
            f.write_bytes(f.read_bytes().replace(b"cabman", b"cabmen"))
            self.assertEqual(len(G.built_file_diffs(man, out)), 1)
            f.unlink()
            self.assertEqual(G.built_file_diffs(man, out), [])

    def test_a_prompt_file_holds_what_the_runner_sends(self):
        with tempfile.TemporaryDirectory() as d:
            man = _toy_build(Path(d))
            p = man["prompts"][0]
            obj = json.loads((Path(d) / p["file"]).read_text(encoding="utf-8"))
            self.assertEqual(obj["system"], G.SYSTEM)
            self.assertEqual(hashlib.sha256(obj["user"].encode()).hexdigest(), p["user_sha256"])
            self.assertEqual(obj["n_tokens"], p["n_tokens"])


GUTENBERG = ("\ufeffThe Project Gutenberg eBook of X\r\n\r\nheader text\r\n"
             "*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n\r\n\r\n"
             "CHAPTER I.\r\n\r\nFirst line.\r\n  indented\r\n\r\n"
             "*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\n\r\nlicence text\r\n")


class GutenbergHeaderAndFooterAreStripped(unittest.TestCase):
    def test_body(self):
        self.assertEqual(G.gutenberg_body(GUTENBERG.encode("utf-8")),
                         "CHAPTER I.\n\nFirst line.\n  indented")

    def test_a_bom_before_the_start_marker(self):
        raw = "\ufeff*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\nBody.\r\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\n"
        try:
            body = G.gutenberg_body(raw.encode("utf-8"))
        except ValueError as e:
            self.fail(f"the marker after the BOM was not found: {e}")
        self.assertEqual(body, "Body.")

    def test_markers_are_required(self):
        with self.assertRaises(ValueError):
            G.gutenberg_body(GUTENBERG.replace("*** END", "*** FIN").encode())
        with self.assertRaises(ValueError):
            G.gutenberg_body((GUTENBERG + GUTENBERG).encode())


class SourcesArePinnedAndNeverFetchedHere(unittest.TestCase):
    def test_cached_book_with_the_pinned_hash(self):
        raw = GUTENBERG.encode("utf-8")
        spec = {"ebook": 1, "url": "https://example.invalid/pg1.txt",
                "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "pg1.txt").write_bytes(raw)
            self.assertEqual(G.fetch_book(spec, Path(d), offline=False), raw)
            (Path(d) / "pg1.txt").write_bytes(raw + b"x")
            with self.assertRaises(SystemExit):
                G.fetch_book(spec, Path(d), offline=False)
            (Path(d) / "pg1.txt").unlink()
            with self.assertRaises(SystemExit):
                G.fetch_book(spec, Path(d), offline=True)

    def test_a_download_with_another_hash_is_refused(self):
        spec = {"ebook": 2, "url": "https://example.invalid/pg2.txt", "sha256": "0" * 64, "bytes": 1}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(G, "_urlopen", return_value=b"changed upstream"):
            with self.assertRaises(SystemExit):
                G.fetch_book(spec, Path(d), offline=False)
            self.assertFalse((Path(d) / "pg2.txt").exists())

    def test_code_file_offline_without_the_clone(self):
        e = {"path": "x.cpp", "blob": "0" * 40, "sha256": "0" * 64}
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                G.code_file("0" * 40, e, Path(d), offline=True)

    def test_code_file_checks_the_blob(self):
        body = b"int main() {}\n"
        e = {"path": "x.cpp", "blob": G.git_blob_sha(body), "sha256": hashlib.sha256(body).hexdigest()}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(G, "_urlopen", return_value=body):
            self.assertEqual(G.code_file("0" * 40, e, Path(d), offline=False), body)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(G, "_urlopen", return_value=body + b" "):
            with self.assertRaises(SystemExit):
                G.code_file("0" * 40, e, Path(d), offline=False)

    def test_git_blob_sha(self):
        # `printf 'hello\n' | git hash-object --stdin`
        self.assertEqual(G.git_blob_sha(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a")

    def test_the_committed_pins(self):
        src = G.load_sources()
        docs = src["documents"]
        self.assertEqual([d["kind"] for d in docs].count("book"), 4)
        self.assertEqual([d["kind"] for d in docs].count("code"), 4)
        self.assertEqual(len({d["id"] for d in docs}), 8)
        hexd = set("0123456789abcdef")
        for d in docs:
            with self.subTest(doc=d["id"]):
                self.assertTrue(d["question"].strip() and d["answer"].strip())
                self.assertTrue(d["passage"]["start"].strip() and d["passage"]["end"].strip())
                if d["kind"] == "book":
                    self.assertEqual(d["url"], f"https://www.gutenberg.org/cache/epub/{d['ebook']}/pg{d['ebook']}.txt")
                    self.assertTrue(len(d["sha256"]) == 64 and set(d["sha256"]) <= hexd)
                else:
                    self.assertEqual(d["commit"], src["llama_cpp_commit"])
                    for f in d["files"]:
                        self.assertTrue(len(f["blob"]) == 40 and set(f["blob"]) <= hexd)
                        self.assertTrue(len(f["sha256"]) == 64 and set(f["sha256"]) <= hexd)
        self.assertTrue(src["llama_cpp_commit"].startswith("a274a3948"))


class TheCommittedManifestKeepsItsRules(unittest.TestCase):
    """bench/g_prompts_manifest.json read against what build() promises; the
    bytes themselves are `g_prompts.py check`'s, with the GGUF."""

    @classmethod
    def setUpClass(cls):
        cls.man = json.loads(G.MANIFEST.read_text(encoding="utf-8"))
        cls.src = G.load_sources()

    def test_every_document_and_length(self):
        got = {(p["doc"], p["length"]) for p in self.man["prompts"]}
        want = {(d["id"], L) for d in self.src["documents"] for L in G.LENGTHS}
        self.assertEqual(got, want)
        self.assertEqual(self.man["lengths"], list(G.LENGTHS))
        self.assertEqual(self.man["tokenizer_identity"], self.src["tokenizer_identity"])
        self.assertEqual(self.man["avoid_partial_ubatch"], list(G.AVOID))
        self.assertEqual(self.man["system"], G.SYSTEM)

    def test_fits_and_avoids(self):
        for p in self.man["prompts"]:
            for m in G.THINK_MODES:
                with self.subTest(doc=p["doc"], length=p["length"], mode=m):
                    n = p["n_tokens"][m]
                    self.assertLessEqual(n, p["length"])
                    self.assertLess(p["length"] - n, G.N_UBATCH)
                    self.assertEqual(p["partial_ubatches"][m], G.partial_ubatches(n, p["user_start"][m]))
                    self.assertFalse(any(G.in_avoid(t) for t in p["partial_ubatches"][m]))
                    self.assertEqual(p["user_start"][m], 24)

    def test_anchored_tail_is_one_sequence_per_document(self):
        for d in self.src["documents"]:
            ps = [p for p in self.man["prompts"] if p["doc"] == d["id"]]
            for m in G.THINK_MODES:
                self.assertEqual(len({p["anchored_ids_sha256"][m] for p in ps}), 1)
                self.assertEqual(len({p["anchored_tokens"][m] for p in ps}), 1)
                passage = self.man["documents"][d["id"]]["passage_tokens"]
                self.assertGreater(ps[0]["anchored_tokens"][m], passage)
            starts = [p["start_char"] for p in sorted(ps, key=lambda p: p["length"])]
            self.assertEqual(starts, sorted(starts, reverse=True))
            self.assertLessEqual(starts[0], self.man["documents"][d["id"]]["passage_start_char"])

    def test_passages_are_about_600_tokens(self):
        for k, d in self.man["documents"].items():
            self.assertTrue(550 <= d["passage_tokens"] <= 700, (k, d["passage_tokens"]))

    def test_totals(self):
        for m in G.THINK_MODES:
            self.assertEqual(self.man["total_prompt_tokens"][m],
                             sum(p["n_tokens"][m] for p in self.man["prompts"]))


class TheFallbackContextsHaveTheirOwnFiles(unittest.TestCase):
    """The memory fallback (PREREGISTRATION.md, Phase G): -c 122880 with a top
    level of 121,856, then -c 114688 with 113,664, and Phase J's -c 106496 with
    105,472, each with a manifest and prompt files of its own, the registered
    ones left as they are."""

    def test_the_levels_and_files_of_each_context(self):
        self.assertEqual(G.FALLBACK_TOPS, {122880: 121856, 114688: 113664, 106496: 105472})
        self.assertEqual(G.lengths_for(131072), G.LENGTHS)
        self.assertEqual(G.manifest_path(131072), G.MANIFEST)
        self.assertEqual(G.prompts_dir(131072), G.BUILD / "prompts")
        for ctx, top in ((122880, 121856), (114688, 113664), (106496, 105472)):
            self.assertEqual(G.lengths_for(ctx), (1024, 16384, 65536, top))
            self.assertEqual(top, ctx - 1024)
            self.assertEqual(G.manifest_path(ctx), ROOT / "bench" / f"g_prompts_manifest_{ctx}.json")
            self.assertEqual(G.prompts_dir(ctx), G.BUILD / f"prompts_{ctx}")
        for bad in (65536, 131071, 0):
            with self.assertRaises(SystemExit):
                G.lengths_for(bad)
            with self.assertRaises(SystemExit):
                G.manifest_path(bad)

    def test_the_committed_fallback_manifests_keep_the_registered_prompts_below_the_top(self):
        reg = json.loads(G.MANIFEST.read_text(encoding="utf-8"))
        by = {(p["doc"], p["length"]): p for p in reg["prompts"]}
        src = G.load_sources()
        for ctx in G.FALLBACK_TOPS:
            with self.subTest(ctx=ctx):
                man = json.loads(G.manifest_path(ctx).read_text(encoding="utf-8"))
                self.assertEqual(man["lengths"], list(G.lengths_for(ctx)))
                self.assertEqual({(p["doc"], p["length"]) for p in man["prompts"]},
                                 {(d["id"], L) for d in src["documents"] for L in G.lengths_for(ctx)})
                self.assertEqual(G.fallback_diffs(reg, man), [])
                low = [p for p in man["prompts"] if p["length"] != man["lengths"][-1]]
                self.assertEqual(len(low), 24)
                for p in low:
                    self.assertEqual(p["file_sha256"], by[(p["doc"], p["length"])]["file_sha256"])
                for p in man["prompts"]:
                    for m in G.THINK_MODES:
                        n = p["n_tokens"][m]
                        self.assertLessEqual(n, p["length"])
                        self.assertEqual(p["partial_ubatches"][m], G.partial_ubatches(n, p["user_start"][m]))
                        self.assertFalse(any(G.in_avoid(t) for t in p["partial_ubatches"][m]))
                for m in G.THINK_MODES:
                    self.assertEqual(man["total_prompt_tokens"][m], sum(p["n_tokens"][m] for p in man["prompts"]))

    def test_a_fallback_manifest_that_changes_a_registered_prompt_is_caught(self):
        reg = json.loads(G.MANIFEST.read_text(encoding="utf-8"))
        man = json.loads(G.manifest_path(122880).read_text(encoding="utf-8"))
        self.assertEqual(G.fallback_diffs(reg, man), [])
        changed = json.loads(json.dumps(man))
        p = next(x for x in changed["prompts"] if x["length"] == 16384)
        p["file_sha256"] = "0" * 64
        self.assertEqual(G.fallback_diffs(reg, changed), [f"{p['doc']} 16384: not the registered manifest's prompt"])
        changed = dict(man, system="You are a different assistant.")
        self.assertEqual(G.fallback_diffs(reg, changed), ["system: the registered manifest's differs from this one's"])
        changed = dict(man, prompts=[x for x in man["prompts"] if (x["doc"], x["length"]) != (p["doc"], 1024)])
        self.assertEqual(G.fallback_diffs(reg, changed), [f"{p['doc']} 1024: not the registered manifest's prompt"])
        # the top level is the fallback's own: a change there is not this check's
        changed = json.loads(json.dumps(man))
        next(x for x in changed["prompts"] if x["length"] == 121856)["file_sha256"] = "0" * 64
        self.assertEqual(G.fallback_diffs(reg, changed), [])

    def toy(self, d: Path):
        tok = toy_tokenizer()
        src = {"tokenizer_identity": tok.identity(), "documents": [BOOK_SPEC], "llama_cpp_commit": "0" * 40}
        st = contextlib.ExitStack()
        for obj, name, val in ((G, "all_texts", mock.Mock(return_value={"toy-book": toy_book()})),
                               (G, "LENGTHS", TOY_LENGTHS), (G, "FALLBACK_TOPS", {9999: 5000}),
                               (G.Tokenizer, "from_gguf", mock.Mock(return_value=tok)),
                               (G, "template_matches", mock.Mock()), (G, "load_sources", mock.Mock(return_value=src)),
                               (G, "MANIFEST", d / "m.json")):
            st.enter_context(mock.patch.object(obj, name, val))
        st.enter_context(contextlib.redirect_stdout(io.StringIO()))
        return st

    def test_the_command_line_writes_and_checks_a_fallback_manifest_beside_the_registered(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with self.toy(d):
                self.assertEqual(G.main(["manifest", "--offline", "--ctx", "9999"]), 1)   # no registered manifest yet
                self.assertFalse((d / "m_9999.json").exists())
                self.assertEqual(G.main(["manifest", "--offline"]), 0)
                reg = (d / "m.json").read_bytes()
                self.assertEqual(G.main(["manifest", "--offline", "--ctx", "9999"]), 0)
                self.assertEqual((d / "m.json").read_bytes(), reg)
                fb = json.loads((d / "m_9999.json").read_text())
                self.assertEqual(fb["lengths"], [400, 2048, 5000])
                self.assertEqual(G.main(["build", "--offline", "--ctx", "9999", "--out", str(d / "p_9999")]), 0)
                self.assertEqual(sorted(f.name for f in (d / "p_9999").iterdir()),
                                 ["toy-book__2048.json", "toy-book__400.json", "toy-book__5000.json"])
                self.assertEqual(G.main(["check", "--offline", "--ctx", "9999", "--out", str(d / "p_9999")]), 0)
                # the registered manifest's prompt below the top changes: the fallback no longer matches it
                m = json.loads(reg)
                next(x for x in m["prompts"] if x["length"] == 2048)["start_line"] += 1
                (d / "m.json").write_text(json.dumps(m))
                self.assertEqual(G.main(["check", "--offline", "--ctx", "9999", "--out", str(d / "p_9999")]), 1)
                (d / "m_9999.json").unlink()
                self.assertEqual(G.main(["manifest", "--offline", "--ctx", "9999"]), 1)
                self.assertFalse((d / "m_9999.json").exists())


class TheTokenCheckReadsTheServerLog(unittest.TestCase):
    """tokcheck() against a synthetic run: passes when the log says what the
    tokenizer says, fails when it does not (both ways, so a pass means
    something)."""

    def _run(self, d: Path, n_logged: int, starts: list[int]):
        (d / "env.txt").write_text("BENCH_PROMPTS=mtbench40\nBENCH_THINK=on\n")
        (d / "arm").mkdir()
        (d / "arm" / "server_logs").mkdir()
        rec = {"rows": [{"tag": "mt81_writing", "usage": {"prompt_tokens": n_logged}}],
               "server_log": "server_logs/x.log"}
        (d / "arm" / "x__rep0.json").write_text(json.dumps(rec))
        lines = [f"0.1 I slot   operator(): id  0 | task 7 | new prompt, n_ctx_slot = 16384, n_keep = 0, "
                 f"task.n_tokens = {n_logged}"]
        lines += [f"0.2 I slot   operator(): id  0 | task 7 | cached n_tokens = {s}, memory_seq_rm [{s}, end)"
                  for s in starts]
        (d / "arm" / "server_logs" / "x.log").write_text("\n".join(lines) + "\n")

    def _expect(self, tok):
        text = G.render_chat(G.SYSTEM, G.mtbench40()["mt81_writing"], "on")
        n = tok.count(text)
        u = G.user_start(tok, "on")
        b = G.server_batches(n, u)
        return n, [0, b[0], b[0] + b[1]]

    def test_agreeing_log(self):
        tok = toy_tokenizer()
        n, starts = self._expect(tok)
        with tempfile.TemporaryDirectory() as d:
            self._run(Path(d), n, starts)
            self.assertEqual(G.tokcheck(tok, [Path(d)]), (1, []))

    def test_disagreeing_count(self):
        tok = toy_tokenizer()
        n, starts = self._expect(tok)
        with tempfile.TemporaryDirectory() as d:
            self._run(Path(d), n + 1, starts)
            checked, problems = G.tokcheck(tok, [Path(d)])
            self.assertEqual(checked, 1)
            self.assertTrue(any("counted" in p for p in problems))

    def test_disagreeing_batches(self):
        tok = toy_tokenizer()
        n, starts = self._expect(tok)
        with tempfile.TemporaryDirectory() as d:
            self._run(Path(d), n, [0, starts[2]])
            checked, problems = G.tokcheck(tok, [Path(d)])
            self.assertTrue(any("batch starts" in p for p in problems))


class TheTemplateIsWrittenOut(unittest.TestCase):
    """render_chat's exact text; `g_prompts.py` compares it with the GGUF's
    own template (template_matches) before every build."""

    def test_on(self):
        self.assertEqual(G.render_chat("S", "U", "on"),
                         "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                         "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
                         "<|im_start|>assistant\n<think>")

    def test_off(self):
        self.assertTrue(G.render_chat("S", "U", "off").endswith("<|im_start|>assistant\n<think></think>"))
        self.assertIn("Reasoning effort is set to off.", G.render_chat("S", "U", "off"))


class TheCommandLineFailsClosed(unittest.TestCase):
    def test_check_without_a_manifest(self):
        tok = toy_tokenizer()
        src = {"tokenizer_identity": tok.identity(), "documents": [], "llama_cpp_commit": "0" * 40}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(G.Tokenizer, "from_gguf", return_value=tok), \
                mock.patch.object(G, "template_matches"), \
                mock.patch.object(G, "load_sources", return_value=src), \
                mock.patch.object(G, "MANIFEST", Path(d) / "none.json"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(G.main(["check", "--offline", "--out", d]), 1)

    def test_check_against_a_different_manifest(self):
        tok = toy_tokenizer()
        src = {"tokenizer_identity": tok.identity(), "documents": [BOOK_SPEC], "llama_cpp_commit": "0" * 40}
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "m.json"
            with mock.patch.object(G, "all_texts", return_value={"toy-book": toy_book()}), \
                    mock.patch.object(G, "LENGTHS", TOY_LENGTHS), \
                    mock.patch.object(G.Tokenizer, "from_gguf", return_value=tok), \
                    mock.patch.object(G, "template_matches"), \
                    mock.patch.object(G, "load_sources", return_value=src), \
                    mock.patch.object(G, "MANIFEST", man), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(G.main(["manifest", "--offline"]), 0)
                self.assertEqual(G.main(["check", "--offline", "--out", d]), 0)
                m = json.loads(man.read_text())
                m["prompts"][0]["n_tokens"]["on"] += 1
                man.write_text(json.dumps(m))
                self.assertEqual(G.main(["check", "--offline", "--out", d]), 1)

    def test_a_different_tokenizer_is_refused(self):
        # a manifest the rebuild matches, so only the identity can fail it
        tok = toy_tokenizer()
        for identity, want in ((tok.identity(), 0), ("0" * 64, 1)):
            src = {"tokenizer_identity": identity, "documents": [], "llama_cpp_commit": "0" * 40}
            with tempfile.TemporaryDirectory() as d:
                man = Path(d) / "m.json"
                man.write_bytes(G.manifest_bytes(G.build(tok, src, {}, None)))
                with mock.patch.object(G.Tokenizer, "from_gguf", return_value=tok), \
                        mock.patch.object(G, "template_matches"), \
                        mock.patch.object(G, "load_sources", return_value=src), \
                        mock.patch.object(G, "MANIFEST", man), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(G.main(["check", "--offline", "--out", d]), want)


if __name__ == "__main__":
    unittest.main()
