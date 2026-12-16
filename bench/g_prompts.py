"""Phase G's long-context prompts: fetched, built and checked byte for byte.

    python3 bench/g_prompts.py fetch       download the four books, check sha256
    python3 bench/g_prompts.py build       write the 32 prompts to bench/g_build/prompts/
                                           and compare them with the manifest
    python3 bench/g_prompts.py check       rebuild, compare with the manifest and with
                                           any prompt files already built; exit 1 on a difference
    python3 bench/g_prompts.py manifest    rebuild and rewrite bench/g_prompts_manifest.json
    python3 bench/g_prompts.py tokcheck    count the mtbench40 prompts of the runs named in
                                           g_sources.json and compare with the server's
                                           task.n_tokens and batch starts in their logs
    python3 bench/g_prompts.py llamacheck  tokenize every built prompt with llama.cpp's own
                                           tokenizer (bench/g_tokenize.cpp, vocabulary only)
                                           and compare id for id
    --ctx 122880, 114688 or 106496 (build, check, manifest, llamacheck): the memory
    fallback's prompts, whose top level is 121,856, 113,664 or 105,472 (Phase J's
    fallback), in their own manifest
    (bench/g_prompts_manifest_<ctx>.json) and directory (bench/g_build/prompts_<ctx>/);
    the default, 131072, is the registered set above
    --offline never touches the network: the books must be in bench/g_build/sources/
    (or --cache) and the llama.cpp files in the local clone.

Eight documents (bench/g_sources.json): four novels from Project Gutenberg and
four concatenations of llama.cpp source files at a274a3948. Each ends with a
fixed passage of about 600 tokens and carries one fixed question about it. For
each length L in LENGTHS the prompt is the chat the runner sends, a system
message and one user message, and the user message holds the text that ends
with the passage, cut at its start at a paragraph start (books) or a non-blank
line (code): the longest such text that fits in L tokens with the chat template
applied, in both thinking modes, unless the ubatch rule below moves the cut
later. The passage, the question and everything after the cut are the same
bytes at every length, and so are their tokens.

A prompt file (bench/g_build/prompts/<doc>__<L>.json) holds `system` and `user`.
The counts assume the runner sends them as {"messages": [system, user]} to
/v1/chat/completions with --jinja, as bench/retest_runner.py does: `on` with no
chat_template_kwargs, `off` with {"enable_thinking": false}, which adds one
token. A prompt of L = 130048 leaves 1024 tokens of a 131072 context.

The memory fallback (PREREGISTRATION.md, Phase G, "Prompts" and "Load pilot
and positive control") runs every arm at -c 122880 with a top level of 121,856,
then at -c 114688 with 113,664; Phase J's at -c 106496 with 105,472. Its
prompts are built by this script with that length in place of 130,048: the 24
prompts at the three lower levels are the registered manifest's, entry for
entry, and `check`, `build` and `manifest` with --ctx compare them with it. Each context's manifest and prompt files are
its own, so the registered manifest stays as it is.

Tokens are counted with the target model's own tokenizer, read from the GGUF
(no weights are loaded, nothing touches the GPU): the vocabulary, the merges and
the pre-tokenizer that llama.cpp at a274a3948 uses for `tokenizer.ggml.pre =
qwen4` (LLAMA_VOCAB_PRE_TYPE_QWEN35 with ignore_merges, src/llama-vocab.cpp;
the split is src/unicode.cpp's unicode_regex_split_custom_qwen35), ported
here. `tokcheck` and `llamacheck` are the evidence that the port counts as the
server does.

The ubatch rule. llama-server at a274a3948 with the harness's defaults
(n_batch 2048, n_ubatch 512: bench/retest_runner.py passes no -b or -ub, and
the logs print those values) and a model whose memory needs context
checkpoints (Qwen4 does: the logs show `created context checkpoint`) splits a
prompt of N tokens into batches at the start of the last user message (U, the
template's tokens before `<|im_start|>user`, 24 here), at N - 516 and at N - 4
(tools/server/server-context.cpp, update_slots: "break at the last user
message" and checkpoint_offsets {4 + n_ubatch, 4}), and no batch is longer than
2048; llama_decode then cuts each batch into ubatches of 512. The partial
ubatches are therefore U, (N - 516 - U) mod 512 (the tail of the last batch
before the checkpoint split, none when it divides) and 4. The splits at U and
N - 4 are in the run logs and tokcheck compares them; the split at N - 516 and
the 2048-token batches are read from the code, as no logged prompt was long
enough to show them. A GPU hang on this host has coincided with prefill chunks
of 165 to 220 tokens, so no partial ubatch of any prompt may fall in AVOID
(160 to 230 tokens). This holds for a fresh prompt (cache_prompt off, as the
runs set it): a prompt that reuses a cached prefix starts its batches elsewhere.

Python 3 standard library, plus llama.cpp's gguf-py (and numpy) to read the
GGUF and jinja2 to render the GGUF's template once as a check on render_chat.
Deterministic: no clock, no randomness, sorted output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "bench" / "g_sources.json"
MANIFEST = ROOT / "bench" / "g_prompts_manifest.json"
BUILD = ROOT / "bench" / "g_build"

LENGTHS = (1024, 16384, 65536, 130048)
CTX = 131072  # the -c of LENGTHS's top level, the registered one
# the memory fallback: -c and its top level, 1,024 under it; the levels below
# the top are LENGTHS's
FALLBACK_TOPS = {122880: 121856, 114688: 113664, 106496: 105472}
N_BATCH = 2048
N_UBATCH = 512
# checkpoint_offsets at a274a3948: {4 + n_ubatch, 4}
CKPT_OFFSETS = (4 + N_UBATCH, 4)
AVOID = (160, 230)  # inclusive: no partial ubatch of this many tokens
SYSTEM = "You are a helpful assistant."  # the runner's, for every MT-Bench prompt
INTRO = ("Below is an excerpt from a longer text. Read it, then answer the "
         "question that follows it.")
USER_AGENT = "g-prompts-fetch/1"


# --------------------------------------------------------------------------
# where things are

def main_checkout() -> Path:
    """The repository's main checkout: ROOT itself, or the one a worktree
    belongs to. llama.cpp/ and models/ are gitignored and live there."""
    if (ROOT / "llama.cpp").is_dir():
        return ROOT
    try:
        common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ROOT
    return (ROOT / common).resolve().parent


def default_gguf() -> Path:
    return (main_checkout() / "models" / "UD-IQ4_XS"
            / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")


def default_llama_cpp() -> Path:
    return main_checkout() / "llama.cpp"


def lengths_for(ctx: int) -> tuple[int, ...]:
    """The levels of a run at -c ctx: LENGTHS, or the fallback's top level in
    place of LENGTHS's."""
    if ctx == CTX:
        return LENGTHS
    if ctx not in FALLBACK_TOPS:
        raise SystemExit(f"-c {ctx} is not {CTX} or one of the fallback's {', '.join(map(str, FALLBACK_TOPS))}")
    return (*LENGTHS[:-1], FALLBACK_TOPS[ctx])


def manifest_path(ctx: int) -> Path:
    """The manifest of a run at -c ctx: the registered one, or the fallback's own
    file beside it."""
    lengths_for(ctx)
    return MANIFEST if ctx == CTX else MANIFEST.with_name(f"{MANIFEST.stem}_{ctx}{MANIFEST.suffix}")


def prompts_dir(ctx: int) -> Path:
    """Where the prompt files of a run at -c ctx are built."""
    lengths_for(ctx)
    return BUILD / "prompts" if ctx == CTX else BUILD / f"prompts_{ctx}"


# --------------------------------------------------------------------------
# tokenizer: llama.cpp's BPE for tokenizer.ggml.pre = qwen4, ported
#
# This part follows llama.cpp's code (src/llama-vocab.cpp, src/unicode.cpp and
# src/unicode-data.cpp at a274a3948), which is under the MIT License:
# Copyright (c) 2023-2026 The ggml authors. The licence's full text is in
# LICENSES/llama.cpp-MIT.txt.

# llama.cpp's \s (src/unicode-data.cpp, unicode_set_whitespace)
WHITESPACE = frozenset(map(chr, (
    0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680,
    *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000)))

TOKEN_TYPE_NORMAL, TOKEN_TYPE_UNKNOWN, TOKEN_TYPE_CONTROL, TOKEN_TYPE_USER_DEFINED = 1, 2, 3, 4


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte-level map (llama.cpp unicode_byte_to_utf8_map)."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENC = _bytes_to_unicode()

# flags per code point: L, M, N, whitespace. Categories come from Python's
# unicodedata; llama.cpp has its own tables, which can differ only for code
# points assigned in a different Unicode version. `charset_ok` refuses text
# outside the range both are known to agree on for this material.
_L, _M, _N, _W = 1, 2, 4, 8
_flag_cache: dict[str, int] = {}


def _flags(c: str) -> int:
    f = _flag_cache.get(c)
    if f is None:
        cat = unicodedata.category(c)
        f = ((_L if cat[0] == "L" else 0) | (_M if cat[0] == "M" else 0)
             | (_N if cat[0] == "N" else 0) | (_W if c in WHITESPACE else 0))
        _flag_cache[c] = f
    return f


def pretokenize(text: str) -> list[str]:
    """unicode_regex_split_custom_qwen35 (src/unicode.cpp at a274a3948), one
    fragment. The regex it implements:
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|
     ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
    Ported statement by statement, quirks included; returns the pieces."""
    n = len(text)
    out: list[str] = []
    prev = 0
    pos = 0

    def fl(i: int) -> int:  # flags, 0 out of range (unicode_cpt_flags{})
        return _flags(text[i]) if 0 <= i < n else 0

    def inr(i: int) -> bool:
        return 0 <= i < n

    while pos < n:
        c = text[pos]
        f = _flags(c)
        # (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == "'" and pos + 1 < n:
            c1 = text[pos + 1].lower()
            if c1 in ("s", "t", "m", "d"):
                pos += 2
                out.append(text[prev:pos])
                prev = pos
                continue
            if pos + 2 < n:
                c2 = text[pos + 2].lower()
                if (c1, c2) in (("r", "e"), ("v", "e"), ("l", "l")):
                    pos += 3
                    out.append(text[prev:pos])
                    prev = pos
                    continue
        # [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if not (c == "\r" or c == "\n" or f & _N):
            if f & (_L | _M) or fl(pos + 1) & (_L | _M):
                pos += 1
                while fl(pos) & (_L | _M):
                    pos += 1
                out.append(text[prev:pos])
                prev = pos
                continue
        # \p{N}
        if f & _N:
            pos += 1
            out.append(text[prev:pos])
            prev = pos
            continue
        # <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        # (the C++ tests the current code point's flags for "in range", which
        # always holds; a lone trailing space therefore comes out here as " ")
        f2 = fl(pos + 1) if c == " " else f
        if not (f2 & (_W | _L | _M | _N)):
            pos += c == " "
            while inr(pos) and not (fl(pos) & (_W | _L | _M | _N)):
                pos += 1
            while inr(pos) and text[pos] in "\r\n":
                pos += 1
            out.append(text[prev:pos])
            prev = pos
            continue
        nws = 0
        last_rn = 0
        while fl(pos + nws) & _W:
            if text[pos + nws] in "\r\n":
                last_rn = pos + nws + 1
            nws += 1
        # \s*[\r\n]+
        if last_rn > 0:
            pos = last_rn
            out.append(text[prev:pos])
            prev = pos
            continue
        # \s+(?!\S)
        if nws > 1 and inr(pos + nws):
            pos += nws - 1
            out.append(text[prev:pos])
            prev = pos
            continue
        # \s+
        if nws > 0:
            pos += nws
            out.append(text[prev:pos])
            prev = pos
            continue
        pos += 1
        out.append(text[prev:pos])
        prev = pos
    return out


class Tokenizer:
    """The GGUF's vocabulary and merges with llama.cpp's BPE session
    (llm_tokenizer_bpe_session::tokenize): special tokens first (all control,
    user-defined and unknown tokens, longest first, as tokenize() with
    parse_special=true, which the server uses for a chat prompt), the qwen35
    split on each text fragment, then per piece: the whole piece if it is in the
    vocabulary (ignore_merges, set for `qwen4`), otherwise byte-level BPE by
    merge rank, leftmost first on a tie."""

    def __init__(self, tokens: list[str], types: list[int], merges: list[str],
                 pre: str, add_bos: bool, chat_template: str):
        if pre != "qwen4":
            raise SystemExit(f"tokenizer.ggml.pre is {pre!r}; this port is for 'qwen4'")
        if add_bos:
            raise SystemExit("tokenizer.ggml.add_bos_token is set; this port assumes it is not")
        self.tokens, self.types, self.merges = tokens, types, merges
        self.pre, self.add_bos, self.chat_template = pre, add_bos, chat_template
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.ranks = {}
        for i, m in enumerate(merges):
            a, b = m.split(" ", 1)
            self.ranks[(a, b)] = i
        special = [i for i, t in enumerate(types)
                   if t in (TOKEN_TYPE_CONTROL, TOKEN_TYPE_USER_DEFINED, TOKEN_TYPE_UNKNOWN)]
        # llama.cpp sorts by text length, longest first (std::sort, not stable;
        # equal lengths never overlap in the strings this material contains)
        special.sort(key=lambda i: (-len(tokens[i].encode("utf-8")), i))
        self.special = [(tokens[i], i) for i in special]
        self._cache: dict[str, tuple[int, ...]] = {}

    @classmethod
    def from_gguf(cls, path: Path, llama_cpp: Path | None = None) -> "Tokenizer":
        sys.path.insert(0, str((llama_cpp or default_llama_cpp()) / "gguf-py"))
        try:
            import gguf  # type: ignore
        except ImportError as e:
            raise SystemExit(f"cannot import gguf-py from {llama_cpp or default_llama_cpp()}: {e}")
        r = gguf.GGUFReader(str(path))

        def get(k):
            f = r.fields.get(k)
            return None if f is None else f.contents()
        return cls(tokens=list(get("tokenizer.ggml.tokens")),
                   types=[int(x) for x in get("tokenizer.ggml.token_type")],
                   merges=list(get("tokenizer.ggml.merges")),
                   pre=get("tokenizer.ggml.pre"),
                   add_bos=bool(get("tokenizer.ggml.add_bos_token")),
                   chat_template=get("tokenizer.chat_template"))

    def identity(self) -> str:
        """sha256 over what decides a count: vocabulary, types, merges,
        pre-tokenizer name, add_bos and the chat template."""
        h = hashlib.sha256()
        for part in (self.tokens, self.types, self.merges,
                     [self.pre, str(self.add_bos), self.chat_template]):
            h.update(json.dumps(part, ensure_ascii=False).encode("utf-8"))
            h.update(b"\0")
        return h.hexdigest()

    def _bpe(self, piece: str) -> tuple[int, ...]:
        hit = self._cache.get(piece)
        if hit is not None:
            return hit
        word = "".join(BYTE_ENC[b] for b in piece.encode("utf-8"))
        tid = self.vocab.get(word)
        if tid is not None:  # ignore_merges
            ids: tuple[int, ...] = (tid,)
        else:
            syms = list(word)
            ranks = self.ranks
            while len(syms) > 1:
                best, at = None, -1
                for i in range(len(syms) - 1):
                    r = ranks.get((syms[i], syms[i + 1]))
                    if r is not None and (best is None or r < best):
                        best, at = r, i
                if best is None:
                    break
                syms[at:at + 2] = [syms[at] + syms[at + 1]]
            out = []
            for s in syms:
                t = self.vocab.get(s)
                if t is not None:
                    out.append(t)
                else:  # llama.cpp falls back to one token per byte
                    out.extend(self.vocab[ch] for ch in s)
            ids = tuple(out)
        self._cache[piece] = ids
        return ids

    def fragments(self, text: str) -> list[tuple[bool, str]]:
        """Split on special tokens: [(is_special, text)], in order."""
        frags: list[tuple[bool, str]] = [(False, text)]
        for st, _ in self.special:
            if st not in text:
                continue
            nxt: list[tuple[bool, str]] = []
            for sp, t in frags:
                if sp or st not in t:
                    nxt.append((sp, t))
                    continue
                parts = t.split(st)
                for k, p in enumerate(parts):
                    if k:
                        nxt.append((True, st))
                    if p:
                        nxt.append((False, p))
            frags = nxt
        return frags

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for sp, t in self.fragments(text):
            if sp:
                ids.append(self.vocab[t])
            else:
                for piece in pretokenize(t):
                    ids.extend(self._bpe(piece))
        return ids

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def piece_counts(self, text: str) -> tuple[list[int], list[int]]:
        """Pre-token start offsets (code points) and token counts, for text
        that holds no special-token string."""
        if any(st in text for st, _ in self.special):
            raise ValueError("text holds a special-token string")
        starts, counts = [], []
        at = 0
        for piece in pretokenize(text):
            starts.append(at)
            counts.append(len(self._bpe(piece)))
            at += len(piece)
        return starts, counts


# --------------------------------------------------------------------------
# chat template

THINK_MODES = ("on", "off")


def render_chat(system: str, user: str, think: str) -> str:
    """The GGUF's chat template for [system, user] with add_generation_prompt,
    written out. `on` is no chat_template_kwargs (enable_thinking unset, effort
    'high'), what the runner sends with BENCH_THINK=on; `off` is
    {"enable_thinking": false}, effort 'off'. `template_matches` checks this
    against the template text itself, rendered with jinja2."""
    effort = {"on": "high", "off": "off"}[think]
    gen = "<|im_start|>assistant\n<think>" + ("</think>" if think == "off" else "")
    return ("<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n"
            "<|im_start|>system\n" + system + "<|im_end|>\n"
            "<|im_start|>user\n" + user + "<|im_end|>\n" + gen)


def render_chat_jinja(template: str, system: str, user: str, think: str) -> str:
    """The template itself, rendered with jinja2. Its `{% generation %}` blocks
    (a Hugging Face extension, only around assistant turns) are dropped to
    their contents; nothing here has an assistant turn."""
    import jinja2  # only for this check
    t = re.sub(r"{%-?\s*(end)?generation\s*-?%}", "", template)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise jinja2.TemplateError(msg)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)
    kw = {} if think == "on" else {"enable_thinking": False}
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return env.from_string(t).render(messages=msgs, add_generation_prompt=True, tools=None, **kw)


def template_matches(tok: Tokenizer) -> None:
    for think in THINK_MODES:
        a = render_chat("S", "U", think)
        b = render_chat_jinja(tok.chat_template, "S", "U", think)
        if a != b:
            raise SystemExit(f"render_chat differs from the GGUF's template (think={think}):\n{a!r}\n{b!r}")


def user_message(doc: str, question: str) -> str:
    return INTRO + "\n\n" + doc + "\n\nQuestion: " + question


def user_start(tok: "Tokenizer", think: str) -> int:
    """Tokens before `<|im_start|>user`: where the server starts the last user
    message's batch (24 in the run logs, both modes)."""
    return tok.count(render_chat(SYSTEM, "\0", think).split("<|im_start|>user")[0])


# --------------------------------------------------------------------------
# how llama-server cuts a prompt into batches and ubatches

def server_batches(n: int, user_start: int, n_batch: int = N_BATCH,
                   n_ubatch: int = N_UBATCH) -> list[int]:
    """Batch sizes, in order, for a fresh prompt of n tokens whose last user
    message starts at token user_start: update_slots' prompt loop at
    a274a3948 (tools/server/server-context.cpp) token by token, for a model
    that makes context checkpoints, one slot, nothing cached."""
    offsets = [min(n_batch, o) for o in (4 + n_ubatch, 4)]
    out = []
    pos = 0
    while pos < n:
        start = pos
        while pos < n and pos - start < n_batch:
            pos += 1
            if pos == user_start:
                break
            # n - pos in offsets, not any(... for o in offsets): a generator expression made
            # once per token here is where CPython 3.13.5 crashed (docs/python_segfault.md)
            if n - pos in offsets:
                break
        out.append(pos - start)
    return out


def ubatches(batches: list[int], n_ubatch: int = N_UBATCH) -> list[int]:
    """llama_decode's split of each batch into ubatches of n_ubatch, one
    sequence: full ones, then the remainder."""
    out = []
    for b in batches:
        out += [n_ubatch] * (b // n_ubatch) + ([b % n_ubatch] if b % n_ubatch else [])
    return out


def partial_ubatches(n: int, user_start: int) -> list[int]:
    return [u for u in ubatches(server_batches(n, user_start)) if u != N_UBATCH]


def last_batch_tail(n: int, user_start: int) -> int:
    """The closed form: the ubatch that ends at the n - 516 split,
    (n - 516 - U) mod 512, or 512 when that divides. Only for n - 516 > U."""
    r = (n - CKPT_OFFSETS[0] - user_start) % N_UBATCH
    return r or N_UBATCH


def in_avoid(k: int) -> bool:
    return AVOID[0] <= k <= AVOID[1]


# --------------------------------------------------------------------------
# sources

def load_sources(path: Path = SOURCES) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_blob_sha(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def _urlopen(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch_book(spec: dict, cache: Path, offline: bool) -> bytes:
    """The pinned bytes of one Gutenberg text: from the cache when they are
    there and match, otherwise downloaded and checked."""
    f = cache / f"pg{spec['ebook']}.txt"
    if f.exists():
        b = f.read_bytes()
        if sha256(b) == spec["sha256"]:
            return b
        raise SystemExit(f"{f}: sha256 {sha256(b)} is not the pinned {spec['sha256']}")
    if offline:
        raise SystemExit(f"{f} is missing and --offline was given; run `fetch` first")
    b = _urlopen(spec["url"])
    if sha256(b) != spec["sha256"]:
        raise SystemExit(
            f"{spec['url']}: sha256 {sha256(b)} ({len(b)} bytes) is not the pinned "
            f"{spec['sha256']} ({spec['bytes']} bytes). Project Gutenberg has changed the "
            "file since it was pinned; the prompts cannot be rebuilt byte for byte from it. "
            "Put the pinned copy at " + str(f))
    cache.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part")
    tmp.write_bytes(b)
    tmp.replace(f)
    return b


GUTENBERG_START = "*** START OF THE PROJECT GUTENBERG EBOOK"
GUTENBERG_END = "*** END OF THE PROJECT GUTENBERG EBOOK"


def gutenberg_body(raw: bytes) -> str:
    """The book without Project Gutenberg's header, footer and licence:
    UTF-8 (a leading BOM dropped), CRLF to LF, the lines strictly between the
    START and END marker lines, blank lines at either end removed. Nothing
    inside is changed."""
    t = raw.decode("utf-8")
    if t.startswith("\ufeff"):
        t = t[1:]
    lines = t.replace("\r\n", "\n").split("\n")
    s = [i for i, ln in enumerate(lines) if ln.startswith(GUTENBERG_START)]
    e = [i for i, ln in enumerate(lines) if ln.startswith(GUTENBERG_END)]
    if len(s) != 1 or len(e) != 1 or s[0] >= e[0]:
        raise ValueError("not exactly one START and one END marker, in that order")
    return "\n".join(lines[s[0] + 1:e[0]]).strip("\n")


def code_file(commit: str, entry: dict, llama_cpp: Path, offline: bool) -> bytes:
    """One pinned file: by its blob id from the local llama.cpp clone, or
    from GitHub at the pinned commit, checked against blob id and sha256."""
    b = None
    try:
        b = subprocess.run(["git", "-C", str(llama_cpp), "cat-file", "blob", entry["blob"]],
                           capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        if offline:
            raise SystemExit(f"{entry['path']}: blob {entry['blob']} not in {llama_cpp} and --offline")
        b = _urlopen(f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{commit}/{entry['path']}")
    if git_blob_sha(b) != entry["blob"] or sha256(b) != entry["sha256"]:
        raise SystemExit(f"{entry['path']}: content is not the pinned blob {entry['blob']}")
    return b


def code_concat(parts: list[tuple[str, str]]) -> str:
    """Files in the pinned order, each under a one-line header naming it."""
    return "".join(f"// ===== {path} =====\n{text}" + ("" if text.endswith("\n") else "\n")
                   for path, text in parts)


def source_text(spec: dict, cache: Path, llama_cpp: Path, offline: bool) -> str:
    if spec["kind"] == "book":
        return gutenberg_body(fetch_book(spec, cache, offline))
    return code_concat([(e["path"], code_file(spec["commit"], e, llama_cpp, offline).decode("utf-8"))
                        for e in spec["files"]])


# --------------------------------------------------------------------------
# a document: the text that ends with its passage, and where it may be cut

def document(spec: dict, text: str) -> tuple[str, int]:
    """(doc, q): the source up to the end of the passage's last line (no
    newline after it) and the offset where the passage starts. The passage
    runs from the one line equal to passage.start to the first line after it
    equal to passage.end."""
    lines = text.split("\n")
    p = spec["passage"]
    hits = [i for i, ln in enumerate(lines) if ln == p["start"]]
    if len(hits) != 1:
        raise SystemExit(f"{spec['id']}: passage start line occurs {len(hits)} times")
    i = hits[0]
    ends = [j for j in range(i, len(lines)) if lines[j] == p["end"]]
    if not ends:
        raise SystemExit(f"{spec['id']}: no passage end line after its start")
    j = ends[0]
    doc = "\n".join(lines[:j + 1])
    q = len("\n".join(lines[:i])) + (1 if i else 0)
    return doc, q


def cut_points(doc: str, kind: str, upto: int) -> list[int]:
    """Offsets where the excerpt may start, ascending, all <= upto: for a
    book the first character of a paragraph (a non-blank line after a blank
    one, or the first line), for code any non-blank line. A non-blank line
    start is a pre-token boundary, and after INTRO's "\\n\\n" it is one again,
    so the counts below add up exactly; build() still counts every prompt
    whole."""
    out = []
    start = 0
    prev_blank = True
    for ln in doc.split("\n"):
        if start > upto:
            break
        blank = ln.strip() == ""
        if not blank and (kind == "code" or prev_blank):
            out.append(start)
        prev_blank = blank
        start += len(ln) + 1
    return out


def select(tok: Tokenizer, doc: str, q: int, kind: str, question: str,
           lengths=None) -> dict[int, dict]:
    """For each length, the earliest cut whose prompt fits in it in both
    thinking modes and whose partial ubatches all stay out of AVOID."""
    lengths = lengths or LENGTHS
    cuts = cut_points(doc, kind, q)
    if q not in cuts:
        raise SystemExit("the passage does not start on an allowed cut")
    # tokens before the excerpt (template, system, INTRO and its blank line)
    head = {m: tok.count(render_chat(SYSTEM, "\0", m).split("\0")[0] + INTRO + "\n\n")
            for m in THINK_MODES}
    n_q = {m: tok.count(render_chat(SYSTEM, user_message(doc[q:], question), m)) for m in THINK_MODES}
    u = {m: user_start(tok, m) for m in THINK_MODES}
    # pieces over a window that ends at q: 8 characters a token is more than
    # any of this material needs (books about 4, code 2.3 to 4.4)
    lo = max(0, q - 8 * max(lengths))
    w_i = next(k for k, c in enumerate(cuts) if c >= lo)
    base = cuts[w_i]
    starts, counts = tok.piece_counts(doc[base:q])
    at = {base + s: k for k, s in enumerate(starts)}
    suffix = [0] * (len(counts) + 1)
    for k in range(len(counts) - 1, -1, -1):
        suffix[k] = suffix[k + 1] + counts[k]
    out = {}
    for length in lengths:
        # the whole window fitting means the text could not fill the length
        if any(n_q[m] + suffix[0] <= length for m in THINK_MODES):
            raise SystemExit(f"the text before the passage is too short for {length} tokens")
        chosen = None
        skipped = []  # cuts that fit but would put a partial ubatch in AVOID
        for c in cuts[w_i:]:
            k = at.get(c) if c < q else len(counts)
            if k is None:
                raise SystemExit(f"cut at {c} is not a pre-token boundary")
            n = {m: n_q[m] + suffix[k] for m in THINK_MODES}
            if any(n[m] > length for m in THINK_MODES):
                continue
            tails = {m: partial_ubatches(n[m], u[m]) for m in THINK_MODES}
            if any(in_avoid(t) for m in THINK_MODES for t in tails[m]):
                skipped.append(n["on"])
                continue
            chosen = {"start": c, "n_tokens": n, "user_start": u, "partial_ubatches": tails,
                      "head_tokens": head, "anchored_tokens": {m: n_q[m] - head[m] for m in THINK_MODES},
                      "skipped_for_avoid": skipped}
            break
        if chosen is None:
            raise SystemExit(f"no cut fits {length} tokens")
        out[length] = chosen
    return out


# --------------------------------------------------------------------------
# build

def ids_sha256(ids: list[int]) -> str:
    """sha256 of the ids written in decimal, comma-separated, no spaces."""
    return sha256(",".join(map(str, ids)).encode("ascii"))


def prompt_file_name(doc_id: str, length: int) -> str:
    return f"{doc_id}__{length}.json"


def prompt_file_bytes(spec: dict, length: int, user: str, sel: dict) -> bytes:
    obj = {"doc": spec["id"], "length": length, "system": SYSTEM, "user": user,
           "question": spec["question"], "answer": spec["answer"],
           "n_tokens": sel["n_tokens"]}
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")


def build(tok: Tokenizer, sources: dict, texts: dict[str, str], out: Path | None,
          lengths=None) -> dict:
    """Every prompt, counted whole and checked against the selection; returns
    the manifest. Writes the prompt files when `out` is given."""
    lengths = lengths or LENGTHS
    man: dict = {
        "format": 1,
        "generator": "bench/g_prompts.py",
        "tokenizer_identity": tok.identity(),
        "server_model": {"n_batch": N_BATCH, "n_ubatch": N_UBATCH,
                         "checkpoint_offsets": list(CKPT_OFFSETS), "commit": sources["llama_cpp_commit"]},
        "avoid_partial_ubatch": list(AVOID),
        "lengths": list(lengths),
        "system": SYSTEM,
        "intro": INTRO,
        "documents": {},
        "prompts": [],
    }
    totals = {m: 0 for m in THINK_MODES}
    for spec in sources["documents"]:
        doc, q = document(spec, texts[spec["id"]])
        passage = doc[q:]
        sel = select(tok, doc, q, spec["kind"], spec["question"], lengths)
        man["documents"][spec["id"]] = {
            "kind": spec["kind"],
            "doc_sha256": sha256(doc.encode("utf-8")),
            "doc_chars": len(doc),
            "passage_sha256": sha256(passage.encode("utf-8")),
            "passage_tokens": tok.count(passage),
            "passage_start_char": q,
        }
        tails_ids = {}
        for length in lengths:
            s = sel[length]
            excerpt = doc[s["start"]:]
            user = user_message(excerpt, spec["question"])
            entry = {
                "doc": spec["id"], "length": length,
                "file": prompt_file_name(spec["id"], length),
                "start_char": s["start"],
                "start_line": doc.count("\n", 0, s["start"]) + 1,
                "user_chars": len(user),
                "user_sha256": sha256(user.encode("utf-8")),
                "user_start": s["user_start"],
                "n_tokens": {}, "prompt_sha256": {}, "ids_sha256": {},
                "partial_ubatches": s["partial_ubatches"],
                "anchored_tokens": s["anchored_tokens"],
                "anchored_ids_sha256": {},
                "skipped_for_avoid": s["skipped_for_avoid"],
            }
            for m in THINK_MODES:
                text = render_chat(SYSTEM, user, m)
                ids = tok.encode(text)
                if len(ids) != s["n_tokens"][m]:
                    raise SystemExit(f"{spec['id']} {length} {m}: counted {len(ids)}, "
                                     f"selected on {s['n_tokens'][m]}")
                if len(ids) > length:
                    raise SystemExit(f"{spec['id']} {length} {m}: {len(ids)} tokens")
                tail = ids[len(ids) - s["anchored_tokens"][m]:]
                if tails_ids.setdefault(m, tail) != tail:
                    raise SystemExit(f"{spec['id']} {length} {m}: the anchored tokens differ")
                entry["n_tokens"][m] = len(ids)
                entry["prompt_sha256"][m] = sha256(text.encode("utf-8"))
                entry["ids_sha256"][m] = ids_sha256(ids)
                entry["anchored_ids_sha256"][m] = ids_sha256(tail)
                totals[m] += len(ids)
            fb = prompt_file_bytes(spec, length, user, s)
            entry["file_sha256"] = sha256(fb)
            if out is not None:
                out.mkdir(parents=True, exist_ok=True)
                (out / entry["file"]).write_bytes(fb)
            man["prompts"].append(entry)
    man["total_prompt_tokens"] = totals
    return man


def manifest_bytes(man: dict) -> bytes:
    return (json.dumps(man, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")


def compare_manifests(want: dict, got: dict) -> list[str]:
    """Differences, as lines; empty when the two are the same."""
    diffs = []
    for k in sorted(set(want) | set(got)):
        if k == "prompts":
            continue
        if want.get(k) != got.get(k):
            diffs.append(f"{k}: manifest {json.dumps(want.get(k))[:200]} rebuilt {json.dumps(got.get(k))[:200]}")
    wp = {(p["doc"], p["length"]): p for p in want.get("prompts", [])}
    gp = {(p["doc"], p["length"]): p for p in got.get("prompts", [])}
    for key in sorted(set(wp) | set(gp)):
        a, b = wp.get(key), gp.get(key)
        if a != b:
            fields = sorted(f for f in set(a or {}) | set(b or {}) if (a or {}).get(f) != (b or {}).get(f))
            diffs.append(f"{key[0]} {key[1]}: differs in {', '.join(fields)}")
    return diffs


def fallback_diffs(registered: dict, man: dict) -> list[str]:
    """How a fallback manifest departs from the registered one where it must not:
    every field but the levels, the prompts and their total, and every prompt
    below the top level, entry for entry. Empty when it leaves them unchanged."""
    diffs = []
    for k in sorted(set(registered) | set(man)):
        if k not in ("lengths", "prompts", "total_prompt_tokens") and registered.get(k) != man.get(k):
            diffs.append(f"{k}: the registered manifest's differs from this one's")
    low = set(man.get("lengths", [])[:-1])
    if sorted(low) != sorted(registered.get("lengths", [])[:-1]):
        diffs.append(f"levels below the top {sorted(low)}, the registered manifest's "
                     f"{sorted(registered.get('lengths', [])[:-1])}")
    rp = {(p["doc"], p["length"]): p for p in registered.get("prompts", []) if p["length"] in low}
    mp = {(p["doc"], p["length"]): p for p in man.get("prompts", []) if p["length"] in low}
    for key in sorted(set(rp) | set(mp)):
        if rp.get(key) != mp.get(key):
            diffs.append(f"{key[0]} {key[1]}: not the registered manifest's prompt")
    return diffs


def built_file_diffs(man: dict, out: Path) -> list[str]:
    """Prompt files already in `out` whose bytes are not the manifest's: what
    a runner would read. Files not built yet are not a difference."""
    diffs = []
    for p in man.get("prompts", []):
        f = out / p["file"]
        if f.exists() and sha256(f.read_bytes()) != p["file_sha256"]:
            diffs.append(f"{f}: sha256 is not the manifest's")
    return diffs


def all_texts(sources: dict, cache: Path, llama_cpp: Path, offline: bool) -> dict[str, str]:
    return {s["id"]: source_text(s, cache, llama_cpp, offline) for s in sources["documents"]}


# --------------------------------------------------------------------------
# checks of the tokenizer port against the server and against llama.cpp

def mtbench40(root: Path = ROOT) -> dict[str, str]:
    """bench/retest_runner.py's mtbench40 set, tag -> first turn, rebuilt here
    (the runner is not imported: it reads its environment at import)."""
    qs = [json.loads(x) for x in (root / "bench" / "prompts" / "mt_bench_question.jsonl")
          .read_text(encoding="utf-8").splitlines() if x.strip()]
    cats: list[str] = []
    for q in qs:
        if q["category"] not in cats:
            cats.append(q["category"])
    out = {}
    for c in cats:
        for q in sorted((q for q in qs if q["category"] == c), key=lambda q: q["question_id"])[:5]:
            out[f"mt{q['question_id']}_{c}"] = q["turns"][0]
    return out


TASK_RE = re.compile(r"\| task (\d+) \| new prompt, .*task\.n_tokens = (\d+)")
CACHED_RE = re.compile(r"\| task (\d+) \| cached n_tokens = (\d+), memory_seq_rm")


def tokcheck(tok: Tokenizer, runs: list[Path]) -> tuple[int, list[str]]:
    """Every MT-Bench request in the runs' arm records: the server's
    task.n_tokens (the same number as usage.prompt_tokens) against the count
    here, and the positions where the server started each prompt batch
    against server_batches(). Returns (requests checked, problems)."""
    prompts = mtbench40()
    checked, problems = 0, []
    for run in runs:
        env = (run / "env.txt").read_text(encoding="utf-8")
        m = re.search(r"^BENCH_THINK=(\w+)$", env, re.M)
        think = m.group(1) if m else "on"
        if not re.search(r"^BENCH_PROMPTS=mtbench40$", env, re.M):
            problems.append(f"{run}: not an mtbench40 run")
            continue
        for f in sorted(run.glob("**/*__rep*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            if "rows" not in d or not d.get("server_log"):
                continue
            log = (f.parent / d["server_log"]).read_text(encoding="utf-8", errors="replace")
            tasks = [(int(t), int(n)) for t, n in TASK_RE.findall(log)]
            cached: dict[int, list[int]] = {}
            for t, c in CACHED_RE.findall(log):
                cached.setdefault(int(t), []).append(int(c))
            i = 0
            for r in d["rows"]:
                usage = r.get("usage") or {}
                if "prompt_tokens" not in usage:
                    continue
                pt = usage["prompt_tokens"]
                while i < len(tasks) and tasks[i][1] != pt:
                    i += 1
                if i == len(tasks):
                    problems.append(f"{f}: {r['tag']} prompt_tokens {pt} not in the log's task.n_tokens")
                    break
                task = tasks[i][0]
                i += 1
                text = render_chat(SYSTEM, prompts[r["tag"]], think)
                n = tok.count(text)
                u = user_start(tok, think)
                starts = [0]
                for b in server_batches(n, u)[:-1]:
                    starts.append(starts[-1] + b)
                checked += 1
                if n != pt:
                    problems.append(f"{f}: {r['tag']} counted {n}, server {pt}")
                if cached.get(task) != starts:
                    problems.append(f"{f}: {r['tag']} batch starts {cached.get(task)}, predicted {starts}")
    return checked, problems


def llamacheck(tok: Tokenizer, gguf: Path, llama_cpp: Path, prompts: list[tuple[str, str]],
               work: Path) -> list[str]:
    """llama.cpp's own tokenizer (bench/g_tokenize.cpp linked against the
    clone's libllama, vocabulary only, no CUDA device visible) against the
    port, id for id. prompts: (name, text)."""
    exe = work / "g_tokenize"
    src = ROOT / "bench" / "g_tokenize.cpp"
    lib = llama_cpp / "build" / "bin"
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        work.mkdir(parents=True, exist_ok=True)
        subprocess.run(["g++", "-O2", "-std=c++17", f"-I{llama_cpp / 'include'}",
                        f"-I{llama_cpp / 'ggml' / 'include'}", str(src), f"-L{lib}", "-lllama",
                        f"-Wl,-rpath,{lib}", "-o", str(exe)], check=True)
    files = []
    tdir = work / "llamacheck"
    tdir.mkdir(parents=True, exist_ok=True)
    for name, text in prompts:
        p = tdir / (name + ".txt")
        p.write_bytes(text.encode("utf-8"))
        files.append(p)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    res = subprocess.run([str(exe), str(gguf), *map(str, files)], env=env,
                         capture_output=True, text=True, check=True)
    theirs = {}
    for line in res.stdout.splitlines():
        path, n, ids = line.split("\t")
        theirs[path] = [int(x) for x in ids.split()] if ids else []
    problems = []
    for (name, text), p in zip(prompts, files):
        mine = tok.encode(text)
        if theirs.get(str(p)) != mine:
            t = theirs.get(str(p)) or []
            k = next((i for i, (a, b) in enumerate(zip(mine, t)) if a != b), min(len(mine), len(t)))
            problems.append(f"{name}: llama.cpp {len(t)} ids, port {len(mine)}, first difference at {k}")
    return problems


# --------------------------------------------------------------------------
# command line

def report(man: dict) -> str:
    rows = ["| document | L | tokens (thinking on / off) | L - N (on) | first line | "
            "partial ubatches (on) | (off) | cuts skipped by the rule (N on) |",
            "|---|---|---|---|---|---|---|---|"]
    for p in man["prompts"]:
        n = p["n_tokens"]
        rows.append(f"| {p['doc']} | {p['length']} | {n['on']} / {n['off']} | {p['length'] - n['on']} "
                    f"| {p['start_line']} | {p['partial_ubatches']['on']} | {p['partial_ubatches']['off']} "
                    f"| {p['skipped_for_avoid'] or ''} |")
    docs = ["| document | passage tokens | passage sha256 |", "|---|---|---|"]
    for k, d in man["documents"].items():
        docs.append(f"| {k} | {d['passage_tokens']} | {d['passage_sha256'][:16]} |")
    t = man["total_prompt_tokens"]
    return "\n".join(rows + [""] + docs + ["", f"total prompt tokens: on {t['on']}, off {t['off']}"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["fetch", "build", "check", "manifest", "tokcheck", "llamacheck"])
    ap.add_argument("runs", nargs="*", type=Path, help="tokcheck: run directories")
    ap.add_argument("--gguf", type=Path, default=None)
    ap.add_argument("--llama-cpp", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=BUILD / "sources")
    ap.add_argument("--out", type=Path, default=None, help="default: bench/g_build/prompts/, "
                    "or bench/g_build/prompts_<ctx>/ with a fallback --ctx")
    ap.add_argument("--ctx", type=int, default=CTX, help=f"the run's -c: {CTX} (the default), or the memory "
                    f"fallback's {' or '.join(map(str, FALLBACK_TOPS))}")
    ap.add_argument("--offline", action="store_true", help="never touch the network")
    a = ap.parse_args(argv)
    lengths = lengths_for(a.ctx)
    mpath = manifest_path(a.ctx)
    a.out = a.out or prompts_dir(a.ctx)
    llama_cpp = a.llama_cpp or default_llama_cpp()
    gguf = a.gguf or default_gguf()
    sources = load_sources()
    if a.command == "fetch":
        for s in sources["documents"]:
            if s["kind"] == "book":
                fetch_book(s, a.cache, a.offline)
                print(f"pg{s['ebook']}.txt ok")
        return 0
    tok = Tokenizer.from_gguf(gguf, llama_cpp)
    template_matches(tok)
    if tok.identity() != sources["tokenizer_identity"]:
        print(f"tokenizer identity {tok.identity()} is not the pinned "
              f"{sources['tokenizer_identity']}", file=sys.stderr)
        return 1
    if a.command == "tokcheck":
        runs = a.runs or [ROOT / "results" / r for r in sources["tokcheck_runs"]]
        n, problems = tokcheck(tok, runs)
        for p in problems:
            print(p)
        print(f"tokcheck: {n} requests, {len(problems)} problems")
        return 1 if problems or n == 0 else 0
    texts = all_texts(sources, a.cache, llama_cpp, a.offline)
    man = build(tok, sources, texts, a.out if a.command == "build" else None, lengths)
    # a fallback's prompts below the top level are the registered manifest's
    base = []
    if a.ctx != CTX and a.command in ("manifest", "check", "build"):
        if not MANIFEST.exists():
            print(f"{MANIFEST} does not exist: the fallback's prompts are compared with it")
            return 1
        base = fallback_diffs(json.loads(MANIFEST.read_text(encoding="utf-8")), man)
    if a.command == "llamacheck":
        prompts = []
        for spec in sources["documents"]:
            doc, _ = document(spec, texts[spec["id"]])
            for p in (x for x in man["prompts"] if x["doc"] == spec["id"]):
                user = user_message(doc[p["start_char"]:], spec["question"])
                for m in THINK_MODES:
                    prompts.append((f"{p['doc']}__{p['length']}__{m}", render_chat(SYSTEM, user, m)))
        problems = llamacheck(tok, gguf, llama_cpp, prompts, BUILD)
        for p in problems:
            print(p)
        print(f"llamacheck: {len(prompts)} prompts, {len(problems)} differ")
        return 1 if problems else 0
    if a.command == "manifest":
        if base:
            for d in base:
                print(d)
            print(f"not written: {len(base)} differences from {MANIFEST.name} below the top level")
            return 1
        mpath.write_bytes(manifest_bytes(man))
        print(report(man))
        return 0
    if a.command == "check" or a.command == "build":
        if not mpath.exists():
            print(report(man))
            print(f"{mpath} does not exist; `manifest` writes it")
            return 1
        want = json.loads(mpath.read_text(encoding="utf-8"))
        diffs = compare_manifests(want, man) + built_file_diffs(want, a.out) + base
        if a.command == "build":
            print(report(man))
            print(f"wrote {len(man['prompts'])} prompts to {a.out}")
        for d in diffs:
            print(d)
        print(f"check: {len(man['prompts'])} prompts rebuilt, {len(diffs)} differences from {mpath.name}")
        return 1 if diffs else 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
