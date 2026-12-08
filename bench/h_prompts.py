"""Phase H's prompts: 100 prompts of ten kinds, chosen by a fixed rule from three
pinned sources and committed as bench/prompts/h_prompts.jsonl.

    python3 bench/h_prompts.py fetch              download the three source files into
                                                  bench/h_build/sources/ and check each sha256
    python3 bench/h_prompts.py build              choose the prompts and write
                                                  bench/prompts/h_prompts.jsonl
    python3 bench/h_prompts.py check [--offline]  choose them again from the sources and compare
                                                  with the committed file byte for byte; exit 1
                                                  on a difference
    python3 bench/h_prompts.py pieces             count each committed prompt's tokens
                                                  with bench/g_prompts.py's tokenizer (the
                                                  GGUF's vocabulary only, no weights, no GPU)
                                                  and print the pieces the server processes
                                                  it in at the default -ub; its output is
                                                  analysis/h_prompts_pieces.md
    --cache DIR                                   the sources' directory (default
                                                  bench/h_build/sources/, gitignored)

--offline never touches the network: the three files must be in the cache.

The sources (bench/prompts/H_PROMPTS_SOURCE.txt has the licences):

- databricks-dolly-15k, Hugging Face revision bdd27f4d, CC BY-SA 3.0: eight kinds
  of human-written instruction, some with a Wikipedia passage as context;
- GSM8K's test split, openai/grade-school-math at 3101c7d5, MIT: maths word
  problems;
- HumanEval, openai/human-eval at b9453e8f, MIT: Python functions to complete.

The rule. An item's key is the sha256 of "<SEED> <source> <id>" (id: the record's
0-based line in the file for dolly and gsm8k, the number in task_id for
humaneval). An item is eligible when its user message, rendered below, holds at
most MAX_CHARS characters. Each kind takes the PER_KIND eligible items with the
lowest keys; the 100 are written in key order, which is the order the runner
sends them in, so a prompt's kind does not follow its position in an arm-run.

Rendering, the same for every arm: the system message is Phase A's; the user
message is the dolly instruction, followed by a blank line and the context when
there is one; the GSM8K question as it is; for HumanEval, CODE_LEAD, a blank line,
and the function's prompt inside a fenced Python block. Nothing else is changed:
the dolly contexts keep their bracketed citation numbers.

Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
CACHE = ROOT / "bench" / "h_build" / "sources"
SEED = "20261216"
PER_KIND = 10
MAX_CHARS = 4000
SYSTEM = "You are a helpful assistant."
CODE_LEAD = "Complete the following Python function."

SOURCES = {
    "dolly": {
        "url": ("https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
                "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl"),
        "file": "databricks-dolly-15k.jsonl",
        "sha256": "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
        "license": "CC-BY-SA-3.0",
    },
    "gsm8k": {
        "url": ("https://raw.githubusercontent.com/openai/grade-school-math/"
                "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"),
        "file": "gsm8k_test.jsonl",
        "sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        "license": "MIT",
    },
    "humaneval": {
        "url": ("https://raw.githubusercontent.com/openai/human-eval/"
                "b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz"),
        "file": "HumanEval.jsonl.gz",
        "sha256": "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
        "license": "MIT",
    },
}
DOLLY_KINDS = ("brainstorming", "classification", "closed_qa", "creative_writing",
               "general_qa", "information_extraction", "open_qa", "summarization")
KINDS = DOLLY_KINDS + ("math", "code")
TAG_PREFIX = {"dolly": "dolly", "gsm8k": "gsm", "humaneval": "he"}
FIELDS = ("tag", "kind", "source", "source_id", "source_line_sha256", "order_key", "license",
          "system", "user")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def order_key(source: str, item_id: int) -> str:
    return sha256_bytes(f"{SEED} {source} {item_id}".encode("utf-8"))


def lines_of(raw: bytes) -> list[bytes]:
    """The file's records, one per line. Split on b"\\n" alone: str.splitlines()
    would also split inside a JSON string that holds U+2028."""
    out = raw.split(b"\n")
    if out and out[-1] == b"":
        out.pop()
    return out


def render_dolly(rec: dict) -> str:
    ctx = rec["context"]
    return rec["instruction"] + ("\n\n" + ctx if ctx.strip() else "")


def render_humaneval(rec: dict) -> str:
    body = rec["prompt"] if rec["prompt"].endswith("\n") else rec["prompt"] + "\n"
    return f"{CODE_LEAD}\n\n```python\n{body}```"


def items(source: str, raw: bytes) -> list[dict]:
    """Every item of one source file: kind, id, the line's sha256 and the user message."""
    if source == "humaneval":
        raw = gzip.decompress(raw)
    out = []
    for i, line in enumerate(lines_of(raw)):
        rec = json.loads(line.decode("utf-8"))
        if source == "dolly":
            kind, item_id, user = rec["category"], i, render_dolly(rec)
            if kind not in DOLLY_KINDS:
                raise SystemExit(f"dolly line {i}: category {kind!r} is not one of {DOLLY_KINDS}")
        elif source == "gsm8k":
            kind, item_id, user = "math", i, rec["question"]
        else:
            tid = rec["task_id"]
            if not tid.startswith("HumanEval/") or not tid.split("/", 1)[1].isdigit():
                raise SystemExit(f"humaneval line {i}: task_id {tid!r}")
            kind, item_id, user = "code", int(tid.split("/", 1)[1]), render_humaneval(rec)
        out.append({"kind": kind, "source": source, "source_id": item_id,
                    "source_line_sha256": sha256_bytes(line), "user": user})
    return out


def select(raws: dict[str, bytes]) -> list[dict]:
    """The rule: per kind, the PER_KIND eligible items with the lowest keys; all of
    them in key order."""
    chosen = []
    pool = [it for src in SOURCES for it in items(src, raws[src])]
    for kind in KINDS:
        ok = [it for it in pool if it["kind"] == kind and it["user"].strip()
              and len(it["user"]) <= MAX_CHARS]
        ok.sort(key=lambda it: order_key(it["source"], it["source_id"]))
        if len(ok) < PER_KIND:
            raise SystemExit(f"kind {kind}: {len(ok)} eligible items, fewer than {PER_KIND}")
        chosen += ok[:PER_KIND]
    out = []
    for it in sorted(chosen, key=lambda it: order_key(it["source"], it["source_id"])):
        out.append({"tag": f"{TAG_PREFIX[it['source']]}{it['source_id']}_{it['kind']}",
                    "kind": it["kind"], "source": it["source"], "source_id": it["source_id"],
                    "source_line_sha256": it["source_line_sha256"],
                    "order_key": order_key(it["source"], it["source_id"]),
                    "license": SOURCES[it["source"]]["license"], "system": SYSTEM, "user": it["user"]})
    if len({r["tag"] for r in out}) != len(out):
        raise SystemExit("two prompts share a tag")
    return out


def dumps(rows: list[dict]) -> bytes:
    return "".join(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n"
                   for r in rows).encode("utf-8")


def source_bytes(name: str, cache: Path, offline: bool) -> bytes:
    """A source file from the cache, or downloaded into it; refused unless its sha256
    is the pinned one."""
    s = SOURCES[name]
    p = cache / s["file"]
    if p.is_file():
        raw = p.read_bytes()
    elif offline:
        raise SystemExit(f"{p} is missing; run `python3 bench/h_prompts.py fetch` first "
                         f"(--offline never touches the network)")
    else:
        with urllib.request.urlopen(s["url"], timeout=120) as r:
            raw = r.read()
    got = sha256_bytes(raw)
    if got != s["sha256"]:
        raise SystemExit(f"{name}: sha256 {got}, pinned {s['sha256']}")
    if not p.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    return raw


# the main pieces of the prefills that hung in the Xid 109 replay, with the clock
# offsets, at the default -ub (docs/xid_findings.md)
HANG_PIECES = (150, 340)


def pieces() -> int:
    """Each committed prompt's tokens with thinking on, and how many prompts the
    server processes in a piece of HANG_PIECES' sizes."""
    sys.path.insert(0, str(ROOT / "bench"))
    import g_prompts as G
    tok = G.Tokenizer.from_gguf(G.default_gguf())
    G.template_matches(tok)
    rows = [json.loads(x) for x in OUT.read_bytes().decode("utf-8").split("\n") if x]
    print("# Phase H's prompts: tokens and prefill pieces\n")
    print(f"Written by `python3 bench/h_prompts.py pieces` from `{OUT.relative_to(ROOT)}`, with "
          "`bench/g_prompts.py`'s tokenizer (the GGUF's vocabulary; no weights), thinking on, the default "
          f"-ub ({G.N_UBATCH}).\n")
    print("| tag | tokens | pieces other than 512 |")
    print("|---|---|---|")
    ns, hit = [], 0
    for r in rows:
        n = tok.count(G.render_chat(r["system"], r["user"], "on"))
        u = G.user_start(tok, "on")
        part = G.partial_ubatches(n, u)
        ns.append(n)
        hit += any(HANG_PIECES[0] <= k <= HANG_PIECES[1] for k in part)
        print(f"| {r['tag']} | {n} | {', '.join(str(k) for k in part)} |")
    print(f"\n{len(rows)} prompts of {min(ns)} to {max(ns)} tokens; {hit} are processed in a piece of "
          f"{HANG_PIECES[0]} to {HANG_PIECES[1]} tokens, the sizes at which the replay's prefills hung "
          "with the clock offsets.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("fetch", "build", "check", "pieces"))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--cache", type=Path, default=CACHE)
    a = ap.parse_args(argv)
    if a.cmd == "pieces":
        return pieces()
    raws = {n: source_bytes(n, a.cache, a.offline) for n in SOURCES}
    if a.cmd == "fetch":
        for n in SOURCES:
            print(f"{n}: {SOURCES[n]['sha256']} {len(raws[n])} bytes")
        return 0
    data = dumps(select(raws))
    if a.cmd == "build":
        OUT.write_bytes(data)
        print(f"wrote {OUT.relative_to(ROOT)}: {len(data)} bytes, sha256 {sha256_bytes(data)}")
        return 0
    have = OUT.read_bytes() if OUT.is_file() else b""
    if have != data:
        print(f"DIFFERS: {OUT.relative_to(ROOT)} sha256 {sha256_bytes(have)}, "
              f"rebuilt {sha256_bytes(data)}")
        return 1
    n = data.count(b"\n")
    print(f"same: {OUT.relative_to(ROOT)} sha256 {sha256_bytes(data)}, {n} prompts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
