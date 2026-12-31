"""Phase W's prompts: 40 of Phase S's 100, committed as bench/prompts/w_prompts.jsonl.

    python3 bench/w_prompts.py build      choose them and write the file
    python3 bench/w_prompts.py check      choose them again and compare byte for byte

A prompt is left out if any response to it in Phase S's judged run or Phase T's run, whatever the arm, was shorter
than 32 tokens: the rate of so short a response is not judged. Of the rest, each of the ten kinds gives the four
with the lowest order keys (Phase S's), which is each kind's share of 40. The lines are Phase S's, byte for byte, in
its file's order. Nothing is chosen by hand, and nothing but a response's length is read from those runs.

Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S_FILE = ROOT / "bench" / "prompts" / "s_prompts.jsonl"
OUT = ROOT / "bench" / "prompts" / "w_prompts.jsonl"
RUNS = ("results/s1_20261229_032951", "results/t1_20261231_141350")
MIN_TOKENS = 32
PER_KIND = 4


def short(root: Path = ROOT) -> set[str]:
    """The tags with a response under MIN_TOKENS in one of RUNS; every arm-run file of each, retries among them."""
    out = set()
    for run in RUNS:
        files = sorted((root / run).glob("**/*__rep*.json"))
        if not files:
            raise SystemExit(f"{run} holds no arm-run")
        for f in files:
            for row in json.loads(f.read_text(encoding="utf-8"))["rows"]:
                if row["predicted_n"] < MIN_TOKENS:
                    out.add(row["tag"])
    return out


def select(lines: list[bytes], left_out: set[str]) -> list[bytes]:
    """Per kind, the PER_KIND lines with the lowest order keys whose tag is not left out; in the file's order."""
    by_kind: dict[str, list[tuple[str, int]]] = {}
    for i, line in enumerate(lines):
        r = json.loads(line)
        if r["tag"] not in left_out:
            by_kind.setdefault(r["kind"], []).append((r["order_key"], i))
    chosen = []
    for kind, items in by_kind.items():
        if len(items) < PER_KIND:
            raise SystemExit(f"kind {kind}: {len(items)} prompts left, fewer than {PER_KIND}")
        chosen += [i for _, i in sorted(items)[:PER_KIND]]
    return [lines[i] for i in sorted(chosen)]


def build(root: Path = ROOT) -> bytes:
    lines = [x for x in (root / S_FILE.relative_to(ROOT)).read_bytes().split(b"\n") if x]
    return b"".join(x + b"\n" for x in select(lines, short(root)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("build", "check"))
    a = ap.parse_args(argv)
    data = build()
    digest = hashlib.sha256(data).hexdigest()
    n = data.count(b"\n")
    if a.cmd == "build":
        OUT.write_bytes(data)
        print(f"wrote {OUT.relative_to(ROOT)}: {n} prompts, sha256 {digest}")
        return 0
    have = OUT.read_bytes() if OUT.is_file() else b""
    if have != data:
        print(f"DIFFERS: {OUT.relative_to(ROOT)} sha256 {hashlib.sha256(have).hexdigest()}, rebuilt {digest}")
        return 1
    print(f"same: {OUT.relative_to(ROOT)} sha256 {digest}, {n} prompts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
