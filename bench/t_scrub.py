#!/usr/bin/env python3
"""Replace what a record of the second host must not carry, before it is committed, and refuse it if any remains.

    python3 bench/t_scrub.py DIR [DIR ...] --words FILE

FILE, kept outside the repository, holds one word and its replacement a line, separated by a tab (the host's name,
the account's name, addresses). Card UUIDs become GPU-<uuid>. A JSON record whose prompt, reasoning or response
text a replacement would change is left as it is and listed: the texts are what the model was sent and answered.
Then every file is read again for those words, UUIDs, e-mail addresses, private and listed IPv4 addresses and
/home/<name> paths; any left is listed by file, without the word, and the exit is 1. Each DIR gets SCRUB.txt with the
counts. Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

UUID = re.compile(rb"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
EMAIL = re.compile(rb"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
# a home at the start of a path: the run's own, /var/tmp/qwen4t/home, is not one
HOMEDIR = re.compile(rb"(?<![\w.-])/home/(?!<)[A-Za-z_][\w.-]*")
# private and carrier-grade ranges; 127.0.0.1 is the server's own, and versions such as 13.6.0.2 are not in them.
# llama.cpp writes its log's times as minutes.seconds.ms.us before the level, such as `10.15.123.200 I`: not an
# address
OCTET = rb"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
PRIVATE = re.compile(rb"(?<![\d.])(?:10(?:\." + OCTET + rb"){3}|192\.168(?:\." + OCTET + rb"){2}|172\.(?:1[6-9]|2\d|3[01])"
                     rb"(?:\." + OCTET + rb"){2}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\." + OCTET + rb"){2})"
                     rb"(?![\d.])(?! [IWED] )")
LEFT = (("a card UUID", UUID), ("an e-mail address", EMAIL), ("a home directory", HOMEDIR),
        ("a private address", PRIVATE))


def words(text: str) -> list[tuple[bytes, bytes]]:
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        word, tab, to = line.partition("\t")
        if not tab or len(word.strip()) < 3 or not to.strip():
            raise SystemExit(f"words file line {n}: a word of at least 3 characters, a tab and its replacement")
        out.append((word.strip().encode(), to.strip().encode()))
    if not out:
        raise SystemExit("the words file names nothing")
    return out


def word_at(word: bytes) -> re.Pattern:
    """A word on its own: not inside a longer run of letters and digits."""
    return re.compile(rb"(?<![A-Za-z0-9])" + re.escape(word) + rb"(?![A-Za-z0-9])", re.I)


def scrub(data: bytes, pairs) -> tuple[bytes, list[int]]:
    """The data with each word and every UUID replaced, and the count of each, UUIDs last."""
    counts = []
    for word, to in pairs:
        data, n = word_at(word).subn(lambda m, to=to: to, data)
        counts.append(n)
    data, n = UUID.subn(b"GPU-<uuid>", data)
    return data, counts + [n]


# the keys under which a record holds text the model was sent or answered
TEXTS = ("content", "reasoning_content")


def texts(data: bytes) -> list | None:
    """Every text of a JSON record, in its order; None when the data is not one JSON value."""
    try:
        v = json.loads(data)
    except (UnicodeDecodeError, ValueError):
        return None
    out: list = []

    def walk(x) -> None:
        if isinstance(x, dict):
            for k, y in x.items():
                out.append(y) if k in TEXTS else walk(y)
        elif isinstance(x, list):
            for y in x:
                walk(y)

    walk(v)
    return out


def left(data: bytes, pairs) -> list[str]:
    out = [f"word {i + 1} of the words file" for i, (word, _) in enumerate(pairs) if word_at(word).search(data)]
    return out + [what for what, pattern in LEFT if pattern.search(data)]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--words", required=True, type=Path)
    a = ap.parse_args(argv)
    pairs = words(a.words.read_text(encoding="utf-8"))
    bad = []
    for d in a.dirs:
        if not d.is_dir():
            raise SystemExit(f"{d} is not a directory")
        totals = [0] * (len(pairs) + 1)
        files = sorted(x for x in d.rglob("*") if x.is_file() and not x.is_symlink() and x.name != "SCRUB.txt")
        for f in files:
            data = f.read_bytes()
            new, counts = scrub(data, pairs)
            before = texts(data)
            if before is not None and texts(new) != before:
                bad.append(f"{f.relative_to(d.parent)}: a replacement would change a prompt's or a response's text")
                bad += [f"{f.relative_to(d.parent)}: {x}" for x in left(data, pairs)]
                continue
            totals = [x + y for x, y in zip(totals, counts)]
            if new != data:
                f.write_bytes(new)
            bad += [f"{f.relative_to(d.parent)}: {x}" for x in left(new, pairs)]
        lines = [f"word {i + 1}: {n} replaced by {to.decode()}" for i, (n, (_, to)) in enumerate(zip(totals, pairs))]
        (d / "SCRUB.txt").write_text(f"{len(files)} files read\n" + "\n".join(lines)
                                     + f"\ncard UUIDs: {totals[-1]} replaced by GPU-<uuid>\n", encoding="utf-8")
    for x in bad:
        print(x, file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
