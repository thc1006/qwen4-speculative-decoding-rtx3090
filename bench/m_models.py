"""Phase M, before a pilot or run: both model files against their registered sha256.

    python3 bench/m_models.py --file PATH SHA256 BYTES [--file ...] [--link PATH TARGET]

Every `--file` is hashed whole, each distinct file once (a file given twice, or a
hard link to one given, by its device and inode), the distinct files in parallel
threads (hashlib releases the GIL while it hashes, so the threads run at the
disk's or the cores' speed). A `--link PATH TARGET` requires PATH to be the same
file as TARGET (one device, one inode): the new model file's directory holds the
earlier revision's second file as a hard link, as PREREGISTRATION.md's Phase M
("The two files") records, and its sha256 is then that file's.

Nothing is cached: PREREGISTRATION.md's Phase M says both files are checked
against their sha256 before a pilot or run, and a record of an earlier check
(by size, time and inode) would not see a file rewritten in place with its
size and times kept. Each file's hashing time is printed.

Prints one line per file and a last line `checked: N files, M distinct, T s`;
exits 1 with `REFUSED: ...` lines when any file is missing, of another size or
sha256, or a link is not one.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import os
import sys
import time

CHUNK = 1 << 24


def sha256_of(path: str) -> tuple[str, float]:
    """(hex digest, seconds)."""
    t0 = time.monotonic()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest(), time.monotonic() - t0


def check(files: list[tuple[str, str, int]], links: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """(lines, refusals): each file's size and sha256 against the given ones, each
    distinct file hashed once, and each link the same file as its target."""
    lines, bad = [], []
    for path, target in links:
        try:
            a, b = os.stat(path), os.stat(target)
        except OSError as e:
            bad.append(f"the link {path} -> {target} cannot be read: {e}")
            continue
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
            bad.append(f"{path} is not a hard link to {target} (device and inode {a.st_dev}:{a.st_ino}, "
                       f"not {b.st_dev}:{b.st_ino})")
        else:
            lines.append(f"link: {path} is {target} (inode {a.st_ino})")
    ident: dict = {}
    for path, sha, size in files:
        try:
            st = os.stat(path)
        except OSError as e:
            bad.append(f"{path} cannot be read: {e}")
            continue
        if st.st_size != size:
            bad.append(f"{path} is {st.st_size} bytes, not the registered {size}")
            continue
        ident.setdefault((st.st_dev, st.st_ino), path)
    paths = sorted(set(ident.values()))
    with cf.ThreadPoolExecutor(max_workers=max(1, len(paths))) as pool:
        got = dict(zip(paths, pool.map(sha256_of, paths)))
    for path, sha, size in files:
        try:
            st = os.stat(path)
        except OSError:
            continue
        first = ident.get((st.st_dev, st.st_ino))
        if first is None:
            continue
        h, secs = got[first]
        if h != sha:
            bad.append(f"{path} has sha256 {h}, not the registered {sha}")
        else:
            how = f"{secs:.1f} s" if first == path else f"the same file as {first}"
            lines.append(f"sha256 ok: {path} {h} {size} bytes ({how})")
    return lines, bad


def parse(argv: list[str]) -> tuple[list[tuple[str, str, int]], list[tuple[str, str]]]:
    files, links = [], []
    i = 0
    while i < len(argv):
        if argv[i] == "--file" and len(argv) >= i + 4:
            path, sha, size = argv[i + 1:i + 4]
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha) or not size.isdigit():
                raise SystemExit(f"--file {path} {sha} {size}: a sha256 of 64 hex digits and a size in bytes")
            files.append((path, sha, int(size)))
            i += 4
        elif argv[i] == "--link" and len(argv) >= i + 3:
            links.append((argv[i + 1], argv[i + 2]))
            i += 3
        else:
            raise SystemExit("usage: m_models.py --file PATH SHA256 BYTES [--file ...] [--link PATH TARGET]")
    if not files:
        raise SystemExit("usage: m_models.py --file PATH SHA256 BYTES [--file ...] [--link PATH TARGET]")
    return files, links


def main(argv: list[str]) -> int:
    files, links = parse(argv)
    t0 = time.monotonic()
    lines, bad = check(files, links)
    for x in lines:
        print(x)
    for x in bad:
        print(f"REFUSED: {x}")
    n = len({(os.stat(p).st_dev, os.stat(p).st_ino) for p, _, _ in files if os.path.exists(p)})
    print(f"checked: {len(files)} files, {n} distinct, {time.monotonic() - t0:.1f} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
