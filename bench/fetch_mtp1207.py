"""Build Phase M's new model file from the old one, fetching only the MTP layer's bytes.

    python3 bench/fetch_mtp1207.py
    python3 bench/fetch_mtp1207.py --old OLD_SHARD1 --new-dir NEW_DIR --registration FILE

The defaults are the registered paths, relative to the repository root: the old
file `models/UD-IQ4_XS/...-00001-of-00002.gguf` and the new file's directory
`models/UD-IQ4_XS-mtp1207`. This does what analysis/diag/mtp_verify.py did once
on 2026-12-10, with refusals in place of its printed checks.

Every registered value is read from Phase M's section of PREREGISTRATION.md,
from its `## Phase M:` heading to the next `## ` heading, its lines joined with
spaces and runs of spaces collapsed, as bench/run_d.sh reads other phases: the
new revision (stated three times, which must agree), the repository, the old
file's path, size and sha256, its second file's size and sha256, the new file's
path, sha256 and size, the second file's size and sha256 at the new revision,
the byte range, the number of tensors in it and the header's length. Each is
read in the one form the section states it and must stand there exactly once.

Steps (each printed):
1. the old first file's size and sha256 against the registered ones;
2. the second file's size and sha256 against the registered ones, and the link
   path in the new directory empty or already the same inode;
3. the old file's GGUF header: the range [lo, hi) from the first `blk.40.`
   tensor by offset to the start of the next tensor after the last one (the end
   of the file if there is none); refused if any other tensor starts inside it,
   or if the range, the tensor count or the header's length is not the
   registered one;
4. the new revision's header bytes [0, data start) by HTTP Range, refused unless
   equal to the old file's byte for byte;
5. a temporary file in the new directory: the old bytes before lo, the new
   revision's [lo, hi) by HTTP Range, the old bytes from hi; hashed as written,
   fsynced, and renamed into place only if its sha256 is the registered one;
6. the second file hard-linked into the new directory;
7. `<file>.sha256ok` beside each file in the new directory, holding
   `<sha256>  <new directory's name>/<file>`, as fetch_quant.sh writes them.

The old files are opened read-only and never written. A new first file already
in place is hashed and kept if it is the registered one, refused otherwise, so a
rerun fetches nothing and replaces nothing. Each refusal prints one line,
`REFUSED: ...`, on stderr and exits 2.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 64 << 20
MTP_PREFIX = "blk.40."
SHARD1_SUFFIX = "-00001-of-00002.gguf"
SHARD2_SUFFIX = "-00002-of-00002.gguf"
USER_AGENT = "Mozilla/5.0 (generic client)"


class Refused(Exception):
    pass


# ---------------------------------------------------------------- registration

HEX40 = r"([0-9a-f]{40})"
HEX64 = r"([0-9a-f]{64})"
COUNT = r"([0-9]{1,3}(?:,[0-9]{3})*)"

# Each pattern is the sentence as the section states it, after joining.
PATTERNS = {
    # "**Why.**": "commit <rev> of `<repo>` changed the first of"
    "why": (r"commit " + HEX40 + r" of `([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)` changed the first of",
            "the new revision and the repository"),
    # "**The two files.**": the old file and its second file
    "old": (r"The old file is the registered one: revision [0-9a-f]{40}, `(models/[^`\s]+)`, "
            + COUNT + r" bytes, sha256 " + HEX64 + r", with its second file, " + COUNT
            + r" bytes, sha256 " + HEX64 + r"\.",
            "the old file's path, size and sha256 and its second file's"),
    # "**The two files.**": the new file
    "new": (r"The new file is revision " + HEX40 + r"'s first file, `(models/[^`\s]+)`, sha256 `"
            + HEX64 + r"`, " + COUNT + r" bytes\.",
            "the new file's revision, path, sha256 and size"),
    # "**The two files.**": the second file at the new revision
    "shard2": (r"Hugging Face's listing gives that revision's second file the same size and sha256 as "
               r"the old revision's, " + COUNT + r" bytes, sha256 " + HEX64
               + r", and the new directory holds it as a hard link to the old one",
               "the second file's size and sha256 at the new revision"),
    # "**The two files.**": the range and the tensors in it
    "range": (r"the bytes \[([0-9]+), ([0-9]+)\), which hold the ([0-9]+) tensors of `blk\.40`, "
              r"the MTP layer, and no other tensor,",
              "the byte range and its number of tensors"),
    # "**The two files.**": the header's length
    "header": (r"The header, bytes \[0, ([0-9]+)\), is the same at both revisions",
               "the header's length"),
    # "**What the harness must do.**", first bullet
    "bullet": (r"fetching only the MTP layer's bytes at " + HEX40 + r", and refuses unless the header",
               "the revision the harness fetches"),
}


def phase_m_section(text: str) -> str:
    """From the line starting `## Phase M:` to the next line starting `## `."""
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines) if ln.startswith("## Phase M:")]
    if len(starts) != 1:
        raise Refused(f"the registration has {len(starts)} lines starting `## Phase M:`, not one")
    out = [lines[starts[0]]]
    for ln in lines[starts[0] + 1:]:
        if ln.startswith("## "):
            break
        out.append(ln)
    return "\n".join(out)


def joined(section: str) -> str:
    """The section's lines joined with spaces, runs of spaces collapsed."""
    return re.sub(r" +", " ", " ".join(section.split("\n")))


def once(reg: str, key: str) -> tuple:
    pattern, what = PATTERNS[key]
    found = re.findall(pattern, reg)
    if len(found) != 1:
        raise Refused(f"Phase M's section states {what} {len(found)} times in the form read, not once")
    m = found[0]
    return m if isinstance(m, tuple) else (m,)


def whole(count: str) -> int:
    return int(count.replace(",", ""))


def registered(text: str) -> dict:
    """The registered values, each read from Phase M's section exactly once."""
    reg = joined(phase_m_section(text))
    why_rev, repo = once(reg, "why")
    old_path, old_size, old_sha, old2_size, old2_sha = once(reg, "old")
    new_rev, new_path, new_sha, new_size = once(reg, "new")
    new2_size, new2_sha = once(reg, "shard2")
    lo, hi, n_mtp = once(reg, "range")
    (data_start,) = once(reg, "header")
    (bullet_rev,) = once(reg, "bullet")
    if not why_rev == new_rev == bullet_rev:
        raise Refused(f"Phase M's section names three new revisions: {why_rev}, {new_rev}, {bullet_rev}")
    if (whole(new2_size), new2_sha) != (whole(old2_size), old2_sha):
        raise Refused("Phase M's section gives the second file another size or sha256 at the new revision")
    if whole(new_size) != whole(old_size):
        raise Refused("Phase M's section gives the new file another size than the old one")
    for p in (old_path, new_path):
        if not p.endswith(SHARD1_SUFFIX):
            raise Refused(f"the registered path {p} is not a first file ({SHARD1_SUFFIX})")
    if Path(old_path).name != Path(new_path).name:
        raise Refused(f"the registered old and new files have different names: {old_path}, {new_path}")
    return {
        "repo": repo, "rev": new_rev,
        "old_path": old_path, "old_size": whole(old_size), "old_sha": old_sha,
        "new_path": new_path, "new_size": whole(new_size), "new_sha": new_sha,
        "shard2_size": whole(old2_size), "shard2_sha": old2_sha,
        "lo": int(lo), "hi": int(hi), "n_mtp": int(n_mtp), "data_start": int(data_start),
    }


# ---------------------------------------------------------------- GGUF header

GGUF_MAGIC = b"GGUF"
# value type -> struct format of a scalar
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}
T_STRING, T_ARRAY = 8, 9


class _Reader:
    def __init__(self, f):
        self.f = f
        self.pos = 0

    def take(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise Refused(f"the GGUF header ends early at byte {self.pos + len(b)}")
        self.pos += n
        return b

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        if n > 1 << 24:
            raise Refused(f"a GGUF string of {n} bytes at byte {self.pos}")
        return self.take(n).decode("utf-8", errors="replace")

    def value(self, t: int):
        if t in SCALARS:
            return self.unpack(SCALARS[t])
        if t == T_STRING:
            return self.string()
        if t == T_ARRAY:
            et, n = self.unpack("<I"), self.unpack("<Q")
            if et == T_ARRAY:
                raise Refused("a GGUF array of arrays")
            return [self.value(et) for _ in range(n)]
        raise Refused(f"GGUF value type {t} at byte {self.pos}")


def read_gguf(path: Path) -> dict:
    """GGUF v3 header: {"kv", "tensors": [(name, absolute offset)], "data_start"}."""
    with open(path, "rb") as f:
        r = _Reader(f)
        if r.take(4) != GGUF_MAGIC:
            raise Refused(f"{path} is not a GGUF file")
        version = r.unpack("<I")
        if version != 3:
            raise Refused(f"{path} is GGUF version {version}, not 3")
        n_tensors, n_kv = r.unpack("<Q"), r.unpack("<Q")
        kv = {}
        for _ in range(n_kv):
            key = r.string()
            kv[key] = r.value(r.unpack("<I"))
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.unpack("<I")
            for _ in range(n_dims):
                r.unpack("<Q")
            r.unpack("<I")  # type
            infos.append((name, r.unpack("<Q")))
        align = kv.get("general.alignment", 32)
        if not isinstance(align, int) or align <= 0:
            raise Refused(f"general.alignment is {align!r}")
        data_start = -(-r.pos // align) * align
    return {"kv": kv, "data_start": data_start,
            "tensors": [(name, data_start + off) for name, off in infos]}


def mtp_range(tensors: list, size: int) -> tuple[int, int, int]:
    """[lo, hi) of the blk.40 tensors and their count; refused if another tensor starts inside."""
    mtp = sorted(off for name, off in tensors if name.startswith(MTP_PREFIX))
    if not mtp:
        raise Refused("the old file has no blk.40 tensor")
    lo, last = mtp[0], mtp[-1]
    after = [off for name, off in tensors if not name.startswith(MTP_PREFIX) and off > last]
    hi = min(after) if after else size
    inside = sorted(name for name, off in tensors if not name.startswith(MTP_PREFIX) and lo <= off < hi)
    if inside:
        raise Refused(f"tensors other than blk.40's start inside [{lo}, {hi}): {', '.join(inside)}")
    if hi > size:
        raise Refused(f"the range [{lo}, {hi}) ends past the file's {size} bytes")
    return lo, hi, len(mtp)


# ---------------------------------------------------------------- hashing, fetching

def sha256_of(path: Path, label: str) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    t0 = time.monotonic()
    with open(path, "rb") as f:
        while c := f.read(CHUNK):
            h.update(c)
            n += len(c)
    dt = time.monotonic() - t0
    rate = n / dt / (1 << 20) if dt > 0 else float("inf")
    print(f"   sha256 of {label}: {n} bytes in {dt:.1f} s ({rate:.0f} MiB/s)", flush=True)
    return h.hexdigest(), n


def open_range(url: str, start: int, end: int):
    """The response to a GET of bytes [start, end); has .status and .read(n)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end - 1}",
                                               "Accept-Encoding": "identity"})
    return urllib.request.urlopen(req, timeout=120)


def fetch(opener, url: str, start: int, end: int, sink) -> None:
    """Bytes [start, end) of url into sink(chunk); refused unless a 206 of exactly end - start bytes."""
    want = end - start
    n = 0
    try:
        with opener(url, start, end) as r:
            if r.status != 206:
                raise Refused(f"bytes [{start}, {end}) of {url}: HTTP {r.status}, not 206 (the range was not served)")
            while n <= want:
                c = r.read(min(CHUNK, want + 1 - n))
                if not c:
                    break
                n += len(c)
                if n > want:
                    break
                sink(c)
    except (urllib.error.URLError, OSError) as e:
        raise Refused(f"bytes [{start}, {end}) of {url}: {e}") from None
    if n != want:
        raise Refused(f"bytes [{start}, {end}) of {url}: expected {want} bytes, got {n if n <= want else 'more'}")


def copy_range(src, start: int, end: int, sink) -> None:
    src.seek(start)
    left = end - start
    while left:
        c = src.read(min(CHUNK, left))
        if not c:
            raise Refused(f"the old file ends before byte {end}")
        sink(c)
        left -= len(c)


# ---------------------------------------------------------------- the build

def build(args, opener) -> int:
    reg = registered(Path(args.registration).read_text(encoding="utf-8"))
    old = Path(args.old) if args.old else ROOT / reg["old_path"]
    new_dir = Path(args.new_dir) if args.new_dir else ROOT / Path(reg["new_path"]).parent
    name = Path(reg["new_path"]).name
    if old.name != name:
        raise Refused(f"the old file is named {old.name}, the registered one {name}")
    name2 = name[: -len(SHARD1_SUFFIX)] + SHARD2_SUFFIX
    old2, new1, new2 = old.parent / name2, new_dir / name, new_dir / name2
    hf_path = reg["old_path"].removeprefix("models/")
    url = f"https://huggingface.co/{reg['repo']}/resolve/{reg['rev']}/{hf_path}"
    print(f"registered: {reg['repo']} at {reg['rev']}; new file {reg['new_path']} sha256 {reg['new_sha']}; "
          f"range [{reg['lo']}, {reg['hi']}) of {reg['n_mtp']} tensors; header [0, {reg['data_start']})", flush=True)

    print(f"1. old first file {old}", flush=True)
    size = old.stat().st_size
    if size != reg["old_size"]:
        raise Refused(f"{old} is {size} bytes, the registered old file {reg['old_size']}")
    sha, _ = sha256_of(old, old.name)
    if sha != reg["old_sha"]:
        raise Refused(f"{old} has sha256 {sha}, the registered old file {reg['old_sha']}")
    print(f"   the registered old file: {size} bytes, sha256 {sha}", flush=True)

    print(f"2. second file {old2}", flush=True)
    size2 = old2.stat().st_size
    if size2 != reg["shard2_size"]:
        raise Refused(f"{old2} is {size2} bytes, the registered second file {reg['shard2_size']}")
    sha2, _ = sha256_of(old2, old2.name)
    if sha2 != reg["shard2_sha"]:
        raise Refused(f"{old2} has sha256 {sha2}, the registered second file {reg['shard2_sha']}")
    print(f"   the registered second file: {size2} bytes, sha256 {sha2}", flush=True)
    if os.path.lexists(new2):
        if not os.path.samefile(new2, old2):
            raise Refused(f"{new2} exists and is not {old2} (another inode); remove it by hand")
        print(f"   {new2} is already a link to it", flush=True)

    print(f"3. GGUF header of {old.name}", flush=True)
    g = read_gguf(old)
    lo, hi, n_mtp = mtp_range(g["tensors"], size)
    print(f"   {len(g['tensors'])} tensors, data starts at {g['data_start']}; blk.40: {n_mtp} tensors, "
          f"range [{lo}, {hi}) = {hi - lo} bytes, no other tensor inside", flush=True)
    if (lo, hi) != (reg["lo"], reg["hi"]):
        raise Refused(f"the blk.40 range is [{lo}, {hi}), the registered one [{reg['lo']}, {reg['hi']})")
    if n_mtp != reg["n_mtp"]:
        raise Refused(f"the range holds {n_mtp} blk.40 tensors, the registration {reg['n_mtp']}")
    if g["data_start"] != reg["data_start"]:
        raise Refused(f"the header is [0, {g['data_start']}), the registered one [0, {reg['data_start']})")

    new_dir.mkdir(exist_ok=True)
    if os.path.lexists(new1):
        print(f"4-5. {new1} exists", flush=True)
        have, _ = sha256_of(new1, new1.name)
        if have != reg["new_sha"]:
            raise Refused(f"{new1} exists with sha256 {have}, not the registered {reg['new_sha']}; "
                          f"remove it by hand")
        print("   the registered new file; nothing fetched", flush=True)
    else:
        print(f"4. header bytes [0, {g['data_start']}) at {reg['rev']}", flush=True)
        got = bytearray()
        fetch(opener, url, 0, g["data_start"], got.extend)
        with open(old, "rb") as f:
            mine = f.read(g["data_start"])
        if bytes(got) != mine:
            diff = next((i for i, (a, b) in enumerate(zip(got, mine)) if a != b), min(len(got), len(mine)))
            raise Refused(f"the header at {reg['rev']} differs from the old file's at byte {diff}")
        print("   the same as the old file's, byte for byte", flush=True)

        free = shutil.disk_usage(new_dir).free
        if free < size:
            raise Refused(f"{new_dir} has {free} bytes free, the new file needs {size}")
        print(f"5. building {new1}: old [0, {lo}), fetched [{lo}, {hi}), old [{hi}, {size})", flush=True)
        fd, tmp = tempfile.mkstemp(dir=new_dir, prefix=f".{name}.", suffix=".part")
        try:
            h = hashlib.sha256()
            t0 = time.monotonic()
            with os.fdopen(fd, "wb") as out, open(old, "rb") as src:
                def sink(c):
                    out.write(c)
                    h.update(c)
                copy_range(src, 0, lo, sink)
                fetch(opener, url, lo, hi, sink)
                copy_range(src, hi, size, sink)
                out.flush()
                os.fsync(out.fileno())
            built, dt = h.hexdigest(), time.monotonic() - t0
            print(f"   sha256 of the built file, while writing: {size} bytes in {dt:.1f} s", flush=True)
            if os.path.getsize(tmp) != reg["new_size"]:
                raise Refused(f"the built file is {os.path.getsize(tmp)} bytes, the registered {reg['new_size']}")
            if built != reg["new_sha"]:
                raise Refused(f"the built file has sha256 {built}, not the registered {reg['new_sha']}")
            os.link(tmp, new1)
        finally:
            os.unlink(tmp)
        dfd = os.open(new_dir, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
        print(f"   sha256 {built}, the registered one; in place", flush=True)

    print(f"6. {new2} -> {old2}", flush=True)
    if not os.path.lexists(new2):
        os.link(old2, new2)
    if not os.path.samefile(new2, old2):
        raise Refused(f"{new2} is not {old2} (another inode)")
    print(f"   one inode, {os.stat(new2).st_nlink} links", flush=True)

    print("7. check files", flush=True)
    for path, digest in ((new1, reg["new_sha"]), (new2, reg["shard2_sha"])):
        check = path.with_name(path.name + ".sha256ok")
        check.write_text(f"{digest}  {new_dir.name}/{path.name}\n")
        print(f"   {check.name}: {digest}  {new_dir.name}/{path.name}", flush=True)
    print(f"done: {new1}", flush=True)
    return 0


def main(argv=None, opener=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", help="the old first file (default: the registered path)")
    ap.add_argument("--new-dir", help="the new file's directory (default: the registered one)")
    ap.add_argument("--registration", default=str(ROOT / "PREREGISTRATION.md"))
    args = ap.parse_args(argv)
    try:
        return build(args, opener or open_range)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return 2
    except OSError as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
