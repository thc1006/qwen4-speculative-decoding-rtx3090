"""Build and check unsloth's Dec 7 shard 1 from our Dec 4 shard 1 plus the MTP bytes only.

    python3 mtp_verify.py OLD_SHARD1 NEW_DIR            build and check (steps 1 to 4)
    python3 mtp_verify.py --record OLD_SHARD1 NEW_DIR   add step 5 to NEW_DIR/mtp_verify.json

The oids are read from Hugging Face's file listing of each revision (the LFS oid is the
file's sha256), not typed here.

Steps (each printed):
1. our shard's tensors from its GGUF header (gguf-py of the #33778 build); the byte range
   [lo, hi) from the first blk.40 tensor by offset to the next tensor after the last one,
   and a check that no other tensor starts or ends inside it;
2. the new revision's header bytes [0, data start) fetched and compared with ours, byte for byte
   (so names, types, shapes and offsets are the same);
3. the new [lo, hi) fetched into NEW_DIR/mtp_bytes.bin; each blk.40 tensor compared old vs new;
4. NEW_DIR/<shard name> = our shard with [lo, hi) replaced; its sha256 compared with the LFS oid
   Hugging Face records for the file at that revision. Equal means the new file is ours outside
   [lo, hi), byte for byte.
5. (--record, without rebuilding anything) both shards' sizes and oids at both revisions, the
   checks that shard 1's oids are the ones step 4 used and that shard 2's oid is the same at
   both revisions, and that NEW_DIR's shard 2 is a hard link to our shard 2 (one inode).
Our shards are opened read-only and never written. Steps 1 to 4 ran on 2026-12-10 and step 5
after them; the script writes NEW_DIR/mtp_verify.json, and a copy of it is committed as
docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

GGUF_PY = Path.home() / "dev/qwen4-builds/a274a3948-pr33778/llama.cpp/gguf-py"
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
OLD_REV = "85a51187d937d87d799be9a10fa30732ee31432c"
NEW_REV = "9bf175881f7277a5721b020e78d42b0983b07cb1"
PATH = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PATH2 = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
UA = {"User-Agent": "Mozilla/5.0 (generic client)"}
CH = 64 << 20


def fetch(a: int, b: int, out) -> None:
    url = f"https://huggingface.co/{REPO}/resolve/{NEW_REV}/{PATH}"
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={a}-{b - 1}",
                                               "Accept-Encoding": "identity"})
    n = 0
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            sys.exit(f"range ignored: HTTP {r.status}")
        while True:
            c = r.read(CH)
            if not c:
                break
            out.write(c)
            n += len(c)
    if n != b - a:
        sys.exit(f"expected {b - a} bytes, got {n}")


def listing(rev: str) -> dict:
    """{path: {"size", "oid"}} of the quant's files at `rev`, from Hugging Face's API."""
    url = f"https://huggingface.co/api/models/{REPO}/tree/{rev}/UD-IQ4_XS"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        files = json.loads(r.read())
    return {f["path"]: {"size": f["size"], "oid": f["lfs"]["oid"]} for f in files if f["type"] == "file"}


def record(old: Path, new_dir: Path) -> int:
    rec_path = new_dir / "mtp_verify.json"
    rec = json.loads(rec_path.read_text())
    trees = {rev: listing(rev) for rev in (OLD_REV, NEW_REV)}
    o2, n2 = old.parent / Path(PATH2).name, new_dir / Path(PATH2).name
    so, sn = o2.stat(), n2.stat()
    checks = {
        "shard1_old_oid_is_the_old_revisions": trees[OLD_REV][PATH]["oid"] == rec["old_oid"],
        "shard1_new_oid_is_the_new_revisions": trees[NEW_REV][PATH]["oid"] == rec["new_oid"] == rec["built_sha256"],
        "shard2_oid_same_at_both_revisions": trees[OLD_REV][PATH2]["oid"] == trees[NEW_REV][PATH2]["oid"],
        "shard2_size_same_at_both_revisions": trees[OLD_REV][PATH2]["size"] == trees[NEW_REV][PATH2]["size"],
        "shard2_new_dir_is_a_hard_link": (so.st_dev, so.st_ino) == (sn.st_dev, sn.st_ino) and so.st_nlink >= 2,
        "shard2_local_size_is_the_listed": so.st_size == trees[NEW_REV][PATH2]["size"],
        "shard1_new_local_size_is_the_listed": (new_dir / old.name).stat().st_size == trees[NEW_REV][PATH]["size"],
    }
    rec.update({"old_rev": OLD_REV,
                "listing": {rev: {p: trees[rev][p] for p in (PATH, PATH2)} for rev in (OLD_REV, NEW_REV)},
                "shard2_link": {"old": f"{old.parent.name}/{o2.name}", "new": f"{new_dir.name}/{n2.name}",
                                "same_inode": (so.st_dev, so.st_ino) == (sn.st_dev, sn.st_ino),
                                "nlink": so.st_nlink, "size": so.st_size},
                "record_checks": checks})
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    for k, v in checks.items():
        print(f"5. {k}: {v}")
    return 0 if all(checks.values()) else 1


def main() -> int:
    if sys.argv[1] == "--record":
        return record(Path(sys.argv[2]), Path(sys.argv[3]))
    sys.path.insert(0, str(GGUF_PY))
    import gguf
    old, new_dir = Path(sys.argv[1]), Path(sys.argv[2])
    tree = listing(NEW_REV)
    new_oid = tree[PATH]["oid"]
    old_oid = listing(OLD_REV)[PATH]["oid"]
    new_dir.mkdir(parents=True, exist_ok=True)
    size = old.stat().st_size
    r = gguf.GGUFReader(str(old), "r")
    data0 = r.data_offset
    ts = sorted(r.tensors, key=lambda t: t.data_offset)
    # gguf-py's ReaderTensor.data_offset is already from the start of the file
    spans = [(t.name, t.data_offset, t.data_offset + t.n_bytes) for t in ts]
    assert spans[0][1] >= data0 and max(s[2] for s in spans) <= size, (spans[0], data0, size)
    mtp = [i for i, s in enumerate(spans) if s[0].startswith("blk.40.")]
    lo = spans[mtp[0]][1]
    hi = spans[mtp[-1] + 1][1] if mtp[-1] + 1 < len(spans) else size
    inside = [s[0] for s in spans if not s[0].startswith("blk.40.") and (lo <= s[1] < hi or lo < s[2] <= hi)]
    print(f"1. {len(spans)} tensors, data starts at {data0}; blk.40: {len(mtp)} tensors, contiguous by offset: "
          f"{mtp == list(range(mtp[0], mtp[-1] + 1))}; range [{lo}, {hi}) = {hi - lo} bytes; other tensors inside: {inside}")
    if inside or mtp != list(range(mtp[0], mtp[-1] + 1)):
        return 1

    hdr = new_dir / "new_header.bin"
    with open(hdr, "wb") as f:
        fetch(0, data0, f)
    with open(old, "rb") as f:
        same_hdr = f.read(data0) == hdr.read_bytes()
    print(f"2. header bytes [0, {data0}) identical at {NEW_REV[:10]}: {same_hdr}")
    if not same_hdr:
        return 1

    mb = new_dir / "mtp_bytes.bin"
    with open(mb, "wb") as f:
        fetch(lo, hi, f)
    changed, same = [], []
    with open(old, "rb") as fo, open(mb, "rb") as fn:
        for i in mtp:
            name, a, b = spans[i]
            fo.seek(a)
            fn.seek(a - lo)
            (same if fo.read(b - a) == fn.read(b - a) else changed).append(name)
    print(f"3. blk.40 tensors changed: {len(changed)}, unchanged: {len(same)} {same}")

    out = new_dir / old.name
    shutil.copyfile(old, out)
    with open(out, "r+b") as f, open(mb, "rb") as m:
        f.seek(lo)
        shutil.copyfileobj(m, f, CH)
        f.flush()
        os.fsync(f.fileno())
    h = hashlib.sha256()
    with open(out, "rb") as f:
        while c := f.read(CH):
            h.update(c)
    print(f"4. built {out.name}: {out.stat().st_size} bytes, sha256 {h.hexdigest()}; equals the Dec 7 oid: "
          f"{h.hexdigest() == new_oid}")
    (new_dir / "mtp_verify.json").write_text(json.dumps({
        "repo": REPO, "new_rev": NEW_REV, "path": PATH, "old_oid": old_oid, "new_oid": new_oid,
        "data_start": data0, "lo": lo, "hi": hi, "blk40_changed": changed, "blk40_unchanged": same,
        "header_identical": same_hdr, "built_sha256": h.hexdigest()}, indent=1))
    return 0 if h.hexdigest() == new_oid else 1


if __name__ == "__main__":
    sys.exit(main())
