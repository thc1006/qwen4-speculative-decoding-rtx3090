"""Build and check unsloth's Dec 7 shard 1 from our Dec 4 shard 1 plus the MTP bytes only.

    python3 mtp_verify.py OLD_SHARD1 NEW_DIR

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
Our shard is opened read-only and never written. Run on 2026-12-10; the JSON it wrote is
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

sys.path.insert(0, str(Path.home() / "dev/qwen4-builds/a274a3948-pr33778/llama.cpp/gguf-py"))
import gguf  # noqa: E402

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
NEW_REV = "9bf175881f7277a5721b020e78d42b0983b07cb1"
PATH = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
NEW_OID = "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"
OLD_OID = "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c"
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


def main() -> int:
    old, new_dir = Path(sys.argv[1]), Path(sys.argv[2])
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
          f"{h.hexdigest() == NEW_OID}")
    (new_dir / "mtp_verify.json").write_text(json.dumps({
        "repo": REPO, "new_rev": NEW_REV, "path": PATH, "old_oid": OLD_OID, "new_oid": NEW_OID,
        "data_start": data0, "lo": lo, "hi": hi, "blk40_changed": changed, "blk40_unchanged": same,
        "header_identical": same_hdr, "built_sha256": h.hexdigest()}, indent=1))
    return 0 if h.hexdigest() == NEW_OID else 1


if __name__ == "__main__":
    sys.exit(main())
