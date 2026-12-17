"""Phase P's record of the row length and type of every tensor of Qwen4's new file, read from its GGUF
headers, which analysis/p_predictions.py reads to place each product on either side of the build's
dispatch thresholds.

    python3 analysis/diag/p_rows.py > docs/weights/p_rows.json

Reads, and never writes, the two files of Phase M's new file under models/UD-IQ4_XS-mtp1207/ of the
main checkout, whose sha256 and size are those of docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json; the
sizes are checked, the files are not hashed again. From each header, with gguf-py of Phase N's build
(4897f076), every tensor's name, type and shape (`ReaderTensor.shape`, the GGUF order, so that
`shape[0]` is the length of a row, `ne00`); no tensor data and no offset is read. The record keeps
the tensors in the files' order, the first file's before the second's, with the file each is in.

Run on 2026-12-17 on the benchmark host, before any Phase P data; no GPU is used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

GGUF_PY = Path.home() / "dev/qwen4-builds/4897f076/llama.cpp/gguf-py"
MAIN = Path.home() / "dev/qwen4-speculative-decoding-rtx3090"
ROOT = Path(__file__).resolve().parents[2]
RECORD = "docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json"
DIR = "models/UD-IQ4_XS-mtp1207"
NAMES = ("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")


def sizes() -> dict[str, int]:
    """Each file's size as the verification record gives it."""
    w = json.loads((ROOT / RECORD).read_text(encoding="utf-8"))
    first = w["listing"][w["new_rev"]]["UD-IQ4_XS/" + NAMES[0]]["size"]
    return {NAMES[0]: first, NAMES[1]: w["shard2_link"]["size"]}


def tensors(path: Path) -> list[dict]:
    sys.path.insert(0, str(GGUF_PY))
    from gguf import GGUFReader
    return [{"name": t.name, "type": t.tensor_type.name, "shape": [int(x) for x in t.shape]}
            for t in GGUFReader(str(path), "r").tensors]


def main() -> int:
    want = sizes()
    out = {"model": DIR, "files": list(NAMES), "gguf_py": "4897f076", "tensors": []}
    for name in NAMES:
        path = MAIN / DIR / name
        if path.stat().st_size != want[name]:
            raise SystemExit(f"{path}: {path.stat().st_size} bytes, the record says {want[name]}")
        for t in tensors(path):
            out["tensors"].append({"file": name, **t})
    out["tensor_count"] = len(out["tensors"])
    sys.stdout.write(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
