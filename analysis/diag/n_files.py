"""Phase N's two model files, read from their GGUF headers, and the record Phase N's text cites.

    python3 analysis/diag/n_files.py > docs/weights/n_files.json

Reads, and never writes, two files under models/ of the main checkout:

- Qwen3.6: models/qwen36-mtp/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf, with the REV, EXPECTED and
  SHA256SUMS.local written beside it when it was downloaded. The script refuses unless the sha256
  in SHA256SUMS.local is the LFS oid in EXPECTED and the file's size is the size there. It does not
  hash the file again.
- Qwen4: the new first file of Phase M, models/UD-IQ4_XS-mtp1207/...-00001-of-00002.gguf, whose
  sha256 and size are those of docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json; its size is checked.

From each header, with gguf-py of the #33778 build (for Qwen4 the second file's too, which holds the
per-layer token table) (a tensor's `data_offset` counts from the
start of the file): the architecture, the block count, the number of MTP (nextn) layers, every
tensor of the MTP layer with its type, size and offset, the bytes of every tensor by type, the
tokenizer (model, pre-tokenizer, token count, and the sha256 of the token list and of the merges,
each joined with newlines), the BOS and EOS ids, the chat template's sha256, and what the template
renders for a system and a user message with `add_generation_prompt` and no other variable, whole, and
what of it follows the user's message: the opening of the assistant's turn, which shows whether
thinking is on by default. And, over every split, each group of tensors (the MTP layer, norms, routed
experts, shared expert, router, attention and linear attention, hyper-connections, per-layer
embeddings, embeddings and output) with its elements, bytes and types, and the types of the routed
experts' gate, up and down tensors over the main layers, one count a layer. The template is
rendered with jinja2, with `raise_exception` and a `generation` block tag that renders its body,
as Hugging Face's renderer provides them; nothing else is defined.

Run on 2026-12-15 on the benchmark host, before any Phase N data; no GPU is used.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import jinja2
from jinja2.ext import Extension

GGUF_PY = Path.home() / "dev/qwen4-builds/a274a3948-pr33778/llama.cpp/gguf-py"
MAIN = Path.home() / "dev/qwen4-speculative-decoding-rtx3090"
ROOT = Path(__file__).resolve().parents[2]
Q36_DIR = "models/qwen36-mtp"
Q36_NAME = "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
Q36_REPO = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"
Q4_RECORD = "docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json"
Q4_DIR = "models/UD-IQ4_XS-mtp1207"
SAMPLE = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello."}]


class Generation(Extension):
    """`{% generation %}...{% endgeneration %}`: the body, rendered as it stands."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body).set_lineno(lineno)


def raise_exception(msg):
    raise jinja2.TemplateError(msg)


def rendered(template: str) -> tuple[str, str]:
    """(the whole prompt the template renders for SAMPLE with the generation prompt, and what it writes after
    the user's message: the opening of the assistant's turn)."""
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    t = env.from_string(template)
    full = t.render(messages=SAMPLE, add_generation_prompt=True, bos_token="", eos_token="")
    bare = t.render(messages=SAMPLE, add_generation_prompt=False, bos_token="", eos_token="")
    if not full.startswith(bare):
        raise SystemExit("the generation prompt does not extend the rendered conversation")
    return full, full[len(bare):]


def group(name: str, mtp_prefix: str | None) -> str:
    """The group a tensor counts in for bits per weight, by its name: the MTP layer first, then norms."""
    base = name.split(".", 2)[2] if name.startswith("blk.") else name
    if mtp_prefix and name.startswith(mtp_prefix):
        return "MTP layer"
    if "norm" in base:
        return "norms"
    if base.endswith("_exps.weight"):
        return "routed experts"
    if "_shexp" in base:
        return "shared expert"
    if base.startswith("ffn_gate_inp"):
        return "router"
    if base.startswith(("attn_", "ssm_", "indexer.")):
        return "attention and linear attention"
    if base.startswith(("hc_", "output_hc_")):
        return "hyper-connections"
    if base.startswith(("ple_", "per_layer_token_embd")):
        return "per-layer embeddings"
    if base in ("token_embd.weight", "output.weight"):
        return "embeddings and output"
    raise SystemExit(f"{name}: no group")


def groups(paths: list[Path], mtp_prefix: str | None) -> dict:
    """{group: {elements, bytes, types: {type: tensors}}} over every tensor of every split, and the routed
    experts' gate, up and down types over the main layers, {tensor: {type: layers}}."""
    sys.path.insert(0, str(GGUF_PY))
    from gguf import GGUFReader
    out: dict = {}
    routed: dict = {}
    for path in paths:
        for t in GGUFReader(str(path)).tensors:
            g = out.setdefault(group(t.name, mtp_prefix), {"elements": 0, "bytes": 0, "types": {}})
            g["elements"] += int(t.n_elements)
            g["bytes"] += int(t.n_bytes)
            g["types"][t.tensor_type.name] = g["types"].get(t.tensor_type.name, 0) + 1
            base = t.name.split(".", 2)[2] if t.name.startswith("blk.") else ""
            if base.endswith("_exps.weight") and not (mtp_prefix and t.name.startswith(mtp_prefix)):
                k = base.split(".")[0]
                routed.setdefault(k, {})
                routed[k][t.tensor_type.name] = routed[k].get(t.tensor_type.name, 0) + 1
    for g in out.values():
        g["types"] = dict(sorted(g["types"].items()))
    return {"groups": dict(sorted(out.items())), "routed_experts_by_layer": dict(sorted(routed.items()))}


def header(path: Path, splits: list[Path]) -> dict:
    sys.path.insert(0, str(GGUF_PY))
    from gguf import GGUFReader
    r = GGUFReader(str(path))
    f = r.fields

    def val(k):
        return f[k].contents() if k in f else None
    arch = val("general.architecture")
    blocks = val(f"{arch}.block_count")
    nextn = val(f"{arch}.nextn_predict_layers")
    mtp = [t for t in r.tensors if nextn and t.name.startswith(f"blk.{blocks - nextn}.")]
    by_type: dict = {}
    for t in r.tensors:
        by_type[t.tensor_type.name] = by_type.get(t.tensor_type.name, 0) + int(t.n_bytes)
    end = max(int(t.data_offset) + int(t.n_bytes) for t in r.tensors)
    if end != path.stat().st_size:
        raise SystemExit(f"{path}: the last tensor ends at {end}, not at the file's end")
    tmpl = val("tokenizer.chat_template")
    toks, merges = val("tokenizer.ggml.tokens"), val("tokenizer.ggml.merges") or []
    return {
        "architecture": arch, "block_count": blocks, "nextn_predict_layers": nextn, "tensor_count": len(r.tensors),
        "mtp_layer": [{"name": t.name, "type": t.tensor_type.name, "bytes": int(t.n_bytes),
                       "offset": int(t.data_offset)} for t in mtp],
        "bytes_by_type": dict(sorted(by_type.items())),
        "tokenizer": {"model": val("tokenizer.ggml.model"), "pre": val("tokenizer.ggml.pre"), "tokens": len(toks),
                      "tokens_sha256": hashlib.sha256("\n".join(toks).encode()).hexdigest(),
                      "merges": len(merges),
                      "merges_sha256": hashlib.sha256("\n".join(merges).encode()).hexdigest(),
                      "bos": val("tokenizer.ggml.bos_token_id"), "eos": val("tokenizer.ggml.eos_token_id")},
        "chat_template_sha256": hashlib.sha256(tmpl.encode()).hexdigest(),
        "rendered": rendered(tmpl)[0],
        "generation_opening": rendered(tmpl)[1],
        "splits": [p.name for p in splits],
        **groups(splits, f"blk.{blocks - nextn}." if nextn else None),
    }


def main() -> int:
    d = MAIN / Q36_DIR
    rev = (d / "REV").read_text().strip()
    oid, size = (d / "EXPECTED").read_text().split()
    got = (d / "SHA256SUMS.local").read_text().split()
    if got != [oid, Q36_NAME]:
        raise SystemExit(f"{d}/SHA256SUMS.local gives {got}, not the oid {oid} for {Q36_NAME}")
    q36 = d / Q36_NAME
    if q36.stat().st_size != int(size):
        raise SystemExit(f"{q36}: {q36.stat().st_size} bytes, not {size}")
    rec = json.loads((ROOT / Q4_RECORD).read_text(encoding="utf-8"))
    q4_rel = f"{Q4_DIR}/{Path(rec['path']).name}"
    q4_size = rec["listing"][rec["new_rev"]][rec["path"]]["size"]
    q4 = MAIN / q4_rel
    if q4.stat().st_size != q4_size:
        raise SystemExit(f"{q4}: {q4.stat().st_size} bytes, not {q4_size}")
    out = {
        "qwen36": {"repo": Q36_REPO, "revision": rev, "path": f"{Q36_DIR}/{Q36_NAME}", "sha256": oid,
                   "bytes": int(size), "sha256_from": "SHA256SUMS.local, equal to EXPECTED's LFS oid",
                   **header(q36, [q36])},
        "qwen4": {"repo": rec["repo"], "revision": rec["new_rev"], "path": q4_rel, "sha256": rec["new_oid"],
                  "bytes": q4_size, "sha256_from": Q4_RECORD,
                  **header(q4, [q4, q4.with_name(q4.name.replace("00001-of-00002", "00002-of-00002"))])},
    }
    out["same_tokenizer"] = all(out["qwen36"]["tokenizer"][k] == out["qwen4"]["tokenizer"][k]
                                for k in ("model", "tokens", "tokens_sha256", "merges", "merges_sha256"))
    json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
