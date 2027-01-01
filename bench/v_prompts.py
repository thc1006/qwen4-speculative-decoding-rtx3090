#!/usr/bin/env python3
"""Phase V's prompts: 100 prompts Phase H's rule ranked just below Phase S's, committed as
bench/prompts/v_prompts.jsonl.

    python3 bench/v_prompts.py build [--cache DIR] [--offline]   choose them and write the file
    python3 bench/v_prompts.py check [--cache DIR] [--offline]   choose them again and compare byte for byte

The rule is Phase H's (bench/h_prompts.py), as Phase S applied it (bench/s_prompts.py): the same three pinned
sources, the same key, the same seed, the same rendering and length limit. Where Phase H took the ten eligible
items of each kind with the lowest keys and Phase S the next ten, Phase V takes the ten after those. An item
whose user message is one of Phase H's or Phase S's, or one already taken, is passed over. Nothing is chosen by
hand.

Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import h_prompts as H  # noqa: E402
import s_prompts as S  # noqa: E402

OUT = ROOT / "bench" / "prompts" / "v_prompts.jsonl"


def select(raws: dict[str, bytes]) -> list[dict]:
    """Per kind, the PER_KIND eligible items with the lowest keys whose text is neither one of Phase H's, one of
    Phase S's, nor one already taken; all of them in key order."""
    taken = {r["user"] for r in H.select(raws)} | {r["user"] for r in S.select(raws)}
    pool = [it for src in H.SOURCES for it in H.items(src, raws[src])]
    chosen = []
    for kind in H.KINDS:
        ok = [it for it in pool if it["kind"] == kind and it["user"].strip() and len(it["user"]) <= H.MAX_CHARS]
        ok.sort(key=lambda it: H.order_key(it["source"], it["source_id"]))
        got = []
        for it in ok:          # Phase H's and Phase S's own are passed over by their texts
            if len(got) == H.PER_KIND:
                break
            if it["user"] not in taken:
                got.append(it)
                taken.add(it["user"])
        if len(got) < H.PER_KIND:
            raise SystemExit(f"kind {kind}: {len(got)} eligible items after Phase S's, fewer than {H.PER_KIND}")
        chosen += got
    out = []
    for it in sorted(chosen, key=lambda it: H.order_key(it["source"], it["source_id"])):
        out.append({"tag": f"{H.TAG_PREFIX[it['source']]}{it['source_id']}_{it['kind']}",
                    "kind": it["kind"], "source": it["source"], "source_id": it["source_id"],
                    "source_line_sha256": it["source_line_sha256"],
                    "order_key": H.order_key(it["source"], it["source_id"]),
                    "license": H.SOURCES[it["source"]]["license"], "system": H.SYSTEM, "user": it["user"]})
    if len({r["tag"] for r in out}) != len(out):
        raise SystemExit("two prompts share a tag")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("build", "check"))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--cache", type=Path, default=H.CACHE)
    a = ap.parse_args(argv)
    data = H.dumps(select({n: H.source_bytes(n, a.cache, a.offline) for n in H.SOURCES}))
    if a.cmd == "build":
        OUT.write_bytes(data)
        print(f"wrote {OUT.relative_to(ROOT)}: {len(data)} bytes, sha256 {H.sha256_bytes(data)}")
        return 0
    have = OUT.read_bytes() if OUT.is_file() else b""
    if have != data:
        print(f"DIFFERS: {OUT.relative_to(ROOT)} sha256 {H.sha256_bytes(have)}, rebuilt {H.sha256_bytes(data)}")
        return 1
    n = data.count(b"\n")
    print(f"same: {OUT.relative_to(ROOT)} sha256 {H.sha256_bytes(data)}, {n} prompts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
