"""The ten GSM8K answers and the ten HumanEval entry points of Phase H's prompts, for Phase N's grading.

    python3 analysis/diag/n_answers.py [--cache DIR] > docs/prompts/n_answers.json

Reads the two pinned source files bench/prompts/H_PROMPTS_SOURCE.txt names, from bench/h_prompts.py's
cache (default: the main checkout's bench/h_build/sources), each refused unless its sha256 is the
pinned one, and bench/prompts/h_prompts.jsonl. For each GSM8K prompt: the source line whose sha256
is the prompt's `source_line_sha256`, and the number after "####" in its answer, commas removed.
For each HumanEval prompt: the task's `entry_point`, after checking the task's line the same way.
Nothing else of the sources is kept. Run on 2026-12-15, before any Phase N data; no network.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAIN_CACHE = Path.home() / "dev/qwen4-speculative-decoding-rtx3090/bench/h_build/sources"


def main() -> int:
    cache = Path(sys.argv[sys.argv.index("--cache") + 1]) if "--cache" in sys.argv else MAIN_CACHE
    spec = importlib.util.spec_from_file_location("h_prompts", ROOT / "bench" / "h_prompts.py")
    hp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hp)
    raw = {n: hp.source_bytes(n, cache, True) for n in ("gsm8k", "humaneval")}
    lines = {"gsm8k": raw["gsm8k"].splitlines(), "humaneval": gzip.decompress(raw["humaneval"]).splitlines()}
    out = {"gsm8k": {}, "humaneval": {}, "sources": {n: hp.SOURCES[n]["sha256"] for n in raw}}
    for row in (json.loads(x) for x in (ROOT / "bench/prompts/h_prompts.jsonl").read_text().splitlines()):
        src = row["source"]
        if src not in raw:
            continue
        line = lines[src][row["source_id"]]
        if hashlib.sha256(line).hexdigest() != row["source_line_sha256"]:
            raise SystemExit(f"{row['tag']}: its source line is not the one its sha256 names")
        rec = json.loads(line)
        if src == "gsm8k":
            m = re.search(r"####\s*(-?[\d,]*\.?\d+)\s*$", rec["answer"])
            if not m:
                raise SystemExit(f"{row['tag']}: no number after ####")
            out["gsm8k"][row["tag"]] = m.group(1).replace(",", "")
        else:
            out["humaneval"][row["tag"]] = rec["entry_point"]
    if len(out["gsm8k"]) != 10 or len(out["humaneval"]) != 10:
        raise SystemExit("not ten prompts of each source")
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
