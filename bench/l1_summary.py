"""One line per llama-bench jsonl file: each test's mean rate, for the run log."""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
parts = []
for r in rows:
    kind = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
    parts.append(f"{kind}@d{r['n_depth']}={r['avg_ts']:.2f}")
print(" ".join(parts))
