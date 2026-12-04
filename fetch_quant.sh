#!/usr/bin/env bash
# Fetch one Unsloth quant of Qwen4-35B-A3B at a pinned revision, and verify each
# file against the sha256 Hugging Face records for it (the LFS oid).
#   ./fetch_quant.sh UD-IQ4_XS
set -euo pipefail
REPO=unsloth/Qwen4-35B-A3B-GGUF
REV=85a51187d937d87d799be9a10fa30732ee31432c
Q=${1:?quant name, e.g. UD-IQ4_XS}
cd "$(dirname "$0")/models"
curl -fsS "https://huggingface.co/api/models/$REPO/tree/$REV/$Q" > ".tree_$Q.json"
python3 - "$Q" <<'PY' > ".want_$Q.txt"
import json, sys
q = sys.argv[1]
for f in json.load(open(f".tree_{q}.json")):
    if f["type"] == "file" and f["path"].endswith(".gguf"):
        print(f["lfs"]["oid"], f["size"], f["path"])
PY
test -s ".want_$Q.txt"
while read -r oid size path; do
  mkdir -p "$(dirname "$path")"
  if [ -f "$path" ] && [ "$(stat -c %s "$path")" = "$size" ] && [ -f "$path.sha256ok" ]; then
    echo "have $path"; continue
  fi
  echo "get  $path ($size bytes)"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$path" \
    "https://huggingface.co/$REPO/resolve/$REV/$path"
  got=$(sha256sum "$path" | cut -d' ' -f1)
  if [ "$got" != "$oid" ]; then echo "SHA MISMATCH $path: $got != $oid" >&2; exit 1; fi
  echo "$oid  $path" > "$path.sha256ok"
  echo "ok   $path $oid"
done < ".want_$Q.txt"
