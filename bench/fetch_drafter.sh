#!/usr/bin/env bash
# Fetch Phase D's external draft model at a pinned revision and verify it
# (PREREGISTRATION.md, Phase D, D1).
#   bash bench/fetch_drafter.sh   -> models/drafter/Qwen3.5-0.8B-Q8_0.gguf and its .sha256ok
#
# The sha256 and size below are the LFS oid and size Hugging Face's API reports
# for this file at this revision. The script checks that the API still reports
# them before downloading, and that the file it wrote hashes to them after.
set -euo pipefail
REPO=ggml-org/Qwen3.5-0.8B-GGUF
REV=1c0b5292de5ccd62235595d1557c0d70d46c3d9d
FILE=Qwen3.5-0.8B-Q8_0.gguf
SHA256=49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30
SIZE=833590240
cd "$(dirname "$0")/.."
mkdir -p models/drafter
cd models/drafter
path=$FILE
if [ -f "$path" ] && [ "$(stat -c %s "$path")" = "$SIZE" ] && [ -f "$path.sha256ok" ] \
   && [ "$(cut -d' ' -f1 "$path.sha256ok")" = "$SHA256" ]; then
  echo "have $path"; exit 0
fi
curl -fsS "https://huggingface.co/api/models/$REPO/tree/$REV" > .tree.json
listed=$(python3 -I - .tree.json "$FILE" <<'PY'
import json, sys
for f in json.load(open(sys.argv[1])):
    if f.get("type") == "file" and f.get("path") == sys.argv[2]:
        print((f.get("lfs") or {}).get("oid"), f.get("size"))
PY
)
[ "$listed" = "$SHA256 $SIZE" ] || { echo "the API lists $FILE at $REV as '$listed', not '$SHA256 $SIZE'" >&2; exit 1; }
rm -f "$path.sha256ok"
echo "get  $path ($SIZE bytes)"
curl -fL --retry 5 --retry-delay 5 -C - -o "$path" "https://huggingface.co/$REPO/resolve/$REV/$FILE"
got=$(sha256sum "$path" | cut -d' ' -f1)
if [ "$got" != "$SHA256" ]; then echo "SHA MISMATCH $path: $got != $SHA256" >&2; exit 1; fi
echo "$SHA256  $path" > "$path.sha256ok"
echo "ok   $path $SHA256"
