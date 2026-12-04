#!/usr/bin/env bash
# Smoke test: does Qwen4-35B-A3B load and decode on this card at all, before any phase.
#   ./smoke.sh            -> logs/smoke_<stamp>/
# It checks four things and prints a verdict line for each:
#   load     the server starts and reports healthy
#   vram     memory used on the card after load
#   repeat   greedy decoding of one prompt twice gives byte-identical text
#   mtp      with --spec-type draft-mtp the server attaches a drafter and drafts
# llama.cpp #33687 (CUDA 13.1, sm_86, MoE matmul "invalid argument") would end the
# server during the first request, so `repeat` also covers it.
set -euo pipefail
cd "$(dirname "$0")"
BIN=llama.cpp/build/bin/llama-server
M=models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
PORT=18190
OUT=logs/smoke_$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"
COMMON=(-m "$M" --host 127.0.0.1 --port "$PORT" -ngl 999 -c 8192 -fa on
        -ctk q8_0 -ctv q8_0 --parallel 1 --jinja --fit off --no-webui
        -ot per_layer_token_embd=CPU --lazy-mode off)

ask() {  # $1 = output file
  curl -s --max-time 600 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' -d @- > "$1" <<'JSON'
{"messages":[{"role":"system","content":"You write production Python."},
 {"role":"user","content":"Write a Python function that parses an ISO 8601 duration such as P3DT4H5M into seconds, with a docstring and three doctest examples."}],
 "max_tokens":256,"temperature":0,"top_k":1,"seed":1,"cache_prompt":false,
 "chat_template_kwargs":{"enable_thinking":false}}
JSON
}

run_server() {  # $1 = label, rest = extra args
  local label=$1; shift
  "$BIN" "${COMMON[@]}" "$@" > "$OUT/server_$label.log" 2>&1 &
  SPID=$!
  for _ in $(seq 1 600); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
    kill -0 "$SPID" 2>/dev/null || { echo "load $label: FAIL (server exited)"; tail -20 "$OUT/server_$label.log"; return 1; }
    sleep 1
  done
  echo "load $label: FAIL (not healthy in 600 s)"; return 1
}
stop_server() { kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }
trap stop_server EXIT

run_server base
echo "load base: OK"
nvidia-smi --query-gpu=memory.used,memory.total,power.limit --format=csv,noheader | sed 's/^/vram base: /'
ask "$OUT/r1.json"; ask "$OUT/r2.json"
python3 - "$OUT" <<'PY'
import json, sys
o = sys.argv[1]
a, b = (json.load(open(f"{o}/r{i}.json")) for i in (1, 2))
ta, tb = (x["choices"][0]["message"]["content"] for x in (a, b))
print("repeat:", "OK identical" if ta == tb else "FAIL differ",
      f"({len(ta)} chars, {a['usage']['completion_tokens']} tokens,",
      f"{a['timings']['predicted_per_second']:.1f} tok/s first, {b['timings']['predicted_per_second']:.1f} second)")
print("--- first 400 chars ---"); print(ta[:400])
PY
stop_server

run_server mtp1 --spec-type draft-mtp --spec-draft-n-max 1
ask "$OUT/m1.json"
python3 - "$OUT" <<'PY'
import json, sys
o = sys.argv[1]
m = json.load(open(f"{o}/m1.json")); r = json.load(open(f"{o}/r1.json"))
t = m["timings"]
same = m["choices"][0]["message"]["content"] == r["choices"][0]["message"]["content"]
print("mtp: draft_n", t.get("draft_n"), "accepted", t.get("draft_n_accepted"),
      f"{t['predicted_per_second']:.1f} tok/s", "| text vs base:", "identical" if same else "DIFFERS")
PY
grep -iE "mtp|draft|spec" "$OUT/server_mtp1.log" | head -8 | sed 's/^/mtp log: /'
stop_server
echo "logs: $OUT"
