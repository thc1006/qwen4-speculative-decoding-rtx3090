#!/usr/bin/env bash
# Phase L1: baseline decode on host A, no speculation (PREREGISTRATION.md).
#   bash bench/run_l1.sh            -> results/l1_<stamp>/
#   L1_BLOCKS="power threads" bash bench/run_l1.sh   (a subset, for a rerun)
# One llama-bench invocation measures one condition. Blocks run in rounds whose
# order alternates. Every invocation's stdout (jsonl), stderr, and a GPU
# snapshot before and after it are kept; index.tsv lists them in run order.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
BIN=$ROOT/llama.cpp/build/bin/llama-bench
PIN=a274a3948
M=$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
M2=${M/00001-of-00002/00002-of-00002}
BLOCKS=${L1_BLOCKS:-engram power threads depth}
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=$ROOT/results/l1_$STAMP
LOCKS=("$ROOT/.gpu-in-use.lock" "$HOME/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock")
FIXED=(-m "$M" -ngl 999 -fa on -ot per_layer_token_embd=CPU -p 512 -n 128 -r 5 -o jsonl)

die() { echo "REFUSED: $*" >&2; exit 2; }

# ---- preflight: refuse rather than measure something else ------------------
"$BIN" --version 2>&1 | grep -q "commit $PIN" || die "llama-bench is not commit $PIN"
for f in "$M" "$M2"; do
  [ -f "$f.sha256ok" ] || die "$f has no sha256 record from fetch_quant.sh"
  [ "$(stat -c %s "$f")" -gt 0 ] || die "$f is empty"
done
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
[ "$apps" -eq 0 ] || die "the card has $apps compute process(es)"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ "$used" -lt 1000 ] || die "the card already has $used MiB in use"
pl=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1)
[ "${pl%.*}" -eq 420 ] || die "power limit is $pl W, not 420"
load=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' || die "load average is $load"
python3 bench/own_signal.py --any-named llama-server > /dev/null || die "a llama-server is running"
sudo -n true 2>/dev/null || die "sudo -n is needed for the power and drop_caches steps"

# ---- lock, telemetry, and cleanup on every exit ------------------------------
mkdir -p "$OUT"
TAKEN=()
for L in "${LOCKS[@]}"; do
  if ( set -C; printf 'pid=%s phase L1 qwen4 since %s out=%s\n' "$$" "$(date -Iseconds)" "$OUT" > "$L" ) 2>/dev/null; then
    TAKEN+=("$L")
  else
    for T in "${TAKEN[@]}"; do rm -f "$T"; done
    die "lock $L is held: $(cat "$L" 2>/dev/null)"
  fi
done
TELE=""
# each process this driver starts records its own identity before it execs (bench/own_signal.py), and is
# signalled by it alone
IDS=$(mktemp -d)
cleanup() {
  [ -n "$TELE" ] && { python3 bench/own_signal.py --stop 10 "$IDS/tele" > /dev/null 2>&1; wait "$TELE" 2>/dev/null; }
  rm -rf "$IDS"
  sudo -n nvidia-smi -i 0 -pl 420 >/dev/null 2>&1
  local now; now=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1)
  echo "cleanup: power limit now $now W" >> "$OUT/index.tsv"
  for T in "${TAKEN[@]}"; do rm -f "$T"; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

BENCH_TELEMETRY_OUT=$OUT/telemetry.csv bash -c 'python3 bench/own_signal.py --record "$0" "$1" $$ || exit 125; shift; exec "$@"' "$IDS/tele" tele \
  bash bench/gpu_telemetry.sh raw 1 l1 > "$OUT/telemetry.start" 2>&1 &
TELE=$!
sleep 3
[ -s "$OUT/telemetry.csv" ] || die "the telemetry sampler wrote nothing: $(cat "$OUT/telemetry.start")"

{
  echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; uname -a
  echo "llama-bench: $("$BIN" --version 2>&1 | tr '\n' ' ')"
  echo "model: $M"; cat "$M.sha256ok" "$M2.sha256ok"
  nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,power.limit,power.default_limit,clocks.max.sm,clocks.max.mem --format=csv
  free -b; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Hypervisor"
  echo "blocks: $BLOCKS"
} > "$OUT/env.txt" 2>&1

snap() { nvidia-smi --query-gpu=timestamp,power.limit,power.draw,temperature.gpu,clocks.sm,clocks.mem,memory.used,clocks_event_reasons.active --format=csv,noheader; }
printf 'seq\tblock\tround\tname\trc\tstart\tend\targs\n' > "$OUT/index.tsv"
SEQ=0
run() {  # block round name -- extra llama-bench args
  local block=$1 round=$2 name=$3; shift 4
  SEQ=$((SEQ + 1))
  local tag; tag=$(printf '%03d_%s_r%s_%s' "$SEQ" "$block" "$round" "$name")
  local t0; t0=$(date -Iseconds)
  snap > "$OUT/$tag.pre"
  "$BIN" "${FIXED[@]}" "$@" > "$OUT/$tag.jsonl" 2> "$OUT/$tag.err"
  local rc=$?
  snap > "$OUT/$tag.post"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$SEQ" "$block" "$round" "$name" "$rc" "$t0" "$(date -Iseconds)" "$*" >> "$OUT/index.tsv"
  local ts; ts=$(python3 "$ROOT/bench/l1_summary.py" "$OUT/$tag.jsonl" 2>/dev/null)
  echo "[$(date +%T)] $tag rc=$rc $ts"
}
drop_caches() { sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; }
set_power() {
  sudo -n nvidia-smi -i 0 -pl "$1" >/dev/null || die "could not set $1 W"
  local got; got=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1)
  [ "${got%.*}" -eq "$1" ] || die "power limit read back $got W, wanted $1"
}
DEFAULTS=(-ctk q8_0 -ctv q8_0 -d 0 -lzm off -t 12)

for B in $BLOCKS; do
  case $B in
  engram)
    r=0
    for cond in ram lazy lazy ram ram lazy lazy ram; do
      r=$((r + 1)); drop_caches
      if [ "$cond" = ram ]; then run engram "$r" ram -- -ctk q8_0 -ctv q8_0 -d 0 -lzm off -t 12
      else run engram "$r" lazy -- -ctk q8_0 -ctv q8_0 -d 0 -lzm on -t 12; fi
    done ;;
  power)
    for round in 1 2; do
      levels="420 350 280 220"; [ $round = 2 ] && levels="220 280 350 420"
      for w in $levels; do set_power "$w"; run power "$round" "${w}W" -- "${DEFAULTS[@]}"; done
    done
    set_power 420 ;;
  threads)
    for round in 1 2; do
      levels="12 8 4 2 1"; [ $round = 2 ] && levels="1 2 4 8 12"
      for t in $levels; do run threads "$round" "t$t" -- -ctk q8_0 -ctv q8_0 -d 0 -lzm off -t "$t"; done
    done ;;
  depth)
    flip=0
    for round in 1 2; do
      depths="0 16384 32768 65536 131072"; [ $round = 2 ] && depths="131072 65536 32768 16384 0"
      for d in $depths; do
        if [ $flip = 0 ]; then kvs="q8_0 f16"; flip=1; else kvs="f16 q8_0"; flip=0; fi
        for kv in $kvs; do run depth "$round" "d${d}_$kv" -- -ctk "$kv" -ctv "$kv" -d "$d" -lzm off -t 12; done
      done
    done ;;
  *) die "unknown block $B" ;;
  esac
done
echo "done: $OUT"
