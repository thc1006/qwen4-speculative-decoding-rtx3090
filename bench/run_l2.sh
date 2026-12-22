#!/usr/bin/env bash
# Phase L2: how the n-gram table is read, and what the page cache does to it
# (PREREGISTRATION.md, phase L2).
#   bash bench/run_l2.sh            -> results/l2_<stamp>/
# Three conditions, six rounds, each round one of the six orders of the three.
# llama-bench runs pinned to vCPUs 0-7 with -t 8; the telemetry sampler runs on
# vCPU 11 at idle priority. Per invocation it keeps: llama-bench jsonl and
# stderr, GNU time's fault counts, and /proc/vmstat, /proc/pressure/memory,
# /proc/meminfo and fincore of both model files before and after.
# Stop it with TERM. Started in the background, bash leaves SIGINT ignored for
# it (no job control), so an INT is not seen; TERM runs the cleanup below.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
BIN=$ROOT/llama.cpp/build/bin/llama-bench
PIN=a274a3948
M=$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
M2=${M/00001-of-00002/00002-of-00002}
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=$ROOT/results/l2_$STAMP
LOCKS=("$ROOT/.gpu-in-use.lock" "$HOME/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock")
BENCH_CPUS=0-7
TELE_CPU=11
TIMEOUT_S=900
FIXED=(-m "$M" -ngl 999 -fa on -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0
       -d 0 -p 512 -n 128 -r 5 -t 8 -o jsonl)
declare -A COND=(
  [mmap_lzmoff]="-lm mmap -lzm off"
  [mmap_lzmon]="-lm mmap -lzm on"
  [read_lzmoff]="-lm none -lzm off"
)
ROUNDS=(
  "mmap_lzmoff mmap_lzmon read_lzmoff"
  "mmap_lzmon read_lzmoff mmap_lzmoff"
  "read_lzmoff mmap_lzmoff mmap_lzmon"
  "mmap_lzmoff read_lzmoff mmap_lzmon"
  "read_lzmoff mmap_lzmon mmap_lzmoff"
  "mmap_lzmon mmap_lzmoff read_lzmoff"
)

die() { echo "REFUSED: $*" >&2; exit 2; }

# OpenMP variables change how the CPU threads wait; none is inherited.
for v in $(compgen -e | grep -E '^(OMP_|GOMP_|KMP_)'); do unset "$v"; done

# ---- lock first, then check, so nothing starts between the two -------------
mkdir -p "$OUT"
TAKEN=()
for L in "${LOCKS[@]}"; do
  if ( set -C; printf 'pid=%s phase L2 qwen4 since %s out=%s\n' "$$" "$(date -Iseconds)" "$OUT" > "$L" ) 2>/dev/null; then
    TAKEN+=("$L")
  else
    for T in "${TAKEN[@]}"; do rm -f "$T"; done
    rmdir "$OUT" 2>/dev/null
    echo "REFUSED: lock $L is held: $(cat "$L" 2>/dev/null)" >&2; exit 2
  fi
done
TELE=""; CHILD=""; CUR=""
# each process this driver starts records its own identity before it execs (bench/own_signal.py), and is
# signalled by it alone: the child and what it started in its session (time, timeout, llama-bench)
IDS=$(mktemp -d)
cleanup() {
  # a child still running (--living exits 1 when its record names one that runs) was interrupted
  local living=0
  if [ -n "$CHILD" ]; then
    python3 bench/own_signal.py --living "$IDS/child" > /dev/null 2>&1
    [ $? = 1 ] && living=1
  fi
  if [ "$living" = 1 ]; then
    python3 bench/own_signal.py --stop 10 "$IDS/child" > /dev/null 2>&1; wait "$CHILD" 2>/dev/null
    printf 'interrupted\t%s\t%s\n' "$CUR" "$(date -Iseconds)" >> "$OUT/index.tsv"
  fi
  [ -n "$TELE" ] && { python3 bench/own_signal.py --stop 10 "$IDS/tele" > /dev/null 2>&1; wait "$TELE" 2>/dev/null; }
  rm -rf "$IDS"
  sudo -n nvidia-smi -i 0 -pl 420 >/dev/null 2>&1
  for T in "${TAKEN[@]}"; do rm -f "$T"; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ver=$("$BIN" --version 2>&1)
case "$ver" in *"commit $PIN"*) ;; *) die "llama-bench is not commit $PIN: $ver" ;; esac
for f in "$M" "$M2"; do
  [ -f "$f.sha256ok" ] || die "$f has no sha256 record from fetch_quant.sh"
  want=$(cut -d' ' -f1 "$f.sha256ok")
  [ ${#want} -eq 64 ] || die "$f.sha256ok does not hold a sha256"
done
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
[ "$apps" -eq 0 ] || die "the card has $apps compute process(es)"
pl=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1)
[ "${pl%.*}" -eq 420 ] || die "power limit is $pl W, not 420"
load=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' || die "load average is $load"
python3 bench/own_signal.py --any-named llama-server > /dev/null || die "a llama-server is running"
command -v fincore >/dev/null || die "fincore (util-linux-extra) is missing"
[ -x /usr/bin/time ] || die "GNU time is missing"

BENCH_TELEMETRY_OUT=$OUT/telemetry.csv bash -c 'python3 bench/own_signal.py --record "$0" "$1" $$ || exit 125; shift; exec "$@"' "$IDS/tele" tele \
  taskset -c "$TELE_CPU" chrt -i 0 bash bench/gpu_telemetry.sh raw 1 l2 > "$OUT/telemetry.start" 2>&1 &
TELE=$!
sleep 3
[ -s "$OUT/telemetry.csv" ] || die "the telemetry sampler wrote nothing: $(cat "$OUT/telemetry.start")"

{
  echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; uname -a
  echo "llama-bench: $ver" | tr '\n' ' '; echo
  echo "fixed args: ${FIXED[*]}"
  echo "bench cpus: $BENCH_CPUS  telemetry cpu: $TELE_CPU  timeout: $TIMEOUT_S s"
  for k in "${!COND[@]}"; do echo "condition $k: ${COND[$k]}"; done
  cat "$M.sha256ok" "$M2.sha256ok"
  nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,power.limit,power.default_limit --format=csv
  free -b; df -h /tmp | tail -1
  echo "OpenMP variables after unset: $(compgen -e | grep -E '^(OMP_|GOMP_|KMP_)' | tr '\n' ' ')"
} > "$OUT/env.txt" 2>&1

state() {  # file
  {
    echo "date $(date -Iseconds)"
    grep -E '^(pgmajfault|pgfault|pgpgin|workingset_refault_file|workingset_activate_file) ' /proc/vmstat
    sed 's/^/psi_memory /' /proc/pressure/memory
    grep -E '^(MemAvailable|Cached|Shmem|Mlocked|AnonPages):' /proc/meminfo
    fincore -b -n -o RES,SIZE,FILE "$M" "$M2" | sed 's/^/fincore /'
    nvidia-smi --query-gpu=power.limit,power.draw,temperature.gpu,clocks.sm,clocks.mem,memory.used,clocks_event_reasons.active --format=csv,noheader | sed 's/^/gpu /'
  } > "$1" 2>&1
}

printf 'seq\tround\tpos\tname\trc\tstart\tend\targv\n' > "$OUT/index.tsv"
SEQ=0
for r in "${!ROUNDS[@]}"; do
  pos=0
  for name in ${ROUNDS[$r]}; do
    SEQ=$((SEQ + 1)); pos=$((pos + 1))
    tag=$(printf '%03d_r%d_p%d_%s' "$SEQ" "$((r + 1))" "$pos" "$name")
    CUR=$tag
    # shellcheck disable=SC2206
    argv=(taskset -c "$BENCH_CPUS" "$BIN" "${FIXED[@]}" ${COND[$name]})
    state "$OUT/$tag.pre"
    t0=$(date -Iseconds)
    # setsid makes the child a process-group leader, so an interrupt can end
    # time, timeout and llama-bench together rather than orphan the last two.
    rm -f "$IDS/child"
    setsid bash -c 'python3 bench/own_signal.py --record "$0" "$1" $$ || exit 125; shift; exec "$@"' "$IDS/child" child \
      /usr/bin/time -f '%e %F %R %M' -o "$OUT/$tag.time" timeout "$TIMEOUT_S" "${argv[@]}" \
      > "$OUT/$tag.jsonl" 2> "$OUT/$tag.err" &
    CHILD=$!
    wait "$CHILD"; rc=$?
    CHILD=""
    state "$OUT/$tag.post"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$SEQ" "$((r + 1))" "$pos" "$name" "$rc" "$t0" "$(date -Iseconds)" "${argv[*]}" >> "$OUT/index.tsv"
    echo "[$(date +%T)] $tag rc=$rc $(python3 "$ROOT/bench/l1_summary.py" "$OUT/$tag.jsonl" 2>/dev/null) faults(major minor rssKB) $(cut -d' ' -f2- "$OUT/$tag.time" 2>/dev/null)"
  done
done
echo "done: $OUT"
