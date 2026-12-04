#!/usr/bin/env bash
# Phase L3: can other work share the host, and does the sampler matter
# (PREREGISTRATION.md, phase L3).
#   bash bench/run_l3.sh            -> results/l3_<stamp>/
# Stop it with TERM. Started in the background, bash leaves SIGINT ignored for
# it (no job control), so an INT is not seen; TERM runs the cleanup below.
#
# Eight conditions, eight rounds, each round a seeded random order of the eight.
# llama-bench runs pinned to vCPUs 0-7 with -t 8 and the table copied into
# process memory (-lm none -lzm off), L2's steadiest condition. A condition's
# load starts LEAD_S seconds before llama-bench and is stopped after it.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
BIN=$ROOT/llama.cpp/build/bin/llama-bench
PIN=a274a3948
M=$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
M2=${M/00001-of-00002/00002-of-00002}
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=$ROOT/results/l3_$STAMP
LOCKS=("$ROOT/.gpu-in-use.lock" "$HOME/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock")
BENCH_CPUS=0-7
WORK_CPUS=8-11
TELE_CPU=11
TIMEOUT_S=900
LEAD_S=10
ROUNDS=8
DRY=${L3_DRY:-0}          # 1: replace llama-bench with `sleep 3` and run one round
[ "$DRY" = 1 ] && ROUNDS=1
SEED=20261205
FIXED=(-m "$M" -ngl 999 -fa on -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0
       -d 0 -p 512 -n 128 -r 5 -t 8 -lm none -lzm off -o jsonl)
CONDS=(N N2 C M R P T0 TF)
WORKTMP=$HOME/.cache/qwen4-l3-worktmp

die() { echo "REFUSED: $*" >&2; exit 2; }
for v in $(compgen -e | grep -E '^(OMP_|GOMP_|KMP_)'); do unset "$v"; done

# ---- lock first, then check -------------------------------------------------
mkdir -p "$OUT"
TAKEN=()
for L in "${LOCKS[@]}"; do
  if ( set -C; printf 'pid=%s phase L3 qwen4 since %s out=%s\n' "$$" "$(date -Iseconds)" "$OUT" > "$L" ) 2>/dev/null; then
    TAKEN+=("$L")
  else
    for T in "${TAKEN[@]}"; do rm -f "$T"; done
    rmdir "$OUT" 2>/dev/null
    echo "REFUSED: lock $L is held: $(cat "$L" 2>/dev/null)" >&2; exit 2
  fi
done
TELE=""; CHILD=""; LOAD=""; FAST=""; CUR=""
PIDS=$OUT/.pids; mkdir -p "$PIDS"
# spawn NAME CMD...: run CMD as the leader of a new session, waited on by
# `setsid -w`, and record the leader's pid in $PIDS/NAME. The recorded pid is
# the process group to signal; $! is only what `wait` needs. setsid forks when
# its caller already leads a process group, so $! alone cannot name the group.
spawn() {
  local name=$1; shift
  rm -f "$PIDS/$name"
  setsid -w bash -c 'echo $$ > "$0"; exec "$@"' "$PIDS/$name" "$@" &
  SPAWNED=$!
  local i
  for i in $(seq 1 50); do [ -s "$PIDS/$name" ] && return 0; sleep 0.1; done
  return 1
}
# stop_group NAME WAITPID: signal the recorded group, then reap.
stop_group() {
  [ -n "${2:-}" ] || return 0
  [ -s "$PIDS/$1" ] && kill -- "-$(cat "$PIDS/$1")" 2>/dev/null
  wait "$2" 2>/dev/null
  rm -f "$PIDS/$1"
}
alive_group() { [ -s "$PIDS/$1" ] && kill -0 -- "-$(cat "$PIDS/$1")" 2>/dev/null; }
# Each start writes its own file: the sampler opens its output with `>`, so a
# restart after a T0 invocation would otherwise erase everything before it.
TELE_N=0
start_tele() {
  TELE_N=$((TELE_N + 1))
  local f=$OUT/telemetry.csv
  [ "$TELE_N" -gt 1 ] && f=$(printf '%s/telemetry_%02d.csv' "$OUT" "$TELE_N")
  BENCH_TELEMETRY_OUT=$f spawn tele taskset -c "$TELE_CPU" chrt -i 0 \
    bash bench/gpu_telemetry.sh raw 1 l3 >> "$OUT/telemetry.start" 2>&1
  TELE=$SPAWNED
}
cleanup() {
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then
    stop_group child "$CHILD"
    printf 'interrupted\t%s\t%s\n' "$CUR" "$(date -Iseconds)" >> "$OUT/index.tsv"
  fi
  stop_group load "$LOAD"; stop_group fast "$FAST"; stop_group tele "$TELE"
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
done
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi failed"
[ -z "$(echo "$apps" | grep -v '^$')" ] || die "the card has compute processes: $apps"
pl=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1) || die "nvidia-smi failed"
[ "${pl%.*}" -eq 420 ] || die "power limit is $pl W, not 420"
load=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' || die "load average is $load"
pgrep -x llama-server >/dev/null && die "a llama-server is running"
command -v stress-ng >/dev/null || die "stress-ng is missing"
[ -x /usr/bin/time ] || die "GNU time is missing"
systemd-run --user --scope -q -p MemoryMax=64M true || die "cannot start a user scope with MemoryMax"

start_tele
sleep 3
[ -s "$OUT/telemetry.csv" ] || die "the telemetry sampler wrote nothing: $(cat "$OUT/telemetry.start")"
mkdir -p "$WORKTMP"

# The schedule: a seeded shuffle per round, written down before anything runs.
python3 - "$SEED" "$ROUNDS" "${CONDS[@]}" > "$OUT/schedule.tsv" <<'PY'
import random, sys
seed, rounds, conds = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
rng = random.Random(seed)
for r in range(1, rounds + 1):
    order = conds[:]
    rng.shuffle(order)
    print(r, " ".join(order), sep="\t")
PY

{
  echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; uname -a
  echo "llama-bench: $ver" | tr '\n' ' '; echo
  echo "fixed args: ${FIXED[*]}"
  echo "bench cpus: $BENCH_CPUS  work cpus: $WORK_CPUS  telemetry cpu: $TELE_CPU  lead: $LEAD_S s  seed: $SEED"
  cat "$M.sha256ok" "$M2.sha256ok"
  nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv
  free -b; df -h /tmp | tail -1
} > "$OUT/env.txt" 2>&1

# Each condition's load: started in its own process group so it can be ended whole.
start_load() {
  LOAD=""; FAST=""
  case $1 in
    N|N2|T0) ;;
    C) spawn load stress-ng --cpu 4 --taskset "$WORK_CPUS" --timeout 0 > "$OUT/$CUR.load" 2>&1; LOAD=$SPAWNED ;;
    M) spawn load stress-ng --stream 4 --taskset "$WORK_CPUS" --timeout 0 > "$OUT/$CUR.load" 2>&1; LOAD=$SPAWNED ;;
    P) spawn load stress-ng --cpu 8 --taskset "$BENCH_CPUS" --timeout 0 > "$OUT/$CUR.load" 2>&1; LOAD=$SPAWNED ;;
    R) spawn load systemd-run --user --scope -q -p MemoryMax=6G -p MemoryHigh=5G -- \
         taskset -c "$WORK_CPUS" env TMPDIR="$WORKTMP" PYTHONDONTWRITEBYTECODE=1 bash -c \
         'while true; do python3 -m unittest -q tests.test_runner_vendored tests.test_qwen4_runner; python3 tests/mutate.py; done' \
         > "$OUT/$CUR.load" 2>&1; LOAD=$SPAWNED ;;
    TF) spawn fast taskset -c "$TELE_CPU" nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu,utilization.gpu \
          --format=csv,noheader -lms 10 > "$OUT/$CUR.fast.csv" 2>&1; FAST=$SPAWNED ;;
  esac
  [ "$1" = T0 ] && { stop_group tele "$TELE"; TELE=""; }
  return 0
}
# Called directly, never inside $( ): it restarts the sampler and must set TELE
# in this shell, not in a subshell the next T0 could not see.
ALIVE=none
stop_load() {
  ALIVE=none
  if [ -n "$LOAD" ]; then alive_group load && ALIVE=yes || ALIVE=no; fi
  if [ -n "$FAST" ]; then alive_group fast && ALIVE=yes || ALIVE=no; fi
  stop_group load "$LOAD"; LOAD=""
  stop_group fast "$FAST"; FAST=""
  [ -z "$TELE" ] && start_tele
  return 0
}
stat_cpus() { grep -E '^cpu([0-9]|1[01]) ' /proc/stat; sed 's/^/psi_cpu /' /proc/pressure/cpu; sed 's/^/psi_memory /' /proc/pressure/memory; }

printf 'seq\tround\tpos\tname\trc\tload_alive_at_end\tstart\tend\targv\n' > "$OUT/index.tsv"
SEQ=0
while IFS=$'\t' read -r r order; do
  pos=0
  for name in $order; do
    SEQ=$((SEQ + 1)); pos=$((pos + 1))
    CUR=$(printf '%03d_r%d_p%d_%s' "$SEQ" "$r" "$pos" "$name")
    start_load "$name"
    sleep "$LEAD_S"
    argv=(taskset -c "$BENCH_CPUS" "$BIN" "${FIXED[@]}")
    [ "$DRY" = 1 ] && argv=(sleep 3)
    stat_cpus > "$OUT/$CUR.pre"
    t0=$(date -Iseconds)
    spawn child /usr/bin/time -f '%e %F %R %M' -o "$OUT/$CUR.time" timeout "$TIMEOUT_S" "${argv[@]}" \
      > "$OUT/$CUR.jsonl" 2> "$OUT/$CUR.err"
    CHILD=$SPAWNED
    wait "$CHILD"; rc=$?
    rm -f "$PIDS/child"
    CHILD=""
    stat_cpus > "$OUT/$CUR.post"
    t1=$(date -Iseconds)
    stop_load
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$SEQ" "$r" "$pos" "$name" "$rc" "$ALIVE" "$t0" "$t1" "${argv[*]}" >> "$OUT/index.tsv"
    echo "[$(date +%T)] $CUR rc=$rc load_alive=$ALIVE $(python3 "$ROOT/bench/l1_summary.py" "$OUT/$CUR.jsonl" 2>/dev/null)"
    sleep 5
  done
done < "$OUT/schedule.tsv"
echo "done: $OUT"
