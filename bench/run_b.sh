#!/usr/bin/env bash
# Phase B: decode and prompt processing by context depth and K/V cache type
# (PREREGISTRATION.md, phase B).
#   bash bench/run_b.sh            -> results/b_<stamp>/
#   B_DRY=1 bash bench/run_b.sh    sleep in place of llama-bench, one round
# Stop it with TERM; the cleanup stops llama-bench and the sampler.
#
# Ten conditions, K/V q8_0 or f16 at depth 0, 16384, 32768, 65536, 131072;
# six rounds, each a seeded random order. llama-bench is pinned to vCPUs 0-7
# with -t 8 and the n-gram table copied into process memory (-lm none -lzm
# off), as in L3; the 1 s sampler has vCPU 11. Nothing else runs (L3's
# decision). Each invocation starts once the GPU is back within 10 °C of its
# temperature at the start of the run, at least 10 s and at most 90 s after the
# last. An invocation that fails is run again once at the end of its round.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
BIN=$ROOT/llama.cpp/build/bin/llama-bench
PIN=a274a3948
M=$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
M2=${M/00001-of-00002/00002-of-00002}
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=$ROOT/results/b_$STAMP
LOCKS=("$ROOT/.gpu-in-use.lock" "$HOME/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock")
BENCH_CPUS=0-7
TELE_CPU=11
TIMEOUT_S=1200
GAP_S=10          # at least this long between invocations
COOL_MAX_S=90     # at most this long between invocations
COOL_DELTA=10     # degrees C above the run's starting temperature
ROUNDS=6
SEED=20261208
DRY=${B_DRY:-0}
case $DRY in 0|1) ;; *) echo "REFUSED: B_DRY=$DRY is not 0 or 1" >&2; exit 2 ;; esac
[ "$DRY" = 1 ] && ROUNDS=1 && GAP_S=1 && OUT=$ROOT/results/dry/b_$STAMP
CONDS=()
for kv in q8_0 f16; do for d in 0 16384 32768 65536 131072; do CONDS+=("d${d}_${kv}"); done; done

die() { echo "REFUSED: $*" >&2; exit 2; }
for v in $(compgen -e | grep -E '^(OMP_|GOMP_|KMP_|LLAMA_|GGML_|CUDA_)'); do unset "$v"; done

# ---- lock first, then check -------------------------------------------------
mkdir -p "$OUT"
TAKEN=()
for L in "${LOCKS[@]}"; do
  if ( set -C; printf 'pid=%s phase B qwen4 since %s out=%s\n' "$$" "$(date -Iseconds)" "$OUT" > "$L" ) 2>/dev/null; then
    TAKEN+=("$L")
  else
    for T in "${TAKEN[@]}"; do rm -f "$T"; done
    rmdir "$OUT" 2>/dev/null
    echo "REFUSED: lock $L is held: $(cat "$L" 2>/dev/null)" >&2; exit 2
  fi
done

PIDS=$OUT/.pids; mkdir -p "$PIDS"
declare -A WAITPID=()
# spawn NAME CMD...: CMD runs as the leader of a new session; before it execs, it records its own identity
# (pid and pidfd inode, bench/own_signal.py) in $PIDS/NAME, so every later signal names that process and no
# other, never by its session, its name or its environment. stop NAME signals that process and its descendants
# in its session (`own_signal.py --stop`), each pinned by a pidfd; a process that left the session (the
# runner's servers, each in a session of its own) is stopped from its own record.
OWN=bench/own_signal.py
spawn() {
  local name=$1; shift
  rm -f "$PIDS/$name"
  setsid -w bash -c 'python3 "$1" --record "$0" "$2" $$ || exit 125; shift 2; exec "$@"' \
    "$PIDS/$name" "$OWN" "$name" "$@" &
  WAITPID[$name]=$!
  local i
  for i in $(seq 1 50); do [ -s "$PIDS/$name" ] && return 0; sleep 0.1; done
  # our own job, still in this shell's table, so its pid is still its own
  jobs -rp | grep -qx "${WAITPID[$name]}" && kill -KILL "${WAITPID[$name]}" 2>/dev/null
  return 1
}
# alive NAME: the recorded process runs (its pid and inode both)
alive() { local p i w; [ -s "$PIDS/$1" ] && read -r p i w < "$PIDS/$1" && python3 "$OWN" --alive "$p" "$i" 2>/dev/null; }
# pid_of NAME: the recorded pid, for a message
pid_of() { local p i w; read -r p i w < "$PIDS/$1" 2>/dev/null; echo "$p"; }
# stop NAME: TERM the tree, KILL what is left after 10 s, then reap.
stop() {
  local name=$1
  [ -s "$PIDS/$name" ] && python3 "$OWN" --stop 10 "$PIDS/$name" > /dev/null 2>&1
  [ -n "${WAITPID[$name]:-}" ] && wait "${WAITPID[$name]}" 2>/dev/null
  unset "WAITPID[$name]"
  # kept, apart, for the leak check at the end
  mkdir -p "$PIDS/.stopped" && [ -e "$PIDS/$name" ] && mv -f "$PIDS/$name" "$PIDS/.stopped/$name.$(date +%s%N)"
  rm -f "$PIDS/$name"
}
INVOCATION=""
T_START=$(date '+%Y-%m-%d %H:%M:%S')
ARMED=0   # set once the preflight passes; before that the cleanup touches only the locks
cleanup() {
  trap '' INT TERM
  if [ "$ARMED" = 1 ]; then
    [ -s "$PIDS/child" ] && printf 'interrupted\t%s\t%s\n' "$INVOCATION" "$(date -Iseconds)" >> "$OUT/index.tsv"
    local f
    for f in "$PIDS"/*; do [ -e "$f" ] && stop "$(basename "$f")"; done
    # the leak check: any process a record here names that still runs
    if ! left=$(python3 "$OWN" --living "$PIDS"/* "$PIDS"/.stopped/* 2>&1); then
      echo "cleanup: still running after the cleanup: $left" >&2
      echo "$left" > "$OUT/LEAKED.txt"
    fi
    sudo -n journalctl -k --since "$T_START" --no-pager -o short-iso > "$OUT/kernel.log" 2>&1 \
      || echo "KERNEL LOG UNAVAILABLE" > "$OUT/kernel.log"
    bash bench/gpu_state.sh > "$OUT/gpu_state_end.txt" 2>&1
  fi
  for T in "${TAKEN[@]}"; do rm -f "$T"; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ver=$("$BIN" --version 2>&1)
case "$ver" in *"commit $PIN"*) ;; *) die "llama-bench is not commit $PIN: $ver" ;; esac
for f in "$M" "$M2"; do [ -f "$f.sha256ok" ] || die "$f has no sha256 record from fetch_quant.sh"; done
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi failed"
[ -z "$(echo "$apps" | grep -v '^$')" ] || die "the card has compute processes: $apps"
load=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' || die "load average is $load"
python3 bench/own_signal.py --any-named llama-server > /dev/null || die "a llama-server is running"
[ -x /usr/bin/time ] || die "GNU time is missing"
sudo -n true 2>/dev/null || die "sudo -n fails: the kernel log would not be readable at the end"
ic=$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/.claude/settings.json"))).get("idleCompaction"))' 2>/dev/null)
[ "$ic" = False ] || die "the operator's Claude Code settings do not turn idle compaction off ($ic)"
bash bench/gpu_state.sh --expect > "$OUT/gpu_state.txt" 2>&1 \
  || die "the card's clock state is not the one every phase ran in: $(tr '\n' ' ' < "$OUT/gpu_state.txt")"
ARMED=1
gpu_temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1; }
# the reference temperature is taken idle; a card still warm from other work
# would make every later wait end at once
for i in $(seq 1 60); do [ "$(gpu_temp)" -le 50 ] && break; sleep 5; done
TEMP0=$(gpu_temp)
[ "$TEMP0" -le 50 ] || die "the GPU is at $TEMP0 C after 5 minutes idle, not 50 C or less"

start_tele() {  # file
  spawn tele env BENCH_TELEMETRY_OUT="$1" taskset -c "$TELE_CPU" chrt -i 0 \
    bash bench/gpu_telemetry.sh raw 1 b >> "$OUT/telemetry.start" 2>&1 || die "the sampler did not start"
  sleep 2
  [ -s "$1" ] || die "the sampler wrote nothing to $1"
}
start_tele "$OUT/telemetry.csv"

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
  echo "bench cpus: $BENCH_CPUS  telemetry cpu: $TELE_CPU  gap: $GAP_S s  cool: within $COOL_DELTA C of $TEMP0 C, at most $COOL_MAX_S s  seed: $SEED  rounds: $ROUNDS  dry: $DRY"
  cat "$M.sha256ok" "$M2.sha256ok"
  nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv
  cat "$OUT/gpu_state.txt"
  free -b; df -h /tmp | tail -1
  echo "loadavg: $(cat /proc/loadavg)"
  echo "idleCompaction in the operator's Claude Code settings: $ic"
  echo "git: $(git rev-parse HEAD) $(git status --porcelain --untracked-files=no | wc -l) modified tracked files"
} > "$OUT/env.txt" 2>&1

stat_cpus() { grep -E '^cpu([0-9]|1[01]) ' /proc/stat; sed 's/^/psi_cpu /' /proc/pressure/cpu; sed 's/^/psi_memory /' /proc/pressure/memory; }

printf 'seq\tround\tpos\tname\tattempt\trc\ttele_alive\tvalid\ttemp_start\tstart\tend\targv\n' > "$OUT/index.tsv"
SEQ=0
run_one() {  # round pos name attempt -> sets VALID
  local r=$1 pos=$2 name=$3 attempt=$4
  local d=${name%%_*}; d=${d#d}; local kv=${name#*_}
  SEQ=$((SEQ + 1))
  INVOCATION=$(printf '%03d_r%d_p%d_%s_a%d' "$SEQ" "$r" "$pos" "$name" "$attempt")
  local argv=(taskset -c "$BENCH_CPUS" "$BIN" -m "$M" -ngl 999 -fa on -ot per_layer_token_embd=CPU
              -ctk "$kv" -ctv "$kv" -d "$d" -p 512 -n 128 -r 5 -t 8 -lm none -lzm off -o jsonl)
  local cmd=("${argv[@]}")
  [ "$DRY" = 1 ] && cmd=(sleep 3)
  local tstart; tstart=$(gpu_temp)
  stat_cpus > "$OUT/$INVOCATION.pre"
  local t0; t0=$(date -Iseconds)
  spawn child /usr/bin/time -f '%e %F %R %M' -o "$OUT/$INVOCATION.time" timeout -k 30 "$TIMEOUT_S" "${cmd[@]}" \
    > "$OUT/$INVOCATION.jsonl" 2> "$OUT/$INVOCATION.err" || die "llama-bench did not start"
  wait "${WAITPID[child]}"; local rc=$?
  unset "WAITPID[child]"; rm -f "$PIDS/child"
  stat_cpus > "$OUT/$INVOCATION.post"
  local t1; t1=$(date -Iseconds)
  local ta=no
  alive tele && ta=yes
  VALID=yes
  [ "$rc" = 0 ] || VALID=no
  [ "$ta" = yes ] || VALID=no
  if [ "$DRY" != 1 ] && [ "$(grep -c . "$OUT/$INVOCATION.jsonl" 2>/dev/null)" != 2 ]; then VALID=no; fi
  if [ "$ta" = no ]; then stop tele; start_tele "$OUT/telemetry_$SEQ.csv"; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$SEQ" "$r" "$pos" "$name" "$attempt" "$rc" \
    "$ta" "$VALID" "$tstart" "$t0" "$t1" "${argv[*]}" >> "$OUT/index.tsv"
  echo "[$(date +%T)] $INVOCATION rc=$rc tele=$ta valid=$VALID"
  INVOCATION=""
  local since=$SECONDS
  sleep "$GAP_S"
  while [ $((SECONDS - since)) -lt "$COOL_MAX_S" ] && [ "$(gpu_temp)" -gt $((TEMP0 + COOL_DELTA)) ]; do sleep 2; done
}

while IFS=$'\t' read -r r order; do
  pos=0; retry=()
  for name in $order; do
    pos=$((pos + 1))
    run_one "$r" "$pos" "$name" 1
    [ "$VALID" = yes ] || retry+=("$name")
  done
  for name in "${retry[@]}"; do
    pos=$((pos + 1))
    run_one "$r" "$pos" "$name" 2
  done
done < "$OUT/schedule.tsv"
date -Iseconds > "$OUT/RUN_COMPLETE"
echo "done: $OUT"
