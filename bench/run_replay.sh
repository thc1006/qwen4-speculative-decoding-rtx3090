#!/usr/bin/env bash
# The prefill-only replay of the Xid 109 hang (bench/prefill_replay.py). A
# diagnostic, not a registered phase: docs/xid_replay.md says what it measures.
#
#   bash bench/run_replay.sh [--lgc MIN,MAX] [--label NAME] [prefill_replay.py options]
#       -> results/diag/xid_replay_<stamp>[_NAME]/
#
#   e.g. bash bench/run_replay.sh --label plain --budget-s 1200
#        bash bench/run_replay.sh --label decode --precede-decode --budget-s 1500
#        bash bench/run_replay.sh --label ub128 --ub 128 --budget-s 1200
#
# The server is Phase E's: the same binary, model files and flags as its
# `baseline` (default) or `spec-mtpe-n1` arm (--arm), built by
# bench/retest_runner.py under the environment Phase E's driver exported;
# pinned to vCPUs 0-7, the client on 8-10, the 1 s GPU sampler on 11. The
# checks are bench/run_d.sh's: every lock a run here or in qwen3.6 takes, the
# binary's commit, the model files against the registration, no compute
# process on the card, power limit 420 W, a load average under 1.0, a quiet
# host (bench/quiet_host.py), the card's clock state (bench/gpu_state.sh
# --expect) before, after every crash and at the end; the kernel log of the
# run is kept.
#
# --lgc MIN,MAX locks the graphics clock with `nvidia-smi -lgc` for the run, a
# change to the host. Off unless given. Before it is set, `nvidia-smi -rgc`
# must succeed (the restore is shown to work); from the moment it is set, the
# EXIT trap restores it with `nvidia-smi -rgc` on every way out but SIGKILL,
# first, before anything else in the cleanup. lgc.txt in the run's directory
# records both. Clock offsets are never touched.
#
# Stop it with TERM; the cleanup stops the replay, its server and the sampler.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
SERVER=$ROOT/llama.cpp/build/bin/llama-server
PIN=a274a3948
M=$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
M2=${M/00001-of-00002/00002-of-00002}
STAMP=$(date +%Y%m%d_%H%M%S)
OBS_TIMEOUT=60

LGC=
LABEL=
ARGS=()
# an option the driver sets for the replay, named in full or abbreviated
reserved() {
  local a=${1%%=*} o
  case $a in --?*) ;; *) return 1 ;; esac
  for o in --out --lock --locked-clocks --crash-gate --kernel-log-cmd --check-args; do
    case $o in "$a"*) return 0 ;; esac
  done
  return 1
}
while [ $# -gt 0 ]; do
  case $1 in
    --lgc) [ $# -ge 2 ] || { echo "REFUSED: --lgc needs MIN,MAX" >&2; exit 2; }; LGC=$2; shift 2 ;;
    --lgc=*) LGC=${1#--lgc=}; shift ;;
    --label) [ $# -ge 2 ] || { echo "REFUSED: --label needs a name" >&2; exit 2; }; LABEL=$2; shift 2 ;;
    --label=*) LABEL=${1#--label=}; shift ;;
    *) reserved "$1" && { echo "REFUSED: $1 is, or abbreviates, an option the driver sets" >&2; exit 2; }
       ARGS+=("$1"); shift ;;
  esac
done
if [ -n "$LGC" ]; then
  [[ $LGC =~ ^([0-9]{3,4}),([0-9]{3,4})$ ]] && [ "${BASH_REMATCH[1]}" -le "${BASH_REMATCH[2]}" ] \
    || { echo "REFUSED: --lgc $LGC is not MIN,MAX in MHz with MIN <= MAX" >&2; exit 2; }
fi
[ -z "$LABEL" ] || [[ $LABEL =~ ^[A-Za-z0-9_-]{1,40}$ ]] \
  || { echo "REFUSED: --label $LABEL is not 1 to 40 of A-Z a-z 0-9 _ -" >&2; exit 2; }
# the replay's own options, checked before anything is taken or started
env -i PATH="$PATH" HOME="$HOME" python3 bench/prefill_replay.py --check-args "${ARGS[@]}" > /dev/null \
  || { echo "REFUSED: the replay's options are not valid" >&2; exit 2; }

OUT=$ROOT/results/diag/xid_replay_$STAMP${LABEL:+_$LABEL}
[ -e "$OUT" ] && { echo "REFUSED: $OUT exists" >&2; exit 2; }
LOCKS=()
for L in "$ROOT/.gpu-in-use.lock" "$HOME/.gpu-in-use.lock" \
         "$HOME/dev/qwen4-speculative-decoding-rtx3090/.gpu-in-use.lock" \
         "$HOME/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock"; do
  dup=0
  for K in "${LOCKS[@]}"; do [ "$(realpath -m "$K")" = "$(realpath -m "$L")" ] && dup=1; done
  [ "$dup" = 0 ] && [ -d "$(dirname "$L")" ] && LOCKS+=("$L")
done
CLIENT_CPUS=8-10
TELE_CPU=11
EXTRA="-cram 0 --no-cache-prompt -ctkd f16 -ctvd f16 --spec-draft-p-min 0 --spec-draft-sampling greedy"
# nothing from the operator's shell reaches the server: the replay adds
# CUDA_LAUNCH_BLOCKING or GGML_CUDA_DISABLE_GRAPHS itself, when asked, and records it
for v in $(compgen -e | grep -E '^(LLAMA_|GGML_|CUDA_|CUBLAS_|BENCH_|MODEL_|OMP_|GOMP_|KMP_|REPLAY_)'); do unset "$v"; done
unset LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH PYTHONHOME NVIDIA_TF32_OVERRIDE
# Phase E's environment (bench/run_d.sh, D_RUN=e1), from which the runner builds the argv
export LLAMA_SERVER_BIN=$SERVER MODEL_TARGET=$M BENCH_GPU=0 BENCH_PORT=18131 \
       BENCH_MAX_TOKENS=512 BENCH_FLAVOR=master BENCH_PROMPTS=mtbench40 BENCH_CTX=16384 \
       BENCH_ENGRAM=copy BENCH_PIN_CPUS=0-7 BENCH_THREADS=8 BENCH_THINK=on \
       BENCH_CONCURRENCY=1 BENCH_LOGPROBS=off BENCH_CACHE_PROMPT=off \
       BENCH_LOG_VERBOSITY=4 BENCH_SERVER_EXTRA="$EXTRA" BENCH_PIN_SLOTS=on \
       BENCH_OUT="$OUT/replay" PYTHONDONTWRITEBYTECODE=1
RUNNER_ENV=(PATH="$PATH" HOME="$HOME")
for v in LANG LC_ALL TZ USER; do [ -n "${!v+x}" ] && RUNNER_ENV+=("$v=${!v}"); done
while IFS= read -r kv; do RUNNER_ENV+=("$kv"); done \
  < <(env | grep -E '^(BENCH_[A-Z_]+|MODEL_[A-Z_]+|LLAMA_SERVER_BIN|PYTHONDONTWRITEBYTECODE)=')

die() {
  echo "REFUSED: $*" >&2
  [ "${ARMED:-0}" = 1 ] && printf '%s\n' "$*" >> "$OUT/STOPPED.txt"
  exit 2
}

TAKEN=()
for L in "${LOCKS[@]}"; do
  if ( set -C; printf 'pid=%s xid replay qwen4 since %s out=%s\n' "$$" "$(date -Iseconds)" "$OUT" > "$L" ) 2>/dev/null; then
    TAKEN+=("$L")
  else
    for T in "${TAKEN[@]}"; do rm -f "$T"; done
    echo "REFUSED: lock $L is held: $(cat "$L" 2>/dev/null)" >&2; exit 2
  fi
done

PRE=$(mktemp -d)
PIDS=$PRE/.pids
declare -A WAITPID=()
spawn() {
  local name=$1; shift
  rm -f "$PIDS/$name"
  setsid -w bash -c 'echo $$ > "$0" && exec "$@"' "$PIDS/$name" "$@" < /dev/null &
  WAITPID[$name]=$!
  local i
  for i in $(seq 1 50); do [ -s "$PIDS/$name" ] && return 0; sleep 0.1; done
  pkill -KILL -P "${WAITPID[$name]}" 2>/dev/null
  kill "${WAITPID[$name]}" 2>/dev/null
  return 1
}
alive() { [ -s "$PIDS/$1" ] && pgrep -s "$(cat "$PIDS/$1")" >/dev/null 2>&1; }
# stop NAME: TERM the session, KILL what is left after 120 s (the replay's TERM
# handler stops its server: 30 s for a TERM, 15 for a KILL, 60 for the memory)
stop() {
  local name=$1 sid i
  if [ -s "$PIDS/$name" ]; then
    sid=$(cat "$PIDS/$name")
    pkill -TERM -s "$sid" 2>/dev/null
    pkill -CONT -s "$sid" 2>/dev/null   # a session the cleanup stopped
    for i in $(seq 1 1200); do pgrep -s "$sid" >/dev/null 2>&1 || break; sleep 0.1; done
    pkill -KILL -s "$sid" 2>/dev/null
  fi
  [ -n "${WAITPID[$name]:-}" ] && wait "${WAITPID[$name]}" 2>/dev/null
  unset "WAITPID[$name]"
  rm -f "$PIDS/$name"
}

# --lgc: set once the lock is about to be applied, cleared once it is restored;
# LGC_FAILED says why the restore, or the card's state after it, failed
LGC_SET=0
LGC_FAILED=
lgc_record() { if [ "${ARMED:-0}" = 1 ]; then printf '%s %s\n' "$(date -Iseconds)" "$*" >> "$OUT/lgc.txt"; else printf '%s %s\n' "$(date -Iseconds)" "$*" >> "$PRE/lgc.txt"; fi; }
# three tries, then the card's state; a failure of either leaves LGC_NOT_RESTORED,
# removes RUN_COMPLETE, and the driver exits 3
restore_clocks() {
  [ "$LGC_SET" = 1 ] || return 0
  local out rc i
  for i in 1 2 3; do
    out=$(timeout "$OBS_TIMEOUT" sudo -n nvidia-smi -i 0 -rgc 2>&1); rc=$?
    [ "$rc" = 0 ] && break
    lgc_record "restore attempt $i: sudo -n nvidia-smi -i 0 -rgc exited $rc: $(echo "$out" | tr '\n' ' ')"
    [ "$i" -lt 3 ] && sleep 2
  done
  if [ "$rc" = 0 ]; then
    LGC_SET=0
    lgc_record "restored: sudo -n nvidia-smi -i 0 -rgc exited 0: $(echo "$out" | tr '\n' ' ')"
    if timeout "$OBS_TIMEOUT" bash bench/gpu_state.sh --expect > "$OUT/gpu_state_after_restore.txt" 2>&1; then
      lgc_record "bench/gpu_state.sh --expect passed after the restore"
    else
      LGC_FAILED="bench/gpu_state.sh --expect failed after the restore: $(tr '\n' ' ' < "$OUT/gpu_state_after_restore.txt")"
    fi
  else
    LGC_FAILED="sudo -n nvidia-smi -i 0 -rgc failed three times (exit $rc)"
  fi
  if [ -n "$LGC_FAILED" ]; then
    printf '%s\n' "$LGC_FAILED" > "$OUT/LGC_NOT_RESTORED"
    lgc_record "RESTORE FAILED: $LGC_FAILED"
    echo "WARNING: the graphics clock lock was NOT restored: $LGC_FAILED. Run: sudo nvidia-smi -i 0 -rgc" >&2
  fi
}

T_START=$(date '+%Y-%m-%d %H:%M:%S')
ARMED=0
cleanup() {
  trap '' INT TERM HUP
  # the replay stopped where it is first, so it sends nothing more; then the
  # clock, before anything else that could keep the card locked; then its TERM
  [ "$ARMED" = 1 ] && [ -s "$PIDS/replay" ] && pkill -STOP -s "$(cat "$PIDS/replay")" 2>/dev/null
  restore_clocks
  if [ "$ARMED" = 1 ]; then
    [ -e "$PIDS/replay" ] && stop replay
    for p in $(pgrep -x llama-server); do
      if tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -q "^BENCH_OUT=$OUT/"; then
        echo "cleanup: stopping llama-server $p that this run started" >&2
        kill -TERM "$p" 2>/dev/null; sleep 10; kill -KILL "$p" 2>/dev/null
      fi
    done
    [ -e "$PIDS/tele" ] && stop tele
    timeout "$OBS_TIMEOUT" sudo -n journalctl -k --since "$T_START" --no-pager -o short-iso > "$OUT/kernel.log" 2>&1 \
      || echo "KERNEL LOG UNAVAILABLE" > "$OUT/kernel.log"
    timeout "$OBS_TIMEOUT" bash bench/gpu_state.sh > "$OUT/gpu_state_end.txt" 2>&1
    timeout "$OBS_TIMEOUT" ps -eo pid,ppid,etimes,pcpu,comm > "$OUT/ps_end.txt" 2>&1
    timeout "$OBS_TIMEOUT" python3 bench/quiet_host.py --driver $$ --end "$OUT/ps_start.txt" "$OUT/ps_end.txt" \
      > "$OUT/HOST_ACTIVITY.txt" 2>&1
    [ $? -le 1 ] || echo "the check of the host's activity at the end did not complete" >> "$OUT/HOST_ACTIVITY.txt"
    timeout "$OBS_TIMEOUT" sudo -n nvidia-smi -i 0 -pl 420 >/dev/null 2>&1
  fi
  rm -rf "$PRE"
  for T in "${TAKEN[@]}"; do rm -f "$T"; done
  if [ -n "$LGC_FAILED" ]; then
    rm -f "$OUT/RUN_COMPLETE"
    exit 3
  fi
}
on_signal() {
  echo "stopped by signal $1" >&2
  [ "$ARMED" = 1 ] && printf 'stopped by signal %s\n' "$1" >> "$OUT/STOPPED.txt"
  exit "$2"
}
trap cleanup EXIT
trap 'on_signal SIGINT 130' INT
trap 'on_signal SIGTERM 143' TERM
trap 'on_signal SIGHUP 129' HUP

ver=$("$SERVER" --version 2>&1)
case "$ver" in *"commit $PIN"*) ;; *) die "llama-server is not commit $PIN: $ver" ;; esac
for f in "$M" "$M2"; do
  part=${f##*UD-IQ4_XS}
  reg=$(grep -E "^\s*- \`${part}\` [0-9,]+ bytes, \`[0-9a-f]{64}\`" PREREGISTRATION.md | head -1)
  want_sha=$(echo "$reg" | grep -oE '[0-9a-f]{64}')
  want_size=$(echo "$reg" | grep -oE '[0-9,]+ bytes' | tr -d ', bytes')
  [ -n "$want_sha" ] && [ -n "$want_size" ] || die "PREREGISTRATION.md lists no size and sha256 for $part"
  [ "$(cut -d' ' -f1 "$f.sha256ok" 2>/dev/null)" = "$want_sha" ] \
    || die "$f has no sha256 record from fetch_quant.sh matching the registered $want_sha"
  [ "$(stat -L -c %s "$f" 2>/dev/null)" = "$want_size" ] || die "$f is not the registered $want_size bytes"
done
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi failed"
[ -z "$(echo "$apps" | grep -v '^$')" ] || die "the card has compute processes: $apps"
pl=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1) || die "nvidia-smi failed"
[ "${pl%.*}" -eq 420 ] || die "power limit is $pl W, not 420"
load=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' || die "load average is $load"
pgrep -x llama-server >/dev/null && die "a llama-server is running"
ss -ltn "sport = :$BENCH_PORT" | grep -q LISTEN && die "port $BENCH_PORT is in use"
quiet=$(timeout "$OBS_TIMEOUT" python3 bench/quiet_host.py --driver $$ 2>&1 < /dev/null)
[ $? = 0 ] || die "the host is not quiet, outside this driver: $(echo "$quiet" | sed 's/$/;/' | tr '\n' ' ')"
# after the load and quiet checks above: the suite itself loads the host for about a minute
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -q tests.test_prefill_replay > "$PRE/preflight_tests.txt" 2>&1 \
  || { cat "$PRE/preflight_tests.txt" >&2; false; } \
  || die "the replay's tests do not pass: $(grep -E '^(FAIL|ERROR):' "$PRE/preflight_tests.txt" | tr '\n' ' ')"
ic=$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/.claude/settings.json"))).get("idleCompaction"))' 2>/dev/null)
[ "$ic" = False ] || die "the operator's Claude Code settings do not turn idle compaction off ($ic)"
sudo -n true 2>/dev/null || die "sudo -n fails: the kernel log could not be read"
expect_state() {
  timeout "$OBS_TIMEOUT" bash bench/gpu_state.sh --expect > "$1" 2>&1
  local rc=$?
  [ "$rc" = 124 ] && die "bench/gpu_state.sh --expect timed out after $OBS_TIMEOUT s ($2)"
  [ "$rc" = 0 ] || die "the card's clock state is not the one every phase ran in ($2): $(tr '\n' ' ' < "$1")"
}
expect_state "$PRE/gpu_state.txt" "before the run"
if [ -n "$LGC" ]; then
  # the restore is shown to work before anything is locked
  out=$(timeout "$OBS_TIMEOUT" sudo -n nvidia-smi -i 0 -rgc 2>&1) \
    || die "cannot confirm that a locked clock could be restored: sudo -n nvidia-smi -i 0 -rgc failed: $(echo "$out" | tr '\n' ' ')"
  lgc_record "restore checked before the lock: sudo -n nvidia-smi -i 0 -rgc exited 0"
  expect_state "$PRE/gpu_state_after_rgc.txt" "after the restore check"
fi
ps -eo pid,ppid,etimes,pcpu,comm > "$PRE/ps_start.txt" 2>&1
mkdir -p "$(dirname "$OUT")" && mkdir "$OUT" || die "could not create $OUT"
mv "$PRE"/* "$OUT"/
PIDS=$OUT/.pids; mkdir -p "$PIDS"
ARMED=1

if [ -n "$LGC" ]; then
  LGC_SET=1   # before the call: an interrupt during it still restores
  out=$(timeout "$OBS_TIMEOUT" sudo -n nvidia-smi -i 0 -lgc "$LGC" 2>&1) \
    || die "sudo -n nvidia-smi -i 0 -lgc $LGC failed: $(echo "$out" | tr '\n' ' ')"
  lgc_record "locked: sudo -n nvidia-smi -i 0 -lgc $LGC: $(echo "$out" | tr '\n' ' ')"
fi

spawn tele env BENCH_TELEMETRY_OUT="$OUT/telemetry.csv" taskset -c "$TELE_CPU" chrt -i 0 \
  bash bench/gpu_telemetry.sh raw 1 replay >> "$OUT/telemetry.start" 2>&1 || die "the GPU sampler did not start"
sleep 2
[ -s "$OUT/telemetry.csv" ] || die "the GPU sampler wrote nothing"

{
  echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; uname -a
  echo "llama-server: $ver" | tr '\n' ' '; echo
  echo "replay options: ${ARGS[*]}"
  echo "locked graphics clock: ${LGC:-none}  label: ${LABEL:-none}"
  echo "client cpus: $CLIENT_CPUS  sampler cpu: $TELE_CPU"
  env | grep -E '^(BENCH_|LLAMA_SERVER_BIN|MODEL_)' | sort
  cat "$M.sha256ok" "$M2.sha256ok"
  cat "$OUT/gpu_state.txt"
  nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv
  free -b
  echo "loadavg: $(cat /proc/loadavg)"
  echo "idleCompaction in the operator's Claude Code settings: $ic"
  echo "git: $(git rev-parse HEAD 2>/dev/null) $(git status --porcelain --untracked-files=no 2>/dev/null | wc -l) modified tracked files"
} > "$OUT/env.txt" 2>&1

LOCKARGS=()
for T in "${TAKEN[@]}"; do LOCKARGS+=(--lock "$T"); done
echo "[$(date +%T)] replay: ${ARGS[*]}"
spawn replay env -i "${RUNNER_ENV[@]}" REPLAY_LOCK_PID=$$ taskset -c "$CLIENT_CPUS" \
  python3 bench/prefill_replay.py --out "$OUT" "${LOCKARGS[@]}" --crash-gate "bash bench/gpu_state.sh --expect" \
  ${LGC:+--locked-clocks "$LGC"} "${ARGS[@]}" > "$OUT/replay.console" 2>&1 || die "the replay did not start"
wait "${WAITPID[replay]}"; rc=$?
unset "WAITPID[replay]"; rm -f "$PIDS/replay"
echo "[$(date +%T)] replay exited $rc"
[ -f "$OUT/CRASH_GATE_FAILED" ] && die "bench/gpu_state.sh --expect failed after a crash: $(head -1 "$OUT/CRASH_GATE_FAILED")"
[ "$rc" = 0 ] && [ -f "$OUT/REPLAY_COMPLETE.json" ] || die "the replay stopped (exit $rc): $(tail -3 "$OUT/replay.console" | tr '\n' ' ')"
alive tele || die "the GPU sampler died"
expect_state "$OUT/gpu_state_after.txt" "at the end"
date -Iseconds > "$OUT/RUN_COMPLETE"
echo "done: $OUT"
