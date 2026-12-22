#!/usr/bin/env bash
# Phase A: MTP speculative decoding by draft depth (PREREGISTRATION.md, phase A).
#   bash bench/run_a.sh                  -> results/a_<stamp>/sq1, retry_*
#   A_SEED=20261207 bash bench/run_a.sh  -> results/a2_<stamp>/...: Phase A2
#   A_PILOT=1 bash bench/run_a.sh        -> results/pilot/a_<stamp>/{sq1,lp}: plumbing,
#        baseline and MTP depth 4 without logprobs, then baseline with them
# Stop it with TERM; the cleanup stops the runner, its server and the samplers.
#
# One Williams square of six arms (baseline, baseline-b, MTP depth 1 to 4), six
# blocks, a run of bench/retest_runner.py, then one retry of each arm-run that
# crashed, did not run, or whose acceptance collapsed, each in a run of its own. llama-server runs pinned to vCPUs 0-7
# with -t 8 and the n-gram table copied into process memory; the runner (the
# HTTP client) on vCPUs 8-10; the 1 s GPU sampler and a 5 s host sampler on
# vCPU 11. Nothing else runs on the host (phase L3's decision).
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
SERVER=$ROOT/llama.cpp/build/bin/llama-server
PIN=a274a3948
M=$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
M2=${M/00001-of-00002/00002-of-00002}
STAMP=$(date +%Y%m%d_%H%M%S)
PILOT=${A_PILOT:-0}
case $PILOT in 0|1) ;; *) echo "REFUSED: A_PILOT=$PILOT is not 0 or 1" >&2; exit 2 ;; esac
SEED=${A_SEED:-20261206}
case $SEED in 20261206) OUT=$ROOT/results/a_$STAMP ;; 20261207) OUT=$ROOT/results/a2_$STAMP ;;
  *) echo "REFUSED: A_SEED=$SEED is not a registered seed" >&2; exit 2 ;; esac
[ "$PILOT" = 1 ] && OUT=$ROOT/results/pilot/a_$STAMP
LOCKS=("$ROOT/.gpu-in-use.lock" "$HOME/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock")
CLIENT_CPUS=8-10
TELE_CPU=11
# Every arm's server gets these, so the arms' argv differ only in speculation:
# no prompt cache, the draft context's K/V type and the draft sampling written
# out rather than left to defaults. One slot comes from BENCH_PIN_SLOTS.
EXTRA="-cram 0 --no-cache-prompt -ctkd f16 -ctvd f16 --spec-draft-p-min 0 --spec-draft-sampling greedy"
# llama-server reads LLAMA_ARG_* and LLAMA_TRACE, ggml reads GGML_*, CUDA reads
# CUDA_*, and the runner reads BENCH_* and MODEL_*: none may reach a run from
# the operator's shell. The runner sets CUDA_VISIBLE_DEVICES itself.
for v in $(compgen -e | grep -E '^(LLAMA_|GGML_|CUDA_|BENCH_|MODEL_)'); do unset "$v"; done
export LLAMA_SERVER_BIN=$SERVER MODEL_TARGET=$M BENCH_GPU=0 BENCH_PORT=18131 \
       BENCH_MAX_TOKENS=512 BENCH_FLAVOR=master BENCH_PROMPTS=mtbench40 BENCH_CTX=16384 \
       BENCH_ENGRAM=copy BENCH_PIN_CPUS=0-7 BENCH_THREADS=8 BENCH_THINK=on \
       BENCH_CONCURRENCY=1 BENCH_LOGPROBS=off BENCH_CACHE_PROMPT=off \
       BENCH_LOG_VERBOSITY=4 BENCH_SERVER_EXTRA="$EXTRA" BENCH_PIN_SLOTS=on PYTHONDONTWRITEBYTECODE=1

die() { echo "REFUSED: $*" >&2; exit 2; }
for v in $(compgen -e | grep -E '^(OMP_|GOMP_|KMP_)'); do unset "$v"; done

# ---- lock first, then check -------------------------------------------------
mkdir -p "$OUT"
TAKEN=()
for L in "${LOCKS[@]}"; do
  if ( set -C; printf 'pid=%s phase A qwen4 since %s out=%s\n' "$$" "$(date -Iseconds)" "$OUT" > "$L" ) 2>/dev/null; then
    TAKEN+=("$L")
  else
    for T in "${TAKEN[@]}"; do rm -f "$T"; done
    rmdir "$OUT" 2>/dev/null
    echo "REFUSED: lock $L is held: $(cat "$L" 2>/dev/null)" >&2; exit 2
  fi
done

PIDS=$OUT/.pids; mkdir -p "$PIDS"
# the runner records each server it starts here (bench/retest_runner.py `own_spawn`)
export BENCH_OWNED=$PIDS/servers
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
# stop NAME: TERM, KILL what is left after 60 s (the runner's TERM handler waits for its server to exit
# and the card's memory to settle), reap.
stop() {
  local name=$1
  [ -s "$PIDS/$name" ] && python3 "$OWN" --stop 60 "$PIDS/$name" > /dev/null 2>&1
  [ -n "${WAITPID[$name]:-}" ] && wait "${WAITPID[$name]}" 2>/dev/null
  unset "WAITPID[$name]"
  # kept, apart, for the leak check at the end
  mkdir -p "$PIDS/.stopped" && [ -e "$PIDS/$name" ] && mv -f "$PIDS/$name" "$PIDS/.stopped/$name.$(date +%s%N)"
  rm -f "$PIDS/$name"
}
T_START=$(date '+%Y-%m-%d %H:%M:%S')
ARMED=0   # set once the preflight passes; before that the cleanup touches nothing but the locks
cleanup() {
  trap '' INT TERM
  if [ "$ARMED" = 1 ]; then
    [ -e "$PIDS/runner" ] && stop runner
    # a server the runner left: from the runner's own record of what it started
    [ -e "$PIDS/servers" ] && python3 "$OWN" --stop 10 "$PIDS/servers" >&2
    [ -e "$PIDS/host" ] && stop host
    [ -e "$PIDS/tele" ] && stop tele
    # the leak check: any process a record here names that still runs
    if ! left=$(python3 "$OWN" --living "$PIDS"/* "$PIDS"/.stopped/* 2>&1); then
      echo "cleanup: still running after the cleanup: $left" >&2
      echo "$left" > "$OUT/LEAKED.txt"
    fi
    sudo -n journalctl -k --since "$T_START" --no-pager -o short-iso > "$OUT/kernel.log" 2>&1 \
      || echo "KERNEL LOG UNAVAILABLE" > "$OUT/kernel.log"
    sudo -n nvidia-smi -i 0 -pl 420 >/dev/null 2>&1
  fi
  for T in "${TAKEN[@]}"; do rm -f "$T"; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ver=$("$SERVER" --version 2>&1)
case "$ver" in *"commit $PIN"*) ;; *) die "llama-server is not commit $PIN: $ver" ;; esac
for f in "$M" "$M2"; do [ -f "$f.sha256ok" ] || die "$f has no sha256 record from fetch_quant.sh"; done
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi failed"
[ -z "$(echo "$apps" | grep -v '^$')" ] || die "the card has compute processes: $apps"
pl=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1) || die "nvidia-smi failed"
[ "${pl%.*}" -eq 420 ] || die "power limit is $pl W, not 420"
load=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' || die "load average is $load"
python3 bench/own_signal.py --any-named llama-server > /dev/null || die "a llama-server is running"
ss -ltn "sport = :$BENCH_PORT" | grep -q LISTEN && die "port $BENCH_PORT is in use"
# without BENCH_OWNED: a server a test starts is not this run's, and must not be recorded as one
env -u BENCH_OWNED python3 -m unittest -q tests.test_runner_vendored tests.test_qwen4_runner >/dev/null 2>&1 \
  || die "the runner's tests do not pass"
ic=$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/.claude/settings.json"))).get("idleCompaction"))' 2>/dev/null)
[ "$ic" = False ] || die "the operator's Claude Code settings do not turn idle compaction off ($ic)"
sudo -n true 2>/dev/null || die "sudo -n fails: the kernel log could not be read at the end"
# every phase ran with the clock offsets this host applies at boot; a run in
# another state is not comparable with them (PREREGISTRATION.md, erratum)
bash bench/gpu_state.sh --expect > "$OUT/gpu_state.txt" 2>&1 \
  || die "the card's clock state is not the one every phase ran in: $(tr '\n' ' ' < "$OUT/gpu_state.txt")"
ARMED=1

spawn tele env BENCH_TELEMETRY_OUT="$OUT/telemetry.csv" taskset -c "$TELE_CPU" chrt -i 0 \
  bash bench/gpu_telemetry.sh raw 1 a >> "$OUT/telemetry.start" 2>&1 || die "the GPU sampler did not start"
# every 5 s: the time, CPU and memory pressure totals, and the per-vCPU counters
spawn host taskset -c "$TELE_CPU" chrt -i 0 bash -c 'while :; do
  printf "@ %s\n" "$(date +%s.%N)"; cat /proc/pressure/cpu /proc/pressure/memory
  grep "^cpu[0-9]" /proc/stat; sleep 5; done' > "$OUT/host.log" 2>&1 || die "the host sampler did not start"
sleep 2
[ -s "$OUT/telemetry.csv" ] || die "the GPU sampler wrote nothing"
[ -s "$OUT/host.log" ] || die "the host sampler wrote nothing"

{
  echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; uname -a
  echo "llama-server: $ver" | tr '\n' ' '; echo
  echo "pilot: $PILOT  client cpus: $CLIENT_CPUS  sampler cpu: $TELE_CPU"
  env | grep -E '^(BENCH_|LLAMA_SERVER_BIN|MODEL_TARGET)' | sort
  cat "$M.sha256ok" "$M2.sha256ok"
  nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv
  free -b; df -h /tmp | tail -1
  echo "loadavg: $(cat /proc/loadavg)"
  echo "idleCompaction in the operator's Claude Code settings: $ic"
  echo "graphics and compute processes on the card:"; nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
  nvidia-smi | sed -n '/Processes/,$p'
  echo "git: $(git rev-parse HEAD) $(git status --porcelain --untracked-files=no | wc -l) modified tracked files"
} > "$OUT/env.txt" 2>&1

# run_square DIR [ENV=VALUE ...]: one runner invocation into $OUT/DIR
run_square() {
  local dir=$1; shift
  echo "[$(date +%T)] $dir: $*"
  spawn runner env BENCH_OUT="$OUT/$dir" "$@" \
    taskset -c "$CLIENT_CPUS" python3 bench/retest_runner.py > "$OUT/$dir.console" 2>&1 \
    || die "the runner did not start"
  wait "${WAITPID[runner]}"; local rc=$?
  unset "WAITPID[runner]"; rm -f "$PIDS/runner"
  echo "[$(date +%T)] $dir exited $rc"
  # A crashed arm-run makes the runner write RUN_FAILED.json; the analysis counts
  # what is valid and lists the rest. Neither marker means it did not finish.
  if [ -f "$OUT/$dir/RUN_COMPLETE.json" ]; then :
  elif [ -f "$OUT/$dir/RUN_FAILED.json" ]; then echo "$dir: RUN_FAILED.json"
  else die "$dir wrote neither RUN_COMPLETE.json nor RUN_FAILED.json (exit $rc)"
  fi
}

if [ "$PILOT" = 1 ]; then
  run_square sq1 BENCH_ARMS=baseline,spec-mtpe-n4 BENCH_REPEATS=1 BENCH_ORDER=cyclic
  run_square lp BENCH_ARMS=baseline BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOGPROBS=on
else
  run_square sq1 BENCH_ARMS=baseline,baseline-b,spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n3,spec-mtpe-n4 \
    BENCH_REPEATS=6 BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
  # one retry of each arm-run that crashed, is missing, or whose acceptance collapsed
  python3 - "$OUT/sq1" > "$OUT/retries.txt" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
for rep in range(6):
    for arm in ("baseline", "baseline-b", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n3", "spec-mtpe-n4"):
        f = d / f"{arm}__rep{rep}.json"
        res = json.loads(f.read_text()) if f.exists() else None
        rows = (res or {}).get("rows") or []
        dn = sum(r.get("draft_n", 0) for r in rows)
        da = sum(r.get("draft_n_accepted", 0) for r in rows)
        if res is None or res.get("crashed") or (arm.startswith("spec") and (dn == 0 or da / dn < 0.01)):
            print(arm, rep)
PY
  [ $? -eq 0 ] || die "could not read sq1 to choose retries"
  while read -r arm rep; do
    run_square "retry_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_REPEATS=1 BENCH_ORDER=cyclic
  done < "$OUT/retries.txt"
fi
date -Iseconds > "$OUT/RUN_COMPLETE"
echo "done: $OUT"
