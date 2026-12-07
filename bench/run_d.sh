#!/usr/bin/env bash
# Phase D: qwen3.6's speculation conditions, run on Qwen4, Phase E: truncating
# MTP drafts with p_min, and Phase F: CUDA graphs and truncated MTP drafts
# (PREREGISTRATION.md, Phase D, Phase E and Phase F).
#   D_RUN=d1 bash bench/run_d.sh            -> results/d1_<stamp>/sq1, retry_*, retry2_*
#   D_RUN=d2 / D_RUN=d3                     -> results/d2_<stamp>/..., results/d3_<stamp>/...
#   D_PILOT=load bash bench/run_d.sh        -> results/pilot/dload_<stamp>/{on,off}: the load
#        pilot, each new server configuration started and sent two requests, nothing kept
#        from which a decode rate could be derived
#   D_PILOT=load-e1 bash bench/run_d.sh     -> results/pilot/eload_<stamp>/e1: Phase E's load
#        pilot, its eight MTP arms; then python3 bench/e_control.py on it, the positive control
#   D_RUN=e1 bash bench/run_d.sh            -> results/e1_<stamp>/...: ten arms, ten blocks; it
#        refuses to start without a passing control from a load pilot of this commit
#        (the newest results/pilot/eload_*, or the one E_PILOT names)
#   D_PILOT=load-f1 bash bench/run_d.sh     -> results/pilot/fload_<stamp>/f1: Phase F's load
#        pilot, its ten arms at -lv 5 with the CUDA graph debug lines and the trace on;
#        then python3 bench/f_control.py on it, the positive control
#   D_RUN=f1 bash bench/run_d.sh            -> results/f1_<stamp>/...: ten arms, ten blocks; it
#        refuses to start without a passing control from a load pilot of this commit
#        (the newest results/pilot/fload_*, or the one F_PILOT names)
# Stop it with TERM; the cleanup stops the runner, its server and the samplers.
#
# One Williams square of eight arms, eight blocks, a run of bench/retest_runner.py;
# then each arm-run that crashed, did not count or did not run is run again in
# a run of its own, a baseline up to twice and any other arm once. After an
# arm-run that crashed the runner runs bench/gpu_state.sh --expect and stops the
# run if it fails; the driver checks it before and after the run too.
# llama-server runs pinned to vCPUs 0-7 with -t 8 and the n-gram table copied
# into process memory; the runner (the HTTP client) on vCPUs 8-10; the 1 s GPU
# sampler and a 5 s host sampler on vCPU 11. Nothing else runs on the host;
# the host's processes are recorded at the start and at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
SERVER=$ROOT/llama.cpp/build/bin/llama-server
PIN=a274a3948
M=$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
M2=${M/00001-of-00002/00002-of-00002}
DRAFT=$ROOT/models/drafter/Qwen3.5-0.8B-Q8_0.gguf
# the drafter's pinned hash and size, from the script that fetched it
DRAFT_SHA=$(sed -n 's/^SHA256=//p' bench/fetch_drafter.sh)
DRAFT_BYTES=$(sed -n 's/^SIZE=//p' bench/fetch_drafter.sh)
STAMP=$(date +%Y%m%d_%H%M%S)
PILOT=${D_PILOT:-0}
RUN=${D_RUN:-}
case $PILOT in 0|load|load-e1|load-f1) ;; *) echo "REFUSED: D_PILOT=$PILOT is not 0, load, load-e1 or load-f1" >&2; exit 2 ;; esac
# The registered runs: arms, seed, blocks, and what the whole invocation sets.
RUN_ENV=()
REPEATS=8
case $RUN in
  d1) SEED=20261209
      ARMS=baseline,baseline-b,spec-mtpe-n7,spec-mtpe-n8,ngram-cache,ngram-mod-n24,ngram-map-k4v-m8,spec-ext-n4
      RUN_ENV=(MODEL_DRAFT="$DRAFT") ;;
  d2) SEED=20261210
      ARMS=baseline,spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n4,baseline-cap,spec-mtpe-n1-cap,spec-mtpe-n2-cap,spec-mtpe-n4-cap
      RUN_ENV=(BENCH_THINK=off BENCH_HARDCAP_SUFFIX=-cap) ;;
  d3) SEED=20261211
      ARMS=baseline,baseline-c4,baseline-c8,spec-mtpe-n2,spec-mtpe-n2-c4,spec-mtpe-n2-c8,spec-mtpe-n1,spec-mtpe-n1-c8 ;;
  e1) SEED=20261213
      ARMS=baseline,baseline-b,spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n2-p30,spec-mtpe-n4-p30,spec-mtpe-n8-p30,spec-mtpe-n2-p75,spec-mtpe-n4-p75,spec-mtpe-n8-p75
      REPEATS=10 ;;
  f1) SEED=20261214
      ARMS=baseline,spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n2-p30,baseline-g0,spec-mtpe-n1-g0,spec-mtpe-n2-g0,spec-mtpe-n2-p30-g0,spec-mtpe-n2-r0,spec-mtpe-n2-p30-r0
      REPEATS=10 ;;
  "") [ "$PILOT" != 0 ] || { echo "REFUSED: set D_RUN to d1, d2, d3, e1 or f1" >&2; exit 2; } ;;
  *) echo "REFUSED: D_RUN=$RUN is not d1, d2, d3, e1 or f1" >&2; exit 2 ;;
esac
# the load pilot: the drafter, MTP depths 7 and 8, the n-gram types, four and
# eight in flight with thinking on; depth 4 free and capped with thinking off
LOAD_ON=spec-ext-n4,spec-mtpe-n7,spec-mtpe-n8,ngram-cache,ngram-mod-n24,ngram-map-k4v-m8,baseline-c4,spec-mtpe-n2-c4,baseline-c8,spec-mtpe-n2-c8,spec-mtpe-n1-c8
LOAD_OFF=spec-mtpe-n4,spec-mtpe-n4-cap
# Phase E's load pilot: its eight MTP arms, the positive control's records
LOAD_E1=spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n2-p30,spec-mtpe-n4-p30,spec-mtpe-n8-p30,spec-mtpe-n2-p75,spec-mtpe-n4-p75,spec-mtpe-n8-p75
# Phase F's load pilot: its ten arms, the positive control's records
LOAD_F1=baseline,spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n2-p30,baseline-g0,spec-mtpe-n1-g0,spec-mtpe-n2-g0,spec-mtpe-n2-p30-g0,spec-mtpe-n2-r0,spec-mtpe-n2-p30-r0
case $PILOT in
  0) OUT=$ROOT/results/${RUN}_$STAMP ;;
  load|load-e1|load-f1) [ -z "$RUN" ] || { echo "REFUSED: D_PILOT=$PILOT is a pilot of its own; unset D_RUN" >&2; exit 2; }
        case $PILOT in load) OUT=$ROOT/results/pilot/dload_$STAMP ;; load-e1) OUT=$ROOT/results/pilot/eload_$STAMP ;;
                       load-f1) OUT=$ROOT/results/pilot/fload_$STAMP ;; esac ;;
esac
# a directory that exists holds another run's files; nothing is written into it
[ -e "$OUT" ] && { echo "REFUSED: $OUT exists" >&2; exit 2; }
# Every lock a run in this repository or qwen3.6's takes, wherever this
# checkout is: a worktree's own lock alone would not keep out a run elsewhere.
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
# Every arm's server gets these, so the arms' argv differ only in speculation
# and slots (Phase A's argv). One slot comes from BENCH_PIN_SLOTS.
EXTRA="-cram 0 --no-cache-prompt -ctkd f16 -ctvd f16 --spec-draft-p-min 0 --spec-draft-sampling greedy"
# llama-server reads LLAMA_ARG_* and LLAMA_TRACE, ggml reads GGML_*, CUDA and
# cuBLAS read CUDA_*, CUBLAS_* and NVIDIA_TF32_OVERRIDE, the dynamic loader
# LD_PRELOAD and LD_LIBRARY_PATH, Python PYTHONPATH and PYTHONHOME, and the
# runner BENCH_* and MODEL_*: none may reach a run from the operator's shell.
# The runner sets CUDA_VISIBLE_DEVICES itself.
for v in $(compgen -e | grep -E '^(LLAMA_|GGML_|CUDA_|CUBLAS_|BENCH_|MODEL_|OMP_|GOMP_|KMP_)'); do unset "$v"; done
unset LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH PYTHONHOME NVIDIA_TF32_OVERRIDE
export LLAMA_SERVER_BIN=$SERVER MODEL_TARGET=$M BENCH_GPU=0 BENCH_PORT=18131 \
       BENCH_MAX_TOKENS=512 BENCH_FLAVOR=master BENCH_PROMPTS=mtbench40 BENCH_CTX=16384 \
       BENCH_ENGRAM=copy BENCH_PIN_CPUS=0-7 BENCH_THREADS=8 BENCH_THINK=on \
       BENCH_CONCURRENCY=1 BENCH_LOGPROBS=off BENCH_CACHE_PROMPT=off \
       BENCH_LOG_VERBOSITY=4 BENCH_SERVER_EXTRA="$EXTRA" BENCH_PIN_SLOTS=on \
       BENCH_CRASH_GATE="bash bench/gpu_state.sh --expect" PYTHONDONTWRITEBYTECODE=1
[ ${#RUN_ENV[@]} -gt 0 ] && export "${RUN_ENV[@]}"
# The runner, and every server it starts, get this environment and nothing
# else: a list of what may pass rather than of what may not, so a variable
# nobody thought of (GLIBC_TUNABLES, MALLOC_*, LD_AUDIT) cannot reach a run.
RUNNER_ENV=(PATH="$PATH" HOME="$HOME")
for v in LANG LC_ALL TZ USER; do [ -n "${!v+x}" ] && RUNNER_ENV+=("$v=${!v}"); done
while IFS= read -r kv; do RUNNER_ENV+=("$kv"); done \
  < <(env | grep -E '^(BENCH_[A-Z_]+|MODEL_[A-Z_]+|LLAMA_SERVER_BIN|PYTHONDONTWRITEBYTECODE)=')
# how long one observation may take: a clock check, the kernel log, ps
OBS_TIMEOUT=60

# A refusal before the run is armed leaves nothing behind; a stop after it
# writes its reason to the run's directory as well.
die() {
  echo "REFUSED: $*" >&2
  [ "${ARMED:-0}" = 1 ] && printf '%s\n' "$*" >> "$OUT/STOPPED.txt"
  exit 2
}

# ---- lock first, then check; the run's directory is made once every check passed
TAKEN=()
for L in "${LOCKS[@]}"; do
  if ( set -C; printf 'pid=%s phase D qwen4 since %s out=%s\n' "$$" "$(date -Iseconds)" "$OUT" > "$L" ) 2>/dev/null; then
    TAKEN+=("$L")
  else
    for T in "${TAKEN[@]}"; do rm -f "$T"; done
    echo "REFUSED: lock $L is held: $(cat "$L" 2>/dev/null)" >&2; exit 2
  fi
done

# the preflight's records, moved into the run's directory once it exists
PRE=$(mktemp -d)
PIDS=$PRE/.pids
declare -A WAITPID=()
# spawn NAME CMD...: CMD runs as the leader of a new session, with no terminal
# input; its pid, which is also the session id, goes to $PIDS/NAME. The runner
# starts llama-server in a session of its own (os.setsid), so stopping the
# runner's session does not reach the server: the runner's TERM handler stops
# it, and the cleanup below stops any llama-server still on the port.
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
# stop NAME: TERM the session, KILL what is left after 120 s, reap. The runner's
# TERM handler stops its server, which may take 30 s for a TERM, 15 more for a
# KILL and 60 for the card's memory to settle.
stop() {
  local name=$1 sid i
  if [ -s "$PIDS/$name" ]; then
    sid=$(cat "$PIDS/$name")
    pkill -TERM -s "$sid" 2>/dev/null
    for i in $(seq 1 1200); do pgrep -s "$sid" >/dev/null 2>&1 || break; sleep 0.1; done
    pkill -KILL -s "$sid" 2>/dev/null
  fi
  [ -n "${WAITPID[$name]:-}" ] && wait "${WAITPID[$name]}" 2>/dev/null
  unset "WAITPID[$name]"
  rm -f "$PIDS/$name"
}
T_START=$(date '+%Y-%m-%d %H:%M:%S')
ARMED=0   # set once the preflight passes; before that the cleanup removes only the locks and its records
# a load pilot's files all carry the run's start as their time: the time each
# was written would give every arm-run's duration
pilot_flatten() {
  [ "$PILOT" != 0 ] && [ "$ARMED" = 1 ] && find "$OUT" -exec touch -h -d "$T_START" {} +
  return 0
}
cleanup() {
  trap '' INT TERM
  if [ "$ARMED" = 1 ]; then
    [ -e "$PIDS/runner" ] && stop runner
    # only a server this run started: it inherited BENCH_OUT under $OUT
    for p in $(pgrep -x llama-server); do
      if tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -q "^BENCH_OUT=$OUT/"; then
        echo "cleanup: stopping llama-server $p that this run started" >&2
        kill -TERM "$p" 2>/dev/null; sleep 10; kill -KILL "$p" 2>/dev/null
      fi
    done
    [ -e "$PIDS/host" ] && stop host
    [ -e "$PIDS/tele" ] && stop tele
    # every observation here is bounded: a cleanup that hangs keeps the locks
    timeout "$OBS_TIMEOUT" sudo -n journalctl -k --since "$T_START" --no-pager -o short-iso > "$OUT/kernel.log" 2>&1 \
      || echo "KERNEL LOG UNAVAILABLE" > "$OUT/kernel.log"
    timeout "$OBS_TIMEOUT" bash bench/gpu_state.sh > "$OUT/gpu_state_end.txt" 2>&1
    # process names only: other users' command lines stay out of the record
    timeout "$OBS_TIMEOUT" ps -eo pid,ppid,etimes,pcpu,comm > "$OUT/ps_end.txt" 2>&1
    # the same rule over the two snapshots and the host now, names only
    timeout "$OBS_TIMEOUT" python3 bench/quiet_host.py --driver $$ --end "$OUT/ps_start.txt" "$OUT/ps_end.txt" \
      > "$OUT/HOST_ACTIVITY.txt" 2>&1
    [ $? -le 1 ] || echo "the check of the host's activity at the end did not complete" >> "$OUT/HOST_ACTIVITY.txt"
    timeout "$OBS_TIMEOUT" sudo -n nvidia-smi -i 0 -pl 420 >/dev/null 2>&1
    pilot_flatten
  fi
  rm -rf "$PRE"
  for T in "${TAKEN[@]}"; do rm -f "$T"; done
}
# a run stopped by a signal says so in its directory, as every stopped run does
on_signal() {
  echo "stopped by signal $1" >&2
  [ "$ARMED" = 1 ] && printf 'stopped by signal %s\n' "$1" >> "$OUT/STOPPED.txt"
  exit "$2"
}
trap cleanup EXIT
trap 'on_signal SIGINT 130' INT
trap 'on_signal SIGTERM 143' TERM

ver=$("$SERVER" --version 2>&1)
case "$ver" in *"commit $PIN"*) ;; *) die "llama-server is not commit $PIN: $ver" ;; esac
# each split against the size and sha256 the registration lists for it
# (PREREGISTRATION.md, "Host and build"), not only against its own record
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
if [ "$RUN" = d1 ] || [ "$PILOT" = load ]; then
  [ -n "$DRAFT_SHA" ] && [ -n "$DRAFT_BYTES" ] || die "bench/fetch_drafter.sh pins no hash or size"
  [ "$(cut -d' ' -f1 "$DRAFT.sha256ok" 2>/dev/null)" = "$DRAFT_SHA" ] \
    || die "$DRAFT has no sha256 record from bench/fetch_drafter.sh matching $DRAFT_SHA"
  [ "$(stat -L -c %s "$DRAFT" 2>/dev/null)" = "$DRAFT_BYTES" ] || die "$DRAFT is not $DRAFT_BYTES bytes"
fi
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi failed"
[ -z "$(echo "$apps" | grep -v '^$')" ] || die "the card has compute processes: $apps"
pl=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1) || die "nvidia-smi failed"
[ "${pl%.*}" -eq 420 ] || die "power limit is $pl W, not 420"
load=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' || die "load average is $load"
pgrep -x llama-server >/dev/null && die "a llama-server is running"
ss -ltn "sport = :$BENCH_PORT" | grep -q LISTEN && die "port $BENCH_PORT is in use"
# nothing outside this driver's tree waits in a loop (bench/quiet_host.py): two
# such loops ran through A2 and all of Phase D, in ps_start.txt, read by nobody;
# their command lines go to this console only, never to a file
quiet=$(timeout "$OBS_TIMEOUT" python3 bench/quiet_host.py --driver $$ 2>&1 < /dev/null)
[ $? = 0 ] || die "the host is not quiet, outside this driver: $(echo "$quiet" | sed 's/$/;/' | tr '\n' ' ')"
# a refusal prints the suite's output to the console and names the tests that
# failed (the preflight directory is removed on a refusal); a passing suite's
# output is kept with the run. On 2026-12-07 one failure that seven reruns did
# not reproduce left nothing to read.
python3 -m unittest -q tests.test_runner_vendored tests.test_qwen4_runner tests.test_phase_d tests.test_phase_e \
  tests.test_phase_f > "$PRE/preflight_tests.txt" 2>&1 \
  || { cat "$PRE/preflight_tests.txt" >&2; false; } \
  || die "the runner's tests do not pass: $(grep -E '^(FAIL|ERROR):' "$PRE/preflight_tests.txt" | tr '\n' ' ')"
# every arm's argv as the runner would start it, from this environment, against
# what analysis/d_report.py requires of a counted arm-run; nothing is started
if [ "$PILOT" = load ]; then
  env MODEL_DRAFT="$DRAFT" python3 bench/d_argv_check.py "$LOAD_ON" > "$PRE/argv_check.txt" 2>&1 \
    && env BENCH_THINK=off BENCH_HARDCAP_SUFFIX=-cap python3 bench/d_argv_check.py "$LOAD_OFF" >> "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one analysis/d_report.py requires: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
elif [ "$PILOT" = load-e1 ]; then
  python3 bench/d_argv_check.py "$LOAD_E1" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one analysis/d_report.py requires: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
elif [ "$PILOT" = load-f1 ]; then
  # the argv and environment each arm will have in f1, at -lv 4; the pilot's own
  # -lv 5 and debug variables are checked from its records by bench/f_control.py
  python3 bench/d_argv_check.py "$LOAD_F1" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one analysis/d_report.py requires: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
else
  python3 bench/d_argv_check.py "$ARMS" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one analysis/d_report.py requires: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
fi
# Phase E runs only after its load pilot's positive control passed on this very
# tree: the newest results/pilot/eload_*, or the one E_PILOT names, checked
# again from its records (bench/e_control.py --require)
EPILOT=
if [ "$RUN" = e1 ]; then
  EPILOT=${E_PILOT:-$(ls -d "$ROOT"/results/pilot/eload_* 2>/dev/null | sort | tail -1)}
  [ -n "$EPILOT" ] || die "no Phase E load pilot: run D_PILOT=load-e1 and bench/e_control.py on it first"
  head_sha=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/e_control.py --require "$EPILOT" --commit "$head_sha" > "$PRE/e_control_check.txt" 2>&1 \
    || die "the positive control does not let Phase E run: $(tr '\n' ' ' < "$PRE/e_control_check.txt")"
fi
# and Phase F only after its own: the newest results/pilot/fload_*, or the one
# F_PILOT names (bench/f_control.py --require)
FPILOT=
if [ "$RUN" = f1 ]; then
  FPILOT=${F_PILOT:-$(ls -d "$ROOT"/results/pilot/fload_* 2>/dev/null | sort | tail -1)}
  [ -n "$FPILOT" ] || die "no Phase F load pilot: run D_PILOT=load-f1 and bench/f_control.py on it first"
  head_sha=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/f_control.py --require "$FPILOT" --commit "$head_sha" > "$PRE/f_control_check.txt" 2>&1 \
    || die "the positive control does not let Phase F run: $(tr '\n' ' ' < "$PRE/f_control_check.txt")"
fi
ic=$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/.claude/settings.json"))).get("idleCompaction"))' 2>/dev/null)
[ "$ic" = False ] || die "the operator's Claude Code settings do not turn idle compaction off ($ic)"
sudo -n true 2>/dev/null || die "sudo -n fails: the kernel log could not be read at the end"
# every phase ran with the clock offsets this host applies at boot; a run in
# another state is not comparable with them (PREREGISTRATION.md, erratum)
# expect_state FILE WHEN: the clock check, bounded, saying which way it failed
expect_state() {
  timeout "$OBS_TIMEOUT" bash bench/gpu_state.sh --expect > "$1" 2>&1
  local rc=$?
  [ "$rc" = 124 ] && die "bench/gpu_state.sh --expect timed out after $OBS_TIMEOUT s ($2)"
  [ "$rc" = 0 ] || die "the card's clock state is not the one every phase ran in ($2): $(tr '\n' ' ' < "$1")"
}
expect_state "$PRE/gpu_state.txt" "before the run"
# process names only: other users' command lines stay out of the record
ps -eo pid,ppid,etimes,pcpu,comm > "$PRE/ps_start.txt" 2>&1
# every check passed: the run's directory now, and nothing in it before
mkdir -p "$(dirname "$OUT")" && mkdir "$OUT" || die "could not create $OUT"
mv "$PRE"/* "$OUT"/
PIDS=$OUT/.pids; mkdir -p "$PIDS"
ARMED=1

# The samplers run for the registered runs only. The load pilot keeps nothing
# a decode rate could be derived from, and a 1 s trace of utilisation and
# power over two requests is such a thing; its peak memory comes from the
# runner's own sampler.
if [ "$PILOT" = 0 ]; then
  spawn tele env BENCH_TELEMETRY_OUT="$OUT/telemetry.csv" taskset -c "$TELE_CPU" chrt -i 0 \
    bash bench/gpu_telemetry.sh raw 1 d >> "$OUT/telemetry.start" 2>&1 || die "the GPU sampler did not start"
  # every 5 s: the time, CPU and memory pressure totals, and the per-vCPU counters
  spawn host taskset -c "$TELE_CPU" chrt -i 0 bash -c 'while :; do
    printf "@ %s\n" "$(date +%s.%N)"; cat /proc/pressure/cpu /proc/pressure/memory
    grep "^cpu[0-9]" /proc/stat; sleep 5; done' > "$OUT/host.log" 2>&1 || die "the host sampler did not start"
  sleep 2
  [ -s "$OUT/telemetry.csv" ] || die "the GPU sampler wrote nothing"
  [ -s "$OUT/host.log" ] || die "the host sampler wrote nothing"
fi

{
  echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; uname -a
  echo "llama-server: $ver" | tr '\n' ' '; echo
  echo "run: ${RUN:-none}  seed: ${SEED:-none}  arms: ${ARMS:-none}"
  echo "pilot: $PILOT  client cpus: $CLIENT_CPUS  sampler cpu: $TELE_CPU"
  env | grep -E '^(BENCH_|LLAMA_SERVER_BIN|MODEL_)' | sort
  cat "$M.sha256ok" "$M2.sha256ok"
  if [ "$RUN" = d1 ] || [ "$PILOT" = load ]; then cat "$DRAFT.sha256ok"; echo "drafter bytes: $DRAFT_BYTES"; fi
  [ "$RUN" = e1 ] && echo "positive control: $(head -1 "$OUT/e_control_check.txt")"
  [ "$RUN" = f1 ] && echo "positive control: $(head -1 "$OUT/f_control_check.txt")"
  cat "$OUT/gpu_state.txt"
  nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv
  free -b; df -h /tmp | tail -1
  echo "loadavg: $(cat /proc/loadavg)"
  echo "idleCompaction in the operator's Claude Code settings: $ic"
  echo "graphics and compute processes on the card:"; nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
  nvidia-smi | sed -n '/Processes/,$p'
  echo "git: $(git rev-parse HEAD) $(git status --porcelain --untracked-files=no | wc -l) modified tracked files"
} > "$OUT/env.txt" 2>&1

# samplers: a run whose 1 s or 5 s sampler died has no record of its conditions
samplers_alive() {
  [ "$PILOT" != 0 ] && return 0
  alive tele || die "the GPU sampler died ($1)"
  alive host || die "the host sampler died ($1)"
}

# run_square DIR [ENV=VALUE ...]: one runner invocation into $OUT/DIR
run_square() {
  local dir=$1; shift
  echo "[$(date +%T)] $dir: $*"
  spawn runner env -i "${RUNNER_ENV[@]}" BENCH_OUT="$OUT/$dir" "$@" \
    taskset -c "$CLIENT_CPUS" python3 bench/retest_runner.py > "$OUT/$dir.console" 2>&1 \
    || die "the runner did not start"
  wait "${WAITPID[runner]}"; local rc=$?
  unset "WAITPID[runner]"; rm -f "$PIDS/runner"
  echo "[$(date +%T)] $dir exited $rc"
  # the runner stops at the first crash after which the card's state check
  # fails: it writes CRASH_GATE_FAILED and exits 3, and either ends the run
  [ -f "$OUT/$dir/CRASH_GATE_FAILED" ] \
    && die "$dir: bench/gpu_state.sh --expect failed after a crash: $(cat "$OUT/$dir/CRASH_GATE_FAILED")"
  [ "$rc" = 3 ] && die "$dir: the runner stopped the run (exit 3)"
  # A crashed arm-run makes the runner write RUN_FAILED.json; the analysis counts
  # what is valid and lists the rest. Neither marker means it did not finish.
  if [ -f "$OUT/$dir/RUN_COMPLETE.json" ]; then :
  elif [ -f "$OUT/$dir/RUN_FAILED.json" ]; then echo "$dir: RUN_FAILED.json"
  else die "$dir wrote neither RUN_COMPLETE.json nor RUN_FAILED.json (exit $rc)"
  fi
  samplers_alive "after $dir"
}

# retry_round N PREFIX: the arm-runs analysis/d_report.py says need attempt N+1
# (N = 1: every cell not counted after the square; N = 2: baselines still not
# counted after their first retry), each in a run of its own. The list is read
# on its own descriptor, so nothing a runner does with its input can consume it.
retry_round() {
  local n=$1 prefix=$2 arm rep
  # a reason that voids half the square, the baselines among it, stops the run
  # here; die writes it to STOPPED.txt in the run's directory
  python3 analysis/d_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen ($n): $(cat "$OUT/retries_$n.err" "$OUT/retries_$n.txt" | tr '\n' ' ')"
  while read -r -u 3 arm rep; do
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_REPEATS=1 BENCH_ORDER=cyclic
  done 3< "$OUT/retries_$n.txt"
}

# every retry the lists named ran, into its own directory, and finished
retries_ran() {
  local n prefix arm rep d
  for n in 1 2; do
    prefix=retry; [ "$n" = 2 ] && prefix=retry2
    [ -f "$OUT/retries_$n.txt" ] || die "retries_$n.txt is missing"
    while read -r -u 4 arm rep; do
      d="$OUT/${prefix}_${arm}_rep${rep}"
      [ -d "$d" ] || die "the retry of $arm rep$rep in retries_$n.txt has no directory"
      [ -f "$d/RUN_COMPLETE.json" ] || [ -f "$d/RUN_FAILED.json" ] \
        || die "the retry of $arm rep$rep wrote neither marker"
    done 4< "$OUT/retries_$n.txt"
  done
}

case $PILOT in
  load)
    run_square on BENCH_ARMS="$LOAD_ON" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
      MODEL_DRAFT="$DRAFT"
    run_square off BENCH_ARMS="$LOAD_OFF" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
      BENCH_THINK=off BENCH_HARDCAP_SUFFIX=-cap ;;
  load-e1)
    run_square e1 BENCH_ARMS="$LOAD_E1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on ;;
  load-f1)
    # -lv 5 and the two debug variables for this pilot alone (retest_runner.py,
    # BENCH_GRAPH_DEBUG); they replace the run's -lv 4 in the runner's environment
    run_square f1 BENCH_ARMS="$LOAD_F1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
      BENCH_LOG_VERBOSITY=5 BENCH_GRAPH_DEBUG=on
    # an arm-run that crashed with an Xid 109 against its server runs once more,
    # in a run of its own (bench/f_control.py --retries, from the kernel log so far;
    # the cleanup writes the whole run's kernel.log over it)
    timeout "$OBS_TIMEOUT" sudo -n journalctl -k --since "$T_START" --no-pager -o short-iso > "$OUT/kernel.log" 2>&1 \
      || echo "KERNEL LOG UNAVAILABLE" > "$OUT/kernel.log"
    python3 bench/f_control.py --retries "$OUT" > "$OUT/retries_1.txt" 2> "$OUT/retries_1.err" \
      || die "no pilot retries chosen: $(cat "$OUT/retries_1.err" "$OUT/retries_1.txt" | tr '\n' ' ')"
    while read -r -u 3 arm; do
      run_square "f1_retry_$arm" BENCH_ARMS="$arm" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
        BENCH_LOG_VERBOSITY=5 BENCH_GRAPH_DEBUG=on
    done 3< "$OUT/retries_1.txt" ;;
  0)
    run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
    retry_round 1 retry
    retry_round 2 retry2
    retries_ran ;;
esac
samplers_alive "at the end"
# the clock state again at the end; a run that ends in another state is not complete
expect_state "$OUT/gpu_state_after.txt" "at the end"
date -Iseconds > "$OUT/RUN_COMPLETE"
pilot_flatten
echo "done: $OUT"
