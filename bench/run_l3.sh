#!/usr/bin/env bash
# Phase L3: can other work share the host, and does the sampler matter
# (PREREGISTRATION.md, phase L3 as revised before its run).
#   bash bench/run_l3.sh            -> results/l3_<stamp>/
#   L3_DRY=1 bash bench/run_l3.sh   sleep in place of llama-bench, one round
# Stop it with TERM. Started in the background, bash leaves SIGINT ignored for
# it (no job control), so an INT is not seen; TERM runs the cleanup below.
#
# Eight conditions, ten rounds, each round a seeded random order. llama-bench
# runs pinned to vCPUs 0-7 with -t 8 and the table copied into process memory
# (-lm none -lzm off). Loads run on vCPUs 8-10; the 1 s sampler has vCPU 11 to
# itself. A load starts LEAD_S before llama-bench and stops after it; GAP_S
# separates invocations. An invocation that fails its checks is run again once
# at the end of its round.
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
WORK_CPUS=8-10
TELE_CPU=11
TIMEOUT_S=900
LEAD_S=30
GAP_S=15
ROUNDS=10
SEED=20261205
DRY=${L3_DRY:-0}
[ "$DRY" = 1 ] && ROUNDS=1 && LEAD_S=5 && GAP_S=2
FIXED=(-m "$M" -ngl 999 -fa on -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0
       -d 0 -p 512 -n 128 -r 5 -t 8 -lm none -lzm off -o jsonl)
CONDS=(N N2 C M R P W T0)
# Busy fraction of vCPUs 8-10 over an invocation (steal and iowait count as
# not busy): at least MIN_BUSY for a load to count, at most MAX_BUSY where those
# vCPUs are meant to be idle.
declare -A MIN_BUSY=([C]=0.90 [M]=0.90 [R]=0.20)
declare -A MAX_BUSY=([N]=0.10 [N2]=0.10 [P]=0.10 [W]=0.10 [T0]=0.10)
WORKTMP=$HOME/.cache/qwen4-l3-worktmp
MEMMAX=6442450944   # 6 GiB, the R scope's MemoryMax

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
cleanup() {
  trap '' INT TERM   # a second signal must not cut the cleanup short
  [ -s "$PIDS/child" ] && printf 'interrupted\t%s\t%s\n' "$INVOCATION" "$(date -Iseconds)" >> "$OUT/index.tsv"
  local f
  for f in "$PIDS"/*; do [ -e "$f" ] && stop "$(basename "$f")"; done
  # the leak check: any process a record here names that still runs
  if ! left=$(python3 "$OWN" --living "$PIDS"/* "$PIDS"/.stopped/* 2>&1); then
    echo "cleanup: still running after the cleanup: $left" >&2
    echo "$left" > "$OUT/LEAKED.txt"
  fi
  rm -rf "${WORKTMP:?}"/mutate-* 2>/dev/null
  sudo -n nvidia-smi -i 0 -pl 420 >/dev/null 2>&1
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
pl=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1) || die "nvidia-smi failed"
[ "${pl%.*}" -eq 420 ] || die "power limit is $pl W, not 420"
load=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' || die "load average is $load"
python3 bench/own_signal.py --any-named llama-server > /dev/null || die "a llama-server is running"
command -v stress-ng >/dev/null || die "stress-ng is missing"
[ -x /usr/bin/time ] || die "GNU time is missing"
got=$(systemd-run --user --scope -q -p MemoryMax=$MEMMAX -- bash -c \
      'cat "/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/memory.max"') || die "cannot start a user scope"
[ "$got" = "$MEMMAX" ] || die "a scope's memory.max reads $got, not $MEMMAX: MemoryMax is not applied"
mkdir -p "$WORKTMP"; rm -rf "${WORKTMP:?}"/mutate-*

TELE_N=0
start_tele() {
  TELE_N=$((TELE_N + 1))
  local f=$OUT/telemetry.csv
  [ "$TELE_N" -gt 1 ] && f=$(printf '%s/telemetry_%02d.csv' "$OUT" "$TELE_N")
  BENCH_TELEMETRY_OUT=$f spawn tele taskset -c "$TELE_CPU" chrt -i 0 \
    bash bench/gpu_telemetry.sh raw 1 l3 >> "$OUT/telemetry.start" 2>&1 || die "the sampler did not start"
  sleep 2
  [ -s "$f" ] || die "the sampler wrote nothing to $f"
}
start_tele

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
  echo "bench cpus: $BENCH_CPUS  work cpus: $WORK_CPUS  telemetry cpu: $TELE_CPU  lead: $LEAD_S s  gap: $GAP_S s  seed: $SEED  dry: $DRY"
  for k in "${!MIN_BUSY[@]}"; do echo "min busy of vCPUs 8-10 for $k: ${MIN_BUSY[$k]}"; done
  for k in "${!MAX_BUSY[@]}"; do echo "max busy of vCPUs 8-10 for $k: ${MAX_BUSY[$k]}"; done
  cat "$M.sha256ok" "$M2.sha256ok"
  nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv
  free -b; df -h /tmp | tail -1
} > "$OUT/env.txt" 2>&1

start_load() {
  case $1 in
    N|N2) ;;
    C) spawn load stress-ng --cpu 3 --taskset "$WORK_CPUS" --timeout 0 --metrics-brief > "$OUT/$INVOCATION.load" 2>&1 ;;
    M) spawn load stress-ng --stream 3 --taskset "$WORK_CPUS" --timeout 0 --metrics-brief > "$OUT/$INVOCATION.load" 2>&1 ;;
    P) spawn load stress-ng --cpu 8 --taskset "$BENCH_CPUS" --timeout 0 --metrics-brief > "$OUT/$INVOCATION.load" 2>&1 ;;
    W) spawn load stress-ng --cpu 1 --cpu-load 20 --taskset 7 --timeout 0 --metrics-brief > "$OUT/$INVOCATION.load" 2>&1 ;;
    R) spawn load systemd-run --user --scope -q -p MemoryMax=$MEMMAX -- \
         taskset -c "$WORK_CPUS" env TMPDIR="$WORKTMP" PYTHONDONTWRITEBYTECODE=1 bash -c \
         'while true; do python3 -m unittest -q tests.test_runner_vendored tests.test_qwen4_runner; python3 tests/mutate.py; done' \
         > "$OUT/$INVOCATION.load" 2>&1 ;;
    T0) stop tele ;;
  esac || die "the load for $1 did not start"
}
# The busy fraction of vCPUs 8-10 between two /proc/stat snapshots.
busy() {
  python3 - "$1" "$2" <<'PY'
import sys
def cpus(p):
    d = {}
    for line in open(p):
        f = line.split()
        if f and f[0] in ("cpu8", "cpu9", "cpu10"):
            v = list(map(int, f[1:9]))
            d[f[0]] = (sum(v), v[3] + v[4] + v[7])   # total; idle + iowait + steal
    return d
a, b = cpus(sys.argv[1]), cpus(sys.argv[2])
tot = sum(b[k][0] - a[k][0] for k in a); idle = sum(b[k][1] - a[k][1] for k in a)
print(f"{(tot - idle) / tot:.3f}" if tot else "nan")
PY
}
stat_cpus() { grep -E '^cpu([0-9]|1[01]) ' /proc/stat; sed 's/^/psi_cpu /' /proc/pressure/cpu; sed 's/^/psi_memory /' /proc/pressure/memory; }

printf 'seq\tround\tpos\tname\tattempt\trc\tload_alive\ttele_alive\tbusy_8_10\tvalid\tstart\tend\targv\n' > "$OUT/index.tsv"
SEQ=0
run_one() {  # round pos name attempt -> sets VALID
  local r=$1 pos=$2 name=$3 attempt=$4
  SEQ=$((SEQ + 1))
  INVOCATION=$(printf '%03d_r%d_p%d_%s_a%d' "$SEQ" "$r" "$pos" "$name" "$attempt")
  start_load "$name"
  sleep "$LEAD_S"
  local argv=(taskset -c "$BENCH_CPUS" "$BIN" "${FIXED[@]}")
  [ "$DRY" = 1 ] && argv=(sleep 3)
  stat_cpus > "$OUT/$INVOCATION.pre"
  local t0; t0=$(date -Iseconds)
  spawn child /usr/bin/time -f '%e %F %R %M' -o "$OUT/$INVOCATION.time" timeout "$TIMEOUT_S" "${argv[@]}" \
    > "$OUT/$INVOCATION.jsonl" 2> "$OUT/$INVOCATION.err" || die "llama-bench did not start"
  wait "${WAITPID[child]}"; local rc=$?
  unset "WAITPID[child]"; rm -f "$PIDS/child"
  stat_cpus > "$OUT/$INVOCATION.post"
  local t1; t1=$(date -Iseconds)
  local la=none ta=no
  case $name in C|M|P|W|R) alive load && la=yes || la=no ;; esac
  alive tele && ta=yes
  local b; b=$(busy "$OUT/$INVOCATION.pre" "$OUT/$INVOCATION.post")
  stop load
  [ "$name" = R ] && rm -rf "${WORKTMP:?}"/mutate-*
  [ "$name" = T0 ] && start_tele
  VALID=yes
  [ "$rc" = 0 ] || VALID=no
  [ "$la" = no ] && VALID=no
  [ "$name" != T0 ] && [ "$ta" = no ] && VALID=no
  if [ -n "${MIN_BUSY[$name]:-}" ]; then
    awk -v b="$b" -v m="${MIN_BUSY[$name]}" 'BEGIN{exit !(b >= m)}' || VALID=no
  fi
  if [ -n "${MAX_BUSY[$name]:-}" ]; then
    awk -v b="$b" -v m="${MAX_BUSY[$name]}" 'BEGIN{exit !(b <= m)}' || VALID=no
  fi
  # llama-bench writes one row per test, pp512 and tg128
  if [ "$DRY" != 1 ] && [ "$(grep -c . "$OUT/$INVOCATION.jsonl" 2>/dev/null)" != 2 ]; then VALID=no; fi
  if [ "$name" != T0 ] && [ "$ta" = no ]; then stop tele; start_tele; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$SEQ" "$r" "$pos" "$name" "$attempt" "$rc" \
    "$la" "$ta" "$b" "$VALID" "$t0" "$t1" "${argv[*]}" >> "$OUT/index.tsv"
  echo "[$(date +%T)] $INVOCATION rc=$rc load=$la tele=$ta busy8-10=$b valid=$VALID $(python3 "$ROOT/bench/l1_summary.py" "$OUT/$INVOCATION.jsonl" 2>/dev/null)"
  INVOCATION=""
  sleep "$GAP_S"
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
# Written only here, after every scheduled invocation and retry: the report
# gives no verdict without it.
date -Iseconds > "$OUT/RUN_COMPLETE"
echo "done: $OUT"
