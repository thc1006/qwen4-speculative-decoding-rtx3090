# sourced by the chain_g*, chain_h*, chain_i* and chain_m* scripts; not run on its own
set -u
R=$HOME/dev/qwen4-speculative-decoding-rtx3090
SETTLE_MAX=60   # x 30 s
QUIET_MAX=30    # x 60 s
TRIES=3
log() { echo "[$(date '+%F %T')] $*" >> "$L/chain.log"; }
stop() { log "STOP: $*"; log "loadavg $(cat /proc/loadavg)"; rmdir "$L/.running" 2>/dev/null; exit 1; }
unset D_PILOT D_RUN E_PILOT F_PILOT G_PILOT G_CTX H_PILOT I_PILOT M_PILOT J_PILOT J_CTX J_FALLBACK
for v in $(env | sed -n 's/^\(\(GGML\|LLAMA\|BENCH\)_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done
export PYTHONDONTWRITEBYTECODE=1
# a Python segfault (two on 2026-12-08, one refusing a pilot at preflight) leaves a traceback
export PYTHONFAULTHANDLER=1
load1() { cut -d' ' -f1 /proc/loadavg; }
settle() {
  local i
  for i in $(seq 1 "$SETTLE_MAX"); do
    awk -v l="$(load1)" 'BEGIN{exit !(l < 0.5)}' && return 0
    sleep 30
  done
  return 1
}
quiet() {
  local i out
  for i in $(seq 1 "$QUIET_MAX"); do
    out=$(python3 bench/quiet_host.py --driver $$ 2>&1) && return 0
    [ "$i" = 1 ] && log "host not quiet, waiting: $(echo "$out" | cut -d: -f1-2 | tr '\n' ';')"
    sleep 60
  done
  log "host still not quiet after $QUIET_MAX checks: $(echo "$out" | cut -d: -f1-2 | tr '\n' ';')"
  return 1
}
same_tree() {
  [ "$(git rev-parse HEAD)" = "$EXPECT" ] || { log "HEAD is $(git rev-parse HEAD), not $EXPECT"; return 1; }
  [ -z "$(git status --porcelain --untracked-files=no)" ] || { log "tracked files modified: $(git status --porcelain --untracked-files=no | tr '\n' ' ')"; return 1; }
}
gate() {
  same_tree || return 1
  settle || log "load still $(load1) after $SETTLE_MAX checks before $1 (run_d.sh decides at 1.0)"
  quiet || return 1
  log "$1 start (load $(load1))"
}
# run_step NAME CONSOLE GLOB ENV...: bench/run_d.sh with ENV; a refusal at its
# preflight for the load or a busy host, which leaves no directory, is tried
# again, up to TRIES times. Sets NEWDIR to the directory it made.
run_step() {
  local name=$1 console=$2 glob=$3; shift 3
  local t rc before
  NEWDIR=
  for t in $(seq 1 "$TRIES"); do
    gate "$name (try $t)" || return 1
    before=$(ls -d $glob 2>/dev/null)
    env "$@" bash bench/run_d.sh > "$console.$t" 2>&1; rc=$?
    log "$name rc=$rc (try $t)"
    NEWDIR=$(sed -n 's/^done: //p' "$console.$t" | tail -1)
    [ "$rc" = 0 ] && [ -n "$NEWDIR" ] && [ -f "$NEWDIR/RUN_COMPLETE" ] && return 0
    [ "$rc" = 0 ] && { log "$name exited 0 without a complete directory"; return 1; }
    NEWDIR=$(comm -13 <(echo "$before") <(ls -d $glob 2>/dev/null) | tail -1)
    log "$name: $(grep -m1 -E '^(REFUSED|STOPPED|stopped)' "$console.$t")"
    log "$name console tail: $(tail -3 "$console.$t" | tr '\n' ' ' | cut -c1-400)"
    [ -n "$NEWDIR" ] && { log "$name stopped after it started: $NEWDIR"; return 1; }
    grep -qE '^REFUSED: (load average is|the host is not quiet)' "$console.$t" || return 1
  done
  return 1
}
offsets_back() {   # the card as booted; any other state is logged loudly
  if bash bench/gpu_state.sh --expect > "$L/gpu_state_$1.txt" 2>&1; then log "card as booted ($1)"
  else log "WARNING: gpu_state --expect fails ($1): $(tr '\n' ' ' < "$L/gpu_state_$1.txt" | cut -c1-300)"; fi
}
