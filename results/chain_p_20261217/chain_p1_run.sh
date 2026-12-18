#!/usr/bin/env bash
# Phase P run: D_RUN=p1 with the pilot named (it passed on this commit). No report here:
# the run's data is not read until analysis/p_report.py is written and reviewed.
#   setsid -w bash chain_p1_run.sh <sha of the run's commit, pasted from git rev-parse> <pilot dir>
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_p1_run.sh <sha> <pilot dir>}
PILOT=${2:?usage: chain_p1_run.sh <sha> <pilot dir>}
L=$(dirname "$(readlink -f "$0")")/chain_p1_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
unset K_PILOT N_PILOT P_PILOT
offsets_back() {
  if bash bench/gpu_state.sh --expect --limit 420 > "$L/gpu_state_$1.txt" 2>&1; then log "card as booted, enforced 420 W ($1)"
  else log "WARNING: gpu_state --expect --limit 420 fails ($1): $(tr '\n' ' ' < "$L/gpu_state_$1.txt" | cut -c1-300)"; fi
  log "power ($1): $(nvidia-smi --query-gpu=power.limit,enforced.power.limit --format=csv,noheader)"
}
memstate() { log "memory ($1): $(awk '/^(MemAvailable|Shmem):/{printf "%s %d MiB  ", $1, $2/1024}' /proc/meminfo)/tmp used $(df -m /tmp | awk 'NR==2{print $3}') MiB"; }
memok() { awk '/^MemAvailable:/{a=$2} /^Shmem:/{s=$2} END{exit !(a >= 24*1024*1024 && s < 2*1024*1024)}' /proc/meminfo; }
markers() { ls "$1" 2>/dev/null | grep -E 'NOT_RESTORED|RESTORED|STOPPED|NO_WARMUP|LOAD_STOPPED|RUN_COMPLETE' | while read -r m; do log "file in $(basename "$1"): $m"; done; }
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT with pilot $PILOT; logs in $L"
same_tree || stop "not the expected clean checkout"
[ -d "$PILOT" ] || stop "no pilot directory $PILOT"
offsets_back start
memstate start
memok || stop "host memory: MemAvailable below 24 GiB or Shmem above 2 GiB (tmpfs scratch?)"
run_step p1 "$L/p1.console" "$R/results/p1_*" D_RUN=p1 P_PILOT="$PILOT"
rc=$?; I=$NEWDIR
log "p1 rc=$rc dir=${I:-none}${I:+: $(cat "$I/STOPPED.txt" 2>/dev/null | tr '\n' ' ' | cut -c1-300)}"
markers "$I"
offsets_back after_p1
memstate after_p1
log "Xid/NVRM lines in the run's kernel log: $(grep -ciE 'xid|nvrm' "$I/kernel.log" 2>/dev/null)"
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (p1 rc=$rc)"
rmdir "$L/.running"
exit "$rc"
