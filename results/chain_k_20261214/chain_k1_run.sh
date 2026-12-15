#!/usr/bin/env bash
# Phase K run: D_RUN=k1 with the pilot named (it passed on this commit). No report here:
# the run's data is not read until analysis/k_report.py is written and reviewed.
#   setsid -w bash chain_k1_run.sh <sha of the run's commit, pasted from git rev-parse> <pilot dir>
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_k1_run.sh <sha> <pilot dir>}
PILOT=${2:?usage: chain_k1_run.sh <sha> <pilot dir>}
L=$(dirname "$(readlink -f "$0")")/chain_k1_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
unset K_PILOT
offsets_back() {
  if bash bench/gpu_state.sh --expect --limit 420 > "$L/gpu_state_$1.txt" 2>&1; then log "card as booted, enforced 420 W ($1)"
  else log "WARNING: gpu_state --expect --limit 420 fails ($1): $(tr '\n' ' ' < "$L/gpu_state_$1.txt" | cut -c1-300)"; fi
  log "power ($1): $(nvidia-smi --query-gpu=power.limit,enforced.power.limit --format=csv,noheader)"
}
markers() { ls "$1" 2>/dev/null | grep -E 'NOT_RESTORED|RESTORED|STOPPED|LIMIT_CHANGED|RUN_COMPLETE' | while read -r m; do log "file in $(basename "$1"): $m"; done; }
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT with pilot $PILOT; logs in $L"
same_tree || stop "not the expected clean checkout"
[ -d "$PILOT" ] || stop "no pilot directory $PILOT"
offsets_back start
run_step k1 "$L/k1.console" "$R/results/k1_*" D_RUN=k1 K_PILOT="$PILOT"
rc=$?; I=$NEWDIR
log "k1 rc=$rc dir=${I:-none}${I:+: $(cat "$I/STOPPED.txt" 2>/dev/null | tr '\n' ' ' | cut -c1-300)}"
markers "$I"
offsets_back after_k1
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (k1 rc=$rc)"
rmdir "$L/.running"
exit "$rc"
