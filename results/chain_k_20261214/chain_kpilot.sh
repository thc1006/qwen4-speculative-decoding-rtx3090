#!/usr/bin/env bash
# Phase K load pilot: D_PILOT=load-k1 -> bench/k_control.py.
#   setsid -w bash chain_kpilot.sh <sha of main, pasted from git rev-parse>
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_kpilot.sh <sha>}
L=$(dirname "$(readlink -f "$0")")/chain_kpilot_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
unset K_PILOT
# Phase K changes the power limit: the card's check reads the enforced limit too
offsets_back() {
  if bash bench/gpu_state.sh --expect --limit 420 > "$L/gpu_state_$1.txt" 2>&1; then log "card as booted, enforced 420 W ($1)"
  else log "WARNING: gpu_state --expect --limit 420 fails ($1): $(tr '\n' ' ' < "$L/gpu_state_$1.txt" | cut -c1-300)"; fi
}
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT; logs in $L"
same_tree || stop "not the expected clean checkout"
offsets_back start
run_step load-k1 "$L/kload.console" "$R/results/pilot/kload_*" D_PILOT=load-k1
rc=$?; P=$NEWDIR
log "pilot rc=$rc dir=${P:-none}"
offsets_back after_pilot
log "power after: $(nvidia-smi --query-gpu=power.limit,enforced.power.limit --format=csv,noheader)"
if [ "$rc" = 0 ] && [ -n "$P" ]; then
  python3 bench/k_control.py "$P" > "$L/k_control.txt" 2>&1; crc=$?
  log "k_control rc=$crc: $(head -12 "$L/k_control.txt" | tr '\n' ' ' | cut -c1-800)"
fi
ls "$P" 2>/dev/null | grep -E 'NOT_RESTORED|RESTORED|STOPPED|LIMIT_CHANGED' | while read -r m; do log "marker: $m"; done
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (pilot rc=$rc)"
rmdir "$L/.running"
