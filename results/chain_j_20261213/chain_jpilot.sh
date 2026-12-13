#!/usr/bin/env bash
# Phase J load pilot: D_PILOT=load-j1 -> bench/j_control.py.
#   setsid -w bash chain_jpilot.sh <sha of main, pasted from git rev-parse>
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_jpilot.sh <sha>}
L=$(dirname "$(readlink -f "$0")")/chain_jpilot_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT; logs in $L"
same_tree || stop "not the expected clean checkout"
offsets_back start
run_step load-j1 "$L/jload.console" "$R/results/pilot/jload_*" D_PILOT=load-j1
rc=$?; P=$NEWDIR
log "pilot rc=$rc dir=${P:-none}"
offsets_back after_pilot
if [ "$rc" = 0 ] && [ -n "$P" ]; then
  python3 bench/j_control.py "$P" > "$L/j_control.txt" 2>&1; crc=$?
  log "j_control rc=$crc: $(head -8 "$L/j_control.txt" | tr '\n' ' ' | cut -c1-600)"
fi
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (pilot rc=$rc)"
rmdir "$L/.running"
