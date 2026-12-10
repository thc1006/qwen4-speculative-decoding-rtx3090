#!/usr/bin/env bash
# Phase M load pilot: D_PILOT=load-m1 -> bench/m_control.py.
#   setsid -w bash chain_mpilot.sh <sha of main, pasted from git rev-parse>
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_mpilot.sh <sha>}
L=$(dirname "$(readlink -f "$0")")/chain_mpilot_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT; logs in $L"
same_tree || stop "not the expected clean checkout"
python3 bench/h_prompts.py check --offline > "$L/h_prompts_check.txt" 2>&1 || stop "h_prompts check --offline fails: $(tail -2 "$L/h_prompts_check.txt" | tr '\n' ' ')"
offsets_back start
run_step load-m1 "$L/mload.console" "$R/results/pilot/mload_*" D_PILOT=load-m1
rc=$?; P=$NEWDIR
log "pilot rc=$rc dir=${P:-none}"
offsets_back after_pilot
if [ "$rc" = 0 ] && [ -n "$P" ]; then
  python3 bench/m_control.py "$P" > "$L/m_control.txt" 2>&1; crc=$?
  log "m_control rc=$crc: $(head -8 "$L/m_control.txt" | tr '\n' ' ' | cut -c1-600)"
fi
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (pilot rc=$rc)"
rmdir "$L/.running"
