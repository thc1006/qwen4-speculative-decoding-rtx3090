#!/usr/bin/env bash
# Phase G load pilot: D_PILOT=load-g1 -> bench/g_control.py -> g_predictions --pp.
#   setsid -w bash chain_gpilot.sh <sha of main, pasted from git rev-parse>
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_gpilot.sh <sha> [G_CTX]}
CTX=${2:-}
L=$(dirname "$(readlink -f "$0")")/chain_gpilot_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT${CTX:+, G_CTX=$CTX}; logs in $L"
same_tree || stop "not the expected clean checkout"
[ "$(ls bench/g_build/prompts 2>/dev/null | wc -l)" -ge 32 ] || stop "bench/g_build/prompts is not in place"
offsets_back start
run_step load-g1 "$L/gload.console" "$R/results/pilot/gload_*" D_PILOT=load-g1 ${CTX:+G_CTX=$CTX}
rc=$?; P=$NEWDIR
log "pilot rc=$rc dir=${P:-none}"
offsets_back after_pilot
if [ "$rc" = 0 ] && [ -n "$P" ]; then
  python3 bench/g_control.py "$P" > "$L/g_control.txt" 2>&1; crc=$?
  log "g_control rc=$crc: $(head -3 "$L/g_control.txt" | tr '\n' ' ' | cut -c1-400)"
  if [ "$crc" = 0 ] && [ -f "$P/pp.json" ]; then
    python3 analysis/g_predictions.py ${CTX:+--ctx $CTX} --pp "$P/pp.json" > "$L/pp_predictions.md" 2>&1
    log "g_predictions --pp rc=$? -> $L/pp_predictions.md"
  fi
fi
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (pilot rc=$rc)"
rmdir "$L/.running"
