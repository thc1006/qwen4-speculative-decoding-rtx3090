#!/usr/bin/env bash
# Phase J run: D_RUN=j1 with the pilot named -> j_report.py.
#   setsid -w bash chain_j1.sh <sha of the run's commit> <pilot dir>
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_j1.sh <sha> <pilot dir>}
PILOT=${2:?usage: chain_j1.sh <sha> <pilot dir>}
L=$(dirname "$(readlink -f "$0")")/chain_j1_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT with pilot $PILOT; logs in $L"
same_tree || stop "not the expected clean checkout"
[ -d "$PILOT" ] || stop "no pilot directory $PILOT"
offsets_back start
run_step j1 "$L/j1.console" "$R/results/j1_*" D_RUN=j1 J_PILOT="$PILOT"
rc=$?; I=$NEWDIR
log "j1 rc=$rc dir=${I:-none}${I:+: $(cat "$I/STOPPED.txt" 2>/dev/null | tr '\n' ' ' | cut -c1-300)}"
offsets_back after_j1
if [ -n "$I" ] && [ -d "$I" ]; then
  python3 analysis/j_report.py "$I" > "$L/j_report.md" 2>&1; log "j_report rc=$? -> $L/j_report.md"
fi
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (j1 rc=$rc)"
rmdir "$L/.running"
exit "$rc"
