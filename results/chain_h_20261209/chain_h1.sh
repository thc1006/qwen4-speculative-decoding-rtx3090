#!/usr/bin/env bash
# Phase H run: D_RUN=h1 with the pilot named -> h_report.py.
#   setsid -w bash chain_h1.sh <sha of the addendum commit> <pilot dir>
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_h1.sh <sha> <pilot dir>}
PILOT=${2:?usage: chain_h1.sh <sha> <pilot dir>}
L=$(dirname "$(readlink -f "$0")")/chain_h1_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT with pilot $PILOT; logs in $L"
same_tree || stop "not the expected clean checkout"
[ -d "$PILOT" ] || stop "no pilot directory $PILOT"
offsets_back start
run_step h1 "$L/h1.console" "$R/results/h1_*" D_RUN=h1 H_PILOT="$PILOT"
rc=$?; H=$NEWDIR
log "h1 rc=$rc dir=${H:-none}${H:+: $(cat "$H/STOPPED.txt" 2>/dev/null | tr '\n' ' ' | cut -c1-300)}"
offsets_back after_h1
if [ -n "$H" ] && [ -d "$H" ]; then
  python3 analysis/h_report.py "$H" > "$L/h_report.md" 2>&1; log "h_report rc=$? -> $L/h_report.md"
fi
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (h1 rc=$rc)"
rmdir "$L/.running"
exit "$rc"
