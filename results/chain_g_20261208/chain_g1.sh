#!/usr/bin/env bash
# Phase G run: D_RUN=g1 with the pilot named -> g_report.py -> g_more.py.
#   setsid -w bash chain_g1.sh <sha of the addendum commit> <pilot dir>
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_g1.sh <sha> <pilot dir>}
PILOT=${2:?usage: chain_g1.sh <sha> <pilot dir> [G_CTX]}
CTX=${3:-}
L=$(dirname "$(readlink -f "$0")")/chain_g1_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT with pilot $PILOT${CTX:+, G_CTX=$CTX}; logs in $L"
same_tree || stop "not the expected clean checkout"
[ -d "$PILOT" ] || stop "no pilot directory $PILOT"
offsets_back start
run_step g1 "$L/g1.console" "$R/results/g1_*" D_RUN=g1 G_PILOT="$PILOT" ${CTX:+G_CTX=$CTX}
rc=$?; G=$NEWDIR
log "g1 rc=$rc dir=${G:-none}${G:+: $(cat "$G/STOPPED.txt" 2>/dev/null | tr '\n' ' ' | cut -c1-300)}"
offsets_back after_g1
if [ -n "$G" ] && [ -d "$G" ]; then
  python3 analysis/g_report.py "$G" > "$L/g_report.md" 2>&1; log "g_report rc=$? -> $L/g_report.md"
  python3 analysis/g_more.py "$G" > "$L/g_more.md" 2>&1; log "g_more rc=$? -> $L/g_more.md"
fi
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (g1 rc=$rc)"
rmdir "$L/.running"
exit "$rc"
