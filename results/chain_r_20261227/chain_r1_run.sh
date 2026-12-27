#!/usr/bin/env bash
# Phase R run: D_RUN=r1. The driver takes the newest results/pilot/rload_* and asks bench/r_control.py
# whether it lets this commit run. No report here: the activity rule's reading comes first.
#   setsid -w bash "$PWD/chain_r1_run.sh" <sha of the run's commit, pasted from git rev-parse> <pilot dir>
# A background task of the session. Not edited while it runs; never commits or writes a tracked file.
# A stopped run is committed with its cause and run once more after a dated note, as the
# registration says; R_RERUN_OF then names it.
EXPECT=${1:?usage: chain_r1_run.sh <sha> <pilot dir>}
PILOT=${2:?usage: chain_r1_run.sh <sha> <pilot dir>}
L=$(dirname "$(readlink -f "$0")")/chain_r1_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
echo "log: $L/chain.log"
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
source "$(dirname "$(readlink -f "$0")")/chain_r_common.sh"
cd "$R" || stop "no checkout"
PILOT=$(readlink -f "$PILOT")
log "chain start in $R at $EXPECT with pilot $PILOT; logs in $L"
same_tree || stop "not the expected clean checkout"
[ "$(ls -d "$R"/results/pilot/rload_* 2>/dev/null | sort | tail -1)" = "$PILOT" ] || stop "the newest rload is not $PILOT"
prior=$(ls -d "$R"/results/r1_* "$HOME"/qwen4-runs-aside/r1_* 2>/dev/null | sort)
[ -z "$prior" ] || [ "${R_RERUN_OF:-}" = "$prior" ] \
  || stop "an r1 run exists, $(echo $prior): read its cause and the section's rerun rules, then set R_RERUN_OF to it"
# the driver asks this only after its preflight, about an hour in; asked here, a refusal costs nothing
python3 bench/r_control.py --require "$PILOT" --commit "$EXPECT" > "$L/r_require.txt" 2>&1 \
  || stop "r_control --require refuses: $(tail -1 "$L/r_require.txt" | cut -c1-300)"
log "r_control --require: $(tail -1 "$L/r_require.txt" | cut -c1-300)"
timers_off
offsets_back start
memstate start
memok || stop "host memory: MemAvailable below 24 GiB or Shmem above 2 GiB (tmpfs scratch?)"
run_step r1 "$L/r1.console" "$R/results/r1_*" D_RUN=r1
rc=$?; I=$NEWDIR
log "r1 rc=$rc dir=${I:-none}${I:+: $(cat "$I/STOPPED.txt" 2>/dev/null | tr '\n' ' ' | cut -c1-300)}"
markers "$I"
offsets_back after_r1
memstate after_r1
log "Xid/NVRM lines in the run's kernel log: $(grep -ciE 'xid|nvrm' "$I/kernel.log" 2>/dev/null)"
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (r1 rc=$rc)"
rmdir "$L/.running"
exit "$rc"
