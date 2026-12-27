#!/usr/bin/env bash
# Phase R load pilot: D_PILOT=load-r1 -> bench/r_control.py.
#   setsid -w bash "$PWD/chain_rpilot.sh" <sha of the commit to pilot, pasted from git rev-parse>
# A background task of the session, as every phase before it: the shell that started it is then one
# of the driver's ancestors, which bench/quiet_host.py leaves out. Never a systemd unit.
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_rpilot.sh <sha>}
L=$(dirname "$(readlink -f "$0")")/chain_rpilot_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
echo "log: $L/chain.log"
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
source "$(dirname "$(readlink -f "$0")")/chain_r_common.sh"
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT; logs in $L"
same_tree || stop "not the expected clean checkout"
timers_off
offsets_back start
memstate start
memok || stop "host memory: MemAvailable below 24 GiB or Shmem above 2 GiB (tmpfs scratch?)"
run_step load-r1 "$L/rload.console" "$R/results/pilot/rload_*" D_PILOT=load-r1
rc=$?; P=$NEWDIR
log "pilot rc=$rc dir=${P:-none}"
offsets_back after_pilot
memstate after_pilot
log "NVRM lines in the pilot kernel log: $(grep -ciE 'xid|nvrm' "$P/kernel.log" 2>/dev/null)"
crc=1
if [ -n "$P" ]; then
  # a stopped pilot's records too
  python3 bench/r_control.py "$P" > "$L/r_control.txt" 2>&1; crc=$?
  log "r_control rc=$crc: $(head -1 "$L/r_control.txt" | cut -c1-200)"
  grep -E '^(- fails|next:)' "$L/r_control.txt" | head -20 | cut -c1-300 | while IFS= read -r l; do log "$l"; done
  grep -q '^- ' "$L/r_control.txt" || log "r_control printed no count line: $(tail -3 "$L/r_control.txt" | tr '\n' ' ' | cut -c1-600)"
fi
markers "$P"
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (pilot rc=$rc, r_control rc=$crc)"
rmdir "$L/.running"
[ "$rc" = 0 ] && [ "$crc" = 0 ]
