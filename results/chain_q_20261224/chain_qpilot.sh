#!/usr/bin/env bash
# Phase Q load pilot: D_PILOT=load-q1 -> bench/q_control.py.
#   setsid -w bash "$PWD/chain_qpilot.sh" <sha of main, pasted from git rev-parse>
# A background task of the session, as every phase before it: the shell that started it is then one
# of the driver's ancestors, which bench/quiet_host.py leaves out. Started as a systemd unit instead
# (2026-12-24 14:00), that shell stood beside the driver with a loop in its command line, and the
# chain refused to start the driver.
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_qpilot.sh <sha>}
L=$(dirname "$(readlink -f "$0")")/chain_qpilot_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
echo "log: $L/chain.log"
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
unset K_PILOT N_PILOT P_PILOT
# the card at 420 W enforced, as after Phase K
offsets_back() {
  if bash bench/gpu_state.sh --expect --limit 420 > "$L/gpu_state_$1.txt" 2>&1; then log "card as booted, enforced 420 W ($1)"
  else log "WARNING: gpu_state --expect --limit 420 fails ($1): $(tr '\n' ' ' < "$L/gpu_state_$1.txt" | cut -c1-300)"; fi
}
memstate() { log "memory ($1): $(awk '/^(MemAvailable|Shmem):/{printf "%s %d MiB  ", $1, $2/1024}' /proc/meminfo)/tmp used $(df -m /tmp | awk 'NR==2{print $3}') MiB"; }
memok() { awk '/^MemAvailable:/{a=$2} /^Shmem:/{s=$2} END{exit !(a >= 24*1024*1024 && s < 2*1024*1024)}' /proc/meminfo; }
cd "$R" || stop "no checkout"
log "chain start in $R at $EXPECT; logs in $L"
same_tree || stop "not the expected clean checkout"
offsets_back start
memstate start
memok || stop "host memory: MemAvailable below 24 GiB or Shmem above 2 GiB (tmpfs scratch?)"
run_step load-q1 "$L/qload.console" "$R/results/pilot/qload_*" D_PILOT=load-q1
rc=$?; P=$NEWDIR
log "pilot rc=$rc dir=${P:-none}"
offsets_back after_pilot
memstate after_pilot
log "NVRM lines in the pilot kernel log: $(grep -ciE 'xid|nvrm' "$P/kernel.log" 2>/dev/null)"
log "power after: $(nvidia-smi --query-gpu=power.limit,enforced.power.limit --format=csv,noheader)"
crc=1
if [ -n "$P" ]; then
  # a stopped pilot's records too: a text that differed there is read
  python3 bench/q_control.py "$P" > "$L/q_control.txt" 2>&1; crc=$?
  log "q_control rc=$crc: $(head -1 "$L/q_control.txt" | cut -c1-200)"
  grep '^- fails' "$L/q_control.txt" | head -20 | cut -c1-300 | while IFS= read -r l; do log "$l"; done
  grep -q '^- ' "$L/q_control.txt" || log "q_control printed no count line: $(tail -3 "$L/q_control.txt" | tr '\n' ' ' | cut -c1-600)"
fi
ls "$P" 2>/dev/null | grep -E 'NOT_RESTORED|RESTORED|STOPPED|LIMIT_CHANGED' | while read -r m; do log "marker: $m"; done
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (pilot rc=$rc, q_control rc=$crc)"
rmdir "$L/.running"
[ "$rc" = 0 ] && [ "$crc" = 0 ]
