# sourced by chain_spilot.sh and chain_s1_run.sh after chain_g_common.sh; not run on its own
unset K_PILOT N_PILOT P_PILOT
offsets_back() {   # the card as booted and the power limit at 420 W enforced; anything else is logged loudly
  if bash bench/gpu_state.sh --expect --limit 420 > "$L/gpu_state_$1.txt" 2>&1; then log "card as booted, enforced 420 W ($1)"
  else log "WARNING: gpu_state --expect --limit 420 fails ($1): $(tr '\n' ' ' < "$L/gpu_state_$1.txt" | cut -c1-300)"; fi
  log "power ($1): $(nvidia-smi --query-gpu=power.limit,enforced.power.limit --format=csv,noheader)"
}
memstate() { log "memory ($1): $(awk '/^(MemAvailable|Shmem):/{printf "%s %d MiB  ", $1, $2/1024}' /proc/meminfo)/tmp used $(df -m /tmp | awk 'NR==2{print $3}') MiB"; }
memok() { awk '/^MemAvailable:/{a=$2} /^Shmem:/{s=$2} END{exit !(a >= 24*1024*1024 && s < 2*1024*1024)}' /proc/meminfo; }
markers() { ls "$1" 2>/dev/null | grep -E 'NOT_RESTORED|RESTORED|STOPPED|NO_WARMUP|LOAD_STOPPED|LIMIT_CHANGED|RUN_COMPLETE' | while read -r m; do log "file in $(basename "$1"): $m"; done; }
# the daily apt jobs may not start while a chain runs; what was active is started again however the chain ends
TIMERS=
timers_off() {
  local t
  for t in apt-daily.timer apt-daily-upgrade.timer; do
    [ "$(systemctl is-active "$t")" = active ] && sudo -n systemctl stop "$t" && TIMERS="$TIMERS $t"
  done
  trap timers_on EXIT
  trap 'exit 130' INT TERM HUP
  log "apt timers stopped:${TIMERS:- none were active}; services now: $(systemctl is-active apt-daily.service apt-daily-upgrade.service | tr '\n' ' ')"
}
timers_on() {
  [ -n "$TIMERS" ] || return 0
  sudo -n systemctl start $TIMERS
  log "apt timers started again:$TIMERS -> $(systemctl is-active $TIMERS | tr '\n' ' ')"
}
