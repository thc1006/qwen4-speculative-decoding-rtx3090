#!/usr/bin/env bash
# Phase Q run: D_RUN=q1. The driver takes the newest results/pilot/qload_*; the pilot named here
# must be that one. No report here: the activity rule's reading comes first.
#   setsid -w bash "$PWD/chain_q1_run.sh" <sha of the run's commit, pasted from git rev-parse> <pilot dir>
# A background task of the session, as every phase before it: the shell that started it is then one
# of the driver's ancestors, which bench/quiet_host.py leaves out. Started as a systemd unit instead
# (2026-12-24 14:00), that shell stood beside the driver with a loop in its command line, and the
# chain refused to start the driver.
# The section's pilot and rerun rules, which the driver does not read: an earlier failed pilot is
# named in Q_FAILED_PILOTS_READ (their names, space-separated, as the log lists them), one that
# differed between two requests KN1 would take also needs Q_PILOT_FAULT (the harness, build or
# file fault it failed on), and an earlier q1 run is named in Q_RERUN_OF after its cause is read.
# Not edited while it runs; never commits or writes a tracked file.
EXPECT=${1:?usage: chain_q1_run.sh <sha> <pilot dir>}
PILOT=${2:?usage: chain_q1_run.sh <sha> <pilot dir>}
L=$(dirname "$(readlink -f "$0")")/chain_q1_$(date +%Y%m%d_%H%M%S)
mkdir -p "$L" || exit 1
mkdir "$L/.running" || exit 1
echo "log: $L/chain.log"
source "$(dirname "$(readlink -f "$0")")/chain_g_common.sh"
unset K_PILOT N_PILOT P_PILOT
offsets_back() {
  if bash bench/gpu_state.sh --expect --limit 420 > "$L/gpu_state_$1.txt" 2>&1; then log "card as booted, enforced 420 W ($1)"
  else log "WARNING: gpu_state --expect --limit 420 fails ($1): $(tr '\n' ' ' < "$L/gpu_state_$1.txt" | cut -c1-300)"; fi
  log "power ($1): $(nvidia-smi --query-gpu=power.limit,enforced.power.limit --format=csv,noheader)"
}
memstate() { log "memory ($1): $(awk '/^(MemAvailable|Shmem):/{printf "%s %d MiB  ", $1, $2/1024}' /proc/meminfo)/tmp used $(df -m /tmp | awk 'NR==2{print $3}') MiB"; }
memok() { awk '/^MemAvailable:/{a=$2} /^Shmem:/{s=$2} END{exit !(a >= 24*1024*1024 && s < 2*1024*1024)}' /proc/meminfo; }
markers() { ls "$1" 2>/dev/null | grep -E 'NOT_RESTORED|RESTORED|STOPPED|NO_WARMUP|LOAD_STOPPED|RUN_COMPLETE' | while read -r m; do log "file in $(basename "$1"): $m"; done; }
cd "$R" || stop "no checkout"
PILOT=$(readlink -f "$PILOT")
log "chain start in $R at $EXPECT with pilot $PILOT; logs in $L"
same_tree || stop "not the expected clean checkout"
[ "$(ls -d "$R"/results/pilot/qload_* 2>/dev/null | sort | tail -1)" = "$PILOT" ] || stop "the newest qload is not $PILOT"
failed=; kn1_text=
for d in "$R"/results/pilot/qload_*; do
  [ -d "$d" ] && [ "$d" != "$PILOT" ] || continue
  v=$(python3 -I -c 'import json,sys; v=json.load(open(sys.argv[1])); print(v["verdict"]); print("; ".join(v["reasons"]))' \
        "$d/q_control.json" 2>/dev/null) || v="none
no q_control.json"
  [ "$(echo "$v" | head -1)" = pass ] && continue
  failed="$failed${failed:+ }$(basename "$d")"
  log "earlier pilot not passed, $(basename "$d"): $(echo "$v" | tail -n +2 | cut -c1-600)"
  echo "$v" | grep -q "each from a request KN1's rule would take" && kn1_text="$kn1_text $(basename "$d")"
done
[ -z "$failed" ] || [ "${Q_FAILED_PILOTS_READ:-}" = "$failed" ] \
  || stop "earlier pilots not passed: $failed; read them and the section, then set Q_FAILED_PILOTS_READ to that list"
[ "$(echo $failed | wc -w)" -lt 2 ] || [ -n "${Q_PILOT_FAULT:-}" ] \
  || stop "two or more pilots not passed: the phase does not run unless all but one failed on a harness, build or file fault (name them in Q_PILOT_FAULT)"
[ -z "$kn1_text" ] || [ -n "${Q_PILOT_FAULT:-}" ] \
  || stop "a text differed between two requests KN1 would take in$kn1_text: the phase does not run unless that pilot failed on a harness, build or file fault (name it in Q_PILOT_FAULT)"
# a stopped run is moved to ~/qwen4-runs-aside/ before its rerun (an untracked results/q1_* fails the
# preflight's suite), so both places are read
prior=$(ls -d "$R"/results/q1_* "$HOME"/qwen4-runs-aside/q1_* 2>/dev/null | sort)
if [ -n "$prior" ]; then
  [ "$(echo "$prior" | wc -l)" = 1 ] || stop "two or more q1 runs: the section allows one rerun in all"
  [ "${Q_RERUN_OF:-}" = "$prior" ] \
    || stop "a q1 run exists, $prior: read its cause and the section's rerun rules, then set Q_RERUN_OF to it"
  log "rerun of $prior"
fi
[ -n "$failed" ] && log "earlier failed pilots acknowledged: $failed${Q_PILOT_FAULT:+; fault: $Q_PILOT_FAULT}"
offsets_back start
memstate start
memok || stop "host memory: MemAvailable below 24 GiB or Shmem above 2 GiB (tmpfs scratch?)"
run_step q1 "$L/q1.console" "$R/results/q1_*" D_RUN=q1
rc=$?; I=$NEWDIR
log "q1 rc=$rc dir=${I:-none}${I:+: $(cat "$I/STOPPED.txt" 2>/dev/null | tr '\n' ' ' | cut -c1-300)}"
markers "$I"
offsets_back after_q1
memstate after_q1
log "Xid/NVRM lines in the run's kernel log: $(grep -ciE 'xid|nvrm' "$I/kernel.log" 2>/dev/null)"
log "tracked files modified at the end: $(git status --porcelain --untracked-files=no | wc -l)"
log "done (q1 rc=$rc)"
rmdir "$L/.running"
exit "$rc"
