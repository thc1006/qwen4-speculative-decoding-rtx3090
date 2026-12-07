#!/usr/bin/env bash
# The card's clock state, read only, for a run's env.txt and its preflight.
#
#   bash bench/gpu_state.sh            key=value lines
#   bash bench/gpu_state.sh --expect   the same, and exit 1 unless the state is
#                                      the one every phase so far ran in
#   bash bench/gpu_state.sh --expect-zeroed GMAX,MMAX
#                                      the same, and exit 1 unless both offsets
#                                      are 0 and the maximum clocks are GMAX and
#                                      MMAX, as bench/run_replay.sh --zero-offsets
#                                      recorded them right after zeroing them
# With --expect or --expect-zeroed, each value that is not the expected one is
# named on stderr, as `not as expected: power_limit_w=450 (want 420)`.
#
# This host applies clock offsets at boot (gpu-overclock.service, through a
# headless Xorg on :0; PREREGISTRATION.md, "Erratum: the card ran with clock
# offsets in every phase"). The offsets are read through that Xorg with
# nvidia-settings; nothing here sets anything.
set -u
want_gmax= want_mmax=
case "${1:-}" in
  ''|--expect) ;;
  --expect-zeroed)
    [[ ${2:-} =~ ^([0-9]{3,5}),([0-9]{3,5})$ ]] \
      || { echo "--expect-zeroed needs GMAX,MMAX in MHz, not '${2:-}'" >&2; exit 2; }
    want_gmax=${BASH_REMATCH[1]} want_mmax=${BASH_REMATCH[2]} ;;
  *) echo "unknown option $1" >&2; exit 2 ;;
esac
q() { sudo -n env DISPLAY=:0 nvidia-settings -t -q "$1" 2>/dev/null | head -1; }
core=$(q '[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels')
mem=$(q '[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels')
fan=$(q '[gpu:0]/GPUFanControlState')
read -r gmax mmax pl < <(nvidia-smi --query-gpu=clocks.max.graphics,clocks.max.memory,power.limit \
  --format=csv,noheader,nounits | head -1 | tr -d ',')
echo "graphics_clock_offset=${core:-unreadable}"
echo "memory_transfer_rate_offset=${mem:-unreadable}"
echo "fan_control_state=${fan:-unreadable}"
echo "clocks_max_graphics_mhz=$gmax"
echo "clocks_max_memory_mhz=$mmax"
echo "power_limit_w=$pl"
# each value that is not the expected one is named, on stderr, then exit 1
miss=
want() { [ "$2" = "$3" ] || miss="$miss${miss:+; }$1=${2:-unreadable} (want $3)"; }
if [ "${1:-}" = --expect ]; then
  want graphics_clock_offset "$core" 100; want memory_transfer_rate_offset "$mem" 800
  want fan_control_state "$fan" 0; want clocks_max_graphics_mhz "$gmax" 2220
  want clocks_max_memory_mhz "$mmax" 10151; want power_limit_w "${pl%.*}" 420
elif [ "${1:-}" = --expect-zeroed ]; then
  want graphics_clock_offset "$core" 0; want memory_transfer_rate_offset "$mem" 0
  want fan_control_state "$fan" 0; want clocks_max_graphics_mhz "$gmax" "$want_gmax"
  want clocks_max_memory_mhz "$mmax" "$want_mmax"; want power_limit_w "${pl%.*}" 420
fi
[ -z "$miss" ] || { echo "not as expected: $miss" >&2; exit 1; }
