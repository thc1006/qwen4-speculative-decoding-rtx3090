#!/usr/bin/env bash
# The card's clock state, read only, for a run's env.txt and its preflight.
#
#   bash bench/gpu_state.sh            key=value lines
#   bash bench/gpu_state.sh --expect   the same, and exit 1 unless the state is
#                                      the one every phase so far ran in
#
# This host applies clock offsets at boot (gpu-overclock.service, through a
# headless Xorg on :0; PREREGISTRATION.md, "Erratum: the card ran with clock
# offsets in every phase"). The offsets are read through that Xorg with
# nvidia-settings; nothing here sets anything.
set -u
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
if [ "${1:-}" = --expect ]; then
  [ "$core" = 100 ] && [ "$mem" = 800 ] && [ "$fan" = 0 ] && [ "$gmax" = 2220 ] \
    && [ "$mmax" = 10151 ] && [ "${pl%.*}" = 420 ] || exit 1
fi
