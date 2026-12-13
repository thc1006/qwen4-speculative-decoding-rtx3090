# NVML's energy counter, field 186 and the 1 s power, on the loaded card

Written by `analysis/diag/nvml_energy_reads.py --loaded`. It sets the power limit and restores 420 W; it sets nothing else.

- card: NVIDIA GeForce RTX 3090; uuid GPU-f71a8f68-b0bb-670a-6982-a6a37475d18c; VBIOS 94.02.42.00.F4; driver 610.43.02; NVML 13.610.43.02
- power limit: default 420000 mW, minimum 100000 mW, maximum 450000 mW (NVML)
- started 2026-12-13T03:46:06+00:00; the clocks then: Unix 1797133566.436, monotonic 5159081.396 (the CSV files' times are monotonic)
- script at commit c7b21538aa28587dc1b31cbaca89ffa6ebebeee6
- clock state before the load (`bench/gpu_state.sh --expect`, which passed; the probe leaves it as it is): graphics_clock_offset=100; memory_transfer_rate_offset=800; fan_control_state=0; clocks_max_graphics_mhz=2220; clocks_max_memory_mhz=10151; power_limit_w=420.00
- load: version: 1.1.1-dev (build 12993, commit 5ad48a079); argv `~/dev/qwen4-builds/a274a3948-pr33778/llama.cpp/build/bin/llama-bench -m ~/dev/qwen4-speculative-decoding-rtx3090/models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -ngl 999 -fa on -ot per_layer_token_embd=CPU -lm none -lzm off -ctk q8_0 -ctv q8_0 -t 8 -p 0 -n 512 -r 100000 -o jsonl`, pinned to vCPUs 0-7; the probe on vCPU 11
- model file check: `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832  UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- the load decoded 21 s after it started (GPU utilization at least 50 % for 10 s in a row), then ran 60 s more before the first limit
- limits 420 W, 280 W, 220 W in that order, each set while the load ran, then 30 s before its first window; 2 rounds a limit of the windows 1 s, 10 s, 300 s, 1 s, 60 s, 1 s, 10 s, 60 s (no field 186 inside), 1 s, 60 s, 10 s, 1 s, the second round reversed; 5 s between windows
- read all through: field 186 every 0.1 s, nvmlDeviceGetPowerUsage every 0.25 s, the state every 1 s; the counter at each window's two ends only; each reading timed at the midpoint of the clock readings around its call
- counter: the counter's rise; field 186: the trapezoid integral over the window, its ends interpolated; 1 s power: the mean of the nvmlDeviceGetPowerUsage samples inside the window times its length. Ratios in percent. A window is kept when every state sample within 1 s of it read the target limit as enforced, no P8, the load alive, and the median utilization was at least 50 %

**The probe stopped early: the limit did not read back as 280 W.** The windows below are those that ran.

**Not restored: POWER_NOT_RESTORED.**

## Windows

| limit, W | round | window | nominal, s | field 186 inside | seconds | counter, J | field 186, J | 1 s power, J | 1 s samples | longest field gap, s | counter / field 186, % | counter / 1 s power, % | field 186 / 1 s power, % | W | C | SM MHz | power cap share | enforced, W | P-states | kept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 420 | 1 | 1 | 1 | yes | 1.002 | 355.403 | 355.654 | 358.152 | 4 | 0.100 | 99.93 | 99.23 | 99.30 | 354.8 | 73.0 | 2025 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 2 | 10 | yes | 10.003 | 3578.440 | 3586.086 | 3586.625 | 40 | 0.100 | 99.79 | 99.77 | 99.98 | 358.5 | 73.7 | 2025 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 3 | 300 | yes | 300.003 | 112341.381 | 112377.037 | 112355.918 | 1200 | 0.103 | 99.97 | 99.99 | 100.02 | 374.6 | 80.3 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 4 | 1 | yes | 1.002 | 371.715 | 377.695 | 374.821 | 4 | 0.100 | 98.42 | 99.17 | 100.77 | 376.8 | 80.5 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 5 | 60 | yes | 60.003 | 22486.415 | 22492.092 | 22498.667 | 240 | 0.100 | 99.97 | 99.95 | 99.97 | 374.9 | 80.4 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 6 | 1 | yes | 1.002 | 371.237 | 377.282 | 375.655 | 4 | 0.100 | 98.40 | 98.82 | 100.43 | 376.4 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 7 | 10 | yes | 10.002 | 3748.176 | 3754.389 | 3750.982 | 40 | 0.100 | 99.83 | 99.93 | 100.09 | 375.3 | 80.9 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 8 | 60 | no | 60.003 | 22515.789 | - | 22532.238 | 240 | - | - | 99.93 | - | 375.2 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 9 | 1 | yes | 1.002 | 372.688 | 378.015 | 376.676 | 4 | 0.100 | 98.59 | 98.94 | 100.36 | 377.1 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 10 | 60 | yes | 60.003 | 22543.657 | 22533.384 | 22524.206 | 240 | 0.100 | 100.05 | 100.09 | 100.04 | 375.5 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 11 | 10 | yes | 10.002 | 3747.337 | 3750.593 | 3754.070 | 40 | 0.100 | 99.91 | 99.82 | 99.91 | 375.0 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 1 | 12 | 1 | yes | 1.002 | 368.314 | 369.443 | 376.521 | 4 | 0.100 | 99.69 | 97.82 | 98.12 | 368.5 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 13 | 1 | yes | 1.002 | 373.604 | 377.639 | 374.991 | 4 | 0.100 | 98.93 | 99.63 | 100.71 | 376.7 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 14 | 10 | yes | 10.004 | 3747.527 | 3749.480 | 3755.063 | 40 | 0.100 | 99.95 | 99.80 | 99.85 | 374.8 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 15 | 60 | yes | 60.003 | 22509.537 | 22519.024 | 22524.406 | 240 | 0.100 | 99.96 | 99.93 | 99.98 | 375.3 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 16 | 1 | yes | 1.003 | 372.535 | 377.501 | 376.877 | 4 | 0.100 | 98.68 | 98.85 | 100.17 | 376.5 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 17 | 60 | no | 60.002 | 22498.060 | - | 22512.885 | 240 | - | - | 99.93 | - | 375.0 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 18 | 10 | yes | 10.002 | 3749.921 | 3754.183 | 3755.825 | 40 | 0.100 | 99.89 | 99.84 | 99.96 | 375.3 | 80.9 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 19 | 1 | yes | 1.002 | 369.070 | 366.309 | 375.985 | 4 | 0.100 | 100.75 | 98.16 | 97.43 | 365.4 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 20 | 60 | yes | 60.002 | 22520.340 | 22535.110 | 22534.884 | 240 | 0.100 | 99.93 | 99.94 | 100.00 | 375.6 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 21 | 1 | yes | 1.003 | 369.594 | 371.677 | 377.151 | 4 | 0.100 | 99.44 | 98.00 | 98.55 | 370.7 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 22 | 300 | yes | 300.004 | 112715.208 | 112743.860 | 112735.363 | 1200 | 0.100 | 99.97 | 99.98 | 100.01 | 375.8 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 23 | 10 | yes | 10.002 | 3750.199 | 3761.766 | 3756.602 | 40 | 0.100 | 99.69 | 99.83 | 100.14 | 376.1 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |
| 420 | 2 | 24 | 1 | yes | 1.002 | 372.481 | 377.193 | 376.273 | 4 | 0.100 | 98.75 | 98.99 | 100.24 | 376.3 | 81.0 | 2010 | 0.00 | 420 | P2 | yes |

## Summary

Over the kept windows: the median, lowest and highest of each ratio, and the largest distance of counter / field 186 from 100 %.

| limit, W | nominal, s | field 186 inside | kept | counter / field 186, % median | lowest | highest | largest distance from 100 | counter / 1 s power, % median | lowest | highest | field 186 / 1 s power, % median | mean W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 420 | 1 | yes | 10 | 98.84 | 98.40 | 100.75 | 1.60 | 98.89 | 97.82 | 99.63 | 100.21 | 371.9 |
| 420 | 10 | yes | 6 | 99.86 | 99.69 | 99.95 | 0.31 | 99.83 | 99.77 | 99.93 | 99.97 | 372.5 |
| 420 | 60 | yes | 4 | 99.97 | 99.93 | 100.05 | 0.07 | 99.94 | 99.93 | 100.09 | 99.99 | 375.3 |
| 420 | 60 | no | 2 | - | - | - | - | 99.93 | 99.93 | 99.93 | - | 375.1 |
| 420 | 300 | yes | 2 | 99.97 | 99.97 | 99.97 | 0.03 | 99.98 | 99.98 | 99.99 | 100.01 | 375.2 |
| all | 1 | yes | 10 | 98.84 | 98.40 | 100.75 | 1.60 | 98.89 | 97.82 | 99.63 | 100.21 | 371.9 |
| all | 10 | yes | 6 | 99.86 | 99.69 | 99.95 | 0.31 | 99.83 | 99.77 | 99.93 | 99.97 | 372.5 |
| all | 60 | yes | 4 | 99.97 | 99.93 | 100.05 | 0.07 | 99.94 | 99.93 | 100.09 | 99.99 | 375.3 |
| all | 60 | no | 2 | - | - | - | - | 99.93 | 99.93 | 99.93 | - | 375.1 |
| all | 300 | yes | 2 | 99.97 | 99.97 | 99.97 | 0.03 | 99.98 | 99.98 | 99.99 | 100.01 | 375.2 |

Windows set aside: 0 of 24.

## The limit, set and read back

    2026-12-13T04:07:12+00:00	set 280 W	try 1	rc 0	power.limit, enforced.power.limit (280.0, 420.0)	NVML enforced 420000 mW
    2026-12-13T04:07:12+00:00	set 280 W	try 2	rc 0	power.limit, enforced.power.limit (280.0, 420.0)	NVML enforced 420000 mW
    2026-12-13T04:07:12+00:00	set 280 W	try 3	rc 0	power.limit, enforced.power.limit (280.0, 420.0)	NVML enforced 420000 mW
    2026-12-13T04:07:13+00:00	set 420 W	try 1	rc 0	power.limit, enforced.power.limit (420.0, 280.0)	NVML enforced 280000 mW
    2026-12-13T04:07:13+00:00	set 420 W	try 2	rc 0	power.limit, enforced.power.limit (420.0, 280.0)	NVML enforced 280000 mW
    2026-12-13T04:07:13+00:00	set 420 W	try 3	rc 0	power.limit, enforced.power.limit (420.0, 280.0)	NVML enforced 280000 mW
    2026-12-13T04:07:13+00:00	bench/gpu_state.sh --expect	rc 0	
