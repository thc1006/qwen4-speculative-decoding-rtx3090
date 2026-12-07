# Prefill-only replay: crashes by prompt length and condition

Diagnostic, not a registered phase (docs/xid_replay.md). A failure is a scored prefill-only request whose server died or logged a CUDA error (crash), or did not answer and was stopped (hang). Intervals: exact 95 % (Clopper-Pearson).

## Runs

The highest graphics clock is the telemetry's, over the whole run: under a locked clock (lgc) it shows whether the lock held.

| run | condition | scored | failures | servers | ended | complete | highest graphics clock MHz |
|---|---|---|---|---|---|---|---|
| xid_replay_20261207_232125_blocking | arm=baseline ub=default CUDA_LAUNCH_BLOCKING | 4689 | 7 | 8 | budget of 900 s | yes | 2055 |

Prompt tokens of a row, by source: server log 4689. The batches are computed from them and the condition's -ub, as the server cuts them: at the user message's start (24), and 4 + ub and 4 tokens before the end.

## By the prompt's main chunk at the default -ub (prompt tokens - 28; 10-token buckets)

| main chunk at -ub 512 | arm=baseline ub=default CUDA_LAUNCH_BLOCKING |
|---|---|
| 170 | 0/670 = 0.000 [0.000, 0.005] |
| 180 | 1/670 = 0.001 [0.000, 0.008] |
| 200 | 1/670 = 0.001 [0.000, 0.008] |
| 210 | 1/670 = 0.001 [0.000, 0.008] |
| 220 | 4/1339 = 0.003 [0.001, 0.008] |
| 360 | 0/670 = 0.000 [0.000, 0.005] |

The same prompts in every column: a prompt's row does not move with -ub.

## By the largest batch the server cuts the prompt into at the condition's -ub

| largest batch | arm=baseline ub=default CUDA_LAUNCH_BLOCKING |
|---|---|
| 170 | 0/670 = 0.000 [0.000, 0.005] |
| 180 | 1/670 = 0.001 [0.000, 0.008] |
| 200 | 1/670 = 0.001 [0.000, 0.008] |
| 210 | 1/670 = 0.001 [0.000, 0.008] |
| 220 | 4/1339 = 0.003 [0.001, 0.008] |
| 360 | 0/670 = 0.000 [0.000, 0.005] |

## Inside and outside the main chunks of the six crashing prompts (165-220 at the default -ub)

| condition | inside | outside |
|---|---|---|
| arm=baseline ub=default CUDA_LAUNCH_BLOCKING | 7/4019 = 0.002 [0.001, 0.004] | 0/670 = 0.000 [0.000, 0.005] |

## The MT-Bench prompts

| prompt | tokens | batches (-ub: sizes) | arm=baseline ub=default CUDA_LAUNCH_BLOCKING |
|---|---|---|---|
| mt105_reasoning | 243 | 512: 24/215/4 | 4/670 = 0.006 [0.002, 0.015] |
| mt124_coding | 223 | 512: 24/195/4 | 1/670 = 0.001 [0.000, 0.008] |
| mt131_extraction | 209 | 512: 24/181/4 | 1/670 = 0.001 [0.000, 0.008] |
| mt132_extraction | 236 | 512: 24/208/4 | 1/670 = 0.001 [0.000, 0.008] |
| mt133_extraction | 392 | 512: 24/364/4 | 0/670 = 0.000 [0.000, 0.005] |
| mt134_extraction | 248 | 512: 24/220/4 | 0/669 = 0.000 [0.000, 0.005] |
| mt135_extraction | 193 | 512: 24/165/4 | 0/670 = 0.000 [0.000, 0.005] |

## Every failure

| run | seq | kind | condition | prompt | tokens | batch it failed in | outcome | s since ready | s to death | Xid (code, Info) | first error line |
|---|---|---|---|---|---|---|---|---|---|---|---|
| xid_replay_20261207_232125_blocking | 271 | prefill | arm=baseline ub=default CUDA_LAUNCH_BLOCKING | mt105_reasoning | 243 | [24, 239) = 215 | crash | 41.973 | 7.2 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_232125_blocking | 300 | prefill | arm=baseline ub=default CUDA_LAUNCH_BLOCKING | mt124_coding | 223 | [24, 219) = 195 | crash | 4.648 | 8.9 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_232125_blocking | 878 | prefill | arm=baseline ub=default CUDA_LAUNCH_BLOCKING | mt131_extraction | 209 | [24, 205) = 181 | crash | 89.91 | 9.6 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_232125_blocking | 1658 | prefill | arm=baseline ub=default CUDA_LAUNCH_BLOCKING | mt105_reasoning | 243 | [24, 239) = 215 | crash | 120.265 | 7.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_232125_blocking | 1783 | prefill | arm=baseline ub=default CUDA_LAUNCH_BLOCKING | mt105_reasoning | 243 | [24, 239) = 215 | crash | 19.375 | 8.5 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_232125_blocking | 1825 | prefill | arm=baseline ub=default CUDA_LAUNCH_BLOCKING | mt105_reasoning | 243 | [24, 239) = 215 | crash | 6.585 | 6.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_232125_blocking | 1918 | prefill | arm=baseline ub=default CUDA_LAUNCH_BLOCKING | mt132_extraction | 236 | [24, 232) = 208 | crash | 14.455 | 5.7 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |

7 of 7 crashes have an Xid line naming their server's pid.

## Servers that died between requests

None.

Servers started: 8; seconds to healthy: median 13.5, max 13.5.

## Telemetry around failures (1 s samples)

Seconds from the failed request's start: median power, median graphics clock, and the share of samples at 99 % utilisation or more.

| s | n | power W | clock MHz | util >= 99 % |
|---|---|---|---|---|
| -3 | 7 | 329 | 2010 | 0.00 |
| -2 | 7 | 328 | 2025 | 0.00 |
| -1 | 7 | 329 | 2025 | 0.00 |
| 0 | 7 | 324 | 2010 | 0.00 |
| 1 | 7 | 323 | 2025 | 0.43 |
| 2 | 7 | 177 | 2025 | 1.00 |
| 3 | 7 | 158 | 2025 | 1.00 |
| 4 | 7 | 158 | 2025 | 1.00 |
| 5 | 7 | 157 | 2025 | 1.00 |
| 6 | 7 | 157 | 2025 | 0.86 |
| 7 | 7 | 153 | 2040 | 0.57 |
| 8 | 7 | 153 | 2040 | 0.29 |
| 9 | 7 | 149 | 2025 | 0.29 |
| 10 | 7 | 143 | 2025 | 0.00 |
| 11 | 7 | 136 | 1860 | 0.14 |
| 12 | 7 | 128 | 1860 | 0.00 |

The hang's signature, per failure: seconds from start + 1 to death - 1 at 99 % utilisation or more and under 200 W, of the seconds in that span: xid_replay_20261207_232125_blocking seq 271: 4/6, xid_replay_20261207_232125_blocking seq 300: 5/7, xid_replay_20261207_232125_blocking seq 878: 6/8, xid_replay_20261207_232125_blocking seq 1658: 5/6, xid_replay_20261207_232125_blocking seq 1783: 6/7, xid_replay_20261207_232125_blocking seq 1825: 4/5, xid_replay_20261207_232125_blocking seq 1918: 3/4.

Main chunks 165-220: failures by the graphics clock of the last sample before the request (the hypothesis of the research notes: a higher boost bin, more crashes), per condition. A condition changes both the clock and the rate, so the columns are never pooled.

| clock before | arm=baseline ub=default CUDA_LAUNCH_BLOCKING |
|---|---|
| <=1995 | 1/1726 = 0.001 [0.000, 0.003] |
| 2010 | 3/1516 = 0.002 [0.000, 0.006] |
| 2025 | 1/503 = 0.002 [0.000, 0.011] |
| >=2040 | 2/274 = 0.007 [0.001, 0.026] |

0 of 4019 requests had no sample within 1.5 s before them.

