# Prefill-only replay: crashes by prompt length and condition

Diagnostic, not a registered phase (docs/xid_replay.md). A failure is a scored prefill-only request whose server died or logged a CUDA error (crash), or did not answer and was stopped (hang). Intervals: exact 95 % (Clopper-Pearson).

## Runs

The highest graphics clock is the telemetry's, over the whole run: under a locked clock (lgc) it shows whether the lock held. Offsets: graphics / memory transfer rate, MHz; a zeroed run shows the maximum clocks nvidia-smi reported once they were 0.

| run | condition | offsets | scored | failures | servers | ended | complete | highest graphics clock MHz |
|---|---|---|---|---|---|---|---|---|
| xid_replay_20261208_010712_offA1 | arm=baseline ub=default offsets=booted | +100/+800 (as booted) | 381 | 22 | 23 | budget of 600 s | yes | 2070 |
| xid_replay_20261208_012047_offB1 | arm=baseline ub=default offsets=zero | 0/0 (max clocks 2130/9751) | 4540 | 0 | 1 | budget of 600 s | yes | 1965 |
| xid_replay_20261208_013453_offA2 | arm=baseline ub=default offsets=booted | +100/+800 (as booted) | 440 | 22 | 23 | budget of 600 s | yes | 2070 |
| xid_replay_20261208_014834_offB2 | arm=baseline ub=default offsets=zero | 0/0 (max clocks 2130/9751) | 4607 | 0 | 1 | budget of 600 s | yes | 1980 |

Prompt tokens of a row, by source: server log 9968. The batches are computed from them and the condition's -ub, as the server cuts them: at the user message's start (24), and 4 + ub and 4 tokens before the end.

## By the prompt's main chunk at the default -ub (prompt tokens - 28; 10-token buckets)

| main chunk at -ub 512 | arm=baseline ub=default offsets=booted | arm=baseline ub=default offsets=zero |
|---|---|---|
| 150 | 3/31 = 0.097 [0.020, 0.258] | 0/339 = 0.000 [0.000, 0.011] |
| 160 | 0/30 = 0.000 [0.000, 0.116] | 0/339 = 0.000 [0.000, 0.011] |
| 170 | 1/62 = 0.016 [0.000, 0.087] | 0/678 = 0.000 [0.000, 0.005] |
| 180 | 1/60 = 0.017 [0.000, 0.089] | 0/679 = 0.000 [0.000, 0.005] |
| 190 | 1/30 = 0.033 [0.001, 0.172] | 0/339 = 0.000 [0.000, 0.011] |
| 200 | 6/62 = 0.097 [0.036, 0.199] | 0/676 = 0.000 [0.000, 0.005] |
| 210 | 12/60 = 0.200 [0.108, 0.323] | 0/679 = 0.000 [0.000, 0.005] |
| 220 | 7/92 = 0.076 [0.031, 0.151] | 0/1014 = 0.000 [0.000, 0.004] |
| 230 | 3/31 = 0.097 [0.020, 0.258] | 0/339 = 0.000 [0.000, 0.011] |
| 240 | 3/31 = 0.097 [0.020, 0.258] | 0/338 = 0.000 [0.000, 0.011] |
| 250 | 3/30 = 0.100 [0.021, 0.265] | 0/339 = 0.000 [0.000, 0.011] |
| 260 | 0/31 = 0.000 [0.000, 0.112] | 0/339 = 0.000 [0.000, 0.011] |
| 270 | 0/30 = 0.000 [0.000, 0.116] | 0/340 = 0.000 [0.000, 0.011] |
| 280 | 1/30 = 0.033 [0.001, 0.172] | 0/339 = 0.000 [0.000, 0.011] |
| 290 | 1/30 = 0.033 [0.001, 0.172] | 0/339 = 0.000 [0.000, 0.011] |
| 300 | 1/31 = 0.032 [0.001, 0.167] | 0/338 = 0.000 [0.000, 0.011] |
| 310 | 0/30 = 0.000 [0.000, 0.116] | 0/339 = 0.000 [0.000, 0.011] |
| 320 | 0/30 = 0.000 [0.000, 0.116] | 0/338 = 0.000 [0.000, 0.011] |
| 330 | 0/30 = 0.000 [0.000, 0.116] | 0/339 = 0.000 [0.000, 0.011] |
| 340 | 0/30 = 0.000 [0.000, 0.116] | 0/338 = 0.000 [0.000, 0.011] |
| 360 | 1/30 = 0.033 [0.001, 0.172] | 0/339 = 0.000 [0.000, 0.011] |

The same prompts in every column: a prompt's row does not move with -ub.

## By the largest batch the server cuts the prompt into at the condition's -ub

| largest batch | arm=baseline ub=default offsets=booted | arm=baseline ub=default offsets=zero |
|---|---|---|
| 150 | 3/31 = 0.097 [0.020, 0.258] | 0/339 = 0.000 [0.000, 0.011] |
| 160 | 0/30 = 0.000 [0.000, 0.116] | 0/339 = 0.000 [0.000, 0.011] |
| 170 | 1/62 = 0.016 [0.000, 0.087] | 0/678 = 0.000 [0.000, 0.005] |
| 180 | 1/60 = 0.017 [0.000, 0.089] | 0/679 = 0.000 [0.000, 0.005] |
| 190 | 1/30 = 0.033 [0.001, 0.172] | 0/339 = 0.000 [0.000, 0.011] |
| 200 | 6/62 = 0.097 [0.036, 0.199] | 0/676 = 0.000 [0.000, 0.005] |
| 210 | 12/60 = 0.200 [0.108, 0.323] | 0/679 = 0.000 [0.000, 0.005] |
| 220 | 7/92 = 0.076 [0.031, 0.151] | 0/1014 = 0.000 [0.000, 0.004] |
| 230 | 3/31 = 0.097 [0.020, 0.258] | 0/339 = 0.000 [0.000, 0.011] |
| 240 | 3/31 = 0.097 [0.020, 0.258] | 0/338 = 0.000 [0.000, 0.011] |
| 250 | 3/30 = 0.100 [0.021, 0.265] | 0/339 = 0.000 [0.000, 0.011] |
| 260 | 0/31 = 0.000 [0.000, 0.112] | 0/339 = 0.000 [0.000, 0.011] |
| 270 | 0/30 = 0.000 [0.000, 0.116] | 0/340 = 0.000 [0.000, 0.011] |
| 280 | 1/30 = 0.033 [0.001, 0.172] | 0/339 = 0.000 [0.000, 0.011] |
| 290 | 1/30 = 0.033 [0.001, 0.172] | 0/339 = 0.000 [0.000, 0.011] |
| 300 | 1/31 = 0.032 [0.001, 0.167] | 0/338 = 0.000 [0.000, 0.011] |
| 310 | 0/30 = 0.000 [0.000, 0.116] | 0/339 = 0.000 [0.000, 0.011] |
| 320 | 0/30 = 0.000 [0.000, 0.116] | 0/338 = 0.000 [0.000, 0.011] |
| 330 | 0/30 = 0.000 [0.000, 0.116] | 0/339 = 0.000 [0.000, 0.011] |
| 340 | 0/30 = 0.000 [0.000, 0.116] | 0/338 = 0.000 [0.000, 0.011] |
| 360 | 1/30 = 0.033 [0.001, 0.172] | 0/339 = 0.000 [0.000, 0.011] |

## Inside and outside the main chunks of the six crashing prompts (165-220 at the default -ub)

| condition | inside | outside |
|---|---|---|
| arm=baseline ub=default offsets=booted | 28/366 = 0.077 [0.051, 0.109] | 16/455 = 0.035 [0.020, 0.056] |
| arm=baseline ub=default offsets=zero | 0/4065 = 0.000 [0.000, 0.001] | 0/5082 = 0.000 [0.000, 0.001] |

## The MT-Bench prompts

| prompt | tokens | batches (-ub: sizes) | arm=baseline ub=default offsets=booted | arm=baseline ub=default offsets=zero |
|---|---|---|---|---|
| mt105_reasoning | 243 | 512: 24/215/4 | 4/30 = 0.133 [0.038, 0.307] | 0/338 = 0.000 [0.000, 0.011] |
| mt124_coding | 223 | 512: 24/195/4 | 2/31 = 0.065 [0.008, 0.214] | 0/338 = 0.000 [0.000, 0.011] |
| mt131_extraction | 209 | 512: 24/181/4 | 0/30 = 0.000 [0.000, 0.116] | 0/339 = 0.000 [0.000, 0.011] |
| mt132_extraction | 236 | 512: 24/208/4 | 4/30 = 0.133 [0.038, 0.307] | 0/340 = 0.000 [0.000, 0.011] |
| mt133_extraction | 392 | 512: 24/364/4 | 1/30 = 0.033 [0.001, 0.172] | 0/339 = 0.000 [0.000, 0.011] |
| mt134_extraction | 248 | 512: 24/220/4 | 2/31 = 0.065 [0.008, 0.214] | 0/338 = 0.000 [0.000, 0.011] |
| mt135_extraction | 193 | 512: 24/165/4 | 0/30 = 0.000 [0.000, 0.116] | 0/338 = 0.000 [0.000, 0.011] |

## Every failure

| run | seq | kind | condition | prompt | tokens | batch it failed in | outcome | s since ready | s to death | Xid (code, Info) | first error line |
|---|---|---|---|---|---|---|---|---|---|---|---|
| xid_replay_20261208_010712_offA1 | 21 | prefill | arm=baseline ub=default offsets=booted | syn_m200 | 228 | [24, 224) = 200 | crash | 2.995 | 6.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 34 | prefill | arm=baseline ub=default offsets=booted | syn_m300 | 328 | [324, 328) = 4 | crash | 1.556 | 11.9 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 86 | prefill | arm=baseline ub=default offsets=booted | syn_m150 | 178 | [24, 174) = 150 | crash | 6.443 | 7.1 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 96 | prefill | arm=baseline ub=default offsets=booted | mt134_extraction | 248 | [24, 244) = 220 | crash | 1.285 | 11.7 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 104 | prefill | arm=baseline ub=default offsets=booted | syn_m190 | 218 | [24, 214) = 190 | crash | 0.991 | 5.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 107 | prefill | arm=baseline ub=default offsets=booted | mt105_reasoning | 243 | [239, 243) = 4 | crash | 0.397 | 5.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 117 | prefill | arm=baseline ub=default offsets=booted | syn_m240 | 268 | [264, 268) = 4 | crash | 1.246 | 11.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 163 | prefill | arm=baseline ub=default offsets=booted | syn_m250 | 278 | [274, 278) = 4 | crash | 5.654 | 7.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 170 | prefill | arm=baseline ub=default offsets=booted | mt134_extraction | 248 | [244, 248) = 4 | crash | 0.861 | 12.1 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 180 | prefill | arm=baseline ub=default offsets=booted | mt132_extraction | 236 | [24, 232) = 208 | crash | 1.261 | 11.7 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 184 | prefill | arm=baseline ub=default offsets=booted | syn_m150 | 178 | [24, 174) = 150 | crash | 0.533 | 5.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 192 | prefill | arm=baseline ub=default offsets=booted | syn_m230 | 258 | [24, 254) = 230 | crash | 1.0 | 12.0 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 198 | prefill | arm=baseline ub=default offsets=booted | syn_m210 | 238 | [234, 238) = 4 | crash | 0.761 | 12.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 234 | prefill | arm=baseline ub=default offsets=booted | mt132_extraction | 236 | [24, 232) = 208 | crash | 4.432 | 8.5 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 247 | prefill | arm=baseline ub=default offsets=booted | syn_m180 | 208 | [204, 208) = 4 | crash | 1.612 | 11.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 257 | prefill | arm=baseline ub=default offsets=booted | mt124_coding | 223 | [24, 219) = 195 | crash | 1.284 | 12.2 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 281 | prefill | arm=baseline ub=default offsets=booted | syn_m220 | 248 | [244, 248) = 4 | crash | 2.938 | 10.6 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 285 | prefill | arm=baseline ub=default offsets=booted | syn_m210 | 238 | [234, 238) = 4 | crash | 0.533 | 5.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 329 | prefill | arm=baseline ub=default offsets=booted | mt133_extraction | 392 | [388, 392) = 4 | crash | 5.382 | 8.1 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 334 | prefill | arm=baseline ub=default offsets=booted | syn_m210 | 238 | [24, 234) = 210 | crash | 0.631 | 5.7 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 358 | prefill | arm=baseline ub=default offsets=booted | mt132_extraction | 236 | [24, 232) = 208 | crash | 2.937 | 10.1 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_010712_offA1 | 362 | prefill | arm=baseline ub=default offsets=booted | mt105_reasoning | 243 | [239, 243) = 4 | crash | 0.505 | 5.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 11 | prefill | arm=baseline ub=default offsets=booted | syn_m150 | 178 | [24, 174) = 150 | crash | 1.585 | 9.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 17 | prefill | arm=baseline ub=default offsets=booted | syn_m230 | 258 | [24, 254) = 230 | crash | 0.765 | 5.6 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 62 | prefill | arm=baseline ub=default offsets=booted | syn_m250 | 278 | [274, 278) = 4 | crash | 5.472 | 7.5 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 76 | prefill | arm=baseline ub=default offsets=booted | mt105_reasoning | 243 | [24, 239) = 215 | crash | 1.738 | 11.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 95 | prefill | arm=baseline ub=default offsets=booted | syn_m250 | 278 | [274, 278) = 4 | crash | 2.376 | 10.6 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 112 | prefill | arm=baseline ub=default offsets=booted | syn_m210 | 238 | [24, 234) = 210 | crash | 2.15 | 11.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 115 | prefill | arm=baseline ub=default offsets=booted | mt132_extraction | 236 | [232, 236) = 4 | crash | 0.41 | 5.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 153 | prefill | arm=baseline ub=default offsets=booted | syn_m210 | 238 | [234, 238) = 4 | crash | 4.648 | 8.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 164 | prefill | arm=baseline ub=default offsets=booted | syn_m210 | 238 | [24, 234) = 210 | crash | 1.434 | 11.6 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 172 | prefill | arm=baseline ub=default offsets=booted | syn_m200 | 228 | [224, 228) = 4 | crash | 1.016 | 11.9 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 175 | prefill | arm=baseline ub=default offsets=booted | mt105_reasoning | 243 | [24, 239) = 215 | crash | 0.415 | 5.9 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 198 | prefill | arm=baseline ub=default offsets=booted | syn_m210 | 238 | [24, 234) = 210 | crash | 2.889 | 10.2 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 233 | prefill | arm=baseline ub=default offsets=booted | syn_m290 | 318 | [314, 318) = 4 | crash | 4.362 | 9.1 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 301 | prefill | arm=baseline ub=default offsets=booted | mt124_coding | 223 | [219, 223) = 4 | crash | 8.382 | 11.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 331 | prefill | arm=baseline ub=default offsets=booted | syn_m200 | 228 | [24, 224) = 200 | crash | 3.755 | 9.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 334 | prefill | arm=baseline ub=default offsets=booted | syn_m210 | 238 | [234, 238) = 4 | crash | 0.414 | 5.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 342 | prefill | arm=baseline ub=default offsets=booted | syn_m240 | 268 | [24, 264) = 240 | crash | 1.01 | 12.0 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 377 | prefill | arm=baseline ub=default offsets=booted | syn_m200 | 228 | [224, 228) = 4 | crash | 4.257 | 9.2 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 397 | prefill | arm=baseline ub=default offsets=booted | syn_m280 | 308 | [304, 308) = 4 | crash | 2.475 | 11.0 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 431 | prefill | arm=baseline ub=default offsets=booted | syn_m240 | 268 | [264, 268) = 4 | crash | 4.133 | 9.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 435 | prefill | arm=baseline ub=default offsets=booted | syn_m230 | 258 | [24, 254) = 230 | crash | 0.515 | 5.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261208_013453_offA2 | 440 | prefill | arm=baseline ub=default offsets=booted | syn_m170 | 198 | [194, 198) = 4 | crash | 0.623 | 5.2 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |

44 of 44 crashes have an Xid line naming their server's pid.

## Servers that died between requests

None.

Servers started: 48; seconds to healthy: median 13.3, max 13.5.

## Telemetry around failures (1 s samples)

Seconds from the failed request's start: median power, median graphics clock, and the share of samples at 99 % utilisation or more.

| s | n | power W | clock MHz | util >= 99 % |
|---|---|---|---|---|
| -3 | 44 | 119 | 1860 | 0.00 |
| -2 | 44 | 120 | 1860 | 0.00 |
| -1 | 44 | 121 | 1860 | 0.00 |
| 0 | 44 | 205 | 1965 | 0.00 |
| 1 | 44 | 286 | 2040 | 0.55 |
| 2 | 44 | 153 | 2055 | 1.00 |
| 3 | 44 | 151 | 2055 | 1.00 |
| 4 | 44 | 151 | 2055 | 1.00 |
| 5 | 44 | 151 | 2055 | 1.00 |
| 6 | 44 | 151 | 2055 | 0.84 |
| 7 | 44 | 151 | 2055 | 0.73 |
| 8 | 44 | 151 | 2055 | 0.64 |
| 9 | 44 | 150 | 2055 | 0.59 |
| 10 | 44 | 148 | 2055 | 0.50 |
| 11 | 44 | 142 | 2055 | 0.41 |
| 12 | 44 | 139 | 2055 | 0.23 |

The hang's signature, per failure: seconds from start + 1 to death - 1 at 99 % utilisation or more and under 200 W, of the seconds in that span: xid_replay_20261208_010712_offA1 seq 21: 4/5, xid_replay_20261208_010712_offA1 seq 34: 8/10, xid_replay_20261208_010712_offA1 seq 86: 5/6, xid_replay_20261208_010712_offA1 seq 96: 9/10, xid_replay_20261208_010712_offA1 seq 104: 3/4, xid_replay_20261208_010712_offA1 seq 107: 3/4, xid_replay_20261208_010712_offA1 seq 117: 8/10, xid_replay_20261208_010712_offA1 seq 163: 5/6, xid_replay_20261208_010712_offA1 seq 170: 9/11, xid_replay_20261208_010712_offA1 seq 180: 8/10, xid_replay_20261208_010712_offA1 seq 184: 2/4, xid_replay_20261208_010712_offA1 seq 192: 9/11, xid_replay_20261208_010712_offA1 seq 198: 10/11, xid_replay_20261208_010712_offA1 seq 234: 6/7, xid_replay_20261208_010712_offA1 seq 247: 9/10, xid_replay_20261208_010712_offA1 seq 257: 10/11, xid_replay_20261208_010712_offA1 seq 281: 8/9, xid_replay_20261208_010712_offA1 seq 285: 2/4, xid_replay_20261208_010712_offA1 seq 329: 6/7, xid_replay_20261208_010712_offA1 seq 334: 3/4, xid_replay_20261208_010712_offA1 seq 358: 8/9, xid_replay_20261208_010712_offA1 seq 362: 3/4, xid_replay_20261208_013453_offA2 seq 11: 6/8, xid_replay_20261208_013453_offA2 seq 17: 3/4, xid_replay_20261208_013453_offA2 seq 62: 5/6, xid_replay_20261208_013453_offA2 seq 76: 9/10, xid_replay_20261208_013453_offA2 seq 95: 7/9, xid_replay_20261208_013453_offA2 seq 112: 9/10, xid_replay_20261208_013453_offA2 seq 115: 3/4, xid_replay_20261208_013453_offA2 seq 153: 5/7, xid_replay_20261208_013453_offA2 seq 164: 9/10, xid_replay_20261208_013453_offA2 seq 172: 9/10, xid_replay_20261208_013453_offA2 seq 175: 3/4, xid_replay_20261208_013453_offA2 seq 198: 8/9, xid_replay_20261208_013453_offA2 seq 233: 6/8, xid_replay_20261208_013453_offA2 seq 301: 9/10, xid_replay_20261208_013453_offA2 seq 331: 7/8, xid_replay_20261208_013453_offA2 seq 334: 4/4, xid_replay_20261208_013453_offA2 seq 342: 9/10, xid_replay_20261208_013453_offA2 seq 377: 7/8, xid_replay_20261208_013453_offA2 seq 397: 9/10, xid_replay_20261208_013453_offA2 seq 431: 7/8, xid_replay_20261208_013453_offA2 seq 435: 3/4, xid_replay_20261208_013453_offA2 seq 440: 3/4.

Main chunks 165-220: failures by the graphics clock of the last sample before the request (the hypothesis of the research notes: a higher boost bin, more crashes), per condition. A condition changes both the clock and the rate, so the columns are never pooled.

| clock before | arm=baseline ub=default offsets=booted | arm=baseline ub=default offsets=zero |
|---|---|---|
| <=1995 | 16/215 = 0.074 [0.043, 0.118] | 0/4065 = 0.000 [0.000, 0.001] |
| 2010 | 4/46 = 0.087 [0.024, 0.208] | - |
| 2025 | 1/22 = 0.045 [0.001, 0.228] | - |
| >=2040 | 7/83 = 0.084 [0.035, 0.166] | - |

0 of 4431 requests had no sample within 1.5 s before them.

