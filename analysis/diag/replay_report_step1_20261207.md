# Prefill-only replay: crashes by prompt length and condition

Diagnostic, not a registered phase (docs/xid_replay.md). A failure is a scored prefill-only request whose server died or logged a CUDA error (crash), or did not answer and was stopped (hang). Intervals: exact 95 % (Clopper-Pearson).

## Runs

The highest graphics clock is the telemetry's, over the whole run: under a locked clock (lgc) it shows whether the lock held.

| run | condition | scored | failures | servers | ended | complete | highest graphics clock MHz |
|---|---|---|---|---|---|---|---|
| xid_replay_20261207_223059_plainA1 | arm=baseline ub=default | 513 | 22 | 23 | budget of 600 s | yes | 2070 |
| xid_replay_20261207_224317_ub128B1 | arm=baseline ub=128 | 3009 | 2 | 3 | budget of 600 s | yes | 2070 |
| xid_replay_20261207_225603_plainA2 | arm=baseline ub=default | 454 | 21 | 22 | budget of 600 s | yes | 2070 |
| xid_replay_20261207_230818_ub128B2 | arm=baseline ub=128 | 3120 | 1 | 2 | budget of 600 s | yes | 2070 |

Prompt tokens of a row, by source: server log 7096. The batches are computed from them and the condition's -ub, as the server cuts them: at the user message's start (24), and 4 + ub and 4 tokens before the end.

## By the prompt's main chunk at the default -ub (prompt tokens - 28; 10-token buckets)

| main chunk at -ub 512 | arm=baseline ub=128 | arm=baseline ub=default |
|---|---|---|
| 120 | 0/161 = 0.000 [0.000, 0.023] | 0/26 = 0.000 [0.000, 0.132] |
| 130 | 0/161 = 0.000 [0.000, 0.023] | 0/25 = 0.000 [0.000, 0.137] |
| 140 | 0/161 = 0.000 [0.000, 0.023] | 0/25 = 0.000 [0.000, 0.137] |
| 150 | 0/161 = 0.000 [0.000, 0.023] | 1/26 = 0.038 [0.001, 0.196] |
| 160 | 0/161 = 0.000 [0.000, 0.023] | 1/26 = 0.038 [0.001, 0.196] |
| 170 | 0/323 = 0.000 [0.000, 0.011] | 1/51 = 0.020 [0.000, 0.104] |
| 180 | 0/322 = 0.000 [0.000, 0.011] | 2/50 = 0.040 [0.005, 0.137] |
| 190 | 0/161 = 0.000 [0.000, 0.023] | 2/26 = 0.077 [0.009, 0.251] |
| 200 | 0/322 = 0.000 [0.000, 0.011] | 7/50 = 0.140 [0.058, 0.267] |
| 210 | 0/322 = 0.000 [0.000, 0.011] | 4/51 = 0.078 [0.022, 0.189] |
| 220 | 0/483 = 0.000 [0.000, 0.008] | 9/77 = 0.117 [0.055, 0.210] |
| 230 | 0/161 = 0.000 [0.000, 0.023] | 3/26 = 0.115 [0.024, 0.302] |
| 240 | 0/161 = 0.000 [0.000, 0.023] | 2/26 = 0.077 [0.009, 0.251] |
| 250 | 0/161 = 0.000 [0.000, 0.023] | 3/25 = 0.120 [0.025, 0.312] |
| 260 | 0/161 = 0.000 [0.000, 0.023] | 0/26 = 0.000 [0.000, 0.132] |
| 270 | 0/161 = 0.000 [0.000, 0.023] | 0/25 = 0.000 [0.000, 0.137] |
| 280 | 0/162 = 0.000 [0.000, 0.023] | 3/25 = 0.120 [0.025, 0.312] |
| 290 | 0/162 = 0.000 [0.000, 0.023] | 0/25 = 0.000 [0.000, 0.137] |
| 300 | 0/162 = 0.000 [0.000, 0.023] | 1/25 = 0.040 [0.001, 0.204] |
| 310 | 0/161 = 0.000 [0.000, 0.023] | 1/26 = 0.038 [0.001, 0.196] |
| 320 | 0/162 = 0.000 [0.000, 0.023] | 1/26 = 0.038 [0.001, 0.196] |
| 330 | 0/162 = 0.000 [0.000, 0.023] | 1/25 = 0.040 [0.001, 0.204] |
| 340 | 0/162 = 0.000 [0.000, 0.023] | 1/25 = 0.040 [0.001, 0.204] |
| 350 | 0/161 = 0.000 [0.000, 0.023] | 0/26 = 0.000 [0.000, 0.132] |
| 360 | 0/323 = 0.000 [0.000, 0.011] | 0/51 = 0.000 [0.000, 0.070] |
| 370 | 0/161 = 0.000 [0.000, 0.023] | 0/26 = 0.000 [0.000, 0.132] |
| 380 | 0/162 = 0.000 [0.000, 0.023] | 0/25 = 0.000 [0.000, 0.137] |
| 390 | 0/162 = 0.000 [0.000, 0.023] | 0/26 = 0.000 [0.000, 0.132] |
| 400 | 3/161 = 0.019 [0.004, 0.053] | 0/25 = 0.000 [0.000, 0.137] |
| 410 | 0/161 = 0.000 [0.000, 0.023] | 0/25 = 0.000 [0.000, 0.137] |
| 420 | 0/162 = 0.000 [0.000, 0.023] | 0/25 = 0.000 [0.000, 0.137] |

The same prompts in every column: a prompt's row does not move with -ub.

## By the largest batch the server cuts the prompt into at the condition's -ub

| largest batch | arm=baseline ub=128 | arm=baseline ub=default |
|---|---|---|
| 120 | 0/161 = 0.000 [0.000, 0.023] | 0/26 = 0.000 [0.000, 0.132] |
| 130 | 0/3221 = 0.000 [0.000, 0.001] | 0/25 = 0.000 [0.000, 0.137] |
| 140 | 0/161 = 0.000 [0.000, 0.023] | 0/25 = 0.000 [0.000, 0.137] |
| 150 | 0/162 = 0.000 [0.000, 0.023] | 1/26 = 0.038 [0.001, 0.196] |
| 160 | 0/162 = 0.000 [0.000, 0.023] | 1/26 = 0.038 [0.001, 0.196] |
| 170 | 0/162 = 0.000 [0.000, 0.023] | 1/51 = 0.020 [0.000, 0.104] |
| 180 | 0/161 = 0.000 [0.000, 0.023] | 2/50 = 0.040 [0.005, 0.137] |
| 190 | 0/162 = 0.000 [0.000, 0.023] | 2/26 = 0.077 [0.009, 0.251] |
| 200 | 0/162 = 0.000 [0.000, 0.023] | 7/50 = 0.140 [0.058, 0.267] |
| 210 | 0/162 = 0.000 [0.000, 0.023] | 4/51 = 0.078 [0.022, 0.189] |
| 220 | 0/161 = 0.000 [0.000, 0.023] | 9/77 = 0.117 [0.055, 0.210] |
| 230 | 0/162 = 0.000 [0.000, 0.023] | 3/26 = 0.115 [0.024, 0.302] |
| 240 | 0/322 = 0.000 [0.000, 0.011] | 2/26 = 0.077 [0.009, 0.251] |
| 250 | 0/162 = 0.000 [0.000, 0.023] | 3/25 = 0.120 [0.025, 0.312] |
| 260 | 0/162 = 0.000 [0.000, 0.023] | 0/26 = 0.000 [0.000, 0.132] |
| 270 | 3/161 = 0.019 [0.004, 0.053] | 0/25 = 0.000 [0.000, 0.137] |
| 280 | 0/161 = 0.000 [0.000, 0.023] | 3/25 = 0.120 [0.025, 0.312] |
| 290 | 0/162 = 0.000 [0.000, 0.023] | 0/25 = 0.000 [0.000, 0.137] |
| 300 | - | 1/25 = 0.040 [0.001, 0.204] |
| 310 | - | 1/26 = 0.038 [0.001, 0.196] |
| 320 | - | 1/26 = 0.038 [0.001, 0.196] |
| 330 | - | 1/25 = 0.040 [0.001, 0.204] |
| 340 | - | 1/25 = 0.040 [0.001, 0.204] |
| 350 | - | 0/26 = 0.000 [0.000, 0.132] |
| 360 | - | 0/51 = 0.000 [0.000, 0.070] |
| 370 | - | 0/26 = 0.000 [0.000, 0.132] |
| 380 | - | 0/25 = 0.000 [0.000, 0.137] |
| 390 | - | 0/26 = 0.000 [0.000, 0.132] |
| 400 | - | 0/25 = 0.000 [0.000, 0.137] |
| 410 | - | 0/25 = 0.000 [0.000, 0.137] |
| 420 | - | 0/25 = 0.000 [0.000, 0.137] |

## Inside and outside the main chunks of the six crashing prompts (165-220 at the default -ub)

| condition | inside | outside |
|---|---|---|
| arm=baseline ub=128 | 0/1933 = 0.000 [0.000, 0.002] | 3/4196 = 0.001 [0.000, 0.002] |
| arm=baseline ub=default | 25/305 = 0.082 [0.054, 0.119] | 18/662 = 0.027 [0.016, 0.043] |

## The MT-Bench prompts

| prompt | tokens | batches (-ub: sizes) | arm=baseline ub=128 | arm=baseline ub=default |
|---|---|---|---|---|
| mt105_reasoning | 243 | 128: 24/87/128/4; 512: 24/215/4 | 0/161 = 0.000 [0.000, 0.023] | 5/26 = 0.192 [0.066, 0.394] |
| mt124_coding | 223 | 128: 24/67/128/4; 512: 24/195/4 | 0/161 = 0.000 [0.000, 0.023] | 3/25 = 0.120 [0.025, 0.312] |
| mt131_extraction | 209 | 128: 24/53/128/4; 512: 24/181/4 | 0/161 = 0.000 [0.000, 0.023] | 2/25 = 0.080 [0.010, 0.260] |
| mt132_extraction | 236 | 128: 24/80/128/4; 512: 24/208/4 | 0/161 = 0.000 [0.000, 0.023] | 1/26 = 0.038 [0.001, 0.196] |
| mt133_extraction | 392 | 128: 24/236/128/4; 512: 24/364/4 | 0/161 = 0.000 [0.000, 0.023] | 0/26 = 0.000 [0.000, 0.132] |
| mt134_extraction | 248 | 128: 24/92/128/4; 512: 24/220/4 | 0/161 = 0.000 [0.000, 0.023] | 2/26 = 0.077 [0.009, 0.251] |
| mt135_extraction | 193 | 128: 24/37/128/4; 512: 24/165/4 | 0/161 = 0.000 [0.000, 0.023] | 0/26 = 0.000 [0.000, 0.132] |

## Every failure

| run | seq | kind | condition | prompt | tokens | batch it failed in | outcome | s since ready | s to death | Xid (code, Info) | first error line |
|---|---|---|---|---|---|---|---|---|---|---|---|
| xid_replay_20261207_223059_plainA1 | 4 | prefill | arm=baseline ub=default | syn_m280 | 308 | [24, 304) = 280 | crash | 0.78 | 8.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 9 | prefill | arm=baseline ub=default | mt105_reasoning | 243 | [239, 243) = 4 | crash | 0.732 | 5.7 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 38 | prefill | arm=baseline ub=default | syn_m340 | 368 | [364, 368) = 4 | crash | 3.877 | 8.6 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 79 | prefill | arm=baseline ub=default | syn_m200 | 228 | [224, 228) = 4 | crash | 5.46 | 7.5 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 83 | prefill | arm=baseline ub=default | syn_m230 | 258 | [254, 258) = 4 | crash | 0.53 | 5.9 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 122 | prefill | arm=baseline ub=default | syn_m250 | 278 | [274, 278) = 4 | crash | 5.203 | 7.7 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 133 | prefill | arm=baseline ub=default | mt124_coding | 223 | [219, 223) = 4 | crash | 1.53 | 12.0 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 155 | prefill | arm=baseline ub=default | syn_m240 | 268 | [264, 268) = 4 | crash | 2.966 | 10.0 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 186 | prefill | arm=baseline ub=default | mt134_extraction | 248 | [24, 244) = 220 | crash | 4.195 | 8.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 198 | prefill | arm=baseline ub=default | mt134_extraction | 248 | [244, 248) = 4 | crash | 1.6 | 11.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 201 | prefill | arm=baseline ub=default | syn_m170 | 198 | [194, 198) = 4 | crash | 0.45 | 5.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 204 | prefill | arm=baseline ub=default | mt131_extraction | 209 | [24, 205) = 181 | crash | 0.458 | 5.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 206 | prefill | arm=baseline ub=default | syn_m220 | 248 | [244, 248) = 4 | crash | 0.312 | 5.6 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 245 | prefill | arm=baseline ub=default | syn_m150 | 178 | [174, 178) = 4 | crash | 5.202 | 7.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 250 | prefill | arm=baseline ub=default | mt105_reasoning | 243 | [239, 243) = 4 | crash | 0.736 | 12.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 304 | prefill | arm=baseline ub=default | syn_m210 | 238 | [234, 238) = 4 | crash | 7.19 | 5.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 341 | prefill | arm=baseline ub=default | mt132_extraction | 236 | [24, 232) = 208 | crash | 4.925 | 8.0 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 368 | prefill | arm=baseline ub=default | syn_m190 | 218 | [214, 218) = 4 | crash | 3.683 | 9.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 386 | prefill | arm=baseline ub=default | mt124_coding | 223 | [24, 219) = 195 | crash | 2.459 | 11.0 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 421 | prefill | arm=baseline ub=default | syn_m200 | 228 | [224, 228) = 4 | crash | 4.711 | 8.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 468 | prefill | arm=baseline ub=default | syn_m280 | 308 | [24, 304) = 280 | crash | 6.273 | 6.7 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_223059_plainA1 | 513 | prefill | arm=baseline ub=default | syn_m320 | 348 | [24, 344) = 320 | crash | 6.063 | 6.9 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_224317_ub128B1 | 398 | prefill | arm=baseline ub=128 | syn_m400 | 428 | [24, 296) = 272 | crash | 70.975 | 8.2 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_224317_ub128B1 | 430 | prefill | arm=baseline ub=128 | syn_m400 | 428 | [296, 424) = 128 | crash | 5.728 | 7.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 2 | prefill | arm=baseline ub=default | syn_m160 | 188 | [24, 184) = 160 | crash | 0.533 | 8.5 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 4 | prefill | arm=baseline ub=default | syn_m280 | 308 | [24, 304) = 280 | crash | 0.299 | 5.5 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 72 | prefill | arm=baseline ub=default | syn_m230 | 258 | [254, 258) = 4 | crash | 8.731 | 11.5 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 92 | prefill | arm=baseline ub=default | syn_m330 | 358 | [354, 358) = 4 | crash | 2.676 | 10.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 108 | prefill | arm=baseline ub=default | syn_m210 | 238 | [24, 234) = 210 | crash | 2.206 | 10.7 | 109 0xc003 | 0.25.827.366 E CUDA error: unspecified launch failure |
| xid_replay_20261207_225603_plainA2 | 184 | prefill | arm=baseline ub=default | syn_m210 | 238 | [234, 238) = 4 | crash | 10.193 | 10.5 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 195 | prefill | arm=baseline ub=default | syn_m200 | 228 | [224, 228) = 4 | crash | 1.456 | 11.6 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 216 | prefill | arm=baseline ub=default | syn_m250 | 278 | [274, 278) = 4 | crash | 2.957 | 10.5 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 230 | prefill | arm=baseline ub=default | syn_m200 | 228 | [224, 228) = 4 | crash | 1.875 | 11.2 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 244 | prefill | arm=baseline ub=default | mt131_extraction | 209 | [205, 209) = 4 | crash | 1.862 | 11.6 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 250 | prefill | arm=baseline ub=default | mt105_reasoning | 243 | [24, 239) = 215 | crash | 0.838 | 5.5 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 316 | prefill | arm=baseline ub=default | mt105_reasoning | 243 | [239, 243) = 4 | crash | 8.819 | 11.3 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 334 | prefill | arm=baseline ub=default | syn_m240 | 268 | [24, 264) = 240 | crash | 2.339 | 11.1 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 365 | prefill | arm=baseline ub=default | syn_m250 | 278 | [24, 274) = 250 | crash | 4.216 | 8.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 368 | prefill | arm=baseline ub=default | syn_m190 | 218 | [24, 214) = 190 | crash | 0.454 | 5.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 374 | prefill | arm=baseline ub=default | syn_m310 | 338 | [24, 334) = 310 | crash | 0.826 | 12.1 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 377 | prefill | arm=baseline ub=default | syn_m230 | 258 | [24, 254) = 230 | crash | 0.446 | 5.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 380 | prefill | arm=baseline ub=default | mt105_reasoning | 243 | [24, 239) = 215 | crash | 0.407 | 5.4 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 386 | prefill | arm=baseline ub=default | mt124_coding | 223 | [219, 223) = 4 | crash | 0.817 | 12.2 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 417 | prefill | arm=baseline ub=default | syn_m300 | 328 | [24, 324) = 300 | crash | 4.192 | 8.8 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_225603_plainA2 | 434 | prefill | arm=baseline ub=default | syn_m220 | 248 | [244, 248) = 4 | crash | 2.288 | 10.7 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |
| xid_replay_20261207_230818_ub128B2 | 619 | prefill | arm=baseline ub=128 | syn_m400 | 428 | [24, 296) = 272 | crash | 110.464 | 9.7 | 109 0xc003 | /home/thc1006/dev/qwen4-speculative-decoding-rtx3090/llama.cpp/ggml/src/ggml-cuda/ggml-cud |

46 of 46 crashes have an Xid line naming their server's pid.

## Servers that died between requests

None.

Servers started: 50; seconds to healthy: median 13.5, max 15.5.

## Telemetry around failures (1 s samples)

Seconds from the failed request's start: median power, median graphics clock, and the share of samples at 99 % utilisation or more.

| s | n | power W | clock MHz | util >= 99 % |
|---|---|---|---|---|
| -3 | 46 | 121 | 1860 | 0.00 |
| -2 | 46 | 121 | 1860 | 0.00 |
| -1 | 46 | 143 | 1958 | 0.00 |
| 0 | 46 | 325 | 2010 | 0.00 |
| 1 | 46 | 279 | 2040 | 0.48 |
| 2 | 46 | 164 | 2055 | 1.00 |
| 3 | 46 | 152 | 2055 | 1.00 |
| 4 | 46 | 152 | 2055 | 1.00 |
| 5 | 46 | 152 | 2055 | 1.00 |
| 6 | 46 | 152 | 2055 | 0.78 |
| 7 | 46 | 151 | 2055 | 0.74 |
| 8 | 46 | 151 | 2055 | 0.59 |
| 9 | 46 | 148 | 2055 | 0.59 |
| 10 | 46 | 144 | 2055 | 0.43 |
| 11 | 46 | 141 | 2040 | 0.30 |
| 12 | 46 | 128 | 1860 | 0.09 |

The hang's signature, per failure: seconds from start + 1 to death - 1 at 99 % utilisation or more and under 200 W, of the seconds in that span: xid_replay_20261207_223059_plainA1 seq 4: 7/7, xid_replay_20261207_223059_plainA1 seq 9: 3/4, xid_replay_20261207_223059_plainA1 seq 38: 6/7, xid_replay_20261207_223059_plainA1 seq 79: 5/6, xid_replay_20261207_223059_plainA1 seq 83: 3/4, xid_replay_20261207_223059_plainA1 seq 122: 5/6, xid_replay_20261207_223059_plainA1 seq 133: 10/11, xid_replay_20261207_223059_plainA1 seq 155: 6/8, xid_replay_20261207_223059_plainA1 seq 186: 6/7, xid_replay_20261207_223059_plainA1 seq 198: 9/10, xid_replay_20261207_223059_plainA1 seq 201: 4/4, xid_replay_20261207_223059_plainA1 seq 204: 3/4, xid_replay_20261207_223059_plainA1 seq 206: 4/4, xid_replay_20261207_223059_plainA1 seq 245: 5/6, xid_replay_20261207_223059_plainA1 seq 250: 9/11, xid_replay_20261207_223059_plainA1 seq 304: 2/4, xid_replay_20261207_223059_plainA1 seq 341: 6/7, xid_replay_20261207_223059_plainA1 seq 368: 7/8, xid_replay_20261207_223059_plainA1 seq 386: 9/10, xid_replay_20261207_223059_plainA1 seq 421: 6/7, xid_replay_20261207_223059_plainA1 seq 468: 4/5, xid_replay_20261207_223059_plainA1 seq 513: 3/5, xid_replay_20261207_224317_ub128B1 seq 398: 6/7, xid_replay_20261207_224317_ub128B1 seq 430: 5/6, xid_replay_20261207_225603_plainA2 seq 2: 7/7, xid_replay_20261207_225603_plainA2 seq 4: 3/4, xid_replay_20261207_225603_plainA2 seq 72: 9/10, xid_replay_20261207_225603_plainA2 seq 92: 8/9, xid_replay_20261207_225603_plainA2 seq 108: 8/9, xid_replay_20261207_225603_plainA2 seq 184: 8/9, xid_replay_20261207_225603_plainA2 seq 195: 9/10, xid_replay_20261207_225603_plainA2 seq 216: 7/9, xid_replay_20261207_225603_plainA2 seq 230: 8/10, xid_replay_20261207_225603_plainA2 seq 244: 9/10, xid_replay_20261207_225603_plainA2 seq 250: 2/4, xid_replay_20261207_225603_plainA2 seq 316: 8/10, xid_replay_20261207_225603_plainA2 seq 334: 9/10, xid_replay_20261207_225603_plainA2 seq 365: 6/7, xid_replay_20261207_225603_plainA2 seq 368: 3/4, xid_replay_20261207_225603_plainA2 seq 374: 10/11, xid_replay_20261207_225603_plainA2 seq 377: 3/4, xid_replay_20261207_225603_plainA2 seq 380: 4/4, xid_replay_20261207_225603_plainA2 seq 386: 10/11, xid_replay_20261207_225603_plainA2 seq 417: 6/7, xid_replay_20261207_225603_plainA2 seq 434: 7/9, xid_replay_20261207_230818_ub128B2 seq 619: 7/8.

Main chunks 165-220: failures by the graphics clock of the last sample before the request (the hypothesis of the research notes: a higher boost bin, more crashes), per condition. A condition changes both the clock and the rate, so the columns are never pooled.

| clock before | arm=baseline ub=128 | arm=baseline ub=default |
|---|---|---|
| <=1995 | 0/260 = 0.000 [0.000, 0.014] | 10/156 = 0.064 [0.031, 0.115] |
| 2010 | 0/1097 = 0.000 [0.000, 0.003] | 2/22 = 0.091 [0.011, 0.292] |
| 2025 | 0/276 = 0.000 [0.000, 0.013] | 4/20 = 0.200 [0.057, 0.437] |
| >=2040 | 0/300 = 0.000 [0.000, 0.012] | 9/107 = 0.084 [0.039, 0.154] |

0 of 2238 requests had no sample within 1.5 s before them.

