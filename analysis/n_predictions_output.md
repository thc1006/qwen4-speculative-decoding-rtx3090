# Phase N: predictions and planning figures

Written by `analysis/n_predictions.py`. A derivation, not evidence; every input is named where it is read.

## The two files (`docs/weights/n_files.json`, written by `analysis/diag/n_files.py`)

| model | file | sha256 | bytes | revision | architecture | blocks | MTP layers | tensors | template opens the answer with |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6 | `models/qwen36-mtp/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | `df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf` | 18,209,036,576 | unsloth/Qwen3.6-35B-A3B-MTP-GGUF at 5bc3e238d916f48a861bac2f8a1990a0e9b7e98d | qwen35moe | 41 | 1 | 753 | `'<|im_start|>assistant\n<think>\n'` |
| Qwen4 | `models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` | 20,516,282,464 | unsloth/Qwen4-35B-A3B-GGUF at 9bf175881f7277a5721b020e78d42b0983b07cb1 | qwen4exp | 41 | 1 | 911 | `'<|im_start|>assistant\n<think>'` |

Bits per weight by group of tensors, over every split (Qwen4's second file holds the per-layer token table):

| group | Qwen3.6 bits per weight | Qwen3.6 types | Qwen4 bits per weight | Qwen4 types |
|---|---|---|---|---|
| MTP layer | 4.02 | BF16 2, F32 7, Q3_K 2, Q4_K 1, Q8_0 8 | 5.53 | BF16 2, F32 11, Q5_K 17 |
| attention and linear attention | 8.59 | F32 150, Q8_0 130 | 6.85 | BF16 20, F32 90, Q5_K 30, Q8_0 100 |
| embeddings and output | 7.53 | Q6_K 1, Q8_0 1 | 6.03 | Q5_K 1, Q6_K 1 |
| hyper-connections |  |  | 7.55 | Q6_K 80, Q8_0 82 |
| norms | 32.00 | F32 131 | 32.00 | F32 154 |
| per-layer embeddings |  |  | 4.51 | BF16 2, F16 1, IQ4_NL 1 |
| routed experts | 3.78 | IQ3_S 78, IQ4_XS 39, Q6_K 3 | 4.33 | IQ4_XS 80, Q4_K 40 |
| router | 32.00 | F32 40 | 32.00 | F32 40 |
| shared expert | 8.52 | F32 40, Q8_0 120 | 8.52 | F32 40, Q8_0 120 |

Qwen3.6's routed experts over its main layers, layers by type: ffn_down_exps: IQ4_XS 37, Q6_K 3; ffn_gate_exps: IQ3_S 39, IQ4_XS 1; ffn_up_exps: IQ3_S 39, IQ4_XS 1.

Qwen4's routed experts over its main layers, layers by type: ffn_down_exps: Q4_K 40; ffn_gate_exps: IQ4_XS 40; ffn_up_exps: IQ4_XS 40.

The tokenizers: gpt2, 248,320 tokens and 247,587 merges in both, the token lists' sha256 f307bf31f9c6130c016bc12538b9eea8877540d705167d1add3a2cb5605bf9a0 and the merges' 4ba698529766c7a2f5052083ea10cdf2485577f5237a332ee291054eb11e3332 the same; the pre-tokenizers are named qwen35 and qwen4, which this phase's build maps to one type (`src/llama-vocab.cpp` 2609 to 2616 at 4897f0762), setting `ignore_merges` for the second alone (line 2615).

## Phase I's servers

Every server of `baseline-pr33778-mtp1207` in `results/i1_20261212_075103` ran, after the binary and without `-m`, `--host` and `--port`: `-t 8 -tb 8 --parallel 1 -ngl 999 -c 16384 --jinja -fa on -ctk q8_0 -ctv q8_0 --no-webui -lv 4 --fit off -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off -cram 0 --no-cache-prompt -ctkd f16 -ctvd f16 --spec-draft-p-min 0 --spec-draft-sampling greedy`; every one of `spec-mtpe-n2-pr33778-mtp1207` added `--spec-draft-n-max 2 --spec-draft-n-min 1 --spec-type draft-mtp`, and of `spec-mtpe-n3-pr33778-mtp1207` the same with `--spec-draft-n-max 3`. Without `-ot per_layer_token_embd=CPU`: `-t 8 -tb 8 --parallel 1 -ngl 999 -c 16384 --jinja -fa on -ctk q8_0 -ctv q8_0 --no-webui -lv 4 --fit off --load-mode none --lazy-mode off -cram 0 --no-cache-prompt -ctkd f16 -ctvd f16 --spec-draft-p-min 0 --spec-draft-sampling greedy`.

## The texts, the responses that ended, and two ways of reading a ratio

`results/i1_20261212_075103` (6 blocks, 2,048 tokens, streamed) and `results/m1_20261210_164550` (10 blocks, 512 tokens), the new file, 100 prompts, the #33778 build. A response ended when its `finish_reason` is stop and its answer text is not empty; each count below was the same in every block.

| run | arm | prompts whose text was the same in every block | prompts whose response ended | prompts whose text equals no speculation's in every block |
|---|---|---|---|---|
| results/i1_20261212_075103 | baseline-pr33778-mtp1207 | 100 | 92 |  |
| results/i1_20261212_075103 | spec-mtpe-n2-pr33778-mtp1207 | 100 | 94 | 6 |
| results/i1_20261212_075103 | spec-mtpe-n3-pr33778-mtp1207 | 100 | 94 | 3 |
| results/m1_20261210_164550 | baseline-pr33778-mtp1207 | 100 | 47 |  |
| results/m1_20261210_164550 | spec-mtpe-n2-pr33778-mtp1207 | 100 | 44 | 6 |
| results/m1_20261210_164550 | spec-mtpe-n3-pr33778-mtp1207 | 100 | 45 | 3 |

In Phase I, ended by kind (no speculation / depth 2): brainstorming 8 / 9; classification 9 / 9; closed_qa 9 / 10; code 10 / 10; creative_writing 8 / 8; general_qa 9 / 9; information_extraction 10 / 10; math 10 / 10; open_qa 9 / 9; summarization 10 / 10.

Depth 2 over no speculation, Phase H's estimator (the mean of per-request log ratios, a geometric mean over prompts): 1.4392 in Phase I and 1.4338 in Phase M. Pooled, each arm's tokens over its decode time summed over every request: 1.3605 and 1.3930.

Depth 3 over no speculation, Phase H's estimator (the mean of per-request log ratios, a geometric mean over prompts): 1.4550 in Phase I and 1.4523 in Phase M. Pooled, each arm's tokens over its decode time summed over every request: 1.3473 and 1.3896.

Acceptance, drafted tokens accepted over drafted, in Phase I: depth 2 0.602 over every request and 0.513 over the first 2 prompts, 0.5 of which is 0.256; depth 3 0.504 over every request and 0.406 over the first 2 prompts, 0.5 of which is 0.203.

Phase I's responses under the grading's readings (`docs/prompts/n_answers.json`, written by `analysis/diag/n_answers.py`; each arm's text was the same in every block). No code is run here.

| arm | GSM8K strict, of 10 | GSM8K lenient | the readings disagree at | HumanEval: the last Python block defines the entry point, of 10 | some Python block does | fences outside Python blocks |
|---|---|---|---|---|---|---|
| baseline-pr33778-mtp1207 | 8 | 10 | gsm124_math, gsm482_math | 4 | 10 | 0 |
| spec-mtpe-n2-pr33778-mtp1207 | 7 | 10 | gsm1158_math, gsm124_math, gsm482_math | 4 | 10 | 0 |
| spec-mtpe-n3-pr33778-mtp1207 | 7 | 10 | gsm1158_math, gsm124_math, gsm482_math | 2 | 10 | 0 |

Depth 2 over depth 3 in Phase I: 0.9892. The pooled ratio weighs each prompt by its decode time and the per-prompt estimate weighs each prompt alike; in both runs the pooled one is the lower.

## Earlier effects of one change on MTP's gain, and Phase J's prompt processing

Phase M's new MTP head over the old one (`analysis/m_report_m1_20261210_164550.md`), a difference in differences: depth 2 1.0348, depth 3 1.1157. Phase H's #33778 effect at depth 2 (`analysis/h_report_h1_20261209_021336.md`): 1.0116.
Phase J's prompt processing, mean over counted requests (`analysis/j_report_j1_20261213_055404.md`): no speculation 17.7 and 31.5 s at 65,536 and 113,664 tokens, depth 2 19.3 and 34.5 s.

## The qwen3.6 repository's figures (github.com/thc1006/qwen3.6-speculative-decoding-rtx3090 at 869c5ea784961a1c8a76bda0f51a7ac1d36660c1)

| figure | file | line | what |
|---|---|---|---|
| MTP depth 2 +22.7 % | README.md | 158 | run O2, Q8_0 head |
| MTP depth 2 +22.1 % | v4_audit_2026_08_25/README.md | 1170 | run M1, Q8_0 head, three repeats |
| MTP depth 2 +21.6 % | v4_audit_2026_08_25/README.md | 1170 | run Q, Q8_0 head, five repeats |
| MTP depth 2 +26.6 % | v4_audit_2026_08_25/README.md | 1171 | run M4, Q4_K_M head, three repeats |
| MTP depth 2 +27.0 % | v4_audit_2026_08_25/README.md | 1171 | run Q, Q4_K_M head, five repeats |
| span_lo +17.3 % | README.md | 62 | |
| span_hi +26.7 % | README.md | 62 | |
| base_low 103.3 | v4_audit_2026_08_25/README.md | 845 | |
| n2 spec-mtp-n2 | v4_audit_2026_08_25/README.md | 841 | |
| n1 spec-mtp-n1 | v4_audit_2026_08_25/README.md | 843 | |
| n4 spec-mtp-n4 | v4_audit_2026_08_25/README.md | 844 | |
| n8 spec-mtp-n8 | v4_audit_2026_08_25/README.md | 846 | |
| n4_q +2.0 % | v4_audit_2026_08_25/README.md | 1173 | |
| acc2 78.4 % | README.md | 158 | |
| dflash2 +26.3 % | README.md | 157 | |
| draft_best 65.5 % | ERRATA.md | 659 | |
| cap 300 | README.md | 40 | |
| prompts the same ten prompts | v4_audit_2026_08_25/README.md | 1087 | |
| build 3737e4137 | README.md | 18 | |

Its 5 measurements of Qwen3.6's MTP at depth 2 against no speculation, pooled decode rates, run from 1.216 to 1.270, on Qwen3.6-35B-A3B UD-Q4_K_XL with a head exported and quantised apart (Q8_0 or Q4_K_M), build 3737e4137, every response cut at 300 tokens, ten prompts, a power limit of 350.00 W in each run's manifest (M1, O2 and Q), on another RTX 3090 and host. Its DFlash at depth 2 measured twelve times in a day spanned +17.3 % to +26.7 %, a factor of 1.0801. Here, at depth 2 on the new file, the per-prompt estimate over the pooled ratio was 1.0579 in Phase I and 1.0293 in Phase M, measured for Qwen4 alone. The range's high end times the larger of those, its low end as it is, both widened by the spread: 1.1258 to 1.4511.

## Qwen4's ranges on the new build

Each depth's ratio to no speculation in Phases M and I, widened on each side by the largest change in that depth's ratio one change has made here (the new head, Phase M, or #33778, Phase H): depth 2 by 1.0348, 1.3856 to 1.4893; depth 3 by 1.1157, 1.3017 to 1.6233. Depth 2 over depth 3, 0.9873 in Phase M and 0.9892 in Phase I, widened by the new head's shift of that ratio, 1.0782: 0.9157 to 1.0665.

## Planning variances

From `results/i1_20261212_075103`, whole responses, 100 prompts, 6 blocks; negative components taken as 0.

| key | contrast | estimate | s2_prompt | s2_block | s2_resid |
|---|---|---|---|---|---|
| PC2 | depth 2 against no speculation | 1.4392 | 1.181e-02 | 1.460e-06 | 2.372e-05 |
| PC3 | depth 3 against no speculation | 1.4550 | 2.461e-02 | 2.288e-07 | 2.327e-05 |
| D23 | depth 2 against depth 3 | 0.9892 | 3.747e-03 | 4.469e-07 | 2.872e-05 |
| N2 | depth 2 streamed against not streamed (Phase I's known negative) | 0.9989 | 6.665e-07 | 5.888e-07 | 2.420e-05 |
| 2 PC2 | PC2's terms doubled | 1.4392 | 2.362e-02 | 2.919e-06 | 4.744e-05 |

Stand-ins: no Qwen3.6 request has run on this host. Each model's depth against its baseline takes PC2 or PC3, its choice D23; a comparison of the two models, whose texts differ, takes PC2's terms, the comparison of two arms with different texts measured at 2,048 tokens; the difference of the gains adds two such contrasts as if independent, 2 PC2. N2, two servers with the same text, is a floor.

| comparison | level | half-width, B = 6 | detects with probability 0.80 |
|---|---|---|---|
| Q1, no speculation | 95 % | 2.18 % | 3.13 % |
| Q2, depth 2 | 98.75 % | 2.81 % | 3.76 % |
| Q2, depth 3 | 98.75 % | 4.07 % | 5.46 % |
| the choice, depth 2 over depth 3 | 95 % | 1.22 % | 1.75 % |
| Q3, at the settings | 95 % | 2.18 % | 3.13 % |
| Q4, the difference of the gains | 95 % | 3.10 % | 4.45 % |
| floor, N2 | 95 % | 0.10 % | 0.14 % |

Depth 2 is shown more than 2 % slower than depth 3 when its estimate is below about 0.9681: its one-sided 97.5 % upper bound below 0.98.

## The schedule

One 6 x 6 Williams square, the runner's rows over baseline-u4897f07-qwen36, spec-mtpe-n2-u4897f07-qwen36, spec-mtpe-n3-u4897f07-qwen36, baseline-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, its rows shuffled with `random.Random(20261225)`: every arm takes every position once and every ordered pair of arms is adjacent once.

| block | arms in order |
|---|---|
| 1 | spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207, baseline-u4897f07-qwen36, baseline-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-qwen36, spec-mtpe-n3-u4897f07-qwen36 |
| 2 | spec-mtpe-n2-u4897f07-qwen36, baseline-u4897f07-qwen36, spec-mtpe-n3-u4897f07-qwen36, spec-mtpe-n3-u4897f07-mtp1207, baseline-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207 |
| 3 | spec-mtpe-n2-u4897f07-mtp1207, baseline-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-qwen36, baseline-u4897f07-qwen36, spec-mtpe-n2-u4897f07-qwen36 |
| 4 | spec-mtpe-n3-u4897f07-qwen36, spec-mtpe-n2-u4897f07-qwen36, baseline-u4897f07-mtp1207, baseline-u4897f07-qwen36, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207 |
| 5 | baseline-u4897f07-qwen36, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-qwen36, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-qwen36, baseline-u4897f07-mtp1207 |
| 6 | baseline-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-qwen36, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-qwen36, spec-mtpe-n3-u4897f07-mtp1207, baseline-u4897f07-qwen36 |

The model file changes 19 times between consecutive arm-runs over the six blocks.

## Cost

From `results/i1_20261212_075103`: an arm-run took 19.1 s beyond its requests. On average a request of no speculation took 6.11 s and generated 734 tokens, an arm-run 10.5 min; at depth 2 4.59 s, 743 tokens, 8.0 min; at depth 3 4.65 s, 745 tokens, 8.1 min. Nothing has measured Qwen3.6's file here. Its arms are bounded three ways: low, as long and as fast as Qwen4's arm of the same setting on the #33778 build; middle, as long as those, at the qwen3.6 repository's lowest rate without speculation, 103.3 tok/s (run M1's aggregate, prompt processing included, on a larger file of Qwen3.6), and with MTP at that rate times the low end of Qwen3.6's range, 1.1258; high, every response running to 2,048 tokens at those rates: 12.3, 11.2 and 11.2 min an arm-run in the middle and 33.5, 29.9 and 29.9 min high.

| bound | a block, min | six blocks, h |
|---|---|---|
| low | 53.1 | 5.31 |
| middle | 61.2 | 6.12 |
| high | 119.8 | 11.98 |

The two models' files hold 50.2 GB together; the host has 31 GiB of memory (`README.md`).

A second square would take as long again, 10.62 h even at the low bound, past the 8 h aimed for, so one square is registered. Loading a file not in the page cache adds to an arm-run's start and is not in these figures.

## Probabilities

Each at both ends of its range, 6 blocks; the standard error an interval uses is itself an estimate, and is drawn as one.

Qwen4 at depth 2, 1.3856 to 1.4893: more than 1 % faster (the lower end above 1.01) with probability above 0.999 and above 0.999.
Qwen4 at depth 3, 1.3017 to 1.6233: more than 1 % faster (the lower end above 1.01) with probability above 0.999 and above 0.999.
Qwen3.6 at depth 2, 1.1258 to 1.4511: above 0.999 and above 0.999.
Qwen4's choice, depth 2 over depth 3 from 0.9157 to 1.0665: depth 2 not shown more than 2 % slower, and chosen, with probability below 0.001 and above 0.999.
Q4 with both settings at depth 2, the ratio of the gains from 0.9548 to 1.3229: shown above 1 with probability below 0.001 and above 0.999.

A direction or a setting is predicted only where it is at least 0.8 likely at both ends.

## Predictions, as registered

1. The known negative holds: no arm's text for a prompt differs between blocks beyond the share allowed.
2. Q2, Qwen4: depths 2 and 3 are each more than 1 % faster than no speculation, depth 2 rounds to 1.39 to 1.49 and depth 3 to 1.30 to 1.62.
3. Qwen4's setting is not predicted: depth 2 over depth 3 rounds to 0.92 to 1.07.
4. Q2, Qwen3.6: depth 2 is more than 1 % faster than no speculation, rounding to 1.13 to 1.45.
5. Q4, if both settings are depth 2: Qwen4's gain over Qwen3.6's rounds to 0.95 to 1.32; its direction is not predicted.
6. Q1 and Q3: no direction is predicted, nor Qwen3.6's gain at depth 3 or its setting.
