# Phase P: predictions and planning figures

Written by `analysis/p_predictions.py`. A derivation, not evidence; every input is named where it is read.

## Phase N's depth 2 against no speculation, Qwen4 (`results/n1_20261216_103002`)

- Per-prompt estimate 1.4631, 98.75 % interval 1.4235 to 1.5040.
- Phases A and A2, one build, file and prompts: every depth's gain within 0.001 of each other. Phase I against Phase N, the build changed: 1.0319 without speculation and 1.0491 at depth 2, so depth 2's gain moved by 1.0167.
- se_N 0.01081 on the log scale; of se_N squared (1.169e-04) the prompt term is 1.160e-04 and the block term 9.0e-07, a share of 99.2 % for the prompts.
- A replication on the same prompts has the two block terms alone: 0.13 % on the log scale. The allowance sqrt(2) se_N is 1.5 %.
- Prediction 2's range at 95 % (z 1.960): 1.4199 to 1.5077, scored on the estimate rounded half up: 1.42 to 1.51.

## Phase N's Qwen4 arms: times, lengths and rates

| arm | request wall s | tokens | arm-run requests min | tok/s over request wall time | tok/s over decode time | tok/s over the arm-run | answer tokens (estimated) | under 32 | under 64 |
|---|---|---|---|---|---|---|---|---|---|
| baseline-u4897f07-mtp1207 | 6.14 | 759 | 10.3 | 123.5 | 125.8 | 123.3 | 388 | 18 | 48 |
| spec-mtpe-n2-u4897f07-mtp1207 | 4.43 | 750 | 7.4 | 169.5 | 174.2 | 169.1 | 362 | 24 | 54 |

The gap between consecutive Qwen4 arm-runs (last answer to first request of the next: stop, start, load, warm-up), 8 pairs: 17.7 s (0.3 min).
Of the responses under 32 answer tokens, 18 of 18 and 24 of 24 reached the cap with no answer text, on 3 and 4 prompts.
MTP's gain over request wall time 1.372, over decode time 1.3854, over the whole arm-run 1.3711; their ratio, the bias toward 1 in F3 and F4: 1.010.

Prompt tokens without speculation: 36 to 774; prompts over 512 tokens: 5. The file's last 7 prompts are HumanEval's.

## The collapse detector over Phase N's 3,600 responses

- baseline-u4897f07-qwen36: 6 by the repeat rule, at dolly10920_general_qa, unit 'ideloading, s'
- spec-mtpe-n2-u4897f07-qwen36: 6 by the acceptance rule, at dolly14035_information_extraction, unit None
- highest acceptance over 256 or more drafted tokens, spec-mtpe-n2-u4897f07-mtp1207: 0.9048
- highest acceptance over 256 or more drafted tokens, spec-mtpe-n2-u4897f07-qwen36: 0.9679
- highest acceptance over 256 or more drafted tokens, spec-mtpe-n3-u4897f07-mtp1207: 0.8671
- highest acceptance over 256 or more drafted tokens, spec-mtpe-n3-u4897f07-qwen36: 0.9205

## Products that may leave MMVQ (`docs/weights/p_rows.json`, 912 tensors over both files)

| pass | arm | in flight | width | leaves MMVQ |
|---|---|---|---|---|
| target | no speculation | 1 | 1 | nothing |
| target | no speculation | 2 | 2 | nothing |
| target | no speculation | 4 | 4 | 30 Q5_K and 1 Q6_K |
| target | MTP | 1 | 3 | 30 Q5_K |
| catch-up | MTP | 1 | 3 | 9 Q5_K |
| draft | MTP | 1 | 1 | nothing |
| target | MTP | 2 | 6 | 30 Q5_K, 1 Q6_K and 261 Q8_0 |
| catch-up | MTP | 2 | 6 | 9 Q5_K |
| draft | MTP | 2 | 2 | nothing |
| target | MTP | 4 | 12 | 30 Q5_K, 1 Q6_K, 261 Q8_0 and 120 expert tensors |
| catch-up | MTP | 4 | 12 | 9 Q5_K and 3 expert tensors |
| draft | MTP | 4 | 4 | 10 Q5_K and 1 Q6_K |

Qualifying dense products (rows of 2,048 values or more, a type with a few-row width): Q5_K MTP layer 10; Q5_K main layers 30; Q6_K main layers 1; Q8_0 main layers 261

## D3 (`results/d3_20261207_020901`, `analysis/d_report_d3_20261207_020901.md`)

- Each block's arm-run is its first attempt or, if that crashed, its retry, as D3's report reads them; retries read: baseline block 0 (retry), baseline block 4 (retry), baseline block 6 (retry2), baseline block 7 (retry2) and baseline-c4 block 2 (retry).
- Whole-arm-run aggregate rate without speculation over 8 blocks: 124.01 tok/s at one in flight, 274.15 at four; factor 2.21 at four, its geometric midpoint 1.49 at two.
- Depth 2's per-block ratios at four in flight, rates while full, 1.1427, 1.1380, 1.1368, 1.1453, 1.1367, 1.1318, 1.1427, 1.1363: per-block SD of the log 0.39 %. qwen3.6's at four in flight: 3.8 %.

## Family F at 8 blocks, 98.75 %

- t 3.335 at 7 df (3.810 at 5); the half-width on the log scale is 1.18 times the per-block SD: 0.46 % at 0.39 %, 4.5 % at 3.8 %, 2.4 % at the 2 % assumed.

The probability of a "faster" verdict (noncentral t, 7 df):

| true gain | per-block SD 0.39 % | per-block SD 3.8 % |
|---|---|---|
| 1.01 | 0.998 | 0.029 |
| 1.02 | above 0.999 | 0.093 |
| 1.05 | above 0.999 | 0.627 |
| 1.10 | above 0.999 | 0.998 |
| 1.20 | above 0.999 | above 0.999 |

A probability of 0.8 needs a true gain of 1.006 at 0.39 % and 1.060 at 3.8 %.

The pilot's acceptance floor, from `analysis/n_predictions_output.md`: Qwen4 accepted 0.513 of drafted tokens over the first 2 prompts in Phase I at depth 2, 0.5 of which is 0.256.

20 requests without a crash rule out, at 95 %, a per-request crash rate above 0.139.

## Time

| arm-run | minutes, low | minutes, high |
|---|---|---|
| 1 on none | 10.3 | 10.3 |
| 1 on MTP | 7.4 | 7.4 |
| 1 off none | 5.2 | 10.2 |
| 1 off MTP | 3.8 | 7.5 |
| 2 none | 7.1 | 7.1 |
| 2 MTP | 5.7 | 5.7 |
| 4 none | 4.9 | 4.9 |
| 4 MTP | 4.2 | 4.2 |
| stop, start and warm-up, 8 arm-runs | 2.4 | 2.4 |

Inputs: N's tokens over request wall time 123.5 tok/s; its mean response 759 tokens and answer 388; its MTP gain over request wall time 1.372; D3's factors 1.49 and 2.21; the assumed MTP gains 1.25 and 1.17; a tail of 0.5 of a 2,048-token response at the level's per-stream rate.
Per block 50.8 to 59.5 min; 8 blocks 6.8 to 7.9 h, 6 blocks 5.1 to 6.0 h, a saving of 1.7 to 2.0 h. Blocks run: 8.

## The blocks (seed 20261228)

1. `spec-mtpe-n2-u4897f07-mtp1207-c4`, `baseline-u4897f07-mtp1207-c4`, `baseline-u4897f07-mtp1207`, `spec-mtpe-n2-u4897f07-mtp1207-c2`, `spec-mtpe-n2-u4897f07-mtp1207`, `baseline-u4897f07-mtp1207-c2`, `baseline-u4897f07-mtp1207-think0`, `spec-mtpe-n2-u4897f07-mtp1207-think0`
2. `spec-mtpe-n2-u4897f07-mtp1207`, `baseline-u4897f07-mtp1207`, `baseline-u4897f07-mtp1207-think0`, `spec-mtpe-n2-u4897f07-mtp1207-c4`, `spec-mtpe-n2-u4897f07-mtp1207-think0`, `baseline-u4897f07-mtp1207-c4`, `baseline-u4897f07-mtp1207-c2`, `spec-mtpe-n2-u4897f07-mtp1207-c2`
3. `baseline-u4897f07-mtp1207-think0`, `spec-mtpe-n2-u4897f07-mtp1207`, `spec-mtpe-n2-u4897f07-mtp1207-think0`, `baseline-u4897f07-mtp1207`, `baseline-u4897f07-mtp1207-c2`, `spec-mtpe-n2-u4897f07-mtp1207-c4`, `spec-mtpe-n2-u4897f07-mtp1207-c2`, `baseline-u4897f07-mtp1207-c4`
4. `baseline-u4897f07-mtp1207`, `spec-mtpe-n2-u4897f07-mtp1207-c4`, `spec-mtpe-n2-u4897f07-mtp1207`, `baseline-u4897f07-mtp1207-c4`, `baseline-u4897f07-mtp1207-think0`, `spec-mtpe-n2-u4897f07-mtp1207-c2`, `spec-mtpe-n2-u4897f07-mtp1207-think0`, `baseline-u4897f07-mtp1207-c2`
5. `spec-mtpe-n2-u4897f07-mtp1207-c2`, `baseline-u4897f07-mtp1207-c2`, `baseline-u4897f07-mtp1207-c4`, `spec-mtpe-n2-u4897f07-mtp1207-think0`, `spec-mtpe-n2-u4897f07-mtp1207-c4`, `baseline-u4897f07-mtp1207-think0`, `baseline-u4897f07-mtp1207`, `spec-mtpe-n2-u4897f07-mtp1207`
6. `baseline-u4897f07-mtp1207-c2`, `spec-mtpe-n2-u4897f07-mtp1207-think0`, `spec-mtpe-n2-u4897f07-mtp1207-c2`, `baseline-u4897f07-mtp1207-think0`, `baseline-u4897f07-mtp1207-c4`, `spec-mtpe-n2-u4897f07-mtp1207`, `spec-mtpe-n2-u4897f07-mtp1207-c4`, `baseline-u4897f07-mtp1207`
7. `spec-mtpe-n2-u4897f07-mtp1207-think0`, `baseline-u4897f07-mtp1207-think0`, `baseline-u4897f07-mtp1207-c2`, `spec-mtpe-n2-u4897f07-mtp1207`, `spec-mtpe-n2-u4897f07-mtp1207-c2`, `baseline-u4897f07-mtp1207`, `baseline-u4897f07-mtp1207-c4`, `spec-mtpe-n2-u4897f07-mtp1207-c4`
8. `baseline-u4897f07-mtp1207-c4`, `spec-mtpe-n2-u4897f07-mtp1207-c2`, `spec-mtpe-n2-u4897f07-mtp1207-c4`, `baseline-u4897f07-mtp1207-c2`, `baseline-u4897f07-mtp1207`, `spec-mtpe-n2-u4897f07-mtp1207-think0`, `spec-mtpe-n2-u4897f07-mtp1207`, `baseline-u4897f07-mtp1207-think0`

## Registered constants

- Family T 98.33 %, family F 98.75 %; prediction 2 at 95 %.
- Collapse: the last 512 tokens; a unit of 1 to 16 characters over 256 or more; acceptance at least 0.95 over at least 256 drafted tokens.
- Family T: 5 of 8 blocks a prompt, at most 10 prompts out; known negative 1 %; F: 4 blocks.

## Predictions, as registered

1. The known negative holds for the four 1-in-flight arms.
2. T2: depth 2 is faster than no speculation with thinking on, and its estimate rounds to 1.42 to 1.51.
3. T1: depth 2 is faster than no speculation with thinking off.
4. T3: no direction is predicted.
5. F1 and F2: depth 2 is faster than no speculation at two and at four in flight.
6. F4: the gain at four in flight is below the gain at one (its interval below 1).
7. F3: the gain at two in flight is below the gain at one (its interval below 1).

