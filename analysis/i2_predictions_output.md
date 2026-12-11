# Phase I on the new file: predictions and planning figures

Written by `analysis/i2_predictions.py`. A derivation, not evidence; every input is named where it is read. `--section` prints the revision of PREREGISTRATION.md's Phase I that these figures support.

## Inputs from Phase M

`results/m1_20261210_164550`: 100 prompts, 10 blocks, every request of `baseline-pr33778-mtp1207` and of `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207` and `spec-mtpe-n4-pr33778-mtp1207` counted, each arm's length for a prompt the same in every block, no row streamed.

| arm | prompts at the 512-token cap | of the long set | tokens a step, long set |
|---|---|---|---|
| `baseline-pr33778-mtp1207` | 53 | 51 | 1 |
| `spec-mtpe-n1-pr33778-mtp1207` | 55 | 51 | 1.740 |
| `spec-mtpe-n2-pr33778-mtp1207` | 56 | 51 | 2.228 |
| `spec-mtpe-n3-pr33778-mtp1207` | 55 | 51 | 2.551 |
| `spec-mtpe-n4-pr33778-mtp1207` | 53 | 49 | 2.790 |

From `analysis/m_report_m1_20261210_164550.md`: the positive control (99 %) depth 1 1.2849 (1.2663 to 1.3038, faster; eligible); depth 2 1.4338 (1.3903 to 1.4787, faster; eligible); depth 3 1.4523 (1.3899 to 1.5175, faster; eligible); depth 4 1.4399 (1.3645 to 1.5194, faster; eligible); against depth 3, the reference, depth 1 0.8848 (more than 2 % slower); depth 2 0.9873 (near); depth 4 0.9915 (near); against depth 2, depth 3 1.0129 (not shown either way); depth 4 1.0042 (not shown either way); depth 5 0.9721 (not shown either way); over the 49 prompts at which every request reached 512 tokens, depth 3 over depth 2 0.9887 (not judged). The old file's arms against Phase H's run of them: `baseline-pr33778` 0.9999, `spec-mtpe-n1-pr33778` 0.9994, `spec-mtpe-n2-pr33778` 0.9999. Depth 5 against the baseline 1.3938, against depth 3 0.9597 (near); the head at depth 1 0.9868 (slower); later phases on the new file at depth 2, the depth-1 settings on the old file at depth 1; the two heads' texts at depth 2 differ in 0 of 1,000 pairs. Phase M chose depth 2 with depths 2, 3, 4 and 5 near depth 3; 10,000 of 10,000 requests counted, and none of the 8 lines of its crash rule has a crash.

Two sessions of the same arms moved by at most 0.06 %. Phase M's square ran 8.1 h against its estimate of 7.67 to 7.97 h.

The new file: `models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, sha256 `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`, 20,516,282,464 bytes (`docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json`).

## Where the gain was lower at the cap

Phase H: 0 of its 3,600 counted rows were streamed or carry a step, so each rate is a whole response's; each arm's response to a prompt had the same length in every block (`analysis/i_predictions.py` checks it), so the class of a prompt's request pairs is the prompt's. `spec-mtpe-n2-pr33778` over `baseline-pr33778`, geometric mean of per-request ratios: 1.3146 over the 53 prompts at which both reached the cap, 1.4778 over the 44 at which both stopped before it.

Phase M, the new file, Phase H's estimator: MTP over the baseline over the long set's 51 prompts 1.2518, 1.3560, 1.3399, 1.3100 at depths 1 to 4, and over the other 49 1.3203, 1.5195, 1.5793, 1.5887.

## The old file's load pilot past 512 tokens

`results/pilot/iload_20261210_001039` keeps counts and no time. Its response to `dolly10712_creative_writing` (in the long set) ran to 2,048 tokens on each streamed arm. Tokens a step, (n - 1) / (n - 1 - accepted):

| depth | Phase H, tokens 1 to 512 (every block) | the pilot, whole response | the pilot, tokens 513 on, taking its first 512 as Phase H's |
|---|---|---|---|
| 1 | 1.670 | 1.686 | 1.692 |
| 2 | 1.893 | 1.901 | 1.903 |

## Planning variances (Phase M, the new file, by prompt and block)

| key | contrast | P | estimate | s2_prompt | s2_block | s2_resid |
|---|---|---|---|---|---|---|
| ch-1-all | depth 2 against depth 1, the 100 prompts | 100 | 1.1159 | 5.017e-03 | 1.041e-05 | 4.753e-05 |
| ch-1-long | depth 2 against depth 1, the long set | 51 | 1.0832 | 5.670e-03 | 9.042e-06 | 3.786e-05 |
| ch-3-all | depth 2 against depth 3, the 100 prompts | 100 | 0.9873 | 4.457e-03 | 1.135e-05 | 4.088e-05 |
| ch-3-long | depth 2 against depth 3, the long set | 51 | 1.0120 | 4.534e-03 | 1.023e-05 | 3.225e-05 |
| ch-4-all | depth 2 against depth 4, the 100 prompts | 100 | 0.9958 | 1.129e-02 | 7.455e-06 | 4.030e-05 |
| ch-4-long | depth 2 against depth 4, the long set | 51 | 1.0351 | 1.326e-02 | 8.597e-06 | 3.079e-05 |
| pc-1 | depth 1 against the baseline, the 100 prompts | 100 | 1.2849 | 3.025e-03 | 6.975e-06 | 2.663e-05 |
| pcl-1 | depth 1 against the baseline, the long set | 51 | 1.2518 | 3.341e-03 | 6.474e-06 | 2.335e-05 |
| pc-2 | depth 2 against the baseline, the 100 prompts | 100 | 1.4338 | 1.370e-02 | 8.569e-06 | 2.658e-05 |
| pcl-2 | depth 2 against the baseline, the long set | 51 | 1.3560 | 1.544e-02 | 8.196e-06 | 2.250e-05 |
| pc-3 | depth 3 against the baseline, the 100 prompts | 100 | 1.4523 | 2.794e-02 | 9.803e-07 | 2.407e-05 |
| pcl-3 | depth 3 against the baseline, the long set | 51 | 1.3399 | 2.909e-02 | 1.498e-06 | 1.624e-05 |
| pc-4 | depth 4 against the baseline, the 100 prompts | 100 | 1.4399 | 4.192e-02 | 1.179e-06 | 2.336e-05 |
| pcl-4 | depth 4 against the baseline, the long set | 51 | 1.3100 | 4.471e-02 | 1.310e-06 | 1.633e-05 |
| KN | stand-in for the known negative: `spec-mtpe-n2-pr33778-mtp1207` against `spec-mtpe-n2-pr33778`, the same text in every pair | 100 | 1.0350 | 9.402e-04 | 5.950e-06 | 3.733e-05 |
| K | `baseline-pr33778-mtp1207` against `baseline-pr33778` | 100 | 1.0003 | -4.877e-07 | 2.317e-06 | 1.534e-05 |

Negative components are taken as 0. Phase M read responses cut at 512 tokens, not streamed; its terms stand for this run's. Question 2's terms are twice those of the long set's positive control (the upper stand-in) or the same with no prompt term (the lower), as in `analysis/i_predictions.py`.

## Question 1 at 6 blocks

Depth 2 against each alternative, the one-sided 98.33 % upper bound (the upper end of the two-sided 96.67 % interval) against 0.98: the estimate of depth 2 over depth d below which depth 2 is shown more than 2 % slower, and the true ratio at which it is so shown with probability 0.80.

| alternative | set | prompts | standard error | threshold | shown with 0.80 at |
|---|---|---|---|---|---|
| 1 | all | 100 | 0.72 % | 0.9649 | 0.9590 |
| 1 | long | 51 | 1.06 % | 0.9575 | 0.9489 |
| 3 | all | 100 | 0.68 % | 0.9657 | 0.9601 |
| 3 | long | 51 | 0.95 % | 0.9598 | 0.9521 |
| 4 | all | 100 | 1.07 % | 0.9577 | 0.9490 |
| 4 | long | 51 | 1.62 % | 0.9459 | 0.9330 |

## The model's ratios over whole responses

Phase M's requests carried past 512 tokens block by block, the K/V factor on every token past 512 (Phase B: q8_0 decode at 16,384 tokens of context ran at 0.8730 of the rate at 0), then Phase H's estimator.

- a: each arm keeps, past 512 tokens, its own rate on that prompt
- b: past 512 tokens every MTP arm decodes at depth 1's rate (the deeper drafts' margin gone, MTP's gain kept)
- c: past 512 tokens every MTP arm decodes at the baseline's rate (MTP's gain gone)

| comparison | prompts | a | b | c |
|---|---|---|---|---|
| depth 1 over the baseline | 100 | 1.2848 | 1.2848 | 1.1671 |
| depth 2 over the baseline | 100 | 1.4335 | 1.3855 | 1.2533 |
| depth 3 over the baseline | 100 | 1.4521 | 1.4084 | 1.2757 |
| depth 4 over the baseline | 100 | 1.4399 | 1.4159 | 1.2897 |
| depth 2 over depth 1 | 100 | 1.1158 | 1.0784 | 1.0738 |
| depth 2 over depth 1 | 51 | 1.0832 | 1.0189 | 1.0154 |
| depth 2 over depth 3 | 100 | 0.9872 | 0.9837 | 0.9824 |
| depth 2 over depth 3 | 51 | 1.0120 | 1.0035 | 1.0034 |
| depth 2 over depth 4 | 100 | 0.9956 | 0.9785 | 0.9718 |
| depth 2 over depth 4 | 51 | 1.0348 | 1.0069 | 0.9977 |

How likely depth 2 is to be left, at 6 blocks, if a scenario's ratios are the true ones: each estimate normal about its true log ratio with the planning standard error, the two sets' estimates correlated through the long set's prompts (correlation 0.75, 0.71, 0.77 for depths 1, 3 and 4, as `analysis/i_predictions.py` takes it). Depth 2 is left only if an alternative passes, so the chance is at most the sum over the alternatives and at least the largest.

| scenario | depth 1: shown over 100 / long / both | depth 3: shown over 100 / long / both | depth 4: shown over 100 / long / both | left, at most |
|---|---|---|---|---|
| a | 0.000 / 0.000 / 0.000 | 0.001 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 |
| b | 0.000 / 0.000 / 0.000 | 0.003 / 0.000 / 0.000 | 0.022 / 0.000 / 0.000 | 0.000 |
| c | 0.000 / 0.000 / 0.000 | 0.006 / 0.000 / 0.000 | 0.086 / 0.000 / 0.000 | 0.000 |

Each probability below 0.001 is printed so in the revision. None of the scenarios lets a deeper draft gain past 512 tokens. In scenario a, the factor by which an alternative's tokens past 512 would have to run faster than its own Phase M rate for depth 2 over it to reach the threshold:

| alternative | the 100 prompts | the long set |
|---|---|---|
| 1 | 1.4470 (44.7 %) | 1.1826 (18.3 %) |
| 3 | 1.0552 (5.5 %) | 1.0738 (7.4 %) |
| 4 | 1.1038 (10.4 %) | 1.1347 (13.5 %) |

## The rule on patterns of verdicts

`rule` in this script, the reference for `analysis/i_report.py`: each row's verdicts (depth 2 shown more than 2 % slower than the alternative, on the 100 prompts / the long set) and estimates (the alternative over depth 2).

| case | depth 1 | depth 3 | depth 4 | depth |
|---|---|---|---|---|
| nothing shown | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 2 |
| depth 3 on the 100 prompts alone | 1.00 / 1.00 | shown 1.00 / 1.00 | 1.00 / 1.00 | 2 |
| depth 3 on the long set alone | 1.00 / 1.00 | 1.00 / shown 1.00 | 1.00 / 1.00 | 2 |
| depth 1 on the 100 prompts, depth 3 on the long set | shown 1.00 / 1.00 | 1.00 / shown 1.00 | 1.00 / 1.00 | 2 |
| depth 3 on both | 1.00 / 1.00 | shown 1.00 / shown 1.00 | 1.00 / 1.00 | 3 |
| depths 3 and 4 on both, depth 4's smaller estimate 1 % higher | 1.00 / 1.00 | shown 1.06 / shown 1.03 | shown 1.05 / shown 1.04 | 3 |
| depths 3 and 4 on both, depth 4's smaller estimate 3 % higher | 1.00 / 1.00 | shown 1.06 / shown 1.03 | shown 1.07 / shown 1.06 | 4 |
| depths 1 and 3 on both, equal smaller estimates | shown 1.04 / shown 1.03 | shown 1.05 / shown 1.03 | 1.00 / 1.00 | 1 |
| depths 1, 3 and 4 on both at 1.03, 1.04 and 1.06: depth 4 the reference, depth 3 within 2 % of it | shown 1.03 / shown 1.03 | shown 1.04 / shown 1.04 | shown 1.06 / shown 1.06 | 3 |

## The window comparison under the K/V model

Over the long set: median prompt 48 tokens. MTP's gain in a later window over its gain in the first, with Phase M's tokens a step and gain over the long set and nothing else changing with position; the first figure of each range has a step pay for the cache once for each verified position, the second once for the step.

| depth | tokens a step | gain, window 1 | window 2 over 1 | window 3 over 1 |
|---|---|---|---|---|
| 1 | 1.740 | 1.2518 | 0.9980 to 1.0013 | 0.9951 to 1.0031 |
| 2 | 2.228 | 1.3560 | 0.9963 to 1.0018 | 0.9909 to 1.0044 |
| 3 | 2.551 | 1.3399 | 0.9951 to 1.0021 | 0.9879 to 1.0053 |
| 4 | 2.790 | 1.3100 | 0.9940 to 1.0024 | 0.9852 to 1.0060 |

## Precision at 6 blocks

- the known negative's 90 % half-width, blocks only: 0.21 % (KN), 0.13 % (K)
- the positive control's 98.75 % half-widths, depths 1 to 4: 1.44 %, 3.04 %, 4.35 %, 5.35 %
- question 3's 98.75 % half-widths against Phase M's 10 blocks, depths 1 to 4: 0.42 %, 0.46 %, 0.18 %, 0.19 % paired by prompt (2.03 %, 4.32 %, 6.20 %, 7.65 % unpaired)
- question 2's 99.38 % half-widths, lower to upper stand-in: depth 1 0.68 % to 5.79 % with 20 prompts and 0.67 % to 3.35 % with 51; depth 2 0.76 % to 12.85 % with 20 prompts and 0.75 % to 7.29 % with 51; depth 3 0.36 % to 18.03 % with 20 prompts and 0.33 % to 10.13 % with 51; depth 4 0.35 % to 22.82 % with 20 prompts and 0.31 % to 12.70 % with 51
- the model's change in a window (its range's end farther from 1) beyond question 2's half-width with 51 prompts: with the lower stand-in at depth 2 window 3, depth 3 window 2, depth 3 window 3, depth 4 window 2 and depth 4 window 3; with the upper stand-in at none

## Cost

From Phase H's run: an arm-run took 18.1 s beyond its requests and a request 0.116 s beyond its decode. Each arm-run sends the 100 prompts; the non-streamed arm costs what depth 2 does. The lower column has every response stop at 512 tokens.

| design | arms x blocks | requests | lower, h | a, h | b, h | c, h |
|---|---|---|---|---|---|---|
| four arms without the baseline | 4 x 4 | 1,600 | 1.20 | 3.55 | 3.68 | 4.31 |
| five arms (no depth 4) | 5 x 10 | 5,000 | 3.96 | 11.71 | 12.02 | 13.59 |
| six arms (registered) | 6 x 6 | 3,600 | 2.83 | 8.35 | 8.55 | 9.72 |

The registered design is planned at up to about 10 h before the pilot, crashes and retries.

## Levels and thresholds

- known negative 90 %, within 0.99 to 1.01
- positive control 98.75 %, eligible above 1.01
- question 1, one-sided 98.33 % (two-sided 96.67 %), against 0.98; on one set at most 1.67 % for an alternative, at most 5 % over the three
- question 2 99.38 %; question 3 98.75 %, (a) at Phase M's 99 % and one-sided 98.75 %

## Predictions, as registered

1. The known negative holds: its 90 % interval lies within 0.99 to 1.01.
2. Each of the four streamed MTP arms is faster than the baseline over whole responses and eligible.
3. Over whole responses, point estimates rounded to two decimals: over the baseline, depth 1 1.17 to 1.28, depth 2 1.25 to 1.43, depth 3 1.28 to 1.45, depth 4 1.29 to 1.44; depth 2 over depth 1, 3 and 4, 1.07 to 1.12, 0.98 to 0.99, 0.97 to 1.00 over the 100 prompts and 1.02 to 1.08, 1.00 to 1.01, 1.00 to 1.03 over the long set.
4. Depth 2 is not shown more than 2 % slower than depth 1, 3 or 4 on either set, so no alternative passes and the depth stays at 2 (scored on the six verdicts).
5. MTP's gain in windows 2 and 3 against window 1 rounds to 0.99 to 1.01 at each of depths 1 to 4 (scored on the point estimates). Whether a change is shown is not predicted: with the lower stand-in for question 2's terms, over the long set's 51 prompts, the end of the model's range farther from 1 would be shown at depth 2 window 3, depth 3 window 2, depth 3 window 3, depth 4 window 2 and depth 4 window 3, and with the upper stand-in at none.
6. On window 1, depths 1 to 4 over the baseline round to 1.28, 1.43, 1.45, 1.44, as in Phase M; Phase M's verdicts recur; for no depth is window 1 shown to differ from Phase M.

## The revision's units

47 units; `--section` prints them wrapped at 78 columns.
