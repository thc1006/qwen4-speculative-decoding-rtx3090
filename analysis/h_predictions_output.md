# Phase H: predictions and planning figures

Written by `analysis/h_predictions.py`. A derivation, not evidence; every input is named where it is read.

## Inputs

Phase A (`analysis/a_more_a_20261205_144004.md`), share of steps accepting position k, depth 1: 0.798; depth 2: 0.784, 0.376
- depth 1: tokens a step 1.7980, ratio to no speculation 1.3058, step cost 1.380 plain-token times
- depth 2: tokens a step 2.1607, ratio to no speculation 1.3536, step cost 1.600 plain-token times

Phase A's ratios by MT-Bench category (`analysis/a_report_a_20261205_144004.md`, five prompts each), depth 1 / depth 2:
- coding: 1.345 / 1.449; depth 1 over depth 2 0.928
- extraction: 1.380 / 1.508; depth 1 over depth 2 0.915
- humanities: 1.227 / 1.209; depth 1 over depth 2 1.015
- math: 1.395 / 1.514; depth 1 over depth 2 0.921
- reasoning: 1.297 / 1.345; depth 1 over depth 2 0.964
- roleplay: 1.248 / 1.227; depth 1 over depth 2 1.017
- stem: 1.310 / 1.361; depth 1 over depth 2 0.963
- writing: 1.255 / 1.255; depth 1 over depth 2 1.000

Phase G at 1,024 tokens, stock clocks (`analysis/g_report_g1_20261208_110258.md`, `analysis/g_more_g1_20261208_110258.md`): ratio to no speculation 1.3236 and 1.4096, tokens a step 1.848 and 2.277; a plain token 8.199 ms.

#33723 BF16, per-stream: q = 96.7, 60.2, 22.8 %; their mean 59.9 %, stated average 59.9 %
#33723 BF16, global: q = 96.7, 62.6, 27.6 %; their mean 62.3 %, stated average 62.3 %
#33723 copy-edit: q_1 61.4 -> 70.2 %, q_2 23.5 -> 29.5 %; with q_0 unchanged, +0.148 accepted tokens a round
#33778 at depth 3, mixed chat: acceptance 46.0 -> 47.5 %, +0.045 accepted tokens a step
#33778 at depth 3, code copy/edit: acceptance 66.8 -> 73.2 %, +0.192 accepted tokens a step

## The #33778 effect, tau'(N) / tau(N), step cost unchanged

Depth 1: q_0 is the same in #33723's BF16 table (96.7 % of 123 rounds), so the model's effect is 1.0000. One round more or fewer at position 0, a relative 0.0084 of q_0, applied to Phase A's q_0 of 0.798, moves tau(1) by +/-0.37 %.

Depth 2, applied to Phase A's q_1 of 0.376 (tau(2) = 2.1600):
- a: BF16 trajectory, q_1 x 1.0399: 1.0069
- b: C++ copy-edit, q_1 x 1.1433: 1.0249
- c: #33778's mixed chat at depth 3, +0.045 a step, position 1's share as in BF16 (0.333): 1.0069
- c: #33778's mixed chat at depth 3, +0.045 a step, position 1's share as in copy-edit (0.595): 1.0124
- range: 1.0069 to 1.0249

Not in the range: #33778's code copy/edit gain, +0.192 a step at depth 3, would give 1.0296 to 1.0529 as an absolute change on Phase A's q_1; it starts from an acceptance of 66.8 % at depth 3, against Phase A's 42.7 %, and none of these prompts asks for a copy with edits.

## Each arm's ratio to no speculation

Phase A's category means bound the stock arms: a set of new kinds of prompt is taken to fall inside the range MT-Bench's eight categories span. The #33778 arms are the stock range times the effect's range. Measured with the clock offsets; ratios are assumed to carry over to stock clocks, as in Phase G.

| arm | at Phase A's ratio | range |
|---|---|---|
| `spec-mtpe-n1` | 1.3058 | 1.2270 to 1.3950 |
| `spec-mtpe-n2` | 1.3536 | 1.2090 to 1.5140 |
| `spec-mtpe-n1-pr33778` | 1.3058 | 1.2270 to 1.3950 |
| `spec-mtpe-n2-pr33778` | 1.3630 to 1.3874 | 1.2174 to 1.5518 |

## Planning variances (Phases A, A2, E)

| key | contrast | run | P | B | estimate | s2_prompt | s2_block | s2_resid |
|---|---|---|---|---|---|---|---|---|
| K | the two baselines: baseline-b against baseline | a_20261205_144004 | 40 | 5 | 0.9999 | -5.601e-07 | 7.266e-06 | 1.808e-05 |
| K | the two baselines: baseline-b against baseline | a2_20261206_172812 | 40 | 6 | 1.0005 | 1.284e-06 | 3.341e-06 | 1.425e-05 |
| K | the two baselines: baseline-b against baseline | e1_20261207_065552 | 40 | 10 | 0.9997 | 3.309e-07 | 6.175e-06 | 1.733e-05 |
| PC1 | depth 1 against no speculation | a_20261205_144004 | 40 | 5 | 1.3061 | 2.629e-03 | 9.176e-06 | 2.516e-05 |
| PC1 | depth 1 against no speculation | a2_20261206_172812 | 40 | 6 | 1.3054 | 2.645e-03 | 4.274e-06 | 2.147e-05 |
| PC1 | depth 1 against no speculation | e1_20261207_065552 | 40 | 10 | 1.3067 | 2.581e-03 | 1.269e-05 | 2.654e-05 |
| PC2 | depth 2 against no speculation | a_20261205_144004 | 40 | 4 | 1.3532 | 9.546e-03 | 4.012e-06 | 2.617e-05 |
| PC2 | depth 2 against no speculation | a2_20261206_172812 | 40 | 5 | 1.3541 | 9.724e-03 | 9.236e-06 | 2.445e-05 |
| PC2 | depth 2 against no speculation | e1_20261207_065552 | 40 | 9 | 1.3531 | 9.572e-03 | 4.922e-06 | 2.740e-05 |
| S1 | two MTP arms whose drafts differ by depth: depth 2 against depth 1 | a_20261205_144004 | 40 | 5 | 1.0367 | 2.868e-03 | 5.907e-06 | 3.550e-05 |
| S1 | two MTP arms whose drafts differ by depth: depth 2 against depth 1 | a2_20261206_172812 | 40 | 5 | 1.0366 | 2.977e-03 | 1.518e-05 | 2.120e-05 |
| S1 | two MTP arms whose drafts differ by depth: depth 2 against depth 1 | e1_20261207_065552 | 40 | 9 | 1.0355 | 2.942e-03 | 1.533e-05 | 3.890e-05 |
| S1tau | the same, tokens a step | a_20261205_144004 | 40 | 5 | 1.2147 | 3.228e-03 | -1.758e-21 | 1.971e-06 |
| S1tau | the same, tokens a step | a2_20261206_172812 | 40 | 5 | 1.2146 | 3.205e-03 | 1.800e-22 | 8.706e-07 |
| S1tau | the same, tokens a step | e1_20261207_065552 | 40 | 9 | 1.2147 | 3.220e-03 | -7.412e-22 | 7.149e-07 |
| S2 | two MTP arms of one depth whose drafts differ: spec-mtpe-n2-p30 against spec-mtpe-n2 (E) | e1_20261207_065552 | 40 | 8 | 0.9075 | 2.019e-03 | 6.234e-06 | 5.234e-05 |
| S2tau | the same, tokens a step | e1_20261207_065552 | 40 | 8 | 0.9894 | 7.911e-04 | 0.000e+00 | 0.000e+00 |

The planning components are each key's mean over its runs, negative ones taken as 0. S1 stands for the #33778 comparisons at their largest, S2 for a change of drafts at one depth; nothing in this repository has measured two MTP arms of one depth that differ only in the head. The #33778 effect on the decode rate is taken against each build's own baseline, a difference in differences; its terms are S1's or S2's with the two baselines' (K's) added: S1d: s2_prompt 2.930e-03, s2_block 1.773e-05, s2_resid 4.842e-05; S2d: s2_prompt 2.019e-03, s2_block 1.183e-05, s2_resid 6.889e-05.

## Precision by design (P prompts, B blocks)

Half-widths of the registered intervals and the effect each detects with probability 0.80 (two-sided, at the interval's level), in per cent of the ratio.

| P | B | known negative, 90 %, blocks only | positive control 98.75 %, depth 1 / 2 | #33778 rate, difference in differences, 97.5 %, S1 / S2 | detected, S1 / S2 | #33778 tokens a step, arm against arm, 97.5 %, S1 / S2 | detected, S1 / S2 | depth 1 against 2, one-sided 97.5 % bound above the estimate |
|---|---|---|---|---|---|---|---|---|
| 40 | 6 | 0.20 % | 2.16 % / 4.15 % | 2.06 % / 1.71 % | 2.82 % / 2.34 % | 2.11 % / 1.04 % | 2.90 % / 1.43 % | 1.77 % |
| 60 | 6 | 0.20 % | 1.74 % / 3.33 % | 1.67 % / 1.39 % | 2.29 % / 1.90 % | 1.70 % / 0.84 % | 2.33 % / 1.15 % | 1.44 % |
| 80 | 6 | 0.20 % | 1.51 % / 2.85 % | 1.45 % / 1.20 % | 1.99 % / 1.65 % | 1.46 % / 0.72 % | 2.01 % / 0.99 % | 1.25 % |
| 100 | 6 | 0.20 % | 1.35 % / 2.54 % | 1.30 % / 1.08 % | 1.79 % / 1.49 % | 1.30 % / 0.64 % | 1.79 % / 0.88 % | 1.12 % |
| 120 | 6 | 0.20 % | 1.23 % / 2.31 % | 1.20 % / 1.00 % | 1.65 % / 1.37 % | 1.18 % / 0.58 % | 1.63 % / 0.80 % | 1.02 % |
| 40 | 12 | 0.13 % | 2.15 % / 4.15 % | 2.04 % / 1.69 % | 2.79 % / 2.31 % | 2.11 % / 1.04 % | 2.90 % / 1.43 % | 1.76 % |
| 60 | 12 | 0.13 % | 1.73 % / 3.32 % | 1.64 % / 1.36 % | 2.26 % / 1.87 % | 1.70 % / 0.84 % | 2.33 % / 1.15 % | 1.42 % |
| 80 | 12 | 0.12 % | 1.49 % / 2.85 % | 1.42 % / 1.18 % | 1.95 % / 1.62 % | 1.46 % / 0.72 % | 2.01 % / 0.99 % | 1.23 % |
| 100 | 12 | 0.12 % | 1.33 % / 2.53 % | 1.27 % / 1.05 % | 1.75 % / 1.45 % | 1.30 % / 0.64 % | 1.79 % / 0.88 % | 1.10 % |
| 120 | 12 | 0.12 % | 1.21 % / 2.30 % | 1.16 % / 0.96 % | 1.60 % / 1.33 % | 1.18 % / 0.58 % | 1.63 % / 0.80 % | 1.00 % |

The design: P = 100 (`bench/prompts/h_prompts.jsonl`: 100 prompts of 10 kinds), B = 6. Depth 1 is shown more than 2 % slower than depth 2 when its point estimate is below about 0.9692 (S1's precision).

## The choice of depth, Phase A's rule

- depth 1 over depth 2, Phase A: 0.9647; Phase G at 1,024: 0.9390; MT-Bench categories 0.915 to 1.017
- on the #33778 build, Phase A's divided by the effect at depth 2: 0.9412 to 0.9580
- shown more than 2 % slower at P = 100, B = 6 below about 0.9692: Phase A's value is below it, Phase G's is

## Predictions, as registered

Ranges are of point estimates rounded to two decimals, half up (analysis/d_report.py's round2).

1. The two baselines' ratio has a 90 % interval inside 0.99 to 1.01 (half-width about 0.20 % at this design).
2. Every MTP arm is faster than its own build's baseline (98.75 % interval above 1).
3. Each arm's ratio to its own build's baseline rounds to: `spec-mtpe-n1` 1.23 to 1.40; `spec-mtpe-n2` 1.21 to 1.51; `spec-mtpe-n1-pr33778` 1.23 to 1.40; `spec-mtpe-n2-pr33778` 1.22 to 1.55.
4. #33778 at depth 1: tokens a step and the #33778 effect on the decode rate round to 0.99 to 1.01 (model 1.0000; a relative change of 0.0084 in q_0, one round more or fewer at position 0 in #33723's table, would move tau by 0.37 %).
5. #33778 at depth 2: tokens a step and the #33778 effect on the decode rate round to 1.01 to 1.02 (model 1.0069 to 1.0249).
6. On each build depth 1 is shown more than 2 % slower than depth 2 (the choice's one-sided 97.5 % upper bound lies below 0.98), so that Phase A's rule chooses depth 2 where depth 2 is eligible; it is scored on the choice alone. The model puts depth 1 over depth 2 at 0.9647 on the stock build and 0.9412 to 0.9580 on the #33778 build, against about 0.9692 at this design's precision (S1).

## Cost

Every response taken as 512 tokens at Phase G's 1,024-level rates (a plain token 8.199 ms; ratios 1.3236, 1.4096), prompt processing left out, 30 s an arm-run: a request 4.20, 3.17 and 2.98 s; a block of six arm-runs 37.5 min; 6 blocks 3.75 h, 3,600 requests, before crashes and retries.
