# Phase J: predictions and planning figures

Written by `analysis/j2_predictions.py`. A derivation, not evidence; every input is named where it is read. `--section` prints PREREGISTRATION.md's Phase J section that these figures support.

## Inputs from Phase G

`results/g1_20261208_110258`: -c 114,688, 6 blocks, every request of `baseline`, `spec-mtpe-n1`, `spec-mtpe-n2` at 1,024, 65,536 and 113,664 tokens counted, no cell left out, each arm's length for a (document, level) cell at 65,536 and 113,664 the same in every block.

`bench/g_prompts_manifest_114688.json`: sha256 b1981537e38a28e5c5e7bad220ca62019a6a6f49ee77b31db901f4026c2f0e34; prompt tokens with thinking on:

| level | b1 | c1 | b2 | c2 | b3 | c3 | b4 | c4 |
|---|---|---|---|---|---|---|---|---|
| 65,536 | 65,532 | 65,529 | 65,505 | 65,526 | 65,410 | 65,534 | 65,410 | 65,524 |
| 113,664 | 113,539 | 113,656 | 113,656 | 113,638 | 113,607 | 113,659 | 112,916 | 113,656 |

Each arm-run's order: Phase G's 32 requests with those at 1,024 and 16,384 left out, 16 requests: `g_b1_113664`, `g_b1_65536`, `g_c1_65536`, `g_c1_113664`, `g_b2_65536`, `g_b2_113664`, `g_c2_113664`, `g_c2_65536`, `g_b3_65536`, `g_b3_113664`, `g_c3_113664`, `g_c3_65536`, `g_b4_113664`, `g_b4_65536`, `g_c4_65536`, `g_c4_113664`.
- books: 65,536 first in 2, 113,664 first in 2
- code: 65,536 first in 2, 113,664 first in 2

The longest prompt leaves 1,029 cells of -c 114,688 for the response.

The model files (`docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json`, each checked against Phase M's section): `models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, sha256 `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`, 20,516,282,464 bytes; `models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, sha256 `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`, 20,516,282,464 bytes; `models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`, 11,520,258,240 bytes.

## How many tokens the responses produce at long context

Tokens each Phase G arm generated, the same in every block, and k, the fewest of the three: the length every response reaches, over which the run reads each arm's rate.

| level | document | `baseline` | `spec-mtpe-n1` | `spec-mtpe-n2` | k | tokens cut, most |
|---|---|---|---|---|---|---|
| 65,536 | b1 | 75 | 79 | 80 | 75 | 5 (6.2 %) |
| 65,536 | c1 | 512 | 512 | 512 | 512 | 0 (0.0 %) |
| 65,536 | b2 | 299 | 290 | 293 | 290 | 9 (3.0 %) |
| 65,536 | c2 | 512 | 512 | 512 | 512 | 0 (0.0 %) |
| 65,536 | b3 | 251 | 249 | 268 | 249 | 19 (7.1 %) |
| 65,536 | c3 | 512 | 512 | 512 | 512 | 0 (0.0 %) |
| 65,536 | b4 | 341 | 266 | 270 | 266 | 75 (22.0 %) |
| 65,536 | c4 | 512 | 512 | 512 | 512 | 0 (0.0 %) |
| 113,664 | b1 | 162 | 164 | 165 | 162 | 3 (1.8 %) |
| 113,664 | c1 | 512 | 512 | 512 | 512 | 0 (0.0 %) |
| 113,664 | b2 | 290 | 320 | 288 | 288 | 32 (10.0 %) |
| 113,664 | c2 | 512 | 512 | 512 | 512 | 0 (0.0 %) |
| 113,664 | b3 | 221 | 230 | 217 | 217 | 13 (5.7 %) |
| 113,664 | c3 | 512 | 512 | 512 | 512 | 0 (0.0 %) |
| 113,664 | b4 | 379 | 385 | 365 | 365 | 20 (5.2 %) |
| 113,664 | c4 | 512 | 512 | 512 | 512 | 0 (0.0 %) |

Every code response reached the 512-token cap; the book responses stopped at 75 to 385 tokens, and k at the book cells is 75 to 365. The window holds 2,928 tokens an arm-run at 65,536 (69.9 % of them in the four code cells) and 3,080 tokens an arm-run at 113,664 (66.5 % of them in the four code cells), and leaves out 1.6 % of a response's tokens on average and 22.0 % at most. A reading over the cells whose every response reached 512 tokens keeps 4 documents at 65,536 and 4 documents at 113,664, fewer than the 6 a level needs. Cut 16 tokens earlier, at k - 16, no window would hold a response's end: 59 to 349 at the book cells. Cells whose k is below 0.75 of the median length of their three responses: none.

## What the window changes, from Phase G's requests

Phase G's estimator on its own requests, whole responses against the first k tokens, each request's decode time taken as even over its tokens 2 to n (point estimates):

| level | comparison | whole responses | first k tokens |
|---|---|---|---|
| 65,536 | depth 1 over no speculation | 1.3181 | 1.3181 |
| 65,536 | depth 2 over no speculation | 1.3884 | 1.3885 |
| 65,536 | depth 1 over depth 2 | 0.9494 | 0.9493 |
| 113,664 | depth 1 over no speculation | 1.3107 | 1.3108 |
| 113,664 | depth 2 over no speculation | 1.3641 | 1.3641 |
| 113,664 | depth 1 over depth 2 | 0.9608 | 0.9609 |

The window moves a comparison by at most 0.01 % when the rate is even along a response; how the rate runs along a response at long context has not been measured.

## Phase G's choice and depth 2's margin by level

- 65,536: depth 1 over depth 2 0.9494, one-sided 97.5 % upper bound 0.9703
- 113,664: depth 1 over depth 2 0.9608, one-sided 97.5 % upper bound 0.9838
- depth 2 over depth 1: 1.0650 at 1,024, 1.0533 at 65,536, 1.0408 at 113,664

## Phase M's gains on short prompts and Phase G's change with the level

`results/m1_20261210_164550`, 100 prompts, 10 blocks: each arm over its own file's baseline (Phase H's estimator's point estimate).

| depth | old file | new file | new over old (the head) |
|---|---|---|---|
| 1 | 1.3021 | 1.2849 | 0.9868 |
| 2 | 1.3857 | 1.4338 | 1.0348 |
| 3 | 1.3016 | 1.4523 | 1.1157 |

On short prompts the old file at depth 1 over the new file at depth 2: 0.9081. Phase M's known negative, the new file's baseline over the old one's: 1.0003 (0.9994 to 1.0012, 90 %).

Phase G (`results/g1_20261208_110258`, the stock build, the old file): each depth's gain over no speculation at the level over its gain at 1,024 tokens (e), whole responses; depth 3, which Phase G did not run, carried on linearly in the depth, in logs (e3 = e2 squared over e1):

| level | depth 1 | depth 2 | depth 3 |
|---|---|---|---|
| 65,536 | 0.9959 | 0.9850 | 0.9742 |
| 113,664 | 0.9902 | 0.9677 | 0.9457 |

Phase H's #33778 effect (`analysis/h_report_h1_20261209_021336.md`), on short prompts: depth 1 0.9966, depth 2 1.0116.

Five scenarios:

- a: Phase G's ratios on these documents, each depth's times Phase H's #33778 effect at that depth and, on the new file, Phase M's head effect at that depth
- b: as a, with the new head's effect gone at long context
- c: as b, with #33778's effects gone too: Phase G's ratios as measured on the stock build
- d: each arm's gain over its file's baseline on Phase M's short prompts, changed from 1,024 tokens to the level as Phase G's arm of the same depth changed
- e: as d, with the new head's change gone

The scenarios' ratios over the window on Phase G's requests (each arm read on its Phase G counterpart's requests: `baseline` for no speculation, `spec-mtpe-n1` at depth 1, `spec-mtpe-n2` at depths 2 and 3):

| level | comparison | a | b | c | d | e |
|---|---|---|---|---|---|---|
| 65,536 | the old file at depth 1 over no speculation | 1.3136 | 1.3136 | 1.3181 | 1.2967 | 1.2967 |
| 65,536 | the new file at depth 1 over no speculation | 1.2963 | 1.3136 | 1.3181 | 1.2797 | 1.2967 |
| 65,536 | the new file at depth 2 over no speculation | 1.4534 | 1.4046 | 1.3885 | 1.4123 | 1.3648 |
| 65,536 | the new file at depth 3 over no speculation | 1.4560 | 1.3050 | 1.2900 | 1.4148 | 1.2680 |
| 65,536 | the old file at depth 1 over the new file at depth 2 | 0.9038 | 0.9352 | 0.9493 | 0.9182 | 0.9501 |
| 65,536 | the old file at depth 1 over the new file at depth 3 | 0.9022 | 1.0066 | 1.0218 | 0.9166 | 1.0226 |
| 65,536 | the new file at depth 1 over the old file at depth 1 | 0.9868 | 1.0000 | 1.0000 | 0.9868 | 1.0000 |
| 113,664 | the old file at depth 1 over no speculation | 1.3063 | 1.3063 | 1.3108 | 1.2894 | 1.2894 |
| 113,664 | the new file at depth 1 over no speculation | 1.2891 | 1.3063 | 1.3108 | 1.2724 | 1.2894 |
| 113,664 | the new file at depth 2 over no speculation | 1.4279 | 1.3799 | 1.3641 | 1.3875 | 1.3409 |
| 113,664 | the new file at depth 3 over no speculation | 1.4134 | 1.2668 | 1.2523 | 1.3735 | 1.2310 |
| 113,664 | the old file at depth 1 over the new file at depth 2 | 0.9149 | 0.9467 | 0.9609 | 0.9293 | 0.9616 |
| 113,664 | the old file at depth 1 over the new file at depth 3 | 0.9242 | 1.0312 | 1.0467 | 0.9388 | 1.0474 |
| 113,664 | the new file at depth 1 over the old file at depth 1 | 0.9868 | 1.0000 | 1.0000 | 0.9868 | 1.0000 |

## Planning variances

| key | level | contrast | units | B | estimate | s2_unit | s2_block | s2_resid |
|---|---|---|---|---|---|---|---|---|
| CH2 | 65,536 | Phase G, depth 1 against depth 2 (stands for the old file at depth 1 against the new at 2) | 8 | 6 | 0.9494 | 6.619e-04 | 2.712e-06 | 7.596e-05 |
| CH3 | 65,536 | the old file at depth 1 against the new at 3: CH2's terms times the factor below | 8 | 6 | - | 1.828e-03 | 7.489e-06 | 2.098e-04 |
| PC1 | 65,536 | Phase G, depth 1 against no speculation | 8 | 6 | 1.3181 | 3.644e-04 | 6.991e-07 | 4.445e-05 |
| PC2 | 65,536 | Phase G, depth 2 against no speculation | 8 | 6 | 1.3884 | 1.104e-03 | -1.086e-06 | 2.909e-05 |
| PC3 | 65,536 | the new file at depth 3 against no speculation: PC2's terms times the factor below | 8 | 6 | - | 2.238e-03 | -2.202e-06 | 5.898e-05 |
| CH2 | 113,664 | Phase G, depth 1 against depth 2 (stands for the old file at depth 1 against the new at 2) | 8 | 6 | 0.9608 | 7.774e-04 | 1.692e-05 | 9.259e-05 |
| CH3 | 113,664 | the old file at depth 1 against the new at 3: CH2's terms times the factor below | 8 | 6 | - | 2.147e-03 | 4.673e-05 | 2.557e-04 |
| PC1 | 113,664 | Phase G, depth 1 against no speculation | 8 | 6 | 1.3107 | 7.580e-04 | 9.042e-06 | 3.686e-05 |
| PC2 | 113,664 | Phase G, depth 2 against no speculation | 8 | 6 | 1.3641 | 1.358e-03 | 1.513e-06 | 3.917e-05 |
| PC3 | 113,664 | the new file at depth 3 against no speculation: PC2's terms times the factor below | 8 | 6 | - | 2.754e-03 | 3.069e-06 | 7.942e-05 |
| N2 | both | `spec-mtpe-n2`'s own log rate, the 16 cells as units | 16 | 6 | - | 2.533e-03 | 3.526e-06 | 2.570e-05 |
| H1 | - | Phase M, `spec-mtpe-n1-pr33778-mtp1207` against `spec-mtpe-n1-pr33778`, by prompt | 100 | 10 | 0.9871 | 2.335e-04 | 8.076e-06 | 3.268e-05 |

Negative components are taken as 0. Scaling to depth 3, from Phase M's terms on short prompts at 10 blocks: the old file at depth 1 against the new at 3 over the same against the new at 2, planning variance 2.762 times; the new file at depth 3 against its baseline over depth 2's, 2.027 times. The known negative's stand-in takes twice N2's block and residual terms, two arm-runs of one server, and no document term. Question 2's stand-in takes Phase M's terms of the new head against the old at depth 1 (the same text in every pair there), its prompt term standing for the document term, with 8 documents.

## Precision and the choice at 6 blocks

The old file at depth 1 against each candidate, its one-sided 97.5 % upper bound (the upper end of the two-sided 95 % interval) against 0.98: the estimate below which it is shown more than 2 % slower, and the true ratio at which it is so shown with probability 0.80, with documents drawn anew and with Phase G's documents (below).

| candidate | level | standard error | threshold | shown with 0.80 at, anew | at, Phase G's documents |
|---|---|---|---|---|---|
| the new file at depth 2 | 65,536 | 0.93 % | 0.9589 | 0.9514 | 0.9573 |
| the new file at depth 2 | 113,664 | 1.02 % | 0.9571 | 0.9489 | 0.9546 |
| the new file at depth 3 | 65,536 | 1.54 % | 0.9452 | 0.9330 | 0.9425 |
| the new file at depth 3 | 113,664 | 1.69 % | 0.9422 | 0.9288 | 0.9381 |

- the known negative's 90 % half-width, blocks only, over the 16 cells: 0.26 %
- the positive control's 99.17 % half-widths, the old file at depth 1 2.50 % and 3.60 %; the new file at depth 2 4.37 % and 4.86 %; the new file at depth 3 6.28 % and 6.99 % at 65,536 and 113,664; eligible at a level when the estimate is above about the old file at depth 1 1.0352 and 1.0464; the new file at depth 2 1.0541 and 1.0591; the new file at depth 3 1.0734 and 1.0806
- question 2's 97.5 % half-width 1.57 %, detecting 2.08 % with probability 0.80

Blocks buy little: at 6 blocks and at 12, the bound of the old file at depth 1 against the new at depth 2 at 113,664 lies 2.40 % and 2.38 % above its estimate.

How likely each candidate is to pass (the old file at depth 1 shown more than 2 % slower at both levels), at 6 blocks, if a scenario's ratios are the true ones. The bound is the one the run computes, its document term included. Documents drawn anew: normal about the scenario's log ratio with the planning standard error, the two levels taken as independent. Phase G's documents (registered): the same eight documents, whose terms Phase G's run has realised, so the estimate departs from the scenario's ratio only by this run's and Phase G's block and residual terms, and by a cell-by-session term no run has measured, taken as 0; the last column gives it 1 % a document in each session, an assumed figure.

| scenario | candidate | anew: 65,536 / 113,664 / both | Phase G's documents: 65,536 / 113,664 / both | both, cell-by-session 1 % |
|---|---|---|---|---|
| a | the new file at depth 2 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 |
| a | the new file at depth 3 | 0.999 / 0.872 / 0.871 | 1.000 / 1.000 / 1.000 | 0.996 |
| b | the new file at depth 2 | 0.996 / 0.858 / 0.855 | 1.000 / 1.000 / 1.000 | 0.969 |
| b | the new file at depth 3 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 |
| c | the new file at depth 2 | 0.860 / 0.347 / 0.299 | 1.000 / 0.097 / 0.097 | 0.240 |
| c | the new file at depth 3 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 |
| d | the new file at depth 2 | 1.000 / 0.998 / 0.998 | 1.000 / 1.000 / 1.000 | 1.000 |
| d | the new file at depth 3 | 0.977 / 0.585 / 0.571 | 1.000 / 0.760 / 0.760 | 0.693 |
| e | the new file at depth 2 | 0.839 / 0.323 / 0.271 | 1.000 / 0.064 / 0.064 | 0.203 |
| e | the new file at depth 3 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 |

The rule on the scenarios' ratios taken as the estimates: a, the new file at depth 2; b, the new file at depth 2; c, the old file at depth 1; d, the new file at depth 2; e, the old file at depth 1.

The two candidates' estimates at a level share the old file at depth 1's requests. From Phase M's terms of the old file at depth 1 against the new at 2 and at 3 and of the new at 2 against 3, planned at 8 documents and 6 blocks, their correlation is 0.876 with the documents drawn anew (0.878 from the document term alone) and 0.101 from this run's block and residual terms; with Phase G's documents the scenario reads both candidates on Phase G's same depth-2 requests, so Phase G's half of the spread is shared whole, giving 0.551 at 65,536 and 0.551 at 113,664.

How likely question 1 and the rule are to give each setting, every comparison judged, every arm eligible and none failing the crash rule: the chance that both candidates pass, the product over the levels of the two candidates' bivariate normal with the correlation above, is split between them by the share the rule gives each in the draws of a simulation (20,000 draws, seed 20261223) in which both pass; a candidate is the rule's when it passes alone or is so given, and the old file at depth 1 when neither passes. The three exclude each other and sum to 1. Phase G's documents / drawn anew:

| scenario | the old file at depth 1 | the new file at depth 2 | the new file at depth 3 |
|---|---|---|---|
| a | 0.000 / 0.000 | 1.000 / 1.000 | 0.000 / 0.000 |
| b | 0.000 / 0.145 | 1.000 / 0.855 | 0.000 / 0.000 |
| c | 0.903 / 0.701 | 0.097 / 0.299 | 0.000 / 0.000 |
| d | 0.000 / 0.002 | 1.000 / 0.998 | 0.000 / 0.000 |
| e | 0.936 / 0.729 | 0.064 / 0.271 | 0.000 / 0.000 |

In a, the smaller estimates over the old file at depth 1: depth 2 1.0931, depth 3 1.0820, 0.9899 of depth 2's; depth 3 would be chosen only above 1.0931 / 0.98 = 1.1154.

Question 2 shows the new file at depth 1 slower at a level with probability 0.34 if its true ratio there is Phase M's head at depth 1, 0.9868.

## The rule on patterns of verdicts

`rule` in this script, the reference for the report: each row's verdicts (the old file at depth 1 shown more than 2 % slower than the candidate, at 65,536 / 113,664) and estimates (the candidate over the old file at depth 1).

| case | the new file at depth 2 | the new file at depth 3 | setting |
|---|---|---|---|
| nothing shown | 1.00 / 1.00 | 1.00 / 1.00 | the old file at depth 1 |
| depth 2 at 65,536 alone | shown 1.00 / 1.00 | 1.00 / 1.00 | the old file at depth 1 |
| depth 2 at 65,536, depth 3 at 113,664 | shown 1.00 / 1.00 | 1.00 / shown 1.00 | the old file at depth 1 |
| depth 2 at both | shown 1.00 / shown 1.00 | 1.00 / 1.00 | the new file at depth 2 |
| depth 3 at both | 1.00 / 1.00 | shown 1.00 / shown 1.00 | the new file at depth 3 |
| both at both, depth 3's smaller estimate 1 % higher | shown 1.08 / shown 1.06 | shown 1.09 / shown 1.07 | the new file at depth 2 |
| both at both, depth 3's smaller estimate 3 % higher | shown 1.08 / shown 1.06 | shown 1.11 / shown 1.09 | the new file at depth 3 |

## Memory at -c 114,688

CUDA reports 24,123 MiB (`results/a_20261205_144004/sq1/server_logs/spec-mtpe-n2__rep1.log`); the margin of 512 MiB allows a peak of 23,611. Phase G's last load pilot (`results/pilot/gload_20261208_101610`, `load_pilot.peak_mib`): `baseline` 22,183, `spec-mtpe-n1` 23,401, `spec-mtpe-n2` 23,403. Phase G's run (`results/g1_20261208_110258/telemetry.csv`, 10,171 samples): at most 23,403. Phase M's load pilot (`results/pilot/mload_20261210_161733`, -c 16384, q8_0): `baseline-pr33778` 19,457, `baseline-pr33778-mtp1207` 19,457, `spec-mtpe-n1-pr33778` 20,255, `spec-mtpe-n1-pr33778-mtp1207` 20,255, `spec-mtpe-n2-pr33778` 20,257, `spec-mtpe-n2-pr33778-mtp1207` 20,257, `spec-mtpe-n3-pr33778` 20,257, `spec-mtpe-n3-pr33778-mtp1207` 20,257, `spec-mtpe-n4-pr33778-mtp1207` 20,259, `spec-mtpe-n5-pr33778-mtp1207` 20,261.

In Phase M's pilot the two files peaked alike at each depth, and depth 3 at depth 2's peak. Taking this run's arms at Phase G's peaks, the MTP arms would peak near 23,403 MiB, 208 under the 23,611 allowed, and the baseline at 22,183.

## The memory fallback: -c 106,496, top level 105,472

Phase G's three load pilots, `load_pilot.peak_mib` (MiB):

| -c | pilot | `baseline` | `spec-mtpe-n1` | `spec-mtpe-n2` |
|---|---|---|---|---|
| 131,072 | `results/pilot/gload_20261208_074549` | 22,613 | 23,901 | 23,903 |
| 122,880 | `results/pilot/gload_20261208_094721` | 22,397 | 23,649 | 23,651 |
| 114,688 | `results/pilot/gload_20261208_101610` | 22,183 | 23,401 | 23,403 |

Over those contexts each 8,192 cells of -c moved the peak by `baseline` 215.0, `spec-mtpe-n1` 250.0, `spec-mtpe-n2` 250.0 MiB on average; carried on to -c 106,496, the MTP arms near 23,153 MiB, 458 under the 23,611 allowed.

`bench/g_prompts_manifest_106496.json`: sha256 aefc3ff1ee51dc12d5758adde1bac461d28f08d778721e45b976e069c61e0502, levels 1,024, 16,384, 65,536, 105,472; its 24 prompts below the top level are `bench/g_prompts_manifest_114688.json`'s, entry for entry. At 105,472 the prompts hold 105,287 to 105,471 tokens with thinking on; partial pieces of 150 to 340 tokens: book-daniel-deronda 299.

## Request times and the hang

| level | limit, s (Phase G's) | longest prompt time, s, pilot / run | slowest request, s, run | limit over slowest |
|---|---|---|---|---|
| 65,536 | 180 | 18.9 / 19.7 | 23.4 | 7.7 |
| 113,664 | 300 | 35.1 / 35.4 | 39.3 | 7.6 |

Mean prompt time, ms: 65,536: `baseline` 17,667, `spec-mtpe-n1` 19,330, `spec-mtpe-n2` 19,304; 113,664: `baseline` 31,472, `spec-mtpe-n1` 34,567, `spec-mtpe-n2` 34,535.

## Cost

From Phase G's run: an arm-run took 19.3 s beyond its requests (18 arm-runs). Phase M, which alternated the two files over its 100 arm-runs, took 18.0 s, and Phase H, one file, 18.1 s: alternating the files added nothing measurable. Mean request wall time, s:

| arm | 65,536 | 113,664 |
|---|---|---|
| `baseline` | 21.1 | 35.3 |
| `spec-mtpe-n1` | 21.9 | 37.5 |
| `spec-mtpe-n2` | 21.8 | 37.3 |

An arm-run sends 16 requests: `baseline-pr33778-mtp1207` 7.8 min, `spec-mtpe-n1-pr33778` 8.2 min, `spec-mtpe-n1-pr33778-mtp1207` 8.2 min, `spec-mtpe-n2-pr33778-mtp1207` 8.2 min, `spec-mtpe-n3-pr33778-mtp1207` 8.2 min, `spec-mtpe-n2-pr33778-mtp1207-nostream` 8.2 min (each arm at its Phase G counterpart's times; streaming taken as costing nothing).

| design | arms | blocks | requests | hours | choice's bound above its estimate at 113,664 | known negative | loses |
|---|---|---|---|---|---|---|---|
| a | 5 | 10 | 800 | 6.78 | 2.38 % | 0.19 % | the new head at depth 1 |
| b | 4 | 4 | 256 | 2.17 | 2.42 % | none | the known negative and the new head at depth 1 |
| b8 | 4 | 8 | 512 | 4.33 | 2.39 % | none | the known negative and the new head at depth 1 |
| c | 6 | 6 | 576 | 4.89 | 2.40 % | 0.26 % | nothing the decision uses |

The registered design (c): 6 arms, one 6 x 6 Williams square, 6 blocks, 576 requests, 4.89 h before the pilot, crashes and retries. The load pilot (b1 at 65,536, b1 at 113,664, c1 at 113,664, b1 at 65,536, each arm once): about 13.1 min. The square ran 2.82 h in Phase G against the 3.30 h of its pilot's cost line.

## Levels and thresholds

- known negative 90 %, within 0.99 to 1.01
- positive control 99.17 % (three settings at two levels), eligible above 1.01
- question 1, one-sided 97.5 % (two-sided 95 %), against 0.98; at most 2.5 % for a candidate, 5 % over the two
- question 2, 97.5 %

## Predictions, as registered

1. The known negative holds: its 90 % interval lies within 0.99 to 1.01.
2. The old file at depth 1 and the new file at depths 2 and 3 are each faster than no speculation at both levels, and each is eligible.
3. Point estimates over the window, rounded to two decimals, over the five scenarios: over no speculation, the old file at depth 1 1.30 to 1.32 and 1.29 to 1.31; the new file at depth 1 1.28 to 1.32 and 1.27 to 1.31; the new file at depth 2 1.36 to 1.45 and 1.34 to 1.43; the new file at depth 3 1.27 to 1.46 and 1.23 to 1.41 at 65,536 and 113,664; the old file at depth 1 over the new at depth 2 0.90 to 0.95 and 0.91 to 0.96, and over the new at depth 3 0.90 to 1.02 and 0.92 to 1.05; the new file at depth 1 over the old 0.99 to 1.00 and 0.99 to 1.00.
4. The old file at depth 1 is shown more than 2 % slower than the new file at depth 2 at both levels, and the rule gives the new file at depth 2 for requests of 65,536 tokens or more (scored on the setting). The model gives depth 2 a pass with probability above 0.999 in a, above 0.999 in b, 0.097 in c, above 0.999 in d, 0.064 in e, and the rule depth 2 with probability above 0.999 in a, above 0.999 in b, 0.097 in c, above 0.999 in d, 0.064 in e (by simulation, 1.000, 0.855, 0.299, 0.998, 0.271 with the documents drawn anew); whether depth 3 passes is not predicted (probability above 0.999 in a, below 0.001 in b, below 0.001 in c, 0.760 in d, below 0.001 in e).
5. The new file at depth 1 over the old rounds to 0.99 to 1.00 at each level; whether it is shown slower is not predicted: in scenario a its distance from 1 lies within question 2's half-width.

36 blocks of text; `--section` prints them wrapped at 78 columns.
