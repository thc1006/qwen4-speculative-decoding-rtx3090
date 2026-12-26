# Phase R planning figures

Printed by `analysis/r_predictions.py`: thinking off and two and four requests in flight, at 420 W and stock clocks on llama.cpp 4897f076, Phase H's 100 prompts, cap 2,048, greedy.

## Schedule

Seed 20261231. One generator shuffles each condition's Williams rows: off, c2, c4, then the second pass in the same order. Super-block s holds one sub-block of each condition, in (off, c2, c4) rotated left by s mod 3.

| condition | row | arms, in order |
|---|---|---|
| off | 0 | new2, new1, base, old1 |
| off | 1 | base, new2, old1, new1 |
| off | 2 | old1, base, new1, new2 |
| off | 3 | new1, old1, new2, base |
| off | 4 | new1, old1, new2, base |
| off | 5 | old1, base, new1, new2 |
| off | 6 | new2, new1, base, old1 |
| off | 7 | base, new2, old1, new1 |
| c2 | 0 | new1, old1, new2, base |
| c2 | 1 | base, new2, old1, new1 |
| c2 | 2 | old1, base, new1, new2 |
| c2 | 3 | new2, new1, base, old1 |
| c2 | 4 | old1, base, new1, new2 |
| c2 | 5 | base, new2, old1, new1 |
| c2 | 6 | new2, new1, base, old1 |
| c2 | 7 | new1, old1, new2, base |
| c4 | 0 | old1, base, new1, new2 |
| c4 | 1 | new2, new1, base, old1 |
| c4 | 2 | base, new2, old1, new1 |
| c4 | 3 | new1, old1, new2, base |
| c4 | 4 | old1, base, new1, new2 |
| c4 | 5 | base, new2, old1, new1 |
| c4 | 6 | new2, new1, base, old1 |
| c4 | 7 | new1, old1, new2, base |

Keys: base: no speculation; old1: old file, depth 1; new1: new file, depth 1; new2: new file, depth 2.

- off: each arm takes each position 2 times, and each of the 12 ordered pairs of arms is adjacent 2 times, inside its 8 sub-blocks.
- c2: each arm takes each position 2 times, and each of the 12 ordered pairs of arms is adjacent 2 times, inside its 8 sub-blocks.
- c4: each arm takes each position 2 times, and each of the 12 ordered pairs of arms is adjacent 2 times, inside its 8 sub-blocks.

| super-block | condition | sub-block | arms, in order | the arm before its first |
|---|---|---|---|---|
| 0 | off | 0 | spec-mtpe-n2-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-think0 | - |
| 0 | c2 | 0 | spec-mtpe-n1-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-c2, spec-mtpe-n2-u4897f07-mtp1207-c2, baseline-u4897f07-mtp1207-c2 | spec-mtpe-n1-u4897f07-think0 |
| 0 | c4 | 0 | spec-mtpe-n1-u4897f07-c4, baseline-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-mtp1207-c4, spec-mtpe-n2-u4897f07-mtp1207-c4 | baseline-u4897f07-mtp1207-c2 |
| 1 | c2 | 1 | baseline-u4897f07-mtp1207-c2, spec-mtpe-n2-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-c2, spec-mtpe-n1-u4897f07-mtp1207-c2 | spec-mtpe-n2-u4897f07-mtp1207-c4 |
| 1 | c4 | 1 | spec-mtpe-n2-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-mtp1207-c4, baseline-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-c4 | spec-mtpe-n1-u4897f07-mtp1207-c2 |
| 1 | off | 1 | baseline-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-think0, spec-mtpe-n1-u4897f07-mtp1207-think0 | spec-mtpe-n1-u4897f07-c4 |
| 2 | c4 | 2 | baseline-u4897f07-mtp1207-c4, spec-mtpe-n2-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-c4, spec-mtpe-n1-u4897f07-mtp1207-c4 | spec-mtpe-n1-u4897f07-mtp1207-think0 |
| 2 | off | 2 | spec-mtpe-n1-u4897f07-think0, baseline-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0 | spec-mtpe-n1-u4897f07-mtp1207-c4 |
| 2 | c2 | 2 | spec-mtpe-n1-u4897f07-c2, baseline-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-mtp1207-c2, spec-mtpe-n2-u4897f07-mtp1207-c2 | spec-mtpe-n2-u4897f07-mtp1207-think0 |
| 3 | off | 3 | spec-mtpe-n1-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-think0, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207-think0 | spec-mtpe-n2-u4897f07-mtp1207-c2 |
| 3 | c2 | 3 | spec-mtpe-n2-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-mtp1207-c2, baseline-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-c2 | baseline-u4897f07-mtp1207-think0 |
| 3 | c4 | 3 | spec-mtpe-n1-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-c4, spec-mtpe-n2-u4897f07-mtp1207-c4, baseline-u4897f07-mtp1207-c4 | spec-mtpe-n1-u4897f07-c2 |
| 4 | c2 | 4 | spec-mtpe-n1-u4897f07-c2, baseline-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-mtp1207-c2, spec-mtpe-n2-u4897f07-mtp1207-c2 | baseline-u4897f07-mtp1207-c4 |
| 4 | c4 | 4 | spec-mtpe-n1-u4897f07-c4, baseline-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-mtp1207-c4, spec-mtpe-n2-u4897f07-mtp1207-c4 | spec-mtpe-n2-u4897f07-mtp1207-c2 |
| 4 | off | 4 | spec-mtpe-n1-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-think0, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207-think0 | spec-mtpe-n2-u4897f07-mtp1207-c4 |
| 5 | c4 | 5 | baseline-u4897f07-mtp1207-c4, spec-mtpe-n2-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-c4, spec-mtpe-n1-u4897f07-mtp1207-c4 | baseline-u4897f07-mtp1207-think0 |
| 5 | off | 5 | spec-mtpe-n1-u4897f07-think0, baseline-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0 | spec-mtpe-n1-u4897f07-mtp1207-c4 |
| 5 | c2 | 5 | baseline-u4897f07-mtp1207-c2, spec-mtpe-n2-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-c2, spec-mtpe-n1-u4897f07-mtp1207-c2 | spec-mtpe-n2-u4897f07-mtp1207-think0 |
| 6 | off | 6 | spec-mtpe-n2-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-think0 | spec-mtpe-n1-u4897f07-mtp1207-c2 |
| 6 | c2 | 6 | spec-mtpe-n2-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-mtp1207-c2, baseline-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-c2 | spec-mtpe-n1-u4897f07-think0 |
| 6 | c4 | 6 | spec-mtpe-n2-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-mtp1207-c4, baseline-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-c4 | spec-mtpe-n1-u4897f07-c2 |
| 7 | c2 | 7 | spec-mtpe-n1-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-c2, spec-mtpe-n2-u4897f07-mtp1207-c2, baseline-u4897f07-mtp1207-c2 | spec-mtpe-n1-u4897f07-c4 |
| 7 | c4 | 7 | spec-mtpe-n1-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-c4, spec-mtpe-n2-u4897f07-mtp1207-c4, baseline-u4897f07-mtp1207-c4 | baseline-u4897f07-mtp1207-c2 |
| 7 | off | 7 | baseline-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-think0, spec-mtpe-n1-u4897f07-mtp1207-think0 | baseline-u4897f07-mtp1207-c4 |

- off is first, second and third in its super-block 3, 2 and 3 times.
- c2 is first, second and third in its super-block 3, 3 and 2 times.
- c4 is first, second and third in its super-block 2, 3 and 3 times.
- 23 boundaries between sub-blocks, which no square balances; 23 of them follow a sub-block of another condition.

## Time

An arm-run is its first request's start to its last answer; minutes, the mean over blocks.

| condition | no speculation | depth 2 (P) |
|---|---|---|
| thinking off, one in flight | 3.501 | 2.399 |
| two in flight | 6.079 | 4.861 |
| four in flight | 4.175 | 3.526 |
| thinking on, one in flight (not run by this phase) | 10.247 | 7.393 |

- Between arm-runs, P's 63 gaps: mean 0.299 min. P's block: 44.5 min over arm-runs summing to 42.181, the rest 0.294 min an arm-run. A block here is the eight blocks' first request to their last answer, over eight.
- Depth 1's arm-run over depth 2's, both with thinking on: Phase I (new file, cap 2,048) 8.493 over 7.664, 1.108, the factor used; Phase M (cap 512) 4.471 over 4.106, 1.089, on the new file and 4.415 over 4.236, 1.042, on the old. Applying a one-in-flight factor at two and four in flight is an assumption: no depth-1 in-flight time exists.

| depth 1's arm-run | minutes a super-block | 8 sub-blocks | 12 sub-blocks |
|---|---|---|---|
| x 1.108 of depth 2's (I): the cascade's row | 52.03 | 6.94 h | 10.41 h |
| x 1.089 (M, new file) | 51.62 | 6.88 h | 10.32 h |
| x 1.042 (M, old file) | 50.61 | 6.75 h | 10.12 h |
| as long as no speculation's (a reading of one assumption, not a bound) | 55.64 | 7.42 h | 11.13 h |

- Minutes a sub-block at the cascade's row, arm-runs alone: off 11.2, c2 21.7, c4 15.5; with the four gaps: off 12.4, c2 22.9, c4 16.7.
- The cascade, on the cascade's row against 8.0 h: 6.94 h, twelve arms, 8 sub-blocks a condition.
- P's serial preflights took 70.6 min (pilot chain) and 70.8 min (run), its pilot 8.55 min. Q's two, the latest, took 104.3 and 104.9 min. With two preflights of Q's lengths and 20 min of pilot (assumed), pilot chain start to last answer is 10.8 h on the cascade's row and 11.2 h on the last, before retries and before a longer suite.

## Precision and power

Family E acts on the two-sided 99.44 % interval. Families C, D and W act on the two-sided 96.67 % interval (one-sided 98.33 %). In flight the variance stand-in is the SD over P's eight blocks of the log ratio of full-load rates of depth 2 against no speculation, or sqrt(2) times it for two MTP arms each as noisy as that ratio.

- P's F1, recomputed: 1.2252 (1.2200 to 1.2303, 98.75 %), block SD 0.36 %.
- P's F2, recomputed: 1.1873 (1.1797 to 1.1949, 98.75 %), block SD 0.54 %.

| sub-blocks | two in flight | at sqrt(2) | four in flight | at sqrt(2) |
|---|---|---|---|---|
| 8 | 0.33 % | 0.47 % | 0.51 % | 0.72 % |
| 5 | 0.51 % | 0.72 % | 0.78 % | 1.10 % |
| 4 | 0.67 % | 0.95 % | 1.02 % | 1.45 % |

The bound's distance above the estimate. Thinking off, Phase H's estimator, each variance stand-in scaled to 92 prompts (100 less P's left out) and 8 sub-blocks:

| variance stand-in | per-prompt variance | per-block variance | SE | bound's distance |
|---|---|---|---|---|
| M, old d1 / new d2 | 0.00516 | 8.51e-06 | 0.00756 | 1.65 % |
| I, new d1 / new d2 | 0.00404 | 1.19e-06 | 0.00664 | 1.44 % |
| M, new d1 / new d2 | 0.00502 | 1.09e-05 | 0.00748 | 1.63 % |
| M, new d1 / old d1 | 0.000237 | 8.4e-06 | 0.00190 | 0.42 % |

Context, thinking on, one in flight: Phase H's old file depth 1 over depth 2, 0.9543 on the stock build and 0.9402 on #33778's, SE 0.00649 and 0.00652 over 100 prompts and 6 blocks.

Each comparison's thinking-off variance is that of the records that ran its two arms: C's is M's alone (I ran no old file), D's I's and M's, W's M's. In flight no record ran the two arms that C, D or W compares: F's block SD stands for each, and for W it is the value at uncorrelated noise, its largest under a correlation of 0 or more.

The probability that C or D shows more than 2 % slower, at a true ratio:

| true ratio | off, C: M, old d1 / new d2 | off, D: I, new d1 / new d2 | off, D: M, new d1 / new d2 | c2: F's block SD | c2: sqrt(2) x F's | c4: F's block SD | c4: sqrt(2) x F's |
|---|---|---|---|---|---|---|---|
| 0.900 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.920 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.950 | 0.974 | 0.994 | 0.977 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.955 | 0.896 | 0.959 | 0.902 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.960 | 0.714 | 0.828 | 0.725 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.965 | 0.452 | 0.565 | 0.461 | 1.000 | 1.000 | 1.000 | 0.999 |
| 0.970 | 0.211 | 0.269 | 0.215 | 1.000 | 0.999 | 0.996 | 0.870 |
| 0.975 | 0.069 | 0.082 | 0.070 | 0.921 | 0.589 | 0.506 | 0.223 |
| 0.980 | 0.015 | 0.015 | 0.015 | 0.004 | 0.004 | 0.004 | 0.004 |
| 0.985 | 0.002 | 0.002 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.990 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

The probability that W shows not more than 2 % slower, at a true ratio:

| true ratio | off: M, new d1 / old d1 | c2: F's block SD | c2: sqrt(2) x F's | c4: F's block SD | c4: sqrt(2) x F's |
|---|---|---|---|---|---|
| 0.900 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.920 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.940 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.950 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.955 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.960 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.965 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.970 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.975 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.980 | 0.015 | 0.004 | 0.004 | 0.004 | 0.004 |
| 0.985 | 0.689 | 0.918 | 0.583 | 0.500 | 0.220 |
| 0.990 | 0.999 | 1.000 | 0.999 | 0.996 | 0.861 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## The D and W simulations

100,000 draws of each stand-in: each comparison's estimation error, and its standard error from a draw of the sample covariance. Thinking off takes Phase M's covariance of the three MTP arms' log ratios to the baseline, over prompts and over blocks; its second stand-in takes I's for the new file's arms, and old d1 as new d1 plus an independent difference of M's new d1 / old d1 spread. No record ran the two files' depth-1 arms in flight, so nothing says how the noise of the two depth-1 arms goes together: each arm's noise has the stand-in's variance over two, and the two depth-1 arms' is taken at correlations 0, 0.9 and 0.99: a rate there is given from its least to its most over these, not as one number. W is read where C did not move; D where C moved, and on the other branch where the decision turns on it. Each rate is at the null's boundary, the tested ratio exactly 0.98. The nominal rate is 1.67 %. The unconditional rates do not depend on the correlation: their spread over it is the draws' own noise.

| condition | stand-in | W unconditional | D unconditional |
|---|---|---|---|
| off | M | 1.71 % | 1.72 % |
| off | I, with M's new d1 / old d1 | 1.68 % | 1.58 % |
| c2 | F's block SD | 1.59 % to 1.70 % | 1.67 % to 1.70 % |
| c2 | sqrt(2) x F's | 1.68 % to 1.75 % | 1.60 % to 1.71 % |
| c4 | F's block SD | 1.64 % to 1.69 % | 1.58 % to 1.62 % |
| c4 | sqrt(2) x F's | 1.62 % to 1.66 % | 1.64 % to 1.72 % |

W, given C did not move, at each true ratio of old d1 over new d2: the rate, and in brackets the share of draws in which the comparison is read (a dash below 1 in 100).

| condition | stand-in | 0.96 | 0.97 | 0.98 | 0.99 | 1.00 | 1.02 | 1.05 |
|---|---|---|---|---|---|---|---|---|
| off | M | 1.04 % (0.286) | 1.39 % (0.784) | 1.67 % (0.982) | 1.71 % (1.000) | 1.71 % (1.000) | 1.71 % (1.000) | 1.71 % (1.000) |
| off | I, with M's new d1 / old d1 | 0.49 % (0.205) | 1.13 % (0.745) | 1.60 % (0.984) | 1.67 % (1.000) | 1.68 % (1.000) | 1.68 % (1.000) | 1.68 % (1.000) |
| c2 | F's block SD | - | - | 1.42 % to 1.69 % (0.983) | 1.59 % to 1.70 % (1.000) | 1.59 % to 1.70 % (1.000) | 1.59 % to 1.70 % (1.000) | 1.59 % to 1.70 % (1.000) |
| c2 | sqrt(2) x F's | - | - | 1.56 % to 1.68 % (0.984) | 1.68 % to 1.75 % (1.000) | 1.68 % to 1.75 % (1.000) | 1.68 % to 1.75 % (1.000) | 1.68 % to 1.75 % (1.000) |
| c4 | F's block SD | - | 0.00 % to 1.05 % (0.013) | 1.49 % to 1.66 % (0.984) | 1.64 % to 1.69 % (1.000) | 1.64 % to 1.69 % (1.000) | 1.64 % to 1.69 % (1.000) | 1.64 % to 1.69 % (1.000) |
| c4 | sqrt(2) x F's | - | 0.09 % to 1.26 % (0.161) | 1.48 % to 1.64 % (0.983) | 1.62 % to 1.66 % (1.000) | 1.62 % to 1.66 % (1.000) | 1.62 % to 1.66 % (1.000) | 1.62 % to 1.66 % (1.000) |

D, given C moved, at each true ratio of old d1 over new d2: the rate, and in brackets the share of draws in which the comparison is read (a dash below 1 in 100).

| condition | stand-in | 0.94 | 0.95 | 0.96 | 0.97 | 0.98 | 0.99 | 1.00 | 1.02 | 1.05 |
|---|---|---|---|---|---|---|---|---|---|---|
| off | M | 1.72 % (0.999) | 1.77 % (0.973) | 2.41 % (0.714) | 7.96 % (0.216) | 73.59 % (0.018) | - | - | - | - |
| off | I, with M's new d1 / old d1 | 1.58 % (1.000) | 1.59 % (0.990) | 1.98 % (0.795) | 6.18 % (0.255) | 71.89 % (0.016) | - | - | - | - |
| c2 | F's block SD | 1.67 % to 1.70 % (1.000) | 1.67 % to 1.70 % (1.000) | 1.67 % to 1.70 % (1.000) | 1.67 % to 1.70 % (1.000) | 11.17 % to 86.58 % (0.017) | - | - | - | - |
| c2 | sqrt(2) x F's | 1.60 % to 1.71 % (1.000) | 1.60 % to 1.71 % (1.000) | 1.60 % to 1.71 % (1.000) | 1.61 % to 1.72 % (0.995) | 12.44 % to 87.41 % (0.018) | - | - | - | - |
| c4 | F's block SD | 1.58 % to 1.62 % (1.000) | 1.58 % to 1.62 % (1.000) | 1.58 % to 1.62 % (1.000) | 1.60 % to 1.64 % (0.989) | 10.51 % to 88.54 % (0.017) | - | - | - | - |
| c4 | sqrt(2) x F's | 1.64 % to 1.72 % (1.000) | 1.64 % to 1.72 % (1.000) | 1.64 % to 1.72 % (1.000) | 1.93 % to 2.04 % (0.842) | 11.99 % to 89.36 % (0.017) | - | - | - | - |

**D on the other branch.** Where C did not move, the decision turns on D only where the new file at depth 1 is eligible: where W would switch to it and the old file or depth 2 is eligible too, and where W would not, the old file is not eligible and depth 2 is. D's rate there, at each true ratio of old d1 over new d2, over old d1's gains over no speculation 1.00, 1.01, 1.02, 1.05 and over the correlations, with the largest share of draws in which the decision turns on it (a dash below 1 in 100):

| condition | stand-in | 0.96 | 0.98 | 1.00 | 1.05 |
|---|---|---|---|---|---|
| off | M | 0.00 % (0.286) | 0.44 % to 1.83 % (0.982) | 0.93 % to 1.05 % (0.017) | - |
| off | I, with M's new d1 / old d1 | 0.00 % (0.205) | 0.44 % to 2.55 % (0.984) | 1.97 % to 2.73 % (0.017) | - |
| c2 | F's block SD | - | 0.20 % to 1.51 % (0.983) | 0.00 % to 0.94 % (0.017) | - |
| c2 | sqrt(2) x F's | - | 0.15 % to 1.52 % (0.984) | 0.29 % to 1.13 % (0.017) | - |
| c4 | F's block SD | - | 0.15 % to 1.47 % (0.984) | 0.06 % to 1.65 % (0.017) | - |
| c4 | sqrt(2) x F's | - | 0.10 % to 1.46 % (0.983) | 0.24 % to 1.16 % (0.017) | - |

**The combined bound.** C, D and W err in their tested direction at most 1.67 % each per condition and E at most 0.83 % over the condition's three arms: 5.83 % per condition, 17.5 % over three. It is a union over unconditional events, each at most its nominal rate whether the comparison is read or not, so a conditional rate above nominal does not enter it. The simulated rates beside it: each conditional rate the largest over the true ratios above at which the comparison is read in 1 draw in 100 or more, with that share; then the largest share of draws in which the comparison is read and wrong, D's on either branch. A range is over the correlations. In flight, D's rate given C moved rises with the correlation, towards every draw as it nears 1: its range is no bound and none of it is registered; the union bound is what holds:

| condition | stand-in | W given C did not move | D given C moved | D read and wrong | W read and wrong |
|---|---|---|---|---|---|
| off | M | 1.71 % (1.000) | 73.59 % (0.018) | 1.72 % | 1.71 % |
| off | I, with M's new d1 / old d1 | 1.68 % (1.000) | 71.89 % (0.016) | 1.58 % | 1.68 % |
| c2 | F's block SD | 1.59 % to 1.70 % (1.000) | 11.17 % to 86.58 % (0.017) | 1.67 % to 1.70 % | 1.59 % to 1.70 % |
| c2 | sqrt(2) x F's | 1.68 % to 1.75 % (1.000) | 12.44 % to 87.41 % (0.018) | 1.60 % to 1.71 % | 1.68 % to 1.75 % |
| c4 | F's block SD | 1.64 % to 1.69 % (1.000) | 10.51 % to 88.54 % (0.017) | 1.58 % to 1.62 % | 1.64 % to 1.69 % |
| c4 | sqrt(2) x F's | 1.62 % to 1.66 % (1.000) | 11.99 % to 89.36 % (0.017) | 1.64 % to 1.72 % | 1.62 % to 1.66 % |

## Kernels at depth 1

From `docs/weights/p_rows.json` and the build's thresholds. Nominal widths: a verification batch carries depth + 1 tokens a sequence, the catch-up as many, a draft step one a sequence; prompt processing mixed into a batch and slots near their cap or stopped change them.

Quantised products that leave MMVQ:

| in flight | arm | decode or verification (target) | catch-up | draft |
|---|---|---|---|---|
| 1 | no speculation | width 1: nothing | - | - |
| 1 | depth 1 | width 2: nothing | nothing | width 1: nothing |
| 1 | depth 2 | width 3: 30 Q5_K | 9 Q5_K | width 1: nothing |
| 2 | no speculation | width 2: nothing | - | - |
| 2 | depth 1 | width 4: 30 Q5_K and 1 Q6_K | 9 Q5_K | width 2: nothing |
| 2 | depth 2 | width 6: 30 Q5_K, 1 Q6_K and 261 Q8_0 | 9 Q5_K | width 2: nothing |
| 4 | no speculation | width 4: 30 Q5_K and 1 Q6_K | - | - |
| 4 | depth 1 | width 8: 30 Q5_K, 1 Q6_K and 261 Q8_0 | 9 Q5_K | width 4: 10 Q5_K and 1 Q6_K |
| 4 | depth 2 | width 12: 30 Q5_K, 1 Q6_K, 261 Q8_0 and 120 expert tensors | 9 Q5_K and 3 expert tensors | width 4: 10 Q5_K and 1 Q6_K |

Float products, which have their own kernels: 24 BF16 tensors (22 in blocks 0 to 39, 2 in the MTP layer: the sparse layers' indexer q (512 rows) and k (128 rows) projections, and ple_key and ple_value) and 82 F32 MoE router gates (ffn_gate_inp, 256 rows; ffn_gate_inp_shexp, 1 row). Kernel counts by pass:

Against no speculation at the same number in flight, the target pass's float products whose kernel differs:

| in flight | depth 1 | depth 2 |
|---|---|---|
| 1 | 1 BF16 of 2048 rows: MMVF to MMF; 10 BF16 of 512 rows: MMVF to MMF; 1 BF16 of 8192 rows: MMVF to MMF | 1 BF16 of 2048 rows: MMVF to MMF; 10 BF16 of 512 rows: MMVF to MMF; 1 BF16 of 8192 rows: MMVF to MMF |
| 2 | 40 F32 of 1 row: MMVF to cuBLAS; 40 F32 of 256 rows: MMVF to MMF | 10 BF16 of 128 rows: MMVF to MMF; 40 F32 of 1 row: MMVF to cuBLAS; 40 F32 of 256 rows: MMVF to MMF |
| 4 | 10 BF16 of 128 rows: MMVF to MMF | 10 BF16 of 128 rows: MMVF to MMF; 40 F32 of 1 row: cuBLAS to MMVF |

Every float product's kernel, by pass:

| in flight | arm | target | catch-up | draft |
|---|---|---|---|---|
| 1 | no speculation | width 1: BF16 of 128 rows 10 MMVF, BF16 of 2048 rows 1 MMVF, BF16 of 512 rows 10 MMVF, BF16 of 8192 rows 1 MMVF, F32 of 1 row 40 MMVF, F32 of 256 rows 40 MMVF | - | - |
| 1 | depth 1 | width 2: BF16 of 128 rows 10 MMVF, BF16 of 2048 rows 1 MMF, BF16 of 512 rows 10 MMF, BF16 of 8192 rows 1 MMF, F32 of 1 row 40 MMVF, F32 of 256 rows 40 MMVF | width 2: BF16 of 128 rows 1 MMVF, BF16 of 512 rows 1 MMF, F32 of 1 row 1 MMVF, F32 of 256 rows 1 MMVF | width 1: BF16 of 128 rows 1 MMVF, BF16 of 512 rows 1 MMVF, F32 of 1 row 1 MMVF, F32 of 256 rows 1 MMVF |
| 1 | depth 2 | width 3: BF16 of 128 rows 10 MMVF, BF16 of 2048 rows 1 MMF, BF16 of 512 rows 10 MMF, BF16 of 8192 rows 1 MMF, F32 of 1 row 40 MMVF, F32 of 256 rows 40 MMVF | width 3: BF16 of 128 rows 1 MMVF, BF16 of 512 rows 1 MMF, F32 of 1 row 1 MMVF, F32 of 256 rows 1 MMVF | width 1: BF16 of 128 rows 1 MMVF, BF16 of 512 rows 1 MMVF, F32 of 1 row 1 MMVF, F32 of 256 rows 1 MMVF |
| 2 | no speculation | width 2: BF16 of 128 rows 10 MMVF, BF16 of 2048 rows 1 MMF, BF16 of 512 rows 10 MMF, BF16 of 8192 rows 1 MMF, F32 of 1 row 40 MMVF, F32 of 256 rows 40 MMVF | - | - |
| 2 | depth 1 | width 4: BF16 of 128 rows 10 MMVF, BF16 of 2048 rows 1 MMF, BF16 of 512 rows 10 MMF, BF16 of 8192 rows 1 MMF, F32 of 1 row 40 cuBLAS, F32 of 256 rows 40 MMF | width 4: BF16 of 128 rows 1 MMVF, BF16 of 512 rows 1 MMF, F32 of 1 row 1 cuBLAS, F32 of 256 rows 1 MMF | width 2: BF16 of 128 rows 1 MMVF, BF16 of 512 rows 1 MMF, F32 of 1 row 1 MMVF, F32 of 256 rows 1 MMVF |
| 2 | depth 2 | width 6: BF16 of 128 rows 10 MMF, BF16 of 2048 rows 1 MMF, BF16 of 512 rows 10 MMF, BF16 of 8192 rows 1 MMF, F32 of 1 row 40 cuBLAS, F32 of 256 rows 40 MMF | width 6: BF16 of 128 rows 1 MMF, BF16 of 512 rows 1 MMF, F32 of 1 row 1 cuBLAS, F32 of 256 rows 1 MMF | width 2: BF16 of 128 rows 1 MMVF, BF16 of 512 rows 1 MMF, F32 of 1 row 1 MMVF, F32 of 256 rows 1 MMVF |
| 4 | no speculation | width 4: BF16 of 128 rows 10 MMVF, BF16 of 2048 rows 1 MMF, BF16 of 512 rows 10 MMF, BF16 of 8192 rows 1 MMF, F32 of 1 row 40 cuBLAS, F32 of 256 rows 40 MMF | - | - |
| 4 | depth 1 | width 8: BF16 of 128 rows 10 MMF, BF16 of 2048 rows 1 MMF, BF16 of 512 rows 10 MMF, BF16 of 8192 rows 1 MMF, F32 of 1 row 40 cuBLAS, F32 of 256 rows 40 MMF | width 8: BF16 of 128 rows 1 MMF, BF16 of 512 rows 1 MMF, F32 of 1 row 1 cuBLAS, F32 of 256 rows 1 MMF | width 4: BF16 of 128 rows 1 MMVF, BF16 of 512 rows 1 MMF, F32 of 1 row 1 cuBLAS, F32 of 256 rows 1 MMF |
| 4 | depth 2 | width 12: BF16 of 128 rows 10 MMF, BF16 of 2048 rows 1 MMF, BF16 of 512 rows 10 MMF, BF16 of 8192 rows 1 MMF, F32 of 1 row 40 MMVF, F32 of 256 rows 40 MMF | width 12: BF16 of 128 rows 1 MMF, BF16 of 512 rows 1 MMF, F32 of 1 row 1 MMVF, F32 of 256 rows 1 MMF | width 4: BF16 of 128 rows 1 MMVF, BF16 of 512 rows 1 MMF, F32 of 1 row 1 cuBLAS, F32 of 256 rows 1 MMF |

The BF16 kernels' few-row branch compares rows x width x 256 with the card's SM count x 4096; with 82 SMs (an RTX 3090's, which no run records) or any number from 64 the table is the same. Sources (4897f076): dispatch `ggml/src/ggml-cuda/mm.cu` 465-500; mmvf `ggml/src/ggml-cuda/mmvf.cu` 904-1040; mmvf_max `ggml/src/ggml-cuda/mmvf.cuh` 3; mmf `ggml/src/ggml-cuda/mmf.cu` 136-195; mmf_rows `ggml/src/ggml-cuda/mmf.cuh` 10; nsm `ggml/src/ggml-cuda/ggml-cuda.cu` 411.

## Short responses, for #35474

In P's depth-2 thinking-off arm 232 of 800 responses had 100 tokens or fewer, none the last of its arm-run.

## The collapse detector

The repeat rule: at least ceil(256 / u) whole consecutive copies of a unit of 1 to 64 characters in the last 512 tokens. The acceptance rule, from depth 2 alone: at least 0.95 of at least 256 drafted tokens accepted.

Synthetic strings, seed `20261231-detector`, each unit with no shorter period, no other run reaching the threshold, the neighbours not continuing the run:

| unit | whole copies | more characters | characters | must fire | fired |
|---|---|---|---|---|---|
| 1 | 256 | 0 | 256 | yes | yes |
| 16 | 16 | 0 | 256 | yes | yes |
| 17 | 16 | 0 | 272 | yes | yes |
| 63 | 5 | 0 | 315 | yes | yes |
| 64 | 4 | 0 | 256 | yes | yes |
| 1 | 255 | 0 | 255 | no | no |
| 16 | 15 | 0 | 240 | no | no |
| 17 | 15 | 0 | 255 | no | no |
| 63 | 4 | 0 | 252 | no | no |
| 64 | 3 | 0 | 192 | no | no |
| 65 | 8 | 0 | 520 | no | no |
| 255 | 3 | 0 | 765 | no | no |
| 17 | 15 | 16 | 271 | no | no |

Observed, the repeat rule alone: N's Qwen4 arms: 0 of 1,800 responses fire; P, one in flight: 0 of 3,200 responses fire.

P's responses under this detector (consistency, not a known positive: the limit of 64 characters comes from a search run after P's results):

| arm | block | prompt | rule | unit |
|---|---|---|---|---|
| baseline-u4897f07-mtp1207-c4 | 0 | dolly9377_brainstorming | repeat | 14 |
| baseline-u4897f07-mtp1207-c4 | 3 | dolly1294_classification | repeat | 35 |
| baseline-u4897f07-mtp1207-c4 | 5 | dolly1294_classification | repeat | 34 |
| spec-mtpe-n2-u4897f07-mtp1207-c2 | 6 | dolly1294_classification | repeat | 17 |
| spec-mtpe-n2-u4897f07-mtp1207-c4 | 3 | dolly1294_classification | repeat | 20 |
| spec-mtpe-n2-u4897f07-mtp1207-think0 | 0 | he123_code | acceptance |  |
| spec-mtpe-n2-u4897f07-mtp1207-think0 | 1 | he123_code | acceptance |  |
| spec-mtpe-n2-u4897f07-mtp1207-think0 | 2 | he123_code | acceptance |  |
| spec-mtpe-n2-u4897f07-mtp1207-think0 | 3 | he123_code | acceptance |  |
| spec-mtpe-n2-u4897f07-mtp1207-think0 | 4 | he123_code | acceptance |  |
| spec-mtpe-n2-u4897f07-mtp1207-think0 | 5 | he123_code | acceptance |  |
| spec-mtpe-n2-u4897f07-mtp1207-think0 | 6 | he123_code | acceptance |  |
| spec-mtpe-n2-u4897f07-mtp1207-think0 | 7 | he123_code | acceptance |  |

- P's F1 with the MTP arm's counted sub-blocks left out (blocks 6): 1.2255 over 7 blocks.
- P's F2 with the MTP arm's counted sub-blocks left out (blocks 3): 1.1879 over 7 blocks.

Phase M's depth-1 arms, the acceptance rule that does not apply at depth 1:

- spec-mtpe-n1-pr33778: 40 of 1,000 requests, prompts of kind code; 0 of them also fire the repeat rule.
- spec-mtpe-n1-pr33778-mtp1207: 20 of 1,000 requests, prompts of kind code; 0 of them also fire the repeat rule.

## The pilot's acceptance floors

Over each arm's first 2 prompts, half of the acceptance the same file and depth had over them, in runs with thinking on:

- old file, depth 1: 0.5 x 0.721 = 0.360 (Phase H's #33778 depth-1 arm)
- new file, depth 1: 0.5 x 0.681 = 0.341 (Phase I's depth-1 arm)
- new file, depth 2: 0.256, P's floor

## Predictions

A range is exp(ln g +- (1.96 sqrt(se_standin^2 + se_run^2) + s)), spanning every stand-in and every variance stand-in; s is added linearly: 0.0044 for a replication of P on this build (the session allowance, N against P), plus ln 1.01665 = 0.0165 (I against N at depth 2) for a stand-in from the #33778 build. A direction or a setting is predicted only where the same outcome has probability at least 0.8 at both ends of every range and under each variance stand-in.

Stand-ins, thinking on (they stand in for thinking off; no adjustment for P's T3):

| stand-in | ratio | se |
|---|---|---|
| old d1 / new d2: M direct | 0.9079 | 0.00725 |
| old d1 / new d2: I x M | 0.9058 | 0.00662 |
| new d1 / new d2: I | 0.8941 | 0.00637 |
| new d1 / new d2: M | 0.8962 | 0.00716 |
| new d1 / old d1: M | 0.9871 | 0.00179 |
| new d1 / old d1: J at 65,536 tokens | 1.0015 | 0.00731 |
| new d1 / old d1: J at 113,664 tokens | 0.9931 | 0.00546 |

Phase M registered its head at depth 1 as 0.9868, taken with both files' baselines; arm against arm, which is what W compares and what the ranges use, it is 0.9871.

The step model for depth 1 in flight (acceptance by position from P, pooled over requests by their draft calls, P's gain at the level, D3's step cost of depth 1 over depth 2 at one in flight, 1.416 / 1.661 = 0.8525; depth 1's cost either growing with the level as depth 2's did or not at all):

| in flight | r1 | r2 | depth 2's gain (P) | depth 2's step cost | new d1 gain | new d1 / new d2 |
|---|---|---|---|---|---|---|
| 1 | 0.718 | 0.490 | 1.4567 | 1.516 | 1.3298 to 1.3298 | 0.9129 to 0.9129 |
| 2 | 0.722 | 0.494 | 1.2252 | 1.809 | 1.1165 to 1.3322 | 0.9113 to 1.0874 |
| 4 | 0.723 | 0.497 | 1.1873 | 1.870 | 1.0809 to 1.3336 | 0.9105 to 1.1233 |

At one in flight 1 + r1 + r2 is 2.2080; the requests' tokens after the first over their draft calls, P's report's tokens a step, are 2.2072. There the model gives new d1 / new d2 0.9129 against 0.8941 (I) and 0.8962 (M): 2.1 % and 1.9 % above what was measured, as large as the 2 % margin that C and D test. Nothing shows it nearer in flight, and no range adds an error for it. D3's depth-1 step cost grew 1.149 times from one to eight in flight, its depth 2's 1.144 times from one to four.

| condition | comparison | range | rounded | probability of its verdict, least to most | outcome |
|---|---|---|---|---|---|
| off | C: old d1 / new d2, more than 2 % slower | 0.8698 to 0.9463 | 0.87 to 0.95 | 0.993 to 1.000 | shown |
| off | D: new d1 / new d2, more than 2 % slower | 0.8589 to 0.9339 | 0.86 to 0.93 | 1.000 to 1.000 | shown |
| off | W: new d1 / old d1, not more than 2 % slower | 0.9616 to 1.0380 | 0.96 to 1.04 | 0.000 to 1.000 | not predicted |
| c2 | C: old d1 / new d2, more than 2 % slower | 0.9010 to 1.1288 | 0.90 to 1.13 | 0.000 to 1.000 | not predicted |
| c2 | D: new d1 / new d2, more than 2 % slower | 0.8893 to 1.1143 | 0.89 to 1.11 | 0.000 to 1.000 | not predicted |
| c2 | W: new d1 / old d1, not more than 2 % slower | 0.9617 to 1.0379 | 0.96 to 1.04 | 0.000 to 1.000 | not predicted |
| c4 | C: old d1 / new d2, more than 2 % slower | 0.8985 to 1.1682 | 0.90 to 1.17 | 0.000 to 1.000 | not predicted |
| c4 | D: new d1 / new d2, more than 2 % slower | 0.8869 to 1.1531 | 0.89 to 1.15 | 0.000 to 1.000 | not predicted |
| c4 | W: new d1 / old d1, not more than 2 % slower | 0.9605 to 1.0385 | 0.96 to 1.04 | 0.000 to 1.000 | not predicted |

| condition | arm over no speculation | stand-ins | range | rounded | P(faster), least | outcome |
|---|---|---|---|---|---|---|
| off | old file, depth 1 | I x M 1.3036; M direct 1.3017 | 1.2559 to 1.3516 | 1.26 to 1.35 | 1.000 | faster |
| off | new file, depth 1 | I 1.2868; M 1.2849 | 1.2386 to 1.3343 | 1.24 to 1.33 | 1.000 | faster |
| off | new file, depth 2 | P's T1 1.5037 | 1.4470 to 1.5627 | 1.45 to 1.56 | 1.000 | faster |
| c2 | old file, depth 1 | step model 1.1311; step model 1.3497 | 1.1038 to 1.3830 | 1.10 to 1.38 | 1.000 | faster |
| c2 | new file, depth 1 | step model 1.1165; step model 1.3322 | 1.0896 to 1.3652 | 1.09 to 1.37 | 1.000 | faster |
| c2 | new file, depth 2 | P's F1 1.2252 | 1.2155 to 1.2349 | 1.22 to 1.23 | 1.000 | faster |
| c4 | old file, depth 1 | step model 1.0951; step model 1.3510 | 1.0667 to 1.3870 | 1.07 to 1.39 | 1.000 | faster |
| c4 | new file, depth 1 | step model 1.0809; step model 1.3336 | 1.0529 to 1.3691 | 1.05 to 1.37 | 1.000 | faster |
| c4 | new file, depth 2 | P's F2 1.1873 | 1.1757 to 1.1989 | 1.18 to 1.20 | 1.000 | faster |

| condition | setting | least share of draws, over every corner, stand-in and correlation (20,000 draws of each) | most frequent setting at some corner |
|---|---|---|---|
| off | new file, depth 2 | old file, depth 1 0.000, new file, depth 1 0.000, new file, depth 2 0.992, no speculation 0.000 | new file, depth 2 |
| c2 | not predicted | old file, depth 1 0.000, new file, depth 1 0.000, new file, depth 2 0.000, no speculation 0.000 | new file, depth 1; new file, depth 2; old file, depth 1 |
| c4 | not predicted | old file, depth 1 0.000, new file, depth 1 0.000, new file, depth 2 0.000, no speculation 0.000 | new file, depth 1; new file, depth 2; old file, depth 1 |

1. The known negative holds over the thinking-off arms it can judge. (P's thinking-off arms: 0 of 200 pairs of arm and prompt differed over 8 blocks; Phase H's #33778 depth-1 arm on the old file, which ran with thinking on: 0 of 100 over 6. The old file has not run on this build.)
2. Family E: every one of the nine MTP arms is faster than no speculation at its condition (depth 1 at c2 and c4 rests on the step model alone: no run measured it); the new file at depth 2 over no speculation rounds to 1.45 to 1.56 at off; 1.22 to 1.23 at c2; 1.18 to 1.20 at c4 (replications of P's T1, F1 and F2).
3. C at thinking off, the old file at depth 1 against the new at depth 2: shown more than 2 % slower, its estimate rounded to two decimals within 0.87 to 0.95.
4. D at thinking off, the new file at depth 1 against depth 2: shown more than 2 % slower.
5. C at c2: not predicted; D at c2: not predicted; C at c4: not predicted; D at c4: not predicted.
6. W at off: not predicted; W at c2: not predicted; W at c4: not predicted (W is read only where C does not move).
7. The setting: off: new file, depth 2; c2: not predicted; c4: not predicted.

Scoring, as P's: a range on the point estimate rounded half up to two decimals, inclusive; a direction on the verdict; a prediction whose comparison is not judged or not read, or that uses an arm failing the crash rule, is not scored.

## Inputs

- Run records, each as HEAD holds it, every prompt once at its first attempt in every arm-run, with every field read: `results/p1_20261218_092059`, `results/n1_20261216_103002`, `results/i1_20261212_075103`, `results/m1_20261210_164550`, `results/h1_20261209_021336`; `results/j1_20261213_055404` through analysis/j_report.py.
- `bench/prompts/h_prompts.jsonl`, `docs/weights/p_rows.json` and `docs/builds/4897f0762-upstream.PROVENANCE.txt`, each at its sha256.
- `analysis/d_report_d3_20261207_020901.md`, its step table; `analysis/m_report_m1_20261210_164550.md`, its head at depth 1; `analysis/n_predictions_output.md`, the pilot floor at depth 2.
- P's chain logs, `results/chain_p_20261217/chain_ppilot_20261218_080049/chain.log` and `results/chain_p_20261217/chain_p1_20261218_092029/chain.log`, and env.txt of `results/pilot/pload_20261218_080049` and `results/p1_20261218_092059`.
- Q's chain logs, `results/chain_q_20261224/chain_qpilot_20261224_143306/chain.log` and `results/chain_q_20261224/chain_q1_20261224_162745/chain.log`, and env.txt of `results/pilot/qload_20261224_143306` and `results/q1_20261224_162816`.
