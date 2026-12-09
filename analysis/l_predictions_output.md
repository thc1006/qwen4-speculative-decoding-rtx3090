# Phase L: predictions and planning figures

Written by `analysis/l_predictions.py`. A derivation, not evidence; every input is named where it is read.

## The smoke test (not Phase L data)

`results/pilot/lsmoke_20261210`: two prompts outside Phase H's set, one request each after a warm-up, 512 tokens, not streamed, greedy; old and new shard 1 on the #33778 build.

| server | prompt | tok/s | tokens a step | acceptance by position | same text as the same file's baseline | first differing character | same text as the other file's server |
|---|---|---|---|---|---|---|---|
| old-base | primes | 129.25 | 1 |  | yes |  | yes |
| old-base | code | 129.13 | 1 |  | yes |  | yes |
| old-n1 | primes | 159.52 | 1.738 | 0.741 | no | 203 | yes |
| old-n1 | code | 160.09 | 1.732 | 0.732 | no | 154 | yes |
| old-n2 | primes | 163.32 | 2.069 | 0.733, 0.336 | no | 358 | yes |
| old-n2 | code | 168.87 | 2.165 | 0.804, 0.366 | no | 196 | yes |
| old-n3 | primes | 156.03 | 2.271 | 0.772, 0.406, 0.098 | no | 203 | yes |
| old-n3 | code | 164.95 | 2.422 | 0.844, 0.403, 0.175 | no | 196 | yes |
| new-base | primes | 127.30 | 1 |  | yes |  | yes |
| new-base | code | 128.16 | 1 |  | yes |  | yes |
| new-n1 | primes | 156.54 | 1.703 | 0.703 | no | 203 | yes |
| new-n1 | code | 159.01 | 1.744 | 0.744 | no | 154 | yes |
| new-n2 | primes | 165.67 | 2.112 | 0.686, 0.426 | no | 358 | yes |
| new-n2 | code | 168.64 | 2.156 | 0.708, 0.453 | no | 196 | yes |
| new-n3 | primes | 171.29 | 2.505 | 0.691, 0.475, 0.338 | no | 203 | yes |
| new-n3 | code | 184.34 | 2.733 | 0.770, 0.545, 0.417 | no | 196 | yes |

New over old at each depth, geometric means over the two prompts: depth 1 rate 0.9873, tokens a step 0.9933; depth 2 rate 1.0065, tokens a step 1.0081; depth 3 rate 1.1076, tokens a step 1.1156; the two baselines' rates 0.9887. Acceptance by position, the mean over the two requests (old / new): depth 1 0.736 / 0.724; depth 2 0.768 / 0.697, 0.351 / 0.440; depth 3 0.808 / 0.730, 0.405 / 0.510, 0.137 / 0.378.
At each depth the two heads' texts are the same for both prompts; the drafts differ (the counts above), the accepted text does not.

## unsloth's figures

Built-in head, three draft tokens, one B200, UD-Q4_K_XL: shares by draft position 0.87 / 0.49 / 0.16 before and 0.85 / 0.68 / 0.54 after; one plus them is 2.52 and 3.07, the stated mean accepted lengths 2.51 and 3.07. Their ratio is 1.2231; the rates' ratio is 1.1494 (220.8 over 192.1 tokens/s, speedups 1.3104 and 1.5061 over 146.6). With c(N) the same for both heads the two ratios would be equal; in unsloth's table the rate rose by 0.69 of the mean accepted length's rise, in logs. In the smoke test at depth 3 the rate rose by 1.1076 and tokens a step by 1.1156.
Factors by position, new over old: 0.9770, 1.3878, 3.3750.

## The model

Old head on Phase H's prompts and build (`analysis/h_report_h1_20261209_021336.md`): shares by position 0.815 at depth 1 and 0.804, 0.473 at depth 2, step costs 1.393 and 1.644. Depths 3 and 4 were not run there: their shares continue the depth-2 ones with Phase A's conditional rates at positions 3 and 4 (0.291 and 0.201), and their step costs are the depth-2 cost times Phase A's c(N) / c(2) (1.825 / 1.600 and 2.006 / 1.600).

New head, two sources of factors by position: U, unsloth's (the same at every depth); S, the smoke test's at the same depth (depth 4 takes depth 3's). The fourth position's conditional rate is not known for the new head: low, Phase A's old 0.201; high, the new head's own at the third position (acceptance falls no faster after the third position than at it).

| depth | c(N) | old shares | old ratio | U-low shares | U-low ratio | U-low head effect | U-high shares | U-high ratio | U-high head effect | S-low shares | S-low ratio | S-low head effect | S-high shares | S-high ratio | S-high head effect |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.393 | 0.815 | 1.3029 | 0.796 | 1.2895 | 0.9897 | 0.796 | 1.2895 | 0.9897 | 0.801 | 1.2926 | 0.9921 | 0.801 | 1.2926 | 0.9921 |
| 2 | 1.644 | 0.804, 0.473 | 1.3850 | 0.786, 0.656 | 1.4854 | 1.0724 | 0.786, 0.656 | 1.4854 | 1.0724 | 0.729, 0.592 | 1.4121 | 1.0195 | 0.729, 0.592 | 1.4121 | 1.0195 |
| 3 | 1.875 | 0.804, 0.473, 0.138 | 1.2877 | 0.786, 0.656, 0.465 | 1.5500 | 1.2037 | 0.786, 0.656, 0.465 | 1.5500 | 1.2037 | 0.727, 0.596, 0.381 | 1.4419 | 1.1198 | 0.727, 0.596, 0.381 | 1.4419 | 1.1198 |
| 4 | 2.061 | 0.804, 0.473, 0.138, 0.028 | 1.1849 | 0.786, 0.656, 0.465, 0.093 | 1.4554 | 1.2283 | 0.786, 0.656, 0.465, 0.329 | 1.5696 | 1.3247 | 0.727, 0.596, 0.381, 0.077 | 1.3490 | 1.1384 | 0.727, 0.596, 0.381, 0.243 | 1.4297 | 1.2066 |

The model's old ratios at depths 1 and 2 are Phase H's own (1.3029 and 1.3850, from tokens a step over step cost). The head effect at depths 1 to 3 does not depend on the fourth position. T, the smoke test's tokens a step taken whole: depth 1 0.9933, depth 2 1.0081, depth 3 1.1156.

## Planning variances

Phase H (`results/h1_20261209_021336`, the #33778 build, 100 prompts, 6 blocks), and Phase A and A2 (MT-Bench, 40 prompts; the mean of the two sessions' terms) for comparisons with depth 3 or 4, which Phase H did not run. Negative components are taken as 0.

| key | contrast | P | B | estimate | s2_prompt | s2_block | s2_resid |
|---|---|---|---|---|---|---|---|
| K | the two builds' baselines (Phase H's known negative) | 100 | 6 | 0.9996 | 4.483e-07 | 7.598e-07 | 1.199e-05 |
| E1 | #33778 against the stock build at depth 1, arm against arm, the same text in every pair | 100 | 6 | 0.9961 | 1.556e-04 | 3.491e-06 | 3.272e-05 |
| E2 | the same at depth 2 | 100 | 6 | 1.0112 | 3.914e-04 | 5.242e-06 | 3.114e-05 |
| PC1 | depth 1 against the baseline | 100 | 6 | 1.3028 | 2.793e-03 | 7.897e-07 | 1.838e-05 |
| PC2 | depth 2 against the baseline | 100 | 6 | 1.3857 | 1.179e-02 | 9.708e-06 | 2.418e-05 |
| CH | depth 1 against depth 2 | 100 | 6 | 0.9402 | 4.082e-03 | 9.491e-06 | 2.745e-05 |
| A12 | Phase A and A2: depth 1 against depth 2 | 40 | 10 | 0.9646 | 2.923e-03 | 1.054e-05 | 2.835e-05 |
| A23 | Phase A and A2: depth 2 against depth 3 | 40 | 10 | 1.0813 | 1.580e-03 | 5.134e-06 | 3.310e-05 |
| A24 | Phase A and A2: depth 2 against depth 4 | 40 | 8 | 1.1929 | 2.132e-03 | 8.342e-06 | 1.912e-05 |
| A34 | Phase A and A2: depth 3 against depth 4 | 40 | 9 | 1.1024 | 1.327e-03 | 1.569e-05 | 3.274e-05 |
| A13 | Phase A and A2: depth 1 against depth 3 | 40 | 11 | 1.0430 | 5.896e-03 | 8.531e-06 | 3.434e-05 |
| A14 | Phase A and A2: depth 1 against depth 4 | 40 | 10 | 1.1485 | 7.375e-03 | 4.303e-06 | 2.517e-05 |
| APC3 | Phase A and A2: depth 3 against the baseline | 40 | 10 | 1.2516 | 1.417e-02 | 5.832e-06 | 3.384e-05 |
| APC4 | Phase A and A2: depth 4 against the baseline | 40 | 9 | 1.1368 | 1.682e-02 | 1.046e-05 | 1.941e-05 |

Phase H's prompt term for depth 1 against depth 2 is 1.40 times Phase A's. Comparisons with depth 3 or 4 take Phase A's terms each multiplied by Phase H's over Phase A's for depth 1 against depth 2 (CH over A12); the head effect takes E1 and E2, a change of drafts at one depth with the text unchanged, which is what the smoke test showed the new head to be.

## The design and its cost

From Phase H's run: an arm-run took 18.1 s beyond its requests and a request 0.116 s beyond its decode. Phase H's three #33778 arms take their own decode times; every other arm the baseline's decode time over its modelled ratio, the slowest and fastest of the four scenarios. The runner's Williams square (`bench/retest_runner.py`, `williams_square`) has one block for each arm, two for each when the number of arms is odd, and it refuses a truncated square.

| design | arms | blocks | a block, min | the run, h |
|---|---|---|---|---|
| eight, no old depth 3 (registered) | 8 | 8 | 37.4 to 38.4 | 4.99 to 5.12 |
| eight, old depth 3 in place of old depth 1 | 8 | 8 | 37.3 to 38.3 | 4.98 to 5.11 |
| nine, old depths 1 to 3 | 9 | 18 | 42.0 to 43.1 | 12.61 to 12.92 |
| ten, old depths 1 to 4 | 10 | 10 | 47.0 to 48.1 | 7.84 to 8.01 |

The registered design: 8 arms, one 8 x 8 Williams square, 8 blocks, 6,400 requests, 4.99 to 5.12 h before the pilot, crashes and retries; above 5 h by 0.12 h at the slow end. Loading a file that is not in the page cache adds to an arm-run's start; it is not in these figures.

## Precision at B = 8 (and at Phase H's 6), in per cent of the ratio

| comparison | level | stand-in | half-width, B = 8 | B = 6 | detects with probability 0.80, B = 8 |
|---|---|---|---|---|---|
| known negative, per block over prompts | 90 % | K | 0.06 % | 0.08 % | |
| depth 1 against the new baseline | 98.75 % | PC | 1.36 % | 1.36 % | 1.81 % |
| depth 2 against the new baseline | 98.75 % | PC | 2.82 % | 2.82 % | 3.77 % |
| depth 3 against the new baseline | 98.75 % | APC (scaled) | 3.65 % | 3.65 % | 4.89 % |
| depth 4 against the new baseline | 98.75 % | APC (scaled) | 3.99 % | 3.99 % | 5.35 % |
| the head at depth 1 | 97.5 % | E1 | 0.33 % | 0.35 % | 0.45 % |
| the head at depth 2 | 97.5 % | E2 | 0.49 % | 0.51 % | 0.68 % |
| depth 1 against depth 2 (choice, two-sided level whose upper end is the one-sided bound) | 96.67 % | CH | 1.41 % | 1.42 % | 1.97 % |
| depth 2 against depth 3 (choice, two-sided level whose upper end is the one-sided bound) | 96.67 % | A23 (scaled) | 1.03 % | 1.04 % | 1.44 % |
| depth 3 against depth 4 (choice, two-sided level whose upper end is the one-sided bound) | 96.67 % | A34 (scaled) | 0.98 % | 0.99 % | 1.36 % |
| depth 2 against depth 4 (choice, two-sided level whose upper end is the one-sided bound) | 96.67 % | A24 (scaled) | 1.20 % | 1.21 % | 1.68 % |
| depth 1 against depth 3 (choice, two-sided level whose upper end is the one-sided bound) | 96.67 % | A13 (scaled) | 1.99 % | 1.99 % | 2.78 % |
| depth 1 against depth 4 (choice, two-sided level whose upper end is the one-sided bound) | 96.67 % | A14 (scaled) | 2.22 % | 2.22 % | 3.10 % |
| the post's claim: depth 3 against depth 2 | 97.5 % | A23 (scaled) | 1.09 % | 1.10 % | 1.50 % |
| the post's claim: depth 4 against depth 2 | 97.5 % | A24 (scaled) | 1.27 % | 1.28 % | 1.75 % |
| the switch, the new head at depth 2 against the old at depth 2 | 95 % | E2 | 0.43 % | 0.44 % | 0.61 % |
| the switch, the new head at depth 3 against the old at depth 2 | 95 % | A23 (scaled) | 0.95 % | 0.95 % | 1.36 % |

A depth is shown more than 2 % slower than the reference when its estimate is below about 0.9664 (depth 1 against 2), 0.9700 (depth 2 against 3), 0.9705 (depth 3 against 4): its one-sided 98.33 % upper bound below 0.98, Phase A's one-sided 95 % with Bonferroni over the other three depths.

## What each scenario gives

Each estimate taken as normal about the scenario's ratio with the planning standard error at B = 8; the reference is the scenario's fastest new depth, and the depths' 'near' events are taken as independent.

| scenario | new ratios, depths 1 to 4 | reference | chosen: depth 1 / 2 / 3 / 4 | eligible, each depth | head at depth 1: slower / faster | head at depth 2: slower / faster | depth 3 against 2: faster / slower | depth 4 against 2: faster / slower |
|---|---|---|---|---|---|---|---|---|
| U-low | 1.2895, 1.4854, 1.5500, 1.4554 | 3 | 0.000 / 0.006 / 0.994 / 0.000 | 1.000, 1.000, 1.000, 1.000 | 1.000 / 0.000 | 0.000 / 1.000 | 1.000 / 0.000 | 0.000 / 0.919 |
| U-high | 1.2895, 1.4854, 1.5500, 1.5696 | 4 | 0.000 / 0.000 / 1.000 / 0.000 | 1.000, 1.000, 1.000, 1.000 | 1.000 / 0.000 | 0.000 / 1.000 | 1.000 / 0.000 | 1.000 / 0.000 |
| S-low | 1.2926, 1.4121, 1.4419, 1.3490 | 3 | 0.000 / 0.978 / 0.022 / 0.000 | 1.000, 1.000, 1.000, 1.000 | 0.999 / 0.000 | 0.000 / 1.000 | 0.983 / 0.000 | 0.000 / 1.000 |
| S-high | 1.2926, 1.4121, 1.4419, 1.4297 | 3 | 0.000 / 0.978 / 0.022 / 0.000 | 1.000, 1.000, 1.000, 1.000 | 0.999 / 0.000 | 0.000 / 1.000 | 0.983 / 0.000 | 0.486 / 0.000 |

The switch (the new head at the depth chosen against the old head at depth 2, 95 %), probability it shows the new head slower: U-low 0.000 (depth 3), U-high 0.000 (depth 3), S-low 0.000 (depth 2), S-high 0.000 (depth 2).

## unsloth's account by position, at depth 2

unsloth: the gain comes from draft tokens 2 and 3; the first draft's share moved by -0.02. Scored here at depth 2, the deepest depth both heads run: the account holds at position 1 if the share moves by no more than 0.03 either way, and at position 2 if it rises by more than 0.03.

| source | position 1, old to new | change | position 2, old to new | change |
|---|---|---|---|---|
| U | 0.804 to 0.786 | -0.018 | 0.473 to 0.656 | +0.183 |
| S | 0.804 to 0.729 | -0.075 | 0.473 to 0.592 | +0.119 |

## Predictions, as registered

The outcomes registered are those of S, the factors the smoke test measured on this card and file; U's, from another card and file, are given beside them. Ranges are of point estimates rounded to two decimals, half up (analysis/d_report.py's round2), over all four scenarios and, for the head, T.

1. The known negative holds: the two baselines' 90 % interval lies inside 0.99 to 1.01 (half-width about 0.06 %), and their texts are the same in all 800 pairs. In the smoke test the new baseline ran at 0.9887 of the old one's rate, geometric mean of two requests, with the same text.
2. Every new MTP arm is faster than the new baseline and eligible; old depth 1 and old depth 2 round to 1.30 and 1.39 over the old baseline, as in Phase H.
3. Ratios to the new baseline: depth 1 1.29; depth 2 1.41 to 1.49; depth 3 1.44 to 1.55; depth 4 1.35 to 1.57.
4. The head, new over old, arm against arm: depth 1 0.99, slower; depth 2 1.01 to 1.07, faster (depth 3, not run: 1.12 to 1.20). Probability of the verdict: depth 1 U-low 1.000, U-high 1.000, S-low 0.999, S-high 0.999; depth 2 U-low 1.000, U-high 1.000, S-low 1.000, S-high 1.000. At each depth the two heads' texts are the same in every pair.
5. Phase A's rule on the new head chooses depth 2, with probability 0.978 (S-low), 0.978 (S-high); with U's factors it chooses depth 3 (0.994, U-low), depth 3 (1.000, U-high). The reference, the fastest depth, is depth 3 in S.
6. The post's claim (depth 2 the fastest, 3 and 4 slower) fails: depth 3 against depth 2 faster (probability of faster 1.000 (U-low), 1.000 (U-high), 0.983 (S-low), 0.983 (S-high)); depth 4 against depth 2 not predicted, since it turns on the fourth position, which no source measured for the new head (probability of slower 0.919 (U-low), 0.000 (U-high), 1.000 (S-low), 0.000 (S-high)).
7. unsloth's account at depth 2 fails at position 1 (-0.075), holds at position 2 (+0.119); with U's factors it holds at position 1 (-0.018), holds at position 2 (+0.183).
8. The switch does not show the new head slower (probability of slower 0.000 (U-low), 0.000 (U-high), 0.000 (S-low), 0.000 (S-high)), so later phases use the new file at depth 2.
