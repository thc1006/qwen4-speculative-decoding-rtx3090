# Phase M: predictions and planning figures

Written by `analysis/m_predictions.py`. A derivation, not evidence; every input is named where it is read.

## The smoke test (not Phase M data)

`results/pilot/msmoke_20261210`: two prompts outside Phase H's set, one request each after a warm-up, 512 tokens, not streamed, greedy; old and new shard 1 on the #33778 build.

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
At each depth the two heads' texts are the same for both prompts; the drafts differ (the counts above), the accepted text does not. Acceptance by position is the unweighted mean over a server's requests of each request's `acc per pos` line, the share of its steps that accepted each position, not the server's lifetime `#acc rate/pos` line.
The smoke test's own difference in differences, each file's MTP server over the same file's baseline, new over old, geometric mean of the two prompts: depth 1 0.9986, depth 2 1.0180, depth 3 1.1203 (D below); it removes the baselines' offset, which tokens a step (T) never carried.

## unsloth's figures

Built-in head, three draft tokens, one B200, UD-Q4_K_XL: shares by draft position 0.87 / 0.49 / 0.16 before and 0.85 / 0.68 / 0.54 after; one plus them is 2.52 and 3.07, the stated mean accepted lengths 2.51 and 3.07. Their ratio is 1.2231; the rates' ratio is 1.1494 (220.8 over 192.1 tokens/s, speedups 1.3104 and 1.5061 over 146.6). With c(N) the same for both heads the two ratios would be equal; in unsloth's table the rate rose by 0.69 of the mean accepted length's rise, in logs. In the smoke test at depth 3 the rate rose by 1.1076 and tokens a step by 1.1156.
Factors by position, new over old: 0.9770, 1.3878, 3.3750.

## The model

Old head on Phase H's prompts and build (`analysis/h_report_h1_20261209_021336.md`): shares by position 0.815 at depth 1 and 0.804, 0.473 at depth 2, step costs 1.393 and 1.644. Depth 3 was not run there: its shares continue the depth-2 ones with Phase A's conditional rate at position 3 (0.291). Step costs at depths 3 and 4 are the depth-2 cost times Phase A's c(N) / c(2) (1.825 / 1.600 and 2.006 / 1.600); at depth 5, which nothing has run, Phase A's c(4) plus its last step, 2.187 / 1.600 (modelled).

New head, two sources of factors by position: U, unsloth's (the same at every depth); S, the smoke test's at the same depth (depths 4 and 5 take depth 3's). No source has measured the new head at positions 4 and 5: each takes the share before it times a conditional rate, low, Phase A's old 0.201 at position 4, or high, the new head's own at position 3. Depths 4 and 5 are modelled only.

| depth | c(N) | old shares | old ratio | U-low shares | U-low ratio | U-low head effect | U-high shares | U-high ratio | U-high head effect | S-low shares | S-low ratio | S-low head effect | S-high shares | S-high ratio | S-high head effect |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.393 | 0.815 | 1.3029 | 0.796 | 1.2895 | 0.9897 | 0.796 | 1.2895 | 0.9897 | 0.801 | 1.2926 | 0.9921 | 0.801 | 1.2926 | 0.9921 |
| 2 | 1.644 | 0.804, 0.473 | 1.3850 | 0.786, 0.656 | 1.4854 | 1.0724 | 0.786, 0.656 | 1.4854 | 1.0724 | 0.729, 0.592 | 1.4121 | 1.0195 | 0.729, 0.592 | 1.4121 | 1.0195 |
| 3 | 1.875 | 0.804, 0.473, 0.138 | 1.2877 | 0.786, 0.656, 0.465 | 1.5500 | 1.2037 | 0.786, 0.656, 0.465 | 1.5500 | 1.2037 | 0.727, 0.596, 0.381 | 1.4419 | 1.1198 | 0.727, 0.596, 0.381 | 1.4419 | 1.1198 |
| 4 (modelled) | 2.061 |  |  | 0.786, 0.656, 0.465, 0.093 | 1.4554 |  | 0.786, 0.656, 0.465, 0.329 | 1.5696 |  | 0.727, 0.596, 0.381, 0.077 | 1.3490 |  | 0.727, 0.596, 0.381, 0.243 | 1.4297 |  |
| 5 (modelled) | 2.247 |  |  | 0.786, 0.656, 0.465, 0.093, 0.019 | 1.3433 |  | 0.786, 0.656, 0.465, 0.329, 0.233 | 1.5432 |  | 0.727, 0.596, 0.381, 0.077, 0.015 | 1.2442 |  | 0.727, 0.596, 0.381, 0.243, 0.155 | 1.3804 |  |

The model's old ratios at depths 1 and 2 are Phase H's own (1.3029 and 1.3850, from tokens a step over step cost). The head effect at depths 1 to 3 does not depend on positions 4 and 5. T, the smoke test's tokens a step taken whole: depth 1 0.9933, depth 2 1.0081, depth 3 1.1156.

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

Phase H's prompt term for depth 1 against depth 2 is 1.40 times Phase A's. Comparisons with depth 3 or 4 take Phase A's terms each multiplied by Phase H's over Phase A's for depth 1 against depth 2 (CH over A12); a comparison with depth 5, which nothing has run, takes the same comparison with depth 4 in its place (A34 for depth 4 against depth 5). The head takes E1 and E2 at depths 1 and 2, a change of drafts at one depth with the text unchanged, which is what the smoke test showed the new head to be; at depth 3, which Phase H did not run, A23 (scaled), a change of drafts by a whole depth, as the upper stand-in, with E2 beside it as the lower.

## The design and its cost

From Phase H's run: an arm-run took 18.1 s beyond its requests and a request 0.116 s beyond its decode. Phase H's three #33778 arms take their own decode times; the old head at depth 3 the baseline's decode time over its modelled ratio, and every new arm the same with the slowest and fastest of the four scenarios. The runner's Williams square (`bench/retest_runner.py`, `williams_square`) has one block for each arm, two for each when the number of arms is odd, and it refuses a truncated square.

| design | arms | blocks | a block, min | the run, h |
|---|---|---|---|---|
| ten (registered) | 10 | 10 | 46.0 to 47.8 | 7.67 to 7.97 |
| nine, without new depth 5 | 9 | 18 | 42.0 to 43.1 | 12.61 to 12.92 |
| eight, without old depth 3 and new depth 5 | 8 | 8 | 37.4 to 38.4 | 4.99 to 5.12 |

The registered design: 10 arms, one 10 x 10 Williams square, 10 blocks, 10,000 requests, 7.67 to 7.97 h before the pilot, crashes and retries; within 8 h by 0.03 h at the slow end. Loading a file that is not in the page cache adds to an arm-run's start; it is not in these figures.

## Precision at B = 10 (and at Phase H's 6), in per cent of the ratio

| comparison | level | stand-in | half-width, B = 10 | B = 6 | detects with probability 0.80, B = 10 |
|---|---|---|---|---|---|
| known negative, per block over prompts | 90 % | K | 0.05 % | 0.08 % | |
| depth 1 against the new baseline | 99 % | PC | 1.40 % | 1.40 % | 1.86 % |
| depth 2 against the new baseline | 99 % | PC | 2.91 % | 2.91 % | 3.86 % |
| depth 3 against the new baseline | 99 % | APC (scaled) | 3.77 % | 3.77 % | 5.01 % |
| depth 4 against the new baseline | 99 % | APC (scaled) | 4.12 % | 4.12 % | 5.48 % |
| depth 5 against the new baseline | 99 % | APC4 (scaled, for depth 5) | 4.12 % | 4.12 % | 5.48 % |
| the head at depth 1, difference in differences | 98.33 % | E1 + K | 0.35 % | 0.39 % | 0.47 % |
| the head at depth 2, difference in differences | 98.33 % | E2 + K | 0.52 % | 0.55 % | 0.71 % |
| the head at depth 3, difference in differences | 98.33 % | A23 (scaled) + K | 1.17 % | 1.18 % | 1.57 % |
| the head at depth 3, difference in differences, lower stand-in | 98.33 % | E2 + K | 0.52 % | 0.55 % | 0.71 % |
| the head at depth 1, arm against arm (described) | 98.33 % | E1 | 0.34 % | 0.37 % | 0.46 % |
| the head at depth 2, arm against arm (described) | 98.33 % | E2 | 0.52 % | 0.54 % | 0.70 % |
| the head at depth 3, arm against arm (described) | 98.33 % | A23 (scaled) | 1.16 % | 1.17 % | 1.57 % |
| depth 1 against depth 2 (choice, two-sided level whose upper end is the one-sided bound) | 97.5 % | CH | 1.48 % | 1.49 % | 2.04 % |
| depth 2 against depth 3 (choice, two-sided level whose upper end is the one-sided bound) | 97.5 % | A23 (scaled) | 1.09 % | 1.10 % | 1.49 % |
| depth 3 against depth 4 (choice, two-sided level whose upper end is the one-sided bound) | 97.5 % | A34 (scaled) | 1.02 % | 1.05 % | 1.40 % |
| depth 4 against depth 5 (choice, two-sided level whose upper end is the one-sided bound) | 97.5 % | A34 (scaled, for depth 5) | 1.02 % | 1.05 % | 1.40 % |
| depth 2 against depth 4 (choice, two-sided level whose upper end is the one-sided bound) | 97.5 % | A24 (scaled) | 1.27 % | 1.28 % | 1.74 % |
| depth 2 against depth 5 (choice, two-sided level whose upper end is the one-sided bound) | 97.5 % | A24 (scaled, for depth 5) | 1.27 % | 1.28 % | 1.74 % |
| depth 3 against depth 5 (choice, two-sided level whose upper end is the one-sided bound) | 97.5 % | A34 (scaled, for depth 5) | 1.02 % | 1.05 % | 1.40 % |
| depth 1 against depth 3 (choice, two-sided level whose upper end is the one-sided bound) | 97.5 % | A13 (scaled) | 2.10 % | 2.10 % | 2.89 % |
| the post's claim: depth 3 against depth 2 | 98.33 % | A23 (scaled) | 1.16 % | 1.17 % | 1.57 % |
| the post's claim: depth 4 against depth 2 | 98.33 % | A24 (scaled) | 1.35 % | 1.37 % | 1.83 % |
| the post's claim: depth 5 against depth 2 | 98.33 % | A24 (scaled, for depth 5) | 1.35 % | 1.37 % | 1.83 % |
| the switch, difference in differences, the new head at depth 2 against the old at depth 2 | 95 % | E2 + K | 0.43 % | 0.45 % | 0.61 % |
| the switch, difference in differences, the new head at depth 3 against the old at depth 2 | 95 % | A23 (scaled) + K | 0.95 % | 0.96 % | 1.36 % |

A depth is shown more than 2 % slower than the reference when its estimate is below about 0.9657 (depth 1 against 2), 0.9695 (depth 2 against 3), 0.9701 (depth 3 against 4), 0.9701 (depth 4 against 5): its one-sided 98.75 % upper bound below 0.98, Phase A's one-sided 95 % with Bonferroni over the other 4 depths.

The known negative's rate part holds (its 90 % interval within 0.99 to 1.01) with probability 1.000 if the true ratio is 1.000, 1.000 if the true ratio is 0.995, 0.000 if the true ratio is 0.989, at B = 10 with K's terms. A file-level offset inside the margin would leave the head's difference in differences largely unchanged: it divides each file's MTP arm by the same file's baseline, and only the part of a step spent drafting keeps the offset (below).

## What each scenario gives

Each estimate taken as normal about the scenario's ratio with the planning standard error at B = 10; the reference is the scenario's fastest new depth, and the depths' 'near' events are taken as independent. Depths 4 and 5 enter with their modelled ratios.

| scenario | new ratios, depths 1 to 5 | reference | chosen: depth 1 / 2 / 3 / 4 / 5 | eligible, each depth | head at depths 1 / 2 / 3: slower, faster | depths 3 / 4 / 5 against 2: faster, slower |
|---|---|---|---|---|---|---|
| U-low | 1.2895, 1.4854, 1.5500, 1.4554, 1.3433 | 3 | 0.000 / 0.007 / 0.993 / 0.000 / 0.000 | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 0.000 / 0.000, 1.000 / 0.000, 1.000 | 1.000, 0.000 / 0.000, 0.894 / 0.000, 1.000 |
| U-high | 1.2895, 1.4854, 1.5500, 1.5696, 1.5432 | 4 | 0.000 / 0.000 / 1.000 / 0.000 / 0.000 | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 0.000 / 0.000, 1.000 / 0.000, 1.000 | 1.000, 0.000 / 1.000, 0.000 / 1.000, 0.000 |
| S-low | 1.2926, 1.4121, 1.4419, 1.3490, 1.2442 | 3 | 0.000 / 0.983 / 0.017 / 0.000 / 0.000 | 1.000, 1.000, 1.000, 1.000, 1.000 | 0.999, 0.000 / 0.000, 1.000 / 0.000, 1.000 | 0.976, 0.000 / 0.000, 1.000 / 0.000, 1.000 |
| S-high | 1.2926, 1.4121, 1.4419, 1.4297, 1.3804 | 3 | 0.000 / 0.983 / 0.017 / 0.000 / 0.000 | 1.000, 1.000, 1.000, 1.000, 1.000 | 0.999, 0.000 / 0.000, 1.000 / 0.000, 1.000 | 0.976, 0.000 / 0.425, 0.000 / 0.000, 0.952 |

The switch (the new head at the depth chosen against the old head at depth 2, 95 %), probability it shows the new head slower: U-low 0.000 (depth 3), U-high 0.000 (depth 3), S-low 0.000 (depth 2), S-high 0.000 (depth 2).

## unsloth's account by position, at depth 3

unsloth: the gain comes from draft tokens 2 and 3; the first draft's share moved by -0.02. Scored at depth 3, unsloth's own three draft tokens, on the old and new head in this run: the account holds at position 1 if the share moves by no more than 0.03 either way, and at positions 2 and 3 if each rises by more than 0.03. The old head's share at position 3 is modelled (above).

| source | position 1, old to new | change | position 2, old to new | change | position 3, old to new | change |
|---|---|---|---|---|---|---|
| U | 0.804 to 0.786 | -0.018 | 0.473 to 0.656 | +0.183 | 0.138 to 0.465 | +0.327 |
| S | 0.804 to 0.727 | -0.077 | 0.473 to 0.596 | +0.123 | 0.138 to 0.381 | +0.243 |

## Depth 3 over depth 2 on the new head

In the smoke test the new head at depth 3 ran at 1.063 of its rate at depth 2 (geometric mean of the two prompts, a proof and a code task, the kinds on which Phase A's and Phase H's MTP gains were largest); the model on Phase H's prompts gives 1.043 (U-low), 1.043 (U-high), 1.021 (S-low), 1.021 (S-high). If this run's depth 3 over depth 2 is like the smoke test's, depth 2 is shown more than 2 % slower and prediction 5 fails.

## The head by source, and the switch against an offset between the baselines

T is the smoke test's tokens a step, new over old; D its difference in differences of rates. Probability that the head's 98.33 % interval shows it slower / faster:

| source | depth 1 | depth 2 | depth 3 |
|---|---|---|---|
| U-low | 0.9897: 1.000 / 0.000 | 1.0724: 0.000 / 1.000 | 1.2037: 0.000 / 1.000 |
| U-high | 0.9897: 1.000 / 0.000 | 1.0724: 0.000 / 1.000 | 1.2037: 0.000 / 1.000 |
| S-low | 0.9921: 0.999 / 0.000 | 1.0195: 0.000 / 1.000 | 1.1198: 0.000 / 1.000 |
| S-high | 0.9921: 0.999 / 0.000 | 1.0195: 0.000 / 1.000 | 1.1198: 0.000 / 1.000 |
| T | 0.9933: 0.986 / 0.000 | 1.0081: 0.000 / 0.911 | 1.1156: 0.000 / 1.000 |
| D | 0.9986: 0.075 / 0.000 | 1.0180: 0.000 / 1.000 | 1.1203: 0.000 / 1.000 |

An offset between the baselines confined to the main model's forward pass is cancelled by a difference in differences only for the part of a step spent there: |log(1/c + k (1 - 1/c))| of it remains if the old file's pass carries it and |log(1/c + (1 - 1/c) / k)| if the new file's does, k the new baseline over the old and c the arm's step cost (planning: 1.393 at depth 1, 1.644 at depth 2, 1.875 at depth 3); the larger of the two, in per cent of the ratio, at true baseline ratios 0.995 and 0.989: depth 1 0.14 % and 0.31 %; depth 2 0.20 % and 0.43 %; depth 3 0.23 % and 0.52 %.

The switch at depth 2 (95 %), probability it shows the new file slower, with the head at depth 2 as each source gives it and the new baseline at each true ratio to the old one. As a difference in differences only the remainder above is left, taken here against the new file; arm against arm the whole offset is.

| head at depth 2 | difference in differences, baselines at 1.000, 0.995, 0.989 | arm against arm, the same |
|---|---|---|
| S-low: 1.0195 | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.000 |
| T: 1.0081 | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.277 |
| D: 1.0180 | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.000 |

The head at depth 1 at T's 0.9933, probability it is shown slower with the remainder toward the new file / toward the old, at true baseline ratios 1.000, 0.995, 0.989: 0.986 / 0.986, 0.890 / 0.999, 0.513 / 1.000.

The guard, under this model (an offset only in the main model's forward pass). r is the larger of |log(1/c + k (1 - 1/c))| with the old arm's c and |log(1/c + (1 - 1/c) / k)| with the new arm's; with the planning step costs, at k of 1.000, 0.995, 0.992, 0.989: depth 1 0.00 %, 0.14 %, 0.23 %, 0.31 %; depth 2 0.00 %, 0.20 %, 0.32 %, 0.43 %; depth 3 0.00 %, 0.23 %, 0.38 %, 0.52 %; the switch with the new file at depth 1 (old depth 2 against new depth 1), 0.00 %, 0.20 %, 0.31 %, 0.43 %. Below, each figure is at |log k| equal to that at those four k, with k below 1 / above 1, and with the whole remainder in the estimate / none of it.

- a true head of 1.000 with the whole remainder in its estimate: k below 1 (k = 1.000, 0.995, 0.992, 0.989, 0.970), shown faster without the guard / with it, depth 1 0.007, 0.072, 0.194, 0.395, 1.000 / 0.007, 0.007, 0.007, 0.007, 0.007; depth 2 0.007, 0.065, 0.168, 0.342, 0.999 / 0.007, 0.007, 0.007, 0.007, 0.007; depth 3 0.007, 0.026, 0.050, 0.089, 0.717 / 0.007, 0.007, 0.007, 0.007, 0.007; k above 1 (|log k| the same), shown slower without the guard / with it, depth 1 0.007, 0.072, 0.194, 0.395, 1.000 / 0.007, 0.007, 0.007, 0.007, 0.007; depth 2 0.007, 0.065, 0.168, 0.342, 0.999 / 0.007, 0.007, 0.007, 0.007, 0.007; depth 3 0.007, 0.026, 0.050, 0.089, 0.717 / 0.007, 0.007, 0.007, 0.007, 0.007;
- S-low, the head at depth 2 shown faster: 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000;
- S-low, the head at depth 3 shown faster: 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000;
- D, the head at depth 2 shown faster: 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000;
- D, the head at depth 3 shown faster: 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000 / 1.000, 1.000, 1.000, 1.000;
- the head at depth 1 at T's 0.9933 blocks the move: 0.986, 0.986, 0.986, 0.986 / 0.986, 0.999, 1.000, 1.000 / 0.986, 1.000, 1.000, 1.000 / 0.986, 0.999, 1.000, 1.000; with the verdicts' convention instead, above 1 and none of the remainder, it would block it with probability 0.986, 0.890, 0.736, 0.513;
- the switch at depth 2 at T's 1.0081 shows the new file slower: 0.000, 0.000, 0.000, 0.000 / 0.000, 0.000, 0.000, 0.000 / 0.000, 0.000, 0.002, 0.044 / 0.000, 0.000, 0.000, 0.000.

## Text identity of two servers that should decode alike

Phase A and A2, two identical servers with the clock offsets: 198 of 200, 239 of 240 pairs the same, 3 of 440 differing, about 6.8 in 1,000 pairs. Phase H, the two builds' baselines at stock clocks: 600 of 600 the same.

## Predictions, as registered

The outcomes registered are those of S, the factors the smoke test measured on this card and file, and, for the head, of every source that bears on it; U's, from another card and file, are given beside them. Ranges are of point estimates rounded to two decimals, half up (analysis/d_report.py's round2), over all four scenarios and, for the head, T and D. The numbered list is the registration's text, word for word.

1. The known negative holds: its 90 % interval lies within 0.99 to 1.01, and no judged prompt's two baselines differ in text. At ten blocks it holds on rate with probability 1.000 if the true ratio is 1.000, 1.000 at 0.995 and 0.000 at 0.989.
2. Every new MTP arm at depths 1 to 3 is faster than the new baseline and eligible. The old arms at depths 1 and 2 round to 1.30 and 1.39 over the old baseline, as in Phase H (scored on the point estimates).
3. Ratios to the new baseline, point estimates rounded to two decimals: depth 1 1.29, depth 2 1.41 to 1.49, depth 3 1.44 to 1.55. Depths 4 and 5 are not predicted (modelled: 1.35 to 1.57 and 1.24 to 1.54).
4. The head, Phase H's difference in differences: at depth 1 it rounds to 0.99 to 1.00, and whether it is shown slower is not predicted: U-low, U-high, S-low, S-high and T put it near 0.99, shown slower, and the smoke test's own difference in differences at 0.9986, not shown either way. At depth 2 it rounds to 1.01 to 1.07 and at depth 3 to 1.12 to 1.20, each shown faster. At each depth the two heads' texts are the same in every pair (scored on the count).
5. Phase A's rule on the new head chooses depth 2 (scored on the depth chosen; the reference is reported, not scored). S gives it with probability 0.983, with depth 3 the reference; U gives depth 3.
6. The post's claim fails: depth 3 is shown faster than depth 2 (probability 0.976 in S, 1.000 in U). Depths 4 and 5 against depth 2 are not predicted.
7. unsloth's account at depth 3 fails at position 1 (S: -0.077) and holds at positions 2 and 3 (+0.123 and +0.243), scored on the shares' point estimates; U's factors give -0.018, +0.183 and +0.327, where it holds at all three.
8. The switch does not show the new file slower (scored on the switch alone), so later phases use the new file at the depth the rule chooses. Whether the settings at depth 1 move to the new file is not predicted, since it turns on the head at depth 1 (prediction 4).

Probabilities of the head's verdicts and of the switch are in the tables above.

## The registration's rules, word for word

Each paragraph or list item is one line here and one unit of the registration, which quotes them in this order within each part.

### rules

**Rules.** Phase H's "Rules" apply, with its resume, retry rounds, crash classes P, D and O and crash rule, each MTP arm tested against its own file's baseline, with these changes:
- A request's server must name its own build's commit, have its own build's libraries and name its arm's file as the model it loads.
- A request unanswered within 120 s while its server lives is a hang, the same rule as Phase H's.
- A prompt is left out of every comparison if any counted request for it fails Phase A's 32-token or ending rule. A comparison needs, for each prompt kept, four of the ten blocks in which both of its requests counted (for the head and the switch, all four); with more than ten of the 100 prompts left out or short of blocks it is not judged.

### no verdict

No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest of the square or a retry that differs from the registered one, a prompt file whose sha256 differs from the one above, a build whose tree or libraries differ from its record, or a model file whose sha256 differs from the one above. A known negative that fails withholds less (Analysis).

### analysis

**Analysis.** Rate: `predicted_n / predicted_ms` per request, as in Phase A. Tokens a step: (n - 1) / (n - 1 - accepted) per request, as in Phase H. Each comparison is Phase H's estimator: the log ratio of two arms' requests for a prompt in one block, averaged over the blocks where both counted and then over prompts, with Phase A's prompt and block terms and Welch-Satterthwaite degrees of freedom. Families, Bonferroni within each over its comparisons, as in Phases A, H and I. No correction is made across families: each answers its own question and is read alone, and the decision reads each family for its own part, as Phase H's decision did.

### known negative

- **Known negative:** `baseline-pr33778-mtp1207` against `baseline-pr33778`, in two parts. Rate: per block over prompts, as Phase A's noise floor, the 90 % interval must lie within 0.99 to 1.01. Text: every prompt is read, including one left out of the comparisons by the 32-token or ending rule, and a prompt is judged when both baselines counted in at least four of the same blocks; its two baselines differ when their texts differ in every such block, and the part holds when no judged prompt's do. A difference between the files is deterministic under greedy decoding and would recur in every block, while a difference that comes and goes is the server's own. Phase H's two builds, at stock clocks as here, gave the same text in all 600 baseline pairs; Phase A's two identical servers, with the clock offsets, in 198 of 200 pairs and A2's in 239 of 240, a rate at which about 6.8 pairs in 1,000 would differ by chance. Requiring a majority of blocks instead of all would count such chance differences that happen to cluster. Differences in some blocks only are described, beside each baseline's own agreement with itself across blocks. If the text part fails, or the known negative is not judged, the files are not shown to decode the main model alike: the head and the switch give no verdicts, and the decision is the one taken without verdicts (Decision); the comparisons within the new file (the positive control, the choice and the post's claim) are still judged. If the rate part fails alone, nothing is withheld: the head, the switch and the move of the depth-1 settings are each judged with the guard (Decision), as they are when the rate part holds; the offset is reported.

### positive control

- **Positive control and eligibility:** each `spec-mtpe-nN-pr33778-mtp1207` against `baseline-pr33778-mtp1207`, 99 % (Bonferroni over five depths). An arm is faster when the interval lies above 1; a depth is eligible when its lower bound is above 1.01.

### head

- **The head:** Phase H's difference in differences. At depth N, per prompt and block, the log ratio of `spec-mtpe-nN-pr33778-mtp1207` to `baseline-pr33778-mtp1207` less that of `spec-mtpe-nN-pr33778` to `baseline-pr33778`, decode rate, for N = 1, 2 and 3, 98.33 % (Bonferroni over three depths), with the guard (Decision): faster, slower, or not shown either way; the interval as estimated is described. The known negative's margin, 1 %, is about the size of the effect predicted at depth 1, so a file-level offset the known negative passes could alone decide a verdict arm against arm; the difference in differences largely cancels such an offset (one confined to the main model's forward pass cancels only in part, since an MTP step also spends time drafting), and also the order in which the square runs the two files' arms. Arm against arm is described. Whether the two heads' texts are the same at each depth is described, not required: in the smoke test they were, at depths 1 to 3. If texts differ, nothing is withheld, since each arm's rate is measured on its own text, as in every phase since A; the count of differing pairs, their first differing characters and the head over the prompts whose texts were the same in every block are reported.

### choice

- **The choice:** Phase A's rule among the new file's depths 1 to 5. The reference is the judged depth with the highest estimate against the new baseline; another depth is near it unless its ratio to the reference has a one-sided 98.75 % upper bound below 0.98 (Phase A's one-sided 95 % with Bonferroni over the other four depths, over the others judged when fewer are), that is, unless it is shown more than 2 % slower; the chosen depth is the smallest near one. A depth not judged, or whose arm fails the crash rule, takes no part. Phase H's choice was Bonferroni-corrected over its two builds; this one is made on one file, so no such correction applies.

### post's claim

- **The post's claim:** `spec-mtpe-nN-pr33778-mtp1207` for N = 3, 4 and 5 against `spec-mtpe-n2-pr33778-mtp1207`, 98.33 % (Bonferroni over three): faster, slower, or not shown. The claim holds when depth 2 has the highest estimate of the five new depths and depths 3, 4 and 5 are all shown slower than it; it fails when any of them is shown faster; otherwise it is not settled.

### switch

- **The switch:** the new file's setting (Decision) against `spec-mtpe-n2-pr33778`, Phase H's setting, as a difference in differences like the head's: the setting's arm over `baseline-pr33778-mtp1207` against `spec-mtpe-n2-pr33778` over `baseline-pr33778`, 95 %; the new file is shown slower when the interval, moved by the guard (Decision), lies below 1. When the setting is no speculation its arm is the new baseline, so the switch compares no speculation with the old file's depth 2. An offset between the baselines cannot come from the files, which are the same outside a layer the baselines do not run. Arm against arm, with the head at depth 2 at the smoke test's tokens a step, 1.0081, baselines at true ratios 1.000, 0.995, 0.989 would show the new file slower with probability 0.000, 0.000, 0.277; as a difference in differences, with what remains of the offset taken against the new file and before the guard, at most 0.000 at each of these offsets. The depth compared was chosen with this run's data, which favours the new file; the switch asks only whether it is shown slower.

### unsloth

**unsloth's account** is scored at depth 3, unsloth's three draft tokens, from the share of steps accepting each draft position: Phase H's reading, the unweighted mean over a depth's requests of each request's `acc per pos` line, not the server's lifetime `#acc rate/pos` line; unsloth's own figures may be pooled over steps. New against old, the account holds at position 1 if the share moves by no more than 0.03 either way (unsloth's moved by 0.02), and at positions 2 and 3 if each rises by more than 0.03. Nothing is decided on it.

### decision

**Decision.** If no verdicts are computed, or the known negative's text part fails or it is not judged, no decision is taken: later phases keep the old file, with Phase H's setting (the #33778 build, depth 2) unless `spec-mtpe-n2-pr33778` fails the crash rule, and then without speculation until a registered rerun, and with depth 1 where they keep depth 1 unless `spec-mtpe-n1-pr33778` fails the crash rule, and then without speculation there until a registered rerun; in a run without `RUN_COMPLETE` the crash rule is read from the arm-runs that completed. The README says why. Otherwise the new file's setting is Phase A's decision on the choice: the chosen depth if it is eligible, otherwise the smallest near depth that is eligible, otherwise no speculation. Then, one rule in order, with the new setting's arm X and `spec-mtpe-n2-pr33778` O:
- if X fails the crash rule: the old file at depth 2, or, if O fails it as well, the old file without speculation until a registered rerun;
- otherwise, if O fails the crash rule: the new file with its setting, the switch not read;
- otherwise: the new file with its setting, unless the switch shows it slower than the old file at depth 2 or is not judged; then the old file at depth 2.
The guard. Under this model, an offset between the baselines that lies only in the main model's forward pass, a difference in differences cancels it only for the part of a step spent there. With k the known negative's estimate (the new baseline over the old), |log(1/c + k (1 - 1/c))| of it remains if the old file's pass carries it, c the old arm's step cost, and |log(1/c + (1 - 1/c) / k)| if the new file's does, c the new arm's. An arm's step cost is its mean tokens a step over its counted requests of kept prompts, divided by its point estimate against its own file's baseline; an arm without speculation keeps none of an offset. k cannot tell which file's pass carries an offset, so r is the larger of the two: for the head at depth N, with the two depth-N arms; for the switch, with `spec-mtpe-n2-pr33778` as the old arm and the new setting's arm as the new. Under this model the remainder can only favour the new file when k is below 1, and only the old one when k is above 1. The head's verdicts take r on that side: with k below 1 the head is shown faster only if its lower end less r is above 1, and with k above 1 it is shown slower only if its upper end plus r is below 1; its other verdicts come from the interval as estimated. The two decisions take r on the old file's side whatever k is: the switch shows the new file slower, and the head at depth 1 blocks the move of the depth-1 settings, when the interval's upper end less r is below 1. A decision moves later phases, and taking r on the remainder's side alone would let k above 1 move the depth-1 settings to a new file truly at 0.9933 at depth 1 with probability 0.487 at k of 1/0.989 with none of the offset in the main model's pass. This holds whether the known negative's rate part passes or fails. With the planning step costs r is 0.14 % at depth 1, 0.20 % at depth 2 and 0.23 % at depth 3 for k of 0.995, and 0.31 %, 0.43 % and 0.52 % for 0.989.
Requests of 65,536 tokens or more keep Phase G's depth 1, and phases with thinking off or requests in flight keep depth 1, as Phase E decided. They move to the new file only if the later phases' setting is on the new file, the head at depth 1 is judged and not shown slower with the guard, as the guard paragraph defines for the move, and `spec-mtpe-n1-pr33778-mtp1207` does not fail the crash rule. Otherwise they stay on the old file at depth 1, unless `spec-mtpe-n1-pr33778` fails the crash rule; then they run without speculation until a registered rerun, even if the new file's depth 1 passed: the head at depth 1 is then not judged, and the move needs it. Both files are kept on disk. The README says which file each setting runs on and why. The setting applies to one request at a time, with thinking on, on prompts below 65,536 tokens, on the #33778 build, measured at stock clocks.

### next

**What the outcome changes next.** Phase I's registration will be revised, before any Phase I data and in a commit of its own, to run on the file chosen here; if this phase's setting is depth 3 or more, Phase I's depth-2 arm becomes that depth. Phase I's load pilot, `results/pilot/iload_20261210_001039`, ran on the old file and its control passed; no Phase I run has taken place. Phases J and K, drafted and not merged, will use the file chosen here.

### predictions

1. The known negative holds: its 90 % interval lies within 0.99 to 1.01, and no judged prompt's two baselines differ in text. At ten blocks it holds on rate with probability 1.000 if the true ratio is 1.000, 1.000 at 0.995 and 0.000 at 0.989.
2. Every new MTP arm at depths 1 to 3 is faster than the new baseline and eligible. The old arms at depths 1 and 2 round to 1.30 and 1.39 over the old baseline, as in Phase H (scored on the point estimates).
3. Ratios to the new baseline, point estimates rounded to two decimals: depth 1 1.29, depth 2 1.41 to 1.49, depth 3 1.44 to 1.55. Depths 4 and 5 are not predicted (modelled: 1.35 to 1.57 and 1.24 to 1.54).
4. The head, Phase H's difference in differences: at depth 1 it rounds to 0.99 to 1.00, and whether it is shown slower is not predicted: U-low, U-high, S-low, S-high and T put it near 0.99, shown slower, and the smoke test's own difference in differences at 0.9986, not shown either way. At depth 2 it rounds to 1.01 to 1.07 and at depth 3 to 1.12 to 1.20, each shown faster. At each depth the two heads' texts are the same in every pair (scored on the count).
5. Phase A's rule on the new head chooses depth 2 (scored on the depth chosen; the reference is reported, not scored). S gives it with probability 0.983, with depth 3 the reference; U gives depth 3.
6. The post's claim fails: depth 3 is shown faster than depth 2 (probability 0.976 in S, 1.000 in U). Depths 4 and 5 against depth 2 are not predicted.
7. unsloth's account at depth 3 fails at position 1 (S: -0.077) and holds at positions 2 and 3 (+0.123 and +0.243), scored on the shares' point estimates; U's factors give -0.018, +0.183 and +0.327, where it holds at all three.
8. The switch does not show the new file slower (scored on the switch alone), so later phases use the new file at the depth the rule chooses. Whether the settings at depth 1 move to the new file is not predicted, since it turns on the head at depth 1 (prediction 4).

### may fail

Prediction 1 may fail: in the smoke test the new baseline ran at 0.9887 of the old one's rate, for a reason not known. Prediction 5 may fail: in S depth 3 is the fastest by about 2 %, so depth 2 is chosen only because it is not shown more than 2 % slower, at 0.9695 the estimate below which it would be; U puts depth 3 well clear, and in the smoke test the new head's depth 3 ran at 1.063 of its depth 2's rate, against 1.021 in S. If this run's depth 3 over depth 2 is like the smoke test's, prediction 5 fails. Under the guard's model, with |log k| equal to that at 1.000, 0.995, 0.992, 0.989, k below 1 and none of the offset in the main model's pass (where the guard costs most): with the head at depth 2 at the smoke test's tokens a step, 1.0081, the switch shows the new file slower with probability 0.000, 0.000, 0.000, 0.000, where arm against arm it would be 0.000, 0.000, 0.277 at 1.000, 0.995, 0.989; depth 2 and depth 3 are shown faster (prediction 4) with probability 1.000, 1.000, 1.000, 1.000 and 1.000, 1.000, 1.000, 1.000 in S, and 1.000, 1.000, 1.000, 1.000 and 1.000, 1.000, 1.000, 1.000 at the smoke test's difference in differences; with the head at depth 1 at 0.9933, the depth-1 settings stay on the old file with probability 0.986, 0.999, 1.000, 1.000. With k above 1 and none of the offset in the pass, the depth-1 settings stay on the old file with probability 0.986, 0.999, 1.000, 1.000 and the switch shows the new file slower with probability 0.000, 0.000, 0.000, 0.000; with the whole of it in the pass, against the new file, 0.986, 1.000, 1.000, 1.000 and 0.000, 0.000, 0.002, 0.044. A true head of 1.000 with the whole remainder in its estimate is shown faster with probability 0.007, 0.007, 0.007 at depths 1 to 3 with the guard, against 0.395, 0.342, 0.089 without it at k of 0.989; with k at 1/0.989 it is shown slower with probability 0.007, 0.007, 0.007 with the guard and 0.395, 0.342, 0.089 without it. Predictions 4 and 7 rest on two smoke-test prompts.

### scoring

Scoring. Prediction 2's old arms, prediction 4's texts and prediction 7 rest on figures outside the families: they are scored on their stated point estimates or counts, and are not scored only when an arm they involve fails the crash rule or the run gives no verdicts. Every other prediction is not scored when a comparison it uses is not judged or gives no verdict, or when it involves an arm that fails the crash rule, with one exception: in a run without verdicts prediction 1 alone is scored, on the known negative's interval and texts, when the known negative was judged and the run's prompt file, build and new file are the registered ones.

## Precision, as registered

At ten blocks: the known negative's 90 % half-width is 0.05 %; the positive control's 99 % half-widths are 1.40 %, 2.91 % and 3.77 % at depths 1 to 3, and 4.12 % at depths 4 and 5; the head's 98.33 % half-widths, as a difference in differences, are 0.35 %, 0.52 % and 1.17 % at depths 1 to 3 (0.52 % at depth 3 with the lower stand-in), detecting effects of 0.47 %, 0.71 % and 1.57 % with probability 0.80, against 0.34 %, 0.52 % and 1.16 % arm against arm; the switch's 95 % half-width, as a difference in differences, is 0.43 % at depth 2 and 0.95 % at depth 3; the post's claim's 98.33 % half-widths are 1.16 % at depth 3 and 1.35 % at depths 4 and 5. A depth is shown more than 2 % slower than the reference when its estimate is below about 0.9657 (depth 1 against 2), 0.9695 (depth 2 against 3) and 0.9701 (depth 3 against 4, and depth 4 against 5).
