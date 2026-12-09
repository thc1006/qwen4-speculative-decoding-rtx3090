# Phase J: predictions and planning figures

Written by `analysis/j_predictions.py`. A derivation, not evidence; every input is named where it is read.

## Inputs from Phase G

`results/g1_20261208_110258`: -c 114,688, 6 blocks, every request of `baseline`, `spec-mtpe-n1`, `spec-mtpe-n2` at 65,536 and 113,664 tokens counted, no cell left out, each arm's length for a (document, level) cell the same in every block.

`bench/g_prompts_manifest_114688.json`: sha256 b1981537e38a28e5c5e7bad220ca62019a6a6f49ee77b31db901f4026c2f0e34; prompt tokens with thinking on:

| level | b1 | c1 | b2 | c2 | b3 | c3 | b4 | c4 |
|---|---|---|---|---|---|---|---|---|
| 65,536 | 65,532 | 65,529 | 65,505 | 65,526 | 65,410 | 65,534 | 65,410 | 65,524 |
| 113,664 | 113,539 | 113,656 | 113,656 | 113,638 | 113,607 | 113,659 | 112,916 | 113,656 |

Each arm-run's order: Phase G's 32 requests with those at 1,024 and 16,384 left out, 16 requests: `g_b1_113664`, `g_b1_65536`, `g_c1_65536`, `g_c1_113664`, `g_b2_65536`, `g_b2_113664`, `g_c2_113664`, `g_c2_65536`, `g_b3_65536`, `g_b3_113664`, `g_c3_113664`, `g_c3_65536`, `g_b4_113664`, `g_b4_65536`, `g_c4_65536`, `g_c4_113664`.
- books: 65,536 first in 2, 113,664 first in 2
- code: 65,536 first in 2, 113,664 first in 2

## Response lengths and the planned window

Tokens each Phase G arm generated, the same in every block, and k, the fewest of the three: the length every response reaches, over which Phase J reads each depth's rate.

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

Over the 288 requests at the two levels the window leaves out 1.6 % of a response's tokens on average and 22.0 % at most. Every code response reached the 512-token cap, so there k is 512 and the window is the whole response; the book responses stopped at 75 to 385 tokens, and k at the book cells is 75 to 365. Cut 16 tokens earlier, at k - 16, no window would hold a response's end: 59 to 349 at the book cells. Cells whose k is below 0.75 of the median length of their three responses: none.

With `ignore_eos` every response would run to 512 tokens: 51.6 % of a book response's tokens on average (24.8 to 85.4 %), and 25.8 % of all tokens at the two levels, would come after its natural end. Phase D2, on MT-Bench with thinking off, found 34 to 36 % of an `ignore_eos` arm's tokens after its free-stop length, and the free-stop ratios 0.3 to 1.6 % above the `ignore_eos` ones (`PREREGISTRATION.md`, Phase D results).

## What the window changes, from Phase G's requests

A rate `predicted_n / predicted_ms` counts the first token without its time, so it is n / (n - 1) above the server's own rate; over the first k tokens of every arm that term is the same for each arm. With a request's decode time taken as even over its tokens, the window's rate is k (n - 1) / ((k - 1) ms). Phase G's estimator on its own requests, whole responses against that window (point estimates):

| level | comparison | whole responses | first k tokens |
|---|---|---|---|
| 65,536 | depth 1 over no speculation | 1.3181 | 1.3181 |
| 65,536 | depth 2 over no speculation | 1.3884 | 1.3885 |
| 65,536 | depth 1 over depth 2 | 0.9494 | 0.9493 |
| 113,664 | depth 1 over no speculation | 1.3107 | 1.3108 |
| 113,664 | depth 2 over no speculation | 1.3641 | 1.3641 |
| 113,664 | depth 1 over depth 2 | 0.9608 | 0.9609 |

The counting term moves a comparison by at most 0.01 %. How the rate runs along a response was not measured in Phase G (no request was streamed), so this is the window's effect only if the rate is even along a response.

## Planning variances (Phase G, whole responses, by document and block)

| key | level | contrast | units | B | estimate | s2_doc | s2_block | s2_resid |
|---|---|---|---|---|---|---|---|---|
| PC1 | 65,536 | depth 1 against no speculation | 8 | 6 | 1.3181 | 3.644e-04 | 6.991e-07 | 4.445e-05 |
| PC2 | 65,536 | depth 2 against no speculation | 8 | 6 | 1.3884 | 1.104e-03 | -1.086e-06 | 2.909e-05 |
| CH | 65,536 | depth 1 against depth 2 | 8 | 6 | 0.9494 | 6.619e-04 | 2.712e-06 | 7.596e-05 |
| PC1 | 113,664 | depth 1 against no speculation | 8 | 6 | 1.3107 | 7.580e-04 | 9.042e-06 | 3.686e-05 |
| PC2 | 113,664 | depth 2 against no speculation | 8 | 6 | 1.3641 | 1.358e-03 | 1.513e-06 | 3.917e-05 |
| CH | 113,664 | depth 1 against depth 2 | 8 | 6 | 0.9608 | 7.774e-04 | 1.692e-05 | 9.259e-05 |
| PC1x | both | depth 1 against no speculation, the 16 cells as units | 16 | 6 | 1.3144 | 5.323e-04 | 6.506e-06 | 3.902e-05 |
| PC2x | both | depth 2 against no speculation, the 16 cells as units | 16 | 6 | 1.3762 | 1.232e-03 | 1.451e-06 | 3.290e-05 |
| N2 | both | `spec-mtpe-n2`'s own log rate, the 16 cells as units | 16 | 6 | - | 2.533e-03 | 3.526e-06 | 2.570e-05 |

Negative components are taken as 0. Nothing has measured a window, so the window's terms are taken as these. The known negative (the depth-2 server streamed against not streamed, the same text) has no stand-in in Phase G; its block and residual terms are taken as twice N2's, two independent arm-runs of one server, which counts the shift of a whole block that a within-block contrast cancels, and its document term as 0.

## Precision, in per cent of the ratio

The known negative's 90 % interval, blocks only, over the 16 cells; the positive control's 98.75 % half-width, depth 1 / depth 2; the choice's one-sided 95 % bound above its estimate (and at Phase G's one-sided 97.5 %); by level, with 8 documents.

| B | known negative | positive control, 65,536 | positive control, 113,664 | choice, 65,536 | choice, 113,664 |
|---|---|---|---|---|---|
| 3 | 0.54 % | 2.32 % / 4.01 % | 3.32 % / 4.46 % | 1.79 % (2.23 %) | 1.97 % (2.45 %) |
| 4 | 0.38 % | 2.30 % / 4.01 % | 3.31 % / 4.45 % | 1.78 % (2.22 %) | 1.95 % (2.42 %) |
| 6 | 0.26 % | 2.29 % / 4.00 % | 3.30 % / 4.45 % | 1.76 % (2.20 %) | 1.92 % (2.40 %) |
| 8 | 0.21 % | 2.29 % / 4.00 % | 3.30 % / 4.45 % | 1.76 % (2.19 %) | 1.91 % (2.39 %) |

The document term carries almost all of every MTP comparison's error, so blocks buy little. At B = 4: depth 1 is shown more than 2 % slower than depth 2 at a level (its one-sided 95 % upper bound below 0.98) when its point estimate is below about 0.9629 at 65,536 and 0.9613 at 113,664; a depth is eligible at a level (its lower bound above 1.01) when its estimate is above about depth 1 1.0333 and 1.0434; depth 2 1.0505 and 1.0550.

## Phase G's choice, read at two levels of confidence

- 65,536: 0.9494; one-sided 97.5 % upper bound 0.9703 (Phase G's level), one-sided 95 % 0.9661 (Phase J's)
- 113,664: 0.9608; one-sided 97.5 % upper bound 0.9838 (Phase G's level), one-sided 95 % 0.9793 (Phase J's)

The rule needs depth 1 shown more than 2 % slower at both levels: an intersection-union test, which needs no correction for the two, so Phase J takes Phase A's one-sided 95 % at each, as Phase I's two-set rule does. Phase G took one-sided 97.5 %, a Bonferroni correction over the two levels. At one-sided 95 % Phase G's own bounds are 0.9661 and 0.9793, both below 0.98: on Phase G's data, Phase J's level would have given depth 2.

## The model's ratios on the #33778 build

Phase H's #33778 effect (`analysis/h_report_h1_20261209_021336.md`), on 100 short prompts: depth 1 0.9966 (0.9927 to 1.0005), depth 2 1.0116 (1.0063 to 1.0169), 97.5 %. Two scenarios, each applied to Phase G's requests (the window as above, then Phase G's estimator):

- a: Phase H's effect holds at long context, each MTP arm's rate multiplied by it
- b: #33778 changes nothing at long context, Phase G's stock-build rates as they are

| level | comparison | a | b |
|---|---|---|---|
| 65,536 | depth 1 over no speculation | 1.3136 | 1.3181 |
| 65,536 | depth 2 over no speculation | 1.4046 | 1.3885 |
| 65,536 | depth 1 over depth 2 | 0.9352 | 0.9493 |
| 113,664 | depth 1 over no speculation | 1.3063 | 1.3108 |
| 113,664 | depth 2 over no speculation | 1.3799 | 1.3641 |
| 113,664 | depth 1 over depth 2 | 0.9467 | 0.9609 |

How likely the choice is to show depth 1 more than 2 % slower, at B = 4, if a scenario holds. The bound is the one the run computes, its document term included. Two models of the estimate:

- documents drawn anew: normal about the scenario's log ratio with the planning standard error (0.94 % at 65,536 and 1.04 % at 113,664), the two levels correlated -0.06, as Phase G's per-document means of depth 1 over depth 2 were. This treats the eight documents as a new sample, which they are not.
- Phase G's documents (registered): the same eight documents, whose terms Phase G's run has already realised, so the estimate departs from the scenario's ratio only by this run's and Phase G's block and residual terms (0.23 % at 65,536 and 0.34 % at 113,664), the two levels taken as independent, and by a cell-by-session term no run has measured, taken as 0; the last column gives it a standard deviation of 1 % a document in each session, an assumed figure, so that the difference of the two sessions carries twice its variance.

| scenario | anew: 65,536 / 113,664 / both | Phase G's documents: 65,536 / 113,664 / both | both, cell-by-session 1 % |
|---|---|---|---|
| a | 0.999 / 0.931 / 0.930 | 1.000 / 1.000 / 1.000 | 0.994 |
| b | 0.935 / 0.516 / 0.479 | 1.000 / 0.547 / 0.547 | 0.524 |

At 113,664 the choice is shown with probability 0.80 when the true ratio on these documents is 0.9585 or below (Phase G's documents), or 0.9530 or below with documents drawn anew. Rerunning Phase G's eight documents tells nothing about other documents; the bound's document term still describes them as a sample.

## The #33778 effect at long context, across sessions

Phase J's depth-N arm over its baseline, less Phase G's, cell by cell over the 16 (document, level) cells, each session's block term (Phase J 4 blocks, Phase G 6); Phase H's effect's standard error, from its 97.5 % interval and degrees of freedom, added. Paired by cell, the cell-by-session term is taken as 0; unpaired, each session's cell term enters.

| depth | Phase H's effect | session difference alone, paired (unpaired) | with Phase H's error, 97.5 % half-width | detects, with probability 0.80 |
|---|---|---|---|---|
| 1 | 0.9966 | 0.57 % (2.10 %) | 0.66 % (2.13 %) | 0.90 % (2.89 %) |
| 2 | 1.0116 | 0.38 % (3.16 %) | 0.63 % (3.19 %) | 0.86 % (4.33 %) |

At the fallback's top level, which Phase G never ran, question 3 has the 8 cells at 65,536 alone, with Phase G's terms there:

| depth | Phase H's effect | session difference alone, paired (unpaired) | with Phase H's error, 97.5 % half-width | detects, with probability 0.80 |
|---|---|---|---|---|
| 1 | 0.9966 | 0.56 % (2.78 %) | 0.66 % (2.79 %) | 0.90 % (3.70 %) |
| 2 | 1.0116 | 0.44 % (4.85 %) | 0.66 % (4.85 %) | 0.91 % (6.44 %) |

The session is not separated from the build here. Phase A and A2, the same design on two days, moved depth 2 over no speculation by 0.007 % and depth 1 over depth 2 by 0.054 %.

## Memory at -c 114688

CUDA reports 24,123 MiB (`results/a_20261205_144004/sq1/server_logs/spec-mtpe-n2__rep1.log`); the margin of 512 MiB allows a peak of 23,611. Phase G's last load pilot (`results/pilot/gload_20261208_101610`, stock build, `load_pilot.peak_mib`): `baseline` 22,183, `spec-mtpe-n1` 23,401, `spec-mtpe-n2` 23,403. Phase G's run (`results/g1_20261208_110258/telemetry.csv`, memory.used every second, 10,171 samples): at most 23,403. Phase H's load pilot (`results/pilot/hload_20261209_015633`, -c 16384, q8_0): `baseline` 19,457, `baseline-pr33778` 19,457, `spec-mtpe-n1` 20,255, `spec-mtpe-n1-pr33778` 20,255, `spec-mtpe-n2` 20,257, `spec-mtpe-n2-pr33778` 20,257.

In Phase H each #33778 arm peaked at exactly its stock arm's figure. Taking the #33778 arms at Phase G's peaks, the MTP arms would peak at 23,403 MiB, 208 under the 23,611 allowed, and the baseline at 22,183, 1,428 under it. The non-streamed arm is the depth-2 server.

## The memory fallback: -c 106,496, top level 105,472

Phase G's three load pilots, one at each context it tried, `load_pilot.peak_mib` (MiB):

| -c | pilot | `baseline` | `spec-mtpe-n1` | `spec-mtpe-n2` |
|---|---|---|---|---|
| 131,072 | `results/pilot/gload_20261208_074549` | 22,613 | 23,901 | 23,903 |
| 122,880 | `results/pilot/gload_20261208_094721` | 22,397 | 23,649 | 23,651 |
| 114,688 | `results/pilot/gload_20261208_101610` | 22,183 | 23,401 | 23,403 |

Over those contexts each 8,192 cells of -c moved the peak by `baseline` 215.0, `spec-mtpe-n1` 250.0, `spec-mtpe-n2` 250.0 MiB on average. Carried on linearly to -c 106,496: `baseline` 21,968, `spec-mtpe-n1` 23,151, `spec-mtpe-n2` 23,153 MiB, the MTP arms 458 MiB under the 23,611 allowed.

`bench/g_prompts_manifest_106496.json`: sha256 aefc3ff1ee51dc12d5758adde1bac461d28f08d778721e45b976e069c61e0502, levels 1,024, 16,384, 65,536, 105,472; its 24 prompts below the top level are `bench/g_prompts_manifest_114688.json`'s, entry for entry. At 105,472 the prompts hold 105,287 to 105,471 tokens with thinking on; partial pieces of 150 to 340 tokens: book-daniel-deronda 299.

## Request times and the hang

| level | limit, s (Phase G's) | longest prompt time, s, pilot / run | slowest request, s, run | limit over slowest |
|---|---|---|---|---|
| 65,536 | 180 | 18.9 / 19.7 | 23.4 | 7.7 |
| 113,664 | 300 | 35.1 / 35.4 | 39.3 | 7.6 |

On a streamed request the server sends its status line and headers when the slot starts on the prompt, before processing it (a begin result at SLOT_STATE_STARTED, `tools/server/server-context.cpp` 4302-4309 at 5ad48a079, sent as the headers and status 200 at 5452-5453), and a 30 s ping can follow while a prompt of 113,664 tokens is processed. The limit therefore runs from the sending of the request to `data: [DONE]`; neither the headers nor a ping is an answer.

## Cost

From Phase G's run: a square of 10,146 s over 18 arm-runs, of which an arm-run took 19.3 s beyond its requests (server start, warm-up, teardown and the gaps between requests, with 32 requests an arm-run). Mean request wall time, s:

| arm | 65,536 | 113,664 |
|---|---|---|
| `baseline` | 21.1 | 35.3 |
| `spec-mtpe-n1` | 21.9 | 37.5 |
| `spec-mtpe-n2` | 21.8 | 37.3 |

A Phase J arm-run sends 16 requests: `baseline-pr33778` 7.8 min, `spec-mtpe-n1-pr33778` 8.2 min, `spec-mtpe-n2-pr33778` 8.2 min, `spec-mtpe-n2-pr33778-nostream` 8.2 min (the non-streamed arm as `spec-mtpe-n2`; streaming taken as costing nothing).

| arms | blocks | requests | hours | choice's bound above its estimate at 113,664 | known negative |
|---|---|---|---|---|---|
| 4 | 4 | 256 | 2.17 | 1.95 % | 0.38 % |
| 4 | 8 | 512 | 4.33 | 1.91 % | 0.21 % |
| 3 | 6 | 288 | 2.43 | 1.92 % | none |

The design: 4 arms, one 4 x 4 Williams square, B = 4, 256 requests, 2.17 h before the pilot, crashes and retries. The load pilot (b1 at 65,536, b1 at 113,664, c1 at 113,664, b1 at 65,536, each arm once): about 8.7 min.

## Predictions, as registered

Ranges are of point estimates over the first k tokens, rounded to two decimals, half up (analysis/d_report.py's round2), over scenarios a and b.

1. The known negative's 90 % interval lies inside 0.99 to 1.01 (half-width about 0.38 % at B = 4 with the stand-in's terms).
2. Both depths are faster than no speculation at both levels (98.75 % intervals above 1), and both are eligible at both (lower bounds above 1.01).
3. depth 1 over no speculation at 65,536 rounds to 1.31 to 1.32; depth 1 over no speculation at 113,664 rounds to 1.31; depth 2 over no speculation at 65,536 rounds to 1.39 to 1.40; depth 2 over no speculation at 113,664 rounds to 1.36 to 1.38; depth 1 over depth 2 at 65,536 rounds to 0.94 to 0.95; depth 1 over depth 2 at 113,664 rounds to 0.95 to 0.96.
4. The choice shows depth 1 more than 2 % slower than depth 2 at both levels, so the rule gives depth 2 for requests of 65,536 tokens or more (probability 1.000 in a, 0.547 in b).
5. The #33778 effect at long context, across sessions, is not shown to differ from Phase H's at either depth.
