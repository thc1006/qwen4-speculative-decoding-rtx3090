# Phase J report: j1_20261213_055404

Context 114688, levels 65,536 and 113,664; limits 65,536: 180 s, 113,664: 300 s.

## Families

| family | comparison | level | estimate | interval | verdict |
|---|---|---|---|---|---|
| known negative | spec-mtpe-n2-pr33778-mtp1207 against spec-mtpe-n2-pr33778-mtp1207-nostream | 16 cells | 1.0000 | 0.9983 to 1.0018 (90.00 %) | holds |
| positive | spec-mtpe-n1-pr33778 against baseline-pr33778-mtp1207 | 65,536 | 1.3131 | 1.2789 to 1.3482 (99.17 %) | faster; eligible |
| positive | spec-mtpe-n1-pr33778 against baseline-pr33778-mtp1207 | 113,664 | 1.3055 | 1.2592 to 1.3536 (99.17 %) | faster; eligible |
| positive | spec-mtpe-n2-pr33778-mtp1207 against baseline-pr33778-mtp1207 | 65,536 | 1.4546 | 1.3939 to 1.5179 (99.17 %) | faster; eligible |
| positive | spec-mtpe-n2-pr33778-mtp1207 against baseline-pr33778-mtp1207 | 113,664 | 1.4549 | 1.3546 to 1.5626 (99.17 %) | faster; eligible |
| positive | spec-mtpe-n3-pr33778-mtp1207 against baseline-pr33778-mtp1207 | 65,536 | 1.4778 | 1.3684 to 1.5960 (99.17 %) | faster; eligible |
| positive | spec-mtpe-n3-pr33778-mtp1207 against baseline-pr33778-mtp1207 | 113,664 | 1.4697 | 1.3530 to 1.5964 (99.17 %) | faster; eligible |
| question 1 | spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778-mtp1207 | 65,536 | 0.9027 | 0.8736 to 0.9328 (95.00 %) | the old file at depth 1 more than 2 % slower |
| question 1 | spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778-mtp1207 | 113,664 | 0.8973 | 0.8654 to 0.9305 (95.00 %) | the old file at depth 1 more than 2 % slower |
| question 1 | spec-mtpe-n1-pr33778 against spec-mtpe-n3-pr33778-mtp1207 | 65,536 | 0.8885 | 0.8520 to 0.9266 (95.00 %) | the old file at depth 1 more than 2 % slower |
| question 1 | spec-mtpe-n1-pr33778 against spec-mtpe-n3-pr33778-mtp1207 | 113,664 | 0.8883 | 0.8524 to 0.9258 (95.00 %) | the old file at depth 1 more than 2 % slower |
| question 2 | spec-mtpe-n1-pr33778-mtp1207 against spec-mtpe-n1-pr33778 | 65,536 | 1.0015 | 0.9811 to 1.0224 (97.50 %) | not shown either way |
| question 2 | spec-mtpe-n1-pr33778-mtp1207 against spec-mtpe-n1-pr33778 | 113,664 | 0.9931 | 0.9782 to 1.0082 (97.50 %) | not shown either way |

## Crash rule

- spec-mtpe-n1-pr33778: 0 own crashes on 8,593,782 prompt tokens against the baseline's 0 on 8,593,782; p 1.0
- spec-mtpe-n1-pr33778-mtp1207: 0 own crashes on 8,593,782 prompt tokens against the baseline's 0 on 8,593,782; p 1.0
- spec-mtpe-n2-pr33778-mtp1207: 0 own crashes on 8,593,782 prompt tokens against the baseline's 0 on 8,593,782; p 1.0
- spec-mtpe-n3-pr33778-mtp1207: 0 own crashes on 8,593,782 prompt tokens against the baseline's 0 on 8,593,782; p 1.0
- spec-mtpe-n2-pr33778-mtp1207-nostream: 0 own crashes on 8,593,782 prompt tokens against the baseline's 0 on 8,593,782; p 1.0

## Decision

Setting for requests of 65,536 tokens or more: the new file at depth 2.
Both candidates pass; the choice between them is Phase A's form on point estimates, untested.

README:

> For one request at a time whose requests reach 65,536 tokens or more, thinking on, the setting moves from the old file at depth 1 to the new file at depth 2: the old file at depth 1 was shown more than 2 % slower than it at both levels. Every setting with thinking on and one request at a time runs on the new file; the old file stays on disk for thinking off and requests in flight, which keep the old file at depth 1 as Phase M decided.
> Depths 2 and 3 both passed; the choice between them, Phase A's form on point estimates, was not tested.
> P crashes per attempt: 0 of 96 for the new file at depth 2, 0 of 96 without speculation.
> The setting was measured at stock clocks, at 65,536 tokens and at the top level the run was held to, 113,664, with responses of up to 512 tokens; it rests on the decode rate alone, and Phase G found MTP, counting the prompt's time, took longer per generated token than no speculation at 65,536 and 113,664 tokens.
> Question 2, beside the decision, changes nothing: the new file at depth 1 against the old at depth 1 was not shown either way at 65,536 and not shown either way at 113,664.

## Predictions

- 1. the known negative holds (90 % interval within 0.99 to 1.01): hit (0.9983 to 1.0018)
- 2. the three settings faster and eligible at both levels: hit
- 3. point estimates over the window in the registered ranges: miss (spec-mtpe-n1-pr33778 over baseline-pr33778-mtp1207 at 65,536 1.31; spec-mtpe-n1-pr33778 over baseline-pr33778-mtp1207 at 113,664 1.31; spec-mtpe-n1-pr33778-mtp1207 over baseline-pr33778-mtp1207 at 65,536 1.32; spec-mtpe-n1-pr33778-mtp1207 over baseline-pr33778-mtp1207 at 113,664 1.30; spec-mtpe-n2-pr33778-mtp1207 over baseline-pr33778-mtp1207 at 65,536 1.45; spec-mtpe-n2-pr33778-mtp1207 over baseline-pr33778-mtp1207 at 113,664 1.45; spec-mtpe-n3-pr33778-mtp1207 over baseline-pr33778-mtp1207 at 65,536 1.48; spec-mtpe-n3-pr33778-mtp1207 over baseline-pr33778-mtp1207 at 113,664 1.47; spec-mtpe-n1-pr33778 over spec-mtpe-n2-pr33778-mtp1207 at 65,536 0.90; spec-mtpe-n1-pr33778 over spec-mtpe-n2-pr33778-mtp1207 at 113,664 0.90; spec-mtpe-n1-pr33778 over spec-mtpe-n3-pr33778-mtp1207 at 65,536 0.89; spec-mtpe-n1-pr33778 over spec-mtpe-n3-pr33778-mtp1207 at 113,664 0.89; spec-mtpe-n1-pr33778-mtp1207 over spec-mtpe-n1-pr33778 at 65,536 1.00; spec-mtpe-n1-pr33778-mtp1207 over spec-mtpe-n1-pr33778 at 113,664 0.99)
- 4. the rule gives the new file at depth 2: hit (the new file at depth 2)
- 5. the new file at depth 1 over the old rounds to 0.99 to 1.00 at each level: hit (1.00, 0.99)

## Sensitivity readings

- every family over whole responses: no verdict reversed
- windows ending at k - 16 (the known negative is the main reading's): no verdict reversed
- without the cells holding a repetition loop: no verdict reversed
- without requests sent within 60 s of their server becoming ready: no verdict reversed
- without requests answered in a retry round: no verdict reversed

## Described, not judged

### k(p, L) and the arm that set it

| document | level | k | set by | Phase G's k | median length | k below 0.75 of it |
|---|---|---|---|---|---|---|
| b1 | 65,536 | 75 | baseline-pr33778-mtp1207 | 75 | 79.0 | no |
| b1 | 113,664 | 158 | spec-mtpe-n3-pr33778-mtp1207 | 162 | 164.0 | no |
| c1 | 65,536 | 512 | baseline-pr33778-mtp1207, spec-mtpe-n1-pr33778, spec-mtpe-n1-pr33778-mtp1207, spec-mtpe-n2-pr33778-mtp1207, spec-mtpe-n3-pr33778-mtp1207 | 512 | 512.0 | no |
| c1 | 113,664 | 512 | baseline-pr33778-mtp1207, spec-mtpe-n1-pr33778, spec-mtpe-n1-pr33778-mtp1207, spec-mtpe-n2-pr33778-mtp1207, spec-mtpe-n3-pr33778-mtp1207 | 512 | 512.0 | no |
| b2 | 65,536 | 290 | spec-mtpe-n1-pr33778, spec-mtpe-n1-pr33778-mtp1207 | 290 | 293.0 | no |
| b2 | 113,664 | 258 | spec-mtpe-n3-pr33778-mtp1207 | 288 | 290.0 | no |
| c2 | 65,536 | 512 | baseline-pr33778-mtp1207, spec-mtpe-n1-pr33778, spec-mtpe-n1-pr33778-mtp1207, spec-mtpe-n2-pr33778-mtp1207, spec-mtpe-n3-pr33778-mtp1207 | 512 | 512.0 | no |
| c2 | 113,664 | 512 | baseline-pr33778-mtp1207, spec-mtpe-n1-pr33778, spec-mtpe-n1-pr33778-mtp1207, spec-mtpe-n2-pr33778-mtp1207, spec-mtpe-n3-pr33778-mtp1207 | 512 | 512.0 | no |
| b3 | 65,536 | 219 | spec-mtpe-n3-pr33778-mtp1207 | 249 | 249.0 | no |
| b3 | 113,664 | 217 | spec-mtpe-n2-pr33778-mtp1207 | 217 | 230.0 | no |
| c3 | 65,536 | 512 | baseline-pr33778-mtp1207, spec-mtpe-n1-pr33778, spec-mtpe-n1-pr33778-mtp1207, spec-mtpe-n2-pr33778-mtp1207, spec-mtpe-n3-pr33778-mtp1207 | 512 | 512.0 | no |
| c3 | 113,664 | 512 | baseline-pr33778-mtp1207, spec-mtpe-n1-pr33778, spec-mtpe-n1-pr33778-mtp1207, spec-mtpe-n2-pr33778-mtp1207, spec-mtpe-n3-pr33778-mtp1207 | 512 | 512.0 | no |
| b4 | 65,536 | 232 | spec-mtpe-n3-pr33778-mtp1207 | 266 | 266.0 | no |
| b4 | 113,664 | 365 | spec-mtpe-n2-pr33778-mtp1207 | 365 | 385.0 | no |
| c4 | 65,536 | 512 | baseline-pr33778-mtp1207, spec-mtpe-n1-pr33778, spec-mtpe-n1-pr33778-mtp1207, spec-mtpe-n2-pr33778-mtp1207, spec-mtpe-n3-pr33778-mtp1207 | 512 | 512.0 | no |
| c4 | 113,664 | 512 | baseline-pr33778-mtp1207, spec-mtpe-n1-pr33778, spec-mtpe-n1-pr33778-mtp1207, spec-mtpe-n2-pr33778-mtp1207, spec-mtpe-n3-pr33778-mtp1207 | 512 | 512.0 | no |

Window ends placed more than the depth past token k: 0. Windows not placed: 0. Tokens without a chunk of their own, over the counted streamed requests: 2424.

### Comparisons described

- the new file at depth 1 against no speculation at 65,536: 1.3151 (1.2754 to 1.3560, 99.17 %)
- the new file at depth 1 against no speculation at 113,664: 1.2965 (1.2569 to 1.3374, 99.17 %)
- Phase A's rule among the new file's depths 1 to 3 at 65,536: depth 2 (the highest, depth 3, at 1.4778)
- Phase A's rule among the new file's depths 1 to 3 at 113,664: depth 2 (the highest, depth 3, at 1.4697)
- spec-mtpe-n1-pr33778 and spec-mtpe-n1-pr33778-mtp1207: the same text in 96 of 96 requests both counted
- spec-mtpe-n2-pr33778-mtp1207 and spec-mtpe-n2-pr33778-mtp1207-nostream: the same text in 96 of 96 requests both counted
- baseline-pr33778-mtp1207 at 65,536 over Phase G's baseline, whole responses: 0.9996
- baseline-pr33778-mtp1207 at 113,664 over Phase G's baseline, whole responses: 0.9985
- spec-mtpe-n1-pr33778 at 65,536 over Phase G's spec-mtpe-n1, whole responses: 0.9969
- spec-mtpe-n1-pr33778 at 113,664 over Phase G's spec-mtpe-n1, whole responses: 0.9936

### Acceptance by draft position (mean share of steps accepting k or more drafted tokens)

- spec-mtpe-n1-pr33778 at 65,536: 0.836
- spec-mtpe-n1-pr33778 at 113,664: 0.837
- spec-mtpe-n1-pr33778-mtp1207 at 65,536: 0.836
- spec-mtpe-n1-pr33778-mtp1207 at 113,664: 0.821
- spec-mtpe-n2-pr33778-mtp1207 at 65,536: 0.795, 0.603
- spec-mtpe-n2-pr33778-mtp1207 at 113,664: 0.802, 0.618
- spec-mtpe-n3-pr33778-mtp1207 at 65,536: 0.804, 0.587, 0.439
- spec-mtpe-n3-pr33778-mtp1207 at 113,664: 0.795, 0.590, 0.457
- spec-mtpe-n2-pr33778-mtp1207-nostream at 65,536: 0.795, 0.603
- spec-mtpe-n2-pr33778-mtp1207-nostream at 113,664: 0.802, 0.618

### Clocks and power in decode windows

- baseline-pr33778-mtp1207 at 65,536: SM 1913 MHz, 360 W, power cap in 34 of 165 samples
- baseline-pr33778-mtp1207 at 113,664: SM 1915 MHz, 357 W, power cap in 33 of 178 samples
- spec-mtpe-n1-pr33778 at 65,536: SM 1910 MHz, 369 W, power cap in 33 of 129 samples
- spec-mtpe-n1-pr33778 at 113,664: SM 1912 MHz, 364 W, power cap in 25 of 142 samples
- spec-mtpe-n1-pr33778-mtp1207 at 65,536: SM 1913 MHz, 369 W, power cap in 27 of 128 samples
- spec-mtpe-n1-pr33778-mtp1207 at 113,664: SM 1912 MHz, 365 W, power cap in 31 of 144 samples
- spec-mtpe-n2-pr33778-mtp1207 at 65,536: SM 1908 MHz, 377 W, power cap in 26 of 113 samples
- spec-mtpe-n2-pr33778-mtp1207 at 113,664: SM 1915 MHz, 373 W, power cap in 27 of 126 samples
- spec-mtpe-n3-pr33778-mtp1207 at 65,536: SM 1913 MHz, 385 W, power cap in 31 of 110 samples
- spec-mtpe-n3-pr33778-mtp1207 at 113,664: SM 1916 MHz, 381 W, power cap in 26 of 124 samples
- spec-mtpe-n2-pr33778-mtp1207-nostream at 65,536: SM 1910 MHz, 378 W, power cap in 30 of 113 samples
- spec-mtpe-n2-pr33778-mtp1207-nostream at 113,664: SM 1911 MHz, 375 W, power cap in 29 of 125 samples

### Prompt processing time by arm and level (s, mean over counted requests)

- baseline-pr33778-mtp1207: 65,536: 17.7; 113,664: 31.5
- spec-mtpe-n1-pr33778: 65,536: 19.3; 113,664: 34.6
- spec-mtpe-n1-pr33778-mtp1207: 65,536: 19.3; 113,664: 34.6
- spec-mtpe-n2-pr33778-mtp1207: 65,536: 19.3; 113,664: 34.5
- spec-mtpe-n3-pr33778-mtp1207: 65,536: 19.3; 113,664: 34.6
- spec-mtpe-n2-pr33778-mtp1207-nostream: 65,536: 19.3; 113,664: 34.6

### Tokens a step by level (counted requests, whole responses)

- spec-mtpe-n1-pr33778: 65,536: 1.824; 113,664: 1.824
- spec-mtpe-n1-pr33778-mtp1207: 65,536: 1.821; 113,664: 1.808
- spec-mtpe-n2-pr33778-mtp1207: 65,536: 2.389; 113,664: 2.380
- spec-mtpe-n3-pr33778-mtp1207: 65,536: 2.770; 113,664: 2.797
- spec-mtpe-n2-pr33778-mtp1207-nostream: 65,536: 2.389; 113,664: 2.380

### Crashes by arm and class, and every Xid line

- baseline-pr33778-mtp1207: none
- spec-mtpe-n1-pr33778: none
- spec-mtpe-n1-pr33778-mtp1207: none
- spec-mtpe-n2-pr33778-mtp1207: none
- spec-mtpe-n3-pr33778-mtp1207: none
- spec-mtpe-n2-pr33778-mtp1207-nostream: none
- Xid lines in the kernel log: 0
