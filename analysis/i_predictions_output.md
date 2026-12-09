# Phase I: predictions and planning figures

Written by `analysis/i_predictions.py`. A derivation, not evidence; every input is named where it is read.

## Inputs from Phase H

`results/h1_20261209_021336`: 100 prompts, 6 blocks, every request of `baseline-pr33778`, `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778` and `spec-mtpe-n2` counted, each arm's length for a prompt the same in every block.

| arm | prompts at the 512-token cap | mean tokens | median rate, tok/s, at the cap | tokens a step |
|---|---|---|---|---|
| `baseline-pr33778` | 53 | 393.4 | 123.0 | 1 |
| `spec-mtpe-n1-pr33778` | 55 | 400.5 | 154.3 | 1.815 |
| `spec-mtpe-n2-pr33778` | 56 | 401.6 | 157.9 | 2.278 |

The long set: the 51 prompts at which all three arms reached the cap in every block, fixed by Phase H's data before Phase I runs. By kind: brainstorming 9, classification 4, closed_qa 2, code 8, creative_writing 9, general_qa 10, information_extraction 2, math 0, open_qa 4, summarization 3.

Its prompts, in the prompt file's order: `dolly10712_creative_writing`, `dolly9283_open_qa`, `he69_code`, `dolly8966_brainstorming`, `dolly6501_open_qa`, `dolly10676_brainstorming`, `dolly14284_closed_qa`, `dolly12693_brainstorming`, `dolly11071_classification`, `dolly489_creative_writing`, `dolly13704_brainstorming`, `dolly3535_information_extraction`, `dolly4931_brainstorming`, `dolly10311_general_qa`, `dolly10244_open_qa`, `dolly11698_brainstorming`, `dolly825_general_qa`, `dolly1071_open_qa`, `dolly13808_general_qa`, `dolly14908_classification`, `dolly10920_general_qa`, `dolly8536_general_qa`, `dolly6189_general_qa`, `dolly7540_brainstorming`, `dolly11897_closed_qa`, `dolly894_summarization`, `dolly7202_creative_writing`, `dolly1294_classification`, `dolly1585_brainstorming`, `dolly12843_classification`, `dolly1132_information_extraction`, `dolly3028_summarization`, `dolly9377_brainstorming`, `dolly3478_general_qa`, `dolly13941_general_qa`, `dolly2490_general_qa`, `dolly6201_creative_writing`, `dolly8617_creative_writing`, `he125_code`, `dolly7314_creative_writing`, `dolly6634_general_qa`, `dolly14389_creative_writing`, `dolly12304_creative_writing`, `dolly40_summarization`, `dolly13385_creative_writing`, `he126_code`, `he123_code`, `he25_code`, `he115_code`, `he75_code`, `he33_code`.

## The server and the request limit

- The longest prompt in Phase H was 774 tokens; with a response of 2,048 it needs 2,822 of the 16,384-token context.
- The slowest request in Phase H decoded at 120.9 tok/s; 2,048 tokens at that rate take 16.9 s, 7.1 times within 120 s.

## The K/V cache and the position in a response

Phase B (`analysis/b_report_b_20261205_191636.md`): q8_0 decode at 16,384 tokens of context ran at 0.8730 of the rate at 0. With a token's time linear in the context, k = 8.879e-06 a token. A token in tokens 513 to 2,048 of a response then takes, at Phase H's median prompt of 74 tokens, 1.0091 times its time in tokens 1 to 512.

## Planning variances (Phase H, by prompt and block)

| key | contrast | P | B | estimate | s2_prompt | s2_block | s2_resid |
|---|---|---|---|---|---|---|---|
| KN | stand-in for the known negative: the two builds' depth-2 arms, the same text in every pair | 100 | 6 | 1.0112 | 3.914e-04 | 5.242e-06 | 3.114e-05 |
| K | Phase H's known negative: the two builds' baselines | 100 | 6 | 0.9996 | 4.483e-07 | 7.598e-07 | 1.199e-05 |
| PC1 | depth 1 against the baseline | 100 | 6 | 1.3028 | 2.793e-03 | 7.897e-07 | 1.838e-05 |
| PC2 | depth 2 against the baseline | 100 | 6 | 1.3857 | 1.179e-02 | 9.708e-06 | 2.418e-05 |
| CH | depth 1 against depth 2 | 100 | 6 | 0.9402 | 4.082e-03 | 9.491e-06 | 2.745e-05 |
| PC1L | depth 1 against the baseline, the long set | 51 | 6 | 1.2698 | 2.851e-03 | 5.687e-07 | 1.506e-05 |
| PC2L | depth 2 against the baseline, the long set | 51 | 6 | 1.3158 | 1.188e-02 | 7.572e-06 | 1.531e-05 |
| CHL | depth 1 against depth 2, the long set | 51 | 6 | 0.9650 | 3.853e-03 | 7.958e-06 | 1.747e-05 |

Negative components are taken as 0 in the planning figures. Nothing has measured a window of a response: the window comparison (question 2) is the change in MTP's gain from the first window to a later one within the same request pairs, and its terms are taken as twice those of PC1L and PC2L, the two windows treated as independent (the upper stand-in), or the same with no prompt term (the lower stand-in: the change in gain alike at every prompt). Neither is an estimate: the block term should largely cancel within an arm-run, and how much the change in gain varies between prompts is unknown.

## Precision by blocks (B), in per cent of the ratio

The known negative's 90 % interval, blocks only, over 100 prompts (KN, and K for comparison); the positive control's 97.5 % half-width, depth 1 / depth 2; the choice's one-sided 95 % bound above its estimate over 100 prompts and over the long set (51); the window comparison's 98.75 % half-width at 20 and 51 prompts, upper stand-in (lower stand-in); the session difference's 97.5 % half-width against Phase H's 6 blocks, depth 2 against the baseline / depth 1 against depth 2, paired by prompt (and unpaired).

| B | known negative KN (K) | positive control | choice, all / long set | window, 20 / 51 prompts, depth 1 / depth 2 | session difference, paired (unpaired) |
|---|---|---|---|---|---|
| 3 | 0.40 % (0.16 %) | 1.22 % / 2.54 % | 1.11 % / 1.49 % | 4.78 % (0.46 %) / 9.99 % (1.72 %); 2.79 % (0.41 %) / 5.78 % (1.87 %) | 0.77 % (3.59 %) / 0.76 % (2.14 %) |
| 4 | 0.28 % (0.11 %) | 1.22 % / 2.53 % | 1.10 % / 1.49 % | 4.77 % (0.34 %) / 9.99 % (1.00 %); 2.78 % (0.28 %) / 5.78 % (1.03 %) | 0.59 % (3.59 %) / 0.58 % (2.13 %) |
| 5 | 0.22 % (0.09 %) | 1.21 % / 2.52 % | 1.09 % / 1.48 % | 4.77 % (0.28 %) / 9.99 % (0.75 %); 2.78 % (0.23 %) / 5.77 % (0.75 %) | 0.52 % (3.58 %) / 0.52 % (2.12 %) |
| 6 | 0.19 % (0.08 %) | 1.21 % / 2.52 % | 1.09 % / 1.48 % | 4.77 % (0.25 %) / 9.98 % (0.62 %); 2.78 % (0.19 %) / 5.77 % (0.61 %) | 0.48 % (3.58 %) / 0.48 % (2.12 %) |

At B = 4: depth 1 is shown more than 2 % slower than depth 2 (its one-sided 95 % upper bound below 0.98) when its point estimate is below about 0.9693 over all 100 prompts and 0.9656 over the long set. The window comparison over the long set detects, with probability 0.80, a change in MTP's gain of 3.71 % (0.35 %) at depth 1 and 7.74 % (1.22 %) at depth 2, upper stand-in (lower stand-in).

## Cost

From Phase H's run: an arm-run took 18.1 s beyond its requests (server start, warm-up, teardown), and a request 0.116 s beyond its decode (prompt processing and HTTP), over a square of 10,852 s. Each arm-run sends the 100 prompts; a response Phase H cut at the cap runs to 2,048 tokens (the most it can), one that stopped before it is the same response; the non-streamed arm costs what `spec-mtpe-n2-pr33778` does. Scenario a is the fastest past 512 tokens, c the slowest; the lower line has every response stop at 512.

| scenario | baseline / depth 1 / depth 2, min an arm-run | a block, min | B = 3, h | B = 4, h | B = 5, h | B = 6, h |
|---|---|---|---|---|---|---|
| lower | 5.8 / 4.7 / 4.5 | 19.6 | 0.98 | 1.31 | 1.63 | 1.96 |
| a | 17.0 / 13.8 / 13.5 | 57.8 | 2.89 | 3.85 | 4.81 | 5.78 |
| c | 17.0 / 16.3 / 16.3 | 65.8 | 3.29 | 4.39 | 5.48 | 6.58 |

The design: B = 4, one 4 x 4 Williams square, 1,600 requests; 3.85 h in scenario a and 4.39 h in c, with every response Phase H cut running to 2,048 tokens, before the pilot, crashes and retries. The largest B within 5 h in scenario c: 4.

## The model's ratios over whole responses

Each scenario applied to Phase H's requests block by block, the K/V factor on every token past 512, then Phase H's estimator (mean over blocks, then over prompts). Scenario a gives Phase H's own estimates wherever both responses reached the cap or both stopped before it.

- a: each arm keeps, past 512 tokens, its own rate on that prompt
- b: past 512 tokens depth 2 decodes at depth 1's rate (its margin gone, MTP's gain kept)
- c: past 512 tokens both MTP arms decode at the baseline's rate (MTP's gain gone)

| comparison | prompts | a | b | c |
|---|---|---|---|---|
| depth 1 over the baseline | 100 | 1.3026 | 1.3026 | 1.1762 |
| depth 2 over the baseline | 100 | 1.3854 | 1.3653 | 1.2284 |
| depth 1 over depth 2 | 100 | 0.9402 | 0.9541 | 0.9575 |
| depth 1 over depth 2, the long set | 51 | 0.9650 | 0.9917 | 0.9935 |

Against the thresholds at B = 4 (0.9693 over all prompts, 0.9656 over the long set), the choice shows depth 1 more than 2 % slower:
- depth 1 over depth 2: a yes; b yes; c yes
- depth 1 over depth 2, the long set: a yes; b no; c no

How likely the two-set rule is to give depth 2, at B = 4 and the one-sided 95 % bound, if each scenario's ratios are the true ones: each estimate taken as normal about its true log ratio with the planning standard error (0.66 % over 100 prompts, 0.88 % over the long set), the two correlated through the long set's prompts, which the 100 include: correlation 0.68, the long set's share of the 100 times the ratio of its error to theirs, an approximation that takes the other prompts as independent of the long set and leaves out the small block term the two share.

| scenario | shown over the 100 prompts | shown over the long set | both: depth 2 |
|---|---|---|---|
| a | 1.000 | 0.529 | 0.529 |
| b | 0.992 | 0.001 | 0.001 |
| c | 0.969 | 0.001 | 0.001 |

The long set is shown with probability 0.80 when its true ratio is 0.9585 or below; over the 100 prompts every scenario is shown with a probability near 1, so the two-set rule's chance is close to the long set's alone.

## The window comparison under the K/V model

Over the long set: median prompt 48 tokens; window midpoints 256.5, 768.5, 1536.5. MTP's gain in a later window over its gain in the first, with Phase H's tokens a step and gain at the cap over the long set and nothing else changing with position:

| depth | tokens a step | gain, window 1 | window 2 over 1 | window 3 over 1 |
|---|---|---|---|---|
| 1 | 1.763 | 1.2698 | 0.9980 to 1.0013 | 0.9951 to 1.0031 |
| 2 | 2.151 | 1.3158 | 0.9963 to 1.0018 | 0.9908 to 1.0044 |

The first figure of each range has the step pay for the K/V cache once for each verified position (N + 1), the second once for the step. The model sees only the cache's growth; a change in what the model writes later in a response is not in it.

## Phase H's figures for the second session

Phase H, the #33778 build, 100 prompts and 6 blocks: `spec-mtpe-n2-pr33778` over `baseline-pr33778` 1.3857 (98.75 %: 1.3477 to 1.4248); `spec-mtpe-n1-pr33778` over `spec-mtpe-n2-pr33778` 0.9402 (one-sided 97.5 % upper bound 0.9524).
Phase A and A2, the same design on two days: depth 1 1.3058 and 1.3050, depth 2 1.3536 and 1.3535, depth 1 over depth 2 0.9647 and 0.9642. The two ratios question 3 compares moved by 0.007 % (depth 2 over no speculation) and 0.054 % (depth 1 over depth 2); at most 0.05 %.

## Predictions, as registered

Ranges are of point estimates rounded to two decimals, half up (analysis/d_report.py's round2).

1. The known negative's 90 % interval lies inside 0.99 to 1.01 (half-width about 0.28 % at B = 4 with the stand-in's terms).
2. Both MTP arms are faster than the baseline over whole responses (97.5 % interval above 1) and eligible (lower bound above 1.01).
3. Over whole responses, depth 1 over the baseline rounds to 1.18 to 1.30; depth 2 over the baseline rounds to 1.23 to 1.39; depth 1 over depth 2 rounds to 0.94 to 0.96; depth 1 over depth 2, the long set rounds to 0.97 to 0.99 (scenarios a to c).
4. Over all 100 prompts the choice shows depth 1 more than 2 % slower than depth 2; over the long set it does not, so the two-set rule gives depth 1 (depth 2 with probability 0.529 in a, 0.001 in b, 0.001 in c).
5. MTP's gain in windows 2 and 3 over window 1, at each depth, rounds to 0.99 to 1.00, and no change is shown either way.
6. On the first window, `spec-mtpe-n2-pr33778` over `baseline-pr33778` rounds to 1.39 and `spec-mtpe-n1-pr33778` over `spec-mtpe-n2-pr33778` to 0.94, as in Phase H; Phase H's verdicts recur; for neither ratio is window 1 shown to differ from Phase H's.
