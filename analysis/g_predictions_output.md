# Phase G: predictions and planning figures (derivations, not evidence)

Inputs: `analysis/b_report_b_20261205_191636.md`, `analysis/b_extra_b_20261205_191636.md`, `analysis/a_more_a_20261205_144004.md`, `analysis/a_report_a_20261205_144004.md`, `analysis/e_more_e1_20261207_065552.md`, `PREREGISTRATION.md`, `bench/g_prompts_manifest.json`, `bench/g_sources.json`, `results/diag/xid_replay_*/requests.jsonl`, and the server logs and pilot records named in the memory section.

## The prompts

`bench/g_prompts_manifest.json`: sha256 cc152802026602ead73b0b80b6c77d88157768287d64a9e5488436e77368824d, 32 prompts, lengths 1,024, 16,384, 65,536, 130,048, tokenizer identity 6dbfaed5f7b0..., system "You are a helpful assistant.".

| label | document | kind | final passage, tokens | tokens at 1,024 | tokens at 16,384 | tokens at 65,536 | tokens at 130,048 |
|---|---|---|---|---|---|---|---|
| b1 | book-way-we-live-now | book | 658 | 960 | 16,347 | 65,532 | 129,957 |
| b2 | book-armadale | book | 602 | 936 | 16,374 | 65,505 | 130,007 |
| b3 | book-daniel-deronda | book | 629 | 902 | 15,964 | 65,410 | 130,018 |
| b4 | book-our-mutual-friend | book | 591 | 983 | 16,353 | 65,410 | 130,013 |
| c1 | code-ggml-cuda | code | 633 | 1,009 | 16,380 | 65,529 | 130,044 |
| c2 | code-llama-context | code | 631 | 1,016 | 16,379 | 65,526 | 130,037 |
| c3 | code-llama-server | code | 641 | 1,007 | 16,374 | 65,534 | 130,047 |
| c4 | code-common-speculative | code | 655 | 1,023 | 16,376 | 65,524 | 130,046 |

Tokens with thinking on (the template's default, no `chat_template_kwargs`).
- 1,024: 902 to 1,023, mean 980; 1 to 122 under the level
- 16,384: 15,964 to 16,380, mean 16,318; 4 to 420 under the level
- 65,536: 65,410 to 65,534, mean 65,496; 2 to 126 under the level
- 130,048: 129,957 to 130,047, mean 130,021; 1 to 91 under the level
- every arm-run: 1,702,522 prompt tokens; the run, 3 arms x 6 blocks: 30.65 M
- final passages: 591 to 658 tokens

## Prompt batches at -ub 128

n_batch 2048; a batch ends at the user message's start, every 2048 tokens, and 132 and 4 tokens before the prompt's end; each batch is cut into pieces of at most 128.

- user message starts at token 24 in every prompt: yes
- largest piece over all 32 prompts: 128; pieces other than 128: 4 to 106 (24 sizes)
- pieces in 150 to 340 (the sizes that hung at the default -ub): none
- book-way-we-live-now at 1,024 (960 tokens): 10 pieces, 7 of 128; batch starts 0, 24, then every 2048 to 828, 828, 956
- book-way-we-live-now at 16,384 (16,347 tokens): 130 pieces, 127 of 128; batch starts 0, 24, then every 2048 to 16,215, 16,215, 16,343
- book-way-we-live-now at 65,536 (65,532 tokens): 514 pieces, 511 of 128; batch starts 0, 24, then every 2048 to 65,400, 65,400, 65,528
- book-way-we-live-now at 130,048 (129,957 tokens): 1018 pieces, 1015 of 128; batch starts 0, 24, then every 2048 to 129,825, 129,825, 129,953
- full pieces of 128 per prompt, mean by level: 1,024: 6.9, 16,384: 126.6, 65,536: 510.8, 130,048: 1,015.0

## Order of the 32 requests in every arm-run

Williams square over the levels (the runner's construction): 0 3 1 2 / 1 0 2 3 / 2 1 3 0 / 3 2 0 1; levels numbered 0 to 3 = 1,024, 16,384, 65,536, 130,048.

- b1 (book-way-we-live-now), row 0: 1,024, 130,048, 16,384, 65,536
- c1 (code-ggml-cuda), row 2: 65,536, 16,384, 130,048, 1,024
- b2 (book-armadale), row 1: 16,384, 1,024, 65,536, 130,048
- c2 (code-llama-context), row 3: 130,048, 65,536, 1,024, 16,384
- b3 (book-daniel-deronda), row 2: 65,536, 16,384, 130,048, 1,024
- c3 (code-llama-server), row 0: 1,024, 130,048, 16,384, 65,536
- b4 (book-our-mutual-friend), row 3: 130,048, 65,536, 1,024, 16,384
- c4 (code-common-speculative), row 1: 16,384, 1,024, 65,536, 130,048
- b: positions of each level within its documents: 1,024 [0, 1, 2, 3], 16,384 [0, 1, 2, 3], 65,536 [0, 1, 2, 3], 130,048 [0, 1, 2, 3]
- c: positions of each level within its documents: 1,024 [0, 1, 2, 3], 16,384 [0, 1, 2, 3], 65,536 [0, 1, 2, 3], 130,048 [0, 1, 2, 3]
- ordered pairs of levels adjacent within a document: 12 kinds, each [2] times
- arms: two 3 x 3 squares, rows [[0, 2, 1], [1, 0, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1], [0, 1, 2]]; ordered pairs of arms adjacent: 6 kinds, each [2] times; each arm first in 2 of the 6 rows

## Context cost of a plain token, from Phase B (f16 tg128, random token ids)

Phase B f16 tg128 retention: 0: 1.0000, 16,384: 0.9409, 32,768: 0.9187, 65,536: 0.8735, 131,072: 0.8032; f16 over q8_0 in tg128 at 131,072: 1.6784. Phase A's no-speculation rate 127.3 tok/s.

| level | mean prompt tokens | decode middle | x' | baseline rate, tok/s | retention against 1,024 |
|---|---|---|---|---|---|
| 1,024 | 980 | 1,236 | 0.0000 | 127.3 | 1.000 |
| 16,384 | 16,318 | 16,574 | 0.0631 | 119.7 | 0.941 |
| 65,536 | 65,496 | 65,752 | 0.1451 | 111.2 | 0.873 |
| 130,048 | 130,021 | 130,277 | 0.2437 | 102.4 | 0.804 |
- fallback top level 121,856 (counts taken as 50 under it): x' 0.2302
- fallback top level 113,664 (counts taken as 50 under it): x' 0.2171

## Ratio to no speculation, interaction with 1,024, step cost

Phase A, held fixed: tokens a step (n - 1)/steps 1.7980 and 2.1607; step cost n / steps / ratio 1.380 and 1.600; ratio to no speculation 1.3058 and 1.3536.

| model | depth | R at 1,024 | R at 16,384 | R at 65,536 | R at 130,048 | e at 16,384 | e at 65,536 | e at 130,048 |
|---|---|---|---|---|---|---|---|---|
| M1 shared | 1 | 1.303 | 1.313 | 1.325 | 1.337 | 1.008 | 1.017 | 1.026 |
| M1 shared | 2 | 1.350 | 1.366 | 1.383 | 1.402 | 1.011 | 1.024 | 1.038 |
| M2 per query | 1 | 1.303 | 1.253 | 1.201 | 1.152 | 0.962 | 0.922 | 0.884 |
| M2 per query | 2 | 1.350 | 1.262 | 1.174 | 1.096 | 0.934 | 0.869 | 0.811 |
| M3 per pass | 1 | 1.303 | 1.218 | 1.134 | 1.059 | 0.935 | 0.870 | 0.813 |
| M3 per pass | 2 | 1.350 | 1.240 | 1.135 | 1.044 | 0.918 | 0.840 | 0.773 |

Largest change of an interaction when the top level falls to 121,856 or 113,664: 0.016

| model | depth | S at 1,024 | S at 65,536 | S at 130,048 | S(130,048) / S(1,024) |
|---|---|---|---|---|---|
| M1 shared | 1 | 1.380 | 1.357 | 1.345 | 0.974 |
| M1 shared | 2 | 1.600 | 1.562 | 1.541 | 0.963 |
| M2 per query | 1 | 1.380 | 1.497 | 1.560 | 1.131 |
| M2 per query | 2 | 1.600 | 1.841 | 1.972 | 1.233 |
| M3 per pass | 1 | 1.380 | 1.585 | 1.697 | 1.230 |
| M3 per pass | 2 | 1.600 | 1.904 | 2.070 | 1.294 |

Depth 2 over depth 1, and its value at 130,048 over its value at 1,024:
- M1 shared: 1,024: 1.036, 16,384: 1.040, 65,536: 1.044, 130,048: 1.049; 1.012
- M2 per query: 1,024: 1.036, 16,384: 1.007, 65,536: 0.977, 130,048: 0.951; 0.917
- M3 per pass: 1,024: 1.036, 16,384: 1.018, 65,536: 1.000, 130,048: 0.985; 0.951

The time split each model predicts (rho: growth from 1,024 over the growth of a plain token's time):

| model | rho_draft, depth 1 / 2 | rho_rest, depth 1 / 2 | sum, depth 1 / 2 |
|---|---|---|---|
| M1 shared | 0.1 / 0.2 | 1.1 / 1.1 | 1.2 / 1.3 |
| M2 per query | 0.1 / 0.2 | 2.2 / 3.3 | 2.3 / 3.5 |
| M3 per pass | 1.0 / 2.0 | 2.0 / 2.0 | 3.0 / 4.0 |

At 130,048 a plain token grows by x' = 0.2437 plain tokens, 1.801 ms at Phase B's depth-0 tg128 (135.32 tok/s). Phase E: plain token 7.872 ms; depth 1 step 10.942, drafting 0.944; depth 2 step 12.838, drafting 1.754 ms.

## Precision

Spread of a prompt's log ratio implied by Phase A's depth-1 98.75 % interval (1.2780 to 1.3341, 40 prompts): at most 0.0519.
- 8 documents: 98.75 % half-width about 6.3 % of a level's ratio (document term alone)
- under M3, depth 1 at 130,048: ratio 1.059, lower bound near 0.996; at 65,536 1.134

## Crashes: planning figures

Xid 109 replay (`results/diag/xid_replay_*/requests.jsonl`, the CUDA_LAUNCH_BLOCKING run left out): default -ub 43 of 967 prefills failed; -ub 128 3 of 6129, over 9,515 full pieces of 128. At -ub 128 the logged batch starts were 0, 24, n - 132 and n - 4 as computed in 6129 of 6129 prefills (`cuts_match`).
Phase B: 3 of 63 llama-bench attempts failed (Xids 109; 13, 31; 13, 43), 2 without an Xid 109, over about 3.13 M prompt tokens (each invocation's fill plus six pp512 runs).

| scenario | rate | expected in the run | 95 % range | per first attempt at 130,048 |
|---|---|---|---|---|
| replay at -ub 128, per full piece | 3.15e-04 | 75.3 | 15.5 to 220.2 | 0.274 |
| Phase B, every failure, per prompt token | 0.96 per M | 29.3 | 6.1 to 85.7 | 0.117 |
| Phase B, without Xid 109, per prompt token | 0.64 per M | 19.6 | 2.4 to 70.7 | 0.080 |

576 first attempts in the run, 192 per arm. Neither scenario is a measurement of this design. The replay's 3 failures at -ub 128 all came at one prompt, so a rate per piece is a planning figure only.

### The crash rule's test (own-cause crashes, an MTP arm against the baseline)

One-sided exact binomial of the arm's share of the two arms' own-cause crashes, against its share of the prompt tokens they sent; failing when p < 0.05. With equal shares (192 requests each), the fewest crashes that make an arm failing, by the baseline's count:
- baseline 0: 5 (p 0.0312; 4 gives 0.0625)
- baseline 1: 7 (p 0.0352; 6 gives 0.0625)
- baseline 2: 9 (p 0.0327; 8 gives 0.0547)
- baseline 3: 10 (p 0.0461; 9 gives 0.0730)

Host faults without Xid 109 at Phase B's rate: 6.52 expected per arm over the run. Probability that an arm is made failing, with its own-cause rate per attempt added to the host's:

| own-cause rate per attempt | host rate 0 | host rate at Phase B's |
|---|---|---|
| 0.00 | 0.000 | 0.028 |
| 0.01 | 0.046 | 0.082 |
| 0.02 | 0.340 | 0.175 |
| 0.03 | 0.682 | 0.301 |
| 0.05 | 0.962 | 0.584 |

## Prefill at -ub 128, request times and limits

Replay: per-token prefill time at -ub 128 over the default, median per prompt, 38 prompts of 150 to 450 tokens: geometric mean 1.346 (1.217 to 1.525). Short prompts at depth 0; how the factor runs at long context is what the load pilot measures.

Phase B pp512 as it is:

| level | fill, baseline s | fill, depth 2 s | slowest request s | limit s | limit over slowest | limit by the registered rule |
|---|---|---|---|---|---|---|
| 1,024 | 0.2 | 0.2 | 5.2 | 120 | 22.9 | 120 |
| 16,384 | 3.7 | 4.0 | 9.2 | 120 | 13.0 | 120 |
| 65,536 | 16.2 | 17.8 | 23.7 | 180 | 7.6 | 180 |
| 130,048 | 34.9 | 38.2 | 45.7 | 300 | 6.6 | 300 |

x 1.35 (replay):

| level | fill, baseline s | fill, depth 2 s | slowest request s | limit s | limit over slowest | limit by the registered rule |
|---|---|---|---|---|---|---|
| 1,024 | 0.3 | 0.3 | 5.3 | 120 | 22.6 | 120 |
| 16,384 | 5.0 | 5.4 | 10.5 | 120 | 11.4 | 120 |
| 65,536 | 21.8 | 23.9 | 29.8 | 180 | 6.0 | 180 |
| 130,048 | 46.9 | 51.4 | 58.9 | 300 | 5.1 | 300 |

x 2.69:

| level | fill, baseline s | fill, depth 2 s | slowest request s | limit s | limit over slowest | limit by the registered rule |
|---|---|---|---|---|---|---|
| 1,024 | 0.5 | 0.6 | 5.6 | 120 | 21.5 | 120 |
| 16,384 | 9.9 | 10.9 | 15.5 | 120 | 7.7 | 120 |
| 65,536 | 43.7 | 47.8 | 53.7 | 180 | 3.4 | 180 |
| 130,048 | 93.9 | 102.8 | 110.3 | 300 | 2.7 | 360 |

## Cost

Decode from the M2 model; 30 s an arm-run and 1 + 1.5 s per 100,000 prompt tokens a request for everything else (assumed).

| prefill | arm-runs, min (baseline / depth 1 / depth 2) | block, min | six blocks, h | load pilot, min |
|---|---|---|---|---|
| Phase B pp512 as it is | 11.2 / 11.4 / 11.5 | 34.1 | 3.41 | 10.5 |
| x 1.35 (replay) | 13.7 / 14.2 / 14.2 | 42.2 | 4.22 | 12.8 |
| x 2.69 | 23.6 / 25.0 / 25.1 | 73.7 | 7.37 | 22.0 |

A crash, resumed, costs a restart and the request again, taken as 30 s and 1.5 requests (prefill x 1.35 (replay)):
- the replay's rate per piece: about 67 crashes, +1.79 h
- Phase B's rate, every failure: about 28 crashes, +0.75 h

## Memory, one slot, f16 target K/V (MiB)

CUDA reports 24,123 MiB (`results/a_20261205_144004/sq1/server_logs/spec-mtpe-n2__rep1.log`). Anchors: peaks {'ngram': 19461, 'e1_n2': 20267, 'd3_n2c8': 22809} (`load_pilot.peak_mib`); Phase B f16 peaks 19,657 at depth 0 and 22,887 at 131,072, so the compute buffers grow about 30 beyond the K/V. Target K/V and indexer at 131,072 cells, f16: 3,200; draft: 320. The anchors ran at the default -ub; at -ub 128 the compute buffers are expected to be smaller (not measured), so these are taken as upper estimates.

Each 8,192 cells of -c: 220 MiB (target and draft K/V and indexer).

| -c | top level | baseline estimate | depth 2 estimate | depth 2 left of 24,123 | at least 512 left |
|---|---|---|---|---|---|
| 131,072 | 130,048 | 22,473 to 22,887 | 23,589 to 23,599 | 524 to 534 | yes |
| 122,880 | 121,856 | 22,273 to 22,687 | 23,369 to 23,379 | 744 to 754 | yes |
| 114,688 | 113,664 | 22,073 to 22,487 | 23,149 to 23,159 | 964 to 974 | yes |

The margin: `bench/retest_runner.py` records a peak of 23,946 MiB of 24,576 (630 spare) at which 120 MiB allocations still failed; against CUDA's 24,123 that peak leaves 177. The runner's peak sampler reads every 0.5 s and misses transients.

## The load pilot's requests

Per arm, in this order: b1 (book-way-we-live-now) at 1,024, b1 (book-way-we-live-now) at 16,384, b1 (book-way-we-live-now) at 65,536, b1 (book-way-we-live-now) at 130,048, c1 (code-ggml-cuda) at 130,048, b2 (book-armadale) at 130,048, b1 (book-way-we-live-now) at 16,384; the second 16,384-token request of b1 checks that nothing is reused.
