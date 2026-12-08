# Phase G: predictions and planning figures (derivations, not evidence)

Inputs: `analysis/b_report_b_20261205_191636.md`, `analysis/b_extra_b_20261205_191636.md`, `analysis/a_more_a_20261205_144004.md`, `analysis/a_report_a_20261205_144004.md`, `analysis/e_more_e1_20261207_065552.md`, `PREREGISTRATION.md`, `bench/g_prompts_manifest_122880.json`, `bench/g_sources.json`, `results/diag/xid_replay_*/requests.jsonl`, and the server logs and pilot records named in the memory section.

## The prompts

`bench/g_prompts_manifest_122880.json`: sha256 1c1f322d7b2fcd2f77399e2d270e6ec396bbf45889cddcb3f05d32eacf14d04d, 32 prompts, lengths 1,024, 16,384, 65,536, 121,856, tokenizer identity 6dbfaed5f7b0..., system "You are a helpful assistant.".

| label | document | kind | final passage, tokens | tokens at 1,024 | tokens at 16,384 | tokens at 65,536 | tokens at 121,856 |
|---|---|---|---|---|---|---|---|
| b1 | book-way-we-live-now | book | 658 | 960 | 16,347 | 65,532 | 121,662 |
| b2 | book-armadale | book | 602 | 936 | 16,374 | 65,505 | 121,810 |
| b3 | book-daniel-deronda | book | 629 | 902 | 15,964 | 65,410 | 121,837 |
| b4 | book-our-mutual-friend | book | 591 | 983 | 16,353 | 65,410 | 121,640 |
| c1 | code-ggml-cuda | code | 633 | 1,009 | 16,380 | 65,529 | 121,821 |
| c2 | code-llama-context | code | 631 | 1,016 | 16,379 | 65,526 | 121,855 |
| c3 | code-llama-server | code | 641 | 1,007 | 16,374 | 65,534 | 121,853 |
| c4 | code-common-speculative | code | 655 | 1,023 | 16,376 | 65,524 | 121,850 |

Tokens with thinking on (the template's default, no `chat_template_kwargs`).
- 1,024: 902 to 1,023, mean 980; 1 to 122 under the level
- 16,384: 15,964 to 16,380, mean 16,318; 4 to 420 under the level
- 65,536: 65,410 to 65,534, mean 65,496; 2 to 126 under the level
- 121,856: 121,640 to 121,855, mean 121,791; 1 to 216 under the level
- every arm-run: 1,636,681 prompt tokens; the run, 3 arms x 6 blocks: 29.46 M
- final passages: 591 to 658 tokens

## Prompt batches at -ub 512 (the default)

n_batch 2048; a batch ends at the user message's start, every 2048 tokens, and 516 and 4 tokens before the prompt's end; each batch is cut into pieces of at most 512. The manifest's server model is the same (n_batch 2048, n_ubatch 512, checkpoint offsets 516 and 4).

- user message starts at token 24 in every prompt: yes
- largest piece over all 32 prompts: 512; pieces other than 512: 4, 24, 64 and 268 to 483 (27 sizes), as the manifest's `partial_ubatches` give them
- pieces in 150 to 340 (the main chunks that hung at the default -ub, with the offsets): SOME; in the prompt build's AVOID range 160 to 230: none
- book-way-we-live-now at 1,024 (960 tokens): 4 pieces, 1 of 512; batch starts 0, 24, 444, 956
- book-way-we-live-now at 16,384 (16,347 tokens): 34 pieces, 31 of 512; batch starts 0, 24, 2,072 to 14,360 every 2048, 15,831, 16,343
- book-way-we-live-now at 65,536 (65,532 tokens): 130 pieces, 127 of 512; batch starts 0, 24, 2,072 to 63,512 every 2048, 65,016, 65,528
- book-way-we-live-now at 121,856 (121,662 tokens): 240 pieces, 237 of 512; batch starts 0, 24, 2,072 to 120,856 every 2048, 121,146, 121,658
- full pieces of 512 per prompt, mean by level: 1,024: 1.0, 16,384: 31.0, 65,536: 127.0, 121,856: 237.0

The longest prompt in this repository's server logs (`results/**/server_logs/*.log`, `task.n_tokens`) has 130044 tokens, long enough to show the split at n - 516 (it needs more than 540) and a 2048-token batch (more than 2588). In the request records these results track (`batch_starts_ok` in `results/**/*__rep*.json`), 639 of 639 requests logged the batch starts read from the source, 486 of the 486 with more than 2588 tokens among them.

## Order of the 32 requests in every arm-run

Williams square over the levels (the runner's construction): 0 3 1 2 / 1 0 2 3 / 2 1 3 0 / 3 2 0 1; levels numbered 0 to 3 = 1,024, 16,384, 65,536, 121,856.

- b1 (book-way-we-live-now), row 0: 1,024, 121,856, 16,384, 65,536
- c1 (code-ggml-cuda), row 2: 65,536, 16,384, 121,856, 1,024
- b2 (book-armadale), row 1: 16,384, 1,024, 65,536, 121,856
- c2 (code-llama-context), row 3: 121,856, 65,536, 1,024, 16,384
- b3 (book-daniel-deronda), row 2: 65,536, 16,384, 121,856, 1,024
- c3 (code-llama-server), row 0: 1,024, 121,856, 16,384, 65,536
- b4 (book-our-mutual-friend), row 3: 121,856, 65,536, 1,024, 16,384
- c4 (code-common-speculative), row 1: 16,384, 1,024, 65,536, 121,856
- b: positions of each level within its documents: 1,024 [0, 1, 2, 3], 16,384 [0, 1, 2, 3], 65,536 [0, 1, 2, 3], 121,856 [0, 1, 2, 3]
- c: positions of each level within its documents: 1,024 [0, 1, 2, 3], 16,384 [0, 1, 2, 3], 65,536 [0, 1, 2, 3], 121,856 [0, 1, 2, 3]
- ordered pairs of levels adjacent within a document: 12 kinds, each [2] times
- arms: two 3 x 3 squares, rows [[0, 2, 1], [1, 0, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1], [0, 1, 2]]; ordered pairs of arms adjacent: 6 kinds, each [2] times; each arm first in 2 of the 6 rows

## Context cost of a plain token, from Phase B (f16 tg128, random token ids)

Phase B f16 tg128 retention: 0: 1.0000, 16,384: 0.9409, 32,768: 0.9187, 65,536: 0.8735, 131,072: 0.8032; f16 over q8_0 in tg128 at 131,072: 1.6784. Phase A's no-speculation rate 127.3 tok/s.

| level | mean prompt tokens | decode middle | x' | baseline rate, tok/s | retention against 1,024 |
|---|---|---|---|---|---|
| 1,024 | 980 | 1,236 | 0.0000 | 127.3 | 1.000 |
| 16,384 | 16,318 | 16,574 | 0.0631 | 119.7 | 0.941 |
| 65,536 | 65,496 | 65,752 | 0.1451 | 111.2 | 0.873 |
| 121,856 | 121,791 | 122,047 | 0.2302 | 103.5 | 0.813 |
- fallback top level 113,664 (counts taken as 50 under it): x' 0.2171

## Ratio to no speculation, interaction with 1,024, step cost

Phase A, held fixed: tokens a step (n - 1)/steps 1.7980 and 2.1607; step cost n / steps / ratio 1.380 and 1.600; ratio to no speculation 1.3058 and 1.3536.

| model | depth | R at 1,024 | R at 16,384 | R at 65,536 | R at 121,856 | e at 16,384 | e at 65,536 | e at 121,856 |
|---|---|---|---|---|---|---|---|---|
| M1 shared | 1 | 1.303 | 1.313 | 1.325 | 1.335 | 1.008 | 1.017 | 1.025 |
| M1 shared | 2 | 1.350 | 1.366 | 1.383 | 1.400 | 1.011 | 1.024 | 1.036 |
| M2 per query | 1 | 1.303 | 1.253 | 1.201 | 1.158 | 0.962 | 0.922 | 0.889 |
| M2 per query | 2 | 1.350 | 1.262 | 1.174 | 1.105 | 0.934 | 0.869 | 0.818 |
| M3 per pass | 1 | 1.303 | 1.218 | 1.134 | 1.068 | 0.935 | 0.870 | 0.820 |
| M3 per pass | 2 | 1.350 | 1.240 | 1.135 | 1.054 | 0.918 | 0.840 | 0.781 |

Largest change of an interaction when the top level falls to 113,664: 0.008

| model | depth | S at 1,024 | S at 65,536 | S at 121,856 | S(121,856) / S(1,024) |
|---|---|---|---|---|---|
| M1 shared | 1 | 1.380 | 1.357 | 1.346 | 0.976 |
| M1 shared | 2 | 1.600 | 1.562 | 1.544 | 0.965 |
| M2 per query | 1 | 1.380 | 1.497 | 1.552 | 1.125 |
| M2 per query | 2 | 1.600 | 1.841 | 1.956 | 1.222 |
| M3 per pass | 1 | 1.380 | 1.585 | 1.683 | 1.220 |
| M3 per pass | 2 | 1.600 | 1.904 | 2.049 | 1.281 |

Depth 2 over depth 1, and its value at 121,856 over its value at 1,024:
- M1 shared: 1,024: 1.036, 16,384: 1.040, 65,536: 1.044, 121,856: 1.048; 1.011
- M2 per query: 1,024: 1.036, 16,384: 1.007, 65,536: 0.977, 121,856: 0.954; 0.920
- M3 per pass: 1,024: 1.036, 16,384: 1.018, 65,536: 1.000, 121,856: 0.987; 0.952

The time split each model predicts (rho: growth from 1,024 over the growth of a plain token's time):

| model | rho_draft, depth 1 / 2 | rho_rest, depth 1 / 2 | sum, depth 1 / 2 |
|---|---|---|---|
| M1 shared | 0.1 / 0.2 | 1.1 / 1.1 | 1.2 / 1.3 |
| M2 per query | 0.1 / 0.2 | 2.2 / 3.3 | 2.3 / 3.5 |
| M3 per pass | 1.0 / 2.0 | 2.0 / 2.0 | 3.0 / 4.0 |

At 121,856 a plain token grows by x' = 0.2302 plain tokens, 1.701 ms at Phase B's depth-0 tg128 (135.32 tok/s). Phase E: plain token 7.872 ms; depth 1 step 10.942, drafting 0.944; depth 2 step 12.838, drafting 1.754 ms.

## Precision

Spread of a prompt's log ratio implied by Phase A's depth-1 98.75 % interval (1.2780 to 1.3341, 40 prompts): at most 0.0519.
- 8 documents: 98.75 % half-width about 6.3 % of a level's ratio (document term alone)
- under M3, depth 1 at 121,856: ratio 1.068, lower bound near 1.005; at 65,536 1.134

## Crashes: what is known, and at which clocks

Xid 109 replays (`results/diag/xid_replay_*/requests.jsonl`, the CUDA_LAUNCH_BLOCKING run left out), scored prefills by session, -ub and clock offsets (as booted: +100 graphics, +800 memory transfer rate; the runs of 2026-12-07 predate the record and ran as booted); exact 95 % intervals (Clopper-Pearson). Every replay sent the `baseline` server short prompts.

| session | -ub | offsets | prefills | failed | 95 % interval | longest prompt | largest piece | batch starts as computed |
|---|---|---|---|---|---|---|---|---|
| 20261207 | 128 | as booted | 6,129 | 3 | 0.0001 to 0.0014 | 448 | 128 | 6,129 |
| 20261207 | default | as booted | 967 | 43 | 0.0324 to 0.0594 | 448 | 420 | 967 |
| 20261208 | default | as booted | 821 | 44 | 0.0392 to 0.0713 | 392 | 364 | 821 |
| 20261208 | default | 0, 0 | 9,147 | 0 | 0.0000 to 0.0004 | 392 | 364 | 9,147 |

At stock clocks (both offsets at 0): 0 of 9,147 prefills failed, exact 95 % upper bound 0.0004 a request. Those prompts had at most 392 tokens, and no prefill in any replay had a piece above 420 tokens; every prompt of this phase passes pieces of 512 (mean 1.0 at 1,024, 31.0 at 16,384, 127.0 at 65,536, 237.0 at 121,856). No crash rate for this phase's prompts is derived from the replays.
Phase B, with the offsets: 3 of 63 llama-bench attempts failed (Xids 109; 13, 31; 13, 43), 2 without an Xid 109, over about 3.13 M prompt tokens (each invocation's fill plus six pp512 runs). No figure exists for these faults at stock clocks.

576 first attempts in the run, 192 per arm.

### The crash rule's test (own-cause crashes, an MTP arm against the baseline)

One-sided exact binomial of the arm's share of the two arms' own-cause crashes, against its share of the prompt tokens they sent; failing when p < 0.05. With equal shares (192 requests each), the fewest crashes that make an arm failing, by the baseline's count:
- baseline 0: 5 (p 0.0312; 4 gives 0.0625)
- baseline 1: 7 (p 0.0352; 6 gives 0.0625)
- baseline 2: 9 (p 0.0327; 8 gives 0.0547)
- baseline 3: 10 (p 0.0461; 9 gives 0.0730)

Host faults without Xid 109 at Phase B's rate, measured with the offsets: 6.27 expected per arm over the run. Probability that an arm is made failing, with its own-cause rate per attempt added to the host's; the first column is the host adding none, the second Phase B's rate as a scenario:

| own-cause rate per attempt | host rate 0 | host rate at Phase B's (with the offsets) |
|---|---|---|
| 0.00 | 0.000 | 0.027 |
| 0.01 | 0.046 | 0.082 |
| 0.02 | 0.340 | 0.177 |
| 0.03 | 0.682 | 0.306 |
| 0.05 | 0.962 | 0.594 |

## Request times and limits at -ub 512

Prefill from Phase B's f16 pp512 rates by depth (llama-bench, pieces of 512, measured with the offsets) as they are, and those prompt times multiplied by 2 as a margin (assumed); decode from Phase A's rate, also with the offsets. Neither was measured at stock clocks; the load pilot measures the prompt times.

Phase B pp512 as it is:

| level | fill, baseline s | fill, depth 2 s | slowest request s | limit s | limit over slowest | limit by the registered rule |
|---|---|---|---|---|---|---|
| 1,024 | 0.2 | 0.2 | 5.2 | 120 | 22.9 | 120 |
| 16,384 | 3.7 | 4.0 | 9.2 | 120 | 13.0 | 120 |
| 65,536 | 16.2 | 17.8 | 23.7 | 180 | 7.6 | 180 |
| 121,856 | 32.4 | 35.4 | 42.8 | 300 | 7.0 | 300 |

x 2:

| level | fill, baseline s | fill, depth 2 s | slowest request s | limit s | limit over slowest | limit by the registered rule |
|---|---|---|---|---|---|---|
| 1,024 | 0.4 | 0.4 | 5.4 | 120 | 22.1 | 120 |
| 16,384 | 7.4 | 8.1 | 12.9 | 120 | 9.3 | 120 |
| 65,536 | 32.4 | 35.5 | 41.4 | 180 | 4.3 | 180 |
| 121,856 | 64.7 | 70.9 | 78.2 | 300 | 3.8 | 300 |

Seconds from an arm-run's first request to the end of each document, in the run's order (prefill Phase B pp512 as it is; warm-up not included):

- baseline: b1 77, c1 155, b2 232, c2 310, b3 387, c3 464, b4 542, c4 619
- spec-mtpe-n1: b1 79, c1 158, b2 237, c2 317, b3 396, c3 475, b4 554, c4 633
- spec-mtpe-n2: b1 79, c1 159, b2 238, c2 317, b3 397, c3 476, b4 555, c4 634

## Cost

Decode from the M2 model; 30 s an arm-run and 1 + 1.5 s per 100,000 prompt tokens a request for everything else (assumed). Before crashes.

| prefill | arm-runs, min (baseline / depth 1 / depth 2) | block, min | six blocks, h | load pilot, min |
|---|---|---|---|---|
| Phase B pp512 as it is | 10.8 / 11.1 / 11.1 | 32.9 | 3.29 | 10.1 |
| x 2 | 17.8 / 18.7 / 18.7 | 55.3 | 5.53 | 16.5 |

A crash, resumed, costs a restart and the request again, taken as 30 s and 1.5 requests (prefill Phase B pp512 as it is): 0.6 min at 1,024, 0.7 min at 16,384, 1.1 min at 65,536, 1.5 min at 121,856. No number of crashes is planned: no rate for these prompts at stock clocks exists.

## Memory, one slot, f16 target K/V (MiB)

CUDA reports 24,123 MiB (`results/a_20261205_144004/sq1/server_logs/spec-mtpe-n2__rep1.log`). Anchors: peaks {'ngram': 19461, 'e1_n2': 20267, 'd3_n2c8': 22809} (`load_pilot.peak_mib`); Phase B f16 peaks 19,657 at depth 0 and 22,887 at 131,072, so the compute buffers grow about 30 beyond the K/V. Target K/V and indexer at 131,072 cells, f16: 3,200; draft: 320. The anchors ran at the default -ub (512), as this phase does.

Each 8,192 cells of -c: 220 MiB (target and draft K/V and indexer).

| -c | top level | baseline estimate | depth 2 estimate | depth 2 left of 24,123 | at least 512 left |
|---|---|---|---|---|---|
| 131,072 | 130,048 | 22,473 to 22,887 | 23,589 to 23,599 | 524 to 534 | yes |
| 122,880 | 121,856 | 22,273 to 22,687 | 23,369 to 23,379 | 744 to 754 | yes |
| 114,688 | 113,664 | 22,073 to 22,487 | 23,149 to 23,159 | 964 to 974 | yes |

The margin: `bench/retest_runner.py` records a peak of 23,946 MiB of 24,576 (630 spare) at which 120 MiB allocations still failed; against CUDA's 24,123 that peak leaves 177. The runner's peak sampler reads every 0.5 s and misses transients.

## The load pilot's requests

Per arm, in this order: b1 (book-way-we-live-now) at 1,024, b1 (book-way-we-live-now) at 16,384, b1 (book-way-we-live-now) at 65,536, b1 (book-way-we-live-now) at 121,856, c1 (code-ggml-cuda) at 121,856, b2 (book-armadale) at 121,856, b1 (book-way-we-live-now) at 16,384; the second 16,384-token request of b1 checks that nothing is reused.
