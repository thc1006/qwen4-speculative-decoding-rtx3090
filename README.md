# Qwen4-35B-A3B on one RTX 3090 with llama.cpp

How fast Qwen4-35B-A3B decodes on a single 24 GB RTX 3090 under llama.cpp, and
what changes that speed: MTP speculative decoding, the K/V cache type at long
context, where the 11.5 GB n-gram ("engram") table lives, the power limit, and
CPU threads.

**The card is overclocked.** On this host the RTX 3090 runs with clock offsets
of +100 MHz graphics and +800 MT/s memory transfer rate (+400 MHz of memory
clock; 2,220 and 10,151 MHz maximum, against 2,130 and 9,751 at stock),
applied at every boot by a service, which is not to be changed at present.
Every phase ran in that state and every number below is for it: compare
results within this repository, not with cards at stock clocks. What the
offsets can and cannot change is in the
[erratum](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#erratum-the-card-ran-with-clock-offsets-in-every-phase-2026-12-05).

The quantisation used here, UD-IQ4_XS, is two files. The first, 20.5 GB, goes
on the card. The second, 11.5 GB, is the per-layer n-gram table
(`per_layer_token_embd`). llama.cpp keeps it in host memory, as it does every
input-layer tensor, and gathers its rows on the CPU. The runs pass `-ot
per_layer_token_embd=CPU`, which restates that.

**Status, 2026-12-07:** phases L1 to L3, A, its replication A2, B, D, E and F
have run. Their results and limits are below.

## Results so far

| phase | question | on this host |
|---|---|---|
| [L1](#l1-baseline-no-speculation) | How fast is plain decoding, and what moves it? | tg128 averaged 109.67 tok/s over six identical invocations with the table prefetched at load (`--lazy-mode off`, not llama.cpp's default); the fastest was 8.2 % above the slowest in tg128 and 66.0 % in pp512. CPU threads moved pp512 (648 tok/s at one, 1,914 at eight), not tg128. |
| [L2](#l2-where-the-n-gram-table-is-read-from) | Does it matter how the 11.5 GB n-gram table is read? | Copied into process memory: means of tg128 134.13 tok/s and pp512 4,774.75, with tg128 within 0.4 % across six runs. Through the file mapping: prefetched at load, means of 113.49 and 1,733.60, with pp512 varying by 29.7 % from run to run; rows read on demand, llama.cpp's default here, 118.19 and 2,025.73, varying by 26.5 %. |
| [L3](#l3-can-other-work-share-the-host) | Can other work run on vCPUs 8-10 while the benchmark runs on 0-7? | tg128 stayed within 1 % under every load there. pp512 stayed within 2 % under CPU load, but was not shown to under memory-bandwidth load or a loop of this repository's tests. Later phases run no other work during measurements and keep the 1 s GPU sampler; two stray shell loops did run, one from another project through every phase and one from a review agent of this work during A2 and Phase D ([erratum](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#erratum-two-shell-loops-ran-on-the-host-during-measurements-2026-12-07)). |
| [A](#a-mtp-speculative-decoding-by-draft-depth) | Does MTP speculative decoding speed decoding up, and at which draft depth? | On MT-Bench's first turns, decode ran 1.31 times as fast as without speculation at depth 1, 1.35 at depth 2, 1.25 at depth 3 and 1.14 at depth 4. Later phases use depth 1, the smallest not shown more than 2 % slower than the fastest, by a narrow margin; A2, run a day later with the same build, gave ratios within 0.001 of these and the same choice by as narrow a margin. |
| [B](#b-decode-by-context-depth-and-kv-cache-type) | How much does decode slow with context in the cache, and with which K/V cache type? | At 131,072 tokens of context, decode kept 0.483 of its rate at depth 0 with a q8_0 cache and 0.803 with f16; there f16 decoded 1.68 times as fast as q8_0, a gap that includes q8_0 decoding about 5 % below its depth-0 clock under the power cap, with this build, which an open llama.cpp pull request changes for q8_0. Later phases without speculation use f16 when their requests reach 16,384 tokens. |
| [D](#d-qwen36s-speculation-conditions-run-on-qwen4) | Does speculation lose on Qwen4 where it lost on Qwen3.6? | Where qwen3.6 found it slower and the result could be judged here, it is slower here too: `ngram-cache` at 0.73 of no speculation's decode rate, `ngram-mod` at 0.995, Qwen3.5-0.8B as an external draft model at 0.51, MTP at depth 8 at 0.84. With thinking off, MTP at depth 4 was faster (1.14). Counting prompt processing, depth 2 was 1.30 times as fast with one request in flight and 1.14 with four; at eight, crashes leave it unjudged. |
| [E](#e-truncating-mtp-drafts-with-p_min) | Does cutting MTP drafts short with `--spec-draft-p-min` beat depth 1? | No. Depths 2, 4 and 8 with p_min 0.3 or 0.75 all decoded slower than depth 1 without truncation, by 6 to 32 %, and at depth 2 truncation was slower than none. Later phases keep depth 1 without truncation. |
| [F](#f-cuda-graphs-and-truncated-mtp-drafts) | Where does a truncated draft lose its time? | No registered verdict: seven of the eight speculative arms crashed in two or more blocks and the baselines in none, so under the crash rule neither test is judged. Described: the truncated arm's extra time came to about 5 ms for each step on which it rebuilt the target's graph; the registration's split puts about 1.9 ms of that, measured on untruncated depth 2 with llama's graph reuse off, on the rebuild and the comparison with the last graph, and the remaining 3 ms, not measured on its own, on running the step without the recorded graph and recording it again. With CUDA graphs off, no speculation and the untruncated arms ran 15 to 19 % slower. Depth 1 without truncation stays. |

## Phases

<a id="phase-l1"></a><a id="l1-results"></a>

### L1: baseline, no speculation

`llama-bench`, no speculative decoding, pp512 and tg128, five repetitions per
invocation. Driver: [`bench/run_l1.sh`](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/bench/run_l1.sh).

- K/V type (q8_0, f16) crossed with context depth (0 to 131,072 tokens)
- the n-gram table prefetched whole at load or row by row (`--lazy-mode off` or `on`), read through the file mapping either way
- power limit 420, 350, 280 and 220 W
- CPU threads 12, 8, 4, 2 and 1

46 invocations, all completed. On this host, tg128 at this phase's default
arguments (`--lazy-mode off`, chosen before llama.cpp's own default was
understood) averaged 109.67 tok/s and pp512 1,618.88, but among those six invocations,
whose arguments were identical, the fastest was 8.2 % above the slowest in
tg128 and 66.0 % in pp512. All six read the table with `--lazy-mode off`. The
four invocations that read it with `--lazy-mode on` ran at 115.56 to 116.73
tok/s in tg128 and 1,500.75 to 1,513.97 in pp512. llama.cpp's default,
`--lazy-mode auto`, chooses `on` for a table this size. The likely cause of
the spread, page-cache eviction, is a hypothesis the next phase tests: the
two files (29.84 GiB) are larger than the memory that was available
(23.59 GiB), though not than the host's 31.28 GiB.

pp512 depends on CPU threads (648 tok/s at one, 1,914 at eight); tg128 does not.
At 131,072 tokens of context, tg128 kept 0.571 of its depth-0 rate with a q8_0
cache and 0.897 with f16. With f16, tg128 was higher at 16,384 to 65,536
tokens than at none, which depth cannot cause: these ratios mix depth with
page-cache state.
Verdicts, numbers and caveats:
[PREREGISTRATION.md](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#l1-results-2026-12-05),
[the report](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/analysis/l1_report_l1_20261205_004021.md),
[raw data](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/results/l1_20261205_004021/index.tsv).

<a id="l2-results"></a>

### L2: where the n-gram table is read from

<a href="analysis/plot_l2_placement.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l2_placement_dark.png">
  <img alt="Dot plots of tg128 and pp512 for three ways of reading the n-gram table, six invocations each: copied into process memory is fastest and steadiest. Numbers below." src="analysis/plot_l2_placement.png">
</picture>
</a>

<details><summary>The numbers in this figure (tok/s)</summary>

| placement | tg128 mean | tg128 range | pp512 mean | pp512 range |
|---|---|---|---|---|
| Copied into process memory (`--load-mode none`) | 134.13 | 133.82 to 134.42 | 4,774.75 | 4,678.74 to 4,820.59 |
| Mapped, rows read on demand (`--lazy-mode on`) | 118.19 | 115.97 to 119.82 | 2,025.73 | 1,693.10 to 2,142.05 |
| Mapped, prefetched at load (`--lazy-mode off`) | 113.49 | 109.66 to 114.91 | 1,733.60 | 1,458.17 to 1,891.00 |

</details>

L2 compared three ways of reading the table, six times each in balanced
orders, with llama-bench pinned to eight vCPUs. Copying the table into process
memory (`--load-mode none`) ran tg128 at 134.13 tok/s and pp512 at 4,774.75,
with the six tg128 values within 0.4 % of each other. Through the file mapping
with llama.cpp's default lazy reads it ran 118.19 and 2,025.73, and with the
whole table prefetched at load 113.49 and 1,733.60. In pp512 both mapped
conditions varied from run to run, by 26.5 % and 29.7 % in that order, and the copy by
3.0 %. Other work ran on the host during part of the phase, against its
registration; the report shows how the figures change without the three
invocations that span the timestamped activity (the copy stays fastest and
steadiest). The copy's process peaked at about 12 GiB of resident memory, and
these runs used random tokens; whether the gap holds on a host with more RAM,
or on real text, was not measured.
[Verdicts and caveats](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#l2-results-2026-12-05),
[the report](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/analysis/l2_report_l2_20261205_012903.md).

<a id="l3-results"></a>

### L3: can other work share the host

<a href="analysis/plot_l3_interference.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l3_interference_dark.png">
  <img alt="Change against the idle reference for seven L3 conditions, 90 % intervals, registered bounds shaded. tg128 within 1 % except with 8 workers on the benchmark's vCPUs; pp512 within 2 % only idle and under CPU load elsewhere. Numbers below." src="analysis/plot_l3_interference.png">
</picture>
</a>

<details><summary>The numbers in this figure (change against the reference, %; 8–10 and 0–7 are vCPUs)</summary>

| condition | tg128, % | 90 % interval | within 1 %? | pp512, % | 90 % interval | within 2 %? |
|---|---|---|---|---|---|---|
| N2, idle, second reference | 0.0 | −0.2 to +0.1 | yes | +0.1 | −0.2 to +0.4 | yes |
| C, 3 CPU workers, 8–10 | 0.0 | −0.2 to +0.2 | yes | −0.2 | −0.5 to +0.2 | yes |
| M, memory bandwidth, 8–10 | −0.7 | −0.8 to −0.5 | yes | −3.0 | −4.6 to −1.4 | not shown |
| R, repo's tests, 8–10 | −0.1 | −0.2 to 0.0 | yes | −1.5 | −2.9 to −0.2 | not shown |
| T0, GPU sampler stopped | −0.2 | −0.2 to −0.1 | yes | −1.3 | −2.4 to −0.2 | not shown |
| W, 20 % of vCPU 7 | 0.0 | −0.1 to +0.1 | yes | −4.4 | −6.0 to −2.6 | below |
| P, 8 CPU workers, 0–7 | −8.9 | −9.3 to −8.6 | below | −11.7 | −13.8 to −9.5 | below |

</details>

L3 asked whether other work can run on three of the host's vCPUs while the
benchmark runs on eight others, and whether the 1 s GPU sampler every phase
runs changes the result. Ten rounds of eight conditions, with the table copied
into memory as in L2. tg128 stayed within the 1 % bound in every condition but
one, eight CPU-bound workers on the benchmark's own vCPUs, which cost 8.9 %;
memory-bandwidth load on the other vCPUs still cost a measurable 0.7 %. pp512
was not shown to be within its 2 % bound under memory-bandwidth load (mean
ratio 0.970 to the idle reference), a loop of this repository's tests (0.985)
and the sampler stopped (0.987); under 20 % load on one benchmark vCPU it was
below the bound (0.956). Counted after the run, most of that loss is single
slow repetitions. In the first three of those conditions they ran 15 to 23 %
below the median idle repetition and appeared in 10 of 30 invocations, against
none of the 20 idle reference invocations and none of the 10 with the other
vCPUs running a CPU load. They were more frequent at the end: in the last two
rounds all six invocations of those three conditions had one, and the six idle
or CPU-load invocations of the same rounds had none. Their cause was not
identified. Under the decision registered before the run, later phases run no
other work during measurements, because the test loop was not shown equivalent,
and keep the sampler, because stopping it was not shown equivalent. The Claude
Code session that launched the run compacted its conversation during one
invocation with slow repetitions and most of one without; none of the other
nine with slow repetitions had a recorded event beside it. That and other
recorded activity are listed in the caveats. Two invocations aborted with a GPU
context-switch timeout (Xid 109) and were run again.
[Verdicts and caveats](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#l3-results-2026-12-05),
[the report](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/analysis/l3_report_l3_20261205_025955.md).

<a href="analysis/plot_l3_repetitions.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l3_repetitions_dark.png">
  <img alt="Every pp512 repetition of L3 in run order, in three panels by condition group, with the slow ones filled: none for N, N2 and C, 13 for M, R and T0, 43 for W and P. Numbers below." src="analysis/plot_l3_repetitions.png">
</picture>
</a>

<details><summary>The numbers in this figure</summary>

| conditions | repetitions | below the cut | invocations with one or more below | lowest |
|---|---|---|---|---|
| N, N2, C | 150 | 0 | 0 of 30 | 4,616 |
| M, R, T0 | 150 | 13 | 10 of 30 | 3,726 |
| W, P | 100 | 43 | 17 of 20 | 3,680 |

Cut: 4,372.7 tok/s.

</details>

<a id="phase-a-results"></a>

### A: MTP speculative decoding by draft depth

Phase A measured MTP speculative decoding with the head embedded in the Qwen4
GGUF, at draft depths 1 to 4, through llama-server on MT-Bench's first turns
(40 prompts, five per category, responses up to 512 tokens, thinking on at the
template's effort "high"). Against no speculation, decode ran 1.306 times as
fast at depth 1, 1.354 at depth 2, 1.252 at depth 3 and 1.137 at depth 4; every
depth's 98.75 % interval lies above 1. Acceptance fell from 0.798 at depth 1 to
0.319 at depth 4. The gain was largest on math and extraction prompts and
smallest on humanities, roleplay and writing. Over only the prompts whose
responses ran to 512 tokens in every request it was lower, 1.273 at depth 1 and
1.294 at depth 2; the other prompts were admitted by a revision made after the
pilot had shown depth 4 gaining on them. Request wall time per generated token,
which includes prompt processing, fell to 0.781 and 0.753 of no speculation's.
Speculation changed the text, so each arm's rate is over its own response: at
each depth at most one request in ten matched the baseline's, and lengths
differed. The rule registered before the run picks depth 1, the smallest depth
not shown more than 2 % slower than the fastest, for later phases; the
margin is narrow, and leaving out either of two
prompts would pick depth 2. All four ratios were above their predicted ranges
while acceptance was below its assumed values. The card ran with clock offsets
of about 4 % on both clocks in every phase, which the results did not say at
first; the
[erratum](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#erratum-the-card-ran-with-clock-offsets-in-every-phase-2026-12-05)
sets out what that can change. The host aborted nine arm-runs with GPU
context-switch timeouts (Xid 109); they were run again or left out as
registered. A2, the same design run a day later with the same build and
runner, gave ratios within 0.001 of these and named depth 1 again, by as
narrow a margin
([A2's results](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#phase-a2-results-2026-12-06)).
[Verdicts and caveats](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#phase-a-results-2026-12-05),
[the report](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/analysis/a_report_a_20261205_144004.md).

<a href="analysis/plot_a_depth.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_a_depth_dark.png">
  <img alt="Two panels by draft depth 1 to 4. Decode rate against no speculation: 1.306, 1.354, 1.252 and 1.137, each above the range predicted before the run, every 98.75 % interval above 1; depth 1 chosen. Acceptance: 0.798, 0.581, 0.427 and 0.319, each below the range assumed before the run. Numbers below." src="analysis/plot_a_depth.png">
</picture>
</a>

<details><summary>The numbers in this figure</summary>

| depth | ratio to no speculation | 98.75 % interval | predicted range | acceptance | assumed acceptance |
|---|---|---|---|---|---|
| 1 (chosen) | 1.3058 | 1.2780 to 1.3341 | 0.97 to 1.25 | 0.798 | 0.84 to 0.94 |
| 2 | 1.3536 | 1.2998 to 1.4096 | 0.96 to 1.33 | 0.581 | 0.63 to 0.73 |
| 3 | 1.2520 | 1.1918 to 1.3152 | 0.84 to 1.23 | 0.427 | 0.45 to 0.55 |
| 4 | 1.1366 | 1.0770 to 1.1994 | 0.71 to 1.11 | 0.319 | 0.33 to 0.43 |

</details>

<a id="phase-b-results"></a>

### B: decode by context depth and K/V cache type

Phase B measured llama-bench's decode (tg128) and prompt processing (pp512)
with 16,384 to 131,072 tokens already in the cache, the K/V cache in q8_0 or
f16, six rounds in random orders. With q8_0, decode kept 0.873 of its depth-0
rate at 16,384 tokens and 0.483 at 131,072; with f16, 0.941 and 0.803. At
131,072 tokens f16 decoded 1.68 times as fast as q8_0 (108.7 and 64.8 tok/s),
and it was not slower at any depth. The rule registered before the run gives
f16 K/V to later phases without speculation whose requests reach 16,384
tokens. The gap at 65,536 and 131,072 includes a clock difference: q8_0's
decode there ran under the card's power cap, 2 and 5 % below its depth-0
clock, while f16's did not. The result is for this build: an open llama.cpp
pull request gives q8_0 the kernel f16 already uses. Three of the 63
invocations aborted with CUDA errors, two of them while filling the cache and
with GPU faults this host had not logged since it booted in October (Xid 13,
31 and 43), one with the context-switch timeout of the earlier phases (Xid
109). The same arguments ran cleanly when repeated, and this run cannot say
whether the build or the clock offsets cause the faults.
[Verdicts and caveats](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#phase-b-results-2026-12-05),
[the report](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/analysis/b_report_b_20261205_191636.md).

<a href="analysis/plot_b_depth.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_b_depth_dark.png">
  <img alt="Two panels against tokens already in the cache, 0 to 131,072. Decode (tg128) kept: f16 falls to 0.803, q8_0 to 0.483. Prompt processing (pp512) kept: both types alike, 0.82 at 16,384, 0.84 at 32,768, 0.674 and 0.658 at 131,072. Numbers below." src="analysis/plot_b_depth.png">
</picture>
</a>

<details><summary>The numbers in this figure</summary>

| depth | test | q8_0 kept | 95 % interval | f16 kept | 95 % interval |
|---|---|---|---|---|---|
| 16,384 | tg128 | 0.8730 | 0.8713 to 0.8747 | 0.9409 | 0.9386 to 0.9432 |
| 32,768 | tg128 | 0.7861 | 0.7837 to 0.7885 | 0.9187 | 0.9170 to 0.9204 |
| 65,536 | tg128 | 0.6498 | 0.6483 to 0.6514 | 0.8735 | 0.8711 to 0.8760 |
| 131,072 | tg128 | 0.4832 | 0.4820 to 0.4843 | 0.8032 | 0.8011 to 0.8053 |
| 16,384 | pp512 | 0.8157 | 0.8057 to 0.8258 | 0.8230 | 0.8200 to 0.8261 |
| 32,768 | pp512 | 0.8359 | 0.8326 to 0.8392 | 0.8440 | 0.8404 to 0.8477 |
| 65,536 | pp512 | 0.7735 | 0.7278 to 0.8221 | 0.7534 | 0.7329 to 0.7746 |
| 131,072 | pp512 | 0.6585 | 0.6537 to 0.6633 | 0.6738 | 0.6629 to 0.6848 |

</details>

<a id="phase-d-results"></a>

### D: qwen3.6's speculation conditions, run on Qwen4

Phase D ran on Qwen4 the conditions under which the qwen3.6 repository had
measured speculation on Qwen3.6-35B-A3B, on Phase A's prompts and server, each
against no speculation run alongside it. Only the direction is set beside
qwen3.6's: the host, build, quantisation, prompts, token cap and measure all
differ. Where qwen3.6 showed speculation slower and the result could be judged
here, it is slower here too: `ngram-cache` decoded at 0.732 of no
speculation's rate, `ngram-mod` at 0.995, Qwen3.5-0.8B as an external draft
model (there is no small Qwen4, so this is a weak analogue of qwen3.6's) at
0.512, and MTP at depth 8 at 0.839. MTP at depth 7, at 0.876, fell inside the
0.82 to 0.91 predicted from Phase A's step cost. The other conditions are
reported without a comparison, as registered. `ngram-map-k4v` was within 2 %
of no speculation. With thinking off, MTP ran 1.31 times as fast at depth 1
and 1.14 at depth 4 when responses stopped freely, and 1.30 and 1.12 when they
ran to 512 tokens. Measured as the server's total rate while it was kept full,
prompt processing included, depth 2 ran 1.30 times as fast as no speculation
with one request in flight and 1.14 with four. At eight both MTP arms crashed
in three blocks, each time with a GPU context-switch timeout (Xid 109), so the
registered rule reports them as crashing and gives no ratio. In Phase A, A2
and each Phase D run 21 to 26 % of arm-runs ended with that timeout, in all
but D3 most at the same four prompts; the cause is not known. Two shell loops
ran on the host: one from another project through every phase, and one from a
review agent of this work during A2 and Phase D
([erratum](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#erratum-two-shell-loops-ran-on-the-host-during-measurements-2026-12-07)).
[Verdicts and
caveats](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#phase-d-results-2026-12-07),
[D1](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/analysis/d_report_d1_20261206_191559.md),
[D2](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/analysis/d_report_d2_20261206_230950.md),
[D3](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/analysis/d_report_d3_20261207_020901.md).

### E: truncating MTP drafts with p_min

`--spec-draft-p-min P` ends an MTP draft at the first position whose top
candidate's probability falls below P. Phase E ran depths 2, 4 and 8 with P at
0.3 and at 0.75 against depth 1 and depth 2 without truncation, one request at
a time with thinking on, in ten blocks; 22 of 119 arm-runs ended with the same
GPU timeout (Xid 109) as in earlier phases, and three arms rest on nine
blocks. No truncated arm was faster than depth 1: at 0.3 they ran at 0.94,
0.78 and 0.68 of its decode rate at depths 2, 4 and 8, at 0.75 at 0.77 to
0.79. At depth 2, truncation ran at 0.91 of no truncation at 0.3 and 0.76 at
0.75. At 0.75, 38 to 40 % of draft calls returned no draft and drafts rarely
went past the fourth position: depth 8 drafted 0.920 tokens a step and depth 4
0.911, and the two decoded within 2 % of each other. A model built before the
run from Phase A's step cost had predicted depth 2 at 0.3 to be faster than
depth 1; it was not. Described after the run: in both truncated depth-2 arms a
step took longer than in untruncated depth 2, not in drafting, which took no
longer, but in the rest of the step, which holds the target's verification,
the draft head's untimed re-run over the tokens the target was given, and
everything else the server does per step, though the target was given fewer
tokens. Depth 2 at 0.75 gave the target fewer tokens a step than depth 1 (1.86
against 2) and its step outside drafting was still 2.4 ms longer. How many
tokens a truncated arm gives the target changes from step to step; whether
that is what costs the time was not tested. [Verdicts and
caveats](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#phase-e-results-2026-12-07),
[the
report](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/analysis/d_report_e1_20261207_065552.md).

### F: CUDA graphs and truncated MTP drafts

Phase E's truncated drafts lost their time outside drafting, in the rest of
the step. llama.cpp builds a compute graph for each decode step and reuses the
last one when the step has the same shape. With CUDA graphs on, the backend
records the graph's kernel launches once and replays them; when the graph
changes, it launches the kernels one by one until the graph has stayed the
same for a step, then records it again. A truncated draft changes how many
tokens the target checks from step to step. Phase F ran no speculation, depth
1, depth 2 and depth 2 with p_min 0.3, each with CUDA graphs on and off for
the whole process, and the two depth-2 arms also with llama's graph reuse off,
in ten blocks, one request at a time. In a pilot the two truncated arms with
the graphs on logged 0.29 dropped recordings a step, no speculation and the
untruncated arms under 0.04.

The run gives no registered verdict. 48 of 134 arm-runs ended with the same
GPU timeout (Xid 109) as in earlier phases, none of them a run without
speculation. The registered crash rule counts these timeouts against an arm
only when no baseline had one, so seven of the eight speculative arms count
as crashing and neither of the two registered tests is judged.

Described, over the blocks in which each arm counted: the truncated arm
rebuilt the target's graph on 0.295 of its steps, untruncated depth 2 on
0.020. Its extra time, beyond what the untruncated arms' times give for the
number of tokens it checked, was 1.46 ms a step, or 4.95 ms for each rebuilt
step. With CUDA graphs off it fell to 0.43 ms a step, 1.46 ms for each rebuilt
step, which the registration takes as llama's rebuild. With reuse off, depth 2
took 1.91 ms more a step outside drafting, which the registration takes as the
rebuild and the backend's comparison of the new graph with the last one. The
3.04 ms left of the 4.95 after those 1.91 is what the registration's split
assigns to launching the kernels one by one and recording them again; it was
not measured on its own. With the graphs off, no speculation, depth 1 and
depth 2 ran at 0.81 to 0.85 of their rate. The arms with the graphs off
crashed in 22 of 55 attempts, the same four arms with them on in 13 of 50.
Depth 1 without truncation stays. [Verdicts and
caveats](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#phase-f-results-2026-12-07),
[the
report](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/analysis/d_report_f1_20261207_163236.md).

## How the measurements are made

Every phase is written into [PREREGISTRATION.md](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md)
and committed before it runs: the conditions, their order, the analysis, and a
numeric prediction for each question. The commit history is the record of what
was fixed before the data existed. Results that a phase did not predict are
reported as observations, not as findings.

Within a phase, conditions run in rounds whose order alternates, cycles
through every order, or is drawn at random, so that drift
over a session (temperature, page cache, clocks) falls on every condition. A
condition that crashes or runs out of memory is reported as that outcome.

## Host, build and weights

| | |
|---|---|
| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W (the card's default); clock offsets +100 MHz graphics and +800 MT/s memory transfer rate, applied at boot by a service on this host, in every phase ([erratum](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md#erratum-the-card-ran-with-clock-offsets-in-every-phase-2026-12-05)) |
| Host | KVM guest, 12 vCPUs of an i9-13900, 31 GiB RAM, Debian 13 |
| llama.cpp | [`a274a3948`](https://github.com/ggml-org/llama.cpp/commit/a274a3948fa5c917d54a3f28fe8af74bca513688), CUDA 13.3, sm_86, built by [`build_llamacpp.sh`](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/build_llamacpp.sh) |
| Weights | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at revision `85a51187`, UD-IQ4_XS, sha256-checked by [`fetch_quant.sh`](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/fetch_quant.sh) |

## Figures from elsewhere this work starts from

- `llama-bench` tg128 133.82 ± 0.07 tok/s on one RTX 3090 at llama.cpp b12973,
  CUDA 12.6 ([cpuchip/qwen4-3090](https://github.com/cpuchip/qwen4-3090)). Not
  comparable with the figures here: Q4_K_M rather than UD-IQ4_XS, the table
  read lazily through the mapping, llama-bench's default f16 cache, another
  build and host.
- On an RTX 5090 Laptop GPU, with IQ4_XS and the build of [llama.cpp
  #33682](https://github.com/ggml-org/llama.cpp/pull/33682) with its change
  turned off, tg128 with a q8_0 cache fell from 145.65 tok/s at depth 0 to
  70.25 at depth 131,072, and with an f16 cache from 153.53 to 125.38. These
  figures were in the pull request's description on 2026-12-04 and are no
  longer.

## Earlier work

- [qwen3.6-speculative-decoding-rtx3090](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090):
  llama.cpp speculative decoding for Qwen3.6-35B-A3B, the same model class, on
  another RTX 3090.
- [qwen3.8-speculative-decoding-rtx3090](https://github.com/thc1006/qwen3.8-speculative-decoding-rtx3090):
  mostly Qwen3.8-27B. 54 of the 68 JSON files at the top of its results/
  record this host; the other 14 are the warp-kernel phases, run on two other
  hosts, and phase A's second-host run. Those from this host record the host,
  not the card's uuid. 51 of the 54 ran with both clock offsets at zero;
  phases R and R2 started there and set the memory offset to +/-800 in some
  arms on purpose, and the dry run before the reset recorded the 2,220 and
  10,151 MHz maximum clocks the card had as found.

Their absolute rates are not comparable with this repository's: each used its
own build, model and clock state, and measured its own baseline.

## Licence

Code: MIT ([LICENSE](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/LICENSE)).
Measurement data: CC0 1.0 ([DATA_LICENSE](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/DATA_LICENSE)).
MT-Bench's question file in `bench/prompts/`: Apache-2.0, from FastChat
([source note](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/bench/prompts/MT_BENCH_SOURCE.txt)).
