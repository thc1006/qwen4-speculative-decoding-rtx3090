# Qwen4-35B-A3B on one RTX 3090 with llama.cpp

Measurements of how fast Qwen4-35B-A3B generates text on a single 24 GB
RTX 3090 under llama.cpp, and of the settings that change it: MTP speculative
decoding and its draft depth, other kinds of speculative decoding, the K/V
cache type at long context, and where the model's 11.5 GB n-gram table is
read from. Every phase was written down and committed before it ran, in
[PREREGISTRATION.md](PREREGISTRATION.md); this page summarises the results.

**The card is overclocked.** A service on this host adds 100 MHz to the
graphics clock and 800 MT/s to the memory transfer rate at every boot. It
stays that way for this work. Every number here was measured in that state.
Compare them with each other, not with a card at stock clocks
([erratum](PREREGISTRATION.md#erratum-the-card-ran-with-clock-offsets-in-every-phase-2026-12-05)).

**Status, 2026-12-08:** phases L1 to L3, A, its replication A2, B, D, E and F
have run. Phase G, MTP at long context, is being prepared.

## What it found

- **MTP speculative decoding is faster at short draft depths.** On MT-Bench's
  first turns, decoding ran 1.31 times as fast as without speculation at depth
  1, 1.35 at depth 2, 1.25 at depth 3 and 1.14 at depth 4. A replication a day
  later agreed within 0.001. Later phases use depth 1, which the rule fixed
  before the run chose by a narrow margin; depth 2 was faster in each session
  that measured both. [A](#a-mtp-speculative-decoding-by-draft-depth)
- **Long draft depths, n-gram caches and a small separate draft model are
  slower.** MTP at depth 8 ran at 0.84 of the rate without speculation,
  `ngram-cache` at 0.73, and Qwen3.5-0.8B as a draft model at 0.51.
  [D](#d-qwen36s-speculation-conditions-run-on-qwen4)
- **Cutting MTP drafts short with `--spec-draft-p-min` does not help.** Every
  truncated setting was slower than depth 1 without truncation, by 6 to 32 %.
  The drafts change length from step to step. On many steps llama.cpp then
  rebuilds its compute graph and the CUDA backend stops replaying its recorded
  one; the extra time came to about 5 ms for each such step.
  [E](#e-truncating-mtp-drafts-with-p_min),
  [F](#f-cuda-graphs-and-truncated-mtp-drafts)
- **At long context, use an f16 K/V cache.** With 131,072 tokens in the cache,
  decoding kept 0.803 of its short-context rate with an f16 cache and 0.483
  with q8_0. [B](#b-decode-by-context-depth-and-kv-cache-type)
- **Copy the n-gram table into memory.** Read through the file mapping, prompt
  processing varied by up to 30 % from run to run. Copied into process memory
  (`--load-mode none`), decoding was fastest and varied by 0.4 %.
  [L2](#l2-where-the-n-gram-table-is-read-from)
- **A fifth to a third of runs crashed, and `-ub 128` nearly stops it.** The
  GPU hangs while it processes a prompt in batches of about 150 to 340 tokens;
  the driver logs an Xid 109 and the server exits. In a replay of prompts
  alone, 43 of 967 crashed at the default batch size and 3 of 6,129 with `-ub
  128`. [Crashes](#the-crashes)

## Phases

| phase | question | answer here |
|---|---|---|
| [L1](#l1-baseline-no-speculation) | How fast is plain decoding, and what moves it? | 109.67 tok/s on average, but six identical runs differed by 8 % in decoding and 66 % in prompt processing. |
| [L2](#l2-where-the-n-gram-table-is-read-from) | Does it matter how the n-gram table is read? | Yes. Copied into memory: 134.13 tok/s and steady. Mapped: 113 to 118 tok/s and unsteady in prompt processing. |
| [L3](#l3-can-other-work-share-the-host) | Can other work run on spare CPU cores during a measurement? | Not shown to be harmless, so later phases run nothing else. |
| [A](#a-mtp-speculative-decoding-by-draft-depth) | How much faster is MTP, and at which draft depth? | 1.14 to 1.35 times at depths 1 to 4; depth 1 chosen. |
| [B](#b-decode-by-context-depth-and-kv-cache-type) | How much does decoding slow with a long context, by K/V type? | At 131,072 tokens: 0.803 of the short-context rate with f16, 0.483 with q8_0. |
| [D](#d-qwen36s-speculation-conditions-run-on-qwen4) | Does speculation lose on Qwen4 where it lost on Qwen3.6? | Yes, in every case that could be judged. |
| [E](#e-truncating-mtp-drafts-with-p_min) | Does truncating MTP drafts beat depth 1? | No: 6 to 32 % slower. |
| [F](#f-cuda-graphs-and-truncated-mtp-drafts) | Where does a truncated draft lose its time? | No registered verdict (crashes); described, mostly in rebuilt graphs. |

<a id="phase-l1"></a><a id="l1-results"></a>

### L1: baseline, no speculation

`llama-bench`, prompt processing of 512 tokens (pp512) and generation of 128
(tg128), across K/V cache type and context depth, two ways of reading the
n-gram table, power limits from 420 to 220 W, and 1 to 12 CPU threads; 46
runs, all completed ([`bench/run_l1.sh`](bench/run_l1.sh)).

At the default settings tg128 averaged 109.67 tok/s and pp512 1,618.88. Six
runs with identical arguments disagreed: the fastest was 8.2 % above the
slowest in tg128 and 66.0 % in pp512. The likely cause is the page cache: the
two model files (29.84 GiB) were larger than the free memory (23.59 GiB), so
parts of the mapped n-gram table could be evicted while it ran; L2 tested this. CPU threads changed pp512 (648
tok/s with one, 1,914 with eight) and not tg128. At 220 W, tg128 kept 0.853 of
its 420 W rate, from two pairs of runs (interval 0.17 to 1.54), too few to
say more.
[Verdicts and caveats](PREREGISTRATION.md#l1-results-2026-12-05),
[report](analysis/l1_report_l1_20261205_004021.md),
[raw data](results/l1_20261205_004021/index.tsv).

<a id="l2-results"></a>

### L2: where the n-gram table is read from

Three ways of reading the table, six runs each in balanced order, with
llama-bench on eight vCPUs.

<a href="analysis/plot_l2_placement.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l2_placement_dark.png">
  <img alt="Dot plot of tg128 and pp512 for three ways of reading the n-gram table: copied into memory is fastest and steadiest. Numbers below." src="analysis/plot_l2_placement.png">
</picture>
</a>

<details><summary>Numbers in the figure (tok/s)</summary>

| how the table is read | tg128 mean | tg128 range | pp512 mean | pp512 range |
|---|---|---|---|---|
| Copied into process memory (`--load-mode none`) | 134.13 | 133.82 to 134.42 | 4,774.75 | 4,678.74 to 4,820.59 |
| Mapped, rows read on demand (`--lazy-mode on`, the default here) | 118.19 | 115.97 to 119.82 | 2,025.73 | 1,693.10 to 2,142.05 |
| Mapped, prefetched at load (`--lazy-mode off`) | 113.49 | 109.66 to 114.91 | 1,733.60 | 1,458.17 to 1,891.00 |

</details>

Copied into memory, the six tg128 runs were within 0.4 % of each other. In
pp512 the two mapped ways varied by 26.5 % (on demand) and 29.7 % (prefetched),
the copy by 3.0 %. The copy used about 12 GiB of resident memory. The runs
used random tokens, and other work ran on the host during part of the phase;
the report shows the result holds without the affected runs.
[Verdicts and caveats](PREREGISTRATION.md#l2-results-2026-12-05),
[report](analysis/l2_report_l2_20261205_012903.md).

<a id="l3-results"></a>

### L3: can other work share the host

Ten rounds of eight conditions: idle, CPU, memory-bandwidth or test-suite load
on three spare vCPUs, load on the benchmark's own vCPUs, and the 1 s GPU
sampler stopped.

<a href="analysis/plot_l3_interference.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l3_interference_dark.png">
  <img alt="Interval plot of change against idle for seven loads: tg128 within 1 % except on the benchmark's own vCPUs; pp512 often not within 2 %. Numbers below." src="analysis/plot_l3_interference.png">
</picture>
</a>

<details><summary>Numbers in the figure (change against idle, %)</summary>

| condition | tg128 | 90 % interval | within 1 %? | pp512 | 90 % interval | within 2 %? |
|---|---|---|---|---|---|---|
| N2, idle, second reference | 0.0 | −0.2 to +0.1 | yes | +0.1 | −0.2 to +0.4 | yes |
| C, 3 CPU workers, vCPUs 8–10 | 0.0 | −0.2 to +0.2 | yes | −0.2 | −0.5 to +0.2 | yes |
| M, memory bandwidth, vCPUs 8–10 | −0.7 | −0.8 to −0.5 | yes | −3.0 | −4.6 to −1.4 | not shown |
| R, this repository's tests, vCPUs 8–10 | −0.1 | −0.2 to 0.0 | yes | −1.5 | −2.9 to −0.2 | not shown |
| T0, GPU sampler stopped | −0.2 | −0.2 to −0.1 | yes | −1.3 | −2.4 to −0.2 | not shown |
| W, 20 % of vCPU 7 | 0.0 | −0.1 to +0.1 | yes | −4.4 | −6.0 to −2.6 | below |
| P, 8 CPU workers, vCPUs 0–7 | −8.9 | −9.3 to −8.6 | below | −11.7 | −13.8 to −9.5 | below |

</details>

tg128 stayed within 1 % of idle in every condition except load on the
benchmark's own vCPUs (−8.9 %). pp512 was not shown to stay within 2 % under
memory-bandwidth load, the test suite or a stopped sampler, mostly because of
single slow repetitions whose cause was not found. So later phases run nothing
else during a measurement and keep the sampler. Activity on the host during
the run, including the session that launched it, is listed in the caveats.
[Verdicts and caveats](PREREGISTRATION.md#l3-results-2026-12-05),
[report](analysis/l3_report_l3_20261205_025955.md).

<details><summary>The slow pp512 repetitions, in run order</summary>

<a href="analysis/plot_l3_repetitions.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l3_repetitions_dark.png">
  <img alt="Every L3 pp512 repetition in run order, by condition group: slow ones appear only under the memory, test, sampler-off and own-vCPU loads." src="analysis/plot_l3_repetitions.png">
</picture>
</a>

| conditions | repetitions | below 4,372.7 tok/s | runs with one or more below | lowest |
|---|---|---|---|---|
| N, N2, C | 150 | 0 | 0 of 30 | 4,616 |
| M, R, T0 | 150 | 13 | 10 of 30 | 3,726 |
| W, P | 100 | 43 | 17 of 20 | 3,680 |

</details>

<a id="phase-a-results"></a>

### A: MTP speculative decoding by draft depth

The Qwen4 GGUF carries an MTP head that drafts tokens for the model to check.
Phase A ran llama-server on MT-Bench's first turns (40 prompts, responses up to
512 tokens, thinking on) at draft depths 1 to 4 and without speculation.

<a href="analysis/plot_a_depth.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_a_depth_dark.png">
  <img alt="Two panels by draft depth 1 to 4: speed-up against no speculation, all above prediction; acceptance, falling from 0.80 to 0.32. Numbers below." src="analysis/plot_a_depth.png">
</picture>
</a>

<details><summary>Numbers in the figure</summary>

| depth | ratio to no speculation | 98.75 % interval | predicted range | acceptance | assumed acceptance |
|---|---|---|---|---|---|
| 1 (chosen) | 1.3058 | 1.2780 to 1.3341 | 0.97 to 1.25 | 0.798 | 0.84 to 0.94 |
| 2 | 1.3536 | 1.2998 to 1.4096 | 0.96 to 1.33 | 0.581 | 0.63 to 0.73 |
| 3 | 1.2520 | 1.1918 to 1.3152 | 0.84 to 1.23 | 0.427 | 0.45 to 0.55 |
| 4 | 1.1366 | 1.0770 to 1.1994 | 0.71 to 1.11 | 0.319 | 0.33 to 0.43 |

</details>

Without speculation, requests decoded at 125.3 to 129.3 tok/s (mean 127.3).
Every depth was faster than no speculation, and faster than predicted, while
acceptance was lower than assumed. The gain was largest on math and extraction
prompts and smallest on humanities, roleplay and writing. Counting only the
prompts whose responses always reached 512 tokens, it was lower: 1.273 at
depth 1 and 1.294 at depth 2. The other prompts were admitted by a revision
made after the pilot. Counting prompt processing, the time per generated token
fell to 0.781 of no speculation's at depth 1 and 0.753 at depth 2. Speculation
changed the generated text, so each rate is over its own response.

The rule fixed before the run takes the smallest depth not shown more than
2 % slower than the fastest. It chose depth 1, by a narrow margin: depth 1 ran
at 0.965 of depth 2, and its one-sided upper bound, 0.983, was just above the
0.98 the rule needs. A2 repeated the phase a day later on the same build and
gave ratios within 0.001 of these and the same choice. Phase E measured depth 2
at 1.0355 times depth 1. Later phases use depth 1.
[Verdicts and caveats](PREREGISTRATION.md#phase-a-results-2026-12-05),
[A2](PREREGISTRATION.md#phase-a2-results-2026-12-06),
[report](analysis/a_report_a_20261205_144004.md).

<a id="phase-b-results"></a>

### B: decode by context depth and K/V cache type

llama-bench's tg128 and pp512 with 16,384 to 131,072 tokens already in the
cache, the K/V cache in q8_0 or f16, six rounds in random order.

<a href="analysis/plot_b_depth.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_b_depth_dark.png">
  <img alt="Share of the depth-0 rate kept as the cache fills to 131,072 tokens: decoding keeps 0.80 with f16 and 0.48 with q8_0. Numbers below." src="analysis/plot_b_depth.png">
</picture>
</a>

<details><summary>Numbers in the figure</summary>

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

At 131,072 tokens f16 decoded at 108.7 tok/s and q8_0 at 64.8. f16 was not
slower at any depth, so later phases without speculation use it once requests
reach 16,384 tokens. Part of the gap at 65,536 and 131,072 tokens is clock:
q8_0 ran into the power limit there, 2 and 5 % below its depth-0 clock, and
f16 did not. The result is for this build; an open llama.cpp pull request,
[#33682](https://github.com/ggml-org/llama.cpp/pull/33682), gives q8_0 the
kernel f16 already uses. Three of 63 runs crashed; repeated, they ran cleanly.
[Verdicts and caveats](PREREGISTRATION.md#phase-b-results-2026-12-05),
[report](analysis/b_report_b_20261205_191636.md).

<a id="phase-d-results"></a>

### D: qwen3.6's speculation conditions, run on Qwen4

The [qwen3.6 repository](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090)
found several kinds of speculation slower than none on Qwen3.6-35B-A3B. Phase D
ran the same kinds on Qwen4, on Phase A's prompts and server, each against no
speculation in the same blocks. The host, build, quantisation, prompts and
measure differ from qwen3.6's, so only the direction is compared.

| setting | qwen3.6 | here, decode rate against no speculation |
|---|---|--:|
| `ngram-cache` | slower | 0.732 |
| `ngram-mod` | slower | 0.995 |
| Qwen3.5-0.8B as a draft model (no small Qwen4 exists) | slower | 0.512 |
| MTP depth 8 | slower once | 0.839 |
| MTP depth 7 | not among its conditions | 0.876, inside the 0.82 to 0.91 predicted from Phase A |
| `ngram-map-k4v` | not slower | within 2 % of none |
| MTP depth 4, thinking off | slower, but not after matching response length | 1.14 |
| MTP depth 2, one and four requests in flight, prompt processing included | slower at eight only | 1.30 and 1.14 |

At eight requests in flight both MTP settings crashed in three blocks each, so
the rule reports them as crashing and gives no ratio.
[Verdicts and caveats](PREREGISTRATION.md#phase-d-results-2026-12-07),
[D1](analysis/d_report_d1_20261206_191559.md),
[D2](analysis/d_report_d2_20261206_230950.md),
[D3](analysis/d_report_d3_20261207_020901.md).

### E: truncating MTP drafts with p_min

`--spec-draft-p-min P` ends an MTP draft at the first position where the head's
best guess has probability below P. Phase E ran depths 2, 4 and 8 with P at 0.3
and 0.75, against depths 1 and 2 without truncation, in ten blocks.

No truncated setting was faster than depth 1. At P 0.3 they ran at 0.94, 0.78
and 0.68 of its rate at depths 2, 4 and 8; at 0.75, at 0.77 to 0.79. At depth
2, truncation ran at 0.91 of no truncation at 0.3 and 0.76 at 0.75. The time
was not lost in drafting. Depth 2 at 0.75 gave the model fewer tokens to check
per step than depth 1 (1.86 against 2), yet took 2.4 ms longer per step
outside drafting. A model written before the run had predicted depth 2 at 0.3
to be faster than depth 1. Phase F looked for where the time goes. [Verdicts
and caveats](PREREGISTRATION.md#phase-e-results-2026-12-07),
[report](analysis/d_report_e1_20261207_065552.md).

### F: CUDA graphs and truncated MTP drafts

llama.cpp builds a compute graph for each step and reuses the last one when
the step has the same shape. With CUDA graphs on, the backend records a
graph's kernel launches once and replays them. When the graph changes, it
launches the kernels one at a time until the shape has held for a step, then
records again. A truncated draft changes how many tokens the model checks from
step to step. Phase F ran no speculation, depth 1, depth 2 and depth 2 at P
0.3, each with CUDA graphs on and off, and the two depth-2 settings also with
graph reuse off, in ten blocks. A short pilot first confirmed that the
truncated setting dropped its recorded graph about 0.29 times per step and the
others under 0.04 times.

The phase gives no registered verdict. 48 of 134 runs crashed, none of them
without speculation. Under the crash rule fixed before the run, that left
seven of the eight speculative settings counted as crashing.

What was measured, over the blocks that completed: the truncated setting
rebuilt the model's graph on 0.295 of its steps, untruncated depth 2 on 0.020.
Its extra time came to 4.95 ms for each step on which it rebuilt the graph.
With CUDA graphs off that fell to 1.46 ms; with graph reuse off, untruncated
depth 2 took 1.91 ms more per step. The rest of the 4.95 ms, about 3 ms, is
what the analysis assigns to launching the kernels one at a time and recording
the graph again; it was not measured directly. With CUDA graphs off, no
speculation, depth 1 and depth 2 ran at 0.81 to 0.85 of their rate. [Verdicts
and caveats](PREREGISTRATION.md#phase-f-results-2026-12-07),
[report](analysis/d_report_f1_20261207_163236.md).

## The crashes

In Phases A, A2, D and E, 18 to 26 % of runs ended when the GPU hung and the
driver logged an Xid 109 (context-switch timeout); in Phase F, 36 %. A restart
of llama-server always recovered. Phase B also had two faults of another kind
(Xid 13 with 31 or 43), which the replay below never produced. A separate replay, sending only prompts and
no generation, reproduced it in minutes
([findings](docs/xid_findings.md)):

- At the default batch size (`-ub 512`), 43 of 967 replayed prompts crashed,
  all of them processed in batches of 150 to 340 tokens; none of the 229
  processed in batches of 350 to 420 did.
- With `-ub 128`, 3 of 6,129 prompts crashed.
- With `CUDA_LAUNCH_BLOCKING=1`, every crash was reported in llama.cpp's
  quantized matrix-multiply kernel (`launch_mul_mat_q`).

Whether the clock offsets are needed for it is not known yet; a run with them
removed is planned. The registered phases above all ran at the default batch
size.

## What these results do not cover

- One card, overclocked as described above, on one host.
- One llama.cpp build (`a274a3948`) and one quantisation (UD-IQ4_XS).
- MT-Bench's 40 first turns: short English prompts, responses up to 512 tokens,
  thinking on, greedy decoding.
- Mostly one request at a time; Phase D measured four and eight in flight.
- Long context only in Phase B, with llama-bench's random tokens rather than
  real text.

## How the measurements are made

Each phase is written into [PREREGISTRATION.md](PREREGISTRATION.md) and
committed before it runs: the conditions, their order, the analysis, and a
numeric prediction for each question. The commit history shows what was fixed
before the data existed. A result a phase did not predict is reported as an
observation. Conditions run in rounds whose order alternates, cycles or is
drawn at random, so that drift over a session (temperature, page cache,
clocks) falls on every condition alike. A condition that crashes or runs out
of memory is reported as that.

## Host, build and weights

| | |
|---|---|
| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W (the card's default); +100 MHz graphics and +800 MT/s memory offsets in every phase |
| Host | KVM guest, 12 vCPUs of an i9-13900, 31 GiB RAM, Debian 13 |
| llama.cpp | [`a274a3948`](https://github.com/ggml-org/llama.cpp/commit/a274a3948fa5c917d54a3f28fe8af74bca513688), CUDA 13.3, sm_86, built by [`build_llamacpp.sh`](build_llamacpp.sh) |
| Weights | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at revision `85a51187`, UD-IQ4_XS, checked by [`fetch_quant.sh`](fetch_quant.sh) |

UD-IQ4_XS is two files. The first, 20.5 GB, goes on the card. The second,
11.5 GB, is the per-layer n-gram table (`per_layer_token_embd`), which
llama.cpp keeps in host memory and reads on the CPU.

## Other measurements

- `llama-bench` tg128 133.82 ± 0.07 tok/s on one RTX 3090 at llama.cpp b12973,
  CUDA 12.6 ([cpuchip/qwen4-3090](https://github.com/cpuchip/qwen4-3090)), with
  Q4_K_M, the table read lazily through the mapping, an f16 cache and another
  build and host, so not comparable with the numbers here.
- [qwen3.6-speculative-decoding-rtx3090](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090)
  and [qwen3.8-speculative-decoding-rtx3090](https://github.com/thc1006/qwen3.8-speculative-decoding-rtx3090),
  earlier work on Qwen3.6-35B-A3B and Qwen3.8-27B. Each used its own build,
  model and clock state, so their absolute rates are not comparable with these.

## Licence

Code: MIT ([LICENSE](LICENSE)). Measurement data: CC0 1.0
([DATA_LICENSE](DATA_LICENSE)). MT-Bench's question file in `bench/prompts/`:
Apache-2.0, from FastChat ([source note](bench/prompts/MT_BENCH_SOURCE.txt)).
