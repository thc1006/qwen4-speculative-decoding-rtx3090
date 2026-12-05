# Qwen4-35B-A3B on one RTX 3090 with llama.cpp

How fast Qwen4-35B-A3B decodes on a single 24 GB RTX 3090 under llama.cpp, and
what changes that speed: MTP speculative decoding, the K/V cache type at long
context, where the 11.5 GB n-gram ("engram") table lives, the power limit, and
CPU threads.

The quantisation used here, UD-IQ4_XS, is two files. The first, 20.5 GB, goes
on the card. The second, 11.5 GB, is the per-layer n-gram table
(`per_layer_token_embd`). llama.cpp keeps it in host memory, as it does every
input-layer tensor, and gathers its rows on the CPU. The runs pass `-ot
per_layer_token_embd=CPU`, which restates that.

**Status, 2026-12-05:** phases L1 to L3 have run. Their results and limits
are below. Speculative decoding has not been measured yet.

## Results so far

| phase | question | on this host |
|---|---|---|
| [L1](#l1-baseline-no-speculation) | How fast is plain decoding, and what moves it? | tg128 averaged 109.67 tok/s over six identical invocations with the table prefetched at load (`--lazy-mode off`, not llama.cpp's default); the fastest was 8.2 % above the slowest in tg128 and 66.0 % in pp512. CPU threads moved pp512 (648 tok/s at one, 1,914 at eight), not tg128. |
| [L2](#l2-where-the-n-gram-table-is-read-from) | Does it matter how the 11.5 GB n-gram table is read? | Copied into process memory: means of tg128 134.13 tok/s and pp512 4,774.75, with tg128 within 0.4 % across six runs. Through the file mapping: prefetched at load, means of 113.49 and 1,733.60, with pp512 varying by 29.7 % from run to run; rows read on demand, llama.cpp's default here, 118.19 and 2,025.73, varying by 26.5 %. |
| [L3](#l3-can-other-work-share-the-host) | Can other work run on vCPUs 8-10 while the benchmark runs on 0-7? | tg128 stayed within 1 % under every load there. pp512 stayed within 2 % under CPU load, but was not shown to under memory-bandwidth load or a loop of this repository's tests. Later phases run no other work during measurements and keep the 1 s GPU sampler. |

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l2_placement_dark.png">
  <img alt="Two dot plots, tg128 above pp512, six llama-bench invocations per way of reading the n-gram table, with a bar at each mean. Copied into process memory: means 134.1 and 4,775 tok/s, the six points close together. Mapped with rows read on demand, llama.cpp's default here: 118.2 and 2,026. Mapped and prefetched at load: 113.5 and 1,734. Both mapped placements spread widely in pp512. Hollow markers are invocations 8 to 10, which span the timestamped other work; other work also ran earlier in the phase." src="analysis/plot_l2_placement.png">
</picture>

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l3_interference_dark.png">
  <img alt="Dot-and-whisker plot of the change against the idle reference, tg128 above pp512, mean over ten rounds with a 90 % interval and the registered bound shaded. tg128: every condition within 1 % except eight CPU workers on the benchmark's own vCPUs, 8.9 % slower; memory-bandwidth load 0.7 % slower. pp512: second idle reference 0.1 % faster, three CPU workers on vCPUs 8 to 10 0.2 % slower, memory bandwidth 3.0 % slower, this repository's tests 1.5 % slower, sampler stopped 1.3 % slower, 20 % of one benchmark vCPU 4.4 % slower, eight CPU workers 11.7 % slower. The last two intervals lie wholly outside the 2 % bound and the three before them reach beyond it." src="analysis/plot_l3_interference.png">
</picture>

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l3_repetitions_dark.png">
  <img alt="Scatter of every pp512 repetition of phase L3 in run order, with a dashed line at 4,373 tok/s, 0.9 of the median idle repetition, a cut chosen after the run. Idle and CPU-load invocations, N, N2 and C, never fall below it. Memory-bandwidth, test-loop and sampler-stopped invocations, M, R and T0, fall below it 13 times, at 3,726 to 4,137 tok/s, in 10 of their 30 invocations, six of them in the last two rounds. Invocations with load on the benchmark's own vCPUs, W and P, fall below it often throughout." src="analysis/plot_l3_repetitions.png">
</picture>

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
| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W (the card's default) |
| Host | KVM guest, 12 vCPUs of an i9-13900, 31 GiB RAM, Debian 13 |
| llama.cpp | [`a274a3948`](https://github.com/ggml-org/llama.cpp/commit/a274a3948fa5c917d54a3f28fe8af74bca513688), CUDA 13.3, sm_86, built by [`build_llamacpp.sh`](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/build_llamacpp.sh) |
| Weights | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at revision `85a51187`, UD-IQ4_XS, sha256-checked by [`fetch_quant.sh`](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/fetch_quant.sh) |

## Figures from elsewhere this work starts from

- `llama-bench` tg128 133.82 ± 0.07 tok/s on one RTX 3090 at llama.cpp b12973,
  CUDA 12.6 ([cpuchip/qwen4-3090](https://github.com/cpuchip/qwen4-3090)). Not
  comparable with the figures here: Q4_K_M rather than UD-IQ4_XS, the table
  read lazily through the mapping, llama-bench's default f16 cache, another
  build and host.
- On an RTX 5090 Laptop GPU at llama.cpp master, tg128 with a q8_0 cache fell
  from 145.65 tok/s at depth 0 to 70.25 at depth 131,072, and with an f16
  cache from 153.53 to 125.38 ([llama.cpp #33682](https://github.com/ggml-org/llama.cpp/pull/33682)).

## Earlier work

- [qwen3.6-speculative-decoding-rtx3090](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090):
  llama.cpp speculative decoding for Qwen3.6-35B-A3B, the same model class, on another RTX 3090.
- [qwen3.8-speculative-decoding-rtx3090](https://github.com/thc1006/qwen3.8-speculative-decoding-rtx3090):
  Qwen3.8-27B; its phases A and M ran on the card this repository uses.

Absolute rates are not comparable between those hosts and this one; each host
has its own build and its own baseline.

## Licence

Code: MIT ([LICENSE](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/LICENSE)).
Measurement data: CC0 1.0 ([DATA_LICENSE](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/DATA_LICENSE)).
