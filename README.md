# Qwen4-35B-A3B on one RTX 3090 with llama.cpp

How fast Qwen4-35B-A3B decodes on a single 24 GB RTX 3090 under llama.cpp, and
what changes that speed: MTP speculative decoding, the K/V cache type at long
context, where the 11.5 GB n-gram ("engram") table lives, the power limit, and
CPU threads.

**Status, 2026-12-05:** phase L1 is running. No results are published yet.
This page will carry them once the phase has finished and its analysis has been
checked.

## How the measurements are made

Every phase is written into [PREREGISTRATION.md](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/PREREGISTRATION.md)
and committed before it runs: the conditions, their order, the analysis, and a
numeric prediction for each question. The commit history is the record of what
was fixed before the data existed. Results that a phase did not predict are
reported as observations, not as findings.

Within a phase, conditions run in rounds whose order alternates, so that drift
over a session (temperature, page cache, clocks) falls on every condition. A
condition that crashes or runs out of memory is reported as that outcome.

## Host, build and weights

| | |
|---|---|
| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W (the card's default) |
| Host | KVM guest, 12 vCPUs of an i9-13900, 31 GiB RAM, Debian 13 |
| llama.cpp | [`a274a3948`](https://github.com/ggml-org/llama.cpp/commit/a274a3948fa5c917d54a3f28fe8af74bca513688), CUDA 13.3, sm_86, built by [`build_llamacpp.sh`](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/build_llamacpp.sh) |
| Weights | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at revision `85a51187`, UD-IQ4_XS, sha256-checked by [`fetch_quant.sh`](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/fetch_quant.sh) |

UD-IQ4_XS is two files. The first, 20.5 GB, goes on the card. The second,
11.5 GB, is the per-layer n-gram table (`per_layer_token_embd`), which does not
fit beside it and stays in host memory (`-ot per_layer_token_embd=CPU`).

## Phase L1

`llama-bench`, no speculative decoding, pp512 and tg128, five repetitions per
invocation. Driver: [`bench/run_l1.sh`](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/main/bench/run_l1.sh).

- K/V type (q8_0, f16) crossed with context depth (0 to 131,072 tokens)
- the n-gram table resident in RAM, or read from the file on demand (`--lazy-mode`)
- power limit 420, 350, 280 and 220 W
- CPU threads 12, 8, 4, 2 and 1

## Figures from elsewhere this work starts from

- `llama-bench` tg128 133.82 ± 0.07 tok/s on one RTX 3090 at llama.cpp b12973,
  CUDA 12.6 ([cpuchip/qwen4-3090](https://github.com/cpuchip/qwen4-3090)).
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
