# Host, build and weights

| part | detail |
|---|---|
| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W (the card's default), which L1's power block and Phase K lowered to as little as 220 W; +100 MHz graphics and +800 MT/s memory offsets in every phase on the first host but G, H, M, I, J, K, N, P, Q, R, S and V, which ran at stock clocks |
| Host | KVM guest, 12 vCPUs of an i9-13900, 31 GiB RAM, Debian 13 |
| llama.cpp | [`a274a3948`](https://github.com/ggml-org/llama.cpp/commit/a274a3948fa5c917d54a3f28fe8af74bca513688), CUDA 13.3, sm_86, built by [`build_llamacpp.sh`](../build_llamacpp.sh); from Phase H also a274a3948 with #33778's merge commit `0a069810e` cherry-picked, whose `--version` prints commit `5ad48a079` ([record](builds/a274a3948-pr33778.PROVENANCE.txt)); in Phases N, P, Q, R, S and V upstream [`4897f0762`](https://github.com/ggml-org/llama.cpp/commit/4897f076248f6198d9d1f0679f5c2219156f9aa8), built with the steps its [record](builds/4897f0762-upstream.PROVENANCE.txt) lists, with CUDA 13.3 for sm_86 as the record's nvcc and configuration lines give them |
| Weights | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at revision `85a51187`, UD-IQ4_XS, checked by [`fetch_quant.sh`](../fetch_quant.sh); from Phase M also the first file as at revision `9bf17588`, whose MTP layer is Qwen's of 2026-12-07; it is built from the old file and that layer and checked against the sha256 Hugging Face records ([record](weights/UD-IQ4_XS-mtp1207.mtp_verify.json)); in Phase N also [`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) at revision `5bc3e238`, UD-IQ4_XS, one file with its MTP layer ([record](weights/n_files.json)); for D1's draft-model setting also [`ggml-org/Qwen3.5-0.8B-GGUF`](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF) at revision `1c0b5292`, `Qwen3.5-0.8B-Q8_0.gguf` ([record](../bench/fetch_drafter.sh)) |
| Kernel | Linux 6.12.111+deb13-amd64 in every llama-server phase's `env.txt` on the first host but Phase V's, which ran on 6.12.122+deb13-amd64 |
| Compiler | GNU 14.2.0 (`llama-server --version`) |
| CPU pinning | llama-server on vCPUs 0 to 7 with 8 threads, the client on 8 to 10, the 1 s sampler on 11 |
| Not recorded | how the guest's 12 vCPUs map to the i9-13900's performance and efficiency cores, and how the card is passed to the guest |
| Second host, Phase T only | bare metal, Intel i9-13900K, 31 GiB RAM, Ubuntu 24.04.5, Linux 7.0.0-44-generic, one RTX 3090 at its 350 W limit with both clock offsets 0, driver 580.196.07; llama-server at 4897f0762 built there with GNU 13.3.0 and CUDA 13.3.1 ([record](builds/4897f0762-second-host.PROVENANCE.txt)), the server on CPUs 0, 2, 4, 6, 8, 10, 12, 14, the client on 16 to 18, the sampler on 19 |

UD-IQ4_XS is two files. The first, 20.5 GB, goes on the card. The second,
11.5 GB, is the per-layer n-gram table (`per_layer_token_embd`), which
llama.cpp reads on the CPU, from the file mapping or from process memory.
