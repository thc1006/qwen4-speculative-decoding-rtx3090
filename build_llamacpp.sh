#!/usr/bin/env bash
# Build llama.cpp at a pinned commit for the RTX 3090 (sm_86).
set -euo pipefail
PIN=a274a3948fa5c917d54a3f28fe8af74bca513688
cd "$(dirname "$0")"
[ -d llama.cpp/.git ] || git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp fetch -q origin "$PIN"
git -C llama.cpp checkout -q --detach "$PIN"
test "$(git -C llama.cpp rev-parse HEAD)" = "$PIN"
CUDACXX=/usr/local/cuda-13.3/bin/nvcc cmake -B llama.cpp/build -S llama.cpp -GNinja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=OFF
cmake --build llama.cpp/build -j 12 --target llama-server llama-bench llama-cli llama-perplexity
llama.cpp/build/bin/llama-server --version
