#!/usr/bin/env bash
# Build the #33778 tree that Phases H, M, I, J and K ran, from public objects:
# llama.cpp a274a3948 with #33778's merge commit 0a069810e applied on top, as
# docs/builds/a274a3948-pr33778.PROVENANCE.txt records. The record's commit id,
# 5ad48a079, holds the cherry-pick's committer and time, which the record does
# not fully give, so this script checks the tree id, which identifies the
# content, and leaves the change uncommitted.
#
#   bash bench/build_pr33778.sh [DEST]          clone, apply, check, build in DEST
#   bash bench/build_pr33778.sh --check [DEST]  clone, apply and check the tree only
#
# DEST defaults to ./qwen4-builds/a274a3948-pr33778. SRC overrides the clone's
# source (default the public repository). The binaries' runpath is DEST's
# build/bin, which differs from the record's directory; the reports read the
# directory the run recorded, not this one.
set -euo pipefail
BASE=a274a3948fa5c917d54a3f28fe8af74bca513688
PICK=0a069810e605f3d5486bfea489164dba46647614
TREE=7e0431bce466f98658f06a81b64d7fea40fdebcf
SRC=${SRC:-https://github.com/ggml-org/llama.cpp.git}
CHECK_ONLY=0
if [ "${1:-}" = "--check" ]; then CHECK_ONLY=1; shift; fi
DEST=${1:-qwen4-builds/a274a3948-pr33778}
mkdir -p "$DEST"
[ -d "$DEST/llama.cpp/.git" ] || git clone -q --filter=blob:none --no-checkout "$SRC" "$DEST/llama.cpp"
cd "$DEST/llama.cpp"
git fetch -q origin "$BASE" "$PICK"
git checkout -q --detach "$BASE"
git reset -q --hard "$BASE"
# the change alone, applied to the index and the work tree without a commit
git cherry-pick -n "$PICK" >/dev/null
got=$(git write-tree)
if [ "$got" != "$TREE" ]; then
  echo "the tree is $got, not the record's $TREE" >&2
  exit 1
fi
echo "tree $TREE: the record's"
[ "$CHECK_ONLY" = 1 ] && exit 0
CUDACXX=${CUDACXX:-/usr/local/cuda-13.3/bin/nvcc} cmake -B build -S . -GNinja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=OFF
cmake --build build -j "$(nproc)" --target llama-server llama-bench llama-cli llama-perplexity
build/bin/llama-server --version
