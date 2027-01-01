# Upstream llama.cpp

As `gh api` gave each issue and pull request on 2026-12-26, with dates in
UTC+8 ([record](upstream_status.json), which `analysis/disclosures.py
--upstream` writes). a274a3948 is the build of Phases L1 to H; the #33778
build, that commit with #33778 cherry-picked, the build of Phases H to K; and
4897f0762 the upstream build of Phases N, P, Q, R, S, T and V. Whether a build
holds a merged pull request is `git merge-base --is-ancestor` of its merge
commit, or GitHub's compare API for a merge commit the clone does not hold; an
issue is in no build. The preregistration's appendix of 2026-12-22 names the
reading of that day, which is in the record's git history.

| issue or pull request | what it reports or changes | state | in a274a3948 | in the #33778 build | in 4897f0762 |
|---|---|---|---|---|---|
| issue [#25618](https://github.com/ggml-org/llama.cpp/issues/25618) | greedy output with speculation differs from greedy output without it on quantised models | open | – | – | – |
| pull request [#32081](https://github.com/ggml-org/llama.cpp/pull/32081) | an opt-in batch-invariant mode | open, a draft | no | no | no |
| issue [#34210](https://github.com/ggml-org/llama.cpp/issues/34210) | MTP's output depends on whether the server has already answered a request | open | – | – | – |
| pull request [#34213](https://github.com/ggml-org/llama.cpp/pull/34213) | resets MTP's pending hidden row for a new sequence, for #34210 | open | no | no | no |
| pull request [#33702](https://github.com/ggml-org/llama.cpp/pull/33702) | MTP's input projection as one product; its description says that before the change prompt processing was 9 to 10 % slower with MTP than without, and that the change narrowed the gap | merged 2026-12-05 | no | no | yes |
| pull request [#33778](https://github.com/ggml-org/llama.cpp/pull/33778) | the MTP head normalises its input over the whole residual | merged 2026-12-05 | no | cherry-picked | yes |
| pull request [#33682](https://github.com/ggml-org/llama.cpp/pull/33682) | a q8_0 K/V cache takes the sparse flash-attention decode kernel an f16 cache already took | merged 2026-12-08 | no | no | yes |
| issue [#33673](https://github.com/ggml-org/llama.cpp/issues/33673) | an illegal memory access under CUDA with MTP at depth 2 or more | open | – | – | – |
| issue [#35474](https://github.com/ggml-org/llama.cpp/issues/35474) | with MTP, the request after one that generated no or very few tokens can abort the server | open | – | – | – |
| pull request [#33921](https://github.com/ggml-org/llama.cpp/pull/33921) | checks graph leafs when the graph allocator decides to reallocate, for #35474 | open | no | no | no |
| pull request [#33695](https://github.com/ggml-org/llama.cpp/pull/33695) | DFlash2 drafters for Qwen4-35B-A3B get the input they were trained on | merged 2026-12-16 | no | no | no |
| issue [#34920](https://github.com/ggml-org/llama.cpp/issues/34920) | Qwen4 collapses into a repeated character with four slots and a unified cache (`-kvu`) | open | – | – | – |
| issue [#34922](https://github.com/ggml-org/llama.cpp/issues/34922) | one slot's decode slows while another processes a long prompt | open | – | – | – |
| issue [#30368](https://github.com/ggml-org/llama.cpp/issues/30368) | MTP with a unified cache and more than one slot fails on Metal | closed 2026-12-20, not planned | – | – | – |
