# Other measurements

- `llama-bench` tg128 133.82 ± 0.07 tok/s on one RTX 3090 at llama.cpp b12973,
  CUDA 12.6 ([cpuchip/qwen4-3090](https://github.com/cpuchip/qwen4-3090)), with
  Q4_K_M, the table read lazily through the mapping, an f16 cache and another
  build and host, so not comparable with the numbers here.
- MTP on Qwen4-35B-A3B elsewhere, each with other settings, files and builds.
  On one RTX 3090, [cpuchip/qwen4-3090](https://github.com/cpuchip/qwen4-3090)
  measured MTP with thinking on at temperature 1.0 at 1.30, 1.29 and 1.17
  times the rate without speculation at `--spec-draft-n-max` 1, 2 and 3, and
  at n-max 3 a lower total rate than without speculation from two streams in
  flight up. On one RTX 3090,
  [InsiderLLM](https://insiderllm.com/guides/qwen-4-35b-a3b-rtx-3090-3060/)
  (updated 2026-12-11) measured the MTP weights of 2026-12-07 at n-max 2 with
  UD-Q4_K_M at temperature 0, over three rounds of one short and one long
  prompt, at 0.98 and 1.12 times the rate without MTP. unsloth's [page for the
  model](https://unsloth.ai/docs/models/qwen4) (last updated 2026-12-08)
  recommends draft depth 2 and says depths 3 and 4 were slower than depth 2.
  In the model repository's discussion
  [#66](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/66),
  "Official Qwen4 MTP Update +15-20% faster" (opened 2026-12-07), a user
  reported 130 tok/s on an RTX 3090 with two draft tokens and no change from
  the new MTP layer; in
  [#82](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/82)
  (opened 2026-12-10) a user reported the old and the new MTP layer giving
  byte-identical output at temperature 0 on eight prompts, as the two heads
  did on Phase M's prompts with thinking on.
- [qwen3.6-speculative-decoding-rtx3090](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090)
  and [qwen3.8-speculative-decoding-rtx3090](https://github.com/thc1006/qwen3.8-speculative-decoding-rtx3090),
  earlier work on Qwen3.6-35B-A3B and Qwen3.8-27B. Each used its own build,
  model and clock state, so their absolute rates are not comparable with these.
