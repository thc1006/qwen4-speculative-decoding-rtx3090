<a id="phase-b-results"></a>

# B: decode by context depth and K/V cache type

Phase B ran llama-bench's tg128 and pp512 with 16,384 to 131,072 tokens
already in the cache and the K/V cache in q8_0 or f16, in six rounds of random
order.

The card was overclocked in this phase (+100 MHz graphics, +800 MT/s memory),
so do not compare its rates with those of Phases G and later.

<a href="../../analysis/plot_b_depth.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../analysis/plot_b_depth_dark.png">
  <img alt="Two line panels, rate kept as the cache fills to 131,072 tokens: tg128 keeps 0.80 with f16, 0.48 with q8_0; pp512 0.66 and 0.67. Numbers below." src="../../analysis/plot_b_depth.png">
</picture>
</a>

<details><summary>Numbers in the figure</summary>

| tokens in the cache | test | q8_0 kept | 95 % interval | f16 kept | 95 % interval |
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

At 131,072 tokens f16 decoded at 108.7 tok/s and q8_0 at 64.8. f16 was shown
more than 1 % faster from 16,384 tokens on, so later phases without
speculation use it once requests reach that length; phases with speculation
decide separately. At 131,072 tokens f16 peaked at 22,887 of the 24,123 MiB
CUDA reports, so a setting that adds anything on the card there may not fit.
At 65,536 and 131,072 tokens the gap includes a clock difference: during tg128
the power limit held q8_0's clock 2 and 5 % below its clock with an empty
cache, while f16's clock stayed at its empty-cache 2,040 MHz. The result is
for this build; a llama.cpp pull request merged on 2026-12-08, after this
build, [#33682](https://github.com/ggml-org/llama.cpp/pull/33682), gives q8_0
the kernel f16 already uses; its description puts q8_0 at "98% of f16 at 128k
on Ada/Ampere", a figure another user measured. 4897f0762, the build of Phases
N, P, Q, R, S, T and V, contains it; no phase here compared the two cache types on
that build, so the choice of f16 above rests on a274a3948 alone. Three of 63
runs crashed; repeated, they ran cleanly.
[Verdicts and caveats](../../PREREGISTRATION.md#phase-b-results-2026-12-05),
[report](../../analysis/b_report_b_20261205_191636.md).
