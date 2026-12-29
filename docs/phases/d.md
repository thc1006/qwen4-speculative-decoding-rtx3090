<a id="phase-d-results"></a>

# D: qwen3.6's speculation conditions, run on Qwen4

The [qwen3.6 repository](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090)
found several kinds of speculation slower than none on Qwen3.6-35B-A3B. Phase D
ran the same kinds on Qwen4, on Phase A's prompts and server, each against no
speculation in the same blocks. The host, build, quantisation, prompts and
measure differ from qwen3.6's, so only the direction is compared.

The card was overclocked in this phase (+100 MHz graphics, +800 MT/s memory),
so do not compare its rates with those of Phases G and later.

| setting | qwen3.6 | here, rate against no speculation |
|---|---|--:|
| `ngram-cache` | slower | 0.732 |
| `ngram-mod` | slower | 0.995 |
| Qwen3.5-0.8B as a draft model | slower | 0.512 |
| MTP depth 8 | slower once | 0.839 |
| MTP depth 7 | not run | 0.876 |
| `ngram-map-k4v` | not shown slower | 0.999 |
| MTP depth 4, thinking off | slower only before matching response length | 1.140 |
| MTP depth 2, one and four requests in flight | slower at eight only | 1.304, 1.139 |

The rates are decode rates, except in the last row, which is the server's
total rate while kept full, prompt processing included. The four settings that
were slower on Qwen3.6, `ngram-cache`, `ngram-mod`, MTP at depth 8 and the
draft model, were each shown slower here too. No small Qwen4 exists, so the draft
model is Qwen3.5-0.8B. `ngram-mod` drafted 1,757 tokens over 118,181 steps and
`ngram-map-k4v` 1,704 over 134,455: MT-Bench's first turns gave these settings
few matches, so this says nothing about code editing or other repetitive text.
Depth 7's 0.876 lay inside the 0.82 to 0.91 predicted from Phase A. At eight
requests in flight, MTP at depths 1 and 2 crashed in three blocks each, so
under the crash rule they have no ratio.
[Verdicts and caveats](../../PREREGISTRATION.md#phase-d-results-2026-12-07),
[D1](../../analysis/d_report_d1_20261206_191559.md),
[D2](../../analysis/d_report_d2_20261206_230950.md),
[D3](../../analysis/d_report_d3_20261207_020901.md).
