<a id="phase-g-results"></a>

# G: MTP at long context

Phase G ran MTP at depths 1 and 2 and no speculation on prompts of about
1,024, 16,384, 65,536 and 113,664 tokens, in six blocks. The prompts came
from eight documents, four novels and four sets of llama.cpp source files.
Each was cut to the four lengths, always ending with the same passage and a
question about it. Requests were sent one at a time, with thinking on and
responses of up to 512 tokens. The registered longest prompt was 130,048
tokens, but with MTP the card had too little memory to spare at that
length and at 121,856, so the phase ran at 113,664. It was the first phase
run at stock clocks.

| prompt tokens | no speculation, rate kept against 1,024 | depth 1 against no speculation | depth 2 against no speculation |
|---|---|---|---|
| 1,024 | 1 | 1.3236 | 1.4096 |
| 16,384 | 0.9588 | 1.3248 | 1.4033 |
| 65,536 | 0.8919 | 1.3181 | 1.3884 |
| 113,664 | 0.8446 | 1.3107 | 1.3641 |

All 576 requests counted, and none crashed. The registered test asked whether
MTP's gain changes from 1,024 tokens to 65,536 and 113,664. No change was
shown at either depth: the gain at 65,536 or 113,664 tokens over the gain at
1,024 was 0.9677 to 0.9959, and each of the four 98.75 % intervals, which
together span 0.9273 to 1.0434, contained 1. A reading of llama.cpp's source
had predicted that the gain would shrink and that an MTP step would cost more,
in plain-token times, at long context. The step's cost was not shown to rise
either. Without speculation, decoding at 113,664 tokens kept 0.8446 of its
rate at 1,024; Phase B, on random tokens and with the offsets, kept 0.8735 of
its empty-cache rate at 65,536 and 0.8032 at 131,072, or 0.822 interpolated to
this length.

Depth 2's estimate was above depth 1's at every length, 1.0650 times at 1,024
and 1.0408 at 113,664. By the rule fixed before the run, depth 1 stayed for
requests of 65,536 tokens or more. Its lower bounds there, 1.2886 and 1.2687,
were above the 1.01 the rule needs, and the rule moves to depth 2 only if
depth 1 is shown more than 2 % slower than it at both lengths. That happened
at 65,536 only. At 65,536 tokens and above, neither depth 1 nor no speculation
crashed, 0 of 96 requests each. Phase J, with Qwen's MTP layer of 2026-12-07,
moved these requests to depth 2
([J](j.md#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)).

MTP processed a prompt 1.091 to 1.098 times as long as no speculation from
16,384 tokens on. Counting that time, a request's wall time per generated
token was longer with MTP at 65,536 and 113,664 tokens. The book responses
stopped at 45 to 385 tokens, so the code responses, all 512 tokens long, show
it most plainly: at 113,664, 76.31 ms at depth 1 and 75.89 at depth 2, against
72.39 without speculation. Averaged over all requests the figures were 110.45,
113.06 and 105.87 ms; there the book responses, short and of different lengths
in each arm, weigh most, so that average does not order the two depths.

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](../../PREREGISTRATION.md#phase-g-results-2026-12-08),
[report](../../analysis/g_report_g1_20261208_110258.md),
[described](../../analysis/g_more_g1_20261208_110258.md),
[raw data](../../results/g1_20261208_110258).
