# J: the old file at depth 1 against the new file at long context

Phase G kept MTP at depth 1 for requests of 65,536 tokens or more, and Phase M
kept these requests on the old file, because on short prompts the new MTP head
was shown slower than the old at depth 1, at 0.9868 of its rate. On short
prompts the old file at depth 1 had run at 0.9079 of the new file at depth 2,
the two compared directly (0.9081 as each file's ratio to its own baseline;
[erratum](../../PREREGISTRATION.md#erratum-to-phase-j-tokens-a-step-and-09081-2026-12-15)).
Phase J ran Phase G's eight documents at 65,536 and 113,664 tokens on the
#33778 build with Phase G's server and requests: no speculation, the old file
at depth 1 and the new file at depths 1, 2 and 3, one request at a time, with
thinking on and responses of up to 512 tokens, in six blocks, and the new file
at depth 2 a second time without streaming, as the known negative. Each
streamed response was read over its first k tokens, the fewest any streamed
arm generated for that prompt, so the streamed arms are compared over the same
number of tokens; the known negative compares whole responses. It ran at stock
clocks.

| setting | against no speculation, 65,536 (99.17 %) | against no speculation, 113,664 (99.17 %) | the old file at depth 1 against it, 65,536 (95 %) | the old file at depth 1 against it, 113,664 (95 %) | tokens a step, pooled, 65,536 and 113,664 |
|---|---|---|---|---|---|
| old file, depth 1 | 1.3131 | 1.3055 | not compared | not compared | 1.824, 1.824 |
| new file, depth 1 | 1.3151 | 1.2965 | not compared | not compared | 1.821, 1.808 |
| new file, depth 2 | 1.4546 | 1.4549 | 0.9027 (0.8736 to 0.9328) | 0.8973 (0.8654 to 0.9305) | 2.389, 2.380 |
| new file, depth 3 | 1.4778 | 1.4697 | 0.8885 (0.8520 to 0.9266) | 0.8883 (0.8524 to 0.9258) | 2.770, 2.797 |

All 576 requests counted, and none crashed. Streamed against not streamed, the
new file at depth 2 ran at 1.0000, its 90 % interval, 0.9983 to 1.0018, within
0.99 to 1.01, and the two gave the same text in all 96 request pairs, so the
known negative held. The old file at depth 1 and the new file at depths 2 and
3 were each faster than no speculation at both lengths, their 99.17 %
intervals above 1.01; the new file at depth 1 against no speculation and the
tokens a step are described, not judged.

For one request at a time whose requests reach 65,536 tokens or more, thinking
on, the setting moves from the old file at depth 1 to the new file at depth 2:
the old file at depth 1 was shown more than 2 % slower than it at both levels.
Every setting with thinking on and one request at a time runs on the new file;
the old file stays on disk for thinking off and requests in flight, which keep
the old file at depth 1 as Phase M decided. Phase R later moved thinking off,
and two and four requests in flight, to the new file at depth 2
([report](../../analysis/r_report_r1_20261227_091754.md)). The old file at depth 1's
one-sided upper bounds against depth 2 were 0.9328 and 0.9305 at 65,536 and
113,664 tokens, and against depth 3 0.9266 and 0.9258, each below 0.98. Depths
2 and 3 both passed; the choice between them, Phase A's form on point
estimates, was not tested. Taking each candidate at its smaller gain over the
old file at depth 1, depth 3's was the higher and depth 2's within 2 % of it,
so the form gave depth 2.

P crashes per attempt: 0 of 96 for the new file at depth 2, 0 of 96 without
speculation. The setting was measured at stock clocks, at 65,536 tokens and at
the top level the run was held to, 113,664, with responses of up to 512
tokens; it rests on the decode rate alone, and Phase G found MTP, counting the
prompt's time, took longer per generated token than no speculation at 65,536
and 113,664 tokens.

Question 2, beside the decision, changes nothing: the new file at depth 1
against the old at depth 1 was not shown either way at 65,536 and not shown
either way at 113,664. On Phase M's short prompts the new head at depth 1 had
been shown slower, at 0.9868; here it ran at 1.0015 and 0.9931 of the old
head's rate (97.50 %: 0.9811 to 1.0224 and 0.9782 to 1.0082). The depth-1
settings that remained after it, thinking off and requests in flight, stayed
on the old file at depth 1 until Phase R; this run did not measure them.

Described, not judged: the new file at depth 2 ran at 1.4546 and 1.4549 of no
speculation at 65,536 and 113,664 tokens, against 1.4338 on Phase M's short
prompts, and at depth 3 at 1.4778 and 1.4697. The old file at depth 1 ran at
1.3131 and 1.3055; against Phase G's run of it, on the stock build, it ran at
0.9969 and 0.9936 over whole responses, and the baseline at 0.9996 and 0.9985.
A prompt took 17.7 and 31.5 s on average without speculation and 19.3 and 34.5
to 34.6 s with MTP, and in decode windows the card drew 357 and 360 W without
speculation and 364 to 385 W with it.

Predictions 1, 2, 4 and 5 hit. Prediction 3 missed because six of its fourteen
figures lay outside their ranges, each on the side of the new file at depths 2
and 3, which ran faster against no speculation, and the old file at depth 1
slower against them, than the five scenarios gave; the scenarios take the
change with the prompt's length from Phase G's run of the old file on the
stock build. There, over whole responses, depth 2 fell from 1.3884 at 65,536
tokens to 1.3641 at 113,664; here, over whole responses, the new file at depth
2 fell from 1.4497 to 1.4487 (described, not judged).

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](../../PREREGISTRATION.md#phase-j-results-2026-12-13),
[report](../../analysis/j_report_j1_20261213_055404.md), [raw
data](../../results/j1_20261213_055404).
