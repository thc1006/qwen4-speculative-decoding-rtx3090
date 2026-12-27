# I: MTP depth on responses of up to 2,048 tokens

Phases H and M cut every response at 512 tokens. At 51 of the 100 prompts
every response of Phase H's #33778 build ran to that cap; these prompts are
the long set. Phase I let responses run to 2,048 tokens and read each one in
three windows, tokens 1 to 512, 513 to 1,024 and 1,025 to 2,048, from the
timings the server streams with each step. It ran Phase M's new file without
speculation and at depths 1 to 4 on Phase H's server and 100 prompts, one
request at a time, with thinking on, in six blocks, and depth 2 a second time
without streaming, as the known negative. It ran at stock clocks.

| depth | against no speculation (98.75 %) | depth 2 against it, the 100 prompts (96.67 %) | depth 2 against it, the long set (96.67 %) | tokens a step in windows 1, 2 and 3 |
|---|---|---|---|---|
| 1 | 1.2868 | 1.1184 (1.1032 to 1.1339) | 1.0872 (1.0661 to 1.1087) | 1.794, 1.691, 1.697 |
| 2 | 1.4392 | not compared | not compared | 2.371, 2.085, 2.108 |
| 3 | 1.4550 | 0.9892 (0.9762 to 1.0023) | 1.0145 (0.9979 to 1.0314) | 2.788, 2.399, 2.470 |
| 4 | 1.4393 | 0.9999 (0.9792 to 1.0211) | 1.0432 (1.0133 to 1.0740) | 3.091, 2.551, 2.449 |

All 3,600 requests counted, and none crashed. Streamed against not streamed,
depth 2 ran at 0.9989, its 90 % interval, 0.9981 to 0.9996, within 0.99 to
1.01, and the two gave the same text in all 600 request pairs, so the known
negative held. Over whole responses each depth was faster than no speculation,
its 98.75 % interval above 1.01; the tokens a step are described, not judged.

Question 1: depth 2 was not shown more than 2 % slower than depth 1, 3 or 4 on
either set with responses of up to 2,048 tokens, so no alternative passes and
depth 2 stays. Most responses stopped well before 2,048 tokens: only 156 to
168 of each arm's 600 reached 1,024 tokens, and 36 to 60 reached 2,048. Depth
2's one-sided upper bounds against depths 1, 3 and 4 were 1.1339, 1.0023 and
1.0211 over the 100 prompts and 1.1087, 1.0314 and 1.0740 over the long set,
each above 0.98. Depth 3 had the highest estimate against no speculation,
1.4550, and depth 2 ran at 0.9892 of it; over the long set depth 2's estimate
was above each alternative's. Depth 2: the depth question 1 gives, and it is
eligible.

In window 2 MTP's gain over no speculation, against the same responses' window
1, was 0.9951, 1.0007, 0.9902 and 0.9854 at depths 1 to 4, over the 21 to 24
prompts whose responses reached 1,024 tokens in enough blocks, and no fall or
rise was shown at any depth (99.38 %: 0.9783 to 1.0122, 0.9628 to 1.0401,
0.9262 to 1.0586 and 0.9159 to 1.0602). At depths 3 and 4 those intervals do
not exclude a fall of 7 and 8 %. Window 3 could not be judged: 6 to 8 prompts
reached 2,048 tokens in enough blocks, and a window needs 20. So the question
of how MTP's gain runs past 512 tokens was answered only up to 1,024 tokens,
and only on the prompts that ran that long; that is what Phase H's prompts
give.

On the first 512 tokens Phase M's verdicts recur: each depth faster than no
speculation and eligible, depth 1 more than 2 % slower than depth 3 and depths
2 and 4 not. Against Phase M's run, window 1 differed at depths 3 and 4, at
1.0019 and 1.0036 of Phase M's ratio, and no difference was shown at depths 1
and 2. The registration expected this most likely at depths 3 and 4: the step
that generates token 512 can add up to the depth's tokens to window 1, while
Phase M's server shortened its drafts near the cap; the session and streaming
could also cause it, and this run does not separate them.

Described, not judged: tokens a step and rates fell after window 1 at every
depth, and more at the deeper depths. At depth 2, tokens a step went from
2.371 in window 1 to 2.085 and 2.108, and at depth 4 from 3.091 to 2.551 and
2.449. Against depths 3 and 4, depth 2 ran at 0.9886 and 0.9954 in window 1,
1.0400 and 1.0791 in window 2 and 1.0268 and 1.0918 in window 3 (geometric
means of ratios over request pairs). These compare different requests: window
1 holds every response, windows 2 and 3 only the 156 to 168 and 36 to 60 of
each arm's 600 that ran that far, so the change is confounded with the kind of
prompt, as the registration says. On the 21 prompts at which depths 2 and 3
both reached 1,024 tokens in every block, depth 2 against depth 3 was 1.0385
in window 1 and 1.0400 in window 2, a change of 1.0014 (95 %: 0.9652 to
1.0390), and on the 23 at which depths 2 and 4 did, depth 2 against depth 4
was 1.0485 and 1.0791, a change of 1.0292 (95 %: 0.9862 to 1.0741); within the
same responses, those question 2 read, tokens a step in window 2 were 0.9909,
0.9932, 0.9800 and 0.9793 of window 1's at depths 1 to 4, each the ratio of
two means over those responses
([erratum](../../PREREGISTRATION.md#erratum-to-phase-is-results-what-the-windows-compare-2026-12-15)).

By kind of prompt (geometric means of per-request ratios, described, not
judged), on closed questions, code, maths and summarisation the rate against
no speculation rose at every depth from 1 to 4, from 1.3144, 1.3763, 1.3731
and 1.2956 at depth 1 to 1.5819, 1.8702, 1.8214 and 1.5301 at depth 4; on
brainstorming, classification, creative writing and general questions it was
highest at depth 2, 1.2686, 1.4347, 1.2725 and 1.2961; and on information
extraction and open questions at depth 3, 1.5450 and 1.3886.

Weighted by tokens (described, not judged), depths 1 to 4 ran at 1.2555,
1.3605, 1.3473 and 1.2954 of no speculation. In decode windows the card drew
352 W without speculation and 359 to 385 W with it (described).

Predictions 1, 2 and 4 hit. Prediction 3 missed because four of its ten
figures rounded 0.01 above their ranges: depth 1 over the baseline at 1.29,
depth 2 over the baseline at 1.44, depth 2 over depth 1 on the long set at
1.09 and depth 2 over depth 4 on the long set at 1.04. Prediction 5 was not
scored, since window 3 was not judged. Prediction 6 missed because window 1's
ratios rounded to 1.29, 1.44, 1.46 and 1.45, 0.01 above Phase M's at every
depth, and differed from Phase M's at depths 3 and 4.

Later phases keep the new file at depth 2, for one request at a time, with
thinking on, on prompts below 65,536 tokens, on the #33778 build; responses
past 2,048 tokens were not measured. Requests of 65,536 tokens or more, and
phases with thinking off or requests in flight, stayed on the old file at
depth 1, as Phase M decided; this run did not measure them. Phase J later
moved requests of 65,536 tokens or more to the new file at depth 2
([J](j.md#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)). Phase
R later moved thinking off, and two and four requests in flight, to the new
file at depth 2 ([report](../../analysis/r_report_r1_20261227_091754.md)). Questions
2 and 3 change nothing. Phases N, P, Q and R ran upstream 4897f0762, which
holds #33778; of these four, only R changed a setting.

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](../../PREREGISTRATION.md#phase-i-results-2026-12-12),
[report](../../analysis/i_report_i1_20261212_075103.md), [raw
data](../../results/i1_20261212_075103).
