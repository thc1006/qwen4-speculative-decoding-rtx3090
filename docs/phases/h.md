# H: #33778 and the draft depth on new prompts

llama.cpp pull request #33778, merged upstream after the registered build,
changes how the MTP head normalises its hidden input: over the whole residual
of the model's four streams instead of per stream. The #33778 build is
a274a3948 with that change alone, cherry-picked from the pull request's merge
commit `0a069810e`. Phase H ran it beside the registered build, each with no
speculation and with MTP at depths 1 and 2, on 100 prompts this repository
had not used: 80 from dolly's eight kinds of instruction, 10 from GSM8K and
10 from HumanEval. The server and requests were Phase A's: one request at a
time, thinking on, responses of up to 512 tokens, six blocks. It ran at stock
clocks.

| | stock build | with #33778 |
|---|---|---|
| depth 1 against no speculation | 1.3073 | 1.3028 |
| depth 2 against no speculation | 1.3698 | 1.3857 |
| depth 1 against depth 2 | 0.9543 | 0.9402 |
| tokens a step, depth 1 (mean, described) | 1.824 | 1.815 |
| tokens a step, depth 2 (mean, described) | 2.251 | 2.278 |

All 3,600 requests counted, and none crashed. Without speculation the two
builds' ratio was 0.9996, and its 90 % interval, 0.9988 to 1.0003, lies
within 0.99 to 1.01. At depth 2, #33778 multiplied MTP's ratio to its own
build's baseline by 1.0116 (97.5 %: 1.0063 to 1.0169) and its tokens a step
by 1.0117. At depth 1 it multiplied tokens a step by 0.9949, and no change in
the ratio was shown (0.9966; 97.5 %: 0.9927 to 1.0005). In all 1,800 request
pairs the response was the same text on both builds (described, not judged):
on these prompts #33778 changed the tokens a step, not the text.

Depth 1 was shown more than 2 % slower than depth 2 on both builds, and
depth 2's lower bound was above 1.01 on both, so the rule fixed before the
run picks depth 2. Phase A, on MT-Bench's 40 first turns with the clock
offsets, chose depth 1: its estimate was 0.965 and its upper bound 0.983,
just above 0.98. Here, on 100 prompts, the stock build's estimate was 0.9543
and its upper bound 0.9667: the estimate is lower, and with 100 prompts in
place of 40 the bound lies closer to it. By kind of prompt (geometric means
of per-request ratios, described, not judged), depth 1 was below depth 2 on seven of ten kinds on
the stock build and on nine on the #33778 build, most on code and maths.

The two bounds are at different levels: Phase A's, 0.983, is one-sided 98.33 %
(Bonferroni over three depths), and Phase H's, 0.9667, one-sided 97.5 %. At
one-sided 97.5 % Phase A's bound would be 0.9814, still above 0.98.

Later phases use the #33778 build at depth 2 for one request at a time, with
thinking on, on prompts below 65,536 tokens. Requests of 65,536 tokens or more
kept Phase G's depth 1 until Phase J, and phases with thinking off or requests
in flight kept depth 1, as Phase E decided, until Phase R; those depths were
chosen on the stock build, and before Phase R no phase had run thinking off or
requests in flight at depth 1 on a build with #33778. Phase M kept depth 2 and
moved it to Qwen's MTP weights of 2026-12-07; the depth-1 settings stayed on
the earlier ones ([M](m.md#m-the-mtp-head-of-2026-12-07)). Phase I kept depth 2
with responses of up to 2,048 tokens
([I](i.md#i-mtp-depth-on-responses-of-up-to-2048-tokens)). Phase J moved requests
of 65,536 tokens or more to depth 2 on Qwen's MTP weights of 2026-12-07;
thinking off and requests in flight stayed at depth 1 on the earlier ones
([J](j.md#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)). Phase
R later moved thinking off, and two and four requests in flight, to the new
file at depth 2 ([report](../../analysis/r_report_r1_20261227_091754.md)). Phases N,
P, Q and R ran upstream 4897f0762, which holds #33778; of these four, only R
changed a setting.

Two limits were described after the results. MTP's gain was smaller at the
prompts whose responses ran to the 512-token cap than at those that stopped
before it: 1.2756 against 1.3471 at depth 1 and 1.3001 against 1.4596 at depth
2 on the stock build. Depth 2's margin was smaller there too: depth 1 over
depth 2 was 0.9796 at the cap and 0.9195 before it on the stock build, and
0.9643 and 0.9083 on the #33778 build. The two sets are different prompts, so
this does not separate the part of a response being decoded from the kind of
prompt; they are also chosen by a length that speculation itself changes. This
run did not measure how the rates continue past 512 tokens; Phase I later did,
with the new file. The figures above are from this run alone
([described](../../PREREGISTRATION.md#phase-h-described-after-the-results-2026-12-09));
Phase M later ran its baseline and depths 1 and 2 on the #33778 build again,
on another day.

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](../../PREREGISTRATION.md#phase-h-results-2026-12-09),
[report](../../analysis/h_report_h1_20261209_021336.md),
[described](../../analysis/h_more_h1_20261209_021336.md),
[raw data](../../results/h1_20261209_021336).
