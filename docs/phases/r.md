# R: thinking off, and two and four requests in flight, at stock clocks

Of the MTP settings, Phase P had run only the new file at depth 2 with
thinking off and with requests in flight, and the recorded setting there was
the old file at depth 1, which no comparison at those conditions had chosen.
Phase R compared no speculation, the old file at depth 1 and the new file at
depths 1 and 2 at three conditions: thinking off with one request at a time,
and thinking on with two and with four in flight. Depth 3, llama.cpp's
default, and the old file at depth 2 were not run. It ran Phase N's build,
upstream llama.cpp at 4897f0762, at stock clocks and 420 W, on Phase H's 100
prompts, with temperature 0, responses of up to 2,048 tokens and eight
sub-blocks a condition. In flight, a ratio is of the servers' rates while they
were full.

| comparison | thinking off, one in flight | two in flight | four in flight |
|---|---|---|---|
| new file depth 2 over no speculation | 1.5053 (1.4538 to 1.5587) | 1.2229 (1.2148 to 1.2311) | 1.1855 (1.1729 to 1.1983) |
| new file depth 1 over no speculation | 1.3493 (1.3260 to 1.3731) | 1.1619 (1.1549 to 1.1690) | 1.1053 (1.0998 to 1.1108) |
| old file depth 1 over no speculation | 1.3616 (1.3399 to 1.3837) | 1.1750 (1.1724 to 1.1776) | 1.1155 (1.1054 to 1.1256) |
| old file depth 1 over new file depth 2 | 0.9045 (0.8897 to 0.9196) | 0.9610 (0.9561 to 0.9659) | 0.9395 (0.9356 to 0.9435) |
| new file depth 1 over new file depth 2 | 0.8964 (0.8824 to 0.9106) | 0.9520 (0.9471 to 0.9569) | 0.9316 (0.9253 to 0.9379) |
| new file depth 1 over old file depth 1 | 0.9910 (0.9866 to 0.9955) | 0.9892 (0.9848 to 0.9937) | 0.9902 (0.9835 to 0.9969) |

Intervals are 99.44 % against no speculation and 96.67 % between MTP arms.
With thinking off the figures are over 92 of the prompts: 8 on which some
request ended under 32 tokens are left out, as registered. In flight the
intervals are over sub-blocks, for these prompts sent in the file's order, and
a counted collapse (a response that fell into repetition) in an MTP arm
removes its sub-block from that arm's comparisons, so 10 of the 12 comparisons
in flight use 5 to 7 of the 8. With the removed sub-blocks kept in, no verdict
changes and no ratio moves by 0.003 or more.

The new file at depth 2 is the setting at all three conditions: both files at
depth 1 were shown more than 2 % slower than it. The new file at depth 1 was
shown no more than 2 % slower than the old one, which the decision did not
read. Depth 2's gain over no speculation was within 0.003 of Phase P's
(1.5037, 1.2252 and 1.1873).

All 9,600 requests counted, none crashed, and the known negative held: with
thinking off each arm gave each prompt the same text in every sub-block. An
MTP arm with thinking off gave the same text as no speculation at only 18 to
20 of 100 prompts, and with two and four in flight an arm gave a prompt the
same text in every sub-block at only 0 to 4 of 100, so the rates compare
different text. The card held at most 21,391 MiB, with four in flight and a
context of 65,536.

These settings are for temperature 0, prompts of Phase H's kind and responses
of up to 2,048 tokens. Numbers in flight other than one, two and four were not
measured, and no setting is recommended for them. Thinking off with more than
one request in flight was not measured in this phase; [Phase
V](v.md#v-the-draft-depth-with-two-and-four-requests-in-flight) ran it on other
prompts.

[Verdicts and caveats](../../PREREGISTRATION.md#phase-r-results-2026-12-27),
[report](../../analysis/r_report_r1_20261227_091754.md), [raw
data](../../results/r1_20261227_091754), [load
pilot](../../results/pilot/rload_20261227_065029).
