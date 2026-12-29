# Q: MTP at the file's default sampling, on Phase N's build

Every phase before this one that sent requests sent temperature 0. The new
file's GGUF sets the server's default sampling to temperature 1.0, top_k 20
and top_p 0.95, and llama.cpp adds min_p 0.05. Phase Q ran that file on Phase
N's build, upstream llama.cpp at 4897f0762. Seven arms ran at that sampling:
no speculation with seed 42 and again with seed 43, and, with seed 42, MTP at
depths 1, 2 and 3 with greedy drafts (llama.cpp's default: the draft's most
probable token) and at depths 2 and 3 with probabilistic ones
(`--spec-draft-sampling probabilistic`: the draft is sampled and the model
verifies it by rejection sampling). An eighth ran depth 2 with greedy drafts
at temperature 0, as Phase N sent it. Phase H's 100 prompts, streamed,
responses of up to 2,048 tokens, thinking on, one request at a time, eight
blocks, at stock clocks and 420 W.

| arm | decode rate over no speculation's (99 %) | over depth 2 with greedy drafts |
|---|---|---|
| depth 1, greedy | 1.3111 (1.2911 to 1.3314) | 0.9196 |
| depth 2, greedy | 1.4257 (1.3830 to 1.4697) | – |
| depth 3, greedy | 1.4095 (1.3501 to 1.4715) | 0.9886 |
| depth 2, probabilistic | 1.4462 (1.4075 to 1.4860) | 1.0144 |
| depth 3, probabilistic | 1.4356 (1.3819 to 1.4913) | 1.0069 |

All 6,400 requests counted, none crashed, and the three known negatives held:
every arm gave a prompt the same text in every block; without speculation seed
43 ran at 1.0006 times seed 42's rate, its 99 % interval (0.9992 to 1.0020)
holding 1; and the temperature 0 arm's texts equalled Phase N's at all 100
prompts. Depth 2 with greedy drafts stays, for requests at this sampling, one
at a time, thinking on, on prompts of Phase H's kind: no other arm was shown
more than 2 % faster than it. Probabilistic drafts were faster than greedy
ones at the same depth (97.5 %), 1.0144 (1.0027 to 1.0262) at depth 2 and
1.0185 (1.0056 to 1.0315) at depth 3: both point estimates are under 2 %, and
both intervals reach past it. Every prediction scored was correct; the ranges
were set from a probe that used some of the run's prompts, so they are partly
in-sample.

These figures weigh each prompt the same and count decoding alone. Counted
with prompt processing, or weighted by tokens, the gains over no speculation
are 1.2635 to 1.4088 (unregistered). Weighted by tokens, probabilistic drafts
ran at 1.0260 times the rate of greedy ones at depth 2 and 1.0353 at depth 3
(unregistered). Against depth 2 with greedy drafts, the rule's comparison,
only probabilistic drafts at depth 2 are above the 2 % margin weighted by
tokens. That is a point estimate with no registered test, and the rule was
read per prompt.

The arms' responses differ: MTP's text was no speculation's at no more than 2
of the 100 prompts in any arm (unregistered), and no response was graded. 176
of the 6,400 responses gave no answer, all 2,048 tokens spent thinking.

The table's arms, and the no-speculation arm they are compared with, sent seed
42 with every prompt, so their blocks repeat the same draws: the intervals
cover timing and prompts, not another seed. Every block sent the prompts in
the file's order, so the MTP arms' accepted drafts and rates, and any arm's
text that depends on the request before, are for that order. The probe's test
of that effect was uninformative by its own rule.

MTP made prompt processing longer at every prompt: 101.4 to 102.8 ms against
93.4, median (unregistered). Depth 2's gain ran from 1.126 to 1.739 by prompt,
none slower; math and code gained most (1.6518 and 1.6353) and brainstorming
and creative writing least (1.2671 and 1.2342); the gain followed the share of
drafted tokens accepted (unregistered). Depth 3 ran at the card's software
power cap in 31.6 % (greedy) and 29.7 % (probabilistic) of samples while
requests ran, against 1.9 to 9.6 % in the other arms; its arm-runs with the
flag in most samples ran on average within 0.15 % of its others, at the same
mean graphics clock to within 1 MHz, so this does not measure what the cap
costs (unregistered). At temperature 0 in the same run depth 2 ran faster: at
the file's temperature it was 0.9747 of that rate, over different responses
(unregistered).

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](../../PREREGISTRATION.md#phase-q-results-2026-12-25),
[report](../../analysis/q_report_q1_20261224_162816.md), [raw
data](../../results/q1_20261224_162816).
