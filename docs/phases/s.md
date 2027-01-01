# S: the draft depth on 100 prompts not used to choose it

Draft depth 2 was chosen and then measured on Phase H's 100 prompts, which
Phases H, M, I, K, N, P, Q and R all ran, so none of those runs can say
whether it holds on other prompts. Phase S ran no speculation and depths 1, 2
and 3 on 100 others, chosen by Phase H's rule from the same three sources,
under four conditions: thinking on and thinking off with one request at a
time, and thinking on with two and with four in flight. It used the new file
on upstream llama.cpp 4897f0762, at stock clocks and 420 W, with temperature 0
and responses of up to 2,048 tokens.

| comparison | thinking on, one at a time | thinking off, one at a time | two in flight | four in flight |
|---|---|---|---|---|
| depth 1 over no speculation | 1.3324 (1.3107 to 1.3544) | 1.3563 (1.3319 to 1.3812) | 1.1585 (1.1543 to 1.1627) | 1.0996 (1.0965 to 1.1027) |
| depth 2 over no speculation | 1.4690 (1.4209 to 1.5188) | 1.5136 (1.4594 to 1.5698) | not judged | 1.1795 (1.1600 to 1.1993) |
| depth 3 over no speculation | 1.4583 (1.3891 to 1.5308) | 1.5403 (1.4617 to 1.6232) | not judged | 1.1736 (1.1603 to 1.1870) |
| depth 1 over depth 2 | 0.9070 (0.8938 to 0.9203) | 0.8961 (0.8817 to 0.9107) | not judged | not judged |
| depth 2 over depth 3 | 1.0074 (0.9915 to 1.0235) | 0.9826 (0.9655 to 1.0001) | not judged | not judged |

Intervals are 99.58 % against no speculation and 97.50 % between depths. With
one request at a time they are over prompts, 99 with thinking on and 95 with
it off: prompts with a response under 32 tokens are left out, as registered.
In flight they are over sub-blocks. A collapse in an MTP arm removes its
sub-block from that arm's comparisons, and a comparison with fewer than 4 of
its 8 sub-blocks left is not judged; each comparison judged in flight had
exactly 4. A collapse is a response that fell into repetition or, from depth
2, one of at least 256 drafted tokens with 95 % or more accepted; every
collapse counted here was a repetition.

With one request at a time depth 2 holds on these prompts, with thinking on
and off. Depth 1 was shown more than 2 % slower than depth 2. Against depth 3
the test asks whether depth 2 is more than 2 % slower, and in neither case did
it show that. With thinking on the result goes further: the whole interval
lies above 0.98, so depth 2 was shown to lose no more than 2 % to depth 3.
With thinking off it was not: the interval reaches down to 0.9655, and depth
3's estimate was higher, 1.5403 against 1.5136 times no speculation, with
depth 2 at 0.9826 of depth 3's rate (0.9655 to 1.0001).

With two and four requests in flight the phase reaches no decision, and the
setting stays at depth 2, Phase R's. 32 collapses in the MTP arms, on 5
prompts, removed sub-blocks. The arm without speculation fell into repetition
on 3 of those prompts as well (8 times, listed and not counted). With the
removed sub-blocks kept in, described and not judged, depth 1 ran at 0.9536
and 0.9336 of depth 2's rate with two and four in flight, and depth 2 at
1.0479 and 1.0044 of depth 3's.

All 9,600 requests counted and none crashed. With one request at a time each
arm gave each prompt the same text in every sub-block, but an MTP arm gave the
same text as no speculation at only 6 to 9 of the 100 prompts with thinking on
and 16 to 18 with it off. With two and four in flight an arm gave a prompt the
same text in every sub-block at only 2 to 5 of 100. The rates therefore
compare different text.

With thinking on, 729 of the 8,000 requests ran to the 2,048-token cap while
still reasoning and returned no answer: 152 of 1,600 with one request at a
time, 287 of 3,200 with two in flight and 290 of 3,200 with four. The card
held at most 21,379 MiB, with four in flight and a context of 65,536.

The phase ran twice. While the first run was being measured, a file other than
the log of its launch script was read, which the activity rule does not allow,
so that run gets no verdicts and none of its rates is used. The run reported
here is the one rerun the registration allows, with the same seed.

No setting changes. These figures are for temperature 0 and prompts chosen by
Phase H's rule. Depths above 3, the older MTP layer, long prompts, other
numbers in flight, and thinking off with more than one request in flight were
not run. [Phase V](v.md#v-the-draft-depth-with-two-and-four-requests-in-flight)
later ran two and four requests in flight, with thinking on and off, on other
prompts.

[Verdicts and caveats](../../PREREGISTRATION.md#phase-s-results-2026-12-29),
[report](../../analysis/s_report_s1_20261229_032951.md), [raw
data](../../results/s1_20261229_032951), [the first
run](../../results/s1_20261228_122242), [load
pilot](../../results/pilot/sload_20261228_093137).
