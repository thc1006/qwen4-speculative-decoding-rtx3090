# V: the draft depth with two and four requests in flight

Phase S made no decision with two or four requests in flight: MTP arms
repeated themselves in some sub-blocks, and with those left out too few
remained. No phase had run thinking off with more than one request in flight.
Phase V ran no speculation and depths 1, 2 and 3 with two and with four
requests in flight, thinking on and off, on 100 prompts no run had used,
chosen by Phase H's rule from the same three sources. It kept every sub-block,
a rule changed after Phase S's data had been read. It used the new file, with
Qwen's MTP layer of 2026-12-07, on upstream llama.cpp 4897f0762, at stock
clocks and 420 W, with temperature 0 and responses of up to 2,048 tokens.

| comparison | thinking on, two in flight | thinking on, four in flight | thinking off, two in flight | thinking off, four in flight |
|---|---|---|---|---|
| depth 1 over no speculation | 1.1617 (1.1561 to 1.1674) | 1.1019 (1.0944 to 1.1094) | 1.1689 (1.1638 to 1.1740) | 1.0981 (1.0836 to 1.1129) |
| depth 2 over no speculation | 1.2222 (1.2186 to 1.2258) | 1.1774 (1.1720 to 1.1829) | 1.2645 (1.2577 to 1.2713) | 1.1865 (1.1623 to 1.2112) |
| depth 3 over no speculation | 1.1658 (1.1614 to 1.1703) | 1.1764 (1.1676 to 1.1853) | 1.2305 (1.2179 to 1.2431) | 1.2145 (1.1872 to 1.2424) |
| depth 1 over depth 2 | 0.9505 (0.9474 to 0.9537) | 0.9358 (0.9306 to 0.9411) | 0.9244 (0.9218 to 0.9270) | 0.9255 (0.9123 to 0.9389) |
| depth 2 over depth 3 | 1.0483 (1.0454 to 1.0513) | 1.0009 (0.9957 to 1.0061) | 1.0277 (1.0196 to 1.0358) | 0.9770 (0.9640 to 0.9901) |

Intervals are 99.58 % against no speculation and 97.50 % between depths, each
over 8 sub-blocks. The rates are the whole server's while it was full; in
three arm-runs the window ran on for 3.3 s with one worker idle, which changes
no verdict.

The rule, fixed before the run, takes the smallest depth shown more than 1 %
faster than no speculation and not shown more than 2 % slower than the next
such depth. It gives depth 2 at all four conditions. With thinking on that
bears out the setting at two and at four in flight: depth 1 was shown more
than 2 % slower than depth 2, and depth 2 was shown not more than 2 % slower
than depth 3; with thinking off these prompts chose depth 2 at both, and the
choice has not been tested on other prompts. At four in flight with thinking
off depth 3's estimate was higher, 1.2145 against 1.1865 times no speculation,
and depth 2 was not shown to stay within 2 % of it (0.9640 to 0.9901 of depth
3's rate).

16 responses collapsed: 10 fell into repetition and 6 met the acceptance rule,
which applies from depth 2: at least 256 drafted tokens with 95 % or more
accepted. Their sub-blocks are kept, as registered. Leaving out those of the
MTP arms, as Phase S did, moves no estimate by more than 0.004.

At two in flight, depth 3's decode samples had the card's software power cap
set 61 % of the time with thinking on and 55 % with it off, against at most 18
% for the other arms there; at four in flight, 15 % and 28 %, against at most
7 % and 22 %. The flag does not measure what the cap costs, and no other power
limit was run.

All 14,400 requests counted and none crashed. With thinking on, 298 of the
7,200 requests ran to the 2,048-token cap while still reasoning and returned
no answer. An arm gave a prompt the same text in every sub-block at only 0 to
18 of 100 prompts. The rates therefore compare different text. The card held
at most 21,399 MiB, with four in flight and a context of 65,536.

This phase changes no setting by itself. Its figures are for temperature 0,
prompts chosen by Phase H's rule and responses of up to 2,048 tokens. Depths
above 3, the older MTP layer, long prompts, other numbers in flight and other
sampling were not run.

[Verdicts and caveats](../../PREREGISTRATION.md#phase-v-results-2027-01-01),
[report](../../analysis/v_report_v1_20270101_123000.md), [raw
data](../../results/v1_20270101_123000), [load
pilot](../../results/pilot/vload_20270101_094856).
