# P: thinking off, and requests in flight, on Phase N's build

Phase P ran Qwen4's new file on Phase N's build, upstream llama.cpp at
4897f0762, without speculation and with MTP at depth 2: one request at a time
with thinking on and with thinking off, and two and four requests in flight
with thinking on, each slot keeping 16,384 tokens. Phase H's 100 prompts,
streamed, responses of up to 2,048 tokens, eight blocks, at stock clocks and
420 W. It was registered to change no setting.

All 6,400 requests counted, none crashed, and the known negative held: every
arm at one in flight gave each prompt the same text in every block. One
request at a time, depth 2 decoded 1.5037 times as fast as no speculation with
thinking off (T1) and 1.4567 with thinking on (T2); the gain with thinking off
was 1.0323 times the gain with thinking on, larger (T3). These three are over
92 of the prompts; 8 that ended under 32 tokens with thinking off are left
out. T3 compares two gains, each over its own state's text, and thinking off's
text was shorter.

With two and four requests in flight the server, while full, ran 1.2252 and
1.1873 times as fast with MTP as without (F1, F2). The gain with one request
in flight, read over the whole arm-run so that prompt processing and the gaps
between requests count, was 1.3701. The gains at two and four are 0.8942 and
0.8665 of it (F3, F4), smaller. With two or four in flight, only 0 to 2 of the
100 prompts got in every block the text the same setting gave one at a time,
so F3 and F4 compare different text. Every scored prediction held.

These are statements about the new file at depth 2 on this build. No crash in
3,200 requests of the MTP arms rules out at 95 % only a per-request rate above
0.00094 (unregistered), so it does not show #33673 absent. One collapse
counted, a phrase repeated to the cap in a baseline response at four in
flight; without its block F2 is 1.1877 and F4 0.8669. An unregistered search
found four more loops to the cap with units longer than the detector's 16
characters, all on one prompt: two in the MTP arms, units of 17 and 20
characters, and two in the baseline at four in flight, 35 and 34. Without the
blocks that hold loops F1 is 1.2255 over 7 blocks and F2 1.1872 over 5
(unregistered), the same verdicts. Had the detector read units of up to 20
characters, both MTP loops would have counted and no F would have been judged
(unregistered). Thinking off's responses were shorter (median 230 tokens
against 624, over all 100 prompts). The square took 5.94 h (unregistered),
under the registered 6.8 to 7.9 h. Two lines of the report and the harness's
reading of one rule were changed, and five described items added, after the
verdicts were printed, and the longer-loop search is not registered; [the
deviations](../../PREREGISTRATION.md#deviations-from-phase-ps-registration) list
each. No setting changed with this phase: the settings then for thinking off
and requests in flight, the old file at depth 1, were not run here. Phase R
later moved thinking off, and two and four requests in flight, to the new file
at depth 2 ([report](../../analysis/r_report_r1_20261227_091754.md)).

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](../../PREREGISTRATION.md#phase-p-results-2026-12-18),
[report](../../analysis/p_report_p1_20261218_092059.md), [raw
data](../../results/p1_20261218_092059).
