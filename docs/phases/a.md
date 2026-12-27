<a id="phase-a-results"></a>

# A: MTP speculative decoding by draft depth

Phase A ran llama-server on MT-Bench's first turns (40 prompts, responses up
to 512 tokens, thinking on) at draft depths 1 to 4 and without speculation, in
blocks. A block runs every setting once over the 40 prompts; in the
llama-server phases, one setting in one block is a run. The rate compared is
llama-server's decode rate over each response, not llama-bench's tg128, so it
is not comparable with L2's 134.13.

<a href="../../analysis/plot_a_depth.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../analysis/plot_a_depth_dark.png">
  <img alt="Two panels by draft depth 1 to 4: every ratio above 1 and above its predicted range; acceptance falls from 0.80 to 0.32, below assumed. Numbers below." src="../../analysis/plot_a_depth.png">
</picture>
</a>

<details><summary>Numbers in the figure</summary>

| depth | ratio to no speculation | 98.75 % interval | predicted range | acceptance | assumed acceptance |
|---|---|---|---|---|---|
| 1 (chosen) | 1.3058 | 1.2780 to 1.3341 | 0.97 to 1.25 | 0.798 | 0.84 to 0.94 |
| 2 | 1.3536 | 1.2998 to 1.4096 | 0.96 to 1.33 | 0.581 | 0.63 to 0.73 |
| 3 | 1.2520 | 1.1918 to 1.3152 | 0.84 to 1.23 | 0.427 | 0.45 to 0.55 |
| 4 | 1.1366 | 1.0770 to 1.1994 | 0.71 to 1.11 | 0.319 | 0.33 to 0.43 |

</details>

Without speculation, requests decoded at 125.3 to 129.3 tok/s (mean 127.3).
Every depth was faster than no speculation, and faster than predicted, while
acceptance was lower than assumed. The ratio was highest on math and
extraction prompts and lowest on humanities, roleplay and writing. Counting
only the prompts whose responses always reached 512 tokens, it was lower:
1.273 at depth 1 and 1.294 at depth 2. The other prompts, which stop earlier,
were admitted by a revision made after the pilot had shown them gaining more
at depth 4. Counting prompt processing, the time per generated
token fell to 0.781 of no speculation's at depth 1 and 0.753 at depth 2.
Speculation changed the generated text, so each rate is over its own response.

The rule fixed before the run takes the smallest depth not shown more than 2 %
slower than the fastest, on a one-sided upper bound at 98.33 % (95 %,
Bonferroni over the three other depths). It chose depth 1, by a narrow margin:
depth 1 ran at 0.965 of depth 2, and its upper bound, 0.983, was just above
the 0.98 the rule needs. At one-sided 95 % without the correction the bound
would have been 0.9786, and the rule would have chosen depth 2. The rule
limits how often a depth is wrongly called more than 2 % slower, not how often
one that is slower is kept; Phase E compared its settings with this depth 1,
and Phase G kept it for long prompts until Phase J moved them to depth 2;
thinking off and two and four requests in flight kept it until Phase R moved
them to depth 2 too.

A2 repeated the phase a day later on the same build and
gave ratios within 0.001 of these and the same choice. Phase E measured depth 2
at 1.0355 times depth 1. Phase H, on 100 other prompts and at stock clocks,
chose depth 2 for one request at a time, with thinking on, on
prompts below 65,536 tokens ([H](h.md#h-33778-and-the-draft-depth-on-new-prompts)).
[Verdicts and caveats](../../PREREGISTRATION.md#phase-a-results-2026-12-05),
[A2](../../PREREGISTRATION.md#phase-a2-results-2026-12-06),
[report](../../analysis/a_report_a_20261205_144004.md).
