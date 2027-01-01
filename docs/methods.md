# How the measurements are made

Each phase is written into [PREREGISTRATION.md](../PREREGISTRATION.md) and
committed before it runs: the conditions, their order, the analysis, and
numeric predictions, though not for every question. The commit history shows
what was fixed before each run, with the limits the table below states. A
registered question is judged by its registered rule whether or not a
prediction was made for it. Conditions run in rounds whose order alternates,
cycles or is drawn at random, so that drift over a session (temperature, page
cache, clocks) falls on every condition alike. A condition that crashes or
runs out of memory is reported as that.

<a id="the-order-of-registrations-and-runs"></a>
**The order of registrations and runs** (the host's local time, UTC+8; the run
starts are the run directories' names, the merges GitHub's own commits, the
other times the author's machine's; `analysis/disclosures.py --record` reads
them from a full clone into
[`docs/registration_order.json`](registration_order.json)):

| phase | registration first committed | last change before the run | run started | first GitHub merge holding the last change |
|---|---|---|---|---|
| L1 | `ebdf562de` 12-05 00:40:20 | `ebdf562de` 12-05 00:40:20 | 12-05 00:40:21 | `3a013ddfd` 12-05 02:07:43 |
| L2 | `1de290f94` 12-05 01:28:54 | `1de290f94` 12-05 01:28:54 | 12-05 01:29:03 | `e5cef0571` 12-05 02:07:58 |
| L3 | `262f47d15` 12-05 02:26:40 | `21b2d6581` 12-05 02:59:53 | 12-05 02:59:55 | `1886142e6` 12-05 13:06:02 |
| A | `ea2eecd27` 12-05 14:12:18 | `04c05cc5f` 12-05 14:39:59 | 12-05 14:40:04 | `64fbf9eee` 12-05 19:08:59 |
| B | `538b3e89e` 12-05 19:12:15 | `538b3e89e` 12-05 19:12:15 | 12-05 19:16:36 | `7eeb8cd7e` 12-05 20:55:12 |
| D | `0e167c13e` 12-06 03:15:11 | `c60056df6` 12-06 17:27:53 | 12-06 19:15:59 | `c60056df6` 12-06 17:27:53 |
| E | `b9c66adbc` 12-07 05:04:19 | `2427e83a0` 12-07 06:36:14 | 12-07 06:55:52 | `8af399bfd` 12-07 06:36:24 |
| F | `b467190f7` 12-07 15:02:10 | `aea60d1b5` 12-07 15:32:30 | 12-07 16:32:36 | `70706dc56` 12-07 16:23:28 |
| G | `3e8538dd1` 12-08 00:09:00 | `2912d238a` 12-08 11:02:36 | 12-08 11:02:58 | `5bab64383` 12-08 11:02:43 |
| H | `b436b8d8c` 12-08 17:17:50 | `266a4e69f` 12-09 01:37:33 | 12-09 02:13:36 | `497855022` 12-09 01:40:46 |
| M | `9463a0e4b` 12-10 09:08:04 | `898aec324` 12-10 13:09:56 | 12-10 16:45:50 | `9f7d7319e` 12-10 13:40:45 |
| I | `1d67f43dd` 12-09 15:52:33 | `3d396a592` 12-12 04:19:09 | 12-12 07:51:03 | `5c2b2d455` 12-12 04:53:31 |
| J | `097ab6d4a` 12-12 15:41:38 | `1c8cae46b` 12-13 05:52:55 | 12-13 05:54:04 | `def447bf4` 12-13 05:53:15 |
| K | `aad7f3f01` 12-13 13:57:33 | `537ef4ff9` 12-13 23:43:08 | 12-14 15:52:30 | `57240e477` 12-14 05:03:56 |
| N | `6627921f6` 12-15 02:13:27 | `ce0b9524e` 12-15 13:47:42 | 12-16 10:30:02 | `303fdc8ac` 12-15 18:26:02 |
| P | `76f2cabfd` 12-17 11:51:37 | `f0c9d67bd` 12-17 15:39:44 | 12-18 09:20:59 | `5a7406042` 12-17 20:32:12 |
| Q | `01f877244` 12-23 21:43:43 | `70e0c1c68` 12-24 06:49:39 | 12-24 16:28:16 | `aa025fd2d` 12-24 13:59:24 |
| R | `66026412e` 12-26 18:13:12 | `9f5d8d2d6` 12-27 04:45:12 | 12-27 09:17:54 | `a9f1aaa6d` 12-27 09:14:45 |
| S | `548f92397` 12-28 00:28:03 | `4876efa97` 12-28 00:54:33 | 12-28 12:22:42 | `d8a6e1463` 12-28 06:23:06 |
| T | `bc46edf5d` 12-30 03:19:51 | `349756071` 12-30 05:21:49 | 12-31 14:13:50 | `a5dd5fba9` 12-30 08:37:18 |
| V | `1053eb826` 01-01 09:38:20 | `1053eb826` 01-01 09:38:20 | 01-01 12:30:00 | `00f04a160` 01-01 12:29:06 |

Phase S's row is its first run, which got no verdicts. The second, which the
results are from, started 12-29 03:29:51 on `a3c7ddc`, which holds the note on
why it ran again; that commit was merged after the run.

Phase A's registration was revised after its pilot and before its run, so a
change made before a run can still follow what a pilot showed; each addendum,
revision and erratum in PREREGISTRATION.md carries its date in its heading.

Each of the 21 llama-server runs' manifests records the harness commit it ran
from and `dirty: True`. The flag only says that `git status --porcelain`
printed something, which an untracked file also does. In 21 of the 21, the
runner's recorded sha256 is that of `bench/retest_runner.py` at the recorded
commit (in the record above).

**Server.** L1, L2, L3 and B used llama-bench. In the other phases each
setting ran its own llama-server, pinned to vCPUs 0 to 7 with 8 threads (in
Phase T, on the second host, to CPUs 0, 2, 4, 6, 8, 10, 12 and 14), every
layer on the card, flash attention on, the n-gram table copied into process
memory (`--load-mode none`; Qwen3.6's file, in Phase N, has none), one slot,
the prompt cache off (`--no-cache-prompt`) and the K/V cache in q8_0 with a
context of 16,384 tokens; in Phases G and J the K/V cache was f16 and the
context 114,688 tokens, in Phase D3 the settings with 4 and 8 requests in
flight had 4 and 8 slots over 65,536 and 131,072 tokens, and in Phases P, R, S
and V those with 2 and 4 had 2 and 4 slots over 32,768 and 65,536 tokens.
These are the command lines each arm-run's file records. The requests, from
`bench/retest_runner.py`, used temperature 0 and seed 42, Phase Q's apart,
which used the model file's default sampling (temperature 1.0, top_k 20, top_p
0.95, min_p 0.05) with seed 42, seed 43 in its second arm without speculation
and temperature 0 in one arm at depth 2; and the chat template's default for
thinking, which for Qwen4 sets the reasoning effort to high ("Reasoning effort
is set to high." in each Qwen4 server log's example format; Qwen3.6's
template, in Phase N, writes no such line), unless a phase turned thinking
off; each server answered a short warm-up, one request for each request in
flight, before its measured ones. llama-server's context checkpoints, on by
default (up to 32 a slot), were on in every server; in Phase Q each measured
request, while its prompt was processed, copied the recurrent state to host
memory two or three times (63 MiB a copy without speculation, 66 to 70 with
MTP), inside its prompt time.

**Estimator.** The rate compared is llama-server's decode rate over each
response: the tokens it generated over its decode time, prompt processing left
out. A ratio between two settings, such as "1.4338 times as fast", is a
geometric mean: the logarithm of the two settings' rate ratio is taken in each
block, averaged over blocks for each prompt, then over prompts, so every
prompt weighs the same whatever the length of its responses.

Weighted by tokens instead, as all tokens generated over all decode time,
every MTP gain over no speculation in Phases M and I is lower, and more so at
the deeper depths (Phase M's figures are the new file's):

| MTP depth | Phase M, per prompt | Phase M, by tokens | Phase I, per prompt | Phase I, by tokens |
|---|--:|--:|--:|--:|
| 1 | 1.2849 | 1.2701 | 1.2868 | 1.2555 |
| 2 | 1.4338 | 1.3930 | 1.4392 | 1.3605 |
| 3 | 1.4523 | 1.3896 | 1.4550 | 1.3473 |
| 4 | 1.4399 | 1.3589 | 1.4393 | 1.2954 |
| 5 | 1.3938 | 1.2978 | not run | not run |

Phase Q's gains, at the model file's default sampling, are lower too:

| Phase Q setting | per prompt | by tokens (unregistered) |
|---|--:|--:|
| depth 1, greedy drafts | 1.3111 | 1.2732 |
| depth 2, greedy drafts | 1.4257 | 1.3422 |
| depth 3, greedy drafts | 1.4095 | 1.2951 |
| depth 2, probabilistic drafts | 1.4462 | 1.3771 |
| depth 3, probabilistic drafts | 1.4356 | 1.3408 |

Weighted by tokens (unregistered), probabilistic drafts at depth 2 ran 1.0260
times as fast as greedy ones, past the 2 % margin of Phase Q's rule, with no
interval or test. The rule reads the per-prompt ratio, 1.0144. Weighted by
tokens, depth 4 in Phase M ran at 0.9755 of depth 2 (95 % bootstrap over
prompts: 0.9534 to 0.9971), where the per-prompt figure, 1.0042, separated
neither; depth 2 has the highest figure weighted by tokens in Phases M and I,
so the depth chosen is the same by either measure.

Ratios of other quantities are not all such means: K's energy ratios average
over passes each pass's ratio of two arm-runs' energy per token, and G's
prompt-time ratios are of mean prompt times over all requests. The
registrations fixed the per-prompt measure for llama-server with one request
at a time; where the README gives a ratio of two settings' decode rates from
llama-server by another measure, it says so: weighted by tokens, pooled over
tokens, per request or per request pair. For Phase P's F1 to F4, the
comparisons of Phases R, S and V with two and four requests in flight, and the
last row of Phase D's table, its figure at one request in flight included, the
unit is the arm-run: the measure is the server's rate while it was full, and
the ratio of two settings' rates is averaged over blocks.

**Intervals.** An interval of a ratio over prompts comes from two terms: how
the ratio varies between prompts, read as a sample of prompts like them, and
how it varies between blocks. The intervals with requests in flight, Phase
D3's, Phase P's F1 to F4, Phase R's, Phase S's and Phase V's, are over blocks
alone, the arm-run the unit, and hold for the prompts that ran, in the file's
order. In each of the 31 comparisons of an MTP depth with no speculation in
Phases H, M, I and K (each power limit apart), the prompt term was at least
92 % of the squared standard error, so "not shown" says the ratio could differ
on other prompts of the kind, and with the prompts held fixed an interval
would be far narrower. Each phase corrects its intervals for the comparisons
within one question (Bonferroni within a family, and Holm's method in Phase
Q's family R) and not across questions or phases, which is why the levels the
README gives differ. In Phase Q, no speculation and the five MTP arms at the
file's temperature, the arms its G, R and D compare, sent seed 42 with every
prompt, so their blocks repeat the same draws, and those intervals cover
timing and prompts, not another seed.
