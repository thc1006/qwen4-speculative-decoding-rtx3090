<!-- Phase D's registration text as committed in bfbdfa3 (local, amended, never pushed); extracted with: git show bfbdfa3:PREREGISTRATION.md, from '## Phase D' to the end -->

## Phase D: the conditions under which speculation lost on Qwen3.6-35B-A3B

Registered 2026-12-05, after Phases A and B and before any Phase D data. A
review of a first draft changed it before this text; what it found is listed
at the end.

**Question.** The qwen3.6 repository measured speculative decoding on
Qwen3.6-35B-A3B on an RTX 3090 at llama.cpp 3737e4137 and found it slower than
none under some conditions. Phase A found MTP at depths 1 to 4 faster than none
on Qwen4-35B-A3B. This phase runs, on Qwen4 with this build on this host, the
conditions qwen3.6 measured, and says for each whether speculation is slower
than none here. Each is compared with no speculation in the same blocks of the
same invocation. Only the direction is set beside qwen3.6's: the host, build,
quantisation, prompts, token cap and measure all differ.

What qwen3.6 measured, with where and how (its `v4_audit_2026_08_25/README.md`
and `ERRATA.md`):

| condition | qwen3.6 run, measure | qwen3.6 result | shown slower there? |
|---|---|---|---|
| `ngram-cache` | O2, pooled decode rate, 9 blocks | -19.0 %; -32.6 and -40.0 % in two other runs | yes |
| `ngram-mod`, lookup 24, drafts 48 to 64 | O2, pooled | -10.9 % (-11.4 to -10.5) | yes |
| `ngram-map-k4v`, drafts of 8 | O2, pooled | -0.3 % (-0.6 to 0.0); drafted once per 125 tokens | no |
| external draft model (Qwen3.5-0.8B, Q4_K_M, BOS override) | O2 depths 1 and 8, run C depth 4, pooled | -74.8, -73.3, -71.1 % | yes |
| MTP depth 8, thinking on | M1, aggregate including prompt processing, 3 repeats | -30.9 %; not measured again | yes, once |
| MTP depth 4, thinking off | M3, pooled, free stop | -8.2 %; -0.3 % on the prompts whose lengths matched (A17) | not after matching length |
| MTP depth 2 with requests in flight | M2, aggregate, 3 repeats per level, each level its own invocation; one in flight from M1 | +18.6 % at 1, +3.4 % at 4 (repeats +0.5, +8.0, +1.9), -7.6 % at 8 (-15.0, +0.1, -7.0) | at 8 only, weakly |

These runs used 10 prompts and a 300-token cap, thinking on except M3. For
each condition the result here is one of: slower than no speculation, faster,
or not shown either way. Where qwen3.6 showed it slower, slower here is the
same direction and faster the opposite; where it did not, the result here is
reported without a comparison.

**What this build does.** At a274a3948, on qwen4exp, the n-gram types and an
external draft model do not get the recurrent-state replay the MTP arms use
(`need_n_rs_seq`, `common/common.h:418-429`): when a draft is checked the
server saves the recurrent state, restores it on a rejection and replays
(`tools/server/server-context.cpp`). For MTP the replay buffer grows with
depth. At sm_86 the expert matmuls (IQ4_XS and Q4_K) use the MMVQ kernel for
up to 8 columns and a few-row MMQ kernel from 9
(`ggml/src/ggml-cuda/mmq-few.cu`, `mmvq.cu`); an MTP step at depth N verifies
N + 1 tokens, so depth 7 is the last within MMVQ and depth 8 the first past
it. Upstream #33673 (an illegal memory access with MTP at depth 2 or more,
with one or more slots) is in this build; two of its reporters suspected their
overclocked cards, and this card runs with offsets, so a crash of that kind
here cannot be put on the build alone. #33778, a fix to the MTP head merged
after this build, is not in it. When a speculative type fails to initialise
the server goes on without speculation and says so only in its log
(`tools/server/server-context.cpp:1528-1538`).

**Common to the three runs.** The server, requests and counting are Phase A's
as revised after its pilot, except where a run says otherwise: `llama-server` at
a274a3948 with Phase A's argv, MT-Bench's 40 first turns, temperature 0, seed
42, `max_tokens` 512, no `logprobs`, no prompt cache, one slot, thinking at the
template's default (effort "high"), one request at a time after a warm-up. The
clock offsets are as in every phase, checked with `bench/gpu_state.sh --expect`
before and after each run and after any crash, which stops the run if it fails.
A speculative arm-run counts only if its server log shows speculation starting
with the type it was given (the line is named in `analysis/d_report.py`); a
baseline only if it drafted nothing. A baseline arm-run that crashed, did not
count or did not run is run up to twice more after the square, any other arm
once. An Xid 109 against its server is a host fault; any other crash is a
failure of its arm. As in Phase A, an MTP arm-run whose acceptance collapses
below 0.01 does not count and is run again, except in D3. No verdict is
computed from a run without `RUN_COMPLETE`, with a manifest that differs from
the registered one, with more than four prompts left out, or with a crashed
speculative arm-run and an unreadable kernel log. Nothing else runs on the
host, no agent included, and the session that starts a run makes no tool call
until it ends.

**Analysis, common.** As Phase A: for each arm against no speculation (both
baselines where there are two) in the same blocks, the mean over prompts of the
per-prompt log ratio, with Phase A's prompt and block terms and
Welch-Satterthwaite degrees of freedom; Bonferroni over the run's
comparisons; faster or slower when the interval excludes 1. An arm with fewer
than four counted blocks is not judged and its predictions are not scored. A
prompt is left out if any counted request for it generated fewer than 32
tokens or ended other than by length or stop. Described for every arm:
drafted and accepted tokens, verification steps and acceptance by position
from the server log, step cost (tokens per step over the ratio), length against
the baseline, clocks, power and the power-cap bit inside decode windows
(`analysis/a_more.py`'s method), the preceding arm's temperature, and every Xid
line.

**Load pilot.** Before the runs, each new server configuration (the external
drafter, MTP depths 7 and 8, thinking off, four and eight in flight) is started
once and sent two requests: to see that it loads, its peak GPU memory, the
speculation-start line, the per-slot context, the drafter's compatibility, and
its time. It records no decode rates. It may remove an arm that cannot load or
crashes, which is then reported as failing; it changes nothing else.

### D1: drafting methods, one request at a time

Eight arms, one Williams square of eight blocks, seed 20261209: no speculation
twice (baseline and baseline-b, the same server), MTP at depths 7 and 8,
`ngram-cache`, `ngram-mod` (`--spec-ngram-mod-n-match 24
--spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64`, qwen3.6's setting),
`ngram-map-k4v` (`--spec-ngram-map-k4v-size-n 12 --spec-ngram-map-k4v-size-m
8`), and an external draft model at depth 4 (`-md`, `--spec-type
draft-simple --spec-draft-n-max 4 --spec-draft-n-min 1 -ngld 99`). The
server's log records the n-gram parameters in effect. There is no small Qwen4.
Qwen3.5-0.8B has the same vocabulary: llama.cpp's check compares token text,
which is identical, and the six tokens whose type differs are not compared.
The drafter is `ggml-org/Qwen3.5-0.8B-GGUF` at revision 1c0b5292, file
`Qwen3.5-0.8B-Q8_0.gguf`, 833,590,240 bytes, sha256
49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30. It is a
hybrid model too, and at this build every draft-model step saves and restores
state on both sides, so this arm is a weak analogue of qwen3.6's and its
direction is close to certain; it is run to have the number.

Seven comparisons: 99.29 % intervals.

Predictions. Phase A's step cost counted from its logs (`analysis/a_more.py`)
is 1.177 + 0.210 N plain-token times per step, and steps produced about 2.28
tokens from depth 3 on, the fourth position accepting in 0.021 of steps; more
positions should add almost nothing. If the cost stays linear, depth 7 gives a
ratio of 0.82 to 0.91 over tokens per step of 2.20 to 2.36 and a cost 0.05
either side of the line (`analysis/d_predictions.py`). Depth 8 crosses the
kernel boundary, where the qwen3.8 repository found the step on this card 26 %
below its line, so it gets no prediction; its ratio and its difference from
depth 7 are described.

1. MTP depth 7 is slower than no speculation, with a point estimate between
   0.82 and 0.91.
2. `ngram-cache` is slower than no speculation.
3. `ngram-map-k4v` is within +/-2 % of no speculation (two one-sided tests at
   5 %, outside the Bonferroni family).
4. The external draft model is slower than no speculation, with a point
   estimate between 0.25 and 0.60 (qwen3.6 -71 to -75 %; #32776 reports 0.41 to
   0.60 for Qwen3.5 4B and 9B targets with this drafter, depth 3, thinking off,
   160 tokens).
`ngram-mod` gets no prediction: on qwen3.6 it proposed 0.19 draft tokens per
generated token with thinking on and none with thinking off, and nothing here
says which this text is like.

### D2: thinking off, free stop and equal length

Thinking is turned off per request with `chat_template_kwargs
{"enable_thinking": false}`; the template then says "Reasoning effort is set
to off." in its system line and ends the generation prompt with an empty think
block. (`reasoning_effort` "off" passed the same way fails with HTTP 500 at
this build, #33743.) An arm-run in which any request returns reasoning text
does not count. Arms stop where they like with thinking off, and qwen3.6
found that this moved its speculative gains by 2.5 to 16.8 points, so each arm
also runs with `ignore_eos` to exactly 512 tokens. That is not the same work
as a client receives: the target may not end, the MTP head may still propose
an end and have it rejected, and the text after the natural stop is text no
client would see. The share of each `ignore_eos` request generated after the
same arm's free-stop length for that prompt is described.

Eight arms, one Williams square of eight blocks, seed 20261210: no
speculation and MTP at depths 1, 2 and 4, each stopping freely and each with
`ignore_eos`. Each MTP arm is compared with no speculation in the same
stopping mode: six comparisons, 99.17 % intervals. One set of prompts is used
for both modes: a prompt left out in either mode is left out of both.

Predictions:
5. With `ignore_eos`, MTP depths 1 and 2 are faster than no speculation.
6. With `ignore_eos`, depth 4's ratio is below depth 2's (their ratio's
   one-sided 95 % upper bound below 1).
Depth 4 with free stop is qwen3.6's condition; it gets no prediction, since
qwen3.6's -8.2 % did not survive its own length matching.

### D3: requests in flight

Concurrency becomes a property of the arm, so that the levels run in one
invocation; qwen3.6 ran each level as its own invocation and found the spread
between invocations larger than the intervals within one. An arm at N in
flight runs its server with `--parallel N -cb -c 16384N`, so every slot keeps
16384 tokens, and its client keeps N requests in flight, after a warm-up of N
requests at once; one in flight is Phase A's server. The levels therefore
differ in the server too (slots, context and recurrent states), and the
comparison is of an N-slot server kept full against a one-slot server.

Eight arms, one Williams square of eight blocks, seed 20261211: no speculation
at 1, 4 and 8 in flight; MTP depth 2 at 1, 4 and 8; MTP depth 1 at 1 and 8.

The measure is the arm-run's rate while the server is full: tokens generated
from the first request sent until the queue is empty and the first client
worker goes idle, over that time. The arm-run's whole aggregate rate, tail and
prompt processing included, is described. For each block, the log ratio of an
MTP arm's rate to no speculation's at the same level; the mean over blocks
with a t-interval; the interaction, the ratio at N in flight over the ratio at
one, the same way. Five ratios and three interactions: 99.375 % intervals.
These intervals are over blocks only, so they hold for these 40 prompts. With
eight blocks and a per-block spread of 2 %, the half-width is about 2.7 %.

In D3 an MTP arm-run whose acceptance collapses counts and is reported, since
that collapse (#27572, closed without a fix) is one of the things measured; a
crashed one is run again. An arm at a level whose attempts crash, not as host
faults, in two or more blocks is reported as failing at that level, and its
predictions are not scored; otherwise the four-block rule applies.

Predictions:
7. With one in flight, MTP depths 1 and 2 are faster than no speculation.
8. The gain of depth 2 shrinks with eight in flight: its interaction's
   interval lies below 1.
The ratios at four and eight in flight get no directional prediction: qwen3.6
measured +3.4 % and -7.6 % for depth 2 with three repeats each, and an
upstream report (#33738, another GPU) measured -15 % for depth 1 at four.

### What the phase decides

Only the table of conditions above, filled in. Later phases keep Phase A's
depth 1 for speculation at one request at a time.

**Not in this phase.** DFlash2 has a Qwen4 drafter, but at this build the
features it receives are not the ones it was trained on (#33695, open); it
needs a build with that change and its own baseline. `p_min` truncation, long
contexts with speculation and the MTP head's precision are later phases. A
replication of Phase A's depth 1 is A2's.

**Cost.** About 5 h for D1, 2.5 h for D2 and 2 h for D3, run one after another
with the gate between them.

**What the review of the first draft changed.** D2 tested only depths 1 and 2,
which qwen3.6 found faster, and quoted its depth-4 loss without the length
matching that removed it; it now has depth 4, and a prediction that compared
D2 with Phase A across sessions is gone. D3 stopped at four in flight, where
qwen3.6 found a gain; it now reaches eight. The draft said the result's
direction would be compared with qwen3.6's for every condition, including ones
qwen3.6 never showed slower; the table now says which it did. Depths 6 and 8
were predicted from a straight line that crosses the expert matmuls' kernel
boundary at depth 8; depth 7 replaces 6, and depth 8 is described. Depth 1,
meant as a replication, was judged against an interval that leaves out the
spread between sessions; it is left to A2. A collapse of acceptance would have
been rerun away in D3; it now counts there. Baselines get two retries and D1 a
second baseline, since losing the only baseline loses a whole block. A load
pilot was added. The drafter's hash is in the text.
