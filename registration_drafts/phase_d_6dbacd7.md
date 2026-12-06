<!-- Phase D's registration text as committed in 6dbacd7 (local, amended, never pushed); extracted with: git show 6dbacd7:PREREGISTRATION.md, from '## Phase D' to the end -->

## Phase D: the conditions under which speculation lost on Qwen3.6-35B-A3B

Registered 2026-12-05, after Phases A and B and before any Phase D data.

**Question.** The qwen3.6 repository found speculative decoding slower than
none on Qwen3.6-35B-A3B, on an RTX 3090 at llama.cpp 3737e4137, under five
conditions: n-gram drafting (ngram-cache -19.0 %, ngram-mod -10.9 %,
ngram-map-k4v -0.3 %, which hardly drafted), deep MTP drafts (depth 8 -30.9 %),
an external draft model (-71 to -75 %), thinking off with MTP depth 4
(-8.2 %), and concurrent requests, where it found the gain shrinking (MTP
depth 2 +3.4 % at four requests in flight, -7.6 % at eight). Phase A found MTP
at depths 1 to 4 faster than none on Qwen4-35B-A3B. This phase asks, for each
of those five conditions, whether speculation is slower than none on Qwen4
with this build on this host. Each condition is compared with no speculation
in the same blocks of the same invocation; nothing is compared with the qwen3.6
numbers except the direction, since the host, build, quantisation and prompts
all differ.

**What this build does differently.** At a274a3948, on qwen4exp, the n-gram
types and an external draft model do not get the recurrent-state replay the
MTP arms use (`need_n_rs_seq`, `common/common.h:418-429`): each verification
saves the recurrent state, restores it on a rejection and replays
(`tools/server/server-context.cpp`). That cost is part of what is measured.
The embedded MTP head has no depth limit in the source; #33673 (an illegal
memory access with MTP at depth 2 or more) is in this build, and #33778, a fix
to the MTP head merged after it, is not. When a speculative type fails to
initialise, the server goes on without speculation and says so only in its
log (`tools/server/server-context.cpp:1528-1538`), so every speculative
arm-run must show in its log that speculation started.

**Common to all three runs.** The server, the requests and the counting rules
are Phase A's as revised after its pilot (above), except where a run says
otherwise: `llama-server` at a274a3948 with Phase A's argv, MT-Bench's 40 first
turns, temperature 0, seed 42, `max_tokens` 512, no `logprobs`, no prompt
cache, one slot, thinking at the template's default (effort "high"), one
request at a time after a warm-up. The clock offsets are as in every phase,
checked by `bench/gpu_state.sh --expect` before and after each run. A
speculative arm-run counts only if its server log shows the speculative type
it was given starting; a baseline only if it drafted nothing. Every arm-run
that crashed, did not count, or did not run is run once more after its square;
an Xid 109 against its server is a host fault, any other crash a failure of
its arm. Nothing else runs on the host, no agent included, and the session that
starts a run makes no tool call until it ends.

**Analysis, common.** As Phase A: for each arm against no speculation in the
same blocks, the mean over prompts of the per-prompt log ratio, with the
prompt and block terms of Phase A's standard error and Welch-Satterthwaite
degrees of freedom; Bonferroni over the speculative arms of the run. Faster
or slower when the interval excludes 1, otherwise not shown either way. An
arm with fewer than four counted blocks is not judged. A prompt is left out
of a run if any counted request for it generated fewer than 32 tokens or
ended other than by length or stop. Described for every arm: drafted and
accepted tokens, verification steps and acceptance by position from the
server log, the step cost (tokens per step over the ratio), length against
the baseline, clocks and power inside decode windows (`analysis/a_more.py`'s
method), and every Xid line.

### D1: drafting methods, one request at a time

Eight arms, one Williams square of eight blocks, seed 20261209: no speculation;
MTP at depths 1, 6 and 8 (`--spec-type draft-mtp`, `--spec-draft-n-max N
--spec-draft-n-min 1`); `ngram-cache`; `ngram-mod` with lookup 24 and drafts of
48 to 64 tokens, qwen3.6's setting (`--spec-ngram-mod-n-match 24
--spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64`); `ngram-map-k4v` with
lookup 12 and drafts of 8 (`--spec-ngram-map-k4v-size-n 12
--spec-ngram-map-k4v-size-m 8`); and an external draft model at depth 4
(`-md`, `--spec-type draft-simple`, `--spec-draft-n-max 4 --spec-draft-n-min
1`, `-ngld 99`). There is no small Qwen4. Qwen3.5-0.8B has the same
vocabulary (llama.cpp's compatibility check compares the token text, which is
identical; only six tokens' type differs, which it does not check); the
drafter is `ggml-org/Qwen3.5-0.8B-GGUF` at revision 1c0b5292, file
`Qwen3.5-0.8B-Q8_0.gguf`, fetched with a recorded sha256. It is a hybrid model
too, so its own context checkpoints at every step. Depth 1 repeats Phase A's
chosen arm on another day, in another square.

Bonferroni over seven arms: 99.29 % intervals.

Predictions. Phase A's step cost counted from its server logs
(`analysis/a_more.py`), 1.177 + 0.210 N plain tokens per step, and about 2.28
tokens per step from depth 3 on, give depth 6 a ratio near 0.94 and depth 8
near 0.80, if the cost stays linear past depth 4 and acceptance adds nothing
past depth 3.

1. MTP depth 1 is faster than no speculation, its point estimate within Phase
A's 98.75 % interval, 1.278 to 1.334. 2. MTP depth 6: point estimate between
0.85 and 1.05. 3. MTP depth 8 is slower than no speculation; point estimate
between 0.72 and 0.92. 4. `ngram-cache` is slower than no speculation. 5.
`ngram-map-k4v` is within +/-2 % of no speculation (90 % interval), since on
qwen3.6 it drafted once per 125 generated tokens. 6. The external draft model
is slower than no speculation; point estimate between 0.25 and 0.60 (qwen3.6
-71 to -75 %; upstream #32776 reports 0.41 to 0.60 for a Qwen3.5 target with
this drafter). `ngram-mod` gets no prediction: on qwen3.6 it proposed 0.19
draft tokens per generated token with thinking on and none with thinking off,
and nothing here says which this text is like.

### D2: thinking off, free stop and equal length

Thinking is turned off per request with `chat_template_kwargs
{"enable_thinking": false}`; the template then ends the generation prompt with
an empty think block. (`reasoning_effort` "off" passed the same way fails with
HTTP 500 at this build, #33743.) A request counts only if its
`reasoning_content` is empty. With thinking off the arms stop where they like,
and qwen3.6 found that different stopping points moved speculative gains by
2.5 to 16.8 points. So each arm also runs with `ignore_eos`, to exactly 512
tokens.

Six arms, one Williams square of six blocks, seed 20261210: no speculation,
MTP depth 1 and MTP depth 2, each stopping freely and each with `ignore_eos`.
Each speculative arm is compared with no speculation in the same stopping
mode: four comparisons, 98.75 % intervals. The left-out rule applies per
stopping mode.

Predictions:
7. With equal length, MTP depths 1 and 2 are faster than no speculation.
8. With equal length, depth 2's ratio is below its Phase A value, 1.354 (the
   answer text is not the reasoning text Phase A measured; qwen3.6's gain
   with thinking off was lower).
Free-stop ratios and their difference from the equal-length ones are
described; the difference between modes is not judged.

### D3: concurrent requests

Concurrency becomes a property of the arm, so that both levels run in one
invocation (qwen3.6 found the spread between invocations larger than the
intervals within one). An arm at four in flight runs its server with
`--parallel 4 -cb` and `-c 65536`, so every slot keeps Phase A's 16384, and its
client keeps four requests in flight; one at a time is Phase A's server. Six
arms, one Williams square of six blocks, seed 20261211: no speculation, MTP
depth 1 and MTP depth 2, each at one and at four in flight.

At four in flight a request's own rate is not the system's, so the measure is
the arm-run's aggregate rate: generated tokens over the wall time from the
first request sent to the last response. For each block, the log ratio of a
speculative arm's aggregate rate to no speculation's at the same level; the
mean over the six blocks with a t-interval (df 5); four comparisons, 98.75 %.
The interaction, the ratio at four in flight over the ratio at one, gets the
same interval. A crash at four in flight with MTP depth 2 may be #33673; it
counts against its arm, and an arm with two failed attempts in two blocks is
reported as failing at that level, not as a ratio. Acceptance is described
per arm and level (#27572, a collapse of MTP acceptance with several slots,
was closed unfixed).

Predictions:
9. At one in flight, MTP depths 1 and 2 are faster than no speculation.
10. The gain shrinks with four in flight: the interaction's interval lies
    below 1 for depth 1 and for depth 2.
The ratio at four in flight gets no directional prediction: qwen3.6 measured
+3.4 % for depth 2, and an upstream report (#33738, another GPU) measured
-15 % for depth 1.

### What the phase decides

For each of qwen3.6's five conditions the result is one of: slower than no
speculation (the same direction as qwen3.6), faster (the opposite), or not
shown either way. Nothing else changes: later phases keep Phase A's depth 1
for speculation at one request at a time. If D1's depth 1 is not faster than
no speculation, or its point estimate falls outside Phase A's interval, A2 is
read with that in mind and the choice stays provisional.

**Not in this phase.** DFlash2 has a Qwen4 drafter, but at this build the
features it is given are not the ones it was trained on (#33695, open); it
needs a build with that change and its own baseline, and is left to a later
phase. `p_min` truncation, long contexts with speculation, and the MTP head's
precision are also later phases. Every run here uses thinking at effort
"high" except D2.

**Cost.** About 4.5 h for D1, 1.5 h for D2 and 1.2 h for D3, run one after
another with the gate between them.
