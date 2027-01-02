# Qwen4-35B-A3B on one RTX 3090 with llama.cpp

Measurements of how fast Qwen4-35B-A3B generates text on a single 24 GB
RTX 3090 under llama.cpp, and of the settings that change it:

- MTP (multi-token prediction) speculative decoding, in which a head inside
  the model drafts up to a set number of tokens, the draft depth, for the
  model to check in one pass;
- other kinds of speculative decoding;
- the K/V cache type at long context;
- where the model's 11.5 GB per-layer n-gram table is read from. llama.cpp
  reads this table on the CPU, from the file mapping or from process memory,
  not on the card;
- the power limit;
- Qwen3.6-35B-A3B's file against Qwen4's, on one upstream build;
- thinking off, and two and four requests in flight;
- the model file's default sampling, and probabilistic drafts.

Every phase was written down and committed before it ran, in
[PREREGISTRATION.md](../PREREGISTRATION.md); this page summarises the results,
and [what to run](settings.md) gives the settings. For Phases L1 to B the
evidence of that order is the commits' own times, set on the author's machine,
1 to 261 seconds before each run: the GitHub repository was created 12 minutes
after L1 started, and these registrations reached GitHub after their runs had
begun. From Phase D on, each registration, with every change made to it before
the run, was merged on GitHub before the run started ([the
order](methods.md#the-order-of-registrations-and-runs)), with one exception: Phase S ran
twice, and the note on why, added to PREREGISTRATION.md before the second run,
was merged after that run, which ran on the commit that holds the note. The
order gives Phase S's first run.

**Phases L1 to F ran with the card overclocked.** A service on the first host
adds 100 MHz to the graphics clock and 800 MT/s to the memory transfer rate at
every boot. Phases G, H, M, I, J, K, N, P, Q, R, S, T and V and the zeroed
half of one diagnostic replay, in [the crashes](crashes.md#the-crashes), ran with both
offsets at 0, the card's stock clocks. Compare the numbers of Phases L1 to F
with each other, not with those of Phases G, H, M, I, J, K, N, P, Q, R, S, T
and V or with a card at stock clocks
([erratum](../PREREGISTRATION.md#erratum-the-card-ran-with-clock-offsets-in-every-phase-2026-12-05)).

**Status, 2027-01-01:** phases L1 to L3, A, its replication A2, B, D, E, F, G,
H, M, I, J, K, N, P, Q, R, S, T and V have run. Phases G, H, M, I, J, K, N, P,
Q, R, S, T and V ran at stock clocks. Phases N, P, Q, R, S, T and V ran on
upstream llama.cpp 4897f0762, the others on a274a3948, from Phase H also with
#33778.

**Shown** means the phase's registered test passed; **not shown** does not
mean equal. An arm is one setting, a block is one pass of every setting over
the prompts, and an arm-run is one setting in one block. **Tokens a step** is
the mean number of tokens each verification step adds.

Most depth choices after Phase A rest on Phase H's 100 prompts, 36 to 774
tokens long (median 74); Phase J's are long documents.

## What it found

In this section, a ratio of one setting's decode rate to another's, from
llama-server with one request at a time, is a mean over prompts, each prompt
weighing the same. With requests in flight it is a ratio of the servers' rates
while they were full, averaged over blocks. Phase B's and L2's figures are
llama-bench's. Weighted by tokens, the MTP gains over no speculation of Phases
M, I and Q are lower ([estimator](methods.md#how-the-measurements-are-made)).

- **With MTP speculative decoding, responses decoded faster at draft depths 1
  to 4.** On MT-Bench's first turns, decoding ran 1.31 times as fast as
  without speculation at depth 1, 1.35 at depth 2, 1.25 at depth 3 and 1.14 at
  depth 4. A replication a day later agreed within 0.001. Phase A chose depth
  1: the rule fixed before the run picks the smallest depth not shown more
  than 2 % slower than the fastest, and depth 1 passed by a narrow margin.
  Depth 2 was faster in every session that measured both, and Phase H, on new
  prompts, chose it for one request at a time, with thinking on, on prompts
  below 65,536 tokens; Phase R chose it for thinking off one request at a time,
  and for two and four requests in flight with thinking on.
  [A](phases/a.md#a-mtp-speculative-decoding-by-draft-depth)
- **Long MTP drafts and the other kinds of speculation tested here were slower
  than none, or no faster.** MTP at depths 7 and 8 ran at 0.88 and 0.84 of the
  rate without speculation, `ngram-cache` at 0.73 and Qwen3.5-0.8B as a
  separate draft model at 0.51. `ngram-mod` was 0.5 % slower and
  `ngram-map-k4v` within 2 % of none.
  [D](phases/d.md#d-qwen36s-speculation-conditions-run-on-qwen4)
- **Cutting MTP drafts short with `--spec-draft-p-min` did not help.** Every
  truncated setting was slower than depth 1 without truncation, by 6 to 32 %.
  A truncated draft changes length from step to step, and llama.cpp reuses its
  compute graph only while the step keeps the same shape. At depth 2 with
  `--spec-draft-p-min 0.3` it rebuilt the graph on about 30 % of steps, and
  the CUDA backend then stopped replaying its recorded one. Phase F, which
  gave no registered verdict because of crashes, puts the extra time at about
  5 ms for each such step.
  [E](phases/e.md#e-truncating-mtp-drafts-with-p_min),
  [F](phases/f.md#f-cuda-graphs-and-truncated-mtp-drafts)
- **MTP's decode gain was not shown to change on prompts of up to 113,664
  tokens.** At 65,536 and 113,664 tokens, decoding ran 1.32 and 1.31 times as
  fast as without speculation at depth 1, and 1.39 and 1.36 at depth 2; at
  1,024, 1.32 and 1.41. Counting prompt processing, which MTP made 1.09 to
  1.10 times as long, a request of 65,536 or 113,664 tokens with a response of
  at most 512 tokens took longer per generated token with MTP than without, on
  average. Measured at stock clocks. [G](phases/g.md#g-mtp-at-long-context)
- **llama.cpp pull request #33778 made MTP at depth 2 about 1 % faster, and
  depth 2 is chosen for one request at a time.** On 100 prompts not used
  before, the change to how the MTP head normalises its input multiplied
  depth 2's ratio to no speculation by 1.0116 and its tokens a step by
  1.0117; at depth 1 no change in the ratio was shown. On both builds depth 1
  was more than 2 % slower than depth 2, so later phases use the build with
  #33778 at depth 2 for one request at a time, with thinking on, on prompts
  below 65,536 tokens. Phases N, P, Q, R, S, T and V ran upstream 4897f0762,
  which holds #33778; of these seven, only R changed a setting. Measured at
  stock clocks.
  [H](phases/h.md#h-33778-and-the-draft-depth-on-new-prompts)
- **Qwen's MTP layer of 2026-12-07 made MTP faster at depths 2 and 3 and
  slower at depth 1 on short prompts, and depth 2 stays.** With the new MTP
  layer, decoding ran 1.4338 times as fast as without speculation at depth 2
  and 1.4523 at depth 3, against 1.3857 and 1.3016 with the old one. Against
  each file's own baseline, the new head ran at 1.0348 and 1.1157 times the
  old head's rate at those depths and at 0.9868 at depth 1. Phase A's rule
  chose depth 2, not shown more than 2 % slower than depth 3, which had the
  highest estimate. Depths 3, 4 and 5 were not shown faster or slower than
  depth 2. Measured at stock clocks. [M](phases/m.md#m-the-mtp-head-of-2026-12-07)
- **With responses of up to 2,048 tokens, depth 2 stays.** Over whole
  responses, decoding ran 1.2868, 1.4392, 1.4550 and 1.4393 times as fast as
  without speculation at depths 1 to 4, and depth 2 was not shown more than
  2 % slower than depth 1, 3 or 4 on Phase H's 100 prompts or on the 51 at
  which every response of Phase H's #33778 build had run to 512 tokens. Only
  156 to 168 of each arm's 600 responses reached 1,024 tokens. In tokens 513
  to 1,024, at 21 to 24 prompts, MTP's gain was not shown to change at any
  depth; too few responses ran to 2,048 tokens to judge tokens 1,025 to 2,048.
  Measured at stock clocks.
  [I](phases/i.md#i-mtp-depth-on-responses-of-up-to-2048-tokens)
- **At 65,536 and 113,664 tokens the new MTP layer at depth 2 beat the old one
  at depth 1, and requests of 65,536 tokens or more move to it.** On Phase G's
  eight documents, reading the same number of tokens from every setting for
  each prompt, the new file at depth 2 decoded 1.4546 and 1.4549 times as fast
  as without speculation and the old file at depth 1 1.3131 and 1.3055 times.
  The old file at depth 1 ran at 0.9027 and 0.8973 of the new file at depth 2
  and was shown more than 2 % slower than it, and than depth 3, at both
  lengths. Depth 2 was taken over depth 3 on the estimates alone, without a
  test. At depth 1 the new head was not shown faster or slower than the old
  one at either length. With the prompt cache off and responses of at most 512
  tokens, these requests still took longer end to end with MTP, 21.68 against
  21.15 s at 65,536 tokens and 37.19 against 35.27 s at 113,664. Measured at
  stock clocks.
  [J](phases/j.md#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)
- **Under power limits from 420 down to 220 W depth 2 stayed the choice; from
  280 W down every arm ran slower and took less board energy per token.** At
  420, 350, 280, 250 and 220 W, on Phase H's prompts with the new file, every
  MTP depth was faster than no speculation and took less board energy per
  generated token. The rule fixed before the run chose depth 2 by rate and by
  energy at every limit; by energy at 420 W, only without correcting for the
  five limits. The energy is NVML's reading of the board alone, with no
  external meter, in one session; no setting changes. Measured at stock
  clocks. [K](phases/k.md#k-the-power-limit-decode-rate-and-board-energy)
- **Qwen4's file decoded slower than Qwen3.6's, on one upstream build.**
  Without speculation 0.7583 of Qwen3.6's rate, at depth 2, both models'
  setting, 0.7223; Qwen4's MTP gain was 0.9525 of Qwen3.6's. The files
  quantise differently and Qwen3.6's responses ran longer; no setting changes.
  [N](phases/n.md#n-qwen4-against-qwen36-on-one-build)
- **MTP at depth 2 gained more with thinking off and less with requests in
  flight.** One request at a time, 1.5037 times no speculation with thinking
  off and 1.4567 with it on, each over its own text. At two and four in
  flight, the full server ran 1.2252 and 1.1873 times as fast with MTP: that
  is 0.8942 and 0.8665 of the gain at one in flight, 1.3701, which is read
  over the whole arm-run, prompt processing and the gaps between requests
  included, and is not the mean over prompts above. These in-flight verdicts
  rest on the registered loop detector: reading repeated units of up to 20
  characters instead of 16, none would be judged (unregistered).
  [P](phases/p.md#p-thinking-off-and-requests-in-flight-on-phase-ns-build)
- **At the file's default sampling, depth 2 with greedy drafts stays.** At
  temperature 1.0, top_k 20, top_p 0.95 and min_p 0.05, with one request at a
  time, thinking on, on prompts of Phase H's kind, MTP decoded 1.3111 to
  1.4462 times as fast as without speculation, at depths 1 to 3 with greedy
  drafts and at 2 and 3 with probabilistic ones; no arm was shown more than 2
  % faster than depth 2 with greedy drafts (the others ran at 0.9196 to 1.0144
  times its rate), though probabilistic drafts were faster than greedy ones,
  1.0144 times as fast at depth 2 and 1.0185 at depth 3. The arms' responses
  differ, so these rates compare different text. Measured at stock clocks.
  [Q](phases/q.md#q-mtp-at-the-files-default-sampling-on-phase-ns-build)
- **Thinking off, and two and four requests in flight, now use the new file at
  depth 2.** At temperature 0 and stock clocks it ran 1.5053 times as fast as
  no speculation with thinking off, and, with thinking on, the full server
  1.2229 and 1.1855 times as fast with two and four requests in flight. Both
  files at depth 1 were shown more than 2 % slower than it at all three.
  [R](phases/r.md#r-thinking-off-and-two-and-four-requests-in-flight-at-stock-clocks)
- **Depth 2 held on 100 prompts not used to choose it, one request at a
  time.** At temperature 0 and stock clocks it ran 1.47 times as fast as no
  speculation with thinking on and 1.51 with it off, and depth 1 was shown
  more than 2 % slower than it. It was shown not more than 2 % slower than
  depth 3 with thinking on, not with it off. With two and four requests in
  flight these prompts did not decide the depth: responses that fell into
  repetition removed too many sub-blocks to judge it.
  [S](phases/s.md#s-the-draft-depth-on-100-prompts-not-used-to-choose-it)
- **A second host gave the same depth.** Phase T ran Phase S's single-request
  conditions on a bare-metal host with an RTX 3090 at 350 W. With thinking on
  and off the rule gave depth 2 there too, and every response was the same
  text as Phase S's.
  [T](phases/t.md#t-phase-ss-single-request-conditions-on-a-second-host)
- **With two and four requests in flight, depth 2 held with thinking on and
  was chosen with it off.** On 100 prompts no run had used, with the server
  full, it ran 1.22 and 1.18 times as fast as no speculation at two and four
  requests in flight with thinking on, where it was borne out, and 1.26 and
  1.19 times with it off, where these prompts chose it, a choice not tested on
  others. At four in flight with thinking off depth 3's estimate was higher,
  1.21 against 1.19, and depth 2 was not shown to be within 2 % of it. Unlike
  Phase S, this phase left nothing out for responses that repeated themselves,
  a rule changed after Phase S's data had been read.
  [V](phases/v.md#v-the-draft-depth-with-two-and-four-requests-in-flight)
- **MTP changed the generated text.** With greedy decoding and thinking on,
  MTP's response was the same text as no speculation's in 3 % of request pairs
  at depth 1 and 6 % at depth 2 in Phases H, M, I and K, 5 to 10 % in Phase A
  and none of 96 in Phase J. Each depth gave its own text: on Phase M's 100
  prompts no two depths gave the same text for more than 6, but depths 4 and
  5, which gave it for all 100; the two MTP heads gave the same text at each
  depth. So the rates compare different responses. Only Phases N, P, R and S
  graded any of the text, their GSM8K and HumanEval responses, and no verdict
  reads the grades. With responses of up to 512 tokens, 53 to 56 % of each
  setting's responses in Phases H, M and K and 60 to 65 % in Phase A ran to
  the cap, and 21 to 25 % and 35 to 43 % ended without an answer; reasoning
  was 62 to 66 % and 74 to 76 % of the characters generated. In Phase I, with
  up to 2,048 tokens, 6 to 10 % ran to the cap and 2 to 4 % ended without an
  answer; reasoning was 48 to 51 % of the characters. With thinking off, in
  Phase D2, MTP ran at 1.3081, 1.3645 and 1.1401 times the rate without
  speculation at depths 1, 2 and 4, against Phase A's 1.3058, 1.3536 and
  1.1366 with thinking on. [Not covered](limitations.md#what-these-results-do-not-cover)
- **At long context, an f16 K/V cache decoded faster than q8_0 in this
  build.** With 131,072 tokens in the cache, decoding kept 0.80 of its
  empty-cache rate with f16 and 0.48 with q8_0. Part of that gap is clock
  speed: at 131,072 tokens the power limit held q8_0's clock 5 % below its
  empty-cache clock, and f16's did not drop. At that length f16 peaked at
  22,887 of the card's 24,123 MiB. This ran on a274a3948, before pull request
  #33682 gave q8_0 the decode kernel f16 already used; 4897f0762, the build of
  Phases N, P, Q, R, S, T and V, contains it, and the two cache types were not
  compared on it. [B](phases/b.md#b-decode-by-context-depth-and-kv-cache-type)
- **On the first host, with 31 GiB of memory, copying the n-gram table into
  memory was fastest.**
  Copied into process memory (`--load-mode none`, about 12 GiB), tg128 ran at
  134.13 tok/s against 118.19 with llama.cpp's default on-demand reads, and its
  six runs stayed within 0.5 %. Read through the file mapping, prompt
  processing varied by up to 30 % from run to run. On a host with more free
  memory the tg128 gap may shrink; that was not measured. [L2](phases/l2.md#l2-where-the-n-gram-table-is-read-from)
- **In the llama-server phases up to F, all run with the card overclocked, 18
  to 36 % of runs crashed; at stock clocks a replay and Phases G, H, M, I, J,
  K, N, P, Q, R, S, T and V produced no crash.** Each crash came with an Xid
  109 while a prompt was being processed, the signature of a GPU hang that a
  replay of prompts alone reproduced, and the server exited. In a later
  replay, 44 of 821 prompt requests crashed with the clock offsets and none of
  9,147 with both offsets at 0, although the card ran hotter without them.
  Phases G, H, M, I, J, K, N, P, Q, R, S, T and V, at stock clocks, had no
  crash in 576, 3,600, 10,000, 3,600, 576, 8,000, 3,600, 6,400, 6,400, 9,600,
  19,200 (over S's two runs), 3,200 and 14,400 requests.
  [Crashes](crashes.md#the-crashes)
