# What these results do not cover

- Two RTX 3090 cards, each in its own host: the first, overclocked as [the
  findings](findings.md) describe in every phase it ran but G, H, M, I,
  J, K, N, P, Q, R, S and V; the second, at stock clocks, in Phase T alone.
- Energy only in Phase K, and only the board's: read from NVML's counter and
  power field with no external meter, so its figures are ratios within one
  session, not calibrated joules, and the CPU, the memory and the rest of the
  host are not in them. A ratio across limits rests on the counter's error not
  changing with the limit, which nothing here tests. No limit below 220 W was
  run.
- The card's memory temperature. Every reading of it that the llama-server
  runs tried failed (`OSError: [Errno 22]`), in all 20 of them, so how hot the
  GDDR6X ran is not known. Phase T's driver, on the second host, ran without
  root, as registered, and did not try. On the first host, in all 20
  llama-server runs, nvidia-smi's software thermal slowdown flag stood in
  telemetry samples, and its hardware thermal slowdown flag in 4 samples of
  Phases D2, E and P, all while requests ran and with no drop in the SM clock
  sampled there. Counting the requests the records hold (requests a crash cut
  off are not among them), the software flag stood while they ran in 3 samples
  of Phase A's run, 14 of D1's, 7 of E's, 10 of F's, 5 of G's, 31 of J's, 183
  of M's, 209 of N's (178 of them in Qwen3.6's arms), 10 of P's, 2 of Q's and
  533 of S's (529 of them in its first run), and in none of A2's, D2's, D3's,
  H's, I's, K's, R's and V's. Samples under either flag were at most 6.1 % of
  an arm's samples while those requests ran; in each arm their mean SM clock
  was no more than 1.5 % below that of its other samples, and single ones up
  to 3.1 % below. The software flag also stood in 35 samples between a crashed
  arm-run's last answered request and its Xid, in Phases A to F (A 5, A2 4, D1
  5, D2 3, D3 4, E 2 and F 12). Which temperature raised either flag was not
  recorded (unregistered). On the second host, in Phase T, the software flag
  stood in 17 of 13,415 samples and the hardware flag in none (unregistered).
- Two llama.cpp commits: `a274a3948`, on its own and, from Phase H, with
  #33778 cherry-picked, in every phase up to K; and upstream `4897f0762`,
  which holds #33778 and #33702, in Phases N, P, Q, R, S, T and V. One
  quantisation name for the measured models, UD-IQ4_XS: Qwen4's file, from
  Phase M also with the MTP layer of 2026-12-07 (the new file; the old file
  has the earlier layer), and in Phase N Qwen3.6's, whose recipe differs (D1's
  separate draft model, Qwen3.5-0.8B, was Q8_0).
- Other work on the first host. A shell loop from another project ran through
  Phases L1 to D3 and a second one, left by a review of this work, through A2
  and D1 to D3; L1 ran while a session's tool calls and subagents ran, and L2
  while a code review, file edits, a new worktree, a report script and two
  commits ran; the
  [appendix](../PREREGISTRATION.md#appendix-2026-12-22-builds-files-and-clock-states-across-phases)
  and the phases' errata give what else ran.
- Other work on the second host. In Phase T NVML's per-process reading gave a
  process not of the run 10 % or more of the card's shader, encoder or decoder
  time in 233 of 13,415 samples, 38 of them while a server of the run had 10 %
  or more too ([Phase
  T](phases/t.md#t-phase-ss-single-request-conditions-on-a-second-host)).
- MT-Bench's 40 first turns, short English prompts, in Phases A and D to F,
  eight documents with one question each in Phases G and J, 100 prompts from
  dolly, GSM8K and HumanEval in Phases H, M, I, K, N, P, Q and R, and 100
  others from the same three sources in Phases S and T and 100 more in Phase
  V; responses up to 512 tokens, and up to 2,048 in Phases I, N, P, Q, R, S, T
  and V; thinking on, but off in Phase D2, in two of Phase P's arms, in four
  of Phase R's, in four of Phase S's, in four of Phase T's and in ten of Phase
  V's; greedy decoding, Phase Q's apart.
- Mostly one request at a time. Phase D3 ran four and eight requests in flight
  with the old file on a274a3948, Phase P two and four with the new file at
  depth 2 on 4897f0762, Phase R two and four with the old file at depth 1 and
  the new file at depths 1 and 2 on the same build, and Phases S and V, each
  on 100 other prompts, the new file at depths 1, 2 and 3, V with thinking off
  as well as on, each slot with its own 16,384 tokens and no arm passing
  `-kvu`. Phase R chose the new file at depth 2 for two and for four requests
  in flight. Phase S did not decide it on its prompts; Phase V bore it out on
  its prompts with thinking on and chose it with thinking off. Of other
  numbers in flight only Phase D3's eight was run, where MTP crashed and has
  no ratio.
- Each phase's comparisons ran in one session. Phase A was repeated whole, as
  A2, a day later; Phase P's T2 ran Phase N's Qwen4 comparison at depth 2
  again two days later, on the same build, file and 100 prompts (T2 is read
  over 92 of them), in a square with six other arms, and Phase R ran Phase P's
  depth-2 comparisons with thinking off and with two and four requests in
  flight again nine days later, on the same build, file and prompts, in a
  square with six other arms. Phase T ran Phase S's ten comparisons with one
  request at a time again two days later, on the second host with its own
  build of the same commit; they agreed within 0.020. Other comparisons set
  the figures of two sessions side by side, among them Phase D2's thinking-off
  ratios beside Phase A's with thinking on, Phase G's retention at long
  context beside Phase B's, Phase H's depths beside Phase A's, Phase M's
  old-file arms beside Phase H's run of them, Phase I's first 512 tokens
  beside Phase M's run, Phase J's baseline and old file at depth 1 beside
  Phase G's runs of them, on another build, and Phase J's long-context figures
  beside Phase M's on short prompts.
- Long prompts only in Phases G and J: four novels and four sets of llama.cpp
  source files, up to 113,659 tokens, with an f16 K/V cache, MTP at depths 1
  and 2 in Phase G and, in Phase J, the old file at depth 1 and the new file
  at depths 1 to 3. Phase B filled the cache to 131,072 tokens with
  llama-bench's random tokens.
- Response length. Within a response MTP was fastest at the start: in Phase I,
  over the same responses of 512 tokens or more, tokens 257 to 512 ran at
  0.9702, 0.9306, 0.9260 and 0.8998 of the rate over tokens 2 to 64 at depths
  1 to 4, and at 1.0001 without speculation (each rate pooled over those
  responses). The gain was also larger on prompts with shorter responses: in
  Phase M, on the prompts at which every response of a depth and of no
  speculation ran to 512 tokens, the new file ran at 1.2518, 1.3552, 1.3386,
  1.3023 and 1.2417 times the rate without speculation at depths 1 to 5, and
  on the other prompts at 1.3203, 1.5279, 1.5863, 1.5920 and 1.5644. Phases M
  and K do not separate the position in a response from the kind of prompt.
- Requests that share a prompt prefix. Every server ran with the prompt cache
  off (`--no-cache-prompt`) and no request reused a cached prompt, so every
  request processed its whole prompt. On those terms, in Phase J the new file
  at depth 2 took 21.68 s a request on average at 65,536 tokens against
  21.15 s without speculation, and 37.19 s against 35.27 s at 113,664: with
  MTP, prompt processing took 1.09 and 1.10 times as long, and its faster
  decoding makes up for that only in responses of about 580 and 1,050 tokens
  or more, which were not run.
- Other prompts. Phase A2 ran Phase A's 40 prompts again, and their per-prompt
  ratios correlate at 0.9998 over the 160 pairs of depth and prompt, so A2
  repeats the timing, not the prompts. Phases H, M, I, K, N, P, Q and R ran
  the same 100 prompts, Phases S and T the same 100 others, Phase V 100 more,
  and Phases G and J the same eight documents. Only the draft depth at
  temperature 0 was tested on prompts held out: on Phase S's 100 it held with
  one request at a time and was not decided with two and four in flight
  ([Phase S](phases/s.md#s-the-draft-depth-on-100-prompts-not-used-to-choose-it)), and on
  Phase V's 100 it held with two and four in flight with thinking on ([Phase
  V](phases/v.md#v-the-draft-depth-with-two-and-four-requests-in-flight)). Which depth
  was fastest differed by kind of prompt (no test): on Phase M's prompts code
  and maths ran fastest at depth 5 and brainstorming, creative writing and
  general questions at depth 2.
- Runs that crashed and ran again. In Phases A to F an arm-run that crashed
  was discarded whole and run again after the last block: 123 of 432
  speculative arm-runs and 25 of 143 without speculation crashed, and 3 of
  Phase A's 33 complete cells and 20 of Phase F's 86 were answered by such a
  run. The prompts a crashed arm-run had answered ran at 0.9945 to 1.0008 of
  its rerun's rate on the same prompts, by phase (geometric means over
  requests); a cell with no complete arm-run was left out.
- Repeated text. With the clock offsets a setting did not always repeat its
  own text: 67 of 14,800 requests in Phases A to F, one at a time, differed
  from their setting's most common text for the prompt, and none of 26,352 at
  stock clocks in Phases G to K. The prompt sets differ, so this does not
  attribute the difference to the offsets.
- What llama.cpp has found or changed since the builds here; the state of each
  issue and pull request on 2026-12-26 is in [the table](upstream.md#upstream-llamacpp).
  Issue [#25618](https://github.com/ggml-org/llama.cpp/issues/25618) reports
  that greedy output with speculation differs from greedy output without it on
  quantised models; a comment of 2026-10-27, from a GB10 with Qwen3-8B, traces
  it on CUDA to the matrix-vector kernel summing in another order for one
  token than for a verification batch, and to flash attention running another
  kernel. Pull request
  [#32081](https://github.com/ggml-org/llama.cpp/pull/32081) is an opt-in
  batch-invariant mode. Issue
  [#34210](https://github.com/ggml-org/llama.cpp/issues/34210) reports that
  MTP's output depends on whether the server has already answered a request;
  every measured request here came after the server's warm-up. A diagnostic
  probe run before Phase Q's registration tested whether output depends on
  what the server had answered before; its readings were uninformative by the
  rule written before it ran, so whether another order of prompts would change
  Phase Q's MTP figures is not known: they are for the file's order ([Phase
  Q](phases/q.md#q-mtp-at-the-files-default-sampling-on-phase-ns-build)). Pull request
  [#33702](https://github.com/ggml-org/llama.cpp/pull/33702) is not in
  a274a3948 or the #33778 build, so Phase G's and Phase J's end-to-end results
  were reached without it. Its description says that before the change prompt
  processing was 9 to 10 % slower with MTP than without, and that the change
  narrowed the gap. It is in 4897f0762, the build of Phases N, P, Q, R, S, T
  and V, which do not compare prompt processing across builds. Issue
  [#33673](https://github.com/ggml-org/llama.cpp/issues/33673) reports an
  illegal memory access under CUDA with MTP at depth 2 or more, first with two
  slots active and, in later comments, with one. The llama-server crashes here
  had another signature, an Xid 109 while a prompt was processed, all with the
  clock offsets: with one slot, with and without speculation, and in Phase D3
  also with eight slots with MTP at depths 1 and 2 and with four without
  speculation. Phases P and R, at stock clocks on 4897f0762, ran MTP at depth
  2 with two and four slots for 1,600 requests each, and each of Phase S's two
  runs ran 3,200 requests at depths 2 and 3 with two and four slots, and Phase
  V 6,400 more. None crashed, which does not show #33673 absent. Issue
  [#35474](https://github.com/ggml-org/llama.cpp/issues/35474), opened
  2026-12-22, reports that with MTP on this architecture the request after one
  that generated no tokens, or very few, can abort the server. It was reported
  with Qwen3.8-Flash-Next on a later build, and comments point to pull request
  [#33921](https://github.com/ggml-org/llama.cpp/pull/33921), which is not
  merged, as the fix. It has not been tested here.
- Thinking off beyond Phases D2, P, R, S, T and V, and other drafters. The
  depth chosen holds at temperature 0: for one request at a time with thinking
  on and the prompts named above and, from Phase R, for thinking off with one
  request in flight and for thinking on with two and four, on Phase H's
  prompts with responses of up to 2,048 tokens. On 100 other prompts it was
  borne out for one request at a time, thinking on and off, and not decided
  with two and four in flight ([Phase
  S](phases/s.md#s-the-draft-depth-on-100-prompts-not-used-to-choose-it)). On a third set
  of 100 it was borne out with two and four requests in flight with thinking
  on, and with thinking off these prompts chose the same depth there ([Phase
  V](phases/v.md#v-the-draft-depth-with-two-and-four-requests-in-flight)). On a second
  host it was borne out on Phase S's 100 prompts, thinking on and off, one
  request at a time ([Phase
  T](phases/t.md#t-phase-ss-single-request-conditions-on-a-second-host)). At the file's
  default sampling it was tested with thinking on and one request at a time,
  on Phase H's 100 prompts alone (Phase Q), where neither depth 1 nor depth 3
  was shown more than 2 % faster than depth 2. Thinking off was measured, one
  request at a time, with the old file at depths 1, 2 and 4 on a274a3948 with
  MT-Bench's prompts (Phase D2), with the new file at depth 2 alone on
  4897f0762 with Phase H's prompts ([Phase
  P](phases/p.md#p-thinking-off-and-requests-in-flight-on-phase-ns-build)), and on the
  same build and prompts with the old file at depth 1 and the new file at
  depths 1 and 2 (Phase R), and with the new file at depths 1, 2 and 3 on
  Phase S's prompts; with two and four requests in flight, with the new file
  at depths 1, 2 and 3 on Phase V's prompts. DFlash2 drafters for
  Qwen4-35B-A3B, which pull request
  [#33695](https://github.com/ggml-org/llama.cpp/pull/33695) changed upstream
  on 2026-12-16, after every build here, were not tested.
- Figures of the overclocked phases. The figures of Phases L2, L3, A and B
  were all run with the clock offsets; in Phase A's, "chosen" marks Phase A's
  choice of depth 1, which Phase H replaced with depth 2 for one request at a
  time with thinking on, and Phase R for thinking off one request at a time
  and for two and four requests in flight with thinking on. The [front
  page](../README.md)'s three figures show runs at stock clocks.
- Bare metal beyond Phase T's single-request comparisons. Every other
  measurement ran in a virtual machine (a KVM guest with 12 vCPUs); how the
  host scheduled the vCPUs, and which cores they ran on, was not recorded.
