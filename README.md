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
[PREREGISTRATION.md](PREREGISTRATION.md); this page summarises the results.
For Phases L1 to B the evidence of that order is the commits' own times, set
on the author's machine, 1 to 261 seconds before each run: the GitHub
repository was created 12 minutes after L1 started, and these registrations
reached GitHub after their runs had begun. From Phase D on, each registration,
with every change made to it before the run, was merged on GitHub before the
run started ([the order](#the-order-of-registrations-and-runs)).

**Phases L1 to F ran with the card overclocked.** A service on this host adds
100 MHz to the graphics clock and 800 MT/s to the memory transfer rate at
every boot. Phases G, H, M, I, J, K, N, P, Q and R and the zeroed half of one
diagnostic replay, in [the crashes](#the-crashes), ran with both offsets at 0,
the card's stock clocks. Compare the numbers of Phases L1 to F with each
other, not with those of Phases G, H, M, I, J, K, N, P, Q and R or with a card
at stock clocks
([erratum](PREREGISTRATION.md#erratum-the-card-ran-with-clock-offsets-in-every-phase-2026-12-05)).

**Status, 2026-12-27:** phases L1 to L3, A, its replication A2, B, D, E, F, G,
H, M, I, J, K, N, P, Q and R have run. Phases G, H, M, I, J, K, N, P, Q and R
ran at stock clocks. Phases N, P, Q and R ran on upstream llama.cpp 4897f0762,
the others on a274a3948, from Phase H also with #33778.

## What to run

One RTX 3090 at stock clocks, upstream llama.cpp 4897f0762, and unsloth's
UD-IQ4_XS of Qwen4-35B-A3B at Hugging Face revision `9bf17588`, both files.
Its first file holds Qwen's MTP layer of 2026-12-07; revision `85a51187` has
files of the same names with the older layer
([hashes](#host-build-and-weights)).

These arguments, from Phase Q's own command lines, start a server for one
request at a time with MTP at the depth chosen. llama.cpp's default draft
depth is 3, so `--spec-draft-n-max 2` is needed:

```sh
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -ngl 999 -c 16384 -fa on -ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 \
  --jinja --load-mode none -ot per_layer_token_embd=CPU --parallel 1 -t 8 -tb 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1
```

The card held at most 20,263 of its 24,123 MiB in Q's run (context 16,384),
and 23,405 in J's (context 114,688, f16); in R's, with four requests in flight
and a context of 65,536, 21,391. Letters in brackets name the phase a figure
comes from. Not every phase ran this build or these clocks: B, D, E and L2 ran
on a274a3948 with the card overclocked, so their tok/s do not compare with
Q's; J, K and M ran on a274a3948 with #33778, at stock clocks.

| choice | setting | measured |
|---|---|---|
| speculation | MTP, draft depth 2, greedy drafts, thinking on | 1.43 times the decode rate without speculation, both at the file's default sampling (Q) and with greedy decoding (M), each a mean over prompts. In Q, over all the tokens at the first seed: 126 tok/s without MTP and 169 with, 1.34 times |
| prompts of 65,536 tokens or more | the same depth, with `-ctk f16 -ctv f16 -c 114688` | decoding 1.45 times as fast at both 65,536 and 113,664 tokens (J). In J, MTP made the prompt take longer, so end to end a request would gain only on a long response, below |
| thinking off, temperature 0 | the same depth | depth 2: 1.51 times (R) |
| two or four requests in flight, thinking on, temperature 0 | the same depth, with `--parallel 2 -c 32768` or `--parallel 4 -c 65536` | depth 2: the full server 1.22 and 1.19 times as fast (R) |
| truncated drafts | leave `--spec-draft-p-min` at 0 | every truncated setting 6 to 32 % slower than depth 1 (E) |
| other speculation | none (tried on MT-Bench's first turns only) | `ngram-cache` 0.73 times; a Qwen3.5-0.8B draft model 0.51; MTP depths 7 and 8 0.88 and 0.84; `ngram-mod` and `ngram-map-k4v` drafted almost nothing (D); repetitive text such as code editing was not tried |
| n-gram table | `--load-mode none`, about 12 GiB of RAM | tg128 134.13 tok/s against 118.19 with the default on-demand reads (L2, llama-bench) |
| K/V type at long context | f16 | at 131,072 tokens, f16 kept 0.80 of its empty-cache rate, q8_0 0.48 (B, on a274a3948, before #33682 changed q8_0's decode; not compared on 4897f0762) |
| power limit | 420 W, or 350 W | depth 2 at 350 W: 0.995 of its rate at 420 W, 0.94 of its energy per token, the board's reading alone (K) |
| clocks | stock | in a diagnostic replay of prompt processing alone, on a274a3948 without speculation (synthetic prompts and seven of MT-Bench's), 44 of 821 requests crashed with +100 MHz and +800 MT/s, none of 9,147 with both offsets at 0 ([crashes](#the-crashes)) |

On prompts of 65,536 tokens or more, with no prompt reused, a request would
come out ahead end to end only with a response of about 580 tokens or more at
65,536, or 1,050 or more at 113,664 (computed, not run); at `-c 114688` a
prompt of 113,664 tokens leaves room for 1,024. J's build lacks #33702, which
4897f0762 holds and which says prompt processing with MTP is 9 to 10 % slower
without it; this was not measured again
([limits](#what-these-results-do-not-cover)).

Thinking off and requests in flight had the old MTP file at depth 1 as their
recorded setting until Phase R ran it, the new file at depths 1 and 2 and no
speculation at stock clocks: at all three conditions both files at depth 1
were shown more than 2 % slower than the new file at depth 2. Requests in
flight also changed the text: a response matched the one-at-a-time text in
every block at only 0 to 2 of 100 prompts (P).

R's two rows are for temperature 0, prompts of Phase H's kind and responses of
up to 2,048 tokens. Numbers in flight other than one, two and four, and
thinking off with more than one request in flight, were not measured, and
nothing is recommended for them. The command sets no temperature, so the
server samples at the file's default unless a request sets `temperature` to 0.
The runs of Q and R also passed `--no-cache-prompt -cram 0`, so their figures
are with the prompt cache off.

The words used below: **shown** means the phase's registered test passed, in
most phases an interval wholly past a registered margin and in Phase Q's 2 %
comparisons a Holm-adjusted test, and **not shown** does not mean equal.
**Tokens a step** is the tokens a pass of the main model produced. A **known
negative** is a comparison where no difference should appear, run to check the
method. **P crashes** are crashes while a prompt was processed. Labels such as
F1, T2 or Q1 inside a phase's section name that phase's registered
comparisons, not other phases.

Most depth choices after Phase A rest on Phase H's 100 prompts, 36 to 774
tokens long (median 74); Phase J's are long documents.

## What it found

In this section, a ratio of one setting's decode rate to another's, from
llama-server with one request at a time, is a mean over prompts, each prompt
weighing the same. With requests in flight, in Phases P and R, it is a mean
over blocks of each block's ratio of the servers' rates while they were full,
and P's F3 and F4 divide it by the same arms' ratio at one in flight over the
whole arm-run. Phase B's and L2's figures are llama-bench's. Ratios of other
quantities are not all such means: K's energy ratios average over passes each
pass's ratio of two arm-runs' energy per token, and G's prompt-time ratios are
of mean prompt times over all requests. Weighted by tokens, the MTP gains over
no speculation of Phases M, I and Q are lower
([estimator](#how-the-measurements-are-made)).

- **With MTP speculative decoding, responses decoded faster at draft depths 1
  to 4.** On MT-Bench's first turns, decoding ran 1.31 times as fast as
  without speculation at depth 1, 1.35 at depth 2, 1.25 at depth 3 and 1.14 at
  depth 4. A replication a day later agreed within 0.001. Phase A chose depth
  1: the rule fixed before the run picks the smallest depth not shown more
  than 2 % slower than the fastest, and depth 1 passed by a narrow margin.
  Depth 2 was faster in every session that measured both, and Phase H, on new
  prompts, chose it for one request at a time, with thinking on, on prompts
  below 65,536 tokens; Phase R chose it for thinking off and for two and four
  requests in flight. [A](#a-mtp-speculative-decoding-by-draft-depth)
- **Long MTP drafts and the other kinds of speculation tested here were slower
  than none, or no faster.** MTP at depths 7 and 8 ran at 0.88 and 0.84 of the
  rate without speculation, `ngram-cache` at 0.73 and Qwen3.5-0.8B as a
  separate draft model at 0.51. `ngram-mod` was 0.5 % slower and
  `ngram-map-k4v` within 2 % of none.
  [D](#d-qwen36s-speculation-conditions-run-on-qwen4)
- **Cutting MTP drafts short with `--spec-draft-p-min` did not help.** Every
  truncated setting was slower than depth 1 without truncation, by 6 to 32 %.
      A truncated draft changes length from step to step. At depth 2 with
  `--spec-draft-p-min 0.3`, llama.cpp rebuilt its compute graph on about 30 %
  of steps, and the CUDA backend then stopped replaying its recorded one.
  Phase F, which gave no registered verdict because of crashes, puts the
  extra time at about 5 ms for each such step.
  [E](#e-truncating-mtp-drafts-with-p_min),
  [F](#f-cuda-graphs-and-truncated-mtp-drafts)
- **MTP's decode gain was not shown to change on prompts of up to 113,664
  tokens.** At 65,536 and 113,664 tokens, decoding ran 1.32 and 1.31 times as
  fast as without speculation at depth 1, and 1.39 and 1.36 at depth 2; at
  1,024, 1.32 and 1.41. Depth 1 stayed for requests of 65,536 tokens or more
  until Phase J moved them to depth 2 on Qwen's MTP weights of 2026-12-07.
  Counting prompt processing, which MTP made 1.09 to 1.10 times as long, a
  request of 65,536 or 113,664 tokens with a response of at most 512 tokens
  took longer per generated token with MTP than without, on average. Measured
  at stock clocks. [G](#g-mtp-at-long-context)
- **llama.cpp pull request #33778 made MTP at depth 2 about 1 % faster, and
  depth 2 is chosen for one request at a time.** On 100 prompts not used
  before, the change to how the MTP head normalises its input multiplied
  depth 2's ratio to no speculation by 1.0116 and its tokens a step by
  1.0117; at depth 1 no change in the ratio was shown. On both builds depth 1
  was more than 2 % slower than depth 2, so later phases use the build with
  #33778 at depth 2 for one request at a time, with thinking on, on prompts
  below 65,536 tokens. Phases N, P, Q and R ran upstream 4897f0762, which holds
  #33778; of these four, only R changed a setting. Measured at stock clocks.
  [H](#h-33778-and-the-draft-depth-on-new-prompts)
- **Qwen's MTP weights of 2026-12-07 made MTP faster at depths 2 and 3 and
  slower at depth 1 on short prompts, and depth 2 stays.** With the new MTP
  layer, decoding ran 1.4338 times as fast as without speculation at depth 2
  and 1.4523 at depth 3, against 1.3857 and 1.3016 with the old one. Against
  each file's own baseline, the new head ran at 1.0348 and 1.1157 times the
  old head's rate at those depths and at 0.9868 at depth 1. Phase A's rule
  chose depth 2, not shown more than 2 % slower than depth 3, which had the
  highest estimate. Later phases use the new file at depth 2 for one request
  at a time; the depth-1 settings stayed on the old file until Phase J moved
  long requests, and Phase R thinking off and two and four requests in flight.
  Whether depths 3 and 4 are slower than 2, as a post about the new weights
  said, was not settled. Measured at stock clocks.
  [M](#m-the-mtp-head-of-2026-12-07)
- **On responses of up to 2,048 tokens depth 2 held, and how MTP's gain runs
  past 512 tokens was answered only up to 1,024.** Over whole responses,
  decoding ran 1.2868, 1.4392, 1.4550 and 1.4393 times as fast as without
  speculation at depths 1 to 4, and depth 2 was not shown more than 2 % slower
  than depth 1, 3 or 4 on Phase H's 100 prompts or on the 51 at which every
  response of Phase H's #33778 build had run to 512 tokens, so it stays,
  though only 156 to 168 of each arm's 600 responses reached 1,024 tokens. In
  tokens 513 to 1,024, at 21 to 24 prompts, MTP's gain was not shown to change
  at any depth; too few responses ran to 2,048 tokens to judge tokens 1,025 to
  2,048. Later phases keep the new file at depth 2 for one request at a time.
  Measured at stock clocks.
  [I](#i-mtp-depth-on-responses-of-up-to-2048-tokens)
- **At 65,536 and 113,664 tokens the new MTP weights at depth 2 beat the old
  ones at depth 1, and requests of 65,536 tokens or more move to them.** On
  Phase G's eight documents, each response read over its first k tokens, the
  fewest any streamed arm generated for that prompt, decoding ran 1.4546 and
  1.4549 times as fast as without speculation with the new file at depth 2 and
  1.3131 and 1.3055 with the old file at depth 1, which ran at 0.9027 and
  0.8973 of the new file at depth 2 and was shown more than 2 % slower than it
  at both lengths, and than depth 3. Phase A's form on point estimates, not
  tested, chose depth 2 over depth 3. At depth 1 the new head was not shown
  faster or slower than the old one at either length. Requests of 65,536
  tokens or more now use the new file at depth 2; thinking off and two and
  four requests in flight stayed on the old file at depth 1 until Phase R.
  With the prompt cache off and responses of at most 512 tokens, these
  requests still took longer end to end with MTP, 21.68 against 21.15 s at
  65,536 tokens and 37.19 against 35.27 s at 113,664. Measured at stock
  clocks. [J](#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)
- **Under power limits from 420 down to 220 W depth 2 stayed the choice; from
  280 W down every arm ran slower and took less board energy per token.** On
  Phase H's prompts with the new file, at 420, 350, 280, 250 and 220 W, every
  MTP depth was faster than no speculation and took less board energy per
  generated token at every limit, and the rule fixed before the run gave depth
  2 on both at every limit (on energy at 420 W only without correcting over
  the 5 limits). At 220 W the arms kept 0.8843 to 0.9003 of their rate at
  420 W and took 0.6487 to 0.6898 of their energy per token; at 350 W depths 2
  and 3 took less energy per token, their rate shown less than 2 % lower. The
  energy is NVML's reading of the board alone, with no external meter, in one
  session; no setting changes. Measured at stock clocks.
  [K](#k-the-power-limit-decode-rate-and-board-energy)
- **Qwen4's file decoded slower than Qwen3.6's, on one upstream build.**
  Without speculation 0.7583 of Qwen3.6's rate, at depth 2, both models'
  setting, 0.7223; Qwen4's MTP gain was 0.9525 of Qwen3.6's. The files
  quantise differently and Qwen3.6's responses ran longer; no setting changes.
  [N](#n-qwen4-against-qwen36-on-one-build)
- **MTP at depth 2 gained more with thinking off and less with requests in
  flight.** One request at a time, 1.5037 times no speculation with thinking
  off and 1.4567 with it on, each over its own text. At two and four in
  flight, the full server ran 1.2252 and 1.1873 times as fast with MTP: that
  is 0.8942 and 0.8665 of the gain at one in flight, 1.3701, which is read
  over the whole arm-run, prompt processing and the gaps between requests
  included, and is not the mean over prompts above. These in-flight verdicts
  rest on the registered loop detector: reading repeated units of up to 20
  characters instead of 16, none would be judged (unregistered). Phase P ran
  the new file at depth 2 alone; the settings then recorded for thinking off
  and requests in flight, the old file at depth 1, were not run, and this
  phase changed none. Phase R later moved thinking off, and two and four
  requests in flight, to the new file at depth 2
  ([report](analysis/r_report_r1_20261227_091754.md)).
  [P](#p-thinking-off-and-requests-in-flight-on-phase-ns-build)
- **At the file's default sampling, depth 2 with greedy drafts stays.** At
  temperature 1.0, top_k 20, top_p 0.95 and min_p 0.05, with one request at a
  time, thinking on, on prompts of Phase H's kind, MTP decoded 1.3111 to
  1.4462 times as fast as without speculation, at depths 1 to 3 with greedy
  drafts and at 2 and 3 with probabilistic ones; no arm was shown more than 2
  % faster than depth 2 with greedy drafts (the others ran at 0.9196 to 1.0144
  times its rate), though probabilistic drafts were faster than greedy ones,
  1.0144 times as fast at depth 2 and 1.0185 at depth 3. The arms' responses
  differ, so these rates compare different text. Measured at stock clocks.
  [Q](#q-mtp-at-the-files-default-sampling-on-phase-ns-build)
- **Thinking off, and two and four requests in flight, now use the new file at
  depth 2.** At temperature 0 and stock clocks it ran 1.5053 times as fast as
  no speculation with thinking off, and, with thinking on, the full server
  1.2229 and 1.1855 times as fast with two and four requests in flight. Both
  files at depth 1 were shown more than 2 % slower than it at all three; the
  old file at depth 1 had been the recorded setting.
  [R](#r-thinking-off-and-two-and-four-requests-in-flight-at-stock-clocks)
- **MTP changed the generated text, and most of the text generated was
  reasoning.** With greedy decoding and thinking on, MTP's response was the
  same text as no speculation's in 3 % of request pairs at depth 1 and 6 % at
  depth 2 in Phases H, M, I and K, 5 to 10 % in Phase A and none of 96 in
  Phase J. Each depth gave its own text: on Phase M's 100 prompts no two
  depths gave the same text for more than 6, but depths 4 and 5, which gave it
  for all 100; the two MTP heads gave the same text at each depth. So the
  rates compare different responses. Only Phases N, P and R graded any of the
  text, their GSM8K and HumanEval responses, and no verdict reads the grades.
  With responses of up to 512 tokens, 53 to 56 % of each setting's responses
  in Phases H, M and K and 60 to 65 % in Phase A ran to the cap, and 21 to
  25 % and 35 to 43 % ended without an answer; reasoning was 62 to 66 % and 74
  to 76 % of the characters generated. In Phase I, with up to 2,048 tokens, 6
  to 10 % ran to the cap and 2 to 4 % ended without an answer. With thinking
  off, in Phase D2, MTP ran at 1.3081, 1.3645 and 1.1401 times the rate
  without speculation at depths 1, 2 and 4, against Phase A's 1.3058, 1.3536
  and 1.1366 with thinking on. Phase P measured thinking off on the new file
  at depth 2 ([its
  section](#p-thinking-off-and-requests-in-flight-on-phase-ns-build)), and
  Phase R the old file at depth 1 and the new file at depths 1 and 2
  ([report](analysis/r_report_r1_20261227_091754.md)). [Not
  covered](#what-these-results-do-not-cover)
- **At long context, an f16 K/V cache decoded faster than q8_0 in this
  build.** With 131,072 tokens in the cache, decoding kept 0.80 of its
  empty-cache rate with f16 and 0.48 with q8_0. At that length f16 peaked at
  22,887 of the card's 24,123 MiB. This ran on a274a3948, before pull
  request #33682 gave q8_0 the decode kernel f16 already used; 4897f0762, the
  build of Phases N, P, Q and R, contains it, and the two cache types were not
  compared on it. [B](#b-decode-by-context-depth-and-kv-cache-type)
- **On this 31 GiB host, copying the n-gram table into memory was fastest.**
  Read through the file mapping, prompt processing varied by up to 30 % from
  run to run. Copied into process memory (`--load-mode none`, about 12 GiB),
  tg128 ran at 134.13 tok/s against 118.19 with llama.cpp's default on-demand
  reads, and varied by 0.4 %. On a host with more free memory the gap may
  shrink; that was not measured. [L2](#l2-where-the-n-gram-table-is-read-from)
- **In the llama-server phases up to F, all run with the card overclocked, 18
  to 36 % of runs crashed; at stock clocks a replay and Phases G, H, M, I, J,
  K, N, P, Q and R produced no crash.** Each crash came with an Xid 109 while
  a prompt was being processed, the signature of a GPU hang that a replay of
  prompts alone reproduced, and the server exited. In a later replay, 44 of
  821 prompt requests crashed with the clock offsets and none of 9,147 with
  both offsets at 0, although the card ran hotter without them. Phases G, H,
  M, I, J, K, N, P, Q and R, at stock clocks, had no crash in 576, 3,600,
  10,000, 3,600, 576, 8,000, 3,600, 6,400, 6,400 and 9,600 requests.
  [Crashes](#the-crashes)

## Phases

| phase | question | answer here |
|---|---|---|
| [L1](#l1-baseline-no-speculation) | How fast is plain decoding, and what moves it? | 109.67 tok/s with the table prefetched through the mapping (not llama.cpp's default); six runs with identical arguments differed by 8 % in decoding and 66 % in prompt processing. |
| [L2](#l2-where-the-n-gram-table-is-read-from) | Does it matter how the n-gram table is read? | Yes. Copied into memory: 134.13 tok/s and steady. Mapped: means of 113.49 and 118.19 tok/s, and prompt processing unsteady. |
| [L3](#l3-can-other-work-share-the-host) | Can other work run on spare CPU cores during a measurement? | Not shown to be harmless, so later phases were to run nothing else. |
| [A](#a-mtp-speculative-decoding-by-draft-depth) | How much faster is MTP, and at which draft depth? | 1.31, 1.35, 1.25 and 1.14 times at depths 1 to 4; depth 1 chosen; later phases replaced it with depth 2 for one request at a time with thinking on, and Phase R for thinking off and two and four requests in flight. |
| [B](#b-decode-by-context-depth-and-kv-cache-type) | How much does decoding slow with a long context, by K/V type? | At 131,072 tokens: 0.80 of the empty-cache rate with f16, 0.48 with q8_0. |
| [D](#d-qwen36s-speculation-conditions-run-on-qwen4) | Does speculation lose on Qwen4 where it lost on Qwen3.6? | Yes, in every case that could be judged. |
| [E](#e-truncating-mtp-drafts-with-p_min) | Does truncating MTP drafts beat depth 1? | No: 6 to 32 % slower. |
| [F](#f-cuda-graphs-and-truncated-mtp-drafts) | Where does a truncated draft lose its time? | No registered verdict (crashes). Described: about 5 ms extra for each step that rebuilt the graph; how that time splits is partly unmeasured. |
| [G](#g-mtp-at-long-context) | Does MTP's gain change with the length of the prompt? | Not shown to. At 113,664 tokens MTP decoded 1.31 times as fast as no speculation at depth 1 and 1.36 at depth 2; depth 1 stayed for requests of 65,536 tokens or more until Phase J. |
| [H](#h-33778-and-the-draft-depth-on-new-prompts) | Does #33778 change MTP, and which depth should later phases use? | #33778 multiplied MTP's ratio to no speculation by 1.0116 at depth 2; at depth 1, no change shown. Depth 2 chosen on both builds; later phases use #33778 at depth 2 for one request at a time, with thinking on, on prompts below 65,536 tokens. |
| [M](#m-the-mtp-head-of-2026-12-07) | Do Qwen's MTP weights of 2026-12-07 change MTP, and at which depth? | New head against old: 0.9868 at depth 1, 1.0348 at depth 2, 1.1157 at depth 3. Depth 2 chosen, not shown more than 2 % slower than depth 3; later phases use the new file at depth 2 for one request at a time, the depth-1 settings the old file at depth 1 until Phases J and R moved them. |
| [I](#i-mtp-depth-on-responses-of-up-to-2048-tokens) | Does depth 2 hold when responses run to 2,048 tokens, and does MTP's gain change past 512 tokens? | Depth 2 holds: not shown more than 2 % slower than depth 1, 3 or 4 on either set. Tokens 513 to 1,024: no change shown at 21 to 24 prompts; tokens 1,025 to 2,048 not judged (6 to 8 prompts). |
| [J](#j-the-old-file-at-depth-1-against-the-new-file-at-long-context) | Should requests of 65,536 tokens or more move from the old file at depth 1 to the new file at depth 2 or 3? | Yes, to the new file at depth 2: the old file at depth 1 was shown more than 2 % slower than depths 2 and 3 at 65,536 and 113,664 tokens; Phase A's form, untested, gave depth 2. |
| [K](#k-the-power-limit-decode-rate-and-board-energy) | How do the decode rate and the board's energy per token change with the power limit, and does depth 2 hold under a cap? | Depth 2 holds on the rate and on the energy at 420, 350, 280, 250 and 220 W (on energy at 420 W only without correcting over the 5 limits). At 220 W the arms kept 0.8843 to 0.9003 of their rate at 420 W and took 0.6487 to 0.6898 of their energy per token (NVML's readings, ratios only). No setting changes. |
| [N](#n-qwen4-against-qwen36-on-one-build) | How does Qwen4's file compare with Qwen3.6's, each without speculation and with MTP, on one build? | Qwen4's file decodes slower: 0.7583 of Qwen3.6's decode rate without speculation and 0.7223 at depth 2, both models' setting, each over its own responses (median 1,246 to 1,436 tokens for Qwen3.6, 590 to 639 for Qwen4); Qwen4's MTP gain is smaller (0.9525). These files, this host and build; no setting changes. |
| [P](#p-thinking-off-and-requests-in-flight-on-phase-ns-build) | What does MTP's gain at depth 2 become with thinking off, and with two and four requests in flight? | Larger with thinking off: 1.5037 against 1.4567 with thinking on, a ratio of 1.0323, each gain over its own state's text. With requests in flight depth 2 stays faster, 1.2252 at two and 1.1873 at four while the server is full; those gains are 0.8942 and 0.8665 of the gain at one, 1.3701, which is read over the whole arm-run. The new file at depth 2 on Phase N's build; no setting changes. |
| [Q](#q-mtp-at-the-files-default-sampling-on-phase-ns-build) | What does MTP gain at the file's default sampling, at which depth, and with greedy or probabilistic drafts? | 1.3111 to 1.4462 times the rate without speculation. Depth 2 with greedy drafts stays (one request at a time, thinking on, prompts of Phase H's kind): no other arm shown more than 2 % faster; probabilistic drafts 1.0144 times as fast as greedy at depth 2 and 1.0185 at depth 3. |
| [R](#r-thinking-off-and-two-and-four-requests-in-flight-at-stock-clocks) | Which setting for thinking off, and for two and four requests in flight? | The new file at depth 2: 1.5053 times no speculation with thinking off; with two and four in flight the full server ran 1.2229 and 1.1855 times as fast. |

<a id="phase-l1"></a><a id="l1-results"></a>

### L1: baseline, no speculation

L1 ran `llama-bench` 46 times, all to completion
([`bench/run_l1.sh`](bench/run_l1.sh)). Each run measured prompt processing
of 512 tokens (pp512) and generation of 128 (tg128). The runs varied the K/V
cache type and context length, two ways of reading the n-gram table, the
power limit from 420 to 220 W, and the CPU threads from 1 to 12.

With the table prefetched through the file mapping (`--lazy-mode off`, this
phase's default but not llama.cpp's), tg128 averaged 109.67 tok/s and pp512
1,618.88. Six runs with identical arguments disagreed: the fastest was 8.2 %
above the slowest in tg128 and 66.0 % in pp512. The likely cause was the page
cache: the two model files (29.84 GiB) were larger than the memory available
(23.59 GiB), so parts of the mapped table could be evicted between runs; L2
tested this. Other work also ran on the host during L1
([appendix](PREREGISTRATION.md#appendix-2026-12-22-builds-files-and-clock-states-across-phases)),
and how much of the spread it caused is not identified. CPU threads changed
pp512 (648 tok/s with one, 1,914 with eight)
and not tg128. At 220 W, tg128 kept 0.853 of its 420 W rate, from two pairs
of runs (interval 0.17 to 1.54), too few to say more.
[Verdicts and caveats](PREREGISTRATION.md#l1-results-2026-12-05),
[report](analysis/l1_report_l1_20261205_004021.md),
[raw data](results/l1_20261205_004021/index.tsv).

<a id="l2-results"></a>

### L2: where the n-gram table is read from

L2 ran `llama-bench` six times for each of three ways of reading the table,
in balanced order, on eight vCPUs.

<a href="analysis/plot_l2_placement.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l2_placement_dark.png">
  <img alt="Dot plot of tg128 and pp512 for three ways of reading the n-gram table: copied into memory is fastest and steadiest. Numbers below." src="analysis/plot_l2_placement.png">
</picture>
</a>

<details><summary>Numbers in the figure (tok/s)</summary>

| how the table is read | tg128 mean | tg128 range | pp512 mean | pp512 range |
|---|---|---|---|---|
| Copied into process memory (`--load-mode none`) | 134.13 | 133.82 to 134.42 | 4,774.75 | 4,678.74 to 4,820.59 |
| Mapped, rows read on demand (`--lazy-mode on`; llama.cpp's default does this for a table this large) | 118.19 | 115.97 to 119.82 | 2,025.73 | 1,693.10 to 2,142.05 |
| Mapped, prefetched at load (`--lazy-mode off`) | 113.49 | 109.66 to 114.91 | 1,733.60 | 1,458.17 to 1,891.00 |

</details>

Copied into memory, the six tg128 runs were within 0.4 % of each other. In
pp512 the two mapped ways varied by 26.5 % (on demand) and 29.7 % (prefetched),
the copy by 3.0 %. The copy used about 12 GiB of resident memory.

Of L2's two predictions for L1's explanation, one held: the prefetched mapping
had by far the most major page faults (19,199 against 536 and 860), though the
on-demand mapping's per-batch prefetches (`MADV_WILLNEED`) start reads that
the fault count does not include. The other failed: the prefetched mapping's
tg128 spread, 4.8 %, was not more than twice the on-demand mapping's 3.3 %.
The runs used random tokens. Other work ran on the host during part of the
phase; without the three runs that span its timestamped part, the copy was
still fastest and steadiest, but which runs the other work affected is not
known. [Verdicts and caveats](PREREGISTRATION.md#l2-results-2026-12-05),
[report](analysis/l2_report_l2_20261205_012903.md).

<a id="l3-results"></a>

### L3: can other work share the host

L3 ran ten rounds of eight conditions: idle; CPU, memory-bandwidth or
test-suite load on three spare vCPUs; load on the benchmark's own vCPUs; and
the 1 s GPU sampler stopped.

<a href="analysis/plot_l3_interference.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l3_interference_dark.png">
  <img alt="Interval plot against idle, seven loads: tg128 within 1 % except under 8 workers on the benchmark's vCPUs; pp512 within 2 % only idle or under CPU load." src="analysis/plot_l3_interference.png">
</picture>
</a>

<details><summary>Numbers in the figure (change against idle, %)</summary>

| condition | tg128 | 90 % interval | within 1 %? | pp512 | 90 % interval | within 2 %? |
|---|---|---|---|---|---|---|
| N2, idle, second reference | 0.0 | −0.2 to +0.1 | yes | +0.1 | −0.2 to +0.4 | yes |
| C, 3 CPU workers, vCPUs 8–10 | 0.0 | −0.2 to +0.2 | yes | −0.2 | −0.5 to +0.2 | yes |
| M, memory bandwidth, vCPUs 8–10 | −0.7 | −0.8 to −0.5 | yes | −3.0 | −4.6 to −1.4 | not shown |
| R, this repository's tests, vCPUs 8–10 | −0.1 | −0.2 to 0.0 | yes | −1.5 | −2.9 to −0.2 | not shown |
| T0, GPU sampler stopped | −0.2 | −0.2 to −0.1 | yes | −1.3 | −2.4 to −0.2 | not shown |
| W, 20 % of vCPU 7 | 0.0 | −0.1 to +0.1 | yes | −4.4 | −6.0 to −2.6 | below |
| P, 8 CPU workers, vCPUs 0–7 | −8.9 | −9.3 to −8.6 | below | −11.7 | −13.8 to −9.5 | below |

</details>

tg128 stayed within 1 % of idle in every condition except eight CPU workers
on the benchmark's own vCPUs (−8.9 %). pp512 was not shown to stay within 2 %
under memory-bandwidth load, the test suite or a stopped sampler, mostly
because of single slow repetitions whose cause was not found. So later phases
were to run nothing else during a measurement and keep the sampler. What else
ran on the host during L3 is listed in the caveats, which leave out a shell
loop from another project (below) and a VS Code server update check in L3's
measured part
([appendix](PREREGISTRATION.md#appendix-2026-12-22-builds-files-and-clock-states-across-phases)).

Two shell loops ran anyway: one from another project through every phase from
L1 to D3, and one left behind by a review of this work during A2 and Phase D.
Each woke every 5 or 10 s to run `pgrep` and `sleep`. What they changed cannot
be told: no phase from L1 to D3 ran without the first, and none compared runs
with and without them
([erratum](PREREGISTRATION.md#erratum-two-shell-loops-ran-on-the-host-during-measurements-2026-12-07)).
[Verdicts and caveats](PREREGISTRATION.md#l3-results-2026-12-05),
[report](analysis/l3_report_l3_20261205_025955.md).

<details><summary>The slow pp512 repetitions, in run order</summary>

<a href="analysis/plot_l3_repetitions.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_l3_repetitions_dark.png">
  <img alt="Strip plot of every L3 pp512 repetition in run order: slow ones only under memory, test, sampler-off and own-vCPU loads. Numbers below." src="analysis/plot_l3_repetitions.png">
</picture>
</a>

| conditions | repetitions | below 4,372.7 tok/s | runs with one or more below | lowest |
|---|---|---|---|---|
| N, N2, C | 150 | 0 | 0 of 30 | 4,616 |
| M, R, T0 | 150 | 13 | 10 of 30 | 3,726 |
| W, P | 100 | 43 | 17 of 20 | 3,680 |

</details>

<a id="phase-a-results"></a>

### A: MTP speculative decoding by draft depth

Phase A ran llama-server on MT-Bench's first turns (40 prompts, responses up
to 512 tokens, thinking on) at draft depths 1 to 4 and without speculation, in
blocks. A block runs every setting once over the 40 prompts; in the
llama-server phases, one setting in one block is a run. The rate compared is
llama-server's decode rate over each response, not llama-bench's tg128, so it
is not comparable with L2's 134.13.

<a href="analysis/plot_a_depth.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_a_depth_dark.png">
  <img alt="Two panels by draft depth 1 to 4: every ratio above 1 and above its predicted range; acceptance falls from 0.80 to 0.32, below assumed. Numbers below." src="analysis/plot_a_depth.png">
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
prompts below 65,536 tokens ([H](#h-33778-and-the-draft-depth-on-new-prompts)).
[Verdicts and caveats](PREREGISTRATION.md#phase-a-results-2026-12-05),
[A2](PREREGISTRATION.md#phase-a2-results-2026-12-06),
[report](analysis/a_report_a_20261205_144004.md).

<a id="phase-b-results"></a>

### B: decode by context depth and K/V cache type

Phase B ran llama-bench's tg128 and pp512 with 16,384 to 131,072 tokens
already in the cache and the K/V cache in q8_0 or f16, in six rounds of random
order.

<a href="analysis/plot_b_depth.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/plot_b_depth_dark.png">
  <img alt="Two line panels, rate kept as the cache fills to 131,072 tokens: tg128 keeps 0.80 with f16, 0.48 with q8_0; pp512 about 0.67 with both. Numbers below." src="analysis/plot_b_depth.png">
</picture>
</a>

<details><summary>Numbers in the figure</summary>

| tokens in the cache | test | q8_0 kept | 95 % interval | f16 kept | 95 % interval |
|---|---|---|---|---|---|
| 16,384 | tg128 | 0.8730 | 0.8713 to 0.8747 | 0.9409 | 0.9386 to 0.9432 |
| 32,768 | tg128 | 0.7861 | 0.7837 to 0.7885 | 0.9187 | 0.9170 to 0.9204 |
| 65,536 | tg128 | 0.6498 | 0.6483 to 0.6514 | 0.8735 | 0.8711 to 0.8760 |
| 131,072 | tg128 | 0.4832 | 0.4820 to 0.4843 | 0.8032 | 0.8011 to 0.8053 |
| 16,384 | pp512 | 0.8157 | 0.8057 to 0.8258 | 0.8230 | 0.8200 to 0.8261 |
| 32,768 | pp512 | 0.8359 | 0.8326 to 0.8392 | 0.8440 | 0.8404 to 0.8477 |
| 65,536 | pp512 | 0.7735 | 0.7278 to 0.8221 | 0.7534 | 0.7329 to 0.7746 |
| 131,072 | pp512 | 0.6585 | 0.6537 to 0.6633 | 0.6738 | 0.6629 to 0.6848 |

</details>

At 131,072 tokens f16 decoded at 108.7 tok/s and q8_0 at 64.8. f16 was shown
more than 1 % faster from 16,384 tokens on, so later phases without
speculation use it once requests reach that length; phases with speculation
decide separately. At 131,072 tokens f16 peaked at 22,887 of the 24,123 MiB
CUDA reports, so a setting that adds anything on the card there may not fit.
At 65,536 and 131,072 tokens the gap includes a clock difference: during tg128
the power limit held q8_0's clock 2 and 5 % below its clock with an empty
cache, while f16's clock stayed at its empty-cache 2,040 MHz. The result is
for this build; a llama.cpp pull request merged on 2026-12-08, after this
build, [#33682](https://github.com/ggml-org/llama.cpp/pull/33682), gives q8_0
the kernel f16 already uses; its description puts q8_0 at "98% of f16 at 128k
on Ada/Ampere", a figure another user measured. 4897f0762, the build of Phases
N, P, Q and R, contains it; no phase here compared the two cache types on that
build, so the choice of f16 above rests on a274a3948 alone. Three of 63 runs crashed;
repeated, they ran cleanly.
[Verdicts and caveats](PREREGISTRATION.md#phase-b-results-2026-12-05),
[report](analysis/b_report_b_20261205_191636.md).

<a id="phase-d-results"></a>

### D: qwen3.6's speculation conditions, run on Qwen4

The [qwen3.6 repository](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090)
found several kinds of speculation slower than none on Qwen3.6-35B-A3B. Phase D
ran the same kinds on Qwen4, on Phase A's prompts and server, each against no
speculation in the same blocks. The host, build, quantisation, prompts and
measure differ from qwen3.6's, so only the direction is compared.

| setting | qwen3.6 | here, rate against no speculation |
|---|---|--:|
| `ngram-cache` | slower | 0.732 |
| `ngram-mod` | slower | 0.995 |
| Qwen3.5-0.8B as a draft model | slower | 0.512 |
| MTP depth 8 | slower once | 0.839 |
| MTP depth 7 | not run | 0.876 |
| `ngram-map-k4v` | not shown slower | 0.999 |
| MTP depth 4, thinking off | slower only before matching response length | 1.140 |
| MTP depth 2, one and four requests in flight | slower at eight only | 1.304, 1.139 |

The rates are decode rates, except in the last row, which is the server's
total rate while kept full, prompt processing included. No small Qwen4
exists, so the draft model is Qwen3.5-0.8B. `ngram-mod` drafted 1,757 tokens
over 118,181 steps and `ngram-map-k4v` 1,704 over 134,455: MT-Bench's first
turns gave these settings few matches, so this says nothing about code editing
or other repetitive text. Depth 7's 0.876 lay inside the
0.82 to 0.91 predicted from Phase A. At eight requests in flight, MTP at
depths 1 and 2 crashed in three blocks each, so under the crash rule they have
no ratio.
[Verdicts and caveats](PREREGISTRATION.md#phase-d-results-2026-12-07),
[D1](analysis/d_report_d1_20261206_191559.md),
[D2](analysis/d_report_d2_20261206_230950.md),
[D3](analysis/d_report_d3_20261207_020901.md).

### E: truncating MTP drafts with p_min

`--spec-draft-p-min P` ends an MTP draft at the first position where the head's
best guess has probability below P. Phase E ran depths 2, 4 and 8 with P at 0.3
and 0.75, against depths 1 and 2 without truncation, in ten blocks.

No truncated setting was faster than depth 1. At P 0.3 they ran at 0.94, 0.78
and 0.68 of its rate at depths 2, 4 and 8; at 0.75, at 0.77 to 0.79. At depth
2, truncation ran at 0.91 of no truncation at 0.3 and 0.76 at 0.75. Against
untruncated depth 2, the truncated depth-2 settings spent no longer drafting;
their extra time was in the rest of the step. Depth 2 at 0.75 gave the model
fewer tokens to check per step than depth 1 (1.86 against 2), yet took 2.4 ms
longer per step outside drafting. A performance model written before the run
had predicted depth 2 at 0.3 to be faster than depth 1. Phase F looked for
where the time goes.

E has verdicts only because the second no-speculation setting, `baseline-b`,
crashed with an Xid 109 in blocks 0 and 1, which under the crash rule excused
every other Xid 109 in the session. Without it, five settings, untruncated
depth 1 among them, would have counted as crashing and no prediction would
have been scored ([the crashes](#the-crashes)).
[Verdicts and caveats](PREREGISTRATION.md#phase-e-results-2026-12-07),
[report](analysis/d_report_e1_20261207_065552.md).

### F: CUDA graphs and truncated MTP drafts

llama.cpp builds a compute graph for each step and reuses the last one when
the step has the same shape. With CUDA graphs on, the backend records a
graph's kernel launches once and replays them. When the graph changes, it
launches the kernels one at a time until the shape has held for a step, then
records again. A truncated draft changes how many tokens the model checks from
step to step. Phase F ran no speculation, depth 1, depth 2 and depth 2 at P
0.3, each with CUDA graphs on and off, and the two depth-2 settings also with
graph reuse off, in ten blocks. In a short pilot, the truncated setting
dropped its recorded graph about 0.29 times per step and the others under
0.04 times.

The phase gives no registered verdict. Of 134 runs, 48 crashed, all with
speculation. The crash rule fixed before the run excuses these crashes only
if a run without speculation in the same session also had one; none did, so
seven of the eight speculative settings counted as crashing and neither
registered test was judged.

What was measured, over the blocks in which each setting counted: the
truncated setting rebuilt the model's graph on 0.295 of its steps, untruncated
depth 2 on 0.020. The truncated setting's extra time came to 4.95 ms for each
step on which it rebuilt the graph. With CUDA graphs off that fell to 1.46 ms,
which the analysis counts as llama.cpp rebuilding the graph. Untruncated depth
2 with graph reuse off took 1.91 ms more per step, for the rebuild and the
comparison with the recorded graph together; the analysis assigns the other
3.04 ms of the 4.95 ms (4.95 less 1.91) to launching the kernels one at a time
and recording the graph again. That 3.04 ms was not measured directly. With
CUDA graphs off, no speculation, depth 1 and depth 2 ran at 0.81 to 0.85 of
their rate. [Verdicts and
caveats](PREREGISTRATION.md#phase-f-results-2026-12-07),
[report](analysis/d_report_f1_20261207_163236.md).

<a id="phase-g-results"></a>

### G: MTP at long context

Phase G ran MTP at depths 1 and 2 and no speculation on prompts of about
1,024, 16,384, 65,536 and 113,664 tokens, in six blocks. The prompts came
from eight documents, four novels and four sets of llama.cpp source files.
Each was cut to the four lengths, always ending with the same passage and a
question about it. Requests were sent one at a time, with thinking on and
responses of up to 512 tokens. The registered longest prompt was 130,048
tokens, but with MTP the card had too little memory to spare at that
length and at 121,856, so the phase ran at 113,664. It was the first phase
run at stock clocks.

| prompt tokens | no speculation, rate kept against 1,024 | depth 1 against no speculation | depth 2 against no speculation |
|---|---|---|---|
| 1,024 | 1 | 1.3236 | 1.4096 |
| 16,384 | 0.9588 | 1.3248 | 1.4033 |
| 65,536 | 0.8919 | 1.3181 | 1.3884 |
| 113,664 | 0.8446 | 1.3107 | 1.3641 |

All 576 requests counted, and none crashed. The registered test asked whether
MTP's gain changes from 1,024 tokens to 65,536 and 113,664. No change was
shown at either depth: the gain at 65,536 or 113,664 tokens over the gain at
1,024 was 0.9677 to 0.9959, and each of the four 98.75 % intervals, which
together span 0.9273 to 1.0434, contained 1. A reading of llama.cpp's source
had predicted that the gain would shrink and that an MTP step would cost more,
in plain-token times, at long context. The step's cost was not shown to rise
either. Without speculation, decoding at 113,664 tokens kept 0.8446 of its
rate at 1,024; Phase B, on random tokens and with the offsets, kept 0.8735 of
its empty-cache rate at 65,536 and 0.8032 at 131,072, or 0.822 interpolated to
this length.

Depth 2's estimate was above depth 1's at every length, 1.0650 times at 1,024
and 1.0408 at 113,664. The rule fixed before the run keeps depth 1 for
requests of 65,536 tokens or more. Depth 1's lower bounds there, 1.2886 and
1.2687, were above the 1.01 the rule needs. Depth 1 was shown more than 2 %
slower than depth 2 at 65,536 only, and the switch to depth 2 needs both
lengths. At 65,536 tokens and above, neither depth 1 nor no speculation
crashed, 0 of 96 requests each. Phase J, on Qwen's MTP weights of 2026-12-07,
moved these requests to depth 2
([J](#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)).

MTP processed a prompt 1.091 to 1.098 times as long as no speculation from
16,384 tokens on. Counting that time, a request's wall time per generated
token was longer with MTP at 65,536 and 113,664 tokens. The book responses
stopped at 45 to 385 tokens, so the code responses, all 512 tokens long, show
it most plainly: at 113,664, 76.31 ms at depth 1 and 75.89 at depth 2, against
72.39 without speculation. Averaged over all requests the figures were 110.45,
113.06 and 105.87 ms; there the book responses, short and of different lengths
in each arm, weigh most, so that average does not order the two depths.

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](PREREGISTRATION.md#phase-g-results-2026-12-08),
[report](analysis/g_report_g1_20261208_110258.md),
[described](analysis/g_more_g1_20261208_110258.md),
[raw data](results/g1_20261208_110258).

### H: #33778 and the draft depth on new prompts

llama.cpp pull request #33778, merged upstream after the registered build,
changes how the MTP head normalises its hidden input: over the whole residual
of the model's four streams instead of per stream. The #33778 build is
a274a3948 with that change alone, cherry-picked from the pull request's merge
commit `0a069810e`. Phase H ran it beside the registered build, each with no
speculation and with MTP at depths 1 and 2, on 100 prompts this repository
had not used: 80 from dolly's eight kinds of instruction, 10 from GSM8K and
10 from HumanEval. The server and requests were Phase A's: one request at a
time, thinking on, responses of up to 512 tokens, six blocks. It ran at stock
clocks.

| | stock build | with #33778 |
|---|---|---|
| depth 1 against no speculation | 1.3073 | 1.3028 |
| depth 2 against no speculation | 1.3698 | 1.3857 |
| depth 1 against depth 2 | 0.9543 | 0.9402 |
| tokens a step, depth 1 (mean, described) | 1.824 | 1.815 |
| tokens a step, depth 2 (mean, described) | 2.251 | 2.278 |

All 3,600 requests counted, and none crashed. Without speculation the two
builds' ratio was 0.9996, and its 90 % interval, 0.9988 to 1.0003, lies
within 0.99 to 1.01. At depth 2, #33778 multiplied MTP's ratio to its own
build's baseline by 1.0116 (97.5 %: 1.0063 to 1.0169) and its tokens a step
by 1.0117. At depth 1 it multiplied tokens a step by 0.9949, and no change in
the ratio was shown (0.9966; 97.5 %: 0.9927 to 1.0005). In all 1,800 request
pairs the response was the same text on both builds (described, not judged):
on these prompts #33778 changed the tokens a step, not the text.

Depth 1 was shown more than 2 % slower than depth 2 on both builds, and
depth 2's lower bound was above 1.01 on both, so the rule fixed before the
run picks depth 2. Phase A, on MT-Bench's 40 first turns with the clock
offsets, chose depth 1: its estimate was 0.965 and its upper bound 0.983,
just above 0.98. Here, on 100 prompts, the stock build's estimate was 0.9543
and its upper bound 0.9667: the estimate is lower, and with 100 prompts in
place of 40 the bound lies closer to it. By kind of prompt (geometric means
of per-request ratios, described, not judged), depth 1 was below depth 2 on seven of ten kinds on
the stock build and on nine on the #33778 build, most on code and maths.

The two bounds are at different levels: Phase A's, 0.983, is one-sided 98.33 %
(Bonferroni over three depths), and Phase H's, 0.9667, one-sided 97.5 %. At
one-sided 97.5 % Phase A's bound would be 0.9814, still above 0.98.

Later phases use the #33778 build at depth 2 for one request at a time, with
thinking on, on prompts below 65,536 tokens. Requests of 65,536 tokens or more
kept Phase G's depth 1 until Phase J, and phases with thinking off or requests
in flight kept depth 1, as Phase E decided, until Phase R; those depths were
chosen on the stock build, and before Phase R no phase had run thinking off or
requests in flight at depth 1 on a build with #33778. Phase M kept depth 2 and
moved it to Qwen's MTP weights of 2026-12-07; the depth-1 settings stayed on
the earlier ones ([M](#m-the-mtp-head-of-2026-12-07)). Phase I kept depth 2
with responses of up to 2,048 tokens
([I](#i-mtp-depth-on-responses-of-up-to-2048-tokens)). Phase J moved requests
of 65,536 tokens or more to depth 2 on Qwen's MTP weights of 2026-12-07;
thinking off and requests in flight stayed at depth 1 on the earlier ones
([J](#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)). Phase
R later moved thinking off, and two and four requests in flight, to the new
file at depth 2 ([report](analysis/r_report_r1_20261227_091754.md)). Phases N,
P, Q and R ran upstream 4897f0762, which holds #33778; of these four, only R
changed a setting.

Two limits were described after the results. MTP's gain was smaller at the
prompts whose responses ran to the 512-token cap than at those that stopped
before it: 1.2756 against 1.3471 at depth 1 and 1.3001 against 1.4596 at depth
2 on the stock build. Depth 2's margin was smaller there too: depth 1 over
depth 2 was 0.9796 at the cap and 0.9195 before it on the stock build, and
0.9643 and 0.9083 on the #33778 build. The two sets are different prompts, so
this does not separate the part of a response being decoded from the kind of
prompt; they are also chosen by a length that speculation itself changes. This
run did not measure how the rates continue past 512 tokens; Phase I later did,
with the new file. The figures above are from this run alone
([described](PREREGISTRATION.md#phase-h-described-after-the-results-2026-12-09));
Phase M later ran its baseline and depths 1 and 2 on the #33778 build again,
on another day.

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](PREREGISTRATION.md#phase-h-results-2026-12-09),
[report](analysis/h_report_h1_20261209_021336.md),
[described](analysis/h_more_h1_20261209_021336.md),
[raw data](results/h1_20261209_021336).

### M: the MTP head of 2026-12-07

On 2026-12-07 Qwen published new weights for Qwen4-35B-A3B's MTP layer, and
unsloth published new GGUF files. Only the MTP layer differs. The new first
file of UD-IQ4_XS was built here from the old one: the bytes that hold the
layer's 30 tensors, and no other tensor, were replaced by the same range
fetched at unsloth's new revision, and the header is the same at both
revisions. The built file's sha256 is the one Hugging Face records for the new
revision's file, so the new file is the old one outside the MTP layer, byte
for byte ([record](docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json)). Phase M
ran both files on the #33778 build with Phase H's server, requests and 100
prompts: the old file without speculation and at depths 1 to 3, the new file
without speculation and at depths 1 to 5, in ten blocks. It ran at stock
clocks.

| depth | old file against no speculation | new file against no speculation | new head against old (98.33 %) | tokens a step, old file | tokens a step, new file |
|---|---|---|---|---|---|
| 1 | 1.3021 | 1.2849 | 0.9868 (0.9819 to 0.9917) | 1.815 | 1.793 |
| 2 | 1.3857 | 1.4338 | 1.0348 (1.0267 to 1.0428) | 2.278 | 2.368 |
| 3 | 1.3016 | 1.4523 | 1.1157 (1.1030 to 1.1286) | 2.466 | 2.785 |
| 4 | not run | 1.4399 | not run | not run | 3.085 |
| 5 | not run | 1.3938 | not run | not run | 3.303 |

Each file's ratios are to its own baseline. The old file's ratios and the
tokens a step are described, not judged; each of the new file's depths was
faster than no speculation, its 99 % interval above 1.01. The new head against
the old divides each new MTP arm's ratio to its baseline by the old arm's at
the same depth, prompt by prompt and block by block.

All 10,000 requests counted, and none crashed. Without speculation the two
files' ratio was 1.0003, its 90 % interval, 0.9994 to 1.0012, within 0.99 to
1.01, and the two baselines gave the same text for every prompt in every
block, so the known negative held. At depth 1 the new head ran at 0.9868 of
the old head's rate, 1.3 % slower, and was shown slower; at depths 2 and 3 it
ran at 1.0348 and 1.1157 times it and was shown faster.

Described, not judged: the new head's drafts were accepted less often than the
old head's at the first draft position and more often at every later one, at
each depth run with both heads, and the two heads gave the same text in all
3,000 request pairs.

Depth 3 had the highest estimate against no speculation, 1.4523, and depth 2
ran at 0.9873 of it. Phase A's rule takes the smallest depth not shown more
than 2 % slower than the one with the highest estimate. Depth 2's one-sided
upper bound against depth 3, 1.0026, is above 0.98, so depth 2 is not shown
more than 2 % slower and the rule chose it. Depth 1, at 0.8848 of depth 3, was
shown more than 2 % slower; depths 4 and 5, at 0.9915 and 0.9597, were not
shown more than 2 % slower either.

A post about the new weights, shared without a link, said that with them depth
2 is "the sweet spot" and that "3 or 4 are slower". On this card that is not
settled. Against depth 2, depth 3 ran at 1.0129, depth 4 at 1.0042 and depth 5
at 0.9721, and none was shown faster or slower (98.33 %: 0.9963 to 1.0297,
0.9785 to 1.0306 and 0.9398 to 1.0055); depth 2 did not have the highest
estimate. Weighted by tokens, depth 4 ran at 0.9755 of depth 2 (95 % bootstrap
over prompts: 0.9534 to 0.9971) and depth 2 had the highest figure
([estimator](#how-the-measurements-are-made)). unsloth's [page for the
model](https://unsloth.ai/docs/models/qwen4), last updated 2026-12-08, says
"Draft depth 2 is the recommended default" and "Depth 3 and 4 were slower than
depth 2".

unsloth's notes for the new files put the gain at draft positions 2 and 3: on
one B200 with UD-Q4_K_XL and three draft tokens, the share of steps accepting
positions 1, 2 and 3 went from 0.87, 0.49 and 0.16 to 0.85, 0.68 and 0.54.
Here at depth 3 it went from 0.804, 0.469 and 0.193 to 0.776, 0.574 and 0.432:
down 0.028 at position 1 and up 0.105 and 0.239 at positions 2 and 3, so
unsloth's account held as registered (position 1 within 0.03 either way,
positions 2 and 3 up by more than 0.03). These are means over requests of each
request's shares; unsloth's figures may be pooled over steps.

Both comparisons, with the post and with unsloth, rest on one RTX 3090 with
UD-IQ4_XS, Phase H's 100 prompts, responses of up to 512 tokens, greedy
decoding with thinking on, and one session.

By kind of prompt (geometric means of per-request ratios, described, not
judged), the new file's rate against no speculation on code and maths rose at
every depth from 1 to 5, from 1.3819 and 1.3715 at depth 1 to 1.9254 and
1.8574 at depth 5. On brainstorming, creative writing and general questions it
was highest at depth 2, 1.2562, 1.2619 and 1.2657, and fell to 1.0978, 1.0936
and 1.1066 at depth 5. Depth 3 over depth 2 was 1.1032 on code and 1.0748 on
maths, and 0.9781, 0.9801 and 0.9589 on those three kinds.

Described, not judged: the old file's baseline and depths 1 and 2 are Phase
H's arms, and against Phase H's run of each they ran at 0.9999, 0.9994 and
0.9999, each 95 % interval containing 1.

Predictions 1, 2, 4, 5 and 8 hit; in prediction 2, the old file's depths 1 and
2 round to Phase H's 1.30 and 1.39. Prediction 3 missed because depth 1's
ratio rounds to 1.28, not the 1.29 predicted; depths 2 and 3 were in their
ranges. Prediction 6 missed because depth 3 was not shown faster than depth 2.
Prediction 7 missed because the share accepting position 1 fell by 0.028,
within the 0.03 by which the account holds there, where the smoke test had
given a fall of 0.077; the account held at all three positions.

Later phases use the new file at depth 2, for one request at a time, with
thinking on, on prompts below 65,536 tokens, on the #33778 build: the new file
at depth 2 against the old file at depth 2 was 1.0348 (95 %: 1.0282 to
1.0413), not shown slower. Requests of 65,536 tokens or more, and phases with
thinking off or requests in flight, stayed on the old file at depth 1 after
Phase M, because at depth 1 the new head was shown slower, with the guard on
the old file's side, on these prompts; long prompts, thinking off and requests
in flight were not measured in Phase M. Phase I's registration was then
revised, before any measured Phase I data, to run on the new file. Phase J
later moved requests of 65,536 tokens or more to the new file at depth 2
([J](#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)). Phase
R later moved thinking off, and two and four requests in flight, to the new
file at depth 2 ([report](analysis/r_report_r1_20261227_091754.md)). Phases N,
P, Q and R ran upstream 4897f0762, which holds #33778; of these four, only R
changed a setting. Both files are kept on disk.

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](PREREGISTRATION.md#phase-m-results-2026-12-11),
[report](analysis/m_report_m1_20261210_164550.md), [raw
data](results/m1_20261210_164550).

### I: MTP depth on responses of up to 2,048 tokens

Phases H and M cut every response at 512 tokens. At 51 of the 100 prompts
every response of Phase H's #33778 build ran to that cap; these prompts are
the long set. Phase I let responses run to 2,048 tokens and read each one in
three windows, tokens 1 to 512, 513 to 1,024 and 1,025 to 2,048, from the
timings the server streams with each step. It ran Phase M's new file without
speculation and at depths 1 to 4 on Phase H's server and 100 prompts, one
request at a time, with thinking on, in six blocks, and depth 2 a second time
without streaming, as the known negative. It ran at stock clocks.

| depth | against no speculation (98.75 %) | depth 2 against it, the 100 prompts (96.67 %) | depth 2 against it, the long set (96.67 %) | tokens a step in windows 1, 2 and 3 |
|---|---|---|---|---|
| 1 | 1.2868 | 1.1184 (1.1032 to 1.1339) | 1.0872 (1.0661 to 1.1087) | 1.794, 1.691, 1.697 |
| 2 | 1.4392 | not compared | not compared | 2.371, 2.085, 2.108 |
| 3 | 1.4550 | 0.9892 (0.9762 to 1.0023) | 1.0145 (0.9979 to 1.0314) | 2.788, 2.399, 2.470 |
| 4 | 1.4393 | 0.9999 (0.9792 to 1.0211) | 1.0432 (1.0133 to 1.0740) | 3.091, 2.551, 2.449 |

All 3,600 requests counted, and none crashed. Streamed against not streamed,
depth 2 ran at 0.9989, its 90 % interval, 0.9981 to 0.9996, within 0.99 to
1.01, and the two gave the same text in all 600 request pairs, so the known
negative held. Over whole responses each depth was faster than no speculation,
its 98.75 % interval above 1.01; the tokens a step are described, not judged.

Question 1: depth 2 was not shown more than 2 % slower than depth 1, 3 or 4 on
either set with responses of up to 2,048 tokens, so no alternative passes and
depth 2 stays. Most responses stopped well before 2,048 tokens: only 156 to
168 of each arm's 600 reached 1,024 tokens, and 36 to 60 reached 2,048. Depth
2's one-sided upper bounds against depths 1, 3 and 4 were 1.1339, 1.0023 and
1.0211 over the 100 prompts and 1.1087, 1.0314 and 1.0740 over the long set,
each above 0.98. Depth 3 had the highest estimate against no speculation,
1.4550, and depth 2 ran at 0.9892 of it; over the long set depth 2's estimate
was above each alternative's. Depth 2: the depth question 1 gives, and it is
eligible.

In window 2 MTP's gain over no speculation, against the same responses' window
1, was 0.9951, 1.0007, 0.9902 and 0.9854 at depths 1 to 4, over the 21 to 24
prompts whose responses reached 1,024 tokens in enough blocks, and no fall or
rise was shown at any depth (99.38 %: 0.9783 to 1.0122, 0.9628 to 1.0401,
0.9262 to 1.0586 and 0.9159 to 1.0602). At depths 3 and 4 those intervals do
not exclude a fall of 7 and 8 %. Window 3 could not be judged: 6 to 8 prompts
reached 2,048 tokens in enough blocks, and a window needs 20. So the question
of how MTP's gain runs past 512 tokens was answered only up to 1,024 tokens,
and only on the prompts that ran that long; that is what Phase H's prompts
give.

On the first 512 tokens Phase M's verdicts recur: each depth faster than no
speculation and eligible, depth 1 more than 2 % slower than depth 3 and depths
2 and 4 not. Against Phase M's run, window 1 differed at depths 3 and 4, at
1.0019 and 1.0036 of Phase M's ratio, and no difference was shown at depths 1
and 2. The registration expected this most likely at depths 3 and 4: the step
that generates token 512 can add up to the depth's tokens to window 1, while
Phase M's server shortened its drafts near the cap; the session and streaming
could also cause it, and this run does not separate them.

Described, not judged: tokens a step and rates fell after window 1 at every
depth, and more at the deeper depths. At depth 2, tokens a step went from
2.371 in window 1 to 2.085 and 2.108, and at depth 4 from 3.091 to 2.551 and
2.449. Against depths 3 and 4, depth 2 ran at 0.9886 and 0.9954 in window 1,
1.0400 and 1.0791 in window 2 and 1.0268 and 1.0918 in window 3 (geometric
means of ratios over request pairs). These compare different requests: window
1 holds every response, windows 2 and 3 only the 156 to 168 and 36 to 60 of
each arm's 600 that ran that far, so the change is confounded with the kind of
prompt, as the registration says. On the 21 prompts at which depths 2 and 3
both reached 1,024 tokens in every block, depth 2 against depth 3 was 1.0385
in window 1 and 1.0400 in window 2, a change of 1.0014 (95 %: 0.9652 to
1.0390), and on the 23 at which depths 2 and 4 did, depth 2 against depth 4
was 1.0485 and 1.0791, a change of 1.0292 (95 %: 0.9862 to 1.0741); within the
same responses, those question 2 read, tokens a step in window 2 were 0.9909,
0.9932, 0.9800 and 0.9793 of window 1's at depths 1 to 4, each the ratio of
two means over those responses
([erratum](PREREGISTRATION.md#erratum-to-phase-is-results-what-the-windows-compare-2026-12-15)).

By kind of prompt (geometric means of per-request ratios, described, not
judged), on closed questions, code, maths and summarisation the rate against
no speculation rose at every depth from 1 to 4, from 1.3144, 1.3763, 1.3731
and 1.2956 at depth 1 to 1.5819, 1.8702, 1.8214 and 1.5301 at depth 4; on
brainstorming, classification, creative writing and general questions it was
highest at depth 2, 1.2686, 1.4347, 1.2725 and 1.2961; and on information
extraction and open questions at depth 3, 1.5450 and 1.3886.

Weighted by tokens (described, not judged), depths 1 to 4 ran at 1.2555,
1.3605, 1.3473 and 1.2954 of no speculation. In decode windows the card drew
352 W without speculation and 359 to 385 W with it (described).

Predictions 1, 2 and 4 hit. Prediction 3 missed because four of its ten
figures rounded 0.01 above their ranges: depth 1 over the baseline at 1.29,
depth 2 over the baseline at 1.44, depth 2 over depth 1 on the long set at
1.09 and depth 2 over depth 4 on the long set at 1.04. Prediction 5 was not
scored, since window 3 was not judged. Prediction 6 missed because window 1's
ratios rounded to 1.29, 1.44, 1.46 and 1.45, 0.01 above Phase M's at every
depth, and differed from Phase M's at depths 3 and 4.

Later phases keep the new file at depth 2, for one request at a time, with
thinking on, on prompts below 65,536 tokens, on the #33778 build; responses
past 2,048 tokens were not measured. Requests of 65,536 tokens or more, and
phases with thinking off or requests in flight, stayed on the old file at
depth 1, as Phase M decided; this run did not measure them. Phase J later
moved requests of 65,536 tokens or more to the new file at depth 2
([J](#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)). Phase
R later moved thinking off, and two and four requests in flight, to the new
file at depth 2 ([report](analysis/r_report_r1_20261227_091754.md)). Questions
2 and 3 change nothing. Phases N, P, Q and R ran upstream 4897f0762, which
holds #33778; of these four, only R changed a setting.

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](PREREGISTRATION.md#phase-i-results-2026-12-12),
[report](analysis/i_report_i1_20261212_075103.md), [raw
data](results/i1_20261212_075103).

### J: the old file at depth 1 against the new file at long context

Phase G kept MTP at depth 1 for requests of 65,536 tokens or more, and Phase M
kept these requests on the old file, because on short prompts the new MTP head
was shown slower than the old at depth 1, at 0.9868 of its rate. On short
prompts the old file at depth 1 had run at 0.9079 of the new file at depth 2,
the two compared directly (0.9081 as each file's ratio to its own baseline;
[erratum](PREREGISTRATION.md#erratum-to-phase-j-tokens-a-step-and-09081-2026-12-15)).
Phase J ran Phase G's eight documents at 65,536 and 113,664 tokens on the
#33778 build with Phase G's server and requests: no speculation, the old file
at depth 1 and the new file at depths 1, 2 and 3, one request at a time, with
thinking on and responses of up to 512 tokens, in six blocks, and the new file
at depth 2 a second time without streaming, as the known negative. Each
streamed response was read over its first k tokens, the fewest any streamed
arm generated for that prompt, so the streamed arms are compared over the same
number of tokens; the known negative compares whole responses. It ran at stock
clocks.

| setting | against no speculation, 65,536 (99.17 %) | against no speculation, 113,664 (99.17 %) | the old file at depth 1 against it, 65,536 (95 %) | the old file at depth 1 against it, 113,664 (95 %) | tokens a step, pooled, 65,536 and 113,664 |
|---|---|---|---|---|---|
| old file, depth 1 | 1.3131 | 1.3055 | not compared | not compared | 1.824, 1.824 |
| new file, depth 1 | 1.3151 | 1.2965 | not compared | not compared | 1.821, 1.808 |
| new file, depth 2 | 1.4546 | 1.4549 | 0.9027 (0.8736 to 0.9328) | 0.8973 (0.8654 to 0.9305) | 2.389, 2.380 |
| new file, depth 3 | 1.4778 | 1.4697 | 0.8885 (0.8520 to 0.9266) | 0.8883 (0.8524 to 0.9258) | 2.770, 2.797 |

All 576 requests counted, and none crashed. Streamed against not streamed, the
new file at depth 2 ran at 1.0000, its 90 % interval, 0.9983 to 1.0018, within
0.99 to 1.01, and the two gave the same text in all 96 request pairs, so the
known negative held. The old file at depth 1 and the new file at depths 2 and
3 were each faster than no speculation at both lengths, their 99.17 %
intervals above 1.01; the new file at depth 1 against no speculation and the
tokens a step are described, not judged.

For one request at a time whose requests reach 65,536 tokens or more, thinking
on, the setting moves from the old file at depth 1 to the new file at depth 2:
the old file at depth 1 was shown more than 2 % slower than it at both levels.
Every setting with thinking on and one request at a time runs on the new file;
the old file stays on disk for thinking off and requests in flight, which keep
the old file at depth 1 as Phase M decided. Phase R later moved thinking off,
and two and four requests in flight, to the new file at depth 2
([report](analysis/r_report_r1_20261227_091754.md)). The old file at depth 1's
one-sided upper bounds against depth 2 were 0.9328 and 0.9305 at 65,536 and
113,664 tokens, and against depth 3 0.9266 and 0.9258, each below 0.98. Depths
2 and 3 both passed; the choice between them, Phase A's form on point
estimates, was not tested. Taking each candidate at its smaller gain over the
old file at depth 1, depth 3's was the higher and depth 2's within 2 % of it,
so the form gave depth 2.

P crashes per attempt: 0 of 96 for the new file at depth 2, 0 of 96 without
speculation. The setting was measured at stock clocks, at 65,536 tokens and at
the top level the run was held to, 113,664, with responses of up to 512
tokens; it rests on the decode rate alone, and Phase G found MTP, counting the
prompt's time, took longer per generated token than no speculation at 65,536
and 113,664 tokens.

Question 2, beside the decision, changes nothing: the new file at depth 1
against the old at depth 1 was not shown either way at 65,536 and not shown
either way at 113,664. On Phase M's short prompts the new head at depth 1 had
been shown slower, at 0.9868; here it ran at 1.0015 and 0.9931 of the old
head's rate (97.50 %: 0.9811 to 1.0224 and 0.9782 to 1.0082). The depth-1
settings that remained after it, thinking off and requests in flight, stayed
on the old file at depth 1 until Phase R; this run did not measure them.

Described, not judged: the new file at depth 2 ran at 1.4546 and 1.4549 of no
speculation at 65,536 and 113,664 tokens, against 1.4338 on Phase M's short
prompts, and at depth 3 at 1.4778 and 1.4697. The old file at depth 1 ran at
1.3131 and 1.3055; against Phase G's run of it, on the stock build, it ran at
0.9969 and 0.9936 over whole responses, and the baseline at 0.9996 and 0.9985.
A prompt took 17.7 and 31.5 s on average without speculation and 19.3 and 34.5
to 34.6 s with MTP, and in decode windows the card drew 357 and 360 W without
speculation and 364 to 385 W with it.

Predictions 1, 2, 4 and 5 hit. Prediction 3 missed because six of its fourteen
figures lay outside their ranges, each on the side of the new file at depths 2
and 3, which ran faster against no speculation, and the old file at depth 1
slower against them, than the five scenarios gave; the scenarios take the
change with the prompt's length from Phase G's run of the old file on the
stock build. There, over whole responses, depth 2 fell from 1.3884 at 65,536
tokens to 1.3641 at 113,664; here, over whole responses, the new file at depth
2 fell from 1.4497 to 1.4487 (described, not judged).

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](PREREGISTRATION.md#phase-j-results-2026-12-13),
[report](analysis/j_report_j1_20261213_055404.md), [raw
data](results/j1_20261213_055404).

### K: the power limit, decode rate and board energy

Every phase before this one ran at the card's default power limit, 420 W, but
for L1's power block. Phase K ran no speculation and MTP at depths 1, 2 and 3,
on the new file and the #33778 build, at limits of 420, 350, 280, 250 and
220 W: Phase H's 100 prompts, one request at a time, thinking on, responses of
up to 512 tokens, in twenty blocks, four at each limit. It read the decode
rate and the board's energy per generated token, the energy of each arm's 100
requests from NVML's energy counter and from the integral of its power field,
and gave a verdict on energy only where the two readings gave the same one; a
window whose readings differed by more than 0.4 % was left out. It ran at
stock clocks. It was registered to change no setting.

Against no speculation at the same limit (the rate ratio, then the energy per
token ratio by the counter; 99.83 % intervals in the report):

| limit | depth 1, rate and energy | depth 2, rate and energy | depth 3, rate and energy |
|---|---|---|---|
| 420 W | 1.2867, 0.8023 | 1.4363, 0.7630 | 1.4534, 0.7918 |
| 350 W | 1.2837, 0.7953 | 1.4300, 0.7329 | 1.4418, 0.7367 |
| 280 W | 1.2824, 0.7982 | 1.4198, 0.7366 | 1.4321, 0.7415 |
| 250 W | 1.2853, 0.7967 | 1.4199, 0.7368 | 1.4312, 0.7424 |
| 220 W | 1.2829, 0.7982 | 1.4155, 0.7390 | 1.4275, 0.7446 |

All 8,000 requests counted, and none crashed. Each arm's rate in the last
block against the first, both at 420 W, stayed within 1 %, each 90 % interval
within 0.99 to 1.01 (estimates 0.9976 to 1.0041), so the known negative held.
At every limit every depth was faster than no speculation and took less energy
per token, depths 2 and 3 were faster than depth 1, and depth 3 against depth
2 was not shown faster or slower. Depths 2 and 3 took less energy per token
than depth 1 at every limit below 420 W; at 420 W that was not shown. Depth 3
against depth 2 on energy was not shown either way below 420 W, and at 420 W
the two readings disagreed, so there is no verdict. The rule fixed before the
run (question 2, one-sided 97.5 % at each limit, not corrected over the
limits) gave depth 2 on the rate and on the energy per token at every limit:
depth 2 holds under these caps too. Corrected over the 5 limits, one-sided
99.5 %, depth 1's lower bound against depth 2 on energy at 420 W would be
1.0164 by the counter and 1.0128 by field 186, both below 1 / 0.98, and the
rule would give depth 1 there.

Each arm against itself at 420 W in the same pass (the rate ratio, then the
energy per token ratio by the counter; 99.69 % intervals in the report):

| limit | no speculation, rate and energy | depth 1, rate and energy | depth 2, rate and energy | depth 3, rate and energy |
|---|---|---|---|---|
| 350 W | 0.9990, 0.9784 | 0.9967, 0.9709 | 0.9947, 0.9399 | 0.9910, 0.9103 |
| 280 W | 0.9725, 0.8110 | 0.9693, 0.8068 | 0.9614, 0.7830 | 0.9583, 0.7595 |
| 250 W | 0.9430, 0.7474 | 0.9420, 0.7421 | 0.9323, 0.7218 | 0.9286, 0.7008 |
| 220 W | 0.9003, 0.6898 | 0.8977, 0.6863 | 0.8873, 0.6682 | 0.8843, 0.6487 |

The rate was shown lower than at 420 W from 280 W down for no speculation and
depths 1 and 2, and from 350 W down for depth 3. The energy per token was
shown lower from 280 W down for every arm, and at 350 W for depths 2 and 3. At
220 W the arms kept 0.8843 to 0.9003 of their rate and took 0.6487 to 0.6898
of their energy per token by the counter. The limit of least energy per token
was 220 W, the lowest limit run, for every arm. At 350 W depths 2 and 3 took
less energy per token than at 420 W (0.9399 and 0.9103) while their rate was
shown less than 2 % lower (0.9947 and 0.9910, lower bounds 0.9867 and 0.9872);
depth 2's rate was not shown lower and depth 3's was. No decision follows:
later phases keep 420 W, and running them at a lower limit would need a phase
registered for it.

The energy figures are NVML's, the card's own counter and its power field,
with no external meter: they are read as ratios between arms and limits within
this run, and the joules are not calibrated. One session, on this card with
driver 610.43.02, at stock clocks, with 420 W the card's default limit; the
board's energy alone, not the CPU's, the memory's or the host's. One of the 80
windows, depth 1 at 350 W in one pass, had its counter 1.0045 of its integral
and was left out, so that arm's comparisons at 350 W rest on three passes. Its
counter reading was one of the middle two of that arm's four at 350 W and its
field-186 reading the lowest; kept, it would move the four counter estimates
it enters by at most 0.0009, and no verdict would change. Described, not
judged: in decode windows the card drew 353.4, 356.3, 369.4 and 382.9 W at
420 W for no speculation and depths 1, 2 and 3, and within 2 % of each lower
limit; its mean SM clock was 1919.4 to 1920.9 MHz at 420 W and 1518.7 to
1618.4 MHz at 220 W; each arm's text at a lower limit was its text at 420 W in
every pair; and the share of drafted tokens accepted did not change with the
limit.

Predictions 1, 2, 5, 6 and 7 hit. Prediction 3 missed on the one window
outside 0.4 %, and prediction 4 on one direction of 50: depth 2 was predicted
to take less energy per token than depth 1 at 420 W, which was not shown; 48
hit, and one, depth 3 against depth 2 at 420 W, was not scored, the readings
differing there.

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](PREREGISTRATION.md#phase-k-results-2026-12-15),
[report](analysis/k_report_k1_20261214_155230.md), [raw
data](results/k1_20261214_155230).

### N: Qwen4 against Qwen3.6 on one build

Every phase before this one measured Qwen4 alone. Phase N ran Qwen4's file and
Qwen3.6's, both unsloth's UD-IQ4_XS with the MTP layer inside, each without
speculation and with MTP at depths 2 and 3, on upstream llama.cpp at
4897f0762: Phase H's 100 prompts, one request at a time, thinking on,
streamed, responses of up to 2,048 tokens, six blocks, at stock clocks and
420 W. It was registered to change no setting.

All 3,600 requests counted, none crashed, and the known negative held. Qwen4's
file decoded at 0.7583 of Qwen3.6's rate without speculation (Q1) and 0.7223
at their settings, both depth 2 (Q3): slower at both. MTP's gain over the same
model without speculation was 1.5361 and 1.5638 for Qwen3.6 at depths 2 and 3,
1.4631 and 1.4595 for Qwen4; Qwen4's gain over Qwen3.6's at depth 2 was
0.9525, smaller (Q4). Pooled over tokens instead of per prompt: Q1 0.7547, Q3
0.6923, the gains at depth 2 1.5101 and 1.3854.

These are statements about these two files on this host and build: Qwen3.6's
file spends fewer bits on its routed experts (3.78 against 4.33 bits per
weight) and more on its attention. And each rate is over the model's own
responses: Qwen3.6's ran a median of 1,246, 1,268 and 1,436 tokens, Qwen4's
624, 639 and 590 tokens. Over the first k tokens of both, Q1 is 0.7565 and Q3
0.7178. Qwen3.6 decodes each token faster here, and its responses are longer.

Qwen3.6's code responses were cut at 2,048 tokens with no answer in 54, 54 and
48 of 60: the cap, not code written wrong. The 60 are 10 HumanEval prompts in
6 blocks, each answered with the same text in all of them: Qwen3.6 passed 1, 1
and 2 of the 10, Qwen4 all 10. Qwen3.6's MTP arms ran at the power cap in
2,952 of 2,967 and 3,114 of 3,115 decode samples, Qwen4's in 151 of 2,579 and
872 of 2,712 (described). Prediction 4, Qwen3.6's gain at depth 2 of 1.13 to
1.45, was wrong (1.5361). Prediction 5, Qwen4's gain over Qwen3.6's of 0.95 to
1.32, hit at the edge of its range (0.9525 rounds to 0.95). No setting
changes.

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](PREREGISTRATION.md#phase-n-results-2026-12-16),
[report](analysis/n_report_n1_20261216_103002.md), [raw
data](results/n1_20261216_103002).

### P: thinking off, and requests in flight, on Phase N's build

Phase P ran Qwen4's new file on Phase N's build, upstream llama.cpp at
4897f0762, without speculation and with MTP at depth 2: one request at a time
with thinking on and with thinking off, and two and four requests in flight
with thinking on, each slot keeping 16,384 tokens. Phase H's 100 prompts,
streamed, responses of up to 2,048 tokens, eight blocks, at stock clocks and
420 W. It was registered to change no setting.

All 6,400 requests counted, none crashed, and the known negative held. One
request at a time, depth 2 decoded 1.5037 times as fast as no speculation with
thinking off (T1) and 1.4567 with thinking on (T2); the gain with thinking off
was 1.0323 times the gain with thinking on, larger (T3). T3 compares two
gains, each over its own state's text, and thinking off's text was shorter. In
the rate while the server was full, depth 2 was 1.2252 times as fast at two in
flight (F1) and 1.1873 at four (F2); against the gain at one in flight, 1.3701
read over the whole arm-run, prompt processing and the gaps between requests
included, that is 0.8942 at two (F3) and 0.8665 at four (F4), smaller. Every
prediction scored was correct.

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
deviations](PREREGISTRATION.md#deviations-from-phase-ps-registration) list
each. No setting changed with this phase: the settings then for thinking off
and requests in flight, the old file at depth 1, were not run here. Phase R
later moved thinking off, and two and four requests in flight, to the new file
at depth 2 ([report](analysis/r_report_r1_20261227_091754.md)).

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](PREREGISTRATION.md#phase-p-results-2026-12-18),
[report](analysis/p_report_p1_20261218_092059.md), [raw
data](results/p1_20261218_092059).

### Q: MTP at the file's default sampling, on Phase N's build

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
tokens, a point estimate with no registered test; the rule was read per
prompt. The arms' responses differ: MTP's text was no speculation's at no more
than 2 of the 100 prompts in any arm (unregistered), and no response was
graded; 176 of the 6,400 gave no answer, all 2,048 tokens spent thinking. The
table's arms, and the no-speculation arm they are compared with, sent seed 42
with every prompt, so their blocks repeat the same draws: the intervals cover
timing and prompts, not another seed. Each prompt came after the same prompt
in every block, so every MTP arm's accepted drafts and rate, and any arm's
text that depends on the request before, are for the file's order of prompts;
the probe's test of that effect was uninformative by its own rule.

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
caveats](PREREGISTRATION.md#phase-q-results-2026-12-25),
[report](analysis/q_report_q1_20261224_162816.md), [raw
data](results/q1_20261224_162816).

### R: thinking off, and two and four requests in flight, at stock clocks

Of the MTP settings, Phase P had run only the new file at depth 2 with
thinking off and with requests in flight, and the recorded setting there was
the old file at depth 1, which no comparison at those conditions had chosen.
Phase R compared no speculation, the old file at depth 1 and the new file at
depths 1 and 2 at three conditions: thinking off with one request at a time,
and thinking on with two and with four in flight. Depth 3, llama.cpp's
default, and the old file at depth 2 were not run. It ran Phase N's build,
upstream llama.cpp at 4897f0762, at stock clocks and 420 W, on Phase H's 100
prompts, with temperature 0, responses of up to 2,048 tokens and eight
sub-blocks a condition. In flight, a ratio is of the servers' rates while they
were full.

| comparison | thinking off, one in flight | two in flight | four in flight |
|---|---|---|---|
| new file depth 2 over no speculation | 1.5053 (1.4538 to 1.5587) | 1.2229 (1.2148 to 1.2311) | 1.1855 (1.1729 to 1.1983) |
| new file depth 1 over no speculation | 1.3493 (1.3260 to 1.3731) | 1.1619 (1.1549 to 1.1690) | 1.1053 (1.0998 to 1.1108) |
| old file depth 1 over no speculation | 1.3616 (1.3399 to 1.3837) | 1.1750 (1.1724 to 1.1776) | 1.1155 (1.1054 to 1.1256) |
| old file depth 1 over new file depth 2 | 0.9045 (0.8897 to 0.9196) | 0.9610 (0.9561 to 0.9659) | 0.9395 (0.9356 to 0.9435) |
| new file depth 1 over new file depth 2 | 0.8964 (0.8824 to 0.9106) | 0.9520 (0.9471 to 0.9569) | 0.9316 (0.9253 to 0.9379) |
| new file depth 1 over old file depth 1 | 0.9910 (0.9866 to 0.9955) | 0.9892 (0.9848 to 0.9937) | 0.9902 (0.9835 to 0.9969) |

Intervals are 99.44 % against no speculation and 96.67 % between MTP arms.
With thinking off the figures are over 92 of the prompts: 8 on which some
request ended under 32 tokens are left out, as registered. In flight the
intervals are over sub-blocks, for these prompts sent in the file's order, and
a counted collapse (a response that fell into repetition) in an MTP arm
removes its sub-block from that arm's comparisons, so 10 of the 12 comparisons
in flight use 5 to 7 of the 8. With the removed sub-blocks kept in, no verdict
changes and no ratio moves by 0.003 or more.

**The new file at depth 2 is the setting at all three conditions**: both files
at depth 1 were shown more than 2 % slower than it. The new file at depth 1
was shown no more than 2 % slower than the old one, which the decision did not
read. Depth 2's gain over no speculation was within 0.003 of Phase P's:
1.5053, 1.2229 and 1.1855 here, 1.5037, 1.2252 and 1.1873 there.

All 9,600 requests counted, none crashed, and the known negative held. With
thinking off an MTP arm gave the same text as no speculation at only 18 to 20
of 100 prompts, and with two and four in flight an arm gave a prompt the same
text in every sub-block at only 0 to 4 of 100, so the rates compare different
text. The card held at most 21,391 MiB, with four in flight and a context of
65,536.

These settings are for temperature 0, prompts of Phase H's kind and responses
of up to 2,048 tokens. Numbers in flight other than one, two and four, and
thinking off with more than one request in flight, were not measured, and no
setting is recommended for them.

[report](analysis/r_report_r1_20261227_091754.md), [raw
data](results/r1_20261227_091754), [load
pilot](results/pilot/rload_20261227_065029).

## The crashes

In Phases A, A2, D and E, 18 to 26 % of runs (one setting over the 40 prompts
in one block) ended with an Xid 109 in the kernel log (a context-switch
timeout) while a prompt was being processed; in Phase F, 36 %
([counts](analysis/crash_summary_20261207.md)). Restarting llama-server always
recovered. In Phases A and A2 every Xid 109 was treated as a host fault. In
Phases D to F, a speculative setting that crashed in two or more blocks of a
session counted as crashing and was not judged, and its Xid 109s were excused
only if a run without speculation in the same session (in D3, at the same
number of requests in flight) also had one. Phase G replaced this rule; from G
on, a hang during prompt processing counts against no setting. Phase B, with
llama-bench, had three failures: one Xid 109 and two faults of another kind
(Xid 13 with 31 or 43).

A replay that sent only prompts, to a server without speculation and with one
generated token, reproduced the Xid 109 as a GPU hang within minutes; it never
produced the other two faults ([findings](docs/xid_findings.md)). The server
cuts a prompt into batches at the start of the last user message (token 24 for
every prompt here), at 4 + ub tokens before the end and at 4 tokens before the
end, where ub is the `-ub` setting (512 by default); llama.cpp then processes
each batch at most ub tokens at a time. At the default setting a prompt of n
tokens, up to 516, is cut into batches of 24, n − 28 and 4 tokens, so most of
it is in the middle batch.

- At the default `-ub`, 43 of 967 prompt requests crashed, all at prompts
  whose middle batch was 150 to 340 tokens; none of the 229 whose middle
  batch was 350 to 420 did, nor any of the 76 at 120 to 140.
- With `-ub 128`, 3 of 6,129 crashed, all at one 428-token prompt.
- With `CUDA_LAUNCH_BLOCKING=1`, 7 of 4,689 MT-Bench prompt requests
  crashed, all caught at the error check after llama.cpp's quantised
  matrix-multiply kernel (`launch_mul_mat_q`). This does not separate a
  defect in that kernel from a card driven past its margin.

A later replay alternated the clock offsets as booted with both at 0, which
restores the card's stock maximum clocks (2,130 MHz graphics, 9,751 MHz
memory). With the offsets, 44 of 821 prompt requests crashed; at 0, none of
9,147, although the card then ran hotter: its median busy temperatures, 79 and
80 °C, were above 66 °C, the highest it reached with the offsets. Which of the
two offsets matters is not known. Phases A to F ran with the offsets and at
the default `-ub`. Phase G ran at stock clocks and the default `-ub`, and none
of its 576 requests crashed, with prompts of up to 113,659 tokens. It ran no
arm with the offsets, and only one prompt, b4 at 113,664 (18 requests), was
processed in part as 150 to 340 tokens at once, the range in which the
replayed crashes came; its lack of crashes does not show that the offsets
caused them ([findings](docs/xid_findings.md#the-clock-offsets-2026-12-08)).

Phase H, also at stock clocks and the default `-ub`, had no crash in 3,600
requests on short prompts, 612 of them on the 17 prompts processed in part as
150 to 340 tokens at once; it ran no arm with the offsets either. Phase M, on
the same prompts, at stock clocks and the default `-ub`, had no crash in
10,000 requests, 1,700 of them on those 17 prompts, and ran no arm with the
offsets. Phase I, on the same prompts with responses of up to 2,048 tokens, at
stock clocks and the default `-ub`, had no crash in 3,600 requests, 612 of
them on those 17 prompts, and ran no arm with the offsets. Phase J, on Phase
G's documents at 65,536 and 113,664 tokens, at stock clocks and the default
`-ub`, had no crash in 576 requests, 36 of them on b4 at 113,664, the one
prompt processed in part as 150 to 340 tokens at once, and ran no arm with the
offsets. Phase K, on Phase H's prompts at power limits of 420 to 220 W, at
stock clocks and the default `-ub`, had no crash in 8,000 requests, 1,360 of
them on Phase H's 17 prompts with such a piece, and ran no arm with the
offsets. Phases N, P, Q and R, on Phase H's prompts on upstream 4897f0762, at
stock clocks and the default `-ub`, had no crash in 3,600, 6,400, 6,400 and
9,600 requests and ran no arm with the offsets. Of these, 1,600 of Phase P's
ran MTP at depth 2 with two or four requests in flight, and 4,800 of Phase R's
ran MTP at depth 1 or 2 with two or four. On that build, which prompts were
processed in part as 150 to 340 tokens at once was not counted.

## What these results do not cover

- One card on one host, overclocked as described above in every phase but G,
  H, M, I, J, K, N, P, Q and R.
- Energy only in Phase K, and only the board's: read from NVML's counter and
  power field with no external meter, so its figures are ratios within one
  session, not calibrated joules, and the CPU, the memory and the rest of the
  host are not in them. A ratio across limits rests on the counter's error not
  changing with the limit, which nothing here tests. No limit below 220 W was
  run.
- The card's memory temperature. Every reading of it that the llama-server
  runs tried failed (`OSError: [Errno 22]`), in all 17 of them, so how hot the
  GDDR6X ran is not known. In all 17 llama-server runs, nvidia-smi's software
  thermal slowdown flag stood in telemetry samples, and its hardware thermal
  slowdown flag in 4 samples of Phases D2, E and P, all while requests ran and
  with no drop in the SM clock sampled there. Counting the requests the
  records hold (requests a crash cut off are not among them), the software
  flag stood while they ran in 3 samples of Phase A's run, 14 of D1's, 7 of
  E's, 10 of F's, 5 of G's, 31 of J's, 183 of M's, 209 of N's (178 of them in
  Qwen3.6's arms), 10 of P's and 2 of Q's, and in none of A2's, D2's, D3's,
  H's, I's, K's and R's. Samples under either flag were at most 3.9 % of an
  arm's samples while those requests ran; in each arm their mean SM clock was
  no more than 1.5 % below that of its other samples, and single ones up to
  3.1 % below. The software flag also stood in 35 samples between a crashed
  arm-run's last answered request and its Xid, in Phases A to F (A 5, A2 4, D1
  5, D2 3, D3 4, E 2 and F 12). Which temperature raised either flag was not
  recorded (unregistered).
- Two llama.cpp commits: `a274a3948`, on its own and, from Phase H, with
  #33778 cherry-picked, in every phase up to K; and upstream `4897f0762`,
  which holds #33778 and #33702, in Phases N, P, Q and R. One quantisation
  name for the measured models, UD-IQ4_XS: Qwen4's file, from Phase M also
  with the MTP layer of 2026-12-07, and in Phase N Qwen3.6's, whose recipe
  differs (D1's separate draft model, Qwen3.5-0.8B, was Q8_0).
- Other work on the host. A shell loop from another project ran through Phases
  L1 to D3, L1 ran while a session's tool calls and subagents ran, and L2
  while a code review, file edits, a new worktree, a report script and two
  commits ran; the
  [appendix](PREREGISTRATION.md#appendix-2026-12-22-builds-files-and-clock-states-across-phases)
  and the phases' errata give what else ran.
- MT-Bench's 40 first turns, short English prompts, in Phases A and D to F,
  eight documents with one question each in Phases G and J, and 100 prompts
  from dolly, GSM8K and HumanEval in Phases H, M, I, K, N, P, Q and R;
  responses up to 512 tokens, and up to 2,048 in Phases I, N, P, Q and R;
  thinking on, but off in Phase D2, in two of Phase P's arms and in four of
  Phase R's; greedy decoding, Phase Q's apart.
- Mostly one request at a time. Phase D3 ran four and eight requests in flight
  with the old file on a274a3948, Phase P two and four with the new file at
  depth 2 on 4897f0762, and Phase R two and four with the old file at depth 1
  and the new file at depths 1 and 2 on the same build, each slot with its own
  16,384 tokens and no arm passing `-kvu`. Phase R chose the new file at depth
  2 for two and for four requests in flight and gives no setting for other
  numbers in flight, or for thinking off above one request in flight, which it
  did not measure; at eight, MTP crashed in Phase D3 and has no ratio.
- Each phase's comparisons ran in one session. Phase A was repeated whole, as
  A2, a day later; Phase P's T2 ran Phase N's Qwen4 comparison at depth 2
  again two days later, on the same build, file and 100 prompts (T2 is read
  over 92 of them), in a square with six other arms, and Phase R ran Phase P's
  depth-2 comparisons with thinking off and with two and four requests in
  flight again nine days later, on the same build, file and prompts, in a
  square with six other arms. Other comparisons set the figures of two
  sessions side by side, among them Phase D2's thinking-off ratios beside
  Phase A's with thinking on, Phase G's retention at long context beside Phase
  B's, Phase H's depths beside Phase A's, Phase M's old-file arms beside Phase
  H's run of them, Phase I's first 512 tokens beside Phase M's run, Phase J's
  baseline and old file at depth 1 beside Phase G's runs of them, on another
  build, and Phase J's long-context figures beside Phase M's on short prompts.
- Long prompts only in Phases G and J: four novels and four sets of llama.cpp
  source files, up to 113,659 tokens, with an f16 K/V cache, MTP at depths 1
  and 2 in Phase G and, in Phase J, the old file at depth 1 and the new file
  at depths 1 to 3. Phase B filled the cache to 131,072 tokens with
  llama-bench's random tokens.
- Responses of one length. Within a response MTP was fastest at the start: in
  Phase I, over the same responses of 512 tokens or more, tokens 257 to 512
  ran at 0.9702, 0.9306, 0.9260 and 0.8998 of the rate over tokens 2 to 64 at
  depths 1 to 4, and at 1.0001 without speculation (each rate pooled over
  those responses). So a setting whose responses stop sooner, or a set of
  prompts with shorter responses, shows a larger gain: in Phase M, on the
  prompts at which every response of a depth and of no speculation ran to 512
  tokens, the new file ran at 1.2518, 1.3552, 1.3386, 1.3023 and 1.2417 times
  the rate without speculation at depths 1 to 5, and on the other prompts at
  1.3203, 1.5279, 1.5863, 1.5920 and 1.5644. Phases M and K do not separate
  the position in a response from the kind of prompt.
- Requests that share a prompt prefix. Every server ran with the prompt cache
  off (`--no-cache-prompt`) and no request reused a cached prompt, so every
  request processed its whole prompt. On those terms, in Phase J the new file
  at depth 2 took 21.68 s a request on average at 65,536 tokens against
  21.15 s without speculation, and 37.19 s against 35.27 s at 113,664: MTP
  made the prompt 1.09 and 1.10 times as long, and its faster decoding makes
  up for that only in responses of about 580 and 1,050 tokens or more, which
  were not run.
- Other prompts. Phase A2 ran Phase A's 40 prompts again, and their per-prompt
  ratios correlate at 0.9998 over the 160 pairs of depth and prompt, so A2
  repeats the timing, not the prompts. Phases H, M, I, K, N, P, Q and R ran
  the same 100 prompts and Phases G and J the same eight documents; no set was
  held out to test a depth chosen on them, and the choice follows the mix: on
  Phase M's prompts code and maths ran fastest at depth 5 and brainstorming,
  creative writing and general questions at depth 2.
- Runs that crashed and ran again. In Phases A to F an arm-run that crashed
  was discarded whole and run again after the last block: 123 of 432
  speculative arm-runs and 25 of 143 without speculation crashed, and 3 of
  Phase A's 33 complete cells and 20 of Phase F's 86 were answered by such a
  run. The prompts a crashed arm-run had answered ran at 0.9945 to 1.0008 of
  its rerun's rate on the same prompts, by phase (geometric means over
  requests); a cell with no complete arm-run was left out. With the clock
  offsets a setting did not always repeat its own text: 67 of 14,800 requests
  in Phases A to F, one at a time, differed from their setting's most common
  text for the prompt, and none of 26,352 at stock clocks in Phases G to K.
  The prompt sets differ, so this does not attribute the difference to the
  offsets.
- What llama.cpp has found or changed since the builds here; the state of each
  issue and pull request on 2026-12-26 is in [the table
  below](#upstream-llamacpp). Issue
  [#25618](https://github.com/ggml-org/llama.cpp/issues/25618) reports that
  greedy output with speculation differs from greedy output without it on
  quantised models; a comment of 2026-10-27 traces it on CUDA to the
  matrix-vector kernel summing in another order for one token than for a
  verification batch, and to flash attention running another kernel. Pull
  request [#32081](https://github.com/ggml-org/llama.cpp/pull/32081) is an
  opt-in batch-invariant mode. Issue
  [#34210](https://github.com/ggml-org/llama.cpp/issues/34210) reports that
  MTP's output depends on whether the server has already answered a request;
  every measured request here came after the server's warm-up. A diagnostic
  probe run before Phase Q's registration tested whether output depends on
  what the server had answered before; its readings were uninformative by the
  rule written before it ran, so whether another order of prompts would change
  Phase Q's MTP figures is not known: they are for the file's order ([Phase
  Q](#q-mtp-at-the-files-default-sampling-on-phase-ns-build)). Pull request
  [#33702](https://github.com/ggml-org/llama.cpp/pull/33702) says that with
  MTP on Qwen4-35B-A3B's prompt processing is 9 to 10 % slower and shortens
  it. It is not in a274a3948 or the #33778 build, so Phase G's and Phase J's
  end-to-end results were reached without it; it is in 4897f0762, the build of
  Phases N, P, Q and R, which do not compare prompt processing across builds.
  Issue [#33673](https://github.com/ggml-org/llama.cpp/issues/33673) reports
  an illegal memory access under CUDA with MTP at depth 2 or more, first with
  two slots active and, in later comments, with one. The crashes here had
  another signature, an Xid 109 while a prompt was processed, all with the
  clock offsets: with one slot, with and without speculation, and in Phase D3
  also with eight slots with MTP at depths 1 and 2 and with four without
  speculation. Phases P and R, at stock clocks on 4897f0762, ran MTP at depth
  2 with two and four slots for 1,600 requests each without a crash, which
  does not show #33673 absent. Issue
  [#35474](https://github.com/ggml-org/llama.cpp/issues/35474), opened
  2026-12-22, reports that with MTP on this architecture the request after one
  that generated no tokens, or very few, can abort the server. It was reported
  with Qwen3.8-Flash-Next on a later build, and comments point to pull request
  [#33921](https://github.com/ggml-org/llama.cpp/pull/33921), which is not
  merged, as the fix. It has not been tested here.
- Thinking off beyond Phases D2, P and R, and other drafters. The depth chosen
  holds at temperature 0: for one request at a time with thinking on and the
  prompts named above and, from Phase R, for thinking off with one request in
  flight and for thinking on with two and four, on Phase H's prompts with
  responses of up to 2,048 tokens. At the file's default sampling it was
  tested with thinking on and one request at a time, on Phase H's 100 prompts
  alone (Phase Q), where neither depth 1 nor depth 3 was shown more than 2 %
  faster. Thinking off was measured, one request at a time, with the old file
  at depths 1, 2 and 4 on a274a3948 with MT-Bench's prompts (Phase D2), with
  the new file at depth 2 alone on 4897f0762 with Phase H's prompts ([Phase
  P](#p-thinking-off-and-requests-in-flight-on-phase-ns-build)), and on the
  same build and prompts with the old file at depth 1 and the new file at
  depths 1 and 2 (Phase R). DFlash2 drafters for Qwen4-35B-A3B, which pull
  request [#33695](https://github.com/ggml-org/llama.cpp/pull/33695) changed
  upstream on 2026-12-16, after every build here, were not tested.
- Figures at stock clocks. The figures show Phases L2, L3, A and B only, all
  run with the clock offsets; in Phase A's, "chosen" marks Phase A's choice of
  depth 1, which Phase H replaced with depth 2 for one request at a time with
  thinking on, and Phase R for thinking off and for two and four requests in
  flight.
- Bare metal. Every measurement ran in a virtual machine (a KVM guest with 12
  vCPUs); how the host scheduled the vCPUs, and which cores they ran on, was
  not recorded.

## Upstream llama.cpp

As `gh api` gave each issue and pull request on 2026-12-26, with dates in
UTC+8 ([record](docs/upstream_status.json), which `analysis/disclosures.py
--upstream` writes). a274a3948 is the build of Phases L1 to H; the #33778
build, that commit with #33778 cherry-picked, the build of Phases H to K; and
4897f0762 the upstream build of Phases N, P, Q and R. Whether a build holds a
merged pull request is `git merge-base --is-ancestor` of its merge commit, or
GitHub's compare API for a merge commit the clone does not hold; an issue is
in no build. The preregistration's appendix of 2026-12-22 names the reading of
that day, which is in the record's git history.

| issue or pull request | what it reports or changes | state | in a274a3948 | in the #33778 build | in 4897f0762 |
|---|---|---|---|---|---|
| issue [#25618](https://github.com/ggml-org/llama.cpp/issues/25618) | greedy output with speculation differs from greedy output without it on quantised models | open | – | – | – |
| pull request [#32081](https://github.com/ggml-org/llama.cpp/pull/32081) | an opt-in batch-invariant mode | open, a draft | no | no | no |
| issue [#34210](https://github.com/ggml-org/llama.cpp/issues/34210) | MTP's output depends on whether the server has already answered a request | open | – | – | – |
| pull request [#34213](https://github.com/ggml-org/llama.cpp/pull/34213) | resets MTP's pending hidden row for a new sequence, for #34210 | open | no | no | no |
| pull request [#33702](https://github.com/ggml-org/llama.cpp/pull/33702) | MTP's input projection as one product; says prompt processing with MTP is 9 to 10 % slower without it | merged 2026-12-05 | no | no | yes |
| pull request [#33778](https://github.com/ggml-org/llama.cpp/pull/33778) | the MTP head normalises its input over the whole residual | merged 2026-12-05 | no | cherry-picked | yes |
| pull request [#33682](https://github.com/ggml-org/llama.cpp/pull/33682) | a q8_0 K/V cache takes the sparse flash-attention decode kernel an f16 cache already took | merged 2026-12-08 | no | no | yes |
| issue [#33673](https://github.com/ggml-org/llama.cpp/issues/33673) | an illegal memory access under CUDA with MTP at depth 2 or more | open | – | – | – |
| issue [#35474](https://github.com/ggml-org/llama.cpp/issues/35474) | with MTP, the request after one that generated no or very few tokens can abort the server | open | – | – | – |
| pull request [#33921](https://github.com/ggml-org/llama.cpp/pull/33921) | checks graph leafs when the graph allocator decides to reallocate, for #35474 | open | no | no | no |
| pull request [#33695](https://github.com/ggml-org/llama.cpp/pull/33695) | DFlash2 drafters for Qwen4-35B-A3B get the input they were trained on | merged 2026-12-16 | no | no | no |
| issue [#34920](https://github.com/ggml-org/llama.cpp/issues/34920) | Qwen4 collapses into a repeated character with four slots and a unified cache (`-kvu`) | open | – | – | – |
| issue [#34922](https://github.com/ggml-org/llama.cpp/issues/34922) | one slot's decode slows while another processes a long prompt | open | – | – | – |
| issue [#30368](https://github.com/ggml-org/llama.cpp/issues/30368) | MTP with a unified cache and more than one slot fails on Metal | closed 2026-12-20, not planned | – | – | – |

## How the measurements are made

Each phase is written into [PREREGISTRATION.md](PREREGISTRATION.md) and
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
[`docs/registration_order.json`](docs/registration_order.json)):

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

Phase A's registration was revised after its pilot and before its run, so a
change made before a run can still follow what a pilot showed; each addendum,
revision and erratum in PREREGISTRATION.md carries its date in its heading.

Each of the 17 llama-server runs' manifests records the harness commit it ran
from and `dirty: True`. The flag is `git status --porcelain` not empty, which
a file git does not track sets as much as a changed one, so it does not by
itself say a tracked file differed; in 17 of the 17 the runner's recorded
sha256 is that of `bench/retest_runner.py` at the recorded commit (in the
record above).

**Server.** Each setting ran its own llama-server, pinned to vCPUs 0 to 7 with
8 threads, every layer on the card, flash attention on, the n-gram table
copied into process memory (`--load-mode none`; Qwen3.6's file, in Phase N,
has none), one slot, the prompt cache off (`--no-cache-prompt`) and the K/V
cache in q8_0 with a context of 16,384 tokens; in Phases G and J the K/V cache
was f16 and the context 114,688 tokens, in Phase D3 the settings with 4 and 8
requests in flight had 4 and 8 slots over 65,536 and 131,072 tokens, and in
Phases P and R those with 2 and 4 had 2 and 4 slots over 32,768 and 65,536
tokens. These are the command lines each arm-run's file records. The requests,
from `bench/retest_runner.py`, used temperature 0 and seed 42, Phase Q's
apart, which used the model file's default sampling (temperature 1.0, top_k
20, top_p 0.95, min_p 0.05) with seed 42, seed 43 in its second arm without
speculation and temperature 0 in one arm at depth 2; and the chat template's
default for thinking, which for Qwen4 sets the reasoning effort to high
("Reasoning effort is set to high." in each Qwen4 server log's example format;
Qwen3.6's template, in Phase N, writes no such line), unless a phase turned
thinking off; each server answered a short warm-up, one request for each
request in flight, before its measured ones. llama-server's context
checkpoints, on by default (up to 32 a slot), were on in every server; in
Phase Q each measured request, while its prompt was processed, copied the
recurrent state to host memory two or three times (63 MiB a copy without
speculation, 66 to 70 with MTP), inside its prompt time.

**Estimator.** The rate compared is llama-server's decode rate over each
response: the tokens it generated over its decode time, prompt processing left
out. A ratio between two settings, such as "1.4338 times as fast", is the
geometric mean over prompts of each prompt's mean, over blocks, of the ratio
of the two settings' rates in the same block, so every prompt weighs the same
whatever the length of its responses. Weighted by tokens instead, as all
tokens generated over all decode time, every MTP gain over no speculation in
Phases M and I is lower, and more so at the deeper depths: in Phase M, the new
file ran at 1.2701, 1.3930, 1.3896, 1.3589 and 1.2978 times the rate without
speculation at depths 1 to 5, against the 1.2849, 1.4338, 1.4523, 1.4399 and
1.3938 of the per-prompt measure, and in Phase I at 1.2555, 1.3605, 1.3473 and
1.2954 at depths 1 to 4, against 1.2868, 1.4392, 1.4550 and 1.4393. So is
every one of Phase Q's, at the model file's default sampling: weighted by
tokens (unregistered), 1.2732, 1.3422, 1.2951, 1.3771 and 1.3408 with greedy
drafts at depths 1, 2 and 3 and probabilistic ones at depths 2 and 3, against
1.3111, 1.4257, 1.4095, 1.4462 and 1.4356 per prompt. Weighted by tokens,
probabilistic drafts at depth 2 ran at 1.0260 of greedy ones there
(unregistered), a point estimate past the 2 % by which Phase Q's rule asks
another setting to be shown faster, with no interval or test; per prompt, as
the rule was registered and read, that ratio was 1.0144 and was not shown past
it. At depth 3 the ratio was 1.0353 weighted by tokens against 1.0185 per
prompt, and there the rule's comparison is with greedy drafts at depth 2.
Weighted by tokens, depth 4 in Phase M ran at 0.9755 of depth 2 (95 %
bootstrap over prompts: 0.9534 to 0.9971), where the per-prompt figure,
1.0042, separated neither; depth 2 has the highest figure weighted by tokens
in Phases M and I, so the depth chosen is the same by either measure. The
registrations fixed the per-prompt measure for llama-server with one request
at a time; where the README gives a ratio of two settings' decode rates from
llama-server by another measure, it says so: weighted by tokens, pooled over
tokens, per request or per request pair. For Phase P's F1 to F4, Phase R's
comparisons with two and four requests in flight, and the last row of Phase
D's table, its figure at one request in flight included, the unit is the
arm-run: the measure is the server's rate while it was full, and the ratio of
two settings' rates is averaged over blocks.

**Intervals.** An interval of a ratio over prompts comes from two terms: how
the ratio varies between prompts, read as a sample of prompts like them, and
how it varies between blocks. The intervals with requests in flight, Phase
D3's, Phase P's F1 to F4 and Phase R's, are over blocks alone, the arm-run the
unit, and hold for the prompts that ran, in the file's order. In each of the
31 comparisons of an MTP depth with no speculation in Phases H, M, I and K
(each power limit apart), the prompt term was at least 92 % of the squared
standard error, so "not shown" says the ratio could differ on other prompts of
the kind, and with the prompts held fixed an interval would be far narrower.
Each phase corrects its intervals for the comparisons within one question
(Bonferroni within a family, and Holm's method in Phase Q's family R) and not
across questions or phases, which is why the levels the README gives differ.
In Phase Q, no speculation and the five MTP arms at the file's temperature,
the arms its G, R and D compare, sent seed 42 with every prompt, so their
blocks repeat the same draws, and those intervals cover timing and prompts,
not another seed.

## How to recompute

Clone the whole history, not a shallow copy or an archive: the reports of
Phases G and J check that each load pilot's commit is an ancestor of its
run's, and without the history they read the answers recorded in
[`docs/pilot_ancestry.json`](docs/pilot_ancestry.json) and say so when a pair
is not there; the order of registrations and runs is checked against the
history only in a full clone.

The analysis and the tests use the standard library alone and run here with
Python 3.13, except `analysis/plot.py`, `analysis/e_predictions.py` and
`analysis/g_more.py`, which need the packages in
[`requirements.txt`](requirements.txt); `analysis/g_more.py` also reads the
model's first GGUF file and the llama.cpp clone's gguf-py. The scripts that
read the model files' headers, `analysis/diag/mtp_verify.py`,
`analysis/diag/n_files.py` and `analysis/diag/p_rows.py`, import the llama.cpp
clone's gguf-py, and `analysis/diag/n_files.py` also jinja2. Each committed
report is its script's output from the run's committed files, and
`tests/test_reports.py` regenerates every one from any directory and compares
it byte for byte. A report notes when `bench/retest_runner.py` in the tree is
not the one the run used; those note lines are expected for runs older than
the tree.

| report | command |
|---|---|
| [`l1_report_l1_20261205_004021.md`](analysis/l1_report_l1_20261205_004021.md) | `python3 analysis/l1_report.py results/l1_20261205_004021` |
| [`l2_report_l2_20261205_012903.md`](analysis/l2_report_l2_20261205_012903.md) | `python3 analysis/l2_report.py results/l2_20261205_012903` |
| [`l3_report_l3_20261205_025955.md`](analysis/l3_report_l3_20261205_025955.md) | `python3 analysis/l3_report.py results/l3_20261205_025955` |
| [`l3_dips_l3_20261205_025955.md`](analysis/l3_dips_l3_20261205_025955.md) | `python3 analysis/l3_dips.py results/l3_20261205_025955` |
| [`a_report_a_20261205_144004.md`](analysis/a_report_a_20261205_144004.md) | `python3 analysis/a_report.py results/a_20261205_144004` |
| [`a_report_a2_20261206_172812.md`](analysis/a_report_a2_20261206_172812.md) | `python3 analysis/a_report.py results/a2_20261206_172812 results/a_20261205_144004` |
| [`a_extra_a_20261205_144004.md`](analysis/a_extra_a_20261205_144004.md) | `python3 analysis/a_extra.py results/a_20261205_144004` |
| [`a_more_a_20261205_144004.md`](analysis/a_more_a_20261205_144004.md) | `python3 analysis/a_more.py results/a_20261205_144004` |
| [`a_predictions_output.md`](analysis/a_predictions_output.md) | `python3 analysis/a_predictions.py` |
| [`b_report_b_20261205_191636.md`](analysis/b_report_b_20261205_191636.md) | `python3 analysis/b_report.py results/b_20261205_191636` |
| [`b_extra_b_20261205_191636.md`](analysis/b_extra_b_20261205_191636.md) | `python3 analysis/b_extra.py results/b_20261205_191636` |
| [`d_report_d1_20261206_191559.md`](analysis/d_report_d1_20261206_191559.md) | `python3 analysis/d_report.py results/d1_20261206_191559` |
| [`d_report_d2_20261206_230950.md`](analysis/d_report_d2_20261206_230950.md) | `python3 analysis/d_report.py results/d2_20261206_230950` |
| [`d_report_d3_20261207_020901.md`](analysis/d_report_d3_20261207_020901.md) | `python3 analysis/d_report.py results/d3_20261207_020901` |
| [`d_report_e1_20261207_065552.md`](analysis/d_report_e1_20261207_065552.md) | `python3 analysis/d_report.py results/e1_20261207_065552` |
| [`d_report_f1_20261207_163236.md`](analysis/d_report_f1_20261207_163236.md) | `python3 analysis/d_report.py results/f1_20261207_163236` |
| [`crash_summary_20261207.md`](analysis/crash_summary_20261207.md) | `python3 analysis/crash_summary.py analysis/a_report_a_20261205_144004.md analysis/a_report_a2_20261206_172812.md analysis/d_report_d1_20261206_191559.md analysis/d_report_d2_20261206_230950.md analysis/d_report_d3_20261207_020901.md analysis/d_report_e1_20261207_065552.md analysis/d_report_f1_20261207_163236.md` |
| [`e_more_e1_20261207_065552.md`](analysis/e_more_e1_20261207_065552.md) | `python3 analysis/e_more.py results/e1_20261207_065552` |
| [`f_precision_e1_20261207_065552.md`](analysis/f_precision_e1_20261207_065552.md) | `python3 analysis/f_precision.py results/e1_20261207_065552` |
| [`f_predictions_e1_20261207_065552.md`](analysis/f_predictions_e1_20261207_065552.md) | `python3 analysis/f_predictions.py results/e1_20261207_065552` |
| [`f_reuse_e1_20261207_065552.md`](analysis/f_reuse_e1_20261207_065552.md) | `python3 analysis/f_reuse.py results/e1_20261207_065552` |
| [`g_predictions_output.md`](analysis/g_predictions_output.md) | `python3 analysis/g_predictions.py` |
| [`g_predictions_output_122880.md`](analysis/g_predictions_output_122880.md) | `python3 analysis/g_predictions.py --ctx 122880` |
| [`g_predictions_output_114688.md`](analysis/g_predictions_output_114688.md) | `python3 analysis/g_predictions.py --ctx 114688` |
| [`g_report_g1_20261208_110258.md`](analysis/g_report_g1_20261208_110258.md) | `python3 analysis/g_report.py results/g1_20261208_110258` |
| [`g_more_g1_20261208_110258.md`](analysis/g_more_g1_20261208_110258.md) | `python3 analysis/g_more.py results/g1_20261208_110258` |
| [`h_predictions_output.md`](analysis/h_predictions_output.md) | `python3 analysis/h_predictions.py` |
| [`h_report_h1_20261209_021336.md`](analysis/h_report_h1_20261209_021336.md) | `python3 analysis/h_report.py results/h1_20261209_021336` |
| [`h_more_h1_20261209_021336.md`](analysis/h_more_h1_20261209_021336.md) | `python3 analysis/h_more.py results/h1_20261209_021336` |
| [`m_predictions_output.md`](analysis/m_predictions_output.md) | `python3 analysis/m_predictions.py` |
| [`m_report_m1_20261210_164550.md`](analysis/m_report_m1_20261210_164550.md) | `python3 analysis/m_report.py results/m1_20261210_164550` |
| [`i_predictions_output.md`](analysis/i_predictions_output.md) | `python3 analysis/i_predictions.py` |
| [`i2_predictions_output.md`](analysis/i2_predictions_output.md) | `python3 analysis/i2_predictions.py` |
| [`i_report_i1_20261212_075103.md`](analysis/i_report_i1_20261212_075103.md) | `python3 analysis/i_report.py results/i1_20261212_075103` |
| [`j2_predictions_output.md`](analysis/j2_predictions_output.md) | `python3 analysis/j2_predictions.py` |
| [`j_report_j1_20261213_055404.md`](analysis/j_report_j1_20261213_055404.md) | `python3 analysis/j_report.py results/j1_20261213_055404` |
| [`k2_predictions_output.md`](analysis/k2_predictions_output.md) | `python3 analysis/k2_predictions.py` |
| [`k_report_k1_20261214_155230.md`](analysis/k_report_k1_20261214_155230.md) | `python3 analysis/k_report.py results/k1_20261214_155230` |
| [`n_predictions_output.md`](analysis/n_predictions_output.md) | `python3 analysis/n_predictions.py` |
| [`n_report_n1_20261216_103002.md`](analysis/n_report_n1_20261216_103002.md) | `python3 analysis/n_report.py results/n1_20261216_103002` |
| [`p_predictions_output.md`](analysis/p_predictions_output.md) | `python3 analysis/p_predictions.py` |
| [`p_report_p1_20261218_092059.md`](analysis/p_report_p1_20261218_092059.md) | `python3 analysis/p_report.py results/p1_20261218_092059` |
| [`q_predictions_output.md`](analysis/q_predictions_output.md) | `python3 analysis/q_predictions.py --probe results/probe/qprobe_20261223_201353` |
| [`q_report_q1_20261224_162816.md`](analysis/q_report_q1_20261224_162816.md) | `python3 analysis/q_report.py results/q1_20261224_162816` |
| [`q_more_q1_20261224_162816.md`](analysis/q_more_q1_20261224_162816.md) | `python3 analysis/q_more.py results/q1_20261224_162816` |
| [`r_predictions_output.md`](analysis/r_predictions_output.md) | `python3 analysis/r_predictions.py` |
| [`r_report_r1_20261227_091754.md`](analysis/r_report_r1_20261227_091754.md) | `python3 analysis/r_report.py results/r1_20261227_091754` |
| [`s_predictions_output.md`](analysis/s_predictions_output.md) | `python3 analysis/s_predictions.py` |

Phases G and J read prompt files that `bench/g_prompts.py` builds into
`bench/g_build`, which git does not track, from four books, llama.cpp source
files at the pinned commit and the model's tokenizer. The books are kept as
fixed copies in `bench/g_sources/`, gzipped, the bytes whose sha256
`bench/g_sources.json` pins: unpack them into `bench/g_build/sources/` and
build with `--offline`, and Gutenberg's own copies, which may change, are not
needed. Without those prompt files the G and J reports note that they could
not compare them, and `tests/test_reports.py` compares them without those note
lines; it skips `analysis/g_more.py`, and says why, when what that script
reads is missing.

Running a phase again needs more than the repository holds, and the drivers
check for most of it and stop without it. The main things are these. The
llama.cpp builds: `build_llamacpp.sh`, `bench/build_pr33778.sh` for the #33778
tree (checked by its tree id) and, for Phases N, P, Q and R, upstream
4897f0762, made with the steps its
[record](docs/builds/4897f0762-upstream.PROVENANCE.txt) lists and checked by
`bench/n_builds.py`. From Phase H on, a driver runs only the builds its phase
registered, every file at the sha256 their records give and each clone at its
recorded commit, so a rebuild that does not reproduce them is refused. The
model files: the weights (`fetch_quant.sh`), for Phases M, I, J, K, N, P, Q
and R the new file (built by `bench/fetch_mtp1207.py`), for Phase N Qwen3.6's
file (checked by the sha256 Phase N's section gives) and for D1's draft-model
setting its drafter (`bench/fetch_drafter.sh`). The prompt inputs: for Phases
H, I, M, K, N, P, Q and R the three sources of Phase H's prompts
(`bench/h_prompts.py fetch`), and for Phases G and J the books unpacked as
above and the packages `bench/g_prompts.py check` imports (numpy, PyYAML and
jinja2). Tools and host: `fincore` (L2), `stress-ng` (L3), GNU `/usr/bin/time`
(B, L2 and L3), a directory `~/dev/qwen3.6-speculative-decoding-rtx3090/` for
the lock file of L1 to L3, A and B, an RTX 3090 with the NVIDIA driver, at
420 W with +100 MHz graphics and +800 MT/s memory offsets when a driver starts
(the driver zeroes them itself for G, H, M, I, J, K, N, P, Q and R; those of
L1 to L3 check the power limit and not the offsets), passwordless `sudo`, an X
server on display :0 for `nvidia-settings`, and a settings file in the
operator's home directory (`bench/run_a.sh` lines 138 and 139 and the same
check in `bench/run_b.sh`, `bench/run_d.sh` and `bench/run_replay.sh`). The
drivers' checks, in `bench/run_*.sh`, name the rest. The verdict line of the
last full mutation run, with its commit and date, is kept in
[`tests/MUTATION_RUN.txt`](tests/MUTATION_RUN.txt).

## Host, build and weights

| part | detail |
|---|---|
| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W (the card's default), which L1's power block and Phase K lowered to as little as 220 W; +100 MHz graphics and +800 MT/s memory offsets in every phase but G, H, M, I, J, K, N, P, Q and R, which ran at stock clocks |
| Host | KVM guest, 12 vCPUs of an i9-13900, 31 GiB RAM, Debian 13 |
| llama.cpp | [`a274a3948`](https://github.com/ggml-org/llama.cpp/commit/a274a3948fa5c917d54a3f28fe8af74bca513688), CUDA 13.3, sm_86, built by [`build_llamacpp.sh`](build_llamacpp.sh); from Phase H also a274a3948 with #33778's merge commit `0a069810e` cherry-picked, whose `--version` prints commit `5ad48a079` ([record](docs/builds/a274a3948-pr33778.PROVENANCE.txt)); in Phases N, P, Q and R upstream [`4897f0762`](https://github.com/ggml-org/llama.cpp/commit/4897f076248f6198d9d1f0679f5c2219156f9aa8), built with the steps its [record](docs/builds/4897f0762-upstream.PROVENANCE.txt) lists, with CUDA 13.3 for sm_86 as the record's nvcc and configuration lines give them |
| Weights | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at revision `85a51187`, UD-IQ4_XS, checked by [`fetch_quant.sh`](fetch_quant.sh); from Phase M also the first file of revision `9bf17588`, whose MTP layer is Qwen's of 2026-12-07, built from the old file and the new revision's MTP layer and checked against the sha256 Hugging Face records ([record](docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json)); in Phase N also [`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) at revision `5bc3e238`, UD-IQ4_XS, one file with its MTP layer ([record](docs/weights/n_files.json)); for D1's draft-model setting also [`ggml-org/Qwen3.5-0.8B-GGUF`](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF) at revision `1c0b5292`, `Qwen3.5-0.8B-Q8_0.gguf` ([record](bench/fetch_drafter.sh)) |
| Kernel | Linux 6.12.111+deb13-amd64, the same in every llama-server phase's `env.txt` |
| Compiler | GNU 14.2.0 (`llama-server --version`) |
| CPU pinning | llama-server on vCPUs 0 to 7 with 8 threads, the client on 8 to 10, the 1 s sampler on 11 |
| Not recorded | how the guest's 12 vCPUs map to the i9-13900's performance and efficiency cores, and how the card is passed to the guest |

UD-IQ4_XS is two files. The first, 20.5 GB, goes on the card. The second,
11.5 GB, is the per-layer n-gram table (`per_layer_token_embd`), which
llama.cpp reads on the CPU, from the file mapping or from process memory.

## Other measurements

- `llama-bench` tg128 133.82 ± 0.07 tok/s on one RTX 3090 at llama.cpp b12973,
  CUDA 12.6 ([cpuchip/qwen4-3090](https://github.com/cpuchip/qwen4-3090)), with
  Q4_K_M, the table read lazily through the mapping, an f16 cache and another
  build and host, so not comparable with the numbers here.
- MTP on Qwen4-35B-A3B elsewhere, each with other settings, files and builds.
  On one RTX 3090, [cpuchip/qwen4-3090](https://github.com/cpuchip/qwen4-3090)
  measured MTP with thinking on at temperature 1.0 at 1.30, 1.29 and 1.17
  times the rate without speculation at `--spec-draft-n-max` 1, 2 and 3, and
  at n-max 3 a lower total rate than without speculation from two streams in
  flight up. On one RTX 3090,
  [InsiderLLM](https://insiderllm.com/guides/qwen-4-35b-a3b-rtx-3090-3060/)
  (updated 2026-12-11) measured the MTP weights of 2026-12-07 at n-max 2 with
  UD-Q4_K_M at temperature 0, over three rounds of one short and one long
  prompt, at 0.98 and 1.12 times the rate without MTP. unsloth's [page for the
  model](https://unsloth.ai/docs/models/qwen4) (last updated 2026-12-08)
  recommends draft depth 2 and says depths 3 and 4 were slower than depth 2.
  In the model repository's discussion
  [#66](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/66)
  (opened 2026-12-07) a user reported 130 tok/s on an RTX 3090 with two draft
  tokens and no change from the new MTP layer; in
  [#82](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/82)
  (opened 2026-12-10) a user reported the old and the new MTP layer giving
  byte-identical output at temperature 0 on eight prompts, as the two heads
  did on Phase M's prompts with thinking on.
- [qwen3.6-speculative-decoding-rtx3090](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090)
  and [qwen3.8-speculative-decoding-rtx3090](https://github.com/thc1006/qwen3.8-speculative-decoding-rtx3090),
  earlier work on Qwen3.6-35B-A3B and Qwen3.8-27B. Each used its own build,
  model and clock state, so their absolute rates are not comparable with these.

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and
needs no GPU: the tests start fake servers in place of llama.cpp. Every job
runs on the runner label its `runs-on` names, one Ubuntu release and not the
latest; the label is pinned, and the image under it is GitHub's, updated from
week to week (each job's log names its version). The actions are pinned by
commit. Each job passes or fails with
the exit status of the command that checks: no step ignores a failure, and no
job or step has an `if:` condition. The total job runs only after every
mutation shard has passed, so a failed shard leaves it skipped; the run is then
red, but a skipped job counts as passing, so total alone must not be made a
required check.

- **static**: pyflakes, pinned by version and hash, over `analysis`, `bench`
  and `tests`.
- **unit**: the whole suite through `tests/run_parallel.py`, one test class to
  a process, each in network and PID namespaces of its own, from a full clone,
  since some tests read past commits. The job first runs
  [`.github/runner_setup.sh`](.github/runner_setup.sh), which refuses to run
  anywhere but on a GitHub-hosted runner, turns off AppArmor's restriction on
  unprivileged user namespaces
  (`kernel.apparmor_restrict_unprivileged_userns`), stops and masks snapd,
  whose squashfs mounts the grading sandbox of `analysis/n_grade.py` cannot
  remount read-only, and makes the namespaces the tests make once, failing if
  it cannot. `tests/run_parallel.py` decides this job's verdict; few mutations
  guard it, those of its refusals and of the skips it writes down.
- **mutation**: `tests/mutate.py` in sixteen shards, one test at a time,
  after the same setup, since the tests of `analysis/n_grade.py` are controls
  of mutations in every shard. `--shard=I/N` takes the mutations whose index in
  the list leaves I when divided by N, so shards 0 to N-1 run every mutation
  once, and `tests/test_ci.py` checks that the workflow lists every shard of
  the N it divides by. A runner has no model files, llama.cpp clone or sibling
  repository, and the tests that read them are skipped there: with
  `--unchecked-if-skipped` a mutation whose test is skipped whole, with its
  defect in and without, is listed as UNCHECKED, and each shard's last line
  counts those apart from the problems. Only the full run on the bench host
  checks them.
- **total**: once every shard has passed, their last lines must be shards 0
  to N-1 of one N, their counts adding up to the whole list's length, and
  their UNCHECKED to the list below.

What a runner cannot check is named in
[`tests/ci_expected.json`](tests/ci_expected.json): the 18 tests the unit job
skips, each by id with its reason, and the 14 mutations the mutation job lists
as UNCHECKED. Sixteen of those tests run only on the bench host, where the
model files, the llama.cpp clone and the build's tree, the cached GSM8K source
(`bench/h_build/sources/gsm8k_test.jsonl`), and the qwen3.6 and Qwen3.8
repositories are. One needs eleven CPUs, since it pins the Phase Q probe's
client to CPUs 8 to 10 and a runner has four, so it and its mutation QP42 are
skipped there. The last checks how a kernel answers `pidfd_open` for a session
leader that died while its session lives on: the bench host's gives EINVAL, a
runner's ESRCH, so on a runner that test and its mutation BD27 are skipped.
`tests/ci_expected.py` holds each run to the list, so a skip or an UNCHECKED
more or fewer fails the job.

## Licence

Code: MIT ([LICENSE](LICENSE)). Measurement data: CC0 1.0
([DATA_LICENSE](DATA_LICENSE)). The tokenizer port in `bench/g_prompts.py` follows
llama.cpp's code: MIT, The ggml authors ([notice](LICENSES/llama.cpp-MIT.txt)).
The books in `bench/g_sources/` are Project Gutenberg eBooks, with their
licence in each file. MT-Bench's question file in `bench/prompts/`:
Apache-2.0, from FastChat ([source note](bench/prompts/MT_BENCH_SOURCE.txt)).
Phase H's prompts in `bench/prompts/h_prompts.jsonl` and Phase S's in
`bench/prompts/s_prompts.jsonl`: CC BY-SA 3.0 for the lines from
databricks-dolly-15k, MIT for those from GSM8K and HumanEval (source notes
for [H](bench/prompts/H_PROMPTS_SOURCE.txt) and
[S](bench/prompts/S_PROMPTS_SOURCE.txt)).
