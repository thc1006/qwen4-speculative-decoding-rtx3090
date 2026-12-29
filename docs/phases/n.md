# N: Qwen4 against Qwen3.6 on one build

Every phase before this one measured Qwen4 alone. Phase N ran Qwen4's file and
Qwen3.6's, both unsloth's UD-IQ4_XS with the MTP layer inside, each without
speculation and with MTP at depths 2 and 3, on upstream llama.cpp at
4897f0762: Phase H's 100 prompts, one request at a time, thinking on,
streamed, responses of up to 2,048 tokens, six blocks, at stock clocks and
420 W. It was registered to change no setting.

All 3,600 requests counted, none crashed, and the known negative held: each
arm gave each prompt the same text in every block. Qwen4's file decoded at
0.7583 of Qwen3.6's rate without speculation (Q1) and 0.7223 at their
settings, both depth 2 (Q3): slower at both. MTP's gain over the same model
without speculation was 1.5361 and 1.5638 for Qwen3.6 at depths 2 and 3,
1.4631 and 1.4595 for Qwen4; Qwen4's gain over Qwen3.6's at depth 2 was
0.9525, smaller (Q4). Pooled over tokens instead of per prompt: Q1 0.7547, Q3
0.6923, the gains at depth 2 1.5101 for Qwen3.6 and 1.3854 for Qwen4.

These are statements about these two files on this host and build: Qwen3.6's
file spends fewer bits on its routed experts (3.78 against 4.33 bits per
weight) and more on its attention. Each rate is over the model's own
responses: Qwen3.6's ran a median of 1,246, 1,268 and 1,436 tokens, Qwen4's
624, 639 and 590 tokens. Over the first k tokens of both, Q1 is 0.7565 and Q3
0.7178. Qwen3.6 decodes each token faster here, and its responses are longer.

Q4 compares these two files' MTP layers, which unsloth quantised differently
(4.02 and 5.53 bits per weight), not the two models' heads at equal precision.
The depths were chosen on this run's data, which favours the chosen setting in
Q3 and each model's gain in Q4.

Qwen3.6's code responses were cut at 2,048 tokens with no answer in 54, 54 and
48 of 60: the cap, not code written wrong. The 60 are 10 HumanEval prompts in
6 blocks, each answered with the same text in all of them: Qwen3.6 passed 1, 1
and 2 of the 10, Qwen4 all 10.

Qwen3.6's MTP arms ran at the power cap in nearly every decode sample (2,952
of 2,967 at depth 2, 3,114 of 3,115 at depth 3), its baseline in 91 of 4,664;
Qwen4's three arms in 81 of 3,626, 151 of 2,579 and 872 of 2,712. What the cap
does to the rates was not measured.

Four of the five scored predictions held. The one that missed put Qwen3.6's
gain at depth 2 at 1.13 to 1.45; it was 1.5361. Prediction 5, Qwen4's gain
over Qwen3.6's of 0.95 to 1.32, hit at the edge of its range (0.9525 rounds to
0.95).

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](../../PREREGISTRATION.md#phase-n-results-2026-12-16),
[report](../../analysis/n_report_n1_20261216_103002.md), [raw
data](../../results/n1_20261216_103002).
