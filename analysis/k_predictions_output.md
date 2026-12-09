# Phase K: predictions and planning figures

Written by `analysis/k_predictions.py`. A derivation, not evidence; every input is named where it is read.

## Inputs from Phase H

`results/h1_20261209_021336`: 100 prompts, 6 blocks, every request of `baseline-pr33778`, `spec-mtpe-n1-pr33778` and `spec-mtpe-n2-pr33778` counted, each arm's length for a prompt the same in every block. Power is the 1 s trace's `power.draw`: the mean of the samples inside a request's decode window (the sample nearest its middle when none falls inside), the window placed as `analysis/g_more.py` places it.

Phase H's first arm-run ran from a cold card. By block, over all 100 prompts: each arm's position in its block (1 to 6), and the mean power and temperature in its decode windows.

| arm | block 0 | block 1 | block 2 | block 3 | block 4 | block 5 |
|---|---|---|---|---|---|---|
| `baseline-pr33778` | 4: 354.2 W, 80.3 C | 2: 354.8 W, 80.4 C | 3: 351.9 W, 80.2 C | 5: 352.6 W, 79.9 C | 1: 350.4 W, 79.7 C | 6: 351.7 W, 79.9 C |
| `spec-mtpe-n1-pr33778` | 2: 358.0 W, 80.0 C | 1: 360.4 W, 80.6 C | 5: 358.1 W, 80.4 C | 6: 357.3 W, 80.3 C | 3: 358.7 W, 80.3 C | 4: 358.2 W, 80.4 C |
| `spec-mtpe-n2-pr33778` | 1: 360.1 W, 73.8 C | 3: 372.5 W, 80.6 C | 6: 362.8 W, 80.7 C | 4: 370.6 W, 80.5 C | 5: 364.4 W, 80.6 C | 2: 373.0 W, 80.7 C |

`spec-mtpe-n2-pr33778` opened the session, from a card at 42 C; its first 1 s sample within 2 C of the median decode-window temperature of blocks 1 to 5 (81 C) came 2.9 min after the first decode window began. Phase K runs a warm-up arm-run before its first block, `baseline-pr33778` at 420 W over all 100 prompts, about 5.8 min by Phase H's run; every figure below uses blocks 1 to 5 only.

| arm | prompts | mean tokens | at the 512-token cap | mean rate, tok/s | power, W | power cap in, % of samples |
|---|---|---|---|---|---|---|
| `baseline-pr33778` | all, 100 | 393.4 | 53 | 123.1 | 352.1 | 4.3 |
| `baseline-pr33778` | subset, 30 | 385.9 | 14 | 123.2 | 348.6 | 3.8 |
| `spec-mtpe-n1-pr33778` | all, 100 | 400.5 | 55 | 160.4 | 358.2 | 4.7 |
| `spec-mtpe-n1-pr33778` | subset, 30 | 411.1 | 17 | 160.3 | 354.4 | 4.3 |
| `spec-mtpe-n2-pr33778` | all, 100 | 401.6 | 56 | 170.4 | 367.9 | 5.8 |
| `spec-mtpe-n2-pr33778` | subset, 30 | 402.9 | 15 | 170.3 | 366.4 | 6.2 |

The rate is the geometric mean of `predicted_n / predicted_ms`; power and the share of samples with the power-cap reason (bit 0x4) are over the samples in the windows. The subset is the design's below, 30 prompts.

## Idle power and the arm-run in Phase H

Before the first server started, with nothing on the card (P8), the card drew 32.5 W over 26 samples. From the first decode window to the last the lowest sample was 122.1 W: between arm-runs the next server was loading before the card left its working clocks, so the card never returned to that floor.

Energy per generated token from the 1 s trace, in joules, blocks 1 to 5, each arm-run's 100 requests: over their decode windows; over the span from the arm-run's first request to its last response (prefill, decoding and the gaps between requests); and that span less the floor above times its length, for comparison only.

| arm | decode windows | the span | the span less the floor | span over windows |
|---|---|---|---|---|
| `baseline-pr33778` | 2.863 | 2.961 | 2.688 | 1.0339 |
| `spec-mtpe-n1-pr33778` | 2.263 | 2.370 | 2.155 | 1.0471 |
| `spec-mtpe-n2-pr33778` | 2.223 | 2.333 | 2.128 | 1.0496 |

MTP over the baseline: `spec-mtpe-n1-pr33778` 0.7904 over the decode windows and 0.8005 over the span; `spec-mtpe-n2-pr33778` 0.7764 over the decode windows and 0.7882 over the span.

## Inputs from Phase L1's power block

`results/l1_20261205_004021`: llama-bench tg128 on random tokens, with the clock offsets; the median of the 1 s samples in each tg128 window.

| limit, W | round | tg128, tok/s | power, W | SM clock, MHz | samples |
|---|---|---|---|---|---|
| 420 | 1 | 111.27 | 316.4 | 2040 | 7 |
| 420 | 2 | 109.20 | 312.9 | 2040 | 7 |
| 350 | 1 | 113.08 | 319.3 | 2040 | 7 |
| 350 | 2 | 108.59 | 311.9 | 2040 | 7 |
| 280 | 1 | 100.89 | 276.4 | 1980 | 7 |
| 280 | 2 | 111.40 | 277.9 | 1965 | 7 |
| 220 | 1 | 88.93 | 218.9 | 1845 | 8 |
| 220 | 2 | 99.01 | 218.9 | 1740 | 7 |

Over the two rounds tg128 at 220 W kept 0.853 of its rate at 420 W (ratio of the means). At 420 W tg128 drew 316.4 and 312.9 W, below 350 W, so the cap bound at 280 and 220 W only; there the card drew 0.992 of the limit (kappa, the mean over those four).

The model: an arm that draws P0 at 420 W is left x = kappa L / P0 of that power by a cap L below it (x = 1 otherwise); its rate falls to x ** beta of its rate at 420 W and its energy per token to x ** (1 - beta). Beta from each round, the rate at L over the rate at 420 W in that round:

| limit, W | round 1 | round 2 |
|---|---|---|
| 280 | 0.754 | -0.168 |
| 220 | 0.604 | 0.272 |

The range used is 220 W's two rounds, 0.272 to 0.604, the lowest limit L1 ran and the one where the effect is largest against L1's noise; from the two rounds' means beta is 0.437. At 280 W one round's rate rose, which L1's results put down to the page cache. L1 ran llama-bench with the offsets; no cap has run at stock clocks on this card, and 160 W lies below anything L1 ran, so every figure at 160 W is an extrapolation. The cost takes beta = 1, the rate falling as fast as the power, as its pessimistic case; the design below stays within 5 h up to beta = 1.81.

## The energy counter

Quoted, not computed here. qwen3.8-speculative-decoding-rtx3090 (`docs/PHASES.md`, Phase E: another model and build, stock clocks, 420, 250 and 150 W): the counter read twice a window against the integral of the instantaneous power field, -0.149 to -0.008 % on the six arm means and -1.229 to 0.958 % record by record. Its `analysis/nvml_polling.txt`, on an idle card: the counter's share kept when read twice a window 99.0 %, at 1 Hz 96.2 %, at 10 Hz 54.4 %, at 100 Hz 7.4 %; the energy lost a read at 1 Hz 1074.84 mJ, at 10 Hz 1441.54 mJ, at 100 Hz 342.21 mJ.

On this card, `analysis/diag/nvml_energy_reads_output.txt` (idle, at P8; medians of the rounds that stayed at P8, lowest to highest in brackets): the counter kept 99.8 % (99.7 to 99.9) read at the two ends only, 99.6 % (99.2 to 99.7) read every 10 s, 95.5 % (94.1 to 97.9) read every 1 s, 61.6 % (39.2 to 84.7) read every 0.1 s, 99.7 % (99.7 to 99.9) read at the two ends only, field 186 every 0.1 s of the energy the reference recorded.

The most the probe's shortfall puts on one read is 1.96 J, or 60.6 ms of the reference's power; that bound puts the whole shortfall, the two readings' own difference included, on the reads. Phase K reads the counter twice an arm-run. If a read loses a fixed number of joules, two reads cost the arm-run with the least energy, `spec-mtpe-n2-pr33778` at 160 W with the least slowing (96 s at 159 W, 15.2 kJ), 0.026 % of it; if a read loses a fixed time of power, two reads cost the shortest arm-run, `spec-mtpe-n2-pr33778` at 420 W (76 s), 0.159 %. Either is below the check's tolerance, but it is a bias in one direction, and it enters the instrument check's mean.

The check's tolerances, fixed before any data: at each limit the 95 % interval of the mean of log(counter / integral) over its arm-runs within 0.99 to 1.01, and each arm-run's own ratio within 0.97 to 1.03 for its energy figures to count. A decode window counts for energy when the field-186 samples run from 0.1 s before it to 0.1 s after it with no gap above 0.25 s.

Decode windows in Phase H's blocks 1 to 5 over the subset shorter than 1 s: `baseline-pr33778` 15 of 150, the shortest 0.64 s; `spec-mtpe-n1-pr33778` 15 of 150, the shortest 0.45 s; `spec-mtpe-n2-pr33778` 20 of 150, the shortest 0.39 s. A shift of 0.05 s in where a window's ends fall on the sampler's clock is 13 % of the shortest window's length; MTP's windows are shorter than the baseline's for the same response, so a misplaced window does not weigh alike on the arms.

## Planning variances (Phase H, blocks 1 to 5)

Log rate and log decode-window energy per token. A two-arm row is MTP against the baseline in one block, as Phase K compares them within a limit; a one-arm row is an arm against itself over blocks, whose block term is how far an arm-run's mean moves from one arm-run to the next.

| prompts | contrast | estimate | s2_prompt | s2_block | s2_resid |
|---|---|---|---|---|---|
| 100 | rate, `spec-mtpe-n1-pr33778` against `baseline-pr33778` | 1.3026 | 2.796e-03 | 8.480e-07 | 1.821e-05 |
| 100 | rate, `spec-mtpe-n2-pr33778` against `baseline-pr33778` | 1.3844 | 1.181e-02 | 5.235e-06 | 2.171e-05 |
| 100 | rate, `baseline-pr33778` against itself | - | 2.157e-05 | 4.075e-07 | 6.885e-06 |
| 100 | rate, `spec-mtpe-n1-pr33778` against itself | - | 2.770e-03 | 6.061e-07 | 1.056e-05 |
| 100 | rate, `spec-mtpe-n2-pr33778` against itself | - | 1.173e-02 | 3.826e-06 | 1.492e-05 |
| 100 | energy, `spec-mtpe-n1-pr33778` against `baseline-pr33778` | 0.7809 | 3.054e-03 | 1.134e-05 | 9.427e-05 |
| 100 | energy, `spec-mtpe-n2-pr33778` against `baseline-pr33778` | 0.7546 | 1.325e-02 | 9.956e-05 | 1.325e-04 |
| 100 | energy, `baseline-pr33778` against itself | - | 2.081e-04 | 2.361e-05 | 4.929e-05 |
| 100 | energy, `spec-mtpe-n1-pr33778` against itself | - | 3.003e-03 | 9.002e-06 | 4.852e-05 |
| 100 | energy, `spec-mtpe-n2-pr33778` against itself | - | 1.270e-02 | 1.278e-04 | 9.164e-05 |
| 50 | rate, `spec-mtpe-n1-pr33778` against `baseline-pr33778` | 1.2978 | 2.691e-03 | 1.969e-06 | 1.486e-05 |
| 50 | rate, `spec-mtpe-n2-pr33778` against `baseline-pr33778` | 1.3785 | 1.271e-02 | 3.172e-06 | 1.914e-05 |
| 50 | rate, `baseline-pr33778` against itself | - | 2.066e-05 | 5.482e-07 | 6.316e-06 |
| 50 | rate, `spec-mtpe-n1-pr33778` against itself | - | 2.645e-03 | 1.133e-06 | 9.901e-06 |
| 50 | rate, `spec-mtpe-n2-pr33778` against itself | - | 1.263e-02 | 2.082e-06 | 1.349e-05 |
| 50 | energy, `spec-mtpe-n1-pr33778` against `baseline-pr33778` | 0.7836 | 2.979e-03 | 1.965e-05 | 1.129e-04 |
| 50 | energy, `spec-mtpe-n2-pr33778` against `baseline-pr33778` | 0.7612 | 1.427e-02 | 6.415e-05 | 1.667e-04 |
| 50 | energy, `baseline-pr33778` against itself | - | 2.434e-04 | 3.339e-05 | 6.574e-05 |
| 50 | energy, `spec-mtpe-n1-pr33778` against itself | - | 2.770e-03 | 2.828e-05 | 5.124e-05 |
| 50 | energy, `spec-mtpe-n2-pr33778` against itself | - | 1.329e-02 | 1.039e-04 | 1.114e-04 |
| 40 | rate, `spec-mtpe-n1-pr33778` against `baseline-pr33778` | 1.2984 | 2.590e-03 | 2.388e-06 | 1.539e-05 |
| 40 | rate, `spec-mtpe-n2-pr33778` against `baseline-pr33778` | 1.3745 | 1.163e-02 | 2.941e-06 | 2.020e-05 |
| 40 | rate, `baseline-pr33778` against itself | - | 2.381e-05 | 5.049e-07 | 6.667e-06 |
| 40 | rate, `spec-mtpe-n1-pr33778` against itself | - | 2.568e-03 | 1.284e-06 | 1.061e-05 |
| 40 | rate, `spec-mtpe-n2-pr33778` against itself | - | 1.160e-02 | 2.107e-06 | 1.483e-05 |
| 40 | energy, `spec-mtpe-n1-pr33778` against `baseline-pr33778` | 0.7830 | 2.850e-03 | 1.837e-05 | 1.177e-04 |
| 40 | energy, `spec-mtpe-n2-pr33778` against `baseline-pr33778` | 0.7640 | 1.295e-02 | 4.961e-05 | 1.784e-04 |
| 40 | energy, `baseline-pr33778` against itself | - | 2.517e-04 | 3.324e-05 | 6.805e-05 |
| 40 | energy, `spec-mtpe-n1-pr33778` against itself | - | 2.745e-03 | 3.537e-05 | 5.417e-05 |
| 40 | energy, `spec-mtpe-n2-pr33778` against itself | - | 1.229e-02 | 8.623e-05 | 1.198e-04 |
| 30 | rate, `spec-mtpe-n1-pr33778` against `baseline-pr33778` | 1.3014 | 2.318e-03 | 2.682e-06 | 1.509e-05 |
| 30 | rate, `spec-mtpe-n2-pr33778` against `baseline-pr33778` | 1.3819 | 1.076e-02 | 3.437e-06 | 2.209e-05 |
| 30 | rate, `baseline-pr33778` against itself | - | 2.601e-05 | 6.648e-07 | 7.169e-06 |
| 30 | rate, `spec-mtpe-n1-pr33778` against itself | - | 2.272e-03 | 1.351e-06 | 9.901e-06 |
| 30 | rate, `spec-mtpe-n2-pr33778` against itself | - | 1.071e-02 | 1.962e-06 | 1.632e-05 |
| 30 | energy, `spec-mtpe-n1-pr33778` against `baseline-pr33778` | 0.7813 | 2.525e-03 | 2.018e-05 | 1.266e-04 |
| 30 | energy, `spec-mtpe-n2-pr33778` against `baseline-pr33778` | 0.7606 | 1.209e-02 | 3.338e-05 | 2.012e-04 |
| 30 | energy, `baseline-pr33778` against itself | - | 2.369e-04 | 3.785e-05 | 7.261e-05 |
| 30 | energy, `spec-mtpe-n1-pr33778` against itself | - | 2.236e-03 | 4.693e-05 | 5.068e-05 |
| 30 | energy, `spec-mtpe-n2-pr33778` against itself | - | 1.113e-02 | 6.764e-05 | 1.311e-04 |

Negative components are taken as 0. An across-limit comparison takes an arm's own block and residual terms twice and no prompt term (the same text at both limits, and the limit's effect taken as alike at every prompt); MTP's gain at a limit over its gain at 420 W takes both arms' terms twice.

## Precision and cost by design

Levels from a family-wise 0.05, Bonferroni within each family. Half-widths in per cent of the ratio: within a limit, MTP's energy per token against the baseline's (99.5 %); across limits, an arm's rate and energy per token against its own at 420 W (99.58 %) and MTP's gain against its gain at 420 W (99.375 %); the known negative's 90 % half-width, with the probability that it holds when nothing drifts. Hours: three arms at five limits in each pass, the warm-up arm-run and two floor windows, at beta mid / high / 1.

| prompts | passes | energy, depth 1 / 2 | rate, baseline / 1 / 2 | energy, baseline / 1 / 2 | gain, depth 1 / 2 | known negative, baseline / 1 / 2 | hours |
|---|---|---|---|---|---|---|---|
| 100 | 2 | 1.87 % / 4.72 % | 3.75 % / 4.49 % / 24.67 % | 86.98 % / 35.78 % / 408.04 % | 4.30 % / 15.88 % | 0.06 % (1.000) / 0.08 % (1.000) / 0.09 % (0.999) | 3.04 / 3.21 / 3.71 |
| 50 | 2 | 2.63 % / 5.50 % | 3.54 % / 6.19 % / 10.27 % | 91.48 % / 84.26 % / 269.42 % | 5.21 % / 7.59 % | 0.08 % (1.000) / 0.11 % (1.000) / 0.12 % (1.000) | 1.70 / 1.79 / 2.04 |
| 40 | 2 | 2.82 % / 5.78 % | 2.67 % / 5.90 % / 8.50 % | 81.91 % / 96.16 % / 194.16 % | 4.70 % / 6.29 % | 0.10 % (1.000) / 0.12 % (1.000) / 0.15 % (1.000) | 1.39 / 1.46 / 1.66 |
| 30 | 2 | 3.12 % / 6.46 % | 2.90 % / 5.41 % / 6.00 % | 80.19 % / 120.07 % / 119.00 % | 4.54 % / 5.04 % | 0.12 % (1.000) / 0.14 % (1.000) / 0.18 % (1.000) | 1.12 / 1.17 / 1.31 |
| 100 | 4 | 1.69 % / 3.72 % | 0.31 % / 0.38 % / 1.05 % | 2.69 % / 1.59 % / 6.48 % | 0.44 % / 0.96 % | 0.06 % (1.000) / 0.08 % (1.000) / 0.09 % (0.999) | 5.93 / 6.28 / 7.27 |
| 50 | 4 | 2.40 % / 5.24 % | 0.36 % / 0.52 % / 0.72 % | 3.13 % / 2.89 % / 5.71 % | 0.56 % / 0.71 % | 0.08 % (1.000) / 0.11 % (1.000) / 0.12 % (1.000) | 3.25 / 3.43 / 3.94 |
| 40 | 4 | 2.64 % / 5.61 % | 0.34 % / 0.55 % / 0.71 % | 3.09 % / 3.23 % / 5.11 % | 0.58 % / 0.70 % | 0.10 % (1.000) / 0.12 % (1.000) / 0.15 % (1.000) | 2.64 / 2.78 / 3.17 |
| 30 | 4 | 2.93 % / 6.36 % | 0.39 % / 0.56 % / 0.67 % | 3.26 % / 3.74 % / 4.38 % | 0.61 % / 0.70 % | 0.12 % (1.000) / 0.14 % (1.000) / 0.18 % (1.000) | 2.09 / 2.19 / 2.48 |
| 100 | 6 | 1.66 % / 3.58 % | 0.18 % / 0.22 % / 0.56 % | 1.40 % / 0.86 % / 3.30 % | 0.27 % / 0.54 % | 0.06 % (1.000) / 0.08 % (1.000) / 0.09 % (0.999) | 8.82 / 9.34 / 10.83 |
| 50 | 6 | 2.36 % / 5.18 % | 0.22 % / 0.31 % / 0.41 % | 1.66 % / 1.53 % / 2.96 % | 0.35 % / 0.43 % | 0.08 % (1.000) / 0.11 % (1.000) / 0.12 % (1.000) | 4.81 / 5.07 / 5.83 |
| 40 | 6 | 2.60 % / 5.57 % | 0.21 % / 0.33 % / 0.42 % | 1.66 % / 1.71 % / 2.69 % | 0.36 % / 0.43 % | 0.10 % (1.000) / 0.12 % (1.000) / 0.15 % (1.000) | 3.89 / 4.10 / 4.69 |
| 30 | 6 | 2.89 % / 6.33 % | 0.25 % / 0.34 % / 0.41 % | 1.77 % / 1.98 % / 2.37 % | 0.39 % / 0.45 % | 0.12 % (1.000) / 0.14 % (1.000) / 0.18 % (1.000) | 3.06 / 3.21 / 3.65 |

With two passes an across-limit comparison has one degree of freedom for its block term. The rule: the most passes, then the most prompts, within 4 h at beta = 1. It gives 30 prompts (3 of each kind) and 6 passes: 30 blocks, 90 arm-runs, 2,700 requests, 3.06 h at beta mid and 3.65 h at beta = 1.

The model itself does not support a zero prompt term across limits: an arm's decode-window power at 420 W varies by prompt (over the subset, blocks 1 to 5: `baseline-pr33778` 337.7 to 356.8 W, log SD 1.36 %; `spec-mtpe-n1-pr33778` 343.3 to 361.8 W, log SD 1.41 %; `spec-mtpe-n2-pr33778` 351.7 to 373.0 W, log SD 1.36 %), so a cap leaves prompts different shares x. Taking the prompt term as beta high times that SD for the rate, (1 - beta low) times it for the energy and beta high times the SD below for MTP's gain, each squared, the design's half-widths become (rate, baseline / 1 / 2; energy, baseline / 1 / 2; gain, depth 1 / 2): 0.50 % / 0.54 % / 0.56 %; 1.65 % / 1.82 % / 2.25 %; 0.39 % / 0.50 %. The probabilities under the predictions use these. The energy half-widths narrow although a term is added: the prompt term, estimated over 29 prompts, raises the Welch-Satterthwaite degrees of freedom (energy, baseline / 1 / 2: 5.6 to 8.3 / 5.4 to 7.7 / 5.6 to 7.1), and at a Bonferroni level the smaller t quantile outweighs the larger variance. The gain's prompt term uses the SD over prompts of the log of the baseline's power less the MTP arm's, 0.46 % at depth 1 and 1.01 % at depth 2, not the arms' own SDs.

The known negative covers rates. Its energy counterpart, the energy per token at the two 420 W ends within 0.98 to 1.02, would hold with no drift with probability only 0.930, 0.913, 0.788, since an arm-run's energy moved by about 1 % from one arm-run to the next in Phase H; it is described, not judged.

Minutes an arm-run and a block at each limit, beta mid / high / 1:

| limit, W | `baseline-pr33778` | `spec-mtpe-n1-pr33778` | `spec-mtpe-n2-pr33778` | a block |
|---|---|---|---|---|
| 420 | 1.9 / 1.9 / 1.9 | 1.7 / 1.7 / 1.7 | 1.6 / 1.6 / 1.6 | 5.2 / 5.2 / 5.2 |
| 350 | 1.9 / 1.9 / 1.9 | 1.7 / 1.7 / 1.7 | 1.6 / 1.6 / 1.6 | 5.2 / 5.2 / 5.3 |
| 280 | 2.1 / 2.2 / 2.3 | 1.8 / 1.9 / 2.0 | 1.7 / 1.8 / 2.0 | 5.6 / 5.8 / 6.3 |
| 220 | 2.3 / 2.5 / 2.9 | 2.0 / 2.1 / 2.5 | 1.9 / 2.0 / 2.4 | 6.2 / 6.6 / 7.8 |
| 160 | 2.6 / 2.9 / 3.9 | 2.2 / 2.5 / 3.3 | 2.1 / 2.4 / 3.2 | 7.0 / 7.8 / 10.4 |

From Phase H's run: an arm-run took 18.1 s beyond its requests and a request 0.116 s beyond its decode. Below 420 W a request's decode and that overhead are both divided by the model's rate ratio; the arm-run's overhead is not.

The longest request in Phase H's blocks 1 to 5, taken to 160 W at beta = 1, would take 9.6 s (`baseline-pr33778`), 12.6 times within the 120 s after which a request is a hang.

## The subset

The first 3 prompts of each kind in `bench/prompts/h_prompts.jsonl`'s order, which is its key order: `dolly10712_creative_writing`, `dolly2148_classification`, `dolly11057_open_qa`, `dolly9283_open_qa`, `dolly6994_open_qa`, `he69_code`, `dolly8966_brainstorming`, `dolly10676_brainstorming`, `dolly9189_closed_qa`, `dolly14284_closed_qa`, `dolly12693_brainstorming`, `dolly11071_classification`, `dolly6162_summarization`, `dolly489_creative_writing`, `dolly10339_classification`, `dolly14625_information_extraction`, `dolly3535_information_extraction`, `gsm665_math`, `dolly10311_general_qa`, `dolly7614_summarization`, `dolly825_general_qa`, `dolly13808_general_qa`, `dolly3822_summarization`, `dolly6930_closed_qa`, `dolly1551_creative_writing`, `dolly5342_information_extraction`, `gsm379_math`, `gsm1158_math`, `he57_code`, `he125_code`.

Over it, Phase H's estimator (blocks 1 to 5): `spec-mtpe-n1-pr33778` over `baseline-pr33778` 1.3014 in rate and 0.7813 in decode-window energy per token; `spec-mtpe-n2-pr33778` over `baseline-pr33778` 1.3819 in rate and 0.7606 in decode-window energy per token.

## The model by limit

P0 is each arm's decode-window power over the subset in Phase H: `baseline-pr33778` 348.6 W, `spec-mtpe-n1-pr33778` 354.4 W, `spec-mtpe-n2-pr33778` 366.4 W. Ratios to 420 W, beta low / mid / high:

| limit, W | arm | x | rate | energy per token |
|---|---|---|---|---|
| 350 | `baseline-pr33778` | 0.9963 | 0.9990 / 0.9984 / 0.9978 | 0.9973 / 0.9979 / 0.9986 |
| 350 | `spec-mtpe-n1-pr33778` | 0.9799 | 0.9945 / 0.9912 / 0.9878 | 0.9854 / 0.9887 / 0.9920 |
| 350 | `spec-mtpe-n2-pr33778` | 0.9479 | 0.9856 / 0.9769 / 0.9682 | 0.9618 / 0.9703 / 0.9790 |
| 280 | `baseline-pr33778` | 0.7971 | 0.9402 / 0.9057 / 0.8720 | 0.8478 / 0.8800 / 0.9141 |
| 280 | `spec-mtpe-n1-pr33778` | 0.7840 | 0.9359 / 0.8992 / 0.8633 | 0.8376 / 0.8719 / 0.9081 |
| 280 | `spec-mtpe-n2-pr33778` | 0.7583 | 0.9275 / 0.8862 / 0.8462 | 0.8176 / 0.8557 / 0.8962 |
| 220 | `baseline-pr33778` | 0.6263 | 0.8805 / 0.8152 / 0.7539 | 0.7113 / 0.7682 / 0.8308 |
| 220 | `spec-mtpe-n1-pr33778` | 0.6160 | 0.8765 / 0.8093 / 0.7463 | 0.7028 / 0.7611 / 0.8253 |
| 220 | `spec-mtpe-n2-pr33778` | 0.5958 | 0.8686 / 0.7977 / 0.7315 | 0.6860 / 0.7470 / 0.8145 |
| 160 | `baseline-pr33778` | 0.4555 | 0.8074 / 0.7094 / 0.6220 | 0.5641 / 0.6421 / 0.7323 |
| 160 | `spec-mtpe-n1-pr33778` | 0.4480 | 0.8038 / 0.7043 / 0.6158 | 0.5573 / 0.6361 / 0.7275 |
| 160 | `spec-mtpe-n2-pr33778` | 0.4333 | 0.7965 / 0.6941 / 0.6036 | 0.5440 / 0.6243 / 0.7180 |

MTP's gain at a limit over its gain at 420 W, and MTP's energy per token over the baseline's at the limit, beta low / mid / high:

| limit, W | depth | gain over its gain at 420 W | energy over the baseline's |
|---|---|---|---|
| 420 | 1 | 1.0000 / 1.0000 / 1.0000 | 0.7813 / 0.7813 / 0.7813 |
| 420 | 2 | 1.0000 / 1.0000 / 1.0000 | 0.7606 / 0.7606 / 0.7606 |
| 350 | 1 | 0.9955 / 0.9928 / 0.9900 | 0.7719 / 0.7740 / 0.7761 |
| 350 | 2 | 0.9865 / 0.9785 / 0.9704 | 0.7335 / 0.7395 / 0.7457 |
| 280 | 1 | 0.9955 / 0.9928 / 0.9900 | 0.7719 / 0.7740 / 0.7761 |
| 280 | 2 | 0.9865 / 0.9785 / 0.9704 | 0.7335 / 0.7395 / 0.7457 |
| 220 | 1 | 0.9955 / 0.9928 / 0.9900 | 0.7719 / 0.7740 / 0.7761 |
| 220 | 2 | 0.9865 / 0.9785 / 0.9704 | 0.7335 / 0.7395 / 0.7457 |
| 160 | 1 | 0.9955 / 0.9928 / 0.9900 | 0.7719 / 0.7740 / 0.7761 |
| 160 | 2 | 0.9865 / 0.9785 / 0.9704 | 0.7335 / 0.7395 / 0.7457 |

At 420 W the energy ratio is Phase H's over the subset; below it the model scales each arm's power and rate as above. It sees only the power each arm draws at 420 W, not how the arm's work divides between the card's clocks and its memory.

## The schedule

Seed 20261219. The passes alternate descending and ascending. The six orders of the three arms fall in three pairs, an order and its reverse; for each limit the pairs come in an order drawn with the seed, and within each pair which order comes first is drawn too. Pass 1 takes the first pair's first order, pass 2 its reverse, pass 3 the second pair's first order, and so on.

| block | pass | limit, W | order |
|---|---|---|---|
| 1 | 1 | 420 | `spec-mtpe-n2-pr33778`, `spec-mtpe-n1-pr33778`, `baseline-pr33778` |
| 2 | 1 | 350 | `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778`, `baseline-pr33778` |
| 3 | 1 | 280 | `spec-mtpe-n1-pr33778`, `baseline-pr33778`, `spec-mtpe-n2-pr33778` |
| 4 | 1 | 220 | `spec-mtpe-n2-pr33778`, `baseline-pr33778`, `spec-mtpe-n1-pr33778` |
| 5 | 1 | 160 | `spec-mtpe-n1-pr33778`, `baseline-pr33778`, `spec-mtpe-n2-pr33778` |
| 6 | 2 | 160 | `spec-mtpe-n2-pr33778`, `baseline-pr33778`, `spec-mtpe-n1-pr33778` |
| 7 | 2 | 220 | `spec-mtpe-n1-pr33778`, `baseline-pr33778`, `spec-mtpe-n2-pr33778` |
| 8 | 2 | 280 | `spec-mtpe-n2-pr33778`, `baseline-pr33778`, `spec-mtpe-n1-pr33778` |
| 9 | 2 | 350 | `baseline-pr33778`, `spec-mtpe-n2-pr33778`, `spec-mtpe-n1-pr33778` |
| 10 | 2 | 420 | `baseline-pr33778`, `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778` |
| 11 | 3 | 420 | `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778`, `baseline-pr33778` |
| 12 | 3 | 350 | `spec-mtpe-n2-pr33778`, `spec-mtpe-n1-pr33778`, `baseline-pr33778` |
| 13 | 3 | 280 | `spec-mtpe-n2-pr33778`, `spec-mtpe-n1-pr33778`, `baseline-pr33778` |
| 14 | 3 | 220 | `baseline-pr33778`, `spec-mtpe-n2-pr33778`, `spec-mtpe-n1-pr33778` |
| 15 | 3 | 160 | `spec-mtpe-n2-pr33778`, `spec-mtpe-n1-pr33778`, `baseline-pr33778` |
| 16 | 4 | 160 | `baseline-pr33778`, `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778` |
| 17 | 4 | 220 | `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778`, `baseline-pr33778` |
| 18 | 4 | 280 | `baseline-pr33778`, `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778` |
| 19 | 4 | 350 | `baseline-pr33778`, `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778` |
| 20 | 4 | 420 | `baseline-pr33778`, `spec-mtpe-n2-pr33778`, `spec-mtpe-n1-pr33778` |
| 21 | 5 | 420 | `spec-mtpe-n2-pr33778`, `baseline-pr33778`, `spec-mtpe-n1-pr33778` |
| 22 | 5 | 350 | `spec-mtpe-n1-pr33778`, `baseline-pr33778`, `spec-mtpe-n2-pr33778` |
| 23 | 5 | 280 | `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778`, `baseline-pr33778` |
| 24 | 5 | 220 | `spec-mtpe-n2-pr33778`, `spec-mtpe-n1-pr33778`, `baseline-pr33778` |
| 25 | 5 | 160 | `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778`, `baseline-pr33778` |
| 26 | 6 | 160 | `baseline-pr33778`, `spec-mtpe-n2-pr33778`, `spec-mtpe-n1-pr33778` |
| 27 | 6 | 220 | `baseline-pr33778`, `spec-mtpe-n1-pr33778`, `spec-mtpe-n2-pr33778` |
| 28 | 6 | 280 | `baseline-pr33778`, `spec-mtpe-n2-pr33778`, `spec-mtpe-n1-pr33778` |
| 29 | 6 | 350 | `spec-mtpe-n2-pr33778`, `baseline-pr33778`, `spec-mtpe-n1-pr33778` |
| 30 | 6 | 420 | `spec-mtpe-n1-pr33778`, `baseline-pr33778`, `spec-mtpe-n2-pr33778` |

Every limit's mean block is 15.5, the run's middle, so a drift linear in time cancels in each limit's mean; at each limit every arm's mean position in its block is 2, the middle, and every arm takes every position twice; 420 W stands first and last.

## Predictions, as registered

Ranges are of point estimates rounded to two decimals, half up (analysis/d_report.py's round2), over beta low to high. A direction is predicted where the model at beta mid makes its verdict at least 0.8 likely at this design's precision; the probabilities follow each item.

1. The known negative holds for every arm: its rate in the last block (420 W) over its rate in the first, 90 % interval within 0.99 to 1.01; with no drift it holds with probability 1.000, 1.000, 1.000.
2. At every capped limit each arm's text equals its text at 420 W in the same pass in at least 98 % of its (prompt, pass) pairs. In Phase H each arm gave a prompt the same text in every block: 600 of 600, 600 of 600, 600 of 600 requests.
3. The instrument check holds at every limit: the 95 % interval of the mean of log(counter / integral) over the limit's arm-runs lies within 0.99 to 1.01.
4. Each arm's rate at a limit over its rate at 420 W rounds to: 350 W `baseline-pr33778` 1.00; 350 W `spec-mtpe-n1-pr33778` 0.99; 350 W `spec-mtpe-n2-pr33778` 0.97 to 0.99; 280 W `baseline-pr33778` 0.87 to 0.94; 280 W `spec-mtpe-n1-pr33778` 0.86 to 0.94; 280 W `spec-mtpe-n2-pr33778` 0.85 to 0.93; 220 W `baseline-pr33778` 0.75 to 0.88; 220 W `spec-mtpe-n1-pr33778` 0.75 to 0.88; 220 W `spec-mtpe-n2-pr33778` 0.73 to 0.87; 160 W `baseline-pr33778` 0.62 to 0.81; 160 W `spec-mtpe-n1-pr33778` 0.62 to 0.80; 160 W `spec-mtpe-n2-pr33778` 0.60 to 0.80. Lower than at 420 W: 350 W `spec-mtpe-n1-pr33778`, 350 W `spec-mtpe-n2-pr33778`, 280 W `baseline-pr33778`, 280 W `spec-mtpe-n1-pr33778`, 280 W `spec-mtpe-n2-pr33778`, 220 W `baseline-pr33778`, 220 W `spec-mtpe-n1-pr33778`, 220 W `spec-mtpe-n2-pr33778`, 160 W `baseline-pr33778`, 160 W `spec-mtpe-n1-pr33778`, 160 W `spec-mtpe-n2-pr33778`; no direction predicted: 350 W `baseline-pr33778`. Probability of the verdict at beta mid: 350 W `baseline-pr33778` 0.019; 350 W `spec-mtpe-n1-pr33778` 0.975; 350 W `spec-mtpe-n2-pr33778` 1.000; 280 W `baseline-pr33778` 1.000; 280 W `spec-mtpe-n1-pr33778` 1.000; 280 W `spec-mtpe-n2-pr33778` 1.000; 220 W `baseline-pr33778` 1.000; 220 W `spec-mtpe-n1-pr33778` 1.000; 220 W `spec-mtpe-n2-pr33778` 1.000; 160 W `baseline-pr33778` 1.000; 160 W `spec-mtpe-n1-pr33778` 1.000; 160 W `spec-mtpe-n2-pr33778` 1.000.
5. MTP's gain at a limit over its gain at 420 W rounds to: 350 W depth 1 0.99 to 1.00; 350 W depth 2 0.97 to 0.99; 280 W depth 1 0.99 to 1.00; 280 W depth 2 0.97 to 0.99; 220 W depth 1 0.99 to 1.00; 220 W depth 2 0.97 to 0.99; 160 W depth 1 0.99 to 1.00; 160 W depth 2 0.97 to 0.99. Falls: 350 W depth 1, 350 W depth 2, 280 W depth 1, 280 W depth 2, 220 W depth 1, 220 W depth 2, 160 W depth 1, 160 W depth 2. Probability of the verdict at beta mid: 350 W depth 1 0.998; 350 W depth 2 1.000; 280 W depth 1 0.998; 280 W depth 2 1.000; 220 W depth 1 0.998; 220 W depth 2 1.000; 160 W depth 1 0.998; 160 W depth 2 1.000.
6. Each arm's decode-window energy per token at a limit over its own at 420 W rounds to: 350 W `baseline-pr33778` 1.00; 350 W `spec-mtpe-n1-pr33778` 0.99; 350 W `spec-mtpe-n2-pr33778` 0.96 to 0.98; 280 W `baseline-pr33778` 0.85 to 0.91; 280 W `spec-mtpe-n1-pr33778` 0.84 to 0.91; 280 W `spec-mtpe-n2-pr33778` 0.82 to 0.90; 220 W `baseline-pr33778` 0.71 to 0.83; 220 W `spec-mtpe-n1-pr33778` 0.70 to 0.83; 220 W `spec-mtpe-n2-pr33778` 0.69 to 0.81; 160 W `baseline-pr33778` 0.56 to 0.73; 160 W `spec-mtpe-n1-pr33778` 0.56 to 0.73; 160 W `spec-mtpe-n2-pr33778` 0.54 to 0.72. Lower than at 420 W: 350 W `spec-mtpe-n2-pr33778`, 280 W `baseline-pr33778`, 280 W `spec-mtpe-n1-pr33778`, 280 W `spec-mtpe-n2-pr33778`, 220 W `baseline-pr33778`, 220 W `spec-mtpe-n1-pr33778`, 220 W `spec-mtpe-n2-pr33778`, 160 W `baseline-pr33778`, 160 W `spec-mtpe-n1-pr33778`, 160 W `spec-mtpe-n2-pr33778`; no direction predicted: 350 W `baseline-pr33778`, 350 W `spec-mtpe-n1-pr33778`. Probability of the verdict at beta mid: 350 W `baseline-pr33778` 0.000; 350 W `spec-mtpe-n1-pr33778` 0.070; 350 W `spec-mtpe-n2-pr33778` 0.930; 280 W `baseline-pr33778` 1.000; 280 W `spec-mtpe-n1-pr33778` 1.000; 280 W `spec-mtpe-n2-pr33778` 1.000; 220 W `baseline-pr33778` 1.000; 220 W `spec-mtpe-n1-pr33778` 1.000; 220 W `spec-mtpe-n2-pr33778` 1.000; 160 W `baseline-pr33778` 1.000; 160 W `spec-mtpe-n1-pr33778` 1.000; 160 W `spec-mtpe-n2-pr33778` 1.000.
7. MTP saves decode-window energy per token: 420 W depth 1, 420 W depth 2, 350 W depth 1, 350 W depth 2, 280 W depth 1, 280 W depth 2, 220 W depth 1, 220 W depth 2, 160 W depth 1, 160 W depth 2. Probability of the verdict at beta mid: 420 W depth 1 1.000; 420 W depth 2 1.000; 350 W depth 1 1.000; 350 W depth 2 1.000; 280 W depth 1 1.000; 280 W depth 2 1.000; 220 W depth 1 1.000; 220 W depth 2 1.000; 160 W depth 1 1.000; 160 W depth 2 1.000. The model puts MTP's over the baseline's at: 420 W depth 1 0.78; 420 W depth 2 0.76; 350 W depth 1 0.77 to 0.78; 350 W depth 2 0.73 to 0.75; 280 W depth 1 0.77 to 0.78; 280 W depth 2 0.73 to 0.75; 220 W depth 1 0.77 to 0.78; 220 W depth 2 0.73 to 0.75; 160 W depth 1 0.77 to 0.78; 160 W depth 2 0.73 to 0.75. These magnitudes are not scored: they rest on Phase H's averaged `power.draw`, which qwen3.8 found short of the instantaneous field by more on its faster arms, so field 186 may put them higher.
