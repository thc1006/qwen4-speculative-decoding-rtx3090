# Phase K: predictions and planning figures

Written by `analysis/k2_predictions.py`. A derivation, not evidence; every input is named where it is read. `--section` prints PREREGISTRATION.md's Phase K section that these figures support.

## Inputs from Phase M

`results/m1_20261210_164550`: 100 prompts, 10 blocks, every request of `baseline-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207` and `spec-mtpe-n3-pr33778-mtp1207` counted. Power is the 1 s trace's `power.draw`: the mean of the samples inside a request's decode window (the sample nearest its middle when none falls inside), the window placed as `analysis/g_more.py` places it.

By block, over all 100 prompts: each arm's position in its block (1 to 10), and the mean power and temperature in its decode windows.

| arm | block 0 | block 1 | block 2 | block 3 | block 4 | block 5 | block 6 | block 7 | block 8 | block 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline-pr33778-mtp1207` | 2: 350.8 W, 79.3 C | 6: 353.9 W, 80.1 C | 9: 354.4 W, 80.2 C | 4: 352.6 W, 80.3 C | 1: 354.0 W, 80.2 C | 3: 352.5 W, 80.6 C | 5: 352.4 W, 80.6 C | 8: 352.5 W, 80.1 C | 7: 346.2 W, 79.3 C | 10: 352.3 W, 80.0 C |
| `spec-mtpe-n1-pr33778-mtp1207` | 1: 346.1 W, 72.5 C | 4: 358.9 W, 80.1 C | 10: 358.2 W, 80.5 C | 2: 359.5 W, 80.6 C | 3: 357.7 W, 80.5 C | 5: 359.0 W, 80.7 C | 7: 361.0 W, 80.4 C | 6: 362.3 W, 82.3 C | 9: 358.5 W, 80.0 C | 8: 356.9 W, 80.0 C |
| `spec-mtpe-n2-pr33778-mtp1207` | 3: 370.7 W, 80.7 C | 2: 373.2 W, 80.6 C | 8: 369.7 W, 80.7 C | 1: 369.3 W, 81.0 C | 5: 372.1 W, 81.2 C | 7: 372.8 W, 81.2 C | 9: 373.8 W, 80.8 C | 4: 372.8 W, 81.1 C | 10: 372.0 W, 80.8 C | 6: 371.7 W, 80.7 C |
| `spec-mtpe-n3-pr33778-mtp1207` | 5: 379.9 W, 80.5 C | 1: 380.0 W, 80.8 C | 6: 381.3 W, 80.7 C | 3: 381.7 W, 81.0 C | 7: 384.9 W, 81.3 C | 9: 381.4 W, 81.1 C | 10: 382.2 W, 81.3 C | 2: 382.3 W, 81.1 C | 8: 380.9 W, 80.8 C | 4: 380.5 W, 80.8 C |

Phase M's session opened with `spec-mtpe-n1-pr33778-mtp1207` from a card at 41 C; its first 1 s sample within 2 C of the median decode-window temperature of blocks 1 to 9 (81 C) came 3.9 min after the first decode window began. Every figure below uses blocks 1 to 9; Phase K runs a warm-up arm-run, `baseline-pr33778-mtp1207` at 420 W over the 100 prompts, about 5.8 min, before its first block.

| arm | mean tokens | at the 512-token cap | rate, tok/s | decode-window power, W | power cap in, % of samples | arm-run, min | arm-run power, W | energy per token over the arm-run, J | decode windows' share |
|---|---|---|---|---|---|---|---|---|---|
| `baseline-pr33778-mtp1207` | 393.4 | 53 | 123.1 | 352.1 | 4.1 | 5.51 | 352.3 | 2.961 | 0.967 |
| `spec-mtpe-n1-pr33778-mtp1207` | 400.5 | 55 | 158.1 | 358.7 | 3.9 | 4.47 | 359.1 | 2.407 | 0.956 |
| `spec-mtpe-n2-pr33778-mtp1207` | 401.6 | 56 | 176.5 | 371.2 | 5.3 | 4.11 | 371.8 | 2.281 | 0.952 |
| `spec-mtpe-n3-pr33778-mtp1207` | 399.2 | 55 | 178.8 | 380.4 | 5.2 | 4.09 | 381.7 | 2.348 | 0.951 |

The rate is the geometric mean of `predicted_n / predicted_ms`. An arm-run's span runs from its first request's start to its last response; its energy is the trapezoid of the 1 s samples over it, over the tokens its requests generated, and the share is the part of it inside decode windows.

Each depth against no speculation and against the others, blocks 1 to 9 (Phase M's estimator on the rate; the mean over blocks of the log ratio of the arm-runs' energy per token, with its SD over blocks):

| contrast | rate | s2_prompt | s2_block | s2_resid | energy per token | SD over blocks |
|---|---|---|---|---|---|---|
| `spec-mtpe-n1-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 1.2843 | 3.035e-03 | 4.986e-06 | 2.692e-05 | 0.8129 | 0.92 % |
| `spec-mtpe-n2-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 1.4333 | 1.367e-02 | 8.297e-06 | 2.657e-05 | 0.7706 | 0.80 % |
| `spec-mtpe-n3-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 1.4524 | 2.796e-02 | 1.085e-06 | 2.489e-05 | 0.7930 | 0.75 % |
| `spec-mtpe-n2-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 1.1160 | 4.992e-03 | 1.152e-05 | 4.482e-05 | 0.9480 | 0.61 % |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 1.1309 | 1.391e-02 | 3.334e-06 | 3.887e-05 | 0.9755 | 0.57 % |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n2-pr33778-mtp1207` | 1.0133 | 4.481e-03 | 1.093e-05 | 4.097e-05 | 1.0290 | 0.33 % |

One arm against itself over blocks (the terms an across-limit comparison uses): `baseline-pr33778-mtp1207` rate s2_block 5.953e-07, s2_resid 6.150e-06, energy SD 0.69 %; `spec-mtpe-n1-pr33778-mtp1207` rate s2_block 5.659e-06, s2_resid 1.962e-05, energy SD 0.64 %; `spec-mtpe-n2-pr33778-mtp1207` rate s2_block 9.234e-06, s2_resid 2.185e-05, energy SD 0.46 %; `spec-mtpe-n3-pr33778-mtp1207` rate s2_block 9.612e-07, s2_resid 1.901e-05, energy SD 0.36 %.

Before the first server started, with nothing on the card, it drew 32.0 W over 40 samples.

Phase I's report (`analysis/i_report_i1_20261212_075103.md`, responses of up to 2,048 tokens, streamed), decode windows: `baseline-pr33778-mtp1207` 352 W, the power cap in 86 of 3628 samples; `spec-mtpe-n1-pr33778-mtp1207` 359 W, the power cap in 73 of 2991 samples; `spec-mtpe-n2-pr33778-mtp1207` 373 W, the power cap in 56 of 2684 samples; `spec-mtpe-n3-pr33778-mtp1207` 384 W, the power cap in 193 of 2718 samples.

Phase M's decode windows, blocks 1 to 9, the 1 s trace's clock event reasons: samples with software thermal slowdown (0x20), hardware thermal slowdown (0x40) and the hardware power brake (0x80), and the highest temperature: `baseline-pr33778-mtp1207` 0, 0 and 0 of 2887, 83 C; `spec-mtpe-n1-pr33778-mtp1207` 25, 0 and 0 of 2288, 84 C; `spec-mtpe-n2-pr33778-mtp1207` 5, 0 and 0 of 2115, 83 C; `spec-mtpe-n3-pr33778-mtp1207` 20, 0 and 0 of 2101, 83 C. Over the four arms, 0.53 % of the samples had software thermal slowdown.

Between Phase M's adjacent arm-runs (all ten arms, a gap of at most 60 s), while one server stopped and the next started and warmed up, a median of 17.5 s, the card's 1 s temperature fell by 11 to 14 C (median 13 C) from the end of the first arm-run to its lowest within the gap and the minute after, over 99 such gaps.

In Phase M each arm's text (reasoning and answer, as Phase A reads it) in blocks 2 to 9 against its text in block 1, the same prompt: `baseline-pr33778-mtp1207` 800 of 800 the same; `spec-mtpe-n1-pr33778-mtp1207` 800 of 800 the same; `spec-mtpe-n2-pr33778-mtp1207` 800 of 800 the same; `spec-mtpe-n3-pr33778-mtp1207` 800 of 800 the same.

## Inputs from Phase L1's power block

`results/l1_20261205_004021`: llama-bench tg128 on the old file, with the clock offsets; the median of the 1 s samples in each tg128 window.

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

Over the two rounds tg128 at 220 W kept 0.853 of its rate at 420 W. Where the cap bound the card drew 0.992 of the limit (kappa). Beta, the rate at L over the rate at 420 W in the same round against the power the cap left: 280 W round 1 0.754; 280 W round 2 -0.168; 220 W round 1 0.604; 220 W round 2 0.272. The range used is 220 W's two rounds, 0.272 to 0.604, 0.437 from their means. At 280 W the cap left x = 0.878 and 0.888 in the two rounds, so log x is small, while tg128 moved by 4.1 % between the two rounds at a limit that did not bind (420 or 350 W, the most of the two): beta at 280 W is that noise over a small log x.

The model: an arm that draws P0 in its decode windows at 420 W is left x = kappa L / P0 of that power by a cap L below it (x = 1 otherwise); its rate falls to x ** beta of its rate at 420 W, and its decode windows' energy per token to x ** (1 - beta); the rest of an arm-run's energy (prefill and the gaps) is taken as unchanged. 250 W lies between limits L1 ran; L1 ran llama-bench on the old file with the offsets, no MTP.

| limit, W | x, `baseline-pr33778-mtp1207` | x, `spec-mtpe-n1-pr33778-mtp1207` | x, `spec-mtpe-n2-pr33778-mtp1207` | x, `spec-mtpe-n3-pr33778-mtp1207` |
|---|---|---|---|---|
| 420 | 1.000 | 1.000 | 1.000 | 1.000 |
| 350 | 0.986 | 0.968 | 0.936 | 0.913 |
| 280 | 0.789 | 0.775 | 0.749 | 0.730 |
| 250 | 0.705 | 0.692 | 0.668 | 0.652 |
| 220 | 0.620 | 0.609 | 0.588 | 0.574 |

## The energy readings: the probes

`analysis/diag/nvml_energy_reads_loaded/report.md` (`analysis/diag/nvml_energy_reads.py --loaded`): the #33778 build's llama-bench on the new file, decoding, at 420, 280 and 220 W with the clock offsets as booted. Counter over the field-186 integral, % (median, lowest, highest) and the largest distance from 100 % of the log ratio, by limit and window length; counter over the 1 s power:

| limit, W | window, s | windows | counter / field 186, % | largest distance, % | counter / 1 s power, % |
|---|---|---|---|---|---|
| 420 | 1 | 10 | 98.83 (97.56 to 100.05) | 2.48 | 98.89 (97.57 to 99.84) |
| 420 | 10 | 6 | 99.85 (99.79 to 100.04) | 0.21 | 99.82 (99.75 to 99.94) |
| 420 | 60 | 4 | 99.88 (99.85 to 100.05) | 0.15 | 99.93 (99.93 to 100.10) |
| 420 | 300 | 2 | 99.96 (99.93 to 99.99) | 0.07 | 99.97 (99.96 to 99.99) |
| 280 | 1 | 10 | 98.62 (97.42 to 99.78) | 2.62 | 98.61 (97.61 to 99.82) |
| 280 | 10 | 6 | 99.91 (99.57 to 100.81) | 0.81 | 99.87 (99.76 to 100.87) |
| 280 | 60 | 4 | 99.94 (99.92 to 99.96) | 0.08 | 99.93 (99.92 to 99.94) |
| 280 | 300 | 2 | 100.00 (100.00 to 100.00) | 0.00 | 99.98 (99.98 to 99.98) |
| 220 | 1 | 10 | 98.91 (97.53 to 107.88) | 7.58 | 98.70 (97.23 to 107.93) |
| 220 | 10 | 6 | 99.66 (99.54 to 99.96) | 0.47 | 99.79 (99.71 to 99.83) |
| 220 | 60 | 4 | 99.87 (99.85 to 99.90) | 0.15 | 99.89 (99.85 to 99.92) |
| 220 | 300 | 2 | 99.97 (99.96 to 99.97) | 0.04 | 99.97 (99.97 to 99.97) |
| all | 1 | 30 | 98.83 (97.42 to 107.88) | 7.58 | 98.89 (97.23 to 107.93) |
| all | 10 | 18 | 99.80 (99.54 to 100.81) | 0.81 | 99.81 (99.71 to 100.87) |
| all | 60 | 12 | 99.89 (99.85 to 100.05) | 0.15 | 99.93 (99.85 to 100.10) |
| all | 300 | 6 | 99.98 (99.93 to 100.00) | 0.07 | 99.98 (99.96 to 99.99) |

The 60 s windows without field-186 reads: counter over the 1 s power 99.93 % (99.85 to 100.08, 6 windows), against 99.93 % (99.85 to 100.10) in the 60 s windows that read it.
Mean power over the windows: 366.0 W at 420 W, 279.2 W at 280 W, 219.5 W at 220 W.

The counter over the 1 s power, the largest distance of the log ratio over the windows of 60 s or more, with or without field-186 reads: 0.15 %.

Field 186 in the probe: 26,236 of 32,796 consecutive reads repeated the one before; its value changed 6,560 times, 6,538 of the 6,559 intervals between changes within 0.05 s of 0.5 s (median 0.500 s). NVML's timestamp of a read lay 0.4 to 1.1 ms before the midpoint of the call: it is the time of the query, not of the measurement. Over the 1 s windows the largest distance, 7.58 %, is one window, the probe's last (220 W): the counter 107.88 % of the field-186 integral and 107.93 % of the 1 s power. Without it the largest is 2.62 %, the SD 0.78 % (with it 1.81 %), the median -1.18 %. Field 186's times moved by -0.5 s, -0.2 s, +0.2 s, +0.5 s move those other 1 s ratios by at most 2.61 %, 0.30 %, 0.26 %, 0.38 % respectively.

After each change of the limit in the probe (its reads of nvmlDeviceGetPowerUsage every 0.25 s): the last temperature before the change and the first after, the seconds between, the time until the 1 s temperatures over the last 120 s lay within 1 C of each other, the temperature and SM clock then, and the temperature 300 s after the change: 420 to 280 W 81 to 78 C in 1.6 s, settled after 205 s at 72 C, 1830 to 1845 MHz, 72 C; 280 to 220 W 72 to 71 C in 1.2 s, settled after 196 s at 65 C, 1575 to 1620 MHz, 65 C. With a span of 60 s: 420 to 280 W 72 s, 78 to 74 C; 280 to 220 W 103 s, 71 to 66 C, after which the temperature still fell.

The tolerance between the two readings of a window: the largest |log(counter / field 186)| over the probe's windows of 60 s or more, 0.152 %, times 2, rounded up to 0.1 %: 0.4 %.

The probe ran at commit 442a3c6; NVML gave the card's power limit as 100 to 450 W, default 420 W. `nvml.h` of the CUDA 13.3 toolkit says of nvmlDeviceGetPowerUsage: "On Ampere (except GA100) or newer GPUs, the API returns power averaged over 1 sec interval", and gives an accuracy, +/- 5 %, for Fermi and Kepler alone; of nvmlDeviceGetTotalEnergyConsumption it gives no accuracy.

The limit's changes in the probe, from `-pl` until power.limit, enforced.power.limit and NVML's enforced value all read it: to 280 W 0.54 s, to 220 W 0.54 s, to 420 W 0.53 s. In its stopped first run (`analysis/diag/nvml_energy_reads_loaded_stopped_20261213`) the read-backs that came within the same second of `-pl` read: set 280 W, power.limit 280, enforced 420; set 420 W, power.limit 420, enforced 280.

The idle probe (`analysis/diag/nvml_energy_reads_output.txt`) puts at most 1.96 J, or 60.6 ms of the card's power, on one read of the counter. Two reads a window cost the window with the least energy here (62.1 kJ, at 220 W) 0.006 % of it, or the shortest (`spec-mtpe-n3-pr33778-mtp1207` at 420 W, 245 s) 0.049 %, both under the tolerance.

## The schedule

4 passes, alternately descending and ascending; at each limit the rows of a 4 x 4 Williams square, one a pass, in an order drawn with seed 20261224, drawn again from the same generator until the arms first after a change meet the rule: draw 30 was the first that did. 16 blocks start after a change of the limit.

| block | pass | limit, W | arms in order |
|---|---|---|---|
| 1 | 1 | 420 | `spec-mtpe-n1-pr33778-mtp1207`, `baseline-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207` |
| 2 | 1 | 350 | `spec-mtpe-n1-pr33778-mtp1207`, `baseline-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207` |
| 3 | 1 | 280 | `baseline-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207` |
| 4 | 1 | 250 | `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207`, `baseline-pr33778-mtp1207` |
| 5 | 1 | 220 | `baseline-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207` |
| 6 | 2 | 220 | `spec-mtpe-n3-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `baseline-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207` |
| 7 | 2 | 250 | `baseline-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207` |
| 8 | 2 | 280 | `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207`, `baseline-pr33778-mtp1207` |
| 9 | 2 | 350 | `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207`, `baseline-pr33778-mtp1207` |
| 10 | 2 | 420 | `baseline-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207` |
| 11 | 3 | 420 | `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207`, `baseline-pr33778-mtp1207` |
| 12 | 3 | 350 | `spec-mtpe-n3-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `baseline-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207` |
| 13 | 3 | 280 | `spec-mtpe-n1-pr33778-mtp1207`, `baseline-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207` |
| 14 | 3 | 250 | `spec-mtpe-n3-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `baseline-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207` |
| 15 | 3 | 220 | `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207`, `baseline-pr33778-mtp1207` |
| 16 | 4 | 220 | `spec-mtpe-n1-pr33778-mtp1207`, `baseline-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207` |
| 17 | 4 | 250 | `spec-mtpe-n1-pr33778-mtp1207`, `baseline-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207` |
| 18 | 4 | 280 | `spec-mtpe-n3-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `baseline-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207` |
| 19 | 4 | 350 | `baseline-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207` |
| 20 | 4 | 420 | `spec-mtpe-n3-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`, `baseline-pr33778-mtp1207`, `spec-mtpe-n1-pr33778-mtp1207` |

The arm-runs that run on the settled server, first in a block entered by a change: 420 W no speculation and depth 3; 350 W depth 1, depth 2, depth 3 and no speculation; 280 W no speculation, depth 2, depth 1 and depth 3; 250 W depth 2, no speculation, depth 3 and depth 1; 220 W no speculation and depth 2.

The arms first in a block entered by a step down and by a step up: 350 W down depth 1 and depth 3, up depth 2 and no speculation; 280 W down no speculation and depth 1, up depth 2 and depth 3; 250 W down depth 2 and depth 3, up no speculation and depth 1; 220 W down no speculation and depth 2, entered by no step up.

## Precision

Levels from a family-wise 0.05, Bonferroni within each family: question 1, 99.83 % (6 pairs at 5 limits, the rate and the energy each a family); question 2, one-sided 97.5 % (Phase A's 95 %, over the two other depths); question 3, 99.69 % (4 arms at 4 limits), and for the limit of least energy one-sided 98.75 % (Phase A's 95 %, over the four other limits). Half-widths with 100 prompts and 4 passes; the rate by Phase A's estimator with Phase M's terms, the energy over the passes' windows with 3 degrees of freedom (t 10.87 at question 1's level).

| contrast | rate, question 1 | energy, question 1 |
|---|---|---|
| `spec-mtpe-n1-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 1.82 % | 4.99 % |
| `spec-mtpe-n2-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 3.81 % | 4.35 % |
| `spec-mtpe-n3-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 5.41 % | 4.05 % |
| `spec-mtpe-n2-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 2.35 % | 3.30 % |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 3.83 % | 3.08 % |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n2-pr33778-mtp1207` | 2.23 % | 1.79 % |

Across limits, an arm at a capped limit over itself at 420 W in the same pass (question 3; the rate with a prompt term of beta high times the log SD of the arm's decode power over prompts):

| arm | log SD of power over prompts | rate | energy |
|---|---|---|---|
| `baseline-pr33778-mtp1207` | 0.64 % | 0.31 % | 4.30 % |
| `spec-mtpe-n1-pr33778-mtp1207` | 0.65 % | 1.28 % | 3.98 % |
| `spec-mtpe-n2-pr33778-mtp1207` | 1.04 % | 1.58 % | 2.83 % |
| `spec-mtpe-n3-pr33778-mtp1207` | 1.14 % | 0.40 % | 2.23 % |

The known negative, each arm's last 420 W arm-run over its first: 90 % half-width and the probability that it lies within 0.99 to 1.01 with nothing drifting: `baseline-pr33778-mtp1207` 0.06 % (1.000); `spec-mtpe-n1-pr33778-mtp1207` 0.10 % (0.991); `spec-mtpe-n2-pr33778-mtp1207` 0.11 % (0.959); `spec-mtpe-n3-pr33778-mtp1207` 0.10 % (1.000).

## The model by limit

Each arm at a limit over itself at 420 W (beta low / mid / high):

| arm | limit, W | rate | energy per token |
|---|---|---|---|
| `baseline-pr33778-mtp1207` | 350 | 0.9963 / 0.9941 / 0.9918 | 0.9904 / 0.9926 / 0.9948 |
| `baseline-pr33778-mtp1207` | 280 | 0.9376 / 0.9018 / 0.8668 | 0.8468 / 0.8792 / 0.9134 |
| `baseline-pr33778-mtp1207` | 250 | 0.9092 / 0.8583 / 0.8095 | 0.7824 / 0.8268 / 0.8747 |
| `baseline-pr33778-mtp1207` | 220 | 0.8781 / 0.8117 / 0.7493 | 0.7157 / 0.7716 / 0.8331 |
| `spec-mtpe-n1-pr33778-mtp1207` | 350 | 0.9913 / 0.9861 / 0.9808 | 0.9779 / 0.9829 / 0.9879 |
| `spec-mtpe-n1-pr33778-mtp1207` | 280 | 0.9329 / 0.8945 / 0.8572 | 0.8380 / 0.8720 / 0.9081 |
| `spec-mtpe-n1-pr33778-mtp1207` | 250 | 0.9046 / 0.8514 / 0.8005 | 0.7751 / 0.8208 / 0.8702 |
| `spec-mtpe-n1-pr33778-mtp1207` | 220 | 0.8737 / 0.8051 / 0.7410 | 0.7102 / 0.7669 / 0.8294 |
| `spec-mtpe-n2-pr33778-mtp1207` | 350 | 0.9821 / 0.9714 / 0.9607 | 0.9551 / 0.9651 / 0.9753 |
| `spec-mtpe-n2-pr33778-mtp1207` | 280 | 0.9243 / 0.8812 / 0.8396 | 0.8191 / 0.8568 / 0.8969 |
| `spec-mtpe-n2-pr33778-mtp1207` | 250 | 0.8962 / 0.8387 / 0.7841 | 0.7581 / 0.8068 / 0.8596 |
| `spec-mtpe-n2-pr33778-mtp1207` | 220 | 0.8656 / 0.7932 / 0.7258 | 0.6951 / 0.7541 / 0.8195 |
| `spec-mtpe-n3-pr33778-mtp1207` | 350 | 0.9756 / 0.9611 / 0.9466 | 0.9391 / 0.9525 / 0.9663 |
| `spec-mtpe-n3-pr33778-mtp1207` | 280 | 0.9181 / 0.8719 / 0.8273 | 0.8056 / 0.8457 / 0.8887 |
| `spec-mtpe-n3-pr33778-mtp1207` | 250 | 0.8902 / 0.8298 / 0.7726 | 0.7456 / 0.7964 / 0.8518 |
| `spec-mtpe-n3-pr33778-mtp1207` | 220 | 0.8598 / 0.7847 / 0.7152 | 0.6837 / 0.7445 / 0.8121 |

Each pair at each limit (beta low / mid / high):

| contrast | limit, W | rate | energy per token |
|---|---|---|---|
| `spec-mtpe-n1-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 420 | 1.2843 / 1.2843 / 1.2843 | 0.8129 / 0.8129 / 0.8129 |
| `spec-mtpe-n1-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 350 | 1.2778 / 1.2739 / 1.2700 | 0.8026 / 0.8049 / 0.8072 |
| `spec-mtpe-n1-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 280 | 1.2778 / 1.2739 / 1.2700 | 0.8043 / 0.8062 / 0.8082 |
| `spec-mtpe-n1-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 250 | 1.2778 / 1.2739 / 1.2700 | 0.8053 / 0.8070 / 0.8086 |
| `spec-mtpe-n1-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 220 | 1.2778 / 1.2739 / 1.2700 | 0.8066 / 0.8078 / 0.8092 |
| `spec-mtpe-n2-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 420 | 1.4333 / 1.4333 / 1.4333 | 0.7706 / 0.7706 / 0.7706 |
| `spec-mtpe-n2-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 350 | 1.4129 / 1.4007 / 1.3883 | 0.7431 / 0.7492 / 0.7555 |
| `spec-mtpe-n2-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 280 | 1.4129 / 1.4007 / 1.3883 | 0.7454 / 0.7509 / 0.7566 |
| `spec-mtpe-n2-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 250 | 1.4129 / 1.4007 / 1.3883 | 0.7467 / 0.7519 / 0.7573 |
| `spec-mtpe-n2-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 220 | 1.4129 / 1.4007 / 1.3883 | 0.7483 / 0.7530 / 0.7580 |
| `spec-mtpe-n3-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 420 | 1.4524 / 1.4524 / 1.4524 | 0.7930 / 0.7930 / 0.7930 |
| `spec-mtpe-n3-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 350 | 1.4222 / 1.4042 / 1.3862 | 0.7518 / 0.7609 / 0.7703 |
| `spec-mtpe-n3-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 280 | 1.4222 / 1.4042 / 1.3862 | 0.7543 / 0.7628 / 0.7715 |
| `spec-mtpe-n3-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 250 | 1.4222 / 1.4042 / 1.3862 | 0.7557 / 0.7638 / 0.7722 |
| `spec-mtpe-n3-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 220 | 1.4222 / 1.4042 / 1.3862 | 0.7575 / 0.7650 / 0.7730 |
| `spec-mtpe-n2-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 420 | 1.1160 / 1.1160 / 1.1160 | 0.9480 / 0.9480 / 0.9480 |
| `spec-mtpe-n2-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 350 | 1.1057 / 1.0995 / 1.0932 | 0.9258 / 0.9308 / 0.9359 |
| `spec-mtpe-n2-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 280 | 1.1057 / 1.0995 / 1.0932 | 0.9267 / 0.9314 / 0.9362 |
| `spec-mtpe-n2-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 250 | 1.1057 / 1.0995 / 1.0932 | 0.9272 / 0.9317 / 0.9365 |
| `spec-mtpe-n2-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 220 | 1.1057 / 1.0995 / 1.0932 | 0.9278 / 0.9321 / 0.9367 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 420 | 1.1309 / 1.1309 / 1.1309 | 0.9755 / 0.9755 / 0.9755 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 350 | 1.1129 / 1.1022 / 1.0915 | 0.9368 / 0.9454 / 0.9542 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 280 | 1.1129 / 1.1022 / 1.0915 | 0.9378 / 0.9461 / 0.9547 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 250 | 1.1129 / 1.1022 / 1.0915 | 0.9384 / 0.9465 / 0.9549 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 220 | 1.1129 / 1.1022 / 1.0915 | 0.9391 / 0.9470 / 0.9552 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n2-pr33778-mtp1207` | 420 | 1.0133 / 1.0133 / 1.0133 | 1.0290 / 1.0290 / 1.0290 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n2-pr33778-mtp1207` | 350 | 1.0066 / 1.0025 / 0.9984 | 1.0118 / 1.0157 / 1.0196 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n2-pr33778-mtp1207` | 280 | 1.0066 / 1.0025 / 0.9984 | 1.0120 / 1.0158 / 1.0197 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n2-pr33778-mtp1207` | 250 | 1.0066 / 1.0025 / 0.9984 | 1.0121 / 1.0158 / 1.0197 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n2-pr33778-mtp1207` | 220 | 1.0066 / 1.0025 / 0.9984 | 1.0122 / 1.0159 / 1.0197 |

## Probabilities under the model

The least over beta low, mid and high of the probability that a verdict shows the model's direction; a direction is predicted where it is at least 0.8.

| contrast | 420 W, rate / energy | 350 W, rate / energy | 280 W, rate / energy | 250 W, rate / energy | 220 W, rate / energy |
|---|---|---|---|---|---|
| `spec-mtpe-n1-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `spec-mtpe-n2-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `spec-mtpe-n3-pr33778-mtp1207` over `baseline-pr33778-mtp1207` | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `spec-mtpe-n2-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 1.000 / 0.948 | 1.000 / 0.992 | 1.000 / 0.992 | 1.000 / 0.991 | 1.000 / 0.991 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n1-pr33778-mtp1207` | 1.000 / 0.416 | 1.000 / 0.922 | 1.000 / 0.917 | 1.000 / 0.914 | 1.000 / 0.911 |
| `spec-mtpe-n3-pr33778-mtp1207` over `spec-mtpe-n2-pr33778-mtp1207` | 0.100 / 0.944 | 0.002 / 0.273 | 0.002 / 0.283 | 0.002 / 0.289 | 0.002 / 0.296 |

Question 3, each arm at a limit against itself at 420 W, lower (rate / energy):

| arm | 350 W | 280 W | 250 W | 220 W |
|---|---|---|---|---|
| `baseline-pr33778-mtp1207` | 0.557 / 0.008 | 1.000 / 0.995 | 1.000 / 1.000 | 1.000 / 1.000 |
| `spec-mtpe-n1-pr33778-mtp1207` | 0.244 / 0.048 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `spec-mtpe-n2-pr33778-mtp1207` | 0.622 / 0.493 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `spec-mtpe-n3-pr33778-mtp1207` | 1.000 / 0.925 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

Question 2, the share of draws in which Phase A's form gives depth 2 (the least over the betas), 20,000 draws: 420 W rate 0.998, energy 1.000; 350 W rate 1.000, energy 1.000; 280 W rate 1.000, energy 1.000; 250 W rate 1.000, energy 1.000; 220 W rate 1.000, energy 1.000.

The least-energy limit by Phase A's form over limits is 220 W with probability (the least over the betas): `baseline-pr33778-mtp1207` 0.848; `spec-mtpe-n1-pr33778-mtp1207` 0.880; `spec-mtpe-n2-pr33778-mtp1207` 0.987; `spec-mtpe-n3-pr33778-mtp1207` 0.999.

Question 3, the highest limit at which the rate is shown lower than at 420 W, by simulation, 20,000 draws a beta, the share at beta low / mid / high:

| arm | 350 W | 280 W | 250 W | 220 W | none |
|---|---|---|---|---|---|
| `baseline-pr33778-mtp1207` | 0.551 / 0.982 / 1.000 | 0.449 / 0.018 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| `spec-mtpe-n1-pr33778-mtp1207` | 0.246 / 0.642 / 0.922 | 0.754 / 0.358 / 0.078 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| `spec-mtpe-n2-pr33778-mtp1207` | 0.621 / 0.971 / 1.000 | 0.379 / 0.029 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| `spec-mtpe-n3-pr33778-mtp1207` | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |

## Cost

Minutes an arm-run and a block at each limit, beta mid / high / 1:

| limit, W | `baseline-pr33778-mtp1207` | `spec-mtpe-n1-pr33778-mtp1207` | `spec-mtpe-n2-pr33778-mtp1207` | `spec-mtpe-n3-pr33778-mtp1207` | a block |
|---|---|---|---|---|---|
| 420 | 5.8 / 5.8 / 5.8 | 4.8 / 4.8 / 4.8 | 4.4 / 4.4 / 4.4 | 4.4 / 4.4 / 4.4 | 19.4 / 19.4 / 19.4 |
| 350 | 5.9 / 5.9 / 5.9 | 4.8 / 4.9 / 4.9 | 4.5 / 4.6 / 4.7 | 4.6 / 4.6 / 4.8 | 19.8 / 19.9 / 20.3 |
| 280 | 6.4 / 6.7 / 7.3 | 5.3 / 5.5 / 6.1 | 5.0 / 5.2 / 5.8 | 5.0 / 5.2 / 5.9 | 21.7 / 22.6 / 25.1 |
| 250 | 6.7 / 7.1 / 8.1 | 5.6 / 5.9 / 6.8 | 5.2 / 5.5 / 6.4 | 5.2 / 5.6 / 6.6 | 22.7 / 24.1 / 27.9 |
| 220 | 7.1 / 7.7 / 9.2 | 5.9 / 6.3 / 7.6 | 5.5 / 6.0 / 7.3 | 5.5 / 6.0 / 7.4 | 23.9 / 26.0 / 31.6 |

From Phase M's run: an arm-run took 18.0 s beyond its requests and a request 0.118 s beyond its decode. Below 420 W both a request's decode and that overhead are divided by the model's rate ratio; the arm-run's overhead is not.

Hours, with no settling, with 205 s of it after each change (the probe's longest by the rule) and with 300 s (its cap):

| passes | settling | beta low | beta mid | beta high | beta = 1 |
|---|---|---|---|---|---|
| 4 | none | 7.03 | 7.31 | 7.62 | 8.43 |
| 4 | probe | 7.95 | 8.23 | 8.53 | 9.34 |
| 4 | cap | 8.37 | 8.65 | 8.95 | 9.76 |
| 8 | none | 13.92 | 14.48 | 15.09 | 16.71 |
| 8 | probe | 15.74 | 16.30 | 16.91 | 18.53 |
| 8 | cap | 16.58 | 17.14 | 17.75 | 19.37 |

The rule: whole Williams squares at each limit, the most passes within 10 h at beta = 1 with settling at its cap; 4 passes, 20 blocks, 80 arm-runs, 8,000 requests. The longest request of Phase M's blocks 1 to 9, taken to 220 W at beta = 1, would take 7.2 s (`spec-mtpe-n3-pr33778-mtp1207`), 16.7 times within the 120 s after which a request is a hang.

## Fixed in the text

Phase A's threshold 0.98; the longest gap between field-186 samples a window may hold, 0.25 s; the enforced limit read every 0.5 s for up to 15 s a try; every limit's mean block 10.5; the share of (prompt, pass) pairs whose text must match, 98 %, a floor under Phase M's identity above, fixed by hand; the energy model's rest of an arm-run left unchanged; the aim of 9 h.

## Predictions, as registered

1. The known negative holds for every arm.
2. At every limit below 420 W each arm's text, reasoning and answer, equals its text at 420 W in the same pass in at least 98 % of its (prompt, pass) pairs.
3. Every window's two readings agree within the tolerance, 0.4 %.
4. Question 1: depth 1 against no speculation, faster at every limit and less energy per token at every limit; depth 2 against no speculation, faster at every limit and less energy per token at every limit; depth 3 against no speculation, faster at every limit and less energy per token at every limit; depth 2 against depth 1, faster at every limit and less energy per token at every limit; depth 3 against depth 1, faster at every limit and less energy per token at every limit below 420 W; depth 3 against depth 2, more energy per token at 420 W. No other direction is predicted.
5. Question 2: Phase A's form gives depth 2 on the rate at every limit and on the energy per token at every limit.
6. Question 3: the rate of no speculation, depth 1 and depth 2 is lower than at 420 W at 280, 250 and 220 W; the rate of depth 3 is lower than at 420 W at every limit below 420 W; the energy per token of no speculation, depth 1 and depth 2 is lower than at 420 W at 280, 250 and 220 W; the energy per token of depth 3 is lower than at 420 W at every limit below 420 W.
7. The highest limit at which the rate is shown lower than at 420 W is 350 W for depth 3; it is not predicted for no speculation, depth 1 and depth 2. The limit of least energy per token by Phase A's form over the limits is 220 W for every arm.

46 blocks of text; `--section` prints them wrapped at 78 columns.
