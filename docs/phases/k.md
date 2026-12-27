# K: the power limit, decode rate and board energy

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
caveats](../../PREREGISTRATION.md#phase-k-results-2026-12-15),
[report](../../analysis/k_report_k1_20261214_155230.md), [raw
data](../../results/k1_20261214_155230).
