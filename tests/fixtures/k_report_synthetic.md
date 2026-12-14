# Phase K: the power limit, decode rate and board energy (k1_20261220_000000)

Read by `analysis/k_report.py`. Levels, counts and thresholds are `analysis/k2_predictions.py`'s: question 1 99.83 %, question 2 one-sided 97.5 %, question 3 99.69 % and one-sided 98.75 % for the limit of least energy, the known negative 90 % within 0.99 to 1.01, the readings' agreement 0.4 %, 3 of 4 passes, at most 10 prompts out.

## The crash rule

| arm | limit, W | own D and O | of them O by an unreadable kernel log | no speculation's | p | fails |
|---|---|---|---|---|---|---|
| depth 1 | 420 | 0 | 0 | 0 | 1.0000 | no |
| depth 1 | 350 | 0 | 0 | 0 | 1.0000 | no |
| depth 1 | 280 | 0 | 0 | 0 | 1.0000 | no |
| depth 1 | 250 | 0 | 0 | 0 | 1.0000 | no |
| depth 1 | 220 | 0 | 0 | 0 | 1.0000 | no |
| depth 2 | 420 | 0 | 0 | 0 | 1.0000 | no |
| depth 2 | 350 | 0 | 0 | 0 | 1.0000 | no |
| depth 2 | 280 | 0 | 0 | 0 | 1.0000 | no |
| depth 2 | 250 | 0 | 0 | 0 | 1.0000 | no |
| depth 2 | 220 | 0 | 0 | 0 | 1.0000 | no |
| depth 3 | 420 | 0 | 0 | 0 | 1.0000 | no |
| depth 3 | 350 | 0 | 0 | 0 | 1.0000 | no |
| depth 3 | 280 | 0 | 0 | 0 | 1.0000 | no |
| depth 3 | 250 | 0 | 0 | 0 | 1.0000 | no |
| depth 3 | 220 | 0 | 0 | 0 | 1.0000 | no |

## The known negative

Each arm's rate in block 20 over block 1, both at 420 W, per prompt; holds.

| arm | prompts | ratio [90 % interval] | within |
|---|---|---|---|
| no speculation | 100 | 0.9997 [0.9974, 1.0020] | yes |
| depth 1 | 100 | 1.0008 [0.9986, 1.0031] | yes |
| depth 2 | 100 | 1.0006 [0.9982, 1.0029] | yes |
| depth 3 | 100 | 0.9994 [0.9969, 1.0018] | yes |

The two ends' energy per token, described: the last block's window over the first's, and the requests' decode-window energy per token, last over first per prompt, with a 90 % interval.

| arm | counter | field 186 | requests [90 % interval] |
|---|---|---|---|
| no speculation | 0.9992 | 0.9992 | 1.0126 [1.0096, 1.0155] |
| depth 1 | 1.0007 | 1.0007 | 1.3949 [1.3080, 1.4875] |
| depth 2 | 0.9955 | 0.9955 | 1.0203 [1.0144, 1.0262] |
| depth 3 | 1.0034 | 1.0034 | 0.9898 [0.9862, 0.9935] |

## Question 1: the arms at each limit

| comparison | rate ratio [interval] | rate | energy ratio, counter | energy ratio, field 186 | passes | energy per token |
|---|---|---|---|---|---|---|
| depth 1 against no speculation at 420 W | 1.2902 [1.2845, 1.2959] | faster | 1.0534 [1.0422, 1.0647] | 1.0534 [1.0422, 1.0647] | 4 | more energy per token |
| depth 1 against no speculation at 350 W | 1.2716 [1.2636, 1.2796] | faster | 1.0205 [0.9991, 1.0424] | 1.0205 [0.9991, 1.0424] | 4 | not shown |
| depth 1 against no speculation at 280 W | 1.2595 [1.2567, 1.2622] | faster | 1.0002 [0.9717, 1.0295] | 1.0002 [0.9717, 1.0295] | 4 | not shown |
| depth 1 against no speculation at 250 W | 1.2595 [1.2551, 1.2640] | faster | 1.0011 [0.9831, 1.0195] | 1.0011 [0.9831, 1.0195] | 4 | not shown |
| depth 1 against no speculation at 220 W | 1.2608 [1.2571, 1.2646] | faster | 1.0011 [0.9782, 1.0245] | 1.0011 [0.9782, 1.0245] | 4 | not shown |
| depth 2 against no speculation at 420 W | 1.4703 [1.4647, 1.4758] | faster | 1.0897 [1.0727, 1.1069] | 1.0897 [1.0727, 1.1070] | 4 | more energy per token |
| depth 2 against no speculation at 350 W | 1.4285 [1.4201, 1.4370] | faster | 1.0207 [0.9968, 1.0452] | 1.0207 [0.9968, 1.0452] | 4 | not shown |
| depth 2 against no speculation at 280 W | 1.4150 [1.4101, 1.4199] | faster | 0.9993 [0.9876, 1.0111] | 0.9993 [0.9876, 1.0112] | 4 | not shown |
| depth 2 against no speculation at 250 W | 1.4145 [1.4079, 1.4213] | faster | 1.0019 [0.9817, 1.0226] | 1.0019 [0.9817, 1.0226] | 4 | not shown |
| depth 2 against no speculation at 220 W | 1.4150 [1.4088, 1.4213] | faster | 1.0024 [0.9852, 1.0200] | 1.0024 [0.9852, 1.0200] | 4 | not shown |
| depth 2 against depth 1 at 420 W | 1.1396 [1.1367, 1.1425] | faster | 1.0345 [1.0216, 1.0474] | 1.0345 [1.0216, 1.0474] | 4 | more energy per token |
| depth 2 against depth 1 at 350 W | 1.1235 [1.1208, 1.1261] | faster | 1.0002 [0.9880, 1.0125] | 1.0002 [0.9880, 1.0125] | 4 | not shown |
| depth 2 against depth 1 at 280 W | 1.1235 [1.1202, 1.1267] | faster | 0.9991 [0.9799, 1.0187] | 0.9991 [0.9799, 1.0187] | 4 | not shown |
| depth 2 against depth 1 at 250 W | 1.1231 [1.1204, 1.1257] | faster | 1.0008 [0.9823, 1.0197] | 1.0008 [0.9823, 1.0197] | 4 | not shown |
| depth 2 against depth 1 at 220 W | 1.1223 [1.1190, 1.1255] | faster | 1.0014 [0.9956, 1.0072] | 1.0014 [0.9956, 1.0072] | 4 | not shown |
| depth 3 against no speculation at 420 W | 1.5504 [1.5464, 1.5545] | faster | 1.1173 [1.1040, 1.1307] | 1.1173 [1.1040, 1.1307] | 4 | more energy per token |
| depth 3 against no speculation at 350 W | 1.4919 [1.4832, 1.5007] | faster | 1.0208 [1.0055, 1.0363] | 1.0208 [1.0055, 1.0363] | 4 | more energy per token |
| depth 3 against no speculation at 280 W | 1.4757 [1.4717, 1.4796] | faster | 0.9992 [0.9857, 1.0130] | 0.9992 [0.9857, 1.0130] | 4 | not shown |
| depth 3 against no speculation at 250 W | 1.4760 [1.4703, 1.4817] | faster | 1.0010 [0.9945, 1.0075] | 1.0010 [0.9945, 1.0075] | 4 | not shown |
| depth 3 against no speculation at 220 W | 1.4772 [1.4713, 1.4831] | faster | 1.0007 [0.9832, 1.0186] | 1.0007 [0.9832, 1.0186] | 4 | not shown |
| depth 3 against depth 1 at 420 W | 1.2017 [1.1980, 1.2054] | faster | 1.0606 [1.0510, 1.0704] | 1.0606 [1.0510, 1.0704] | 4 | more energy per token |
| depth 3 against depth 1 at 350 W | 1.1733 [1.1696, 1.1771] | faster | 1.0002 [0.9826, 1.0182] | 1.0002 [0.9826, 1.0182] | 4 | not shown |
| depth 3 against depth 1 at 280 W | 1.1717 [1.1688, 1.1746] | faster | 0.9991 [0.9813, 1.0172] | 0.9991 [0.9812, 1.0172] | 4 | not shown |
| depth 3 against depth 1 at 250 W | 1.1719 [1.1681, 1.1756] | faster | 0.9998 [0.9772, 1.0230] | 0.9998 [0.9772, 1.0230] | 4 | not shown |
| depth 3 against depth 1 at 220 W | 1.1716 [1.1682, 1.1750] | faster | 0.9997 [0.9877, 1.0118] | 0.9997 [0.9877, 1.0118] | 4 | not shown |
| depth 3 against depth 2 at 420 W | 1.0545 [1.0518, 1.0573] | faster | 1.0253 [1.0061, 1.0449] | 1.0253 [1.0061, 1.0449] | 4 | more energy per token |
| depth 3 against depth 2 at 350 W | 1.0444 [1.0400, 1.0488] | faster | 1.0000 [0.9795, 1.0210] | 1.0000 [0.9795, 1.0210] | 4 | not shown |
| depth 3 against depth 2 at 280 W | 1.0429 [1.0398, 1.0460] | faster | 0.9999 [0.9883, 1.0117] | 0.9999 [0.9883, 1.0118] | 4 | not shown |
| depth 3 against depth 2 at 250 W | 1.0435 [1.0390, 1.0480] | faster | 0.9990 [0.9753, 1.0234] | 0.9990 [0.9753, 1.0234] | 4 | not shown |
| depth 3 against depth 2 at 220 W | 1.0439 [1.0411, 1.0467] | faster | 0.9983 [0.9893, 1.0074] | 0.9983 [0.9893, 1.0074] | 4 | not shown |

## Question 2: Phase A's rule at each limit

| limit, W | on the rate | on the energy per token |
|---|---|---|
| 420 | depth 3 | depth 1 |
| 350 | depth 3 | depth 1 |
| 280 | depth 3 | depth 1 |
| 250 | depth 3 | depth 1 |
| 220 | depth 3 | depth 1 |

## Question 3: each arm against itself at 420 W

| comparison | rate ratio [interval] | rate | energy ratio, counter | energy ratio, field 186 | passes | energy per token |
|---|---|---|---|---|---|---|
| no speculation at 350 W against 420 W | 0.9996 [0.9973, 1.0020] | not shown | 1.0000 [0.9887, 1.0115] | 1.0000 [0.9887, 1.0115] | 4 | not shown |
| no speculation at 280 W against 420 W | 0.9157 [0.9129, 0.9184] | slower | 0.8156 [0.8047, 0.8268] | 0.8156 [0.8047, 0.8268] | 4 | less energy per token |
| no speculation at 250 W against 420 W | 0.8713 [0.8680, 0.8746] | slower | 0.7276 [0.7237, 0.7315] | 0.7276 [0.7237, 0.7315] | 4 | less energy per token |
| no speculation at 220 W against 420 W | 0.8236 [0.8213, 0.8260] | slower | 0.6405 [0.6298, 0.6514] | 0.6405 [0.6298, 0.6514] | 4 | less energy per token |
| depth 1 at 350 W against 420 W | 0.9852 [0.9829, 0.9874] | slower | 0.9688 [0.9626, 0.9751] | 0.9688 [0.9626, 0.9751] | 4 | less energy per token |
| depth 1 at 280 W against 420 W | 0.8938 [0.8914, 0.8963] | slower | 0.7744 [0.7613, 0.7878] | 0.7744 [0.7613, 0.7878] | 4 | less energy per token |
| depth 1 at 250 W against 420 W | 0.8506 [0.8485, 0.8528] | slower | 0.6915 [0.6819, 0.7012] | 0.6915 [0.6819, 0.7012] | 4 | less energy per token |
| depth 1 at 220 W against 420 W | 0.8049 [0.8026, 0.8072] | slower | 0.6087 [0.6019, 0.6156] | 0.6087 [0.6019, 0.6156] | 4 | less energy per token |
| depth 2 at 350 W against 420 W | 0.9713 [0.9687, 0.9738] | slower | 0.9367 [0.9278, 0.9458] | 0.9367 [0.9278, 0.9458] | 4 | less energy per token |
| depth 2 at 280 W against 420 W | 0.8812 [0.8790, 0.8834] | slower | 0.7480 [0.7413, 0.7547] | 0.7480 [0.7413, 0.7547] | 4 | less energy per token |
| depth 2 at 250 W against 420 W | 0.8383 [0.8358, 0.8408] | slower | 0.6690 [0.6609, 0.6773] | 0.6690 [0.6609, 0.6773] | 4 | less energy per token |
| depth 2 at 220 W against 420 W | 0.7927 [0.7907, 0.7946] | slower | 0.5892 [0.5843, 0.5942] | 0.5892 [0.5843, 0.5942] | 4 | less energy per token |
| depth 3 at 350 W against 420 W | 0.9619 [0.9592, 0.9646] | slower | 0.9136 [0.9049, 0.9224] | 0.9136 [0.9049, 0.9224] | 4 | less energy per token |
| depth 3 at 280 W against 420 W | 0.8715 [0.8691, 0.8739] | slower | 0.7295 [0.7258, 0.7331] | 0.7295 [0.7258, 0.7331] | 4 | less energy per token |
| depth 3 at 250 W against 420 W | 0.8295 [0.8276, 0.8315] | slower | 0.6519 [0.6468, 0.6569] | 0.6519 [0.6468, 0.6569] | 4 | less energy per token |
| depth 3 at 220 W against 420 W | 0.7847 [0.7825, 0.7869] | slower | 0.5737 [0.5656, 0.5820] | 0.5737 [0.5656, 0.5820] | 4 | less energy per token |

| arm | highest limit with the rate shown lower | limit of least energy per token |
|---|---|---|
| no speculation | 280 W | 220 W |
| depth 1 | 350 W | 220 W |
| depth 2 | 350 W | 220 W |
| depth 3 | 350 W | 220 W |

Limits below 420 W whose energy per token is shown lower with the rate not shown more than 2 % lower: depth 1 at 350 W.

## The outcomes

No decision follows from this phase; the settings stay as they are. What the README is to report:

- Another depth is the choice, where Phases M and I chose depth 2: rate at 420 W: depth 3; energy at 420 W: depth 1; rate at 350 W: depth 3; energy at 350 W: depth 1; rate at 280 W: depth 3; energy at 280 W: depth 1; rate at 250 W: depth 3; energy at 250 W: depth 1; rate at 220 W: depth 3; energy at 220 W: depth 1.
- A trade-off: depth 1 at 350 W has its energy per token shown lower than at 420 W with its rate not shown more than 2 % lower.

## The readings

Each window's counter over its field-186 integral; 0.4 % agreement.

| limit, W | arm | windows | mean | lowest | highest | outside |
|---|---|---|---|---|---|---|
| 420 | no speculation | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 420 | depth 1 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 420 | depth 2 | 4 | +0.00 % | -0.00 % | +0.00 % | 0 |
| 420 | depth 3 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 350 | no speculation | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 350 | depth 1 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 350 | depth 2 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 350 | depth 3 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 280 | no speculation | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 280 | depth 1 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 280 | depth 2 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 280 | depth 3 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 250 | no speculation | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 250 | depth 1 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 250 | depth 2 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 250 | depth 3 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 220 | no speculation | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 220 | depth 1 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 220 | depth 2 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |
| 220 | depth 3 | 4 | +0.00 % | +0.00 % | +0.00 % | 0 |

Windows without an energy figure: 0.

## Controls (described)

The same text at a limit as at 420 W in the same pass:

- no speculation at 350 W: 400 of 400
- no speculation at 280 W: 400 of 400
- no speculation at 250 W: 400 of 400
- no speculation at 220 W: 400 of 400
- depth 1 at 350 W: 400 of 400
- depth 1 at 280 W: 400 of 400
- depth 1 at 250 W: 400 of 400
- depth 1 at 220 W: 400 of 400
- depth 2 at 350 W: 400 of 400
- depth 2 at 280 W: 400 of 400
- depth 2 at 250 W: 400 of 400
- depth 2 at 220 W: 400 of 400
- depth 3 at 350 W: 400 of 400
- depth 3 at 280 W: 400 of 400
- depth 3 at 250 W: 400 of 400
- depth 3 at 220 W: 400 of 400

Capped windows whose mean field-186 power exceeds their limit: 0.

## Described

The floor, field 186's mean over 30 s at P8 with no server: floor 1 32.0 W, floor 2 32.0 W.

Energy per token by limit and arm, the counter's, the field's, and the field's less the floor times the window's span (mean over windows with a figure):

| limit, W | arm | counter, J/token | field 186, J/token | less the floor, J/token | request decode window, J/token | moved -0.5 s | moved +0.5 s |
|---|---|---|---|---|---|---|---|
| 420 | no speculation | 0.0598 | 0.0598 | 0.0542 | 6.1641 | 6.1693 | 6.1591 |
| 420 | depth 1 | 0.0630 | 0.0630 | 0.0574 | 4.6393 | 4.5739 | 4.7016 |
| 420 | depth 2 | 0.0652 | 0.0652 | 0.0596 | 4.4488 | 4.4294 | 4.4677 |
| 420 | depth 3 | 0.0669 | 0.0669 | 0.0612 | 4.2910 | 4.2619 | 4.3196 |
| 350 | no speculation | 0.0598 | 0.0598 | 0.0542 | 5.9463 | 5.9238 | 5.9699 |
| 350 | depth 1 | 0.0611 | 0.0611 | 0.0554 | 4.8611 | 4.8520 | 4.8726 |
| 350 | depth 2 | 0.0611 | 0.0611 | 0.0555 | 4.2580 | 4.2321 | 4.2818 |
| 350 | depth 3 | 0.0611 | 0.0611 | 0.0555 | 4.1209 | 4.1053 | 4.1375 |
| 280 | no speculation | 0.0488 | 0.0488 | 0.0432 | 5.5059 | 5.5221 | 5.4984 |
| 280 | depth 1 | 0.0488 | 0.0488 | 0.0432 | 4.3450 | 4.3468 | 4.3437 |
| 280 | depth 2 | 0.0488 | 0.0488 | 0.0432 | 3.7692 | 3.7525 | 3.7826 |
| 280 | depth 3 | 0.0488 | 0.0488 | 0.0431 | 3.6161 | 3.6012 | 3.6313 |
| 250 | no speculation | 0.0435 | 0.0435 | 0.0379 | 4.9703 | 4.9633 | 4.9780 |
| 250 | depth 1 | 0.0436 | 0.0436 | 0.0380 | 3.9595 | 3.9442 | 3.9753 |
| 250 | depth 2 | 0.0436 | 0.0436 | 0.0380 | 3.5966 | 3.5923 | 3.6013 |
| 250 | depth 3 | 0.0436 | 0.0436 | 0.0380 | 3.4442 | 3.4396 | 3.4495 |
| 220 | no speculation | 0.0383 | 0.0383 | 0.0327 | 4.7802 | 4.7874 | 4.7730 |
| 220 | depth 1 | 0.0384 | 0.0384 | 0.0327 | 3.7221 | 3.7134 | 3.7307 |
| 220 | depth 2 | 0.0384 | 0.0384 | 0.0328 | 3.3570 | 3.3532 | 3.3599 |
| 220 | depth 3 | 0.0384 | 0.0384 | 0.0327 | 3.1793 | 3.1717 | 3.1877 |

Questions 1 and 3 without each block's first arm-run (described):

| comparison | rate ratio [interval] | rate | energy ratio, counter | energy ratio, field 186 | passes | energy per token |
|---|---|---|---|---|---|---|
| depth 1 against no speculation at 420 W | - | rate not judged | 1.0545 [0.7438, 1.4952] | 1.0545 [0.7439, 1.4949] | 2 | fewer than 3 passes with an energy figure |
| depth 1 against no speculation at 350 W | - | rate not judged | 1.0174 [0.4849, 2.1345] | 1.0174 [0.4849, 2.1345] | 2 | fewer than 3 passes with an energy figure |
| depth 1 against no speculation at 280 W | - | rate not judged | 0.9977 [0.1616, 6.1606] | 0.9977 [0.1615, 6.1635] | 2 | fewer than 3 passes with an energy figure |
| depth 1 against no speculation at 250 W | - | rate not judged | 1.0033 [0.3903, 2.5794] | 1.0033 [0.3902, 2.5798] | 2 | fewer than 3 passes with an energy figure |
| depth 1 against no speculation at 220 W | - | rate not judged | 1.0031 [0.2831, 3.5546] | 1.0031 [0.2831, 3.5545] | 2 | fewer than 3 passes with an energy figure |
| depth 2 against no speculation at 420 W | - | rate not judged | 1.0910 [0.5382, 2.2115] | 1.0910 [0.5379, 2.2128] | 2 | fewer than 3 passes with an energy figure |
| depth 2 against no speculation at 350 W | - | rate not judged | 1.0208 [0.1328, 7.8454] | 1.0208 [0.1328, 7.8444] | 2 | fewer than 3 passes with an energy figure |
| depth 2 against no speculation at 280 W | - | rate not judged | 0.9981 [0.4736, 2.1035] | 0.9981 [0.4735, 2.1036] | 2 | fewer than 3 passes with an energy figure |
| depth 2 against no speculation at 250 W | - | rate not judged | 1.0026 [0.2240, 4.4869] | 1.0026 [0.2239, 4.4888] | 2 | fewer than 3 passes with an energy figure |
| depth 2 against no speculation at 220 W | - | rate not judged | 1.0025 [0.2330, 4.3141] | 1.0025 [0.2332, 4.3095] | 2 | fewer than 3 passes with an energy figure |
| depth 2 against depth 1 at 420 W | - | rate not judged | 1.0325 [0.7447, 1.4316] | 1.0325 [0.7445, 1.4320] | 2 | fewer than 3 passes with an energy figure |
| depth 2 against depth 1 at 350 W | - | rate not judged | 0.9985 [0.5820, 1.7131] | 0.9985 [0.5822, 1.7126] | 2 | fewer than 3 passes with an energy figure |
| depth 2 against depth 1 at 280 W | - | rate not judged | 1.0017 [0.5667, 1.7708] | 1.0017 [0.5666, 1.7709] | 2 | fewer than 3 passes with an energy figure |
| depth 2 against depth 1 at 250 W | - | rate not judged | 1.0025 [0.2971, 3.3830] | 1.0025 [0.2971, 3.3827] | 2 | fewer than 3 passes with an energy figure |
| depth 2 against depth 1 at 220 W | - | rate not judged | 1.0006 [0.7833, 1.2782] | 1.0006 [0.7835, 1.2779] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against no speculation at 420 W | - | rate not judged | 1.1170 [0.5855, 2.1312] | 1.1170 [0.5858, 2.1301] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against no speculation at 350 W | - | rate not judged | 1.0221 [0.5762, 1.8128] | 1.0221 [0.5760, 1.8136] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against no speculation at 280 W | - | rate not judged | 1.0012 [0.6323, 1.5855] | 1.0012 [0.6324, 1.5853] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against no speculation at 250 W | - | rate not judged | 1.0015 [0.6223, 1.6116] | 1.0015 [0.6229, 1.6102] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against no speculation at 220 W | - | rate not judged | 0.9980 [0.7716, 1.2907] | 0.9980 [0.7719, 1.2903] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against depth 1 at 420 W | - | rate not judged | 1.0618 [0.9709, 1.1612] | 1.0618 [0.9712, 1.1608] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against depth 1 at 350 W | - | rate not judged | 1.0014 [0.3489, 2.8739] | 1.0014 [0.3489, 2.8737] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against depth 1 at 280 W | - | rate not judged | 0.9976 [0.9878, 1.0075] | 0.9976 [0.9879, 1.0074] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against depth 1 at 250 W | - | rate not judged | 0.9974 [0.3161, 3.1472] | 0.9974 [0.3160, 3.1480] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against depth 1 at 220 W | - | rate not judged | 1.0003 [0.5703, 1.7548] | 1.0003 [0.5701, 1.7551] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against depth 2 at 420 W | - | rate not judged | 1.0237 [0.2831, 3.7021] | 1.0237 [0.2831, 3.7019] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against depth 2 at 350 W | - | rate not judged | 0.9979 [0.2569, 3.8760] | 0.9979 [0.2569, 3.8763] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against depth 2 at 280 W | - | rate not judged | 0.9999 [0.3848, 2.5986] | 0.9999 [0.3847, 2.5992] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against depth 2 at 250 W | - | rate not judged | 1.0026 [0.5766, 1.7432] | 1.0026 [0.5769, 1.7425] | 2 | fewer than 3 passes with an energy figure |
| depth 3 against depth 2 at 220 W | - | rate not judged | 0.9996 [0.6834, 1.4619] | 0.9996 [0.6826, 1.4636] | 2 | fewer than 3 passes with an energy figure |
| no speculation at 350 W against 420 W | - | rate not judged | 1.0016 [0.6311, 1.5895] | 1.0016 [0.6312, 1.5892] | 2 | fewer than 3 passes with an energy figure |
| no speculation at 280 W against 420 W | - | rate not judged | 0.8164 [0.4704, 1.4170] | 0.8164 [0.4703, 1.4171] | 2 | fewer than 3 passes with an energy figure |
| no speculation at 250 W against 420 W | 0.8711 [0.8656, 0.8767] | slower | 0.7274 [0.7181, 0.7368] | 0.7274 [0.7181, 0.7368] | 3 | less energy per token |
| no speculation at 220 W against 420 W | - | rate not judged | 0.6423 [0.5595, 0.7373] | 0.6423 [0.5596, 0.7372] | 2 | fewer than 3 passes with an energy figure |
| depth 1 at 350 W against 420 W | 0.9851 [0.9821, 0.9882] | slower | 0.9682 [0.9621, 0.9743] | 0.9682 [0.9621, 0.9743] | 3 | less energy per token |
| depth 1 at 280 W against 420 W | - | rate not judged | 0.7729 [0.3643, 1.6401] | 0.7729 [0.3642, 1.6402] | 2 | fewer than 3 passes with an energy figure |
| depth 1 at 250 W against 420 W | - | rate not judged | 0.6921 [0.5031, 0.9520] | 0.6921 [0.5031, 0.9519] | 2 | fewer than 3 passes with an energy figure |
| depth 1 at 220 W against 420 W | - | rate not judged | 0.6097 [0.4910, 0.7570] | 0.6097 [0.4909, 0.7572] | 2 | fewer than 3 passes with an energy figure |
| depth 2 at 350 W against 420 W | - | rate not judged | 0.9372 [0.7422, 1.1836] | 0.9372 [0.7423, 1.1834] | 2 | fewer than 3 passes with an energy figure |
| depth 2 at 280 W against 420 W | - | rate not judged | 0.7481 [0.6167, 0.9076] | 0.7481 [0.6166, 0.9077] | 2 | fewer than 3 passes with an energy figure |
| depth 2 at 250 W against 420 W | - | rate not judged | 0.6691 [0.4689, 0.9546] | 0.6691 [0.4690, 0.9544] | 2 | fewer than 3 passes with an energy figure |
| depth 2 at 220 W against 420 W | 0.7927 [0.7899, 0.7955] | slower | 0.5893 [0.5753, 0.6036] | 0.5893 [0.5753, 0.6036] | 3 | less energy per token |
| depth 3 at 350 W against 420 W | - | rate not judged | 0.9153 [0.7710, 1.0865] | 0.9153 [0.7709, 1.0867] | 2 | fewer than 3 passes with an energy figure |
| depth 3 at 280 W against 420 W | 0.8713 [0.8685, 0.8740] | slower | 0.7297 [0.7211, 0.7384] | 0.7297 [0.7211, 0.7384] | 3 | less energy per token |
| depth 3 at 250 W against 420 W | - | rate not judged | 0.6524 [0.5035, 0.8455] | 0.6524 [0.5034, 0.8456] | 2 | fewer than 3 passes with an energy figure |
| depth 3 at 220 W against 420 W | - | rate not judged | 0.5746 [0.3006, 1.0984] | 0.5746 [0.3006, 1.0985] | 2 | fewer than 3 passes with an energy figure |

Each block's settling:

- block 2 at 350 W, depth 1: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 3 at 280 W, no speculation: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 4 at 250 W, depth 2: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 5 at 220 W, no speculation: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 7 at 250 W, no speculation: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 8 at 280 W, depth 2: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 9 at 350 W, depth 2: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 10 at 420 W, no speculation: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 12 at 350 W, depth 3: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 13 at 280 W, depth 1: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 14 at 250 W, depth 3: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 15 at 220 W, depth 2: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 17 at 250 W, depth 1: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 18 at 280 W, depth 3: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 19 at 350 W, no speculation: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]
- block 20 at 420 W, depth 3: 1 attempt(s), crashes none, settled after 150 s, 30 requests, temperatures over the last span [70.0, 71.0]

Heat in the windows, by limit and arm (1 s rows; reasons as rows set):

| limit, W | arm | rows | power cap | SW thermal | HW thermal | HW power brake | C mean | C max | fan % | SM MHz | memory MHz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 420 | no speculation | 36 | 0 | 0 | 0 | 0 | 70.0 | 70.0 | 60.0 | 1800.0 | 9501.0 |
| 420 | depth 1 | 36 | 0 | 0 | 0 | 0 | 70.0 | 70.0 | 60.0 | 1800.0 | 9501.0 |
| 420 | depth 2 | 36 | 0 | 0 | 0 | 0 | 70.0 | 70.0 | 60.0 | 1800.0 | 9501.0 |
| 420 | depth 3 | 36 | 0 | 0 | 0 | 0 | 70.0 | 70.0 | 60.0 | 1800.0 | 9501.0 |
| 350 | no speculation | 36 | 36 | 0 | 0 | 0 | 71.0 | 71.0 | 60.0 | 1800.0 | 9501.0 |
| 350 | depth 1 | 36 | 36 | 0 | 0 | 0 | 71.0 | 71.0 | 60.0 | 1800.0 | 9501.0 |
| 350 | depth 2 | 36 | 36 | 0 | 0 | 0 | 71.0 | 71.0 | 60.0 | 1800.0 | 9501.0 |
| 350 | depth 3 | 36 | 36 | 0 | 0 | 0 | 71.0 | 71.0 | 60.0 | 1800.0 | 9501.0 |
| 280 | no speculation | 36 | 36 | 0 | 0 | 0 | 72.0 | 72.0 | 60.0 | 1800.0 | 9501.0 |
| 280 | depth 1 | 36 | 36 | 0 | 0 | 0 | 72.0 | 72.0 | 60.0 | 1800.0 | 9501.0 |
| 280 | depth 2 | 36 | 36 | 0 | 0 | 0 | 72.0 | 72.0 | 60.0 | 1800.0 | 9501.0 |
| 280 | depth 3 | 36 | 36 | 0 | 0 | 0 | 72.0 | 72.0 | 60.0 | 1800.0 | 9501.0 |
| 250 | no speculation | 36 | 36 | 0 | 0 | 0 | 73.0 | 73.0 | 60.0 | 1800.0 | 9501.0 |
| 250 | depth 1 | 36 | 36 | 0 | 0 | 0 | 73.0 | 73.0 | 60.0 | 1800.0 | 9501.0 |
| 250 | depth 2 | 36 | 36 | 0 | 0 | 0 | 73.0 | 73.0 | 60.0 | 1800.0 | 9501.0 |
| 250 | depth 3 | 36 | 36 | 0 | 0 | 0 | 73.0 | 73.0 | 60.0 | 1800.0 | 9501.0 |
| 220 | no speculation | 36 | 36 | 0 | 0 | 0 | 74.0 | 74.0 | 60.0 | 1800.0 | 9501.0 |
| 220 | depth 1 | 36 | 36 | 0 | 0 | 0 | 74.0 | 74.0 | 60.0 | 1800.0 | 9501.0 |
| 220 | depth 2 | 36 | 36 | 0 | 0 | 0 | 74.0 | 74.0 | 60.0 | 1800.0 | 9501.0 |
| 220 | depth 3 | 36 | 36 | 0 | 0 | 0 | 74.0 | 74.0 | 60.0 | 1800.0 | 9501.0 |

Acceptance and tokens a step, by limit and arm:

| limit, W | arm | accepted / drafted | tokens a step |
|---|---|---|---|
| 420 | no speculation | - | 1.0000 |
| 420 | depth 1 | 0.5500 | 1.7534 |
| 420 | depth 2 | 0.6000 | 1.8824 |
| 420 | depth 3 | 0.6500 | 2.0317 |
| 350 | no speculation | - | 1.0000 |
| 350 | depth 1 | 0.5500 | 1.7534 |
| 350 | depth 2 | 0.6000 | 1.8824 |
| 350 | depth 3 | 0.6500 | 2.0317 |
| 280 | no speculation | - | 1.0000 |
| 280 | depth 1 | 0.5500 | 1.7534 |
| 280 | depth 2 | 0.6000 | 1.8824 |
| 280 | depth 3 | 0.6500 | 2.0317 |
| 250 | no speculation | - | 1.0000 |
| 250 | depth 1 | 0.5500 | 1.7534 |
| 250 | depth 2 | 0.6000 | 1.8824 |
| 250 | depth 3 | 0.6500 | 2.0317 |
| 220 | no speculation | - | 1.0000 |
| 220 | depth 1 | 0.5500 | 1.7534 |
| 220 | depth 2 | 0.6000 | 1.8824 |
| 220 | depth 3 | 0.6500 | 2.0317 |

Crashes by limit, arm and class (the arm-runs' and the settlings'):

- none

Xid lines: 0

## The predictions

1. hit: the known negative holds
2. hit: every arm and limit at least 98 %
3. hit: 80 of 80 windows within 0.4 %
4. missed: 26 hit, 24 missed, 0 not scored: depth 1 against no speculation at 420 W, energy higher; depth 1 against no speculation at 350 W, energy not shown; depth 1 against no speculation at 280 W, energy not shown; depth 1 against no speculation at 250 W, energy not shown; depth 1 against no speculation at 220 W, energy not shown; depth 2 against no speculation at 420 W, energy higher; depth 2 against no speculation at 350 W, energy not shown; depth 2 against no speculation at 280 W, energy not shown; depth 2 against no speculation at 250 W, energy not shown; depth 2 against no speculation at 220 W, energy not shown; depth 3 against no speculation at 420 W, energy higher; depth 3 against no speculation at 350 W, energy higher; depth 3 against no speculation at 280 W, energy not shown; depth 3 against no speculation at 250 W, energy not shown; depth 3 against no speculation at 220 W, energy not shown; depth 2 against depth 1 at 420 W, energy higher; depth 2 against depth 1 at 350 W, energy not shown; depth 2 against depth 1 at 280 W, energy not shown; depth 2 against depth 1 at 250 W, energy not shown; depth 2 against depth 1 at 220 W, energy not shown; depth 3 against depth 1 at 350 W, energy not shown; depth 3 against depth 1 at 280 W, energy not shown; depth 3 against depth 1 at 250 W, energy not shown; depth 3 against depth 1 at 220 W, energy not shown
5. missed: 0 hit, 10 missed, 0 not scored: rate at 420 W gives depth 3; rate at 350 W gives depth 3; rate at 280 W gives depth 3; rate at 250 W gives depth 3; rate at 220 W gives depth 3; energy at 420 W gives depth 1; energy at 350 W gives depth 1; energy at 280 W gives depth 1; energy at 250 W gives depth 1; energy at 220 W gives depth 1
6. hit: 26 hit, 0 missed, 0 not scored
7. hit: 5 hit, 0 missed, 0 not scored
