# The numbers in the front page's figures

Printed by `analysis/figures.py` from the reports it names. Intervals are each report's own; their levels
differ, and they are corrected within one question of one phase only.

## Figure 1: MTP at depth 2 against no speculation

| case | condition | phase | ratio | interval | level |
|---|---|---|---|---|---|
| One request at a time, thinking on | responses up to 512 tokens | M | 1.4338 | 1.3903 to 1.4787 | 99 % |
| One request at a time, thinking on | the file's sampling | Q | 1.4257 | 1.3830 to 1.4697 | 99 % |
| One request at a time, thinking on | responses up to 2,048 tokens | I | 1.4392 | 1.3999 to 1.4796 | 98.75 % |
| One request at a time, thinking on | on upstream 4897f0762 | P | 1.4567 | 1.4165 to 1.4980 | 98.33 % |
| One request at a time, thinking on | prompts of 65,536 tokens | J | 1.4546 | 1.3939 to 1.5179 | 99.17 % |
| One request at a time, thinking on | prompts of 113,664 tokens | J | 1.4549 | 1.3546 to 1.5626 | 99.17 % |
| One request at a time, thinking on | other prompts, up to 2,048 tokens | S | 1.4690 | 1.4209 to 1.5188 | 99.58 % |
| One request at a time, thinking off | responses up to 2,048 tokens | R | 1.5053 | 1.4538 to 1.5587 | 99.44 % |
| One request at a time, thinking off | other prompts, up to 2,048 tokens | S | 1.5136 | 1.4594 to 1.5698 | 99.58 % |
| Requests in flight, server full, thinking on | two in flight | R | 1.2229 | 1.2148 to 1.2311 | 99.44 % |
| Requests in flight, server full, thinking on | four in flight | R | 1.1855 | 1.1729 to 1.1983 | 99.44 % |
| Requests in flight, server full, thinking on | four in flight, other prompts | S | 1.1795 | 1.1600 to 1.1993 | 99.58 % |
| Requests in flight, server full, thinking on | two in flight, a third set of prompts | V | 1.2222 | 1.2186 to 1.2258 | 99.58 % |
| Requests in flight, server full, thinking on | four in flight, a third set of prompts | V | 1.1774 | 1.1720 to 1.1829 | 99.58 % |
| Requests in flight, server full, thinking off | two in flight, a third set of prompts | V | 1.2645 | 1.2577 to 1.2713 | 99.58 % |
| Requests in flight, server full, thinking off | four in flight, a third set of prompts | V | 1.1865 | 1.1623 to 1.2112 | 99.58 % |

Phase J compares each prompt over as many tokens as the shortest response to it had.
Phase S's other prompts are 100 that were not used to choose the depth; with two in flight it did not judge depth 2.
Phase V's are a third set of 100; with thinking off they are the prompts that chose the depth.

Sources: [`analysis/m_report_m1_20261210_164550.md`](../../analysis/m_report_m1_20261210_164550.md), [`analysis/q_report_q1_20261224_162816.md`](../../analysis/q_report_q1_20261224_162816.md), [`analysis/i_report_i1_20261212_075103.md`](../../analysis/i_report_i1_20261212_075103.md), [`analysis/p_report_p1_20261218_092059.md`](../../analysis/p_report_p1_20261218_092059.md), [`analysis/j_report_j1_20261213_055404.md`](../../analysis/j_report_j1_20261213_055404.md), [`analysis/r_report_r1_20261227_091754.md`](../../analysis/r_report_r1_20261227_091754.md), [`analysis/s_report_s1_20261229_032951.md`](../../analysis/s_report_s1_20261229_032951.md), [`analysis/v_report_v1_20270101_123000.md`](../../analysis/v_report_v1_20270101_123000.md).

## Figure 2: draft depth (Phase M)

| MTP layer | depth | ratio | 99 % interval |
|---|---|---|---|
| 2026-12-07 | 1 | 1.2849 | 1.2663 to 1.3038 |
| 2026-12-07 | 2 | 1.4338 | 1.3903 to 1.4787 |
| 2026-12-07 | 3 | 1.4523 | 1.3899 to 1.5175 |
| 2026-12-07 | 4 | 1.4399 | 1.3645 to 1.5194 |
| 2026-12-07 | 5 | 1.3938 | 1.3088 to 1.4842 |
| older | 1 | 1.3021 | 1.2841 to 1.3203 |
| older | 2 | 1.3857 | 1.3463 to 1.4261 |
| older | 3 | 1.3016 | 1.2551 to 1.3499 |

By kind of prompt, the new layer over no speculation, each the mean over the kind's prompts:

| kind | depth 1 | depth 2 | depth 3 | depth 4 | depth 5 |
|---|---|---|---|---|---|
| brainstorming | 1.2251 | 1.2562 | 1.2287 | 1.1688 | 1.0978 |
| classification | 1.2733 | 1.4279 | 1.3823 | 1.3590 | 1.2990 |
| closed QA | 1.3112 | 1.5250 | 1.5592 | 1.5873 | 1.5601 |
| code | 1.3819 | 1.6665 | 1.8384 | 1.8880 | 1.9254 |
| creative writing | 1.2046 | 1.2619 | 1.2367 | 1.1677 | 1.0936 |
| general QA | 1.2127 | 1.2657 | 1.2136 | 1.1846 | 1.1066 |
| information extraction | 1.3146 | 1.4938 | 1.5411 | 1.5003 | 1.4865 |
| maths | 1.3715 | 1.6400 | 1.7627 | 1.8232 | 1.8574 |
| open QA | 1.2649 | 1.3807 | 1.3846 | 1.3672 | 1.2946 |
| summarization | 1.3027 | 1.4910 | 1.5186 | 1.5557 | 1.4928 |

Source: [`analysis/m_report_m1_20261210_164550.md`](../../analysis/m_report_m1_20261210_164550.md).

## Figure 3: power limit (Phase K), each arm against itself at 420 W

| arm | limit, W | rate | 99.69 % interval | energy per token | 99.69 % interval |
|---|---|---|---|---|---|
| no speculation | 350 | 0.9990 | 0.9926 to 1.0055 | 0.9784 | 0.9475 to 1.0103 |
| no speculation | 280 | 0.9725 | 0.9709 to 0.9742 | 0.8110 | 0.7901 to 0.8324 |
| no speculation | 250 | 0.9430 | 0.9346 to 0.9514 | 0.7474 | 0.7334 to 0.7616 |
| no speculation | 220 | 0.9003 | 0.8994 to 0.9013 | 0.6898 | 0.6721 to 0.7080 |
| depth 2 | 350 | 0.9947 | 0.9867 to 1.0027 | 0.9399 | 0.9246 to 0.9555 |
| depth 2 | 280 | 0.9614 | 0.9555 to 0.9672 | 0.7830 | 0.7662 to 0.8001 |
| depth 2 | 250 | 0.9323 | 0.9288 to 0.9358 | 0.7218 | 0.7078 to 0.7360 |
| depth 2 | 220 | 0.8873 | 0.8808 to 0.8939 | 0.6682 | 0.6495 to 0.6873 |

Energy is NVML's counter, the board alone, with no external meter.

Source: [`analysis/k_report_k1_20261214_155230.md`](../../analysis/k_report_k1_20261214_155230.md).
