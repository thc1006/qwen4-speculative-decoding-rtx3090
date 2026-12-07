# Crashes in Phase A, A2 and the Phase D, E and F runs (described)

| report | arm-runs | crashed | share | baselines among them | Xid 109 against its server | prompts, most first |
|---|---|---|---|---|---|---|
| a_report_a_20261205_144004 | 42 | 9 | 0.21 | 2 | 9 | mt134_extraction 4, mt105_reasoning 2, mt124_coding 2, mt131_extraction 1 |
| a_report_a2_20261206_172812 | 44 | 11 | 0.25 | 2 | 11 | mt105_reasoning 5, mt134_extraction 2, mt132_extraction 1, mt124_coding 1, mt135_extraction 1, mt93_roleplay 1 |
| d_report_d1_20261206_191559 | 78 | 18 | 0.23 | 7 | 18 | mt105_reasoning 6, mt134_extraction 4, mt132_extraction 4, mt124_coding 3, mt113_math 1 |
| d_report_d2_20261206_230950 | 80 | 21 | 0.26 | 5 | 21 | mt105_reasoning 8, mt134_extraction 4, mt124_coding 4, mt132_extraction 4, mt131_extraction 1 |
| d_report_d3_20261207_020901 | 78 | 19 | 0.24 | 7 | 19 | mt123_coding 3, mt134_extraction 3, mt124_coding 2, mt132_extraction 2, mt125_coding 1, mt122_coding 1, mt91_roleplay 1, mt81_writing 1, mt105_reasoning 1, mt115_math 1, mt113_math 1, mt121_coding 1, mt131_extraction 1 |
| d_report_e1_20261207_065552 | 119 | 22 | 0.18 | 2 | 22 | mt124_coding 8, mt134_extraction 4, mt105_reasoning 4, mt131_extraction 3, mt132_extraction 2, mt135_extraction 1 |
| d_report_f1_20261207_163236 | 134 | 48 | 0.36 | 0 | 48 | mt105_reasoning 23, mt132_extraction 10, mt124_coding 6, mt134_extraction 5, mt135_extraction 2, mt131_extraction 2 |

## First attempts that crashed, by arm (blocks)

- a_report_a_20261205_144004: 6 first attempts crashed; baseline 1 (5); spec-mtpe-n1 1 (2); spec-mtpe-n2 1 (0); spec-mtpe-n3 2 (0, 5); spec-mtpe-n4 1 (2)
- a_report_a2_20261206_172812: 8 first attempts crashed; baseline 1 (0); baseline-b 1 (3); spec-mtpe-n1 1 (5); spec-mtpe-n2 1 (2); spec-mtpe-n3 1 (4); spec-mtpe-n4 3 (0, 1, 3)
- d_report_d1_20261206_191559: 12 first attempts crashed; baseline 3 (2, 4, 6); baseline-b 1 (7); ngram-cache 3 (1, 6, 7); ngram-map-k4v-m8 1 (2); ngram-mod-n24 2 (0, 6); spec-ext-n4 1 (7); spec-mtpe-n8 1 (1)
- d_report_d2_20261206_230950: 15 first attempts crashed; baseline 3 (0, 1, 6); baseline-cap 1 (0); spec-mtpe-n1 1 (7); spec-mtpe-n1-cap 1 (1); spec-mtpe-n2 2 (3, 7); spec-mtpe-n2-cap 3 (2, 4, 7); spec-mtpe-n4 1 (7); spec-mtpe-n4-cap 3 (0, 2, 4)
- d_report_d3_20261207_020901: 12 first attempts crashed; baseline 4 (0, 4, 6, 7); baseline-c4 1 (2); spec-mtpe-n1 1 (7); spec-mtpe-n1-c8 3 (2, 4, 6); spec-mtpe-n2-c8 3 (2, 5, 7)
- d_report_e1_20261207_065552: 19 first attempts crashed; baseline-b 2 (0, 1); spec-mtpe-n1 2 (6, 9); spec-mtpe-n2 1 (1); spec-mtpe-n2-p30 2 (4, 7); spec-mtpe-n2-p75 5 (0, 2, 3, 5, 6); spec-mtpe-n4-p30 1 (2); spec-mtpe-n4-p75 2 (1, 2); spec-mtpe-n8-p75 4 (0, 5, 6, 9)
- d_report_f1_20261207_163236: 34 first attempts crashed; spec-mtpe-n1 2 (2, 6); spec-mtpe-n1-g0 6 (0, 3, 4, 5, 6, 7); spec-mtpe-n2 1 (0); spec-mtpe-n2-g0 5 (1, 2, 4, 7, 9); spec-mtpe-n2-p30 7 (0, 2, 4, 5, 6, 7, 9); spec-mtpe-n2-p30-g0 4 (0, 1, 5, 7); spec-mtpe-n2-p30-r0 5 (0, 1, 5, 6, 9); spec-mtpe-n2-r0 4 (1, 3, 5, 9)
