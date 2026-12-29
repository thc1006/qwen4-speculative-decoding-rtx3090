# Phase T: the figures its registration rests on

From Phase S's report on `results/s1_20261229_032951`, one request at a time.

| condition | depth 1 | depth 2 | depth 3 | L: depth 1 over 2 | U: depth 2 over 3 | decision |
|---|---|---|---|---|---|---|
| on | 1.3324 | 1.4690 | 1.4583 | 0.9070 | 1.0074 (within 2 %) | depth 2, borne out |
| off | 1.3563 | 1.5136 | 1.5403 | 0.8961 | 0.9826 | depth 2, borne out |

The known negative holds: 0 of 800 pairs differ.

Prediction 3's ranges, each estimate plus or minus 5 %:

- on: depth 1 1.27 to 1.40, depth 2 1.40 to 1.54, depth 3 1.39 to 1.53
- off: depth 1 1.29 to 1.42, depth 2 1.44 to 1.59, depth 3 1.46 to 1.62

The schedule, Phase S's sub-blocks of these conditions in its order:

- super-block 0, on, sub-block 0: baseline-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207
- super-block 1, off, sub-block 0: spec-mtpe-n2-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207-think0, spec-mtpe-n3-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207-think0
- super-block 2, on, sub-block 1: spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, baseline-u4897f07-mtp1207
- super-block 3, off, sub-block 1: baseline-u4897f07-mtp1207-think0, spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0
- super-block 4, on, sub-block 2: spec-mtpe-n1-u4897f07-mtp1207, baseline-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207
- super-block 5, off, sub-block 2: spec-mtpe-n1-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0, spec-mtpe-n3-u4897f07-mtp1207-think0
- super-block 6, on, sub-block 3: spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207, baseline-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207
- super-block 7, off, sub-block 3: spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207-think0
