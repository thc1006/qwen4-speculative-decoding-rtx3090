# Phase W's figures

Phase K's report (analysis/k_report_k1_20261214_155230.md): each arm's rate elasticity to the SM clock, the memory clock at 9501 MHz.

| depth | elasticity |
|---|---|
| no speculation | 0.614 |
| depth 1 | 0.578 |
| depth 2 | 0.564 |
| depth 3 | 0.525 |

Predicted change of each depth against depth 2 at core 1200 against 1695 MHz:

- no speculation: -1.69 %
- depth 1: -0.48 %
- depth 3: +1.37 %

## The schedule

| round | block | clock pair | arms in order |
|---|---|---|---|
| 1 | 1 | g1695m9501 | spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207, baseline-u4897f07-mtp1207 |
| 1 | 2 | g1200m5001 | spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207, baseline-u4897f07-mtp1207 |
| 1 | 3 | g1200m9501 | spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207, baseline-u4897f07-mtp1207 |
| 1 | 4 | g1695m5001 | spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n1-u4897f07-mtp1207, baseline-u4897f07-mtp1207 |
| 2 | 1 | g1200m5001 | spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207 |
| 2 | 2 | g1695m5001 | spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207 |
| 2 | 3 | g1695m9501 | spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207 |
| 2 | 4 | g1200m9501 | spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207 |
| 3 | 1 | g1695m5001 | spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0 |
| 3 | 2 | g1200m9501 | spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0 |
| 3 | 3 | g1200m5001 | spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0 |
| 3 | 4 | g1695m9501 | spec-mtpe-n3-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n2-u4897f07-mtp1207-think0, baseline-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0 |
| 4 | 1 | g1200m9501 | spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, baseline-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0 |
| 4 | 2 | g1695m9501 | spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, baseline-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0 |
| 4 | 3 | g1695m5001 | spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, baseline-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0 |
| 4 | 4 | g1200m5001 | spec-mtpe-n2-u4897f07-mtp1207, spec-mtpe-n1-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207, baseline-u4897f07-mtp1207, spec-mtpe-n4-u4897f07-mtp1207, spec-mtpe-n3-u4897f07-mtp1207-think0, spec-mtpe-n2-u4897f07-mtp1207-think0 |
