# Phase R: what the harness does

PREREGISTRATION.md's Phase R section is what binds; this page maps it to the
code. Phase R is Phase P's harness (bench/P_HARNESS.md) with a second model file
and a schedule of sub-blocks. The arms, the schedule and the collapse detector
are `analysis/r_predictions.py`'s, imported, never typed.

## Interfaces

### `BENCH_R_RUN`

`on`, `off` or unset; anything else is refused. `on` needs `BENCH_P_RUN=on`
(and so `BENCH_N_BUILD=on`), and then:

- `MODEL_TARGET` is the old file's first split and `BENCH_ALT_MODEL` the new
  one's, which the arms ending in `-mtp1207` (`BENCH_MODEL_SUFFIX`) load. The
  three old-file arms load `MODEL_TARGET`.
- `BENCH_ARMS` holds names of `r_predictions.ARMS` only.
- The square is `BENCH_ORDER=williams` with `BENCH_REPEATS=8`,
  `BENCH_SCHEDULE_SEED=20261231` and the twelve arms in the order of
  `r_predictions.ARMS`. Its `schedule` is eight rows of twelve arms: row s is
  the three sub-blocks of super-block s, one a condition, in the order they
  run. So a repeat is a sub-block: `<arm>__rep<s>.json` is the arm's arm-run in
  its condition's sub-block s, `repeat` s.
- A retry and the load pilot are not `williams`, and are not held to the
  twelve arms or to eight repeats. The runner holds the schedule to the
  registered one only under `williams`.

### Manifest keys

Written by every invocation with `BENCH_R_RUN=on`, the square, a retry and the
load pilot alike, and by no other:

- `r_run`: `true`.
- `r_sub_blocks`: `r_predictions.schedule()`, the 24 registered sub-blocks in
  the order they run, each `{"super", "cond", "sub", "arms", "after",
  "after_cond"}`: `cond` is `off`, `c2` or `c4`, `arms` its four arms in order,
  `after` and `after_cond` the arm before its first and that arm's condition
  (`null` for the first sub-block). It is the registered schedule, whatever the
  invocation runs; what the invocation runs is `schedule`.

In the square's manifest `schedule_is_position_balanced` and
`schedule_first_order_carryover_balanced` are `false`: the balance is within a
condition's sub-blocks, not within a row. `ordering` says what the rows are.
