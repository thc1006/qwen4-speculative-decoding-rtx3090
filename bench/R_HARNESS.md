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
  twelve arms or to eight repeats. They run one repeat: under
  `BENCH_R_RUN=on` another order with more than one is refused.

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

### A record's sub-block

As in Phase P, a square record's block index is its `repeat` (its `block` is
`null`), and a retry's record has it in `block`, from `BENCH_BLOCK`. Under
Phase R that index is the sub-block.

## What the runner does

Guarded by `tests/test_phase_r.py`.

- Phase P requires one file and Phase N's Qwen4 arm; under `BENCH_R_RUN=on`
  `r_problems` requires instead:
  - the old and new files are not one file, share a file name, are in two
    splits each, and their second splits are one device and inode;
  - every arm is one of the twelve, an old-file arm on `MODEL_TARGET` and every
    other on `BENCH_ALT_MODEL`;
  - no arm thinks with one request in flight.
- Phase I's refusal of a streamed arm on the old file lets the three old-file
  arms through, and no other.
- Every other check of Phase P's stands, the 120 s request limit among them.
- The load pilot fills Phase P's `collapse` and `collapse_unit` from
  `r_predictions.collapse` at the arm's drafting depth.

The manifest records each split's path and sha256, but the runner compares
neither file's sha256 or size with the registered values, so it cannot tell
that the two files were passed the wrong way round; that check is the driver's.
