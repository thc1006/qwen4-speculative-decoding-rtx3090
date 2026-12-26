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

## The load pilot's control

`bench/r_control.py`, guarded by `tests/test_r_control.py`. A pilot is a
directory `results/pilot/rload_<YYYYmmdd_HHMMSS>` holding the driver's
`env.txt`, `RUN_COMPLETE` and zeroed-clock records, and the runner's records in
`r1/`. The runner is invoked once, with the twelve arms, `BENCH_REPEATS=1`,
`BENCH_ORDER=cyclic`, `BENCH_LOAD_PILOT=on` and `BENCH_P_PILOT_LONG`. The first
two prompts every arm must hold are the prompt file's first two, and the
problems a `r1/RUN_FAILED.json` lists are reasons to fail.

### Command lines

- Before `D_PILOT=load-r1`:
  `python3 bench/r_control.py --may-pilot results/pilot` (the directory must
  exist). Exit 0 and `pass: ...` when the earlier pilots leave room for
  another; else exit 1 and `refused: ...`.
- After the pilot: `python3 bench/r_control.py PILOT`. Writes
  `PILOT/r_control.json`, prints the verdict, each arm's counts, the collapses
  and the reasons; exit 0 on a pass, 1 on a fail.
- Before the run:
  `python3 bench/r_control.py --require PILOT --commit SHA > r_control_check.txt`.
  Exit 1 refuses the run. On exit 0 the line is
  `pass <PILOT> pilot commit <sha> run commit <SHA>`, and the run's `env.txt`
  records it as `positive control: $(head -1 r_control_check.txt)`.

### `env.txt` lines required of a load pilot

```
pilot: load-r1 ...
git: <40 hex digits> <N> modified tracked files
old model file: <path> sha256 <sha256> (<bytes> bytes)
new model file: <path> sha256 <sha256> (<bytes> bytes)
its second file: <path> sha256 <sha256> (<bytes> bytes)
model check: checked: 4 files, 3 distinct ...
kernel log: read by sudo -n journalctl -k before the run
Phase R pilot's further prompts: <tag>,<tag>,...
```

The paths, sha256 values and sizes are `bench/r_plan.py`'s `files()`, the paths
relative to the repository's root; "its second file" is the new file's second
split. The prompts are `r_plan.pilot()`'s. There is no `Qwen3.6's file:` line.
`--require` also needs the pilot to have run with 0 modified tracked files.

### A failed pilot

- No further pilot may follow a crash in any arm (a server that does not start
  is one, at any number of slots), a hang (a record's `hang`, or a request over
  120 s while its server lived), `HANG.json`, `LOAD_STOPPED.json` or
  `CRASH_GATE_FAILED`.
- An arm under its acceptance floor, peak memory less than 512 MiB under CUDA's
  total, or an allocation failure in a server log uses the one further pilot.
- For every other failure the control cannot tell a fault of the harness, the
  build or the files from another, so a note says which.

Before another pilot each failed one needs `PILOT/CAUSE.txt`, one line of each:

```
date: YYYY-MM-DD
kind: fault
cause: <what happened>
```

`kind` is `fault` (of the harness, the build or the files) or `other`.

A pilot that was interrupted (a reboot, a lost session: no check failed, but it
is not complete) is a failed pilot here too. Its note says `kind: fault`, a
fault of the harness, and `cause:` says what interrupted it.
`--may-pilot` and `--require` read every `rload_` directory beside each other
again from its records. A second failure that uses the further pilot ends the
phase. A collapse is listed in `collapses` and fails nothing.

### How the report reads the verdict

`analysis/r_report.py` calls `r_control.report_problems(env)` with the text of
the run's `env.txt`. An empty list means the run names a load pilot that passed
at its commit, or at an ancestor that differs from it in PREREGISTRATION.md
alone, and records no modified tracked file. It asks git for the ancestry, not
the pilot's directory for anything.
