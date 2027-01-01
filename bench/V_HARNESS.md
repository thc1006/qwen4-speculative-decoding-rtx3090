# Phase V: what the harness does

PREREGISTRATION.md's Phase V section is what binds; this page maps it to the
code. Phase V is Phase S's harness (bench/S_HARNESS.md) at two and four
requests in flight, thinking on and off, with its own prompt file, twenty arms
and another schedule. The arms, the schedule, the control, the families and the
predictions are `analysis/v_predictions.py`'s; the code imports them.

## Interfaces

### `BENCH_V_RUN`

`on`, `off` or unset; anything else is refused. `on` needs `BENCH_S_RUN=on`, is
refused beside `BENCH_T_RUN=on`, and then:

- `BENCH_ARMS` holds names of `v_predictions.ARMS` and `AA_ARMS` only: four
  depths at `c2`, `c4`, `c2-off` and `c4-off`, and the control's two names with
  thinking on and off (`-aa1-c4`, `-aa2-c4`, `-aa1-think0-c4`,
  `-aa2-think0-c4`). An `-aa` name has the file, the argv and the request
  bodies of its condition's arm without speculation.
- Without `BENCH_LOAD_PILOT=on` the runner reads
  `bench/prompts/v_prompts.jsonl` and refuses any sha256 but
  `v_predictions.PROMPTS_SHA`. With it the runner reads Phase H's file.
- The square is `BENCH_ORDER=williams` with `BENCH_REPEATS=8`,
  `BENCH_SCHEDULE_SEED` set to `v_predictions.SEED` and the twenty arms in the
  order of `v_predictions.ARMS` then `AA_ARMS`.

### Manifest keys

`s_run` and `s_sub_blocks` as Phase S's, the sub-blocks being
`v_predictions.schedule()`, and `v_run`: `true`.

### A record's sub-block

0 to 7 for the sixteen condition arms, 0 to 3 for the control's names.
Super-block s holds the control's sub-block s // 2 (thinking on where s is
even, off where it is odd), then the four conditions' sub-block s rotated left
by s mod 4.

## The plan and the argv

`bench/v_plan.py` is `bench/s_plan.py`'s interface for this phase; `blocks`
compares the schedule with the table in `analysis/v_predictions_output.md`.
`bench/d_argv_check.py --v1` compares every arm's argv, as the runner builds
it, with the argv Phase V's section states (`tests/test_v_argv.py`).

## The driver

`D_RUN=v1` and `D_PILOT=load-v1` in `bench/run_d.sh`, guarded by
`tests/test_phase_v_driver.py`. As `s1` and `load-s1`, with Phase V's plan,
prompts, control and report, `BENCH_V_RUN=on`, and:

- Phase V's section has no hang sentence; the driver reads Phase R's.
- A retry line names a sub-block 0 to 3 for the control's names and 0 to 7 for
  every other arm.

## The load pilot's control

`bench/v_control.py`, guarded by `tests/test_v_control.py`. A pilot is
`results/pilot/vload_<YYYYmmdd_HHMMSS>` with the driver's files and the
runner's records in `v1/`. The checks are `bench/s_control.py`'s over the
twenty arms; the floors an MTP arm must accept are those Phase V's section
gives, and the manifest must say `v_run`. The commands are Phase S's with
`v_control.py`:

- `python3 bench/v_control.py --may-pilot results/pilot` before the pilot;
- `python3 bench/v_control.py PILOT` after it, which writes
  `PILOT/v_control.json`;
- `python3 bench/v_control.py --require PILOT --commit SHA` before the run.

The driver's `env.txt` of a pilot holds Phase S's lines with `pilot: load-v1`
and `Phase V pilot's further prompts:`. The limit on failed pilots is Phase R's
(bench/R_HARNESS.md, "A failed pilot"), over the `vload_` directories.

## The report

`analysis/v_report.py`, guarded by `tests/test_v_report.py`. It loads the run
and finds the reasons for no verdicts with a copy of `analysis/s_report.py`
in which Phase V's arms, sub-blocks, checks and plan replace Phase S's, has
`analysis/v_judge.py` judge it (`tests/test_v_judge.py`) and
`analysis/v_described.py` describe it. There are no grades. The command lines,
exit codes and `ACTIVITY.txt` rule are Phase S's (bench/S_HARNESS.md, "The
driver's command lines"), with `v_report.py` and `results/v1_<stamp>`:

```
python3 analysis/v_report.py "$OUT" > analysis/v_report_v1_<stamp>.md
```

`env.txt` holds Phase S's lines with `run: v1` and a positive control from a
`vload_` pilot.

### Which run is judged

As Phase R's (bench/R_HARNESS.md), the control of the two thinking modes in
place of the known negative: a completed run with no breach of the activity
rule in which either control fails or cannot be estimated is not run again
unless its build, files, prompts, design or manifest settings were not the
registered ones.

### How the report reads the section

- Where more than one reason leaves a comparison not judged, the first that
  holds is given: no verdicts in the run; its thinking mode's control failed
  or not estimable; for thinking off, a response with reasoning text; an arm
  failing the crash rule; fewer than 4 sub-blocks counted for both arms.
- The control needs all 4 of its sub-blocks counted for both names.
- Reasoning text in any response with thinking off, of a counted arm-run or
  not, the control's among them, leaves both thinking-off conditions not
  judged.
- A repeated response removes nothing; each comparison is also given without
  the sub-blocks in which one of its MTP arms holds one, as Phase S removed
  them.
- An arm's rate in a sub-block is its tokens per second over the full-load
  window (`d_report.full_load_window`); a comparison is the mean over
  sub-blocks of the log ratio of the two rates.
- Beside each thinking-on ratio the report prints the same ratio from Phases S
  and R where they measured it, over every sub-block and without those in
  which an MTP arm of it repeated (`v_described.earlier`, which reads the runs
  `analysis/v_predictions.py` reads); no earlier run had requests in flight
  with thinking off.
