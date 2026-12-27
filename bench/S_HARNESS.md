# Phase S: what the harness does

PREREGISTRATION.md's Phase S section is what binds; this page maps it to the
code. Phase S is Phase R's harness (bench/R_HARNESS.md) with Phase S's prompt
file, sixteen arms on the new model file alone, and another schedule of
sub-blocks. The arms, the schedule, the families and the decision are
`analysis/s_predictions.py`'s; the code imports them.

## Interfaces

### `BENCH_S_RUN`

`on`, `off` or unset; anything else is refused. `on` needs `BENCH_P_RUN=on`
(and so `BENCH_N_BUILD=on`), is refused beside `BENCH_R_RUN=on`, and then:

- `MODEL_TARGET` and `BENCH_ALT_MODEL` are both the new file's first split;
  every arm's name ends in `-mtp1207` (`BENCH_MODEL_SUFFIX`), so every arm
  loads `BENCH_ALT_MODEL`.
- `BENCH_ARMS` holds names of `s_predictions.ARMS` only.
- Without `BENCH_LOAD_PILOT=on` the runner reads
  `bench/prompts/s_prompts.jsonl` in place of Phase H's file and refuses any
  sha256 but `s_predictions.PROMPTS_SHA`. With it the runner reads Phase H's
  file and refuses Phase S's sha256.
- The square is `BENCH_ORDER=williams` with `BENCH_REPEATS=8`,
  `BENCH_SCHEDULE_SEED` set to `s_predictions.SEED` and the sixteen arms in
  the order of `s_predictions.ARMS`. Its `schedule` is eight rows of arms: row
  s is the three sub-blocks of super-block s in the order they run.
- A retry and the load pilot are not `williams`, and are not held to the
  sixteen arms or to eight repeats. They run one repeat.

### Manifest keys

Written by every invocation with `BENCH_S_RUN=on`, the square, a retry and the
load pilot alike, and by no other:

- `s_run`: `true`.
- `s_sub_blocks`: `s_predictions.schedule()`, the registered sub-blocks in the
  order they run.

`prompt_file` and `prompt_file_sha256` are the file the invocation read.

### A record's sub-block

A record's index is its arm's sub-block within the arm's condition: 0 to 3 at
one request in flight, 0 to 7 at two and four. In the square it is the file
name's `rep` and the record's `repeat`; the runner's repeat is the super-block
and `s_sub_block` turns one into the other. A retry's record has it in `block`,
from `BENCH_BLOCK`.

## What the runner does

Guarded by `tests/test_phase_s.py`.

- Phase P's one file is the new one: `MODEL_TARGET` and `BENCH_ALT_MODEL`.
- Every check of Phase P's stands, the 120 s request limit among them. Phase R's
  refusal of a thinking-on arm at one request in flight does not apply: four of
  the arms think with one request in flight.
- Every arm is one of the sixteen (`s_problems`).
- The load pilot fills Phase P's `collapse` and `collapse_unit` from
  `r_predictions.collapse` at the arm's drafting depth.

`bench/d_argv_check.py --s1` compares every arm's argv, as the runner builds it
from the driver's environment, with the argv Phase S's section states:
`tests/test_s_argv.py`.

## The plan

`bench/s_plan.py` reads the arms, seed, sub-blocks, hang limit, build and prompt
file from `analysis/s_predictions.py`, the new file's two splits from Phase R's
registered rows (`bench/r_plan.py`), and the pilot's further prompts from
`r_plan.pilot()`. `blocks` compares the schedule with the table in
`analysis/s_predictions_output.md`. Guarded by `tests/test_s_plan.py`.

## The driver

`D_RUN=s1` and `D_PILOT=load-s1` in `bench/run_d.sh`, guarded by
`tests/test_phase_s_driver.py`. Beyond Phase R's `r1` and `load-r1`:

- Only the new file's two splits are checked and hashed.
- Phase S's section has no hang sentence. The driver reads Phase R's, whose
  rules Phase S applies; a sentence in Phase S's section would be read instead.
- The run takes the prompt file's sha256 from Phase S's section, the load pilot
  Phase H's.
- `python3 bench/s_prompts.py check --offline` runs before anything of the card
  or a server, in the run and in the load pilot.

## The load pilot's control

`bench/s_control.py`, guarded by `tests/test_s_control.py`. A pilot is a
directory `results/pilot/sload_<YYYYmmdd_HHMMSS>` holding the driver's
`env.txt`, `RUN_COMPLETE` and zeroed-clock records, and the runner's records in
`s1/`. The runner is invoked once, with the sixteen arms, `BENCH_REPEATS=1`,
`BENCH_ORDER=cyclic`, `BENCH_LOAD_PILOT=on` and `BENCH_P_PILOT_LONG`. The
checks are Phase R's (`bench/r_control.py`) with the changes the section's
"Load pilot" paragraph lists: the file checks are against the new file, a
depth-n arm's argv and logged `n_max` are n, and each MTP arm accepts at least
its depth's floor over its first two prompts.

### Command lines

- Before `D_PILOT=load-s1`:
  `python3 bench/s_control.py --may-pilot results/pilot`. Exit 0 and
  `pass: ...` when the earlier pilots leave room for another; else exit 1 and
  `refused: ...`.
- After the pilot: `python3 bench/s_control.py PILOT`. Writes
  `PILOT/s_control.json`, prints the verdict, each arm's counts, the collapses
  and the reasons; exit 0 on a pass, 1 on a fail.
- Before the run:
  `python3 bench/s_control.py --require PILOT --commit SHA > s_control_check.txt`.
  Exit 1 refuses the run. On exit 0 the line is
  `pass <PILOT> pilot commit <sha> run commit <SHA>`, and the run's `env.txt`
  records it as `positive control: $(head -1 s_control_check.txt)`.

### `env.txt` lines required of a load pilot

```
pilot: load-s1 ...
git: <40 hex digits> <N> modified tracked files
new model file: <path> sha256 <sha256> (<bytes> bytes)
its second file: <path> sha256 <sha256> (<bytes> bytes)
model check: checked: 2 files, 2 distinct ...
kernel log: read by sudo -n journalctl -k before the run
Phase S pilot's further prompts: <tag>,<tag>,...
```

An `old model file:` or `Qwen3.6's file:` line fails the control. `--require`
also needs the pilot to have run with 0 modified tracked files.

### A failed pilot

Phase R's rules, over the `sload_` directories (bench/R_HARNESS.md, "A failed
pilot"), with the note in `PILOT/CAUSE.txt`.

## The grades

`python3 analysis/s_grade.py RUN_DIR`, after the run and apart from it, writes
`RUN_DIR/s_grade.json`, guarded by `tests/test_s_grade.py`. It grades Phase S's
GSM8K and HumanEval prompts by Phase N's rules and in its sandbox, with the
answers and entry points committed in `docs/prompts/s_answers.json`.

## The report

`analysis/s_report.py`, guarded by `tests/test_s_report.py`. It loads the run,
finds the reasons for no verdicts, has `analysis/s_judge.py` judge it and
`analysis/s_described.py` describe it, and prints (`tests/test_s_judge.py`,
`tests/test_s_described.py`). `RUN_DIR` is `results/s1_<YYYYmmdd_HHMMSS>` with
the square in `sq1/`, a retried arm-run in
`retry_<arm>_rep<s>/<arm>__rep0.json` and a second retry in
`retry2_<arm>_rep<s>/`, `s` its sub-block.

### The driver's command lines

- After the square, round 1; after round 1, round 2:

  ```
  python3 analysis/s_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err"
  ```

  One `ARM SUBBLOCK` line for each arm-run to run again, nothing else on
  standard output. Exit 0, also with no line. Exit 1 stops the run: one reason
  keeps half or more of the schedule's first answered attempts, a baseline's
  among them, from counting, or the square's manifest cannot be read. Exit 2 is
  a wrong command line. Any other exit is a crash of the script and stops the
  run too.
- Each line is one runner invocation with the square's environment and
  `BENCH_ARMS=<ARM> BENCH_ORDER=cyclic BENCH_REPEATS=1 BENCH_BLOCK=<SUBBLOCK>`,
  its output directory `retry_<arm>_rep<s>` in round 1 and `retry2_<arm>_rep<s>`
  in round 2. `BENCH_ONLY_TAGS` stays unset.
- After the run, `python3 analysis/s_grade.py RUN_DIR`, and after
  `ACTIVITY.txt` is written in `RUN_DIR`:

  ```
  python3 analysis/s_report.py "$OUT" > analysis/s_report_s1_<stamp>.md
  ```

  Exit 0: verdicts computed. Exit 1: no verdicts, or `s_grade.json` missing or
  refused, or no `ACTIVITY.txt`, when nothing is printed. Exit 2: usage. Exit 3:
  the script crashed and printed no report.

The report reads the run's directory, the committed files its rules name and
every other run of the phase that HEAD holds under `results/`, so a report
printed again after another run is committed can differ. Home directories'
names, e-mail addresses and IPv4 addresses are replaced in what it prints.

### What the report reads of the driver's records

The pilot's lines above apply with these differences: `run: s1 ...`,
`pilot: 0 ...`, and no list of further prompts. Besides, `env.txt` holds:

```
positive control: pass <PILOT> pilot commit <sha> run commit <SHA>
build's clone: <path>  HEAD <commit>  tree <tree>  status: clean
build's record: <record> sha256 <sha256>; <N> files of 1 build, 0 differences
offsets_zeroed: yes ...
crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed <clocks>
```

`offsets.txt` holds the `restored: nvidia-settings ...` line and
`bench/gpu_state.sh --expect passed after the restore`, each dated or not. The
directory holds `RUN_COMPLETE`, `gpu_state_after.txt` and `ACTIVITY.txt`, and
none of `STOPPED.txt`, `OFFSETS_NOT_RESTORED` or the runner's stop markers.

### Which run is judged

As Phase R's (bench/R_HARNESS.md, "Which run is judged").

### How the report reads the section

- Where the section does not say which of two reasons a comparison carries,
  the first that holds is given: no verdicts in the run, an arm failing the
  crash rule, an arm left out of the known negative, the known negative failed
  or not judged, too few prompts or sub-blocks. Every one of them leaves the
  comparison not judged.
- With one request in flight a counted collapse is listed and removes nothing;
  at two and four it removes the arm's sub-block from the comparisons that use
  that arm. The report prints each ratio with the removed sub-blocks and
  without them.
- The earlier runs' ratios beside this run's are computed by
  `s_predictions.stand_in`, from Phases M, I, N and R, every sub-block
  counted. They are its stand-ins, and Phase I's ratio of depth 2 over none
  with thinking on, which is read beside and is no stand-in.
- Under Phase P's "Requests in flight", a first streamed token later than 3
  times its level's median is listed. A level is a number in flight, as in
  Phase P's report: thinking on and off at one in flight share a median.
  Thinking-on requests that returned no reasoning text are listed, as in Phase
  R's report. Both listings are `analysis/r_described.py`'s.
- By kind, a prompt's ratio at one request in flight is over the sub-blocks in
  which both arms' requests counted; in flight, where the estimate has no value
  per prompt, it is from each request's own decode rate, which depends on its
  batch partners.
