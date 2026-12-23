# Phase Q: what the harness does

Phase Q's run, as `~/qwen4-design/phase_q_memo.md` (revision 5, with the
decisions of 2026-12-22) designs it, item by item: where it is implemented and
which test guards it. Tests are in `tests/test_phase_q.py`,
`tests/test_q_control.py` and `tests/test_q_report.py`; every guard has a
mutation in `tests/mutate.py` (the `QH` entries, and `QS15` for KN1's field)
that its test kills by an assertion.

Phase Q is Phase N's harness (its build, Qwen4's file, its argv, the warm-up,
the stream records, per-request resume, the crash gate, the offset zeroing and
its restore) with eight arms that differ in their sampling, their seed and
their draft sampling. The plan is `analysis/q_predictions.py`'s and
`bench/q_probe.py`'s, read through `bench/q_plan.py`. Nothing in the tests
runs a GPU binary or starts a real server: the runner starts
`tests/fake_g_server.py` with its `q` behaviour.

Status: built on branch `phase-q-harness`, before the probe has run.
PREREGISTRATION.md has no Phase Q section yet; the driver refuses `q1` and
`load-q1` until it does. The tests write the section
`analysis/q_predictions.py --section` prints from the synthetic probe fixture
(`tests/fixtures/q_probe_fixture`) into their own copy of the registration.

## 1. The plan: `bench/q_plan.py`

- `arm_spec`: what an arm's name means. Phase N's Qwen4 arm, exactly, then
  Phase Q's suffixes, outermost first: `-prob` (probabilistic drafts, an MTP
  arm's alone), `-s<N>` (the seed, no leading zero) and `-t1` (the file's
  default sampling); `-prob` and `-s<N>` need `-t1`. Without `-t1` the body is
  Phase N's: temperature 0, seed 42 (`TheNames`; QH6, QH7).
- `body_fields`: the sampling fields every request of the arm sends, its
  warm-up's included: at `-t1` bench/q_probe.py's `T1` (temperature, top_k,
  top_p and min_p) and the arm's seed (`TheNames`, `TheArmRuns`; QH8, QH9).
- `constants`: the plan's values, `NAME=value`, for the driver, imported from
  `analysis/q_predictions.py`, bench/q_probe.py and Phase N's modules, never
  typed (`TheSchedule.test_the_plans_constants_are_imported`; QH49).
- `blocks 8x8 | 8x6 | 6x6`: the square drawn with seed 20261230 (the runner's
  Williams rows, shuffled), refused unless it is one row an arm of the arms
  each once and balanced; `8x6` is the eight arms' square's first six rows,
  `6x6` the fallback's six arms (arms 7 and 8 dropped) in their own square.
  The runner's square and the plan's are the same rows
  (`TheSchedule`; QH44, QH48).
- `design`: the design Phase Q's section registers, its one sentence "The
  design is A arms in B blocks", which `analysis/q_predictions.py`'s cascade
  writes from the probe's data. Refused with no `## Phase Q:` section, with the
  sentence other than once, or with a design that is not a step of the cascade
  (`TheSchedule.test_the_design_is_the_sections_one_sentence`; QH45 to QH47).
- `pilot`: the load pilot's prompts, the prompt file's first two (Phase N's
  pilot prompts); `PILOT_REPEATS` is 2.

## 2. The runner: `bench/retest_runner.py`, `BENCH_Q_RUN=on`

`BENCH_Q_RUN=on` needs Phase N's build (`BENCH_N_BUILD=on`), refuses Phase N's
second model and `BENCH_P_RUN=on`. `BENCH_Q_ROUND` (0, 1 or 2) and
`BENCH_Q_DESIGN` (8x8, 8x6 or 6x6) are Phase Q's alone (`TheRefusals`; QH1 to
QH5). Every other phase's refusals stand
(`TheRefusals.test_the_other_phases_refusals_stand`).

- Names (`q_parse_arm`): bench/q_plan.py's `arm_spec`, then Phase N's
  `parse_stream_arm` of the inner arm, with `sampling`, `seed` and
  `draft_sampling`. Outside Phase Q the suffixes name no arm.
- Settings (`q_problems`, through `n_problems`): the h100 prompts streamed,
  resume on, one request at a time on one pinned slot, thinking on, one build
  and Qwen4's file, `--spec-draft-sampling greedy` once in the common argv,
  the registered hang (`BENCH_REQUEST_LIMITS=all:120`). The square
  (`BENCH_ORDER=williams`) names its design, runs the design's arms with seed
  20261230, and is round 0; a load pilot has no design and no round
  (`TheRefusals.test_each_setting_phase_q_needs`; QH24 to QH32).
- The schedule: under `BENCH_Q_DESIGN` the runner draws the whole square of
  the design's arms, checks it balanced, and runs its first `BENCH_REPEATS`
  rows: all of them for 8x8 and 6x6, six for 8x6. A design whose arms or
  blocks are not the run's is refused (`TheSchedule`; QH33, QH34). The
  manifest's position and carryover balance fields say what the six rows of
  8x6 lose.
- Request bodies (`chat(sampling=...)`): every Phase Q request names its
  arm's sampling (`q_sampling`, from `body_fields`), the warm-up's included;
  a Phase Q request without it, or a request of another phase with it, raises
  before anything is sent (`TheBody`, `TheArmRuns`; QH10 to QH14).
- Draft sampling (`server_cmd(draft_sampling=...)`, `arm_draft_sampling`): a
  `-prob` arm's server runs `--spec-draft-sampling probabilistic`, put in the
  place of the common argv's `greedy`, so the flag is there once; every other
  arm runs the common `greedy`. A common argv without the flag gives a
  `-prob` arm no place for it and raises (`TheArgv`; QH15, QH16).
- Each row records `sampling`, `draft_sampling`, `q_round`, `kn1_excluded`
  and `kn1_why`, in the run and in the load pilot (`Q_ROW`;
  `TheArmRuns`, `TheLoadPilot`; QH17).
- KN1's exclusion rule (`q_kn1`): a request does not enter KN1 when it is a
  retry round's, a second attempt, or on any server after its arm-run's first;
  each crash starts the next server, so every later request of that arm-run is
  out too. The reason is recorded (`TheKN1Rule`, in every arm with a crash
  and a resume, and a retry round's invocation; QH18 to QH20).
- `/props`: each server's default sampling (`default_generation_settings`'s
  `params`) is recorded as `props_sampling` (`TheArmRuns`; QH23).
- `LLAMA_TRACE`: `arm_env_of` gives every server `LLAMA_TRACE=1` in a Phase Q
  load pilot and in no run. The variable in the invocation's environment is
  refused as the runner loads, with Phase F's variables (`GRAPH_ENV_NAMES`),
  and `bench/run_d.sh` unsets every `LLAMA_*` variable before it starts
  (`TheRefusals`, `TheLoadPilot`, `TheArmRuns`; QH21, QH22).
- The manifest: `q_run`, `q_design`, `q_round`, `arm_sampling`,
  `arm_draft_sampling`, `llama_trace`; `temperature` and `seed`, one value for
  every other run, are null (`TheArmRuns`; QH35).

## 3. The argv check: `bench/d_argv_check.py --q1`

The arms must be the design's: `BENCH_Q_DESIGN`'s, else the section's, the
eight arms or the fallback's six; with neither, either set. The environment
must be Phase Q's. Each arm's flags after the binary, without `-m`, `--host`
and `--port`, must be `registered_q_argv`'s: Phase N's registered argv of its
Qwen4 baseline, or of depth 2 with `--spec-draft-n-max` the arm's depth (depth
1 included), a `-prob` arm's with `probabilistic` for `greedy`; `-m` Qwen4's
file on the build's server; every flag one the build's `--help` lists; and the
server's environment beyond the runner's own empty, `LLAMA_TRACE=1` alone in
the load pilot (`TheArgv`; QH36 to QH43).

## 4. The driver: `bench/run_d.sh` `D_RUN=q1` and `D_PILOT=load-q1`

Phase Q is Phase N's driver path (`QZ`) with Qwen4's file alone (`ONE4`,
Phase P's reading shared): the build's record and tree, the prompt file's
sha256 and the files read from Phase N's section and its addendum; the hang
and the design from Phase Q's section; the plan from bench/q_plan.py, the
seed and the arms typed in the driver and held to the plan's
(`TheDriverRunsQ1`; QH54, QH55, QH61, QH62).

- `q1`: the offsets zeroed, the kernel log read before the run, the argv check
  and `q_plan.py blocks DESIGN` in the preflight, a passing
  `bench/q_control.py --require` of the newest `results/pilot/qload_*` (no
  other can be named) on this clean commit; the design's square (`BENCH_Q_ROUND=0`,
  `BENCH_Q_DESIGN`), then two retry rounds by request from
  `analysis/q_report.py --retries N`, each runner invocation told its round
  (QH50 to QH53, QH56 to QH58, QH60).
- `load-q1`: the design's arms, each twice on its own server
  (`BENCH_REPEATS=2`, cyclic), on the first two prompts, with the offsets
  zeroed; no control is required before it (QH59).
- Crashes, the crash gate, a hang and a server with no warm-up stop the run as
  they stop Phase N's.

## 5. The pilot's control: `bench/q_control.py`

`python3 bench/q_control.py PILOT_DIR` writes `q_control.json`; `--require
PILOT_DIR --commit SHA` is what the driver runs. The checks, each failing the
pilot in every arm where it can (`tests/test_q_control.py`; QH63 to QH81):

- Phase N's checks of each server read for the arm's Phase N arm at its depth
  (Phase H's `server_problem`: commit, libraries, mapped objects, argv,
  environment, CPUs, slots, MTP parameters), a `-prob` arm's argv read back to
  `greedy` once its `probabilistic` is checked; the warm-up; the file, its
  architecture and the draft context; the rendered first prompt; memory and
  time to ready recorded; the log scrubbed, no allocation failure, no `Drafts
  may degrade`; the streams by Phase I's rules; the step counts; a baseline
  that drafts nothing; peak memory 512 MiB under CUDA's total; no crash.
- `LLAMA_TRACE=1` in every server's environment, and nothing else.
- The trace's detector live: `accepted x/y draft tokens` lines in every MTP
  server's log, none in a baseline's, no `(restore checkpoint)` line.
- The sampling by `-lv 4`: one `sampler params` block for the warm-up and one
  for each request, each its arm's (bench/q_probe.py's `param_mismatch`);
  `/props` the file's defaults; each row's recorded sampling, draft sampling,
  round 0 and KN1 standing.
- Each MTP arm of arms 3 to 7, in each arm-run, accepts at least the floor the
  section gives for its type, held to the floors `analysis/q_predictions.py`
  computes from the probe summary the section names, read again by its
  sha256; arm 8 at least Phase N's pilot floor at depth 2.
- Reproducibility: each prompt's text the same in an arm's two arm-runs.
- Described: arm 8's texts against Phase N's depth-2 texts of the same prompts.

## 6. The report: `analysis/q_report.py`

`python3 analysis/q_report.py RUN_DIR` (`analyse`) and `--retries N RUN_DIR`. The design, and with it the
fallback (arms 7 and 8 dropped, m 3, D1 alone at 95 %, no KN3), is the one Phase Q's section registers
(bench/q_plan.py `design`); a `--fallback` flag that disagrees is refused (QH154, QH155).

- **Whole-run gates** (`gates`, Phase N's and P's read for Phase Q): RUN_COMPLETE; env.txt a run (pilot 0)
  and not under a pilot directory, run q1, the load pilot's passing control (qload_) at this commit, no
  tracked file modified, the offsets zeroed and every check of the card the zeroed one, the kernel log read,
  the build's clone and record, Qwen4's two files; gpu_state_after.txt; ACTIVITY.txt, the reading of the
  activity rule; no OFFSETS_NOT_RESTORED or STOPPED.txt; no HANG.json, DRIVER_GONE.json, NO_WARMUP.json, LOAD_STOPPED.json or CRASH_GATE_FAILED in any
  arm-run's directory; one reason common to half the square; a record of every arm-run of the square, each
  held by `record_problems` (the retry rounds' manifests against sq1's files and offsets, the block and
  repeat, crashes a list, one server record an instance, every log naming Qwen4's file alone, one request in
  flight). Any gate
  withholds every verdict; the build's and files' ones (and `material`'s) also leave the known negatives
  unscored (QH145 to QH151).
- **The material** (`material`): the registered design; each manifest against `manifest_want`; the prompt
  file and the build; Qwen4's two files (QH95 to QH100, QH108).
- **The server gate** (`server_problem`, shared with the pilot's control) (QH70, QH81, QH89, QH90).
- **Each request's sampling** (`sampling_problem`): its `-lv 4` sampling line, which the runner records as
  `log_sampling` by the count of tasks launched before it, against its arm's body; its server's /props
  against the file's sampling and llama.cpp's off switches (bench/q_plan.py `props_problem`). A request off
  its sampling does not count; the report gives the count and each reason.
- **Attempts and the crash rule:** tokens weighed as Phase N weighs them (`weigh`: Phase H's
  `attempt_tokens`, Phase I's `fill_rows` and `sent_once`); arms 3 to 7 against arm 1, own D and O crashes,
  exact binomial at 0.05; a failing arm not judged with its comparisons (QH91 to QH94, QH143, QH144).
- **KN1** reads each row's `kn1_excluded` (a retry round's request, a second attempt, a later server, the
  request after a broken stream), every arm of the design judged, pooled over arms 1 to 7, an arm that
  failed the crash rule among them; arm 8 described
  (QS15, QH87, QH139). **KN2**
  leaves out a prompt only for arm 1's or arm 2's requests (QH138). **KN3** per prompt against Phase N's
  committed depth-2 texts, both sides by `text_of`, 5 of 8 blocks (4 of 6), at most 10 prompts not judged;
  it voids arm 8's rate against Phase N's arm alone (QH135, QH140 to QH142).
- **The predictions:** every line of the design's list, scored as section 7 says; the known negatives are
  printed and scored whatever withholds the verdicts (QH101 to QH107, QH152, QH153).
- **Described:** the requests out of KN1 (those that do not count among them), Phase P's collapses, arm 2's texts against arm 1's, crashes by
  class, and, where KN3 holds, arm 8's rate over Phase N's depth-2 arm's (`arm8_against_n`). The same
  directory gives the same bytes.

## Defects this branch fixes in the probe's and the scripts' branches

- `analysis/q_report.py` on `phase-q-scripts` judged KN1 over requests with
  `server_instance == 0`. The runner numbers an arm-run's first server 1, so
  on a real run no request would have entered KN1, every arm would have been
  "not judged", and every verdict withheld. The synthetic tests built their
  rows with instance 0 and did not see it. KN1 now reads the runner's own
  record of the rule (QS15, QH87).
- `bench/q_probe.py` waited for its server with the runner's `wait_health`.
  On bench-descent that wait reads a pidfd only a server `own_spawn` started
  carries, so every probe server failed to start ("a server not started by
  own_spawn"), and 18 of the probe's 93 tests failed here. The probe now waits
  by the pidfd it holds itself (`wait_ready`; `TheReadyWait`; QH88). The probe
  on `phase-q-probe`, based on main, is not affected until it is rebased onto
  bench-descent.
- `tests/test_q_probe.py`'s `TheSeed` fails on `phase-q-scripts`: it asserts
  that no `analysis/*_predictions.py` names seed 20261230, and
  `analysis/q_predictions.py`, added there, names it as Phase Q's own seed.
  The test now exempts that file and requires it to name the seed once.

## Decided with the coordinator on 2026-12-23 (memo, section 18)

- The load pilot runs each arm twice, each time on its own server; the memo's
  item 7 says "each arm once". The second arm-run is what the reproducibility
  check compares.
- Arm 8 (depth 2 at temperature 0, Phase N's own arm) is held to Phase N's
  pilot floor at depth 2; the probe's floors are for arms 3 to 7.
- KN1's rule counts any server after an arm-run's first as resumed, a server
  started after a crash in startup or warm-up included.
- The section's sentences on KN1, the hang and the load pilot changed in
  `analysis/q_predictions.py` to say the above, and the hang's sentence is the
  form `bench/run_d.sh` reads.
- The probe is run from this branch: the standalone `phase-q-probe` branch is
  superseded for it, its wait being the one bench-descent breaks.

## What still depends on the probe

- The registration: PREREGISTRATION.md's Phase Q section, printed by
  `analysis/q_predictions.py --probe <dir> --section` from the probe's
  summary, its design (the cascade), its floors and every planning figure.
  Until it is committed, `q1` and `load-q1` are refused.
- The `-lv 4` sampling block's format and the `accepted` lines' format with
  `LLAMA_TRACE=1` on this build: the probe's part A shows both detectors live
  on the real server before anything relies on them; the fake server writes
  the format the probe's parsers read.
- The report's predictions: the lines it scores are the section's, which the
  probe's summary decides.
- The values `/props` gives for llama.cpp's other samplers (bench/q_plan.py
  `OFF_DEFAULTS`, from common/common.h): the probe's part A records the raw
  /props, which must show them before the registration.
