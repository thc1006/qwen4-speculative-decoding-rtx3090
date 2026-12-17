# Phase P: what the harness does

PREREGISTRATION.md's Phase P ("What the harness must do", the load pilot and
the rules before them) item by item: where it is implemented and which test
guards it. Tests are in `tests/test_phase_p.py`, `tests/test_p_plan.py`,
`tests/test_p_control.py` and `tests/test_p_report.py`; every guard has a
mutation in `tests/mutate.py` (the `PH-`, `PL-`, `PC-` and `PR-` entries) that
its test kills by an assertion.

Phase P is Phase N's harness (its build, its file, its argv, the warm-up, the
stream records, the crash gate, the offset zeroing and its restore) with
Phase N's Qwen4 arms alone, a thinking state per arm and two levels of
requests in flight. The plan is `analysis/p_predictions.py`'s, read through
`bench/p_plan.py`: the arms, the seed, the square, the cap, the context, the
hang, the pilot's prompts, the collapse detector and the crash classes.
Nothing in the tests runs a GPU binary or starts a real server.

Status: built on branch `phase-p-harness`.

## 1. The plan: `bench/p_plan.py`

- `constants`: the plan's values, printed `NAME=value`, for the driver,
  imported from `analysis/p_predictions.py` and Phase N's modules, never
  typed (`TheConstants`).
- `blocks`: the square drawn with the registered seed, refused unless it is
  eight blocks of the eight arms each once, balanced (each arm once at each
  position, each ordered pair adjacent once), and block for block the list in
  `analysis/p_predictions_output.md` (`TheBlocks`; PL1 to PL4).
- `pilot`: the load pilot's further prompts. The first two of the file go to
  every arm; each MTP arm at two and four in flight also gets 20 prompts,
  "those with the longest responses in Phase N". The harness reads this as
  the 20 prompts after the first two with the largest total `predicted_n`
  over Phase N's two Qwen4 arms and six blocks, ties broken by the file's
  order, printed in the file's order. Fewer than 20 candidates is refused
  (`ThePilot`; PL5 to PL10).

## 2. The runner: `bench/retest_runner.py`, `BENCH_P_RUN=on`

`BENCH_P_RUN=on` needs Phase N's build (`BENCH_N_BUILD=on`) and refuses its
second model. Every check that refuses `-c<N>` arms, thinking off or a run
without resume for other phases keeps refusing them there: Phase P has its own
branch (`p_problems`), and `h_problems` skips its two checks under
`BENCH_P_RUN=on` alone (`TheRefusals`; PH8 to PH11).

- Arm names (`p_parse_arm`): Phase N's Qwen4 arm, then at most one Phase P
  suffix, outermost: `-think0` (thinking off) or `-c<N>`, N from 2 to the
  runner's maximum with no leading zero. The inner name may carry no level of
  its own. Outside Phase P these suffixes name no arm (`TheNames`; PH1 to
  PH3).
- Settings (`p_problems`): the h100 prompts, every request streamed, no
  resume, one pinned slot at one in flight, `BENCH_THINK=on` (thinking is set
  per arm, never for the run), one build and Qwen4's file, no `-kvu`,
  `--kv-unified` or `--kv-unified-per-slot`, and in a load pilot the list of
  long prompts, each in the prompt file and named once (`TheRefusals`; PH12 to
  PH15).
- Request bodies (`chat(think=..., slot=...)`): a `-think0` request carries
  `chat_template_kwargs {"enable_thinking": false}`; no other arm's carries a
  template variable. Every request names its worker's slot as `id_slot`. Both
  raise outside Phase P (`TheBody`, `TheArmRuns`; PH4 to PH7).
- `run_arm_p`: one server instance an arm-run, no resume. At N in flight the
  server runs `--parallel N -cb -c 16384N`. The warm-up is N streamed requests
  submitted at once to a pool of N threads, one a slot; the record keeps their
  slots and how many were in flight at once. The measured requests go through
  one queue in the file's order that N workers draw from, a worker sending its
  next request when its last has ended. Each worker's slot is set once by the
  pool's initializer (`_p_worker_init`) and recorded on each row with the
  arm's thinking state and level (`TheArmRuns`; PH25 to PH29).
- The server log against the record (`p_log_tasks`, `p_match_tasks`,
  `p_slot_problems`): each `processing task` line gives a task's slot; a
  slot's first task is its warm-up, then its requests in the order its worker
  sent them. Each row takes its log facts and its own `draft acceptance` line
  from its task; the cumulative statistics line is paired per request only at
  one in flight. The log's tasks per slot must be the record's, and its slot
  line must show `kv_unified = 'false'`. `Drafts may degrade` names no task:
  at one in flight it is the one task running's, a warm-up's dropping no
  request, as Phase N reads it per request; at two and four in flight it is
  counted per server instance (`TheLogsTasks`, `TheLogAgainstTheRecord`,
  `TheDegradeLines`; PH17 to PH19, PH30, PH79, PH80).
- The arm-run's records: `aggregate` (tokens over the time from the first
  request sent to the last response) and `full_load_window`, computed by
  `analysis/d_report.py`'s own function, family F's measure; the clients' peak
  requests in flight, which the validator holds to N (PH32, PH37).
- A crash at any level (`p_crash`): one event for the server instance. In
  flight is the log's: a task with a `processing task` line and no `stop
  processing` line, a warm-up's included. A request the client has sent that
  the log does not show is not in flight; the record lists it in
  `client_in_flight` with no task. Each task in flight is read for its
  `n - 4` checkpoint line. The class is `p_crash_class`, tested equal to
  `analysis/p_predictions.py`'s `crash_class` over every combination: O for
  an Xid other than a lone 109, any CUDA error line, an HTTP error or broken
  stream from a live server, no Xid, or a kernel log that cannot be read;
  else D if tasks are in flight and every one has its
  `n - 4` line, P otherwise, none in flight (at startup) included, as Phase
  I's runner classed every crash before a measured request. A warm-up in
  flight is classed by its own `n - 4` line, so a crash in the warm-up can be
  D where Phase I's runner made it P: the deviation the section states.
  Every CUDA error line is kept (the first 20), so the report can name
  #33673's illegal memory access. The exposure is the prompt tokens of every
  request the log shows after the warm-ups; a warm-up's add nothing, as in
  Phase I. A request sent and never logged has no count in the log: the
  record names it in `sent_unlogged` (a failed request with no task; an
  answered row is the log's), and the report adds the same arm's count for
  that prompt from another arm-run, else an arm's of the same thinking state,
  whose prompt side is the same. An HTTP error or a broken stream from a live server is one of
  Phase I's class O faults and ends the arm-run the same way (no Xid, so O).
  The other workers are stopped first and send nothing more; the requests
  already in flight end, and an exception that ends a worker anywhere stops
  the others first. The arm-run is recorded once as run again whole
  (`run_again_whole`), not prompt by prompt (`TheCrashes`, `TheWorkers`; PH20
  to PH25, PH43, PH44, PH46 to PH50, PH52, PH60, PH85 to PH87, PH89 to PH91).
- The hang: a Phase P run and its load pilot are refused unless
  `BENCH_REQUEST_LIMITS` is the section's `all:120`, and the manifest records
  it with `only_tags`, `pilot_set` and the pilot's own wait. A hang's record
  reads the failed requests with the rows, so its slots match the log
  (`TheHang`; PH82 to PH84, PH88).
- The kernel log: a Phase P run, its load pilot included, is refused before
  any server starts when `BENCH_KERNEL_LOG_CMD` cannot read it; a crash whose
  kernel log cannot be read is O and its record says `kernel_log_read` false,
  which the report flags (PH51, PH52).
- A request unanswered within the hang's limit while its server lives stops
  the run (`HANG.json`, `TheHang`; PH31).
- The validator (`validate_p_run`): Phase N's, with each arm-run's own queue
  in place of the prompt file; a crashed arm-run, a slot mismatch, a unified
  cache, warm-ups not one to each slot or never all in flight at once, or a
  row sent with the other thinking state is a problem (`TheArmRuns`; PH33 to
  PH39, PH45).
- The load pilot: each arm's first two prompts, and for each MTP arm at two
  and four in flight the long prompts after them. Its record keeps Phase P's
  fields and counts, no timings. Each arm's first prompt is rendered by
  `/apply-template` with the arm's thinking state, so a `-think0` arm's
  rendering can be checked for an empty think block. The client's N in
  flight is read over the requests after the warm-up for an arm that sends
  the further prompts, and over the warm-up for one that sends none
  (`ThePilot`; PH16, PH38, PH40 to PH42, PH53, PH54).

The registration's crash rule, its definition of a request in flight, the
kernel log's checks and the pilot's in-flight reading are as the section now
states them; the harness takes no reading of its own there.

## 3. The driver: `bench/run_d.sh` `D_RUN=p1` and `D_PILOT=load-p1`

Phase P is Phase N's driver branch (its build's checks, the offsets at 0,
the crash gate, the warm-up) with these changes (`TheDriverRunsP1`; PH61 to
PH75). Both paths are shown to reach the zeroing: the offsets are set to 0
and restored, every runner's gate is the zeroed check, and a read-back
other than 0 0 or a failed zeroed gate stops them (PH76 to PH78).

- The material: the build's record and tree, the prompt file's sha256 and
  Qwen4's two files are Phase N's, read from Phase N's section and its
  addendum. The hang is read from Phase P's section and must be
  `analysis/p_predictions.py`'s. Qwen3.6's file is neither hashed nor
  passed to the runner.
- The runner gets `BENCH_P_RUN=on` and `BENCH_RESUME=off`, Qwen4's file as
  `MODEL_TARGET` and `BENCH_ALT_MODEL`, and none of Phase N's second-model
  variables.
- The plan: `p1`'s seed, arms and blocks typed in the driver must be
  `bench/p_plan.py constants`'; `bench/p_plan.py blocks` must pass before
  anything runs; the pilot gets `BENCH_P_PILOT_LONG` from `bench/p_plan.py
  pilot`, on its runner's line alone.
- The argv check is `bench/d_argv_check.py --p1`. It requires the eight arms
  of `analysis/p_predictions.py` and Phase P's environment, and for each arm
  the build's server on Qwen4's file. Its flags after the binary, without
  `-m`, `--host` and `--port`, must be the argv Phase N's section states for
  its Qwen4 arm of the same speculation, with `--parallel N -cb` and `-c
  16384N` at N in flight and nothing else changed (a `-think0` arm's is its
  thinking arm's). Every flag must be one the build's `--help` lists
  (`TheArgvCheck`; PH55 to PH59).
- The kernel log is read before anything is armed, by the runner's own
  command, and the run or the pilot is refused if it cannot be; the runner
  checks again before its first server (item 2).
- `p1` runs only after `bench/p_control.py --require` passes on the newest
  `results/pilot/pload_*`, or the one `P_PILOT` names, from this clean
  commit.
- The run: the square in one runner invocation, then two retry rounds by
  whole arm-run, `ARM BLOCK` lines of `analysis/p_report.py --retries 1` and
  `--retries 2`, each line held to an arm of the run and a block number.
- The pilot: one runner invocation over the eight arms, into
  `results/pilot/pload_*`.

The other phases' refusals are unchanged; their tests quote the mode lists
with `p1` and `load-p1` added.

## 4. The pilot's control: `bench/p_control.py`

`bench/p_control.py PILOT_DIR` reads a `results/pilot/pload_*` directory and
writes `p_control.json` beside it; `--require PILOT_DIR --commit SHA` is what
`p1` runs first. It reads the records again, compares them with the saved
verdict, requires a pass and a pilot run with no tracked file modified on that
commit or on an ancestor that differs in `PREREGISTRATION.md` alone. The
tests run the runner's load pilot on the fake server and edit its records
(`ThePPilotControl`; PC1 to PC55).

- env.txt: `pilot: load-p1`, a commit, Qwen4's two files hashed against
  Phase N's section and no Qwen3.6 file, the kernel log read before the run,
  the further prompts `bench/p_plan.py pilot` names, and the zeroed clocks as
  Phase G's control reads them (offsets.txt, the zeroed and after states, the
  crash gate in the manifest and in every record).
- The manifest: a Phase P load pilot with no Phase N second model, each
  arm's thinking state and slots, the further prompts, Phase N's build,
  prompt file, stream and request bodies, the cap, and the runner's default
  kernel log command and Xid wait, which `bench/run_d.sh` does not change.
  The runner now records the zeroed clocks, the kernel log command, the Xid
  wait and the block in a Phase P manifest; Phase G's block records them only
  under resume, which Phase P runs without.
- Phase N's server checks for every arm, made for its Qwen4 arm of the same
  speculation: an arm at N in flight must run `--parallel N -cb` and `-c
  16384N`, log N slots of 16,384 tokens and no unified cache; its argv and
  log facts are then put back to one slot and `server_problem` of
  `analysis/n_report.py` judges the rest (commit, libraries, mapped objects,
  argv, file, environment, CPUs, MTP parameters). One server per arm.
- The log: Phase H's reading (no allocation failure, no `Drafts may degrade`,
  scrubbed of times); the slots' counts against the log; the warm-up as N
  requests, one to each slot.
- In flight: an arm that sends the further prompts must reach N requests in
  flight after its warm-up; any other arm, N over its warm-up.
- Thinking: the first prompt as the arm renders it ends with Qwen4's opening,
  `<think>`, with thinking on, and with `<think></think>` with it off (the
  file's template closes the block at once; the fake server renders it so);
  responses carry reasoning text with thinking on and none with it off; each
  row records the arm's thinking state, its level and a slot of the arm's.
- Acceptance: each MTP arm, the `-think0` and the in-flight arms too, accepts
  over its first two prompts at least the floor Phase P's section gives,
  which must be `analysis/n_predictions_output.md`'s. A baseline drafts
  nothing.
- Step counts: each MTP request keeps its task's `draft acceptance` counts at
  every level, and at one in flight Phase N's counts from the statistics line
  too; at N in flight those lines interleave, so only the task's own count is
  per request. A baseline keeps neither.
- Collapse: a collapsing response fails the pilot unless the same prompt
  collapses the same way (`counts_against` of `analysis/p_predictions.py`) in
  another 1-in-flight thinking-on response of the pilot or in Phase N's Qwen4
  responses in any block.
- Memory: the peak at least 512 MiB under the total CUDA reports in every
  server log, which must be 24,123 MiB; each server's resident memory, the
  host's available memory and its time to ready recorded.
- Any crash fails the pilot, and the record says when the kernel log could
  not be read. A row keeps no key outside the pilot's row.
- The queue and the answers: the first two prompts, and the further prompts
  for an MTP arm at two or four in flight.

## 5. The report: `analysis/p_report.py`

`analysis/p_report.py RUN_DIR` writes the whole report to a buffer and prints
it only once it is complete; the same directory gives the same bytes. Exit 1
when a gate fails or the grades are missing, 3 when the report itself
crashed, with nothing on standard output. `--retries N` prints the `ARM BLOCK`
lines `bench/run_d.sh` reads. The tests build arm-runs for the real prompt
list with rates set so that each verdict and gate goes both ways, and read a
square the runner wrote on the fake server to the end (`tests/test_p_report.py`;
PR1 to PR64).

- Arm-runs: an arm-run counts when it ended without a crash, its server passes
  the control's server check (item 4), its warm-up went one request to each
  slot, its client reached N requests in flight, its slots' counts match its
  log, at two and four in flight its log shows no `Drafts may degrade` line,
  and it answered every prompt once. The first that counts, in round
  order, is the block's. A request of it counts under Phase I's rules.
- Retries, D3's rule by whole arm-run: round 1 every arm-run of the square
  that crashed, left no record, or at two or four in flight logged a `Drafts
  may degrade` line (the report counts these per arm), round 2 a baseline's
  whose round-1 arm-run did too. An arm-run not counted for another reason is
  listed, not retried.
- Crashes: one a server instance, classed again from its record by
  `crash_class` (an unreadable kernel log is O and flagged; an HTTP error or
  broken stream from a live server is one of Phase I's other O faults); the
  report notes where the runner's class differs. The crash rule is each MTP
  arm's D and O crashes against its baseline's at the same level and thinking
  state, weighted by the prompt tokens of every request each sent. A crash
  whose kernel log could not be read is left out of a baseline's count, as in
  Phase I, and a failing verdict that rests only on such crashes is flagged,
  as Phase G's report flags it. An
  illegal memory access in a CUDA error line is reported with #33673.
- Collapses: every response of a counted arm-run read by `collapse`; at two
  and four in flight it counts unless `counts_against` finds the same prompt
  collapsing the same way in a 1-in-flight thinking-on response of any block.
- The known negative: the four 1-in-flight arms, a pair judged with five
  blocks, at most 1 % differing, not judged with more than ten prompts of an
  arm short.
- Family T: T1, T2 and T3 by Phase H's estimator at the section's level, five of eight
  blocks a prompt, at most ten prompts lost; a prompt is left out for a short
  or unended response of a T arm or reasoning text with thinking off.
- Family F: per block the log ratio of the window's rate while the server is
  full (`full_load_window`), every request of the arm-run; F3 and F4 divide by
  the whole arm-runs' ratio at one in flight; the mean over blocks with a
  t-interval at the section's level; at least four blocks; not judged with a counted
  collapse in the MTP arm; each also given without the blocks whose arm-runs
  hold a counted collapse.
- Gates: Phase N's, with Phase P's control (`pload_`), Qwen4's two files, and
  the kernel log read before the run. No verdict is given when one fails, and
  none but the known negative's when it does not hold.
- Predictions: the seven lines read from the section, each once, scored as it
  says.
- Described: each arm's requests, slow first tokens by level, each arm-run's
  window share, interpolated tokens, whole rate and requests per slot, each
  request's rate at two and four in flight, thinking off against on without
  speculation, the text at two and four in flight against one, family F
  without collapsing arm-runs, the grades, and clocks and power in decode
  windows.
