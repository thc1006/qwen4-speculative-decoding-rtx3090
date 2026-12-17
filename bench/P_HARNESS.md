# Phase P: what the harness does

PREREGISTRATION.md's Phase P ("What the harness must do", the load pilot and
the rules before them) item by item: where it is implemented and which test
guards it. Tests are in `tests/test_phase_p.py` and `tests/test_p_report.py`;
every guard has a mutation in `tests/mutate.py` (the `PH-` and `PR-` entries)
that its test kills by an assertion.

Phase P is Phase N's harness (its build, its file, its argv, the warm-up, the
stream records, the crash gate, the offset zeroing and its restore) with
Phase N's Qwen4 arms alone, a thinking state per arm and two levels of
requests in flight. The plan is `analysis/p_predictions.py`'s, read through
`bench/p_plan.py`: the arms, the seed, the square, the cap, the context, the
hang, the pilot's prompts, the collapse detector and the crash classes.
Nothing in the tests runs a GPU binary or starts a real server.

Status: being built in stages on branch `phase-p-harness`. A section below
marked "planned" is not implemented yet.

## 1. The plan: `bench/p_plan.py` (planned)

- `constants`: the plan's values, printed `NAME=value`, for the driver.
- `blocks`: the square `bench/retest_runner.py` builds for the arms and seed,
  required to be `analysis/p_predictions_output.md`'s blocks.
- `pilot`: the load pilot's prompts. The first two of the file for every arm,
  and for each MTP arm at two and four in flight 20 further prompts, "those
  with the longest responses in Phase N": the harness reads this as the 20
  prompts other than the first two with the largest mean `predicted_n` over
  Phase N's two Qwen4 arms and six blocks, ties broken by the file's order.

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
  line must show `kv_unified = 'false'`. `Drafts may degrade` names no task,
  so it is counted per server instance, not per request
  (`TheLogsTasks`, `TheLogAgainstTheRecord`; PH17 to PH19, PH30).
- The arm-run's records: `aggregate` (tokens over the time from the first
  request sent to the last response) and `full_load_window`, computed by
  `analysis/d_report.py`'s own function, family F's measure; the clients' peak
  requests in flight, which the validator holds to N (PH32, PH37).
- A crash at any level (`p_crash`): one event for the server instance. Each
  request in flight is tied to its task by its slot and read for its `n - 4`
  checkpoint line. The class is `p_crash_class`, tested equal to
  `analysis/p_predictions.py`'s `crash_class` over every combination: O for an
  Xid other than a lone 109, any CUDA error line, or no Xid; else P if a
  request in flight lacks its `n - 4` line, D if every one has it. Every CUDA
  error line is kept (the first 20), so the report can name #33673's illegal
  memory access. The exposure is the prompt tokens of every request the log
  shows after the warm-ups. An HTTP error or a broken stream from a live
  server is one of Phase I's class O faults and ends the arm-run the same way
  (no Xid, so O). The other workers are stopped first and send nothing more;
  the requests already in flight end. The arm-run is left to be run again
  whole (`TheCrashes`; PH20 to PH25, PH43, PH44).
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
  rendering can be checked for an empty think block (`ThePilot`; PH16, PH38,
  PH40 to PH42).

Readings the registration leaves open, taken here:

- A request sent at the moment of a crash may not yet be in the server log.
  It lacks its `n - 4` line, so under the registered rule it makes the crash
  P. Its record has no task (`task` null).
- A kernel log that cannot be read gives no Xid, so the crash is O.
- `crash_class` with no measured request in flight (a crash during startup or
  the warm-up, with a lone Xid 109 and no CUDA line) gives D, since `all` of
  an empty list is true. The runner applies the function as registered and
  records the phase (`startup`, `warmup`, `request`) beside the class.
- The pilot's check that the client reached N requests in flight reads the
  warm-up's count: a baseline at four in flight sends only two measured
  prompts in the pilot.

## 3. The driver: `bench/run_d.sh` `D_RUN=p1` and `D_PILOT=load-p1` (planned)

## 4. The pilot's control: `bench/p_control.py` (planned)

## 5. The report: `analysis/p_report.py` (planned)
