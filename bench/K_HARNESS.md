# Phase K: what the harness does

PREREGISTRATION.md's Phase K ("What the harness must do", and the rules before
it) item by item: where it is implemented and which test guards it. Tests are
in `tests/test_phase_k.py`; every guard has a mutation in `tests/mutate.py`
(the `KH-1` to `KH-123` entries) that its test kills by an assertion.

Phase K is Phase M's harness on the #33778 build and the new file alone, at
five board power limits. What it reuses unchanged: the builds' record and its
checks (the driver's `HZ` block), the h100 prompts, the offset zeroing and its
restore, the resume by request, the crash classes, the hang, the driver-pid
check, the retry rounds by request, and `analysis/m_report.py`'s and
`analysis/h_report.py`'s server and row checks. The plan is
`analysis/k2_predictions.py`'s, imported and never typed: the arms, the limits,
the schedule (its seed, its draws and its rule), the request count, the
tolerance, the floor's 30 s, the P8 wait, the 0.5 s poll, 15 s wait and three
tries of a change, the sampler's 1 s record, the pilot's two prompts, the
settling's two restarts, field 186's 0.1 s, the 0.25 s and 2 s gaps, and the settling's 1 C,
120 s and 300 s. The tests read the schedule from it too, so a redraw changes
no test.

Nothing in the tests touches the card. `tests/fake_k_card.py` is the card
(bench/k_nvml.py's interface over files in a state directory) and the fake
`sudo` and `nvidia-smi` of `tests/test_phase_k.py` read and write the same
files: an enforced limit that lags a change by some reads or never follows it,
and each of the three readings that can read 5 W off alone.

## 1. `bench/run_d.sh`: `D_RUN=k1` and `D_PILOT=load-k1`

- The modes beside m1 and j1; every refusal message names k1 and load-k1 (the
  message tests of Phases H, I, J and M now name them).
- The hang, the prompt file's sha256, the record's sha256 and the new file's
  path, sha256 and size are read from Phase K's section alone by Phase H's
  rules (`PH=K`), each exactly once; the second file's path, sha256 and size
  likewise, and it must be the new file's own second split. The runner gets
  `MODEL_TARGET` and `BENCH_ALT_MODEL` both the new file.
- The addenda guard, narrowed: a number of seconds ("s", "second",
  "seconds") in a sentence of an addendum that also holds "request", "hang",
  "unanswered", "time out", "timed out", "timeout", "give up" or "wait", each
  word at a word's start (so "change" is not "hang"), is refused unless given
  as a backticked `BENCH_REQUEST_LIMITS=all:S` line
  (`test_the_addenda_guard_is_narrowed_to_a_requests_limit_and_the_hang`;
  KH-77 to KH-79).
- The plan through `bench/k_plan.py` (item 8); k1's seed, arms and blocks
  typed in the driver, as every run's are, must be the plan's (KH-85).
- `bench/d_argv_check.py --k1`: m1's check on the new file alone, the arms
  exactly RUNS["k1"]'s, and each argv also Phase H's at its depth, depth 3
  Phase H's depth-2 argv with `--spec-draft-n-max` 3 (`TheArgvCheck`; KH-64,
  KH-65). `analysis/d_report.py` has `RUNS["k1"]` (seed 20261224, the four
  arms, 20 blocks) and leaves k1 to `analysis/k_report.py`.
- k1 needs a passing control of the load pilot (`bench/k_control.py
  --require`), of this commit or of an ancestor differing in
  PREREGISTRATION.md alone.
- The run (`k_run`): floor 1; the warm-up arm-run, no speculation at 420 W,
  `BENCH_BLOCK=0`; each block one runner invocation (`b01` to `b20`), its arms
  in the block's order (`BENCH_ORDER=cyclic`, one repeat), `BENCH_BLOCK` its
  number, `BENCH_K_LIMIT` its limit, set before it when it differs from the
  last; floor 2; two retry rounds by request from `analysis/k_report.py
  --retries`, each at its block's limit, set, checked and settled after a
  change; 420 W set at the end; the clock check at 420 W. The test runs all 20
  blocks and two retries
  (`test_k1_runs_every_block_at_its_limit_settles_after_each_change_and_ends_at_420_w`;
  KH-67, KH-68, KH-82 to KH-84).
- The load pilot (`k_pilot`): at each limit in descending order, with no
  server alive, the limit set and waited for, the clocks checked, the four
  arms once each with the run's argv and the first two prompts
  (`BENCH_LOAD_PILOT=on`), the sampler and the marks as in the run, no
  settling; 420 W at the end (`test_the_pilot_at_each_limit_descending_keeps_no_trace`;
  KH-80, KH-81).

## 2. The model files

The new file and its second file in the new file's directory are hashed whole
(`bench/m_models.py --file ... --file ...`) against the sha256 and size Phase
K's section gives, after the load and quiet-host checks. The old first file
and its directory's first split are not read: the driver's check of the old
splits is skipped for k1 and load-k1, and the pilot test runs with the old
first file and its check file removed (KH-86).

## 3. The limit: `bench/k_power.py` and `bench/k_nvml.py`

- One command string for the preflight, every set and every restore, the
  driver's and the sampler's alike: `sudo -n -k nvidia-smi -i 0 -pl W`
  (`k_power.SET`, imported from the probe's `SET_CMD`; KH-13).
- `set_and_wait`: the set, then `power.limit` and `enforced.power.limit`
  (`nvidia-smi -i 0 --query-gpu=power.limit,enforced.power.limit`) and NVML's
  enforced limit (`nvmlDeviceGetEnforcedPowerLimit`) read every 0.5 s until all
  three read W, up to 15 s a try, three tries; a reading NVML cannot give is
  not a reading of W. Each try a line in the run's `power.txt`, with the
  readings and the time they took to agree; the time of the change
  (CLOCK_MONOTONIC as the agreeing try's set began) printed for the settling
  (`ThePower`; KH-5 to KH-9).
- The driver's `k_set` passes `--driver $$`: before each try's set command
  `k_power.py` checks that its driver lives, and once it is gone runs no more
  sets (exit 4), so a set left running by a driver killed mid-change cannot
  follow the sampler's restore (`TheOrphanedSet`; KH-89, KH-90). `k_set` also
  checks the samplers before a change (`TheSetChecksTheSamplers`; KH-111): the
  run's other checks reach that line first, so the test runs `k_set` alone.
- `k_power.py set W --run DIR` refuses (exit 2, nothing set) while a
  llama-server whose environment holds `BENCH_OUT` under DIR is alive; with
  `--restore` (the EXIT trap, which has stopped them) such a server may exist
  only stopped (state T) or stuck in an uninterruptible call (D), which SIGSTOP
  reaches only when the call returns: the restore reads the servers again every
  second for up to 30 s while any is in another state, and sets the limit with
  servers still in D, recording them; a server in another state after 30 s
  refuses it, and the EXIT trap runs the restore again once it has ended the
  servers (`test_the_set_is_refused_while_a_server_of_the_run_lives`,
  `test_this_runs_servers_are_found_by_their_environment`,
  `TheRestoreWithAStuckServer`; KH-10 to KH-12, KH-112 to KH-115).
  The driver's `k_set` refuses the same before calling it (KH-66).
- `k_power.py read W` (the runner's reads), `wait-p8` (the floors) and
  `preflight`: the three readings at 420 W and NVML's range holding 220 to
  420 W, and only then the set's own command at 420 W, which changes nothing
  and passes only where sudo runs it without a password whatever it has
  cached (-k); `sudo -l` is not used (KH-14, KH-15).
- `bench/k_nvml.py`: the probe's `Nvml` with errors as `NvmlError` (an
  exception, never an exit) and field 186 read only after its valueType is
  checked; the set limit, the graphics, SM and memory clocks and the fan
  (`TheField`; KH-16, KH-17).

## 4. Every check reads the enforced limit: `bench/gpu_state.sh --limit W`

After `--expect` or `--expect-zeroed GMAX,MMAX`, `--limit W` sets the limit
expected (420 W without it) and reads `enforced.power.limit` beside
`power.limit`, printing `enforced_power_limit_w` and naming either when it
differs. Without `--limit` nothing is read or expected that earlier phases'
checks did not read or expect; trailing words are refused (`TheGpuState`, at
every limit and with the enforced limit lagging; KH-1 to KH-4). In Phase K
every check of the card is `--expect-zeroed GMAX,MMAX --limit W` at the block's
limit (`k_state`): before every block with no server alive, as the runner's
crash gate (the runner accepts this six-word gate only under `BENCH_K_LIMIT`
and only with that limit; KH-39 to KH-41, KH-44), and at the end at 420 W.

## 5. The EXIT trap

In this order: INT, TERM, HUP and PIPE ignored; the runner's session and this
run's servers stopped where they are (SIGSTOP); the offsets set back and read
back alone, three tries (no `--expect` there for Phase K: the card may still
be capped, KH-73); 420 W set and waited for with `--restore`, whether or not
the offsets came back (`k_restore`); then `bench/gpu_state.sh --expect --limit
420` once. `POWER_NOT_RESTORED` when the limit did not read back or `--expect`
names `power_limit_w` or `enforced_power_limit_w`; `OFFSETS_NOT_RESTORED`
(appended to one the offsets' restore wrote) when it names anything else, names
nothing or does not finish (exit 124, or 137 after `timeout -k`); each holds the
command to run by hand (`test_an_expect_after_the_restore_that_hangs_names_nothing_or_names_another_item`;
KH-93 to KH-96). `POWER_NOT_RESTORED` ("the restore of 420 W began and did
not finish") is written first, at the trap's start, before the offsets'
restore, and removed only once the limit read back, so a trap held up anywhere
or killed leaves it (`TheTrapKilledInTheOffsetsRestore`, the driver killed
while the offsets' restore hangs; `TheTrapKilledMidRestore`, while the limit's
set hangs; KH-109). The offsets' set and read are bounded with `timeout -k`
too. When a run's directory holds both that marker and `SAMPLER_RESTORED` (the
driver was killed during its trap and the sampler restored the card), the
sampler's file and `power.txt`, which record the readings after its restore,
decide whether the card ended at 420 W; the marker says only that the trap's
own restore did not finish. Then the
runner, its servers, the 1 s and 5 s samplers and the energy sampler last; the
kernel log; the locks; then, if either file was written, `RUN_COMPLETE`
removed and exit 3. Tests: a normal end, a refusal, INT, TERM, HUP, PIPE, a
failed crash gate in block 2 and in the first capped block after a 420 W block,
a hang, a runner with no end marker, each ending at 420 W in all three readings
after the offsets (`test_every_way_out_restores_420_w_after_the_offsets`); a
restore that does not read back (`POWER_NOT_RESTORED`, exit 3); the limit
restored after a failed offsets restore; a limit that never follows a change
(the run stopped before its block) (KH-69 to KH-72).

## 6. The sampler: `bench/k_sampler.py`

Started once the run's directory exists, on vCPU 11 at normal priority, in a
session of its own; line by line into `sampler/`: `field186.csv` (every 0.1 s
on a monotonic schedule, missed slots skipped; CLOCK_MONOTONIC before and after
each call; NVML's own timestamp; `changed` where the value differs from the
read before; the mark a read was taken beside), `state.csv` (once a second:
the set and enforced limits, the graphics, SM and memory clocks, the
temperature, the fan, the P-state, the clock event reasons and the memory in
use; a reading NVML refuses left empty and named in `errors.txt`),
`marks.csv`, `errors.txt` and `sampler.json`. The counter is read only at a
mark: field 186, then the counter, with CLOCK_MONOTONIC around the counter's
read; then the mark is confirmed (`TheSampler`; KH-20 to KH-22). It checks its
driver once a second as the runner does; finding it gone it first ends every
`k_power.py set` of this run's directory that is not a restore (found in
/proc by argv position: argv[1] `k_power.py`, argv[2] `set`, the value after
`--run` this directory) and what each started, and waits for them; continues
and terminates this run's runner and servers (any process whose environment
holds `BENCH_OUT` under the run's directory), so none stays stopped holding the
card's memory (continued first: a process the trap stopped acts on no
signal until then; `TheTrapKilledMidRestore`, KH-110); then sets 420 W and waits for all three readings
(`k_power.set_and_wait`, whatever NVML does), reads them once more a little
later and sets 420 W again if they changed (`TheOrphanedSet`; KH-87, KH-88,
KH-91, KH-92);
writes `SAMPLER_RESTORED` or `POWER_NOT_RESTORED` with the command for the
clock offsets by hand (it never sets them) and exits; SIGTERM only exits
(KH-23 to KH-26; the SIGKILL of a real driver process end to end, and of the
driver itself in `test_a_driver_killed_outright_leaves_the_sampler_to_set_420_w`).

## 7. The marks and the window: `bench/k_marks.py`, the runner, `analysis/k_report.py`

- A mark is `marks/LABEL.req` written whole and a byte on the sampler's FIFO;
  the confirmation `marks/LABEL.done`. A label is used once; no reader on the
  FIFO fails at once; a confirmation is waited for 5 s (`TheMarks`; KH-18,
  KH-19).
- The runner under `BENCH_K_LIMIT` (with `BENCH_K_SAMPLER`, `BENCH_K_RUN`, a
  driver pid, the new file alone, h100, resume, one at a time; `k_problems`):
  the first mark after the warm-up (and the settling) and before the first
  request, the second after the last response and before the server is told
  to stop; each request's send and receipt on CLOCK_MONOTONIC; the limit read
  through `bench/k_power.py read` before each server starts and after it
  stops; all of it in `OUT/k/<arm>__rep<r>.json`, the arm-run's record left as
  every run writes it (`TheRunnersWindows`, `TheRunnersRefusals`; KH-27 to
  KH-29, KH-42, KH-43). A mark not confirmed keeps the rates and gives no
  energy.
- `analysis/k_report.py`'s `window`: energy only when both marks were read once
  and confirmed, the first read ended before the first send, the second began
  after the last receipt and before the stop, no other mark's read between,
  the counter rose, no crash and every request answered at its first attempt
  on the server of the first mark, field 186 with no gap above 0.25 s, the 1 s
  record over the whole arm-run with no gap above 2 s and every enforced limit
  the block's, and every runner's reading of the limit the block's; after a
  crash the second read is held to the last server's stop, and an arm-run that
  crashed with no server at its end is not named for its stop (its crash
  already leaves it without energy; `TheCrashInThePilot`; KH-98, KH-99). Each
  window also holds the heat: the 1 s rows with the software power cap (0x4),
  software and hardware thermal slowdown (0x20, 0x40) and the hardware power
  brake (0x80), the temperature, the fan, the P-states and the clocks; and the
  count of field 186's changes (`TheWindows`; KH-45 to KH-57).

## 8. The settling, in the runner

After a change (`BENCH_K_SETTLE_FROM`, the change's time, and
`BENCH_K_SETTLE`, `C,SPAN,CAP,GAP,RESTARTS` from the plan, RESTARTS its
`SETTLE_RESTARTS`), the invocation's first
arm-run's server, started and warmed up, is sent Phase H's prompts in the
file's order, one at a time, kept apart from the arm-run's, until the highest
less the lowest of the 1 s temperatures over the last 120 s is at most 1 C,
those 120 s all after this settling's first request and covered with no gap
above 2 s, or 300 s after that request; the rule is checked between requests,
so the first mark follows the request in flight. A crash while it settles
(the server's start, its warm-up or a settling request) is recorded with its
limit, arm and class, outside the arm-run's crashes; the block's crash gate
runs; the server starts again, warms up and settles from the beginning, its
span and cap counted from the new attempt's first request, at most RESTARTS
(two) times: the next crash stops the run as a load failure
(`LOAD_STOPPED.json`, exit 5). A hang stops the run (`HANG.json`, tag `__settling__`). Tests: at its
rule, at its cap, through a dip and recovery across the server's start, after
a crash, a server that does not start, a prompt that crashes every time, a
failed gate, a hang (`TheSettling`, `TheSettlingsRule`; KH-30 to KH-38).

- The arm-run itself (`armrun_problems`, used by `window` and by `load`): its
  span runs from its first server's start to its last server's stop; the
  runner read the limit before that start and after that stop, every reading
  the block's in all three readings; the 1 s record over the span alone (a
  change of the limit just after it takes nothing from it) has no gap above
  2 s and gives the block's limit as enforced in every row. An arm-run that
  fails these counts for nothing: `load` marks each of its attempts not
  counted, so the retry rounds send them again (`TheArmRunsCount`; KH-97,
  KH-100 to KH-104).
- A reading of the limit other than the block's, before a server starts or
  after one stops, stops the run at once (`LIMIT_CHANGED.json`, exit 3), not at
  the next block's check (`TheRunnerStopsOnAWrongLimit`; KH-105). A reading
  that could not be made (`k_power.py read` exit 3: nvidia-smi or NVML gave no
  value; a timeout) is made again a second later, three times in all
  (`K_READ_TRIES` in the runner, the harness's own number); made on a later
  try, the run goes on and the arm-run does not count; never made, the run
  stops (`TheUnmadeReads`, `test_a_read_that_could_not_be_made_exits_3`;
  KH-116 to KH-118). The runner's read after each stop is guarded by KH-121,
  after a crashed server's stop by KH-122 and after the settling's crashed
  server's stop by KH-123.
- `windows()` holds each record to its block's limit from the schedule, never
  the record's own, and to the directory it lies in (`TheWindowsByTheSchedule`;
  KH-119, KH-120).

## 9. The stall watch, the floors, the pilot's control

- While a runner runs, the driver reads the last line of `sampler/state.csv`
  once a second and stops the run when it has not changed for 2 s or the
  sampler is gone (`test_a_stalled_or_gone_sampler_stops_the_run`; KH-74,
  KH-75).
- The floors: no server alive, P8 waited for (60 s at most) and whether it
  was reached recorded in `floor_marks.txt` (KH-107), then two marks 30 s apart
  (`floor1__start`, `floor1__end`), before the warm-up and after the last
  block. The energy sampler is stopped last in the EXIT trap, after the
  restore, so its record ends at 420 W (KH-108). A retry after a change
  settles as a block does (KH-106).
- `bench/k_control.py --mechanism`, in the pilot's EXIT trap after the
  restore: every change agreed in all three readings, the limits set in
  descending order, the restore read back, `--expect --limit 420` passed after
  it, every arm-run's window by `window` (a crash, which ends a window, is
  recorded and is no failure of the mechanism), the counter read twice an
  arm-run; kept as counts and outcomes, its reasons with their numbers
  removed; then the sampler's directory, the runner's window records and
  `power.txt` are removed. `bench/k_control.py PILOT` is Phase M's control
  for the four arms at each limit, Phase K's gate and restore, no trace kept,
  and the mechanism passing (`ThePilotsMechanism`; KH-58 to KH-61).

## 10. The plan: `bench/k_plan.py`

`blocks`: the schedule `analysis/k2_predictions.py` draws, checked by its
`check_schedule`, row for row the table of blocks in
`analysis/k2_predictions_output.md`, and analysis/d_report.py's RUNS["k1"]
the same arms, seed and number of blocks; `constants`; `limit B` (`ThePlan`;
KH-62, KH-63).

## The harness's own numbers, and what the run costs beyond the registration

- The settling's rule is checked between requests, so that the request in
  flight always returns first: a settling stopped by its cap ends up to one
  request's length past 300 s after its first request.
- Numbers the registration does not give, the harness's own: a mark is waited
  for 5 s (`bench/k_marks.py`, MARK_WAIT_S); a reading of the limit that could
  not be made (exit 3) is made again a second later, three times in all (the
  runner's K_READ_TRIES); the restore rereads the run's servers every second
  for up to 30 s while any is neither stopped nor in an uninterruptible call,
  and sets the limit after that whatever they are in (`bench/k_power.py`,
  RESTORE_WAIT_S).
- The runner hashes the model file whole at the start of each invocation
  (`target_files`, and the alternative file's when it is another) and again
  at its end (`hash_target_files`), as every phase's runner does: under
  Phase K that is the new file's two splits, 32 GB, at both ends of each of
  the 20 blocks and of each retry. The card is idle with no server alive
  while the file is read, so it cools before each block's first arm-run.
  After a change of the limit the settling follows and takes the card back
  to its working temperature; a block entered with no change of the limit
  starts after that idle time with no settling.

## The report: `analysis/k_report.py`

`python3 analysis/k_report.py results/k1_<stamp>` prints the report, the same
bytes from the same directory, exit 0 with verdicts and 1 without; a reading
that fails exits 3 with nothing on stdout, so that it cannot read as a run
without verdicts. Every level, count and threshold is
`analysis/k2_predictions.py`'s (the crash rule's 0.05 as its `CRASH_P`, equal
to Phase G's); the agreement's 0.4 % is its `tolerance` of the probe's
windows.

What the report reads beyond the section's words, each a reading of the
registration:

- A window has an energy figure only when every request of its block's
  arm-run counted at its first attempt, not only was answered there: a request
  answered but not counted (a degraded draft, a server not the registered one)
  is sent again in a retry, and its window then no longer covers the arm-run's
  counted requests alone.
- Only the blocks' windows (`bNN`) are read: the warm-up's is not a block's,
  and a retry's covers a few requests, whose energy would otherwise stand for
  the block's arm-run over its 100 requests' tokens.
- A block whose directory is missing is a gate; an arm-run whose window record
  is missing is listed among the windows without an energy figure.
- The manifest's schedule is compared with the block's registered order (the
  arms' mapping compares equal in any order).
- A floor is taken only when `floor_marks.txt` records the card at P8 for it
  and both its marks confirmed, each mark was read once without error, field
  186 has no gap over 0.25 s between them, and every 1 s row between them
  gives P-state 8; otherwise it is described with its reasons and not taken.
- Every window whose counter rose and whose field-186 integral exists gives its
  two readings, an energy figure or not: the readings table, the list of
  windows outside the tolerance (each with its counter, integral and ratio),
  prediction 3 and the outcome of a limit failing in more than one pass read
  them.
- Every energy figure stands beside itself less the floor times its span: the
  windows' counter and integral, and each request's decode window from field
  186, as read and with its ends moved one update of field 186 earlier and
  later. A request's window with a gap over 0.25 s in field 186 gives no
  figure.
- The board in decode windows (power, clocks, temperature, fan and clock event
  reasons) is read over each counted request's window, the `predicted_ms`
  before its response came, by arm and limit, beside the same over the
  windows mark to mark.
- The two ends of the known negative on energy: each reading's ratio of the
  last block's window to the first's, and the requests' decode-window energy
  per token, last over first per prompt, with a 90 % interval over prompts
  (one window at each end gives no interval of its own).
- The trade-off's "rate not shown more than 2 % lower" is the lower bound of
  question 3's two-sided 99.69 % interval above 0.98.
- The sensitivity without each block's first arm-run is described from two
  passes, not the families' three, with estimates and intervals and no
  verdicts: in the registered schedule each arm is first in one block at each
  limit, so every pair of question 1 keeps two passes of four. With two passes
  an energy interval has one degree of freedom and says nothing; the estimates
  are what it describes.
- Prediction 2 with no (prompt, pass) pair in which both requests counted is
  not scored; question 2 not decided gives the registered reason (more than
  ten prompts left out, or more than ten left out or short of three passes
  together, with both counts).
- A window's and a floor's field-186 gap is read from the last read before
  the first mark to the first after the second, and each counter read must
  have a field-186 read just before it, within 0.1 s, as the sampler takes it.

Tests in `tests/test_k_report.py` build synthetic run directories (`KRun`: the
20 blocks' records and window records, the sampler's three records, the floors
at P8, the warm-up's window and the driver's files) whose answers are known,
and check:

- a clean run: every family judged, each question's verdicts, question 2's and
  question 3's choices, the outcomes, the two ends' energy, the sensitivity's
  left-out arm-runs, and the committed report of that run,
  `tests/fixtures/k_report_synthetic.md`, byte for byte;
- the readings: windows outside the tolerance leave a comparison with too few
  passes, and its rates still count, and the outcome of a limit failing in
  more than one pass is stated; within it they count; readings that give
  different verdicts, or different choices, give none;
- one request not counted at its first attempt takes its window's figure and
  leaves the other 99 requests' rates; the warm-up's window and a retry's are
  not read;
- the floors, each condition shown failing; the requests' windows read as
  `nvml_energy_reads` reads them, a gap leaving a request out, the floor
  subtracted, and the decode windows' power;
- the known negative failing for one arm, upward and downward, and failing on
  its interval with its estimate inside: question 3 gives no verdicts and
  questions 1 and 2 stand;
- the crash rule: one depth's D crashes at one limit fail it there alone, and
  its comparisons and question 2 at that limit are not judged; a failure that
  rests on unreadable kernel logs is said to; no speculation's crashes offset
  a depth's, and the weight is prompt tokens, not requests;
- Phase A's rule from both sides: question 2 on the rate with a depth near on
  its bound though not on its estimate, and far at one-sided 97.5 % though
  near at a looser level; question 2 on the energy taking the smallest near
  depth; question 3's limit of least energy taking the higher near limit, and
  a limit far on its one-sided 98.75 % bound though near at a looser level;
  question 2 on the energy and the limit of least energy at a limit other
  than 220 W;
- a trade-off needs the rate's lower bound above 0.98, not its estimate;
- eleven prompts left out by the 32-token rule: no rate comparison judged,
  question 2 undecided for that reason, the known negative not judged and
  prediction 1 not scored; ten: all as usual;
- a hole in field 186 around a window's or a floor's mark, and a counter read
  with no field-186 sample beside it, leave no figure;
- the requests' windows moved 0.5 s either way read the synthetic power's
  slope;
- the two controls, the text and the capped power, each shown both ways;
- every gate, each shown with the unchanged run passing: each env.txt line
  the gates read, the control's commit check, a run under a pilot directory,
  RUN_COMPLETE, STOPPED.txt, OFFSETS_NOT_RESTORED, POWER_NOT_RESTORED, the
  end's clock-state check, each block's HANG.json, DRIVER_GONE.json,
  LOAD_STOPPED.json and LIMIT_CHANGED.json, and a missing block directory; the
  model and clone lines count as material for prediction 1; a run without
  verdicts scores prediction 1 alone; a failed reading exits 3;
- the registered predictions read as data from the section, and each scored
  hit, missed and not scored.

Each of the report's guards has a mutation in `tests/mutate.py` (the `KR-`
entries), each killed by its test's assertion.
