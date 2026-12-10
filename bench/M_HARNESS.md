# Phase M: what the harness does

PREREGISTRATION.md's Phase M ("What the harness must do", and every rule,
family, guard and decision before it) item by item: where it is implemented
and which test guards it. Tests are in `tests/test_phase_m.py` unless named
otherwise (`tests/test_m_build.py` for the build script); every guard has a
mutation in `tests/mutate.py` (the `M1` to `M15` entries) that its test kills
by an assertion.

Phase M is Phase H's harness on the #33778 build alone, with a second model
file. What it reuses unchanged: the builds' record and its checks
(`bench/h_builds.py`, the driver's `HZ` block), the h100 prompts, the offset
zeroing and restore, the resume by request, the crash classes, the hang, the
driver-pid check, the retry rounds by request, and `analysis/h_report.py`'s
server and row checks. The planning definitions are
`analysis/m_predictions.py`'s, imported by the report, not restated: the arm
names, the levels, `remainder()` (the guard's r) and `span()`.

## 1. The new file (`bench/fetch_mtp1207.py`)

Builds `models/UD-IQ4_XS-mtp1207/...-00001-of-00002.gguf` from the old first
split as `analysis/diag/mtp_verify.py` did, fetching only the MTP layer's bytes
at 9bf175881f7277a5721b020e78d42b0983b07cb1. Every value (revision, paths,
sizes, sha256s, the byte range, the 30 tensors, the header's length) is read
once from Phase M's section. Refused: an old split or the second split of
another size or sha256; a header that differs from the new revision's; a
non-`blk.40.` tensor starting inside the range; a range, tensor count or header
length other than the registered; a short or non-206 fetch; a built file of
another sha256 (the temporary file is removed); another file at the link path.
The second split is hard-linked, and a check file is written beside each, as
`fetch_quant.sh` writes them. Tests: `tests/test_m_build.py`, every class;
the real section gives the registered values (`TheRegistration`).

## 2. `bench/run_d.sh`: `D_RUN=m1` and `D_PILOT=load-m1`

- The modes beside h1 and i1; the refusal messages name m1 and load-m1
  (`TheDriverRunsM1.test_the_mode_names_and_the_registered_square`, and the
  two message tests of Phases H and I, which now name them).
- The ten arms, seed 20261220, ten blocks, Williams order, the load pilot's
  ten arms cyclic with `BENCH_LOAD_PILOT=on`
  (`TheDriverZeroesTheOffsetsForM1.test_m1_is_zeroed_...`,
  `test_the_load_pilot_is_zeroed_and_checks_both_files`).
- Phase M's section alone (`PH=M`): the hang's limit (backticked line, else
  the registered sentence once), the prompt file's sha256 once, the record's
  sha256 once, and the new file's path, sha256 and size once
  (`TheDriverRunsM1.test_the_new_file_the_prompt_file_and_the_record_are_read_once_from_phase_ms_section`).
- Both files against their sha256 before a pilot or run (`bench/m_models.py`,
  item 3), after the new file's check file is matched with the registered
  sha256 (`TheDriverRunsM1.test_both_files_are_checked_before_anything`; the
  arguments passed are pinned in `test_m1_is_zeroed_...`).
- The runner gets `BENCH_ALT_MODEL` (the registered path under the checkout)
  and `BENCH_MODEL_SUFFIX=-mtp1207`; `bench/d_argv_check.py --m1` before
  anything starts; stock clocks as Phase H (G's zeroing cases are inherited by
  `TheDriverZeroesTheOffsetsForM1`).
- m1 needs a passing `bench/m_control.py --require PILOT_DIR --commit SHA`
  from the newest `results/pilot/mload_*` or `M_PILOT`
  (`TheDriverRunsM1.test_m1_needs_a_passing_control_of_this_clean_commit`).
- Retries by request from `analysis/m_report.py --retries N`, each line
  checked as h1's (`test_a_retry_line_that_is_not_arm_block_tags_of_m1_stops_the_run`).
- env.txt records the new file's line and the model check's lines, which the
  report and the control read.

## 3. Model provenance (`bench/m_models.py`, the runner)

- The registration says both files are checked against their sha256 before a
  pilot or run and allows no record of an earlier check, so nothing is cached:
  every file is hashed whole each time. A record by size, time and inode would
  not see a file rewritten in place with its size and times kept
  (`TheModelCheck.test_a_file_rewritten_with_its_size_and_times_kept_is_found`).
  The old splits are checked against "Host and build", the new first split
  against Phase M's section, and the new directory's second split must be a
  hard link to the old one (one device and inode); it is passed as a file of
  its own with the old second split's sha256 and size and hashed once by its
  inode, so env.txt records `checked: 4 files, 3 distinct`, the line the
  report and the control require (`test_one_file_named_twice_is_hashed_once`,
  `test_a_second_split_that_is_a_copy_is_refused`,
  `test_the_registered_files_pass_and_the_record_line`). The three distinct
  files are hashed in parallel threads, after the load average and the quiet
  host are checked and before the preflight's tests: the threads' reads put
  them in the load, and the check of a load below 1.0 would otherwise usually
  refuse a pilot or a run (`TheDriverRunsM1.test_the_hash_runs_after_the_load_and_quiet_host_checks`).
  The bench host has 31 GB of memory, so most of the 52.5 GB (20.5, 20.5 and
  11.5 GB) is read from disk: at about 1.3 GB/s, the rate read from Phase H's
  host.log, the driver's hash takes 20 to 40 s. The runner hashes the files
  again at the start and at the end of each invocation (the old file's splits
  and the new first split, the second split once by its inode), about 80 s an
  invocation. Each file's time is printed and kept in env.txt.
- The runner (`BENCH_ALT_MODEL`, `BENCH_MODEL_SUFFIX`, Phase M's alone: h100,
  not streamed, 512 tokens, no logprobs, `cache_prompt` false, every arm on
  the #33778 build, the second file a split whose files exist and is not
  `MODEL_TARGET`) resolves the suffix outermost
  (`<base>[HARDCAP][-c<N>][PIN][BIN][NOSTREAM][MODEL]`); `arm_target` gives
  each arm's `-m` (`TheNames`). The manifest records `model_suffix`,
  `alt_target`, `alt_target_files` (the second split's hash taken from the
  first file's, one inode) and `arm_target`; the end-of-run check hashes the
  second file's splits again (`TheResume`). Every record names its arm's file:
  the server's argv, its log's `model_path` and, in an MTP arm, the file its
  draft context is created against (`mtp_draft_model`, recorded only under
  `BENCH_MODEL_SUFFIX`).
- A request whose server log does not name its arm's file is refused: the
  runner's identity check (`TheIdentity`, both ways, every arm) and the
  report's server check (`TheServers`, every arm, a middle block).

## 4. Per-request acceptance by position

Read by `analysis/m_report.py` (`log_parts`, `part_shares`,
`request_acceptance`) from each request's own `acc per pos` line, the one
naming its task in its part of the log, from its `new prompt` line to the next,
never from the statistics line's lifetime `#acc rate/pos`. Within a server
instance the rows pair with the parts after the warm-up's, in order, as the
runner pairs them; a part counts only when its task.n_tokens is the row's
`log_n_tokens`, it holds one line of its task with one share a position, and
its `draft acceptance` counts are the response's. Tests: the committed smoke
logs (`results/pilot/msmoke_20261210`) give the registration's shares at depths
2 and 3 and the rows' draft counts; synthetic parts with each fault at the
first, a middle and the last request; pairing after a crash; the fake server's
lines end to end (`TheAcceptanceLines`, `TheResume`).

## 5. `bench/m_control.py`

Phase H's control on the ten arms (each server's commit and libraries, the MTP
parameters, a baseline that drafted nothing, the memory margin, stock clocks,
nothing timed kept) and Phase M's: the manifest of the registered pilot with
`model_suffix` and `arm_target`, both files' splits of their registered sha256,
env.txt's model lines, each server's log naming its arm's file (answered or
not) and each MTP server's draft context against it, a baseline creating none.
Recorded, not checked: whether the two baselines' texts and the two heads'
texts at depths 1 to 3 are the same (`text_sha256`, kept in Phase M's pilot
rows only). Tests: `ThePilotControl`.

## 6. `analysis/m_report.py`

- Families, levels and corrections from `m_predictions.py`: the known negative
  at 90 % blocks only; the positive control at 99 % with eligibility above
  1.01; the head at 98.33 %; the choice one-sided at 95 % Bonferroni over the
  other judged depths; the post's claim at 98.33 %; the switch at 95 %
  (`TheFamilies`, `TheChoice`).
- The head: the difference in differences, all four requests counted in a
  block; an offset of one file cancels (`TheFamilies`). The guard: k is the
  known negative's estimate; each arm's step cost is its mean tokens a step
  over its counted requests of kept prompts over its point estimate against its
  own file's baseline, a baseline costing 1; r is `m_predictions.remainder`,
  the larger of the old file's term (old arm's c, k) and the new file's (new
  arm's c, 1/k), with c of 1 or less keeping none. The head's verdict takes r
  on the remainder's side, below 1 for faster and above 1 for slower; the
  switch and the head's block of the depth-1 move take r on the old file's side
  whatever k (`TheGuard`).
- The known negative's text part: every prompt read, a left-out one included;
  judged with four blocks in which both baselines counted; differing only when
  the texts differ in every such block; differences in some blocks only
  described, beside each baseline's agreement with itself
  (`TheKnownNegativesText`). A failed text part, or a known negative not
  judged, withholds the head and the switch and takes no decision; a failed
  rate part alone withholds nothing (`TheFamilies`).
- The choice (Phase A's rule), its decision (eligible, else the smallest near
  eligible, else no speculation), the switch and the decision with every
  branch, the depth-1 move and what changes next for Phases I, J and K; the
  README's words compared exactly (`TheDecision`, `TheChoice`).
- The post's claim (`TheClaim`), unsloth's account at depth 3 (`TheAccount`),
  the eight predictions scored as registered (`TheScoring`), the crash rule
  per file (`TheCrashRule`), the gates (`TheGates`), retries (`TheRetries`),
  the described items, and the report printed end to end (`TheReport`).

## 7. Earlier phases unchanged

Phase H's committed run and Phase I's committed pilot start with their recorded
argv under their own environment, and their names resolve as their manifests
recorded; a run of Phase H's settings writes the same manifest fields as Phase
H's committed pilot and no field of Phase M's; d1 to i1's arms read as before
in `analysis/d_report.py` (`EarlierRunsAreUnchanged`,
`TheReportReadsTheNames.test_every_earlier_arm_reads_as_before`, beside Phases
H's and I's own tests).

## Decisions where the registration left room

- The text part is judged when at most ten of the 100 prompts are short of
  four shared blocks, the comparisons' threshold; the known negative is not
  judged when either part is not.
- A nearness comparison of the choice that is not judged reads as near (not
  shown more than 2 % slower), as Phase H's choice not judged read as not
  shown; the report says so beside the choice wherever it applies.
- Only the head at depth 1 is read for the move of the depth-1 settings; the
  heads at depths 2 and 3 carry no such reading (`TheGuard.test_only_the_head_at_depth_1_blocks_the_move`).
- A baseline's agreement with itself is counted over the prompts it answered
  in two blocks or more.
- A head or switch whose r cannot be computed (a step cost or k missing) is not
  judged.
- The post's claim's "highest estimate" needs all five depths' estimates.
- Prediction 2 and prediction 4 are each scored as two parts, the family's
  verdicts and the figures outside the families (the old arms' point
  estimates; the texts' count), each by its own rule.
- unsloth's account compares the moves rounded to nine decimals, so that a
  move of exactly 0.03 reads as 0.03.
- Phase H's arms against Phase H's run (described) use
  `analysis/i_report.py`'s `session_diff` at 95 %.
