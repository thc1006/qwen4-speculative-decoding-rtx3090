# Phase J: what the harness does

PREREGISTRATION.md's Phase J ("What the harness must do", and every rule,
family, level, reading and decision before it) item by item: where it is
implemented and which test guards it. Tests are in `tests/test_phase_j.py`;
every guard has a mutation in `tests/mutate.py` (the `J` entries) that its
test kills by an assertion.

Phase J is Phase G's long-context harness (its prompts, manifest, resume,
crash classes, hang, retries by request, offsets zeroed) on the #33778 build
alone (Phase H's record and checks), with Phase M's two model files and Phase
I's streaming and stream reader. The planning definitions are
`analysis/j2_predictions.py`'s, imported by the report, not restated: the arm
names, the levels and corrections, `rule` (question 1), `fallback` and
`setting` (the decision with three-valued eligibility and unknown
comparisons).

## 1. The six arms, the square and the argv

`baseline-pr33778-mtp1207`, `spec-mtpe-n1-pr33778` (the old file at depth 1),
`spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`,
`spec-mtpe-n3-pr33778-mtp1207` and `spec-mtpe-n2-pr33778-mtp1207-nostream`:
one 6 x 6 Williams square, six blocks, seed 20261223 (`bench/run_d.sh`'s `j1`,
`LOAD_J1`; `analysis/d_report.py`'s `RUNS["j1"]`). Each arm's argv is Phase G's
(`-c` the run's context, f16 K/V for target and draft, Phase E's flags, one
slot, no `-ub` or `-b`) on the #33778 binary, `-m` its file, depth 3 Phase G's
depth-2 argv with `--spec-draft-n-max` 3, the two depth-2 arms the same argv.
Tests: `TheNames.test_the_six_arms_resolve_each_on_its_own_file`,
`TheArgvCheck`, `TheDriverZeroesTheOffsetsForJ1.test_j1_is_zeroed_...`.

## 2. `bench/retest_runner.py` under Phase J's settings

- `BENCH_STREAM=on` with `BENCH_PROMPTS=longctx` is Phase J's (`J_LONG`), and
  nothing else's: its contexts are 114688 and 106496 alone (`G_TOP`), its
  levels 65,536 and the top level, its pilot list `j1`.
- `-nostream` outermost, `-mtp1207` inside it, `-pr33778` inside that; an
  arm's file (`arm_target`) and its stream (`arm_is_streamed`) read from its
  name, as for Phase I.
- `j_problems`: 512 tokens, no logprobs, `cache_prompt` false, no hard cap,
  thinking on, `-nostream` and `-mtp1207` as the suffixes, every arm on the
  #33778 build, each binary its record's, and the new file's second split the
  old file's (one device and inode).
- Phase G's settings (`g_problems`): f16, resume, one slot, `-lv 4`, the zeroed
  crash gate, the driver's pid, the pilot list.
Tests: `TheNames` (every setting refused one at a time, the copy of the
second split, each binary), `TheNames.test_without_streaming_longctx_is_phase_gs`.

## 3. The requests

The 16 prompts of the manifest at the run's context, in Phase G's order with
1,024 and 16,384 left out, with Phase G's tags, after the manifest's sha256
(`BENCH_PROMPT_MANIFEST_SHA`) and every prompt file built are checked; each
request checked as Phase G's runner checks it (prompt tokens, batch starts,
checkpoints, `Drafts may degrade`). The streamed arms add `stream`,
`stream_options` and `timings_per_token`; the non-streamed arm sends Phase
G's body unchanged (no `timings_per_token`, unlike Phase I's). The load pilot
sends b1 at 65,536, b1 and c1 at the top level, and b1 at 65,536 again.
Tests: `TheRequests`, `ThePilotList`, `TheLimits` (the fallback's own
manifest and files).

## 4. The stream and the window

Each stream read by Phase I's reader (`bench/i_stream.py`), every step's end
kept with its counters, a stream that breaks the "Rules" not counted.
`i_stream.window_end(steps, k, n)` places a window's end as Phase I places
window 1's with k in place of 512 (the first step end reaching k; a response
of k tokens read whole, at its final timings); `unplaced` lists the lengths
from 32 tokens to the response's own whose end cannot be placed, which a
pilot row keeps as `j_unplaced` (nothing timed). Tests: `TheWindow`,
`ThePilotList`, `TheRequests.test_each_row_is_streamed_as_its_arm_says`.

## 5. The hang

Each level's limit runs from the request's sending to `data: [DONE]`
(`chat_stream`'s deadline); the headers, sent before the prompt is processed,
and a ping are no answer. A hang writes `HANG.json` and exits 4, and the
driver stops the run. Tests: `TheHang` (pings after the headers until the
limit; a slow stream within it).

## 6. `bench/run_d.sh`: `D_RUN=j1` and `D_PILOT=load-j1`

- The modes beside g1, m1 and i1, the refusal messages naming j1 and load-j1
  (`TheDriverRunsJ1.test_the_mode_names`, and the message tests of Phases H, I
  and M).
- Zeroing and restoring the offsets as for Phase G, the build checked as for
  Phase H (clone, tree, libraries, version line), the three model files
  against their sha256 and sizes as for Phase M (`bench/m_models.py`: old,
  new, the shared second split, one inode), hashed after the load average and
  the quiet host and before the preflight's tests
  (`TheDriverZeroesTheOffsetsForJ1`, the inherited cases, and
  `TheDriverRunsJ1.test_the_hash_runs_after_the_load_and_quiet_host_checks`).
- Read from Phase J's section alone (its heading to the next `## `, its
  addenda included), each exactly once or refused: the two manifests' forms,
  the record's, the hang's "is a hang: N s at 65,536 and M s at 113,664.", and
  each model file's; the old file and the second file must be "Host and
  build"'s, which the hash passes `bench/m_models.py`
  (`test_each_value_is_read_once_from_phase_js_section`,
  `test_the_old_file_and_the_second_are_host_and_builds`).
- The addenda's `J_CTX`, `J_MANIFEST_SHA256`, `J_REQUEST_LIMITS` and
  `J_FALLBACK`, each alone on its line and at most once, every mention of the
  names one of them; `J_CTX` and `J_MANIFEST_SHA256` together, the sha256 the
  section's for that context; `J_CTX=106496` only with `J_FALLBACK=106496`,
  `J_CTX=114688` never with it; `J_REQUEST_LIMITS=65536:A,T:B` with T the
  context less 1024 and A, B whole seconds of at least 1, needing `J_CTX`, and
  taking precedence over the hang's item (`test_the_addendums_forms`,
  `test_the_addendums_limits_take_precedence_and_its_context_is_the_runs`).
- The guard over the addenda, the form lines left out: "limit" and a number of
  seconds ("s", "second" or "seconds") in either order, "a hang: " or
  "unanswered within " and a number, a backticked `-c N`
  (`test_the_guard_reads_seconds_in_three_forms_either_order_and_the_contexts_form`).
- j1 runs at `J_CTX` and needs the addendum; load-j1 runs at 114688, or at
  106496 under `J_FALLBACK=106496`; under that line, a pilot or a run, the
  newest pilot at 114,688 must have failed the memory margin and no other
  check (`bench/j_control.py --fallback`)
  (`test_j1_needs_the_addendum_and_a_passing_control`,
  `test_the_fallback_runs_at_106496_only_after_a_pilot_failed_the_margin`).
- j1 needs a passing `bench/j_control.py --require PILOT --commit SHA --ctx
  J_CTX` from the newest `results/pilot/jload_*` or `J_PILOT`; retries by
  request from `analysis/j_report.py --retries N`, each line checked as ARM
  BLOCK TAGS of this run (`test_a_retry_line_that_is_not_arm_block_tags_of_j1_stops_the_run`).
- env.txt records `J_CTX`, the limits and the manifest's sha256, the new
  file's line and the model check's, and the fallback's check when it ran.

`analysis/j_report.py`'s `registered()` reads the section by the same rules;
`TheRegistration.test_the_report_and_the_driver_refuse_the_same_addenda`
holds the two together.

## 7. Each server's file

A request whose server log does not name its arm's file, or whose MTP draft
context names another, is refused by the runner's identity check
(`TheIdentity`), not counted by the report (`TheReport.test_a_server_or_request_that_breaks_a_rule_does_not_count`),
and a log naming another file gives no verdicts (`material`); the control
checks every server, answered or not (`ThePilotControl`). The runner and the
driver refuse a pilot or a run unless the new file's directory holds the
second split as the old file's inode (`test_a_second_split_that_is_a_copy_is_refused`,
`bench/m_models.py --link`).

## 8. The shared guard widened

`bench/run_d.sh`'s guard of an addendum reads `s(econds?)?\b` where it read
`s\b`, for Phases G to M too; their committed addenda still pass it, and a
spelled-out "seconds" is now refused in Phase G's and Phase M's
(`TheSharedGuard`).

## 9. `bench/d_argv_check.py --j1 N` and `analysis/d_report.py`

`--j1 N` checks every arm's argv against the report's with Phase G's context
and f16, on the #33778 binary, `-m` its file (`-nostream` then `-mtp1207`
read by the report's rule), and against Phase G's argv at its depth
(`phase_g_argv`); the runner's context must be N. `RUNS["j1"]` holds the six
arms, the seed and six blocks, and the run is read by `analysis/j_report.py`
(`READ_ELSEWHERE`). Tests: `TheArgvCheck`.

## 10. `bench/j_control.py`

What Phase G's control confirmed (every request answered within four
attempts or four P or O crashes, every arm answered at each level, prompt
tokens and no reuse, n_ubatch, n_ctx_seq, K f16, no `Drafts may degrade`, the
batch starts, the memory margin, stock clocks), Phase H's of the build (commit,
libraries, MTP parameters, a baseline drafting nothing), Phase M's of the files
(each log's file and draft context, answered or not), Phase I's of each stream,
and `j_unplaced` empty; nothing timed kept. The margin's reasons are kept
apart (`margin`). `--require` adds the pilot's commit rule, its context, and
the addendum's limits against the pilot's prompt times (`limit_problems`).
`--fallback` passes only when the newest pilot at 114,688 failed the margin
and nothing else. Tests: `ThePilotControl`, `TheLimitsAgainstThePilot`.

## 11. `analysis/j_report.py`: what counts

The manifest of the square and of each retry against the registered run
(context from `J_CTX`, Phase G's argv, the limits, the request bodies, each
arm's file), the build and the model files (`material`, no verdicts), each
server's checks and each request's (prompt tokens, batch starts, `Drafts may
degrade`, the stream), Phase G's 32-token and ending rule by cell, retries by
request in Phase G's order, Phase G's crash rule against the baseline, each
crash charged once (Phase I's `sent_once`). Tests: `TheReport`,
`TheCrashRule`.

## 12. `analysis/j_report.py`: the reading

- k(p, L): the fewest tokens of any counted request of the five streamed arms
  for the cell over the six blocks, and the arms that set it; each streamed
  request read over its first k tokens (`TheWindowReading`).
- Phase G's estimator by document at each level, four of six blocks, at most
  two of eight documents out or short (`TheFamilies`).
- The known negative over whole responses, per block over the 16 cells, four
  blocks with both depth-2 arms at every cell kept, 90 % within 0.99 to 1.01;
  failing or not judged, no other verdict.
- The positive control and eligibility at 99.17 %; question 1 at two-sided
  95 % against 0.98, a candidate passing at both levels; question 2 at 97.5 %.
- The decision as `setting` gives it, `rule` and its defaults, unknowns
  three-valued, an undecided setting told from a decided "none" when the old
  file at depth 1 fails the crash rule; the README's sentences for each case,
  each naming the path the setting came by: a candidate's own pass, the
  fallback by eligibility (who did not pass, who was not eligible, who failed
  the crash rule, question 1's level not judged), the old file staying, no
  speculation with every failing arm named, or no decision; without a
  decision no stock-clocks sentence (`TheDecision`).
- Without verdicts the sensitivity readings say so; with them, each reading
  names every verdict it reverses or does not reach; the k - 16 reading keeps
  the main reading's known negative, registered over whole responses
  (`TheReport.test_the_reading_with_every_gate_open_gives_verdicts`).
- The predictions scored at the run's top level, the ranges read from the
  section, prediction 1 alone without verdicts, predictions 3 and 5 at 65,536
  alone under the fallback (`TheScoring`).
- The sensitivity readings (whole responses, windows ending at k - 16 with
  cells below 32 out, Phase G's other three) and which verdict each reverses;
  the described items.

## 13. The pilot's addendum in the registration

The dated `### ` addenda go after the script's text in Phase J's section, each
heading the date right after `### ` (`### 2026-12-14: the load pilot`).
`tests/test_j2_predictions.py` compares the section with `analysis/j2_predictions.py
--section` from its heading to the end of the script's text, requires anything
after it to be dated `### ` addenda, reads them as `bench/run_d.sh` does
(`registered()`'s problems empty) and keeps its census of decimals over the
whole section, the addenda included (the section states no rule for them), and
its 78 columns but for the form lines, which stand alone on their lines. The
kits take a committed addendum off before adding their own. Tests:
`TheAddendumEndToEnd` (a valid addendum accepted by tests.test_j2_predictions'
checks, the report and the driver; two contexts, a wrong sha256, a limit in
seconds in prose refused by each, an undated one or text after the script's not
an addendum, and `J_FALLBACK=106496` without a pilot that failed the margin
refused by the driver; the fallback's line alone, the fallback's run and new limits with
the prompt time that needed them accepted by each).

Two things no test reads: an addendum must not carry a commit's 40-hex sha256 or sha
(`test_every_identifier_in_phase_j_is_in_a_committed_file` refuses an identifier no
committed file holds), so it names the pilot's directory instead; and prose in an
addendum that changes a rule without a form line or the guard's words is caught only
by a person reading it.

## 14. Earlier phases unchanged

Phase G's requests, manifest and pilot list, Phase I's non-streamed body and
manifest, and Phase H's and M's names and bodies, as they were
(`EarlierRunsAreUnchanged`, `ThePilotList.test_phase_gs_list_is_unchanged`,
`TheNames.test_without_streaming_longctx_is_phase_gs`), beside each phase's
own tests.

## Decisions where the registration left room

- Phase J's runner mode is `BENCH_STREAM=on` with `BENCH_PROMPTS=longctx`; no
  new variable, so no earlier run's environment can select it.
- The batch starts are checked for every counted request (the registration's
  "Rules" list them among Phase G's checks); Phase G's own report checked them
  in its pilot alone.
- The known negative is judged with four qualifying blocks whatever the number
  of cells left out, at least one kept.
- k and the cells left out are the main reading's in every sensitivity
  reading; only the k - 16 reading adds the cells whose window would end below
  32 tokens.
- A window that cannot be placed leaves its request out of the window
  comparisons; the count is described.
- The fallback's precondition is read literally: a pilot at 114,688 whose
  only failed checks are the margin's (a peak over 23,611 MiB, an allocation
  failure). Requests left unanswered by allocation failures fail another
  check, and then the fallback does not run.
- `J_REQUEST_LIMITS` is checked against the pilot's prompt times: given only
  when a level's longest prompt time exceeds a third of its limit, the
  changed level at least three times that time in whole minutes, the other
  level the hang's item. The decode term of Phase G's rule is not checked: the
  pilot keeps no decode time.
- The README's sentences are the report's own wording of "What follows".
- The gates require env.txt's `git: SHA 0 modified tracked files`, beside the
  driver's own refusal of a modified tree before each pilot check.

## Risks noted, not changed

- A stream that breaks waits `BENCH_STREAM_EXIT_WAIT_S` (5 s) for its server
  to exit before it is read as broken on a live server (Phase I's handling,
  which Phase J's "Rules" take as it is). At long context a server still
  writing a core after a prefill cut may outlast 5 s; the next request then
  meets a dying server, which the runner reads as that crash's, or, with no
  status line by its limit, as a hang that stops the run. The registration
  does not allow another wait, so none is set.
