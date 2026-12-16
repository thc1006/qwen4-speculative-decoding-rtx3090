# Phase N: what the harness does

PREREGISTRATION.md's Phase N ("What the harness must do", the load pilot and
the rules before them) item by item: where it is implemented and which test
guards it. Tests are in `tests/test_phase_n.py` and `tests/test_n_grade.py`;
every guard has a mutation in `tests/mutate.py` (the `NH-1` to `NH-259`
entries) that its test kills by an assertion.

Phase N is Phase I's harness (the streamed requests, the reader, the resume by
request, the crash classes, the hang, the retry rounds, the offset zeroing and
its restore) on one upstream build and two model files. The plan is
`analysis/n_predictions.py`'s, imported and never typed outside the two places
that cannot import it (below): the arms, the seed, the square, the cap, the
hang, the pilot's two prompts and its share, the margin, CUDA's total, the
trim line, the sandbox's command and limits.

Nothing in the tests runs a GPU binary. The fake server
(`tests/fake_g_server.py`) names the architecture of the file it loads,
answers `/apply-template` with its file's template opening, and can log the
trim line; the fake build is a directory of the record's files in a git clone
of its own, with a record in `bench/n_builds.py`'s format.

## 1. The build: `bench/n_builds.py`, `docs/builds/4897f0762-upstream.PROVENANCE.txt`

- Built in `~/dev/qwen4-builds/4897f076` with the #33778 build's cmake
  command and flags, the UI files copied from the stock build
  (`HF_UI_VERSION=b12992`), in a clone made with `--shared --no-checkout` from
  the main clone and the commit fetched from upstream. The record holds the
  directory, commit, tree, version line, RUNPATH, every file's sha256 and
  every flag `llama-server --help` lists. Only `llama-server --version` and
  `--help` were run, without a model.
- `registered(text)`: the record's sha256 and the build's tree from Phase N's
  section, each exactly once, in the forms of the addendum below.
  `parse_record` refuses another commit than n_predictions' `BUILD_COMMIT`, a
  version line of another commit, a RUNPATH outside the build's directory, a
  tree other than the registered one, a sha256 line that does not read.
  `read_record` refuses a record of another sha256. `file_problems` compares
  every file with the record; `flag_problems` every argv flag with `--help`.
  Tests: `TheBuildsRecord`, `TheBuildsAddendum`; NH-1 to NH-11.

### The build's addendum

In PREREGISTRATION.md at the end of Phase N's section, after the addendum of
2026-12-15 on a step's cost (merged here from phase-n-addendum). The two values are command output:
`sha256sum docs/builds/4897f0762-upstream.PROVENANCE.txt` at commit 6a94771
(the file is unchanged since), and `git rev-parse 'HEAD^{tree}'` in the
build's clone, which is the record's `tree:` line.

```
### 2026-12-15: the build's record

Written before any Phase N data, as "What the harness must do" asks: no Phase
N load pilot or run has started. The build at the registered commit was made
with Phase H's build steps and checks in a clone of its own, and its record is
`docs/builds/4897f0762-upstream.PROVENANCE.txt`
(sha256 2674f0d7b44dbaf58757d7f196173618cb3c27bed2e227acb30935f27f4196cf);
the build's tree is `84301b517f7b03da49a688e79d21281444578d5e`. The driver
reads both from here, each exactly once. No verdict, level, arm, schedule,
rule or prediction above changes.
```

Its check: `tests/test_phase_n.py`'s `TheBuildsAddendum` reads the block above
from this file, puts it into the registration at the end of Phase N's section,
and requires `bench/n_builds.py registered` to give the committed record's
sha256 and the record's tree, and `read_record` to read the committed record
with them; and, once the registration holds a dated addendum giving the
record's sha256, that addendum's text is this one and the values the committed
record's. The block has whole numbers only, fits 78 columns, and no sentence
of it reads as a request's limit (bench/run_d.sh's addenda rule).

Three tests of `tests/test_n_predictions.py` changed with it:
`TheSection.test_the_parts_a_driver_reads_stand_once` requires no record's
sha256 in the generated part (`section()[:len(self.sec)]`, as its comment
meant) and at most one in the section;
`test_every_identifier_in_phase_n_is_in_a_committed_file_or_the_script` holds
the record file and its sha256 too, and expects 9 identifiers, not 7 (the
record's sha256 and the build's tree); and `test_the_seed_is_new` leaves
`RUNS["n1"]`, Phase N's own seed, out of the other runs' seeds.

### The sandbox's addendum

`### 2026-12-15: the grader's sandbox`, after the build's, in
PREREGISTRATION.md: the command line with `-i`, every mount remounted
read-only, `/run` and `/dev/mqueue` covered, the script kept as the
namespace's first process, the sandbox's failures stopping the grading, the
grades written whole or not at all, and a program passing only when it prints
the grader's value after its check returns (item 6). Its house rules are
checked with the build's (`TheBuildsAddendum.test_the_house_rules_for_an_addendum`)
and its command line by `tests/test_n_grade.py`.

## 2. The driver: `bench/run_d.sh` `D_RUN=n1` and `D_PILOT=load-n1`

- The modes beside k1; every refusal message names n1 and load-n1.
- `QZ=1` (with Phase I's `IZ` and `NZ`): the record's sha256 and tree from
  `bench/n_builds.py registered` (refused without the addendum); the plan's
  constants and the three files from `bench/n_plan.py` (each file's form once
  in the section, and the file `docs/weights/n_files.json` records); the hang
  read from the section must be n_predictions' `HANG_S`; n1's seed, arms and
  blocks typed in the driver must be the plan's.
- The build checked before anything runs: the binary's version line names the
  record's commit; the clone's HEAD and tree are the record's, read with
  `GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1`; the clone has no modified or
  untracked file; every file is the record's (`n_builds_check.txt`).
- The three files hashed whole by `bench/m_models.py` (Qwen4's first file,
  its second, Qwen3.6's), after Qwen4's check file from
  `bench/fetch_mtp1207.py` is found.
- `bench/d_argv_check.py --n1` and `bench/n_plan.py blocks` before the run.
- n1 needs a passing control (`bench/n_control.py --require`) of the newest
  `results/pilot/nload_*`, or the one `N_PILOT` names, of this clean commit or
  an ancestor differing in PREREGISTRATION.md alone.
- The run: the square (`sq1`, Williams, the seed), then two retry rounds by
  request from `analysis/n_report.py --retries`. The pilot: the six arms once,
  `BENCH_LOAD_PILOT=on`, cyclic.
- The runner's environment is a list of names that may pass; Phase N's
  variables carry a digit (`BENCH_ALT_MODEL2`), which the list did not let
  through. It now takes `BENCH_[A-Z0-9_]+`.
- A runner that stops on a missing warm-up stops the run or the pilot; the
  driver reads `NO_WARMUP.json`, not the exit status, since the runner also
  exits 6 when it finds its driver gone.
- `env.txt` records the build's line, clone, record and check, the plan, the
  three files, and labels the stock build's version line as one no arm runs.
- Tests: `TheDriverZeroesTheOffsetsForN1` (Phase G's zeroing cases for n1 and
  load-n1, and n1's and load-n1's own), `TheDriverRunsN1`; NH-175 to NH-207.

## 3. The runner: `bench/retest_runner.py`, `bench/i_stream.py`

- `BENCH_N_BUILD=on` with `BENCH_ALT_MODEL2`, `BENCH_MODEL2_SUFFIX`,
  `BENCH_MODEL2_DROP`, `BENCH_MODEL_ARCH`, `BENCH_MODEL2_ARCH`,
  `BENCH_D2T_LOG`, each refused without the others or outside Phase N. One
  build: `LLAMA_SERVER_BIN` and `BENCH_ALT_SERVER_BIN` are the record's
  server; `MODEL_TARGET` and `BENCH_ALT_MODEL` both Qwen4's file. An arm
  ending in `-qwen36` loads Qwen3.6's file and runs its counterpart's argv
  without `-ot per_layer_token_embd=CPU`, which must stand in the common argv
  exactly once (`server_cmd`). `n_problems`: every arm of one of the two
  models, streamed, on the h100 prompts, with `BENCH_RESUME=on`.
- `check_identity`: the log's model is the arm's file, its
  `general.architecture` the file's (qwen4exp or qwen35moe), the MTP draft
  context against the arm's file. The manifest keeps both files' sha256 at the
  start and the end, each arm's file and architecture, the dropped flag and the
  trim line.
- The warm-up (llama.cpp issue 34210): every server, one started again after
  a crash included, answers a warm-up request before any measured request, as
  in Phase I. `n_warmup_problem`: a server whose warm-up is not recorded as
  completed is sent no measured request; the runner stops (`NO_WARMUP.json`,
  exit 6). Tests: `TheWarmUp` (every arm: warm-up then the two prompts on each
  server; after a crash the new server's warm-up before the request again; a
  defect that records the warm-up as failed stops the run and the pilot before
  any measured request).
- A crash (llama.cpp issue 33673, depth 2 or more on qwen4exp): Phase M's
  handling unchanged; the kernel log read for the server's Xid lines, the
  class P, D or O, the crash gate, the request sent again on a new, warmed-up
  server. Tests: `TheCrashes` (every arm, Xid 31 and 109, an n - 4
  checkpoint, none; in the pilot every MTP arm).
- The stream (`i_stream.channel_times`): the receive time of the last chunk
  with non-empty reasoning text, and of the first chunk after it whose answer
  text is not empty once stripped; None when there is none. Kept in a run's
  rows (`row["stream"]`), never in the pilot's. Tests: `TheChannelTimes`,
  `TheRowsKeepTheChannelTimes`.
- The new build's stream format was compared with what Phase I's reader
  relies on (`tools/server/server-task.cpp`, `server-context.cpp`,
  `common/chat.cpp` between a274a3948-pr33778 and 4897f0762): the chat
  completion chunks, `finish_reason`, the usage chunk with the final timings
  and `timings_per_token` are unchanged; the changes are in the Responses and
  transcription paths, the stop types (all still reported as "length" for
  chat), checkpoint eviction and encoder-decoder models. The reader is not
  changed.
- The log's step counts (`log_request_counts`): the statistics line is
  printed by `common/speculative.cpp` for every draft implementation, the
  same for qwen35moe and qwen4exp on this build; every MTP row of either model
  keeps `log_draft_calls`, `log_accept_calls`, `log_gen_drafts`,
  `log_drafted`, `log_accepted`. The trim line
  (`QWEN MTP using d2t draft-vocab trim`) is printed by
  `src/models/qwen35moe.cpp` when the file has a `d2t` tensor;
  `server_log_facts` keeps `d2t_trim`.
- The pilot (`n_pilot_facts`, after the warm-up): the server's resident
  memory and the host's available memory, and the last 64 characters of the
  prompt `/apply-template` renders for the first prompt; `n_ready_s`.
- Tests: `TheNames`, `TheIdentity`, `TheArgvCheck`, `TheWarmUp`,
  `TheChannelTimes`, `TheRowsKeepTheChannelTimes`; NH-23 to NH-51 and NH-53
  to NH-72, the plan's (`ThePlan`) NH-12 to NH-22.

## 4. The pilot's control: `bench/n_control.py`

Phase I's control (`bench/i_control.py`) for six arms, and:

- each server that answered passes `analysis/n_report.py`'s `server_problem`
  (commit, libraries, mapped objects, argv, MTP parameters, its file, its
  architecture, its draft context, a completed warm-up); a server that
  answered nothing still names the build's commit, its arm's file and
  architecture;
- the logged `n_max`, `n_min`, `p_min`, `backend_sampling`; a baseline drafts
  nothing and logs no speculation;
- no Qwen3.6 server places a tensor by `-ot` or `--override-tensor`; no
  Qwen3.6 log holds the trim line, and its facts say so;
- the rendered prompt ends with its file's `generation_opening`;
- each response carries reasoning text; each MTP row keeps the step counts,
  and its log counts a draft step;
- each MTP arm accepts at least its depth's share over the two prompts, the
  shares (0.256, 0.203) read from the section's one sentence, which must give
  n_predictions' `PILOT_ACCEPT_SHARE` as the factor and, as values, that factor
  of Qwen4's share over the same prompts in Phase I's committed run, computed
  as n_predictions computes it (`phase_i_shares`); an MTP arm with either
  prompt unanswered (excused by Phase G's rule) fails, its acceptance not
  measured on both prompts; a refused share names why (not once, another
  factor, or thresholds that are not the factor of Phase I's own);
- peak memory at least 512 MiB under CUDA's 24123 MiB, stock clocks
  (`g_control.zeroed_problems`), the logs' allocation failures and `Drafts may
  degrade`, the attempts by Phase G's rule (four P or O crashes listed, not a
  failure);
- the row keeps nothing timed; memory and the start-to-ready time are
  recorded and printed, not judged.

`--require PILOT --commit SHA` reads the control again and requires the saved
`n_control.json` to equal it. Tests: `TheNPilotControl` (every check in every
arm, both ways); NH-73 to NH-142, NH-208, NH-209 and NH-259.

## 5. The loader: `analysis/n_report.py`

What decides whether a request counts and what the retry rounds send again:
Phase I's row rules, `server_problem` above, the manifest against the
registered run, the material (prompt file, record, build, three files).
`step_counts_missing`: a counted MTP request without the step counts is noted.
Tests: `TheLoader` (a square the runner wrote: six arms, six blocks, two
prompts each); NH-52 and NH-143 to NH-174.

## 5b. The report: `analysis/n_report.py RUN_DIR`

- The gates ("Rules", the paragraph after the list): the loader's problems,
  `RUN_COMPLETE`, a run that is not a pilot and is n1, a passing control of a
  Phase N load pilot required at the run's commit, the offsets zeroed and
  every check of the card the zeroed one, the build's clone at the record's
  commit and tree with nothing modified, every build file its record's, the
  three model files hashed against the section, the final clock check, no
  stop, hang, driver gone, missing warm-up or load stop, and no one reason
  across the square (`gates`).
- The known negative: `kn_pair` per arm and prompt over its counted blocks'
  text, reasoning and answer, `kn_holds` over the six arms; when it fails or
  is not judged, no other verdict (`known_negative`, `families`).
- Q1, Q2 at 98.75 %, the choice (one-sided 97.5 % bound, `choose`), Q3 on the
  two settings' arms and Q4 on the four, each with Phase H's estimator, five
  of six blocks a prompt, at most ten prompts lost; an arm failing the crash
  rule (each MTP arm against its own model's baseline) judged in nothing
  (`families`, `crash_rule`).
- The predictions, their ranges read from the registration's numbered list
  each once, scored as registered (`predictions`).
- Described: pooled beside per prompt, Q1 and Q3 over the first k tokens,
  each arm's lengths, prompt tokens, times to the first streamed token, the
  last reasoning chunk and the first answer chunk, responses that ended by
  kind, acceptance and acceptance by draft position, the first addendum's
  tokens a step and step cost, each depth's text against no speculation,
  every comparison by kind and over the prompts whose every response ended,
  each Qwen4 arm against Phase I's of the same depth, the grades from
  `RUN_DIR/n_grade.json` (refused when missing, empty, not JSON, another
  run's, a grade without a whole key, a counted GSM8K or HumanEval request
  without its grade, or a grade whose `content_sha256` is not its counted
  request's answer text), the files' bits per weight, clocks, power and peak
  memory in decode windows, crashes by arm and class, every Xid line.
- Prediction 1 is scored in a run without verdicts too, when its material
  (prompt file, build, model files) is the registered one.
- The report is built in a buffer and printed only when it is complete.
  Exit 0 with every gate passed and the grades read, 1 with a gate failed, the
  loader refusing the run, or the grades refused, 2 for usage, 3 when the
  report itself crashed or raised SystemExit after the loader (nothing on
  standard output).
- Tests: `tests/test_n_report.py`, built requests for the families, gates
  and predictions both ways, and a square the runner wrote, its rates
  rewritten, for the report whole and its bytes read twice, its retry rounds and a committed fixture (`tests/fixtures/n_report_run`, written by `tests/make_n_report_fixture.py`) compared byte for byte under other hash seeds; NR-1 to NR-71.

## 6. The grader: `analysis/n_grade.py`

After the run (refused without `RUN_COMPLETE`), with the sandbox checked
first (`--self-test`), as the sandbox's addendum revises it:

- `unshare -r -n -m -p -i -f --kill-child --mount-proc sh -c <script>`; the
  script stays the namespace's first process and runs the interpreter as its
  child under `prlimit` (2 GiB address space, 64 processes, 16 MiB a file),
  the program on `python3 -I`'s standard input.
- Every mount of /proc/self/mountinfo remounted read-only keeping its own
  flags (a user namespace may not clear `nosuid`, `nodev`, `noexec`), the
  namespace's own /proc aside; then a 64 MiB tmpfs on `/mnt`; then read-only
  empty tmpfs over `$HOME`, `/tmp`, `/dev/shm`, `/dev/mqueue`, `/run` (its
  host sockets and `/run/lock` with it) and the repository.
- Once the limits are in force, `prlimit`'s child writes the setup's nonce on
  a pipe of the grader's and execs the interpreter. No nonce (a setup step,
  `prlimit` or `unshare` failing), or a process of the PID namespace left
  10 s after the kill, raises GradeError; the grading stops and writes
  nothing. After the nonce every status, 97 included, is the program's. At
  the time limit the namespace's first process (found as `unshare`'s child)
  and `unshare` are killed.
- Standard output and error are read as they come (a selector, the program
  fed from a thread), and only the last 64 KiB of each is kept
  (`OUTPUT_CAP`): a program that floods its output cannot fill the grader's
  memory (a test runs the grader in a process of its own against 200 MiB
  of output and holds its peak resident memory under 100 MiB).
- A program passes when it exits 0 in time and its last output line is a
  nonce the grader prints after `check(entry)` returns. The nonce is a
  constant in the program's text, which code under test can read: it stops an
  accidental early exit, not code written to pass without its check.
- The grades go to `RUN_DIR/n_grade.json` through a temporary file renamed
  when every response is graded. The report, when written, must refuse an
  empty or missing one.
- `sandbox_problems` (the self-test) runs a probe that, without writing
  outside its working directory, checks every mount and the usual writable
  places with `os.access`, the host sockets under `/run`, a TCP connection,
  the IPC and PID namespaces against the host's, its parent being PID 1 and
  the repository; and a program that cancels its parent-death signal and
  leaves a `setsid` child must still be stopped at the time limit, and a
  flooded output must come back cut to the cap.
- Tests: every rule the section lists, and each of the above, with harmless
  programs of the tests' own; NH-210 to NH-258.

The kill of the namespace's first process at the time limit has no mutation:
`--kill-child` sends SIGKILL to the script when `unshare` is killed, and the
script, not the program, is that process now, so removing the explicit kill
changes nothing observable.

## What the registration left unclear, and what the harness chose

- Qwen4's second file is given in a form of its own ("whose sha256 is ... and
  size N bytes"); `bench/n_plan.py` reads it by that form, once.
- `analysis/d_report.py` cannot import `analysis/n_predictions.py` (the
  import is circular), so its Phase N names are typed there and held to
  n_predictions by `bench/n_plan.py`'s `names_problems`, which the driver runs.
- The pilot's shares are in the section's text only; the control reads them
  from its one sentence and checks the factor against n_predictions.
- The pilot keeps the step counts; they are counts, not times.
