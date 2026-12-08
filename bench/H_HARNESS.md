# Phase H: what the harness must do

The changes PREREGISTRATION.md's Phase H needs, written with the registration
and before any of them. Line numbers were read at a8204fb and will move; read
the code again before editing. The notes written with the #33778 build
(`~/dev/qwen4-builds/a274a3948-pr33778/HARNESS_NOTES.md`, 2026-12-07) found
most of the items in sections 1 to 3; their line numbers predate Phase G's
harness and are not used here.

Phase H is Phase G's harness with short prompts and two binaries. What it
reuses unchanged: the offset zeroing and restore of `bench/run_d.sh` (its
`ZERO` path), the runner's resume by request (`BENCH_RESUME=on`,
`run_arm_resume`), the crash classes (`crash_class`), the hang, the driver-pid
check, the retry rounds by request, and `analysis/g_report.py`'s estimator and
crash rule. Two rules hold throughout, as in G: every existing run (A to G)
starts with a byte-identical argv and request list after the change (a test
pins it), and every new guard gets a mutation in `tests/mutate.py` that the
suite kills.

## The builds

1. **One reader of the two builds.** `bench/h_builds.py` reads
   `docs/builds/a274a3948-pr33778.PROVENANCE.txt`, refusing it unless its
   sha256 is the one Phase H registers, and returns for each build (`stock`,
   `pr33778`) the binary directory (the stock build's under the checkout, as
   `bench/run_d.sh` has it; the #33778 build's from the record's `directory:`
   line), the commit the version line must name
   (`a274a3948`, `5ad48a079`), the full commit and tree of the #33778 clone,
   and the sha256 of every regular file the record lists (its "this build" and
   "stock build" columns; symlinks resolved as the record resolves them). The
   driver, the runner's identity check, the control and the report all read
   the builds from here, never from a typed value. Tests: the committed record
   parses to 15 files per build with the hashes the record prints; a record
   with one byte changed is refused.

## bench/retest_runner.py

2. **A binary per arm.** Today `SERVER` (line 108) is one module global that
   `server_cmd()` (1788) puts in every argv. Add `BENCH_ALT_SERVER_BIN` and
   `BENCH_BIN_SUFFIX` (`-pr33778`), resolved in `parse_arm()` (1120) as the
   pin suffix is (`BENCH_PIN_SUFFIX`, 198, and the order and collision checks
   at 1105-1117, which need the new suffix too), an `arm_server_bin(arm)`, and
   `server_cmd()` and `arm_server_cmd()` (1876) taking the arm's binary. The
   driver passes only `BENCH_*` names to the runner (`bench/run_d.sh`,
   195-196), so the new variable must be one.
3. **`repeated_flags()`** (1869) cuts the argv at `cmd.index(SERVER)` and
   falls back to the whole argv when `SERVER` is not in it; for an arm on the
   other binary that whole argv starts with `taskset -c 0-7`, taskset's `-c`
   and the server's `-c` read as one flag twice, and the arm refuses to start.
   It must cut at the arm's own binary.
4. **Libraries and commit per binary.** `_server_lib_hashes()` (1355) hashes
   the directory of `SERVER`; it must take the arm's binary.
   `check_identity()` (1295) pins every arm-run's map to the first arm-run's
   (`_LIB_BASELINE`, 1292); since every file of the two builds differs, it
   must keep one map per binary, and compare each with `bench/h_builds.py`'s
   hashes. `BENCH_EXPECT_COMMIT` and `BENCH_EXPECT_LIB_SHA256` (1285-1290) are
   single values: per binary. The manifest's `server_bin`, `server_sha256` and
   `server_lib_sha256` (3907-3914) become maps by build; the per-arm record
   (3013) is already per arm-run but hashes the wrong directory today.
   `server_mapped` (`_mapped_objects`, 1384) is per arm-run and needs no
   change.
5. **The prompt set (`BENCH_PROMPTS=h100`).** Add `h100` to `PROMPT_SETS`
   (740): it reads `bench/prompts/h_prompts.jsonl`, refuses unless the file's
   sha256 equals `BENCH_PROMPT_FILE_SHA` (set by the driver from
   PREREGISTRATION.md's Phase H section), and sends each line's `system` and
   `user` as they are, in the file's order, under its `tag`, with no
   `chat_template_kwargs`. `prompt_set_sha256()` (1238) must cover the file.
   The load pilot's cut to `LOAD_PILOT_PROMPTS` (758-761) applies: the first
   two prompts.
6. **Phase G's per-request machinery for h100.** `BENCH_ONLY_TAGS`,
   `BENCH_BLOCK` and `BENCH_REQUEST_LIMITS` are refused outside longctx
   (774-783); allow them for h100, with one limit for every request (120 s; a
   form such as `all:120`, parsed and tested as G's is). A `g_problems()`
   (3690) for h100: `BENCH_RESUME=on`, one slot and one in flight,
   `BENCH_LOG_VERBOSITY` 4 or above (the n - 4 checkpoint line the crash class
   reads), the zeroed crash gate, `BENCH_DRIVER_PID`, and `BENCH_KV=q8_0` at
   `BENCH_CTX=16384` (Phase A's argv). Under h100 `g_ctx_facts` (3118) is
   recorded but not required; `Drafts may degrade` (3069, `g_row_facts`
   3134) is kept per request.

## bench/run_d.sh

7. **`D_RUN=h1`**: `SEED=20261216`,
   `ARMS=baseline,spec-mtpe-n1,spec-mtpe-n2,baseline-pr33778,spec-mtpe-n1-pr33778,spec-mtpe-n2-pr33778`,
   `REPEATS=6`, and `BENCH_PROMPTS=h100 BENCH_RESUME=on
   BENCH_REQUEST_LIMITS=all:<S> BENCH_PROMPT_FILE_SHA=<hex>
   BENCH_ALT_SERVER_BIN=... BENCH_BIN_SUFFIX=-pr33778`, the #33778 binary's
   directory from `bench/h_builds.py`. `<S>` and `<hex>` are not typed into
   the driver: they, and the record's sha256, are read from Phase H's section
   alone, cut from `## Phase H:` to the next `## ` heading as `GSEC` cuts
   Phase G's (114), its `### ` addenda included:
   - the hang limit S: the last backticked `` `BENCH_REQUEST_LIMITS=all:S` ``
     line, else the registered sentence "A request unanswered within S s while
     its server lives is a hang"; any other mention of `BENCH_REQUEST_LIMITS`,
     or limits in seconds given in another form in the section's `### `
     addenda (as g1's GADD reads only Phase G's addenda; the registered
     sentence itself matches g1's pattern), is refused, as for g1 (114-137);
   - the prompt file's sha256: the pattern
     `` `bench/prompts/h_prompts.jsonl`, sha256 `<hex>` ``, exactly one match
     (the text may break the line between the two; join the section's lines
     first, as `GREG` does);
   - the record's sha256: the pattern
     `` `docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256 <hex>) ``,
     exactly one match, which `bench/h_builds.py` then requires of the file.
   Tests: a limits line in Phase H's section changes nothing for g1, and one
   in Phase G's nothing for h1; a second prompt-file pattern, or none, is
   refused. Add `h1` to the `RUN` case (63-83) and its refusal messages.
8. **`D_PILOT=load-h1`**: the six arms with `BENCH_REPEATS=1
   BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on` and h1's environment, then
   `python3 bench/h_control.py` on it; `pilot_flatten` and the no-samplers
   rule unchanged.
9. **Stock clocks.** `ZERO=1` (90) for h1 and load-h1, the rest of the
   zeroing unchanged: the preflight read of 100 and 800, the set and
   read-back of 0 and 0, the recorded maximum clocks, the zeroed crash gate on
   the runner's `env -i` line with `BENCH_DRIVER_PID`, and the EXIT trap's
   restore. Tests: G's `TheZeroedOffsets` cases run for h1 and load-h1 too.
10. **Both builds before the run.** Beside the stock binary's version check
    (`PIN`, 48; 421-422): the #33778 binary's `--version` must name
    `commit 5ad48a079`; `GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1 git -C
    <clone> rev-parse HEAD^{tree}` must print the registered tree and
    `GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1 git -C <clone> status
    --porcelain` nothing (the clone reads the main clone's objects through its
    alternates, and that clone is a partial clone of GitHub's: neither command
    may write there or fetch); every file the
    record lists, for both builds, must have its sha256. `env.txt` gets both
    version lines (610) and the tree.
11. **Preflight.** The unit-test line (458-459) runs the whole suite, `python3
    -m unittest discover -s tests -t .`, not a list of modules, so that a test
    file added later is not left out (`tests.test_h_prompts`,
    `tests.test_h_predictions`, `tests.test_prefill_replay` and
    `tests.test_g_prompts` are outside today's list). `tests/` needs an empty
    `__init__.py` for it: Python 3.13's discover refuses a start directory
    that is not a package ("Start directory is not importable"). Three tests
    pin today's list and change with it (`tests/test_phase_e.py`,
    `test_phase_f.py` and `test_phase_g.py` read the line's module names). The
    preflight also runs `python3 bench/h_prompts.py check --offline` before
    the run's directory is made, refusing if it fails; `bench/h_build/` is
    gitignored, so the operator places the three source files in
    `bench/h_build/sources/` (`python3 bench/h_prompts.py fetch` on a
    networked machine, sha256 checked). `bench/d_argv_check.py` takes each
    arm's binary (its `man` at 53 uses `runner.SERVER`) and requires Phase A's
    argv for h1's arms.
12. **h1 needs a passing control** from load-h1, as g1 does (522-534): the
    newest `results/pilot/hload_*` or `H_PILOT`, `bench/h_control.py --require
    <dir> --commit <HEAD>`, tracked files unmodified, the pilot's commit HEAD
    or an ancestor whose tree differs from HEAD's in PREREGISTRATION.md alone.
13. **Retry rounds by request**: g1's `g_retry_round` (694) with
    `analysis/h_report.py --retries N`, h100's tags in its line check, and
    `retries_ran` (707) unchanged; the h1 branch beside g1's (721).

## New files

- `bench/h_builds.py` (item 1).
- `bench/h_control.py`: the pilot's checks as registered (each server's log
  names its build's commit; each build's libraries have its record's sha256;
  each MTP arm logs `n_max=<depth>, n_min=1, p_min=0.00` and
  `backend_sampling=1`; each baseline drafted nothing; each arm's peak at
  least 512 MiB under 24,123 MiB; the pilot ran zeroed, as
  `bench/g_control.py` checks `offsets.txt`). `--require` for the driver, with
  G's pilot-commit rule.
- `analysis/h_report.py`: `analysis/g_report.py`'s loader by request and its
  `estimate` (515) with prompts in place of documents and no levels. The arm
  names it reads through `analysis/d_report.py` carry the `-pr33778` suffix,
  which that module does not know: `parse` (241) and `stem` (254) return
  `spec-mtpe-n2-pr33778` whole, `is_baseline` reads `baseline-pr33778` as no
  baseline (`BASELINES`, 89), `depth` (273) raises AttributeError and
  `flags_of` (302) KeyError for every such arm today. The suffix is stripped
  in `parse` and `stem` (the arm's build kept beside its base), `BASELINES` or
  `is_baseline` admits `baseline-pr33778`, and `argv_of` (306) takes the arm's
  own `server_bin` from a manifest map by build or by arm, not
  `man["server_bin"]`; `RUNS` (142), `SEED_RUN` (209) and every other place
  that checks a run's name gain `h1`, with its arms and seed. A test parses
  every h1 arm and checks that each gets Phase A's argv with its own binary,
  and that d1 to g1 are read as before. Per-arm commit, libraries and mapped
  objects by build (the objects outside the two build directories, CUDA
  runtime, cuBLAS, libssl, libgomp and libc, the same for both); the left-out
  rule (Phase A's 32-token and ending rule) and the thresholds (four blocks a
  prompt, ten prompts a comparison); the families (known negative, blocks-only
  90 % interval as `analysis/a_report.py`'s noise floor, which when it fails
  or is not judged withholds only the comparisons across builds and the switch
  of build; positive control 98.75 %; the #33778 effect, per prompt and block
  the MTP arm's log ratio to its own build's baseline on the #33778 build less
  the same on the stock build, from blocks in which all four requests counted,
  97.5 %; tokens a step, arm against arm, 97.5 %; the choice, one-sided 97.5
  %); the crash rule (694) with each MTP arm against its own build's baseline;
  the decision as registered, with its defaults for comparisons not judged;
  prediction scoring with `analysis/d_report.py`'s `round2`; the described
  items; `--retries N`.
- The crash rule's weight under h100 (written with stage 2, after the
  stage-1 review). The runner cannot know a prompt's tokens before it is
  sent, so under h100 it records `prompt_tokens_sent` as None for a sent
  attempt (0 for one never sent), and `prompt_n_ok` and `batch_starts_ok`,
  which need Phase G's manifest, as None. `analysis/h_report.py` counts an
  answered request's usage.prompt_tokens (else its timings' prompt_n, else
  `log_n_tokens`), fixed per prompt and template. A sent crashed attempt
  counts the usage.prompt_tokens of an answered request of the same prompt
  and arm; else the count its server's log gave for the request
  (`log_n_tokens`, the `new prompt` line); else its count is unknown, and it
  counts the prompt's tokens as other arms' answered requests give them, or
  nothing when no arm answered the prompt, the report noting each such
  attempt and how it was counted. An attempt never sent counts nothing, as
  in Phase G.
- `tests/test_phase_h.py`, beside `tests/test_h_prompts.py` and
  `tests/test_h_predictions.py`, written with the registration:
  - argv: each h1 arm's argv is Phase A's with its own binary; A to G
    unchanged byte for byte; a `-pr33778` arm on the stock binary, or the
    reverse, is refused; every h1 arm parses in `analysis/d_report.py`;
  - identity: a stock arm-run whose log names `5ad48a079`, a #33778 arm-run
    that names `a274a3948`, and a library whose hash is not its record's are
    each not counted; the two builds' library maps do not flag each other;
  - `repeated_flags` on an alternate binary's argv (the taskset `-c` case);
  - h100: a prompt file with one byte changed refuses; the requests are the
    file's, in its order; the pilot sends the first two;
  - the decision and scoring: a choice in which an arm fails the crash rule
    reads as not shown and the rule falls back to depth 1; in a run without
    verdicts only prediction 1 is scored; with the known negative failed or
    not judged, the predictions across builds are not scored;
  - resume, hang and crash class as G's tests, on h100 prompts; the crash rule
    pairs each MTP arm with its own build's baseline;
  - estimator: synthetic data with a planted #33778 effect (found) and none
    (not found); an offset shared by both arms of one build (cancels in the
    difference in differences); a block with one of the four requests missing
    (left out of the effect only); and two baselines 2 % apart (the known
    negative fails: no verdicts across builds, each build's comparisons within
    it still judged);
  - decision: one case per branch, including a comparison not judged, a
    #33778 arm failing the crash rule, a failed known negative, and
    `spec-mtpe-n1` failing the crash rule with no verdicts;
  - the driver: h1 refuses a #33778 clone whose tree or status differs, a
    library whose sha256 differs, and a binary that names another commit.
- `tests/mutate.py`: a mutation for each new guard (the provenance's sha256,
  the per-arm binary, the cut in `repeated_flags`, the per-binary library map
  and commit, the prompt file's sha256, the tree and status checks, the
  control's checks, the known-negative gate, the crash rule's pairing, each
  branch of the decision).

## For the operator: writing the pilot's addendum

The pilot's addendum to Phase H's section is read by `bench/run_d.sh` before
h1 runs. A request limit there must be a backticked
`` `BENCH_REQUEST_LIMITS=all:S` `` line, the one form the driver reads; when
the section holds more than one, the last is read, wherever it stands. The
name `BENCH_REQUEST_LIMITS` anywhere in the section in another form is
refused.

When the section holds no such line, the driver joins the addenda's lines,
headings included, and refuses them (its `HADD` check) when "limit" and a
number of seconds written "N s" stand between the same two dots, either way
round and in any case, or when they say "a hang: N" or "unanswered within
N". The check is narrow, and it is not a guard against stating a limit in
prose:

- any dot ends the stretch, a file name's or a decimal's included, so "The
  limit in `bench/run_d.sh` becomes 150 s." passes it, and the run keeps the
  registered limit;
- a heading has no dot, and a question mark does not end the stretch, so
  "limit" in a heading or a question reaches the sentence after it;
- "limit" is matched inside a word ("limits", "unlimited"), and "150s" or
  "150 seconds" is not a number of seconds to it.

So an addendum gives a limit as the backticked line or not at all, and keeps
the word "limit" out of its prose. Phase G's addenda are checked the same
way, without the "unanswered within N" form.
