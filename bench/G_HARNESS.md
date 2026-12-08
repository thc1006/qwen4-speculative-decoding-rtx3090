# Phase G: what the harness must do

The changes PREREGISTRATION.md's Phase G needs, written with the registration
and before any of them. Line numbers were read at 126df83 and may have moved;
read the code again before editing.
Revised 2026-12-08 with the registration (its "Revision of 2026-12-08"):
Phase G runs at stock clocks, both clock offsets at 0 for the whole run, and
at the default `-ub`; the `-ub 128` items are dropped and the driver gains
the offset zeroing (bench/run_d.sh, item 7).

Two rules hold throughout: every existing run (A to F) must start with a
byte-identical argv and request list after the change (a test pins it), and
every new guard gets a mutation in `tests/mutate.py` that the suite kills.

## The memory fallback

Added 2026-12-08, after the load pilot failed the memory margin. At `G_CTX`
122880 or 114688 every reader takes the fallback's own files: the manifest
`bench/g_prompts_manifest_<ctx>.json` and the prompt files in
`bench/g_build/prompts_<ctx>/`, written by `python3 bench/g_prompts.py
manifest --ctx <ctx>` and `build --ctx <ctx>`. Its levels are 1,024, 16,384,
65,536 and the top level 1,024 under `-c` (121,856 or 113,664); the 24
prompts below the top are the registered manifest's entry for entry, which
`check`, `build` and `manifest --ctx` compare. The registered manifest and
`bench/g_build/prompts/` are left as they are. The runner
(`g_manifest_name`, `g_prompts_dirname`), `bench/g_control.py`,
`analysis/g_report.py` (`manifest_path`, `prompt_dir`, `read_manifest`),
`analysis/g_more.py` and `analysis/g_predictions.py --ctx` read the top level
from that manifest; the report reads the predictions of that context from
`analysis/g_predictions_output_<ctx>.md`. The driver's preflight runs
`python3 bench/g_prompts.py check --offline --ctx <ctx>`, so the operator
places `bench/g_build/prompts_<ctx>/` beside `bench/g_build/prompts/`.

## bench/retest_runner.py

1. **Long prompts from the built files (`BENCH_PROMPTS=longctx`).** Add
   `longctx` to `PROMPT_SETS`. It reads `bench/g_prompts_manifest.json`,
   refuses unless the manifest's sha256 equals `BENCH_PROMPT_MANIFEST_SHA`
   (set by the driver from PREREGISTRATION.md) and every prompt file in
   `bench/g_build/prompts/` has the manifest's `file_sha256`, and builds the
   32 requests in the registered order: documents b1 c1 b2 c2 b3 c3 b4 c4
   (the books and the code documents in `bench/g_sources.json`'s order),
   Williams rows 0 2 1 3 2 0 3 1 over the levels. The top level follows
   `BENCH_CTX` (131072 -> 130048, 122880 -> 121856, 114688 -> 113664; any
   other value refuses; a fallback level needs its prompts in the manifest).
   Each prompt carries `tag` (`g_<doc>_<level>`), `doc`, `level`,
   `expected_tokens` (the manifest's `n_tokens.on`) and `limit_s`. The file's
   `system` and `user` are sent as they are; no `chat_template_kwargs`.
   `prompt_set_sha256()` must cover the manifest. The pilot list
   (`BENCH_PILOT_SET=g1`): b1 at 1,024, 16,384, 65,536 and 130,048, c1 and b2
   at 130,048, b1 at 16,384 again, tags of the repeat suffixed `_r2`. The
   load pilot's cut to `LOAD_PILOT_PROMPTS` (2,
   `bench/retest_runner.py:579-581`) does not apply to this list.
2. **Target K/V type (`BENCH_KV=q8_0|f16`, default q8_0).** Replace the
   literal `q8_0` pair in `COMMON_ARGS_PINNED` with the variable; do not use
   the `--kv-fp16` sentinel, which drops the flags so the argv no longer
   states f16.
3. **`-ub`: nothing.** Phase G runs at the default `-ub`, as every run so
   far, so no `BENCH_UB` variable is added (the first plan's `-ub 128` is
   dropped). The argv check (bench/run_d.sh, item 4) refuses a `-ub` or `-b`
   in any g1 arm's argv.
4. **Per-request limits and the hang (`BENCH_REQUEST_LIMITS`).** `chat()`
   takes the request's limit instead of the fixed 900 s (default 900 when
   unset; under `BENCH_LOAD_PILOT=on` always 900, while `within_limit` records
   the limit `BENCH_REQUEST_LIMITS` gives). For g1:
   `1024:120,16384:120,65536:180,<top>:300`, or the values the pilot's
   addendum registers. A timeout while `proc.poll() is None` is a hang: stop
   the server, run the crash gate, write `HANG.json` (arm, rep, tag, attempt,
   instance, limit, seconds since the request began and since the server was
   ready) and exit 4. A connection error, an HTTP error or a dead server is a
   crash, not a hang, a timeout whose server has died included. A warm-up
   unanswered while its server lives is a hang too. In a load pilot the hung
   instance's log is read and scrubbed as any other instance's, and
   `HANG.json`, which the driver copies to `STOPPED.txt` and its console,
   leaves out the two times; so does the log of an instance a stopped driver
   or a TERM ends.
5. **Request-level resume (`BENCH_RESUME=on`).** `run_arm` and the
   one-at-a-time loop of `run_prompt_set` become a loop over server instances:
   instance k logs to `server_logs/<arm>__rep<b>__s<k>.log`; each instance's
   pid, argv, log, identity checks, library hashes, mapped objects, ready time
   and warm-up result go in a `servers` list. On a crash (request failure,
   warm-up failure, not ready within 300 s): record a crash entry, stop the
   server, run the crash gate (a failure still writes `CRASH_GATE_FAILED` and
   exits 3), start instance k+1, warm up, send the same request again; after
   its second crash in the invocation mark it `left_for_retry` and go on with
   the next request on a new instance; after the arm-run's fifth crash in the
   invocation mark its unsent requests `left_for_retry` and go on with the
   next arm-run (the square is one invocation, so a cap per invocation would
   end it). Instances are numbered from 1 within each arm-run in each
   invocation, so a retry invocation's first server is instance 1. Under
   `BENCH_RESUME=on` the crash gate at the end of a crashed arm-run
   (`bench/retest_runner.py`, after `res.get("crashed")`) is not run again,
   since every crash already ran it. Under `BENCH_LOAD_PILOT=on` a request
   gets four attempts, no arm-run has a crash limit, and nothing is left for
   retry; if all four attempts of a request end in crashes, at least one of
   them a load failure (not ready within 300 s, or exiting before ready, with
   no allocation-failure line and no Xid 109 against the server), the
   invocation stops: it writes `LOAD_STOPPED.json` (arm, tag, each attempt's
   class and error), no end marker, and exits 5. Every row gets
   `server_instance`, `server_pid`, `attempt` and `since_ready_s` (seconds
   from the server's ready time to the request's send). `crashed` becomes a
   list; `validate_run` and `analysis/d_report.py`'s readers accept the list
   only under `BENCH_RESUME=on`.
6. **Crash class.** Each crash entry holds the kernel log's Xid lines while
   its server ran (those naming its pid, and any naming no pid), the server
   log's last batch start for the request, whether a `created context
   checkpoint` line with `n_tokens = n - 4` exists for it, and the class: P
   (Xid 109 and no other Xid, no such line), D (Xid 109 and no other Xid,
   the line present) or O (anything else). `n_gen =` lines are not used:
   they first appear hundreds of tokens into decoding, or never. The kernel
   log is read after the server is stopped; a crash whose kernel log cannot
   be read is marked so, and the report classes it O in an MTP arm and
   leaves it out of the baseline's count. The server must run at `-lv 4` or
   above, where the checkpoint line is printed.
7. **Per-instance statistics.** `log_request_counts` needs the warm-up's
   count per server: call it per instance log with `n_warm = 1` and that
   instance's answered rows. A crashed attempt leaves no statistics line and
   is not counted.
8. **Per-request log facts.** Split each instance's log by task and keep per
   row: the batch starts (`cached n_tokens = k`), the checkpoints, whether a
   `Drafts may degrade` line falls inside it, `timings.prompt_n`,
   `usage.prompt_tokens` and the expected count; per server `n_ubatch` and
   `n_ctx_seq` of both contexts. These are counts, kept in the pilot too.
   The expected batch starts are 0, 24, every 2,048 after 24 below n - 516,
   n - 516 and n - 4, and the expected `n_ubatch` is 512: both computed from
   the manifest's `server_model`, never typed.
9. **Williams for odd n.** `williams_square` refuses odd n. For odd n return
   the n rows and their reversals (2n rows), then shuffle; `build_schedule`
   requires `BENCH_REPEATS = 2n`; `is_carryover_balanced` accepts each
   ordered pair adjacent twice.
10. **Retry invocations by request.** `BENCH_ONLY_TAGS=<tags>` limits the
    list to those tags in registered order, and `BENCH_BLOCK=<b>` labels the
    record with the block it fills. Refuse a tag not in the manifest.
11. **Load pilot.** The pilot row gains `prompt_n`, `usage_prompt_tokens`,
    `expected_tokens`, `prompt_ms`, `batch_starts`, `checkpoints`,
    `degrade_lines`, `within_limit`, `attempt`, `server_instance` and
    `n_reasoning_chars`; `prompt_ms` is the one time kept. `predicted_ms`, the
    request's wall time and every timing line of the log are removed:
    `prompt processing, n_tokens = ...` and `n_gen = ..., tg = ...` lines
    included, each pinned by a test on a fixture. Record the peak sampler's
    interval.
12. **`arm_problems`**: for `BENCH_PROMPTS=longctx` require `BENCH_KV=f16`,
    `BENCH_CTX` in {131072, 122880, 114688}, `BENCH_RESUME=on`, one slot,
    and no `-ub` or `-b` in `BENCH_SERVER_EXTRA`.
13. **The crash gate in the zeroed state.** `BENCH_CRASH_GATE` is set by the
    driver after it zeroes the offsets, to
    `bash bench/gpu_state.sh --expect-zeroed GMAX,MMAX` (item 7 below). For
    `BENCH_PROMPTS=longctx` the runner refuses a gate that is not the zeroed
    form, as `bench/prefill_replay.py` refuses a gate that does not match its
    mode, and records the gate and `offsets_zeroed` in each row's record.
14. **The driver is alive.** The driver passes `BENCH_DRIVER_PID=$$` with the
    zeroed gate (item 7 below), and for `BENCH_PROMPTS=longctx` the runner
    refuses to start without it; when it is set, the runner checks before each
    request, warm-ups included, that the driver's pid exists and is not a
    zombie, as `bench/prefill_replay.py` does (`check_driver`, line 747), and
    stops if not, so that a driver killed outright does not leave it running
    at 0 for hours; a test kills the driver and finds the runner stopped
    before its next request.

## bench/run_d.sh

1. **`D_RUN=g1`**: `SEED=20261215`,
   `ARMS=baseline,spec-mtpe-n1,spec-mtpe-n2`, `REPEATS=6`, and
   `BENCH_PROMPTS=longctx BENCH_CTX=$G_CTX BENCH_KV=f16 BENCH_RESUME=on
   BENCH_REQUEST_LIMITS=... BENCH_PROMPT_MANIFEST_SHA=...`, and no `-ub`.
   `G_CTX` defaults to 131072 and may be 122880 or 114688 only once the
   fallback's addendum is in PREREGISTRATION.md (grep its line, as the model
   hashes are grepped). The manifest's sha256 and the limits are read from
   PREREGISTRATION.md, never from the environment. The limits are read from
   Phase G's section alone (from `## Phase G:` to the next `## ` heading, its
   `### ` addenda included): the registration's "a hang: ..." sentence, or,
   once the pilot's addendum changes them, a line of the form
   `` `BENCH_REQUEST_LIMITS=1024:S,16384:S,65536:S,TOP:S` ``, backticked, the
   last such line counting; `analysis/g_predictions.py --pp` prints that
   line. A mention of `BENCH_REQUEST_LIMITS` in any other form, or an
   addendum giving limits in seconds without that line, is refused.
2. **`D_PILOT=load-g1`**: `OUT=results/pilot/gload_<stamp>`, the three arms
   with `BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on
   BENCH_PILOT_SET=g1` and g1's environment; under `BENCH_LOAD_PILOT=on`
   every request's timeout is 900 s whatever `BENCH_REQUEST_LIMITS` holds,
   and `within_limit` records whether it was answered within the limit that
   variable gives (tests pin both), then `python3
   bench/g_control.py` on it. `pilot_flatten` and the no-samplers rule apply
   unchanged.
3. **g1 needs a passing control**, as e1 and f1 do: the newest
   `results/pilot/gload_*` or `G_PILOT`, `bench/g_control.py --require <dir>
   --commit <HEAD> --ctx $G_CTX`, tracked files unmodified. The pilot's
   commit is HEAD, or an ancestor of HEAD whose tree differs from HEAD's in
   PREREGISTRATION.md alone: the pilot's addendum (limits, cost) is committed
   after the pilot and before the run. The pilot's record
   (`results/pilot/gload_*`) is committed after the run, not before it: the
   control accepts nothing but PREREGISTRATION.md changed between the pilot's
   commit and the run's. The pass line, which env.txt keeps as
   `positive control: pass <dir> pilot commit <X> run commit <HEAD>`, names
   both; analysis/g_report.py applies the same rule to it.
4. **Preflight**: add `tests.test_phase_g` to the unit-test line;
   `bench/d_argv_check.py` must require `-c $G_CTX -ctk f16 -ctv f16` and no
   `-ub` or `-b` for g1's arms and keep every other run's argv as it is; run
   `python3 bench/g_prompts.py check --offline` before the run's directory is
   made, and refuse if it fails. `bench/g_build/` is gitignored: the operator
   places `bench/g_build/sources/` and `bench/g_build/prompts/` before the
   preflight (copies at `~/dev/qwen4-phase-g-sources`, with their sha256
   lists), or the check fails.
5. **Hang stops the run**: a runner exit of 4 or a `HANG.json` calls `die
   "hang: ..."`, which writes `STOPPED.txt`. A runner exit of 5 or a
   `LOAD_STOPPED.json` calls `die "load failure: ..."` the same way; checked
   before the end markers, since a stopped pilot writes neither.
6. **Retry rounds by request**: one invocation per (arm, rep, tags) line from
   `analysis/g_report.py --retries N`, with `BENCH_ARMS=$arm BENCH_REPEATS=1
   BENCH_ORDER=cyclic BENCH_ONLY_TAGS=$tags BENCH_BLOCK=$rep`; two rounds for
   every arm; `retries_ran` checks those directories.
7. **Stock clocks for g1 and load-g1.** For `D_RUN=g1` and `D_PILOT=load-g1`
   the driver sets both clock offsets to 0 for the whole invocation and puts
   them back afterwards; every other run keeps `bench/gpu_state.sh --expect`
   and never calls `nvidia-settings -a`. Reuse the reviewed code of
   `bench/run_replay.sh --zero-offsets` (on main since PR #29;
   `docs/xid_replay.md`, "Zeroed clock offsets"): `offsets_now`,
   `set_offsets`, `restore_offsets`, `offsets_record`, `MANUAL_RESTORE`,
   `STATE_EXPECT` and `STATE_DESC` in `expect_state`, and the cleanup's order.
   Better moved into one file both drivers source than copied, with
   `tests.test_prefill_replay` and its mutations passing unchanged. In order:
   - in the preflight, before the run's directory is made: `nvidia-settings`
     on :0, through the same `sudo -n` as the set and the restore, reads 100
     and 800, and `bench/gpu_state.sh --expect` passes; otherwise refuse with
     nothing changed (so a run after a SIGKILL, offsets left at 0, refuses);
   - once armed, before the samplers or any server: `OFFSETS_SET=1` before
     the call that sets 0 and 0, so an interrupt during it still restores;
     both read back as 0 and 0; `clocks.max.graphics` and
     `clocks.max.memory` recorded as GMAX,MMAX (numbers, not above 2220 and
     10151); `bench/gpu_state.sh --expect-zeroed GMAX,MMAX` passes. Any
     failure dies, and the trap restores;
   - from then on every check of the card is the zeroed one: the end check,
     the check after each `run_square`, and `BENCH_CRASH_GATE`, which for
     these two runs is passed after the zeroing together with
     `BENCH_DRIVER_PID=$$` (item 14 above), on the runner's `env -i` line
     (`bench/run_d.sh` builds `RUNNER_ENV` before the zeroing, so a later
     export would not reach the runner; `run_replay.sh` passes
     `REPLAY_LOCK_PID=$$` the same way), not with the rest of the runner's
     environment (`bench/run_d.sh:111` today); the message after a failed gate
     names the zeroed check;
   - the EXIT trap, on every way out but SIGKILL: stop the runner's session
     where it is (SIGSTOP), and this run's llama-servers, each in a session
     of its own (a process named llama-server whose environment holds
     `BENCH_OUT` under the run's directory, never the name alone), then
     `restore_offsets` (100 and 800, read back, up to three tries 2 s apart,
     then `bench/gpu_state.sh --expect`), then stop the runner, its server and
     the samplers as now. A failed restore prints the WARNING block, writes
     `OFFSETS_NOT_RESTORED` with the reason and the command to run by hand,
     removes `RUN_COMPLETE` and exits 3;
   - signals as in `run_replay.sh`: HUP handled (129) beside INT and TERM;
     SIGPIPE handled by `on_signal SIGPIPE 141`, a handler, not an ignore,
     so children keep the default; `die` and `on_signal` start with
     `trap '' PIPE` and the cleanup ignores PIPE, so a dead `tee` neither
     kills the cleanup nor skips the restore;
   - `env.txt` gets an `offsets_zeroed:` line and the gate's command, and
     `offsets.txt` records each step. Under `D_PILOT=load-g1` no line the
     zeroing writes carries a clock time (the run's start time or none), since
     those times would give the pilot's duration, which `pilot_flatten`'s
     rule keeps out;
   - g1's retry rounds run in the same invocation, so in the same state; a
     rerun after a hang or a stopped pilot is a new invocation and zeroes
     again.

## New files

- `bench/g_control.py`: the pilot's checks (every request answered within four
  attempts and 900 s, except one whose four attempts all ended in P or O
  crashes without stopping the pilot as a load failure; every arm answered at
  least once at each level; an allocation failure in a server's log is a
  failed margin; a load that fails without one is a crash; a request whose
  four attempts all end in crashes, at least one of them a load failure (no
  allocation-failure line, no Xid 109 against the server), stops the pilot,
  and `--require` refuses a pilot that stopped; a pilot hang stops it;
  `prompt_n` and `usage.prompt_tokens` equal the manifest, the repeat
  included; both contexts `n_ubatch = 512` and `n_ctx_seq` equal to `-c`,
  target `K (f16)`; no `Drafts may degrade`; batch starts 0, 24, every 2,048
  after 24 below n - 516, n - 516, n - 4; each arm's peak at least 512 MiB
  under 24,123; the pilot ran zeroed: `offsets.txt` shows the offsets read
  back as 0 and 0 and restored at the end, every gate and check was the
  zeroed one, and there is no `OFFSETS_NOT_RESTORED`). Writes `pp.json`,
  {arm: {level: [prompt seconds, ...]}}, for
  `analysis/g_predictions.py --pp`. `--require` for the driver.
- `analysis/g_report.py`: the per-level estimator (Phase A's document and
  block terms, Welch-Satterthwaite), d and e, the four families, the placebo
  gate on e (d described; a document needs two of three pairs, a level six
  documents), the positive control, the crash classes and the crash rule's
  exact test weighted by prompt tokens sent (a crashed attempt counts its
  whole prompt, a crash before the attempt's request was sent none), the
  described P-crash comparison with the same weighting, which failing verdicts
  rest only on crashes whose kernel log could not be read, the four
  sensitivity analyses (the 60 s window on `since_ready_s`, every instance
  except instance 1 of an arm-run in the square; a level an analysis leaves
  unjudged reported as not reached), the decision, prediction scoring, and
  `--retries N`.
- `analysis/g_more.py`: step split by level (drafting from the statistics
  line's `dur`, differenced per instance), rho_draft and rho_rest, clocks and
  power in decode windows and in the 10 s before each request, prompt time by
  arm and level, the copy measure and think tokens (counted with
  `bench/g_prompts.py`'s tokenizer, no GPU), answers against
  `bench/g_sources.json`, rate against requests since a restart, and the
  maximum clocks `offsets.txt` recorded when the offsets were zeroed.
- `tests/test_phase_g.py`, with `tests/fake_llama_server.py` extended to
  crash at request k (with and without the n - 4 checkpoint line before
  it), hang at
  request k, and write `cached n_tokens`, checkpoint, `n_ubatch`, `n_gen`
  and `Drafts may degrade` lines:
  - manifest: a changed byte in a prompt file refuses; a changed manifest
    refuses;
  - argv: g1's arms carry `-c 131072 -ctk f16 -ctv f16` and no `-ub` or
    `-b`, and an argv with `-ub 128` is refused; A to F unchanged byte for
    byte;
  - resume: no crash (one instance); crash once at k (instance 2, attempt 2,
    rows complete); crash twice at k (`left_for_retry`, continues at k+1 on
    instance 3); five crashes in one arm-run (its rest left for retry, the
    next arm-run starts on instance 1); a failing crash gate still exits 3;
  - hang: a server that does not answer within the limit gives `HANG.json`
    and exit 4, and the driver stops;
  - crash class: P, D and O fixtures, an Xid 109 beside an Xid 13 reading
    as O, an `n_gen =` line without the checkpoint line still reading as P,
    and the location (prefill, after n - 4);
  - crash rule: 5 own crashes against 0 fails an arm and 4 does not; P
    crashes in any number fail none; unequal prompt tokens sent move the
    share; a crash with an unreadable kernel log reads as O in an MTP arm and
    is left out of the baseline's count;
  - pilot: a request with four P-crashed attempts, or four O-crashed attempts
    none of which is a load failure, does not fail it and five crashes in one
    arm-run do not end that arm-run; an `out of memory` line fails the margin
    and a load failure without one does not; four such load failures with no
    Xid 109, or one and three other crashes, stop it; an arm with no answer at
    a level fails it; and four P crashes do not; a pilot request past 900 s
    stops it; a stopped pilot exits 5 and `run_d.sh` dies with `STOPPED.txt`;
    the pilot's timeout is 900 s whatever g1's environment holds, and
    `within_limit` follows the registered limit;
  - placebo thresholds: a document with one complete pair is left out, a
    level with five documents gets no verdicts;
      - sensitivity: the 60 s window drops a restarted instance's early requests
    and a retry invocation's first instance's, and none of instance 1's in
    the square; the retry-round analysis drops only
    retry rows;
  - detectors both ways: a reused prefix (`prompt_n` short) and not; a batch
    start off the computed ones and not; a `Drafts may degrade` line inside a
    request and only outside it; `n_ubatch = 128` (fires) and 512 (does
    not);
  - odd Williams: three arms, six rows, each ordered pair twice;
  - estimator: synthetic data with a planted interaction (found) and none
    (not found); the placebo e with a block drift that differs by level
    (fails), with a uniform block drift (passes, it cancels) and with none
    (passes);
  - pilot scrub: `prompt processing`, `n_gen` and `predicted_ms` removed,
    `prompt_ms` kept; no clock time in the pilot's `offsets.txt`.
  - stock clocks (bench/run_d.sh, item 7), driving `bench/run_d.sh` with
    `D_RUN=g1` and `D_PILOT=load-g1` under the stub `sudo`, `nvidia-settings`
    and `nvidia-smi` of `tests.test_prefill_replay`'s `TheZeroedOffsets`, each
    of its cases carried over: a run is zeroed, its crash gate is
    `--expect-zeroed` and the offsets are restored; a booted `--expect` gate
    would have stopped it; a runner that fails mid-run, a signal (INT, TERM,
    HUP) and an interrupt during the set all restore; the runner is stopped
    before the restore and ended after it; a set that fails, a read-back that
    is not 0 0, and a half-zeroed set restore and start nothing; a restore
    that fails three times, a read-back that is not 100 800, a half-restored
    restore, a command that fails although the offsets read back, and a card
    state wrong after the restore each exit 3 with `OFFSETS_NOT_RESTORED` and
    no `RUN_COMPLETE`; a stderr or stdout on a pipe without a reader still
    restores; nothing is changed unless 100 800 is read first; and a d, e or f
    run, or the load, load-e1 or load-f1 pilot, never calls `nvidia-settings
    -a`.
- `tests/mutate.py`: a mutation for each new guard (manifest hash, argv and no
  `-ub`, limit, resume caps, crash class, crash rule and its weighting, the
  unreadable-log rule, the pilot's attempts, limit and margin rules, the four
  detectors, odd Williams, placebo gate and thresholds, the sensitivity
  windows, pilot scrub, the driver-alive check and its refusal without
  `BENCH_DRIVER_PID`). For the driver's zeroing: the Z1 to Z4 mutations of
  `run_replay.sh --zero-offsets`, applied to `bench/run_d.sh` (or kept as they
  are if the code moves into a shared file both drivers source), and one for
  each step of item 7 that none of them covers: the mark before the set, the
  read-back of 0 0, the zeroed crash gate, the restore before the runner is
  stopped, the exit 3, and no clock time in the pilot's record.
