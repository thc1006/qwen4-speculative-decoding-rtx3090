# Phase I: what the harness must do

The changes PREREGISTRATION.md's Phase I needs ("What the harness must do"),
written after the registration and before any of them. Line numbers were read
at 0871a07 and will move; read the code again before editing.

Phase I is Phase H's harness on the #33778 build alone, with `max_tokens`
2048, three arms whose requests are streamed and one that is not. What it
reuses unchanged: the two builds' record and its checks (`bench/h_builds.py`,
the driver's `HZ` block), the h100 prompts, the offset zeroing and restore,
the resume by request (`run_arm_resume`), the crash classes, the hang, the
driver-pid check, the retry rounds by request, and `analysis/h_report.py`'s
server and row checks. Three rules hold throughout, as in G and H: every
earlier run (A to H) starts with a byte-identical argv and request list (a
test pins it), every earlier report and committed output stays byte-identical,
and every new guard gets a mutation in `tests/mutate.py` that the suite kills.

## What the server sends, read in the #33778 clone at 5ad48a079

The registration's account ("What a streamed response carries") was read
again before the reader was written. It holds, with these details, which the
reader and the fake streaming server follow:

- The first result of a stream is a begin marker that sends the headers and
  no event (`tools/server/server-context.cpp` 4302-4309; `to_json` returns
  null, `server-task.cpp` 1040, and the handler sends headers alone,
  `server-context.cpp` 5452-5453). An error as the first result is not an
  event: the reply is an HTTP error status with a JSON body (5439-5442). The reader treats a
  status other than 200 as an error event: not answered.
- A partial result's chunks are a role chunk on the first token
  (`server-task.cpp` 1145-1150), then one chunk per diff, at most one for the
  reasoning and one for the answer (`common/chat.cpp` 244-261: no tool calls
  are asked for), and `timings` on the last of them (1156-1168). A first token
  whose text makes no diff leaves the role chunk alone, and it then carries the
  `timings`. A token whose text a stop string's partial match holds back still
  makes a result (`process_token`, `server-context.cpp` 2133-2177), which
  makes no chunk (`!deltas.empty()`, `server-task.cpp` 1156); a token ending
  inside a multibyte character makes no result (`server-context.cpp` 2145,
  2172-2176).
- The final result's chunks (`server-task.cpp` 454-518) are the held text's
  diffs (again at most one a field), a `finish_reason` chunk with an empty
  delta, and with `include_usage` the usage chunk with empty `choices`, which
  alone carries the final `timings` (494-510; without `include_usage` they go
  on the `finish_reason` chunk). `include_usage` and `timings_per_token`
  default to false (`server-task.h` 79, 102).
- An error during the stream is `data: {"error": {...}}` and the stream ends
  without `data: [DONE]` (`server-context.cpp` 5537-5542, 5559-5565); a ping
  is `:` and a blank line (5523-5528).
- What the client cannot see: which token a chunk belongs to. Chunks carry no
  token index, and `created` is in whole seconds. "A chunk followed by one
  that carries the same token's timings" is therefore checked as a chunk
  immediately followed by a chunk that carries `timings`, which is what one
  result's chunks look like; "the same token's" is not testable by a client.

## bench/i_stream.py (new)

1. **One reader of a stream**, shared by the runner, the pilot's control and
   the report, Python 3 standard library only:
   - `read_events(lines)`: the lines of one response, each with its receive
     time, as server-sent events. A line starting with `:` is a comment
     (counted, `pings`); a blank line separates events; `data: [DONE]` ends
     the stream and nothing after it is read; `data: <JSON>` with an `error`
     key is an error event and ends it; any other line, or JSON that does not
     parse, is a problem.
   - `check(chunks)`: the registration's "Rules" for a stream read to its end,
     each breach a problem naming chunk indices and counter names, never a
     time: the last three events are a `finish_reason` chunk without usage or
     `timings`, the usage chunk with empty `choices`, the usage and the final
     `timings`, and `[DONE]`; exactly one of each; no error event; every chunk
     that carries `timings` has `predicted_n` and `predicted_ms`;
     `draft_n` and `draft_n_accepted` both or neither in a chunk, and once
     present present in every later chunk with `timings` (any arm: a
     baseline's never are, and its control checks that); no counter falls
     from one chunk with `timings` to the next, the final `timings` included,
     absent draft counters read as 0; a chunk without `timings` is the role
     chunk (the first data chunk, and only there), or immediately followed by
     a chunk with `timings`, or a closing chunk: after the last partial chunk
     with `timings` and before the `finish_reason` chunk, at most one with
     reasoning text and then at most one with answer text; and the final
     `predicted_n` equals the usage's `completion_tokens`.
   - `steps(chunks)`: the end of every step, the last chunk with `timings` for
     each `predicted_ms` (the final `timings` included, so a step whose last
     tokens were held ends at the final chunk), as `[predicted_n,
     predicted_ms, draft_n, draft_n_accepted, receive time in ms]`.
   - `tokens_without_chunk`: from the rise in `predicted_n` between
     consecutive partial chunks with `timings`, each rise less one, the first
     chunk's `predicted_n` less one, and the rise from the last partial chunk
     to the final `timings` (none of those tokens has a chunk of its own).
   - `windows(steps, final_n)`: windows 1 to 3 end at tokens 512, 1,024 and
     2,048. A window's end is the first step end whose `predicted_n` reaches
     its last token (the same step as the first chunk that reaches it, since
     the chunks of a step share `predicted_ms`); window 3 ends at the final
     `timings`; a response has a window when its final `predicted_n` reaches
     the window's last token, and window 1 of a shorter response is the
     whole response (`whole`). Each window keeps its end, `late_by` (its
     `predicted_n` less the window's last token; none for window 3 and a
     whole response), its rate (window 1: `predicted_n / predicted_ms` at
     its end; later: the rises since the previous window's end), and tokens a
     step (window 1: (n - 1) / (n - 1 - accepted); later: the rise in n over
     the rise in n less the rise in accepted). A window whose rise in n or in
     time is not positive is `placed: false` and has no rate.
   - `text(chunks)`: the reasoning and answer rebuilt from the deltas.
   Tests (`tests/test_i_stream.py`), on streams `tests/fake_stream.py` builds
   by the server's rules: a clean stream of each arm (no draft, depth 1, depth
   2) passes; each breach above, at the first, a middle and the last chunk,
   and for falling counters each counter in both directions (a fall refused,
   a rise and an equal pair passed), is refused; a ping anywhere is skipped;
   an error event and a stream cut before `[DONE]` are not answered; a held
   token leaves the window's end at the step's last chunk with `timings`, and
   a step whose every token is held places the end late; the window ends of
   a baseline (one token a step) and of each depth; responses of 511, 512,
   513, 1,023, 1,024, 2,047 and 2,048 tokens; tokens without a chunk; the
   text rebuilt across a token that ends the reasoning and starts the answer.
   Mutations: each rule narrowed or dropped; each counter left out of the
   fall check; the step end taken as the first chunk of a step; the window
   end taken as the first chunk reaching it; window 1's rate taken from 0
   for a later window; `late_by` from the wrong token; tokens without a chunk
   counting the final rise as one less.

## bench/retest_runner.py

2. **`BENCH_STREAM=on` and `BENCH_NOSTREAM_SUFFIX`** (beside `ALT_SERVER`,
   1198-1214). Streaming is Phase I's alone: refused unless
   `BENCH_PROMPTS=h100`, `BENCH_MAX_TOKENS=2048`, `BENCH_LOGPROBS=off`; the
   suffix only with `BENCH_STREAM=on`, held to what an arm name may contain
   and not ending like another suffix. It is the outermost of the five,
   `<base>[HARDCAP][-c<N>][PIN][BIN][NOSTREAM]`, resolved first in
   `parse_arm` (1216): such an arm runs its name's server, same argv, with
   requests not streamed. `parse_arm`'s dict gains `streamed` only under
   `BENCH_STREAM=on`, so every earlier manifest's `arm_names` is unchanged.
   Tests: the four i1 arms resolve, the two depth-2 arms with the same argv;
   the suffix and the variable refused outside Phase I; h1's arm names and
   manifests unchanged.
3. **The request body** (`chat`, 2339-2431). Under `BENCH_STREAM=on` every
   request gets `"timings_per_token": true`, and a streamed arm's
   `"stream": true` and `"stream_options": {"include_usage": true}`; the
   non-streamed arm's body is the streamed one's with `"stream": false` and
   without `stream_options`. Without it the body is byte for byte today's.
   Tests: the bodies the fake server received, per arm; A to H's request
   lists unchanged (`TheArgv` of tests/test_phase_h.py and its kin).
4. **The streamed request** (`chat_stream`, new, beside `chat`): sent with
   `http.client` so that the socket's timeout can be set to what is left of
   the request's limit before each read; answered at `data: [DONE]`, after
   which nothing more is read; a request not answered within the limit raises
   `TimeoutError` whether or not pings arrived, and `run_arm_resume`'s hang
   rule applies (3600-3605). An error event, a status other than 200, or a
   connection that closes (or fails) before `[DONE]` raises `StreamBroken`
   with what was read. Each data line's receive time is taken on
   `time.perf_counter()` as it is read; the client stays on the vCPUs the
   driver gives it (8 to 10), recorded in the manifest (`client_cpus`).
   Tests: against the fake streaming server (item 15): a clean stream of each
   arm; pings before and during the response; a stream that sends nothing
   past the limit while pinging is a hang (`HANG.json`, exit 4); a response
   within the limit is not; an error event and a cut stream while the server
   lives.
5. **What a streamed row records** (the row `chat` returns today, 2385-2431,
   with the final `timings` in its usual fields, so that the whole-response
   rate is Phase H's): `streamed`, and `stream` with `answered`, `error`,
   `problems`, `chunks_timed`, `chunks_untimed`, `pings`, `role_chunk`,
   `tokens_without_chunk`, `closing` (the `finish_reason`, and the usage and
   final `timings` as received), `steps` and `windows` (item 1); the text
   rebuilt. `stream_ok` is answered with no problem. The records of a run with
   `BENCH_STREAM=on` write each `steps` list on one line (`record_json`):
   with indent 2 a run's steps would take some hundreds of MB.
6. **The answered and hang rules** (`run_arm_resume`, 3596-3622). A
   `StreamBroken` waits up to `BENCH_STREAM_EXIT_WAIT_S` (5 s) for the server
   to exit: if it has, the attempt is a crash, classed as today; if it lives,
   the attempt is a row that does not count (`stream_ok` false, its
   `stream.error`), the next request goes to the same server, and the report
   sends it again in the retry rounds. A stream read to `[DONE]` that breaks
   "Rules" is a row that does not count. `validate_resume_run` (3796) names
   both. Tests: each of the two, alive and dead, in two blocks and at a middle
   request; the crash class of a stream cut by a dying server; the row
   pairing with the log's request segments after a non-counted row.
7. **The load pilot's row** (`g_pilot_row`, 3766; `G_PILOT_ROW`, 3297): a
   streamed row keeps `streamed`, `stream_ok`, `stream_answered`,
   `stream_error`, `stream_problems`, `chunks_timed`, `chunks_untimed`,
   `tokens_without_chunk`, `n_steps`, `text_sha256`, and per window
   `reached`, `placed`, `whole`, `end_n` and `late_by`: counts and outcomes,
   no time, no rate, no ping count. Tests: every key a pilot row keeps,
   against the list; no number in the record equals a time or rate the fake
   server sent.
8. **Phase I's settings** (`i_problems`, beside `h_problems`, 3948):
   `BENCH_STREAM=on` with `BENCH_NOSTREAM_SUFFIX=-nostream`, every arm on the
   alternate build, h100's settings, `max_tokens` 2048, thinking on, no
   logprobs, `cache_prompt` off. The manifest records `stream`,
   `nostream_suffix`, `arm_streamed`, `request_body` (the fields every request
   adds) and `client_cpus`, only under `BENCH_STREAM=on`.

## bench/run_d.sh

9. **`D_RUN=i1` and `D_PILOT=load-i1`** (`PILOT` case 62-63, `RUN` case
   66-93): `SEED=20261217`,
   `ARMS=baseline-pr33778,spec-mtpe-n1-pr33778,spec-mtpe-n2-pr33778,spec-mtpe-n2-pr33778-nostream`,
   `REPEATS=4`; `LOAD_I1` the same arms. The refusal messages name both.
10. **Phase I's section alone** (H's block, 157-206, made one block for the
    two phases, `PH=H` or `PH=I`): cut from `## Phase I:` to the next `## `
    heading, its `### ` addenda included; the hang's limit (the last
    backticked `BENCH_REQUEST_LIMITS=all:S`, else the registered sentence
    once; any other mention of the variable refused; an addendum giving a
    limit in seconds in another form refused, as `HADD` is); the prompt
    file's sha256 and the record's sha256, each exactly once. `RUN_ENV`
    adds `BENCH_MAX_TOKENS=2048 BENCH_STREAM=on
    BENCH_NOSTREAM_SUFFIX=-nostream`. Every later use of `HZ` (the builds,
    410-441; the prompts' check, 497-500; env.txt, 691-706) applies to i1 as
    to h1. Tests: h1 reads Phase H's section and i1 Phase I's (a line added
    to one changes nothing for the other); a second prompt-file pattern, or
    none, or a second record pattern in Phase I's section refused; the
    limit's three forms; the builds' checks for i1 and load-i1.
11. **The argv check** (578-581): `bench/d_argv_check.py --i1`, Phase A's
    argv on the arm's own binary, the `-nostream` suffix stripped by
    `analysis/d_report.py`, never by the runner.
12. **i1 needs a passing control** from load-i1 (645-654's pattern): the
    newest `results/pilot/iload_*` or `I_PILOT`, `bench/i_control.py
    --require <dir> --commit <HEAD>`, tracked files unmodified; env.txt's
    `positive control:` line.
13. **Retries by request**: `i_retry_round`, as `h_retry_round` (838-851),
    with `analysis/i_report.py --retries N` and h100's tags; the i1 branch
    beside h1's (866-871); `load-i1` beside `load-h1` (890-891). The
    preflight's whole-suite line stays as it is.

## bench/d_argv_check.py

14. **`--i1`** (beside `--h1`, 58-124): `BENCH_STREAM=on` required; the arm's
    `-nostream` stripped by `analysis/d_report.py`'s `split_stream`, then
    `h1_arm`. Test: the four arms pass; the non-streamed arm on the stock
    binary differs.

## tests/fake_stream.py and tests/fake_g_server.py

15. **A fake streaming server**, by the rules read above: `fake_stream.py`
    builds a stream from a plan (tokens, the arm's depth, steps of one to
    depth + 1 tokens with one `predicted_ms` each, `draft_n` absent until the
    first draft, the reasoning ending and the answer starting inside one
    token, held tokens, held text at the end) and encodes it as the server
    writes it; `fake_g_server.py` sends it chunked when the request has
    `"stream": true`, with timings only if the request asked for them and the
    usage chunk only if it asked for usage, and by rule: pings, an error
    event, a connection closed early, a counter that falls, a chunk without
    `timings` in the middle, a server that dies mid-stream.

## bench/i_control.py (new)

16. **The pilot's checks**, `bench/h_control.py`'s for the four arms on the
    #33778 build (each server's commit, the libraries' sha256, the MTP arms'
    `n_max`, `n_min`, `p_min` and `backend_sampling`, a baseline that drafted
    nothing, the memory margin, stock clocks, the registered manifest with
    `max_tokens` 2048 and the stream settings, both prompts answered, the
    first in the long set), and for each streamed row: `stream_ok`, no
    problem, and every window the response reaches placed. Kept without
    timings: the rows' keys against item 7's list. Recorded, not checked:
    whether the two depth-2 arms' texts are the same (`text_sha256`), the
    windows reached and the ends placed late. `--require` as Phase H's.
    Tests: a clean pilot passes; each check breached in each arm it applies
    to, at the first and the second prompt; a pilot row keeping a time fails.

## analysis/d_report.py

17. **The new names**: `split_stream` strips `-nostream` (outermost) before
    `split_build` (270), so `parse`, `stem`, `flags_of`, `argv_of`,
    `build_of`, `is_mtp` and `depth` read `spec-mtpe-n2-pr33778-nostream` as
    `spec-mtpe-n2` on the #33778 build; `RUNS["i1"]` (164) with its arms,
    seed and four blocks; `READ_ELSEWHERE["i1"]` (191). Tests: every i1 arm
    parses and gets Phase A's argv with its own binary; d1 to h1 read as
    before; `load` leaves i1 to its report.

## analysis/i_report.py (new)

18. **The reading**, as registered: the loader by request (`h_report`'s,
    with Phase I's manifest: four arms, four blocks, seed 20261217,
    `max_tokens` 2048, the stream settings, `client_cpus` 8 to 10, the prompt
    file and record from Phase I's section); a streamed row counts only with
    `stream_ok` and its windows recomputed from its steps; the left-out rule
    (32 tokens, length or stop); three of four blocks a prompt; at most ten
    of the 100 prompts and five of the long set's 51 out; window comparisons
    with at least 20 prompts. The long set is computed from Phase H's run as
    `analysis/i_predictions.py` computes it and must equal the list
    `analysis/i_predictions_output.md` prints. Families: the known negative
    (blocks only, 90 %, within 0.99 to 1.01); the positive control (97.5 %,
    eligibility above 1.01); question 1 over the 100 prompts and the long set
    (two-sided 90 %, upper bound against 0.98, both needed); question 2 at
    depths 1 and 2, windows 2 and 3, over the pairs that reached the window
    (98.75 %); question 3(a) Phase H's three verdicts at Phase H's levels on
    window 1 and (b) the difference from Phase H's six blocks, a prompt term
    and each run's block term (97.5 %). No verdict but the known negative's
    when it fails or is not judged; a comparison with an arm failing the
    crash rule (each MTP arm against the baseline) not judged. The decision
    and its defaults, the README's reasons, the six predictions scored with
    `round2`, the described items, `--retries N`.
    Tests: estimator on synthetic runs (a planted window effect found, none
    not found; a block missing; the thresholds at the limit and one past it,
    for the 100 prompts, the long set and the windows); every branch of the
    decision; every prediction hit, missed and not scored; the gates; the
    retry lists.

## tests/mutate.py

19. A mutation for each new guard: every stream rule, the windows, the hang
    and answered rules, the body fields, the suffix's resolution, the
    driver's section reads and branches, the control's checks, the report's
    thresholds, families, gates, decision branches and scoring. Each is
    applied by hand once and its test seen to fail by assertion.

## Written with stage 2

What the implementation settled that the items above left open, each with its
test and mutation in `tests/test_phase_i.py`, `tests/test_i_stream.py` and
`tests/mutate.py` (`I1` to `I18`):

- A chunk without `timings` "followed by one that carries the same token's
  timings" is checked as the server writes one result's two chunks: a chunk
  with reasoning text immediately followed by a chunk with answer text that
  carries `timings`. Two chunks of one field cannot be one result
  (`common/chat.cpp` 244-261), so a token's chunk that lost its `timings` in
  the middle of the reasoning or of the answer is refused, though the client
  cannot see which token a chunk belongs to.
- The closing chunks are at most one with reasoning text and then one with
  answer text, the final result's diffs.
- A status other than 200 (the server's reply to an error as the first
  result) is read as an error event: not answered.
- A stream broken on a live server is a row that does not count, kept in the
  arm-run's rows so that the rows still pair with the server log's requests;
  `validate_resume_run` names it, the run writes RUN_FAILED.json, and the
  report sends it again in the retry rounds, as a crash left for retry is.
- `analysis/i_report.py` refuses a long set computed from Phase H's run that
  is not the list `analysis/i_predictions_output.md` prints: no verdicts.
- Question 3(a)'s three verdicts "recur" when this run's window 1 gives Phase
  H's: depth 2 faster than no speculation (98.75 % lower bound above 1),
  eligible (that bound above 1.01), and depth 1 more than 2 % slower
  (one-sided 97.5 % upper bound below 0.98), Phase H's verdicts on the #33778
  build (`analysis/h_report_h1_20261209_021336.md`).
- Prediction 4 is scored on the two verdicts of question 1 (shown over the 100
  prompts, not over the long set); the rule's depth then also depends on
  eligibility, which prediction 2 scores.
- `bench/i_control.py` also checks that the pilot's first prompt is in the long
  set, as the registration says it is.
- The deadline has two layers, the check before each read and the socket's
  timeout set to what is left: a stream that keeps sending past its limit, or
  pings and then falls silent, is a hang at the limit, not at the next read's.
- After the review of cd678e2: a stream may have no role chunk (a first token
  that makes no result) and may close on a lone reasoning chunk; a server
  still running after the wait that then sends the next request no status is
  the broken request's crash (`found_by` names the request that found it), and
  that request is sent again unspent; every reason for no verdicts and every
  pilot check has its own test and mutation. The registration records these in
  Phase I's "Revision, 2026-12-09".
- After the recheck of d2151ca: a request that gets no status line after a
  broken stream on its server is a crash at once (the server is stopped), so a
  crash cannot drift past the broken request; it is moved back only to a
  stream that was not answered and only for a request with no part of its own
  in the server log. The fake server sends a streamed request's status line
  before prefill, as the server's begin result does.
- After the recheck of 21286cb: a crash moved back to a broken stream is that
  stream's sending, which its row already weighs, so `analysis/i_report.py`
  gives the crash no prompt tokens (`sent_once`) and the crash rule counts the
  sending once; the moved record takes its error and times from the broken
  request's sending and names the request that found it (`found_by`,
  `found_by_error`). The fake server's HTTP 500 comes before any prefill, and
  `status_500_bare` gives one with no line in the log.
- After the recheck of cfb194f: each request's part of the server log is
  known by the count of `new prompt` lines taken before it was sent
  (`LogParts`), not by position, so a request answered with an HTTP error
  before its part leaves no other request's part to its row; a crash is moved
  back only when the broken request has its own part and the next request
  none; a moved crash weighs no tokens only when its row counts some, and a
  row that counts none takes its prompt's count from the arm's answered
  requests, else other arms', as Phase H counts a crash of unknown count.

## The revision of 2026-12-12: the new file, depths 1 to 4

PREREGISTRATION.md's Phase I, "Revision, 2026-12-12, before any Phase I data:
new file, depths 3 and 4", replaces the design above but for the parts it names
as standing; its "What the harness must do" is the list below, written before
any of it is changed. Phase I's planning definitions are
`analysis/i2_predictions.py`'s and are imported, not restated: the arm names,
the levels, the rule over three alternatives and two sets (`rule`), the
decision with its file (`setting`), four of six blocks (`MIN_BLOCKS`).
Everything else above (the stream's reader, the bodies, the hang and answered
rules, the broken streams and moved crashes, the pilot rows without time)
stands and is not changed. Phases A to H and M start, request and report as
they did; a test pins each.

R1. **The six arms** (`bench/run_d.sh` i1 and `LOAD_I1`,
    `analysis/d_report.py`'s `RUNS["i1"]`): `baseline-pr33778-mtp1207`,
    `spec-mtpe-nN-pr33778-mtp1207` for N = 1 to 4, and
    `spec-mtpe-n2-pr33778-mtp1207-nostream`; seed 20261222, six blocks, one
    6 x 6 Williams square; the load pilot the same six arms.
R2. **Both suffixes in one name** (`bench/retest_runner.py`): under
    `BENCH_STREAM=on` the runner takes `BENCH_MODEL_SUFFIX` and
    `BENCH_ALT_MODEL` as well, `-nostream` outermost,
    `<base>[HARDCAP][-c<N>][PIN][BIN][MODEL][NOSTREAM]`; an arm's file
    (`arm_target`) and its stream (`arm_is_streamed`) come from its name. With
    both, every arm must load the new file (`i_problems`), and the requests
    send 2,048 tokens (Phase M's 512 holds only without streaming). Phase M's
    names (no `-nostream`) and the earlier Phase I names (no `-mtp1207`)
    resolve as before.
R3. **The driver** (`bench/run_d.sh`): i1 and load-i1 read the new file's
    path, sha256 and size from Phase I's section, once, as m1 reads them from
    Phase M's; the runner gets `BENCH_ALT_MODEL` and
    `BENCH_MODEL_SUFFIX=-mtp1207`; both files are hashed by
    `bench/m_models.py` after the load average and the quiet host are read
    and before the preflight's tests and any server, as for m1; env.txt
    records the new file's line and the check's lines.
R4. **A server that names another file**: the runner's identity check
    refuses a request whose server log does not name its arm's file or whose
    MTP draft context is not created against it (Phase M's, now under
    streaming too); the report's server check does the same, and any server
    log or draft context naming another file withholds every verdict.
R5. **The argv** (`bench/d_argv_check.py --i1`): Phase I's environment with
    the model suffix; each arm's argv is the report's (`-nostream` and
    `-mtp1207` stripped by `analysis/d_report.py`, `-m` the new file), and
    equals Phase H's argv of the arm at its depth, at depths 3 and 4 Phase
    H's depth-2 argv, except `-m` and `--spec-draft-n-max`.
R6. **Names in the report** (`analysis/d_report.py`): `split_build` strips
    `-nostream` before `-mtp1207`, and `argv_of` reads the file from the name
    without `-nostream`.
R7. **The control** (`bench/i_control.py`): the six arms, the manifest with
    the model suffix and each arm's file, env.txt's model lines, each
    server's log naming the new file and each MTP server's draft context
    against it, a baseline creating none; a pilot on the old file (no model
    suffix, or the four arms registered before the revision), such as
    `results/pilot/iload_20261210_001039`, refused, with the reason.
R8. **The report** (`analysis/i_report.py`): the six arms, six blocks, seed
    20261222, four of six blocks a prompt; the known negative (90 %); the
    positive control and eligibility at depths 1 to 4 (98.75 %); question 1
    for alternatives 1, 3 and 4 on the 100 prompts and the long set
    (two-sided 96.67 %, the one-sided 98.33 % upper bound of depth 2 against
    depth d below 0.98), an alternative passing on both sets, the choice
    among those that pass by `rule`; question 2 at depths 1 to 4 and windows
    2 and 3 (99.38 %); question 3 against Phase M's run
    `results/m1_20261210_164550` ((a) Phase M's verdicts at its levels on
    window 1, (b) the difference from its ten blocks, 98.75 %); each MTP
    arm's crash rule against `baseline-pr33778-mtp1207`; no verdicts from a
    run whose model file is not the registered one or whose server log or
    draft context names another file; the decision by `setting`, depth 1 on
    the old file; the README's reasons; the six predictions with the numbers
    read from the revision's sentences; the described items.
R9. **Mutations** in `tests/mutate.py` for every new guard, among them the
    rule's reference, the 0.98 bound, the two-set agreement, the depth-1
    file, the old pilot's refusal and the hash's place after the load and
    quiet-host checks.

### Where each item of the revision is, and what guards it

Tests are in `tests/test_phase_i.py` unless named otherwise; every guard has a
mutation in `tests/mutate.py` (the `R1` to `R8` entries, and the `I` entries
moved to the new code) that its test kills by an assertion.

- R1, the six arms: `bench/run_d.sh` (`i1)`, `LOAD_I1`) and
  `analysis/d_report.py` (`RUNS["i1"]`); `TheDriverRunsI1.test_the_mode_names`,
  `TheDriverZeroesTheOffsetsForI1` (the runner's arms, seed and blocks for the
  square, the retries and the pilot), `TheReportReadsTheNames`.
- R2, both suffixes: `bench/retest_runner.py`'s `parse_arm` (`-nostream`) over
  `parse_model_arm` (`-mtp1207`) over `parse_bin_arm`, `i_problems` (every arm
  on the new file), `m_problems` (512 tokens only without streaming);
  `TheNames` (each arm's file, stream, binary and depth, the old file refused
  at every depth, the suffixes in the other order no arm, Phase H's and Phase
  M's names as before), `TheBodies` (six bodies, each server's `-m`; Phase H's
  and Phase M's bodies unchanged), and `tests.test_phase_m`'s suffix test.
- R3, the driver: `NZ` (a phase on the new file) reads the file's statement
  from Phase I's section and passes `BENCH_ALT_MODEL` and
  `BENCH_MODEL_SUFFIX`; the hash block runs for i1 and load-i1 after the load
  average and the quiet host, before the preflight's tests, the argv check and
  the control; `TheDriverRunsI1.test_the_hash_runs_after_the_load_and_quiet_host_checks`,
  `test_both_files_are_checked_before_anything`,
  `test_the_new_file_is_read_once_from_phase_is_section` (twice, none,
  another sha256, Phase M's section not read for i1), and the zeroing tests
  (the hash's arguments and env.txt's lines).
- R4, a server that names another file: the runner's `check_identity` under
  the model suffix (`TheIdentity` of `tests.test_phase_m`, unchanged), the
  report's `server_problem` and `other_file`;
  `TheStream.test_a_streamed_server_on_another_file_is_not_counted` (the
  runner's check under streaming, at depths 1 and 4 and the non-streamed arm);
  `TheRequestsThatCount.test_a_server_whose_log_names_another_file_does_not_count_and_withholds_every_verdict`
  (every arm at a middle block, the model and the draft context, a baseline's
  draft context, an idle server).
- R5, the argv: `bench/d_argv_check.py --i1` and `phase_h_argv`;
  `TheArgvCheck` (the six arms pass, the binaries swapped differ, an arm
  on the old file differs from Phase H's argv on the new file, the committed
  h1 argv at each depth with only `-m` and `--spec-draft-n-max` changed;
  `test_depths_3_and_4_are_held_to_phase_hs_depth_2_argv`).
- R6, names in the report: `split_build`, `loads_new_file`, `argv_of`;
  `TheReportReadsTheNames`.
- R7, the control: `bench/i_control.py` (`old_file_problem`, the manifest's
  `model_suffix` and `arm_target`, `model_problems`, env.txt's model lines,
  each server's file answered or not); `TheIPilotControl` (each check broken in
  every arm, `test_a_pilot_on_the_old_file_is_refused` on the committed
  `results/pilot/iload_20261210_001039`).
- R8, the report: `analysis/i_report.py`; `TheRevisionsDefinitions` (arms,
  blocks, levels, and Phase M's verdicts held to its committed report),
  `TheReportEstimator` (each family's estimator and level, the thresholds at
  the limit and one past it, planted effects found both ways), `TheIDecision`
  (every branch of the rule and the decision with the README's words exactly,
  the reference, the 0.98 bound just inside and just past it, the two sets),
  `TheIScoring` (each prediction hit, missed alone and not scored, the
  numbers read from the revision), `TheICrashRule`, `TheIGates` (each gate,
  the model files material for prediction 1), `TheIRetries`.
- Earlier phases: `tests.test_phase_m`'s `EarlierRunsAreUnchanged` (h1 and the
  old Phase I pilot start with their recorded argv and names) and
  `TheBodies.test_phase_ms_body_is_phase_hs`; Phase M's committed report is
  regenerated byte for byte by `tests.test_m_predictions`.

### Decisions where the revision left room

- The driver hashes the four paths m1 hashes (three distinct files): the old
  first split as well, since the runner still names it `MODEL_TARGET` and
  records its hash in every manifest, which the report compares.
- The old pilot is refused by what its manifest records (no model suffix, or
  the four arms registered before the revision), not by its directory's name,
  so a copy of it under another name is refused too.
- A server log or draft context that names another file makes its requests
  not count and withholds every verdict; a server that never reached the
  loader names nothing and withholds nothing.
- Question 3(a)'s verdicts are the revision's sentence; a test reads them from
  Phase M's committed report. "Faster" and "eligible" at a depth are one
  estimate at 99 %, as in Phase M.
- Question 3(b) needs a prompt in four of this run's six blocks and four of
  Phase M's ten (Phase M's own threshold).
- A depth whose arm fails the crash rule is not eligible because its
  comparison with the baseline is not judged; the README gives that reason.
- Prediction 4 is scored on the six verdicts of question 1, prediction 5 on
  the eight point estimates only, as the revision says.
- The runner still accepts the earlier Phase I environment (streaming without
  the model suffix), so that the committed pilot's argv and names reproduce;
  the driver always gives the suffix, and `d_argv_check.py --i1` refuses an
  environment without it.
