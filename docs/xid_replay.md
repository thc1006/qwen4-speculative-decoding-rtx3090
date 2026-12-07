# Prefill-only replay of the Xid 109 hang

A diagnostic tool, not a registered phase. Its results go to
`results/diag/xid_replay_<stamp>[_<label>]/` and are not part of any
phase's numbers.

## What happens on this host

On this host (RTX 3090 with clock offsets, driver 610.43.02 open module,
KVM passthrough), llama-server sometimes hangs at the start of a request's
prefill. About 1 s after the request starts the card sits at 100 %
utilisation and about 165 W and stops making progress. 4.6 to 11.7 s after
the request starts the kernel logs `Xid 109` (CTX SWITCH TIMEOUT,
`Info 0xc003`) for the server's pid. The server log then ends with
`CUDA error: unspecified launch failure` at whichever call the CPU happened
to reach (`launch_mul_mat_q`, `cudaStreamSynchronize`, ...), and the server
exits. A restart recovers it. This happened in about one arm-run in four or
five. With one request in flight, 87 of the 89 crashes came at six MT-Bench
prompts whose main prefill chunk is 165 to 220 tokens. mt133, whose main
chunk is 364 tokens, ran 328 times and never crashed.

llama-server prefills a prompt in batches. At a274a3948
(`tools/server/server-context.cpp`, the prompt loop in `update_slots`) it
starts a new batch at the start of the last user message, which is token 24
for every prompt here, and at 4 + ub and 4 tokens before the end, where it
makes its context checkpoints (ub is `-ub`, 512 by default). With the default
-ub, a prompt of n tokens up to 516 is cut at 24 and n - 4, and its main
chunk is the middle batch, n - 28 tokens; that is the size Phases A to E
crashed at. With `-ub 128`, a prompt of 193 to 248 tokens is cut at 24,
n - 132 and n - 4: batches of 24, n - 156, 128 and 4. The server logs these
batches (`cached n_tokens = S, memory_seq_rm [S, end)` at each start);
llama.cpp then splits each batch into ubatches of at most -ub tokens, which
the log does not show.

## What the tool measures

The crash rate of a single prefill, per request, by the prompt's length and
the server's batches and by condition. It uses Phase E's server: the same binary, model
files and flags as its `baseline` arm (the default) or its `spec-mtpe-n1`
arm (`--arm spec-mtpe-n1`). `bench/retest_runner.py` builds the argv under
the environment Phase E's driver exported. The runner is loaded, not copied,
and a test checks that the argv is the runner's. Each request is
prefill-only: `max_tokens` 1 and `cache_prompt` false, so every request
prefills its whole prompt, about 0.15 s each.

Every block of requests contains each of these once, in an order shuffled
from `--seed` and the block's number:

- the six crashing MT-Bench prompts (mt135, mt131, mt124, mt132, mt105,
  mt134; main chunks 165 to 220) and mt133 (364), taken from the runner's
  `mtbench40` set;
- 31 synthetic prompts whose main chunks at the default -ub are 120 to 420
  tokens in steps of 10
  (`--synth FIRST,LAST,STEP` changes the range). Each one is the same system
  prompt plus a fixed sequence of filler words, sized with the server's own
  `/apply-template` and `/tokenize` on the first server of the run. The tool
  refuses to fit them unless the seven MT-Bench prompts tokenize to the
  counts every Phase E request had (193, 209, 223, 236, 243, 248, 392).

When a request fails, the tool records the request, the batch the server had
logged starting when it failed, and the kernel's Xid lines for the server's
pid; it stops the server, runs `bench/gpu_state.sh --expect`, and starts a
new server. It stops when that check fails. A request is a crash when its
server died or logged a CUDA error, whether the connection broke or the
request timed out; a hang when it had no answer within `--request-timeout-s`
and no CUDA error in its log. A server that dies between requests is
replaced and charged to no request; the report lists it. The run ends at
`--requests N` scored requests, after `--budget-s S` seconds, or at
`--max-crashes K`, and at once if the driver is gone (the tool checks the
driver's pid before every request: without the driver nothing would restore
a locked clock or zeroed offsets).

## Running it

```
bash bench/run_replay.sh [--lgc MIN,MAX | --zero-offsets] [--label NAME] [options]
python3 analysis/replay_report.py results/diag/xid_replay_<stamp>_<label> [...] > report.md
```

The driver runs the same checks as `bench/run_d.sh`:

- every GPU lock that a run in this repository or in qwen3.6 takes;
- the binary's commit;
- the model files against the registration;
- no compute process on the card;
- a power limit of 420 W;
- a load average under 1.0;
- a quiet host (`bench/quiet_host.py`);
- this tool's tests, after the two checks above, since they load the host
  for about two minutes;
- the card's clock state (`bench/gpu_state.sh --expect`) before the run,
  after every crash and at the end; with `--zero-offsets`, every check after
  the offsets are zeroed is `bench/gpu_state.sh --expect-zeroed GMAX,MMAX`
  instead (see below).

It also runs the 1 s GPU sampler (`telemetry.csv`) and keeps the kernel log
of the run (`kernel.log`). The server runs on vCPUs 0-7, the client on 8-10
and the sampler on 11. Clock offsets are touched only by `--zero-offsets`.

Options (`python3 bench/prefill_replay.py --help` lists all of them):

| option | condition |
|---|---|
| `--arm baseline\|spec-mtpe-n1` | Phase E's arm whose server is used |
| `--ub N` | passes `-ub N` to the server (default: none, so llama.cpp's 512) |
| `--precede-decode` | before each prefill-only request, sends a normal 512-token request (mt122, 47 prompt tokens, which never crashed) on the same server |
| `--launch-blocking` | `CUDA_LAUNCH_BLOCKING=1` for the server |
| `--disable-graphs` | `GGML_CUDA_DISABLE_GRAPHS=1` for the server |
| `--thermal cold [--idle-s S]` | waits S seconds (default 60) with the card idle before every scored request; refused with `--precede-decode` |
| `--thermal warm [--warm-temp T]` | after every server start, sends 512-token requests until the card reaches T degrees C (default 80); only the start state, see below |
| `--lgc MIN,MAX` (driver) | locks the graphics clock with `nvidia-smi -lgc MIN,MAX` for the run (see below) |
| `--zero-offsets` (driver) | sets both clock offsets to 0 for the run and restores +100 and +800 after it (see below); never with `--lgc` |
| `--prompts mt\|synthetic\|all`, `--mt-copies K`, `--synth A,B,S` | which prompts a block holds |

Options are never abbreviated: the tool refuses `--req` for `--requests`, and
the driver refuses any option that is or abbreviates one it sets itself
(`--out`, `--lock`, `--locked-clocks`, `--offsets-zeroed`, `--crash-gate`,
`--kernel-log-cmd`, `--check-args`; so `--ou`, `--crash`, `--locked`,
`--offsets` too).

Neither `CUDA_LAUNCH_BLOCKING` nor `GGML_CUDA_DISABLE_GRAPHS` can come from
the operator's shell: the driver unsets them, and the tool refuses to run if
it sees either one. The tool sets them for the server only, and each server
instance records what it was given (`instances.jsonl`, `env_seen`, read from
`/proc`).

### The locked clock (`--lgc`)

This option is off unless it is given. It changes the host for the length of
the run.

- Before anything is locked, `sudo -n nvidia-smi -i 0 -rgc` must succeed and
  `bench/gpu_state.sh --expect` must pass after it; otherwise the run is
  refused. On this host the restore resets nothing else:
  `gpu-overclock.service` sets offsets and a power limit but no locked clock.
- The driver marks the clock as locked before it calls `-lgc`, so an
  interrupt during that call still leads to a restore.
- Its EXIT trap, on every way out except SIGKILL, first stops the replay
  where it is (SIGSTOP to its session, so it sends nothing more), then runs
  `nvidia-smi -i 0 -rgc` (three tries, 2 s apart) and `bench/gpu_state.sh
  --expect`, and only then sends the replay its TERM.
- If the restore or the check after it fails, the driver prints `WARNING:
  ... NOT restored`, writes `LGC_NOT_RESTORED` with the reason, removes
  `RUN_COMPLETE`, and exits 3. Then run `sudo nvidia-smi -i 0 -rgc` by hand.
- If the driver is killed outright, the replay stops before its next
  request, but the clock stays locked until someone restores it.

`lgc.txt` in the run's directory records the check, the lock and the
restore. The report's Runs table shows the highest graphics clock in the
telemetry, so you can see whether the lock held. If you keep a result, add a
line to `HOST_CHANGES.log`.

### Zeroed clock offsets (`--zero-offsets`)

At boot, `gpu-overclock.service` starts a headless Xorg on `:0` (with `-ac`)
and `/usr/local/bin/gpu-apply-offsets.sh` sets a graphics clock offset of
+100 MHz and a memory transfer rate offset of +800 on every performance
level. Every phase ran with them. This option sets both to 0 for the run and
puts them back afterwards. It is off unless given and changes the host for
the length of the run. The driver refuses it together with `--lgc`: one
change to the card per run.

The driver reads and sets the offsets with `nvidia-settings` through `:0`
under `sudo -n`, as root, as the boot script does and as
`bench/gpu_state.sh` reads them. Because the Xorg runs with `-ac`, a query
works without sudo as well; whether an assignment does was not tried, so the
driver does not depend on it. The commands, in order:

1. Before anything changes: `sudo -n env DISPLAY=:0 nvidia-settings -t -q
   '[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels' -q
   '[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels'` must read 100
   and 800, and `bench/gpu_state.sh --expect` must pass. Otherwise the run
   is refused and nothing is changed.
2. The driver marks the offsets as changed, then runs `sudo -n env
   DISPLAY=:0 nvidia-settings -c :0 -a
   '[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels=0' -a
   '[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels=0'`. An
   interrupt during that call still leads to a restore.
3. The same query must read 0 and 0. The driver then records the maximum
   clocks `nvidia-smi --query-gpu=clocks.max.graphics,clocks.max.memory`
   reports (GMAX, MMAX; they must be numbers and not above the booted 2220
   and 10151) and runs `bench/gpu_state.sh --expect-zeroed GMAX,MMAX`. If
   any of this fails, the run stops before the sampler or a server starts,
   and the restore below runs.
4. From then on every check of the card is `bench/gpu_state.sh
   --expect-zeroed GMAX,MMAX`: offsets 0 and 0, fan control 0, the maximum
   clocks recorded in step 3, a power limit of 420 W. That is the replay's
   crash gate (`--crash-gate`, recorded in `replay_env.json`) and the check
   at the end. The booted `--expect` would fail in this state; the tool
   refuses a crash gate that does not match the mode.
5. The EXIT trap, on every way out except SIGKILL, first stops the replay
   where it is (SIGSTOP to its session), then sets 100 and 800 with the
   command of step 2, reads them back, up to three tries 2 s apart, and runs
   `bench/gpu_state.sh --expect`; only then does it send the replay its
   TERM. The server runs in a session of its own and is not stopped, so a
   request already in flight can finish during the restore.
6. If the restore fails three times, the offsets do not read back 100 and
   800, or `--expect` fails after them, the driver prints a `WARNING` block,
   writes `OFFSETS_NOT_RESTORED` with the reason and the command to run by
   hand, removes `RUN_COMPLETE`, and exits 3. The first line of the block
   says what was seen: offsets that were not restored; offsets that read back
   100 and 800 while the command that set them still failed on the third try;
   or offsets that are back while `--expect` fails on something else, which
   `bench/gpu_state.sh` names (for example `power_limit_w=450 (want 420)`).
   The command is:

   ```
   sudo env DISPLAY=:0 nvidia-settings -c :0 -a '[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels=100' -a '[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels=800' && bash bench/gpu_state.sh --expect
   ```

If the driver is killed outright, the replay stops before its next request
(it checks the driver's pid before each one, in every mode), but the offsets
stay at 0 until someone runs that command, or until the next boot applies
them again.

A boot also sets the power limit to 450 W: `gpu-overclock.service` runs
`/usr/bin/nvidia-smi -pl 450` before it starts the Xorg. `HOST_CHANGES.log`
records this ("sets the power limit to 450 W") and that the limit was then set
to 420 W by `sudo nvidia-smi -pl 420`, before any Qwen4 run. The service has
`Restart=on-failure`, so if the Xorg on :0 exits with an error it is started
again within seconds and sets 450 W and +100 / +800 again, during a run too.
In a zero-offset run the next check of the card, `--expect-zeroed` in the
crash gate or at the end, then fails, and the run stops without
`RUN_COMPLETE`. After a reboot or such a restart, `run_replay.sh`
and `run_d.sh` refuse to start (`power limit is 450.00 W, not 420`), as does
`bench/gpu_state.sh --expect` (`power_limit_w=450 (want 420)`), until the
limit is set back with `sudo nvidia-smi -i 0 -pl 420`.

`offsets.txt` in the run's directory records each step; `gpu_state_zeroed.txt`
the state right after zeroing; `gpu_state_after_restore.txt` the state after
the restore. `env.txt` has an `offsets_zeroed:` line and the gate's command.
Each row's `conditions` carries `offsets_zeroed`, so the report keeps zeroed
runs apart from the others. If you keep a result, add a line to
`HOST_CHANGES.log`.

## What each condition tests

The hypotheses are from the research notes of 2026-12-07 and are numbered as
there:

- H1: the overclocked operating point is not stable enough, and a load step
  at the start of a prefill trips it.
- H2: llama.cpp or cuBLAS has a race or a wait that never ends at these
  shapes.
- H3: a defect in the driver's preemption or context-switch handling.

| condition | question | what would tell the hypotheses apart |
|---|---|---|
| plain (no options) | Does a prefill alone, back to back with no decode in between, hang at main chunks of 165 to 220? | If crashes come only inside 165 to 220 and never at 364, the trigger is the size of the prefill. If none come at all, the trigger needs something that the arm-runs had and this does not, such as a decode before the prefill. |
| `--precede-decode` | Does the state the arm-runs had before each prefill matter? | Plain prefills follow each other within a fraction of a second; in the arm-runs each prefill followed a decode. The decode also heats the card. Under H1 as the notes found it (cooler card, higher boost bin, more hangs), the heat alone predicts *fewer* hangs than plain, while a load step at the decode-to-prefill transition predicts more. The contrast cannot separate the two: a rate above plain says the transition matters despite the heat; a rate below or equal says nothing about the transition. The report's clock table, per condition, shows how far the clocks before the requests differ. |
| `--ub 128` (or 256) | Is the danger the size of the batch the kernels see? | `-ub 128` moves the server's cuts: a prompt of 193 to 248 tokens becomes batches of 24, n - 156 (37 to 92), 128 and 4, so no batch is 165 to 220 long. `-ub 256` leaves the cuts and the batch of 165 to 220 as they are. If crashes go away at 128 and stay at 256, the danger is the size of the batch (a kernel's shape: H2, or H1 with a shape-sensitive kernel). If they stay at 128, it is not. The report counts rows both by the prompt (the same prompts in every column) and by the largest batch at the row's -ub, and names the batch each failure came in. |
| `--launch-blocking` | Which kernel hangs? | With launches synchronous, the error comes at the call of the kernel that did not finish, and the backtrace in the server log names it (MoE `mul_mat_q`, flash attention, gated delta net, cuBLAS). It also changes timing: if crashes go away, that points at overlap between kernels (an H2 race), not at one kernel. Slow; never use it for speed. |
| `--disable-graphs` | Is it the known llama.cpp CUDA-graph hang? | Expected: no change. Graphs are used in decode, not prefill, and that known hang logs Xid 8, not 109. Cheap to rule out, and most useful together with `--precede-decode`. |
| `--thermal cold` / `warm` | Does the card's state at the start of a request matter? | In Phases A to E, crashes were 2 to 2.8 times as likely when the clock in the 2 s before the request was at 2025 MHz or more, that is, a cooler card at a higher boost bin. That was found after the fact. H1 predicts cold > warm. `cold` idles before every scored request, so it holds for each one. `warm` only sets the state at each server start: the back-to-back prefills that follow set their own, so the label describes the start, not the requests; the per-condition clock table is what the requests had. |
| `--zero-offsets` | Do the clock offsets take part in the hang? | `docs/xid_findings.md` found that a locked clock cannot answer this, since it keeps the +100 graphics offset at every bin and leaves the memory offset alone. H1 with the offsets as the margin that runs out predicts a drop at 0 and 0; H2 and H3 predict no change. A drop does not say which offset matters: both are removed together. |
| `--lgc MIN,MAX` | Does keeping the card out of its top boost bins remove the hang? | The most direct test of H1. For example `--lgc 210,1995` keeps it under the 2025 and 2040 MHz bins. H1 predicts a drop; H2 and H3 predict no change. It changes the system being measured, so it is the owner's decision. |
| `--arm spec-mtpe-n1` | Does the MTP head's own prefill matter? | In Phases A to E, crash rates were about the same across arms (0.041 to 0.045 at the six prompts). The backtrace of one Phase E crash in an MTP arm ran through the MTP draft context's processing of the prompt. |

Synthetic prompts are filler words, so the MoE routes their tokens to
different experts than MT-Bench text. The MoE kernels' shapes depend on
routing as well as length. Suppose the MT-Bench prompts crash but synthetic
prompts with the same main chunk do not. Then length alone is not the
trigger, and content (routing) is part of it.

## How to read it

`analysis/replay_report.py` pools runs by condition. Two runs under one
condition add up; runs under different conditions stay in separate columns.
The report has these sections:

- **Runs**: each run's condition, its clock offsets (as booted, or 0 and 0
  with the maximum clocks recorded then), scored requests, failures, servers
  started, why it ended, whether the driver completed, and the highest
  graphics clock. Every condition carries `offsets=booted` or `offsets=zero`;
  a run from before `--zero-offsets` existed ran as booted.
- **By the prompt's main chunk at the default -ub**: failures out of scored
  requests in 10-token buckets of n - 28 (each labelled by the nearest
  multiple of 10), per condition. A prompt stays in its row whatever the
  condition's -ub, so the columns compare the same prompts. Each cell is
  `k/n = rate [lo, hi]`, with an exact (Clopper-Pearson) 95 % interval.
- **By the largest batch**: the same, by the largest batch the server cuts
  the prompt into at the condition's -ub.
- **Inside and outside 165 to 220** (main chunk at the default -ub): the
  same, in two groups.
- **The MT-Bench prompts**: each prompt separately, with its batches at each
  -ub seen.
- **Every failure**: prompt, tokens, the batch it failed in, seconds since
  the server became ready, seconds from the request's start to the server's
  death, the Xid code and `Info` for its own pid, and the first error line of
  its log. If a crash has no Xid line for its pid, the cause is not known.
- **Servers that died between requests**.
- **Telemetry around failures**: for each second from 3 s before the start
  to 12 s after it, the median power, the median graphics clock, and the
  share of samples at 99 % utilisation or more. Then each failure's hang
  signature: seconds at 99 % utilisation or more and under 200 W. Last, the
  failures in 165 to 220 by the graphics clock before the request, one
  column per condition, never pooled.

The batches are computed from a row's prompt tokens and its -ub, as the
server cuts them. A failed request has logged the starts of the batches up
to the one it failed in, which is the one starting at its last logged start.
The tool checks every completed request's logged starts against the computed
cuts (`cuts_match`), and the report counts any that differ in a note. The raw
rows are in `requests.jsonl`. Each row has the prompt id, the token counts
from the server's response (`n_prompt_server`) and log (`n_prompt_logged`),
the batch starts and sizes as the server logged them, the computed batches
(`segments_expected`), the batch a failure came in (`segment_at_failure`),
the outcome, the server instance and pid, start and end unix times, and the
Xid lines. The server logs are in `server_logs/`
and the fitted prompts in `calibration.json`.

Limits:

- Conditions run in different sessions are also different times, thermal
  histories and card states. For a decisive comparison, alternate them
  (A B A B) and pool by condition.
- Telemetry is one sample per second, so millisecond power transients are
  not visible.
- Every scored request in a plain run follows another prefill within a
  fraction of a second, which is not how the arm-runs ran. `--precede-decode`
  restores the decode before each prefill, and with it the heat (see above).
- If a condition gives no failures, the report's upper bound is the number to
  quote. For example, 0 failures in 1,000 prefills in 165 to 220 bounds the
  rate below 0.004.

## Expected time

| item | time |
|---|---|
| driver checks, this tool's tests, telemetry start | about 2.5 min |
| server start | 15 to 20 s, at the start and after every failure |
| fitting the synthetic prompts (tokenizer only, no GPU work) | a few seconds |
| prefill-only request | about 0.15 s; a block of 38 prompts is about 6 s |
| a crash | 4.6 to 11.7 s of hang, then a restart: about 30 s in all |
| `--precede-decode` | plus a 512-token decode, about 4.5 s per scored request |
| `--thermal cold` | plus `--idle-s` per scored request |
| `--thermal warm` | plus up to `--warm-max-s` (600 s) after every start |
| `--launch-blocking` | not measured; expect each request to take several times as long |

The counts below assume the arm-runs' rate, 0.04 per prefill in 165 to 220,
and the times above, with 20 s of each run going to the server's start and
the fitting; they come from a script, not from a run, and a run that does
not crash at that rate changes them.

| slice | failures | scored requests | of them in 165 to 220 |
|---|---|---|---|
| plain, 10 min (`--budget-s 600`), 12 of 38 prompts in the window | about 14 | about 1,100 | about 350 |
| the same with no failures at all | 0 | about 3,900 | about 1,200 |
| plain, 10 min, `--synth 150,240,10` (12 of 17 in the window) | about 16 | about 580 | about 410 |
| `--precede-decode --synth 150,240,10`, 12 min | about 4 | about 130 | about 90 |

## A first session (under 2 h)

A condition run in one stretch and another after it differ in time, thermal
history and card state as well. Alternate them in short slices instead,
A B A B, each slice a run of its own with its own label, and pool each
condition's slices in the report. Start every slice with the card idle (the
driver waits for nothing; give it a minute between slices).

1. Plain against `-ub 128`, four 10-minute slices, 40 minutes:

   ```
   bash bench/run_replay.sh --label plainA1 --budget-s 600
   bash bench/run_replay.sh --label ub128B1 --ub 128 --budget-s 600
   bash bench/run_replay.sh --label plainA2 --budget-s 600
   bash bench/run_replay.sh --label ub128B2 --ub 128 --budget-s 600
   ```

   At 0.04, the two plain slices give about 28 failures in about 700
   prefills in the window. With as many for `-ub 128`, a drop to about 0.4 of
   the plain rate or lower is detectable (two-sided 5 %, power 80 %). If
   `-ub 128` removes the hang, its two slices give about 2,400 prefills in the
   window with none failing, an upper bound near 0.0015.

2. If plain gave no failures, the arm-runs' state matters: plain against a
   preceding decode, both with `--synth 150,240,10`, four slices, 44 minutes:

   ```
   bash bench/run_replay.sh --label nA1 --synth 150,240,10 --budget-s 600
   bash bench/run_replay.sh --label dB1 --precede-decode --synth 150,240,10 --budget-s 720
   bash bench/run_replay.sh --label nA2 --synth 150,240,10 --budget-s 600
   bash bench/run_replay.sh --label dB2 --precede-decode --synth 150,240,10 --budget-s 720
   ```

   The decode slices give about 180 prefills in the window, about 7
   failures at 0.04. Against about 800 plain prefills, only a decode rate of
   about 2.7 times plain or more, or 0.27 times or less, is detectable; zero
   plain failures against several decode failures is the result this can
   show clearly. It cannot say whether the transition or the heat made the
   difference (see above).

   If plain did crash, use these 44 minutes for a second pair of plain and
   `-ub 128` slices instead, which doubles the counts of step 1.

3. If anything crashed, name the kernel, 15 minutes, under the condition that
   crashed:

   ```
   bash bench/run_replay.sh --label blocking --launch-blocking --prompts mt --budget-s 900
   ```

   (add `--precede-decode --synth 150,240,10` if only that condition crashed).

That is about 100 minutes of runs, and with each slice's start-up and the
minute between slices about 115 minutes. Then run
`python3 analysis/replay_report.py results/diag/xid_replay_*` over them. The
thermal conditions, `--disable-graphs` and `--lgc` come in a later session.
`--lgc` needs the owner's decision because it changes the host.

## A session on the clock offsets

The owner approved a diagnostic window with both offsets at 0, restored to
+100 and +800 afterwards; regular benchmark runs keep the offsets.
Alternate the offsets as booted (A) and zeroed (B), A B A B, 10 minutes
each, at the default `-ub`, with the synthetic prompts narrowed to the range
where the first session saw failures (main chunks 150 to 340) plus the seven
MT-Bench prompts:

```
bash bench/run_replay.sh --label offA1 --synth 150,340,10 --budget-s 600
bash bench/run_replay.sh --label offB1 --zero-offsets --synth 150,340,10 --budget-s 600
bash bench/run_replay.sh --label offA2 --synth 150,340,10 --budget-s 600
bash bench/run_replay.sh --label offB2 --zero-offsets --synth 150,340,10 --budget-s 600
python3 analysis/replay_report.py results/diag/xid_replay_*_offA1 results/diag/xid_replay_*_offB1 \
  results/diag/xid_replay_*_offA2 results/diag/xid_replay_*_offB2 > report.md
```

A block is 27 prompts (20 synthetic, 7 MT-Bench). That is 40 minutes of
runs; with each slice's start-up (about 2.5 min) and a minute between
slices, about 55 minutes. Give the card that minute between slices, as above.
After each B slice, check that its directory has `RUN_COMPLETE` and no
`OFFSETS_NOT_RESTORED`, and that `bash bench/gpu_state.sh --expect` passes,
before the next slice starts; an A slice refuses to start anyway if the
offsets are not back, since its preflight runs `--expect`. The report puts
A and B in separate columns and lists the maximum clocks of each B run.
