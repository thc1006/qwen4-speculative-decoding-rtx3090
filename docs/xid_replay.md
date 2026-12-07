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

llama-server splits a prompt of n tokens into chunks that start at 0, 24 and
n - 4. The main chunk is the middle one, n - 28 tokens.

## What the tool measures

The crash rate of a single prefill, per request, by the length of its main
chunk and by condition. It uses Phase E's server: the same binary, model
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
- 31 synthetic prompts with main chunks of 120 to 420 tokens in steps of 10
  (`--synth FIRST,LAST,STEP` changes the range). Each one is the same system
  prompt plus a fixed sequence of filler words, sized with the server's own
  `/apply-template` and `/tokenize` on the first server of the run. The tool
  refuses to fit them unless the seven MT-Bench prompts tokenize to the
  counts every Phase E request had (193, 209, 223, 236, 243, 248, 392).

When a request fails, the tool records the request, matches the kernel's Xid
lines to the server's pid, stops the server, runs `bench/gpu_state.sh
--expect`, and starts a new server. It stops when the gate check fails. The
run ends at `--requests N` scored requests, after `--budget-s S` seconds, or
at `--max-crashes K`.

## Running it

```
bash bench/run_replay.sh [--lgc MIN,MAX] [--label NAME] [options]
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
- this tool's tests;
- the card's clock state (`bench/gpu_state.sh --expect`) before the run,
  after every crash and at the end.

It also runs the 1 s GPU sampler (`telemetry.csv`) and keeps the kernel log
of the run (`kernel.log`). The server runs on vCPUs 0-7, the client on 8-10
and the sampler on 11. Clock offsets are never touched.

Options (`python3 bench/prefill_replay.py --help` lists all of them):

| option | condition |
|---|---|
| `--arm baseline\|spec-mtpe-n1` | Phase E's arm whose server is used |
| `--ub N` | passes `-ub N` to the server (default: none, so llama.cpp's 512) |
| `--precede-decode` | before each prefill-only request, sends a normal 512-token request (mt122, 47 prompt tokens, which never crashed) on the same server |
| `--launch-blocking` | `CUDA_LAUNCH_BLOCKING=1` for the server |
| `--disable-graphs` | `GGML_CUDA_DISABLE_GRAPHS=1` for the server |
| `--thermal cold [--idle-s S]` | waits S seconds (default 60) with the card idle before every scored request |
| `--thermal warm [--warm-temp T]` | after every server start, sends 512-token requests until the card reaches T degrees C (default 80) |
| `--lgc MIN,MAX` (driver) | locks the graphics clock with `nvidia-smi -lgc MIN,MAX` for the run (see below) |
| `--prompts mt\|synthetic\|all`, `--mt-copies K`, `--synth A,B,S` | which prompts a block holds |

Neither `CUDA_LAUNCH_BLOCKING` nor `GGML_CUDA_DISABLE_GRAPHS` can come from
the operator's shell: the driver unsets them, and the tool refuses to run if
it sees either one. The tool sets them for the server only, and each server
instance records what it was given (`instances.jsonl`, `env_seen`, read from
`/proc`).

### The locked clock (`--lgc`)

This option is off unless it is given. It changes the host for the length of
the run. Before anything is locked, `sudo -n nvidia-smi -i 0 -rgc` must
succeed, which shows that the restore works. If it fails, the run is refused.
On this host the restore resets nothing else: `gpu-overclock.service` sets
offsets and a power limit but no locked clock. The driver marks the clock as
locked before it calls `-lgc`, so an interrupt during that call still leads to
a restore. Its EXIT trap runs `nvidia-smi -i 0 -rgc` first, before anything
else in the cleanup, on every way out except SIGKILL. `lgc.txt` in the run's
directory records the check, the lock and the restore. If the restore fails,
the driver prints `WARNING: ... NOT restored` and `lgc.txt` says `RESTORE
FAILED`; then run `sudo nvidia-smi -i 0 -rgc` by hand. The report's Runs
table shows the highest graphics clock in the telemetry, so you can see
whether the lock held. If you keep a result, add a line to `HOST_CHANGES.log`.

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
| `--precede-decode` | Does the decode-to-prefill transition matter? | H1 (a load step) predicts a higher rate than plain. A rate the same as plain says the transition does not matter. |
| `--ub 128` (or 256) | Is the danger the size of the batch the kernels see? | `-ub 128` cuts every main chunk of 165 to 220 into pieces of 128 or fewer; `-ub 256` leaves them whole. If crashes go away at 128 and stay at 256, the danger is the ubatch size (a kernel's shape: H2, or H1 with a shape-sensitive kernel). If they stay at 128, it is not the ubatch size. The server logs the batch, not the ubatches; a main chunk of m splits into ceil(m / ub) ubatches. |
| `--launch-blocking` | Which kernel hangs? | With launches synchronous, the error comes at the call of the kernel that did not finish, and the backtrace in the server log names it (MoE `mul_mat_q`, flash attention, gated delta net, cuBLAS). It also changes timing: if crashes go away, that points at overlap between kernels (an H2 race), not at one kernel. Slow; never use it for speed. |
| `--disable-graphs` | Is it the known llama.cpp CUDA-graph hang? | Expected: no change. Graphs are used in decode, not prefill, and that known hang logs Xid 8, not 109. Cheap to rule out, and most useful together with `--precede-decode`. |
| `--thermal cold` / `warm` | Does the card's state at the start of a request matter? | In Phases A to E, crashes were 2 to 2.8 times as likely when the clock in the 2 s before the request was at 2025 MHz or more, that is, a cooler card at a higher boost bin. That was found after the fact. H1 predicts cold > warm. The report gives the rate in 165 to 220 by the clock of the last sample before each request. |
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

- **Runs**: each run's condition, scored requests, failures, servers started,
  why it ended, whether the driver completed, and the highest graphics clock.
- **By main chunk**: failures out of scored requests in 10-token buckets
  (each labelled by the nearest multiple of 10), per condition. Each cell is
  `k/n = rate [lo, hi]`, with an exact (Clopper-Pearson) 95 % interval. A
  failure is a server that died (`crash`) or a request with no answer within
  `--request-timeout-s` (60 s), whose server was then stopped (`hang`).
- **Inside and outside 165 to 220**: the same, in two groups.
- **The MT-Bench prompts**: each prompt separately.
- **Every failure**: prompt, tokens, main chunk, seconds since the server
  became ready, seconds from the request's start to the server's death, the
  Xid code and `Info` for its own pid, and the first error line of its log.
  If a crash has no Xid line for its pid, the cause is not known.
- **Telemetry around failures**: for each second from 3 s before the start
  to 12 s after it, the median power, the median graphics clock, and the
  share of samples at 99 % utilisation or more. Then each failure's hang
  signature: seconds at 99 % utilisation or more and under 200 W. Last, the
  failures in 165 to 220 by the graphics clock before the request.

A crashed request never logs where its main chunk ends. The report takes the
main chunk that the same prompt had, under the same `-ub`, in requests that
completed. If there are none, it uses the prompt's tokens minus 28, and it
says how many rows each source gave. The raw rows are in `requests.jsonl`.
Each row has the prompt id, the token counts from the server's response
(`n_prompt_server`) and log (`n_prompt_logged`), the chunk starts and chunks
as the server logged them, the outcome, the server instance and pid, start
and end unix times, and the Xid lines. The server logs are in `server_logs/`
and the fitted prompts in `calibration.json`.

Limits:

- Conditions run in different sessions are also different times, thermal
  histories and card states. For a decisive comparison, alternate them
  (A B A B) and pool by condition.
- Telemetry is one sample per second, so millisecond power transients are
  not visible.
- Every scored request in a plain run follows another prefill within a
  fraction of a second, which is not how the arm-runs ran. That difference
  is what `--precede-decode` tests.
- At a rate near 0.04 per dangerous prefill, about one request in 80 fails,
  so a 20-minute run gives tens of failures. If a condition gives none, the
  report's upper bound is the number to quote. For example, 0 failures in
  1,000 prefills in 165 to 220 bounds the rate below 0.004.

## Expected time

| item | time |
|---|---|
| driver checks, this tool's tests, telemetry start | about 1 min |
| server start | 15 to 20 s, at the start and after every failure |
| fitting the synthetic prompts (tokenizer only, no GPU work) | a few seconds |
| prefill-only request | about 0.15 s; a block of 38 prompts is about 6 s |
| a crash | 4.6 to 11.7 s of hang, then a restart: about 30 s in all |
| `--precede-decode` | plus a 512-token decode, about 4 to 5 s per scored request |
| `--thermal cold` | plus `--idle-s` per scored request |
| `--thermal warm` | plus up to `--warm-max-s` (600 s) after every start |
| `--launch-blocking` | not measured; expect each request to take several times as long |

If prefill-only requests crash at the arm-runs' rate (about 0.04 per prefill
in 165 to 220; 12 of the 38 prompts in a block are there), a failure comes
about every 80 requests: 12 s of requests and about 30 s of hang and
restart, so one every 40 s or so. A 20-minute run then gives about 25
failures in about 2,000 scored requests. If they do not crash, it gives
about 8,000 scored requests, 2,500 of them in 165 to 220.

## A first session (under 2 h)

Start each run with the card idle, and run them in this order. After each
run, read the report before you start the next, because its result decides
the run after it.

1. Plain, 20 min:
   `bash bench/run_replay.sh --label plain --budget-s 1200`
   Does a prefill alone hang, and only at 165 to 220?
2. The transition, 25 min, with the synthetic range narrowed to the danger
   window and its edges, so that most scored requests fall in it:
   `bash bench/run_replay.sh --label decode --precede-decode --synth 150,240,10 --budget-s 1500`
3. The ubatch, 20 min, under whichever of 1 and 2 crashed (add
   `--precede-decode` if only 2 did):
   `bash bench/run_replay.sh --label ub128 --ub 128 --budget-s 1200`
4. If 1 or 2 crashed, name the kernel, 15 min:
   `bash bench/run_replay.sh --label blocking --launch-blocking --prompts mt --budget-s 900`
   (add `--precede-decode` if only 2 crashed)

That is 80 minutes of runs, plus about 2 minutes of start-up each, about
90 minutes in all. Then run
`python3 analysis/replay_report.py results/diag/xid_replay_*` over the four.
The thermal conditions, `--disable-graphs` and `--lgc` come in a later
session. `--lgc` needs the owner's decision because it changes the host.
