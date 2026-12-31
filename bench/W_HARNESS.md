# Phase W's harness

PREREGISTRATION.md, "## Phase W:", is the rule; this is how it is carried out. The second host is borrowed: root is
used only to lock and unlock the card's clocks, to stop and restart the package timers and the boot service and to
run the units, and nothing of this study stays on it.

## What is on the second host

Everything sits under `/var/tmp/qwen4w/` (mode 700):

| path | what |
|---|---|
| `cuda-13.3.1/` | the CUDA libraries the build links |
| `home/dev/qwen4-builds/4897f076/` | llama.cpp's clone and build, as the build record says |
| `home/dev/qwen4-speculative-decoding-rtx3090/` | this repository at the registration's commit, its `models/` holding the two splits |
| `tools/python/` | CPython 3.13 |
| `unit.log` | the units' output |

The units' `HOME` is `/var/tmp/qwen4w/home`, so caches a run writes land there and leave with it.

## The programs

| program | role |
|---|---|
| `bench/w_run.py` | the driver, one block or the load pilot, inside its unit |
| `bench/w_units.py` | renders `bench/qwen4w.service.in` for the pilot or a round, the clocks from the schedule |
| `bench/w_watch.py` | Phase T's sampler and rules (`bench/t_watch.py`) with the block's clocks and Phase W's stop file |
| `bench/w_control.py` | the load pilot's control and the pilots' history |
| `bench/w_prompts.py` | writes and checks `bench/prompts/w_prompts.jsonl` |
| `analysis/w_predictions.py` | the conditions, schedule, comparisons, rules and predictions |
| `analysis/w_report.py` | the report, and the arms a block runs again |
| `bench/t_gate.py`, `bench/t_klog.py`, `bench/t_scrub.py` | as in Phase T |

The runner is `bench/retest_runner.py` with `BENCH_W_RUN=on`, given Phase S's environment by
`D_ENV_ONLY=1 bash bench/run_d.sh`, with this host's CPUs, build record, llama-server, kernel log reader and crash
gate and this phase's prompts.

## The units

`bench/w_units.py` writes them into a directory; the operator copies them to `/run/systemd/system/`, then
`systemctl daemon-reload` and `systemctl start` of the first. Each block's unit, before the driver starts, notes which
daily package timers are running and stops them, removes the boot service's clock locks and sets the block's; after
the driver stops, however it stops, it removes the locks, restarts the boot service and starts the timers it noted. A
round's units start one another (`OnSuccess=`), so a stopped block ends the session. Each caps its driver at 26 GiB
with no swap and at 3 hours. After a session the unit files are removed and systemd reloaded.

## Steps

1. Copy the repository to the second host at the registration's commit. Check that the two splits have their
   registered sha256, that `results/pilot/` there holds no pilot of a rehearsal and `/var/tmp/qwen4w/unit.log` does
   not exist, that nobody else is computing on the card, and note the states of the boot service and the timers and
   the clocks the boot service set. Tell the host's owner when each session will run.
2. Run the unit tests on this study's host at that commit and keep their output, the commit on its first line, to go
   with the run's records.
3. Load pilot: `python3 bench/w_units.py --account NAME --pilot --out DIR`, then the unit `qwen4w-pilot`. No
   connection to the host until it has ended (about 30 minutes is ample). Bring `results/pilot/wload_*` back, read its
   control with `python3 bench/w_control.py`, and for a failed one write `CAUSE.txt` and copy it into that pilot's
   directory on the second host too.
4. Each session, round 1 to 4: first a root timer that restores the card whatever the units do,
   `systemd-run --on-active=8h --unit=qwen4w-restore /bin/sh -c '/usr/bin/nvidia-smi -rgc; /usr/bin/nvidia-smi -rmc;
   /usr/bin/systemctl restart nvidia-overclock.service'`; then
   `python3 bench/w_units.py --account NAME --round R --session YYYYmmdd_HHMMSS --pilot-dir <pilot> --out DIR`,
   copy, reload, start the first unit. No connection to the host until its 4 blocks' time has passed. Then bring the
   session back, stop `qwen4w-restore.timer`, remove the units, and check the boot service, the clocks, the power
   limit and the timers are as step 1 found them.
5. On this study's host, first keep an untouched copy of what came back outside the repository until the report is
   committed. Write each session's `ACTIVITY.txt` from the operator's session logs, with the line
   `SSH connections to the second host from the driver's start to its end: N`. Then
   `python3 bench/t_scrub.py results/pilot/wload_* results/w1_* --words FILE`, every pilot and session, failed ones
   among them; FILE as in Phase T. Then `python3 analysis/w_report.py results/w1_*`.
6. After the last session, remove everything under `/var/tmp/qwen4w/` and the stop file if anyone made it.

A refusal before the first server writes no directory; `unit.log` holds what the checks read.

## Stopping a session

Anyone on the host can stop a block by making the file `/var/tmp/qwen4w-stop`; `systemctl stop 'qwen4w-b*.service'`
does the same with root. The session then does not pass, what it holds is kept, and the clocks and timers are restored.
