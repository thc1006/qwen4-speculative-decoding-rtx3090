# Phase T's harness

PREREGISTRATION.md, "## Phase T:", is the rule; this is how it is carried out. The second host is borrowed: the run
asks for root only to prepare and restore it, and nothing of this study stays on it.

## What is on the second host

Everything sits under `/var/tmp/qwen4t/` (mode 700):

| path | what |
|---|---|
| `cuda-13.3.1/` | the CUDA libraries the build links |
| `home/dev/qwen4-builds/4897f076/` | llama.cpp's clone and build, as the build record says |
| `home/dev/qwen4-speculative-decoding-rtx3090/` | this repository at the run's commit, its `models/` holding the two splits |
| `tools/python/` | CPython 3.13 |
| `unit.log` | the unit's output |

The unit's `HOME` is `/var/tmp/qwen4t/home`, so caches the run writes land there and leave with it.

## The programs

| program | role |
|---|---|
| `bench/t_run.py` | the driver, inside the unit: preflight, the watcher, the runner, the retries, the end checks |
| `bench/t_watch.py` | one sample a second into `watch.jsonl`; the interference rules |
| `bench/t_control.py` | the load pilot's control and the pilots' history |
| `bench/t_gate.py` | offsets 0 and 350 W through NVML, after a crash and around a run |
| `bench/t_klog.py` | the kernel log's NVRM lines, process names removed |
| `bench/t_scrub.py` | what a record must not carry, replaced before the commit |
| `analysis/t_report.py` | the report |

The runner is `bench/retest_runner.py` with `BENCH_T_RUN=on`, given Phase S's environment by
`D_ENV_ONLY=1 bash bench/run_d.sh`, with this host's CPUs, build record, llama-server, kernel log reader and crash gate.

## The unit

`bench/qwen4t.service.in`, copied to `/run/systemd/system/qwen4t.service` with the account and the arguments filled
in, then `systemctl daemon-reload` and `systemctl start qwen4t`. Before the driver starts it notes which of the two
daily package timers are running, stops them and removes the boot service's two clock locks; after it stops, however
it stops, it restarts the boot service and starts the timers it noted. A failed step there does not skip the next. Its
root commands name each program by its path, since the run's account can write where the driver looks for programs.
It caps the run at 26 GiB with no swap and at 10 hours, and a server killed for memory does not end it. After the run
the unit file is removed and systemd reloaded.

## Steps

1. Copy the repository to the second host at the registration's commit. Check that the two splits have their registered
   sha256, that `results/pilot/` there holds no pilot of a rehearsal and `/var/tmp/qwen4t/unit.log` does not exist,
   that nobody else is computing on the card, and note the states of the boot service and the timers and the clocks
   the boot service set. Choose a start that keeps `man-db` and the snap refresh that `systemctl list-timers` and
   `snap refresh --time` show out of the run where that can be done. Ask that nobody use the host's desktop until the
   run is over.
2. Run the unit tests on this study's host at that commit and keep their output, the commit on its first line, to go
   with the run's records. They do not run on the second host.
3. Load pilot: the unit with `--pilot`. No connection to the host for an hour. Bring `results/pilot/tload_*` back,
   read its control with `python3 bench/t_control.py`, and for a failed one write `CAUSE.txt` and copy it into that
   pilot's directory on the second host too, where the next pilot or run reads it.
4. The run: the unit with `--pilot-dir results/pilot/tload_<stamp>`. From its start the operator's machine opens no
   connection to the host until the unit's 10 hours are over, so a run still going cannot be interrupted by one.
5. Bring back `results/t1_<stamp>/`, and `unit.log` and the unit tests' output into it. Remove the unit, everything
   under `/var/tmp/qwen4t/` and the stop file `/var/tmp/qwen4t-stop` if anyone made it, and check the boot service,
   the clocks and the timers are as step 1 found them.
6. On this study's host, first keep an untouched copy of what came back outside the repository until the report is
   committed. Then `ACTIVITY.txt` from the operator's session logs, with the line
   `SSH connections to the second host from the driver's start to its end: N`, and that line appended to
   `STOPPED.txt` too if N is not 0.
   Then `python3 bench/t_scrub.py results/pilot/tload_* results/t1_<stamp> --words FILE`, every pilot, failed ones
   among them; FILE names the host's name, the account name, every address of the host, the one it is reached at
   among them, other users' account names and the home directory on this study's host, which the unit tests' output
   holds; a name that is a number is left out. Then
   `python3 analysis/t_report.py results/t1_<stamp>`.

A refusal before the first server writes no directory; `unit.log` holds what the checks read. Bring it back with the
results.

## Stopping a run

Anyone on the host can stop a run by making the file `/var/tmp/qwen4t-stop`; `systemctl stop qwen4t` does the same
with root. Either way the run gets no verdicts, what it holds is kept, and the clocks and timers are restored.
