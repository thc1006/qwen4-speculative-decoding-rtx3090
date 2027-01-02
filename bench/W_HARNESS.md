# Phase W's harness

PREREGISTRATION.md, "## Phase W:", is the rule; this is how it is carried out. The second host is borrowed: root is
used only to lock and unlock the card's clocks, to stop and restart the package timers and the boot service, to hold
package and snap updates, to turn off the login screen's blanking, to reboot into the installed driver and kernel and
to run the units, and nothing of this study stays on it.

## What is on the second host

Everything sits under `/var/tmp/qwen4w/` (mode 700):

| path | what |
|---|---|
| `cuda-13.3.1/` | the CUDA libraries the build links |
| `home/dev/qwen4-builds/4897f076/` | llama.cpp's clone and build, as the build record says |
| `home/dev/qwen4-speculative-decoding-rtx3090/` | this repository at the registration's commit, its `models/` holding the two splits |
| `tools/python/` | CPython 3.13.18, at the path the unit names |

The units' `HOME` is `/var/tmp/qwen4w/home`, so caches a run writes land there and leave with it. Their output goes to
`/run/qwen4w.log`, which root alone writes and a reboot clears.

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
daily package timers are running (once a session) and stops them, removes the boot service's clock locks and sets the
block's; after the driver stops, however it stops, it removes the locks, and after the session's last block, or a block
that did not succeed, it restarts the boot service and starts the timers it noted. A round's units start one another
(`OnSuccess=`), so a stopped block ends the session. Each block waits at most 5 minutes for the load average to fall
below 1 before its checks, and before it writes `BLOCK_COMPLETE` it runs the report's own checks of the block: a block
the report would not count stops there. Each caps its driver at 26 GiB with no swap and at 3 hours. After a session the
unit files are removed and systemd reloaded.

## Steps

The restore timer, set before the pilot and before each session, restores the card whatever the units do. The driver
refuses to start without it, or when less of its 8 hours is left than the blocks still to run may take. The command is
one line; a line break inside the quotes would split it:

    systemd-run --on-active=8h --unit=qwen4w-restore /bin/sh -c '/usr/bin/nvidia-smi -rgc; /usr/bin/nvidia-smi -rmc; /usr/bin/systemctl try-restart nvidia-overclock.service; if [ -e /run/qwen4w.timers ]; then /usr/bin/xargs -r /usr/bin/systemctl start < /run/qwen4w.timers; /usr/bin/rm -f /run/qwen4w.timers; fi'

1. Copy the repository to the second host at the registration's commit. Check that the two splits have their
   registered sha256, that `results/pilot/` there holds no pilot of a rehearsal and no earlier `/run/qwen4w.log` is
   there, that nobody else is computing on the card, and note the states of the boot service and the timers and the
   clocks the boot service set. At the login screen, its blanking is off (the `gdm` user's
   `org.gnome.desktop.session idle-delay` at 0). Choose a start that keeps `man-db` out of the run where that can be
   done. Before the pilot and each session, hold snap refreshes for the run's length (`snap refresh --hold=8h`, which
   lifts by itself). Ask that nobody use the host's desktop during a session, and tell the host's owner when each will
   run.
2. Run the unit tests on this study's host at that commit and keep their output, the commit on its first line, to go
   with the run's records. They do not run on the second host.
3. Load pilot: set the restore timer; `python3 bench/w_units.py --account NAME --pilot --out DIR`, copy, reload, start
   `qwen4w-pilot`. No connection to the host for 45 minutes. Bring `results/pilot/wload_*` back, read its control with
   `python3 bench/w_control.py results/pilot/wload_<stamp>`, and for a failed one write `CAUSE.txt` and copy it into
   that pilot's directory on the second host too. Stop `qwen4w-restore.timer` and remove the unit.
4. Each session, round 1 to 4: set the restore timer; `python3 bench/w_units.py --account NAME --round R --session
   "$(date +%Y%m%d_%H%M%S)" --pilot-dir <dir> --out DIR`, where `<dir>` is the pilot's absolute path on the second
   host; copy, reload, start the first unit. No connection to the host for 4 hours. Then bring the session and `/run/qwen4w.log`
   back, stop `qwen4w-restore.timer`, remove the units, and check the boot service, the clocks, the power limit and
   the timers are as step 1 found them.
5. On this study's host, first keep an untouched copy of what came back outside the repository until the report is
   committed. Write each session's `ACTIVITY.txt` from the operator's session logs, with the line
   `SSH connections to the second host from the driver's start to its end: N`. Then
   `python3 bench/t_scrub.py results/pilot/wload_* results/w1_* --words FILE`, every pilot and session, failed ones
   among them; FILE as in Phase T. Then `python3 analysis/w_report.py results/w1_*`.
6. After the last session, remove everything under `/var/tmp/qwen4w/`, `/run/qwen4w.log` and the stop file if anyone
   made it, `systemctl reset-failed 'qwen4w-*'`, which clears a stopped block's unit left as failed, lift the
   `apt-mark` hold on the driver and kernel packages set for this phase, and reset the `gdm` user's `idle-delay`.

A refusal before the first server writes no directory; `/run/qwen4w.log` holds what the checks read.

## Stopping a session

Anyone on the host can stop a block by making the file `/var/tmp/qwen4w-stop`; `systemctl stop 'qwen4w-b*.service'`
does the same with root. The session then does not pass, what it holds is kept, and the clocks and timers are restored.
