"""Nothing outside the driver waits in a loop on the host.

    python3 bench/quiet_host.py --driver PID
        the host now: every offender with its command line on stdout, exit 1
        if there is one (bench/run_d.sh's preflight, before the run exists)
    python3 bench/quiet_host.py --driver PID --end PS_START PS_END
        the host now and the two ps snapshots of the run, every offender
        without its command line, or "none", on stdout (HOST_ACTIVITY.txt);
        exit 1 if there is one

An offender is a process outside the driver's own tree (the driver, what it
started, and the processes it was started from) that is a `sleep`, `pgrep`,
`watch` or `inotifywait`, or a shell whose command line holds `while ` or
`until `. Two such loops ran through A2 and all of Phase D: each waited on a
`pgrep -f` that matched its own command line, so it never ended, and both were
in ps_start.txt where nobody read them.

The snapshots hold process names only (`ps -eo pid,ppid,etimes,pcpu,comm`), so
from them only the names are checked; the shell rule needs the command line,
which is read from the host itself and never written to a file.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

WAITERS = {"sleep", "pgrep", "watch", "inotifywait"}
SHELLS = {"bash", "sh", "dash", "zsh", "ksh", "mksh", "fish"}
LOOP = re.compile(r"(?:^|[\s;&|(])(?:while|until) ")


def is_offender(comm: str, cmdline: str | None) -> str | None:
    """Why a process is one, or None."""
    if comm in WAITERS:
        return comm
    if comm in SHELLS and cmdline is not None and LOOP.search(cmdline):
        return f"{comm}, a shell running a while or until loop"
    return None


def read_host(proc: Path, only_env: str | None):
    """{pid: (ppid, elapsed s, comm, cmdline)} from a /proc tree."""
    try:
        uptime = float((proc / "uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        uptime = None
    tick = os.sysconf("SC_CLK_TCK")
    out = {}
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
            comm = (d / "comm").read_text().strip()
            cmdline = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue                       # it ended while being read
        fields = stat[stat.rindex(")") + 2:].split()
        ppid, start = int(fields[1]), int(fields[19])
        if only_env is not None:
            try:
                env = (d / "environ").read_bytes().split(b"\0")
            except OSError:
                continue
            if only_env.encode() not in env:
                continue
        elapsed = int(uptime - start / tick) if uptime is not None else None
        out[int(d.name)] = (ppid, elapsed, comm, cmdline)
    return out


def read_ps(path: Path):
    """{pid: (ppid, elapsed s, comm, None)} from `ps -eo pid,ppid,etimes,pcpu,comm`."""
    out = {}
    for line in path.read_text(errors="replace").splitlines()[1:]:
        parts = line.split(None, 4)
        if len(parts) == 5 and parts[0].isdigit() and parts[1].isdigit():
            out[int(parts[0])] = (int(parts[1]), int(parts[2]) if parts[2].isdigit() else None, parts[4], None)
    return out


def tree(procs: dict, driver: int) -> set[int]:
    """The driver, every process it started, and the ones it was started from."""
    up, p = set(), procs.get(driver, (None,))[0]
    while p and p not in up and p != driver:
        up.add(p)
        p = procs.get(p, (None,))[0]
    down, grew = {driver}, True
    while grew:
        grew = False
        for pid, (ppid, *_) in procs.items():
            if pid not in down and ppid in down:
                down.add(pid)
                grew = True
    return down | up


def offenders(procs: dict, driver: int, keep=None) -> list[tuple[int, int, int | None, str, str | None]]:
    own = tree(procs, driver)
    out = []
    for pid, (ppid, elapsed, comm, cmdline) in sorted(procs.items()):
        why = is_offender(comm, cmdline)
        if why and pid not in own and pid != os.getpid() and (keep is None or pid in keep):
            out.append((pid, ppid, elapsed, why, cmdline))
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", type=int, required=True)
    ap.add_argument("--end", nargs=2, metavar=("PS_START", "PS_END"))
    ap.add_argument("--proc", default="/proc")
    # the stub kit's: only processes whose environment holds this entry
    ap.add_argument("--only-env")
    a = ap.parse_args(argv)
    host = read_host(Path(a.proc), a.only_env)
    now = offenders(host, a.driver)
    if not a.end:
        for pid, ppid, el, why, cmd in now:
            print(f"pid {pid} ppid {ppid} elapsed {el} s: {why}: {cmd}")
        return 1 if now else 0
    lines = []
    for label, path in (("at the start (ps_start.txt)", a.end[0]), ("at the end (ps_end.txt)", a.end[1])):
        snap = read_ps(Path(path)) if Path(path).exists() else None
        if snap is None:
            lines.append(f"{label}: no snapshot")
            continue
        # with the kit's filter, only processes the host still shows with that entry
        keep = set(host) if a.only_env is not None else None
        for pid, ppid, el, why, _ in offenders(snap, a.driver, keep):
            lines.append(f"{label}: pid {pid} ppid {ppid} elapsed {el} s comm {why}")
    for pid, ppid, el, why, _ in now:
        lines.append(f"at the end, the host itself: pid {pid} ppid {ppid} elapsed {el} s comm {why}")
    print("\n".join(lines) if lines else
          "none: no process outside the driver's tree was a sleep, pgrep, watch or inotifywait, "
          "or a shell running a while or until loop, at the start or the end")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
