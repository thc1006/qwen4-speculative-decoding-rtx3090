"""Exec a command that dies with the thread that started it.

    python3 -I -S bench/pdeath_exec.py EXPECTED_PPID [--record FILE] -- CMD ARG...

It asks the kernel to send it SIGKILL when the thread that created it exits (`prctl(PR_SET_PDEATHSIG, SIGKILL)`),
checks that its parent is still EXPECTED_PPID (the runner may have died before the request took: exit 125),
appends its own identity to FILE when given (`PID INO server`, bench/own_signal.py's form: the pid and the
inode of a pidfd on itself, which the exec keeps), so the process is recorded before it is the server, puts
SIGPIPE and SIGXFSZ back to their defaults (Python ignores both, and an exec keeps what is ignored), and execs
CMD in place, which keeps its pid and the request through `taskset` and `llama-server` (neither is setuid, which
would clear it). bench/retest_runner.py starts every server through it, from its main thread: the signal follows
the creating thread, not the process. The server's recorded argv is CMD alone; the runner records this wrapper
apart from it (OUT/server_launcher.txt). It adds the start of a Python interpreter to a server's start, about
10 ms on the bench host (`/usr/bin/time`, to its 10 ms resolution). With BENCH_OWNED set, as every driver sets
it, most of that is spent before the record is written, inside own_spawn's wait for it, so before ready_s's
clock starts (wait_health); only what follows the record, the exec, falls in ready_s. Without BENCH_OWNED,
own_spawn does not wait, and all of it falls in ready_s.

No preexec_fn: it is not safe in a process with threads.
"""
from __future__ import annotations

import ctypes
import os
import signal
import sys

PR_SET_PDEATHSIG = 1


def main(argv: list[str]) -> int:
    record = None
    if len(argv) >= 3 and argv[1] == "--record":
        record, argv = argv[2], argv[:1] + argv[3:]
    if len(argv) < 3 or argv[1] != "--" or not argv[0].isdigit():
        print("usage: pdeath_exec.py EXPECTED_PPID [--record FILE] -- CMD [ARG...]", file=sys.stderr)
        return 2
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:
        print(f"pdeath_exec.py: prctl failed: {os.strerror(ctypes.get_errno())}", file=sys.stderr)
        return 126
    if os.getppid() != int(argv[0]):
        # the parent died before the request took: no one is left to stop what this would start
        return 125
    if record:
        fd = os.pidfd_open(os.getpid())
        try:
            with open(record, "a", encoding="utf-8") as f:
                f.write(f"{os.getpid()} {os.fstat(fd).st_ino} server\n")
        finally:
            os.close(fd)
    for sig in (signal.SIGPIPE, signal.SIGXFSZ):
        signal.signal(sig, signal.SIG_DFL)
    os.execvp(argv[2], argv[2:])
    return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
