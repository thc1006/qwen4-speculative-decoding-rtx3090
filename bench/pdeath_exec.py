"""Exec a command that dies with the thread that started it.

    python3 -I -S bench/pdeath_exec.py EXPECTED_PPID -- CMD ARG...

It asks the kernel to send it SIGKILL when the thread that created it exits (`prctl(PR_SET_PDEATHSIG, SIGKILL)`),
checks that its parent is still EXPECTED_PPID (the runner may have died before the request took: exit 125), and
execs CMD in place, which keeps its pid and the request through `taskset` and `llama-server` (neither is setuid,
which would clear it). bench/retest_runner.py starts every server through it, from its main thread: the signal
follows the creating thread, not the process. The server's recorded argv is CMD alone; the runner records this
wrapper apart from it.

No preexec_fn: it is not safe in a process with threads.
"""
from __future__ import annotations

import ctypes
import os
import signal
import sys

PR_SET_PDEATHSIG = 1


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] != "--" or not argv[0].isdigit():
        print("usage: pdeath_exec.py EXPECTED_PPID -- CMD [ARG...]", file=sys.stderr)
        return 2
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:
        print(f"pdeath_exec.py: prctl failed: {os.strerror(ctypes.get_errno())}", file=sys.stderr)
        return 126
    if os.getppid() != int(argv[0]):
        # the parent died before the request took: no one is left to stop what this would start
        return 125
    os.execvp(argv[2], argv[2:])
    return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
