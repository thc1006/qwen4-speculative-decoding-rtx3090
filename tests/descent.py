"""Processes found by descent from this one, never by scanning the host.

Adopted makes this process a child subreaper for a span, so that what it starts stays below it even when
the parent of a process dies, reaps the orphans that end meanwhile, and stops what is left at the end.
signal_descendant signals one pid only once a pidfd holds it and it is found below this process.

While a span is open, this process holds an abstract unix socket named for its pid and start time (its
mark). adopted_ancestor, which a fake server calls as it starts, finds the nearest process above the
caller that holds one: a fake with none above it would be stopped by nothing, and refuses to run.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import socket
import threading
import time
from pathlib import Path


def stat(pid: int) -> list[str] | None:
    """/proc/PID/stat from the state on: [state, ppid, pgrp, session, ...]; the start time is [19]."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None


def children(pid: int) -> list[int]:
    out = []
    with contextlib.suppress(OSError):
        for t in Path(f"/proc/{pid}/task").iterdir():
            with contextlib.suppress(OSError):
                out += [int(c) for c in (t / "children").read_text().split()]
    return out


def below(top: int) -> list[tuple[int, int]]:
    """(pid, parent) for every descendant of `top`, its own children first."""
    out, todo = [], [top]
    while todo:
        parent = todo.pop(0)
        for c in children(parent):
            out.append((c, parent))
            todo.append(c)
    return out


def cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return ""


MARK = "qwen4-adopted"


def mark_of(pid: int) -> str | None:
    """The name of the mark `pid` holds while it has a span open: its pid namespace, pid and start time, so
    that a process of another namespace on the same network namespace is not taken for it."""
    st = stat(pid)
    try:
        ns = os.readlink(f"/proc/{pid}/ns/pid").split("[")[1].rstrip("]")
    except (OSError, IndexError):
        return None
    return None if st is None or len(st) < 20 else f"{MARK}-{ns}-{pid}-{st[19]}"


def holds_mark(pid: int) -> bool:
    """Whether `pid` holds its mark now: a datagram socket connects to a bound name and is refused by one
    that is not. Never /proc/net/unix, whose read in pages skips a socket now and then while others are
    made and closed (8 reads in 7,747 missed one bound socket among 3,000, with sockets churning beside)."""
    name = mark_of(pid)
    if name is None:
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as c:
        try:
            c.connect("\0" + name)
        except OSError:
            return False
    return True


def adopted_ancestor() -> int | None:
    """The nearest process above this one that holds its mark (a span of Adopted open), or None."""
    pid = os.getppid()
    for _ in range(64):
        if pid < 1:
            break
        if holds_mark(pid):
            return pid
        st = stat(pid)
        if st is None:
            break
        pid = int(st[1])
    return None


def signal_descendant(pid: int, sig: int) -> None:
    """Send `sig` to `pid` through a pidfd, once the pidfd holds it and its parents lead up to this
    process; AssertionError when it is not below this process (gone, or a pid now another's)."""
    fd = os.pidfd_open(pid)
    try:
        me, cur = os.getpid(), pid
        for _ in range(64):
            st = stat(cur)
            if st is None:
                break
            cur = int(st[1])
            if cur == me:
                signal.pidfd_send_signal(fd, sig)
                return
            if cur <= 1:
                break
        raise AssertionError(f"pid {pid} is not below this process")
    finally:
        os.close(fd)


class Adopted:
    """While open, this process is a child subreaper: a process it started whose parent dies becomes its
    child, not init's. stop() kills, by pidfd with the parent checked, every descendant that was not one
    before it opened, reaps them, and returns what it stopped and what is left; none is looked for
    anywhere but below this process. A pid in `keep`, read when stop() runs, so that a list the test
    fills after the span opened counts, is kept with everything below it: a process the test started
    itself and ends itself. Nothing else is kept, whoever started it.

    While it is open a thread reaps each orphan as it ends: a zombie left on this process would read as
    alive to a driver that waits for its session to empty (`pgrep -s`), and the driver would wait for
    good. A zombie child is reaped, by its pid, when it was first seen below another parent (keyed by
    pid and start time), or when it is in a session it does not lead and that is not this process's:
    one born and orphaned between two looks is seen first as a child. A child this process forked
    itself, which a Popen waits for, is in this process's session or leads one of its own (a Popen
    with start_new_session), and is never reaped here. Whatever stops the thread is kept, and stop()
    lists a thread that ended before it as left."""
    PR_SET_CHILD_SUBREAPER, PR_GET_CHILD_SUBREAPER = 36, 37
    # the mark, held while any span of this process is open
    _lock = threading.Lock()
    _spans = 0
    _mark: socket.socket | None = None

    def __init__(self, interval: float = 0.02, keep=()):
        self.interval = interval
        self.keep = keep
        self.environ: dict[int, bytes] = {}
        self.stopped: dict[int, str] = {}

    def __enter__(self):
        self.libc = ctypes.CDLL(None, use_errno=True)
        was = ctypes.c_int()
        if self.libc.prctl(self.PR_GET_CHILD_SUBREAPER, ctypes.byref(was), 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_GET_CHILD_SUBREAPER")
        self.was = was.value
        self.me, self.my_sid = os.getpid(), os.getsid(0)
        self.before = {pid for pid, _ in below(self.me)}
        if self.libc.prctl(self.PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
        self.first_parent: dict[tuple[int, str], int] = {}
        self.reaper_error: str | None = None
        self.ending = threading.Event()
        self.reaper = threading.Thread(target=self.reap_orphans, daemon=True)
        self.reaper.start()
        with Adopted._lock:
            if Adopted._spans == 0:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                s.bind("\0" + mark_of(self.me))
                Adopted._mark = s
            Adopted._spans += 1
        return self

    def __exit__(self, *exc):
        self.end_reaper()
        self.libc.prctl(self.PR_SET_CHILD_SUBREAPER, self.was, 0, 0, 0)
        with Adopted._lock:
            Adopted._spans -= 1
            if Adopted._spans == 0:
                Adopted._mark.close()
                Adopted._mark = None

    def end_reaper(self) -> None:
        self.ending.set()
        self.reaper.join()

    def first(self, pid: int, parent: int, st: list[str]) -> int:
        return self.first_parent.setdefault((pid, st[19]), parent)

    def orphan(self, pid: int, st: list[str]) -> bool:
        """A child of this process that it did not fork itself: first seen below another parent, or in a
        session it does not lead and that is not this process's."""
        return self.first(pid, self.me, st) != self.me or int(st[3]) not in (pid, self.my_sid)

    def look(self) -> None:
        for pid, parent in below(self.me):
            st = stat(pid)
            if pid in self.before or st is None or len(st) < 20:
                continue
            self.first(pid, parent, st)
            if parent == self.me and st[0] == "Z" and self.orphan(pid, st):
                with contextlib.suppress(ChildProcessError):
                    os.waitpid(pid, os.WNOHANG)

    def reap_orphans(self) -> None:
        try:
            while not self.ending.wait(self.interval):
                self.look()
        except BaseException as e:  # noqa: BLE001 - kept, and listed by stop()
            self.reaper_error = repr(e)

    def mine(self, found: list[tuple[int, int]]) -> set[int]:
        """Of `found` (one look below this process), what stop() leaves alone: the processes there before
        it opened, and those in `keep`; and what is below either, which is theirs."""
        keep = set(self.keep)
        kept = {pid for pid, _ in found if pid in self.before or pid in keep}
        for pid, parent in found:          # children first: a parent is classed before its children
            if parent in kept:
                kept.add(pid)
        return kept

    def left(self) -> list[tuple[int, int]]:
        found = below(self.me)
        kept = self.mine(found)
        return [(pid, parent) for pid, parent in found if pid not in self.before and pid not in kept]

    def stop(self, secs: float = 10.0, grace: float = 0.0) -> tuple[list[str], list[str]]:
        """(the command lines of what it stopped, what is left). It never raises on a system call's
        error (OSError, ValueError), so that a cleanup in a `finally` cannot hide the failure that
        brought it there; any other exception is a bug in this class, and it lets that through, so
        that a broken cleanup is loud. What would be stopped is first given
        `grace` seconds to end by itself, the reaper still reaping. The pids it stopped, with their
        command lines, are added to self.stopped."""
        early = None if self.reaper.is_alive() or self.ending.is_set() else \
            (self.reaper_error or "it ended with no error")
        deadline = time.monotonic() + grace
        while self.reaper.is_alive() and time.monotonic() < deadline and \
                any((stat(pid) or ["Z"])[0] != "Z" for pid, _ in self.left()):
            time.sleep(0.05)
        self.end_reaper()
        self.look()
        stopped: dict[int, str] = {}
        deadline = time.monotonic() + secs
        while True:
            new = self.left()
            if not new or time.monotonic() >= deadline:
                break
            for pid, parent in new:
                try:
                    fd = os.pidfd_open(pid)
                except OSError:
                    continue
                try:
                    st = stat(pid)
                    if st is not None and int(st[1]) == parent and st[0] != "Z":
                        if pid not in stopped:
                            stopped[pid] = cmdline(pid)
                            with contextlib.suppress(OSError):
                                self.environ[pid] = Path(f"/proc/{pid}/environ").read_bytes()
                        signal.pidfd_send_signal(fd, signal.SIGKILL)
                except (OSError, ValueError):
                    pass
                finally:
                    os.close(fd)
            # this process's own children are reaped here, each by its pid, never any other
            for pid, parent in new:
                if parent == self.me:
                    with contextlib.suppress(ChildProcessError):
                        os.waitpid(pid, os.WNOHANG)
            time.sleep(0.05)
        self.stopped.update(stopped)
        left = [f"pid {pid}: {cmdline(pid)[:100]}" for pid, _ in self.left()]
        if early is not None:
            left.append(f"the reaper ended early: {early}")
        return sorted(stopped.values()), left
