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
import gc
import os
import select
import signal
import socket
import subprocess
import sys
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
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as c:
            c.connect("\0" + name)
    except OSError:
        # refused, or no socket to ask with (EMFILE): either way no mark is seen, and a fake refuses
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


def popen_pids() -> set[int]:
    """The pids of this process's children that a subprocess.Popen holds and has not reaped: its own,
    which that Popen waits for, and no reaper here may take from it."""
    return {o.pid for o in gc.get_objects() if isinstance(o, subprocess.Popen) and o.returncode is None}


def end_session(p: subprocess.Popen, limit: float | None, on_start=None) -> tuple[str | None, str | None, bool]:
    """Wait up to `limit` s for `p`, which leads a session of its own, to end; then SIGKILL its process
    group, before `p` is reaped: while it is not, its pid, the group's id, is nobody else's. Its pipes are
    read meanwhile. `on_start(p)` runs first, and the group is killed whatever it raises.
    (stdout, stderr, whether the limit was reached)."""
    got: dict[str, str] = {}
    readers = [threading.Thread(target=lambda n=n, f=f: got.__setitem__(n, f.read()), daemon=True)
               for n, f in (("out", p.stdout), ("err", p.stderr)) if f is not None]
    for t in readers:
        t.start()
    timed_out = True
    try:
        if on_start:
            on_start(p)
        fd = os.pidfd_open(p.pid)
        try:
            timed_out = not select.select([fd], [], [], limit)[0]
        finally:
            os.close(fd)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        for t in readers:
            t.join()
        p.wait()
    return got.get("out"), got.get("err"), timed_out


class Adopted:
    """While open, this process is a child subreaper: a process it started whose parent dies becomes its
    child, not init's. stop() kills, by pidfd with the parent checked, every descendant that was not one
    before it opened, reaps them, and returns what it stopped and what is left; none is looked for
    anywhere but below this process. A pid in `keep`, read when stop() runs, so that a list the test
    fills after the span opened counts, is kept with everything below it: a process the test started
    itself and ends itself. Nothing else is kept, whoever started it.

    While it is open a thread reaps each orphan as it ends: a zombie left on this process would read as
    alive to a driver that waits for its session to empty (`pgrep -s`), and the driver would wait for
    good. A zombie child is reaped, by its pid, unless a subprocess.Popen of this process holds it
    unreaped (popen_pids): that one is the test's own, and its Popen reaps it, so that its returncode
    is the real one. Neither the reaper nor stop() reaps one. Whatever stops the thread is kept, and
    stop() lists a thread that ended before it as left.

    A span that ends by an exception stops what is left, as stop() does. Spans nest in one thread; one
    opened from another thread while a span is open is refused, since the subreaper flag and the mark
    are the process's."""
    PR_SET_CHILD_SUBREAPER, PR_GET_CHILD_SUBREAPER = 36, 37
    # the mark, held while any span of this process is open
    _lock = threading.Lock()
    _spans = 0
    _mark: socket.socket | None = None
    _owner: int | None = None          # the thread the open spans belong to
    _was = 0                           # the subreaper flag before the outermost span

    def __init__(self, interval: float = 0.02, keep=()):
        self.interval = interval
        self.keep = keep
        self.environ: dict[int, bytes] = {}
        self.stopped: dict[int, str] = {}

    def __enter__(self):
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.me = os.getpid()
        self.before = {pid for pid, _ in below(self.me)}
        with Adopted._lock:
            if Adopted._spans and Adopted._owner != threading.get_ident():
                raise RuntimeError("a span of Adopted is open in another thread of this process")
            if Adopted._spans == 0:
                was = ctypes.c_int()
                if self.libc.prctl(self.PR_GET_CHILD_SUBREAPER, ctypes.byref(was), 0, 0, 0) != 0:
                    raise OSError(ctypes.get_errno(), "PR_GET_CHILD_SUBREAPER")
                if self.libc.prctl(self.PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
                    raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
                try:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_CLOEXEC)
                    try:
                        s.bind("\0" + mark_of(self.me))
                    except BaseException:
                        s.close()
                        raise
                except BaseException:
                    # nothing of the span is left open: the flag back as it was
                    self.libc.prctl(self.PR_SET_CHILD_SUBREAPER, was.value, 0, 0, 0)
                    raise
                Adopted._mark, Adopted._was, Adopted._owner = s, was.value, threading.get_ident()
            Adopted._spans += 1
        self.first_parent: dict[tuple[int, str], int] = {}
        self.reaper_error: str | None = None
        self.stopped_at_exit: tuple[list[str], list[str]] | None = None
        self.ending = threading.Event()
        self.reaper = threading.Thread(target=self.reap_orphans, daemon=True)
        self.reaper.start()
        return self

    def __exit__(self, exc_type, *exc):
        try:
            if exc_type is not None:
                # a span left by an exception stops what is left, as a `finally` with stop() would
                self.stopped_at_exit = self.stop()
        finally:
            self.end_reaper()
            with Adopted._lock:
                Adopted._spans -= 1
                if Adopted._spans == 0:
                    Adopted._mark.close()
                    Adopted._mark, Adopted._owner = None, None
                    self.libc.prctl(self.PR_SET_CHILD_SUBREAPER, Adopted._was, 0, 0, 0)

    def end_reaper(self) -> None:
        self.ending.set()
        self.reaper.join()

    def first(self, pid: int, parent: int, st: list[str]) -> int:
        return self.first_parent.setdefault((pid, st[19]), parent)

    def orphan(self, pid: int, st: list[str]) -> bool:
        """A child of this process that no Popen of it holds: first seen below another parent, or, seen
        first as a child, one that no Popen started (an orphan that leads a session of its own and was
        born and orphaned between two looks)."""
        return self.first(pid, self.me, st) != self.me or pid not in popen_pids()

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
        """What stop() would stop: what was not below this process before, and is not kept, nor a child a
        Popen holds that has already ended (a zombie its Popen reaps)."""
        found = below(self.me)
        kept = self.mine(found)
        held = popen_pids()
        return [(pid, parent) for pid, parent in found if pid not in self.before and pid not in kept
                and not (parent == self.me and pid in held and (stat(pid) or ["Z"])[0] == "Z")]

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
            # this process's own children are reaped here, each by its pid, never any other, and never
            # one a Popen holds: its Popen reaps it, with its real returncode
            held = popen_pids()
            for pid, parent in new:
                if parent == self.me and pid not in held:
                    with contextlib.suppress(ChildProcessError):
                        os.waitpid(pid, os.WNOHANG)
            time.sleep(0.05)
        self.stopped.update(stopped)
        left = [f"pid {pid}: {cmdline(pid)[:100]}" for pid, _ in self.left()]
        if early is not None:
            left.append(f"the reaper ended early: {early}")
        return sorted(stopped.values()), left


def _forget_mark_in_child() -> None:
    """In a child forked inside a span: the mark is the parent's, and the child holds no span. Its copy of
    the mark's socket is closed, or the name would stay bound after the parent's span ends."""
    if Adopted._mark is not None:
        Adopted._mark.close()
    Adopted._mark, Adopted._spans, Adopted._owner = None, 0, None


os.register_at_fork(after_in_child=_forget_mark_in_child)


def below_of(pid: int, top: int) -> bool:
    """Whether `top` is among the processes above `pid`."""
    cur = pid
    for _ in range(64):
        st = stat(cur)
        if st is None:
            return False
        cur = int(st[1])
        if cur == top:
            return True
        if cur <= 1:
            return False
    return False


def kill_held(pid: int, parent: int | None) -> bool:
    """SIGKILL `pid` through a pidfd, once the pidfd holds it and its parent is `parent` (any, if None)."""
    try:
        fd = os.pidfd_open(pid)
    except OSError:
        return False
    try:
        st = stat(pid)
        if st is None or (parent is not None and int(st[1]) != parent):
            return False
        signal.pidfd_send_signal(fd, signal.SIGKILL)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def stop_spawned(under: str, pidfiles: list[str]) -> int:
    """`python3 tests/descent.py stop-spawned UNDER PIDFILE...`: the process each file names, with what is
    below it, SIGKILLed through pidfds, but only once it is found to lead its process group and to be below
    the nearest process above this one whose command line holds UNDER (the driver that started it). A pid
    read from a file names whoever holds it now: one that is not so is left alone, and named. 0 when every
    one was stopped, 1 when one was not."""
    top = os.getppid()
    while top > 1 and under not in cmdline(top):
        st = stat(top)
        top = int(st[1]) if st else 0
    if top <= 1:
        print(f"stop-spawned: no process above this one runs {under}", file=sys.stderr)
        return 1
    rc = 0
    for f in pidfiles:
        try:
            pid = int(Path(f).read_text().split()[0])
        except (OSError, ValueError, IndexError):
            print(f"stop-spawned: {f} names no pid", file=sys.stderr)
            rc = 1
            continue
        try:
            fd = os.pidfd_open(pid)
        except OSError:
            print(f"stop-spawned: pid {pid} ({f}) is gone", file=sys.stderr)
            rc = 1
            continue
        try:
            st = stat(pid)
            if st is None or int(st[2]) != pid or not below_of(pid, top):
                print(f"stop-spawned: pid {pid} ({f}) is not a group leader below {under}'s process {top}",
                      file=sys.stderr)
                rc = 1
                continue
            # what is below it first, deepest first, each with its parent checked; then it, held by the fd
            for child, parent in reversed(below(pid)):
                kill_held(child, parent)
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        except OSError:
            rc = 1
        finally:
            os.close(fd)
    return rc


if __name__ == "__main__":
    if sys.argv[1:2] == ["stop-spawned"] and len(sys.argv) >= 4:
        sys.exit(stop_spawned(sys.argv[2], sys.argv[3:]))
    print("usage: descent.py stop-spawned UNDER PIDFILE...", file=sys.stderr)
    sys.exit(2)
