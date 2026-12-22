"""A process this run started, signalled by its identity and never by a name, an environment, a session or a
process group searched over the host.

An identity is (pid, ino): the pid and the inode of the pidfd that names it (`os.fstat(pidfd).st_ino`), which the
kernel's pidfs gives a process for the whole boot (Linux 6.9 and later; this host runs 6.12). A pid is reused once
its process is reaped; the inode is not. Every signal goes through a pidfd opened on the pid and checked against the
recorded inode first, so a process that ended, and one that took its pid since, are both "gone" and never signalled.

The drivers (bench/run_*.sh) and the runner record what they start in identity files: one line a process,
`PID INO WHAT`.

    own_signal.py --ino PID                  print PID's inode (exit 3 when it is gone)
    own_signal.py --record FILE WHAT PID     append PID's identity to FILE (exit 3 when it is gone)
    own_signal.py PID INO SIG                signal that identity (exit 3 when it is gone)
    own_signal.py --alive PID INO            exit 0 while that identity runs, 3 once it is gone
    own_signal.py --file SIG FILE...         signal every identity the files hold; print what each got
    own_signal.py --living FILE...           print every identity the files hold that still runs
                                             (exit 1 when any does): the run's leak check
    own_signal.py --tree SIG FILE...         signal each recorded process and its descendants in its own
                                             session (as `pkill -s` reached them, never another session's
                                             process, a server the runner started in its own): each pinned
                                             by a pidfd and stopped as it is found, so none forks away
                                             unseen, then signalled, then continued
    own_signal.py --stop WAIT_S FILE...      TERM the trees (`--tree`), wait up to WAIT_S for every
                                             process pinned to exit, KILL what is left: a driver's `stop`
    own_signal.py --any-named NAME           print the pids of processes whose comm is NAME (exit 1 when
                                             any): a refusal before a run, read only; it never signals

A pid that is not a whole number above 1, or an inode that is not a whole number above 0, is refused (exit 2):
`kill 0`, `kill -1` and `pkill -s 0` reach the caller's own group or every process.
"""
from __future__ import annotations

import errno
import os
import select
import signal
import sys
from pathlib import Path

GONE, REFUSED = 3, 2


class Refused(ValueError):
    """A pid or an inode that names no one process: 0, 1, a negative or not a number."""


def whole(x, low: int, what: str) -> int:
    s = str(x).strip()
    if not s.isascii() or not s.isdigit() or int(s) < low:
        raise Refused(f"{what} {x!r} is not a whole number of at least {low}")
    return int(s)


def open_pid(pid) -> int | None:
    """A pidfd for pid, or None when there is no such process."""
    pid = whole(pid, 2, "pid")
    try:
        return os.pidfd_open(pid)
    except ProcessLookupError:
        return None
    except OSError as e:
        # EINVAL: the pid names no process that a pidfd can be opened on: a session or group leader that has died
        # while its id is still a session's or a group's, or a thread's id. Gone, as the recorded process is
        if e.errno == errno.EINVAL:
            return None
        raise


def ino_of(fd: int) -> int:
    return os.fstat(fd).st_ino


def identity(pid) -> int | None:
    """pid's inode, or None when it is gone."""
    fd = open_pid(pid)
    if fd is None:
        return None
    try:
        return ino_of(fd)
    finally:
        os.close(fd)


def exited(fd: int, timeout: float = 0.0) -> bool:
    """Whether the process the pidfd names has exited (a zombie has), waiting up to timeout seconds."""
    p = select.poll()
    p.register(fd, select.POLLIN)
    return bool(p.poll(max(0, int(timeout * 1000))))


def opened(pid, ino) -> int | None:
    """A pidfd for the recorded identity, or None when it is gone (no such pid, or the pid is another
    process's now)."""
    ino = whole(ino, 1, "inode")
    fd = open_pid(pid)
    if fd is None:
        return None
    if ino_of(fd) != ino:
        os.close(fd)
        return None
    return fd


def alive(pid, ino) -> bool:
    fd = opened(pid, ino)
    if fd is None:
        return False
    try:
        return not exited(fd)
    finally:
        os.close(fd)


def signum(sig) -> int:
    s = str(sig).strip().upper()
    if s.isdigit():
        n = int(s)
        if n < 1:
            raise Refused(f"signal {sig!r} is not a signal")
        return n
    s = s if s.startswith("SIG") else "SIG" + s
    try:
        return int(getattr(signal, s))
    except AttributeError:
        raise Refused(f"signal {sig!r} is not a signal") from None


def send(pid, ino, sig) -> bool:
    """Signal the recorded identity through its pidfd: True when signalled, False when it is gone."""
    n = signum(sig)
    fd = opened(pid, ino)
    if fd is None:
        return False
    try:
        signal.pidfd_send_signal(fd, n)
        return True
    except ProcessLookupError:
        return False
    finally:
        os.close(fd)


def record(path: Path, what: str, pid) -> int | None:
    """Append pid's identity to path; its inode, or None when it is gone."""
    ino = identity(pid)
    if ino is None:
        return None
    if not what or any(c.isspace() for c in what):
        raise Refused(f"a record's name {what!r} is empty or holds a space")
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(f"{whole(pid, 2, 'pid')} {ino} {what}\n")
    return ino


def read(paths) -> list[tuple[int, int, str]]:
    """Every identity the files hold, in order, a file that does not exist holding none. A line that does not
    read as one is refused: a truncated record must not become `kill 0`."""
    out = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 3:
                raise Refused(f"{p}: {line!r} is not `PID INO WHAT`")
            out.append((whole(parts[0], 2, "pid"), whole(parts[1], 1, "inode"), parts[2]))
    return out


def stat_of(pid: int, proc: Path = Path("/proc")) -> tuple[int, int] | None:
    """(ppid, session id) from /proc/PID/stat, or None."""
    try:
        st = (proc / str(pid) / "stat").read_text()
        f = st[st.rindex(")") + 2:].split()
        return int(f[1]), int(f[3])
    except (OSError, ValueError, IndexError):
        return None


def pin_tree(pid: int, ino: int, sig_found: int | None, proc: Path = Path("/proc")) -> dict[int, int]:
    """{pid: pidfd} of the recorded identity and every descendant in its session, read from /proc by parent:
    each child is pinned by a pidfd opened on it and then read again, so a pid that changed hands between the
    reading and the opening is dropped, and (sig_found) stopped as it is found, so a stopped process cannot fork a
    child that the walk misses. What it does not cover: a process the signal did not reach (a setuid child, which
    PermissionError leaves running), and a process that exits by itself before the walk reads its children,
    whose children go to another parent and are not found by parent. A process in uninterruptible sleep (state
    D) stops only when it wakes, so each one adds up to `stopped`'s limit, 2 s, to a walk."""
    fd = opened(pid, ino)
    if fd is None:
        return {}
    pinned = {pid: fd}
    st = stat_of(pid, proc)
    if st is None:
        return pinned
    sid = st[1]
    if sig_found is not None and _sent(fd, sig_found) and sig_found == signal.SIGSTOP:
        stopped(pid, fd, proc)
    while True:
        new = []
        for d in proc.iterdir():
            if not d.name.isdigit() or int(d.name) in pinned:
                continue
            st = stat_of(int(d.name), proc)
            if st is None or st[0] not in pinned or st[1] != sid:
                continue
            try:
                cfd = os.pidfd_open(int(d.name))
            except ProcessLookupError:
                continue
            # read again with the pid pinned: still the child of a pinned process, in the session
            again = stat_of(int(d.name), proc)
            if again is None or again[0] not in pinned or again[1] != sid:
                os.close(cfd)
                continue
            new.append((int(d.name), cfd))
        if not new:
            return pinned
        sent = []
        for c, cfd in new:
            pinned[c] = cfd
            if sig_found is not None and _sent(cfd, sig_found):
                sent.append((c, cfd))
        if sig_found == signal.SIGSTOP:
            # only those the signal reached: one it did not would be waited for to the limit, for nothing
            for c, cfd in sent:
                stopped(c, cfd, proc)


def stopped(pid: int, fd: int, proc: Path = Path("/proc"), limit: float = 2.0) -> None:
    """Until the process a SIGSTOP was sent to has stopped (or exited), up to `limit` s: the signal is
    delivered when it next runs, and until then it may fork a child that a scan already made would miss."""
    import time
    end = time.monotonic() + limit
    while time.monotonic() < end and not exited(fd):
        try:
            st = (proc / str(pid) / "stat").read_text()
            if st[st.rindex(")") + 2] in "TtZX":
                return
        except (OSError, ValueError, IndexError):
            return
        time.sleep(0.001)


class _quiet:
    """ProcessLookupError (exited meanwhile) and PermissionError (a setuid child) are not errors here."""

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        return kind is not None and issubclass(kind, (ProcessLookupError, PermissionError))


def _sent(fd: int, sig) -> bool:
    """Send sig through the pidfd; False when it did not go: exited meanwhile, or not this user's to signal."""
    try:
        signal.pidfd_send_signal(fd, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def tree_signal(pid: int, ino: int, sig) -> dict[int, int]:
    """Signal the identity's tree (`pin_tree`), then continue it; the pinned {pid: pidfd}."""
    n = signum(sig)
    stopping = n not in (signal.SIGSTOP, signal.SIGKILL)
    pinned = pin_tree(pid, ino, signal.SIGSTOP if n != signal.SIGKILL else None)
    for fd in pinned.values():
        with _quiet():
            signal.pidfd_send_signal(fd, n)
    if stopping:
        for fd in pinned.values():
            with _quiet():
                signal.pidfd_send_signal(fd, signal.SIGCONT)
    return pinned


def stop_trees(ids, wait_s: float, sleep=None) -> list[str]:
    """TERM each identity's tree, wait up to wait_s for every pinned process to exit, then KILL what is left and
    whatever the survivors forked meanwhile. What happened, a line an identity."""
    import time
    out, held = [], []
    for pid, ino, what in ids:
        pinned = tree_signal(pid, ino, signal.SIGTERM)
        held.append((pid, ino, what, pinned))
        out.append(f"{what} {pid}: " + (f"TERM to {len(pinned)}" if pinned else "gone"))
    end = time.monotonic() + wait_s
    while time.monotonic() < end and any(not exited(fd) for *_, p in held for fd in p.values()):
        time.sleep(0.1)
    for pid, ino, what, pinned in held:
        left = {c: fd for c, fd in pinned.items() if not exited(fd)}
        if left:
            # what the survivors forked meanwhile, pinned and stopped before any of them is killed: once a
            # parent dies its children go to another parent, where the walk by parent would not find them
            more = {}
            for c, fd in left.items():
                for k, v in pin_tree(c, ino_of(fd), signal.SIGSTOP).items():
                    if k in pinned or k in more:
                        os.close(v)
                    else:
                        more[k] = v
            for fd in [*left.values(), *more.values()]:
                with _quiet():
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
            out.append(f"{what} {pid}: KILL to {len(left) + len(more)} after {wait_s:g} s")
            pinned.update(more)
        for fd in pinned.values():
            os.close(fd)
    return out


def named(name: str, proc: Path = Path("/proc")) -> list[int]:
    """Pids whose comm is name: for a refusal before a run only, never for a signal."""
    out = []
    for d in proc.iterdir():
        if d.name.isdigit():
            try:
                if (d / "comm").read_text().strip() == name:
                    out.append(int(d.name))
            except OSError:
                continue
    return sorted(out)


def main(argv: list[str]) -> int:
    try:
        if argv[:1] == ["--ino"] and len(argv) == 2:
            ino = identity(argv[1])
            if ino is None:
                return GONE
            print(ino)
            return 0
        if argv[:1] == ["--record"] and len(argv) == 4:
            return 0 if record(Path(argv[1]), argv[2], argv[3]) is not None else GONE
        if argv[:1] == ["--alive"] and len(argv) == 3:
            return 0 if alive(argv[1], argv[2]) else GONE
        if argv[:1] == ["--file"] and len(argv) >= 3:
            for pid, ino, what in read(argv[2:]):
                print(f"{what} {pid}: {'signalled ' + argv[1] if send(pid, ino, argv[1]) else 'gone'}")
            return 0
        if argv[:1] == ["--living"] and len(argv) >= 2:
            left = [(pid, ino, what) for pid, ino, what in read(argv[1:]) if alive(pid, ino)]
            for pid, ino, what in left:
                print(f"{what} {pid} {ino}")
            return 1 if left else 0
        if argv[:1] == ["--tree"] and len(argv) >= 3:
            for pid, ino, what in read(argv[2:]):
                pinned = tree_signal(pid, ino, argv[1])
                print(f"{what} {pid}: " + (f"{argv[1]} to {len(pinned)}" if pinned else "gone"))
                for fd in pinned.values():
                    os.close(fd)
            return 0
        if argv[:1] == ["--stop"] and len(argv) >= 3:
            wait_s = float(argv[1])
            for line in stop_trees(read(argv[2:]), wait_s):
                print(line)
            return 0
        if argv[:1] == ["--any-named"] and len(argv) == 2:
            got = named(argv[1])
            for p in got:
                print(p)
            return 1 if got else 0
        if len(argv) == 3 and not argv[0].startswith("-"):
            return 0 if send(*argv) else GONE
    except Refused as e:
        print(f"own_signal.py: refused: {e}", file=sys.stderr)
        return REFUSED
    print(__doc__.split("\n\n")[2], file=sys.stderr)
    return REFUSED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
