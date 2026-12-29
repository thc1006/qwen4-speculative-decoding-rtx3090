#!/usr/bin/env python3
"""Phase T's kernel log reader for the second host: the NVRM lines since a time, without root.

    python3 bench/t_klog.py SINCE_EPOCH_SECONDS

`journalctl -k` as an account in group adm. The host's name is replaced by <host>, every process's name by <name>, and
a card's serial number and UUID by <serial> and <uuid>; a server is tied to its lines by its pid. Exit 0 with the
lines, or with "-- No entries --" when there are none (journalctl -g exits 1 then); exit 2 when the log cannot be read.
Python 3 standard library only.
"""
from __future__ import annotations

import re
import subprocess
import sys

NONE = "-- No entries --"
# short-iso: the time, the host's name, `kernel:`
HOST = re.compile(r"^(\d{4}-\d\d-\d\dT\S+) \S+ (kernel:)")
# a process name may hold spaces; it ends at the next comma or the line's end
NAME = re.compile(r"\bname=[^,]*")
SERIAL = re.compile(r"(Serial Number: )\S+")
UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def command(since: int) -> list[str]:
    return ["journalctl", "-k", "--no-pager", "-o", "short-iso", "-g", "NVRM", "--since", f"@{since}"]


def clean(line: str) -> str:
    line = NAME.sub("name=<name>", HOST.sub(r"\1 <host> \2", line))
    return UUID.sub("GPU-<uuid>", SERIAL.sub(r"\1<serial>", line))


def read(since: int, run=subprocess.run) -> tuple[int, str]:
    """(exit code, what is printed)."""
    try:
        p = run(command(since), capture_output=True, text=True, timeout=50)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 2, f"journalctl: {type(e).__name__}"
    # without the adm group journalctl shows the account's own messages alone and says so on stderr
    if "not seeing messages" in p.stderr or "No journal files were opened" in p.stderr:
        return 2, "journalctl: the kernel log is not readable by this account"
    if p.returncode == 1 and p.stdout.strip() == NONE:
        return 0, NONE
    if p.returncode != 0:
        return 2, f"journalctl: exit {p.returncode}"
    return 0, "\n".join(clean(x) for x in p.stdout.splitlines())


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not argv[0].isdigit():
        print(__doc__, file=sys.stderr)
        return 2
    rc, text = read(int(argv[0]))
    print(text, file=sys.stdout if rc == 0 else sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
