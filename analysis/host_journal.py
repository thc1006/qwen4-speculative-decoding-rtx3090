"""SSH logins and system jobs during each measured run, from the host's journal: times and unit names only.

    python3 analysis/host_journal.py > docs/host_journal.json

Run on the host; the journal is not in this repository. No address, account name or key is written out. A run's
measured part is from env.txt's time to its end (session_activity.window); its preflight begins where
docs/session_activity.json puts the run's start. A login is given from sshd's `Accepted` line to the `session closed`
line of the same process. `system` lists the services the system manager started in the measured part; `cron` and
`user_services` count cron's commands and the user manager's service starts there. A login at the console, a process
already running and a kernel thread are not seen by this. The host's clock is UTC+8.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_activity as SA  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# what `journalctl -o json` is asked for: a name for each, and the match
QUERIES = {"sshd": ("-t", "sshd-session", "-t", "sshd"), "system": ("_PID=1",), "cron": ("-t", "CRON", "-t", "cron"),
           "user": ("_COMM=systemd", "_UID=1000")}


def read(match: tuple, since: str, until: str) -> list[dict]:
    """The journal's records that match, in the time asked for."""
    got = subprocess.run(["journalctl", "-q", "-o", "json", "--no-pager", "--since", since, "--until", until, *match],
                         capture_output=True, text=True, check=True).stdout
    return [json.loads(x) for x in got.splitlines()]


def at(record: dict) -> datetime:
    return datetime.fromtimestamp(int(record["__REALTIME_TIMESTAMP"]) / 1e6, SA.TZ)


def logins(records: list[dict]) -> list[tuple[datetime, datetime | None]]:
    """Each accepted login, with the time its session closed (None where the journal holds no such line)."""
    out: list[list] = []
    open_: dict[str, list] = {}
    for r in sorted(records, key=at):
        text, pid = str(r.get("MESSAGE", "")), str(r.get("SYSLOG_PID") or r.get("_PID"))
        if text.startswith("Accepted "):
            open_[pid] = [at(r), None]
            out.append(open_[pid])
        elif "session closed" in text and pid in open_ and open_[pid][1] is None:
            open_[pid][1] = at(r)
    return [(a, b) for a, b in out]


def kinds(records: list[dict]) -> tuple[list[str], int]:
    """The methods the logins were accepted by, and how many accounts they were of (no names)."""
    got = [str(r.get("MESSAGE", "")).split() for r in records if str(r.get("MESSAGE", "")).startswith("Accepted ")]
    return sorted({w[1] for w in got}), len({w[3] for w in got})


def starts(records: list[dict], key: str) -> list[tuple[datetime, str]]:
    """Each service a systemd manager began to start: its time and its unit (`key` is UNIT or USER_UNIT)."""
    return sorted((at(r), str(r[key]).removesuffix(".service")) for r in records
                  if str(r.get("MESSAGE", "")).startswith("Starting ") and str(r.get(key, "")).endswith(".service"))


def summary(begun: datetime, measured: datetime, end: datetime, got: list, system: list, cron: list, user: list) -> dict:
    """One run: the logins open at any moment of its measured part, those of its preflight alone, and the jobs."""
    during = [(a, b) for a, b in got if a <= end and (b is None or b >= measured)]
    before = [(a, b) for a, b in got if b is not None and b < measured and b >= begun]
    pair = lambda a, b: [SA.clock(a), SA.clock(b) if b else None]
    return {"logins": [pair(a, b) for a, b in during], "preflight_logins": [pair(a, b) for a, b in before],
            "system": [[unit, SA.clock(t)] for t, unit in system if measured <= t <= end],
            "cron": sum(measured <= t <= end for t in cron), "user_services": sum(measured <= t <= end for t, _ in user)}


def main() -> int:
    started = json.loads((ROOT / "docs" / "session_activity.json").read_text(encoding="utf-8"))["runs"]
    windows = {run: SA.window(run) for run in SA.RUNS}
    first = min(w[0] for w in windows.values())
    last = max(w[2] for w in windows.values())
    since, until = f"{first:%Y-%m-%d} 00:00:00", f"{last:%Y-%m-%d} 23:59:59"
    records = {name: read(match, since, until) for name, match in QUERIES.items()}
    got = logins(records["sshd"])
    system = starts(records["system"], "UNIT")
    user = starts(records["user"], "USER_UNIT")
    cron = [at(r) for r in records["cron"] if "CMD" in str(r.get("MESSAGE", ""))]
    runs = {}
    for run, (stamped, env, end) in windows.items():
        begun = datetime.strptime(f"{stamped:%Y}-{started[run]['start']}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=SA.TZ)
        runs[run] = summary(begun, env or begun, end, got, system, cron, user)
    methods, accounts = kinds(records["sshd"])
    out = {"about": "analysis/host_journal.py on the host's journal, which is not in this repository; times (UTC+8) "
                    "and unit names only", "runs": runs, "login_methods": methods, "login_accounts": accounts}
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
