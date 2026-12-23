"""SSH logins, system jobs, VS Code Server's version checks, downloads, extension hosts and agent-host lines, and apt
transactions during each measured run, from the host's journal and logs: times, unit, package and VS Code extension
names, and counts of lines and bytes only.

    python3 analysis/host_journal.py > docs/host_journal.json

Run on the host; the journal and the logs are not in this repository. No address, account name or key is written out.
A run's measured part is from env.txt's time to its end (session_activity.window); its preflight begins where
docs/session_activity.json puts the run's start. A login is given from sshd's `Accepted` line to the `session closed`
line of the same process; it is a VS Code Remote connection when a server log directory of ~/.vscode-server is stamped
within 60 s after it opened. `system` lists the services the system manager started in the measured part; `cron` and
`user_services` count cron's commands and the user manager's service starts there. The VS Code checks and downloads
are the resident server's log's (its stamps are UTC), the packages apt's history log's. An agent-host line is one of
a connection's `agenthost.log` (its stamps are local), counted by second with how many say the one thing DEFERRAL does,
each with its log directory's stamp. A login at the console, a
process already running and a kernel thread are not seen by this. The host's clock is UTC+8.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_activity as SA  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# what `journalctl -o json` is asked for: a name for each, and the match
QUERIES = {"sshd": ("-t", "sshd-session", "-t", "sshd"), "system": ("_PID=1",), "cron": ("-t", "CRON", "-t", "cron"),
           "user": ("_COMM=systemd", "_UID=1000")}
VSCODE_LOG = Path.home() / ".vscode-server" / "cli" / "agent-host-stable.log"
VSCODE_SERVERS = Path.home() / ".vscode-server" / "data" / "logs"
APT_HISTORY = Path("/var/log/apt/history.log")
DEFERRAL = "[Claude] SDK not downloaded yet; deferring passive chat metadata"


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


def vscode(lines) -> tuple[list[datetime], list[tuple[datetime, datetime, int | None]]]:
    """The resident VS Code server's version checks, and each server it downloaded: from the line that starts the
    download to the line that says it was updated, or to its last progress line when it never was, and the bytes
    (None short of 100 %). The log's stamps are UTC."""
    checks, downloads, begun, size, last = [], [], None, None, None
    for line in lines:
        m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] \w+ (.*)", line)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).astimezone(SA.TZ)
        msg = m.group(2)
        whole = re.match(r"Downloading server: (\d+)/\1 \(100%\)", msg)
        if msg.startswith("Resolved server version: "):
            checks.append(t)
        elif msg.startswith("Downloading server "):
            if begun:  # the one before was never said to be finished: it still happened
                downloads.append((begun, last, size))
            begun, size, last = t, None, t
        elif msg.startswith("Downloading server: ") and begun:
            last = t
            if whole:
                size = int(whole.group(1))
        elif msg.startswith("Updated server to ") and begun:
            downloads.append((begun, t, size))
            begun = None
    if begun:
        downloads.append((begun, last, size))
    return checks, downloads


def servers(names) -> list[datetime]:
    """When each VS Code server log directory was stamped (its name, host time)."""
    got = [re.fullmatch(r"(\d{8}T\d{6})", n) for n in names]
    return sorted(datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=SA.TZ) for m in got if m)


def agent_logs(root) -> list[tuple]:
    """(time, line, the log directory's stamp) for each agent-host line of each connection's log under `root`."""
    got = []
    for f in root.glob("*/agenthost.log"):
        stamp = servers([f.parent.name])
        if not stamp:
            sys.exit("an agent-host log outside a stamped log directory")
        got += [(t, d, stamp[0]) for t, d in agent_host(f.read_text(encoding="utf-8", errors="replace").splitlines())]
    return got


def extension_host(lines) -> tuple[datetime | None, datetime | None, list[tuple[datetime, str]]]:
    """One VS Code server's extension host, from its log: when it started, when it exited, and each extension it
    activated with its time (the public ids only). The log's stamps are host time."""
    started = exited = None
    got = []
    for line in lines:
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\.\d+ \[\w+\] (.*)", line)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=SA.TZ)
        msg = m.group(2)
        a = re.match(r"ExtensionService#_doActivateExtension ([^,\s]+)", msg)
        if re.match(r"Extension host with pid \d+ started$", msg):
            started = t
        elif re.match(r"Extension host with pid \d+ exiting", msg):
            exited = t
        elif a:
            got.append((t, a.group(1)))
    return started, exited, got


def agent_host(lines) -> list[tuple[datetime, bool]]:
    """Each stamped line of a connection's agent-host log: its time, and whether it says DEFERRAL."""
    out = []
    for line in lines:
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\.\d+ \[\w+\] (.*)", line)
        if m:
            t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=SA.TZ)
            out.append((t, m.group(2) == DEFERRAL))
    return out


def packages(text: str) -> list[tuple[datetime, datetime, list[str]]]:
    """Each apt transaction: its start, its end, and what it did to which packages ("upgrade libx")."""
    out = []
    for block in text.split("\n\n"):
        f = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "Start-Date" not in f:
            continue
        # a transaction the history never says ended still happened: it is placed at its start
        a, b = (datetime.strptime(" ".join(f[k].split()), "%Y-%m-%d %H:%M:%S").replace(tzinfo=SA.TZ)
                for k in ("Start-Date", "End-Date" if "End-Date" in f else "Start-Date"))
        did = [f"{k.lower()} {name}" for k in ("Install", "Upgrade", "Downgrade", "Remove", "Purge") if k in f
               for name in re.findall(r"([a-z0-9][a-z0-9+.-]*):\w+ \(", f[k])]
        out.append((a, b, did))
    return out


def summary(begun: datetime, measured: datetime, end: datetime, got: list, system: list, cron: list, user: list,
            checks: list = (), downloads: list = (), editors: list = (), apt: list = (), hosts: list = (),
            agent: list = ()) -> dict:
    """One run: the logins open at any moment of its measured part, those of its preflight alone, the jobs, VS Code
    Server's checks and downloads, which of the measured logins were VS Code Remote's, and apt's transactions."""
    during = [(a, b) for a, b in got if a <= end and (b is None or b >= measured)]
    before = [(a, b) for a, b in got if b is not None and b < measured and b >= begun]
    pair = lambda a, b: [SA.clock(a), SA.clock(b) if b else None]
    remote = [SA.clock(a) for a, _ in during if any(timedelta(0) <= d - a <= timedelta(seconds=60) for d in editors)]
    said: dict = {}
    for t, deferral, stamp in agent:
        if measured <= t <= end:
            n = said.setdefault((SA.clock(t), SA.clock(stamp)), [0, 0])
            n[0] += 1
            n[1] += deferral
    return {"logins": [pair(a, b) for a, b in during], "preflight_logins": [pair(a, b) for a, b in before],
            "remote_logins": remote,
            "vscode_checks": [SA.clock(t) for t in checks if measured <= t <= end],
            "vscode_downloads": [[SA.clock(a), SA.clock(b), n] for a, b, n in downloads if a <= end and b >= measured],
            "extension_hosts": [[SA.clock(a), SA.clock(b) if b else None, sorted({x for t, x in did if t < measured}),
                                 [[SA.clock(t), x] for t, x in did if measured <= t <= end]]
                                for a, b, did in hosts if a <= end and (b is None or b >= measured)],
            "agent_host": [[c, n, d, s] for (c, s), (n, d) in sorted(said.items())],
            "packages": [[SA.clock(a), SA.clock(b), did] for a, b, did in apt if a <= end and b >= measured],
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
    checks, downloads = vscode(VSCODE_LOG.read_text(encoding="utf-8", errors="replace").splitlines())
    editors = servers(x.name for x in VSCODE_SERVERS.iterdir())
    apt = packages(APT_HISTORY.read_text(encoding="utf-8", errors="replace"))
    hosts = sorted((extension_host(f.read_text(encoding="utf-8", errors="replace").splitlines())
                    for f in VSCODE_SERVERS.glob("*/exthost*/remoteexthost.log")),
                   key=lambda h: (h[0] is None, h[0]))
    if any(h[0] is None for h in hosts):
        sys.exit("an extension host log without its start line")
    agent = agent_logs(VSCODE_SERVERS)
    runs = {}
    for run, (stamped, env, end) in windows.items():
        begun = datetime.strptime(f"{stamped:%Y}-{started[run]['start']}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=SA.TZ)
        runs[run] = summary(begun, env or begun, end, got, system, cron, user, checks, downloads, editors, apt, hosts,
                            agent)
    methods, accounts = kinds(records["sshd"])
    out = {"about": "analysis/host_journal.py on the host's journal and logs, which are not in this repository; times "
                    "(UTC+8), unit, package and VS Code extension names and counts of lines and bytes only", "runs": runs,
           "login_methods": methods,
           "login_accounts": accounts}
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
