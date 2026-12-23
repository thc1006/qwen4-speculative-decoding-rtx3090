"""Tool calls and messages of Claude Code sessions during each measured run: counts and times only.

    python3 analysis/session_activity.py TRANSCRIPTS [TRANSCRIPTS ...] > docs/session_activity.json

TRANSCRIPTS are directories of Claude Code transcripts (under ~/.claude/projects), kept on the host and not in this
repository; nothing from their content is written out. A run's window starts at the session's command that started
its chain or driver (the last one up to 15 minutes before the run directory's stamp, or up to 5 s after it; a run a
chain went on to starts where the run before it ended) and ends at RUN_COMPLETE, or at the last row of index.tsv.
The starting command is not counted. env.txt's `date:` line, written before the runner starts, splits a window into
what came before the measurement and the measurement. A call is counted once by its id, so a history a resumed
session repeats is not counted twice. A message within 60 s of the starting command is its reply and is given apart.
The host's clock is UTC+8.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TZ = timezone(timedelta(hours=8))
RUNS = ("l1_20261205_004021", "l2_20261205_012903", "l3_20261205_025955", "a_20261205_144004",
        "a2_20261206_172812", "b_20261205_191636", "d1_20261206_191559", "d2_20261206_230950",
        "d3_20261207_020901", "e1_20261207_065552", "f1_20261207_163236", "g1_20261208_110258",
        "h1_20261209_021336", "i1_20261212_075103", "j1_20261213_055404", "k1_20261214_155230",
        "m1_20261210_164550", "n1_20261216_103002", "p1_20261218_092059")
# the runs a chain went on to without a command of their own
CHAINED = {"d2_20261206_230950": "d1_20261206_191559", "d3_20261207_020901": "d2_20261206_230950"}
# a command that starts a chain or a driver: `bash` or `setsid -w bash` on a run_*.sh, chain_*.sh or overnight*.sh
LAUNCH = re.compile(r"(?:\bbash|setsid -w bash)\s+\S*(?:run_\w+\.sh|chain_\w+\.sh|overnight\S*\.sh|\$\S*chain\S*)")
BEFORE, AFTER = timedelta(minutes=15), timedelta(seconds=5)
REPLY = timedelta(seconds=60)


def stamp(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(TZ)


def window(run: str, root: Path = ROOT) -> tuple[datetime, datetime | None, datetime]:
    """The run directory's stamp, env.txt's time where it falls inside the run, and the run's end."""
    d = root / "results" / run
    start = datetime.strptime(run.split("_", 1)[1], "%Y%m%d_%H%M%S").replace(tzinfo=TZ)
    if (d / "RUN_COMPLETE").is_file():
        end = stamp((d / "RUN_COMPLETE").read_text(encoding="utf-8").strip())
    else:
        rows = [x.split("\t") for x in (d / "index.tsv").read_text(encoding="utf-8").splitlines()[1:]]
        end = max(stamp(x[6]) for x in rows if len(x) > 6 and x[0].isdigit())
    env = None
    if (d / "env.txt").is_file():
        m = re.match(r"date: (\S+)", (d / "env.txt").read_text(encoding="utf-8"))
        if m and start <= stamp(m.group(1)) <= end:
            env = stamp(m.group(1))
    return start, env, end


def events(roots: list[Path]) -> list[dict]:
    """Every tool call and message in the transcripts, once each: its time, kind (`call` or `text`), source
    (`session`, or `agent` for a subagent's), the subagent's file, and whether it starts a run or overrides the
    measurement guard."""
    seen: set[str] = set()
    out = []
    for root in roots:
        for f in sorted(root.rglob("*.jsonl")):
            agent = "subagents" in f.parts
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if '"assistant"' not in line:
                        continue
                    try:
                        j = json.loads(line)
                    except ValueError:
                        continue
                    content = (j.get("message") or {}).get("content")
                    if j.get("type") != "assistant" or not j.get("timestamp") or not isinstance(content, list):
                        continue
                    side = agent or bool(j.get("isSidechain"))
                    for i, b in enumerate(content):
                        if not isinstance(b, dict):
                            continue
                        if b.get("type") == "tool_use":
                            key, kind = b.get("id") or f"{j.get('uuid')}:{i}", "call"
                            command = str((b.get("input") or {}).get("command", ""))
                        elif b.get("type") == "text" and str(b.get("text", "")).strip():
                            key, kind, command = f"{j.get('uuid')}:{i}", "text", ""
                        else:
                            continue
                        if key in seen:
                            continue
                        seen.add(key)
                        out.append({"t": stamp(j["timestamp"]), "kind": kind, "source": "agent" if side else "session",
                                    "file": f.name if side else "",
                                    "launch": not side and bool(LAUNCH.search(command)),
                                    "override": "MEASUREMENT_OVERRIDE=1" in command})
    return sorted(out, key=lambda e: e["t"])


def clock(t: datetime) -> str:
    return t.strftime("%m-%d %H:%M:%S")


def summary(all_events: list[dict], run: str, root: Path = ROOT) -> dict:
    """The run's window and what the sessions did in it."""
    begun, env, end = window(run, root)
    launch = None
    if run in CHAINED:
        start = window(CHAINED[run], root)[2]
    else:
        got = [e for e in all_events if e["launch"] and begun - BEFORE <= e["t"] <= begun + AFTER]
        if not got:
            raise SystemExit(f"no command that started {run}")
        launch = got[-1]
        start = launch["t"]
    inside = [e for e in all_events if start <= e["t"] <= end and e is not launch]
    reply = next((e for e in inside if launch and e["source"] == "session" and e["kind"] == "text"
                  and e["t"] - start <= REPLY), None)
    out = {"launched": clock(start) if launch else None, "start": clock(start),
           "env": clock(env) if env else None, "end": clock(end), "reply": clock(reply["t"]) if reply else None}
    calls = [e for e in inside if e["kind"] == "call"]
    for part, ev in (("preflight", [e for e in calls if env and e["t"] < env]),
                     ("measurement", [e for e in calls if not env or e["t"] >= env])):
        for source in ("session", "agent"):
            got = [e for e in ev if e["source"] == source]
            if got:
                out.setdefault(f"{source}_calls", {})[part] = {
                    "n": len(got), "first": clock(got[0]["t"]), "last": clock(got[-1]["t"]),
                    "override": sum(e["override"] for e in got),
                    "override_first": next((clock(e["t"]) for e in got if e["override"]), None)}
    agents = {e["file"] for e in inside if e["source"] == "agent"}
    if agents:
        out["agents"] = len(agents)
    texts = [clock(e["t"]) for e in inside if e["source"] == "session" and e["kind"] == "text" and e is not reply]
    if texts:
        out["session_texts"] = texts
    return out


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    all_events = events([Path(a) for a in argv])
    out = {"about": "analysis/session_activity.py on the host's Claude Code transcripts, which are not in this "
                    "repository; counts and times (UTC+8) only",
           "runs": {run: summary(all_events, run) for run in RUNS}}
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
