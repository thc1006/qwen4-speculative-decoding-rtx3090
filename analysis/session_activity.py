"""What Claude Code sessions did during each measured run: tool calls, messages, background shells and monitors, and
the sessions' own summaries and compactions; counts and times only.

    python3 analysis/session_activity.py TRANSCRIPTS [TRANSCRIPTS ...] > docs/session_activity.json

TRANSCRIPTS are directories of Claude Code transcripts (under ~/.claude/projects), kept on the host and not in this
repository; nothing from their content is written out. A run's window starts at the session's command that started
its chain or driver (the last one up to 15 minutes before the run directory's stamp, or up to 5 s after it; a run a
chain went on to starts where the run before it ended) and ends at RUN_COMPLETE, or at the last row of index.tsv.
The starting command is not counted. env.txt's `date:` line, written before the runner starts, splits a window into
what came before the measurement and the measurement. A call is counted once by its id, so a history a resumed
session repeats is not counted twice. A message within 60 s of the starting command is its reply and is given apart,
and `unprompted_texts` lists the other messages with no operator's prompt in the 60 s before them.

A background shell or monitor is given where it was alive between env.txt's time (or the start) and the end: from the
call that started it, one moved to the background after it began included, to the log's first notice of its end
(a monitor's with a status: its event notices are not an end), the call that stopped it, or a monitor's own timeout.
One whose end the logs do not record is not given. SSH sessions and system jobs are not in the logs:
analysis/host_journal.py reads them from the journal.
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
# how a tool's result begins when it leaves a task running; a shell's result also names it in toolUseResult
STARTED = re.compile(r"(?:Command running in background with ID: |Command did not complete within [^(]*\(ID: "
                     r"|Command was moved to the background \(ID: |Command was manually backgrounded by user with ID: "
                     r"|Monitor started \(task )([a-z0-9]+)")
ENDED = re.compile(r"<task-id>([a-z0-9]+)</task-id>")
SYSTEM = {"compact_boundary": "compaction", "away_summary": "summary"}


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
    """Every tool call, message, operator's prompt, summary and compaction in the transcripts, once each: its time,
    kind (`call`, `text`, `prompt`, `summary` or `compaction`), source
    (`session`, or `agent` for a subagent's), the subagent's file, and whether it starts a run or overrides the
    measurement guard."""
    seen: set[str] = set()
    out = []
    for root in roots:
        for f in sorted(root.rglob("*.jsonl")):
            agent = "subagents" in f.parts
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if '"assistant"' not in line and '"human"' not in line and '"subtype"' not in line:
                        continue
                    try:
                        j = json.loads(line)
                    except ValueError:
                        continue
                    if not j.get("timestamp"):
                        continue
                    side = agent or bool(j.get("isSidechain"))
                    other = ("prompt" if j.get("type") == "user" and (j.get("origin") or {}) == {"kind": "human"}
                             else SYSTEM.get(j.get("subtype")) if j.get("type") == "system" else None)
                    if other and j.get("uuid") not in seen:
                        seen.add(j.get("uuid"))
                        out.append({"t": stamp(j["timestamp"]), "kind": other, "source": "agent" if side else "session",
                                    "file": f.name if side else "", "launch": False, "override": False})
                    content = (j.get("message") or {}).get("content")
                    if j.get("type") != "assistant" or not isinstance(content, list):
                        continue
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


def tasks(roots: list[Path]) -> list[dict]:
    """Every background shell and monitor whose end the transcripts record, once each: its kind, when the call that
    started it was made, its end, and whether the command starts a run."""
    found: dict[str, dict] = {}
    for root in roots:
        for f in sorted(root.rglob("*.jsonl")):
            uses: dict[str, tuple[str, dict]] = {}
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        j = json.loads(line)
                    except ValueError:
                        continue
                    if not j.get("timestamp"):
                        continue
                    t = stamp(j["timestamp"])
                    content = (j.get("message") or {}).get("content")
                    blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
                    for b in blocks:
                        if b.get("type") == "tool_use":
                            name, inp = b.get("name"), b.get("input") or {}
                            uses[b.get("id")] = (name, inp, t)
                            stopped = found.get(str(inp.get("task_id") or inp.get("shell_id")))
                            if name in ("TaskStop", "KillShell") and stopped and not stopped["end"]:
                                stopped["end"] = t
                        elif b.get("type") == "tool_result" and b.get("tool_use_id") in uses:
                            name, inp, called = uses[b["tool_use_id"]]
                            text = b.get("content")
                            if isinstance(text, list):
                                text = " ".join(str(x.get("text", "")) for x in text if isinstance(x, dict))
                            m = STARTED.match(str(text).lstrip()) if name in ("Bash", "Monitor") else None
                            r = j.get("toolUseResult") if name == "Bash" else None
                            task = (r.get("backgroundTaskId") if isinstance(r, dict) else None) or (m and m.group(1))
                            if task and task not in found:
                                limit = inp.get("timeout_ms") if name == "Monitor" and not inp.get("persistent") else None
                                found[task] = {
                                    "kind": "monitor" if name == "Monitor" else "shell", "start": called, "end": None,
                                    "limit": called + timedelta(milliseconds=limit) if limit else None,
                                    "launch": bool(LAUNCH.search(str(inp.get("command", ""))))}
                    if "<task-id>" in line and not any(b.get("type") == "tool_result" for b in blocks):
                        for tid in ENDED.findall(line):
                            task = found.get(tid)
                            if task and task["kind"] == "monitor" and "<status>" not in line:
                                continue
                            if task and not task["end"] and t >= task["start"]:
                                task["end"] = t
    out = [{**v, "end": v["end"] or v["limit"]} for v in found.values()]
    return sorted((v for v in out if v["end"]), key=lambda v: (v["start"], v["end"]))


def clock(t: datetime) -> str:
    return t.strftime("%m-%d %H:%M:%S")


def summary(all_events: list[dict], run: str, root: Path = ROOT, all_tasks: tuple | list = ()) -> dict:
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
    texts = [e for e in inside if e["source"] == "session" and e["kind"] == "text" and e is not reply]
    if texts:
        prompts = [e["t"] for e in all_events if e["kind"] == "prompt" and e["source"] == "session"]
        out["session_texts"] = [clock(e["t"]) for e in texts]
        out["unprompted_texts"] = [clock(e["t"]) for e in texts
                                   if not any(timedelta(0) <= e["t"] - p <= REPLY for p in prompts)]
    own = [e for e in inside if e["kind"] in ("summary", "compaction")]
    if own:
        out["own_requests"] = [{"what": e["kind"], "at": clock(e["t"]),
                                "part": "preflight" if env and e["t"] < env else "measurement"} for e in own]
    measured = env or start
    alive = [{"kind": v["kind"], "started": clock(v["start"]), "ended": clock(v["end"])} for v in all_tasks
             if not v["launch"] and v["start"] <= end and v["end"] >= measured]
    if alive:
        out["background"] = alive
    return out


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    roots = [Path(a) for a in argv]
    all_events, all_tasks = events(roots), tasks(roots)
    out = {"about": "analysis/session_activity.py on the host's Claude Code transcripts, which are not in this "
                    "repository; counts and times (UTC+8) only",
           "runs": {run: summary(all_events, run, all_tasks=all_tasks) for run in RUNS}}
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
