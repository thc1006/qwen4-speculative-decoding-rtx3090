"""analysis/session_activity.py: the counts and times of session activity during each run, on made-up transcripts and
run directories, and the committed record docs/session_activity.json against the runs' files."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import session_activity as SA  # noqa: E402

RUN = "x1_20260101_100000"


def at(clock: str) -> str:
    return f"2026-01-01T{clock}+08:00"


def call(clock: str, key: str, command: str = "ls") -> dict:
    return {"type": "assistant", "timestamp": at(clock), "uuid": "u" + key,
            "message": {"content": [{"type": "tool_use", "id": key, "input": {"command": command}}]}}


def said(clock: str, key: str) -> dict:
    return {"type": "assistant", "timestamp": at(clock), "uuid": key,
            "message": {"content": [{"type": "text", "text": "words"}]}}


class Kit(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def run_dir(self, name: str, env: str | None, complete: str | None = None, rows: tuple = ()) -> None:
        d = self.tmp / "tree" / "results" / name
        d.mkdir(parents=True)
        if env:
            (d / "env.txt").write_text(f"date: {env}\nhost: h\n", encoding="utf-8")
        if complete:
            (d / "RUN_COMPLETE").write_text(complete + "\n", encoding="utf-8")
        if rows:
            (d / "index.tsv").write_text("seq\ta\tb\tc\td\tstart\tend\n" + "".join(
                f"{i}\t-\t-\t-\t-\t{a}\t{b}\n" for i, (a, b) in enumerate(rows)), encoding="utf-8")

    def transcript(self, name: str, lines: list) -> None:
        f = self.tmp / "t" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in lines), encoding="utf-8")

    def events(self) -> list[dict]:
        return SA.events([self.tmp / "t"])


class TheWindow(Kit):

    def test_the_stamp_env_and_run_complete(self):
        self.run_dir(RUN, at("10:20:00"), at("11:00:00"))
        start, env, end = SA.window(RUN, self.tmp / "tree")
        self.assertEqual([SA.clock(t) for t in (start, env, end)],
                         ["01-01 10:00:00", "01-01 10:20:00", "01-01 11:00:00"])

    def test_without_run_complete_the_last_row_ends_it(self):
        self.run_dir(RUN, None, rows=((at("10:01:00"), at("10:30:00")), (at("10:30:00"), at("10:45:00"))))
        start, env, end = SA.window(RUN, self.tmp / "tree")
        self.assertIsNone(env)
        self.assertEqual(SA.clock(end), "01-01 10:45:00")

    def test_an_env_time_outside_the_run_is_not_read(self):
        # an env.txt copied from elsewhere must not split the window
        for stamped in (at("09:00:00"), at("12:00:00")):
            with self.subTest(env=stamped):
                self.setUp()
                self.run_dir(RUN, stamped, at("11:00:00"))
                self.assertIsNone(SA.window(RUN, self.tmp / "tree")[1])


class TheEvents(Kit):

    def test_a_history_repeated_by_a_resumed_session_counts_once(self):
        self.transcript("s.jsonl", [call("10:00:01", "c1"), said("10:00:02", "m1")])
        self.transcript("resumed.jsonl", [call("10:00:01", "c1"), said("10:00:02", "m1")])
        self.assertEqual([e["kind"] for e in self.events()], ["call", "text"])

    def test_a_subagents_calls_are_the_agents(self):
        self.transcript("s.jsonl", [call("10:00:01", "c1")])
        self.transcript("s/subagents/agent-a.jsonl", [call("10:00:02", "c2")])
        self.transcript("u.jsonl", [{**call("10:00:03", "c3"), "isSidechain": True}])
        self.assertEqual([(e["source"], e["file"]) for e in self.events()],
                         [("session", ""), ("agent", "agent-a.jsonl"), ("agent", "u.jsonl")])

    def test_other_lines_are_passed_over(self):
        self.transcript("s.jsonl", [
            'not json "assistant"', {"type": "user", "timestamp": at("10:00:01"), "message": {"content": "assistant"}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "no time"}]}},
            {"type": "assistant", "timestamp": at("10:00:02"), "message": {"content": "assistant"}},
            {"type": "assistant", "timestamp": at("10:00:03"), "uuid": "z",
             "message": {"content": [{"type": "thinking", "thinking": "t"}, {"type": "text", "text": "  "}]}}])
        self.assertEqual(self.events(), [])

    def test_the_commands_that_start_a_run(self):
        yes = ["cd x && setsid -w bash chain_j1.sh abc pilot", "bash ~/q/bench/run_d.sh",
               "nohup bash overnight_chain.sh &", "setsid -w bash $S/chain.sh"]
        no = ["tail -3 results/chain_j1/chain.log", "sed -n 1,9p bench/run_d.sh", "cat chain_j1.sh",
              "bash -c 'grep x chain_j1.log'"]
        self.transcript("s.jsonl", [call(f"10:00:{i:02d}", f"c{i}", c) for i, c in enumerate(yes + no)])
        self.assertEqual([e["launch"] for e in self.events()], [True] * len(yes) + [False] * len(no))

    def test_a_subagents_command_starts_no_run(self):
        self.transcript("s/subagents/agent-a.jsonl", [call("10:00:01", "c1", "bash run_d.sh")])
        self.assertFalse(self.events()[0]["launch"])


def prompt(clock: str, key: str, origin: str = "human") -> dict:
    return {"type": "user", "timestamp": at(clock), "uuid": key, "origin": {"kind": origin},
            "message": {"content": "go on"}}


def system(clock: str, key: str, subtype: str) -> dict:
    return {"type": "system", "timestamp": at(clock), "uuid": key, "subtype": subtype}


def result(clock: str, key: str, text: str) -> dict:
    return {"type": "user", "timestamp": at(clock), "uuid": "r" + key,
            "message": {"content": [{"type": "tool_result", "tool_use_id": key, "content": text}]}}


def tool(clock: str, key: str, name: str, **inp) -> dict:
    return {"type": "assistant", "timestamp": at(clock), "uuid": "u" + key,
            "message": {"content": [{"type": "tool_use", "id": key, "name": name, "input": inp}]}}


def notice(clock: str, task: str) -> dict:
    return {"type": "user", "timestamp": at(clock), "message": {"content": f"<task-id>{task}</task-id> ended"}}


class ThePromptsAndRequests(Kit):

    def test_the_operators_prompts_and_the_sessions_own_requests_are_events_once(self):
        # the second line holds "human" too, so it is read and passed over by its origin
        lines = [prompt("10:00:01", "p1"), {**prompt("10:00:02", "p2", "task-notification"), "note": "human"},
                 system("10:00:03", "s1", "compact_boundary"), system("10:00:04", "s2", "away_summary"),
                 system("10:00:05", "s3", "turn_duration")]
        self.transcript("s.jsonl", lines)
        self.transcript("resumed.jsonl", lines)
        self.assertEqual([(e["kind"], SA.clock(e["t"])[6:]) for e in self.events()],
                         [("prompt", "10:00:01"), ("compaction", "10:00:03"), ("summary", "10:00:04")])


class TheTasks(Kit):

    def tasks(self) -> list[tuple]:
        return [(v["kind"], SA.clock(v["start"])[6:], SA.clock(v["end"])[6:], v["launch"])
                for v in SA.tasks([self.tmp / "t"])]

    def test_a_shell_ends_at_its_notice_or_at_the_call_that_stopped_it(self):
        self.transcript("s.jsonl", [
            tool("10:00:00", "a", "Bash", command="sleep 9"),
            result("10:00:01", "a", "Command running in background with ID: ab1. Output is"),
            tool("10:00:02", "b", "Bash", command="bash chain_x.sh"),
            result("10:00:03", "b", "Command did not complete within its timeout and was moved (ID: cd2)."),
            result("10:00:04", "a", "a file that quotes <task-id>ab1</task-id>"),
            notice("10:05:00", "ab1"),
            tool("10:06:00", "c", "TaskStop", task_id="cd2")])
        self.assertEqual(self.tasks(), [("shell", "10:00:00", "10:05:00", False), ("shell", "10:00:02", "10:06:00", True)])

    def test_a_command_moved_to_the_background_starts_where_it_was_called(self):
        kept = result("10:00:50", "c", "Output went to a file.")
        kept["toolUseResult"] = {"backgroundTaskId": "cc3"}
        self.transcript("s.jsonl", [
            tool("10:00:00", "a", "Bash", command="find ."),
            result("10:00:20", "a", "Command was manually backgrounded by user with ID: aa1. Output is"),
            tool("10:00:30", "b", "Bash", command="make"),
            result("10:00:40", "b", "Command was moved to the background (ID: bb2) after running for 10s."),
            tool("10:00:45", "c", "Bash", command="ls"), kept,
            notice("10:01:00", "aa1"), notice("10:02:00", "bb2"), notice("10:03:00", "cc3")])
        self.assertEqual(self.tasks(), [("shell", "10:00:00", "10:01:00", False), ("shell", "10:00:30", "10:02:00", False),
                                        ("shell", "10:00:45", "10:03:00", False)])

    def test_a_monitors_event_notice_is_not_its_end(self):
        def event(clock: str, task: str, tail: str) -> dict:
            return {"type": "user", "timestamp": at(clock), "message": {"content": f"<task-id>{task}</task-id>{tail}"}}
        self.transcript("s.jsonl", [
            tool("10:00:00", "m", "Monitor", command="tail -f x", persistent=True),
            result("10:00:01", "m", "Monitor started (task ef3, persistent)."),
            event("10:01:00", "ef3", "<event>a line</event>"),
            event("10:05:00", "ef3", "<status>completed</status>")])
        self.assertEqual(self.tasks(), [("monitor", "10:00:00", "10:05:00", False)])

    def test_a_monitor_ends_at_its_timeout_and_one_with_no_recorded_end_is_not_given(self):
        self.transcript("s.jsonl", [
            tool("10:00:00", "m", "Monitor", command="tail -f x", timeout_ms=60000),
            result("10:00:01", "m", "Monitor started (task ef3, timeout 60000ms)."),
            tool("10:00:02", "n", "Monitor", command="tail -f y", timeout_ms=60000, persistent=True),
            result("10:00:03", "n", "Monitor started (task gh4, persistent)."),
            tool("10:00:04", "r", "Read", file_path="x"),
            result("10:00:05", "r", "Command running in background with ID: zz9"),
            notice("10:00:06", "zz9")])
        self.assertEqual(self.tasks(), [("monitor", "10:00:00", "10:01:00", False)])


class TheSummary(Kit):

    def setUp(self):
        super().setUp()
        self.run_dir(RUN, at("10:20:00"), at("11:00:00"))
        self.transcript("s.jsonl", [
            call("09:58:00", "before"), call("09:59:58", "go", "setsid -w bash chain_x.sh"), said("10:00:05", "reply"),
            call("10:05:00", "pre"), said("10:30:00", "later"),
            call("10:40:00", "mid", "MEASUREMENT_OVERRIDE=1 pytest"), call("10:41:00", "mid2"),
            call("11:00:01", "after")])
        self.transcript("s/subagents/agent-a.jsonl", [call("10:06:00", "a1"), call("10:50:00", "a2")])

    def test_the_counts_split_at_env_and_leave_out_the_starting_command(self):
        got = SA.summary(self.events(), RUN, self.tmp / "tree")
        self.assertEqual(got["launched"], "01-01 09:59:58")
        self.assertEqual((got["start"], got["env"], got["end"]), ("01-01 09:59:58", "01-01 10:20:00", "01-01 11:00:00"))
        self.assertEqual(got["session_calls"], {
            "preflight": {"n": 1, "first": "01-01 10:05:00", "last": "01-01 10:05:00", "override": 0,
                          "override_first": None},
            "measurement": {"n": 2, "first": "01-01 10:40:00", "last": "01-01 10:41:00", "override": 1,
                            "override_first": "01-01 10:40:00"}})
        self.assertEqual({k: v["n"] for k, v in got["agent_calls"].items()}, {"preflight": 1, "measurement": 1})
        self.assertEqual(got["agents"], 1)

    def test_the_reply_is_given_apart_from_the_messages(self):
        got = SA.summary(self.events(), RUN, self.tmp / "tree")
        self.assertEqual((got["reply"], got["session_texts"]), ("01-01 10:00:05", ["01-01 10:30:00"]))

    def test_a_message_a_minute_after_the_command_is_not_its_reply(self):
        self.transcript("s.jsonl", [call("09:59:58", "go", "bash chain_x.sh"), said("10:00:59", "m")])
        got = SA.summary(self.events(), RUN, self.tmp / "tree")
        self.assertEqual((got["reply"], got.get("session_texts")), (None, ["01-01 10:00:59"]))

    def test_the_last_command_before_the_stamp_started_it(self):
        self.transcript("t.jsonl", [call("09:50:00", "early", "bash chain_w.sh"),
                                    call("10:00:06", "late", "bash chain_y.sh")])
        got = SA.summary(self.events(), RUN, self.tmp / "tree")
        self.assertEqual(got["launched"], "01-01 09:59:58")

    def test_the_messages_with_no_prompt_before_them(self):
        self.transcript("v.jsonl", [prompt("10:29:30", "p"), said("10:45:00", "alone")])
        got = SA.summary(self.events(), RUN, self.tmp / "tree")
        self.assertEqual((got["session_texts"], got["unprompted_texts"]),
                         (["01-01 10:30:00", "01-01 10:45:00"], ["01-01 10:45:00"]))

    def test_the_sessions_own_requests_and_their_part(self):
        self.transcript("v.jsonl", [system("10:10:00", "s1", "compact_boundary"),
                                    system("10:30:00", "s2", "away_summary")])
        got = SA.summary(self.events(), RUN, self.tmp / "tree")
        self.assertEqual(got["own_requests"], [{"what": "compaction", "at": "01-01 10:10:00", "part": "preflight"},
                                               {"what": "summary", "at": "01-01 10:30:00", "part": "measurement"}])

    def test_the_background_tasks_alive_in_the_measured_part(self):
        def task(a: str, b: str, launch: bool = False) -> dict:
            return {"kind": "shell", "start": SA.stamp(at(a)), "end": SA.stamp(at(b)), "launch": launch}
        held = [task("09:00:00", "10:19:59"), task("09:00:00", "10:20:00"), task("10:59:59", "11:30:00"),
                task("11:00:01", "11:30:00"), task("09:59:58", "11:00:00", True)]
        got = SA.summary(self.events(), RUN, self.tmp / "tree", held)
        self.assertEqual([(x["started"], x["ended"]) for x in got["background"]],
                         [("01-01 09:00:00", "01-01 10:20:00"), ("01-01 10:59:59", "01-01 11:30:00")])

    def test_a_run_with_no_starting_command_stops(self):
        self.transcript("s.jsonl", [call("09:40:00", "old", "bash chain_x.sh")])
        with self.assertRaises(SystemExit) as e:
            SA.summary(self.events(), RUN, self.tmp / "tree")
        self.assertIn("no command that started", str(e.exception))

    def test_a_run_a_chain_went_on_to_starts_where_the_one_before_ended(self):
        second = "d2_20261206_230950"
        first = SA.CHAINED[second]
        tree = self.tmp / "other"
        for name, done in ((first, "2026-12-06T23:08:00+08:00"), (second, "2026-12-07T02:00:00+08:00")):
            d = tree / "results" / name
            d.mkdir(parents=True)
            (d / "RUN_COMPLETE").write_text(done, encoding="utf-8")
        got = SA.summary([], second, tree)
        self.assertEqual((got["launched"], got["start"]), (None, "12-06 23:08:00"))


class TheCommittedRecord(unittest.TestCase):

    def test_it_holds_every_run_and_their_files_times(self):
        got = json.loads((ROOT / "docs" / "session_activity.json").read_text(encoding="utf-8"))["runs"]
        self.assertEqual(sorted(got), sorted(SA.RUNS))
        for run, v in got.items():
            with self.subTest(run=run):
                _, env, end = SA.window(run)
                self.assertEqual((v["env"], v["end"]), (SA.clock(env) if env else None, SA.clock(end)))
                self.assertLess(datetime.strptime("2026-" + v["start"], "%Y-%m-%d %H:%M:%S"),
                                datetime.strptime("2026-" + v["end"], "%Y-%m-%d %H:%M:%S"))

    def test_it_holds_counts_and_times_alone(self):
        # nothing from a transcript's content: every string but `about` is a time or one of a few fixed words
        words = {"shell", "monitor", "summary", "compaction", "preflight", "measurement"}

        def strings(x):
            if isinstance(x, dict):
                return [s for v in x.values() for s in strings(v)]
            if isinstance(x, list):
                return [s for v in x for s in strings(v)]
            return [x] if isinstance(x, str) else []
        for s in strings(json.loads((ROOT / "docs" / "session_activity.json").read_text(encoding="utf-8"))["runs"]):
            if s not in words:
                datetime.strptime("2026-" + s, "%Y-%m-%d %H:%M:%S")


if __name__ == "__main__":
    unittest.main()
