"""analysis/host_journal.py: logins and jobs from made-up journal records, and the committed record
docs/host_journal.json."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import host_journal as HJ  # noqa: E402
import session_activity as SA  # noqa: E402


def t(clock: str) -> datetime:
    return datetime.fromisoformat(f"2026-01-01T{clock}+08:00")


def record(clock: str, message: str, **kw) -> dict:
    return {"__REALTIME_TIMESTAMP": str(int(t(clock).timestamp() * 1e6)), "MESSAGE": message, **kw}


class TheLogins(unittest.TestCase):

    def test_each_login_closes_with_its_own_process(self):
        got = HJ.logins([
            record("10:00:00", "Accepted publickey for u from x", SYSLOG_PID="1"),
            record("10:00:10", "Accepted publickey for u from x", _PID="2"),
            record("10:00:20", "pam_unix(sshd:session): session closed for user u", _PID="2"),
            record("10:00:30", "pam_unix(sshd:session): session closed for user u", SYSLOG_PID="3"),
            record("10:00:40", "Connection closed by x", SYSLOG_PID="1"),
            record("10:00:45", "Accepted publickey for u from x", SYSLOG_PID="4"),
            # the first login's own line, while a later login is open: it closes the first alone
            record("10:00:50", "pam_unix(sshd:session): session closed for user u", SYSLOG_PID="1")])
        self.assertEqual(got, [(t("10:00:00"), t("10:00:50")), (t("10:00:10"), t("10:00:20")), (t("10:00:45"), None)])

    def test_the_records_are_read_in_time_order(self):
        got = HJ.logins([record("10:00:20", "session closed for user u", _PID="2"),
                         record("10:00:10", "Accepted publickey for u from x", _PID="2")])
        self.assertEqual(got, [(t("10:00:10"), t("10:00:20"))])

    def test_the_methods_and_the_count_of_accounts(self):
        got = HJ.kinds([record("10:00:00", "Accepted publickey for u from x"),
                        record("10:00:01", "Accepted password for v from y"), record("10:00:02", "Failed password")])
        self.assertEqual(got, (["password", "publickey"], 2))


class TheJobs(unittest.TestCase):

    def test_the_services_a_manager_began_to_start(self):
        got = HJ.starts([record("10:00:01", "Starting man-db.service - x...", UNIT="man-db.service"),
                         record("10:00:00", "Starting apt.timer - x...", UNIT="apt.timer"),
                         record("10:00:02", "Started man-db.service - x.", UNIT="man-db.service"),
                         record("10:00:03", "Starting other.service", USER_UNIT="other.service")], "UNIT")
        self.assertEqual(got, [(t("10:00:01"), "man-db")])


class TheEditorAndApt(unittest.TestCase):

    def test_the_vs_code_servers_checks_and_downloads(self):
        # the log's stamps are UTC: 20:12:52 is 04:12:52 the next day here
        lines = ["[2026-01-01 20:12:52] debug Resolved quality Stable to x",
                 "[2026-01-01 20:12:52] debug Resolved server version: 1.0.0 (commit x)",
                 "[2026-01-01 20:12:52] info New server version available: 1.0.1 (commit x)",
                 "[2026-01-01 20:12:52] info Downloading server abc",
                 "[2026-01-01 20:12:54] trace Downloading server: 90/100 (90%)",
                 "[2026-01-01 20:12:55] trace Downloading server: 100/100 (100%)",
                 "[2026-01-01 20:12:58] info Updated server to 1.0.1 (commit x)",
                 "not a line of the log", "[2026-01-02 02:12:52] debug Resolved server version: 1.0.1 (commit x)"]
        checks, downloads = HJ.vscode(lines)
        self.assertEqual([SA.clock(x) for x in checks], ["01-02 04:12:52", "01-02 10:12:52"])
        self.assertEqual([(SA.clock(a), SA.clock(b), n) for a, b, n in downloads],
                         [("01-02 04:12:52", "01-02 04:12:58", 100)])
        self.assertEqual(HJ.vscode(["[2026-01-01 20:12:58] info Updated server to 1.0.1 (commit x)"])[1], [])
        short = ["[2026-01-01 20:12:52] info Downloading server abc",
                 "[2026-01-01 20:12:54] trace Downloading server: 50/200 (25%)",
                 "[2026-01-01 20:12:58] info Updated server to 1.0.2 (commit x)"]
        # a download whose log never reaches 100 % has no size
        self.assertEqual([n for _, _, n in HJ.vscode(short)[1]], [None])
        # one the log never says was finished still happened, up to its last progress line
        self.assertEqual([(SA.clock(a), SA.clock(b), n) for a, b, n in HJ.vscode(short[:2])[1]],
                         [("01-02 04:12:52", "01-02 04:12:54", None)])
        # and one a later download follows is kept too
        again = short[:2] + ["[2026-01-01 20:20:00] info Downloading server def",
                             "[2026-01-01 20:20:02] trace Downloading server: 100/100 (100%)",
                             "[2026-01-01 20:20:05] info Updated server to 1.0.3 (commit x)"]
        self.assertEqual([(SA.clock(a), SA.clock(b), n) for a, b, n in HJ.vscode(again)[1]],
                         [("01-02 04:12:52", "01-02 04:12:54", None), ("01-02 04:20:00", "01-02 04:20:05", 100)])

    def test_an_extension_hosts_start_exit_and_activations(self):
        lines = ["2026-01-01 09:00:07.184 [info] Extension host with pid 7 started",
                 "2026-01-01 09:00:07.936 [info] ExtensionService#_doActivateExtension a.one, startup: true, x",
                 "2026-01-01 09:00:09.000 [info] ExtensionService#_doActivateExtension b.two",
                 "not a line of the log", "2026-01-01 09:00:10.000 [error] Extension host with pid 7 crashed",
                 "2026-01-01 11:34:10.999 [info] Extension host with pid 7 exiting with code 0"]
        started, exited, got = HJ.extension_host(lines)
        self.assertIsNotNone(started)
        self.assertIsNotNone(exited)
        self.assertEqual((SA.clock(started), SA.clock(exited)), ("01-01 09:00:07", "01-01 11:34:10"))
        self.assertEqual([(SA.clock(x), y) for x, y in got], [("01-01 09:00:07", "a.one"), ("01-01 09:00:09", "b.two")])
        self.assertEqual(HJ.extension_host(lines[1:2])[:2], (None, None))

    def test_agent_hosts_lines(self):
        lines = ["2026-01-01 09:00:07.184 [info] [Claude] SDK not downloaded yet; deferring passive chat metadata",
                 "  a continuation", "2026-01-01 09:00:07.900 [warning] something else",
                 "2026-01-01 09:00:08.000 [info] [Claude] SDK not downloaded yet; deferring the migratable chat list"]
        self.assertEqual([(SA.clock(t), d) for t, d in HJ.agent_host(lines)],
                         [("01-01 09:00:07", True), ("01-01 09:00:07", False), ("01-01 09:00:08", False)])

    def test_the_extension_hosts_up_in_a_measured_part(self):
        host = (t("09:00:00"), t("10:30:00"), [(t("09:00:01"), "b.two"), (t("09:00:02"), "a.one"),
                                               (t("10:00:00"), "c.three"), (t("10:59:00"), "d.four")])
        gone = (t("08:00:00"), t("09:59:59"), [(t("08:00:01"), "a.one")])
        late = (t("11:00:01"), None, [])
        open_ = (t("10:10:00"), None, [])
        got = HJ.summary(t("09:00:00"), t("10:00:00"), t("11:00:00"), [], [], [], [], hosts=[host, gone, late, open_])
        self.assertEqual(got["extension_hosts"],
                         [["01-01 09:00:00", "01-01 10:30:00", ["a.one", "b.two"],
                           [["01-01 10:00:00", "c.three"], ["01-01 10:59:00", "d.four"]]],
                          ["01-01 10:10:00", None, [], []]])

    def test_the_server_log_directories_stamps(self):
        self.assertEqual(HJ.servers(["20260101T100006", "other", "20260101T090000"]), [t("09:00:00"), t("10:00:06")])

    def test_apts_transactions(self):
        text = ("\nStart-Date: 2026-01-01  06:46:42\nCommandline: x\n"
                "Upgrade: libx:amd64 (1, 2), liby:amd64 (1:2, 3)\nInstall: z-1:amd64 (1, automatic)\n"
                "End-Date: 2026-01-01  06:46:43\n\nStart-Date: 2026-01-01  07:00:00\n")
        self.assertEqual([(SA.clock(a), SA.clock(b), did) for a, b, did in HJ.packages(text)],
                         [("01-01 06:46:42", "01-01 06:46:43", ["install z-1", "upgrade libx", "upgrade liby"]),
                          ("01-01 07:00:00", "01-01 07:00:00", [])])

    def test_the_measured_parts_downloads_packages_checks_and_remote_logins(self):
        got = HJ.summary(t("09:00:00"), t("10:00:00"), t("11:00:00"),
                         [(t("09:59:00"), t("10:30:00")), (t("10:40:00"), None)], [], [], [],
                         checks=[t("09:59:59"), t("10:00:00"), t("11:00:01")],
                         downloads=[(t("09:59:50"), t("10:00:00"), 5), (t("11:00:01"), t("11:00:05"), 6)],
                         editors=[t("09:59:06"), t("10:39:59"), t("10:41:01")],
                         apt=[(t("08:00:00"), t("09:59:59"), ["upgrade a"]), (t("10:59:59"), t("11:00:02"), ["upgrade b"])])
        self.assertEqual(got["vscode_checks"], ["01-01 10:00:00"])
        self.assertEqual(got["vscode_downloads"], [["01-01 09:59:50", "01-01 10:00:00", 5]])
        self.assertEqual(got["packages"], [["01-01 10:59:59", "01-01 11:00:02", ["upgrade b"]]])
        self.assertEqual(got["remote_logins"], ["01-01 09:59:00"])


class TheAgentLogs(unittest.TestCase):

    def test_each_connections_log_is_read_with_its_stamp_and_one_without_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "20261205T000706").mkdir()
            (root / "20261205T000706" / "agenthost.log").write_text("x\n", encoding="utf-8")
            with mock.patch.object(HJ, "agent_host", lambda lines: [("t", "line")]):
                got = HJ.agent_logs(root)
                (root / "other").mkdir()
                (root / "other" / "agenthost.log").write_text("x\n", encoding="utf-8")
                with self.assertRaises(SystemExit) as e:
                    HJ.agent_logs(root)
        self.assertEqual([(t, d, s.strftime("%H:%M:%S")) for t, d, s in got], [("t", "line", "00:07:06")])
        self.assertIn("outside a stamped log directory", str(e.exception))


class TheSummary(unittest.TestCase):

    def test_the_agent_hosts_lines_in_the_measured_part_by_second(self):
        d, e = t("09:30:00"), t("10:20:00")
        got = HJ.summary(t("09:00:00"), t("10:00:00"), t("11:00:00"), [], [], [], [],
                         agent=[(t("09:59:59"), True, d), (t("10:00:00"), True, d), (t("10:30:00"), False, d),
                                (t("10:30:00"), True, d), (t("10:30:00"), True, e), (t("11:00:00"), True, d),
                                (t("11:00:01"), True, d)])
        self.assertEqual(got["agent_host"], [["01-01 10:00:00", 1, 1, "01-01 09:30:00"],
                                             ["01-01 10:30:00", 2, 1, "01-01 09:30:00"],
                                             ["01-01 10:30:00", 1, 1, "01-01 10:20:00"],
                                             ["01-01 11:00:00", 1, 1, "01-01 09:30:00"]])

    def test_the_measured_parts_logins_and_jobs_and_the_preflights_logins(self):
        got = HJ.summary(t("09:00:00"), t("10:00:00"), t("11:00:00"),
                         [(t("08:00:00"), t("08:59:59")), (t("09:10:00"), t("09:20:00")), (t("09:30:00"), t("10:00:00")),
                          (t("10:59:59"), None), (t("11:00:01"), t("11:30:00"))],
                         [(t("09:59:59"), "early"), (t("10:00:00"), "one"), (t("11:00:01"), "late")],
                         [t("09:59:59"), t("10:30:00")], [(t("10:30:00"), "x"), (t("11:00:01"), "y")])
        self.assertEqual(got["logins"], [["01-01 09:30:00", "01-01 10:00:00"], ["01-01 10:59:59", None]])
        self.assertEqual(got["preflight_logins"], [["01-01 09:10:00", "01-01 09:20:00"]])
        self.assertEqual((got["system"], got["cron"], got["user_services"]), ([["one", "01-01 10:00:00"]], 1, 1))


class TheCommittedRecord(unittest.TestCase):

    def test_it_holds_every_run(self):
        got = json.loads((ROOT / "docs" / "host_journal.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(got["runs"]), sorted(SA.RUNS))
        self.assertEqual((got["login_methods"], got["login_accounts"]), (["publickey"], 1))

    def test_it_holds_times_names_and_byte_counts_alone(self):
        got = json.loads((ROOT / "docs" / "host_journal.json").read_text(encoding="utf-8"))["runs"]
        clock = re.compile(r"\d\d-\d\d \d\d:\d\d:\d\d")
        for run, v in got.items():
            with self.subTest(run=run):
                times = [x for pair in v["logins"] + v["preflight_logins"] for x in pair if x is not None]
                self.assertTrue(all(clock.fullmatch(x) for x in times))
                self.assertTrue(all(re.fullmatch(r"[a-z][a-z0-9-]*", u) and clock.fullmatch(x) for u, x in v["system"]))
                others = v["remote_logins"] + v["vscode_checks"] + [x for d in v["vscode_downloads"] for x in d[:2]]
                others += [x for p in v["packages"] for x in p[:2]]
                self.assertTrue(all(clock.fullmatch(x) for x in others))
                self.assertTrue(all(isinstance(d[2], int) for d in v["vscode_downloads"]))
                self.assertTrue(all(re.fullmatch(r"(install|upgrade|downgrade|remove|purge) [a-z0-9][a-z0-9+.-]*", x)
                                    for p in v["packages"] for x in p[2]))
                hosts = v["extension_hosts"]
                self.assertTrue(all(clock.fullmatch(x) for h in hosts for x in h[:2]))
                ids = [x for h in hosts for x in h[2]] + [x for h in hosts for _, x in h[3]]
                self.assertTrue(all(re.fullmatch(r"[A-Za-z0-9-]+\.[A-Za-z0-9-]+", x) for x in ids), ids)
                self.assertTrue(all(clock.fullmatch(x) and isinstance(n, int) and isinstance(d, int)
                                    and clock.fullmatch(s) for x, n, d, s in v["agent_host"]))
                self.assertEqual(sorted(v), ["agent_host", "cron", "extension_hosts", "logins", "packages", "preflight_logins",
                                             "remote_logins", "system", "user_services", "vscode_checks",
                                             "vscode_downloads"])


if __name__ == "__main__":
    unittest.main()
