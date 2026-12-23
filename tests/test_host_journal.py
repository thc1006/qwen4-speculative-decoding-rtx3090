"""analysis/host_journal.py: logins and jobs from made-up journal records, and the committed record
docs/host_journal.json."""
from __future__ import annotations

import json
import re
import sys
import unittest
from datetime import datetime
from pathlib import Path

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


class TheSummary(unittest.TestCase):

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

    def test_it_holds_times_and_unit_names_alone(self):
        got = json.loads((ROOT / "docs" / "host_journal.json").read_text(encoding="utf-8"))["runs"]
        clock = re.compile(r"\d\d-\d\d \d\d:\d\d:\d\d")
        for run, v in got.items():
            with self.subTest(run=run):
                times = [x for pair in v["logins"] + v["preflight_logins"] for x in pair if x is not None]
                self.assertTrue(all(clock.fullmatch(x) for x in times))
                self.assertTrue(all(re.fullmatch(r"[a-z][a-z0-9-]*", u) and clock.fullmatch(x) for u, x in v["system"]))
                self.assertEqual(sorted(v), ["cron", "logins", "preflight_logins", "system", "user_services"])


if __name__ == "__main__":
    unittest.main()
