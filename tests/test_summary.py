"""analysis/summary.py, "What to run": the block is docs/settings.md, its words stand once before "What it
found" in docs/findings.md, and the front page's command is its command; the command is
a command a run used; its figures agree with the records, read another way, and with the phases' own sections;
and it stops on data its sentences do not fit."""
from __future__ import annotations

import csv
import json
import re
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import summary as S  # noqa: E402
from tests import documents as DOC  # noqa: E402

Q_DIR = ROOT / "results" / "q1_20261224_162816"


def outside_the_block() -> str:
    """Every document but the block's: the phases' own sections and the pages beside them. The front page is left
    out, since its "What to run" is this script's too."""
    return "".join(DOC.framed(n) for n in DOC.DOCS if n != "docs/settings.md")


def part(key: str) -> str:
    try:
        return S.texts()[key]
    except SystemExit as e:  # unittest counts SystemExit as an error, not a failure
        raise AssertionError(str(e)) from None


def block() -> str:
    return part("docs/settings.md, what to run")


def command(text: str) -> list:
    """The llama-server arguments of the block's shell fence, as pairs of a flag and its value or None."""
    fence = re.search(r"```sh\n(.*?)\n```", text, re.S).group(1).replace("\\\n", " ")
    words = shlex.split(fence)
    assert words[0] == "llama-server"
    out, i = [], 1
    while i < len(words):
        value = words[i + 1] if i + 1 < len(words) and not words[i + 1].startswith("-") else None
        out.append((words[i], value))
        i += 1 if value is None else 2
    return out


def q_records() -> list:
    return [json.loads(f.read_text(encoding="utf-8")) for f in (Q_DIR / "sq1").glob("*__rep*.json")]


class TheBlock(unittest.TestCase):

    def test_it_stands_once_before_what_it_found(self):
        found, words = block(), part("docs/findings.md, the words used")
        self.assertEqual(DOC.read("docs/settings.md"), found + "\n")
        self.assertEqual((DOC.everywhere().count(found), DOC.everywhere().count(words)), (1, 1))
        self.assertIn("\n\n" + words + "\n\n## What it found\n", DOC.read("docs/findings.md"))

    def test_the_front_pages_command_is_the_blocks(self):
        front = DOC.read("README.md")
        here = front[front.index("\n## What to run\n"):front.index("\n## The crashes\n")]
        self.assertEqual(command(here), command(block()))

    def test_the_script_prints_it(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "summary.py")], cwd=ROOT, capture_output=True,
                           timeout=600, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        self.assertEqual(p.stdout, f"<!-- docs/settings.md, what to run -->\n{block()}\n\n"
                                   f"<!-- docs/findings.md, the words used -->\n"
                                   f"{part('docs/findings.md, the words used')}\n\n")

    def test_the_command_is_one_a_run_used(self):
        argv = next(r for r in q_records() if r["arm"] == "spec-mtpe-n2-u4897f07-mtp1207-t1")["argv"]
        ran = {(a, argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("-") else None)
               for i, a in enumerate(argv) if a.startswith("-")}
        for flag, value in command(block()):
            with self.subTest(flag=flag):
                if flag == "-m":
                    self.assertTrue(any(a == "-m" and v.endswith("/" + value) for a, v in ran))
                else:
                    self.assertIn((flag, value), ran)
        given = dict(command(block()))
        self.assertEqual((given["--spec-type"], given["--spec-draft-n-max"], given["--parallel"]),
                         ("draft-mtp", "2", "1"))

    def test_the_rates_are_the_records(self):
        sums: dict = {}
        for rec in q_records():
            tokens, ms = sums.get(rec["arm"], (0, 0.0))
            sums[rec["arm"]] = (tokens + sum(r["predicted_n"] for r in rec["rows"]),
                                ms + sum(r["predicted_ms"] for r in rec["rows"]))
        base, mtp = (1000 * n / ms for n, ms in (sums["baseline-u4897f07-mtp1207-t1"],
                                                  sums["spec-mtpe-n2-u4897f07-mtp1207-t1"]))
        self.assertIn(f"over all the tokens at the first seed: {base:.0f} tok/s without MTP and {mtp:.0f} with, "
                      f"{mtp / base:.2f} times",
                      block())

    def test_the_memory_peaks_are_the_telemetrys(self):
        peaks = []
        for run in ("q1_20261224_162816", "j1_20261213_055404", "r1_20261227_091754", "v1_20270101_123000"):
            with open(ROOT / "results" / run / "telemetry.csv", encoding="utf-8", newline="") as f:
                peaks.append(max(int(row[2].split()[0]) for row in list(csv.reader(f, skipinitialspace=True))[1:]
                                 if len(row) >= 10))
        self.assertIn(f"at most {peaks[0]:,} of its 24,123 MiB in Q's run", block())
        self.assertIn(f"and {peaks[1]:,} in J's", block())
        flight, letter = max((peaks[2], "R"), (peaks[3], "V"))
        self.assertIn(f"in {letter}'s, with four requests in flight and a context of 65,536, {flight:,}.",
                      " ".join(block().split()))

    def test_its_figures_stand_in_the_phases_own_sections(self):
        # the summary reads each figure from a report; the documents' sections, written by other code or by hand,
        # give the same figures, to more places where the summary rounds
        rest, found = outside_the_block(), block()
        for said, there in (("1.51 times as fast as without speculation (R)", "1.5053"),
                            ("1.22 and 1.19 times as fast as without speculation (R)", "1.2229 and 1.1855"),
                            # V's page: depth 2 over no speculation, two and four in flight, thinking on then off
                            ("1.22 and 1.18 on prompts not used to choose the depth (V)",
                             "1.2222 (1.2186 to 1.2258) | 1.1774 (1.1720 to 1.1829)"),
                            ("1.26 and 1.19, on prompts that chose it (V)",
                             "1.2645 (1.2577 to 1.2713) | 1.1865 (1.1623 to 1.2112)"),
                            ("6 to 32 % slower than depth 1 (E)", "by 6 to 32 %"),
                            ("MTP at depth 7, 0.88, and at depth 8, 0.84", "0.88 and 0.84"),
                            ("134.13 tok/s against 118.19", "134.13 tok/s against 118.19"),
                            ("f16 kept 0.80 of its empty-cache rate, q8_0 0.48", "0.80 of its"),
                            ("44 of 821 requests crashed", "44 of")):
            with self.subTest(figure=said):
                self.assertIn(said, found)
                self.assertIn(there, " ".join(rest.split()))


class TheRefusals(unittest.TestCase):

    def test_depth_1_not_shown_slower_with_thinking_off_in_flight(self):
        path = ROOT / "analysis" / "v_report_v1_20270101_123000.md"
        row = ("| c2-off | depth 1 over depth 2 | 0.9244 | 0.9218 to 0.9270 | 8 | 7.0 "
               "| 0.9234 (0.9197 to 0.9271) over 4 "
               "| depth 1 is shown more than 2 % slower than depth 2 |")
        doctored = row.replace("| depth 1 is shown more than 2 % slower than depth 2 |", "| not shown |")
        real = Path.read_text

        def read_text(p, *args, **kwargs):
            text = real(p, *args, **kwargs)
            if p != path:
                return text
            self.assertEqual(text.count(row), 1)
            return text.replace(row, doctored)
        with mock.patch.object(Path, "read_text", read_text), self.assertRaises(SystemExit) as e:
            S.texts()
        self.assertIn("depth 1 with thinking off in flight was not shown slower than depth 2", str(e.exception))

    def refused(self, why: str, name: str, old: str, new: str):
        real = S.report

        def doctored(key: str) -> str:
            text = real(key)
            if key == name:
                self.assertEqual(text.count(old), 1, old)
                return text.replace(old, new)
            return text
        with mock.patch.object(S, "report", doctored), self.assertRaises(SystemExit) as e:
            S.texts()
        self.assertIn(why, str(e.exception))

    def test_a_crash_at_stock_clocks(self):
        self.refused("the stock-clock replay has a crash", "g", "| 20261208 | default | 0, 0 | 9,147 | 0 |",
                     "| 20261208 | default | 0, 0 | 9,147 | 1 |")

    def test_a_condition_phase_r_did_not_give_to_depth_2(self):
        real = S.report
        line = "- setting: new file, depth 2 (decided)"

        def doctored(key: str) -> str:
            text = real(key)
            return text.replace(line, "- setting: old file, depth 1 (decided)", 1) if key == "r" else text
        with mock.patch.object(S, "report", doctored), self.assertRaises(SystemExit) as e:
            S.texts()
        self.assertIn("did not decide depth 2", str(e.exception))

    def test_a_depth_1_file_not_shown_slower(self):
        real = S.report

        def doctored(key: str) -> str:
            text = real(key)
            return text.replace("| shown more than 2 % slower |", "| not shown |", 1) if key == "r" else text
        with mock.patch.object(S, "report", doctored), self.assertRaises(SystemExit) as e:
            S.texts()
        self.assertIn("not shown slower than depth 2", str(e.exception))

    def test_a_run_with_the_prompt_cache_on(self):
        with mock.patch.object(S, "argvs", lambda run: [["llama-server", "--parallel", "1"]]):
            with self.assertRaises(SystemExit) as e:
                S.texts()
        self.assertIn("a run had the prompt cache on", str(e.exception))

    def test_a_truncated_arm_ahead_of_depth_1(self):
        self.refused("not all slower than depth 1", "e", "| spec-mtpe-n2-p30 | spec-mtpe-n1 | 9 | 0.9393 |",
                     "| spec-mtpe-n2-p30 | spec-mtpe-n1 | 9 | 1.0393 |")

    def test_a_phase_on_another_build(self):
        for phase in ("D1", "J"):
            builds = dict(S.DS.server_builds(), **{phase: {"4897f0762"}})
            with self.subTest(phase=phase), mock.patch.object(S.DS, "server_builds", lambda: builds):
                with self.assertRaises(SystemExit) as e:
                    S.texts()
                self.assertIn("ran another build", str(e.exception))

    def test_a_replay_on_another_build(self):
        with mock.patch.object(S, "replay_binaries", lambda: {"/x/4897f076/llama.cpp/build/bin/llama-server"}):
            with self.assertRaises(SystemExit) as e:
                S.texts()
        self.assertIn("the replay ran another build", str(e.exception))

    def test_l2_at_stock_memory_clock(self):
        with mock.patch.object(S, "memory_clocks", lambda run: {405, 9501, 9901}):
            with self.assertRaises(SystemExit) as e:
                S.texts()
        self.assertIn("another memory clock", str(e.exception))

    def test_a_phase_at_other_clocks(self):
        zeroed = [p for p in S.DS.offsets_read_zeroed() if p != "K"]
        with mock.patch.object(S.DS, "offsets_read_zeroed", lambda: zeroed), self.assertRaises(SystemExit) as e:
            S.texts()
        self.assertIn("ran at other clocks", str(e.exception))

    def test_an_n_gram_arm_that_drafted(self):
        self.refused("drafted 2,000 tokens or more", "d1", "| ngram-mod-n24 | 1757 |", "| ngram-mod-n24 | 21757 |")


if __name__ == "__main__":
    unittest.main()
