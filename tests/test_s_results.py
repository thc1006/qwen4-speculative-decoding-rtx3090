"""Phase S's results: the committed texts are analysis/s_results.py's output, the raw records hold what the texts
say of them, and the script refuses a report or records its sentences do not fit."""
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import disclosures as DS  # noqa: E402
import k_results as KRS  # noqa: E402
import s_results as S  # noqa: E402

RUN, FIRST = S.RUN, S.FIRST
NOTE = "### Phase S's first run, and why it is run again, 2026-12-29"


def doc(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


class TheTexts(unittest.TestCase):

    def test_each_text_stands_once_in_its_document(self):
        for name, block in S.texts().items():
            with self.subTest(block=name):
                self.assertEqual(doc(name.split(", ")[0]).count(block), 1)

    def test_the_script_prints_them(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "s_results.py")], cwd=ROOT, capture_output=True,
                           timeout=600, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        self.assertEqual(p.stdout, "".join(f"<!-- {n} -->\n{t}\n\n" for n, t in S.texts().items()))

    def test_the_responses_without_an_answer_are_counted_again(self):
        got = {}
        for f in (RUN / "sq1").glob("*__rep*.json"):
            record = json.loads(f.read_text(encoding="utf-8"))
            if record["think"] is False:
                continue
            flight = record["concurrency"]
            none, of = got.get(flight, (0, 0))
            got[flight] = (none + sum(x["n_content_chars"] == 0 for x in record["rows"]), of + len(record["rows"]))
        self.assertEqual(S.facts()["no_answer"], [got[n] for n in (1, 2, 4)])


class TheRawRecords(unittest.TestCase):

    def test_all_results_rebuilds_byte_for_byte_in_both_runs(self):
        # the runner's all_results.json, over 200 MB, is not committed (GitHub refuses a file past 100 MB);
        # ALL_RESULTS.txt lists the records it holds, in order, and the sha256 they rebuild to
        src = (ROOT / "bench" / "retest_runner.py").read_text(encoding="utf-8")
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "record_json")
        ns = {"json": json, "re": re, "STREAM": True}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "record_json", "exec"), ns)
        for run in (RUN, FIRST):
            with self.subTest(run=run.name):
                note = (run / "ALL_RESULTS.txt").read_text(encoding="utf-8")
                names = [x for x in note.splitlines() if re.fullmatch(r"sq1/\S+__rep\d\.json", x)]
                self.assertEqual(len(names), 96)
                self.assertEqual(sorted(names), sorted(f"sq1/{f.name}" for f in (run / "sq1").glob("*__rep*.json")))
                stated, = re.findall(r"sha256 ([0-9a-f]{64})", note)
                text = ns["record_json"]([json.loads((run / n).read_text(encoding="utf-8")) for n in names]) + "\n"
                self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), stated)

    def test_the_record_files_say_host_where_the_name_stood(self):
        pilot = ROOT / S.PILOT
        files = [run / f for run in (RUN, FIRST) for f in ("env.txt", "offsets.txt", "sq1.console", "sq1/manifest.json")]
        files += [pilot / f for f in ("env.txt", "offsets.txt", "s1.console", "s1/manifest.json")]
        for f in files:
            with self.subTest(file=str(f.relative_to(ROOT))):
                self.assertIn("<host>", f.read_text(encoding="utf-8"))

    def test_the_pilot_ran_on_an_ancestor_of_each_runs_commit(self):
        ancestry = json.loads(doc("docs/pilot_ancestry.json"))
        for run in (RUN, FIRST):
            with self.subTest(run=run.name):
                ctl = (run / "s_control_check.txt").read_text(encoding="utf-8").split()
                commit = re.search(r"^git: ([0-9a-f]{40}) 0 modified", (run / "env.txt").read_text(encoding="utf-8"),
                                   re.M)
                self.assertEqual((ctl[0], Path(ctl[1]).name), ("pass", Path(S.PILOT).name))
                self.assertEqual((ctl[2], ctl[3], ctl[5], ctl[6], ctl[7]),
                                 ("pilot", "commit", "run", "commit", commit.group(1)))
                self.assertEqual(ancestry[f"{ctl[4]} {ctl[7]}"], [])

    def test_the_rerun_ran_on_a_commit_that_holds_the_note_on_it(self):
        if not (ROOT / ".git").exists():
            sys.stderr.write("\nSKIPPED LOUDLY: not a clone, so the runs' commits cannot be read\n")
            self.skipTest("not a clone")
        def registration(run: Path) -> str:
            commit = re.search(r"^git: ([0-9a-f]{40})", (run / "env.txt").read_text(encoding="utf-8"), re.M).group(1)
            return subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:PREREGISTRATION.md"],
                                  capture_output=True, text=True, check=True).stdout
        self.assertIn(f"\n{NOTE}\n", registration(RUN))
        self.assertNotIn(f"\n{NOTE}\n", registration(FIRST))

    def test_the_grades_cover_the_graded_requests(self):
        g = json.loads((RUN / "s_grade.json").read_text(encoding="utf-8"))["graded"]
        self.assertEqual({x["kind"] for x in g}, {"gsm8k", "humaneval"})
        # 20 prompts of the two kinds in each of the 96 arm-runs
        self.assertEqual(len(g), 96 * 20)


class TheRefusals(unittest.TestCase):

    def refused(self, why: str, old: str, new: str):
        text = S.REPORT.read_text(encoding="utf-8")
        self.assertIn(old, text)
        with tempfile.TemporaryDirectory() as tmp:
            doctored = Path(tmp) / S.REPORT.name
            doctored.write_text(text.replace(old, new, 1), encoding="utf-8")
            S.facts.cache_clear()
            self.addCleanup(S.facts.cache_clear)
            with mock.patch.object(S, "REPORT", doctored), self.assertRaises(SystemExit) as e:
                S.facts()
        self.assertIn(why, str(e.exception))

    def refused_records(self, why: str, run: Path, change):
        real = S.records

        def doctored(r: Path) -> list:
            recs = real(r)
            if r != run:
                return recs
            recs = [dict(x) for x in recs]
            change(recs)
            return recs
        S.facts.cache_clear()
        self.addCleanup(S.facts.cache_clear)
        with mock.patch.object(S, "records", doctored), self.assertRaises(SystemExit) as e:
            S.facts()
        self.assertIn(why, str(e.exception))

    def test_a_request_not_counted(self):
        self.refused("not every request counted", "9600 of 9600 requests counted", "9599 of 9600 requests counted")

    def test_a_known_negative_that_differs(self):
        self.refused("the known negative", "- holds: 0 of 800 judged", "- holds: 1 of 800 judged")

    def test_a_crash_in_the_report(self):
        self.refused("a crash or an Xid line", "- no crash recorded", "- one crash recorded")

    def test_a_first_run_that_was_judged(self):
        self.refused("does not give the first run as stopped", "reasons for no verdicts: 1, the first: the run has "
                     "STOPPED.txt", "reasons for no verdicts: 0")

    def test_depth_2_not_within_depth_3_with_thinking_on(self):
        self.refused("depth 2 against depth 3 at on", "depth 2 was shown not more than 2 % slower than depth 3",
                     "depth 2 was not shown not more than 2 % slower than depth 3")

    def test_depth_1_not_shown_slower(self):
        self.refused("the verdicts at on", "| depth 1 is shown more than 2 % slower than depth 2 |", "| not shown |")

    def test_depth_3_not_higher_with_thinking_off(self):
        self.refused("depth 3's estimate with thinking off", "| off | depth 3 over no speculation | 1.5403 |",
                     "| off | depth 3 over no speculation | 1.5003 |")

    def test_a_decision_in_flight(self):
        self.refused("a decision at c2", "- no decision: the README keeps its setting", "- the rule gives depth 2")

    def test_a_comparison_in_flight_on_another_count(self):
        self.refused("not every comparison judged in flight used 4", "4 sub-blocks (without 1, 2, 5, 7",
                     "5 sub-blocks (without 1, 2, 5, 7")

    def test_a_collapse_counted_without_speculation(self):
        row = re.search(r"^\| c2 \| baseline-u4897f07-mtp1207-c2 \|.*\| listed \|$",
                        S.REPORT.read_text(encoding="utf-8"), re.M).group(0)
        self.refused("the collapses in flight", row, row.replace("| listed |", "| counted |"))

    def test_a_prediction_that_failed(self):
        self.refused("a prediction failed", "- 4, L at on: depth 1 shown more than 2 % slower than depth 2: correct "
                     "(shown)", "- 4, L at on: depth 1 shown more than 2 % slower than depth 2: wrong (not shown)")

    def test_a_response_without_an_answer_short_of_the_cap(self):
        def change(recs):
            record = next(x for x in recs if not x["arm"].endswith("-think0"))
            rows = [dict(x) for x in record["rows"]]
            rows[0].update(content="", finish_reason="stop", predicted_n=40)
            record["rows"] = rows
        self.refused_records("stopped before the cap", RUN, change)

    def test_a_crash_in_the_first_run(self):
        def change(recs):
            recs[0]["crashed"] = True
        self.refused_records(f"a crash or an Xid line in {FIRST.name}", FIRST, change)

    def test_a_decision_in_flight_read_by_the_texts_of_other_phases(self):
        text = DS.S_REPORT.read_text(encoding="utf-8")
        old = "- no decision: the README keeps its setting"
        self.assertEqual(text.count(old), 2)
        with tempfile.TemporaryDirectory() as tmp:
            doctored = Path(tmp) / DS.S_REPORT.name
            doctored.write_text(text.replace(old, "- the rule gives depth 2", 1), encoding="utf-8")
            with mock.patch.object(DS, "S_REPORT", doctored), self.assertRaises(SystemExit) as e:
                DS.s_decisions()
        self.assertIn("decide nothing in flight", str(e.exception))

    def test_a_crash_in_the_first_run_read_by_the_crash_texts(self):
        crashed = dict(DS.s_first(), crashed=1)
        with mock.patch.object(DS, "s_first", lambda: crashed), self.assertRaises(SystemExit) as e:
            KRS.texts(ROOT / "results" / "k1_20261214_155230")
        self.assertIn("Phase S's two runs are not as the texts say", str(e.exception))


if __name__ == "__main__":
    unittest.main()
