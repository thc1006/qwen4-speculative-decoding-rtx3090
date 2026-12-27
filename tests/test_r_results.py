"""Phase R's results: the committed texts are analysis/r_results.py's output, the raw records hold what the texts
say of them, and the script refuses a report its sentences do not fit."""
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
import r_results as R  # noqa: E402

RUN = R.RUN


def doc(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


class TheTexts(unittest.TestCase):

    def test_each_text_stands_once_in_its_document(self):
        for name, block in R.texts().items():
            with self.subTest(block=name):
                self.assertEqual(doc(name.split(", ")[0]).count(block), 1)

    def test_the_script_prints_them(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "r_results.py")], cwd=ROOT, capture_output=True,
                           timeout=600, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        self.assertEqual(p.stdout, "".join(f"<!-- {n} -->\n{t}\n\n" for n, t in R.texts().items()))


class TheRawRecords(unittest.TestCase):

    def test_all_results_rebuilds_byte_for_byte(self):
        # the runner's all_results.json, 176 MB, is not committed (GitHub refuses a file past 100 MB);
        # ALL_RESULTS.txt lists the records it holds, in order, and the sha256 they rebuild to
        src = (ROOT / "bench" / "retest_runner.py").read_text(encoding="utf-8")
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "record_json")
        ns = {"json": json, "re": re, "STREAM": True}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "record_json", "exec"), ns)
        note = (RUN / "ALL_RESULTS.txt").read_text(encoding="utf-8")
        names = [x for x in note.splitlines() if re.fullmatch(r"sq1/\S+__rep\d\.json", x)]
        self.assertEqual(len(names), 96)
        self.assertEqual(sorted(names), sorted(f"sq1/{f.name}" for f in (RUN / "sq1").glob("*__rep*.json")))
        stated, = re.findall(r"sha256 ([0-9a-f]{64})", note)
        text = ns["record_json"]([json.loads((RUN / n).read_text(encoding="utf-8")) for n in names]) + "\n"
        self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), stated)

    def test_the_eight_files_say_host_where_the_name_stood(self):
        pilot = ROOT / R.PILOT
        files = [RUN / f for f in ("env.txt", "offsets.txt", "sq1.console", "sq1/manifest.json")]
        files += [pilot / f for f in ("env.txt", "offsets.txt", "r1.console", "r1/manifest.json")]
        for f in files:
            with self.subTest(file=str(f.relative_to(ROOT))):
                self.assertIn("<host>", f.read_text(encoding="utf-8"))
        note = " ".join((RUN / "HOSTNAME.txt").read_text(encoding="utf-8").split())
        self.assertIn("in env.txt, offsets.txt, sq1.console and sq1/manifest.json of this run", note)
        self.assertIn("in env.txt, offsets.txt, r1.console and r1/manifest.json of the load pilot", note)

    def test_the_pilot_ran_on_an_ancestor_of_the_runs_commit(self):
        ctl = (RUN / "r_control_check.txt").read_text(encoding="utf-8").split()
        commit = re.search(r"^git: ([0-9a-f]{40}) 0 modified", (RUN / "env.txt").read_text(encoding="utf-8"), re.M)
        self.assertEqual((ctl[0], Path(ctl[1]).name), ("pass", Path(R.PILOT).name))
        self.assertEqual((ctl[2], ctl[3], ctl[5], ctl[6], ctl[7]),
                         ("pilot", "commit", "run", "commit", commit.group(1)))
        ancestry = json.loads(doc("docs/pilot_ancestry.json"))
        self.assertEqual(ancestry[f"{ctl[4]} {ctl[7]}"], [])

    def test_the_grades_cover_the_graded_requests(self):
        g = json.loads((RUN / "n_grade.json").read_text(encoding="utf-8"))["graded"]
        self.assertEqual(len(g), 12 * 8 * 20)
        self.assertEqual({x["kind"] for x in g}, {"gsm8k", "humaneval"})


class TheRefusals(unittest.TestCase):

    def refused(self, why: str, old: str, new: str):
        text = R.REPORT.read_text(encoding="utf-8")
        self.assertIn(old, text)
        with tempfile.TemporaryDirectory() as tmp:
            doctored = Path(tmp) / R.REPORT.name
            doctored.write_text(text.replace(old, new, 1), encoding="utf-8")
            R.facts.cache_clear()
            self.addCleanup(R.facts.cache_clear)
            with mock.patch.object(R, "REPORT", doctored), self.assertRaises(SystemExit) as e:
                R.facts()
        self.assertIn(why, str(e.exception))

    def test_a_request_not_counted(self):
        self.refused("not every request counted", "9600 of 9600 requests counted", "9599 of 9600 requests counted")

    def test_a_known_negative_that_differs(self):
        self.refused("the known negative", "- holds: 0 of 400 judged", "- holds: 1 of 400 judged")

    def test_a_crash(self):
        self.refused("a crash or an Xid line", "- no crash recorded", "- one crash recorded")

    def test_a_file_at_depth_1_not_shown_slower(self):
        self.refused("a C or D verdict", "| shown more than 2 % slower |", "| not shown |")

    def test_a_setting_that_keeps_the_old_file(self):
        self.refused("the settings", "- setting: new file, depth 2 (decided)", "- setting: old file, depth 1 (decided)")

    def test_a_prediction_that_failed(self):
        self.refused("a prediction failed", "- 4, D at off: shown more than 2 % slower: correct (shown)",
                     "- 4, D at off: shown more than 2 % slower: wrong (not shown)")

    def test_a_figure_that_moves_with_the_removed_sub_blocks(self):
        self.refused("moves with the removed sub-blocks", "1.1882 (1.1768 to 1.1996)", "1.2882 (1.1768 to 1.1996)")

    def test_a_verdict_that_turns_with_the_removed_sub_blocks(self):
        self.refused("moves with the removed sub-blocks", "0.9288 (0.9235 to 0.9342)", "0.9288 (0.9235 to 0.9842)")

    def test_a_prompt_left_out_for_another_reason(self):
        self.refused("why prompts were left out", "  - dolly14658_closed_qa: ", "  - he69_code: ")

    def test_an_arm_that_set_ubatch(self):
        for flag in ("-ub", "--ubatch-size"):
            with self.subTest(flag=flag):
                with self.assertRaises(SystemExit) as e:
                    R.default_ubatch([{"argv": ["llama-server", flag, "128"]}])
                self.assertIn("an arm set -ub", str(e.exception))

    def test_a_gain_that_does_not_repeat_phase_ps(self):
        self.refused("not within 0.003", "| T1 | 1.5037 |", "| T1 | 1.4537 |")


if __name__ == "__main__":
    unittest.main()
