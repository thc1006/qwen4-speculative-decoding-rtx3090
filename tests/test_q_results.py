"""Phase Q's results in the documents against analysis/q_results.py's output, and its refusals."""
import ast
import calendar
import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import q_results as QR  # noqa: E402

RUN = ROOT / "results" / "q1_20261224_162816"
REPORT = (ROOT / "analysis" / f"q_report_{RUN.name}.md").read_text(encoding="utf-8")
MORE = (ROOT / "analysis" / f"q_more_{RUN.name}.md").read_text(encoding="utf-8")


def doc(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


class TheRawRecords(unittest.TestCase):
    def test_all_results_rebuilds_byte_for_byte(self):
        # the runner's all_results.json, 141 MB, is not committed (GitHub refuses a file past 100 MB);
        # ALL_RESULTS.txt lists the records it holds, in order, and the sha256 they rebuild to
        src = (ROOT / "bench" / "retest_runner.py").read_text(encoding="utf-8")
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "record_json")
        ns = {"json": json, "re": re, "STREAM": True}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "record_json", "exec"), ns)
        note = (RUN / "ALL_RESULTS.txt").read_text(encoding="utf-8")
        names = [x for x in note.splitlines() if re.fullmatch(r"sq1/\S+__rep\d\.json", x)]
        self.assertEqual(sorted(names), sorted(f"sq1/{f.name}" for f in (RUN / "sq1").glob("*__rep*.json")))
        stated, = re.findall(r"sha256 ([0-9a-f]{64})", note)
        text = ns["record_json"]([json.loads((RUN / n).read_text(encoding="utf-8")) for n in names]) + "\n"
        self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), stated)


class TheHeat(unittest.TestCase):
    """disclosures.py's `heat` against a second reading of the telemetry and the records."""

    @staticmethod
    def stamp(x: str) -> float:  # the telemetry's local time, UTC+8, as seconds since the epoch
        d = datetime.strptime(x, "%Y/%m/%d %H:%M:%S.%f")
        return calendar.timegm(d.timetuple()) + d.microsecond / 1e6 - 8 * 3600

    def test_the_slowdown_counts_are_the_telemetrys(self):
        h = QR.DS.heat()
        self.assertEqual(sorted(h["runs"]), sorted("A A2 D1 D2 D3 E F G H I J K M N P Q".split()))
        hw, during, hw_during, qwen36 = {}, {}, 0, 0
        for phase in h["runs"]:
            d, = (x for x in (ROOT / "results").iterdir()
                  if x.name.split("_")[0] in (phase.lower(), phase.lower() + "1"))
            lines = [x.split(", ") for x in (d / "telemetry.csv").read_text(encoding="utf-8").splitlines()[1:]]
            tel = [(self.stamp(x[0]), int(x[-1], 16)) for x in lines if len(x) == 10]
            n = sum(bool(v & 0x40) for _, v in tel)
            if n:
                hw[phase] = n
            spans: dict = {}
            for f in d.rglob("*__rep*.json"):
                rec = json.loads(f.read_text(encoding="utf-8"))
                off = {s["instance"]: s.get("wall_offset") for s in rec.get("servers", [])}
                for r in rec.get("rows", []):
                    k = off.get(r.get("server_instance"))
                    if k is not None and "t_start" in r:
                        spans.setdefault(rec["arm"], []).append((r["t_start"] + k, r["t_end"] + k))
            if not spans:
                continue
            during[phase] = 0
            for arm, of_arm in spans.items():
                merged: list = []
                for b, e in sorted(of_arm):
                    if merged and b <= merged[-1][1]:
                        merged[-1][1] = max(merged[-1][1], e)
                    else:
                        merged.append([b, e])
                i = 0
                for t, v in tel:
                    while i < len(merged) and merged[i][1] < t:
                        i += 1
                    if i < len(merged) and merged[i][0] <= t:
                        during[phase] += bool(v & 0x20)
                        hw_during += bool(v & 0x40)
                        qwen36 += bool(v & 0x20) and phase == "N" and "qwen36" in arm
        self.assertEqual((h["hw"], h["during"], h["hw_during"], h["n_qwen36"]), (hw, during, hw_during, qwen36))

    def test_the_words_stop_on_other_counts(self):
        h = QR.DS.heat()
        for change in ({"n_qwen36": 10}, {"hw": {"D2": 1, "E": 2}}, {"during": dict(h["during"], H=1)}):
            with self.subTest(change=list(change)):
                err = io.StringIO()
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
                    QR.heat_text(dict(h, **change))


class TheCheckpoints(unittest.TestCase):
    def test_phase_qs_copies_per_request_are_the_logs(self):
        try:
            words = QR.DS.checkpoint_words()
        except SystemExit as e:
            self.fail(f"the checkpoint words were not made: {e}")
        counts, sizes = set(), {}
        for log in sorted((RUN / "sq1" / "server_logs").glob("*.log")):
            arm = log.name.split("__rep")[0]
            # one launch of the slot per request, the warm-up's first
            for request in log.read_text(encoding="utf-8", errors="replace").split("processing task, is_child")[2:]:
                made = re.findall(r"created context checkpoint .*size = ([0-9.]+) MiB", request)
                counts.add(len(made))
                sizes.setdefault(arm, set()).update(map(float, made))
        self.assertEqual(counts, {2, 3})
        base = [s for a, v in sizes.items() if a.startswith("baseline") for s in v]
        mtp = [s for a, v in sizes.items() if a.startswith("spec") for s in v]
        self.assertEqual(words, f"two or three times ({max(base):.0f} MiB a copy without speculation, "
                                f"{min(mtp):.0f} to {max(mtp):.0f} with MTP)")


class TheTexts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = QR.texts(RUN)

    def test_each_part_stands_once_in_its_document(self):
        for name, block in self.t.items():
            with self.subTest(part=name):
                self.assertEqual(doc(name.split(",")[0]).count(block), 1)

    def test_the_parts_stand_where_they_belong(self):
        readme = doc("README.md")
        self.assertTrue(doc("PREREGISTRATION.md").endswith("\n\n" + self.t["PREREGISTRATION.md, the results"] + "\n"))
        section = self.t["README.md, the Phase Q section"]
        self.assertIn(section + "\n\n## The crashes\n", readme)
        self.assertLess(readme.index("\n### P: "), readme.index(section))
        self.assertLess(readme.index(section), readme.index("\n## The crashes\n"))
        self.assertIn(self.t["README.md, what it found, Phase Q"] + "\n- **MTP changed the generated text", readme)
        self.assertIn(self.t["README.md, the row of phases, Phase Q"] + "\n\n<a id=\"phase-l1\">", readme)

    def test_the_script_prints_each_text(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "q_results.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=600)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        self.assertEqual(p.stdout.decode("utf-8"), "".join(f"<!-- {k} -->\n{v}\n\n" for k, v in self.t.items()))


class TheRefusals(unittest.TestCase):
    """The words assume the verdicts, directions and shapes of the run; a report or q_more output that says
    otherwise stops the script."""

    def refused(self, why: str, *, rep: str = REPORT, more: str = MORE) -> None:
        err = io.StringIO()
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stderr(err):
            QR.texts(RUN, rep, more)
        self.assertIn(why, str(e.exception))

    def doctored(self, text: str, old: str, new: str) -> str:
        self.assertEqual(text.count(old), 1, old)
        return text.replace(old, new)

    def test_the_committed_texts_are_taken(self):
        self.assertEqual(QR.texts(RUN, REPORT, MORE), QR.texts(RUN))

    def test_a_known_negative_that_did_not_hold(self):
        self.refused("a known negative did not hold",
                     rep=self.doctored(REPORT, "KN2: 1.0006 (0.9992 to 1.0020), holds",
                                       "KN2: 1.0006 (0.9992 to 1.0020), fails"))

    def test_an_arm_shown_faster_than_the_setting(self):
        self.refused("an arm is shown more than 2 % faster",
                     rep=self.doctored(REPORT, "1.0144 against depth 2 greedy, p 0.8763, not shown",
                                       "1.0144 against depth 2 greedy, p 0.0001, more than 2 % faster"))

    def test_another_setting(self):
        self.refused("the setting changed",
                     rep=self.doctored(REPORT, "Setting: spec-mtpe-n2-u4897f07-mtp1207-t1 (depth 2 greedy stays)",
                                       "Setting: spec-mtpe-n3-u4897f07-mtp1207-t1 (depth 2 greedy stays)"))

    def test_a_prediction_missed(self):
        self.refused("not every scored prediction was correct",
                     rep=self.doctored(REPORT, "within 1.26 to 1.35: correct; more than 1 % faster: correct",
                                       "within 1.26 to 1.35: wrong; more than 1 % faster: correct"))

    def test_probabilistic_drafts_not_faster(self):
        self.refused("a D comparison is not faster",
                     rep=self.doctored(REPORT, "D2: 1.0185 (1.0056 to 1.0315), faster",
                                       "D2: 1.0185 (0.9956 to 1.0315), not shown"))

    def test_an_arm_slower_than_no_speculation_at_a_prompt(self):
        self.refused("slower than no speculation",
                     more=self.doctored(MORE, "depth 3: slower than no speculation at 0 of",
                                        "depth 3: slower than no speculation at 1 of"))

    def test_prompt_time_not_above_at_every_prompt(self):
        self.refused("not above the baseline's at every prompt",
                     more=self.doctored(MORE, "depth 3, probabilistic 100 of 100.",
                                        "depth 3, probabilistic 99 of 100."))

    def test_a_d_interval_that_stays_under_the_margin(self):
        self.refused("is not under 2 % with its interval reaching past it",
                     rep=self.doctored(REPORT, "D2: 1.0185 (1.0056 to 1.0315), faster",
                                       "D2: 1.0185 (1.0056 to 1.0199), faster"))

    def test_another_arm_past_the_margin_weighted_by_tokens(self):
        self.refused("are not the one arm past the margin",
                     more=self.doctored(MORE, "depth 3, probabilistic 0.9989.", "depth 3, probabilistic 1.0353."))

    def test_responses_that_mostly_match(self):
        self.refused("MTP's responses do not mostly differ",
                     more=self.doctored(MORE, "| depth 1 | 2 | 602.5 |", "| depth 1 | 40 | 602.5 |"))

    def test_a_hardware_slowdown_while_requests_ran(self):
        self.refused("0 matches, not one",
                     more=self.doctored(MORE, "ran: 2 (software thermal slowdown 2)",
                                        "ran: 2 (hardware thermal slowdown 2)"))

    def test_depth_3_slower_at_the_power_cap(self):
        self.refused("ran slower than its others",
                     more=self.doctored(MORE, "probabilistic drafts 3 of 8 arm-runs, +0.14 %",
                                        "probabilistic drafts 3 of 8 arm-runs, -0.14 %"))

    def test_a_first_arm_run_that_did_not_start_cooler(self):
        self.refused("did not start cooler and faster",
                     more=self.doctored(MORE, "with the core at 51 °C", "with the core at 75 °C"))

    def test_more_empty_answers_than_responses_at_the_cap(self):
        self.refused("the responses with no answer",
                     more=self.doctored(MORE, "Of them 176 gave no answer", "Of them 513 gave no answer"))

    def test_a_memory_temperature_that_was_read(self):
        with mock.patch.object(QR, "vram_runs", lambda: 15):
            self.refused("15 runs read the memory temperature")


if __name__ == "__main__":
    unittest.main()
