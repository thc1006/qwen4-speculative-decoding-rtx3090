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
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import q_results as QR  # noqa: E402
import r_results as RRS  # noqa: E402
import s_results as SRS  # noqa: E402
import t_results as TR  # noqa: E402
import v_results as VRS  # noqa: E402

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
    """disclosures.py's `heat` against a second reading of the telemetry and the records. Up to Phase F the
    records carry no wall_offset: here a request's host time comes from the arm-run's own requests_started_unix,
    which its first request's t_start is."""

    @staticmethod
    def stamp(x: str) -> float:  # the telemetry's local time, UTC+8, as seconds since the epoch
        d = datetime.strptime(x, "%Y/%m/%d %H:%M:%S.%f")
        return calendar.timegm(d.timetuple()) + d.microsecond / 1e6 - 8 * 3600

    def heat(self) -> dict:
        try:
            return QR.DS.heat()
        except SystemExit as e:
            self.fail(f"the heat was not read: {e}")

    def test_the_slowdown_counts_are_the_telemetrys(self):
        h = self.heat()
        self.assertEqual(sorted(h["runs"]), sorted("A A2 D1 D2 D3 E F G H I J K M N P Q R S S V".split()))
        hw, during, crash, hw_during, qwen36 = {}, {}, {}, 0, 0
        share = arm_below = single_below = 0.0
        share_by_run: dict = {}
        by_run = {}
        for d in sorted((ROOT / "results").iterdir()):
            stem = d.name.split("_")[0]
            phase = stem.upper() if stem in ("a2", "d1", "d2", "d3") else stem[:-1].upper() if stem.endswith("1") \
                else stem.upper()
            if phase not in h["runs"] or not d.is_dir():
                continue
            lines = [x.split(", ") for x in (d / "telemetry.csv").read_text(encoding="utf-8").splitlines()[1:]]
            tel = [(self.stamp(x[0]), int(x[-1], 16), float(x[5].split()[0])) for x in lines if len(x) == 10]
            n = sum(bool(v & 0x40) for _, v, _ in tel)
            if n:
                hw[phase] = n
            spans: dict = {}
            cut: list = []
            for f in d.rglob("*__rep*.json"):
                rec = json.loads(f.read_text(encoding="utf-8"))
                rows = rec.get("rows", [])
                off = {s["instance"]: s["wall_offset"] for s in rec.get("servers", []) if "wall_offset" in s}
                if not off and rows:
                    first = rec["wall_clock"]["requests_started_unix"] - min(r["t_start"] for r in rows)
                for r in rows:
                    k = off[r["server_instance"]] if off else first
                    spans.setdefault(rec["arm"], []).append((r["t_start"] + k, r["t_end"] + k))
                if rec.get("crashed"):
                    cut.append(max(r["t_end"] for r in rows) + first if rows else None)
            if cut:  # each crashed arm-run's samples, from its last answer to the next Xid
                xid = [datetime.fromisoformat(x.split()[0]).timestamp()
                       for x in (d / "kernel.log").read_text(encoding="utf-8", errors="replace").splitlines()
                       if "Xid" in x]
                self.assertEqual(len(xid), len(cut))
                crash[phase] = 0
                for last in filter(None, cut):
                    end = min(x for x in xid if x > last - 1) + 1
                    crash[phase] += sum(bool(v & 0x20) for t, v, _ in tel if last < t <= end)
            during.setdefault(phase, 0)
            by_run[d.name] = 0
            for arm, of_arm in spans.items():
                merged: list = []
                for b, e in sorted(of_arm):
                    if merged and b <= merged[-1][1]:
                        merged[-1][1] = max(merged[-1][1], e)
                    else:
                        merged.append([b, e])
                i, inside = 0, []
                for t, v, mhz in tel:
                    while i < len(merged) and merged[i][1] < t:
                        i += 1
                    if i < len(merged) and merged[i][0] <= t:
                        inside.append((v, mhz))
                during[phase] += sum(bool(v & 0x20) for v, _ in inside)
                by_run[d.name] += sum(bool(v & 0x20) for v, _ in inside)
                hw_during += sum(bool(v & 0x40) for v, _ in inside)
                qwen36 += sum(bool(v & 0x20) for v, _ in inside) if phase == "N" and "qwen36" in arm else 0
                hot = [mhz for v, mhz in inside if v & 0x60]
                if hot:
                    cool = sum(mhz for v, mhz in inside if not v & 0x60) / (len(inside) - len(hot))
                    share = max(share, len(hot) / len(inside))
                    share_by_run[d.name] = max(share_by_run.get(d.name, 0.0), len(hot) / len(inside))
                    arm_below = max(arm_below, 1 - sum(hot) / len(hot) / cool)
                    single_below = max(single_below, 1 - min(hot) / cool)
        self.assertEqual((h["hw"], h["during"], h["by_run"], h["hw_during"], h["n_qwen36"], h["crash"]),
                         (hw, during, by_run, hw_during, qwen36, crash))
        self.assertEqual(h["share_by_run"].keys(), share_by_run.keys())
        for name, got in (("share", share), ("arm_below", arm_below), ("single_below", single_below)):
            self.assertAlmostEqual(h[name], got, places=9, msg=name)

    def test_the_words_stop_on_other_counts(self):
        h = self.heat()
        QR.heat_text(h, ("R", "V"), ("S",))  # the counts as they are pass, so each change below is what stops it
        for change in ({"n_qwen36": 10}, {"hw": {"D2": 1, "E": 2}}, {"during": dict(h["during"], H=1)},
                       {"hw_during": 1}, {"share": 0.2}, {"single_below": 0.06},
                       {"share_by_run": dict(h["share_by_run"], r1_20261227_091754=0.055)},
                       {"share_by_run": dict(h["share_by_run"], s1_20261229_032951=0.055)}, {"crash": dict(h["crash"], D3=0)},
                       {"during": dict(h["during"], R=1)}, {"during": dict(h["during"], S=0)},
                       {"dirs": dict(h["dirs"], S=h["dirs"]["S"][:1])}):
            with self.subTest(change=list(change)):
                err = io.StringIO()
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
                    QR.heat_text(dict(h, **change), ("R", "V"), ("S",))

    def test_the_bounds_are_rounded_up(self):
        h = self.heat()
        words = QR.heat_text(dict(h, arm_below=0.01401, single_below=0.02), ("R", "V"), ("S",))
        self.assertIn("no more than 1.5 % below that of its other samples, and single ones up to 2.0 % below", words)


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
        results = "\n\n" + self.t["PREREGISTRATION.md, the results"] + "\n\n## Phase R: "
        self.assertIn(results, doc("PREREGISTRATION.md"))
        # the page is the printed section and nothing else
        self.assertEqual(doc("docs/phases/q.md"), self.t["docs/phases/q.md, the Phase Q section"] + "\n")
        # the bullet is followed by Phases R's, S's, T's and V's, and the row by theirs, which end the index
        found, index = doc("docs/findings.md"), doc("docs/phases/README.md")
        rt, st, tt, vt = RRS.texts(), SRS.texts(), TR.texts(), VRS.texts()
        self.assertIn(self.t["docs/findings.md, what it found, Phase Q"] + "\n"
                      + rt["docs/findings.md, what it found, Phase R"] + "\n"
                      + st["docs/findings.md, what it found, Phase S"] + "\n"
                      + tt["docs/findings.md, what it found, Phase T"] + "\n"
                      + vt["docs/findings.md, what it found, Phase V"] + "\n- **MTP changed the generated text", found)
        self.assertTrue(index.endswith("\n" + self.t["docs/phases/README.md, the row of phases, Phase Q"] + "\n"
                                       + rt["docs/phases/README.md, the row of phases, Phase R"] + "\n"
                                       + st["docs/phases/README.md, the row of phases, Phase S"] + "\n"
                                       + tt["docs/phases/README.md, the row of phases, Phase T"] + "\n"
                                       + vt["docs/phases/README.md, the row of phases, Phase V"] + "\n"), index[-300:])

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

    def test_depth_3_apart_at_the_power_cap(self):
        self.refused("were not within 0.15 % of its others",
                     more=self.doctored(MORE, "probabilistic drafts 3 of 8 arm-runs, +0.138 %",
                                        "probabilistic drafts 3 of 8 arm-runs, -0.638 %"))

    def test_depth_3_at_two_clocks(self):
        self.refused("were not within 0.15 % of its others",
                     more=self.doctored(MORE, "was 1919.8 to 1920.5 MHz", "was 1919.0 to 1920.5 MHz"))

    def test_a_first_arm_run_that_did_not_start_cooler(self):
        self.refused("did not start cooler",
                     more=self.doctored(MORE, "read the core at 48 °C", "read the core at 75 °C"))

    def test_more_empty_answers_than_responses_at_the_cap(self):
        self.refused("the responses with no answer",
                     more=self.doctored(MORE, "Of them 176 gave no answer", "Of them 513 gave no answer"))

    def test_a_memory_temperature_that_was_read(self):
        with mock.patch.object(QR, "vram_runs", lambda *a: 15):
            self.refused("15 runs read the memory temperature by 2026-12-25, not 16")
        with mock.patch.object(QR, "vram_runs", lambda until=None: 16 if until else 18):
            self.refused("18 runs read the memory temperature, not 20")

    def test_a_memory_temperature_that_failed_another_way(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "results" / "x1_20000101_000000" / "sq1"
            run.mkdir(parents=True)
            for value, why in (("unavailable: exit 1: no such device", "did not fail with Errno 22"),
                               ("71", "read a memory temperature")):
                (run / "a__rep0.json").write_text(json.dumps({"vram_temp_before": value}), encoding="utf-8")
                with self.subTest(value=value), mock.patch.object(QR, "ROOT", Path(d)):
                    with self.assertRaises(SystemExit) as e:
                        QR.vram_runs.__wrapped__()
                    self.assertIn(why, str(e.exception))

    def test_the_results_count_the_runs_of_their_date(self):
        self.assertEqual((QR.vram_runs(QR.DATE), QR.vram_runs()), (16, 20))
        t = QR.texts(RUN)
        self.assertIn("in each of the 16 llama-server runs", " ".join(t["PREREGISTRATION.md, the results"].split()))
        self.assertIn("In all 16 llama-server runs", " ".join(t["PREREGISTRATION.md, the results"].split()))
        readme_part = " ".join(t["docs/limitations.md, not covered: memory temperature"].split())
        self.assertIn("in all 20 of them", readme_part)
        self.assertIn("On the first host, in all 20 llama-server runs", readme_part)
        self.assertIn("On the second host, in Phase T, the software flag stood in 17 of 13,415 samples", readme_part)
        self.assertIn("R's and V's.", readme_part)

    def test_a_hardware_flag_on_the_second_host_is_refused(self):
        QR.texts(RUN)  # the heat over the runs, cached, is read from the tree's results
        t = QR.DS.RUN_OF["T"]
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            (res / t).mkdir()
            first, rest = (ROOT / "results" / t / "watch.jsonl").read_text(encoding="utf-8").split("\n", 1)
            sample = json.loads(first)
            sample["gpu"]["reasons"] |= 0x40
            (res / t / "watch.jsonl").write_text(json.dumps(sample) + "\n" + rest, encoding="utf-8")
            with mock.patch.object(QR.DS, "RES", res), self.assertRaises(SystemExit) as e:
                QR.texts(RUN)
        self.assertIn("Phase T's slowdown flags are not as the text says", str(e.exception))

    def test_a_power_brake_or_a_hardware_slowdown_on_the_second_host_is_refused(self):
        QR.texts(RUN)  # the heat over the runs, cached, is read from the tree's results
        t = QR.DS.RUN_OF["T"]
        for name, bit in (("a power brake", 0x80), ("a hardware slowdown", 0x8)):
            with self.subTest(flag=name), tempfile.TemporaryDirectory() as d:
                res = Path(d)
                (res / t).mkdir()
                first, rest = (ROOT / "results" / t / "watch.jsonl").read_text(encoding="utf-8").split("\n", 1)
                sample = json.loads(first)
                sample["gpu"]["reasons"] |= bit
                (res / t / "watch.jsonl").write_text(json.dumps(sample) + "\n" + rest, encoding="utf-8")
                with mock.patch.object(QR.DS, "RES", res), self.assertRaises(SystemExit) as e:
                    QR.texts(RUN)
                self.assertIn("a power brake or a hardware slowdown in Phase T", str(e.exception))


if __name__ == "__main__":
    unittest.main()
