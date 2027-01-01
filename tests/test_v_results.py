"""Phase V's results: the committed texts are analysis/v_results.py's output, the raw records hold what the texts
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
import v_results as V  # noqa: E402

RUN = V.RUN


def doc(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def run_files() -> list:
    return sorted((RUN / "sq1").glob("*__rep*.json"))


# a refusal is a SystemExit; with its check gone the script may go on and fail on what the check guarded, and that too
# is this test failing, not an error in it
RAISED = (SystemExit, KeyError, IndexError, ValueError)


def texts() -> dict:
    try:
        return V.texts()
    except SystemExit as e:  # unittest counts SystemExit as an error, not a failure
        raise AssertionError(str(e)) from None


class TheTexts(unittest.TestCase):

    def test_each_text_stands_once_in_its_document(self):
        for name, block in texts().items():
            with self.subTest(block=name):
                self.assertEqual(doc(name.split(", ")[0]).count(block), 1)

    def test_the_script_prints_them(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "v_results.py")], cwd=ROOT, capture_output=True,
                           timeout=600, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        self.assertEqual(p.stdout, "".join(f"<!-- {n} -->\n{t}\n\n" for n, t in texts().items()))

    def test_the_responses_without_an_answer_are_counted_again(self):
        got = {}
        for f in run_files():
            record = json.loads(f.read_text(encoding="utf-8"))
            if record["think"] is False:
                continue
            flight = record["concurrency"]
            none, of = got.get(flight, (0, 0))
            got[flight] = (none + sum(x["n_content_chars"] == 0 for x in record["rows"]), of + len(record["rows"]))
        self.assertEqual(V.facts()["no_answer"], [got[n] for n in (2, 4)])

    def test_three_windows_end_after_a_worker_was_already_idle(self):
        # counted here from the records alone: with N workers, the (101 - N)th completion is the first one that
        # finds the queue empty; where it comes before the last request is sent, the registered window ran on
        late = []
        for f in run_files():
            record = json.loads(f.read_text(encoding="utf-8"))
            rows = record["rows"]
            idle = sorted(x["t_end"] for x in rows)[len(rows) - record["concurrency"]]
            before = max(x["t_start"] for x in rows) - idle
            if before > 0:
                late.append((record["arm"], before))
        self.assertEqual(len(late), 3)
        self.assertTrue(all(arm.startswith("spec-") and 0.006 < s < 0.009 for arm, s in late), late)


class TheRawRecords(unittest.TestCase):

    def test_all_results_rebuilds_byte_for_byte(self):
        # the runner's all_results.json, over 200 MB, is not committed (GitHub refuses a file past 100 MB);
        # ALL_RESULTS.txt lists the records it holds, in order, and the sha256 they rebuild to
        src = (ROOT / "bench" / "retest_runner.py").read_text(encoding="utf-8")
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "record_json")
        ns = {"json": json, "re": re, "STREAM": True}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "record_json", "exec"), ns)
        note = (RUN / "ALL_RESULTS.txt").read_text(encoding="utf-8")
        names = [x for x in note.splitlines() if re.fullmatch(r"sq1/\S+__rep\d\.json", x)]
        self.assertEqual(len(names), 144)
        self.assertEqual(sorted(names), sorted(f"sq1/{f.name}" for f in run_files()))
        stated, = re.findall(r"sha256 ([0-9a-f]{64})", note)
        text = ns["record_json"]([json.loads((RUN / n).read_text(encoding="utf-8")) for n in names]) + "\n"
        self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), stated)

    def test_the_record_files_say_host_where_the_name_stood(self):
        pilot = ROOT / V.PILOT
        files = [RUN / f for f in ("env.txt", "offsets.txt", "sq1.console", "sq1/manifest.json")]
        files += [pilot / f for f in ("env.txt", "kernel.log", "offsets.txt", "v1.console", "v1/manifest.json")]
        for f in files:
            with self.subTest(file=str(f.relative_to(ROOT))):
                self.assertIn("<host>", f.read_text(encoding="utf-8"))

    def test_the_pilot_ran_on_an_ancestor_of_the_runs_commit(self):
        ancestry = json.loads(doc("docs/pilot_ancestry.json"))
        ctl = (RUN / "v_control_check.txt").read_text(encoding="utf-8").split()
        commit = re.search(r"^git: ([0-9a-f]{40}) 0 modified", (RUN / "env.txt").read_text(encoding="utf-8"), re.M)
        self.assertEqual((ctl[0], Path(ctl[1]).name), ("pass", Path(V.PILOT).name))
        self.assertEqual((ctl[2], ctl[3], ctl[5], ctl[6], ctl[7]), ("pilot", "commit", "run", "commit", commit.group(1)))
        self.assertEqual(ancestry[f"{ctl[4]} {ctl[7]}"], [])


class TheWindowNote(unittest.TestCase):
    """The note says no verdict, decision or score changes with the earlier window; the script checks it."""

    def refused(self, why: str, change):
        data = V.VR.load(RUN)
        real, calls = V.J.judge, []

        def judge(d):
            got = real(d)
            calls.append(1)
            if len(calls) == 2:  # the judgement with the window ended earlier
                change(got)
            return got
        with mock.patch.object(V.J, "judge", judge), self.assertRaises(SystemExit) as e:
            V.window_note(data)
        self.assertEqual(len(calls), 2)
        self.assertIn(why, str(e.exception))

    def test_a_verdict_that_depends_on_where_the_window_ends(self):
        def change(j):
            x = next(c for c in j["comparisons"] if c["judged"])
            x["shown"] = not x["shown"]
        self.refused("a verdict depends on where the window ends", change)

    def test_a_score_that_depends_on_where_the_window_ends(self):
        def change(j):
            p = j["predictions"][0]
            p["held"] = not p["held"]
        self.refused("a decision or a prediction's score depends on where the window ends", change)

    def test_an_interval_that_moves_where_its_ratio_did_not(self):
        def change(j):
            # a thinking-off comparison, whose arm-runs' windows are the same either way
            x = next(c for c in j["comparisons"] if c["cond"] == "c4-off")
            x["hi"] += 0.01
        self.refused("an interval moved where its ratio did not", change)

    def test_a_prompt_still_in_the_queue_when_the_other_worker_finished(self):
        data = V.VR.load(RUN)
        late = []
        for (arm, sub), rnd in sorted(data["counted"].items()):
            res = data["runs"][(rnd, arm, sub)]["res"]
            rows = res["rows"]
            idle = sorted(x["t_end"] for x in rows)[len(rows) - res["concurrency"]]
            if max(x["t_start"] for x in rows) > idle:
                late.append(rows)
        last = max(late[0], key=lambda x: x["t_start"])
        last["since_ready_s"] += 1.0  # taken from the queue a second later than it was
        with self.assertRaises(SystemExit) as e:
            V.window_note(data)
        self.assertIn("had not been taken from the queue", str(e.exception))

    def test_no_window_ending_after_a_worker_was_idle(self):
        data = V.VR.load(RUN)
        real = V.J.D.full_load_window

        def at_the_first_completion(rows):
            return {**real(rows), "end": min(r["t_end"] for r in rows)}
        with mock.patch.object(V.J.D, "full_load_window", at_the_first_completion), self.assertRaises(RAISED) as e:
            V.window_note(data)
        self.assertIn("no window ends after a worker was already idle", str(e.exception))

    def test_other_window_counts(self):
        note = {"runs": 2, "mtp": True, "moved": 7}
        V.facts.cache_clear()
        self.addCleanup(V.facts.cache_clear)
        with mock.patch.object(V.VR, "load", lambda run: None), mock.patch.object(V, "window_note", lambda d: note), \
                self.assertRaises(SystemExit) as e:
            V.facts()
        self.assertIn("the window note's counts", str(e.exception))


class TheRefusals(unittest.TestCase):

    def refused(self, why: str, after: str, old: str, new: str):
        """The report with the first `old` after the line `after` replaced is refused with `why`."""
        rep = V.REPORT.read_text(encoding="utf-8")
        at = rep.index(old, rep.index(after))
        with tempfile.TemporaryDirectory(prefix="qwen4-v-results-") as tmp:
            doctored = Path(tmp) / V.REPORT.name
            doctored.write_text(rep[:at] + new + rep[at + len(old):], encoding="utf-8")
            V.facts.cache_clear()
            self.addCleanup(V.facts.cache_clear)
            with mock.patch.object(V, "REPORT", doctored), self.assertRaises(RAISED) as e:
                V.facts()
        self.assertIn(why, str(e.exception))

    def refused_records(self, why: str, change):
        real = V.SR.records

        def doctored(r: Path) -> list:
            recs = [dict(x) for x in real(r)]
            change(recs)
            return recs
        V.facts.cache_clear()
        self.addCleanup(V.facts.cache_clear)
        with mock.patch.object(V.SR, "records", doctored), self.assertRaises(RAISED) as e:
            V.facts()
        self.assertIn(why, str(e.exception))

    def test_no_verdicts(self):
        self.refused("no verdicts", "## Verdicts", "computed: no reason under", "computed: a reason under")

    def test_an_arm_run_left_uncounted(self):
        self.refused("a retry", "## Arm-runs", "none counted after both retry rounds: 0",
                     "none counted after both retry rounds: 1")

    def test_a_comparison_on_fewer_sub_blocks(self):
        self.refused("did not use all 8 sub-blocks", "### Family E", "| 8 |", "| 7 |")

    def test_a_family_short_of_a_row(self):
        row = ("| c4-off | depth 2 over depth 3 | 0.9770 | 0.9640 to 0.9901 | 8 | 7.0 | 0.9736 (0.9570 to 0.9905) over 6 "
               "| depth 2 is not shown more than 2 % slower than depth 3 |\n")
        self.refused("the families' rows", "### Family U", row, "")

    def test_a_family_naming_another_comparison(self):
        self.refused("the families' comparisons", "### Family E", "| c2 | depth 3 over no speculation |",
                     "| c2 | depth 4 over no speculation |")

    def test_a_ratio_beside_phases_s_and_r_left_out(self):
        row = ("| c2 | depth 1 over no speculation | 1.1617 | 1.1561 to 1.1674 | 1.1615 over 5 "
               "| 1.1581 (1.1585 over 4) | 1.1621 (1.1619 over 5) |\n")
        self.refused("the ratios beside Phases S and R", "### Each ratio beside", row, "")

    def test_an_arm_of_another_name(self):
        def change(recs):
            recs[0]["arm"] = "spec-other"
        self.refused_records("other arms", change)

    def test_every_response_at_four_in_flight_answered(self):
        def change(recs):
            for x in recs:
                if x["think"] is not False and x["concurrency"] == 4:
                    x["rows"] = [dict(r, content=r["content"] or "x") for r in x["rows"]]
        self.refused_records("the responses without an answer", change)

    def test_a_101st_prompt(self):
        def change(recs):
            recs[0]["rows"] = [dict(recs[0]["rows"][0], tag="other"), *recs[0]["rows"][1:]]
        self.refused_records("not 100 prompts", change)

    def test_another_context_with_four_in_flight(self):
        def change(recs):
            next(x for x in recs if x["concurrency"] == 4)["ctx"] = "32768"
        self.refused_records("ran with different contexts", change)

    def test_thinking_off_words_not_given(self):
        self.refused("thinking off at c2-off", "### Thinking off, two requests in flight",
                     "the choice has not been tested on others", "the choice has been tested")

    def test_another_rule_for_a_repeated_response(self):
        self.refused("the repeated responses' rules", "### Every repeated response", "| repeat |", "| other |")

    def test_the_peak_with_two_in_flight(self):
        self.refused("the peak was not with four in flight", "### Peak memory on the card",
                     "| baseline-u4897f07-mtp1207-c2 | 19781 |", "| baseline-u4897f07-mtp1207-c2 | 23000 |")

    def test_depth_3_not_at_the_cap_most_often(self):
        self.refused("depth 3 is not at the power cap most often", "### Clocks and power in decode windows",
                     "1581 of 2611", "151 of 2611")

    def test_a_ubatch_flag(self):
        def change(recs):
            recs[0]["argv"] = [*recs[0]["argv"], "-ub", "128"]
        self.refused_records("an arm set -ub", change)

    def test_another_build(self):
        def change(recs):
            recs[0]["argv"] = [a.replace("/4897f076/", "/a274a394/") for a in recs[0]["argv"]]
        self.refused_records("an arm ran another build or file", change)

    def test_a_request_not_counted(self):
        self.refused("not every request counted", "# Phase V", "14400 of 14400 requests counted",
                     "14399 of 14400 requests counted")

    def test_a_retried_arm_run(self):
        self.refused("a retry", "## Arm-runs", "- none", "- one")

    def test_a_crash_rule_failure(self):
        self.refused("the crash rule", "## The crash rule", "does not fail", "fails")

    def test_a_control_that_failed(self):
        self.refused("thinking off: holds", "## The control", "- thinking off: holds", "- thinking off: fails")

    def test_another_depth(self):
        self.refused("the rule does not give depth 2 at c4-off", "### Thinking off, four requests in flight",
                     "- the rule gives depth 2\n", "- the rule gives depth 3\n")

    def test_thinking_on_not_borne_out(self):
        self.refused("depth 2 at c4", "### Thinking on, four requests in flight",
                     "- the README's depth 2 is borne out here", "- the README's depth 2 is not borne out here")

    def test_depth_1_not_shown_slower(self):
        self.refused("the verdicts at c2", "### Family L", "| depth 1 is shown more than 2 % slower than depth 2 |",
                     "| not shown |")

    def test_depth_2_within_depth_3_at_four_in_flight_with_thinking_off(self):
        self.refused("family U", "| c4-off | depth 2 over depth 3 |",
                     "depth 2 is not shown more than 2 % slower than depth 3 |",
                     "depth 2 is shown not more than 2 % slower than depth 3 (described, not judged) |")

    def test_depth_3_not_higher_at_four_in_flight_with_thinking_off(self):
        self.refused("is not the higher one", "### Family E", "| c4-off | depth 3 over no speculation | 1.2145 |",
                     "| c4-off | depth 3 over no speculation | 1.1845 |")

    def test_a_prediction_that_failed(self):
        self.refused("a prediction failed or went unscored", "## Predictions", ": correct (", ": wrong (")

    def test_a_response_with_thinking_off_holding_reasoning(self):
        def change(recs):
            record = next(x for x in recs if x["think"] is False)
            rows = [dict(x) for x in record["rows"]]
            rows[0]["reasoning_content"] = "x"
            record["rows"] = rows
        self.refused_records("holds reasoning text or no answer", change)

    def test_a_response_without_an_answer_short_of_the_cap(self):
        def change(recs):
            record = next(x for x in recs if x["think"] is not False)
            rows = [dict(x) for x in record["rows"]]
            rows[0].update(content="", finish_reason="stop", predicted_n=40)
            record["rows"] = rows
        self.refused_records("stopped before the cap", change)

    def test_a_crash_in_the_records(self):
        def change(recs):
            recs[0]["crashed"] = True
        self.refused_records(f"a crash or an Xid line in {RUN.name}", change)

    def test_a_request_missing_from_the_records(self):
        def change(recs):
            recs[0]["rows"] = recs[0]["rows"][1:]
        self.refused_records("the requests in the records", change)

    def test_a_decision_read_by_the_texts_of_other_phases(self):
        text = DS.V_REPORT.read_text(encoding="utf-8")
        old = "- the rule gives depth 2\n"
        self.assertEqual(text.count(old), 4)
        with tempfile.TemporaryDirectory(prefix="qwen4-v-results-") as tmp:
            doctored = Path(tmp) / DS.V_REPORT.name
            doctored.write_text(text.replace(old, "- the rule gives depth 1\n", 1), encoding="utf-8")
            with mock.patch.object(DS, "V_REPORT", doctored), self.assertRaises(SystemExit) as e:
                DS.v_decisions()
        self.assertIn("does not give depth 2 at all four conditions", str(e.exception))


class TheRecordFileRefusals(unittest.TestCase):
    """A file the script reads, given to it doctored; the tree's file is not touched."""

    def refused(self, why: str, path: Path, change):
        real = Path.read_text
        self.assertNotEqual(change(real(path, encoding="utf-8")), real(path, encoding="utf-8"))

        def doctored(p, *args, **kwargs):
            text = real(p, *args, **kwargs)
            return change(text) if p == path else text
        V.facts.cache_clear()
        self.addCleanup(V.facts.cache_clear)
        with mock.patch.object(Path, "read_text", doctored), self.assertRaises(RAISED) as e:
            V.facts()
        self.assertIn(why, str(e.exception))

    def test_another_temperature(self):
        self.refused("the temperature or the cap", RUN / "sq1" / "manifest.json",
                     lambda t: t.replace('"temperature": 0.0', '"temperature": 1.0'))

    def test_another_power_limit(self):
        self.refused("the power limit", RUN / "env.txt",
                     lambda t: t.replace("power_limit_w=420.00", "power_limit_w=450.00"))

    def test_phase_s_on_another_driver(self):
        self.refused("Phase S ran another driver", ROOT / "results" / DS.S_RUN / "env.txt",
                     lambda t: t.replace("RTX 3090, 610.43.02,", "RTX 3090, 610.43.03,"))

    def test_the_same_kernel(self):
        self.refused("the kernel did not change", RUN / "env.txt",
                     lambda t: t.replace(" 6.12.122+deb13-amd64 #1", " 6.12.111+deb13-amd64 #1"))

    def test_another_reboot_in_the_host_changes(self):
        self.refused("does not give the reboot", ROOT / "HOST_CHANGES.log",
                     lambda t: t.replace("rebooted into kernel 6.12.122", "rebooted into kernel 6.12.121"))

    def test_a_limit_not_set_back(self):
        self.refused("does not give the limit lowered", ROOT / "HOST_CHANGES.log",
                     lambda t: t.replace("power limit set 420 W -> 450 W", "power limit set 420 W -> 420 W"))

    def test_the_host_name_replaced_in_another_file(self):
        self.refused("the host's name replaced", RUN / "argv_check.txt", lambda t: t + "<host>\n")

    def test_another_nvrm_line_in_the_pilot(self):
        self.refused("the load pilot's NVRM lines", ROOT / V.PILOT / "kernel.log",
                     lambda t: t.replace("NV_ERR_NO_MEMORY", "NV_ERR_GENERIC", 1))

    def test_another_nvrm_line_in_phase_ns_pilot(self):
        self.refused("did not log the same", ROOT / V.N_PILOT / "kernel.log",
                     lambda t: t.replace("NV_ERR_NO_MEMORY", "NV_ERR_GENERIC", 1))

    def test_an_nvrm_line_in_the_run(self):
        self.refused("an NVRM line in the run", RUN / "kernel.log", lambda t: t + "kernel: NVRM: x\n")

    def test_a_tool_call_in_the_window(self):
        self.refused("the activity reading's findings", RUN / "ACTIVITY.txt",
                     lambda t: t.replace("Tool calls in the window: 0.", "Tool calls in the window: 1."))

    def test_a_pilot_other_than_the_one_named(self):
        self.refused("the pilot", RUN / "env.txt",
                     lambda t: t.replace(f"/{V.PILOT} pilot commit", "/results/pilot/other pilot commit"))

    def test_registered_after_the_start(self):
        real = V.DS.order_record()
        rows = [dict(r, merged=[r["merged"][0], "2027-01-02T00:00:00Z"]) if r["phase"] == "V" else r
                for r in real["rows"]]
        V.facts.cache_clear()
        self.addCleanup(V.facts.cache_clear)
        with mock.patch.object(V.DS, "order_record", lambda: dict(real, rows=rows)), \
                self.assertRaises(SystemExit) as e:
            V.facts()
        self.assertIn("Phase V's row in the order record", str(e.exception))


if __name__ == "__main__":
    unittest.main()
