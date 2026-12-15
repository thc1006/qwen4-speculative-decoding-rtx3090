"""Phase K's planning script (analysis/k2_predictions.py) and the section it prints.

The script's output is committed as analysis/k2_predictions_output.md, and its
`--section` prints PREREGISTRATION.md's "## Phase K:" section whole: these tests
run it again and compare both byte for byte; check each of its guards over every
arm, block, limit, round and reading it covers; run the rules over every
candidate and direction; and hold the section to the rules the earlier sections
are held to (every decimal one the output prints, every identifier one a
committed file holds, the parts a driver reads once each). One rule is Phase
K's own: since the word "limit" runs through the section, no sentence in it
pairs a limit with a number of seconds, which keeps bench/run_d.sh's check of a
section's addenda from reading a power limit as a request limit.
"""
from __future__ import annotations

import contextlib
import csv
import datetime
import difflib
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import k2_predictions as K  # noqa: E402

OUTPUT = ROOT / "analysis" / "k2_predictions_output.md"
BUILD_RECORD = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
HEADING = re.compile(r"#{1,6}( |$)")
ADDENDUM_HEADING = re.compile(r"### (\d{4}-\d\d-\d\d)\b")
N1, N2, N3 = K.DEPTHS
# seeds the two unmerged drafts of Phases J and K used, which no file on this branch holds
DRAFT_SEEDS = {"20261218", "20261219"}


def prereg() -> str:
    # bytes decoded, not read_text: universal newlines would read a CRLF line as LF
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def section() -> str:
    """Phase K's section as it stands: from its heading to the blank line before the next `## `, or the end."""
    text = prereg()
    i = text.find("\n" + K.HEADING + "\n")
    assert i >= 0, "PREREGISTRATION.md has no Phase K section with the script's heading"
    rest = text[i + 1:]
    j = rest.find("\n## ", 1)
    return rest if j < 0 else rest[:j]


RESULTS = "### Phase K results, "


def registration() -> str:
    """Phase K's section up to its results, its addenda included; the whole section when there are none.
    The results' figures are the run's, held by tests/test_k_results.py."""
    s = section()
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def dated(line: str) -> bool:
    m = ADDENDUM_HEADING.match(line)
    if not m:
        return False
    try:
        datetime.date.fromisoformat(m.group(1))
    except ValueError:
        return False
    return True


def joined(text: str) -> str:
    return " ".join(text.split())


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"\.(?=\s|$)", joined(text)) if s.strip()]


def stops(test: unittest.TestCase, fn, why: str | None = None) -> None:
    """fn must stop with SystemExit; a crash elsewhere reads as this check failing, not as an error."""
    caught = None
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            fn()
        except BaseException as e:
            caught = e
    test.assertIsInstance(caught, SystemExit, repr(caught))
    if why:
        test.assertIn(why, str(caught))


def runs(fn):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "k2_predictions.py")], cwd=ROOT,
                           capture_output=True, text=True, timeout=300, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, OUTPUT.read_text(encoding="utf-8"))

    def test_it_refuses_results_git_does_not_track(self):
        # each input it reads, in turn
        for rel, fn in ((K.RUN_M, K.load_m1), (K.RUN_L1, K.l1_power), (K.PROBE, K.probe_windows),
                        (K.PROBE_IDLE, K.probe_idle)):
            with self.subTest(input=rel), mock.patch.object(
                    K, "untracked_or_modified", lambda r, rel=rel: [f"{r}/extra"] if r == rel else []):
                stops(self, fn, "tracked results only")

    def test_a_loader_problem_in_phase_ms_run_stops_it(self):
        real = K.MR.load
        with mock.patch.object(K.MR, "load", lambda d: dict(real(d), problems=["a problem"])):
            stops(self, K.load_m1, "its loader reports problems")


class PhaseMsRun(unittest.TestCase):
    def doctor(self, edit):
        real = K.MR.table

        def doctored(attempts, *a, **k):
            tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
            edit(tab)
            return tab
        return mock.patch.object(K.MR, "table", doctored)

    def test_a_missing_request_stops_it(self):
        rows, _, order, _, _ = K.load_m1()
        for arm in K.ARMS:
            for b in (0, 5, 9):
                for t in (order[0], order[50], order[-1]):
                    with self.subTest(arm=arm, block=b, tag=t), self.doctor(lambda tab, k=(arm, b, t): tab.pop(k)):
                        stops(self, K.load_m1, "counted")

    def test_a_block_missing_from_every_arm_stops_it(self):
        for b in (0, 5, 9):
            def drop(tab, b=b):
                for k in [k for k in tab if k[1] == b]:
                    tab.pop(k)
            with self.subTest(block=b), self.doctor(drop):
                stops(self, K.load_m1, "counted")

    def test_a_prompt_left_out_stops_it(self):
        with mock.patch.object(K.MR, "left_out", lambda tab: {"x"}):
            stops(self, K.load_m1, "prompts left out")

    def test_an_empty_trace_stops_it(self):
        rows, tab, order, blocks, data = K.load_m1()
        with mock.patch.object(K.D, "telemetry", lambda d: []):
            stops(self, lambda: K.trace(K.RUN_M, tab, data, K.ARMS), "no samples")


class PhaseL1(unittest.TestCase):
    def cells(self):
        return [(lim, rd) for lim in K.L1_LIMITS for rd in (1, 2)]

    def test_an_l1_invocation_that_failed_or_is_missing_stops_it(self):
        real = csv.DictReader
        for lim, rd in self.cells():
            for change in ("failed", "missing"):
                def reader(f, *a, lim=lim, rd=rd, change=change, **k):
                    for r in real(f, *a, **k):
                        hit = r.get("block") == "power" and r["name"] == f"{lim}W" and r["round"] == str(rd)
                        if hit and change == "missing":
                            continue
                        yield dict(r, rc="1") if hit else r
                with self.subTest(limit=lim, round=rd, change=change), mock.patch.object(K.csv, "DictReader", reader):
                    stops(self, K.l1_power, "the power block needs")

    def test_an_l1_invocation_without_its_tg128_record_stops_it(self):
        with open(ROOT / K.RUN_L1 / "index.tsv", encoding="utf-8") as f:
            names = {(int(r["name"].rstrip("W")), int(r["round"])):
                     f"{int(r['seq']):03d}_{r['block']}_r{r['round']}_{r['name']}.jsonl"
                     for r in csv.DictReader(f, delimiter="\t") if r["block"] == "power"}
        real = K.Path.read_text
        for lim, rd in self.cells():
            for change in ("dropped", "doubled"):
                def read_text(path, *a, name=names[(lim, rd)], change=change, **k):
                    text = real(path, *a, **k)
                    if path.name != name:
                        return text
                    lines = text.splitlines(keepends=True)
                    tg = [x for x in lines if '"n_gen": 128' in x]
                    return "".join(x for x in lines if x not in tg) if change == "dropped" else text + "".join(tg)
                with self.subTest(limit=lim, round=rd, change=change), \
                        mock.patch.object(K.Path, "read_text", read_text):
                    stops(self, K.l1_power, "the power block needs")

    def test_an_l1_window_with_too_few_samples_stops_it(self):
        inv = K.l1_invocations()
        real = K.D.telemetry
        for lim, rd in self.cells():
            _, t0, t1 = inv[(lim, rd)]

            def thin(run_dir, t0=t0, t1=t1):
                ss = real(run_dir)
                inside = [s for s in ss if t0 <= s["t"] <= t1]
                return sorted([s for s in ss if not t0 <= s["t"] <= t1] + inside[:2], key=lambda s: s["t"])
            with self.subTest(limit=lim, round=rd), mock.patch.object(K.D, "telemetry", thin):
                stops(self, K.l1_power, "the power block needs")

    def test_a_rate_that_did_not_fall_at_220_w_stops_it(self):
        for rd in (1, 2):
            l1 = dict(K.l1_power())
            l1[(220, rd)] = (l1[(K.REF, rd)][0] * 1.01,) + l1[(220, rd)][1:]
            with self.subTest(round=rd):
                stops(self, lambda: K.l1_model(l1), "did not fall")

    def test_a_cap_above_an_arms_power_leaves_it_whole(self):
        self.assertEqual(K.share(420, 350.0, 0.99), 1.0)
        self.assertAlmostEqual(K.share(220, 350.0, 0.99), 0.99 * 220 / 350)


class TheProbes(unittest.TestCase):
    def test_an_incomplete_probe_or_one_with_a_marker_stops_it(self):
        real = K.Path.exists
        for name in ("PROBE_COMPLETE", "POWER_NOT_RESTORED", "OFFSETS_NOT_RESTORED", "WATCHDOG_RESTORED"):
            def exists(path, name=name):
                if path.name == name and path.parent.name == Path(K.PROBE).name:
                    return name != "PROBE_COMPLETE"
                return real(path)
            with self.subTest(file=name), mock.patch.object(K.Path, "exists", exists):
                stops(self, K.probe_windows, "the probe did not complete" if name == "PROBE_COMPLETE" else name)

    def test_a_window_set_aside_or_a_limit_missing_stops_it(self):
        real = csv.DictReader
        for change in ("set aside", "a limit missing"):
            def reader(f, *a, change=change, **k):
                for i, r in enumerate(real(f, *a, **k)):
                    if change == "set aside" and i == 30:
                        r = dict(r, steady="False")
                    if change == "a limit missing" and r["limit"] == "280":
                        continue
                    yield r
            with self.subTest(change=change), mock.patch.object(K.csv, "DictReader", reader):
                stops(self, K.probe_windows, "every window kept")

    def test_the_tolerance_is_twice_the_largest_distance_rounded_up(self):
        ws = K.probe_windows()
        far, tol = K.tolerance(ws)
        want = max(abs(math.log(w["c_f"] / 100)) for w in ws if w["field"] and w["nominal"] >= 60)
        self.assertAlmostEqual(far, want)
        self.assertEqual(tol, 0.004)
        # the 1 s and 10 s windows do not count, the no-field windows have no figure
        fake = [{"field": True, "nominal": 1, "c_f": 90.0}, {"field": True, "nominal": 60, "c_f": 100.1},
                {"field": False, "nominal": 60, "c_f": None}, {"field": True, "nominal": 300, "c_f": 99.95}]
        self.assertAlmostEqual(K.tolerance(fake)[0], math.log(1.001))
        self.assertEqual(K.tolerance(fake)[1], 0.002)
        # rounded up, never down, and a distance on a step stays there
        self.assertEqual(K.tolerance([{"field": True, "nominal": 60, "c_f": 100 * math.exp(0.0015)}])[1], 0.003)
        self.assertEqual(K.tolerance([{"field": True, "nominal": 60, "c_f": 100 * math.exp(0.00151)}])[1], 0.004)

    def test_the_probes_records_of_the_limit_are_read(self):
        settle, lag = K.probe_settle()
        self.assertEqual([w for w, _ in settle], [280, 220, 420])
        self.assertTrue(any(round(b) != w for w, _, b in lag))
        with mock.patch.object(K, "read", lambda rel: "nothing"):
            stops(self, K.probe_settle, "does not show")

    def test_field_186_changes_every_half_second_and_the_ratios_recompute(self):
        f = K.probe_field186()
        self.assertEqual((f["reads"], f["same"], f["changes"], f["near"]), (32797, 26236, 6560, 6538))
        self.assertLess(f["lag_ms"][1], 0)
        self.assertGreater(f["lag_ms"][0], -2)
        self.assertEqual(f["last"][0], "220")
        self.assertAlmostEqual(f["rest_far"], 0.02616, places=4)
        # the windows' ratios recomputed from samples.csv are the report's; a change in them stops it
        real = K.window_ratios

        def off(*a, **k):
            return [None if x is None else x * 1.0001 for x in real(*a, **k)]
        with mock.patch.object(K, "window_ratios", off):
            stops(self, K.probe_field186, "do not recompute")

    def test_the_settling_rule_on_the_probe_and_on_a_made_trace(self):
        got = K.probe_settling()
        self.assertEqual([(a, b) for a, b, *_ in got], [(420, 280), (280, 220)])
        self.assertEqual([round(x[2]) for x in got], [205, 196])
        self.assertEqual([round(x[2]) for x in K.probe_settling(60)], [72, 103])
        # a card cooling 1 C every 30 s for 240 s, then flat: settled at the first second at least 120 s after
        # the change whose temperature is within 1 C of the one 120 s before
        rows = [{"t": str(i), "target_w": "420" if i < 10 else "280",
                 "temp_c": str(80 - min(max(i - 10, 0), 240) // 30), "sm_mhz": "1800"} for i in range(0, 700)]
        t = K.probe_settling(120, rows)[0][2]
        self.assertEqual(t, 330.0)       # 72 C from 250 s on, 73 C at 220 s: within 1 C at 340 s, 330 s after
        # a dip and its recovery: the two ends of a span across it agree, the spread over it does not
        dip = [dict(r, temp_c="74" if 15 <= int(r["t"]) <= 45 else "80") for r in rows]
        self.assertEqual(K.probe_settling(120, dip)[0][2], 156.0)
        flat = [dict(r, temp_c=str(80 - max(int(r["t"]) - 10, 0))) for r in rows]
        stops(self, lambda: K.probe_settling(120, flat), "never settled")

    def test_phase_ms_heat_and_texts(self):
        pl = runs(K.Plan)
        th = K.m_thermal(pl)
        self.assertEqual(sum(t[1] for t in th.values()), 50)
        self.assertEqual(sum(t[0] for t in th.values()), 9391)
        self.assertEqual(max(t[4] for t in th.values()), 84.0)
        self.assertEqual({a: n for a, n in K.m_text_same(pl).items()}, {a: (800, 800) for a in K.ARMS})
        gap, lo, mid, hi, n = K.m_server_change(pl)
        self.assertAlmostEqual(gap, 17.5, delta=0.1)
        self.assertEqual((lo, mid, hi, n), (11, 13, 14, 99))
        # the last block's arm-runs moved 100 s later: the gap before them is no longer two adjacent arm-runs
        real = K.GM.windows
        last = max(b for _, b, _ in pl.tab)

        def later(tab, records):
            w = real(tab, records)
            return {k: (((dw[0] + 100, dw[1] + 100), (pre[0] + 100, pre[1] + 100)) if k[1] == last else (dw, pre))
                    for k, (dw, pre) in w.items()}
        with mock.patch.object(K.GM, "windows", later):
            self.assertEqual(K.m_server_change(pl)[4], 98)

    def test_an_idle_probe_short_of_its_summary_stops_it(self):
        text = (ROOT / K.PROBE_IDLE).read_text(encoding="utf-8")
        rows = [x for x in text.splitlines() if x.startswith("| the two ends only |")]
        with mock.patch.object(K, "read", lambda rel: text.replace(rows[-1] + "\n", "")):
            stops(self, K.probe_idle, "five rows")
        self.assertEqual(K.probe_idle(), (1.96, 60.6))


class TheSchedule(unittest.TestCase):
    def test_the_schedule_is_balanced_and_its_check_sees_each_imbalance(self):
        sched = K.schedule()
        K.check_schedule(sched)
        self.assertEqual(len(sched), K.PASSES * len(K.LIMITS))
        for lim in K.LIMITS:
            blocks = [i for i, (_, _, li, _) in enumerate(sched) if li == lim]
            with self.subTest(limit=lim, change="a row repeated in place of another"):
                bad = [list(x) for x in sched]
                bad[blocks[0]][3] = list(bad[blocks[1]][3])
                stops(self, lambda: K.check_schedule(bad), "positions")
            with self.subTest(limit=lim, change="two arms swapped in one row, positions kept elsewhere"):
                bad = [list(x) for x in sched]
                o = list(bad[blocks[0]][3])
                o[0], o[1] = o[1], o[0]
                bad[blocks[0]][3] = o
                stops(self, lambda: K.check_schedule(bad), "is not balanced")
            with self.subTest(limit=lim, change="a block moved off the middle"):
                other = next(li for li in K.LIMITS if li != lim)
                j = next(i for i, (_, _, li, _) in enumerate(sched) if li == other and i > blocks[0])
                bad = [list(x) for x in sched]
                bad[blocks[0]][2], bad[j][2] = other, lim
                stops(self, lambda: K.check_schedule(bad), "mean block")
        with self.subTest(change="420 W not at both ends"):
            bad = [list(x) for x in sched]
            bad = bad[1:] + bad[:1]
            bad = [[i + 1] + x[1:] for i, x in enumerate(bad)]
            stops(self, lambda: K.check_schedule(bad), "first and last")

    def test_the_adjacency_check_sees_a_square_that_only_balances_positions(self):
        # a cyclic Latin square: every arm in every position once, but each arm always follows the same one
        cyc = [[K.ARMS[(i + j) % 4] for j in range(4)] for i in range(4)]
        sched = [(b, p, lim, o) for b, p, lim, o in K.schedule()]
        bad = []
        seen = {}
        for b, p, lim, o in sched:
            k = seen.get(lim, 0)
            seen[lim] = k + 1
            bad.append((b, p, lim, cyc[k] if lim == 350 else o))
        stops(self, lambda: K.check_schedule(bad), "adjacencies")

    def test_passes_other_than_whole_squares_are_refused(self):
        for passes in (1, 2, 3, 5, 6, 7):
            with self.subTest(passes=passes):
                stops(self, lambda: K.schedule(passes), "whole Williams squares")
        K.check_schedule(K.schedule(8))

    def test_the_first_draw_puts_the_same_arms_first_after_every_step_down_and_is_refused(self):
        first = K.ordered(K.draw_rows(K.random.Random(K.SEED)), K.PASSES)
        stops(self, lambda: K.check_schedule(first), "after a step down the same pair of arms runs first")
        try:
            sched, draws = K.draw_schedule()
        except SystemExit as e:
            self.fail(f"no draw meets the rule: {e}")
        self.assertGreater(draws, 1)
        self.assertIn(f"Draw {draws} was the first that met the wider rule", joined(section()))
        # the history in two steps, each commit named
        for part in ("(commit 6e65710)", "(commit 0852877), and draw 6 was the first to meet it",
                     "each arm exactly twice (commit 2838132)"):
            with self.subTest(history=part):
                self.assertIn(part, joined(section()))
        f = K.firsts_after_changes(sched)
        self.assertEqual(sorted(f), [220, 250, 280, 350])
        for lim, v in f.items():
            with self.subTest(limit=lim):
                self.assertEqual((len(v["down"]), len(v["up"])), (2, 0 if lim == K.LIMITS[-1] else 2))
                if v["up"]:
                    self.assertEqual(set(v["down"]) | set(v["up"]), set(K.ARMS))
        self.assertEqual(sorted(a for v in f.values() for a in v["down"]), sorted(K.ARMS * 2))
        self.assertEqual(K.changes(sched), 16)

    def test_the_settled_server_runs_each_blocks_first_arm(self):
        f = K.settled_firsts(K.schedule())
        self.assertEqual({lim: sorted(v) for lim, v in f.items() if lim in (420, 220)},
                         {420: sorted([K.BASE, N3]), 220: sorted([K.BASE, N2])})
        for lim in (350, 280, 250):
            with self.subTest(limit=lim):
                self.assertEqual(sorted(f[lim]), sorted(K.ARMS))
        self.assertEqual(sum(len(v) for v in f.values()), K.changes(K.schedule()))
        sec = joined(section())
        self.assertIn("(no speculation and depth 3 at 420 W, no speculation and depth 2 at 220 W)", sec)

    def test_the_rule_counts_how_often_each_arm_is_first_after_a_step_down(self):
        # draws whose pairs all differ but leave an arm first after no step down, or after three
        rng = K.random.Random(1)
        found = None
        for _ in range(5000):
            s_ = K.ordered(K.draw_rows(rng), K.PASSES)
            bad = K.direction_problems(s_)
            if bad and not any("same pair" in b for b in bad):
                found = s_
                break
        self.assertIsNotNone(found)
        stops(self, lambda: K.check_schedule(found), "runs first after a step down")

    def test_the_seed_draws_the_rows(self):
        self.assertNotEqual([o for *_, o in K.schedule(seed=K.SEED)], [o for *_, o in K.schedule(seed=K.SEED + 1)])

    def test_a_design_over_the_budget_stops_it(self):
        with mock.patch.object(K, "BUDGET_H", 1.0):
            stops(self, K.figures, "over 1 h")


class TheRules(unittest.TestCase):
    def bound(self, est, se=0.001, q=2.0, lower_better=False):
        sign = -1 if lower_better else 1
        return {(a, c): est[a] - est[c] + sign * q * se for a in est for c in est if a != c}

    def test_phase_a_on_the_rate_over_every_reference(self):
        for ref in K.DEPTHS:
            for gap, want_ref in ((0.005, False), (0.05, True)):
                est = {a: (0.1 if a == ref else 0.1 - gap) for a in K.DEPTHS}
                got = K.phase_a(est, self.bound(est), False)
                want = ref if want_ref else K.DEPTHS[0]
                with self.subTest(reference=ref, gap=gap):
                    self.assertEqual(got, want)

    def test_phase_a_on_the_energy_over_every_reference(self):
        for ref in K.DEPTHS:
            for gap, want_ref in ((0.005, False), (0.05, True)):
                est = {a: (-0.2 if a == ref else -0.2 + gap) for a in K.DEPTHS}
                got = K.phase_a(est, self.bound(est, lower_better=True), True)
                with self.subTest(reference=ref, gap=gap):
                    self.assertEqual(got, ref if want_ref else K.DEPTHS[0])

    def test_phase_a_keeps_a_depth_whose_bound_is_on_the_threshold_near(self):
        # the rate: an upper bound exactly 0.98 is not below it; the energy: a lower bound exactly 1 / 0.98
        # is not above it
        est = {N1: math.log(0.97), N2: 0.0, N3: math.log(0.9)}
        b = {(N1, N2): math.log(0.98), (N3, N2): math.log(0.95)}
        self.assertEqual(K.phase_a(est, b, False), N1)
        b[(N1, N2)] = math.log(0.9799)
        self.assertEqual(K.phase_a(est, b, False), N2)
        est = {N1: -math.log(0.97), N2: 0.0, N3: 0.2}
        b = {(N1, N2): -math.log(0.98), (N3, N2): 0.1}
        self.assertEqual(K.phase_a(est, b, True), N1)
        b[(N1, N2)] = -math.log(0.9799)
        self.assertEqual(K.phase_a(est, b, True), N2)

    def test_the_bend_in_the_rate(self):
        self.assertIsNone(K.highest_shown({lim: False for lim in K.CAPPED}))
        for lim in K.CAPPED:
            with self.subTest(limit=lim):
                self.assertEqual(K.highest_shown({x: x <= lim for x in K.CAPPED}), lim)
                self.assertEqual(K.highest_shown({x: x == lim for x in K.CAPPED}), lim)

    def test_the_bend_in_the_energy_over_every_reference(self):
        for ref in K.LIMITS:
            est = {lim: (-0.3 if lim == ref else -0.3 + 0.1) for lim in K.LIMITS}
            far = {(a, c): est[a] - est[c] - 0.001 for a in est for c in est if a != c}
            with self.subTest(reference=ref, others="far"):
                self.assertEqual(K.least_energy_limit(est, far), ref)
            near = {(a, c): est[a] - est[c] - 0.2 for a in est for c in est if a != c}
            with self.subTest(reference=ref, others="near"):
                self.assertEqual(K.least_energy_limit(est, near), K.REF)

    def test_the_rule_simulation_chooses_depth_2_where_the_model_puts_it(self):
        pl = runs(K.Plan)
        import random
        got = K.simulate_rule(pl, K.REF, pl.beta_pool, "rate", random.Random(1))
        self.assertAlmostEqual(sum(got.values()), 1.0)
        self.assertGreater(got[N2], 0.9)


class TheArithmetic(unittest.TestCase):
    def test_the_integral_is_the_trapezoid(self):
        ss = [{"w": 100.0}, {"w": 200.0}, {"w": 200.0}]
        ts = [0.0, 1.0, 2.0]
        self.assertAlmostEqual(K.integral(ss, ts, 0.0, 2.0), 150 + 200)
        self.assertAlmostEqual(K.integral(ss, ts, 0.5, 1.5), 0.5 * 175 + 0.5 * 200)
        self.assertAlmostEqual(K.integral(ss, ts, -1.0, 0.0), 100)

    def test_the_known_negatives_odds_take_both_tails(self):
        # a block term large enough that both tails carry weight, and the band uneven in logs
        c = {"sb": 5e-5, "se": 1e-5}
        hw, p = K.kn_hold(c, 100)
        sd = math.sqrt(2 * c["sb"] + 2 * c["se"] / 100)
        hi, lo = math.log(1.01) - hw, math.log(0.99) + hw
        self.assertAlmostEqual(p, K.phi(hi / sd) - K.phi(lo / sd))
        self.assertLess(p, 0.9)
        self.assertNotAlmostEqual(p, 2 * K.phi(hi / sd) - 1, places=4)

    def test_the_chi_square_and_the_t_probability(self):
        self.assertAlmostEqual(K.chi2_cdf(1, 1), 0.682689, places=5)
        self.assertAlmostEqual(K.chi2_cdf(3, 3), 0.608375, places=5)
        self.assertAlmostEqual(K.chi2_quantile(0.5, 3), 2.365974, places=4)
        # with df the estimated error varies; by simulation the shown share of a 3-df interval
        import random
        rng = random.Random(7)
        m, se, q, df = math.log(1.029), 0.0016, 10.87, 3
        hits = 0
        for _ in range(40000):
            est = rng.gauss(m, se)
            s_hat = se * math.sqrt(sum(rng.gauss(0, 1) ** 2 for _ in range(df)) / df)
            hits += est - q * s_hat > 0
        self.assertAlmostEqual(K.p_shown(m, se, q, df), hits / 40000, delta=0.01)
        self.assertLess(K.p_shown(m, se, q, df), K.p_shown(m, se, q))

    def test_every_simulation_draws_each_bound_with_an_estimated_error(self):
        # each bound's standard error is a fresh draw, se times sqrt(chi2(df) / df), in all three simulations
        pl = runs(K.Plan)
        import random
        rng = random.Random(4)
        x = [K.estimated(rng, 1.0, 3) ** 2 for _ in range(40000)]
        self.assertAlmostEqual(sum(x) / len(x), 1.0, delta=0.03)
        self.assertAlmostEqual(sum((v - 1) ** 2 for v in x) / len(x), 2 / 3, delta=0.08)
        real = K.estimated
        for fn, args, per_draw in ((K.simulate_rule, (pl, K.REF, pl.beta_pool, "energy"), 3),
                                   (K.simulate_turn, (pl, K.BASE, pl.beta_pool), len(K.CAPPED)),
                                   (K.simulate_least, (pl, K.BASE, pl.beta_pool), 10)):
            calls = []

            def counted(rng, se, df):
                calls.append(df)
                return real(rng, se, df)
            with self.subTest(simulation=fn.__name__), mock.patch.object(K, "estimated", counted), \
                    mock.patch.object(K, "SIM_N", 50):
                fn(*args, random.Random(1))
                self.assertEqual(len(calls), 50 * per_draw)
        # with the error drawn, the lowest limit is the least-energy one for no speculation less often
        self.assertLess(K.simulate_least(pl, K.BASE, pl.b_hi, random.Random(5)), 0.9)

    def test_the_turn_in_the_rate_by_simulation(self):
        pl = runs(K.Plan)
        import random
        t = K.simulate_turn(pl, K.NEW[3], pl.beta_pool, random.Random(3))
        self.assertAlmostEqual(sum(t.values()), 1.0)
        self.assertGreater(t.get(350, 0), 0.99)
        # 350 W is the highest capped limit: its share is the chance that it alone is shown lower, which the
        # t probability gives directly when the estimate has the planning error, its 420 W half shared, and
        # each draw's standard error is drawn as estimated
        for b_ in pl.betas:
            t = K.simulate_turn(pl, K.BASE, b_, random.Random(3))
            se, df = pl.across_rate(K.BASE, b_)
            q = K.A.t_quantile(1 - (1 - K.Q3_LEVEL) / 2, df)
            want = K.p_shown(math.log(pl.rate_f(K.BASE, 350, b_)), se, q, df)
            with self.subTest(beta=b_):
                self.assertAlmostEqual(t.get(350, 0.0), want, delta=0.015)

    def test_the_energy_model_scales_the_decode_share_alone(self):
        pl = runs(K.Plan)
        for a in K.ARMS:
            for lim in K.CAPPED:
                x = pl.x(a, lim)
                with self.subTest(arm=a, limit=lim):
                    self.assertAlmostEqual(pl.energy_f(a, lim, 0.5), pl.s_dec[a] * x ** 0.5 + 1 - pl.s_dec[a])
                    self.assertAlmostEqual(pl.rate_f(a, lim, 0.5), x ** 0.5)


class TheSection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "k2_predictions.py"), "--section"], cwd=ROOT,
                           capture_output=True, timeout=300, env=ENV)
        cls.rc, cls.err, cls.sec = p.returncode, p.stderr.decode("utf-8", "replace"), p.stdout.decode("utf-8")

    def setUp(self):
        self.assertEqual(self.rc, 0, self.err)

    def test_the_section_is_the_scripts(self):
        # heading to the end of the script's text; after it, dated `### ` addenda alone
        mine = registration()[:len(self.sec)]
        rest = registration()[len(self.sec):]
        if rest:
            self.assertTrue(rest.startswith("\n### "), rest[:60])
            heads = [x for x in rest.splitlines() if HEADING.match(x)]
            self.assertTrue(heads and dated(heads[0]), heads[:1])
            self.assertEqual([x for x in heads if not dated(x)], [])
        if mine != self.sec:
            diff = "\n".join(difflib.unified_diff(self.sec.splitlines(), mine.splitlines(), "the script's",
                                                  "PREREGISTRATION.md", lineterm="", n=1))
            self.fail("Phase K's section is not the script's:\n" + diff)

    def test_the_section_follows_phase_j_and_stands_apart(self):
        text = prereg()
        i = text.index("\n" + K.HEADING + "\n")
        self.assertEqual(text[i - 1:i + 1], "\n\n")
        self.assertNotEqual(text[i - 2:i - 1], "\n")
        self.assertEqual(text.count("\n## Phase K:"), 1)
        before = text[:i]
        self.assertEqual(before.rfind("\n## "), before.rfind("\n## Phase J:"))
        after = text[i + 1 + len(section()):]
        # the results are the section's last part, once, and nothing follows the section
        res = section()[len(registration()):]
        self.assertEqual(section().count("\n" + RESULTS), 1 if res else 0)
        # nothing after it: the next phase widens this to its own heading, as this phase did Phase J's
        self.assertEqual(after, "", after[:40])

    def test_every_decimal_in_the_section_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        # up to the results, whose decimals are the run's (tests/test_k_results.py)
        self.assertEqual(sorted(set(DECIMAL.findall(registration())) - out), [])

    def test_the_predictions_are_the_outputs_word_for_word(self):
        out = OUTPUT.read_text(encoding="utf-8")
        listed = re.search(r"^## Predictions, as registered\n\n(1\. .*?)\n\n", out, re.M | re.S)
        mine = re.search(r"^(1\. The known negative holds.*?)\n\nPredictions 4 to 7", section(), re.M | re.S)
        self.assertIsNotNone(listed)
        self.assertIsNotNone(mine)
        self.assertEqual(joined(mine.group(1)), joined(listed.group(1)))
        self.assertEqual(len(re.findall(r"^\d\. ", mine.group(1), re.M)), 7)

    def test_the_parts_a_driver_reads_stand_once(self):
        sec = joined(section())
        sha = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`", sec), [sha])
        rec = hashlib.sha256(BUILD_RECORD.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"PROVENANCE\.txt` \(sha256 ([0-9a-f]{64})\)", sec), [rec])
        self.assertEqual(re.findall(r"A request unanswered within (\d+) s while its server lives is a hang", sec),
                         [str(K.HANG_S)])
        self.assertNotIn("BENCH_REQUEST_LIMITS", sec)

    def test_the_new_file_is_stated_once_and_the_old_one_not_at_all(self):
        sec = joined(section())
        r = json.loads((ROOT / "docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json").read_text(encoding="utf-8"))
        first, second = Path(r["path"]).name, Path(r["shard2_link"]["old"]).name
        want = [(f"models/UD-IQ4_XS-mtp1207/{first}", r["new_oid"], r["listing"][r["new_rev"]][r["path"]]["size"]),
                (f"models/UD-IQ4_XS-mtp1207/{second}", r["listing"][r["old_rev"]][r["shard2_link"]["old"]]["oid"],
                 r["shard2_link"]["size"])]
        got = re.findall(r"`(models/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.gguf)`, sha256 `([0-9a-f]{64})`, ([0-9,]+) bytes", sec)
        self.assertEqual([(p, h, int(n.replace(",", ""))) for p, h, n in got], want)
        # bench/run_d.sh's pattern for the new file: once; the old file's directory and sha256 nowhere
        self.assertEqual(len(re.findall(r"`models/UD-IQ4_XS-mtp1207/[A-Za-z0-9_.-]+-00001-of-00002\.gguf`, sha256 "
                                        r"`[0-9a-f]{64}`, [0-9,]+ bytes", sec)), 1)
        self.assertNotIn("models/UD-IQ4_XS/", sec)
        self.assertNotIn(r["old_oid"], sec)

    def test_every_identifier_in_phase_k_is_in_a_committed_file(self):
        held = "".join((ROOT / rel).read_text(encoding="utf-8") for rel in (
            "docs/builds/a274a3948-pr33778.PROVENANCE.txt", "docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json",
            "PROVENANCE.txt"))
        hashed = {hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in (
            "docs/builds/a274a3948-pr33778.PROVENANCE.txt", "bench/prompts/h_prompts.jsonl")}
        ids = set(re.findall(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", section()))
        self.assertGreaterEqual(len(ids), 6)
        self.assertEqual(sorted(i for i in ids if i not in held and i not in hashed), [])
        # the probe's commit, short, is the one its report names
        rep = (ROOT / K.PROBE / "report.md").read_text(encoding="utf-8")
        full = re.search(r"^- script at commit ([0-9a-f]{40})$", rep, re.M).group(1)
        self.assertEqual(re.findall(r"--loaded`, commit ([0-9a-f]{7})\)", joined(section())), [full[:7]])

    def test_no_sentence_pairs_a_limit_with_seconds(self):
        pairs = [s.strip() for s in sentences(section())
                 if re.search(r"limit", s, re.I) and re.search(r"[0-9]+ s(econds?)?\b", s)]
        self.assertEqual(pairs, [])

    def test_no_addendum_gives_a_request_limit_or_a_hang(self):
        # the results too: bench/run_d.sh reads every `### ` part of the section, and refuses the run
        adds = joined("".join(re.findall(r"^### .*?(?=^### |\Z)", section(), re.M | re.S)))
        for s in sentences(adds):
            if re.search(r"[0-9]+ s(econds?)?\b", s):
                with self.subTest(sentence=s[:60]):
                    self.assertIsNone(re.search(r"request|hang|unanswered|time out|timed out|timeout|give up|wait",
                                                s, re.I))

    def test_the_section_fits_78_columns(self):
        # the results' tables are held by tests/test_k_results.py
        self.assertEqual([x for x in registration().splitlines()[1:] if len(x) > 78], [])

    def test_the_arms_limits_levels_and_tolerance_are_the_scripts(self):
        sec = joined(section())
        for arm in K.ARMS:
            with self.subTest(arm=arm):
                self.assertIn(f"`{arm}`", sec)
        self.assertIn("board power limits of 420, 350, 280, 250 and 220 W", sec)
        self.assertEqual(K.LIMITS, (420, 350, 280, 250, 220))
        self.assertIn(f"{len(K.schedule())} blocks in four passes", sec)
        self.assertIn(f"each of the six pairs at each limit, {100 * K.Q1_LEVEL:.2f} %", sec)
        self.assertIn(f"one-sided {100 * K.Q2_ONE_SIDED:.1f} % bound", sec)
        self.assertIn(f"over itself at 420 W, {100 * K.Q3_LEVEL:.2f} %", sec)
        tol = K.tolerance(K.probe_windows())[1]
        self.assertEqual(re.findall(r"\|log\(counter / integral\)\| is at most ([0-9.]+) %", sec),
                         [f"{100 * tol:.1f}"])
        self.assertIn("`max_tokens` 512", sec)
        self.assertIn("220 W is the lowest L1 ran, and nothing below it is run", sec)
        # every level, band and count the section states, from the constants
        self.assertIn(f"a {100 * K.KN_LEVEL:.0f} % t interval over prompts, which must lie within "
                      f"{1 - K.EQUIV:.2f} to {1 + K.EQUIV:.2f} for every arm", sec)
        self.assertIn(f"The known negative's {100 * K.KN_LEVEL:.0f} % half-widths", sec)
        self.assertIn(f"each family over its {len(K.PAIRS) * len(K.LIMITS)} comparisons", sec)
        self.assertIn(f"each over its {len(K.ARMS) * len(K.CAPPED)} comparisons", sec)
        self.assertIn(f"one-sided {100 * K.Q3_ONE_SIDED:.2f} % lower bound (Phase A's 95 %, Bonferroni over the four "
                      "others)", sec)
        self.assertIn(f"shown more than {100 * (1 - K.NEAR):.0f} % worse", sec)
        self.assertIn(f"until the 1 s temperatures over the last {K.SETTLE_SPAN_S} s lie within {K.SETTLE_C} C of each "
                      f"other, highest less lowest, those {K.SETTLE_SPAN_S} s all after the settling's first request; the "
                      f"settling stops at that point or {K.SETTLE_CAP_S} s after its first request", sec)
        self.assertIn(f"lay within {K.F186_PERIOD_TOL_S} s of {K.F186_PERIOD_S} s: on this card and driver it changes "
                      f"every {K.F186_PERIOD_S} s", sec)
        self.assertIn(f"moving field 186 by {K.F186_SHIFT_SAID} s either way", sec)
        self.assertIn(f"{K.SETTLE_CAP_S} s after its first request, whichever comes first", sec)
        self.assertIn("the span and the cap both count from the new attempt's first request", sec)
        self.assertIn(f"after a crash at most {K.WORDS[K.SETTLE_RESTARTS]} times; a third crash during it stops the run",
                      sec)
        self.assertIn(f"no gap above {K.GAP_S} s", sec)
        self.assertIn(f"no line has come for {K.STALL_S} s", sec)

    def test_the_registered_constants(self):
        # what the section registers, pinned here, so that changing one and regenerating both outputs fails
        self.assertEqual((K.ALPHA, K.KN_LEVEL, K.EQUIV, K.NEAR, K.TEXT_SAME, K.VERDICT_P),
                         (0.05, 0.90, 0.01, 0.98, 0.98, 0.8))
        self.assertEqual((K.LIMITS, K.PASSES, K.SEED, K.HANG_S, K.CAP), ((420, 350, 280, 250, 220), 4, 20261224,
                                                                          120, 512))
        self.assertEqual((K.SETTLE_C, K.SETTLE_SPAN_S, K.SETTLE_CAP_S, K.SETTLE_RESTARTS), (1, 120, 300, 2))
        self.assertEqual((K.TOL_FROM_S, K.TOL_FACTOR, K.TOL_STEP), (60, 2, 0.001))
        self.assertEqual((K.FIELD_S, K.GAP_S, K.STALL_S, K.LIMIT_POLL_S, K.LIMIT_WAIT_S), (0.1, 0.25, 2, 0.5, 15))
        self.assertEqual((K.MIN_PASSES, K.MAX_OUT, K.BUDGET_H, K.AIM_H), (3, 10, 10.0, 9.0))
        self.assertEqual((K.F186_PERIOD_S, K.F186_PERIOD_TOL_S, K.F186_SHIFTS, K.F186_SHIFT_SAID, K.SERVER_GAP_S),
                         (0.5, 0.05, (-0.5, -0.2, 0.2, 0.5), 0.2, 60))
        self.assertAlmostEqual(K.Q1_LEVEL, 1 - 0.05 / 30)
        self.assertAlmostEqual(K.Q2_ONE_SIDED, 0.975)
        self.assertAlmostEqual(K.Q3_LEVEL, 1 - 0.05 / 16)
        self.assertAlmostEqual(K.Q3_ONE_SIDED, 0.9875)

    def test_the_sources_are_ones_this_repository_holds_or_names(self):
        # no claim left on a source the section does not name exactly
        sec = joined(section())
        for gone in ("community", "HotCarbon", "arXiv", "sweet spot", "about 5 %", "lower by little"):
            with self.subTest(text=gone):
                self.assertNotIn(gone, sec)
        self.assertIn("`nvml.h` of the CUDA 13.3 toolkit says that on Ampere (except GA100)", sec)

    def test_the_harness_list_holds_the_reviews_items(self):
        sec = joined(section())
        harness = sec[sec.index("**What the harness must do.**"):sec.index("**Not in this phase.**")]
        for item in ("each request's send and response times on CLOCK_MONOTONIC",
                     "records CLOCK_MONOTONIC before and after the read", "--expect-zeroed", "valueType",
                     "One command that sets the limit, `sudo -n -k nvidia-smi -i 0 -pl W`, the same string in the "
                     "preflight, the run, the restore and the sampler",
                     f"at most {K.WORDS[K.SETTLE_RESTARTS]} times a block, a third crash and a hang each stopping the run",
                     "with a prompt that crashes every time it is sent",
                     "a crash during it gated, the server restarted and the settling begun again",
                     "an NVML error not ending it first", "the fan's speed", "The settling:", "SIGKILL of the driver"):
            with self.subTest(item=item):
                self.assertIn(item, harness)

    def test_the_seed_is_new(self):
        text = prereg()
        others = set(re.findall(r"\bseed (2026\d{4})\b", joined(text[:text.index(K.HEADING)])))
        others |= {str(v["seed"]) for r, v in D.RUNS.items() if r != "k1"}
        others |= DRAFT_SEEDS
        # a seed a mutation uses as the wrong one
        others |= set(re.findall(r"\b(2026\d{4})\b", (ROOT / "tests" / "mutate.py").read_text(encoding="utf-8")))
        self.assertNotIn(str(K.SEED), others)
        self.assertEqual(re.findall(r"\bseed (2026\d{4})\b", joined(section())), [str(K.SEED)])
        # the Arms paragraph, the draw written out (`random.Random(seed)`) and the harness's schedule item
        self.assertEqual(joined(section()).count(str(K.SEED)), 3)
        self.assertIn(f"Python's `random.Random({K.SEED})`", joined(section()))


if __name__ == "__main__":
    unittest.main()
