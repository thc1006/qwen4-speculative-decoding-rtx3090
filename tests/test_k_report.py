"""analysis/k_report.py's reading of a k1 run: the families, the rules and the predictions'
scores, on synthetic run directories whose answers are known in both directions.

`KRun` writes a run directory as bench/run_d.sh, the runner and the sampler leave it: the 20
blocks' manifests and records (100 requests an arm-run, every server the #33778 build's on the
new file), each arm-run's window record (OUT/k), the sampler's field-186, 1 s and mark records
with each window's counter and integral, the floors and the driver's files. The rate of each
request and the board's power over each window are the test's: a function of the arm, the limit,
the pass and the prompt. Nothing here reads a real run.

`tests/fixtures/k_report_synthetic.md` is the report of the default run, byte for byte.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_g as TG
import tests.test_phase_m as TM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as AR  # noqa: E402
import d_report as D  # noqa: E402
import h_report as HR  # noqa: E402
import k2_predictions as K2  # noqa: E402
import k_report as KR  # noqa: E402

ARMS = list(K2.ARMS)
BASE = K2.BASE
N1, N2, N3 = K2.DEPTHS
ORDER = TM.ORDER
BUILDS, WANT, ALT = TM.BUILDS, TM.WANT, KR.ALT
ZG = TM.ZG
FIXTURE = ROOT / "tests" / "fixtures" / "k_report_synthetic.md"
NEW_DIR = "/r/models/UD-IQ4_XS-mtp1207"
SLOT = 12.0                                    # seconds an arm-run takes on the synthetic clock
SPAN = 9.0                                     # its window, mark to mark
TOKENS = 512
IDLE_W = 30.0


def gate(lim: int) -> list[str]:
    return ["bash", "bench/gpu_state.sh", "--expect-zeroed", ZG, "--limit", str(lim)]


# the default effects: the depths faster in that order, the rate falling under a cap by the arm's
# share, and the power the depths draw at 420 W capped by the limit
GAIN = {BASE: 0.0, N1: math.log(1.29), N2: math.log(1.47), N3: math.log(1.55)}
P0 = {BASE: 340.0, N1: 359.0, N2: 371.0, N3: 380.0}       # no speculation is not bound at 350 W


def default_rate(arm, lim, p, tag, rng):
    x = min(1.0, 0.992 * lim / P0[arm])
    return 4.0 + GAIN[arm] + 0.437 * math.log(x) + rng.gauss(0, 0.01)


def default_watts(arm, lim, p, rng):
    return min(P0[arm], 0.992 * lim) * (1 + rng.gauss(0, 0.002))


class KRun:
    """A k1 run directory. rate(arm, lim, pass, tag, rng) is a request's log rate; watts(arm, lim,
    pass, rng) the board's power over an arm-run's window; ratio(arm, lim, pass) the counter's rise
    over the field-186 integral (1 by default)."""

    def __init__(self, rate=default_rate, watts=default_watts, ratio=None, seed=7):
        self.t = TG.scratch()
        self.dir = self.t / "results" / "k1_20261220_000000"
        self.dir.mkdir(parents=True)
        self.rng = random.Random(seed)
        self.rate, self.watts, self.ratio = rate, watts, ratio or (lambda arm, lim, p: 1.0)
        self.recs, self.ksides, self.mans = {}, {}, {}
        self.crashes = {}                               # (arm, block, tag) -> crash fields
        self.edits = {}                                 # (arm, block, tag) -> row fields

    # ---- the records ------------------------------------------------------------------------
    def manifest(self, b: int, arms: list[str], lim: int) -> dict:
        man = {k: v for k, v in AR.MANIFEST.items() if k != "prompt_set_sha256"}
        files = KR.registered_files()
        first = next(v for k, v in files.items() if "00001-of" in k)
        new = f"{NEW_DIR}/{Path(first[0]).name}"
        sb = {x: BUILDS[x]["server"] for x in HR.BUILDS}
        man.update({"prompt_set": "h100", "ctx": "16384", "common_args": list(AR.COMMON), "hardcap_suffix": None,
                    "arms": {a: D.flags_of(a) for a in arms}, "arm_concurrency": {a: 1 for a in arms},
                    "arm_ctx": {a: "16384" for a in arms}, "load_pilot": False, "port": D.PORT, "kv": "q8_0",
                    "resume": True, "graph_debug": False, "pilot_set": None, "registered_tags": ORDER,
                    "prompt_file": HR.PROMPT_REL, "prompt_file_sha256": KR.registered_prompt_sha(),
                    "bin_suffix": f"-{ALT}", "arm_build": {a: ALT for a in arms}, "server_bin": sb,
                    "arm_server_bin": {a: sb[ALT] for a in arms},
                    "build_record": {"path": TM.TH.RECORD_REL, "sha256": KR.registered_record_sha()},
                    "build_expect": WANT, "build_tree": BUILDS[ALT]["tree"],
                    "server_sha256": {x: WANT[x]["server_sha256"] for x in HR.BUILDS},
                    "server_lib_sha256": {x: WANT[x]["lib_sha256"] for x in HR.BUILDS},
                    "request_limits": {"all": KR.registered_limit()}, "crash_gate": gate(lim), "offsets_zeroed": ZG,
                    "target": new, "alt_target": new, "draft": None, "max_tokens": 512, "target_sha256": "t",
                    "target_files": [{"path": f"{NEW_DIR}/{n}", "sha256": s} for n, (_, s, _) in files.items()],
                    "alt_target_files": [{"path": f"{NEW_DIR}/{n}", "sha256": s} for n, (_, s, _) in files.items()],
                    "model_suffix": "-mtp1207", "arm_target": {a: new for a in arms},
                    "order_mode": "cyclic", "repeats": 1, "block": b, "only_tags": None, "n_prompts": len(ORDER),
                    "k": {"limit": lim, "settle_from": None},
                    "runner_sha256": hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()})
        return man

    def server(self, man: dict, arm: str) -> dict:
        mtp = D.is_mtp(arm)
        f = man["arm_target"][arm]
        return {"instance": 1, "server_pid": 1001, "argv": HR.h_argv(man, arm), "server_log": f"server_logs/{arm}.log",
                "server_identity": {"commit": BUILDS[ALT]["version_commit"], "model_path": f,
                                    "mtp_draft_model": f if mtp else None},
                "server_lib_sha256": WANT[ALT]["lib_sha256"], "server_mapped": {}, "server_env": {},
                "cpus_allowed": "0-7", "wall_offset": 1.7e9,
                "server_log_facts": {"n_slots": 1, "n_ctx_slot": 16384, "spec_started": mtp,
                                     "spec_stats_types": ["draft-mtp"] if mtp else [], "spec_lines": mtp,
                                     "spec_params": ({"n_max": str(D.depth(arm)), "n_min": "1", "p_min": "0.00",
                                                      "backend_sampling": "1"} if mtp else {})}}

    def row(self, arm: str, lim: int, p: int, b: int, tag: str) -> dict:
        lr = self.rate(arm, lim, p, tag, self.rng)
        acc = 0 if arm == BASE else 200 + D.depth(arm) * 20
        out = {"tag": tag, "attempt": 1, "server_instance": 1, "since_ready_s": 100.0, "predicted_n": TOKENS,
               "predicted_ms": 1000.0 * TOKENS / math.exp(lr), "finish_reason": "length",
               "timings": {"prompt_n": 100, "prompt_ms": 50.0, "predicted_n": TOKENS,
                           "draft_n": 0 if arm == BASE else 400, "draft_n_accepted": acc},
               "prompt_n": 100, "usage": {"prompt_tokens": 100, "completion_tokens": TOKENS}, "log_n_tokens": 100,
               "degrade_lines": 0, "content": f"answer {tag} {D.stem(arm)}", "reasoning_content": "",
               "draft_n": 0 if arm == BASE else 400, "draft_n_accepted": acc, "t_start": 10.0, "t_end": 20.0}
        out.update(self.edits.get((arm, b, tag), {}))
        return out

    def build(self) -> Path:
        """Every file of the run, on one synthetic monotonic clock."""
        field, state, marks = [], [], []
        t = 1000.0
        # floor 1, 30 s at P8
        t = self.floor(1, t, field, marks)
        prev = K2.REF
        energy = 1.0e9
        for b, p, lim, order in KR.schedule():
            d = self.dir / KR.block_dir(b)
            (d / "k").mkdir(parents=True)
            man = self.manifest(b, order, lim)
            (d / "manifest.json").write_text(json.dumps(man))
            for i, arm in enumerate(order):
                t0 = t
                w = self.watts(arm, lim, p, self.rng)
                rows, crashed, reqs = [], [], []
                for j, tag in enumerate(ORDER):
                    ts, tr = t0 + 1.1 + j * 0.088, t0 + 1.1 + j * 0.088 + 0.08
                    c = self.crashes.get((arm, b, tag))
                    if c is not None:
                        crashed.append({"tag": tag, "attempt": 1, "server_instance": 1, "sent": True,
                                        "kernel_log_read": True, "xid_codes": [109], "n4_checkpoint": False,
                                        "class": "P", "log_n_tokens": 100, **c})
                        reqs.append({"tag": tag, "attempt": 1, "instance": 1, "t_send": ts, "t_recv": tr,
                                     "answered": False})
                        continue
                    rows.append(self.row(arm, lim, p, b, tag))
                    reqs.append({"tag": tag, "attempt": 1, "instance": 1, "t_send": ts, "t_recv": tr, "answered": True})
                rec = {"arm": arm, "repeat": 0, "block": b, "resume": True, "crash_gate": gate(lim),
                       "offsets_zeroed": ZG, "servers": [self.server(man, arm)], "crashed": crashed,
                       "left_for_retry": [], "unanswered": [], "rows": rows}
                (d / f"{arm}__rep0.json").write_text(json.dumps(rec))
                lab = f"{d.name}__{arm}__rep0__"
                s0, s1 = t0 + 1.0, t0 + 1.0 + SPAN
                e1 = energy + w * SPAN * 1000 * self.ratio(arm, lim, p)
                marks += [(lab + "start", s0, s0 + 0.001, energy), (lab + "end", s1, s1 + 0.001, e1)]
                energy = e1 + 1.0e6
                kside = {"arm": arm, "repeat": 0, "block": b, "limit": lim, "dir": d.name, "window_instance": 1,
                         "marks": {"start": {"confirmed": True}, "end": {"confirmed": True}}, "requests": reqs,
                         "starts": [{"instance": 1, "t": t0}], "stops": [{"instance": 1, "t": t0 + 10.5, "why": "end"}],
                         "limit_reads": [{"label": "before", "t": t0 - 0.5, "ok": True, "returncode": 0},
                                         {"label": "after", "t": t0 + 11.0, "ok": True, "returncode": 0}],
                         "settling": None, "settlings": [], "settling_crashes": []}
                if i == 0 and lim != prev:
                    kside["settling"] = {"settled": True, "capped": False, "ended_after_s": 150.0,
                                         "rows": [{"tag": ORDER[0]}] * 30, "temp_span_c": [70.0, 71.0]}
                    kside["settlings"] = [kside["settling"]]
                (d / "k" / f"{arm}__rep0.json").write_text(json.dumps(kside))
                for k in range(int(SLOT * 10)):
                    tt = t0 + k / 10
                    field.append((tt, w if t0 - 0.5 <= tt <= t0 + 11.5 else IDLE_W))
                for k in range(int(SLOT)):
                    state.append((t0 + k, lim))
                t += SLOT
            prev = lim
        t = self.floor(2, t, field, marks)
        smp = self.dir / "sampler"
        smp.mkdir()
        (smp / "field186.csv").write_text("t_before,t_after,mw,nvml_us,changed,mark\n" + "".join(
            f"{x:.6f},{x:.6f},{int(w * 1000)},1,0,\n" for x, w in field))
        (smp / "state.csv").write_text("t,limit_mw,enforced_mw,gr_mhz,sm_mhz,mem_mhz,temp_c,fan_pct,pstate,reasons,"
                                       "mem_used_mib\n" + "".join(
            f"{x:.6f},{lim * 1000},{lim * 1000},1800,1800,9501,{70 + (420 - lim) // 50},60,2,"
            f"{4 if lim < 420 else 0},20000\n" for x, lim in state))
        (smp / "marks.csv").write_text("label,t_before,t_after,energy_mj,field_mw,field_t_mid,error\n" + "".join(
            f"{lab},{a:.6f},{b:.6f},{int(e)},300000,{a:.6f},\n" for lab, a, b, e in marks))
        (self.dir / "floor_marks.txt").write_text("floor1: at P8\nfloor2: at P8\n")
        self.gates()
        return self.dir

    def floor(self, k: int, t: float, field: list, marks: list) -> float:
        for i in range(int((K2.FLOOR_S + 4) * 10)):
            field.append((t + i / 10, 32.0))
        marks += [(f"floor{k}__start", t + 1, t + 1.001, 0), (f"floor{k}__end", t + 1 + K2.FLOOR_S,
                                                               t + 1.001 + K2.FLOOR_S, 0)]
        return t + K2.FLOOR_S + 4

    def gates(self) -> None:
        (self.dir / "RUN_COMPLETE").write_text("x\n")
        (self.dir / "gpu_state_after.txt").write_text(TG.ZEROED_STATE)
        sha = "ab" * 20
        files = KR.registered_files()
        first = next(v for k, v in files.items() if "00001-of" in k)
        (self.dir / "env.txt").write_text(
            "date: 2026-12-20T10:00:00+08:00\n"
            f"#33778 clone: {BUILDS[ALT]['clone']}  HEAD {BUILDS[ALT]['commit']}  tree {BUILDS[ALT]['tree']}  "
            "status: clean\n"
            f"run: k1  seed: {K2.SEED}  arms: {','.join(ARMS)}\n"
            "pilot: 0  client cpus: 8-10  sampler cpu: 11\n"
            f"positive control: pass results/pilot/kload_x pilot commit {sha} run commit {sha}\n"
            f"offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then {ZG.replace(',', ', ')} MHz)\n"
            f"new model file: {first[0]} sha256 {first[1]} ({first[2]} bytes)\n"
            "model check: checked: 2 files, 2 distinct, 20.0 s\n"
            f"crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed {ZG} --limit 420\n"
            f"git: {sha} 0 modified tracked files\n")
        (self.dir / "kernel.log").write_text("-- No entries --\n")

    def report(self) -> tuple[int, str]:
        run = self.build()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), \
                mock.patch.object(KR.G, "pilot_commit_problems", lambda pilot, head, repo=None: []):
            rc = KR.main([str(run)])
        return rc, buf.getvalue()

    def read(self) -> dict:
        """The reading's parts, as `reading` computes them."""
        run = self.build()
        with mock.patch.object(KR.G, "pilot_commit_problems", lambda pilot, head, repo=None: []):
            data = KR.load(run)
            why = KR.gates(run, data)
        wins = KR.windows(run, sorted(x for x in run.iterdir() if x.is_dir() and (x / "k").is_dir()))
        rd = KR.Reading(data, wins)
        crash = KR.crash_rule(data["attempts"])
        failing = {k for k, v in crash.items() if v["failing"]}
        kn = KR.known_negative(rd)
        kn_s = KR.kn_state(kn)
        cs = KR.comparisons(rd, failing, bool(why), kn_s)
        ch = {lim: KR.choice(rd, lim, failing, bool(why)) for lim in K2.LIMITS}
        bd = KR.bends(rd, cs, failing, bool(why), kn_s)
        return {"data": data, "gates": why, "rd": rd, "crash": crash, "failing": failing, "kn": kn, "kn_s": kn_s,
                "cs": cs, "ch": ch, "bd": bd, "wins": wins}


def tearDownModule():
    TG.tearDownModule()


_CLEAN = None


def clean() -> dict:
    global _CLEAN
    if _CLEAN is None:
        _CLEAN = KRun().read()
    return _CLEAN


def outcomes(r: dict) -> list[str]:
    return KR.outcomes(r["cs"], r["ch"], r["bd"], r["crash"], r["rd"].ratio, r["kn_s"], KR.trade_offs(r["cs"]))


class TheCleanRun(unittest.TestCase):
    """A run with every request counted and every window agreeing: every family judged, the
    verdicts the effects give, both directions where the effects have both."""

    def test_it_loads_with_no_problem_and_every_window_has_energy(self):
        r = clean()
        self.assertEqual(r["data"]["problems"], [])
        self.assertEqual(r["gates"], [])
        blocks = [w for w in r["wins"] if w["dir"].startswith("b")]
        self.assertEqual(len(blocks), 80)
        self.assertTrue(all(w["energy"] for w in blocks), [w["why"] for w in blocks if not w["energy"]][:3])
        self.assertEqual(len(r["rd"].fig), 80)

    def test_question_1_at_every_limit(self):
        cs = clean()["cs"]
        for lim in K2.LIMITS:
            for a, c in K2.PAIRS:
                with self.subTest(a=a, c=c, lim=lim):
                    x = cs[("q1", a, c, lim)]
                    # every depth is faster than no speculation and than a shallower depth
                    self.assertEqual(x["verdict_rate"], "higher")
                    self.assertTrue(x["rate"]["judged"])
                    # the energy per token: the power over the rate, both readings agreeing
                    self.assertEqual({r: KR.direction(x["energy"][r]) for r in KR.READINGS},
                                     {"counter": x["verdict_energy"], "field": x["verdict_energy"]})

    def test_question_3_and_its_bends(self):
        r = clean()
        cs, bd = r["cs"], r["bd"]
        self.assertEqual(r["kn_s"], "holds")
        for a in ARMS:
            # each arm's rate falls under the caps it is bound by, and not under one above its draw
            for lim in K2.CAPPED:
                x = cs[("q3", a, a, lim)]
                bound = 0.992 * lim < P0[a]
                self.assertEqual(x["verdict_rate"], "lower" if bound else "not shown", (a, lim))
            self.assertEqual(bd[a]["highest"], max(lim for lim in K2.CAPPED if 0.992 * lim < P0[a]))
            self.assertEqual(bd[a]["least"], 220)

    def test_question_2_takes_the_smallest_near_depth(self):
        ch = clean()["ch"]
        for lim in K2.LIMITS:
            # depth 3 is the fastest but within 2 % of nothing: the reference stands alone on the rate
            self.assertEqual(ch[lim]["rate"], N3, lim)

    def test_the_outcomes(self):
        out = outcomes(clean())
        self.assertIn("A trade-off: depth 1 at 350 W has its energy per token shown lower than at 420 W with its rate "
                      "not shown more than 2 % lower.", out)
        self.assertEqual(len([x for x in out if x.startswith("A trade-off")]), 1)
        self.assertTrue(any(x.startswith("Another depth is the choice, where Phases M and I chose depth 2: rate at "
                                         "420 W: depth 3;") for x in out), out)
        self.assertFalse([x for x in out if "crash rule" in x or "known negative" in x or "not decided" in x])
        # with depth 2 the choice everywhere, the README says that it holds
        ch = {lim: {"rate": N2, "energy": N2} for lim in K2.LIMITS}
        r = clean()
        out = KR.outcomes(r["cs"], ch, r["bd"], r["crash"], r["rd"].ratio, r["kn_s"], [])
        self.assertEqual(out, ["depth 2 is the choice on both the rate and the energy per token at every limit: it "
                               "holds under these caps too."])

    def test_the_ends_energy_is_described(self):
        r = clean()
        per = KR.request_energies(r["data"], r["data"]["sampler"])
        self.assertEqual(len(per), 8000)
        ends = KR.ends_energy(r["rd"], per)
        for a in ARMS:
            self.assertAlmostEqual(ends[a]["counter"], 1.0, delta=0.02)
            self.assertEqual(ends[a]["requests"]["n"], 100)

    def test_the_sensitivity_leaves_out_each_blocks_first_arm_run(self):
        r = clean()
        sens = KR.Reading(r["data"], r["wins"], skip_first=True, min_passes=KR.SENS_PASSES)
        for b, _, _, order in KR.schedule():
            self.assertIsNone(sens.lr(order[0], b, ORDER[0]))
            self.assertIsNone(sens.energy(order[0], b, "counter"))
            for a in order[1:]:
                self.assertIsNotNone(sens.lr(a, b, ORDER[0]))
                self.assertIsNotNone(sens.energy(a, b, "field"))
        cs = KR.comparisons(sens, set(), False, "holds")
        short = 0
        for a, c in K2.PAIRS:
            for lim in K2.LIMITS:
                keep = [p for p in range(1, K2.PASSES + 1) if KR.first_arm(KR.block_of(lim, p)) not in (a, c)]
                x = cs[("q1", a, c, lim)]
                self.assertEqual(x["energy"]["counter"]["n"], len(keep), (a, c, lim))
                self.assertEqual(x["rate"].get("blocks"), len(keep) if len(keep) >= 2 else None, (a, c, lim))
                short += len(keep) < K2.MIN_PASSES
        # every pair of question 1 loses two passes of four: an arm is first in one block a limit
        self.assertEqual(short, 30)

    def test_the_committed_report_is_the_scripts(self):
        rc, out = KRun().report()
        self.assertEqual(rc, 0, out[:400])
        self.assertEqual(out, FIXTURE.read_text(encoding="utf-8"))


class TheReadings(unittest.TestCase):
    """The 0.4 % agreement: a window outside it has no energy figure; a verdict stands only when both
    readings give it."""

    def test_windows_outside_the_tolerance_leave_too_few_passes(self):
        tol = KR.tolerance()
        # depth 1's counter reads 1.5 tolerances high at 350 W in three passes of four
        bad = {(N1, 350, p) for p in (1, 2, 3)}
        r = KRun(ratio=lambda arm, lim, p: math.exp(1.5 * tol) if (arm, lim, p) in bad else 1.0).read()
        x = r["cs"][("q1", N1, BASE, 350)]
        self.assertEqual(x["energy"]["counter"]["n"], 1)
        self.assertIsNone(x["verdict_energy"])
        self.assertEqual(x["verdict_rate"], "higher")          # its rates still count
        self.assertEqual(sum(1 for (a, b), v in r["rd"].ratio.items() if abs(v) > tol), 3)
        self.assertIn("The windows at 350 W differ by more than the tolerance in passes 1, 2, 3: the next step is a "
                      "registered revision with an external meter before energy is read again at that limit.",
                      outcomes(r))
        # within the tolerance, the same windows count
        r = KRun(ratio=lambda arm, lim, p: math.exp(0.5 * tol) if (arm, lim, p) in bad else 1.0).read()
        self.assertEqual(r["cs"][("q1", N1, BASE, 350)]["energy"]["counter"]["n"], 4)
        self.assertFalse([x for x in outcomes(r) if "differ by more than the tolerance" in x])

    def test_readings_that_give_different_verdicts_give_none(self):
        x = {"counter": {"judged": True, "lo": 0.01, "hi": 0.02}, "field": {"judged": True, "lo": -0.01, "hi": 0.02}}
        v, why = KR.both(x)
        self.assertIsNone(v)
        self.assertIn("the readings differ (counter higher, field 186 not shown)", why)
        x["field"] = {"judged": True, "lo": 0.001, "hi": 0.03}
        self.assertEqual(KR.both(x), ("higher", ""))
        x["field"] = {"judged": False}
        self.assertIsNone(KR.both(x)[0])


    def test_a_choice_stands_when_both_readings_give_it(self):
        self.assertEqual(KR.agreed({"counter": 220, "field": 220}, str), (220, ""))
        v, why = KR.agreed({"counter": 220, "field": 250}, lambda x: f"{x} W")
        self.assertIsNone(v)
        self.assertEqual(why, "the readings differ (counter 220 W, field 186 250 W)")
        self.assertEqual(KR.agreed({"counter": None, "field": 250}, str),
                         (None, f"fewer than {K2.MIN_PASSES} passes with an energy figure"))


class TheKnownNegative(unittest.TestCase):
    def test_a_drift_past_1_percent_fails_it_and_question_3_gives_no_verdicts(self):
        last = KR.schedule()[-1][0]
        r = KRun(rate=lambda arm, lim, p, tag, rng: default_rate(arm, lim, p, tag, rng)
                 + (0.02 if (arm == N2 and p == K2.PASSES and lim == 420) else 0.0)).read()
        self.assertEqual(last, KR.block_of(420, K2.PASSES))
        self.assertEqual(r["kn_s"], "fails")
        self.assertFalse(r["kn"][N2]["holds"])
        self.assertTrue(r["kn"][BASE]["holds"])
        for a in ARMS:
            self.assertEqual(r["bd"][a]["why"], "the known negative fails")
            for lim in K2.CAPPED:
                self.assertIsNone(r["cs"][("q3", a, a, lim)]["verdict_rate"])
        # questions 1 and 2 stand
        self.assertEqual(r["cs"][("q1", N1, BASE, 350)]["verdict_rate"], "higher")
        self.assertIsNotNone(r["ch"][350]["rate"])


class TheCrashRule(unittest.TestCase):
    def test_a_depths_crashes_at_one_limit_fail_it_there_alone(self):
        run = KRun()
        lim = 280
        for p in range(1, K2.PASSES + 1):
            b = KR.block_of(lim, p)
            for tag in ORDER[:3]:
                run.crashes[(N2, b, tag)] = {"xid_codes": [109], "n4_checkpoint": True, "class": "D"}
        r = run.read()
        self.assertTrue(r["crash"][(N2, lim)]["failing"])
        self.assertFalse(r["crash"][(N2, 350)]["failing"])
        self.assertFalse(r["crash"][(N1, lim)]["failing"])
        self.assertIsNone(r["cs"][("q1", N2, BASE, lim)]["verdict_rate"])
        self.assertIn("fails the crash rule at 280 W", r["cs"][("q1", N2, BASE, lim)]["no_verdict"])
        self.assertEqual(r["cs"][("q1", N1, BASE, lim)]["verdict_rate"], "higher")
        self.assertIsNone(r["ch"][lim]["rate"])
        self.assertIsNotNone(r["ch"][350]["rate"])
        self.assertEqual((r["crash"][(N2, lim)]["own"], r["crash"][(N2, lim)]["unreadable"]), (12, 0))
        self.assertFalse(r["crash"][(N2, lim)]["rests_on_unreadable"])
        self.assertIn("depth 2 fails the crash rule at 280 W (12 D and O crashes against 0); the crashes are listed "
                      "below.", outcomes(r))
        self.assertIn("Question 2 is not decided on the rate at 280 W: depth 2 fails the crash rule.", outcomes(r))

    def test_a_failure_resting_on_unreadable_kernel_logs_is_said(self):
        run = KRun()
        lim = 250
        for p in range(1, K2.PASSES + 1):
            for tag in ORDER[:3]:
                run.crashes[(N1, KR.block_of(lim, p), tag)] = {"kernel_log_read": False, "xid_codes": None}
        r = run.read()
        x = r["crash"][(N1, lim)]
        self.assertTrue(x["failing"])
        self.assertEqual(x["unreadable"], 12)
        self.assertTrue(x["rests_on_unreadable"])


class TheChoices(unittest.TestCase):
    def test_phase_as_rule_on_the_energy_and_the_least_energy_limit(self):
        # depth 2 draws so little that it costs the least energy at every limit; no speculation's least
        # energy comes at 250 W, where it draws less than at 220 W for the same rate
        def watts(arm, lim, p, rng):
            w = default_watts(arm, lim, p, rng)
            if arm == N2:
                w *= 0.7
            if arm == BASE and lim == 250:
                w *= 0.8
            return w
        r = KRun(watts=watts).read()
        for lim in K2.LIMITS:
            self.assertEqual(r["ch"][lim]["energy"], N2, lim)
        self.assertEqual(r["bd"][BASE]["least"], 250)
        self.assertEqual(r["bd"][N1]["least"], 220)


class TheControls(unittest.TestCase):
    """The two described controls, each shown both ways in one run: depth 1's text differs at 280 W in
    ten requests of pass 1, and its power at 250 W lies 5 % above the limit in every pass."""

    def test_the_text_and_the_power(self):
        def watts(arm, lim, p, rng):
            return 1.05 * lim if (arm, lim) == (N1, 250) else default_watts(arm, lim, p, rng)
        run = KRun(watts=watts)
        for tag in ORDER[:10]:
            run.edits[(N1, KR.block_of(280, 1), tag)] = {"content": "another answer"}
        r = run.read()
        texts = KR.text_same(r["rd"])
        self.assertEqual(texts[(N1, 280)], (400, 390))
        self.assertEqual(texts[(N1, 250)], (400, 400))
        self.assertEqual(texts[(N2, 280)], (400, 400))
        self.assertEqual(sorted(KR.over_limit(r["wins"])),
                         sorted((KR.block_dir(KR.block_of(250, p)), N1, 250) for p in range(1, K2.PASSES + 1)))


class TheGates(unittest.TestCase):
    def test_a_run_without_run_complete_gives_no_verdicts_and_scores_prediction_1(self):
        run = KRun()
        run.build()
        (run.dir / "RUN_COMPLETE").unlink()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), \
                mock.patch.object(KR.G, "pilot_commit_problems", lambda pilot, head, repo=None: []), \
                mock.patch.object(run, "build", lambda: run.dir):
            rc = KR.main([str(run.dir)])
        out = buf.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn("No verdicts: the driver did not write RUN_COMPLETE.", out)
        self.assertIn("1. hit: the known negative holds", out)
        for n in range(2, 8):
            self.assertIn(f"{n}. not scored: no verdicts in this run", out)
        for marker in ("POWER_NOT_RESTORED", "OFFSETS_NOT_RESTORED"):
            run2 = KRun()
            run2.build()
            (run2.dir / marker).write_text("x\n")
            with mock.patch.object(KR.G, "pilot_commit_problems", lambda pilot, head, repo=None: []):
                self.assertIn(f"the run has {marker}", KR.gates(run2.dir, KR.load(run2.dir)))


class TheGateCases(unittest.TestCase):
    """The env.txt gates, each on one built run: the run is read again with one line changed."""

    @classmethod
    def setUpClass(cls):
        cls.krun = KRun()
        cls.krun.build()
        cls.env = (cls.krun.dir / "env.txt").read_text()

    def tearDown(self):
        (self.krun.dir / "env.txt").write_text(self.env)

    def gates_with(self, old: str, new: str) -> tuple[list, list]:
        self.assertEqual(self.env.count(old), 1, old)
        (self.krun.dir / "env.txt").write_text(self.env.replace(old, new))
        with mock.patch.object(KR.G, "pilot_commit_problems", lambda pilot, head, repo=None: []):
            data = KR.load(self.krun.dir)
            return KR.gates(self.krun.dir, data), data["material"]

    def test_the_unchanged_run_passes(self):
        self.assertEqual(self.gates_with("pilot: 0 ", "pilot: 0 "), ([], []))

    def test_each_line_is_a_gate(self):
        sha = "ab" * 20
        for old, new, words, material in (
                ("pilot: 0 ", "pilot: 1 ", "does not record a run that is not a pilot", False),
                ("run: k1 ", "run: load-k1 ", "names run 'load-k1', not k1", False),
                (f"run commit {sha}", f"run commit {'cd' * 20}", "control was required at commit", False),
                ("positive control: pass", "positive control: fail", "records no passing control", False),
                ("--limit 420\n", "--limit 350\n", "does not record the offsets zeroed", False),
                ("model check: checked: 2 files, 2 distinct", "model check: checked: 1 files", "the new file", True),
                ("status: clean", "status: 1 modified", "the #33778 clone at the record's tree", True)):
            with self.subTest(old=old):
                why, mat = self.gates_with(old, new)
                self.assertTrue(any(words in w for w in why), why)
                self.assertEqual(bool(mat), material, mat)


class ThePredictions(unittest.TestCase):
    def test_the_registered_predictions_read_as_data(self):
        p = KR.registered_predictions()
        self.assertEqual(len(p["q1"]), 26)
        self.assertEqual(p["q1"][(N3, N2, 420)], [("energy", "higher")])
        self.assertEqual(p["q1"][(N3, N1, 420)], [("rate", "higher")])
        self.assertEqual(p["q1"][(N1, BASE, 220)], [("rate", "higher"), ("energy", "lower")])
        self.assertEqual(set(p["q2"].values()), {N2})
        self.assertEqual(len(p["q2"]), 10)
        self.assertEqual(p["q3"][(N3, 350)], [("rate", "lower"), ("energy", "lower")])
        self.assertNotIn((BASE, 350), p["q3"])
        self.assertEqual(p["highest"], {N3: 350})
        self.assertEqual(p["least"], {a: 220 for a in ARMS})

    def test_each_scored_both_ways(self):
        r = clean()
        preds = KR.registered_predictions()
        texts = KR.text_same(r["rd"])
        got = {n: s for n, s, _ in KR.score(preds, r["kn"], r["kn_s"], texts, r["rd"].ratio, r["cs"], r["ch"], r["bd"],
                                            False, [])}
        self.assertEqual((got[1], got[2], got[3]), ("hit", "hit", "hit"))
        # depth 3 is the rate's choice here, not depth 2: prediction 5 is missed
        self.assertEqual(got[5], "missed")
        # a text that differs in more than 2 % of the pairs misses prediction 2
        bad = dict(texts)
        n, same = bad[(N1, 280)]
        bad[(N1, 280)] = (n, int(n * 0.97))
        got2 = {n: s for n, s, _ in KR.score(preds, r["kn"], r["kn_s"], bad, r["rd"].ratio, r["cs"], r["ch"], r["bd"],
                                             False, [])}
        self.assertEqual(got2[2], "missed")
        bad[(N1, 280)] = (n, math.ceil(n * K2.TEXT_SAME))
        got2 = {n: s for n, s, _ in KR.score(preds, r["kn"], r["kn_s"], bad, r["rd"].ratio, r["cs"], r["ch"], r["bd"],
                                             False, [])}
        self.assertEqual(got2[2], "hit")
        # a window outside the tolerance misses prediction 3
        ratios = dict(r["rd"].ratio)
        k = next(iter(ratios))
        ratios[k] = 2 * KR.tolerance()
        got3 = {n: s for n, s, _ in KR.score(preds, r["kn"], r["kn_s"], texts, ratios, r["cs"], r["ch"], r["bd"],
                                             False, [])}
        self.assertEqual(got3[3], "missed")

    def test_4_to_7_scored_both_ways_and_not_scored_without_a_verdict(self):
        r = clean()
        preds = KR.registered_predictions()
        texts = KR.text_same(r["rd"])

        def scored(cs=None, ch=None, bd=None):
            return {n: (s, w) for n, s, w in KR.score(preds, r["kn"], r["kn_s"], texts, r["rd"].ratio, cs or r["cs"],
                                                      ch or r["ch"], bd or r["bd"], False, [])}
        got = scored()
        # question 1: the rates hit, the energy at 420 W missed (more energy per token, not less)
        self.assertEqual(got[4][0], "missed")
        self.assertIn("depth 1 against no speculation at 420 W, energy higher", got[4][1])
        self.assertTrue(got[4][1].startswith("26 hit, 24 missed, 0 not scored"), got[4][1])
        # with every energy comparison of question 1 without a verdict, the energy is not scored
        cs = copy.deepcopy(r["cs"])
        for k, x in cs.items():
            if k[0] == "q1":
                x["verdict_energy"] = None
        got = scored(cs=cs)
        # 25 on the rate; the 25th energy item, depth 3 against depth 2 at 420 W, was the one energy hit
        self.assertEqual(got[4], ("hit", "25 hit, 0 missed, 25 not scored"))
        # question 2: depth 2 everywhere hits; no choice is not scored
        got = scored(ch={lim: {"rate": N2, "energy": N2} for lim in K2.LIMITS})
        self.assertEqual(got[5], ("hit", "10 hit, 0 missed, 0 not scored"))
        got = scored(ch={lim: {"rate": None, "energy": None} for lim in K2.LIMITS})
        self.assertEqual(got[5], ("not scored", "0 hit, 0 missed, 10 not scored"))
        # question 3: no speculation is not slower at 350 W, which prediction 6 does not say
        self.assertEqual(scored()[6], ("hit", "26 hit, 0 missed, 0 not scored"))
        cs = copy.deepcopy(r["cs"])
        cs[("q3", N3, N3, 350)]["verdict_rate"] = "not shown"
        self.assertEqual(scored(cs=cs)[6][0], "missed")
        # prediction 7
        self.assertEqual(scored()[7], ("hit", "5 hit, 0 missed, 0 not scored"))
        bd = copy.deepcopy(r["bd"])
        bd[N3]["highest"] = 280
        self.assertEqual(scored(bd=bd)[7][0], "missed")
        bd = copy.deepcopy(r["bd"])
        for a in ARMS:
            bd[a]["why"] = "the known negative fails"
        self.assertEqual(scored(bd=bd)[7], ("not scored", "0 hit, 0 missed, 5 not scored"))

    def test_a_run_without_verdicts_scores_1_alone_and_not_with_other_material(self):
        r = clean()
        args = (KR.registered_predictions(), r["kn"], r["kn_s"], KR.text_same(r["rd"]), r["rd"].ratio, r["cs"],
                r["ch"], r["bd"])
        got = KR.score(*args, True, [])
        self.assertEqual(got[0], (1, "hit", "the known negative holds"))
        self.assertEqual({s for _, s, _ in got[1:]}, {"not scored"})
        got = KR.score(*args, True, ["the prompt file is not the registered one"])
        self.assertEqual(got[0][1], "not scored")
        kn = copy.deepcopy(r["kn"])
        kn[N1]["holds"] = False
        got = KR.score(args[0], kn, KR.kn_state(kn), *args[3:], True, [])
        self.assertEqual(got[0], (1, "missed", "the known negative fails"))


if __name__ == "__main__":
    unittest.main()
