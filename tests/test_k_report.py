"""analysis/k_report.py's reading of a k1 run: the families, the rules and the predictions'
scores, on synthetic run directories whose answers are known in both directions.

`KRun` writes a run directory as bench/run_d.sh, the runner and the sampler leave it: the 20
blocks' manifests and records (100 requests an arm-run, every server the #33778 build's on the
new file), each arm-run's window record (OUT/k), the sampler's field-186, 1 s and mark records
with each window's counter and integral, the floors at P8, the warm-up's window and the driver's
files. The rate of each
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
import shutil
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
SLOPE = 0.01                                   # the power's rise a second within an arm-run


def gate(lim: int) -> list[str]:
    return ["bash", "bench/gpu_state.sh", "--expect-zeroed", ZG, "--limit", str(lim)]


# the default effects: the depths faster in that order, the rate falling under a cap by the arm's
# share, and the power the depths draw at 420 W capped by the limit
GAIN = {BASE: 0.0, N1: math.log(1.29), N2: math.log(1.47), N3: math.log(1.55)}
P0 = {BASE: 340.0, N1: 359.0, N2: 371.0, N3: 380.0}       # no speculation is not bound at 350 W


def default_rate(arm, lim, p, tag, rng):
    """A request's log rate: about 10,000 tokens a second, so that its decode window, 512 tokens,
    fits in the 0.08 s between its send and its response on the synthetic clock."""
    x = min(1.0, 0.992 * lim / P0[arm])
    return 9.2 + GAIN[arm] + 0.437 * math.log(x) + rng.gauss(0, 0.01)


def default_watts(arm, lim, p, rng):
    return min(P0[arm], 0.992 * lim) * (1 + rng.gauss(0, 0.002))


class KRun:
    """A k1 run directory. rate(arm, lim, pass, tag, rng) is a request's log rate; watts(arm, lim,
    pass, rng) the board's power over an arm-run's window; ratio(arm, lim, pass) the counter's rise
    over the field-186 integral (1.003 by default, within the tolerance, so that the report's
    counter and field-186 columns differ)."""

    def __init__(self, rate=default_rate, watts=default_watts, ratio=None, seed=7):
        self.t = TG.scratch()
        self.dir = self.t / "results" / "k1_20261220_000000"
        self.dir.mkdir(parents=True)
        self.rng = random.Random(seed)
        self.rate, self.watts, self.ratio = rate, watts, ratio or (lambda arm, lim, p: 1.003)
        self.recs, self.ksides, self.mans = {}, {}, {}
        self.crashes = {}                               # (arm, block, tag) -> crash fields
        self.edits = {}                                 # (arm, block, tag) -> row fields
        self.floor_marks = "floor1: at P8\nfloor2: at P8\n"
        self.holes = set()                              # mark labels with 3 s of field 186 cut around them
        self.no_field = set()                           # mark labels read with no field-186 sample beside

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
                    "schedule": [list(arms)],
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
        t = self.floor(1, t, field, state, marks)
        t = self.warmup(t, field, state, marks)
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
                    # a slope of SLOPE a second about the window's middle: the integral over the
                    # window is w times its span, and a request's window moved 0.5 s reads more or less
                    field.append((tt, w * (1 + SLOPE * (tt - (t0 + 1.0 + SPAN / 2)))
                                  if t0 - 0.5 <= tt <= t0 + 11.5 else IDLE_W))
                for k in range(int(SLOT)):
                    state.append((t0 + k, lim, 2))
                t += SLOT
            prev = lim
        t = self.floor(2, t, field, state, marks)
        for lab, a, _, _ in marks:
            if lab in self.holes:
                # from 2.95 s before the mark to 0.05 s after it: the reads either side are 3.1 s apart
                field = [(x, w) for x, w in field if not a - 2.95 <= x <= a + 0.05]
        smp = self.dir / "sampler"
        smp.mkdir()
        (smp / "field186.csv").write_text("t_before,t_after,mw,nvml_us,changed,mark\n" + "".join(
            f"{x:.6f},{x:.6f},{int(w * 1000)},1,0,\n" for x, w in field))
        (smp / "state.csv").write_text("t,limit_mw,enforced_mw,gr_mhz,sm_mhz,mem_mhz,temp_c,fan_pct,pstate,reasons,"
                                       "mem_used_mib\n" + "".join(
            f"{x:.6f},{lim * 1000},{lim * 1000},1800,1800,9501,{70 + (420 - lim) // 50},60,{ps},"
            f"{4 if lim < 420 else 0},20000\n" for x, lim, ps in state))
        (smp / "marks.csv").write_text("label,t_before,t_after,energy_mj,field_mw,field_t_mid,error\n" + "".join(
            f"{lab},{a:.6f},{b:.6f},{int(e)},{'' if lab in self.no_field else 300000},"
            f"{'' if lab in self.no_field else f'{a - 0.002:.6f}'},\n" for lab, a, b, e in marks))
        (self.dir / "floor_marks.txt").write_text(self.floor_marks)
        self.gates()
        return self.dir

    def floor(self, k: int, t: float, field: list, state: list, marks: list) -> float:
        for i in range(int((K2.FLOOR_S + 4) * 10)):
            field.append((t + i / 10, 32.0))
        for i in range(int(K2.FLOOR_S + 4)):
            state.append((t + i, K2.REF, 8))
        marks += [(f"floor{k}__start", t + 1, t + 1.001, 0), (f"floor{k}__end", t + 1 + K2.FLOOR_S,
                                                               t + 1.001 + K2.FLOOR_S, 0)]
        return t + K2.FLOOR_S + 4

    def warmup(self, t: float, field: list, state: list, marks: list) -> float:
        """The warm-up arm-run, block 0 at 420 W in warmup/, with its window record and marks: a
        window the report must not read as a block's."""
        d = self.dir / "warmup"
        (d / "k").mkdir(parents=True)
        lab = f"warmup__{BASE}__rep0__"
        marks += [(lab + "start", t + 1.0, t + 1.001, 5.0e8), (lab + "end", t + 1.0 + SPAN, t + 1.001 + SPAN,
                                                               5.0e8 + 400.0 * SPAN * 1000)]
        kside = {"arm": BASE, "repeat": 0, "block": 0, "limit": K2.REF, "dir": "warmup", "window_instance": 1,
                 "marks": {"start": {"confirmed": True}, "end": {"confirmed": True}},
                 "requests": [{"tag": ORDER[0], "attempt": 1, "instance": 1, "t_send": t + 1.1, "t_recv": t + 1.2,
                               "answered": True}],
                 "starts": [{"instance": 1, "t": t}], "stops": [{"instance": 1, "t": t + 10.5, "why": "end"}],
                 "limit_reads": [{"label": "before", "t": t - 0.5, "ok": True, "returncode": 0},
                                 {"label": "after", "t": t + 11.0, "ok": True, "returncode": 0}],
                 "settling": None, "settlings": [], "settling_crashes": []}
        (d / "k" / f"{BASE}__rep0.json").write_text(json.dumps(kside))
        for k in range(int(SLOT * 10)):
            field.append((t + k / 10, 400.0))
        for k in range(int(SLOT)):
            state.append((t + k, K2.REF, 2))
        return t + SLOT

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
        # depth 1's counter reads 1.5 tolerances high at 350 W in two passes of four: two passes left,
        # enough for an interval and short of the three a comparison needs
        bad = {(N1, 350, p) for p in (1, 2)}
        r = KRun(ratio=lambda arm, lim, p: math.exp(1.5 * tol) if (arm, lim, p) in bad else 1.0).read()
        x = r["cs"][("q1", N1, BASE, 350)]
        self.assertEqual(x["energy"]["counter"]["n"], 2)
        self.assertIsNotNone(x["energy"]["counter"]["m"])
        self.assertFalse(x["energy"]["counter"]["judged"])
        self.assertIsNone(x["verdict_energy"])
        self.assertEqual(x["verdict_rate"], "higher")          # its rates still count
        self.assertEqual(sum(1 for (a, b), v in r["rd"].ratio.items() if abs(v) > tol), 2)
        self.assertIn("The windows at 350 W differ by more than the tolerance in passes 1, 2: the next step is a "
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


    def test_question_2_undecided_gives_the_registered_reason(self):
        out = [{"judged": True}, {"judged": False, "gone": [f"t{i}" for i in range(K2.MAX_OUT + 1)]}]
        self.assertEqual(KR.not_judged(out), "more than 10 prompts left out (11)")
        both = [{"judged": False, "gone": [f"g{i}" for i in range(6)], "short": [f"s{i}" for i in range(6)]}]
        self.assertEqual(KR.not_judged(both), "more than 10 prompts left out or short of passes (6 left out, 6 "
                                              "short of 3 passes)")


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

    def test_it_reads_the_interval_not_the_estimate(self):
        # a drift of 0.9 %: the estimate lies inside 0.99 to 1.01, its upper bound does not
        r = KRun(rate=lambda arm, lim, p, tag, rng: default_rate(arm, lim, p, tag, rng)
                 + (0.009 if (arm == N2 and p == K2.PASSES and lim == 420) else 0.0)).read()
        e = r["kn"][N2]
        self.assertLess(e["m"], math.log(1 + K2.EQUIV))
        self.assertGreater(e["hi"], math.log(1 + K2.EQUIV))
        self.assertFalse(e["holds"])
        self.assertEqual(r["kn_s"], "fails")


    def test_a_drift_down_fails_it_too(self):
        r = KRun(rate=lambda arm, lim, p, tag, rng: default_rate(arm, lim, p, tag, rng)
                 - (0.02 if (arm == N1 and p == K2.PASSES and lim == 420) else 0.0)).read()
        e = r["kn"][N1]
        self.assertLess(e["lo"], math.log(1 - K2.EQUIV))
        self.assertGreater(e["hi"], math.log(1 - K2.EQUIV) - 0.05)
        self.assertFalse(e["holds"])
        self.assertEqual(r["kn_s"], "fails")
        for lim in K2.CAPPED:
            self.assertIsNone(r["cs"][("q3", N1, N1, lim)]["verdict_rate"])
            self.assertEqual(r["cs"][("q3", N1, N1, lim)]["no_verdict"], "the known negative fails")


class TheLeftOutPrompts(unittest.TestCase):
    """The 32-token rule: a prompt whose counted request generated fewer than 32 tokens is out of
    every comparison. Eleven out: no rate comparison is judged, question 2 is undecided for that
    reason, the known negative is not judged and prediction 1 is not scored. Ten out: all as usual."""

    @staticmethod
    def short_run(n: int) -> dict:
        run = KRun()
        b = KR.block_of(350, 2)
        for tag in ORDER[:n]:
            run.edits[(N1, b, tag)] = {
                "predicted_n": 20, "finish_reason": "stop",
                "timings": {"prompt_n": 100, "prompt_ms": 50.0, "predicted_n": 20, "draft_n": 40,
                            "draft_n_accepted": 20},
                "usage": {"prompt_tokens": 100, "completion_tokens": 20}}
        return run.read()

    def test_eleven_out_and_ten_out(self):
        r = self.short_run(K2.MAX_OUT + 1)
        self.assertEqual(len(r["rd"].out), K2.MAX_OUT + 1)
        self.assertFalse(any(x["rate"]["judged"] for x in r["cs"].values()))
        self.assertEqual(r["ch"][350]["rate"], None)
        self.assertEqual(r["ch"][350]["rate_why"], "more than 10 prompts left out (11)")
        self.assertEqual(r["kn_s"], "not judged")
        self.assertEqual({e["n"] for e in r["kn"].values()}, {len(ORDER) - K2.MAX_OUT - 1})
        got = KR.score(KR.registered_predictions(), r["kn"], r["kn_s"], KR.text_same(r["rd"]), r["rd"].ratio,
                       r["cs"], r["ch"], r["bd"], False, [])
        self.assertEqual(got[0], (1, "not scored", "the known negative not judged"))
        r = self.short_run(K2.MAX_OUT)
        self.assertEqual(len(r["rd"].out), K2.MAX_OUT)
        self.assertTrue(all(x["rate"]["judged"] for x in r["cs"].values()))
        self.assertEqual(r["kn_s"], "holds")
        self.assertIsNotNone(r["ch"][350]["rate"])


class TheCrashRuleByHand(unittest.TestCase):
    """The crash rule on attempts written out: no speculation's own crashes offset a depth's, and the
    weight is prompt tokens, not requests."""

    D_CRASH = {"kernel_log_read": True, "xid_codes": [109], "n4_checkpoint": True}

    def attempts(self, own: int, base: int, own_tokens: int = 100) -> list[dict]:
        """100 requests an arm at 280 W, `own` of depth 3's and `base` of no speculation's crashed;
        each of depth 3's sent `own_tokens` prompt tokens, each of no speculation's 100."""
        b = KR.block_of(280, 1)
        out = []
        for arm, k, tok in ((N3, own, own_tokens), (BASE, base, 100)):
            out += [{"arm": arm, "block": b, "tokens": tok, "crash": dict(self.D_CRASH) if i < k else None}
                    for i in range(100)]
        return out

    def test_no_speculations_crashes_offset_a_depths(self):
        self.assertEqual(KR.M.crash_counts_as(self.D_CRASH, N3), "D")
        x = KR.crash_rule(self.attempts(12, 12))[(N3, 280)]
        self.assertEqual((x["own"], x["base"]), (12, 12))
        # P(X >= 12) for X ~ Binomial(24, 1/2): (1 + C(24, 12) / 2 ** 24) / 2
        self.assertAlmostEqual(x["p"], (1 + math.comb(24, 12) / 2 ** 24) / 2)
        self.assertFalse(x["failing"])
        x = KR.crash_rule(self.attempts(12, 0))[(N3, 280)]
        self.assertTrue(x["failing"])

    def test_the_weight_is_prompt_tokens(self):
        x = KR.crash_rule(self.attempts(5, 0))[(N3, 280)]
        self.assertAlmostEqual(x["p"], 0.5 ** 5)
        self.assertTrue(x["failing"])
        # the same five crashes with twice the tokens sent: (2 / 3) ** 5, about 0.13
        x = KR.crash_rule(self.attempts(5, 0, own_tokens=200))[(N3, 280)]
        self.assertAlmostEqual(x["p"], (2 / 3) ** 5)
        self.assertFalse(x["failing"])


class TheRequestsCount(unittest.TestCase):
    """A window has an energy figure only when every request of its arm-run counted at its first
    attempt: one request answered but not counted (a degraded draft) takes the figure away, and the
    other 99 requests' rates still count."""

    def test_one_uncounted_request_takes_the_figure_and_not_the_rates(self):
        run = KRun()
        b = KR.block_of(350, 2)
        run.edits[(N1, b, ORDER[5])] = {"degrade_lines": 1}
        r = run.read()
        self.assertNotIn((N1, b), r["rd"].fig)
        self.assertEqual(len(r["rd"].fig), 79)
        w = next(w for w in r["wins"] if w["dir"] == KR.block_dir(b) and w["arm"] == N1)
        self.assertFalse(w["energy"])
        self.assertIn("1 of its requests did not count at their first attempt (100 attempts)", w["why"])
        self.assertIsNone(r["rd"].lr(N1, b, ORDER[5]))
        self.assertEqual(sum(r["rd"].lr(N1, b, t) is not None for t in ORDER), 99)
        self.assertIn((KR.block_dir(b), N1, w["why"]), KR.without_figure(r["wins"]))
        clean_r = clean()
        self.assertEqual(set(clean_r["rd"].fig) - set(r["rd"].fig), {(N1, b)})


class TheMarksField(unittest.TestCase):
    """Field 186 around a mark: a 3 s hole around a window's or a floor's first mark (its own field
    sample gone with it) leaves no figure, though the integral's ends, interpolated inside the hole,
    are 0.1 s from the next read; and a counter read with no field-186 sample beside it leaves none."""

    @classmethod
    def setUpClass(cls):
        cls.b = KR.schedule()[2][0]
        cls.arm = KR.schedule()[2][3][1]
        cls.lab = f"{KR.block_dir(cls.b)}__{cls.arm}__rep0__start"

    def window(self, r):
        return next(w for w in r["wins"] if w["dir"] == KR.block_dir(self.b) and w["arm"] == self.arm)

    def test_a_hole_around_a_mark(self):
        run = KRun()
        run.holes = {self.lab, "floor2__start"}
        r = run.read()
        w = self.window(r)
        self.assertFalse(w["energy"])
        self.assertIn("field 186 has a gap of 3.1 s in the window, over 0.25 s", w["why"])
        self.assertAlmostEqual(w["field_gap_s"], 3.1, places=5)
        self.assertNotIn((self.arm, self.b), r["rd"].fig)
        fl = KR.floors(r["data"]["sampler"], "floor1: at P8\nfloor2: at P8\n")
        self.assertIsNone(fl[2][0])
        self.assertEqual(fl[2][1], ["field 186 has a gap of 3.1 s, over 0.25 s"])
        self.assertEqual(fl[1][1], [])

    def test_no_field_sample_beside_a_counter_read(self):
        run = KRun()
        run.no_field = {self.lab, "floor1__end"}
        r = run.read()
        w = self.window(r)
        self.assertFalse(w["energy"])
        self.assertEqual(w["why"], ["the counter at the start mark was not read beside a field-186 sample"])
        fl = KR.floors(r["data"]["sampler"], "floor1: at P8\nfloor2: at P8\n")
        self.assertEqual(fl[1], (None, ["a mark's counter was not read beside a field-186 sample"]))
        self.assertEqual(fl[2][1], [])
        self.assertTrue(KR.beside_field({"field_mw": 300000.0, "field_t_mid": 9.95, "t_before": 10.0}))
        self.assertFalse(KR.beside_field({"field_mw": 300000.0, "field_t_mid": 9.85, "t_before": 10.0}))
        self.assertFalse(KR.beside_field({"field_mw": 300000.0, "field_t_mid": 10.0, "t_before": 10.0}))


class TheOtherWindows(unittest.TestCase):
    """The warm-up's window (built by KRun) and a retry's are not a block's: a retry's few requests'
    energy would stand for the block's arm-run, divided by its 100 requests' tokens."""

    def test_they_are_not_read(self):
        r = clean()
        warm = [w for w in r["wins"] if w["dir"] == "warmup"]
        self.assertEqual(len(warm), 1)
        b = KR.block_of(280, 3)
        own = next(w for w in r["wins"] if w["dir"] == KR.block_dir(b) and w["arm"] == N1)
        retry = dict(copy.deepcopy(own), dir=f"retry_{N1}_rep{b}", counter_j=own["counter_j"] * 3,
                     field_j=own["field_j"] * 3, why=[], energy=True)
        wins = copy.deepcopy(r["wins"]) + [retry]
        rd = KR.Reading(r["data"], wins)
        self.assertEqual(rd.fig, r["rd"].fig)
        self.assertEqual(rd.ratio, r["rd"].ratio)
        self.assertEqual(KR.over_limit(wins), [])
        self.assertEqual(KR.without_figure(wins), [])
        self.assertFalse(KR.block_window(warm[0]))
        self.assertTrue(KR.block_window(own))


class TheFloors(unittest.TestCase):
    """A floor counts at P8 alone, with both marks confirmed and read once without error, no gap in
    field 186 and every 1 s row at P8; otherwise it is described with its reasons."""

    def floors(self, text=None, smp=None):
        r = clean()
        return KR.floors(smp or r["data"]["sampler"], text if text is not None else "floor1: at P8\nfloor2: at P8\n")

    def test_each_condition(self):
        self.assertEqual({k: (round(v, 6), w) for k, (v, w) in self.floors().items()}, {1: (32.0, []), 2: (32.0, [])})
        fl = self.floors("floor1: not at P8 within the wait\nfloor2: at P8\n")
        self.assertEqual(fl[1], (None, ["the card was not recorded at P8"]))
        self.assertIsNotNone(fl[2][0])
        fl = self.floors("floor1: at P8\nfloor2: at P8\nfloor2__end: not confirmed\n")
        self.assertEqual(fl[2], (None, ["a mark was not confirmed"]))
        smp = copy.deepcopy(clean()["data"]["sampler"])
        smp["marks"]["floor1__start"][0]["error"] = "NVML_ERROR_UNKNOWN"
        self.assertEqual(self.floors(smp=smp)[1], (None, ["a mark was not read once without error"]))
        smp = copy.deepcopy(clean()["data"]["sampler"])
        lo = smp["marks"]["floor2__start"][0]["t_after"]
        smp["field"] = [f for f in smp["field"] if not lo + 5 <= f[0] <= lo + 6]
        self.assertEqual(self.floors(smp=smp)[2][0], None)
        self.assertIn("field 186 has a gap", self.floors(smp=smp)[2][1][0])
        smp = copy.deepcopy(clean()["data"]["sampler"])
        lo = smp["marks"]["floor1__start"][0]["t_after"]
        for s in smp["state"]:
            if lo + 3 <= s["t"] <= lo + 4:
                s["pstate"] = 2.0
        self.assertEqual(self.floors(smp=smp)[1], (None, ["its 1 s rows do not all give P-state 8"]))


class TheRequestWindows(unittest.TestCase):
    def test_the_field_reads_as_nvml_energy_reads_does(self):
        smp = clean()["data"]["sampler"]
        f = KR.Field(smp["field"])
        pts = [(t, w) for t, w, _, _ in smp["field"]]
        # the third window runs from the floor's 32 W into the warm-up's 400 W
        for t0, t1 in ((1040.03, 1040.09), (1100.0, 1112.5), (1033.5, 1034.5), (900.0, 1001.0),
                       (1200.11, 1200.11 + 0.05)):
            self.assertEqual(f.trapezoid(t0, t1), KR.P.trapezoid(pts, t0, t1))

    def test_a_gap_in_field_186_leaves_a_request_out(self):
        r = clean()
        per = KR.request_energies(r["data"], r["data"]["sampler"])
        b = KR.block_of(350, 1)
        rec_dir = Path(r["data"]["records"][("sq1", N2, b)]["_dir"])
        t0 = json.loads((rec_dir / "k" / f"{N2}__rep0.json").read_text())["starts"][0]["t"]
        smp = dict(r["data"]["sampler"])
        smp["field"] = [f for f in smp["field"] if not t0 + 3 <= f[0] <= t0 + 6]
        holed = KR.request_energies(r["data"], smp)
        lost = {k for k in per if k not in holed}
        self.assertTrue(lost)
        self.assertEqual({(a, bb) for a, bb, _ in lost}, {(N2, b)})
        self.assertLess(len(lost), 100)

    def test_less_the_floor_and_the_decode_windows_power(self):
        r = clean()
        per = KR.request_energies(r["data"], r["data"]["sampler"])
        key = next(k for k in sorted(per) if k[0] == N1 and KR.limit_of(k[1]) == 350)
        e, span, n = per[key]
        # the request's power: the arm-run's, within the slope's 6 % either way
        self.assertAlmostEqual(e / span, 0.992 * 350, delta=0.06 * 0.992 * 350)
        # its window moved 0.5 s later reads SLOPE * 0.5 more of the power, on average over the requests
        later = KR.request_energy(KR.request_energies(r["data"], r["data"]["sampler"], KR.F186_SHIFT))
        earlier = KR.request_energy(KR.request_energies(r["data"], r["data"]["sampler"], -KR.F186_SHIFT))
        raw0 = KR.request_energy(per)
        for k in ((N1, 350), (BASE, 420)):
            self.assertAlmostEqual(later[k] / raw0[k] - 1, SLOPE * 0.5, delta=0.0005)
            self.assertAlmostEqual(1 - earlier[k] / raw0[k], SLOPE * 0.5, delta=0.0005)
        raw, less = KR.request_energy(per), KR.request_energy(per, 32.0)
        vals = [(e - 32.0 * s) / n for k, (e, s, n) in per.items() if k[0] == N1 and KR.limit_of(k[1]) == 350]
        self.assertAlmostEqual(less[(N1, 350)], sum(vals) / len(vals))
        self.assertLess(less[(N1, 350)], raw[(N1, 350)])
        dh = KR.decode_heat(r["data"], r["data"]["sampler"])
        self.assertAlmostEqual(dh[(N1, 350)]["power_w"], 0.992 * 350, delta=3.0)
        self.assertAlmostEqual(dh[(BASE, 420)]["power_w"], 340.0, delta=3.0)


class TheNearRules(unittest.TestCase):
    """Phase A's rule from both sides, in one run. Passes 1 and 4 are moved one way and 2 and 3 the
    other, so that bounds are wide and the known negative (block 20 over block 1) holds.

    - Question 2 on the rate: depth 2's rate over depth 3's is 0.99 at 420 and 350 W (near), 0.979
      at 280 and 250 W (the estimate past 0.98, its one-sided 97.5 % bound not: near), 0.9635 at
      220 W (its 97.5 % bound below 0.98: far; a two-sided 97.5 % bound would be above it), each
      0.8 % either way by pass.
    - Question 2 on the energy at 350 W: depth 2 the least, depth 1 2.5 % above it, 2 % either way
      by pass (its lower bound below 1 / 0.98: near, so depth 1), depth 3 10 % above (far).
    - Question 3's limit of least energy: depth 1's energy at 250 W 4 % above 220 W's, 2 % either
      way by pass, past 1 / 0.98 as an estimate and not as a bound, so 250 W, the higher near limit;
      depth 2's 7.7 % above, its one-sided 98.75 % bound past 1 / 0.98 (a looser level would not
      be), so 220 W.
    - The trade-off: no speculation at 350 W draws 10 % less than at 420 W, and its rate is 0.982
      of 420 W's, 0.8 % either way by pass: energy shown lower, the rate's estimate within 2 % and
      its lower bound not, so no trade-off."""

    R = {420: 0.99, 350: 0.99, 280: 0.979, 250: 0.979, 220: 0.9635}

    @classmethod
    def setUpClass(cls):
        def swing(p, x):
            return x if p in (1, 4) else -x

        def rate(arm, lim, p, tag, rng):
            if arm == N2:
                return default_rate(N3, lim, p, tag, rng) + math.log(cls.R[lim]) + swing(p, 0.008)
            if arm == BASE and lim == 350:
                return default_rate(BASE, 420, p, tag, rng) + math.log(0.982) + swing(p, 0.008)
            return default_rate(arm, lim, p, tag, rng)

        def watts(arm, lim, p, rng):
            if arm in (N1, N2) and lim in (220, 250):
                up = 1.04 if arm == N1 else 1.077
                return 0.992 * 220 * (up * (1 + swing(p, 0.02)) if lim == 250 else 1.0)
            if lim == 350 and arm != BASE:
                return 0.992 * 350 * {N2: 1.0, N1: 1.025 * (1 + swing(p, 0.02)), N3: 1.10}[arm]
            if arm == BASE and lim == 350:
                return 0.9 * default_watts(BASE, 420, p, rng)
            return default_watts(arm, lim, p, rng)
        cls.r = KRun(rate=rate, watts=watts).read()

    def test_question_2_near_and_far(self):
        ch = self.r["ch"]
        self.assertEqual(self.r["kn_s"], "holds")
        self.assertEqual({lim: ch[lim]["rate"] for lim in K2.LIMITS},
                         {420: N2, 350: N2, 280: N2, 250: N2, 220: N3})

    def test_question_2_on_the_energy_takes_the_smallest_near_depth(self):
        rd = self.r["rd"]
        lv = KR.G.one_sided(K2.Q2_ONE_SIDED)
        x = rd.energy_ratio(N1, 350, N2, 350, lv, "counter")
        self.assertGreater(x["m"], -math.log(K2.NEAR))
        self.assertLess(x["lo"], -math.log(K2.NEAR))
        self.assertEqual(self.r["ch"][350]["energy"], N1)

    def test_question_3_least_energy_takes_the_higher_near_limit(self):
        e = self.r["cs"][("q3", N1, N1, 250)]["energy"]["counter"]
        x = self.r["rd"].energy_ratio(N1, 250, N1, 220, G1S, "counter")
        self.assertGreater(x["m"], -math.log(K2.NEAR))
        self.assertLess(x["lo"], -math.log(K2.NEAR))
        self.assertIsNotNone(e["m"])
        self.assertEqual(self.r["bd"][N1]["least"], 250)
        y = self.r["rd"].energy_ratio(N2, 250, N2, 220, G1S, "counter")
        self.assertGreater(y["lo"], -math.log(K2.NEAR))
        self.assertEqual(self.r["bd"][N2]["least"], 220)

    def test_a_trade_off_needs_the_rates_bound(self):
        x = self.r["cs"][("q3", BASE, BASE, 350)]
        self.assertEqual(x["verdict_energy"], "lower")
        self.assertGreater(x["rate"]["m"], math.log(K2.NEAR))
        self.assertLess(x["rate"]["lo"], math.log(K2.NEAR))
        self.assertNotIn((BASE, 350), KR.trade_offs(self.r["cs"]))


G1S = KR.G.one_sided(K2.Q3_ONE_SIDED)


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
    """Every gate, each on one built run read once: an env.txt line changed, a file added or taken
    away, the control's commit check given a problem, the run under a pilot directory. Each case is
    checked against the unchanged run, which passes."""

    @classmethod
    def setUpClass(cls):
        cls.krun = KRun()
        cls.krun.build()
        cls.env = (cls.krun.dir / "env.txt").read_text()
        with mock.patch.object(KR.G, "pilot_commit_problems", lambda pilot, head, repo=None: []):
            cls.data = KR.load(cls.krun.dir)

    def setUp(self):
        self.made = []

    def tearDown(self):
        (self.krun.dir / "env.txt").write_text(self.env)
        for f in reversed(self.made):
            if f.is_dir():
                shutil.rmtree(f)
            elif f.exists():
                f.unlink()

    def gates_of(self, run_dir: Path | None = None, problems: tuple = ()) -> tuple[list, list]:
        data = dict(self.data, material=[])
        with mock.patch.object(KR.G, "pilot_commit_problems", lambda pilot, head, repo=None: list(problems)):
            return KR.gates(run_dir or self.krun.dir, data), data["material"]

    def gates_with(self, old: str, new: str) -> tuple[list, list]:
        self.assertEqual(self.env.count(old), 1, old)
        (self.krun.dir / "env.txt").write_text(self.env.replace(old, new))
        return self.gates_of()

    def test_the_unchanged_run_passes(self):
        self.assertEqual(self.gates_of(), ([], []))

    def test_each_line_is_a_gate(self):
        sha = "ab" * 20
        for old, new, words, material in (
                ("pilot: 0 ", "pilot: 1 ", "does not record a run that is not a pilot", False),
                ("run: k1 ", "run: load-k1 ", "names run 'load-k1', not k1", False),
                (f"run commit {sha}", f"run commit {'cd' * 20}", "control was required at commit", False),
                ("positive control: pass", "positive control: fail", "records no passing control", False),
                ("--limit 420\n", "--limit 350\n", "does not record the offsets zeroed", False),
                ("offsets_zeroed: yes ", "offsets_zeroed: no ", "does not record the offsets zeroed", False),
                ("new model file: ", "new model files: ", "the new file", True),
                ("model check: checked: 2 files, 2 distinct", "model check: checked: 1 files", "the new file", True),
                ("status: clean", "status: 1 modified", "the #33778 clone at the record's tree", True)):
            with self.subTest(old=old):
                why, mat = self.gates_with(old, new)
                self.assertTrue(any(words in w for w in why), why)
                self.assertEqual(bool(mat), material, mat)

    def test_the_pilots_commit_problems_are_gates(self):
        why, _ = self.gates_of(problems=("the pilot's commit is not an ancestor of the run's",))
        self.assertEqual(why, ["env.txt's control: the pilot's commit is not an ancestor of the run's"])

    def test_a_run_under_a_pilot_directory_gives_no_verdicts(self):
        words = "env.txt does not record a run that is not a pilot"
        for parent, said in (("pilot", True), ("other", False)):
            d = self.krun.t / "results" / parent / "k1_20261220_000000"
            d.mkdir(parents=True)
            self.made.append(d.parent)
            for f in ("env.txt", "RUN_COMPLETE", "gpu_state_after.txt"):
                shutil.copy(self.krun.dir / f, d / f)
            why, _ = self.gates_of(d)
            self.assertEqual(words in why, said, why)

    def test_the_runs_files_are_gates(self):
        for f, words in (("STOPPED.txt", "the run has STOPPED.txt"),
                         ("OFFSETS_NOT_RESTORED", "the run has OFFSETS_NOT_RESTORED"),
                         ("POWER_NOT_RESTORED", "the run has POWER_NOT_RESTORED")):
            with self.subTest(f=f):
                (self.krun.dir / f).write_text("x\n")
                self.made.append(self.krun.dir / f)
                self.assertEqual(self.gates_of()[0], [words])
                (self.krun.dir / f).unlink()
        for f in ("HANG.json", "DRIVER_GONE.json", "LOAD_STOPPED.json", "LIMIT_CHANGED.json"):
            with self.subTest(f=f):
                p = self.krun.dir / "b07" / f
                p.write_text("{}\n")
                self.made.append(p)
                self.assertEqual(self.gates_of()[0], [f"b07 has {f}"])
                p.unlink()
        after = self.krun.dir / "gpu_state_after.txt"
        kept = after.read_text()
        after.unlink()
        try:
            self.assertEqual(self.gates_of()[0], ["the clock-state check at the end of the run is not recorded"])
        finally:
            after.write_text(kept)
        self.assertEqual(self.gates_of(), ([], []))

    def test_a_missing_block_directory_is_a_gate(self):
        d = self.krun.dir / "b07"
        d.rename(self.krun.dir / "b07.gone")
        try:
            self.assertEqual(self.gates_of()[0], ["the run has no directory for b07"])
        finally:
            (self.krun.dir / "b07.gone").rename(d)
        self.assertEqual(self.gates_of(), ([], []))


class TheReadingFails(unittest.TestCase):
    def test_a_failed_reading_exits_3_with_nothing_on_stdout(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch.object(KR, "load", side_effect=KeyError("rows")):
            rc = KR.main([str(TG.scratch())])
        self.assertEqual(rc, KR.CRASHED)
        self.assertEqual(KR.CRASHED, 3)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("KeyError", err.getvalue())

    def test_the_crash_rules_threshold_is_phase_gs(self):
        self.assertEqual(K2.CRASH_P, KR.G.CRASH_P)
        self.assertEqual(KR.CRASH_P, KR.G.CRASH_P)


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
        # with no pair in which both requests counted, prediction 2 is not scored, not missed
        none = {k: (0, 0) for k in texts}
        got2 = {n: s for n, s, _ in KR.score(preds, r["kn"], r["kn_s"], none, r["rd"].ratio, r["cs"], r["ch"],
                                             r["bd"], False, [])}
        self.assertEqual(got2[2], "not scored")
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
