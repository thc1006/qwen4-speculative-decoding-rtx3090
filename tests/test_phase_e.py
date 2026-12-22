"""Phase E: truncating MTP drafts with p_min (PREREGISTRATION.md, Phase E).

The runner's truncated arms and their one p_min flag, the recorded argv of
every earlier phase unchanged, the load pilot's counts, the positive control
(bench/e_control.py), the e1 reading (analysis/d_report.py) and the driver's
e1 and load-e1 modes under the stub kit of tests/test_phase_d.py.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
from tests import test_phase_d as TD  # noqa: E402
from tests.descent import Adopted  # noqa: E402

RUNNER = ROOT / "bench" / "retest_runner.py"
CONTROL = ROOT / "bench" / "e_control.py"
E_ARMS = D.RUNS["e1"]["arms"]
MTP = [a for a in E_ARMS if D.is_mtp(a)]
_SCRATCH: list[str] = []


def scratch() -> str:
    d = tempfile.mkdtemp(prefix="qwen4-test-")
    _SCRATCH.append(d)
    return d


def tearDownModule():
    import shutil
    for d in _SCRATCH:
        shutil.rmtree(d, ignore_errors=True)
    _SCRATCH.clear()
    # the stub kit's own scratch, made through tests/test_phase_d.py
    TD.tearDownModule()


def runner(**env):
    return TD.load(**{**TD.DRIVER_ENV, **env})


def section(name: str) -> str:
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    return text[text.index(f"\n## {name}"):]


def control_module():
    spec = importlib.util.spec_from_file_location("e_control_under_test", CONTROL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------- the runner --
class TheTruncatedArms(unittest.TestCase):

    def test_the_registered_arms_and_values(self):
        text = " ".join(section("Phase E").split())
        self.assertIn("Ten arms, one Williams square of ten blocks, seed 20261213: no speculation twice (baseline "
                      "and baseline-b); MTP without truncation at depths 1 and 2 (`spec-mtpe-n1`, `spec-mtpe-n2`); "
                      "and MTP at depths 2, 4 and 8 with p_min 0.3 and with p_min 0.75", text)
        self.assertIn("The untruncated arms keep Phase A's `--spec-draft-p-min 0`.", text)
        self.assertIn("`n_max=<depth>, n_min=1` with `p_min=0.30`, `0.75` or `0.00` as its arm sets, and "
                      "`backend_sampling=1`", text)
        m = runner()
        for n in (2, 4, 8):
            for tag, val, logged in (("p30", "0.3", 0.3), ("p75", "0.75", 0.75)):
                a = f"spec-mtpe-n{n}-{tag}"
                self.assertEqual(m.ARMS[a], ["--spec-draft-n-max", str(n), "--spec-draft-n-min", "1",
                                             "--spec-type", "draft-mtp", "--spec-draft-p-min", val])
                self.assertEqual(D.flags_of(a), m.ARMS[a])
                self.assertEqual(D.PARAMS[a], {"n_max": n, "n_min": 1, "p_min": logged})
        for n in (1, 2):
            self.assertNotIn("--spec-draft-p-min", m.ARMS[f"spec-mtpe-n{n}"])
            self.assertEqual(D.PARAMS[f"spec-mtpe-n{n}"], {"n_max": n, "n_min": 1, "p_min": 0})
        self.assertNotIn("spec-mtpe-n1-p75", m.ARMS)
        # the log's p_min=0.30 and the registered 0.3 are one value
        self.assertEqual(D._num("0.30"), D.PARAMS["spec-mtpe-n2-p30"]["p_min"])

    def test_every_server_gets_the_flag_once_with_its_value(self):
        m = runner()
        for arm in MTP:
            try:
                cmd = m.arm_server_cmd(arm)
            except ValueError as e:
                self.fail(f"{arm}: {e}")
            self.assertEqual(cmd.count("--spec-draft-p-min"), 1, arm)
            want = {"p30": "0.3", "p75": "0.75"}.get(arm.rsplit("-", 1)[1], "0")
            self.assertEqual(cmd[cmd.index("--spec-draft-p-min") + 1], want, arm)
            self.assertEqual(m.repeated_flags(cmd), [], arm)
            self.assertEqual(TD.argv(m, arm), cmd, arm)

    def test_truncated_and_untruncated_differ_in_that_value_alone(self):
        m = runner()
        a = m.arm_server_cmd("spec-mtpe-n2")
        for tag, val in (("p30", "0.3"), ("p75", "0.75")):
            b = m.arm_server_cmd(f"spec-mtpe-n2-{tag}")
            self.assertEqual(len(a), len(b))
            diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
            self.assertEqual(len(diff), 1)
            self.assertEqual((a[diff[0] - 1], a[diff[0]], b[diff[0]]), ("--spec-draft-p-min", "0", val))

    def test_the_report_requires_the_argv_the_runner_builds(self):
        m = runner()
        man = {"server_bin": m.SERVER, "target": m.TARGET, "draft": None}
        for arm in E_ARMS:
            self.assertEqual(m.arm_server_cmd(arm), D.argv_of(man, arm), arm)
            self.assertEqual(D.argv_of(man, arm).count("--spec-draft-p-min"), 1, arm)

    def test_the_argv_check_passes_for_e1_from_the_drivers_environment(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("BENCH_", "MODEL_", "LLAMA_"))}
        env.update(TD.DRIVER_ENV, LLAMA_SERVER_BIN="/x/llama-server", MODEL_TARGET="/m/t.gguf",
                   PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, str(ROOT / "bench" / "d_argv_check.py"), ",".join(E_ARMS)],
                           env=env, capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("10 arms, 0 differences", p.stdout)

    def test_without_a_common_p_min_the_arm_brings_its_own_once(self):
        m = runner(BENCH_SERVER_EXTRA="-cram 0")
        cmd = m.arm_server_cmd("spec-mtpe-n4-p30")
        self.assertEqual(cmd.count("--spec-draft-p-min"), 1)
        self.assertEqual(cmd[-2:], ["--spec-draft-p-min", "0.3"])
        self.assertNotIn("--spec-draft-p-min", m.arm_server_cmd("spec-mtpe-n4"))

    def test_a_flag_in_both_the_arm_and_the_common_flags_is_refused(self):
        m = runner()
        with mock.patch.dict(m.ARMS, {"x-arm": ["--no-cache-prompt"]}):
            self.assertTrue(any("x-arm sets --no-cache-prompt" in p for p in m.arm_problems(["x-arm"])))
            with self.assertRaises(ValueError) as cm:
                m.arm_server_cmd("x-arm")
        self.assertIn("--no-cache-prompt", str(cm.exception))
        self.assertEqual(m.arm_problems(E_ARMS), [])

    def test_repeated_flags_reads_only_the_servers_argv(self):
        m = runner()
        # taskset's -c and the server's own -c are different programs' flags
        self.assertEqual(m.repeated_flags(["taskset", "-c", "0-7", m.SERVER, "-c", "16384", "-x", "-1", "-1"]), [])
        self.assertEqual(m.repeated_flags([m.SERVER, "--a", "1", "--a", "2"]), ["--a"])


class TheRecordedArgvAreUnchanged(unittest.TestCase):
    """Every recorded arm-run of Phase A, A2 and D, and both pilots, rebuilt
    from its own manifest by the runner as it is now: byte for byte the argv
    its server ran with."""

    RUNS = {"a_20261205_144004": 42, "a2_20261206_172812": 44, "d1_20261206_191559": 78,
            "d2_20261206_230950": 80, "d3_20261207_020901": 78, "pilot/dload_20261206_190629": 13,
            "pilot/a_20261205_142330": 3}

    @staticmethod
    def env_of(man, argv):
        e = {"LLAMA_SERVER_BIN": man["server_bin"], "MODEL_TARGET": man["target"],
             "BENCH_THREADS": str(man["threads"]), "BENCH_PIN_CPUS": man["pin_cpus"] or "",
             "BENCH_SERVER_EXTRA": shlex.join(man["server_extra"]), "BENCH_CTX": str(man["ctx"]),
             "BENCH_ENGRAM": man["engram"], "BENCH_FLAVOR": man["flavor"],
             "BENCH_PIN_SLOTS": "on" if man["pin_slots"] else "off",
             "BENCH_CONCURRENCY": str(man["concurrency"]), "BENCH_LOG_VERBOSITY": man["log_args"][1],
             "BENCH_PORT": argv[argv.index("--port") + 1], "BENCH_GPU": "0"}
        if man.get("draft"):
            e["MODEL_DRAFT"] = man["draft"]
        if man.get("hardcap_suffix"):
            e["BENCH_HARDCAP_SUFFIX"] = man["hardcap_suffix"]
        return e

    def test_byte_for_byte(self):
        cache, seen = {}, {}
        for name, count in self.RUNS.items():
            files = sorted((ROOT / "results" / name).rglob("*__rep*.json"))
            self.assertEqual(len(files), count, name)
            for f in files:
                rec = json.loads(f.read_text())
                man = json.loads((f.parent / "manifest.json").read_text())
                env = self.env_of(man, rec["argv"])
                key = tuple(sorted(env.items()))
                if key not in cache:
                    cache[key] = TD.load(**env)
                got = cache[key].arm_server_cmd(rec["arm"])
                seen[name] = seen.get(name, 0) + 1
                if got != rec["argv"]:
                    self.fail(f"{f.relative_to(ROOT)}: the runner now builds\n{got}\nand the server ran\n{rec['argv']}")
        self.assertEqual(seen, self.RUNS)


class TheLoadPilotKeepsCounts(unittest.TestCase):

    def test_drafted_accepted_and_generated_per_request_and_nothing_timed(self):
        m = runner(BENCH_LOAD_PILOT="on")
        r = m.load_pilot_row({"tag": "t", "predicted_n": 64, "predicted_ms": 500.0, "wall_ms": 600.0,
                              "t_start": 1.0, "t_end": 1.6, "predicted_per_second": 128.0,
                              "timings": {"predicted_ms": 500.0}, "draft_n": 30, "draft_n_accepted": 12,
                              "finish_reason": "length", "thinking_suppressed": True})
        self.assertEqual((r["predicted_n"], r["draft_n"], r["draft_n_accepted"]), (64, 30, 12))
        for k in m.LOAD_PILOT_ROW:
            self.assertNotRegex(k, r"ms$|_s$|per_second|^t_|wall|time")
        self.assertEqual(set(r), set(m.LOAD_PILOT_ROW) | {"drafted_any"})
        counts = {"log_draft_calls": 40, "log_gen_drafts": 30, "log_drafted": 55, "log_accept_calls": 30,
                  "log_accepted": 20}
        rec = m.load_pilot_record({"arm": "a", "rows": [{"tag": "t", "predicted_n": 64, "draft_n": 30,
                                                         "draft_n_accepted": 12, "predicted_ms": 1.0, **counts}],
                                   "load_pilot": {"peak_mib": 1, "arm_run_s": 61.0}})
        self.assertEqual(rec["rows"][0]["draft_n"], 30)
        self.assertEqual({k: rec["rows"][0].get(k) for k in counts}, counts)
        self.assertNotIn("predicted_ms", rec["rows"][0])

    def test_the_counts_per_request_from_a_phase_a_log(self):
        m = runner()
        d = ROOT / "results" / "a_20261205_144004" / "sq1"
        r = json.loads((d / "spec-mtpe-n2__rep1.json").read_text())
        text = (d / r["server_log"]).read_text(errors="replace")
        c = m.log_request_counts(text, len(r["rows"]), 1)
        self.assertEqual(len(c), len(r["rows"]))
        self.assertEqual([x["log_drafted"] for x in c], [x["draft_n"] for x in r["rows"]])
        self.assertEqual([x["log_accepted"] for x in c], [x["draft_n_accepted"] for x in r["rows"]])
        self.assertTrue(all(x["log_draft_calls"] == x["log_gen_drafts"] == x["log_accept_calls"] for x in c))
        # lines that do not pair with the requests give nothing
        self.assertIsNone(m.log_request_counts(text, len(r["rows"]) - 1, 1))
        self.assertIsNone(m.log_request_counts(text, len(r["rows"]), 0))
        # two warm-ups: the second line is the first request's start
        self.assertEqual(m.log_request_counts(text, len(r["rows"]) - 1, 2), c[1:])

    def test_the_records_rows_carry_their_logs_counts(self):
        """The runner's main loop in a load pilot: each row gets its request's
        counts from the log before the log is scrubbed."""
        m = runner(BENCH_LOAD_PILOT="on")
        out = Path(scratch())
        rows = [{"tag": t_, "predicted_n": pn, "draft_n": dn, "draft_n_accepted": da, "finish_reason": "stop",
                 "thinking_suppressed": False, "n_reasoning_chars": 1, "n_content_chars": 1}
                for t_, pn, dn, da in (("a", 300, 400, 120), ("b", 200, 250, 80))]
        log = TD.mtp_log(rows, 1, 0, 0.25)

        def run_arm(arm, rep):
            (out / "server_logs").mkdir(exist_ok=True)
            (out / "server_logs" / f"{arm}__rep{rep}.log").write_text(log)
            m.TEARDOWN[(arm, rep)] = {"settled": True}
            m.LOAD_FACTS[(arm, rep)] = {"peak_mib": 1, "arm_run_s": 1.0}
            return {"arm": arm, "repeat": rep, "server_pid": 7, "argv": ["x"], "crashed": None,
                    "server_log": f"server_logs/{arm}__rep{rep}.log", "rows": [dict(r) for r in rows]}
        with mock.patch.object(m, "OUT", out), mock.patch.object(m, "run_arm", run_arm), \
                mock.patch.object(m, "REPEATS", 1), mock.patch.object(m, "ORDER_MODE", "cyclic"), \
                mock.patch.object(m, "nvidia_smi", lambda: ""), \
                mock.patch.dict(os.environ, {"BENCH_ARMS": "spec-mtpe-n4-p30"}), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                m.main()
            except SystemExit:
                pass
        rec = json.loads((out / "spec-mtpe-n4-p30__rep0.json").read_text())
        want = m.log_request_counts(log, 2, 1)
        self.assertEqual([{k: r_.get(k) for k in want[0]} for r_ in rec["rows"]], want)
        self.assertEqual([(r_.get("log_draft_calls") or 0) - (r_.get("log_gen_drafts") or 0) for r_ in rec["rows"]],
                         [45, 30])
        self.assertNotIn("dur(b,g,a)", (out / rec["server_log"]).read_text())


# ------------------------------------------------------- the positive control --
# per request: generated, accepted, draft calls, drafts generated, drafted tokens
def default_counts(arm):
    n, cut = D.depth(arm), D.is_truncated(arm)
    out = []
    for gen, steps in ((300, 200), (200, 120)):
        acc = gen - 1 - steps
        if not cut:
            out.append((gen, acc, steps, steps, n * steps))
        else:
            drafts = steps * 4 // 5           # a fifth of the draft calls return no draft
            out.append((gen, acc, steps, drafts, int(MEAN_CUT[n] * drafts)))   # and the rest stop early
    return out


# a truncated arm's drafts average, by depth, in the synthetic pilots
MEAN_CUT = {2: 1.5, 4: 2.5, 8: 3.0}


def write_pilot(d: Path, *, counts=None, server_bin="/x/llama-server", target="/m/t.gguf",
                sha="a" * 40, modified=0, pilot="load-e1", edit=None) -> Path:
    """A Phase E load pilot as bench/run_d.sh and the runner leave it.

    counts: {arm: [(generated, accepted, draft calls, drafts, drafted), (…)]}, two
    requests an arm. edit: {arm: fn(record)} applied before writing."""
    counts = counts or {}
    d.mkdir(parents=True, exist_ok=True)
    (d / "env.txt").write_text(f"date: 2026-12-07T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
                               f"pilot: {pilot}  client cpus: 8-10\ngit: {sha} {modified} modified tracked files\n")
    (d / "RUN_COMPLETE").write_text("2026-12-07\n")
    sub = d / "e1"
    sub.mkdir(exist_ok=True)
    man = {"server_bin": server_bin, "target": target, "draft": None, "load_pilot": True, "think": "on",
           "repeats": 1, "arms": {a: D.flags_of(a) for a in MTP}}
    (sub / "manifest.json").write_text(json.dumps(man))
    (sub / "RUN_COMPLETE.json").write_text("{}")
    for a in MTP:
        rows = [{"tag": f"mt8{i}", "finish_reason": "stop", "predicted_n": g, "thinking_suppressed": False,
                 "n_reasoning_chars": 10, "n_content_chars": 10, "draft_n": dn, "draft_n_accepted": acc,
                 "drafted_any": dn > 0, "log_draft_calls": calls, "log_gen_drafts": drafts, "log_drafted": dn,
                 "log_accept_calls": drafts, "log_accepted": acc}
                for i, (g, acc, calls, drafts, dn) in enumerate(counts.get(a, default_counts(a)))]
        p = D.PARAMS[a]
        rec = {"arm": a, "repeat": 0, "argv": D.argv_of(man, a), "crashed": None, "rows": rows,
               "server_log_facts": {"spec_started": True, "spec_stats_types": ["draft-mtp"],
                                    "spec_params": {"n_max": str(p["n_max"]), "n_min": "1",
                                                    "p_min": f"{p['p_min']:.2f}", "backend_sampling": "1"}}}
        if edit and a in edit:
            edit[a](rec)
        (sub / f"{a}__rep0.json").write_text(json.dumps(rec))
    return d


# the same pilot, written by the stub kit's fake runner into BENCH_OUT
PILOT_WRITER = '''
import json, os, sys
from pathlib import Path
sys.path.insert(0, "analysis")
import d_report as D
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
arms = os.environ["BENCH_ARMS"].split(",")
man = {"server_bin": os.environ["LLAMA_SERVER_BIN"], "target": os.environ["MODEL_TARGET"], "draft": None,
       "load_pilot": os.environ.get("BENCH_LOAD_PILOT") == "on", "think": os.environ.get("BENCH_THINK"),
       "repeats": 1, "arms": {a: D.flags_of(a) for a in arms}}
(out / "manifest.json").write_text(json.dumps(man))
for a in arms:
    n, cut, p = D.depth(a), D.is_truncated(a), D.PARAMS[a]
    rows = []
    for gen, steps in ((300, 200), (200, 120)):
        drafts = steps * 4 // 5 if cut else steps
        dn = int({2: 1.5, 4: 2.5, 8: 3.0}[n] * drafts) if cut else n * steps
        rows.append({"tag": "mt8", "predicted_n": gen, "draft_n": dn, "draft_n_accepted": gen - 1 - steps,
                     "log_draft_calls": steps, "log_gen_drafts": drafts, "log_drafted": dn,
                     "log_accept_calls": drafts, "log_accepted": gen - 1 - steps})
    (out / f"{a}__rep0.json").write_text(json.dumps({
        "arm": a, "repeat": 0, "argv": D.argv_of(man, a), "crashed": None, "rows": rows,
        "server_log_facts": {"spec_started": True, "spec_stats_types": ["draft-mtp"],
                             "spec_params": {"n_max": str(n), "n_min": "1", "p_min": f"{p['p_min']:.2f}",
                                             "backend_sampling": "1"}}}))
(out / "RUN_COMPLETE.json").write_text("{}")
'''


class ThePositiveControl(unittest.TestCase):

    def run_control(self, d: Path):
        return control_module().control(d)

    def test_a_pilot_that_shows_truncation_passes(self):
        v = self.run_control(write_pilot(Path(scratch()) / "eload_x"))
        self.assertEqual(v["verdict"], "pass", v["reasons"])
        self.assertEqual(v["commit"], "a" * 40)
        self.assertEqual(v["modified"], 0)
        self.assertEqual(sorted(v["counts"]), sorted(MTP))
        self.assertEqual(v["counts"]["spec-mtpe-n4-p30"],
                         {"calls": 320, "drafts": 256, "drafted": 640, "generated": 500, "accepted": 178,
                          "steps": 320})

    def test_accepted_and_the_steps_are_the_servers_counts(self):
        def responses_say_nothing(r):
            for x in r["rows"]:
                x["draft_n_accepted"] = 0
        v = self.run_control(write_pilot(Path(scratch()) / "eload_x", edit={"spec-mtpe-n4-p30": responses_say_nothing}))
        self.assertEqual((v["counts"]["spec-mtpe-n4-p30"]["accepted"], v["counts"]["spec-mtpe-n4-p30"]["steps"]),
                         (178, 320))

    def fails(self, why, **kw):
        try:
            v = self.run_control(write_pilot(Path(scratch()) / "eload_x", **kw))
        except Exception as e:                       # noqa: BLE001
            self.fail(f"the control raised instead of failing: {type(e).__name__}: {e}")
        self.assertEqual(v["verdict"], "fail")
        self.assertTrue(any(why in r for r in v["reasons"]), v["reasons"])

    def test_a_truncated_arm_with_no_empty_step_fails(self):
        # as many draft calls as drafts: p_min never cut a draft at its first position
        self.fails("spec-mtpe-n2-p75: 320 draft calls, not more than its 320 drafts",
                   counts={"spec-mtpe-n2-p75": [(300, 99, 200, 200, 300), (200, 79, 120, 120, 180)]})

    def test_a_truncated_arms_drafts_average_below_the_depth_less_0_1_or_0_5_at_8(self):
        # 250 drafts over the two requests: an average at the threshold fails, a token less passes
        for arm, at in (("spec-mtpe-n2-p30", 1.9), ("spec-mtpe-n4-p75", 3.9), ("spec-mtpe-n8-p30", 7.5)):
            dn = round(at * 250)
            self.assertEqual(dn, at * 250)
            self.fails(f"{arm}: drafts average {at:.4f} tokens, not fewer than {at:.4f}",
                       counts={arm: [(300, 99, 200, 150, dn // 2), (200, 79, 120, 100, dn - dn // 2)]})
            v = self.run_control(write_pilot(Path(scratch()) / "eload_y", counts={
                arm: [(300, 99, 200, 150, (dn - 1) // 2), (200, 79, 120, 100, (dn - 1) - (dn - 1) // 2)]}))
            self.assertEqual(v["verdict"], "pass", (arm, v["reasons"]))

    def test_the_registered_cut_margins(self):
        text = " ".join(section("Phase E").split())
        self.assertIn("its drafts average fewer tokens than the depth less 0.1 (less 0.5 at depth 8)", text)
        self.assertEqual({k: float(v) for k, v in control_module().CUT.items()}, {2: 0.1, 4: 0.1, 8: 0.5})

    def test_a_truncated_arm_drafting_under_0_05_a_step_fails(self):
        # 15 tokens over 320 steps is 0.047
        self.fails("spec-mtpe-n4-p75: 15 tokens drafted over 320 steps, fewer than 0.0500 a step",
                   counts={"spec-mtpe-n4-p75": [(300, 99, 200, 6, 9), (200, 79, 120, 4, 6)]})
        v = self.run_control(write_pilot(Path(scratch()) / "eload_y", counts={
            "spec-mtpe-n4-p75": [(300, 99, 200, 6, 10), (200, 79, 120, 4, 6)]}))
        self.assertEqual(v["verdict"], "pass", v["reasons"])        # 16 over 320 is 0.05 exactly

    def test_a_truncated_arm_that_drafted_nothing_fails(self):
        self.fails("spec-mtpe-n8-p75: 0 tokens drafted over 320 steps",
                   counts={"spec-mtpe-n8-p75": [(300, 99, 200, 0, 0), (200, 79, 120, 0, 0)]})

    def test_an_untruncated_arm_with_empty_steps_or_short_drafts_fails(self):
        self.fails("spec-mtpe-n2: 320 draft calls, not equal to its 300 drafts",
                   counts={"spec-mtpe-n2": [(300, 99, 200, 190, 380), (200, 79, 120, 110, 220)]})
        self.fails("spec-mtpe-n2: drafts average 1.9375 tokens, fewer than 1.9500",
                   counts={"spec-mtpe-n2": [(300, 99, 200, 200, 380), (200, 79, 120, 120, 240)]})
        self.fails("spec-mtpe-n1: drafts average 0.9375 tokens, fewer than 0.9500",
                   counts={"spec-mtpe-n1": [(300, 99, 200, 200, 180), (200, 79, 120, 120, 120)]})
        # at the depth less 0.05 exactly it passes: 624 over 320 is 1.95
        v = self.run_control(write_pilot(Path(scratch()) / "eload_y", counts={
            "spec-mtpe-n2": [(300, 99, 200, 200, 390), (200, 79, 120, 120, 234)]}))
        self.assertEqual(v["verdict"], "pass", v["reasons"])

    def test_a_missing_or_crashed_arm_run_fails(self):
        d = write_pilot(Path(scratch()) / "eload_x")
        (d / "e1" / "spec-mtpe-n4-p30__rep0.json").unlink()
        self.assertIn("spec-mtpe-n4-p30: no record", self.run_control(d)["reasons"])
        self.fails("spec-mtpe-n8-p30: crashed", edit={"spec-mtpe-n8-p30": lambda r: r.update(crashed={"error": "x"})})

    def test_the_log_must_show_the_registered_parameters(self):
        def param(arm, **kv):
            return {arm: lambda r: r["server_log_facts"]["spec_params"].update(**kv)}
        self.fails("spec-mtpe-n4-p75: its log shows {'p_min': '0.00'}", edit=param("spec-mtpe-n4-p75", p_min="0.00"))
        self.fails("spec-mtpe-n4-p30: its log shows {'p_min': '0.75'}", edit=param("spec-mtpe-n4-p30", p_min="0.75"))
        self.fails("spec-mtpe-n2: its log shows {'p_min': '0.30'}", edit=param("spec-mtpe-n2", p_min="0.30"))
        self.fails("spec-mtpe-n8-p30: its log shows {'n_max': '4'}", edit=param("spec-mtpe-n8-p30", n_max="4"))
        self.fails("spec-mtpe-n1: its log shows {'n_min': '0'}", edit=param("spec-mtpe-n1", n_min="0"))
        self.fails("spec-mtpe-n2-p75: its log shows {'backend_sampling': '0'}",
                   edit=param("spec-mtpe-n2-p75", backend_sampling="0"))
        self.fails("spec-mtpe-n2-p75: its log shows {'backend_sampling': None}",
                   edit={"spec-mtpe-n2-p75": lambda r: r["server_log_facts"]["spec_params"].pop("backend_sampling")})

    def test_an_argv_with_the_flag_twice_fails(self):
        def twice(r):
            r["argv"] = r["argv"] + ["--spec-draft-p-min", "0.75"]
        self.fails("spec-mtpe-n2-p75: its argv carries --spec-draft-p-min 2 times", edit={"spec-mtpe-n2-p75": twice})
        self.fails("spec-mtpe-n2-p75: its argv is not the registered one", edit={"spec-mtpe-n2-p75": twice})

    def test_speculation_not_started_fails(self):
        self.fails("spec-mtpe-n1: its log does not show draft-mtp starting",
                   edit={"spec-mtpe-n1": lambda r: r["server_log_facts"].update(spec_started=False)})

    def test_one_request_or_a_count_missing_fails(self):
        self.fails("spec-mtpe-n2: not 2 requests", edit={"spec-mtpe-n2": lambda r: r["rows"].pop()})
        for k in ("log_draft_calls", "log_gen_drafts", "log_drafted", "log_accepted", "predicted_n"):
            self.fails("spec-mtpe-n2: not 2 requests", edit={"spec-mtpe-n2": lambda r, k=k: r["rows"][0].pop(k)})
        self.fails("spec-mtpe-n2: not 2 requests",
                   edit={"spec-mtpe-n2": lambda r: r["rows"][0].update(log_drafted=True)})

    def test_not_a_complete_phase_e_pilot_fails(self):
        self.fails("env.txt does not record a Phase E load pilot", pilot="load")
        d = write_pilot(Path(scratch()) / "eload_x")
        (d / "RUN_COMPLETE").unlink()
        self.assertIn("the driver did not write RUN_COMPLETE", self.run_control(d)["reasons"])
        d = write_pilot(Path(scratch()) / "eload_x")
        (d / "e1" / "RUN_COMPLETE.json").unlink()
        self.assertIn("the runner did not write e1/RUN_COMPLETE.json", self.run_control(d)["reasons"])
        d = write_pilot(Path(scratch()) / "eload_x")
        man = json.loads((d / "e1" / "manifest.json").read_text())
        (d / "e1" / "manifest.json").write_text(json.dumps({**man, "load_pilot": False}))
        self.assertTrue(any("is not the pilot of the eight MTP arms" in r for r in self.run_control(d)["reasons"]))

    def cli(self, *args):
        p = subprocess.run([sys.executable, str(CONTROL), *map(str, args)], capture_output=True, text=True,
                           cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        return p.returncode, p.stdout + p.stderr

    def test_the_script_writes_its_verdict_and_exits_by_it(self):
        d = write_pilot(Path(scratch()) / "eload_x")
        rc, out = self.cli(d)
        self.assertEqual(rc, 0, out)
        self.assertIn("Phase E positive control, eload_x: pass", out)
        self.assertIn("- spec-mtpe-n4-p30: draft calls 320, drafts 256, drafted 640, generated 500, "
                      "accepted 178, steps 320", out)
        self.assertEqual(json.loads((d / "e_control.json").read_text())["verdict"], "pass")
        d = write_pilot(Path(scratch()) / "eload_y", counts={"spec-mtpe-n8-p75": [(300, 99, 200, 0, 0),
                                                                                   (200, 79, 120, 0, 0)]})
        rc, out = self.cli(d)
        self.assertEqual(rc, 1, out)
        self.assertIn("- fails: spec-mtpe-n8-p75: 0 tokens drafted over 320 steps", out)
        self.assertEqual(json.loads((d / "e_control.json").read_text())["verdict"], "fail")

    def test_require_passes_only_a_saved_passing_control_of_this_clean_commit(self):
        d = write_pilot(Path(scratch()) / "eload_x")
        rc, out = self.cli("--require", d, "--commit", "a" * 40)
        self.assertEqual(rc, 1)
        self.assertIn("has no e_control.json", out)
        self.cli(d)
        rc, out = self.cli("--require", d, "--commit", "a" * 40)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.strip(), f"pass {d} commit {'a' * 40}")
        rc, out = self.cli("--require", d, "--commit", "b" * 40)
        self.assertEqual(rc, 1)
        self.assertIn(f"the pilot ran on commit {'a' * 40}, this tree is {'b' * 40}", out)

    def test_require_refuses_a_failing_an_edited_or_a_modified_tree_control(self):
        d = write_pilot(Path(scratch()) / "eload_x",
                        counts={"spec-mtpe-n8-p75": [(300, 99, 200, 0, 0), (200, 79, 120, 0, 0)]})
        self.cli(d)
        rc, out = self.cli("--require", d, "--commit", "a" * 40)
        self.assertEqual(rc, 1)
        self.assertIn("the control fails: ", out)
        self.assertIn("spec-mtpe-n8-p75: 0 tokens drafted over 320 steps", out)
        # a verdict file edited to pass is not what the records give
        v = json.loads((d / "e_control.json").read_text())
        (d / "e_control.json").write_text(json.dumps({**v, "verdict": "pass", "reasons": []}))
        rc, out = self.cli("--require", d, "--commit", "a" * 40)
        self.assertEqual(rc, 1)
        self.assertIn("e_control.json is not what the records give now", out)
        d = write_pilot(Path(scratch()) / "eload_z", modified=2)
        self.cli(d)
        rc, out = self.cli("--require", d, "--commit", "a" * 40)
        self.assertEqual(rc, 1)
        self.assertIn("the pilot ran with 2 modified tracked files", out)

    def test_the_registration_says_what_the_control_checks(self):
        text = " ".join(section("Phase E").split())
        for phrase in ("checks, over each arm's two requests, that every truncated arm's log shows more draft "
                       "calls than generated drafts, that its drafts average fewer tokens than the depth less 0.1 "
                       "(less 0.5 at depth 8), and that it drafted at least 0.05 tokens per step; and that both "
                       "untruncated arms show draft calls equal to generated drafts and drafts averaging at least "
                       "the depth less 0.05.",
                       "a pilot server that does not start or crashes fails the control.",
                       "the load pilot starts the eight MTP arms and sends each two requests",
                       "a step is a target forward pass after the first token, n - 1 - accepted per request."):
            self.assertIn(phrase, text)
        m = control_module()
        self.assertEqual(m.ARMS, MTP)
        self.assertEqual(m.PROMPTS, runner(BENCH_LOAD_PILOT="on").LOAD_PILOT_PROMPTS)
        self.assertEqual((float(m.MARGIN), float(m.PER_STEP)), (0.05, 0.05))


class TheControlAgainstEarlierLogs(unittest.TestCase):
    """The known negative: the untruncated MTP logs of Phase A, A2 and D1.

    Over any two consecutive measured requests the draft calls equal the
    drafts, so the truncated arm's check fails; at depths 1 to 4 the
    untruncated arm's check passes (the pilot's untruncated arms are depths 1
    and 2). The registration's figures, which analysis/e_known_negative.py
    computes with each log's warm-up included, are upper bounds of these."""

    RUNS = ("a_20261205_144004", "a2_20261206_172812", "d1_20261206_191559")

    def test_every_pair_of_consecutive_requests(self):
        m, q = runner(), control_module()
        seen, worst = {}, {}
        for run in self.RUNS:
            for f in sorted((ROOT / "results" / run).rglob("spec-mtpe-n*__rep*.json")):
                r = json.loads(f.read_text())
                log = f.parent / str(r.get("server_log"))
                counts = m.log_request_counts(log.read_text(errors="replace"), len(r["rows"]), 1)
                self.assertIsNotNone(counts, f)
                arm, n = r["arm"], D.depth(r["arm"])
                for i in range(len(counts) - 1):
                    rows, cs = r["rows"][i:i + 2], counts[i:i + 2]
                    c = {"calls": sum(x["log_draft_calls"] for x in cs), "drafts": sum(x["log_gen_drafts"] for x in cs),
                         "drafted": sum(x["log_drafted"] for x in cs),
                         "generated": sum(x["predicted_n"] for x in rows),
                         "accepted": sum(x["log_accepted"] for x in cs),
                         "steps": sum(x["predicted_n"] - 1 - y["log_accepted"] for x, y in zip(rows, cs))}
                    where = f"{f.relative_to(ROOT)} requests {i} and {i + 1}"
                    self.assertEqual(c["calls"], c["drafts"], where)
                    self.assertEqual(c["drafted"], sum(x["draft_n"] for x in rows), where)
                    self.assertEqual(c["accepted"], sum(x["draft_n_accepted"] for x in rows), where)
                    if n <= 4:
                        self.assertEqual(q.checks(arm, c), [], where)
                    if n in q.CUT:
                        self.assertIn(f"{arm}-p30: {c['calls']} draft calls, not more than its {c['drafts']} drafts",
                                      q.checks(f"{arm}-p30", c), where)
                    worst[n] = max(worst.get(n, 0.0), n - c["drafted"] / c["drafts"])
                seen[run] = seen.get(run, 0) + 1
        # every MTP arm-run on record, retries included: the registration's 76 logs
        text = " ".join(section("Phase E").split())
        logs = int(re.search(r"Over any two consecutive requests in the (\d+) untruncated MTP logs", text).group(1))
        self.assertEqual(sum(seen.values()), logs)
        bound = re.search(r"drafts average at most ([\d.]+) below the depth at depth 2, ([\d.]+) at depth 4 and "
                          r"([\d.]+) at depth 8", text)
        for n, b in zip((2, 4, 8), bound.groups()):
            self.assertLessEqual(worst[n], float(b), n)
        self.assertEqual(worst[1], 0.0)

    def test_the_registrations_script_agrees(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "e_known_negative.py"),
                            *(str(ROOT / "results" / r) for r in self.RUNS)],
                           capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        table = {int(n): (int(logs), int(uneq), float(w)) for n, logs, uneq, w in
                 re.findall(r"^\| (\d+) \| (\d+) \| (\d+) \| ([\d.]+) \|$", p.stdout, re.M)}
        text = " ".join(section("Phase E").split())
        logs = int(re.search(r"in the (\d+) untruncated MTP logs", text).group(1))
        self.assertEqual(sum(v[0] for v in table.values()), logs)
        self.assertTrue(all(v[1] == 0 for v in table.values()))
        bound = re.search(r"at most ([\d.]+) below the depth at depth 2, ([\d.]+) at depth 4 and ([\d.]+) at depth 8",
                          text).groups()
        for n, b in zip((2, 4, 8), bound):
            self.assertLessEqual(table[n][2], float(b), n)

    def test_a_truncated_pair_fails_the_untruncated_check(self):
        q = control_module()
        c = {"calls": 320, "drafts": 256, "drafted": 640, "generated": 500, "accepted": 178, "steps": 320}
        self.assertIn("spec-mtpe-n2: 320 draft calls, not equal to its 256 drafts", q.checks("spec-mtpe-n2", c))
        c = {"calls": 320, "drafts": 320, "drafted": 480, "generated": 500, "accepted": 178, "steps": 320}
        self.assertIn("spec-mtpe-n2: drafts average 1.5000 tokens, fewer than 1.9500", q.checks("spec-mtpe-n2", c))


class ThePredictionsModel(unittest.TestCase):
    """analysis/e_predictions.py gives the ranges the registration states."""

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "analysis/e_predictions.py needs numpy")
    def test_the_registered_ranges_are_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "e_predictions.py")], capture_output=True,
                           text=True, cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        got = {a: (r, alt) for a, r, alt in re.findall(
            r"^- (\S+ / \S+): ([\d.]+ to [\d.]+); with a step without a draft at 1\.1 \+ d: ([\d.]+ to [\d.]+)$",
            p.stdout, re.M)}
        text = " ".join(section("Phase E").split())
        for pair, phrase in (("spec-mtpe-n2-p30 / spec-mtpe-n1", "shown faster than `spec-mtpe-n1` (model {}; {})"),
                             ("spec-mtpe-n2-p30 / spec-mtpe-n2", "between 1.00 and 1.04 (model {}; {})"),
                             ("spec-mtpe-n2-p75 / spec-mtpe-n2", "not shown faster than `spec-mtpe-n2` (model {}; {})")):
            self.assertIn(phrase.format(*got[pair]), text, pair)
        self.assertIn(f"at 0.75 (model {got['spec-mtpe-n8-p30 / spec-mtpe-n4-p30'][0]} and "
                      f"{got['spec-mtpe-n8-p75 / spec-mtpe-n4-p75'][0]})", text)

        def span(arms):
            r = [got[f"{a} / spec-mtpe-n1"][0].split(" to ") for a in arms]
            hi_alt = max(got[f"{a} / spec-mtpe-n1"][1].split(" to ")[1] for a in arms)
            return f"model {min(x[0] for x in r)} to {max(x[1] for x in r)}; up to {hi_alt}"
        self.assertIn(f"({span(['spec-mtpe-n2-p75', 'spec-mtpe-n4-p75', 'spec-mtpe-n8-p75'])}), either side "
                      f"of the threshold", text)
        self.assertIn(f"`spec-mtpe-n8-p30` against it ({span(['spec-mtpe-n4-p30', 'spec-mtpe-n8-p30'])})", text)
        un = re.search(r"^Untruncated depths 1 to 4 .*: ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)$", p.stdout, re.M)
        self.assertIn(f"The model's untruncated ratios, {un.group(1)}, {un.group(2)}, {un.group(3)} and "
                      f"{un.group(4)} at depths 1 to 4", text)
        per_step = p.stdout[p.stdout.index("Drafted tokens per step"):p.stdout.index("Depth less the mean")]
        low = min(float(x) for x in re.findall(r"^- spec-mtpe-n\d-p\d+: ([\d.]+) to", per_step, re.M))
        self.assertIn(f"the model's lowest, {low:.2f} per step", text)
        short = p.stdout[p.stdout.index("Depth less the mean"):p.stdout.index("Untruncated depths")]
        least = min(float(x) for x in re.findall(r"^- spec-mtpe-n\d-p\d+: ([\d.]+) to", short, re.M))
        bound = float(re.search(r"the model puts truncated drafts that are not empty at least ([\d.]+) below it",
                                text).group(1))
        self.assertGreaterEqual(least, bound)


# ------------------------------------------------------------- the e1 reading --
def e1(t, **kw):
    return TD.build("e1", Path(t) / "e1_x", **kw)


def lines(out: str, head: str) -> str:
    return out[out.index(head):]


class TheE1Reading(unittest.TestCase):

    def test_a_complete_run(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, logs=True))
        self.assertEqual(rc, 0, out)
        self.assertIn("# Phase E, E1, e1_x: 100 of 100 cells counted", out)
        self.assertIn("the truncated arms against spec-mtpe-n1, 6 comparisons, 99.167 % intervals; truncation at "
                      "depth 2, 2, 97.5 %; depth 8 against depth 4 under truncation, two one-sided tests at 2.5 % "
                      "each, 95 % intervals", out)
        v = lines(out, "## Verdicts")
        self.assertIn("- spec-mtpe-n2-p30 against spec-mtpe-n1: shown faster", v)
        self.assertIn("- spec-mtpe-n2-p75 against spec-mtpe-n1: not shown faster", v)
        self.assertIn("- spec-mtpe-n2-p30 against spec-mtpe-n2: faster", v)
        self.assertIn("- spec-mtpe-n2-p75 against spec-mtpe-n2: slower", v)
        self.assertIn("- spec-mtpe-n8-p30 against spec-mtpe-n4-p30: not shown within +/-2 %", v)
        self.assertIn("- spec-mtpe-n8-p75 against spec-mtpe-n4-p75: within +/-2 %", v)
        self.assertIn("later phases use spec-mtpe-n2-p30: the smallest depth among them (2)", v)
        self.assertIn("- phases with requests in flight or with thinking off keep depth 1 without truncation", v)
        self.assertRegex(v, r"- 1\. spec-mtpe-n2-p30 shown faster than spec-mtpe-n1 \(99\.167 % lower bound "
                            r"1\.\d{4} above 1\.02\): holds")
        self.assertRegex(v, r"- 2\. spec-mtpe-n2-p30 against spec-mtpe-n2, the point estimate 1\.0\d+ \(rounds to "
                            r"1\.0\d\) rounds to between 1\.00 and 1\.04: holds")
        self.assertRegex(v, r"- 3\. spec-mtpe-n2-p75 not shown faster than spec-mtpe-n2 .*: holds")
        self.assertIn("- 4. depth 8 against depth 4: holds, both parts below", v)
        self.assertRegex(v, r"- 4a\. the point estimates round to between 0\.98 and 1\.01 at p_min 0\.3 \(0\.98\d+, "
                            r"rounds to 0\.98\) and between 0\.99 and 1\.01 at 0\.75 \(1\.00\d+, rounds to 1\.00\): "
                            r"holds")
        self.assertIn("- 4b. the test shows within +/-2 % at 0.75 only (0.3: not shown within +/-2 %; 0.75: within "
                      "+/-2 %): holds", v)
        self.assertIn("spec-mtpe-n2 against spec-mtpe-n1 (described), 10 blocks", out)
        self.assertIn("- spec-mtpe-n4-p30: parameters in effect from its log: backend_sampling=1, n_max=4, "
                      "n_min=1, p_min=0.3", out)
        self.assertIn("| spec-mtpe-n8-p75 | 10 |", lines(out, "## Decode-rate ratio to no speculation, both"))
        self.assertIn("| arm | steps | draft calls with no draft |", out)

    def test_the_step_table_counts_steps_from_the_responses_and_empty_steps_from_the_log(self):
        with tempfile.TemporaryDirectory() as t:
            d = e1(t, logs=True)
            data, _ = D.load(d)
            use = list(TD.TAGS)
            x = D.e_steps(data["cells"], "spec-mtpe-n2-p75", use)
            rows = [r for (rep, a), res in data["cells"].items() if a == "spec-mtpe-n2-p75" for r in res["rows"]]
            self.assertEqual(x["steps"], sum(r["predicted_n"] - 1 - r["draft_n_accepted"] for r in rows))
            # the server's accept calls leave out the steps without a draft
            self.assertLess(x["accept_calls"], x["steps"])
            self.assertEqual(x["accept_calls"], x["drafts"])
            self.assertAlmostEqual((x["calls"] - x["drafts"]) / x["calls"], 0.45, delta=0.01)
            rc, out = TD.report(d)
        row = re.search(r"^\| spec-mtpe-n2-p75 \| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) "
                        r"\| ([\d.]+) \|", lines(out, "## Steps (described)"), re.M)
        self.assertEqual(int(row.group(1)), x["steps"])
        self.assertAlmostEqual(float(row.group(2)), (x["calls"] - x["drafts"]) / x["calls"], places=3)
        self.assertAlmostEqual(float(row.group(3)), x["drafted"] / x["steps"], places=3)
        self.assertAlmostEqual(float(row.group(4)), x["log_drafted"] / x["drafts"], places=3)
        self.assertAlmostEqual(float(row.group(5)), x["accepted"] / x["steps"], places=3)
        self.assertAlmostEqual(float(row.group(6)), x["accepted"] / x["drafted"], places=3)
        self.assertAlmostEqual(float(row.group(7)), x["n"] / x["steps"], places=4)
        self.assertIn("| spec-mtpe-n1 | ", lines(out, "## Steps (described)"))

    def test_the_levels_and_margins(self):
        self.assertAlmostEqual(D.E_LEVEL_A, 1 - 0.05 / 6)
        self.assertEqual(D.pct(D.E_LEVEL_A), "99.167")
        self.assertAlmostEqual(D.E_LEVEL_B, 0.975)
        self.assertAlmostEqual(D.E_LEVEL_C, 0.95)
        self.assertAlmostEqual(math.exp(D.E_SHOWN_FASTER), 1.02)
        self.assertEqual(D.E_WITHIN, 0.02)
        self.assertEqual(D.E_MIN_PER_STEP, 0.05)
        text = " ".join(section("Phase E").split())
        for phrase in ("the six truncated arms against `spec-mtpe-n1`, 99.17 % intervals. An arm is shown faster "
                       "when the lower bound is above 1.02",
                       "`spec-mtpe-n2-p30` and `spec-mtpe-n2-p75` against `spec-mtpe-n2`, 97.5 % intervals",
                       "depth 8 against depth 4 at p_min 0.3 and at 0.75, two one-sided tests at 2.5 % each "
                       "(5 % shared over the two comparisons), that is a 95 % interval inside 0.98 to 1.02",
                       "A truncated arm-run that drafted fewer than 0.05 tokens per step is handled as Phase D "
                       "handles an arm-run with acceptance below 0.01:",
                       "comparisons against no speculation are described, not judged, and the three families "
                       "below replace its Bonferroni family"):
            self.assertIn(phrase, text)
        self.assertEqual([a for a, _ in D.E_FAM_A], [a for a in E_ARMS if D.is_truncated(a)])
        self.assertEqual(len(D.E_FAM_A), 6)
        self.assertEqual(D.E_FAM_B, [("spec-mtpe-n2-p30", "spec-mtpe-n2"), ("spec-mtpe-n2-p75", "spec-mtpe-n2")])
        self.assertEqual(D.E_FAM_C, [("spec-mtpe-n8-p30", "spec-mtpe-n4-p30"),
                                     ("spec-mtpe-n8-p75", "spec-mtpe-n4-p75")])

    def test_the_run_is_ten_blocks_of_ten_arms(self):
        self.assertEqual(D.RUNS["e1"]["repeats"], 10)
        self.assertEqual(D.RUNS["e1"]["seed"], 20261213)
        self.assertEqual(E_ARMS, ["baseline", "baseline-b", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n2-p30",
                                  "spec-mtpe-n4-p30", "spec-mtpe-n8-p30", "spec-mtpe-n2-p75", "spec-mtpe-n4-p75",
                                  "spec-mtpe-n8-p75"])
        with tempfile.TemporaryDirectory() as t:
            d = e1(t)
            man = json.loads((d / "sq1" / "manifest.json").read_text())
            (d / "sq1" / "manifest.json").write_text(json.dumps({**man, "repeats": 8}))
            rc, out = TD.report(d)
        self.assertEqual(rc, 1)
        self.assertIn("sq1 manifest repeats is 8, the registration 10", out)

    def test_no_verdicts_without_a_passing_control_or_completion(self):
        with tempfile.TemporaryDirectory() as t:
            d = e1(t)
            env = (d / "env.txt").read_text()
            (d / "env.txt").write_text(env.replace("positive control: pass", "positive control: fail"))
            rc, out = TD.report(d)
        self.assertEqual(rc, 1)
        self.assertIn("env.txt records no passing positive control from a Phase E load pilot", out)
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, complete=False))
        self.assertEqual(rc, 1)
        self.assertIn("the driver did not write RUN_COMPLETE", out)
        # a stopped run's family tables carry estimates, never a verdict word:
        # all ten family rows end with the same note
        last = [line.rsplit("|", 2)[1].strip() for line in out.splitlines()
                if line.startswith("| spec-mtpe-") and line.count("| spec-mtpe-") == 2]
        self.assertEqual(last, ["no verdicts in this run"] * 10)

    def test_an_arm_run_whose_argv_or_log_is_not_the_registered_one_does_not_count(self):
        with tempfile.TemporaryDirectory() as t:
            d = e1(t)
            TD.edit(d / "sq1" / "spec-mtpe-n4-p75__rep3.json",
                    lambda r: r.update(argv=r["argv"] + ["--spec-draft-p-min", "0.75"]))
            TD.edit(d / "sq1" / "spec-mtpe-n8-p30__rep5.json",
                    lambda r: r["server_log_facts"]["spec_params"].update(p_min="0.00"))
            TD.edit(d / "sq1" / "spec-mtpe-n2__rep6.json",
                    lambda r: r["server_log_facts"]["spec_params"].update(backend_sampling="0"))
            TD.edit(d / "sq1" / "spec-mtpe-n1__rep7.json",
                    lambda r: r["server_log_facts"]["spec_params"].pop("backend_sampling"))
            rc, out = TD.report(d)
        self.assertIn("not counted: rep3 spec-mtpe-n4-p75 (first): its argv differs from the registration", out)
        self.assertIn("not counted: rep5 spec-mtpe-n8-p30 (first): its log shows parameters {'p_min': '0.00'}", out)
        self.assertIn("not counted: rep6 spec-mtpe-n2 (first): its log shows parameters {'backend_sampling': '0'}",
                      out)
        self.assertIn("not counted: rep7 spec-mtpe-n1 (first): its log shows parameters {'backend_sampling': None}",
                      out)

    def test_backend_sampling_is_phase_es_rule_only(self):
        with tempfile.TemporaryDirectory() as t:
            d = TD.build("d2", Path(t) / "d2_x")
            TD.edit(d / "sq1" / "spec-mtpe-n2__rep6.json",
                    lambda r: r["server_log_facts"]["spec_params"].pop("backend_sampling"))
            rc, out = TD.report(d)
        self.assertNotIn("rep6 spec-mtpe-n2 (first)", out)

    def test_a_truncated_arm_run_drafting_under_0_05_a_step_is_a_collapse(self):
        # 0.04 drafted per generated token is under 0.05 a step; the arm-run is not
        # counted, is run again, and is no run-wide reason
        with tempfile.TemporaryDirectory() as t:
            d = e1(t, drafts={"spec-mtpe-n8-p75": (0.03, 0.8, 0.95)})
            self.assertEqual(sorted(D.retries(d, 1)), sorted(("spec-mtpe-n8-p75", r) for r in range(10)))
            data, _ = D.load(d)
            first = data["attempts"][(0, "spec-mtpe-n8-p75")][0]
            self.assertEqual(first["kind"], "collapse")
            rc, out = TD.report(d)
        self.assertRegex(out, r"not counted: rep0 spec-mtpe-n8-p75 \(first\): drafted \d+ tokens over \d+ steps, "
                              r"fewer than 0\.05 a step")
        self.assertIn("- spec-mtpe-n8-p75 against spec-mtpe-n1: not judged: fewer than two blocks", out)
        self.assertIn("- 4. not scored: spec-mtpe-n8-p75: fewer than two blocks", out)
        self.assertNotIn("spec-mtpe-n8-p75: failing", out)

    def test_at_0_05_a_step_it_counts_and_untruncated_arms_are_not_held_to_it(self):
        with tempfile.TemporaryDirectory() as t:
            data, _ = D.load(e1(t))
        res = json.loads(json.dumps(data["cells"][(0, "spec-mtpe-n4-p30")]))
        for r in res["rows"]:
            r["draft_n"], r["draft_n_accepted"] = 0, 0
        res["rows"][0]["draft_n_accepted"] = 10
        # a step count that 0.05 divides: the floor exactly is reached, not missed
        res["rows"][0]["predicted_n"] += (20 - D.steps_of(res["rows"]) % 20) % 20
        floor = D.steps_of(res["rows"]) // 20
        self.assertEqual(floor * 20, D.steps_of(res["rows"]))
        res["rows"][0]["draft_n"] = floor
        self.assertEqual(D.armrun(res, data["man"], "e1", res["server_lib_sha256"])[:2], (True, ""))
        res["rows"][0]["draft_n"] = floor - 1
        self.assertEqual(D.armrun(res, data["man"], "e1", res["server_lib_sha256"])[2], "collapse")
        self.assertFalse(D.is_truncated("spec-mtpe-n2"))
        self.assertTrue(D.is_truncated("spec-mtpe-n2-p30"))

    def test_every_truncated_arm_collapsing_is_still_not_the_runs(self):
        # 60 of 100 first arm-runs, no baseline among them: retried cell by cell
        with tempfile.TemporaryDirectory() as t:
            d = e1(t, drafts={a: (0.0, 0.0, 1.0) for a in E_ARMS if D.is_truncated(a)})
            self.assertEqual(len(D.retries(d, 1)), 60)

    def test_an_arm_crashing_in_two_blocks_is_failing_and_its_comparisons_not_scored(self):
        crash = {("spec-mtpe-n4-p30", r, a) for r in (2, 6) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, crash=crash, retried={("spec-mtpe-n4-p30", r, "retry") for r in (2, 6)}))
        self.assertEqual(rc, 0, out)
        v = lines(out, "## Verdicts")
        self.assertIn("- spec-mtpe-n4-p30: failing in this run (crashes in blocks [2, 6]); predictions not scored", v)
        self.assertIn("- spec-mtpe-n4-p30 against spec-mtpe-n1: not judged: spec-mtpe-n4-p30 failing or crashing", v)
        self.assertIn("- spec-mtpe-n8-p30 against spec-mtpe-n4-p30: not judged: spec-mtpe-n4-p30 failing", v)
        self.assertIn("- 4. not scored: spec-mtpe-n8-p30: spec-mtpe-n4-p30 failing or crashing", v)
        self.assertRegex(v, r"- 1\. .*: holds")

    def test_depth_1_failing_leaves_the_setting_in_use_and_prediction_1_unscored(self):
        crash = {("spec-mtpe-n1", r, a) for r in (1, 7) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, crash=crash, retried={("spec-mtpe-n1", r, "retry") for r in (1, 7)}))
        v = lines(out, "## Verdicts")
        self.assertIn("- spec-mtpe-n2-p30 against spec-mtpe-n1: not judged: spec-mtpe-n1 failing or crashing", v)
        self.assertIn("- spec-mtpe-n1 is not judged (failing or crashing); depth 1 without truncation stays", v)
        self.assertIn("- 1. not scored: spec-mtpe-n1 failing or crashing", v)
        self.assertRegex(v, r"- 2\. .*: holds")

    def test_a_failing_baseline_is_noted_and_the_families_still_read(self):
        crash = {("baseline-b", r, a) for r in (2, 5) for a in ("first", "retry", "retry2")}
        retried = {("baseline-b", r, a) for r in (2, 5) for a in ("retry", "retry2")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, crash=crash, retried=retried))
        self.assertEqual(rc, 0, out)
        self.assertIn("A baseline failing under the crash rule leaves this table described only", out)
        self.assertIn("- spec-mtpe-n2-p30 against spec-mtpe-n1: shown faster", out)

    def test_nothing_shown_faster_keeps_depth_1(self):
        slow = {a: 1.30 for a in E_ARMS if D.is_truncated(a)}
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, effects=slow))
        v = lines(out, "## Decision")
        self.assertIn("- no truncated arm remains shown faster than spec-mtpe-n1; depth 1 without truncation "
                      "stays\n", v)
        self.assertRegex(lines(out, "## Predictions"), r"- 1\. .*: fails")

    def test_shown_faster_needs_the_lower_bound_above_1_02_not_above_1(self):
        # about 1.03 over depth 1: a lower bound above 1, not above 1.02
        just = {a: 1.30 for a in E_ARMS if D.is_truncated(a)} | {"spec-mtpe-n2-p30": 1.30 * 1.030}
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, effects=just))
        row = re.search(r"^\| spec-mtpe-n2-p30 \| spec-mtpe-n1 \| 10 \| ([\d.]+) \| ([\d.]+) to", out, re.M)
        self.assertTrue(1.0 < float(row.group(2)) < 1.02, row.group(0))
        self.assertIn("- spec-mtpe-n2-p30 against spec-mtpe-n1: not shown faster", out)
        self.assertRegex(lines(out, "## Predictions"), r"- 1\. spec-mtpe-n2-p30 shown faster .*: fails")

    def test_a_comparison_with_three_common_blocks_is_not_judged(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, skip={("spec-mtpe-n2-p30", r) for r in range(7)}))
        v = lines(out, "## Verdicts")
        self.assertIn("- spec-mtpe-n2-p30 against spec-mtpe-n1: not judged: 3 blocks with both counted, fewer "
                      "than 4", v)
        self.assertIn("- 1. not scored: 3 blocks with both counted, fewer than 4", v)
        self.assertIn("- 2. not scored: 3 blocks", v)

    def test_both_baselines_are_the_reference_as_in_d1(self):
        for arm in E_ARMS:
            self.assertEqual(D.reference("e1", arm), ["baseline", "baseline-b"], arm)
        self.assertEqual(D.xid_baselines("e1", "spec-mtpe-n2-p30"), ["baseline", "baseline-b"])

    def test_the_decision_takes_the_smallest_depth_then_the_higher_point_estimate(self):
        # depth 8 is fastest, but depth 4 is the smallest depth shown faster
        fx = {"spec-mtpe-n2-p30": 1.30, "spec-mtpe-n2-p75": 1.30, "spec-mtpe-n4-p30": 1.40,
              "spec-mtpe-n4-p75": 1.45, "spec-mtpe-n8-p30": 1.60, "spec-mtpe-n8-p75": 1.30}
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, effects=fx))
        self.assertIn("later phases use spec-mtpe-n4-p75: the smallest depth among them (4), and at that depth "
                      "the higher point estimate", out)

    def test_predictions_fail_as_registered(self):
        fx = {"spec-mtpe-n2-p30": 1.30 * 1.012, "spec-mtpe-n2-p75": 1.40, "spec-mtpe-n8-p30": 1.39 * 1.05}
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, effects=fx))
        v = lines(out, "## Predictions")
        self.assertRegex(v, r"- 1\. .*: fails")
        self.assertRegex(v, r"- 2\. .*the point estimate 0\.9\d+ \(rounds to 0\.9\d\) rounds to between 1\.00 and "
                            r"1\.04: fails")
        self.assertRegex(v, r"- 3\. .*: fails")
        self.assertRegex(v, r"- 4\. .*: fails")

    @staticmethod
    def printed(fam_b_m=None, c30=None, c75=None, words=None):
        """print_e1 on hand-made families: point estimates and words as given."""
        def f(m, word="x", lo=0.0, hi=0.0):
            return {"e": {"m": math.log(m), "lo": lo, "hi": hi}, "why": None, "word": word, "ref": "r"}
        v = {"fam_a": {a: f(1.0) for a, _ in D.E_FAM_A},
             "fam_b": {a: f(fam_b_m or 1.02) for a, _ in D.E_FAM_B},
             "fam_c": {"spec-mtpe-n8-p30": f(c30 or 0.985, (words or {}).get(0.3, "not shown within +/-2 %")),
                       "spec-mtpe-n8-p75": f(c75 or 1.0, (words or {}).get(0.75, "within +/-2 %"))}}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            D.print_e1(v, {}, {})
        return buf.getvalue()

    def test_prediction_2_reads_the_estimate_rounded_half_up(self):
        def p2(m):
            return re.search(r"^- 2\. .*: (holds|fails)$", self.printed(fam_b_m=m), re.M).group(1)
        self.assertEqual([p2(x) for x in (0.9949, 0.995, 1.0449, 1.045)], ["fails", "holds", "holds", "fails"])

    def test_prediction_4_scores_each_part(self):
        def p4(**kw):
            out = self.printed(**kw)
            return (re.search(r"^- 4\. depth 8 against depth 4: (holds|fails), both parts below$", out, re.M).group(1),
                    *(re.search(rf"^- 4{x}\. .*: (holds|fails)$", out, re.M).group(1) for x in ("a", "b")))
        self.assertEqual(p4(), ("holds", "holds", "holds"))
        # the estimates: 0.3's rounds to 0.97, or 0.75's to 0.98
        self.assertEqual(p4(c30=0.9749), ("fails", "fails", "holds"))
        self.assertEqual(p4(c30=0.975), ("holds", "holds", "holds"))
        self.assertEqual(p4(c30=1.0149), ("holds", "holds", "holds"))
        self.assertEqual(p4(c75=0.9849), ("fails", "fails", "holds"))
        self.assertEqual(p4(c75=1.015), ("fails", "fails", "holds"))
        # the test: within at 0.3 as well, or not within at 0.75
        self.assertEqual(p4(words={0.3: "within +/-2 %"}), ("fails", "holds", "fails"))
        self.assertEqual(p4(words={0.75: "not shown within +/-2 %"}), ("fails", "holds", "fails"))

    def test_prediction_4_on_a_run(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, effects={"spec-mtpe-n8-p75": 1.335 * 1.03, "spec-mtpe-n8-p30": 1.39}))
        v = lines(out, "## Predictions")
        self.assertIn("- spec-mtpe-n8-p75 against spec-mtpe-n4-p75: not shown within +/-2 %", out)
        self.assertIn("- spec-mtpe-n8-p30 against spec-mtpe-n4-p30: within +/-2 %", out)
        self.assertIn("- 4. depth 8 against depth 4: fails", v)
        self.assertRegex(v, r"- 4a\. .*rounds to 1\.03\): fails")
        self.assertIn("(0.3: within +/-2 %; 0.75: not shown within +/-2 %): fails", v)
        # an interval inside 0.97 to 1.03 but reaching past 1.02 is not within +/-2 %
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, effects={"spec-mtpe-n8-p75": 1.335 * 1.015}))
        row = re.search(r"^\| spec-mtpe-n8-p75 \| spec-mtpe-n4-p75 \| 10 \| [\d.]+ \| ([\d.]+) to ([\d.]+) \|",
                        out, re.M)
        self.assertTrue(0.97 < float(row.group(1)) and 1.02 < float(row.group(2)) < 1.03, row.group(0))
        self.assertIn("- spec-mtpe-n8-p75 against spec-mtpe-n4-p75: not shown within +/-2 %", out)

    def test_the_decision_leaves_out_a_depth_2_arm_shown_slower_than_depth_2(self):
        fx = {"spec-mtpe-n2": 1.45, "spec-mtpe-n2-p75": 1.40, "spec-mtpe-n2-p30": 1.30, "spec-mtpe-n4-p30": 1.39,
              "spec-mtpe-n4-p75": 1.30, "spec-mtpe-n8-p30": 1.30, "spec-mtpe-n8-p75": 1.30}
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, effects=fx))
        v = lines(out, "## Decision")
        self.assertIn("- spec-mtpe-n2-p75 against spec-mtpe-n1: shown faster", out)
        self.assertIn("- spec-mtpe-n2-p75 against spec-mtpe-n2: slower", out)
        self.assertIn("- left out, shown slower than spec-mtpe-n2: spec-mtpe-n2-p75", v)
        self.assertIn("later phases use spec-mtpe-n4-p30: the smallest depth among them (4)", v)

    def test_a_depth_2_choice_not_shown_faster_than_depth_2_says_so(self):
        fx = {"spec-mtpe-n2": 1.40, "spec-mtpe-n2-p30": 1.40, "spec-mtpe-n2-p75": 1.30}
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, effects=fx))
        v = lines(out, "## Decision")
        self.assertIn("later phases use spec-mtpe-n2-p30: the smallest depth among them (2)", v)
        self.assertIn("- spec-mtpe-n2-p30 is not shown faster than spec-mtpe-n2: its gain over depth 1 is not shown "
                      "to come from truncation", v)
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t))
        self.assertNotIn("is not shown to come from truncation", out)

    def test_depth_1_not_judged_keeps_it(self):
        crash = {("spec-mtpe-n1", r, a) for r in (1, 7) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, crash=crash, retried={("spec-mtpe-n1", r, "retry") for r in (1, 7)}))
        self.assertIn("## Decision\n- spec-mtpe-n1 is not judged (failing or crashing); depth 1 without truncation "
                      "stays", out)

    def test_a_run_without_verdicts_keeps_depth_1(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(e1(t, complete=False))
        self.assertEqual(rc, 1)
        self.assertIn("## Decision\n- the run gives no verdicts; depth 1 without truncation stays", out)
        with tempfile.TemporaryDirectory() as t:
            rc, out = TD.report(TD.build("d1", Path(t) / "d1_x", complete=False))
        self.assertNotIn("## Decision", out)

# ------------------------------------------------------------------ the driver --
class TheDriverRunsE1(unittest.TestCase):
    """bench/run_d.sh's e1 and load-e1 under tests/test_phase_d.py's stub kit,
    its repository a git checkout so the control's commit can be compared."""

    limit = 240

    def kit(self):
        t = Path(scratch())
        TD.TheDriverUnderStubs().kit(t)
        (t / "write_pilot.py").write_text(PILOT_WRITER)
        repo = t / "repo"
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run([*git, "init", "-q"], check=True)
        (repo / ".gitignore").write_text("results/\nmodels/\nllama.cpp/\n")
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "kit"], check=True)
        return t

    @staticmethod
    def head(t):
        return subprocess.run(["git", "-C", str(t / "repo"), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()

    def drive(self, t, **env):
        e = {"HOME": str(t / "home"), "PATH": f"{t / 'bin'}:/usr/bin:/bin", **env}
        p = TD.run_bounded(["bash", str(t / "repo" / "bench" / "run_d.sh")], e, self.limit)
        if p is None:
            self.fail(f"the driver did not finish within {self.limit} s")
        return p

    def pilot(self, t, **kw):
        """A pilot and its control, as the chain leaves them, on the kit's commit."""
        d = write_pilot(t / "repo" / "results" / "pilot" / "eload_20261207_000000",
                        server_bin=str(t / "repo" / "llama.cpp" / "build" / "bin" / "llama-server"),
                        target=str(next((t / "repo" / "models" / "UD-IQ4_XS").glob("*00001-of-00002.gguf"))),
                        sha=self.head(t), **kw)
        subprocess.run([sys.executable, str(t / "repo" / "bench" / "e_control.py"), str(d)],
                       cwd=t / "repo", capture_output=True)
        return d

    def test_the_load_pilot_of_e1(self):
        t = self.kit()
        p = self.drive(t, D_PILOT="load-e1")
        self.assertEqual(p.returncode, 0, p.stderr)
        out = next((t / "repo" / "results" / "pilot").glob("eload_*"))
        self.assertTrue((out / "RUN_COMPLETE").exists())
        env = (t / "state" / "env_e1").read_text()
        self.assertIn("BENCH_ARMS=" + ",".join(MTP) + "\n", env)
        for k in ("BENCH_LOAD_PILOT=on", "BENCH_REPEATS=1", "BENCH_ORDER=cyclic", "BENCH_THINK=on"):
            self.assertIn(k + "\n", env)
        self.assertNotIn("MODEL_DRAFT", env)
        self.assertFalse((out / "telemetry.csv").exists())
        self.assertFalse((out / "host.log").exists())
        self.assertTrue((out / "argv_check.txt").exists())
        self.assertIn("8 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertRegex((out / "env.txt").read_text(), r"(?m)^pilot: load-e1 ")
        self.assertEqual(len({os.lstat(x).st_mtime for x in [out, *out.rglob("*")]}), 1)

    def test_e1_without_a_pilot_is_refused_and_leaves_nothing(self):
        t = self.kit()
        p = self.drive(t, D_RUN="e1")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("REFUSED: no Phase E load pilot", p.stderr)
        self.assertEqual(list((t / "repo" / "results").glob("e1_*")), [])

    def test_e1_with_a_failing_control_is_refused(self):
        t = self.kit()
        self.pilot(t, counts={"spec-mtpe-n8-p75": [(300, 99, 200, 0, 0), (200, 79, 120, 0, 0)]})
        p = self.drive(t, D_RUN="e1")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("the positive control does not let Phase E run", p.stderr)
        self.assertIn("spec-mtpe-n8-p75: 0 tokens drafted over 320 steps", p.stderr)
        self.assertEqual(list((t / "repo" / "results").glob("e1_*")), [])

    def test_e1_with_a_control_of_another_commit_or_a_modified_tree_is_refused(self):
        t = self.kit()
        self.pilot(t)
        (t / "repo" / "bench" / "e_control.py").write_text((t / "repo" / "bench" / "e_control.py").read_text() + "\n")
        p = self.drive(t, D_RUN="e1")
        self.assertIn("REFUSED: tracked files are modified", p.stderr)
        git = ["git", "-C", str(t / "repo"), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run([*git, "commit", "-qam", "later"], check=True)
        p = self.drive(t, D_RUN="e1")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("the pilot ran on commit", p.stderr)
        self.assertEqual(list((t / "repo" / "results").glob("e1_*")), [])

    def test_e1_runs_its_square_after_a_passing_control_and_names_it(self):
        t = self.kit()
        d = self.pilot(t)
        p = self.drive(t, D_RUN="e1")
        self.assertEqual(p.returncode, 0, p.stderr)
        out = next((t / "repo" / "results").glob("e1_*"))
        env = (t / "state" / "env_sq1").read_text()
        self.assertIn("BENCH_ARMS=" + ",".join(E_ARMS) + "\n", env)
        for k in ("BENCH_REPEATS=10", "BENCH_ORDER=williams", "BENCH_SCHEDULE_SEED=20261213", "BENCH_THINK=on",
                  "BENCH_SERVER_EXTRA=-cram 0 --no-cache-prompt -ctkd f16 -ctvd f16 --spec-draft-p-min 0 "
                  "--spec-draft-sampling greedy"):
            self.assertIn(k + "\n", env)
        text = (out / "env.txt").read_text()
        self.assertIn(f"positive control: pass {d} commit {self.head(t)}\n", text)
        self.assertRegex(text, D.re.compile(r"(?m)^positive control: pass \S+ commit [0-9a-f]{40}$"))
        self.assertIn("10 arms, 0 differences", (out / "argv_check.txt").read_text())

    def test_e_pilot_names_the_pilot_and_the_newest_is_the_default(self):
        t = self.kit()
        good = self.pilot(t)
        bad = write_pilot(t / "repo" / "results" / "pilot" / "eload_20261208_000000", sha=self.head(t),
                          counts={"spec-mtpe-n8-p75": [(300, 99, 200, 0, 0), (200, 79, 120, 0, 0)]})
        subprocess.run([sys.executable, str(t / "repo" / "bench" / "e_control.py"), str(bad)], cwd=t / "repo",
                       capture_output=True)
        p = self.drive(t, D_RUN="e1")
        self.assertIn("spec-mtpe-n8-p75: 0 tokens drafted over 320 steps", p.stderr)
        p = self.drive(t, D_RUN="e1", E_PILOT=str(good))
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_the_chain_pilot_control_run(self):
        """What the chain runs: the pilot, the control on it, then e1."""
        t = self.kit()
        (t / "state" / "mode_e1").write_text("e1pilot")
        p = self.drive(t, D_PILOT="load-e1")
        self.assertEqual(p.returncode, 0, p.stderr)
        pilot = next((t / "repo" / "results" / "pilot").glob("eload_*"))
        c = subprocess.run([sys.executable, "bench/e_control.py", str(pilot)], cwd=t / "repo",
                           capture_output=True, text=True)
        self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
        self.assertIn(": pass", c.stdout)
        p = self.drive(t, D_RUN="e1")
        self.assertEqual(p.returncode, 0, p.stderr)
        out = next((t / "repo" / "results").glob("e1_*"))
        self.assertIn(f"positive control: pass {pilot} commit {self.head(t)}", (out / "env.txt").read_text())

    def test_the_drivers_mode_names(self):
        t = self.kit()
        p = self.drive(t, D_PILOT="load-e1", D_RUN="e1")
        self.assertIn("REFUSED: D_PILOT=load-e1 is a pilot of its own; unset D_RUN", p.stderr)
        p = self.drive(t, D_RUN="e2")
        self.assertIn("REFUSED: D_RUN=e2 is not d1, d2, d3, e1 or f1", p.stderr)
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn("LOAD_E1=" + ",".join(MTP) + "\n", src)
        self.assertIn("  e1) SEED=20261213\n      ARMS=" + ",".join(E_ARMS) + "\n      REPEATS=10 ;;", src)
        # the preflight runs the whole suite, Phase E's tests among it (bench/H_HARNESS.md, item 11)
        self.assertIn('\npython3 -m unittest discover -q -s tests -t . > "$PRE/preflight_tests.txt" 2>&1 \\\n', src)
        self.assertTrue((ROOT / "tests" / "__init__.py").is_file())



# ------------------------------------------------------------- a quiet host --
QUIET = ROOT / "bench" / "quiet_host.py"


def quiet_module():
    spec = importlib.util.spec_from_file_location("quiet_host_under_test", QUIET)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fake_proc(procs: dict, uptime=1000.0) -> Path:
    """A /proc tree: {pid: (ppid, comm, cmdline, start ticks, environ)}."""
    d = Path(scratch()) / "proc"
    d.mkdir()
    (d / "uptime").write_text(f"{uptime} 0.0\n")
    tick = os.sysconf("SC_CLK_TCK")
    for pid, (ppid, comm, cmd, start_s, env) in procs.items():
        q = d / str(pid)
        q.mkdir()
        (q / "stat").write_text(f"{pid} ({comm}) S {ppid} " + " ".join(["0"] * 17) + f" {int(start_s * tick)} 0 0\n")
        (q / "comm").write_text(comm + "\n")
        (q / "cmdline").write_bytes("\0".join(cmd.split(" ")).encode() + b"\0")
        (q / "environ").write_bytes(b"\0".join(x.encode() for x in env) + b"\0")
    return d


class TheHostIsQuiet(unittest.TestCase):
    # 1 init; 100 the operator's shell; 200 the driver, started from it; 201 its
    # spawn loop's sleep; 300 a stray loop and 301 its sleep, children of init
    HOST = {1: (0, "systemd", "/sbin/init", 0, []), 100: (1, "bash", "bash", 10, []),
            200: (100, "bash", "bash bench/run_d.sh", 900, []), 201: (200, "sleep", "sleep 0.1", 999, []),
            300: (1, "bash", "bash -c while true; do sleep 5; done", 400, ["QWEN4_KIT=x"]),
            301: (300, "sleep", "sleep 5", 998, ["QWEN4_KIT=x"])}

    def run_live(self, procs, *extra, driver=200):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = quiet_module().main(["--driver", str(driver), "--proc", str(fake_proc(procs)), *extra])
        return rc, buf.getvalue()

    def test_a_stray_loop_and_its_sleep_are_offenders_the_drivers_own_are_not(self):
        rc, out = self.run_live(self.HOST)
        self.assertEqual(rc, 1)
        self.assertIn("pid 300 ppid 1 elapsed 600 s: bash, a shell running a while or until loop: "
                      "bash -c while true; do sleep 5; done", out)
        self.assertIn("pid 301 ppid 300 elapsed 2 s: sleep: sleep 5", out)
        self.assertNotIn("pid 201", out)
        self.assertNotIn("pid 100", out)

    def test_each_waiter_and_only_shell_loops(self):
        q = quiet_module()
        for c in ("sleep", "pgrep", "watch", "inotifywait"):
            self.assertEqual(q.is_offender(c, c), c)
        self.assertIsNotNone(q.is_offender("bash", "bash -c until [ -e x ]; do sleep 1; done"))
        self.assertIsNotNone(q.is_offender("sh", "sh -c true; while :; do :; done"))
        self.assertIsNone(q.is_offender("bash", "bash bench/run_d.sh"))
        self.assertIsNone(q.is_offender("bash", "bash -c echo meanwhile done"))
        self.assertIsNone(q.is_offender("python3", "python3 -c while True: pass"))
        self.assertIsNone(q.is_offender("bash", None))
        # Claude Code's tool shells: the loop sits after a quote
        self.assertIsNotNone(q.is_offender("bash", "bash -c source s.sh && eval 'until [ -e x ]; do sleep 60; done'"))
        self.assertIsNotNone(q.is_offender("bash", 'bash -c eval "while true; do :; done"'))
        for c in ("timeout", "top", "htop", "nvtop"):
            self.assertEqual(q.is_offender(c, c), c)
        for c, line in (("tail", "tail -f x.log"), ("tail", "tail -F x"), ("tail", "tail --follow=name x"),
                        ("tail", "tail -n5 -f x"), ("journalctl", "journalctl -fu x"),
                        ("journalctl", "journalctl --follow"), ("nvidia-smi", "nvidia-smi -l 1"),
                        ("nvidia-smi", "nvidia-smi -lms 500"), ("nvidia-smi", "nvidia-smi dmon"),
                        ("nvidia-smi", "nvidia-smi pmon -c 1")):
            self.assertIsNotNone(q.is_offender(c, line), line)
        for c, line in (("tail", "tail -n 5 x.log"), ("journalctl", "journalctl -b -k"),
                        ("nvidia-smi", "nvidia-smi -q -d CLOCK"), ("nvidia-smi", "nvidia-smi --query-gpu=name")):
            self.assertIsNone(q.is_offender(c, line), line)

    def test_a_script_path_that_is_no_regular_file_is_not_read_and_does_not_block(self):
        # a FIFO with no writer, and /dev/stdin (this checker's own), in a child
        # with a time limit, so a regression fails instead of hanging the suite
        d = Path(scratch())
        os.mkfifo(d / "fifo")
        # a relative script in the checker's own directory: with the process's
        # directory unreadable it must not be read from here instead
        (d / "rel.sh").write_text("until false; do :; done\n")
        code = ("import importlib.util, sys\n"
                f"spec = importlib.util.spec_from_file_location('q', {str(QUIET)!r})\n"
                "q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)\n"
                f"print(repr(q.shell_script('bash {d}/fifo', '/nonexistent')), "
                "repr(q.shell_script('bash /dev/stdin', '/nonexistent')), "
                "repr(q.shell_script('bash rel.sh', '/nonexistent')))\n")
        # stdin holds a loop: read as a script it would be the checker's own input
        try:
            r = subprocess.run([sys.executable, "-c", code], input="until false; do :; done\n",
                               capture_output=True, text=True, timeout=20, cwd=d)
        except subprocess.TimeoutExpired:
            self.fail("reading a script path blocked")
        self.assertEqual(r.stdout.strip(), "'' '' ''", r.stderr)

    def test_a_script_started_by_its_shebang_is_a_shell_and_its_loop_is_read(self):
        # a real process: comm is the script's name, the executable is bash,
        # the loop is in the file and not on the command line, and it has no
        # sleep child (read -t on a fifo blocks in the shell itself)
        d = Path(scratch())
        (d / "fifo").parent.mkdir(parents=True, exist_ok=True)
        os.mkfifo(d / "fifo")
        script = d / "waitloop.sh"
        script.write_text('#!/bin/bash\nexec 3<>"$1"\nwhile :; do read -t 30 -u 3 x; done\n')
        script.chmod(0o755)
        mark = f"QWEN4_QUIET_TEST={os.getpid()}"
        p = subprocess.Popen(["./waitloop.sh", "fifo"], cwd=d, env={**os.environ, mark.split("=")[0]: mark.split("=")[1]})
        try:
            time.sleep(0.5)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                # a driver pid that does not exist, so the loop is outside its tree
                rc = quiet_module().main(["--driver", "2147483647", "--only-env", mark])
            self.assertEqual(rc, 1, buf.getvalue())
            self.assertIn(f"pid {p.pid} ", buf.getvalue())
            self.assertIn("[the script it runs holds a while or until loop]", buf.getvalue())
        finally:
            p.kill()
            p.wait()

    def test_the_driver_its_children_and_its_parents_are_its_own(self):
        q = quiet_module()
        procs = {pid: (pp, None, c, None) for pid, (pp, c, _, _, _) in self.HOST.items()}
        self.assertEqual(q.tree(procs, 200), {1, 100, 200, 201})
        self.assertEqual(q.tree(procs, 300), {1, 300, 301})

    def test_a_quiet_host(self):
        host = {k: v for k, v in self.HOST.items() if k not in (300, 301)}
        self.assertEqual(self.run_live(host)[0], 0)

    def test_the_kits_filter_sees_only_its_own(self):
        self.assertEqual(self.run_live(self.HOST, "--only-env", "QWEN4_KIT=y")[0], 0)
        self.assertEqual(self.run_live(self.HOST, "--only-env", "QWEN4_KIT=x")[0], 1)

    def test_the_end_check_reads_both_snapshots_and_writes_no_command_line(self):
        d = Path(scratch())
        head = "    PID    PPID ELAPSED %CPU COMMAND\n"
        (d / "start.txt").write_text(head + "      1       0 99999  0.0 systemd\n    200     100     0  0.0 bash\n"
                                     "    201     200     0  0.0 ps\n    500       1    30  0.0 sleep\n")
        (d / "end.txt").write_text(head + "      1       0 99999  0.0 systemd\n    200     100   900  0.0 bash\n"
                                   "    210     200     0  0.0 sleep\n    600       1   400  0.0 pgrep\n"
                                   "    601       1   400  0.0 UVM global queue\n")
        rc, out = self.run_live(self.HOST, "--end", str(d / "start.txt"), str(d / "end.txt"))
        self.assertEqual(rc, 1)
        self.assertIn("at the start (ps_start.txt): pid 500 ppid 1 elapsed 30 s comm sleep", out)
        self.assertIn("at the end (ps_end.txt): pid 600 ppid 1 elapsed 400 s comm pgrep", out)
        self.assertIn("at the end, the host itself: pid 300 ppid 1 elapsed 600 s comm bash, a shell running a "
                      "while or until loop", out)
        self.assertNotIn("pid 210", out)
        self.assertNotIn("while true", out)
        host = {k: v for k, v in self.HOST.items() if k not in (300, 301)}
        (d / "end.txt").write_text(head + "      1       0 99999  0.0 systemd\n")
        (d / "start.txt").write_text(head)
        rc, out = self.run_live(host, "--end", str(d / "start.txt"), str(d / "end.txt"))
        self.assertEqual(rc, 0)
        self.assertTrue(out.startswith("none: no process outside the driver's tree"))

    def test_the_report_lists_it_under_the_conditions(self):
        with tempfile.TemporaryDirectory() as t:
            d = e1(t)
            rc, out = TD.report(d)
            self.assertIn("Host activity outside the driver: not checked (no HOST_ACTIVITY.txt", out)
            (d / "HOST_ACTIVITY.txt").write_text("at the end (ps_end.txt): pid 600 ppid 1 elapsed 400 s comm pgrep\n")
            rc, out = TD.report(d)
        self.assertIn("Host activity outside the driver (HOST_ACTIVITY.txt):\n- at the end (ps_end.txt): pid 600 "
                      "ppid 1 elapsed 400 s comm pgrep", out)


class TheDriverRefusesABusyHost(unittest.TestCase):
    """bench/run_d.sh with a real stray loop, under the stub kit, whose filter
    lets the check see only the processes this test marks."""

    def test_the_preflight_check_is_time_limited_and_reads_no_stdin(self):
        d = (ROOT / "bench" / "run_d.sh").read_text()
        line = 'quiet=$(timeout "$OBS_TIMEOUT" python3 bench/quiet_host.py --driver $$ 2>&1 < /dev/null)'
        self.assertIn(line, d)
        self.assertLess(d.index("\nOBS_TIMEOUT="), d.index(line))
        # a check that times out is a refusal, not a pass
        self.assertIn(line + "\n[ $? = 0 ] || die \"the host is not quiet", d)

    def test_a_loop_started_before_the_driver_refuses_it(self):
        import signal as sg
        t = Path(scratch())
        TD.TheDriverUnderStubs().kit(t)
        stray = subprocess.Popen(["bash", "-c", "while true; do sleep 5; done"], start_new_session=True,
                                 env={**os.environ, "QWEN4_KIT": str(t / "state")})
        try:
            import time
            time.sleep(0.3)
            p = TD.run_bounded(["bash", str(t / "repo" / "bench" / "run_d.sh")],
                               {"HOME": str(t / "home"), "PATH": f"{t / 'bin'}:/usr/bin:/bin", "D_RUN": "d1"}, 120)
        finally:
            os.killpg(stray.pid, sg.SIGKILL)
            stray.wait()
        self.assertIsNotNone(p)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("REFUSED: the host is not quiet, outside this driver: ", p.stderr)
        self.assertIn(f"pid {stray.pid} ", p.stderr)
        self.assertIn("while true; do sleep 5; done", p.stderr)
        self.assertFalse((t / "repo" / "results").exists() and any((t / "repo" / "results").iterdir()))

    def test_a_loop_started_during_the_run_is_in_host_activity_without_its_command_line(self):
        k = TD.TheDriverUnderStubs()
        # the loop the run leaves comes up to this process, and is stopped from here by descent, never by the
        # pid its file names
        with Adopted() as adopted:
            try:
                p, out, log, t = k.drive(modes={"sq1": "stray"})
                pid = int((t / "state" / "stray.pid").read_text())
            finally:
                adopted.stop()
        self.assertEqual(p.returncode, 0, p.stderr)
        ha = (out / "HOST_ACTIVITY.txt").read_text()
        self.assertIn(f"at the end, the host itself: pid {pid} ppid ", ha)
        self.assertIn("comm bash, a shell running a while or until loop", ha)
        self.assertNotIn("while true", ha)

    def test_a_clean_run_says_none(self):
        p, out, log, t = TD.TheDriverUnderStubs().drive()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue((out / "HOST_ACTIVITY.txt").read_text().startswith("none: "))

if __name__ == "__main__":
    unittest.main()
