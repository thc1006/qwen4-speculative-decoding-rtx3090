"""Phase F: CUDA graphs and truncated MTP drafts (PREREGISTRATION.md, Phase F).

The runner's ten arms and their server environment, the load pilot at -lv 5
with the graph debug lines counted, the positive control (bench/f_control.py),
the f1 reading (analysis/d_report.py) on synthetic runs whose answer is known,
and the driver's f1 and load-f1 modes under the stub kit of tests/test_phase_d.py.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import random
import re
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

RUNNER = ROOT / "bench" / "retest_runner.py"
CONTROL = ROOT / "bench" / "f_control.py"
F_ARMS = D.RUNS["f1"]["arms"]
T = D.F_TRUNC
DEBUG = {"GGML_CUDA_GRAPH_DEBUG": "1", "LLAMA_TRACE": "1"}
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
    TD.tearDownModule()


def runner(**env):
    return TD.load(**{**TD.DRIVER_ENV, **env})


def pilot_runner(**env):
    return runner(BENCH_LOAD_PILOT="on", BENCH_LOG_VERBOSITY="5", BENCH_GRAPH_DEBUG="on", **env)


def section(name: str) -> str:
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    return " ".join(text[text.index(f"\n## {name}"):].split())


def control_module():
    spec = importlib.util.spec_from_file_location("f_control_under_test", CONTROL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def env_given(m, arm, environ=None):
    """The environment start_server hands the server of `arm`, nothing started."""
    seen = {}

    class P:
        pid = 1

        def __init__(self, cmd, **kw):
            seen.update(kw)

    with mock.patch.object(m.subprocess, "Popen", P), mock.patch.object(m, "port_is_free", lambda port: True), \
            mock.patch.dict(os.environ, environ or {}):
        flags = m.ARMS[m.arm_base(arm)]
        m.start_server(flags, Path(scratch()) / "x.log", args_of_arm=flags, cpus=m.arm_cpus(arm),
                       arm_env=m.arm_env_of(arm), n_parallel=m.arm_own_concurrency(arm))
    return seen["env"]


# ------------------------------------------------------------------- the runner --
class TheTenArms(unittest.TestCase):

    def test_the_registered_arms(self):
        text = section("Phase F")
        self.assertIn("Ten arms, one Williams square of ten blocks, seed 20261214: `baseline`, `spec-mtpe-n1`, "
                      "`spec-mtpe-n2` and `spec-mtpe-n2-p30`, as in Phase E, each also with "
                      "`GGML_CUDA_DISABLE_GRAPHS=1` (`baseline-g0`, `spec-mtpe-n1-g0`, `spec-mtpe-n2-g0`, "
                      "`spec-mtpe-n2-p30-g0`); and `spec-mtpe-n2` and `spec-mtpe-n2-p30` with "
                      "`LLAMA_GRAPH_REUSE_DISABLE=1` (`spec-mtpe-n2-r0`, `spec-mtpe-n2-p30-r0`). Each arm's flags "
                      "are its base arm's.", text)
        self.assertEqual(F_ARMS, ["baseline", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n2-p30", "baseline-g0",
                                  "spec-mtpe-n1-g0", "spec-mtpe-n2-g0", "spec-mtpe-n2-p30-g0", "spec-mtpe-n2-r0",
                                  "spec-mtpe-n2-p30-r0"])
        self.assertEqual((D.RUNS["f1"]["seed"], D.RUNS["f1"]["repeats"]), (20261214, 10))
        m = runner()
        for arm in F_ARMS:
            base = re.sub(r"-(g0|r0)$", "", arm)
            with self.subTest(arm=arm):
                self.assertEqual(m.ARMS[arm], m.ARMS[base])
                self.assertEqual(D.flags_of(arm), D.flags_of(base))
                self.assertEqual(m.arm_server_cmd(arm), m.arm_server_cmd(base))
                want = ({"GGML_CUDA_DISABLE_GRAPHS": "1"} if arm.endswith("-g0") else
                        {"LLAMA_GRAPH_REUSE_DISABLE": "1"} if arm.endswith("-r0") else {})
                self.assertEqual(m.arm_env_of(arm), want)
                self.assertEqual(D.env_of(arm), want)
                if D.is_mtp(arm):
                    self.assertEqual(D.PARAMS[arm], D.PARAMS[base])
        self.assertEqual(m.ARMS[T], ["--spec-draft-n-max", "2", "--spec-draft-n-min", "1", "--spec-type",
                                     "draft-mtp", "--spec-draft-p-min", "0.3"])

    def test_the_names_read_as_their_base(self):
        self.assertTrue(D.is_baseline("baseline-g0"))
        self.assertFalse(D.is_baseline("spec-mtpe-n2-g0"))
        self.assertTrue(D.is_truncated(f"{T}-g0") and D.is_truncated(f"{T}-r0") and D.is_truncated(T))
        self.assertFalse(D.is_truncated("spec-mtpe-n2-r0"))
        self.assertEqual([D.depth(a) for a in F_ARMS if D.is_mtp(a)], [1, 2, 2, 1, 2, 2, 2, 2])
        self.assertEqual(D.stem("spec-mtpe-n2-p30-r0"), T)
        # both baselines are baselines for the crash rule
        self.assertEqual(D.xid_baselines("f1", T), ["baseline", "baseline-g0"])

    def test_the_argv_check_passes_for_f1_from_the_drivers_environment(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("BENCH_", "MODEL_", "LLAMA_", "GGML_"))}
        env.update(TD.DRIVER_ENV, LLAMA_SERVER_BIN="/x/llama-server", MODEL_TARGET="/m/t.gguf",
                   PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, str(ROOT / "bench" / "d_argv_check.py"), ",".join(F_ARMS)],
                           env=env, capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("10 arms, 0 differences", p.stdout)

    def test_the_argv_check_sees_an_environment_the_report_does_not_require(self):
        src = (ROOT / "bench" / "d_argv_check.py").read_text()
        ns = {"__name__": "x", "__file__": str(ROOT / "bench" / "d_argv_check.py")}
        exec(compile(src, "d_argv_check", "exec"), ns)
        keep = {k: v for k, v in os.environ.items() if not k.startswith(("BENCH_", "MODEL_", "LLAMA_", "GGML_"))}
        environ = {**keep, **TD.DRIVER_ENV, "LLAMA_SERVER_BIN": "/x/llama-server", "MODEL_TARGET": "/m/t.gguf"}
        with mock.patch.object(D, "env_of", lambda arm: {"GGML_CUDA_DISABLE_GRAPHS": "0"}), \
                mock.patch.dict(os.environ, environ, clear=True), contextlib.redirect_stdout(io.StringIO()) as out:
            rc = ns["main"](["baseline"])
        self.assertEqual(rc, 1)
        self.assertIn("baseline: the runner would give its server {} and the report requires "
                      "{'GGML_CUDA_DISABLE_GRAPHS': '0'}", out.getvalue())
        self.assertIn("1 arms, 1 differences", out.getvalue())


class TheServersEnvironment(unittest.TestCase):

    def test_each_arm_gets_its_own_and_no_other(self):
        m = runner()
        for arm in F_ARMS:
            env = env_given(m, arm)
            with self.subTest(arm=arm):
                got = {k: env.get(k) for k in m.GRAPH_ENV_NAMES if k in env}
                self.assertEqual(got, D.env_of(arm))

    def test_a_variable_in_the_runners_environment_after_it_started_reaches_no_server(self):
        m = runner()
        leak = {"GGML_CUDA_DISABLE_GRAPHS": "0", "LLAMA_GRAPH_REUSE_DISABLE": "1", **DEBUG}
        for arm in ("baseline", "spec-mtpe-n2", "spec-mtpe-n2-g0", "spec-mtpe-n2-r0"):
            env = env_given(m, arm, leak)
            with self.subTest(arm=arm):
                self.assertEqual({k: env[k] for k in leak if k in env}, D.env_of(arm))

    def test_the_runner_refuses_them_in_its_own_environment(self):
        for k in ("GGML_CUDA_DISABLE_GRAPHS", "LLAMA_GRAPH_REUSE_DISABLE", "GGML_CUDA_GRAPH_DEBUG", "LLAMA_TRACE"):
            with self.subTest(k=k):
                with self.assertRaises(SystemExit) as cm:
                    runner(**{k: "0"})
                self.assertIn(k, str(cm.exception))

    def test_an_arm_env_names_llama_and_ggml_variables_exactly(self):
        src = RUNNER.read_text()
        anchor = '    "spec-dflash-n2-passive": {"OMP_WAIT_POLICY": "passive"},\n'
        self.assertEqual(src.count(anchor), 1)
        for bad in ("LLAMA_SERVER_BIN", "LLAMA_ARG_N_GPU_LAYERS", "GGML_CUDA_GRAPH_DEBUG", "LLAMA_TRACE"):
            p = Path(scratch()) / "retest_runner.py"
            p.write_text(src.replace(anchor, anchor + f'    "baseline-b": {{"{bad}": "1"}},\n'))
            with self.subTest(bad=bad), mock.patch.object(TD, "RUNNER", p):
                with self.assertRaises(SystemExit) as cm:
                    TD.load()
                self.assertIn("belong there", str(cm.exception))
        self.assertEqual(runner().ARM_ENV_NAMES, ("GGML_CUDA_DISABLE_GRAPHS", "LLAMA_GRAPH_REUSE_DISABLE"))

    def test_the_record_shows_llama_and_ggml_variables_but_not_the_runners_own(self):
        m = runner()
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GGML_CUDA_DISABLE_GRAPHS": "1",
               "LLAMA_GRAPH_REUSE_DISABLE": "1", "LLAMA_SERVER_BIN": "/x", "OMP_WAIT_POLICY": "passive",
               "HOME": "/nowhere", "CUDA_VISIBLE_DEVICES": "0"}
        p = subprocess.Popen(["sleep", "30"], env=env)
        try:
            # until the child has exec'd: before that /proc shows this process's environment
            for _ in range(100):
                got = m._runtime_env(p.pid)
                if got:
                    break
                time.sleep(0.02)
        finally:
            p.kill()
            p.wait()
        self.assertEqual(got, {"GGML_CUDA_DISABLE_GRAPHS": "1", "LLAMA_GRAPH_REUSE_DISABLE": "1",
                               "OMP_WAIT_POLICY": "passive"})

    def test_the_manifest_records_each_servers_environment(self):
        m = runner()
        self.assertEqual({a: m.arm_env_of(a) for a in F_ARMS if m.arm_env_of(a)},
                         {a: D.env_of(a) for a in F_ARMS if D.env_of(a)})
        src = RUNNER.read_text()
        self.assertIn('        "arm_env": {a: arm_env_of(a) for a in arms if arm_env_of(a)},\n', src)
        self.assertIn('        "graph_debug": GRAPH_DEBUG,\n', src)
        man = TD.build("f1", Path(scratch()) / "f1_x", effects={a: 1.0 for a in F_ARMS})
        self.assertEqual(D.manifest_problems(json.loads((man / "sq1" / "manifest.json").read_text()), "sq1", "f1",
                                             F_ARMS), [])


class ThePilotsLevelAndDebugVariables(unittest.TestCase):

    def test_level_5_only_in_phase_fs_pilot(self):
        for env in ({"BENCH_LOG_VERBOSITY": "5"},
                    {"BENCH_LOG_VERBOSITY": "5", "BENCH_LOAD_PILOT": "on"},
                    {"BENCH_LOG_VERBOSITY": "5", "BENCH_GRAPH_DEBUG": "on"},
                    {"BENCH_LOG_VERBOSITY": "4", "BENCH_GRAPH_DEBUG": "on", "BENCH_LOAD_PILOT": "on"},
                    {"BENCH_GRAPH_DEBUG": "on", "BENCH_LOAD_PILOT": "on"}):
            with self.subTest(env=env), self.assertRaises(SystemExit):
                runner(**env)
        m = pilot_runner()
        self.assertEqual(m.LOG_ARGS, ["-lv", "5"])
        self.assertTrue(m.GRAPH_DEBUG)
        self.assertFalse(runner().GRAPH_DEBUG)
        self.assertEqual(runner().LOG_ARGS, ["-lv", "4"])

    def test_the_pilots_servers_get_the_debug_variables_and_their_arms_own(self):
        m = pilot_runner()
        for arm in F_ARMS:
            env = env_given(m, arm)
            with self.subTest(arm=arm):
                self.assertEqual({k: env[k] for k in m.GRAPH_ENV_NAMES if k in env}, {**D.env_of(arm), **DEBUG})
        self.assertEqual(runner().arm_env_of("baseline"), {})

    def test_run_arm_hands_the_server_that_environment(self):
        for m, want in ((pilot_runner(), {**DEBUG, "GGML_CUDA_DISABLE_GRAPHS": "1"}),
                        (runner(), {"GGML_CUDA_DISABLE_GRAPHS": "1"})):
            seen = {}

            class Proc:
                # a server that exited and was reaped (`reap_server`): read through the runner's pidfd helpers
                pid = 1
                _cmd = ["x"]
                _reaped = True
                returncode = 1

            def start(extra, log_path, **kw):
                seen.update(kw)
                return Proc()

            def boom(*a, **k):
                raise RuntimeError("stopped here")

            class Peak:
                def start(self):
                    return self

                def stop(self):
                    return {"peak_mib": 1}
            out = Path(scratch())
            with mock.patch.object(m, "start_server", start), mock.patch.object(m, "wait_health", boom), \
                    mock.patch.object(m, "nvidia_smi", lambda: ""), mock.patch.object(m, "vram_temp", lambda: None), \
                    mock.patch.object(m, "gpu_mem_used_mib", lambda: 0), mock.patch.object(m, "PeakMemory", Peak), \
                    mock.patch.object(m, "stop_server", lambda *a, **k: {}), mock.patch.object(m, "OUT", out):
                m.run_arm("spec-mtpe-n2-g0", 0)
            self.assertEqual(seen["arm_env"], want)


# a server log at -lv 5 with the graph debug lines: warm-up, then two requests
def debug_log(reused=(10, 40, 90), resets=(3, 5), complete=(4, 6), graph_id=(30, 40), trace=(20, 30),
              disabled=False, debug_accepted=False):
    out = ["0.00.000.001 I startup\n"]
    if disabled:
        out.append("0.00.000.002 W llama_context: graph reuse disabled\n")
    out.append("0.00.001.000 W srv  init: LLAMA_TRACE = 1\n")
    out.append("0.01.000.000 I slot launch_slot_: id  0 | task 0 | processing task\n")
    out.append("0.01.000.001 D ggml_backend_cuda_graph_compute: CUDA graph warmup complete\n")
    out.append(f"0.01.100.000 I slot print_timing: id  0 | task 0 |    graphs reused = {reused[0]:10d}\n")
    for i in range(2):
        out.append(f"0.02.{i}00.000 I slot launch_slot_: id  0 | task {i + 1} | processing task\n")
        out += ["0.02.000.001 D ggml_backend_cuda_graph_compute: CUDA graph warmup reset\n"] * resets[i]
        out += ["0.02.000.002 D ggml_backend_cuda_graph_compute: CUDA graph warmup complete\n"] * complete[i]
        out += [f"0.02.000.003 D CUDA Graph id {k} reused\n" for k in range(graph_id[i])]
        out += ["0.02.000.004 I slot update_slots: id  0 | task 1 | accepted  1/ 2 draft tokens\n"] * trace[i]
        if debug_accepted:
            # -lv 5's own line after every verified draft (server-context.cpp:5036), and a
            # trace line for a draft whose state was restored (4945)
            out += ["0.02.000.006 D slot update_slots: id  0 | task 1 | accepted 1/2 draft tokens, new n_tokens "
                    "= 57\n"] * trace[i]
            out.append("0.02.000.007 I slot update_slots: id  0 | task 1 | accepted  0/ 2 draft tokens (restore "
                       "checkpoint)\n")
        out.append("0.02.000.005 D srv  log_server_r: response: {\"timings\": {\"predicted_ms\": 1234.5}}\n")
        out.append(f"0.02.500.000 I slot print_timing: id  0 | task {i + 1} |        eval time =  1410.08 ms /   158 "
                   f"tokens (    8.98 ms per token,   111.34 tokens per second)\n")
        out.append(f"0.02.500.001 I slot print_timing: id  0 | task {i + 1} |    graphs reused = "
                   f"{reused[i + 1]:10d}\n")
    out.append("0.03.000.000 D ggml_backend_cuda_graph_compute: CUDA graph update failed\n")
    return "".join(out)


class ThePilotKeepsCounts(unittest.TestCase):

    def test_per_request_counts_from_the_log(self):
        m = pilot_runner()
        rows, facts = m.log_graph_counts(debug_log(), 2, 1)
        self.assertEqual([r["log_graphs_reused"] for r in rows], [40, 90])
        self.assertEqual([r["log_graphs_reused_delta"] for r in rows], [30, 50])
        self.assertEqual([r["log_warmup_reset"] for r in rows], [3, 5])
        self.assertEqual([r["log_warmup_complete"] for r in rows], [4, 6])
        self.assertEqual([r["log_graph_id_reused"] for r in rows], [30, 40])
        self.assertEqual([r["log_trace_lines"] for r in rows], [20, 30])
        self.assertEqual([r["log_update_failed"] for r in rows], [0, 0])
        # over the whole log: the warm-up's capture and the update failure after the last request too
        self.assertEqual(facts, {"graphs_reused_warmup": [10], "reuse_disabled_lines": 0, "trace_on_lines": 1,
                                 "whole_log": {"warmup_complete": 11, "warmup_reset": 8, "update_failed": 1,
                                               "disabling": 0, "graph_id_reused": 70}})
        self.assertEqual(m.log_graph_counts(debug_log(disabled=True), 2, 1)[1]["reuse_disabled_lines"], 1)
        self.assertIsNone(m.log_graph_counts(debug_log(), 3, 1))
        self.assertIsNone(m.log_graph_counts(debug_log(), 2, 0))
        for k in m.LOAD_PILOT_ROW:
            self.assertNotRegex(k, r"ms$|_s$|per_second|^t_|wall|time")

    def test_the_scrubbed_log_keeps_graphs_reused_and_loses_every_timing(self):
        m = pilot_runner()
        p = Path(scratch()) / "x.log"
        p.write_text(debug_log())
        m.scrub_pilot_log(p)
        text = p.read_text()
        self.assertEqual(len(re.findall(r"graphs reused =\s+\d+", text)), 3)
        self.assertNotIn("eval time", text)
        self.assertNotIn('"timings"', text)
        self.assertNotIn("predicted_ms", text)
        self.assertIsNone(re.search(r"\d ?(ms|us)\b", text[text.index("launch_slot_"):]))
        self.assertFalse([x for x in text[text.index("launch_slot_"):].splitlines() if re.match(r"\d+\.\d+", x)])
        self.assertEqual(text.count("CUDA graph warmup reset"), 8)

    def test_the_records_rows_carry_the_counts_before_the_log_is_scrubbed(self):
        m = pilot_runner()
        out = Path(scratch())
        rows = [{"tag": t_, "predicted_n": 300, "draft_n": 200, "draft_n_accepted": 100, "finish_reason": "stop",
                 "thinking_suppressed": False, "n_reasoning_chars": 1, "n_content_chars": 1} for t_ in "ab"]
        log = debug_log(disabled=True) + TD.mtp_log(rows, 1)

        def run_arm(arm, rep):
            (out / "server_logs").mkdir(exist_ok=True)
            (out / "server_logs" / f"{arm}__rep{rep}.log").write_text(log)
            m.TEARDOWN[(arm, rep)] = {"settled": True}
            m.LOAD_FACTS[(arm, rep)] = {"peak_mib": 1, "arm_run_s": 1.0}
            return {"arm": arm, "repeat": rep, "server_pid": 7, "argv": ["x"], "crashed": None,
                    "server_env": {"LLAMA_GRAPH_REUSE_DISABLE": "1", **DEBUG},
                    "server_log": f"server_logs/{arm}__rep{rep}.log", "rows": [dict(r) for r in rows]}
        with mock.patch.object(m, "OUT", out), mock.patch.object(m, "run_arm", run_arm), \
                mock.patch.object(m, "REPEATS", 1), mock.patch.object(m, "ORDER_MODE", "cyclic"), \
                mock.patch.object(m, "nvidia_smi", lambda: ""), \
                mock.patch.dict(os.environ, {"BENCH_ARMS": "spec-mtpe-n2-r0"}), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                m.main()
            except SystemExit:
                pass
        rec = json.loads((out / "spec-mtpe-n2-r0__rep0.json").read_text())
        self.assertEqual([r_.get("log_warmup_reset") for r_ in rec["rows"]], [3, 5])
        self.assertEqual([r_.get("log_graphs_reused") for r_ in rec["rows"]], [40, 90])
        self.assertEqual([r_.get("log_accepted") for r_ in rec["rows"]], [100, 100])
        self.assertEqual((rec.get("log_graph_facts") or {}).get("reuse_disabled_lines"), 1)
        self.assertEqual(rec["server_env"], {"LLAMA_GRAPH_REUSE_DISABLE": "1", **DEBUG})
        self.assertLessEqual(set(rec), set(m.LOAD_PILOT_KEEP) | {"server_log_sha256", "crash_gate"})
        man = json.loads((out / "manifest.json").read_text())
        self.assertEqual(man["arm_env"], {"spec-mtpe-n2-r0": {"LLAMA_GRAPH_REUSE_DISABLE": "1", **DEBUG}})
        self.assertIs(man["graph_debug"], True)
        self.assertIn("graphs reused", (out / rec["server_log"]).read_text())


# ------------------------------------------------------- the positive control --
# per arm, two requests: (generated, steps, resets, completes, graph id lines)
def default_pilot_counts(arm):
    g0 = arm.endswith("-g0")
    if g0:
        resets = [0, 0]
    elif D.is_truncated(arm):
        resets = [60, 36]          # 0.3 a step
    else:
        resets = [4, 2]            # under 0.02 a step
    out = []
    for i, (gen, steps) in enumerate(((300, 200), (200, 120))):
        steps = steps if D.is_mtp(arm) else gen - 1
        out.append({"gen": gen, "steps": steps, "reset": resets[i], "complete": 0 if g0 else 3,
                    "graph_id": 0 if g0 else steps, "update_failed": 0, "disabling": 0})
    return out


FPILOT_CORE = r'''
def fpilot_records(D, man, arms, counts_of, crash=(), pid0=7000):
    """{arm: record} as the runner writes Phase F's pilot records."""
    debug = {"GGML_CUDA_GRAPH_DEBUG": "1", "LLAMA_TRACE": "1"}
    out = {}
    for k, a in enumerate(arms):
        mtp, r0 = D.is_mtp(a), a.endswith("-r0")
        rows, total = [], 0 if r0 else 10
        for i, c in enumerate(counts_of(a)):
            acc = c["gen"] - 1 - c["steps"] if mtp else 0
            drafts = c["steps"] * 24 // 25 if D.is_truncated(a) else c["steps"]
            dn = (drafts * 18 // 10 if D.is_truncated(a) else D.depth(a) * c["steps"]) if mtp else 0
            delta = 0 if r0 else c["steps"] - c["steps"] // 10
            total += delta
            row = {"tag": f"mt8{i}", "finish_reason": "stop", "predicted_n": c["gen"], "thinking_suppressed": False,
                   "n_reasoning_chars": 10, "n_content_chars": 10, "draft_n": dn, "draft_n_accepted": acc,
                   "drafted_any": dn > 0, "log_graphs_reused": total, "log_graphs_reused_delta": delta,
                   "log_warmup_complete": c["complete"], "log_warmup_reset": c["reset"],
                   "log_update_failed": c["update_failed"], "log_disabling": c["disabling"],
                   "log_graph_id_reused": c["graph_id"], "log_trace_lines": drafts if mtp else 0}
            if mtp:
                row.update(log_draft_calls=c["steps"], log_gen_drafts=drafts, log_drafted=dn,
                           log_accept_calls=drafts, log_accepted=acc)
            rows.append(row)
        argv = D.argv_of(man, a)
        argv[argv.index("-lv") + 1] = "5"
        p = D.PARAMS.get(D.parse(a)[0], {})
        facts = ({"spec_started": True, "spec_lines": True, "spec_stats_types": ["draft-mtp"],
                  "spec_params": {"n_max": str(p["n_max"]), "n_min": "1", "p_min": f"{p['p_min']:.2f}",
                                  "backend_sampling": "1"}} if mtp else {"spec_started": False, "spec_lines": False})
        g0 = a.endswith("-g0")
        whole = {"warmup_complete": 0 if g0 else 9, "warmup_reset": 0 if g0 else sum(c["reset"] for c in
                 counts_of(a)) + 2, "update_failed": 0, "disabling": 0, "graph_id_reused": 0 if g0 else 700}
        out[a] = {"arm": a, "repeat": 0, "server_pid": pid0 + k, "argv": argv,
                  "server_lib_sha256": {"libllama.so": "l" * 64},
                  "crashed": {"tag": "mt80", "error": "RemoteDisconnected"} if a in crash else None,
                  "server_env": {**D.env_of(a), **debug}, "server_log_facts": facts,
                  "rows": [] if a in crash else rows,
                  "log_graph_facts": {"graphs_reused_warmup": [0 if r0 else 10], "whole_log": whole,
                                      "reuse_disabled_lines": 2 if r0 else 0, "trace_on_lines": 1}}
    return out


def fpilot_manifest(D, server_bin, target, arms):
    debug = {"GGML_CUDA_GRAPH_DEBUG": "1", "LLAMA_TRACE": "1"}
    return {"server_bin": server_bin, "target": target, "draft": None, "load_pilot": True, "think": "on",
            "repeats": 1, "arms": {a: D.flags_of(a) for a in arms}, "graph_debug": True,
            "log_args": ["-lv", "5"], "arm_env": {a: {**D.env_of(a), **debug} for a in arms},
            "server_lib_sha256": {"libllama.so": "l" * 64}}
'''
_CORE: dict = {}
exec(FPILOT_CORE, _CORE)
fpilot_records, fpilot_manifest = _CORE["fpilot_records"], _CORE["fpilot_manifest"]

# the same, written by the stub kit's fake runner into BENCH_OUT; the state
# directory's f1_crash names arms whose first arm-run crashes (server pid in
# the record, 7000 + its place in BENCH_ARMS), f1_crash_again those whose retry does
FPILOT_WRITER = FPILOT_CORE + r'''
import json, os, sys
from pathlib import Path
sys.path.insert(0, "analysis")
import d_report as D
sys.path.insert(0, "tests")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
state = Path(sys.argv[2])
arms = os.environ["BENCH_ARMS"].split(",")
retry = out.name.startswith("f1_retry_")
names = state / ("f1_crash_again" if retry else "f1_crash")
crash = set(names.read_text().split()) if names.exists() else set()
man = fpilot_manifest(D, os.environ["LLAMA_SERVER_BIN"], os.environ["MODEL_TARGET"], arms)
man["load_pilot"] = os.environ.get("BENCH_LOAD_PILOT") == "on"
man["log_args"] = ["-lv", os.environ.get("BENCH_LOG_VERBOSITY")]
man["graph_debug"] = os.environ.get("BENCH_GRAPH_DEBUG") == "on"
(out / "manifest.json").write_text(json.dumps(man))
COUNTS = json.loads((state / "f1_counts.json").read_text())
recs = fpilot_records(D, man, arms, lambda a: COUNTS[a], crash, 8000 if retry else 7000)
for a, rec in recs.items():
    (out / f"{a}__rep0.json").write_text(json.dumps(rec))
(out / ("RUN_FAILED.json" if crash & set(arms) else "RUN_COMPLETE.json")).write_text("{}")
'''


def write_fpilot(d: Path, *, counts=None, server_bin="/x/llama-server", target="/m/t.gguf", sha="a" * 40,
                 modified=0, pilot="load-f1", edit=None, crash=(), kernel="-- No entries --\n") -> Path:
    """A Phase F load pilot as bench/run_d.sh and the runner leave it.

    counts: {arm: [two default_pilot_counts dicts]}. edit: {arm: fn(record)}.
    crash: arms whose arm-run crashed (no retry is written)."""
    counts = counts or {}
    d.mkdir(parents=True, exist_ok=True)
    (d / "env.txt").write_text(f"date: 2026-12-08T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
                               f"pilot: {pilot}  client cpus: 8-10\ngit: {sha} {modified} modified tracked files\n")
    (d / "RUN_COMPLETE").write_text("2026-12-08\n")
    (d / "kernel.log").write_text(kernel)
    sub = d / "f1"
    sub.mkdir(exist_ok=True)
    man = fpilot_manifest(D, server_bin, target, F_ARMS)
    (sub / "manifest.json").write_text(json.dumps(man))
    (sub / ("RUN_FAILED.json" if crash else "RUN_COMPLETE.json")).write_text("{}")
    recs = fpilot_records(D, man, F_ARMS, lambda a: counts.get(a, default_pilot_counts(a)), set(crash))
    for a, rec in recs.items():
        if edit and a in edit:
            edit[a](rec)
        (sub / f"{a}__rep0.json").write_text(json.dumps(rec))
    return d


def write_retry(d: Path, arm: str, *, crashed=False, server_bin="/x/llama-server", target="/m/t.gguf",
                marker=None, libs=None):
    rd = d / f"f1_retry_{arm}"
    rd.mkdir()
    man = fpilot_manifest(D, server_bin, target, [arm])
    if libs is not None:
        man["server_lib_sha256"] = libs
    (rd / "manifest.json").write_text(json.dumps(man))
    rec = fpilot_records(D, man, [arm], default_pilot_counts, {arm} if crashed else set(), 8000)[arm]
    if libs is not None:
        rec["server_lib_sha256"] = libs
    (rd / f"{arm}__rep0.json").write_text(json.dumps(rec))
    for m in (marker if marker is not None else ("RUN_FAILED.json" if crashed else "RUN_COMPLETE.json",)):
        (rd / m).write_text("{}")
    return rd


def xid_line(pid):
    return (f"2026-12-08T10:01:00+08:00 host kernel: NVRM: Xid (PCI:0000:01:00): 109, pid={pid}, "
            f"name=llama-server, channel 0x00000004, errorString CTX SWITCH TIMEOUT, Info 0xc003\n")


def counts_with(arm, **kw):
    """The default counts of an arm with fields replaced, per request lists."""
    out = default_pilot_counts(arm)
    for k, v in kw.items():
        for i in range(2):
            out[i][k] = v[i]
    return out


class ThePositiveControl(unittest.TestCase):

    def control(self, **kw):
        return control_module().control(write_fpilot(Path(scratch()) / "fload_x", **kw))

    def test_a_pilot_as_the_source_reading_says_passes(self):
        v = self.control()
        self.assertEqual(v["verdict"], "pass", v["reasons"])
        self.assertEqual(sorted(v["counts"]), sorted(F_ARMS))
        c = v["counts"][T]
        self.assertEqual((c["steps"], c["reset"]), (320, 96))
        self.assertEqual(v["counts"]["baseline"]["steps"], 498)

    def test_the_registered_limits(self):
        m = control_module()
        from fractions import Fraction
        self.assertEqual((m.RESET_MIN, m.RESET_MAX), (Fraction(15, 100), Fraction(10, 100)))
        self.assertEqual(m.RESET_HIGH, ("spec-mtpe-n2-p30", "spec-mtpe-n2-p30-r0"))
        self.assertEqual(m.RESET_LOW, ("baseline", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n2-r0"))
        text = section("Phase F")
        for phrase in ("every arm with graphs on logs at least one `CUDA graph warmup complete`; every `-g0` arm "
                       "logs none of the three graph lines nor `CUDA Graph id`;",
                       "`spec-mtpe-n2-p30` and `spec-mtpe-n2-p30-r0` log `CUDA graph warmup reset` at least 0.15 "
                       "times a step;",
                       "`baseline`, `spec-mtpe-n1`, `spec-mtpe-n2` and `spec-mtpe-n2-r0` log it at most 0.10 times "
                       "a step;",
                       "each `-r0` arm's log shows `graph reuse disabled` and `graphs reused = 0` after every "
                       "request.",
                       "A pilot arm-run that crashes with an Xid 109 is run once more; a second crash, or any other "
                       "crash, fails the control.",
                       "Also described, not checked: `warmup complete`, `update failed` and `disabling CUDA "
                       "graphs` lines a step."):
            self.assertIn(phrase, text)

    def test_a_graphs_on_arm_without_a_capture_fails(self):
        for arm in ("baseline", "spec-mtpe-n2-r0", T):
            v = self.control(counts={arm: counts_with(arm, complete=[0, 0])})
            with self.subTest(arm=arm):
                self.assertEqual(v["reasons"], [f"{arm}: no `CUDA graph warmup complete` over its two requests"])
        v = self.control(counts={"spec-mtpe-n1": counts_with("spec-mtpe-n1", complete=[0, 1])})
        self.assertEqual(v["verdict"], "pass", v["reasons"])

    def test_a_g0_arm_with_any_graph_line_fails(self):
        for k in ("complete", "reset", "update_failed", "graph_id"):
            arm = "spec-mtpe-n2-g0"
            v = self.control(counts={arm: counts_with(arm, **{k: [0, 1]})})
            with self.subTest(k=k):
                self.assertEqual(v["verdict"], "fail")
                self.assertIn(f"{arm}: graphs off and its log shows CUDA graph lines {{'{k}': 1}}", v["reasons"])

    def test_disabling_lines_are_described_not_checked(self):
        v = self.control(counts={"spec-mtpe-n2": counts_with("spec-mtpe-n2", disabling=[2, 0])})
        self.assertEqual(v["verdict"], "pass", v["reasons"])
        self.assertEqual(v["counts"]["spec-mtpe-n2"]["disabling"], 2)

    def test_the_truncated_arms_need_0_15_resets_a_step(self):
        for arm in (T, f"{T}-r0"):
            # 320 steps: 48 resets is 0.15 exactly, 47 below it
            v = self.control(counts={arm: counts_with(arm, reset=[30, 18])})
            self.assertEqual(v["verdict"], "pass", v["reasons"])
            v = self.control(counts={arm: counts_with(arm, reset=[30, 17])})
            with self.subTest(arm=arm):
                self.assertEqual(v["reasons"], [f"{arm}: 47 resets over 320 steps, fewer than 0.1500 a step"])

    def test_the_others_allow_0_10_resets_a_step(self):
        for arm, steps in (("baseline", 498), ("spec-mtpe-n1", 320), ("spec-mtpe-n2", 320),
                           ("spec-mtpe-n2-r0", 320)):
            top = steps // 10
            ok = self.control(counts={arm: counts_with(arm, reset=[top - top // 2, top // 2])})
            bad = self.control(counts={arm: counts_with(arm, reset=[top - top // 2 + 1, top // 2])})
            with self.subTest(arm=arm):
                self.assertEqual(ok["verdict"], "pass", ok["reasons"])
                self.assertEqual(bad["reasons"], [f"{arm}: {top + 1} resets over {steps} steps, more than 0.1000 "
                                                  f"a step"])
        # the g0 arms and spec-mtpe-n2-p30-g0 are held to neither limit
        self.assertEqual(self.control(counts={f"{T}-g0": counts_with(f"{T}-g0", reset=[0, 0])})["verdict"], "pass")

    def test_an_r0_arm_must_show_reuse_off_and_no_reuse_after_every_request(self):
        for arm in ("spec-mtpe-n2-r0", f"{T}-r0"):
            v = self.control(edit={arm: lambda r: r["log_graph_facts"].update(reuse_disabled_lines=0)})
            with self.subTest(arm=arm):
                self.assertEqual(v["reasons"], [f"{arm}: its log does not show `graph reuse disabled`"])
            v = self.control(edit={arm: lambda r: r["log_graph_facts"].update(graphs_reused_warmup=[3])})
            self.assertEqual(v["reasons"], [f"{arm}: `graphs reused` [3, 0, 0] after its requests, not 0 after every "
                                            f"one"])

            def late(r):
                r["rows"][1]["log_graphs_reused"] = 2
            v = self.control(edit={arm: late})
            self.assertEqual(v["reasons"], [f"{arm}: `graphs reused` [0, 0, 2] after its requests, not 0 after every "
                                            f"one"])

    def test_the_arm_runs_must_be_the_registered_ones_at_the_pilots_level(self):
        def lv4(r):
            r["argv"][r["argv"].index("-lv") + 1] = "4"
        v = self.control(edit={"baseline": lv4})
        self.assertIn("baseline: its argv is not the registered one at -lv 5", v["reasons"])
        v = self.control(edit={"spec-mtpe-n2-g0": lambda r: r["server_env"].pop("GGML_CUDA_DISABLE_GRAPHS")})
        self.assertIn("spec-mtpe-n2-g0: its server's environment shows {'GGML_CUDA_GRAPH_DEBUG': '1', 'LLAMA_TRACE': "
                      "'1'}, not {'GGML_CUDA_DISABLE_GRAPHS': '1', 'GGML_CUDA_GRAPH_DEBUG': '1', 'LLAMA_TRACE': '1'}",
                      v["reasons"])
        v = self.control(edit={"spec-mtpe-n1": lambda r: r["server_env"].pop("LLAMA_TRACE")})
        self.assertEqual(v["verdict"], "fail")
        v = self.control(edit={"spec-mtpe-n1": lambda r: r["server_env"].update(OMP_WAIT_POLICY="x")})
        self.assertEqual(v["verdict"], "pass", v["reasons"])
        v = self.control(edit={T: lambda r: r["server_log_facts"]["spec_params"].update(p_min="0.75")})
        self.assertIn(f"{T}: its log shows {{'p_min': '0.75'}}, not the registered {{'n_max': 2, 'n_min': 1, "
                      f"'p_min': 0.3, 'backend_sampling': 1}}", v["reasons"])
        v = self.control(edit={"spec-mtpe-n2": lambda r: r["server_log_facts"]["spec_params"].pop("backend_sampling")})
        self.assertEqual(v["verdict"], "fail")
        v = self.control(edit={"baseline-g0": lambda r: r["server_log_facts"].update(spec_lines=True)})
        self.assertIn("baseline-g0: a baseline whose log shows speculation lines", v["reasons"])
        v = self.control(edit={"spec-mtpe-n2": lambda r: r["rows"][0].pop("log_warmup_reset")})
        self.assertRegex(v["reasons"][0], r"^spec-mtpe-n2: not 2 requests with their server counts")

    def test_not_a_complete_phase_f_pilot_fails(self):
        for kw, why in (({"pilot": "load-e1"}, "env.txt does not record a Phase F load pilot (pilot: load-f1)"),):
            self.assertIn(why, self.control(**kw)["reasons"])
        d = write_fpilot(Path(scratch()) / "fload_x")
        man = json.loads((d / "f1" / "manifest.json").read_text())
        (d / "f1" / "manifest.json").write_text(json.dumps({**man, "log_args": ["-lv", "4"]}))
        v = control_module().control(d)
        self.assertRegex(v["reasons"][0], r"^f1/manifest.json is not the pilot of")
        (d / "f1" / "manifest.json").write_text(json.dumps({**man, "graph_debug": False}))
        self.assertEqual(control_module().control(d)["verdict"], "fail")
        (d / "RUN_COMPLETE").unlink()
        (d / "f1" / "manifest.json").write_text(json.dumps(man))
        self.assertEqual(control_module().control(d)["reasons"], ["the driver did not write RUN_COMPLETE"])

    def test_a_crash_without_an_xid_109_fails(self):
        v = self.control(crash=[T])
        self.assertEqual(v["reasons"], [f"{T}: crashed (RemoteDisconnected) without an Xid 109 against its server"])
        v = self.control(crash=[T], kernel="KERNEL LOG UNAVAILABLE\n")
        self.assertEqual(v["reasons"], [f"{T}: crashed (RemoteDisconnected), and the kernel log cannot be read"])

    def test_an_xid_109_crash_runs_once_more_and_a_second_crash_fails(self):
        pid = 7000 + F_ARMS.index(T)
        m = control_module()
        d = write_fpilot(Path(scratch()) / "fload_x", crash=[T], kernel=xid_line(pid))
        self.assertEqual(m.retries(d), [T])
        v = m.control(d)
        self.assertEqual(v["reasons"], [f"{T}: crashed with an Xid 109 and was not run again"])
        write_retry(d, T)
        self.assertEqual(m.retries(d), [])
        v = m.control(d)
        self.assertEqual(v["verdict"], "pass", v["reasons"])
        self.assertEqual(v["retried"], [T])
        d2 = write_fpilot(Path(scratch()) / "fload_y", crash=[T], kernel=xid_line(pid))
        write_retry(d2, T, crashed=True)
        self.assertEqual(m.control(d2)["reasons"], [f"{T}: crashed with an Xid 109, and again when run once more "
                                                    f"(RemoteDisconnected)"])
        # an Xid 109 against another server is not this one's
        d3 = write_fpilot(Path(scratch()) / "fload_z", crash=[T], kernel=xid_line(pid + 1))
        self.assertEqual(m.retries(d3), [])
        d4 = write_fpilot(Path(scratch()) / "fload_w", crash=[T], kernel="KERNEL LOG UNAVAILABLE\n")
        with self.assertRaises(SystemExit):
            m.retries(d4)

    def test_the_script_writes_its_verdict_and_require_checks_it(self):
        d = write_fpilot(Path(scratch()) / "fload_x", sha="b" * 40)
        p = subprocess.run([sys.executable, str(CONTROL), str(d)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertIn("Phase F positive control, fload_x: pass", p.stdout)
        self.assertEqual(json.loads((d / "f_control.json").read_text()), control_module().control(d))
        req = [sys.executable, str(CONTROL), "--require", str(d), "--commit"]
        p = subprocess.run(req + ["b" * 40], capture_output=True, text=True)
        self.assertEqual((p.returncode, p.stdout.strip()), (0, f"pass {d} commit {'b' * 40}"))
        p = subprocess.run(req + ["c" * 40], capture_output=True, text=True)
        self.assertEqual(p.returncode, 1)
        self.assertIn("the pilot ran on commit", p.stdout)
        saved = json.loads((d / "f_control.json").read_text())
        (d / "f_control.json").write_text(json.dumps({**saved, "verdict": "pass", "counts": {}}))
        p = subprocess.run(req + ["b" * 40], capture_output=True, text=True)
        self.assertIn("f_control.json is not what the records give now", p.stdout)
        d2 = write_fpilot(Path(scratch()) / "fload_y", sha="b" * 40, modified=2)
        subprocess.run([sys.executable, str(CONTROL), str(d2)], capture_output=True)
        p = subprocess.run([sys.executable, str(CONTROL), "--require", str(d2), "--commit", "b" * 40],
                           capture_output=True, text=True)
        self.assertIn("the pilot ran with 2 modified tracked files", p.stdout)
        d3 = write_fpilot(Path(scratch()) / "fload_z", sha="b" * 40, counts={T: counts_with(T, reset=[0, 0])})
        p = subprocess.run([sys.executable, str(CONTROL), str(d3)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 1)
        p = subprocess.run([sys.executable, str(CONTROL), "--require", str(d3), "--commit", "b" * 40],
                           capture_output=True, text=True)
        self.assertIn("the control fails", p.stdout)


# ------------------------------------------------------------- the f1 reading --
# The synthetic run's model: per condition the rest of a step is a + b x width;
# each arm's drafting per step, tokens per step, width and rebuilt share; the
# truncated arm's excess with the graphs on (E_ON) and off (E_OFF), and what
# reuse off adds to spec-mtpe-n2's rest (INC) and to the truncated arm's.
LINE = {"on": (7.8, 1.1), "g0": (9.0, 1.6), "r0": (7.8, 1.1)}
SHAPE = {"spec-mtpe-n1": (1.0, 1.8, 2.0, 0.015), "spec-mtpe-n2": (1.75, 2.16, 3.0, 0.02),
         T: (1.7, 2.13, 2.79, 0.3), "baseline": (0.0, 1.0, 1.0, 0.01)}


def model_of(e_on=1.5, e_off=0.1, inc=0.4, inc_t=None, noise=0.02):
    return {"e_on": e_on, "e_off": e_off, "inc": inc, "inc_t": 0.7 * inc if inc_t is None else inc_t,
            "noise": noise}


def f1_log(arm, rows, model_rows, r0):
    """The server log of a Phase F arm-run at -lv 4: after each request, warm-up
    first, `graphs reused` and, for MTP, the statistics line with its drafting timer."""
    out = ["0.00.000.001 I startup\n"]
    if r0:
        out.append("0.00.000.002 W llama_context: graph reuse disabled\n")
    reused = 0 if r0 else 12
    dur, G, AC, GT, AT = 0.25, 11, 11, 20, 5
    mtp = D.is_mtp(arm)
    reqs = [(None, None)] + list(zip(rows, model_rows))
    for i, (r, mr) in enumerate(reqs):
        if r is not None:
            reused += mr["reused"]
            dur += mr["dur"]
            s = r["predicted_n"] - 1 - r["draft_n_accepted"]
            G, AC, GT, AT = G + s, AC + s, GT + r["draft_n"], AT + r["draft_n_accepted"]
        out.append(f"0.01.{i:03d}.000 I slot print_timing: id  0 | task {i} |    graphs reused = {reused:10d}\n")
        if mtp:
            out.append(f"0.01.{i:03d}.001 I slot print_timing: id  0 | task {i} |      acc per pos = (0.800, 0.400)\n")
            out.append(f"0.01.{i:03d}.002 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) = "
                       f"{i + 1} {G} {AC}, #gen drafts = {AC}, #acc drafts = {AT}, #gen tokens = {GT}, "
                       f"#acc tokens = {AT}, #mean acc len = 1.50, #acc rate/pos = (0.800, 0.400), "
                       f"dur(b,g,a) = 0.001, {dur:.3f}, 0.010 ms\n")
    return "".join(out)


def build_f1(d: Path, model=None, *, seed=3, edit=None, **kw) -> Path:
    """A synthetic f1 run (tests/test_phase_d.build's directory, every request
    rewritten by the model above, the logs written, env.txt with a passing control)."""
    model = model or model_of()
    effects = {a: 1.0 for a in F_ARMS}
    d = TD.build("f1", d, effects=effects, **kw)
    rng = random.Random(seed)
    for f in sorted(d.glob("*/*__rep*.json")):
        rec = json.loads(f.read_text())
        arm = rec["arm"]
        base, sfx = D.split_env(D.parse(arm)[0])
        cond = sfx or "on"
        dps, tps, width, rebuilt = SHAPE[base]
        a, b = LINE[cond]
        rows, mrows = [], []
        for r in rec["rows"]:
            n = r["predicted_n"]
            s = n - 1 if base == "baseline" else round((n - 1) / tps)
            acc = n - 1 - s
            dn = round((width - 1) * s)
            w = 1 + dn / s
            rest = a + b * w + rng.gauss(0, model["noise"])
            if base == T:
                rest += model["e_off"] if cond == "g0" else model["e_on"]
            if cond == "r0":
                rest += model["inc"] if base == "spec-mtpe-n2" else model["inc_t"]
            dur = dps * s
            r.update(predicted_ms=rest * s + dur, draft_n=dn, draft_n_accepted=acc)
            rows.append(r)
            mrows.append({"dur": dur, "reused": 0 if cond == "r0" else round((1 - rebuilt) * s)})
        rec["server_env"] = D.env_of(arm)
        if edit:
            edit(rec)
        log = f.parent / rec["server_log"]
        log.parent.mkdir(exist_ok=True)
        log.write_text(f1_log(arm, rows, mrows, cond == "r0"))
        f.write_text(json.dumps(rec))
    env = (d / "env.txt").read_text()
    (d / "env.txt").write_text(env + f"positive control: pass /r/results/pilot/fload_x commit {'a' * 40}\n"
                               f"git: {'a' * 40} 0 modified tracked files\n")
    return d


def report(d):
    return TD.report(d)


def part(out: str, head: str) -> str:
    return out[out.index(head):]


class TheF1Reading(unittest.TestCase):

    def run_model(self, **m):
        with tempfile.TemporaryDirectory() as t:
            return report(build_f1(Path(t) / "f1_x", model_of(**m)))

    def test_the_resets_carry_it(self):
        rc, out = self.run_model(e_on=1.5, e_off=0.1, inc=0.4)
        self.assertEqual(rc, 0, out)
        self.assertIn("# Phase F, F1, f1_x: 100 of 100 cells counted", out)
        self.assertIn("One family, Bonferroni over its 2 contrasts in milliseconds a step, z_G, z_R: 97.5 % "
                      "intervals.", out)
        v = part(out, "## Verdicts")
        self.assertIn("- z_G: above 0", v)
        self.assertIn("- z_R: below 0", v)
        self.assertIn("| above 0 | below 0 | the backend's handling of a changed graph (the eager step, the capture, "
                      "the update) carries most of the excess |", v)
        self.assertIn("- what would have to change before truncation is tested again: the backend's handling of a "
                      "graph whose shape changed", v)
        self.assertIn("- none for later phases' settings: depth 1 without truncation stays", v)
        self.assertIn("- 1. z_G shown above 0, and spec-mtpe-n2-p30-g0's excess at most 0.5 ms: holds", v)
        self.assertIn("- 2. z_R shown below 0, and spec-mtpe-n2-r0's rest above spec-mtpe-n2's by at most 1.5 ms: "
                      "holds", v)
        self.assertRegex(v, r"- 3\. spec-mtpe-n2-g0 runs at no less than 0\.70 of spec-mtpe-n2 \(decode-rate ratio, "
                            r"point estimate 0\.8\d+\): holds")
        z = re.search(r"^\| z_G \| 10 \| 40 \| (-?[\d.]+) \|", out, re.M)
        self.assertAlmostEqual(float(z.group(1)), 1.5 / 2 - 0.1, delta=0.03)
        z = re.search(r"^\| z_R \| 10 \| 40 \| (-?[\d.]+) \|", out, re.M)
        # c is the excess time over the rebuilt steps, 1.5 / 0.3; half of it, 2.5
        self.assertAlmostEqual(float(z.group(1)), 0.4 - 2.5, delta=0.05)
        c = float(re.search(r"- z_R, block 0: c = [\d.]+ ms of excess / \d+ rebuilt steps = ([\d.]+) ms", out).group(1))
        self.assertAlmostEqual(c, 5.0, delta=0.05)

    def test_llamas_rebuild_carries_it(self):
        # graphs off removes nothing; reuse off adds 2.5 ms to every step
        rc, out = self.run_model(e_on=1.2, e_off=1.2, inc=2.5)
        v = part(out, "## Verdicts")
        self.assertIn("- z_G: below 0", v)
        self.assertIn("- z_R: above 0", v)
        self.assertIn("| below 0 | above 0 | llama's rebuild of the graph carries most of it |", v)
        self.assertIn("again: llama's rebuild", v)
        self.assertIn("- 1. z_G shown above 0, and spec-mtpe-n2-p30-g0's excess at most 0.5 ms: fails", v)
        self.assertIn("- 1a. z_G is shown above 0", v)
        self.assertRegex(v, r"- 1b\. spec-mtpe-n2-p30-g0's excess, point estimate 1\.\d+ ms, at most 0\.5 ms: fails")
        self.assertRegex(v, r"- 2b\. spec-mtpe-n2-r0's rest less spec-mtpe-n2's, point estimate 2\.\d+ ms, at most "
                            r"1\.5 ms \(read as: [^)]*\): fails")

    def test_the_excess_vanishing_with_graphs_off_and_reuse_off_adding_more_than_half(self):
        rc, out = self.run_model(e_on=1.5, e_off=0.0, inc=3.5)
        v = part(out, "## Verdicts")
        self.assertIn("| above 0 | above 0 | neither the backend's handling of a changed graph nor llama's rebuild "
                      "carries most of it; how much the comparison carries is in the split described below |", v)
        self.assertIn("again: neither", v)

    def test_both_below_decides_nothing(self):
        rc, out = self.run_model(e_on=1.5, e_off=1.5, inc=0.0)
        v = part(out, "## Verdicts")
        self.assertIn("| below 0 | below 0 | the model these readings rest on does not hold; not decided |", v)
        self.assertIn("again: not decided by this run", v)

    def test_neither_is_not_decided(self):
        rc, out = self.run_model(e_on=1.5, e_off=0.75, inc=0.4)
        v = part(out, "## Verdicts")
        self.assertIn("- z_G: neither", v)
        self.assertIn("| neither | below 0 | not decided (z_G neither, z_R below 0) |", v)

    def test_the_split_and_the_described_comparisons(self):
        rc, out = self.run_model(e_on=1.5, e_off=0.3, inc=0.4, inc_t=0.28)
        s = part(out, "## What a rebuilt step costs here")
        c = float(re.search(r"rebuilt share: [\d.]+ / [\d.]+ = ([\d.]+) ms", s).group(1))
        self.assertAlmostEqual(c, 5.0, delta=0.1)
        b = float(re.search(r"llama's rebuild, spec-mtpe-n2-p30-g0's excess over its rebuilt share: [\d.]+ / "
                            r"[\d.]+ = ([\d.]+) ms", s).group(1))
        self.assertAlmostEqual(b, 1.0, delta=0.1)
        x = float(re.search(r"the rebuild and the comparison, spec-mtpe-n2-r0's rest less spec-mtpe-n2's: "
                            r"([\d.]+) ms", s).group(1))
        self.assertAlmostEqual(x, 0.4, delta=0.02)
        self.assertRegex(s, r"the resets, what remains: 4\.\d+ ms")
        self.assertRegex(s, r"spec-mtpe-n2-p30-r0's rest less spec-mtpe-n2-p30's: 0\.2\d+ ms; the model's, the share "
                            r"of steps spec-mtpe-n2-p30 did not rebuild times spec-mtpe-n2-r0's increase: 0\.2\d+ ms")
        self.assertIn("- the graphs-off line's slope over the graphs-on line's: 1.45", out)
        for head in ("## Decode-rate ratio to no speculation (described, 40 prompts)",
                     "## Graphs off against graphs on, what the graphs are worth here (described)",
                     "## Rate-ratio interactions (described)", "## Steps and rebuilt graphs (described)",
                     "## Responses with the graphs off against on (described)", "## Crashes by arm (described)"):
            self.assertIn(head, out)
        self.assertIn("| spec-mtpe-n2-g0 | baseline-g0 | 10 |", out)
        self.assertIn("| spec-mtpe-n2-p30-g0 | spec-mtpe-n2-g0 | 10 |", out)
        self.assertIn("| baseline-g0 | baseline | 10 |", out)
        self.assertRegex(out, r"\| spec-mtpe-n2-p30 \| \d+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \| 0\.30\d "
                              r"\|")
        self.assertRegex(out, r"\| spec-mtpe-n2-r0 \| \d+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \| 1\.000 \|")
        self.assertIn("- spec-mtpe-n2-g0 against spec-mtpe-n2: the same text and token count in 400 of 400 requests",
                      out)
        self.assertIn("the -g0 arms crashed in 0 of 40 attempts (0.000), their graphs-on arms in 0 of 40 (0.000): "
                      "not less often", out)

    def test_crashes_by_arm_and_whether_the_g0_arms_crashed_less_often(self):
        crash = {("spec-mtpe-n2", 3, "first"), (T, 5, "first")}
        with tempfile.TemporaryDirectory() as t:
            d = build_f1(Path(t) / "f1_x", crash=crash, retried={("spec-mtpe-n2", 3, "retry"), (T, 5, "retry")})
            rc, out = report(d)
        c = part(out, "## Crashes by arm (described)")
        self.assertIn("- spec-mtpe-n2: 1 of 11 attempts crashed, in blocks [3]; 0 with an Xid 109 against its server", c)
        self.assertIn("the -g0 arms crashed in 0 of 40 attempts (0.000), their graphs-on arms in 2 of 42 (0.048): "
                      "less often", c)

    def test_a_cell_needs_its_untruncated_widths_half_a_token_apart(self):
        a, b, p = {"width": 2.0, "rest": 10.0}, {"width": 2.5, "rest": 11.0}, {"width": 2.25, "rest": 11.0}
        self.assertEqual(D.f_excess(p, a, b), 0.5)
        self.assertIsNone(D.f_excess(p, a, {"width": 2.499, "rest": 11.0}))
        self.assertEqual(D.f_excess(p, b, a), 0.5)
        self.assertEqual(D.F_MIN_SPREAD, 0.5)

        def narrow(rec):
            if rec["arm"] == "spec-mtpe-n2" and rec["repeat"] == 2:
                r = rec["rows"][4]
                r["draft_n"] = r["predicted_n"] - 1 - r["draft_n_accepted"]   # width 2, as depth 1's
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build_f1(Path(t) / "f1_x", edit=narrow))
        self.assertIn("- z_G: 1 prompt-block cells whose untruncated requests' widths differ by less than 0.5", out)
        self.assertIn("- z_R: 1 prompt-block cells whose untruncated requests' widths differ by less than 0.5", out)
        self.assertRegex(out, r"\| z_G \| 10 \| 40 \|")

    def test_a_block_whose_statistics_do_not_pair_is_left_out_of_its_contrasts(self):
        with tempfile.TemporaryDirectory() as t:
            d = build_f1(Path(t) / "f1_x")
            log = d / "sq1" / "server_logs" / "spec-mtpe-n2-g0__rep4.log"
            text = log.read_text()
            log.write_text(text[:text.rindex("I spec common_specu: statistics")])
            rc, out = report(d)
        self.assertIn("- z_G: blocks [4] left out: a counted arm-run's log lines do not pair with its requests", out)
        self.assertRegex(out, r"\| z_G \| 9 \| 40 \|")
        self.assertRegex(out, r"\| z_R \| 10 \| 40 \|")
        self.assertNotIn("not counted: rep4 spec-mtpe-n2-g0", out)

    def test_c_is_per_block_from_its_rebuilt_share(self):
        # the truncated arm rebuilds twice as often in block 0: c halves there
        with tempfile.TemporaryDirectory() as t:
            d = build_f1(Path(t) / "f1_x")
            log = d / "sq1" / "server_logs" / f"{T}__rep0.log"
            text = log.read_text()
            vals = [int(x) for x in re.findall(r"graphs reused =\s+(\d+)", text)]
            rec = json.loads((d / "sq1" / f"{T}__rep0.json").read_text())
            steps = [r["predicted_n"] - 1 - r["draft_n_accepted"] for r in rec["rows"]]
            new = [vals[0]]
            for s in steps:
                new.append(new[-1] + round(0.4 * s))           # rebuilt share 0.6
            it = iter(new)
            log.write_text(re.sub(r"graphs reused =\s+\d+", lambda m_: f"graphs reused = {next(it):10d}", text))
            rc, out = report(d)
        c0 = float(re.search(r"- z_R, block 0: c = [\d.]+ ms of excess / \d+ rebuilt steps = ([\d.]+) ms", out).group(1))
        c1 = float(re.search(r"- z_R, block 1: c = [\d.]+ ms of excess / \d+ rebuilt steps = ([\d.]+) ms", out).group(1))
        self.assertAlmostEqual(c0, c1 / 2, delta=0.1)

    def test_c_is_step_weighted_throughout(self):
        """Two prompts in one block: the truncated arm's excess 1.0 ms over 100 steps,
        10 of them rebuilt, and 3.0 ms over 300 steps, 150 rebuilt. Step-weighted
        throughout, c is (100 + 900) / 160 = 6.25 ms; the mean excess over the
        step-weighted share would give 5.0, over the mean share 6.67, and the mean
        of each prompt's own c 8.0."""
        def req(rest, width, steps=200, reused=196):
            return {"rest": rest, "width": width, "steps": steps, "reused": reused}
        cells = {}
        for rep in (0, 1):
            cells[(rep, "spec-mtpe-n1")] = {"_f1": {"a": req(10.0, 2.0), "b": req(10.0, 2.0)}}
            cells[(rep, "spec-mtpe-n2")] = {"_f1": {"a": req(11.0, 3.0), "b": req(11.0, 3.0)}}
            cells[(rep, T)] = {"_f1": {"a": req(11.5, 2.5, 100, 90), "b": req(13.5, 2.5, 300, 150)}}
            cells[(rep, "spec-mtpe-n2-r0")] = {"_f1": {"a": req(13.0, 3.0), "b": req(11.5, 3.0)}}
        fv = D.f_values(cells, ["a", "b"])["z_R"]
        self.assertEqual(fv["c"][0], (1000.0, 160, 6.25))
        self.assertEqual(fv["vals"][(0, "a")], 2.0 - 6.25 / 2)
        self.assertEqual(fv["vals"][(1, "b")], 0.5 - 6.25 / 2)
        self.assertEqual(fv["side"][(0, "a")], 2.0)
        # a cell whose untruncated widths are too close leaves the block's sums and z_R
        cells[(1, "spec-mtpe-n2")]["_f1"]["b"] = req(11.0, 2.4)
        cells.pop((0, "spec-mtpe-n1-g0"), None)
        fv = D.f_values(cells, ["a", "b"])["z_R"]
        self.assertEqual(fv["c"][1], (100.0, 10, 10.0))
        self.assertNotIn((1, "b"), fv["vals"])
        self.assertEqual(fv["narrow"], 1)

    def test_four_blocks_with_every_arm_of_the_contrast(self):
        skip = {("spec-mtpe-n1-g0", r) for r in range(7)}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build_f1(Path(t) / "f1_x", skip=skip))
        v = part(out, "## Verdicts")
        self.assertIn("- z_G: not judged: 3 blocks with a value, fewer than 4 (3 in which all its arms counted)", v)
        self.assertIn("- z_R: below 0", v)
        self.assertIn("- 1. not scored: 3 blocks with a value, fewer than 4 (3 in which all its arms counted)", v)
        self.assertIn("not decided: z_G not judged", v)
        skip = {("spec-mtpe-n1", r) for r in range(7)}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build_f1(Path(t) / "f1_x", skip=skip))
        # c needs spec-mtpe-n1's line: z_R's four arms
        self.assertIn("- z_R: not judged: 3 blocks with a value, fewer than 4 (3 in which all its arms counted)",
                      part(out, "## Verdicts"))
        self.assertEqual(D.F_CONTRASTS["z_R"], ("spec-mtpe-n2", "spec-mtpe-n2-r0", T, "spec-mtpe-n1"))
        self.assertEqual(len(D.F_CONTRASTS["z_G"]), 6)

    def test_a_failing_arm_leaves_its_contrast_and_prediction_unscored(self):
        crash = {(f"{T}-g0", r, a) for r in (2, 6) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build_f1(Path(t) / "f1_x", crash=crash,
                                      retried={(f"{T}-g0", r, "retry") for r in (2, 6)}))
        v = part(out, "## Verdicts")
        self.assertIn(f"- {T}-g0: failing in this run (crashes in blocks [2, 6]); predictions not scored", v)
        self.assertIn(f"- z_G: not judged: {T}-g0 failing or crashing", v)
        self.assertIn(f"- 1. not scored: {T}-g0 failing or crashing", v)
        self.assertIn("- z_R: below 0", v)
        crash = {("spec-mtpe-n2-g0", r, a) for r in (1, 4) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build_f1(Path(t) / "f1_x", crash=crash,
                                      retried={("spec-mtpe-n2-g0", r, "retry") for r in (1, 4)}))
        self.assertIn("- 3. not scored: spec-mtpe-n2-g0 failing or crashing", out)
        # c needs spec-mtpe-n1: failing, it leaves z_R unscored too
        crash = {("spec-mtpe-n1", r, a) for r in (1, 4) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            rc, out = report(build_f1(Path(t) / "f1_x", crash=crash,
                                      retried={("spec-mtpe-n1", r, "retry") for r in (1, 4)}))
        self.assertIn("- z_R: not judged: spec-mtpe-n1 failing or crashing", out)
        self.assertIn("- 2. not scored: spec-mtpe-n1 failing or crashing", out)

    def test_a_baseline_g0_xid_excuses_the_others(self):
        crash = {(T, r, a) for r in (2, 6) for a in ("first", "retry")}
        with tempfile.TemporaryDirectory() as t:
            d = build_f1(Path(t) / "f1_x", crash=crash, retried={(T, r, "retry") for r in (2, 6)})
            xs = [xid_line(TD.pid_of("f1", T, r, a)) for r in (2, 6) for a in ("first", "retry")]
            (d / "kernel.log").write_text("".join(xs))
            rc, out = report(d)
            self.assertIn(f"- {T}: crashing in this run", out)
            (d / "kernel.log").write_text("".join(xs) + xid_line(TD.pid_of("f1", "baseline-g0", 3)))
            rc, out = report(d)
        self.assertNotIn(f"- {T}: crashing in this run", out)
        self.assertIn("- z_G: above 0", out)

    def test_no_verdicts_without_a_passing_control(self):
        with tempfile.TemporaryDirectory() as t:
            d = build_f1(Path(t) / "f1_x")
            env = (d / "env.txt").read_text()
            (d / "env.txt").write_text(env.replace("positive control: pass", "positive control: fail"))
            rc, out = report(d)
        self.assertEqual(rc, 1)
        self.assertIn("env.txt records no passing positive control from a Phase F load pilot", out)
        self.assertIn("- none for later phases' settings: depth 1 without truncation stays", out)
        self.assertRegex(out, r"\| z_G \| 10 \| 40 \| [\d.]+ \| .* \| no verdicts in this run \|")


class WhatCountsInF1(unittest.TestCase):

    def first(self, edit_of: dict):
        """The first attempt's (counted, why, kind) for each (arm, block) edited."""
        with tempfile.TemporaryDirectory() as t:
            d = build_f1(Path(t) / "f1_x")
            for (arm, rep), fn in edit_of.items():
                f = d / "sq1" / f"{arm}__rep{rep}.json"
                rec = json.loads(f.read_text())
                fn(rec, d / "sq1" / rec["server_log"])
                f.write_text(json.dumps(rec))
            data, _ = D.load(d)
        first = {k: data["attempts"][(k[1], k[0])][0] for k in edit_of}
        return {k: (a["ok"], a["why"], a["kind"]) for k, a in first.items()}

    def test_the_registered_run_counts_every_arm_run(self):
        with tempfile.TemporaryDirectory() as t:
            data, problems = D.load(build_f1(Path(t) / "f1_x"))
        self.assertEqual(problems, [])
        self.assertEqual(len(data["cells"]), 100)

    def test_the_environment_its_arm_sets_and_no_other(self):
        def setenv(env):
            return lambda r, log: r.update(server_env=env)
        got = self.first({("spec-mtpe-n2-g0", 1): setenv({}),
                          ("baseline", 2): setenv({"GGML_CUDA_DISABLE_GRAPHS": "1"}),
                          ("spec-mtpe-n2", 3): setenv({"GGML_CUDA_GRAPH_DEBUG": "1"}),
                          ("spec-mtpe-n1", 4): setenv({"LLAMA_TRACE": "1"}),
                          ("spec-mtpe-n2-r0", 5): setenv({"LLAMA_GRAPH_REUSE_DISABLE": "1",
                                                           "GGML_CUDA_DISABLE_GRAPHS": "1"}),
                          (T, 6): setenv({"error": "unreadable"}),
                          ("baseline-g0", 7): setenv({"GGML_CUDA_DISABLE_GRAPHS": "0"}),
                          ("spec-mtpe-n1-g0", 8): setenv({"GGML_CUDA_DISABLE_GRAPHS": "1", "OMP_NUM_THREADS": "8"})})
        self.assertEqual(got[("spec-mtpe-n2-g0", 1)], (False, "its server's environment shows {}, not the registered "
                                                             "{'GGML_CUDA_DISABLE_GRAPHS': '1'}", None))
        for k in (("baseline", 2), ("spec-mtpe-n2", 3), ("spec-mtpe-n1", 4), ("spec-mtpe-n2-r0", 5), (T, 6),
                  ("baseline-g0", 7)):
            with self.subTest(k=k):
                self.assertFalse(got[k][0])
                self.assertRegex(got[k][1], r"^its server's environment shows")
        self.assertEqual(got[("spec-mtpe-n1-g0", 8)], (True, "", None))

    def test_the_argv_has_lv_4(self):
        def lv(v):
            def f(r, log):
                r["argv"][r["argv"].index("-lv") + 1] = v
            return f
        got = self.first({("baseline", 1): lv("5"), (T, 2): lv("3")})
        self.assertEqual(got[("baseline", 1)], (False, "its argv does not have -lv 4", None))
        self.assertEqual(got[(T, 2)], (False, "its argv does not have -lv 4", None))

    def test_the_logs_graph_reuse(self):
        def drop_disabled(r, log):
            log.write_text(log.read_text().replace("graph reuse disabled", "graph reuse on"))

        def reuse(r, log):
            log.write_text(re.sub(r"graphs reused =\s+0\n", "graphs reused =          1\n", log.read_text(), count=1))

        def none_reused(r, log):
            log.write_text(re.sub(r"graphs reused =\s+\d+", "graphs reused =          0", log.read_text()))

        def one_line_short(r, log):
            text = log.read_text()
            i = text.rindex("graphs reused")
            log.write_text(text[:text.rindex("\n", 0, i) + 1] + text[text.index("\n", i) + 1:])
        got = self.first({("spec-mtpe-n2-r0", 1): drop_disabled, (f"{T}-r0", 2): reuse,
                          ("spec-mtpe-n2", 3): none_reused, ("baseline-g0", 4): none_reused,
                          ("spec-mtpe-n1", 5): one_line_short, ("spec-mtpe-n2-r0", 6): one_line_short})
        self.assertEqual(got[("spec-mtpe-n2-r0", 1)], (False, "its log does not show `graph reuse disabled`", None))
        self.assertEqual(got[(f"{T}-r0", 2)], (False, "its log shows `graphs reused` above 0 after a request (1)",
                                               None))
        self.assertEqual(got[("spec-mtpe-n2", 3)], (False, "its log shows `graphs reused = 0` after its last request, "
                                                           "not above 0", None))
        self.assertEqual(got[("baseline-g0", 4)][0], False)
        self.assertEqual(got[("spec-mtpe-n1", 5)], (False, "its log has 40 `graphs reused` lines, not one after each "
                                                           "of its 41 requests", None))
        self.assertFalse(got[("spec-mtpe-n2-r0", 6)][0])

    def test_phase_es_checks_apply(self):
        def params(**kw):
            return lambda r, log: r["server_log_facts"]["spec_params"].update(kw)

        def drafted_little(r, log):
            for x in r["rows"]:
                x["draft_n"] = 0
            r["rows"][0]["draft_n"] = 1
        got = self.first({("spec-mtpe-n2-g0", 1): params(backend_sampling="0"), (f"{T}-r0", 2): params(p_min="0.00"),
                          (f"{T}-g0", 3): drafted_little})
        self.assertEqual(got[("spec-mtpe-n2-g0", 1)][:2], (False, "its log shows parameters {'backend_sampling': '0'}, "
                                                                  "not the registered {'n_max': 2, 'n_min': 1, "
                                                                  "'p_min': 0, 'backend_sampling': 1}"))
        self.assertFalse(got[(f"{T}-r0", 2)][0])
        self.assertEqual(got[(f"{T}-g0", 3)][2], "collapse")

    def test_baseline_g0_is_retried_as_a_baseline(self):
        crash = {("baseline-g0", 2, "first"), ("baseline-g0", 2, "retry")}
        with tempfile.TemporaryDirectory() as t:
            d = build_f1(Path(t) / "f1_x", crash=crash, retried={("baseline-g0", 2, "retry")})
            self.assertEqual(D.retries(d, 2), [("baseline-g0", 2)])


class ThePredictionsAsRegistered(unittest.TestCase):

    def verdict(self, g=(0.6, 0.2, 1.0), r=(-1.0, -1.5, -0.5), off=0.3, inc=1.0, p3=0.8, why=None):
        def c(e, side, word):
            return {"e": {"m": e[0], "lo": e[1], "hi": e[2]}, "side": {"m": side}, "why": None, "word": word}
        v = {"f": {"z_G": c(g, off, D.f_verdict({"m": g[0], "lo": g[1], "hi": g[2]})),
                   "z_R": c(r, inc, D.f_verdict({"m": r[0], "lo": r[1], "hi": r[2]}))},
             "p3": {"m": math.log(p3)}, "p3_why": why}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            D.print_f1(v, {}, {})
        return part(buf.getvalue(), "## Predictions")

    def test_the_thresholds(self):
        self.assertEqual((D.F_P1_EXCESS, D.F_P2_INCREASE, D.F_P3_RATIO), (0.5, 1.5, 0.70))
        text = section("Phase F")
        self.assertIn("`spec-mtpe-n2-p30-g0`'s excess is at most 0.5 ms (point estimate;", text)
        self.assertIn("`spec-mtpe-n2-r0`'s rest exceeds `spec-mtpe-n2`'s by at most 1.5 ms (point estimate;", text)
        self.assertIn("`spec-mtpe-n2-g0` runs at no less than 0.70 of `spec-mtpe-n2` (decode-rate ratio, point "
                      "estimate)", text)
        self.assertIn("One family, Bonferroni over the two, 97.5 % intervals", text)
        self.assertAlmostEqual(D.F_LEVEL, 0.975)

    def test_each_part(self):
        p = self.verdict()
        self.assertIn("- 1. z_G shown above 0, and spec-mtpe-n2-p30-g0's excess at most 0.5 ms: holds", p)
        self.assertIn("- 2. z_R shown below 0, and spec-mtpe-n2-r0's rest above spec-mtpe-n2's by at most 1.5 ms: holds",
                      p)
        self.assertIn("(decode-rate ratio, point estimate 0.8000): holds", p)
        self.assertIn("- 1. z_G shown above 0, and spec-mtpe-n2-p30-g0's excess at most 0.5 ms: fails",
                      self.verdict(off=0.51))
        self.assertIn("at most 0.5 ms: holds", self.verdict(off=0.5))
        p = self.verdict(g=(0.6, -0.1, 1.0))
        self.assertIn("- 1a. z_G is shown above 0 (0.600 ms, 97.5 % -0.100 to 1.000): fails", p)
        self.assertIn("at most 0.5 ms: fails, both parts below", p)
        self.assertIn("1.5 ms: fails, both parts below", self.verdict(inc=1.51))
        self.assertIn("1.5 ms: holds, both parts below", self.verdict(inc=1.5))
        p = self.verdict(r=(-1.0, -1.5, 0.1))
        self.assertIn("- 2a. z_R is shown below 0 (-1.000 ms, 97.5 % -1.500 to 0.100): fails", p)
        self.assertIn("1.5 ms: fails, both parts below", p)
        self.assertIn("point estimate 0.6990): fails", self.verdict(p3=0.699))
        self.assertIn("point estimate 0.7010): holds", self.verdict(p3=0.701))
        self.assertIn("- 3. not scored: x", self.verdict(why="x"))


# ------------------------------------------------------------------ the driver --
class TheReviewsFixes(unittest.TestCase):
    """The fixes two reviews of the harness asked for, each with what it guards."""

    def test_a_contrast_not_judged_says_why_its_blocks_gave_no_value(self):
        def req(rest, width, steps=200, reused=150):
            return {"rest": rest, "width": width, "steps": steps, "reused": reused}
        cells = {}
        for rep in range(5):
            n2w = 2.2 if rep == 2 else 3.0
            tr = 200 if rep == 1 else 150
            cells[(rep, "spec-mtpe-n1")] = {"_f1": {t: req(10.0, 2.0) for t in "ab"}}
            cells[(rep, "spec-mtpe-n2")] = {"_f1": {t: req(11.0, n2w) for t in "ab"}}
            cells[(rep, T)] = {"_f1": {t: req(11.5, 2.5, 200, tr) for t in "ab"}}
            cells[(rep, "spec-mtpe-n2-r0")] = {"_f1": None if rep == 0 else {t: req(11.2, 3.0) for t in "ab"}}
        fv = D.f_values(cells, ["a", "b"])["z_R"]
        self.assertEqual((fv["unread"], fv["no_c"], fv["no_cell"], fv["counted"]), ([0], [1], [2], [0, 1, 2, 3, 4]))
        e = D.f_estimate(fv["vals"], D.F_LEVEL)
        self.assertEqual(D.f_why("z_R", e, {}, {}, fv),
                         "2 blocks with a value, fewer than 4 (5 in which all its arms counted; a counted arm-run's "
                         "log lines not pairing with its requests in blocks [0]; no c, its rebuilt steps 0 or fewer "
                         "in blocks [1]; no cell whose untruncated widths are 0.5 apart in blocks [2])")

    def test_a_request_reusing_more_graphs_than_its_steps_does_not_pair(self):
        with tempfile.TemporaryDirectory() as t:
            d = build_f1(Path(t) / "f1_x")
            rec = json.loads((d / "sq1" / f"{T}__rep0.json").read_text())
            log = d / "sq1" / rec["server_log"]
            text = log.read_text()
            vals = [int(x) for x in re.findall(r"graphs reused =\s+(\d+)", text)]
            s0 = rec["rows"][0]["predicted_n"] - 1 - rec["rows"][0]["draft_n_accepted"]
            # the first request's reuse jumps above its steps; every later count by as much
            jump = vals[0] + s0 + 3 - vals[1]
            it = iter([vals[0]] + [v + jump for v in vals[1:]])
            log.write_text(re.sub(r"graphs reused =\s+\d+", lambda m_: f"graphs reused = {next(it):10d}", text))
            data, _ = D.load(d)
            self.assertIn((0, T), data["cells"])
            self.assertIsNone(D.f_requests(data["cells"][(0, T)]))
            rc, out = report(d)
        self.assertIn("- z_G: blocks [0] left out: a counted arm-run's log lines do not pair with its requests", out)
        self.assertIn("- z_R: blocks [0] left out: a counted arm-run's log lines do not pair with its requests", out)

    def test_a_g0_arm_shows_no_graph_line_in_its_whole_log(self):
        m = control_module()
        for k in ("warmup_complete", "warmup_reset", "update_failed", "graph_id_reused"):
            arm = "spec-mtpe-n1-g0"
            d = write_fpilot(Path(scratch()) / "fload_x",
                             edit={arm: lambda r: r["log_graph_facts"]["whole_log"].update({k: 1})})
            with self.subTest(k=k):
                self.assertEqual(m.control(d)["reasons"],
                                 [f"{arm}: graphs off and its whole log shows CUDA graph lines {{'{k}': 1}}"])
        d = write_fpilot(Path(scratch()) / "fload_y", edit={"baseline": lambda r: r["log_graph_facts"].pop("whole_log")})
        self.assertRegex(m.control(d)["reasons"][0], r"^baseline: not 2 requests with their server counts")
        self.assertEqual(m.control(write_fpilot(Path(scratch()) / "fload_z"))["verdict"], "pass")

    def test_a_run_once_more_completes_on_the_same_libraries(self):
        m = control_module()
        pid = 7000 + F_ARMS.index(T)
        for kw, why in (({"marker": ("RUN_FAILED.json",)}, f"{T}: f1_retry_{T} did not write RUN_COMPLETE.json alone"),
                        ({"marker": ()}, f"{T}: f1_retry_{T} did not write RUN_COMPLETE.json alone"),
                        ({"marker": ("RUN_COMPLETE.json", "RUN_FAILED.json")},
                         f"{T}: f1_retry_{T} did not write RUN_COMPLETE.json alone"),
                        ({"libs": {"libllama.so": "m" * 64}},
                         f"{T}: f1_retry_{T} ran with other server libraries than the first round")):
            d = write_fpilot(Path(scratch()) / "fload_x", crash=[T], kernel=xid_line(pid))
            write_retry(d, T, **kw)
            with self.subTest(kw=kw):
                self.assertEqual(m.control(d)["reasons"], [why])

    def test_the_control_is_of_the_runs_commit(self):
        with tempfile.TemporaryDirectory() as t:
            d = build_f1(Path(t) / "f1_x")
            env = (d / "env.txt").read_text()
            (d / "env.txt").write_text(env.replace(f"git: {'a' * 40} ", f"git: {'b' * 40} "))
            rc, out = report(d)
            self.assertEqual(rc, 1)
            self.assertIn(f"env.txt's positive control is of commit {'a' * 40}, the run's {'b' * 40}", out)
            (d / "env.txt").write_text(env.replace(f"git: {'a' * 40} 0 modified tracked files\n", ""))
            rc, out = report(d)
        self.assertIn(f"env.txt's positive control is of commit {'a' * 40}, the run's is not recorded", out)

    def test_prediction_2b_says_how_it_is_read(self):
        p = ThePredictionsAsRegistered().verdict(inc=-0.3)
        self.assertIn("- 2b. spec-mtpe-n2-r0's rest less spec-mtpe-n2's, point estimate -0.300 ms, at most 1.5 ms "
                      "(read as: the difference's point estimate is at most 1.5 ms, a negative one included): holds", p)

    def test_a_trace_line_is_counted_once_at_level_5(self):
        m = pilot_runner()
        rows, _ = m.log_graph_counts(debug_log(debug_accepted=True), 2, 1)
        self.assertEqual([r["log_trace_lines"] for r in rows], [21, 31])
        rows, _ = m.log_graph_counts(debug_log(), 2, 1)
        self.assertEqual([r["log_trace_lines"] for r in rows], [20, 30])


class TheDriverRunsF1(unittest.TestCase):
    """bench/run_d.sh's f1 and load-f1 under tests/test_phase_d.py's stub kit,
    its repository a git checkout so the control's commit can be compared."""

    limit = 240

    def kit(self):
        t = Path(scratch())
        TD.TheDriverUnderStubs().kit(t)
        (t / "write_fpilot.py").write_text(FPILOT_WRITER.replace('Path(sys.argv[2])', repr(str(t / "state")).join(
            ("Path(", ")"))))
        (t / "state" / "f1_counts.json").write_text(json.dumps({a: default_pilot_counts(a) for a in F_ARMS}))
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
        d = write_fpilot(t / "repo" / "results" / "pilot" / "fload_20261208_000000",
                         server_bin=str(t / "repo" / "llama.cpp" / "build" / "bin" / "llama-server"),
                         target=str(next((t / "repo" / "models" / "UD-IQ4_XS").glob("*00001-of-00002.gguf"))),
                         sha=self.head(t), **kw)
        subprocess.run([sys.executable, str(t / "repo" / "bench" / "f_control.py"), str(d)], cwd=t / "repo",
                       capture_output=True)
        return d

    def test_the_load_pilot_of_f1(self):
        t = self.kit()
        p = self.drive(t, D_PILOT="load-f1", GGML_CUDA_DISABLE_GRAPHS="1", LLAMA_GRAPH_REUSE_DISABLE="1",
                       GGML_CUDA_GRAPH_DEBUG="1", LLAMA_TRACE="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        out = next((t / "repo" / "results" / "pilot").glob("fload_*"))
        self.assertTrue((out / "RUN_COMPLETE").exists())
        env = (t / "state" / "env_f1").read_text()
        self.assertIn("BENCH_ARMS=" + ",".join(F_ARMS) + "\n", env)
        for k in ("BENCH_LOAD_PILOT=on", "BENCH_REPEATS=1", "BENCH_ORDER=cyclic", "BENCH_THINK=on",
                  "BENCH_LOG_VERBOSITY=5", "BENCH_GRAPH_DEBUG=on"):
            self.assertIn(k + "\n", env)
        self.assertNotRegex(env, r"(?m)^(GGML_|LLAMA_(?!SERVER_BIN))")
        self.assertFalse((out / "telemetry.csv").exists())
        self.assertFalse((out / "host.log").exists())
        self.assertTrue((out / "argv_check.txt").exists())
        self.assertIn("10 arms, 0 differences", (out / "argv_check.txt").read_text())
        self.assertRegex((out / "env.txt").read_text(), r"(?m)^pilot: load-f1 ")
        self.assertEqual((out / "retries_1.txt").read_text(), "")

    def test_the_chain_pilot_control_run(self):
        t = self.kit()
        (t / "state" / "mode_f1").write_text("f1pilot")
        p = self.drive(t, D_PILOT="load-f1")
        self.assertEqual(p.returncode, 0, p.stderr)
        pilot = next((t / "repo" / "results" / "pilot").glob("fload_*"))
        c = subprocess.run([sys.executable, "bench/f_control.py", str(pilot)], cwd=t / "repo", capture_output=True,
                           text=True)
        self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
        p = self.drive(t, D_RUN="f1", GGML_CUDA_DISABLE_GRAPHS="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        out = next((t / "repo" / "results").glob("f1_*"))
        self.assertIn(f"positive control: pass {pilot} commit {self.head(t)}", (out / "env.txt").read_text())
        env = (t / "state" / "env_sq1").read_text()
        self.assertIn("BENCH_ARMS=" + ",".join(F_ARMS) + "\n", env)
        for k in ("BENCH_REPEATS=10", "BENCH_ORDER=williams", "BENCH_SCHEDULE_SEED=20261214",
                  "BENCH_LOG_VERBOSITY=4"):
            self.assertIn(k + "\n", env)
        self.assertNotIn("BENCH_GRAPH_DEBUG", env)
        self.assertNotIn("GGML_CUDA_DISABLE_GRAPHS", env)
        self.assertIn("10 arms, 0 differences", (out / "argv_check.txt").read_text())

    def test_an_xid_109_crash_in_the_pilot_runs_once_more(self):
        t = self.kit()
        pid = 7000 + F_ARMS.index(T)
        (t / "state" / "mode_f1").write_text("f1pilot")
        (t / "state" / f"mode_f1_retry_{T}").write_text("f1pilot")
        (t / "state" / "f1_crash").write_text(T)
        (t / "state" / "journal").write_text(xid_line(pid))
        p = self.drive(t, D_PILOT="load-f1")
        self.assertEqual(p.returncode, 0, p.stderr)
        pilot = next((t / "repo" / "results" / "pilot").glob("fload_*"))
        self.assertEqual((pilot / "retries_1.txt").read_text(), f"{T}\n")
        env = (t / "state" / f"env_f1_retry_{T}").read_text()
        for k in (f"BENCH_ARMS={T}", "BENCH_LOAD_PILOT=on", "BENCH_LOG_VERBOSITY=5", "BENCH_GRAPH_DEBUG=on"):
            self.assertIn(k + "\n", env)
        c = subprocess.run([sys.executable, "bench/f_control.py", str(pilot)], cwd=t / "repo", capture_output=True,
                           text=True)
        self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
        self.assertIn(f"- {T} (run once more after an Xid 109)", c.stdout)
        # a crash with no Xid 109 is not run again, and fails the control
        t = self.kit()
        (t / "state" / "mode_f1").write_text("f1pilot")
        (t / "state" / "f1_crash").write_text(T)
        p = self.drive(t, D_PILOT="load-f1")
        pilot = next((t / "repo" / "results" / "pilot").glob("fload_*"))
        self.assertEqual((pilot / "retries_1.txt").read_text(), "")
        self.assertFalse((t / "state" / f"env_f1_retry_{T}").exists())
        c = subprocess.run([sys.executable, "bench/f_control.py", str(pilot)], cwd=t / "repo", capture_output=True,
                           text=True)
        self.assertEqual(c.returncode, 1)

    def test_f1_is_refused_without_a_passing_control_of_this_clean_commit(self):
        t = self.kit()
        p = self.drive(t, D_RUN="f1")
        self.assertIn("REFUSED: no Phase F load pilot", p.stderr)
        self.pilot(t, counts={T: counts_with(T, reset=[1, 1])})
        p = self.drive(t, D_RUN="f1")
        self.assertIn("the positive control does not let Phase F run", p.stderr)
        self.assertIn(f"{T}: 2 resets over 320 steps, fewer than 0.1500 a step", p.stderr)
        good = self.pilot(t)
        (good.parent / "fload_20261209_000000").mkdir()
        p = self.drive(t, D_RUN="f1")
        self.assertNotEqual(p.returncode, 0)
        p = self.drive(t, D_RUN="f1", F_PILOT=str(good))
        self.assertEqual(p.returncode, 0, p.stderr)
        time.sleep(1.1)   # another second's stamp: the run's directory is not the one just made
        (t / "repo" / "bench" / "f_control.py").write_text((t / "repo" / "bench" / "f_control.py").read_text() + "\n")
        p = self.drive(t, D_RUN="f1", F_PILOT=str(good))
        self.assertIn("REFUSED: tracked files are modified", p.stderr)
        self.assertEqual(len(list((t / "repo" / "results").glob("f1_*"))), 1)

    def test_the_drivers_mode_names(self):
        t = self.kit()
        p = self.drive(t, D_PILOT="load-f1", D_RUN="f1")
        self.assertIn("REFUSED: D_PILOT=load-f1 is a pilot of its own; unset D_RUN", p.stderr)
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn("LOAD_F1=" + ",".join(F_ARMS) + "\n", src)
        self.assertIn("  f1) SEED=20261214\n      ARMS=" + ",".join(F_ARMS) + "\n      REPEATS=10 ;;", src)
        # the preflight runs the whole suite, Phase F's tests among it (bench/H_HARNESS.md, item 11)
        self.assertIn('\npython3 -m unittest discover -q -s tests -t . > "$PRE/preflight_tests.txt" 2>&1 \\\n', src)
        self.assertTrue((ROOT / "tests" / "__init__.py").is_file())


if __name__ == "__main__":
    unittest.main()
