"""Phase J's harness (bench/J_HARNESS.md): bench/retest_runner.py under Phase G's long prompts
streamed on the #33778 build and two model files, bench/i_stream.py's window of k tokens,
bench/d_argv_check.py --j1, analysis/d_report.py's j1, bench/run_d.sh with D_RUN=j1 and
D_PILOT=load-j1, bench/j_control.py and analysis/j_report.py.

No GPU, no llama-server and no model file: tests/fake_g_server.py stands in for the #33778
build's server behind tests.test_phase_h's kits, streaming as tests/fake_stream.py does and
writing Phase M's lines that name the file it loads; the model files are a few bytes each, the
new directory's second split a hard link to the old one's. Every port a fake server takes is a
free one found when it is taken (tests.test_phase_g.free_port), never 18131, so this module may
run beside tests.test_phase_i. Every fake server a test started is stopped when the test ends.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import tests.test_phase_g as TG
import tests.test_phase_h as TH
import tests.test_phase_m as TM

ROOT = Path(__file__).resolve().parents[1]
PY = TG.PY
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import j2_predictions as JP  # noqa: E402
import j_report as JR  # noqa: E402

J_ARMS = list(JP.ARMS)
BASE, O1, NOSTREAM = JP.BASE, JP.O1, JP.NOSTREAM
N1, N2, N3 = JP.NEW[1], JP.NEW[2], JP.NEW[3]
STREAMED = list(JP.STREAMED)
CTX, TOP, MID = "114688", 113664, 65536
FB_CTX, FB_TOP = "106496", 105472
IS = TH._load(ROOT / "bench" / "i_stream.py", "i_stream_j")
LOG = math.log


def tearDownModule():
    TG.tearDownModule()


def j_tags(top: int = TOP) -> list[str]:
    """Phase G's registered order with the requests at 1,024 and 16,384 left out."""
    return [t for t in TG.registered_tags(top) if t.endswith((f"_{MID}", f"_{top}"))]


# ---------------------------------------------------------------- the runner --
class JKit(TH.HKit):
    """tests.test_phase_h.HKit with Phase J's settings: Phase G's prompts at -c 114688 (or the
    fallback's), streamed but the -nostream arm's, the #33778 build, the two model files."""

    def __init__(self, conf: dict | None = None, ctx: str = CTX):
        super().__init__({"m_lines": True, **(conf or {})})
        shutil.copy(ROOT / "bench" / "i_stream.py", self.repo / "bench" / "i_stream.py")
        self.jctx = ctx
        self.jsha, more = TG.write_prompts(self.repo, ctx)
        self.counts.update(more)
        self.set_conf(token_counts=self.counts)
        self.old1, self.old2, self.new1, self.new2 = TM.write_models(self.repo)

    def env(self, **env) -> dict:
        return super().env(**{"BENCH_PROMPTS": "longctx", "BENCH_CTX": self.jctx, "BENCH_KV": "f16",
                              "BENCH_PROMPT_MANIFEST_SHA": self.jsha, "BENCH_PROMPT_FILE_SHA": None,
                              "BENCH_STREAM": "on", "BENCH_NOSTREAM_SUFFIX": "-nostream",
                              "MODEL_TARGET": str(self.old1), "BENCH_ALT_MODEL": str(self.new1),
                              "BENCH_MODEL_SUFFIX": "-mtp1207", "BENCH_ARMS": BASE, "BENCH_STREAM_EXIT_WAIT_S": "2",
                              **env})

    def rule(self, tag: str, do: str, times: int = 1, **kw) -> dict:
        return {"match": self.m(tag), "times": times, "do": do, **kw}

    def row(self, arm: str, tag: str, rep: int = 0) -> dict:
        return next(x for x in self.record(arm, rep)["rows"] if x["tag"] == tag)


_JKIT_MOD = None


def j_module():
    global _JKIT_MOD
    if _JKIT_MOD is None:
        _JKIT_MOD = JKit().load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131")
    return _JKIT_MOD


class TheNames(unittest.TestCase):
    """Item 2: -nostream outermost, -mtp1207 inside it, an arm's file and its stream read from its
    name; Phase J's settings held."""

    def test_the_six_arms_resolve_each_on_its_own_file(self):
        k = JKit()
        m = k.load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131")
        self.assertTrue(m.J_LONG)
        self.assertEqual(m.arm_problems(J_ARMS), [])
        man = {"server_bin": {"stock": str(k.server), "pr33778": str(k.alt)}, "target": str(k.old1),
               "alt_target": str(k.new1)}
        for arm in J_ARMS:
            with self.subTest(arm=arm):
                p = m.parse_arm(arm)
                depth = D.depth(arm) if D.is_mtp(arm) else 0
                new = arm != O1
                self.assertEqual((p["alt_bin"], p["alt_model"], p["streamed"], p["base"]),
                                 (True, new, arm != NOSTREAM, f"spec-mtpe-n{depth}" if depth else "baseline"))
                self.assertEqual(m.arm_is_streamed(arm), arm != NOSTREAM)
                self.assertEqual(m.arm_target(arm), str(k.new1 if new else k.old1))
                cmd = m.arm_server_cmd(arm)
                self.assertEqual(cmd, JR.ARGV.g1_argv(D.argv_of(man, arm), CTX))
                self.assertEqual(cmd[cmd.index("-m") + 1], str(k.new1 if new else k.old1))
                self.assertEqual(cmd[3], str(k.alt))
                self.assertEqual(cmd[cmd.index("-c", cmd.index("-ngl")) + 1], CTX)
                self.assertEqual((cmd[cmd.index("-ctk") + 1], cmd[cmd.index("-ctv") + 1]), ("f16", "f16"))
                self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1] if depth else None,
                                 str(depth) if depth else None)
        self.assertEqual(m.arm_server_cmd(NOSTREAM), m.arm_server_cmd(N2))

    def test_phase_js_settings_are_held(self):
        k = JKit()
        for env, why in (({"BENCH_MAX_TOKENS": "2048"}, "Phase J's requests send max_tokens 512, not BENCH_MAX_TOKENS=2048"),
                         ({"BENCH_LOGPROBS": "on"}, "Phase J sends no logprobs"),
                         ({"BENCH_CACHE_PROMPT": "default"}, "Phase J sends cache_prompt false: BENCH_CACHE_PROMPT=off"),
                         ({"BENCH_IGNORE_EOS": "on"}, "Phase J: a response ends when the model stops"),
                         ({"BENCH_THINK": "off"}, "thinking at the template's default, BENCH_THINK=on"),
                         ({"BENCH_NOSTREAM_SUFFIX": "-ns", "BENCH_ARMS": f"{N2}-ns"},
                          "Phase J: the arm whose requests are not streamed ends with -nostream"),
                         ({"BENCH_MODEL_SUFFIX": "-new", "BENCH_ARMS": "spec-mtpe-n2-pr33778-new"},
                          "Phase J: an arm on the new file ends with -mtp1207"),
                         ({"BENCH_ARMS": "spec-mtpe-n1"}, "Phase J runs the #33778 build alone: spec-mtpe-n1 would run"),
                         ({"BENCH_ARMS": f"{N2},spec-mtpe-n2-mtp1207"}, "spec-mtpe-n2-mtp1207 would run on the stock"),
                         ({"BENCH_PROMPT_FILE_SHA": "0" * 64}, "BENCH_PROMPT_FILE_SHA is Phase H's"),
                         ({"BENCH_CTX": "131072"}, "BENCH_CTX='131072' is not one of 114688, 106496"),
                         ({"BENCH_REQUEST_LIMITS": "1024:120,16384:120,65536:180,113664:300"},
                          "gives levels [1024, 16384, 65536, 113664], not this run's [65536, 113664]"),
                         ({"BENCH_PILOT_SET": "g1", "BENCH_LOAD_PILOT": "on"}, "BENCH_PILOT_SET='g1' is not j1")):
            with self.subTest(env=env):
                p = k.run(**env)
                self.assertNotEqual(p.returncode, 0, env)
                self.assertIn(why, p.stderr, env)
        self.assertEqual(k.servers_started(), 0)

    def test_a_second_split_that_is_a_copy_is_refused(self):
        k = JKit()
        k.new2.unlink()
        shutil.copy(k.old2, k.new2)
        p = k.run()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("Phase J: the new file's second split is not the old file's second split", p.stderr)
        self.assertEqual(k.servers_started(), 0)

    def test_each_binary_is_its_builds(self):
        k = JKit()
        for env, name in (({"LLAMA_SERVER_BIN": str(k.alt)}, "LLAMA_SERVER_BIN"),
                          ({"BENCH_ALT_SERVER_BIN": str(k.server)}, "BENCH_ALT_SERVER_BIN")):
            with self.subTest(name=name):
                p = k.run(**env)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(f"{name}=", p.stderr)
                self.assertIn("build's llama-server", p.stderr)

    def test_without_streaming_longctx_is_phase_gs(self):
        m = TG.runner_module()
        self.assertFalse(m.J_LONG)
        self.assertEqual(m.G_TOP, {"131072": 130048, "122880": 121856, "114688": 113664})
        self.assertEqual(m.PILOT_SET_OF, "g1")
        self.assertEqual(len(m.PROMPTS), 32)
        self.assertTrue(j_module().J_LONG)
        self.assertEqual(j_module().PILOT_SET_OF, "j1")
        # streaming with Phase H's prompts is Phase I's, never Phase J's
        self.assertFalse(TH.h_module().J_LONG)


class TheRequests(unittest.TestCase):
    """Items 3 and 4: Phase G's order at 65,536 and the top level, each arm's body, file and stream."""

    @classmethod
    def setUpClass(cls):
        cls.k = JKit()
        cls.p = cls.k.run(BENCH_ARMS=",".join(J_ARMS))

    def test_every_arm_sends_the_sixteen_in_phase_gs_order(self):
        self.assertEqual(self.p.returncode, 0, self.p.stdout + self.p.stderr)
        want = j_tags()
        self.assertEqual(len(want), 16)
        self.assertEqual(want[:4], ["g_b1_113664", "g_b1_65536", "g_c1_65536", "g_c1_113664"])
        for arm in J_ARMS:
            with self.subTest(arm=arm):
                self.assertEqual([r["tag"] for r in self.k.record(arm)["rows"]], want)
        man = json.loads((self.k.out / "manifest.json").read_text())
        self.assertEqual(man["registered_tags"], want)
        self.assertEqual(man["request_limits"], None)
        self.assertEqual(man["request_body"], JR.REQUEST_BODY)
        self.assertNotIn("prompt_file", man)
        self.assertEqual(man["arm_target"], {a: str(self.k.old1 if a == O1 else self.k.new1) for a in J_ARMS})
        self.assertEqual(man["arm_streamed"], {a: a != NOSTREAM for a in J_ARMS})
        for arm in J_ARMS:
            m = next(x for x in man["prompt_meta"].values() if x["level"] == TOP)
            self.assertEqual(m["limit_s"], 900, arm)

    def test_each_arms_body_and_the_non_streamed_one_is_phase_gs(self):
        bodies = self.k.bodies()
        by_pid: dict = {}
        for b in bodies:
            by_pid.setdefault(b.pop("pid"), []).append(b)
        argv = {pid: json.loads((self.k.state / f"argv_{pid}.json").read_text()) for pid in by_pid}
        seen = {}
        for pid, bs in by_pid.items():
            a = argv[pid]
            depth = a[a.index("--spec-draft-n-max") + 1] if "--spec-draft-n-max" in a else "0"
            model = a[a.index("-m") + 1]
            streamed = bs[0]["stream"]
            seen[(depth, model, streamed)] = len(bs)
            for i, b in enumerate(bs):
                with self.subTest(pid=pid, i=i):
                    self.assertEqual(b["stream"], streamed)
                    self.assertEqual((b["max_tokens"], b["cache_prompt"], b["temperature"], b["seed"]),
                                     (512, False, 0.0, 42))
                    self.assertNotIn("logprobs", b)
                    self.assertNotIn("chat_template_kwargs", b)
                    if streamed:
                        self.assertEqual(list(b), ["model", "messages", "max_tokens", "temperature", "seed", "stream",
                                                   "stream_options", "timings_per_token", "cache_prompt"])
                        self.assertEqual((b["stream_options"], b["timings_per_token"]), ({"include_usage": True}, True))
                    else:
                        # Phase G's body unchanged
                        self.assertEqual(list(b), ["model", "messages", "max_tokens", "temperature", "seed", "stream",
                                                   "cache_prompt"])
        new, old = str(self.k.new1), str(self.k.old1)
        self.assertEqual(seen, {("0", new, True): 17, ("1", old, True): 17, ("1", new, True): 17,
                                ("2", new, True): 17, ("3", new, True): 17, ("2", new, False): 17})

    def test_each_row_is_streamed_as_its_arm_says(self):
        for arm in J_ARMS:
            for tag in ("g_b1_113664", "g_b2_65536", "g_c4_113664"):
                with self.subTest(arm=arm, tag=tag):
                    r = self.k.row(arm, tag)
                    self.assertIs(r["streamed"], arm != NOSTREAM)
                    self.assertEqual("stream" in r, arm != NOSTREAM)
                    if arm != NOSTREAM:
                        self.assertTrue(r["stream_ok"])
                        self.assertEqual(r["stream"]["steps"][-1][:2],
                                         [r["timings"]["predicted_n"], r["timings"]["predicted_ms"]])
                    self.assertTrue(r["prompt_n_ok"])
                    self.assertTrue(r["batch_starts_ok"])
        self.assertTrue((self.k.out / "RUN_COMPLETE.json").exists())

    def test_each_server_names_its_arms_file(self):
        for arm in J_ARMS:
            with self.subTest(arm=arm):
                s = self.k.record(arm)["servers"][0]
                f = str(self.k.old1 if arm == O1 else self.k.new1)
                self.assertEqual(s["server_identity"]["model_path"], f)
                self.assertEqual(s["server_identity"].get("mtp_draft_model"), f if D.is_mtp(arm) else None)
                self.assertEqual(s.get("identity_problems"), [])


class TheIdentity(unittest.TestCase):
    """Item 7: a request whose server log does not name its arm's file, or whose draft context names
    another, is refused by the runner's identity check."""

    def test_each_arm_is_held_to_its_own_file(self):
        m = j_module()
        old = m.TARGET
        new = m.ALT_MODEL
        for arm in J_ARMS:
            mine, other = (old, new) if arm == O1 else (new, old)
            with self.subTest(arm=arm):
                ident = {"model_path": mine, "mtp_draft_model": mine if D.is_mtp(arm) else None}
                got = [x for x in m.check_identity(arm, 0, ident, {}, healthy=True) if "target" in x or "draft" in x]
                self.assertEqual(got, [])
                bad = m.check_identity(arm, 0, dict(ident, model_path=other), {}, healthy=True)
                self.assertTrue(any("startup log says the target is" in x for x in bad), bad)
                if D.is_mtp(arm):
                    bad = m.check_identity(arm, 0, dict(ident, mtp_draft_model=other), {}, healthy=True)
                    self.assertTrue(any("creates the MTP draft context against" in x for x in bad), bad)
                else:
                    bad = m.check_identity(arm, 0, dict(ident, mtp_draft_model=mine), {}, healthy=True)
                    self.assertTrue(any("a server without MTP creates an MTP draft context" in x for x in bad), bad)


class ThePilotList(unittest.TestCase):
    """Item 3: the load pilot's list, and what a pilot row keeps of its stream."""

    def test_the_load_pilots_list_and_its_rows(self):
        k = JKit()
        p = k.run(BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="j1", BENCH_ARMS=",".join(J_ARMS))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        want = ["g_b1_65536", f"g_b1_{TOP}", f"g_c1_{TOP}", "g_b1_65536_r2"]
        for arm in J_ARMS:
            with self.subTest(arm=arm):
                rows = k.record(arm)["rows"]
                self.assertEqual([r["tag"] for r in rows], want)
                for r in rows:
                    self.assertEqual(r["j_unplaced"], None if arm == NOSTREAM else [])
                    for key in ("predicted_ms", "steps", "stream", "wall_ms", "t_start", "since_ready_s"):
                        self.assertNotIn(key, r)
                self.assertEqual(rows[-1]["prompt_n"], rows[0]["prompt_n"])
        man = json.loads((k.out / "manifest.json").read_text())
        self.assertEqual(man["pilot_set"], "j1")
        self.assertEqual(man["request_timeout_s"], 900)

    def test_phase_gs_list_is_unchanged(self):
        m = TG.GKit().load(BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="g1")
        self.assertEqual([t for t, _, _ in m.PROMPTS],
                         ["g_b1_1024", "g_b1_16384", "g_b1_65536", "g_b1_130048", "g_c1_130048", "g_b2_130048",
                          "g_b1_16384_r2"])
        self.assertEqual(TG.GKit().run(BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="j1").returncode != 0, True)


class TheLimits(unittest.TestCase):
    """Items 3 and 5: the limits name 65,536 and the top level, and the fallback reads its own files."""

    def test_the_limits_and_the_fallbacks_files(self):
        for ctx, top in ((CTX, TOP), (FB_CTX, FB_TOP)):
            with self.subTest(ctx=ctx):
                k = JKit(ctx=ctx)
                m = k.load(BENCH_REQUEST_LIMITS=f"65536:181,{top}:301")
                self.assertEqual(m.REQUEST_LIMITS, {MID: 181, top: 301})
                self.assertEqual(sorted({x["limit_s"] for x in m.G_META.values() if x["level"] == top}), [301])
                self.assertEqual(sorted({x["limit_s"] for x in m.G_META.values() if x["level"] == MID}), [181])
                self.assertEqual([t for t, _, _ in m.PROMPTS], j_tags(top))
                self.assertEqual(m.G_MANIFEST_SHA, k.jsha)
                self.assertEqual(m.G_MANIFEST["lengths"][-1], top)
                p = k.run(BENCH_REQUEST_LIMITS=f"65536:181,{TOP if ctx == FB_CTX else FB_TOP}:301")
                self.assertNotEqual(p.returncode, 0)


class TheHang(unittest.TestCase):
    """Item 5: a streamed request's limit runs from its sending to `data: [DONE]`; the headers and a
    ping are no answer."""

    def test_pings_after_the_headers_until_the_limit_are_a_hang(self):
        k = JKit()
        k.set_conf(rules=[k.rule("g_b1_113664", "stream_pinghang", every_s=0.3, at=0)])
        p = k.run(BENCH_ARMS=N2, BENCH_REQUEST_LIMITS=f"65536:180,{TOP}:3", timeout=120)
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        h = json.loads((k.out / "HANG.json").read_text())
        self.assertEqual((h["tag"], h["limit_s"], h["timeout_s"]), ("g_b1_113664", 3, 3))
        self.assertGreaterEqual(h["since_request_s"], 3)

    def test_a_slow_stream_within_its_limit_is_answered(self):
        k = JKit()
        k.set_conf(rules=[k.rule("g_b1_113664", "stream_pings", n=3, every_s=0.3)])
        p = k.run(BENCH_ARMS=N2, BENCH_REQUEST_LIMITS=f"65536:180,{TOP}:30", BENCH_ONLY_TAGS="g_b1_113664")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse((k.out / "HANG.json").exists())
        self.assertTrue(k.row(N2, "g_b1_113664")["stream_ok"])


# ------------------------------------------------------------------- windows --
def steps_of(pairs):
    """Steps from (predicted_n, predicted_ms) pairs, no drafts, received at their ms."""
    return [[n, ms, 0, 0, ms] for n, ms in pairs]


class TheWindow(unittest.TestCase):
    """Item 4: the window's end at k, as Phase I places window 1's with k in place of 512."""

    STEPS = steps_of([(1, 10.0), (3, 30.0), (6, 60.0), (40, 500.0), (41, 520.0), (60, 900.0)])

    def test_the_end_is_the_first_step_reaching_k(self):
        for k, end in ((3, (3, 30.0)), (4, (6, 60.0)), (6, (6, 60.0)), (7, (40, 500.0)), (41, (41, 520.0)),
                       (42, (60, 900.0))):
            with self.subTest(k=k):
                w = IS.window_end(self.STEPS, k, 60)
                self.assertTrue(w["reached"] and w["placed"])
                self.assertEqual(w["end"][:2], list(end))
                self.assertEqual(w["late_by"], end[0] - k)
                self.assertAlmostEqual(w["rate"], 1000.0 * end[0] / end[1])
                self.assertFalse(w["whole"])

    def test_a_response_of_k_tokens_is_read_whole_and_a_shorter_one_is_not_reached(self):
        st_ = self.STEPS + [[60, 950.0, 0, 0, 951.0]]
        w = IS.window_end(st_, 60, 60)
        self.assertTrue(w["whole"])
        self.assertEqual(w["end"][:2], [60, 950.0])
        w = IS.window_end(st_, 61, 60)
        self.assertEqual((w["reached"], w["placed"], w["rate"]), (False, False, None))

    def test_the_rate_is_the_counters_not_the_receive_times(self):
        st_ = [[n, ms, 0, 0, ms + 5000.0] for n, ms in ((1, 10.0), (3, 30.0), (6, 60.0), (60, 900.0))]
        for k, end in ((5, (6, 60.0)), (60, (60, 900.0))):
            with self.subTest(k=k):
                w = IS.window_end(st_, k, 60)
                self.assertAlmostEqual(w["rate"], 1000.0 * end[0] / end[1])

    def test_unplaced_lengths(self):
        self.assertEqual(IS.unplaced(self.STEPS, 60), [])
        bad = steps_of([(1, 10.0), (40, 0.0), (60, 900.0)])
        self.assertEqual(IS.unplaced(bad, 60), list(range(32, 41)))
        self.assertEqual(IS.unplaced([], 60), list(range(32, 61)))
        self.assertEqual(IS.unplaced(self.STEPS, None), [32])

    def test_the_report_reads_the_window_from_the_rows_steps(self):
        row = {"stream": {"steps": self.STEPS, "closing": {"timings": {"predicted_n": 60}}}}
        self.assertEqual(JR.window_of(row, 7)["end"][:2], [40, 500.0])
        self.assertEqual(JR.window_of(row, 60)["end"][:2], [60, 900.0])


# ------------------------------------------------------------- argv and names --
class TheArgvCheck(unittest.TestCase):
    """Item 9: bench/d_argv_check.py --j1."""

    def check(self, k: JKit, *args, **env) -> subprocess.CompletedProcess:
        e = k.env(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131", **env)
        return subprocess.run([PY, "bench/d_argv_check.py", *args], cwd=k.repo, env=e, capture_output=True, text=True)

    def test_the_six_arms_pass_and_each_difference_is_named(self):
        k = JKit()
        for f in ("bench/d_argv_check.py", "analysis/d_report.py"):
            shutil.copy(ROOT / f, k.repo / f)
        p = self.check(k, "--j1", CTX, ",".join(J_ARMS))
        self.assertEqual((p.returncode, p.stdout.strip().splitlines()[-1]), (0, "6 arms, 0 differences"),
                         p.stdout + p.stderr)
        # the runner pointing the old file's arm at the new file, or the new file's arms at the old one,
        # is found by both checks of each arm it moves
        src = (k.repo / "bench" / "retest_runner.py").read_text()
        good = '    return ALT_MODEL if p and p.get("alt_model") else TARGET'
        for bad, n in (('    return ALT_MODEL', 2), ('    return TARGET', 10)):
            with self.subTest(bad=bad):
                (k.repo / "bench" / "retest_runner.py").write_text(src.replace(good, bad))
                p = self.check(k, "--j1", CTX, ",".join(J_ARMS))
                self.assertEqual(p.returncode, 1, p.stdout)
                self.assertIn(f"6 arms, {n} differences", p.stdout)
                self.assertIn("and Phase G's argv at its depth, -m its file, is", p.stdout)
        (k.repo / "bench" / "retest_runner.py").write_text(src)
        p = self.check(k, "--j1", FB_CTX, ",".join(J_ARMS))
        self.assertEqual(p.returncode, 1)
        self.assertIn(f"--j1 {FB_CTX}: the runner's context is {CTX}", p.stdout)
        p = self.check(k, "--j1", "131072", BASE)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--j1 takes one of 114688, 106496", p.stderr)

    def test_outside_phase_js_environment_it_refuses(self):
        k = TG.GKit(ctx=CTX)
        p = subprocess.run([PY, "bench/d_argv_check.py", "--j1", CTX, "baseline"], cwd=k.repo, capture_output=True,
                           text=True, env=k.env(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131"))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("--j1 checks Phase J's environment, BENCH_PROMPTS=longctx, BENCH_STREAM=on", p.stdout)
        # each condition broken alone: Phase I's streamed h100 (not longctx), another model suffix, another
        # non-streamed suffix
        import tests.test_phase_i as TI   # noqa: PLC0415 - its kit alone: no server here
        cases = [(TI.IKit(), {}), (JKit(), {"BENCH_MODEL_SUFFIX": "-new"}),
                 (JKit(), {"BENCH_NOSTREAM_SUFFIX": "-ns"})]
        for kit, env in cases:
            for f in ("bench/d_argv_check.py", "analysis/d_report.py"):
                shutil.copy(ROOT / f, kit.repo / f)
            with self.subTest(env=env or "h100"):
                p = subprocess.run([PY, "bench/d_argv_check.py", "--j1", CTX, "baseline"], cwd=kit.repo,
                                   capture_output=True, text=True,
                                   env=kit.env(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131", **env))
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn("--j1 checks Phase J's environment", p.stdout)

    def test_depth_3_is_phase_gs_depth_2_argv_with_n_max_3(self):
        AC = TH._load(ROOT / "bench" / "d_argv_check.py", "d_argv_check_j")
        man = {"server_bin": "/b/llama-server", "target": "/m/new.gguf", "draft": None}
        g2 = AC.g1_argv(D.argv_of(man, "spec-mtpe-n2"), CTX)
        g3 = AC.phase_g_argv(D, man, "spec-mtpe-n3", CTX)
        diff = [i for i, (a, b) in enumerate(zip(g2, g3)) if a != b]
        self.assertEqual(len(g2), len(g3))
        self.assertEqual([(g2[i], g3[i]) for i in diff], [("2", "3")])
        self.assertEqual(g3[g3.index("--spec-draft-n-max") + 1], "3")
        for base in ("baseline", "spec-mtpe-n1", "spec-mtpe-n2"):
            self.assertEqual(AC.phase_g_argv(D, man, base, CTX), AC.g1_argv(D.argv_of(man, base), CTX), base)

    def test_d_report_registers_j1_and_reads_it_elsewhere(self):
        r = D.RUNS["j1"]
        self.assertEqual((r["seed"], r["repeats"], r["arms"], r["think"]), (JP.SEED, JP.BLOCKS, J_ARMS, "on"))
        self.assertEqual(D.READ_ELSEWHERE.get("j1"), "analysis/j_report.py")
        self.assertEqual(D.SEED_RUN[20261223], "j1")
        for arm in J_ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(D.loads_new_file(arm), arm != O1)
                self.assertEqual(D.build_of(arm), "pr33778")
                self.assertEqual(D.split_stream(arm)[1], arm != NOSTREAM)
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn(f"  j1) SEED=20261223\n      ARMS={','.join(J_ARMS)}\n      REPEATS=6 ;;", src)
        self.assertIn(f"LOAD_J1={','.join(J_ARMS)}\n", src)
        sec = JR.HB.joined(JR.phase_j_section((ROOT / "PREREGISTRATION.md").read_text()))
        self.assertIn("Six, in one 6 x 6 Williams square, six blocks, row order shuffled with seed 20261223", sec)
        for a in J_ARMS:
            self.assertIn(f"`{a}`", sec)


class EarlierRunsAreUnchanged(unittest.TestCase):
    """Phases A to I and M: their requests and records as they were."""

    def test_phase_is_non_streamed_body_keeps_timings_per_token(self):
        import tests.test_phase_i as TI   # noqa: PLC0415 - its kit, not its tests: no server on 18131 here
        k = TI.IKit()
        tag = k.tags(1)[0]
        p = k.run(BENCH_ARMS=TI.NOSTREAM, BENCH_ONLY_TAGS=tag)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        warm, req = k.bodies()
        self.assertEqual((req["stream"], req["timings_per_token"]), (False, True))
        man = json.loads((k.out / "manifest.json").read_text())
        self.assertEqual(man["request_body"]["not_streamed"], {"stream": False, "timings_per_token": True})
        self.assertEqual(man["prompt_file"], "bench/prompts/h_prompts.jsonl")
        self.assertNotIn("j_unplaced", json.dumps(k.record(TI.NOSTREAM)))

    def test_phase_gs_body_and_manifest(self):
        k = TG.GKit()
        p = k.run(BENCH_ONLY_TAGS="g_b1_1024")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        for b in k.bodies():
            b.pop("pid")
            self.assertEqual(list(b), ["model", "messages", "max_tokens", "temperature", "seed", "stream",
                                       "cache_prompt"])
        man = json.loads((k.out / "manifest.json").read_text())
        for key in ("stream", "request_body", "bin_suffix", "model_suffix", "prompt_file"):
            self.assertNotIn(key, man)
        self.assertEqual(man["registered_tags"], TG.registered_tags())


# ---------------------------------------------------------------- the driver --
J_CASES = """  bench/j_control.py) echo "j_control $*" >> "@STATE@/jcontrol.log"
    if [ "$2" = --fallback ]; then [ -e "@STATE@/jfallback_fail" ] && { echo "refused: no pilot failed the margin"; exit 1; }
      echo "pass results/pilot/jload_x at -c 114688 failed the memory margin alone"; exit 0; fi
    [ -e "@STATE@/jcontrol_fail" ] && { echo "the pilot stopped"; exit 1; }; echo "control passes"; exit 0 ;;
  analysis/j_report.py) echo "j_report $*" >> "@STATE@/jreport.log"; cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
"""
J_PY_STUB = TM.M_PY_STUB.replace("  analysis/d_report.py)", J_CASES + "  analysis/d_report.py)", 1)
assert J_PY_STUB != TM.M_PY_STUB
REAL_J_MAN = {CTX: "b1981537e38a28e5c5e7bad220ca62019a6a6f49ee77b31db901f4026c2f0e34",
              FB_CTX: "aefc3ff1ee51dc12d5758adde1bac461d28f08d778721e45b976e069c61e0502"}


def add_to_phase_j(reg: str, text: str) -> str:
    """The registration with `text` at the end of Phase J's section, where its addendum goes."""
    m = re.search(r"^## Phase J:.*?(?=^## |\Z)", reg, re.M | re.S)
    head, tail = reg[:m.end()], reg[m.end():]
    return head.rstrip("\n") + "\n" + text + ("\n" + tail if tail else "\n")


def without_j_addenda(reg: str) -> str:
    """The registration with Phase J's dated addenda taken off: a kit adds its own."""
    sec = JR.phase_j_section(reg)
    add = JR.addenda(sec)
    return reg if not add else reg.replace(sec, sec[:len(sec) - len(add)].rstrip("\n") + "\n")


def addendum(*lines: str) -> str:
    return "\n### 2026-12-14: the load pilot\n\nThe pilot passed.\n\n" + "\n".join(lines) + "\n"


class JDKit(TM.MDKit):
    """tests.test_phase_m.MDKit with Phase J's: the record's and the two manifests' sha256 replaced
    in Phase J's section by the kit's, the prompts at both contexts, the stream reader, the stubs of
    its control and report, its pilot, and (unless `add` is None) the pilot's addendum."""

    def __init__(self, add: str | None = "114688"):
        super().__init__()
        repo = self.repo
        shutil.copy(ROOT / "bench" / "i_stream.py", repo / "bench" / "i_stream.py")
        self.jsha = {}
        for ctx in (CTX, FB_CTX):
            self.jsha[ctx], _ = TG.write_prompts(repo, ctx)
        reg = without_j_addenda((repo / "PREREGISTRATION.md").read_text())
        sec = JR.phase_j_section(reg)
        new = sec.replace(TH.REAL_RECORD_SHA, self.rec_sha)
        for ctx, real in REAL_J_MAN.items():
            assert new.count(real) == 1, ctx
            new = new.replace(real, self.jsha[ctx])
        (repo / "PREREGISTRATION.md").write_text(reg.replace(sec, new))
        (self.bin / "python3").write_text(J_PY_STUB.replace("@STATE@", str(self.state)))
        (repo / "results" / "pilot" / "jload_20000101_000000").mkdir(parents=True)
        self.commit("phase j")
        if add:
            self.add(f"`J_CTX={add}`", f"`J_MANIFEST_SHA256={self.jsha[add]}`",
                     *(["`J_FALLBACK=106496`"] if add == FB_CTX else []))

    def add(self, *lines: str) -> None:
        self.edit_reg(lambda r: add_to_phase_j(r, addendum(*lines)))


class TheDriverZeroesTheOffsetsForJ1(TG.TheDriverZeroesTheOffsets):
    """Item 6: tests.test_phase_g's cases of the zeroing that name no run's own settings, for j1 and
    load-j1 (each of theirs for g1 is replaced below by j1's)."""

    RUN, PILOT, PILOT_DIR = "j1", "load-j1", "j1"

    def kit(self) -> JDKit:
        return JDKit()

    test_g1_is_zeroed_its_gate_is_the_zeroed_check_and_the_offsets_are_restored = None
    test_a_retry_line_that_is_not_arm_block_tags_of_this_run_stops_the_run = None
    test_a_pilots_hang_reaches_stopped_txt_and_the_console_without_its_times = None
    test_no_other_run_assigns_the_offsets = None

    def test_j1_is_zeroed_its_runner_streams_and_the_offsets_are_restored(self):
        k = JDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        p, out = self.drive(k, retries={"1": f"{NOSTREAM} 5 g_b1_65536,g_c4_113664\n", "2": f"{O1} 0 g_b2_113664\n"})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("j1_"))
        self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
        self.restored(k, p, out)
        gate = "bash bench/gpu_state.sh --expect-zeroed 2105,9501"
        for d in ("sq1", f"retry_{NOSTREAM}_rep5", f"retry2_{O1}_rep0"):
            e = k.runner_env(d)
            self.assertEqual(e.get("BENCH_CRASH_GATE"), gate, d)
            self.assertRegex(e.get("BENCH_DRIVER_PID", ""), r"^[0-9]+$", d)
            for kv in ("BENCH_PROMPTS=longctx", f"BENCH_CTX={CTX}", "BENCH_KV=f16", "BENCH_RESUME=on",
                       f"BENCH_REQUEST_LIMITS=65536:180,{TOP}:300", f"BENCH_PROMPT_MANIFEST_SHA={k.jsha[CTX]}",
                       f"BENCH_BUILD_RECORD_SHA={k.rec_sha}", f"BENCH_ALT_SERVER_BIN={k.alt_dir / 'llama-server'}",
                       "BENCH_BIN_SUFFIX=-pr33778", "BENCH_MAX_TOKENS=512", "BENCH_STREAM=on",
                       "BENCH_NOSTREAM_SUFFIX=-nostream", f"BENCH_ALT_MODEL={k.new}", "BENCH_MODEL_SUFFIX=-mtp1207",
                       f"MODEL_TARGET={k.repo / 'models' / 'UD-IQ4_XS' / TM.OLD_NAME}", "BENCH_LOGPROBS=off",
                       "BENCH_CACHE_PROMPT=off", f"LLAMA_SERVER_BIN={k.stock / 'llama-server'}"):
                key, _, v = kv.partition("=")
                self.assertEqual(e.get(key), v, (d, key))
            for key in ("BENCH_PROMPT_FILE_SHA", "BENCH_PILOT_SET"):
                self.assertNotIn(key, e, d)
        sq = k.runner_env("sq1")
        self.assertEqual((sq["BENCH_ARMS"], sq["BENCH_REPEATS"], sq["BENCH_ORDER"], sq["BENCH_SCHEDULE_SEED"]),
                         (",".join(J_ARMS), "6", "williams", "20261223"))
        rt = k.runner_env(f"retry_{NOSTREAM}_rep5")
        self.assertEqual(tuple(rt.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_ONLY_TAGS",
                                                   "BENCH_BLOCK")),
                         (NOSTREAM, "1", "cyclic", "g_b1_65536,g_c4_113664", "5"))
        self.assertEqual((k.state / "jreport.log").read_text().split("\n")[:2],
                         [f"j_report analysis/j_report.py --retries 1 {out}",
                          f"j_report analysis/j_report.py --retries 2 {out}"])
        for other in ("hreport.log", "greport.log", "ireport.log", "mreport.log", "hcontrol.log", "gcontrol.log",
                      "icontrol.log", "mcontrol.log", "hprompts.log"):
            self.assertFalse((k.state / other).exists(), other)
        self.assertEqual((k.state / "jcontrol.log").read_text(),
                         f"j_control bench/j_control.py --require {k.repo}/results/pilot/jload_20000101_000000 "
                         f"--commit {k.head_sha()} --ctx {CTX}\n")
        self.assertEqual((k.state / "gprompts.log").read_text(), f"g_prompts bench/g_prompts.py check --offline "
                                                                 f"--ctx {CTX}\n")
        old1, old2 = k.repo / "models" / "UD-IQ4_XS" / TM.OLD_NAME, k.repo / "models" / "UD-IQ4_XS" / TM.OLD2_NAME
        files = JR.registered()["files"]
        self.assertEqual((k.state / "mmodels.log").read_text().split(),
                         ["m_models", "bench/m_models.py",
                          "--file", str(old1), files["old"][1], str(files["old"][2]),
                          "--file", str(old2), files["second"][1], str(files["second"][2]),
                          "--file", str(k.new.parent / TM.OLD2_NAME), files["second"][1], str(files["second"][2]),
                          "--file", str(k.new), files["new"][1], str(files["new"][2]),
                          "--link", str(k.new.parent / TM.OLD2_NAME), str(old2)])
        envtxt = (out / "env.txt").read_text()
        self.assertIn(f"#33778 clone: {k.clone}  HEAD {k.head}  tree {k.tree}  status: clean", envtxt)
        self.assertIn(f"J_CTX: {CTX}  request limits: 65536:180,{TOP}:300  prompts' manifest sha256: {k.jsha[CTX]}",
                      envtxt)
        self.assertIn("positive control: control passes", envtxt)
        self.assertIn("run: j1  seed: 20261223", envtxt)
        self.assertIn(f"new model file: {files['new'][0]} sha256 {files['new'][1]} ({files['new'][2]} bytes)\n",
                      envtxt)
        self.assertIn("model check: checked: 4 files, 3 distinct, 30.0 s\n", envtxt)
        self.assertNotIn("fallback:", envtxt)
        self.assertIn("6 arms, 0 differences", (out / "argv_check.txt").read_text())

    def test_the_load_pilot_is_zeroed_and_runs_at_114688(self):
        for add in (None, CTX):
            with self.subTest(add=add):
                k = JDKit(add=add)
                p, out = self.drive(k, D_RUN=None, D_PILOT="load-j1")
                self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
                self.assertTrue(out.name.startswith("jload_"))
                self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
                self.restored(k, p, out)
                e = k.runner_env("j1")
                for kv in (f"BENCH_ARMS={','.join(J_ARMS)}", "BENCH_REPEATS=1", "BENCH_ORDER=cyclic",
                           "BENCH_LOAD_PILOT=on", "BENCH_PILOT_SET=j1", "BENCH_PROMPTS=longctx", f"BENCH_CTX={CTX}",
                           f"BENCH_PROMPT_MANIFEST_SHA={k.jsha[CTX]}", "BENCH_STREAM=on", f"BENCH_ALT_MODEL={k.new}",
                           f"BENCH_REQUEST_LIMITS=65536:180,{TOP}:300",
                           "BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2120,9751"):
                    key, _, v = kv.partition("=")
                    self.assertEqual(e.get(key), v, key)
                self.assertFalse((out / "telemetry.csv").exists())
                self.assertFalse((k.state / "jcontrol.log").exists())
                self.assertIn("--file", (k.state / "mmodels.log").read_text())
                self.assertIn("6 arms, 0 differences", (out / "argv_check.txt").read_text())

    def test_a_retry_line_that_is_not_arm_block_tags_of_j1_stops_the_run(self):
        for line in ("spec-mtpe-n2 2 g_b1_65536", "spec-mtpe-n2-pr33778 2 g_b1_65536", f"{N2} 2 g_b1_1024",
                     f"{N2} 2 g_b1_16384", f"{N2} 2 g_b1_130048", f"{N2} x g_b1_65536", f"{N2} 2 g_b1_65536;x",
                     f"{N2} 2 dolly1_x", f"{N2} 2", f"{N2}-x 2 g_b1_65536"):
            with self.subTest(line=line):
                k = JDKit()
                p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
                self.assertEqual(p.returncode, 2, (line, p.stderr))
                self.assertIn(f"retries_1.txt holds a line that is not ARM BLOCK TAGS of this j1 run: '{line}",
                              (out / "STOPPED.txt").read_text())
                self.restored(k, p, out)


def head_sha(self) -> str:
    return subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


JDKit.head_sha = head_sha


class TheDriverRunsJ1(unittest.TestCase):
    """Item 6: the modes, the values read from Phase J's section once, the addendum's forms and its
    guard, the limits, the fallback and its precondition, and the hash's place."""

    limit = 240
    RUN = "j1"
    drive = TG.TheDriverZeroesTheOffsets.drive

    def refused(self, k, p, out, text):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(text, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        self.assertEqual(k.runs_log(), "")

    def test_the_mode_names(self):
        k = JDKit()
        p, out = self.drive(k, D_PILOT="load-j1")
        self.refused(k, p, out, "D_PILOT=load-j1 is a pilot of its own; unset D_RUN")
        p, out = self.drive(k, D_RUN="j2")
        self.refused(k, p, out, "D_RUN=j2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1, j1, k1, n1 or p1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-j2")
        self.refused(k, p, out, "D_PILOT=load-j2 is not 0, load, load-e1 or load-f1, nor load-g1, load-h1, load-i1, "
                                "load-m1, load-j1, load-k1, load-n1 or load-p1")

    def test_j1_needs_the_addendum_and_a_passing_control(self):
        k = JDKit(add=None)
        p, out = self.drive(k)
        self.refused(k, p, out, "D_RUN=j1 needs the pilot's addendum: `J_CTX=C` and `J_MANIFEST_SHA256=H`")
        k = JDKit()
        (k.state / "jcontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the load pilot's control does not let Phase J run: the pilot stopped")
        k = JDKit()
        (k.repo / "results" / "pilot" / "jload_20000101_000000").rmdir()
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase J load pilot")
        k = JDKit()
        (k.repo / "results" / "pilot" / "jload_20000102_000000").mkdir()
        (k.repo / "results" / "pilot" / "mload_20000103_000000").mkdir()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("jload_20000102_000000", (k.state / "jcontrol.log").read_text())

    def test_a_modified_tracked_file_is_refused_before_each_pilot_check(self):
        k = JDKit()
        with open(k.repo / "bench" / "vram_temp.py", "a") as f:
            f.write("# changed\n")
        p, out = self.drive(k)
        self.refused(k, p, out, "tracked files are modified: the control's commit would not describe this tree")
        k = JDKit(add=FB_CTX)
        with open(k.repo / "bench" / "vram_temp.py", "a") as f:
            f.write("# changed\n")
        for env in ({}, {"D_RUN": None, "D_PILOT": "load-j1"}):
            with self.subTest(env=env):
                p, out = self.drive(k, **env)
                self.refused(k, p, out, "tracked files are modified: the failed pilot's commit would not describe "
                                        "this tree")

    def test_the_hangs_limits_are_whole_seconds_of_at_least_1(self):
        for env in ({}, {"D_RUN": None, "D_PILOT": "load-j1"}):
            with self.subTest(env=env):
                k = JDKit()
                k.edit_reg(lambda r: r.replace("hang: 180 s at 65,536 and 300 s at 113,664.",
                                               "hang: 0 s at 65,536 and 300 s at 113,664.", 1))
                p, out = self.drive(k, **env)
                self.refused(k, p, out, "Phase J's hang limits are not whole seconds ('0', '300')")
        # each limit checked on its own
        k = JDKit()
        k.edit_reg(lambda r: r.replace("hang: 180 s at 65,536 and 300 s at 113,664.",
                                       "hang: 180 s at 65,536 and 0 s at 113,664.", 1))
        p, out = self.drive(k)
        self.refused(k, p, out, "Phase J's hang limits are not whole seconds ('180', '0')")

    def test_the_hash_runs_after_the_load_and_quiet_host_checks(self):
        for env in ({}, {"D_RUN": None, "D_PILOT": "load-j1"}):
            with self.subTest(env=env):
                k = JDKit()
                (k.state / "mmodels_load").write_text("")
                p, out = self.drive(k, **env)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertTrue((k.state / "mmodels.log").exists())
                k = JDKit()
                (k.state / "mmodels_fail").write_text("")
                p, out = self.drive(k, **env)
                self.refused(k, p, out, "the model files are not the registered ones")
                self.assertFalse((k.state / "env_preflight").exists())
        src = (ROOT / "bench" / "run_d.sh").read_text()
        at = [src.index(x) for x in ("awk -v l=\"$load\" 'BEGIN{exit !(l < 1.0)}'",
                                     'quiet=$(timeout "$OBS_TIMEOUT" python3 bench/quiet_host.py --driver $$',
                                     'python3 bench/m_models.py "${M_ARGS[@]}"',
                                     "python3 -m unittest discover -q -s tests -t . > \"$PRE/preflight_tests.txt\"")]
        self.assertEqual(at, sorted(at))

    def test_each_value_is_read_once_from_phase_js_section(self):
        files = JR.registered()["files"]
        lines = {
            "the prompts' manifest at -c 114688": f"`bench/g_prompts_manifest_114688.json`, sha256 `{'1' * 64}`",
            "the prompts' manifest at -c 106496": f"`bench/g_prompts_manifest_106496.json`, sha256 `{'1' * 64}`",
            "the builds' record's sha256": f"`{TH.RECORD_REL}` (sha256 {'1' * 64})",
            "the hang's limits": "is a hang: 200 s at 65,536 and 400 s at 113,664.",
            "the old model file's path, sha256 and size": f"`{files['old'][0]}`, sha256 `{'1' * 64}`, 5 bytes",
            "the second file's path, sha256 and size": f"`{files['second'][0]}`, sha256 `{'1' * 64}`, 5 bytes",
            "the new model file's path, sha256 and size": f"`{files['new'][0]}`, sha256 `{'1' * 64}`, 5 bytes"}
        for what, line in lines.items():
            for env in ({}, {"D_RUN": None, "D_PILOT": "load-j1"}):
                with self.subTest(what=what, env=env):
                    k = JDKit()
                    k.edit_reg(lambda r: add_to_phase_j(r, f"\n### Addendum, 2026-12-15\n\n{line}\n"))
                    p, out = self.drive(k, **env)
                    self.refused(k, p, out, f"Phase J's section gives {what} 2 times, not once")
        # the same in another phase's section is not Phase J's
        k = JDKit()
        k.edit_reg(lambda r: TM.add_to_phase_m(r, "\n### Addendum to Phase M\n\n" + lines["the hang's limits"] + "\n"))
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        # each value removed: none
        k = JDKit()
        k.edit_reg(lambda r: re.sub(r"is a\s+hang: 180 s at 65,536 and 300 s at\s+113,664\.", "is a hang.", r))
        p, out = self.drive(k)
        self.refused(k, p, out, "Phase J's section gives the hang's limits 0 times, not once")

    def test_the_old_file_and_the_second_are_host_and_builds(self):
        files = JR.registered()["files"]
        for key in ("old", "second"):
            for change in ("sha", "size"):
                with self.subTest(key=key, change=change):
                    k = JDKit()
                    rel, sha, size = files[key]
                    old = f"`{rel}`, sha256\n`{sha}`" if key == "old" else f"`{rel}`, sha256 `{sha}`"
                    reg = (k.repo / "PREREGISTRATION.md").read_text()
                    sec = JR.phase_j_section(reg)
                    joined = JR.HB.joined(sec)
                    self.assertEqual(joined.count(f"`{rel}`, sha256 `{sha}`, {size:,} bytes"), 1)
                    new_sec = re.sub(re.escape(sha), "2" * 64 if change == "sha" else sha, sec)
                    if change == "size":
                        new_sec = new_sec.replace(f"{size:,} bytes", f"{size + 1:,} bytes", 1 if key == "old" else 2)
                    k.edit_reg(lambda r: r.replace(sec, new_sec))
                    p, out = self.drive(k)
                    self.refused(k, p, out, f"Phase J's section gives {rel} sha256")
                    del old

    def test_the_addendums_forms(self):
        k0 = JDKit(add=None)
        s114, s106 = k0.jsha[CTX], k0.jsha[FB_CTX]
        cases = [
            ((f"`J_CTX={CTX}`",), "gives `J_CTX` and `J_MANIFEST_SHA256` together, or neither"),
            ((f"`J_MANIFEST_SHA256={s114}`",), "gives `J_CTX` and `J_MANIFEST_SHA256` together, or neither"),
            ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s106}`"),
             f"`J_MANIFEST_SHA256={s106}` is not the sha256 Phase J's section gives the manifest at -c {CTX}"),
            (("`J_CTX=131072`", f"`J_MANIFEST_SHA256={s114}`"), "`J_CTX=131072` is not 114688 or 106496"),
            ((f"`J_CTX={FB_CTX}`", f"`J_MANIFEST_SHA256={s106}`"), "`J_CTX=106496` without `J_FALLBACK=106496`"),
            ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`", "`J_FALLBACK=106496`"),
             "`J_CTX=114688` with `J_FALLBACK=106496`: the forms disagree"),
            (("`J_FALLBACK=98304`",), "`J_FALLBACK=98304`: the fallback is 106496"),
            ((f"`J_CTX={CTX}`", f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`"),
             "the addenda to Phase J give J_CTX 2 times, not once"),
            ((f"`J_CTX={CTX}` and `J_MANIFEST_SHA256={s114}`",), "names J_CTX 1 times, 0 of them alone on a line"),
            ((f"J_CTX={CTX}", f"`J_MANIFEST_SHA256={s114}`"), "names J_CTX 1 times, 0 of them alone on a line"),
            ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`", "The J_REQUEST_LIMITS line is not needed."),
             "names J_REQUEST_LIMITS 1 times, 0 of them alone on a line"),
            ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`", "`J_REQUEST_LIMITS=65536:200,105472:400`"),
             f"`J_REQUEST_LIMITS=65536:200,105472:400` is not 65536:A,{TOP}:B"),
            ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`", f"`J_REQUEST_LIMITS=65536:0,{TOP}:400`"),
             "is not 65536:A,113664:B in whole seconds of at least 1"),
            ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`", f"`J_REQUEST_LIMITS=65536:200,{TOP}:4.5`"),
             "is not 65536:A,113664:B in whole seconds of at least 1"),
            (("`J_REQUEST_LIMITS=65536:200,113664:400`",), "`J_REQUEST_LIMITS` without `J_CTX`")]
        for lines, why in cases:
            for env in ({}, {"D_RUN": None, "D_PILOT": "load-j1"}):
                with self.subTest(lines=lines, env=env):
                    k = JDKit(add=None)
                    k.add(*lines)
                    p, out = self.drive(k, **env)
                    self.refused(k, p, out, why)

    def test_the_guard_reads_seconds_in_three_forms_either_order_and_the_contexts_form(self):
        ok = (f"`J_CTX={CTX}`", None)
        for text in ("The limit at 65,536 is 200 s.", "The limit at 65,536 is 200 seconds.",
                     "The limit at 65,536 is 200 second.", "Requests took 200 seconds, within the limit.",
                     "Requests took 200 s, under the limit.", "A request is a hang: 200 at 65,536.",
                     "A request unanswered within 200 at 65,536 hangs.", "The run is held to `-c 106496`.",
                     "The run is held to `-c 114688`."):
            for env in ({}, {"D_RUN": None, "D_PILOT": "load-j1"}):
                with self.subTest(text=text, env=env):
                    k = JDKit(add=None)
                    k.add(ok[0], f"`J_MANIFEST_SHA256={k.jsha[CTX]}`", text)
                    p, out = self.drive(k, **env)
                    self.refused(k, p, out, "an addendum to Phase J gives a limit in seconds or a context other than "
                                            "in the backticked forms")
        # sentences the guard leaves: no limit beside a number of seconds, and the forms themselves
        for text in ("The pilot's longest prompt took 35 s at the top level.", "Its limit holds.",
                     "Prompts held 113,664 tokens; the limit stays.", "The second request at 65,536 was answered."):
            with self.subTest(text=text):
                k = JDKit(add=None)
                k.add(ok[0], f"`J_MANIFEST_SHA256={k.jsha[CTX]}`", f"`J_REQUEST_LIMITS=65536:240,{TOP}:300`", text)
                p, out = self.drive(k)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], f"65536:240,{TOP}:300")

    def test_the_addendums_limits_take_precedence_and_its_context_is_the_runs(self):
        k = JDKit(add=None)
        k.add(f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={k.jsha[CTX]}`", f"`J_REQUEST_LIMITS=65536:240,{TOP}:360`")
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        e = k.runner_env("sq1")
        self.assertEqual((e["BENCH_REQUEST_LIMITS"], e["BENCH_CTX"]), (f"65536:240,{TOP}:360", CTX))
        self.assertIn(f"request limits: 65536:240,{TOP}:360", (out / "env.txt").read_text())

    def test_the_fallback_runs_at_106496_only_after_a_pilot_failed_the_margin(self):
        # load-j1 under `J_FALLBACK=106496` alone, before the run's addendum
        k = JDKit(add=None)
        k.add("`J_FALLBACK=106496`")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-j1")
        self.assertEqual(p.returncode, 0, p.stderr)
        e = k.runner_env("j1")
        self.assertEqual((e["BENCH_CTX"], e["BENCH_REQUEST_LIMITS"], e["BENCH_PROMPT_MANIFEST_SHA"]),
                         (FB_CTX, f"65536:180,{FB_TOP}:300", k.jsha[FB_CTX]))
        jlog = k.state / "jcontrol.log"
        self.assertEqual(jlog.read_text() if jlog.exists() else "",
                         f"j_control bench/j_control.py --fallback {k.head_sha()} "
                         f"{k.repo}/results/pilot/jload_20000101_000000\n")
        self.assertIn("fallback: pass", (out / "env.txt").read_text())
        self.assertIn(f"check --offline --ctx {FB_CTX}", (k.state / "gprompts.log").read_text())
        self.assertIn("6 arms, 0 differences", (out / "argv_check.txt").read_text())
        # the run at 106496
        k = JDKit(add=FB_CTX)
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_CTX"], FB_CTX)
        jlog = k.state / "jcontrol.log"
        self.assertIn(f"--ctx {FB_CTX}", jlog.read_text() if jlog.exists() else "")
        self.assertIn(f"--fallback {k.head_sha()}", jlog.read_text() if jlog.exists() else "")
        # without the precondition neither runs
        for env in ({}, {"D_RUN": None, "D_PILOT": "load-j1"}):
            with self.subTest(env=env):
                k = JDKit(add=FB_CTX)
                (k.state / "jfallback_fail").write_text("")
                p, out = self.drive(k, **env)
                self.refused(k, p, out, "`J_FALLBACK=106496` needs a pilot at 114,688 that failed the memory margin "
                                        "and no other check: refused: no pilot failed the margin")
        # and without the fallback's line it is not asked
        k = JDKit()
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-j1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse((k.state / "jcontrol.log").exists())


class TheSharedGuard(unittest.TestCase):
    """Item 8: bench/run_d.sh's guard of an addendum reads a number of seconds as "s", "second" or
    "seconds" for Phases G to M too, and their committed addenda still read."""

    limit = 240
    drive = TG.TheDriverZeroesTheOffsets.drive

    def test_seconds_spelled_out_are_caught_in_g_and_m(self):
        for kit, add, why in (
                (TG.DKit, lambda r: TG.add_to_phase_g(r, "\n### Addendum\n\nThe limit at 65,536 is 200 seconds.\n"),
                 "an addendum to Phase G gives request limits in seconds"),
                (TM.MDKit, lambda r: TM.add_to_phase_m(r, "\n### Addendum to Phase M\n\nThe limit is 150 seconds.\n"),
                 "an addendum to Phase M gives a request limit in seconds")):
            with self.subTest(why=why):
                k = kit()
                f = k.repo / "PREREGISTRATION.md"
                f.write_text(add(f.read_text()))
                if hasattr(k, "commit"):
                    k.commit("addendum")
                p, out = self.drive(k, D_RUN="g1" if kit is TG.DKit else "m1")
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(why, p.stderr)

    def test_the_committed_addenda_of_g_to_m_pass_the_widened_guard(self):
        reg = (ROOT / "PREREGISTRATION.md").read_text()
        guard = re.compile(r"limit[^.]*[0-9]+ s(econds?)?\b|[0-9]+ s(econds?)?\b[^.]*limit|a hang: [0-9]"
                           r"|unanswered within [0-9]", re.I)
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertEqual(src.count("[0-9]+ s(econds?)?\\b|[0-9]+ s(econds?)?\\b[^.]*limit"), 3)
        self.assertNotIn("[0-9]+ s\\b", src)
        for ph in "GHIM":
            m = re.search(rf"^## Phase {ph}:.*?(?=^## |\Z)", reg, re.M | re.S)
            add = JR.addenda(m.group(0))
            with self.subTest(phase=ph):
                self.assertIsNone(guard.search(JR.HB.joined(add)))
                self.assertTrue(add or ph == "J")


# --------------------------------------------------------------- the control --
JC = TH._load(ROOT / "bench" / "j_control.py", "j_control_t")


def kit_reg(k: "JKit", **over) -> dict:
    """registered()'s values with the kit's record, manifests and model files."""
    name, name2 = TM.OLD_NAME, TM.OLD2_NAME
    reg = {"problems": [], "manifest": {CTX: k.jsha if k.jctx == CTX else None, FB_CTX: k.jsha if k.jctx == FB_CTX
                                        else None},
           "record": k.rec_sha, "hang": (180, 300),
           "files": {"old": (f"models/UD-IQ4_XS/{name}", TM.sha_of(k.old1), k.old1.stat().st_size),
                     "second": (f"models/UD-IQ4_XS/{name2}", TM.sha_of(k.old2), k.old2.stat().st_size),
                     "new": (f"models/UD-IQ4_XS-mtp1207/{name}", TM.sha_of(k.new1), k.new1.stat().st_size)},
           "ctx": None, "manifest_sha": None, "limits": None, "addendum_limits": False, "fallback": False}
    reg.update(over)
    return reg


class JPilotKit:
    """A Phase J load pilot as bench/run_d.sh leaves it: j1/ written by the runner against the fake
    #33778 build on the two kit files (BENCH_LOAD_PILOT=on, BENCH_PILOT_SET=j1, the six arms), and
    the driver's files around it."""

    def __init__(self, peak: int | None = 23000, ctx: str = CTX):
        self.k = JKit(ctx=ctx)
        self.proc = self.k.run(BENCH_LOAD_PILOT="on", BENCH_PILOT_SET="j1", BENCH_ARMS=",".join(J_ARMS))
        assert self.proc.returncode == 0, self.proc.stdout + self.proc.stderr
        self.dir = self.k.t / "results" / "pilot" / "jload_20261223_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / "j1"))
        self.sha = "ab" * 20
        self.reg = kit_reg(self.k)
        new = self.reg["files"]["new"]
        (self.dir / "env.txt").write_text(
            "date: 2026-12-23T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-j1  client cpus: 8-10  sampler cpu: 11\n"
            f"new model file: {new[0]} sha256 {new[1]} ({new[2]} bytes)\n"
            "model check: checked: 4 files, 3 distinct, 30.0 s\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(TG.ZGATE)}\n"
            f"git: {self.sha} 0 modified tracked files\n")
        (self.dir / "offsets.txt").write_text(TG.OFFSETS_TXT)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            (self.dir / f).write_text(TG.ZEROED_STATE)
        (self.dir / "RUN_COMPLETE").write_text("2026-12-23T10:00:00+08:00\n")
        self.argv = {}
        for arm in J_ARMS:
            f = self.dir / "j1" / f"{arm}__rep0.json"
            r = json.loads(f.read_text())
            if peak is not None:
                r["load_pilot"]["peak_mib"] = peak
            f.write_text(json.dumps(r))
            self.argv[arm] = r["servers"][0]["argv"]
        self.cpus = {s.get("cpus_allowed") for a in J_ARMS for s in self.record(a)["servers"]} - {None}

    def record(self, arm: str, d: Path | None = None) -> dict:
        return json.loads(((d or self.dir) / "j1" / f"{arm}__rep0.json").read_text())

    def copy(self) -> Path:
        d = TG.scratch() / "results" / "pilot" / self.dir.name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, fn) -> None:
        r = self.record(arm, d)
        fn(r)
        (d / "j1" / f"{arm}__rep0.json").write_text(json.dumps(r))

    def patched(self, **reg):
        """The kit's servers are not at the registered path, port or vCPUs, and its builds' record,
        manifests and model files are the kit's: those, and only those, are the kit's."""
        import contextlib
        from unittest import mock
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(JR, "j_argv", lambda man, arm, ctx: self.argv.get(arm)))
        s.enter_context(mock.patch.object(JR, "g_depth_argv", lambda man, arm, ctx: self.argv.get(arm)))
        s.enter_context(mock.patch.object(JR, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(JR, "read_builds", lambda r: (self.k.builds, None)))
        s.enter_context(mock.patch.object(JR, "registered", lambda text=None: {**self.reg, **reg}))
        return s

    def control(self, d: Path | None = None) -> dict:
        with self.patched():
            return JC.control(d or self.dir)

    def main(self, *argv: str, **reg) -> tuple[int, str]:
        import contextlib
        import io
        buf = io.StringIO()
        with self.patched(**reg), contextlib.redirect_stdout(buf):
            rc = JC.main(list(argv))
        return rc, buf.getvalue()


def man_edit(fn):
    def f(d):
        p = d / "j1" / "manifest.json"
        m = json.loads(p.read_text())
        fn(m)
        p.write_text(json.dumps(m))
    return f


class ThePilotControl(unittest.TestCase):
    """Item 10: bench/j_control.py on a pilot the runner wrote, each registered check both ways."""

    @classmethod
    def setUpClass(cls):
        cls.kit = JPilotKit()

    def fails(self, edit, why: str, margin: bool = False) -> dict:
        d = self.kit.copy()
        edit(d)
        v = self.kit.control(d)
        self.assertEqual(v["verdict"], "fail", why)
        self.assertTrue(any(why in x for x in v["reasons"]), (why, v["reasons"]))
        self.assertEqual(any(why in x for x in v["margin"]), margin, (why, v["margin"]))
        return v

    def test_the_clean_pilot_passes_and_records_the_texts(self):
        v = self.kit.control()
        self.assertEqual(v["verdict"], "pass", v["reasons"])
        self.assertEqual(v["margin"], [])
        tags = JC.pilot_tags(TOP)
        self.assertEqual(tags, ["g_b1_65536", f"g_b1_{TOP}", f"g_c1_{TOP}", "g_b1_65536_r2"])
        # the fake server streams another text than it answers whole: recorded, not checked
        self.assertEqual(v["same_text"], {"depth 1, the two files": {t: True for t in tags},
                                          "depth 2, streamed or not": {t: False for t in tags}})
        self.assertEqual(sorted(v["counts"]), sorted(J_ARMS))
        self.assertEqual(sorted(v["pp"][BASE]), sorted([str(MID), str(TOP)]))
        self.assertEqual(len(v["pp"][BASE][str(MID)]), 2)
        self.assertEqual(self.kit.k.alive_fakes(), [])

    def test_each_server_names_its_arms_file_and_its_draft_context(self):
        for arm in J_ARMS:
            other = str(self.kit.k.new1 if arm == O1 else self.kit.k.old1)
            with self.subTest(arm=arm):
                self.fails(lambda d: self.kit.edit(d, arm, lambda r: r["servers"][0]["server_identity"].update(
                    model_path=other)), f"{arm} instance 1: its server log names the model")
                why = (f"{arm} instance 1: its log creates the MTP draft context against" if D.is_mtp(arm)
                       else f"{arm} instance 1: a baseline whose log creates an MTP draft context")
                self.fails(lambda d: self.kit.edit(d, arm, lambda r: r["servers"][0]["server_identity"].update(
                    mtp_draft_model=other)), why)

    def test_a_server_that_answered_nothing_names_its_file_too(self):
        for arm, other in ((O1, self.kit.k.new1), (N3, self.kit.k.old1)):
            with self.subTest(arm=arm):
                def extra(r, other=other):
                    s = dict(r["servers"][0], instance=2)
                    s["server_identity"] = dict(s["server_identity"], model_path=str(other))
                    r["servers"].append(s)
                self.fails(lambda d: self.kit.edit(d, arm, extra), f"{arm} instance 2: its server log names the model")

    def test_the_manifest_and_the_files_are_the_registered_ones(self):
        self.fails(man_edit(lambda m: m.update(stream=False)), "manifest.json is not the registered pilot: ['stream']")
        self.fails(man_edit(lambda m: m["request_body"]["not_streamed"].update(timings_per_token=True)),
                   "['request_body']")
        self.fails(man_edit(lambda m: m.update(pilot_set="g1")), "['pilot_set']")
        self.fails(man_edit(lambda m: m["arm_target"].update({O1: m["alt_target"]})), "['arm_target']")
        self.fails(man_edit(lambda m: m.update(prompt_file="bench/prompts/h_prompts.jsonl")), "['prompt_file']")
        self.fails(man_edit(lambda m: m["alt_target_files"][0].update(sha256="0" * 64)), "the new file's splits hash to")
        self.fails(man_edit(lambda m: m["target_files"][1].update(sha256="0" * 64)), "the old file's splits hash to")
        self.fails(lambda d: (d / "env.txt").write_text((d / "env.txt").read_text().replace("new model file", "x")),
                   "env.txt does not record the three model files hashed against their registered sha256")
        self.fails(lambda d: (d / "env.txt").write_text((d / "env.txt").read_text().replace("load-j1", "load-g1")),
                   "env.txt does not record a Phase J load pilot (pilot: load-j1)")

    def test_each_stream_and_window(self):
        for arm in STREAMED:
            with self.subTest(arm=arm):
                self.fails(lambda d: self.kit.edit(d, arm, lambda r: r["rows"][2].update(j_unplaced=[32, 33])),
                           f"{arm} g_c1_{TOP}: a window's end cannot be placed at 2 lengths from 32 tokens to its own")
                self.fails(lambda d: self.kit.edit(d, arm, lambda r: r["rows"][1].update(stream_ok=False)),
                           f"{arm} g_b1_{TOP}: its stream breaks the registration's rules")
                self.fails(lambda d: self.kit.edit(d, arm, lambda r: r["rows"][1].update(streamed=False)),
                           f"{arm} g_b1_{TOP}: a request of a streamed arm was not streamed")
        self.fails(lambda d: self.kit.edit(d, NOSTREAM, lambda r: r["rows"][1].update(streamed=True)),
                   f"{NOSTREAM} g_b1_{TOP}: a request of the non-streamed arm was streamed")

    def test_the_memory_margin_is_its_own_reason(self):
        for arm in (BASE, O1, N3):
            with self.subTest(arm=arm):
                v = self.fails(lambda d: self.kit.edit(d, arm, lambda r: r["load_pilot"].update(peak_mib=23700)),
                               f"{arm}: peak 23700 MiB, not at least 512 MiB under", margin=True)
                self.assertEqual(v["reasons"], v["margin"])

        def oom(d):
            log = d / "j1" / "server_logs" / f"{N2}__rep0__s1.log"
            log.write_text(log.read_text() + "ggml_backend_cuda_buffer_type_alloc_buffer: allocating: out of memory\n")
        v = self.fails(oom, f"{N2} instance 1: its log shows an allocation failure, a failed memory margin", margin=True)
        self.assertEqual(v["reasons"], v["margin"])

    def test_phase_g_and_hs_checks_carry_over(self):
        self.fails(lambda d: self.kit.edit(d, N2, lambda r: r["servers"][0]["server_log_facts"]["spec_params"]
                                           .update(n_max="3")), f"{N2} instance 1: its log shows parameters")
        self.fails(lambda d: self.kit.edit(d, BASE, lambda r: r["rows"][0].update(drafted_any=True)),
                   f"{BASE}: a baseline whose request drafted tokens")
        self.fails(lambda d: self.kit.edit(d, O1, lambda r: r["rows"][1].update(predicted_ms=1000.0)),
                   f"{O1} g_b1_{TOP}: the row keeps ['predicted_ms']")
        self.fails(lambda d: self.kit.edit(d, N1, lambda r: r["rows"][3].update(prompt_n=100)),
                   f"{N1} g_b1_65536_r2: prompt_n 100")
        self.fails(lambda d: self.kit.edit(d, N3, lambda r: r["rows"][2].update(batch_starts=[0])),
                   f"{N3} g_c1_{TOP}: batch starts [0], not")
        self.fails(lambda d: self.kit.edit(d, N2, lambda r: r.update(rows=[x for x in r["rows"]
                                                                           if not x["tag"].endswith(str(TOP))])),
                   f"{N2}: no request answered at {TOP:,}")
        self.fails(lambda d: (d / "j1" / "HANG.json").write_text("{}"),
                   "a request went unanswered within the load pilot's 900 s")

    def test_require_takes_its_own_commit_and_context(self):
        d = self.kit.copy()
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        self.assertIn("the same text, depth 1, the two files (recorded, not checked):", out)
        self.assertTrue((d / "pp.json").exists())
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha, "--ctx", CTX)
        self.assertEqual((rc, out.strip()), (0, f"pass {d} pilot commit {self.kit.sha} run commit {self.kit.sha}"))
        # an addendum's limits the pilot's prompt times do not need
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha, "--ctx", CTX, ctx=CTX,
                                limits={MID: 240, TOP: 300}, addendum_limits=True)
        self.assertEqual(rc, 1, out)
        self.assertIn("the addendum gives `J_REQUEST_LIMITS`, and no level's longest prompt time", out)
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha, "--ctx", FB_CTX)
        self.assertEqual(rc, 1, out)
        self.assertIn(f"the pilot ran at -c {CTX}, this run at -c {FB_CTX}", out)
        self.kit.edit(d, N1, lambda r: r["load_pilot"].update(peak_mib=24000))
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha, "--ctx", CTX)
        self.assertEqual(rc, 1, out)
        self.assertIn("j_control.json is not what the records give now", out)
        d = self.kit.copy()
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha, "--ctx", CTX)
        self.assertIn("has no j_control.json", out)

    def test_the_fallbacks_precondition(self):
        def saved(edit=None):
            d = self.kit.copy()
            if edit:
                edit(d)
            self.assertIn(self.kit.main(str(d))[0], (0, 1))
            return d
        margin = saved(lambda d: self.kit.edit(d, N3, lambda r: r["load_pilot"].update(peak_mib=23700)))
        rc, out = self.kit.main("--fallback", self.kit.sha, str(margin))
        self.assertEqual(rc, 0, out)
        self.assertTrue(out.startswith(f"pass {margin} at -c 114688 failed the memory margin alone"), out)
        for edit, why in ((None, "did not fail the memory margin"),
                          (lambda d: (self.kit.edit(d, N3, lambda r: r["load_pilot"].update(peak_mib=23700)),
                                      self.kit.edit(d, N2, lambda r: r["rows"][0].update(prompt_n=1))),
                           "failed other checks than the memory margin"),
                          (lambda d: (self.kit.edit(d, N3, lambda r: r["load_pilot"].update(peak_mib=23700)),
                                      (d / "env.txt").write_text((d / "env.txt").read_text().replace(
                                          " 0 modified", " 2 modified"))), "ran with 2 modified tracked files")):
            with self.subTest(why=why):
                d = saved(edit)
                rc, out = self.kit.main("--fallback", self.kit.sha, str(d))
                self.assertEqual(rc, 1, out)
                self.assertIn(why, out)
        rc, out = self.kit.main("--fallback", self.kit.sha)
        self.assertEqual((rc, out.strip()), (1, "refused: no load pilot at -c 114688"))
        # a pilot at 106496 is no pilot at 114688
        d = saved(man_edit(lambda m: m.update(ctx=FB_CTX)))
        rc, out = self.kit.main("--fallback", self.kit.sha, str(d))
        self.assertEqual((rc, out.strip()), (1, "refused: no load pilot at -c 114688"))
        # a saved verdict the records do not give now
        d = saved(lambda d: self.kit.edit(d, N3, lambda r: r["load_pilot"].update(peak_mib=23700)))
        self.kit.edit(d, N3, lambda r: r["load_pilot"].update(peak_mib=23800))
        rc, out = self.kit.main("--fallback", self.kit.sha, str(d))
        self.assertEqual(rc, 1, out)
        self.assertIn("j_control.json is missing or not what the records give now", out)


class TheLimitsAgainstThePilot(unittest.TestCase):
    """Item 10: the addendum's limits against the pilot's prompt times."""

    def v(self, mid: float, top: float, t: int = TOP) -> dict:
        return {"pp": {BASE: {str(MID): [mid / 2, mid], str(t): [top]}, N2: {str(MID): [1.0], str(t): [1.0]}}}

    def reg(self, limits=None, ctx=CTX) -> dict:
        return {"hang": (180, 300), "ctx": ctx, "limits": limits, "addendum_limits": limits is not None}

    def test_each_case(self):
        def P(*a):
            return " | ".join(JC.limit_problems(*a))
        self.assertEqual(P(self.v(59.9, 99.9), self.reg(), CTX), "")
        self.assertEqual(P(self.v(60.0, 100.0), self.reg(), CTX), "")
        self.assertIn("exceeds a third of its limit, and the addendum gives no `J_REQUEST_LIMITS`",
                      P(self.v(60.1, 50.0), self.reg(), CTX))
        self.assertIn("at 113,664", P(self.v(10.0, 100.5), self.reg(), CTX))
        self.assertEqual(P(self.v(70.0, 50.0), self.reg({MID: 240, TOP: 300}), CTX), "")
        self.assertEqual(P(self.v(10.0, 130.0), self.reg({MID: 180, TOP: 420}), CTX), "")
        self.assertIn("not whole minutes of at least three times", P(self.v(70.0, 50.0), self.reg({MID: 250, TOP: 300}),
                                                                     CTX))
        self.assertIn("not whole minutes of at least three times", P(self.v(70.0, 50.0), self.reg({MID: 180, TOP: 300}),
                                                                     CTX))
        self.assertIn("whose limit stays the hang's 300 s", P(self.v(70.0, 50.0), self.reg({MID: 240, TOP: 360}), CTX))
        self.assertIn("no level's longest prompt time", P(self.v(10.0, 10.0), self.reg({MID: 240, TOP: 300}), CTX))
        # at the fallback, the top level's limit is the hang's 113,664 one
        self.assertEqual(P(self.v(10.0, 99.0, FB_TOP), self.reg(ctx=FB_CTX), FB_CTX), "")
        self.assertIn("at 105,472", P(self.v(10.0, 101.0, FB_TOP), self.reg(ctx=FB_CTX), FB_CTX))


# ---------------------------------------------------------------- the report --
DOCS = JP.DOCS
G_TAG = JR.G.tag_of
EFFECT = {BASE: 0.0, O1: LOG(1.31), N1: LOG(1.30), N2: LOG(1.40), N3: LOG(1.38), NOSTREAM: LOG(1.40)}


def mk_row(n: int, rate: float, slow: tuple | None = None, streamed: bool = True, finish=None, text="t") -> dict:
    """A counted row of n tokens at `rate` tokens a second, one step a token; `slow` = (m, r) runs
    its first m tokens at r instead."""
    steps, ms = [], 0.0
    for i in range(1, n + 1):
        ms += 1000.0 / (slow[1] if slow and i <= slow[0] else rate)
        steps.append([i, round(ms, 6), 0, 0, round(ms, 6)])
    t = {"prompt_n": 100, "prompt_ms": 30000.0, "predicted_n": n, "predicted_ms": steps[-1][1]}
    row = {"predicted_n": n, "predicted_ms": steps[-1][1], "timings": t, "usage": {"prompt_tokens": 100},
           "finish_reason": finish or ("length" if n == 512 else "stop"), "content": text, "reasoning_content": "",
           "streamed": streamed, "draft_n": 0, "draft_n_accepted": 0}
    if streamed:
        row["stream"] = {"steps": steps, "closing": {"timings": t}, "tokens_without_chunk": 0, "answered": True,
                         "problems": []}
    return row


def mk_tab(effects=None, sd=0.003, n=None, drop=(), seed=5, slow=None, top=TOP, rnd="sq1") -> dict:
    """{(arm, block, tag): attempt} over six blocks, eight documents and two levels: each request's
    rate e^(log 20 + effect + noise), n(arm, p, lv) tokens."""
    effects = {**EFFECT, **(effects or {})}
    r = __import__("random").Random(seed)
    out = {}
    for b in range(6):
        for p in DOCS:
            for lv in (MID, top):
                for arm in J_ARMS:
                    if (arm, b, p, lv) in drop:
                        continue
                    e = effects[arm](b, p, lv) if callable(effects[arm]) else effects[arm]
                    rate = math.exp(LOG(20) + e + r.gauss(0, sd))
                    nn = n(arm, b, p, lv) if n else 512
                    row = mk_row(nn, rate, slow(arm, b, p, lv) if slow else None, streamed=arm != NOSTREAM)
                    out[(arm, b, G_TAG(p, lv))] = {"round": rnd, "arm": arm, "block": b, "tag": G_TAG(p, lv),
                                                   "doc": p, "level": lv, "row": row, "instance": 2,
                                                   "since_ready_s": 100.0, "ok": True, "answered": True,
                                                   "crash": None, "attempt": 1, "tokens": 100}
    return out


def read(tab, failing=frozenset(), gated=False, top=TOP, whole=False, gap=0):
    out = JR.left_out(tab)
    k = JR.k_of(tab, (MID, top))
    d = JR.Data(tab, out, top, k, gap=gap)
    comps = JR.comparisons(d, whole)
    kn = JR.judge(comps, set(failing), gated)
    dec = JR.decision(comps, set(failing), gated, kn, top)
    return d, comps, kn, dec


def by(comps):
    return {(c["family"], c["arm"], c["level"]): c for c in comps}


class TheWindowReading(unittest.TestCase):
    """Item 12: k(p, L) for each cell, and each streamed request read over its first k tokens."""

    def test_k_is_the_fewest_tokens_of_the_five_streamed_arms(self):
        def n(arm, b, p, lv):
            if (p, lv) == ("b2", TOP):
                return {N3: 300, O1: 300, NOSTREAM: 40}.get(arm, 400) if b == 4 else 450
            if (p, lv) == ("c3", MID):
                return 100 if (arm, b) == (BASE, 1) else 512
            if (p, lv) == ("c4", TOP):
                return 200 if (arm, b) == (N3, 5) else 512      # the last block, document and level
            return 512
        tab = mk_tab(n=n)
        k = JR.k_of(tab, (MID, TOP))
        self.assertEqual(k[("c4", TOP)], (200, [N3]))
        self.assertEqual(k[("b2", TOP)], (300, [O1, N3]))
        self.assertEqual(k[("c3", MID)], (100, [BASE]))
        self.assertEqual(k[("b1", MID)], (512, J_ARMS[:5]))
        # the non-streamed arm's 40 tokens are not k's
        tab = mk_tab(n=lambda a, b, p, lv: 40 if a == NOSTREAM else 512)
        self.assertEqual({v[0] for v in JR.k_of(tab, (MID, TOP)).values()}, {512})
        # a cell no streamed arm answered has no k
        tab = mk_tab(drop={(a, b, "b3", MID) for a in STREAMED for b in range(6)})
        self.assertNotIn(("b3", MID), JR.k_of(tab, (MID, TOP)))

    def test_each_request_is_read_over_its_first_k_tokens(self):
        # every arm's first 100 tokens at 10 tokens a second, the rest at its own rate; one baseline
        # request of 100 tokens sets k = 100 for its cell
        def n(arm, b, p, lv):
            return 100 if (arm, b, p, lv) == (BASE, 2, "b1", MID) else 512
        tab = mk_tab(n=n, slow=lambda a, b, p, lv: (100, 10.0), sd=0.0)
        d = JR.Data(tab, JR.left_out(tab), TOP, JR.k_of(tab, (MID, TOP)))
        for arm in STREAMED:
            for b in (0, 3, 5):
                with self.subTest(arm=arm, b=b):
                    self.assertAlmostEqual(d.window(arm, b, "b1", MID), LOG(10.0 / 1000), places=6)
                    self.assertGreater(d.whole(arm, b, "b1", MID), LOG(10.0 / 1000) + 0.5)
                    # another cell keeps k = 512: its window is the whole response
                    self.assertAlmostEqual(d.window(arm, b, "c2", TOP), d.whole(arm, b, "c2", TOP), places=9)
        # over the window the arms tie in that cell; whole, they differ
        vals, _ = d.d(N2, BASE, MID)
        self.assertAlmostEqual(vals[("b1", 0)], 0.0, places=9)
        vals, _ = d.d(N2, BASE, MID, whole=True)
        self.assertGreater(vals[("b1", 0)], 0.1)

    def test_the_end_falls_at_the_step_reaching_k(self):
        tab = mk_tab(sd=0.0)
        a = tab[(N3, 1, G_TAG("c1", MID))]
        steps = [[1, 50.0, 0, 0, 50.0], [4, 120.0, 3, 2, 120.0], [9, 300.0, 9, 6, 300.0], [512, 9000.0, 600, 400, 9000.0]]
        a["row"]["stream"]["steps"] = steps
        d = JR.Data(tab, set(), TOP, {**JR.k_of(tab, (MID, TOP)), ("c1", MID): (5, [N3])})
        self.assertAlmostEqual(d.window(N3, 1, "c1", MID), LOG(9 / 300.0))
        d = JR.Data(tab, set(), TOP, {**JR.k_of(tab, (MID, TOP)), ("c1", MID): (4, [N3])})
        self.assertAlmostEqual(d.window(N3, 1, "c1", MID), LOG(4 / 120.0))

    def test_the_sensitivity_windows_end_16_tokens_earlier_and_leave_out_cells_below_32(self):
        def n(arm, b, p, lv):
            return {("b1", MID): 47, ("b2", MID): 48}.get((p, lv), 512)
        tab = mk_tab(n=n, sd=0.0, slow=lambda a, b, p, lv: (32, 5.0))
        k = JR.k_of(tab, (MID, TOP))
        d0 = JR.Data(tab, JR.left_out(tab), TOP, k)
        d16 = JR.Data(tab, JR.left_out(tab), TOP, k, gap=16)
        self.assertNotIn(("b1", MID), d0.out)
        self.assertIn(("b1", MID), d16.out)             # 47 - 16 = 31, below 32
        self.assertNotIn(("b2", MID), d16.out)          # 48 - 16 = 32
        self.assertAlmostEqual(d16.window(BASE, 0, "b2", MID), LOG(5.0 / 1000), places=6)
        self.assertGreater(d0.window(BASE, 0, "b2", MID), LOG(5.0 / 1000) + 0.05)
        self.assertAlmostEqual(d16.window(BASE, 0, "c1", TOP), LOG(496 / (32 * 200.0 + 464 * 50.0)), places=4)


class TheFamilies(unittest.TestCase):
    """Item 12: the four families, their levels and verdicts, and what judges a level."""

    def test_a_clean_run_is_judged_throughout_at_the_registered_levels(self):
        d, comps, kn, dec = read(mk_tab())
        self.assertEqual(kn, "holds")
        b = by(comps)
        self.assertEqual([c["family"] for c in comps], ["known negative"] + ["positive"] * 6 + ["question 1"] * 4
                         + ["question 2"] * 2)
        for c in comps:
            self.assertTrue(c["judged"], c)
        self.assertAlmostEqual(comps[0]["est"]["level"], 0.90)
        for lv in (MID, TOP):
            for x in JP.SETTINGS:
                self.assertAlmostEqual(b[("positive", x, lv)]["est"]["level"], 1 - 0.05 / 6)
                self.assertEqual(b[("positive", x, lv)]["verdict"], "faster; eligible")
            self.assertAlmostEqual(b[("question 1", N2, lv)]["est"]["level"], 0.95)
            self.assertEqual(b[("question 1", N2, lv)]["verdict"], JR.SHOWN)
            self.assertEqual(b[("question 1", N3, lv)]["verdict"], JR.SHOWN)
            self.assertAlmostEqual(b[("question 2", N1, lv)]["est"]["level"], 0.975)
            self.assertEqual(b[("question 2", N1, lv)]["verdict"], "slower")
            self.assertAlmostEqual(math.exp(b[("question 1", N2, lv)]["est"]["m"]), 1.31 / 1.40, places=2)
        self.assertEqual(dec["setting"], N2)

    def test_each_verdicts_bound(self):
        mk = lambda f, m, lo, hi: {"family": f, "est": {"m": m, "lo": lo, "hi": hi}}     # noqa: E731
        V = JR.verdict
        self.assertEqual(V(mk("known negative", 0, LOG(0.9901), LOG(1.0099))), "holds")
        self.assertEqual(V(mk("known negative", 0, LOG(0.9899), LOG(1.0099))), "fails")
        self.assertEqual(V(mk("known negative", 0, LOG(0.9901), LOG(1.0101))), "fails")
        self.assertEqual(V(mk("positive", 0, LOG(1.0101), 1)), "faster; eligible")
        self.assertEqual(V(mk("positive", 0, LOG(1.0099), 1)), "faster; not eligible")
        self.assertEqual(V(mk("positive", 0, -1e-9, 1)), "not shown faster")
        self.assertEqual(V(mk("question 1", 0, -1, LOG(0.9799))), JR.SHOWN)
        self.assertEqual(V(mk("question 1", 0, -1, LOG(0.9801))), JR.NOT_SHOWN)
        self.assertEqual(V(mk("question 2", 0, 1e-9, 1)), "faster")
        self.assertEqual(V(mk("question 2", 0, -1, -1e-9)), "slower")
        self.assertEqual(V(mk("question 2", 0, -1e-9, 1e-9)), "not shown either way")

    def test_two_documents_out_at_a_level_are_judged_and_three_are_not(self):
        for n_out, judged in ((2, True), (3, False)):
            for lv in (MID, TOP):
                with self.subTest(n_out=n_out, lv=lv):
                    bad = DOCS[1:1 + n_out]
                    tab = mk_tab(n=lambda a, b, p, l: 31 if (p in bad and l == lv and (a, b) == (N1, 3)) else 512)
                    d, comps, kn, dec = read(tab)
                    for c in comps[1:]:
                        self.assertEqual(c["judged"], judged if c["level"] == lv else True, c["why"])
                        if c["level"] == lv:
                            self.assertEqual(sorted(c["est"]["gone"]), sorted(bad))
        # ended other than by length or stop
        tab = mk_tab()
        tab[(N1, 3, G_TAG("c4", TOP))]["row"]["finish_reason"] = "error"
        self.assertIn(("c4", TOP), JR.left_out(tab))

    def test_a_document_needs_four_blocks_of_both_arms(self):
        for nb, short in ((2, True), (3, True), (4, False)):
            with self.subTest(blocks_dropped=6 - nb):
                drop = {(O1, b, "b4", TOP) for b in range(nb, 6)}
                d, comps, kn, dec = read(mk_tab(drop=drop))
                c = by(comps)[("question 1", N2, TOP)]
                self.assertEqual("b4" in c["est"]["short"], short)
                self.assertEqual(c["est"]["docs"], [p for p in DOCS if not (short and p == "b4")])

    def test_the_known_negative_counts_blocks_with_both_arms_at_every_cell_kept(self):
        for nb, judged in ((3, False), (4, True)):
            with self.subTest(blocks=nb):
                drop = {(NOSTREAM, b, "c2", MID) for b in range(nb, 6)}
                d, comps, kn, dec = read(mk_tab(drop=drop))
                self.assertEqual(comps[0]["est"]["blocks"], list(range(nb)))
                self.assertEqual(kn, "holds" if judged else "not judged")
                self.assertEqual(dec["setting"], N2 if judged else None)
                for c in comps[1:]:
                    self.assertEqual(c["judged"], judged)
        # a cell left out of every comparison does not spoil a block
        tab = mk_tab(drop={(NOSTREAM, b, "c2", MID) for b in range(6)} | {(N2, b, "c2", MID) for b in range(6)})
        for b in range(6):
            tab[(BASE, b, G_TAG("c2", MID))]["row"]["predicted_n"] = 20
        d, comps, kn, dec = read(tab)
        self.assertEqual((comps[0]["est"]["cells"], comps[0]["est"]["blocks"]), (15, list(range(6))))
        self.assertEqual(kn, "holds")

    def test_the_known_negative_is_blocks_only_and_its_failure_withholds_every_other_verdict(self):
        tab = mk_tab(effects={NOSTREAM: LOG(1.40 / 1.02)})
        d, comps, kn, dec = read(tab)
        self.assertEqual(kn, "fails")
        self.assertAlmostEqual(math.exp(comps[0]["est"]["m"]), 1.02, places=2)
        self.assertEqual(comps[0]["est"]["df"], 5)
        for c in comps[1:]:
            self.assertEqual((c["judged"], c["why"]), (False, "the known negative fails"))
        self.assertIsNone(dec["setting"])
        self.assertEqual(dec["why"], "the known negative fails")
        # its interval is the blocks' alone
        pb = comps[0]["est"]["pb"]
        lo, hi = AR_interval(st_mean(pb), st_sd(pb) / math.sqrt(6), 5, 0.90)
        self.assertAlmostEqual(comps[0]["est"]["lo"], lo)
        self.assertAlmostEqual(comps[0]["est"]["hi"], hi)

    def test_an_arm_failing_the_crash_rule_is_not_judged(self):
        for arm in (O1, N1, N2, N3, NOSTREAM):
            with self.subTest(arm=arm):
                d, comps, kn, dec = read(mk_tab(), failing={arm})
                for c in comps:
                    if c["family"] == "known negative" or kn == "holds":
                        self.assertEqual(c["judged"], arm not in c["arms"], (c["family"], c["arm"]))
                self.assertEqual(kn, "not judged" if arm in (N2, NOSTREAM) else "holds")


def AR_interval(m, se, df, level):
    return JR.A.interval(m, se, df, level)


def st_mean(xs):
    return sum(xs) / len(xs)


def st_sd(xs):
    m = st_mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def comp(family, arm, lv, m, lo, hi, judged=True):
    arms = {"positive": (arm,), "question 1": (O1, arm), "question 2": (N1, O1)}[family]
    return {"family": family, "arm": arm, "arms": arms, "level": lv,
            "est": {"m": m, "lo": lo, "hi": hi, "judged": judged, "docs": DOCS if judged else DOCS[:5],
                    "gone": [] if judged else list(DOCS[5:]), "short": [], "level": 0.95}}


SHOWN_E = (LOG(0.93), LOG(0.92), LOG(0.95))       # the old file at depth 1 more than 2 % slower
NOT_SHOWN_E = (LOG(0.99), LOG(0.97), LOG(1.01))
ELIG = (LOG(1.3), LOG(1.25), LOG(1.35))
NOT_ELIG = (LOG(1.02), LOG(1.005), LOG(1.04))
NOT_FASTER = (0.0, -0.01, 0.01)


def fake_comps(q1=None, pc=None, unjudged=(), kn=(0.0, -0.001, 0.001)):
    """Comparisons whose estimates the test sets: q1[(x, lv)] and pc[(x, lv)] as (m, lo, hi); every
    key in `unjudged` short of documents."""
    q1 = {**{(x, lv): SHOWN_E for x in (N2, N3) for lv in (MID, TOP)}, **(q1 or {})}
    pc = {**{(x, lv): ELIG for x in JP.SETTINGS for lv in (MID, TOP)}, **(pc or {})}
    out = [{"family": "known negative", "arm": N2, "arms": (N2, NOSTREAM), "level": None,
            "est": {"m": kn[0], "lo": kn[1], "hi": kn[2], "judged": True, "blocks": list(range(6)), "level": 0.9}}]
    for x in JP.SETTINGS:
        for lv in (MID, TOP):
            out.append(comp("positive", x, lv, *pc[(x, lv)], judged=("positive", x, lv) not in unjudged))
    for x in (N2, N3):
        for lv in (MID, TOP):
            out.append(comp("question 1", x, lv, *q1[(x, lv)], judged=("question 1", x, lv) not in unjudged))
    for lv in (MID, TOP):
        out.append(comp("question 2", N1, lv, 0.0, -0.01, 0.01))
    return out


def decide(q1=None, pc=None, unjudged=(), failing=(), gated=False, kn=(0.0, -0.001, 0.001)):
    cs = fake_comps(q1, pc, unjudged, kn)
    state = JR.judge(cs, set(failing), gated)
    return JR.decision(cs, set(failing), gated, state, TOP), cs, state


class TheDecision(unittest.TestCase):
    """Item 12: the decision as `setting` in analysis/j2_predictions.py gives it, its unknowns, and the
    README's sentences."""

    def test_question_1_and_phase_as_form_between_two_that_pass(self):
        # both pass, depth 2's smaller estimate the higher: the reference and the smaller depth
        dec, _, _ = decide(q1={(N3, MID): (LOG(0.94), LOG(0.93), LOG(0.95))})
        self.assertEqual((dec["setting"], dec["passing"], dec["chosen"]), (N2, [N2, N3], N2))
        # depth 3's smaller estimate more than 2 % above depth 2's: depth 3
        dec, _, _ = decide(q1={(N3, MID): (LOG(0.90), LOG(0.89), LOG(0.91)), (N3, TOP): (LOG(0.90), LOG(0.89),
                                                                                            LOG(0.91))})
        self.assertEqual(dec["setting"], N3)
        # depth 3 the higher by less than 2 %: depth 2 still
        dec, _, _ = decide(q1={(N3, MID): (LOG(0.92), LOG(0.91), LOG(0.93)), (N3, TOP): (LOG(0.92), LOG(0.91),
                                                                                            LOG(0.93))})
        self.assertEqual(dec["setting"], N2)
        # one passes at both levels
        for x in (N2, N3):
            other = N3 if x == N2 else N2
            with self.subTest(x=x):
                dec, _, _ = decide(q1={(other, TOP): NOT_SHOWN_E})
                self.assertEqual((dec["setting"], dec["passing"]), (x, [x]))
        # shown at one level alone is no pass; none passes: the old file at depth 1 stays
        dec, _, _ = decide(q1={(N2, TOP): NOT_SHOWN_E, (N3, MID): NOT_SHOWN_E})
        self.assertEqual((dec["setting"], dec["passing"], dec["why"]), (O1, [], None))

    def test_the_fallback_in_its_order(self):
        cases = [({(N2, TOP): NOT_ELIG}, {}, N3),                                    # chosen not eligible: the other
                 ({(N2, TOP): NOT_ELIG}, {(N3, MID): NOT_SHOWN_E}, O1),              # none other passed: O1
                 ({(N2, TOP): NOT_ELIG, (O1, MID): NOT_ELIG}, {(N3, MID): NOT_SHOWN_E}, N3),
                 ({(N2, TOP): NOT_ELIG, (O1, MID): NOT_ELIG, (N3, MID): NOT_ELIG}, {(N3, MID): NOT_SHOWN_E}, "none"),
                 ({(O1, TOP): NOT_ELIG}, {(N2, MID): NOT_SHOWN_E, (N3, MID): NOT_SHOWN_E}, N2)]
        for pc, q1, want in cases:
            with self.subTest(pc=pc, q1=q1):
                dec, _, _ = decide(q1=q1, pc=pc)
                self.assertEqual(dec["setting"], want)

    def test_no_decision_and_its_reasons(self):
        dec, _, _ = decide(gated=True)
        self.assertEqual((dec["setting"], dec["why"]), (None, "no verdicts in this run"))
        dec, _, st_ = decide(kn=(LOG(1.02), LOG(1.015), LOG(1.025)))
        self.assertEqual((dec["setting"], dec["why"], st_), (None, "the known negative fails", "fails"))
        # the known negative's state alone gates the decision, whatever the other comparisons show
        cs = fake_comps()
        JR.judge(cs, set(), False)
        for state in ("fails", "not judged"):
            self.assertIsNone(JR.decision(cs, set(), False, state, TOP)["setting"], state)
        self.assertEqual(JR.decision(cs, set(), False, "holds", TOP)["setting"], N2)
        dec, _, _ = decide(pc={(x, lv): NOT_FASTER for x in JP.SETTINGS for lv in (MID, TOP)})
        self.assertEqual((dec["setting"], dec["why"]),
                         (None, "none of the three settings is shown faster than no speculation at either level"))
        # a setting faster at one level is enough for the positive control
        pc = {(x, lv): NOT_FASTER for x in JP.SETTINGS for lv in (MID, TOP)}
        pc[(N3, TOP)] = ELIG
        dec, _, _ = decide(pc=pc)
        self.assertIsNotNone(dec["setting"])
        for arm in (N2, NOSTREAM):
            dec, _, _ = decide(failing={arm})
            self.assertEqual(dec["setting"], None, arm)
            self.assertIn("known negative", dec["why"])
            dec, _, _ = decide(failing={arm, O1})
            self.assertEqual(dec["setting"], "none", arm)

    def test_the_old_file_at_depth_1_failing_the_crash_rule(self):
        # question 1 has nothing to compare: no candidate passes; the smaller eligible depth
        dec, _, _ = decide(failing={O1})
        self.assertEqual((dec["setting"], dec["passing"]), (N2, []))
        dec, _, _ = decide(failing={O1}, pc={(N2, MID): NOT_ELIG})
        self.assertEqual(dec["setting"], N3)
        dec, _, _ = decide(failing={O1}, pc={(N2, MID): NOT_ELIG, (N3, TOP): NOT_ELIG})
        self.assertEqual((dec["setting"], dec["why"]), ("none", None))
        # an eligibility unknown that decides it: no decision, these requests without speculation
        dec, _, _ = decide(failing={O1}, unjudged={("positive", N2, TOP)})
        self.assertEqual((dec["setting"], dec["unknown"]), ("none", [TOP]))
        self.assertIn("not all judged", dec["why"])
        dec, _, _ = decide(failing={O1}, kn=(LOG(1.02), LOG(1.015), LOG(1.025)))
        self.assertEqual(dec["setting"], "none")

    def test_unknowns_decide_when_every_outcome_agrees(self):
        # depth 2 shown at 65,536, unknown at the top level, depth 3 not shown: depth 2 or the old file
        dec, _, _ = decide(q1={(N3, MID): NOT_SHOWN_E}, unjudged={("question 1", N2, TOP)})
        self.assertEqual((dec["setting"], dec["unknown"]), (None, [TOP]))
        # depth 2 not shown at 65,536: whatever the top level shows, it does not pass
        dec, _, _ = decide(q1={(N2, MID): NOT_SHOWN_E, (N3, MID): NOT_SHOWN_E},
                           unjudged={("question 1", N2, TOP)})
        self.assertEqual((dec["setting"], dec["unknown"], dec["why"]), (O1, [], None))
        # both pass but an estimate is unknown: either may be chosen
        dec, _, _ = decide(unjudged={("question 1", N3, TOP)})
        self.assertIsNone(dec["setting"])
        # the chosen one's eligibility unknown at a level: no decision; known not eligible elsewhere: decided
        dec, _, _ = decide(unjudged={("positive", N2, MID)})
        self.assertIsNone(dec["setting"])
        dec, _, _ = decide(pc={(N2, TOP): NOT_ELIG}, unjudged={("positive", N2, MID)})
        self.assertEqual(dec["setting"], N3)
        # the unknown level is named
        dec, _, _ = decide(q1={(N3, MID): NOT_SHOWN_E}, unjudged={("question 1", N2, MID)})
        self.assertEqual(dec["unknown"], [MID])

    def readme(self, **kw):
        dec, cs, st_ = decide(**kw)
        return dec, " ".join(JR.readme(dec, cs, set(kw.get("failing", ())), list(mk_tab().values()), TOP, st_))

    def test_the_readme_names_the_path_a_setting_came_by(self):
        moved = "the old file at depth 1 was shown more than 2 % slower than it at both levels"
        # A: depth 2 passes and is not eligible, depth 3 does not pass and is, the old file is not
        dec, x = self.readme(q1={(N3, MID): NOT_SHOWN_E}, pc={(N2, TOP): NOT_ELIG, (O1, MID): NOT_ELIG})
        self.assertEqual(dec["setting"], N3)
        self.assertNotIn(moved, x)
        self.assertIn("to the new file at depth 3 by eligibility: the new file at depth 2 passed question 1 but was "
                      "not eligible; the old file at depth 1 was not eligible; the new file at depth 3 is the smaller "
                      "eligible depth of the new file.", x)
        # B: both pass and neither is eligible; the old file is, and stays
        dec, x = self.readme(pc={(N2, MID): NOT_ELIG, (N3, MID): NOT_ELIG})
        self.assertEqual(dec["setting"], O1)
        self.assertIn("the old file at depth 1 stays: the new file at depth 2 and the new file at depth 3 passed "
                      "question 1 but were not eligible, and the old file at depth 1 is eligible.", x)
        self.assertNotIn("was not shown more than 2 % faster", x)
        # C: the old file fails the crash rule; depth 2 by eligibility, question 1 not judged
        dec, x = self.readme(failing={O1})
        self.assertEqual(dec["setting"], N2)
        self.assertNotIn(moved, x)
        self.assertIn(f"{O1} failed the crash rule, so question 1 compared nothing; the new file at depth 2 is the "
                      f"smaller eligible depth", x)
        # D: depth 2 shown at 65,536 and not judged at the top; depth 2 whatever the unknown
        dec, x = self.readme(q1={(N3, MID): NOT_SHOWN_E}, unjudged={("question 1", N2, TOP)},
                             pc={(O1, MID): NOT_ELIG, (N3, MID): NOT_ELIG})
        self.assertEqual((dec["setting"], dec["why"]), (N2, None))
        self.assertNotIn(moved, x)
        self.assertIn("(not judged at 113,664); the old file at depth 1 was not eligible", x)
        # both pass, the chosen one not eligible: the other, by the fallback, not by an untested choice
        dec, x = self.readme(pc={(N2, MID): NOT_ELIG})
        self.assertEqual(dec["setting"], N3)
        self.assertIn(moved, x)
        self.assertNotIn("was not tested", x)
        self.assertIn("Phase A's form chose the new file at depth 2, which was not eligible, so the setting is the "
                      "other.", x)
        # no speculation names every arm failing the crash rule
        dec, x = self.readme(failing={O1, N3}, pc={(N2, MID): NOT_ELIG})
        self.assertEqual(dec["setting"], "none")
        self.assertIn(f"these requests run without speculation: {O1} failed the crash rule and neither depth of the "
                      f"new file was eligible (failing it: {O1}, {N3}).", x)
        self.assertNotIn("until a registered rerun", x)
        dec, x = self.readme(failing={N1}, pc={(x_, MID): NOT_ELIG for x_ in JP.SETTINGS})
        self.assertIn(f"MTP was not shown more than 1 % faster on prompts of this length on this host ({N1} failed "
                      f"the crash rule).", x)

    def test_a_candidate_failing_the_crash_rule_is_said_and_not_read_as_not_judged(self):
        # the old file stays: depth 2 not shown at 65,536, depth 3 failing the crash rule
        dec, x = self.readme(q1={(N2, MID): NOT_SHOWN_E}, failing={N3})
        self.assertEqual((dec["setting"], dec["q1_open"]), (O1, []))
        self.assertIn("the old file at depth 1 stays: the new file was not shown more than 2 % faster at both levels "
                      "at depth 2 or 3; the new file at depth 3 failed the crash rule.", x)
        self.assertNotIn("not judged", x)
        # by eligibility: the old file not eligible, depth 2 the smaller eligible depth
        dec, x = self.readme(q1={(N2, MID): NOT_SHOWN_E}, failing={N3}, pc={(O1, MID): NOT_ELIG})
        self.assertEqual(dec["setting"], N2)
        self.assertIn("at both levels at depth 2 or 3; the new file at depth 3 failed the crash rule; the old file at "
                      "depth 1 was not eligible; the new file at depth 2 is the smaller eligible depth", x)
        self.assertNotIn("not judged", x)
        # one passing and not eligible, the old file staying
        dec, x = self.readme(q1={(N3, MID): NOT_SHOWN_E}, pc={(N2, MID): NOT_ELIG})
        self.assertEqual((dec["setting"], dec["passing"]), (O1, [N2]))
        self.assertIn("the old file at depth 1 stays: the new file at depth 2 passed question 1 but was not eligible, "
                      "and the old file at depth 1 is eligible.", x)
        self.assertNotIn("was not shown more than 2 % faster", x)
        # the old file stays with question 1 not judged at a level that cannot change it
        dec, x = self.readme(q1={(N2, MID): NOT_SHOWN_E, (N3, MID): NOT_SHOWN_E}, unjudged={("question 1", N2, TOP)})
        self.assertEqual((dec["setting"], dec["q1_open"]), (O1, [TOP]))
        self.assertIn("at both levels at depth 2 or 3 (question 1 not judged at 113,664).", x)

    def test_the_reports_decision_lines(self):
        L = JR.decision_lines
        dec, _, _ = decide(gated=True, failing={O1})
        self.assertEqual(L(dec, {O1}), ["Setting for requests of 65,536 tokens or more: no decision (no verdicts in "
                                        "this run); these requests run without speculation until a registered "
                                        "rerun, the old file at depth 1 failing the crash rule."])
        dec, _, _ = decide(gated=True)
        self.assertEqual(L(dec, set()), ["Setting for requests of 65,536 tokens or more: no decision (no verdicts in "
                                         "this run); the old file at depth 1 stays."])
        untested = "Both candidates pass; the choice between them is Phase A's form on point estimates, untested."
        dec, _, _ = decide()
        self.assertEqual(L(dec, set()), ["Setting for requests of 65,536 tokens or more: the new file at depth 2.",
                                         untested])
        dec, _, _ = decide(pc={(N2, MID): NOT_ELIG})
        self.assertEqual(L(dec, set()), ["Setting for requests of 65,536 tokens or more: the new file at depth 3."])

    def test_without_a_decision_no_clocks_and_no_setting(self):
        clocks = "The setting was measured at stock clocks"
        for kw in ({"gated": True}, {"kn": (LOG(1.02), LOG(1.015), LOG(1.025))},
                   {"pc": {(x_, lv): NOT_FASTER for x_ in JP.SETTINGS for lv in (MID, TOP)}}):
            with self.subTest(kw=kw):
                dec, x = self.readme(**kw)
                self.assertIsNotNone(dec["why"])
                self.assertNotIn(clocks, x)
        dec, x = self.readme()
        self.assertIn(clocks, x)
        # a gated run whose old file at depth 1 fails the crash rule takes no decision
        dec, x = self.readme(gated=True, failing={O1})
        self.assertEqual(dec["why"], "no verdicts in this run")
        self.assertIn(f"no decision was taken (no verdicts in this run), and with {O1} failing the crash rule these "
                      f"requests run without speculation until a registered rerun.", x)
        self.assertNotIn("MTP was not shown", x)

    def test_the_readme_says_which_case_it_was(self):
        tab = mk_tab()
        att = [a for a in tab.values()]

        def lines(**kw):
            dec, cs, st_ = decide(**kw)
            return JR.readme(dec, cs, set(kw.get("failing", ())), att, TOP, st_)
        common = ("The setting was measured at stock clocks, at 65,536 tokens and at the top level the run was held "
                  "to, 113,664, with responses of up to 512 tokens; it rests on the decode rate alone, and Phase G "
                  "found MTP, counting the prompt's time, took longer per generated token than no speculation at "
                  "65,536 and 113,664 tokens.")
        x = lines()
        self.assertIn("the setting moves from the old file at depth 1 to the new file at depth 2", x[0])
        self.assertIn("Depths 2 and 3 both passed; the choice between them, Phase A's form on point estimates, was "
                      "not tested.", x)
        self.assertIn(common, x)
        self.assertIn("P crashes per attempt: 0 of 96 for the new file at depth 2, 0 of 96 without speculation.", x)
        x = lines(q1={(N3, TOP): NOT_SHOWN_E})
        self.assertNotIn("Depths 2 and 3 both passed; the choice between them, Phase A's form on point estimates, "
                         "was not tested.", x)
        x = lines(q1={(N2, TOP): NOT_SHOWN_E, (N3, TOP): NOT_SHOWN_E})
        self.assertIn("the old file at depth 1 stays: the new file was not shown more than 2 % faster at both levels "
                      "at depth 2 or 3.", x[0])
        x = lines(failing={O1}, pc={(N2, MID): NOT_ELIG, (N3, MID): NOT_ELIG})
        self.assertIn(f"these requests run without speculation: {O1} failed the crash rule and neither depth of the "
                      f"new file was eligible.", x[0])
        x = lines(pc={(x_, lv): NOT_ELIG for x_ in JP.SETTINGS for lv in (MID, TOP)})
        self.assertIn("these requests run without speculation: MTP was not shown more than 1 % faster on prompts of "
                      "this length on this host.", x[0])
        x = lines(q1={(N3, MID): NOT_SHOWN_E}, unjudged={("question 1", N2, TOP)})
        self.assertIn("the old file at depth 1 stays; the run gave no decision", x[0])
        self.assertIn("The setting was not measured at 113,664 tokens, the level not judged.", x)
        x = lines(kn=(LOG(1.02), LOG(1.015), LOG(1.025)))
        self.assertIn("The next step is a registered revision that reads the arms without streaming, over whole "
                      "responses, Phase G's estimand.", x)
        self.assertNotIn("The setting was not measured", " ".join(x))


class TheCrashRule(unittest.TestCase):
    """Phase G's crash rule, each MTP arm against the baseline."""

    def att(self, arm, tokens, crash=None):
        return {"arm": arm, "tokens": tokens, "crash": crash, "round": "sq1", "block": 0, "tag": "g_b1_65536",
                "attempt": 1, "answered": crash is None, "instance": 1}

    def test_each_mtp_arm_against_the_baseline(self):
        cr = {"kernel_log_read": True, "xid_codes": [109], "n4_checkpoint": True}       # class D
        for arm in JR.MTP:
            with self.subTest(arm=arm):
                atts = [self.att(BASE, 1000)] * 10 + [self.att(arm, 1000)] * 5 + [self.att(arm, 1000, cr)] * 5
                v = JR.crash_rule(atts)
                self.assertEqual((v[arm]["own"], v[arm]["base"]), (5, 0))
                self.assertTrue(v[arm]["failing"])
                for other in JR.MTP:
                    if other != arm:
                        self.assertFalse(v[other]["failing"])
        p_ = {"kernel_log_read": True, "xid_codes": [109], "n4_checkpoint": False}       # class P: not the arm's
        v = JR.crash_rule([self.att(BASE, 1000)] * 5 + [self.att(N3, 1000, p_)] * 9)
        self.assertEqual((v[N3]["own"], v[N3]["failing"]), (0, False))
        self.assertEqual(JR.p_crashes([self.att(N3, 1000, p_)] * 2 + [self.att(N3, 1)], N3), (2, 3))
        # a kernel log not read: O in an MTP arm, left out in the baseline
        un = {"kernel_log_read": False}
        v = JR.crash_rule([self.att(BASE, 1000, un)] * 3 + [self.att(O1, 1000, un)] * 3)
        self.assertEqual((v[O1]["own"], v[O1]["base"]), (3, 0))


class TheScoring(unittest.TestCase):
    """Item 12: the predictions, scored at the run's top level as registered."""

    def score(self, tab, failing=frozenset(), gated=False, material=(), fallback=False, top=TOP):
        d, comps, kn, dec = read(tab, failing, gated, top=top)
        return dict(JR.predictions(d, comps, set(failing), gated, kn, dec, list(material), fallback))

    def test_the_ranges_are_the_registrations(self):
        r = JR.registered_ranges()
        self.assertEqual(r[(O1, BASE, 0)], (1.30, 1.32))
        self.assertEqual(r[(N3, BASE, 1)], (1.23, 1.41))
        self.assertEqual(r[(O1, N3, 1)], (0.92, 1.05))
        self.assertEqual(r["p5"], (0.99, 1.00))
        self.assertEqual(len(r), 15)
        sec = JR.phase_j_section((ROOT / "PREREGISTRATION.md").read_text())
        self.assertEqual(JR.registered_ranges(sec.replace("1.30 to 1.32", "1.30 to 1.33")
                                              .replace("## Phase J:", "## Phase J:", 1))[(O1, BASE, 0)], (1.30, 1.33))
        self.assertEqual(JR.registered_ranges("## Phase J: x\n\nnothing\n"), {})

    def test_every_prediction_hit_and_missed(self):
        hit = mk_tab(effects={O1: LOG(1.31), N1: LOG(1.30), N2: LOG(1.40), N3: LOG(1.36), NOSTREAM: LOG(1.40)})
        s = self.score(hit)
        self.assertEqual([v.split(" ")[0] for v in s.values()], ["hit"] * 5, s)
        miss = mk_tab(effects={O1: LOG(1.38), N1: LOG(1.10), N2: LOG(1.40), N3: LOG(1.30),
                               NOSTREAM: LOG(1.40 / 1.0)})
        s = self.score(miss)
        got = {k.split(".")[0]: v.split(" ")[0] for k, v in s.items()}
        self.assertEqual(got, {"1": "hit", "2": "hit", "3": "miss", "4": "miss", "5": "miss"}, s)
        s = self.score(mk_tab(effects={O1: LOG(1.0)}))
        self.assertTrue(next(v for k, v in s.items() if k.startswith("2.")).startswith("miss"))

    def test_without_verdicts_prediction_1_alone_is_scored(self):
        s = self.score(mk_tab(), gated=True)
        vals = list(s.values())
        self.assertTrue(vals[0].startswith("hit"), vals[0])
        self.assertEqual(vals[1:], ["not scored: no verdicts in this run"] * 4)
        s = self.score(mk_tab(), gated=True, material=["a model file is not the registered one"])
        self.assertEqual(list(s.values())[0], "not scored: the run's prompts, build or files are not the registered ones")
        s = self.score(mk_tab(effects={NOSTREAM: LOG(1.40 / 1.03)}))
        vals = list(s.values())
        self.assertTrue(vals[0].startswith("miss"), vals[0])
        self.assertEqual(vals[1:], ["not scored: the known negative does not hold, so no other verdict"] * 4)

    def pred(self, s: dict, n: str) -> str:
        return next(v for k, v in s.items() if k.startswith(f"{n}."))

    def test_each_prediction_reads_every_level_and_pair(self):
        # 2: the old file at depth 1 not eligible at the top level alone
        s = self.score(mk_tab(effects={O1: lambda b, p, lv: LOG(1.31 if lv == MID else 1.005)}))
        self.assertTrue(self.pred(s, "2").startswith("miss"), s)
        # 3: the last pair alone out of range, the new file at depth 1 over the old at 0.98
        s = self.score(mk_tab(effects={N1: LOG(1.31 * 0.98)}))
        self.assertTrue(self.pred(s, "3").startswith("miss"), s)
        self.assertIn(f"{N1} over {O1} at 113,664 0.98", self.pred(s, "3"))
        # 5: 0.99 at 65,536 and 0.98 at the top level
        s = self.score(mk_tab(effects={N1: lambda b, p, lv: LOG(1.31 * (0.99 if lv == MID else 0.98))}))
        self.assertTrue(self.pred(s, "5").startswith("miss (0.99, 0.98)"), s)
        # 1: an arm of the known negative failing the crash rule
        for arm in (N2, NOSTREAM):
            s = self.score(mk_tab(), failing={arm})
            self.assertEqual(self.pred(s, "1"), "not scored: an arm failing the crash rule", arm)

    def test_an_arm_failing_or_a_comparison_not_judged_is_not_scored(self):
        s = self.score(mk_tab(), failing={N3})
        self.assertEqual(next(v for k, v in s.items() if k.startswith("3.")), "not scored: an arm failing the crash rule")
        self.assertTrue(next(v for k, v in s.items() if k.startswith("5.")).startswith("hit"))
        s = self.score(mk_tab(), failing={O1})
        self.assertEqual(next(v for k, v in s.items() if k.startswith("4.")), "not scored: an arm failing the crash rule")

    def test_at_the_fallback_3_and_5_are_scored_at_65536_alone(self):
        tab = mk_tab(top=FB_TOP, effects={O1: lambda b, p, lv: LOG(1.31 if lv == MID else 2.0)})
        s = self.score(tab, fallback=True, top=FB_TOP)
        k3 = next(k for k in s if k.startswith("3."))
        self.assertTrue(k3.endswith("(at 65,536 alone)"))
        self.assertNotIn("105,472", s[k3])
        self.assertTrue(s[k3].startswith("hit"), s[k3])
        s = self.score(tab, fallback=False, top=FB_TOP)
        self.assertTrue(next(v for k, v in s.items() if k.startswith("3.")).startswith("miss"))


class TheRegistration(unittest.TestCase):
    """Item 6: analysis/j_report.py's `registered()` reads Phase J's section as bench/run_d.sh does."""

    REG = without_j_addenda((ROOT / "PREREGISTRATION.md").read_text())

    def with_add(self, *lines):
        return add_to_phase_j(self.REG, addendum(*lines))

    def test_the_committed_section(self):
        r = JR.registered(self.REG)
        self.assertEqual(r["problems"], [])
        self.assertEqual(r["manifest"], REAL_J_MAN)
        self.assertEqual(r["record"], TH.REAL_RECORD_SHA)
        self.assertEqual(r["hang"], (180, 300))
        self.assertEqual({k: v[0] for k, v in r["files"].items()},
                         {"old": f"models/UD-IQ4_XS/{TM.OLD_NAME}", "second": f"models/UD-IQ4_XS/{TM.OLD2_NAME}",
                          "new": f"models/UD-IQ4_XS-mtp1207/{TM.OLD_NAME}"})
        self.assertEqual((r["ctx"], r["limits"], r["fallback"]), (None, None, False))
        reg = D.registered_target()
        self.assertEqual(r["files"]["old"][1:], (reg[TM.OLD_NAME][1], reg[TM.OLD_NAME][0]))
        self.assertEqual(r["files"]["second"][1:], (reg[TM.OLD2_NAME][1], reg[TM.OLD2_NAME][0]))

    def test_the_addendum_read_and_refused_as_the_driver_does(self):
        s114, s106 = REAL_J_MAN[CTX], REAL_J_MAN[FB_CTX]
        r = JR.registered(self.with_add(f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`"))
        self.assertEqual((r["problems"], r["ctx"], r["limits"], r["manifest_sha"]),
                         ([], CTX, {MID: 180, TOP: 300}, s114))
        r = JR.registered(self.with_add(f"`J_CTX={FB_CTX}`", f"`J_MANIFEST_SHA256={s106}`", "`J_FALLBACK=106496`",
                                        f"`J_REQUEST_LIMITS=65536:240,{FB_TOP}:360`"))
        self.assertEqual((r["problems"], r["ctx"], r["limits"], r["fallback"]),
                         ([], FB_CTX, {MID: 240, FB_TOP: 360}, True))
        self.assertEqual(JR.hang_limits(r, FB_CTX), {MID: 240, FB_TOP: 360})
        self.assertEqual(JR.hang_limits(JR.registered(), FB_CTX), {MID: 180, FB_TOP: 300})
        bad = [((f"`J_CTX={CTX}`",), "together, or neither"),
               ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s106}`"), "is not the sha256 Phase J's section gives"),
               ((f"`J_CTX={FB_CTX}`", f"`J_MANIFEST_SHA256={s106}`"), "`J_CTX=106496` without `J_FALLBACK=106496`"),
               ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`", "`J_FALLBACK=106496`"), "the forms disagree"),
               (("`J_FALLBACK=98304`",), "the fallback is 106496"),
               ((f"`J_CTX={CTX}`", f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`"), "give J_CTX 2 times"),
               ((f"J_CTX={CTX}", f"`J_MANIFEST_SHA256={s114}`"), "names J_CTX 1 times, 0 of them alone"),
               ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`", f"`J_REQUEST_LIMITS=65536:0,{TOP}:9`"),
                "in whole seconds of at least 1"),
               (("`J_REQUEST_LIMITS=65536:200,113664:400`",), "without `J_CTX`"),
               ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`", "The limit is now 200 seconds."),
                "gives a limit in seconds"),
               ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`", "Held to `-c 106496`."), "gives a limit in seconds")]
        for lines, why in bad:
            with self.subTest(lines=lines):
                r = JR.registered(self.with_add(*lines))
                self.assertTrue(any(why in x for x in r["problems"]), r["problems"])
        r = JR.registered(self.with_add("A request is a hang: 200 s at 65,536 and 400 s at 113,664."))
        self.assertIn("Phase J's section gives the hang's limits 2 times, not once", r["problems"])
        sec = JR.phase_j_section(self.REG)
        for what, old, new in (("the hang's limits", "300 s at 113,664.", "300 s at 113,664 or so."),
                               ("the builds' record's sha256", TH.REAL_RECORD_SHA, "none")):
            with self.subTest(what=what):
                self.assertEqual(sec.count(old), 1, old)
                r = JR.registered(self.REG.replace(sec, sec.replace(old, new)))
                self.assertIn(f"Phase J's section gives {what} 0 times, not once", r["problems"])

    def test_the_report_and_the_driver_refuse_the_same_addenda(self):
        s114 = None
        for lines in ((), ("`J_CTX=114688`",), ("The limit is 200 seconds.",), ("`J_FALLBACK=106496`",),
                      ("`J_REQUEST_LIMITS=65536:200,113664:400`",)):
            with self.subTest(lines=lines):
                k = JDKit(add=None)
                s114 = k.jsha[CTX]
                full = (f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={s114}`") if lines in ((), ("The limit is 200 seconds.",),
                                                                                    ("`J_REQUEST_LIMITS=65536:200,113664:400`",)) else ()
                k.add(*full, *lines)
                p = TG.TheDriverZeroesTheOffsets.drive(self, k, D_RUN=None, D_PILOT="load-j1")[0]
                r = JR.registered((k.repo / "PREREGISTRATION.md").read_text())
                self.assertEqual(p.returncode != 0, bool(r["problems"]), (p.stderr, r["problems"]))

    limit = 240


class TheReport(unittest.TestCase):
    """Items 11 and 12: a run the runner wrote against the fake server, read end to end."""

    @classmethod
    def setUpClass(cls):
        k = cls.k = JKit()
        cls.p = k.run(BENCH_ARMS=",".join(J_ARMS), BENCH_ORDER="williams", BENCH_REPEATS="6",
                      BENCH_SCHEDULE_SEED="20261223", BENCH_REQUEST_LIMITS=f"65536:180,{TOP}:300",
                      BENCH_PIN_CPUS=None, timeout=900)
        cls.run_dir = k.t / "results" / "j1_20261223_000000"
        cls.run_dir.mkdir(parents=True)
        shutil.move(str(k.out), str(cls.run_dir / "sq1"))
        TG.write_prompts(k.repo, FB_CTX)
        cls.reg = kit_reg(k, ctx=CTX, manifest_sha=k.jsha, limits={MID: 180, TOP: 300})
        cls.argv = {a: json.loads((cls.run_dir / "sq1" / f"{a}__rep0.json").read_text())["servers"][0]["argv"]
                    for a in J_ARMS}
        cls.cpus = {s.get("cpus_allowed") for a in J_ARMS
                    for s in json.loads((cls.run_dir / "sq1" / f"{a}__rep0.json").read_text())["servers"]}

    def copy(self) -> Path:
        d = TG.scratch() / "results" / self.run_dir.name
        shutil.copytree(self.run_dir, d)
        return d

    def patched(self):
        import contextlib
        from unittest import mock
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(JR, "j_argv", lambda man, arm, ctx: self.argv[arm]))
        s.enter_context(mock.patch.object(JR, "g_depth_argv", lambda man, arm, ctx: self.argv[arm]))
        s.enter_context(mock.patch.object(JR, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(JR, "read_builds", lambda r: (self.k.builds, None)))
        s.enter_context(mock.patch.object(JR, "manifest_path", lambda ctx: self.k.repo / "bench" /
                                          f"g_prompts_manifest_{ctx}.json"))
        s.enter_context(mock.patch.object(JR, "prompt_dir", lambda ctx: self.k.repo / "bench" / "g_build" /
                                          f"prompts_{ctx}"))
        return s

    def edit(self, d: Path, arm: str, b: int, fn, rnd: str = "sq1") -> None:
        f = JR.G.record_path(d, rnd, arm, b)
        r = json.loads(f.read_text())
        fn(r)
        f.write_text(json.dumps(r))

    def load(self, d: Path) -> dict:
        with self.patched():
            return JR.load(d, self.reg)

    def test_every_request_counts_and_the_manifest_is_the_runs(self):
        self.assertEqual(self.p.returncode, 0, self.p.stdout[-2000:] + self.p.stderr[-2000:])
        data = self.load(self.run_dir)
        self.assertEqual(len(data["attempts"]), 576)
        self.assertEqual([a["why"] for a in data["attempts"] if not a["ok"]], [])
        # what the kit cannot be: its port, its client's and server's vCPUs
        kit_only = [x for x in data["problems"] if not re.search(r"manifest (port|client_cpus|pin_cpus|threads) is", x)]
        self.assertEqual(kit_only, [])
        self.assertEqual(data["material"], [])

    def test_a_server_or_request_that_breaks_a_rule_does_not_count(self):
        cases = [
            (O1, lambda r: r["servers"][0]["server_identity"].update(model_path=str(self.k.new1)),
             "its server log names the model", True),
            (N3, lambda r: r["servers"][0]["server_identity"].update(mtp_draft_model=str(self.k.old1)),
             "its log creates the MTP draft context against", True),
            (BASE, lambda r: r["servers"][0]["server_identity"].update(mtp_draft_model=str(self.k.new1)),
             "a baseline whose log creates an MTP draft context", False),
            (BASE, lambda r: r["servers"][0]["server_identity"].update(mtp_draft_model=str(self.k.old1)),
             "a baseline whose log creates an MTP draft context", True),
            (N2, lambda r: r["servers"][0]["server_identity"].update(commit="0000000"), "its server log names commit",
             False),
            (N1, lambda r: r["servers"][0]["server_log_facts"].update(n_ctx_slot=106496), "n_ctx_slot 106496", False),
            (N2, lambda r: r["rows"][5].update(batch_starts_ok=False), "its batch starts", False),
            (N2, lambda r: r["rows"][5].update(degrade_lines=1), "a `Drafts may degrade` line inside it", False),
            (N3, lambda r: r["rows"][7]["stream"].update(problems=["no `data: [DONE]`"]),
             "its stream breaks the registration's rules", False),
            (NOSTREAM, lambda r: r["rows"][7].update(streamed=True), "a request of the non-streamed arm that was "
                                                                     "streamed", False),
            (BASE, lambda r: r["rows"][2]["timings"].update(prompt_n=5), "prompt_n 5", False),
            (N1, lambda r: r["rows"][4].update(predicted_n=7), "its predicted_n is not its stream's final one", False)]
        for arm, fn, why, material in cases:
            with self.subTest(why=why):
                d = self.copy()
                self.edit(d, arm, 3, fn)
                data = self.load(d)
                bad = [a for a in data["attempts"] if not a["ok"]]
                self.assertTrue(bad and all(why in a["why"] and a["arm"] == arm and a["block"] == 3 for a in bad),
                                [a["why"] for a in bad][:3])
                self.assertEqual(any(why.split(" against")[0] in x or "names the model" in x or "draft context" in x
                                     for x in data["material"]), material, data["material"])

    def test_the_manifest_and_the_files(self):
        for fn, why in ((lambda m: m.update(stream=False), "sq1 manifest stream is False"),
                        (lambda m: m["request_body"]["not_streamed"].update(timings_per_token=True),
                         "sq1 manifest request_body"),
                        (lambda m: m.update(schedule_seed=1), "sq1 manifest schedule_seed is 1"),
                        (lambda m: m["arm_target"].update({O1: m["alt_target"]}), "sq1 manifest arm_target"),
                        (lambda m: m["target_files"][0].update(sha256="0" * 64), "the old file's splits hash to"),
                        (lambda m: m["alt_target_files"][0].update(sha256="0" * 64), "the new file's splits hash to"),
                        (lambda m: m.update(prompt_manifest_sha256="0" * 64), "prompt_manifest_sha256"),
                        (lambda m: m.update(ctx=FB_CTX), "the square ran at -c 106496")):
            with self.subTest(why=why):
                d = self.copy()
                p_ = d / "sq1" / "manifest.json"
                m = json.loads(p_.read_text())
                fn(m)
                p_.write_text(json.dumps(m))
                try:
                    data = self.load(d)
                except SystemExit as e:
                    self.fail(str(e))
                self.assertTrue(any(why in x for x in data["problems"]), data["problems"])

    def test_retries_by_request_in_phase_gs_order(self):
        d = self.copy()
        self.edit(d, N3, 4, lambda r: r.update(rows=[x for x in r["rows"] if x["tag"] not in
                                                     ("g_c4_65536", "g_b1_113664", "g_b3_65536")]))
        self.edit(d, BASE, 0, lambda r: r["rows"][9].update(degrade_lines=2))
        with self.patched():
            got = JR.retries(d, 1)
        tags0 = j_tags()
        self.assertEqual(got, [(BASE, 0, [tags0[9]]), (N3, 4, [t for t in tags0 if t in
                                                               ("g_c4_65536", "g_b1_113664", "g_b3_65536")])])
        (d / f"retry_{N3}_rep4").mkdir()
        with self.patched():
            self.assertEqual(JR.retries(d, 1), [(BASE, 0, [tags0[9]])])

    def test_the_reading_with_every_gate_open_gives_verdicts(self):
        d = self.copy()
        # each request's rate set by its arm's planning effect, a little noise by request; a streamed
        # request's steps scaled to it
        r = __import__("random").Random(11)
        for arm in J_ARMS:
            for b in range(6):
                def scale(rec, arm=arm):
                    for row in rec["rows"]:
                        ms = row["predicted_n"] * 1000.0 / (20.0 * math.exp(EFFECT[arm] + r.gauss(0, 0.002)))
                        f = ms / row["predicted_ms"]
                        row["predicted_ms"] = row["timings"]["predicted_ms"] = ms
                        if "stream" in row:
                            for s_ in row["stream"]["steps"]:
                                s_[1] *= f
                            row["stream"]["steps"][-1][1] = ms
                            row["stream"]["closing"]["timings"]["predicted_ms"] = ms
                self.edit(d, arm, b, scale)
        k = self.k
        builds = k.builds
        new = self.reg["files"]["new"]
        lib = TH.HB.expected_lib_hashes(builds["pr33778"])
        (d / "env.txt").write_text(
            "date: 2026-12-23T10:00:00+08:00\nrun: j1  seed: 20261223  arms: x\n"
            "pilot: 0  client cpus: 8-10  sampler cpu: 11\n"
            f"positive control: pass results/pilot/jload_x pilot commit {'ab' * 20} run commit {'ab' * 20}\n"
            f"#33778 clone: {k.clone}  HEAD {k.head}  tree {k.tree}  status: clean\n"
            f"builds' record: {TH.RECORD_REL} sha256 {k.rec_sha}; 30 files of 2 builds, 0 differences\n"
            f"new model file: {new[0]} sha256 {new[1]} ({new[2]} bytes)\n"
            "model check: checked: 4 files, 3 distinct, 30.0 s\n"
            f"J_CTX: {CTX}  request limits: 65536:180,{TOP}:300  prompts' manifest sha256: {k.jsha}\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(TG.ZGATE)}\n"
            f"git: {'ab' * 20} 0 modified tracked files\n")
        (d / "RUN_COMPLETE").write_text("x\n")
        (d / "gpu_state_after.txt").write_text(TG.ZEROED_STATE)
        del lib
        man = d / "sq1" / "manifest.json"
        m = json.loads(man.read_text())
        m.update(port=18131, client_cpus=[8, 9, 10], pin_cpus="0-7", threads=8, crash_gate=TG.ZGATE,
                 offsets_zeroed="2130,9751")
        man.write_text(json.dumps(m))
        with self.patched():
            data = JR.load(d, self.reg)
            self.assertEqual(JR.gates(d, data), [])
            buf = io_StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                rc = JR.reading(d, data)
        text = buf.getvalue()
        self.assertEqual(rc, 0, text[:3000])
        self.assertNotIn("No verdicts", text)
        self.assertIn("| known negative | spec-mtpe-n2-pr33778-mtp1207 against spec-mtpe-n2-pr33778-mtp1207-nostream "
                      "| 16 cells |", text)
        self.assertIn("| holds |", text)
        self.assertIn("Setting for requests of 65,536 tokens or more: the new file at depth 2.", text)
        self.assertIn("- 4. the rule gives the new file at depth 2: hit", text)
        # the fake server's responses are 40 tokens long: every window of k - 16 ends below 32 tokens
        self.assertIn("- windows ending at k - 16 (the known negative is the main reading's): positive "
                      f"{O1} at 65536: not reached;", text)
        self.assertNotIn("known negative spec-mtpe-n2-pr33778-mtp1207 at None: not reached", text)
        self.assertIn("### k(p, L) and the arm that set it", text)
        self.assertIn("The setting was measured at stock clocks", text)
        # a modified tracked file, or the run's verdicts' gates in env.txt, closes them
        env = (d / "env.txt").read_text()
        (d / "env.txt").write_text(env.replace(" 0 modified tracked files", " 3 modified tracked files"))
        with self.patched():
            data = JR.load(d, self.reg)
            self.assertIn("env.txt does not record the run's commit with 0 modified tracked files", JR.gates(d, data))
            buf = io_StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                self.assertEqual(JR.reading(d, data), 1)
        text = buf.getvalue()
        self.assertIn("- windows ending at k - 16: no verdicts in this run", text)
        self.assertNotIn("no verdict reversed", text)
        self.assertNotIn("The setting was measured at stock clocks", text)
        self.assertIn("Setting for requests of 65,536 tokens or more: no decision (no verdicts in this run); the old "
                      "file at depth 1 stays.", text)


def io_StringIO():
    import io
    return io.StringIO()


class TheAddendumEndToEnd(unittest.TestCase):
    """Item 0 of the review: the pilot's dated addendum after the script's text, read by
    tests.test_j2_predictions' checks, analysis/j_report.py and bench/run_d.sh alike."""

    limit = 240
    RUN = "j1"
    drive = TG.TheDriverZeroesTheOffsets.drive
    REG = without_j_addenda((ROOT / "PREREGISTRATION.md").read_text())

    def j2_checks(self, text: str) -> tuple[list[str], int]:
        """tests.test_j2_predictions.TheSection run on `text` as PREREGISTRATION.md: (failed tests, run)."""
        import io
        from unittest import mock
        import tests.test_j2_predictions as TJ2
        res = unittest.TestResult()
        with mock.patch.object(TJ2, "prereg", lambda: text):
            unittest.TestLoader().loadTestsFromTestCase(TJ2.TheSection).run(res)
        del io
        return sorted(t.id().rsplit(".", 1)[1] for t, _ in res.failures + res.errors), res.testsRun

    def test_a_valid_addendum_is_read_and_invalid_ones_are_refused(self):
        sha = REAL_J_MAN[CTX]
        ok = add_to_phase_j(self.REG, addendum(f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={sha}`"))
        failed, n = self.j2_checks(ok)
        self.assertEqual(failed, [])
        self.assertGreater(n, 10)
        self.assertEqual((JR.registered(ok)["problems"], JR.registered(ok)["ctx"]), ([], CTX))
        # the fallback's line alone before the second pilot, the fallback's run, and new limits with the
        # prompt time that needed them
        sha106 = REAL_J_MAN[FB_CTX]
        for lines, ctx, limits in ((("`J_FALLBACK=106496`",), None, None),
                                   ((f"`J_CTX={FB_CTX}`", f"`J_MANIFEST_SHA256={sha106}`", "`J_FALLBACK=106496`"),
                                    FB_CTX, {MID: 180, FB_TOP: 300}),
                                   ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={sha}`",
                                     f"`J_REQUEST_LIMITS=65536:180,{TOP}:390`",
                                     "The longest prompt time at 113,664 was 131 s, above a third of 300 s."),
                                    CTX, {MID: 180, TOP: 390})):
            with self.subTest(lines=lines):
                text = add_to_phase_j(self.REG, addendum(*lines))
                failed, _ = self.j2_checks(text)
                self.assertEqual(failed, [])
                r = JR.registered(text)
                self.assertEqual((r["problems"], r["ctx"], r["limits"]), ([], ctx, limits))
        for lines, why in (((f"`J_CTX={CTX}`", f"`J_CTX={FB_CTX}`", f"`J_MANIFEST_SHA256={sha}`"),
                            "the addenda to Phase J give J_CTX 2 times, not once"),
                           ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={'1' * 64}`"),
                            "is not the sha256 Phase J's section gives the manifest at -c 114688"),
                           ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={sha}`", "The limit at 65,536 is 240 seconds."),
                            "gives a limit in seconds")):
            with self.subTest(lines=lines):
                bad = add_to_phase_j(self.REG, addendum(*lines))
                failed, _ = self.j2_checks(bad)
                self.assertIn("test_the_addenda_are_read_as_the_driver_reads_them", failed)
                self.assertTrue(any(why in x for x in JR.registered(bad)["problems"]))
        # an addendum without a date, or text after it that is not an addendum, is not the script's
        for tail in ("\n### Addendum: the load pilot\n\nThe pilot passed.\n",
                     "\n### Addendum, 2026-12-14: the load pilot\n\nThe pilot passed.\n",
                     "\n### 2026-13-40: the load pilot\n\nThe pilot passed.\n", "\nThe pilot passed.\n"):
            with self.subTest(tail=tail):
                failed, _ = self.j2_checks(self.REG + tail)
                self.assertIn("test_the_section_is_the_scripts", failed)

    def test_the_driver_reads_the_same_addenda(self):
        k = JDKit(add=None)
        k.add(f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={k.jsha[CTX]}`")
        for env in ({}, {"D_RUN": None, "D_PILOT": "load-j1"}):
            with self.subTest(env=env):
                p, out = self.drive(k, **env)
                self.assertEqual(p.returncode, 0, p.stderr)
        for lines, why in (((f"`J_CTX={CTX}`", f"`J_CTX={FB_CTX}`", "`J_MANIFEST_SHA256=@`"),
                            "the addenda to Phase J give J_CTX 2 times, not once"),
                           ((f"`J_CTX={CTX}`", f"`J_MANIFEST_SHA256={'1' * 64}`"),
                            "is not the sha256 Phase J's section gives the manifest at -c 114688"),
                           ((f"`J_CTX={CTX}`", "`J_MANIFEST_SHA256=@`", "The limit at 65,536 is 240 seconds."),
                            "an addendum to Phase J gives a limit in seconds")):
            with self.subTest(lines=lines):
                k = JDKit(add=None)
                k.add(*[x.replace("@", k.jsha[CTX]) for x in lines])
                p, out = self.drive(k)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(why, p.stderr)
        # the fallback's line without a pilot that failed the margin
        k = JDKit(add=FB_CTX)
        (k.state / "jfallback_fail").write_text("")
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("`J_FALLBACK=106496` needs a pilot at 114,688 that failed the memory margin", p.stderr)

    def test_the_kits_take_off_a_committed_addendum(self):
        reg = (ROOT / "PREREGISTRATION.md").read_text()
        with_one = add_to_phase_j(without_j_addenda(reg), addendum(f"`J_CTX={CTX}`",
                                                                  f"`J_MANIFEST_SHA256={REAL_J_MAN[CTX]}`"))
        self.assertEqual(without_j_addenda(with_one), without_j_addenda(reg))
        self.assertNotIn("J_CTX=", without_j_addenda(with_one).split("**Not in this phase.**")[1])


if __name__ == "__main__":
    unittest.main()
