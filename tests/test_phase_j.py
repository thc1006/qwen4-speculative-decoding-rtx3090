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
                         ({"BENCH_CACHE_PROMPT": "default"}, "BENCH_CACHE_PROMPT=off, not default"),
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
        self.assertEqual(D.READ_ELSEWHERE["j1"], "analysis/j_report.py")
        self.assertEqual(D.SEED_RUN[20261223], "j1")
        for arm in J_ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(D.loads_new_file(arm), arm != O1)
                self.assertEqual(D.build_of(arm), "pr33778")
                self.assertEqual(D.split_stream(arm)[1], arm != NOSTREAM)
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn(f"  j1) SEED=20261223\n      REPEATS=6\n      ARMS={','.join(J_ARMS)} ;;", src)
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


def addendum(*lines: str) -> str:
    return "\n### Addendum, 2026-12-14: the load pilot\n\nThe pilot passed.\n\n" + "\n".join(lines) + "\n"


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
        reg = (repo / "PREREGISTRATION.md").read_text()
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
        self.refused(k, p, out, "D_RUN=j2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1 or j1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-j2")
        self.refused(k, p, out, "D_PILOT=load-j2 is not 0, load, load-e1 or load-f1, nor load-g1, load-h1, load-i1, "
                                "load-m1 or load-j1")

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
        self.assertEqual((k.state / "jcontrol.log").read_text(),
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
        self.assertIn(f"--ctx {FB_CTX}", (k.state / "jcontrol.log").read_text())
        self.assertIn(f"--fallback {k.head_sha()}", (k.state / "jcontrol.log").read_text())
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
        P = JC.limit_problems
        self.assertEqual(P(self.v(59.9, 99.9), self.reg(), CTX), [])
        self.assertEqual(P(self.v(60.0, 100.0), self.reg(), CTX), [])
        self.assertIn("exceeds a third of its limit, and the addendum gives no `J_REQUEST_LIMITS`",
                      P(self.v(60.1, 50.0), self.reg(), CTX)[0])
        self.assertIn("at 113,664", P(self.v(10.0, 100.5), self.reg(), CTX)[0])
        self.assertEqual(P(self.v(70.0, 50.0), self.reg({MID: 240, TOP: 300}), CTX), [])
        self.assertEqual(P(self.v(10.0, 130.0), self.reg({MID: 180, TOP: 420}), CTX), [])
        self.assertIn("not whole minutes of at least three times", P(self.v(70.0, 50.0), self.reg({MID: 250, TOP: 300}),
                                                                     CTX)[0])
        self.assertIn("not whole minutes of at least three times", P(self.v(70.0, 50.0), self.reg({MID: 180, TOP: 300}),
                                                                     CTX)[0])
        self.assertIn("whose limit stays the hang's 300 s", P(self.v(70.0, 50.0), self.reg({MID: 240, TOP: 360}),
                                                               CTX)[0])
        self.assertIn("no level's longest prompt time", P(self.v(10.0, 10.0), self.reg({MID: 240, TOP: 300}), CTX)[0])
        # at the fallback, the top level's limit is the hang's 113,664 one
        self.assertEqual(P(self.v(10.0, 99.0, FB_TOP), self.reg(ctx=FB_CTX), FB_CTX), [])
        self.assertIn("at 105,472", P(self.v(10.0, 101.0, FB_TOP), self.reg(ctx=FB_CTX), FB_CTX)[0])


if __name__ == "__main__":
    unittest.main()
