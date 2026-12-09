"""Phase I's harness (bench/I_HARNESS.md): bench/retest_runner.py under BENCH_STREAM=on,
bench/d_argv_check.py --i1, analysis/d_report.py's -nostream names, bench/run_d.sh with
D_RUN=i1 and D_PILOT=load-i1, bench/i_control.py and analysis/i_report.py.

No GPU and no llama-server: tests/fake_g_server.py stands in for the #33778 build's server
and streams as that server does (tests/fake_stream.py), behind tests.test_phase_h's kits.
Every fake server a test started is stopped when the test ends.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import tests.test_phase_g as TG
import tests.test_phase_h as TH

ROOT = Path(__file__).resolve().parents[1]
PY = TG.PY
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "tests"))
import d_report as D  # noqa: E402
import fake_stream as F  # noqa: E402

I_ARMS = ["baseline-pr33778", "spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778", "spec-mtpe-n2-pr33778-nostream"]
STREAMED = I_ARMS[:3]
NOSTREAM = I_ARMS[3]
N2 = I_ARMS[2]


def tearDownModule():
    TG.tearDownModule()


class IKit(TH.HKit):
    """tests.test_phase_h.HKit with Phase I's settings: the requests streamed, 2,048 tokens."""

    def __init__(self, conf: dict | None = None, pr_conf: dict | None = None):
        super().__init__(conf, pr_conf)
        shutil.copy(ROOT / "bench" / "i_stream.py", self.repo / "bench" / "i_stream.py")

    def env(self, **env) -> dict:
        return super().env(**{"BENCH_STREAM": "on", "BENCH_NOSTREAM_SUFFIX": "-nostream", "BENCH_MAX_TOKENS": "2048",
                              "BENCH_ARMS": "baseline-pr33778", "BENCH_STREAM_EXIT_WAIT_S": "2", **env})

    def rule(self, tag: str, do: str, times: int = 1, **kw) -> dict:
        return {"match": self.user(tag), "times": times, "do": do, **kw}

    def row(self, arm: str, tag: str, rep: int = 0) -> dict:
        return next(x for x in self.record(arm, rep)["rows"] if x["tag"] == tag)


_IKIT_MOD = None


def i_module():
    global _IKIT_MOD
    if _IKIT_MOD is None:
        _IKIT_MOD = IKit().load()
    return _IKIT_MOD


# ---------------------------------------------------------------- the runner --
class TheNames(unittest.TestCase):
    """Item 2: -nostream outermost, the two depth-2 arms on one argv, Phase I's alone."""

    def test_the_four_arms_resolve_and_the_depth_2_arms_share_their_argv(self):
        k = IKit()
        m = k.load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131")
        self.assertEqual(m.arm_problems(I_ARMS), [])
        for arm in I_ARMS:
            p = m.parse_arm(arm)
            self.assertEqual(p["alt_bin"], True, arm)
            self.assertEqual(p["streamed"], arm != NOSTREAM, arm)
            self.assertEqual(m.arm_is_streamed(arm), arm != NOSTREAM, arm)
            want = D.argv_of({"server_bin": {"stock": str(k.server), "pr33778": str(k.alt)},
                              "target": str(k.target)}, arm)
            self.assertEqual(m.arm_server_cmd(arm), want, arm)
        self.assertEqual(m.arm_server_cmd(NOSTREAM), m.arm_server_cmd(N2))
        self.assertEqual(m.parse_arm(NOSTREAM)["base"], "spec-mtpe-n2")
        self.assertIsNone(m.parse_arm("spec-mtpe-n2-nostream-pr33778"))
        self.assertIsNone(m.parse_arm("nope-pr33778-nostream"))

    def test_streaming_is_phase_is_alone_and_holds_its_settings(self):
        k = IKit()
        for env, why in (({"BENCH_PROMPTS": "mtbench40", "BENCH_REQUEST_LIMITS": None, "BENCH_PROMPT_FILE_SHA": None,
                           "BENCH_ALT_SERVER_BIN": None, "BENCH_BIN_SUFFIX": None, "BENCH_BUILD_RECORD_SHA": None},
                          "BENCH_STREAM=on is Phase I's (BENCH_PROMPTS=h100), not mtbench40's"),
                         ({"BENCH_STREAM": None}, "BENCH_NOSTREAM_SUFFIX names the arms whose requests are not "
                                                  "streamed: it needs BENCH_STREAM=on"),
                         ({"BENCH_NOSTREAM_SUFFIX": "-c4"}, "ends like the concurrency suffix"),
                         ({"BENCH_NOSTREAM_SUFFIX": "-x/y"}, "not a name an arm may have"),
                         ({"BENCH_NOSTREAM_SUFFIX": "-pr33778"}, "one ends with the other"),
                         ({"BENCH_NOSTREAM_SUFFIX": "-ns", "BENCH_ARMS": "spec-mtpe-n2-pr33778-ns"},
                          "so BENCH_NOSTREAM_SUFFIX=-nostream, not '-ns'"),
                         ({"BENCH_MAX_TOKENS": "512"}, "max_tokens 2048, not BENCH_MAX_TOKENS=512"),
                         ({"BENCH_LOGPROBS": "on"}, "BENCH_STREAM=on sends no logprobs"),
                         ({"BENCH_CACHE_PROMPT": "default"}, "BENCH_CACHE_PROMPT=off, not default"),
                         ({"BENCH_IGNORE_EOS": "on"}, "no hard cap"),
                         ({"BENCH_ARMS": "baseline"}, "baseline would run on the stock build"),
                         ({"BENCH_ARMS": f"{N2},spec-mtpe-n1,{NOSTREAM}"}, "spec-mtpe-n1 would run on the stock "
                                                                          "build")):
            p = k.run(**env)
            self.assertNotEqual(p.returncode, 0, env)
            self.assertIn(why, p.stderr, env)
        self.assertEqual(k.servers_started(), 0)

    def test_without_streaming_the_names_are_phase_hs(self):
        m = TH.h_module()
        self.assertNotIn("streamed", m.parse_arm(N2))
        self.assertIsNone(m.parse_arm(NOSTREAM))
        self.assertFalse(m.arm_is_streamed(N2))
        self.assertFalse(m.STREAM)
        self.assertIsNone(m.I_STREAM)


class TheBodies(unittest.TestCase):
    """Item 3: what every request adds, and Phase H's body unchanged."""

    def test_each_arms_body(self):
        k = IKit()
        tag = k.tags(1)[0]
        p = k.run(BENCH_ARMS=",".join(I_ARMS), BENCH_ONLY_TAGS=tag)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        bodies = k.bodies()
        self.assertEqual(len(bodies), 8)            # a warm-up and the request, per arm
        by_pid: dict = {}
        for b in bodies:
            by_pid.setdefault(b.pop("pid"), []).append(b)
        argv = {pid: json.loads((k.state / f"argv_{pid}.json").read_text()) for pid in by_pid}
        seen = set()
        for pid, (warm, req) in by_pid.items():
            depth = argv[pid][argv[pid].index("--spec-draft-n-max") + 1] if "--spec-draft-n-max" in argv[pid] else "0"
            streamed = req["stream"]
            seen.add((depth, streamed))
            for b in (warm, req):
                self.assertEqual(b["max_tokens"], 2048)
                self.assertIs(b["timings_per_token"], True)
                self.assertEqual(b["cache_prompt"], False)
                self.assertNotIn("logprobs", b)
                self.assertNotIn("chat_template_kwargs", b)
                self.assertEqual(b["stream"], streamed, pid)
                if streamed:
                    self.assertEqual(b["stream_options"], {"include_usage": True})
                else:
                    self.assertNotIn("stream_options", b)
        self.assertEqual(seen, {("0", True), ("1", True), ("2", True), ("2", False)})
        # the two depth-2 bodies differ in stream and stream_options alone
        reqs = [r for pid, (w, r) in by_pid.items() if "2" == (argv[pid][argv[pid].index("--spec-draft-n-max") + 1]
                                                               if "--spec-draft-n-max" in argv[pid] else None)]
        a, b = sorted(reqs, key=lambda x: x["stream"])
        diff = {x for x in set(a) | set(b) if a.get(x) != b.get(x)}
        self.assertEqual(diff, {"stream", "stream_options"})
        for arm in STREAMED:
            self.assertTrue(k.row(arm, tag)["streamed"], arm)
        self.assertIs(k.row(NOSTREAM, tag)["streamed"], False)
        self.assertNotIn("stream", k.row(NOSTREAM, tag))

    def test_phase_hs_body_is_byte_for_byte_its_own(self):
        k = TH.HKit()
        tag = k.tags(1)[0]
        p = k.run(BENCH_ARMS="spec-mtpe-n2-pr33778", BENCH_ONLY_TAGS=tag)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        warm, req = k.bodies()
        for b in (warm, req):
            b.pop("pid")
            self.assertEqual(list(b), ["model", "messages", "max_tokens", "temperature", "seed", "stream",
                                       "cache_prompt"])
            self.assertEqual((b["max_tokens"], b["stream"], b["cache_prompt"]), (512, False, False))
        row = k.record("spec-mtpe-n2-pr33778")["rows"][0]
        for key in ("streamed", "stream", "stream_ok"):
            self.assertNotIn(key, row)
        man = json.loads((k.out / "manifest.json").read_text())
        for key in ("stream", "nostream_suffix", "arm_streamed", "request_body", "client_cpus"):
            self.assertNotIn(key, man)


class TheStream(unittest.TestCase):
    """Items 4 to 6: the streamed request against the fake streaming server."""

    def test_a_clean_stream_of_each_arm_is_recorded(self):
        k = IKit(conf={"max_tokens": 1100})
        tags = k.tags(2)
        p = k.run(BENCH_ARMS=",".join(I_ARMS), BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue((k.out / "RUN_COMPLETE.json").exists())
        man = json.loads((k.out / "manifest.json").read_text())
        self.assertEqual(man["arm_streamed"], {a: a != NOSTREAM for a in I_ARMS})
        self.assertEqual(man["nostream_suffix"], "-nostream")
        self.assertEqual(man["client_cpus"], sorted(os.sched_getaffinity(0)))
        self.assertEqual(man["request_body"]["streamed"]["stream_options"], {"include_usage": True})
        for arm in STREAMED:
            depth = D.depth(arm) if D.is_mtp(arm) else 0
            for t in tags:
                r = k.row(arm, t)
                self.assertTrue(r["stream_ok"], (arm, t, r["stream"]["problems"]))
                s = r["stream"]
                self.assertEqual(s["problems"], [])
                self.assertEqual(r["predicted_n"], 1100)
                self.assertEqual(r["timings"], s["closing"]["timings"])
                self.assertEqual(s["closing"]["usage"]["completion_tokens"], 1100)
                self.assertEqual(s["closing"]["finish_reason"], "length")
                self.assertEqual([x[0] for x in s["steps"]][-1], 1100)
                self.assertEqual(len(s["steps"]), len(F.step_sizes(1100, depth)), arm)
                self.assertEqual([w["reached"] for w in s["windows"]], [True, True, False])
                self.assertTrue(all(w["placed"] for w in s["windows"][:2]))
                self.assertAlmostEqual(r["request_tok_s"], 1000 * 1100 / r["predicted_ms"])
                # receive times rise, in ms since the request was sent
                ts = [x[4] for x in s["steps"]]
                self.assertEqual(ts, sorted(ts))
                self.assertLess(ts[-1], r["wall_ms"] + 1)
                self.assertTrue(r["reasoning_content"].startswith("r1 r2 "))
        # each steps list on one line
        text = (k.out / f"{N2}__rep0.json").read_text()
        self.assertRegex(text, r'"steps": \[\[1,0\.001,0,0,[0-9.]+\],\[')
        self.assertEqual(json.loads(text), k.record(N2))

    def test_pings_before_the_response_are_skipped(self):
        k = IKit(conf={"max_tokens": 100})
        tags = k.tags(2)
        k.set_conf(rules=[k.rule(tags[1], "stream_pings", n=3, every_s=0.3)])
        p = k.run(BENCH_ONLY_TAGS=",".join(tags), BENCH_REQUEST_LIMITS="all:5")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.row("baseline-pr33778", tags[1])
        self.assertEqual((r["stream_ok"], r["stream"]["pings"]), (True, 3))
        self.assertFalse((k.out / "HANG.json").exists())

    def test_a_stream_that_pings_past_its_limit_is_a_hang(self):
        for arm in (N2, "baseline-pr33778"):
            k = IKit(conf={"max_tokens": 100})
            tags = k.tags(3)
            k.set_conf(rules=[k.rule(tags[1], "stream_pinghang", at=20, every_s=0.25)])
            p = k.run(BENCH_ARMS=arm, BENCH_ONLY_TAGS=",".join(tags), BENCH_REQUEST_LIMITS="all:2")
            self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
            h = json.loads((k.out / "HANG.json").read_text())
            self.assertEqual((h["arm"], h["tag"], h["limit_s"]), (arm, tags[1], 2))
            self.assertGreaterEqual(h["since_request_s"], 2)
            self.assertLess(h["since_request_s"], 3.5)
            self.assertEqual(k.alive_fakes(), [])

    def test_a_stream_broken_while_its_server_lives_does_not_count(self):
        for do in ("stream_error", "stream_close"):
            k = IKit(conf={"max_tokens": 60})
            tags = k.tags(3)
            k.set_conf(rules=[k.rule(tags[1], do, times=2, at=30)])
            p = k.run(BENCH_ARMS=f"{N2},baseline-pr33778", BENCH_ONLY_TAGS=",".join(tags), BENCH_REPEATS="2")
            self.assertEqual(p.returncode, 1, (do, p.stdout + p.stderr))
            broken = []
            for arm in (N2, "baseline-pr33778"):
                for rep in (0, 1):
                    rec = k.record(arm, rep)
                    self.assertEqual(rec["crashed"], [], (do, arm, rep))
                    self.assertEqual([x["tag"] for x in rec["rows"]], tags, (do, arm, rep))
                    self.assertEqual({x["server_instance"] for x in rec["rows"]}, {1}, (do, arm, rep))
                    for x in rec["rows"]:
                        if not x["stream_ok"]:
                            broken.append((arm, rep, x["tag"]))
                            self.assertFalse(x["stream"]["answered"])
                            self.assertIn("an error event" if do == "stream_error" else "closed",
                                          x["stream"]["error"])
            # the rule's two times: the first two arm-runs that reached the middle request
            self.assertEqual(len(broken), 2, (do, broken))
            self.assertTrue(all(t == tags[1] for _, _, t in broken))
            failed = json.loads((k.out / "RUN_FAILED.json").read_text())
            self.assertEqual(sum("its stream does not count" in x for x in failed["problems"]), 2, do)

    def test_a_stream_cut_by_a_dying_server_is_a_crash(self):
        k = IKit(conf={"max_tokens": 60})
        tags = k.tags(3)
        k.set_conf(rules=[k.rule(tags[1], "stream_die", at=40)])
        p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.record(N2)
        (c,) = r["crashed"]
        self.assertEqual((c["tag"], c["phase"], c["attempt"], c["server_instance"]), (tags[1], "request", 1, 1))
        self.assertIn("StreamBroken", c["error"])
        self.assertEqual(c["class"], "O")             # no Xid line: as Phase H classes it
        row = k.row(N2, tags[1])
        self.assertEqual((row["server_instance"], row["attempt"], row["stream_ok"]), (2, 2, True))
        # a crash in prefill on a streamed arm is classed as in Phase H
        k = IKit(conf={"max_tokens": 60})
        k.set_conf(rules=[k.rule(tags[0], "crash")])
        p = k.run(BENCH_ARMS="baseline-pr33778", BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        (c,) = k.record("baseline-pr33778")["crashed"]
        self.assertEqual((c["tag"], c["class"]), (tags[0], "P"))

    def test_a_stream_read_to_its_end_that_breaks_the_rules_does_not_count(self):
        for do, kw, why in (("stream_untimed", {"at": 20}, "chunk 20 carries no timings"),
                            ("stream_fall", {"at": 31}, "predicted_n falls from chunk 30 to chunk 31")):
            k = IKit(conf={"max_tokens": 60, "stream": {"think": 50}})
            tags = k.tags(3)
            k.set_conf(rules=[k.rule(tags[1], do, **kw)])
            p = k.run(BENCH_ONLY_TAGS=",".join(tags))
            self.assertEqual(p.returncode, 1, (do, p.stdout + p.stderr))
            r = k.row("baseline-pr33778", tags[1])
            self.assertFalse(r["stream_ok"], do)
            self.assertTrue(r["stream"]["answered"], do)
            self.assertTrue(any(why in x for x in r["stream"]["problems"]), (do, r["stream"]["problems"]))
            self.assertTrue(k.row("baseline-pr33778", tags[2])["stream_ok"])
            failed = json.loads((k.out / "RUN_FAILED.json").read_text())
            self.assertTrue(any(f"prompt {tags[1]}: its stream does not count (its rules)" in x
                                for x in failed["problems"]), do)

    def test_the_rows_pair_with_the_logs_requests_after_one_that_does_not_count(self):
        k = IKit(conf={"max_tokens": 60})
        tags = k.tags(4)
        k.set_conf(rules=[k.rule(tags[1], "stream_error", at=10)])
        p = k.run(BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        for t in tags:
            r = k.row("baseline-pr33778", t)
            system = next(x["system"] for x in k.prompts if x["tag"] == t)
            want = len(f"{system}\n{k.user(t)}".split())
            self.assertEqual(r["log_n_tokens"], want, t)

    def test_a_timeout_is_held_to_the_whole_request_not_to_one_read(self):
        """Pings every 0.25 s keep every read short; the limit is the request's."""
        k = IKit(conf={"max_tokens": 100})
        tags = k.tags(2)
        k.set_conf(rules=[k.rule(tags[0], "stream_pings", n=12, every_s=0.25)])
        p = k.run(BENCH_ONLY_TAGS=",".join(tags), BENCH_REQUEST_LIMITS="all:2")
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        self.assertEqual(json.loads((k.out / "HANG.json").read_text())["tag"], tags[0])


class ThePilotRow(unittest.TestCase):
    """Item 7: a load pilot keeps counts and outcomes of each stream, no time."""

    def test_every_key_a_row_keeps_and_no_time(self):
        k = IKit(conf={"max_tokens": 600})
        p = k.run(BENCH_ARMS=",".join(I_ARMS), BENCH_LOAD_PILOT="on", BENCH_REQUEST_LIMITS=None)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        m = i_module()
        allowed = set(m.G_PILOT_ROW) | {"drafted_any"} | set(m.I_PILOT_ROW)
        for arm in I_ARMS:
            text = (k.out / f"{arm}__rep0.json").read_text()
            rec = json.loads(text)
            self.assertEqual(len(rec["rows"]), 2, arm)
            for r in rec["rows"]:
                self.assertLessEqual(set(r), allowed, arm)
                self.assertEqual(r["streamed"], arm != NOSTREAM)
                self.assertRegex(r["text_sha256"], r"^[0-9a-f]{64}$")
                if arm == NOSTREAM:
                    self.assertIsNone(r["windows"])
                    continue
                self.assertTrue(r["stream_ok"], (arm, r))
                self.assertEqual(r["stream_problems"], [])
                self.assertEqual([(w["w"], w["reached"], w["placed"], w["whole"]) for w in r["windows"]],
                                 [(1, True, True, False), (2, False, False, False), (3, False, False, False)])
                for w in r["windows"]:
                    self.assertEqual(set(w), set(m.I_PILOT_WINDOW))
            for key in ("predicted_ms", "steps", "pings", "rate", "tokens_a_step", "wall_ms", "t_start",
                        "request_tok_s", "predicted_per_second"):
                self.assertNotIn(f'"{key}"', text, (arm, key))
            # no step's time the fake server sent appears anywhere
            ev = F.build(600, D.depth(arm) if D.is_mtp(arm) else 0)
            for c in F.chunks_of(ev):
                ms = (c.get("timings") or {}).get("predicted_ms")
                if ms and ms > 1:
                    self.assertNotIn(f"{ms}", text, (arm, ms))


class TheArgvCheck(unittest.TestCase):
    """Item 14: bench/d_argv_check.py --i1."""

    def check(self, k, *args, **env) -> subprocess.CompletedProcess:
        return subprocess.run([PY, str(k.repo / "bench" / "d_argv_check.py"), *args], cwd=k.repo,
                              env=k.env(**{"BENCH_PIN_CPUS": "0-7", "BENCH_THREADS": "8", "BENCH_PORT": "18131",
                                           **env}),
                              capture_output=True, text=True, timeout=120)

    def test_the_four_arms_pass_and_a_binary_not_their_builds_differs(self):
        k = IKit()
        p = self.check(k, "--i1", ",".join(I_ARMS))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("4 arms, 0 differences", p.stdout)
        # the binaries swapped: every arm differs, the -nostream arm among them
        p = self.check(k, "--i1", ",".join(I_ARMS), LLAMA_SERVER_BIN=str(k.alt), BENCH_ALT_SERVER_BIN=str(k.server))
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("4 arms, 4 differences", p.stdout)
        self.assertIn(f"{NOSTREAM}: the runner would start", p.stdout)
        # --h1 reads the -nostream arm as a stock arm: the check needs --i1
        p = self.check(k, "--h1", NOSTREAM)
        self.assertEqual(p.returncode, 1, p.stdout)
        # and --i1 is Phase I's alone
        p = self.check(TH.HKit(), "--i1", "baseline-pr33778")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("--i1 checks Phase I's environment, BENCH_STREAM=on", p.stdout)


class TheReportReadsTheNames(unittest.TestCase):
    """Item 17: analysis/d_report.py's -nostream, outermost."""

    def test_every_i1_arm_parses_and_gets_phase_as_argv_with_its_own_binary(self):
        self.assertEqual(D.RUNS["i1"]["arms"], I_ARMS)
        self.assertEqual((D.RUNS["i1"]["seed"], D.RUNS["i1"]["repeats"]), (20261217, 4))
        self.assertEqual(D.READ_ELSEWHERE["i1"], "analysis/i_report.py")
        man = {"server_bin": {"stock": "/stock/llama-server", "pr33778": "/pr/llama-server"}, "target": "/m.gguf"}
        for arm in I_ARMS:
            self.assertEqual(D.build_of(arm), "pr33778", arm)
            self.assertEqual(D.argv_of(man, arm)[3], "/pr/llama-server", arm)
            self.assertEqual(D.env_of(arm), {}, arm)
        self.assertEqual(D.split_stream(NOSTREAM), (N2, False))
        self.assertEqual(D.split_stream(N2), (N2, True))
        self.assertEqual(D.parse(NOSTREAM), ("spec-mtpe-n2", False, 1))
        self.assertEqual(D.flags_of(NOSTREAM), D.flags_of(N2))
        self.assertEqual(D.argv_of(man, NOSTREAM), D.argv_of(man, N2))
        self.assertEqual((D.is_mtp(NOSTREAM), D.depth(NOSTREAM), D.stem(NOSTREAM)), (True, 2, "spec-mtpe-n2"))
        self.assertTrue(D.is_baseline("baseline-pr33778"))
        self.assertFalse(D.is_baseline(NOSTREAM))
        # the suffix inside a name is not the suffix
        self.assertEqual(D.split_build("spec-mtpe-n2-nostream-pr33778"), ("spec-mtpe-n2-nostream", "pr33778"))

    def test_every_earlier_run_reads_as_before(self):
        for run, R in D.RUNS.items():
            if run == "i1":
                continue
            for arm in R["arms"]:
                self.assertEqual(D.split_stream(arm), (arm, True), (run, arm))
                self.assertEqual(D.split_build(arm)[0], arm[:-len("-pr33778")] if arm.endswith("-pr33778")
                                 else arm, (run, arm))

    def test_d_report_leaves_i1_to_its_own_report(self):
        t = TG.scratch()
        (t / "sq1").mkdir()
        (t / "sq1" / "manifest.json").write_text(json.dumps({"schedule_seed": 20261217}))
        res, problems = D.load(t)
        self.assertIsNone(res)
        self.assertIn("which analysis/i_report.py reads", problems[0])


# ---------------------------------------------------------------- the driver --
I_CASES = '''  bench/i_control.py) echo "i_control $*" >> "@STATE@/icontrol.log"
    [ -e "@STATE@/icontrol_fail" ] && { echo "the pilot stopped"; exit 1; }; echo "control passes"; exit 0 ;;
  analysis/i_report.py) echo "i_report $*" >> "@STATE@/ireport.log"; cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
'''
I_PY_STUB = TH.H_PY_STUB.replace("  analysis/d_report.py)", I_CASES + "  analysis/d_report.py)", 1)
assert I_PY_STUB != TH.H_PY_STUB


def phase_i_section(text: str) -> str:
    m = re.search(r"^## Phase I:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase I:` section"
    return m.group(0)


def add_to_phase_i(reg: str, text: str) -> str:
    """The registration with `text` at the end of Phase I's section."""
    m = re.search(r"^## Phase I:.*?(?=^## |\Z)", reg, re.M | re.S)
    head, tail = reg[:m.end()], reg[m.end():]
    return head.rstrip("\n") + "\n" + text + ("\n" + tail if tail else "\n")


def add_to_phase_i_text(reg: str, text: str) -> str:
    """`text` in Phase I's text proper, before its first `### ` addendum."""
    m = re.search(r"^## Phase I:.*?(?=^## |\Z)", reg, re.M | re.S)
    a = re.search(r"^### ", reg[m.start():m.end()], re.M)
    at = m.start() + a.start() if a else m.end()
    return reg[:at].rstrip("\n") + "\n" + text + "\n" + reg[at:]


class IDKit(TH.HDKit):
    """tests.test_phase_h.HDKit with Phase I's: the record's sha256 replaced in Phase I's section
    too, the reader beside the runner, the stubs of its control and report, and its pilot."""

    def __init__(self):
        super().__init__()
        repo = self.repo
        shutil.copy(ROOT / "bench" / "i_stream.py", repo / "bench" / "i_stream.py")
        reg = (repo / "PREREGISTRATION.md").read_text()
        sec = phase_i_section(reg)
        assert sec.count(TH.REAL_RECORD_SHA) == 1
        (repo / "PREREGISTRATION.md").write_text(reg.replace(sec, sec.replace(TH.REAL_RECORD_SHA, self.rec_sha)))
        (self.bin / "python3").write_text(I_PY_STUB.replace("@STATE@", str(self.state)))
        (repo / "results" / "pilot" / "iload_20000101_000000").mkdir(parents=True)
        self.commit("phase i")


class TheDriverZeroesTheOffsetsForI1(TG.TheDriverZeroesTheOffsets):
    """Item 10: tests.test_phase_g's cases of the zeroing that name no run's own settings, for i1
    and load-i1 (each of theirs for g1 is replaced below by i1's)."""

    RUN, PILOT, PILOT_DIR = "i1", "load-i1", "i1"

    def kit(self) -> IDKit:
        return IDKit()

    test_g1_is_zeroed_its_gate_is_the_zeroed_check_and_the_offsets_are_restored = None
    test_a_retry_line_that_is_not_arm_block_tags_of_this_run_stops_the_run = None
    test_a_pilots_hang_reaches_stopped_txt_and_the_console_without_its_times = None
    test_no_other_run_assigns_the_offsets = None

    def test_i1_is_zeroed_its_runner_streams_and_the_offsets_are_restored(self):
        k = IDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        t1, t2 = [json.loads(x)["tag"] for x in (k.repo / "bench" / "prompts" / "h_prompts.jsonl")
                  .read_text().splitlines()[:2]]
        p, out = self.drive(k, retries={"1": f"{NOSTREAM} 2 {t1},{t2}\n", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("i1_"))
        self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
        self.restored(k, p, out)
        gate = "bash bench/gpu_state.sh --expect-zeroed 2105,9501"
        for d in ("sq1", f"retry_{NOSTREAM}_rep2"):
            e = k.runner_env(d)
            self.assertEqual(e.get("BENCH_CRASH_GATE"), gate, d)
            self.assertRegex(e.get("BENCH_DRIVER_PID", ""), r"^[0-9]+$", d)
            for kv in ("BENCH_PROMPTS=h100", "BENCH_CTX=16384", "BENCH_RESUME=on", "BENCH_REQUEST_LIMITS=all:120",
                       f"BENCH_PROMPT_FILE_SHA={k.file_sha}", f"BENCH_BUILD_RECORD_SHA={k.rec_sha}",
                       f"BENCH_ALT_SERVER_BIN={k.alt_dir / 'llama-server'}", "BENCH_BIN_SUFFIX=-pr33778",
                       "BENCH_MAX_TOKENS=2048", "BENCH_STREAM=on", "BENCH_NOSTREAM_SUFFIX=-nostream",
                       "BENCH_LOGPROBS=off", "BENCH_CACHE_PROMPT=off", f"LLAMA_SERVER_BIN={k.stock / 'llama-server'}"):
                key, _, v = kv.partition("=")
                self.assertEqual(e.get(key), v, (d, key))
        sq = k.runner_env("sq1")
        self.assertEqual((sq["BENCH_ARMS"], sq["BENCH_REPEATS"], sq["BENCH_ORDER"], sq["BENCH_SCHEDULE_SEED"]),
                         (",".join(I_ARMS), "4", "williams", "20261217"))
        rt = k.runner_env(f"retry_{NOSTREAM}_rep2")
        self.assertEqual(tuple(rt.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_ONLY_TAGS",
                                                   "BENCH_BLOCK")),
                         (NOSTREAM, "1", "cyclic", f"{t1},{t2}", "2"))
        self.assertEqual((k.state / "ireport.log").read_text().split("\n")[:2],
                         [f"i_report analysis/i_report.py --retries 1 {out}",
                          f"i_report analysis/i_report.py --retries 2 {out}"])
        for other in ("hreport.log", "greport.log", "hcontrol.log", "gcontrol.log"):
            self.assertFalse((k.state / other).exists(), other)
        self.assertIn(f"--require {k.repo}/results/pilot/iload_20000101_000000",
                      (k.state / "icontrol.log").read_text())
        self.assertIn("check --offline", (k.state / "hprompts.log").read_text())
        envtxt = (out / "env.txt").read_text()
        self.assertIn(f"#33778 clone: {k.clone}  HEAD {k.head}  tree {k.tree}  status: clean", envtxt)
        self.assertIn("30 files of 2 builds, 0 differences", envtxt)
        self.assertIn(f"request limit: all:120  prompt file sha256: {k.file_sha}", envtxt)
        self.assertIn("positive control: control passes", envtxt)
        self.assertIn("run: i1  seed: 20261217", envtxt)
        self.assertIn("4 arms, 0 differences", (out / "argv_check.txt").read_text())

    def test_the_load_pilot_is_zeroed_and_its_record_has_no_clock_time(self):
        k = IDKit()
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-i1")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue(out.name.startswith("iload_"))
        self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
        self.restored(k, p, out)
        e = k.runner_env("i1")
        for kv in (f"BENCH_ARMS={','.join(I_ARMS)}", "BENCH_REPEATS=1", "BENCH_ORDER=cyclic", "BENCH_LOAD_PILOT=on",
                   "BENCH_PROMPTS=h100", "BENCH_RESUME=on", "BENCH_BIN_SUFFIX=-pr33778", "BENCH_MAX_TOKENS=2048",
                   "BENCH_STREAM=on", "BENCH_NOSTREAM_SUFFIX=-nostream",
                   "BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2120,9751"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        self.assertIn("BENCH_DRIVER_PID", e)
        self.assertFalse((out / "telemetry.csv").exists())
        self.assertFalse((k.state / "icontrol.log").exists())
        self.assertIn("4 arms, 0 differences", (out / "argv_check.txt").read_text())
        rec = (out / "offsets.txt").read_text()
        self.assertIn("read back '0 0'", rec)
        self.assertNotRegex(rec, r"\d\d:\d\d:\d\d")

    def test_a_retry_line_that_is_not_arm_block_tags_of_i1_stops_the_run(self):
        k0 = IDKit()
        t1 = json.loads((k0.repo / "bench" / "prompts" / "h_prompts.jsonl").read_text().splitlines()[0])["tag"]
        for line in (f"spec-mtpe-n2 2 {t1}", f"baseline 2 {t1}", f"{N2} x {t1}", f"{N2} 2 {t1};touch_x",
                     f"{N2} 2 g_b1_1024", f"{N2} 2"):
            k = IDKit()
            p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
            why = f"retries_1.txt holds a line that is not ARM BLOCK TAGS of this i1 run: '{line}"
            self.assertEqual(p.returncode, 2, (line, p.stderr))
            self.assertIn(why, (out / "STOPPED.txt").read_text(), line)
            self.assertNotIn("retry", k.runs_log(), line)
            self.restored(k, p, out)
        p, out = self.drive(k0, retries={"1": f"baseline-pr33778 3 {t1}\n", "2": f"{N2} 0 {t1}\n"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("retry_baseline-pr33778_rep3 complete", k0.runs_log())
        self.assertIn(f"retry2_{N2}_rep0 complete", k0.runs_log())


class TheDriverRunsI1(unittest.TestCase):
    """Items 9 to 13."""

    limit = 240
    RUN = "i1"
    drive = TG.TheDriverZeroesTheOffsets.drive

    def refused(self, k, p, out, text):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(text, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        self.assertEqual(k.runs_log(), "")

    def test_the_mode_names(self):
        k = IDKit()
        p, out = self.drive(k, D_PILOT="load-i1")
        self.refused(k, p, out, "D_PILOT=load-i1 is a pilot of its own; unset D_RUN")
        p, out = self.drive(k, D_RUN="i2")
        self.refused(k, p, out, "D_RUN=i2 is not d1, d2, d3, e1 or f1, nor g1, h1 or i1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-i2")
        self.refused(k, p, out, "D_PILOT=load-i2 is not 0, load, load-e1 or load-f1, nor load-g1, load-h1 or load-i1")
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn(f"  i1) SEED=20261217\n      ARMS={','.join(I_ARMS)}\n      REPEATS=4 ;;", src)
        self.assertIn(f"LOAD_I1={','.join(I_ARMS)}\n", src)
        sec = TH.HB.joined(phase_i_section((ROOT / "PREREGISTRATION.md").read_text()))
        self.assertIn("one 4 x 4 Williams square, four blocks, row order shuffled with seed 20261217", sec)
        for a in I_ARMS:
            self.assertIn(f"`{a}`", sec)

    def test_i1_needs_a_passing_control_of_this_clean_commit(self):
        k = IDKit()
        (k.state / "icontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the load pilot's control does not let Phase I run: the pilot stopped")
        k = IDKit()
        (k.repo / "results" / "pilot" / "iload_20000101_000000").rmdir()
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase I load pilot")
        k = IDKit()
        f = k.repo / "bench" / "g_sources.json"
        f.write_text(f.read_text() + " ")
        p, out = self.drive(k)
        self.refused(k, p, out, "tracked files are modified")
        # the pilot I_PILOT names, else the newest; never Phase H's
        k = IDKit()
        (k.repo / "results" / "pilot" / "iload_20000102_000000").mkdir()
        (k.repo / "results" / "pilot" / "hload_20000103_000000").mkdir()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("iload_20000102_000000", (k.state / "icontrol.log").read_text())
        k = IDKit()
        p, out = self.drive(k, I_PILOT=str(k.repo / "results" / "pilot" / "iload_20000101_000000"))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("iload_20000101_000000", (k.state / "icontrol.log").read_text())

    def test_the_prompts_and_the_builds_are_checked_before_anything(self):
        for setup, why in (
                (lambda k: (k.state / "hprompts_fail").write_text(""),
                 "python3 bench/h_prompts.py check --offline fails: line 7 differs"),
                (lambda k: (k.clone / "stray.cpp").write_text("x\n"),
                 "the #33778 clone has modified or untracked files: ?? stray.cpp"),
                (lambda k: (k.alt_dir / next(n for n in TH.NAMES if n.startswith("libllama.so"))).write_text("x\n"),
                 "a file of the two builds is not its record's: pr33778: "),
                (lambda k: (k.alt_dir / "llama-server").write_text('#!/bin/bash\necho "version: 1 (build 9, commit '
                                                                   'a274a3948)"\n'),
                 "the #33778 llama-server is not commit ")):
            k = IDKit()
            setup(k)
            for env in ({}, {"D_RUN": None, "D_PILOT": "load-i1"}):
                p, out = self.drive(k, **env)
                self.refused(k, p, out, why)

    def test_the_limit_is_read_from_phase_is_section_and_in_one_form(self):
        line = "`BENCH_REQUEST_LIMITS=all:150`"
        # a backticked line in Phase I's addendum is read, one in Phase H's is not
        k = IDKit()
        k.edit_reg(lambda r: add_to_phase_i(r, f"\n### Addendum to Phase I, after the load pilot\n\nThe limit:\n\n"
                                               f"{line}\n"))
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], "all:150")
        k = IDKit()
        k.edit_reg(lambda r: TH.add_to_phase_h(r, f"\n### Addendum to Phase H\n\n{line}\n"))
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], "all:120")
        # and one in Phase I's changes nothing for h1
        k = IDKit()
        k.edit_reg(lambda r: add_to_phase_i(r, f"\n### Addendum to Phase I\n\n{line}\n"))
        p, out = self.drive(k, D_RUN="h1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], "all:120")
        self.assertNotIn("BENCH_STREAM", k.runner_env("sq1"))
        self.assertEqual(k.runner_env("sq1")["BENCH_MAX_TOKENS"], "512")
        # an addendum giving the limit in prose alone, or the variable in another form, is refused
        for text, why in (("The limit becomes 150 s.", "an addendum to Phase I gives a request limit in seconds"),
                          ("A request unanswered within 150 s is a hang.", "an addendum to Phase I gives a request "
                                                                           "limit in seconds"),
                          ("BENCH_REQUEST_LIMITS = all:150", "Phase I's section names BENCH_REQUEST_LIMITS 1 times, "
                                                             "0 of them")):
            k = IDKit()
            k.edit_reg(lambda r: add_to_phase_i(r, f"\n### Addendum to Phase I\n\n{text}\n"))
            p, out = self.drive(k)
            self.refused(k, p, out, why)
        k = IDKit()
        k.edit_reg(lambda r: add_to_phase_i_text(r, "\nA request unanswered within 60 s while its server lives is a "
                                                    "hang.\n"))
        p, out = self.drive(k)
        self.refused(k, p, out, "Phase I's section gives the hang's sentence 2 times, not once")

    def test_the_prompt_file_and_the_record_are_read_once_from_phase_is_section(self):
        k = IDKit()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        e = k.runner_env("sq1")
        self.assertEqual(e["BENCH_BUILD_RECORD_SHA"], k.rec_sha)
        self.assertEqual(e["BENCH_PROMPT_FILE_SHA"], k.file_sha)
        pline = f"`bench/prompts/h_prompts.jsonl`, sha256 `{'1' * 64}`"
        rline = f"`{TH.RECORD_REL}` (sha256 {'1' * 64})"

        def in_i(r, old, new):
            sec = phase_i_section(r)
            return r.replace(sec, sec.replace(old, new))
        for fn, why in (
                (lambda r, kk: add_to_phase_i(r, f"\n### Addendum\n\n{pline}\n"),
                 "Phase I's section gives the prompt file's sha256 2 times, not once"),
                (lambda r, kk: in_i(r, f"`bench/prompts/h_prompts.jsonl`, sha256\n`{kk.file_sha}`", "the file"),
                 "Phase I's section gives the prompt file's sha256 0 times, not once"),
                (lambda r, kk: add_to_phase_i(r, f"\n### Addendum\n\n{rline}\n"),
                 "Phase I's section gives the builds' record's sha256 2 times, not once"),
                (lambda r, kk: in_i(r, kk.rec_sha, "0" * 64), "bench/h_builds.py: refused: ")):
            k2 = IDKit()
            reg = (k2.repo / "PREREGISTRATION.md").read_text()
            self.assertNotEqual(fn(reg, k2), reg, why)
            k2.edit_reg(lambda r: fn(r, k2))
            p, out = self.drive(k2)
            self.refused(k2, p, out, why)
        # Phase H's section's lines are not Phase I's
        k = IDKit()
        k.edit_reg(lambda r: TH.add_to_phase_h(r, f"\n### Addendum to Phase H\n\n{pline}\n\n{rline}\n"))
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_PROMPT_FILE_SHA"], k.file_sha)


class TheRecordForm(unittest.TestCase):
    def test_indent_2_everywhere_and_steps_on_one_line(self):
        rec = {"a": [1, {"steps": [[1, 0.5, 0, 0, 3.25], [3, 9.0, 2, 1, 4.0]], "x": {"steps": []}}], "b": "s"}
        g = TH.h_module()
        self.assertEqual(g.record_json(rec), json.dumps(rec, indent=2, ensure_ascii=False))
        m = i_module()
        text = m.record_json(rec)
        self.assertEqual(json.loads(text), rec)
        self.assertIn('"steps": [[1,0.5,0,0,3.25],[3,9.0,2,1,4.0]]', text)
        self.assertIn('"steps": []', text)


if __name__ == "__main__":
    unittest.main()
