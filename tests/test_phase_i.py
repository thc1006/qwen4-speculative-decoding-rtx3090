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
