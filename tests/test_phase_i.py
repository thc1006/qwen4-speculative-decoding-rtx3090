"""Phase I's harness (bench/I_HARNESS.md) as its revision of 2026-12-12 registers it:
bench/retest_runner.py under BENCH_STREAM=on and BENCH_MODEL_SUFFIX, bench/d_argv_check.py
--i1, analysis/d_report.py's -nostream and -mtp1207 names, bench/run_d.sh with D_RUN=i1 and
D_PILOT=load-i1, bench/i_control.py and analysis/i_report.py.

No GPU, no llama-server and no model file: tests/fake_g_server.py stands in for the #33778
build's server, streams as that server does (tests/fake_stream.py) and writes Phase M's
lines naming the file it loads, behind tests.test_phase_h's kits; the two model files are a
few bytes each (tests.test_phase_m's `write_models`). Every fake server a test started is
stopped when the test ends.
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
from unittest import mock

import tests.test_phase_g as TG
import tests.test_phase_h as TH
import tests.test_phase_m as TM

ROOT = Path(__file__).resolve().parents[1]
PY = TG.PY
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "tests"))
import d_report as D  # noqa: E402
import fake_stream as F  # noqa: E402

# the revision's six arms, as it names them
I_ARMS = ["baseline-pr33778-mtp1207", "spec-mtpe-n1-pr33778-mtp1207", "spec-mtpe-n2-pr33778-mtp1207",
          "spec-mtpe-n3-pr33778-mtp1207", "spec-mtpe-n4-pr33778-mtp1207", "spec-mtpe-n2-pr33778-mtp1207-nostream"]
BASE = I_ARMS[0]
N = {n: I_ARMS[n] for n in (1, 2, 3, 4)}
STREAMED = I_ARMS[:5]
NOSTREAM = I_ARMS[5]
N1, N2, N3, N4 = N[1], N[2], N[3], N[4]
# the arms registered before the revision, on the old file
OLD_ARMS = ["baseline-pr33778", "spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778", "spec-mtpe-n2-pr33778-nostream"]


def tearDownModule():
    TG.tearDownModule()


class IKit(TH.HKit):
    """tests.test_phase_h.HKit with Phase I's settings: the requests streamed, 2,048 tokens, every
    arm on the new file, and the fake server writing the lines that name the file it loads."""

    def __init__(self, conf: dict | None = None, pr_conf: dict | None = None):
        super().__init__({"m_lines": True, **(conf or {})}, pr_conf)
        shutil.copy(ROOT / "bench" / "i_stream.py", self.repo / "bench" / "i_stream.py")
        self.old1, self.old2, self.new1, self.new2 = TM.write_models(self.repo)

    def env(self, **env) -> dict:
        return super().env(**{"BENCH_STREAM": "on", "BENCH_NOSTREAM_SUFFIX": "-nostream", "BENCH_MAX_TOKENS": "2048",
                              "MODEL_TARGET": str(self.old1), "BENCH_ALT_MODEL": str(self.new1),
                              "BENCH_MODEL_SUFFIX": "-mtp1207", "BENCH_ARMS": BASE, "BENCH_STREAM_EXIT_WAIT_S": "2",
                              **env})

    def rule(self, tag: str, do: str, times: int = 1, **kw) -> dict:
        return {"match": self.user(tag), "times": times, "do": do, **kw}

    def row(self, arm: str, tag: str, rep: int = 0) -> dict:
        return next(x for x in self.record(arm, rep)["rows"] if x["tag"] == tag)


_IKIT_MOD = TG.Cached(lambda: IKit())


def i_module():
    return _IKIT_MOD.value()


# ---------------------------------------------------------------- the runner --
class TheNames(unittest.TestCase):
    """Items 2 and R2: -nostream outermost, -mtp1207 inside it, every arm on the new file, the two
    depth-2 arms on one argv, Phase I's alone."""

    def test_the_six_arms_resolve_each_on_the_new_file(self):
        k = IKit()
        m = k.load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131")
        self.assertEqual(m.arm_problems(I_ARMS), [])
        man = {"server_bin": {"stock": str(k.server), "pr33778": str(k.alt)}, "target": str(k.old1),
               "alt_target": str(k.new1)}
        for arm in I_ARMS:
            with self.subTest(arm=arm):
                p = m.parse_arm(arm)
                depth = D.depth(arm) if D.is_mtp(arm) else 0
                self.assertEqual((p["alt_bin"], p["alt_model"], p["streamed"], p["base"]),
                                 (True, True, arm != NOSTREAM, f"spec-mtpe-n{depth}" if depth else "baseline"))
                self.assertEqual(m.arm_is_streamed(arm), arm != NOSTREAM)
                self.assertEqual(m.arm_target(arm), str(k.new1))
                cmd = m.arm_server_cmd(arm)
                self.assertEqual(cmd, D.argv_of(man, arm))
                self.assertEqual(cmd[cmd.index("-m") + 1], str(k.new1))
                self.assertEqual(cmd[3], str(k.alt))
                self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1] if depth else None,
                                 str(depth) if depth else None)
        self.assertEqual(m.arm_server_cmd(NOSTREAM), m.arm_server_cmd(N2))
        # the suffixes in the other order, or around a base that is no arm, are no arm
        for bad in ("spec-mtpe-n2-pr33778-nostream-mtp1207", "nope-pr33778-mtp1207-nostream",
                    "spec-mtpe-n2-mtp1207-pr33778-nostream"):
            self.assertIsNone(m.parse_arm(bad), bad)

    def test_an_arm_on_the_old_file_is_refused_at_every_depth_and_its_new_twin_is_not(self):
        k = IKit()
        m = k.load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131")
        for i, old in enumerate(OLD_ARMS):
            with self.subTest(arm=old):
                self.assertFalse(m.parse_arm(old)["alt_model"])
                arms = I_ARMS[:i + 1] + [old] + I_ARMS[i + 1:]
                got = m.arm_problems(arms)
                self.assertEqual(got, [f"BENCH_STREAM=on with BENCH_MODEL_SUFFIX runs the new file alone: {old} would "
                                       f"load MODEL_TARGET"])
                self.assertEqual(m.arm_problems(I_ARMS[:i + 1] + I_ARMS[i + 1:]), [])

    def test_streaming_is_phase_is_alone_and_holds_its_settings(self):
        k = IKit()
        for env, why in (({"BENCH_PROMPTS": "mtbench40", "BENCH_REQUEST_LIMITS": None, "BENCH_PROMPT_FILE_SHA": None,
                           "BENCH_ALT_SERVER_BIN": None, "BENCH_BIN_SUFFIX": None, "BENCH_BUILD_RECORD_SHA": None},
                          "BENCH_STREAM=on is Phase I's (BENCH_PROMPTS=h100) and Phase J's (longctx), not mtbench40's"),
                         ({"BENCH_STREAM": None}, "BENCH_NOSTREAM_SUFFIX names the arms whose requests are not "
                                                  "streamed: it needs BENCH_STREAM=on"),
                         ({"BENCH_NOSTREAM_SUFFIX": "-c4"}, "ends like the concurrency suffix"),
                         ({"BENCH_NOSTREAM_SUFFIX": "-x/y"}, "not a name an arm may have"),
                         ({"BENCH_NOSTREAM_SUFFIX": "-pr33778"}, "one ends with the other"),
                         ({"BENCH_MODEL_SUFFIX": "-nostream"},
                          "BENCH_NOSTREAM_SUFFIX='-nostream' and BENCH_MODEL_SUFFIX='-nostream': one ends with the "
                          "other"),
                         ({"BENCH_NOSTREAM_SUFFIX": "-ns", "BENCH_ARMS": f"{N2}-ns"},
                          "so BENCH_NOSTREAM_SUFFIX=-nostream, not '-ns'"),
                         ({"BENCH_MAX_TOKENS": "512"}, "max_tokens 2048, not BENCH_MAX_TOKENS=512"),
                         ({"BENCH_LOGPROBS": "on"}, "BENCH_STREAM=on sends no logprobs"),
                         ({"BENCH_CACHE_PROMPT": "default"}, "BENCH_CACHE_PROMPT=off, not default"),
                         ({"BENCH_IGNORE_EOS": "on"}, "no hard cap"),
                         ({"BENCH_ARMS": "baseline-mtp1207"},
                          "BENCH_STREAM=on runs the #33778 build alone: baseline-mtp1207 would run on the stock build"),
                         ({"BENCH_ARMS": f"{N2},spec-mtpe-n1-mtp1207,{NOSTREAM}"},
                          "BENCH_STREAM=on runs the #33778 build alone: spec-mtpe-n1-mtp1207 would run on the stock "
                          "build"),
                         ({"BENCH_ARMS": f"{N2},spec-mtpe-n3-pr33778,{NOSTREAM}"},
                          "spec-mtpe-n3-pr33778 would load MODEL_TARGET")):
            with self.subTest(env=env):
                p = k.run(**env)
                self.assertNotEqual(p.returncode, 0, env)
                self.assertIn(why, p.stderr, env)
        self.assertEqual(k.servers_started(), 0)

    def test_without_streaming_the_names_are_phase_hs_and_phase_ms(self):
        m = TH.h_module()
        self.assertNotIn("streamed", m.parse_arm(OLD_ARMS[2]))
        for arm in (NOSTREAM, N2, OLD_ARMS[3]):
            self.assertIsNone(m.parse_arm(arm), arm)
        self.assertFalse(m.arm_is_streamed(OLD_ARMS[2]))
        self.assertFalse(m.STREAM)
        self.assertIsNone(m.I_STREAM)
        # Phase M's: -mtp1207 outermost, no stream
        m = TM.m_module()
        for arm in I_ARMS[:5]:
            p = m.parse_arm(arm)
            self.assertEqual((p["alt_model"], "streamed" in p), (True, False), arm)
        self.assertIsNone(m.parse_arm(NOSTREAM))
        self.assertFalse(m.STREAM)


class TheBodies(unittest.TestCase):
    """Item 3: what every request adds, and Phase H's body unchanged."""

    def test_each_arms_body(self):
        k = IKit()
        tag = k.tags(1)[0]
        p = k.run(BENCH_ARMS=",".join(I_ARMS), BENCH_ONLY_TAGS=tag)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        bodies = k.bodies()
        self.assertEqual(len(bodies), 12)           # a warm-up and the request, per arm
        by_pid: dict = {}
        for b in bodies:
            by_pid.setdefault(b.pop("pid"), []).append(b)
        argv = {pid: json.loads((k.state / f"argv_{pid}.json").read_text()) for pid in by_pid}
        seen = set()
        for pid, (warm, req) in by_pid.items():
            self.assertEqual(argv[pid][argv[pid].index("-m") + 1], str(k.new1), pid)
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
        self.assertEqual(seen, {("0", True), ("1", True), ("2", True), ("3", True), ("4", True), ("2", False)})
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

    def test_phase_ms_body_is_phase_hs(self):
        k = TM.MKit()
        tag = k.tags(1)[0]
        p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=tag)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        warm, req = k.bodies()
        for b in (warm, req):
            b.pop("pid")
            self.assertEqual(list(b), ["model", "messages", "max_tokens", "temperature", "seed", "stream",
                                       "cache_prompt"])
            self.assertEqual((b["max_tokens"], b["stream"], b["cache_prompt"]), (512, False, False))
        man = json.loads((k.out / "manifest.json").read_text())
        for key in ("stream", "nostream_suffix", "arm_streamed", "request_body", "client_cpus"):
            self.assertNotIn(key, man)
        self.assertEqual(man["arm_names"][N2], {"base": "spec-mtpe-n2", "hardcap": False, "concurrency": None,
                                                "alt_pin": False, "alt_bin": True, "alt_model": True})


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

    def test_a_streamed_server_on_another_file_is_not_counted(self):
        """R4: under streaming, an MTP server whose draft context is created against another file
        answers no request that counts, at each depth; the baseline's server, on the new file, does."""
        for arm in (N1, N4, NOSTREAM):
            with self.subTest(arm=arm):
                k = IKit(conf={"max_tokens": 60})
                k.set_conf(draft_model=str(k.old1))
                p = k.run(BENCH_ARMS=f"{BASE},{arm}", BENCH_ONLY_TAGS=",".join(k.tags(2)))
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                failed = json.loads((k.out / "RUN_FAILED.json").read_text())
                self.assertTrue(any(x.startswith(arm) and "creates the MTP draft context against" in x
                                    for x in failed["problems"]), failed["problems"])
                self.assertFalse(any(x.startswith(f"{BASE} ") for x in failed["problems"]), failed["problems"])
                self.assertEqual(k.alive_fakes(), [])

    def test_pings_before_the_response_are_skipped(self):
        k = IKit(conf={"max_tokens": 100})
        tags = k.tags(2)
        k.set_conf(rules=[k.rule(tags[1], "stream_pings", n=3, every_s=0.3)])
        p = k.run(BENCH_ONLY_TAGS=",".join(tags), BENCH_REQUEST_LIMITS="all:5")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.row(BASE, tags[1])
        self.assertEqual((r["stream_ok"], r["stream"]["pings"]), (True, 3))
        self.assertFalse((k.out / "HANG.json").exists())

    def test_a_stream_that_pings_past_its_limit_is_a_hang(self):
        for arm in (N2, BASE):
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
        for do in ("stream_error", "stream_close", "status_500"):
            k = IKit(conf={"max_tokens": 60})
            tags = k.tags(3)
            k.set_conf(rules=[k.rule(tags[1], do, times=2, at=30)])
            p = k.run(BENCH_ARMS=f"{N2},{BASE}", BENCH_ONLY_TAGS=",".join(tags), BENCH_REPEATS="2")
            self.assertEqual(p.returncode, 1, (do, p.stdout + p.stderr))
            broken = []
            for arm in (N2, BASE):
                for rep in (0, 1):
                    rec = k.record(arm, rep)
                    self.assertEqual(rec["crashed"], [], (do, arm, rep))
                    self.assertEqual([x["tag"] for x in rec["rows"]], tags, (do, arm, rep))
                    self.assertEqual({x["server_instance"] for x in rec["rows"]}, {1}, (do, arm, rep))
                    for x in rec["rows"]:
                        if not x["stream_ok"]:
                            broken.append((arm, rep, x["tag"]))
                            self.assertFalse(x["stream"]["answered"])
                            want = {"stream_error": "an error event", "stream_close": "closed",
                                    "status_500": "HTTP 500: "}[do]
                            self.assertIn(want, x["stream"]["error"], do)
            # the rule's two times: the first two arm-runs that reached the middle request
            self.assertEqual(len(broken), 2, (do, broken))
            self.assertTrue(all(t == tags[1] for _, _, t in broken))
            failed = json.loads((k.out / "RUN_FAILED.json").read_text())
            self.assertEqual(sum("its stream does not count" in x for x in failed["problems"]), 2, do)

    def test_a_server_dying_after_the_wait_is_the_broken_requests_crash(self):
        """A server alive 2 s after it cut a stream, which then sends the next request no status
        line and exits 3 s, or 5 s (more than twice the wait), after the cut: the crash is the cut
        request's, and the next request is sent again, unspent, on the next server."""
        for die in (3, 5):
            k = IKit(conf={"max_tokens": 60})
            tags = k.tags(4)
            k.set_conf(rules=[k.rule(tags[1], "stream_close_dying", at=30, die_after_s=die)])
            p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
            self.assertEqual(p.returncode, 1, (die, p.stdout + p.stderr))
            r = k.record(N2)
            self.assertEqual(len(r["crashed"]), 1, (die, r["crashed"]))
            c = r["crashed"][0]
            self.assertEqual((c.get("tag"), c.get("attempt"), c.get("server_instance"), c.get("found_by")),
                             (tags[1], 1, 1, tags[2]), die)
            self.assertEqual(c.get("log_n_tokens"), k.row(N2, tags[1])["log_n_tokens"], die)
            cut = k.row(N2, tags[1])
            # the record describes the cut request's sending; the request that found it is named apart
            self.assertEqual(c.get("error"), f"StreamBroken: {cut['stream']['error']}", die)
            self.assertIn("the connection closed", c.get("error") or "", die)
            self.assertEqual(c.get("since_ready_s"), cut["since_ready_s"], die)
            self.assertEqual(c.get("t_request_s"), cut["wall_ms"] / 1000.0, die)
            self.assertTrue((c.get("found_by_error") or "").startswith("StreamBroken: "), die)
            self.assertEqual((cut["server_instance"], cut["stream_ok"], cut["stream"]["answered"]), (1, False, False))
            self.assertEqual([x["tag"] for x in r["rows"]], tags, die)
            nxt = k.row(N2, tags[2])
            self.assertEqual((nxt["server_instance"], nxt["attempt"], nxt["stream_ok"]), (2, 1, True), die)
            self.assertTrue(k.row(N2, tags[3])["stream_ok"], die)
            self.assertEqual(r["left_for_retry"], [], die)
            self.assertEqual(k.alive_fakes(), [], die)
        # the known negative: a next request that got its status and then lost its server is its own crash
        k = IKit(conf={"max_tokens": 60})
        tags = k.tags(3)
        k.set_conf(rules=[k.rule(tags[1], "stream_close", at=30), k.rule(tags[2], "stream_die", at=30)])
        p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        (c,) = k.record(N2)["crashed"]
        self.assertEqual((c.get("tag"), c.get("attempt"), c.get("found_by")), (tags[2], 1, None))

    def test_two_broken_requests_in_a_row_on_a_live_server_are_two_rows(self):
        """A broken stream, then an HTTP 500 with its status line, the server alive throughout: two
        rows that do not count on one server, and no crash."""
        k = IKit(conf={"max_tokens": 60})
        tags = k.tags(3)
        k.set_conf(rules=[k.rule(tags[1], "stream_error", at=10), k.rule(tags[2], "status_500")])
        p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        r = k.record(N2)
        self.assertEqual(r["crashed"], [])
        self.assertEqual([(x["tag"], x["server_instance"], x["stream_ok"]) for x in r["rows"]],
                         [(tags[0], 1, True), (tags[1], 1, False), (tags[2], 1, False)])
        self.assertIn("HTTP 500: ", k.row(N2, tags[2])["stream"]["error"])

    def test_a_status_line_then_a_lost_server_after_a_broken_stream_is_its_own_crash(self):
        """A broken stream on a live server, then a request answered with an HTTP 500 before any
        line of its own in the log, its server exiting within the wait: the crash is the second
        request's, since it got a status line."""
        k = IKit(conf={"max_tokens": 60})
        tags = k.tags(3)
        k.set_conf(rules=[k.rule(tags[1], "stream_error", at=10), k.rule(tags[2], "status_500_bare", die_after_s=0.5)])
        p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        r = k.record(N2)
        (c,) = r["crashed"]
        self.assertEqual((c.get("tag"), c.get("attempt"), c.get("server_instance"), c.get("found_by")),
                         (tags[2], 1, 1, None))
        self.assertIn("HTTP 500: ", c.get("error") or "")
        self.assertFalse(k.row(N2, tags[1])["stream_ok"])
        self.assertEqual(k.row(N2, tags[2])["server_instance"], 2)

    def test_an_http_error_before_any_part_of_the_log_moves_nothing(self):
        """A request answered with an HTTP 500 before its `new prompt` line has no part of the log:
        a crash after it stays with the request that crashed, classed from its own part, and no
        row takes another request's part."""
        for begin in (True, False):
            for second, kw in (("die_silent", {}), ("crash", {"n4": True})):
                k = IKit(conf={"max_tokens": 60, "stream_begin": begin})
                tags = k.tags(4)
                k.set_conf(rules=[k.rule(tags[1], "status_500_bare"), k.rule(tags[2], second, **kw)])
                p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
                self.assertEqual(p.returncode, 1, (begin, second, p.stdout + p.stderr))
                r = k.record(N2)
                (c,) = r["crashed"]
                own = second == "crash"
                self.assertEqual((c.get("tag"), c.get("attempt"), c.get("server_instance"), c.get("found_by"),
                                  c.get("class"), c.get("n4_checkpoint"), c.get("log_n_tokens")),
                                 (tags[2], 1, 1, None, "D" if own else "O", own, WORDS[tags[2]] if own else None),
                                 (begin, second))
                self.assertEqual([(x["tag"], x["server_instance"], x["log_n_tokens"]) for x in r["rows"]],
                                 [(tags[0], 1, WORDS[tags[0]]), (tags[1], 1, None), (tags[2], 2, WORDS[tags[2]]),
                                  (tags[3], 2, WORDS[tags[3]])], (begin, second))

    def test_a_moved_crash_after_a_row_with_no_part_is_classed_from_its_own_part(self):
        """An HTTP 500 before any part of the log (the server alive), then a stream cut by a server
        going down with an Xid 109, then a refused request: the crash is the cut request's, classed
        from the cut request's own part, D, though the rows before it are not one part each."""
        for xid in ([109], None):
            k = IKit(conf={"max_tokens": 60})
            tags = k.tags(5)
            extra = {"xid": xid} if xid else {}
            k.set_conf(rules=[k.rule(tags[1], "status_500_bare"),
                              k.rule(tags[2], "stream_close_dying", at=30, die_after_s=3, **extra)])
            p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
            self.assertEqual(p.returncode, 1, (xid, p.stdout + p.stderr))
            r = k.record(N2)
            (c,) = r["crashed"]
            self.assertEqual((c.get("tag"), c.get("found_by"), c.get("log_n_tokens"), c.get("n4_checkpoint")),
                             (tags[2], tags[3], WORDS[tags[2]], True), xid)
            self.assertIsInstance(c.get("last_batch_start"), int, xid)
            self.assertEqual(c.get("class"), "D" if xid else "O", xid)
            self.assertEqual([(x["tag"], x["server_instance"], x["log_n_tokens"]) for x in r["rows"]],
                             [(tags[0], 1, WORDS[tags[0]]), (tags[1], 1, None), (tags[2], 1, WORDS[tags[2]]),
                              (tags[3], 2, WORDS[tags[3]]), (tags[4], 2, WORDS[tags[4]])], xid)
            self.assertTrue(all("log_parts_unanswered" not in s for s in r["servers"]), xid)

    def test_a_crash_with_no_status_after_an_answered_request_is_its_own(self):
        """A request answered and counted, then one that gets no status line and loses its server:
        the crash is the second's, and the first keeps its counted row alone."""
        k = IKit(conf={"max_tokens": 60})
        tags = k.tags(3)
        k.set_conf(rules=[k.rule(tags[1], "die_silent", die_after_s=0.5)])
        p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.record(N2)
        (c,) = r["crashed"]
        self.assertEqual((c.get("tag"), c.get("attempt"), c.get("server_instance"), c.get("found_by")),
                         (tags[1], 1, 1, None))
        self.assertTrue(k.row(N2, tags[0])["stream_ok"])
        self.assertEqual((k.row(N2, tags[1])["server_instance"], k.row(N2, tags[1])["attempt"]), (2, 2))

    def test_a_crash_with_its_own_part_of_the_log_after_a_broken_stream_is_its_own(self):
        """A stream broken on a live server, then a request that reaches prefill and crashes there:
        the crash is the second's, classed from its own part of the log, with or without the
        status line the server's begin result sends before prefill."""
        for begin in (True, False):
            k = IKit(conf={"max_tokens": 60, "stream_begin": begin})
            tags = k.tags(3)
            k.set_conf(rules=[k.rule(tags[1], "stream_error", at=10), k.rule(tags[2], "crash", n4=True)])
            p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
            self.assertEqual(p.returncode, 1, (begin, p.stdout + p.stderr))
            (c,) = k.record(N2)["crashed"]
            self.assertEqual((c.get("tag"), c.get("attempt"), c.get("found_by"), c.get("class")),
                             (tags[2], 1, None, "D"), begin)
            self.assertFalse(k.row(N2, tags[1])["stream_ok"], begin)
            self.assertEqual(k.row(N2, tags[2])["server_instance"], 2, begin)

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
        p = k.run(BENCH_ARMS=BASE, BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        (c,) = k.record(BASE)["crashed"]
        self.assertEqual((c["tag"], c["class"]), (tags[0], "P"))

    def test_a_stream_read_to_its_end_that_breaks_the_rules_does_not_count(self):
        for do, kw, why in (("stream_untimed", {"at": 20}, "chunk 20 carries no timings"),
                            ("stream_fall", {"at": 31}, "predicted_n falls from chunk 30 to chunk 31")):
            k = IKit(conf={"max_tokens": 60, "stream": {"think": 50}})
            tags = k.tags(3)
            k.set_conf(rules=[k.rule(tags[1], do, **kw)])
            p = k.run(BENCH_ONLY_TAGS=",".join(tags))
            self.assertEqual(p.returncode, 1, (do, p.stdout + p.stderr))
            r = k.row(BASE, tags[1])
            self.assertFalse(r["stream_ok"], do)
            self.assertTrue(r["stream"]["answered"], do)
            self.assertTrue(any(why in x for x in r["stream"]["problems"]), (do, r["stream"]["problems"]))
            self.assertTrue(k.row(BASE, tags[2])["stream_ok"])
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
            r = k.row(BASE, t)
            system = next(x["system"] for x in k.prompts if x["tag"] == t)
            want = len(f"{system}\n{k.user(t)}".split())
            self.assertEqual(r["log_n_tokens"], want, t)

    def test_raw_utf_8_and_every_event_in_one_http_chunk(self):
        k = IKit(conf={"max_tokens": 600, "stream": {"utf8": True}})
        tags = k.tags(2)
        k.set_conf(rules=[k.rule(tags[1], "stream_batch")])
        p = k.run(BENCH_ARMS=f"{N2},{BASE}", BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        for arm in (N2, BASE):
            for t in tags:
                r = k.row(arm, t)
                self.assertTrue(r["stream_ok"], (arm, t, r["stream"]["problems"]))
                self.assertIn("é思", r["reasoning_content"])
                self.assertIn("cé思600 ", r["content"])
                self.assertEqual(r["predicted_n"], 600)
        self.assertIn('"content": "cé思', (k.out / f"{N2}__rep0.json").read_text(encoding="utf-8"))

    def test_a_silent_stream_is_a_hang_at_its_limit(self):
        """Pings for 1.5 s, then nothing: the read that waits is held to what is left of 2 s."""
        k = IKit(conf={"max_tokens": 100})
        tags = k.tags(2)
        k.set_conf(rules=[k.rule(tags[0], "stream_stall", n=6, every_s=0.25)])
        p = k.run(BENCH_ONLY_TAGS=",".join(tags), BENCH_REQUEST_LIMITS="all:2")
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        h = json.loads((k.out / "HANG.json").read_text())
        self.assertEqual(h["tag"], tags[0])
        self.assertGreaterEqual(h["since_request_s"], 2)
        self.assertLess(h["since_request_s"], 2.9)
        self.assertEqual(k.alive_fakes(), [])

    def test_a_stream_that_keeps_sending_past_its_limit_is_a_hang(self):
        """Tokens every 30 ms, 4.5 s in all: answered only past the 2 s limit, so a hang at 2 s."""
        k = IKit(conf={"max_tokens": 150})
        tags = k.tags(2)
        k.set_conf(rules=[k.rule(tags[0], "stream_slow", delay_s=0.03)])
        p = k.run(BENCH_ONLY_TAGS=",".join(tags), BENCH_REQUEST_LIMITS="all:2")
        self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
        h = json.loads((k.out / "HANG.json").read_text())
        self.assertEqual(h["tag"], tags[0])
        self.assertLess(h["since_request_s"], 2.9)
        # the known negative: the same stream within a limit of 10 s is answered
        k = IKit(conf={"max_tokens": 150})
        k.set_conf(rules=[k.rule(tags[0], "stream_slow", delay_s=0.03)])
        p = k.run(BENCH_ONLY_TAGS=",".join(tags), BENCH_REQUEST_LIMITS="all:10")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(k.row(BASE, tags[0])["stream_ok"])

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

    def test_the_six_arms_pass_and_a_binary_or_a_file_not_theirs_differs(self):
        k = IKit()
        p = self.check(k, "--i1", ",".join(I_ARMS))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("6 arms, 0 differences", p.stdout)
        # the binaries swapped: every arm differs, from the report's argv and from Phase H's
        p = self.check(k, "--i1", ",".join(I_ARMS), LLAMA_SERVER_BIN=str(k.alt), BENCH_ALT_SERVER_BIN=str(k.server))
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("6 arms, 12 differences", p.stdout)
        for arm in I_ARMS:
            self.assertIn(f"{arm}: the runner would start", p.stdout)
        # an arm on the old file is the report's argv on the old file, and not Phase I's
        p = self.check(k, "--i1", "spec-mtpe-n3-pr33778")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("1 arms, 1 differences", p.stdout)
        self.assertIn("and Phase H's argv at its depth, -m the new file, is", p.stdout)
        # a name the runner does not resolve is a difference, not a crash
        p = self.check(k, "--i1", f"{BASE},spec-mtpe-n2-pr33778-nostream-mtp1207")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("spec-mtpe-n2-pr33778-nostream-mtp1207: not an arm the runner knows", p.stdout)
        self.assertIn("2 arms, 1 differences", p.stdout)
        # --h1 reads the -nostream arm as a stock arm: the check needs --i1
        p = self.check(k, "--h1", NOSTREAM)
        self.assertEqual(p.returncode, 1, p.stdout)
        # and --i1 is Phase I's alone, with its model suffix
        p = self.check(TH.HKit(), "--i1", "baseline-pr33778")
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("--i1 checks Phase I's environment, BENCH_STREAM=on and BENCH_MODEL_SUFFIX=-mtp1207", p.stdout)
        p = self.check(k, "--i1", BASE, BENCH_MODEL_SUFFIX=None, BENCH_ALT_MODEL=None)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn("--i1 checks Phase I's environment, BENCH_STREAM=on and BENCH_MODEL_SUFFIX=-mtp1207", p.stdout)

    def test_depths_3_and_4_are_held_to_phase_hs_depth_2_argv(self):
        """bench/d_argv_check.py's `phase_h_argv` asks the report for Phase H's depth-2 arm at depths
        3 and 4, and for the arm's own at depths 1 and 2 and the baseline."""
        A = TH._load(ROOT / "bench" / "d_argv_check.py", "d_argv_check_t")

        class StubD:
            asked: list = []
            STOCK_BUILD = D.STOCK_BUILD
            is_mtp, depth = staticmethod(D.is_mtp), staticmethod(D.depth)

            @classmethod
            def argv_of(cls, man, arm):
                cls.asked.append((arm, man["target"]))
                return ["-m", man["target"], "--spec-draft-n-max", "2"]
        for base, want in (("baseline", "baseline-pr33778"), ("spec-mtpe-n1", "spec-mtpe-n1-pr33778"),
                           ("spec-mtpe-n2", "spec-mtpe-n2-pr33778"), ("spec-mtpe-n3", "spec-mtpe-n2-pr33778"),
                           ("spec-mtpe-n4", "spec-mtpe-n2-pr33778")):
            StubD.asked = []
            got = A.phase_h_argv(StubD, {"target": "/o"}, base, "pr33778", "/n")
            self.assertEqual(StubD.asked, [(want, "/n")], base)
            depth = D.depth(base) if D.is_mtp(base) else 2
            self.assertEqual(got, ["-m", "/n", "--spec-draft-n-max", str(max(depth, 2))], base)

    def test_phase_hs_argv_at_each_depth_with_only_the_file_and_the_depth_changed(self):
        """Phase H's committed h1 argv of its #33778 arms, at depth 2 for depths 3 and 4: each arm's
        argv as the runner starts it differs in -m and --spec-draft-n-max alone."""
        h = {}
        for f in sorted((ROOT / "results" / "h1_20261209_021336" / "sq1").glob("*-pr33778__rep0.json")):
            r = json.loads(f.read_text())
            h[r["arm"]] = r["servers"][0]["argv"]
        self.assertEqual(sorted(h), ["baseline-pr33778", "spec-mtpe-n1-pr33778", "spec-mtpe-n2-pr33778"])
        k = IKit()
        m = k.load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131")
        for a in h:
            h[a][3] = str(k.alt)                       # the bench host's binary is the kit's
        for arm in I_ARMS:
            with self.subTest(arm=arm):
                depth = D.depth(arm) if D.is_mtp(arm) else 0
                ref = list(h[OLD_ARMS[min(depth, 2)]])
                ref[ref.index("-m") + 1] = str(k.new1)
                if depth:
                    ref[ref.index("--spec-draft-n-max") + 1] = str(depth)
                self.assertEqual(m.arm_server_cmd(arm), ref)
        # the bench host's -m in h1 was the old file: only -m differs at depths 1 and 2
        got = m.arm_server_cmd(N2)
        diff = [i for i, (x, y) in enumerate(zip(got, h[OLD_ARMS[2]])) if x != y]
        self.assertEqual([got[i - 1] for i in diff], ["-m"])
        got = m.arm_server_cmd(N4)
        diff = [i for i, (x, y) in enumerate(zip(got, h[OLD_ARMS[2]])) if x != y]
        self.assertEqual([got[i - 1] for i in diff], ["-m", "--spec-draft-n-max"])


class TheReportReadsTheNames(unittest.TestCase):
    """Items 17 and R6: analysis/d_report.py's -nostream outermost, -mtp1207 inside it."""

    def test_every_i1_arm_parses_and_gets_phase_as_argv_on_the_new_file(self):
        self.assertEqual(D.RUNS["i1"], {"seed": 20261222, "think": "on", "hardcap": None, "level": None,
                                        "repeats": 6, "arms": I_ARMS})
        self.assertEqual(D.READ_ELSEWHERE.get("i1"), "analysis/i_report.py")
        man = {"server_bin": {"stock": "/stock/llama-server", "pr33778": "/pr/llama-server"}, "target": "/o/m.gguf",
               "alt_target": "/n/m.gguf"}
        for i, arm in enumerate(I_ARMS):
            with self.subTest(arm=arm):
                # the name read by the test itself first, so that a wrong reading fails here
                want = "baseline" if i == 0 else f"spec-mtpe-n{2 if i == 5 else i}"
                self.assertEqual(D.split_build(arm), (want, "pr33778"))
                depth = D.depth(arm) if D.is_mtp(arm) else 0
                self.assertEqual(D.build_of(arm), "pr33778")
                self.assertEqual(D.stem(arm), f"spec-mtpe-n{depth}" if depth else "baseline")
                self.assertEqual(D.split_build(arm), (D.stem(arm), "pr33778"))
                self.assertTrue(D.loads_new_file(arm))
                argv = D.argv_of(man, arm)
                self.assertEqual(argv[3:6], ["/pr/llama-server", "-m", "/n/m.gguf"])
                self.assertEqual(D.env_of(arm), {})
                self.assertEqual(D.split_stream(arm), (N2, False) if arm == NOSTREAM else (arm, True))
        self.assertEqual(D.parse(NOSTREAM), ("spec-mtpe-n2", False, 1))
        self.assertEqual(D.flags_of(NOSTREAM), D.flags_of(N2))
        self.assertEqual(D.argv_of(man, NOSTREAM), D.argv_of(man, N2))
        self.assertEqual((D.is_mtp(NOSTREAM), D.depth(NOSTREAM), D.stem(NOSTREAM)), (True, 2, "spec-mtpe-n2"))
        self.assertTrue(D.is_baseline(BASE))
        self.assertFalse(D.is_baseline(NOSTREAM))
        # the old file's arms, and the suffix inside a name, are not the new file's
        for arm in OLD_ARMS:
            self.assertFalse(D.loads_new_file(arm), arm)
            self.assertEqual(D.argv_of(man, arm)[5], "/o/m.gguf", arm)
        self.assertEqual(D.split_build("spec-mtpe-n2-nostream-pr33778"), ("spec-mtpe-n2-nostream", "pr33778"))
        self.assertFalse(D.loads_new_file("spec-mtpe-n2-pr33778-nostream-mtp1207-x"))

    def test_every_earlier_run_reads_as_before(self):
        for run, R in D.RUNS.items():
            # i1's names are this test's subject; m1's are tests.test_phase_m's, j1's tests.test_phase_j's,
            # k1's tests.test_phase_k's, n1's tests.test_phase_n's
            if run in ("i1", "m1", "j1", "k1", "n1"):
                continue
            for arm in R["arms"]:
                self.assertEqual(D.split_stream(arm), (arm, True), (run, arm))
                self.assertFalse(D.loads_new_file(arm), (run, arm))
                self.assertEqual(D.split_build(arm)[0], arm[:-len("-pr33778")] if arm.endswith("-pr33778")
                                 else arm, (run, arm))
        # the arms registered before the revision, as the committed pilot ran them
        for arm in OLD_ARMS:
            self.assertEqual(D.split_build(arm), ("spec-mtpe-n2" if arm == OLD_ARMS[3] else arm[:-len("-pr33778")],
                                                  "pr33778"), arm)

    def test_d_report_leaves_i1_to_its_own_report(self):
        t = TG.scratch()
        (t / "sq1").mkdir()
        (t / "sq1" / "manifest.json").write_text(json.dumps({"schedule_seed": 20261222}))
        res, problems = D.load(t)
        self.assertIsNone(res)
        self.assertIn("which analysis/i_report.py reads", problems[0])


# ---------------------------------------------------------------- the driver --
I_CASES = '''  bench/i_control.py) echo "i_control $*" >> "@STATE@/icontrol.log"
    [ -e "@STATE@/icontrol_fail" ] && { echo "the pilot stopped"; exit 1; }; echo "control passes"; exit 0 ;;
  analysis/i_report.py) echo "i_report $*" >> "@STATE@/ireport.log"; cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
'''
I_PY_STUB = TM.M_PY_STUB.replace("  analysis/d_report.py)", I_CASES + "  analysis/d_report.py)", 1)
assert I_PY_STUB != TM.M_PY_STUB


def phase_i_section(text: str) -> str:
    m = re.search(r"^## Phase I:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase I:` section"
    return m.group(0)


REVISION = "### Revision, 2026-12-12, before any Phase I data: new file, depths 3 and 4"


def revision_text() -> str:
    """The revision of 2026-12-12, from its heading to the end of Phase I's section."""
    sec = phase_i_section((ROOT / "PREREGISTRATION.md").read_text())
    assert sec.count(REVISION) == 1
    return sec[sec.index(REVISION):]


# the new file as the revision gives it ("The file")
REG_NEW = ("models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
           "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832", 20516282464)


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


class IDKit(TM.MDKit):
    """tests.test_phase_m.MDKit (the new model file at its registered path and size, its check
    file, its second split a hard link) with Phase I's: the record's sha256 replaced in Phase I's
    section too, the reader beside the runner, the stubs of its control and report besides the
    model check's, and its pilot."""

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
        p, out = self.drive(k, retries={"1": f"{NOSTREAM} 5 {t1},{t2}\n", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("i1_"))
        self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
        self.restored(k, p, out)
        gate = "bash bench/gpu_state.sh --expect-zeroed 2105,9501"
        for d in ("sq1", f"retry_{NOSTREAM}_rep5"):
            e = k.runner_env(d)
            self.assertEqual(e.get("BENCH_CRASH_GATE"), gate, d)
            self.assertRegex(e.get("BENCH_DRIVER_PID", ""), r"^[0-9]+$", d)
            for kv in ("BENCH_PROMPTS=h100", "BENCH_CTX=16384", "BENCH_RESUME=on", "BENCH_REQUEST_LIMITS=all:120",
                       f"BENCH_PROMPT_FILE_SHA={k.file_sha}", f"BENCH_BUILD_RECORD_SHA={k.rec_sha}",
                       f"BENCH_ALT_SERVER_BIN={k.alt_dir / 'llama-server'}", "BENCH_BIN_SUFFIX=-pr33778",
                       "BENCH_MAX_TOKENS=2048", "BENCH_STREAM=on", "BENCH_NOSTREAM_SUFFIX=-nostream",
                       f"BENCH_ALT_MODEL={k.new}", "BENCH_MODEL_SUFFIX=-mtp1207",
                       f"MODEL_TARGET={k.repo / 'models' / 'UD-IQ4_XS' / TM.OLD_NAME}",
                       "BENCH_LOGPROBS=off", "BENCH_CACHE_PROMPT=off", f"LLAMA_SERVER_BIN={k.stock / 'llama-server'}"):
                key, _, v = kv.partition("=")
                self.assertEqual(e.get(key), v, (d, key))
        sq = k.runner_env("sq1")
        self.assertEqual((sq["BENCH_ARMS"], sq["BENCH_REPEATS"], sq["BENCH_ORDER"], sq["BENCH_SCHEDULE_SEED"]),
                         (",".join(I_ARMS), "6", "williams", "20261222"))
        rt = k.runner_env(f"retry_{NOSTREAM}_rep5")
        self.assertEqual(tuple(rt.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_ONLY_TAGS",
                                                   "BENCH_BLOCK")),
                         (NOSTREAM, "1", "cyclic", f"{t1},{t2}", "5"))
        self.assertTrue((k.state / "ireport.log").exists(), "analysis/i_report.py chose no retries")
        self.assertEqual((k.state / "ireport.log").read_text().split("\n")[:2],
                         [f"i_report analysis/i_report.py --retries 1 {out}",
                          f"i_report analysis/i_report.py --retries 2 {out}"])
        for other in ("hreport.log", "greport.log", "hcontrol.log", "gcontrol.log", "mreport.log", "mcontrol.log"):
            self.assertFalse((k.state / other).exists(), other)
        # both files hashed, as m1 hashes them, with the new file read from Phase I's section
        old1, old2 = k.repo / "models" / "UD-IQ4_XS" / TM.OLD_NAME, k.repo / "models" / "UD-IQ4_XS" / TM.OLD2_NAME
        reg = D.registered_target()
        self.assertEqual((k.state / "mmodels.log").read_text().split(),
                         ["m_models", "bench/m_models.py",
                          "--file", str(old1), reg[TM.OLD_NAME][1], str(reg[TM.OLD_NAME][0]),
                          "--file", str(old2), reg[TM.OLD2_NAME][1], str(reg[TM.OLD2_NAME][0]),
                          "--file", str(k.new.parent / TM.OLD2_NAME), reg[TM.OLD2_NAME][1],
                          str(reg[TM.OLD2_NAME][0]),
                          "--file", str(k.new), REG_NEW[1], str(REG_NEW[2]),
                          "--link", str(k.new.parent / TM.OLD2_NAME), str(old2)])
        self.assertIn(f"--require {k.repo}/results/pilot/iload_20000101_000000",
                      (k.state / "icontrol.log").read_text())
        self.assertIn("check --offline", (k.state / "hprompts.log").read_text())
        envtxt = (out / "env.txt").read_text()
        self.assertIn(f"#33778 clone: {k.clone}  HEAD {k.head}  tree {k.tree}  status: clean", envtxt)
        self.assertIn("30 files of 2 builds, 0 differences", envtxt)
        self.assertIn(f"request limit: all:120  prompt file sha256: {k.file_sha}", envtxt)
        self.assertIn("positive control: control passes", envtxt)
        self.assertIn("run: i1  seed: 20261222", envtxt)
        self.assertIn(f"new model file: {REG_NEW[0]} sha256 {REG_NEW[1]} ({REG_NEW[2]} bytes)\n", envtxt)
        self.assertIn("model check: checked: 4 files, 3 distinct, 30.0 s\n", envtxt)
        self.assertIn("6 arms, 0 differences", (out / "argv_check.txt").read_text())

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
                   "BENCH_STREAM=on", "BENCH_NOSTREAM_SUFFIX=-nostream", f"BENCH_ALT_MODEL={k.new}",
                   "BENCH_MODEL_SUFFIX=-mtp1207", "BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2120,9751"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        self.assertIn("BENCH_DRIVER_PID", e)
        self.assertFalse((out / "telemetry.csv").exists())
        self.assertFalse((k.state / "icontrol.log").exists())
        self.assertIn("--file", (k.state / "mmodels.log").read_text())
        self.assertIn(f"new model file: {REG_NEW[0]} sha256 {REG_NEW[1]}", (out / "env.txt").read_text())
        self.assertIn("6 arms, 0 differences", (out / "argv_check.txt").read_text())
        rec = (out / "offsets.txt").read_text()
        self.assertIn("read back '0 0'", rec)
        self.assertNotRegex(rec, r"\d\d:\d\d:\d\d")

    def test_a_retry_line_that_is_not_arm_block_tags_of_i1_stops_the_run(self):
        k0 = IDKit()
        t1 = json.loads((k0.repo / "bench" / "prompts" / "h_prompts.jsonl").read_text().splitlines()[0])["tag"]
        for line in (f"spec-mtpe-n2 2 {t1}", f"baseline 2 {t1}", f"spec-mtpe-n2-pr33778 2 {t1}",
                     f"spec-mtpe-n2-pr33778-nostream 2 {t1}", f"{N2} x {t1}", f"{N2} 2 {t1};touch_x",
                     f"{N2} 2 g_b1_1024", f"{N2} 2"):
            k = IDKit()
            p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
            why = f"retries_1.txt holds a line that is not ARM BLOCK TAGS of this i1 run: '{line}"
            self.assertEqual(p.returncode, 2, (line, p.stderr))
            self.assertIn(why, (out / "STOPPED.txt").read_text(), line)
            self.assertNotIn("retry", k.runs_log(), line)
            self.restored(k, p, out)
        p, out = self.drive(k0, retries={"1": f"{BASE} 3 {t1}\n", "2": f"{N4} 0 {t1}\n"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(f"retry_{BASE}_rep3 complete", k0.runs_log())
        self.assertIn(f"retry2_{N4}_rep0 complete", k0.runs_log())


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
        self.refused(k, p, out, "D_RUN=i2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1, j1, k1, n1, p1 or q1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-i2")
        self.refused(k, p, out, "D_PILOT=load-i2 is not 0, load, load-e1 or load-f1, nor load-g1, load-h1, load-i1, load-m1, load-j1, load-k1, load-n1, load-p1 or load-q1")
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn(f"  i1) SEED=20261222\n      ARMS={','.join(I_ARMS)}\n      REPEATS=6 ;;", src)
        self.assertIn(f"LOAD_I1={','.join(I_ARMS)}\n", src)
        sec = TH.HB.joined(revision_text())
        self.assertIn("Six, in one 6 x 6 Williams square, six blocks, row order shuffled with seed 20261222", sec)
        for a in (BASE, NOSTREAM):
            self.assertIn(f"`{a}`", sec)
        self.assertIn("`spec-mtpe-nN-pr33778-mtp1207` for N = 1, 2, 3 and 4", sec)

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

    def test_the_hash_runs_after_the_load_and_quiet_host_checks(self):
        # the hash's own load must not be what the load check reads: the stub raises it to 1.85
        for env in ({}, {"D_RUN": None, "D_PILOT": "load-i1"}):
            with self.subTest(env=env):
                k = IDKit()
                (k.state / "mmodels_load").write_text("")
                p, out = self.drive(k, **env)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertTrue((k.state / "mmodels.log").exists())
                # and before any server: the hash's line comes before the runner's first
                self.assertIn("checked: 4 files, 3 distinct", (out / "env.txt").read_text())
        src = (ROOT / "bench" / "run_d.sh").read_text()
        at = [src.index(x) for x in ("awk -v l=\"$load\" 'BEGIN{exit !(l < 1.0)}'",
                                     'quiet=$(timeout "$OBS_TIMEOUT" python3 bench/quiet_host.py --driver $$',
                                     'python3 bench/m_models.py "${M_ARGS[@]}"',
                                     "python3 -m unittest discover -q -s tests -t . > \"$PRE/preflight_tests.txt\"",
                                     'python3 bench/d_argv_check.py --i1 "$I_ARMS"',
                                     'python3 bench/i_control.py --require "$IPILOT"')]
        self.assertEqual(at, sorted(at))

    def test_both_files_are_checked_before_anything(self):
        def unlink_check(k):
            Path(f"{k.new}.sha256ok").unlink()

        def other_sha(k):
            Path(f"{k.new}.sha256ok").write_text(f"{'2' * 64}  UD-IQ4_XS-mtp1207/{k.new.name}\n")
        for setup, why in (
                (lambda k: (k.state / "mmodels_fail").write_text(""),
                 "the model files are not the registered ones: REFUSED: x has sha256 y, not the registered z"),
                (unlink_check, f"{REG_NEW[0].split('/')[-1]} has no check file from bench/fetch_mtp1207.py matching "
                               f"the registered {REG_NEW[1]}"),
                (other_sha, "has no check file from bench/fetch_mtp1207.py matching the registered")):
            for env in ({}, {"D_RUN": None, "D_PILOT": "load-i1"}):
                with self.subTest(why=why, env=env):
                    k = IDKit()
                    setup(k)
                    p, out = self.drive(k, **env)
                    self.refused(k, p, out, why)

    def test_the_new_file_is_read_once_from_phase_is_section(self):
        rel, sha, size = REG_NEW
        nline = f"`{rel}`, sha256 `{'1' * 64}`, {size:,} bytes"
        # a second statement in Phase I's section is refused, in an addendum or in the revision itself
        for fn in (lambda r: add_to_phase_i(r, f"\n### Addendum to Phase I\n\n{nline}\n"),
                   lambda r: add_to_phase_i_text(r, f"\n{nline}\n")):
            for env in ({}, {"D_RUN": None, "D_PILOT": "load-i1"}):
                with self.subTest(env=env):
                    k = IDKit()
                    k.edit_reg(fn)
                    p, out = self.drive(k, **env)
                    self.refused(k, p, out, "Phase I's section gives the new model file's path, sha256 and size 2 "
                                            "times, not once")
        # none in Phase I's section: refused, though Phase M's section still gives it
        k = IDKit()
        reg = (k.repo / "PREREGISTRATION.md").read_text()
        sec = phase_i_section(reg)
        stated = f"`{rel}`, sha256\n`{sha}`,"
        self.assertEqual(sec.count(stated), 1)
        k.edit_reg(lambda r: r.replace(sec, sec.replace(stated, "the file,")))
        p, out = self.drive(k)
        self.refused(k, p, out, "Phase I's section gives the new model file's path, sha256 and size 0 times, not once")
        # another sha256 in Phase I's section is the one the runner and the hash are given
        k = IDKit()
        reg = (k.repo / "PREREGISTRATION.md").read_text()
        sec = phase_i_section(reg)
        k.edit_reg(lambda r: r.replace(sec, sec.replace(sha, "3" * 64)))
        p, out = self.drive(k)
        self.refused(k, p, out, f"has no check file from bench/fetch_mtp1207.py matching the registered {'3' * 64}")
        # a statement added to Phase M's section is not i1's
        k = IDKit()
        k.edit_reg(lambda r: TM.add_to_phase_m(r, f"\n### Addendum to Phase M\n\n{nline}\n"))
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(f"--file {k.new} {sha} {size}", (k.state / "mmodels.log").read_text())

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
    def test_a_record_written_mid_request_keeps_no_pending_count(self):
        m = i_module()
        res = {"arm": N2, "servers": [{"instance": 1, "log_parts_unanswered": 4, "x": 1}, {"instance": 2}]}
        got = m.without_pending(res)
        self.assertEqual(got["servers"], [{"instance": 1, "x": 1}, {"instance": 2}])
        self.assertEqual(res["servers"][0]["log_parts_unanswered"], 4)     # the live instance keeps it
        plain = {"arm": N2, "servers": [{"instance": 1}]}
        self.assertIs(m.without_pending(plain), plain)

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


# ===================================================================== the report ==
# analysis/i_report.py on run directories written here (bench/I_HARNESS.md, items 18 and R8),
# with Phase H's committed run read for the long set and Phase M's for question 3.
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import statistics as st  # noqa: E402

import a_report as AR  # noqa: E402
import g_report as GR  # noqa: E402
import i_report as IR  # noqa: E402

BUILDS = TH.BUILDS
WANT = TH.WANT
ORDER = TH.ORDER
ALT = IR.ALT
M_ROWS, _ = IR.phase_m()
LONG = IR.listed_long_set()
LOG = math.log
NEW_DIR = "/r/models/UD-IQ4_XS-mtp1207/"
NEW_FILE = NEW_DIR + AR.TARGET_NAME
OTHER_FILE = "/r/models/UD-IQ4_XS/" + AR.TARGET_NAME


def m_mean(arm: str, p: str) -> float:
    """Phase M's mean log rate of an arm at a prompt over its ten blocks: this run's window 1
    starts there."""
    a = N2 if arm == NOSTREAM else arm
    return st.mean(D.rate(M_ROWS[(a, b, p)]) for b in range(10))


ACC = {BASE: 0.0, N1: 0.45, N2: 0.56, N3: 0.62, N4: 0.66, NOSTREAM: 0.56}
# a prompt's tokens as the fake server counts them, its system and user messages' words
WORDS = {p["tag"]: len(f"{p['system']}\n{p['user']}".split()) for p in
         (json.loads(x) for x in (ROOT / "bench" / "prompts" / "h_prompts.jsonl").read_text().splitlines())}
BLOCKS = 6


class IRun:
    """An i1 run directory as bench/run_d.sh and the runner leave it, for the fields
    analysis/i_report.py reads. A request's log rate in window w is Phase M's mean for
    its arm and prompt, plus a term per arm-run, `shift` {arm: x} on every window,
    `win` {(arm, w): x} on window w alone, `at` {(arm, set): x} on whole responses at the
    prompts of a set ("long" or "other"), and noise of sd `sd`; its length is 2,048 at the
    long set's prompts and shorter elsewhere (`length`)."""

    def __init__(self, shift=None, win=None, sd=0.004, seed=7, length=None, late=None, gates=True, at=None):
        self.t = TG.scratch()
        self.dir = self.t / "results" / "i1_20261222_000000"
        (self.dir / "sq1").mkdir(parents=True)
        rnd = random.Random(seed)
        self.run_term = {(a, b): rnd.gauss(0, sd / 2) for a in I_ARMS for b in range(BLOCKS)}
        self.noise = {(a, b, p, w): rnd.gauss(0, sd) for a in I_ARMS for b in range(BLOCKS) for p in ORDER
                      for w in (1, 2, 3)}
        self.shift, self.win, self.at = shift or {}, win or {}, at or {}
        self.length = length or (lambda arm, p: 2048 if p in LONG else 200 + ORDER.index(p))
        self.late = late or {}
        self.retry_fix: dict = {}
        self.man = self.manifest(square=True)
        self.recs = {}
        for b in range(BLOCKS):
            for arm in I_ARMS:
                self.recs[("sq1", arm, b)] = {
                    "arm": arm, "repeat": b, "block": None, "resume": True, "crash_gate": TG.ZGATE,
                    "offsets_zeroed": TG.ZG, "servers": [self.server(arm, 1)], "crashed": [], "left_for_retry": [],
                    "unanswered": [], "rows": [self.row(arm, b, t) for t in ORDER]}
        if gates:
            self.write_gates()

    def lw(self, arm, b, p, w) -> float:
        return (m_mean(arm, p) + self.run_term[(arm, b)] + self.noise[(arm, b, p, w)] + self.shift.get(arm, 0.0)
                + self.win.get((arm, w), 0.0) + self.at.get((arm, "long" if p in LONG else "other"), 0.0))

    def manifest(self, square: bool, block=None, tags=None) -> dict:
        man = {k: v for k, v in AR.MANIFEST.items() if k != "prompt_set_sha256"}
        reg = D.registered_target()
        sb = {b: BUILDS[b]["server"] for b in IR.H.BUILDS}
        new = IR.registered_new_files()
        man.update({"prompt_set": "h100", "ctx": "16384", "common_args": list(AR.COMMON), "hardcap_suffix": None,
                    "arms": {a: D.flags_of(a) for a in I_ARMS}, "arm_concurrency": {a: 1 for a in I_ARMS},
                    "arm_ctx": {a: "16384" for a in I_ARMS}, "load_pilot": False, "port": D.PORT, "kv": "q8_0",
                    "resume": True, "graph_debug": False, "pilot_set": None, "registered_tags": ORDER,
                    "prompt_file": IR.PROMPT_REL, "prompt_file_sha256": IR.registered_prompt_sha(),
                    "bin_suffix": f"-{ALT}", "arm_build": {a: ALT for a in I_ARMS}, "server_bin": sb,
                    "arm_server_bin": {a: sb[ALT] for a in I_ARMS},
                    "build_record": {"path": TH.RECORD_REL, "sha256": IR.registered_record_sha()},
                    "build_expect": WANT, "build_tree": BUILDS[ALT]["tree"],
                    "server_sha256": {b: WANT[b]["server_sha256"] for b in IR.H.BUILDS},
                    "server_lib_sha256": {b: WANT[b]["lib_sha256"] for b in IR.H.BUILDS},
                    "request_limits": {"all": IR.registered_limit()}, "crash_gate": TG.ZGATE,
                    "offsets_zeroed": TG.ZG, "max_tokens": 2048, "stream": True, "nostream_suffix": "-nostream",
                    "arm_streamed": {a: a != NOSTREAM for a in I_ARMS}, "request_body": IR.REQUEST_BODY,
                    "client_cpus": [8, 9, 10],
                    "target": OTHER_FILE, "draft": None,
                    "target_files": [{"path": n, "sha256": s} for n, (_, s) in reg.items()], "target_sha256": "t",
                    "model_suffix": "-mtp1207", "alt_target": NEW_FILE,
                    "alt_target_files": [{"path": NEW_DIR + n, "sha256": s} for (_, n), s in new.items()],
                    "arm_target": {a: NEW_FILE for a in I_ARMS},
                    "runner_sha256": hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()})
        if square:
            man.update({"schedule_seed": 20261222, "order_mode": "williams", "repeats": BLOCKS, "only_tags": None,
                        "block": None, "n_prompts": len(ORDER), "schedule": [list(I_ARMS)] * BLOCKS})
        else:
            man.update({"order_mode": "cyclic", "repeats": 1, "block": block, "only_tags": tags,
                        "n_prompts": len(tags)})
        return man

    def server(self, arm: str, k: int) -> dict:
        mtp = D.is_mtp(arm)
        return {"instance": k, "server_pid": 1000 + k, "argv": IR.H.h_argv(self.man, arm),
                "server_log": f"server_logs/{arm}__rep0__s{k}.log",
                "server_identity": {"commit": BUILDS[ALT]["version_commit"], "model_path": NEW_FILE,
                                    "mtp_draft_model": NEW_FILE if mtp else None},
                "server_lib_sha256": dict(WANT[ALT]["lib_sha256"]), "server_mapped": {}, "server_env": {},
                "cpus_allowed": "0-7", "wall_offset": 1.7e9,
                "server_log_facts": {"n_slots": 1, "n_ctx_slot": 16384, "spec_started": mtp,
                                     "spec_stats_types": ["draft-mtp"] if mtp else [], "spec_lines": mtp,
                                     "spec_params": ({"n_max": str(D.depth(arm)), "n_min": "1", "p_min": "0.00",
                                                      "backend_sampling": "1"} if mtp else {})}}

    def row(self, arm: str, b: int, tag: str, attempt=1, k=1, **kw) -> dict:
        n = self.length(arm, tag)
        tok = WORDS[tag]
        acc = (lambda x: int(ACC[arm] * (x - 1)))
        dn = (lambda x: int(acc(x) / 0.8) if acc(x) else 0)
        steps = [[1, 0.001, 0, 0, 30.0]]
        ms, prev = 0.001, 1
        for w, last in IS_WINDOWS:
            if n < last:
                stop = n
            elif w < 3:
                stop = last + self.late.get((arm, w), 0)
            else:
                stop = n
            if stop > prev:
                r = math.exp(self.lw(arm, b, tag, w))
                ms = (stop / r) if w == 1 else ms + (stop - prev) / r
                steps.append([stop, round(ms, 3), dn(stop), acc(stop), 30.0 + ms * 1.001])
                prev = stop
            if n <= stop:
                break
        if steps[-1][0] != n:
            steps.append([n, round(ms + 1.0, 3), dn(n), acc(n), 30.0 + ms + 2])
        last = steps[-1]
        timings = {"prompt_n": tok, "prompt_ms": 50.0, "predicted_n": n, "predicted_ms": last[1]}
        if D.is_mtp(arm):
            timings.update(draft_n=last[2], draft_n_accepted=last[3])
        fin = "length" if n == 2048 else "stop"
        out = {"tag": tag, "attempt": attempt, "server_instance": k, "since_ready_s": 100.0, "predicted_n": n,
               "predicted_ms": last[1], "finish_reason": fin, "timings": timings, "prompt_n": tok,
               "usage": {"prompt_tokens": tok, "completion_tokens": n}, "log_n_tokens": tok, "degrade_lines": 0,
               "content": f"answer {tag}", "reasoning_content": "thinking", "draft_n": last[2],
               "draft_n_accepted": last[3], "t_start": 10.0, "t_end": 20.0, "streamed": arm != NOSTREAM}
        if arm != NOSTREAM:
            out["stream_ok"] = True
            out["stream"] = {"answered": True, "error": None, "problems": [], "chunks_timed": n, "chunks_untimed": 2,
                             "pings": 0, "role_chunk": True, "tokens_without_chunk": 0,
                             "closing": {"finish_reason": fin, "usage": dict(out["usage"]), "timings": timings},
                             "steps": steps, "windows": IR.IS.windows(steps, n)}
        out.update(kw)
        return out

    @staticmethod
    def crash(tag: str, attempt=1, k=1, codes=(109,), n4=True, read=True, sent=True) -> dict:
        codes = list(codes) if codes is not None else None
        return {"tag": tag, "attempt": attempt, "server_instance": k, "xid_codes": codes if read else None,
                "n4_checkpoint": n4, "kernel_log_read": read, "sent": sent, "phase": "request" if sent else "startup",
                "error": "StreamBroken: x", "t_request_s": 5.0, "since_ready_s": 3.0, "prompt_tokens_sent": None,
                "log_n_tokens": 120, "class": GR.crash_class(codes if read else None, n4), "xid_lines": []}

    def drop(self, arm, b, tag, rnd="sq1") -> None:
        rec = self.recs[(rnd, arm, b)]
        rec["rows"] = [r for r in rec["rows"] if r["tag"] != tag]

    def set_row(self, arm, b, tag, **kw) -> dict:
        r = next(x for x in self.recs[("sq1", arm, b)]["rows"] if x["tag"] == tag)
        r.update(kw)
        return r

    def retry(self, rnd: str, arm: str, b: int, tags: list[str]) -> dict:
        rec = {"arm": arm, "repeat": 0, "block": b, "resume": True, "crash_gate": TG.ZGATE, "offsets_zeroed": TG.ZG,
               "servers": [self.server(arm, 1)], "crashed": [], "left_for_retry": [], "unanswered": [],
               "rows": [self.row(arm, b, t) for t in tags]}
        self.recs[(rnd, arm, b)] = rec
        return rec

    def write_gates(self) -> None:
        (self.dir / "RUN_COMPLETE").write_text("x\n")
        (self.dir / "gpu_state_after.txt").write_text(TG.ZEROED_STATE)
        sha = "ab" * 20
        n = sum(len(BUILDS[b]["files"]) for b in IR.H.BUILDS)
        (self.dir / "env.txt").write_text(
            "date: 2026-12-17T10:00:00+08:00\n"
            f"#33778 clone: {BUILDS[ALT]['clone']}  HEAD {BUILDS[ALT]['commit']}  tree {BUILDS[ALT]['tree']}  "
            "status: clean\n"
            f"builds' record: {TH.RECORD_REL} sha256 {IR.registered_record_sha()}; {n} files of 2 builds, "
            "0 differences\n"
            f"run: i1  seed: 20261222  arms: {','.join(I_ARMS)}\n"
            "pilot: 0  client cpus: 8-10  sampler cpu: 11\n"
            f"positive control: pass results/pilot/iload_x pilot commit {sha} run commit {sha}\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"request limit: all:{IR.registered_limit()}  prompt file sha256: {IR.registered_prompt_sha()}\n"
            f"new model file: {REG_NEW[0]} sha256 {REG_NEW[1]} ({REG_NEW[2]} bytes)\n"
            "model check: checked: 4 files, 3 distinct, 31.5 s\n"
            f"crash gate and every check of the card in the run: {' '.join(TG.ZGATE)}\n"
            f"git: {sha} 0 modified tracked files\n")
        (self.dir / "kernel.log").write_text("-- No entries --\n")

    def save(self) -> Path:
        (self.dir / "sq1" / "manifest.json").write_text(json.dumps(self.man))
        for (rnd, arm, b), rec in self.recs.items():
            if rnd == "sq1":
                f = self.dir / "sq1" / f"{arm}__rep{b}.json"
            else:
                d = self.dir / f"{rnd}_{arm}_rep{b}"
                d.mkdir(exist_ok=True)
                f = d / f"{arm}__rep0.json"
                tags = sorted({r["tag"] for r in rec["rows"]} | {c["tag"] for c in rec["crashed"]}, key=ORDER.index)
                m = self.manifest(square=False, block=b, tags=tags)
                m["arms"] = {arm: D.flags_of(arm)}
                m["arm_concurrency"], m["arm_ctx"] = {arm: 1}, {arm: "16384"}
                m["arm_build"], m["arm_server_bin"] = {arm: ALT}, {arm: m["server_bin"][ALT]}
                m["arm_streamed"] = {arm: arm != NOSTREAM}
                m["arm_target"] = {arm: NEW_FILE}
                m.update(self.retry_fix.get((rnd, arm, b), {}))
                (d / "manifest.json").write_text(json.dumps(m))
            f.write_text(json.dumps(rec))
        return self.dir

    def data(self) -> dict:
        return IR.load(self.save())

    def report(self) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = IR.main([str(self.save())])
        return rc, buf.getvalue()




IS_WINDOWS = IR.IS.WINDOWS


def judged(run: IRun, failing=frozenset(), gated=False):
    data = run.data()
    tab = IR.table(data["attempts"])
    gd = IR.Data(tab, IR.left_out(tab), data["order"])
    comps = IR.comparisons(gd, data["long"])
    kn = IR.judge(comps, set(failing), gated)
    return gd, IR.by_key(comps), kn, data


KN = ("known negative", "kn")
DEPTHS = (1, 2, 3, 4)
ALTS = (1, 3, 4)
SETS = ("all", "long")


def PC(n):
    return ("positive", n)


def CH(d, s):
    return ("choice", (d, s))


def W(n, w):
    return ("window", (n, w))


def MV(kind, n):
    return ("phase m verdict", (kind, n))


def MD(n):
    return ("phase m difference", n)


MVS = [MV(k, n) for k in ("faster", "eligible") for n in DEPTHS] + [MV("slower", d) for d in (1, 2, 4)]
MDS = [MD(n) for n in DEPTHS]


class TheLongSet(unittest.TestCase):
    def test_it_is_phase_hs_51_and_the_listed_ones(self):
        got, why = IR.long_set(ORDER)
        self.assertIsNone(why)
        self.assertEqual(len(got), 51)
        self.assertEqual(got, LONG)
        self.assertEqual(ORDER[0], LONG[0])          # the pilot's first prompt is in it
        # a list that differs is a problem
        with mock.patch.object(IR, "listed_long_set", return_value=LONG[:-1]):
            self.assertIn("is not the 50", IR.long_set(ORDER)[1])
        other = next(p for p in ORDER if p not in LONG)
        for i in (0, 25, 50):
            with mock.patch.object(IR, "listed_long_set", return_value=LONG[:i] + [other] + LONG[i + 1:]):
                self.assertIn("is not the 51", IR.long_set(ORDER)[1] or "", i)
        with mock.patch.object(IR, "listed_long_set", return_value=None):
            self.assertIn("lists no long set", IR.long_set(ORDER)[1])


class TheRevisionsDefinitions(unittest.TestCase):
    """The report's arms, levels and Phase M's verdicts are the revision's."""

    def test_the_arms_blocks_seed_and_levels(self):
        self.assertEqual((list(IR.ARMS), IR.SEED, IR.REPEATS, IR.MIN_BLOCKS), (I_ARMS, 20261222, 6, 4))
        self.assertEqual((IR.BASE, IR.ARM, IR.NOSTREAM), (BASE, N, NOSTREAM))
        for got, want in ((IR.KN_LEVEL, 0.90), (IR.POS_LEVEL, 0.9875), (IR.CHOICE_LEVEL, 1 - 2 * 0.05 / 3),
                          (IR.Q2_LEVEL, 0.99375), (IR.Q3_LEVEL, 0.9875), (IR.M_POS_LEVEL, 0.99),
                          (IR.M_CHOICE_LEVEL, 0.975), (math.exp(IR.NEAR_BEST), 0.98), (math.exp(IR.WORTH_IT), 1.01)):
            self.assertAlmostEqual(got, want)
        self.assertEqual((IR.MAX_OUT, IR.MAX_OUT_LONG, IR.MIN_WINDOW), (10, 5, 20))
        sec = TH.HB.joined(revision_text())
        self.assertIn("four of the six blocks in which both of its requests counted", sec)
        self.assertIn("one-sided 98.33 % upper bound of that ratio (the upper end of the two-sided 96.67 % "
                      "interval) lies below 0.98", sec)

    def test_phase_ms_verdicts_are_its_reports(self):
        """The verdicts question 3(a) asks to recur are those Phase M's committed report gives."""
        text = (ROOT / "analysis" / "m_report_m1_20261210_164550.md").read_text()
        for n in DEPTHS:
            m = re.search(rf"^\| positive control \| {re.escape(N[n])} against {re.escape(BASE)} \| 100 \| 10 \| "
                          rf"[0-9.]+ \| ([0-9.]+) to [0-9.]+ \(99\.00 %\) \|", text, re.M)
            self.assertTrue(m, n)
            self.assertEqual(IR.M_VERDICTS[("faster", n)], float(m.group(1)) > 1, n)
            self.assertEqual(IR.M_VERDICTS[("eligible", n)], float(m.group(1)) > 1.01, n)
        for d in (1, 2, 4):
            m = re.search(rf"^\| choice \| {re.escape(N[d])} against {re.escape(N3)} \| 100 \| 10 \| [0-9.]+ \| "
                          rf"[0-9.]+ to ([0-9.]+) \(97\.50 %\) \| [0-9.]+ \| ([a-z %0-9]+) \|$", text, re.M)
            self.assertTrue(m, d)
            self.assertEqual(IR.M_VERDICTS[("slower", d)], float(m.group(1)) < 0.98, d)
            self.assertEqual(IR.M_VERDICTS[("slower", d)], m.group(2) == "more than 2 % slower", d)
        self.assertEqual(len(IR.M_VERDICTS), 11)


class TheReportEstimator(unittest.TestCase):
    def test_a_clean_run_is_judged_throughout(self):
        run = IRun()
        rc, text = run.report()
        self.assertEqual(rc, 0, text)
        self.assertNotIn("No verdicts", text)
        _, by, kn, data = judged(run)
        self.assertEqual(kn, "holds")
        self.assertEqual(len(data["long"]), 51)
        for n in DEPTHS:
            self.assertEqual(by[PC(n)]["verdict"], "faster", n)
            for w in (2, 3):
                self.assertEqual(by[W(n, w)]["verdict"], "neither shown", (n, w))
                self.assertEqual(len(by[W(n, w)]["est"]["docs"]), 51, (n, w))
            self.assertEqual(by[MD(n)]["verdict"], "no difference shown", n)
            self.assertEqual(by[MD(n)]["est"]["blocks_ref"], 10, n)
        for key in MVS:
            self.assertEqual(by[key]["verdict"], "recurs", key)
        for d in ALTS:
            for s in SETS:
                self.assertEqual(by[CH(d, s)]["arms"], (N2, N[d]), (d, s))
                self.assertEqual(len(by[CH(d, s)]["est"]["docs"]), 51 if s == "long" else 100, (d, s))
                self.assertEqual(by[CH(d, s)]["est"]["blocks"], 6, (d, s))
        # the registered levels
        for key, level in ((KN, 0.90), (PC(1), 0.9875), (PC(4), 0.9875), (CH(1, "all"), 1 - 0.1 / 3),
                           (CH(4, "long"), 1 - 0.1 / 3), (W(1, 2), 0.99375), (W(3, 3), 0.99375),
                           (MV("faster", 2), 0.99), (MV("eligible", 4), 0.99), (MV("slower", 1), 0.975),
                           (MV("slower", 4), 0.975), (MD(3), 0.9875)):
            self.assertAlmostEqual(by[key]["est"]["level"], level, msg=key)
        self.assertEqual(len(by), 1 + 4 + 6 + 8 + 11 + 4)

    def test_the_known_negative_is_per_block_over_prompts_at_90_percent(self):
        gd, by, _, _ = judged(IRun())
        vals, _ = gd.d(N2, NOSTREAM)
        pb = [st.mean(v for (p, b), v in vals.items() if b == blk) for blk in range(BLOCKS)]
        m, se = st.mean(pb), st.stdev(pb) / math.sqrt(BLOCKS)
        lo, hi = AR.interval(m, se, BLOCKS - 1, 0.90)
        e = by[KN]["est"]
        self.assertAlmostEqual(e["m"], m)
        self.assertAlmostEqual(e["lo"], lo)
        self.assertAlmostEqual(e["hi"], hi)
        self.assertEqual(e["df"], 5)

    def test_question_1_is_depth_2_over_each_alternative_on_each_set(self):
        gd, by, _, _ = judged(IRun())
        for d in ALTS:
            for s, units in (("all", ORDER), ("long", LONG)):
                vals, _ = gd.d(N2, N[d], units)
                e = GR.estimate(vals, 1 - 0.1 / 3, (), min_blocks=4, min_docs=len(units) - (10 if s == "all" else 5),
                                units=tuple(units))
                c = by[CH(d, s)]["est"]
                self.assertAlmostEqual(c["m"], e["m"], msg=(d, s))
                self.assertAlmostEqual(c["hi"], e["m"] + AR.t_quantile(1 - 0.05 / 3, e["df"]) * e["se"], msg=(d, s))
                self.assertAlmostEqual(c["m"], st.mean(st.mean(gd.lr(N2, b, p) - gd.lr(N[d], b, p)
                                                               for b in range(BLOCKS)) for p in units), msg=(d, s))

    def test_the_difference_from_phase_m_has_a_prompt_term_and_each_runs_block_term(self):
        gd, by, _, _ = judged(IRun())
        for n in (1, 3):
            vi, _ = gd.w1(N[n], BASE)
            vm, _ = IR.m_values(N[n], BASE, ORDER)
            dp = [st.mean(vi[(p, b)] for b in range(BLOCKS)) - st.mean(vm[(p, b)] for b in range(10)) for p in ORDER]
            pbi = [st.mean(vi[(p, b)] for p in ORDER) for b in range(BLOCKS)]
            pbm = [st.mean(vm[(p, b)] for p in ORDER) for b in range(10)]
            terms = (st.variance(dp) / 100, st.variance(pbi) / BLOCKS, st.variance(pbm) / 10)
            se = math.sqrt(sum(terms))
            df = se ** 4 / (terms[0] ** 2 / 99 + terms[1] ** 2 / (BLOCKS - 1) + terms[2] ** 2 / 9)
            e = by[MD(n)]["est"]
            self.assertAlmostEqual(e["m"], st.mean(dp))
            self.assertAlmostEqual(e["se"], se)
            self.assertAlmostEqual(e["df"], df)
            self.assertAlmostEqual(e["hi"], st.mean(dp) + AR.t_quantile(0.99375, df) * se)

    def test_a_planted_window_effect_is_found_both_ways_and_none_is_not(self):
        for n in DEPTHS:
            other = 1 if n != 1 else 4
            run = IRun(win={(N[n], 2): LOG(0.95), (N[other], 3): LOG(1.05)})
            _, by, _, _ = judged(run)
            self.assertEqual(by[W(n, 2)]["verdict"], "falls", n)
            self.assertEqual(by[W(other, 3)]["verdict"], "rises", n)
            self.assertEqual(by[W(n, 3)]["verdict"], "neither shown", n)
            self.assertAlmostEqual(math.exp(by[W(n, 2)]["est"]["m"]), 0.95, places=2)
        # the same change on the baseline cancels in the arm's gain
        run = IRun(win={(N2, 2): LOG(0.95), (BASE, 2): LOG(0.95)})
        _, by, _, _ = judged(run)
        self.assertEqual(by[W(2, 2)]["verdict"], "neither shown")

    def test_a_difference_from_phase_m_is_found_and_none_is_not(self):
        for n in DEPTHS:
            shift = {N[n]: LOG(1.03)} if n != 2 else {N2: LOG(1.03), NOSTREAM: LOG(1.03)}
            _, by, kn, _ = judged(IRun(shift=shift))
            self.assertEqual(kn, "holds")
            for k in DEPTHS:
                self.assertEqual(by[MD(k)]["verdict"], "differs from Phase M" if k == n else "no difference shown",
                                 (n, k))
            self.assertAlmostEqual(math.exp(by[MD(n)]["est"]["m"]), 1.03, places=2)

    def test_phase_ms_verdicts_recur_or_do_not_in_either_direction(self):
        # depth 4 more than 2 % slower than depth 3 on window 1: Phase M's "not" does not recur
        _, by, _, _ = judged(IRun(win={(N4, 1): LOG(0.95)}))
        self.assertEqual(by[MV("slower", 4)]["verdict"], "does not recur")
        self.assertEqual(by[MV("slower", 2)]["verdict"], "recurs")
        # depth 1 near depth 3: Phase M's "more than 2 % slower" does not recur
        _, by, _, _ = judged(IRun(win={(N1, 1): LOG(1.2)}))
        self.assertEqual(by[MV("slower", 1)]["verdict"], "does not recur")
        # depth 3 at the baseline's rate on window 1: neither faster nor eligible
        _, by, _, _ = judged(IRun(win={(N3, 1): m_shift_to_base(N3)}))
        self.assertEqual((by[MV("faster", 3)]["verdict"], by[MV("eligible", 3)]["verdict"]),
                         ("does not recur", "does not recur"))
        self.assertEqual(by[MV("faster", 2)]["verdict"], "recurs")

    def test_the_100_prompts_threshold_in_every_arm_at_a_middle_prompt(self):
        # prompts short of four blocks: 10 judged, 11 not; for each arm the comparisons it is in
        mid = ORDER[40:51]
        for arm in I_ARMS:
            for n_out, judged_ in ((10, True), (11, False)):
                run = IRun()
                for p in mid[:n_out]:
                    for b in (1, 3, 4):                # three of six blocks missing: short
                        run.drop(arm, b, p)
                _, by, _, _ = judged(run)
                keys = [k for k, c in by.items() if arm in c["arms"] and k[0] != "window"
                        and not (k[0] == "choice" and k[1][1] == "long")]
                self.assertTrue(keys, arm)
                for key in keys:
                    self.assertEqual(by[key]["est"]["judged"], judged_, (arm, n_out, key))
                    self.assertEqual(len(by[key]["est"]["short"]), n_out, (arm, key))
        # two blocks missing leave four: kept
        run = IRun()
        for p in mid:
            for b in (0, 5):
                run.drop(N2, b, p)
        _, by, _, _ = judged(run)
        self.assertEqual(len(by[PC(2)]["est"]["docs"]), 100)
        self.assertEqual(len(by[CH(3, "all")]["est"]["docs"]), 100)

    def test_the_long_sets_threshold_at_its_first_middle_and_last_prompt_for_each_alternative(self):
        for d in ALTS:
            for picks, judged_ in ((LONG[:5], True), (LONG[-5:], True), (LONG[20:26], False),
                                   (LONG[:3] + LONG[-3:], False)):
                run = IRun()
                for p in picks:
                    for b in (0, 2, 5):
                        run.drop(N[d], b, p)
                _, by, _, _ = judged(run)
                self.assertEqual(by[CH(d, "long")]["est"]["judged"], judged_, (d, picks))
                self.assertEqual(by[CH(d, "all")]["est"]["judged"], True, (d, picks))
                for o in ALTS:
                    if o != d:
                        self.assertTrue(by[CH(o, "long")]["est"]["judged"], (d, o))

    def test_a_window_comparison_needs_20_prompts(self):
        for n, judged_ in ((20, True), (19, False)):
            reach = set(LONG[:n])
            run = IRun(length=lambda arm, p: 2048 if p in reach else 300)
            _, by, _, _ = judged(run)
            for d in DEPTHS:
                for w in (2, 3):
                    self.assertEqual(by[W(d, w)]["est"]["judged"], judged_, (n, d, w))
                    self.assertEqual(len(by[W(d, w)]["est"]["docs"]), n, (n, d, w))
        # a pair counts only when both responses reach the window
        reach = set(LONG[:25])
        run = IRun(length=lambda arm, p: 2048 if (p in reach and (arm != BASE or p != LONG[3])) else 1100)
        _, by, _, _ = judged(run)
        self.assertEqual(len(by[W(3, 3)]["est"]["docs"]), 24)
        self.assertEqual(len(by[W(3, 2)]["est"]["docs"]), 100)

    def test_a_short_or_unended_request_leaves_its_prompt_out_of_every_comparison(self):
        for arm in (N1, N4):
            for kw in ({"predicted_n": 31}, {"finish_reason": "abort"}):
                run = IRun()
                p = LONG[10]
                run.set_row(arm, 2, p, **kw)
                _, by, _, _ = judged(run)
                for key in (KN, PC(1), PC(3), CH(1, "all"), CH(4, "long"), W(2, 2)):
                    self.assertIn(p, by[key]["est"]["gone"], (arm, kw, key))

    def test_two_depth_2_arms_2_percent_apart_fail_the_known_negative_and_withhold_every_other_verdict(self):
        for x in (1.02, 0.98):
            run = IRun(shift={NOSTREAM: LOG(x)})
            _, by, kn, _ = judged(run)
            self.assertEqual(kn, "fails", x)
            self.assertEqual(by[KN]["verdict"], "not within 0.99 to 1.01")
            for k, c in by.items():
                if k != KN:
                    self.assertFalse(c["judged"], k)
                    self.assertIn("the known negative fails", c["why"], k)
        # 0.5 % apart holds
        run = IRun(shift={NOSTREAM: LOG(1.005)})
        self.assertEqual(judged(run)[2], "holds")

    def test_an_arm_failing_the_crash_rule_leaves_its_comparisons_not_judged(self):
        for arm in (N2, NOSTREAM):
            _, by, kn, _ = judged(IRun(), failing={arm})
            self.assertEqual(kn, "not judged", arm)
            self.assertIn(f"{arm} failing the crash rule", by[KN]["why"])
            self.assertFalse(by[PC(1)]["judged"])
        for d in (1, 3, 4):
            _, by, kn, _ = judged(IRun(), failing={N[d]})
            self.assertEqual(kn, "holds", d)
            for k, c in by.items():
                self.assertEqual(c["judged"], N[d] not in c["arms"], (d, k))

    def test_a_late_end_moves_the_window_and_is_counted(self):
        run = IRun(late={(N4, 1): 5, (N2, 1): 3, (BASE, 2): 1})
        rc, text = run.report()
        reached = sum(1 for p in ORDER if run.length(BASE, p) >= 1024) * BLOCKS
        self.assertIn(f"- {N4}: window ends placed more than 4 tokens past the window's last token: window 1 "
                      f"{reached} of {reached}, window 2 0 of {reached}", text)
        self.assertIn(f"- {N2}: window ends placed more than 2 tokens past the window's last token: window 1 "
                      f"{reached} of {reached}, window 2 0 of {reached}", text)
        self.assertIn(f"- {N3}: window ends placed more than 3 tokens past the window's last token: window 1 0 of "
                      f"{reached}, window 2 0 of {reached}", text)
        self.assertIn(f"- {BASE}: window ends placed more than 0 tokens past the window's last token: window 1 0 of "
                      f"{reached}, window 2 {reached} of {reached}", text)


def m_shift_to_base(arm: str) -> float:
    """A window-1 term that puts `arm` at the baseline's mean rate over prompts (Phase M's)."""
    return st.mean(m_mean(BASE, p) - m_mean(arm, p) for p in ORDER)


class TheRequestsThatCount(unittest.TestCase):
    def test_a_stream_that_breaks_the_rules_or_was_not_answered_does_not_count(self):
        p = LONG[7]
        for arm, kw, why in (
                (N2, {"stream": {"answered": False, "error": "the connection closed", "problems": []}},
                 "its stream was not answered"),
                (BASE, {"stream_ok": False}, "its stream breaks the registration's rules"),
                (N1, {"streamed": False}, "a request of a streamed arm that was not streamed"),
                (N4, {"streamed": False}, "a request of a streamed arm that was not streamed"),
                (NOSTREAM, {"streamed": True}, "a request of the non-streamed arm that was streamed"),
                (N3, {"timings": {"predicted_n": 1, "predicted_ms": 1.0}}, "its final timings are not its stream's"),
                (BASE, {"steps_end": True}, "its steps do not end at its final timings")):
            run = IRun()
            r = run.set_row(arm, 1, p)
            if "stream" in kw:
                r["stream"].update(kw["stream"])
            elif kw == {"stream_ok": False}:
                r["stream"]["problems"] = ["chunk 3 carries no timings"]
            elif "steps_end" in kw:
                r["stream"]["steps"][-1][1] += 5.0
            else:
                r.update(kw)
            data = run.data()
            a = next(x for x in data["attempts"] if (x["arm"], x["block"], x["tag"]) == (arm, 1, p))
            self.assertFalse(a["ok"], arm)
            self.assertIn(why, a["why"], arm)
            self.assertNotIn((arm, 1, p), IR.table(data["attempts"]))
            # and it is sent again in the retry round
            self.assertIn((arm, 1, [p]), IR.retries(run.dir, 1))

    def test_a_server_not_the_registered_one_does_not_count(self):
        for arm in I_ARMS:
            for fix, why in (
                    (lambda srv: srv["server_identity"].update(commit=BUILDS["stock"]["version_commit"]),
                     "its server log names commit"),
                    (lambda srv: srv["server_lib_sha256"].update({"libllama.so": "0" * 64}),
                     "its shared libraries are not the pr33778 build's record's"),
                    (lambda srv: srv["argv"].__setitem__(-1, "x"), "its argv differs from the registration"),
                    (lambda srv: srv.update(cpus_allowed="0-31"), "its server ran on vCPUs 0-31")):
                run = IRun()
                srv = run.recs[("sq1", arm, 2)]["servers"][0]
                srv["argv"] = list(srv["argv"])
                fix(srv)
                data = run.data()
                mine = [a for a in data["attempts"] if (a["arm"], a["block"]) == (arm, 2)]
                self.assertEqual(len(mine), 100, (arm, why))
                self.assertTrue(all(not a["ok"] and why in a["why"] for a in mine), (arm, why, mine[50]["why"]))
                others = [a for a in data["attempts"] if (a["arm"], a["block"]) != (arm, 2)]
                self.assertTrue(all(a["ok"] for a in others), (arm, why))

    def test_a_server_whose_log_names_another_file_does_not_count_and_withholds_every_verdict(self):
        """Every arm, at a middle block: the model it loads, or its MTP draft context, another file;
        a baseline creating a draft context; and a server whose log names no file at all."""
        for arm in I_ARMS:
            mtp = D.is_mtp(arm)
            cases = [({"model_path": OTHER_FILE}, f"its server log names the model {OTHER_FILE!r}, not the new file",
                      f"its server log names the model {OTHER_FILE!r}, not the new file")]
            if mtp:
                cases += [({"mtp_draft_model": OTHER_FILE}, "its log creates the MTP draft context against",
                           f"its server log names its MTP draft context {OTHER_FILE!r}, not the new file"),
                          ({"mtp_draft_model": None}, "its log creates the MTP draft context against None", None)]
            else:
                cases += [({"mtp_draft_model": NEW_FILE}, "a baseline whose log creates an MTP draft context", None)]
            for ident, why, gate in cases:
                with self.subTest(arm=arm, ident=ident):
                    run = IRun()
                    run.recs[("sq1", arm, 3)]["servers"][0]["server_identity"].update(ident)
                    data = run.data()
                    mine = [a for a in data["attempts"] if (a["arm"], a["block"]) == (arm, 3)]
                    self.assertTrue(all(not a["ok"] and why in a["why"] for a in mine), (why, mine[0]["why"]))
                    self.assertTrue(all(a["ok"] for a in data["attempts"] if (a["arm"], a["block"]) != (arm, 3)))
                    rc, text = run.report()
                    if gate:
                        self.assertEqual(rc, 1)
                        self.assertIn(f"No verdicts: sq1 {arm} rep3 instance 1: {gate}", text)
                        self.assertIn(f"sq1 {arm} rep3 instance 1: {gate}", data["material"][0])
                    else:
                        self.assertEqual(data["material"], [])
        # a server that answered nothing and names another file withholds the verdicts too
        run = IRun()
        idle = run.server(N3, 2)
        idle["server_identity"]["model_path"] = OTHER_FILE
        run.recs[("sq1", N3, 4)]["servers"].append(idle)
        rc, text = run.report()
        self.assertEqual(rc, 1)
        self.assertIn(f"sq1 {N3} rep4 instance 2: its server log names the model {OTHER_FILE!r}, not the new file",
                      text)

    def test_a_row_with_a_degrade_line_or_no_tokens_does_not_count(self):
        p = ORDER[50]
        for arm in I_ARMS:
            for kw, why in (({"degrade_lines": 1}, "a `Drafts may degrade` line inside it"),
                            ({"degrade_lines": None}, "its part of the server log was not read"),
                            ({"predicted_n": 0}, "a request with no tokens or no decode time"),
                            ({"predicted_ms": 0}, "a request with no tokens or no decode time")):
                run = IRun()
                run.set_row(arm, 1, p, **kw)
                data = run.data()
                a = next(x for x in data["attempts"] if (x["arm"], x["block"], x["tag"]) == (arm, 1, p))
                self.assertFalse(a["ok"], (arm, kw))
                self.assertIn(why, a["why"], (arm, kw))
                self.assertEqual(sum(not x["ok"] for x in data["attempts"]), 1, (arm, kw))

    def test_the_windows_are_placed_again_from_the_steps(self):
        run = IRun()
        r = run.set_row(N4, 0, LONG[0])
        r["stream"]["windows"] = []                        # what the runner recorded is not read
        gd, by, _, _ = judged(run)
        self.assertTrue(gd.window(N4, 0, LONG[0], 3)["placed"])


# ---- the decision: comparisons set by hand -------------------------------------------
SHOWN_EST = (LOG(0.95), -0.07, LOG(0.97))          # depth 2 more than 2 % slower than the alternative
NOT_SHOWN = (LOG(0.99), -0.03, LOG(1.01))
NOT_ELIGIBLE = (LOG(1.01), LOG(1.005), LOG(1.02))
NOT_FASTER = (0.0, -0.01, 0.01)


def fake_comps(est=None, failing=frozenset(), gated=False):
    comps = IR.comparisons(IR.Data({}, set(), ORDER), LONG)
    base = {KN: (0.0, -0.003, 0.003), **{PC(n): (LOG(1.3), LOG(1.25), LOG(1.35)) for n in DEPTHS},
            **{CH(d, s): NOT_SHOWN for d in ALTS for s in SETS}}
    base.update(est or {})
    for c in comps:
        v = base.get((c["family"], c["key"]), (0.0, -0.01, 0.01))
        if v is None:
            c["est"].update(judged=False, m=None, lo=None, hi=None, docs=ORDER[:80], gone=[], short=ORDER[80:])
        else:
            c["est"].update(m=v[0], lo=v[1], hi=v[2], judged=True, docs=list(ORDER), gone=[], short=[], df=50.0)
    kn = IR.judge(comps, set(failing), gated)
    return comps, kn


def decide(est=None, failing=frozenset(), gated=False):
    comps, kn = fake_comps(est, failing, gated)
    return IR.decision(comps, set(failing), gated, kn)


def passes(d, m_all=LOG(0.95), m_long=LOG(0.95)):
    """Depth 2 shown more than 2 % slower than depth d on both sets, at the given estimates of depth 2
    over depth d."""
    return {CH(d, "all"): (m_all, m_all - 0.02, LOG(0.979)), CH(d, "long"): (m_long, m_long - 0.02, LOG(0.979))}


Q1_NONE = ("Question 1: depth 2 was not shown more than 2 % slower than depth 1, 3 or 4 on either set with responses "
           "of up to 2,048 tokens, so no alternative passes and depth 2 stays.")
SET_NAME = {"all": "the 100 prompts", "long": "the long set"}
OTHER = {"all": "long", "long": "all"}


def q1_one_set(*pairs) -> str:
    """The README's question 1 when depth 2 was shown slower than alternatives on one set each."""
    return ("Question 1: depth 2 was shown more than 2 % slower than " + "; and than ".join(
        f"depth {d} on {SET_NAME[s]} but not on {SET_NAME[OTHER[s]]}" for d, s in pairs)
        + ", with responses of up to 2,048 tokens; no alternative was shown so on both sets, so none passes and depth 2 "
          "stays.")
DEPTH1_FILE = ("Depth 1 runs on the old file, as Phase M decided for the depth-1 settings, since the new head was "
               "shown slower there; this run does not measure the old file.")


class TheIDecision(unittest.TestCase):
    """The registered decision, one case per branch, with its defaults and the README's words."""

    def test_no_alternative_passing_keeps_depth_2(self):
        d = decide()
        self.assertEqual((d["taken"], d["setting"], d["file"]), (True, 2, "new"))
        self.assertEqual(d["readme"], [Q1_NONE, "Depth 2: the depth question 1 gives, and it is eligible."])

    def test_one_alternative_passing_on_both_sets_is_chosen(self):
        for alt in ALTS:
            with self.subTest(alt=alt):
                d = decide(passes(alt))
                self.assertEqual((d["setting"], d["file"]), (alt, "old" if alt == 1 else "new"))
                want = [f"Question 1: depth 2 was shown more than 2 % slower than depth {alt} on both sets with "
                        f"responses of up to 2,048 tokens, so depth {alt} passes and is the depth question 1 gives.",
                        f"Depth {alt}: the depth question 1 gives, and it is eligible."]
                self.assertEqual(d["readme"], want + ([DEPTH1_FILE] if alt == 1 else []))

    def test_an_alternative_shown_on_one_set_only_does_not_pass(self):
        for alt in ALTS:
            for s in SETS:
                with self.subTest(alt=alt, set=s):
                    d = decide({CH(alt, s): SHOWN_EST})
                    self.assertEqual((d["setting"], d["readme"][0]), (2, q1_one_set((alt, s))))
                    self.assertEqual(d["q1"]["passing"], [])
        # one alternative shown on each set is not one shown on both
        for a, b in ((1, 3), (3, 4), (4, 1)):
            d = decide({CH(a, "all"): SHOWN_EST, CH(b, "long"): SHOWN_EST})
            self.assertEqual(d["setting"], 2, (a, b))
            self.assertEqual(d["readme"][0], q1_one_set(*sorted([(a, "all"), (b, "long")])))

    def test_an_alternative_not_judged_on_a_set_or_failing_does_not_pass(self):
        for alt in ALTS:
            for s in SETS:
                d = decide({**passes(alt), CH(alt, s): None})
                self.assertEqual(d["setting"], 2, (alt, s))
                self.assertIn(f"Not judged, and read as not passing: depth 2 against depth {alt} on "
                              f"{'the 100 prompts' if s == 'all' else 'the long set'} (80 prompts kept", d["readme"][0])
                self.assertTrue(d["readme"][0].startswith(q1_one_set((alt, OTHER[s]))), d["readme"][0])
            d = decide(passes(alt), failing={N[alt]})
            self.assertEqual(d["setting"], 2, alt)
            self.assertIn(f"({N[alt]} failing the crash rule)", d["readme"][0])

    def test_among_two_passing_the_reference_is_the_higher_of_the_smaller_estimates(self):
        # depth 3 at 1.06 and 1.05 (its smaller 1.05), depth 4 at 1.10 and 1.02 (its smaller 1.02): the reference
        # is depth 3; depth 4's 1.10 on the 100 prompts alone, or its larger estimate, would make it depth 4
        est = {**passes(3, -LOG(1.06), -LOG(1.05)), **passes(4, -LOG(1.10), -LOG(1.02))}
        for e in (est, {**passes(3, -LOG(1.05), -LOG(1.06)), **passes(4, -LOG(1.02), -LOG(1.10))}):
            d = decide(e)
            self.assertEqual((d["setting"], d["q1"]["ref"], d["q1"]["passing"]), (3, 3, [3, 4]))
            self.assertAlmostEqual(d["q1"]["worst"][4], 1.02)
            self.assertEqual(d["readme"][0], (
                "Question 1: depth 2 was shown more than 2 % slower than depths 3 and 4 on both sets with responses of "
                "up to 2,048 tokens. Among them the choice is Phase A's on point estimates: each taken at its smaller "
                "estimate over the two sets (depth 3 1.0500, depth 4 1.0200), the reference depth 3, and depth 3 the "
                "smallest depth at least 0.98 of it. This choice among alternatives that pass is not tested."))

    def test_the_reference_moves_the_choice(self):
        # depth 1 at 1.15 and 1.03, depth 4 at 1.10 and 1.06: the reference is depth 4, and depth 1, at 1.03,
        # is more than 2 % below its 1.06; taking the larger estimate, or the 100 prompts alone, would make depth 1
        # the reference and the choice
        d = decide({**passes(1, -LOG(1.15), -LOG(1.03)), **passes(4, -LOG(1.10), -LOG(1.06))})
        self.assertEqual((d["setting"], d["q1"]["ref"], d["q1"]["chosen"]), (4, 4, 4))
        self.assertIn("(depth 1 1.0300, depth 4 1.0600), the reference depth 4, and depth 4 the smallest depth at "
                      "least 0.98 of it.", d["readme"][0])

    def test_among_two_passing_the_smallest_within_2_percent_of_the_reference(self):
        # depth 4 the reference at 1.07; depth 3 at 0.981 of it is chosen, at 0.979 of it not; and depth 1 the same
        for small in (1, 3):
            for frac, want in ((0.981, small), (0.979, 4)):
                x = 1.07 * frac
                with self.subTest(small=small, frac=frac):
                    d = decide({**passes(small, -LOG(x), -LOG(x)), **passes(4, -LOG(1.07), -LOG(1.08))})
                    self.assertEqual((d["setting"], d["q1"]["ref"]), (want, 4))
        # three passing: the smallest of those near the reference
        d = decide({**passes(1, -LOG(1.06), -LOG(1.06)), **passes(3, -LOG(1.05), -LOG(1.07)),
                    **passes(4, -LOG(1.07), -LOG(1.07))})
        self.assertEqual((d["setting"], d["q1"]["passing"]), (1, [1, 3, 4]))
        self.assertEqual(d["readme"][-1], DEPTH1_FILE)

    def test_a_chosen_depth_not_eligible_falls_to_depth_2_then_the_smallest_eligible(self):
        d = decide({**passes(3), PC(3): NOT_ELIGIBLE})
        self.assertEqual((d["setting"], d["file"]), (2, "new"))
        self.assertEqual(d["readme"][0], "Question 1: depth 2 was shown more than 2 % slower than depth 3 on both sets "
                                         "with responses of up to 2,048 tokens, so depth 3 passes and is the depth "
                                         "question 1 gives.")
        self.assertEqual(d["readme"][1], f"Depth 2: depth 3, which question 1 gives, is not eligible ({N3}'s lower "
                                         f"bound against the baseline, 1.0050, is not above 1.01), and depth 2 is.")
        d = decide({**passes(4), PC(4): NOT_ELIGIBLE, PC(2): NOT_ELIGIBLE})
        self.assertEqual((d["setting"], d["file"]), (1, "old"))
        self.assertEqual(d["readme"][1:], [
            f"Depth 1: depth 4, which question 1 gives, is not eligible ({N4}'s lower bound against the baseline, "
            f"1.0050, is not above 1.01), nor is depth 2 ({N2}'s lower bound against the baseline, 1.0050, is not "
            f"above 1.01); depth 1 is the smallest eligible depth.", DEPTH1_FILE])
        d = decide({PC(2): NOT_ELIGIBLE, PC(1): NOT_ELIGIBLE})
        self.assertEqual((d["setting"], d["file"]), (3, "new"))
        self.assertEqual(d["readme"][1], f"Depth 3: depth 2, which question 1 gives, is not eligible ({N2}'s lower "
                                         f"bound against the baseline, 1.0050, is not above 1.01); depth 3 is the "
                                         f"smallest eligible depth.")
        d = decide({PC(n): NOT_ELIGIBLE for n in DEPTHS})
        self.assertEqual((d["taken"], d["setting"], d["file"]), (True, 0, None))
        self.assertEqual(d["readme"][1], "No speculation: MTP was not shown more than 1 % faster at any depth on these "
                                         "prompts, with responses of up to 2,048 tokens, on this host.")
        # a depth not judged, or whose arm fails, is not eligible
        d = decide({**passes(3), PC(3): None})
        self.assertEqual(d["setting"], 2)
        self.assertIn(f"({N3} against the baseline was not judged (80 prompts kept", d["readme"][1])
        d = decide({PC(2): NOT_ELIGIBLE}, failing={N1})
        self.assertEqual(d["setting"], 3)
        d = decide({PC(2): NOT_ELIGIBLE, PC(3): NOT_ELIGIBLE, PC(4): NOT_ELIGIBLE}, failing={N1})
        self.assertEqual(d["setting"], 0)
        self.assertEqual(d["readme"][1], "No speculation: MTP was not shown more than 1 % faster at any depth on these "
                                         f"prompts, with responses of up to 2,048 tokens, on this host; {N1} failed "
                                         f"the crash rule.")

    def test_no_decision_keeps_phase_ms_setting(self):
        for est, failing, gated, why in (
                ({}, (), True, "no verdicts in this run"),
                ({KN: (LOG(1.02), LOG(1.015), LOG(1.025))}, (), False, "the known negative fails"),
                ({KN: (LOG(0.98), LOG(0.975), LOG(0.985))}, (), False, "the known negative fails"),
                ({KN: None}, (), False, "the known negative is not judged"),
                ({PC(n): NOT_FASTER for n in DEPTHS}, (), False,
                 "no streamed MTP arm is shown faster than no speculation over whole responses"),
                ({**passes(3)}, (N1,), True, "no verdicts in this run")):
            d = decide(est, set(failing), gated)
            self.assertFalse(d["taken"], why)
            self.assertEqual(d["why"], why)
            self.assertIsNone(d["setting"], why)
            self.assertEqual(d["readme"], [f"No decision was taken ({why}): Phase M's setting, the new file at depth "
                                           f"2, stays."])
        # one depth shown faster is enough to decide, at each depth
        for n in DEPTHS:
            d = decide({PC(k): NOT_FASTER for k in DEPTHS if k != n})
            self.assertTrue(d["taken"], n)

    def test_a_depth_2_arm_failing_the_crash_rule_runs_later_phases_without_speculation(self):
        # each depth-2 arm, alone or with the other, is one that sends later phases without speculation: read
        # first, so that this test, not the decision's own assert on the setting, meets an arm left out
        self.assertEqual([IR.depth_2_failing({a}) for a in (N2, NOSTREAM)], [[N2], [NOSTREAM]])
        self.assertEqual(IR.depth_2_failing({N2, NOSTREAM, BASE}), [N2, NOSTREAM])
        for arm in (N2, NOSTREAM):
            for gated in (False, True):
                d = decide({}, {arm}, gated)
                self.assertEqual((d["taken"], d["setting"]), (False, 0), (arm, gated))
                why = "no verdicts in this run" if gated else "the known negative is not judged"
                self.assertEqual(d["readme"], [f"Later phases run without speculation until a registered rerun: {arm} "
                                               f"failed the crash rule in Phase I, and no decision was taken ({why})."])

    def test_question_1_has_no_outcome_without_verdicts(self):
        """Depths 3 and 4 about 10 % faster than depth 2 at every prompt, so that both would pass: with a gate
        refusing, or the known negative failing, the section says only that question 1 is not judged."""
        fast = {N3: LOG(1.10) + m_shift_to(N3, N2), N4: LOG(1.11) + m_shift_to(N4, N2)}
        run = IRun(shift=fast)
        rc, text = run.report()
        self.assertIn("- passing: depths 3 and 4;", text)          # the input passes when judged
        gated = IRun(shift=fast)
        (gated.dir / "RUN_COMPLETE").unlink()
        for why, run in (("no verdicts in this run", gated),
                         ("the known negative fails", IRun(shift={**fast, NOSTREAM: LOG(1.03)}))):
            rc, text = run.report()
            sec = text[text.index("## Question 1"):text.index("## Decision")]
            self.assertEqual(sec, f"## Question 1\n- not judged: {why}\n\n", why)
        # judged, a comparison not judged says why
        run = IRun(shift=fast)
        for p in LONG[:6]:
            for b in (0, 2, 5):
                run.drop(N3, b, p)
        rc, text = run.report()
        self.assertEqual(rc, 0, text)
        self.assertIn("- depth 3: the 100 prompts shown (depth 3 over depth 2 1.", text)
        self.assertIn("; the long set not judged (45 prompts kept (0 left out, 6 short of 4 blocks or of the pairs it "
                      "needs)); does not pass\n", text)
        self.assertNotIn("not shown (depth 3 over depth 2", text)

    def test_the_report_prints_the_decision_and_question_1(self):
        run = IRun()
        rc, text = run.report()
        self.assertEqual(rc, 0, text)
        self.assertIn("- no alternative passes: depth 2\n", text)
        self.assertIn("- later phases: the #33778 build, the new file at depth 2; the setting applies to one request at "
                      "a time, with thinking on, on prompts below 65,536 tokens; responses past 2,048 tokens were not "
                      "measured\n", text)
        self.assertIn(f"- the README says: {Q1_NONE}\n", text)
        self.assertIn("- requests of 65,536 tokens or more, and phases with thinking off or requests in flight, keep what "
                      "Phase M decided for them, the old file at depth 1; this run changes nothing there; questions 2 "
                      "and 3 change nothing\n", text)
        # depth 3 faster than depth 2 by 10 % over the 100 prompts: it passes and is the setting
        run = IRun(shift={N3: LOG(1.10) + m_shift_to(N3, N2)})
        rc, text = run.report()
        self.assertEqual(rc, 0, text)
        self.assertIn("- depth 3: the 100 prompts shown (depth 3 over depth 2 1.", text)
        self.assertIn("; the long set shown (depth 3 over depth 2 1.", text)
        self.assertIn("- passing: depth 3; the reference depth 3; chosen depth 3 (the choice among alternatives that "
                      "pass is not tested)\n", text)
        self.assertIn("- later phases: the #33778 build, the new file at depth 3;", text)
        self.assertIn("- the README says: Depth 3: the depth question 1 gives, and it is eligible.\n", text)
        # depth 1 faster: the old file
        run = IRun(shift={N1: LOG(1.10) + m_shift_to(N1, N2)})
        rc, text = run.report()
        self.assertIn("- later phases: the #33778 build, the old file at depth 1;", text)
        self.assertIn(f"- the README says: {DEPTH1_FILE}\n", text)
        # a failing known negative: no decision
        run = IRun(shift={NOSTREAM: LOG(1.03)})
        rc, text = run.report()
        self.assertIn("- no decision (the known negative fails): Phase M's setting, the new file at depth 2, stays\n",
                      text)


def m_shift_to(arm: str, ref: str) -> float:
    """A term that puts `arm` at `ref`'s mean rate over prompts, on every window (Phase M's)."""
    return st.mean(m_mean(ref, p) - m_mean(arm, p) for p in ORDER)


class TheIScoring(unittest.TestCase):
    def scored(self, est=None, failing=frozenset(), gated=False, material=()):
        comps, kn = fake_comps(est, failing, gated)
        return list(dict(IR.predictions(comps, set(failing), gated, kn, list(material))).values())

    # every prediction hit: the registered point estimates, no alternative passing, every window 1.00,
    # Phase M's window-1 ratios and verdicts
    HIT = {**{PC(n): (LOG(x), LOG(x) - 0.03, LOG(x) + 0.03) for n, x in ((1, 1.22), (2, 1.30), (3, 1.35), (4, 1.36))},
           CH(1, "all"): (LOG(1.10), LOG(1.08), LOG(1.12)), CH(3, "all"): (LOG(0.985), LOG(0.97), LOG(1.0)),
           CH(4, "all"): (LOG(0.985), LOG(0.97), LOG(1.0)), CH(1, "long"): (LOG(1.05), LOG(1.03), LOG(1.07)),
           CH(3, "long"): (LOG(1.005), LOG(0.99), LOG(1.02)), CH(4, "long"): (LOG(1.01), LOG(0.99), LOG(1.03)),
           **{W(n, w): (LOG(1.0), LOG(0.98), LOG(1.02)) for n in DEPTHS for w in (2, 3)},
           **{MV(k, n): (LOG(x), LOG(x) - 0.03, LOG(x) + 0.03) for k in ("faster", "eligible")
              for n, x in ((1, 1.28), (2, 1.43), (3, 1.45), (4, 1.44))},
           MV("slower", 1): (LOG(0.88), LOG(0.86), LOG(0.90)), MV("slower", 2): (LOG(0.99), LOG(0.97), LOG(1.01)),
           MV("slower", 4): (LOG(0.99), LOG(0.97), LOG(1.01)),
           **{MD(n): (0.0, -0.005, 0.005) for n in DEPTHS}}

    def test_every_prediction_hit(self):
        out = self.scored(self.HIT)
        self.assertEqual([v.split(" (")[0] for v in out], ["hit"] * 6, out)

    def test_each_prediction_missed_alone(self):
        for change, i in (({PC(3): (LOG(1.35), LOG(1.005), LOG(1.4))}, 1),       # depth 3 not eligible
                          ({PC(4): (LOG(1.35), -0.01, LOG(1.4))}, 1),             # depth 4 not faster
                          ({PC(1): (LOG(1.30), LOG(1.25), LOG(1.35))}, 2),        # rounds to 1.30, above 1.28
                          ({PC(2): (LOG(1.244), LOG(1.2), LOG(1.3))}, 2),         # rounds to 1.24, below 1.25
                          ({CH(1, "all"): (LOG(1.13), LOG(1.1), LOG(1.16))}, 2),
                          ({CH(4, "long"): (LOG(1.04), LOG(1.02), LOG(1.06))}, 2),
                          ({CH(3, "all"): (LOG(0.985), LOG(0.97), LOG(0.979))}, 3),  # shown on one set
                          ({CH(1, "long"): (LOG(1.05), LOG(1.03), LOG(0.979))}, 3),
                          ({W(4, 3): (LOG(0.98), LOG(0.97), LOG(0.99))}, 4),      # rounds to 0.98
                          ({W(1, 2): (LOG(1.02), LOG(1.01), LOG(1.03))}, 4),      # rounds to 1.02
                          ({MD(3): (0.03, 0.01, 0.05)}, 5),                       # window 1 differs from Phase M
                          ({MV("slower", 4): (LOG(0.95), LOG(0.93), LOG(0.97))}, 5),  # depth 4 now slower
                          ({MV("slower", 1): (LOG(0.97), LOG(0.95), LOG(0.99))}, 5),  # depth 1 no longer shown
                          # recurs, rounds to 1.41 (faster and eligible are one estimate)
                          ({MV("faster", 2): (LOG(1.41), LOG(1.37), LOG(1.45)),
                            MV("eligible", 2): (LOG(1.41), LOG(1.37), LOG(1.45))}, 5)):
            with self.subTest(change=change):
                out = self.scored({**self.HIT, **change})
                self.assertTrue(out[i].startswith("miss"), (change, out[i]))
                self.assertTrue(all(v.startswith("hit") for j, v in enumerate(out) if j != i), (change, out))
        # a change shown in a window does not miss prediction 5, which scores the point estimates
        out = self.scored({**self.HIT, W(2, 3): (LOG(0.995), LOG(0.991), LOG(0.999))})
        self.assertTrue(out[4].startswith("hit"), out[4])

    def test_a_run_without_verdicts_scores_prediction_1_alone(self):
        out = self.scored(self.HIT, gated=True)
        self.assertTrue(out[0].startswith("hit"), out[0])
        self.assertTrue(all(v == "not scored: no verdicts in this run" for v in out[1:]), out)
        out = self.scored(gated=True, material=["x"])
        self.assertEqual(out[0], "not scored: no verdicts in this run, and the run's prompt file, build or model file "
                                 "is not the registered one")
        out = self.scored({KN: None}, gated=True)
        self.assertEqual(out[0], "not scored: the known negative is not judged")
        for arm in (N2, NOSTREAM):
            out = self.scored(gated=True, failing={arm})
            self.assertTrue(out[0].startswith("not scored"), (arm, out))
        self.assertTrue(self.scored(gated=True, failing={N1})[0].startswith("hit"))

    def test_a_failed_known_negative_scores_prediction_1_alone_as_a_miss(self):
        out = self.scored({**self.HIT, KN: (LOG(1.02), LOG(1.015), LOG(1.025))})
        self.assertTrue(out[0].startswith("miss"))
        self.assertTrue(all(v.startswith("not scored: the known negative fails") for v in out[1:]), out)

    def test_a_prediction_with_an_arm_failing_or_a_comparison_not_judged_is_not_scored(self):
        for arm, idx in ((N1, (1, 2, 3, 4, 5)), (N3, (1, 2, 3, 4, 5)), (N4, (1, 2, 3, 4, 5))):
            out = self.scored(self.HIT, {arm})
            for i in idx:
                self.assertEqual(out[i], "not scored: an arm failing the crash rule", (arm, i))
        out = self.scored({**self.HIT, W(3, 3): None})
        self.assertTrue(out[4].startswith("not scored"), out[4])
        self.assertTrue(all(out[i].startswith("hit") for i in (1, 2, 3, 5)), out)
        out = self.scored({**self.HIT, CH(4, "long"): None})
        self.assertTrue(out[2].startswith("not scored") and out[3].startswith("not scored"), out)

    def test_the_numbers_are_the_revisions(self):
        r = IR.registered_ranges()
        sec = TH.HB.joined(revision_text())
        self.assertIn("over the baseline, depth 1 1.17 to 1.28, depth 2 1.25 to 1.43, depth 3 1.28 to 1.45, depth 4 1.29 "
                      "to 1.44; depth 2 over depth 1, 3 and 4, 1.07 to 1.12, 0.98 to 0.99, 0.97 to 1.00 over the 100 "
                      "prompts and 1.02 to 1.08, 1.00 to 1.01, 1.00 to 1.03 over the long set", sec)
        self.assertEqual(r[3], {PC(1): (1.17, 1.28), PC(2): (1.25, 1.43), PC(3): (1.28, 1.45), PC(4): (1.29, 1.44),
                                CH(1, "all"): (1.07, 1.12), CH(3, "all"): (0.98, 0.99), CH(4, "all"): (0.97, 1.00),
                                CH(1, "long"): (1.02, 1.08), CH(3, "long"): (1.00, 1.01), CH(4, "long"): (1.00, 1.03)})
        self.assertIs(r[4], True)
        self.assertEqual(r[5], (0.99, 1.01))
        self.assertEqual(r[6], {1: 1.28, 2: 1.43, 3: 1.45, 4: 1.44})
        # read from the revision alone: without it, nothing is read
        with mock.patch.object(IR, "revision", lambda: ""):
            self.assertEqual(IR.registered_ranges(), {})
            out = self.scored(self.HIT)
        self.assertTrue(all(v.startswith("not scored: the registration's") for v in out[2:]), out)


class TheICrashRule(unittest.TestCase):
    def test_each_mtp_arm_against_the_baseline(self):
        for bad in (NOSTREAM, N3):
            run = IRun()
            for b in range(BLOCKS):
                run.recs[("sq1", bad, b)]["crashed"] = [IRun.crash(ORDER[i], codes=(109, 13)) for i in range(4)]
            data = run.data()
            rule = IR.crash_rule(data["attempts"])
            self.assertEqual(set(rule), {N1, N2, N3, N4, NOSTREAM})
            for arm, r in rule.items():
                self.assertEqual((r["failing"], r["own"]), (arm == bad, 24 if arm == bad else 0), (bad, arm))
                self.assertEqual(r["against"], BASE)
            rc, text = run.report()
            self.assertIn(f"{bad} against {BASE}: 24 own crashes", text)
            if bad == NOSTREAM:
                self.assertIn("later phases run without speculation until a registered rerun", text)
            else:
                self.assertIn(f"not judged: {N3} failing the crash rule", text)
        # the baseline's crashes are each arm's reference
        run = IRun()
        for b in range(BLOCKS):
            run.recs[("sq1", BASE, b)]["crashed"] = [IRun.crash(ORDER[i], codes=(109, 13)) for i in range(4)]
        rule = IR.crash_rule(run.data()["attempts"])
        self.assertTrue(all(r["base"] == 24 and not r["failing"] for r in rule.values()))


def envsub(run: "IRun", a: str, b: str) -> None:
    f = run.dir / "env.txt"
    assert a in f.read_text(), a
    f.write_text(f.read_text().replace(a, b))


def retry_with(run: "IRun", **fields) -> None:
    """A retry round of spec-mtpe-n2-pr33778-mtp1207 at block 2 whose manifest or record differs."""
    run.drop(N2, 2, ORDER[5])
    rec = run.retry("retry", N2, 2, [ORDER[5]])
    if "block" in fields:
        rec["block"] = fields.pop("block")
    run.retry_fix[("retry", N2, 2)] = fields


class TheTokensSentOnce(unittest.TestCase):
    """A crash the runner moves back to a broken stream is that stream's one sending: the arm's
    prompt tokens, which weigh the crash rule, count every sending once, in every sequence that
    moves one and in those that must not."""

    CASES = {
        # name: (tags, rules, moved crashes, the conf's stream_begin)
        "a stream cut, then a dying server": (3, [(1, "stream_close_dying", {"at": 30, "die_after_s": 3})], 1, True),
        "an HTTP 500, then no status": (4, [(1, "status_500", {}), (2, "die_silent", {})], 1, True),
        "two error events, then no status": (5, [(1, "stream_error", {"at": 10}), (2, "stream_error", {"at": 10}),
                                                 (3, "die_silent", {})], 1, True),
        "two cut streams in a row": (4, [(1, "stream_close_dying", {"at": 30, "die_after_s": 3}),
                                         (2, "stream_close_dying", {"at": 30, "die_after_s": 3})], 2, True),
        # the broken request has no part of the log: nothing is moved, whatever follows
        "an HTTP 500 before any part, then no status": (4, [(1, "status_500_bare", {}), (2, "die_silent", {})], 0,
                                                        True),
        "the same without the status line before prefill": (4, [(1, "status_500_bare", {}), (2, "die_silent", {})],
                                                            0, False),
        "an HTTP 500 before any part, then a prefill crash": (4, [(1, "status_500_bare", {}),
                                                                  (2, "crash", {"n4": True})], 0, True),
        "the same, the crash with no status line": (4, [(1, "status_500_bare", {}), (2, "crash", {"n4": True})], 0,
                                                    False),
    }

    def test_each_sending_weighs_its_prompt_once(self):
        for name, (n, rules, n_moved, begin) in self.CASES.items():
            k = IKit(conf={"max_tokens": 60, "stream_begin": begin})
            tags = k.tags(n)
            k.set_conf(rules=[k.rule(tags[i], do, **kw) for i, do, kw in rules])
            p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
            self.assertIn(p.returncode, (0, 1), (name, p.stdout + p.stderr))
            rec = k.record(N2)
            moved = [c for c in rec["crashed"] if c.get("found_by")]
            self.assertEqual(len(moved), n_moved, (name, rec["crashed"]))
            self.assertEqual(sorted(x["tag"] for x in rec["rows"]), sorted(tags), name)
            # each row's part of the log is its own, or none
            for x in rec["rows"]:
                bare = any(True for i, do, _ in rules if do == "status_500_bare" and tags[i] == x["tag"]
                           and x["server_instance"] == 1)
                self.assertEqual(x["log_n_tokens"], None if bare else WORDS[x["tag"]], (name, x["tag"]))
            if name == "an HTTP 500, then no status":
                # an error as the first result: its part of the log has no prefill
                self.assertEqual((k.row(N2, tags[1])["batch_starts"], k.row(N2, tags[1])["checkpoints"]), ([], []))
                self.assertFalse(moved[0]["n4_checkpoint"])
            run = IRun()
            run.recs[("sq1", N2, 0)].update(rows=rec["rows"], crashed=rec["crashed"])
            data = run.data()
            mine = [a for a in data["attempts"] if (a["arm"], a["block"]) == (N2, 0)]
            # every request a server took, a row or a crash not moved, is one sending of its prompt
            want = (sum(WORDS[x["tag"]] for x in rec["rows"])
                    + sum(WORDS[c["tag"]] for c in rec["crashed"] if not c.get("found_by") and c.get("sent")))
            self.assertEqual(sum(a["tokens"] for a in mine), want, name)
            for a in mine:
                if a["crash"] is not None:
                    self.assertEqual(a["tokens"], 0 if a["crash"].get("found_by") else WORDS[a["tag"]], (name, a["tag"]))
            self.assertEqual(any("weighs no tokens of its own" in x for x in data["notes"]), bool(n_moved), name)

    def test_a_row_filled_with_its_prompts_count_has_one_note(self):
        k = IKit(conf={"max_tokens": 60})
        tags = k.tags(3)
        k.set_conf(rules=[k.rule(tags[1], "status_500_bare")])
        p = k.run(BENCH_ARMS=N2, BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        run = IRun()
        run.recs[("sq1", N2, 0)].update(rows=k.record(N2)["rows"], crashed=[])
        rc, text = run.report()
        where = f"sq1 {N2} rep0 {tags[1]} attempt 1"
        self.assertIn(f"- {where}: its row gives no prompt tokens; counted as the prompt's answered requests give "
                      f"them, {WORDS[tags[1]]}", text)
        self.assertNotIn(f"- {where}: its response gives no prompt tokens, so it weighs none", text)

    def test_a_moved_crash_whose_row_counts_nothing_is_weighed_as_any_crash(self):
        def att(answered, tokens, found_by=None):
            return {"round": "sq1", "arm": N2, "block": 0, "tag": ORDER[3], "attempt": 1, "instance": 1,
                    "answered": answered, "tokens": tokens,
                    "crash": None if answered else {"found_by": found_by}}
        for row_tokens, want in ((17, 0), (0, 17)):
            attempts = [att(True, row_tokens), att(False, 17, ORDER[4])]
            IR.sent_once(attempts, [])
            self.assertEqual(attempts[1]["tokens"], want, row_tokens)
        # a crash not moved keeps its count beside its row
        attempts = [att(True, 17), att(False, 17)]
        IR.sent_once(attempts, [])
        self.assertEqual(attempts[1]["tokens"], 17)


class TheICrashLines(unittest.TestCase):
    def test_a_crash_found_by_the_next_request_says_so(self):
        run = IRun()
        c = IRun.crash(ORDER[10])
        c["found_by"] = ORDER[11]
        run.recs[("sq1", N2, 1)]["crashed"] = [c, IRun.crash(ORDER[20])]
        rc, text = run.report()
        # the crash's line in the Crashes section (a note on its tokens, above it, starts the same way)
        line = next(x for x in text.splitlines() if x.startswith(f"- sq1 {N2} rep1 {ORDER[10]} attempt 1 instance "))
        self.assertIn(f"its server outlived the wait after this stream broke and refused or closed {ORDER[11]}, which was "
                      f"sent again", line)
        other = next(x for x in text.splitlines() if x.startswith(f"- sq1 {N2} rep1 {ORDER[20]} attempt 1 instance "))
        self.assertNotIn("outlived the wait", other)


class TheIGates(unittest.TestCase):
    def test_a_clean_run_has_none(self):
        run = IRun()
        self.assertEqual(IR.gates(run.save(), run.data()), [])
        # and with a retry round as the driver leaves it
        run = IRun()
        retry_with(run)
        self.assertEqual(IR.gates(run.save(), run.data()), [])

    def test_each_gate(self):
        rt = f"retry_{N2}_rep2"
        other_new = [{"path": NEW_DIR + AR.TARGET_NAME, "sha256": "0" * 64},
                     {"path": NEW_DIR + AR.TARGET_NAME.replace("-00001-", "-00002-"), "sha256": "1" * 64}]
        for fix, why in (
                (lambda r: (r.dir / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE"),
                (lambda r: r.man.update(max_tokens=512), "sq1 manifest max_tokens is 512"),
                (lambda r: r.man.update(stream=None), "sq1 manifest stream is None"),
                (lambda r: r.man.update(client_cpus=[0, 1]), "sq1 manifest client_cpus is [0, 1]"),
                (lambda r: r.man.update(arm_streamed={a: True for a in I_ARMS}), "sq1 manifest arm_streamed"),
                (lambda r: r.man.update(request_body={}), "sq1 manifest request_body"),
                (lambda r: r.man.update(schedule_seed=20261217), "sq1 manifest schedule_seed is 20261217"),
                (lambda r: r.man.update(repeats=4), "sq1 manifest repeats is 4"),
                (lambda r: r.man.update(model_suffix=None), "sq1 manifest model_suffix is None"),
                (lambda r: r.man.update(arm_target={**r.man["arm_target"], N3: OTHER_FILE}),
                 "sq1 manifest arm_target is"),
                (lambda r: r.man.update(alt_target=OTHER_FILE), f"sq1 alt_target is {OTHER_FILE!r}, not the registered "
                                                                f"{REG_NEW[0]}"),
                (lambda r: r.man.update(alt_target_files=other_new), "sq1 the new file's splits hash to"),
                (lambda r: r.man.update(target_files=[]), "sq1 target files hash to {}"),
                (lambda r: r.man.update(prompt_file_sha256="0" * 64), "ran the prompt file of sha256"),
                (lambda r: envsub(r, "run: i1", "run: m1"), "env.txt names run 'm1', not i1"),
                (lambda r: envsub(r, "positive control: pass", "positive control: refused"),
                 "env.txt records no passing control from a Phase I load pilot"),
                (lambda r: envsub(r, f"new model file: {REG_NEW[0]} sha256 {REG_NEW[1]}",
                                  f"new model file: {REG_NEW[0]} sha256 {'0' * 64}"),
                 "env.txt does not record both model files hashed against their registered sha256"),
                (lambda r: envsub(r, "model check: checked: 4 files, 3 distinct", "model check: checked: 3 files"),
                 "env.txt does not record both model files hashed against their registered sha256"),
                (lambda r: (r.dir / "sq1" / "HANG.json").write_text("{}"), "sq1 has HANG.json"),
                (lambda r: (r.dir / "sq1" / "DRIVER_GONE.json").write_text("{}"), "sq1 has DRIVER_GONE.json"),
                (lambda r: (r.dir / "OFFSETS_NOT_RESTORED").write_text("x\n"), "the run has OFFSETS_NOT_RESTORED"),
                (lambda r: (r.dir / "STOPPED.txt").write_text("x\n"), "the run has STOPPED.txt"),
                (lambda r: (r.dir / "gpu_state_after.txt").unlink(),
                 "the clock-state check at the end of the run is not recorded"),
                (lambda r: envsub(r, "pilot: 0 ", "pilot: load-i1 "), "env.txt does not record a run that is not a pilot"),
                (lambda r: envsub(r, f"git: {'ab' * 20}", f"git: {'cd' * 20}"),
                 f"env.txt's control was required at commit {'ab' * 20}, the run's {'cd' * 20}"),
                (lambda r: envsub(r, f"pilot commit {'ab' * 20}", f"pilot commit {'cd' * 20}"),
                 f"env.txt's control: the pilot ran on commit {'cd' * 20}"),
                (lambda r: envsub(r, "offsets_zeroed: yes", "offsets_zeroed: no"),
                 "env.txt does not record the offsets zeroed and every check of the card as the zeroed one"),
                (lambda r: envsub(r, "status: clean", "status: dirty"),
                 "env.txt does not record the #33778 clone at the record's tree with no file modified"),
                (lambda r: envsub(r, " 0 differences", " 1 differences"),
                 "env.txt does not record every file of both builds with its record's sha256"),
                (lambda r: r.man.update(request_limits={"all": 150}), "sq1 manifest request_limits is {'all': 150}"),
                (lambda r: retry_with(r, max_tokens=512), f"{rt} manifest max_tokens is 512"),
                (lambda r: retry_with(r, prompt_file_sha256="0" * 64), f"{rt} ran the prompt file of sha256"),
                (lambda r: retry_with(r, target_sha256="u"), f"{rt} hashed other model files than sq1 did"),
                (lambda r: retry_with(r, alt_target_files=other_new), f"{rt} the new file's splits hash to"),
                (lambda r: retry_with(r, offsets_zeroed="2000,9000"), f"{rt} ran against other zeroed clocks than sq1"),
                (lambda r: retry_with(r, block=3), f"{rt}/{N2}__rep0.json records block 3, not 2")):
            with self.subTest(why=why):
                run = IRun()
                fix(run)
                rc, text = run.report()
                self.assertEqual(rc, 1, why)
                self.assertIn("No verdicts:", text)
                self.assertIn(why, text)
                self.assertIn("1. the known negative holds", text)

    def test_the_model_files_are_material_for_prediction_1(self):
        for fix in (lambda r: r.man.update(alt_target_files=[]),
                    lambda r: envsub(r, "model check: checked: 4 files, 3 distinct", "model check: checked: 3 files"),
                    lambda r: r.recs[("sq1", N4, 2)]["servers"][0]["server_identity"].update(model_path=OTHER_FILE)):
            run = IRun()
            fix(run)
            rc, text = run.report()
            self.assertEqual(rc, 1)
            self.assertIn("- 1. the known negative holds: its 90 % interval within 0.99 to 1.01: not scored: no verdicts "
                          "in this run, and the run's prompt file, build or model file is not the registered one", text)
        run = IRun()
        envsub(run, "status: clean", "status: dirty")
        self.assertIn("- 1. the known negative holds: its 90 % interval within 0.99 to 1.01: not scored", run.report()[1])

    def test_the_trees_prompt_file_the_registered_limit_and_the_new_file(self):
        f = TG.scratch() / "h_prompts.jsonl"
        f.write_bytes(IR.PROMPT_FILE.read_bytes() + b"\n")
        for patch, why in ((mock.patch.object(IR, "PROMPT_FILE", f), "bench/prompts/h_prompts.jsonl in this tree is not "
                                                                    "the registered file"),
                           (mock.patch.object(IR, "registered_limit", lambda: None),
                            "Phase I's section gives no single request limit"),
                           (mock.patch.object(IR, "registered_new_file", lambda: None),
                            "Phase I's section gives the new model file's path, sha256 and size other than once")):
            run = IRun()
            with patch:
                rc, text = run.report()
                self.assertEqual(rc, 1, why)
                self.assertIn(why, text)
        # the new file read from Phase I's section, once
        self.assertEqual(IR.registered_new_file(), REG_NEW)
        with mock.patch.object(IR, "section", lambda: TH.HB.joined(revision_text()) * 2):
            self.assertIsNone(IR.registered_new_file())


class TheIRetries(unittest.TestCase):
    def test_by_request_in_the_files_order_and_a_round_run_not_listed_again(self):
        run = IRun()
        for arm, b, t in ((N2, 2, ORDER[70]), (N2, 2, ORDER[5]), (BASE, 0, ORDER[3]), (N4, 5, ORDER[50])):
            run.drop(arm, b, t)
        run.save()
        self.assertEqual(IR.retries(run.dir, 1), [(BASE, 0, [ORDER[3]]), (N2, 2, [ORDER[5], ORDER[70]]),
                                                  (N4, 5, [ORDER[50]])])
        run.retry("retry", N2, 2, [ORDER[5], ORDER[70]])
        run.save()
        self.assertEqual(IR.retries(run.dir, 2), [(BASE, 0, [ORDER[3]]), (N4, 5, [ORDER[50]])])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(IR.main(["--retries", "1", str(run.dir)]), 0)
        self.assertEqual(buf.getvalue().splitlines(), [f"{BASE} 0 {ORDER[3]}", f"{N4} 5 {ORDER[50]}"])


# ============================================================== the pilot's control ==

IC = TH._load(ROOT / "bench" / "i_control.py", "i_control_t")


class IPilotKit:
    """A Phase I load pilot as bench/run_d.sh leaves it: i1/ written by the runner against
    the fake #33778 server on the kit's new file (BENCH_LOAD_PILOT=on, the six arms, five
    streamed), and the driver's env.txt, offsets.txt, state files and RUN_COMPLETE around it."""

    def __init__(self, peak: int | None = 23000, max_tokens: int = 1100):
        self.k = IKit(conf={"max_tokens": max_tokens})
        self.proc = self.k.run(BENCH_LOAD_PILOT="on", BENCH_ARMS=",".join(I_ARMS), BENCH_REQUEST_LIMITS=None)
        self.dir = self.k.t / "results" / "pilot" / "iload_20261217_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / "i1"))
        self.sub = self.dir / "i1"
        self.sha = "ab" * 20
        self.new = (f"models/UD-IQ4_XS-mtp1207/{TM.OLD_NAME}", TM.sha_of(self.k.new1), self.k.new1.stat().st_size)
        (self.dir / "env.txt").write_text(
            "date: 2026-12-22T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-i1  client cpus: 8-10  sampler cpu: 11\n"
            f"new model file: {self.new[0]} sha256 {self.new[1]} ({self.new[2]} bytes)\n"
            "model check: checked: 4 files, 3 distinct, 30.0 s\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(TG.ZGATE)}\n"
            f"git: {self.sha} 0 modified tracked files\n")
        (self.dir / "offsets.txt").write_text(TG.OFFSETS_TXT)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            (self.dir / f).write_text(TG.ZEROED_STATE)
        (self.dir / "RUN_COMPLETE").write_text("2026-12-17T10:00:00+08:00\n")
        self.argv = {}
        for arm in I_ARMS:
            f = self.sub / f"{arm}__rep0.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            if peak is not None:
                r["load_pilot"]["peak_mib"] = peak
            f.write_text(json.dumps(r))
            self.argv[arm] = next((s["argv"] for s in r["servers"] if s.get("argv")), None)
        self.cpus = {s.get("cpus_allowed") for a in self.argv for s in self.record(a)["servers"]} - {None}
        self.client = json.loads((self.sub / "manifest.json").read_text())["client_cpus"]

    def record(self, arm: str, d: Path | None = None) -> dict:
        return json.loads(((d or self.dir) / "i1" / f"{arm}__rep0.json").read_text())

    def copy(self) -> Path:
        d = TG.scratch() / "results" / "pilot" / self.dir.name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, fn) -> None:
        r = self.record(arm, d)
        fn(r)
        (d / "i1" / f"{arm}__rep0.json").write_text(json.dumps(r))

    def patched(self):
        """The kit's servers are not at the registered path and port, nor pinned to vCPUs
        0-7, its client not on 8 to 10, and its builds' record and model files are the kit's:
        those, and only those, are the kit's in the checks."""
        k = self.k
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(IR, "registered_new_file", lambda: self.new))
        s.enter_context(mock.patch.object(D, "registered_target", lambda: {
            TM.OLD_NAME: (k.old1.stat().st_size, TM.sha_of(k.old1)),
            TM.OLD2_NAME: (k.old2.stat().st_size, TM.sha_of(k.old2))}))
        s.enter_context(mock.patch.object(IR, "registered_new_files", lambda: {
            ("UD-IQ4_XS-mtp1207", TM.OLD_NAME): TM.sha_of(k.new1),
            ("UD-IQ4_XS-mtp1207", TM.OLD2_NAME): TM.sha_of(k.old2)}))
        s.enter_context(mock.patch.object(IR.H, "h_argv", lambda man, arm: self.argv.get(arm)))
        s.enter_context(mock.patch.object(IR.H, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(IR, "CLIENT_CPUS", self.client))
        s.enter_context(mock.patch.object(IR, "read_builds", lambda: (self.k.builds, None)))
        s.enter_context(mock.patch.object(IR, "registered_record_sha", lambda: self.k.rec_sha))
        return s

    def control(self, d: Path | None = None) -> dict:
        with self.patched():
            return IC.control(d or self.dir)

    def main(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with self.patched(), contextlib.redirect_stdout(buf):
            rc = IC.main(list(argv))
        return rc, buf.getvalue()


class TheIPilotReachingWindow3(unittest.TestCase):
    def test_a_pilot_at_2048_tokens_passes_with_every_window_placed(self):
        kit = IPilotKit(max_tokens=2048)
        self.assertEqual(kit.proc.returncode, 0, kit.proc.stdout + kit.proc.stderr)
        v = kit.control()
        self.assertEqual((v["verdict"], v["reasons"]), ("pass", []))
        for arm in STREAMED:
            self.assertEqual(v["counts"][arm]["reached"], {"1": 2, "2": 2, "3": 2}, arm)
            for x in kit.record(arm)["rows"]:
                self.assertEqual([(w["reached"], w["placed"], w["end_n"]) for w in x["windows"]][2],
                                 (True, True, 2048), arm)


class TheIPilotControl(unittest.TestCase):
    """bench/i_control.py on a pilot the runner wrote: each registered check both ways."""

    @classmethod
    def setUpClass(cls):
        cls.kit = IPilotKit()

    def fails(self, edit, why: str) -> None:
        d = self.kit.copy()
        edit(d)
        v = self.kit.control(d)
        self.assertEqual(v["verdict"], "fail", why)
        self.assertTrue(any(why in x for x in v["reasons"]), (why, v["reasons"]))

    def row_edit(self, arm, i, fn):
        return lambda d: self.kit.edit(d, arm, lambda r: fn(r["rows"][i]))

    def test_the_clean_pilot_passes(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stdout + self.kit.proc.stderr)
        v = self.kit.control()
        self.assertEqual((v["verdict"], v["reasons"]), ("pass", []))
        self.assertEqual(sorted(v["counts"]), sorted(I_ARMS))
        self.assertEqual(len(v["counts"]), 6)
        self.assertTrue(all(c["answered"] == 2 for c in v["counts"].values()), v["counts"])
        for arm in STREAMED:
            self.assertEqual(v["counts"][arm]["reached"], {"1": 2, "2": 2, "3": 0}, arm)
            self.assertEqual(v["counts"][arm]["late"], 0, arm)
        # recorded: the fake's streamed and non-streamed texts differ
        self.assertEqual(set(v["depth_2_text_same"].values()), {False})

    def test_each_streamed_rows_stream_in_every_streamed_arm_at_either_prompt(self):
        for arm in STREAMED:
            for i in (0, 1):
                tag = self.kit.record(arm)["rows"][i]["tag"]
                self.fails(self.row_edit(arm, i, lambda x: x.update(stream_ok=False)),
                           f"{arm} {tag}: its stream breaks the registration's rules")
                self.fails(self.row_edit(arm, i, lambda x: x.update(stream_problems=["chunk 9 carries no timings"])),
                           f"{arm} {tag}: its stream breaks the registration's rules")
                self.fails(self.row_edit(arm, i, lambda x: x.update(stream_answered=False, stream_error="closed")),
                           f"{arm} {tag}: its stream was not answered (closed)")
                self.fails(self.row_edit(arm, i, lambda x: x.update(streamed=False)),
                           f"{arm} {tag}: a request of a streamed arm was not streamed")
                self.fails(self.row_edit(arm, i, lambda x: x["windows"][0].update(placed=False)),
                           f"{arm} {tag}: the response reaches window 1 and its end was not placed")
                self.fails(self.row_edit(arm, i, lambda x: x["windows"][1].update(placed=False)),
                           f"{arm} {tag}: the response reaches window 2 and its end was not placed")
                self.fails(self.row_edit(arm, i, lambda x: x["windows"][2].update(reached=True)),
                           f"{arm} {tag}: windows [1, 2, 3] reached by a response of 1100 tokens, not [1, 2]")
                self.fails(self.row_edit(arm, i, lambda x: x["windows"][1].update(reached=False)),
                           f"{arm} {tag}: windows [1] reached by a response of 1100 tokens, not [1, 2]")
        for i in (0, 1):
            tag = self.kit.record(NOSTREAM)["rows"][i]["tag"]
            self.fails(self.row_edit(NOSTREAM, i, lambda x: x.update(streamed=True)),
                       f"{NOSTREAM} {tag}: a request of the non-streamed arm was streamed")
            self.fails(self.row_edit(NOSTREAM, i, lambda x: x.update(windows=[])),
                       f"{NOSTREAM} {tag}: a request not streamed keeps windows")
        for arm in STREAMED:
            for i in (0, 1):
                tag = self.kit.record(arm)["rows"][i]["tag"]
                self.fails(self.row_edit(arm, i, lambda x: x.pop("predicted_n")),
                           f"{arm} {tag}: its length is not recorded, so the windows it reaches are not known")

    def test_a_row_or_a_window_keeping_a_time_fails(self):
        for arm in I_ARMS:
            tag = self.kit.record(arm)["rows"][1]["tag"]
            self.fails(self.row_edit(arm, 1, lambda x: x.update(predicted_ms=12.5)),
                       f"{arm} {tag}: the row keeps ['predicted_ms']")
            self.fails(self.row_edit(arm, 1, lambda x: x.update(steps=[[1, 0.5, 0, 0, 3.0]])),
                       f"{arm} {tag}: the row keeps ['steps']")
        for arm in STREAMED:
            tag = self.kit.record(arm)["rows"][0]["tag"]
            self.fails(self.row_edit(arm, 0, lambda x: x["windows"][0].update(rate=150.0)),
                       f"{arm} {tag}: window 1 keeps ['rate']")

    def test_a_baseline_that_drafted_and_the_registered_parameters(self):
        self.fails(self.row_edit(BASE, 1, lambda x: x.update(draft_n=4)), f"{BASE}: a baseline whose request drafted")
        for arm in (N2, NOSTREAM, N1, N3, N4):
            self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["servers"][0]["server_log_facts"]
                                                      ["spec_params"].update(n_max="5")),
                       f"{arm} instance 1: its log shows parameters")

    def test_the_manifest_is_the_registered_pilots(self):
        for key, value in (("max_tokens", 512), ("stream", None), ("nostream_suffix", "-ns"),
                           ("request_body", {}), ("arm_streamed", {a: True for a in I_ARMS}),
                           ("arm_target", {a: "/x/m.gguf" for a in I_ARMS})):
            def fix(d, key=key, value=value):
                m = json.loads((d / "i1" / "manifest.json").read_text())
                m[key] = value
                (d / "i1" / "manifest.json").write_text(json.dumps(m))
            self.fails(fix, f"i1/manifest.json is not the registered pilot: ['{key}']")

    def test_the_first_prompt_is_in_the_long_set(self):
        with mock.patch.object(IR, "listed_long_set", return_value=ORDER[1:]):
            v = self.kit.control()
        self.assertIn(f"the pilot's first prompt, {ORDER[0]}, is not in the long set", v["reasons"])

    # ---- every registered check, broken in each arm it applies to, at either prompt
    def man_edit(self, **fields):
        def f(d):
            m = json.loads((d / "i1" / "manifest.json").read_text())
            m.update(fields)
            (d / "i1" / "manifest.json").write_text(json.dumps(m))
        return f

    def log_edit(self, arm, fn):
        def f(d):
            r = self.kit.record(arm, d)
            lp = d / "i1" / r["servers"][0]["server_log"]
            lp.write_text(fn(lp.read_text()))
        return f

    def env_edit(self, a, b):
        def f(d):
            t = (d / "env.txt").read_text()
            assert a in t, a
            (d / "env.txt").write_text(t.replace(a, b))
        return f

    @staticmethod
    def crash(tag, attempt, alloc=False):
        return {"tag": tag, "attempt": attempt, "server_instance": attempt, "xid_codes": [109], "n4_checkpoint": False,
                "kernel_log_read": True, "class": "P", "phase": "request", "error": "StreamBroken: x",
                "alloc_failure": alloc, "load_failure": False, "sent": True,
                "crash_gate": {"argv": TG.ZGATE, "returncode": 0}}

    def test_the_pilots_files_and_its_driver_lines(self):
        self.fails(self.env_edit("pilot: load-i1", "pilot: load-h1"),
                   "env.txt does not record a Phase I load pilot (pilot: load-i1)")
        self.fails(self.env_edit(f"git: {self.kit.sha} 0 modified tracked files\n", ""), "env.txt records no commit")
        self.fails(lambda d: (d / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE")
        self.fails(lambda d: (d / "STOPPED.txt").write_text("stopped by signal SIGTERM\n"),
                   "the pilot was stopped: stopped by signal SIGTERM")
        for f in ("LOAD_STOPPED.json", "HANG.json", "DRIVER_GONE.json", "CRASH_GATE_FAILED"):
            self.fails(lambda d, f=f: (d / "i1" / f).write_text("{}"), "the pilot stopped: ")
            self.fails(lambda d, f=f: (d / "i1" / f).write_text("{}"), f"({f})")
        def no_marker(d):
            for f in ("RUN_COMPLETE.json", "RUN_FAILED.json"):
                if (d / "i1" / f).exists():
                    (d / "i1" / f).unlink()
        self.fails(no_marker, "the runner wrote neither i1/RUN_COMPLETE.json nor i1/RUN_FAILED.json")
        self.fails(lambda d: (d / "offsets.txt").unlink(), "the pilot has no offsets.txt")

    def test_the_manifests_fields_and_libraries(self):
        for key, value in (("prompt_file_sha256", "0" * 64), ("arms", {}), ("client_cpus", [0]),
                           ("build_record", {}), ("logprobs", True), ("load_pilot", False)):
            self.fails(self.man_edit(**{key: value}), f"i1/manifest.json is not the registered pilot: ['{key}']")

        def libs(d):
            m = json.loads((d / "i1" / "manifest.json").read_text())
            m["server_lib_sha256"][ALT]["libllama.so"] = "0" * 64
            (d / "i1" / "manifest.json").write_text(json.dumps(m))
        self.fails(libs, "i1/manifest.json: the libraries beside the two binaries are not the record's")

    def test_each_arms_record_servers_and_logs(self):
        for arm in I_ARMS:
            self.fails(lambda d, a=arm: (d / "i1" / f"{a}__rep0.json").unlink(), f"{arm}: no record")

            def silent(r):
                tags = [x["tag"] for x in r["rows"]]
                r["rows"] = []
                r["crashed"] = [self.crash(t, i) for t in tags for i in range(1, 5)]
                r["unanswered"] = tags
            self.fails(lambda d, a=arm: self.kit.edit(d, a, silent),
                       f"{arm}: answered no request, so its server's checks were never made")
            self.fails(self.row_edit(arm, 1, lambda x: x.update(server_instance=9)),
                       f"{arm}: requests answered by server instance 9")
            for fix, why in (
                    (lambda s: s["server_identity"].update(commit=BUILDS["stock"]["version_commit"]),
                     "its server log names commit"),
                    (lambda s: s["server_lib_sha256"].update({"libllama.so": "0" * 64}),
                     "its shared libraries are not the pr33778 build's record's"),
                    (lambda s: s.update(argv=s["argv"][:-1]), "its argv differs from the registration"),
                    (lambda s: s.update(cpus_allowed="0-63"), "its server ran on vCPUs 0-63")):
                self.fails(lambda d, a=arm, fix=fix: self.kit.edit(d, a, lambda r: fix(r["servers"][0])),
                           f"{arm} instance 1: {why}")

            def idle(r):
                x = json.loads(json.dumps(r["servers"][0]))
                x["instance"] = 2
                x["server_identity"]["commit"] = BUILDS["stock"]["version_commit"]
                r["servers"].append(x)
            self.fails(lambda d, a=arm: self.kit.edit(d, a, idle),
                       f"{arm} instance 2: its server log names commit '{BUILDS['stock']['version_commit']}'")
            self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["servers"][0].update(server_log="nope.log")),
                       f"{arm} instance 1: its server log cannot be read")
            self.fails(self.log_edit(arm, lambda t: t + "0.00.01.000 E cudaMalloc failed: out of memory\n"),
                       f"{arm} instance 1: its log shows an allocation failure")
            self.fails(self.log_edit(arm, lambda t: t + "spec common_specu: Drafts may degrade\n"),
                       f"{arm} instance 1: its log shows `Drafts may degrade`")
            self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["crashed"].append(
                self.crash(r["rows"][0]["tag"], 1, alloc=True))), f"{arm}: a crash with an allocation failure")
            self.fails(self.log_edit(arm, lambda t: t.replace("(24123 MiB", "(24000 MiB")),
                       f"{arm}: its server logs give CUDA's total as 24000 MiB, not the registered 24123")
            self.fails(self.log_edit(arm, lambda t: t + "cmn  common_param:   - CUDA0   : NVIDIA GeForce RTX 3090 "
                                                       "(24000 MiB, 23843 MiB free)\n"),
                       f"{arm}: its server logs give CUDA's total as [24000, 24123], not one value")
            self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["load_pilot"].update(peak_mib=23612)),
                       f"{arm}: peak 23612 MiB, not at least 512 MiB under the 24123 MiB CUDA reports")
            # the margin's known negative: 23611 MiB is 512 under
            d = self.kit.copy()
            self.kit.edit(d, arm, lambda r: r["load_pilot"].update(peak_mib=23611))
            self.assertEqual(self.kit.control(d)["reasons"], [], arm)
        self.fails(lambda d: self.kit.edit(d, BASE, lambda r: r["servers"][0]["server_log_facts"].update(
            spec_lines=True)), f"{BASE} instance 1: a baseline whose log shows speculation lines")

        # a server that answered nothing is held to it too
        def idle_spec(r):
            x = json.loads(json.dumps(r["servers"][0]))
            x["instance"] = 2
            x["server_log_facts"]["spec_lines"] = True
            r["servers"].append(x)
        self.fails(lambda d: self.kit.edit(d, BASE, idle_spec),
                   f"{BASE} instance 2: a baseline whose log shows speculation lines")

    def test_each_arms_prompts_at_either_prompt(self):
        for arm in I_ARMS:
            for i in (0, 1):
                tag = self.kit.record(arm)["rows"][i]["tag"]

                def gone(r, i=i):
                    del r["rows"][i]
                self.fails(lambda d, a=arm, g=gone: self.kit.edit(d, a, g),
                           f"{arm} {tag}: not answered within 4 attempts and 900 s (crashes none)")
                self.fails(lambda d, a=arm, t=tag: self.kit.edit(d, a, lambda r: r["crashed"].extend(
                    self.crash(t, k) for k in range(1, 5))), f"{arm} {tag}: answered after 4 crashes")
                self.fails(self.row_edit(arm, i, lambda x: x.update(tag=ORDER[7])),
                           f"{arm}: {ORDER[7]} is not a request of the pilot's list")
                self.fails(self.row_edit(arm, i, lambda x: x.update(degrade_lines=1)),
                           f"{arm} {tag}: `Drafts may degrade` lines inside it: 1")

    def test_four_p_crashes_of_a_prompt_are_excepted_and_three_are_not(self):
        tag = self.kit.record(N1)["rows"][1]["tag"]

        def p4(r, n=4):
            r["rows"] = [x for x in r["rows"] if x["tag"] != tag]
            r["crashed"] = [self.crash(tag, k) for k in range(1, n + 1)]
            r["unanswered"] = [tag]
        d = self.kit.copy()
        self.kit.edit(d, N1, p4)
        v = self.kit.control(d)
        self.assertEqual(v["reasons"], [])
        self.assertEqual([x["tag"] for x in v["excepted"]], [tag])
        self.fails(lambda d: self.kit.edit(d, N1, lambda r: p4(r, 3)), f"{N1} {tag}: not answered within 4 attempts")

    def test_require_refuses_a_saved_fail_its_commits_and_modified_files(self):
        d = self.kit.copy()
        self.kit.edit(d, BASE, lambda r: r["rows"][0].update(degrade_lines=1))
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 1, out)
        self.assertEqual(json.loads((d / "i_control.json").read_text())["verdict"], "fail")
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual(rc, 1, out)
        self.assertIn("refused: the control fails: ", out)
        self.assertNotIn("is not what the records give now", out)
        # a passing pilot: another commit, modified files, no saved verdict
        d = self.kit.copy()
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        rc, out = self.kit.main("--require", str(d), "--commit", "cd" * 20)
        self.assertEqual(rc, 1, out)
        self.assertIn(f"the pilot ran on commit {self.kit.sha}", out)
        self.env_edit(f"git: {self.kit.sha} 0 modified", f"git: {self.kit.sha} 1 modified")(d)
        self.kit.main(str(d))
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual(rc, 1, out)
        self.assertIn("the pilot ran with 1 modified tracked files", out)
        d = self.kit.copy()
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual(rc, 1, out)
        self.assertIn("has no i_control.json: run bench/i_control.py on it", out)

    def test_the_new_file_in_env_txt_the_manifest_and_every_servers_log(self):
        self.fails(self.env_edit(f"new model file: {self.kit.new[0]} sha256 {self.kit.new[1]}",
                                 f"new model file: {self.kit.new[0]} sha256 {'0' * 64}"),
                   "env.txt does not record both model files hashed against their registered sha256")
        self.fails(self.env_edit("model check: checked: 4 files, 3 distinct", "model check: checked: 2 files"),
                   "env.txt does not record both model files hashed against their registered sha256")
        self.fails(self.man_edit(alt_target_files=[]), "i1/manifest.json: the new file's splits hash to {}")
        self.fails(self.man_edit(target_files=[]), "i1/manifest.json: target files hash to {}")
        other = str(self.kit.k.old1)
        for arm in I_ARMS:
            mtp = D.is_mtp(arm)
            self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["servers"][0]["server_identity"].update(
                model_path=other)), f"{arm} instance 1: its server log names the model {other!r}, not the new file")
            if mtp:
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["servers"][0]["server_identity"].update(
                    mtp_draft_model=other)), f"{arm} instance 1: its log creates the MTP draft context against "
                                             f"{other!r}, not the new file")
            else:
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["servers"][0]["server_identity"].update(
                    mtp_draft_model=str(self.kit.k.new1))),
                    f"{arm} instance 1: a baseline whose log creates an MTP draft context")

            # a server that answered nothing names the new file too
            for key, value, why in (("model_path", other, "its server log names the model"),
                                    ("mtp_draft_model", other if mtp else str(self.kit.k.new1),
                                     "its log creates the MTP draft context against" if mtp
                                     else "a baseline whose log creates an MTP draft context")):
                def idle(r, key=key, value=value):
                    x = json.loads(json.dumps(r["servers"][0]))
                    x["instance"] = 2
                    x["server_identity"][key] = value
                    r["servers"].append(x)
                self.fails(lambda d, a=arm, idle=idle: self.kit.edit(d, a, idle), f"{arm} instance 2: {why}")
        # the known negative: every server on the kit's new file passes (test_the_clean_pilot_passes)

    def test_a_pilot_on_the_old_file_is_refused(self):
        why = ("i1/manifest.json is a pilot on the old file (model suffix None, arms ['baseline-pr33778', "
               "'spec-mtpe-n1-pr33778', 'spec-mtpe-n2-pr33778', 'spec-mtpe-n2-pr33778-nostream']): Phase I's revision of "
               "2026-12-12 needs a pilot of its six arms on the new file")
        old = ROOT / "results" / "pilot" / "iload_20261210_001039"
        v = IC.control(old)
        self.assertEqual(v["verdict"], "fail")
        self.assertIn(why, v["reasons"])
        # its saved verdict passed, and --require refuses it now, on its own commit
        self.assertEqual(json.loads((old / "i_control.json").read_text())["verdict"], "pass")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = IC.main(["--require", str(old), "--commit", v["commit"]])
        self.assertEqual(rc, 1)
        self.assertIn(why, buf.getvalue())
        self.assertIn("`results/pilot/iload_20261210_001039` ran the old file and the four arms registered before this "
                      "revision, so it does not let this run start", TH.HB.joined(revision_text()))
        # the kit's pilot without the model suffix, or with the four earlier arms, is refused the same way
        self.fails(self.man_edit(model_suffix=None), "i1/manifest.json is a pilot on the old file (model suffix None")
        self.fails(self.man_edit(arms={a: D.flags_of(a) for a in OLD_ARMS}),
                   "i1/manifest.json is a pilot on the old file (model suffix '-mtp1207', arms ['baseline-pr33778'")

    def test_require_takes_its_own_commit(self):
        d = self.kit.copy()
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual(rc, 0, out)
        self.assertIn(f"pass {d} pilot commit {self.kit.sha} run commit {self.kit.sha}", out)
        # a verdict file that is not what the records give now
        self.kit.edit(d, BASE, lambda r: r["rows"][0].update(stream_ok=False))
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual(rc, 1, out)
        self.assertIn("i_control.json is not what the records give now", out)
