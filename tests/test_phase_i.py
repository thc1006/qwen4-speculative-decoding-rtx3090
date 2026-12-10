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
from unittest import mock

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
        for do in ("stream_error", "stream_close", "status_500"):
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
        self.assertTrue(k.row("baseline-pr33778", tags[0])["stream_ok"])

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
        self.assertEqual(D.READ_ELSEWHERE.get("i1"), "analysis/i_report.py")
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
            # i1's names are this test's subject; m1 comes after it (tests.test_phase_m reads its names)
            if run in ("i1", "m1"):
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
        self.assertTrue((k.state / "ireport.log").exists(), "analysis/i_report.py chose no retries")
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
        self.refused(k, p, out, "D_RUN=i2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1 or m1")
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-i2")
        self.refused(k, p, out, "D_PILOT=load-i2 is not 0, load, load-e1 or load-f1, nor load-g1, load-h1, load-i1 or load-m1")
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
# analysis/i_report.py on run directories written here (bench/I_HARNESS.md, item 18), with
# Phase H's committed run read for the long set and question 3.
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
BASE, N1 = IR.BASE, IR.N1
H_ROWS, _ = IR.phase_h()
LONG = IR.listed_long_set()
LOG = math.log


def h_mean(arm: str, p: str) -> float:
    """Phase H's mean log rate of an arm at a prompt: this run's window 1 starts there."""
    a = N2 if arm == NOSTREAM else arm
    return st.mean(D.rate(H_ROWS[(a, b, p)]) for b in range(6))


ACC = {BASE: 0.0, N1: 0.45, N2: 0.56, NOSTREAM: 0.56}
# a prompt's tokens as the fake server counts them, its system and user messages' words
WORDS = {p["tag"]: len(f"{p['system']}\n{p['user']}".split()) for p in
         (json.loads(x) for x in (ROOT / "bench" / "prompts" / "h_prompts.jsonl").read_text().splitlines())}


class IRun:
    """An i1 run directory as bench/run_d.sh and the runner leave it, for the fields
    analysis/i_report.py reads. A request's log rate in window w is Phase H's mean for
    its arm and prompt, plus a term per arm-run, `shift` {arm: x} on every window,
    `win` {(arm, w): x} on window w alone, and noise of sd `sd`; its length is 2,048
    at the long set's prompts and shorter elsewhere (`length`)."""

    def __init__(self, shift=None, win=None, sd=0.004, seed=7, length=None, late=None, gates=True):
        self.t = TG.scratch()
        self.dir = self.t / "results" / "i1_20261217_000000"
        (self.dir / "sq1").mkdir(parents=True)
        rnd = random.Random(seed)
        self.run_term = {(a, b): rnd.gauss(0, sd / 2) for a in I_ARMS for b in range(4)}
        self.noise = {(a, b, p, w): rnd.gauss(0, sd) for a in I_ARMS for b in range(4) for p in ORDER
                      for w in (1, 2, 3)}
        self.shift, self.win = shift or {}, win or {}
        self.length = length or (lambda arm, p: 2048 if p in LONG else 200 + ORDER.index(p))
        self.late = late or {}
        self.retry_fix: dict = {}
        self.man = self.manifest(square=True)
        self.recs = {}
        for b in range(4):
            for arm in I_ARMS:
                self.recs[("sq1", arm, b)] = {
                    "arm": arm, "repeat": b, "block": None, "resume": True, "crash_gate": TG.ZGATE,
                    "offsets_zeroed": TG.ZG, "servers": [self.server(arm, 1)], "crashed": [], "left_for_retry": [],
                    "unanswered": [], "rows": [self.row(arm, b, t) for t in ORDER]}
        if gates:
            self.write_gates()

    def lw(self, arm, b, p, w) -> float:
        return (h_mean(arm, p) + self.run_term[(arm, b)] + self.noise[(arm, b, p, w)] + self.shift.get(arm, 0.0)
                + self.win.get((arm, w), 0.0))

    def manifest(self, square: bool, block=None, tags=None) -> dict:
        man = {k: v for k, v in AR.MANIFEST.items() if k != "prompt_set_sha256"}
        reg = D.registered_target()
        sb = {b: BUILDS[b]["server"] for b in IR.H.BUILDS}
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
                    "target": "/r/models/UD-IQ4_XS/" + AR.TARGET_NAME, "draft": None,
                    "target_files": [{"path": n, "sha256": s} for n, (_, s) in reg.items()], "target_sha256": "t",
                    "runner_sha256": hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()})
        if square:
            man.update({"schedule_seed": 20261217, "order_mode": "williams", "repeats": 4, "only_tags": None,
                        "block": None, "n_prompts": len(ORDER), "schedule": [list(I_ARMS)] * 4})
        else:
            man.update({"order_mode": "cyclic", "repeats": 1, "block": block, "only_tags": tags,
                        "n_prompts": len(tags)})
        return man

    def server(self, arm: str, k: int) -> dict:
        mtp = D.is_mtp(arm)
        return {"instance": k, "server_pid": 1000 + k, "argv": IR.H.h_argv(self.man, arm),
                "server_log": f"server_logs/{arm}__rep0__s{k}.log",
                "server_identity": {"commit": BUILDS[ALT]["version_commit"], "model_path": self.man["target"]},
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
            f"run: i1  seed: 20261217  arms: {','.join(I_ARMS)}\n"
            "pilot: 0  client cpus: 8-10  sampler cpu: 11\n"
            f"positive control: pass results/pilot/iload_x pilot commit {sha} run commit {sha}\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"request limit: all:{IR.registered_limit()}  prompt file sha256: {IR.registered_prompt_sha()}\n"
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
PHV = [("phase h verdict", k) for k in ("faster", "eligible", "slower")]
PHD = [("phase h difference", (N2, BASE)), ("phase h difference", (N1, N2))]
PC1, PC2 = ("positive", N1), ("positive", N2)
CHA, CHL = ("choice", "all"), ("choice", "long")


def W(arm, w):
    return ("window", (arm, w))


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


class TheReportEstimator(unittest.TestCase):
    def test_a_clean_run_is_judged_throughout(self):
        run = IRun()
        rc, text = run.report()
        self.assertEqual(rc, 0, text)
        self.assertNotIn("No verdicts", text)
        _, by, kn, data = judged(run)
        self.assertEqual(kn, "holds")
        self.assertEqual(len(data["long"]), 51)
        for key, want in ((PC1, "faster"), (PC2, "faster"), (W(N1, 2), "neither shown"), (W(N2, 3), "neither shown"),
                          (("phase h verdict", "faster"), "recurs"), (("phase h verdict", "eligible"), "recurs"),
                          (("phase h difference", (N2, BASE)), "no difference shown")):
            self.assertEqual(by[key]["verdict"], want, key)
        self.assertEqual(len(by[CHL]["est"]["docs"]), 51)
        self.assertEqual(len(by[W(N2, 2)]["est"]["docs"]), 51)
        self.assertEqual(by[CHA]["est"]["blocks"], 4)
        # the registered levels
        for key, level in ((KN, 0.90), (PC1, 0.975), (PC2, 0.975), (CHA, 0.90), (CHL, 0.90), (W(N1, 2), 0.9875),
                           (W(N2, 3), 0.9875), (("phase h verdict", "faster"), 0.9875),
                           (("phase h verdict", "slower"), 0.95), (("phase h difference", (N1, N2)), 0.975)):
            self.assertAlmostEqual(by[key]["est"]["level"], level, msg=key)

    def test_the_known_negative_is_per_block_over_prompts_at_90_percent(self):
        gd, by, _, _ = judged(IRun())
        vals, _ = gd.d(N2, NOSTREAM)
        pb = [st.mean(v for (p, b), v in vals.items() if b == blk) for blk in range(4)]
        m, se = st.mean(pb), st.stdev(pb) / 2
        lo, hi = AR.interval(m, se, 3, 0.90)
        e = by[KN]["est"]
        self.assertAlmostEqual(e["m"], m)
        self.assertAlmostEqual(e["lo"], lo)
        self.assertAlmostEqual(e["hi"], hi)
        self.assertEqual(e["df"], 3)

    def test_the_difference_from_phase_h_has_a_prompt_term_and_each_runs_block_term(self):
        gd, by, _, _ = judged(IRun())
        vi, _ = gd.w1(N2, BASE)
        vh, _ = IR.h_values(N2, BASE, ORDER)
        dp = [st.mean(vi[(p, b)] for b in range(4)) - st.mean(vh[(p, b)] for b in range(6)) for p in ORDER]
        pbi = [st.mean(vi[(p, b)] for p in ORDER) for b in range(4)]
        pbh = [st.mean(vh[(p, b)] for p in ORDER) for b in range(6)]
        terms = (st.variance(dp) / 100, st.variance(pbi) / 4, st.variance(pbh) / 6)
        se = math.sqrt(sum(terms))
        df = se ** 4 / (terms[0] ** 2 / 99 + terms[1] ** 2 / 3 + terms[2] ** 2 / 5)
        e = by[("phase h difference", (N2, BASE))]["est"]
        self.assertAlmostEqual(e["m"], st.mean(dp))
        self.assertAlmostEqual(e["se"], se)
        self.assertAlmostEqual(e["df"], df)
        self.assertAlmostEqual(e["hi"], st.mean(dp) + AR.t_quantile(0.9875, df) * se)

    def test_a_planted_window_effect_is_found_both_ways_and_none_is_not(self):
        run = IRun(win={(N2, 2): LOG(0.95), (N1, 3): LOG(1.05)})
        _, by, _, _ = judged(run)
        self.assertEqual(by[W(N2, 2)]["verdict"], "falls")
        self.assertEqual(by[W(N1, 3)]["verdict"], "rises")
        self.assertEqual(by[W(N2, 3)]["verdict"], "neither shown")
        self.assertAlmostEqual(math.exp(by[W(N2, 2)]["est"]["m"]), 0.95, places=2)
        # the same change on the baseline cancels in the arm's gain
        run = IRun(win={(N2, 2): LOG(0.95), (BASE, 2): LOG(0.95)})
        _, by, _, _ = judged(run)
        self.assertEqual(by[W(N2, 2)]["verdict"], "neither shown")

    def test_a_difference_from_phase_h_is_found_and_none_is_not(self):
        run = IRun(shift={N2: LOG(1.03), NOSTREAM: LOG(1.03)})
        _, by, kn, _ = judged(run)
        self.assertEqual(kn, "holds")
        self.assertEqual(by[("phase h difference", (N2, BASE))]["verdict"], "differs from Phase H")
        self.assertEqual(by[("phase h difference", (N1, N2))]["verdict"], "differs from Phase H")
        self.assertAlmostEqual(math.exp(by[("phase h difference", (N2, BASE))]["est"]["m"]), 1.03, places=2)
        self.assertEqual(by[("phase h difference", (N2, BASE))]["est"]["blocks_h"], 6)

    def test_the_100_prompts_threshold_in_every_arm_at_a_middle_prompt(self):
        # prompts short of three blocks: 10 judged, 11 not; for each arm the comparisons it is in
        mid = ORDER[40:51]
        for arm in I_ARMS:
            for n_out, judged_ in ((10, True), (11, False)):
                run = IRun()
                for p in mid[:n_out]:
                    for b in (1, 2):                   # two of four blocks missing: short
                        run.drop(arm, b, p)
                _, by, _, _ = judged(run)
                keys = {BASE: [PC1, PC2, PHV[0], PHV[1], PHD[0]], N1: [PC1, CHA, PHV[2], PHD[1]],
                        N2: [KN, PC2, CHA, *PHV, *PHD], NOSTREAM: [KN]}[arm]
                for key in keys:
                    self.assertEqual(by[key]["est"]["judged"], judged_, (arm, n_out, key))
                    self.assertEqual(len(by[key]["est"]["short"]), n_out, (arm, key))
        # one block missing leaves three: kept
        run = IRun()
        for p in mid:
            run.drop(N2, 3, p)
        _, by, _, _ = judged(run)
        self.assertEqual(len(by[PC2]["est"]["docs"]), 100)

    def test_the_long_sets_threshold_at_its_first_middle_and_last_prompt(self):
        for picks, judged_ in ((LONG[:5], True), (LONG[-5:], True), (LONG[20:26], False), (LONG[:3] + LONG[-3:], False)):
            run = IRun()
            for p in picks:
                for b in (0, 3):
                    run.drop(N1, b, p)
            _, by, _, _ = judged(run)
            self.assertEqual(by[CHL]["est"]["judged"], judged_, picks)
            self.assertEqual(by[CHA]["est"]["judged"], True, picks)

    def test_a_window_comparison_needs_20_prompts(self):
        for n, judged_ in ((20, True), (19, False)):
            reach = set(LONG[:n])
            run = IRun(length=lambda arm, p: 2048 if p in reach else 300)
            _, by, _, _ = judged(run)
            for arm in (N1, N2):
                for w in (2, 3):
                    self.assertEqual(by[W(arm, w)]["est"]["judged"], judged_, (n, arm, w))
                    self.assertEqual(len(by[W(arm, w)]["est"]["docs"]), n, (n, arm, w))
        # a pair counts only when both responses reach the window
        reach = set(LONG[:25])
        run = IRun(length=lambda arm, p: 2048 if (p in reach and (arm != BASE or p != LONG[3])) else 1100)
        _, by, _, _ = judged(run)
        self.assertEqual(len(by[W(N2, 3)]["est"]["docs"]), 24)
        self.assertEqual(len(by[W(N2, 2)]["est"]["docs"]), 100)

    def test_a_short_or_unended_request_leaves_its_prompt_out_of_every_comparison(self):
        for kw in ({"predicted_n": 31}, {"finish_reason": "abort"}):
            run = IRun()
            p = LONG[10]
            run.set_row(N1, 2, p, **kw)
            _, by, _, _ = judged(run)
            for key in (KN, PC1, PC2, CHA, CHL, W(N2, 2)):
                self.assertIn(p, by[key]["est"]["gone"], (kw, key))

    def test_two_depth_2_arms_2_percent_apart_fail_the_known_negative_and_withhold_every_other_verdict(self):
        run = IRun(shift={NOSTREAM: LOG(1.02)})
        _, by, kn, _ = judged(run)
        self.assertEqual(kn, "fails")
        self.assertEqual(by[KN]["verdict"], "not within 0.99 to 1.01")
        for k, c in by.items():
            if k != KN:
                self.assertFalse(c["judged"], k)
                self.assertIn("the known negative fails", c["why"], k)
        # 0.5 % apart holds
        run = IRun(shift={NOSTREAM: LOG(1.005)})
        self.assertEqual(judged(run)[2], "holds")

    def test_a_depth_2_arm_failing_the_crash_rule_leaves_the_known_negative_not_judged(self):
        for arm in (N2, NOSTREAM):
            _, by, kn, _ = judged(IRun(), failing={arm})
            self.assertEqual(kn, "not judged", arm)
            self.assertIn(f"{arm} failing the crash rule", by[KN]["why"])
            self.assertFalse(by[PC1]["judged"])
        _, by, kn, _ = judged(IRun(), failing={N1})
        self.assertEqual(kn, "holds")
        self.assertFalse(by[CHA]["judged"])
        self.assertTrue(by[PC2]["judged"])

    def test_a_late_end_moves_the_window_and_is_counted(self):
        run = IRun(late={(N2, 1): 5, (BASE, 2): 1})
        rc, text = run.report()
        self.assertIn(f"- {N2}: window ends placed more than 2 tokens past the window's last token: window 1 204 of "
                      f"204, window 2 0 of 204", text)
        self.assertIn(f"- {N1}: window ends placed more than 1 tokens past the window's last token: window 1 0 of "
                      f"204, window 2 0 of 204", text)
        self.assertIn(f"- {BASE}: window ends placed more than 0 tokens past the window's last token: window 1 0 of "
                      f"204, window 2 204 of 204", text)


class TheRequestsThatCount(unittest.TestCase):
    def test_a_stream_that_breaks_the_rules_or_was_not_answered_does_not_count(self):
        p = LONG[7]
        for arm, kw, why in (
                (N2, {"stream": {"answered": False, "error": "the connection closed", "problems": []}},
                 "its stream was not answered"),
                (BASE, {"stream_ok": False}, "its stream breaks the registration's rules"),
                (N1, {"streamed": False}, "a request of a streamed arm that was not streamed"),
                (NOSTREAM, {"streamed": True}, "a request of the non-streamed arm that was streamed"),
                (N2, {"timings": {"predicted_n": 1, "predicted_ms": 1.0}}, "its final timings are not its stream's"),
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
        r = run.set_row(N2, 0, LONG[0])
        r["stream"]["windows"] = []                        # what the runner recorded is not read
        gd, by, _, _ = judged(run)
        self.assertTrue(gd.window(N2, 0, LONG[0], 3)["placed"])


class TheIDecision(unittest.TestCase):
    """The registered decision, one case per branch, with its defaults."""

    def comps(self, est=None, failing=frozenset(), gated=False):
        comps = IR.comparisons(IR.Data({}, set(), ORDER), LONG)
        base = {KN: (0.0, -0.003, 0.003), PC1: (LOG(1.25), LOG(1.2), LOG(1.3)), PC2: (LOG(1.3), LOG(1.25), LOG(1.35)),
                CHA: (LOG(0.95), -0.07, LOG(0.97)), CHL: (LOG(0.95), -0.07, LOG(0.97))}
        base.update(est or {})
        for c in comps:
            v = base.get((c["family"], c["key"]), (0.0, -0.01, 0.01))
            if v is None:
                c["est"].update(judged=False, docs=ORDER[:80], gone=[], short=ORDER[80:])
            else:
                c["est"].update(m=v[0], lo=v[1], hi=v[2], judged=True, docs=list(ORDER), gone=[], short=[], df=50.0)
        kn = IR.judge(comps, set(failing), gated)
        return comps, kn

    def decide(self, est=None, failing=frozenset(), gated=False):
        comps, kn = self.comps(est, failing, gated)
        return IR.decision(comps, set(failing), gated, kn)

    NOT_SHOWN = (LOG(0.97), -0.05, LOG(0.99))
    NOT_ELIGIBLE = (LOG(1.01), LOG(1.005), LOG(1.02))
    NOT_FASTER = (0.0, -0.01, 0.01)

    def test_every_branch_of_the_rule(self):
        for est, failing, want in (
                ({}, (), "depth 2"),                                              # shown on both, depth 2 eligible
                ({PC2: self.NOT_ELIGIBLE}, (), "depth 1"),                        # ... depth 2 not eligible
                ({PC2: self.NOT_ELIGIBLE, PC1: self.NOT_ELIGIBLE}, (), "no speculation"),
                ({CHL: self.NOT_SHOWN}, (), "depth 1"),                           # not shown on the long set
                ({CHA: self.NOT_SHOWN}, (), "depth 1"),                           # not shown on the 100
                ({CHL: self.NOT_SHOWN, PC1: self.NOT_ELIGIBLE}, (), "depth 2"),
                ({CHL: self.NOT_SHOWN, PC1: self.NOT_ELIGIBLE, PC2: self.NOT_ELIGIBLE}, (), "no speculation"),
                ({CHL: None}, (), "depth 1"),                                     # not judged: read as not shown
                ({CHA: None}, (), "depth 1"),
                ({PC1: None, CHL: self.NOT_SHOWN}, (), "depth 2"),                # a depth not judged: not eligible
                ({}, (N1,), "depth 2"),                                           # N1 failing: second branch, depth 2
                ({PC2: self.NOT_ELIGIBLE}, (N1,), "no speculation")):
            d = self.decide(est, set(failing))
            self.assertTrue(d["taken"], (est, failing))
            self.assertEqual(d["setting"], want, (est, failing))
            self.assertEqual(len(d["readme"]), 1, (est, failing))

    def test_the_readme_says_why(self):
        self.assertIn("depth 1 was shown more than 2 % slower than depth 2 on both sets", self.decide()["readme"][0])
        self.assertIn("could not be judged on the long set", self.decide({CHL: None})["readme"][0])
        self.assertIn("so Phase A's rule gives depth 1", self.decide({CHL: self.NOT_SHOWN})["readme"][0])
        self.assertIn(f"{N2}'s lower bound against the baseline, 1.0050, is not above 1.01",
                      self.decide({PC2: self.NOT_ELIGIBLE})["readme"][0])
        self.assertIn(f"Depth 2: depth 1 was not eligible ({N1} failed the crash rule)",
                      self.decide({}, {N1})["readme"][0])
        self.assertIn("MTP was not shown more than 1 % faster",
                      self.decide({PC2: self.NOT_ELIGIBLE, PC1: self.NOT_ELIGIBLE})["readme"][0])

    def test_no_decision_keeps_phase_hs_setting(self):
        for est, failing, gated, why in (
                ({}, (), True, "no verdicts in this run"),
                ({KN: (LOG(1.02), LOG(1.015), LOG(1.025))}, (), False, "the known negative fails"),
                ({KN: None}, (), False, "the known negative is not judged"),
                ({PC1: self.NOT_FASTER, PC2: self.NOT_FASTER}, (), False, "neither"),
                ({}, (NOSTREAM,), False, "the known negative is not judged"),
                ({}, (N1,), True, "no verdicts in this run")):
            d = self.decide(est, set(failing), gated)
            self.assertFalse(d["taken"], why)
            self.assertIn(why, d["why"])
            want = "no speculation" if NOSTREAM in failing else "depth 2"
            self.assertEqual(d["setting"], want, why)
        # one depth shown faster is enough to decide
        self.assertTrue(self.decide({PC1: self.NOT_FASTER})["taken"])
        self.assertTrue(self.decide({PC2: self.NOT_FASTER})["taken"])

    def test_a_depth_2_arm_failing_the_crash_rule_runs_later_phases_without_speculation(self):
        for arm in (N2, NOSTREAM):
            for gated in (False, True):
                d = self.decide({}, {arm}, gated)
                self.assertEqual((d["taken"], d["setting"]), (False, "no speculation"), (arm, gated))
                self.assertIn(f"{arm} failed the crash rule in Phase I", d["readme"][0])


class TheIScoring(unittest.TestCase):
    def scored(self, est=None, failing=frozenset(), gated=False, material=()):
        comps, kn = TheIDecision.comps(TheIDecision(), est, failing, gated)
        return dict(IR.predictions(comps, set(failing), gated, kn, list(material)))

    def test_a_run_without_verdicts_scores_prediction_1_alone(self):
        out = self.scored(gated=True)
        vals = list(out.values())
        self.assertTrue(vals[0].startswith("hit"), vals[0])
        self.assertTrue(all(v == "not scored: no verdicts in this run" for v in vals[1:]), vals)
        out = self.scored(gated=True, material=["x"])
        self.assertTrue(list(out.values())[0].startswith("not scored"))
        out = self.scored({KN: None}, gated=True)
        self.assertEqual(list(out.values())[0], "not scored: the known negative is not judged")
        # nor when either depth-2 arm fails the crash rule
        for arm in (N2, NOSTREAM):
            out = self.scored(gated=True, failing={arm})
            self.assertTrue(list(out.values())[0].startswith("not scored"), (arm, out))
        self.assertTrue(list(self.scored(gated=True, failing={N1}).values())[0].startswith("hit"))

    def test_a_failed_known_negative_scores_prediction_1_alone_as_a_miss(self):
        out = list(self.scored({KN: (LOG(1.02), LOG(1.015), LOG(1.025))}).values())
        self.assertTrue(out[0].startswith("miss"))
        self.assertTrue(all(v.startswith("not scored: the known negative fails") for v in out[1:]), out)

    def test_each_prediction_hit_and_missed(self):
        win = {W(a, w): (LOG(0.995), LOG(0.98), LOG(1.01)) for a in (N1, N2) for w in (2, 3)}
        q3 = {("phase h verdict", "faster"): (LOG(1.39), LOG(1.35), LOG(1.42)),
              ("phase h verdict", "eligible"): (LOG(1.39), LOG(1.35), LOG(1.42)),
              ("phase h verdict", "slower"): (LOG(0.94), LOG(0.93), LOG(0.95))}
        hit = {PC1: (LOG(1.25), LOG(1.2), LOG(1.3)), PC2: (LOG(1.3), LOG(1.25), LOG(1.35)),
               CHA: (LOG(0.95), LOG(0.93), LOG(0.97)), CHL: (LOG(0.98), LOG(0.96), LOG(0.99)), **win, **q3}
        out = list(self.scored(hit).values())
        self.assertEqual([v.split(" (")[0] for v in out], ["hit"] * 6, out)
        for change, i in (({PC1: (LOG(1.25), LOG(1.005), LOG(1.3))}, 1),      # depth 1 not eligible
                          ({PC2: (LOG(1.41), LOG(1.3), LOG(1.5))}, 2),         # rounds to 1.41
                          ({CHL: (LOG(0.98), LOG(0.96), LOG(0.979))}, 3),      # shown on the long set too
                          ({W(N2, 3): (LOG(0.995), LOG(0.991), LOG(0.999))}, 4),  # rounds to 0.99 and falls
                          ({W(N1, 2): (LOG(0.98), LOG(0.96), LOG(1.001))}, 4),    # rounds to 0.98
                          ({("phase h difference", (N1, N2)): (0.03, 0.01, 0.05)}, 5),
                          ({("phase h verdict", "slower"): (LOG(0.94), LOG(0.93), LOG(0.985))}, 5),
                          # Phase H's verdicts recur, the ratios round otherwise
                          ({PHV[0]: (LOG(1.41), LOG(1.37), LOG(1.45)), PHV[1]: (LOG(1.41), LOG(1.37), LOG(1.45))}, 5),
                          ({PHV[2]: (LOG(0.95), LOG(0.94), LOG(0.97))}, 5)):
            out = list(self.scored({**hit, **change}).values())
            self.assertTrue(out[i].startswith("miss"), (change, out[i]))
            self.assertTrue(all(v.startswith("hit") for j, v in enumerate(out) if j != i), (change, out))

    def test_a_prediction_with_an_arm_failing_or_a_comparison_not_judged_is_not_scored(self):
        out = list(self.scored({}, {N1}).values())
        self.assertIn("an arm failing the crash rule", out[1])
        self.assertIn("an arm failing the crash rule", out[3])
        out = list(self.scored({W(N1, 3): None}).values())
        self.assertTrue(out[4].startswith("not scored"), out[4])
        self.assertFalse(out[1].startswith("not scored"))

    def test_the_numbers_are_the_registrations(self):
        r = IR.registered_ranges()
        sec = TH.HB.joined(phase_i_section((ROOT / "PREREGISTRATION.md").read_text()))
        self.assertIn("depth 1 over the baseline 1.18 to 1.30, depth 2 over the baseline 1.23 to 1.39, depth 1 over "
                      "depth 2 0.94 to 0.96 over the 100 prompts and 0.97 to 0.99 over the long set", sec)
        self.assertEqual(r[3], {"pos " + N1: (1.18, 1.30), "pos " + N2: (1.23, 1.39), "all": (0.94, 0.96),
                                "long": (0.97, 0.99)})
        self.assertEqual(r[5], (0.99, 1.00))
        self.assertEqual(r[6], (1.39, 0.94))


class TheICrashRule(unittest.TestCase):
    def test_each_mtp_arm_against_the_baseline(self):
        run = IRun()
        for b in range(4):
            run.recs[("sq1", NOSTREAM, b)]["crashed"] = [IRun.crash(ORDER[i], codes=(109, 13)) for i in range(5)]
        data = run.data()
        rule = IR.crash_rule(data["attempts"])
        self.assertEqual(set(rule), {N1, N2, NOSTREAM})
        self.assertTrue(rule[NOSTREAM]["failing"])
        self.assertEqual(rule[NOSTREAM]["own"], 20)
        self.assertFalse(rule[N2]["failing"])
        self.assertEqual(rule[N2]["own"], 0)
        self.assertTrue(all(r["against"] == BASE for r in rule.values()))
        rc, text = run.report()
        self.assertIn(f"{NOSTREAM} against {BASE}: 20 own crashes", text)
        self.assertIn("later phases run without speculation", text)
        # the baseline's crashes are each arm's reference
        run = IRun()
        for b in range(4):
            run.recs[("sq1", BASE, b)]["crashed"] = [IRun.crash(ORDER[i], codes=(109, 13)) for i in range(5)]
        rule = IR.crash_rule(run.data()["attempts"])
        self.assertTrue(all(r["base"] == 20 and not r["failing"] for r in rule.values()))


def envsub(run: "IRun", a: str, b: str) -> None:
    f = run.dir / "env.txt"
    assert a in f.read_text(), a
    f.write_text(f.read_text().replace(a, b))


def retry_with(run: "IRun", **fields) -> None:
    """A retry round of spec-mtpe-n2-pr33778 at block 2 whose manifest or record differs."""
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
        for fix, why in (
                (lambda r: (r.dir / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE"),
                (lambda r: r.man.update(max_tokens=512), "sq1 manifest max_tokens is 512"),
                (lambda r: r.man.update(stream=None), "sq1 manifest stream is None"),
                (lambda r: r.man.update(client_cpus=[0, 1]), "sq1 manifest client_cpus is [0, 1]"),
                (lambda r: r.man.update(arm_streamed={a: True for a in I_ARMS}), "sq1 manifest arm_streamed"),
                (lambda r: r.man.update(request_body={}), "sq1 manifest request_body"),
                (lambda r: r.man.update(schedule_seed=20261216), "sq1 manifest schedule_seed is 20261216"),
                (lambda r: r.man.update(prompt_file_sha256="0" * 64), "ran the prompt file of sha256"),
                (lambda r: (r.dir / "env.txt").write_text((r.dir / "env.txt").read_text().replace("run: i1", "run: h1")),
                 "env.txt names run 'h1', not i1"),
                (lambda r: (r.dir / "env.txt").write_text((r.dir / "env.txt").read_text().replace(
                    "positive control: pass", "positive control: refused")),
                 "env.txt records no passing control from a Phase I load pilot"),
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
                (lambda r: envsub(r, "--expect-zeroed 2130,9751\n", "--expect\n"),
                 "env.txt does not record the offsets zeroed and every check of the card as the zeroed one"),
                (lambda r: envsub(r, "status: clean", "status: dirty"),
                 "env.txt does not record the #33778 clone at the record's tree with no file modified"),
                (lambda r: envsub(r, " 0 differences", " 1 differences"),
                 "env.txt does not record every file of both builds with its record's sha256"),
                (lambda r: r.man.update(request_limits={"all": 150}), "sq1 manifest request_limits is {'all': 150}"),
                (lambda r: retry_with(r, max_tokens=512), "retry_spec-mtpe-n2-pr33778_rep2 manifest max_tokens is 512"),
                (lambda r: retry_with(r, prompt_file_sha256="0" * 64),
                 "retry_spec-mtpe-n2-pr33778_rep2 ran the prompt file of sha256"),
                (lambda r: retry_with(r, target_sha256="u"),
                 "retry_spec-mtpe-n2-pr33778_rep2 hashed another target than sq1 did"),
                (lambda r: retry_with(r, offsets_zeroed="2000,9000"),
                 "retry_spec-mtpe-n2-pr33778_rep2 ran against other zeroed clocks than sq1"),
                (lambda r: retry_with(r, block=3), "retry_spec-mtpe-n2-pr33778_rep2/spec-mtpe-n2-pr33778__rep0.json "
                                                   "records block 3, not 2")):
            run = IRun()
            fix(run)
            rc, text = run.report()
            self.assertEqual(rc, 1, why)
            self.assertIn("No verdicts:", text)
            self.assertIn(why, text)
            self.assertIn("1. the known negative holds", text)

    def test_the_trees_prompt_file_and_the_registered_limit(self):
        f = TG.scratch() / "h_prompts.jsonl"
        f.write_bytes(IR.PROMPT_FILE.read_bytes() + b"\n")
        for patch, why in ((mock.patch.object(IR, "PROMPT_FILE", f), "bench/prompts/h_prompts.jsonl in this tree is not "
                                                                    "the registered file"),
                           (mock.patch.object(IR, "registered_limit", lambda: None),
                            "Phase I's section gives no single request limit")):
            run = IRun()
            with patch:
                rc, text = run.report()
            self.assertEqual(rc, 1, why)
            self.assertIn(why, text)
            self.assertEqual(IR.gates(run.dir, run.data()), [])


class TheIRetries(unittest.TestCase):
    def test_by_request_in_the_files_order_and_a_round_run_not_listed_again(self):
        run = IRun()
        for arm, b, t in ((N2, 2, ORDER[70]), (N2, 2, ORDER[5]), (BASE, 0, ORDER[3])):
            run.drop(arm, b, t)
        run.save()
        self.assertEqual(IR.retries(run.dir, 1), [(BASE, 0, [ORDER[3]]), (N2, 2, [ORDER[5], ORDER[70]])])
        run.retry("retry", N2, 2, [ORDER[5], ORDER[70]])
        run.save()
        self.assertEqual(IR.retries(run.dir, 2), [(BASE, 0, [ORDER[3]])])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(IR.main(["--retries", "1", str(run.dir)]), 0)
        self.assertEqual(buf.getvalue().splitlines(), [f"{BASE} 0 {ORDER[3]}"])


# ============================================================== the pilot's control ==

IC = TH._load(ROOT / "bench" / "i_control.py", "i_control_t")


class IPilotKit:
    """A Phase I load pilot as bench/run_d.sh leaves it: i1/ written by the runner against
    the fake #33778 server (BENCH_LOAD_PILOT=on, the four arms, three streamed), and the
    driver's env.txt, offsets.txt, state files and RUN_COMPLETE around it."""

    def __init__(self, peak: int | None = 23000, max_tokens: int = 1100):
        self.k = IKit(conf={"max_tokens": max_tokens})
        self.proc = self.k.run(BENCH_LOAD_PILOT="on", BENCH_ARMS=",".join(I_ARMS), BENCH_REQUEST_LIMITS=None)
        self.dir = self.k.t / "results" / "pilot" / "iload_20261217_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / "i1"))
        self.sub = self.dir / "i1"
        self.sha = "ab" * 20
        (self.dir / "env.txt").write_text(
            "date: 2026-12-17T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-i1  client cpus: 8-10  sampler cpu: 11\n"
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
        0-7, its client not on 8 to 10, and its builds' record is the kit's: those, and only
        those, are the kit's in the checks."""
        s = contextlib.ExitStack()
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
        for arm in (N2, NOSTREAM, N1):
            self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["servers"][0]["server_log_facts"]
                                                      ["spec_params"].update(n_max="3")),
                       f"{arm} instance 1: its log shows parameters")

    def test_the_manifest_is_the_registered_pilots(self):
        for key, value in (("max_tokens", 512), ("stream", None), ("nostream_suffix", "-ns"),
                           ("request_body", {}), ("arm_streamed", {a: True for a in I_ARMS})):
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
