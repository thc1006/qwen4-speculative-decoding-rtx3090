"""bench/p_control.py on a pilot the runner wrote (bench/P_HARNESS.md, item 4): each registered check both ways,
in every arm. The runner runs on tests/fake_g_server.py's Phase P behaviour, as tests.test_phase_p's do."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_n as TN
import tests.test_phase_p as TP

ROOT = Path(__file__).resolve().parents[1]
PC = TN.TH._load(ROOT / "bench" / "p_control.py", "p_control_t")
PP = TP.PP
ARMS, MTP, THINK0, LEVEL = TP.ARMS, TP.MTP, TP.THINK0, TP.LEVEL
LONG = [a for a in ARMS if a in MTP and LEVEL[a] > 1]


def tearDownModule():
    TP.tearDownModule()


class PPilotKit:
    """A Phase P load pilot the runner wrote into a pilot directory with the driver's files around it, and
    the patches that make the kit's build, files, argv and CPUs the registered ones in the checks."""

    def __init__(self, peak: int | None = 23000):
        # the warm-ups and the first requests in flight at once by the fake server's barrier, not by a sleep: the
        # control reads both overlaps
        self.k = TP.PKit({"max_tokens": 1100, "p_hold": TP.PILOT_HOLD})
        self.long = PC.PL.pilot()
        self.proc = self.k.run(timeout=900, BENCH_LOAD_PILOT="on", BENCH_ARMS=",".join(ARMS),
                               BENCH_P_PILOT_LONG=",".join(self.long))
        self.dir = self.k.t / "results" / "pilot" / "pload_20261218_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / "p1"))
        self.sha = "ab" * 20
        k = self.k
        self.reg = {"qwen4": (TN.FILES["qwen4"]["path"], TN.TM.sha_of(k.new1), k.new1.stat().st_size),
                    "qwen36": (TN.FILES["qwen36"]["path"], TN.TM.sha_of(k.q36), k.q36.stat().st_size),
                    "qwen4-second": (TN.FILES["qwen4"]["path"].replace("00001-of", "00002-of"), TN.TM.sha_of(k.new2),
                                     k.new2.stat().st_size)}
        q4, q4b = self.reg["qwen4"], self.reg["qwen4-second"]
        (self.dir / "env.txt").write_text(
            "date: 2026-12-18T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-p1  client cpus: 8-10  sampler cpu: 11\n"
            f"new model file: {q4[0]} sha256 {q4[1]} ({q4[2]} bytes)\n"
            f"its second file: {q4b[0]} sha256 {q4b[1]} ({q4b[2]} bytes)\n"
            "model check: checked: 2 files, 2 distinct, 20.0 s\n"
            f"Phase P pilot's further prompts: {','.join(self.long)}\n"
            "kernel log: read by sudo -n journalctl -k before the run\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(TN.TG.ZGATE)}\n"
            f"git: {self.sha} 0 modified tracked files\n")
        (self.dir / "offsets.txt").write_text(TN.TG.OFFSETS_TXT)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            (self.dir / f).write_text(TN.TG.ZEROED_STATE)
        (self.dir / "RUN_COMPLETE").write_text("2026-12-18T10:00:00+08:00\n")
        for arm in ARMS:
            f = self.dir / "p1" / f"{arm}__rep0.json"
            if f.exists() and peak is not None:
                r = json.loads(f.read_text())
                r["load_pilot"]["peak_mib"] = peak
                f.write_text(json.dumps(r))
        # Phase N's argv of each Qwen4 arm: the kit's level-one arms' own
        self.argv = {PP.BASE: self.record(PP.BASE)["servers"][0]["argv"],
                     PP.MTP: self.record(PP.MTP)["servers"][0]["argv"]}
        self.cpus = {s.get("cpus_allowed") for a in ARMS for s in self.record(a)["servers"]} - {None}
        man = json.loads((self.dir / "p1" / "manifest.json").read_text())
        self.client = man["client_cpus"]
        # the kit's kernel log is a file it writes, read again for 1 s, not the journal's for 10
        self.klog = (man["kernel_log_cmd"], man["xid_wait_s"])

    def record(self, arm: str, d: Path | None = None) -> dict:
        return json.loads(((d or self.dir) / "p1" / f"{arm}__rep0.json").read_text())

    def copy(self) -> Path:
        d = TN.TG.scratch() / "results" / "pilot" / self.dir.name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, fn) -> None:
        r = self.record(arm, d)
        fn(r)
        (d / "p1" / f"{arm}__rep0.json").write_text(json.dumps(r))

    def patched(self):
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(PC.NR, "registered_files", lambda: self.reg))
        s.enter_context(mock.patch.object(PC.NR.H, "h_argv", lambda man, arm: self.argv.get(arm)))
        s.enter_context(mock.patch.object(PC.NR.H, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(PC.NR, "CLIENT_CPUS", self.client))
        s.enter_context(mock.patch.object(PC.NR, "read_build", lambda: (self.k.nbuild, self.k.nrec_sha, None)))
        s.enter_context(mock.patch.object(PC, "KERNEL_LOG_CMD", self.klog[0]))
        s.enter_context(mock.patch.object(PC, "XID_WAIT_S", self.klog[1]))
        return s

    def control(self, d: Path | None = None) -> dict:
        with self.patched():
            return PC.control(d or self.dir)

    def main(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with self.patched(), contextlib.redirect_stdout(buf):
            rc = PC.main(list(argv))
        return rc, buf.getvalue()


class ThePPilotControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kit = PPilotKit()

    def fails(self, edit, why: str) -> None:
        d = self.kit.copy()
        edit(d)
        try:
            v = self.kit.control(d)
        except Exception as e:  # noqa: BLE001 - a control that crashes has not refused the pilot
            self.fail(f"the control crashed instead of failing ({why}): {type(e).__name__}: {e}")
        self.assertEqual(v["verdict"], "fail", why)
        self.assertTrue(any(why in x for x in v["reasons"]), (why, v["reasons"]))

    def srv(self, arm, fn):
        return lambda d: self.kit.edit(d, arm, lambda r: fn(r["servers"][0]))

    def rows(self, arm, fn):
        return lambda d: self.kit.edit(d, arm, lambda r: [fn(x) for x in r["rows"]])

    def test_the_kits_argv_is_the_registered_one_but_for_its_port(self):
        # the kit's patch replaces h_argv with its own level-one arms' argv, so the control's argv check compares
        # the kit with itself; here each arm's argv, put back to one slot, is the one analysis/d_report.py builds
        # for the registered run from the manifest, the kit's own port the one difference
        D = PC.NR.H.D
        man = json.loads((self.kit.dir / "p1" / "manifest.json").read_text())
        self.assertNotEqual(man["port"], D.PORT)
        for arm in ARMS:
            with self.subTest(arm=arm):
                srv = self.kit.record(arm)["servers"][0]
                one, why = PC.to_level_one(arm, srv, man["server_bin"][PC.BUILD])
                self.assertIsNone(why)
                want = D.argv_of(man, PC.base(arm))
                got = one["argv"]
                i = want.index("--port") + 1
                self.assertEqual([j for j, (a, b) in enumerate(zip(got, want)) if a != b], [i])
                self.assertEqual((len(got), got[i]), (len(want), str(man["port"])))
                if PC.level(arm) == 1 and PC.base(arm) == arm:
                    self.assertEqual(self.kit.argv[arm], srv["argv"])

    def test_the_clean_pilot_passes(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stdout[-2000:] + self.kit.proc.stderr[-2000:])
        v = self.kit.control()
        self.assertEqual((v["verdict"], v["reasons"]), ("pass", []))
        self.assertEqual(list(v["counts"]), ARMS)
        self.assertEqual(v["floor"], 0.256)
        self.assertEqual(v["further_prompts"], self.kit.long)
        self.assertEqual(len(self.kit.long), PP.PILOT_LONG)
        for arm in ARMS:
            c = v["counts"][arm]
            self.assertEqual((c["answered"], c["level"], c["instances"], c["peak_mib"]),
                             (2 + (PP.PILOT_LONG if arm in LONG else 0), LEVEL[arm], 1, 23000), arm)
            self.assertEqual(c["drafted"] > 0, arm in MTP, arm)
            self.assertEqual(len(c["memory"]), 1, arm)
        # the driver's argv (bench/run_d.sh pins the server): `taskset -c 0-7` before the build's server
        for arm in ARMS:
            argv = self.kit.record(arm)["servers"][0]["argv"]
            self.assertEqual(argv[:4], ["taskset", "-c", "0-7", str(self.kit.k.nbuild["server"])], arm)

    def test_main_writes_the_verdict_and_require_reads_it_again(self):
        d = self.kit.copy()
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        self.assertIn(f"Phase P load pilot, {d.name}: pass", out)
        self.assertTrue((d / PC.VERDICT).exists())
        with mock.patch.object(PC.G, "pilot_commit_problems", lambda a, b: []):
            rc, out = self.kit.main("--require", str(d), "--commit", "cd" * 20)
            self.assertEqual(rc, 0, out)
            v = json.loads((d / PC.VERDICT).read_text())
            v["floor"] = 0.3
            (d / PC.VERDICT).write_text(json.dumps(v))
            rc, out = self.kit.main("--require", str(d), "--commit", "cd" * 20)
        self.assertEqual(rc, 1, out)
        self.assertIn("is not what the records give now", out)

    def test_the_env_txt_records(self):
        def env(old, new):
            def edit(d):
                t = (d / "env.txt").read_text()
                self.assertEqual(t.count(old), 1, old)
                (d / "env.txt").write_text(t.replace(old, new))
            return edit
        self.fails(env("pilot: load-p1 ", "pilot: load-n1 "), "env.txt does not record a Phase P load pilot")
        self.fails(env("model check: checked: 2 files, 2 distinct", "model check: checked: 3 files, 3 distinct"),
                   "env.txt does not record Qwen4's two files hashed")
        self.fails(env("kernel log: read by sudo -n journalctl -k before the run\n", ""),
                   "env.txt does not record that the kernel log was read before the pilot")
        self.fails(env(f"further prompts: {self.kit.long[0]},", f"further prompts: {self.kit.long[1]},"),
                   "env.txt does not record bench/p_plan.py's further prompts")
        self.fails(env("git: ", "gitx: "), "env.txt records no commit")
        self.fails(lambda d: (d / "env.txt").write_text((d / "env.txt").read_text() + "Qwen3.6's file: x\n"),
                   "env.txt records Qwen3.6's file")
        self.fails(lambda d: (d / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE")
        self.fails(lambda d: (d / "p1" / "HANG.json").write_text("{}"), "the pilot stopped: a request went unanswered")

    def test_the_manifest(self):
        for key, val in (("p_run", None), ("p_pilot_long", ["x"]), ("think", "off"), ("max_tokens", 512),
                         ("arm_concurrency", {}), ("model2_suffix", "-q36")):
            def edit(d, key=key, val=val):
                f = d / "p1" / "manifest.json"
                m = json.loads(f.read_text())
                m[key] = val
                f.write_text(json.dumps(m))
            with self.subTest(key=key):
                self.fails(edit, "p1/manifest.json")

    def test_a_crash_fails_the_pilot_in_every_arm(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["crashed"].append(
                    {"tag": "x", "class": "P", "phase": "request", "kernel_log_read": False})),
                    f"{arm}: a crash in the pilot (class P, request, the kernel log unreadable)")

    def test_slots_cache_warm_up_and_in_flight(self):
        for arm in ARMS:
            n = LEVEL[arm]
            with self.subTest(arm=arm):
                self.fails(self.srv(arm, lambda s: s.__setitem__("slot_problems", ["slot 0: 2 rows, 3 tasks"])),
                           f"{arm} instance 1: its slots' counts do not match its log")
                self.fails(self.srv(arm, lambda s: s["warmup"].__setitem__("slots", [n] * n)),
                           f"{arm} instance 1: its warm-up is not {n} requests, one to each slot")
                self.fails(self.srv(arm, lambda s: s.__setitem__("degrade_lines", 1)),
                           f"{arm} instance 1: `")
                if n > 1:
                    self.fails(self.srv(arm, lambda s: s.__setitem__("kv_unified", "true")),
                               f"{arm} instance 1: its log does not show a cache for each slot")
                    self.fails(self.srv(arm, lambda s: s["server_log_facts"].__setitem__("n_slots", 1)),
                               f"{arm} instance 1: its log shows n_slots 1 and n_ctx_slot 16384, not {n}")
                    self.fails(self.srv(arm, lambda s: s["argv"].remove("-cb")), f"{arm} instance 1: its argv runs")
                if arm in LONG:
                    self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r.__setitem__(
                        "max_client_requests_in_flight", 1)),
                        f"{arm}: its pilot requests after the warm-up reached at most 1 in flight, not {n}")
                else:
                    self.fails(self.srv(arm, lambda s: s["warmup"].__setitem__("in_flight", 0)),
                               f"{arm} instance 1: at most 0 of its {n} warm-ups were in flight at once")

    def test_the_rendering_and_the_reasoning_by_thinking_state(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                other = ("<|im_start|>assistant\n<think>" if arm in THINK0
                         else "<|im_start|>assistant\n<think></think>")
                self.fails(self.srv(arm, lambda s, o=other: s["n_pilot"].__setitem__("rendered_tail", "x" + o)),
                           f"{arm} instance 1: the prompt it renders for the first prompt ends with")
                self.fails(self.srv(arm, lambda s: s["n_pilot"].__setitem__(
                    "rendered_think", not s["n_pilot"]["rendered_think"])),
                    f"{arm} instance 1: the prompt it renders for the first prompt ends with")
                if arm in THINK0:
                    self.fails(self.rows(arm, lambda x: x.__setitem__("n_reasoning_chars", 5)),
                               "thinking off, its response carries reasoning text (5 characters)")
                else:
                    self.fails(self.rows(arm, lambda x: x.__setitem__("n_reasoning_chars", 0)),
                               "its response carries no reasoning text")
                self.fails(self.rows(arm, lambda x: x.__setitem__("think", not x["think"])), "sent with thinking")
                self.fails(self.rows(arm, lambda x: x.__setitem__("slot", LEVEL[arm])), "sent to slot")
                self.fails(self.rows(arm, lambda x: x.__setitem__("wall_ms", 5)), "the row keeps ['wall_ms']")

    def test_the_acceptance_floor_for_every_mtp_arm(self):
        for arm in MTP:
            with self.subTest(arm=arm):
                def low(x):
                    if x.get("draft_n"):
                        x["draft_n_accepted"] = int(x["draft_n"] * 0.25)
                self.fails(self.rows(arm, low), f"{arm}: over its first two prompts it accepted")
        for arm in [a for a in ARMS if a not in MTP]:
            with self.subTest(arm=arm):
                self.fails(self.rows(arm, lambda x: x.__setitem__("draft_n", 3)),
                           f"{arm}: a baseline whose request drafted tokens")

    def test_the_floor_is_the_sections_and_phase_ns(self):
        self.assertEqual(PC.registered_floor(), (0.256, None))
        text = PC.section()
        self.assertEqual(text.count("at least 0.256,"), 1)
        with mock.patch.object(PC, "section", lambda: text.replace("at least 0.256,", "at least 0.2,")):
            f, why = PC.registered_floor()
        self.assertIsNone(f)
        self.assertIn("not analysis/n_predictions_output.md's 0.256", why)
        with mock.patch.object(PC, "section", lambda: ""):
            self.assertEqual(PC.registered_floor()[0], None)

    def test_a_collapse_counts_unless_the_same_prompt_collapses_the_same_way_at_one_in_flight(self):
        t = self.kit.long[0]
        # Phase N's Qwen4 responses collapse on no prompt: a collapse at two or four in flight counts
        self.assertEqual(PC.phase_n_hits(), {})

        def hit(arm, tag, rule="repeat", unit="ab"):
            def edit(d):
                def f(r):
                    for x in r["rows"]:
                        if x["tag"] == tag:
                            x["collapse"], x["collapse_unit"] = rule, unit if rule == "repeat" else None
                self.kit.edit(d, arm, f)
            return edit
        self.fails(hit(PP.arm(True, 4), t), f"{PP.arm(True, 4)} {t}: its response collapses (repeat, unit 'ab')")
        first = self.kit.record(ARMS[0])["rows"][0]["tag"]
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.fails(hit(arm, first), f"{arm} {first}: its response collapses")

        # the same prompt collapsing the same way at one in flight, thinking on: exempt, up to rotation
        def both(d):
            hit(PP.BASE, first, unit="ba")(d)
            hit(PP.arm(True, 2), first)(d)
        d = self.kit.copy()
        both(d)
        v = self.kit.control(d)
        self.assertEqual(v["verdict"], "fail")      # the baseline's own collapse is not exempted by itself
        self.assertFalse(any(PP.arm(True, 2) in x for x in v["reasons"]), v["reasons"])
        self.assertTrue(any(f"{PP.BASE} {first}: its response collapses" in x for x in v["reasons"]), v["reasons"])
        self.assertIn({"arm": PP.arm(True, 2), "tag": first, "rule": "repeat", "unit": "ab", "counts": False},
                      v["collapses"])

        # another unit, or another rule, is not the same way
        def unlike(d):
            hit(PP.BASE, first, unit="xyz")(d)
            hit(PP.arm(True, 2), first)(d)
        self.fails(unlike, f"{PP.arm(True, 2)} {first}: its response collapses")
        # the acceptance rule is exempted only by the MTP arm's own response
        def acc(d):
            hit(PP.BASE, first, rule="acceptance")(d)
            hit(PP.arm(True, 4), first, rule="acceptance")(d)
        self.fails(acc, f"{PP.arm(True, 4)} {first}: its response collapses (acceptance)")

        def acc_mtp(d):
            hit(PP.MTP, first, rule="acceptance")(d)
            hit(PP.arm(True, 4), first, rule="acceptance")(d)
        d = self.kit.copy()
        acc_mtp(d)
        v = self.kit.control(d)
        self.assertFalse(any(f"{PP.arm(True, 4)} {first}" in x for x in v["reasons"]), v["reasons"])

        # two arms at two and four in flight collapsing the same way do not exempt each other
        def levels(d):
            hit(PP.arm(True, 2), first)(d)
            hit(PP.arm(True, 4), first)(d)
        d = self.kit.copy()
        levels(d)
        v = self.kit.control(d)
        for a in (PP.arm(True, 2), PP.arm(True, 4)):
            self.assertTrue(any(f"{a} {first}: its response collapses" in x for x in v["reasons"]), (a, v["reasons"]))

        # Phase N's Qwen4 responses on the same prompt exempt it, the same way only
        for unit, exempt in (("ba", True), ("abc", False)):
            with self.subTest(unit=unit):
                d = self.kit.copy()
                hit(PP.arm(True, 2), first)(d)
                with mock.patch.object(PC, "phase_n_hits",
                                       lambda u=unit: {first: [{"rule": "repeat", "unit": u, "arm": PP.BASE}]}):
                    v = self.kit.control(d)
                self.assertEqual(v["verdict"], "fail" if not exempt else "pass", v["reasons"])

    def test_memory_and_the_log(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["load_pilot"].__setitem__(
                    "peak_mib", 23700)), f"{arm}: peak 23700 MiB, not at least 512 MiB under")
                self.fails(self.srv(arm, lambda s: s["n_pilot"].__setitem__("rss_mib", None)),
                           "its resident memory and the host's available memory are not recorded")
                self.fails(self.srv(arm, lambda s: s.__setitem__("argv", s["argv"] + ["-kvu"])),
                           f"{arm} instance 1: its argv differs from the registration")

    def test_the_step_counts_of_each_mtp_request_at_every_level(self):
        for arm in MTP:
            with self.subTest(arm=arm):
                self.fails(self.rows(arm, lambda x: x.__setitem__("log_draft_accepted", None)),
                           "its row lacks the log's step counts ['log_draft_accepted']")
                self.fails(self.rows(arm, lambda x: x.__setitem__("log_draft_generated", 0)),
                           "the log counts no draft step for it")
                if LEVEL[arm] == 1:
                    self.fails(self.rows(arm, lambda x: x.__setitem__("log_drafted", None)),
                               "its row lacks the log's step counts ['log_drafted']")
        for arm in [a for a in ARMS if a not in MTP]:
            with self.subTest(arm=arm):
                self.fails(self.rows(arm, lambda x: x.__setitem__("log_draft_generated", 4)),
                           f"{arm} ")

    def test_the_servers_log_stream_and_instances(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                def degrade(d, a=arm):
                    f = d / "p1" / self.kit.record(a, d)["servers"][0]["server_log"]
                    f.write_text(f.read_text() + "Drafts may degrade\n")
                self.fails(degrade, f"{arm} instance 1: its log shows `")
                self.fails(self.rows(arm, lambda x: x.__setitem__("stream_ok", False)), "its stream breaks")

                def two(d, a=arm):
                    def f(r):
                        s2 = json.loads(json.dumps(r["servers"][0]))
                        s2["instance"] = 2
                        r["servers"].append(s2)
                    self.kit.edit(d, a, f)
                self.fails(two, f"{arm}: 2 server instances, not one")

    def test_the_zeroed_clocks_and_the_kernel_log_command(self):
        self.fails(lambda d: (d / "gpu_state_zeroed.txt").write_text("graphics_clock_offset=100\n"),
                   "gpu_state_zeroed.txt does not show both offsets at 0")

        def man(key, val):
            def edit(d):
                f = d / "p1" / "manifest.json"
                m = json.loads(f.read_text())
                m[key] = val
                f.write_text(json.dumps(m))
            return edit
        self.fails(man("offsets_zeroed", None), "manifest.json's crash gate is")
        self.fails(man("kernel_log_cmd", "true"), "p1/manifest.json is not the registered pilot: ['kernel_log_cmd']")
        # the registered hang, the pilot's own wait, and all the prompts it sends
        self.fails(man("request_limits", {"all": 900}), "p1/manifest.json is not the registered pilot: ['request_limits']")
        self.fails(man("request_limits", None), "p1/manifest.json is not the registered pilot: ['request_limits']")
        self.fails(man("request_timeout_s", 120), "p1/manifest.json is not the registered pilot: ['request_timeout_s']")
        self.fails(man("only_tags", ["x"]), "p1/manifest.json is not the registered pilot: ['only_tags']")
        for key in ("only_tags", "pilot_set"):
            def drop(d, key=key):
                f = d / "p1" / "manifest.json"
                m = json.loads(f.read_text())
                del m[key]
                f.write_text(json.dumps(m))
            self.fails(drop, f"p1/manifest.json does not record {key}")
        # the command the control requires is the runner's default, which bench/run_d.sh leaves in place
        src = (ROOT / "bench" / "retest_runner.py").read_text(encoding="utf-8")
        self.assertIn(f'or "{PC.KERNEL_LOG_CMD}")', src)
        self.assertIn(f'XID_WAIT_S = _env_int("BENCH_XID_WAIT_S", {PC.XID_WAIT_S}, 0, 60)', src)
        drv = (ROOT / "bench" / "run_d.sh").read_text(encoding="utf-8")
        self.assertNotIn("BENCH_KERNEL_LOG_CMD", drv)
        self.assertNotIn("BENCH_XID_WAIT_S", drv)

    def test_the_queue_and_the_answers(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r.__setitem__("rows", r["rows"][1:])),
                           f"{arm}: answered ")
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r.__setitem__("queued", r["queued"][:1])),
                           f"{arm}: its queue is ")
                self.fails(lambda d, a=arm: (d / "p1" / f"{a}__rep0.json").unlink(), f"{arm}: no record")


class TheDriversArgv(unittest.TestCase):
    """The argv the driver recorded in the load pilot at 2d36292 (tests/fixtures/p_pilot_argv.json, copied from
    its records): `taskset -c 0-7 SERVER ...`. The control and the report read the server's flags after its
    binary, so taskset's -c is not read as the server's context, and each arm's argv, put back to one slot, is
    Phase N's of its Qwen4 arm on the manifest's binary and file (Phase H's argv check, the one run here)."""

    FIX = json.loads((ROOT / "tests" / "fixtures" / "p_pilot_argv.json").read_text())

    def argv_only(self, NR):
        # Phase N's check of a server, its argv comparison alone: the fixture keeps no commit, libraries or log
        return mock.patch.object(NR, "server_problem", lambda srv, arm, man, want, mapped0: None
                                 if srv.get("argv") == NR.H.h_argv(man, arm) else "its argv differs from the registration")

    def test_the_pilot_argv_passes_the_control_and_the_report(self):
        sys.path.insert(0, str(ROOT / "analysis"))
        import p_report as PR  # noqa: E402
        man = self.FIX["manifest"]
        self.assertEqual(sorted(self.FIX["servers"]), sorted(ARMS))
        for arm, srv in self.FIX["servers"].items():
            with self.subTest(arm=arm):
                self.assertEqual(srv["argv"][:3], ["taskset", "-c", "0-7"])
                with self.argv_only(PC.NR):
                    self.assertIsNone(PC.server_problem(srv, arm, man, None, None))
                with self.argv_only(PR.PC.NR):
                    why = PR.armrun_problem({"servers": [srv]}, arm, man, None, None, [])
                    # str(): no value raises here; a None, which names no problem, passes, as it should
                    self.assertFalse(str(why).startswith("its server"), why)

    def test_a_wrong_server_context_is_refused_and_tasksets_list_is_not_read_as_it(self):
        man = self.FIX["manifest"]
        for arm in [a for a in ARMS if LEVEL[a] > 1]:
            srv = self.FIX["servers"][arm]
            n = LEVEL[arm]
            with self.subTest(arm=arm):
                argv = list(srv["argv"])
                # the server's -c, after its binary (taskset's comes first)
                b = argv.index(man["server_bin"][PC.BUILD]) + 1
                k = b + argv[b:].index("-c")
                self.assertEqual(argv[b:].count("-c"), 1)
                argv[k + 1] = str(PP.CTX)
                with self.argv_only(PC.NR):
                    self.assertEqual(PC.server_problem({**srv, "argv": argv}, arm, man, None, None),
                                     f"its argv runs ['--parallel', '{n}', '-cb'] and -c ['{PP.CTX}'], not "
                                     f"--parallel {n} -cb and -c {PP.CTX * n}")
                argv = list(srv["argv"])
                argv[2] = "0-3"
                with self.argv_only(PC.NR):
                    self.assertEqual(PC.server_problem({**srv, "argv": argv}, arm, man, None, None),
                                     "its argv differs from the registration")
                with self.argv_only(PC.NR):
                    self.assertEqual(PC.server_problem({**srv, "argv": srv["argv"][3:]}, arm, man, None, None),
                                     "its argv differs from the registration")
                with self.argv_only(PC.NR):
                    self.assertEqual(PC.server_problem(srv, arm, {**man, "server_bin": {}}, None, None),
                                     "its argv does not run the build's server None")


if __name__ == "__main__":
    unittest.main()
