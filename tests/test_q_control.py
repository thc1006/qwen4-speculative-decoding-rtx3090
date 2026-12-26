"""bench/q_control.py on a pilot the runner wrote (bench/Q_HARNESS.md, item 5): each check both ways, in every
arm. The runner runs on tests/fake_g_server.py's Phase Q behaviour, as tests.test_phase_q's do."""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_n as TN
import tests.test_phase_q as TQ

ROOT = Path(__file__).resolve().parents[1]
QC = TN.TH._load(ROOT / "bench" / "q_control.py", "q_control_t")
ARMS, MTP, PROB, T0 = TQ.ARMS, TQ.MTP, TQ.PROB, TQ.T0
REPS = TQ.QPL.PILOT_REPEATS
FLOOR = 0.2
SUB = QC.SUB


def tearDownModule():
    TQ.tearDownModule()


class QPilotKit:
    """A Phase Q load pilot the runner wrote into a pilot directory with the driver's files around it, and the
    patches that make the kit's build, files, argv, CPUs, design and floors the registered ones in the checks."""

    def __init__(self, peak: int | None = 23000):
        self.k = TQ.QKit()
        self.tags = TQ.QPL.pilot()
        self.proc = self.k.run(timeout=900, BENCH_LOAD_PILOT="on", BENCH_ARMS=",".join(ARMS),
                               BENCH_REPEATS=str(REPS))
        self.dir = self.k.t / "results" / "pilot" / "qload_20261223_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / SUB))
        self.sha = "ab" * 20
        k = self.k
        self.reg = {"qwen4": (TN.FILES["qwen4"]["path"], TN.TM.sha_of(k.new1), k.new1.stat().st_size),
                    "qwen36": (TN.FILES["qwen36"]["path"], TN.TM.sha_of(k.q36), k.q36.stat().st_size),
                    "qwen4-second": (TN.FILES["qwen4"]["path"].replace("00001-of", "00002-of"), TN.TM.sha_of(k.new2),
                                     k.new2.stat().st_size)}
        q4, q4b = self.reg["qwen4"], self.reg["qwen4-second"]
        (self.dir / "env.txt").write_text(
            "date: 2026-12-23T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-q1  client cpus: 8-10  sampler cpu: 11\n"
            f"new model file: {q4[0]} sha256 {q4[1]} ({q4[2]} bytes)\n"
            f"its second file: {q4b[0]} sha256 {q4b[1]} ({q4b[2]} bytes)\n"
            "model check: checked: 2 files, 2 distinct, 20.0 s\n"
            "Phase Q design: 8x8\n"
            f"Phase Q pilot's prompts: {','.join(self.tags)}, each arm {REPS} times\n"
            "kernel log: read by sudo -n journalctl -k before the run\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(TN.TG.ZGATE)}\n"
            f"git: {self.sha} 0 modified tracked files\n")
        (self.dir / "offsets.txt").write_text(TN.TG.OFFSETS_TXT)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            (self.dir / f).write_text(TN.TG.ZEROED_STATE)
        (self.dir / "RUN_COMPLETE").write_text("2026-12-23T10:00:00+08:00\n")
        for arm in ARMS:
            for rep in range(REPS):
                f = self.dir / SUB / f"{arm}__rep{rep}.json"
                if f.exists() and peak is not None:
                    r = json.loads(f.read_text())
                    r["load_pilot"]["peak_mib"] = peak
                    f.write_text(json.dumps(r))
        # Phase N's argv of each Phase N arm at a depth: the kit's greedy arm's at that depth
        self.argv = {}
        for arm in ARMS:
            if arm not in PROB:
                self.argv.setdefault(TQ.QPL.arm_spec(arm)["n_arm"], self.record(arm)["servers"][0]["argv"])
        self.cpus = {s.get("cpus_allowed") for a in ARMS for s in self.record(a)["servers"]} - {None}
        man = json.loads((self.dir / SUB / "manifest.json").read_text())
        self.client = man["client_cpus"]
        self.klog = (man["kernel_log_cmd"], man["xid_wait_s"])
        self.floors = {a: FLOOR for a in MTP}

    def record(self, arm: str, rep: int = 0, d: Path | None = None) -> dict:
        return json.loads(((d or self.dir) / SUB / f"{arm}__rep{rep}.json").read_text())

    def copy(self) -> Path:
        d = TN.TG.scratch() / "results" / "pilot" / self.dir.name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, fn, rep: int = 0) -> None:
        r = self.record(arm, rep, d)
        fn(r)
        (d / SUB / f"{arm}__rep{rep}.json").write_text(json.dumps(r))

    def edit_log(self, d: Path, arm: str, fn, rep: int = 0) -> None:
        s = self.record(arm, rep, d)["servers"][0]
        f = d / SUB / s["server_log"]
        f.write_text(fn(f.read_text()))

    def patched(self, floors: bool = True):
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(QC.NR, "registered_files", lambda: self.reg))
        s.enter_context(mock.patch.object(QC.QR.H, "h_argv", lambda man, arm: self.argv.get(arm)))
        s.enter_context(mock.patch.object(QC.QR.H, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(QC.NR, "CLIENT_CPUS", self.client))
        s.enter_context(mock.patch.object(QC.NR, "read_build", lambda: (self.k.nbuild, self.k.nrec_sha, None)))
        s.enter_context(mock.patch.object(QC, "KERNEL_LOG_CMD", self.klog[0]))
        s.enter_context(mock.patch.object(QC, "XID_WAIT_S", self.klog[1]))
        s.enter_context(mock.patch.object(QC.QPL, "design", lambda text=None: "8x8"))
        if floors:
            s.enter_context(mock.patch.object(QC, "registered_floors", lambda sec=None: (dict(self.floors), None)))
        return s

    def control(self, d: Path | None = None) -> dict:
        with self.patched():
            return QC.control(d or self.dir)

    def main(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with self.patched(), contextlib.redirect_stdout(buf):
            rc = QC.main(list(argv))
        return rc, buf.getvalue()


class TheQPilotControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kit = QPilotKit()

    def fails(self, edit, why: str) -> None:
        d = self.kit.copy()
        edit(d)
        try:
            v = self.kit.control(d)
        except Exception as e:  # noqa: BLE001 - a control that crashes has not refused the pilot
            self.fail(f"the control crashed instead of failing ({why}): {type(e).__name__}: {e}")
        self.assertEqual(v["verdict"], "fail", why)
        self.assertTrue(any(why in x for x in v["reasons"]), (why, v["reasons"]))

    def passes(self, edit) -> None:
        d = self.kit.copy()
        edit(d)
        v = self.kit.control(d)
        self.assertEqual((v["verdict"], v["reasons"]), ("pass", []))

    def test_the_clean_pilot_passes(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stdout[-2000:] + self.kit.proc.stderr[-2000:])
        v = self.kit.control()
        self.assertEqual((v["verdict"], v["reasons"]), ("pass", []))
        self.assertEqual(v["design"], "8x8")
        self.assertEqual(list(v["counts"]), ARMS)
        for arm in ARMS:
            self.assertEqual([c["repeat"] for c in v["counts"][arm]], list(range(REPS)), arm)
            for c in v["counts"][arm]:
                self.assertEqual((c["answered"], c["instances"], c["peak_mib"]), (2, 1, 23000), arm)
                self.assertEqual(c["drafted"] > 0, arm in MTP, arm)
                self.assertEqual(c["floor"], FLOOR if arm in MTP else None, arm)
            for t in self.kit.tags:
                self.assertEqual(v["reproducibility"][f"{arm} {t}"], "same")
        self.assertEqual(sorted(v["kn3_pilot"]), sorted(self.kit.tags))

    def test_main_writes_the_verdict_and_require_reads_it_again(self):
        d = self.kit.copy()
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        self.assertIn(f"Phase Q load pilot, {d.name}: pass (design 8x8)", out)
        with mock.patch.object(QC.G, "pilot_commit_problems", lambda a, b: []):
            rc, out = self.kit.main("--require", str(d), "--commit", "cd" * 20)
            self.assertEqual(rc, 0, out)
            v = json.loads((d / QC.VERDICT).read_text())
            v["floors"] = {}
            (d / QC.VERDICT).write_text(json.dumps(v))
            rc, out = self.kit.main("--require", str(d), "--commit", "cd" * 20)
        self.assertEqual(rc, 1, out)
        self.assertIn("is not what the records give now", out)

    def test_the_env_txt_records(self):
        def env(old, new):
            def edit(d):
                t = (d / "env.txt").read_text()
                self.assertIn(old, t)
                (d / "env.txt").write_text(t.replace(old, new))
            return edit
        for old, new, why in (("pilot: load-q1", "pilot: load-p1", "does not record a Phase Q load pilot"),
                              ("Phase Q design: 8x8", "Phase Q design: 6x6", "does not record the registered design"),
                              (f"each arm {REPS} times", "each arm 1 times", "pilot prompts and repeats"),
                              ("kernel log: read", "kernel log: unread", "kernel log was read before"),
                              ("model check: checked: 2 files", "model check: checked: 3 files", "Qwen4's two files"),
                              ("date:", "Qwen3.6's file: x\ndate:", "records Qwen3.6's file")):
            with self.subTest(why=why):
                self.fails(env(old, new), why)

    def test_the_manifest(self):
        for key, val in (("q_run", None), ("llama_trace", False), ("repeats", 1), ("temperature", 0.0),
                         ("arm_env", {}), ("q_design", "8x8"), ("arm_sampling", {}), ("p_run", True)):
            def edit(d, key=key, val=val):
                f = d / SUB / "manifest.json"
                m = json.loads(f.read_text())
                m[key] = val
                f.write_text(json.dumps(m))
            with self.subTest(key=key):
                self.fails(edit, f"{SUB}/manifest.json")

    def test_a_crash_or_a_missing_arm_run_fails_the_pilot_in_every_arm(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.fails(lambda d, a=arm: self.kit.edit(d, a, lambda r: r["crashed"].append(
                    {"tag": self.kit.tags[1], "class": "P", "phase": "request"}), 1),
                    f"{arm} rep1: a crash in the pilot (class P, request)")
                self.fails(lambda d, a=arm: (d / SUB / f"{a}__rep1.json").unlink(), f"{arm} rep1: no record")

    def test_every_sampling_line_is_the_arms(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                if arm in T0:
                    self.fails(lambda d, a=arm: self.kit.edit_log(d, a, lambda t: t.replace("temp = 0.000",
                                                                                            "temp = 1.000", 2)),
                               f"{arm} rep0 instance 1: its log's sampling line 1 (a request) is not its arm's: temp 1.0")
                else:
                    def lie(t):
                        i = [m.start() for m in re.finditer("top_k = 20", t)][2]
                        return t[:i] + "top_k = 21" + t[i + len("top_k = 20"):]
                    self.fails(lambda d, a=arm: self.kit.edit_log(d, a, lie),
                               f"{arm} rep0 instance 1: its log's sampling line 2 (a request) is not its arm's: top_k 21")
                    self.fails(lambda d, a=arm: self.kit.edit_log(d, a, lambda t: t.replace("min_p = 0.050",
                                                                                            "min_p = 0.000", 1)),
                               f"{arm} rep0 instance 1: its log's sampling line 0 (the warm-up) is not its arm's")
                # a request's whole block gone: its line and its values
                self.fails(lambda d, a=arm: self.kit.edit_log(d, a, lambda t: re.sub(
                    r"[^\n]*sampler params: \n[^\n]*\n[^\n]*temp = [0-9.]+\n", "", t, count=1)),
                           f"{arm} rep0 instance 1: its log holds 2 sampling lines, not one for the warm-up")

    def test_the_servers_props_the_trace_and_the_draft_sampling(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                srv = (lambda a, fn: lambda d: self.kit.edit(d, a, lambda r: fn(r["servers"][0])))
                self.fails(srv(arm, lambda s: s["props_sampling"].update(top_k=40)), "its /props gives top_k 40")
                self.fails(srv(arm, lambda s: s.update(server_env={})), "does not hold LLAMA_TRACE=1")
                self.fails(srv(arm, lambda s: s["server_env"].update(GGML_X="1")), "its server's environment shows")
                flip = "greedy" if arm in PROB else "probabilistic"

                def ds(s, flip=flip):
                    s["argv"][s["argv"].index("--spec-draft-sampling") + 1] = flip
                self.fails(srv(arm, ds), "its argv does not run --spec-draft-sampling")
                if arm in MTP:
                    self.fails(lambda d, a=arm: self.kit.edit_log(d, a, lambda t: re.sub(
                        r"(?m)^.*accepted\s+\d+/\s*\d+ draft tokens\n", "", t)), "the detector is not live")
                    self.fails(lambda d, a=arm: self.kit.edit_log(d, a, lambda t: t + (
                        "slot update_slots: id  0 | task 9 | accepted  0/ 2 draft tokens (restore checkpoint)\n")),
                        f"{arm} rep0 instance 1: its log holds 1 `(restore checkpoint)` lines")
                else:
                    self.fails(lambda d, a=arm: self.kit.edit_log(d, a, lambda t: t + (
                        "slot update_slots: id  0 | task 9 | accepted  1/ 1 draft tokens\n")),
                        f"{arm} rep0 instance 1: a baseline whose log holds 1 `accepted` lines")

    def test_the_rows_record_the_arms_sampling_and_kn1_and_no_time(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                rows = (lambda a, fn: lambda d: self.kit.edit(d, a, lambda r: [fn(x) for x in r["rows"]]))
                self.fails(rows(arm, lambda x: x["sampling"].update(seed=7)), f"{arm} rep0 {self.kit.tags[0]}: the "
                                                                              f"row records")
                self.fails(rows(arm, lambda x: x.update(kn1_excluded=True)), "the row records")
                self.fails(rows(arm, lambda x: x.update(q_round=1)), "the row records")
                self.fails(rows(arm, lambda x: x.update(predicted_ms=12.0)), "the row keeps ['predicted_ms']")
                self.fails(rows(arm, lambda x: x.update(n_reasoning_chars=0)), "carries no reasoning text")

    def test_the_acceptance_floor_for_every_mtp_arm_in_each_arm_run(self):
        for arm in MTP:
            with self.subTest(arm=arm):
                def low(r):
                    for x in r["rows"]:
                        x["draft_n_accepted"] = int(x["draft_n"] * FLOOR) - 1
                self.fails(lambda d, a=arm: self.kit.edit(d, a, low, 1),
                           f"{arm} rep1: over the pilot's prompts it accepted")

                def at(r):
                    for x in r["rows"]:
                        x["draft_n_accepted"] = x["draft_n"]
                self.passes(lambda d, a=arm: self.kit.edit(d, a, at, 1))

    def test_a_matrix_the_runner_marked_failed_fails_the_pilot(self):
        said = '{"problems": ["a model file changed while the matrix ran", "x y"]}'
        why = f"{SUB}/RUN_FAILED.json: a model file changed while the matrix ran; x y"

        def failed(d):
            (d / SUB / "RUN_COMPLETE.json").unlink()
            (d / SUB / "RUN_FAILED.json").write_text(said)
        self.fails(failed, why)
        self.fails(lambda d: (d / SUB / "RUN_FAILED.json").write_text(said), why)
        for unread in ("[1]", '{"problems": 1}', "{", '{"problems": []}'):
            with self.subTest(marker=unread):
                self.fails(lambda d, x=unread: (d / SUB / "RUN_FAILED.json").write_text(x),
                           f"{SUB}/RUN_FAILED.json: no problem read")
        self.fails(lambda d: (d / SUB / "RUN_COMPLETE.json").unlink(), "the runner wrote neither")

    def test_the_manifests_model_files_are_the_registered(self):
        for key in ("target_files", "alt_target_files"):
            with self.subTest(key=key):
                def zero(d, k=key):
                    f = d / SUB / "manifest.json"
                    man = json.loads(f.read_text())
                    man[k][0]["sha256"] = "0" * 64
                    f.write_text(json.dumps(man))
                self.fails(zero, f"{SUB}/manifest.json: {key} hash to")

    def test_an_arm_with_no_texts_is_not_said_to_answer_alike(self):
        d = self.kit.copy()
        for arm in ARMS[1:]:
            for rep in range(REPS):
                (d / SUB / f"{arm}__rep{rep}.json").unlink()
        v = self.kit.control(d)
        self.assertEqual(v["verdict"], "fail")
        self.assertFalse([x for x in v["reasons"] if "alike" in x or "answers every pilot prompt as" in x])
        self.assertTrue([x for x in v["reasons"] if x.startswith("no pilot prompt has texts of both arms 1 and 2")])
        self.assertTrue([x for x in v["reasons"] if x.startswith("no pilot prompt has texts of both ") and "-prob" in x])

    def test_each_prompts_text_is_the_same_in_an_arms_two_arm_runs(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                def other(r):
                    r["rows"][1]["text_sha256"] = "0" * 64
                d = self.kit.copy()
                self.kit.edit(d, arm, other, 1)
                v = self.kit.control(d)
                key = f"{arm} {self.kit.tags[1]}"
                self.assertEqual((v["verdict"], v["reproducibility"][key]), ("fail", "differs"))
                self.assertIn(f"{key}: its text is not the same in the arm's {REPS} arm-runs, each from a request "
                              f"KN1's rule would take", v["reasons"])

    def test_only_two_requests_kn1_would_take_show_a_text_that_differs(self):
        """Phase Q's section runs no phase only for a difference between two requests KN1's rule would take; a
        crash's resend and the like fail the pilot without that."""
        t = self.kit.tags[1]
        cases = {"kn1 excluded": lambda x: x.update(kn1_excluded=True),
                 "on another server": lambda x: x.update(server_instance=2),
                 "a broken stream": lambda x: x.update(stream_answered=False, stream_ok=False),
                 "not streamed": lambda x: x.update(streamed=False),
                 "no tokens": lambda x: x.update(predicted_n=0),
                 "a degraded draft": lambda x: x.update(degrade_lines=1),
                 "another body": lambda x: x["sampling"].update(seed=7),
                 "another sampling line": lambda x: x.update(log_sampling=None)}
        for arm in (ARMS[0], MTP[0]):
            def check(edit, name):
                d = self.kit.copy()
                edit(d)
                v = self.kit.control(d)
                with self.subTest(arm=arm, case=name):
                    self.assertEqual((v["verdict"], v["reproducibility"][f"{arm} {t}"]), ("fail", "not compared"))
                    self.assertFalse([x for x in v["reasons"] if "each from a request KN1's rule would take" in x])
                    self.assertTrue([x for x in v["reasons"] if x.startswith(f"{arm} {t}: its text is not shown the same")])
            for name, spoil in cases.items():
                def one(r, spoil=spoil):
                    r["rows"][1]["text_sha256"] = "0" * 64
                    spoil(r["rows"][1])
                check(lambda d, fn=one: self.kit.edit(d, arm, fn, 1), name)

            def cold(r):
                r["rows"][1]["text_sha256"] = "0" * 64
                r["servers"][0]["warmup"] = {"ok": False}
            check(lambda d: self.kit.edit(d, arm, cold, 1), "a server with no warm-up")
            check(lambda d: (d / SUB / f"{arm}__rep1.json").unlink(), "a missing arm-run")

    def test_a_window_not_placed_does_not_hide_a_text_that_differs(self):
        """The run's rules read no window, so KN1 would take such a request and its difference ends the phase."""
        t = self.kit.tags[1]
        for arm in (ARMS[0], MTP[0]):
            def unplaced(r):
                r["rows"][1]["text_sha256"] = "0" * 64
                r["rows"][1]["windows"][0].update(reached=True, placed=False)
            d = self.kit.copy()
            self.kit.edit(d, arm, unplaced, 1)
            v = self.kit.control(d)
            with self.subTest(arm=arm):
                self.assertEqual((v["verdict"], v["reproducibility"][f"{arm} {t}"]), ("fail", "differs"))
                self.assertTrue([x for x in v["reasons"] if "its end was not placed" in x])

    def test_seed_43_shows_in_the_texts(self):
        def same(d):
            for rep in range(REPS):
                a1 = self.kit.record(ARMS[0], rep, d)
                self.kit.edit(d, ARMS[1], lambda r: [x.update(text_sha256=y["text_sha256"])
                                                     for x, y in zip(r["rows"], a1["rows"])], rep)
        self.fails(same, "arms 1 and 2 answer every pilot prompt alike: nothing shows that seed 43 took effect")
        self.assertEqual(self.kit.control()["seed_differs"], self.kit.tags)

    def test_probabilistic_drafting_shows_in_the_texts(self):
        for arm in PROB:
            greedy = arm.removesuffix("-prob")
            with self.subTest(arm=arm):
                def same(d, arm=arm, greedy=greedy):
                    for rep in range(REPS):
                        g = self.kit.record(greedy, rep, d)
                        self.kit.edit(d, arm, lambda r: [x.update(text_sha256=y["text_sha256"])
                                                         for x, y in zip(r["rows"], g["rows"])], rep)
                self.fails(same, f"{arm} answers every pilot prompt as {greedy} does: nothing shows that "
                                 "probabilistic drafting took effect")
                # one prompt answered otherwise is enough
                d = self.kit.copy()
                same(d)
                for rep in range(REPS):
                    self.kit.edit(d, arm, lambda r: r["rows"][0].update(text_sha256="f" * 64), rep)
                got = self.kit.control(d)
                self.assertFalse([x for x in got["reasons"] if "probabilistic drafting took effect" in x], got["reasons"])

    def test_the_recorded_warm_up_sampling_line(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                key = "temp" if arm in T0 else "top_k"
                self.fails(lambda d, a=arm, k=key: self.kit.edit(
                    d, a, lambda r: r["servers"][0]["log_sampling_warmup"].update({k: 0.5 if k == "temp" else 21})),
                    f"{arm} rep0 instance 1: its warm-up's sampling line, as the runner recorded it, is not its arm's")

    def test_the_sampling_line_recorded_on_each_row(self):
        for arm in ARMS:
            key, value = ("temp", 0.5) if arm in T0 else ("top_k", 21)
            for edit, why in ((lambda r, k=key, v=value: r["rows"][1]["log_sampling"].update({k: v}), f"{key} "),
                              (lambda r: r["rows"][1].update(log_sampling=None), "no sampler params line")):
                with self.subTest(arm=arm, why=why):
                    self.fails(lambda d, a=arm, e=edit: self.kit.edit(d, a, e),
                               f"its sampling line, as the runner recorded it on the row, is not its arm's: {why}")

    def test_every_sampling_default_of_props(self):
        for key, val in (("repeat_penalty", 1.1), ("presence_penalty", 0.5), ("dry_multiplier", 0.8),
                         ("xtc_probability", 0.5), ("typical_p", 0.9), ("top_n_sigma", 1.0), ("mirostat", 2),
                         ("frequency_penalty", None)):
            with self.subTest(key=key):
                self.fails(lambda d, k=key, v=val: self.kit.edit(
                    d, ARMS[3], lambda r: r["servers"][0]["props_sampling"].update({k: v})),
                    f"its /props gives {key} {val!r}" if val is None else f"its /props gives {key} {val}")

    def test_memory_and_the_log(self):
        self.fails(lambda d: self.kit.edit(d, ARMS[3], lambda r: r["load_pilot"].update(peak_mib=23700)),
                   f"{ARMS[3]} rep0: peak 23700 MiB, not at least 512 MiB under")
        self.fails(lambda d: self.kit.edit_log(d, ARMS[4], lambda t: t + "Drafts may degrade\n"), "Drafts may degrade")


def fixture_sec() -> str:
    """The section printed from the fixture itself (`--fixture`): it names a summary under tests/."""
    import subprocess
    import sys
    p = subprocess.run([sys.executable, str(ROOT / "analysis" / "q_predictions.py"), "--probe",
                        str(ROOT / "tests" / "fixtures" / "q_probe_fixture"), "--fixture", "--section"],
                       capture_output=True, text=True, timeout=300, cwd=ROOT)
    return " ".join(p.stdout.split())


class TheRegisteredFloors(unittest.TestCase):
    """The floors from Phase Q's section, each the one analysis/q_predictions.py prints from the probe summary
    the section names by its sha256; arm 8 Phase N's pilot floor at depth 2."""

    def test_the_sections_floors_are_read_and_held_to_the_probe(self):
        sec = " ".join(TQ.fixture_section().split())
        got, why = QC.registered_floors(sec)
        self.assertIsNone(why)
        summary, _ = QC.Q.read_probe(ROOT / "tests" / "fixtures" / "q_probe_fixture", fixture_ok=True)
        for arm, typ in QC.Q.ARMS:
            if typ in QC.Q.MTP_TYPES:
                want = float(f"{0.5 * summary['C']['types'][typ]['acceptance']:.3f}")
                self.assertEqual(got[arm], want, arm)
        self.assertEqual(got[ARMS[7]], float(QC.PP.n_pilot_acceptance()["floor"]))
        self.assertEqual(sorted(got), sorted(MTP))
        m = re.search(r"n1 (\d\.\d{3})", sec)
        for new, reason in ((sec.replace(m.group(0), "n1 0.999", 1), "gives the floors"),
                            (re.sub(r"sha256 `[0-9a-f]{64}`, in", "sha256 `" + "0" * 64 + "`, in", sec, count=1),
                             "not the section's"),
                            (sec.replace("for its type:", "for each type:", 1), "does not give the pilot's floors"),
                            ("", "no `## Phase Q:` section"),
                            (fixture_sec(), "is a test fixture")):
            with self.subTest(reason=reason):
                got, why = QC.registered_floors(new)
                self.assertIsNone(got)
                self.assertIn(reason, why)


if __name__ == "__main__":
    unittest.main()
