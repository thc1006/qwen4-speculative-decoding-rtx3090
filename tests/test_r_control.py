"""bench/r_control.py on a load pilot the runner wrote (bench/R_HARNESS.md): each registered check both ways,
which failures are final, when one more pilot may run, and what a run's env.txt says of it. The runner runs on
tests/fake_g_server.py's Phase P behaviour with Phase R's two files, as tests.test_phase_r's do.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import unittest
from pathlib import Path
from unittest import mock

import tests.test_phase_r as TR

ROOT = Path(__file__).resolve().parents[1]
TP = TR.TP
TN = TP.TN
TG = TN.TG
RC = TN.TH._load(ROOT / "bench" / "r_control.py", "r_control_t")
R = RC.R
ARMS = list(R.ARMS)
KEY = {R.arm(k, c): k for c in R.CONDITIONS for k in R.KEYS}
LEVEL = {R.arm(k, c): R.LEVEL[c] for c in R.CONDITIONS for k in R.KEYS}
THINK0 = [R.arm(k, "off") for k in R.KEYS]
DEPTH = {"base": 0, "old1": 1, "new1": 1, "new2": 2}
OLD = [a for a in ARMS if KEY[a] == "old1"]
MTP = [a for a in ARMS if KEY[a] != "base"]
LONG = [a for a in MTP if LEVEL[a] > 1]
FLOORS = {"old1": 0.360, "new1": 0.341, "new2": 0.256}
NAME = "rload_20261227_000000"


def tearDownModule():
    TR.tearDownModule()


class RPilotKit:
    """A Phase R load pilot the runner wrote into a pilot directory with the driver's files around it, and the
    patches that make the kit's build, files, port and CPUs the registered ones in the checks. Each arm's argv
    is held to the one analysis/d_report.py builds, the kit's port in it."""

    def __init__(self):
        # two tokens a step: a depth-1 response then accepts every drafted token and a depth-2 one half, both over
        # their floors (the fake's default pattern gives a third at depth 1, under them)
        self.k = TR.RKit({"max_tokens": 1100, "p_hold": TP.PILOT_HOLD, "stream": {"pattern": [2]}})
        self.t = self.k.t
        self.long = RC.RPL.pilot()
        self.proc = self.k.run(timeout=900, BENCH_LOAD_PILOT="on", BENCH_ARMS=",".join(ARMS),
                               BENCH_P_PILOT_LONG=",".join(self.long))
        self.dir = self.t / "results" / "pilot" / NAME
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / "r1"))
        self.sha = "ab" * 20
        k = self.k
        here = {"qwen4-old": k.old1, "qwen4-old-second": k.old2, "qwen4": k.new1, "qwen4-second": k.new2}
        self.files = [(m, path, TN.TM.sha_of(here[m]), here[m].stat().st_size) for m, path, _, _ in RC.RPL.files()]
        line = {m: f"{path} sha256 {sha} ({size} bytes)" for m, path, sha, size in self.files}
        (self.dir / "env.txt").write_text(
            "date: 2026-12-27T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-r1  client cpus: 8-10  sampler cpu: 11\n"
            f"old model file: {line['qwen4-old']}\n"
            f"new model file: {line['qwen4']}\n"
            f"its second file: {line['qwen4-second']}\n"
            "model check: checked: 4 files, 3 distinct, 20.0 s\n"
            f"Phase R pilot's further prompts: {','.join(self.long)}\n"
            "kernel log: read by sudo -n journalctl -k before the run\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(TG.ZGATE)}\n"
            f"git: {self.sha} 0 modified tracked files\n")
        (self.dir / "offsets.txt").write_text(TG.OFFSETS_TXT)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            (self.dir / f).write_text(TG.ZEROED_STATE)
        (self.dir / "RUN_COMPLETE").write_text("2026-12-27T10:00:00+08:00\n")
        for arm in ARMS:
            f = self.dir / "r1" / f"{arm}__rep0.json"
            if f.exists():
                r = json.loads(f.read_text())
                r["load_pilot"]["peak_mib"] = 23000
                f.write_text(json.dumps(r))
        man = json.loads((self.dir / "r1" / "manifest.json").read_text())
        self.port, self.client = man["port"], man["client_cpus"]
        self.cpus = {s.get("cpus_allowed") for a in ARMS for s in self.record(a)["servers"]} - {None}
        # the kit's kernel log is a file it writes, read again for 1 s, not the journal's for 10
        self.klog = (man["kernel_log_cmd"], man["xid_wait_s"])

    def record(self, arm: str, d: Path | None = None) -> dict:
        return json.loads(((d or self.dir) / "r1" / f"{arm}__rep0.json").read_text())

    def copy(self, root: Path | None = None, name: str = NAME) -> Path:
        d = (root or TG.scratch() / "results" / "pilot") / name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, fn) -> None:
        r = self.record(arm, d)
        fn(r)
        (d / "r1" / f"{arm}__rep0.json").write_text(json.dumps(r))

    def patched(self):
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(RC.RPL, "files", lambda: self.files))
        s.enter_context(mock.patch.object(RC.D, "PORT", self.port))
        s.enter_context(mock.patch.object(RC.H, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(RC.NR, "CLIENT_CPUS", self.client))
        s.enter_context(mock.patch.object(RC.NR, "read_build", lambda: (self.k.nbuild, self.k.nrec_sha, None)))
        s.enter_context(mock.patch.object(RC, "KERNEL_LOG_CMD", self.klog[0]))
        s.enter_context(mock.patch.object(RC, "XID_WAIT_S", self.klog[1]))
        return s

    def control(self, d: Path | None = None) -> dict:
        with self.patched():
            return RC.control(d or self.dir)

    def history(self, root: Path) -> list[str]:
        with self.patched():
            return RC.history(root)

    def main(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with self.patched(), contextlib.redirect_stdout(buf):
            rc = RC.main(list(argv))
        return rc, buf.getvalue()


_CACHE = TG.Cached(lambda: RPilotKit())


class Pilot(unittest.TestCase):
    """What the tests of a pilot's records share."""

    @classmethod
    def setUpClass(cls):
        cls.kit = _CACHE.kit()

    def verdict(self, edit, what: str) -> dict:
        d = self.kit.copy()
        edit(d)
        try:
            return self.kit.control(d)
        except Exception as e:  # noqa: BLE001 - a control that crashes has not refused the pilot
            self.fail(f"the control crashed instead of failing ({what}): {type(e).__name__}: {e}")

    def fails(self, edit, why: str, kind: str = "") -> None:
        """The edited pilot fails for `why`, a reason of `kind`: "final", "spends" or neither ("")."""
        v = self.verdict(edit, why)
        self.assertEqual(v["verdict"], "fail", why)
        got = [x for x in v["reasons"] if why in x]
        self.assertTrue(got, (why, v["reasons"]))
        for x in got:
            self.assertEqual((x in v["final"], x in v["spends"]), (kind == "final", kind == "spends"), x)

    def passes(self, edit) -> dict:
        v = self.verdict(edit, "a passing pilot")
        self.assertEqual((v["verdict"], v["reasons"]), ("pass", []))
        return v

    def srv(self, arm, fn):
        return lambda d: self.kit.edit(d, arm, lambda r: fn(r["servers"][0]))

    def rec(self, arm, fn):
        return lambda d: self.kit.edit(d, arm, fn)

    def rows(self, arm, fn):
        return lambda d: self.kit.edit(d, arm, lambda r: [fn(x) for x in r["rows"]])

    def man(self, fn):
        def edit(d):
            f = d / "r1" / "manifest.json"
            m = json.loads(f.read_text())
            fn(m)
            f.write_text(json.dumps(m))
        return edit


class TheCleanPilot(Pilot):
    def test_it_passes_with_each_arms_own_file_and_depth(self):
        self.assertEqual(self.kit.proc.returncode, 0, self.kit.proc.stdout[-2000:] + self.kit.proc.stderr[-2000:])
        v = self.kit.control()
        self.assertEqual((v["verdict"], v["reasons"], v["final"], v["spends"]), ("pass", [], [], []))
        self.assertEqual(list(v["counts"]), ARMS)
        self.assertEqual(v["floors"], FLOORS)
        self.assertEqual(v["further_prompts"], self.kit.long)
        self.assertEqual(len(self.kit.long), TR.TP.PP.PILOT_LONG)
        for arm in ARMS:
            with self.subTest(arm=arm):
                c = v["counts"][arm]
                self.assertEqual((c["answered"], c["level"], c["think"], c["instances"], c["peak_mib"]),
                                 (2 + (20 if arm in LONG else 0), LEVEL[arm], arm not in THINK0, 1, 23000))
                self.assertEqual(c["drafted"] > 0, arm in MTP)
                argv = self.kit.record(arm)["servers"][0]["argv"]
                self.assertEqual(argv[argv.index("-m") + 1], str(self.kit.k.old1 if arm in OLD else self.kit.k.new1))
                depth = argv[argv.index("--spec-draft-n-max") + 1] if "--spec-draft-n-max" in argv else None
                self.assertEqual(depth, str(DEPTH[KEY[arm]]) if arm in MTP else None)


class TheServers(Pilot):
    def test_each_log_names_its_arms_file_by_its_full_path(self):
        k = self.kit.k
        self.assertEqual(k.old1.name, k.new1.name)
        for arm in ARMS:
            other = str(k.new1 if arm in OLD else k.old1)
            with self.subTest(arm=arm):
                self.fails(self.srv(arm, lambda s: s["server_identity"].update(model_path=other,
                                                                               mtp_draft_model=other if arm in MTP
                                                                               else None)),
                           f"{arm} instance 1: its server log names the model {other!r}")
                # the model right and the draft context alone against the other file
                if arm in MTP:
                    self.fails(self.srv(arm, lambda s: s["server_identity"].update(mtp_draft_model=other)),
                               f"{arm} instance 1: its log creates the MTP draft context against {other!r}")
                    self.fails(self.srv(arm, lambda s: s["server_identity"].update(mtp_draft_model=None)),
                               f"{arm} instance 1: its log creates the MTP draft context against None")
                else:
                    self.fails(self.srv(arm, lambda s: s["server_identity"].update(mtp_draft_model=other)),
                               f"{arm} instance 1: a baseline whose log creates an MTP draft context")

    def test_each_logged_n_max_is_the_arms_depth(self):
        for arm in MTP:
            depth = DEPTH[KEY[arm]]
            with self.subTest(arm=arm):
                self.fails(self.srv(arm, lambda s: s["server_log_facts"]["spec_params"].update(n_max=str(3 - depth))),
                           f"{arm} instance 1: its log shows parameters {{'n_max': '{3 - depth}'}}")

    def test_the_argv_the_commit_the_architecture_and_the_libraries(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.fails(self.srv(arm, lambda s: s.__setitem__("argv", s["argv"] + ["-kvu"])),
                           f"{arm} instance 1: its argv differs from the registration")
                self.fails(self.srv(arm, lambda s: s["server_identity"].__setitem__("arch", "llama")),
                           f"{arm} instance 1: its server log names the architecture 'llama'")
                self.fails(self.srv(arm, lambda s: s["server_identity"].__setitem__("commit", "0000000")),
                           f"{arm} instance 1: its server log names commit '0000000'")
        self.fails(self.man(lambda m: m.__setitem__("server_lib_sha256", {})),
                   "r1/manifest.json: the libraries beside the binary are not the record's")

    def test_the_slots_and_the_requests_in_flight_at_each_level(self):
        for arm in ARMS:
            n = LEVEL[arm]
            with self.subTest(arm=arm):
                self.fails(self.srv(arm, lambda s: s.__setitem__("slot_problems", ["slot 0: 2 rows, 3 tasks"])),
                           f"{arm} instance 1: its slots' counts do not match its log")
                for key, val in (("ok", False), ("slots", [n] * n), ("requests", n + 1)):
                    self.fails(self.srv(arm, lambda s, k=key, v=val: s["warmup"].__setitem__(k, v)),
                               f"{arm} instance 1: its warm-up is not {n} requests, one to each slot")
                self.fails(self.srv(arm, lambda s: s.__setitem__("degrade_lines", 1)), f"{arm} instance 1: `")
                if n > 1:
                    self.fails(self.srv(arm, lambda s: s.__setitem__("kv_unified", "true")),
                               f"{arm} instance 1: its log does not show a cache for each slot")
                    self.fails(self.srv(arm, lambda s: s["server_log_facts"].__setitem__("n_slots", 1)),
                               f"{arm} instance 1: its log shows n_slots 1 and n_ctx_slot 16384, not {n}")
                    self.fails(self.srv(arm, lambda s: s["server_log_facts"].__setitem__("n_ctx_slot", 4096)),
                               f"{arm} instance 1: its log shows n_slots {n} and n_ctx_slot 4096")
                    self.fails(self.srv(arm, lambda s: s["argv"].remove("-cb")), f"{arm} instance 1: its argv runs")
                if arm in LONG:
                    self.fails(self.rec(arm, lambda r: r.__setitem__("max_client_requests_in_flight", n - 1)),
                               f"{arm}: its pilot requests after the warm-up reached at most {n - 1} in flight")
                else:
                    self.fails(self.srv(arm, lambda s: s["warmup"].__setitem__("in_flight", n - 1)),
                               f"{arm} instance 1: at most {n - 1} of its {n} warm-ups were in flight at once")

    def test_the_servers_memory_time_to_ready_log_and_instances(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.fails(self.srv(arm, lambda s: s["n_pilot"].__setitem__("rss_mib", None)),
                           f"{arm} instance 1: its resident memory and the host's available memory are not recorded")
                self.fails(self.srv(arm, lambda s: s.__setitem__("n_ready_s", None)),
                           f"{arm} instance 1: its time from start to ready is not recorded")

                def timing(d, a=arm):
                    f = d / "r1" / self.kit.record(a, d)["servers"][0]["server_log"]
                    f.write_text(f.read_text() + "slot print_timing: id 0 | task 9 | eval time = 1 ms\n")
                self.fails(timing, f"{arm} instance 1: its log keeps a timing line")

                def gone(d, a=arm):
                    (d / "r1" / self.kit.record(a, d)["servers"][0]["server_log"]).unlink()
                self.fails(gone, f"{arm} instance 1: its server log cannot be read")

                def two(r):
                    s2 = json.loads(json.dumps(r["servers"][0]))
                    s2["instance"] = 2
                    r["servers"].append(s2)
                self.fails(self.rec(arm, two), f"{arm}: 2 server instances, not one")


class TheRequests(Pilot):
    def test_thinking_off_renders_and_reads_without_reasoning(self):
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
                self.fails(self.rows(arm, lambda x: x.__setitem__("concurrency", 8)), "at 8 in flight")
                self.fails(self.rows(arm, lambda x: x.__setitem__("slot", LEVEL[arm])), "sent to slot")

    def test_the_queue_the_answers_the_stream_and_the_step_counts(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.fails(self.rec(arm, lambda r: r.__setitem__("rows", r["rows"][1:])), f"{arm}: answered ")
                self.fails(self.rec(arm, lambda r: r.__setitem__("rows", [])), f"{arm}: answered no request")
                self.fails(self.rec(arm, lambda r: r.__setitem__("queued", r["queued"][:1])), f"{arm}: its queue is ")
                self.fails(lambda d, a=arm: (d / "r1" / f"{a}__rep0.json").unlink(), f"{arm}: no record")
                self.fails(self.rows(arm, lambda x: x.__setitem__("stream_ok", False)), "its stream breaks")
                if arm in MTP:
                    self.fails(self.rows(arm, lambda x: x.__setitem__("log_draft_accepted", None)),
                               "its row lacks the log's step counts ['log_draft_accepted']")
                else:
                    self.fails(self.rows(arm, lambda x: x.__setitem__("draft_n", 3)),
                               f"{arm}: a baseline whose request drafted tokens")

    def test_the_pilot_keeps_counts_and_prompt_ms_and_no_other_timing(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual({type(x["prompt_ms"]) for x in self.kit.record(arm)["rows"]}, {float})
                for key in ("wall_ms", "predicted_ms", "t_start"):
                    self.fails(self.rows(arm, lambda x, k=key: x.__setitem__(k, 5)), f"the row keeps ['{key}']")
                self.fails(self.rows(arm, lambda x: x.__setitem__("prompt_ms", None)),
                           "its row does not keep the request's prompt_ms")

    def test_each_mtp_arm_has_its_own_floor_over_its_first_two_prompts(self):
        first = [x["tag"] for x in self.kit.record(ARMS[0])["rows"]]
        self.assertEqual(len(first), 2)

        def accept(total: int):
            def edit(r):
                left = total
                for x in sorted(r["rows"], key=lambda x: x["tag"] not in first):
                    if x["tag"] in first:
                        x["draft_n"], x["draft_n_accepted"] = 500, min(left, 500)
                        left -= x["draft_n_accepted"]
                    else:
                        x["draft_n"], x["draft_n_accepted"] = 500, 0
            return edit
        for arm in MTP:
            floor = FLOORS[KEY[arm]]
            at = round(floor * 1000)
            with self.subTest(arm=arm):
                self.passes(self.rec(arm, accept(at)))
                self.fails(self.rec(arm, accept(at - 1)),
                           f"{arm}: over its first two prompts it accepted {at - 1} of 1000 drafted tokens, less than "
                           f"the registered floor {floor:.3f}", "spends")
                self.fails(self.rows(arm, lambda x: x.update(draft_n=0, draft_n_accepted=0)),
                           f"{arm}: it drafted nothing over its first two prompts")
                self.fails(self.rec(arm, lambda r: r.__setitem__(
                    "rows", [x for x in r["rows"] if x["tag"] != first[0]])),
                    f"{arm}: acceptance not measured on its first two prompts")

    def test_the_floors_are_the_sections_and_the_planning_scripts(self):
        self.assertEqual(RC.registered_floors(), (FLOORS, None))
        text = RC.section()
        for old, new in (("0.360 for the old file", "0.350 for the old file"),
                         ("0.341 for the new file", "0.331 for the new file"),
                         ("0.256 for the new file", "0.246 for the new file"),
                         ("0.5 times the same file's", "0.4 times the same file's")):
            with self.subTest(old=old):
                self.assertEqual(text.count(old), 1)
                with mock.patch.object(RC, "section", lambda t=text.replace(old, new): t):
                    got, why = RC.registered_floors()
                self.assertIsNone(got)
                self.assertIn("analysis/r_predictions.py", why)
        with mock.patch.object(RC, "section", lambda: ""):
            self.assertEqual(RC.registered_floors(), (None, "Phase R's section does not give the pilot's three "
                                                            "acceptance floors, once"))
        with mock.patch.object(RC, "record_floors", lambda: {"old1": "0.360", "new1": "0.341", "new2": "0.200"}):
            self.assertIsNone(RC.registered_floors()[0])
            # and a pilot is not passed on floors that cannot be held to the records
            v = self.kit.control()
        self.assertEqual(v["verdict"], "fail")
        self.assertTrue(any("gives the floors as" in x for x in v["reasons"]), v["reasons"])

    def test_the_first_two_prompts_are_the_prompt_files(self):
        lines = (ROOT / "bench" / "prompts" / "h_prompts.jsonl").read_text().splitlines()
        first = [json.loads(x)["tag"] for x in lines[:2]]
        self.assertEqual([x["tag"] for x in self.kit.record(ARMS[0])["rows"]], first)

        def held(names: dict):
            """The manifest and every arm's queue and rows with the first two tags renamed, None for dropped."""
            def keep(tags):
                return [names.get(t, t) for t in tags if names.get(t, t) is not None]

            def edit(d):
                self.man(lambda m: m.__setitem__("prompt_tags", keep(m["prompt_tags"])))(d)
                for arm in ARMS:
                    def one(r):
                        r["queued"] = keep(r["queued"])
                        r["rows"] = [{**x, "tag": names.get(x["tag"], x["tag"])} for x in r["rows"]
                                     if names.get(x["tag"], x["tag"]) is not None]
                    self.kit.edit(d, arm, one)
            return edit
        for what, names in (("two other prompts", {first[0]: "other_0", first[1]: "other_1"}),
                            ("one prompt alone", {first[1]: None})):
            with self.subTest(what=what):
                v = self.verdict(held(names), what)
                self.assertEqual(v["verdict"], "fail", what)
                for arm in ARMS:
                    self.assertTrue(any(x.startswith(f"{arm}: its queue is ") for x in v["reasons"]),
                                    (arm, v["reasons"]))
        for tags in (first[:1], ["other_0", "other_1"], first + ["other_2"]):
            with self.subTest(manifest=tags):
                self.fails(self.man(lambda m, t=tags: m.__setitem__("prompt_tags", t)),
                           "r1/manifest.json is not the registered pilot: ['prompt_tags']")

    def test_a_collapse_is_listed_and_does_not_fail_the_pilot(self):
        def every(d):
            for arm in ARMS:
                self.kit.edit(d, arm, lambda r: r["rows"][0].update(collapse="repeat", collapse_unit="ab"))
        v = self.passes(every)
        self.assertEqual([(x["arm"], x["rule"], x["unit"]) for x in v["collapses"]],
                         [(a, "repeat", "ab") for a in ARMS])
        self.assertEqual(self.kit.control()["collapses"], [])


class TheFailures(Pilot):
    def test_a_crash_or_a_hang_is_final_in_every_arm(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                for phase in ("startup", "warmup", "request"):
                    self.fails(self.rec(arm, lambda r, p=phase: r["crashed"].append(
                        {"tag": "x", "class": "P", "phase": p, "kernel_log_read": True})),
                        f"{arm}: a crash in the pilot (class P, {phase})", "final")
                self.fails(self.rec(arm, lambda r: r.__setitem__("hang", {"tag": "__warmup__"})),
                           f"{arm}: a hang in the pilot (at __warmup__)", "final")
                self.fails(self.rows(arm, lambda x: x.__setitem__("within_limit", False)),
                           "a request unanswered within 120 s while its server lived, a hang", "final")
                self.fails(self.rows(arm, lambda x: x.__setitem__("within_limit", None)),
                           "its row does not say whether it came within 120 s")

    def test_a_server_that_does_not_start_is_final_at_one_slot(self):
        for arm in THINK0:
            with self.subTest(arm=arm):
                self.assertEqual(LEVEL[arm], 1)

                def never_started(r):
                    r["rows"] = []
                    r["crashed"] = [{"arm": arm, "phase": "startup", "class": "P", "load_failure": True,
                                     "in_flight": [], "kernel_log_read": True}]
                self.fails(self.rec(arm, never_started), f"{arm}: a crash in the pilot (class P, startup)", "final")

    def test_the_runners_own_failure_is_a_reason(self):
        def failed(text):
            return lambda d: (d / "r1" / "RUN_FAILED.json").write_text(text)
        v = self.verdict(failed(json.dumps({"problems": ["a problem", "another"]})), "RUN_FAILED.json's problems")
        self.assertEqual((v["verdict"], v["reasons"], v["final"], v["spends"]),
                         ("fail", ["r1/RUN_FAILED.json: a problem", "r1/RUN_FAILED.json: another"], [], []))
        for text in ("{}", '{"problems": []}', '{"problems": "x"}', "[1]", "not JSON"):
            with self.subTest(text=text):
                self.fails(failed(text), "r1/RUN_FAILED.json: it lists no problem that can be read")

    def test_the_stop_files(self):
        for name, kind in (("HANG.json", "final"), ("LOAD_STOPPED.json", "final"), ("CRASH_GATE_FAILED", "final"),
                           ("DRIVER_GONE.json", ""), ("NO_WARMUP.json", "")):
            with self.subTest(name=name):
                self.fails(lambda d, n=name: (d / "r1" / n).write_text("{}"), f"({name})", kind)
        self.fails(lambda d: (d / "STOPPED.txt").write_text("stopped\n"), "the pilot was stopped: stopped")
        self.fails(lambda d: (d / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE")
        self.fails(lambda d: (d / "r1" / "RUN_COMPLETE.json").unlink(missing_ok=True)
                   or (d / "r1" / "RUN_FAILED.json").unlink(missing_ok=True),
                   "the runner wrote neither r1/RUN_COMPLETE.json nor r1/RUN_FAILED.json")

    def test_the_memory_margin_uses_the_one_further_pilot(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                at = 24123 - 512
                self.passes(self.rec(arm, lambda r: r["load_pilot"].__setitem__("peak_mib", at)))
                self.fails(self.rec(arm, lambda r: r["load_pilot"].__setitem__("peak_mib", at + 1)),
                           f"{arm}: peak {at + 1} MiB, not at least 512 MiB under", "spends")
                self.fails(self.rec(arm, lambda r: r["load_pilot"].__setitem__("peak_mib", None)),
                           f"{arm}: its peak memory is not recorded")

                def alloc(d, a=arm):
                    f = d / "r1" / self.kit.record(a, d)["servers"][0]["server_log"]
                    f.write_text(f.read_text() + "ggml: failed to allocate buffer\n")
                self.fails(alloc, f"{arm} instance 1: its log shows an allocation failure", "spends")

                def total(d, a=arm):
                    f = d / "r1" / self.kit.record(a, d)["servers"][0]["server_log"]
                    f.write_text(f.read_text().replace("(24123 MiB", "(24576 MiB"))
                self.fails(total, f"{arm}: its server logs give CUDA's total as 24576 MiB")


class TheDriversRecords(Pilot):
    def test_env_txt(self):
        def env(old, new):
            def edit(d):
                t = (d / "env.txt").read_text()
                self.assertEqual(t.count(old), 1, old)
                (d / "env.txt").write_text(t.replace(old, new))
            return edit
        self.fails(env("pilot: load-r1 ", "pilot: load-p1 "), "env.txt does not record a Phase R load pilot")
        self.fails(env("git: ", "gitx: "), "env.txt records no commit")
        for head in ("old model file", "new model file", "its second file"):
            with self.subTest(head=head):
                self.fails(env(f"{head}: models/", f"{head}: model/"), f"env.txt has no `{head}:` line")
        self.fails(env("4 files, 3 distinct", "2 files, 2 distinct"),
                   "env.txt does not record the four splits, three distinct files, hashed")
        self.fails(env("kernel log: read by sudo -n journalctl -k before the run\n", ""),
                   "env.txt does not record that the kernel log was read before the pilot")
        self.fails(env(f"further prompts: {self.kit.long[0]},", f"further prompts: {self.kit.long[1]},"),
                   "env.txt does not record bench/r_plan.py's further prompts")
        self.fails(lambda d: (d / "env.txt").write_text((d / "env.txt").read_text() + "Qwen3.6's file: x\n"),
                   "env.txt records Qwen3.6's file")
        self.fails(lambda d: (d / "gpu_state_zeroed.txt").write_text("graphics_clock_offset=100\n"),
                   "gpu_state_zeroed.txt does not show both offsets at 0")

    def test_the_manifest_is_the_registered_pilot(self):
        for key, val in (("p_run", None), ("r_run", None), ("r_sub_blocks", []), ("p_pilot_long", ["x"]),
                         ("think", "off"), ("max_tokens", 512), ("arm_concurrency", {}), ("arm_think", {}),
                         ("arm_target", {}), ("arms", {}), ("load_pilot", False), ("kernel_log_cmd", "true"),
                         ("request_limits", {"all": 900}), ("request_timeout_s", 120), ("only_tags", ["x"]),
                         ("model_suffix", None), ("cache_prompt", "on"), ("order_mode", "williams"),
                         ("ignore_eos", True), ("temperature", 1.0), ("temperature", None), ("seed", 43),
                         ("seed", None)):
            with self.subTest(key=key):
                self.fails(self.man(lambda m, k=key, v=val: m.__setitem__(k, v)), "r1/manifest.json")
        self.fails(self.man(lambda m: m.__setitem__("model2_suffix", "-q36")),
                   "r1/manifest.json names Phase N's second model (model2_suffix)")
        for key in ("only_tags", "pilot_set"):
            with self.subTest(dropped=key):
                self.fails(self.man(lambda m, k=key: m.pop(k)), f"r1/manifest.json does not record {key}")

    def test_the_manifests_two_files_are_the_registered_ones(self):
        k = self.kit.k
        old = "target and target_files are not the registered old file"
        new = "alt_target and alt_target_files are not the registered new file"

        def swap(m):
            m["target"], m["alt_target"] = m["alt_target"], m["target"]
            m["target_files"], m["alt_target_files"] = m["alt_target_files"], m["target_files"]
        self.fails(self.man(swap), old)
        self.fails(self.man(swap), new)
        for listed, why in (("target_files", old), ("alt_target_files", new)):
            target = "target" if listed == "target_files" else "alt_target"
            for i in (0, 1):
                with self.subTest(listed=listed, split=i):
                    self.fails(self.man(lambda m, n=listed, j=i: m[n][j].__setitem__("sha256", "0" * 64)), why)

                    def moved(m, n=listed, j=i, t=target):
                        m[n][j]["path"] = m[n][j]["path"].replace("/UD-IQ4_XS", "/elsewhere/UD-IQ4_XS-x")
                        m[t] = m[n][0]["path"]
                    self.fails(self.man(moved), why)
            with self.subTest(listed=listed):
                self.fails(self.man(lambda m, n=listed: m.__setitem__(n, m[n][:1])), why)
                self.fails(self.man(lambda m, n=listed: m.__setitem__(n, None)), why)
                self.fails(self.man(lambda m, t=target: m.__setitem__(t, str(k.q36))), why)


class TheFurtherPilot(Pilot):
    """Which pilots under results/pilot leave room for another, and for the run."""

    def root(self) -> Path:
        d = TG.scratch() / "results" / "pilot"
        d.mkdir(parents=True)
        return d

    def pilot(self, root: Path, i: int, fail: str = "", note: str | None = None) -> Path:
        d = self.kit.copy(root, f"rload_20261227_00000{i}")
        arm = MTP[0]
        if fail == "crash":
            self.kit.edit(d, arm, lambda r: r["crashed"].append({"tag": "x", "class": "P", "phase": "request"}))
        elif fail == "margin":
            self.kit.edit(d, arm, lambda r: r["load_pilot"].__setitem__("peak_mib", 24000))
        elif fail == "floor":
            self.kit.edit(d, arm, lambda r: [x.__setitem__("draft_n_accepted", 1) for x in r["rows"]])
        elif fail == "check":
            self.kit.edit(d, arm, lambda r: r["rows"][0].__setitem__("stream_ok", False))
        if note is not None:
            (d / "CAUSE.txt").write_text(f"date: 2026-12-27\nkind: {note}\ncause: what happened\n")
        return d

    def permits(self, root: Path, why: str | None) -> None:
        got = self.kit.history(root)
        if why is None:
            self.assertEqual(got, [])
        else:
            self.assertTrue(any(why in x for x in got), (why, got))

    def test_no_pilot_or_a_passing_one_permits_another(self):
        root = self.root()
        self.permits(root, None)
        self.pilot(root, 1)
        (root / "pload_20261218_080049").mkdir()
        (root / "rload_notes").mkdir()
        (root / "rload_20261227_000009.tar").write_text("x")
        self.permits(root, None)
        self.permits(root / "nowhere", "is not a directory")

    def test_a_final_failure_ends_the_phase_whatever_is_noted(self):
        root = self.root()
        self.pilot(root, 1, "crash", note="fault")
        self.pilot(root, 2)
        self.permits(root, "rload_20261227_000001: " + f"{MTP[0]}: a crash in the pilot")
        got = self.kit.history(root)
        self.assertEqual(len(got), 1, got)
        self.assertIn("this phase does not run as registered", got[0])

    def test_one_failure_that_is_not_a_fault_permits_one_more_after_its_note(self):
        for fail, note in (("floor", "other"), ("margin", "other"), ("check", "other"), ("floor", "fault")):
            with self.subTest(fail=fail, note=note):
                root = self.root()
                d = self.pilot(root, 1, fail)
                self.permits(root, "rload_20261227_000001 failed and has no dated note of its cause")
                (d / "CAUSE.txt").write_text(f"date: 2026-12-27\nkind: {note}\ncause: what happened\n")
                self.permits(root, None)

    def test_a_second_such_failure_ends_the_phase(self):
        for first, second in ((("floor", "other"), ("margin", "other")), (("check", "other"), ("check", "other")),
                              (("floor", "fault"), ("margin", "fault"))):
            with self.subTest(first=first, second=second):
                root = self.root()
                self.pilot(root, 1, *first)
                self.pilot(root, 2, *second)
                got = self.kit.history(root)
                self.assertEqual(len(got), 1, got)
                self.assertIn("2 load pilots failed other than on a fault", got[0])

    def test_faults_are_repaired_and_run_again_as_often_as_noted(self):
        root = self.root()
        for i in (1, 2, 3):
            self.pilot(root, i, "check", note="fault")
        self.permits(root, None)
        self.pilot(root, 4, "margin", note="other")
        self.permits(root, None)

    def test_a_note_is_dated_and_gives_its_kind_and_cause(self):
        root = self.root()
        d = self.pilot(root, 1, "check")
        good = ["date: 2026-12-27", "kind: fault", "cause: the driver passed the wrong port"]
        for i, bad in ((0, "date: today"), (1, "kind: harness"), (2, "cause: "), (0, ""), (1, ""), (2, "")):
            with self.subTest(line=i, bad=bad):
                (d / "CAUSE.txt").write_text("\n".join(bad if j == i else x for j, x in enumerate(good)) + "\n")
                self.permits(root, "does not give one date, one kind (fault or other) and one cause")
        (d / "CAUSE.txt").write_text("\n".join(good + ["kind: other"]) + "\n")
        self.permits(root, "does not give one date, one kind (fault or other) and one cause")
        (d / "CAUSE.txt").write_text("\n".join(good) + "\nmore words\n")
        self.permits(root, None)

    def test_the_command_says_whether_another_may_run(self):
        root = self.root()
        self.assertEqual(self.kit.main("--may-pilot", str(root)),
                         (0, f"pass: the load pilots under {root} leave room for another\n"))
        self.pilot(root, 1, "crash")
        rc, out = self.kit.main("--may-pilot", str(root))
        self.assertEqual(rc, 1, out)
        self.assertTrue(out.startswith("refused: rload_20261227_000001: "), out)
        self.assertEqual(self.kit.main("--may-pilot")[0], 2)


class TheCommands(Pilot):
    def test_the_control_writes_its_verdict_and_says_what_may_follow(self):
        d = self.kit.copy()
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        self.assertIn(f"Phase R load pilot, {d.name}: pass", out)
        self.assertNotIn("next:", out)
        self.assertEqual(json.loads((d / "r_control.json").read_text())["verdict"], "pass")
        arm = MTP[0]
        for edit, said in (
                (self.rows(arm, lambda x: x.__setitem__("stream_ok", False)),
                 "(date:, kind: fault or other, cause:) before another pilot\n"),
                (self.rec(arm, lambda r: r["load_pilot"].__setitem__("peak_mib", 24000)),
                 "before another pilot; this failure uses the one further pilot\n"),
                (self.rec(arm, lambda r: r.__setitem__("hang", {"tag": "x"})),
                 "next: no further pilot; this phase does not run as registered\n")):
            with self.subTest(said=said):
                d = self.kit.copy()
                edit(d)
                self.kit.edit(d, arm, lambda r: r["rows"][0].update(collapse="acceptance"))
                rc, out = self.kit.main(str(d))
                self.assertEqual(rc, 1, out)
                self.assertIn(said, out)
                self.assertIn(f"- collapse, listed: {arm} ", out)
                self.assertIn("- fails: ", out)

    def test_require_prints_the_line_a_run_records_and_a_report_reads(self):
        d = self.kit.copy()
        self.assertEqual(self.kit.main(str(d))[0], 0)
        sha = "cd" * 20
        with mock.patch.object(RC.G, "pilot_commit_problems", lambda a, b: []):
            rc, out = self.kit.main("--require", str(d), "--commit", sha)
            self.assertEqual((rc, out), (0, f"pass {d} pilot commit {self.kit.sha} run commit {sha}\n"))
            env = f"positive control: {out}git: {sha} 0 modified tracked files\n"
            self.assertEqual(RC.report_problems(env), [])
        # the pilot's commit is held to the run's by Phase G's rule
        rc, out = self.kit.main("--require", str(d), "--commit", sha)
        self.assertEqual(rc, 1, out)
        self.assertIn(self.kit.sha, out)
        self.assertEqual(self.kit.main("--require", str(d), "--sha", sha)[0], 2)

    def test_require_refuses(self):
        def refused(d: Path, why: str) -> None:
            with mock.patch.object(RC.G, "pilot_commit_problems", lambda a, b: []):
                rc, out = self.kit.main("--require", str(d), "--commit", "cd" * 20)
            self.assertEqual(rc, 1, out)
            self.assertIn(why, out)
        d = self.kit.copy()
        refused(d, "has no r_control.json")
        self.kit.main(str(d))
        v = json.loads((d / "r_control.json").read_text())
        v["floors"]["old1"] = 0.3
        (d / "r_control.json").write_text(json.dumps(v))
        refused(d, "is not what the records give now")
        d = self.kit.copy()
        t = (d / "env.txt").read_text().replace(" 0 modified tracked files", " 1 modified tracked files")
        (d / "env.txt").write_text(t)
        self.kit.main(str(d))
        refused(d, "the pilot ran with 1 modified tracked files")
        d = self.kit.copy()
        self.kit.edit(d, MTP[0], lambda r: r["load_pilot"].__setitem__("peak_mib", 24000))
        self.kit.main(str(d))
        refused(d, "the control fails: ")
        d = self.kit.copy(name="kept")
        self.kit.main(str(d))
        refused(d, "kept is not a Phase R load pilot's directory")
        # a passing pilot beside one that ended the phase
        d = self.kit.copy()
        self.kit.main(str(d))
        other = self.kit.copy(d.parent, "rload_20261226_000000")
        self.kit.edit(other, MTP[0], lambda r: r["crashed"].append({"tag": "x", "class": "P", "phase": "startup"}))
        refused(d, "rload_20261226_000000: ")


class TheReportsReading(unittest.TestCase):
    """What analysis/r_report.py reads of the control from a run's env.txt."""

    def env(self, pilot: str, run: str, git: str | None = None) -> str:
        return (f"positive control: pass /x/results/pilot/{NAME} pilot commit {pilot} run commit {run}\n"
                + f"git: {git or run} 0 modified tracked files\n")

    def test_the_line_the_commit_and_the_ancestor(self):
        a, b = "ab" * 20, "cd" * 20
        self.assertEqual(RC.report_problems(self.env(a, a)), [])
        none = ["env.txt records no passing control from a Phase R load pilot"]
        self.assertEqual(RC.report_problems(""), none)
        self.assertEqual(RC.report_problems(self.env(a, a).replace("rload_", "pload_")), none)
        self.assertEqual(RC.report_problems(self.env(a, a).replace("control: pass", "control: refused")), none)
        self.assertEqual(RC.report_problems(self.env(a, a, git=b)),
                         [f"env.txt's control was required at commit {a}, the run's {b}"])
        self.assertEqual(RC.report_problems(self.env(a, a).split("git:")[0]),
                         [f"env.txt's control was required at commit {a}, the run's is not recorded"])
        self.assertEqual(RC.report_problems(self.env(a, a).replace(" 0 modified", " 2 modified")),
                         ["env.txt records the run with 2 modified tracked files"])
        with mock.patch.object(RC.G, "pilot_commit_problems", lambda p, h: [f"{p[:2]} {h[:2]}"]):
            self.assertEqual(RC.report_problems(self.env(a, b)), ["env.txt's control: ab cd"])


if __name__ == "__main__":
    unittest.main()
