"""Phase M's harness (bench/M_HARNESS.md): bench/retest_runner.py under BENCH_MODEL_SUFFIX,
bench/d_argv_check.py --m1, analysis/d_report.py's -mtp1207 names, bench/run_d.sh with
D_RUN=m1 and D_PILOT=load-m1, bench/m_models.py, bench/m_control.py and analysis/m_report.py.

No GPU, no llama-server and no model file: tests/fake_g_server.py stands in for the #33778
build's server behind tests.test_phase_h's kits, writing Phase M's log lines (`m_lines`), and
the two model files are a few bytes each, the new directory's second split a hard link to the
old one's. Every fake server a test started is stopped when the test ends; every port is free
when it is taken, so two copies of this module may run at once.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import random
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
import a_report as AR  # noqa: E402
import d_report as D  # noqa: E402
import g_report as GR  # noqa: E402
import h_report as HR  # noqa: E402
import m_predictions as MP  # noqa: E402
import m_report as MR  # noqa: E402

M_ARMS = list(MR.ARMS)
OB, NB = MR.OLD_BASE, MR.NEW_BASE
OLD, NEW = MR.OLD, MR.NEW
ALT = MR.ALT
OLD_NAME = AR.TARGET_NAME
OLD2_NAME = OLD_NAME.replace("-00001-of-", "-00002-of-")
SMOKE = ROOT / "results" / "pilot" / "msmoke_20261210"
LOG = math.log


def tearDownModule():
    TG.tearDownModule()


def write_models(root: Path) -> tuple[Path, Path, Path, Path]:
    """The two model files, a few bytes each: (old first split, old second, new first, new
    second), the new second a hard link to the old second, as the registration records."""
    old = root / "models" / "UD-IQ4_XS"
    new = root / "models" / "UD-IQ4_XS-mtp1207"
    old.mkdir(parents=True, exist_ok=True)
    new.mkdir(parents=True, exist_ok=True)
    (old / OLD_NAME).write_bytes(b"GGUF old first split\n")
    (old / OLD2_NAME).write_bytes(b"GGUF second split\n")
    (new / OLD_NAME).write_bytes(b"GGUF new first split\n")
    os.link(old / OLD2_NAME, new / OLD2_NAME)
    return old / OLD_NAME, old / OLD2_NAME, new / OLD_NAME, new / OLD2_NAME


def sha_of(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- the runner --
class MKit(TH.HKit):
    """tests.test_phase_h.HKit with Phase M's: the two model files, the suffix, and the fake
    server writing Phase M's log lines."""

    def __init__(self, conf: dict | None = None, pr_conf: dict | None = None):
        super().__init__({"m_lines": True, **(conf or {})}, pr_conf)
        shutil.copy(ROOT / "bench" / "i_stream.py", self.repo / "bench" / "i_stream.py")
        self.old1, self.old2, self.new1, self.new2 = write_models(self.repo)

    def env(self, **env) -> dict:
        return super().env(**{"MODEL_TARGET": str(self.old1), "BENCH_ALT_MODEL": str(self.new1),
                              "BENCH_MODEL_SUFFIX": "-mtp1207", "BENCH_ARMS": OB, **env})

    def row(self, arm: str, tag: str, rep: int = 0) -> dict:
        return next(x for x in self.record(arm, rep)["rows"] if x["tag"] == tag)


_MKIT_MOD = TG.Cached(lambda: MKit())


def m_module():
    return _MKIT_MOD.value()


class TheNames(unittest.TestCase):
    """Item 3: -mtp1207 outermost, each arm's -m its own file, Phase M's alone."""

    def test_the_ten_arms_resolve_each_on_its_own_file(self):
        k = MKit()
        m = k.load(BENCH_PIN_CPUS="0-7", BENCH_THREADS="8", BENCH_PORT="18131")
        self.assertEqual(m.arm_problems(M_ARMS), [])
        man = {"server_bin": {"stock": str(k.server), "pr33778": str(k.alt)}, "target": str(k.old1),
               "alt_target": str(k.new1)}
        for arm in M_ARMS:
            with self.subTest(arm=arm):
                p = m.parse_arm(arm)
                new = arm.endswith("-mtp1207")
                self.assertEqual((p["alt_bin"], p["alt_model"], p["base"]), (True, new, D.stem(arm)))
                self.assertEqual(m.arm_target(arm), str(k.new1 if new else k.old1))
                cmd = m.arm_server_cmd(arm)
                self.assertEqual(cmd, D.argv_of(man, arm))
                self.assertEqual(cmd[cmd.index("-m") + 1], str(k.new1 if new else k.old1))
                self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1] if D.is_mtp(arm) else None,
                                 str(D.depth(arm)) if D.is_mtp(arm) else None)
        # the same server on either file, -m aside
        for n in (1, 2, 3):
            a, b = m.arm_server_cmd(OLD[n]), m.arm_server_cmd(NEW[n])
            self.assertEqual([x for x in a if x != str(k.old1)], [x for x in b if x != str(k.new1)])
        self.assertIsNone(m.parse_arm("spec-mtpe-n2-mtp1207-pr33778"))
        self.assertIsNone(m.parse_arm("nope-pr33778-mtp1207"))

    def test_the_suffix_is_phase_ms_alone_and_holds_its_settings(self):
        k = MKit()
        for env, why in (({"BENCH_MODEL_SUFFIX": None}, "BENCH_ALT_MODEL and BENCH_MODEL_SUFFIX go together"),
                         ({"BENCH_ALT_MODEL": None}, "BENCH_ALT_MODEL and BENCH_MODEL_SUFFIX go together"),
                         ({"BENCH_PROMPTS": "mtbench40", "BENCH_REQUEST_LIMITS": None, "BENCH_PROMPT_FILE_SHA": None,
                           "BENCH_ALT_SERVER_BIN": None, "BENCH_BIN_SUFFIX": None, "BENCH_BUILD_RECORD_SHA": None},
                          "BENCH_MODEL_SUFFIX is Phase M's and Phase I's (BENCH_PROMPTS=h100) and Phase J's (longctx, "
                          "streamed), not mtbench40's"),
                         # streamed, an arm on the old file is Phase I's revision's to refuse
                         ({"BENCH_STREAM": "on", "BENCH_MAX_TOKENS": "2048", "BENCH_NOSTREAM_SUFFIX": "-nostream"},
                          f"BENCH_STREAM=on with BENCH_MODEL_SUFFIX runs the new file alone: {OB} would load "
                          f"MODEL_TARGET"),
                         ({"BENCH_MODEL_SUFFIX": "-c4"}, "ends like the concurrency suffix"),
                         ({"BENCH_MODEL_SUFFIX": "-x/y"}, "not a name an arm may have"),
                         ({"BENCH_MODEL_SUFFIX": "-pr33778"}, "one ends with the other"),
                         ({"BENCH_MAX_TOKENS": "2048"}, "max_tokens 512, not BENCH_MAX_TOKENS=2048"),
                         ({"BENCH_LOGPROBS": "on"}, "which sends no logprobs"),
                         ({"BENCH_CACHE_PROMPT": "default"}, "BENCH_CACHE_PROMPT=off, not default"),
                         ({"BENCH_IGNORE_EOS": "on"}, "no hard cap"),
                         ({"BENCH_ARMS": f"{NEW[2]},baseline-mtp1207,{OB}"},
                          "baseline-mtp1207 would run on the stock build"),
                         ({"BENCH_ALT_MODEL": str(k.old1)}, "is MODEL_TARGET itself"),
                         ({"BENCH_ALT_MODEL": str(k.repo / "models" / "x.gguf")}, "is not the first file of a split"),
                         ({"BENCH_ALT_MODEL": str(k.repo / "models" / "gone" / OLD_NAME)},
                          "is split into 00002 files and these are missing")):
            with self.subTest(env=env):
                p = k.run(**env)
                self.assertNotEqual(p.returncode, 0, env)
                self.assertIn(why, p.stderr, env)
        self.assertEqual(k.servers_started(), 0)

    def test_without_the_suffix_the_names_are_phase_hs(self):
        m = TH.h_module()
        self.assertNotIn("alt_model", m.parse_arm(OLD[2]))
        self.assertIsNone(m.parse_arm(NEW[2]))
        self.assertEqual(m.arm_target(OLD[2]), m.TARGET)
        self.assertFalse(m.MODEL_SUFFIX)
        self.assertEqual(m.m_problems([OLD[2]]), [])


class TheIdentity(unittest.TestCase):
    """Item 4: what answered must have loaded its arm's file, and an MTP server created its
    draft context against it; a baseline creates none."""

    def ident(self, k: MKit, model: Path, draft) -> dict:
        return {"commit": k.head[:9], "model_path": str(model), "props": {"model_path": str(model)},
                "mtp_draft_model": None if draft is None else str(draft)}

    def test_each_arm_is_held_to_its_own_file(self):
        k = MKit()
        m = k.load()
        lib = k.lib("pr33778")
        for arm in M_ARMS:
            mine = k.new1 if arm.endswith("-mtp1207") else k.old1
            other = k.old1 if arm.endswith("-mtp1207") else k.new1
            mtp = D.is_mtp(arm)
            with self.subTest(arm=arm):
                self.assertEqual(m.check_identity(arm, 3, self.ident(k, mine, mine if mtp else None), lib), [])
                bad = m.check_identity(arm, 3, self.ident(k, other, other if mtp else None), lib)
                self.assertTrue(any("says the target is" in x for x in bad), bad)
                if mtp:
                    for d in (other, None):
                        bad = m.check_identity(arm, 3, self.ident(k, mine, d), lib)
                        self.assertTrue(any("creates the MTP draft context against" in x for x in bad), (d, bad))
                    two = dict(self.ident(k, mine, mine), mtp_draft_model=[str(mine), str(mine)])
                    self.assertTrue(any("creates the MTP draft context" in x
                                        for x in m.check_identity(arm, 3, two, lib)))
                else:
                    bad = m.check_identity(arm, 3, self.ident(k, mine, mine), lib)
                    self.assertTrue(any("a server without MTP creates an MTP draft context" in x for x in bad), bad)

    def test_a_server_whose_draft_context_names_another_file_is_not_counted_end_to_end(self):
        k = MKit()
        tags = k.tags(2)
        k.set_conf(draft_model=str(k.old1))
        p = k.run(BENCH_ARMS=f"{NB},{NEW[3]}", BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        failed = json.loads((k.out / "RUN_FAILED.json").read_text())
        self.assertTrue(any(NEW[3] in x and "creates the MTP draft context against" in x
                            for x in failed["problems"]), failed["problems"])
        self.assertFalse(any(x.startswith(NB) for x in failed["problems"]), failed["problems"])
        self.assertEqual(k.alive_fakes(), [])


class TheResume(unittest.TestCase):
    """Item 3: the files in one invocation, each record naming its arm's file, the manifest's
    hashes, and each request's acceptance by position readable from its own part of the log."""

    def test_the_files_in_one_invocation_and_the_manifest(self):
        k = MKit(conf={"acc_per_pos": {"3": [0.7, 0.5, 0.4], "5": [0.8, 0.6, 0.5, 0.3, 0.2]}})
        tags = k.tags(2)
        arms = [OB, OLD[3], NB, NEW[3], NEW[5]]
        p = k.run(BENCH_ARMS=",".join(arms), BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue((k.out / "RUN_COMPLETE.json").exists())
        man = json.loads((k.out / "manifest.json").read_text())
        self.assertEqual((man["model_suffix"], man["alt_target"], man["target"]),
                         ("-mtp1207", str(k.new1), str(k.old1)))
        self.assertEqual(man["arm_target"], {a: str(k.new1 if a.endswith("-mtp1207") else k.old1) for a in arms})
        self.assertEqual(man["alt_target_files"], [{"path": str(k.new1), "sha256": sha_of(k.new1)},
                                                   {"path": str(k.new2), "sha256": sha_of(k.old2)}])
        self.assertEqual(man["target_files"], [{"path": str(k.old1), "sha256": sha_of(k.old1)},
                                               {"path": str(k.old2), "sha256": sha_of(k.old2)}])
        done = json.loads((k.out / "RUN_COMPLETE.json").read_text())
        self.assertEqual(done["model_sha256_after"]["alt_target_files"], man["alt_target_files"])
        for arm in arms:
            with self.subTest(arm=arm):
                r = k.record(arm)
                (s,) = r["servers"]
                self.assertEqual(r["argv"], s["argv"])
                f = str(k.new1 if arm.endswith("-mtp1207") else k.old1)
                self.assertEqual(s["argv"][s["argv"].index("-m") + 1], f)
                self.assertEqual(s["server_identity"]["model_path"], f)
                self.assertEqual(s["server_identity"]["mtp_draft_model"], f if D.is_mtp(arm) else None)
                self.assertEqual(s["identity_problems"], [])
                self.assertEqual([x["tag"] for x in r["rows"]], tags)
                r["_dir"] = str(k.out)
                if D.is_mtp(arm):
                    got = MR.request_acceptance(r, arm)
                    want = k.conf["acc_per_pos"][str(MR.depth_of(arm))]
                    self.assertEqual(got, {(1, t): (want, None) for t in tags})
        self.assertEqual(k.alive_fakes(), [])

    def test_a_file_changed_while_the_run_ran_is_a_problem(self):
        k = MKit()
        # the second file's hashes after the matrix, as the end-of-run check reads them, from a split rewritten
        m = k.load(BENCH_ARMS=NB)
        before = m.files_hashed_once(m.target_files(str(k.new1)), [{"path": str(k.old1), "sha256": sha_of(k.old1)}])
        k.new1.write_bytes(b"GGUF another new first split\n")
        after = m.files_hashed_once(m.target_files(str(k.new1)), [])
        moved = m.moved_models({"alt_target_files": before}, {"alt_target_files": after})
        self.assertEqual(len(moved), 1, moved)
        # a hard link to a file already hashed is not hashed again: the hashing is recorded, not refused, so
        # that this test's assertion, not an exception inside the runner's code, meets a second hash
        with mock.patch.object(m, "sha256", return_value="y" * 64) as hashed:
            got = m.files_hashed_once([str(k.new2)], [{"path": str(k.old2), "sha256": "x" * 64}])
        self.assertEqual(hashed.call_args_list, [], "a hard link to a file already hashed was hashed again")
        self.assertEqual(got, [{"path": str(k.new2), "sha256": "x" * 64}])

    def test_the_pilot_row_keeps_a_text_hash_and_phase_hs_does_not(self):
        k = MKit()
        p = k.run(BENCH_LOAD_PILOT="on", BENCH_ARMS=f"{OB},{NB}")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        rows = [k.record(a)["rows"] for a in (OB, NB)]
        self.assertTrue(all(len(x) == 2 for x in rows))
        for a, b in zip(*rows):
            self.assertRegex(a.get("text_sha256") or "", r"^[0-9a-f]{64}$")
            self.assertEqual(a["text_sha256"], b["text_sha256"])
        h = TH.HKit()
        p = h.run(BENCH_LOAD_PILOT="on", BENCH_ARMS="baseline-pr33778")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = h.record("baseline-pr33778")
        self.assertTrue(r["rows"])
        self.assertTrue(all("text_sha256" not in x for x in r["rows"]))
        self.assertNotIn("mtp_draft_model", r["servers"][0]["server_identity"])


class TheArgvCheck(unittest.TestCase):
    """bench/d_argv_check.py --m1: each arm's argv, its -m its own file."""

    def check(self, k: MKit, *args, **env) -> subprocess.CompletedProcess:
        return subprocess.run([PY, str(k.repo / "bench" / "d_argv_check.py"), *args], cwd=k.repo,
                              env=k.env(**env), capture_output=True, text=True, timeout=120)

    def test_the_ten_arms_pass_and_a_file_not_their_own_differs(self):
        k = MKit()
        shutil.copy(ROOT / "bench" / "h_builds.py", k.repo / "bench" / "h_builds.py")
        p = self.check(k, "--m1", ",".join(M_ARMS), BENCH_PORT="18131", BENCH_PIN_CPUS="0-7", BENCH_THREADS="8")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("10 arms, 0 differences", p.stdout)
        # the runner pointing a new arm at the old file is found
        src = (k.repo / "bench" / "retest_runner.py").read_text()
        bad = src.replace('    return ALT_MODEL if p and p.get("alt_model") else TARGET', '    return TARGET')
        self.assertNotEqual(bad, src)
        (k.repo / "bench" / "retest_runner.py").write_text(bad)
        p = self.check(k, "--m1", ",".join(M_ARMS), BENCH_PORT="18131", BENCH_PIN_CPUS="0-7", BENCH_THREADS="8")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("10 arms, 6 differences", p.stdout)
        p = self.check(k, "--m1", OB, BENCH_PORT="18131", BENCH_MODEL_SUFFIX=None, BENCH_ALT_MODEL=None)
        self.assertEqual(p.returncode, 1)
        self.assertIn("--m1 checks Phase M's environment, BENCH_MODEL_SUFFIX=-mtp1207", p.stdout)


class TheReportReadsTheNames(unittest.TestCase):
    """analysis/d_report.py: every m1 arm parses, its -m its file; earlier runs as before."""

    def test_every_m1_arm_parses_and_gets_phase_as_argv_on_its_file(self):
        man = {"server_bin": {"stock": "/s/llama-server", "pr33778": "/p/llama-server"}, "target": "/o/m.gguf",
               "alt_target": "/n/m.gguf"}
        for arm in M_ARMS:
            with self.subTest(arm=arm):
                new = arm.endswith("-mtp1207")
                self.assertEqual(D.split_model(arm), (arm[:-len("-mtp1207")] if new else arm, new))
                self.assertEqual(D.build_of(arm), "pr33778")
                base = D.stem(arm)
                self.assertIn(base, D.FLAGS)
                self.assertEqual(base in D.PARAMS, D.is_mtp(arm))
                self.assertEqual(D.flags_of(arm), D.FLAGS[base])
                argv = D.argv_of(man, arm)
                self.assertEqual(argv[:6], ["taskset", "-c", "0-7", "/p/llama-server", "-m",
                                            "/n/m.gguf" if new else "/o/m.gguf"])
                if D.is_mtp(arm):
                    self.assertEqual(D.PARAMS[base], {"n_max": D.depth(arm), "n_min": 1, "p_min": 0})
        self.assertEqual(D.RUNS["m1"], {"seed": 20261220, "think": "on", "hardcap": None, "level": None,
                                        "repeats": 10, "arms": M_ARMS})
        self.assertEqual(D.READ_ELSEWHERE["m1"], "analysis/m_report.py")
        self.assertEqual(D.split_model("-mtp1207"), ("-mtp1207", False))

    def test_every_earlier_arm_reads_as_before(self):
        for run, r in D.RUNS.items():
            # Phase I's revision, Phase J and Phase K run the new file too (tests.test_phase_i,
            # tests.test_phase_j and tests.test_phase_k read their names), and Phase N's two files
            # (tests.test_phase_n)
            if run in ("m1", "i1", "j1", "k1", "n1"):
                continue
            for arm in r["arms"]:
                with self.subTest(run=run, arm=arm):
                    self.assertEqual(D.split_model(arm), (arm, False))
                    man = {"server_bin": "/s", "target": "/t", "alt_target": "/n", "draft": "/d"}
                    self.assertEqual(D.argv_of(man, arm)[4:6], ["-m", "/t"])

    def test_d_report_leaves_m1_to_its_own_report(self):
        t = TG.scratch()
        (t / "sq1").mkdir()
        (t / "sq1" / "manifest.json").write_text(json.dumps({"schedule_seed": 20261220}))
        res, problems = D.load(t)
        self.assertIsNone(res)
        self.assertIn("which analysis/m_report.py reads", problems[0])


class EarlierRunsAreUnchanged(unittest.TestCase):
    """Phases A to M: each committed run's servers start with their recorded argv under the
    run's own environment, their names resolve as their manifests recorded, and a run of
    Phase H's settings writes the fields it wrote, none of Phase M's."""

    def test_h1_and_is_pilot_start_with_their_recorded_argv(self):
        for run, sub, more in (("h1_20261209_021336", "sq1", {}),
                               ("pilot/iload_20261210_001039", "i1", {"BENCH_LOAD_PILOT": "on"}),
                               ("m1_20261210_164550", "sq1", {})):
            with self.subTest(run=run):
                env = {**TG.phase_env(run), **more}
                m = TG.load_root_runner(env)
                man = json.loads((ROOT / "results" / run / sub / "manifest.json").read_text())
                self.assertEqual(m.prompt_set_sha256(), man["prompt_set_sha256"])
                self.assertEqual({a: m.parse_arm(a) for a in man["arm_names"]}, man["arm_names"])
                recs = sorted((ROOT / "results" / run / sub).glob("*__rep*.json"))
                self.assertGreaterEqual(len(recs), 4)
                for f in recs:
                    r = json.loads(f.read_text())
                    for s in r["servers"]:
                        self.assertEqual(m.arm_server_cmd(r["arm"]), s["argv"], (run, r["arm"]))
                        self.assertEqual(D.argv_of(man, r["arm"])[3:], s["argv"][3:], (run, r["arm"]))

    def test_a_phase_h_run_writes_no_field_of_phase_ms(self):
        k = TH.HKit()
        p = k.run(BENCH_ARMS="spec-mtpe-n2-pr33778", BENCH_ONLY_TAGS=k.tags(1)[0])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        man = json.loads((k.out / "manifest.json").read_text())
        old = json.loads((ROOT / "results" / "pilot" / "hload_20261209_015633" / "h1" / "manifest.json").read_text())
        self.assertEqual(sorted(man), sorted(old))
        for f in ("model_suffix", "alt_target", "alt_target_files", "arm_target"):
            self.assertNotIn(f, man)
        self.assertEqual(man["arm_names"]["spec-mtpe-n2-pr33778"], old["arm_names"]["spec-mtpe-n2-pr33778"])
        r = k.record("spec-mtpe-n2-pr33778")
        self.assertNotIn("mtp_draft_model", r["servers"][0]["server_identity"])
        done = json.loads((k.out / "RUN_COMPLETE.json").read_text())
        self.assertNotIn("alt_target_files", done["model_sha256_after"])


# ---------------------------------------------------------------- the report --
ORDER, META = HR.prompt_meta()
RATE0 = LOG(0.127)                  # tokens a millisecond, Phase A's baseline rate
ZG, ZGATE = TG.ZG, TG.ZGATE
BUILDS, WANT = TH.BUILDS, TH.WANT
GAIN = {OLD[1]: LOG(1.30), OLD[2]: LOG(1.39), OLD[3]: LOG(1.36), NEW[1]: LOG(1.29), NEW[2]: LOG(1.47),
        NEW[3]: LOG(1.48), NEW[4]: LOG(1.40), NEW[5]: LOG(1.33)}
TAU = {OLD[1]: 1.80, OLD[2]: 2.25, OLD[3]: 2.45, NEW[1]: 1.79, NEW[2]: 2.30, NEW[3]: 2.60, NEW[4]: 2.72,
       NEW[5]: 2.80}
SHARES = {OLD[1]: [0.80], OLD[2]: [0.80, 0.45], OLD[3]: [0.80, 0.42, 0.20], NEW[1]: [0.79],
          NEW[2]: [0.78, 0.52], NEW[3]: [0.73, 0.51, 0.38], NEW[4]: [0.73, 0.51, 0.38, 0.12],
          NEW[5]: [0.73, 0.51, 0.38, 0.12, 0.05]}
OLD_DIR, NEW_DIR = "/r/models/UD-IQ4_XS", "/r/models/UD-IQ4_XS-mtp1207"
MID = ORDER[50]


def noisy(effects=None, sd=0.01, seed=7, run_sd=0.004, offset=None):
    """A rate function: Phase A's rate, a term per prompt and per arm-run, the `effects`
    {arm: log ratio}, an `offset(arm, block)`, and noise of sd `sd` per request."""
    rnd = random.Random(seed)
    pt = {p: rnd.gauss(0, 0.05) for p in ORDER}
    run = {(a, b): rnd.gauss(0, run_sd) for a in M_ARMS for b in range(10)}
    noise: dict = {}
    eff = GAIN if effects is None else effects

    def rate(arm, b, p):
        if (arm, b, p) not in noise:
            noise[(arm, b, p)] = rnd.gauss(0, sd)
        x = RATE0 + pt[p] + run[(arm, b)] + noise[(arm, b, p)] + eff.get(arm, 0.0)
        return x + (offset(arm, b) if offset else 0.0)
    return rate


def accepted(tau=None, seed=11):
    """Accepted tokens per request of 512: tokens a step `tau` {arm: tau}, with noise."""
    rnd = random.Random(seed)
    cache: dict = {}
    t = TAU if tau is None else tau

    def acc(arm, b, p):
        if not D.is_mtp(arm):
            return 0
        if (arm, b, p) not in cache:
            cache[(arm, b, p)] = int(round(511 * (1 - 1 / t[arm]))) + int(rnd.gauss(0, 3))
        return cache[(arm, b, p)]
    return acc


class MRun:
    """An m1 run directory as bench/run_d.sh and the runner leave it, for the fields
    analysis/m_report.py reads: the square's manifest, 100 records of 100 requests, every
    server the #33778 build's on its arm's file, each MTP server's log with each request's
    part and its `acc per pos` line, and the driver's files."""

    def __init__(self, rate=None, acc=None, shares=None, gates=True):
        self.t = TG.scratch()
        self.dir = self.t / "results" / "m1_20261220_000000"
        (self.dir / "sq1").mkdir(parents=True)
        self.rate = rate or noisy()
        self.acc = acc or accepted()
        self.shares = shares or (lambda arm, b, p: SHARES[arm])
        self.man = self.manifest(square=True)
        self.recs = {}
        for b in range(10):
            for arm in M_ARMS:
                self.recs[("sq1", arm, b)] = self.record(arm, b, ORDER)
        if gates:
            self.write_gates()

    def record(self, arm, b, tags, block=None):
        return {"arm": arm, "repeat": b if block is None else 0, "block": block, "resume": True,
                "crash_gate": ZGATE, "offsets_zeroed": ZG, "servers": [self.server(arm, 1)], "crashed": [],
                "left_for_retry": [], "unanswered": [], "rows": [self.row(arm, b, t) for t in tags]}

    def manifest(self, square: bool, block=None, tags=None) -> dict:
        man = {k: v for k, v in AR.MANIFEST.items() if k != "prompt_set_sha256"}
        reg = D.registered_target()
        sb = {b: BUILDS[b]["server"] for b in HR.BUILDS}
        target, alt = f"{OLD_DIR}/{OLD_NAME}", f"{NEW_DIR}/{OLD_NAME}"
        newf = MR.registered_new_files()
        man.update({"prompt_set": "h100", "ctx": "16384", "common_args": list(AR.COMMON), "hardcap_suffix": None,
                    "arms": {a: D.flags_of(a) for a in M_ARMS}, "arm_concurrency": {a: 1 for a in M_ARMS},
                    "arm_ctx": {a: "16384" for a in M_ARMS}, "load_pilot": False, "port": D.PORT, "kv": "q8_0",
                    "resume": True, "graph_debug": False, "pilot_set": None, "registered_tags": ORDER,
                    "prompt_file": HR.PROMPT_REL, "prompt_file_sha256": MR.registered_prompt_sha(),
                    "bin_suffix": f"-{ALT}", "arm_build": {a: ALT for a in M_ARMS}, "server_bin": sb,
                    "arm_server_bin": {a: sb[ALT] for a in M_ARMS},
                    "build_record": {"path": TH.RECORD_REL, "sha256": MR.registered_record_sha()},
                    "build_expect": WANT, "build_tree": BUILDS[ALT]["tree"],
                    "server_sha256": {b: WANT[b]["server_sha256"] for b in HR.BUILDS},
                    "server_lib_sha256": {b: WANT[b]["lib_sha256"] for b in HR.BUILDS},
                    "request_limits": {"all": MR.registered_limit()}, "crash_gate": ZGATE, "offsets_zeroed": ZG,
                    "target": target, "draft": None, "max_tokens": 512,
                    "target_files": [{"path": f"{OLD_DIR}/{n}", "sha256": s} for n, (_, s) in reg.items()],
                    "target_sha256": "t", "model_suffix": "-mtp1207", "alt_target": alt,
                    "alt_target_files": [{"path": f"/r/models/{d}/{n}", "sha256": s} for (d, n), s in newf.items()],
                    "arm_target": {a: alt if a.endswith("-mtp1207") else target for a in M_ARMS},
                    "runner_sha256": hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()})
        if square:
            man.update({"schedule_seed": MR.SEED, "order_mode": "williams", "repeats": 10, "only_tags": None,
                        "block": None, "n_prompts": len(ORDER), "schedule": [list(M_ARMS)] * 10})
        else:
            man.update({"order_mode": "cyclic", "repeats": 1, "block": block, "only_tags": tags,
                        "n_prompts": len(tags)})
        return man

    def server(self, arm: str, k: int) -> dict:
        mtp = D.is_mtp(arm)
        f = self.man["arm_target"][arm]
        return {"instance": k, "server_pid": 1000 + k, "argv": HR.h_argv(self.man, arm),
                "server_log": f"server_logs/{arm}__s{k}.log",
                "server_identity": {"commit": BUILDS[ALT]["version_commit"], "model_path": f,
                                    "mtp_draft_model": f if mtp else None},
                "server_lib_sha256": WANT[ALT]["lib_sha256"], "server_mapped": {}, "server_env": {},
                "cpus_allowed": "0-7", "wall_offset": 1.7e9,
                "server_log_facts": {"n_slots": 1, "n_ctx_slot": 16384, "spec_started": mtp,
                                     "spec_stats_types": ["draft-mtp"] if mtp else [], "spec_lines": mtp,
                                     "spec_params": ({"n_max": str(D.depth(arm)), "n_min": "1", "p_min": "0.00",
                                                      "backend_sampling": "1"} if mtp else {})}}

    def row(self, arm: str, b: int, tag: str, attempt=1, k=1, **kw) -> dict:
        lr = self.rate(arm, b, tag)
        n, tok = 512, 100 + ORDER.index(tag)
        acc = self.acc(arm, b, tag)
        drafted = (n - 1 - acc) * D.depth(arm) if acc else 0
        out = {"tag": tag, "attempt": attempt, "server_instance": k, "since_ready_s": 100.0, "predicted_n": n,
               "predicted_ms": n / math.exp(lr), "finish_reason": "length",
               "timings": {"prompt_n": tok, "prompt_ms": 50.0, "predicted_n": n, "draft_n": drafted,
                           "draft_n_accepted": acc},
               "prompt_n": tok, "usage": {"prompt_tokens": tok, "completion_tokens": n},
               "log_n_tokens": tok, "degrade_lines": 0, "content": f"answer {tag} {D.stem(arm)}",
               "reasoning_content": "", "draft_n": drafted, "draft_n_accepted": acc, "log_accepted": acc,
               "_b": b, "t_start": 10.0, "t_end": 20.0}
        out.update(kw)
        return out

    @staticmethod
    def crash(tag: str, attempt=1, k=1, codes=(109,), n4=False, read=True, sent=True, log_n=None) -> dict:
        return TH_crash(tag, attempt, k, codes, n4, read, sent, log_n)

    def drop(self, arm, b, tag, rnd="sq1") -> None:
        rec = self.recs[(rnd, arm, b)]
        rec["rows"] = [r for r in rec["rows"] if r["tag"] != tag]

    def edit(self, arm, b, tag, **kw) -> None:
        for r in self.recs[("sq1", arm, b)]["rows"]:
            if r["tag"] == tag:
                r.update(kw)

    def retry(self, rnd: str, arm: str, b: int, tags: list[str], answered=None) -> dict:
        rec = self.record(arm, b, [t for t in tags if answered is None or t in answered], block=b)
        self.recs[(rnd, arm, b)] = rec
        return rec

    def write_gates(self) -> None:
        (self.dir / "RUN_COMPLETE").write_text("x\n")
        (self.dir / "gpu_state_after.txt").write_text(TG.ZEROED_STATE)
        sha = "ab" * 20
        n = sum(len(BUILDS[b]["files"]) for b in HR.BUILDS)
        new = MR.registered_new_file()
        (self.dir / "env.txt").write_text(
            "date: 2026-12-20T10:00:00+08:00\n"
            f"#33778 clone: {BUILDS[ALT]['clone']}  HEAD {BUILDS[ALT]['commit']}  tree {BUILDS[ALT]['tree']}  "
            "status: clean\n"
            f"builds' record: {TH.RECORD_REL} sha256 {MR.registered_record_sha()}; {n} files of 2 builds, 0 differences\n"
            f"run: m1  seed: {MR.SEED}  arms: {','.join(M_ARMS)}\n"
            "pilot: 0  client cpus: 8-10  sampler cpu: 11\n"
            f"positive control: pass results/pilot/mload_x pilot commit {sha} run commit {sha}\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"request limit: all:{MR.registered_limit()}  prompt file sha256: {MR.registered_prompt_sha()}\n"
            f"new model file: {new[0]} sha256 {new[1]} ({new[2]} bytes)\n"
            f"model check: sha256 ok: {OLD_DIR}/{OLD_NAME}\n"
            "model check: checked: 4 files, 3 distinct, 31.2 s\n"
            f"crash gate and every check of the card in the run: {' '.join(ZGATE)}\n"
            f"git: {sha} 0 modified tracked files\n")
        (self.dir / "kernel.log").write_text("-- No entries --\n")

    def log_text(self, arm: str, rec: dict, k: int) -> str:
        """An MTP server's log: the warm-up's part, then each answered row's, in order."""
        n = D.depth(arm)
        lines = ["0.00.000.001 I srv    load_model: loading model 'x'"]
        task = 0
        rows = [r for r in rec["rows"] if r.get("server_instance") == k]
        for i, r in enumerate([None] + rows):
            tok = 36 if r is None else r["log_n_tokens"]
            q = [0.5] * n if r is None else self.shares(arm, r["_b"], r["tag"])
            acc, gen = (3, 9) if r is None else (r["draft_n_accepted"], r["draft_n"])
            lines += [f"0.00.00{i}.000 I slot   operator(): id  0 | task {task} | new prompt, n_ctx_slot = 16384, "
                      f"n_keep = 0, task.n_tokens = {tok}",
                      f"0.00.00{i}.100 I slot print_timing: id  0 | task {task} | draft acceptance = 0.5 (  {acc} "
                      f"accepted /   {gen} generated), mean len =  2.00",
                      f"0.00.00{i}.101 I slot print_timing: id  0 | task {task} |      acc per pos = "
                      f"({', '.join(f'{x:.3f}' for x in q)})",
                      f"0.00.00{i}.102 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1      7"
                      f"      7, #gen drafts =      7, #acc drafts =     4, #gen tokens =     19, #acc tokens =     8, "
                      f"#mean acc len = 2.14, #acc rate/pos = ({', '.join(['0.111'] * n)}), dur(b,g,a) = 0.008, "
                      f"22.000, 0.061 ms"]
            task += 1 + n
        return "\n".join(lines) + "\n"

    def save(self) -> Path:
        (self.dir / "sq1" / "manifest.json").write_text(json.dumps(self.man))
        for (rnd, arm, b), rec in self.recs.items():
            if rnd == "sq1":
                d = self.dir / "sq1"
                f = d / f"{arm}__rep{b}.json"
            else:
                d = self.dir / f"{rnd}_{arm}_rep{b}"
                d.mkdir(exist_ok=True)
                f = d / f"{arm}__rep0.json"
                tags = sorted({r["tag"] for r in rec["rows"]} | {c["tag"] for c in rec["crashed"]}, key=ORDER.index)
                m = self.manifest(square=False, block=b, tags=tags)
                for key in ("arms", "arm_concurrency", "arm_ctx", "arm_build", "arm_server_bin", "arm_target"):
                    m[key] = {arm: m[key][arm]}
                (d / "manifest.json").write_text(json.dumps(m))
            if D.is_mtp(arm):
                for s in rec["servers"]:
                    s["server_log"] = f"server_logs/{arm}__rep{b}__s{s['instance']}.log"
                    (d / "server_logs").mkdir(exist_ok=True)
                    (d / s["server_log"]).write_text(self.log_text(arm, rec, s["instance"]))
            f.write_text(json.dumps(rec))
        return self.dir

    def data(self) -> dict:
        return MR.load(self.save())

    def report(self) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = MR.main([str(self.save())])
        return rc, buf.getvalue()


def TH_crash(tag, attempt, k, codes, n4, read, sent, log_n):
    codes = list(codes) if codes is not None else None
    return {"tag": tag, "attempt": attempt, "server_instance": k, "xid_codes": codes if read else None,
            "n4_checkpoint": n4, "kernel_log_read": read, "sent": sent, "phase": "request" if sent else "startup",
            "error": "RemoteDisconnected: x", "t_request_s": 5.0, "since_ready_s": 3.0, "prompt_tokens_sent": None,
            "log_n_tokens": log_n, "class": GR.crash_class(codes if read else None, n4), "xid_lines": []}


def judged(run: MRun, failing=frozenset(), gated=False):
    """(Data, comparisons, the known negative's state, the choice, the setting, data) of a run."""
    data = run.data()
    tab = MR.table(data["attempts"])
    gd = MR.Data(tab, MR.left_out(tab), data["order"])
    cs = MR.comparisons(gd, tab)
    kn = MR.judge(cs, set(failing), gated)
    ch = MR.choose(gd, cs, set(failing))
    return gd, cs, kn, ch, MR.setting_of(cs, ch), data


_CLEAN: dict = {}


def clean():
    """The clean run's reading, made once."""
    if not _CLEAN:
        run = MRun()
        _CLEAN["run"] = run
        _CLEAN["r"] = judged(run)
    return _CLEAN["run"], _CLEAN["r"]


class TheAcceptanceLines(unittest.TestCase):
    """unsloth's account reads each request's own `acc per pos` line in its part of the log."""

    def test_the_smoke_tests_logs_give_the_registered_shares(self):
        rows = json.loads((SMOKE / "rows.json").read_text())
        want = {"old-n2": [0.768, 0.351], "new-n2": [0.697, 0.440], "old-n3": [0.808, 0.405, 0.137],
                "new-n3": [0.730, 0.510, 0.378]}
        for lab in ("old-n1", "old-n2", "old-n3", "new-n1", "new-n2", "new-n3"):
            with self.subTest(lab=lab):
                text = (SMOKE / f"{lab}.server.log").read_text()
                parts = MR.log_parts(text)
                self.assertEqual(len(parts), 3)
                self.assertEqual(parts[0]["n_tokens"], 36)
                n = int(lab[-1])
                got = []
                for part, prompt in zip(parts[1:], ("primes", "code")):
                    r = next(x for x in rows if x["arm"] == lab and x["prompt"] == prompt)
                    row = {"log_n_tokens": 75, "draft_n": r["draft_n"], "draft_n_accepted": r["draft_n_accepted"]}
                    shares, why = MR.part_shares(part, row, n)
                    self.assertIsNone(why)
                    got.append(shares)
                    # the request's own line, not the lifetime one
                    life = [x for x in text.splitlines() if f"| task {part['task']} |" not in x
                            and "#acc rate/pos" in x]
                    self.assertTrue(life)
                mean = [float(f"{sum(x[i] for x in got) / 2:.3f}") for i in range(n)]   # as the planning script prints them
                if lab in want:
                    self.assertEqual(mean, want[lab])
        # the second request of new-n3: its own line, the lifetime line beside it another
        parts = MR.log_parts((SMOKE / "new-n3.server.log").read_text())
        self.assertEqual(parts[1]["acc"], [[0.691, 0.475, 0.338]])
        self.assertEqual(parts[1]["drafts"], [(307, 611)])

    def lines(self, parts) -> str:
        out = []
        for task, tok, acc, drafts in parts:
            out.append(f"x | task {task} | new prompt, n_ctx_slot = 16384, n_keep = 0, task.n_tokens = {tok}")
            for t, a in acc:
                out.append(f"x | task {t} |      acc per pos = ({', '.join(f'{v:.3f}' for v in a)})")
            if drafts:
                out.append(f"x | task {task} | draft acceptance = 0.5 (  {drafts[0]} accepted /   {drafts[1]} "
                           f"generated), mean len =  2.00")
            out.append(f"x statistics draft-mtp: #acc rate/pos = ({', '.join(['0.999'] * len(acc[0][1]) if acc else '')})")
        return "\n".join(out) + "\n"

    def test_each_request_is_its_own_part_and_a_faulty_one_is_not_read(self):
        q = [0.7, 0.4]
        for i in range(3):          # the fault at the first, a middle and the last request
            for fault, why in (("none", "holds 0 `acc per pos` lines of its task"),
                               ("twice", "holds 2 `acc per pos` lines of its task"),
                               ("other", "holds 0 `acc per pos` lines of its task"),
                               ("tokens", "is a prompt of 81 tokens, its row's 80"),
                               ("drafts", "gives 41 of 90 drafts accepted, its response 40 of 90"),
                               ("width", "gives 3 positions, not 2")):
                with self.subTest(at=i, fault=fault):
                    parts = [(0, 36, [(0, [0.5, 0.5])], (1, 2))]
                    for j in range(3):
                        task = 10 * (j + 1)
                        p = (task, 80, [(task, q)], (40, 90))
                        if j == i:
                            p = {"none": (task, 80, [], (40, 90)), "twice": (task, 80, [(task, q), (task, q)], (40, 90)),
                                 "other": (task, 80, [(task - 1, q)], (40, 90)), "tokens": (task, 81, [(task, q)], (40, 90)),
                                 "drafts": (task, 80, [(task, q)], (41, 90)),
                                 "width": (task, 80, [(task, q + [0.1])], (40, 90))}[fault]
                        parts.append(p)
                    t = TG.scratch()
                    (t / "s.log").write_text(self.lines(parts))
                    rows = [{"tag": f"t{j}", "server_instance": 1, "log_n_tokens": 80, "draft_n": 90,
                             "draft_n_accepted": 40} for j in range(3)]
                    got = MR.request_acceptance({"_dir": str(t), "rows": rows,
                                                 "servers": [{"instance": 1, "server_log": "s.log"}]}, NEW[2])
                    for j in range(3):
                        if j == i:
                            self.assertIsNone(got[(1, f"t{j}")][0])
                            self.assertIn(why, got[(1, f"t{j}")][1])
                        else:
                            self.assertEqual(got[(1, f"t{j}")], (q, None))

    def test_rows_pair_with_their_own_instances_parts_after_a_crash(self):
        t = TG.scratch()
        q1, q2, q3 = [0.6, 0.3], [0.7, 0.4], [0.8, 0.5]
        (t / "s1.log").write_text(self.lines([(0, 36, [(0, [0.5, 0.5])], None), (3, 80, [(3, q1)], None),
                                              (6, 81, [], None)]))
        (t / "s2.log").write_text(self.lines([(0, 36, [(0, [0.5, 0.5])], None), (3, 81, [(3, q2)], None),
                                              (6, 82, [(6, q3)], None)]))
        rows = [{"tag": "a", "server_instance": 1, "log_n_tokens": 80}, {"tag": "b", "server_instance": 2,
                                                                         "log_n_tokens": 81},
                {"tag": "c", "server_instance": 2, "log_n_tokens": 82}]
        got = MR.request_acceptance({"_dir": str(t), "rows": rows, "servers": [
            {"instance": 1, "server_log": "s1.log"}, {"instance": 2, "server_log": "s2.log"}]}, NEW[2])
        self.assertEqual(got, {(1, "a"): (q1, None), (2, "b"): (q2, None), (2, "c"): (q3, None)})

    def test_the_fake_servers_lines_of_a_middle_request(self):
        k = MKit()
        tags = k.tags(3)
        k.set_conf(rules=[{"match": k.user(tags[1]), "times": 1, "do": "accpos", "acc": "twice"}])
        p = k.run(BENCH_ARMS=NEW[2], BENCH_ONLY_TAGS=",".join(tags))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = k.record(NEW[2])
        r["_dir"] = str(k.out)
        got = MR.request_acceptance(r, NEW[2])
        q = [0.8, 0.48]
        self.assertEqual(got[(1, tags[0])], (q, None))
        self.assertEqual(got[(1, tags[2])], (q, None))
        self.assertEqual(got[(1, tags[1])][0], None)
        self.assertEqual(k.alive_fakes(), [])

    def test_the_report_reads_every_requests_own_line(self):
        run, (gd, cs, kn, ch, depth, data) = clean()
        tab = MR.table(data["attempts"])
        sh = MR.shares_by_arm(tab, data["records"])
        for arm in M_ARMS:
            if D.is_mtp(arm):
                with self.subTest(arm=arm):
                    q, n, missing = sh[arm]
                    self.assertEqual((n, missing), (1000, []))
                    for a, b in zip(q, SHARES[arm]):
                        self.assertAlmostEqual(a, b, places=9)
        acct = MR.account(sh)
        self.assertEqual([round(x, 3) for x in acct["moves"]], [-0.07, 0.09, 0.18])
        self.assertEqual(acct["holds"], [False, True, True])


class TheAccount(unittest.TestCase):
    """unsloth's account at depth 3: position 1 within 0.03 either way, 2 and 3 rising by more."""

    def test_each_position_at_and_past_its_bound(self):
        def sh(new, old):
            return {NEW[3]: (new, 1, []), OLD[3]: (old, 1, [])}
        base = [0.5, 0.3, 0.1]
        for d1, h1 in ((0.03, True), (-0.03, True), (0.031, False), (-0.031, False), (0.0, True), (0.0299, True)):
            with self.subTest(d1=d1):
                a = MR.account(sh([0.5 + d1, 0.4, 0.2], base))
                self.assertEqual(a["holds"][0], h1)
        for i in (1, 2):
            for d, h in ((0.03, False), (0.031, True), (-0.05, False), (0.0300000001, False)):
                with self.subTest(pos=i + 1, d=d):
                    new = list(base)
                    new[i] += d
                    self.assertEqual(MR.account(sh(new, base))["holds"][i], h)
        self.assertIsNone(MR.account({NEW[3]: (None, 0, ["x"]), OLD[3]: (base, 1, [])}))


class TheKnownNegativesText(unittest.TestCase):
    """Every prompt read; a prompt judged with four blocks in which both baselines counted;
    its baselines differ when their texts differ in every such block."""

    def part(self, run: MRun) -> dict:
        data = run.data()
        return MR.text_part(MR.table(data["attempts"]), data["order"])

    def test_a_clean_run_holds(self):
        _, (gd, cs, kn, ch, depth, data) = clean()
        t = cs["kn"]["text"]
        self.assertEqual((t["judged"], t["holds"], t["differ"], t["some"], t["short"], t["n_judged"]),
                         (True, True, [], {}, [], 100))
        self.assertEqual(kn, "holds")

    def test_every_block_differing_fails_and_some_blocks_only_are_described(self):
        for p in (ORDER[0], MID, ORDER[-1]):
            for blocks, fails in ((range(10), True), (range(9), False), (range(1, 10), False), ([4], False)):
                with self.subTest(prompt=p, blocks=list(blocks)):
                    run = MRun()
                    for b in blocks:
                        run.edit(NB, b, p, content="another text")
                    t = self.part(run)
                    self.assertEqual(t["holds"], not fails)
                    self.assertEqual(t["differ"], [p] if fails else [])
                    self.assertEqual(t["some"], {} if fails else {p: (len(list(blocks)), 10)})

    def test_four_blocks_judge_a_prompt_and_three_do_not(self):
        for keep, fails in ((4, True), (3, False), (5, True)):
            with self.subTest(keep=keep):
                run = MRun()
                for b in range(10):
                    if b >= keep:
                        run.drop(OB, b, MID) if b % 2 else run.drop(NB, b, MID)
                    else:
                        run.edit(NB, b, MID, content="another text")
                t = self.part(run)
                self.assertEqual(t["holds"], not fails)
                self.assertEqual(MID in t["short"], keep < 4)
                self.assertEqual(t["n_judged"], 100 if keep >= 4 else 99)

    def test_a_prompt_left_out_of_the_comparisons_is_read(self):
        run = MRun()
        run.edit(NEW[2], 3, MID, predicted_n=20)
        for b in range(10):
            run.edit(NB, b, MID, content="another text")
        gd, cs, kn, ch, depth, data = judged(run)
        self.assertIn(MID, gd.out)
        self.assertEqual(cs["kn"]["text"]["differ"], [MID])
        self.assertEqual(kn, "text fails")

    def test_more_than_ten_prompts_short_is_not_judged(self):
        for n, ok in ((10, True), (11, False)):
            with self.subTest(short=n):
                run = MRun()
                for p in ORDER[20:20 + n]:
                    for b in range(7):
                        run.drop(NB, b, p)
                t = self.part(run)
                self.assertEqual(t["judged"], ok)
                self.assertEqual(len(t["short"]), n)


class TheFamilies(unittest.TestCase):
    """The estimator, the families' levels and their thresholds."""

    def test_a_clean_run_is_judged_throughout(self):
        _, (gd, cs, kn, ch, depth, data) = clean()
        self.assertEqual(kn, "holds")
        for n, c in cs["pos"].items():
            self.assertEqual((c["judged"], c["verdict"], c["eligible"], c["est"]["level"]), (True, "faster", True, 0.99))
        self.assertEqual([cs["head"][n]["verdict"] for n in (1, 2, 3)], ["not shown either way", "faster", "faster"])
        self.assertAlmostEqual(cs["head"][1]["est"]["level"], 1 - 0.05 / 3)
        self.assertEqual([cs["claim"][n]["verdict"] for n in (3, 4, 5)], ["not shown either way", "slower", "slower"])
        self.assertAlmostEqual(cs["claim"][3]["est"]["level"], 1 - 0.05 / 3)
        self.assertEqual((ch["ref"], ch["chosen"], depth, ch["level"]), (3, 2, 2, 1 - 0.05 / 4))
        self.assertAlmostEqual(cs["kn"]["rate"]["level"], 0.90)
        self.assertEqual(cs["kn"]["rate"]["df"], 9)

    def test_the_head_is_a_difference_in_differences_and_an_offset_of_one_file_cancels(self):
        # every arm of the new file 3 % slower, its baseline too: the head does not move, arm against arm does
        off = noisy(offset=lambda arm, b: LOG(0.97) if arm.endswith("-mtp1207") else 0.0)
        gd0, cs0, *_ = judged(MRun())
        gd1, cs1, *_ = judged(MRun(rate=off))
        for n in (1, 2, 3):
            with self.subTest(depth=n):
                self.assertAlmostEqual(cs1["head"][n]["est"]["m"], cs0["head"][n]["est"]["m"], places=9)
                v0, g0 = gd0.d(NEW[n], OLD[n])
                v1, g1 = gd1.d(NEW[n], OLD[n])
                a0 = MR.estimate(v0, 0.95, g0, gd0.order)["m"]
                a1 = MR.estimate(v1, 0.95, g1, gd1.order)["m"]
                self.assertAlmostEqual(a1 - a0, LOG(0.97), places=9)
        self.assertAlmostEqual(cs1["kn"]["rate"]["m"] - cs0["kn"]["rate"]["m"], LOG(0.97), places=9)

    def test_the_head_needs_all_four_requests_in_a_block(self):
        for arm in (OB, OLD[2], NB, NEW[2]):
            with self.subTest(arm=arm):
                run = MRun()
                for b in range(7):
                    run.drop(arm, b, MID)
                gd, cs, *_ = judged(run)
                self.assertIn(MID, cs["head"][2]["est"]["short"])
                self.assertEqual(MID in cs["head"][1]["est"]["short"], D.is_baseline(arm))
                self.assertEqual(MID in cs["pos"][2]["est"]["short"], arm in (NB, NEW[2]))

    def test_ten_prompts_out_are_judged_and_eleven_are_not(self):
        for n, ok in ((10, True), (11, False)):
            for arm in (OLD[3], NB, NEW[3]):
                with self.subTest(out=n, arm=arm):
                    run = MRun()
                    for p in ORDER[40:40 + n]:
                        for b in range(7):
                            run.drop(arm, b, p)
                    gd, cs, kn, ch, depth, data = judged(run)
                    self.assertEqual(cs["head"][3]["judged"], ok)
                    if arm != OLD[3]:
                        self.assertEqual(cs["pos"][3]["judged"], ok)
                    if arm == NEW[3]:
                        self.assertEqual(cs["claim"][3]["judged"], ok)

    def test_a_short_or_unended_request_leaves_its_prompt_out_of_every_comparison(self):
        for kw in ({"predicted_n": 31}, {"finish_reason": "error"}):
            with self.subTest(kw=kw):
                run = MRun()
                run.edit(NEW[4], 6, MID, **kw)
                gd, cs, *_ = judged(run)
                self.assertEqual(gd.out, {MID})
                for c in [*cs["pos"].values(), *cs["head"].values(), *cs["claim"].values()]:
                    self.assertIn(MID, c["est"]["gone"])

    def test_a_failed_text_part_withholds_the_head_and_the_switch_alone(self):
        run = MRun()
        for b in range(10):
            run.edit(NB, b, MID, content="another text")
        gd, cs, kn, ch, depth, data = judged(run)
        self.assertEqual(kn, "text fails")
        for n in (1, 2, 3):
            self.assertEqual(cs["head"][n]["why"], "the known negative's text part fails")
        self.assertTrue(all(c["judged"] for c in cs["pos"].values()))
        self.assertTrue(all(c["judged"] for c in cs["claim"].values()))
        self.assertEqual(ch["chosen"], 2)
        dec = MR.decision(cs, ch, None, depth, set(), False, kn)
        self.assertFalse(dec["taken"])
        self.assertEqual((dec["file"], dec["setting"], dec["depth1"]), ("old", 2, ("old", 1)))

    def test_a_failed_rate_part_alone_withholds_nothing(self):
        run = MRun(rate=noisy(offset=lambda arm, b: LOG(0.985) if arm == NB else 0.0))
        gd, cs, kn, ch, depth, data = judged(run)
        self.assertEqual(kn, "rate fails")
        self.assertTrue(all(c["judged"] for c in cs["head"].values()))
        self.assertLess(cs["k"], 0.99)


class TheGuard(unittest.TestCase):
    """The planning script's r, the head's side for each direction of k, and the two
    decisions on the old file's side whatever k is."""

    @staticmethod
    def one(c, k):
        return abs(math.log(1 / c + k * (1 - 1 / c))) if c > 1 else 0.0

    def test_r_is_the_larger_of_the_two_files_terms_and_none_for_no_speculation(self):
        for c_old, c_new in ((2.0, 1.2), (1.2, 2.0), (1.6, 1.6), (1.0, 1.8), (1.8, 1.0), (0.5, 1.2), (1.3, 0.7),
                             (1.0, 1.0)):
            for k in (0.97, 0.989, 0.995, 1 / 0.989, 1.03):
                with self.subTest(c_old=c_old, c_new=c_new, k=k):
                    want = max(self.one(c_old, k), self.one(c_new, 1 / k))
                    self.assertEqual(MR.remainder(c_old, c_new, k), want)
        # each term the larger in turn, and c of 1 or less keeping none
        self.assertGreater(self.one(2.0, 0.97), self.one(1.2, 1 / 0.97))
        self.assertGreater(self.one(2.0, 1 / 0.97), self.one(1.2, 0.97))
        self.assertEqual(MR.remainder(0.5, 1.2, 0.98), self.one(1.2, 1 / 0.98))
        self.assertEqual(MR.remainder(1.0, 1.0, 0.98), 0.0)
        self.assertIsNone(MR.remainder(None, 1.5, 0.99))
        self.assertIsNone(MR.remainder(1.5, 1.5, None))

    def est(self, lo, hi):
        return {"lo": lo, "hi": hi, "m": (lo + hi) / 2}

    def test_the_heads_side_for_each_direction_of_k(self):
        r = 0.004
        for k in (0.989, 0.995):
            with self.subTest(k=k):
                self.assertEqual(MR.head_verdict(self.est(r / 2, 0.02), r, k), "not shown either way")
                self.assertEqual(MR.head_verdict(self.est(2 * r, 0.02), r, k), "faster")
                self.assertEqual(MR.head_verdict(self.est(-0.02, -r / 2), r, k), "slower")
        for k in (1 / 0.989, 1.005):
            with self.subTest(k=k):
                self.assertEqual(MR.head_verdict(self.est(-0.02, -r / 2), r, k), "not shown either way")
                self.assertEqual(MR.head_verdict(self.est(-0.02, -2 * r), r, k), "slower")
                self.assertEqual(MR.head_verdict(self.est(r / 2, 0.02), r, k), "faster")
        self.assertEqual(MR.head_verdict(self.est(1e-4, 0.02), 0.0, 1.0), "faster")

    def test_the_move_and_the_switch_take_r_on_the_old_files_side_whatever_k(self):
        r = 0.004
        for k in (0.989, 1 / 0.989):
            for hi, slower in ((r / 2, True), (2 * r, False), (-0.001, True)):
                with self.subTest(k=k, hi=hi):
                    c = {"family": "head", "arms": (NEW[1], OLD[1]), "est": {**self.est(-0.02, hi), "judged": True,
                                                                             "docs": [], "gone": [], "short": []},
                         "r": r, "k": k}
                    cs = {"kn": {"rate": {"judged": True, "lo": -0.001, "hi": 0.001},
                                 "text": {"judged": True, "holds": True}},
                          "pos": {}, "head": {1: c}, "claim": {}}
                    MR.judge(cs, set(), False)
                    self.assertEqual(c["blocks_move"], slower)
                    sw = MR.switch_reading({"est": self.est(-0.02, hi), "r": r, "k": k, "why": None})
                    self.assertEqual(sw["slower"], slower)
        # a k above 1 that the head's own side would let through: the move is blocked
        c = {"family": "head", "arms": (NEW[1], OLD[1]),
             "est": {**self.est(-0.02, r / 2), "judged": True, "docs": [], "gone": [], "short": []}, "r": r, "k": 1.01}
        MR.judge({"kn": {"rate": {"judged": True, "lo": 0, "hi": 0}, "text": {"judged": True, "holds": True}},
                  "pos": {}, "head": {1: c}, "claim": {}}, set(), False)
        self.assertEqual((c["verdict"], c["blocks_move"]), ("not shown either way", True))

    def test_only_the_head_at_depth_1_blocks_the_move(self):
        r = 0.004
        heads = {n: {"family": "head", "arms": (NEW[n], OLD[n]), "r": r, "k": 1.0,
                     "est": {**self.est(-0.03, -r / 2), "judged": True, "docs": [], "gone": [], "short": []}}
                 for n in (1, 2, 3)}
        heads[1]["est"].update(lo=0.001, hi=0.02)
        MR.judge({"kn": {"rate": {"judged": True, "lo": 0, "hi": 0}, "text": {"judged": True, "holds": True}},
                  "pos": {}, "head": heads, "claim": {}}, set(), False)
        self.assertEqual([heads[n]["blocks_move"] for n in (1, 2, 3)], [False, None, None])
        self.assertEqual([heads[n]["verdict"] for n in (2, 3)], ["slower", "slower"])
        # the review's case: the new head slower at depths 2 and 3, faster at depth 1
        run = MRun(rate=noisy(effects={**GAIN, OLD[1]: LOG(1.29), NEW[1]: LOG(1.30), OLD[2]: LOG(1.39),
                                       OLD[3]: LOG(1.36), NEW[2]: LOG(1.36), NEW[3]: LOG(1.33)}))
        rc, out = run.report()
        rows = [x for x in out.splitlines() if x.startswith("| head | depth ")]
        self.assertEqual(len(rows), 3)
        self.assertIn("| slower; r", rows[1])
        for row in rows:
            self.assertNotIn("blocks the depth-1 move", row)

    def test_the_report_reads_r_from_each_arms_own_step_cost(self):
        _, (gd, cs, kn, ch, depth, data) = clean()
        tab = gd.tab
        k = math.exp(cs["kn"]["rate"]["m"])
        self.assertEqual(cs["k"], k)

        def cost(arm, m):
            t = [(a["row"]["predicted_n"] - 1) / (a["row"]["predicted_n"] - 1 - a["row"]["draft_n_accepted"])
                 for (x, b, p), a in tab.items() if x == arm and p not in gd.out]
            return (sum(t) / len(t)) / math.exp(m)
        for n in (1, 2, 3):
            with self.subTest(depth=n):
                co, cn = cost(OLD[n], cs["old"][n]["est"]["m"]), cost(NEW[n], cs["pos"][n]["est"]["m"])
                self.assertAlmostEqual(cs["cost"][OLD[n]], co, places=12)
                self.assertAlmostEqual(cs["cost"][NEW[n]], cn, places=12)
                self.assertNotAlmostEqual(co, cn, places=4)
                self.assertEqual(cs["head"][n]["r"], MP.remainder(cs["cost"][OLD[n]], cs["cost"][NEW[n]], k))
        sw = MR.switch(gd, cs, 3, set(), False, kn)
        self.assertEqual(sw["r"], MP.remainder(cs["cost"][OLD[2]], cs["cost"][NEW[3]], k))
        sw = MR.switch(gd, cs, None, set(), False, kn)
        self.assertEqual(sw["r"], MP.remainder(cs["cost"][OLD[2]], 1.0, k))
        self.assertEqual(sw["arms"], (NB, OLD[2]))
        self.assertEqual(sw["est"]["m"], -cs["old"][2]["est"]["m"])


class TheChoice(unittest.TestCase):
    """Phase A's rule among the new file's depths, and its decision."""

    def test_the_smallest_near_depth_and_eligibility(self):
        for gains, ref, chosen, setting in (
                ({NEW[3]: LOG(1.50), NEW[2]: LOG(1.49)}, 3, 2, 2),
                ({NEW[3]: LOG(1.50), NEW[2]: LOG(1.45)}, 3, 3, 3),
                ({NEW[4]: LOG(1.52), NEW[3]: LOG(1.50), NEW[2]: LOG(1.40)}, 4, 3, 3),
                ({NEW[1]: LOG(1.30), NEW[2]: LOG(1.0), NEW[3]: LOG(1.0), NEW[4]: LOG(1.0), NEW[5]: LOG(1.0)}, 1, 1, 1),
                ({NEW[1]: LOG(1.005), NEW[2]: LOG(1.0), NEW[3]: LOG(1.0), NEW[4]: LOG(0.95), NEW[5]: LOG(0.95)},
                 1, 1, None)):
            with self.subTest(gains=gains):
                run = MRun(rate=noisy(effects={**GAIN, **gains}))
                gd, cs, kn, ch, depth, data = judged(run)
                self.assertEqual((ch["ref"], ch["chosen"], depth), (ref, chosen, setting))

    def test_a_chosen_depth_not_eligible_falls_to_the_smallest_near_eligible_one(self):
        run = MRun(rate=noisy(effects={**GAIN, NEW[1]: LOG(1.005), NEW[2]: LOG(0.95), NEW[3]: LOG(1.02),
                                       NEW[4]: LOG(0.95), NEW[5]: LOG(0.95)}, sd=0.002, run_sd=0.0005))
        gd, cs, kn, ch, depth, data = judged(run)
        self.assertEqual((ch["ref"], ch["chosen"]), (3, 1))
        self.assertFalse(cs["pos"][1]["eligible"])
        self.assertTrue(cs["pos"][3]["eligible"])
        self.assertEqual(depth, 3)

    def test_a_depth_failing_the_crash_rule_takes_no_part(self):
        run = MRun()
        gd, cs, kn, ch, depth, data = judged(run, failing={NEW[3]})
        self.assertEqual((ch["ref"], ch["judged"], ch["level"]), (2, [1, 2, 4, 5], 1 - 0.05 / 3))
        self.assertNotIn(3, ch["vs"])
        self.assertEqual(depth, 2)
        gd, cs, kn, ch, depth, data = judged(run, failing={NEW[2]})
        self.assertEqual((ch["ref"], ch["chosen"]), (3, 3))

    def test_a_nearness_comparison_not_judged_reads_as_near(self):
        run = MRun()
        for p in ORDER[:11]:
            for b in range(7):
                run.drop(NEW[3], b, p)
        gd, cs, kn, ch, depth, data = judged(run)
        self.assertFalse(cs["pos"][3]["judged"])
        self.assertEqual(ch["ref"], 2)
        self.assertEqual(ch["chosen"], 2)
        # depth 1, not judged against depth 2 when its own requests are short, reads near
        run = MRun(rate=noisy(effects={**GAIN, NEW[2]: LOG(1.47), NEW[3]: LOG(1.30)}))
        gd, cs, kn, ch, depth, data = judged(run)
        cs["pos"][1]["est"] = dict(cs["pos"][1]["est"])
        with mock.patch.object(MR, "estimate", side_effect=lambda v, lvl, g, o: {**GR.estimate(
                v, lvl, g, min_blocks=4, min_docs=90, units=tuple(o)), "judged": False}):
            ch2 = MR.choose(gd, cs, set())
        self.assertTrue(all(ch2["near"].values()))
        self.assertEqual(ch2["chosen"], 1)
        # the report says so where it applies: depth 1 and the reference (3) each short at six prompts
        run = MRun()
        for arm, ps in ((NEW[1], ORDER[:6]), (NEW[3], ORDER[6:12])):
            for p in ps:
                for b in range(7):
                    run.drop(arm, b, p)
        rc, out = run.report()
        self.assertIn("- the reference: depth 3; near it: depth 1, depth 2, depth 3; chosen: depth 1;", out)
        self.assertRegex(out, r"\n- depth 1 against the reference is not judged \(88 prompts kept[^\n]*\): it "
                               r"reads as near, since Phase A's rule counts a depth near unless it is shown more "
                               r"than 2 % slower\n")


def cmp(m=0.0, lo=None, hi=None, judged=True, why=None, verdict=None, arms=(), family="x", **kw):
    lo = m - 0.01 if lo is None else lo
    hi = m + 0.01 if hi is None else hi
    return {"family": family, "label": family, "arms": arms, "judged": judged, "why": why, "verdict": verdict,
            "est": {"m": m, "lo": lo, "hi": hi, "judged": True, "docs": [], "gone": [], "short": [], "level": 0.95},
            **kw}


def fake_cs(kn_m=0.0, text=True, pos=None, old=None, head=None, claim=None):
    """Comparisons as `comparisons` and `judge` leave them, from point estimates."""
    pos = pos or {1: LOG(1.29), 2: LOG(1.45), 3: LOG(1.50), 4: LOG(1.45), 5: LOG(1.40)}
    old = old or {1: LOG(1.30), 2: LOG(1.39), 3: LOG(1.36)}
    head = head or {1: (LOG(0.995), "not shown either way", False), 2: (LOG(1.04), "faster", False),
                    3: (LOG(1.15), "faster", False)}
    claim = claim or {3: (LOG(1.03), "faster"), 4: (LOG(1.0), "not shown either way"),
                      5: (LOG(0.97), "slower")}
    return {"kn": {"rate": {"judged": True, "m": kn_m, "lo": kn_m - 0.002, "hi": kn_m + 0.002},
                   "text": {"judged": True, "holds": text, "differ": [] if text else [MID], "some": {}, "short": [],
                            "n_judged": 100}},
            "pos": {n: cmp(m, arms=(NEW[n],), verdict="faster", eligible=True, lo=m - 0.02) for n, m in pos.items()},
            "old": {n: {"est": {"m": m}} for n, m in old.items()},
            "head": {n: cmp(m, arms=(NEW[n], OLD[n]), verdict=v, blocks_move=bm, family="head", r=0.001, k=1.0)
                     for n, (m, v, bm) in head.items()},
            "claim": {n: cmp(m, arms=(NEW[n], NEW[2]), verdict=v) for n, (m, v) in claim.items()},
            "k": math.exp(kn_m), "cost": {}}


def fake_ch(chosen=2, ref=3):
    return {"judged": [1, 2, 3, 4, 5], "ref": ref, "chosen": chosen, "near": {n: n in (2, 3) for n in range(1, 6)},
            "vs": {n: cmp(arms=(NEW[n], NEW[ref]), verdict="near") for n in (1, 2, 4, 5) if n != ref}, "level": 0.9875}


def fake_sw(slower=False, judged=True, depth=2):
    return {**cmp(LOG(1.01), arms=(MR.setting_arm(depth), OLD[2]), verdict="v", judged=judged,
                  why=None if judged else "12 prompts kept"), "slower": slower if judged else None}


class TheDecision(unittest.TestCase):
    """Every branch of the registered rule, and the README's words, exactly."""

    def dec(self, cs=None, ch=None, sw="x", depth=2, failing=(), gated=False, kn="holds"):
        cs = cs or fake_cs()
        sw = fake_sw(depth=depth) if sw == "x" else sw
        return MR.decision(cs, ch or fake_ch(), sw, depth, set(failing), gated, kn)

    def test_no_verdicts_or_the_known_negative_keeps_the_old_file(self):
        for gated, kn, why in ((True, "holds", "no verdicts in this run"),
                               (False, "text fails", "the known negative's text part fails, so the files are not "
                                                     "shown to decode the main model alike"),
                               (False, "not judged", "the known negative is not judged, so the files are not shown "
                                                     "to decode the main model alike")):
            for failing, setting, d1 in (((), 2, 1), ((OLD[2],), None, 1), ((OLD[1],), 2, None),
                                         ((OLD[1], OLD[2]), None, None)):
                with self.subTest(gated=gated, kn=kn, failing=failing):
                    d = self.dec(gated=gated, kn=kn, failing=failing)
                    self.assertEqual((d["taken"], d["file"], d["setting"], d["depth1"]),
                                     (False, "old", setting, ("old", d1)))
                    self.assertEqual(d["why"], why)
        d = self.dec(gated=True)
        self.assertEqual(MR.decision_lines(d, 2), [
            "- no decision (no verdicts in this run)",
            "- later phases: the old file, depth 2; the setting applies to one request at a time, with thinking on, "
            "on prompts below 65,536 tokens, on the #33778 build",
            "- the depth-1 settings: the old file, depth 1",
            "- the README says: Later phases keep the old file (no verdicts in this run), with Phase H's setting, the "
            "#33778 build at depth 2.",
            "- the README says: Requests of 65,536 tokens or more, and phases with thinking off or requests in "
            "flight, stay on the old file at depth 1: no decision was taken.",
            "- next: Phase I's registration is revised, before any Phase I data and in a commit of its own, to run "
            "on the old file.",
            "- next: Phases J and K use the old file.",
            "- next: Both files are kept on disk.",
            "- measured with the card at stock clocks (both offsets at 0)"])
        d = self.dec(gated=True, failing=(OLD[1], OLD[2]))
        self.assertEqual(d["readme"], [
            "Later phases keep the old file (no verdicts in this run), without speculation until a registered rerun, "
            f"since {OLD[2]} fails the crash rule.",
            "Requests of 65,536 tokens or more, and phases with thinking off or requests in flight, run without "
            "speculation until a registered rerun: they stay on the old file (no decision was taken), and "
            f"{OLD[1]} fails the crash rule."])

    def test_the_rule_in_order(self):
        cases = (
            # (depth, failing, switch, file, setting, first README line)
            (2, (NEW[2],), fake_sw(), "old", 2,
             f"Later phases use the old file at depth 2: the new file's setting, {NEW[2]}, fails the crash rule."),
            (2, (NEW[2], OLD[2]), None, "old", None,
             f"Later phases use the old file without speculation until a registered rerun: {NEW[2]} and {OLD[2]} "
             f"both fail the crash rule."),
            (3, (OLD[2],), None, "new", 3,
             f"Later phases use the new file with its setting, depth 3: {OLD[2]} fails the crash rule, so the switch "
             f"is not read."),
            (2, (), fake_sw(), "new", 2, "Later phases use the new file with its setting, depth 2: the switch does "
                                         "not show it slower than the old file at depth 2."),
            (None, (), fake_sw(depth=None), "new", None, "Later phases use the new file with its setting, no "
                                                         "speculation: the switch does not show it slower than the "
                                                         "old file at depth 2."),
            (2, (), fake_sw(slower=True), "old", 2, "Later phases use the old file at depth 2: the switch shows the "
                                                    "new file's setting slower than it."),
            (2, (), fake_sw(judged=False), "old", 2, "Later phases use the old file at depth 2: the switch is not "
                                                     "judged (12 prompts kept)."))
        for depth, failing, sw, f, setting, line in cases:
            with self.subTest(depth=depth, failing=failing):
                d = self.dec(depth=depth, failing=failing, sw=sw)
                self.assertTrue(d["taken"])
                self.assertEqual((d["file"], d["setting"], d["new_setting"]), (f, setting, depth))
                self.assertEqual(d["readme"][0], line)

    def test_the_depth_1_settings_move_only_as_registered(self):
        move = ("Requests of 65,536 tokens or more, and phases with thinking off or requests in flight, keep depth 1 "
                "and move to the new file: the head at depth 1 is judged and not shown slower with the guard, and "
                f"{NEW[1]} does not fail the crash rule.")

        def stay(why):
            return (f"Requests of 65,536 tokens or more, and phases with thinking off or requests in flight, stay on "
                    f"the old file at depth 1: {why}.")
        blocked = fake_cs(head={1: (LOG(0.99), "not shown either way", True), 2: (LOG(1.04), "faster", False),
                                3: (LOG(1.15), "faster", False)})
        unjudged = fake_cs()
        unjudged["head"][1].update(judged=False, why="9 prompts kept", blocks_move=None)
        for cs, failing, sw, d1, line in (
                (fake_cs(), (), fake_sw(), ("new", 1), move),
                (blocked, (), fake_sw(), ("old", 1),
                 stay("the head at depth 1 is shown slower with the guard on the old file's side")),
                (unjudged, (), fake_sw(), ("old", 1), stay("the head at depth 1 is not judged (9 prompts kept)")),
                (fake_cs(), (NEW[1],), fake_sw(), ("old", 1), stay(f"{NEW[1]} fails the crash rule")),
                (fake_cs(), (), fake_sw(slower=True), ("old", 1),
                 stay("later phases' setting is not on the new file")),
                (fake_cs(), (OLD[1],), fake_sw(), ("new", 1), move)):
            with self.subTest(line=line, failing=failing):
                d = self.dec(cs=cs, failing=failing, sw=sw)
                self.assertEqual((d["depth1"], d["readme"][-1]), (d1, line))
        # the old file's depth 1 failing, and the move not made: without speculation
        d = self.dec(cs=blocked, failing=(OLD[1],))
        self.assertEqual(d["depth1"], ("old", None))
        self.assertEqual(d["readme"][-1], "Requests of 65,536 tokens or more, and phases with thinking off or "
                                          "requests in flight, run without speculation until a registered rerun: they "
                                          "stay on the old file (the head at depth 1 is shown slower with the guard "
                                          f"on the old file's side), and {OLD[1]} fails the crash rule.")

    def test_what_changes_next(self):
        for f, s, first in (("new", 2, "to run on the new file."), ("new", 3, "to run on the new file; its depth-2 "
                                                                              "arm becomes depth 3."),
                            ("new", 5, "to run on the new file; its depth-2 arm becomes depth 5."),
                            ("old", 2, "to run on the old file."), ("new", None, "to run on the new file.")):
            with self.subTest(f=f, s=s):
                got = MR.next_steps({"file": f, "setting": s})
                self.assertEqual(got[0], "Phase I's registration is revised, before any Phase I data and in a commit "
                                         "of its own, " + first)
                self.assertEqual(got[1:], [f"Phases J and K use the {f} file.", "Both files are kept on disk."])


class TheClaim(unittest.TestCase):
    def test_holds_fails_and_not_settled(self):
        for pos2, verdicts, want in (
                (LOG(1.6), ("slower", "slower", "slower"), "holds"),
                (LOG(1.6), ("slower", "not shown either way", "slower"), "not settled"),
                (LOG(1.4), ("slower", "slower", "slower"), "not settled"),
                (LOG(1.6), ("slower", "faster", "slower"), "fails"),
                (LOG(1.4), ("faster", "not shown either way", "slower"), "fails"),
                (LOG(1.6), (None, "slower", "slower"), "not settled")):
            with self.subTest(verdicts=verdicts, pos2=pos2):
                cs = fake_cs(pos={1: LOG(1.3), 2: pos2, 3: LOG(1.5), 4: LOG(1.45), 5: LOG(1.4)},
                             claim={n: (0.0, v) for n, v in zip((3, 4, 5), verdicts)})
                if verdicts[0] is None:
                    cs["claim"][3].update(judged=False)
                self.assertTrue(MR.claim_state(cs).startswith(want), MR.claim_state(cs))


def not_eligible(n):
    cs = fake_cs()
    cs["pos"][n].update(eligible=False)
    return cs


class TheScoring(unittest.TestCase):
    """Each prediction hit, missed and not scored, as registered."""

    def texts(self, n=0):
        return {d: {"pairs": 1000, "differ": n if d == 2 else 0} for d in (1, 2, 3)}

    def acct(self, moves=(-0.07, 0.12, 0.24)):
        return {"moves": list(moves), "holds": [abs(moves[0]) <= 0.03, moves[1] > 0.03, moves[2] > 0.03]}

    def score(self, cs=None, ch="x", sw="x", failing=(), gated=False, kn="holds", material=(), texts=None, acct="x"):
        cs = cs or fake_cs(head={1: (LOG(0.993), "not shown either way", False), 2: (LOG(1.04), "faster", False),
                                 3: (LOG(1.15), "faster", False)})
        out = MR.predictions(cs, fake_ch() if ch == "x" else ch, fake_sw() if sw == "x" else sw, set(failing), gated,
                             kn, list(material), texts or self.texts(), self.acct() if acct == "x" else acct)
        return {name.split(".")[0] + ("o" if "old arms" in name else "t" if "texts" in name else ""): res
                for name, res in out}

    def test_every_prediction_hit(self):
        got = self.score()
        self.assertEqual(sorted(got), ["1", "2", "2o", "3", "4", "4t", "5", "6", "7", "8"])
        for k, v in got.items():
            self.assertTrue(v.startswith("hit"), (k, v))
        self.assertEqual(got["2o"], "hit (1.30, 1.39)")
        self.assertEqual(got["3"], "hit (depth 1 1.29, depth 2 1.45, depth 3 1.50)")
        self.assertEqual(got["4"], "hit (0.99 not shown either way, 1.04 faster, 1.15 faster)")
        self.assertEqual(got["7"], "hit (-0.070, +0.120, +0.240)")

    def test_each_prediction_missed(self):
        cases = {
            "1": dict(cs=fake_cs(kn_m=0.02)),
            "2": dict(cs=not_eligible(3)),
            "2o": dict(cs=fake_cs(old={1: LOG(1.30), 2: LOG(1.42), 3: LOG(1.3)})),
            "3": dict(cs=fake_cs(pos={1: LOG(1.31), 2: LOG(1.45), 3: LOG(1.50), 4: LOG(1.4), 5: LOG(1.4)})),
            "4": dict(cs=fake_cs(head={1: (LOG(0.995), "not shown either way", False), 2: (LOG(1.04), "faster", False),
                                       3: (LOG(1.15), "not shown either way", False)})),
            "4t": dict(texts=self.texts(3)),
            "5": dict(ch=fake_ch(chosen=3)),
            "6": dict(cs=fake_cs(claim={3: (0.0, "not shown either way"), 4: (0, "slower"), 5: (0, "slower")})),
            "7": dict(acct=self.acct((-0.02, 0.12, 0.24))),
            "8": dict(sw=fake_sw(slower=True))}
        for k, kw in cases.items():
            with self.subTest(prediction=k):
                self.assertTrue(self.score(**kw)[k].startswith("miss"), self.score(**kw)[k])
        # the known negative's text part alone misses prediction 1
        self.assertTrue(self.score(cs=fake_cs(text=False))["1"].startswith("miss"))
        self.assertTrue(self.score(acct=self.acct((-0.07, 0.03, 0.24)))["7"].startswith("miss"))

    def test_a_run_without_verdicts_scores_prediction_1_alone(self):
        got = self.score(gated=True, ch=None, sw=None)
        self.assertTrue(got["1"].startswith("hit"), got["1"])
        for k, v in got.items():
            if k != "1":
                self.assertEqual(v, "not scored: no verdicts in this run", k)
        got = self.score(gated=True, ch=None, sw=None, material=["the prompt file"])
        self.assertEqual(got["1"], "not scored: no verdicts in this run, and the run's prompt file, build or new file "
                                   "is not the registered one")
        cs = fake_cs()
        cs["kn"]["text"]["judged"] = False
        self.assertEqual(self.score(cs=cs, gated=True, ch=None, sw=None)["1"],
                         "not scored: the known negative is not judged")

    def test_an_arm_failing_or_a_comparison_not_judged_is_not_scored(self):
        got = self.score(failing=(NEW[3],))
        for k in ("2", "3", "5", "6", "7"):
            self.assertTrue(got[k].startswith("not scored"), (k, got[k]))
        for k in ("1", "2o", "8"):
            self.assertTrue(got[k].startswith(("hit", "miss")), (k, got[k]))
        got = self.score(failing=(OLD[1],))
        self.assertEqual(got["2o"], "not scored: an arm failing the crash rule")
        self.assertTrue(got["4t"].startswith("not scored"))
        cs = fake_cs()
        cs["head"][2].update(judged=False, why="the known negative's text part fails")
        got = self.score(cs=cs)
        self.assertEqual(got["4"], "not scored: the known negative's text part fails")
        self.assertTrue(got["4t"].startswith("hit"))
        self.assertEqual(self.score(sw=None)["8"], "not scored: the switch is not read")
        self.assertTrue(self.score(acct=None)["7"].startswith("not scored: the shares by position"))

    def test_the_numbers_are_the_registrations(self):
        num = MR.registered_numbers()
        self.assertEqual(num["2old"], {OLD[1]: 1.30, OLD[2]: 1.39})
        self.assertEqual(num[3], {NEW[1]: (1.29, 1.29), NEW[2]: (1.41, 1.49), NEW[3]: (1.44, 1.55)})
        self.assertEqual(num[4], {1: (0.99, 1.00), 2: (1.01, 1.07), 3: (1.12, 1.20)})
        self.assertEqual((num[5], num[6], num[7], num[8]), (2, True, True, True))
        sec = MR.section()
        self.assertIn("8. The switch does not show the new file slower (scored on the switch alone)", sec)


class TheCrashRule(unittest.TestCase):
    """Each MTP arm against its own file's baseline."""

    def att(self, arm, tokens, crash=None):
        return {"arm": arm, "tokens": tokens, "crash": crash, "answered": crash is None}

    def test_each_mtp_arm_against_its_own_files_baseline(self):
        c = TH_crash("t", 1, 1, (109,), True, True, True, 80)
        o = TH_crash("t", 1, 1, (13,), False, True, True, 80)
        base = [self.att(a, 10000 if D.is_baseline(a) else 1000) for a in M_ARMS]
        for arm in [*(OLD[n] for n in (1, 2, 3)), *(NEW[n] for n in (1, 2, 3, 4, 5))]:
            with self.subTest(arm=arm):
                got = MR.crash_rule(base + [self.att(arm, 100, c), self.att(arm, 100, o), self.att(arm, 100, c)])
                self.assertTrue(got[arm]["failing"])
                self.assertEqual(got[arm]["against"], NB if arm.endswith("-mtp1207") else OB)
                self.assertEqual([a for a, r in got.items() if r["failing"]], [arm])
        # crashes of one file's baseline weigh against that file's arms alone
        even = [self.att(a, 1000) for a in M_ARMS]
        got = MR.crash_rule(even + [self.att(NB, 0, c)] * 6 + [self.att(NEW[2], 0, c)] * 6)
        self.assertFalse(got[NEW[2]]["failing"])
        got = MR.crash_rule(even + [self.att(OB, 0, c)] * 6 + [self.att(NEW[2], 0, c)] * 6)
        self.assertTrue(got[NEW[2]]["failing"])
        self.assertEqual(got[NEW[2]]["base"], 0)
        # an unreadable kernel log: O in an MTP arm, out of a baseline's count
        u = TH_crash("t", 1, 1, None, False, False, True, 80)
        got = MR.crash_rule(base + [self.att(NEW[4], 100, u)] * 3)
        self.assertTrue(got[NEW[4]]["failing"] and got[NEW[4]]["rests_on_unreadable"])
        got = MR.crash_rule(base + [self.att(NB, 100, u)] * 5 + [self.att(NEW[4], 100, c)] * 3)
        self.assertEqual(got[NEW[4]]["base"], 0)


class TheServers(unittest.TestCase):
    """A request whose server did not load its arm's file, or whose MTP server's draft context
    names another, does not count."""

    def test_the_file_and_the_draft_context_of_every_arm(self):
        for arm in M_ARMS:
            mine = f"{NEW_DIR if arm.endswith('-mtp1207') else OLD_DIR}/{OLD_NAME}"
            other = f"{OLD_DIR if arm.endswith('-mtp1207') else NEW_DIR}/{OLD_NAME}"
            edits = [("model_path", other, "its server log names the model")]
            edits += ([("mtp_draft_model", other, "creates the MTP draft context against"),
                       ("mtp_draft_model", None, "creates the MTP draft context against")] if D.is_mtp(arm)
                      else [("mtp_draft_model", mine, "a baseline whose log creates an MTP draft context")])
            for key, value, why in edits:
                with self.subTest(arm=arm, key=key, value=value):
                    run = MRun()
                    run.recs[("sq1", arm, 5)]["servers"][0]["server_identity"][key] = value
                    data = run.data()
                    bad = [a for a in data["attempts"] if not a["ok"]]
                    self.assertEqual({(a["arm"], a["block"]) for a in bad}, {(arm, 5)})
                    self.assertEqual(len(bad), 100)
                    self.assertIn(why, bad[0]["why"])


class TheGates(unittest.TestCase):
    """Every registered reason for no verdicts."""

    def why(self, run: MRun) -> list[str]:
        return MR.gates(run.save(), run.data())

    def test_a_clean_run_has_none(self):
        self.assertEqual(self.why(MRun()), [])
        rc, out = MRun().report()
        self.assertEqual(rc, 0)
        self.assertNotIn("No verdicts", out)

    def test_each_gate(self):
        def env_edit(old, new):
            def f(run):
                e = run.dir / "env.txt"
                t = e.read_text()
                assert old in t, old
                e.write_text(t.replace(old, new))
            return f
        new = MR.registered_new_file()
        for name, edit, why in (
                ("complete", lambda run: (run.dir / "RUN_COMPLETE").unlink(), "the driver did not write RUN_COMPLETE"),
                ("run", env_edit("run: m1 ", "run: i1 "), "env.txt names run 'i1', not m1"),
                ("control", env_edit("positive control: pass", "positive control: fail"),
                 "env.txt records no passing control from a Phase M load pilot"),
                ("new file", env_edit(f"sha256 {new[1]} (", f"sha256 {'0' * 64} ("),
                 "env.txt does not record both model files hashed against their registered sha256"),
                ("model check", env_edit("checked: 4 files, 3 distinct", "checked: 3 files, 3 distinct"),
                 "env.txt does not record both model files hashed against their registered sha256"),
                ("alt files", lambda run: run.man["alt_target_files"][0].update(sha256="0" * 64),
                 "sq1 the new file's splits hash to"),
                ("alt files 2", lambda run: run.man["alt_target_files"][1].update(sha256="0" * 64),
                 "sq1 the new file's splits hash to"),
                ("alt path", lambda run: run.man.update(alt_target="/r/models/UD-IQ4_XS-mtp1208/" + OLD_NAME),
                 "sq1 alt_target is"),
                ("old files", lambda run: run.man["target_files"][1].update(sha256="0" * 64),
                 "sq1 target files hash to"),
                ("arm target", lambda run: run.man["arm_target"].update({NEW[4]: run.man["target"]}),
                 "sq1 manifest arm_target is"),
                ("suffix", lambda run: run.man.update(model_suffix="-mtp"), "sq1 manifest model_suffix is"),
                ("seed", lambda run: run.man.update(schedule_seed=20261217), "sq1 manifest schedule_seed is"),
                ("blocks", lambda run: run.man.update(repeats=6), "sq1 manifest repeats is"),
                ("tokens", lambda run: run.man.update(max_tokens=2048), "sq1 manifest max_tokens is"),
                ("stream", lambda run: run.man.update(stream=True), "sq1 manifest streams its requests"),
                ("hang", lambda run: (run.dir / "sq1" / "HANG.json").write_text("{}"), "sq1 has HANG.json")):
            with self.subTest(gate=name):
                run = MRun()
                edit(run)
                got = self.why(run)
                self.assertTrue(any(why in x for x in got), (why, got))

    def test_a_retrys_manifest_must_hash_the_same_model_files(self):
        run = MRun()
        run.drop(NEW[2], 4, MID)
        run.retry("retry", NEW[2], 4, [MID])
        self.assertEqual(self.why(run), [])
        run.save()
        f = run.dir / f"retry_{NEW[2]}_rep4" / "manifest.json"
        m = json.loads(f.read_text())
        m["alt_target_files"][0]["sha256"] = "1" * 64
        f.write_text(json.dumps(m))
        got = MR.gates(run.dir, MR.load(run.dir))
        self.assertTrue(any("hashed other model files than sq1 did" in x for x in got), got)
        self.assertTrue(any(f"retry_{NEW[2]}_rep4 the new file's splits hash to" in x for x in got), got)

    def test_no_verdicts_still_reports_and_scores_prediction_1(self):
        run = MRun()
        (run.dir / "RUN_COMPLETE").unlink()
        rc, out = run.report()
        self.assertEqual(rc, 1)
        self.assertIn("No verdicts: the driver did not write RUN_COMPLETE.", out)
        self.assertIn("- no decision (no verdicts in this run)", out)
        self.assertRegex(out, r"- 1\. the known negative holds: .*: hit \(")
        self.assertIn("- 8. the switch does not show the new file slower: not scored: no verdicts in this run", out)
        self.assertIn("\n### The post's claim: not judged: no verdicts in this run\n", out)


class TheDescribed(unittest.TestCase):
    def test_a_baselines_agreement_with_itself_needs_two_blocks(self):
        def row(text):
            return {"row": {"reasoning_content": "", "content": text}}
        tab = {(OB, 0, "a"): row("x"), (OB, 0, "b"): row("x"), (OB, 1, "b"): row("x"),
               (OB, 0, "c"): row("x"), (OB, 3, "c"): row("y"), (NB, 0, "a"): row("z")}
        self.assertEqual(MR.self_agreement(tab, OB), (1, 2))
        self.assertEqual(MR.self_agreement(tab, NB), (0, 0))

    def test_the_choice_without_a_decision_names_no_setting(self):
        run = MRun()
        for b in range(10):
            run.edit(NB, b, MID, content="another text")
        rc, out = run.report()
        self.assertIn("; chosen: depth 2; no decision is taken (the known negative's text part fails or it is not "
                      "judged), so the new file has no setting\n", out)
        self.assertNotIn("the new file's setting:", out)
        self.assertIn("\nThe known negative's text part fails: the files are not shown to decode the main model "
                      "alike, so the head and the switch give no verdicts", out)
        # the known negative not judged: the old baseline short of blocks at twelve prompts, the new depths judged
        run = MRun()
        for p in ORDER[:12]:
            for b in range(7):
                run.drop(OB, b, p)
        gd, cs, kn, ch, depth, data = judged(run)
        self.assertEqual(kn, "not judged")
        self.assertTrue(all(c["judged"] for c in cs["pos"].values()))
        self.assertEqual(cs["head"][2]["why"], "the known negative is not judged")
        rc, out = run.report()
        self.assertIn("; chosen: depth 2; no decision is taken (the known negative's text part fails or it is not "
                      "judged), so the new file has no setting\n", out)
        self.assertNotIn("the new file's setting:", out)
        self.assertIn("\nThe known negative is not judged: the files are not shown to decode the main model alike",
                      out)
        self.assertIn("- no decision (the known negative is not judged, so the files are not shown to decode the "
                      "main model alike)\n", out)
        rc, out = MRun().report()
        self.assertIn("; chosen: depth 2; the new file's setting: depth 2\n", out)

    def test_every_comparison_by_kind_names_every_family(self):
        rc, out = MRun().report()
        lines = [x for x in out.splitlines() if x.startswith("  - ")]
        self.assertTrue(lines)
        for x in lines:
            for name in (f"known negative {NB} against {OB} ", f"positive control {NEW[5]} against {NB} ",
                         "head depth 2 ", f"choice {NEW[1]} against {NEW[3]} ", f"post's claim {NEW[4]} against ",
                         f"switch {NEW[2]} over {NB} against {OLD[2]} over {OB} "):
                self.assertIn(name, x)
        # the values: the known negative the new baseline over the old, the switch a difference in differences
        run, (gd, cs, kn, ch, depth, data) = clean()
        kind = sorted({m["kind"] for m in META.values() if m.get("kind")})[1]
        line = next(x for x in lines if x.startswith(f"  - {kind}: "))
        mine = [p for p in ORDER if META[p]["kind"] == kind]

        def mean_of(vals):
            v = [x for (p, _), x in vals.items() if p in mine]
            return GR.ratio(sum(v) / len(v))
        self.assertIn(f"known negative {NB} against {OB} {mean_of(gd.d(NB, OB)[0])};", line)
        self.assertIn(f"switch {NEW[2]} over {NB} against {OLD[2]} over {OB} {mean_of(gd.did(NEW[2], OLD[2])[0])}",
                      line)
        self.assertIn(f"choice {NEW[1]} against {NEW[3]} {mean_of(gd.d(NEW[1], NEW[3])[0])};", line)
        self.assertNotEqual(mean_of(gd.d(NB, OB)[0]), mean_of(gd.d(OB, NB)[0]))
        self.assertNotEqual(mean_of(gd.did(NEW[2], OLD[2])[0]), mean_of(gd.d(NEW[2], OLD[2])[0]))


class TheRetries(unittest.TestCase):
    def test_by_request_in_the_files_order_and_a_round_run_not_listed_again(self):
        run = MRun()
        for t in (ORDER[70], ORDER[3]):
            run.drop(NEW[5], 7, t)
        run.drop(OB, 2, MID)
        d = run.save()
        self.assertEqual(MR.retries(d, 1), [(OB, 2, [MID]), (NEW[5], 7, [ORDER[3], ORDER[70]])])
        (d / f"retry_{OB}_rep2").mkdir()
        self.assertEqual(MR.retries(d, 1), [(NEW[5], 7, [ORDER[3], ORDER[70]])])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(MR.main(["--retries", "1", str(d)]), 0)
        self.assertEqual(buf.getvalue(), f"{NEW[5]} 7 {ORDER[3]},{ORDER[70]}\n")


class TheReport(unittest.TestCase):
    def test_the_clean_runs_report(self):
        rc, out = MRun().report()
        self.assertEqual(rc, 0, out)
        for line in ("- Phase A's rule on the new file: depth 2",
                     "- later phases: the new file, depth 2; the setting applies to one request at a time, with "
                     "thinking on, on prompts below 65,536 tokens, on the #33778 build",
                     "- the depth-1 settings: the new file, depth 1",
                     "- the reference: depth 3; near it: depth 2, depth 3; chosen: depth 2; the new file's setting: "
                     "depth 2",
                     "- new against old: position 1 -0.070 (does not hold), position 2 +0.090 (holds), position 3 "
                     "+0.180 (holds)",
                     "### The post's claim: not settled (depth 3 not shown either way, depth 4 slower, depth 5 slower; "
                     "depth 2 is not the highest estimate)"):
            self.assertIn(line + "\n", out)
        for head in ("## Crashes", "## The families", "## Decision", "## Predictions", "## Described, not judged"):
            self.assertIn(f"\n{head}\n", out)
        self.assertNotIn("\r", out)


# ---------------------------------------------------------------- the model check --
MM = TH._load(ROOT / "bench" / "m_models.py", "m_models_t")


class TheModelCheck(unittest.TestCase):
    """bench/m_models.py: every file hashed whole against its registered sha256, nothing cached,
    the second split a hard link, a file met twice hashed once."""

    def setUp(self):
        self.t = TG.scratch()
        self.o1, self.o2, self.n1, self.n2 = write_models(self.t)

    def args(self, **over):
        want = {"o1": (self.o1, sha_of(self.o1)), "o2": (self.o2, sha_of(self.o2)), "n1": (self.n1, sha_of(self.n1))}
        out = []
        for k, (p, s) in want.items():
            s, size = over.get(k, (s, p.stat().st_size))
            out += ["--file", str(p), s, str(size)]
        return out + ["--link", str(self.n2), str(self.o2)]

    def run_main(self, argv) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = MM.main(argv)
        return rc, buf.getvalue()

    def test_the_registered_files_pass_and_the_record_line(self):
        rc, out = self.run_main(self.args())
        self.assertEqual(rc, 0, out)
        self.assertRegex(out.splitlines()[-1], r"^checked: 3 files, 3 distinct, \d+\.\d s$")
        self.assertIn(f"link: {self.n2} is {self.o2}", out)
        self.assertEqual(out.count("sha256 ok: "), 3)
        # as the driver passes them: the new directory's second split as a file too, hashed once
        o2 = ["--file", str(self.n2), sha_of(self.o2), str(self.o2.stat().st_size)]
        rc, out = self.run_main(self.args() + o2)
        self.assertEqual(rc, 0, out)
        self.assertRegex(out.splitlines()[-1], r"^checked: 4 files, 3 distinct, \d+\.\d s$")
        self.assertIn(f"sha256 ok: {self.n2} {sha_of(self.o2)} {self.o2.stat().st_size} bytes (the same file as "
                      f"{self.o2})", out)

    def test_each_file_of_another_sha256_or_size_is_refused(self):
        for k in ("o1", "o2", "n1"):
            with self.subTest(file=k):
                rc, out = self.run_main(self.args(**{k: ("0" * 64, {"o1": self.o1, "o2": self.o2,
                                                                     "n1": self.n1}[k].stat().st_size)}))
                self.assertEqual(rc, 1, out)
                self.assertEqual(out.count("REFUSED: "), 1, out)
                self.assertIn("not the registered " + "0" * 64, out)
                rc, out = self.run_main(self.args(**{k: (sha_of({"o1": self.o1, "o2": self.o2, "n1": self.n1}[k]), 5)}))
                self.assertEqual(rc, 1, out)
                self.assertIn("not the registered 5", out)

    def test_a_file_rewritten_with_its_size_and_times_kept_is_found(self):
        st = self.n1.stat()
        data = self.n1.read_bytes()
        self.n1.write_bytes(data[:-2] + b"X\n")
        os.utime(self.n1, ns=(st.st_atime_ns, st.st_mtime_ns))
        rc, out = self.run_main(self.args(n1=(hashlib.sha256(data).hexdigest(), len(data))))
        self.assertEqual(rc, 1, out)
        self.assertIn(f"{self.n1} has sha256", out)

    def test_a_second_split_that_is_a_copy_is_refused(self):
        self.n2.unlink()
        shutil.copy(self.o2, self.n2)
        rc, out = self.run_main(self.args())
        self.assertEqual(rc, 1, out)
        self.assertIn(f"REFUSED: {self.n2} is not a hard link to {self.o2}", out)

    def test_one_file_named_twice_is_hashed_once(self):
        calls = []
        real = MM.sha256_of
        with mock.patch.object(MM, "sha256_of", side_effect=lambda p: calls.append(p) or real(p)):
            lines, bad = MM.check([(str(self.o2), sha_of(self.o2), self.o2.stat().st_size),
                                   (str(self.n2), sha_of(self.o2), self.o2.stat().st_size)], [])
        self.assertEqual((bad, calls), ([], [str(self.o2)]))
        self.assertIn(f"sha256 ok: {self.n2} {sha_of(self.o2)} {self.o2.stat().st_size} bytes (the same file as "
                      f"{self.o2})", lines)


# ---------------------------------------------------------------- the pilot's control --
MC = TH._load(ROOT / "bench" / "m_control.py", "m_control_t")


class MPilotKit:
    """A Phase M load pilot as bench/run_d.sh leaves it: m1/ written by the runner against the
    fake #33778 build on the two kit files (BENCH_LOAD_PILOT=on, the ten arms), and the
    driver's files around it."""

    def __init__(self, peak: int | None = 23000):
        self.k = MKit()
        self.proc = self.k.run(BENCH_LOAD_PILOT="on", BENCH_ARMS=",".join(M_ARMS))
        assert self.proc.returncode == 0, self.proc.stdout + self.proc.stderr
        self.dir = self.k.t / "results" / "pilot" / "mload_20261220_000000"
        self.dir.mkdir(parents=True)
        shutil.move(str(self.k.out), str(self.dir / "m1"))
        self.sha = "ab" * 20
        rel = f"models/UD-IQ4_XS-mtp1207/{OLD_NAME}"
        self.new = (rel, sha_of(self.k.new1), self.k.new1.stat().st_size)
        (self.dir / "env.txt").write_text(
            "date: 2026-12-20T10:00:00+08:00\nrun: none  seed: none  arms: none\n"
            "pilot: load-m1  client cpus: 8-10  sampler cpu: 11\n"
            f"new model file: {rel} sha256 {self.new[1]} ({self.new[2]} bytes)\n"
            "model check: checked: 4 files, 3 distinct, 30.0 s\n"
            "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then 2130, 9751 MHz)\n"
            f"crash gate and every check of the card in the run: {' '.join(ZGATE)}\n"
            f"git: {self.sha} 0 modified tracked files\n")
        (self.dir / "offsets.txt").write_text(TG.OFFSETS_TXT)
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            (self.dir / f).write_text(TG.ZEROED_STATE)
        (self.dir / "RUN_COMPLETE").write_text("2026-12-20T10:00:00+08:00\n")
        self.argv = {}
        for arm in M_ARMS:
            f = self.dir / "m1" / f"{arm}__rep0.json"
            r = json.loads(f.read_text())
            if peak is not None:
                r["load_pilot"]["peak_mib"] = peak
            f.write_text(json.dumps(r))
            self.argv[arm] = r["servers"][0]["argv"]
        self.cpus = {s.get("cpus_allowed") for a in M_ARMS for s in self.record(a)["servers"]} - {None}

    def record(self, arm: str, d: Path | None = None) -> dict:
        return json.loads(((d or self.dir) / "m1" / f"{arm}__rep0.json").read_text())

    def copy(self) -> Path:
        d = TG.scratch() / "results" / "pilot" / self.dir.name
        shutil.copytree(self.dir, d, symlinks=True)
        return d

    def edit(self, d: Path, arm: str, fn) -> None:
        r = self.record(arm, d)
        fn(r)
        (d / "m1" / f"{arm}__rep0.json").write_text(json.dumps(r))

    def patched(self):
        """The kit's servers are not at the registered path, port or vCPUs, and its builds'
        record and model files are the kit's: those, and only those, are the kit's."""
        k = self.k
        s = contextlib.ExitStack()
        s.enter_context(mock.patch.object(HR, "h_argv", lambda man, arm: self.argv.get(arm)))
        s.enter_context(mock.patch.object(HR, "CPUS", tuple(self.cpus)))
        s.enter_context(mock.patch.object(MR, "read_builds", lambda: (k.builds, None)))
        s.enter_context(mock.patch.object(MR, "registered_record_sha", lambda: k.rec_sha))
        s.enter_context(mock.patch.object(MR, "registered_new_file", lambda: self.new))
        s.enter_context(mock.patch.object(D, "registered_target", lambda: {
            OLD_NAME: (k.old1.stat().st_size, sha_of(k.old1)), OLD2_NAME: (k.old2.stat().st_size, sha_of(k.old2))}))
        s.enter_context(mock.patch.object(MR, "registered_new_files", lambda: {
            ("UD-IQ4_XS-mtp1207", OLD_NAME): sha_of(k.new1), ("UD-IQ4_XS-mtp1207", OLD2_NAME): sha_of(k.old2)}))
        return s

    def control(self, d: Path | None = None) -> dict:
        with self.patched():
            return MC.control(d or self.dir)

    def main(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with self.patched(), contextlib.redirect_stdout(buf):
            rc = MC.main(list(argv))
        return rc, buf.getvalue()


class ThePilotControl(unittest.TestCase):
    """bench/m_control.py on a pilot the runner wrote: each registered check both ways."""

    @classmethod
    def setUpClass(cls):
        cls.kit = MPilotKit()

    def fails(self, edit, why: str) -> None:
        d = self.kit.copy()
        edit(d)
        v = self.kit.control(d)
        self.assertEqual(v["verdict"], "fail", why)
        self.assertTrue(any(why in x for x in v["reasons"]), (why, v["reasons"]))

    def test_the_clean_pilot_passes_and_records_the_texts(self):
        v = self.kit.control()
        self.assertEqual(v["verdict"], "pass", v["reasons"])
        tags = self.kit.k.tags(2)
        self.assertEqual(v["same_text"], {lab: {t: True for t in tags}
                                          for lab in ("baselines", "depth 1", "depth 2", "depth 3")})
        self.assertEqual(sorted(v["counts"]), sorted(M_ARMS))
        self.assertEqual(self.kit.k.alive_fakes(), [])

    def test_each_server_names_its_arms_file_and_its_draft_context(self):
        for arm in (OB, OLD[2], NB, NEW[3], NEW[5]):
            other = str(self.kit.k.old1 if arm.endswith("-mtp1207") else self.kit.k.new1)
            with self.subTest(arm=arm):
                self.fails(lambda d: self.kit.edit(d, arm, lambda r: r["servers"][0]["server_identity"].update(
                    model_path=other)), f"{arm} instance 1: its server log names the model")
                if D.is_mtp(arm):
                    self.fails(lambda d: self.kit.edit(d, arm, lambda r: r["servers"][0]["server_identity"].update(
                        mtp_draft_model=other)), f"{arm} instance 1: its log creates the MTP draft context against")
                else:
                    self.fails(lambda d: self.kit.edit(d, arm, lambda r: r["servers"][0]["server_identity"].update(
                        mtp_draft_model=other)), f"{arm} instance 1: a baseline whose log creates an MTP draft context")

    def test_a_server_that_answered_nothing_names_its_file_too(self):
        arm = NEW[4]

        def extra(r):
            s = dict(r["servers"][0], instance=2)
            s["server_identity"] = dict(s["server_identity"], model_path=str(self.kit.k.old1))
            r["servers"].append(s)
        self.fails(lambda d: self.kit.edit(d, arm, extra), f"{arm} instance 2: its server log names the model")

    def test_the_manifest_and_the_files_are_the_registered_ones(self):
        def man(fn):
            def f(d):
                p = d / "m1" / "manifest.json"
                m = json.loads(p.read_text())
                fn(m)
                p.write_text(json.dumps(m))
            return f
        self.fails(man(lambda m: m.update(model_suffix="-x")), "manifest.json is not the registered pilot: "
                                                                "['model_suffix']")
        self.fails(man(lambda m: m["arm_target"].update({NEW[1]: m["target"]})), "['arm_target']")
        self.fails(man(lambda m: m["alt_target_files"][0].update(sha256="0" * 64)), "the new file's splits hash to")
        self.fails(man(lambda m: m.update(stream=True)), "['stream']")
        self.fails(lambda d: (d / "env.txt").write_text((d / "env.txt").read_text().replace("new model file", "x")),
                   "env.txt does not record both model files hashed against their registered sha256")

    def test_phase_hs_checks_carry_over(self):
        self.fails(lambda d: self.kit.edit(d, NEW[2], lambda r: r["servers"][0]["server_log_facts"]["spec_params"]
                                           .update(n_max="3")), f"{NEW[2]} instance 1: its log shows parameters")
        self.fails(lambda d: self.kit.edit(d, NB, lambda r: r["rows"][0].update(drafted_any=True)),
                   f"{NB}: a baseline whose request drafted tokens")
        self.fails(lambda d: self.kit.edit(d, NEW[5], lambda r: r["load_pilot"].update(peak_mib=23700)),
                   f"{NEW[5]}: peak 23700 MiB, not at least 512 MiB under")
        self.fails(lambda d: self.kit.edit(d, OLD[3], lambda r: r["rows"][1].update(predicted_ms=1000.0)),
                   f"{OLD[3]} ")
        self.fails(lambda d: (d / "env.txt").write_text((d / "env.txt").read_text().replace("load-m1", "load-i1")),
                   "env.txt does not record a Phase M load pilot (pilot: load-m1)")
        self.fails(lambda d: (d / "m1" / "HANG.json").write_text("{}"),
                   "a request went unanswered within the load pilot's 900 s (the runner's limit under "
                   "BENCH_LOAD_PILOT=on; the run's is 120 s)")

    def test_require_takes_its_own_commit(self):
        d = self.kit.copy()
        rc, out = self.kit.main(str(d))
        self.assertEqual(rc, 0, out)
        self.assertIn("the same text, baselines (recorded, not checked):", out)
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual((rc, out.strip()), (0, f"pass {d} pilot commit {self.kit.sha} run commit {self.kit.sha}"))
        self.kit.edit(d, NEW[1], lambda r: r["load_pilot"].update(peak_mib=24000))
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual(rc, 1, out)
        self.assertIn("m_control.json is not what the records give now", out)
        d = self.kit.copy()
        rc, out = self.kit.main("--require", str(d), "--commit", self.kit.sha)
        self.assertEqual(rc, 1, out)
        self.assertIn("has no m_control.json", out)


# ---------------------------------------------------------------- the driver --
M_CASES = '''  bench/m_models.py) echo "m_models $*" >> "@STATE@/mmodels.log"
    [ -e "@STATE@/mmodels_fail" ] && { echo "REFUSED: x has sha256 y, not the registered z"; exit 1; }
    # the hash's threads raise the load, as three threads reading 52.5 GB from disk do
    [ -e "@STATE@/mmodels_load" ] && echo "1.85 1.20 0.90 3/1 1" > "@STATE@/../loadavg"
    echo "sha256 ok: x"; echo "checked: 4 files, 3 distinct, 30.0 s"; exit 0 ;;
  bench/m_control.py) echo "m_control $*" >> "@STATE@/mcontrol.log"
    [ -e "@STATE@/mcontrol_fail" ] && { echo "the pilot stopped"; exit 1; }; echo "control passes"; exit 0 ;;
  analysis/m_report.py) echo "m_report $*" >> "@STATE@/mreport.log"; cat "@STATE@/retries_$3" 2>/dev/null; exit 0 ;;
'''
M_PY_STUB = TH.H_PY_STUB.replace("  analysis/d_report.py)", M_CASES + "  analysis/d_report.py)", 1)
assert M_PY_STUB != TH.H_PY_STUB


def add_to_phase_m(reg: str, text: str) -> str:
    """The registration with `text` at the end of Phase M's section."""
    m = re.search(r"^## Phase M:.*?(?=^## |\Z)", reg, re.M | re.S)
    head, tail = reg[:m.end()], reg[m.end():]
    return head.rstrip("\n") + "\n" + text + ("\n" + tail if tail else "\n")


class MDKit(TH.HDKit):
    """tests.test_phase_h.HDKit with Phase M's: the record's sha256 replaced in Phase M's section,
    the new model file (sparse, at its registered size, with its check file) beside the old one
    and its second split a hard link, the stubs of its model check, control and report, and its
    pilot."""

    def __init__(self):
        super().__init__()
        repo = self.repo
        reg = (repo / "PREREGISTRATION.md").read_text()
        sec = MR.phase_m_section(reg)
        assert sec.count(TH.REAL_RECORD_SHA) == 1
        (repo / "PREREGISTRATION.md").write_text(reg.replace(sec, sec.replace(TH.REAL_RECORD_SHA, self.rec_sha)))
        rel, sha, size = MR.registered_new_file()
        self.new_rel, self.new_sha, self.new_size = rel, sha, size
        new = repo / rel
        new.parent.mkdir(parents=True)
        with open(new, "wb") as fh:
            fh.truncate(size)
        Path(f"{new}.sha256ok").write_text(f"{sha}  UD-IQ4_XS-mtp1207/{new.name}\n")
        os.link(repo / "models" / "UD-IQ4_XS" / OLD2_NAME, new.parent / OLD2_NAME)
        self.new = new
        (self.bin / "python3").write_text(M_PY_STUB.replace("@STATE@", str(self.state)))
        (repo / "results" / "pilot" / "mload_20000101_000000").mkdir(parents=True)
        self.commit("phase m")


class TheDriverZeroesTheOffsetsForM1(TG.TheDriverZeroesTheOffsets):
    """tests.test_phase_g's cases of the zeroing that name no run's own settings, for m1 and
    load-m1 (each of theirs for g1 is replaced below by m1's)."""

    RUN, PILOT, PILOT_DIR = "m1", "load-m1", "m1"

    def kit(self) -> MDKit:
        return MDKit()

    test_g1_is_zeroed_its_gate_is_the_zeroed_check_and_the_offsets_are_restored = None
    test_a_retry_line_that_is_not_arm_block_tags_of_this_run_stops_the_run = None
    test_a_pilots_hang_reaches_stopped_txt_and_the_console_without_its_times = None
    test_no_other_run_assigns_the_offsets = None

    def test_m1_is_zeroed_both_files_checked_and_the_offsets_are_restored(self):
        k = MDKit()
        (k.state / "zeroed_max").write_text("2105, 9501\n")
        t1, t2 = [json.loads(x)["tag"] for x in (k.repo / "bench" / "prompts" / "h_prompts.jsonl")
                  .read_text().splitlines()[:2]]
        p, out = self.drive(k, retries={"1": f"{NEW[4]} 7 {t1},{t2}\n", "2": ""})
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertTrue(out.name.startswith("m1_"))
        self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
        self.restored(k, p, out)
        gate = "bash bench/gpu_state.sh --expect-zeroed 2105,9501"
        for d in ("sq1", f"retry_{NEW[4]}_rep7"):
            e = k.runner_env(d)
            self.assertEqual(e.get("BENCH_CRASH_GATE"), gate, d)
            for kv in ("BENCH_PROMPTS=h100", "BENCH_CTX=16384", "BENCH_RESUME=on", "BENCH_REQUEST_LIMITS=all:120",
                       f"BENCH_PROMPT_FILE_SHA={k.file_sha}", f"BENCH_BUILD_RECORD_SHA={k.rec_sha}",
                       f"BENCH_ALT_SERVER_BIN={k.alt_dir / 'llama-server'}", "BENCH_BIN_SUFFIX=-pr33778",
                       f"BENCH_ALT_MODEL={k.new}", "BENCH_MODEL_SUFFIX=-mtp1207", "BENCH_MAX_TOKENS=512",
                       "BENCH_LOGPROBS=off", "BENCH_CACHE_PROMPT=off",
                       f"MODEL_TARGET={k.repo / 'models' / 'UD-IQ4_XS' / OLD_NAME}"):
                key, _, v = kv.partition("=")
                self.assertEqual(e.get(key), v, (d, key))
            self.assertNotIn("BENCH_STREAM", e)
        sq = k.runner_env("sq1")
        self.assertEqual((sq["BENCH_ARMS"], sq["BENCH_REPEATS"], sq["BENCH_ORDER"], sq["BENCH_SCHEDULE_SEED"]),
                         (",".join(M_ARMS), "10", "williams", "20261220"))
        rt = k.runner_env(f"retry_{NEW[4]}_rep7")
        self.assertEqual(tuple(rt.get(x) for x in ("BENCH_ARMS", "BENCH_REPEATS", "BENCH_ORDER", "BENCH_ONLY_TAGS",
                                                   "BENCH_BLOCK")), (NEW[4], "1", "cyclic", f"{t1},{t2}", "7"))
        self.assertTrue((k.state / "mreport.log").exists(), "analysis/m_report.py chose no retries")
        self.assertEqual((k.state / "mreport.log").read_text().split("\n")[:2],
                         [f"m_report analysis/m_report.py --retries 1 {out}",
                          f"m_report analysis/m_report.py --retries 2 {out}"])
        old1, old2 = k.repo / "models" / "UD-IQ4_XS" / OLD_NAME, k.repo / "models" / "UD-IQ4_XS" / OLD2_NAME
        reg = D.registered_target()
        self.assertEqual((k.state / "mmodels.log").read_text().split(),
                         ["m_models", "bench/m_models.py",
                          "--file", str(old1), reg[OLD_NAME][1], str(reg[OLD_NAME][0]),
                          "--file", str(old2), reg[OLD2_NAME][1], str(reg[OLD2_NAME][0]),
                          "--file", str(k.new.parent / OLD2_NAME), reg[OLD2_NAME][1], str(reg[OLD2_NAME][0]),
                          "--file", str(k.new), k.new_sha, str(k.new_size),
                          "--link", str(k.new.parent / OLD2_NAME), str(old2)])
        envtxt = (out / "env.txt").read_text()
        self.assertIn(f"new model file: {k.new_rel} sha256 {k.new_sha} ({k.new_size} bytes)\n", envtxt)
        self.assertIn("model check: checked: 4 files, 3 distinct, 30.0 s\n", envtxt)
        self.assertIn("positive control: control passes", envtxt)
        self.assertIn("run: m1  seed: 20261220", envtxt)
        self.assertIn(f"--require {k.repo}/results/pilot/mload_20000101_000000", (k.state / "mcontrol.log").read_text())
        self.assertIn("10 arms, 0 differences", (out / "argv_check.txt").read_text())
        for other in ("hreport.log", "ireport.log", "hcontrol.log", "icontrol.log"):
            self.assertFalse((k.state / other).exists(), other)

    def test_the_load_pilot_is_zeroed_and_checks_both_files(self):
        k = MDKit()
        p, out = self.drive(k, D_RUN=None, D_PILOT="load-m1")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue(out.name.startswith("mload_"))
        self.assertEqual(k.assigns(), TG.SET + TG.RESTORE)
        self.restored(k, p, out)
        e = k.runner_env("m1")
        for kv in (f"BENCH_ARMS={','.join(M_ARMS)}", "BENCH_REPEATS=1", "BENCH_ORDER=cyclic", "BENCH_LOAD_PILOT=on",
                   "BENCH_PROMPTS=h100", "BENCH_MODEL_SUFFIX=-mtp1207", f"BENCH_ALT_MODEL={k.new}",
                   "BENCH_CRASH_GATE=bash bench/gpu_state.sh --expect-zeroed 2120,9751"):
            key, _, v = kv.partition("=")
            self.assertEqual(e.get(key), v, key)
        self.assertTrue((k.state / "mmodels.log").exists())
        self.assertFalse((k.state / "mcontrol.log").exists())
        self.assertIn("10 arms, 0 differences", (out / "argv_check.txt").read_text())

    def test_a_retry_line_that_is_not_arm_block_tags_of_m1_stops_the_run(self):
        t1 = json.loads((ROOT / "bench" / "prompts" / "h_prompts.jsonl").read_text().splitlines()[0])["tag"]
        for line in (f"spec-mtpe-n2 2 {t1}", f"spec-mtpe-n4-pr33778 2 {t1}", f"{NEW[2]} x {t1}", f"{NEW[2]} 2"):
            with self.subTest(line=line):
                k = MDKit()
                p, out = self.drive(k, retries={"1": line + "\n", "2": ""})
                self.assertEqual(p.returncode, 2, (line, p.stderr))
                self.assertIn(f"retries_1.txt holds a line that is not ARM BLOCK TAGS of this m1 run: '{line}",
                              (out / "STOPPED.txt").read_text())
                self.restored(k, p, out)


class TheDriverRunsM1(unittest.TestCase):
    limit = 240
    RUN = "m1"
    drive = TG.TheDriverZeroesTheOffsets.drive

    def refused(self, k, p, out, text):
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(text, p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.assigns(), [])
        self.assertEqual(k.runs_log(), "")

    def test_the_mode_names_and_the_registered_square(self):
        k = MDKit()
        p, out = self.drive(k, D_PILOT="load-m1")
        self.refused(k, p, out, "D_PILOT=load-m1 is a pilot of its own; unset D_RUN")
        p, out = self.drive(k, D_RUN="m2")
        self.refused(k, p, out, "D_RUN=m2 is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1, j1, k1, n1, p1 or q1")
        src = (ROOT / "bench" / "run_d.sh").read_text()
        self.assertIn(f"  m1) SEED=20261220\n      ARMS={','.join(M_ARMS)}\n      REPEATS=10 ;;", src)
        self.assertIn(f"LOAD_M1={','.join(M_ARMS)}\n", src)
        sec = MR.section()
        self.assertIn("Ten, in one 10 x 10 Williams square, ten blocks, row order shuffled with seed 20261220", sec)
        for a in (OB, OLD[1], OLD[2], OLD[3], NB):
            self.assertIn(f"`{a}`", sec)
        self.assertIn("`spec-mtpe-nN-pr33778-mtp1207` for N = 1, 2, 3, 4 and 5", sec)

    def test_m1_needs_a_passing_control_of_this_clean_commit(self):
        k = MDKit()
        (k.state / "mcontrol_fail").write_text("")
        p, out = self.drive(k)
        self.refused(k, p, out, "the load pilot's control does not let Phase M run: the pilot stopped")
        k = MDKit()
        (k.repo / "results" / "pilot" / "mload_20000101_000000").rmdir()
        p, out = self.drive(k)
        self.refused(k, p, out, "no Phase M load pilot")
        k = MDKit()
        (k.repo / "results" / "pilot" / "mload_20000102_000000").mkdir()
        (k.repo / "results" / "pilot" / "iload_20000103_000000").mkdir()
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("mload_20000102_000000", (k.state / "mcontrol.log").read_text())

    def test_the_hash_runs_after_the_load_and_quiet_host_checks(self):
        # the hash's own load must not be what the load check reads: the stub raises it to 1.85
        for env in ({}, {"D_RUN": None, "D_PILOT": "load-m1"}):
            with self.subTest(env=env):
                k = MDKit()
                (k.state / "mmodels_load").write_text("")
                p, out = self.drive(k, **env)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertTrue((k.state / "mmodels.log").exists())
        src = (ROOT / "bench" / "run_d.sh").read_text()
        at = [src.index(x) for x in ("awk -v l=\"$load\" 'BEGIN{exit !(l < 1.0)}'",
                                     'quiet=$(timeout "$OBS_TIMEOUT" python3 bench/quiet_host.py --driver $$',
                                     'python3 bench/m_models.py "${M_ARGS[@]}"',
                                     "python3 -m unittest discover -q -s tests -t . > \"$PRE/preflight_tests.txt\"")]
        self.assertEqual(at, sorted(at))

    def test_both_files_are_checked_before_anything(self):
        def unlink_check(k):
            Path(f"{k.new}.sha256ok").unlink()
        for setup, why in (
                (lambda k: (k.state / "mmodels_fail").write_text(""),
                 "the model files are not the registered ones: REFUSED: x has sha256 y, not the registered z"),
                (unlink_check, f"{MR.registered_new_file()[0].split('/')[-1]} has no check file from "
                               f"bench/fetch_mtp1207.py matching the registered")):
            for env in ({}, {"D_RUN": None, "D_PILOT": "load-m1"}):
                with self.subTest(why=why, env=env):
                    k = MDKit()
                    setup(k)
                    p, out = self.drive(k, **env)
                    self.refused(k, p, out, why)

    def test_the_new_file_the_prompt_file_and_the_record_are_read_once_from_phase_ms_section(self):
        k = MDKit()
        rel, sha, size = MR.registered_new_file()
        nline = f"`{rel}`, sha256 `{'1' * 64}`, {size:,} bytes"
        pline = f"`bench/prompts/h_prompts.jsonl`, sha256 `{'1' * 64}`"
        rline = f"`{TH.RECORD_REL}` (sha256 {'1' * 64})"
        for text, why in ((nline, "Phase M's section gives the new model file's path, sha256 and size 2 times, "
                                  "not once"),
                          (pline, "Phase M's section gives the prompt file's sha256 2 times, not once"),
                          (rline, "Phase M's section gives the builds' record's sha256 2 times, not once"),
                          ("`BENCH_REQUEST_LIMITS=all:150` and BENCH_REQUEST_LIMITS",
                           "Phase M's section names BENCH_REQUEST_LIMITS 2 times")):
            with self.subTest(why=why):
                k2 = MDKit()
                k2.edit_reg(lambda r: add_to_phase_m(r, f"\n### Addendum to Phase M\n\n{text}\n"))
                p, out = self.drive(k2)
                self.refused(k2, p, out, why)
        # a limit line in Phase M's addendum is read; the same in Phase I's section is not m1's
        k = MDKit()
        k.edit_reg(lambda r: add_to_phase_m(r, "\n### Addendum to Phase M\n\n`BENCH_REQUEST_LIMITS=all:150`\n"))
        p, out = self.drive(k)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(k.runner_env("sq1")["BENCH_REQUEST_LIMITS"], "all:150")
