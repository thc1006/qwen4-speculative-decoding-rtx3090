"""analysis/q_predictions.py on the synthetic probe fixture, tests/fixtures/q_probe_fixture/: each
printed number against an independent computation here, the probe read only by its sha256, the
census of the section's decimals against the labelled output, and the schedule's balance."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import math
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("q_predictions_t", ROOT / "analysis" / "q_predictions.py")
Q = importlib.util.module_from_spec(_s)
_s.loader.exec_module(Q)  # type: ignore[union-attr]
FIX = ROOT / "tests" / "fixtures" / "q_probe_fixture"
SUMMARY = json.loads((FIX / "summary.json").read_text())
SES, TM = Q.sessions(), Q.times()
V = Q.figures(SUMMARY, SES, TM)
N = NormalDist()


def run(*args):
    p = subprocess.run([sys.executable, "analysis/q_predictions.py", "--probe", str(FIX), "--fixture", *args], cwd=ROOT,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout


def rows(run_dir, arm, blocks):
    out = []
    for b in range(blocks):
        for r in json.loads((run_dir / "sq1" / f"{arm}__rep{b}.json").read_text())["rows"]:
            out.append((r["tag"], b, r))
    return out


def gain_and_vb(run_dir, a, b, blocks, extra=()):
    """Independently: the per-prompt mean over blocks of the log ratio, then the mean over prompts,
    leaving out the prompts any request of the arms named fails the 32-token or ending rule on."""
    bad = {t for arm in (a, b, *extra) for t, _, r in rows(run_dir, arm, blocks)
           if not ((r.get("predicted_n") or 0) >= 32 and r.get("finish_reason") in ("length", "stop"))}
    ra = {(t, x): r for t, x, r in rows(run_dir, a, blocks)}
    rb = {(t, x): r for t, x, r in rows(run_dir, b, blocks)}
    d = {k: math.log(ra[k]["predicted_n"] / ra[k]["predicted_ms"]) - math.log(rb[k]["predicted_n"] / rb[k]["predicted_ms"])
         for k in ra if k[0] not in bad}
    tags = sorted({t for t, _ in d})
    pp = [st.mean(d[(t, x)] for x in range(blocks)) for t in tags]
    pb = [st.mean(d[(t, x)] for t in tags) for x in range(blocks)]
    return math.exp(st.mean(pp)), st.variance(pb) / blocks


class TheProbe(unittest.TestCase):

    def test_read_only_by_its_sha256(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        shutil.copy(FIX / "summary.json", d / "summary.json")
        (d / "summary.sha256").write_text("0" * 64 + "  summary.json\n")
        # the sha256 refuses it before anything else, the fixture's own flag included
        with self.assertRaisesRegex(Q.Refused, "not summary.sha256's"):
            Q.read_probe(d, fixture_ok=True)
        (d / "summary.sha256").unlink()
        with self.assertRaises(Q.Refused):
            Q.read_probe(d)
        self.assertEqual(Q.read_probe(FIX, fixture_ok=True)[1], (FIX / "summary.sha256").read_text().split()[0])

    def test_a_fixture_is_never_read_as_a_probe(self):
        # the fixture: its `fixture` field, and its place under tests/, each refused
        with self.assertRaisesRegex(Q.Refused, "is a test fixture"):
            Q.read_probe(FIX)
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        summary = json.loads((FIX / "summary.json").read_text())
        del summary["fixture"]
        raw = json.dumps(summary).encode()
        (d / "summary.json").write_bytes(raw)
        (d / "summary.sha256").write_text(hashlib.sha256(raw).hexdigest() + "  summary.json\n")
        self.assertEqual(Q.read_probe(d)[0]["C"], summary["C"])
        under = ROOT / "tests" / "fixtures" / "q_probe_unflagged_t"
        under.mkdir()
        self.addCleanup(shutil.rmtree, under)
        for f in ("summary.json", "summary.sha256"):
            shutil.copy(d / f, under / f)
        with self.assertRaisesRegex(Q.Refused, "is under tests/"):
            Q.read_probe(under)
        p = subprocess.run([sys.executable, "analysis/q_predictions.py", "--probe", str(FIX), "--section"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn("is a test fixture", p.stderr)


class TheSessions(unittest.TestCase):

    def test_n_and_p_as_their_reports_give_them(self):
        n = re.search(r"\| Q2: spec-mtpe-n2-u4897f07-mtp1207 against baseline-u4897f07-mtp1207 \| 100 \| 6 \| (\d\.\d{4}) \|",
                      (ROOT / "analysis" / "n_report_n1_20261216_103002.md").read_text())[1]
        p = re.search(r"\| T2: spec-mtpe-n2-u4897f07-mtp1207 against baseline-u4897f07-mtp1207 \| 92 \| 8 \| (\d\.\d{4}) \|",
                      (ROOT / "analysis" / "p_report_p1_20261218_092059.md").read_text())[1]
        self.assertEqual(f"{SES['n_gain']:.4f}", n)
        self.assertEqual(f"{SES['p_gain']:.4f}", p)
        self.assertEqual(SES["p_prompts"], 92)

    def test_the_allowance_and_the_block_terms_independently(self):
        gn, vbn = gain_and_vb(Q.RUN_N, "spec-mtpe-n2-u4897f07-mtp1207", "baseline-u4897f07-mtp1207", 6,
                              ("spec-mtpe-n3-u4897f07-mtp1207",))
        gp, _ = gain_and_vb(Q.RUN_P, "spec-mtpe-n2-u4897f07-mtp1207", "baseline-u4897f07-mtp1207", 8,
                            ("baseline-u4897f07-mtp1207-think0", "spec-mtpe-n2-u4897f07-mtp1207-think0"))
        self.assertAlmostEqual(SES["s_unrounded"], abs(math.log(gn) - math.log(gp)), places=12)
        # used as printed: the value rounded half up to four decimals, the same the section gives
        self.assertEqual(SES["s"], round(abs(math.log(gn) - math.log(gp)) + 1e-12, 4))
        self.assertIn(f"session allowance s: {SES['s']:.4f}\n", run())
        self.assertAlmostEqual(SES["vb_mtp_base"], vbn, places=15)


class TheFigures(unittest.TestCase):

    def test_each_g_range(self):
        for lab, name in Q.G_PAIRS:
            v = SUMMARY["C"]["variance"][name]
            se_run = math.sqrt(v["within_seed_var"] / 100 + SES["vb_mtp_base"])
            w = 1.96 * math.sqrt(v["se_probe"] ** 2 + se_run ** 2) + SES["s"]
            c = V["G"][lab]
            self.assertAlmostEqual(c["lo"], math.exp(v["mean_log_ratio"] - w), places=12)
            self.assertAlmostEqual(c["hi"], math.exp(v["mean_log_ratio"] + w), places=12)
            s2u = max(v["ucl_chi2"], v["ucl_bootstrap"])
            self.assertAlmostEqual(c["se_run_ucl"], math.sqrt(s2u / 100 + SES["vb_mtp_base"]), places=12)

    def test_each_g_probability(self):
        z = N.inv_cdf(1 - 0.01 / 2)
        for lab, c in V["G"].items():
            want = min(1 - N.cdf((math.log(1.01) + z * c[w] - math.log(c[end])) / c[w])
                       for end in ("lo", "hi") for w in ("se_run", "se_run_ucl"))
            self.assertAlmostEqual(min(c["p_faster"].values()), want, places=9)
            self.assertEqual(c["predicted_faster"], want >= 0.8)

    @staticmethod
    def at_ends(v):
        """(an end of the range, a standard error) at both ends and both variances, computed here."""
        ses = [math.sqrt(x / 100 + SES["vb_mtp_mtp"]) for x in
               (v["within_seed_var"], max(v["ucl_chi2"], v["ucl_bootstrap"]))]
        w = 1.96 * math.sqrt(v["se_probe"] ** 2 + ses[0] ** 2) + SES["s"]
        return [(math.exp(v["mean_log_ratio"] + sign * w), se) for sign in (-1, 1) for se in ses]

    def test_family_r(self):
        za, zm = N.inv_cdf(1 - 0.025), N.inv_cdf(1 - 0.025 / 4)
        tot = 0.0
        for lab, name in Q.R_PAIRS:
            c, v = V["R"][lab], SUMMARY["C"]["variance"][name]
            pts = self.at_ends(v)
            pa = max(1 - N.cdf((math.log(1 / 0.98) + za * s - math.log(g)) / s) for g, s in pts)
            self.assertAlmostEqual(c["p_reject_alpha"], pa, places=9)
            pm = min(1 - N.cdf((math.log(1 / 0.98) + zm * s - math.log(g)) / s) for g, s in pts)
            self.assertAlmostEqual(c["p_reject_first"], pm, places=9)
            tot += pa
        self.assertAlmostEqual(V["R_any_reject_bound"], tot, places=12)
        stays = tot <= 0.2 and V["G"]["G2"]["predicted_faster"]
        self.assertEqual(V["setting_predicted"], "depth 2 greedy stays" if stays else None)
        # the fixture's R3 reaches the margin at its upper end: the setting is not predicted, though R3's centre
        # alone (the earlier rule) bounded every rejection below 0.2
        self.assertIsNone(V["setting_predicted"])
        self.assertGreater(V["R"]["R3"]["p_reject_alpha"], 0.2 / 4)

    def test_the_setting_needs_no_rejection_and_depth_2_eligible(self):
        import copy
        sm = copy.deepcopy(SUMMARY)
        var = sm["C"]["variance"]
        for name in ("n1/n2", "n3/n2", "n2p/n2", "n3p/n2"):
            var[name]["mean_log_ratio"] = -0.2
        v = Q.figures(sm, SES, TM)
        self.assertEqual(v["setting_predicted"], "depth 2 greedy stays")
        var["n2/base"]["mean_log_ratio"] = 0.0
        v = Q.figures(sm, SES, TM)
        self.assertFalse(v["G"]["G2"]["predicted_faster"])
        self.assertLessEqual(v["R_any_reject_bound"], 0.2)
        self.assertIsNone(v["setting_predicted"])

    def test_family_d(self):
        z = N.inv_cdf(1 - 0.025 / 2)
        for lab, name in Q.D_PAIRS:
            c, v = V["D"][lab], SUMMARY["C"]["variance"][name]
            pts = self.at_ends(v)
            self.assertAlmostEqual(c["p_faster"], min(1 - N.cdf((z * s - math.log(g)) / s) for g, s in pts), places=9)
            self.assertAlmostEqual(c["p_slower"], min(N.cdf((-z * s - math.log(g)) / s) for g, s in pts), places=9)

    def test_the_floors_and_kn2(self):
        for t in Q.MTP_TYPES:
            self.assertAlmostEqual(V["floors"][t], 0.5 * SUMMARY["C"]["types"][t]["acceptance"])
        aa = SUMMARY["C"]["kn_aa"]
        s2 = max(aa["within_seed_var"], aa["ucl_chi2"], aa["ucl_bootstrap"])
        self.assertAlmostEqual(V["KN2_half_width"], Q.A.t_quantile(0.995, 99) * math.sqrt(s2 / 100 + SES["vb_mtp_base"]))


class TheTime(unittest.TestCase):

    def test_the_formula_and_the_cascade(self):
        tp = V["time"]
        types = SUMMARY["C"]["types"]
        rho = {t: types[t]["rho"] for t in ("base", "n1", "n2", "n3", "n2p", "n3p")}
        rho.update(base_s43=rho["base"], n2t0=1.0)
        ref = {"base": "base", "base_s43": "base", "n1": "base", "n2": "n2", "n3": "n3", "n2p": "n2", "n3p": "n3",
               "n2t0": "n2"}
        mins = {a: TM["T"][ref[t]] - TM["D"][ref[t]] * (1 - rho[t]) for a, t in Q.ARMS}
        for a, m in mins.items():
            self.assertAlmostEqual(tp["arm_min"][a], m, places=9)
        gap = TM["gap_s"] / 60
        h88 = 8 * (sum(mins.values()) + 8 * gap) / 60
        six = [a for a, _ in Q.ARMS if a not in Q.FALLBACK_DROP]
        h66 = 6 * (sum(mins[a] for a in six) + 6 * gap) / 60
        self.assertAlmostEqual(tp["run_h"]["8x8"], h88, places=9)
        self.assertAlmostEqual(tp["run_h"]["6x6"], h66, places=9)
        self.assertEqual(tp["choice"], ("8 arms", 8) if h88 <= 10 else tp["choice"])

    def test_the_cascade_both_ways(self):
        slow = json.loads(json.dumps(SUMMARY))
        for t in slow["C"]["types"].values():
            t["rho"] = 1.6
        tp = Q.time_plan(slow, TM)
        self.assertGreater(tp["run_h"]["8x8"], 10)
        self.assertEqual(tp["choice"][1], 6)
        for t in slow["C"]["types"].values():
            t["rho"] = 2.4
        tp = Q.time_plan(slow, TM)
        self.assertIn(tp["choice"][0], ("6 arms", "revise"))
        self.assertEqual(Q.FALLBACK_DROP, ("spec-mtpe-n3-u4897f07-mtp1207-t1-prob", "spec-mtpe-n2-u4897f07-mtp1207"))


class TheCascadeBranches(unittest.TestCase):
    def test_each_branch_by_the_limit(self):
        d = Q.time_plan(SUMMARY, TM)["run_h"]
        self.assertTrue(d["6x6"] < d["8x6"] < d["8x8"])
        for limit, want in ((d["8x8"] + 0.01, ("8 arms", 8)), ((d["8x6"] + d["8x8"]) / 2, ("8 arms", 6)),
                            ((d["6x6"] + d["8x6"]) / 2, ("6 arms", 6)), (d["6x6"] - 0.01, ("revise", None))):
            with self.subTest(limit=limit), mock.patch.object(Q, "LIMIT_H", limit):
                self.assertEqual(Q.time_plan(SUMMARY, TM)["choice"], want)


class TheGap(unittest.TestCase):
    """The gap between arm-runs, recomputed here from the arm-run files under each definition."""

    def spans(self, run):
        out = []
        for f in sorted((run / "sq1").glob("*__rep*.json")):
            d = json.loads(f.read_text())
            if isinstance(d, dict) and d.get("rows"):
                off = d["servers"][0]["wall_offset"]
                out.append((min(r["t_start"] for r in d["rows"]) + off, max(r["t_end"] for r in d["rows"]) + off,
                            f.name.split("__rep")[0]))
        return sorted(out)

    def test_the_formula_uses_ps_pairs_into_a_one_in_flight_arm_run(self):
        rs = self.spans(Q.RUN_P)
        g = [b[0] - a[1] for a, b in zip(rs, rs[1:]) if "-c2" not in b[2] and "-c4" not in b[2]]
        self.assertEqual(len(g), 32)
        self.assertAlmostEqual(TM["gap_s"], st.mean(g), places=9)

    def test_ps_registered_17_7_is_ns_qwen4_pairs(self):
        rs = self.spans(Q.RUN_N)
        g = [b[0] - a[1] for a, b in zip(rs, rs[1:]) if a[2].endswith("-mtp1207") and b[2].endswith("-mtp1207")]
        self.assertEqual(f"{st.mean(g):.1f}", "17.7")
        self.assertIn("17.7 s passed between one arm-run's last answer and the next one's first request",
                      " ".join((ROOT / "PREREGISTRATION.md").read_text().split()))
        everyone = [b[0] - a[1] for a, b in zip(rs, rs[1:])]
        self.assertEqual(f"{st.mean(everyone):.1f}", "14.3")
        alt = TM["gap_alternatives"]
        self.assertEqual((f"{alt['n_qwen4_to_qwen4'][0]:.1f}", f"{alt['n_every_pair'][0]:.1f}"), ("17.7", "14.3"))

    def test_the_form_reproduces_ps_square(self):
        c = TM["p_check"]
        rs = self.spans(Q.RUN_P)
        actual = (rs[-1][1] - rs[0][0]) / 3600
        self.assertAlmostEqual(c["actual_h"], actual, places=9)
        self.assertLess(abs(c["formula_h"] - c["actual_h"]), 20 / 3600)
        self.assertEqual(f"{c['rest_per_block_min']:.1f}", "2.4")


def part_b(kp=(False, False), differ=(True, False, False), apart=((2, 2, 2), (1, 2, 0), (0, 1, 0)), kp_apart=1):
    """A made-up part B on two prompts, its summary's part and its requests: `differ` says whether each arm type's
    texts differ (n2p, n2, n2t0), `apart` on how many prompts its draft counts do in each comparison, `kp` whether
    the known positive's texts do, `kp_apart` on how many of its prompts the counts do."""
    tags, rows = ("a", "b"), []

    def req(server, role, tag, text, accepted):
        rows.append({"server": server, "role": role, "tag": tag, "draft_n": 100, "draft_n_accepted": accepted,
                     "text_sha256": text})
    for i, t in enumerate(tags):
        req(f"BK-cold-{t}", "measured", t, t, 50)
        req(f"BK-warm-{t}", "measured", t, t + ("!" if kp[i] else ""), 50 + (i < kp_apart))
    for arm, d, counts in zip(("n2p", "n2", "n2t0"), differ, apart):
        for i, t in enumerate(tags):
            for side in ("a", "b"):
                req(f"B2{side}-{arm}-{t}", "predecessor", "before", "p", 40)
                req(f"B2{side}-{arm}-{t}", "measured", t, "x", 50)
            for k, server in enumerate((f"B1-{arm}-{t}", f"B3-{arm}-{t}", f"B4-{arm}")):
                req(server, "measured", t, "y" if d else "x", 50 + (i < counts[k]))
    readings = {f"{arm}/{tag}": {c: not d for c in Q.B_READ}
                for arm, d in zip(("n2p", "n2", "n2t0"), differ) for tag in tags}
    return ({"kp_cold_warm": {"a": kp[0], "b": kp[1]}, "informative": any(kp), "readings": readings,
             "kn_same_predecessor": {f"B2a-{arm}-{tag}": True for arm in ("n2", "n2p", "n2t0") for tag in tags}},
            rows)


def one(rows, server, role="measured", tag=None):
    got = [r for r in rows if r["server"] == server and r["role"] == role and tag in (None, r["tag"])]
    assert len(got) == 1, (server, role, tag, len(got))
    return got[0]


class ThePredecessor(unittest.TestCase):

    def test_the_counts_are_the_prompts_that_differed(self):
        self.assertEqual(Q.predecessor_readings(*part_b()),
                         {"kp": 0, "kp_counts": 1, "prompts": 2, "kn": 6, "kn_counts": 6, "kn_of": 6,
                          "differ": {"n2p": [2, 2, 2], "n2": [0, 0, 0], "n2t0": [0, 0, 0]},
                          "drafts": {"n2p": [2, 2, 2], "n2": [1, 2, 0], "n2t0": [0, 1, 0]}})

    def test_a_drafted_count_or_an_accepted_one_alone_is_a_difference(self):
        b, rows = part_b()
        one(rows, "BK-warm-b")["draft_n"] = 101
        one(rows, "B2b-n2-a", tag="a")["draft_n_accepted"] = 49
        one(rows, "B2b-n2p-a", "predecessor")["draft_n"] = 99
        got = Q.predecessor_readings(b, rows)
        self.assertEqual((got["kp_counts"], got["kn"], got["kn_counts"]), (2, 6, 4))

    def test_a_known_positive_that_failed_is_said_to_leave_the_readings_uninformative(self):
        got = Q.predecessor_paragraph(Q.predecessor_readings(*part_b()))
        self.assertIn("differed on none of 2 prompts, so by the probe's rule, written before it ran, its readings of a "
                      "predecessor's effect are reported as uninformative. Its draft counts (`draft_n` and "
                      "`draft_n_accepted`) differed on 1 of 2. The same predecessor twice gave the same text in 6 of 6 "
                      "pairs and the same draft counts in 6.", got)
        self.assertIn("The number of prompts that differed, in that order, was: with probabilistic drafts at depth 2, in text 2, 2 and "
                      "2 and in counts 2, 2 and 2; with greedy drafts at depth 2 and temperature 1.0, in text 0, 0 and "
                      "0 and in counts 1, 2 and 0; at depth 2 and temperature 0, in text 0, 0 and 0 and in counts 0, 1 "
                      "and 0. All of this is stated beside that rule, not under it.", got)
        self.assertIn("temperature 1.0, top_k 20, top_p 0.95, seed 42, n_probs 1), with min_p, which it does not name, "
                      "at llama.cpp's 0.05, was read on the text:", got)
        self.assertTrue(got.endswith(" A request sent again after a crash follows another order; it enters G, R and D, "
                                     "not KN1."), got[-200:])

    def test_a_known_positive_that_held(self):
        got = Q.predecessor_paragraph(Q.predecessor_readings(*part_b(kp=(True, False))))
        self.assertIn("differed on 1 of 2 prompts, so the probe can see a predecessor's effect.", got)
        self.assertNotIn("uninformative", got)
        self.assertNotIn("beside that rule", got)

    def test_readings_the_probe_could_not_make_are_refused(self):
        def changed(edit):
            b, rows = part_b()
            edit(b, rows)
            return b, rows

        def drop(rows, server):
            rows.remove(one(rows, server))
        for edit, why in (
                (lambda b, r: b["readings"]["n2p/a"].update(cold_equals_warm=None), "lacks a reading of n2p"),
                (lambda b, r: b.update(readings={k: v for k, v in b["readings"].items() if not k.startswith("n2t0/")}),
                 "lacks a reading of n2t0"),
                (lambda b, r: b["readings"].pop("n2/b"), "reads other prompts"),
                (lambda b, r: b.update(informative=True), "says otherwise"),
                (lambda b, r: b.update(kp_cold_warm={"a": None, "b": False}), "lacks its known positive"),
                (lambda b, r: one(r, "BK-warm-a").update(text_sha256="z"), "the known positive on a"),
                (lambda b, r: one(r, "B2b-n2-a", tag="a").update(text_sha256="z"), "the same predecessor twice"),
                (lambda b, r: one(r, "B3-n2p-a").update(text_sha256="x"),
                 "different_predecessor_equals_same of n2p on a"),
                (lambda b, r: drop(r, "B1-n2-a"), "lack one measured request on B1-n2-a for a"),
                (lambda b, r: one(r, "B1-n2-a").update(draft_n=None), "lack one measured request on B1-n2-a")):
            with self.subTest(why=why):
                with self.assertRaisesRegex(Q.Refused, why):
                    Q.predecessor_readings(*changed(edit))

    def test_the_probes_prompts_and_part_cs_seeds(self):
        prompts = [f"p{i}" for i in range(5)]

        def rows(extra=(), drop=None):
            out = [{"server": f"C-{t}-s{s}", "role": "measured", "tag": tag}
                   for t, seeds in Q.C_SEEDS.items() for s in seeds for tag in prompts[:3]]
            out += [{"server": "F-x", "role": "measured", "tag": "__f1a__"}]
            return [r for r in out if r["server"] != drop] + list(extra)
        self.assertEqual(Q.probe_coverage(rows(), prompts), 3)
        for got, why in ((rows([{"server": "E-a", "role": "measured", "tag": "q"}]), "outside the run's 5"),
                         (rows(drop="C-n2-s44"), "not the servers and seeds"),
                         (rows([{"server": "C-n3-s43", "role": "measured", "tag": "p0"}]), "not the servers and seeds"),
                         (rows([{"server": "C-n3-s42", "role": "measured", "tag": "p4"}]), "not the servers and seeds")):
            with self.subTest(why=why):
                with self.assertRaisesRegex(Q.Refused, why):
                    Q.probe_coverage(got, prompts)

    def test_the_section_holds_part_b_and_the_activity_when_there_are_any(self):
        args = (SES, "0" * 64, "results/probe/x")
        plain = Q.section(V, *args)
        self.assertNotIn("A request's predecessor", plain)
        self.assertNotIn("What the probe already measured", plain)
        self.assertNotIn("requests.jsonl", plain)
        self.assertNotIn("Activity on the host", plain)
        v = {**V, "B": Q.predecessor_readings(*part_b()), "requests_sha": "1" * 64, "probe_prompts": 3}
        got = Q.section(v, *args, "Twelve calls.\n")
        self.assertIn(f" and its `requests.jsonl` (sha256 `{'1' * 64}`) and Phase N's", got)
        self.assertIn("Its part C sent 3 of them", got)
        self.assertIn("\n\n" + Q.predecessor_paragraph(v["B"]) + "\n\n**Activity on the host during the probe** "
                      "(its `HOST_ACTIVITY.txt`). Twelve calls.\n\n**Decision.**", got)

    def test_a_probe_without_part_b_is_refused_unless_a_fixture(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        summary = {k: v for k, v in SUMMARY.items() if k not in ("fixture", "B")}
        raw = json.dumps(summary).encode()
        (d / "summary.json").write_bytes(raw)
        (d / "summary.sha256").write_text(hashlib.sha256(raw).hexdigest() + "  summary.json\n")
        p = subprocess.run([sys.executable, "analysis/q_predictions.py", "--probe", str(d), "--section"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn("no part B", p.stderr)

    def test_the_probes_activity_note_is_read_from_its_directory(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        shutil.copy(FIX / "requests.jsonl", d)
        raw = json.dumps({k: v for k, v in SUMMARY.items() if k != "fixture"}).encode()
        (d / "summary.json").write_bytes(raw)
        (d / "summary.sha256").write_text(hashlib.sha256(raw).hexdigest() + "  summary.json\n")
        (d / "HOST_ACTIVITY.txt").write_text("Twelve calls.\n", encoding="utf-8")
        p = subprocess.run([sys.executable, "analysis/q_predictions.py", "--probe", str(d), "--section"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("(its `HOST_ACTIVITY.txt`). Twelve calls.", p.stdout)
        self.assertIn("**A request's predecessor (#34210).**", p.stdout)
        self.assertIn("in counts 3, 4 and 0", p.stdout)
        (d / "requests.jsonl").unlink()
        p = subprocess.run([sys.executable, "analysis/q_predictions.py", "--probe", str(d), "--section"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn("holds no requests.jsonl", p.stderr)


class TheOutput(unittest.TestCase):

    def test_the_census(self):
        out, sec = run(), run("--section")
        printed = set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", out))
        found = re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", sec)
        self.assertTrue(found)
        missing = sorted({x for x in found if x not in printed})
        self.assertEqual(missing, [], "decimals in the section that the output does not print")

    def test_the_section_names_the_probe(self):
        sec = run("--section")
        self.assertTrue(sec.startswith(Q.HEADING + "\n"))
        self.assertIn((FIX / "summary.sha256").read_text().split()[0], sec)

    def test_the_holm_line(self):
        self.assertIn("Holm: alpha 0.025, m 4 (3 under the fallback), margin 1.020408", run())

    def test_the_schedule_is_a_balanced_williams_square(self):
        arms = [a for a, _ in Q.ARMS]
        rws = Q.schedule(arms)
        for a in arms:
            self.assertEqual(sorted(r.index(a) for r in rws), list(range(8)))
        adj = [(r[i], r[i + 1]) for r in rws for i in range(7)]
        for a in arms:
            for b in arms:
                if a != b:
                    self.assertEqual(adj.count((a, b)), 1)
        self.assertEqual(Q.SEED, 20261230)


class TheProbesKnownNegatives(unittest.TestCase):
    """What the section says the probe already saw of each known negative, and its refusal where one did not hold."""

    def rows(self):
        return [json.loads(x) for x in (FIX / "requests.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_the_section_states_what_parts_c_d_and_e_saw(self):
        sec = " ".join(run("--section").split())
        aa = SUMMARY["C"]["kn_aa"]
        self.assertIn("It also saw each known negative hold on part of the run: part D gave the same texts on two fresh "
                      "servers for each of 7 arm types on 2 prompts; part C's seed 43 against seed 42 without "
                      f"speculation, KN2's contrast, was {aa['ratio']:.4f} ({aa['lo']:.4f} to {aa['hi']:.4f}, 99 %) on "
                      "20 prompts; and in part E, at temperature 0, each of its 10 texts equalled Phase N's.", sec)
        self.assertIn(f"probe KN2 contrast: {aa['ratio']:.4f} ({aa['lo']:.4f} to {aa['hi']:.4f}) on 20 prompts", run())

    def test_a_probe_without_parts_d_and_e_says_nothing_of_them(self):
        for part in ("D", "E"):
            with self.subTest(part=part):
                self.assertIsNone(Q.probe_known_negatives({k: v for k, v in SUMMARY.items() if k != part},
                                                          self.rows()))

    def test_a_known_negative_the_probe_did_not_see_hold_refuses(self):
        def changed(f):
            s = json.loads(json.dumps(SUMMARY))
            f(s)
            return s
        cases = {"D differs": lambda s: s["D"]["kn_reproducible"].update(n2=False),
                 "D empty": lambda s: s["D"].update(kn_reproducible={}),
                 "C fails": lambda s: s["C"]["kn_aa"].update(holds=False),
                 "E differs": lambda s: s["E"].update(differ_from_n=["x"]),
                 "E not judged": lambda s: s["E"].update(not_judged=["x"]),
                 "E empty": lambda s: s["E"].update(equal_to_n=[])}
        for name, f in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(Q.Refused):
                    Q.probe_known_negatives(changed(f), self.rows())
        with self.assertRaises(Q.Refused):
            Q.probe_known_negatives(SUMMARY, [r for r in self.rows() if r.get("part") != "D"])


class TheRegisteredSection(unittest.TestCase):

    def test_it_is_the_scripts_output_on_the_committed_probe(self):
        text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        start = text.index("\n" + Q.HEADING + "\n") + 1
        # the dated note a second pilot or a rerun needs follows the printed section under a `###` heading, as
        # earlier phases append theirs
        sec = text[start:].split("\n## ")[0].split("\n### ")[0].rstrip("\n")
        (probe,) = re.findall(r"in `(results/probe/qprobe_[0-9_]+)`", sec)
        p = subprocess.run([sys.executable, "analysis/q_predictions.py", "--probe", probe, "--section"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(sec, p.stdout.rstrip("\n"))


class TheDesigns(unittest.TestCase):
    """Each design the cascade can choose: the figures and the section follow it (8x8, 8x6, 6x6)."""

    def at(self, choice):
        real = Q.time_plan

        def tp(summary, tm):
            return dict(real(summary, tm), choice=choice)
        with mock.patch.object(Q, "time_plan", tp):
            v = Q.figures(SUMMARY, SES, TM)
            return v, Q.section(v, SES, "0" * 64, "p")

    def test_each_design(self):
        cases = {("8 arms", 8): ("8x8", "One 8 x 8 Williams square", 8, 4, 0.975),
                 ("8 arms", 6): ("8x6", "The first six rows of one 8 x 8 Williams square", 8, 4, 0.975),
                 ("6 arms", 6): ("6x6", "One 6 x 6 Williams square over the fallback's six arms", 6, 3, 0.95)}
        for choice, (design, square, n, m, dl) in cases.items():
            with self.subTest(design=design):
                v, sec = self.at(choice)
                self.assertEqual((v["design"], v["R_m"], v["D_level"]), (design, m, dl))
                fb = design == "6x6"
                self.assertEqual(sorted(v["G"]), ["G1", "G2", "G3", "G4"] + ([] if fb else ["G5"]))
                self.assertEqual(sorted(v["R"]), ["R1", "R2", "R3"] + ([] if fb else ["R4"]))
                self.assertEqual(sorted(v["D"]), ["D1"] + ([] if fb else ["D2"]))
                self.assertIn(f"**Schedule.** {square}", sec)
                self.assertIn(f"The design is {choice[0]} in {choice[1]} blocks", sec)
                arms = re.findall(r"^\d+\. `([^`]+)`$", sec, re.M)
                self.assertEqual(arms, [a for a, _ in Q.ARMS][:n])
                self.assertEqual("- G5 (" in sec, not fb)
                self.assertEqual("- D2 (" in sec, not fb)
                self.assertEqual("KN3" in sec, not fb)
                self.assertIn(f"with m {m} fixed", sec)
                self.assertIn(f"D at {dl}:", sec)
                self.assertIn("- KN1 and KN2 hold." if fb else "- KN1, KN2 and KN3 hold.", sec)
                q = re.search(r"\*\*Questions\.\*\*[^\n]*", sec).group(0)
                self.assertIn(f"each of arms 3 to {6 if fb else 7} is tested against arm 1 alone", sec)
                self.assertIn("arms 1 and 2 have no such test" if fb else "arms 1, 2 and 8 have no such test", sec)
                self.assertEqual("KN3: per prompt" in sec, not fb)
                self.assertEqual("arm 8 at least Phase N's pilot floor at depth 2, 0.256." in sec, not fb)
                self.assertEqual("arm 8's decode rate over Phase N's depth-2 arm's" in sec, not fb)
                self.assertIn("(arms 3, 5, 6)." if fb else "(arms 3, 5, 6, 7).", sec)
                if fb:
                    self.assertIn("at depth 2 with probabilistic drafts against no speculation", q)
                    self.assertIn("(D) probabilistic against greedy drafts at depth 2.", q)
                    self.assertNotIn("3 with probabilistic", q)
                else:
                    self.assertIn("at depths 2 and 3 with probabilistic drafts against no speculation", q)
                    self.assertIn("(D) probabilistic against greedy drafts at depths 2 and 3.", q)


if __name__ == "__main__":
    unittest.main()