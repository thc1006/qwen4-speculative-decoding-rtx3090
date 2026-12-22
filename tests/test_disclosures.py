"""The README parts analysis/disclosures.py prints: the estimator and the intervals, the text and the
reasoning, and what the results do not cover.

Each committed part is the script's output byte for byte and stands once, where it belongs. The figures
the script computes from the runs are recomputed here by a second route where one exists: the per-prompt
figures are the committed reports', the pooled figures and the text counts are summed here from the rows,
and the crash counts are the runs' files. The script stops, printing nothing, when the figures do not fit
a sentence's words; each such check has a test here.
"""
from __future__ import annotations

import json
from datetime import datetime
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import disclosures as DS  # noqa: E402

ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
NEW = "-pr33778-mtp1207"


def readme() -> str:
    return (ROOT / "README.md").read_bytes().decode("utf-8")


def prereg() -> str:
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


def section(text: str, heading: str) -> str:
    i = text.index("\n" + heading + "\n")
    j = text.find("\n## ", i + 1)
    return text[i:j if j > 0 else len(text)]


def json_rows(run: str, arm: str) -> list[dict]:
    """The rows of an arm's complete arm-runs, read here apart from the script (Phases H, M and I had no
    crash, so every arm-run is its first)."""
    out = []
    for f in sorted((ROOT / "results" / run / "sq1").glob(f"{arm}__rep*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        assert d["arm"] == arm and not d.get("crashed"), f
        for r in d["rows"]:
            out.append((int(re.search(r"__rep(\d+)\.json$", f.name).group(1)), r))
    return out


class TheTexts(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            cls.t, cls.stopped = DS.texts(), None
        except SystemExit as e:
            cls.t, cls.stopped = {}, str(e)

    def setUp(self):
        self.assertIsNone(self.stopped, self.stopped)

    def test_the_script_runs_and_prints_each_text(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "disclosures.py")], cwd=ROOT,
                           capture_output=True, timeout=600, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-400:])
        self.assertEqual(p.stdout.decode("utf-8"), "".join(f"<!-- {k} -->\n{v}\n\n" for k, v in self.t.items()))

    def test_each_part_stands_once_where_it_belongs(self):
        text = readme()
        for name, block in self.t.items():
            with self.subTest(part=name):
                where = text if name.startswith("README.md, ") else prereg()
                self.assertEqual(where.count(block), 1)
        found = text[text.index("\n## What it found\n"):text.index("\n## Phases\n")]
        self.assertTrue(found.startswith("\n## What it found\n\n" + self.t["README.md, the estimator in what it found"]
                                         + "\n\n- **"))
        h = text[text.index("\n### H: "):text.index("\n### M: ")]
        self.assertIn("most on code and maths.\n\n" + self.t["README.md, Phase A's and H's levels"] + "\n\nLater phases",
                      h)
        self.assertIn("\n" + self.t["README.md, the text and the reasoning"] + "\n- **At long context, an f16", found)
        nc = section(text, "## What these results do not cover")
        tail = "\n".join(self.t[f"README.md, not covered: {k}"] for k in
                         ("length", "the prompt cache", "shared prompts", "retried runs", "upstream", "other settings",
                                                         "figures", "virtual machine"))
        self.assertTrue(nc.endswith("\n" + tail + "\n"), nc[-300:])
        how = section(text, "## How the measurements are made")
        self.assertEqual(how, "\n## How the measurements are made\n\n" + "\n\n".join(
            self.t[f"README.md, {k}"] for k in ("how: the registrations", "the order", "how: the manifests", "the server",
                                                 "estimator and intervals")) + "\n")
        rec = section(text, "## How to recompute")
        self.assertEqual(rec, "\n" + self.t["README.md, how to recompute"] + "\n")
        self.assertTrue(text[text.index(rec) + len(rec):].startswith("\n## Host, build and weights\n"))
        host = section(text, "## Host, build and weights")
        self.assertIn("\n" + self.t["README.md, the environment rows"] + "\n\nUD-IQ4_XS is two files.", host)
        top = text[:text.index("\n**The card is overclocked.**")]
        self.assertTrue(top.endswith("\n\n" + self.t["README.md, the registrations"] + "\n"))
        other = section(text, "## Other measurements")
        self.assertIn("so not comparable with the numbers here.\n" + self.t["README.md, other: MTP elsewhere"]
                      + "\n- [qwen3.6-speculative", other)

    def test_each_erratum_stands_after_the_results_of_the_phase_it_corrects(self):
        # at the end of that phase's section, as the file's earlier errata stand after what they correct, so
        # that Phase N's section stays last, after Phase K's
        text = prereg()
        for ph, nxt in (("H", "I"), ("I", "M"), ("J", "K")):
            with self.subTest(phase=ph):
                block = self.t[f"PREREGISTRATION.md, erratum to Phase {ph}"]
                self.assertEqual(text.count("\n\n" + block + "\n\n## Phase " + nxt + ": "), 1)
                sec = text[text.index(f"\n## Phase {ph}: "):text.index(f"\n## Phase {nxt}: ")]
                self.assertLess(sec.index(f"\n### Phase {ph} results, "), sec.index(block))
        self.assertEqual(re.findall(r"^## (?!Phase )(.*)$", text, re.M), ["Host and build (host A)"])

    def test_the_errata_figures_are_their_second_routes(self):
        iw, iw4 = DS.i_within(3), DS.i_within(4)
        self.assertEqual([f"{iw[k][0]:.4f}" for k in ("w1", "w2", "change")], ["1.0385", "1.0400", "1.0014"])
        self.assertEqual([f"{iw4[k][0]:.4f}" for k in ("w1", "w2", "change")], ["1.0485", "1.0791", "1.0292"])
        # the README's Phase I section gives these between requests as 1.0400 and 1.0791 too: the same figure
        # by another selection
        self.assertEqual([f"{x:.4f}" for x, _ in DS.i_tps_same().values()], ["0.9909", "0.9932", "0.9800", "0.9793"])
        # the README's Phase I section gives window 2 between requests as 1.0400 too: the same figure by
        # another selection, so it is the prompts that change, not the position
        jt = DS.j_tokens_a_step()
        j = (ROOT / "README.md").read_text(encoding="utf-8")
        for (arm, lv), (pooled, _) in jt.items():
            self.assertIn(f"{pooled:.3f}", j)
        direct, own = DS.m_old1_new2()
        self.assertEqual((f"{direct:.4f}", f"{own:.4f}"), ("0.9079", "0.9081"))
        # the unredacted build record is the commit the erratum names, with the sha256 the copy cites
        rec = (ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt").read_text(encoding="utf-8")
        cited = re.search(r"the unredacted file's sha256 is ([0-9a-f]{64})", rec).group(1)
        self.assertIn("`b436b8d`", self.t["PREREGISTRATION.md, erratum to Phase H"])
        got = subprocess.run(["git", "-C", str(ROOT), "show", "b436b8d:docs/builds/a274a3948-pr33778.PROVENANCE.txt"],
                             capture_output=True)
        if got.returncode != 0:
            sys.stderr.write("\nSKIPPED LOUDLY: b436b8d is not in this clone's history\n")
            return
        import hashlib
        self.assertEqual(hashlib.sha256(got.stdout).hexdigest(), cited)

    def test_phase_as_rule_is_the_reports(self):
        rep = (ROOT / "analysis" / "a_report_a_20261205_144004.md").read_text(encoding="utf-8")
        est, reg, unc, _ = DS.a_rule()
        self.assertIn(f"- spec-mtpe-n1 against the highest mean (spec-mtpe-n2): {est:.4f}, one-sided upper bound "
                      f"{reg:.4f}\n", rep)
        self.assertLess(unc, 0.98)
        sec = readme()[readme().index("\n### A: "):readme().index("\n### B: ")]
        self.assertIn("\n\n" + self.t["README.md, Phase A's rule"] + "\n\nA2 repeated the phase", sec)

    def test_the_per_prompt_figures_are_the_reports(self):
        m = (ROOT / "analysis" / "m_report_m1_20261210_164550.md").read_text(encoding="utf-8")
        i = (ROOT / "analysis" / "i_report_i1_20261212_075103.md").read_text(encoding="utf-8")
        est = DS.estimators()
        for n, (g, _) in est["M"].items():
            self.assertIn(f"| spec-mtpe-n{n}{NEW} against baseline{NEW} | 100 | 10 | {g:.4f} |", m)
        got = [f"{est['I'][n][0]:.4f}" for n in (1, 2, 3, 4)]
        self.assertEqual(got, ["1.2868", "1.4392", "1.4550", "1.4393"])
        for x in got:
            self.assertIn(x, i)

    def test_the_pooled_figures_are_the_rows_sums(self):
        # tokens over decode time, summed here over every (prompt, block) pair both counted in
        for run, ph, n in (("m1_20261210_164550", "M", 2), ("m1_20261210_164550", "M", 5),
                           ("i1_20261212_075103", "I", 4)):
            a = {(b, r["tag"]): r for b, r in json_rows(run, f"spec-mtpe-n{n}{NEW}")}
            z = {(b, r["tag"]): r for b, r in json_rows(run, f"baseline{NEW}")}
            ok = [k for k in a if k in z and all(DS.counts(x[k]) for x in (a, z))]
            want = (sum(a[k]["predicted_n"] for k in ok) / sum(a[k]["predicted_ms"] for k in ok)) / \
                (sum(z[k]["predicted_n"] for k in ok) / sum(z[k]["predicted_ms"] for k in ok))
            self.assertAlmostEqual(DS.estimators()[ph][n][1], want, places=12)

    def test_the_text_counts_are_the_rows(self):
        run = "m1_20261210_164550"
        for arm, base in ((f"spec-mtpe-n2{NEW}", f"baseline{NEW}"), (f"spec-mtpe-n4{NEW}", f"spec-mtpe-n5{NEW}")):
            a = {(b, r["tag"]): r for b, r in json_rows(run, arm)}
            z = {(b, r["tag"]): r for b, r in json_rows(run, base)}
            same = sum((a[k]["reasoning_content"], a[k]["content"]) == (z[k]["reasoning_content"], z[k]["content"])
                       for k in a)
            self.assertEqual(DS.same_text("M", arm, base), (same, len(a)))
        # reasoning and answer are compared apart: an answer moved into the reasoning is a different text
        self.assertNotEqual(DS.text({"reasoning_content": "ab", "content": ""}),
                            DS.text({"reasoning_content": "a", "content": "b"}))

    def test_the_crash_counts_are_the_files(self):
        cr = DS.crashes()
        a = ROOT / "results" / "a_20261205_144004"
        retried = sorted(p.name for p in a.iterdir() if p.is_dir() and p.name.startswith("retry"))
        self.assertGreaterEqual(len(retried), cr["A"]["retried"])
        self.assertEqual((cr["A"]["cells"], cr["F"]["cells"]), (36, 100))
        self.assertEqual(sum(c["spec"] for c in cr.values()) + sum(c["base"] for c in cr.values()),
                         sum(len(c["tried"]) for ph in DS.OFFSETS for c in DS.cells(ph).values()))

    def test_every_server_ran_without_the_prompt_cache(self):
        srv = DS.server()
        self.assertEqual(set(srv), set(DS.PHASES))
        self.assertEqual({v[1] for ph in ("G", "J") for v in srv[ph]}, {"f16"})
        self.assertEqual({v[0] for ph in ("G", "J") for v in srv[ph]}, {"114688"})

    def test_the_order_record_is_the_history(self):
        # needs a full clone: the record is what `analysis/disclosures.py --record` reads from the history
        shallow = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--is-shallow-repository"],
                                 capture_output=True, text=True)
        if shallow.returncode != 0 or shallow.stdout.strip() != "false":
            sys.stderr.write("\nSKIPPED LOUDLY: docs/registration_order.json is not checked against the history: "
                             "this is not a full clone\n")
            self.skipTest("not a full clone: the registration record is not checked against the history")
        rec = DS.order_record()
        self.assertEqual(DS.registration_order()["rows"], rec["rows"])
        self.assertEqual(DS.manifests_against_history(), rec["manifests"])
        self.assertEqual(rec["repository_created"], "2026-12-04T16:52:35Z")

    def test_the_record_covers_every_phase_it_names(self):
        rec = DS.order_record()
        self.assertEqual([(r["phase"], r["run"]) for r in rec["rows"]], list(DS.RUN_OF.items()))
        self.assertEqual([m["run"] for m in rec["manifests"]], [run for _, run, _ in DS.MANIFESTS])
        self.assertEqual(DS.MANIFESTS[-3:], [("K", "k1_20261214_155230", "b01"), ("N", "n1_20261216_103002", "sq1"),
                                             ("P", "p1_20261218_092059", "sq1")])
        # Phases N's and P's registrations were merged on GitHub before their runs, and each run's commit is its
        # manifest's
        for i, (ph, run) in enumerate((("N", "n1_20261216_103002"), ("P", "p1_20261218_092059")), start=-2):
            with self.subTest(phase=ph):
                r = rec["rows"][i]
                self.assertEqual(r["phase"], ph)
                self.assertLess(r["merged"][1], r["start"])
                env = (ROOT / "results" / run / "env.txt").read_text(encoding="utf-8")
                self.assertEqual(rec["manifests"][i]["commit"], re.search(r"^git: ([0-9a-f]{9})", env, re.M).group(1))

    def test_every_phase_with_a_run_directory_is_in_the_order_and_its_manifest_read(self):
        # a run directory under results/ is a phase's: its letter, or L and its number; every such phase has its
        # first run in RUN_OF, and every run of RUN_OF with a manifest (sq1, or Phase K's first block) in MANIFESTS
        phases = set()
        for d in (ROOT / "results").iterdir():
            m = re.fullmatch(r"([a-z])(\d*)_\d{8}_\d{6}", d.name)
            if d.is_dir() and m:
                phases.add(m.group(1).upper() + (m.group(2) if m.group(1) == "l" else ""))
        self.assertGreaterEqual(phases, {"A", "N", "P"})
        self.assertEqual(sorted(phases - set(DS.RUN_OF)), [])
        read = {run for _, run, _ in DS.MANIFESTS}
        for ph, run in DS.RUN_OF.items():
            if any((ROOT / "results" / run / sub / "manifest.json").exists() for sub in ("sq1", "b01")):
                with self.subTest(phase=ph):
                    self.assertIn(run, read)

    def test_phase_ns_last_change_is_in_its_runs_history(self):
        # a change committed on another branch before the run started is not what the run read
        shallow = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--is-shallow-repository"],
                                 capture_output=True, text=True)
        if shallow.returncode != 0 or shallow.stdout.strip() != "false":
            sys.stderr.write("\nSKIPPED LOUDLY: Phase N's last change is not checked against the history: this is "
                             "not a full clone\n")
            self.skipTest("not a full clone")
        n = next(r for r in DS.order_record()["rows"] if r["phase"] == "N")
        run = "e53d2cd9d0cca7e75800f979e77283d179330208"

        def ancestor(c: str) -> bool:
            return subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", c, run]).returncode == 0
        self.assertTrue(ancestor(n["last_change"][0]))
        # the change the start date alone picks, on the disclosures branch, is not in the run's history
        self.assertFalse(ancestor("c0a7a4675"))
        self.assertLess(n["last_change"][1], "2026-12-15T18:26:42+08:00")
        real = DS._stamp
        with mock.patch.object(DS, "_stamp", lambda r: real(r) if r != "n1_20261216_103002"
                               else datetime(2026, 12, 15, 12, 0, tzinfo=DS.HOST_TZ)):
            with self.assertRaises(SystemExit) as e:
                DS.registration_order()
        self.assertIn("Phase N's last change in its run's commit is not before the run", str(e.exception))

    def test_the_first_merge_may_be_the_change_itself(self):
        # a history in which the last change is GitHub's own merge, and a later merge holds it too
        hist = {("rev-list", "--ancestry-path", "--merges", "c1..HEAD"): "m2\n",
                ("show", "-s", "--format=%cn|%cI", "c1"): "GitHub|2026-12-06T17:27:53+08:00\n",
                ("show", "-s", "--format=%cn|%cI", "m2"): "GitHub|2026-12-07T05:04:02+08:00\n"}
        with mock.patch.object(DS, "_git", lambda *a: hist[a]):
            self.assertEqual(DS.first_merge("c1")[0], "c1")
        hist[("show", "-s", "--format=%cn|%cI", "c1")] = "thc1006|2026-12-06T17:27:53+08:00\n"
        with mock.patch.object(DS, "_git", lambda *a: hist[a]):
            self.assertEqual(DS.first_merge("c1")[0], "m2")

    def test_the_keys_name_the_block(self):
        # (arm, block, prompt): without the block, the blocks of one arm would collapse into one row
        rows = DS.rows("M")
        self.assertEqual(len(DS.index(rows)), len(rows))
        with self.assertRaises(SystemExit):
            DS.index(rows[:2] + rows[:1])


class TheTreeAsCommitted(unittest.TestCase):
    """What the disclosures read is the committed tree, and what a build leaves is not committed."""

    def test_the_ancestry_reads_the_runs_git_tracks(self):
        if not (ROOT / ".git").exists():
            sys.stderr.write("\nSKIPPED LOUDLY: not a clone, so git cannot say which runs are committed\n")
            self.skipTest("not a clone")
        tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--", ":(glob)results/*/env.txt"],
                                 capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(DS.committed_envs(), sorted(ROOT / p for p in tracked))
        self.assertIn(ROOT / "results" / "n1_20261216_103002" / "env.txt", DS.committed_envs())
        # a pilot's env.txt is a level down, and the ancestry pairs are the runs' only
        self.assertFalse(any(p.parent.parent.name == "pilot" for p in DS.committed_envs()))

    def test_a_run_directory_not_committed_does_not_count(self):
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            g = ["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
            subprocess.run([*g, "init", "-q"], check=True)
            for run in ("a1_x", "b1_y", "pilot/c_z"):
                (repo / "results" / run).mkdir(parents=True)
                (repo / "results" / run / "env.txt").write_text("x\n", encoding="utf-8")
            subprocess.run([*g, "add", "results/a1_x/env.txt", "results/pilot/c_z/env.txt"], check=True)
            subprocess.run([*g, "commit", "-qm", "one run"], check=True)
            with mock.patch.object(DS, "ROOT", repo):
                got = DS.committed_envs()
        # b1_y is in the working tree and not committed; the pilot's is a level down
        self.assertEqual(got, [repo / "results" / "a1_x" / "env.txt"])

    def test_the_ancestry_is_of_the_committed_runs_alone(self):
        from unittest import mock
        with mock.patch.object(DS, "committed_envs", lambda: []), \
                mock.patch.object(DS, "_git", lambda *a: "false\n"):
            self.assertEqual(DS.pilot_ancestry(), {})

    def test_the_ancestry_record_holds_phase_ns_run(self):
        rec = json.loads((ROOT / "docs" / "pilot_ancestry.json").read_text(encoding="utf-8"))
        env = (ROOT / "results" / "n1_20261216_103002" / "env.txt").read_text(encoding="utf-8")
        (pilot, head), = DS.PAIR.findall(env)
        self.assertIn(f"{pilot} {head}", rec)
        self.assertEqual(rec[f"{pilot} {head}"], [])
        # the committed runs: in a copy of the tree that is not a clone, every run directory there is one
        envs = DS.committed_envs() if (ROOT / ".git").exists() else sorted((ROOT / "results").glob("*/env.txt"))
        self.assertEqual(len(rec), len([e for e in envs if DS.PAIR.search(e.read_text(encoding="utf-8"))]))

    def test_the_pr33778_builds_default_directory_is_ignored(self):
        src = (ROOT / "bench" / "build_pr33778.sh").read_text(encoding="utf-8")
        dest = re.search(r"^DEST=\$\{1:-([^}]+)\}$", src, re.M).group(1)
        # read here, not with git check-ignore: the tests run in copies of the tree that are not clones
        lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertFalse(dest.startswith("/"))
        self.assertIn(dest.split("/")[0] + "/", lines)
        # and the scripts' directory is not
        self.assertNotIn("bench/", lines)

class TheTextsRefuse(unittest.TestCase):
    """analysis/disclosures.py stops when the figures do not fit its words."""

    def refused(self, name: str, value, why: str) -> None:
        with mock.patch.object(DS, name, lambda *a, **k: value):
            with self.assertRaises(SystemExit) as e:
                DS.texts()
        self.assertIn(why, str(e.exception))

    def test_a_pooled_figure_above_the_per_prompt_one(self):
        e = dict(DS.estimators())
        e["M"] = {**e["M"], 3: (1.4523, 1.46)}
        self.refused("estimators", e, "pooled figure at depth 3 is not below")

    def test_another_depth_highest_pooled(self):
        e = dict(DS.estimators())
        e["I"] = {**e["I"], 3: (1.4550, 1.37)}
        self.refused("estimators", e, "pooled figures do not put depth 2 highest")

    def test_depth_4_not_shown_below_depth_2(self):
        e = dict(DS.estimators())
        e["M4/2"] = (1.0042, 0.9755, 0.9534, 1.0010)
        self.refused("estimators", e, "pooled depth 4 against depth 2")

    def test_the_heads_giving_different_texts(self):
        d = dict(DS.depth_text())
        d[("spec-mtpe-n2-pr33778", f"spec-mtpe-n2{NEW}")] = 99
        self.refused("depth_text", d, "the two heads' texts differ")

    def test_depths_4_and_5_differing(self):
        d = dict(DS.depth_text())
        d[(f"spec-mtpe-n4{NEW}", f"spec-mtpe-n5{NEW}")] = 98
        self.refused("depth_text", d, "depths 4 and 5")

    def test_a_rate_by_position_not_falling_with_depth(self):
        p = dict(DS.positions())
        p[f"spec-mtpe-n3{NEW}"] = (0.95, 330)
        self.refused("positions", p, "rate by position")

    def test_the_capped_prompts_gaining_more(self):
        c = dict(DS.capped_split())
        c[2] = (1.6, 1.5279, 53)
        self.refused("capped_split", c, "capped prompts")

    def test_mtp_not_slower_end_to_end(self):
        e = dict(DS.end_to_end())
        lv = min(e)
        e[lv] = (22.0, 21.68, 582.0, 1.09)
        self.refused("end_to_end", e, "not slower end to end")

    def test_another_fastest_depth_by_kind(self):
        b = dict(DS.best_depth_by_kind())
        b["code"] = 4
        self.refused("best_depth_by_kind", b, "fastest depth by kind")

    def test_a_setting_at_stock_clocks_not_repeating_its_text(self):
        self.refused("repeat_text", {"offsets": [67, 14800], "stock": [1, 26352]}, "did not repeat its own text")

    def test_a_server_with_the_prompt_cache(self):
        c = {k: dict(v) for k, v in DS.cells("G").items()}
        k0 = next(iter(c))
        c[k0]["res"] = {**c[k0]["res"], "argv": [a for a in c[k0]["res"]["argv"] if a != "--no-cache-prompt"]}
        real = DS.cells.__wrapped__
        with mock.patch.object(DS, "cells", lambda ph: c if ph == "G" else real(ph)):
            DS.server.cache_clear()
            try:
                with self.assertRaises(SystemExit) as e:
                    DS.server()
            finally:
                DS.server.cache_clear()
        self.assertIn("prompt cache on", str(e.exception))

    def test_another_servers_settings(self):
        srv = dict(DS.server())
        srv["H"] = [("32768", "q8_0", "q8_0", "8", "0-7", "none", "1")]
        self.refused("server", srv, "the servers' settings are not the ones the text lists")

    def test_a_late_phase_merged_after_its_run(self):
        rec = json.loads(json.dumps(DS.order_record()))
        d = next(r for r in rec["rows"] if r["phase"] == "D")
        d["merged"][1] = "2026-12-07T05:04:02+08:00"
        self.refused("order_record", rec, "the phases merged on GitHub after their runs are not L1 to B")

    def test_an_early_phase_merged_before_its_run(self):
        rec = json.loads(json.dumps(DS.order_record()))
        rec["rows"][4]["merged"][1] = "2026-12-05T19:00:00+08:00"
        self.refused("order_record", rec, "the phases merged on GitHub after their runs are not L1 to B")

    def test_phase_as_depth_1_not_near_at_the_registered_level(self):
        self.refused("a_rule", (0.9646, 0.9790, 0.9786, 0.9814), "Phase A's depth 1 is not near depth 2")

    def test_a_within_prompt_change_shown(self):
        iw = dict(DS.i_within())
        iw["change"] = (1.04, 1.01, 1.07)
        self.refused("i_within", iw, "Phase I's within-prompt change is shown")

    def test_the_two_readings_of_tokens_a_step_agreeing(self):
        self.refused("j_tokens_a_step", {("a", 65536): (1.824, 1.824)}, "two readings of tokens a step agree")

    def test_a_reasoning_effort_other_than_high(self):
        eff = dict(DS.efforts())
        eff["G"] = {"high", "low"}
        self.refused("efforts", eff, "reasoning effort is not high")

    def test_phase_as_bound_below_098_at_phase_hs_level(self):
        self.refused("a_rule", (0.9646, 0.9830, 0.9786, 0.9790), "Phase A's bound at Phase H's level")

    def test_a_share_rounds_halves_up(self):
        self.assertEqual((DS.pct(0.425), DS.pct(0.415), DS.pct(0.6449)), ("43", "42", "64"))

    def test_a_wrapped_line_that_reads_as_a_list(self):
        with self.assertRaises(SystemExit):
            DS.para("x " * 39 + "2. y")
        self.assertEqual(DS.para("x " * 38 + "92 % y").split("\n")[1], "92 % y")


if __name__ == "__main__":
    unittest.main()
