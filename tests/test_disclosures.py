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
import os
from datetime import datetime
import re
import subprocess
import sys
import tempfile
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
        # the limits with requests in flight stand after the prompts and before the sessions; the upstream table
        # is a section of its own after the limits
        self.assertIn("; greedy decoding.\n" + self.t["README.md, not covered: requests in flight"]
                      + "\n- Each phase's comparisons ran in one session.", text)
        self.assertIn("\n" + self.t["README.md, not covered: virtual machine"] + "\n\n"
                      + self.t["README.md, upstream status"] + "\n\n## How the measurements are made\n", text)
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
        app = self.t["PREREGISTRATION.md, the cross-phase appendix"]
        self.assertEqual(re.findall(r"^## (?!Phase )(.*)$", text, re.M),
                         ["Host and build (host A)", app.split("\n")[0][3:]])
        # the appendix is the file's last part, after Phase P's results, and edits nothing above it
        self.assertTrue(text.endswith("\n\n" + app + "\n"))
        self.assertLess(text.index("\n### Phase P results, "), text.index(app))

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


def joined(text: str) -> str:
    return " ".join(text.split())


class TheCrossPhaseFacts(unittest.TestCase):
    """What the README and the appendix say of Phases N and P, of the builds and of upstream llama.cpp, each
    read here by a second route from the runs, the build records and the upstream record."""

    def test_the_upstream_record_holds_the_items_and_builds_the_text_names(self):
        rec = DS.upstream()
        self.assertEqual(list(rec["items"]), [str(n) for n, _ in DS.UPSTREAM_ITEMS])
        self.assertEqual(rec["read_at"][:10], "2026-12-22")
        pr = (ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt").read_text(encoding="utf-8")
        up = (ROOT / "docs" / "builds" / "4897f0762-upstream.PROVENANCE.txt").read_text(encoding="utf-8")
        self.assertIn(f"picked commit:      {rec['builds']['picked']}", pr)
        self.assertIn(f"commit:  {rec['builds']['4897f0762']}", up)
        for n, d in rec["items"].items():
            with self.subTest(item=n):
                merged = bool(d.get("merged_at"))
                self.assertEqual("in" in d, merged)
                if merged:
                    self.assertEqual(d["in"]["pr33778"], d["in"]["a274a3948"] or d["merge_commit"] == rec["builds"]["picked"])
        # the provenance record names #33702's and #33778's merge commits as ancestors of 4897f0762
        for n in ("33702", "33778"):
            self.assertIn(f"{rec['items'][n]['merge_commit'][:9]}  ancestor", up)
            self.assertTrue(rec["items"][n]["in"]["4897f0762"])

    def test_the_table_is_the_record(self):
        # the committed README's table, read against the record cell by cell
        rec, table = DS.upstream(), section(readme(), "## Upstream llama.cpp")
        rows_ = [x for x in table.split("\n") if x.startswith("| issue [#") or x.startswith("| pull request [#")]
        self.assertEqual(len(rows_), len(DS.UPSTREAM_ITEMS))
        for (n, _), row in zip(DS.UPSTREAM_ITEMS, rows_):
            d = rec["items"][str(n)]
            cells = [c.strip() for c in row.strip("|").split("|")]
            with self.subTest(item=n):
                self.assertIn(f"#{n}]", cells[0])
                self.assertEqual(cells[2], DS.state(d))
                if d["kind"] == "issue":
                    self.assertEqual(cells[3:], ["–"] * 3)
                else:
                    # a pull request not merged is in no build; the #33778 build holds what a274a3948 holds and
                    # #33778's merge commit, cherry-picked
                    inn = d.get("in") or {b: False for b in DS.BUILDS}
                    self.assertEqual(cells[3], "yes" if inn["a274a3948"] else "no")
                    self.assertEqual(cells[4], "yes" if inn["a274a3948"] else
                                     "cherry-picked" if inn["pr33778"] else "no")
                    self.assertEqual(cells[5], "yes" if inn["4897f0762"] else "no")
        self.assertEqual([c.strip() for c in [x for x in rows_ if "#33778]" in x][0].strip("|").split("|")][3:],
                         ["no", "cherry-picked", "yes"])
        self.assertEqual(DS.state(rec["items"]["33695"]), "merged 2026-12-16")
        self.assertEqual(DS.state(rec["items"]["30368"]), "closed 2026-12-20, not planned")

    def test_the_ancestry_is_a_clones(self):
        # LLAMA_CPP_CLONE names a clone holding the three builds' commits (Phase N's build directory holds them)
        clone = Path(os.environ.get("LLAMA_CPP_CLONE", ROOT / "llama.cpp"))
        env = dict(ENV, GIT_NO_LAZY_FETCH="1")
        rec = DS.upstream()
        if subprocess.run(["git", "-C", str(clone), "cat-file", "-e", rec["builds"]["4897f0762"] + "^{commit}"],
                          capture_output=True, env=env).returncode != 0:
            sys.stderr.write("\nSKIPPED LOUDLY: no llama.cpp clone holding 4897f0762 at ./llama.cpp: the upstream "
                             "record's ancestry is not checked here\n")
            self.skipTest("no llama.cpp clone holding the builds")
        for n, d in rec["items"].items():
            for b in ("a274a3948", "4897f0762"):
                if "in" in d and d["how"][b] == "git merge-base --is-ancestor":
                    r = subprocess.run(["git", "-C", str(clone), "merge-base", "--is-ancestor", d["merge_commit"],
                                        rec["builds"][b]], capture_output=True, env=env)
                    self.assertEqual(r.returncode == 0, d["in"][b], (n, b))

    def test_the_later_runs_counted_here_again(self):
        got = {}
        for ph, run in DS.LATER.items():
            recs = [json.loads(f.read_text(encoding="utf-8")) for f in (ROOT / "results" / run / "sq1").glob("*__rep*.json")]
            got[ph] = (sum(len(r["rows"]) for r in recs), sum(bool(r.get("crashed")) for r in recs),
                       {r["offsets_zeroed"] for r in recs},
                       sum(len(r["rows"]) for r in recs if r["concurrency"] > 1 and r["arm"].startswith("spec-")))
        self.assertEqual(got, {"N": (3600, 0, {"2130,9751"}, 0), "P": (6400, 0, {"2130,9751"}, 1600)})
        lv = DS.later()
        self.assertEqual({ph: (lv[ph]["requests"], lv[ph]["crashed"], lv[ph]["flight_mtp"]) for ph in lv},
                         {ph: (g[0], g[1], g[3]) for ph, g in got.items()})

    def test_the_reasoning_effort_lines_of_n_and_p(self):
        n = {"qwen36": set(), "mtp1207": set()}
        for f in (ROOT / "results" / DS.LATER["N"] / "sq1" / "server_logs").glob("*.log"):
            k = "qwen36" if "qwen36" in f.name else "mtp1207"
            n[k].add(f.read_text(encoding="utf-8", errors="replace").count("Reasoning effort is set to high."))
        self.assertEqual(n, {"qwen36": {0}, "mtp1207": {1}})
        p = {f.read_text(encoding="utf-8", errors="replace").count("Reasoning effort is set to high.")
             for f in (ROOT / "results" / DS.LATER["P"] / "sq1" / "server_logs").glob("*.log")}
        self.assertEqual(p, {1})

    def test_the_hand_written_sentences_are_the_records(self):
        text, rec = joined(readme()), DS.upstream()
        # Phases N and P's build, in Phase H's finding and in the sections of Phases H, M and I
        self.assertEqual(text.count(DS.later_build_sentence()), 4)
        # Phase B, before #33682, which 4897f0762 holds; the quote is the pull request's own words
        i682 = rec["items"]["33682"]
        self.assertEqual((i682["in"]["a274a3948"], i682["in"]["4897f0762"]), (False, True))
        self.assertIn("This ran on a274a3948, before pull request #33682 gave q8_0 the decode kernel f16 already "
                      "used; 4897f0762, the build of Phases N and P, contains it", text)
        quote = re.findall(r'its description puts q8_0 at "([^"]+)"', text)
        self.assertEqual(quote, i682["quotes"])
        # the host table's llama.cpp row names Phase N's commit and the CUDA its record gives
        import n_predictions as NP
        row = [x for x in readme().splitlines() if x.startswith("| llama.cpp |")][0]
        self.assertIn(f"commit/{NP.BUILD_COMMIT})", row)
        up = (ROOT / "docs" / "builds" / "4897f0762-upstream.PROVENANCE.txt").read_text(encoding="utf-8")
        # CUDA and the architecture are read from the committed record, not from the script that wrote it
        self.assertEqual(re.findall(r"^nvcc: +Build cuda_(\d+\.\d+)\.", up, re.M), ["13.3"])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86 ", up)
        self.assertIn("in Phases N and P upstream [`4897f0762`]", row)
        self.assertIn("with CUDA 13.3 for sm_86 as the record's nvcc and configuration lines give them |", row)

    def test_the_offsets_the_runs_up_to_f_record(self):
        got = {}
        for run in ("a_20261205_144004", "a2_20261206_172812", "d1_20261206_191559", "d2_20261206_230950",
                    "d3_20261207_020901", "e1_20261207_065552", "f1_20261207_163236"):
            f = ROOT / "results" / run / "gpu_state.txt"
            got[run] = re.findall(r"^(graphics_clock_offset|memory_transfer_rate_offset)=(\d+)$",
                                  f.read_text(encoding="utf-8"), re.M) if f.exists() else None
        self.assertIsNone(got.pop("a_20261205_144004"))
        self.assertEqual({tuple(v) for v in got.values()},
                         {(("graphics_clock_offset", "100"), ("memory_transfer_rate_offset", "800"))})
        self.assertEqual(DS.offsets_recorded(), ["A2", "D", "E", "F"])
        self.assertIn("A2's, D's, E's and F's `gpu_state.txt` record offsets of +100 and +800 (Phase A kept none)",
                      joined(prereg()))

    def test_the_appendixs_commits_are_gits(self):
        # the committer dates the host-activity items give, read from the history in a full clone
        sh = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--is-shallow-repository"], capture_output=True,
                            text=True)
        if sh.returncode != 0 or sh.stdout.strip() != "false":
            sys.stderr.write("\nSKIPPED LOUDLY: the appendix's commit times are not read: this is not a full clone\n")
            self.skipTest("not a full clone")
        def git(*a):
            return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout

        def files(c):
            return git("show", "--format=", "--name-only", c).split()
        for c, t in (DS.L1_COMMITS + DS.K1_COMMITS + DS.N1_COMMITS + DS.K_REPORT_COMMITS + (DS.K_REPORT_MERGE,)):
            with self.subTest(commit=c):
                self.assertEqual(git("show", "-s", "--format=%cI", c).strip(), t)
        self.assertEqual([c for c, _ in DS.K1_COMMITS if "analysis/k_report.py" in files(c)],
                         [c for c, _ in DS.K1_COMMITS[:2]])
        self.assertTrue(any("analysis/n_report.py" in files(c) for c, _ in DS.N1_COMMITS))
        for c, _ in DS.K_REPORT_COMMITS:
            self.assertIn("analysis/k_report.py", files(c))
        self.assertIn("Merge pull request #56 ", git("show", "-s", "--format=%s", DS.K_REPORT_MERGE[0]))
        # the history holds three commits of L1's time and no other
        self.assertEqual(sorted(x.split()[0][:7] for x in git("log", "--format=%H %cI", "HEAD").splitlines()
                                if "2026-12-05T00:40:28+08:00" < x.split()[1] < "2026-12-05T01:17:27+08:00"),
                         sorted(c for c, _ in DS.L1_COMMITS))

    def test_the_host_activity_items_stand_in_the_appendix(self):
        app = joined(prereg())
        for words in ("1bdd125 at 00:52:11, 84a4f05 at 00:54:47 and 1ea23a1 at 01:01:43 are the commits of that time "
                      "the history still holds",
                      "the session that started the runs made 45 tool calls during them, 4 of them with "
                      "`MEASUREMENT_OVERRIDE=1`",
                      "ran 5 subagents, which made 200 tool calls from 00:50:57 to 01:12:27", "`btop` (pid 3994131)",
                      "J1 10 calls, from 06:18:55 to 06:24:13 on 12-13; K1 8, from 15:52:03 to 16:09:59 on 12-14, and its "
                      "subagents 187; N1 11, from 10:30:15 to 11:00:49 on 12-16, and its subagents 154.",
                      "so before any server or request of the run", "with `tail` at 19:25:18",
                      "during B (19:40:49 on 12-05), D1 (19:26:31 on 12-06), D2 (00:42:07 and 00:42:19 on 12-07) and P "
                      "(15:06:41 and 16:02:00 on 12-18), each within a minute of a prompt the operator entered.",
                      "one from 00:29:52 to 00:55:04, a loop that tried an SSH connection to another machine between "
                      "sleeps of 5 to 30 s, and one from 00:36:47 to 00:42:01, a 300 s sleep and then pings.",
                      "N1's session compacting its conversation at 10:52:31 and P's writing a summary at 09:23:37, both "
                      "during the preflight.",
                      "had logins open during the measured parts of L1 and L2 (one login, open from 00:07:05 to 02:34:11 "
                      "on 12-05), B (1), D1 (4), D2 (5), D3 (1), F (9), H (3), M (2), I (2), K (3), N (2) and P (3)",
                      "F's ten are the 9 here and one of its preflight. Logins were also open during the preflights of "
                      "F, J1, K1 and N1 and closed before the measured part.",
                      "D2 (dpkg-db-backup 00:00:11, apt-daily 00:18:51, fstrim 00:54:56); E (man-db 10:18:41)",
                      "No cron command and no service of the user's manager ran in any measured part.",
                      "The diagnostic replays under `results/diag` are not among these runs",
                      "of the background tasks whose end they record, none ran in the measured part of any run but "
                      "L1's; the two shell loops of Phase D's erratum, which ran during phases up to D3, are not among "
                      "them.",
                      "read both back as zero before its arms (`gpu_state_zeroed.txt`) and again at its end "
                      "(`gpu_state_after.txt`)",
                      "e597d2c at 01:04:06, f534865 at 02:44:40 and d11ceeb at 03:42:05",
                      "no session or subagent output showed k1's data between the run's end and the report's merge at "
                      "08:19:42 on 12-15; what was read outside those sessions is not recorded",
                      "during any other of the 19 runs `docs/session_activity.json` lists",
                      "kept on the host and not in this repository"):
            with self.subTest(words=words):
                self.assertIn(words, app)

    def test_the_estimator_excepts_phase_ks_energy_ratios(self):
        # K's energy figures compare whole arm-runs' windows (analysis/k_report.py), not prompts
        self.assertIn("weighing the same, but Phase K's energy ratios, each the ratio of two arm-runs' energy per token in "
                      "a pass, averaged over passes;", joined(DS.texts()["README.md, the estimator in what it found"]))

    def test_the_scripts_outside_the_standard_library(self):
        self.assertEqual(DS.outside_stdlib(), DS.OUTSIDE_STDLIB)
        req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        for f in DS.OUTSIDE_STDLIB:
            with self.subTest(script=f):
                self.assertIn(f, req)

    def t(self):
        return DS.texts()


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

class TheSessionRecordRefuses(unittest.TestCase):
    """The appendix's counts are read from docs/session_activity.json: a record that does not fit the runs' files or the
    words stops the script."""

    def doctored(self, run: str, change, why: str) -> None:
        got = json.loads((ROOT / "docs" / "session_activity.json").read_text(encoding="utf-8"))["runs"]
        ph = [r for r in got if r.startswith(run + "_")]
        self.assertEqual(len(ph), 1)
        change(got[ph[0]])
        with mock.patch.object(DS, "sessions", lambda: got):
            with self.assertRaises(SystemExit) as e:
                DS.host_activity()
        self.assertIn(why, str(e.exception))

    def test_a_record_of_other_times_than_the_runs(self):
        real = DS.SA.window
        with mock.patch.object(DS.SA, "window", lambda run, *a: (*real(run)[:2], real(run)[0])):
            with self.assertRaises(SystemExit) as e:
                DS.sessions()
        self.assertIn("the session record", str(e.exception))

    def test_a_record_of_other_runs(self):
        with mock.patch.object(DS.SA, "RUNS", DS.SA.RUNS + ("z1_20261224_000000",)):
            with self.assertRaises(SystemExit) as e:
                DS.sessions()
        self.assertIn("the session record's runs", str(e.exception))

    def test_an_l1_without_an_override(self):
        def none(v):
            v["session_calls"]["measurement"]["override"] = 0
        self.doctored("l1", none, "L1's calls")

    def test_a_second_call_in_m(self):
        def two(v):
            v["session_calls"]["measurement"]["n"] = 2
        self.doctored("m1", two, "M's call")

    def test_a_runs_messages_on_two_days(self):
        def days(v):
            v["session_texts"] = ["12-05 19:40:49", "12-06 00:10:00"]
        self.doctored("b", days, "a run's messages on two days")

    def test_another_count_of_n1s_commits(self):
        with mock.patch.object(DS, "N1_COMMITS", DS.N1_COMMITS[1:]):
            with self.assertRaises(SystemExit) as e:
                DS.host_activity()
        self.assertIn("N1's commits", str(e.exception))

    def test_a_call_after_a_preflights_samplers_started(self):
        def late(v):
            v["session_calls"]["preflight"]["last"] = "12-13 06:24:52"
        self.doctored("j1", late, "a call of j1 after its samplers started")

    def test_a_call_in_a_measurement_the_words_put_in_the_preflight(self):
        def during(v):
            v["session_calls"]["measurement"] = v["session_calls"]["preflight"]
        self.doctored("k1", during, "k1's calls are not all before its measurement")

    def test_a_call_in_a_run_the_words_do_not_name(self):
        def called(v):
            v["session_calls"] = {"measurement": {"n": 1}}
        self.doctored("h1", called, "the runs with tool calls are not the ones")

    def test_a_message_in_a_run_the_words_do_not_name(self):
        def posted(v):
            v["session_texts"] = ["12-09 03:00:00"]
        self.doctored("h1", posted, "the runs with messages alone")

    def test_a_message_no_prompt_came_before(self):
        def unasked(v):
            v["unprompted_texts"] = v["session_texts"][:1]
        self.doctored("b", unasked, "a message with no prompt before it")

    def test_l1_without_its_background_shells(self):
        self.doctored("l1", lambda v: v.pop("background"), "the background tasks")

    def test_a_background_task_in_another_run(self):
        def held(v):
            v["background"] = [{"kind": "shell", "started": "12-09 03:00:00", "ended": "12-09 03:30:00"}]
        self.doctored("h1", held, "the background tasks")

    def test_a_compaction_the_words_do_not_name(self):
        def compacted(v):
            v["own_requests"] = [{"what": "compaction", "at": "12-09 03:00:00", "part": "measurement"}]
        self.doctored("h1", compacted, "the summaries and compactions")

    def test_n1_without_its_compaction(self):
        self.doctored("n1", lambda v: v.pop("own_requests"), "the summaries and compactions")

    def refused_journal(self, change, why: str) -> None:
        got = json.loads((ROOT / "docs" / "host_journal.json").read_text(encoding="utf-8"))
        change(got)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "docs").mkdir()
            (Path(d) / "docs" / "host_journal.json").write_text(json.dumps(got), encoding="utf-8")
            with mock.patch.object(DS, "ROOT", Path(d)):
                with self.assertRaises(SystemExit) as e:
                    DS.journal()
        self.assertIn(why, str(e.exception))

    def test_a_login_by_password(self):
        self.refused_journal(lambda j: j.update(login_methods=["password"]), "not one account's by key")

    def test_logins_of_two_accounts(self):
        self.refused_journal(lambda j: j.update(login_accounts=2), "not one account's by key")

    def test_a_journal_of_other_runs(self):
        self.refused_journal(lambda j: j["runs"].pop("p1_20261218_092059"), "the journal record's runs")

    def test_a_login_outside_its_runs_measured_part(self):
        def early(j):
            j["runs"]["p1_20261218_092059"]["logins"] = [["12-01 00:00:00", "12-01 00:00:05"]]
        self.refused_journal(early, "the journal record")

    def test_a_system_job_outside_its_runs_measured_part(self):
        def late(j):
            j["runs"]["p1_20261218_092059"]["system"] = [["man-db", "12-30 00:00:00"]]
        self.refused_journal(late, "the journal record")

    def test_a_cron_command_or_a_user_service_in_a_run(self):
        for key in ("cron", "user_services"):
            with self.subTest(key=key):
                self.refused_journal(lambda j: j["runs"]["p1_20261218_092059"].update({key: 1}),
                                     "cron or a user service ran")

    def test_f_with_other_than_its_sections_ten_logins(self):
        got = DS.journal()
        other = {**got, "f1_20261207_163236": {**got["f1_20261207_163236"], "preflight_logins": []}}
        with mock.patch.object(DS, "journal", lambda: other):
            with self.assertRaises(SystemExit) as e:
                DS.host_activity()
        self.assertIn("F's section's ten logins", str(e.exception))

    def test_l1_and_l2_with_different_logins(self):
        got = DS.journal()
        other = {**got, "l2_20261205_012903": {**got["l2_20261205_012903"], "logins": []}}
        with mock.patch.object(DS, "journal", lambda: other):
            with self.assertRaises(SystemExit) as e:
                DS.host_activity()
        self.assertIn("L1 and L2's one login", str(e.exception))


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

    def test_33702_not_in_phase_ns_build(self):
        rec = json.loads(json.dumps(DS.upstream()))
        rec["items"]["33702"]["in"]["4897f0762"] = False
        self.refused("upstream", rec, "#33702's builds")

    def test_33695_in_a_build_here(self):
        rec = json.loads(json.dumps(DS.upstream()))
        rec["items"]["33695"]["in"]["4897f0762"] = True
        self.refused("upstream", rec, "#33695 is not merged after every build here")

    def test_a_crash_in_phase_p(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["P"]["crashed"] = 1
        self.refused("later", lv, "a crash in Phase N or P")

    def test_phase_p_with_other_requests_in_flight(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["P"]["flight_mtp"] = 800
        self.refused("later", lv, "Phase P's slots or its MTP requests in flight")

    def test_a_qwen36_log_naming_an_effort(self):
        le = dict(DS.later_efforts())
        le[("N", "qwen36")] = le[("N", "qwen36")][:-1] + [frozenset({"high"})]
        self.refused("later_efforts", le, "do not name high for Qwen4 and nothing for Qwen3.6")

    def test_another_server_in_phase_p(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["P"]["servers"] = {"qwen4": [("16384", "q8_0", "q8_0", "8", "0-7", "none", "1"),
                                        ("65536", "q8_0", "q8_0", "8", "0-7", "none", "4")]}
        self.refused("later", lv, "Phase P's slots or its MTP requests in flight")

    def test_another_server_in_phase_n(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["N"]["servers"] = {"qwen4": [("16384", "q8_0", "q8_0", "8", "0-7", "none", "1")],
                              "qwen36": [("8192", "q8_0", "q8_0", "8", "0-7", "none", "1")]}
        self.refused("later", lv, "the servers' settings of Phases N and P are not the ones the text lists")

    def test_a_d3_crash_without_an_xid_109(self):
        d = {k: list(v) for k, v in DS.d3_crashes().items()}
        d["spec-mtpe-n2-c8"][0] = False
        self.refused("d3_crashes", d, "a crash of Phase D3 without an Xid 109")

    def test_another_script_outside_the_standard_library(self):
        o = {**DS.outside_stdlib(), "analysis/x.py": {"scipy"}}
        self.refused("outside_stdlib", o, "the scripts outside the standard library")

    def test_phase_n_on_another_build(self):
        sb = dict(DS.server_builds())
        sb["N"] = {"pr33778"}
        self.refused("server_builds", sb, "the builds by phase are not as the table says")

    def test_a_run_not_reading_its_offsets_back_at_zero(self):
        self.refused("offsets_read_zeroed", ["G", "H", "M", "I", "J", "K", "N"], "the offsets read back at zero")

    def test_the_offsets_read_back_at_zero_are_the_runs_files(self):
        # read again here: both files of each run from Phase G on hold both offsets at 0, and no earlier run's do
        for ph in [*DS.PHASES, *DS.LATER]:
            run = ROOT / "results" / (DS.PHASES[ph]["run"] if ph in DS.PHASES else Path(DS.LATER[ph]).name)
            texts = [(run / f).read_text(encoding="utf-8") if (run / f).is_file() else ""
                     for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt")]
            zero = all("\ngraphics_clock_offset=0\n" in "\n" + t and "\nmemory_transfer_rate_offset=0\n" in "\n" + t
                       for t in texts)
            with self.subTest(phase=ph):
                self.assertEqual(zero, ph in ("G", "H", "M", "I", "J", "K", "N", "P"))
                self.assertEqual(zero, ph in DS.offsets_read_zeroed())

    def test_another_set_of_runs_recording_the_offsets(self):
        self.refused("offsets_recorded", ["D", "E", "F"], "the gpu_state.txt files that record the offsets")

    def test_a_share_rounds_halves_up(self):
        self.assertEqual((DS.pct(0.425), DS.pct(0.415), DS.pct(0.6449)), ("43", "42", "64"))

    def test_a_wrapped_line_that_reads_as_a_list(self):
        with self.assertRaises(SystemExit):
            DS.para("x " * 39 + "2. y")
        self.assertEqual(DS.para("x " * 38 + "92 % y").split("\n")[1], "92 % y")


if __name__ == "__main__":
    unittest.main()
