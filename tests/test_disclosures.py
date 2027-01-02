"""The parts of the documents analysis/disclosures.py prints: the estimator and the intervals, the text and the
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
from tests import documents as DOC  # noqa: E402

ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
NEW = "-pr33778-mtp1207"


def readme() -> str:
    """The front page and every document, one after another."""
    return DOC.everywhere()


def page(name: str) -> str:
    return "\n" + DOC.read(name)


def prereg() -> str:
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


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
                dest = name.split(", ", 1)[0]
                if dest == "PREREGISTRATION.md":
                    self.assertEqual(prereg().count(block), 1)
                else:
                    self.assertEqual(text.count(block), 1)
                    self.assertEqual(DOC.framed(dest).count(block), 1)
        found = page("docs/findings.md")
        found = found[found.index("\n## What it found\n"):]
        self.assertTrue(found.startswith("\n## What it found\n\n"
                                         + self.t["docs/findings.md, the estimator in what it found"] + "\n\n- **"))
        self.assertIn("most on code and maths.\n\n" + self.t["docs/phases/h.md, Phase A's and H's levels"]
                      + "\n\nLater phases", page("docs/phases/h.md"))
        self.assertIn("\n" + self.t["docs/findings.md, the text and the reasoning"] + "\n- **At long context, an f16",
                      found)
        # the limits with requests in flight stand after the prompts and before the sessions; the upstream table
        # is a page of its own
        limits = DOC.read("docs/limitations.md")
        self.assertIn("greedy decoding, Phase Q's apart.\n"
                      + self.t["docs/limitations.md, not covered: requests in flight"]
                      + "\n- Each phase's comparisons ran in one session.", limits)
        self.assertEqual(DOC.read("docs/upstream.md"), self.t["docs/upstream.md, upstream status"] + "\n")
        tail = "\n".join(self.t[f"docs/limitations.md, not covered: {k}"] for k in
                         ("length", "the prompt cache", "shared prompts", "retried runs", "upstream", "other settings",
                          "figures", "virtual machine"))
        self.assertTrue(limits.endswith("\n" + tail + "\n"), limits[-300:])
        self.assertEqual(DOC.read("docs/methods.md"), "# How the measurements are made\n\n" + "\n\n".join(
            self.t[f"docs/methods.md, {k}"] for k in ("how: the registrations", "the order", "how: the manifests",
                                                      "the server", "estimator and intervals")) + "\n")
        self.assertEqual(DOC.read("docs/reproduce.md"), self.t["docs/reproduce.md, how to recompute"] + "\n")
        self.assertIn("\n" + self.t["docs/host.md, the environment rows"] + "\n\nUD-IQ4_XS is two files.",
                      DOC.read("docs/host.md"))
        top = page("docs/findings.md")
        top = top[:top.index("\n**Phases L1 to F ran with the card overclocked.**")]
        self.assertTrue(top.endswith("\n\n" + self.t["docs/findings.md, the registrations"] + "\n"))
        self.assertIn("so not comparable with the numbers here.\n" + self.t["docs/related.md, other: MTP elsewhere"]
                      + "\n- [qwen3.6-speculative", DOC.read("docs/related.md"))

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
        # the appendix follows Phase P's results, edits nothing above it, and only the sections of Phases Q, R,
        # S, T, V and W follow it
        self.assertEqual(text.count("\n\n" + app + "\n\n## Phase Q: "), 1)
        self.assertEqual(re.findall(r"^## .*$", text[text.index(app) + len(app):], re.M),
                         ["## Phase Q: MTP at the file's default sampling, on Phase N's build",
                          "## Phase R: the settings for thinking off and for requests in flight, at stock clocks on Phase N's build",
                          "## Phase S: the README's draft depth on prompts no run has used, at stock clocks on Phase N's build",
                          "## Phase T: Phase S's single-request conditions on a second host",
                          "## Phase V: draft depth with two and four requests in flight, thinking on and off, on prompts no run has used",
                          "## Phase W: draft depth across the card's clocks (registered before the run)"])
        self.assertLess(text.index("\n### Phase P results, "), text.index(app))

    def test_the_errata_figures_are_their_second_routes(self):
        iw, iw4 = DS.i_within(3), DS.i_within(4)
        self.assertEqual([f"{iw[k][0]:.4f}" for k in ("w1", "w2", "change")], ["1.0385", "1.0400", "1.0014"])
        self.assertEqual([f"{iw4[k][0]:.4f}" for k in ("w1", "w2", "change")], ["1.0485", "1.0791", "1.0292"])
        # Phase I's page gives these between requests as 1.0400 and 1.0791 too: the same figure
        # by another selection
        self.assertEqual([f"{x:.4f}" for x, _ in DS.i_tps_same().values()], ["0.9909", "0.9932", "0.9800", "0.9793"])
        # Phase I's page gives window 2 between requests as 1.0400 too: the same figure by
        # another selection, so it is the prompts that change, not the position
        jt = DS.j_tokens_a_step()
        j = readme()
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
        self.assertIn("\n\n" + self.t["docs/phases/a.md, Phase A's rule"] + "\n\nA2 repeated the phase",
                      page("docs/phases/a.md"))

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
        self.assertEqual(DS.MANIFESTS[-9:], [("K", "k1_20261214_155230", "b01"), ("N", "n1_20261216_103002", "sq1"),
                                             ("P", "p1_20261218_092059", "sq1"), ("Q", "q1_20261224_162816", "sq1"),
                                             ("R", "r1_20261227_091754", "sq1"), ("S", "s1_20261228_122242", "sq1"),
                                             ("S", "s1_20261229_032951", "sq1"), ("T", "t1_20261231_141350", "sq1"),
                                             ("V", "v1_20270101_123000", "sq1")])
        # the registrations of Phases N, P, Q, R, S, T and V were merged on GitHub before their runs, S's before its
        # first
        later = (("N", "n1_20261216_103002"), ("P", "p1_20261218_092059"), ("Q", "q1_20261224_162816"),
                 ("R", "r1_20261227_091754"), ("S", "s1_20261228_122242"), ("T", "t1_20261231_141350"),
                 ("V", "v1_20270101_123000"))
        for i, (ph, run) in enumerate(later, start=-7):
            with self.subTest(phase=ph):
                r = rec["rows"][i]
                self.assertEqual((r["phase"], r["run"]), (ph, run))
                self.assertLess(r["merged"][1], r["start"])
        # each run's commit is its manifest's
        for m, (_, run, _) in zip(rec["manifests"][-8:], DS.MANIFESTS[-8:]):
            with self.subTest(run=run):
                env = (ROOT / "results" / run / "env.txt").read_text(encoding="utf-8")
                self.assertEqual(m["commit"], re.search(r"^git: ([0-9a-f]{9})", env, re.M).group(1))

    def test_every_phase_with_a_run_directory_is_in_the_order_and_its_manifest_read(self):
        # a run directory under results/ is a phase's: its letter, or L and its number; every such phase has its
        # first run in RUN_OF, and every run of RUN_OF with a manifest (sq1, or Phase K's first block) in MANIFESTS
        phases = set()
        for d in (ROOT / "results").iterdir():
            m = re.fullmatch(r"([a-z])(\d*)_\d{8}_\d{6}", d.name)
            if d.is_dir() and m:
                phases.add(m.group(1).upper() + (m.group(2) if m.group(1) == "l" else ""))
        self.assertGreaterEqual(phases, {"A", "N", "P"})
        self.assertEqual(sorted(phases - set(DS.RUN_OF) - set(DS.PENDING)), [])
        self.assertEqual(set(DS.PENDING) & set(DS.RUN_OF), set())  # a phase leaves PENDING as it enters RUN_OF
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
        self.assertEqual(rec["read_at"][:10], "2026-12-26")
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
        # the committed table, read against the record cell by cell
        rec, table = DS.upstream(), page("docs/upstream.md")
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
        self.assertEqual(got, {"N": (3600, 0, {"2130,9751"}, 0), "P": (6400, 0, {"2130,9751"}, 1600),
                               "R": (9600, 0, {"2130,9751"}, 4800), "S": (9600, 0, {"2130,9751"}, 4800),
                               "V": (14400, 0, {"2130,9751"}, 9600)})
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
        # the build of Phases N, P, Q, R, S, T and V, in Phase H's finding and on its page
        self.assertEqual(text.count(DS.later_build_sentence()), 2)
        # Phase B, before #33682, which 4897f0762 holds; the quote is the pull request's own words
        i682 = rec["items"]["33682"]
        self.assertEqual((i682["in"]["a274a3948"], i682["in"]["4897f0762"]), (False, True))
        self.assertIn("This ran on a274a3948, before pull request #33682 gave q8_0 the decode kernel f16 already "
                      "used; 4897f0762, the build of Phases N, P, Q, R, S, T and V, contains it", text)
        self.assertEqual(text.count("4897f0762, the build of Phases N, P, Q, R, S, T and V, contains it"), 2)
        # no phase compared the two cache types on that build: every server of Phases R, S and V kept q8_0
        for ph in ("R", "S", "V"):
            self.assertEqual({x[1:3] for x in DS.later()[ph]["servers"]["qwen4"]}, {("q8_0", "q8_0")})
        # Phase A's finding and row name what Phase R's report decided
        self.assertEqual(set(DS.r_settings().values()), {"new file, depth 2"})
        self.assertIn("below 65,536 tokens; Phase R chose it for thinking off one request at a time, and for two and "
                      "four requests in flight with thinking on. [A](", text)
        self.assertIn("depth 1 was chosen. Later phases replaced it with depth 2. |", text)
        quote = re.findall(r'its description puts q8_0 at "([^"]+)"', text)
        self.assertEqual(quote, i682["quotes"])
        # the host table's llama.cpp row names Phase N's commit and the CUDA its record gives
        import n_predictions as NP
        row = [x for x in DOC.read("docs/host.md").splitlines() if x.startswith("| llama.cpp |")][0]
        self.assertIn(f"commit/{NP.BUILD_COMMIT})", row)
        up = (ROOT / "docs" / "builds" / "4897f0762-upstream.PROVENANCE.txt").read_text(encoding="utf-8")
        # CUDA and the architecture are read from the committed record, not from the script that wrote it
        self.assertEqual(re.findall(r"^nvcc: +Build cuda_(\d+\.\d+)\.", up, re.M), ["13.3"])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86 ", up)
        self.assertIn("in Phases N, P, Q, R, S and V upstream [`4897f0762`]", row)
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
                      "Three background shells the session had started before the run were still running in it: one "
                      "from 00:29:52 to 00:55:04, a loop that tried an SSH connection to another machine between sleeps "
                      "of 5 to 30 s; one from 00:32:35 to 00:41:21, a command that ran this repository's unit tests "
                      "`tests.test_harness_invariants`, started in the foreground and then moved to the background by the "
                      "operator; and one from 00:36:47 to 00:42:01, a 300 s sleep and then pings. L1's first llama-bench "
                      "run, from 00:40:28 to 00:41:18, fell inside the second of these; its pp512, 1,050 tok/s, was the "
                      "lowest of the engram block's eight. The block's other three runs with the same arguments "
                      "(`-lzm off`, the table mapped and prefetched at load, not copied into memory) gave 1,490, 1,722 "
                      "and 1,878 tok/s, rising in order, the first of them after that "
                      "shell had ended, so how much of the first's shortfall the shell caused is not identified.",
                      "N1's session compacting its conversation at 10:52:31 and P's writing a summary at 09:23:37, both "
                      "during the preflight.",
                      "had logins open during the measured parts of L1 and L2 (one login, open from 00:07:05 to 02:34:11 "
                      "on 12-05), B (1), D1 (4), D2 (5), D3 (1), F (9), H (3), M (2), I (2), K (3), N (2) and P (3)",
                      "F's ten are the 9 here and one of its preflight. Logins were also open during the preflights of "
                      "F, J1, K1 and N1 and closed before the measured part.",
                      "D2 (dpkg-db-backup 00:00:11, apt-daily 00:18:51, fstrim 00:54:56); E (man-db 10:18:41)",
                      "the one of L1 and L2 was a VS Code Remote connection (a log directory of the VS Code server on the "
                      "host is stamped within 60 s of its start), whose extension host, with Copilot Chat, Git, GitHub "
                      "Pull Requests and Claude Code among its extensions, was up from 00:07:07 to 02:34:10 and "
                      "activated no extension while either was measured (the server's logs on the host); the server's "
                      "agent-host log of that connection holds 13 lines at 01:07:09, inside L1, each saying it deferred "
                      "passive chat metadata; what ran in any of these logins, the VS Code connection's terminals "
                      "and already-active extensions included, is not recorded, apart from what the process "
                      "snapshots show under two of them: a shell and `btop` under one of F's, a shell and a `tmux` "
                      "client under one of I's.",
                      "In no measured part did cron run a command or the user's manager start a service, and apt, by "
                      "its history, upgraded `libunbound8` in J's, from 06:46:42 to 06:46:43.",
                      "a check fell in the measured parts of L3, A, D1, D3, E, H, M, I, J, K and N; L3's section, which "
                      "names two processes as working unasked, does not name it.",
                      "H's check found a new server: 235,133,319 bytes were downloaded and installed from 04:12:52 to "
                      "04:12:58 on 12-09, while `spec-mtpe-n2-pr33778__rep3.json`'s requests ran, across the end of one "
                      "request, the whole of the next and the start of a third. Their decode rates were 1.27, 0.02 and "
                      "0.68 % below the medians of the same prompts' in the arm's other five repeats, and the second's "
                      "prompt took 168 ms against 145 to 151 ms in those.",
                      "D1 to N1's process snapshots (`ps_start.txt`, `ps_end.txt`) each record two `claude` processes, "
                      "one of them open since 11-26, the start L3's section gives for the idle session in another "
                      "directory, so it ran through every earlier run as well; that session's transcript has no timestamped "
                      "record after 01:10 on 12-03, though metadata was written to it later, as L3's and A's sections "
                      "say. Claude Code also updates itself on this host (a version of 313 MB was "
                      "written at 04:53 on 12-15, between Phase K's run and Phase N's) and keeps only its newest "
                      "versions, so whether it fetched one inside a measured part cannot be told.",
                      "The pilots, Phase M's smoke test among them (`results/pilot`), the diagnostic replays under "
                      "`results/diag` and the runs under `results/set_aside` are not among these runs",
                      "those during L1, J1, K1, M and N1 are above, and the session logs show no tool call",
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

    def test_the_estimator_in_what_it_found_names_the_ratios_that_are_not_per_prompt(self):
        # K's energy figures compare whole arm-runs' windows, G's and J's prompt times are means over requests
        got = joined(DS.texts()["docs/findings.md, the estimator in what it found"])
        self.assertIn("In this section, a ratio of one setting's decode rate to another's, from llama-server with one "
                      "request at a time, is a mean over prompts, each prompt weighing the same.", got)
        self.assertIn("Phase B's and L2's figures are llama-bench's.", got)
        self.assertIn("Ratios of other quantities are not all such means: K's energy ratios average over passes each "
                      "pass's ratio of two arm-runs' energy per token, and G's prompt-time ratios are of mean prompt "
                      "times over all requests.", joined(DS.texts()["docs/methods.md, estimator and intervals"]))

    def test_the_estimator_names_the_other_measures_and_the_unit_of_the_total_rates(self):
        got = joined(prereg() + readme())
        self.assertIn("where the README gives a ratio of two settings' decode rates from llama-server by another measure, "
                      "it says so: weighted by tokens, pooled over tokens, per request or per request pair.", got)
        self.assertIn("For Phase P's F1 to F4, the comparisons of Phases R, S and V with two and four requests in flight, "
                      "and the last row of Phase D's table, its figure at one request in flight included, the unit is the "
                      "arm-run: the measure is the server's rate while it was full, and the ratio of two settings' "
                      "rates is averaged over blocks.", got)
        for words in ("(geometric means over requests); a cell with no complete arm-run",
                      "each the ratio of two means over those responses "):
            with self.subTest(words=words):
                self.assertIn(words, got)

    def test_the_scripts_outside_the_standard_library(self):
        self.assertEqual(DS.outside_stdlib(), DS.OUTSIDE_STDLIB)
        req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        for f in DS.OUTSIDE_STDLIB:
            with self.subTest(script=f):
                self.assertIn(f, req)

    def t(self):
        return DS.texts()


class TheHostFactsRead(unittest.TestCase):

    def test_l1s_engram_block_and_its_first_run(self):
        got = DS.engram_pp512()
        self.assertEqual(len(got), 8)
        self.assertEqual((got[0][0], got[0][1], f"{got[0][2]:.2f}"), ("12-05 00:40:28", "12-05 00:41:18", "1050.38"))
        self.assertEqual(sorted(f"{x[2]:.2f}" for x in got[1:])[0], "1489.69")
        # which of them ran with `-lzm off`
        self.assertEqual([x[3] for x in got], [True, False, False, True, True, False, False, True])

    def test_a_download_request_not_below_its_median_refuses(self):
        real = DS.cells("H")

        def faster():
            res = {k: c for k, c in real.items()}
            run = res[("spec-mtpe-n2-pr33778", 3)]
            rows = [dict(r, predicted_ms=r["predicted_ms"] / 2) for r in run["res"]["rows"]]
            res[("spec-mtpe-n2-pr33778", 3)] = {**run, "res": {**run["res"], "rows": rows}}
            return res
        with mock.patch.object(DS, "cells", lambda ph: faster()):
            with self.assertRaises(SystemExit) as e:
                DS.h_download()
        self.assertIn("was not below its prompt's median", str(e.exception))

    def test_the_requests_running_during_hs_download(self):
        got = DS.h_download()
        self.assertEqual((got["arm"], got["block"], got["bytes"]), ("spec-mtpe-n2-pr33778", 3, 235133319))
        self.assertEqual([f"{x[0]:.2f}" for x in got["requests"]], ["1.27", "0.02", "0.68"])
        self.assertEqual([f"{v:.0f}" for v in got["requests"][1][1:]], ["168", "145", "151"])

    def download(self, first: float = -0.5, last: float = 9.0) -> dict:
        """h_download over made-up blocks: the download runs from 04:12:52 through 04:12:58, and block 3's three
        requests run from `first` to `last` s about its start."""
        lo = datetime(2026, 12, 9, 4, 12, 52, tzinfo=DS.SA.TZ).timestamp()

        def row(tag, start, end, ms, prompt):
            return {"tag": tag, "t_start": lo + start, "t_end": lo + end, "predicted_n": 100, "predicted_ms": ms,
                    "prompt_ms": prompt}
        cells = {}
        for b in range(6):
            # repeat b's requests are far from the download; their decode times differ so a median is not a mean
            ms, at = [1000, 1010, 1020, 0, 1030, 1200][b], 1000.0 * (b + 1)
            rows = [row(t, at + i, at + i + 1, ms, 100 + 10 * b + i) for i, t in enumerate("xyz")]
            if b == 3:
                rows = [row("x", first, 2.0, 1080, 101), row("y", 2.0, 5.0, 1060, 222),
                        row("z", 5.0, last, 1060, 103)]
            cells[("arm", b)] = {"ok": True, "res": {"servers": [{"wall_offset": 0.0}], "rows": rows}}
        journal = {"h1_20261209_021336": {"vscode_downloads": [["12-09 04:12:52", "12-09 04:12:58", 7]]}}
        with mock.patch.object(DS, "cells", lambda ph: cells), mock.patch.object(DS, "journal", lambda: journal):
            return DS.h_download()

    def test_a_downloads_requests_against_the_same_prompts_in_the_other_repeats(self):
        got = self.download()
        self.assertEqual((got["arm"], got["block"], got["bytes"]), ("arm", 3, 7))
        # the other repeats' decode times are 1000, 1010, 1020, 1030 and 1200 ms: the median rate is at 1020
        self.assertEqual([f"{x[0]:.2f}" for x in got["requests"]], ["5.56", "3.77", "3.77"])
        self.assertEqual(got["requests"][1][1:], (222, 101, 151))

    def test_a_download_that_begins_before_the_first_of_its_requests(self):
        with self.assertRaises(SystemExit) as e:
            self.download(first=0.2)
        self.assertIn("the download's requests are not", str(e.exception))

    def test_a_download_that_ends_after_the_last_of_its_requests(self):
        with self.assertRaises(SystemExit) as e:
            self.download(last=6.5)
        self.assertIn("the download's requests are not", str(e.exception))

    def test_what_runs_under_a_login(self):
        rows = ["    PID    PPID ELAPSED %CPU COMMAND", "      1       0 9999  0.0 systemd",
                "    901       1 9999  0.0 sshd", "    100     901   88  0.0 sshd-session",
                "    101     100   88  0.0 sshd-session", "    102     101   88  0.0 bash",
                "    103     102   86  0.0 tmux: client", "    200       1 9999  0.0 tmux: server",
                "    201     200 9999  0.0 bash"]
        self.assertEqual(DS.under_logins("\n".join(rows) + "\n"), ["bash", "tmux: client"])
        self.assertEqual(DS.under_logins("\n".join(rows[:5] + rows[8:]) + "\n"), [])

    def test_the_second_claude_process_needs_both_snapshots_and_its_start(self):
        with tempfile.TemporaryDirectory() as d:
            head = "    PID    PPID ELAPSED %CPU COMMAND\n"
            old, idle = "    11       1 2000000  0.5 claude\n", "    22       1 {t}  0.2 claude\n"
            env = datetime(2026, 12, 6, 19, 0, tzinfo=DS.SA.TZ)
            since = int((env - datetime(2026, 11, 26, 1, 0, tzinfo=DS.SA.TZ)).total_seconds())
            for run, start, end in (("both", old + idle.format(t=since), old + idle.format(t=since + 9)),
                                    ("one", old + idle.format(t=since), old),
                                    ("young", old + idle.format(t=100), old + idle.format(t=109)),
                                    ("three", old + idle.format(t=since) + "    33       1 5  0.1 claude\n",
                                     old + idle.format(t=since))):
                (Path(d) / run).mkdir()
                (Path(d) / run / "ps_start.txt").write_text(head + start, encoding="utf-8")
                (Path(d) / run / "ps_end.txt").write_text(head + end, encoding="utf-8")
            (Path(d) / "none").mkdir()
            with mock.patch.object(DS, "RES", Path(d)), \
                    mock.patch.object(DS.SA, "RUNS", ("both", "one", "young", "three", "none")):
                self.assertEqual(DS.second_claude({r: env for r in ("both", "one", "young", "three")}), ["both"])


class TheTreeAsCommitted(unittest.TestCase):
    """What the disclosures read is the committed tree, and what a build leaves is not committed."""

    def test_the_ancestry_reads_the_runs_git_tracks(self):
        if not (ROOT / ".git").exists():
            sys.stderr.write("\nSKIPPED LOUDLY: not a clone, so git cannot say which runs are committed\n")
            self.skipTest("not a clone")
        tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--", ":(glob)results/*/env.txt"],
                                 capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(DS.committed_envs(), sorted(ROOT / p for p in tracked if not DS.pending(p.split("/")[1])))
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

    def test_a_pending_phases_committed_run_is_left_out_of_the_ancestry(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            g = ["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
            subprocess.run([*g, "init", "-q"], check=True)
            for run in ("q1_20000101_000000", "r1_20000101_000000"):
                (repo / "results" / run).mkdir(parents=True)
                (repo / "results" / run / "env.txt").write_text("x\n", encoding="utf-8")
            subprocess.run([*g, "add", "results"], check=True)
            subprocess.run([*g, "commit", "-qm", "two runs"], check=True)
            with mock.patch.object(DS, "ROOT", repo), mock.patch.object(DS, "PENDING", ("R",)):
                got = DS.committed_envs()
        self.assertEqual(got, [repo / "results" / "q1_20000101_000000" / "env.txt"])

    def test_a_phases_runs_are_read_unless_it_is_pending(self):
        # Phase S has its report, so its runs are in; a phase still without one is left out
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            g = ["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
            subprocess.run([*g, "init", "-q"], check=True)
            for run in ("r1_20000101_000000", "s1_20000101_000000"):
                (repo / "results" / run).mkdir(parents=True)
                (repo / "results" / run / "env.txt").write_text("x\n", encoding="utf-8")
            subprocess.run([*g, "add", "results"], check=True)
            subprocess.run([*g, "commit", "-qm", "two runs"], check=True)
            with mock.patch.object(DS, "ROOT", repo):
                got = DS.committed_envs()
                with mock.patch.object(DS, "PENDING", ("S",)):
                    without = DS.committed_envs()
        both = [repo / "results" / run / "env.txt" for run in ("r1_20000101_000000", "s1_20000101_000000")]
        self.assertEqual((got, without), (both, both[:1]))

    def test_a_pending_phases_run_changes_no_statement(self):
        # the tree's results, linked, without the runs of Phase R; then one synthetic run of it: a grades file and a
        # record with a memory-temperature field, which each statement below would read. Each statement is read from
        # the linked tree before and after, so a run of the phase that the tree itself holds is in neither
        import q_results as QR
        with tempfile.TemporaryDirectory() as d:
            res = Path(d) / "results"
            res.mkdir()
            for p in (ROOT / "results").iterdir():
                if not re.fullmatch(r"r\d*_\d{8}_\d{6}", p.name):
                    (res / p.name).symlink_to(p)
            with mock.patch.object(DS, "RES", res), mock.patch.object(QR, "ROOT", Path(d)), \
                    mock.patch.object(DS, "PENDING", ("R", *DS.PENDING)):
                graded, heat, vram = DS.graded_runs(), DS.heat.__wrapped__(), QR.vram_runs.__wrapped__()
                run = res / "r1_20000101_000000"
                (run / "sq1").mkdir(parents=True)
                (run / "n_grade.json").write_text("{}", encoding="utf-8")
                (run / "sq1" / "x__rep0.json").write_text(json.dumps({"vram_temp_before": "unavailable"}),
                                                          encoding="utf-8")
                self.assertEqual(DS.graded_runs(), graded)
                try:
                    got = DS.heat.__wrapped__()
                except (OSError, SystemExit) as e:
                    self.fail(f"the heat read the pending run: {e}")
                self.assertEqual(got, heat)
                try:
                    got = QR.vram_runs.__wrapped__()
                except SystemExit as e:
                    self.fail(f"the temperature count read the pending run: {e}")
                self.assertEqual(got, vram)

    def test_the_heat_is_of_nvidia_smis_runs(self):
        # Phase T's host sampled with NVML, not nvidia-smi: its run has no telemetry.csv and its flags are stated apart
        try:
            h = DS.heat.__wrapped__()
        except (OSError, KeyError) as e:
            self.fail(f"the heat read Phase T's run: {e}")
        self.assertNotIn("T", h["runs"])

    def test_the_second_hosts_row_is_its_records(self):
        self.assertIn("Linux 7.0.0-44-generic", DS.second_host_row())
        run = ROOT / "results" / DS.RUN_OF["T"]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / run.name).mkdir()
            env = (run / "env.txt").read_text(encoding="utf-8")
            doctored = env.replace("kernel: 7.0.0-44-generic", "kernel: 7.0.0-45-generic")
            self.assertNotEqual(doctored, env)
            (Path(d) / run.name / "env.txt").write_text(doctored, encoding="utf-8")
            with mock.patch.object(DS, "RES", Path(d)), self.assertRaises(SystemExit) as e:
                DS.second_host_row()
        self.assertIn("is not its env.txt's", str(e.exception))

    def test_only_phase_t_may_not_try_the_memory_temperature(self):
        import q_results as QR
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "results" / "r1_20000101_000000" / "sq1"
            run.mkdir(parents=True)
            (run / "x__rep0.json").write_text(json.dumps({"vram_temp_before": QR.NOT_TRIED}), encoding="utf-8")
            with mock.patch.object(QR, "ROOT", Path(d)), self.assertRaises(SystemExit) as e:
                QR.vram_runs.__wrapped__()
        self.assertIn("did not try to read the memory temperature", str(e.exception))

    def test_the_checkpoints_are_read_in_phase_ts_run_too(self):
        with tempfile.TemporaryDirectory() as d:
            res = Path(d) / "results"
            res.mkdir()
            t = DS.RUN_OF["T"]
            for p in (ROOT / "results").iterdir():
                if p.name != t:
                    (res / p.name).symlink_to(p)
            logs = sorted((ROOT / "results" / t / "sq1" / "server_logs").glob("*.log"))
            out = res / t / "sq1" / "server_logs"
            out.mkdir(parents=True)
            for p in logs[1:]:
                (out / p.name).symlink_to(p)
            text = logs[0].read_text(encoding="utf-8", errors="replace")
            said = "context checkpoints enabled, max = 32"
            self.assertIn(said, text)
            (out / logs[0].name).write_text(text.replace(said, "context checkpoints enabled, max = 8"), encoding="utf-8")
            dirs = DS.heat()["dirs"]
            # ROOT too: the refusal names each log relative to it, and it is worded before the check
            with mock.patch.object(DS, "RES", res), mock.patch.object(DS, "ROOT", Path(d)), \
                    mock.patch.object(DS, "heat", lambda: {"dirs": dirs}), self.assertRaises(SystemExit) as e:
                DS.checkpoints.__wrapped__()
        self.assertIn("does not say checkpoints were on", str(e.exception))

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
        envs = DS.committed_envs() if (ROOT / ".git").exists() else sorted(
            p for p in (ROOT / "results").glob("*/env.txt") if not DS.pending(p.parent.name))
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

    def test_an_agent_host_line_outside_its_runs_measured_part(self):
        self.refused_journal(lambda j: j["runs"]["l1_20261205_004021"]["agent_host"][0].__setitem__(0, "12-05 00:30:00"),
                             "the journal record")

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

    def refused_record(self, change, why: str) -> None:
        got = DS.journal()
        change(got)
        with mock.patch.object(DS, "journal", lambda: got):
            with self.assertRaises(SystemExit) as e:
                DS.host_activity()
        self.assertIn(why, str(e.exception))

    def test_l1_with_two_shells(self):
        self.doctored("l1", lambda v: v["background"].pop(1), "the background tasks")

    def test_l1_with_a_monitor_among_its_shells(self):
        def other(v):
            v["background"][1]["kind"] = "monitor"
        self.doctored("l1", other, "the background tasks")

    def test_a_first_l1_run_outside_the_shell_that_ran_the_tests(self):
        def early(v):
            v["background"][1]["ended"] = "12-05 00:41:00"
        self.doctored("l1", early, "L1's first run and the shell that ran the tests")

    def test_a_first_l1_run_not_the_blocks_slowest(self):
        real = DS.engram_pp512()
        with mock.patch.object(DS, "engram_pp512", lambda: [real[0]] + [(a, b, 1.0, r) for a, b, _, r in real[1:]]):
            with self.assertRaises(SystemExit) as e:
                DS.host_activity()
        self.assertIn("L1's first run and the shell that ran the tests", str(e.exception))

    def test_l1s_later_memory_runs_not_rising_or_inside_the_shell(self):
        real = DS.engram_pp512()
        falling = list(real)
        falling[7] = (real[7][0], real[7][1], real[4][2] - 1, True)
        early = list(real)
        early[3] = ("12-05 00:41:00", real[3][1], real[3][2], True)
        fewer = list(real)
        fewer[7] = (*real[7][:3], False)
        for name, eng in (("falling", falling), ("early", early), ("fewer", fewer)):
            with self.subTest(case=name):
                with mock.patch.object(DS, "engram_pp512", lambda eng=eng: eng):
                    with self.assertRaises(SystemExit) as e:
                        DS.host_activity()
                self.assertIn("L1's `-lzm off` runs", str(e.exception))

    def test_an_extension_host_in_another_run_or_working_while_measured(self):
        l1, l2 = "l1_20261205_004021", "l2_20261205_012903"

        def another(j):
            j["p1_20261218_092059"]["extension_hosts"] = list(j[l1]["extension_hosts"])

        def working(j):
            for r in (l1, l2):
                j[r]["extension_hosts"][0][3] = [["12-05 01:00:00", "a.b"]]

        def without(j):
            for r in (l1, l2):
                j[r]["extension_hosts"][0][2] = [x for x in j[r]["extension_hosts"][0][2]
                                                 if x != "GitHub.copilot-chat"]

        def still_up(j):
            for r in (l1, l2):
                j[r]["extension_hosts"][0][1] = None

        def differ(j):
            j[l2]["extension_hosts"] = []
        for f, why in ((another, "a VS Code extension host in another run"),
                       (differ, "a VS Code extension host in another run"),
                       (working, "activated an extension while measured"),
                       (without, "activated an extension while measured, or not these"),
                       (still_up, "activated an extension while measured, or not these")):
            with self.subTest(case=f.__name__):
                self.refused_record(f, why)

    def test_an_agent_host_line_elsewhere_or_of_another_kind(self):
        l1 = "l1_20261205_004021"
        for f in (lambda j: j["p1_20261218_092059"].update(agent_host=[["12-18 09:00:00", 1, 1]]),
                  lambda j: j[l1]["agent_host"][0].__setitem__(2, 12),
                  lambda j: j[l1].update(agent_host=[])):
            self.refused_record(f, "VS Code's agent host wrote in another run, or another line")
        self.refused_record(lambda j: j[l1]["agent_host"][0].__setitem__(3, "12-05 00:08:06"),
                            "the agent-host lines are not the VS Code connection's")

    def test_l1_and_l2s_login_still_open(self):
        def open_(j):
            for r in ("l1_20261205_004021", "l2_20261205_012903"):
                j[r]["logins"] = [[j[r]["logins"][0][0], None]]
        try:
            self.refused_record(open_, "did not close")
        except TypeError as e:
            self.fail(f"a crash instead of a refusal: {e}")

    def test_a_remote_login_the_words_do_not_name(self):
        self.refused_record(lambda j: j["p1_20261218_092059"].update(remote_logins=["12-18 09:00:00"]),
                            "the VS Code Remote logins")
        self.refused_record(lambda j: j["l2_20261205_012903"].update(remote_logins=[]), "the VS Code Remote logins")

    def test_no_check_in_as_run(self):
        self.refused_record(lambda j: j["a_20261205_144004"].update(vscode_checks=[]), "the VS Code server's checks")

    def test_a_download_in_another_run(self):
        self.refused_record(lambda j: j["p1_20261218_092059"].update(
            vscode_downloads=[["12-18 09:30:00", "12-18 09:30:05", 1]]), "a VS Code Server download in another run")

    def test_a_download_no_request_ran_through(self):
        self.refused_record(lambda j: j["h1_20261209_021336"].update(
            vscode_downloads=[["12-09 04:12:55", "12-09 04:12:56", 1]]), "the download's requests are not")

    def test_another_apt_transaction(self):
        self.refused_record(lambda j: j["j1_20261213_055404"].update(
            packages=[["12-13 06:46:42", "12-13 06:46:43", ["upgrade libx"]]]), "apt's transactions")

    def test_another_process_under_a_login_at_a_snapshot(self):
        real = DS.under_logins
        with mock.patch.object(DS, "under_logins", lambda text: real(text) or ["vim"]):
            with self.assertRaises(SystemExit) as e:
                DS.host_activity()
        self.assertIn("what ran under a login at the process snapshots", str(e.exception))

    def test_a_snapshots_login_closed_before_the_measured_part(self):
        i1 = "i1_20261212_075103"
        self.refused_record(lambda j: j[i1].update(logins=j[i1]["logins"][1:]),
                            "its snapshot's login was not open when the measured part began")

    def test_a_run_whose_snapshots_lack_the_idle_session(self):
        with mock.patch.object(DS, "second_claude", lambda env: list(env)[1:]):
            with self.assertRaises(SystemExit) as e:
                DS.host_activity()
        self.assertIn("the runs whose snapshots record the idle session", str(e.exception))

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

    def test_phase_ts_server_lines_are_phase_ss(self):
        real = DS.run_records
        cpus = ["taskset", "-c", "0-15"]
        for name, change in (("other CPUs", lambda a: [*cpus, *a[3:]]),
                             ("a flag dropped", lambda a: [x for x in a if x != "--no-webui"])):
            def doctored(run, change=change):
                got = real(run)
                if run != DS.RUN_OF["T"]:
                    return got
                return [(x, y, dict(r, argv=change(r["argv"]))) for x, y, r in got]
            # the subTest holds the refusal and its words: opened in one with statement beside assertRaises, it
            # would take the failure and go on to read an exception that was never raised
            with self.subTest(changed=name):
                with mock.patch.object(DS, "run_records", doctored), self.assertRaises(SystemExit) as e:
                    DS.texts()
                self.assertIn("Phase T's server lines are not Phase S's", str(e.exception))

    def test_phase_ts_prompts_are_phase_ss(self):
        real = DS.prompt_file_sha
        with mock.patch.object(DS, "prompt_file_sha", lambda run: "another" if run == DS.T_RUN else real(run)), \
                self.assertRaises(SystemExit) as e:
            DS.texts()
        self.assertIn("Phase T's prompts are not Phase S's", str(e.exception))

    def test_phase_t_reused_no_prompt(self):
        real = DS.run_records

        def doctored(run):
            got = real(run)
            if run != DS.RUN_OF["T"]:
                return got
            arm, block, record = got[0]
            row = dict(record["rows"][0], timings=dict(record["rows"][0].get("timings") or {}, cache_n=5))
            return [(arm, block, dict(record, rows=[row, *record["rows"][1:]])), *got[1:]]
        with mock.patch.object(DS, "run_records", doctored), self.assertRaises(SystemExit) as e:
            DS.texts()
        self.assertIn("a request of Phase T reused a cached prompt", str(e.exception))

    def test_another_run_graded(self):
        self.refused("graded_runs", ["n1", "p1", "q1"], "the runs graded")

    def test_the_settings_check_is_read_from_the_drivers(self):
        ok = 'set -u\nic=$(python3 -c idleCompaction)\n[ "$ic" = False ] || die on\necho "idleCompaction: $ic"\n'
        with tempfile.TemporaryDirectory() as d:
            bench = Path(d) / "bench"
            bench.mkdir()

            def drivers(**other):
                for x in ("a", "b", "d", "replay"):
                    (bench / f"run_{x}.sh").write_text(other.get(x, ok), encoding="utf-8")
            with mock.patch.object(DS, "ROOT", Path(d)):
                drivers()
                self.assertEqual(DS.settings_lines(), ["2", "3"])
                no_die = ok.replace('[ "$ic" = False ] || die on\n', "")
                for other in ({"d": "set -u\n"}, {"a": ok.replace('[ "$ic" = False ]', "true")}, {"b": no_die},
                              {"replay": no_die}):
                    drivers(**other)
                    with self.assertRaises(SystemExit) as e:
                        DS.settings_lines()
                    self.assertIn("the drivers' settings-file check", str(e.exception))

    def test_what_the_drivers_stop_without_is_read_from_them(self):
        lock = 'LOCKS=("$ROOT/.gpu-in-use.lock" "$HOME/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock")\n'
        gnu = '[ -x /usr/bin/time ] || die x\n'
        watts = '[ "${pl%.*}" -eq 420 ] || die x\n'
        card = 'bash bench/gpu_state.sh --expect > x\n'
        have = {"d": "python3 bench/h_prompts.py check --offline\npython3 bench/g_prompts.py check --offline\n"
                     "die \"no check file from bench/fetch_mtp1207.py\"\nhb check-files\nnb check-files\n",
                "a": lock + card, "b": lock + gnu + card, "l1": lock + watts, "replay": card,
                "l2": lock + watts + gnu + "command -v fincore >/dev/null || die x\n",
                "l3": lock + watts + gnu + "command -v stress-ng >/dev/null || die x\n"}
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "bench").mkdir()
            wants = 'want graphics_clock_offset "$core" 100; want memory_transfer_rate_offset "$mem" 800\n'

            def drivers(**other):
                (Path(d) / "bench" / "gpu_state.sh").write_text(wants, encoding="utf-8")
                for x, body in have.items():
                    (Path(d) / "bench" / f"run_{x}.sh").write_text(other.get(x, body), encoding="utf-8")
            with mock.patch.object(DS, "ROOT", Path(d)):
                drivers()
                DS.rerun_needs()
                spoiled = [{x: "set -u\n"} for x in have if x != "replay"]  # the replay's below
                spoiled += [{"b": lock + card}, {"l2": have["l2"].replace(gnu, "")},
                            {"d": have["d"].replace("nb check-files", "")}]
                for other in spoiled:
                    drivers(**other)
                    with self.assertRaises(SystemExit) as e:
                        DS.rerun_needs()
                    self.assertIn("what the drivers stop without", str(e.exception))
                for other, why in (({"l1": have["l1"] + card}, "L1 to L3 check the power limit and not the offsets"),
                                   ({"l3": have["l3"].replace(watts, "")}, "L1 to L3 check the power limit"),
                                   ({"a": lock}, "A, B and the replay check the card"),
                                   ({"replay": "set -u\n"}, "A, B and the replay check the card")):
                    drivers(**other)
                    with self.assertRaises(SystemExit) as e:
                        DS.rerun_needs()
                    self.assertIn(why, str(e.exception))
                drivers()
                (Path(d) / "bench" / "gpu_state.sh").write_text(wants.replace("800", "0"), encoding="utf-8")
                with self.assertRaises(SystemExit) as e:
                    DS.rerun_needs()
                self.assertIn("the offsets the card check wants", str(e.exception))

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

    def test_35474_closed(self):
        rec = json.loads(json.dumps(DS.upstream()))
        rec["items"]["35474"]["state"] = "closed"
        self.refused("upstream", rec, "#35474 is not open or #33921 is merged")

    def test_33921_merged(self):
        rec = json.loads(json.dumps(DS.upstream()))
        rec["items"]["33921"]["merged_at"] = "2026-12-26T00:00:00Z"
        self.refused("upstream", rec, "#35474 is not open or #33921 is merged")

    def test_a_crash_in_phase_p(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["P"]["crashed"] = 1
        self.refused("later", lv, "a crash in Phase N or P")

    def test_phase_p_with_other_requests_in_flight(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["P"]["flight_mtp"] = 800
        self.refused("later", lv, "Phase P's slots or its MTP requests in flight")

    def test_phase_r_other_than_phase_p_in_flight(self):
        for key, value in (("crashed", 1), ("flight_depths", {"1": 3200, "2": 800})):
            with self.subTest(key=key):
                lv = {k: dict(v) for k, v in DS.later().items()}
                lv["R"][key] = value
                self.refused("later", lv, "Phase R's MTP requests at depth 2 in flight are not Phase P's")

    def test_phase_r_with_other_arms(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["R"]["shapes"] = {x for x in lv["R"]["shapes"] if x[1] != 4}
        self.refused("later", lv, "Phase R's arms are not no speculation, the old file at depth 1")

    def test_phase_r_with_another_server(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["R"]["table"] = {("qwen4", None)}
        self.refused("later", lv, "Phase R's server settings are not the ones the text lists")

    def test_a_server_with_another_count_of_warm_ups(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["R"]["warmups"] = lv["R"]["warmups"] | {(4, 1)}
        self.refused("later", lv, "did not answer one warm-up for each request in flight")

    def test_a_later_server_with_other_flags_or_sampling(self):
        for key, value, why in (("flags", {("999", "off")}, "with flash attention on"),
                                ("sampling", (0.8, 42), "did not run at temperature 0 and seed 42")):
            with self.subTest(key=key):
                lv = {k: dict(v) for k, v in DS.later().items()}
                lv["R"][key] = value
                self.refused("later", lv, why)

    def test_phase_rs_report_saying_otherwise(self):
        rep = DS.R_REPORT.read_text(encoding="utf-8")
        for old, new, why in (("| off | 800 | 792 |", "| off | 800 | 800 |", "Phase R's two heads gave the same text"),
                              ("in flight the mean over sub-blocks of the log ratio of the full-load rates",
                               "in flight the ratio of the pooled rates", "are not over arm-runs")):
            with self.subTest(why=why), tempfile.TemporaryDirectory() as d:
                self.assertIn(old, rep)
                other = Path(d) / "report.md"
                other.write_text(rep.replace(old, new), encoding="utf-8")
                with mock.patch.object(DS, "R_REPORT", other), self.assertRaises(SystemExit) as e:
                    DS.texts()
                self.assertIn(why, str(e.exception))

    def test_phase_r_deciding_another_setting(self):
        rep = DS.R_REPORT.read_text(encoding="utf-8")
        old = "- setting: new file, depth 2 (decided)"
        self.assertEqual(rep.count(old), 3)
        with tempfile.TemporaryDirectory() as d:
            doctored = Path(d) / "r_report.md"
            doctored.write_text(rep.replace(old, "- setting: old file, depth 1 (decided)", 1), encoding="utf-8")
            DS.r_settings.cache_clear()
            try:
                with mock.patch.object(DS, "R_REPORT", doctored), self.assertRaises(SystemExit) as e:
                    DS.r_settings()
            finally:
                DS.r_settings.cache_clear()
        self.assertIn("does not decide the new file at depth 2 at its three conditions", str(e.exception))

    def test_a_dated_part_reads_the_runs_of_its_date(self):
        self.assertEqual(sorted(DS.by_phase()), sorted([*DS.by_phase(DS.APPENDIX_DATE), "R", "S", "V"]))
        self.assertNotIn("R", DS.heat("2026-12-25")["runs"])
        self.assertIn("Q", DS.heat("2026-12-25")["runs"])
        self.assertEqual(sorted(DS.heat()["runs"]), sorted([*DS.heat("2026-12-25")["runs"], "R", "S", "S", "V"]))
        self.assertEqual(DS.offsets_read_zeroed(), [*DS.offsets_read_zeroed(DS.APPENDIX_DATE), "R", "S", "V"])
        self.assertTrue(DS.existed("r1_20261227_091754", "2026-12-27"))
        self.assertFalse(DS.existed("r1_20261227_091754", "2026-12-26"))
        self.assertFalse(DS.existed("dry", "2026-12-27"))
        self.assertTrue(DS.existed("dry", None))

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

    def test_phase_v_with_another_server(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["V"]["table"] = {("qwen4", None)}
        self.refused("later", lv, "Phase V's server settings are not the ones the text lists")

    def test_a_crash_in_phase_v(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["V"]["crashed"] = 1
        self.refused("later", lv, "Phase V's requests in flight, or a crash in its run")

    def test_phase_v_with_other_arms(self):
        lv = {k: dict(v) for k, v in DS.later().items()}
        lv["V"]["shapes"] = {x for x in lv["V"]["shapes"] if x[0] or x[1] != 4}
        self.refused("later", lv, "Phase V's arms are not no speculation and the new file at depths 1 to 3")

    def test_phase_vs_prompts_being_phase_ss(self):
        real = DS.prompt_file_sha
        with mock.patch.object(DS, "prompt_file_sha", lambda run: real(DS.S_RUN if run == DS.V_RUN else run)):
            with self.assertRaises(SystemExit) as e:
                DS.texts()
        self.assertIn("Phase V's prompts are not a set of their own", str(e.exception))

    def test_phase_v_on_the_other_phases_kernel(self):
        env = dict(DS.environment())
        env["kernel_v"] = env["kernel"]
        self.refused("environment", env, "the runs' kernels, compilers or pinned CPUs are not as the table says")

    def test_a_run_not_reading_its_offsets_back_at_zero(self):
        # the dated appendix takes the phases up to P; the steps to run a phase again name R, S and V too
        self.refused("offsets_read_zeroed", ["G", "H", "M", "I", "J", "K", "N", "P", "R", "S", "V"],
                     "the offsets read back at zero")
        self.refused("offsets_read_zeroed", ["G", "H", "M", "I", "J", "K", "N", "P"], "the steps to run again name")

    def test_the_offsets_read_back_at_zero_are_the_runs_files(self):
        # read again here: both files of each run from Phase G on hold both offsets at 0, and no earlier run's do
        for ph in [*DS.PHASES, *DS.LATER]:
            run = ROOT / "results" / (DS.PHASES[ph]["run"] if ph in DS.PHASES else Path(DS.LATER[ph]).name)
            texts = [(run / f).read_text(encoding="utf-8") if (run / f).is_file() else ""
                     for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt")]
            zero = all("\ngraphics_clock_offset=0\n" in "\n" + t and "\nmemory_transfer_rate_offset=0\n" in "\n" + t
                       for t in texts)
            with self.subTest(phase=ph):
                self.assertEqual(zero, ph in ("G", "H", "M", "I", "J", "K", "N", "P", "R", "S", "V"))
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
