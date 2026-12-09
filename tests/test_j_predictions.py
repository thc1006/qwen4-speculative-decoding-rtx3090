"""Phase J's planning figures (analysis/j_predictions.py) and what the
registration quotes from them.

The script's output is committed as analysis/j_predictions_output.md; these
tests run it again and compare, check its guards, and hold Phase J's section of
PREREGISTRATION.md to the rules Phase I's is held to: every decimal in the
registration, before its results, is one the output prints; every commit, tree
or sha256 in the section is one a committed file holds or hashes to; the parts
a driver reads (the manifest's and the record's sha256, the hang's sentence)
stand once each, with no addendum giving a limit in another form; and the
section leaves what Phase G's and Phase H's readers take from the
registration as it was.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import h_builds as HB  # noqa: E402
import j_predictions as JP  # noqa: E402

G = JP.G
OUTPUT = ROOT / "analysis" / "j_predictions_output.md"
PROVENANCE = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
MANIFEST = ROOT / JP.MANIFEST
FALLBACK = ROOT / JP.FALLBACK_MANIFEST
G_REPORT = ROOT / "analysis" / "g_report_g1_20261208_110258.md"
RESULTS = "### Phase J results, "
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
LEVELS = JP.LEVELS


def phase_j_section() -> str:
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"^## Phase J:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase J:` section"
    return m.group(0)


def registration_part() -> str:
    """Phase J's section before its results."""
    s = phase_j_section()
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def joined(text: str) -> str:
    """The text's lines joined, as bench/run_d.sh joins a section."""
    return " ".join(text.split())


def stops(test: unittest.TestCase, fn, why: str | None = None) -> None:
    """fn must stop with SystemExit; a crash elsewhere reads as this check failing, not as an error."""
    caught = None
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            fn()
        except BaseException as e:
            caught = e
    test.assertIsInstance(caught, SystemExit, repr(caught))
    if why:
        test.assertIn(why, str(caught))


def item(text: str, n: int) -> str:
    """Prediction n's text, from its number to the next item or blank line."""
    m = re.search(rf"^{n}\. (.*?)(?=^\d\. |^$)", text, re.M | re.S)
    assert m, f"no prediction {n}"
    return m.group(1)


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "j_predictions.py")], cwd=ROOT,
                           capture_output=True, text=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, OUTPUT.read_text(encoding="utf-8"))

    def test_it_refuses_results_git_does_not_track(self):
        # each input directory in turn: the run and both pilots
        for rel in (JP.RUN_G, JP.PILOT_G, JP.PILOT_H):
            with self.subTest(rel=rel), mock.patch.object(
                    JP, "untracked_or_modified", lambda r, rel=rel: [f"{r}/extra.json"] if r == rel else []):
                stops(self, JP.load_g1, "tracked results only")

    def test_a_missing_input_line_stops_it(self):
        with mock.patch.object(JP, "H_REPORT", "analysis/g_report_g1_20261208_110258.md"):
            stops(self, JP.h_effects, "no line matches")
        with mock.patch.object(JP, "PREREG", "README.md"):
            stops(self, JP.d2_ignore_eos, "no sentence matches")
        with mock.patch.object(JP.GP, "A_LOG", "analysis/a_report_a_20261205_144004.md"):
            stops(self, JP.cuda_total, "no line matches")

    def test_a_pilot_without_peaks_or_a_run_without_memory_samples_stops_it(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "g1").mkdir()
            stops(self, lambda: JP.peaks(d), "no load pilot records")
            for arm in ("baseline", "spec-mtpe-n1", "spec-mtpe-n2"):
                with self.subTest(arm=arm):
                    for f in (Path(d) / "g1").glob("*"):
                        f.unlink()
                    for a in ("baseline", "spec-mtpe-n1", "spec-mtpe-n2"):
                        lp = {} if a == arm else {"peak_mib": 23000}
                        (Path(d) / "g1" / f"{a}__rep0.json").write_text(json.dumps({"arm": a, "load_pilot": lp}))
                    stops(self, lambda: JP.peaks(d), "no load_pilot.peak_mib")
            (Path(d) / "telemetry.csv").write_text("timestamp, index, memory.used [MiB], power.draw [W]\n")
            stops(self, lambda: JP.telemetry_peak(d), "no memory.used samples")

    def test_a_run_at_another_context_stops_it(self):
        with mock.patch.object(JP, "CTX", "122880"):
            stops(self, JP.load_g1, "not 122880")

    def test_missing_hang_limits_stop_it(self):
        for got in (None, {1024: 120, 16384: 120, 65536: 180}, {1024: 120, 16384: 120, 113664: 300}):
            with self.subTest(limits=got), mock.patch.object(JP.G, "registered_limits", lambda top, got=got: got):
                stops(self, JP.main, "no hang limits")

    def test_it_refuses_pilots_git_does_not_track(self):
        # each of Phase G's three load pilots, which the fallback's figures read
        for rel in JP.PILOTS_G.values():
            with self.subTest(rel=rel), mock.patch.object(
                    JP, "untracked_or_modified", lambda r, rel=rel: [f"{r}/extra.json"] if r == rel else []):
                stops(self, JP.main, "git does not track")

    def doctored_fallback(self, edit):
        """JP.main with the fallback's manifest replaced by an edited copy."""
        d = tempfile.mkdtemp()
        self.addCleanup(lambda: [f.unlink() for f in Path(d).glob("*")] and None)
        man = json.loads(FALLBACK.read_text(encoding="utf-8"))
        edit(man)
        f = Path(d) / FALLBACK.name
        f.write_text(json.dumps(man), encoding="utf-8")
        return mock.patch.object(JP, "FALLBACK_MANIFEST", str(f))

    def test_a_fallback_manifest_with_other_levels_stops_it(self):
        for i, other in ((3, 113664), (3, 97280), (2, 65535), (0, 1000)):
            def edit(man, i=i, other=other):
                man["lengths"][i] = other
            with self.subTest(index=i, level=other), self.doctored_fallback(edit):
                stops(self, JP.main, "levels")

    def test_a_fallback_prompt_below_the_top_that_is_not_phase_gs_stops_it(self):
        # every document at every level below the top
        for doc in json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"]:
            for lv in G.LOW:
                def edit(man, doc=doc, lv=lv):
                    x = next(x for x in man["prompts"] if x["doc"] == doc and x["length"] == lv)
                    x["start_char"] += 1
                with self.subTest(doc=doc, level=lv), self.doctored_fallback(edit):
                    stops(self, JP.main, "below the top level")

    def doctor(self, edit):
        """G.table with `edit` applied to a copy of its rows."""
        real = G.table

        def doctored(attempts, *a, **k):
            tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
            edit(tab)
            return tab
        return mock.patch.object(G, "table", doctored)

    def test_a_missing_request_stops_it(self):
        # every arm, both levels, every document, an early, a middle and a late block
        for arm in G.ARMS:
            for lv in LEVELS:
                for doc in JP.DOCS:
                    for blk in (0, 3, 5):
                        with self.subTest(arm=arm, level=lv, doc=doc, block=blk), \
                                self.doctor(lambda tab: tab.pop((arm, blk, G.tag_of(doc, lv)))):
                            stops(self, JP.load_g1, "counted")

    def test_a_block_missing_from_every_arm_stops_it(self):
        for blk in (0, 3, 5):
            def drop(tab, blk=blk):
                for key in [k for k in tab if k[1] == blk]:
                    del tab[key]
            with self.subTest(block=blk), self.doctor(drop):
                stops(self, JP.load_g1, "counted")

    def test_a_cell_left_out_stops_it(self):
        # a counted request under 32 tokens, or ended by neither length nor stop, in every arm, level and document
        for arm in G.ARMS:
            for lv in LEVELS:
                for doc in JP.DOCS:
                    for change in ({"predicted_n": 10, "finish_reason": "stop"}, {"finish_reason": "abort"}):
                        with self.subTest(arm=arm, level=lv, doc=doc, change=change), \
                                self.doctor(lambda tab: tab[(arm, 1, G.tag_of(doc, lv))]["row"].update(change)):
                            stops(self, JP.load_g1, "left out")

    def test_a_length_that_differs_between_blocks_stops_it(self):
        for arm in G.ARMS:
            for lv in LEVELS:
                for doc in JP.DOCS:
                    for blk in (0, 3, 5):
                        def shorten(tab, key=(arm, blk, G.tag_of(doc, lv))):
                            tab[key]["row"].update(predicted_n=tab[key]["row"]["predicted_n"] - 7)
                        with self.subTest(arm=arm, level=lv, doc=doc, block=blk), self.doctor(shorten):
                            stops(self, JP.load_g1, "differs between blocks")

    def test_the_estimator_gives_phase_gs_reported_figures(self):
        # without the window or a shift, every registered comparison at both levels is Phase G's report's
        rows, blocks, _ = JP.load_g1()
        rep = G_REPORT.read_text(encoding="utf-8")
        cases = [("decision", a, "baseline", f"{a}", 0.9875) for a in ("spec-mtpe-n1", "spec-mtpe-n2")]
        cases.append(("choice", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n1 against spec-mtpe-n2", 0.95))
        for fam, a, b, label, level in cases:
            for lv in LEVELS:
                with self.subTest(family=fam, arm=a, level=lv):
                    m = re.search(rf"^\| {fam} \| {re.escape(label)} \| {lv:,} \| 8 \| 6 \| ([0-9.]+) \| "
                                  rf"([0-9.]+) to ([0-9.]+) ", rep, re.M)
                    self.assertIsNotNone(m)
                    e = JP.model_estimate(rows, a, b, lv, blocks, {}, None, level)
                    self.assertEqual([f"{math.exp(e[x]):.4f}" for x in ("m", "lo", "hi")], list(m.groups()))

    def test_the_window_is_the_shortest_response_and_reads_it_whole(self):
        rows, blocks, _ = JP.load_g1()
        k = JP.k_of(rows, blocks)
        for lv in LEVELS:
            for p in JP.DOCS:
                ns = {a: rows[(a, b, p, lv)]["predicted_n"] for a in G.ARMS for b in blocks}
                with self.subTest(level=lv, doc=p):
                    self.assertEqual(k[(p, lv)], min(ns.values()))
                    for a in G.ARMS:
                        r = rows[(a, 0, p, lv)]
                        if r["predicted_n"] == k[(p, lv)]:
                            self.assertEqual(JP.window_lrate(r, k[(p, lv)]), JP.D.rate(r))
                        else:
                            self.assertGreater(JP.window_lrate(r, k[(p, lv)]), JP.D.rate(r))
        # the shortest response of any arm sets k: each arm in turn made the shortest, at every cell
        for arm in G.ARMS:
            for lv in LEVELS:
                for doc in JP.DOCS:
                    with self.subTest(shortest=arm, level=lv, doc=doc):
                        short = {key: (dict(r, predicted_n=40) if key[0] == arm and key[2] == doc and key[3] == lv
                                       else r) for key, r in rows.items()}
                        self.assertEqual(JP.k_of(short, blocks)[(doc, lv)], 40)

    def test_a_shift_moves_only_the_arm_it_names(self):
        rows, blocks, _ = JP.load_g1()
        k = JP.k_of(rows, blocks)
        for lv in LEVELS:
            base = JP.model_estimate(rows, "spec-mtpe-n1", "spec-mtpe-n2", lv, blocks, {}, k, 0.95)["m"]
            for arm, sign in (("spec-mtpe-n1", 1), ("spec-mtpe-n2", -1)):
                with self.subTest(level=lv, arm=arm):
                    got = JP.model_estimate(rows, "spec-mtpe-n1", "spec-mtpe-n2", lv, blocks, {arm: 0.01}, k, 0.95)
                    self.assertAlmostEqual(got["m"] - base, sign * 0.01, places=12)


class TheRegistration(unittest.TestCase):
    def test_every_decimal_in_phase_j_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        missing = sorted(set(DECIMAL.findall(registration_part())) - out)
        self.assertEqual(missing, [])

    def test_every_identifier_in_phase_j_is_in_a_committed_file(self):
        prov = PROVENANCE.read_text(encoding="utf-8")
        hashed = {hashlib.sha256(PROVENANCE.read_bytes()).hexdigest(),
                  hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                  hashlib.sha256(FALLBACK.read_bytes()).hexdigest()}
        ids = set(re.findall(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", phase_j_section()))
        self.assertTrue(ids)
        self.assertEqual(sorted(i for i in ids if i not in prov and i not in hashed), [])

    def test_the_parts_a_driver_reads_stand_once(self):
        reg = joined(phase_j_section())
        sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`bench/g_prompts_manifest_114688\.json`, sha256 `([0-9a-f]{64})`", reg), [sha])
        fb = hashlib.sha256(FALLBACK.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`bench/g_prompts_manifest_106496\.json`, sha256 `([0-9a-f]{64})`", reg), [fb])
        rec = hashlib.sha256(PROVENANCE.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`docs/builds/a274a3948-pr33778\.PROVENANCE\.txt` \(sha256 ([0-9a-f]{64})\)",
                                    reg), [rec])
        said = re.findall(r"A request unanswered within its level's limit while its server lives is a hang: "
                          r"([0-9]+) s at 65,536 and ([0-9]+) s at 113,664", reg)
        limits = G.registered_limits(JP.TOP)
        self.assertEqual(said, [tuple(str(limits[lv]) for lv in LEVELS)])
        self.assertNotIn("BENCH_REQUEST_LIMITS", reg)

    def test_no_addendum_gives_a_limit_in_seconds(self):
        # bench/run_d.sh's check of Phase H's addenda, applied to Phase J's
        adds = joined("".join(re.findall(r"^### .*?(?=^### |\Z)", phase_j_section(), re.M | re.S)))
        self.assertIsNone(re.search(r"limit[^.]*[0-9]+ s\b|[0-9]+ s\b[^.]*limit|a hang: [0-9]|unanswered within [0-9]",
                                    adds, re.I))

    FORM = re.compile(r"`(J_CTX|J_MANIFEST_SHA256|J_REQUEST_LIMITS)=([^`]*)`")

    @staticmethod
    def registered_manifests(section: str) -> dict:
        """{context: the sha256 the section gives for its manifest}."""
        return {c: h for c, h in re.findall(r"`bench/g_prompts_manifest_(\d+)\.json`, sha256 `([0-9a-f]{64})`",
                                           joined(section))}

    @classmethod
    def addendum_problems(cls, section: str) -> tuple[dict, list[str]]:
        """What the section's addenda (its `### ` parts) give in the registered forms, and
        what breaks the rules: a form not alone on its line or given twice, a context
        outside the two, a sha256 that is not that context's registered manifest, one
        line of the pair without the other, limits for another top level or under 1 s,
        limits without a context; and, with the form lines left out as the driver's
        guard leaves them, "limit" and a number of seconds in one sentence, or a
        backticked `-c N`."""
        adds = "".join(re.findall(r"^### .*?(?=^### |\Z)", section, re.M | re.S))
        alone = re.compile(r"^\s*`(J_CTX|J_MANIFEST_SHA256|J_REQUEST_LIMITS)=([^`]*)`\s*$", re.M)
        got, bad = {}, []
        lines = alone.findall(adds)
        if len(cls.FORM.findall(adds)) != len(lines):
            bad.append("a form not alone on its line")
        for name in ("J_CTX", "J_MANIFEST_SHA256", "J_REQUEST_LIMITS"):
            vals = [v for n, v in lines if n == name]
            if len(vals) > 1:
                bad.append(f"{name} given {len(vals)} times")
            if vals:
                got[name] = vals[0]
        ctx = got.get("J_CTX")
        if ctx is not None and ctx not in ("114688", "106496"):
            bad.append(f"J_CTX={ctx}")
        if ("J_CTX" in got) != ("J_MANIFEST_SHA256" in got):
            bad.append("J_CTX and J_MANIFEST_SHA256 not given together")
        if "J_MANIFEST_SHA256" in got and ctx is not None \
                and got["J_MANIFEST_SHA256"] != cls.registered_manifests(section).get(ctx):
            bad.append(f"J_MANIFEST_SHA256 is not the manifest registered for {ctx}")
        if "J_REQUEST_LIMITS" in got:
            m = re.fullmatch(r"65536:([1-9][0-9]*),([0-9]+):([1-9][0-9]*)", got["J_REQUEST_LIMITS"])
            if ctx is None:
                bad.append("J_REQUEST_LIMITS without J_CTX")
            elif not m or int(m.group(2)) != int(ctx) - 1024:
                bad.append(f"J_REQUEST_LIMITS={got['J_REQUEST_LIMITS']}")
        prose = alone.sub("", adds)
        if re.search(r"`-c \d+`", prose):
            bad.append("a context as `-c N`")
        if re.search(r"limit[^.]*[0-9]+ s\b|[0-9]+ s\b[^.]*limit|a hang: [0-9]|unanswered within [0-9]",
                     joined(prose), re.I):
            bad.append("a limit in seconds")
        return got, bad

    def test_the_addendum_forms_are_registered_once_and_not_yet_used(self):
        reg = joined(phase_j_section())
        for form in ("`J_CTX=C`", "`J_MANIFEST_SHA256=H`", "`J_REQUEST_LIMITS=65536:A,T:B`"):
            self.assertEqual(reg.count(form), 1, form)
        self.assertEqual(self.addendum_problems(phase_j_section()), ({}, []))
        self.assertEqual(self.registered_manifests(phase_j_section()),
                         {"114688": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                          "106496": hashlib.sha256(FALLBACK.read_bytes()).hexdigest()})

    def addendum(self, *lines: str) -> str:
        return (phase_j_section() + "\n### Addendum of 2026-12-10: the pilot at a context of 106,496 tokens\n\n"
                + "\n\n".join(lines) + "\n")

    def test_an_addendum_is_read_in_the_registered_forms_and_no_other(self):
        sha = {"114688": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
               "106496": hashlib.sha256(FALLBACK.read_bytes()).hexdigest()}
        good = {
            "the fallback with limits": (
                ("The pilot passed.", "`J_CTX=106496`", f"`J_MANIFEST_SHA256={sha['106496']}`",
                 "`J_REQUEST_LIMITS=65536:180,105472:400`", "The longest prompt time at 105,472 was 131 s."),
                {"J_CTX": "106496", "J_MANIFEST_SHA256": sha["106496"], "J_REQUEST_LIMITS": "65536:180,105472:400"}),
            "the first context without limits": (
                ("The pilot passed.", "`J_CTX=114688`", f"`J_MANIFEST_SHA256={sha['114688']}`"),
                {"J_CTX": "114688", "J_MANIFEST_SHA256": sha["114688"]}),
        }
        for what, (lines, want) in good.items():
            with self.subTest(good=what):
                self.assertEqual(self.addendum_problems(self.addendum(*lines)), (want, []))
        ctx, fsha, lim = "`J_CTX=106496`", f"`J_MANIFEST_SHA256={sha['106496']}`", "`J_REQUEST_LIMITS=65536:180,105472:300`"
        bad = {
            "the first context with the fallback's manifest":
                (("`J_CTX=114688`", fsha), "not the manifest registered for 114688"),
            "the fallback with the first context's manifest":
                ((ctx, f"`J_MANIFEST_SHA256={sha['114688']}`"), "not the manifest registered for 106496"),
            "a context without its manifest": ((ctx,), "not given together"),
            "a manifest without its context": ((fsha,), "not given together"),
            "a context outside the two": (("`J_CTX=98304`", fsha), "J_CTX=98304"),
            "limits for another top level": ((ctx, fsha, "`J_REQUEST_LIMITS=65536:180,113664:300`"),
                                             "J_REQUEST_LIMITS=65536:180,113664:300"),
            "a limit of 0 s": ((ctx, fsha, "`J_REQUEST_LIMITS=65536:0,105472:300`"),
                               "J_REQUEST_LIMITS=65536:0,105472:300"),
            "malformed limits": ((ctx, fsha, "`J_REQUEST_LIMITS=65536:180,105472`"),
                                 "J_REQUEST_LIMITS=65536:180,105472"),
            "limits without a context": ((lim,), "J_REQUEST_LIMITS without J_CTX"),
            "a form inside a sentence": ((f"The run uses {ctx}.", fsha), "a form not alone on its line"),
            "a context twice": ((ctx, fsha, ctx), "J_CTX given 2 times"),
            "a manifest twice": ((ctx, fsha, fsha), "J_MANIFEST_SHA256 given 2 times"),
            "limits twice": ((ctx, fsha, lim, lim), "J_REQUEST_LIMITS given 2 times"),
            "a context as `-c N`": ((ctx, fsha, f"`-c 106496` `{sha['106496']}`"), "a context as `-c N`"),
            "a limit in seconds in prose": ((ctx, fsha, "The limit at 105,472 is now 360 s."), "a limit in seconds"),
            "seconds before the limits": ((ctx, fsha, "The longest prompt took 131 s, so the limits are:", lim),
                                          "a limit in seconds"),
        }
        for what, (lines, why) in bad.items():
            with self.subTest(bad=what):
                probs = self.addendum_problems(self.addendum(*lines))[1]
                self.assertTrue(any(why in x for x in probs), probs)

    def test_the_models_figures_are_the_outputs(self):
        # the conditional model's spreads, its probabilities at 113,664, the true ratio shown with
        # probability 0.80 and scenario a's ratio there, as the output prints them
        out = OUTPUT.read_text(encoding="utf-8")
        reg = joined(registration_part())
        spread = re.search(r"Phase G's block and residual terms \(([0-9.]+ % at 65,536 and [0-9.]+ % at 113,664)\)",
                           out).group(1)
        self.assertIn(f"Phase G's block and residual terms, {spread}, the two levels independent", reg)
        cond = {sc: re.search(rf"^\| {sc} \| [0-9. /]+ \| [0-9.]+ / ([0-9.]+) / [0-9.]+ \| [0-9.]+ \|$", out, re.M).group(1)
                for sc in "ab"}
        need = re.search(r"is ([0-9.]+) or below \(Phase G's documents\)", out).group(1)
        model = out.split("## The model's ratios on the #33778 build", 1)[1].split("\n## ", 1)[0]
        sa = re.search(r"^\| 113,664 \| depth 1 over depth 2 \| ([0-9.]+) \| [0-9.]+ \|$", model, re.M).group(1)
        self.assertIn(f"there the choice is shown with probability {cond['a']} in a and {cond['b']} in b, and with "
                      f"probability 0.80 when the true ratio on these documents is {need} or below, where scenario "
                      f"a puts it at {sa}.", reg)

    def test_phase_gs_and_phase_hs_readings_are_unchanged(self):
        # Phase G's readers take a manifest's sha256 from any line naming `-c N` and a
        # backticked sha256; Phase J's section must give them nothing new
        for ctx in G.TOPS:
            with self.subTest(ctx=ctx):
                self.assertEqual(G.registered_manifest_sha(ctx),
                                 hashlib.sha256(G.manifest_path(ctx).read_bytes()).hexdigest())
        self.assertEqual(G.registered_limits(JP.TOP), {1024: 120, 16384: 120, 65536: 180, JP.TOP: 300})
        self.assertEqual(HB.registered_record_sha((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")),
                         hashlib.sha256(PROVENANCE.read_bytes()).hexdigest())
        for line in phase_j_section().splitlines():
            if re.search(r"`-c \d+`", line):
                self.assertIsNone(re.search(r"`[0-9a-f]{64}`", line), line)

    def test_the_design_is_the_scripts(self):
        reg = joined(registration_part())
        for arm in JP.ARMS:
            self.assertIn(f"`{arm}`", reg)
        self.assertEqual((len(JP.ARMS), JP.CHOSEN_B), (4, 4))
        self.assertIn("Four, in one 4 x 4 Williams square, four blocks, row order shuffled with seed "
                      f"{JP.SEED}:", reg)
        self.assertIn(f"`max_tokens` {JP.GEN}", reg)
        self.assertIn("three of the four blocks", reg)
        self.assertEqual(JP.MIN_BLOCKS, 3)
        # the choice's level: Phase A's one-sided 95 %, not Phase G's 97.5 %
        self.assertEqual(round(JP.CHOICE_ONE_SIDED, 6), 0.95)
        self.assertIn("with Phase A's one-sided 95 % upper bound (the upper end of the two-sided 90 % interval) "
                      "against 0.98", reg)
        self.assertIn(f"to a context of {JP.FALLBACK_CTX:,} tokens with a top level of {JP.FALLBACK_TOP:,}", reg)

    def test_the_fallbacks_prompts_below_the_top_are_phase_gs(self):
        fb = json.loads(FALLBACK.read_text(encoding="utf-8"))
        g = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(fb["lengths"], [*G.LOW, JP.FALLBACK_TOP])
        self.assertEqual([x for x in fb["prompts"] if x["length"] in G.LOW],
                         [x for x in g["prompts"] if x["length"] in G.LOW])
        self.assertEqual(len([x for x in fb["prompts"] if x["length"] == JP.FALLBACK_TOP]), len(JP.DOCS))

    def test_the_predictions_are_the_outputs_in_order(self):
        out = OUTPUT.read_text(encoding="utf-8").split("## Predictions, as registered", 1)[1]
        reg = registration_part().split("**Predictions.**", 1)[1]
        for n in (3, 4):
            with self.subTest(prediction=n):
                self.assertEqual(DECIMAL.findall(item(reg, n)), DECIMAL.findall(item(out, n)))


if __name__ == "__main__":
    unittest.main()
