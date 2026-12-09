"""Phase L's planning figures (analysis/l_predictions.py) and what the
registration quotes from them.

The script's output is committed as analysis/l_predictions_output.md; these
tests run it again and compare, check each of its guards in every arm, file,
prompt, depth and direction it covers, and hold Phase L's section of
PREREGISTRATION.md to the rules Phase H's, I's and K's are held to: every
decimal in the registration, before its results, is one the output prints;
every commit, tree or sha256 in the section is one a committed file holds or
hashes to; the parts a driver reads (the prompt file's, the record's and the
new model file's sha256, the hang's sentence) stand once each; no sentence
pairs a limit with a number of seconds. The new file's byte range, header and
sha256 as the section gives them are the record's
(docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json).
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
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import l_predictions as LP  # noqa: E402

OUTPUT = ROOT / "analysis" / "l_predictions_output.md"
PROVENANCE = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
RECORD = ROOT / "docs" / "weights" / "UD-IQ4_XS-mtp1207.mtp_verify.json"
NEW_FILE = "models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
RESULTS = "### Phase L results, "
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
# bench/run_d.sh's check of a section's addenda (`### ` parts), as it reads Phase H's
ADDENDUM = re.compile(r"limit[^.]*[0-9]+ s\b|[0-9]+ s\b[^.]*limit|a hang: [0-9]|unanswered within [0-9]", re.I)
SMOKE_LABELS = [f"{f}-{x}" for f in ("old", "new") for x in ("base", "n1", "n2", "n3")]
SMOKE_MTP = [x for x in SMOKE_LABELS if not x.endswith("base")]


def prereg() -> str:
    return (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")


def section(name: str, text: str | None = None) -> str:
    text = prereg() if text is None else text
    m = re.search(rf"^## {re.escape(name)}.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, f"PREREGISTRATION.md has no `## {name}` section"
    return m.group(0)


def phase_l_section() -> str:
    return section("Phase L:")


def registration_part() -> str:
    """Phase L's section before its results."""
    s = phase_l_section()
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def joined(text: str) -> str:
    """The text's lines joined, as bench/run_d.sh joins a section."""
    return " ".join(text.split())


def sentences(text: str) -> list[str]:
    """The joined text cut at each full stop that ends a sentence."""
    return [s for s in re.split(r"\.(?=\s|$)", joined(text)) if s.strip()]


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


def edited(rel: str, edit):
    """LP.read with `edit` applied to the text of `rel`."""
    real = LP.read

    def fake(r: str) -> str:
        return edit(real(r)) if r == rel else real(r)
    return mock.patch.object(LP, "read", fake)


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "l_predictions.py")], cwd=ROOT,
                           capture_output=True, text=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, OUTPUT.read_text(encoding="utf-8"))

    def test_it_refuses_results_git_does_not_track(self):
        # each directory it reads, in turn, and only that one
        for run, fn in ((LP.RUN_H, LP.load_h1), (LP.SMOKE, LP.load_smoke),
                        (LP.RUNS_A[0], LP.a_terms), (LP.RUNS_A[1], LP.a_terms)):
            with self.subTest(run=run), mock.patch.object(
                    LP, "untracked_or_modified", lambda rel, run=run: [f"{rel}/extra.json"] if rel == run else []):
                stops(self, fn, "tracked results only")


class PhaseHsRun(unittest.TestCase):
    USED = (LP.OLD_BASE, LP.OLD[1], LP.OLD[2], LP.H.BASE[LP.STOCK], *LP.H.MTP[LP.STOCK])

    def doctor(self, edit):
        """H.table with `edit` applied to a copy of its rows."""
        real = LP.H.table

        def doctored(attempts, *a, **k):
            tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
            edit(tab)
            return tab
        return mock.patch.object(LP.H, "table", doctored)

    @classmethod
    def setUpClass(cls):
        rows, order, *_ = LP.load_h1()
        cls.tag = {}
        for arm in cls.USED:
            at = [t for t in order if rows[(arm, 0, t)]["predicted_n"] == LP.CAP]
            below = [t for t in order if rows[(arm, 0, t)]["predicted_n"] < LP.CAP]
            cls.tag[arm] = {"at the cap": at[len(at) // 2], "below it": below[len(below) // 2]}

    def test_a_length_that_differs_between_blocks_stops_it(self):
        # every arm the figures use, at a prompt at the cap and one below it, in an early and a
        # late block, the length shorter and longer
        for arm in self.USED:
            for where, tag in self.tag[arm].items():
                for blk in (0, 3, 5):
                    for d in (-7, 7):
                        with self.subTest(arm=arm, where=where, block=blk, change=d), \
                                self.doctor(lambda tab: tab[(arm, blk, tag)]["row"].update(
                                    predicted_n=tab[(arm, blk, tag)]["row"]["predicted_n"] + d)):
                            stops(self, LP.load_h1, "differs between blocks")

    def test_a_missing_request_stops_it(self):
        for arm in self.USED:
            for where, tag in self.tag[arm].items():
                for blk in (0, 3, 5):
                    with self.subTest(arm=arm, where=where, block=blk), \
                            self.doctor(lambda tab: tab.pop((arm, blk, tag))):
                        stops(self, LP.load_h1, "counted")

    def test_a_block_missing_from_every_arm_stops_it(self):
        for blk in (0, 3, 5):
            def drop(tab, blk=blk):
                for key in [k for k in tab if k[1] == blk]:
                    del tab[key]
            with self.subTest(block=blk), self.doctor(drop):
                stops(self, LP.load_h1, "counted")

    def test_a_prompt_left_out_stops_it(self):
        for arm in self.USED:
            for where, tag in self.tag[arm].items():
                for change in ({"predicted_n": 10, "finish_reason": "stop"}, {"finish_reason": "abort"}):
                    with self.subTest(arm=arm, where=where, change=change), \
                            self.doctor(lambda tab: tab[(arm, 1, tag)]["row"].update(change)):
                        stops(self, LP.load_h1, "left out")


class TheReports(unittest.TestCase):
    def test_a_missing_input_line_stops_it(self):
        # Phase H's line for each MTP arm of the old file
        for n, arm in LP.OLD.items():
            with self.subTest(report=LP.H_REPORT, arm=arm), edited(
                    LP.H_REPORT, lambda t, arm=arm: re.sub(rf"^- {re.escape(arm)}: .*$", "", t, flags=re.M)):
                stops(self, LP.h_positions, "no line matches")
        # Phase A's share line and step-table row for each depth
        for n in LP.DEPTHS:
            for what, pat in (("shares", rf"^- spec-mtpe-n{n}: .*$"),
                              ("step row", rf"^\| spec-mtpe-n{n} \| \d+ \| \d{{4,}} .*$")):
                with self.subTest(report=LP.A_MORE, depth=n, line=what), edited(
                        LP.A_MORE, lambda t, pat=pat: re.sub(pat, "", t, flags=re.M)):
                    stops(self, LP.a_depths, f"spec-mtpe-n{n}")

    def test_a_wrong_number_of_positions_stops_it(self):
        # one position more and one fewer, for each arm and depth
        for n, arm in LP.OLD.items():
            for change, label in ((lambda s: s + ", position 9 0.100", "more"),
                                  (lambda s: s.rsplit(", ", 1)[0] if ", " in s else "", "fewer")):
                def edit(t, arm=arm, change=change):
                    return re.sub(rf"^(- {re.escape(arm)}: acceptance by draft position )(.*?)( over \d+ requests)",
                                  lambda m: m.group(1) + change(m.group(2)) + m.group(3), t, flags=re.M)
                with self.subTest(arm=arm, positions=label), edited(LP.H_REPORT, edit):
                    stops(self, LP.h_positions)
        for n in LP.DEPTHS:
            for change, label in ((lambda s: s + ", 0.010 (0.100)", "more"),
                                  (lambda s: s.rsplit(", ", 1)[0] if ", " in s else "", "fewer")):
                def edit(t, n=n, change=change):
                    return re.sub(rf"^(- spec-mtpe-n{n}: )(.*?)(; acceptance)",
                                  lambda m: m.group(1) + change(m.group(2)) + m.group(3), t, flags=re.M)
                with self.subTest(depth=n, positions=label), edited(LP.A_MORE, edit):
                    stops(self, LP.a_depths, "positions")

    def test_the_step_costs_are_the_step_tables(self):
        # the step table's column, not the power table's row of the same arm above it
        text = LP.read(LP.A_MORE)
        got = LP.a_depths()
        for n in LP.DEPTHS:
            want = re.search(rf"^\| spec-mtpe-n{n} \| \d+ \| \d+ \| \d+\.\d{{4}} \| \d+\.\d{{4}} \| \d+\.\d{{4}} \| "
                             r"\d+\.\d{4} \| (\d+\.\d{3}) \|", text, re.M).group(1)
            with self.subTest(depth=n):
                self.assertEqual(got[n][2], float(want))
        self.assertEqual([got[n][2] for n in LP.DEPTHS], sorted(got[n][2] for n in LP.DEPTHS))

    def test_the_old_heads_ratios_are_phase_hs(self):
        rows, order, blocks, _ = LP.load_h1()
        hpos, ad = LP.h_positions(), LP.a_depths()
        q, c = LP.old_shares(hpos, ad), LP.step_costs(hpos, ad)
        for n in LP.HEAD_DEPTHS:
            h = math.exp(LP.IP.h_estimate(rows, LP.OLD[n], LP.OLD_BASE, order, blocks, 0.95)["m"])
            with self.subTest(depth=n):
                self.assertAlmostEqual(LP.tau(q[n]) / c[n], h, delta=0.002)

    def test_unsloths_shares_must_add_to_its_length(self):
        # each row, each position, the share moved up and down
        for row in ("old", "new"):
            for k in range(3):
                for d in (-0.05, 0.05):
                    q, length, rate = LP.UNSLOTH[row]
                    bad = dict(LP.UNSLOTH, **{row: (tuple(x + d if i == k else x for i, x in enumerate(q)),
                                                    length, rate)})
                    with self.subTest(row=row, position=k + 1, change=d), mock.patch.object(LP, "UNSLOTH", bad):
                        stops(self, LP.unsloth_checked, "mean accepted length")
        LP.unsloth_checked()

    def test_shares_that_rise_with_the_position_stop_it(self):
        hpos, ad = LP.h_positions(), LP.a_depths()
        q = LP.old_shares(hpos, ad)
        for k in range(3):
            fac = {n: [1.0, 1.0, 1.0] for n in (1, 2, 3)}
            fac[3][k] = 30.0
            with self.subTest(position=k + 1):
                stops(self, lambda fac=fac: LP.new_shares(q, fac, 0.2), "rise with the position")
        stops(self, lambda: LP.new_shares(q, {n: [1.0, 1.0, 1.0] for n in (1, 2, 3)}, 1.5), "rise with the position")
        LP.new_shares(q, {n: [1.0, 1.0, 1.0] for n in (1, 2, 3)}, 0.2)

    def test_the_rules_chance_adds_to_one(self):
        rows, order, blocks, _ = LP.load_h1()
        c = LP.IP.components(rows, LP.OLD[1], LP.OLD[2], order, blocks)
        for ratios in ({1: 1.30, 2: 1.40, 3: 1.43, 4: 1.35}, {1: 1.40, 2: 1.30, 3: 1.20, 4: 1.10}):
            ref, ch = LP.chosen_dist(ratios, lambda x, y: c, 100, 8)
            with self.subTest(ratios=ratios):
                self.assertEqual(ref, max(ratios, key=ratios.get))
                self.assertAlmostEqual(sum(ch.values()), 1.0, places=12)
                self.assertEqual(sum(v for n, v in ch.items() if n > ref), 0.0)


class TheSmokeTest(unittest.TestCase):
    ROWS = f"{LP.SMOKE}/rows.json"

    def rows_edit(self, fn):
        def edit(t):
            rows = json.loads(t)
            fn(rows)
            return json.dumps(rows)
        return edited(self.ROWS, edit)

    def test_it_reads_every_server_and_prompt(self):
        by, pos = LP.load_smoke()
        self.assertEqual(sorted(by), sorted(SMOKE_LABELS))
        self.assertEqual(sorted(pos), sorted(SMOKE_MTP))
        for lab in SMOKE_MTP:
            self.assertEqual([len(x) for x in pos[lab]], [int(lab[-1])] * len(LP.SMOKE_PROMPTS))

    def test_a_row_missing_stops_it(self):
        for lab in SMOKE_LABELS:
            for pk in LP.SMOKE_PROMPTS:
                with self.subTest(server=lab, prompt=pk), self.rows_edit(
                        lambda rows, lab=lab, pk=pk: rows.remove(
                            next(r for r in rows if r["arm"] == lab and r["prompt"] == pk))):
                    stops(self, LP.load_smoke, "does not answer both prompts")

    def test_a_row_that_is_not_a_full_response_stops_it(self):
        # shorter and longer, another ending, or an error row, at every server and prompt
        changes = ({"predicted_n": 511}, {"predicted_n": 513}, {"finish": "stop"}, {"text": None})
        for lab in SMOKE_LABELS:
            for pk in LP.SMOKE_PROMPTS:
                for ch in changes:
                    def edit(rows, lab=lab, pk=pk, ch=ch):
                        r = next(r for r in rows if r["arm"] == lab and r["prompt"] == pk)
                        for k, v in ch.items():
                            if v is None:
                                r.pop(k)
                            else:
                                r[k] = v
                    with self.subTest(server=lab, prompt=pk, change=ch), self.rows_edit(edit):
                        stops(self, LP.load_smoke, f"{lab} {pk}")

    def test_a_log_with_the_wrong_acceptance_lines_stops_it(self):
        # one line fewer and one more, and a line with a position fewer or more, at every MTP server
        def fewer(t):
            ms = list(LP.D.PER_POS.finditer(t))
            return t[:ms[-1].start()] + t[ms[-1].end():]

        def more(t):
            m = list(LP.D.PER_POS.finditer(t))[-1]
            return t[:m.end()] + "\n" + m.group(0) + t[m.end():]

        def short(t):
            m = list(LP.D.PER_POS.finditer(t))[-1]
            vals = m.group(2).split(",")
            new = m.group(0).replace(m.group(2), ",".join(vals[:-1]) if len(vals) > 1 else "")
            return t[:m.start()] + new + t[m.end():]

        def long(t):
            m = list(LP.D.PER_POS.finditer(t))[-1]
            return t[:m.start()] + m.group(0).replace(m.group(2), m.group(2) + ", 0.100") + t[m.end():]
        for lab in SMOKE_MTP:
            for name, fn in (("fewer", fewer), ("more", more), ("short", short), ("long", long)):
                with self.subTest(server=lab, change=name), edited(f"{LP.SMOKE}/{lab}.server.log", fn):
                    stops(self, LP.load_smoke, "acceptance lines")


class TheRegistration(unittest.TestCase):
    def test_every_decimal_in_phase_l_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        missing = sorted(set(DECIMAL.findall(registration_part())) - out)
        self.assertEqual(missing, [])

    def test_every_identifier_in_phase_l_is_in_a_committed_file(self):
        held = PROVENANCE.read_text(encoding="utf-8") + RECORD.read_text(encoding="utf-8") + section("Host and build")
        hashed = {hashlib.sha256(PROVENANCE.read_bytes()).hexdigest(),
                  hashlib.sha256(PROMPTS.read_bytes()).hexdigest()}
        ids = set(re.findall(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", phase_l_section()))
        self.assertTrue(ids)
        self.assertEqual(sorted(i for i in ids if i not in held and i not in hashed), [])

    def test_the_parts_a_driver_reads_stand_once(self):
        reg = joined(phase_l_section())
        sha = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`", reg), [sha])
        rec = hashlib.sha256(PROVENANCE.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`docs/builds/a274a3948-pr33778\.PROVENANCE\.txt` \(sha256 ([0-9a-f]{64})\)",
                                    reg), [rec])
        self.assertEqual(re.findall(r"A request unanswered within ([0-9]+) s while its server lives is a hang", reg),
                         [str(LP.HANG_S)])
        self.assertNotIn("BENCH_REQUEST_LIMITS", reg)
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        self.assertEqual(re.findall(rf"`{re.escape(NEW_FILE)}`, sha256 `([0-9a-f]{{64}})`", reg),
                         [record["new_oid"]])

    def test_the_new_file_is_the_records(self):
        r = json.loads(RECORD.read_text(encoding="utf-8"))
        reg = joined(registration_part())
        self.assertEqual(r["built_sha256"], r["new_oid"])
        self.assertTrue(r["header_identical"])
        self.assertEqual((len(r["blk40_changed"]), r["blk40_unchanged"]), (30, []))
        self.assertIn(f"the bytes [{r['lo']}, {r['hi']}), which hold the {len(r['blk40_changed'])} tensors of "
                      "`blk.40`", reg)
        self.assertIn(f"The header, bytes [0, {r['data_start']}), is the same", reg)
        self.assertIn(f"revision {r['new_rev']}'s first file", reg)
        host = joined(section("Host and build"))
        size = re.search(r"`-00001-of-00002\.gguf` ([0-9,]+) bytes, `" + r["old_oid"] + "`", host).group(1)
        self.assertIn(f"sha256 `{r['new_oid']}`, {size} bytes", reg)
        self.assertIn(f"{size} bytes, sha256 {r['old_oid']}", reg)

    def test_no_sentence_pairs_a_limit_with_seconds(self):
        # stricter than bench/run_d.sh, which checks only the `### ` parts: every sentence of the section
        bad = [s for s in sentences(phase_l_section())
               if re.search(r"limit", s, re.I) and re.search(r"[0-9]+ s\b", s)]
        self.assertEqual(bad, [])
        adds = joined("".join(re.findall(r"^### .*?(?=^### |\Z)", phase_l_section(), re.M | re.S)))
        self.assertIsNone(ADDENDUM.search(adds))

    def test_the_section_fits_78_columns(self):
        self.assertEqual([x for x in phase_l_section().splitlines() if len(x) > 78], [])

    def test_the_arms_seed_and_run_are_the_scripts(self):
        reg = joined(registration_part())
        for arm in LP.ARMS:
            if arm.startswith("spec-mtpe-n") and arm.endswith(LP.SUFFIX):
                continue
            self.assertIn(f"`{arm}`", reg)
        self.assertIn(f"`spec-mtpe-nN-pr33778{LP.SUFFIX}` for N = 1, 2, 3 and 4", reg)
        self.assertEqual(sorted(LP.NEW), [1, 2, 3, 4])
        n = len(LP.ARMS)
        self.assertIn(f"Eight, in one {n} x {n} Williams square, eight blocks, row order shuffled with seed "
                      f"{LP.SEED}", reg)
        self.assertIn(f"`D_RUN={LP.RUN}`", reg)
        self.assertIn(f"`D_PILOT=load-{LP.RUN}`", reg)
        self.assertIn(f"`max_tokens` {LP.CAP}", reg)
        out = OUTPUT.read_text(encoding="utf-8")
        self.assertIn(f"The registered design: {n} arms, one {n} x {n} Williams square, {n} blocks", out)

    def test_the_provenance_is_the_one_registered(self):
        sha = hashlib.sha256(PROVENANCE.read_bytes()).hexdigest()
        self.assertIn(f"`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256 {sha})", joined(phase_l_section()))


if __name__ == "__main__":
    unittest.main()
