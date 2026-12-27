"""Phase M's planning figures (analysis/m_predictions.py) and what the
registration quotes from them.

The script's output is committed as analysis/m_predictions_output.md; these
tests run it again and compare, check each of its guards in every arm, file,
prompt, depth and direction it covers, and hold Phase M's section of
PREREGISTRATION.md to the rules Phase H's, I's and K's are held to: every
decimal in the registration, before its results, is one the output prints;
every commit, tree or sha256 in the section is one a committed file holds or
hashes to; the parts a driver reads (the prompt file's, the record's and the
new model file's sha256, the hang's sentence) stand once each; no sentence
pairs a limit with a number of seconds. The new file's byte range, header and
sha256 as the section gives them are the record's
(docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json).

The results (`### Phase M results, `) and the README's Phase M parts are held
to the run's committed report, analysis/m_report_m1_20261210_164550.md, which
analysis/m_report.py must reproduce byte for byte: every decimal in them is one
the report prints or the registration states, or one these tests derive from
the run's files; the tables are the report's row by row; and each sentence that
carries a figure, a direction or a verdict is built here from the report.
"""
from __future__ import annotations

import contextlib
import difflib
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
import disclosures as DS  # noqa: E402
import r_results as RRS  # noqa: E402
import m_predictions as MP  # noqa: E402
import i_results as IR  # noqa: E402
import j_results as JRS  # noqa: E402
import k_results as KRS  # noqa: E402
import summary as SUM  # noqa: E402
import n_results as NRS  # noqa: E402
import p_results as PRS  # noqa: E402
import m_results as MR  # noqa: E402

OUTPUT = ROOT / "analysis" / "m_predictions_output.md"
PROVENANCE = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
RECORD = ROOT / "docs" / "weights" / "UD-IQ4_XS-mtp1207.mtp_verify.json"
NEW_FILE = "models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
RESULTS = "### Phase M results, "
# the run, its load pilot and the report analysis/m_report.py wrote of it
RUN = ROOT / "results" / "m1_20261210_164550"
PILOT = ROOT / "results" / "pilot" / "mload_20261210_161733"
REPORT = ROOT / "analysis" / "m_report_m1_20261210_164550.md"
CHAIN_REPORT = ROOT / "results" / "chain_m_20261210" / "chain_m1_20261210_164520" / "m_report.md"
PIECES = ROOT / "analysis" / "h_prompts_pieces.md"
README_HEADING = "### M: the MTP head of 2026-12-07"
README_ANCHOR = "(#m-the-mtp-head-of-2026-12-07)"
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


def phase_m_section() -> str:
    return section("Phase M:")


def registration_part() -> str:
    """Phase M's section before its results."""
    s = phase_m_section()
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def results_part() -> str:
    s = phase_m_section()
    i = s.find("\n" + RESULTS)
    return "" if i < 0 else s[i:]


def registration_units() -> list[str]:
    """Phase M's registration as units: each paragraph, and each list item on its own, joined."""
    units = []
    for para in re.split(r"\n\s*\n", registration_part()):
        cur: list[str] = []
        for line in para.split("\n"):
            if re.match(r"(- |\d+\. )", line) and cur:
                units.append(joined("\n".join(cur)))
                cur = []
            cur.append(line)
        if cur:
            units.append(joined("\n".join(cur)))
    return units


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
    """MP.read with `edit` applied to the text of `rel`."""
    real = MP.read

    def fake(r: str) -> str:
        return edit(real(r)) if r == rel else real(r)
    return mock.patch.object(MP, "read", fake)


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        # bytes on both sides: universal newlines would read a CRLF line, printed or committed, as LF
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "m_predictions.py")], cwd=ROOT,
                           capture_output=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        self.assertEqual(p.stdout, OUTPUT.read_bytes())

    def test_it_refuses_results_git_does_not_track(self):
        # each directory it reads, in turn, and only that one
        for run, fn in ((MP.RUN_H, MP.load_h1), (MP.SMOKE, MP.load_smoke),
                        (MP.RUNS_A[0], MP.a_terms), (MP.RUNS_A[1], MP.a_terms)):
            with self.subTest(run=run), mock.patch.object(
                    MP, "untracked_or_modified", lambda rel, run=run: [f"{rel}/extra.json"] if rel == run else []):
                stops(self, fn, "tracked results only")


class PhaseHsRun(unittest.TestCase):
    USED = (MP.OLD_BASE, MP.OLD[1], MP.OLD[2], MP.H.BASE[MP.STOCK], *MP.H.MTP[MP.STOCK])

    def doctor(self, edit):
        """H.table with `edit` applied to a copy of its rows."""
        real = MP.H.table

        def doctored(attempts, *a, **k):
            tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
            edit(tab)
            return tab
        return mock.patch.object(MP.H, "table", doctored)

    @classmethod
    def setUpClass(cls):
        rows, order, *_ = MP.load_h1()
        cls.tag = {}
        for arm in cls.USED:
            at = [t for t in order if rows[(arm, 0, t)]["predicted_n"] == MP.CAP]
            below = [t for t in order if rows[(arm, 0, t)]["predicted_n"] < MP.CAP]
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
                            stops(self, MP.load_h1, "differs between blocks")

    def test_a_missing_request_stops_it(self):
        for arm in self.USED:
            for where, tag in self.tag[arm].items():
                for blk in (0, 3, 5):
                    with self.subTest(arm=arm, where=where, block=blk), \
                            self.doctor(lambda tab: tab.pop((arm, blk, tag))):
                        stops(self, MP.load_h1, "counted")

    def test_a_block_missing_from_every_arm_stops_it(self):
        for blk in (0, 3, 5):
            def drop(tab, blk=blk):
                for key in [k for k in tab if k[1] == blk]:
                    del tab[key]
            with self.subTest(block=blk), self.doctor(drop):
                stops(self, MP.load_h1, "counted")

    def test_a_prompt_left_out_stops_it(self):
        for arm in self.USED:
            for where, tag in self.tag[arm].items():
                for change in ({"predicted_n": 10, "finish_reason": "stop"}, {"finish_reason": "abort"}):
                    with self.subTest(arm=arm, where=where, change=change), \
                            self.doctor(lambda tab: tab[(arm, 1, tag)]["row"].update(change)):
                        stops(self, MP.load_h1, "left out")


class TheReports(unittest.TestCase):
    def test_a_missing_input_line_stops_it(self):
        # Phase H's line for each MTP arm of the old file
        for n, arm in MP.OLD_H.items():
            with self.subTest(report=MP.H_REPORT, arm=arm), edited(
                    MP.H_REPORT, lambda t, arm=arm: re.sub(rf"^- {re.escape(arm)}: .*$", "", t, flags=re.M)):
                stops(self, MP.h_positions, "no line matches")
        # Phase A's share line and step-table row for each depth
        for n in MP.A_DEPTHS:
            for what, pat in (("shares", rf"^- spec-mtpe-n{n}: .*$"),
                              ("step row", rf"^\| spec-mtpe-n{n} \| \d+ \| \d{{4,}} .*$")):
                with self.subTest(report=MP.A_MORE, depth=n, line=what), edited(
                        MP.A_MORE, lambda t, pat=pat: re.sub(pat, "", t, flags=re.M)):
                    stops(self, MP.a_depths, f"spec-mtpe-n{n}")

    def test_a_wrong_number_of_positions_stops_it(self):
        # one position more and one fewer, for each arm and depth
        for n, arm in MP.OLD_H.items():
            for change, label in ((lambda s: s + ", position 9 0.100", "more"),
                                  (lambda s: s.rsplit(", ", 1)[0] if ", " in s else "", "fewer")):
                def edit(t, arm=arm, change=change):
                    return re.sub(rf"^(- {re.escape(arm)}: acceptance by draft position )(.*?)( over \d+ requests)",
                                  lambda m: m.group(1) + change(m.group(2)) + m.group(3), t, flags=re.M)
                with self.subTest(arm=arm, positions=label), edited(MP.H_REPORT, edit):
                    stops(self, MP.h_positions)
        for n in MP.A_DEPTHS:
            for change, label in ((lambda s: s + ", 0.010 (0.100)", "more"),
                                  (lambda s: s.rsplit(", ", 1)[0] if ", " in s else "", "fewer")):
                def edit(t, n=n, change=change):
                    return re.sub(rf"^(- spec-mtpe-n{n}: )(.*?)(; acceptance)",
                                  lambda m: m.group(1) + change(m.group(2)) + m.group(3), t, flags=re.M)
                with self.subTest(depth=n, positions=label), edited(MP.A_MORE, edit):
                    stops(self, MP.a_depths, "positions")

    def test_the_step_costs_are_the_step_tables(self):
        # the step table's column, not the power table's row of the same arm above it
        text = MP.read(MP.A_MORE)
        got = MP.a_depths()
        for n in MP.A_DEPTHS:
            want = re.search(rf"^\| spec-mtpe-n{n} \| \d+ \| \d+ \| \d+\.\d{{4}} \| \d+\.\d{{4}} \| \d+\.\d{{4}} \| "
                             r"\d+\.\d{4} \| (\d+\.\d{3}) \|", text, re.M).group(1)
            with self.subTest(depth=n):
                self.assertEqual(got[n][2], float(want))
        self.assertEqual([got[n][2] for n in MP.A_DEPTHS], sorted(got[n][2] for n in MP.A_DEPTHS))

    def test_the_old_heads_ratios_are_phase_hs(self):
        rows, order, blocks, _ = MP.load_h1()
        hpos, ad = MP.h_positions(), MP.a_depths()
        q, c = MP.old_shares(hpos, ad), MP.step_costs(hpos, ad)
        for n in MP.OLD_H:
            h = math.exp(MP.IP.h_estimate(rows, MP.OLD[n], MP.OLD_BASE, order, blocks, 0.95)["m"])
            with self.subTest(depth=n):
                self.assertAlmostEqual(MP.tau(q[n]) / c[n], h, delta=0.002)

    def test_unsloths_shares_must_add_to_its_length(self):
        # each row, each position, the share moved up and down
        for row in ("old", "new"):
            for k in range(3):
                for d in (-0.05, 0.05):
                    q, length, rate = MP.UNSLOTH[row]
                    bad = dict(MP.UNSLOTH, **{row: (tuple(x + d if i == k else x for i, x in enumerate(q)),
                                                    length, rate)})
                    with self.subTest(row=row, position=k + 1, change=d), mock.patch.object(MP, "UNSLOTH", bad):
                        stops(self, MP.unsloth_checked, "mean accepted length")
        MP.unsloth_checked()

    def test_shares_that_rise_with_the_position_stop_it(self):
        hpos, ad = MP.h_positions(), MP.a_depths()
        q = MP.old_shares(hpos, ad)
        for k in range(3):
            fac = {n: [1.0, 1.0, 1.0] for n in (1, 2, 3)}
            fac[3][k] = 30.0
            with self.subTest(position=k + 1):
                stops(self, lambda fac=fac: MP.new_shares(q, fac, 0.2), "rise with the position")
        stops(self, lambda: MP.new_shares(q, {n: [1.0, 1.0, 1.0] for n in (1, 2, 3)}, 1.5), "rise with the position")
        MP.new_shares(q, {n: [1.0, 1.0, 1.0] for n in (1, 2, 3)}, 0.2)

    def test_the_rules_chance_adds_to_one(self):
        rows, order, blocks, _ = MP.load_h1()
        c = MP.IP.components(rows, MP.OLD[1], MP.OLD[2], order, blocks)
        for ratios in ({1: 1.30, 2: 1.40, 3: 1.43, 4: 1.35, 5: 1.25}, {1: 1.40, 2: 1.30, 3: 1.20, 4: 1.10, 5: 1.0},
                       {1: 1.30, 2: 1.40, 3: 1.43, 4: 1.44, 5: 1.45}):
            ref, ch = MP.chosen_dist(ratios, lambda x, y: c, 100, 8)
            with self.subTest(ratios=ratios):
                self.assertEqual(ref, max(ratios, key=ratios.get))
                self.assertAlmostEqual(sum(ch.values()), 1.0, places=12)
                self.assertEqual(sum(v for n, v in ch.items() if n > ref), 0.0)


class TheSmokeTest(unittest.TestCase):
    ROWS = f"{MP.SMOKE}/rows.json"

    def rows_edit(self, fn):
        def edit(t):
            rows = json.loads(t)
            fn(rows)
            return json.dumps(rows)
        return edited(self.ROWS, edit)

    def test_it_reads_every_server_and_prompt(self):
        by, pos = MP.load_smoke()
        self.assertEqual(sorted(by), sorted(SMOKE_LABELS))
        self.assertEqual(sorted(pos), sorted(SMOKE_MTP))
        for lab in SMOKE_MTP:
            self.assertEqual([len(x) for x in pos[lab]], [int(lab[-1])] * len(MP.SMOKE_PROMPTS))

    def test_a_row_missing_stops_it(self):
        for lab in SMOKE_LABELS:
            for pk in MP.SMOKE_PROMPTS:
                with self.subTest(server=lab, prompt=pk), self.rows_edit(
                        lambda rows, lab=lab, pk=pk: rows.remove(
                            next(r for r in rows if r["arm"] == lab and r["prompt"] == pk))):
                    stops(self, MP.load_smoke, "does not answer both prompts")

    def test_a_row_that_is_not_a_full_response_stops_it(self):
        # shorter and longer, another ending, or an error row, at every server and prompt
        changes = ({"predicted_n": 511}, {"predicted_n": 513}, {"finish": "stop"}, {"text": None})
        for lab in SMOKE_LABELS:
            for pk in MP.SMOKE_PROMPTS:
                for ch in changes:
                    def edit(rows, lab=lab, pk=pk, ch=ch):
                        r = next(r for r in rows if r["arm"] == lab and r["prompt"] == pk)
                        for k, v in ch.items():
                            if v is None:
                                r.pop(k)
                            else:
                                r[k] = v
                    with self.subTest(server=lab, prompt=pk, change=ch), self.rows_edit(edit):
                        stops(self, MP.load_smoke, f"{lab} {pk}")

    def test_a_log_with_the_wrong_acceptance_lines_stops_it(self):
        # at every MTP server and every acceptance line (the warm-up's and each prompt's): the line
        # dropped, the line repeated, and the line with a position fewer or more
        def at(i, fn):
            def edit(t):
                m = list(MP.D.PER_POS.finditer(t))[i]
                return t[:m.start()] + fn(m) + t[m.end():]
            return edit

        def short(m):
            vals = m.group(2).split(",")
            return m.group(0).replace(m.group(2), ",".join(vals[:-1]) if len(vals) > 1 else "")
        changes = {"dropped": lambda m: "", "repeated": lambda m: m.group(0) + "\n" + m.group(0),
                   "short": short, "long": lambda m: m.group(0).replace(m.group(2), m.group(2) + ", 0.100")}
        for lab in SMOKE_MTP:
            for i in range(1 + len(MP.SMOKE_PROMPTS)):
                for name, fn in changes.items():
                    with self.subTest(server=lab, line=i, change=name), \
                            edited(f"{MP.SMOKE}/{lab}.server.log", at(i, fn)):
                        stops(self, MP.load_smoke, "acceptance lines")


class TheRegistration(unittest.TestCase):
    def test_every_decimal_in_phase_m_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        missing = sorted(set(DECIMAL.findall(registration_part())) - out)
        self.assertEqual(missing, [])

    def test_every_identifier_in_phase_m_is_in_a_committed_file(self):
        held = PROVENANCE.read_text(encoding="utf-8") + RECORD.read_text(encoding="utf-8") + section("Host and build")
        hashed = {hashlib.sha256(PROVENANCE.read_bytes()).hexdigest(),
                  hashlib.sha256(PROMPTS.read_bytes()).hexdigest()}
        ids = set(re.findall(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", phase_m_section()))
        self.assertTrue(ids)
        self.assertEqual(sorted(i for i in ids if i not in held and i not in hashed), [])

    def test_the_parts_a_driver_reads_stand_once(self):
        reg = joined(phase_m_section())
        sha = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`", reg), [sha])
        rec = hashlib.sha256(PROVENANCE.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`docs/builds/a274a3948-pr33778\.PROVENANCE\.txt` \(sha256 ([0-9a-f]{64})\)",
                                    reg), [rec])
        self.assertEqual(re.findall(r"A request unanswered within ([0-9]+) s while its server lives is a hang", reg),
                         [str(MP.HANG_S)])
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
        # the second file: the same at both revisions by Hugging Face's listing, and one inode
        p2 = r["path"].replace("-00001-of-", "-00002-of-")
        old2, new2 = (r["listing"][rev][p2] for rev in (r["old_rev"], r["new_rev"]))
        self.assertEqual(old2, new2)
        # recomputed from the listing, not read from the record's own checks
        p1 = r["path"]
        size1 = int(size.replace(",", ""))
        self.assertEqual(r["listing"][r["old_rev"]][p1], {"size": size1, "oid": r["old_oid"]})
        self.assertEqual(r["listing"][r["new_rev"]][p1], {"size": size1, "oid": r["new_oid"]})
        self.assertNotEqual(r["old_oid"], r["new_oid"])
        self.assertEqual(r["new_oid"], r["built_sha256"])
        self.assertEqual((r["shard2_link"]["same_inode"], r["shard2_link"]["size"]), (True, new2["size"]))
        self.assertIn(f"Hugging Face's listing gives that revision's second file the same size and sha256 as the "
                      f"old revision's, {new2['size']:,} bytes, sha256 {new2['oid']}, and the new directory holds "
                      "it as a hard link to the old one, one inode", reg)
        self.assertIn(f"second file, {old2['size']:,} bytes, sha256 {old2['oid']}", reg)

    def test_no_sentence_pairs_a_limit_with_seconds(self):
        # stricter than bench/run_d.sh, which checks only the `### ` parts: every sentence of the section
        bad = [s for s in sentences(phase_m_section())
               if re.search(r"limit", s, re.I) and re.search(r"[0-9]+ s\b", s)]
        self.assertEqual(bad, [])
        adds = joined("".join(re.findall(r"^### .*?(?=^### |\Z)", phase_m_section(), re.M | re.S)))
        self.assertIsNone(ADDENDUM.search(adds))

    def test_the_section_fits_78_columns(self):
        # the registration whole; in the results, every line but a table's rows
        self.assertEqual([x for x in registration_part().splitlines() if len(x) > 78], [])
        self.assertEqual([x for x in results_part().splitlines() if len(x) > 78 and not x.startswith("| ")], [])

    def test_the_arms_seed_and_run_are_the_scripts(self):
        reg = joined(registration_part())
        for arm in MP.ARMS:
            if arm.startswith("spec-mtpe-n") and arm.endswith(MP.SUFFIX):
                continue
            self.assertIn(f"`{arm}`", reg)
        self.assertIn(f"`spec-mtpe-nN-pr33778{MP.SUFFIX}` for N = 1, 2, 3, 4 and 5", reg)
        self.assertEqual(sorted(MP.NEW), list(MP.DEPTHS))
        self.assertEqual(list(MP.DEPTHS), [1, 2, 3, 4, 5])
        n = len(MP.ARMS)
        self.assertEqual(n % 2, 0)
        word = {8: "eight", 10: "ten"}[n]
        self.assertIn(f"{word.capitalize()}, in one {n} x {n} Williams square, {word} blocks, row order shuffled "
                      f"with seed {MP.SEED}", reg)
        self.assertIn(f"`D_RUN={MP.RUN}`", reg)
        self.assertIn(f"`D_PILOT=load-{MP.RUN}`", reg)
        self.assertIn(f"`max_tokens` {MP.CAP}", reg)
        out = OUTPUT.read_text(encoding="utf-8")
        self.assertIn(f"The registered design: {n} arms, one {n} x {n} Williams square, {n} blocks", out)

    def test_the_levels_are_the_scripts(self):
        reg = joined(registration_part())
        lv = MP.level
        self.assertIn(f"{lv(MP.PC_LEVEL)} % (Bonferroni over five depths)", reg)
        self.assertIn(f"for N = 1, 2 and 3, {lv(MP.HEAD_LEVEL)} % (Bonferroni over three depths)", reg)
        self.assertIn(f"one-sided {lv(MP.CHOICE_ONE_SIDED)} % upper bound below {MP.NEAR}", reg)
        self.assertIn("Bonferroni over the other four depths", reg)
        self.assertIn(f"against `spec-mtpe-n2-pr33778-mtp1207`, {lv(MP.CLAIM_LEVEL)} % (Bonferroni over three)",
                      reg)
        self.assertIn(f"`spec-mtpe-n2-pr33778` over `baseline-pr33778`, {lv(MP.SWITCH_LEVEL)} %", reg)
        self.assertEqual((len(MP.DEPTHS), len(MP.HEAD_DEPTHS), len(MP.CLAIM_DEPTHS)), (5, 3, 3))

    def test_depths_4_and_5_are_not_predicted(self):
        reg = joined(registration_part())
        out = OUTPUT.read_text(encoding="utf-8")
        self.assertIn("Depths 4 and 5 are not predicted (modelled:", reg)
        self.assertIn("Depths 4 and 5 against depth 2 are not predicted.", reg)
        self.assertIn("Depths 4 and 5 are not predicted (modelled:", out)
        for n in (4, 5):
            self.assertIn(f"| {n} (modelled) |", out)

    def test_every_run_name_seed_and_depth_list_is_the_scripts(self):
        # every occurrence, not one of them: a second copy left at an old value would read as right
        reg = joined(phase_m_section())
        runs = re.findall(r"`D_RUN=([^`]+)`", reg)
        pilots = re.findall(r"`D_PILOT=([^`]+)`", reg)
        seeds = re.findall(r"\bseed (2026\d{4})\b", reg)
        lists = re.findall(r"`--spec-draft-n-max` (\d(?:, \d)* or \d)", reg)
        want = ", ".join(map(str, MP.DEPTHS[2:-1])) + f" or {MP.DEPTHS[-1]}"
        self.assertGreaterEqual(min(len(runs), len(pilots), len(seeds), len(lists)), 2)
        self.assertEqual(set(runs), {MP.RUN})
        self.assertEqual(set(pilots), {f"load-{MP.RUN}"})
        self.assertEqual(set(seeds), {str(MP.SEED)})
        self.assertEqual(set(lists), {want})

    def test_the_known_negative_and_the_blocks_are_the_scripts(self):
        reg = joined(registration_part())
        words = {3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten"}
        self.assertIn(f"the {MP.level(MP.KN_LEVEL)} % interval must lie within {1 - MP.EQUIV:.2f} to "
                      f"{1 + MP.EQUIV:.2f}", reg)
        self.assertIn(f"{words[MP.MIN_BLOCKS]} of the {words[len(MP.ARMS)]} blocks in which both of its requests "
                      "counted", reg)

    def test_the_predictions_and_precision_are_the_outputs_word_for_word(self):
        # the set census passes a swap of two decimals; this does not
        out = OUTPUT.read_text(encoding="utf-8")
        listed = re.search(r"^## Predictions, as registered\n\n.*?\n\n(1\. .*?)\n\n", out, re.M | re.S).group(1)
        reg = registration_part()
        mine = re.search(r"^(1\. The known negative holds.*?)\n\nPrediction 1 may fail", reg, re.M | re.S).group(1)
        self.assertEqual(joined(mine), joined(listed))
        prec = re.search(r"^## Precision, as registered\n\n(.*)\n", out, re.M).group(1)
        self.assertIn(" " + joined(prec) + " ", " " + joined(reg) + " ")
        para = re.search(r"\*\*Size and precision\.\*\*.*?(?=\n\n)", reg, re.S).group(0)
        self.assertTrue(joined(para).endswith(joined(prec)))

    def test_the_section_is_the_scripts(self):
        # the registration, heading to its results, as `analysis/m_predictions.py --section` prints
        # it: an insertion, deletion, rewrap or word change anywhere in it fails here
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "m_predictions.py"), "--section"], cwd=ROOT,
                           capture_output=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        out = p.stdout.decode("utf-8")
        # bytes decoded, not read_text: universal newlines would read a CRLF line as LF
        text = (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")
        mine = text[text.index("\n## Phase M:") + 1:]
        # the registration, up to its results
        mine = mine[:mine.index("\n" + RESULTS)] if "\n" + RESULTS in mine else mine
        if mine != out:
            diff = "\n".join(difflib.unified_diff(out.splitlines(), mine.splitlines(), "the script's",
                                                  "PREREGISTRATION.md", lineterm="", n=1))
            self.fail("Phase M's section is not the script's:\n" + diff)

    def test_the_rules_are_the_outputs_word_for_word(self):
        # every paragraph and list item that states a rule, family, level, threshold, choice,
        # prediction, scoring, decision or next step is printed by the script, one per line, and must
        # be the registration's units in the same order, exactly: an edit, a deletion or an addition
        # inside them fails here
        out = OUTPUT.read_text(encoding="utf-8")
        part = re.search(r"^## The registration's rules, word for word\n\n.*?\n\n(.*?)(?=^## )", out,
                         re.M | re.S).group(1)
        rules = {n: u.split("\n") for n, u in re.findall(r"^### (.+?)\n\n(.*?)\n\n", part, re.M | re.S)}
        self.assertEqual(sorted(rules), sorted([
            "rules", "no verdict", "analysis", "known negative", "positive control", "head", "choice",
            "post's claim", "switch", "unsloth", "decision", "next", "predictions", "may fail", "scoring"]))
        units = registration_units()
        for name, want in rules.items():
            with self.subTest(rule=name):
                want = [joined(x) for x in want]
                starts = [k for k, u in enumerate(units) if u == want[0]]
                self.assertEqual(len(starts), 1, f"{name}: its first unit is in the registration {len(starts)} "
                                                  "times")
                self.assertEqual(units[starts[0]:starts[0] + len(want)], want)

    def test_the_old_revision_is_the_records_and_the_host_sections(self):
        r = json.loads(RECORD.read_text(encoding="utf-8"))
        host = section("Host and build")
        self.assertIn(f"`{r['old_rev']}`", host)
        self.assertIn(f"The old file is the registered one: revision {r['old_rev']},", joined(phase_m_section()))

    def test_the_provenance_is_the_one_registered(self):
        sha = hashlib.sha256(PROVENANCE.read_bytes()).hexdigest()
        self.assertIn(f"`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256 {sha})", joined(phase_m_section()))


# ---- the results ---------------------------------------------------------------------
def report() -> str:
    return REPORT.read_text(encoding="utf-8")


def report_facts(rep: str | None = None) -> dict:
    """The figures the results and the README quote, as the report prints them."""
    rep = report() if rep is None else rep
    f: dict = {}
    m = re.search(r"^# Phase M, \S+: (\d+) of (\d+) requests counted$", rep, re.M)
    f["counted"] = (int(m.group(1)), int(m.group(2)))
    f["crash_lines"] = re.findall(r"^- \S+ against \S+: (\d+) own crashes against the baseline's (\d+);.*: "
                                  r"(not failing|failing)$",
                                  rep[rep.index("### The crash rule"):rep.index("## The families")], re.M)
    f["xid"] = re.search(r"^Every Xid line in kernel\.log: (\d+)$", rep, re.M).group(1)
    m = re.search(r"rate ([0-9.]+) \(([0-9.]+) to ([0-9.]+), 90 %.*?; text holds \((\d+) prompts judged, (\d+) "
                  r"differing in every block\); (\w+)$", rep, re.M)
    f["kn"] = m.groups()
    fam = rep[rep.index("## The families"):rep.index("### The choice")]
    rows = []
    for r in fam.splitlines():
        c = r.split(" | ")
        if r.startswith("| ") and len(c) == 8 and c[4] != "ratio" and not c[4].startswith("-"):
            lo, hi = DECIMAL.findall(c[5])[:2]
            rows.append({"family": c[0][2:], "comparison": c[1], "ratio": c[4], "lo": lo, "hi": hi,
                         "level": re.search(r"\(([0-9.]+) %\)", c[5]).group(1), "verdict": c[7].rstrip(" |")})
    f["rows"] = rows
    by = {}
    for r in rows:
        d = [int(x) for x in re.findall(r"(?:-n|depth )(\d)", r["comparison"])]
        by[(r["family"], tuple(d))] = r
    f["by"] = by
    m = re.search(r"^- the reference: depth (\d); near it: (.*); chosen: depth (\d); the new file's setting: "
                  r"depth (\d)$", rep, re.M)
    f["reference"], f["chosen"], f["setting"] = int(m.group(1)), int(m.group(3)), int(m.group(4))
    f["near"] = [int(x) for x in re.findall(r"depth (\d)", m.group(2))]
    f["claim"] = re.search(r"^### The post's claim: (not settled|holds|fails)", rep, re.M).group(1)
    f["unsloth"] = re.search(r"position 1 ([-+][0-9.]+) \((\w+)\), position 2 ([-+][0-9.]+) \((\w+)\), position 3 "
                             r"([-+][0-9.]+) \((\w+)\)", rep).groups()
    acc = {}
    for m in re.finditer(r"^- (\S+): acceptance by draft position (.*) over (\d+) requests; tokens a step "
                         r"([0-9.]+), step cost ([0-9.]+)$", rep, re.M):
        acc[m.group(1)] = {"pos": re.findall(r"position \d ([0-9.]+)", m.group(2)), "tps": m.group(4),
                           "cost": m.group(5)}
    f["acc"] = acc
    f["old"] = dict(re.findall(r"^- (spec-mtpe-n\d-pr33778) against baseline-pr33778: ([0-9.]+) \(", rep, re.M))
    f["vs_h"] = re.findall(r"^- (\S+) against Phase H's run of it: ([0-9.]+) \(([0-9.]+) to ([0-9.]+), 95 %\)$",
                           rep, re.M)
    f["texts"] = re.findall(r"^- texts at depth (\d), \S+ against \S+: (\d+) of (\d+) pairs differ", rep, re.M)
    f["baseline_texts"] = re.search(r"^- the baselines' texts: (\d+) prompts judged, (\d+) short of \d+ blocks, "
                                    r"(\d+) differing in every block; differing in some blocks only: (.*)$", rep,
                                    re.M).groups()
    kinds = {}
    for m in re.finditer(r"^  - (\w+): (.*)$", rep, re.M):
        kinds[m.group(1)] = {
            **{("pos", int(n)): v for n, v in re.findall(
                r"positive control spec-mtpe-n(\d)-pr33778-mtp1207 against baseline-pr33778-mtp1207 ([0-9.]+)",
                m.group(2))},
            **{("claim", int(n)): v for n, v in re.findall(
                r"post's claim spec-mtpe-n(\d)-pr33778-mtp1207 against spec-mtpe-n2-pr33778-mtp1207 ([0-9.]+)",
                m.group(2))}}
    f["kinds"] = kinds
    pre = rep[rep.index("## Predictions"):rep.index("## Described")]
    f["predictions"] = [(m.group(1), m.group(2), m.group(3) or "")
                        for m in re.finditer(r"^- (\d)\. .*: (hit|miss|not scored)(?: \((.*)\))?$", pre, re.M)]
    dec = rep[rep.index("## Decision"):rep.index("## Predictions")]
    f["later"] = re.search(r"^- later phases: the (new|old) file, depth (\d); the setting applies to (.*)$", dec,
                           re.M).groups()
    f["depth1"] = re.search(r"^- the depth-1 settings: the (new|old) file, depth (\d)$", dec, re.M).groups()
    return f


def readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def readme_m_section(text: str) -> str:
    """The README's Phase M subsection: from its heading to the next heading of level 2 or 3."""
    start = text.index("\n" + README_HEADING)
    ends = [i for i in (text.find("\n## ", start + 1), text.find("\n### ", start + 1)) if i > 0]
    return text[start:min(ends)]


def readme_m_bullet(text: str) -> str:
    """The bullet of "What it found" that links Phase M's subsection."""
    found = text[text.index("\n## What it found"):text.index("\n## Phases")]
    got = [b for b in found.split("\n- ") if README_ANCHOR in b]
    assert len(got) == 1, got
    return got[0]


def readme_m_row(text: str) -> str:
    """Phase M's row of the table of phases."""
    got = [x for x in text.splitlines() if x.startswith(f"| [M]{README_ANCHOR} |")]
    assert len(got) == 1, got
    return got[0]


def no_digit_commas(s: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3})", "", s)


def square_times() -> dict:
    """The run's times as its files record them: the driver's start (the directory's name), the
    square's start (env.txt), its end (sq1/RUN_COMPLETE.json) and RUN_COMPLETE."""
    from datetime import datetime
    env = (RUN / "env.txt").read_text(encoding="utf-8")
    start = datetime.fromisoformat(re.search(r"^date: (\S+)$", env, re.M).group(1))
    done = json.loads((RUN / "sq1" / "RUN_COMPLETE.json").read_text(encoding="utf-8"))["completed_at"]
    end = datetime.strptime(done, "%Y-%m-%dT%H:%M:%S%z")
    rc = datetime.fromisoformat((RUN / "RUN_COMPLETE").read_text(encoding="utf-8").strip())
    driver = datetime.strptime(RUN.name.split("_", 1)[1], "%Y%m%d_%H%M%S")
    secs = int((end - start).total_seconds())
    return {"driver": driver, "start": start, "end": end, "rc": rc, "secs": secs, "hours": f"{secs / 3600:.1f}"}


def piece_prompts() -> set[str]:
    """Phase H's prompts processed in a piece of 150 to 340 tokens (analysis/h_prompts_pieces.md)."""
    tags = set()
    for m in re.finditer(r"^\| (\S+) \| \d+ \| ([0-9, ]+) \|$", PIECES.read_text(encoding="utf-8"), re.M):
        if any(150 <= int(x) <= 340 for x in m.group(2).split(", ")):
            tags.add(m.group(1))
    return tags


def predicted_ratio_1() -> str:
    """The registration's depth-1 prediction (prediction 3), read where analysis/m_report.py reads it."""
    return re.search(r"point estimates rounded to two decimals: depth 1 ([0-9.]+),",
                     joined(registration_part())).group(1)


class TheResults(unittest.TestCase):
    """Phase M's results in PREREGISTRATION.md, held to the run's committed report."""

    def test_the_committed_report_is_the_scripts(self):
        # bytes on both sides, and the chain's copy, written as the run ended, is the same file
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "m_report.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=600,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        # the one line a later runner adds: the report notes that the runner in this tree is not the one
        # that ran (Phase I's revision changed it after the run), exactly once and only then; every other
        # byte is the committed report's
        out = p.stdout
        note = b"- the runner that ran is not byte-identical to bench/retest_runner.py in this tree\n"
        ran = json.loads((RUN / "sq1" / "manifest.json").read_text())["runner_sha256"]
        if ran != hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest():
            self.assertEqual(out.count(note), 1)
            self.assertTrue(out.startswith(REPORT.read_bytes().split(b"\n", 1)[0] + b"\n" + note))
            out = out.replace(note, b"", 1)
        else:
            self.assertNotIn(note, out)
        self.assertEqual(out, REPORT.read_bytes())
        self.assertEqual(CHAIN_REPORT.read_bytes(), REPORT.read_bytes())

    def test_a_run_whose_runner_is_this_trees_has_no_note(self):
        """The run's records with its manifest's runner_sha256 set to this tree's runner: the report is the
        committed one byte for byte, and notes nothing about the runner."""
        import os
        import shutil
        import tempfile
        top = Path(tempfile.mkdtemp(prefix="qwen4-mrun-"))
        try:
            d = top / RUN.name
            d.mkdir()
            for x in RUN.iterdir():
                if x.name != "sq1":
                    os.symlink(x, d / x.name)
            (d / "sq1").mkdir()
            for x in (RUN / "sq1").iterdir():
                if x.name != "manifest.json":
                    os.symlink(x, d / "sq1" / x.name)
            man = json.loads((RUN / "sq1" / "manifest.json").read_text())
            man["runner_sha256"] = hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()
            (d / "sq1" / "manifest.json").write_text(json.dumps(man))
            p = subprocess.run([sys.executable, str(ROOT / "analysis" / "m_report.py"), str(d)], cwd=ROOT,
                               capture_output=True, timeout=600,
                               env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
            self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
            self.assertNotIn(b"the runner that ran is not byte-identical", p.stdout)
            self.assertEqual(p.stdout, REPORT.read_bytes())
        finally:
            shutil.rmtree(top, ignore_errors=True)

    def test_the_two_parts_are_the_whole_section(self):
        self.assertTrue(results_part().startswith("\n" + RESULTS))
        self.assertEqual(registration_part() + results_part(), phase_m_section())
        self.assertEqual(results_part().count(RESULTS), 1)

    def test_every_decimal_in_phase_ms_results_is_one_the_report_prints_or_the_registration_states(self):
        # the square's length in hours is derived from the run's files (test_the_squares_times_are_the_runs)
        res = joined(results_part())
        tm = square_times()
        derived = f"({tm['secs']:,} s, or {tm['hours']} h,"
        self.assertIn(derived, res)
        known = set(DECIMAL.findall(report())) | set(DECIMAL.findall(registration_part()))
        missing = sorted(set(DECIMAL.findall(res.replace(derived, ""))) - known)
        self.assertEqual(missing, [])

    def test_the_squares_times_are_the_runs(self):
        tm = square_times()
        res = joined(results_part())
        cost = re.search(r"\*\*Cost\.\*\* [0-9,]+ requests: ([0-9.]+) to ([0-9.]+) h before",
                         joined(registration_part()))
        self.assertIn(f"The driver started at {tm['driver']:%H:%M} on {tm['driver']:%Y-%m-%d}, the square ran from "
                      f"{tm['start']:%H:%M:%S} to {tm['end']:%H:%M:%S} the next day ({tm['secs']:,} s, or "
                      f"{tm['hours']} h, against the {cost.group(1)} to {cost.group(2)} h of \"Cost\",", res)
        self.assertEqual((tm["end"] - tm["start"]).days, 0)
        self.assertEqual((tm["end"].date() - tm["start"].date()).days, 1)
        self.assertIn(f"the driver wrote `RUN_COMPLETE` at {tm['rc']:%H:%M:%S}.", res)
        self.assertIn(f"Run `results/{RUN.name}`, on main at ", res)
        self.assertIn(f"after the load pilot `results/pilot/{PILOT.name}` on the same commit", res)
        self.assertTrue((RUN / "m_control_check.txt").read_text(encoding="utf-8").startswith("pass "))
        self.assertIn(f"Report: `analysis/{REPORT.name}`", res)

    def test_the_results_tables_are_the_reports_row_by_row(self):
        # membership in the report's decimals does not catch a figure moved to another row
        f = report_facts()
        res = results_part()
        tab = res[res.index("**The families**"):res.index("The known negative held")]
        got = []
        for r in tab.splitlines():
            c = r.split(" | ")
            if r.startswith("| ") and len(c) == 5 and c[2] != "ratio" and not c[2].startswith("-"):
                got.append((c[0][2:], [int(x) for x in re.findall(r"(?:-n|depth )(\d)", c[1])], c[2],
                            DECIMAL.findall(c[3]), c[4].rstrip(" |").split(";")[0]))
        want = [("known negative", [], f["kn"][0], [f["kn"][1], f["kn"][2]], "within 0.99 to 1.01")]
        want += [(r["family"], [int(x) for x in re.findall(r"(?:-n|depth )(\d)", r["comparison"])], r["ratio"],
                  [r["lo"], r["hi"]], r["verdict"].split(";")[0]) for r in f["rows"]]
        self.assertEqual(len(want), 17)
        self.assertEqual(got, want)
        self.assertIn("| within 0.99 to 1.01; text holds |", tab)
        self.assertEqual(f["kn"][5], "holds")
        # the head at depth 1 blocks the move in the report, and in the table
        self.assertIn("blocks the depth-1 move", f["by"][("head", (1,))]["verdict"])
        self.assertIn("| slower; blocks the depth-1 move |", tab)
        ptab = res[res.index("**Predictions.**"):res.index("Prediction 3 missed at depth 1 alone")]
        got_p = [(m.group(1), m.group(2), no_digit_commas(m.group(3) or ""))
                 for m in re.finditer(r"^\| (\d)\. .* \| (hit|miss|not scored)(?:: (.*))? \|$", ptab, re.M)]
        self.assertEqual(len(f["predictions"]), 10)
        self.assertEqual(got_p, f["predictions"])

    def test_the_levels_are_the_reports(self):
        f = report_facts()
        lv = {r["family"]: r["level"] for r in f["rows"]}
        res = joined(results_part())
        self.assertIn(f"90 % interval for the known negative, {lv['positive control'][:-3]} % for the positive "
                      f"control, {lv['head']} % for the head and the post's claim, {lv['choice']} % for the choice, "
                      f"whose upper end is the registered one-sided 98.75 % bound, and {lv['switch'][:-3]} % for "
                      "the switch", res)
        self.assertEqual(lv["head"], lv["post's claim"])
        self.assertEqual((lv["positive control"][-3:], lv["switch"][-3:]), (".00", ".00"))

    def test_the_results_sentences_are_the_reports(self):
        f = report_facts()
        res = joined(results_part())
        acc = f["acc"]
        o = {n: acc[f"spec-mtpe-n{n}-pr33778"] for n in (1, 2, 3)}
        n_ = {n: acc[f"spec-mtpe-n{n}-pr33778-mtp1207"] for n in (1, 2, 3, 4, 5)}
        k = f["kinds"]
        self.assertIn(f"{f['counted'][0]:,} of {f['counted'][1]:,} requests counted", res)
        self.assertEqual(f["counted"], (10000, 10000))
        self.assertEqual({(a, b, v) for a, b, v in f["crash_lines"]}, {("0", "0", "not failing")})
        self.assertEqual(len(f["crash_lines"]), 8)
        self.assertEqual(f["xid"], "0")
        self.assertIn(f"At depth 1, {n_[1]['pos'][0]} against the old head's {o[1]['pos'][0]}; at depth 2, "
                      f"{n_[2]['pos'][0]} and {n_[2]['pos'][1]} against {o[2]['pos'][0]} and {o[2]['pos'][1]}; at "
                      f"depth 3, {n_[3]['pos'][0]}, {n_[3]['pos'][1]} and {n_[3]['pos'][2]} against "
                      f"{o[3]['pos'][0]}, {o[3]['pos'][1]} and {o[3]['pos'][2]}.", res)
        self.assertIn("tokens a step were " + ", ".join(n_[d]["tps"] for d in (1, 2, 3, 4)) + f" and {n_[5]['tps']} "
                      f"at depths 1 to 5; on the old file, {o[1]['tps']}, {o[2]['tps']} and {o[3]['tps']} at depths "
                      "1 to 3.", res)
        self.assertIn(f"were {o[1]['cost']} and {n_[1]['cost']} at depth 1, {o[2]['cost']} and {n_[2]['cost']} at "
                      f"depth 2, and {o[3]['cost']} and {n_[3]['cost']} at depth 3.", res)
        self.assertIn(f"The old file's MTP arms ran at {f['old']['spec-mtpe-n1-pr33778']}, "
                      f"{f['old']['spec-mtpe-n2-pr33778']} and {f['old']['spec-mtpe-n3-pr33778']} of its baseline",
                      res)
        h = {a: x for a, x, _, _ in f["vs_h"]}
        self.assertIn(f"{h['baseline-pr33778']} for the baseline, {h['spec-mtpe-n1-pr33778']} at depth 1 and "
                      f"{h['spec-mtpe-n2-pr33778']} at depth 2, each 95 % interval containing 1", res)
        self.assertTrue(all(float(lo) <= 1 <= float(hi) for _, _, lo, hi in f["vs_h"]))
        self.assertIn(f"from {k['code'][('pos', 1)]} and {k['math'][('pos', 1)]} at depth 1 to "
                      f"{k['code'][('pos', 5)]} and {k['math'][('pos', 5)]} at depth 5; on brainstorming, creative "
                      f"writing and general questions it was highest at depth 2, {k['brainstorming'][('pos', 2)]}, "
                      f"{k['creative_writing'][('pos', 2)]} and {k['general_qa'][('pos', 2)]}, and fell to "
                      f"{k['brainstorming'][('pos', 5)]}, {k['creative_writing'][('pos', 5)]} and "
                      f"{k['general_qa'][('pos', 5)]} at depth 5.", res)
        d1 = re.search(r"depth 1 ([0-9.]+)", dict((n, r) for n, _, r in f["predictions"])["3"]).group(1)
        self.assertIn(f"Prediction 3 missed at depth 1 alone: its ratio, "
                      f"{f['by'][('positive control', (1,))]['ratio']}, rounds to {d1}, below the "
                      f"{predicted_ratio_1()} predicted", res)

    def test_the_directions_the_results_and_the_readme_state_are_the_reports(self):
        f = report_facts()
        acc, k = f["acc"], f["kinds"]
        for d in (1, 2, 3):
            o, n = acc[f"spec-mtpe-n{d}-pr33778"]["pos"], acc[f"spec-mtpe-n{d}-pr33778-mtp1207"]["pos"]
            self.assertLess(float(n[0]), float(o[0]), d)
            for j in range(1, d):
                self.assertGreater(float(n[j]), float(o[j]), (d, j))
        for kind in ("code", "math"):
            v = [float(k[kind][("pos", d)]) for d in range(1, 6)]
            self.assertEqual(v, sorted(v), kind)
            self.assertEqual(len(set(v)), 5, kind)
        for kind in ("brainstorming", "creative_writing", "general_qa"):
            v = [float(k[kind][("pos", d)]) for d in range(1, 6)]
            self.assertEqual(max(v), v[1], kind)
            self.assertEqual(v[1:], sorted(v[1:], reverse=True), kind)
        # the old file's own baseline and both texts: the same text for every prompt in every block
        self.assertEqual(f["baseline_texts"], ("100", "0", "0", "none"))
        self.assertEqual([(a, b) for _, a, b in f["texts"]], [("0", "1000")] * 3)
        # the account held at each position; the claim is not settled, depth 2 not the highest estimate
        self.assertEqual(f["unsloth"][1::2], ("holds", "holds", "holds"))
        self.assertEqual(f["claim"], "not settled")
        self.assertNotEqual(f["reference"], 2)
        self.assertEqual([f["by"][("post's claim", (n, 2))]["verdict"] for n in (3, 4, 5)],
                         ["not shown either way"] * 3)
        # the choice: depth 1 more than 2 % slower, the others near, the smallest near chosen
        self.assertEqual(f["near"], [2, 3, 4, 5])
        self.assertEqual((f["chosen"], f["setting"]), (2, 2))
        self.assertLess(float(f["by"][("choice", (1, 3))]["hi"]), 0.98)
        self.assertGreaterEqual(float(f["by"][("choice", (2, 3))]["hi"]), 0.98)

    def test_the_17_prompts_and_the_pilots_requests_are_the_runs(self):
        tags = piece_prompts()
        self.assertEqual(len(tags), 17)
        self.assertIn(f"{len(tags)} are processed in a piece of 150 to 340 tokens",
                      PIECES.read_text(encoding="utf-8"))
        n = 0
        for rec in sorted((RUN / "sq1").glob("*__rep*.json")):
            r = json.loads(rec.read_text(encoding="utf-8"))
            n += sum(1 for row in r["rows"] if row.get("tag") in tags)
        self.assertEqual(n, 1700)
        res, text = joined(results_part()), joined(readme())
        xid = joined((ROOT / "docs" / "xid_findings.md").read_text(encoding="utf-8"))
        self.assertIn(f"The {len(tags)} prompts processed in a piece of 150 to 340 tokens were answered in all "
                      f"{n:,} of their requests.", res)
        self.assertIn(f"10,000 requests, {n:,} of them on those {len(tags)} prompts", text)
        self.assertIn(f"The {len(tags)} prompts processed in a piece of 150 to 340 tokens had {n:,} requests in "
                      "the run, all answered.", xid)
        pilot = json.loads((PILOT / "m_control.json").read_text(encoding="utf-8"))["counts"]
        self.assertEqual({len(c["crashes"]) for c in pilot.values()}, {0})
        self.assertIn(f"load pilot ({sum(c['answered'] for c in pilot.values())} requests) or its run "
                      f"({report_facts()['counted'][0]:,} requests)", xid)
        for d in (RUN, PILOT):
            self.assertEqual((d / "kernel.log").read_text(encoding="utf-8").strip(), "-- No entries --")


class TheReadme(unittest.TestCase):
    """The README's Phase M parts: its subsection, its bullet and its row, held to the report."""

    def test_every_decimal_in_the_readmes_phase_m_parts_is_one_the_report_prints_or_the_registration_states(self):
        text = readme()
        parts = joined(" ".join((readme_m_section(text), readme_m_bullet(text), readme_m_row(text))))
        f = report_facts()
        # the one derived figure: the head at depth 1 as a per cent slower
        pct = f"{f['by'][('head', (1,))]['ratio']} of the old head's rate, " \
              f"{(1 - float(f['by'][('head', (1,))]['ratio'])) * 100:.1f} % slower"
        self.assertIn(pct, parts)
        known = set(DECIMAL.findall(report())) | set(DECIMAL.findall(registration_part()))
        # and the figures analysis/disclosures.py computes from the runs for the section
        missing = sorted(set(DECIMAL.findall(parts.replace(pct, ""))) - known - set(DECIMAL.findall(DS.lent())))
        self.assertEqual(missing, [])

    def test_the_readme_section_stops_at_the_next_subsection(self):
        t = f"x\n### H: h\n\nh\n{README_HEADING}\n\nin M\n### N: n\n\nin N\n## Next\n\nlast\n"
        self.assertEqual(readme_m_section(t), f"\n{README_HEADING}\n\nin M")
        self.assertEqual(readme_m_section(t.replace("### N: n\n\nin N\n", "")), f"\n{README_HEADING}\n\nin M")

    def test_the_readme_table_is_the_reports(self):
        f = report_facts()
        acc = f["acc"]
        sec = readme_m_section(readme())
        rows = [x for x in sec.splitlines() if re.match(r"^\| \d \|", x)]
        want = []
        for d in range(1, 6):
            old = f"spec-mtpe-n{d}-pr33778"
            h = f["by"].get(("head", (d,)))
            want.append(" | ".join([
                f"| {d}", f["old"].get(old, "not run"), f["by"][("positive control", (d,))]["ratio"],
                f"{h['ratio']} ({h['lo']} to {h['hi']})" if h else "not run",
                acc[old]["tps"] if old in acc else "not run", acc[f"spec-mtpe-n{d}-pr33778-mtp1207"]["tps"]]) + " |")
        self.assertEqual(rows, want)
        self.assertIn(f"| new head against old ({f['by'][('head', (1,))]['level']} %) |", sec)
        # each new depth faster and eligible: the 99 % lower bound above 1.01
        self.assertEqual({f["by"][("positive control", (d,))]["verdict"] for d in range(1, 6)},
                         {"faster; eligible"})
        self.assertIn(f"faster than no speculation, its {f['by'][('positive control', (1,))]['level'][:-3]} % "
                      "interval above 1.01", joined(sec))


class TheTexts(unittest.TestCase):
    """analysis/m_results.py prints every part of the documents that states Phase M's results; each
    committed part is that text byte for byte, in its place, and no other part names Phase M."""

    @classmethod
    def setUpClass(cls):
        # analysis/m_results.py's checks stop it with SystemExit, which unittest does not catch in a class's setup: it
        # would end the whole run, every later module unrun; it is kept here and fails each test instead
        try:
            cls.t, cls.stopped = MR.texts(RUN), None
        except SystemExit as e:
            cls.t, cls.stopped = {}, str(e)

    def setUp(self):
        self.assertIsNone(self.stopped, self.stopped)

    def test_the_script_runs_and_prints_each_text(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "m_results.py"), str(RUN.relative_to(ROOT))],
                           cwd=ROOT, capture_output=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        out = p.stdout.decode("utf-8")
        self.assertEqual(out, "".join(f"<!-- {k} -->\n{v}\n\n" for k, v in self.t.items()))

    def test_the_results_subsection_is_the_scripts(self):
        # bytes decoded, not read_text: universal newlines would read a CRLF line as LF
        text = (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")
        # up to Phase J's section, which follows Phase M's; a heading missing fails here, not as an error
        i, j = text.find("\n" + RESULTS), text.find("\n## Phase J:")
        self.assertTrue(0 <= i < j, (i, j))
        mine = text[i:j]
        self.assertEqual(mine, "\n" + self.t["PREREGISTRATION.md, the results"] + "\n")

    def test_the_readme_section_is_the_scripts(self):
        text = (ROOT / "README.md").read_bytes().decode("utf-8")
        self.assertEqual(readme_m_section(text), "\n" + self.t["README.md, the Phase M section"] + "\n")
        # the load pilot ran before the revision, so only measured Phase I data came after it
        self.assertIn("revised, before any measured Phase I data, to run on the new file",
                      " ".join(self.t["README.md, the Phase M section"].split()))

    def test_every_other_readme_part_is_the_scripts_once(self):
        # whole, not inside a longer one: a paragraph stands between blank lines, a bullet ends where
        # the next bullet or a blank line starts, and a table row is its own line; so a line joined
        # before or after a part, in the same paragraph or bullet, fails here
        text = (ROOT / "README.md").read_bytes().decode("utf-8")
        kinds = {"paragraph": 0, "bullet": 0, "row": 0}
        for name, block in self.t.items():
            if not name.startswith("README.md, ") or name == "README.md, the Phase M section":
                continue
            with self.subTest(part=name):
                if block.startswith("| "):
                    kinds["row"] += 1
                    self.assertEqual(text.count("\n" + block + "\n"), 1)
                elif block.startswith("- "):
                    kinds["bullet"] += 1
                    self.assertEqual(len(re.findall(r"\n" + re.escape(block) + r"\n(?:- |\n)", text)), 1)
                else:
                    kinds["paragraph"] += 1
                    self.assertEqual(text.count("\n\n" + block + "\n\n"), 1)
        # the parts that list Phase M with Phases I and J are analysis/j_results.py's (tests/test_j_results.py)
        self.assertEqual(kinds, {"paragraph": 0, "bullet": 2, "row": 2})

    def test_the_xid_paragraph_is_the_scripts(self):
        # a paragraph of its own, followed by a later phase's or at the end
        text = (ROOT / "docs" / "xid_findings.md").read_bytes().decode("utf-8")
        block = self.t["docs/xid_findings.md, Phase M"]
        self.assertEqual(text.count("\n\n" + block + "\n"), 1)
        self.assertTrue("\n\n" + block + "\n\n" in text or text.endswith("\n\n" + block + "\n"))
        self.assertEqual(text.count("Phase M"), block.count("Phase M"))

    def test_no_other_readme_part_names_phase_m(self):
        # what the script does not print cannot name Phase M, its file or its figures: a sentence
        # added outside the printed parts fails here. Phase I's section, which compares with Phase M, is
        # analysis/i_results.py's, and the parts that list Phase M with Phases I and J, and Phase J's,
        # which compare with Phase M, are analysis/j_results.py's, each held to its script byte for byte
        # by tests/test_i_results.py and tests/test_j_results.py; Phase N's parts, which name Qwen4's file and
        # its MTP layer, are analysis/n_results.py's, held by tests/test_n_results.py, and Phase P's, which name its
        # file, analysis/p_results.py's, held by tests/test_p_results.py
        text = (ROOT / "README.md").read_bytes().decode("utf-8")
        for block in (list(self.t.values()) + list(IR.texts(ROOT / "results" / "i1_20261212_075103").values())
                      + list(JRS.texts(ROOT / "results" / "j1_20261213_055404").values())
                      + list(KRS.texts(ROOT / "results" / "k1_20261214_155230").values())
                      + list(NRS.texts(ROOT / "results" / "n1_20261216_103002").values())
                      + list(PRS.printed(ROOT / "results" / "p1_20261218_092059").values())
                      + list(DS.texts().values()) + list(SUM.texts().values()) + list(RRS.texts().values())
                      + [(ROOT / "analysis" / "h_more_h1_20261209_021336.md").read_text(encoding="utf-8")
                         .split("## Text for README.md, Phase H section")[1].strip("\n")]):
            text = text.replace("\n" + block + "\n", "\n\n")
        for marker in ("Phase M", " and M", "[M](", "mtp1207", "MTP weights", "MTP layer", "9bf17588",
                       "10,000", "2026-12-11", "m1_2026", "new head", "old head", "new file", "new weights"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, text)

    def test_the_section_and_the_results_are_whole(self):
        # each printed part starts and ends where its neighbours do: no paragraph of the section, the
        # results or the README is left outside the parts compared
        res = results_part()
        self.assertTrue(res.endswith("\n\n") and not res.endswith("\n\n\n"))
        sec = readme_m_section(readme())
        self.assertTrue(sec.startswith("\n" + README_HEADING + "\n"))
        after = readme()[readme().index(sec) + len(sec):]
        self.assertTrue(after.startswith("\n" + IR.README_HEADING + "\n"))


class TheTextsRefuse(unittest.TestCase):
    """analysis/m_results.py stops, and prints nothing, when the report's figures do not fit its
    words: each direction, order and verdict word it prints is checked."""

    def refused(self, old: str, new: str, why: str) -> None:
        rep = report()
        self.assertEqual(rep.count(old), 1, old)
        with self.assertRaises(SystemExit) as e:
            MR.texts(RUN, rep.replace(old, new))
        self.assertIn(why, str(e.exception))

    def test_the_drafter_is_the_one_d1_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "results" / "d1_20261206_191559"
            run.mkdir(parents=True)
            (Path(d) / "bench").mkdir()
            (Path(d) / "bench" / "fetch_drafter.sh").write_text(
                "REPO=a/b\nREV=0123456789\nFILE=f.gguf\nSHA256=ab\n", encoding="utf-8")
            (run / "env.txt").write_text("ab  f.gguf\n", encoding="utf-8")
            with mock.patch.object(MR, "ROOT", Path(d)):
                self.assertEqual(MR.drafter()["FILE"], "f.gguf")
                (run / "env.txt").write_text("cd  f.gguf\n", encoding="utf-8")
                with self.assertRaises(SystemExit) as e:
                    MR.drafter()
        self.assertIn("D1's drafter", str(e.exception))

    def test_phases_n_and_p_on_another_build(self):
        for ph in ("P", "R"):
            sb = dict(MR.DS.server_builds())
            sb[ph] = {"pr33778"}
            with self.subTest(phase=ph), mock.patch.object(MR.DS, "server_builds", lambda: sb):
                with self.assertRaises(SystemExit) as e:
                    MR.texts(RUN)
                # the sentence on the later phases' build in the section stops first
                self.assertIn("Phases N, P and R are not on a build that holds #33778", str(e.exception))

    def test_33702_not_in_phase_ns_build(self):
        rec = json.loads(json.dumps(MR.DS.upstream()))
        rec["items"]["33702"]["in"]["4897f0762"] = False
        with mock.patch.object(MR.DS, "upstream", lambda: rec):
            with self.assertRaises(SystemExit) as e:
                MR.texts(RUN)
        self.assertIn("the builds by phase", str(e.exception))

    def test_the_head_at_depth_1_not_shown_slower(self):
        self.refused("| 47.8 | slower; r 0.0001, k 1.0003; blocks the depth-1 move |",
                     "| 47.8 | not shown either way; r 0.0001, k 1.0003 |", "the head at depth 1 is not shown slower")

    def test_the_head_at_depth_3_not_faster(self):
        self.refused("| head | depth 3 | 100 | 10 | 1.1157 |", "| head | depth 3 | 100 | 10 | 0.9157 |",
                     "head at depth 3")

    def test_the_posts_claim_settled(self):
        self.refused("### The post's claim: not settled", "### The post's claim: fails", "the post's claim")

    def test_a_claim_row_with_a_verdict(self):
        self.refused("| 100.3 | not shown either way |", "| 100.3 | slower |", "the post's claim")

    def test_a_choice_row_with_another_verdict(self):
        self.refused("| 99.9 | near |", "| 99.9 | more than 2 % slower |", "the choice's verdicts")

    def test_code_not_rising_at_every_depth(self):
        self.refused("against baseline-pr33778-mtp1207 1.8880;", "against baseline-pr33778-mtp1207 1.9880;",
                     "code does not rise at every depth")

    def test_a_chat_kind_not_highest_at_depth_2(self):
        self.refused("against baseline-pr33778-mtp1207 1.2287;", "against baseline-pr33778-mtp1207 1.2787;",
                     "brainstorming is not highest at depth 2")

    def test_the_first_position_accepted_more_often(self):
        self.refused("acceptance by draft position position 1 0.776,", "acceptance by draft position position 1 0.876,",
                     "acceptance by position at depth 3")

    def test_unsloths_account_failing(self):
        self.refused("position 1 -0.028 (holds)", "position 1 -0.028 (fails)", "unsloth's account")

    def test_a_prediction_scored_otherwise(self):
        self.refused("depth 3 is shown faster than depth 2: miss", "depth 3 is shown faster than depth 2: hit",
                     "the predictions scored")

    def test_the_known_negative_failing(self):
        self.refused("0 differing in every block); holds", "0 differing in every block); rate fails",
                     "the known negative did not hold")

    def test_the_depth_1_settings_on_the_new_file(self):
        self.refused("- the depth-1 settings: the old file, depth 1", "- the depth-1 settings: the new file, depth 1",
                     "the decision")

    def test_phase_hs_run_outside_the_interval(self):
        self.refused("against Phase H's run of it: 0.9994 (0.9983 to 1.0005, 95 %)",
                     "against Phase H's run of it: 0.9994 (0.9983 to 0.9995, 95 %)", "against Phase H")

    def test_a_crash(self):
        self.refused("- spec-mtpe-n3-pr33778 against baseline-pr33778: 0 own crashes",
                     "- spec-mtpe-n3-pr33778 against baseline-pr33778: 1 own crashes", "an arm crashed")

    def test_a_wrapped_line_that_reads_as_a_list(self):
        with self.assertRaises(SystemExit) as e:
            MR.para("x " * 39 + "1. y")
        self.assertIn("a wrapped line reads as Markdown", str(e.exception))
        self.assertEqual(MR.para("x " * 39 + "#33778 y").split("\n")[1], "#33778 y")


if __name__ == "__main__":
    unittest.main()
