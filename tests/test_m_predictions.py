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
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import m_predictions as MP  # noqa: E402

OUTPUT = ROOT / "analysis" / "m_predictions_output.md"
PROVENANCE = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
RECORD = ROOT / "docs" / "weights" / "UD-IQ4_XS-mtp1207.mtp_verify.json"
NEW_FILE = "models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
RESULTS = "### Phase M results, "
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


if __name__ == "__main__":
    unittest.main()
