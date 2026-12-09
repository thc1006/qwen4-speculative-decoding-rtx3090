"""Phase K's planning figures (analysis/k_predictions.py) and what the
registration quotes from them.

The script's output is committed as analysis/k_predictions_output.md; these
tests run it again and compare, check each of its guards in every arm, limit,
round or kind it covers, and hold Phase K's section of PREREGISTRATION.md to
the rules Phase H's and Phase I's are held to: every decimal in the
registration, before its results, is one the output prints; every commit, tree
or sha256 in the section is one a committed file holds or hashes to; the parts
a driver reads (the prompt file's and the record's sha256, the hang's
sentence) stand once each. One rule is Phase K's own: since the word "limit"
runs through the section, no sentence in it pairs a limit with a number of
seconds, which keeps bench/run_d.sh's check of a section's addenda from
reading a power limit as a request limit.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import k_predictions as KP  # noqa: E402

OUTPUT = ROOT / "analysis" / "k_predictions_output.md"
PROVENANCE = ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt"
PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
RESULTS = "### Phase K results, "
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
# bench/run_d.sh's check of a section's addenda (`### ` parts), as it reads Phase H's
ADDENDUM = re.compile(r"limit[^.]*[0-9]+ s\b|[0-9]+ s\b[^.]*limit|a hang: [0-9]|unanswered within [0-9]", re.I)


def phase_k_section(text: str | None = None) -> str:
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8") if text is None else text
    m = re.search(r"^## Phase K:.*?(?=^## |\Z)", text, re.M | re.S)
    assert m, "PREREGISTRATION.md has no `## Phase K:` section"
    return m.group(0)


def registration_part() -> str:
    """Phase K's section before its results."""
    s = phase_k_section()
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def joined(text: str) -> str:
    """The text's lines joined, as bench/run_d.sh joins a section."""
    return " ".join(text.split())


def sentences(text: str) -> list[str]:
    """The joined text cut at each full stop that ends a sentence: one followed by a space
    or the end. A decimal point or a file name's dot does not cut it."""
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


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "k_predictions.py")], cwd=ROOT,
                           capture_output=True, text=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, OUTPUT.read_text(encoding="utf-8"))

    def test_it_refuses_results_git_does_not_track(self):
        # each run it reads, in turn
        for run, fn in ((KP.RUN_H, KP.load_h1), (KP.RUN_L1, KP.l1_power), (KP.PROBE, KP.probe_kept)):
            with self.subTest(run=run), mock.patch.object(
                    KP, "untracked_or_modified", lambda rel, run=run: [f"{rel}/extra.json"] if rel == run else []):
                stops(self, fn, "tracked results only")

    def doctor(self, edit):
        """H.table with `edit` applied to a copy of its rows."""
        real = KP.H.table

        def doctored(attempts, *a, **k):
            tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
            edit(tab)
            return tab
        return mock.patch.object(KP.H, "table", doctored)

    def tags(self, arm: str) -> dict:
        """A prompt of the subset and one outside it, each at the cap and below it where there is one."""
        rows, _, order, _, kind, _ = KP.load_h1()
        sub = KP.subset(order, kind, 3)
        out = {}
        for where, ps in (("in the subset", sub), ("outside it", [t for t in order if t not in sub])):
            at = [t for t in ps if rows[(arm, 0, t)]["predicted_n"] == KP.CAP]
            below = [t for t in ps if rows[(arm, 0, t)]["predicted_n"] < KP.CAP]
            for cut, xs in (("at the cap", at), ("below it", below)):
                if xs:
                    out[f"{where}, {cut}"] = xs[len(xs) // 2]
        return out

    def test_a_missing_request_stops_it(self):
        for arm in KP.ARMS:
            for where, tag in self.tags(arm).items():
                for blk in (0, 3, 5):
                    with self.subTest(arm=arm, where=where, block=blk), \
                            self.doctor(lambda tab: tab.pop((arm, blk, tag))):
                        stops(self, KP.load_h1, "counted")

    def test_a_block_missing_from_every_arm_stops_it(self):
        for blk in (0, 3, 5):
            def drop(tab, blk=blk):
                for key in [k for k in tab if k[1] == blk]:
                    del tab[key]
            with self.subTest(block=blk), self.doctor(drop):
                stops(self, KP.load_h1, "counted")

    def test_a_length_that_differs_between_blocks_stops_it(self):
        for arm in KP.ARMS:
            for where, tag in self.tags(arm).items():
                for blk in (0, 3, 5):
                    with self.subTest(arm=arm, where=where, block=blk), \
                            self.doctor(lambda tab: tab[(arm, blk, tag)]["row"].update(
                                predicted_n=tab[(arm, blk, tag)]["row"]["predicted_n"] - 7)):
                        stops(self, KP.load_h1, "differs between blocks")

    def test_a_prompt_left_out_stops_it(self):
        for arm in KP.ARMS:
            for where, tag in self.tags(arm).items():
                for change in ({"predicted_n": 10, "finish_reason": "stop"}, {"finish_reason": "abort"}):
                    with self.subTest(arm=arm, where=where, change=change), \
                            self.doctor(lambda tab: tab[(arm, 1, tag)]["row"].update(change)):
                        stops(self, KP.load_h1, "left out")

    def test_a_probe_without_a_summary_row_stops_it(self):
        # each condition's summary row in turn missing from the counter probe's output
        real = KP.Path.read_text
        for c in KP.PROBE_CONDITIONS:
            def read_text(path, *a, c=c, **k):
                text = real(path, *a, **k)
                if path.name != Path(KP.PROBE).name:
                    return text
                return "".join(x for x in text.splitlines(keepends=True) if not x.startswith(f"| {c} | "))
            with self.subTest(condition=c), mock.patch.object(KP.Path, "read_text", read_text):
                stops(self, KP.probe_kept, "no summary row")

    def test_the_probe_figures_are_its_output(self):
        out = (ROOT / KP.PROBE).read_text(encoding="utf-8")
        kept = KP.probe_kept()
        self.assertEqual(sorted(kept), sorted(KP.PROBE_CONDITIONS))
        for c, (med, lo, hi, j, ms) in kept.items():
            self.assertIn(f"| {c} | {med:.1f} | {lo:.1f} | {hi:.1f} | {j:.2f} | {ms:.1f} |", out)

    def test_an_empty_trace_stops_it(self):
        _, tab, _, _, _, data = KP.load_h1()
        with mock.patch.object(KP.D, "telemetry", lambda run_dir: []):
            stops(self, lambda: KP.h_trace(tab, data), "no samples")

    def test_a_kind_short_of_the_subset_stops_it(self):
        # every kind in turn cut to two prompts, and a subset larger than any kind
        _, _, order, _, kind, _ = KP.load_h1()
        for k in sorted(set(kind.values())):
            keep = [t for t in order if kind[t] != k] + [t for t in order if kind[t] == k][:2]
            with self.subTest(kind=k):
                stops(self, lambda: KP.subset([t for t in order if t in keep], kind, 3), "ten kinds")
        stops(self, lambda: KP.subset(order, kind, 11), "ten kinds")

    def l1_cells(self):
        return [(lim, rd) for lim in KP.L1_LIMITS for rd in (1, 2)]

    def test_an_l1_invocation_that_failed_stops_it(self):
        real = csv.DictReader
        for lim, rd in self.l1_cells():
            def reader(f, *a, lim=lim, rd=rd, **k):
                for r in real(f, *a, **k):
                    if r.get("block") == "power" and r["name"] == f"{lim}W" and r["round"] == str(rd):
                        r = dict(r, rc="1")
                    yield r
            with self.subTest(limit=lim, round=rd), mock.patch.object(KP.csv, "DictReader", reader):
                stops(self, KP.l1_power, "the power block needs")

    def test_an_l1_invocation_missing_stops_it(self):
        real = csv.DictReader
        for lim, rd in self.l1_cells():
            def reader(f, *a, lim=lim, rd=rd, **k):
                for r in real(f, *a, **k):
                    if not (r.get("block") == "power" and r["name"] == f"{lim}W" and r["round"] == str(rd)):
                        yield r
            with self.subTest(limit=lim, round=rd), mock.patch.object(KP.csv, "DictReader", reader):
                stops(self, KP.l1_power, "the power block needs")

    def test_an_l1_invocation_without_its_tg128_record_stops_it(self):
        # each invocation's jsonl read without its tg128 line, or with that line twice
        with open(ROOT / KP.RUN_L1 / "index.tsv", encoding="utf-8") as f:
            names = {(int(r["name"].rstrip("W")), int(r["round"])):
                     f"{int(r['seq']):03d}_{r['block']}_r{r['round']}_{r['name']}.jsonl"
                     for r in csv.DictReader(f, delimiter="\t") if r["block"] == "power"}
        real = KP.Path.read_text
        for lim, rd in self.l1_cells():
            for change in ("dropped", "doubled"):
                def read_text(path, *a, name=names[(lim, rd)], change=change, **k):
                    text = real(path, *a, **k)
                    if path.name != name:
                        return text
                    lines = text.splitlines(keepends=True)
                    tg = [x for x in lines if '"n_gen": 128' in x]
                    return "".join(x for x in lines if x not in tg) if change == "dropped" else text + "".join(tg)
                with self.subTest(limit=lim, round=rd, change=change), \
                        mock.patch.object(KP.Path, "read_text", read_text):
                    stops(self, KP.l1_power, "the power block needs")

    def test_an_l1_window_with_too_few_samples_stops_it(self):
        inv = KP.l1_invocations()
        real = KP.D.telemetry
        for lim, rd in self.l1_cells():
            _, t0, t1 = inv[(lim, rd)]

            def thin(run_dir, t0=t0, t1=t1):
                # the trace with all but two of this invocation's tg128 samples dropped
                ss = real(run_dir)
                inside = [s for s in ss if t0 <= s["t"] <= t1]
                return sorted([s for s in ss if not t0 <= s["t"] <= t1] + inside[:2], key=lambda s: s["t"])
            with self.subTest(limit=lim, round=rd), mock.patch.object(KP.D, "telemetry", thin):
                stops(self, KP.l1_power, "the power block needs")

    def test_a_rate_that_did_not_fall_at_220_w_stops_it(self):
        for rd in (1, 2):
            l1 = dict(KP.l1_power())
            r = l1[(KP.REF, rd)]
            l1[(220, rd)] = (r[0] * 1.01,) + l1[(220, rd)][1:]
            with self.subTest(round=rd):
                stops(self, lambda: KP.l1_model(l1), "did not fall")

    def test_no_design_within_the_budget_stops_it(self):
        with mock.patch.object(KP, "BUDGET_H", 0.1):
            stops(self, KP.main, "no design fits")

    def test_the_schedule_is_balanced_and_its_check_sees_each_imbalance(self):
        sched = KP.schedule(6)
        KP.check_schedule(sched)
        self.assertEqual(len(sched), 30)
        for lim in KP.LIMITS:
            blocks = [i for i, (_, _, li, _) in enumerate(sched) if li == lim]
            with self.subTest(limit=lim, change="an order repeated in place of another"):
                bad = [list(x) for x in sched]
                bad[blocks[0]][3] = list(bad[blocks[1]][3])
                stops(self, lambda: KP.check_schedule(bad), "mean position")
            with self.subTest(limit=lim, change="a block moved off the middle"):
                other = next(li for li in KP.LIMITS if li != lim)
                j = next(i for i, (_, _, li, _) in enumerate(sched) if li == other and i > blocks[0])
                bad = [list(x) for x in sched]
                bad[blocks[0]][2], bad[j][2] = other, lim
                stops(self, lambda: KP.check_schedule(bad), "mean block")
        with self.subTest(change="420 W not at both ends"):
            bad = [list(x) for x in sched]
            bad = bad[1:] + bad[:1]
            bad = [[i + 1] + x[1:] for i, x in enumerate(bad)]
            stops(self, lambda: KP.check_schedule(bad), "first and last")

    def test_an_odd_number_of_passes_is_refused(self):
        for passes in (1, 3, 5, 8):
            with self.subTest(passes=passes):
                stops(self, lambda: KP.schedule(passes), "even number")

    def test_the_high_beta_column_is_the_slowest(self):
        # in the minutes table, at every limit below 420 W and for every arm and the block,
        # beta high takes at least as long as beta mid, and beta = 1 at least as long as both;
        # the script's own output, not the committed one
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            KP.main()
        out = buf.getvalue()
        table = out.split("Minutes an arm-run and a block at each limit, beta mid / high / 1:")[1].split("\n\n")[1]
        rows = [r for r in table.splitlines() if re.match(r"^\| \d+ \|", r)]
        self.assertEqual([int(r.split("|")[1]) for r in rows], list(KP.LIMITS))
        for r in rows:
            lim = int(r.split("|")[1])
            for cell in r.split("|")[2:-1]:
                mid, high, one = (float(x) for x in cell.split(" / "))
                with self.subTest(limit=lim, cell=cell):
                    if lim < KP.REF:
                        self.assertGreaterEqual(high, mid)
                    self.assertGreaterEqual(one, high)
        # and in the precision table's hours, for every design
        designs = [r for r in out.splitlines() if re.match(r"^\| \d+ \| \d \| [0-9.]+ % ", r)]
        self.assertEqual(len(designs), len(KP.PER_KINDS) * len(KP.PASSES))
        for r in designs:
            mid, high, one = (float(x) for x in r.split("|")[-2].split(" / "))
            with self.subTest(design=r.split("|")[1:3]):
                self.assertGreater(high, mid)
                self.assertGreater(one, high)

    def test_the_middle_columns_are_beta_high(self):
        # with an arm-run taking 60 s times beta, each cell of the minutes table reads beta mid /
        # beta high / 1 in minutes, and each design's hours follow from the same three betas
        p0_l1, kappa, beta, pooled, r_low = KP.l1_model(KP.l1_power())
        b_hi, b_lo = max(beta[(220, rd)] for rd in (1, 2)), min(beta[(220, rd)] for rd in (1, 2))
        self.assertNotEqual(f"{b_hi:.1f}", f"{b_lo:.1f}")
        buf = io.StringIO()
        with mock.patch.object(KP.Plan, "arm_run_s", lambda self, pk, a, lim, b_, prompts=None: 60.0 * b_), \
                contextlib.redirect_stdout(buf):
            KP.main()
        out = buf.getvalue()
        table = out.split("Minutes an arm-run and a block at each limit, beta mid / high / 1:")[1].split("\n\n")[1]
        rows = [r for r in table.splitlines() if re.match(r"^\| \d+ \|", r)]
        self.assertEqual(len(rows), len(KP.LIMITS))
        for r in rows:
            for cell in r.split("|")[2:-2]:
                with self.subTest(row=r.split("|")[1], cell=cell):
                    self.assertEqual(cell.strip(), f"{pooled:.1f} / {b_hi:.1f} / 1.0")
        extra = 60.0 + 2 * (KP.P8_WAIT_S + KP.FLOOR_S)
        designs = [r for r in out.splitlines() if re.match(r"^\| \d+ \| \d \| [0-9.]+ % ", r)]
        self.assertEqual(len(designs), len(KP.PER_KINDS) * len(KP.PASSES))
        for r in designs:
            n = int(r.split("|")[2])
            want = " / ".join(f"{(n * 15 * 60.0 * b + extra) / 3600:.2f}" for b in (pooled, b_hi, 1.0))
            with self.subTest(design=r.split("|")[1:3]):
                self.assertEqual(r.split("|")[-2].strip(), want)

    def test_the_known_negatives_odds_take_both_tails(self):
        # an offset of known spread against a band set off its centre: the odds are the normal
        # mass between the band's two ends, each end moved in by the half-width
        single = {"sb": 0.0001, "se": 0.0}
        hw, p = KP.kn_hold(single, 30, 0.02)
        sd = (2 * 0.0001) ** 0.5
        want = KP.phi(KP.math.log(1.02) / sd) - KP.phi(KP.math.log(0.98) / sd)
        self.assertEqual(hw, 0.0)
        self.assertAlmostEqual(p, want, places=12)

    def test_the_integral_is_the_trapezoid(self):
        samples = [{"t": t, "w": w} for t, w in ((0.0, 100.0), (1.0, 200.0), (2.0, 200.0), (3.0, 50.0))]
        ts = [s["t"] for s in samples]
        self.assertAlmostEqual(KP.integral(samples, ts, 0.0, 3.0), 150 + 200 + 125)
        self.assertAlmostEqual(KP.integral(samples, ts, 0.5, 1.5), 87.5 + 100)
        self.assertAlmostEqual(KP.integral(samples, ts, -1.0, 0.0), 100)

    def test_a_cap_above_an_arms_power_leaves_it_whole(self):
        self.assertEqual(KP.share(420, 350.0, 0.992), 1.0)
        self.assertAlmostEqual(KP.share(160, 350.0, 0.992), 0.992 * 160 / 350)


class TheRegistration(unittest.TestCase):
    def test_every_decimal_in_phase_k_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        missing = sorted(set(DECIMAL.findall(registration_part())) - out)
        self.assertEqual(missing, [])

    def test_every_identifier_in_phase_k_is_in_a_committed_file(self):
        prov = PROVENANCE.read_text(encoding="utf-8")
        hashed = {hashlib.sha256(PROVENANCE.read_bytes()).hexdigest(),
                  hashlib.sha256(PROMPTS.read_bytes()).hexdigest()}
        ids = set(re.findall(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", phase_k_section()))
        self.assertTrue(ids)
        self.assertEqual(sorted(i for i in ids if i not in prov and i not in hashed), [])

    def test_the_parts_a_driver_reads_stand_once(self):
        reg = joined(phase_k_section())
        sha = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`", reg), [sha])
        rec = hashlib.sha256(PROVENANCE.read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`docs/builds/a274a3948-pr33778\.PROVENANCE\.txt` \(sha256 ([0-9a-f]{64})\)",
                                    reg), [rec])
        self.assertEqual(re.findall(r"A request unanswered within ([0-9]+) s while its server lives is a hang", reg),
                         [str(KP.HANG_S)])
        self.assertNotIn("BENCH_REQUEST_LIMITS", reg)

    def test_no_sentence_pairs_the_limit_with_seconds(self):
        # stricter than bench/run_d.sh, which checks only the `### ` parts: every sentence of
        # the section but the hang's own
        bad = [s for s in sentences(phase_k_section())
               if re.search(r"limit", s, re.I) and re.search(r"[0-9]+ s\b", s)]
        self.assertEqual(bad, [])
        adds = joined("".join(re.findall(r"^### .*?(?=^### |\Z)", phase_k_section(), re.M | re.S)))
        self.assertIsNone(ADDENDUM.search(adds))

    def test_the_section_fits_78_columns(self):
        self.assertEqual([x for x in phase_k_section().splitlines() if len(x) > 78], [])

    def test_the_design_arms_and_seed_are_the_scripts(self):
        reg = joined(registration_part())
        out = OUTPUT.read_text(encoding="utf-8")
        for arm in KP.ARMS:
            self.assertIn(f"`{arm}`", reg)
        m = re.search(r"It gives (\d+) prompts \((\d+) of each kind\) and (\d+) passes: (\d+) blocks", out)
        prompts, per_kind, passes, blocks = (int(x) for x in m.groups())
        words = {3: "three", 4: "four", 5: "five", 6: "six", 10: "ten"}
        self.assertIn(f"the first {words[per_kind]} prompts of each kind in the file's order", reg)
        self.assertIn(f"which is its key order, {prompts} prompts", reg)
        self.assertIn(f"{blocks} blocks in {words[passes]} passes", reg)
        self.assertIn(f"seed {KP.SEED}", reg)
        self.assertIn(", ".join(str(x) for x in KP.LIMITS[:-1]) + f" and {KP.LIMITS[-1]} W", reg)
        listed = re.search(r"^The first \d+ prompts of each kind in .*?order: (.*)\.$", out, re.M).group(1)
        self.assertEqual(len(re.findall(r"`[^`]+`", listed)), prompts)

    def test_the_provenance_is_the_one_registered(self):
        sha = hashlib.sha256(PROVENANCE.read_bytes()).hexdigest()
        self.assertIn(f"`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256 {sha})", joined(phase_k_section()))


if __name__ == "__main__":
    unittest.main()
