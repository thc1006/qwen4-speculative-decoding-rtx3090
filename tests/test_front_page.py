"""README.md, the front page, is analysis/front_page.py's output, byte for byte, and its figures are
analysis/figures.py's; every anchor the README had before is still on it; and every link and anchor of the
front page and the documents resolves. The script stops when a sentence no longer fits its figure; each of
those checks has a test here."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from decimal import Decimal
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import figures as FIG  # noqa: E402
import front_page as FP  # noqa: E402
import layout as LY  # noqa: E402

ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
# the README's anchors before the front page was printed, in its order: links from elsewhere use them
OLD_ANCHORS = (
    "qwen4-35b-a3b-on-one-rtx-3090-with-llamacpp what-to-run what-it-found phases phase-l1 l1-results "
    "l1-baseline-no-speculation l2-results l2-where-the-n-gram-table-is-read-from l3-results "
    "l3-can-other-work-share-the-host phase-a-results a-mtp-speculative-decoding-by-draft-depth phase-b-results "
    "b-decode-by-context-depth-and-kv-cache-type phase-d-results d-qwen36s-speculation-conditions-run-on-qwen4 "
    "e-truncating-mtp-drafts-with-p_min f-cuda-graphs-and-truncated-mtp-drafts phase-g-results "
    "g-mtp-at-long-context h-33778-and-the-draft-depth-on-new-prompts m-the-mtp-head-of-2026-12-07 "
    "i-mtp-depth-on-responses-of-up-to-2048-tokens j-the-old-file-at-depth-1-against-the-new-file-at-long-context "
    "k-the-power-limit-decode-rate-and-board-energy n-qwen4-against-qwen36-on-one-build "
    "p-thinking-off-and-requests-in-flight-on-phase-ns-build q-mtp-at-the-files-default-sampling-on-phase-ns-build "
    "r-thinking-off-and-two-and-four-requests-in-flight-at-stock-clocks "
    "s-the-draft-depth-on-100-prompts-not-used-to-choose-it "
    "t-phase-ss-single-request-conditions-on-a-second-host "
    "v-the-draft-depth-with-two-and-four-requests-in-flight the-crashes what-these-results-do-not-cover "
    "upstream-llamacpp how-the-measurements-are-made the-order-of-registrations-and-runs how-to-recompute "
    "host-build-and-weights other-measurements continuous-integration licence").split()


def read(name: str) -> str:
    return (ROOT / name).read_bytes().decode("utf-8")


def prose(text: str) -> str:
    """A document without its fenced blocks and inline code, where a bracket is not a link."""
    out, fenced = [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced:
            out.append(line)
    return re.sub(r"`[^`\n]*`", "``", "\n".join(out))


def anchors(text: str) -> set:
    """The anchors GitHub gives a Markdown file: each heading's, numbered when repeated, and each `<a id>`."""
    seen: dict = {}
    out = set(re.findall(r'<a id="([^"]+)"></a>', text))
    fenced = False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        m = None if fenced else re.match(r"^#{1,6} +(.*?)\s*$", line)
        if m:
            words = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", m.group(1))
            slug = re.sub(r"[^\w\- ]", "", words.lower()).replace(" ", "-")
            n = seen.get(slug, 0)
            seen[slug] = n + 1
            out.add(f"{slug}-{n}" if n else slug)
    return out


def pages() -> list:
    """The front page and every Markdown page under docs/."""
    return ["README.md", *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "docs").rglob("*.md"))]


def broken_links(name: str, text: str) -> list:
    """(target, why) for each link of the file `name`, written as `text`, that does not resolve."""
    bad = []
    for m in LY.LINK.finditer(prose(text)):
        target = m.group(2) or m.group(5)
        if LY.SCHEME.match(target):
            continue
        path, mark, fragment = target.partition("#")
        to = (ROOT / name).parent / path if path else ROOT / name
        if not to.exists():
            bad.append((target, "no such file"))
        elif mark and to.suffix == ".md":
            here = text if not path else to.read_text(encoding="utf-8")
            if fragment not in anchors(here):
                bad.append((target, "no such anchor"))
    return bad


class TheFrontPage(unittest.TestCase):

    def test_the_readme_is_the_scripts_output(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "front_page.py")], cwd=ROOT, capture_output=True,
                           timeout=900, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-600:])
        self.assertEqual(p.stdout.decode("utf-8"), read("README.md"))

    def test_how_to_recompute_says_a_runner_changed_since_phase_s(self):
        man = FP.S_RUN / "sq1" / "manifest.json"
        now = hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()
        real = Path.read_text
        for ran, changed, says in ((now, False, "```\n\nNo output means the report matches."),
                                   ("0" * 64, True, "The one line it shows says that `bench/retest_runner.py`")):
            def doctored(path, *args, **kwargs):
                text = real(path, *args, **kwargs)
                return re.sub(r'"runner_sha256": "[0-9a-f]+"', f'"runner_sha256": "{ran}"', text) if path == man \
                    else text
            with self.subTest(changed=changed), mock.patch.object(Path, "read_text", doctored):
                f = FP.facts()
                self.assertEqual(f["s_runner_changed"], changed)
                self.assertIn(says, FP.page(f))

    def test_it_cites_the_concept_doi_and_no_release(self):
        text = read("README.md")
        self.assertEqual(text.count("[10.5281/zenodo.25672528](https://doi.org/10.5281/zenodo.25672528)"), 1)
        self.assertEqual(text.count("[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25672528.svg)]"
                                    "(https://doi.org/10.5281/zenodo.25672528)"), 1)
        self.assertEqual(re.findall(r"zenodo\.(\d+)", text), ["25672528"] * 4)
        self.assertIn("as [CITATION.cff](CITATION.cff) asks", " ".join(text.split()))

    def test_it_says_which_phases_ran_overclocked(self):
        text = " ".join(read("README.md").split())
        self.assertIn("**Phases L1 to F ran with the card overclocked** (+100 MHz graphics, +800 MT/s memory). "
                      "Phases G, H, M, I, J, K, N, P, Q, R, S, T and V ran at stock clocks. Do not compare rates across the "
                      "two groups.", text)

    def test_every_anchor_the_readme_had_is_on_it(self):
        self.assertEqual(len(OLD_ANCHORS), 43)
        self.assertEqual([a for a in OLD_ANCHORS if a not in anchors(read("README.md"))], [])

    def test_the_layout_sends_each_old_anchor_to_a_file_that_has_it(self):
        self.assertEqual(sorted(LY.ANCHORS), sorted(a for a in OLD_ANCHORS if a != OLD_ANCHORS[0]))
        self.assertEqual([(a, f) for a, f in LY.ANCHORS.items() if a not in anchors(read(f))], [])


class TheFigures(unittest.TestCase):

    def test_the_committed_figures_are_the_scripts(self):
        with tempfile.TemporaryDirectory(prefix="figures-") as d:
            p = subprocess.run([sys.executable, str(ROOT / "analysis" / "figures.py"), d], cwd=ROOT,
                               capture_output=True, timeout=300, env=ENV)
            self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace")[-600:])
            made = {f.name: f.read_bytes() for f in Path(d).iterdir()}
        here = {f.name: f.read_bytes() for f in (ROOT / "docs" / "figures").iterdir()}
        self.assertEqual(sorted(made), sorted(here))
        for name in sorted(made):
            with self.subTest(file=name):
                self.assertEqual(made[name], here[name])

    def test_the_page_shows_each_figure_in_three_forms(self):
        text = read("README.md")
        for name in ("headline", "depth", "power"):
            with self.subTest(figure=name):
                for form in (f'src="docs/figures/{name}.svg"', f'srcset="docs/figures/{name}_dark.svg"',
                             f'srcset="docs/figures/{name}_narrow.svg"'):
                    self.assertEqual(text.count(form), 1, form)

    def test_the_figures_carry_their_words_as_paths(self):
        # a <text> element is laid out in the reader's font, and a wider one pushes a label out of its place
        for f in sorted((ROOT / "docs" / "figures").glob("*.svg")):
            with self.subTest(file=f.name):
                svg = f.read_text(encoding="utf-8")
                self.assertNotRegex(svg, r"<text\b|font-family")

    def test_words_that_run_off_a_figure_stop_it(self):
        s = FIG.Svg(360)
        s.text(8, 20, "fits", 14)
        for x, anchor in ((8, "start"), (20, "end"), (300, "middle")):
            with self.subTest(anchor=anchor):
                with self.assertRaises(SystemExit) as e:
                    s.text(x, 20, "a line far too long for where it is put on a figure this wide", 14, anchor=anchor)
                self.assertIn("runs off a figure 360 wide", str(e.exception))

    def test_a_title_the_numbers_no_longer_bear_out_stops_the_figures(self):
        def single(d):
            d["soff"][0] = 1.6

        def crowded(d):
            d["c4"][0] = 1.36

        def crowded_flat(d):
            d["voff2"][0] = 1.2

        def deeper(d):
            d["new"][5][0] = 1.6

        def kinds(d):
            d["kind"]["code"][5] = 1.5

        def maths(d):
            d["kind"]["math"][5] = 1.5

        def others(d):
            d["kind"]["closed_qa"][4] = 1.7

        def single_low(d):
            d["soff"][0] = 1.3

        def crowded_low(d):
            d["c2"][0] = 1.1

        def level_at_5(d):
            d["new"][5][0] = d["new"][2][0]

        def old_layer(d):
            d["old"][3][0] = d["old"][2][0]

        def energy(d):
            row = d["power"]["depth 2"][220]
            d["power"]["depth 2"][220] = (*row[:3], 0.75, *row[4:])

        def off_axis(d):
            d["c2"][2] = 1.7

        def off_axis_depth(d):
            d["new"][1][2] = 1.7

        def limit(d):
            d["power"]["depth 2"][220] = (0.95, *d["power"]["depth 2"][220][1:])

        def depth_3(d):
            d["new"][3][0] = 1.6

        def others_at_5(d):
            d["kind"]["closed_qa"][5] = 1.6

        def no_other_past_2(d):
            for kind, v in d["kind"].items():
                if kind not in ("code", "math"):
                    for n in (3, 4, 5):
                        v[n] = 0.99 * v[2]

        def far_slower(d):
            d["power"]["depth 2"][220] = (0.80, *d["power"]["depth 2"][220][1:])

        def far_less_energy(d):
            row = d["power"]["depth 2"][220]
            d["power"]["depth 2"][220] = (*row[:3], 0.50, *row[4:])

        def baseline_limit(d):
            d["power"]["no speculation"][220] = (0.95, *d["power"]["no speculation"][220][1:])

        def under_axis(d):
            d["c2"][1] = 0.9

        def under_axis_depth(d):
            d["new"][1][1] = 0.9

        real = FIG.read()
        for change, words in ((single, "1.4 to 1.5 times"), (crowded, "1.2 to 1.3 times"),
                              (deeper, "more than 2 tokens"), (kinds, "code and maths"), (limit, "a tenth slower"),
                              (maths, "code and maths"), (others, "some others gained a little"),
                              (single_low, "1.4 to 1.5 times"), (crowded_low, "1.2 to 1.3 times"),
                              (crowded_flat, "1.2 to 1.3 times"),
                              (level_at_5, "more than 2 tokens"), (old_layer, "more than 2 tokens"),
                              (energy, "a tenth slower"), (off_axis, "every interval fits the axis"),
                              (off_axis_depth, "every interval fits the axis"), (depth_3, "more than 2 tokens"),
                              (others_at_5, "some others gained a little"),
                              (no_other_past_2, "some others gained a little"), (far_slower, "a tenth slower"),
                              (far_less_energy, "a tenth slower"), (baseline_limit, "a tenth slower"),
                              (under_axis, "every interval fits the axis"),
                              (under_axis_depth, "every interval fits the axis")):
            d = copy.deepcopy(real)
            change(d)
            with self.subTest(title=words):
                with mock.patch.object(FIG, "read", lambda d=d: d), self.assertRaises(SystemExit) as e:
                    FIG.files()
                self.assertIn(words, str(e.exception))
        # a row of the table that no condition gathers
        first, rest = FIG.CONDITIONS[0], FIG.CONDITIONS[1:]
        short = ((first[0], tuple(k for k in first[1] if k != "q")),) + rest
        with mock.patch.object(FIG, "CONDITIONS", short), self.assertRaises(SystemExit) as e:
            FIG.files()
        self.assertIn("every row is in one condition", str(e.exception))

    def test_a_report_line_matching_twice_stops_the_figures(self):
        real = FIG.read_report

        def doubled(key: str) -> str:
            text = real(key)
            if key != "q":
                return text
            line = next(x for x in text.split("\n") if x.startswith("G spec-mtpe-n2-u4897f07-mtp1207-t1: "))
            return text + line + "\n"
        with mock.patch.object(FIG, "read_report", doubled), self.assertRaises(SystemExit) as e:
            FIG.read()
        self.assertIn("2 lines, not one", str(e.exception))


class TheLinks(unittest.TestCase):

    def test_every_link_and_anchor_resolves(self):
        names = pages()
        self.assertIn("docs/phases/r.md", names)
        self.assertEqual([n for n in LY.DOCS if n not in names], [])
        links = 0
        for name in names:
            with self.subTest(file=name):
                text = read(name)
                links += len(LY.LINK.findall(prose(text)))
                self.assertEqual(broken_links(name, text), [])
        self.assertGreater(links, 200)

    def test_a_missing_file_and_a_missing_anchor_are_found(self):
        self.assertEqual(broken_links("docs/findings.md", "[a](nowhere.md) [b](phases/r.md#nothing) "
                                                          '<img src="../x.png"> `[c](y)`\n\n# H\n\n[d](#h) [e](#i)'),
                         [("nowhere.md", "no such file"), ("phases/r.md#nothing", "no such anchor"),
                          ("../x.png", "no such file"), ("#i", "no such anchor")])

    def test_headings_are_numbered_when_they_repeat(self):
        self.assertEqual(anchors('# A b\n## A b\n```\n# not one\n```\n<a id="c"></a>\n### D, [e](f.md) 2 %'),
                         {"a-b", "a-b-1", "c", "d-e-2-"})


# What facts() takes from analysis/summary.py, which reads every arm-run for its own checks; tests/test_summary.py
# tests those. These stand in for it here, so that the refusals below read only what facts() itself reads.
SUMMARY = {"rates": {"base": 100.0, "mtp": 134.0}, "q2": "1.43"}


class TheRefusals(unittest.TestCase):
    """analysis/front_page.py stops, and prints nothing, when what it reads no longer fits its words."""

    def setUp(self):
        patched = mock.patch.object(FP.SUM, "facts", lambda: SUMMARY)
        patched.start()
        self.addCleanup(patched.stop)

    def test_the_tree_as_it_stands_passes(self):
        self.assertEqual(sorted(FP.facts()["on"]), ["1.43", "1.47"])

    def test_a_gain_over_all_tokens_as_large_as_the_averaged_one(self):
        with mock.patch.object(FP.SUM, "facts", lambda: dict(SUMMARY, q2="1.34")), self.assertRaises(SystemExit) as e:
            FP.facts()
        self.assertIn("weighted by tokens the gain is not smaller", str(e.exception))

    def refused(self, name: str, old: str, new: str, why: str, call=lambda: FP.facts()) -> None:
        real = Path.read_text
        target = ROOT / name

        def doctored(path, *args, **kwargs):
            text = real(path, *args, **kwargs)
            if path != target:
                return text
            self.assertGreaterEqual(text.count(old), 1, old)
            return text.replace(old, new)
        with mock.patch.object(Path, "read_text", doctored), self.assertRaises(SystemExit) as e:
            call()
        self.assertIn(why, str(e.exception))

    def test_a_stock_clock_phase_with_a_crash(self):
        self.refused("docs/findings.md", ", at stock clocks, had no", ", at stock clocks, had a",
                     "a stock-clock phase had a crash")

    def test_depth_2_not_faster_at_a_power_limit(self):
        self.refused("analysis/k_report_k1_20261214_155230.md", "| faster | 0.7630", "| not shown | 0.7630",
                     "at 420 W depth 2 is not faster")

    def test_depth_3_not_higher_at_four_in_flight_with_thinking_off(self):
        self.refused("analysis/v_report_v1_20270101_123000.md", "| c4-off | depth 3 over no speculation | 1.2145 |",
                     "| c4-off | depth 3 over no speculation | 1.1845 |",
                     "depth 3's estimate at four in flight with thinking off is not the higher one")

    def test_depth_1_not_shown_slower_with_two_in_flight(self):
        row = ("| c2 | depth 1 over depth 2 | 0.9505 | 0.9474 to 0.9537 | 8 | 7.0 "
               "| 0.9501 (0.9442 to 0.9560) over 5 "
               "| depth 1 is shown more than 2 % slower than depth 2 |")
        self.refused("analysis/v_report_v1_20270101_123000.md", row,
                     row.replace("| depth 1 is shown more than 2 % slower than depth 2 |", "| not shown |"),
                     "depth 2 with thinking on in flight is not shown as the words give it")

    def test_depth_2_not_within_depth_3_with_two_in_flight(self):
        row = ("| c2 | depth 2 over depth 3 | 1.0483 | 1.0454 to 1.0513 | 8 | 7.0 "
               "| 1.0490 (1.0440 to 1.0541) over 5 "
               "| depth 2 is shown not more than 2 % slower than depth 3 (described, not judged) |")
        self.refused("analysis/v_report_v1_20270101_123000.md", row,
                     row.replace("| depth 2 is shown not more than 2 % slower than depth 3 (described, not judged) |",
                                 "| depth 2 is not shown more than 2 % slower than depth 3 |"),
                     "depth 2 with thinking on in flight is not shown as the words give it")

    def test_depth_2_within_depth_3_at_four_in_flight_with_thinking_off(self):
        row = ("| c4-off | depth 2 over depth 3 | 0.9770 | 0.9640 to 0.9901 | 8 | 7.0 "
               "| 0.9736 (0.9570 to 0.9905) over 6 "
               "| depth 2 is not shown more than 2 % slower than depth 3 |")
        self.refused("analysis/v_report_v1_20270101_123000.md", row,
                     row.replace("| depth 2 is not shown more than 2 % slower than depth 3 |",
                                 "| depth 2 is shown not more than 2 % slower than depth 3 (described, not judged) |"),
                     "depth 2 at four in flight with thinking off is within 2 % of depth 3 after all")

    def test_phase_m_choosing_depth_3(self):
        self.refused("analysis/m_report_m1_20261210_164550.md", "chosen: depth 2;", "chosen: depth 3;",
                     "Phase M did not choose depth 2")

    def test_qwen4_not_shown_slower(self):
        self.refused("analysis/n_report_n1_20261216_103002.md", "0.7567 to 0.7599", "0.7567 to 1.0599",
                     "Q1 does not show Qwen4 slower")

    def test_a_depth_figure_interval_at_another_level(self):
        self.refused("analysis/m_report_m1_20261210_164550.md", "1.2663 to 1.3038 (99.00 %)",
                     "1.2663 to 1.3038 (95.00 %)", "Phase M's plotted intervals are at more than one level")

    def test_a_registration_merged_after_its_run(self):
        self.refused("docs/registration_order.json", "2026-12-06T17:27:53", "2026-12-07T17:27:53",
                     "the registrations merged before their runs are not those from Phase D on")

    def test_a_host_with_other_memory(self):
        self.refused("docs/host.md", "31 GiB RAM", "64 GiB RAM", "the host's memory is not what Phase R's run read")

    def test_a_limit_the_full_list_no_longer_states(self):
        self.refused("docs/limitations.md", "fastest at the start:", "slowest at the start:",
                     "docs/limitations.md no longer says")

    def test_a_page_that_no_longer_says_q_repeats_its_draws(self):
        self.refused("docs/phases/q.md", "repeat the", "do not repeat the", "docs/phases/q.md no longer says")

    def test_phase_t_beyond_0_020_of_phase_s(self):
        with mock.patch.object(FP.TR, "beside_s", lambda: Decimal("0.021")), self.assertRaises(SystemExit) as e:
            FP.facts()
        self.assertIn("Phase T did not agree with Phase S within 0.020", str(e.exception))

    def test_a_third_run_of_phase_s_in_the_tree(self):
        real = Path.glob

        def one_more(path, pattern, *args, **kwargs):
            found = real(path, pattern, *args, **kwargs)
            if path == ROOT and pattern == "results/s1_*":
                return iter([*found, ROOT / "results" / "s1_20990101_000000"])
            return found
        with mock.patch.object(Path, "glob", one_more), self.assertRaises(SystemExit) as e:
            FP.facts()
        self.assertIn("Phase S's runs are not the two the page speaks of", str(e.exception))

    def test_another_count_of_prompts(self):
        self.refused("bench/prompts/h_prompts.jsonl", "\n", " ", "Phase H's prompts are not 100")

    def test_another_count_of_long_documents(self):
        real = Path.read_text

        def one_fewer(path, *args, **kwargs):
            text = real(path, *args, **kwargs)
            if path != ROOT / "bench" / "g_sources.json":
                return text
            sources = json.loads(text)
            sources["documents"].popitem() if isinstance(sources["documents"], dict) else sources["documents"].pop()
            return json.dumps(sources)
        with mock.patch.object(Path, "read_text", one_fewer), self.assertRaises(SystemExit) as e:
            FP.facts()
        self.assertIn("the long documents are not eight", str(e.exception))

    def test_a_graded_run_the_page_does_not_name(self):
        real = Path.glob

        def one_more(path, pattern, *args, **kwargs):
            found = list(real(path, pattern, *args, **kwargs))
            if pattern == "results/*/n_grade.json":
                found.append(ROOT / "results" / "q1_20261224_162816" / "n_grade.json")
            return iter(found)
        with mock.patch.object(Path, "glob", one_more), self.assertRaises(SystemExit) as e:
            FP.facts()
        self.assertIn("the graded runs are not those of N, P, R and S", str(e.exception))

    def test_an_answer_the_index_no_longer_gives(self):
        self.refused("docs/phases/README.md", "Depth 2 holds:", "Depth 2 does not hold:",
                     "Phase I's answer is not the one the page gives", call=lambda: FP.phase_tables(FP.facts()))


class TheOneMachineStatements(unittest.TestCase):
    """The pages say every measurement ran in one virtual machine; a committed run of the second host ends that."""

    CLAIMS = (("README.md", "No other GPU, host or bare metal"),
              ("docs/limitations.md", "Every measurement ran in a virtual machine"))

    def stale(self, root: Path) -> list[str]:
        if not any(root.glob("results/t1_*")):
            return []
        return [claim for f, claim in self.CLAIMS if claim in " ".join((root / f).read_text(encoding="utf-8").split())]

    def test_no_page_says_one_virtual_machine_once_the_second_hosts_run_is_committed(self):
        self.assertEqual(self.stale(ROOT), [])

    def test_the_check_names_the_statements_it_would_find(self):
        with tempfile.TemporaryDirectory(prefix="qwen4-front-") as d:
            root = Path(d)
            (root / "docs").mkdir()
            for f, claim in self.CLAIMS:
                (root / f).write_text(claim.replace(" ", "\n", 1) + ".\n", encoding="utf-8")
            self.assertEqual(self.stale(root), [])
            (root / "results" / "t1_20270101_000000").mkdir(parents=True)
            self.assertEqual(self.stale(root), [claim for _, claim in self.CLAIMS])


if __name__ == "__main__":
    unittest.main()
