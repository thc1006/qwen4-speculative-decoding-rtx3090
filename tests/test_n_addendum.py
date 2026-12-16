"""Phase N's addendum of 2026-12-15 (PREREGISTRATION.md, after the part analysis/n_predictions.py
prints): a step's tokens and cost as a described quantity, and three upstream issues.

The addendum is prose, not generated, so these tests hold it to what it says: it stands after the
generated part and leaves that part as the script prints it; it is dated as the driver's rule for
addenda needs, carries whole numbers only and no sentence a driver would read as a request's limit;
every count it quotes is recomputed here from the committed runs; the fields it names are the
runner's; and it was written before any Phase N data, which is checked as long as it stays true (the
commits that add Phase N's pilot and run replace that check with their own). One check reads the
Qwen3.8 repository and is skipped where no clone of it is on the host.
"""
from __future__ import annotations

import datetime
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import i_report as IR  # noqa: E402
import k2_predictions as K2  # noqa: E402
import n_predictions as N  # noqa: E402

HEADING = "### 2026-12-15: a step's tokens and cost, described, and three upstream issues"
DATE = datetime.date(2026, 12, 15)
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
QWEN38 = Path.home() / "dev/qwen3.8-speculative-decoding-rtx3090"
QWEN38_COMMIT = "705dc2242"
ISSUES = ("#25618", "#34210", "#33673")
RUNNER = ROOT / "bench" / "retest_runner.py"
NO_DATA = ("results/n1_*", "results/pilot/nload_*")


def prereg() -> str:
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


RESULTS = "### Phase N results, "


def section() -> str:
    """Phase N's section: from its heading to the next `## ` heading, or the end, and up to its results;
    the results' figures are the run's, held by tests/test_n_results.py."""
    text = prereg()
    rest = text[text.index("\n" + N.HEADING + "\n") + 1:]
    j = rest.find("\n## ", 1)
    rest = rest if j < 0 else rest[:j]
    k = rest.find("\n" + RESULTS)
    return rest if k < 0 else rest[:k]


def addendum() -> str:
    """The addendum: from its heading to the next `### ` heading of the section, or the section's end."""
    sec = section()
    i = sec.find("\n" + HEADING + "\n")
    assert i >= 0, "Phase N's section has no addendum with this heading"
    rest = sec[i + 1:]
    j = rest.find("\n### ", 1)
    return rest if j < 0 else rest[:j + 1]


def phase_n_paths(paths) -> list:
    """The paths among these that lie in a Phase N pilot or run directory (NO_DATA's patterns)."""
    return [p for p in paths if re.match(r"results/(n1_|pilot/nload_)", p)]


def data_started(d: Path):
    """A pilot or run directory's start, from its env.txt's first line `date: <ISO time with offset>`, as epoch seconds."""
    try:
        first = (d / "env.txt").read_text().split("\n", 1)[0]
    except OSError:
        return None
    m = re.fullmatch(r"date: (\S+)", first)
    if not m:
        return None
    try:
        return int(datetime.datetime.fromisoformat(m.group(1)).timestamp())
    except ValueError:
        return None


def joined(text: str) -> str:
    return " ".join(text.split())


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"\.(?=\s|$)", joined(text)) if s.strip()]


def generated() -> str:
    p = subprocess.run([sys.executable, str(ROOT / "analysis" / "n_predictions.py"), "--section"], cwd=ROOT,
                       capture_output=True, timeout=300, env=ENV)
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    return p.stdout.decode("utf-8")


def phase_i():
    data = IR.load(ROOT / N.RUN_I)
    return data, IR.table(data["attempts"])


class WhereItStands(unittest.TestCase):
    def test_it_follows_the_generated_part_which_is_unchanged(self):
        gen, sec = generated(), section()
        self.assertEqual(sec[:len(gen)], gen)
        # the first thing after the generated part, one blank line between
        self.assertTrue(sec[len(gen):].startswith("\n" + HEADING + "\n\n"), sec[len(gen):len(gen) + 90])
        self.assertEqual(sec.count("\n" + HEADING + "\n"), 1)
        self.assertNotIn(HEADING, gen)

    def test_its_heading_is_dated_as_an_addendum_is(self):
        m = re.fullmatch(r"### (\d{4}-\d\d-\d\d): \S.*", HEADING)
        self.assertIsNotNone(m)
        self.assertEqual(datetime.date.fromisoformat(m.group(1)), DATE)
        # not before the registration's own date
        reg = re.search(r"^Registered (\d{4}-\d\d-\d\d),", section(), re.M).group(1)
        self.assertGreaterEqual(DATE, datetime.date.fromisoformat(reg))
        # every `###` heading after the generated part starts with a date
        heads = [x for x in section()[len(generated()):].splitlines() if x.startswith("#")]
        self.assertEqual([x for x in heads if not re.match(r"### \d{4}-\d\d-\d\d\b", x)], [])

    def test_it_says_what_had_run_and_that_nothing_registered_changes(self):
        add = joined(addendum())
        self.assertIn("before any Phase N data: no Phase N load pilot or run has started", add)
        self.assertIn("this repository tracks no `results/n1_*` or `results/pilot/nload_*` directory", add)
        self.assertIn("No verdict, level, arm, schedule, rule or prediction above changes.", add)
        self.assertIn("No verdict rests on them, and Q4 is read as registered.", add)

    def test_no_phase_n_data_exists(self):
        # The addendum was written before any Phase N data: the commit that added it tracks no Phase N
        # pilot or run, and every Phase N pilot or run directory, tracked or not, started after that
        # commit (its env.txt's dated first line). It reads the addendum's commit, not the working tree,
        # so a pilot run since does not refuse the run that needs it.
        for pat in NO_DATA:
            self.assertIn(f"`{pat}`", addendum())
        self.assertTrue(list(ROOT.glob("results/i1_*")) and list(ROOT.glob("results/pilot/iload_*")))
        if not (ROOT / ".git").exists():
            self.skipTest("no git history here: the addendum's commit cannot be read")
        log = subprocess.run(["git", "log", "--format=%H %ct", "--reverse", "-S", HEADING, "--",
                              "PREREGISTRATION.md"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(log.returncode, 0, log.stderr)
        first = log.stdout.split("\n", 1)[0].split()
        if not first:
            self.skipTest("the history here does not reach the commit that added the addendum")
        sha, added = first[0], int(first[1])
        tree = subprocess.run(["git", "ls-tree", "-r", "--name-only", sha, "--", "results"], cwd=ROOT,
                              capture_output=True, text=True)
        self.assertEqual(tree.returncode, 0, tree.stderr)
        self.assertEqual(phase_n_paths(tree.stdout.splitlines()), [])
        for d in sorted({p for pat in NO_DATA for p in ROOT.glob(pat)}):
            started = data_started(d)
            self.assertIsNotNone(started, f"{d.relative_to(ROOT)} has no dated env.txt")
            self.assertGreater(started, added, f"{d.relative_to(ROOT)} started before the addendum's commit {sha[:9]}")


class TheDataCheck(unittest.TestCase):
    """The helpers test_no_phase_n_data_exists rests on, both ways."""

    def test_only_phase_n_directories_count(self):
        self.assertEqual(phase_n_paths(["results/pilot/nload_20261215_182733/env.txt", "results/n1_20261216_010000/a",
                                        "results/i1_20261212_075103/env.txt", "results/pilot/kload_20261214_102906/x",
                                        "results/n1x/a"]),
                         ["results/pilot/nload_20261215_182733/env.txt", "results/n1_20261216_010000/a"])

    def test_a_directory_starts_at_its_env_files_dated_first_line(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertIsNone(data_started(d))
            (d / "env.txt").write_text("host: x\ndate: 2026-12-15T19:23:27+08:00\n")
            self.assertIsNone(data_started(d))
            (d / "env.txt").write_text("date: 2026-12-15T19:23:27+08:00\nhost: x\n")
            self.assertEqual(data_started(d), 1797333807)
            (d / "env.txt").write_text("date: 2026-12-15T11:23:27+00:00\n")
            self.assertEqual(data_started(d), 1797333807)
            (d / "env.txt").write_text("date: not a time\n")
            self.assertIsNone(data_started(d))

class TheHouseRules(unittest.TestCase):
    def test_it_carries_whole_numbers_only(self):
        self.assertEqual(DECIMAL.findall(addendum()), [])
        self.assertEqual(DECIMAL.findall("a ratio of 1.98"), ["1.98"])

    def test_it_fits_78_columns(self):
        self.assertEqual([x for x in addendum().splitlines() if len(x) > 78], [])

    def test_no_sentence_reads_as_a_requests_limit(self):
        add = addendum()
        flat = joined(add)
        # bench/run_d.sh's rule for a phase's addenda, and Phase K's narrower one
        general = r"limit[^.]*[0-9]+ s(econds?)?\b|[0-9]+ s(econds?)?\b[^.]*limit|a hang: [0-9]|unanswered within [0-9]"
        self.assertIsNone(re.search(general, flat, re.I))
        words = r"(^|[^a-z])(request|hang|unanswered|time out|timed out|timeout|give up|wait)"
        for s in sentences(add):
            if re.search(r"[0-9] (s|seconds?)([^A-Za-z]|$)", s):
                with self.subTest(sentence=s[:60]):
                    self.assertIsNone(re.search(words, s, re.I))
        self.assertNotIn("BENCH_REQUEST_LIMITS", add)
        # both rules see what they are for
        self.assertIsNotNone(re.search(general, "The limit of a request is now 150 s.", re.I))
        self.assertIsNotNone(re.search(r"[0-9] (s|seconds?)([^A-Za-z]|$)", "A request waits 30 s"))

    def test_it_repeats_no_part_a_driver_reads_once(self):
        add = joined(addendum())
        self.assertIsNone(re.search(r"sha256 `[0-9a-f]{64}`", add))
        self.assertIsNone(re.search(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", add))
        self.assertNotIn("is a hang", add)
        self.assertNotIn(".gguf", add)


class TheDescribedQuantity(unittest.TestCase):
    def test_it_is_listed_with_its_fields(self):
        add = joined(addendum())
        self.assertIn("**A step's tokens and its cost (described, not judged).**", add)
        self.assertIn("the mean tokens a verification step, the sum over requests of `predicted_n` less one over "
                      "the sum of `log_draft_calls`", add)
        self.assertIn("the cost of a step, the sum of `predicted_ms` over the sum of `log_draft_calls`, divided by "
                      "the same model's time per token without speculation", add)
        self.assertIn("`log_accept_calls`, the calls whose draft was not empty, is reported beside it", add)
        self.assertIn("A step is counted there, not derived from `predicted_n` and `draft_n_accepted`.", add)
        self.assertIn("For each model and depth", add)

    def test_the_fields_are_the_runners(self):
        src = RUNNER.read_text(encoding="utf-8")
        self.assertIn("def log_request_counts(", src)
        self.assertIn('"log_draft_calls": g, "log_accept_calls": a', src)
        self.assertIn("`log_request_counts` in `bench/retest_runner.py`", joined(addendum()))
        # and Phase I's rows hold them, for every MTP request, streamed or not
        _, tab = phase_i()
        mtp = [a["row"] for (arm, _, _), a in tab.items() if arm != IR.BASE]
        self.assertTrue(all(isinstance(r.get("log_draft_calls"), int) and isinstance(r.get("log_accept_calls"), int)
                            for r in mtp))

    def test_phase_is_counts_are_the_ones_quoted(self):
        _, tab = phase_i()
        mtp = [a["row"] for (arm, _, _), a in tab.items() if arm != IR.BASE]
        diff = [r["log_draft_calls"] - (r["predicted_n"] - 1 - r["draft_n_accepted"]) for r in mtp]
        same = sum(d == 0 for d in diff)
        self.assertEqual({abs(d) for d in diff}, {0, 1})
        self.assertIn(f"in Phase I's {len(mtp):,} MTP requests the logged draft calls equal `predicted_n` less one "
                      f"less `draft_n_accepted` in {same:,} and differ from it by one in the others",
                      joined(addendum()))
        self.assertEqual((len(mtp), same), (3000, 1998))

    def test_the_first_figure_over_the_second_is_the_pooled_ratio_up_to_the_first_token(self):
        _, tab = phase_i()
        for depth in (2, 3):
            arm = N.I_ARM[depth]
            rs = [a["row"] for (x, _, _), a in tab.items() if x == arm]
            bs = [a["row"] for (x, _, _), a in tab.items() if x == N.I_ARM[0]]
            steps = sum(r["log_draft_calls"] for r in rs)
            tokens = sum(r["predicted_n"] - 1 for r in rs) / steps
            cost = (sum(r["predicted_ms"] for r in rs) / steps) / (sum(r["predicted_ms"] for r in bs)
                                                                 / sum(r["predicted_n"] for r in bs))
            pooled = (sum(r["predicted_n"] for r in rs) / sum(r["predicted_ms"] for r in rs)) \
                / (sum(r["predicted_n"] for r in bs) / sum(r["predicted_ms"] for r in bs))
            first = sum(r["predicted_n"] - 1 for r in rs) / sum(r["predicted_n"] for r in rs)
            with self.subTest(depth=depth):
                self.assertAlmostEqual(tokens / cost, pooled * first, places=9)
                self.assertGreater(tokens, 1)
                self.assertGreater(cost, 1)
                # and the step count is not the one derived from the tokens
                self.assertNotEqual(steps, sum(r["predicted_n"] - 1 - r["draft_n_accepted"] for r in rs))

    @unittest.skipUnless((QWEN38 / ".git").exists(), "the Qwen3.8 repository is not on this host")
    def test_the_relation_is_the_qwen38_studys(self):
        add = joined(addendum())
        self.assertIn(f"(`docs/COST_MODEL.md` and section 4 of `docs/UPSTREAM_CONTRIBUTIONS.md` in "
                      f"thc1006/qwen3.8-speculative-decoding-rtx3090, at commit {QWEN38_COMMIT})", add)

        def show(rel):
            p = subprocess.run(["git", "-C", str(QWEN38), "show", f"{QWEN38_COMMIT}:{rel}"], capture_output=True,
                               text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            return p.stdout
        self.assertIn("`speedup = mean_len / k`", show("docs/COST_MODEL.md"))
        up = show("docs/UPSTREAM_CONTRIBUTIONS.md")
        self.assertIn("\n## 4. The cost model, as an explanation not a table\n", up)
        four = up[up.index("\n## 4. "):up.index("\n## 5. ")]
        self.assertIn("`speedup = mean_len / k`", four)


class TheUpstreamIssues(unittest.TestCase):
    def test_each_issue_is_named_once_as_open_with_its_date(self):
        add = addendum()
        items = re.findall(r"^- (#\d+), open since (\d{4}-\d\d-\d\d)", add, re.M)
        self.assertEqual([i for i, _ in items], list(ISSUES))
        for _, d in items:
            self.assertLessEqual(datetime.date.fromisoformat(d), DATE)
        for i in ISSUES:
            with self.subTest(issue=i):
                self.assertEqual(add.count(i), 1)
        self.assertIn("In ggml-org/llama.cpp, each read with `gh api` on 2026-12-15:", joined(add))

    def test_the_fix_of_34210_is_not_in_the_build(self):
        add = joined(addendum())
        self.assertIn(f"with pull request #34213 open and not merged, so not in build {N.BUILD_COMMIT[:8]}", add)
        self.assertEqual(N.BUILD_COMMIT[:8], "4897f076")

    def test_every_measured_request_follows_a_warm_up(self):
        add = joined(addendum())
        data, _ = phase_i()
        servers = [s for (rnd, _, _), rec in data["records"].items() if rnd == "sq1" for s in rec.get("servers") or []]
        answered = sum((s.get("warmup") or {}).get("ok") is True for s in servers)
        self.assertEqual((len(servers), answered), (36, 36))
        self.assertIn(f"all {len(servers)} servers of Phase I's square recorded it as answered", add)
        # the runner writes that record where it sends the warm-up, before a server's measured requests
        src = RUNNER.read_text(encoding="utf-8")
        self.assertIn('inst["warmup"] = {"ok": True}', src)
        self.assertIn('inst["warmup"] = {"ok": False, "error"', src)
        self.assertIn("answers a warm-up request before any measured request", add)
        self.assertIn("the known negative and the described comparisons of texts are made within that state", add)
        # the registered words it explains stand in the generated part
        self.assertIn("one request at a time after a warm-up", joined(generated()))

    def test_phase_ks_requests_are_the_ones_quoted(self):
        add = joined(addendum())
        blocks, prompts = len(K2.schedule()), 100
        total = len(K2.ARMS) * blocks * prompts
        deep = sum(K2.DEPTH[a] >= 2 for a in K2.ARMS) * blocks * prompts
        self.assertEqual((total, deep), (8000, 4000))
        self.assertIn(f"Phase K ran {total:,} requests on the #33778 build at stock clocks, {deep:,} of them at "
                      "depths 2 and 3, without a crash.", add)
        # Phase K's results say so
        text = prereg()
        k = joined(text[text.index("\n### Phase K results, "):text.index("\n" + N.HEADING + "\n")])
        self.assertIn(f"{total:,} of {total:,} requests counted: four arms, twenty blocks, {prompts} prompts", k)
        self.assertIn("No server crashed and nothing hung", k)
        self.assertIn("The card ran at stock clocks", k)

    def test_phase_ns_depths_and_crash_rule(self):
        add = joined(addendum())
        self.assertEqual(N.DEPTHS, (2, 3))
        self.assertIn("Phase N runs one request at a time at depths 2 and 3. A crash is handled by the registered "
                      "crash rule and reported with this reference.", add)
        self.assertIn("\"At temperature 0 MTP changes the text\" in \"Analysis\" is this known behaviour.", add)
        self.assertIn("At temperature 0 MTP changes the text", joined(generated()))


if __name__ == "__main__":
    unittest.main()
