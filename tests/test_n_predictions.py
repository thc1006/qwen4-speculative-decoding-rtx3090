"""Phase N's planning script (analysis/n_predictions.py), the record it reads (docs/weights/n_files.json)
and the section it prints.

The script's output is committed as analysis/n_predictions_output.md, and its `--section` prints
PREREGISTRATION.md's "## Phase N:" section whole: these tests run it again and compare both byte for
byte; check each of its guards over every arm, run and block it covers, in both directions; run the
registered rules over every case; and hold the section to the rules the earlier sections are held to
(every decimal one the output prints, every identifier one a committed file holds or the script names,
the parts a driver reads once each). Three checks read files outside this repository and are skipped
where those are absent: the record against the model files' headers, the build's flags against the
llama.cpp clone at the registered commit, and the qwen3.6 repository's figures against the commit
they are quoted from.
"""
from __future__ import annotations

import contextlib
import datetime
import difflib
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import n_predictions as N  # noqa: E402

OUTPUT = ROOT / "analysis" / "n_predictions_output.md"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
HEADING = re.compile(r"#{1,6}( |$)")
ADDENDUM_HEADING = re.compile(r"### (\d{4}-\d\d-\d\d)\b")
MAIN = Path.home() / "dev/qwen4-speculative-decoding-rtx3090"
CLONE = MAIN / "llama.cpp"
SIBLING = Path.home() / "dev/qwen3.6-speculative-decoding-rtx3090"
RUNNER = ROOT / "bench" / "retest_runner.py"
DRAFT_SEEDS = {"20261218", "20261219"}
# the llama.cpp clone is a partial one: never let a read of it fetch
NO_FETCH = dict(os.environ, GIT_NO_LAZY_FETCH="1")
Q36 = {d: N.arm("qwen36", d) for d in (0, 2, 3)}
Q4 = {d: N.arm("qwen4", d) for d in (0, 2, 3)}


def prereg() -> str:
    return (ROOT / "PREREGISTRATION.md").read_bytes().decode("utf-8")


RESULTS = "### Phase N results, "


def section() -> str:
    """Phase N's section as it stands: from its heading to the blank line before the next `## `, or the end,
    and up to its results; the results' figures are the run's, held by tests/test_n_results.py."""
    text = prereg()
    i = text.find("\n" + N.HEADING + "\n")
    assert i >= 0, "PREREGISTRATION.md has no Phase N section with the script's heading"
    rest = text[i + 1:]
    j = rest.find("\n## ", 1)
    rest = rest if j < 0 else rest[:j]
    k = rest.find("\n" + RESULTS)
    return rest if k < 0 else rest[:k]


def dated(line: str) -> bool:
    m = ADDENDUM_HEADING.match(line)
    if not m:
        return False
    try:
        datetime.date.fromisoformat(m.group(1))
    except ValueError:
        return False
    return True


def joined(text: str) -> str:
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


def runs(fn):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


def load_runner():
    base = {"LLAMA_SERVER_BIN": "/bin/true", "MODEL_TARGET": "/dev/null"}
    keep = {k: v for k, v in os.environ.items()
            if not k.startswith(("BENCH_", "OMP_", "GOMP_", "KMP_", "MODEL_", "LLAMA_"))}
    with mock.patch.dict(os.environ, {**keep, **base}, clear=True):
        spec = importlib.util.spec_from_file_location("rr_n", RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def clone_has(commit: str) -> bool:
    if not (CLONE / ".git").exists():
        return False
    p = subprocess.run(["git", "-C", str(CLONE), "cat-file", "-t", commit], capture_output=True, text=True,
                       env=NO_FETCH)
    return p.returncode == 0 and p.stdout.strip() == "commit"


class TheOutput(unittest.TestCase):
    def test_the_committed_output_is_the_scripts(self):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "n_predictions.py")], cwd=ROOT,
                           capture_output=True, text=True, timeout=300, env=ENV)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, OUTPUT.read_text(encoding="utf-8"))

    def test_it_refuses_results_git_does_not_track(self):
        for rel, fn in ((N.RUN_I, N.load_i1), (N.RUN_M, N.load_m1)):
            with self.subTest(input=rel), mock.patch.object(
                    N, "untracked_or_modified", lambda r, rel=rel: [f"{r}/extra"] if r == rel else []):
                stops(self, fn, "tracked results only")
            with self.subTest(input=rel, clean=True), mock.patch.object(N, "untracked_or_modified", lambda r: []):
                runs(fn)

    def test_a_loader_problem_in_either_run_stops_it(self):
        for mod, fn in ((N.IR, N.load_i1), (N.MR, N.load_m1)):
            real = mod.load
            with self.subTest(run=mod.__name__), \
                    mock.patch.object(mod, "load", lambda d, real=real: dict(real(d), problems=["a problem"])):
                stops(self, fn, "its loader reports problems")

    def test_the_section_states_no_decimal_the_output_lacks(self):
        real = N.section

        def more(v, preds):
            return real(v, preds) + "\nAn extra figure, 9.8765.\n"
        with mock.patch.object(N, "section", more), mock.patch.object(sys, "argv", ["n_predictions.py"]):
            stops(self, N.main, "9.8765")

    def test_a_placeholder_left_in_the_text_stops_it(self):
        stops(self, lambda: N.render(["A sentence with {CAP:,} in it."]), "placeholder")
        stops(self, lambda: N.render(["ok", "and {v['x']}"]), "placeholder")
        self.assertEqual(N.render(['`"stream_options": {"include_usage": true}`']),
                         '`"stream_options": {"include_usage": true}`\n')

    def test_a_report_without_the_line_it_reads_stops_it(self):
        real = N.read
        for rel in (N.H_REPORT, N.M_REPORT, N.J_REPORT):
            with self.subTest(report=rel), mock.patch.object(
                    N, "read", lambda r, rel=rel: "nothing\n" if r == rel else real(r)), \
                    mock.patch.object(N.J2, "read", lambda r, rel=rel: "nothing\n" if r == rel else real(r)):
                stops(self, N.figures, "no line matches")


class TheRuns(unittest.TestCase):
    def doctor(self, mod, edit):
        real = mod.table

        def doctored(attempts, *a, **k):
            tab = {key: dict(v, row=dict(v["row"])) for key, v in real(attempts, *a, **k).items()}
            edit(tab)
            return tab
        return mock.patch.object(mod, "table", doctored)

    def test_a_missing_request_stops_it(self):
        for mod, fn, arms, blocks in ((N.IR, N.load_i1, (*N.I_ARM.values(), N.I_NOSTREAM), (0, 5)),
                                      (N.MR, N.load_m1, tuple(N.I_ARM.values()), (0, 9))):
            order = runs(fn)[1]
            for arm in arms:
                for b in blocks:
                    for t in (order[0], order[-1]):
                        with self.subTest(run=mod.__name__, arm=arm, block=b, tag=t), \
                                self.doctor(mod, lambda tab, k=(arm, b, t): tab.pop(k)):
                            stops(self, fn, "counted")

    def test_a_block_missing_from_every_arm_stops_it(self):
        for mod, fn, b in ((N.IR, N.load_i1, 3), (N.MR, N.load_m1, 7)):
            def drop(tab, b=b):
                for k in [k for k in tab if k[1] == b]:
                    tab.pop(k)
            with self.subTest(run=mod.__name__), self.doctor(mod, drop):
                stops(self, fn, "counted")

    def test_a_prompt_left_out_stops_it(self):
        for mod, fn in ((N.IR, N.load_i1), (N.MR, N.load_m1)):
            with self.subTest(run=mod.__name__), mock.patch.object(mod, "left_out", lambda tab: {"x"}):
                stops(self, fn, "prompts left out")

    def test_a_count_that_differs_between_blocks_stops_it(self):
        rows, order, blocks, _ = runs(N.load_i1)
        for arm in N.I_ARM.values():
            for b in (blocks[0], blocks[-1]):
                doctored = dict(rows)
                k = (arm, b, order[0])
                r = dict(rows[k])
                r["finish_reason"] = "length" if N.ended(r) else "stop"
                r["content"] = "answer"
                doctored[k] = r
                with self.subTest(arm=arm, block=b):
                    stops(self, lambda: N.per_prompt(doctored, arm, order, blocks, N.ended), "differs between blocks")
            with self.subTest(arm=arm, unchanged=True):
                self.assertEqual(len(N.per_prompt(rows, arm, order, blocks, N.ended)), len(order))

    def test_a_text_that_differs_between_blocks_in_phase_i_or_m_stops_it(self):
        for mod, b in ((N.IR, 5), (N.MR, 9)):
            for arm in N.I_ARM.values():
                def edit(tab, arm=arm, b=b):
                    key = next(x for x in tab if x[0] == arm and x[1] == b)
                    tab[key]["row"]["reasoning_content"] = (tab[key]["row"].get("reasoning_content") or "") + " x"
                with self.subTest(run=mod.__name__, arm=arm), self.doctor(mod, edit):
                    stops(self, N.figures, "does not hold there")

    def test_a_crash_in_either_run_stops_it(self):
        for mod in (N.IR, N.MR):
            real = mod.load

            def crashed(d, real=real):
                data = real(d)
                a = dict(data["attempts"][0], crash={"class": "D"}, answered=False, ok=False)
                return dict(data, attempts=data["attempts"] + [a])
            with self.subTest(run=mod.__name__), mock.patch.object(mod, "load", crashed):
                stops(self, N.figures, "recorded crashes")

    def test_runs_that_sent_the_prompts_in_other_orders_stop_it(self):
        real = N.MR.load
        with mock.patch.object(N.MR, "load", lambda d: dict(real(d), order=list(reversed(real(d)["order"])))):
            stops(self, N.figures, "different orders")

    def test_a_second_square_within_the_budget_stops_it(self):
        with mock.patch.object(N, "BUDGET_H", 20.0):
            stops(self, N.figures, "fits the budget")

    def test_ended_is_stop_with_answer_text(self):
        for r, want in (({"finish_reason": "stop", "content": "x"}, True),
                        ({"finish_reason": "length", "content": "x"}, False),
                        ({"finish_reason": "stop", "content": ""}, False),
                        ({"finish_reason": "stop", "content": " \n"}, False),
                        ({"finish_reason": "stop", "content": None}, False)):
            with self.subTest(row=r):
                self.assertEqual(N.ended(r), want)

    def test_the_counts_the_section_quotes(self):
        sec = joined(section())
        self.assertIn("at 512 the responses of 47 and 44 of Phase M's 100 prompts ended with answer text", sec)
        self.assertIn("at 2,048 92 and 94 of Phase I's", sec)
        self.assertIn("in Phase I 6 of the 100 prompts and in Phase M 6 had the same text without speculation "
                      "and at depth 2", sec)
        irows, order, iblocks, _ = runs(N.load_i1)
        mrows, _, mblocks, _ = runs(N.load_m1)
        got = [sum(N.per_prompt(rows, N.I_ARM[d], order, bl, N.ended).values())
               for rows, bl in ((mrows, mblocks), (irows, iblocks)) for d in (0, 2)]
        self.assertEqual(got, [47, 44, 92, 94])
        eq = [sum(all(N.text(rows[(N.I_ARM[2], b, t)]) == N.text(rows[(N.I_ARM[0], b, t)]) for b in bl)
                  for t in order) for rows, bl in ((irows, iblocks), (mrows, mblocks))]
        self.assertEqual(eq, [6, 6])


class ThePilotsShares(unittest.TestCase):
    def test_the_shares_are_phase_is_over_the_pilots_prompts(self):
        rows, order, blocks, _ = runs(N.load_i1)
        sec = joined(section())
        got = []
        for d in N.DEPTHS:
            rs = [rows[(N.I_ARM[d], b, t)] for b in blocks for t in order[:N.PILOT_PROMPTS]]
            acc = sum(r["draft_n_accepted"] for r in rs) / sum(r["draft_n"] for r in rs)
            got.append(f"{N.PILOT_ACCEPT_SHARE * acc:.3f} at depth {d}")
            # over every prompt it would be another share
            al = [rows[(N.I_ARM[d], b, t)] for b in blocks for t in order]
            self.assertNotEqual(f"{acc:.3f}", f"{sum(r['draft_n_accepted'] for r in al) / sum(r['draft_n'] for r in al):.3f}")
        self.assertIn(" and ".join(got), sec)


class TheProbabilities(unittest.TestCase):
    def test_the_estimated_error_widens_what_a_fixed_one_would_give(self):
        _, order, _, _ = runs(N.load_i1)
        rows, _, blocks, _ = runs(N.load_i1)
        c = N.IP.components(rows, N.I_ARM[2], N.I_ARM[0], order, blocks)
        s, df = N.HP.plan(c, len(order), N.BLOCKS)
        t = N.A.t_quantile(1 - (1 - N.Q2_LEVEL) / 2, df)
        mu = math.log(N.WORTH) + t * s           # the lower end at WORTH with a fixed error: 0.5
        fixed = N.IP.phi((mu - math.log(N.WORTH) - t * s) / s)
        self.assertAlmostEqual(fixed, 0.5)
        drawn = N.p_above(mu, c, len(order), N.BLOCKS, N.Q2_LEVEL, N.WORTH)
        self.assertNotAlmostEqual(drawn, fixed, places=3)
        self.assertGreater(N.p_above(mu + 5 * s, c, len(order), N.BLOCKS, N.Q2_LEVEL, N.WORTH), 0.999)
        self.assertLess(N.p_above(mu - 5 * s, c, len(order), N.BLOCKS, N.Q2_LEVEL, N.WORTH), 0.001)

    def test_near_is_the_one_sided_bound_at_098(self):
        rows, order, blocks, _ = runs(N.load_i1)
        c = N.IP.components(rows, N.I_ARM[2], N.I_ARM[3], order, blocks)
        P = len(order)
        self.assertGreater(N.p_near(math.log(1.0), c, P, N.BLOCKS), 0.999)
        self.assertLess(N.p_near(math.log(0.94), c, P, N.BLOCKS), 0.001)
        a, b = (N.p_near(math.log(x), c, P, N.BLOCKS) for x in (0.965, 0.975))
        self.assertLess(a, b)


class TheGrading(unittest.TestCase):
    def test_gsm8k_numbers(self):
        self.assertEqual(N.gsm8k_numbers("to 11{,}500 bottles, or 7,300; -2.5 and .5"), [11500, 7300, -2.5, 0.5])
        self.assertEqual(N.gsm8k_numbers(""), [])
        self.assertEqual(N.gsm8k_numbers(None), [])

    def test_the_two_readings(self):
        cases = [("The answer is 26.", "26", True, True),
                 ("They need $26 more to reach their goal of $200.", "26", False, True),
                 ("**7,300** bottles (from 4,200 to 11{,}500)", "7300", False, True),
                 ("The answer is 7,300", "7300", True, True),
                 ("The answer is 27.", "26", False, False),
                 ("It is 126.", "26", False, False),
                 ("", "26", False, False), ("no number", "26", False, False),
                 ("-3", "-3", True, True), ("2.50", "2.5", True, True)]
        for text, ans, strict, lenient in cases:
            with self.subTest(text=text):
                self.assertEqual((N.gsm8k_strict(text, ans), N.gsm8k_lenient(text, ans)), (strict, lenient))

    def test_python_blocks(self):
        text = "a\n```python\ndef f():\n    return 1\n```\nb\n```\n>>> f()\n```\n```python\nprint(f())\n```\n```python\nopen"
        self.assertEqual(N.python_blocks(text), ["def f():\n    return 1", "print(f())"])
        self.assertEqual(N.python_blocks("```py\nx\n```"), [])
        self.assertEqual(N.python_blocks("```python\nx = 1"), [])
        self.assertEqual(N.python_blocks(None), [])

    def test_the_code_graded(self):
        task = "from typing import List\n\n\ndef f(x: List[int]) -> int:\n    \"\"\"doc\"\"\"\n"
        sol = "def f(x):\n    return 1"
        # a solution followed by a usage block: the solution, after the task's imports
        got = N.humaneval_code(f"```python\n{sol}\n```\nUsage:\n```python\nprint(f([1]))\n```", "f", task)
        self.assertEqual(got, "from typing import List\n" + sol + "\n")
        # two solutions: the last one
        got = N.humaneval_code(f"```python\ndef f(x):\n    return 0\n```\n```python\n{sol}\n```", "f", task)
        self.assertEqual(got, "from typing import List\n" + sol + "\n")
        # a body alone: appended to the task's prompt
        self.assertEqual(N.humaneval_code("```python\n    return 1\n```", "f", task), task + "    return 1\n")
        # another function's def is no def of the entry point
        self.assertEqual(N.humaneval_code("```python\ndef f2(x):\n    return 1\n```", "f", task),
                         task + "def f2(x):\n    return 1\n")
        # a doctest in a block without the label, and nothing else: no Python block
        self.assertIsNone(N.humaneval_code("```\n>>> f([1])\n1\n```", "f", task))
        self.assertIsNone(N.humaneval_code("no code", "f", task))

    def test_phase_is_responses_under_each_rule(self):
        sec = joined(section())
        self.assertIn("the strict reading passes 8, 7 and 7 of 10 (no speculation, depths 2 and 3) and the lenient "
                      "one 10, 10 and 10", sec)
        self.assertIn("it defines the entry point in 4, 4 and 2 of 10 responses", sec)
        self.assertIn("while some block defines it in 10, 10 and 10", sec)
        rows, order, blocks, _ = runs(N.load_i1)
        ans = json.loads((ROOT / N.ANSWERS).read_text())
        self.assertEqual((len(ans["gsm8k"]), len(ans["humaneval"])), (10, 10))
        for d, want in ((0, (8, 10, 4, 10)), (2, (7, 10, 4, 10)), (3, (7, 10, 2, 10))):
            c = {t: rows[(N.I_ARM[d], 0, t)].get("content") or "" for t in order}
            got = (sum(N.gsm8k_strict(c[t], a) for t, a in ans["gsm8k"].items()),
                   sum(N.gsm8k_lenient(c[t], a) for t, a in ans["gsm8k"].items()),
                   sum(bool(N.python_blocks(c[t])) and N.defines(N.python_blocks(c[t])[-1], e)
                       for t, e in ans["humaneval"].items()),
                   sum(N.defines(N.humaneval_code(c[t], e, "") or "", e) for t, e in ans["humaneval"].items()))
            with self.subTest(depth=d):
                self.assertEqual(got, want)

    def test_answers_for_other_prompts_stop_it(self):
        real = N.read
        r = json.loads(real(N.ANSWERS))
        for key in ("gsm8k", "humaneval"):
            bad = json.loads(json.dumps(r))
            bad[key].pop(sorted(bad[key])[0])
            with self.subTest(key=key), mock.patch.object(
                    N, "read", lambda rel, bad=bad: json.dumps(bad) if rel == N.ANSWERS else real(rel)):
                stops(self, N.figures, "not the ten math and the ten code prompts")

    @unittest.skipUnless((MAIN / "bench/h_build/sources/gsm8k_test.jsonl").exists(), "the pinned sources are not cached")
    def test_the_answers_are_the_pinned_sources(self):
        p = subprocess.run([sys.executable, str(ROOT / N.ANSWERS_SCRIPT)], cwd=ROOT, capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, (ROOT / N.ANSWERS).read_text())


class TheArgv(unittest.TestCase):
    def test_phase_is_argv_and_qwen36s(self):
        _, _, _, data = runs(N.load_i1)
        base, mtp, d3 = (N.argv_of(data, N.I_ARM[d]) for d in (0, 2, 3))
        self.assertEqual(mtp[:len(base)], base)
        self.assertEqual(mtp[len(base):], ["--spec-draft-n-max", "2", "--spec-draft-n-min", "1", "--spec-type",
                                           "draft-mtp"])
        self.assertEqual(d3[len(base):], N.depth_argv(mtp[len(base):], 3))
        self.assertEqual(N.depth_argv(mtp[len(base):], 3)[:2], ["--spec-draft-n-max", "3"])
        q36 = N.qwen36_argv(base)
        i = base.index("-ot")
        self.assertEqual(q36, base[:i] + base[i + 2:])
        self.assertNotIn("per_layer_token_embd=CPU", q36)
        for flag in ("-m", "--host", "--port"):
            self.assertNotIn(flag, base)

    def test_an_argv_without_qwen4s_flag_is_refused(self):
        stops(self, lambda: N.qwen36_argv(["-c", "16384", "--jinja"]), "lacks")
        stops(self, lambda: N.qwen36_argv(["-ot", "other=CPU"]), "lacks")

    def test_servers_with_two_argvs_are_refused(self):
        _, _, _, data = runs(N.load_i1)
        for arm in N.I_ARM.values():
            recs = {k: dict(v) for k, v in data["records"].items()}
            k = next(x for x in recs if x[1] == arm)
            srv = [dict(s) for s in recs[k]["servers"]]
            srv[0]["argv"] = srv[0]["argv"] + ["--extra"]
            recs[k] = dict(recs[k], servers=srv)
            with self.subTest(arm=arm):
                stops(self, lambda: N.argv_of(dict(data, records=recs), arm), "not one")

    def test_a_depth_3_argv_other_than_depth_2s_stops_it(self):
        real = N.argv_of

        def other(data, a):
            v = real(data, a)
            return v + ["--spec-draft-p-split", "0.5"] if a == N.I_ARM[3] else v
        with mock.patch.object(N, "argv_of", other):
            stops(self, N.figures, "depth 3's argv")

    @unittest.skipUnless(clone_has(N.BUILD_COMMIT), "the llama.cpp clone does not hold the registered commit")
    def test_the_build_holds_every_flag_and_both_mtp_graphs(self):
        def show(rel):
            p = subprocess.run(["git", "-C", str(CLONE), "show", f"{N.BUILD_COMMIT}:{rel}"], capture_output=True,
                               text=True, timeout=60, env=NO_FETCH)
            self.assertEqual(p.returncode, 0, p.stderr)
            return p.stdout
        args = show("common/arg.cpp")
        _, _, _, data = runs(N.load_i1)
        flags = {x for d in (0, 2, 3) for x in N.argv_of(data, N.I_ARM[d]) if x.startswith("-")}
        for f in sorted(flags):
            with self.subTest(flag=f):
                self.assertIn(f'"{f}"', args)
        self.assertNotIn('"--no-such-flag-here"', args)
        self.assertIn("graph_mtp", show("src/models/qwen35moe.cpp"))
        self.assertIn('"draft-mtp"', show("common/speculative.cpp"))
        vocab = show("src/llama-vocab.cpp").splitlines()
        self.assertIn('tokenizer_pre == "qwen35"', vocab[2608])
        self.assertIn('tokenizer_pre == "qwen4"', vocab[2612])
        self.assertEqual([vocab[2609].strip(), vocab[2613].strip()], ["pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;"] * 2)
        self.assertEqual(vocab[N.IGNORE_MERGES_LINE - 1].strip(), "ignore_merges = true;")
        self.assertNotIn("ignore_merges", "".join(vocab[N.VOCAB_LINES[0] - 1:N.IGNORE_MERGES_LINE - 2]))
        self.assertEqual(vocab[N.VOCAB_LINES[1] - 1].strip(), "clean_spaces = false;")
        self.assertIn(N.D2T_LOG, show("src/models/qwen35moe.cpp"))
        p = subprocess.run(["git", "-C", str(CLONE), "merge-base", "--is-ancestor",
                            "0a069810e605f3d5486bfea489164dba46647614", N.BUILD_COMMIT], env=NO_FETCH)
        self.assertEqual(p.returncode, 0, "the build does not hold #33778")


class TheFiles(unittest.TestCase):
    def record(self) -> dict:
        return json.loads((ROOT / N.FILES).read_text(encoding="utf-8"))

    def broken(self, edit, why):
        r = self.record()
        edit(r)
        real = N.read

        def read(rel):
            return json.dumps(r) if rel == N.FILES else real(rel)
        with mock.patch.object(N, "read", read):
            stops(self, N.files, why)

    def test_the_record_passes(self):
        r = N.files()
        self.assertEqual((r["qwen36"]["architecture"], r["qwen4"]["architecture"]), ("qwen35moe", "qwen4exp"))

    def test_each_check_refuses_a_broken_record(self):
        def setk(k, key, val):
            return lambda r: r[k].update({key: val})
        cases = [
            (setk("qwen4", "sha256", "0" * 64), "not the new file"),
            (setk("qwen4", "bytes", 1), "not the new file"),
            (setk("qwen4", "architecture", "qwen35moe"), "architectures"),
            (setk("qwen36", "architecture", "qwen3moe"), "architectures"),
            (setk("qwen36", "sha256", "xyz"), "sha256 is not one"),
            (setk("qwen4", "rendered", "<|im_start|>assistant\n<think>"), "system turn"),
            (lambda r: r["qwen36"].update(rendered=N.EFFORT + r["qwen36"]["rendered"]), "system turn"),
            (lambda r: r.update(same_tokenizer=False), "tokenizers"),
        ]
        for k in N.MODELS:
            cases += [(setk(k, "nextn_predict_layers", 0), "no MTP layer"),
                      (setk(k, "mtp_layer", []), "no MTP layer"),
                      (lambda r, k=k: r[k]["groups"].pop("MTP layer"), "no MTP layer"),
                      (setk(k, "generation_opening", "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
                       "does not open thinking")]
        for edit, why in cases:
            with self.subTest(why=why):
                self.broken(edit, why)

    def test_the_section_states_the_records_files_and_bits(self):
        r, sec = self.record(), joined(section())
        for k in N.MODELS:
            x = r[k]
            with self.subTest(model=k):
                self.assertEqual(sec.count(f"`{x['path']}`, sha256 `{x['sha256']}`, {x['bytes']:,} bytes"), 1)
        self.assertIn(f"`{r['qwen36']['repo']}` at revision {r['qwen36']['revision']}", sec)
        for gone in ("models/qwen36/", "Q4_K_XL.gguf", "Qwen3.5-0.8B"):
            self.assertNotIn(gone, sec)
        b = {(k, g): N.bpw(v) for k in N.MODELS for g, v in r[k]["groups"].items()}
        self.assertIn(f"routed experts {b[('qwen36', 'routed experts')]:.2f} against "
                      f"{b[('qwen4', 'routed experts')]:.2f}", sec)
        self.assertIn(f"the MTP layer {b[('qwen36', 'MTP layer')]:.2f} against {b[('qwen4', 'MTP layer')]:.2f}", sec)
        self.assertIn("Qwen3.6's routed gate and up experts are IQ3_S in 39 of its 40 main layers; Qwen4's are "
                      "IQ4_XS in 40 of 40", sec)
        self.assertEqual(r["qwen36"]["routed_experts_by_layer"]["ffn_up_exps"].get("IQ3_S"), 39)

    def test_bits_per_weight(self):
        self.assertEqual(N.bpw({"bytes": 17, "elements": 32}), 4.25)

    @unittest.skipUnless((MAIN / "models/qwen36-mtp/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf").exists()
                         and (MAIN / "models/UD-IQ4_XS-mtp1207").exists(), "the model files are not on this host")
    def test_the_record_is_what_the_files_hold(self):
        p = subprocess.run([sys.executable, str(ROOT / N.FILES_SCRIPT)], cwd=ROOT, capture_output=True, text=True,
                           timeout=600)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), self.record())


class TheSchedule(unittest.TestCase):
    def test_the_square_is_the_runners(self):
        rr = load_runner()
        self.assertEqual(N.schedule(), rr.williams_square(list(N.ARMS), N.SEED))
        self.assertNotEqual(N.schedule(), rr.williams_square(list(N.ARMS), N.SEED + 1))

    def test_the_schedule_is_balanced_and_its_check_sees_each_imbalance(self):
        sq = N.schedule()
        self.assertEqual(len(sq), N.BLOCKS)
        N.check_schedule(sq)
        self.assertEqual(N.balance_problems(sq), [])
        n = len(N.ARMS)
        for i in range(n):
            for j in range(n - 1):
                bad = [list(r) for r in sq]
                bad[i][j], bad[i][j + 1] = bad[i][j + 1], bad[i][j]
                with self.subTest(row=i, swap=j):
                    found = N.balance_problems(bad)
                    self.assertTrue(any("takes positions" in x for x in found), found)
                    self.assertTrue(any("before" in x for x in found), found)
                    stops(self, lambda b=bad: N.check_schedule(b), "not balanced")
        # a square that balances positions and not adjacencies: the cyclic one
        cyc = [[N.ARMS[(i + j) % n] for j in range(n)] for i in range(n)]
        found = N.balance_problems(cyc)
        self.assertTrue(any("before" in x for x in found))
        self.assertFalse(any("takes positions" in x for x in found))

    def test_the_output_lists_the_blocks(self):
        out = OUTPUT.read_text(encoding="utf-8")
        rows = re.findall(r"^\| (\d+) \| ((?:baseline|spec)-.+) \|$", out, re.M)
        self.assertEqual([r[1].split(", ") for r in rows], N.schedule())
        self.assertEqual([int(r[0]) for r in rows], list(range(1, N.BLOCKS + 1)))

    def test_the_model_file_changes(self):
        self.assertEqual(N.switches([[Q36[0], Q36[2], Q36[3], Q4[0], Q4[2], Q4[3]]]), 1)
        self.assertEqual(N.switches([[Q36[0], Q4[0], Q36[2], Q4[2]]]), 3)
        self.assertEqual(N.switches([[Q4[2], Q4[0]], [Q36[0], Q36[3]]]), 1)


class TheRules(unittest.TestCase):
    def test_min_blocks(self):
        self.assertEqual([N.min_blocks(b) for b in (4, 6, 8)], [3, 5, 6])

    def test_the_verdicts(self):
        for lo, hi, want in ((1.01, 1.2, "faster"), (0.8, 0.99, "slower"), (0.99, 1.01, "not shown"),
                             (1.0, 1.1, "not shown"), (0.9, 1.0, "not shown")):
            with self.subTest(lo=lo, hi=hi):
                self.assertEqual(N.verdict(lo, hi), want)
        self.assertTrue(N.eligible(1.0101))
        self.assertFalse(N.eligible(1.01))
        self.assertFalse(N.eligible(1.005))

    def test_the_choice_over_every_case(self):
        e23, e32 = {2: 1.44, 3: 1.45}, {2: 1.45, 3: 1.44}
        both, only2, only3, none = {2: True, 3: True}, {2: True, 3: False}, {2: False, 3: True}, {}
        cases = [
            (e23, both, 0.99, 2),        # depth 3 the reference, depth 2 near
            (e23, both, 0.98, 2),        # the bound at 0.98 is near
            (e23, both, 0.9799, 3),      # depth 2 shown more than 2 % slower
            (e23, both, None, 2),        # the comparison not judged: nothing shown
            (e32, both, 0.9, 2),         # depth 2 the reference
            ({2: 1.44, 3: 1.44}, both, 0.9, 2),
            (e23, only2, 0.9, 2), (e23, only3, 0.99, 3), (e32, only3, 0.99, 3),
            (e23, none, 0.9, 0), (e32, {2: False, 3: False}, 0.9, 0),
        ]
        for est, elig, up, want in cases:
            with self.subTest(est=est, elig=elig, upper=up):
                self.assertEqual(N.choose(est, elig, up), want)

    def test_q1_and_q3_speak_of_both_only_when_both_agree(self):
        vs = ("faster", "slower", "not shown")
        for a in vs:
            for b in vs:
                with self.subTest(q1=a, q3=b):
                    self.assertEqual(N.both(a, b), a if a == b and a != "not shown" else None)

    def test_the_known_negative_by_pair(self):
        self.assertEqual(N.kn_pair(["x"] * 6, 6), "same")
        self.assertEqual(N.kn_pair(["x"] * 5, 6), "same")
        self.assertEqual(N.kn_pair(["x"] * 4 + ["y"], 6), "differs")
        self.assertEqual(N.kn_pair(["x"] * 4, 6), "not judged")

    def test_the_known_negative_over_the_arms(self):
        ok = {a: ["same"] * 100 for a in N.ARMS}
        self.assertTrue(N.kn_holds(ok))
        for a in N.ARMS:
            with self.subTest(arm=a):
                # six of 600 judged pairs may differ, seven may not
                six = dict(ok, **{a: ["differs"] * 6 + ["same"] * 94})
                self.assertTrue(N.kn_holds(six))
                seven = dict(ok, **{a: ["differs"] * 7 + ["same"] * 93})
                self.assertFalse(N.kn_holds(seven))
                edge = dict(ok, **{a: ["not judged"] * N.MAX_OUT + ["same"] * (100 - N.MAX_OUT)})
                self.assertTrue(N.kn_holds(edge))
                over = dict(ok, **{a: ["not judged"] * (N.MAX_OUT + 1) + ["same"] * (99 - N.MAX_OUT)})
                self.assertIsNone(N.kn_holds(over))
        stops(self, lambda: N.kn_holds({N.ARMS[0]: ["same"]}), "not the six arms")

    def test_a_range_is_scored_on_the_rounded_estimate(self):
        self.assertTrue(N.in_range(1.4349, 1.3856, 1.4893))
        self.assertTrue(N.in_range(1.385, 1.3856, 1.4893))       # rounds half up to 1.39
        self.assertFalse(N.in_range(1.3849, 1.3856, 1.4893))
        self.assertTrue(N.in_range(1.4949, 1.3856, 1.4893))
        self.assertFalse(N.in_range(1.495, 1.3856, 1.4893))

    def test_the_sibling_figures_read_as_ratios(self):
        self.assertAlmostEqual(N.gain("+22.7 %"), 1.227)
        self.assertAlmostEqual(N.gain("-3.0 %"), 0.97)
        stops(self, lambda: N.gain("22.7"), "not a change")

    def test_the_arms_are_named_by_model_depth_and_build(self):
        self.assertEqual(N.ARMS, ("baseline-u4897f07-qwen36", "spec-mtpe-n2-u4897f07-qwen36",
                                  "spec-mtpe-n3-u4897f07-qwen36", "baseline-u4897f07-mtp1207",
                                  "spec-mtpe-n2-u4897f07-mtp1207", "spec-mtpe-n3-u4897f07-mtp1207"))
        self.assertEqual(N.I_ARM, {0: "baseline-pr33778-mtp1207", 2: "spec-mtpe-n2-pr33778-mtp1207",
                                   3: "spec-mtpe-n3-pr33778-mtp1207"})


class TheSection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = subprocess.run([sys.executable, str(ROOT / "analysis" / "n_predictions.py"), "--section"], cwd=ROOT,
                           capture_output=True, timeout=300, env=ENV)
        cls.rc, cls.err, cls.sec = p.returncode, p.stderr.decode("utf-8", "replace"), p.stdout.decode("utf-8")

    def setUp(self):
        self.assertEqual(self.rc, 0, self.err)

    def test_the_section_is_the_scripts(self):
        mine = section()[:len(self.sec)]
        rest = section()[len(self.sec):]
        if rest:
            self.assertTrue(rest.startswith("\n### "), rest[:60])
            heads = [x for x in rest.splitlines() if HEADING.match(x)]
            self.assertTrue(heads and dated(heads[0]), heads[:1])
            self.assertEqual([x for x in heads if not dated(x)], [])
        if mine != self.sec:
            diff = "\n".join(difflib.unified_diff(self.sec.splitlines(), mine.splitlines(), "the script's",
                                                  "PREREGISTRATION.md", lineterm="", n=1))
            self.fail("Phase N's section is not the script's:\n" + diff)

    def test_the_section_follows_phase_k_and_stands_apart(self):
        text = prereg()
        i = text.index("\n" + N.HEADING + "\n")
        self.assertEqual(text[i - 1:i + 1], "\n\n")
        self.assertNotEqual(text[i - 2:i - 1], "\n")
        self.assertEqual(text.count("\n## Phase N:"), 1)
        before = text[:i]
        self.assertEqual(before.rfind("\n## "), before.rfind("\n## Phase K:"))
        after = text[i + 1 + len(section()):]
        # nothing after it but its results and erratum, then Phase P's section, the cross-phase appendix
        # analysis/disclosures.py prints and the sections of Phases Q, R, S, T, V and, last, W: the next phase widens
        # this to its own heading, as this phase did Phase K's
        self.assertTrue(after.startswith("\n" + RESULTS), after[:40])
        self.assertEqual(re.findall(r"\n(## .*)", after),
                         ["## Phase P: thinking off, and requests in flight, on Phase N's build",
                          "## Appendix, 2026-12-22: builds, files and clock states across phases",
                          "## Phase Q: MTP at the file's default sampling, on Phase N's build",
                          "## Phase R: the settings for thinking off and for requests in flight, at stock clocks on Phase N's build",
                          "## Phase S: the README's draft depth on prompts no run has used, at stock clocks on Phase N's build",
                         "## Phase T: Phase S's single-request conditions on a second host",
                          "## Phase V: draft depth with two and four requests in flight, thinking on and off, on prompts no run has used",
                          "## Phase W: draft depth across the card's clocks (registered before the run)"])

    def test_every_decimal_in_the_section_is_one_the_output_prints(self):
        out = set(DECIMAL.findall(OUTPUT.read_text(encoding="utf-8")))
        self.assertEqual(sorted(set(DECIMAL.findall(section())) - out), [])

    def test_the_predictions_are_the_outputs_word_for_word(self):
        out = OUTPUT.read_text(encoding="utf-8")
        listed = re.search(r"^## Predictions, as registered\n\n(1\. .*?)\n*\Z", out, re.M | re.S)
        mine = re.search(r"^(1\. The known negative holds.*?)\n\nPrediction 1 is scored", section(), re.M | re.S)
        self.assertIsNotNone(listed)
        self.assertIsNotNone(mine)
        self.assertEqual(joined(mine.group(1)), joined(listed.group(1)))
        self.assertEqual(len(re.findall(r"^\d\. ", mine.group(1), re.M)), 6)

    def test_the_parts_a_driver_reads_stand_once(self):
        sec = joined(section())
        sha = hashlib.sha256((ROOT / N.PROMPTS).read_bytes()).hexdigest()
        self.assertEqual(re.findall(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`", sec), [sha])
        self.assertEqual(re.findall(r"A request unanswered within (\d+) s while its server lives is a hang", sec),
                         [str(N.HANG_S)])
        # no build record's sha256 in the generated part: the dated addendum gives the new one, once
        self.assertEqual(re.findall(r"PROVENANCE\.txt` \(sha256", joined(section()[:len(self.sec)])), [])
        self.assertLessEqual(len(re.findall(r"PROVENANCE\.txt` \(sha256", sec)), 1)
        self.assertIn(f"`{N.BUILD_RECORD}`", sec)
        got = re.findall(r"`(models/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.gguf)`, sha256 `([0-9a-f]{64})`, ([0-9,]+) bytes",
                         sec)
        r = json.loads((ROOT / N.FILES).read_text(encoding="utf-8"))
        w = json.loads((ROOT / N.WEIGHTS).read_text(encoding="utf-8"))
        want = [(r["qwen36"]["path"], r["qwen36"]["sha256"], r["qwen36"]["bytes"]),
                (r["qwen4"]["path"], r["qwen4"]["sha256"], r["qwen4"]["bytes"])]
        self.assertEqual([(p, h, int(n.replace(",", ""))) for p, h, n in got], want)
        # the second file in a form of its own, so that no earlier section's form appears twice in the file
        two = re.findall(r"its second file, in the same directory, is `(models/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.gguf)`, "
                         r"whose sha256 is `([0-9a-f]{64})` and size ([0-9,]+) bytes", sec)
        self.assertEqual([(p, h, int(n.replace(",", ""))) for p, h, n in two],
                         [("models/" + w["shard2_link"]["new"], w["listing"][w["old_rev"]][w["shard2_link"]["old"]]["oid"],
                           w["shard2_link"]["size"])])
        self.assertEqual(len(re.findall(r"`models/UD-IQ4_XS-mtp1207/[A-Za-z0-9_.-]+-00001-of-00002\.gguf`, sha256 "
                                        r"`[0-9a-f]{64}`, [0-9,]+ bytes", sec)), 1)
        self.assertNotIn("models/UD-IQ4_XS/", sec)
        self.assertNotIn(w["old_oid"], sec)

    def test_every_identifier_in_phase_n_is_in_a_committed_file_or_the_script(self):
        held = "".join((ROOT / rel).read_text(encoding="utf-8") for rel in (
            "docs/builds/a274a3948-pr33778.PROVENANCE.txt", N.WEIGHTS, N.FILES, "PROVENANCE.txt", N.BUILD_RECORD))
        hashed = {hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in (N.PROMPTS, N.BUILD_RECORD)}
        ids = set(re.findall(r"\b[0-9a-f]{40}\b|\b[0-9a-f]{64}\b", section()))
        # the two commits, the Qwen3.6 file's sha256 and revision, Qwen4's two files' and the prompt file's;
        # and, from the build's addendum, the record's sha256 and the build's tree
        self.assertEqual(len(ids), 9)
        named = {N.SIBLING_COMMIT, N.BUILD_COMMIT}
        self.assertEqual(sorted(i for i in ids if i not in held and i not in hashed and i not in named), [])
        self.assertTrue(named <= ids)
        # the short upstream commits are the script's, each once
        for c, pr, _ in N.UPSTREAM:
            with self.subTest(commit=c):
                self.assertEqual(joined(section()).count(f"{c} ({pr})"), 1)

    def test_the_section_fits_78_columns(self):
        self.assertEqual([x for x in section().splitlines()[1:] if len(x) > 78], [])

    def test_the_arms_levels_and_counts_are_the_scripts(self):
        sec = joined(section())
        for a in N.ARMS:
            with self.subTest(arm=a):
                self.assertIn(f"`{a}`", sec)
        self.assertIn(f"`max_tokens` {N.CAP}", sec)
        self.assertIn(f"`{Q4[0]}` against `{Q36[0]}`, {N.lv(N.Q1_LEVEL)} %", sec)
        self.assertIn(f"depth 2 and depth 3 against its own no speculation, {N.lv(N.Q2_LEVEL)} % (Bonferroni over "
                      "the four)", sec)
        self.assertIn(f"a one-sided {N.lv(N.CHOICE_ONE_SIDED)} % upper bound below {N.NEAR} (Phase A's 95 %, "
                      "Bonferroni over the two models)", sec)
        self.assertIn(f"Qwen4's setting's arm against Qwen3.6's, {N.lv(N.Q3_LEVEL)} %", sec)
        self.assertIn(f"over the blocks in which all four requests counted, {N.lv(N.Q4_LEVEL)} %", sec)
        self.assertIn(f"a depth is eligible when its lower end lies above {N.WORTH}", sec)
        self.assertIn(f"`random.Random({N.SEED})`", sec)
        self.assertIn(f"{N.min_blocks(N.BLOCKS)} of the {N.BLOCKS} blocks in which every request it uses counted",
                      sec)
        self.assertIn(f"with more than {N.MAX_OUT} of the 100 prompts left out or short of blocks it is not judged",
                      sec)
        self.assertIn(f"at most {100 * N.KN_SHARE:.0f} % of those judged", sec)
        self.assertIn(f"the namespace's first process is killed at {N.GRADE_TIMEOUT_S} s", sec)
        self.assertIn(f"peak memory at least {N.MARGIN_MIB} MiB under the {N.CUDA_MIB:,} MiB CUDA reports", sec)
        self.assertIn("a Qwen3.6 arm runs its Qwen4 counterpart's without `-ot per_layer_token_embd=CPU`", sec)
        self.assertIn(f"\"{N.EFFORT}\"", sec)
        self.assertIn(f"Upstream llama.cpp at commit {N.BUILD_COMMIT} ({N.BUILD_DATE})", sec)
        self.assertIn(f"in `{N.SANDBOX}`, where `/` is remounted read-only (a bind remount), `$HOME`, `/tmp`, "
                      "`/dev/shm` and `/run/user/<uid>` are each covered by a read-only empty tmpfs", sec)
        self.assertIn(f"the working directory is a writable tmpfs of {N.SANDBOX_WORK_MIB} MiB", sec)
        self.assertIn(f"under limits, set inside the namespace, of {N.RLIMIT_AS_GIB} GiB of address space, "
                      f"{N.RLIMIT_NPROC} processes and {N.RLIMIT_FSIZE_MIB} MiB a file written", sec)
        self.assertIn(f"its numbers are the matches of `{N.GSM8K_NUMBER}`, commas removed", sec)
        self.assertIn("neither alone is called correct", sec)
        self.assertIn(f"no Qwen3.6 server's log holds \"{N.D2T_LOG}\"", sec)
        self.assertIn(f"accepts at least {N.PILOT_ACCEPT_SHARE} times Qwen4's share", sec)
        self.assertIn(f"`{N.VOCAB_FILE}` {N.VOCAB_LINES[0]} to {N.VOCAB_LINES[1]} at its commit", sec)
        self.assertIn(f"`ignore_merges` (line {N.IGNORE_MERGES_LINE})", sec)

    def test_the_registered_constants(self):
        self.assertEqual((N.ALPHA, N.WORTH, N.NEAR, N.MIN_SHARE, N.MAX_OUT, N.KN_SHARE, N.HANG_S, N.CAP, N.DEPTHS),
                         (0.05, 1.01, 0.98, 0.75, 10, 0.01, 120, 2048, (2, 3)))
        self.assertEqual((N.SEED, N.BLOCKS, N.BUDGET_H, N.VERDICT_P), (20261225, 6, 8.0, 0.8))
        self.assertEqual((N.GRADE_TIMEOUT_S, N.PILOT_PROMPTS, N.MARGIN_MIB, N.CUDA_MIB), (10, 2, 512, 24123))
        self.assertEqual(N.BUILD_COMMIT, "4897f076248f6198d9d1f0679f5c2219156f9aa8")
        self.assertAlmostEqual(N.Q1_LEVEL, 0.95)
        self.assertAlmostEqual(N.Q2_LEVEL, 0.9875)
        self.assertAlmostEqual(N.CHOICE_ONE_SIDED, 0.975)
        self.assertAlmostEqual(N.CHOICE_TWO_SIDED, 0.95)
        self.assertAlmostEqual(N.Q3_LEVEL, 0.95)
        self.assertAlmostEqual(N.Q4_LEVEL, 0.95)
        self.assertEqual(N.Q4_FLAG, ["-ot", "per_layer_token_embd=CPU"])
        self.assertEqual((N.PILOT_ACCEPT_SHARE, N.SANDBOX, N.RLIMIT_AS_GIB, N.RLIMIT_NPROC, N.RLIMIT_FSIZE_MIB),
                         (0.5, "unshare -r -n -m -p -f --kill-child --mount-proc", 2, 64, 16))
        self.assertEqual((N.SANDBOX_COVERED, N.SANDBOX_WORK_MIB, N.LATEX_COMMA),
                         (("$HOME", "/tmp", "/dev/shm", "/run/user/<uid>"), 64, "{,}"))
        self.assertEqual((N.PY_OPEN, N.PY_CLOSE), (r"^```python\s*$", r"^```\s*$"))
        self.assertEqual((N.VOCAB_FILE, N.VOCAB_LINES, N.IGNORE_MERGES_LINE), ("src/llama-vocab.cpp", (2609, 2616), 2615))
        self.assertEqual(N.GSM8K_NUMBER, r"-?[\d,]*\.?\d+")
        self.assertEqual(N.D2T_LOG, "QWEN MTP using d2t draft-vocab trim")

    def test_the_predictions_ranges_are_the_scripts(self):
        sec = joined(section())
        irows, order, iblocks, _ = runs(N.load_i1)
        mrows, _, mblocks, _ = runs(N.load_m1)
        head = {d: float(re.search(rf"^\| head \| depth {d} \| \d+ \| \d+ \| ([0-9.]+) \|",
                                   (ROOT / N.M_REPORT).read_text(), re.M).group(1)) for d in (2, 3)}
        rng = {}
        for d in (2, 3):
            e = sorted((N.estimate(irows, N.I_ARM[d], N.I_ARM[0], order, iblocks),
                        N.estimate(mrows, N.I_ARM[d], N.I_ARM[0], order, mblocks)))
            rng[d] = (e[0] / head[d], e[1] * head[d])
        e23 = sorted((N.estimate(irows, N.I_ARM[2], N.I_ARM[3], order, iblocks),
                      N.estimate(mrows, N.I_ARM[2], N.I_ARM[3], order, mblocks)))
        w23 = head[3] / head[2]
        pp = sorted(N.estimate(r, N.I_ARM[2], N.I_ARM[0], order, b) / N.pooled(r, N.I_ARM[2], N.I_ARM[0], order, b)
                    for r, b in ((irows, iblocks), (mrows, mblocks)))
        g = sorted(N.gain(x[0]) for x in N.SIBLING_MTP2)
        spread = N.gain("+26.7 %") / N.gain("+17.3 %")
        q36 = (g[0] / spread, g[-1] * pp[1] * spread)
        self.assertIn(f"depth 2 rounds to {N.span(*rng[2])} and depth 3 to {N.span(*rng[3])}", sec)
        self.assertIn(f"3. Qwen4's setting is not predicted: depth 2 over depth 3 rounds to "
                      f"{N.span(e23[0] / w23, e23[1] * w23)}.", sec)
        self.assertIn(f"rounding to {N.span(*q36)}.", sec)
        self.assertIn(f"Qwen4's gain over Qwen3.6's rounds to {N.span(rng[2][0] / q36[1], rng[2][1] / q36[0])}; its "
                      "direction is not predicted", sec)
        self.assertIn("6. Q1 and Q3: no direction is predicted, nor Qwen3.6's gain at depth 3 or its setting.", sec)

    def test_each_prediction_is_printed_as_its_probabilities_allow(self):
        base = {"q4_rng": {2: (1.3, 1.5), 3: (1.3, 1.6)}, "rng23": (0.92, 1.07), "q36_lo": 1.16, "q36_hi": 1.45,
                "q4d_rng": (0.95, 1.29)}
        keys = (("q4", 2), ("q4", 3), "choice", ("q36", 2), "q4d")
        for k in keys:
            for val in (True, False):
                ok = {x: (val if x == k else True) for x in keys}
                with self.subTest(key=k, ok=val):
                    text = "\n".join(N.predictions(dict(base, ok=ok)))
                    if k in (("q4", 2), ("q4", 3)):
                        self.assertEqual("each more than 1 % faster" in text, val)
                    elif k == "choice":
                        self.assertEqual("setting by Phase A's rule is depth 2" in text, val)
                    elif k == ("q36", 2):
                        self.assertEqual("depth 2 is more than 1 % faster than no speculation, rounding" in text, val)
                    else:
                        self.assertEqual("and is shown larger" in text, val)

    def test_the_seed_is_new(self):
        text = prereg()
        others = set(re.findall(r"\bseed (2026\d{4})\b", joined(text[:text.index(N.HEADING)])))
        # every other run's seed; n1's own, in analysis/d_report.py, is this phase's
        others |= {str(v["seed"]) for k, v in D.RUNS.items() if k != "n1"}
        self.assertEqual(D.RUNS["n1"]["seed"], N.SEED)
        others |= DRAFT_SEEDS
        self.assertNotIn(str(N.SEED), others)
        self.assertNotIn(f"Random({N.SEED})", text[:text.index(N.HEADING)])

    def test_the_harness_list_holds_its_items(self):
        sec = joined(section())
        harness = sec[sec.index("**What the harness must do.**"):sec.index("**Not in this phase.**")]
        for item in (f"Build {N.BUILD_COMMIT} with Phase H's build steps", "dated addendum",
                     "`D_RUN=n1` and `D_PILOT=load-n1`", f"`{N.SUFFIX36}`", "drops `-ot per_layer_token_embd=CPU`",
                     "the first answer chunk", "the last chunk with reasoning text", "`bench/i_stream.py`",
                     "`/apply-template`", "writes to `$HOME` and to `/tmp` fail", "a read of the repository fails",
                     f"a fork bomb is stopped within {N.RLIMIT_NPROC} processes", "an ordinary child can be created",
                     "a child that calls `setsid` does not survive the time limit", "such as `/mnt`", "(`python3 -I`)",
                     "by the PID namespace or by a pid file, never by command line", "a solution followed by a usage block",
                     "a doctest in a block without the label", "as \"Analysis\" defines it",
                     "`analysis/n_report.py`", "applying `choose`", "loop over all six arms",
                     "each exactly once or the run refused"):
            with self.subTest(item=item):
                self.assertIn(item, harness)


@unittest.skipUnless((SIBLING / ".git").exists(), "the qwen3.6 repository is not on this host")
class TheSiblingsFigures(unittest.TestCase):
    """Each figure quoted from the qwen3.6 repository is on the line named, at the commit named."""

    def lines(self, rel: str) -> list[str]:
        p = subprocess.run(["git", "-C", str(SIBLING), "show", f"{N.SIBLING_COMMIT}:{rel}"], capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        return [x.replace("\u2212", "-") for x in p.stdout.splitlines()]

    def placed(self, figure: str, rel: str, n: int, context: str, column: str | None) -> None:
        """The figure on line n, `context` between the nearest heading above it and the line, and, with a
        column, the figure in the cell under the header cell that names it."""
        ls = self.lines(rel)
        self.assertIn(figure, ls[n - 1])
        top = max(k for k in range(n) if ls[k].startswith("#"))
        self.assertIn(context, "\n".join(ls[top:n]))
        if column:
            head = max(k for k in range(top, n) if ls[k].lstrip("> ").startswith("| arm"))
            cells = [c.strip() for c in ls[head].lstrip("> ").split("|")]
            row = [c.strip() for c in ls[n - 1].lstrip("> ").split("|")]
            at = [k for k, c in enumerate(cells) if column in c]
            self.assertEqual(len(at), 1, cells)
            self.assertIn(figure, row[at[0]])

    def test_each_figure_is_on_its_line_under_its_run(self):
        for g, rel, n, _, ctx, col in N.SIBLING_MTP2:
            with self.subTest(figure=g, file=rel, line=n):
                self.assertIn("spec-mtp-n2", self.lines(rel)[n - 1])
                self.placed(g, rel, n, ctx, col)
        for k, (g, rel, n, ctx, col) in N.SIBLING_OTHER.items():
            with self.subTest(figure=k, file=rel, line=n):
                self.placed(g, rel, n, ctx, col)

    def test_the_prompts_are_not_read_from_the_v1_result(self):
        g, rel, n, ctx, col = N.SIBLING_OTHER["prompts"]
        self.assertEqual((rel, ctx), ("v4_audit_2026_08_25/README.md", "Runs P and R"))
        with self.assertRaises(AssertionError):
            self.placed(g, rel, n, "## The result", col)
        with self.assertRaises(AssertionError):
            self.placed("ten committed prompts", "README.md", 91, "Runs P and R", None)

    def test_each_manifest_holds_what_is_quoted(self):
        for run, d, key, val in N.SIBLING_MANIFESTS:
            with self.subTest(run=run, dir=d, key=key):
                self.assertIn(f"_{run}_", d)
                m = json.loads("\n".join(self.lines(f"{N.SIBLING_DATA}/{d}/manifest.json")))
                if isinstance(val, str) and key == "nvidia_smi":
                    self.assertIn(val, m[key])
                else:
                    self.assertEqual(m[key], val)
        self.assertEqual({r for r, *_ in N.SIBLING_MANIFESTS}, {"M1", "Q", "O2"})
        for run in ("M1", "Q", "O2"):
            self.assertTrue(any(r == run and k == "nvidia_smi" for r, _, k, _ in N.SIBLING_MANIFESTS))

    def test_a_wrong_line_run_or_column_is_seen(self):
        g, rel, n, _, ctx, col = N.SIBLING_MTP2[1]            # +22.1 %, run M1's column
        for args in ((g, rel, n + 2, ctx, col), (g, rel, n, "Run M —", col), (g, rel, n, ctx, "5 repeats (run Q)")):
            with self.subTest(args=args):
                with self.assertRaises(AssertionError):
                    self.placed(*args)


if __name__ == "__main__":
    unittest.main()
