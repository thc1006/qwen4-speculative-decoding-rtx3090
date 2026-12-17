"""bench/p_plan.py: Phase P's blocks, constants and load pilot's prompts as the driver reads them
(bench/P_HARNESS.md, item 1)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("p_plan_under_test", ROOT / "bench" / "p_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PL = _load()
P = PL.P


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "bench" / "p_plan.py"), *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


class TheBlocks(unittest.TestCase):
    def test_the_command_prints_the_outputs_blocks_in_run_order(self):
        p = run("blocks")
        self.assertEqual(p.returncode, 0, p.stderr)
        want = PL.output_blocks(PL.OUTPUT.read_text(encoding="utf-8"))
        self.assertEqual(len(want), P.BLOCKS)
        self.assertEqual(p.stdout.splitlines(), [f"{i} {','.join(b)}" for i, b in enumerate(want, 1)])
        self.assertEqual(want, [list(r) for r in P.schedule()])

    def _with_output(self, text):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        f = Path(d.name) / "out.md"
        f.write_text(text, encoding="utf-8")
        return mock.patch.object(PL, "OUTPUT", f)

    def test_an_output_whose_blocks_differ_is_refused(self):
        text = PL.OUTPUT.read_text(encoding="utf-8")
        sched = [list(r) for r in P.schedule()]
        one = "1. " + ", ".join(f"`{a}`" for a in sched[0])
        swapped = "1. " + ", ".join(f"`{a}`" for a in [sched[0][1], sched[0][0], *sched[0][2:]])
        self.assertEqual(text.count(one + "\n"), 1)
        with self._with_output(text.replace(one + "\n", swapped + "\n")):
            with self.assertRaises(SystemExit) as c:
                PL.blocks()
        self.assertIn("is not out.md's list of blocks", str(c.exception.code))
        # a block left out
        with self._with_output(text.replace(one + "\n", "")):
            with self.assertRaises(SystemExit) as c:
                PL.blocks()
        self.assertIn("REFUSED", str(c.exception.code))

    def test_the_list_is_read_once_and_line_by_line(self):
        text = PL.OUTPUT.read_text(encoding="utf-8")
        with self.assertRaises(SystemExit) as c:
            PL.output_blocks(text + "\n" + PL.HEAD + "\n\n1. `a`\n")
        self.assertIn("2 lists of blocks", str(c.exception.code))
        with self.assertRaises(SystemExit) as c:
            PL.output_blocks(PL.HEAD + "\n\n1. `a`, `b`\n3. `b`, `a`\n")
        self.assertIn("does not read", str(c.exception.code))
        self.assertEqual(PL.output_blocks(PL.HEAD + "\n\n1. `a`, `b`\n2. `b`, `a`\n\nafter\n"),
                         [["a", "b"], ["b", "a"]])

    def test_a_square_that_is_not_balanced_is_refused(self):
        arms = list(P.ARMS)
        cyclic = [arms[i:] + arms[:i] for i in range(len(arms))]   # each arm once a position, pairs not
        self.assertTrue(P.balance_problems(cyclic))
        with mock.patch.object(P, "schedule", return_value=cyclic):
            with self.assertRaises(SystemExit) as c:
                PL.blocks()
        self.assertIn("is not balanced", str(c.exception.code))
        with mock.patch.object(P, "schedule", return_value=[list(P.schedule()[0])] * P.BLOCKS):
            with self.assertRaises(SystemExit) as c:
                PL.blocks()
        self.assertIn("REFUSED", str(c.exception.code))
        with mock.patch.object(P, "schedule", return_value=[list(r) for r in P.schedule()][:-1]):
            with self.assertRaises(SystemExit) as c:
                PL.blocks()
        self.assertIn(f"is not {P.BLOCKS} blocks", str(c.exception.code))


class TheConstants(unittest.TestCase):
    def test_the_constants_are_the_registrations_and_the_builds(self):
        sys.path.insert(0, str(ROOT / "bench"))
        import n_builds as NB
        p = run("constants")
        self.assertEqual(p.returncode, 0, p.stderr)
        got = dict(x.split("=", 1) for x in p.stdout.splitlines())
        self.assertEqual(got["SEED"], "20261228")
        self.assertEqual(got["ARMS"].split(","), list(P.ARMS))
        self.assertEqual(got["BIN_SUFFIX"], NB.SUFFIX)
        self.assertEqual(got["BUILD_RECORD"], NB.RECORD_REL)
        self.assertEqual(got["BUILD_COMMIT"], P.BUILD_COMMIT)
        self.assertEqual((got["CTX"], got["CAP"], got["HANG_S"]), (str(P.CTX), str(P.CAP), str(P.HANG_S)))
        self.assertEqual((got["PILOT_PROMPTS"], got["PILOT_LONG"], got["THINK0"]),
                         (str(P.PILOT_PROMPTS), str(P.PILOT_LONG), P.THINK_OFF))


class ThePilot(unittest.TestCase):
    def fake(self, totals: dict, order: list[str]) -> dict:
        """Phase N's rows with each prompt's total predicted_n split over its two arms and six blocks."""
        rows = {}
        for t in order:
            for a in (P.BASE, P.MTP):
                for b in range(PL.N.BLOCKS):
                    n = totals.get(t, 0) if (a, b) == (P.BASE, 0) else 0
                    rows[(a, b, t)] = {"predicted_n": n}
        return {"order": order, "rows": rows}

    def test_the_longest_after_the_first_two_by_total_in_file_order_ties_by_file_order(self):
        k = P.PILOT_LONG
        order = [f"t{i:02d}" for i in range(k + 6)]
        totals = {t: 100 for t in order}
        totals[order[0]] = totals[order[1]] = 10 ** 6          # the first two never count
        totals[order[-1]] = 5000                               # the longest, last in the file
        totals[order[2]] = 1                                   # the shortest
        totals[order[3]] = 99
        totals[order[4]] = 99                                  # 100 with its MTP arm's block 3, below
        # a total over both arms and every block: order[4] ties the 100s and is first of them in the file
        n = self.fake(totals, order)
        n["rows"][(P.MTP, 3, order[4])]["predicted_n"] = 1
        got = PL.pilot(n)
        self.assertEqual(len(got), k)
        self.assertNotIn(order[0], got)
        self.assertNotIn(order[1], got)
        self.assertIn(order[-1], got)
        self.assertIn(order[4], got)
        self.assertNotIn(order[2], got)
        self.assertNotIn(order[3], got)
        self.assertEqual(got, [t for t in order if t in got])
        # ties broken by the file's order: of the equal 100s the latest drop out
        tied = order[5:-1]
        self.assertEqual([t for t in tied if t in got], tied[:k - 2])

    def test_too_few_prompts_are_refused(self):
        order = [f"t{i}" for i in range(P.PILOT_PROMPTS + P.PILOT_LONG - 1)]
        with self.assertRaises(SystemExit) as c:
            PL.pilot(self.fake({}, order))
        self.assertIn(f"not {P.PILOT_LONG} or more", str(c.exception.code))

    def test_the_command_prints_the_registered_count_from_phase_n(self):
        p = run("pilot")
        self.assertEqual(p.returncode, 0, p.stderr)
        got = p.stdout.strip().split(",")
        order = P.load_n()["order"]
        self.assertEqual(len(got), P.PILOT_LONG)
        self.assertEqual(got, [t for t in order[P.PILOT_PROMPTS:] if t in got])

    def test_usage(self):
        self.assertEqual(run("nothing").returncode, 2)


if __name__ == "__main__":
    unittest.main()
