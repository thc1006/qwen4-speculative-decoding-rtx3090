"""bench/s_plan.py: Phase S's sub-blocks, constants, model file and load pilot's prompts as the driver reads
them. Every refusal is held by its message, and a crash is a failure, never a refusal."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("s_plan_under_test", ROOT / "bench" / "s_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PL = _load()
S, R, PP, NP, NB, RPL = PL.S, PL.R, PL.PP, PL.NP, PL.NB, PL.RPL
PREREG = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
OUTPUT = (ROOT / "analysis" / "s_predictions_output.md").read_text(encoding="utf-8")
NEW_DIR = "models/UD-IQ4_XS-mtp1207"
SPLITS = ("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
NEW_SHA = "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"
SECOND_SHA = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
NEW_REV = "9bf175881f7277a5721b020e78d42b0983b07cb1"
ROWS = [("qwen4", f"{NEW_DIR}/{SPLITS[0]}", NEW_SHA, 20516282464),
        ("qwen4-second", f"{NEW_DIR}/{SPLITS[1]}", SECOND_SHA, 11520258240)]


def run(*args):
    return subprocess.run([sys.executable, "-B", str(ROOT / "bench" / "s_plan.py"), *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


def section_of(text: str, head: str) -> tuple[int, int]:
    """Where the section headed `## {head}` starts and ends in `text`."""
    i = text.index(f"\n## {head}") + 1
    j = text.find("\n## ", i + 3)
    return i, len(text) if j < 0 else j


def reported(lines: list[str], head: str) -> list[str]:
    """The output's rows under `head`, read here on their own."""
    i = lines.index(head) + 2
    out = []
    while i < len(lines) and lines[i].startswith("|"):
        out.append(lines[i])
        i += 1
    return out


class Case(unittest.TestCase):
    def refused(self, why: str, fn, *a, **kw) -> None:
        """`fn` must refuse with `why` in its message; what else it raises is a failure, not a refusal."""
        try:
            got = fn(*a, **kw)
        except SystemExit as e:
            self.assertIn("REFUSED: ", str(e.code))
            self.assertIn(why, str(e.code))
        except Exception as e:  # noqa: BLE001 - a crash is not a refusal
            self.fail(f"{type(e).__name__} instead of a refusal: {e}")
        else:
            self.fail(f"not refused: {str(got)[:300]}")

    def answered(self, fn, *a, **kw):
        """What `fn` returns; a refusal or a crash is a failure."""
        try:
            return fn(*a, **kw)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            self.fail(f"{type(e).__name__}: {e}")

    def temp(self, name: str, text: str) -> Path:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        f = Path(d.name) / name
        f.write_text(text, encoding="utf-8")
        return f


# ------------------------------------------------------------------ blocks --
class TheBlocks(Case):
    def test_the_command_prints_the_outputs_sub_blocks_in_run_order(self):
        p = run("blocks")
        self.assertEqual(p.returncode, 0, p.stderr)
        want = []
        for i, row in enumerate(reported(OUTPUT.splitlines(), PL.SCHEDULE_HEAD), 1):
            want.append(f"{i} {row.split('|')[4].strip().replace(', ', ',')}")
        self.assertEqual(len(want), 24)
        self.assertEqual(p.stdout.splitlines(), want)
        got = [x.split(" ", 1)[1].split(",") for x in p.stdout.splitlines()]
        self.assertEqual(len(S.ARMS), 16)
        # an arm runs once a sub-block of its condition: four times at one in flight, eight in flight
        for arm in S.ARMS:
            with self.subTest(arm=arm):
                flight = arm.endswith(("-c2", "-c4"))
                self.assertEqual(sum(b.count(arm) for b in got), 8 if flight else 4)
        # each super-block, three sub-blocks, holds the in-flight arms and one of the two other fours
        for s in range(8):
            with self.subTest(super=s):
                here = sorted(a for b in got[3 * s:3 * s + 3] for a in b)
                one = [a for a in S.ARMS if not a.endswith(("-c2", "-c4")) and a.endswith("-think0") is bool(s % 2)]
                self.assertEqual(here, sorted(one + [a for a in S.ARMS if a.endswith(("-c2", "-c4"))]))

    def _output(self, old: str, new: str, count: int = 1):
        self.assertEqual(OUTPUT.count(old), count, old)
        return mock.patch.object(PL, "OUTPUT", self.temp("out.md", OUTPUT.replace(old, new, 1)))

    def test_a_run_order_row_that_differs_is_refused(self):
        rows = reported(OUTPUT.splitlines(), PL.SCHEDULE_HEAD)
        cells = [x.strip() for x in rows[4].split("|")[1:-1]]
        arms = cells[3].split(", ")

        def row(c):
            return "| " + " | ".join(c) + " |\n"
        for what, new in (("two arms swapped", cells[:3] + [", ".join([arms[1], arms[0], *arms[2:]])]),
                          ("its condition", [cells[0], "off" if cells[1] != "off" else "c2", *cells[2:]]),
                          ("its sub-block", [*cells[:2], str(int(cells[2]) + 1), cells[3]])):
            with self.subTest(what=what):
                with self._output(row(cells), row(new)):
                    self.refused("the run order drawn with seed 20261232: out.md's table differs from row 5 on",
                                 PL.blocks)
        with self._output(rows[-1] + "\n", ""):
            self.refused("differs from row 24 on", PL.blocks)

    def test_a_table_missing_or_twice_is_refused(self):
        head = PL.SCHEDULE_HEAD
        with self._output(head + "\n", "| nothing |\n"):
            self.refused(f"out.md has 0 tables headed {head!r}, not one", PL.blocks)
        with mock.patch.object(PL, "OUTPUT", self.temp("out.md", f"{OUTPUT}\n{head}\n|---|\n")):
            self.refused(f"out.md has 2 tables headed {head!r}, not one", PL.blocks)

    def test_a_square_that_is_not_balanced_is_refused(self):
        real = S.squares()
        for c in S.CONDITIONS:
            names = [S.arm(d, c) for d in S.KEYS]
            n = 8 if c in ("c2", "c4") else 4
            cyclic = [names[i:] + names[:i] for i in range(4)] * (n // 4)   # each arm a position, pairs not
            cases = [("cyclic", cyclic, f"{c}'s square is not balanced"),
                     ("a row short", real[c][:-1], f"{c}'s square is not {n} rows of its 4 arms each once"),
                     ("an arm twice in a row", real[c][:-1] + [names[:3] + names[:1]],
                      f"{c}'s square is not {n} rows of its 4 arms each once")]
            for what, rows, why in cases:
                with self.subTest(cond=c, what=what):
                    with mock.patch.object(S, "squares", return_value={**real, c: rows}):
                        self.refused(why, PL.blocks)

    def test_a_run_order_that_is_not_the_registered_one_is_refused(self):
        sq, real = S.squares(), S.schedule()

        def made(three_of, rows=sq) -> list[dict]:
            out = []
            for s in range(8):
                for c, k in three_of(s):
                    out.append({"super": s, "cond": c, "sub": k, "arms": rows[c][k],
                                "after": out[-1]["arms"][-1] if out else None,
                                "after_cond": out[-1]["cond"] if out else None})
            return out

        def three(s):
            return [("on" if s % 2 == 0 else "off", s // 2), ("c2", s), ("c4", s)]

        def rotated(s):
            return three(s)[s % 3:] + three(s)[:s % 3]
        self.assertEqual(made(rotated), real)
        why = "the run order is not the super-blocks of the squares' rows: it differs from sub-block"
        shifted = {c: sq[c][1:] + sq[c][:1] for c in sq}
        later = [dict(x) for x in real]
        later[7]["after"] = later[7]["arms"][0]
        other = [dict(x) for x in real]
        other[7]["after_cond"] = other[7]["cond"]
        for what, sched, k in (("not rotated", made(three), 4),
                               ("rotated right", made(lambda s: [three(s)[(i - s) % 3] for i in range(3)]), 4),
                               # super-block 0 holds on's sub-block; off's first is the wrong one of the two
                               ("on and off the other way", made(
                                   lambda s: [("off" if c == "on" else "on" if c == "off" else c, k)
                                              for c, k in rotated(s)]), 1),
                               ("another row of the square", made(rotated, shifted), 1),
                               ("the arm before its first", later, 8),
                               ("that arm's condition", other, 8)):
            with self.subTest(what=what):
                with mock.patch.object(S, "schedule", return_value=sched):
                    self.refused(f"{why} {k}", PL.blocks)


# --------------------------------------------------------------- constants --
class TheConstants(Case):
    def test_the_constants_are_the_registrations_and_the_builds(self):
        p = run("constants")
        self.assertEqual(p.returncode, 0, p.stderr)
        got = dict(x.split("=", 1) for x in p.stdout.splitlines())
        i, j = section_of(PREREG, "Phase S:")
        sec = PREREG[i:j]
        self.assertEqual(got["SEED"], "20261232")
        self.assertIn(f"`random.Random({got['SEED']})`", sec)
        arms = re.findall(r"^\d+\. `([^`]+)`:", sec, re.M)
        self.assertEqual(len(arms), 16)
        self.assertEqual(got["ARMS"].split(","), arms)
        self.assertEqual(got["BLOCKS"], "8")
        self.assertIn("The 24 sub-blocks run in eight super-blocks of three", sec)
        self.assertEqual(got["HANG_S"], "120")
        a, b = section_of(PREREG, "Phase R:")
        self.assertIn(f"A request unanswered within {got['HANG_S']} s while its server lives is a hang",
                      PREREG[a:b])
        floors = re.findall(r"accepts at least its floor, (\d\.\d{3}) at depth 1, (\d\.\d{3}) at depth 2 and "
                            r"(\d\.\d{3}) at depth 3", sec)
        self.assertEqual(floors, [(got["FLOOR1"], got["FLOOR2"], got["FLOOR3"])])
        self.assertEqual(floors, [("0.341", "0.256", "0.191")])
        self.assertIn(f"`{got['PROMPTS']}` (sha256 `{got['PROMPTS_SHA']}`)", sec)
        self.assertEqual(got["PROMPTS"], "bench/prompts/s_prompts.jsonl")
        self.assertEqual((got["BIN_SUFFIX"], got["BUILD_RECORD"], got["BUILD_COMMIT"]),
                         (NB.SUFFIX, NB.RECORD_REL, NP.BUILD_COMMIT))
        self.assertEqual((got["MODEL_SUFFIX"], got["THINK0"], got["CTX"], got["CAP"]),
                         ("-mtp1207", "-think0", "16384", "2048"))
        self.assertEqual((got["PILOT_PROMPTS"], got["PILOT_LONG"]), ("2", "20"))
        # the driver reads them as it reads Phase P's (bench/p_plan.py's names)
        self.assertLess(set(RPL.PPL.constants()), set(got))

    def test_a_record_that_is_not_as_head_holds_it_is_refused(self):
        with mock.patch.object(R, "tracked", side_effect=R.Refused("x.json: not as HEAD holds it")):
            for cmd in ("constants", "pilot"):
                with self.subTest(cmd=cmd):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.refused("x.json: not as HEAD holds it", PL.main, [cmd])


# ------------------------------------------------------------------- files --
class TheFiles(Case):
    def test_the_command_prints_the_new_files_two_splits(self):
        p = run("files")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.splitlines(), [" ".join(map(str, r)) for r in ROWS])
        self.assertEqual(self.answered(PL.files), ROWS)
        self.assertEqual(self.answered(PL.model_path), ROWS[0][1])
        self.assertEqual((NP.files()["qwen4"]["path"], NP.files()["qwen4"]["sha256"]), (ROWS[0][1], NEW_SHA))

    def edited(self, head: str, old: str, new: str) -> str:
        """The registration with `old`, which stands once in that section, replaced there."""
        i, j = section_of(PREREG, head)
        sec = PREREG[i:j]
        self.assertEqual(sec.count(old), 1, old)
        return PREREG[:i] + sec.replace(old, new) + PREREG[j:]

    def test_a_section_that_names_another_file_or_build_is_refused(self):
        rev = "0" * 40
        cases = [("`unsloth/Qwen4-35B-A3B-GGUF`", "`unsloth/Other-GGUF`", "names the model file"),
                 (f"`{NEW_DIR}/`", "`models/UD-IQ4_XS/`", "names the model file"),
                 (NEW_REV, rev, "names the model file"),
                 (NP.BUILD_COMMIT, rev, "names the build")]
        for old, new, why in cases:
            with self.subTest(old=old[:40], new=new[:40]):
                self.refused(why, PL.files, self.edited("Phase S:", old, new))

    def test_a_sentence_that_is_not_there_once_is_refused(self):
        i, j = section_of(PREREG, "Phase S:")
        model = re.search(r"The model is the new file of .*?Phase R registered\.", PREREG[i:j]).group(0)
        build = re.search(r"As Phase R's: upstream llama\.cpp at .*?build record and checks", PREREG[i:j]).group(0)
        for head, text in (("the model file", model), ("the build", build)):
            for n, new in ((0, "Nothing."), (2, f"{text} {text}")):
                with self.subTest(what=head, times=n):
                    self.refused(f"Phase S's sentence naming {head} stands {n} times in its section, not once",
                                 PL.files, self.edited("Phase S:", text, new))
        k, _ = section_of(PREREG, "Phase S:")
        gone = PREREG[:k] + PREREG[k:].replace("## Phase S:", "## Gone", 1)
        self.refused("PREREGISTRATION.md has no `## Phase S:` section", PL.files, gone)

    def test_phase_rs_own_checks_of_the_file_hold(self):
        other = "0" * 64
        self.refused("gives the new file as", PL.files, self.edited("Phase R:", NEW_SHA, other))
        self.refused("gives the second split as", PL.files, self.edited("Phase R:", SECOND_SHA, other))

    def test_the_command_refuses_a_registration_without_phase_ns_record(self):
        i, j = section_of(PREREG, "Phase N:")
        sec, n = re.subn(rf"`{re.escape(NB.RECORD_REL)}`(?=\s+\(sha256 )", "`elsewhere`", PREREG[i:j])
        self.assertEqual(n, 1)
        text = PREREG[:i] + sec + PREREG[j:]
        with mock.patch.object(PL, "PREREG", self.temp("PREREGISTRATION.md", text)):
            with contextlib.redirect_stdout(io.StringIO()):
                self.refused("Phase N's section gives the build record's sha256 0 times", PL.main, ["files"])


# ------------------------------------------------------------------- pilot --
class ThePilot(Case):
    def test_the_command_prints_the_prompts_phase_ps_pilot_sent(self):
        p = run("pilot")
        self.assertEqual(p.returncode, 0, p.stderr)
        env = (ROOT / RPL.SENT).read_text(encoding="utf-8")
        sent = re.findall(r"^Phase P pilot's further prompts: (\S+)$", env, re.M)
        self.assertEqual(len(sent), 1)
        self.assertEqual(len(sent[0].split(",")), PP.PILOT_LONG)
        self.assertEqual(p.stdout.strip(), sent[0])
        self.assertEqual(RPL.SENT, "results/pilot/pload_20261218_080049/env.txt")
        # they are Phase H's prompts, none of them one of the run's
        h = {t for t, _ in R.prompts()}
        self.assertLessEqual(set(sent[0].split(",")), h)
        self.assertFalse(set(sent[0].split(",")) & {t for t, _ in S.prompts()})

    def test_the_commands_prompts_are_phase_rs(self):
        with mock.patch.object(RPL, "pilot", return_value=["a", "b"]):
            self.assertEqual(self.answered(PL.pilot), ["a", "b"])


class TheUsage(unittest.TestCase):
    def test_usage(self):
        for args in ((), ("nothing",), ("blocks", "8")):
            with self.subTest(args=args):
                p = run(*args)
                self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                self.assertIn("usage: s_plan.py blocks | constants | files | pilot", p.stderr)


if __name__ == "__main__":
    unittest.main()
