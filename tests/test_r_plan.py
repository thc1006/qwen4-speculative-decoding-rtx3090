"""bench/r_plan.py: Phase R's sub-blocks, constants, model files and load pilot's prompts as the driver reads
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
    spec = importlib.util.spec_from_file_location("r_plan_under_test", ROOT / "bench" / "r_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PL = _load()
R, PP, NP, NB = PL.R, PL.PP, PL.NP, PL.NB
PREREG = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
OUTPUT = (ROOT / "analysis" / "r_predictions_output.md").read_text(encoding="utf-8")
# the two files as the registration gives them
OLD_DIR, NEW_DIR = "models/UD-IQ4_XS", "models/UD-IQ4_XS-mtp1207"
SPLITS = ("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
OLD_SHA = "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c"
NEW_SHA = "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"
SECOND_SHA = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
OLD_REV = "85a51187d937d87d799be9a10fa30732ee31432c"
NEW_REV = "9bf175881f7277a5721b020e78d42b0983b07cb1"
ROWS = [("qwen4-old", f"{OLD_DIR}/{SPLITS[0]}", OLD_SHA, 20516282464),
        ("qwen4-old-second", f"{OLD_DIR}/{SPLITS[1]}", SECOND_SHA, 11520258240),
        ("qwen4", f"{NEW_DIR}/{SPLITS[0]}", NEW_SHA, 20516282464),
        ("qwen4-second", f"{NEW_DIR}/{SPLITS[1]}", SECOND_SHA, 11520258240)]


def run(*args):
    return subprocess.run([sys.executable, "-B", str(ROOT / "bench" / "r_plan.py"), *args], cwd=ROOT,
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
        self.assertEqual(len(R.ARMS), 12)
        for arm in R.ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(sum(b.count(arm) for b in got), 8)
        # each super-block, three sub-blocks, holds every arm once
        for s in range(8):
            with self.subTest(super=s):
                self.assertEqual(sorted(a for b in got[3 * s:3 * s + 3] for a in b), sorted(R.ARMS))

    def _output(self, old: str, new: str, count: int = 1):
        self.assertEqual(OUTPUT.count(old), count, old)
        return mock.patch.object(PL, "OUTPUT", self.temp("out.md", OUTPUT.replace(old, new, 1)))

    def test_a_run_order_row_that_differs_is_refused(self):
        rows = reported(OUTPUT.splitlines(), PL.SCHEDULE_HEAD)
        cells = [x.strip() for x in rows[4].split("|")[1:-1]]
        arms = cells[3].split(", ")

        def row(c):
            return "| " + " | ".join(c) + " |\n"
        for what, new in (("two arms swapped", cells[:3] + [", ".join([arms[1], arms[0], *arms[2:]]), cells[4]]),
                          ("the arm before its first", cells[:4] + [arms[0]]),
                          ("its condition", [cells[0], "off" if cells[1] != "off" else "c2", *cells[2:]])):
            with self.subTest(what=what):
                with self._output(row(cells), row(new)):
                    self.refused("the run order drawn with seed 20261231: out.md's table differs from row 5 on",
                                 PL.blocks)
        with self._output(rows[-1] + "\n", ""):
            self.refused("differs from row 24 on", PL.blocks)

    def test_a_square_row_that_differs_is_refused(self):
        rows = reported(OUTPUT.splitlines(), PL.SQUARES_HEAD)
        self.assertEqual(len(rows), 24)
        for k in (0, 23):
            cells = [x.strip() for x in rows[k].split("|")[1:-1]]
            keys = cells[2].split(", ")
            new = f"| {cells[0]} | {cells[1]} | {', '.join([keys[1], keys[0], *keys[2:]])} |"
            with self.subTest(row=k):
                # conditions share rows, so the condition and the row number make the line one
                with self._output(rows[k] + "\n", new + "\n"):
                    self.refused(f"the squares drawn with seed 20261231: out.md's table differs from row {k + 1} on",
                                 PL.blocks)

    def test_a_table_missing_or_twice_is_refused(self):
        for head in (PL.SQUARES_HEAD, PL.SCHEDULE_HEAD):
            with self.subTest(head=head):
                with self._output(head + "\n", "| nothing |\n"):
                    self.refused(f"out.md has 0 tables headed {head!r}, not one", PL.blocks)
                with mock.patch.object(PL, "OUTPUT", self.temp("out.md", f"{OUTPUT}\n{head}\n|---|\n")):
                    self.refused(f"out.md has 2 tables headed {head!r}, not one", PL.blocks)

    def test_a_square_that_is_not_balanced_is_refused(self):
        real = R.squares()
        for c in R.CONDITIONS:
            names = [R.arm(k, c) for k in R.KEYS]
            cyclic = [names[i:] + names[:i] for i in range(4)] * 2       # each arm twice a position, pairs not
            cases = [("cyclic", cyclic, f"{c}'s square is not balanced"),
                     ("a row short", real[c][:-1], f"{c}'s square is not 8 rows of its 4 arms each once"),
                     ("an arm twice in a row", real[c][:-1] + [names[:3] + names[:1]],
                      f"{c}'s square is not 8 rows of its 4 arms each once")]
            for what, rows, why in cases:
                with self.subTest(cond=c, what=what):
                    with mock.patch.object(R, "squares", return_value={**real, c: rows}):
                        self.refused(why, PL.blocks)

    def test_a_run_order_that_is_not_the_rotation_is_refused(self):
        sq, real = R.squares(), R.schedule()

        def made(order_of, rows=sq) -> list[dict]:
            out = []
            for s in range(8):
                for c in order_of(s):
                    out.append({"super": s, "cond": c, "sub": s, "arms": rows[c][s],
                                "after": out[-1]["arms"][-1] if out else None,
                                "after_cond": out[-1]["cond"] if out else None})
            return out

        def rotated(s):
            return R.CONDITIONS[s % 3:] + R.CONDITIONS[:s % 3]
        self.assertEqual(made(rotated), real)
        why = "the run order is not the super-blocks' rotation of the squares' rows: it differs from sub-block"
        shifted = {c: sq[c][1:] + sq[c][:1] for c in sq}
        later = [dict(x) for x in real]
        later[7]["after"] = later[7]["arms"][0]
        other = [dict(x) for x in real]
        other[7]["after_cond"] = other[7]["cond"]
        for what, sched, k in (("not rotated", made(lambda s: R.CONDITIONS), 4),
                               ("rotated right", made(lambda s: tuple(R.CONDITIONS[(i - s) % 3] for i in range(3))), 4),
                               ("another row of the square", made(rotated, shifted), 1),
                               ("the arm before its first", later, 8),
                               ("that arm's condition", other, 8)):
            with self.subTest(what=what):
                with mock.patch.object(R, "schedule", return_value=sched):
                    self.refused(f"{why} {k}", PL.blocks)


# --------------------------------------------------------------- constants --
class TheConstants(Case):
    def test_the_constants_are_the_registrations_and_the_builds(self):
        p = run("constants")
        self.assertEqual(p.returncode, 0, p.stderr)
        got = dict(x.split("=", 1) for x in p.stdout.splitlines())
        i, j = section_of(PREREG, "Phase R:")
        sec = PREREG[i:j]
        self.assertEqual(got["SEED"], "20261231")
        self.assertIn(f"`random.Random({got['SEED']})`", sec)
        arms = re.findall(r"^\d+\. `([^`]+)`:", sec, re.M)
        self.assertEqual(len(arms), 12)
        self.assertEqual(got["ARMS"].split(","), arms)
        self.assertEqual(got["BLOCKS"], "8")
        self.assertEqual(got["HANG_S"], "120")
        self.assertIn(f"A request unanswered within {got['HANG_S']} s while its server lives is a hang", sec)
        floors = re.findall(r"(\d\.\d{3}) for the old file at depth 1 \(Phase H's #33778 arm\), (\d\.\d{3}) for the "
                            r"new file at depth 1 \(Phase I's\) and (\d\.\d{3}) for the new file at depth 2", sec)
        self.assertEqual(floors, [(got["FLOOR_OLD1"], got["FLOOR_NEW1"], got["FLOOR_NEW2"])])
        self.assertEqual(floors, [("0.360", "0.341", "0.256")])
        self.assertEqual((got["BIN_SUFFIX"], got["BUILD_RECORD"], got["BUILD_COMMIT"]),
                         (NB.SUFFIX, NB.RECORD_REL, NP.BUILD_COMMIT))
        self.assertEqual((got["MODEL_SUFFIX"], got["THINK0"], got["CTX"], got["CAP"]),
                         ("-mtp1207", "-think0", "16384", "2048"))
        self.assertEqual((got["PILOT_PROMPTS"], got["PILOT_LONG"]), ("2", "20"))
        # the driver reads them as it reads Phase P's (bench/p_plan.py's names)
        self.assertLess(set(PL.PPL.constants()), set(got))

    def test_a_record_that_is_not_as_head_holds_it_is_refused(self):
        with mock.patch.object(R, "tracked", side_effect=R.Refused("x.json: not as HEAD holds it")):
            for cmd in ("constants", "pilot"):
                with self.subTest(cmd=cmd):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.refused("x.json: not as HEAD holds it", PL.main, [cmd])


# ------------------------------------------------------------------- files --
class TheFiles(Case):
    def test_the_command_prints_the_four_splits(self):
        p = run("files")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.splitlines(), [" ".join(map(str, r)) for r in ROWS])
        self.assertEqual(self.answered(PL.files), ROWS)
        # what each side is held to
        self.assertEqual((NP.files()["qwen4"]["path"], NP.files()["qwen4"]["sha256"]), (ROWS[2][1], NEW_SHA))
        self.assertEqual(self.answered(PL.model_paths), (ROWS[0][1], ROWS[2][1]))
        self.assertEqual(self.answered(PL.model_paths, PREREG), (ROWS[0][1], ROWS[2][1]))

    def edited(self, head: str, old: str, new: str) -> str:
        """The registration with `old`, which stands once in that section, replaced there."""
        i, j = section_of(PREREG, head)
        sec = PREREG[i:j]
        self.assertEqual(sec.count(old), 1, old)
        return PREREG[:i] + sec.replace(old, new) + PREREG[j:]

    def test_each_value_that_differs_from_its_record_is_refused(self):
        other = "0" * 64
        rev = "0" * 40
        old_first = f"`{OLD_SHA}`, 20,516,282,464 bytes)"
        new_first = f"`{NEW_SHA}`, 20,516,282,464 bytes)"
        second = f"`{SECOND_SHA}`, 11,520,258,240 bytes"
        cases = [
            ("Phase R:", OLD_SHA, other, "gives the old file's first split as"),
            ("Phase R:", old_first, old_first.replace("464 bytes", "465 bytes"), "gives the old file's first split as"),
            ("Phase R:", SECOND_SHA, other, "gives the second split as"),
            ("Phase R:", second, second.replace("240 bytes", "241 bytes"), "gives the second split as"),
            ("Phase R:", OLD_REV, rev, f"gives the old file as unsloth/Qwen4-35B-A3B-GGUF at {rev}"),
            ("Phase R:", "`unsloth/Qwen4-35B-A3B-GGUF`", "`unsloth/Other-GGUF`",
             "gives the old file as unsloth/Other-GGUF at"),
            ("Host and build", f"11,520,258,240 bytes, `{SECOND_SHA}`", f"11,520,258,240 bytes, `{other}`",
             "gives the second split as"),
            ("Host and build", f"`{OLD_REV}`", f"`{rev}`", "gives the old file as"),
            ("Phase R:", NEW_SHA, other, "gives the new file as"),
            ("Phase R:", new_first, new_first.replace("464 bytes", "465 bytes"), "gives the new file as"),
            ("Phase R:", NEW_REV, rev, "gives the new file as"),
            ("Phase R:", f"`{NEW_DIR}/`", "`models/elsewhere/`", "gives the new file as"),
            ("Phase R:", NB.registered(PREREG)[0], other, "names the build"),
            ("Phase R:", NP.BUILD_COMMIT, rev, "names the build"),
            ("Phase R:", f"`{NP.BUILD_RECORD}`", "`docs/builds/other.txt`", "names the build"),
        ]
        for head, old, new, why in cases:
            with self.subTest(head=head, old=old[:40], new=new[:40]):
                self.refused(why, PL.files, self.edited(head, old, new))

    def test_a_sentence_or_a_split_that_is_not_there_once_is_refused(self):
        i, j = section_of(PREREG, "Phase R:")
        sentence = re.search(r"Two files of .*?11,520,258,240 bytes\.", PREREG[i:j]).group(0)
        build = re.search(r"Upstream llama\.cpp at .*?\(sha256 `[0-9a-f]{64}`\)", PREREG[i:j]).group(0)
        for what, text in (("the files' sentence", sentence), ("the build's sentence", build)):
            for n, new in ((0, "Nothing."), (2, f"{text} {text}")):
                with self.subTest(what=what, times=n):
                    head = "Phase R's sentence naming " + ("the two files" if "files" in what else "the build")
                    self.refused(f"{head} stands {n} times in its section, not once",
                                 PL.files, self.edited("Phase R:", text, new))
        line = f"  - `-00002-of-00002.gguf` 11,520,258,240 bytes, `{SECOND_SHA}`\n"
        for what, new in (("twice", line + line), ("not at all", "")):
            with self.subTest(split=what):
                self.refused("\"Host and build\" lists the splits", PL.files, self.edited("Host and build", line, new))
        weights = f"Weights: `unsloth/Qwen4-35B-A3B-GGUF` at revision\n  `{OLD_REV}`"
        self.refused("\"Host and build\"'s weights and revision stands 2 times", PL.files,
                     self.edited("Host and build", weights, f"{weights} {weights}"))
        for head in ("Phase R:", "Host and build"):
            with self.subTest(missing=head):
                k, _ = section_of(PREREG, head)
                gone = PREREG[:k] + PREREG[k:].replace(f"## {head}", "## Gone", 1)
                self.refused(f"PREREGISTRATION.md has no `## {head}` section", PL.files, gone)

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
    def sent(self) -> tuple[str, list[str]]:
        env = (ROOT / PL.SENT).read_text(encoding="utf-8")
        got = re.findall(r"^Phase P pilot's further prompts: (\S+)$", env, re.M)
        self.assertEqual(len(got), 1)
        return env, got[0].split(",")

    def test_the_command_prints_the_prompts_phase_ps_pilot_sent(self):
        p = run("pilot")
        self.assertEqual(p.returncode, 0, p.stderr)
        _, sent = self.sent()
        self.assertEqual(len(sent), PP.PILOT_LONG)
        self.assertEqual(p.stdout.strip().split(","), sent)
        self.assertEqual(PL.SENT, "results/pilot/pload_20261218_080049/env.txt")

    def test_prompts_that_are_not_those_sent_are_refused(self):
        env, sent = self.sent()
        line = "Phase P pilot's further prompts: " + ",".join(sent)
        why = "bench/p_plan.py's prompts are not those"
        for what, new in (("another order", sent[1:] + sent[:1]), ("one short", sent[:-1]),
                          ("one more", sent + ["x"])):
            with self.subTest(what=what):
                self.refused(why, PL.pilot, env=env.replace(line, "Phase P pilot's further prompts: " + ",".join(new)))
        with mock.patch.object(PL.PPL, "pilot", return_value=sent[::-1]):
            self.refused(why, PL.pilot)
        for n, text in ((0, env.replace(line, "")), (2, env.replace(line, f"{line}\n{line}"))):
            with self.subTest(times=n):
                self.refused(f"names the prompts Phase P's pilot sent {n} times, not once", PL.pilot, env=text)

    def test_the_env_txt_is_read_as_head_holds_it(self):
        real = R.tracked

        def tracked(paths):
            if paths == [PL.SENT]:
                raise R.Refused(f"{PL.SENT}: not as HEAD holds it")
            return real(paths)
        with mock.patch.object(R, "tracked", tracked), contextlib.redirect_stdout(io.StringIO()):
            self.refused("env.txt: not as HEAD holds it", PL.main, ["pilot"])


class TheUsage(unittest.TestCase):
    def test_usage(self):
        for args in ((), ("nothing",), ("blocks", "8")):
            with self.subTest(args=args):
                p = run(*args)
                self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                self.assertIn("usage: r_plan.py blocks | constants | files | pilot", p.stderr)


if __name__ == "__main__":
    unittest.main()
