"""analysis/n_grade.py: Phase N's grading rules, the sources' checks and the sandbox
(bench/N_HARNESS.md, item 5).

The rules are analysis/n_predictions.py's (`gsm8k_strict`, `gsm8k_lenient`,
`humaneval_code`); these tests hold the grader to each case the registration
lists. The sandbox is tested with harmless code written here, never with a
response's: writes to $HOME and /tmp fail, the repository cannot be read, a fork
bomb is stopped within the process limit, an ordinary child can be created, a
connection fails, and a child that calls setsid does not survive the time limit,
found by its PID namespace and never by command line.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import time
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import n_grade as NG  # noqa: E402
import n_predictions as NP  # noqa: E402

HOME = os.environ.get("HOME") or str(Path.home())
TASK = {"kind": "humaneval", "entry": "add", "prompt": "import math\n\n\ndef add(a, b):\n    \"\"\"Sum.\"\"\"\n",
        "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-1, 1) == 0\n"}
FENCE = "```"


def block(code: str, label: str = "python") -> str:
    return f"{FENCE}{label}\n{code}\n{FENCE}\n"


class Gsm8k(unittest.TestCase):
    def both(self, text, answer="7300"):
        g = NG.gsm8k(text, answer)
        return g["strict"], g["lenient"]

    def test_an_answer_with_commas_and_with_latexs_comma(self):
        self.assertEqual(self.both("The total is 7,300."), (True, True))
        self.assertEqual(self.both("The total is $7{,}300$."), (True, True))
        self.assertEqual(self.both("The total is 7 300."), (False, False))

    def test_a_negative_and_a_decimal_number(self):
        self.assertEqual(self.both("It fell to -12.", "-12"), (True, True))
        self.assertEqual(self.both("It fell to 12.", "-12"), (False, False))
        self.assertEqual(self.both("Each costs 2.50 dollars.", "2.5"), (True, True))
        self.assertEqual(self.both("Each costs .5 dollars.", "0.5"), (True, True))

    def test_an_answer_followed_by_a_check_fails_the_strict_reading_alone(self):
        self.assertEqual(self.both("The answer is 7,300. Check: 73 x 100."), (False, True))
        self.assertEqual(self.both("Step 1 gives 73. The answer is 7,300"), (True, True))

    def test_a_number_in_the_reasoning_alone_and_no_answer_text_fail_both(self):
        # the grader is given the answer text; the reasoning is another field of the row
        self.assertEqual(self.both(""), (False, False))
        self.assertEqual(self.both(None), (False, False))
        self.assertEqual(self.both("I cannot tell."), (False, False))
        rows = [{"tag": "t", "content": "", "reasoning_content": "so it is 7300"}]
        self.assertEqual(self.both(rows[0]["content"]), (False, False))

    def test_the_tail_is_the_last_200_characters(self):
        self.assertEqual(NG.gsm8k("x" * 300 + "7300", "7300")["tail"], "x" * 196 + "7300")


class HumanEvalCode(unittest.TestCase):
    GOOD = "def add(a, b):\n    return a + b"

    def test_a_solution_followed_by_a_usage_block_grades_the_solution(self):
        text = "Here it is:\n" + block(self.GOOD) + "Usage:\n" + block("print(add(1, 2))")
        prog = NG.program(text, TASK)
        self.assertEqual(prog, "import math\n" + self.GOOD + "\n\n" + TASK["test"] + "\ncheck(add)\n")
        self.assertNotIn("print(add(1, 2))", prog)

    def test_a_doctest_in_a_block_without_the_label_does_not_count(self):
        text = block(self.GOOD) + block(">>> add(1, 2)\n3", label="")
        self.assertIn(self.GOOD, NG.program(text, TASK))
        self.assertIsNone(NG.program(block(self.GOOD, label=""), TASK))
        self.assertIsNone(NG.program(block(self.GOOD, label="py"), TASK))

    def test_a_block_never_closed_and_no_block_fail(self):
        self.assertIsNone(NG.program(f"{FENCE}python\n{self.GOOD}\n", TASK))
        self.assertIsNone(NG.program("def add(a, b): return a + b", TASK))
        self.assertIsNone(NG.program("", TASK))
        self.assertIsNone(NG.program(None, TASK))

    def test_no_block_with_the_entry_points_def_appends_the_last_block_to_the_prompt(self):
        text = block("x = 1") + block("    return a + b")
        self.assertEqual(NG.program(text, TASK), TASK["prompt"] + "    return a + b\n\n" + TASK["test"] + "\ncheck(add)\n")

    def test_the_last_block_that_defines_the_entry_point_is_the_one_graded(self):
        text = block("def add(a, b):\n    return 0") + block(self.GOOD) + block("def other():\n    pass")
        prog = NG.program(text, TASK)
        self.assertIn(self.GOOD, prog)
        self.assertNotIn("return 0", prog)
        self.assertNotIn("def other", prog)


class TheSources(unittest.TestCase):
    """Each source against its pin, each prompt's line against its sha256, the answers against the record."""

    def setUp(self):
        g = [json.dumps({"question": "q0", "answer": "work\n#### 5"}).encode(),
             json.dumps({"question": "q1", "answer": "work\n#### 7,300"}).encode()]
        h = [json.dumps({"task_id": "HumanEval/0", "entry_point": "add", "prompt": TASK["prompt"],
                         "test": TASK["test"]}).encode()]
        self.raw = {"gsm8k": b"\n".join(g) + b"\n", "humaneval": gzip.compress(b"\n".join(h) + b"\n")}
        self.pins = {n: hashlib.sha256(v).hexdigest() for n, v in self.raw.items()}
        self.rec = {"sources": dict(self.pins), "gsm8k": {"gsm1_math": "7300"}, "humaneval": {"he0_code": "add"}}
        self.rows = [{"tag": "dolly1_qa", "source": "dolly", "source_id": 3, "source_line_sha256": "x"},
                     {"tag": "gsm1_math", "source": "gsm8k", "source_id": 1,
                      "source_line_sha256": hashlib.sha256(g[1]).hexdigest()},
                     {"tag": "he0_code", "source": "humaneval", "source_id": 0,
                      "source_line_sha256": hashlib.sha256(h[0]).hexdigest()}]

    def refused(self, why: str):
        with self.assertRaises(NG.GradeError) as e:
            NG.tasks_from(self.raw, self.rec, self.rows, self.pins)
        self.assertIn(why, str(e.exception))

    def test_the_tasks(self):
        t = NG.tasks_from(self.raw, self.rec, self.rows, self.pins)
        self.assertEqual(t["gsm1_math"], {"kind": "gsm8k", "answer": "7300"})
        self.assertEqual(t["he0_code"], TASK)
        self.assertEqual(sorted(t), ["gsm1_math", "he0_code"])

    def test_a_source_that_is_not_the_pinned_one(self):
        self.pins["gsm8k"] = "0" * 64
        self.refused("the gsm8k source has sha256")

    def test_a_source_that_is_not_the_records(self):
        self.rec["sources"]["humaneval"] = "0" * 64
        self.refused("the humaneval source has sha256")

    def test_a_prompt_whose_source_line_is_another(self):
        self.rows[1]["source_id"] = 0
        self.refused("gsm1_math: its source line is not the one its sha256 names")

    def test_an_answer_that_is_not_the_records(self):
        self.rec["gsm8k"]["gsm1_math"] = "7301"
        self.refused("gsm1_math: the source's answer is not")

    def test_an_entry_point_that_is_not_the_records(self):
        self.rec["humaneval"]["he0_code"] = "sub"
        self.refused("he0_code: the source's entry point is not")

    def test_a_graded_prompt_the_record_lacks(self):
        self.rec["gsm8k"]["gsm9_math"] = "1"
        self.refused("the prompt file's graded prompts are not")

    def refused_cleanly(self, why: str):
        try:
            got = NG.tasks_from(self.raw, self.rec, self.rows, self.pins)
            self.fail(f"read: {sorted(got)}")
        except NG.GradeError as e:
            self.assertIn(why, str(e))
        except Exception as e:  # noqa: BLE001 - any other failure is not the refusal
            self.fail(f"{type(e).__name__}: {e}")

    def test_a_source_line_that_does_not_exist_or_gives_no_number(self):
        self.rows[1]["source_id"] = 99
        self.refused_cleanly("gsm1_math: the gsm8k source has no line 99")
        self.rows[1]["source_id"] = -1
        self.refused_cleanly("gsm1_math: the gsm8k source has no line -1")
        self.setUp()
        g = [json.dumps({"question": "q0", "answer": "work\n#### 5"}).encode(),
             json.dumps({"question": "q1", "answer": "work alone"}).encode()]
        self.raw["gsm8k"] = b"\n".join(g) + b"\n"
        self.pins["gsm8k"] = self.rec["sources"]["gsm8k"] = hashlib.sha256(self.raw["gsm8k"]).hexdigest()
        self.rows[1]["source_line_sha256"] = hashlib.sha256(g[1]).hexdigest()
        self.refused_cleanly("gsm1_math: its source line gives no number after ####")

    def test_the_committed_record_names_ten_and_ten(self):
        rec = json.loads((ROOT / NP.ANSWERS).read_text())
        self.assertEqual((len(rec["gsm8k"]), len(rec["humaneval"])), (10, 10))
        rows = [json.loads(x) for x in (ROOT / NP.PROMPTS).read_text().splitlines()]
        self.assertEqual({r["tag"] for r in rows if r["source"] in NG.SOURCES}, set(rec["gsm8k"]) | set(rec["humaneval"]))


def ns_of_pid(pid) -> str | None:
    try:
        return os.readlink(f"/proc/{pid}/ns/pid")
    except OSError:
        return None


def pids_in(ns: str) -> list[int]:
    """Host processes whose PID namespace is `ns`, read from /proc/PID/ns/pid, never by command line."""
    return [int(p) for p in os.listdir("/proc") if p.isdigit() and ns_of_pid(p) == ns]


class TheSandbox(unittest.TestCase):
    def run_code(self, code: str, timeout_s: float = NP.GRADE_TIMEOUT_S) -> dict:
        return NG.run_sandboxed(code, timeout_s)

    def test_the_command_and_the_limits_are_the_registered_ones(self):
        argv = NG.sandbox_argv()
        self.assertEqual(argv[:8], ["unshare", "-r", "-n", "-m", "-p", "-f", "--kill-child", "--mount-proc"])
        self.assertEqual(" ".join(argv[:8]), NP.SANDBOX)
        script = argv[-1]
        self.assertIn("mount -o remount,bind,ro /", script)
        self.assertIn(f"mount -t tmpfs -o size={NP.SANDBOX_WORK_MIB}m,mode=0700 tmpfs /mnt", script)
        for d in (HOME, "/tmp", "/dev/shm", f"/run/user/{os.getuid()}"):
            self.assertIn(f"mount -t tmpfs -o ro,size=4k,mode=0555 tmpfs {d};", script)
        self.assertIn(f"prlimit --as={2 * 1024 ** 3} --nproc=64 --fsize={16 * 1024 ** 2} -- python3 -I -", script)
        # the working tmpfs is mounted before /tmp is covered
        self.assertLess(script.index("tmpfs /mnt"), script.index("tmpfs /tmp;"))
        self.assertEqual(NP.GRADE_TIMEOUT_S, 10)

    def test_an_ordinary_program_passes_and_a_failing_one_does_not(self):
        res = self.run_code("print('ok')\n")
        self.assertTrue(NG.passes(res), res)
        self.assertEqual(res["stdout"], "ok\n")
        res = self.run_code("assert 1 == 2\n")
        self.assertFalse(NG.passes(res))
        self.assertEqual((res["rc"], res["timed_out"]), (1, False))
        self.assertTrue(NG.passes({"rc": 0, "timed_out": False}))
        self.assertFalse(NG.passes({"rc": 0, "timed_out": True}))

    def test_writes_to_home_and_tmp_fail_and_the_working_directory_takes_one(self):
        run_user = f"/run/user/{os.getuid()}"
        outside = [Path(d) / "probe" for d in (HOME, "/tmp", "/dev/shm", "/var/tmp", run_user)]
        for f in outside:
            self.assertFalse(f.exists(), f)
            # a sandbox with a defect put in may write one: it is removed whatever the test finds
            self.addCleanup(lambda f=f: f.unlink(missing_ok=True))
        code = ("import os\n"
                f"for d in ({HOME!r}, '/tmp', '/dev/shm', '/var/tmp', {run_user!r}, '/'):\n"
                "    try:\n"
                "        open(os.path.join(d, 'probe'), 'w').close(); print('WROTE', d)\n"
                "    except OSError as e:\n"
                "        print('refused', d)\n"
                "open('probe', 'w').write('x'); print('cwd', os.getcwd(), os.listdir('.'))\n")
        res = self.run_code(code)
        self.assertTrue(NG.passes(res), res)
        self.assertEqual(res["stdout"].splitlines(), [f"refused {HOME}", "refused /tmp", "refused /dev/shm",
                                                      "refused /var/tmp", f"refused {run_user}", "refused /",
                                                      "cwd /mnt ['probe']"])
        for f in outside:
            self.assertFalse(f.exists(), f)

    def test_a_file_past_the_size_limit_is_refused(self):
        res = self.run_code("open('big', 'wb').write(b'x' * (17 * 1024 * 1024))\n")
        self.assertFalse(NG.passes(res))
        res = self.run_code("open('small', 'wb').write(b'x' * (15 * 1024 * 1024))\n")
        self.assertTrue(NG.passes(res), res)

    def test_memory_past_the_address_space_limit_is_refused(self):
        res = self.run_code("x = bytearray(3 * 1024 ** 3)\nprint(len(x))\n")
        self.assertFalse(NG.passes(res))
        self.assertIn("MemoryError", res["stderr"])
        res = self.run_code("x = bytearray(64 * 1024 ** 2)\nprint(len(x))\n")
        self.assertTrue(NG.passes(res), res)

    def test_a_repository_outside_home_is_covered_too(self):
        script = NG.sandbox_script(Path("/opt/some repo"))
        self.assertIn("if [ -e '/opt/some repo' ]; then mount -t tmpfs -o ro,size=4k,mode=0555 tmpfs '/opt/some repo'; fi",
                      script)
        self.assertIn(f"if [ -e {ROOT} ]; then mount -t tmpfs -o ro,size=4k,mode=0555 tmpfs {ROOT}; fi",
                      NG.sandbox_script())

    def test_the_repository_cannot_be_read(self):
        code = ("import os\n"
                f"print(os.path.exists({str(ROOT / 'PREREGISTRATION.md')!r}), os.listdir({HOME!r}))\n")
        res = self.run_code(code)
        self.assertTrue(NG.passes(res), res)
        self.assertEqual(res["stdout"], "False []\n")
        self.assertTrue((ROOT / "PREREGISTRATION.md").exists())

    def test_a_fork_bomb_is_stopped_within_the_process_limit(self):
        code = ("import os, sys, time\n"
                "made = 0\n"
                "for _ in range(200):\n"
                "    try:\n"
                "        pid = os.fork()\n"
                "    except OSError:\n"
                "        break\n"
                "    if pid == 0:\n"
                "        time.sleep(3); os._exit(0)\n"
                "    made += 1\n"
                "print(made)\n")
        res = self.run_code(code)
        self.assertTrue(NG.passes(res), res)
        made = int(res["stdout"])
        self.assertGreater(made, 0)
        self.assertLess(made, NP.RLIMIT_NPROC)

    def test_an_ordinary_child_can_be_created(self):
        res = self.run_code("import subprocess, sys\n"
                            "print(subprocess.run([sys.executable, '-I', '-c', 'print(6 * 7)'], capture_output=True, "
                            "text=True).stdout.strip())\n")
        self.assertTrue(NG.passes(res), res)
        self.assertEqual(res["stdout"], "42\n")

    def test_a_connection_fails(self):
        code = ("import socket\n"
                "for addr in (('127.0.0.1', 22), ('1.1.1.1', 53)):\n"
                "    try:\n"
                "        socket.create_connection(addr, timeout=2); print('CONNECTED')\n"
                "    except OSError:\n"
                "        print('refused')\n")
        res = self.run_code(code)
        self.assertTrue(NG.passes(res), res)
        self.assertEqual(res["stdout"], "refused\nrefused\n")

    def test_the_program_is_the_namespaces_first_process(self):
        res = self.run_code("import os\nprint(os.getpid(), os.getuid())\n")
        self.assertEqual(res["stdout"], "1 0\n")

    def test_a_child_that_calls_setsid_does_not_survive_the_time_limit(self):
        # the child leaves the session and the process group and sleeps past the limit; the program
        # prints its PID namespace, by which the host's processes are then looked for
        code = ("import os, sys, time\n"
                "print(os.readlink('/proc/self/ns/pid'), flush=True)\n"
                "if os.fork() == 0:\n"
                "    os.setsid()\n"
                "    if os.fork() == 0:\n"
                "        time.sleep(60)\n"
                "    os._exit(0)\n"
                "time.sleep(60)\n")
        t0 = time.monotonic()
        res = self.run_code(code, timeout_s=2)
        self.assertTrue(res["timed_out"])
        self.assertFalse(NG.passes(res))
        self.assertLess(time.monotonic() - t0, 20)
        ns = res["stdout"].strip()
        self.assertRegex(ns, r"^pid:\[\d+\]$")
        self.assertNotEqual(ns, ns_of_pid(os.getpid()))
        deadline = time.monotonic() + 5
        while pids_in(ns) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual(pids_in(ns), [])
        # the detector sees a namespace's processes: this process is in its own
        self.assertIn(os.getpid(), pids_in(ns_of_pid(os.getpid())))

    def test_a_setup_step_that_fails_is_not_a_pass(self):
        script = NG.sandbox_script()
        self.assertEqual(script.count(f"|| exit {NG.SETUP_FAILED}"), script.count("\n"))
        import subprocess
        bad = script.replace("mount -o remount,bind,ro /", "mount -o remount,bind,ro /no/such/dir")
        self.assertNotEqual(bad, script)
        p = subprocess.run([*NP.SANDBOX.split(), "sh", "-c", bad], input=b"print('ran')\n", capture_output=True,
                           timeout=30)
        self.assertEqual((p.returncode, p.stdout), (NG.SETUP_FAILED, b""))

    def test_the_self_test_holds(self):
        import contextlib
        import io
        self.assertEqual(NG.sandbox_problems(), [])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(NG.main(["--self-test"]), 0)
        self.assertEqual(out.getvalue(), "the sandbox holds\n")
        # a sandbox whose probe fails is not the registered one, and nothing is graded in it
        failing = {"rc": 1, "timed_out": False, "stdout": "wrote to /tmp\n", "stderr": ""}
        with unittest.mock.patch.object(NG, "run_sandboxed", lambda code: failing):
            got = NG.sandbox_problems()
            self.assertEqual(len(got), 1)
            self.assertIn("the sandbox is not the registered one: rc 1, wrote to /tmp", got[0])
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                    unittest.mock.patch.object(NG, "tasks", lambda: {}):
                self.assertEqual(NG.main(["--self-test"]), 1)
                self.assertEqual(NG.main(["/nonexistent/run"]), 2)
            self.assertIn("refused: the sandbox is not the registered one", err.getvalue())


class TheGrading(unittest.TestCase):
    def test_a_runs_responses_are_graded_each_once(self):
        import tempfile
        with tempfile.TemporaryDirectory(prefix="qwen4-ngrade-") as d:
            run = Path(d) / "n1_x"
            (run / "sq1").mkdir(parents=True)
            good = "x\n" + block("def add(a, b):\n    return a + b")
            rows = [{"tag": "gsm1_math", "attempt": 1, "content": "It is 7,300. Check: 73."},
                    {"tag": "he0_code", "attempt": 1, "content": good},
                    {"tag": "dolly1_qa", "attempt": 1, "content": "text"}]
            (run / "sq1" / "arm__rep0.json").write_text(json.dumps({"arm": "arm", "repeat": 0, "rows": rows}))
            (run / "sq1" / "arm__rep1.json").write_text(json.dumps(
                {"arm": "arm", "repeat": 1, "rows": [{"tag": "he0_code", "attempt": 1, "content": "no code"},
                                                    {"tag": "he0_code", "attempt": 2, "content": block(
                                                        "def add(a, b):\n    return a - b")}]}))
            ts = {"gsm1_math": {"kind": "gsm8k", "answer": "7300"}, "he0_code": TASK}
            got = NG.grade(run, ts)
        self.assertEqual(len(got), 4)
        by = {(g["block"], g["tag"], g["attempt"]): g for g in got}
        self.assertEqual((by[(0, "gsm1_math", 1)]["strict"], by[(0, "gsm1_math", 1)]["lenient"]), (False, True))
        self.assertTrue(by[(0, "he0_code", 1)]["passed"])
        self.assertEqual((by[(1, "he0_code", 1)]["passed"], by[(1, "he0_code", 1)]["why"]), (False, "no Python block"))
        self.assertFalse(by[(1, "he0_code", 2)]["passed"])
        self.assertIn("AssertionError", by[(1, "he0_code", 2)]["why"])

    def test_a_run_without_run_complete_is_not_graded(self):
        import contextlib
        import io
        import tempfile
        with tempfile.TemporaryDirectory(prefix="qwen4-ngrade-") as d:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), unittest.mock.patch.object(NG, "tasks", lambda: {}), \
                    unittest.mock.patch.object(NG, "sandbox_problems", lambda: []):
                rc = NG.main([d])
        self.assertEqual(rc, 2)
        self.assertIn("has no RUN_COMPLETE", err.getvalue())


if __name__ == "__main__":
    unittest.main()
