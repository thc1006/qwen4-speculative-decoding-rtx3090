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
        prog = NG.program(text, TASK, "N0NCE")
        self.assertEqual(prog, "import math\n" + self.GOOD + "\n\n" + TASK["test"] + "\ncheck(add)\n"
                         "print('N0NCE', flush=True)\n")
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
        self.assertEqual(NG.program(text, TASK, "N0NCE"), TASK["prompt"] + "    return a + b\n\n" + TASK["test"]
                         + "\ncheck(add)\nprint('N0NCE', flush=True)\n")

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
        try:
            t = NG.tasks_from(self.raw, self.rec, self.rows, self.pins)
        except NG.GradeError as e:
            self.fail(f"the sources were refused: {e}")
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
        # the registered command line with `-i`, as the addendum of 2026-12-15 on the sandbox states it
        self.assertEqual(argv[:9], ["unshare", "-r", "-n", "-m", "-p", "-i", "-f", "--kill-child", "--mount-proc"])
        self.assertEqual(NP.SANDBOX, "unshare -r -n -m -p -f --kill-child --mount-proc")
        reg = " ".join((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8").split())
        self.assertEqual(reg.count(f"`{NG.SANDBOX} sh -c <script>`"), 1)
        script = argv[-1]
        self.assertIn("awk '{print $5, $6}' /proc/self/mountinfo", script)
        self.assertIn('mount -o "remount,bind,ro${o:+,$o}" "$mp" || exit 97', script)
        self.assertIn(f"mount -t tmpfs -o size={NP.SANDBOX_WORK_MIB}m,mode=0700 tmpfs /mnt", script)
        for d in (HOME, "/tmp", "/dev/shm", "/dev/mqueue", "/run"):
            self.assertIn(f"mount -t tmpfs -o ro,size=4k,mode=0555 tmpfs {d};", script)
        self.assertIn(f"prlimit --as={2 * 1024 ** 3} --nproc=64 --fsize={16 * 1024 ** 2} -- sh -c ", script)
        self.assertTrue(script.endswith("exec python3 -I -'\nexit $?\n"), script[-120:])
        self.assertNotIn("exec prlimit", script)
        # every mount read-only first, then the working tmpfs, before anything is covered
        self.assertLess(script.index("remount,bind,ro"), script.index("tmpfs /mnt"))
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

    def test_a_flooded_output_keeps_the_graders_memory_bounded(self):
        # the grader in a process of its own: its peak resident memory is its own, the sandbox's apart.
        # 200 MiB written, then the program sleeps past the time limit; kept whole that is past 200 MiB
        import subprocess
        prog = ("import sys, time\nb = b'x' * 65536\nfor _ in range(3200):\n    sys.stdout.buffer.write(b)\n"
                "    sys.stderr.buffer.write(b)\nsys.stdout.flush()\ntime.sleep(60)\n")
        drv = (f"import sys, json\nsys.path.insert(0, {str(ROOT / 'analysis')!r})\nimport n_grade as G\n"
               f"r = G.run_sandboxed({prog!r}, timeout_s=4)\n"
               "hwm = [int(l.split()[1]) for l in open('/proc/self/status') if l.startswith('VmHWM:')][0]\n"
               "print(json.dumps({'hwm_kib': hwm, 'timed_out': r['timed_out'], 'passes': G.passes(r),\n"
               "                  'out': len(r['stdout']), 'err': len(r['stderr'])}))\n")
        p = subprocess.run([sys.executable, "-c", drv], capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr[-800:])
        got = json.loads(p.stdout)
        self.assertEqual((got["timed_out"], got["passes"]), (True, False), got)
        self.assertLessEqual(got["out"], NG.OUTPUT_CAP)
        self.assertLessEqual(got["err"], 2000)
        self.assertLess(got["hwm_kib"], 100 * 1024, got)
        self.assertEqual(NG.OUTPUT_CAP, 64 * 1024)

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

    def test_the_programs_parent_is_the_namespaces_first_process(self):
        res = self.run_code("import os\nprint(os.getppid(), os.getpid() != 1, os.getuid())\n")
        self.assertEqual(res["stdout"], "1 True 0\n")

    def test_no_separate_mount_is_writable_and_no_host_socket_is_reachable(self):
        code = ("import os\n"
                "mounts = [l.split()[4].encode().decode('unicode_escape') for l in open('/proc/self/mountinfo')]\n"
                "w = [d for d in sorted(set(mounts) | {'/run/lock', '/dev/mqueue', '/var/tmp', '/run/screen'}) if "
                "d != '/mnt' and not (d == '/proc' or d.startswith('/proc/')) and os.access(d, os.W_OK)]\n"
                f"s = [x for x in {NG.HOST_SOCKETS!r} if os.path.exists(x)]\n"
                "print(w, s, os.path.exists('/run/user'))\n")
        res = self.run_code(code)
        self.assertTrue(NG.passes(res), res)
        self.assertEqual(res["stdout"], "[] [] False\n")
        # every mount read-only, by its own options, not only by what this user may write
        res = self.run_code("for l in open('/proc/self/mountinfo'):\n    f = l.split()\n"
                            "    if f[4] != '/mnt' and not f[4].startswith('/proc') and 'ro' not in f[5].split(','):\n"
                            "        print(f[4], f[5])\n")
        self.assertTrue(NG.passes(res), res)
        self.assertEqual(res["stdout"], "")
        # the same checks see what they are for, on this host
        self.assertTrue(os.access(HOME, os.W_OK))
        self.assertTrue([x for x in NG.HOST_SOCKETS if os.path.exists(x)] or not Path("/run").is_dir())

    def test_the_ipc_namespace_is_its_own(self):
        res = self.run_code("import os\nprint(os.readlink('/proc/self/ns/ipc'))\n")
        self.assertTrue(NG.passes(res), res)
        ipc = res["stdout"].strip()
        self.assertRegex(ipc, r"^ipc:\[\d+\]$")
        self.assertNotEqual(ipc, os.readlink("/proc/self/ns/ipc"))

    def test_a_child_that_calls_setsid_does_not_survive_the_time_limit(self):
        # the child leaves the session and the process group and sleeps past the limit; the program
        # prints its PID namespace, by which the host's processes are then looked for
        # the program cancels its parent-death signal too, as code under test can
        code = ("import ctypes, os, sys, time\n"
                "ctypes.CDLL(None).prctl(1, 0, 0, 0, 0)\n"
                "print(os.readlink('/proc/self/ns/pid'), flush=True)\n"
                "if os.fork() == 0:\n"
                "    os.setsid()\n"
                "    ctypes.CDLL(None).prctl(1, 0, 0, 0, 0)\n"
                "    if os.fork() == 0:\n"
                "        time.sleep(60)\n"
                "    os._exit(0)\n"
                "time.sleep(60)\n")
        t0 = time.monotonic()
        try:
            res = self.run_code(code, timeout_s=2)
        except NG.GradeError as e:
            self.fail(f"the sandbox failed: {e}")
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
        self.assertEqual(NG.pids_in(ns), [])
        # the detector sees a namespace's processes: this process is in its own
        self.assertIn(os.getpid(), pids_in(ns_of_pid(os.getpid())))

    def test_a_setup_step_that_fails_is_the_sandboxs_failure(self):
        script = NG.sandbox_script()
        lines = script.splitlines()
        # every step but the last two (the program under its limits, its status) stops the setup
        self.assertEqual([x for x in lines[5:-2] if not x.endswith(f"|| exit {NG.SETUP_FAILED}")], [])
        # the setup's nonce is written by prlimit's child, once the limits are in force, just before the interpreter
        self.assertTrue(lines[-2].startswith("prlimit --as="), lines[-2])
        self.assertTrue(lines[-2].endswith(">&3; exec 3>&-; exec python3 -I -'"), lines[-2])
        self.assertIn(" -- sh -c 'printf ", lines[-2])
        self.assertTrue(lines[0].endswith(f"|| exit {NG.SETUP_FAILED}"))
        for old, new in (('"$mp" || exit', '"/no/such/$mp" || exit'), ("tmpfs /mnt", "tmpfs /no/such/mnt")):
            with self.subTest(old=old):
                real = NG.sandbox_script
                with unittest.mock.patch.object(NG, "sandbox_script", lambda *a: real(*a).replace(old, new)):
                    with self.assertRaises(NG.GradeError) as e:
                        self.run_code("print('ran')\n")
                self.assertIn("the sandbox's setup did not complete (status 97", str(e.exception))

    def test_unshare_failing_is_the_sandboxs_failure(self):
        with unittest.mock.patch.object(NG, "SANDBOX", "unshare --no-such-option"):
            with self.assertRaises(NG.GradeError) as e:
                self.run_code("print('ran')\n")
        self.assertIn("the sandbox's setup did not complete", str(e.exception))
        # prlimit failing writes no nonce: the sandbox's failure, not the program's
        real = NG.sandbox_script
        with unittest.mock.patch.object(NG, "sandbox_script", lambda *a: real(*a).replace("prlimit --as=",
                                                                                         "prlimit --no-such-limit --as=")):
            with self.assertRaises(NG.GradeError) as e:
                self.run_code("print('ran')\n")
        self.assertIn("the sandbox's setup did not complete (status 1", str(e.exception))

    def test_a_program_that_exits_97_is_graded_not_passed(self):
        # after the nonce every status is the program's, the setup's 97 too
        try:
            res = self.run_code("import sys\nprint('ran')\nsys.exit(97)\n")
        except NG.GradeError as e:
            self.fail(f"a program's own status 97 was read as the sandbox's failure: {e}")
        self.assertEqual((res["rc"], res["stdout"], res["timed_out"]), (97, "ran\n", False))
        self.assertFalse(NG.passes(res))

    def test_a_process_left_in_the_namespace_is_the_sandboxs_failure(self):
        with unittest.mock.patch.object(NG, "pids_in", lambda ns: [4242]), \
                unittest.mock.patch.object(NG, "NS_WAIT_S", 0.2):
            with self.assertRaises(NG.GradeError) as e:
                self.run_code("import time\ntime.sleep(30)\n", timeout_s=1)
        self.assertIn("processes [4242] of the sandbox's PID namespace outlived its kill", str(e.exception))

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
        with unittest.mock.patch.object(NG, "run_sandboxed", lambda code, timeout_s=None: failing):
            got = NG.sandbox_problems()
            self.assertEqual(len(got), 1)
            self.assertIn("the sandbox is not the registered one: rc 1, wrote to /tmp", got[0])
            out, err = io.StringIO(), io.StringIO()
            import tempfile
            with tempfile.TemporaryDirectory(prefix="qwen4-ngrade-") as d:
                (Path(d) / "RUN_COMPLETE").write_text("x\n")
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                        unittest.mock.patch.object(NG, "tasks", lambda: {}):
                    self.assertEqual(NG.main(["--self-test"]), 1)
                    self.assertEqual(NG.main([d]), 2)
                self.assertEqual(sorted(os.listdir(d)), ["RUN_COMPLETE"])
            self.assertIn("refused: the sandbox is not the registered one", err.getvalue())
        # a time limit that does not stop a program is not the sandbox either
        held = {"rc": 0, "timed_out": False, "stdout": "\n", "stderr": ""}
        with unittest.mock.patch.object(NG, "run_sandboxed", lambda code, timeout_s=None: held):
            got = NG.sandbox_problems()
        self.assertTrue(got and "the sandbox's time limit did not stop a program" in got[0], got)
        # and one that keeps a flooded output whole is not the sandbox either
        answers = iter([held, {**held, "timed_out": True},
                        {"rc": 0, "timed_out": False, "stdout": "x" * (NG.OUTPUT_CAP + 1), "stderr": ""}])
        with unittest.mock.patch.object(NG, "run_sandboxed", lambda code, timeout_s=None: next(answers, held)):
            got = NG.sandbox_problems()
        self.assertTrue(got and "the sandbox kept 65537 characters of a flooded output" in got[0], got)
        # the probe sees each way out it is for: run on the host, it finds them
        import shutil
        import subprocess
        import tempfile
        probe_dir = tempfile.mkdtemp(prefix="qwen4-ngrade-probe-")
        self.addCleanup(shutil.rmtree, probe_dir, ignore_errors=True)
        p = subprocess.run([sys.executable, "-I", "-"], input=NG.probe().encode(), capture_output=True, timeout=30,
                           cwd=probe_dir)
        found = p.stdout.decode()
        self.assertEqual(p.returncode, 1, found)
        for x in ("writable /tmp", "the repository is readable", "the host IPC", "the host PIDs",
                  "its parent is not the namespace's first process"):
            self.assertIn(x, found)
        # a host socket, and a separate mount the user can write to, which only the mount table names
        self.assertIn("reachable /run/", found)
        if Path(f"/run/user/{os.getuid()}").is_dir():
            self.assertIn(f"writable /run/user/{os.getuid()}", found)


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
        # each grade names the answer text it graded
        self.assertEqual(by[(0, "gsm1_math", 1)].get("content_sha256"),
                         hashlib.sha256("It is 7,300. Check: 73.".encode("utf-8")).hexdigest())
        self.assertEqual(by[(1, "he0_code", 1)].get("content_sha256"), hashlib.sha256(b"no code").hexdigest())
        self.assertEqual((by[(0, "gsm1_math", 1)]["strict"], by[(0, "gsm1_math", 1)]["lenient"]), (False, True))
        self.assertTrue(by[(0, "he0_code", 1)]["passed"])
        self.assertEqual((by[(1, "he0_code", 1)]["passed"], by[(1, "he0_code", 1)]["why"]), (False, "no Python block"))
        self.assertFalse(by[(1, "he0_code", 2)]["passed"])
        self.assertIn("AssertionError", by[(1, "he0_code", 2)]["why"])

    def test_each_response_carries_its_block_from_a_square_or_a_retry_record(self):
        import tempfile
        with tempfile.TemporaryDirectory(prefix="qwen4-ngrade-") as d:
            run = Path(d) / "n1_x"
            for sub, rec in (("sq1", {"arm": "a", "repeat": 4, "block": None}),
                             ("retry_a_rep2", {"arm": "a", "repeat": 0, "block": 2})):
                (run / sub).mkdir(parents=True)
                (run / sub / f"a__rep{rec['repeat']}.json").write_text(json.dumps(
                    {**rec, "rows": [{"tag": "gsm1_math", "attempt": 1, "content": "7300"}]}))
            got = sorted((r["dir"], r["block"]) for r in NG.responses(run))
        self.assertEqual(got, [("retry_a_rep2", 2), ("sq1", 4)])

    def test_a_program_that_exits_before_its_check_returns_does_not_pass(self):
        import tempfile
        early = {"exit": "import sys\nsys.exit(0)",
                 "unittest": "import unittest\nif __name__ == '__main__':\n    unittest.main()",
                 "os._exit": "import os\nos._exit(0)"}
        with tempfile.TemporaryDirectory(prefix="qwen4-ngrade-") as d:
            run = Path(d) / "n1_x"
            (run / "sq1").mkdir(parents=True)
            rows = [{"tag": "he0_code", "attempt": i + 1,
                     "content": block("def add(a, b):\n    return a + b\n\n" + code)} for i, code in enumerate(early.values())]
            rows.append({"tag": "he0_code", "attempt": 9, "content": block("def add(a, b):\n    return a + b")})
            (run / "sq1" / "arm__rep0.json").write_text(json.dumps({"arm": "arm", "repeat": 0, "rows": rows}))
            got = {g["attempt"]: g for g in NG.grade(run, {"he0_code": TASK})}
        for i, name in enumerate(early):
            with self.subTest(name=name):
                # sys.exit(0) and os._exit(0) exit 0; unittest.main() with no tests exits 0 or, from
                # Python 3.12, 5: either way it does not pass
                self.assertFalse(got[i + 1]["passed"], got[i + 1])
                if name != "unittest":
                    self.assertEqual((got[i + 1]["rc"], got[i + 1]["why"]), (0, "it exited before its check returned"))
        self.assertTrue(got[9]["passed"], got[9])
        # the pass nonce must be the last line: printed earlier, or another, does not pass
        self.assertFalse(NG.passes({"rc": 0, "timed_out": False, "stdout": "abc\nx\n"}, "abc"))
        self.assertFalse(NG.passes({"rc": 0, "timed_out": False, "stdout": "abd\n"}, "abc"))
        self.assertTrue(NG.passes({"rc": 0, "timed_out": False, "stdout": "x\nabc\n"}, "abc"))
        self.assertFalse(NG.passes({"rc": 1, "timed_out": False, "stdout": "abc\n"}, "abc"))
        prog = NG.program(block("def add(a, b):\n    return a + b"), TASK, "N0NCE")
        self.assertTrue(prog.endswith("check(add)\nprint('N0NCE', flush=True)\n"), prog[-80:])

    def test_the_grades_are_written_whole_or_not_at_all(self):
        import contextlib
        import io
        import tempfile
        with tempfile.TemporaryDirectory(prefix="qwen4-ngrade-") as d:
            run = Path(d)
            (run / "RUN_COMPLETE").write_text("x\n")
            (run / "sq1").mkdir()
            (run / "sq1" / "arm__rep0.json").write_text(json.dumps({"arm": "arm", "repeat": 0, "rows": [
                {"tag": "gsm1_math", "attempt": 1, "content": "7300"},
                {"tag": "he0_code", "attempt": 1, "content": block("def add(a, b):\n    return a + b")}]}))
            ts = {"gsm1_math": {"kind": "gsm8k", "answer": "7300"}, "he0_code": TASK}
            out = io.StringIO()
            with contextlib.redirect_stdout(out), unittest.mock.patch.object(NG, "tasks", lambda: ts):
                self.assertEqual(NG.main([d]), 0)
            got = json.loads((run / NG.VERDICT).read_text())
            self.assertEqual((got["sandbox"], len(got["graded"])), (NG.SANDBOX, 2))
            self.assertEqual(sorted(os.listdir(d)), ["RUN_COMPLETE", NG.VERDICT, "sq1"])
            (run / NG.VERDICT).unlink()

            def broken(code, timeout_s=None):
                raise NG.GradeError("the sandbox's setup did not complete")
            err = io.StringIO()
            with contextlib.redirect_stderr(err), unittest.mock.patch.object(NG, "tasks", lambda: ts), \
                    unittest.mock.patch.object(NG, "sandbox_problems", lambda: []), \
                    unittest.mock.patch.object(NG, "run_sandboxed", broken):
                self.assertEqual(NG.main([d]), 2)
            self.assertIn("refused: the sandbox's setup did not complete", err.getvalue())
            self.assertEqual(sorted(os.listdir(d)), ["RUN_COMPLETE", "sq1"])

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
