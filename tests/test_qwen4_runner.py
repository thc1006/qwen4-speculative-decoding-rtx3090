"""The changes made to the qwen3.6 runner for Qwen4, each with a test.

Loads `bench/retest_runner.py` as a module under a controlled environment, the
way a run would, and reads what it would pass to the server.
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import select
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "bench" / "retest_runner.py"


# Every scratch directory a test makes is removed when the module's tests end:
# /tmp is a tmpfs on the bench host, and the driver's preflight and
# tests/mutate.py run these tests again and again.
_SCRATCH: list[str] = []


def scratch() -> str:
    d = tempfile.mkdtemp(prefix="qwen4-test-")
    _SCRATCH.append(d)
    return d


def tearDownModule():
    import shutil
    for d in _SCRATCH:
        shutil.rmtree(d, ignore_errors=True)
    _SCRATCH.clear()


def load(**env):
    base = {"LLAMA_SERVER_BIN": "/bin/true", "MODEL_TARGET": "/dev/null"}
    base.update(env)
    keep = {k: v for k, v in os.environ.items()
            if not k.startswith(("BENCH_", "OMP_", "GOMP_", "KMP_", "MODEL_", "LLAMA_"))}
    with mock.patch.dict(os.environ, {**keep, **base}, clear=True):
        spec = importlib.util.spec_from_file_location("rr_q4", RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class TheFitterIsOffUnlessAsked(unittest.TestCase):
    """At a274a3948 `--fit` defaults to on and moves whatever argv leaves unset."""

    def test_a_pinned_run_says_fit_off(self):
        m = load()
        self.assertIn("--fit", m.COMMON_ARGS)
        i = m.COMMON_ARGS.index("--fit")
        self.assertEqual(m.COMMON_ARGS[i + 1], "off")

    def test_a_fitted_run_does_not_also_say_off(self):
        m = load(BENCH_FIT="on")
        self.assertNotIn("off", [m.COMMON_ARGS[i + 1] for i, a in enumerate(m.COMMON_ARGS)
                                 if a == "--fit"])
        self.assertNotIn("-ngl", m.COMMON_ARGS)


class TheEngramPlacementIsAChoiceThatFailsClosed(unittest.TestCase):

    def test_ram_prefetches_the_mapped_table_at_load(self):
        m = load(BENCH_ENGRAM="ram")
        self.assertEqual(m.ENGRAM_ARGS,
                         ["-ot", "per_layer_token_embd=CPU", "--lazy-mode", "off"])
        self.assertEqual(m.COMMON_ARGS[-4:], m.ENGRAM_ARGS)

    def test_lazy_reads_rows_on_demand(self):
        m = load(BENCH_ENGRAM="lazy")
        self.assertEqual(m.ENGRAM_ARGS,
                         ["-ot", "per_layer_token_embd=CPU", "--lazy-mode", "on"])

    def test_copy_reads_the_table_into_process_memory(self):
        m = load(BENCH_ENGRAM="copy")
        self.assertEqual(m.ENGRAM_ARGS,
                         ["-ot", "per_layer_token_embd=CPU", "--load-mode", "none",
                          "--lazy-mode", "off"])
        self.assertEqual(m.COMMON_ARGS[-6:], m.ENGRAM_ARGS)

    def test_unset_passes_neither_flag(self):
        m = load()
        self.assertEqual(m.ENGRAM, "none")
        self.assertNotIn("-ot", m.COMMON_ARGS)
        self.assertNotIn("--lazy-mode", m.COMMON_ARGS)

    def test_an_unknown_value_is_refused(self):
        with self.assertRaises(SystemExit) as cm:
            load(BENCH_ENGRAM="ssd")
        self.assertIn("BENCH_ENGRAM", str(cm.exception))


class TheSecondBaselineIsTheFirst(unittest.TestCase):

    def test_baseline_b_passes_the_same_flags_as_baseline(self):
        m = load()
        self.assertEqual(m.ARMS["baseline-b"], m.ARMS["baseline"])
        self.assertEqual(m.ARMS["baseline-b"], [])


class TheEmbeddedMtpArmsLoadNoDrafter(unittest.TestCase):

    def test_each_depth_is_draft_mtp_without_a_model(self):
        m = load()
        for n in (1, 2, 3, 4):
            a = m.ARMS[f"spec-mtpe-n{n}"]
            self.assertNotIn("-md", a)
            for flag in ("--spec-type", "--spec-draft-n-max", "--spec-draft-n-min"):
                self.assertIn(flag, a)
            self.assertEqual(a[a.index("--spec-type") + 1], "draft-mtp")
            self.assertEqual(a[a.index("--spec-draft-n-max") + 1], str(n))
            self.assertEqual(a[a.index("--spec-draft-n-min") + 1], "1")

    def test_the_spelling_is_masters_even_under_legacy(self):
        m = load(BENCH_FLAVOR="legacy")
        a = m.ARMS["spec-mtpe-n2"]
        self.assertNotIn("--draft-max", a)
        self.assertIn("--spec-draft-n-max", a)


class EverySplitOfTheTargetIsHashed(unittest.TestCase):

    def test_both_files_of_a_two_way_split(self):
        m = load()
        with tempfile.TemporaryDirectory() as d:
            for i in (1, 2):
                Path(d, f"q-0000{i}-of-00002.gguf").write_bytes(b"x" * i)
            got = m.target_files(str(Path(d, "q-00001-of-00002.gguf")))
            self.assertEqual([Path(p).name for p in got],
                             ["q-00001-of-00002.gguf", "q-00002-of-00002.gguf"])

    def test_a_missing_split_is_refused(self):
        m = load()
        with tempfile.TemporaryDirectory() as d:
            Path(d, "q-00001-of-00002.gguf").write_bytes(b"x")
            with self.assertRaises(SystemExit) as cm:
                m.target_files(str(Path(d, "q-00001-of-00002.gguf")))
            self.assertIn("q-00002-of-00002.gguf", str(cm.exception))

    def test_an_unsplit_file_is_itself(self):
        m = load()
        self.assertEqual(m.target_files("/x/model.gguf"), ["/x/model.gguf"])

    def _code(self):
        """The runner's source without comments, so a line kept only in a comment
        does not satisfy these checks."""
        import io
        import tokenize
        toks = tokenize.generate_tokens(io.StringIO(RUNNER.read_text(encoding="utf-8")).readline)
        return " ".join(t.string for t in toks if t.type not in (tokenize.COMMENT, tokenize.NL))

    def test_the_manifest_lists_every_file_with_its_hash(self):
        code = self._code()
        self.assertIn('"target_files" : TARGET_FILES_AT_START', code)
        self.assertIn('TARGET_FILES_AT_START = [ { "path" : f , "sha256" : sha256 ( f ) } '
                      'for f in target_files ( TARGET ) ]', code)

    def test_every_file_is_hashed_again_at_the_end(self):
        code = self._code()
        self.assertIn('"target_files" : files_after', code)
        self.assertIn('files_after = hash_target_files ( TARGET )', code)
        self.assertIn('model_moved = moved_models ( manifest , after )', code)

    def test_a_split_missing_at_the_end_is_an_entry_not_an_exit(self):
        m = load()
        with tempfile.TemporaryDirectory() as d:
            Path(d, "q-00001-of-00002.gguf").write_bytes(b"x")
            try:
                got = m.hash_target_files(str(Path(d, "q-00001-of-00002.gguf")))
            except (SystemExit, Exception) as e:   # noqa: BLE001 - any raise is the defect
                self.fail(f"a missing split raised {type(e).__name__} instead of being recorded")
            self.assertEqual(len(got), 1, got)
            self.assertIn("error", got[0], got)
            self.assertIn("q-00002-of-00002.gguf", got[0]["error"])

    def test_every_split_present_is_hashed(self):
        m = load()
        with tempfile.TemporaryDirectory() as d:
            for i in (1, 2):
                Path(d, f"q-0000{i}-of-00002.gguf").write_bytes(bytes([i]))
            got = m.hash_target_files(str(Path(d, "q-00001-of-00002.gguf")))
            self.assertEqual([Path(x["path"]).name for x in got],
                             ["q-00001-of-00002.gguf", "q-00002-of-00002.gguf"])
            self.assertNotEqual(got[0]["sha256"], got[1]["sha256"])

    def test_the_first_files_hash_is_the_first_split(self):
        self.assertIn('"target_sha256" : TARGET_FILES_AT_START [ 0 ] [ "sha256" ]', self._code())


class AChangedSplitIsNamed(unittest.TestCase):
    """The end-of-run comparison, run on manifests rather than read as text."""

    START = {"target_sha256": "a" * 64,
             "target_files": [{"path": "/m/q-00001-of-00002.gguf", "sha256": "a" * 64},
                              {"path": "/m/q-00002-of-00002.gguf", "sha256": "b" * 64}]}

    def test_an_unchanged_run_moves_nothing(self):
        m = load()
        after = {k: v for k, v in self.START.items()}
        self.assertEqual(m.moved_models(self.START, after), [])

    def test_a_replaced_second_split_is_reported_by_name(self):
        m = load()
        after = {"target_sha256": "a" * 64,
                 "target_files": [{"path": "/m/q-00001-of-00002.gguf", "sha256": "a" * 64},
                                  {"path": "/m/q-00002-of-00002.gguf", "sha256": "c" * 64}]}
        got = m.moved_models(self.START, after)
        self.assertEqual(len(got), 1, got)
        self.assertIn("q-00002-of-00002.gguf", got[0])

    def test_a_split_gone_by_the_end_is_reported(self):
        m = load()
        after = {"target_sha256": None,
                 "target_files": [{"error": "MODEL_TARGET is split into 2 files and these are missing"}]}
        got = m.moved_models(self.START, after)
        self.assertTrue(any("q-00002-of-00002.gguf" in g for g in got), got)
        self.assertTrue(any("target_sha256" in g for g in got), got)




class Captured:
    """What chat() would have sent, without a server."""

    def __init__(self, m):
        self.m = m
        self.body = None
        outer = self

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b'{"choices":[{"message":{"content":"x"},"finish_reason":"length"}],"timings":{}}'

        def urlopen(req, timeout=None):
            import json as _j
            outer.body = _j.loads(req.data)
            return Resp()

        self.patch = mock.patch.object(m.urllib.request, "urlopen", urlopen)


def sent(m):
    c = Captured(m)
    with c.patch:
        m.chat("s", "u", hardcap=False)
    return c.body


class TheRequestFieldsAreChoices(unittest.TestCase):

    def test_logprobs_are_asked_for_unless_turned_off(self):
        self.assertIs(sent(load())["logprobs"], True)
        self.assertNotIn("logprobs", sent(load(BENCH_LOGPROBS="off")))

    def test_cache_prompt_is_sent_only_when_set(self):
        self.assertNotIn("cache_prompt", sent(load()))
        self.assertIs(sent(load(BENCH_CACHE_PROMPT="off"))["cache_prompt"], False)
        self.assertIs(sent(load(BENCH_CACHE_PROMPT="on"))["cache_prompt"], True)

    def test_an_unknown_cache_prompt_value_is_refused(self):
        with self.assertRaises(SystemExit):
            load(BENCH_CACHE_PROMPT="maybe")


class MtBench40IsFiveFirstTurnsPerCategory(unittest.TestCase):

    def test_the_selection(self):
        import json
        m = load(BENCH_PROMPTS="mtbench40")
        qs = [json.loads(x) for x in (ROOT / "bench/prompts/mt_bench_question.jsonl")
              .read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertEqual(len(m.PROMPTS), 40)
        cats = {}
        for tag, system, user in m.PROMPTS:
            qid, cat = tag[2:].split("_", 1)
            q = next(q for q in qs if q["question_id"] == int(qid))
            self.assertEqual(q["category"], cat)
            self.assertEqual(user, q["turns"][0])
            self.assertEqual(system, "You are a helpful assistant.")
            cats.setdefault(cat, []).append(int(qid))
        self.assertEqual(list(cats), ["writing", "roleplay", "reasoning", "math", "coding",
                                      "extraction", "stem", "humanities"])
        for cat, ids in cats.items():
            lowest = sorted(q["question_id"] for q in qs if q["category"] == cat)[:5]
            self.assertEqual(sorted(ids), lowest)

    def test_the_file_is_the_one_the_source_note_names(self):
        import hashlib
        h = hashlib.sha256((ROOT / "bench/prompts/mt_bench_question.jsonl").read_bytes()).hexdigest()
        self.assertIn(h, (ROOT / "bench/prompts/MT_BENCH_SOURCE.txt").read_text())


class EveryArmGetsTheSameExtraFlags(unittest.TestCase):

    def test_server_extra_follows_the_placement_flags_split_like_a_shell(self):
        m = load(BENCH_ENGRAM="copy", BENCH_SERVER_EXTRA="-cram 0 --alias 'a b'")
        self.assertEqual(m.COMMON_ARGS[-10:], m.ENGRAM_ARGS + ["-cram", "0", "--alias", "a b"])

    def test_a_flag_the_runner_owns_is_refused(self):
        for flag in ("-np 1", "--parallel=2", "-ctk f16", "-v", "-lv 4", "-ngl 99", "--poll 0"):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                load(BENCH_SERVER_EXTRA=flag)

    def test_unset_adds_nothing(self):
        self.assertEqual(load().SERVER_EXTRA, [])


class LogVerbosityIsAChoice(unittest.TestCase):

    def test_unset_keeps_v(self):
        m = load()
        self.assertIn("-v", m.COMMON_ARGS)
        self.assertNotIn("-lv", m.COMMON_ARGS)

    def test_a_level_replaces_v(self):
        m = load(BENCH_LOG_VERBOSITY="4")
        self.assertNotIn("-v", m.COMMON_ARGS)
        i = m.COMMON_ARGS.index("-lv")
        self.assertEqual(m.COMMON_ARGS[i + 1], "4")

    def test_a_level_that_drops_the_identity_lines_is_refused(self):
        for lv in ("0", "3", "5", "9"):
            with self.subTest(lv=lv), self.assertRaises(SystemExit):
                load(BENCH_LOG_VERBOSITY=lv)


class TheManifestRecordsTheRequestOptions(unittest.TestCase):

    def test_request_options(self):
        m = load(BENCH_LOGPROBS="off", BENCH_CACHE_PROMPT="off", BENCH_SERVER_EXTRA="-cram 0",
                 BENCH_LOG_VERBOSITY="4", BENCH_PIN_SLOTS="on")
        self.assertEqual(m.request_options(), {"logprobs": False, "cache_prompt": "off",
                                               "server_extra": ["-cram", "0"],
                                               "log_args": ["-lv", "4"], "pin_slots": True})

    def test_main_puts_them_in_the_manifest(self):
        src = RUNNER.read_text()
        self.assertIn("        **request_options(),\n", src)

    def test_tokens_are_none_without_logprobs(self):
        c = Captured(load(BENCH_LOGPROBS="off"))
        with c.patch:
            r = c.m.chat("s", "u", hardcap=False)
        self.assertIsNone(r["tokens"])


class OneSlotIsAChoice(unittest.TestCase):

    def _argv(self, **env):
        m = load(**env)
        seen = {}

        class P:
            pid = 1

            def __init__(self, cmd, **kw):
                seen["cmd"] = cmd

            def poll(self):
                return None
        with mock.patch.object(m.subprocess, "Popen", P), \
                mock.patch.object(m, "port_is_free", lambda port: True):
            try:
                m.start_server([], Path(scratch()) / "x.log")
            except Exception:
                pass
        return seen.get("cmd", [])

    def test_unset_passes_no_parallel(self):
        self.assertNotIn("--parallel", self._argv())

    def test_on_passes_parallel_1(self):
        cmd = self._argv(BENCH_PIN_SLOTS="on")
        self.assertIn("--parallel", cmd)
        self.assertEqual(cmd[cmd.index("--parallel") + 1], "1")



class EveryArmRunRecordNamesItsServer(unittest.TestCase):
    """A host fault is told from a crash by the pid in the kernel's Xid line."""

    def _run(self, fail_at):
        m = load()

        class P:
            # a server that has exited and been reaped (`reap_server`): the runner reads it through its pidfd
            # helpers, never through poll()
            pid = 4242
            _cmd = ["srv"]
            _reaped = True
            returncode = 1
        out = Path(scratch())
        with mock.patch.object(m, "OUT", out), \
                mock.patch.object(m, "start_server", lambda *a, **k: P()), \
                mock.patch.object(m, "nvidia_smi", lambda: ""), \
                mock.patch.object(m, "vram_temp", lambda: None), \
                mock.patch.object(m, "gpu_mem_used_mib", lambda: 0), \
                mock.patch.object(m, "stop_server", lambda *a, **k: None, create=True), \
                mock.patch.object(m, "wait_health",
                                  (lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
                                  if fail_at == "startup" else (lambda *a, **k: 1.0)), \
                mock.patch.object(m, "server_props", lambda port: {}), \
                mock.patch.object(m, "chat", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))):
            try:
                return m.run_arm("baseline", 0)
            except Exception as e:   # teardown paths not stubbed here
                self.fail(f"run_arm raised {e!r}")

    def test_a_startup_failure_records_the_pid(self):
        self.assertEqual(self._run("startup").get("server_pid"), 4242)

    def test_a_warmup_failure_records_the_pid(self):
        self.assertEqual(self._run("warmup").get("server_pid"), 4242)


# a server that forks a child into its own process group, the child holding on, and then dies
DIES_AND_LEAVES = """import os, sys, time
if os.fork() == 0:
    open(sys.argv[1] + ".tmp", "w").write(str(os.getpid()))
    os.rename(sys.argv[1] + ".tmp", sys.argv[1])
    time.sleep(120)
    os._exit(0)
time.sleep(0.2)
os._exit(134)
"""


class TheServersGroupIsStoppedAfterTheServerIsReaped(unittest.TestCase):
    """stop_server: the server leads a session of its own, and once it has died its group may still hold a child it
    forked; the runner reads its exit from its pidfd without reaping it, so its pid, which is the group's id, stays
    its own, and `reap_server` ends the group before the reap frees that id."""

    def test_a_child_in_the_servers_group_is_stopped_when_the_server_died_first(self):
        m = load()
        pidf = Path(scratch()) / "holder.pid"
        proc = m.own_spawn([sys.executable, "-c", DIES_AND_LEAVES, str(pidf)], dict(os.environ),
                           Path(scratch()) / "server.log")
        fd = None
        try:
            deadline = time.monotonic() + 30
            while not pidf.exists():
                self.assertLess(time.monotonic(), deadline, "the server's child did not start")
                time.sleep(0.05)
            fd = os.pidfd_open(int(pidf.read_text()))
            # the server died; its exit is read from its pidfd, and it is not reaped
            self.assertTrue(m.server_exited(proc, 30))
            self.assertFalse(proc._reaped)
            self.assertFalse(select.select([fd], [], [], 0)[0], "the child ended with its server")
            with mock.patch.object(m, "gpu_mem_used_mib", lambda: None):
                m.stop_server(proc, settle_timeout=1)
            self.assertEqual((proc._reaped, proc.returncode), (True, 134))
            # a pidfd reads as ready once its process has ended
            self.assertTrue(select.select([fd], [], [], 10)[0], "the child in the server's group was not stopped")
        finally:
            if fd is not None:
                with contextlib.suppress(ProcessLookupError):
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                os.close(fd)


def mutation_gate_problems(src: str) -> list[str]:
    """What keeps tests/mutate.py's full run from reading the list a targeted driver reads (empty when nothing):
    the `if __name__ == "__main__"` guard is the last statement and its body exactly `sys.exit(main())`; one
    plain `MUTATIONS = ...`, the first statement to name MUTATIONS; every later change a top-level
    `MUTATIONS += ...` before the guard; no top-level bare expression that names MUTATIONS (an `.append` or an
    `.extend` there); no change to MUTATIONS inside a compound statement at top level (an if, a loop, a with, a
    try, a match, a def or a class: any statement with a body), where it would run on a condition, on a call or
    never. A walrus (`X = (MUTATIONS := [...])`) is a change wherever it stands. Beyond a static check: an alias
    (`M = MUTATIONS; M.append(...)`) and `globals()`; neither is used, and the gate does not look for them."""
    import ast
    body = ast.parse(src).body
    out = []

    def names(node) -> bool:
        return any(isinstance(x, ast.Name) and x.id == "MUTATIONS" for x in ast.walk(node))

    def changes(node) -> bool:
        # an assignment of any kind to MUTATIONS or a part of it, a del of it, or a method called on it
        for x in ast.walk(node):
            if isinstance(x, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                targets = x.targets if isinstance(x, (ast.Assign, ast.Delete)) else [x.target]
                if any(names(t) for t in targets):
                    return True
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and names(x.func.value):
                return True
            if isinstance(x, ast.Global) and "MUTATIONS" in x.names:
                return True
            if isinstance(x, ast.NamedExpr) and names(x.target):
                return True
        return False
    guard = [i for i, n in enumerate(body) if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)]
    if guard != [len(body) - 1]:
        out.append("the main guard is not the file's one last statement")
    elif ast.unparse(body[-1].body[0]) != "sys.exit(main())" or len(body[-1].body) != 1 or body[-1].orelse:
        out.append("the main guard's body is not exactly sys.exit(main())")
    plain = [i for i, n in enumerate(body) if isinstance(n, ast.Assign) and len(n.targets) == 1
             and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "MUTATIONS"]
    first = next((i for i, n in enumerate(body) if names(n)), None)
    if len(plain) != 1:
        out.append(f"{len(plain)} plain `MUTATIONS =` statements, not one")
    elif plain[0] != first:
        out.append("the plain `MUTATIONS =` is not the first statement to name MUTATIONS")
    for i, n in enumerate(body):
        if isinstance(n, ast.Expr) and names(n):
            out.append(f"line {n.lineno}: a bare expression names MUTATIONS")
        elif (hasattr(n, "body") or isinstance(n, ast.Match)) and changes(n):
            out.append(f"line {n.lineno}: MUTATIONS changes inside a {type(n).__name__}")
        elif changes(n):
            plain_one = i in plain
            plus = (isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Add) and isinstance(n.target, ast.Name)
                    and n.target.id == "MUTATIONS")
            if not (plain_one or plus) or any(isinstance(x, ast.NamedExpr) for x in ast.walk(n)):
                out.append(f"line {n.lineno}: MUTATIONS changes other than by a plain `=` or a `+=`")
            if guard and i > guard[0]:
                out.append(f"line {n.lineno}: MUTATIONS changes after the main guard")
    if not plain:
        out.append("no mutations")
    return out


class TheMutationGate(unittest.TestCase):
    """`python3 tests/mutate.py` runs main() at its `if __name__ == "__main__"` block: a list of mutations added
    below that block is read on import (a targeted driver) and never by the full run, and a change on a
    condition or in a function may run in one and not the other."""

    GOOD = ("import sys\nMUTATIONS = [1]\nMUTATIONS += [2]\n\n\ndef main():\n    return len(MUTATIONS)\n\n\n"
            "if __name__ == \"__main__\":\n    sys.exit(main())\n")

    def test_every_mutation_list_comes_before_the_run(self):
        self.assertEqual(mutation_gate_problems((ROOT / "tests" / "mutate.py").read_text(encoding="utf-8")), [])

    def test_a_good_file_passes(self):
        self.assertEqual(mutation_gate_problems(self.GOOD), [])

    def test_each_rule_fails_on_a_file_that_breaks_it(self):
        g = self.GOOD
        main = 'if __name__ == "__main__":\n    sys.exit(main())\n'
        cases = [
            (g + "MUTATIONS += [3]\n", "the main guard is not the file's one last statement"),
            (g.replace(main, main + "MUTATIONS += [3]\n"), "the main guard is not the file's one last statement"),
            (g.replace("    sys.exit(main())", "    main()"), "the main guard's body is not exactly sys.exit(main())"),
            (g.replace("    sys.exit(main())", "    MUTATIONS.append(3)\n    sys.exit(main())"),
             "the main guard's body is not exactly sys.exit(main())"),
            (g.replace("    sys.exit(main())", "    sys.exit(main())\nelse:\n    pass"),
             "the main guard's body is not exactly sys.exit(main())"),
            (g.replace("MUTATIONS += [2]", "MUTATIONS = [2]"), "2 plain `MUTATIONS =` statements, not one"),
            (g.replace("MUTATIONS = [1]\nMUTATIONS += [2]", "MUTATIONS: list = [1]\nMUTATIONS += [2]"),
             "0 plain `MUTATIONS =` statements, not one"),
            (g.replace("MUTATIONS = [1]\n", "X = len(MUTATIONS) if 0 else 0\nMUTATIONS = [1]\n"),
             "the plain `MUTATIONS =` is not the first statement to name MUTATIONS"),
            (g.replace("MUTATIONS += [2]", "MUTATIONS.extend([2])"), "a bare expression names MUTATIONS"),
            (g.replace("MUTATIONS += [2]", "MUTATIONS"), "a bare expression names MUTATIONS"),
            (g.replace("MUTATIONS += [2]", "if 1:\n    MUTATIONS += [2]"), "MUTATIONS changes inside a If"),
            (g.replace("MUTATIONS += [2]", "for _ in [0]:\n    MUTATIONS.append(2)"), "MUTATIONS changes inside a For"),
            (g.replace("MUTATIONS += [2]", "def more():\n    global MUTATIONS\n    MUTATIONS = MUTATIONS + [2]"),
             "MUTATIONS changes inside a FunctionDef"),
            (g.replace("MUTATIONS += [2]", "def more():\n    MUTATIONS[:] = [2]"),
             "MUTATIONS changes inside a FunctionDef"),
            (g.replace("MUTATIONS += [2]", "class More:\n    MUTATIONS.append(2)"),
             "MUTATIONS changes inside a ClassDef"),
            (g.replace("MUTATIONS += [2]", "MUTATIONS[:0] = [2]"), "MUTATIONS changes other than by a plain `=` or a `+=`"),
            (g.replace("MUTATIONS += [2]", "MUTATIONS *= 2"), "MUTATIONS changes other than by a plain `=` or a `+=`"),
            (g.replace("MUTATIONS += [2]", "X = (MUTATIONS := [9])"), "MUTATIONS changes other than by a plain `=` or a `+=`"),
            (g.replace("MUTATIONS += [2]", "MUTATIONS += (MUTATIONS := [9])"),
             "MUTATIONS changes other than by a plain `=` or a `+=`"),
            (g.replace("MUTATIONS += [2]", "match 1:\n    case 1:\n        MUTATIONS += [2]"),
             "MUTATIONS changes inside a Match"),
            (g.replace("MUTATIONS += [2]", "try:\n    pass\nexcept* ValueError:\n    MUTATIONS += [2]"),
             "MUTATIONS changes inside a TryStar"),
        ]
        for src, why in cases:
            with self.subTest(why=why, src=src[:80]):
                self.assertNotEqual(src, g)
                got = mutation_gate_problems(src)
                self.assertTrue(any(why in x for x in got), got)


def makes_cached(tree) -> bool:
    """Whether a module's code calls Cached (by name or as an attribute): read from its syntax tree, so a string
    that holds `Cached(` is not a call."""
    import ast
    return any(isinstance(x, ast.Call) and ((isinstance(x.func, ast.Attribute) and x.func.attr == "Cached")
                                            or (isinstance(x.func, ast.Name) and x.func.id == "Cached"))
               for x in ast.walk(tree))


def cached_teardown_problems(tests_dir: Path) -> list[str]:
    """Every test module that makes a tests.test_phase_g `Cached` (a kit kept for the module's tests) has a
    tearDownModule whose last statement calls tests.test_phase_g's tearDownModule, which removes the kits'
    scratch: directly, or through another module's tearDownModule that does (tests.test_phase_n's, say). The
    module that defines Cached is the one whose teardown it is."""
    import ast
    trees = {p.stem: ast.parse(p.read_text(encoding="utf-8")) for p in sorted(tests_dir.glob("test_*.py"))}

    def aliases(tree) -> dict:
        out = {}
        for n in tree.body:
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.startswith("tests."):
                        out[a.asname or a.name] = a.name.split(".", 1)[1]
        return out

    def teardown(tree):
        # Python runs the last definition; two are refused, since the first would read as the one that runs
        tds = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "tearDownModule"]
        return tds[0] if len(tds) == 1 else None

    def reaches_g(mod: str, seen: tuple = ()) -> bool:
        if mod == "test_phase_g":
            return True
        tree = trees.get(mod)
        td = teardown(tree) if tree is not None else None
        if td is None or mod in seen or not td.body:
            return False
        last = td.body[-1]
        if not (isinstance(last, ast.Expr) and isinstance(last.value, ast.Call) and not last.value.args
                and isinstance(last.value.func, ast.Attribute) and last.value.func.attr == "tearDownModule"
                and isinstance(last.value.func.value, ast.Name)):
            return False
        target = aliases(tree).get(last.value.func.value.id)
        return target is not None and reaches_g(target, seen + (mod,))
    out = []
    for mod, tree in trees.items():
        if mod == "test_phase_g":
            continue
        makes = makes_cached(tree)
        if makes and not reaches_g(mod):
            out.append(f"{mod}: makes a Cached kit and its tearDownModule does not end in tests.test_phase_g's")
    return out


class TheCachedTeardown(unittest.TestCase):
    def files(self, **mods: str) -> Path:
        d = Path(scratch())
        for name, src in mods.items():
            (d / f"{name}.py").write_text(src)
        return d

    G = "def tearDownModule():\n    pass\n\n\nclass Cached:\n    pass\n"
    N = ("import tests.test_phase_g as TG\n\n\ndef tearDownModule():\n    TG.tearDownModule()\n\n\n"
         "_C = TG.Cached(lambda: 0)\n")

    def test_every_module_that_caches_a_kit_removes_its_scratch(self):
        self.assertEqual(cached_teardown_problems(ROOT / "tests"), [])
        # and the rule reads the modules that do: those that make one
        import ast
        makers = [p.stem for p in sorted((ROOT / "tests").glob("test_*.py")) if p.stem != "test_phase_g"
                  and makes_cached(ast.parse(p.read_text(encoding="utf-8")))]
        self.assertEqual(makers, ["test_k_report", "test_phase_h", "test_phase_i", "test_phase_j", "test_phase_m",
                                  "test_phase_n", "test_phase_p", "test_phase_q", "test_phase_r",
                                  "test_phase_s", "test_phase_t", "test_phase_v", "test_phase_w", "test_r_control",
                                  "test_r_report", "test_s_control", "test_s_report", "test_t_control",
                                  "test_v_control", "test_v_report"])

    def test_a_module_that_does_not_is_named(self):
        good = self.files(test_phase_g=self.G, test_phase_n=self.N,
                          test_phase_p="import tests.test_phase_n as TN\n\n\ndef tearDownModule():\n"
                                       "    TN.tearDownModule()\n\n\n_C = TN.TG.Cached(lambda: 0)\n")
        self.assertEqual(cached_teardown_problems(good), [])
        bad = {
            "none": "import tests.test_phase_g as TG\n\n_C = TG.Cached(lambda: 0)\n",
            "other last": ("import tests.test_phase_g as TG\n\n\ndef tearDownModule():\n    TG.tearDownModule()\n"
                           "    print('x')\n\n\n_C = TG.Cached(lambda: 0)\n"),
            "own scratch": ("import shutil\nimport tests.test_phase_g as TG\n\n\ndef tearDownModule():\n"
                            "    shutil.rmtree('x')\n\n\n_C = TG.Cached(lambda: 0)\n"),
            "through a module that does not": ("import tests.test_phase_x as TX\n\n\ndef tearDownModule():\n"
                                               "    TX.tearDownModule()\n\n\n_C = TX.TG.Cached(lambda: 0)\n"),
            "a name not imported": ("import tests.test_phase_g as TG\n\n\ndef tearDownModule():\n"
                                    "    TN.tearDownModule()\n\n\n_C = TG.Cached(lambda: 0)\n"),
            "by name": ("from tests.test_phase_g import Cached\n\n\ndef tearDownModule():\n    pass\n\n\n"
                        "_C = Cached(lambda: 0)\n"),
            "two teardowns, the first the good one": ("import tests.test_phase_g as TG\n\n\ndef tearDownModule():\n"
                                                     "    TG.tearDownModule()\n\n\ndef tearDownModule():\n"
                                                     "    pass\n\n\n_C = TG.Cached(lambda: 0)\n"),
        }
        for why, src in bad.items():
            with self.subTest(why=why):
                d = self.files(test_phase_g=self.G, test_phase_n=self.N, test_phase_x="def tearDownModule():\n"
                               "    pass\n", test_phase_q=src)
                self.assertEqual(cached_teardown_problems(d),
                                 ["test_phase_q: makes a Cached kit and its tearDownModule does not end in "
                                  "tests.test_phase_g's"])


if __name__ == "__main__":
    unittest.main()
