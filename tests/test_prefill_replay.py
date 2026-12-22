"""The prefill-only replay: bench/prefill_replay.py, bench/run_replay.sh, analysis/replay_report.py.

No GPU and no llama-server: tests/fake_replay_server.py stands in for the
server, and stub binaries for sudo, nvidia-smi, taskset and the rest. Every
fake server a test started is stopped when the test ends.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.descent import Adopted, end_session

ROOT = Path(__file__).resolve().parents[1]
PY = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
_SCRATCH: list[str] = []


def scratch() -> Path:
    d = tempfile.mkdtemp(prefix="qwen4-replay-test-")
    _SCRATCH.append(d)
    return Path(d)


def tearDownModule():
    for d in _SCRATCH:
        shutil.rmtree(d, ignore_errors=True)
    _SCRATCH.clear()


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load(ROOT / "bench" / "prefill_replay.py", "prefill_replay_t")
REP = _load(ROOT / "analysis" / "replay_report.py", "replay_report_t")

# what bench/run_replay.sh exports, without the paths (Phase E's, bench/run_d.sh)
PHASE_E_ENV = {"BENCH_GPU": "0", "BENCH_PORT": "18131", "BENCH_MAX_TOKENS": "512",
               "BENCH_FLAVOR": "master", "BENCH_PROMPTS": "mtbench40", "BENCH_CTX": "16384",
               "BENCH_ENGRAM": "copy", "BENCH_PIN_CPUS": "0-7", "BENCH_THREADS": "8",
               "BENCH_THINK": "on", "BENCH_CONCURRENCY": "1", "BENCH_LOGPROBS": "off",
               "BENCH_CACHE_PROMPT": "off", "BENCH_LOG_VERBOSITY": "4",
               "BENCH_SERVER_EXTRA": "-cram 0 --no-cache-prompt -ctkd f16 -ctvd f16 "
                                     "--spec-draft-p-min 0 --spec-draft-sampling greedy",
               "BENCH_PIN_SLOTS": "on"}


def load_runner(**env):
    base = {"LLAMA_SERVER_BIN": "/x/llama-server", "MODEL_TARGET": "/x/m.gguf", **PHASE_E_ENV, **env}
    keep = {k: v for k, v in os.environ.items()
            if not k.startswith(("BENCH_", "OMP_", "GOMP_", "KMP_", "MODEL_", "LLAMA_"))}
    with mock.patch.dict(os.environ, {**keep, **base}, clear=True):
        return _load(ROOT / "bench" / "retest_runner.py", "rr_replay_t")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def mt_token_counts() -> dict:
    """{user text: Phase E's token count} for the seven MT-Bench prompts, so the
    fake server tokenizes them as the real one did."""
    hp = R.harness_prompts(load_runner())
    return {hp[t][1]: R.MT_EXPECTED_TOKENS[t] for t in R.MT_IDS}


# a fake still running when the run has ended is given this long to end by itself, as one its driver has
# just killed does; one that still runs then, the run left
GRACE = 5.0
# a fake killed with SIGKILL dies when it next runs, which on a loaded host is not at once: alive_fakes
# waits this long for one stop_fakes killed before it fails
KILL_WAIT = 10.0


def fake_pids(state: Path) -> list[int]:
    return [int(f.stem.split("_")[1]) for f in state.glob("argv_*.json")]


def stop_fakes(state: Path, adopted: Adopted) -> list[int]:
    """What the run left below this process, given GRACE seconds to end by itself, is stopped by `adopted`,
    by descent, never by pid file or name; the fake servers among it are kept in `left_by_run` under
    `state`, which alive_fakes reports as left by the run. The fakes' pids."""
    adopted.stop(grace=GRACE)
    killed = sorted(pid for pid, cmd in adopted.stopped.items() if "fake_replay_server" in cmd)
    with (state / "left_by_run").open("a") as k:
        k.write("".join(f"{pid}\n" for pid in killed))
    return killed


def fake_runs(pid: int) -> bool:
    """A fake server with this pid runs: there, and not a zombie."""
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        return "fake_replay_server" in Path(f"/proc/{pid}/cmdline").read_text(errors="replace") \
            and st[st.rindex(")") + 2] != "Z"
    except OSError:
        return False


def alive_fakes(state: Path) -> list[int]:
    """The fakes under `state` the run left: those that still run, those stop_fakes had to kill, and those
    that refused to start with no Adopted span above them. One it killed is given KILL_WAIT seconds to die
    (gone, or a zombie); one that still runs after that fails the test."""
    k = state / "left_by_run"
    killed = {int(x) for x in k.read_text().split()} if k.exists() else set()
    killed |= {int(u.name.split("_")[1]) for u in state.glob("unadopted_*")}
    out = [pid for pid in fake_pids(state) if fake_runs(pid)]
    slow = [pid for pid in out if pid in killed]
    deadline = time.monotonic() + KILL_WAIT
    while slow and time.monotonic() < deadline:
        time.sleep(0.05)
        slow = [pid for pid in slow if fake_runs(pid)]
    if slow:
        raise AssertionError(f"fakes {slow} were killed and still run {KILL_WAIT:.0f} s later")
    return sorted(set(out) | killed)


def wait_for(cond, limit: float = 60.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        try:
            if cond():
                return True
        except OSError:
            pass
        time.sleep(0.1)
    return False


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


SUDO_STUB = r'''#!/bin/bash
[ "$1" = -n ] && shift
case "$1" in
  true) exit 0 ;;
  journalctl) cat "@STATE@/xid.log" 2>/dev/null; exit 0 ;;
  nvidia-smi) shift; echo "$*" >> "@STATE@/smi.log"
    case "$*" in
      *-rgc*) n=$(grep -c -- -rgc "@STATE@/smi.log")
              if [ -e "@STATE@/record_replay_state" ]; then
                for f in @REPO@/results/diag/*/.pids/replay; do
                  [ -s "$f" ] && ps -o stat= -s "$(cut -d' ' -f1 "$f")" >> "@STATE@/replay_state_at_rgc"
                done
              fi
              [ -e "@STATE@/rgc_breaks_state_first" ] && touch "@STATE@/clock_bad"
              [ -e "@STATE@/rgc_breaks_state_second" ] && [ "$n" -ge 2 ] && touch "@STATE@/clock_bad"
              [ -e "@STATE@/rgc_fail" ] && exit 1
              [ -e "@STATE@/rgc_fail_second" ] && [ "$n" -ge 2 ] && exit 1
              echo "All done." ;;
      *-lgc*) echo "GPU clocks set" ;;
    esac; exit 0 ;;
  # only the form bench/gpu_state.sh and bench/run_replay.sh use reaches the
  # nvidia-settings stub; anything else, an absolute path included, fails here
  env) [ "$2" = DISPLAY=:0 ] && [ "$3" = nvidia-settings ] || exit 1
       shift 3; exec "@BIN@/nvidia-settings" "$@" ;;
esac
exit 1
'''
# the offsets live in @STATE@/offsets, "CORE MEM", 100 800 when it is absent;
# an assignment of 0 is the driver's set, any other its restore
NVS_STUB = r'''#!/bin/bash
S="@STATE@"
echo "$*" >> "$S/nvs.log"
if [ -s "$S/offsets" ]; then read -r core mem < "$S/offsets"; else core=100 mem=800; fi
while [ $# -gt 0 ]; do
  case $1 in
    -t) shift ;;
    -c) shift 2 ;;
    -q) [ -e "$S/nvs_query_fails" ] && { echo "ERROR: Unable to connect to X server" >&2; exit 1; }
        if [ -e "$S/clock_bad" ]; then echo 0
        else case $2 in
          '[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels') echo "$core" ;;
          '[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels') echo "$mem" ;;
          '[gpu:0]/GPUFanControlState') if [ -e "$S/fan_bad" ]; then echo 1; else echo 0; fi ;;
          *) echo "unknown attribute $2" >&2; exit 1 ;;
        esac; fi
        shift 2 ;;
    -a) attr=${2%%=*} v=${2#*=}
        if [ "$v" = 0 ]; then kind=set; else kind=restore; fi
        echo "$kind $2" >> "$S/nvs_assign.log"
        if [ "$kind" = restore ] && [ -e "$S/record_replay_state" ]; then
          for f in @REPO@/results/diag/*/.pids/replay; do
            [ -s "$f" ] && ps -o stat= -s "$(cut -d' ' -f1 "$f")" >> "$S/replay_state_at_restore"
          done
        fi
        if [ "$kind" = set ]; then
          [ -e "$S/nvs_set_slow" ] && { touch "$S/setting"; sleep 3; }
          [ -e "$S/nvs_set_fails" ] && { echo "ERROR: Error assigning value" >&2; exit 1; }
          [ -e "$S/nvs_set_ignored" ] && { shift 2; continue; }
          # the graphics offset is set, the memory one is not
          [ -e "$S/nvs_set_half" ] && [ "${attr#*/}" = GPUMemoryTransferRateOffsetAllPerformanceLevels ] \
            && { shift 2; continue; }
        else
          [ -e "$S/nvs_restore_fails" ] && { echo "ERROR: Error assigning value" >&2; exit 1; }
          [ -e "$S/nvs_restore_ignored" ] && { shift 2; continue; }
          [ -e "$S/nvs_restore_half" ] && [ "${attr#*/}" = GPUMemoryTransferRateOffsetAllPerformanceLevels ] \
            && { shift 2; continue; }
          [ -e "$S/nvs_restore_breaks_fan" ] && touch "$S/fan_bad"
          [ -e "$S/nvs_restore_breaks_power" ] && echo 450.00 > "$S/power_limit"
          # the value is assigned, and the command still exits 1
          [ -e "$S/nvs_restore_exits_1" ] && rc=1
        fi
        case $attr in
          '[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels') core=$v ;;
          '[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels') mem=$v ;;
          *) echo "unknown attribute $attr" >&2; exit 1 ;;
        esac
        echo "$core $mem" > "$S/offsets"
        shift 2 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
exit "${rc:-0}"
'''
NVSMI_STUB = r'''#!/bin/bash
pl=$(cat "@STATE@/power_limit" 2>/dev/null || echo 420.00)
case "$*" in
  *-l\ *|*-l) echo "timestamp, index, memory.used [MiB], utilization.gpu [%], clocks.current.graphics [MHz], clocks.current.sm [MHz], power.draw [W], temperature.gpu, pstate, clocks_event_reasons.active"
       while :; do echo "$(date '+%Y/%m/%d %T.000'), 0, 17 MiB, 0 %, 210 MHz, 210 MHz, 30.00 W, 41, P8, 0x1"; sleep 1; done ;;
  *query-compute-apps*) exit 0 ;;
  *clocks.max.graphics,clocks.max.memory*)
       # the maximum clocks follow the offsets: @STATE@/zeroed_max (default 2120, 9751) at 0 0
       if [ "$(cat "@STATE@/offsets" 2>/dev/null)" = "0 0" ]; then m=$(cat "@STATE@/zeroed_max" 2>/dev/null || echo "2120, 9751")
       else m="2220, 10151"; fi
       case "$*" in *power.limit*) echo "$m, $pl" ;; *) echo "$m" ;; esac ;;
  *query-gpu=power.limit*) echo "$pl" ;;
  *temperature.gpu,clocks.current.graphics*)
       n=$(cat "@STATE@/temp_calls" 2>/dev/null || echo 0); echo $((n + 1)) > "@STATE@/temp_calls"
       if [ -e "@STATE@/temps" ]; then sed -n "$((n + 1))p" "@STATE@/temps" | grep . || tail -1 "@STATE@/temps"; else exit 1; fi ;;
  *) exit 1 ;;
esac
'''


def released_in_the_grace(w: int):
    """The fake reading the pipe whose write end is `w` is let go at stop()'s first pause, which in its
    grace comes before any kill: so it is alive when stop() begins and ends by itself within the grace.
    With no grace, the first pause comes after the kills, and it is killed first."""
    import types
    import tests.descent as DS
    let_go = []

    def pause(secs):
        if not let_go:
            let_go.append(True)
            os.close(w)
        time.sleep(secs)
    return mock.patch.object(DS, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=pause))


class TheKitWaitsForAFakeItKilled(unittest.TestCase):
    """alive_fakes: a fake stop_fakes killed is given time to die, and one that does not die fails loudly;
    a fake it did not kill is alive. A fake stood in for by its argv file and its successive states."""

    def state(self, states: list[bool], killed: bool):
        state = scratch()
        (state / "argv_4242.json").write_text("[]")
        if killed:
            (state / "left_by_run").write_text("4242\n")
        seq = iter(states)
        return state, mock.patch.object(sys.modules[__name__], "fake_runs", lambda pid: next(seq, False))

    def test_a_killed_fake_still_dying_is_waited_for(self):
        state, runs = self.state([True, True, True, False], killed=True)
        with runs:
            self.assertEqual(alive_fakes(state), [4242])

    def test_a_killed_fake_that_never_dies_fails_loudly(self):
        state, runs = self.state([True] * 1000, killed=True)
        with runs, mock.patch.object(sys.modules[__name__], "KILL_WAIT", 0.3), \
                self.assertRaisesRegex(AssertionError, r"fakes \[4242\] were killed and still run"):
            alive_fakes(state)

    def test_a_fake_it_did_not_kill_is_alive(self):
        state, runs = self.state([True] * 1000, killed=False)
        with runs:
            self.assertEqual(alive_fakes(state), [4242])

    def test_a_fake_left_running_is_killed_and_named_and_one_ending_by_itself_is_not(self):
        # what the run left is found by descent; the known negative is a fake by name and by its argv
        # file, started by the test before the run
        state = scratch()
        pidf = state / "pids"
        code = "import sys, time; time.sleep(float(sys.argv[1]))"
        # the fake that ends by itself reads a pipe whose write end only this process holds, until stop()
        # is in its grace and closes it
        r, w = os.pipe()
        wait = "import os, sys; os.read(int(sys.argv[1]), 1)"
        bystander = subprocess.Popen([PY, "-c", code, "60", "fake_replay_server"])
        try:
            with Adopted() as adopted:
                run = subprocess.Popen(["sh", "-c", f'{PY} -c "{code}" 60 fake_replay_server & a=$!; '
                                                    f'{PY} -c "{wait}" {r} fake_replay_server & echo $a $! > {pidf}'], pass_fds=(r,))
                os.close(r)
                self.assertEqual(run.wait(10), 0)
                left, ending = (int(x) for x in pidf.read_text().split())
                for pid in (left, ending, bystander.pid):
                    (state / f"argv_{pid}.json").write_text("[]")
                self.assertTrue(wait_for(lambda: fake_runs(left), 10))
                with mock.patch.object(sys.modules[__name__], "GRACE", 5.0), released_in_the_grace(w):
                    self.assertEqual(stop_fakes(state, adopted), [left])
            self.assertFalse(fake_runs(left))
            self.assertNotIn(ending, adopted.stopped)
            self.assertTrue(fake_runs(bystander.pid), "a fake the run did not start was killed")
        finally:
            bystander.kill()
            bystander.wait()
        self.assertEqual(alive_fakes(state), [left])


class Kit:
    """A scratch directory: the fake server behind a llama-server wrapper, stubs, a lock."""

    def __init__(self, conf: dict | None = None, repo: Path | None = None):
        self.t = scratch()
        self.state = self.t / "state"
        self.state.mkdir()
        self.bin = self.t / "bin"
        self.bin.mkdir()
        self.out = self.t / "out"
        self.out.mkdir()
        self.port = free_port()
        self.conf = {"state": str(self.state), **(conf or {})}
        (self.t / "conf.json").write_text(json.dumps(self.conf))
        fake = (repo or ROOT) / "tests" / "fake_replay_server.py"
        self.server = self.bin / "llama-server"
        self.server.write_text(f'#!/bin/bash\n[ "$1" = --version ] && {{ echo "version: 1.1.1-dev (build 12992, '
                               f'commit a274a3948)"; exit 0; }}\nexec {PY} {fake} --conf {self.t / "conf.json"} "$@"\n')
        for name, text in (("sudo", SUDO_STUB), ("nvidia-smi", NVSMI_STUB), ("nvidia-settings", NVS_STUB)):
            (self.bin / name).write_text(text.replace("@STATE@", str(self.state)).replace("@BIN@", str(self.bin))
                                         .replace("@REPO@", str(repo) if repo else "/nonexistent"))
        for f in self.bin.iterdir():
            f.chmod(0o755)
        self.lock = self.t / "lock"

    def run(self, args: list[str], env: dict | None = None, lock_pid: int | None = None, timeout: float = 120,
            **popen) -> subprocess.CompletedProcess:
        pid = os.getpid() if lock_pid is None else lock_pid
        self.lock.write_text(f"pid={pid} test\n")
        e = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.t), "REPLAY_LOCK_PID": str(os.getpid()),
             "LLAMA_SERVER_BIN": str(self.server), "MODEL_TARGET": "/x/m.gguf", **PHASE_E_ENV,
             "BENCH_PIN_CPUS": "", "BENCH_PORT": str(self.port), "PYTHONDONTWRITEBYTECODE": "1",
             **(env or {})}
        e = {k: v for k, v in e.items() if v is not None}
        argv = [PY, str(ROOT / "bench" / "prefill_replay.py"), "--out", str(self.out), "--lock", str(self.lock),
                "--xid-wait-s", "1", *args]
        # what the run leaves becomes this process's child, and is stopped from below it
        with Adopted() as adopted:
            try:
                return subprocess.run(argv, env=e, capture_output=True, text=True, timeout=timeout, **popen)
            finally:
                stop_fakes(self.state, adopted)

    def rows(self):
        return jsonl(self.out / "requests.jsonl")

    def instances(self):
        return jsonl(self.out / "instances.jsonl")

    def bodies(self):
        return jsonl(self.state / "bodies.jsonl")

    def servers_started(self) -> int:
        return len(list(self.state.glob("argv_*.json")))


class TheFakeRefusesWithNoSpanAbove(unittest.TestCase):
    """fake_replay_server starts only below a process with an Adopted span open; one with none above it
    refuses, and alive_fakes names it. The known negative: the same server below a span, with a shell
    between."""

    def test_a_fake_with_no_span_above_refuses_and_is_named(self):
        k = Kit()
        p = subprocess.Popen([str(k.server), "--port", str(free_port())], stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, text=True)
        try:
            _, err = p.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            # this process's own child, not yet reaped: its pid is still its own
            p.kill()
            p.communicate()
            self.fail("the fake with no span above it ran on")
        self.assertEqual(p.returncode, 3, err)
        self.assertIn("refused", err)
        (u,) = k.state.glob("unadopted_*")
        self.assertEqual(alive_fakes(k.state), [int(u.name.split("_")[1])])
        self.assertEqual(list(k.state.glob("argv_*.json")), [])

    def test_a_fake_below_a_span_starts(self):
        k = Kit()
        with Adopted() as adopted:
            try:
                q = subprocess.Popen(["sh", "-c", f'"{k.server}" --port {free_port()}; :'],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                started = wait_for(lambda: list(k.state.glob("argv_*.json")) != [], 30)
            finally:
                adopted.stop()
                q.wait()
        self.assertTrue(started, "the fake below a span did not start")
        self.assertEqual(list(k.state.glob("unadopted_*")), [])



class TheFakesCountIsTakenUnderALock(unittest.TestCase):
    """fake_replay_server's die, drop and hang budgets: read and written by a server's handler threads at
    once. A count read while another writes it in place reads as empty; the step holds the state's lock,
    which another process, asking without waiting, is refused while the count is written."""

    def test_another_process_is_refused_the_lock_while_the_count_is_written(self):
        sys.path.insert(0, str(ROOT / "tests"))
        try:
            import fake_replay_server as FR
        finally:
            sys.path.remove(str(ROOT / "tests"))
        state = scratch()
        st = FR.State({"state": str(state)})
        probe = ("import fcntl, sys\nf = open(sys.argv[1], 'a')\n"
                 "try:\n    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\nexcept BlockingIOError:\n    sys.exit(3)\n")
        real, rc = Path.write_text, []

        def write_text(path, data, *a, **kw):
            if path.name == "count_die" and not rc:
                rc.append(subprocess.run([PY, "-c", probe, str(state / "count.lock")], timeout=60).returncode)
            return real(path, data, *a, **kw)
        with mock.patch.object(Path, "write_text", write_text):
            self.assertTrue(st.take("die", 2))
        self.assertEqual(rc, [3], "another process took the lock while the count was written")
        self.assertEqual((state / "count_die").read_text(), "1")


QUICK = ["--synth", "120,180,10"]           # seven synthetic prompts: a block of 14
N_QUICK = len(R.MT_IDS) + 7


class TheServerIsPhaseEs(unittest.TestCase):

    def test_the_argv_is_the_one_phase_e_recorded_for_both_arms(self):
        for arm in R.ARMS:
            want = json.loads((ROOT / "results" / "e1_20261207_065552" / "sq1" / f"{arm}__rep0.json")
                              .read_text())["argv"]
            m = load_runner(LLAMA_SERVER_BIN=want[3], MODEL_TARGET=want[5])
            self.assertEqual(R.server_argv(m, arm, None), want, arm)
            self.assertEqual(R.server_argv(m, arm, 128), want + ["-ub", "128"], arm)

    def test_the_prompts_are_the_harnesss(self):
        m = load_runner()
        hp = R.harness_prompts(m)
        have = {t: (s, u) for t, s, u in m.PROMPTS}
        for t in R.MT_IDS + (R.DECODE_PROMPT,):
            self.assertEqual(hp[t], have[t])

    def test_another_prompt_set_is_refused(self):
        with self.assertRaises(R.Stop):
            R.harness_prompts(load_runner(BENCH_PROMPTS="v1"))

    def test_the_body_is_the_runners_with_one_token(self):
        m = load_runner()
        seen = {}

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {}}], "timings": {}}).encode()

        def urlopen(req, timeout):
            seen["body"] = json.loads(req.data)
            return Resp()

        s, u = R.harness_prompts(m)["mt105_reasoning"]
        with mock.patch.object(m.urllib.request, "urlopen", urlopen):
            m.chat(s, u, hardcap=False)
        self.assertEqual(R.request_body(m, s, u, m.MAX_TOKENS), seen["body"])
        one = R.request_body(m, s, u, 1)
        self.assertEqual(one["max_tokens"], 1)
        self.assertIs(one["cache_prompt"], False)
        self.assertEqual({k: v for k, v in one.items() if k != "max_tokens"},
                         {k: v for k, v in seen["body"].items() if k != "max_tokens"})


class TheOrderAndTheFitting(unittest.TestCase):

    def test_a_block_is_every_item_once_in_an_order_the_seed_fixes(self):
        items = [{"prompt_id": f"p{i}", "copy": 0} for i in range(38)]
        a, b = R.block_order(items, 7, 0), R.block_order(items, 7, 0)
        self.assertEqual(a, b)
        self.assertEqual(sorted(x["prompt_id"] for x in a), sorted(x["prompt_id"] for x in items))
        self.assertNotEqual(a, R.block_order(items, 7, 1))
        self.assertNotEqual(a, R.block_order(items, 8, 0))
        self.assertNotEqual([x["prompt_id"] for x in a], [x["prompt_id"] for x in items])

    def test_the_fit_hits_the_target_when_a_word_overshoots(self):
        # "lantern" is two tokens: the fewest words can overshoot by one
        def count(system, user):
            return 10 + sum(2 if w == "lantern" else 1 for w in user.split())
        for target in range(40, 140):
            f = R.fit_synthetic(count, "s", target)
            self.assertEqual(count("s", f["user"]), target, target)
            self.assertTrue(f["exact"])

    def test_a_target_that_cannot_be_hit_says_so(self):
        def count(system, user):
            return 2 * len(user.split())
        f = R.fit_synthetic(count, "s", 41)
        self.assertFalse(f["exact"])
        self.assertEqual(f["n_prompt_calibrated"], 40)

    def test_the_filler_is_fixed(self):
        self.assertEqual(R.filler(5), R.filler(5))
        self.assertTrue(R.filler(6).startswith(R.filler(5)))


class TheLogIsReadPerTask(unittest.TestCase):

    LOG = ("0.49.39 I slot   operator(): id  0 | task 7 | stop processing: n_tokens = 220, truncated = 0\n"
           "0.56.78 I slot   operator(): id  0 | task 8 | new prompt, n_ctx_slot = 16384, n_keep = 0, "
           "task.n_tokens = 243\n"
           "0.56.78 I slot   operator(): id  0 | task 8 | cached n_tokens = 0, memory_seq_rm [0, end)\n"
           "0.56.80 I slot   operator(): id  0 | task 8 | cached n_tokens = 24, memory_seq_rm [24, end)\n")

    def test_a_request_that_died_in_its_main_chunk(self):
        f = R.task_facts(self.LOG + "x/ggml-cuda.cu:117: CUDA error\n1.04 E CUDA error: unspecified launch failure\n")
        self.assertEqual((f["task_id"], f["n_prompt_logged"], f["chunk_starts"]), (8, 243, [0, 24]))
        self.assertEqual(f["chunks"], [24])
        self.assertFalse(f["prefill_logged_complete"])
        self.assertIn("1.04 E CUDA error: unspecified launch failure", f["error_lines"])

    def test_a_request_that_completed(self):
        f = R.task_facts(self.LOG + "0.56.9 I slot   operator(): id  0 | task 8 | cached n_tokens = 239, "
                         "memory_seq_rm [239, end)\n0.56.9 I slot init_sampler: id  0 | task 8 | init sampler, "
                         "took 0.01 ms, tokens: text = 243, total = 243\n")
        self.assertEqual(f["chunks"], [24, 215, 4])
        self.assertTrue(f["prefill_logged_complete"])

    def test_a_real_phase_e_log(self):
        # a server of Phase E's that answered task 2558 and died in task 3078's main chunk
        t = (ROOT / "results" / "e1_20261207_065552" / "retry_spec-mtpe-n2-p30_rep7" / "server_logs" /
             "spec-mtpe-n2-p30__rep0.log").read_text(errors="replace")
        ok = R.task_facts(t[t.index("| task 2558 | new prompt") - 60:])
        self.assertEqual((ok["n_prompt_logged"], ok["chunks"]), (69, [24, 41, 4]))
        # the cuts this file computes are the ones the server logged
        self.assertEqual(ok["chunk_starts"], [0] + R.server_cuts(69))
        bad = R.task_facts(t[t.index("| task 3078 | new prompt") - 60:])
        self.assertEqual((bad["n_prompt_logged"], bad["chunk_starts"]), (243, [0, 24]))
        self.assertEqual(R.server_segments(243), [[0, 24], [24, 239], [239, 243]])
        self.assertIn("unspecified launch failure", " ".join(bad["error_lines"]))

    def test_the_cuts_follow_the_ubatch(self):
        # server-context.cpp at a274a3948: the user message's start, and 4 + ub and 4 before the end
        self.assertEqual(R.server_cuts(193), [24, 189])
        self.assertEqual(R.server_cuts(193, 128), [24, 61, 189])
        self.assertEqual(R.server_cuts(248, 128), [24, 116, 244])
        self.assertEqual(R.server_cuts(150, 128), [18, 24, 146])
        self.assertEqual(R.server_cuts(600), [24, 84, 596])
        self.assertEqual(R.largest_segment(243), 215)
        self.assertEqual(R.largest_segment(243, 128), 128)
        self.assertEqual(R.largest_segment(193, 256), 165)

    def test_the_fake_servers_walk_gives_the_same_cuts(self):
        # two implementations: the fake walks the prompt token by token, as the server's loop does
        sys.path.insert(0, str(ROOT / "tests"))
        try:
            import fake_replay_server as F
        finally:
            sys.path.pop(0)
        for ub in (16, 64, 128, 256, 512, 1024):
            for n in range(2, 700, 7):
                self.assertEqual(F.batch_starts(n, ub, 24), [0] + R.server_cuts(n, ub), (n, ub))

    def test_another_tasks_lines_are_not_this_ones(self):
        f = R.task_facts(self.LOG + "0.57 I slot   operator(): id  0 | task 9 | cached n_tokens = 100, "
                         "memory_seq_rm [100, end)\n0.57 I slot init_sampler: id  0 | task 9 | init sampler\n")
        self.assertEqual(f["chunk_starts"], [0, 24])
        self.assertFalse(f["prefill_logged_complete"])

    def test_the_xid_lines_are_the_pids_own(self):
        text = ("2026-12-07T06:59:50+08:00 h kernel: NVRM: Xid (PCI:0000:01:00): 109, pid=123, name=llama-server, "
                "channel 0x00000004, errorString CTX SWITCH TIMEOUT, Info 0xc003\n"
                "2026-12-07T06:59:51+08:00 h kernel: NVRM: Xid (PCI:0000:01:00): 109, pid=1234, name=llama-server, "
                "channel 0x00000004, Info 0xc003\n"
                "2026-12-07T06:59:52+08:00 h kernel: NVRM: Xid (PCI:0000:01:00): 13, pid=12, name=x, Info 0x0\n")
        self.assertEqual(len(R.xid_lines(text, 123)), 1)
        self.assertIn("pid=123,", R.xid_lines(text, 123)[0])
        self.assertEqual(R.XID.search(R.xid_lines(text, 12)[0]).group(1), "13")
        self.assertEqual(R.xid_lines(text, 99), [])


class TheReplayAgainstAFakeServer(unittest.TestCase):

    def test_a_block_without_failures_writes_its_rows(self):
        k = Kit({"token_counts": mt_token_counts()})
        p = k.run(QUICK + ["--requests", str(N_QUICK)])
        self.assertEqual(p.returncode, 0, p.stderr)
        rows = k.rows()
        self.assertEqual(len(rows), N_QUICK)
        self.assertEqual(sorted(r["prompt_id"] for r in rows),
                         sorted(list(R.MT_IDS) + [f"syn_m{m:03d}" for m in range(120, 181, 10)]))
        for r in rows:
            self.assertEqual(r["outcome"], "ok")
            self.assertEqual((r["instance"], r["block"], r["kind"], r["scored"]), (1, 0, "prefill", True))
            self.assertLessEqual(r["t_start_unix"], r["t_end_unix"])
            n = r["n_prompt_server"]
            self.assertEqual(r["n_prompt_logged"], n)
            self.assertEqual(r["n_prompt_calibrated"], n)
            self.assertEqual(r["chunks"], [24, n - 28, 4])
            self.assertEqual((r["largest_segment"], r["ub_effective"], r["cuts_match"]), (n - 28, 512, True))
            if r["prompt_set"] == "synthetic":
                self.assertEqual(r["largest_segment"], r["target_main"])
            else:
                self.assertEqual(n, R.MT_EXPECTED_TOKENS[r["prompt_id"]])
        for b in k.bodies():
            self.assertEqual((b["max_tokens"], b["cache_prompt"]), (1, False))
        env = json.loads((k.out / "replay_env.json").read_text())
        self.assertEqual(env["conditions"]["arm"], "baseline")
        self.assertTrue((k.out / "REPLAY_COMPLETE.json").exists())
        self.assertEqual(alive_fakes(k.state), [])

    def test_a_crash_is_recorded_with_its_xid_and_the_server_replaced(self):
        k = Kit({"token_counts": mt_token_counts(), "die_at": [150 + 28], "die_max": 2, "decoy_xid": True})
        p = k.run(QUICK + ["--requests", str(2 * N_QUICK)])
        self.assertEqual(p.returncode, 0, p.stderr)
        rows = k.rows()
        self.assertEqual(len(rows), 2 * N_QUICK)
        crashes = [r for r in rows if r["outcome"] != "ok"]
        self.assertEqual([r["outcome"] for r in crashes], ["crash", "crash"])
        self.assertEqual({r["prompt_id"] for r in crashes}, {"syn_m150"})
        pids = [i["pid"] for i in k.instances()]
        self.assertEqual(len(set(pids)), 3)
        for r in crashes:
            self.assertEqual(r.get("exit_code"), 134)
            self.assertEqual((r["n_prompt_logged"], r["chunk_starts"]), (178, [0, 24]))
            self.assertEqual(r["segment_at_failure"], [24, 174])
            self.assertTrue(any("unspecified launch failure" in x for x in r["error_lines"]))
            # its own server's line, and neither the decoy's nor the other crash's
            self.assertEqual(len(r["xid_lines"]), 1)
            self.assertIn(f"pid={r['server_pid']},", r["xid_lines"][0])
            self.assertEqual(r["xid_codes"], [109])
        # each crash ended its server, and the next request went to a new one
        for r in crashes:
            nxt = next(x for x in rows if x["seq"] == r["seq"] + 1) if r["seq"] < len(rows) else None
            if nxt:
                self.assertEqual(nxt["instance"], r["instance"] + 1)
                self.assertNotEqual(nxt["server_pid"], r["server_pid"])
        ends = [i["end_reason"] for i in k.instances()]
        self.assertTrue(ends[0].startswith("died at seq"), ends)
        self.assertTrue(ends[1].startswith("died at seq"), ends)
        self.assertTrue(all(r.get("died_by_itself") for r in crashes))
        self.assertEqual(alive_fakes(k.state), [])
        # and the report reads it
        text = REP.report([k.out])
        self.assertIn("2 of 2 crashes have an Xid line naming their server's pid.", text)
        self.assertIn("| syn_m150 | 178 | [24, 174) = 150 | crash |", text)

    def test_a_log_without_the_lines_stops_the_wait(self):
        k = Kit({"token_counts": mt_token_counts(), "quiet_log": True})
        t0 = time.monotonic()
        p = k.run(QUICK + ["--requests", "6"])
        self.assertEqual(p.returncode, 0, p.stderr)
        # three waits of 2 s, then none
        self.assertLess(time.monotonic() - t0, 6 * 2.0)
        self.assertEqual(json.loads((k.out / "REPLAY_COMPLETE.json").read_text())["answered_without_logged_chunks"], 6)

    def test_under_ub_128_the_crash_is_in_the_128_batch(self):
        k = Kit({"token_counts": mt_token_counts(), "die_at": [178], "die_max": 1})
        p = k.run(QUICK + ["--requests", str(N_QUICK), "--ub", "128"])
        self.assertEqual(p.returncode, 0, p.stderr)
        rows = k.rows()
        (c,) = [r for r in rows if r["outcome"] != "ok"]
        # 178 tokens at -ub 128: cut at 24, 46 and 174
        self.assertEqual((c["chunk_starts"], c["segment_at_failure"]), ([0, 24, 46], [46, 174]))
        for r in rows:
            if r["outcome"] == "ok":
                self.assertTrue(r["cuts_match"], r)
                self.assertEqual(r["chunk_starts"], [x[0] for x in r["segments_expected"]])
                n = r["n_prompt"]
                # [24, n - 132) and [n - 132, n - 4): the larger; below 157 tokens, [24, n - 4)
                self.assertEqual(r["largest_segment"], n - 28 if n - 28 <= 128 else max(128, n - 156), n)
        text = REP.report([k.out])
        self.assertIn("| syn_m150 | 178 | [46, 174) = 128 | crash |", text)
        self.assertNotIn("logged batch starts are not the cuts", text)

    def test_a_timeout_with_a_cuda_error_in_the_log_is_a_crash(self):
        k = Kit({"token_counts": mt_token_counts(), "hang_at": [178], "hang_max": 1, "hang_with_error": True})
        p = k.run(QUICK + ["--requests", str(N_QUICK), "--request-timeout-s", "1.5"])
        self.assertEqual(p.returncode, 0, p.stderr)
        (c,) = [r for r in k.rows() if r["outcome"] != "ok"]
        self.assertEqual((c["outcome"], c.get("died_by_itself")), ("crash", False))

    def test_the_replay_stops_when_its_driver_is_gone(self):
        # with the offsets as booted, and zeroed: the check does not depend on the mode
        for extra in ([], ["--offsets-zeroed", "2120,9751"]):
            k = Kit({"token_counts": mt_token_counts(), "delay_s": 0.1})
            driver = subprocess.Popen(["sleep", "300"])
            # killed and left unreaped: a zombie is gone as well
            killer = threading.Thread(target=lambda: (wait_for(lambda: k.rows()), driver.kill()))
            killer.start()
            try:
                # without the check it would run out its budget and end 0
                p = k.run(QUICK + ["--budget-s", "20", *extra], env={"REPLAY_LOCK_PID": str(driver.pid)},
                          lock_pid=driver.pid, timeout=90)
            finally:
                driver.kill()
                driver.wait()
                killer.join()
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertIn(f"the driver (pid {driver.pid}) is gone",
                          json.loads((k.out / "REPLAY_STOPPED.json").read_text())["reason"])
            self.assertIn("the driver", k.instances()[-1]["end_reason"])
            self.assertEqual({r["conditions"]["offsets_zeroed"] for r in k.rows()}, {bool(extra)}, extra)

    def test_a_crash_without_an_xid_line_is_still_a_crash(self):
        k = Kit({"token_counts": mt_token_counts(), "die_at": [178], "die_max": 1, "xid": False, "decoy_xid": False})
        p = k.run(QUICK + ["--requests", str(N_QUICK)])
        self.assertEqual(p.returncode, 0, p.stderr)
        (c,) = [r for r in k.rows() if r["outcome"] != "ok"]
        self.assertEqual((c["outcome"], c["xid_lines"], c["xid_codes"]), ("crash", [], []))

    def test_a_hang_is_stopped_and_the_run_goes_on(self):
        k = Kit({"token_counts": mt_token_counts(), "hang_at": [178], "hang_max": 1})
        p = k.run(QUICK + ["--requests", str(N_QUICK), "--request-timeout-s", "1.5"])
        self.assertEqual(p.returncode, 0, p.stderr)
        rows = k.rows()
        (h,) = [r for r in rows if r["outcome"] != "ok"]
        self.assertEqual(h["outcome"], "hang")
        self.assertEqual(len(rows), N_QUICK)
        self.assertTrue(k.instances()[0]["end_reason"].startswith("timeout at seq"))
        self.assertEqual(len(k.instances()), 2)
        self.assertEqual(alive_fakes(k.state), [])

    def test_a_server_slow_to_exit_after_its_cuda_error_is_a_crash(self):
        k = Kit({"token_counts": mt_token_counts(), "die_at": [178], "die_max": 1, "die_linger_s": 4})
        p = k.run(QUICK + ["--requests", str(N_QUICK), "--death-wait-s", "0.5"])
        self.assertEqual(p.returncode, 0, p.stderr)
        (c,) = [r for r in k.rows() if r["outcome"] != "ok"]
        self.assertEqual((c["outcome"], c.get("died_by_itself")), ("crash", False))
        self.assertEqual(alive_fakes(k.state), [])

    def test_a_broken_connection_without_an_error_is_not_a_crash(self):
        k = Kit({"token_counts": mt_token_counts(), "drop_at": [178], "drop_max": 1})
        p = k.run(QUICK + ["--requests", str(N_QUICK), "--death-wait-s", "0.5"])
        self.assertEqual(p.returncode, 0, p.stderr)
        (c,) = [r for r in k.rows() if r["outcome"] != "ok"]
        self.assertEqual(c["outcome"], "conn_error")
        self.assertEqual(len(k.instances()), 2)

    def test_a_server_that_died_between_requests_charges_no_request(self):
        temps = "\n".join(["60, 2025"] * 40) + "\n"
        k = Kit({"token_counts": mt_token_counts(), "die_idle_after": 0.0})
        (k.state / "temps").write_text(temps)
        p = k.run(QUICK + ["--requests", "3", "--thermal", "cold", "--idle-s", "0.4"])
        self.assertEqual(p.returncode, 0, p.stderr)
        rows = k.rows()
        self.assertEqual([r["outcome"] for r in rows], ["ok"] * 3)
        self.assertEqual([r["temp_before_c"] for r in rows], [60] * 3)
        ends = [i["end_reason"] for i in k.instances()]
        self.assertGreaterEqual(sum("between requests" in e for e in ends), 2, ends)

    def test_a_failing_crash_gate_stops_the_run(self):
        k = Kit({"token_counts": mt_token_counts(), "die_at": [178]})
        p = k.run(QUICK + ["--requests", str(3 * N_QUICK), "--crash-gate", "false"])
        self.assertEqual(p.returncode, 3, p.stderr)
        rows = k.rows()
        self.assertEqual(rows[-1]["outcome"], "crash")
        self.assertTrue((k.out / "CRASH_GATE_FAILED").exists())
        self.assertTrue((k.out / "REPLAY_STOPPED.json").exists())
        self.assertEqual(len(k.instances()), 1)

    def test_a_passing_crash_gate_lets_it_go_on(self):
        k = Kit({"token_counts": mt_token_counts(), "die_at": [178], "die_max": 1})
        p = k.run(QUICK + ["--requests", str(N_QUICK), "--crash-gate", "true"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(k.rows()), N_QUICK)

    def test_the_conditions_reach_the_server_and_the_rows(self):
        k = Kit({"token_counts": mt_token_counts()})
        p = k.run(QUICK + ["--requests", "2", "--launch-blocking", "--disable-graphs", "--ub", "128",
                           "--arm", "spec-mtpe-n1"])
        self.assertEqual(p.returncode, 0, p.stderr)
        (argv_f,) = k.state.glob("argv_*.json")
        argv = json.loads(argv_f.read_text())
        self.assertEqual(argv[-4:], ["--spec-type", "draft-mtp", "-ub", "128"])
        self.assertEqual(argv.count("-ub"), 1)
        self.assertIn("draft-mtp", argv)
        env = json.loads(next(k.state.glob("env_*.json")).read_text())
        self.assertEqual((env.get("CUDA_LAUNCH_BLOCKING"), env.get("GGML_CUDA_DISABLE_GRAPHS")), ("1", "1"))
        inst = k.instances()[0]
        self.assertEqual(inst["env_seen"]["CUDA_LAUNCH_BLOCKING"], "1")
        c = k.rows()[0]["conditions"]
        self.assertEqual((c["arm"], c["ub"], c["launch_blocking"], c["disable_graphs"]),
                         ("spec-mtpe-n1", 128, True, True))

    def test_without_conditions_the_server_gets_none_of_them(self):
        k = Kit({"token_counts": mt_token_counts()})
        p = k.run(QUICK + ["--requests", "1"])
        self.assertEqual(p.returncode, 0, p.stderr)
        argv = json.loads(next(k.state.glob("argv_*.json")).read_text())
        self.assertNotIn("-ub", argv)
        env = json.loads(next(k.state.glob("env_*.json")).read_text())
        self.assertNotIn("CUDA_LAUNCH_BLOCKING", env)
        self.assertNotIn("GGML_CUDA_DISABLE_GRAPHS", env)

    def test_a_decode_precedes_each_prefill(self):
        k = Kit({"token_counts": mt_token_counts()})
        p = k.run(QUICK + ["--requests", "4", "--precede-decode"])
        self.assertEqual(p.returncode, 0, p.stderr)
        rows = k.rows()
        self.assertEqual([r["kind"] for r in rows], ["decode", "prefill"] * 4)
        for d, f in zip(rows[::2], rows[1::2]):
            self.assertEqual((d["max_tokens"], d["prompt_id"], d["scored"]), (512, R.DECODE_PROMPT, False))
            self.assertEqual(f["preceded_by_seq"], d["seq"])
            self.assertEqual(f["max_tokens"], 1)
        self.assertEqual([b["max_tokens"] for b in k.bodies()], [512, 1] * 4)

    def test_a_warm_start_decodes_until_the_card_is_warm(self):
        k = Kit({"token_counts": mt_token_counts()})
        (k.state / "temps").write_text("70, 2025\n75, 2025\n82, 2010\n")
        p = k.run(QUICK + ["--requests", "2", "--thermal", "warm", "--warm-temp", "80"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([r["kind"] for r in k.rows()], ["warmup", "warmup", "prefill", "prefill"])
        self.assertEqual([r.get("temp_before_c") for r in k.rows()[:2]], [70, 75])

    def test_the_mt_bench_prompts_must_tokenize_as_in_phase_e(self):
        k = Kit()
        p = k.run(QUICK + ["--requests", "5"])
        self.assertEqual(p.returncode, 2)
        self.assertEqual(k.rows(), [])
        self.assertIn("Phase E's counts", json.loads((k.out / "REPLAY_STOPPED.json").read_text())["reason"])
        p = Kit().run(QUICK + ["--requests", "1", "--expected-counts", "none"])
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_a_term_stops_the_server(self):
        k = Kit({"token_counts": mt_token_counts(), "delay_s": 0.2})
        k.lock.write_text(f"pid={os.getpid()} test\n")
        e = {"PATH": f"{k.bin}:/usr/bin:/bin", "HOME": str(k.t), "REPLAY_LOCK_PID": str(os.getpid()),
             "LLAMA_SERVER_BIN": str(k.server), "MODEL_TARGET": "/x/m.gguf", **PHASE_E_ENV,
             "BENCH_PIN_CPUS": "", "BENCH_PORT": str(k.port)}
        with Adopted() as adopted:
            proc = subprocess.Popen([PY, str(ROOT / "bench" / "prefill_replay.py"), "--out", str(k.out),
                                     "--lock", str(k.lock), *QUICK, "--budget-s", "100"], env=e,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                for _ in range(300):
                    if k.rows():
                        break
                    time.sleep(0.1)
                self.assertTrue(k.rows())
                proc.send_signal(signal.SIGTERM)
                proc.communicate(timeout=60)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
                pids = alive_fakes(k.state)
                stop_fakes(k.state, adopted)
        self.assertEqual(pids, [])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("signal", json.loads((k.out / "REPLAY_STOPPED.json").read_text())["reason"])
        self.assertIn("signal", k.instances()[-1]["end_reason"])


class NothingRunsWithoutTheDriversLock(unittest.TestCase):

    def test_no_owner(self):
        k = Kit({"token_counts": mt_token_counts()})
        p = k.run(QUICK + ["--requests", "1"], env={"REPLAY_LOCK_PID": None})
        self.assertEqual(p.returncode, 2)
        self.assertIn("REPLAY_LOCK_PID", p.stderr)
        self.assertEqual(k.servers_started(), 0)

    def test_a_lock_held_by_another(self):
        k = Kit({"token_counts": mt_token_counts()})
        p = k.run(QUICK + ["--requests", "1"], lock_pid=1)
        self.assertEqual(p.returncode, 2)
        self.assertIn("held by another", p.stderr)
        self.assertEqual(k.servers_started(), 0)
        self.assertFalse((k.out / "requests.jsonl").exists())

    def test_the_operators_cuda_variables(self):
        k = Kit({"token_counts": mt_token_counts()})
        p = k.run(QUICK + ["--requests", "1"], env={"CUDA_LAUNCH_BLOCKING": "1"})
        self.assertEqual(p.returncode, 2)
        self.assertIn("CUDA_LAUNCH_BLOCKING", p.stderr)
        self.assertEqual(k.servers_started(), 0)

    def test_bad_options(self):
        for args in (["--ub", "8", "--requests", "1"], ["--requests", "1", "--idle-s", "5"], [],
                     ["--requests", "1", "--locked-clocks", "2000,1500"], ["--requests", "1", "--synth", "x"],
                     ["--req", "1"], ["--requests", "1", "--precede", "--ub", "128"],
                     ["--requests", "1", "--thermal", "cold", "--precede-decode"],
                     ["--requests", "1", "--offsets-zeroed", "2120"],
                     ["--requests", "1", "--offsets-zeroed", "2120,9751", "--locked-clocks", "210,1995"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                R.parse_args(["--out", "/x", "--lock", "/x", *args])

    def test_the_crash_gate_expects_the_state_the_run_is_in(self):
        base = ["--out", "/x", "--lock", "/x", "--requests", "1"]
        zeroed = ["--offsets-zeroed", "2120,9751"]
        for args in ([*zeroed, "--crash-gate", "bash bench/gpu_state.sh --expect"],
                     [*zeroed, "--crash-gate", "bash bench/gpu_state.sh --expect-zeroed 2220,10151"],
                     [*zeroed, "--crash-gate", "bash bench/gpu_state.sh --expect-zeroed 2120,9751 --expect"],
                     ["--crash-gate", "bash bench/gpu_state.sh --expect-zeroed 2120,9751"]):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                R.parse_args([*base, *args])
            self.assertIn("crash gate", err.getvalue(), args)
        a = R.parse_args([*base, *zeroed, "--crash-gate", "bash bench/gpu_state.sh --expect-zeroed 2120,9751"])
        self.assertTrue(R.conditions(a)["offsets_zeroed"])
        a = R.parse_args([*base, "--crash-gate", "bash bench/gpu_state.sh --expect"])
        self.assertFalse(R.conditions(a)["offsets_zeroed"])


# ------------------------------------------------------------------ driver ----

from tests.test_phase_d import kit_tmpdir  # noqa: E402  the driver's TMPDIR in its kit


def run_bounded(argv, env, limit, on_start=None, stderr=subprocess.PIPE, stdout=subprocess.PIPE):
    """The driver in a session of its own, killed with that session when it ends or times out."""
    p = subprocess.Popen(argv, env=kit_tmpdir(argv, env), stdout=stdout, stderr=stderr, text=True,
                         start_new_session=True)
    # the session's group is killed before the driver is reaped, while its id is still the driver's
    out, err, timed_out = end_session(p, limit, on_start)
    return None if timed_out else subprocess.CompletedProcess(argv, p.returncode, out, err)


def sampler_env(runs: Path) -> re.Pattern:
    """The environment entry of a GPU sampler writing telemetry into a run under `runs`, and of its children."""
    return re.compile(rb"\0BENCH_TELEMETRY_OUT=" + re.escape(str(runs).encode()) + rb"/[^/\0]+/telemetry\.csv\0")


def outlived(adopted: Adopted, runs: Path) -> list[int]:
    """The pids among those `adopted` stopped whose environment makes them a GPU sampler of a run under
    `runs`, or one of its children: a sampler the driver left."""
    want = sampler_env(runs)
    return sorted(pid for pid, e in adopted.environ.items() if want.search(b"\0" + e))


def samplers(runs: Path) -> list[int]:
    """The pids whose environment writes telemetry into a run under `runs`: the GPU sampler and its children.
    It reads the host's processes: an assertion's, never a kill's."""
    want = sampler_env(runs)
    pids = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            with contextlib.suppress(OSError):
                if want.search(b"\0" + (d / "environ").read_bytes()):
                    pids.append(int(d.name))
    return pids


DRIVER_STUBS = {
    "python3": '''#!/bin/bash
case "$1" in
  -m) exit 0 ;;
  bench/quiet_host.py) exec @PY@ "$@" --only-env "QWEN4_KIT=@STATE@" ;;
  # the preflight's refusal by name: the host's own llama-servers are not this test's
  bench/own_signal.py) if [ "$2" = --any-named ]; then [ -e "@STATE@/server_running" ] && { echo 1; exit 1; }; exit 0; fi ;;
esac
exec @PY@ "$@"
''',
    "taskset": '#!/bin/bash\n[ "$1" = -c ] && shift 2\nexec "$@"\n',
    "chrt": '#!/bin/bash\nshift 2\nexec "$@"\n',
    "ss": '#!/bin/bash\nexit 0\n',
    "pgrep": ('#!/bin/bash\n[ "$*" = "-x llama-server" ] && { [ -e "@STATE@/server_running" ] && echo 1; '
              '[ -e "@STATE@/server_running" ]; exit; }\nexec /usr/bin/pgrep "$@"\n'),
}


class TheDriverUnderStubs(unittest.TestCase):
    """bench/run_replay.sh against the fake server and stub binaries."""

    limit = 180

    def kit(self, conf=None, load="0.10"):
        t = scratch()
        repo = t / "repo"
        for f in ("bench/run_replay.sh", "bench/prefill_replay.py", "bench/retest_runner.py", "bench/gpu_state.sh",
                  "bench/gpu_telemetry.sh", "bench/quiet_host.py", "bench/vram_temp.py", "bench/own_signal.py",
                  "bench/pdeath_exec.py", "bench/prompts/mt_bench_question.jsonl", "tests/fake_replay_server.py",
                  "tests/descent.py", "PREREGISTRATION.md"):
            (repo / f).parent.mkdir(parents=True, exist_ok=True)
            (repo / f).write_text((ROOT / f).read_text())
        port = free_port()
        src = (repo / "bench" / "run_replay.sh").read_text()
        for old, new in (("/proc/loadavg", str(t / "loadavg")), ("OBS_TIMEOUT=60\n", "OBS_TIMEOUT=5\n"),
                         ("BENCH_PORT=18131", f"BENCH_PORT={port}")):
            self.assertGreaterEqual(src.count(old), 1, old)
            src = src.replace(old, new)
        (repo / "bench" / "run_replay.sh").write_text(src)
        (t / "loadavg").write_text(f"{load} 0.10 0.10 1/1 1\n")
        models = repo / "models" / "UD-IQ4_XS"
        models.mkdir(parents=True)
        reg = re.findall(r"^\s*- `(-0000\d-of-00002\.gguf)` ([0-9,]+) bytes, `([0-9a-f]{64})`",
                         (ROOT / "PREREGISTRATION.md").read_text(), re.M)
        self.assertEqual(len(reg), 2)
        for part, size, sha in reg:
            name = f"Qwen4-35B-A3B-UD-IQ4_XS{part}"
            with open(models / name, "wb") as fh:
                fh.truncate(int(size.replace(",", "")))
            (models / f"{name}.sha256ok").write_text(f"{sha}  UD-IQ4_XS/{name}\n")
        k = Kit({"token_counts": mt_token_counts(), **(conf or {})}, repo=repo)
        srv = repo / "llama.cpp" / "build" / "bin"
        srv.mkdir(parents=True)
        shutil.copy(k.server, srv / "llama-server")
        for name, text in DRIVER_STUBS.items():
            (k.bin / name).write_text(text.replace("@STATE@", str(k.state)).replace("@PY@", PY))
            (k.bin / name).chmod(0o755)
        (k.t / ".claude").mkdir()
        (k.t / ".claude" / "settings.json").write_text('{"idleCompaction": false}')
        k.repo = repo
        return k

    def drive(self, k, args, on_start=None, **env):
        e = {"HOME": str(k.t), "PATH": f"{k.bin}:/usr/bin:/bin", **env}
        with Adopted() as adopted:
            try:
                p = run_bounded(["bash", str(k.repo / "bench" / "run_replay.sh"), *args], e, self.limit, on_start)
            finally:
                leftover = alive_fakes(k.state)
                stop_fakes(k.state, adopted)
        if p is None:
            self.fail(f"the driver did not finish within {self.limit} s")
        self.assertEqual(leftover, [], "a fake server outlived the driver")
        runs = sorted((k.repo / "results" / "diag").glob("xid_replay_*"))
        return p, (runs[0] if runs else None)

    def smi(self, k) -> list[str]:
        f = k.state / "smi.log"
        return [x for x in f.read_text().splitlines() if "-lgc" in x or "-rgc" in x] if f.exists() else []

    def nothing_ran(self, k, out):
        self.assertIsNone(out)
        self.assertEqual(k.servers_started(), 0)
        self.assertFalse((k.t / ".gpu-in-use.lock").exists())
        self.assertFalse((k.repo / ".gpu-in-use.lock").exists())

    def test_a_run_with_a_crash_completes(self):
        k = self.kit({"die_at": [178], "die_max": 1})
        p, out = self.drive(k, ["--label", "t", *QUICK, "--requests", str(N_QUICK)])
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertTrue(out.name.endswith("_t"))
        for f in ("RUN_COMPLETE", "REPLAY_COMPLETE.json", "env.txt", "telemetry.csv", "kernel.log", "ps_start.txt",
                  "ps_end.txt", "gpu_state.txt", "gpu_state_after.txt", "HOST_ACTIVITY.txt", "requests.jsonl"):
            self.assertTrue((out / f).exists(), f)
        rows = jsonl(out / "requests.jsonl")
        self.assertEqual(len(rows), N_QUICK)
        (c,) = [r for r in rows if r["outcome"] == "crash"]
        self.assertEqual(len(c["xid_lines"]), 1)
        self.assertFalse((k.t / ".gpu-in-use.lock").exists())
        self.assertEqual(self.smi(k), [])
        env = json.loads((out / "replay_env.json").read_text())
        self.assertIsNone(env["conditions"]["locked_clocks"])
        self.assertEqual(env["args"]["crash_gate"], "bash bench/gpu_state.sh --expect")
        # the offsets as booted: nothing assigned, and the rows say so
        self.assertFalse(env["conditions"]["offsets_zeroed"])
        self.assertEqual({r["conditions"]["offsets_zeroed"] for r in rows}, {False})
        self.assertFalse((k.state / "nvs_assign.log").exists())
        self.assertIn("offsets_zeroed: no", (out / "env.txt").read_text())

    def test_a_lock_held_refuses_the_run(self):
        k = self.kit()
        (k.t / ".gpu-in-use.lock").write_text("pid=1 another run\n")
        p, out = self.drive(k, [*QUICK, "--requests", "1"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("another run", p.stderr)
        self.assertIsNone(out)
        self.assertEqual(k.servers_started(), 0)
        self.assertEqual((k.t / ".gpu-in-use.lock").read_text(), "pid=1 another run\n")

    def test_a_host_that_is_not_quiet_refuses_the_run(self):
        k = self.kit()
        env = {**os.environ, "QWEN4_KIT": str(k.state)}
        stray = subprocess.Popen(["sleep", "300"], env=env, start_new_session=True)
        try:
            p, out = self.drive(k, [*QUICK, "--requests", "1"])
        finally:
            stray.kill()
            stray.wait()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not quiet", p.stderr)
        self.nothing_ran(k, out)

    def test_a_load_of_one_refuses_the_run(self):
        k = self.kit(load="1.00")
        p, out = self.drive(k, [*QUICK, "--requests", "1"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("load average is 1.00", p.stderr)
        self.nothing_ran(k, out)

    def test_options_the_driver_sets_or_that_are_invalid_are_refused_first(self):
        for args, text in ((["--out", "/x", "--requests", "1"], "an option the driver sets"),
                           (["--lock", "/x", "--requests", "1"], "an option the driver sets"),
                           (["--ou", "/x", "--requests", "1"], "an option the driver sets"),
                           (["--crash", "true", "--requests", "1"], "an option the driver sets"),
                           (["--locked=1,2", "--requests", "1"], "an option the driver sets"),
                           (["--kernel-log", "x", "--requests", "1"], "an option the driver sets"),
                           (["--offsets-zeroed", "2120,9751", "--requests", "1"], "an option the driver sets"),
                           (["--offsets=2120,9751", "--requests", "1"], "an option the driver sets"),
                           (["--check", "--requests", "1"], "an option the driver sets"),
                           (["--lgc", "2000", "--requests", "1"], "is not MIN,MAX"),
                           (["--lgc", "2000,1500", "--requests", "1"], "is not MIN,MAX"),
                           (["--ub", "4", "--requests", "1"], "options are not valid"),
                           (["--label", "a b", "--requests", "1"], "is not 1 to 40")):
            k = self.kit()
            p, out = self.drive(k, args)
            self.assertNotEqual(p.returncode, 0, args)
            self.assertIn(text, p.stderr, args)
            self.nothing_ran(k, out)
            self.assertEqual(self.smi(k), [])

    def test_lgc_is_set_and_restored(self):
        k = self.kit()
        p, out = self.drive(k, ["--lgc", "1500,1995", *QUICK, "--requests", "3"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.smi(k), ["-i 0 -rgc", "-i 0 -lgc 1500,1995", "-i 0 -rgc"])
        lgc = (out / "lgc.txt").read_text()
        self.assertIn("restore checked before the lock", lgc)
        self.assertIn("locked: sudo -n nvidia-smi -i 0 -lgc 1500,1995", lgc)
        self.assertIn("restored:", lgc)
        env = json.loads((out / "replay_env.json").read_text())
        self.assertEqual(env["conditions"]["locked_clocks"], "1500,1995")

    def test_lgc_is_refused_when_the_restore_cannot_be_shown_to_work(self):
        k = self.kit()
        (k.state / "rgc_fail").write_text("")
        p, out = self.drive(k, ["--lgc", "1500,1995", *QUICK, "--requests", "1"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("cannot confirm that a locked clock could be restored", p.stderr)
        self.assertEqual(self.smi(k), ["-i 0 -rgc"])
        self.nothing_ran(k, out)

    def term_when_running(self, k, sig=signal.SIGTERM):
        def stop_when_running(proc):
            wait_for(lambda: any(f.stat().st_size for f in
                                 (k.repo / "results" / "diag").glob("xid_replay_*/requests.jsonl")))
            proc.send_signal(sig)
        return stop_when_running

    def test_lgc_is_restored_when_the_run_is_stopped(self):
        k = self.kit({"delay_s": 0.2})
        p, out = self.drive(k, ["--lgc", "1500,1995", *QUICK, "--budget-s", "100"],
                            on_start=self.term_when_running(k))
        self.assertEqual(p.returncode, 143, p.stderr)
        self.assertEqual(self.smi(k), ["-i 0 -rgc", "-i 0 -lgc 1500,1995", "-i 0 -rgc"])
        self.assertIn("restored:", (out / "lgc.txt").read_text())
        self.assertIn("stopped by signal SIGTERM", (out / "STOPPED.txt").read_text())
        self.assertFalse((out / "RUN_COMPLETE").exists())
        self.assertTrue(jsonl(out / "requests.jsonl"))

    def test_lgc_is_restored_when_the_replay_fails(self):
        k = self.kit({"token_counts": {}})    # the MT-Bench check refuses
        p, out = self.drive(k, ["--lgc", "1500,1995", *QUICK, "--requests", "1"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("the replay stopped", p.stderr)
        self.assertEqual(self.smi(k), ["-i 0 -rgc", "-i 0 -lgc 1500,1995", "-i 0 -rgc"])

    def test_a_restore_that_fails_is_tried_three_times_and_the_run_exits_3(self):
        k = self.kit()
        (k.state / "rgc_fail_second").write_text("")
        p, out = self.drive(k, ["--lgc", "1500,1995", *QUICK, "--requests", "1"])
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("NOT restored", p.stderr)
        self.assertIn("RESTORE FAILED", (out / "lgc.txt").read_text())
        self.assertTrue((out / "LGC_NOT_RESTORED").exists())
        self.assertFalse((out / "RUN_COMPLETE").exists())
        self.assertEqual(self.smi(k), ["-i 0 -rgc", "-i 0 -lgc 1500,1995"] + ["-i 0 -rgc"] * 3)

    def test_a_card_state_that_is_wrong_after_the_restore_exits_3(self):
        k = self.kit()
        (k.state / "rgc_breaks_state_second").write_text("")
        p, out = self.drive(k, ["--lgc", "1500,1995", *QUICK, "--requests", "1"])
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn("gpu_state.sh --expect failed after the restore", (out / "LGC_NOT_RESTORED").read_text())
        self.assertFalse((out / "RUN_COMPLETE").exists())

    def test_a_card_state_that_is_wrong_after_the_restore_check_refuses_the_lock(self):
        k = self.kit()
        (k.state / "rgc_breaks_state_first").write_text("")
        p, out = self.drive(k, ["--lgc", "1500,1995", *QUICK, "--requests", "1"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("after the restore check", p.stderr)
        self.assertEqual(self.smi(k), ["-i 0 -rgc"])
        self.nothing_ran(k, out)

    def test_on_a_signal_the_replay_is_stopped_before_the_clock_is_restored(self):
        k = self.kit({"delay_s": 0.2})
        (k.state / "record_replay_state").write_text("")
        p, out = self.drive(k, ["--lgc", "1500,1995", *QUICK, "--budget-s", "100"],
                            on_start=self.term_when_running(k))
        self.assertEqual(p.returncode, 143, p.stderr)
        states = (k.state / "replay_state_at_rgc").read_text().split()
        self.assertTrue(states, "no replay process was seen at the restore")
        self.assertTrue(all(x.startswith("T") for x in states), states)
        self.assertEqual(self.smi(k), ["-i 0 -rgc", "-i 0 -lgc 1500,1995", "-i 0 -rgc"])
        self.assertEqual(alive_fakes(k.state), [])

    def test_the_server_argv_is_phase_es(self):
        # the argv the driver's environment gives, against the one Phase E's arm-runs recorded
        for arm in R.ARMS:
            k = self.kit()
            p, out = self.drive(k, [*QUICK, "--requests", "1", "--arm", arm])
            self.assertEqual(p.returncode, 0, p.stderr)
            got = json.loads((out / "replay_env.json").read_text())["server_argv"]
            rec = json.loads((ROOT / "results" / "e1_20261207_065552" / "sq1" / f"{arm}__rep0.json").read_text())
            want = rec["argv"]
            got = [want[3] if x == str(k.repo / "llama.cpp" / "build" / "bin" / "llama-server") else
                   want[5] if x.endswith("UD-IQ4_XS-00001-of-00002.gguf") else x for x in got]
            got[got.index("--port") + 1] = "18131"
            self.assertEqual(got, want, arm)


CORE = "[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels"
MEM = "[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels"
SET = [f"set {CORE}=0", f"set {MEM}=0"]
RESTORE = [f"restore {CORE}=100", f"restore {MEM}=800"]


class TheZeroedOffsets(unittest.TestCase):
    """bench/run_replay.sh --zero-offsets against stub nvidia-settings and nvidia-smi."""

    limit = 180
    kit = TheDriverUnderStubs.kit
    drive = TheDriverUnderStubs.drive
    smi = TheDriverUnderStubs.smi
    nothing_ran = TheDriverUnderStubs.nothing_ran
    term_when_running = TheDriverUnderStubs.term_when_running

    def assigns(self, k) -> list[str]:
        f = k.state / "nvs_assign.log"
        return f.read_text().splitlines() if f.exists() else []

    def offsets(self, k) -> str:
        f = k.state / "offsets"
        return f.read_text().strip() if f.exists() else "100 800"

    def restored(self, k, p, out):
        self.assertEqual(self.offsets(k), "100 800")
        self.assertFalse((out / "OFFSETS_NOT_RESTORED").exists())
        rec = (out / "offsets.txt").read_text()
        self.assertIn("restored: nvidia-settings -a 100, 800 exited 0 and read back '100 800'", rec)
        self.assertIn("bench/gpu_state.sh --expect passed after the restore", rec)
        self.assertIn("graphics_clock_offset=100", (out / "gpu_state_after_restore.txt").read_text())
        self.assertNotIn("WARNING", p.stderr)
        self.assertEqual(alive_fakes(k.state), [])

    def not_restored(self, k, p, out, why, head="WARNING: the clock offsets were NOT restored to +100 / +800: "):
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertIn(head, p.stderr)
        text = (out / "OFFSETS_NOT_RESTORED").read_text()
        self.assertIn(why, text)
        self.assertIn(f"sudo env DISPLAY=:0 nvidia-settings -c :0 -a '{CORE}=100' -a '{MEM}=800'", text)
        self.assertIn("RESTORE FAILED", (out / "offsets.txt").read_text())
        self.assertFalse((out / "RUN_COMPLETE").exists())

    def test_a_run_is_zeroed_its_crash_gate_expects_that_and_the_offsets_are_restored(self):
        k = self.kit({"die_at": [178], "die_max": 1})
        (k.state / "zeroed_max").write_text("2105, 9501\n")    # read from the card, not assumed
        p, out = self.drive(k, ["--zero-offsets", "--label", "z", *QUICK, "--requests", str(N_QUICK)])
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual(self.assigns(k), SET + RESTORE)
        self.restored(k, p, out)
        self.assertTrue((out / "RUN_COMPLETE").exists())
        self.assertEqual(self.smi(k), [])
        env = json.loads((out / "replay_env.json").read_text())
        self.assertTrue(env["conditions"]["offsets_zeroed"])
        self.assertEqual(env["args"]["offsets_zeroed"], "2105,9501")
        # the crash gate passed after the crash in the zeroed state, which --expect fails
        self.assertEqual(env["args"]["crash_gate"], "bash bench/gpu_state.sh --expect-zeroed 2105,9501")
        rows = jsonl(out / "requests.jsonl")
        self.assertEqual(len(rows), N_QUICK)
        self.assertEqual(len([r for r in rows if r["outcome"] == "crash"]), 1)
        self.assertEqual({r["conditions"]["offsets_zeroed"] for r in rows}, {True})
        self.assertFalse((out / "CRASH_GATE_FAILED").exists())
        # the checks before the change see the booted state, those after it the zeroed one
        self.assertIn("graphics_clock_offset=100", (out / "gpu_state.txt").read_text())
        for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
            st = (out / f).read_text()
            self.assertIn("graphics_clock_offset=0\nmemory_transfer_rate_offset=0\n", st, f)
            self.assertIn("clocks_max_graphics_mhz=2105\nclocks_max_memory_mhz=9501\n", st, f)
        envtxt = (out / "env.txt").read_text()
        self.assertIn("offsets_zeroed: yes", envtxt)
        self.assertIn("bash bench/gpu_state.sh --expect-zeroed 2105,9501", envtxt)
        rec = (out / "offsets.txt").read_text()
        for line in ("checked before the change", "read back '0 0'", "graphics 2105 MHz, memory 9501 MHz",
                     "--expect-zeroed 2105,9501 passed"):
            self.assertIn(line, rec)

    def test_a_crash_gate_of_the_booted_state_would_have_stopped_the_run(self):
        # the control for the test above: in the zeroed state, --expect fails and --expect-zeroed passes
        k = Kit()
        e = {"PATH": f"{k.bin}:/usr/bin:/bin", "HOME": str(k.t)}

        def state(*args):
            return subprocess.run(["bash", str(ROOT / "bench" / "gpu_state.sh"), *args], env=e,
                                  capture_output=True, text=True, timeout=30).returncode
        self.assertEqual((state("--expect"), state("--expect-zeroed", "2120,9751")), (0, 1))
        (k.state / "offsets").write_text("0 0\n")
        self.assertEqual((state("--expect"), state("--expect-zeroed", "2120,9751"),
                          state("--expect-zeroed", "2220,10151"), state("--expect-zeroed", "2120,9750")),
                         (1, 0, 1, 1))
        (k.state / "offsets").write_text("0 800\n")
        self.assertEqual(state("--expect-zeroed", "2220,10151"), 1)
        self.assertEqual((state("--expect-zeroed"), state("--expect-zeroed", "x"), state("--bogus")), (2, 2, 2))

    def test_a_replay_that_fails_mid_run_restores(self):
        k = self.kit({"token_counts": {}})    # the MT-Bench check refuses, after the first server started
        p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"])
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("the replay stopped", p.stderr)
        self.assertGreaterEqual(k.servers_started(), 1)
        self.assertEqual(self.assigns(k), SET + RESTORE)
        self.restored(k, p, out)
        self.assertFalse((out / "RUN_COMPLETE").exists())

    def test_a_signal_restores(self):
        for sig, code in ((signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, 129)):
            k = self.kit({"delay_s": 0.2})

            def send_when_running(proc, k=k, sig=sig):
                wait_for(lambda: any(f.stat().st_size for f in
                                     (k.repo / "results" / "diag").glob("xid_replay_*/requests.jsonl")))
                proc.send_signal(sig)
            p, out = self.drive(k, ["--zero-offsets", *QUICK, "--budget-s", "100"], on_start=send_when_running)
            self.assertEqual(p.returncode, code, p.stderr)
            self.assertEqual(self.assigns(k), SET + RESTORE, sig)
            self.restored(k, p, out)
            self.assertIn(f"stopped by signal {sig.name}", (out / "STOPPED.txt").read_text())
            self.assertFalse((out / "RUN_COMPLETE").exists())
            self.assertTrue(jsonl(out / "requests.jsonl"))

    def test_the_replay_is_stopped_before_the_restore_and_terminated_after_it(self):
        k = self.kit({"delay_s": 0.2})
        (k.state / "record_replay_state").write_text("")
        p, out = self.drive(k, ["--zero-offsets", *QUICK, "--budget-s", "100"],
                            on_start=self.term_when_running(k))
        self.assertEqual(p.returncode, 143, p.stderr)
        seen = k.state / "replay_state_at_restore"
        states = seen.read_text().split() if seen.exists() else []
        self.assertTrue(states, "no replay process was seen at the restore")
        self.assertTrue(all(x.startswith("T") for x in states), states)
        # its TERM came after: the replay's own handler wrote why it stopped
        self.assertEqual(json.loads((out / "REPLAY_STOPPED.json").read_text())["reason"],
                         f"stopped by signal {int(signal.SIGTERM)}")
        self.assertEqual(self.assigns(k), SET + RESTORE)
        self.restored(k, p, out)

    def test_an_interrupt_during_the_set_still_restores(self):
        k = self.kit()
        (k.state / "nvs_set_slow").write_text("")

        def term_while_setting(proc):
            wait_for(lambda: (k.state / "setting").exists())
            proc.send_signal(signal.SIGTERM)
        p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"], on_start=term_while_setting)
        self.assertEqual(p.returncode, 143, p.stderr)
        self.assertEqual(self.assigns(k), SET + RESTORE)
        self.restored(k, p, out)
        self.assertEqual(k.servers_started(), 0)

    def test_a_set_that_fails_restores_and_starts_nothing(self):
        k = self.kit()
        (k.state / "nvs_set_fails").write_text("")
        p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"])
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("nvidia-settings -a 0, 0 failed", p.stderr)
        self.assertEqual(self.assigns(k), SET[:1] + RESTORE)
        self.restored(k, p, out)
        self.assertEqual(k.servers_started(), 0)

    def test_a_read_back_that_is_not_0_after_the_set_restores_and_starts_nothing(self):
        k = self.kit()
        (k.state / "nvs_set_ignored").write_text("")
        p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"])
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("the offsets read back '100 800' after they were set to 0", p.stderr)
        self.assertIn("read back '100 800'", (out / "STOPPED.txt").read_text())
        self.assertEqual(self.assigns(k), SET + RESTORE)
        self.restored(k, p, out)
        self.assertEqual(k.servers_started(), 0)
        self.assertFalse((out / "replay_env.json").exists())

    def test_a_restore_that_fails_is_tried_three_times_and_the_run_exits_3(self):
        k = self.kit()
        (k.state / "nvs_restore_fails").write_text("")
        p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"])
        self.not_restored(k, p, out, "failed three times (last exit 1, read back '0 0')")
        self.assertEqual(self.assigns(k), SET + RESTORE[:1] * 3)
        self.assertEqual((out / "offsets.txt").read_text().count("restore attempt"), 3)
        self.assertEqual(self.offsets(k), "0 0")

    def test_a_read_back_that_is_not_100_800_after_the_restore_exits_3(self):
        k = self.kit()
        (k.state / "nvs_restore_ignored").write_text("")
        p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"])
        self.not_restored(k, p, out, "the offsets read back '0 0' after three restores, not '100 800'")
        self.assertEqual(self.assigns(k), SET + RESTORE * 3)

    def test_a_card_state_that_is_wrong_after_the_restore_exits_3(self):
        # the offsets are back: the warning says so, and names what else is wrong
        for setup, miss in (("nvs_restore_breaks_fan", "fan_control_state=1 (want 0)"),
                            ("nvs_restore_breaks_power", "power_limit_w=450 (want 420)")):
            k = self.kit()
            (k.state / setup).write_text("")
            p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"])
            self.not_restored(k, p, out, "bench/gpu_state.sh --expect failed after the restore: ",
                              head="WARNING: the clock offsets read back +100 / +800, but bench/gpu_state.sh "
                                   f"--expect failed after the restore, not as expected: {miss}\n")
            self.assertNotIn("NOT restored", p.stderr, setup)
            self.assertIn("refused until what that names is set back", p.stderr, setup)
            self.assertIn(f"not as expected: {miss}", (out / "OFFSETS_NOT_RESTORED").read_text(), setup)
            self.assertEqual(self.assigns(k), SET + RESTORE, setup)
            self.assertEqual(self.offsets(k), "100 800", setup)

    def test_a_restore_whose_command_fails_although_the_offsets_read_back_exits_3(self):
        k = self.kit()
        (k.state / "nvs_restore_exits_1").write_text("")
        p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"])
        why = ("on the last of three tries nvidia-settings -a 100, 800 exited 1, "
               "although the offsets read back '100 800'")
        self.not_restored(k, p, out, why, head=f"WARNING: the clock offsets read back +100 / +800, "
                                               f"but the restore is not confirmed: {why}\n")
        self.assertNotIn("NOT restored", p.stderr)
        self.assertNotIn("failed three times", p.stderr)
        self.assertEqual(self.assigns(k), SET + RESTORE * 3)
        self.assertEqual(self.offsets(k), "100 800")

    def test_a_half_zeroed_set_restores_and_starts_nothing(self):
        k = self.kit()
        (k.state / "nvs_set_half").write_text("")
        p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"])
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("the offsets read back '0 800' after they were set to 0, not '0 0'", p.stderr)
        self.assertEqual(self.assigns(k), SET + RESTORE)
        self.restored(k, p, out)
        self.assertEqual(k.servers_started(), 0)
        self.assertFalse((out / "telemetry.csv").exists())

    def test_a_half_restored_restore_exits_3(self):
        k = self.kit()
        (k.state / "nvs_restore_half").write_text("")
        p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"])
        self.not_restored(k, p, out, "the offsets read back '100 0' after three restores, not '100 800'")
        self.assertEqual(self.assigns(k), SET + RESTORE * 3)
        self.assertEqual(self.offsets(k), "100 0")

    def test_a_signal_with_stderr_on_a_pipe_without_a_reader_exits_as_a_signal(self):
        # ^C stops tee and the driver together: "stopped by signal" goes to a
        # pipe nobody reads, and the driver still records it and exits 130
        k = self.kit({"delay_s": 0.2})
        r, w = os.pipe()
        os.close(r)
        e = {"HOME": str(k.t), "PATH": f"{k.bin}:/usr/bin:/bin"}
        runs = k.repo / "results" / "diag"
        # what the driver leaves is stopped from below; a sampler among it is one the driver left
        with Adopted() as adopted:
            try:
                p = run_bounded(["bash", str(k.repo / "bench" / "run_replay.sh"), "--zero-offsets", *QUICK,
                                 "--budget-s", "100"], e, self.limit,
                                on_start=self.term_when_running(k, signal.SIGINT), stderr=w)
            finally:
                os.close(w)
                stop_fakes(k.state, adopted)
                _, rest = adopted.stop()
        left = outlived(adopted, runs)
        self.assertEqual(rest, [], "processes the driver started are still running")
        self.assertIsNotNone(p, f"the driver did not finish within {self.limit} s")
        self.assertEqual(p.returncode, 130, p.stdout)
        self.assertEqual(left, [], "the GPU sampler outlived the driver")
        (out,) = runs.glob("xid_replay_*")
        self.assertIn("stopped by signal SIGINT", (out / "STOPPED.txt").read_text())
        self.assertEqual(self.assigns(k), SET + RESTORE)
        self.assertEqual(self.offsets(k), "100 800")
        self.assertFalse((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertFalse((k.t / ".gpu-in-use.lock").exists())
        self.assertTrue((out / "kernel.log").exists())

    def test_a_warning_to_a_pipe_without_a_reader_does_not_stop_the_cleanup(self):
        # `bash bench/run_replay.sh ... 2>&1 | tee log`, then ^C: tee is gone
        # and the WARNING block goes to a pipe nobody reads
        k = self.kit()
        (k.state / "nvs_restore_fails").write_text("")
        r, w = os.pipe()
        os.close(r)
        e = {"HOME": str(k.t), "PATH": f"{k.bin}:/usr/bin:/bin"}
        runs = k.repo / "results" / "diag"
        # the sampler runs in a session of its own: whatever the driver did, it is stopped from below
        with Adopted() as adopted:
            try:
                p = run_bounded(["bash", str(k.repo / "bench" / "run_replay.sh"), "--zero-offsets", *QUICK,
                                 "--requests", "1"], e, self.limit, stderr=w)
            finally:
                os.close(w)
                stop_fakes(k.state, adopted)
                _, rest = adopted.stop()
        left = outlived(adopted, runs)
        self.assertEqual(rest, [], "processes the driver started are still running")
        self.assertIsNotNone(p, f"the driver did not finish within {self.limit} s")
        self.assertEqual(p.returncode, 3, p.stdout)
        self.assertEqual(left, [], "the GPU sampler outlived the driver")
        (out,) = runs.glob("xid_replay_*")
        self.assertTrue((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertFalse((out / "RUN_COMPLETE").exists())
        self.assertFalse((k.t / ".gpu-in-use.lock").exists())
        self.assertFalse((k.repo / ".gpu-in-use.lock").exists())
        self.assertTrue((out / "kernel.log").exists())
        self.assertIn("-i 0 -pl 420", (k.state / "smi.log").read_text().splitlines())

    def drive_stdout_to_a_dead_pipe(self, k):
        """The driver with stdout on a pipe nobody reads, as when only tee has died; stderr is kept."""
        r, w = os.pipe()
        os.close(r)
        e = {"HOME": str(k.t), "PATH": f"{k.bin}:/usr/bin:/bin"}
        runs = k.repo / "results" / "diag"
        with Adopted() as adopted:
            try:
                p = run_bounded(["bash", str(k.repo / "bench" / "run_replay.sh"), "--zero-offsets", *QUICK,
                                 "--requests", "1"], e, self.limit, stdout=w)
            finally:
                os.close(w)
                stop_fakes(k.state, adopted)
                _, rest = adopted.stop()
        left = outlived(adopted, runs)
        self.assertEqual(rest, [], "processes the driver started are still running")
        self.assertIsNotNone(p, f"the driver did not finish within {self.limit} s")
        self.assertEqual(left, [], "the GPU sampler outlived the driver")
        (out,) = runs.glob("xid_replay_*")
        self.assertFalse((k.t / ".gpu-in-use.lock").exists())
        self.assertFalse((k.repo / ".gpu-in-use.lock").exists())
        self.assertTrue((out / "kernel.log").exists())
        return p, out

    def test_a_dead_stdout_in_the_main_flow_stops_the_run_as_a_signal_and_restores(self):
        k = self.kit()
        p, out = self.drive_stdout_to_a_dead_pipe(k)
        self.assertEqual(p.returncode, 141, p.stderr)
        self.assertIn("stopped by signal SIGPIPE", (out / "STOPPED.txt").read_text())
        self.assertEqual(self.assigns(k), SET + RESTORE)
        self.assertEqual(self.offsets(k), "100 800")
        self.assertFalse((out / "OFFSETS_NOT_RESTORED").exists())

    def test_a_dead_stdout_with_a_failed_restore_still_exits_3(self):
        k = self.kit()
        (k.state / "nvs_restore_fails").write_text("")
        p, out = self.drive_stdout_to_a_dead_pipe(k)
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertTrue((out / "OFFSETS_NOT_RESTORED").exists())
        self.assertFalse((out / "RUN_COMPLETE").exists())

    def test_nothing_is_changed_unless_the_booted_state_is_read_first(self):
        for setup, text in (("nvs_query_fails", "reads the offsets as '', not '100 800'; nothing was changed"),
                            ("offsets", "reads the offsets as '50 800', not '100 800'; nothing was changed"),
                            ("fan_bad", "not the one every phase ran in (before the run)")):
            k = self.kit()
            (k.state / setup).write_text("50 800\n" if setup == "offsets" else "")
            p, out = self.drive(k, ["--zero-offsets", *QUICK, "--requests", "1"])
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn(text, p.stderr, setup)
            self.nothing_ran(k, out)
            self.assertEqual(self.assigns(k), [], setup)

    def test_it_is_never_combined_with_lgc(self):
        for args in (["--zero-offsets", "--lgc", "210,1995"], ["--lgc", "210,1995", "--zero-offsets"],
                     ["--lgc=210,1995", "--zero-offsets"]):
            k = self.kit()
            p, out = self.drive(k, [*args, *QUICK, "--requests", "1"])
            self.assertEqual(p.returncode, 2, args)
            self.assertIn("--zero-offsets and --lgc are never combined", p.stderr, args)
            self.nothing_ran(k, out)
            self.assertEqual((self.assigns(k), self.smi(k)), ([], []), args)
            self.assertFalse((k.state / "nvs.log").exists(), args)

    def test_nvidia_settings_is_found_on_the_path_where_the_stub_is(self):
        # a path, absolute or not, would pass the stubs by and reach the card from a test
        scripts = sorted((ROOT / "bench").glob("*.sh"))
        self.assertTrue({"run_replay.sh", "gpu_state.sh", "run_d.sh"} <= {f.name for f in scripts})
        for f in scripts:
            self.assertNotRegex(f.read_text(), r"/(?:sudo|nvidia-settings|nvidia-smi)\b", f.name)


class TheReport(unittest.TestCase):

    def test_exact_intervals(self):
        cp = REP.clopper_pearson
        self.assertAlmostEqual(cp(0, 328)[1], 1 - 0.025 ** (1 / 328), places=9)
        self.assertEqual(cp(0, 328)[0], 0.0)
        lo, hi = cp(5, 20)                      # R: binom.test(5, 20)
        self.assertAlmostEqual(lo, 0.0865715, places=6)
        self.assertAlmostEqual(hi, 0.4910459, places=6)
        self.assertAlmostEqual(cp(10, 10)[0], 0.025 ** 0.1, places=9)
        lo, hi = cp(2, 10)                      # R: binom.test(2, 10)
        self.assertAlmostEqual(lo, 0.02521073, places=6)
        self.assertAlmostEqual(hi, 0.5560955, places=6)

    def write_run(self, d: Path, cond: dict, rows: list[dict], tel: list[str] | None = None):
        d.mkdir(parents=True)
        (d / "replay_env.json").write_text(json.dumps({"conditions": cond}))
        (d / "REPLAY_COMPLETE.json").write_text(json.dumps({"reason": "x"}))
        (d / "RUN_COMPLETE").write_text("x")
        (d / "requests.jsonl").write_text("".join(json.dumps({"conditions": cond, **r}) + "\n" for r in rows))
        if tel:
            (d / "telemetry.csv").write_text("\n".join(tel) + "\n")

    def row(self, seq, pid, outcome, n=None, t=1000.0, starts=None, **kw):
        return {"seq": seq, "kind": "prefill", "scored": True, "prompt_id": pid, "prompt_set": "synthetic",
                "outcome": outcome, "n_prompt_logged": n, "chunk_starts": starts or [],
                "prefill_logged_complete": outcome == "ok", "t_start_unix": t, "t_end_unix": t + 0.1, **kw}

    def test_counts_pool_by_condition_and_follow_the_ubatch(self):
        base = {"arm": "baseline", "ub": None}
        ub = {"arm": "baseline", "ub": 128}
        t = scratch()
        rows_a = [self.row(i, "syn_m170", "ok", 198, starts=[0, 24, 194]) for i in range(4)] + \
                 [self.row(4, "syn_m170", "crash", 198, starts=[0, 24])] + \
                 [self.row(5, "syn_m300", "crash", 328, starts=[0, 24])]
        rows_b = [self.row(i, "syn_m170", "ok", 198, starts=[0, 24, 194]) for i in range(4)] + \
                 [self.row(4, "syn_m170", "hang", 198, starts=[0, 24])]
        # 198 tokens at -ub 128: cut at 24, 66 and 194; one row logged otherwise
        rows_c = [self.row(i, "syn_m170", "ok", 198, starts=[0, 24, 66, 194]) for i in range(4)] + \
                 [self.row(4, "syn_m170", "crash", 198, starts=[0, 24, 66]),
                  self.row(5, "syn_m170", "ok", 198, starts=[0, 24, 194])]
        self.write_run(t / "a", base, rows_a)
        self.write_run(t / "b", base, rows_b)
        self.write_run(t / "c", ub, rows_c)
        text = REP.report([t / "a", t / "b", t / "c"])
        lo, hi = REP.clopper_pearson(2, 10)
        lo6, hi6 = REP.clopper_pearson(1, 6)
        main, seg = text.split("## By the largest batch")
        # the columns: ub=128, then ub=default; by the prompt, both at 170
        self.assertIn(f"| 170 | 1/6 = 0.167 [{lo6:.3f}, {hi6:.3f}] | 2/10 = 0.200 [{lo:.3f}, {hi:.3f}] |", main)
        self.assertIn("| 300 | - | 1/1 = 1.000 [0.025, 1.000] |", main)
        # by the batch the server cut: 128 at -ub 128, 170 at the default
        self.assertIn(f"| 130 | 1/6 = 0.167 [{lo6:.3f}, {hi6:.3f}] | - |", seg)
        self.assertIn(f"| 170 | - | 2/10 = 0.200 [{lo:.3f}, {hi:.3f}] |", seg)
        self.assertIn("| [66, 194) = 128 | crash |", text)
        self.assertIn("| [24, 194) = 170 | crash |", text)
        self.assertIn("| [24, 324) = 300 | crash |", text)
        self.assertIn("1 completed requests whose logged batch starts are not the cuts", text)
        self.assertIn("server log 17", text)

    def test_zeroed_offsets_are_a_condition_of_their_own(self):
        t = scratch()
        ok = [self.row(i, "syn_m170", "ok", 198, starts=[0, 24, 194]) for i in range(3)]
        crash = [self.row(3, "syn_m170", "crash", 198, starts=[0, 24])]
        # A: a run from before the option, its rows without the key; A2: the key, False; B: zeroed
        self.write_run(t / "a1", {"arm": "baseline", "ub": None}, ok + crash)
        self.write_run(t / "a2", {"arm": "baseline", "ub": None, "offsets_zeroed": False}, ok)
        self.write_run(t / "b1", {"arm": "baseline", "ub": None, "offsets_zeroed": True}, ok)
        env = json.loads((t / "b1" / "replay_env.json").read_text())
        env["args"] = {"offsets_zeroed": "2120,9751"}
        (t / "b1" / "replay_env.json").write_text(json.dumps(env))
        text = REP.report([t / "a1", t / "a2", t / "b1"])
        self.assertIn("| run | condition | offsets | scored | failures |", text)
        self.assertIn("| a1 | arm=baseline ub=default offsets=booted | +100/+800 (as booted) | 4 | 1 | 0 |", text)
        self.assertIn("| a2 | arm=baseline ub=default offsets=booted | +100/+800 (as booted) | 3 | 0 | 0 |", text)
        self.assertIn("| b1 | arm=baseline ub=default offsets=zero | 0/0 (max clocks 2120/9751) | 3 | 0 | 0 |", text)
        main = text.split("## By the prompt's main chunk")[1].split("##")[0]
        # booted pools a1 and a2 (1 of 7); zeroed stays apart (0 of 3)
        self.assertIn("| main chunk at -ub 512 | arm=baseline ub=default offsets=booted | "
                      "arm=baseline ub=default offsets=zero |", main)
        self.assertIn(f"| 170 | {REP.cell(1, 7)} | {REP.cell(0, 3)} |", main)
        self.assertEqual(REP.condition_key({"arm": "baseline"}), REP.condition_key(
            {"arm": "baseline", "offsets_zeroed": False}))
        self.assertNotEqual(REP.condition_key({"arm": "baseline"}), REP.condition_key(
            {"arm": "baseline", "offsets_zeroed": True}))

    def test_servers_that_died_between_requests_are_listed(self):
        t = scratch()
        self.write_run(t / "a", {"arm": "baseline"}, [self.row(1, "syn_m170", "ok", 198, starts=[0, 24, 194])])
        (t / "a" / "instances.jsonl").write_text(
            json.dumps({"instance": 1, "pid": 41, "end_reason": "exited with 1 between requests"}) + "\n"
            + json.dumps({"instance": 2, "pid": 42, "end_reason": "died at seq 9"}) + "\n")
        text = REP.report([t / "a"])
        part = text.split("## Servers that died between requests")[1].split("##")[0]
        self.assertIn("instance 1 (pid 41): exited with 1 between requests", part)
        self.assertNotIn("pid 42", part)

    def test_telemetry_around_a_failure(self):
        t = scratch()
        t0 = time.mktime(time.strptime("2026/12/07 10:00:00", "%Y/%m/%d %H:%M:%S"))
        head = ("timestamp, index, memory.used [MiB], utilization.gpu [%], clocks.current.graphics [MHz], "
                "clocks.current.sm [MHz], power.draw [W], temperature.gpu, pstate, clocks_event_reasons.active")
        tel = [head]
        for s in range(-5, 12):
            hung = 1 <= s <= 8
            tel.append(f"2026/12/07 10:00:{s + 10:02d}.000, 0, 20000 MiB, {100 if hung else 40} %, 2025 MHz, "
                       f"2025 MHz, {165 if hung else 350}.00 W, 70, P2, 0x0")
        rows = [self.row(1, "syn_m200", "crash", 228, t=t0 + 10.2, t_death_unix=t0 + 19.5, starts=[0, 24]),
                self.row(2, "syn_m200", "ok", 228, t=t0 + 7.5, starts=[0, 24, 224])]
        self.write_run(t / "a", {"arm": "baseline"}, rows, tel)
        # a second condition, its one request at the same clock, kept in its own column
        self.write_run(t / "b", {"arm": "baseline", "ub": 128},
                       [self.row(3, "syn_m200", "ok", 228, t=t0 + 6.5, starts=[0, 24, 96, 224])], tel)
        text = REP.report([t / "a", t / "b"])
        self.assertIn("| 2 | 1 | 165 | 2025 | 1.00 |", text)
        self.assertIn("a seq 1: 8/8", text)
        self.assertIn("| clock before | arm=baseline ub=128 offsets=booted | arm=baseline ub=default offsets=booted |",
                      text)
        self.assertIn("| 2025 | 0/1 = 0.000 [0.000, 0.975] | 1/2 = 0.500 [0.013, 0.987] |", text)
        self.assertIn("| yes | 2025 |", text)


if __name__ == "__main__":
    unittest.main()
