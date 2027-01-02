#!/usr/bin/env python3
"""Phase T's driver on the second host (PREREGISTRATION.md, "## Phase T:"). It runs as an unprivileged account
inside the transient unit qwen4t.service; the unit's root commands remove the clock locks and stop the package
timers before it starts and restore both after it stops (bench/T_HARNESS.md).

    python3 bench/t_run.py --pilot                 the load pilot, results/pilot/tload_<stamp>
    python3 bench/t_run.py --pilot-dir DIR         the run, results/t1_<stamp>, after DIR's pilot control passes

The runner's environment is Phase S's, printed by `D_ENV_ONLY=1 bash bench/run_d.sh`, with this host's CPUs,
build record, kernel log reader and crash gate. Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import g_report as G  # noqa: E402
import h_builds as HB  # noqa: E402
import n_builds as NB  # noqa: E402
import s_predictions as S  # noqa: E402
import t_gate  # noqa: E402
import t_predictions as T  # noqa: E402
import t_watch  # noqa: E402

UNIT = "qwen4t.service"
CUDA_LIB = f"{T.ROOT_DIR}/cuda-13.3.1/lib"
MEM_AVAILABLE_GIB = 24
IDLE_LOAD = 1.0
PILOT_PREFIX, RUN_PREFIX = "tload_", "t1_"
TIMERS = ("apt-daily.timer", "apt-daily-upgrade.timer")
UPGRADES = ("apt-daily.service", "apt-daily-upgrade.service")   # one already running would change packages mid-run


class Stop(Exception):
    """The run stops, for the reason given."""


def on_signal(num, _frame) -> None:
    raise Stop(f"stopped by signal {signal.Signals(num).name}")


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def out_of(argv: list[str], **kw) -> str:
    p = subprocess.run(argv, capture_output=True, text=True, timeout=kw.pop("timeout", 120), **kw)
    if p.returncode != 0:
        raise Stop(f"{' '.join(argv[:3])} exited {p.returncode}: {p.stderr.strip()[-200:]}")
    return p.stdout


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def own_cgroup(text: str | None = None) -> Path:
    """This process's cgroup (v2) as a directory, refused unless it is the driver's unit."""
    text = Path("/proc/self/cgroup").read_text() if text is None else text
    m = re.search(r"^0::(/\S+)$", text, re.M)
    if not m or Path(m.group(1)).name != UNIT:
        raise Stop(f"not inside {UNIT}: {text.strip()!r}")
    return Path("/sys/fs/cgroup") / m.group(1).lstrip("/")


def runner_env(pilot: bool, base: dict[str, str], server: str) -> dict[str, str]:
    """Phase S's runner environment from bench/run_d.sh, this host's values in place of the study host's: its CPUs,
    its build's llama-server, its build record, kernel log reader and CUDA libraries."""
    env = dict(base, D_ENV_ONLY="1", **({"D_PILOT": "load-s1"} if pilot else {"D_RUN": "s1"}))
    p = subprocess.run(["bash", "bench/run_d.sh"], cwd=ROOT, env=env, capture_output=True, timeout=600)
    if p.returncode != 0:
        raise Stop(f"D_ENV_ONLY exited {p.returncode}: {p.stderr.decode(errors='replace')[-300:]}")
    out = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    for k in ("BENCH_S_RUN", "BENCH_PROMPT_FILE_SHA", "LLAMA_SERVER_BIN", "BENCH_ALT_MODEL"):
        if not out.get(k):
            raise Stop(f"D_ENV_ONLY printed no {k}")
    out.pop("USER", None)
    out.update({"BENCH_PIN_CPUS": T.SERVER_CPUS, "BENCH_T_RUN": "on", "BENCH_KERNEL_LOG_CMD": T.KERNEL_LOG_CMD,
                "BENCH_BUILD_RECORD_SHA": T.BUILD_RECORD_SHA, "LD_LIBRARY_PATH": CUDA_LIB,
                "LLAMA_SERVER_BIN": server, "BENCH_ALT_SERVER_BIN": server})
    return out


# ------------------------------------------------------------------ preflight ----
def git_state() -> tuple[str, int]:
    head = out_of(["git", "rev-parse", "HEAD"], cwd=ROOT).strip()
    modified = len(out_of(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT).splitlines())
    return head, modified


def registration_problems(text: str) -> list[str]:
    """The committed section must be what t_predictions.py prints, so that the code and the registration give the
    same values."""
    return [] if T.section().rstrip("\n") in text else ["PREREGISTRATION.md does not hold Phase T's section as "
                                                         "analysis/t_predictions.py --section prints it"]


def card_state(card, driver: str = "") -> tuple[dict, list[str]]:
    """The card as read, and why it is not the registered one; `driver`: another phase's, in place of Phase T's."""
    driver = driver or T.DRIVER
    s = t_gate.state(card)
    bad = t_gate.problems(s)
    k = card.k
    ident = k.identity()
    s.update(card=ident["card"], driver=ident["driver"], vbios=ident["vbios"],
             default_limit_w=k.limits_mw()[0] / 1000, memory_used_mib=card.used_mib(),
             pcie_gen=k.uint("nvmlDeviceGetCurrPcieLinkGeneration"),
             pcie_width=k.uint("nvmlDeviceGetCurrPcieLinkWidth"))
    if ident["card"] != "NVIDIA GeForce RTX 3090":
        bad.append(f"card {ident['card']}")
    if ident["driver"] != driver:
        bad.append(f"driver {ident['driver']}, not the registered {driver}")
    if s["default_limit_w"] != T.POWER_LIMIT_W:
        bad.append(f"default limit {s['default_limit_w']} W")
    if card.processes():
        bad.append("a compute process is on the card")
    if s["memory_used_mib"] > T.OTHER_GPU_MIB:
        bad.append(f"{s['memory_used_mib']} MiB of the card's memory in use")
    return s, bad


def meminfo(key: str) -> int:
    m = re.search(rf"^{key}:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
    return int(m.group(1)) if m else 0


def kernel_release() -> str:
    return os.uname().release


def loadavg() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def host_facts() -> list[str]:
    cpu = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.M)
    micro = re.search(r"^microcode\s*:\s*(\S+)$", Path("/proc/cpuinfo").read_text(), re.M)
    read = lambda p: Path(p).read_text().strip() if Path(p).exists() else "unreadable"  # noqa: E731
    return [f"kernel: {kernel_release()}", f"cpu: {cpu.group(1) if cpu else 'unread'}",
            f"microcode: {micro.group(1) if micro else 'unread'}",
            f"governor: {read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')}",
            f"no_turbo: {read('/sys/devices/system/cpu/intel_pstate/no_turbo')}",
            f"memory total kB: {meminfo('MemTotal')}  available kB: {meminfo('MemAvailable')}  "
            f"swap total kB: {meminfo('SwapTotal')}",
            f"loadavg: {loadavg()}"]


def kernel_log_readable() -> None:
    first = out_of(["journalctl", "-k", "--no-pager", "-o", "short-iso", "-n", "1"])
    if not re.search(r"^\d{4}-\d\d-\d\dT", first, re.M):
        raise Stop("the kernel log is not readable by this account")
    out_of(shlex.split(T.KERNEL_LOG_CMD.replace("{since}", str(int(time.time())))), cwd=ROOT)


def host_checks(record, kernel: str = "") -> list[str]:
    """The host before anything heavy reads it: its facts, memory, load, package timers and the stop file; `kernel`:
    another phase's, in place of Phase T's."""
    kernel = kernel or T.KERNEL
    bad = []
    for x in host_facts():
        record(x)
    if kernel_release() != kernel:
        bad.append(f"kernel {kernel_release()}, not the registered {kernel}")
    if meminfo("MemAvailable") < MEM_AVAILABLE_GIB << 20:
        bad.append(f"less than {MEM_AVAILABLE_GIB} GiB of memory available")
    load = loadavg()
    if load >= IDLE_LOAD:
        bad.append(f"the load average is {load}")
    for t in TIMERS:
        state = subprocess.run(["systemctl", "is-active", t], capture_output=True, text=True, timeout=20).stdout.strip()
        record(f"{t}: {state}")
        if state != "inactive":
            bad.append(f"{t} is {state}, not stopped for the run")
    # the unit restarts the boot service to set the clocks back, which `try-restart` does only to a running one
    state = subprocess.run(["systemctl", "is-active", t_watch.BOOT_SERVICE], capture_output=True, text=True,
                           timeout=20).stdout.strip()
    record(f"{t_watch.BOOT_SERVICE}: {state}")
    if state != "active":
        bad.append(f"{t_watch.BOOT_SERVICE} is {state}, so the unit would not set the clocks back")
    for s in UPGRADES:
        state = subprocess.run(["systemctl", "is-active", s], capture_output=True, text=True, timeout=20).stdout.strip()
        record(f"{s}: {state}")
        if state not in ("inactive", "failed"):                   # failed: not running now
            bad.append(f"{s} is {state}: a package upgrade is running")
    if Path(T.STOP_FILE).exists():
        bad.append(f"a file at {T.STOP_FILE}")
    return bad


def clone_problems(build: dict, record) -> list[str]:
    """The build's source tree: at the record's commit and tree, with nothing in it modified or added."""
    clone = build["clone"]
    head = out_of(["git", "-C", clone, "rev-parse", "HEAD"]).strip()
    tree = out_of(["git", "-C", clone, "rev-parse", "HEAD^{tree}"]).strip()
    dirty = out_of(["git", "-C", clone, "status", "--porcelain"]).strip()
    record(f"build's clone: {clone}  HEAD {head}  tree {tree}  status: {'modified' if dirty else 'clean'}")
    if (head, tree) != (build["commit"], build["tree"]) or dirty:
        return ["the build's clone is not at the record's commit and tree with nothing modified"]
    return []


def preflight(env: dict[str, str], build: dict, record) -> dict:
    """Every check before anything is sent; `record` takes env.txt's lines. Returns the facts the run uses."""
    bad = host_checks(record)
    card = t_watch.Card()
    state, card_bad = card_state(card)
    bad += card_bad
    record("card: " + json.dumps(state, sort_keys=True))
    kernel_log_readable()
    record("kernel log: read by journalctl -k before the run")
    head, modified = git_state()
    record(f"git: {head} {modified} modified tracked files")
    if modified:
        bad.append(f"{modified} modified tracked files")
    bad += registration_problems((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"))
    files = HB.file_problems(NB.BUILD, build)
    bad += files
    record(f"build's record: {T.BUILD_RECORD} sha256 {T.BUILD_RECORD_SHA}; {len(build['files'])} files, "
           f"{len(files)} differences")
    bad += clone_problems(build, record)
    server = env["LLAMA_SERVER_BIN"]
    server_env = dict(os.environ, LD_LIBRARY_PATH=CUDA_LIB)
    version = subprocess.run([server, "--version"], capture_output=True, text=True, timeout=60, env=server_env)
    line = next((x for x in (version.stdout + version.stderr).splitlines() if x.startswith("version:")), "")
    record(f"llama-server: {line}")
    if f"commit {build['version_commit']}" not in line:
        bad.append(f"llama-server --version names {line!r}")
    devices = subprocess.run([server, "--list-devices"], capture_output=True, text=True, timeout=120,
                             env=server_env).stdout
    if f"({T.CUDA_TOTAL_MIB} MiB" not in devices:
        bad.append(f"llama-server --list-devices does not give {T.CUDA_TOTAL_MIB} MiB")
    import s_plan
    for _, path, want, size in s_plan.files():
        p = ROOT / path
        got = sha256(p) if p.is_file() and p.stat().st_size == size else "missing or another size"
        record(f"model file {path}: sha256 {got}")
        if got != want:
            bad.append(f"{path} is not the registered file")
    if sha256(ROOT / S.PROMPTS) != S.PROMPTS_SHA:
        bad.append(f"{S.PROMPTS} is not the registered file")
    service = t_watch.service_started()
    if service.startswith("unreadable"):
        bad.append(f"the boot service's start is {service}")
    if bad:
        raise Stop("preflight: " + "; ".join(bad))
    return {"head": head, "service": service}


def pilot_history() -> list[str]:
    """Why the load pilots already here leave room for no further pilot and no run (Phase S's rules)."""
    import t_control
    root = ROOT / "results" / "pilot"
    return t_control.history(root) if root.is_dir() else []


def pilot_passed(pilot_dir: Path, head: str, record) -> float:
    """The CPU baseline of the run from its load pilot, after the pilot's control passes, its commit is this one or
    an ancestor that differs from it in PREREGISTRATION.md alone, and the pilots here leave room for a run."""
    import t_control
    verdict = t_control.control(pilot_dir)
    if verdict["verdict"] != "pass":
        raise Stop("the load pilot's control does not pass: " + "; ".join(verdict["reasons"][:5]))
    commit = verdict["commit"]
    why = G.pilot_commit_problems(commit, head, ROOT) + pilot_history()
    if why:
        raise Stop("the load pilot does not let this run go: " + "; ".join(why))
    median = t_watch.cpu_median(pilot_dir / "watch.jsonl")
    record(f"positive control: pass {pilot_dir.name} pilot commit {commit} run commit {head}")
    record(f"other processes' cores, median of the pilot's windows: {median:.3f}")
    return median


# ------------------------------------------------------------------ the run ----
class Driver:
    def __init__(self, out: Path, env: dict[str, str], cg: Path):
        self.out, self.env, self.cg = out, env, cg
        self.watcher = None
        self.pids = out / ".pids"

    def watcher_argv(self, median: float | None) -> list[str]:
        return ["taskset", "-c", T.SAMPLER_CPU, sys.executable, "bench/t_watch.py", str(self.out),
                "--cgroup", str(self.cg)] + (["--cpu-median", repr(median)] if median is not None else [])

    def start_watcher(self, median: float | None) -> None:
        argv = self.watcher_argv(median)
        with open(self.out / "watch.console", "w") as log:
            self.watcher = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        for _ in range(100):
            if (self.out / "watch.jsonl").is_file() and (self.out / "watch.jsonl").stat().st_size:
                return
            if self.watcher.poll() is not None:
                break
            time.sleep(0.1)
        raise Stop("the watcher wrote nothing")

    def interference(self) -> str | None:
        f = self.out / "INTERFERENCE.json"
        return f.read_text(encoding="utf-8").strip() if f.exists() else None

    def silent(self) -> bool:
        """Whether the watcher has written no sample for longer than its rule allows."""
        f = self.out / "watch.jsonl"
        return f.exists() and time.time() - f.stat().st_mtime > T.GAP_S

    def run_square(self, name: str, **extra: str) -> None:
        """One runner invocation into OUT/name, stopped at once by an interference or a dead or silent watcher."""
        print(f"[{now()}] {name}: {' '.join(f'{k}={v}' for k, v in sorted(extra.items()))}", flush=True)
        env = dict(self.env, BENCH_PIDS=str(self.pids), BENCH_OWNED=str(self.pids / "servers"),
                   BENCH_OUT=str(self.out / name), BENCH_CRASH_GATE=T.CRASH_GATE, BENCH_DRIVER_PID=str(os.getpid()),
                   **extra)
        with open(self.out / f"{name}.console", "w") as log:
            runner = subprocess.Popen(["taskset", "-c", T.CLIENT_CPUS, sys.executable, "bench/retest_runner.py"],
                                      cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while runner.poll() is None:
            if self.interference():
                raise Stop(f"interference: {self.interference()}")
            if self.watcher.poll() is not None:
                raise Stop("the watcher is gone")
            if self.silent():
                raise Stop(f"the watcher wrote nothing for more than {T.GAP_S} s")
            time.sleep(1)
        rc, d = runner.returncode, self.out / name
        print(f"[{now()}] {name} exited {rc}", flush=True)
        for marker, what in (("CRASH_GATE_FAILED", "the crash gate failed"), ("HANG.json", "a hang"),
                             ("LOAD_STOPPED.json", "a load failure"), ("NO_WARMUP.json", "no warm-up")):
            if (d / marker).exists():
                raise Stop(f"{name}: {what} ({marker})")
        if rc in (3, 4, 5):
            raise Stop(f"{name}: the runner exited {rc}")
        if not ((d / "RUN_COMPLETE.json").exists() or (d / "RUN_FAILED.json").exists()):
            raise Stop(f"{name}: the runner wrote neither marker (exit {rc})")

    def retry_round(self, n: int, prefix: str) -> None:
        p = subprocess.run([sys.executable, "analysis/t_report.py", "--retries", str(n), str(self.out)], cwd=ROOT,
                           capture_output=True, text=True, timeout=900)
        (self.out / f"retries_{n}.txt").write_text(p.stdout, encoding="utf-8")
        (self.out / f"retries_{n}.err").write_text(p.stderr, encoding="utf-8")
        if p.returncode != 0:
            raise Stop(f"no retries chosen ({n}): {p.stderr.strip()[-300:]} {p.stdout.strip()[-300:]}")
        for line in p.stdout.splitlines():
            arm, _, sub = line.partition(" ")
            if arm not in T.ARMS or sub not in ("0", "1", "2", "3"):
                raise Stop(f"retries_{n}.txt holds a line that is not ARM SUBBLOCK of this run: {line!r}")
            self.run_square(f"{prefix}_{arm}_rep{sub}", BENCH_ARMS=arm, BENCH_ORDER="cyclic", BENCH_BLOCK=sub,
                            BENCH_REPEATS="1")

    def others(self) -> list[int]:
        return [p for p in t_watch.cgroup_pids(self.cg) if p != os.getpid()]

    def end_runners(self) -> None:
        """Every process of the unit but this one: the runner and its servers."""
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            for p in self.others():
                try:
                    os.kill(p, sig)
                except ProcessLookupError:
                    pass
            for _ in range(wait * 10):
                if not self.others():
                    return
                time.sleep(0.1)

    def stop_watcher(self) -> None:
        if self.watcher and self.watcher.poll() is None:
            self.watcher.terminate()
            try:
                self.watcher.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.watcher.kill()
                self.watcher.wait()


def arms_env(pilot: bool) -> dict[str, str]:
    if pilot:
        return {"BENCH_ARMS": ",".join(T.ARMS), "BENCH_REPEATS": "1", "BENCH_ORDER": "cyclic", "BENCH_LOAD_PILOT": "on"}
    return {"BENCH_ARMS": ",".join(T.ARMS), "BENCH_REPEATS": str(T.SUPER_BLOCKS), "BENCH_ORDER": "williams",
            "BENCH_SCHEDULE_SEED": str(T.SEED)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--pilot-dir", type=Path)
    a = ap.parse_args(argv)
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    for sig in signals:
        signal.signal(sig, on_signal)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "results" / ("pilot/" + PILOT_PREFIX + stamp if a.pilot else RUN_PREFIX + stamp)
    if a.pilot and (why := pilot_history()):
        print("REFUSED: " + "; ".join(why), file=sys.stderr)
        return 2
    lines: list[str] = []
    made = False

    def record(x: str) -> None:
        lines.append(x)
        if made:
            with open(out / "env.txt", "a", encoding="utf-8") as f:
                f.write(x + "\n")

    def stopped(why: str) -> int:
        print(f"STOPPED: {why}", file=sys.stderr, flush=True)
        if made:
            (out / "STOPPED.txt").write_text(f"{now()} {why}\n", encoding="utf-8")
        else:
            # as Phase S's driver: nothing was sent to a server, so this is no pilot and no run
            print("no directory written; the checks read:", *lines, sep="\n", file=sys.stderr, flush=True)
        return 3

    record(f"date: {now()}")
    record("host: <host>, Phase T's second host")
    d = None
    start = time.time()
    try:
        cg = own_cgroup()
        build = NB.read_record(T.BUILD_RECORD_SHA, ROOT, rel=T.BUILD_RECORD)
        base = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL", "TZ")}
        env = runner_env(a.pilot, base, build["server"])
        facts = preflight(env, build, record)
        median = None if a.pilot else pilot_passed(a.pilot_dir.resolve(), facts["head"], record)
        record(f"pilot: {'load-t1' if a.pilot else '0'}  run: t1  seed: {T.SEED}")
        record(f"arms: {','.join(T.ARMS)}")
        record(f"server cpus: {T.SERVER_CPUS}  client cpus: {T.CLIENT_CPUS}  sampler cpu: {T.SAMPLER_CPU}")
        for k in sorted(env):
            if k.startswith("BENCH_") or k in ("LLAMA_SERVER_BIN", "MODEL_TARGET", "LD_LIBRARY_PATH"):
                record(f"{k}={env[k]}")
        # every check passed: the directory now, and nothing in it before
        out.mkdir(parents=True)
        (out / "env.txt").write_text("".join(x + "\n" for x in lines), encoding="utf-8")
        made = True
        d = Driver(out, env, cg)
        d.pids.mkdir()
        d.start_watcher(median)
        if a.pilot:
            d.run_square("t1", **arms_env(True))
        else:
            d.run_square("sq1", **arms_env(False))
            d.retry_round(1, "retry")
            d.retry_round(2, "retry2")
        time.sleep(2 * t_watch.EVERY_S)
        if d.interference():
            raise Stop(f"interference: {d.interference()}")
        # the watcher reads these every 30 s; once more, for the time since its last reading
        if t_watch.service_started() != facts["service"] or t_watch.packages_changed(start) is not False:
            raise Stop("the boot service was started again, or a package changed or dpkg.log could not be read")
        record("at the end: the boot service not started again, no NVIDIA or CUDA package changed")
        state, bad = card_state(t_watch.Card())
        (out / "gpu_state_after.txt").write_text(json.dumps(state, sort_keys=True) + "\n", encoding="utf-8")
        if bad:
            raise Stop("the card at the end: " + "; ".join(bad))
        (out / "RUN_COMPLETE").write_text(now() + "\n", encoding="utf-8")
        print(f"done: {out}", flush=True)
        return 0
    except Stop as e:
        return stopped(str(e))
    except Exception:  # noqa: BLE001 - a crash of the driver stops the run, and its directory says so
        return stopped(f"the driver crashed:\n{traceback.format_exc()}")
    finally:
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        if d is not None:
            # the watcher first: ending the runners would end its systemctl too, read as an interference
            d.stop_watcher()
            d.end_runners()
        if made:
            try:
                p = subprocess.run(shlex.split(T.KERNEL_LOG_CMD.replace("{since}", str(int(start)))), cwd=ROOT,
                                   capture_output=True, text=True, timeout=60)
                text = p.stdout if p.returncode == 0 else "KERNEL LOG UNAVAILABLE\n"
            except (OSError, subprocess.TimeoutExpired):
                text = "KERNEL LOG UNAVAILABLE\n"
            (out / "kernel.log").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
