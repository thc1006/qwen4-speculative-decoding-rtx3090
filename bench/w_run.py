#!/usr/bin/env python3
"""Phase W's driver: one block, or the load pilot, on the second host (PREREGISTRATION.md, "## Phase W:"). It runs as
an unprivileged account inside the unit qwen4w-bNN.service or qwen4w-pilot.service (bench/w_units.py), whose root
commands lock the block's clocks and stop the package timers before it starts and unlock them, restart the boot
service and the timers after it stops (bench/W_HARNESS.md).

    python3 bench/w_run.py --pilot                                  results/pilot/wload_<stamp>
    python3 bench/w_run.py --session STAMP --block G --pilot-dir DIR     results/w1_<STAMP>/bGG

The runner's environment is Phase T's, which is Phase S's printed by bench/run_d.sh with that host's values, with
this phase's switch, build record and prompts. Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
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
import t_predictions as T  # noqa: E402
import t_run  # noqa: E402
import t_watch  # noqa: E402
import w_control  # noqa: E402
import w_predictions as W  # noqa: E402
import w_report  # noqa: E402
import w_watch  # noqa: E402

Stop, now = t_run.Stop, t_run.now
CUDA_LIB = f"{W.ROOT_DIR}/cuda-13.3.1/lib"
PILOT_PREFIX, RUN_PREFIX = "wload_", "w1_"
STAMP = re.compile(r"\d{8}_\d{6}")
LOAD_WAIT_S = 300                   # a chained block starts as the one before ends, its load average still high
RESTORE_TIMER = "qwen4w-restore.timer"
RESTORE_AFTER, RESTORE_AFTER_S = "8h", 8 * 3600     # its --on-active, as bench/W_HARNESS.md sets it
BLOCK_S = 3600                      # more than a block takes; the timer must not fire before the blocks left end


def unit_of(block: int | None) -> str:
    return "qwen4w-pilot.service" if block is None else f"qwen4w-b{block:02d}.service"


def own_cgroup(unit: str, text: str | None = None) -> Path:
    """This process's cgroup (v2) as a directory, refused unless it is the unit of what it was told to run."""
    text = Path("/proc/self/cgroup").read_text() if text is None else text
    m = re.search(r"^0::(/\S+)$", text, re.M)
    if not m or Path(m.group(1)).name != unit:
        raise Stop(f"not inside {unit}: {text.strip()!r}")
    return Path("/sys/fs/cgroup") / m.group(1).lstrip("/")


def runner_env(pilot: bool, base: dict[str, str], server: str) -> dict[str, str]:
    """Phase T's runner environment with Phase W's switch in place of S's and T's, its build record, its CUDA
    libraries and, in the run, its prompt file."""
    env = t_run.runner_env(pilot, base, server)
    for k in ("BENCH_S_RUN", "BENCH_T_RUN"):
        env.pop(k, None)
    env.update({"BENCH_W_RUN": "on", "BENCH_BUILD_RECORD_SHA": W.BUILD_RECORD_SHA, "LD_LIBRARY_PATH": CUDA_LIB,
                "BENCH_PIN_CPUS": W.SERVER_CPUS, "BENCH_KERNEL_LOG_CMD": W.KERNEL_LOG_CMD})
    if not pilot:
        env["BENCH_PROMPT_FILE_SHA"] = W.PROMPTS_SHA
    return env


def registration_problems(text: str) -> list[str]:
    return [] if W.section().rstrip("\n") in text else ["PREREGISTRATION.md does not hold Phase W's section as "
                                                        "analysis/w_predictions.py --section prints it"]


def earlier_blocks(session: Path, g: int) -> list[str]:
    """Why this block may not start: an earlier block of its round in this session is not complete."""
    first = g - g % len(W.CLOCKS)
    return [f"block b{i:02d} of this session is not complete" for i in range(first, g)
            if not (session / f"b{i:02d}" / "BLOCK_COMPLETE").is_file()]


def other_rounds(session: Path, g: int) -> list[str]:
    """Why this block may not go into this session's directory: it holds another round's block."""
    n = len(W.CLOCKS)
    return [f"{d.name} of this session is another round's block" for d in sorted(session.glob("b[0-9][0-9]"))
            if int(d.name[1:]) // n != g // n]


def settle(record, limit_s: float = LOAD_WAIT_S, every_s: float = 10) -> None:
    """Wait, at most limit_s, for the load average to fall below the preflight's limit before it reads it."""
    start = time.monotonic()
    while t_run.loadavg() >= t_run.IDLE_LOAD and time.monotonic() - start < limit_s:
        time.sleep(every_s)
    record(f"waited {time.monotonic() - start:.0f} s for the load average")


def unit_problems(block: int | None) -> list[str]:
    """The timer that restores the card whatever the units do must be set and outlast the blocks left, no other unit
    of this phase may be running, and the unit that starts when this block succeeds must be loaded."""
    def said(*args: str) -> str:
        return subprocess.run(["systemctl", *args], capture_output=True, text=True, timeout=20).stdout

    unit, n = unit_of(block), len(W.CLOCKS)
    need = BLOCK_S * (1 if block is None else n - block % n)
    out = []
    state = said("is-active", RESTORE_TIMER).strip()
    if state != "active":
        out.append(f"{RESTORE_TIMER} is {state or 'not there'}: the timer that restores the card is not set")
    else:
        shown = dict(x.split("=", 1) for x in said("show", RESTORE_TIMER, "-p", "TimersMonotonic", "-p",
                                                    "ActiveEnterTimestampMonotonic").splitlines() if "=" in x)
        timers, since = shown.get("TimersMonotonic", ""), shown.get("ActiveEnterTimestampMonotonic", "")
        if f"OnActiveUSec={RESTORE_AFTER} " not in timers or not since.isdigit():
            out.append(f"{RESTORE_TIMER} is not set for {RESTORE_AFTER}: {timers or 'no timer read'}")
        else:
            left = int(since) / 1e6 + RESTORE_AFTER_S - time.monotonic()
            if left < need:
                out.append(f"{RESTORE_TIMER} fires in {left / 3600:.1f} h, before the {need / 3600:.0f} h the "
                           f"blocks left may take")
    listed = said("list-units", "--no-legend", "--plain", "--state=active,activating", "qwen4w-*.service")
    others = sorted(x.split()[0] for x in listed.splitlines() if x.split() and x.split()[0] != unit)
    if others:
        out.append(f"another unit of this phase is running: {', '.join(others)}")
    if block is not None and (block + 1) % n:
        nxt = unit_of(block + 1)
        load = said("show", nxt, "-p", "LoadState", "--value").strip()
        if load != "loaded":
            out.append(f"{nxt}, which starts when this block succeeds, is {load or 'not there'}")
    return out


def preflight(env: dict[str, str], build: dict, record, block: int | None) -> dict:
    """Phase T's preflight with this phase's registration, stop file, build record and prompts, the restore timer and
    a wait for the load the block before left."""
    settle(record)
    bad = t_run.host_checks(record, kernel=W.KERNEL)
    bad += unit_problems(block)
    if Path(W.STOP_FILE).exists():
        bad.append(f"a file at {W.STOP_FILE}")
    card = t_watch.Card()
    state, card_bad = t_run.card_state(card, driver=W.DRIVER)
    bad += card_bad
    record("card: " + json.dumps(state, sort_keys=True))
    t_run.kernel_log_readable()
    record("kernel log: read by journalctl -k before the run")
    head, modified = t_run.git_state()
    record(f"git: {head} {modified} modified tracked files")
    if modified:
        bad.append(f"{modified} modified tracked files")
    bad += registration_problems((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"))
    files = HB.file_problems(NB.BUILD, build)
    bad += files
    record(f"build's record: {W.BUILD_RECORD} sha256 {W.BUILD_RECORD_SHA}; {len(build['files'])} files, "
           f"{len(files)} differences")
    bad += t_run.clone_problems(build, record)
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
        got = t_run.sha256(p) if p.is_file() and p.stat().st_size == size else "missing or another size"
        record(f"model file {path}: sha256 {got}")
        if got != want:
            bad.append(f"{path} is not the registered file")
    if t_run.sha256(ROOT / W.PROMPTS) != W.PROMPTS_SHA:
        bad.append(f"{W.PROMPTS} is not the registered file")
    service = t_watch.service_started()
    if service.startswith("unreadable"):
        bad.append(f"the boot service's start is {service}")
    if bad:
        raise Stop("preflight: " + "; ".join(bad))
    return {"head": head, "service": service}


def pilot_passed(pilot_dir: Path, head: str, record) -> float:
    """The CPU baseline from the load pilot, after its control passes, its commit is this one or an ancestor that
    differs from it in PREREGISTRATION.md alone, and the pilots here leave room for a run."""
    verdict = w_control.control(pilot_dir)
    if verdict["verdict"] != "pass":
        raise Stop("the load pilot's control does not pass: " + "; ".join(verdict["reasons"][:5]))
    commit = verdict["commit"]
    why = G.pilot_commit_problems(commit, head, ROOT) + pilot_history()
    if why:
        raise Stop("the load pilot does not let this run go: " + "; ".join(why))
    # to the three decimals env.txt records, so the watcher, the block's check and the report judge by one number
    median = round(w_watch.cpu_median(pilot_dir / "watch.jsonl", W.REF), 3)
    record(f"positive control: pass {pilot_dir.name} pilot commit {commit} run commit {head}")
    record(f"other processes' cores, median of the pilot's windows: {median:.3f}")
    return median


def pilot_history() -> list[str]:
    root = ROOT / "results" / "pilot"
    return w_control.history(root) if root.is_dir() else []


class Driver(t_run.Driver):
    def __init__(self, out: Path, env: dict[str, str], cg: Path, clock: tuple[int, int]):
        super().__init__(out, env, cg)
        self.clock = clock

    def watcher_argv(self, median: float | None) -> list[str]:
        return (["taskset", "-c", W.SAMPLER_CPU, sys.executable, "bench/w_watch.py", str(self.out),
                 "--cgroup", str(self.cg), "--core", str(self.clock[0]), "--mem", str(self.clock[1])]
                + (["--cpu-median", repr(median)] if median is not None else []))

    def retry(self, n: int, block: int) -> None:
        p = subprocess.run([sys.executable, "analysis/w_report.py", "--retries", str(self.out)], cwd=ROOT,
                           capture_output=True, text=True, timeout=900)
        (self.out / f"retries_{n}.txt").write_text(p.stdout, encoding="utf-8")
        (self.out / f"retries_{n}.err").write_text(p.stderr, encoding="utf-8")
        if p.returncode != 0:
            raise Stop(f"no retries chosen ({n}): {p.stderr.strip()[-300:]} {p.stdout.strip()[-300:]}")
        for arm in p.stdout.split():
            if arm not in W.ARMS:
                raise Stop(f"retries_{n}.txt names an arm that is not this phase's: {arm!r}")
            self.run_square(f"retry{n}_{arm}", BENCH_ARMS=arm, BENCH_ORDER="cyclic", BENCH_BLOCK=str(block),
                            BENCH_REPEATS="1")


def arms_env(block: int | None) -> dict[str, str]:
    """The block's one invocation; the load pilot's is the first block's arms in its order."""
    x = W.schedule()[0 if block is None else block]
    env = {"BENCH_ARMS": ",".join(x["arms"]), "BENCH_REPEATS": "1", "BENCH_ORDER": "cyclic"}
    if block is None:
        env["BENCH_LOAD_PILOT"] = "on"
    else:
        env["BENCH_BLOCK"] = str(block)
    return env


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--block", type=int, choices=range(len(W.schedule())), metavar="G")
    ap.add_argument("--session")
    ap.add_argument("--pilot-dir", type=Path)
    a = ap.parse_args(argv)
    if not a.pilot and not (a.session and STAMP.fullmatch(a.session) and a.pilot_dir):
        ap.error("--block needs --session YYYYmmdd_HHMMSS and --pilot-dir")
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    if not a.pilot and a.pilot_dir.resolve().parent != ROOT / "results" / "pilot":
        ap.error("--pilot-dir is a load pilot under this tree's results/pilot")
    for sig in signals:
        signal.signal(sig, t_run.on_signal)
    clock = W.REF if a.pilot else W.schedule()[a.block]["clock"]
    if a.pilot:
        out = ROOT / "results" / "pilot" / (PILOT_PREFIX + dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
        why = pilot_history()
    else:
        session = ROOT / "results" / (RUN_PREFIX + a.session)
        out = session / f"b{a.block:02d}"
        why = (([f"{out} exists"] if out.exists() else []) + other_rounds(session, a.block)
               + earlier_blocks(session, a.block))
    if why:
        print("REFUSED: " + "; ".join(why), file=sys.stderr)
        return 2
    lines: list[str] = []
    made = False

    def record(x: str) -> None:
        lines.append(x)
        if made:
            with open(out / "env.txt", "a", encoding="utf-8") as f:
                f.write(x + "\n")

    def stopped(reason: str) -> int:
        print(f"STOPPED: {reason}", file=sys.stderr, flush=True)
        if made:
            (out / "STOPPED.txt").write_text(f"{now()} {reason}\n", encoding="utf-8")
        else:
            print("no directory written; the checks read:", *lines, sep="\n", file=sys.stderr, flush=True)
        return 3

    record(f"date: {now()}")
    record("host: <host>, Phase T's second host")
    d = None
    start = time.time()
    logged = False

    def kernel_log() -> None:
        try:
            p = subprocess.run(shlex.split(W.KERNEL_LOG_CMD.replace("{since}", str(int(start)))), cwd=ROOT,
                               capture_output=True, text=True, timeout=60)
            text = p.stdout if p.returncode == 0 else "KERNEL LOG UNAVAILABLE\n"
        except (OSError, subprocess.TimeoutExpired):
            text = "KERNEL LOG UNAVAILABLE\n"
        (out / "kernel.log").write_text(text, encoding="utf-8")
    try:
        cg = own_cgroup(unit_of(a.block))
        build = NB.read_record(W.BUILD_RECORD_SHA, ROOT, rel=W.BUILD_RECORD)
        base = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL", "TZ")}
        env = runner_env(a.pilot, base, build["server"])
        facts = preflight(env, build, record, a.block)
        median = None if a.pilot else pilot_passed(a.pilot_dir.resolve(), facts["head"], record)
        record(f"pilot: {'load-w1' if a.pilot else '0'}  run: w1  seed: {W.SEED}")
        record(f"block: {'pilot' if a.pilot else a.block}  clocks: {W.clock_text(clock)}")
        record(f"arms: {arms_env(None if a.pilot else a.block)['BENCH_ARMS']}")
        record(f"server cpus: {W.SERVER_CPUS}  client cpus: {W.CLIENT_CPUS}  sampler cpu: {W.SAMPLER_CPU}")
        for k in sorted(env):
            if k.startswith("BENCH_") or k in ("LLAMA_SERVER_BIN", "MODEL_TARGET", "LD_LIBRARY_PATH"):
                record(f"{k}={env[k]}")
        out.mkdir(parents=True)
        (out / "env.txt").write_text("".join(x + "\n" for x in lines), encoding="utf-8")
        made = True
        d = Driver(out, env, cg, clock)
        d.pids.mkdir()
        d.start_watcher(median)
        d.run_square("run", **arms_env(None if a.pilot else a.block))
        if not a.pilot:
            for n in range(1, W.RETRIES + 1):
                d.retry(n, a.block)
        time.sleep(2 * t_watch.EVERY_S)
        if d.interference():
            raise Stop(f"interference: {d.interference()}")
        if t_watch.service_started() != facts["service"] or t_watch.packages_changed(start) is not False:
            raise Stop("the boot service was started again, or a package changed or dpkg.log could not be read")
        record("at the end: the boot service not started again, no NVIDIA or CUDA package changed")
        state, bad = t_run.card_state(t_watch.Card(), driver=W.DRIVER)
        (out / "gpu_state_after.txt").write_text(json.dumps(state, sort_keys=True) + "\n", encoding="utf-8")
        if bad:
            raise Stop("the card at the end: " + "; ".join(bad))
        d.stop_watcher()                        # its samples are whole before the block is judged
        ended = time.time()
        kernel_log()
        logged = True
        if not a.pilot:                         # a block the report would not count ends its session here
            why = w_report.block_gate(out, median, ended)
            if why:
                raise Stop("the block would not count: " + "; ".join(why[:5]))
        # the time the watcher stopped, which is where the report ends the block
        (out / "BLOCK_COMPLETE").write_text(dt.datetime.fromtimestamp(ended).astimezone().isoformat(timespec="seconds")
                                            + "\n", encoding="utf-8")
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
            d.stop_watcher()
            d.end_runners()
        if made and not logged:
            kernel_log()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
