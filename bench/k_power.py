"""Phase K: the board's power limit, set, waited for and read (bench/K_HARNESS.md,
items 3 and 4).

    python3 bench/k_power.py set W --run DIR [--label L] [--restore] [--driver PID]
        sets W with `sudo -n -k nvidia-smi -i 0 -pl W` and reads `power.limit`,
        `enforced.power.limit` and NVML's enforced limit every LIMIT_POLL_S
        seconds until all three read W, for up to LIMIT_WAIT_S seconds a try,
        TRIES tries; every try and the time the readings took to agree go to
        DIR/power.txt. Refused (exit 2, nothing set) while a llama-server of
        this run is alive: a process named llama-server whose environment holds
        BENCH_OUT under DIR. With --restore (the driver's EXIT trap, which has
        stopped them) such a server may exist when every one is stopped (state
        T). With --driver, the driver (bench/run_d.sh) must be alive before each
        try's set command: once it is gone the set stops (exit 4), so that a
        set left running after its driver was killed cannot follow the
        sampler's restore (bench/k_sampler.py). Exit 0 when the three agree,
        1 when they never did.
    python3 bench/k_power.py read W --run DIR --label L
        the three readings once, into DIR/power.txt; exit 0 when all three read W
    python3 bench/k_power.py preflight
        refuses unless the three readings are 420 W, NVML's constraints admit
        every registered limit, and then the very command every set and every
        restore runs, `sudo -n -k nvidia-smi -i 0 -pl 420`, exits 0: with the
        limit already 420 W it changes nothing, and -k ignores sudo's cached
        credentials (without clearing them), so it passes only where the sudoers
        policy lets that command run without a password (`sudo -n -l` is not
        used: whether listing asks for a password follows sudoers' listpw)
    python3 bench/k_power.py wait-p8 --run DIR --label L
        waits up to P8_WAIT_S seconds for the card at P8 (NVML), into power.txt;
        exit 0 at P8

The limits, the wait and the poll are analysis/k2_predictions.py's. NVML is read
through bench/k_nvml.py. A reading NVML cannot give is not a reading of W: the
three must all be read. Each line of power.txt is tab-separated:

    <UTC time>  <label>  set W | read W  try N  rc X  power.limit P, enforced.power.limit E  NVML enforced M mW  read back | not read back  after S s (N reads)
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "diag"))
sys.path.insert(0, str(ROOT / "bench"))
import k2_predictions as K2  # noqa: E402
import k_nvml  # noqa: E402
import nvml_energy_reads as PROBE  # noqa: E402

# one command string for the preflight, every set and every restore (the driver's, the sampler's),
# the probe's own (its preflight, its run and its watchdog)
SET = PROBE.SET_CMD
READ = ("nvidia-smi", "-i", "0", "--query-gpu=power.limit,enforced.power.limit", "--format=csv,noheader,nounits")
LIMIT_WAIT_S = K2.LIMIT_WAIT_S
LIMIT_POLL_S = K2.LIMIT_POLL_S
P8_WAIT_S = K2.P8_WAIT_S
HOME_W = K2.REF
LIMITS = K2.LIMITS
TRIES = K2.LIMIT_TRIES
P8 = 8
STOPPED = ("T", "t")           # /proc/PID/stat states of a stopped process
STUCK = ("D",)                 # in an uninterruptible call: SIGSTOP takes hold when it returns
RESTORE_WAIT_S = 30.0          # how long the restore rereads servers that are not yet stopped
POWER_TXT = "power.txt"


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def smi_limits(run=subprocess.run):
    """(power.limit, enforced.power.limit) in W as nvidia-smi reads them, or None."""
    try:
        r = run(list(READ), capture_output=True, text=True, timeout=60)
        a, b = (float(x) for x in r.stdout.strip().split(","))
        return a, b
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def reads(w: int, card, run=subprocess.run) -> dict:
    """The three readings once, and whether all three are w. NVML unreadable is not w."""
    got = smi_limits(run)
    enf, err = None, None
    if card is None:
        err = "NVML not initialised"
    else:
        try:
            enf = card.enforced_mw()
        except Exception as e:  # noqa: BLE001 - any failure of NVML is a reading not made
            err = f"{type(e).__name__}: {e}"
    ok = (got is not None and all(round(x) == w for x in got) and enf is not None and round(enf / 1000) == w)
    return {"smi": got, "nvml_mw": enf, "nvml_error": err, "ok": ok}


def line(label: str, what: str, attempt, rc, r: dict, ok: bool, took: float, polls: int) -> str:
    smi = "unreadable" if r["smi"] is None else f"{r['smi'][0]:.2f}, {r['smi'][1]:.2f}"
    nv = f"{r['nvml_mw']} mW" if r["nvml_mw"] is not None else f"unreadable ({r['nvml_error']})"
    return (f"{now_iso()}\t{label}\t{what}\ttry {attempt}\trc {rc}\tpower.limit, enforced.power.limit {smi}\t"
            f"NVML enforced {nv}\t{'read back' if ok else 'not read back'} after {took:.2f} s ({polls} reads)")


def driver_gone(pid: int, proc: Path = Path("/proc")) -> bool:
    """bench/retest_runner.py's `check_driver`: gone when the pid does not exist or is a zombie."""
    try:
        os.kill(pid, 0)
        st = (proc / str(pid) / "stat").read_text()
        return st[st.rindex(")") + 2] == "Z"
    except ProcessLookupError:
        return True
    except (PermissionError, OSError, ValueError):
        return False


def set_and_wait(w: int, card, label: str, log: list, run=subprocess.run, clock=time.monotonic, sleep=time.sleep,
                 wait_s: float = LIMIT_WAIT_S, poll_s: float = LIMIT_POLL_S, tries: int = TRIES,
                 alive=None) -> dict:
    """Set w and poll the three readings until all read w, for up to wait_s a try, `tries` tries.
    Each try is a line in `log`. {"ok", "tries", "seconds", "reads", "t_set"}: the try that agreed,
    how long its readings took to agree from the end of the set command, and the clock as that
    try's set command began (the time of the change). With `alive`, a callable, no try's set command
    runs once it returns False: {"ok": False, "driver_gone": True}."""
    for attempt in range(1, tries + 1):
        if alive is not None and not alive():
            log.append(f"{now_iso()}\t{label}\tset {w} W\ttry {attempt}\tnot run: the driver is gone")
            return {"ok": False, "tries": attempt - 1, "seconds": None, "reads": None, "t_set": None,
                    "driver_gone": True}
        t_set = clock()
        try:
            rc = run(list(SET) + [str(w)], capture_output=True, text=True, timeout=60).returncode
        except (OSError, subprocess.SubprocessError) as e:
            rc = f"{type(e).__name__}: {e}"
        t0, polls = clock(), 0
        while True:
            r = reads(w, card, run)
            polls += 1
            ok = r["ok"] and rc == 0
            if ok or clock() - t0 >= wait_s:
                break
            sleep(poll_s)
        took = clock() - t0
        log.append(line(label, f"set {w} W", attempt, rc, r, ok, took, polls))
        if ok:
            return {"ok": True, "tries": attempt, "seconds": took, "reads": polls, "t_set": t_set}
    return {"ok": False, "tries": tries, "seconds": None, "reads": None, "t_set": None}


def run_servers(run_dir: Path, proc: Path = Path("/proc")) -> list[tuple[int, str]]:
    """(pid, state) of every llama-server whose environment holds BENCH_OUT under run_dir: this
    run's servers, never another's of the same name."""
    want = f"BENCH_OUT={os.path.realpath(run_dir)}/".encode()
    want_raw = f"BENCH_OUT={run_dir}/".encode()
    out = []
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            if (d / "comm").read_text().strip() != "llama-server":
                continue
            env = (d / "environ").read_bytes().split(b"\0")
            stat = (d / "stat").read_text()
        except OSError:
            continue
        if any(x.startswith(want) or x.startswith(want_raw) for x in env):
            out.append((int(d.name), stat[stat.rindex(")") + 2]))
    return out


def run_sets(run_dir: Path, proc: Path = Path("/proc")) -> list[int]:
    """The pids of every `k_power.py set` of this run's directory that is not a restore, read from
    /proc/PID/cmdline by position (argv[1] ends with k_power.py, argv[2] is `set`, the value after
    `--run` is this directory), never by a pattern over the whole command line."""
    want = os.path.realpath(run_dir)
    out = []
    for d in proc.iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            argv = (d / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if len(argv) < 3 or not argv[1].endswith("k_power.py") or argv[2] != "set" or "--restore" in argv:
            continue
        if "--run" in argv[3:] and argv.index("--run") + 1 < len(argv) \
                and os.path.realpath(argv[argv.index("--run") + 1]) == want:
            out.append(int(d.name))
    return out


def descendants(pid: int, proc: Path = Path("/proc")) -> list[int]:
    """pid's children, their children, and so on, read from /proc/PID/stat."""
    kids: dict[int, list[int]] = {}
    for d in proc.iterdir():
        if d.name.isdigit():
            try:
                st = (d / "stat").read_text()
                kids.setdefault(int(st[st.rindex(")") + 2:].split()[1]), []).append(int(d.name))
            except (OSError, ValueError, IndexError):
                continue
    out, todo = [], [pid]
    while todo:
        for k in kids.get(todo.pop(), []):
            out.append(k)
            todo.append(k)
    return out


def end_sets(run_dir: Path, log: list, wait_s: float = 30.0, sleep=time.sleep) -> list[int]:
    """Stop every set of this run's directory (`run_sets`) and what it started (its sudo, whose
    nvidia-smi sudo stops on the signal it relays), SIGTERM first and SIGKILL after wait_s, and wait
    for them to be gone; the pids, each recorded in `log`."""
    pids = run_sets(run_dir)
    every = sorted({x for p in pids for x in [p, *descendants(p)]})
    for sig in (15, 9):
        for x in every:
            try:
                os.kill(x, sig)
            except (ProcessLookupError, PermissionError):
                pass
        t = 0.0
        while t < wait_s and any(running(x) for x in every):
            sleep(0.1)
            t += 0.1
        if not any(running(x) for x in every):
            break
    if pids:
        left = [x for x in every if running(x)]
        log.append(f"{now_iso()}\tsampler\tended the sets of this run left running: pids {every}, "
                   + (f"still running: {left}" if left else "all gone"))
    return every


def running(pid: int) -> bool:
    """The pid exists and is not a zombie."""
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        return st[st.rindex(")") + 2] != "Z"
    except (OSError, ValueError):
        return False


def restorable(run_dir: Path, alive: list, label: str, log: list, sleep=time.sleep, clock=time.monotonic,
               wait_s: float = RESTORE_WAIT_S, read=None) -> list:
    """The restore's servers, read again every second for up to wait_s while any is neither stopped
    (T) nor stuck in an uninterruptible call (D), which SIGSTOP reaches only once the call returns.
    Servers still in D then are recorded, and the restore sets the limit all the same: a server that
    cannot run cannot draw past the limit it is given. Returns the last reading."""
    read = read or (lambda: run_servers(run_dir))
    t0 = clock()
    while any(s not in STOPPED for _, s in alive) and clock() - t0 < wait_s:
        sleep(1.0)
        alive = read()
    stuck = [(p, s) for p, s in alive if s in STUCK]
    if stuck:
        log.append(f"{now_iso()}\t{label}\tservers of this run still in an uninterruptible call after "
                   f"{clock() - t0:.0f} s, the limit set all the same: "
                   + ", ".join(f"pid {p} state {s}" for p, s in stuck))
    return alive


def write_log(run_dir: Path, lines: list) -> None:
    with open(run_dir / POWER_TXT, "a", encoding="utf-8") as f:
        for x in lines:
            f.write(x + "\n")


def sudo_check(run=subprocess.run) -> str | None:
    """Why the set's own command, `sudo -n -k nvidia-smi -i 0 -pl 420`, cannot run without a password
    whatever sudo has cached, or None. Run only with the limit read as 420 W in all three readings,
    so that it changes nothing. Nothing in the sudoers policy is read by this process or changed."""
    argv = list(SET) + [str(HOME_W)]
    cmd = " ".join(argv)
    try:
        r = run(argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        return f"{cmd} did not run: {e}"
    if r.returncode != 0:
        return f"{cmd} exited {r.returncode}: nvidia-smi may not run under sudo without a password"
    return None


def preflight(card, run=subprocess.run) -> list[str]:
    """The three readings at 420 W, NVML's range, and only then the set's command at 420 W."""
    why = []
    r = reads(HOME_W, card, run)
    if not r["ok"]:
        why.append(f"the limit reads {r['smi']} (nvidia-smi) and {r['nvml_mw']} mW (NVML enforced"
                   f"{', ' + r['nvml_error'] if r['nvml_error'] else ''}), not {HOME_W} W in all three")
    if card is not None:
        try:
            _, lo, hi = card.limits_mw()
            if lo > min(LIMITS) * 1000 or hi < max(LIMITS) * 1000:
                why.append(f"NVML gives this card's limits as {lo} to {hi} mW, which do not hold {min(LIMITS)} to "
                           f"{max(LIMITS)} W")
        except Exception as e:  # noqa: BLE001
            why.append(f"NVML's limit constraints are unreadable: {e}")
    if not why:
        s = sudo_check(run)
        if s:
            why.append(s)
    return why


def wait_p8(card, label: str, log: list, clock=time.monotonic, sleep=time.sleep, wait_s: float = P8_WAIT_S) -> bool:
    t0 = clock()
    state, err = None, None
    while True:
        try:
            state, err = card.pstate(), None
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        if state == P8 and err is None:
            break
        if clock() - t0 >= wait_s:
            break
        sleep(1.0)
    ok = state == P8 and err is None
    log.append(f"{now_iso()}\t{label}\twait for P8\t{'at P8' if ok else f'P{state} ({err})' if err else f'P{state}'}"
               f" after {clock() - t0:.2f} s")
    return ok


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=("set", "read", "preflight", "wait-p8"))
    ap.add_argument("watts", nargs="?", type=int)
    ap.add_argument("--run")
    ap.add_argument("--label", default="")
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--driver", type=int)
    a = ap.parse_args(argv)
    if a.action in ("set", "read") and (a.watts not in LIMITS or not a.run):
        print(f"REFUSED: {a.action} needs one of {', '.join(map(str, LIMITS))} W and --run", file=sys.stderr)
        return 2
    if a.action == "wait-p8" and not a.run:
        print("REFUSED: wait-p8 needs --run", file=sys.stderr)
        return 2
    card, why = k_nvml.open_card()
    log: list[str] = []
    try:
        if a.action == "preflight":
            bad = preflight(card)
            if card is None:
                bad.append(f"NVML: {why}")
            for x in bad:
                print(f"REFUSED: {x}", file=sys.stderr)
            return 1 if bad else 0
        run_dir = Path(a.run)
        if card is None:
            log.append(f"{now_iso()}\t{a.label}\tNVML unavailable: {why}")
        if a.action == "set":
            alive = run_servers(run_dir)
            if alive and a.restore:
                alive = restorable(run_dir, alive, a.label, log)
            if alive and not (a.restore and all(s in STOPPED + STUCK for _, s in alive)):
                log.append(f"{now_iso()}\t{a.label}\tset {a.watts} W refused: a server of this run is alive "
                           f"({', '.join(f'pid {p} state {s}' for p, s in alive)})")
                write_log(run_dir, log)
                print(f"REFUSED: a llama-server of this run is alive ({alive}): the limit is set only with none",
                      file=sys.stderr)
                return 2
            if alive:
                log.append(f"{now_iso()}\t{a.label}\tthe restore, with this run's servers stopped or stuck: "
                           + ", ".join(f"pid {p} state {s}" for p, s in alive))
            alive = None if a.driver is None else (lambda: not driver_gone(a.driver))
            res = set_and_wait(a.watts, card, a.label, log, alive=alive)
            if res.get("driver_gone"):
                write_log(run_dir, log)
                print(f"STOPPED: the driver (pid {a.driver}) is gone; {a.watts} W was not set again", file=sys.stderr)
                return 4
            write_log(run_dir, log)
            print(f"{'read back' if res['ok'] else 'NOT read back'}: {a.watts} W"
                  + (f" in try {res['tries']} after {res['seconds']:.2f} s" if res["ok"] else f" in {TRIES} tries"))
            if res["ok"]:
                # CLOCK_MONOTONIC as the change was made, for the settling (bench/run_d.sh's k_set)
                print(f"t_set={res['t_set']:.6f}")
            return 0 if res["ok"] else 1
        if a.action == "read":
            r = reads(a.watts, card)
            log.append(line(a.label, f"read {a.watts} W", "-", "-", r, r["ok"], 0.0, 1))
            write_log(run_dir, log)
            print(log[-1].split("\t", 2)[2])
            # 3: a reading that could not be made (nvidia-smi's or NVML's), 1: one that is not W
            return 0 if r["ok"] else 3 if r["smi"] is None or r["nvml_mw"] is None else 1
        ok = card is not None and wait_p8(card, a.label, log)
        write_log(run_dir, log)
        return 0 if ok else 1
    finally:
        if card is not None:
            card.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
