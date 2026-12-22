"""Phase K's sampler: field 186 ten times a second, the card's state once a second,
the energy counter at each mark, and the limit set back to 420 W when its
driver is gone (bench/K_HARNESS.md, item 6).

    taskset -c 11 python3 bench/k_sampler.py --run DIR --driver PID

bench/run_d.sh starts it once the run's directory exists, in a session of its
own, and stops it last with SIGTERM. It reads the card through NVML
(bench/k_nvml.py, as analysis/diag/nvml_energy_reads.py reads it) and writes,
line by line, into DIR/sampler/:

- field186.csv: `t_before,t_after,mw,nvml_us,changed,mark`, one row a read of
  field 186 (NVML_FI_DEV_POWER_INSTANT), every FIELD_S seconds on a monotonic
  schedule (a slot missed is skipped, never made up); t_before and t_after are
  CLOCK_MONOTONIC around the call, a read is timed at their midpoint, nvml_us is
  NVML's own timestamp (the time of the query, not of the measurement), changed
  is 1 when the value differs from the read before (it changes every 0.5 s on
  this card), and mark names the mark a read was taken beside;
- state.csv: `t,limit_mw,enforced_mw,gr_mhz,sm_mhz,mem_mhz,temp_c,fan_pct,pstate,reasons,mem_used_mib`,
  one row a second, t CLOCK_MONOTONIC as the row's reads began; a reading NVML
  refuses is left empty and named in errors.txt;
- marks.csv: `label,t_before,t_after,energy_mj,field_mw,field_t_mid,error`, one
  row a mark (bench/k_marks.py): field 186 read and then the counter
  (nvmlDeviceGetTotalEnergyConsumption), at once, with CLOCK_MONOTONIC before
  and after the counter's read; the mark is then confirmed;
- errors.txt: each NVML error, with its time;
- sampler.json: the card's identity, the pid, the driver's pid, the vCPUs, and
  the Unix and monotonic clocks read together at the start.

The counter is read only at a mark. A field-186 value is read only after its
valueType is checked. An NVML error is recorded and sampling goes on: a state
row with an empty field, or a gap in field186.csv, which analysis/k_report.py
reads as the registration says.

Once a second it checks its driver as bench/retest_runner.py's `check_driver`
does (the pid exists and is not a zombie). Finding it gone (the driver killed
outright, SIGKILL included, so that its EXIT trap never ran), it sets 420 W and
waits for `power.limit`, `enforced.power.limit` and NVML's enforced limit to
read it, as bench/k_power.py does, whatever NVML does meanwhile; writes what it
did into DIR/power.txt and DIR/SAMPLER_RESTORED (or DIR/POWER_NOT_RESTORED when
the three never read 420 W), with the command that sets the clock offsets back
by hand, which it does not set itself; and exits. On SIGTERM it only exits:
the driver's own cleanup has restored the card or is doing so.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import select
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import k2_predictions as K2  # noqa: E402
import k_marks  # noqa: E402
import k_nvml  # noqa: E402
import k_power  # noqa: E402

FIELD_S = K2.FIELD_S
STATE_S = float(K2.STATE_S)
HOME_W = K2.REF
SAMPLER = "sampler"
FIELD_HEAD = "t_before,t_after,mw,nvml_us,changed,mark"
STATE_HEAD = "t,limit_mw,enforced_mw,gr_mhz,sm_mhz,mem_mhz,temp_c,fan_pct,pstate,reasons,mem_used_mib"
MARKS_HEAD = "label,t_before,t_after,energy_mj,field_mw,field_t_mid,error"
STATE_READS = (("limit_mw", "limit_mw"), ("enforced_mw", "enforced_mw"), ("gr_mhz", "gr_mhz"),
               ("sm_mhz", "sm_mhz"), ("mem_mhz", "mem_mhz"), ("temp_c", "temp_c"), ("fan_pct", "fan_pct"),
               ("pstate", "pstate"), ("reasons", "reasons"), ("mem_used_mib", "mem_used_mib"))
NVS_CORE = "[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels"
NVS_MEM = "[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels"
OFFSETS_BY_HAND = (f"sudo env DISPLAY=:0 nvidia-settings -c :0 -a '{NVS_CORE}=100' -a '{NVS_MEM}=800' "
                   f"&& bash bench/gpu_state.sh --expect --limit {HOME_W}")
LIMIT_BY_HAND = f"sudo -k nvidia-smi -i 0 -pl {HOME_W}"


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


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


def bench_processes(run_dir: Path) -> list[tuple[int, int, str]]:
    """This run's runner and its servers, as the driver recorded the runner (BENCH_PIDS/runner) and the runner
    each server (BENCH_OWNED), bench/own_signal.py's identities: never a process found by its environment."""
    paths = []
    if os.environ.get("BENCH_PIDS", "").strip():
        paths.append(Path(os.environ["BENCH_PIDS"]) / "runner")
    if os.environ.get("BENCH_OWNED", "").strip():
        paths.append(Path(os.environ["BENCH_OWNED"]))
    return k_power.OWN.read(paths)


def advance(due: float, step: float, now: float) -> float:
    """The next slot of a fixed schedule after now: missed slots are skipped, not made up."""
    due += step
    while due <= now:
        due += step
    return due


class Sampler:
    """One sampler. `card` is a bench/k_nvml.Card (or a test's fake); `run` and `sleep` reach
    bench/k_power.py's set and wait at the restore."""

    def __init__(self, run_dir: Path, driver: int, card, run=None, clock=time.monotonic, sleep=time.sleep,
                 power_kw: dict | None = None):
        self.run_dir, self.driver, self.card = Path(run_dir), driver, card
        self.power_kw = power_kw or {}
        self.dir = self.run_dir / SAMPLER
        self.clock, self.sleep = clock, sleep
        self.run_cmd = run
        self.stopping = False
        self.prev_mw = None
        self.done: set[str] = set()
        self.restored = None
        (self.dir / k_marks.MARKS).mkdir(parents=True, exist_ok=True)
        fifo = self.dir / k_marks.FIFO
        if not fifo.exists():
            os.mkfifo(fifo)
        # read and write, so that the FIFO never reads as closed when no writer holds it
        self.fifo = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
        self.f_field = self.open("field186.csv", FIELD_HEAD)
        self.f_state = self.open("state.csv", STATE_HEAD)
        self.f_marks = self.open("marks.csv", MARKS_HEAD)
        self.f_err = open(self.dir / "errors.txt", "a", buffering=1, encoding="utf-8")

    def open(self, name: str, head: str):
        f = open(self.dir / name, "a", buffering=1, encoding="utf-8")
        if f.tell() == 0:
            f.write(head + "\n")
        return f

    def error(self, what: str, e: BaseException) -> None:
        try:
            self.f_err.write(f"{self.clock():.6f}\t{now_iso()}\t{what}\t{type(e).__name__}: {e}\n")
        except (OSError, ValueError):
            pass

    def header(self) -> dict:
        ident = {}
        try:
            ident = self.card.identity()
        except Exception as e:  # noqa: BLE001 - the identity is recorded when it can be read
            self.error("identity", e)
        try:
            cpus = sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = None
        h = {"identity": ident, "pid": os.getpid(), "driver": self.driver, "cpus": cpus, "field_s": FIELD_S,
             "state_s": STATE_S, "clock": {"unix": time.time(), "monotonic": self.clock()}, "started": now_iso()}
        (self.dir / "sampler.json").write_text(json.dumps(h, indent=2) + "\n", encoding="utf-8")
        return h

    # ---- the readings ---------------------------------------------------------------
    def field_row(self, mark: str = ""):
        """One read of field 186; (midpoint, mW) or None when NVML refused it."""
        a = self.clock()
        try:
            mw, us = self.card.field()
        except Exception as e:  # noqa: BLE001 - recorded; the gap shows in the record
            self.error("field 186", e)
            return None
        b = self.clock()
        changed = int(self.prev_mw is not None and mw != self.prev_mw)
        self.prev_mw = mw
        self.f_field.write(f"{a:.6f},{b:.6f},{mw},{us},{changed},{mark}\n")
        return (a + b) / 2, mw

    def state_row(self) -> None:
        t = self.clock()
        vals = []
        for name, fn in STATE_READS:
            try:
                vals.append(str(int(getattr(self.card, fn)())))
            except Exception as e:  # noqa: BLE001
                self.error(name, e)
                vals.append("")
        self.f_state.write(f"{t:.6f}," + ",".join(vals) + "\n")

    def marks(self) -> None:
        """Every mark requested and not yet confirmed, in name order."""
        d = self.dir / k_marks.MARKS
        try:
            reqs = sorted(p.name[:-len(".req")] for p in d.iterdir() if p.name.endswith(".req"))
        except OSError as e:
            self.error("marks", e)
            return
        for label in reqs:
            if label in self.done or (d / f"{label}.done").exists():
                self.done.add(label)
                continue
            self.mark(label)

    def mark(self, label: str) -> None:
        f = self.field_row(mark=label)
        err = None
        a = self.clock()
        try:
            mj = self.card.energy_mj()
        except Exception as e:  # noqa: BLE001 - a mark whose counter was not read is not confirmed
            mj, err = None, f"{type(e).__name__}: {e}"
            self.error(f"counter at {label}", e)
        b = self.clock()
        body = {"label": label, "t_before": a, "t_after": b, "energy_mj": mj,
                "field_mw": f[1] if f else None, "field_t_mid": f[0] if f else None, "error": err}
        self.f_marks.write(f"{label},{a:.6f},{b:.6f},{'' if mj is None else mj},"
                           f"{'' if f is None else f[1]},{'' if f is None else f'{f[0]:.6f}'},"
                           f"{(err or '').replace(',', ';')}\n")
        d = self.dir / k_marks.MARKS
        tmp = d / f".{label}.done.tmp"
        tmp.write_text(json.dumps(body) + "\n", encoding="utf-8")
        os.rename(tmp, d / f"{label}.done")
        self.done.add(label)

    def drain(self) -> None:
        try:
            while os.read(self.fifo, 4096):
                pass
        except BlockingIOError:
            pass
        except OSError as e:
            self.error("fifo", e)

    # ---- the loop -------------------------------------------------------------------
    def loop(self) -> int:
        next_f = next_s = self.clock()
        while not self.stopping:
            now = self.clock()
            if now >= next_f:
                self.field_row()
                next_f = advance(next_f, FIELD_S, now)
            if now >= next_s:
                self.state_row()
                self.marks()
                if driver_gone(self.driver):
                    return self.restore()
                next_s = advance(next_s, STATE_S, now)
            wait = max(0.0, min(next_f, next_s) - self.clock())
            try:
                ready, _, _ = select.select([self.fifo], [], [], wait)
            except InterruptedError:
                continue
            if ready:
                self.drain()
                self.marks()
        return 0

    def restore(self) -> int:
        """The driver is gone: 420 W set and waited for, whatever NVML does, and written down."""
        lines = [f"{now_iso()}\tsampler\tthe driver (pid {self.driver}) is gone; the sampler sets {HOME_W} W"]
        res = {"ok": False}
        try:
            alive = k_power.run_servers(self.run_dir)
            if alive:
                lines.append(f"{now_iso()}\tsampler\tthis run's servers then: "
                             + ", ".join(f"pid {p} state {s}" for p, s in alive))
        except Exception as e:  # noqa: BLE001
            lines.append(f"{now_iso()}\tsampler\tthis run's servers could not be read: {e}")
        try:
            # a set the driver left running (killed mid-change) would follow this restore: ended first
            k_power.end_sets(self.run_dir, lines, sleep=self.sleep)
        except Exception as e:  # noqa: BLE001
            lines.append(f"{now_iso()}\tsampler\tthe sets of this run could not be ended: {e}")
        try:
            # this run's runner and servers, which the driver's EXIT trap may have stopped (SIGSTOP)
            # and can no longer end: continued and told to end, so none holds the card's memory
            for pid, ino, _ in bench_processes(self.run_dir):
                # each recorded process and its descendants in its session (what the trap stopped with it),
                # pinned by pidfds checked against the recorded inode: told to end, then continued
                for fd in k_power.OWN.tree_signal(pid, ino, signal.SIGTERM).values():
                    os.close(fd)
        except Exception as e:  # noqa: BLE001
            lines.append(f"{now_iso()}\tsampler\tthis run's runner and servers could not be signalled: {e}")
        try:
            kw = {**({"run": self.run_cmd} if self.run_cmd is not None else {}), **self.power_kw}
            res = k_power.set_and_wait(HOME_W, self.card, "sampler restore", lines, sleep=self.sleep, **kw)
            if res.get("ok"):
                # read once more, a little later: a set that ran on regardless would show here
                self.sleep(2 * kw.get("poll_s", k_power.LIMIT_POLL_S))
                again = k_power.reads(HOME_W, self.card, kw.get("run", k_power.subprocess.run))
                lines.append(k_power.line("sampler confirm", f"read {HOME_W} W", "-", "-", again, again["ok"], 0.0, 1))
                if not again["ok"]:
                    res = k_power.set_and_wait(HOME_W, self.card, "sampler restore again", lines, sleep=self.sleep,
                                               **kw)
        except BaseException as e:  # noqa: BLE001 - whatever failed, the record below is written
            lines.append(f"{now_iso()}\tsampler\tthe restore failed: {type(e).__name__}: {e}")
        self.restored = bool(res.get("ok"))
        try:
            k_power.write_log(self.run_dir, lines)
        except OSError:
            pass
        name = "SAMPLER_RESTORED" if self.restored else "POWER_NOT_RESTORED"
        text = ("The driver ended without its EXIT trap; the sampler set the power limit back.\n"
                + "\n".join(lines) + "\n"
                + ("" if self.restored else f"The limit did not read back as {HOME_W} W in all three readings. "
                   f"By hand: {LIMIT_BY_HAND}\n")
                + "The sampler does not set the clock offsets. If the run had zeroed them, by hand:\n"
                + f"  {OFFSETS_BY_HAND}\n")
        with open(self.run_dir / name, "a", encoding="utf-8") as f:
            f.write(text)
        return 0 if self.restored else 3

    def close(self) -> None:
        for f in (self.f_field, self.f_state, self.f_marks, self.f_err):
            try:
                f.close()
            except OSError:
                pass
        try:
            os.close(self.fifo)
        except OSError:
            pass


def main(argv=None, open_card=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--driver", required=True, type=int)
    a = ap.parse_args(argv)
    card, why = (open_card or k_nvml.open_card)()
    if card is None:
        print(f"the sampler cannot read the card: {why}", file=sys.stderr)
        return 1
    s = Sampler(Path(a.run), a.driver, card)

    def term(_signum, _frame):
        s.stopping = True
    signal.signal(signal.SIGTERM, term)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        s.header()
        return s.loop()
    finally:
        s.close()
        try:
            card.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    sys.exit(main())
