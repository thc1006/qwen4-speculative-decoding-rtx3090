#!/usr/bin/env python3
"""Phase T's watcher on the second host, and its interference rules.

    python3 bench/t_watch.py OUT --cgroup DIR [--cpu-median CORES]     (bench/t_run.py starts it)

Each second, one JSON line in OUT/watch.jsonl: the card through NVML (compute processes and their memory, memory
used before and after that list, utilisation, clocks, power, temperature, both power limits, the throttle reasons,
and the most of the card a process of the run, and one not of it, used since the last line, by NVML's per-process
reading), the swap the run's processes hold, the processors' busy time and the run's, a stop file, and every 30 s the boot
service's start time and whether dpkg.log names an NVIDIA or CUDA package since the start. The run's processes are
those of the cgroup DIR, the driver's unit. A process of anyone else is counted, never named. The first violation
of a rule writes OUT/INTERFERENCE.json, and bench/t_run.py stops the run on it; analysis/t_report.py reads
watch.jsonl again through the same `Checker`. Python 3 standard library and libnvidia-ml.so.1 only.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import t_predictions as T  # noqa: E402

BOOT_SERVICE = "nvidia-overclock.service"
DPKG_LOG = Path("/var/log/dpkg.log")
NOT_AVAILABLE = 2 ** 64 - 1                      # NVML_VALUE_NOT_AVAILABLE for a process's memory
EVERY_S = 1.0
SLOW_EVERY = 30
# the loaded samples from which a running share of another memory clock above T.CLOCK_STOP_SHARE stops the run at once;
# the report judges the whole run's share against T.MEMORY_CLOCK_SHARE
CLOCK_MIN_LOADED = 300


class ProcessInfo(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong), ("gpuInstanceId", ctypes.c_uint),
                ("computeInstanceId", ctypes.c_uint)]


class Memory2(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong), ("reserved", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


MEMORY_V2 = ctypes.sizeof(Memory2) | 2 << 24     # NVML_STRUCT_VERSION(Memory, 2)


class UtilSample(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("timeStamp", ctypes.c_ulonglong), ("smUtil", ctypes.c_uint),
                ("memUtil", ctypes.c_uint), ("encUtil", ctypes.c_uint), ("decUtil", ctypes.c_uint)]


NOT_FOUND, INSUFFICIENT_SIZE = 6, 7              # NVML's codes for no sample, and for a buffer too small


class Card:
    """The card through NVML: bench/k_nvml.py's readings, with the compute processes, the memory in use and the clock
    offsets."""

    def __init__(self, lib=None):
        import k_nvml
        self.k = k_nvml.Card(lib)
        self.stamp = int(time.time() * 1e6)          # NVML's per-process samples are read from here on

    def processes(self) -> list[tuple[int, int | None]]:
        """(pid, MiB or None) of every compute process. A failed query is an error, never an idle card."""
        k, n = self.k, ctypes.c_uint(32)
        buf = (ProcessInfo * n.value)()
        k.ok(k.nv.nvmlDeviceGetComputeRunningProcesses_v3(k.h, ctypes.byref(n), buf), "compute processes")
        return [(buf[i].pid, None if buf[i].usedGpuMemory == NOT_AVAILABLE else buf[i].usedGpuMemory >> 20)
                for i in range(n.value)]

    def used_mib(self) -> int:
        """The card's memory in use, the driver's reservation not counted: NVML's v2 reading (v1's counts it)."""
        m = Memory2(version=MEMORY_V2)
        self.k.ok(self.k.nv.nvmlDeviceGetMemoryInfo_v2(self.k.h, ctypes.byref(m)), "memory")
        return m.used >> 20

    def process_use(self) -> list[tuple[int, int]]:
        """(pid, the most of its shader, encoder and decoder use, per cent) of each per-process sample since the last
        call. No sample is an idle card, not an error."""
        k = self.k
        for _ in range(3):                            # more may arrive between the count and the read
            n, since = ctypes.c_uint(0), ctypes.c_ulonglong(self.stamp)
            rc = k.nv.nvmlDeviceGetProcessUtilization(k.h, None, ctypes.byref(n), since)
            if rc == NOT_FOUND:
                return []
            if rc != INSUFFICIENT_SIZE:
                k.ok(rc, "process utilisation")
            n = ctypes.c_uint(n.value + 16)
            buf = (UtilSample * n.value)()
            rc = k.nv.nvmlDeviceGetProcessUtilization(k.h, buf, ctypes.byref(n), since)
            if rc != INSUFFICIENT_SIZE:
                break
        if rc == NOT_FOUND:
            return []
        k.ok(rc, "process utilisation")
        rows = [buf[i] for i in range(n.value) if buf[i].pid and buf[i].timeStamp > self.stamp]
        self.stamp = max([self.stamp] + [r.timeStamp for r in rows])
        # a value over 100 is not a percentage: some engines report garbage where they have no reading
        return [(r.pid, max((v for v in (r.smUtil, r.encUtil, r.decUtil) if v <= 100), default=0)) for r in rows]

    def offsets(self) -> tuple[int, int]:
        """(graphics, memory) clock offsets of the performance levels, as the VF curve has them."""
        out = []
        for fn in ("nvmlDeviceGetGpcClkVfOffset", "nvmlDeviceGetMemClkVfOffset"):
            v = ctypes.c_int()
            self.k.ok(getattr(self.k.nv, fn)(self.k.h, ctypes.byref(v)), fn)
            out.append(v.value)
        return out[0], out[1]

    def sample(self) -> dict:
        k = self.k
        before = self.used_mib()
        procs = self.processes()
        return {"procs": procs, "used_mib": [before, self.used_mib()], "use": self.process_use(),
                "util": k.utilization(),
                "mem_mhz": k.mem_mhz(), "gr_mhz": k.gr_mhz(), "power_w": round(k.power_mw() / 1000, 1),
                "temp_c": k.temp_c(), "limit_w": k.limit_mw() / 1000, "enforced_w": k.enforced_mw() / 1000,
                "reasons": k.reasons()}


# ------------------------------------------------------------------ the host ----
def cgroup_pids(cg: Path) -> set[int]:
    return {int(x) for x in (cg / "cgroup.procs").read_text().split()}


def cgroup_usec(cg: Path) -> int:
    for line in (cg / "cpu.stat").read_text().splitlines():
        if line.startswith("usage_usec "):
            return int(line.split()[1])
    raise ValueError(f"{cg}/cpu.stat has no usage_usec")


def busy_ticks(text: str) -> int:
    """The processors' busy time: every field of /proc/stat's first line but idle, iowait, guest and guest_nice."""
    f = [int(x) for x in text.split("\n", 1)[0].split()[1:]]
    return f[0] + f[1] + f[2] + f[5] + f[6] + f[7]


def swap_kb(pids) -> int:
    total = 0
    for p in pids:
        try:
            for line in Path(f"/proc/{p}/status").read_text().splitlines():
                if line.startswith("VmSwap:"):
                    total += int(line.split()[1])
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total


def service_started() -> str:
    p = subprocess.run(["systemctl", "show", BOOT_SERVICE, "-p", "ActiveEnterTimestampMonotonic", "--value"],
                       capture_output=True, text=True, timeout=20)
    return p.stdout.strip() if p.returncode == 0 else f"unreadable: exit {p.returncode}"


def packages_changed(since: float, log: Path = DPKG_LOG) -> bool | None:
    """Whether dpkg.log holds a line since `since` that names an NVIDIA or CUDA package; None when unreadable."""
    try:
        if log.stat().st_mtime < since:
            return False
        lines = log.read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.split(" ", 2)
        try:
            at = dt.datetime.strptime(" ".join(parts[:2]), "%Y-%m-%d %H:%M:%S").timestamp()
        except ValueError:
            continue
        if at >= since and ("nvidia" in line or "cuda" in line):
            return True
    return False


# ------------------------------------------------------------------ the rules ----
class Checker:
    """The interference rules over the samples in order. `feed` returns the rules this sample first breaks."""

    STOP_FILE = T.STOP_FILE                      # Phase W's watcher names its own, and its clocks
    CLOCK_WAS_NOT = f"the memory clock was not {T.MEMORY_CLOCK_MHZ} MHz"

    def off_clock(self, g: dict) -> bool:
        """Whether a sample under load ran at another clock than the registered one."""
        return g["mem_mhz"] != T.MEMORY_CLOCK_MHZ

    def __init__(self, cpu_median: float | None):
        self.cpu_median = cpu_median
        self.prev = None
        self.first_service = None
        self.loaded = self.other_clock = self.own_use = 0
        self.other_use: deque = deque()          # times of samples in which another's process used the card
        self.window: deque = deque()
        self.cpu_windows: list[float] = []
        self.broken: dict[str, str] = {}

    def feed(self, s: dict) -> list[str]:
        new = []

        def broke(rule: str, text: str) -> None:
            if rule not in self.broken:
                self.broken[rule] = text
                new.append(text)

        at = dt.datetime.fromtimestamp(s["t"]).astimezone().isoformat(timespec="seconds")
        if self.prev is not None and s["t"] - self.prev["t"] > T.GAP_S:
            broke("gap", f"the card's sampler was silent for {s['t'] - self.prev['t']:.0f} s before {at}")
        g = s["gpu"]
        foreign = sum(1 for p in g["procs"] if not p["ours"])
        if foreign:
            broke("process", f"{foreign} compute process(es) not of the run on the card at {at}")
        ours = [p["mib"] for p in g["procs"] if p["ours"]]
        if any(m is None for m in ours):
            broke("memory", f"the card memory of a process of the run could not be read at {at}")
        else:
            other = min(g["used_mib"]) - sum(ours)
            if other > T.OTHER_GPU_MIB:
                broke("memory", f"{other} MiB of the card's memory held by none of the run's servers at {at}")
        use = g.get("proc_use") or {}
        self.own_use += use.get("ours", 0) >= T.LOAD_UTIL
        # both at once: a server reading its model in barely uses the card, and NVML has then given another
        # process, the desktop's shell, part of it
        if min(use.get("ours", 0), use.get("other", 0)) >= T.OTHER_UTIL:
            self.other_use.append(s["t"])
        while self.other_use and s["t"] - self.other_use[0] >= T.CPU_WINDOW_S:
            self.other_use.popleft()
        if len(self.other_use) > T.OTHER_UTIL_SAMPLES:
            broke("use", f"processes not of the run used {T.OTHER_UTIL} % or more of the card while a server of the run "
                         f"did, in {len(self.other_use)} samples of the {T.CPU_WINDOW_S} s before {at}")
        if s["swap_kb"] > 0:
            broke("swap", f"{s['swap_kb']} kB of the run in swap at {at}")
        # under load with a server of the run on the card: between arm-runs the desktop's redraws do not count
        if g["util"] >= T.LOAD_UTIL and ours:
            self.loaded += 1
            self.other_clock += self.off_clock(g)
            if self.loaded >= CLOCK_MIN_LOADED and self.other_clock > T.CLOCK_STOP_SHARE * self.loaded:
                broke("clock", f"{self.CLOCK_WAS_NOT} in {self.other_clock} of {self.loaded} samples under load by {at}")
        if (g["limit_w"], g["enforced_w"]) != (T.POWER_LIMIT_W, T.POWER_LIMIT_W):
            broke("limit", f"a power limit of {g['limit_w']} W, {g['enforced_w']} W enforced, at {at}")
        if "service" in s:
            if s["service"].startswith("unreadable"):
                broke("service", f"the boot service's start could not be read at {at}")
            elif self.first_service is None:
                self.first_service = s["service"]
            elif s["service"] != self.first_service:
                broke("service", f"the boot service was started again by {at}")
        if "packages" in s and s["packages"] is not False:
            broke("packages", f"dpkg.log names an NVIDIA or CUDA package since the start, seen at {at}"
                              if s["packages"] else f"dpkg.log could not be read at {at}")
        if s["stop_file"]:
            broke("stop", f"a file at {self.STOP_FILE} at {at}")
        self.window.append((s["t"], s["busy_s"], s["unit_usec"]))
        while len(self.window) > 1 and s["t"] - self.window[1][0] >= T.CPU_WINDOW_S:
            self.window.popleft()
        t0, busy0, unit0 = self.window[0]
        if s["t"] - t0 >= T.CPU_WINDOW_S:
            cores = ((s["busy_s"] - busy0) - (s["unit_usec"] - unit0) / 1e6) / (s["t"] - t0)
            self.cpu_windows.append(cores)
            if self.cpu_median is not None and cores > self.cpu_median + T.OTHER_CPU_ABOVE_PILOT:
                broke("cpu", f"other processes used {cores:.2f} cores over the {T.CPU_WINDOW_S} s before {at}, "
                             f"more than {T.OTHER_CPU_ABOVE_PILOT} above the pilot's median {self.cpu_median:.2f}")
        self.prev = s
        return new

    def end(self) -> list[str]:
        """What only the whole run can break: the share of another memory clock."""
        if "clock" not in self.broken and self.other_clock > T.MEMORY_CLOCK_SHARE * self.loaded:
            self.broken["clock"] = f"{self.CLOCK_WAS_NOT} in {self.other_clock} of {self.loaded} samples under load"
            return [self.broken["clock"]]
        return []


def read_samples(path: Path) -> tuple[list[dict], int]:
    """(watch.jsonl's lines, the number that are not a JSON object)."""
    out, bad = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            s = json.loads(line)
            bad += not isinstance(s, dict)
            if isinstance(s, dict):
                out.append(s)
        except json.JSONDecodeError:
            bad += 1
    return out, bad


def check(path: Path, cpu_median: float | None) -> Checker:
    """Every rule over a whole watch.jsonl."""
    c = Checker(cpu_median)
    for s in read_samples(path)[0]:
        c.feed(s)
    c.end()
    return c


def cpu_median(path: Path) -> float:
    """The median of the other processes' cores over every window of a load pilot's watch.jsonl."""
    c = check(path, None)
    if not c.cpu_windows:
        raise ValueError(f"{path}: no {T.CPU_WINDOW_S} s window")
    return statistics.median(c.cpu_windows)


# ------------------------------------------------------------------ the loop ----
def one_sample(card: Card, cg: Path, seen: set[int], started: float, slow: bool, stop_file: Path) -> dict:
    mine = cgroup_pids(cg)
    g = card.sample()
    mine |= cgroup_pids(cg)
    ours = mine | seen
    seen.clear()
    seen |= mine
    # a process not of the run is counted, never identified
    g["procs"] = [{"pid": p if p in ours else None, "mib": m, "ours": p in ours} for p, m in g["procs"]]
    use = g.pop("use")
    g["proc_use"] = {"ours": max((u for p, u in use if p in ours), default=0),
                     "other": max((u for p, u in use if p not in ours), default=0)}
    s = {"t": round(time.time(), 3), "gpu": g, "swap_kb": swap_kb(mine),
         "busy_s": busy_ticks(Path("/proc/stat").read_text()) / os.sysconf("SC_CLK_TCK"), "unit_usec": cgroup_usec(cg),
         "stop_file": stop_file.exists()}
    if slow:
        s["service"] = service_started()
        s["packages"] = packages_changed(started)
    return s


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--cgroup", type=Path, required=True)
    ap.add_argument("--cpu-median", type=float, default=None)
    return ap


def main(argv: list[str]) -> int:
    a = parser().parse_args(argv)
    return watch(a, Checker(a.cpu_median))


def watch(a: argparse.Namespace, checker: "Checker") -> int:
    """Sample until killed, each sample judged by `checker`."""
    card = Card()
    seen: set[int] = set()
    started, n, due = time.time(), 0, time.monotonic()
    with open(a.out / "watch.jsonl", "a", encoding="utf-8", buffering=1) as f:
        while True:
            s = one_sample(card, a.cgroup, seen, started, n % SLOW_EVERY == 0, Path(checker.STOP_FILE))
            f.write(json.dumps(s) + "\n")
            new = checker.feed(s)
            flag = a.out / "INTERFERENCE.json"
            if new and not flag.exists():
                flag.write_text(json.dumps({"rules": sorted(checker.broken), "reasons": new}) + "\n", encoding="utf-8")
            n += 1
            due += EVERY_S
            time.sleep(max(0.0, due - time.monotonic()))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
