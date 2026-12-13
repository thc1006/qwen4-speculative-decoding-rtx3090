"""How much of the card's energy NVML's total energy counter keeps, on the
idle card and under a steady decode load, for Phase K (PREREGISTRATION.md,
"What is measured, and what is not").

    python3 analysis/diag/nvml_energy_reads.py > analysis/diag/nvml_energy_reads_output.txt
    python3 analysis/diag/nvml_energy_reads.py --loaded --out DIR

The idle mode sets nothing. In each window of WINDOW_S seconds it reads the
counter (nvmlDeviceGetTotalEnergyConsumption) at the window's two ends and, in
between, every INTERVAL seconds, on a monotonic schedule; and, as the
reference, the board's power (nvmlDeviceGetPowerUsage) every REF_S seconds.
The counter's mean power over a window is its rise over the window's length;
the share kept is that over the reference's mean. A fifth condition reads the
counter at the window's ends only while it reads field 186
(NVML_FI_DEV_POWER_INSTANT) every FIELD_S seconds, as Phase K's sampler will,
to see whether those reads cost the counter anything. The five conditions run
in ROUNDS rounds, the order rotated each round, with REST_S seconds between
windows. Between reads the process sleeps until the next one is due: the
counter is never read faster than every 0.1 s (a probe that read it about
every millisecond woke the card). Run it only on an idle card: nothing else on
the card, the card at P8. Before each window the probe waits for P8 (at most
P8_WAIT_S seconds), records every window's P-states, and the summary keeps
only the windows that stayed at P8 throughout. Its committed output was
written at commit 42cd275, before the loaded mode was added; the loaded mode
changed nothing the idle mode prints.

The loaded mode measures the same three readings on a card that decodes. It
starts the #33778 build's llama-bench on the new model file (Phase M, "The two
files"), decoding 512 tokens a repetition from an empty context, repetition
after repetition, pinned to vCPUs 0-7 with eight threads and the n-gram table
read into process memory, as Phases L2 and L3 ran it; the probe itself runs on
vCPU 11. After the load first decodes and WARM_S more seconds, it sets each of
LIMITS_W in turn, the first being 420 W as found, the others with `sudo -n
nvidia-smi -i 0 -pl W` while the load runs, reads back `power.limit`,
`enforced.power.limit` and NVML's enforced limit every LIMIT_POLL_S seconds
until all three read W, for up to LIMIT_WAIT_S seconds a try (up to three
tries; a mismatch stops the probe), waits SETTLE_S seconds, and runs
LOADED_ROUNDS rounds of the windows in LOADED_ORDER, the second round in
reverse order, with LOADED_REST_S seconds between windows. All through, it
reads field 186 every FIELD_S seconds, nvmlDeviceGetPowerUsage (reported to be
a 1 s average on consumer Ampere cards) every REF_S seconds, and the card's
state every STATE_S seconds; it reads the counter only at each window's two
ends. Each reading is timed at the midpoint of the two monotonic clock
readings around its call. A window's three figures are the counter's rise; the
trapezoid integral of field 186 over the window, its ends interpolated from
the samples either side; and the mean of the 1 s power samples inside the
window times its length. One 60 s window a round reads no field 186 inside it,
to see whether those reads cost the counter anything under load. Its committed
run, analysis/diag/nvml_energy_reads_loaded, was made at commit 442a3c6,
before field 186 was read by its valueType and before the check of sudo below
was narrowed to nvidia-smi; its field-186 values agree with
nvmlDeviceGetPowerUsage in its report (the field 186 / 1 s power column),
which a value read as the wrong type would not.

The loaded mode refuses to start unless the card is idle at P8 with no compute
process and under 1,000 MiB in use, no llama-server, llama-bench or llama-cli
runs, the load average is under 1.0, the limit reads 420 W both ways and `sudo
-n -k nvidia-smi -i 0 -pl 420`, the command that sets the limit in the run and
the restore, runs and leaves it there (it runs without a password, whatever
sudo has cached), `bench/gpu_state.sh --expect` passes (the clock state as
booted, which it leaves as it is), the model file's check file gives the
registered sha256, and llama-bench's version line names commit 5ad48a079. It
takes the GPU locks every driver in `bench/` takes. On every way out but
SIGKILL it, in this order: ignores INT, TERM, HUP and PIPE; stops the load;
sets 420 W and reads it back the same way; then runs `bench/gpu_state.sh
--expect` once. If the limit does not read back as 420 W, or `--expect` names
the limit, it writes POWER_NOT_RESTORED; if `--expect` names anything else or
does not finish, OFFSETS_NOT_RESTORED with the items named; each holds the
command to run by hand, and the probe then exits 3. A watchdog process waits,
without polling, on a pipe only the probe holds open: if the probe dies
without saying it restored the card, the watchdog sets 420 W, reads it back
the same way and writes what it did into the output directory. The load gets
SIGKILL when the probe dies (PR_SET_PDEATHSIG).

It writes, in DIR: report.md (the card's name, uuid, VBIOS, driver, NVML
version and power limits; the clock state; the load's version line and argv;
every window; a summary), windows.csv, samples.csv (every reading, with NVML's
own timestamp for field 186), state.csv (each second's enforced limit,
P-state, SM clock, temperature, clock event reasons, utilization and memory),
power.txt (each limit set and read back, with its time and how long the
enforced limit took to follow), load.out and load.err, and PROBE_COMPLETE when
every window ran and the card was restored. No host name or address is
written. Python 3 standard library and libnvidia-ml.so.1 only.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import ctypes
import datetime as dt
import json
import math
import os
import signal
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

INTERVALS = (None, 10.0, 1.0, 0.1, "field")   # None: the window's two ends only; "field": the
                                                # ends only, with field 186 every FIELD_S
FIELD_S = 0.1
FIELD_POWER_INSTANT = 186
WINDOW_S = 30.0
REF_S = 0.25
ROUNDS = 3
REST_S = 5.0
P8 = 8
P8_WAIT_S = 60
NVML_ERROR_INSUFFICIENT_SIZE = 7

# ---- the loaded mode ----
ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
BENCH = HOME / "dev/qwen4-builds/a274a3948-pr33778/llama.cpp/build/bin/llama-bench"
MODEL_REL = "models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MODEL = HOME / "dev/qwen4-speculative-decoding-rtx3090" / MODEL_REL
MODEL_SHA = "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"
BUILD_COMMIT = "5ad48a079"
LIMITS_W = (420, 280, 220)
HOME_W = 420
# After `-pl`, `power.limit` reads the new value at once and the enforced limit some time
# later: on 2026-12-13 three read-backs within the same second still read the old enforced
# limit, going down to 280 W and back up to 420 W (the stopped run kept in
# analysis/diag/nvml_energy_reads_loaded_stopped_20261213). So every change polls all three
# readings every LIMIT_POLL_S seconds for up to LIMIT_WAIT_S before a try counts as failed.
LIMIT_WAIT_S = 15.0
LIMIT_POLL_S = 0.5
# (seconds, field 186 read inside the window); the second round runs it reversed
LOADED_ORDER = ((1, True), (10, True), (300, True), (1, True), (60, True), (1, True),
                (10, True), (60, False), (1, True), (60, True), (10, True), (1, True))
LOADED_ROUNDS = 2
LOADED_REST_S = 5.0
SETTLE_S = 30.0
WARM_S = 60.0
DECODE_WAIT_S = 300.0
BUSY_UTIL = 50          # % GPU utilization that counts as decoding: L1's llama-bench, above
                        # 200 W, read 70 to 100 % in most 1 s samples
BUSY_RUN_S = 10         # seconds of it in a row before the warm-up starts
STATE_S = 1.0
SW_POWER_CAP = 0x4      # clock event reason: the software power cap
PROBE_CPU = 11
LOAD_CPUS = tuple(range(8))
LOAD_ARGS = ("-ngl", "999", "-fa", "on", "-ot", "per_layer_token_embd=CPU", "-lm", "none", "-lzm", "off",
             "-ctk", "q8_0", "-ctv", "q8_0", "-t", "8", "-p", "0", "-n", "512", "-r", "100000", "-o", "jsonl")
LOCKS = (ROOT / ".gpu-in-use.lock", HOME / ".gpu-in-use.lock",
         HOME / "dev/qwen4-speculative-decoding-rtx3090/.gpu-in-use.lock",
         HOME / "dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock")
LOAD_NAMES = {"llama-server", "llama-bench", "llama-cli"}
# the one command that sets the limit, in the preflight's check, the run, the restore and the watchdog
# alike: -k ignores sudo's cached credentials without clearing them, so it runs only where the sudoers
# policy lets this command run without a password (a rule matches its arguments as well)
SET_CMD = ("sudo", "-n", "-k", "nvidia-smi", "-i", "0", "-pl")
READ_CMD = ("nvidia-smi", "-i", "0", "--query-gpu=power.limit,enforced.power.limit", "--format=csv,noheader,nounits")

# Run by the loaded mode as its own process, stdin the read end of a pipe whose
# write end only the probe holds: it blocks until the probe writes "done" and
# closes it, or dies. argv: the output directory, then a JSON list of the
# command that sets the limit, the one that reads it back, the seconds to wait
# for both readings to agree and the seconds between reads.
WATCHDOG = r"""
import json, subprocess, sys, time
if sys.stdin.buffer.read() == b"done":
    raise SystemExit(0)
out, (set_cmd, read_cmd, wait_s, poll_s) = sys.argv[1], json.loads(sys.argv[2])
lines, ok = [], False
for attempt in (1, 2, 3):
    try:
        r = subprocess.run(set_cmd, capture_output=True, text=True, timeout=60)
        t0, polls = time.monotonic(), 0
        while True:
            q = subprocess.run(read_cmd, capture_output=True, text=True, timeout=60)
            polls += 1
            got = [x.strip() for x in q.stdout.strip().split(",")]
            try:
                ok = r.returncode == 0 and len(got) == 2 and all(round(float(x)) == 420 for x in got)
            except ValueError:
                ok = False
            if ok or time.monotonic() - t0 >= wait_s:
                break
            time.sleep(poll_s)
        lines.append(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} try {attempt}: set rc {r.returncode}, read {got} "
                     f"after {time.monotonic() - t0:.2f} s ({polls} reads)")
        if ok:
            break
    except Exception as e:  # noqa: BLE001 - whatever failed is written down
        lines.append(f"try {attempt}: {e!r}")
name = "WATCHDOG_RESTORED" if ok else "POWER_NOT_RESTORED"
with open(f"{out}/{name}", "a", encoding="utf-8") as f:
    f.write("The probe ended without restoring the card; the watchdog set the limit.\n" + "\n".join(lines) + "\n")
    if not ok:
        f.write("By hand: sudo nvidia-smi -i 0 -pl 420, then bash bench/gpu_state.sh --expect\n")
"""


class FieldValue(ctypes.Structure):
    """nvmlFieldValue_t: the value is read as the unsigned int NVML gives for power, in mW."""
    _fields_ = [("fieldId", ctypes.c_uint), ("scopeId", ctypes.c_uint), ("timestamp", ctypes.c_longlong),
                ("latencyUsec", ctypes.c_longlong), ("valueType", ctypes.c_uint), ("nvmlReturn", ctypes.c_uint),
                ("value", ctypes.c_ulonglong)]


# nvml.h's nvmlValueType_t: the bits of nvmlValue_t each integer type uses, and whether it is signed
VALUE_TYPES = {1: (32, False), 2: (64, False), 3: (64, False), 4: (64, True), 5: (32, True), 6: (16, False)}


def field_value(value_type: int, raw: int) -> int:
    """A field's integer value from the union's 64 bits, as its valueType says; SystemExit for a double
    or a type nvml.h does not list."""
    if value_type not in VALUE_TYPES:
        raise SystemExit(f"field 186: valueType {value_type}, not an integer type this probe reads")
    bits, signed = VALUE_TYPES[value_type]
    v = raw & ((1 << bits) - 1)
    return v - (1 << bits) if signed and v >> (bits - 1) else v


class Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class Nvml:
    def __init__(self):
        self.nv = ctypes.CDLL("libnvidia-ml.so.1")
        self.ok(self.nv.nvmlInit_v2(), "nvmlInit_v2")
        self.h = ctypes.c_void_p()
        self.ok(self.nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.h)), "handle")
        self._e, self._u = ctypes.c_ulonglong(), ctypes.c_uint()

    def ok(self, rc, what):
        if rc != 0:
            self.nv.nvmlErrorString.restype = ctypes.c_char_p
            raise SystemExit(f"{what}: NVML error {rc}, {self.nv.nvmlErrorString(rc).decode()}")

    def text(self, fn, *a):
        buf = ctypes.create_string_buffer(96)
        self.ok(fn(*a, buf, 96), fn.__name__)
        return buf.value.decode()

    def energy_mj(self):
        self.ok(self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h, ctypes.byref(self._e)), "energy")
        return self._e.value

    def power_mw(self):
        self.ok(self.nv.nvmlDeviceGetPowerUsage(self.h, ctypes.byref(self._u)), "power")
        return self._u.value

    def field(self):
        """(mW, NVML's timestamp of the query in microseconds). The value is read as its valueType says
        (nvml.h, nvmlValueType_t); a type that is not an integer is refused, not misread."""
        fv = FieldValue(fieldId=FIELD_POWER_INSTANT)
        self.ok(self.nv.nvmlDeviceGetFieldValues(self.h, 1, ctypes.byref(fv)), "field values")
        self.ok(fv.nvmlReturn, "field 186")
        return field_value(fv.valueType, fv.value), fv.timestamp

    def field_mw(self):
        return self.field()[0]

    def pstate(self):
        self.ok(self.nv.nvmlDeviceGetPerformanceState(self.h, ctypes.byref(self._u)), "pstate")
        return self._u.value

    def processes(self):
        """The number of compute processes on the card. A query that fails is an error, not
        an idle card: only NVML_SUCCESS (none) and NVML_ERROR_INSUFFICIENT_SIZE (n holds the
        count) are answers."""
        n = ctypes.c_uint(0)
        rc = self.nv.nvmlDeviceGetComputeRunningProcesses_v3(self.h, ctypes.byref(n), None)
        if rc == 0:
            return 0
        if rc == NVML_ERROR_INSUFFICIENT_SIZE:
            return n.value
        self.ok(rc, "compute processes")

    def uint(self, name, *a):
        self.ok(getattr(self.nv, name)(self.h, *a, ctypes.byref(self._u)), name)
        return self._u.value

    def enforced_mw(self):
        return self.uint("nvmlDeviceGetEnforcedPowerLimit")

    def temp_c(self):
        return self.uint("nvmlDeviceGetTemperature", 0)

    def sm_mhz(self):
        return self.uint("nvmlDeviceGetClockInfo", 1)

    def reasons(self):
        try:
            fn = self.nv.nvmlDeviceGetCurrentClocksEventReasons
        except AttributeError:
            fn = self.nv.nvmlDeviceGetCurrentClocksThrottleReasons
        r = ctypes.c_ulonglong()
        self.ok(fn(self.h, ctypes.byref(r)), "clock event reasons")
        return r.value

    def utilization(self):
        u = Utilization()
        self.ok(self.nv.nvmlDeviceGetUtilizationRates(self.h, ctypes.byref(u)), "utilization")
        return u.gpu

    def mem_used_mib(self):
        m = Memory()
        self.ok(self.nv.nvmlDeviceGetMemoryInfo(self.h, ctypes.byref(m)), "memory")
        return m.used // (1 << 20)

    def limits_mw(self):
        """(default, minimum, maximum) of the power limit, in mW."""
        lo, hi = ctypes.c_uint(), ctypes.c_uint()
        self.ok(self.nv.nvmlDeviceGetPowerManagementLimitConstraints(self.h, ctypes.byref(lo), ctypes.byref(hi)),
                "limit constraints")
        return self.uint("nvmlDeviceGetPowerManagementDefaultLimit"), lo.value, hi.value

    def identity(self):
        return {"card": self.text(self.nv.nvmlDeviceGetName, self.h),
                "uuid": self.text(self.nv.nvmlDeviceGetUUID, self.h),
                "vbios": self.text(self.nv.nvmlDeviceGetVbiosVersion, self.h),
                "driver": self.text(self.nv.nvmlSystemGetDriverVersion),
                "nvml": self.text(self.nv.nvmlSystemGetNVMLVersion)}

    def close(self):
        self.nv.nvmlShutdown()


def window(nv: Nvml, interval):
    """(seconds, counter's mean W, reference mean W, counter reads, reference reads, P-states,
    field 186's mean W or None)."""
    t0 = time.monotonic()
    e0 = nv.energy_mj()
    reads, refs, states, fields = 2, [], set(), []
    end = t0 + WINDOW_S
    next_e = t0 + interval if isinstance(interval, float) else end + 1
    next_f = t0 if interval == "field" else end + 1
    next_p = t0
    while True:
        due = min(next_e, next_p, next_f, end)
        now = time.monotonic()
        if due > now:
            time.sleep(due - now)
        now = time.monotonic()
        if now >= end:
            break
        if now >= next_p:
            refs.append(nv.power_mw())
            states.add(nv.pstate())
            next_p += REF_S
        if now >= next_f:
            fields.append(nv.field_mw())
            next_f += FIELD_S
        if now >= next_e and next_e < end:
            nv.energy_mj()
            reads += 1
            next_e += interval
    t1 = time.monotonic()
    e1 = nv.energy_mj()
    return (t1 - t0, (e1 - e0) / (t1 - t0) / 1000, st.mean(refs) / 1000, reads, len(refs), sorted(states),
            st.mean(fields) / 1000 if fields else None)


def label(interval):
    if interval is None:
        return "the two ends only"
    if interval == "field":
        return f"the two ends only, field 186 every {FIELD_S:g} s"
    return f"every {interval:g} s"


def idle() -> int:
    nv = Nvml()
    if nv.processes():
        raise SystemExit("the card has a compute process; run this on an idle card")
    if nv.pstate() != P8:
        raise SystemExit(f"the card is at P{nv.pstate()}, not P8; run this on an idle card")
    print("# NVML's energy counter read at fixed intervals, on the idle card\n")
    print("Written by `analysis/diag/nvml_energy_reads.py`. Read only: nothing on the card is set.\n")
    print(f"- card: {nv.text(nv.nv.nvmlDeviceGetName, nv.h)}; driver {nv.text(nv.nv.nvmlSystemGetDriverVersion)}")
    print(f"- windows of {WINDOW_S:g} s; the counter read at each window's ends and, in between, at the interval "
          f"named; the reference, nvmlDeviceGetPowerUsage, every {REF_S:g} s; {ROUNDS} rounds, the order "
          f"rotated each round; {REST_S:g} s between windows")
    print("- kept: the counter's mean power over the window as a percentage of the reference's mean\n")
    rows = []
    print("| round | condition | seconds | counter reads | counter, W | reference reads | reference, W | "
          "kept, % | field 186, W | P-states |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in range(ROUNDS):
        order = INTERVALS[r % len(INTERVALS):] + INTERVALS[:r % len(INTERVALS)]
        for interval in order:
            time.sleep(REST_S)
            waited = 0
            while nv.pstate() != P8 and waited < P8_WAIT_S:
                time.sleep(1)
                waited += 1
            secs, ew, pw, n_e, n_p, states, fw = window(nv, interval)
            kept = 100 * ew / pw
            rows.append((interval, kept, (pw - ew) * secs / n_e, (pw - ew) / pw * secs / n_e, states == [P8]))
            print(f"| {r + 1} | {label(interval)} | {secs:.2f} | {n_e} | {ew:.2f} | {n_p} | {pw:.2f} | {kept:.1f} | "
                  + ("-" if fw is None else f"{fw:.2f}") + " | " + ", ".join(f"P{s}" for s in states) + " |")
    print("\n## Summary\n")
    print("The shortfall a read: the reference's energy less the counter's over the window, over the counter's "
          "reads, in joules and in milliseconds of the reference's power; the most over the rounds. It is an "
          "upper bound on what a read loses: it puts the whole shortfall, the two readings' own difference "
          "included, on the reads.\n")
    print("| condition | kept, % (median of the rounds at P8) | lowest | highest | shortfall a read, J, most | "
          "ms, most |")
    print("|---|---|---|---|---|---|")
    for interval in INTERVALS:
        r_ = [x for x in rows if x[0] == interval and x[4]]
        if not r_:
            print(f"| {label(interval)} | no window stayed at P8 | - | - | - | - |")
            continue
        k = [x[1] for x in r_]
        print(f"| {label(interval)} | {st.median(k):.1f} | {min(k):.1f} | {max(k):.1f} | "
              f"{max(x[2] for x in r_):.2f} | {1000 * max(x[3] for x in r_):.1f} |")
    left = sum(not x[4] for x in rows)
    print(f"\nWindows set aside for leaving P8: {left} of {len(rows)}.")
    nv.close()
    return 0


# ------------------------------------------------------------------ loaded --
class Stop(Exception):
    """The probe ends early: a signal, the load gone, a limit that did not read back."""


def at(samples: list, ts: list, t: float):
    """The value at t, interpolated between the samples either side; None without both."""
    i = bisect.bisect_left(ts, t)
    if i < len(ts) and ts[i] == t:
        return samples[i][1]
    if i == 0 or i == len(ts):
        return None
    (ta, wa), (tb, wb) = samples[i - 1], samples[i]
    return wa + (wb - wa) * (t - ta) / (tb - ta)


def trapezoid(samples: list, t0: float, t1: float):
    """(joules over [t0, t1] by the trapezoid rule on (time, W) samples sorted by time, the ends
    interpolated from the samples either side, or None without a sample on both sides of each
    end; the longest interval between the points used, in seconds)."""
    ts = [s[0] for s in samples]
    w0, w1 = at(samples, ts, t0), at(samples, ts, t1)
    if w0 is None or w1 is None:
        return None, None
    inside = samples[bisect.bisect_right(ts, t0):bisect.bisect_left(ts, t1)]
    pts = [(t0, w0)] + inside + [(t1, w1)]
    gap = max(b[0] - a[0] for a, b in zip(pts, pts[1:]))
    return sum((wa + wb) / 2 * (tb - ta) for (ta, wa), (tb, wb) in zip(pts, pts[1:])), gap


def advance(due: float, step: float, now: float) -> float:
    """The next slot of a fixed schedule after now: missed slots are skipped, not made up."""
    due += step
    while due <= now:
        due += step
    return due


class Recorder:
    """Reads the card on one schedule from start to stop: field 186 every FIELD_S (unless told
    not to), the 1 s power every REF_S, the state every STATE_S; the counter only when asked."""

    def __init__(self, nv, out: Path, load):
        self.nv, self.load, self.target = nv, load, HOME_W
        self.f_samples = open(out / "samples.csv", "w", newline="", encoding="utf-8")
        self.f_state = open(out / "state.csv", "w", newline="", encoding="utf-8")
        self.w_samples, self.w_state = csv.writer(self.f_samples), csv.writer(self.f_state)
        self.w_samples.writerow(["kind", "t_before", "t_after", "value", "nvml_us"])
        self.w_state.writerow(["t", "target_w", "enforced_mw", "pstate", "sm_mhz", "temp_c", "reasons",
                               "util_gpu", "mem_used_mib", "load_alive"])
        self.field, self.usage, self.state = [], [], []
        now = time.monotonic()
        self.next_f = self.next_u = self.next_s = now

    def read(self, fn):
        a = time.monotonic()
        v = fn()
        b = time.monotonic()
        return a, b, v

    def until(self, deadline: float, field_on: bool = True):
        while True:
            now = time.monotonic()
            if now >= deadline:
                return
            due = min(self.next_f if field_on else math.inf, self.next_u, self.next_s, deadline)
            if due > now:
                time.sleep(due - now)
                continue
            if now >= self.next_f:
                if field_on:
                    a, b, (mw, us) = self.read(self.nv.field)
                    self.field.append(((a + b) / 2, mw / 1000))
                    self.w_samples.writerow(["field186", f"{a:.6f}", f"{b:.6f}", mw, us])
                self.next_f = advance(self.next_f, FIELD_S, now)
            if now >= self.next_u:
                a, b, mw = self.read(self.nv.power_mw)
                self.usage.append(((a + b) / 2, mw / 1000))
                self.w_samples.writerow(["usage", f"{a:.6f}", f"{b:.6f}", mw, ""])
                self.next_u = advance(self.next_u, REF_S, now)
            if now >= self.next_s:
                self.sample_state(now)
                self.next_s = advance(self.next_s, STATE_S, now)

    def sample_state(self, now: float):
        nv = self.nv
        alive = self.load is not None and self.load.poll() is None
        s = {"t": now, "target": self.target, "enforced": nv.enforced_mw(), "pstate": nv.pstate(),
             "sm": nv.sm_mhz(), "temp": nv.temp_c(), "reasons": nv.reasons(), "util": nv.utilization(),
             "mem": nv.mem_used_mib(), "alive": alive}
        self.state.append(s)
        self.w_state.writerow([f"{now:.6f}", s["target"], s["enforced"], s["pstate"], s["sm"], s["temp"],
                               s["reasons"], s["util"], s["mem"], int(alive)])
        if self.load is not None and not alive:
            raise Stop(f"the load exited with {self.load.returncode}")

    def counter(self):
        a, b, mj = self.read(self.nv.energy_mj)
        self.w_samples.writerow(["counter", f"{a:.6f}", f"{b:.6f}", mj, ""])
        return (a + b) / 2, mj

    def flush(self):
        self.f_samples.flush()
        self.f_state.flush()

    def close(self):
        self.f_samples.close()
        self.f_state.close()


def window_figures(rec: Recorder, limit: int, rnd: int, seq: int, nominal: float, field_on: bool,
                   c0: tuple, c1: tuple) -> dict:
    """One window's three energies, their ratios and the card's state over it."""
    t0, t1 = c0[0], c1[0]
    secs = t1 - t0
    e_c = (c1[1] - c0[1]) / 1000
    e_f, gap = trapezoid(rec.field, t0, t1) if field_on else (None, None)
    us = [w for t, w in rec.usage if t0 <= t <= t1]
    e_u = st.mean(us) * secs if us else None
    ss = [s for s in rec.state if t0 - STATE_S <= s["t"] <= t1 + STATE_S]
    steady = (bool(ss) and all(round(s["enforced"] / 1000) == limit for s in ss)
              and all(s["pstate"] != P8 and s["alive"] for s in ss)
              and st.median(s["util"] for s in ss) >= BUSY_UTIL)

    def pct(a, b):
        return None if a is None or b is None or b == 0 else 100 * a / b
    return {"limit": limit, "round": rnd, "seq": seq, "nominal": nominal, "field_on": field_on, "seconds": secs,
            "counter_j": e_c, "field_j": e_f, "usage_j": e_u, "usage_n": len(us), "field_gap": gap,
            "c_f": pct(e_c, e_f), "c_u": pct(e_c, e_u), "f_u": pct(e_f, e_u),
            "watts": (e_f if e_f is not None else e_c) / secs if secs > 0 else None,
            "temp": st.mean(s["temp"] for s in ss) if ss else None,
            "sm": st.median(s["sm"] for s in ss) if ss else None,
            "cap": sum(bool(s["reasons"] & SW_POWER_CAP) for s in ss) / len(ss) if ss else None,
            "enforced": sorted({round(s["enforced"] / 1000) for s in ss}),
            "pstates": sorted({s["pstate"] for s in ss}), "steady": steady}


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


class Probe:
    """The loaded mode. Every outside command is a method, so that a test can run the whole
    probe against a fake card without touching the real one."""

    LIMITS = LIMITS_W
    ORDER = LOADED_ORDER
    ROUNDS = LOADED_ROUNDS
    REST = LOADED_REST_S
    SETTLE = SETTLE_S
    WARM = WARM_S
    DECODE_WAIT = DECODE_WAIT_S
    BUSY_RUN = BUSY_RUN_S
    LIMIT_WAIT = LIMIT_WAIT_S
    LIMIT_POLL = LIMIT_POLL_S

    def __init__(self, out: Path, bench: Path = BENCH, model: Path = MODEL, locks=LOCKS):
        self.out, self.bench, self.model = Path(out), Path(bench), Path(model)
        self.locks = []
        for lk in locks:
            lk = Path(lk)
            if lk.parent.is_dir() and all(os.path.realpath(lk) != os.path.realpath(k) for k in self.locks):
                self.locks.append(lk)
        self.taken, self.windows, self.power_log, self.markers, self.settled = [], [], [], [], []
        self.header, self.stopped, self.completed = {}, None, False
        self.load = self.watchdog = self.rec = self.nv = None
        self.load_err = self.load_out = None

    # ---- outside commands ------------------------------------------------
    def nvml(self):
        return Nvml()

    def run(self, argv, timeout=60):
        return subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout)

    def set_limit_cmd(self, w: int) -> int:
        return self.run(SET_CMD + (str(w),)).returncode

    def read_limits(self):
        """(power.limit, enforced.power.limit) in W as nvidia-smi reads them, or None."""
        r = self.run(READ_CMD)
        try:
            a, b = (float(x) for x in r.stdout.strip().split(","))
            return a, b
        except ValueError:
            return None

    def gpu_state(self):
        try:
            r = self.run(["bash", str(ROOT / "bench" / "gpu_state.sh"), "--expect"], timeout=120)
            return r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired:
            return None, "", "bench/gpu_state.sh --expect did not finish within 120 s"

    def host_checks(self):
        """Refusals that read the host, not the card: sudo, the load average, other llama
        processes, the build and the model file. Returns the lines the report records."""
        load = float(Path("/proc/loadavg").read_text().split()[0])
        if load >= 1.0:
            raise SystemExit(f"REFUSED: the load average is {load}")
        for p in Path("/proc").iterdir():
            if p.name.isdigit():
                try:
                    comm = (p / "comm").read_text().strip()
                except OSError:
                    continue
                if comm in LOAD_NAMES:
                    raise SystemExit(f"REFUSED: a {comm} runs (pid {p.name})")
        if not self.bench.is_file():
            raise SystemExit(f"REFUSED: {self.bench} is not a file")
        r = self.run([str(self.bench), "--version"])
        line = next((x for x in (r.stdout + "\n" + r.stderr).splitlines() if "commit" in x), "")
        if f"commit {BUILD_COMMIT}" not in line:
            raise SystemExit(f"REFUSED: llama-bench's version line does not name commit {BUILD_COMMIT}: {line!r}")
        ok = self.model.with_name(self.model.name + ".sha256ok")
        second = self.model.with_name(self.model.name.replace("00001-of-00002", "00002-of-00002"))
        if not ok.is_file() or ok.read_text().split()[:1] != [MODEL_SHA]:
            raise SystemExit(f"REFUSED: {ok} does not give the registered sha256 {MODEL_SHA}")
        if not second.is_file() or not second.with_name(second.name + ".sha256ok").is_file():
            raise SystemExit(f"REFUSED: {second} or its check file is missing")
        return {"bench": line.strip(), "model_check": ok.read_text().strip()}

    def start_load(self):
        self.load_out = open(self.out / "load.out", "wb")
        self.load_err = open(self.out / "load.err", "wb")

        def child():
            os.setsid()
            os.sched_setaffinity(0, LOAD_CPUS)
            ctypes.CDLL(None).prctl(1, int(signal.SIGKILL))      # PR_SET_PDEATHSIG
        return subprocess.Popen(self.load_argv(), stdout=self.load_out, stderr=self.load_err,
                                stdin=subprocess.DEVNULL, preexec_fn=child)

    def load_argv(self):
        return [str(self.bench), "-m", str(self.model), *LOAD_ARGS]

    def watchdog_cmds(self):
        return [list(SET_CMD) + [str(HOME_W)], list(READ_CMD), self.LIMIT_WAIT, self.LIMIT_POLL]

    def start_watchdog(self):
        r, w = os.pipe()
        p = subprocess.Popen([sys.executable, "-I", "-c", WATCHDOG, str(self.out), json.dumps(self.watchdog_cmds())],
                             stdin=r, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        os.close(r)
        return p, w

    def say(self, msg: str):
        try:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)
        except OSError:
            pass

    # ---- the limit ---------------------------------------------------------
    def limit_reads(self, w: int):
        """(all three readings are w, nvidia-smi's two, NVML's enforced limit in mW or None)."""
        got = self.read_limits()
        try:
            enf = self.nv.enforced_mw() if self.nv is not None else None
        except (SystemExit, OSError) as e:      # NVML failed: nvidia-smi's two readings decide
            enf = None
            self.power_log.append(f"NVML enforced limit unreadable: {e}")
        ok = got is not None and all(round(x) == w for x in got) and (enf is None or round(enf / 1000) == w)
        return ok, got, enf

    def set_limit(self, w: int) -> bool:
        """Set w, then read back power.limit, enforced.power.limit and NVML's enforced limit every
        LIMIT_POLL seconds until all three read w, for up to LIMIT_WAIT seconds; up to three
        tries. Each try goes in power.txt with how long the readings took to agree, and each
        change in self.settled."""
        for attempt in (1, 2, 3):
            rc = self.set_limit_cmd(w)
            t0, polls = time.monotonic(), 0
            while True:
                ok, got, enf = self.limit_reads(w)
                polls += 1
                ok = ok and rc == 0
                if ok or time.monotonic() - t0 >= self.LIMIT_WAIT:
                    break
                time.sleep(self.LIMIT_POLL)
            took = time.monotonic() - t0
            self.power_log.append(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}\tset {w} W\t"
                                  f"try {attempt}\trc {rc}\tpower.limit, enforced.power.limit {got}\t"
                                  f"NVML enforced {enf} mW\t{'read back' if ok else 'not read back'} after "
                                  f"{took:.2f} s ({polls} reads)")
            if ok:
                self.settled.append((w, attempt, took, polls))
                return True
        self.settled.append((w, None, None, None))
        return False

    # ---- the run -----------------------------------------------------------
    def preflight(self):
        if self.out.exists():
            raise SystemExit(f"REFUSED: {self.out} exists")
        for lk in self.locks:
            try:
                fd = os.open(lk, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                self.release()
                raise SystemExit(f"REFUSED: lock {lk} is held: {lk.read_text(errors='replace').strip()}")
            with os.fdopen(fd, "w") as f:
                f.write(f"pid={os.getpid()} phase K energy probe since "
                        f"{dt.datetime.now().astimezone().isoformat(timespec='seconds')} out={self.out}\n")
            self.taken.append(lk)
        try:
            host = self.host_checks()
            self.nv = self.nvml()
            nv = self.nv
            if nv.processes():
                raise SystemExit("REFUSED: the card has a compute process")
            if nv.mem_used_mib() >= 1000:
                raise SystemExit(f"REFUSED: the card has {nv.mem_used_mib()} MiB in use")
            waited = 0
            while nv.pstate() != P8 and waited < P8_WAIT_S:
                time.sleep(1)
                waited += 1
            if nv.pstate() != P8:
                raise SystemExit(f"REFUSED: the card is at P{nv.pstate()}, not P8, after {P8_WAIT_S} s")
            got = self.read_limits()
            if got is None or any(round(x) != HOME_W for x in got) or round(nv.enforced_mw() / 1000) != HOME_W:
                raise SystemExit(f"REFUSED: the limit reads {got} (NVML enforced {nv.enforced_mw()} mW), not 420 W")
            # the very command the run and the restore use, at the limit the card already has: it changes
            # nothing and shows that sudo runs it without a password (`sudo -l` would not: whether listing
            # asks for one follows sudoers' listpw)
            if self.set_limit_cmd(HOME_W) != 0:
                raise SystemExit(f"REFUSED: `{' '.join(SET_CMD)} {HOME_W}` does not run without a password")
            got = self.read_limits()
            if got is None or any(round(x) != HOME_W for x in got):
                raise SystemExit(f"REFUSED: after `{' '.join(SET_CMD)} {HOME_W}` the limit reads {got}")
            dflt, lo, hi = nv.limits_mw()
            if lo > min(self.LIMITS) * 1000 or hi < max(self.LIMITS) * 1000:
                raise SystemExit(f"REFUSED: the card takes limits from {lo} to {hi} mW")
            rc, so, se = self.gpu_state()
            if rc != 0:
                raise SystemExit(f"REFUSED: bench/gpu_state.sh --expect: {se.strip()}")
            self.header = {**nv.identity(), **host, "limits_mw": (dflt, lo, hi), "gpu_state": so.strip(),
                           "start": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                           "clock": (time.time(), time.monotonic()),
                           "commit": self.git(["rev-parse", "HEAD"]),
                           "dirty": self.git(["status", "--porcelain", "--", "analysis/diag/nvml_energy_reads.py"])}
        except BaseException:
            self.release()
            raise
        self.out.mkdir(parents=True)

    def git(self, args):
        try:
            return self.run(["git", "-C", str(ROOT), *args]).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return "unreadable"

    def wait_for_decode(self):
        start = time.monotonic()
        while True:
            self.rec.until(time.monotonic() + STATE_S)
            ss = self.rec.state
            run = 0
            for s in reversed(ss):
                if s["util"] < BUSY_UTIL:
                    break
                run += 1
            if run >= self.BUSY_RUN:
                return time.monotonic() - start
            if time.monotonic() - start > self.DECODE_WAIT:
                raise Stop(f"the load did not decode within {self.DECODE_WAIT:g} s")

    def measure(self):
        self.load = self.start_load()
        self.rec = Recorder(self.nv, self.out, self.load)
        self.say(f"load started (pid {self.load.pid}); waiting for it to decode")
        took = self.wait_for_decode()
        self.header["decode_after_s"] = took
        self.say(f"decoding after {took:.0f} s; warming up {self.WARM:g} s")
        self.rec.until(time.monotonic() + self.WARM)
        seq = 0
        for limit in self.LIMITS:
            if limit != self.rec.target:
                if not self.set_limit(limit):
                    raise Stop(f"the limit did not read back as {limit} W")
                self.rec.target = limit
            self.say(f"{limit} W: settling {self.SETTLE:g} s")
            self.rec.until(time.monotonic() + self.SETTLE)
            for rnd in range(1, self.ROUNDS + 1):
                order = self.ORDER if rnd % 2 else tuple(reversed(self.ORDER))
                for nominal, field_on in order:
                    self.rec.until(time.monotonic() + self.REST)
                    seq += 1
                    c0 = self.rec.counter()
                    self.rec.until(c0[0] + nominal, field_on)
                    c1 = self.rec.counter()
                    self.rec.until(time.monotonic() + 2 * FIELD_S)      # samples past the window's end
                    w = window_figures(self.rec, limit, rnd, seq, nominal, field_on, c0, c1)
                    self.windows.append(w)
                    self.rec.flush()
                    self.say(f"{limit} W round {rnd} window {seq}: {nominal:g} s, counter/field "
                             f"{fmt(w['c_f'])} %, counter/1 s power {fmt(w['c_u'])} %")
        self.completed = True

    def restore(self):
        """Stop the load, set 420 W with read-back, then bench/gpu_state.sh --expect once."""
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGPIPE):
            signal.signal(s, signal.SIG_IGN)
        if self.load is not None and self.load.poll() is None:
            try:
                os.killpg(self.load.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.load.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.load.pid, signal.SIGKILL)
                self.load.wait()
        for f in (self.load_out, self.load_err):
            if f is not None:
                f.close()
        hand = "By hand: sudo nvidia-smi -i 0 -pl 420, then bash bench/gpu_state.sh --expect\n"
        if not self.set_limit(HOME_W):
            self.mark("POWER_NOT_RESTORED", f"The limit did not read back as 420 W in three tries of "
                      f"{self.LIMIT_WAIT:g} s each.\n" + hand)
        rc, so, se = self.gpu_state()
        self.power_log.append(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}\t"
                              f"bench/gpu_state.sh --expect\trc {rc}\t{se.strip()}")
        if rc != 0:
            named = se.strip()
            if rc is None or any(k in named for k in ("graphics_clock_offset", "memory_transfer_rate_offset",
                                                     "fan_control_state", "clocks_max")) or "power_limit_w" not in named:
                self.mark("OFFSETS_NOT_RESTORED", f"bench/gpu_state.sh --expect: rc {rc}: {named}\n"
                          "By hand: bash bench/gpu_state.sh, then restore what it names as its header says\n")
            if "power_limit_w" in named:
                self.mark("POWER_NOT_RESTORED", f"bench/gpu_state.sh --expect: {named}\n" + hand)

    def mark(self, name: str, text: str):
        if name not in self.markers:
            self.markers.append(name)
        with open(self.out / name, "a", encoding="utf-8") as f:
            f.write(text)

    def release(self):
        for lk in self.taken:
            try:
                lk.unlink()
            except FileNotFoundError:
                pass
        self.taken = []

    def main(self) -> int:
        def stop(signum, _frame):
            raise Stop(f"signal {signal.Signals(signum).name}")
        # a signal the caller ignores (nohup's HUP, a background job's INT) stays ignored
        old = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
               if signal.getsignal(s) is not signal.SIG_IGN}
        try:
            try:
                self.preflight()            # nothing set yet; it releases its locks on any failure
            except Stop as e:
                raise SystemExit(f"stopped before measuring: {e}")
            wfd = None
            try:
                self.watchdog, wfd = self.start_watchdog()
                self.measure()
            except BaseException as e:      # whatever ended it, the card is restored and the report written
                self.stopped = str(e) if isinstance(e, Stop) else f"{type(e).__name__}: {e}"
                if not isinstance(e, Stop):
                    import traceback
                    (self.out / "ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
                self.say(f"stopped: {self.stopped}")
            finally:
                self.restore()
                if self.rec is not None:
                    self.rec.close()
                (self.out / "power.txt").write_text("\n".join(self.power_log) + "\n", encoding="utf-8")
                if wfd is not None:
                    if "POWER_NOT_RESTORED" not in self.markers:
                        os.write(wfd, b"done")
                    os.close(wfd)
                    self.watchdog.wait()
                if self.nv is not None:
                    try:
                        self.nv.close()
                    except BaseException:       # noqa: BLE001 - the card is restored; shutting NVML down is not
                        pass
                self.release()
            self.write()
        finally:
            for s, h in old.items():
                signal.signal(s, h)
        if self.markers:
            return 3
        if not self.completed:
            return 1
        (self.out / "PROBE_COMPLETE").write_text("", encoding="utf-8")
        return 0

    # ---- the report ----------------------------------------------------------
    def write(self):
        keys = ["limit", "round", "seq", "nominal", "field_on", "seconds", "counter_j", "field_j", "usage_j",
                "usage_n", "field_gap", "c_f", "c_u", "f_u", "watts", "temp", "sm", "cap", "steady"]
        with open(self.out / "windows.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for x in self.windows:
                w.writerow(["" if x[k] is None else x[k] for k in keys])
        (self.out / "report.md").write_text(self.report(), encoding="utf-8")

    def report(self) -> str:
        h = self.header
        L = ["# NVML's energy counter, field 186 and the 1 s power, on the loaded card", "",
             "Written by `analysis/diag/nvml_energy_reads.py --loaded`. It sets the power limit and "
             "restores 420 W; it sets nothing else.", ""]
        dflt, lo, hi = h.get("limits_mw", (None, None, None))
        L += [f"- card: {h.get('card')}; uuid {h.get('uuid')}; VBIOS {h.get('vbios')}; driver {h.get('driver')}; "
              f"NVML {h.get('nvml')}",
              f"- power limit: default {dflt} mW, minimum {lo} mW, maximum {hi} mW (NVML)",
              f"- started {h.get('start')}; the clocks then: Unix {h.get('clock', (0, 0))[0]:.3f}, "
              f"monotonic {h.get('clock', (0, 0))[1]:.3f} (the CSV files' times are monotonic)",
              f"- script at commit {h.get('commit')}"
              + ("" if not h.get("dirty") else f", the script modified ({h.get('dirty')})"),
              "- clock state before the load (`bench/gpu_state.sh --expect`, which passed; the probe leaves "
              "it as it is): " + "; ".join((h.get("gpu_state") or "").splitlines()),
              f"- load: {h.get('bench')}; argv `{' '.join(self.shown(a) for a in self.load_argv())}`, pinned to "
              f"vCPUs {LOAD_CPUS[0]}-{LOAD_CPUS[-1]}; the probe on vCPU {PROBE_CPU}",
              f"- model file check: `{h.get('model_check')}`",
              f"- the load decoded {fmt(h.get('decode_after_s'), 0)} s after it started (GPU utilization at "
              f"least {BUSY_UTIL} % for {self.BUSY_RUN} s in a row), then ran {self.WARM:g} s more before the "
              f"first limit",
              f"- limits {', '.join(f'{w} W' for w in self.LIMITS)} in that order, each set while the load ran, "
              f"then {self.SETTLE:g} s before its first window; {self.ROUNDS} rounds a limit of the windows "
              f"{', '.join(f'{n:g} s' + ('' if fo else ' (no field 186 inside)') for n, fo in self.ORDER)}, "
              f"the second round reversed; {self.REST:g} s between windows",
              f"- read all through: field 186 every {FIELD_S:g} s, nvmlDeviceGetPowerUsage every {REF_S:g} s, "
              f"the state every {STATE_S:g} s; the counter at each window's two ends only; each reading timed "
              "at the midpoint of the clock readings around its call",
              "- counter: the counter's rise; field 186: the trapezoid integral over the window, its ends "
              "interpolated; 1 s power: the mean of the nvmlDeviceGetPowerUsage samples inside the window "
              "times its length. Ratios in percent. A window is kept when every state sample within "
              f"{STATE_S:g} s of it read the target limit as enforced, no P8, the load alive, and the median "
              f"utilization was at least {BUSY_UTIL} %",
              ""]
        if self.stopped:
            L += [f"**The probe stopped early: {self.stopped}.** The windows below are those that ran.", ""]
        if self.markers:
            L += [f"**Not restored: {', '.join(self.markers)}.**", ""]
        L += ["## Windows", "",
              "| limit, W | round | window | nominal, s | field 186 inside | seconds | counter, J | field 186, J | "
              "1 s power, J | 1 s samples | longest field gap, s | counter / field 186, % | counter / 1 s power, % | "
              "field 186 / 1 s power, % | W | C | SM MHz | power cap share | enforced, W | P-states | kept |",
              "|" + "---|" * 21]
        for w in self.windows:
            L.append(f"| {w['limit']} | {w['round']} | {w['seq']} | {w['nominal']:g} | {'yes' if w['field_on'] else 'no'} | "
                     f"{w['seconds']:.3f} | {w['counter_j']:.3f} | {fmt(w['field_j'], 3)} | {fmt(w['usage_j'], 3)} | "
                     f"{w['usage_n']} | {fmt(w['field_gap'], 3)} | {fmt(w['c_f'])} | {fmt(w['c_u'])} | {fmt(w['f_u'])} | "
                     f"{fmt(w['watts'], 1)} | {fmt(w['temp'], 1)} | {fmt(w['sm'], 0)} | {fmt(w['cap'])} | "
                     f"{', '.join(map(str, w['enforced']))} | {', '.join(f'P{p}' for p in w['pstates'])} | "
                     f"{'yes' if w['steady'] else 'no'} |")
        L += ["", "## Summary", "",
              "Over the kept windows: the median, lowest and highest of each ratio, and the largest distance "
              "of counter / field 186 from 100 %.", "",
              "| limit, W | nominal, s | field 186 inside | kept | counter / field 186, % median | lowest | highest | "
              "largest distance from 100 | counter / 1 s power, % median | lowest | highest | "
              "field 186 / 1 s power, % median | mean W |",
              "|" + "---|" * 13]
        groups = sorted({(w["limit"], w["nominal"], w["field_on"]) for w in self.windows},
                        key=lambda g: (-g[0], g[1], not g[2]))
        groups += sorted({("all", w["nominal"], w["field_on"]) for w in self.windows}, key=lambda g: (g[1], not g[2]))
        for g in groups:
            ws = [w for w in self.windows if w["steady"] and (g[0] == "all" or w["limit"] == g[0])
                  and w["nominal"] == g[1] and w["field_on"] == g[2]]
            L.append(self.summary_row(g, ws))
        left = sum(not w["steady"] for w in self.windows)
        L += ["", f"Windows set aside: {left} of {len(self.windows)}.", "", "## The limit, set and read back", ""]
        L += [f"    {x}" for x in self.power_log]
        L += ["", "Each change, from `-pl` until power.limit, enforced.power.limit and NVML's enforced "
              f"limit all read it (read every {self.LIMIT_POLL:g} s, for up to {self.LIMIT_WAIT:g} s a try):", "",
              "| to, W | try | seconds | reads |", "|---|---|---|---|"]
        L += [f"| {w} | {a if a else 'failed'} | {fmt(t)} | {n if n else '-'} |" for w, a, t, n in self.settled]
        return "\n".join(L) + "\n"

    @staticmethod
    def summary_row(g, ws) -> str:
        def three(k):
            v = [w[k] for w in ws if w[k] is not None]
            return (st.median(v), min(v), max(v)) if v else (None, None, None)
        cf, cu, fu = three("c_f"), three("c_u"), three("f_u")
        far = max((abs(w["c_f"] - 100) for w in ws if w["c_f"] is not None), default=None)
        watts = [w["watts"] for w in ws if w["watts"] is not None]
        return (f"| {g[0]} | {g[1]:g} | {'yes' if g[2] else 'no'} | {len(ws)} | {fmt(cf[0])} | {fmt(cf[1])} | "
                f"{fmt(cf[2])} | {fmt(far)} | {fmt(cu[0])} | {fmt(cu[1])} | {fmt(cu[2])} | {fmt(fu[0])} | "
                f"{fmt(st.mean(watts) if watts else None, 1)} |")

    @staticmethod
    def shown(a: str) -> str:
        """A path as the report shows it: under the home directory, from `~`."""
        h = str(HOME)
        return "~" + a[len(h):] if a.startswith(h + "/") else a


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--loaded", action="store_true", help="the loaded mode (sets the power limit)")
    ap.add_argument("--out", help="the loaded mode's output directory, which must not exist")
    ap.add_argument("--bench", default=str(BENCH))
    ap.add_argument("--model", default=str(MODEL))
    a = ap.parse_args(argv)
    if not a.loaded:
        return idle()
    if not a.out:
        ap.error("--loaded needs --out")
    try:
        os.sched_setaffinity(0, {PROBE_CPU})
    except OSError as e:
        raise SystemExit(f"REFUSED: cannot run on vCPU {PROBE_CPU}: {e}")
    return Probe(Path(a.out), Path(a.bench), Path(a.model)).main()


if __name__ == "__main__":
    sys.exit(main())
