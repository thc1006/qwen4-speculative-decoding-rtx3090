"""How much of the card's energy NVML's total energy counter keeps when it is
read at a few fixed intervals: a read-only probe of the idle card, for Phase K
(PREREGISTRATION.md, "What is measured, and what is not").

    python3 analysis/diag/nvml_energy_reads.py > analysis/diag/nvml_energy_reads_output.txt

It sets nothing. In each window of WINDOW_S seconds it reads the counter
(nvmlDeviceGetTotalEnergyConsumption) at the window's two ends and, in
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
every millisecond woke the card).

Run it only on an idle card: nothing else on the card, the card at P8. Other
programs on the host that query the card (a test suite calling nvidia-smi)
wake it for a moment, so before each window the probe waits for P8 (at most
P8_WAIT_S seconds), records every window's P-states, and the summary keeps
only the windows that stayed at P8 throughout, saying how many it set aside.
The output holds the card's name, the driver's version, each window's figures
and a summary, and no host name or address. Python 3 standard library and
libnvidia-ml.so.1 only.
"""
from __future__ import annotations

import ctypes
import statistics as st
import sys
import time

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


class FieldValue(ctypes.Structure):
    """nvmlFieldValue_t: the value is read as the unsigned int NVML gives for power, in mW."""
    _fields_ = [("fieldId", ctypes.c_uint), ("scopeId", ctypes.c_uint), ("timestamp", ctypes.c_longlong),
                ("latencyUsec", ctypes.c_longlong), ("valueType", ctypes.c_uint), ("nvmlReturn", ctypes.c_uint),
                ("value", ctypes.c_ulonglong)]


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

    def field_mw(self):
        fv = FieldValue(fieldId=FIELD_POWER_INSTANT)
        self.ok(self.nv.nvmlDeviceGetFieldValues(self.h, 1, ctypes.byref(fv)), "field values")
        self.ok(fv.nvmlReturn, "field 186")
        return fv.value & 0xFFFFFFFF

    def pstate(self):
        self.ok(self.nv.nvmlDeviceGetPerformanceState(self.h, ctypes.byref(self._u)), "pstate")
        return self._u.value

    def processes(self):
        n = ctypes.c_uint(0)
        rc = self.nv.nvmlDeviceGetComputeRunningProcesses_v3(self.h, ctypes.byref(n), None)
        return 0 if rc == 0 else n.value      # NVML_ERROR_INSUFFICIENT_SIZE: n holds the count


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


def main() -> int:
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
    nv.nv.nvmlShutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
