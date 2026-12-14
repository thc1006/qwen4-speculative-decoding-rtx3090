"""Phase K: the card read through NVML (libnvidia-ml.so.1, ctypes), as
analysis/diag/nvml_energy_reads.py reads it, for bench/k_power.py and
bench/k_sampler.py (bench/K_HARNESS.md, items 3 and 6).

`Card` is the probe's `Nvml` with two changes and a few more readings:

- a failed call raises `NvmlError`, an Exception, where the probe exits: the
  sampler records an error and keeps sampling, and its restore of the limit
  runs whatever NVML does;
- field 186 is read only after its valueType is checked against the integer
  types nvml.h lists (the probe's `VALUE_TYPES`); any other type is an
  NvmlError, never a value read as the wrong type;
- the set limit (nvmlDeviceGetPowerManagementLimit), the memory clock, the
  graphics clock and the fan's speed.

Nothing here sets anything on the card. Python 3 standard library and
libnvidia-ml.so.1 only. The tests never load this library: they give `Card` a
fake library object, or replace this file in a copy of the repository.
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "diag"))
import nvml_energy_reads as P  # noqa: E402

FIELD_POWER_INSTANT = P.FIELD_POWER_INSTANT       # 186
VALUE_TYPES = P.VALUE_TYPES
CLOCK_GRAPHICS, CLOCK_SM, CLOCK_MEM = 0, 1, 2      # nvmlClockType_t


class NvmlError(Exception):
    """An NVML call that did not return NVML_SUCCESS, or a value of a type not read."""


class Card(P.Nvml):
    """Device 0. `lib` is the loaded library; the tests pass a fake one."""

    def __init__(self, lib=None):
        self.nv = lib if lib is not None else ctypes.CDLL("libnvidia-ml.so.1")
        self.ok(self.nv.nvmlInit_v2(), "nvmlInit_v2")
        self.h = ctypes.c_void_p()
        self.ok(self.nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.h)), "handle")
        self._e, self._u = ctypes.c_ulonglong(), ctypes.c_uint()

    def ok(self, rc, what):
        if rc != 0:
            try:
                self.nv.nvmlErrorString.restype = ctypes.c_char_p
                msg = self.nv.nvmlErrorString(rc).decode()
            except Exception:  # noqa: BLE001 - the code is what matters
                msg = "no error string"
            raise NvmlError(f"{what}: NVML error {rc}, {msg}")

    def field(self):
        """(mW, NVML's timestamp of the query in microseconds). The valueType is checked first: a
        type that is not one of nvml.h's integer types is an NvmlError."""
        fv = P.FieldValue(fieldId=FIELD_POWER_INSTANT)
        self.ok(self.nv.nvmlDeviceGetFieldValues(self.h, 1, ctypes.byref(fv)), "field values")
        self.ok(fv.nvmlReturn, "field 186")
        if fv.valueType not in VALUE_TYPES:
            raise NvmlError(f"field 186: valueType {fv.valueType}, not an integer type nvml.h lists")
        return P.field_value(fv.valueType, fv.value), fv.timestamp

    def limit_mw(self):
        """The limit set (`power.limit`), in mW."""
        return self.uint("nvmlDeviceGetPowerManagementLimit")

    def gr_mhz(self):
        return self.uint("nvmlDeviceGetClockInfo", CLOCK_GRAPHICS)

    def sm_mhz(self):
        return self.uint("nvmlDeviceGetClockInfo", CLOCK_SM)

    def mem_mhz(self):
        return self.uint("nvmlDeviceGetClockInfo", CLOCK_MEM)

    def fan_pct(self):
        return self.uint("nvmlDeviceGetFanSpeed")

    def close(self):
        try:
            self.nv.nvmlShutdown()
        except Exception:  # noqa: BLE001 - nothing is left to read
            pass


def open_card():
    """(Card, None), or (None, why) when NVML cannot be loaded or initialised."""
    try:
        return Card(), None
    except (NvmlError, OSError) as e:
        return None, f"{type(e).__name__}: {e}"
