#!/usr/bin/env python3
"""Phase T's check of the card after a crash or a hang, and before and after a run: both clock offsets 0 and both
power limits 350 W, read through NVML without root (Phase S's driver ran bench/gpu_state.sh --expect-zeroed, which
reads the offsets through an X server as root).

    python3 bench/t_gate.py            prints the card's state; exit 1 unless it is the registered one

Python 3 standard library and libnvidia-ml.so.1 only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import t_predictions as T  # noqa: E402
import t_watch  # noqa: E402


def state(card) -> dict:
    core, mem = card.offsets()
    k = card.k
    return {"graphics_clock_offset": core, "memory_clock_offset": mem, "power_limit_w": k.limit_mw() / 1000,
            "enforced_power_limit_w": k.enforced_mw() / 1000, "max_graphics_mhz": k.uint("nvmlDeviceGetMaxClockInfo", 0),
            "max_memory_mhz": k.uint("nvmlDeviceGetMaxClockInfo", 2)}


def problems(s: dict) -> list[str]:
    want = {"graphics_clock_offset": 0, "memory_clock_offset": 0, "power_limit_w": T.POWER_LIMIT_W,
            "enforced_power_limit_w": T.POWER_LIMIT_W}
    return [f"{k}={s[k]:g} (want {v})" for k, v in want.items() if s[k] != v]


def recorded_ok(text: str, driver: str = "") -> bool:
    """Whether a card state bench/t_run.py wrote (env.txt's `card:` line, gpu_state_after.txt) is the registered one:
    an RTX 3090 at offsets 0 and 350 W, set, enforced and default, on the registered driver (`driver`: another phase's, in
    place of Phase T's)."""
    try:
        s = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(s, dict) and (s.get("graphics_clock_offset"), s.get("memory_clock_offset"),
                                    s.get("power_limit_w"), s.get("enforced_power_limit_w"),
                                    s.get("default_limit_w"), s.get("card"), s.get("driver")) == (
        0, 0, T.POWER_LIMIT_W, T.POWER_LIMIT_W, T.POWER_LIMIT_W, "NVIDIA GeForce RTX 3090", driver or T.DRIVER)


def main(argv: list[str]) -> int:
    if argv:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        s = state(t_watch.Card())
    except Exception as e:  # noqa: BLE001 - any failure to read the card fails the check
        print(f"not as expected: the card could not be read: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    for k, v in s.items():
        print(f"{k}={v:g}")
    bad = problems(s)
    if bad:
        print(f"not as expected: {'; '.join(bad)}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
