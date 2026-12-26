"""A fake card for Phase K's tests: bench/k_nvml.py's interface over files in a state
directory, which the fake nvidia-smi and sudo of tests.test_phase_k read and write
too. Nothing here touches the card, NVML, sudo or nvidia-smi.

As a module it stands in for bench/k_nvml.py (`Card`, `NvmlError`, `open_card`):
tests.test_phase_k copies it over bench/k_nvml.py in a copy of the repository, its
state directory written in for @STATE@, or reads FAKE_CARD_STATE. As a script:

    python3 tests/fake_k_card.py set W         the limit set (sudo nvidia-smi -pl W)
    python3 tests/fake_k_card.py enforced      the enforced limit, read once, in W
    python3 tests/fake_k_card.py sampler ARGS  bench/k_sampler.py on this card
    python3 tests/fake_k_card.py power ARGS    bench/k_power.py on this card

The state, each a file in the state directory, absent for the default:

    power_limit      the limit set, W (420.00)
    enforced         the enforced limit, W; it takes power_limit after `lag_left` more reads
    lag              the reads each change of the limit lags by (0)
    never_<W>        the enforced limit never follows a change to W
    smi_off_<W>      nvidia-smi's enforced.power.limit reads 5 W high at W
    pl_off_<W>       nvidia-smi's power.limit reads 5 W high at W
    nvml_off_<W>     NVML's enforced limit reads 5 W high at W
    nvml_fail        every NVML call fails; nvml_fail_<what> one reading (field, energy,
                     enforced, state); nvml_init_fails: NVML cannot be loaded
    field_type       field 186's valueType (1, unsigned int); 0 is a double
    temps            `steady` (70 C), `rising` (3 C a second) or a number
    pstate           the P-state (8)
    reasons          the clock event reasons (0x4)
    watts            the board's draw (300)
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALUE_TYPES = {1, 2, 3, 4, 5, 6}


class NvmlError(Exception):
    pass


def state() -> Path:
    return Path(os.environ.get("FAKE_CARD_STATE") or "@STATE@")


def _get(name: str, default: str) -> str:
    try:
        return (state() / name).read_text().strip() or default
    except OSError:
        return default


def _put(name: str, value) -> None:
    """The file written whole: into a file of its own, then renamed over the old one. The sampler,
    bench/k_power.py and the fake nvidia-smi read these files while another of them writes one, and a
    write in place leaves the file empty for a moment, which a reader takes for the default."""
    f = state() / name
    tmp = f.with_name(f".{name}.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(f"{value}\n")
    os.replace(tmp, f)


# how deep this thread is in _locked(): another thread's hold is not this thread's, and takes the lock itself
_held = threading.local()


@contextlib.contextmanager
def _locked():
    """The card's read-modify-write steps, one at a time, across processes and the threads of one: two
    readings of the enforced limit at once would each decide from the same files, and the later write would
    undo the earlier one. Taken again inside itself, in the same thread, it is already held; another thread
    opens the lock file anew, and flock, held per open file, makes it wait."""
    depth = getattr(_held, "depth", 0)
    if depth:
        _held.depth = depth + 1
        try:
            yield
        finally:
            _held.depth -= 1
        return
    with open(state() / ".lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        _held.depth = 1
        try:
            yield
        finally:
            _held.depth = 0
            fcntl.flock(f, fcntl.LOCK_UN)


def limits() -> str:
    """The limit set and the enforced one, read together under the card's lock, as the fake nvidia-smi
    prints them side by side: never a limit from before a set beside an enforced one from after it."""
    with _locked():
        pl = _get("power_limit", "420.00")
        return f"{pl} {enforced_w():.2f}"


def set_limit(w: int) -> None:
    with _locked():
        _put("power_limit", f"{w:.2f}")
        _put("lag_left", int(_get("lag", "0")))


def enforced_w() -> float:
    """The enforced limit, read once: the old value while `lag_left` reads remain, then the set one."""
    with _locked():
        want = float(_get("power_limit", "420.00"))
        cur = float(_get("enforced", str(want)))
        left = int(_get("lag_left", "0"))
        if (state() / f"never_{round(want)}").exists():
            pass
        elif left > 0:
            _put("lag_left", left - 1)
        else:
            cur = want
        _put("enforced", f"{cur:.2f}")
        return cur


class Card:
    def __init__(self):
        if (state() / "nvml_init_fails").exists():
            raise NvmlError("nvmlInit_v2: NVML error 9, driver not loaded")

    def fail(self, what: str) -> None:
        if (state() / "nvml_fail").exists() or (state() / f"nvml_fail_{what}").exists():
            raise NvmlError(f"{what}: NVML error 999, fake")

    def field(self):
        self.fail("field")
        if int(_get("field_type", "1")) not in VALUE_TYPES:
            raise NvmlError(f"field 186: valueType {_get('field_type', '1')}, not an integer type nvml.h lists")
        w = float(_get("watts", "300"))
        # the value changes every 0.5 s, as field 186 does on this card
        return int(w * 1000) + (1000 if int(time.monotonic() * 2) % 2 else 0), int(time.time() * 1e6)

    def energy_mj(self):
        self.fail("energy")
        return int(time.monotonic() * float(_get("watts", "300")) * 1000)

    def enforced_mw(self):
        self.fail("enforced")
        w = enforced_w()
        return int((w + (5 if (state() / f"nvml_off_{round(w)}").exists() else 0)) * 1000)

    def limit_mw(self):
        self.fail("state")
        return int(float(_get("power_limit", "420.00")) * 1000)

    def temp_c(self):
        self.fail("state")
        t = _get("temps", "steady")
        if t == "steady":
            return 70
        if t == "rising":
            return 40 + int(time.monotonic() * 3) % 50
        return int(t)

    def gr_mhz(self):
        self.fail("state")
        return 1800

    def sm_mhz(self):
        self.fail("state")
        return 1800

    def mem_mhz(self):
        self.fail("state")
        return 9501

    def fan_pct(self):
        self.fail("state")
        return 60

    def pstate(self):
        self.fail("state")
        return int(_get("pstate", "8"))

    def reasons(self):
        self.fail("state")
        return int(_get("reasons", "4"), 0)

    def mem_used_mib(self):
        self.fail("state")
        return 5

    def processes(self):
        return 0

    def limits_mw(self):
        return 420000, 100000, 450000

    def identity(self):
        return {"card": "fake", "uuid": "GPU-fake", "vbios": "0", "driver": "0", "nvml": "0"}

    def close(self):
        pass


def open_card():
    try:
        return Card(), None
    except NvmlError as e:
        return None, f"NvmlError: {e}"


def main(argv: list[str]) -> int:
    if argv[:1] == ["set"] and len(argv) == 2:
        set_limit(int(argv[1]))
        return 0
    if argv == ["enforced"]:
        print(f"{enforced_w():.2f}")
        return 0
    if argv == ["limits"]:
        print(limits())
        return 0
    if argv[:1] == ["power"]:
        sys.modules["k_nvml"] = sys.modules[__name__]
        sys.path.insert(0, str(ROOT / "bench"))
        import k_power
        return k_power.main(argv[1:])
    if argv[:1] == ["sampler"]:
        sys.modules["k_nvml"] = sys.modules[__name__]
        sys.path.insert(0, str(ROOT / "bench"))
        import k_sampler
        return k_sampler.main(argv[1:])
    print("usage: fake_k_card.py set W | enforced | sampler ARGS | power ARGS", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
