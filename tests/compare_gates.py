"""Compare the serial run's and run_parallel.py's outcome of each test (QWEN4_TEST_RESULTS of each).

    python3 tests/compare_gates.py SERIAL.json PARALLEL.json

A test that passes in its class's own process (run_parallel.py) and fails in the serial run is a victim of
another test's state; one that fails alone and passes in the serial run is brittle, passing only on state
another test left. A test one run has and the other does not is named too. Any disagreement exits 1."""
from __future__ import annotations

import json
import sys
from pathlib import Path

BAD = ("fail", "error", "not run")


def disagreements(serial: dict[str, str], isolated: dict[str, str]) -> list[str]:
    out = []
    for tid in sorted(set(serial) | set(isolated)):
        s, i = serial.get(tid), isolated.get(tid)
        if s == i:
            continue
        if s is None or i is None:
            out.append(f"only in the {'parallel' if s is None else 'serial'} run: {tid} ({s or i})")
        elif s in BAD and i not in BAD:
            out.append(f"victim: {tid} ({s} serially, {i} in its class's process)")
        elif i in BAD and s not in BAD:
            out.append(f"brittle: {tid} ({s} serially, {i} in its class's process)")
        else:
            out.append(f"differs: {tid} ({s} serially, {i} in its class's process)")
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    serial, isolated = (json.loads(Path(a).read_text())["results"] for a in argv)
    out = disagreements(serial, isolated)
    for line in out:
        print(line)
    print(f"{len(set(serial) | set(isolated))} tests, {len(out)} disagreements")
    return 1 if out else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
