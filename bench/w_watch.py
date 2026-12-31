#!/usr/bin/env python3
"""Phase W's watcher: Phase T's (bench/t_watch.py), with the block's two locked clocks and Phase W's stop file.

    python3 bench/w_watch.py OUT --cgroup CG --core MHZ --mem MHZ [--cpu-median C]

A sample under load at another core or memory clock than the block's counts against the clock rule: more than half of
300 or more stops the run at once, and more than 1 % of a block's voids the block (analysis/w_report.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import t_predictions as T  # noqa: E402
import t_watch  # noqa: E402
import w_predictions as W  # noqa: E402


class Checker(t_watch.Checker):
    STOP_FILE = W.STOP_FILE

    def __init__(self, cpu_median: float | None, clock: tuple[int, int]):
        super().__init__(cpu_median)
        self.clock = tuple(clock)
        self.CLOCK_WAS_NOT = f"the clocks were not {W.clock_text(self.clock)}"

    def off_clock(self, g: dict) -> bool:
        return (g["gr_mhz"], g["mem_mhz"]) != self.clock

    def end(self) -> list[str]:
        if "clock" not in self.broken and self.other_clock > W.CLOCK_SHARE * self.loaded:
            self.broken["clock"] = f"{self.CLOCK_WAS_NOT} in {self.other_clock} of {self.loaded} samples under load"
            return [self.broken["clock"]]
        return []


def check(path: Path, cpu_median: float | None, clock: tuple[int, int]) -> Checker:
    """Every rule over a whole watch.jsonl."""
    c = Checker(cpu_median, clock)
    for s in t_watch.read_samples(path)[0]:
        c.feed(s)
    c.end()
    return c


def cpu_median(path: Path, clock: tuple[int, int]) -> float:
    """The median of the other processes' cores over every window of a load pilot's watch.jsonl."""
    c = check(path, None, clock)
    if not c.cpu_windows:
        raise ValueError(f"{path}: no {T.CPU_WINDOW_S} s window")
    return t_watch.statistics.median(c.cpu_windows)


def main(argv: list[str]) -> int:
    ap = t_watch.parser()
    ap.add_argument("--core", type=int, required=True)
    ap.add_argument("--mem", type=int, required=True)
    a = ap.parse_args(argv)
    return t_watch.watch(a, Checker(a.cpu_median, (a.core, a.mem)))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
