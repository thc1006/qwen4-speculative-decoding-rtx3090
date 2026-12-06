"""Phase E's positive control, run on logs where p_min was 0: the known negative.

    python3 analysis/e_known_negative.py results/a_<stamp> results/a2_<stamp> results/d1_<stamp>

The MTP server log prints, after each request, cumulative counts:
`statistics draft-mtp: #calls(b,g,a) = ... #gen drafts = ... #gen tokens = ...`.
For each untruncated MTP log under the given run directories (one request at a
time; logs of arms with requests in flight are skipped, `-c<N>` in the name),
this takes every two consecutive requests, the unit `bench/e_control.py`
checks, warm-up included, and prints per depth: the number of logs, the pairs
in which draft calls differ from generated drafts, and the largest amount by
which the drafts' mean length falls short of the depth.
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

STATS = re.compile(r"statistics +draft-mtp: #calls\(b,g,a\) = +\d+ +(\d+) +\d+, #gen drafts = +(\d+), "
                   r"#acc drafts = +\d+, #gen tokens = +(\d+)")
PARAMS = re.compile(r"n_max=(\d+), n_min=\d+, p_min=([0-9.]+)")


def scan(path: Path) -> tuple[int, int, float] | None:
    """(depth, pairs with calls != drafts, largest shortfall), or None if not an untruncated MTP log."""
    text = path.read_text(encoding="utf-8", errors="replace")
    m = PARAMS.search(text)
    rows = [tuple(map(int, r)) for r in STATS.findall(text)]
    if not m or not rows or float(m.group(2)) != 0:
        return None
    n = int(m.group(1))
    rows = [(0, 0, 0)] + rows
    unequal, worst = 0, 0.0
    for a, b in zip(rows, rows[2:]):
        calls, drafts, tokens = (b[k] - a[k] for k in range(3))
        unequal += calls != drafts
        if drafts:
            worst = max(worst, n - tokens / drafts)
    return n, unequal, worst


def main(dirs: list[str]) -> int:
    by = collections.defaultdict(list)
    for d in dirs:
        for f in sorted(Path(d).glob("**/server_logs/*.log")):
            if re.search(r"-c\d+", f.name):
                continue
            r = scan(f)
            if r:
                by[r[0]].append(r[1:])
    print("| depth | logs | pairs with draft calls != generated drafts | largest shortfall of mean draft length |")
    print("|---|---|---|---|")
    for n, v in sorted(by.items()):
        print(f"| {n} | {len(v)} | {sum(x[0] for x in v)} | {max(x[1] for x in v):.4f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
