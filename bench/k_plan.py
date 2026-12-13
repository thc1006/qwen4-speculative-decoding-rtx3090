"""Phase K's plan as bench/run_d.sh reads it: the arms, the limits, the blocks and
the harness's constants, imported from analysis/k2_predictions.py and never
typed here (bench/K_HARNESS.md, item 1).

    python3 bench/k_plan.py blocks
        one line a block, `BLOCK PASS LIMIT ARM,ARM,ARM,ARM`, in run order, after
        checking that the schedule drawn with the registered seed is balanced
        (k2_predictions' `check_schedule`), that it is the table of blocks in
        analysis/k2_predictions_output.md, row for row, and that
        analysis/d_report.py's RUNS["k1"] names the same arms and seed
    python3 bench/k_plan.py constants
        `NAME=VALUE` lines for the driver: the seed, the arms, the limits and
        the times the driver waits (the floor, P8, the sampler's silence)
    python3 bench/k_plan.py limit BLOCK
        the limit of one block

Exits 1 with `REFUSED: ...` when any check fails.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import k2_predictions as K2  # noqa: E402

RUN = "k1"
OUTPUT = ROOT / "analysis" / "k2_predictions_output.md"
ROW = re.compile(r"^\| (\d+) \| (\d+) \| (\d+) \| (`[^`]+`(?:, `[^`]+`)*) \|$")


def output_blocks(text: str) -> list[tuple[int, int, int, list[str]]]:
    """The table of blocks in the planning output: its `| block | pass | limit, W | arms in order |`
    table, row for row."""
    lines = text.splitlines()
    head = "| block | pass | limit, W | arms in order |"
    if lines.count(head) != 1:
        raise SystemExit(f"REFUSED: {OUTPUT.name} has {lines.count(head)} tables of blocks, not one")
    i = lines.index(head) + 2
    out = []
    while i < len(lines) and lines[i].startswith("| "):
        m = ROW.match(lines[i])
        if not m:
            raise SystemExit(f"REFUSED: {OUTPUT.name}: a row of the blocks' table does not read: {lines[i]!r}")
        out.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), re.findall(r"`([^`]+)`", m.group(4))))
        i += 1
    return out


def blocks() -> list[tuple[int, int, int, list[str]]]:
    """The registered schedule, checked three ways."""
    sched = [(b, p, lim, list(o)) for b, p, lim, o in K2.schedule()]
    K2.check_schedule(K2.schedule())
    listed = output_blocks(OUTPUT.read_text(encoding="utf-8"))
    if listed != sched:
        raise SystemExit(f"REFUSED: the schedule drawn with seed {K2.SEED} is not {OUTPUT.name}'s table of blocks")
    reg = D.RUNS.get(RUN) or {}
    if reg.get("seed") != K2.SEED or tuple(reg.get("arms") or ()) != K2.ARMS or reg.get("repeats") != len(sched):
        raise SystemExit(f"REFUSED: analysis/d_report.py's RUNS[{RUN!r}] is {reg!r}, not seed {K2.SEED}, the arms "
                         f"{list(K2.ARMS)} and {len(sched)} blocks")
    return sched


def constants() -> dict:
    return {"SEED": K2.SEED, "ARMS": ",".join(K2.ARMS), "BASE": K2.BASE,
            "LIMITS": ",".join(map(str, K2.LIMITS)), "REF": K2.REF,
            "FLOOR_S": K2.FLOOR_S, "P8_WAIT_S": K2.P8_WAIT_S, "STALL_S": K2.STALL_S,
            # the settling's rule as the runner takes it (BENCH_K_SETTLE): C, SPAN, CAP, the longest gap
            # the 1 s record may hold over the span, and the restarts after a crash a block allows
            "SETTLE": f"{K2.SETTLE_C},{K2.SETTLE_SPAN_S},{K2.SETTLE_CAP_S},{K2.STALL_S},{K2.SETTLE_RESTARTS}",
            "BLOCKS": len(K2.schedule())}


def main(argv: list[str]) -> int:
    if argv == ["blocks"]:
        for b, p, lim, order in blocks():
            print(f"{b} {p} {lim} {','.join(order)}")
        return 0
    if argv == ["constants"]:
        for k, v in constants().items():
            print(f"{k}={v}")
        return 0
    if len(argv) == 2 and argv[0] == "limit" and argv[1].isdigit():
        got = [lim for b, _, lim, _ in blocks() if b == int(argv[1])]
        if not got:
            print(f"REFUSED: no block {argv[1]}", file=sys.stderr)
            return 1
        print(got[0])
        return 0
    print("usage: k_plan.py blocks | constants | limit BLOCK", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
