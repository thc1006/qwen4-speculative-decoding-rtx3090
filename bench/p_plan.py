"""Phase P's plan as bench/run_d.sh reads it: the arms, the seed, the blocks, the load pilot's
prompts and the harness's constants, imported from analysis/p_predictions.py and never typed
here (bench/P_HARNESS.md, item 1).

    python3 bench/p_plan.py blocks
        one line a block, `BLOCK ARM,ARM,...`, in run order, after checking that the square
        drawn with the registered seed is balanced (each arm once at each position, each
        ordered pair of arms adjacent once) and that it is the list of blocks in
        analysis/p_predictions_output.md, block for block
    python3 bench/p_plan.py constants
        `NAME=VALUE` lines for the driver, unchecked (`blocks` is the check): the seed, the
        arms, the blocks, the build's suffix, Qwen4's suffix, the thinking-off suffix, the
        context a slot, the cap, the hang, the pilot's counts, the build's commit and record
    python3 bench/p_plan.py pilot
        the load pilot's further prompts, comma-separated, in the prompt file's order: of the
        prompts after the first PILOT_PROMPTS, the PILOT_LONG with the longest responses in
        Phase N, read as the largest total `predicted_n` over Phase N's two Qwen4 arms and its
        six blocks (a total, so equal means tie exactly), ties broken by the file's order

Exits 1 with `REFUSED: ...` when any check fails.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import n_predictions as N  # noqa: E402
import p_predictions as P  # noqa: E402

RUN = "p1"
OUTPUT = ROOT / "analysis" / "p_predictions_output.md"
HEAD = f"## The blocks (seed {P.SEED})"
ROW = re.compile(r"^(\d+)\. (`[A-Za-z0-9_.-]+`(?:, `[A-Za-z0-9_.-]+`)*)$")


class Refused(SystemExit):
    def __init__(self, why: str):
        super().__init__(f"REFUSED: {why}")


def output_blocks(text: str) -> list[list[str]]:
    """The list of blocks in the planning output, block for block."""
    lines = text.splitlines()
    if lines.count(HEAD) != 1:
        raise Refused(f"{OUTPUT.name} has {lines.count(HEAD)} lists of blocks headed {HEAD!r}, not one")
    i = lines.index(HEAD) + 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    out = []
    while i < len(lines) and lines[i].strip():
        m = ROW.match(lines[i])
        if not m or int(m.group(1)) != len(out) + 1:
            raise Refused(f"{OUTPUT.name}: a line of the blocks' list does not read: {lines[i]!r}")
        out.append([x.strip("`") for x in m.group(2).split(", ")])
        i += 1
    return out


def blocks() -> list[list[str]]:
    """The registered square, checked: balanced, BLOCKS blocks of every arm once, the output's."""
    sched = [list(r) for r in P.schedule()]
    if len(sched) != P.BLOCKS or any(sorted(r) != sorted(P.ARMS) for r in sched):
        raise Refused(f"the square is not {P.BLOCKS} blocks of the {len(P.ARMS)} arms each once")
    bad = P.balance_problems(sched)
    if bad:
        raise Refused(f"the square drawn with seed {P.SEED} is not balanced: {'; '.join(bad[:3])}")
    if output_blocks(OUTPUT.read_text(encoding="utf-8")) != sched:
        raise Refused(f"the square drawn with seed {P.SEED} is not {OUTPUT.name}'s list of blocks")
    return sched


def constants() -> dict:
    return {"SEED": P.SEED, "ARMS": ",".join(P.ARMS), "BLOCKS": P.BLOCKS, "BIN_SUFFIX": "-" + N.BUILD_TAG,
            "MODEL_SUFFIX": N.SUFFIX4, "THINK0": P.THINK_OFF, "CTX": P.CTX, "CAP": P.CAP, "HANG_S": P.HANG_S,
            "PILOT_PROMPTS": P.PILOT_PROMPTS, "PILOT_LONG": P.PILOT_LONG, "BUILD_COMMIT": P.BUILD_COMMIT,
            "BUILD_RECORD": N.BUILD_RECORD}


def pilot(n: dict | None = None) -> list[str]:
    """The load pilot's further prompts (module docstring), in the file's order."""
    d = n if n is not None else P.load_n()
    order, rows = d["order"], d["rows"]
    rest = order[P.PILOT_PROMPTS:]
    total = {t: sum(int(rows[(a, b, t)]["predicted_n"]) for a in (P.BASE, P.MTP) for b in range(N.BLOCKS))
             for t in rest}
    ranked = sorted(rest, key=lambda t: (-total[t], order.index(t)))
    if len(ranked) < P.PILOT_LONG:
        raise Refused(f"{P.PROMPTS} has {len(ranked)} prompts after the first {P.PILOT_PROMPTS}, "
                      f"not {P.PILOT_LONG} or more")
    keep = set(ranked[:P.PILOT_LONG])
    return [t for t in order if t in keep]


def main(argv: list[str]) -> int:
    if argv == ["blocks"]:
        for i, order in enumerate(blocks(), 1):
            print(f"{i} {','.join(order)}")
        return 0
    if argv == ["constants"]:
        for k, v in constants().items():
            print(f"{k}={v}")
        return 0
    if argv == ["pilot"]:
        print(",".join(pilot()))
        return 0
    print("usage: p_plan.py blocks | constants | pilot", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
