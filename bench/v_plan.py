"""Phase V's plan as bench/run_d.sh reads it: the arms, the seed, the sub-blocks, the model file, the load
pilot's prompts and the harness's constants, imported from analysis/v_predictions.py and the modules it builds on,
never typed here.

    python3 bench/v_plan.py blocks
        one line a sub-block, `N ARM,ARM[,ARM,ARM]`, in run order (40 lines), after checking that each
        condition's two squares drawn with the registered seed are balanced (in its eight rows each of its
        four arms takes each position, and each ordered pair of them is adjacent, twice), that each of the
        control's two names is first in two of its four sub-blocks, that super-block s holds the control's
        sub-block s // 2 (thinking on where s is even, off where it is odd) and then the four conditions'
        sub-block s rotated left by s mod 4, and that the run order is the table under "## Schedule" in
        analysis/v_predictions_output.md, row for row
    python3 bench/v_plan.py constants
        `NAME=VALUE` lines for the driver, unchecked (`blocks` and `files` are the checks): the names
        bench/s_plan.py prints, BLOCKS the super-blocks, and ARMS all twenty
    python3 bench/v_plan.py files
        `MODEL PATH SHA256 BYTES` lines for the new file's two splits, as bench/s_plan.py's `files`;
        refused unless Phase V's section names that repository, directory and revision, and that build
    python3 bench/v_plan.py pilot
        the load pilot's further prompts, comma-separated: bench/r_plan.py's, those Phase P's pilot sent

Exits 1 with `REFUSED: ...` when any check fails.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import n_builds as NB  # noqa: E402
import r_plan as RPL  # noqa: E402
import s_plan as SPL  # noqa: E402
import v_predictions as V  # noqa: E402

R, NP, PP = V.R, V.NP, V.PP
RUN = "v1"
PREREG = ROOT / NP.PREREG
OUTPUT = ROOT / "analysis" / "v_predictions_output.md"
HEADING = "Phase V:"
RUN_ARMS = V.ARMS + V.AA_ARMS
BUILD_SENTENCE = re.compile(r"As Phase S's for requests in flight: upstream llama\.cpp at ([0-9a-f]{40}) with its "
                            r"build record and checks")
Refused = RPL.Refused


# ---------------------------------------------------------------- the sub-blocks ----
def balance_problems(squares: dict) -> list[str]:
    """Where a condition's squares are not its rows of its four arms, or are not balanced."""
    bad = []
    for c in V.CONDITIONS:
        names = sorted(V.arm(d, c) for d in V.KEYS)
        rows = squares[c]
        if len(rows) != V.SUB_BLOCKS or any(sorted(r) != names for r in rows):
            bad.append(f"{c}'s square is not {V.SUB_BLOCKS} rows of its {len(names)} arms each once")
            continue
        got, k = R.balance(rows), V.SQUARES
        if got != {"positions": [k], "pairs": [k], "n_pairs": len(names) * (len(names) - 1)}:
            bad.append(f"{c}'s square is not balanced: an arm takes a position {got['positions']} times and an "
                       f"ordered pair is adjacent {got['pairs']} times, not {k}")
    return bad


def control_problems(orders: dict) -> list[str]:
    """Where a control's sub-blocks are not its two names, each first in half of them."""
    bad = []
    for c in V.AA_CONDITIONS:
        pair = sorted(V.aa_arm(c, k) for k in (1, 2))
        rows = orders[c]
        if (len(rows) != V.AA_SUB_BLOCKS or any(sorted(r) != pair for r in rows)
                or sum(r[0] == pair[0] for r in rows) * 2 != V.AA_SUB_BLOCKS):
            bad.append(f"{c}'s sub-blocks are not its two names, each first in half of them")
    return bad


def rotation_problems(sched: list[dict], squares: dict, orders: dict) -> list[str]:
    """Where the run order is not the registered one: super-block s holds the control's sub-block s // 2, thinking on
    where s is even and off where it is odd, then the four conditions' sub-block s rotated left by s mod 4; a
    condition's sub-block k is its squares' row k, and each sub-block records the arm that ran before its first
    and that arm's condition."""
    want, before = [], (None, None)
    for s in range(V.SUB_BLOCKS):
        aa = V.AA_CONDITIONS[s % 2]
        four = [(c, s, squares[c][s]) for c in V.CONDITIONS]
        for cond, k, row in [(aa, s // 2, orders[aa][s // 2])] + four[s % 4:] + four[:s % 4]:
            want.append((s, cond, k, row, *before))
            before = (row[-1], cond)
    got = [(x["super"], x["cond"], x["sub"], x["arms"], x["after"], x["after_cond"]) for x in sched]
    if got != want:
        k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        return [f"the run order is not the super-blocks of the control's and the squares' rows: it differs from "
                f"sub-block {k + 1}"]
    return []


def blocks() -> list[list[str]]:
    """The registered sub-blocks in run order, checked: balanced, the control's names alternated, rotated, and the
    planning output's."""
    squares = V.squares()
    orders = {c: V.aa_orders(c) for c in V.AA_CONDITIONS}
    bad = balance_problems(squares) + control_problems(orders)
    if bad:
        raise Refused("; ".join(bad))
    sched = V.schedule()
    bad = rotation_problems(sched, squares, orders)
    if bad:
        raise Refused("; ".join(bad))
    got = SPL.table(OUTPUT.read_text(encoding="utf-8"), SPL.SCHEDULE_HEAD)
    want = SPL.schedule_rows(sched)
    if got != want:
        k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        raise Refused(f"the run order drawn with seed {V.SEED}: {OUTPUT.name}'s table differs from row {k + 1} on")
    return [x["arms"] for x in sched]


# ---------------------------------------------------------------- the constants ----
def floors() -> dict:
    """{depth: the load pilot's acceptance floor as the section prints it}, by analysis/v_predictions.py's
    `floors`, which are Phase S's from the records it reads."""
    f = V.floors()
    return {d: f"{f[d]:.3f}" for d in V.DEPTHS}


def constants() -> dict:
    f = floors()
    return {"SEED": V.SEED, "ARMS": ",".join(RUN_ARMS), "BLOCKS": V.SUB_BLOCKS, "BIN_SUFFIX": "-" + NP.BUILD_TAG,
            "MODEL_SUFFIX": NP.SUFFIX4, "THINK0": PP.THINK_OFF, "CTX": PP.CTX, "CAP": NP.CAP, "HANG_S": PP.HANG_S,
            "PILOT_PROMPTS": PP.PILOT_PROMPTS, "PILOT_LONG": PP.PILOT_LONG, "BUILD_COMMIT": NP.BUILD_COMMIT,
            "BUILD_RECORD": NP.BUILD_RECORD, "FLOOR1": f[1], "FLOOR2": f[2], "FLOOR3": f[3],
            "PROMPTS": V.PROMPTS, "PROMPTS_SHA": V.PROMPTS_SHA}


# ---------------------------------------------------------------- the files ----
def section_problem(text: str) -> None:
    """Refused unless Phase V's section's sentences name Phase R's new file and Phase N's build."""
    new = RPL.said(text)
    sec = RPL.section(text, HEADING)
    got = RPL.once(SPL.MODEL_SENTENCE, sec, "Phase V's sentence naming the model file")
    want = (new["repo"], new["new"]["dir"], new["new"]["revision"])
    if got != want:
        raise Refused(f"Phase V's section names the model file {got}, Phase R's the new file {want}")
    commit = RPL.once(BUILD_SENTENCE, sec, "Phase V's sentence naming the build")
    if commit != NP.BUILD_COMMIT:
        raise Refused(f"Phase V's section names the build {commit}, not Phase N's {NP.BUILD_COMMIT}")


def files(text: str | None = None) -> list[tuple[str, str, str, int]]:
    """The new file's two splits: bench/r_plan.py's rows of it, held as it holds them, and Phase V's section's
    sentences naming that file and that build."""
    text = text if text is not None else PREREG.read_text(encoding="utf-8")
    rows = RPL.files(text)
    section_problem(text)
    return [r for r in rows if r[0] in SPL.MODELS]


def model_path(text: str | None = None) -> str:
    """The new file's first split, relative to the repository: what every arm loads."""
    text = text if text is not None else PREREG.read_text(encoding="utf-8")
    section_problem(text)
    return RPL.model_paths(text)[1]


# ---------------------------------------------------------------- the pilot ----
def pilot() -> list[str]:
    """The load pilot's further prompts: Phase R's pilot's, held to those Phase P's pilot sent."""
    return RPL.pilot()


def main(argv: list[str]) -> int:
    try:
        if argv == ["blocks"]:
            for i, order in enumerate(blocks(), 1):
                print(f"{i} {','.join(order)}")
            return 0
        if argv == ["constants"]:
            for k, v in constants().items():
                print(f"{k}={v}")
            return 0
        if argv == ["files"]:
            for row in files():
                print(*row)
            return 0
        if argv == ["pilot"]:
            print(",".join(pilot()))
            return 0
    except (R.Refused, NB.RecordError) as e:
        raise Refused(str(e))
    print("usage: v_plan.py blocks | constants | files | pilot", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
