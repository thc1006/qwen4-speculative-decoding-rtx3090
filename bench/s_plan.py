"""Phase S's plan as bench/run_d.sh reads it: the arms, the seed, the sub-blocks, the model file, the load
pilot's prompts and the harness's constants, imported from analysis/s_predictions.py and Phase R's, Phase P's
and Phase N's modules, never typed here.

    python3 bench/s_plan.py blocks
        one line a sub-block, `N ARM,ARM,ARM,ARM`, in run order (24 lines), after checking that each
        condition's square drawn with the registered seed is balanced (in its rows, four at one request
        in flight and eight at two and four, each of its four arms takes each position, and each ordered
        pair of them is adjacent, once a square), that super-block s holds c2's and c4's sub-block s and
        sub-block s // 2 of on where s is even and of off where s is odd, the three in (that one, c2,
        c4) rotated left by s mod 3, and that the run order is the table under "## Schedule" in
        analysis/s_predictions_output.md, row for row
    python3 bench/s_plan.py constants
        `NAME=VALUE` lines for the driver, unchecked (`blocks` and `files` are the checks): the names
        bench/p_plan.py prints, BLOCKS the runner's repeats (the super-blocks), the load pilot's three
        acceptance floors, FLOOR1, FLOOR2 and FLOOR3 by depth, and the run's prompt file, PROMPTS and
        PROMPTS_SHA
    python3 bench/s_plan.py files
        `MODEL PATH SHA256 BYTES` lines, bench/n_plan.py's `files` form, for the new file's two splits
        (`qwen4`, `qwen4-second`): bench/r_plan.py's rows of it, which Phase R's section registers;
        refused unless Phase S's section names that repository, directory and revision, and that build
    python3 bench/s_plan.py pilot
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
import s_predictions as S  # noqa: E402

R, NP, PP = S.R, S.NP, S.PP
RUN = "s1"
PREREG = ROOT / NP.PREREG
OUTPUT = ROOT / "analysis" / "s_predictions_output.md"
HEADING = "Phase S:"
SCHEDULE_HEAD = "| super-block | condition | sub-block | arms, in order |"
MODELS = ("qwen4", "qwen4-second")                  # the new file's two splits, of Phase R's four
# Phase S's section, its lines joined: the model's sentence and the build's
MODEL_SENTENCE = re.compile(
    r"The model is the new file of `([^`]+)` \(`([^`]+)/`, revision ([0-9a-f]{40})\) alone, its splits checked "
    r"against the sha256 and sizes Phase R registered\.")
BUILD_SENTENCE = re.compile(r"As Phase R's: upstream llama\.cpp at ([0-9a-f]{40}) with its build record and checks")
Refused = RPL.Refused


# ---------------------------------------------------------------- the sub-blocks ----
def table(text: str, head: str) -> list[list[str]]:
    """The cells of the planning output's one table headed `head`, row for row."""
    lines = text.splitlines()
    if lines.count(head) != 1:
        raise Refused(f"{OUTPUT.name} has {lines.count(head)} tables headed {head!r}, not one")
    out = []
    for line in lines[lines.index(head) + 2:]:
        if not line.startswith("|"):
            break
        out.append([x.strip() for x in line.strip("|").split("|")])
    return out


def schedule_rows(sched: list[dict]) -> list[list[str]]:
    return [[str(x["super"]), x["cond"], str(x["sub"]), ", ".join(x["arms"])] for x in sched]


def balance_problems(squares: dict) -> list[str]:
    """Where a condition's squares are not its rows of its four arms, or are not balanced."""
    bad = []
    for c in S.CONDITIONS:
        names = sorted(S.arm(d, c) for d in S.KEYS)
        rows = squares[c]
        if len(rows) != S.SUB_BLOCKS[c] or any(sorted(r) != names for r in rows):
            bad.append(f"{c}'s square is not {S.SUB_BLOCKS[c]} rows of its {len(names)} arms each once")
            continue
        got, k = R.balance(rows), S.SQUARES[c]
        if got != {"positions": [k], "pairs": [k], "n_pairs": len(names) * (len(names) - 1)}:
            bad.append(f"{c}'s square is not balanced: an arm takes a position {got['positions']} times and an "
                       f"ordered pair is adjacent {got['pairs']} times, not {k}")
    return bad


def rotation_problems(sched: list[dict], squares: dict) -> list[str]:
    """Where the run order is not the registered one: super-block s holds c2's and c4's sub-block s and sub-block
    s // 2 of on where s is even and of off where s is odd, the three in (that one, c2, c4) rotated left by
    s mod 3; a condition's sub-block k is its square's row k, and each sub-block records the arm that ran before
    its first and that arm's condition."""
    want, before = [], (None, None)
    for s in range(S.SUPER_BLOCKS):
        three = [(S.ONE_IN_FLIGHT[s % 2], s // 2), ("c2", s), ("c4", s)]
        for cond, k in three[s % 3:] + three[:s % 3]:
            row = squares[cond][k]
            want.append((s, cond, k, row, *before))
            before = (row[-1], cond)
    got = [(x["super"], x["cond"], x["sub"], x["arms"], x["after"], x["after_cond"]) for x in sched]
    if got != want:
        k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        return [f"the run order is not the super-blocks of the squares' rows: it differs from sub-block {k + 1}"]
    return []


def blocks() -> list[list[str]]:
    """The registered sub-blocks in run order, checked: balanced, rotated, and the planning output's."""
    squares = S.squares()
    bad = balance_problems(squares)
    if bad:
        raise Refused("; ".join(bad))
    # the schedule is read off the squares' rows, so only from squares that have them all
    sched = S.schedule()
    bad = rotation_problems(sched, squares)
    if bad:
        raise Refused("; ".join(bad))
    got, want = table(OUTPUT.read_text(encoding="utf-8"), SCHEDULE_HEAD), schedule_rows(sched)
    if got != want:
        k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        raise Refused(f"the run order drawn with seed {S.SEED}: {OUTPUT.name}'s table differs from row {k + 1} on")
    return [x["arms"] for x in sched]


# ---------------------------------------------------------------- the constants ----
def floors() -> dict:
    """{depth: the load pilot's acceptance floor as the section prints it}, by analysis/s_predictions.py's `floors`
    from the records it reads."""
    f = S.floors(S.records())
    return {d: f"{f[d]:.3f}" for d in S.DEPTHS}


def constants() -> dict:
    f = floors()
    return {"SEED": S.SEED, "ARMS": ",".join(S.ARMS), "BLOCKS": S.SUPER_BLOCKS, "BIN_SUFFIX": "-" + NP.BUILD_TAG,
            "MODEL_SUFFIX": NP.SUFFIX4, "THINK0": S.SUFFIX["off"], "CTX": PP.CTX, "CAP": NP.CAP, "HANG_S": PP.HANG_S,
            "PILOT_PROMPTS": PP.PILOT_PROMPTS, "PILOT_LONG": PP.PILOT_LONG, "BUILD_COMMIT": NP.BUILD_COMMIT,
            "BUILD_RECORD": NP.BUILD_RECORD, "FLOOR1": f[1], "FLOOR2": f[2], "FLOOR3": f[3],
            "PROMPTS": S.PROMPTS, "PROMPTS_SHA": S.PROMPTS_SHA}


# ---------------------------------------------------------------- the files ----
def section_problem(text: str) -> None:
    """Refused unless Phase S's section's sentences name Phase R's new file and Phase N's build."""
    new = RPL.said(text)
    sec = RPL.section(text, HEADING)
    got = RPL.once(MODEL_SENTENCE, sec, "Phase S's sentence naming the model file")
    want = (new["repo"], new["new"]["dir"], new["new"]["revision"])
    if got != want:
        raise Refused(f"Phase S's section names the model file {got}, Phase R's the new file {want}")
    commit = RPL.once(BUILD_SENTENCE, sec, "Phase S's sentence naming the build")
    if commit != NP.BUILD_COMMIT:
        raise Refused(f"Phase S's section names the build {commit}, not Phase N's {NP.BUILD_COMMIT}")


def files(text: str | None = None) -> list[tuple[str, str, str, int]]:
    """The new file's two splits: bench/r_plan.py's rows of it, held as it holds them, and Phase S's section's
    sentences naming that file and that build."""
    text = text if text is not None else PREREG.read_text(encoding="utf-8")
    rows = RPL.files(text)
    section_problem(text)
    return [r for r in rows if r[0] in MODELS]


def model_path(text: str | None = None) -> str:
    """The new file's first split, relative to the repository: what every arm loads. Phase S's section's
    sentences checked; the file's sha256 and size and the build's record are `files`'."""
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
    print("usage: s_plan.py blocks | constants | files | pilot", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
