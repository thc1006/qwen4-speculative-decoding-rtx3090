"""Phase N's plan as bench/run_d.sh reads it: the arms, the seed, the blocks, the two
files and the harness's constants, imported from analysis/n_predictions.py and
never typed here (bench/N_HARNESS.md, item 2).

    python3 bench/n_plan.py blocks
        one line a block, `BLOCK ARM,ARM,ARM,ARM,ARM,ARM`, in run order, after
        checking that the square drawn with the registered seed is balanced
        (n_predictions' `check_schedule`), that it is the table of blocks in
        analysis/n_predictions_output.md, row for row, and that
        analysis/d_report.py names the same arms, seed, build and suffixes
    python3 bench/n_plan.py constants
        `NAME=VALUE` lines for the driver, unchecked (`blocks` is the check): the seed, the arms, the build's
        suffix, the two model suffixes, the flag and value a Qwen3.6 arm runs
        without, each file's architecture (docs/weights/n_files.json), the line
        a server logs when it trims its draft vocabulary, and the cap
    python3 bench/n_plan.py files
        the two models' files as Phase N's section gives them, each form
        (`` `path`, sha256 `hex`, N bytes ``) exactly once, and Qwen4's second
        file's: `MODEL PATH SHA256 BYTES` lines; each must be the file
        docs/weights/n_files.json records

Exits 1 with `REFUSED: ...` when any check fails.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import d_report as D  # noqa: E402
import n_predictions as NP  # noqa: E402

RUN = "n1"
OUTPUT = ROOT / "analysis" / "n_predictions_output.md"
HEAD = "| block | arms in order |"
ROW = re.compile(r"^\| (\d+) \| ([A-Za-z0-9_.-]+(?:, [A-Za-z0-9_.-]+)*) \|$")
FORM = r"`({path})`, sha256 `([0-9a-f]{{64}})`, ([0-9,]+) bytes"
SECOND = r"`({path})`, whose sha256 is `([0-9a-f]{{64}})` and size ([0-9,]+) bytes"


class Refused(SystemExit):
    def __init__(self, why: str):
        super().__init__(f"REFUSED: {why}")


def output_blocks(text: str) -> list[list[str]]:
    """The table of blocks in the planning output, row for row."""
    lines = text.splitlines()
    if lines.count(HEAD) != 1:
        raise Refused(f"{OUTPUT.name} has {lines.count(HEAD)} tables of blocks, not one")
    i = lines.index(HEAD) + 2
    out = []
    while i < len(lines) and lines[i].startswith("| "):
        m = ROW.match(lines[i])
        if not m or int(m.group(1)) != len(out) + 1:
            raise Refused(f"{OUTPUT.name}: a row of the blocks' table does not read: {lines[i]!r}")
        out.append(m.group(2).split(", "))
        i += 1
    return out


def names_problems() -> list[str]:
    """Where analysis/d_report.py's names for Phase N, which it cannot import, are not n_predictions'."""
    bad = []
    reg = D.RUNS.get(RUN) or {}
    if reg.get("seed") != NP.SEED or tuple(reg.get("arms") or ()) != NP.ARMS or reg.get("repeats") != NP.BLOCKS:
        bad.append(f"analysis/d_report.py's RUNS[{RUN!r}] is {reg!r}, not seed {NP.SEED}, the arms {list(NP.ARMS)} "
                   f"and {NP.BLOCKS} blocks")
    for what, got, want in (("N_BUILD", D.N_BUILD, NP.BUILD_TAG), ("MODEL2_SUFFIX", D.MODEL2_SUFFIX, NP.SUFFIX36),
                            ("MODEL_SUFFIX", D.MODEL_SUFFIX, NP.SUFFIX4), ("MODEL2_DROP", D.MODEL2_DROP, NP.Q4_FLAG)):
        if got != want:
            bad.append(f"analysis/d_report.py's {what} is {got!r}, not analysis/n_predictions.py's {want!r}")
    return bad


def blocks() -> list[list[str]]:
    """The registered square, checked three ways."""
    sched = [list(r) for r in NP.schedule()]
    NP.check_schedule(NP.schedule())
    if len(sched) != NP.BLOCKS:
        raise Refused(f"the square has {len(sched)} blocks, not {NP.BLOCKS}")
    if output_blocks(OUTPUT.read_text(encoding="utf-8")) != sched:
        raise Refused(f"the square drawn with seed {NP.SEED} is not {OUTPUT.name}'s table of blocks")
    bad = names_problems()
    if bad:
        raise Refused("; ".join(bad))
    return sched


def constants() -> dict:
    f = NP.files()
    return {"SEED": NP.SEED, "ARMS": ",".join(NP.ARMS), "BLOCKS": NP.BLOCKS, "BIN_SUFFIX": "-" + NP.BUILD_TAG,
            "MODEL_SUFFIX": NP.SUFFIX4, "MODEL2_SUFFIX": NP.SUFFIX36, "MODEL2_DROP": " ".join(NP.Q4_FLAG),
            "MODEL_ARCH": f["qwen4"]["architecture"], "MODEL2_ARCH": f["qwen36"]["architecture"],
            "D2T_LOG": NP.D2T_LOG, "CAP": NP.CAP, "HANG_S": NP.HANG_S, "PILOT_PROMPTS": NP.PILOT_PROMPTS,
            "BUILD_COMMIT": NP.BUILD_COMMIT, "BUILD_RECORD": NP.BUILD_RECORD}


def section(text: str) -> str:
    """Phase N's section, from its `## Phase N:` heading to the next heading of its level, its lines joined."""
    m = re.search(r"^## Phase N:.*?(?=^## |\Z)", text, re.M | re.S)
    if not m:
        raise Refused("PREREGISTRATION.md has no `## Phase N:` section")
    return re.sub(r" +", " ", m.group(0).replace("\n", " "))


def files(text: str | None = None) -> list[tuple[str, str, str, int]]:
    """(model, path, sha256, bytes) for Qwen3.6's file, Qwen4's first file and its second, each read
    from the section alone and exactly once, and each the file docs/weights/n_files.json records."""
    sec = section(text if text is not None else (ROOT / NP.PREREG).read_text(encoding="utf-8"))
    rec = NP.files()
    out = []
    q4 = rec["qwen4"]["path"]
    second = q4.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
    if second == q4:
        raise Refused(f"{NP.FILES}: Qwen4's file {q4} is not the first of two")
    for model, path, form in (("qwen36", rec["qwen36"]["path"], FORM), ("qwen4", q4, FORM),
                              ("qwen4-second", second, SECOND)):
        got = re.findall(form.format(path=re.escape(path)), sec)
        if len(got) != 1:
            raise Refused(f"Phase N's section gives {path}'s path, sha256 and size {len(got)} times, not once")
        _, sha, size = got[0]
        n = int(size.replace(",", ""))
        if model in rec and (sha != rec[model]["sha256"] or n != rec[model]["bytes"]):
            raise Refused(f"Phase N's section gives {path} as sha256 {sha}, {n} bytes, not {NP.FILES}'s")
        out.append((model, path, sha, n))
    return out


def main(argv: list[str]) -> int:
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
    print("usage: n_plan.py blocks | constants | files", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
