"""Phase R's plan as bench/run_d.sh reads it: the arms, the seed, the sub-blocks, the model files, the load
pilot's prompts and the harness's constants, imported from analysis/r_predictions.py and Phase P's and
Phase N's modules, never typed here.

    python3 bench/r_plan.py blocks
        one line a sub-block, `N ARM,ARM,ARM,ARM`, in run order (24 lines), after checking that each
        condition's square drawn with the registered seed is balanced (in its eight rows each of its
        four arms takes each position twice and each ordered pair of them is adjacent twice), that
        super-block s holds one sub-block of each condition, in (off, c2, c4) rotated left by s mod 3,
        the condition's row s, and that the squares and the run order, the arm before each sub-block's
        first among them, are the two tables under "## Schedule" in analysis/r_predictions_output.md,
        row for row
    python3 bench/r_plan.py constants
        `NAME=VALUE` lines for the driver, unchecked (`blocks` and `files` are the checks): the names
        bench/p_plan.py prints, BLOCKS the runner's repeats (the sub-blocks of each condition), and the
        load pilot's three acceptance floors, FLOOR_OLD1, FLOOR_NEW1 and FLOOR_NEW2
    python3 bench/r_plan.py files
        `MODEL PATH SHA256 BYTES` lines, bench/n_plan.py's `files` form, for the old file's two splits
        (`qwen4-old`, `qwen4-old-second`) and the new one's (`qwen4`, `qwen4-second`), as Phase R's
        section gives them in its one sentence naming the two files; refused unless "Host and build"
        gives the old file's revision and both splits' sizes and sha256, docs/weights/n_files.json the
        new file, and Phase N's section registers the build record Phase R's section names
    python3 bench/r_plan.py pilot
        the load pilot's further prompts, comma-separated, in the prompt file's order: bench/p_plan.py's,
        refused unless they are those Phase P's pilot sent, as its env.txt names them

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
import p_plan as PPL  # noqa: E402
import r_predictions as R  # noqa: E402

NP, PP = R.NP, R.PP
RUN = "r1"
PREREG = ROOT / NP.PREREG
OUTPUT = ROOT / "analysis" / "r_predictions_output.md"
SQUARES_HEAD = "| condition | row | arms, in order |"
SCHEDULE_HEAD = "| super-block | condition | sub-block | arms, in order | the arm before its first |"
SENT = f"{R.PILOT_P}/env.txt"          # Phase P's load pilot, whose env.txt names the prompts it sent
SENT_LINE = re.compile(r"^Phase P pilot's further prompts: (\S+)$", re.M)
# Phase R's section, its lines joined: the two files' sentence and the build's
FILE_SENTENCE = re.compile(
    r"Two files of `([^`]+)`, each in two splits: the old one \(`([^`]+)/`, revision ([0-9a-f]{40}), first split "
    r"sha256 `([0-9a-f]{64})`, ([0-9,]+) bytes\) and the new one \(`([^`]+)/`, revision ([0-9a-f]{40}), first split "
    r"sha256 `([0-9a-f]{64})`, ([0-9,]+) bytes\), with one second split, sha256 `([0-9a-f]{64})`, ([0-9,]+) bytes\.")
BUILD_SENTENCE = re.compile(
    r"Upstream llama\.cpp at ([0-9a-f]{40}), Phase N's, with its build record `([^`]+)` \(sha256 `([0-9a-f]{64})`\)")
# "Host and build", its lines joined: the old file's repository and revision, and its two splits
WEIGHTS = re.compile(r"Weights: `([^`]+)` at revision `([0-9a-f]{40})`")
SPLIT = re.compile(r"`-0000([12])-of-00002\.gguf` ([0-9,]+) bytes, `([0-9a-f]{64})`")


class Refused(SystemExit):
    def __init__(self, why: str):
        super().__init__(f"REFUSED: {why}")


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


def same_rows(what: str, got: list[list[str]], want: list[list[str]]) -> None:
    """The output's rows `got` are the registered code's `want`."""
    if got != want:
        k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        raise Refused(f"{what} drawn with seed {R.SEED}: {OUTPUT.name}'s table differs from row {k + 1} on")


def square_rows(squares: dict) -> list[list[str]]:
    out = []
    for c in R.CONDITIONS:
        key = {R.arm(k, c): k for k in R.KEYS}
        out += [[c, str(n), ", ".join(key[a] for a in row)] for n, row in enumerate(squares[c])]
    return out


def schedule_rows(sched: list[dict]) -> list[list[str]]:
    return [[str(x["super"]), x["cond"], str(x["sub"]), ", ".join(x["arms"]), x["after"] or "-"] for x in sched]


def balance_problems(squares: dict) -> list[str]:
    """Where a condition's square is not eight rows of its four arms, or is not balanced."""
    bad = []
    for c in R.CONDITIONS:
        names = sorted(R.arm(k, c) for k in R.KEYS)
        rows = squares[c]
        if len(rows) != R.SUB_BLOCKS or any(sorted(r) != names for r in rows):
            bad.append(f"{c}'s square is not {R.SUB_BLOCKS} rows of its {len(names)} arms each once")
            continue
        got = R.balance(rows)
        if got != {"positions": [R.PASSES], "pairs": [R.PASSES], "n_pairs": len(names) * (len(names) - 1)}:
            bad.append(f"{c}'s square is not balanced: an arm takes a position {got['positions']} times and an "
                       f"ordered pair is adjacent {got['pairs']} times, not {R.PASSES}")
    return bad


def rotation_problems(sched: list[dict], squares: dict) -> list[str]:
    """Where the run order is not the registered one: super-block s holds one sub-block of each condition, in
    (off, c2, c4) rotated left by s mod 3, a condition's sub-block s is its square's row s, and each sub-block
    records the arm that ran before its first and that arm's condition."""
    c = R.CONDITIONS
    want, before = [], (None, None)
    for s in range(R.SUPER_BLOCKS):
        for cond in c[s % len(c):] + c[:s % len(c)]:
            row = squares[cond][s]
            want.append((s, cond, s, row, *before))
            before = (row[-1], cond)
    got = [(x["super"], x["cond"], x["sub"], x["arms"], x["after"], x["after_cond"]) for x in sched]
    if got != want:
        k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        return [f"the run order is not the super-blocks' rotation of the squares' rows: it differs from "
                f"sub-block {k + 1}"]
    return []


def blocks() -> list[list[str]]:
    """The registered sub-blocks in run order, checked: balanced, rotated, and the planning output's."""
    squares = R.squares()
    bad = balance_problems(squares)
    if bad:
        raise Refused("; ".join(bad))
    # the schedule is read off the squares' rows, so only from squares that have them all
    sched = R.schedule()
    bad = rotation_problems(sched, squares)
    if bad:
        raise Refused("; ".join(bad))
    text = OUTPUT.read_text(encoding="utf-8")
    same_rows("the squares", table(text, SQUARES_HEAD), square_rows(squares))
    same_rows("the run order", table(text, SCHEDULE_HEAD), schedule_rows(sched))
    return [x["arms"] for x in sched]


# ---------------------------------------------------------------- the constants ----
def floors() -> dict:
    """The load pilot's acceptance floors as the section prints them, by analysis/r_predictions.py's `floors`
    from the records it reads."""
    mn = R.m_names()
    f = R.floors(R.load(R.RUN_I, (mn["new1"],), R.BLOCKS_I),
                 R.load(R.RUN_H, ("spec-mtpe-n1-pr33778",), R.BLOCKS_H), mn)
    return {"old1": f"{NP.PILOT_ACCEPT_SHARE * f['old1']:.3f}",
            "new1": f"{NP.PILOT_ACCEPT_SHARE * f['new1']:.3f}", "new2": f["new2"]["floor"]}


def constants() -> dict:
    f = floors()
    return {"SEED": R.SEED, "ARMS": ",".join(R.ARMS), "BLOCKS": R.SUB_BLOCKS, "BIN_SUFFIX": "-" + NP.BUILD_TAG,
            "MODEL_SUFFIX": NP.SUFFIX4, "THINK0": R.SUFFIX["off"], "CTX": PP.CTX, "CAP": NP.CAP, "HANG_S": PP.HANG_S,
            "PILOT_PROMPTS": PP.PILOT_PROMPTS, "PILOT_LONG": PP.PILOT_LONG, "BUILD_COMMIT": NP.BUILD_COMMIT,
            "BUILD_RECORD": NP.BUILD_RECORD, "FLOOR_OLD1": f["old1"], "FLOOR_NEW1": f["new1"],
            "FLOOR_NEW2": f["new2"]}


# ---------------------------------------------------------------- the files ----
def section(text: str, head: str) -> str:
    """The section headed `## {head}`, up to the next heading of its level, its lines joined."""
    m = re.search(rf"^## {re.escape(head)}.*?(?=^## |\Z)", text, re.M | re.S)
    if not m:
        raise Refused(f"{NP.PREREG} has no `## {head}` section")
    return " ".join(m.group(0).split())


def once(pattern: re.Pattern, sec: str, what: str) -> tuple:
    got = pattern.findall(sec)
    if len(got) != 1:
        raise Refused(f"{what} stands {len(got)} times in its section, not once")
    return got[0]


def number(size: str) -> int:
    return int(size.replace(",", ""))


def said(text: str) -> dict:
    """What Phase R's section says of the two files, in its one sentence."""
    repo, od, orev, osha, ob, nd, nrev, nsha, nb, ssha, sb = once(
        FILE_SENTENCE, section(text, "Phase R:"), "Phase R's sentence naming the two files")
    return {"repo": repo,
            "old": {"dir": od, "revision": orev, "sha256": osha, "bytes": number(ob)},
            "new": {"dir": nd, "revision": nrev, "sha256": nsha, "bytes": number(nb)},
            "second": {"sha256": ssha, "bytes": number(sb)}}


def rows_of(d: dict) -> list[tuple[str, str, str, int]]:
    """(model, path, sha256, bytes) of each side's two splits, their names docs/weights/n_files.json's; the
    second split is one file under both."""
    names = NP.files()["qwen4"]["splits"]
    out = []
    for model, side in (("qwen4-old", d["old"]), ("qwen4", d["new"])):
        out.append((model, f"{side['dir']}/{names[0]}", side["sha256"], side["bytes"]))
        out.append((f"{model}-second", f"{side['dir']}/{names[1]}", d["second"]["sha256"], d["second"]["bytes"]))
    return out


def model_paths(text: str | None = None) -> tuple[str, str]:
    """(the old file's first split, the new file's), relative to the repository: what the arms load."""
    d = said(text if text is not None else PREREG.read_text(encoding="utf-8"))
    got = {model: path for model, path, _, _ in rows_of(d)}
    return got["qwen4-old"], got["qwen4"]


def files(text: str | None = None) -> list[tuple[str, str, str, int]]:
    """The four splits as Phase R's section gives them, each side held to its own record (module docstring)."""
    text = text if text is not None else PREREG.read_text(encoding="utf-8")
    d = said(text)
    host = section(text, "Host and build")
    repo, revision = once(WEIGHTS, host, "\"Host and build\"'s weights and revision")
    if repo != d["repo"] or revision != d["old"]["revision"]:
        raise Refused(f"Phase R's section gives the old file as {d['repo']} at {d['old']['revision']}, "
                      f"\"Host and build\" as {repo} at {revision}")
    splits = SPLIT.findall(host)
    if sorted(n for n, _, _ in splits) != ["1", "2"]:
        raise Refused(f"\"Host and build\" lists the splits {[n for n, _, _ in splits]}, not 1 and 2 once each")
    listed = {n: (sha, number(size)) for n, size, sha in splits}
    for n, what, want in (("1", "the old file's first split", d["old"]), ("2", "the second split", d["second"])):
        if listed[n] != (want["sha256"], want["bytes"]):
            raise Refused(f"Phase R's section gives {what} as sha256 {want['sha256']}, {want['bytes']} bytes, "
                          f"\"Host and build\" as {listed[n][0]}, {listed[n][1]} bytes")
    rows = rows_of(d)
    rec, new = NP.files()["qwen4"], d["new"]
    got = (rec["repo"], rec["revision"], rec["path"], rec["sha256"], rec["bytes"])
    want = (d["repo"], new["revision"], next(p for m, p, _, _ in rows if m == "qwen4"), new["sha256"], new["bytes"])
    if got != want:
        raise Refused(f"Phase R's section gives the new file as {want}, {NP.FILES} as {got}")
    commit, record, sha = once(BUILD_SENTENCE, section(text, "Phase R:"), "Phase R's sentence naming the build")
    registered = NB.registered(text)[0]
    if (commit, record, sha) != (NP.BUILD_COMMIT, NP.BUILD_RECORD, registered):
        raise Refused(f"Phase R's section names the build {commit}, {record} (sha256 {sha}), not Phase N's "
                      f"{NP.BUILD_COMMIT}, {NP.BUILD_RECORD} (sha256 {registered})")
    return rows


# ---------------------------------------------------------------- the pilot ----
def pilot(n: dict | None = None, env: str | None = None) -> list[str]:
    """The load pilot's further prompts: bench/p_plan.py's, held to those Phase P's pilot sent."""
    got = PPL.pilot(n)
    if env is None:
        R.tracked([SENT])
        env = (ROOT / SENT).read_text(encoding="utf-8")
    sent = SENT_LINE.findall(env)
    if len(sent) != 1:
        raise Refused(f"{SENT} names the prompts Phase P's pilot sent {len(sent)} times, not once")
    if got != sent[0].split(","):
        raise Refused(f"bench/p_plan.py's prompts are not those {SENT} names as Phase P's pilot's")
    return got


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
    print("usage: r_plan.py blocks | constants | files | pilot", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
