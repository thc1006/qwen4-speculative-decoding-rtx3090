"""Phase S's grading of the GSM8K and HumanEval responses (bench/S_HARNESS.md).

    python3 analysis/s_grade.py RUN_DIR
        writes RUN_DIR/s_grade.json (a temporary file renamed once every response is graded; nothing on a
        refusal)
    python3 analysis/s_grade.py --self-test
        analysis/n_grade.py's sandbox self-test

After the run and apart from it, never during it. analysis/n_grade.py reads Phase H's prompts, none of which
this phase runs. This grades Phase S's ten GSM8K and ten HumanEval prompts by Phase N's rules, its checks of the
sources and its sandbox, all of them n_grade.py's: what differs is the prompt file, bench/prompts/s_prompts.jsonl
at its registered sha256, and the committed record of the answers and entry points, docs/prompts/s_answers.json,
made from the same pinned sources. n_grade.tasks_from holds each source to its pinned sha256 and the record's,
each prompt's source line to its `source_line_sha256`, the record's answers and entry points to the sources',
and the record's tags to the prompt file's graded prompts.

Python 3 standard library only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import n_grade as NG  # noqa: E402
import s_predictions as S  # noqa: E402

ANSWERS = "docs/prompts/s_answers.json"
VERDICT = "s_grade.json"


def tasks(cache: Path | None = None, offline: bool = False) -> dict:
    """Phase S's twenty graded prompts' tasks from the pinned sources, checked as n_grade.tasks checks Phase H's."""
    hp = NG.h_prompts()
    raw = {n: hp.source_bytes(n, cache or hp.CACHE, offline) for n in NG.SOURCES}
    rec = json.loads((ROOT / ANSWERS).read_text(encoding="utf-8"))
    try:
        prompts = S.R.pinned(S.PROMPTS, S.PROMPTS_SHA)
    except S.Refused as e:
        raise NG.GradeError(str(e))
    rows = [json.loads(x) for x in prompts.decode("utf-8").splitlines()]
    return NG.tasks_from(raw, rec, rows, {n: hp.SOURCES[n]["sha256"] for n in NG.SOURCES}, answers=ANSWERS)


def main(argv: list[str]) -> int:
    return NG.main(argv, tasks_of=lambda: tasks(), verdict=VERDICT, prog="s_grade.py")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
