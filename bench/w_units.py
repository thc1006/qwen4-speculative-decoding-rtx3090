#!/usr/bin/env python3
"""Render Phase W's units (bench/qwen4w.service.in) for the operator, the clocks and arms from the schedule.

    python3 bench/w_units.py --account NAME --pilot --out DIR
    python3 bench/w_units.py --account NAME --round R --session STAMP --pilot-dir PATH --out DIR

A round's four units start one after the other: each names the next in OnSuccess=, so a failed or stopped block ends
the session. The boot service and the package timers are restored after the last block, or after a block that did not
succeed. PATH is the pilot's directory on the second host.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import w_predictions as W  # noqa: E402
import w_run  # noqa: E402

TEMPLATE = ROOT / "bench" / "qwen4w.service.in"
ACCOUNT = re.compile(r"[a-z_][a-z0-9_-]{0,31}")
PATH_ARG = re.compile(r"/[A-Za-z0-9_./-]+")


def render(account: str, what: str, clock: tuple[int, int], args: str, next_unit: str | None) -> str:
    text = TEMPLATE.read_text(encoding="utf-8")
    for k, v in (("@ACCOUNT@", account), ("@WHAT@", what), ("@CORE@", str(clock[0])), ("@MEM@", str(clock[1])),
                 ("@ARGS@", args), ("@ONSUCCESS@", f"OnSuccess={next_unit}" if next_unit else ""),
                 ("@NEXT@", next_unit or "")):
        text = text.replace(k, v)
    if "@" in text:
        raise ValueError("the template keeps a field not filled in")
    return text


def session_units(account: str, rnd: int, session: str, pilot_dir: str) -> dict[str, str]:
    if not (ACCOUNT.fullmatch(account) and w_run.STAMP.fullmatch(session) and PATH_ARG.fullmatch(pilot_dir)):
        raise ValueError("an account name, a stamp YYYYmmdd_HHMMSS and an absolute path without spaces")
    blocks = [g for g, x in enumerate(W.schedule()) if x["round"] == rnd]
    out = {}
    for i, g in enumerate(blocks):
        nxt = w_run.unit_of(blocks[i + 1]) if i + 1 < len(blocks) else None
        out[w_run.unit_of(g)] = render(account, f"round {rnd} block b{g:02d}", W.schedule()[g]["clock"],
                                       f"--block {g} --session {session} --pilot-dir {pilot_dir}", nxt)
    return out


def pilot_unit(account: str) -> dict[str, str]:
    if not ACCOUNT.fullmatch(account):
        raise ValueError("an account name")
    return {w_run.unit_of(None): render(account, "the load pilot", W.REF, "--pilot", None)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--account", required=True)
    ap.add_argument("--out", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--round", type=int, choices=range(1, W.ROUNDS + 1))
    ap.add_argument("--session")
    ap.add_argument("--pilot-dir")
    a = ap.parse_args(argv)
    try:
        units = pilot_unit(a.account) if a.pilot else session_units(a.account, a.round, a.session or "",
                                                                    a.pilot_dir or "")
    except ValueError as e:
        ap.error(str(e))
    a.out.mkdir(parents=True, exist_ok=True)
    for name, text in units.items():
        (a.out / name).write_text(text, encoding="utf-8")
        print(a.out / name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
