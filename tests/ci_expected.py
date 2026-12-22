"""A CI run against tests/ci_expected.json: what a runner cannot check, named one by one.

    python3 tests/ci_expected.py skips FILE          FILE: tests/run_parallel.py --skips FILE
    python3 tests/ci_expected.py unchecked I/N LOG   LOG: tests/mutate.py --unchecked-if-skipped --shard=I/N

`skips`: the tests the run skipped, by id with their reasons, must be the list's, no more and no fewer.
`unchecked`: the mutations a shard listed as UNCHECKED must be those of the list that fall in that shard,
and every ID the list names must be a registered mutation. Each prints what differs and exits 1, or
prints one line and exits 0.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / "tests" / "ci_expected.json"


def expected() -> dict:
    return json.loads(EXPECTED.read_text(encoding="utf-8"))


def mutate():
    spec = importlib.util.spec_from_file_location("mutate_for_ci_expected", ROOT / "tests" / "mutate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def differences(want: set, got: set, what: str) -> list[str]:
    return ([f"{what} expected and not seen: {x}" for x in sorted(want - got)]
            + [f"{what} seen and not expected: {x}" for x in sorted(got - want)])


def check_skips(seen: list, want: list, root: str) -> list[str]:
    """The run's skips ([id, reason], the checkout's path in a reason written <repo>) against the list's."""
    got = {(t, r.replace(root, "<repo>")) for t, r in seen}
    return differences({tuple(x) for x in want}, got, "skip")


def ident(desc: str) -> str:
    return desc.split(" ", 1)[0]


def check_unchecked(log: str, shard: tuple[int, int], want: list, m) -> list[str]:
    """The UNCHECKED lines of a shard's output against the list's IDs that fall in that shard."""
    known = {ident(mu[0]) for mu in m.MUTATIONS}
    out = [f"unchecked: {x} is not a registered mutation" for x in sorted(set(want) - known)]
    here = {ident(mu[0]) for mu in m.picked(shard)}
    got = {ident(line.removeprefix("UNCHECKED ")) for line in log.splitlines() if line.startswith("UNCHECKED ")}
    return out + differences(set(want) & here, got, "unchecked")


def main(argv: list[str]) -> int:
    exp = expected()
    if len(argv) == 2 and argv[0] == "skips":
        problems = check_skips(json.loads(Path(argv[1]).read_text(encoding="utf-8")), exp["skips"], str(ROOT))
        ok = f"skips: the {len(exp['skips'])} expected, no other"
    elif len(argv) == 3 and argv[0] == "unchecked":
        m = mutate()
        shard, _ = m.options([f"--shard={argv[1]}"])
        problems = check_unchecked(Path(argv[2]).read_text(encoding="utf-8"), shard, exp["unchecked"], m)
        ok = f"unchecked: shard {argv[1]} listed the expected, no other"
    else:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    for p in problems:
        print(p)
    if problems:
        return 1
    print(ok)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
