"""A CI run against tests/ci_expected.json: what a runner cannot check, named one by one.

    python3 tests/ci_expected.py skips FILE          FILE: tests/run_parallel.py --skips FILE
    python3 tests/ci_expected.py unchecked I/N LOG   LOG: tests/mutate.py --unchecked-if-skipped --shard=I/N
    python3 tests/ci_expected.py total DIR           DIR: every shard's LOG, each named mutate.log, below it

`skips`: the tests the run skipped, by id with their reasons, must be the list's, no more and no fewer.
`unchecked`: the mutations a shard listed as UNCHECKED must be those of the list that fall in that shard,
and every ID the list names must be a registered mutation. `total`: the shards' last lines must be shards
0 to N-1 of one N, each once with no problem, their counts adding up to the registered list's length and
their UNCHECKED, line by line, to the list's. Each prints what differs and exits 1, or prints one line and
exits 0.
"""
from __future__ import annotations

import importlib.util
import json
import re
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


LAST = re.compile(r"^shard ([0-9]+)/([0-9]+): ([0-9]+) of ([0-9]+) mutations, ([0-9]+) unchecked "
                  r"\(their tests are skipped here\), ([0-9]+) problems$", re.M)


def check_total(logs: list[str], want: list, registered: int) -> list[str]:
    """Every shard's output against the whole: shards 0..N-1 once each, no problem, the counts summing
    to `registered`, and the UNCHECKED lines, together, the list's IDs."""
    out, lasts, seen = [], [], []
    for text in logs:
        got = LAST.findall(text)
        if len(got) != 1:
            out.append(f"total: a shard's output has {len(got)} last lines")
            continue
        lasts.append(tuple(int(x) for x in got[0]))
        seen += [ident(x.removeprefix("UNCHECKED ")) for x in text.splitlines() if x.startswith("UNCHECKED ")]
    ns = {n for _, n, *_ in lasts}
    if len(ns) != 1:
        return out + [f"total: the shards divide by {sorted(ns)}, not one N"]
    n = ns.pop()
    if sorted(i for i, *_ in lasts) != list(range(n)):
        out.append(f"total: shards {sorted(i for i, *_ in lasts)}, not 0 to {n - 1} once each")
    if {w for *_, w, _, _ in lasts} != {registered}:
        out.append(f"total: the shards' whole list is {sorted({w for *_, w, _, _ in lasts})}, registered {registered}")
    if sum(k for _, _, k, *_ in lasts) != registered:
        out.append(f"total: the shards ran {sum(k for _, _, k, *_ in lasts)} mutations of {registered}")
    if any(p for *_, p in lasts):
        out.append(f"total: {sum(p for *_, p in lasts)} problems")
    if sum(u for *_, u, _ in lasts) != len(seen):
        out.append(f"total: the last lines count {sum(u for *_, u, _ in lasts)} unchecked, the lines {len(seen)}")
    if len(seen) != len(set(seen)):
        out.append("total: an UNCHECKED line twice")
    return out + differences(set(want), set(seen), "unchecked")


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
    elif len(argv) == 2 and argv[0] == "total":
        logs = [f.read_text(encoding="utf-8") for f in sorted(Path(argv[1]).rglob("mutate.log"))]
        problems = check_total(logs, exp["unchecked"], len(mutate().MUTATIONS))
        ok = (f"total: {len(logs)} shards, {len(mutate().MUTATIONS)} mutations, "
              f"{len(exp['unchecked'])} unchecked as expected, 0 problems")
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
