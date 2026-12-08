"""Phase H's two builds, read from their record (bench/H_HARNESS.md, item 1).

    python3 bench/h_builds.py [--record-sha HEX] show
    python3 bench/h_builds.py [--record-sha HEX] get BUILD FIELD
    python3 bench/h_builds.py [--record-sha HEX] check-files

The record is docs/builds/a274a3948-pr33778.PROVENANCE.txt. It is refused
unless its sha256 is the one Phase H registers: `--record-sha`, which
bench/run_d.sh reads from Phase H's section, else the one this module reads
from PREREGISTRATION.md by the same pattern (`registered_record_sha`).

For each build, `stock` and `pr33778`, it gives the binary directory (the stock
build's under this checkout, as bench/run_d.sh has it; the #33778 build's from
the record's `directory:` line, which its RUNPATH line must name), the full
commit and the commit its version line names (the base commit and the
cherry-pick's), the #33778 clone and its tree, and the sha256 of every regular
file the record lists, with the symlinks as the record resolves them. FIELD is
one of bindir, server, commit, version_commit, clone (pr33778 only) and tree
(pr33778 only). `check-files` hashes every file of both builds and reads every
symlink, and exits 1 on a difference.

The driver, the runner's identity check, the control and the report read the
builds from here, never from a typed value. Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD_REL = "docs/builds/a274a3948-pr33778.PROVENANCE.txt"
BUILDS = ("stock", "pr33778")
# the build every arm without the runner's BENCH_BIN_SUFFIX runs on
STOCK = "stock"
FIELDS = ("bindir", "server", "commit", "version_commit", "clone", "tree")
SHA = re.compile(r"[0-9a-f]{64}")
# Phase H's sentence naming the record and its sha256, its lines joined
REGISTERED = re.compile(r"`docs/builds/a274a3948-pr33778\.PROVENANCE\.txt` \(sha256 ([0-9a-f]{64})\)")


class RecordError(Exception):
    """The record, or the registration's pin of it, cannot be read as Phase H needs."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def phase_h_section(text: str) -> str:
    """Phase H's section of PREREGISTRATION.md: from its `## Phase H:` heading to
    the next `## ` heading, its `### ` addenda included."""
    m = re.search(r"^## Phase H:.*?(?=^## |\Z)", text, re.M | re.S)
    if not m:
        raise RecordError("PREREGISTRATION.md has no `## Phase H:` section")
    return m.group(0)


def joined(text: str) -> str:
    """The text's lines joined with one space between words, as bench/run_d.sh joins them."""
    return re.sub(r" +", " ", text.replace("\n", " "))


def registered_record_sha(text: str) -> str:
    """The record's sha256 as Phase H's section gives it: exactly one match of
    `` `docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256 <hex>) ``."""
    found = REGISTERED.findall(joined(phase_h_section(text)))
    if len(found) != 1:
        raise RecordError(f"Phase H's section gives the record's sha256 {len(found)} times, not once")
    return found[0]


def _line(text: str, pat: str, what: str) -> str:
    found = re.findall(pat, text, re.M)
    if len(found) != 1:
        raise RecordError(f"the record has {len(found)} {what} lines, not one")
    return found[0]


def parse_record(text: str, root: Path = ROOT) -> dict:
    """{build: {bindir, server, commit, version_commit, files, links[, clone, tree]}}."""
    clone = _line(text, r"^directory: (/\S+)$", "`directory:`").rstrip("/")
    base = _line(text, r"^base commit:\s+([0-9a-f]{40})\b", "`base commit:`")
    head = _line(text, r"^result HEAD:\s+([0-9a-f]{40})\b", "`result HEAD:`")
    tree = _line(text, r"^result HEAD tree:\s+([0-9a-f]{40})\b", "`result HEAD tree:`")
    v_this = _line(text, r"^this:\s+version: .*?\(build \d+, commit ([0-9a-f]{7,40})\)", "`this:` version")
    v_stock = _line(text, r"^stock:\s+version: .*?\(build \d+, commit ([0-9a-f]{7,40})\)", "`stock:` version")
    runpath = _line(text, r"^RUNPATH: (/\S+?):?$", "`RUNPATH:`").rstrip("/")
    bindir = f"{clone}/build/bin"
    if runpath != bindir:
        raise RecordError(f"the record's RUNPATH {runpath} is not its directory's build/bin, {bindir}")
    for full, short, what in ((base, v_stock, "the stock build"), (head, v_this, "the #33778 build")):
        if not full.startswith(short):
            raise RecordError(f"{what}'s version line names commit {short}, not a prefix of {full}")
    m = re.search(r"^== sha256 .*?\n(.*?)(?=^== |\Z)", text, re.M | re.S)
    if not m:
        raise RecordError("the record has no `== sha256` section")
    files = {b: {} for b in BUILDS}
    links: dict[str, str] = {}
    for ln in m.group(1).splitlines():
        parts = ln.split()
        if not parts or parts[0] == "file":
            continue
        if len(parts) == 3 and parts[1] == "->":
            links[parts[0]] = parts[2]
        elif len(parts) == 3 and SHA.fullmatch(parts[1]) and parts[2] == "same":
            files["pr33778"][parts[0]] = files["stock"][parts[0]] = parts[1]
        elif len(parts) == 4 and SHA.fullmatch(parts[1]) and parts[2] == "differs:" and SHA.fullmatch(parts[3]):
            files["pr33778"][parts[0]] = parts[1]
            files["stock"][parts[0]] = parts[3]
        else:
            raise RecordError(f"the record's sha256 line {ln.strip()!r} is not NAME HEX differs: HEX, "
                              f"NAME HEX same, or NAME -> TARGET")
    for name in links:
        resolve(name, links, files["stock"])
    if "llama-server" not in files["stock"]:
        raise RecordError("the record lists no sha256 for llama-server")
    out = {
        "stock": {"bindir": str(root / "llama.cpp" / "build" / "bin"), "commit": base, "version_commit": v_stock,
                  "files": files["stock"], "links": dict(links)},
        "pr33778": {"bindir": bindir, "commit": head, "version_commit": v_this, "clone": clone, "tree": tree,
                    "files": files["pr33778"], "links": dict(links)},
    }
    for b in BUILDS:
        out[b]["server"] = f"{out[b]['bindir']}/llama-server"
    return out


def resolve(name: str, links: dict[str, str], files: dict[str, str]) -> str:
    """The regular file a name resolves to through the record's symlinks."""
    seen = []
    while name in links:
        if name in seen:
            raise RecordError(f"the record's symlinks loop at {name}")
        seen.append(name)
        name = links[name]
    if name not in files:
        raise RecordError(f"{seen[0] if seen else name} resolves to {name}, which the record lists no sha256 for")
    return name


def read_record(want_sha: str | None = None, root: Path = ROOT) -> dict:
    """The builds, from the record under `root`, refused unless its sha256 is
    `want_sha`, or when that is None the one PREREGISTRATION.md under `root`
    registers."""
    if want_sha is None:
        want_sha = registered_record_sha((root / "PREREGISTRATION.md").read_text(encoding="utf-8"))
    if not SHA.fullmatch(want_sha or ""):
        raise RecordError(f"the record's registered sha256 {want_sha!r} is not 64 hex digits")
    path = root / RECORD_REL
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise RecordError(f"{RECORD_REL} cannot be read: {e}") from e
    got = hashlib.sha256(raw).hexdigest()
    if got != want_sha:
        raise RecordError(f"{RECORD_REL} has sha256 {got}, not the registered {want_sha}")
    return parse_record(raw.decode("utf-8"), root)


def expected_lib_hashes(build: dict) -> dict[str, str]:
    """What bench/retest_runner.py's `_server_lib_hashes` must find beside the
    build's llama-server: every name holding `.so`, in sorted order, each
    regular file once under the first name that resolves to it."""
    names = sorted(n for n in [*build["files"], *build["links"]] if ".so" in n)
    out, seen = {}, set()
    for n in names:
        real = resolve(n, build["links"], build["files"])
        if real in seen:
            continue
        seen.add(real)
        out[n] = build["files"][real]
    return out


def file_problems(name: str, build: dict) -> list[str]:
    """Every file of a build whose sha256, or symlink whose target, is not the record's."""
    out = []
    d = Path(build["bindir"])
    for n, want in sorted(build["links"].items()):
        p = d / n
        if not p.is_symlink():
            out.append(f"{name}: {p} is not a symlink to {want}, as the record lists it")
        elif os.readlink(p) != want:
            out.append(f"{name}: {p} points to {os.readlink(p)}, not the record's {want}")
    for n, want in sorted(build["files"].items()):
        p = d / n
        if p.is_symlink() or not p.is_file():
            out.append(f"{name}: {p} is not the regular file the record lists")
            continue
        got = sha256_file(p)
        if got != want:
            out.append(f"{name}: {p} has sha256 {got}, not the record's {want}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record-sha", default=None)
    ap.add_argument("cmd", choices=("show", "get", "check-files"))
    ap.add_argument("args", nargs="*")
    a = ap.parse_args(argv)
    try:
        builds = read_record(a.record_sha)
    except RecordError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if a.cmd == "get":
        if len(a.args) != 2 or a.args[0] not in BUILDS or a.args[1] not in FIELDS or a.args[1] not in builds[a.args[0]]:
            print(f"get takes BUILD ({', '.join(BUILDS)}) and FIELD ({', '.join(FIELDS)}; clone and tree "
                  f"for pr33778 only)", file=sys.stderr)
            return 2
        print(builds[a.args[0]][a.args[1]])
        return 0
    if a.args:
        print(f"{a.cmd} takes no arguments", file=sys.stderr)
        return 2
    if a.cmd == "show":
        for b in BUILDS:
            x = builds[b]
            print(f"{b}: {x['bindir']} commit {x['commit']} (version {x['version_commit']}), "
                  f"{len(x['files'])} files, {len(x['links'])} symlinks"
                  + (f", clone {x['clone']} tree {x['tree']}" if "tree" in x else ""))
        return 0
    bad = [p for b in BUILDS for p in file_problems(b, builds[b])]
    for p in bad:
        print(p)
    n = sum(len(builds[b]["files"]) for b in BUILDS)
    print(f"{n} files of {len(BUILDS)} builds, {len(bad)} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
