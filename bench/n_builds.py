"""Phase N's build, read from its record (bench/N_HARNESS.md, item 1).

    python3 bench/n_builds.py [--record-sha HEX] show
    python3 bench/n_builds.py [--record-sha HEX] get FIELD
    python3 bench/n_builds.py [--record-sha HEX] check-files
    python3 bench/n_builds.py [--record-sha HEX] check-flags FLAG...
    python3 bench/n_builds.py registered

The record is docs/builds/4897f0762-upstream.PROVENANCE.txt
(analysis/n_predictions.py's BUILD_RECORD): upstream llama.cpp at the commit
Phase N registers (BUILD_COMMIT), built with Phase H's steps. It is refused
unless its sha256 is the one a dated addendum to Phase N's section gives,
`--record-sha` (which bench/run_d.sh reads from the section) or else the one
this module reads from PREREGISTRATION.md by the same pattern, and unless its
commit is the registered one and its tree the addendum's.

FIELD is one of bindir, server, commit, version_commit, clone and tree.
`check-files` hashes every file the record lists and reads every symlink, and
exits 1 on a difference. `check-flags` exits 1 unless the record's list of the
flags `llama-server --help` prints holds every FLAG given. `registered` prints
the record's sha256 and the tree as the section gives them.

The driver, the runner's identity check, the control and the report read the
build from here, never from a typed value. Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "analysis"))
import h_builds as HB  # noqa: E402
import n_predictions as NP  # noqa: E402

RECORD_REL = NP.BUILD_RECORD
BUILD = NP.BUILD_TAG
SUFFIX = "-" + NP.BUILD_TAG
FIELDS = ("bindir", "server", "commit", "version_commit", "clone", "tree")
SHA = HB.SHA
RecordError = HB.RecordError
# the addendum's sentences, their lines joined: the record's sha256, and the build's tree
REGISTERED = re.compile(r"`" + re.escape(RECORD_REL) + r"` \(sha256 ([0-9a-f]{64})\)")
REGISTERED_TREE = re.compile(r"the build's tree is `([0-9a-f]{40})`")


def phase_n_section(text: str) -> str:
    """Phase N's section of PREREGISTRATION.md: from its `## Phase N:` heading to
    the next `## ` heading, its `### ` addenda included, as bench/run_d.sh cuts it."""
    m = re.search(r"^## Phase N:.*?(?=^## |\Z)", text, re.M | re.S)
    if not m:
        raise RecordError("PREREGISTRATION.md has no `## Phase N:` section")
    return m.group(0)


def registered(text: str) -> tuple[str, str]:
    """(the record's sha256, the build's tree) as Phase N's section gives them, each exactly once."""
    sec = HB.joined(phase_n_section(text))
    shas, trees = REGISTERED.findall(sec), REGISTERED_TREE.findall(sec)
    if len(shas) != 1:
        raise RecordError(f"Phase N's section gives the build record's sha256 {len(shas)} times, not once: the "
                          f"dated addendum that names `{RECORD_REL}` (sha256 <hex>) is needed before a pilot")
    if len(trees) != 1:
        raise RecordError(f"Phase N's section gives the build's tree {len(trees)} times, not once")
    return shas[0], trees[0]


def parse_record(text: str, tree: str | None = None) -> dict:
    """{bindir, server, commit, version_commit, clone, tree, files, links, flags}."""
    line = HB._line
    clone = line(text, r"^directory: (/\S+)$", "`directory:`").rstrip("/")
    commit = line(text, r"^commit:\s+([0-9a-f]{40})\b", "`commit:`")
    got_tree = line(text, r"^tree:\s+([0-9a-f]{40})\b", "`tree:`")
    version = line(text, r"^version:\s+version: .*?\(build \d+, commit ([0-9a-f]{7,40})\)", "`version:`")
    runpath = line(text, r"^RUNPATH: (/\S+?):?$", "`RUNPATH:`").rstrip("/")
    bindir = f"{clone}/build/bin"
    if runpath != bindir:
        raise RecordError(f"the record's RUNPATH {runpath} is not its directory's build/bin, {bindir}")
    if commit != NP.BUILD_COMMIT:
        raise RecordError(f"the record's commit is {commit}, not the registered {NP.BUILD_COMMIT}")
    if not commit.startswith(version):
        raise RecordError(f"the build's version line names commit {version}, not a prefix of {commit}")
    if tree is not None and got_tree != tree:
        raise RecordError(f"the record's tree is {got_tree}, not the registered {tree}")
    m = re.search(r"^== sha256 .*?\n(.*?)(?=^== |\Z)", text, re.M | re.S)
    if not m:
        raise RecordError("the record has no `== sha256` section")
    files: dict[str, str] = {}
    links: dict[str, str] = {}
    for ln in m.group(1).splitlines():
        parts = ln.split()
        if not parts or parts[0] == "file":
            continue
        if len(parts) == 3 and parts[1] == "->":
            links[parts[0]] = parts[2]
        elif len(parts) == 2 and SHA.fullmatch(parts[1]):
            files[parts[0]] = parts[1]
        else:
            raise RecordError(f"the record's sha256 line {ln.strip()!r} is not NAME HEX or NAME -> TARGET")
    for name in links:
        HB.resolve(name, links, files)
    if "llama-server" not in files:
        raise RecordError("the record lists no sha256 for llama-server")
    f = re.search(r"^== Flags .*?\n(.*?)(?=^== |\Z)", text, re.M | re.S)
    if not f:
        raise RecordError("the record has no `== Flags` section")
    flags = sorted(set(re.findall(r"(?<![\w-])(--?[A-Za-z][A-Za-z0-9-]*)", f.group(1))))
    return {"bindir": bindir, "server": f"{bindir}/llama-server", "commit": commit, "version_commit": version,
            "clone": clone, "tree": got_tree, "files": files, "links": links, "flags": flags}


def read_record(want_sha: str | None = None, root: Path = ROOT, rel: str | None = None) -> dict:
    """The build, from the record under `root`, refused unless its sha256 is `want_sha` (when None,
    the one PREREGISTRATION.md under `root` registers) and its tree the registered one. `rel` names
    another record of the same build than Phase N's (Phase T's second host)."""
    sha, tree = registered((root / "PREREGISTRATION.md").read_text(encoding="utf-8"))
    want_sha = sha if want_sha is None else want_sha
    if not SHA.fullmatch(want_sha or ""):
        raise RecordError(f"the record's registered sha256 {want_sha!r} is not 64 hex digits")
    rel = RECORD_REL if rel is None else rel
    path = root / rel
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise RecordError(f"{rel} cannot be read: {e}") from e
    got = hashlib.sha256(raw).hexdigest()
    if got != want_sha:
        raise RecordError(f"{rel} has sha256 {got}, not the registered {want_sha}")
    return parse_record(raw.decode("utf-8"), tree)


def expected_lib_hashes(build: dict) -> dict[str, str]:
    return HB.expected_lib_hashes(build)


def file_problems(build: dict) -> list[str]:
    return HB.file_problems(BUILD, build)


def flag_problems(build: dict, flags: list[str]) -> list[str]:
    """Each flag of an argv that the build's `llama-server --help`, as the record keeps it, does not list."""
    return [f"{BUILD}: llama-server --help does not list {x}" for x in flags if x not in build["flags"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record-sha", default=None)
    ap.add_argument("cmd", choices=("show", "get", "check-files", "check-flags", "registered"))
    ap.add_argument("args", nargs="*")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "registered":
            print(*registered((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")))
            return 0
        build = read_record(a.record_sha)
    except RecordError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if a.cmd == "get":
        if len(a.args) != 1 or a.args[0] not in FIELDS:
            print(f"get takes FIELD ({', '.join(FIELDS)})", file=sys.stderr)
            return 2
        print(build[a.args[0]])
        return 0
    if a.cmd == "check-flags":
        bad = flag_problems(build, a.args)
        for p in bad:
            print(p)
        print(f"{len(a.args)} flags, {len(bad)} not in the build's --help")
        return 1 if bad else 0
    if a.args:
        print(f"{a.cmd} takes no arguments", file=sys.stderr)
        return 2
    if a.cmd == "show":
        print(f"{BUILD}: {build['bindir']} commit {build['commit']} (version {build['version_commit']}), "
              f"{len(build['files'])} files, {len(build['links'])} symlinks, {len(build['flags'])} flags, clone "
              f"{build['clone']} tree {build['tree']}")
        return 0
    bad = file_problems(build)
    for p in bad:
        print(p)
    print(f"{len(build['files'])} files of 1 build, {len(bad)} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
