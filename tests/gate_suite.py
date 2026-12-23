"""The serial run's suite, as tests/__init__.py's load_tests returns it to `python3 -m unittest discover -s
tests -t .`, the command and order the preflight runs. Each part is off unless its variable is set:

QWEN4_TEST_RESULTS=PATH   write {"order": [test ids], "seed": ..., "results": {test id: pass|fail|error|skip}}
                          to PATH at the end, for tests/compare_gates.py.
QWEN4_ENV_CHECK=1         snapshot the process's environment at each module's start (the previous module's
                          teardown done), and add an error to the module whose run changed it: os.environ, the
                          working directory, sys.path, tempfile.tempdir, the umask, the live threads, the
                          signal handlers, the open file descriptors, the files at TMPDIR's top, and every
                          module-level cache that holds a kit whose scratch is gone (CACHES).
QWEN4_TEST_ORDER=reverse | seed:N | commit
                          the modules, the classes in each and the methods in each in another order, never
                          one class's methods among another's: reversed, or shuffled by a seed (N, or one
                          derived from the checked-out commit).
"""
from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from tests.run_parallel import Recorder, ids

ROOT = Path(__file__).resolve().parents[1]
# module-level caches register a check here: (name, a callable true while the cache's kit has its scratch)
CACHES: list[tuple[str, object]] = []


def snapshot() -> dict:
    mask = os.umask(0)
    os.umask(mask)
    tmp = Path(tempfile.gettempdir())
    try:
        files = sorted(x.name for x in tmp.iterdir())
    except OSError:
        files = []
    handlers = {}
    for s in sorted(signal.valid_signals()):
        try:
            h = signal.getsignal(s)
        except (ValueError, OSError):
            continue
        handlers[int(s)] = h if isinstance(h, int) else repr(h)
    return {
        "environ": dict(os.environ),
        "cwd": os.getcwd(),
        "sys.path": list(sys.path),
        "tempfile.tempdir": tempfile.tempdir,
        "umask": mask,
        "threads": sorted(t.name for t in threading.enumerate()),
        "signal handlers": handlers,
        "open fds": len(os.listdir("/proc/self/fd")),
        "files at TMPDIR": files,
        "caches with no scratch": sorted(name for name, ok in CACHES if not ok()),
    }


def changes(before: dict, after: dict) -> list[str]:
    out = []
    for key in before:
        a, b = before[key], after[key]
        if a == b:
            continue
        if isinstance(a, dict):
            ks = sorted(set(a) | set(b), key=str)
            diff = [f"{k}: {a.get(k)!r} -> {b.get(k)!r}" for k in ks if a.get(k) != b.get(k)]
            out.append(f"{key}: " + "; ".join(diff[:5]) + (" ..." if len(diff) > 5 else ""))
        elif isinstance(a, list) and key == "files at TMPDIR":
            out.append(f"{key}: left {sorted(set(b) - set(a))[:5]}, removed {sorted(set(a) - set(b))[:5]}")
        else:
            out.append(f"{key}: {a!r} -> {b!r}")
    return out


def ordered(suite: unittest.TestSuite, how: str | None) -> tuple[unittest.TestSuite, int | None]:
    """`suite` with each level's children in another order, every suite's own children kept together."""
    if not how:
        return suite, None
    seed = None
    if how == "commit":
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        seed = int(sha.strip()[:8] or "0", 16)
    elif how.startswith("seed:") and how[5:].isdigit():
        seed = int(how[5:])
    elif how != "reverse":
        raise SystemExit(f"QWEN4_TEST_ORDER={how!r}: reverse, seed:N or commit")
    rng = random.Random(seed)

    def walk(s):
        if not isinstance(s, unittest.TestSuite):
            return s
        kids = [walk(k) for k in s]
        if seed is None:
            kids.reverse()
        else:
            rng.shuffle(kids)
        out = type(s).__new__(type(s))
        out.__dict__.update(s.__dict__)
        out._tests = kids
        return out
    return walk(suite), seed


class ModuleRun(unittest.TestSuite):
    """One module's tests, with the environment checked at its start against the previous module's start."""

    def run(self, result, debug=False):
        gate = getattr(result, "_qwen4_gate", None)
        if gate is not None:
            # the previous module's teardown first, so that what it changed is the previous module's
            self._tearDownPreviousClass(None, result)
            self._handleModuleTearDown(result)
            result._previousTestClass = None
            gate.check(result, self.name)
        return super().run(result, debug)


class Gate:
    def __init__(self):
        self.last: tuple[str, dict] | None = None

    def check(self, result, name: str | None) -> None:
        now = snapshot()
        if self.last is not None:
            prev, before = self.last
            diff = changes(before, now)
            if diff:
                holder = unittest.suite._ErrorHolder(f"environment changed by {prev}")
                result.addError(holder, (AssertionError, AssertionError("\n".join(diff)), None))
        self.last = (name, now)


def wrap(found: unittest.TestSuite) -> unittest.TestSuite:
    modules = []
    for s in found:
        m = ModuleRun(list(s) if isinstance(s, unittest.TestSuite) else [s])
        first = next(iter(ids(s)), "?")
        m.name = first.rsplit(".", 2)[0] if first.count(".") >= 2 else first
        modules.append(m)
    top, seed = ordered(GateSuite(modules), os.environ.get("QWEN4_TEST_ORDER"))
    top.seed = seed
    return top


class GateSuite(unittest.TestSuite):
    seed = None

    def run(self, result, debug=False):
        out = os.environ.get("QWEN4_TEST_RESULTS")
        rec = Recorder(result) if out else None
        gate = Gate() if os.environ.get("QWEN4_ENV_CHECK") == "1" else None
        if gate is not None:
            result._qwen4_gate = gate
        order = ids(self)
        if os.environ.get("QWEN4_TEST_ORDER"):
            print(f"test order: {os.environ['QWEN4_TEST_ORDER']}, seed {self.seed}", file=sys.stderr, flush=True)
        try:
            return super().run(result, debug)
        finally:
            if gate is not None:
                self._tearDownPreviousClass(None, result)
                self._handleModuleTearDown(result)
                result._previousTestClass = None
                gate.check(result, None)
            if rec is not None:
                Path(out).write_text(json.dumps({"order": order, "seed": self.seed,
                                                 "order_mode": os.environ.get("QWEN4_TEST_ORDER"),
                                                 "results": {t: rec.got.get(t, "not run") for t in order}},
                                                indent=0))
