"""Before a Phase D run: every arm's server argv as the runner would start it,
against the argv analysis/d_report.py requires of a counted arm-run, and the
environment the runner gives its server against the one Phase F registers.

    python3 bench/d_argv_check.py ARM[,ARM...]

Run by bench/run_d.sh with its own environment, so the runner reads exactly
the settings the run will use; nothing is started. A difference here would
otherwise void every arm-run of the run, hours later.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(arms: list[str]) -> int:
    runner = _load(ROOT / "bench" / "retest_runner.py", "retest_runner")
    sys.path.insert(0, str(ROOT / "analysis"))
    import d_report as D  # noqa: E402
    man = {"server_bin": runner.SERVER, "target": runner.TARGET, "draft": runner.DRAFT or None}
    bad = 0
    for arm in arms:
        got, want = runner.arm_server_cmd(arm), D.argv_of(man, arm)
        if got != want:
            bad += 1
            print(f"{arm}: the runner would start\n  {got}\nand the report requires\n  {want}")
        # Phase F: the server's environment beyond the runner's own, its arm's
        got_env, want_env = runner.arm_env_of(arm), D.env_of(arm)
        if got_env != want_env:
            bad += 1
            print(f"{arm}: the runner would give its server {got_env} and the report requires {want_env}")
    if runner.PORT != D.PORT:
        bad += 1
        print(f"the runner's port is {runner.PORT}, the report's {D.PORT}")
    print(f"{len(arms)} arms, {bad} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main([a for a in sys.argv[1].split(",") if a]))
