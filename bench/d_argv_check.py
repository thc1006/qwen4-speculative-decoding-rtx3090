"""Before a Phase D run: every arm's server argv as the runner would start it,
against the argv analysis/d_report.py requires of a counted arm-run, and the
environment the runner gives its server against the one Phase F registers.

    python3 bench/d_argv_check.py ARM[,ARM...]
    python3 bench/d_argv_check.py --g1-ctx N ARM[,ARM...]

With --g1-ctx (Phase G, run g1 and its load pilot) the argv required is the
report's with `-c N -ctk f16 -ctv f16` in place of `-c 16384 -ctk q8_0 -ctv
q8_0`, N one of 131072, 122880 and 114688, and no `-ub` or `-b` in any
spelling; every other run's is the report's, unchanged.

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


# Phase G's contexts, and the flags that would set a batch or ubatch size
G_CTXS = ("131072", "122880", "114688")
UB_FLAGS = ("-ub", "--ubatch-size", "-b", "--batch-size")


def g1_argv(want: list[str], ctx: str) -> list[str]:
    """The report's argv for an arm with Phase G's context and f16 target K/V."""
    out = list(want)
    for flag, old, new in (("-c", "16384", ctx), ("-ctk", "q8_0", "f16"), ("-ctv", "q8_0", "f16")):
        i = out.index(flag, out.index("-ngl"))      # the server's own flags, not taskset's -c
        if out[i + 1] != old:
            raise ValueError(f"the report's argv has {flag} {out[i + 1]}, not {old}")
        out[i + 1] = new
    return out


def main(arms: list[str], g1_ctx: str | None = None) -> int:
    runner = _load(ROOT / "bench" / "retest_runner.py", "retest_runner")
    sys.path.insert(0, str(ROOT / "analysis"))
    import d_report as D  # noqa: E402
    man = {"server_bin": runner.SERVER, "target": runner.TARGET, "draft": runner.DRAFT or None}
    bad = 0
    for arm in arms:
        got, want = runner.arm_server_cmd(arm), D.argv_of(man, arm)
        if g1_ctx is not None:
            want = g1_argv(want, g1_ctx)
            ub = sorted({a.split("=", 1)[0] for a in got} & set(UB_FLAGS))
            if ub:
                bad += 1
                print(f"{arm}: the runner would start it with {', '.join(ub)}; Phase G runs at the default -ub and -b")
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
    args = sys.argv[1:]
    ctx = None
    if args[:1] == ["--g1-ctx"]:
        if len(args) < 2 or args[1] not in G_CTXS:
            sys.exit(f"--g1-ctx takes one of {', '.join(G_CTXS)}")
        ctx, args = args[1], args[2:]
    if len(args) != 1:
        sys.exit("usage: python3 bench/d_argv_check.py [--g1-ctx N] ARM[,ARM...]")
    sys.exit(main([a for a in args[0].split(",") if a], ctx))
