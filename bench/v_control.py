"""Phase V's load pilot, read from the pilot's records (bench/V_HARNESS.md, "The load pilot's control").

    python3 bench/v_control.py results/pilot/vload_<stamp>
        reads the pilot, writes v_control.json beside it, exits 0 when it passes
    python3 bench/v_control.py --require results/pilot/vload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=v1, as bench/s_control.py --require
    python3 bench/v_control.py --may-pilot results/pilot
        what runs before D_PILOT=load-v1: exit 0 where the load pilots there leave room for another

The checks are Phase S's load pilot's (bench/s_control.py), run by a copy of that module of this file's own, in
which what differs is replaced: Phase V's twenty arms, the names it reads level and thinking from, its plan,
sentences, directory and file names, and env.txt's lines. PREREGISTRATION.md, Phase V, "Load pilot".
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import g_report as G  # noqa: E402
import v_plan as VPL  # noqa: E402

V = VPL.V


def _s_control():
    """bench/s_control.py loaded again under another name, so that replacing its names touches no other user."""
    spec = importlib.util.spec_from_file_location("v_control_s_control", ROOT / "bench" / "s_control.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SC = _s_control()
ARMS = VPL.RUN_ARMS
SUFFIX = re.compile(r"(?:-aa[12])?(-think0)?-c([24])$")
DEPTH = {**{V.arm(d, c): d for c in V.CONDITIONS for d in V.KEYS}, **{a: 0 for a in V.AA_ARMS}}
VERDICT = "v_control.json"
PILOT_DIR = re.compile(r"vload_\d{8}_\d{6}")
POSITIVE = re.compile(r"^positive control: pass \S*/vload_\d{8}_\d{6} pilot commit ([0-9a-f]{40}) run commit "
                      r"([0-9a-f]{40})$", re.M)
FLOOR = re.compile(r"accepts at least its floor, ([0-9.]+) at depth 1, ([0-9.]+) at depth 2, ([0-9.]+) at depth 3, "
                   r"and no response")


def base(arm: str) -> str:
    """The arm's name without its suffixes, the control's `-aa` among them."""
    return SUFFIX.sub("", arm)


def level(arm: str) -> int:
    return int(SUFFIX.search(arm).group(2))


def thinks(arm: str) -> bool:
    return SUFFIX.search(arm).group(1) is None


def section() -> str:
    """Phase V's section, its lines joined."""
    return SC.RPL.section((ROOT / SC.NP.PREREG).read_text(encoding="utf-8"), VPL.HEADING)


def registered_floors() -> tuple[dict | None, str | None]:
    """({depth: floor}, why not): the section's one sentence, its numbers analysis/v_predictions.py's."""
    text, why = SC.got_or_why("Phase V's section", section)
    if why:
        return None, why
    got = FLOOR.findall(text)
    if len(got) != 1:
        return None, "Phase V's section does not give the pilot's three acceptance floors, once"
    want, why = SC.got_or_why("the floors' records", SC.record_floors)
    if why:
        return None, why
    said = dict(zip(V.DEPTHS, got[0]))
    if said != want:
        return None, f"Phase V's section gives the floors as {said}, analysis/v_predictions.py {want}"
    return {d: float(x) for d, x in said.items()}, None


def env_problems(env: str, files: list[tuple] | None, long_: list[str] | None) -> list[str]:
    """Where the pilot's env.txt does not record what the driver does before a Phase V load pilot."""
    why = []
    if not re.search(r"^pilot: load-v1 ", env, re.M):
        why.append("env.txt does not record a Phase V load pilot (pilot: load-v1)")
    if not re.search(r"^git: [0-9a-f]{40} \d+ modified tracked files$", env, re.M):
        why.append("env.txt records no commit")
    if files is not None:
        reg = {m: f"{path} sha256 {sha} ({size} bytes)" for m, path, sha, size in files}
        for head, name in (("new model file", "qwen4"), ("its second file", "qwen4-second")):
            if not re.search(rf"^{head}: {re.escape(reg[name])}$", env, re.M):
                why.append(f"env.txt has no `{head}:` line with the registered path, sha256 and size")
        if not re.search(r"^model check: checked: 2 files, 2 distinct", env, re.M):
            why.append("env.txt does not record the new file's two splits hashed")
    for other in ("Qwen3.6's file", "old model file"):
        if re.search(rf"^{re.escape(other)}: ", env, re.M):
            why.append(f"env.txt records {other}, which Phase V does not run")
    if not re.search(r"^kernel log: read by sudo -n journalctl -k before the run$", env, re.M):
        why.append("env.txt does not record that the kernel log was read before the pilot")
    if long_ is not None and not re.search(rf"^Phase V pilot's further prompts: {re.escape(','.join(long_))}$", env,
                                           re.M):
        why.append("env.txt does not record bench/v_plan.py's further prompts")
    return why


_MANIFEST = SC.manifest_problem


def manifest_problem(man, *rest) -> str | None:
    """Phase S's checks of the manifest, over Phase V's arms and sub-blocks, and Phase V's own mark."""
    why = _MANIFEST(man, *rest)
    if why:
        return why
    if man.get("v_run") is not True:
        return f"{SC.SUB}/manifest.json does not record a Phase V run (v_run)"
    return None


SC.SPL, SC.S, SC.ARMS, SC.DEPTH, SC.SUB, SC.VERDICT, SC.PILOT_DIR = VPL, V, ARMS, DEPTH, "v1", VERDICT, PILOT_DIR
SC.base, SC.level, SC.thinks = base, level, thinks
SC.registered_floors, SC.env_problems, SC.manifest_problem = registered_floors, env_problems, manifest_problem


def control(pilot: Path) -> dict:
    """Phase S's control over Phase V's pilot, its reasons named for this phase."""
    v = SC.control(pilot)
    for key in ("reasons", "final", "spends"):
        v[key] = [x.replace("Phase S's", "Phase V's") for x in v[key]]
    return v


def history(root: Path) -> list[str]:
    """bench/s_control.py's `history` over the vload_ pilots under `root`."""
    return SC.history(root)


def report_problems(env: str) -> list[str]:
    """What analysis/v_report.py reads of the control from a run's env.txt, as bench/s_control.py's."""
    pc = POSITIVE.search(env)
    if not pc:
        return ["env.txt records no passing control from a Phase V load pilot"]
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not (git and git.group(1) == pc.group(2)):
        return [f"env.txt's control was required at commit {pc.group(2)}, the run's "
                f"{git.group(1) if git else 'is not recorded'}"]
    if git.group(2) != "0":
        return [f"env.txt records the run with {git.group(2)} modified tracked files"]
    return [f"env.txt's control: {x}" for x in G.pilot_commit_problems(pc.group(1), pc.group(2))]


def require(pilot: Path, sha: str) -> tuple[list[str], str | None]:
    """(why the pilot does not let a run at commit `sha` go, none when it does; the pilot's commit)."""
    why = []
    if not PILOT_DIR.fullmatch(pilot.resolve().name):
        why.append(f"{pilot.name} is not a Phase V load pilot's directory (vload_<stamp>)")
    now, saved = control(pilot), SC.read_json(pilot / VERDICT)
    if saved is None:
        why.append(f"{pilot.name} has no {VERDICT}: run bench/v_control.py on it")
    elif saved != json.loads(json.dumps(now)):
        why.append(f"{VERDICT} is not what the records give now")
    if now["verdict"] != "pass":
        why.append("the control fails: " + "; ".join(now["reasons"]))
    why += G.pilot_commit_problems(now["commit"], sha)
    if now["modified"] != 0:
        why.append(f"the pilot ran with {now['modified']} modified tracked files")
    why += history(pilot.resolve().parent)
    return why, now["commit"]


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: v_control.py --require PILOT_DIR --commit SHA")
            return 2
        why, commit = require(Path(argv[1]), argv[3])
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass {Path(argv[1]).resolve()} pilot commit {commit} run commit {argv[3]}")
        return 0
    if argv[:1] == ["--may-pilot"]:
        if len(argv) != 2:
            print("usage: v_control.py --may-pilot results/pilot")
            return 2
        why = history(Path(argv[1]))
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass: the load pilots under {argv[1]} leave room for another")
        return 0
    if len(argv) != 1:
        print("usage: v_control.py PILOT_DIR | --require PILOT_DIR --commit SHA | --may-pilot PILOTS_DIR")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase V load pilot, {pilot.name}: {v['verdict']}")
    for arm, c in v["counts"].items():
        mem = "; ".join(f"resident {m['rss_mib']} MiB, host available {m['host_available_mib']} MiB, ready after "
                        f"{m['ready_s']} s" for m in c["memory"])
        print(f"- {arm}: {c['answered']} requests answered at {c['level']} in flight, at most {c['max_in_flight']} "
              f"sent at once; accepted {c['accepted']} of {c['drafted']} drafted tokens over the first two prompts; "
              f"peak {c['peak_mib']} MiB; {mem or 'no memory record'}; crashes {c['crashes'] or 'none'}")
    for x in v["collapses"]:
        print(f"- collapse, listed: {x['arm']} {x['tag']} {x['rule']}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    if v["final"]:
        print("next: no further pilot; this phase does not run as registered")
    elif v["verdict"] == "fail":
        print(f"next: a dated note in {pilot / SC.NOTE} (date:, kind: fault or other, cause:) before another pilot"
              + ("; this failure uses the one further pilot" if v["spends"] else ""))
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
