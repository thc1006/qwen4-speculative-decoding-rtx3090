#!/usr/bin/env python3
"""Phase W's load-pilot control: Phase T's per-arm checks (bench/t_control.py) over the seven arms, at the
reference clocks, with this phase's build record and prompts.

    python3 bench/w_control.py results/pilot/wload_<stamp>

Depth 4's floor of accepted over drafted tokens is analysis/w_predictions.py's, Phase S having measured none. Prints the verdict as JSON; exits 0 on a pass.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import n_builds as NB  # noqa: E402
import n_report as NR  # noqa: E402
import s_control as SC  # noqa: E402
import t_control as TC  # noqa: E402
import t_gate  # noqa: E402
import t_predictions as T  # noqa: E402
import t_watch  # noqa: E402
import w_predictions as W  # noqa: E402
import w_report  # noqa: E402
import w_watch  # noqa: E402

SUB = "run"
PILOT_DIR = re.compile(r"wload_\d{8}_\d{6}")


def depth_of(arm: str) -> int:
    return w_report.depth_of(arm)


def floor_problems(of_s: dict | None) -> list[str]:
    """Phase S's registered floors must be the ones this phase's section states."""
    want = {d: W.FLOORS[d] for d in (1, 2, 3)}
    return [] if of_s == want else [f"Phase S's section gives the floors {of_s}, this phase's {want}"]


def manifest_expected(want, tree, new: str | None, first: list[str]) -> dict:
    """The fields a Phase W load pilot's manifest holds: Phase T's pilot's, with this phase's arms and record."""
    base = TC.manifest_expected(want, tree, new, first)
    for k in ("s_run", "t_run", "s_sub_blocks"):
        base.pop(k)
    base.update({"build_record": {"path": W.BUILD_RECORD, "sha256": W.BUILD_RECORD_SHA},
                 "arm_build": {a: NB.BUILD for a in W.ARMS}, "arm_streamed": {a: True for a in W.ARMS},
                 "arm_think": {a: SC.thinks(a) for a in W.ARMS}, "arm_concurrency": {a: None for a in W.ARMS},
                 "arm_target": {a: new for a in W.ARMS}, "arms": {a: SC.D.flags_of(SC.base(a)) for a in W.ARMS},
                 "kernel_log_cmd": W.KERNEL_LOG_CMD, "pin_cpus": W.SERVER_CPUS, "w_run": True, "w_block": None})
    return base


def env_problems(env: str, files) -> list[str]:
    """The load pilot's env.txt: Phase T's lines with this phase's pilot and build record."""
    why = w_report.env_problems(env)
    if not re.search(r"^pilot: load-w1 ", env, re.M):
        why.append("env.txt does not record a Phase W load pilot (pilot: load-w1)")
    for _, path, sha, _ in files or []:
        if not re.search(rf"^model file {re.escape(path)}: sha256 {sha}$", env, re.M):
            why.append(f"env.txt does not record {path} hashed to its registered sha256")
    return why


def control(pilot: Path) -> dict:
    """The verdict, its reasons, and among them those that end the phase (`final`) and those that use the one
    further pilot (`spends`), as bench/t_control.py's `control` gives them."""
    why: list[str] = []
    final: list[str] = []
    spends: list[str] = []
    env = SC.D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    files, fwhy = SC.got_or_why("Phase S's file", SC.SPL.files)
    why += [fwhy] if fwhy else []
    why += env_problems(env, files)
    for marker, what in (("STOPPED.txt", "the pilot was stopped"), ("INTERFERENCE.json", "an interference")):
        if (pilot / marker).exists():
            why.append(f"{what}: {(SC.D.read_text(pilot / marker) or '').strip()[:300]}")
    if not t_gate.recorded_ok(SC.D.read_text(pilot / "gpu_state_after.txt") or "", driver=W.DRIVER):
        why.append("the card at offsets 0 and 350 W on the registered driver at the end of the pilot is not recorded")
    if not (pilot / "BLOCK_COMPLETE").exists():
        why.append("the driver did not write BLOCK_COMPLETE")
    sub = pilot / SUB
    for f, what, last in SC.STOPS:
        if (sub / f).exists():
            why.append(f"the pilot stopped: {what} ({f})")
            if last:
                final.append(why[-1])
    if not ((sub / "RUN_COMPLETE.json").exists() or (sub / "RUN_FAILED.json").exists()):
        why.append(f"the runner wrote neither {SUB}/RUN_COMPLETE.json nor {SUB}/RUN_FAILED.json")
    if (sub / "RUN_FAILED.json").exists():
        got = SC.read_json(sub / "RUN_FAILED.json")
        why += [f"{SUB}/RUN_FAILED.json: {x}" for x in (got or {}).get("problems") or ["no problem listed"]]
    b, bwhy = w_report.build_record()
    why += [bwhy] if bwhy else []
    want = NR.expected(b) if b else None
    man = SC.read_json(sub / "manifest.json")
    first = TC.first_prompts()
    p = TC.manifest_problem(man, manifest_expected(want, b["tree"] if b else None,
                                                   man.get("alt_target") if isinstance(man, dict) else None, first))
    why += [p.replace(f"{TC.SUB}/", f"{SUB}/")] if p else []
    man = man if isinstance(man, dict) else {}
    if files is not None:
        why += [x.replace("s1/", f"{SUB}/") for x in SC.file_problems(man, files)]
    if want is not None and man.get("server_lib_sha256") != {NB.BUILD: want[NB.BUILD]["lib_sha256"]}:
        why.append(f"{SUB}/manifest.json: the libraries beside the binary are not the record's")
    s_floors, floor_why = SC.registered_floors()
    why += [floor_why] if floor_why else floor_problems(s_floors)
    records = {a: r for a in W.ARMS if isinstance(r := SC.read_json(sub / f"{a}__rep0.json"), dict)}
    mapped0 = next((SC.D.mapped_sig(s) for r in records.values() for s in r.get("servers") or []
                    if "error" not in SC.D.mapped_sig(s)), None)
    counts, collapses = {}, []
    for arm in W.ARMS:
        got = TC.arm_checks(arm, records.get(arm), sub, first, man, want, mapped0, W.FLOORS, why, final, spends,
                            collapses, depth_of(arm))
        if got:
            counts[arm] = got
    median = None
    watch = pilot / "watch.jsonl"
    if not watch.is_file():
        why.append("no watch.jsonl")
    else:
        c = w_watch.check(watch, None, W.REF)
        why += sorted(c.broken.values())
        if not c.loaded:
            why.append("watch.jsonl shows no sample under load")
        if not c.own_use:
            why.append(f"watch.jsonl shows no sample in which NVML's per-process reading gives a run server "
                       f"{T.LOAD_UTIL} % or more")
        if not c.cpu_windows:
            why.append(f"watch.jsonl holds no {T.CPU_WINDOW_S} s window, so there is no baseline of other processes")
        else:
            median = t_watch.statistics.median(c.cpu_windows)
            if median > T.PILOT_CPU_MAX:
                why.append(f"other processes' median over the pilot is {median:.2f} cores, more than {T.PILOT_CPU_MAX}")
    return {"verdict": "fail" if why else "pass", "reasons": why, "final": final, "spends": spends,
            "pilot": pilot.name, "commit": git.group(1) if git else None,
            "modified": int(git.group(2)) if git else None, "counts": counts, "collapses": collapses,
            "cpu_median_cores": median}


def history(root: Path) -> list[str]:
    """Why the load pilots under `root` leave room for no further pilot and no run (Phase S's rules, for this
    phase's pilots): a final reason ends the phase; every other failed pilot needs its dated note (CAUSE.txt), and
    of those that are not a fault of the harness, the build or the files there may be one."""
    why, used = [], []
    for d in sorted(x for x in root.iterdir() if x.is_dir() and PILOT_DIR.fullmatch(x.name)):
        v = control(d)
        if v["verdict"] == "pass":
            continue
        if v["final"]:
            why.append(f"{d.name}: {v['final'][0]}: this phase does not run as registered")
            continue
        kind, no = SC.note_kind(d)
        if no:
            why.append(f"{d.name} failed and has no dated note of its cause: {no}")
        if v["spends"] or kind == "other":
            used.append(d.name)
    if len(used) > 1:
        why.append(f"{len(used)} load pilots failed other than on a fault of the harness, the build or the files "
                   f"({', '.join(used)}): the one further pilot is used, and this phase does not run as registered")
    return why


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not PILOT_DIR.fullmatch(Path(argv[0]).name):
        print(__doc__, file=sys.stderr)
        return 2
    verdict = control(Path(argv[0]))
    print(json.dumps(verdict, indent=1, ensure_ascii=False))
    return 0 if verdict["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
