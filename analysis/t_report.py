#!/usr/bin/env python3
"""Phase T's report: Phase S's reading of a run, its families, known negative, collapses, crash rule and decision
rule (analysis/s_judge.py), for the eight arms with one request in flight on the second host.

    python3 analysis/t_report.py results/t1_<stamp>
    python3 analysis/t_report.py --retries 1|2 results/t1_<stamp>

What is the second host's: the manifests are Phase S's judged run's, field for field, with this host's values where
the registration says they differ; each server must pin this host's CPUs, and is then read as S's checks read one
(bench/t_control.py `as_study_host`); env.txt, the build record, the load pilot and the interference rules over
watch.jsonl (bench/t_watch.py). ACTIVITY.txt must say, on one line, how many SSH connections reached the second host
from the driver's start to its end; the report prints nothing without it.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import io
import json
import math
import re
import shlex
import statistics
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import p_report as PR  # noqa: E402
import q_report as QR  # noqa: E402
import r_report as RR  # noqa: E402
import s_described as X  # noqa: E402
import s_judge as J  # noqa: E402
import s_predictions as S  # noqa: E402
import s_report as SR  # noqa: E402
import t_control as TC  # noqa: E402
import t_gate  # noqa: E402
import t_predictions as T  # noqa: E402
import t_watch  # noqa: E402

RUN = "t1"
ARMS = T.ARMS
RUN_DIR = re.compile(rf"{RUN}_\d{{8}}_\d{{6}}")
ROUNDS = G.ROUNDS
BLOCKS = SR.BLOCKS
CRASHED = 3
NO_ACTIVITY = SR.NO_ACTIVITY
CONNECTIONS = re.compile(r"^SSH connections to the second host from the driver's start to its end: (\d+)$", re.M)
S_MANIFEST = ROOT / T.S_RUN / "sq1" / "manifest.json"
S_HOME = "/home/thc1006/"                       # the study host's home, as Phase S's records hold it
# manifest fields that record when, where or how a run happened, not what it ran
FREE = ("created", "host", "driver_pid", "runner_sha256", "harness_tree_sha", "nvidia_smi",
        "schedule_position_counts", "schedule_is_position_balanced", "schedule_first_order_carryover_balanced",
        "schedule_randomized", "schedule_carryover_counts")
# what a retry's invocation of one arm does not share with the square's
SQUARE_ONLY = ("schedule", "schedule_seed", "ordering")
ABSENT = "<absent>"


def subs(arm: str) -> range:
    return SR.subs(arm)


def t_rows() -> list[list[str]]:
    sched = T.schedule()
    return [[a for x in sched if x["super"] == s for a in x["arms"]] for s in range(T.SUPER_BLOCKS)]


# ------------------------------------------------------------------ the manifests ----
def moved(v, old: str, new: str):
    """A value of a manifest with every path under `old` moved under `new`."""
    if isinstance(v, str):
        return new + v[len(old):] if v.startswith(old) else v
    if isinstance(v, list):
        return [moved(x, old, new) for x in v]
    if isinstance(v, dict):
        return {k: moved(x, old, new) for k, x in v.items()}
    return v


def second_host(build: dict) -> dict:
    """What the registration changes from Phase S's manifest, for the second host: the field, or a map of it."""
    want = NR.expected(build)
    return {"home": T.HOME_DIR + "/",
            "fields": {"server_sha256": {NB.BUILD: build["files"]["llama-server"]},
                       "server_lib_sha256": {NB.BUILD: NB.expected_lib_hashes(build)},
                       "build_record": {"path": T.BUILD_RECORD, "sha256": T.BUILD_RECORD_SHA},
                       "build_expect": want, "build_tree": build["tree"], "client_cpus": TC.CLIENT_CPUS,
                       "kernel_log_cmd": T.KERNEL_LOG_CMD, "crash_gate": shlex.split(T.CRASH_GATE),
                       "offsets_zeroed": None, "pin_cpus": T.SERVER_CPUS,
                       "pin_arms": {a: T.SERVER_CPUS for a in ARMS}, "t_run": True,
                       "s_sub_blocks": json.loads(json.dumps(T.schedule()))},
            "square": {"schedule": t_rows(), "schedule_seed": T.SEED, "order_mode": "williams",
                       "repeats": T.SUPER_BLOCKS, "ordering": T.ORDERING, "block": None}}


def expected_manifest(template: dict, host: dict, arms: list[str], block: int | None) -> dict:
    """Phase S's square manifest as the registration has this run's be: per-arm maps restricted to `arms`, paths
    moved to the host's, its fields set; a retry (`block` given) of one arm-run is cyclic, once."""
    s_arms = set(template.get("arms") or {})
    out = {k: moved(v, S_HOME, host["home"]) for k, v in template.items() if k not in FREE}
    out.update(host["fields"])
    # a per-arm map holds the arms the invocation ran: Phase S's sixteen in its template, this phase's eight in the
    # host's fields
    out = {k: {a: v[a] for a in arms if a in v} if isinstance(v, dict) and v and set(v) <= s_arms else v
           for k, v in out.items()}
    if block is None:
        out.update(host["square"])
    else:
        for k in SQUARE_ONLY:
            out.pop(k, None)
        out.update(order_mode="cyclic", repeats=1, block=block)
    return out


def manifest_problems(man: dict, where: str, expected: dict, retry: bool) -> list[str]:
    free = set(FREE) | (set(SQUARE_ONLY) if retry else set())
    out = [f"{where} manifest {k} is {RR.short(man.get(k, ABSENT))}, the registration's {RR.short(v)}"
           for k, v in expected.items() if man.get(k, ABSENT) != v]
    extra = sorted(set(man) - set(expected) - free)
    if extra:
        out.append(f"{where} manifest records {', '.join(extra)}, which this run's should not")
    return out


# ------------------------------------------------------------------ the loader ----
def as_study_record(res) -> tuple[object, str | None]:
    """An arm-run's record with each server read as Phase S's checks read it, or why one cannot be."""
    if not isinstance(res, dict):
        return res, None
    servers = []
    for s in res.get("servers") or []:
        one, why = TC.as_study_host(s)
        if why:
            return res, why
        servers.append(one)
    return dict(res, servers=servers), None


def armrun_problem(res, arm: str, man: dict, want, mapped0, order: list[str]) -> str | None:
    one, why = as_study_record(res)
    if why and not res.get("crashed"):
        return f"its server: {why}"
    return SR.armrun_problem(one, arm, man, want, mapped0, order)


def load(run_dir: Path) -> dict:
    """The data analysis/s_judge.py takes, as analysis/s_report.py's load builds it, with this host's checks."""
    run_dir = Path(run_dir)
    problems, material, notes = [], [], []
    man = D.read_json(run_dir / "sq1" / "manifest.json")
    if not isinstance(man, dict):
        material.append("sq1/manifest.json is missing or not JSON")
        man = {}
    order, meta = SR.H.prompt_meta(SR.PROMPT_FILE)
    if hashlib.sha256(SR.PROMPT_FILE.read_bytes()).hexdigest() != S.PROMPTS_SHA:
        material.append(f"{S.PROMPTS} in this tree is not the registered file")
    if T.section().rstrip("\n") not in (ROOT / NP.PREREG).read_text(encoding="utf-8"):
        material.append("PREREGISTRATION.md does not hold Phase T's section as analysis/t_predictions.py prints it")
    build, why = TC.build()
    if build is None:
        material.append(why)
    want = NR.expected(build) if build else None
    template = D.read_json(S_MANIFEST)
    if not isinstance(template, dict):
        material.append(f"{T.S_RUN}/sq1/manifest.json cannot be read")
    host = second_host(build) if build and isinstance(template, dict) else None
    files = None
    try:
        files = SR.SPL.files()
    except (SystemExit, SR.SPL.Refused, S.R.Refused, NB.RecordError, OSError) as e:
        material.append(f"Phase S's model file cannot be read: {e}")
    try:
        SR.SPL.blocks()
    except (SystemExit, SR.SPL.Refused, S.R.Refused, OSError) as e:
        material.append(f"Phase S's schedule, which this phase's sub-blocks are, does not check against "
                        f"analysis/s_predictions_output.md: {e}")
    if host:
        material += manifest_problems(man, "sq1", expected_manifest(template, host, list(ARMS), None), retry=False)
    material += SR.file_problems(man, "sq1", files)
    material += RR.failed_problems(run_dir / "sq1")
    if man.get("runner_sha256") != PR.runner_sha256():
        notes.append("the runner that ran is not byte-identical to bench/retest_runner.py in this tree")
    records = {}
    hashed = ("target", "target_sha256", "target_files", "alt_target", "alt_target_files")
    for rnd in ROUNDS:
        for s in BLOCKS:
            for arm in ARMS:
                if s not in subs(arm):
                    continue
                f = G.record_path(run_dir, rnd, arm, s)
                if rnd != "sq1" and not f.parent.exists():
                    continue
                where = f"{f.parent.name}/{f.name}"
                if rnd != "sq1" and host:
                    rman = D.read_json(f.parent / "manifest.json") or {}
                    material += manifest_problems(rman, f.parent.name, expected_manifest(template, host, [arm], s),
                                                  retry=True)
                    material += SR.file_problems(rman, f.parent.name, files)
                    material += RR.failed_problems(f.parent)
                    if [rman.get(x) for x in hashed] != [man.get(x) for x in hashed]:
                        material.append(f"{f.parent.name} hashed other model files than sq1 did")
                res = D.read_json(f)
                if not isinstance(res, dict):
                    notes.append(f"{where} is missing or not JSON")
                    records[(rnd, arm, s)] = None
                    continue
                if not isinstance(res.get("crashed"), list):
                    problems.append(f"{where}: its crashes are not a list")
                    res["crashed"] = []
                index = "repeat" if rnd == "sq1" else "block"
                if res.get(index) != s:
                    material.append(f"{where} records {index} {res.get(index)!r}, not sub-block {s}")
                records[(rnd, arm, s)] = res
    first = [(x["sub"], a) for x in T.schedule() for a in x["arms"]]
    mapped0 = next((D.mapped_sig(x) for s, a in first for x in (records.get(("sq1", a, s)) or {}).get("servers") or []
                    if "error" not in D.mapped_sig(x)), None)
    if mapped0 is None:
        problems.append(f"no {NB.BUILD} server records what it mapped, so the libraries in use are unchecked")
    known: dict[tuple, int] = {}
    by_think: dict[tuple, int] = {}
    for (_, arm, _), res in records.items():
        for r in (res or {}).get("rows") or []:
            if PR.H_tokens(r):
                known.setdefault((arm, r.get("tag")), PR.H_tokens(r))
                by_think.setdefault((SR.thinks(arm), r.get("tag")), PR.H_tokens(r))
    runs, crashes = {}, []
    for (rnd, arm, s), res in records.items():
        why_run = armrun_problem(res, arm, man, want, mapped0, order)
        exposure = 0
        if res is not None:
            for c in res["crashed"]:
                cls = PR.counted_class(c)
                if c.get("class") != cls:
                    notes.append(f"{rnd} {arm} rep{s}: the runner classed its crash {c.get('class')}, its records "
                                 f"give {cls}")
                tokens = c.get("exposure_prompt_tokens") or 0
                for t in c.get("sent_unlogged") or []:
                    got = known.get((arm, t)) or by_think.get((SR.thinks(arm), t))
                    if got:
                        tokens += got
                    else:
                        notes.append(f"{rnd} {arm} rep{s}: {t} was sent and not logged, and no arm-run with its "
                                     "thinking state answered it, so its prompt tokens are not in the exposure")
                exposure += tokens
                crashes.append({"round": rnd, "arm": arm, "block": s, "crash": c, "class": cls, "tokens": tokens})
            if not res["crashed"]:
                exposure = sum(PR.H_tokens(r) for r in res.get("rows") or [])
        runs[(rnd, arm, s)] = {"why": why_run, "ok": why_run is None, "tokens": exposure, "res": res}
        if why_run is not None and not PR.retried(why_run):
            notes.append(f"not counted: arm-run {rnd} {arm} rep{s}: {why_run}")
    counted = {}
    for s in BLOCKS:
        for arm in ARMS:
            rnd = SR.counted_round(runs, arm, s) if s in subs(arm) else None
            if rnd is not None:
                counted[(arm, s)] = rnd
    tab, not_counted = {}, []
    for (arm, s), rnd in counted.items():
        for r in runs[(rnd, arm, s)]["res"]["rows"]:
            why = SR.row_why(r, arm, meta)
            a = {"round": rnd, "arm": arm, "block": s, "tag": r.get("tag"), "attempt": r.get("attempt"),
                 "instance": r.get("server_instance"), "row": r, "ok": why is None, "why": why or ""}
            if why is None:
                tab[(arm, s, r.get("tag"))] = a
            else:
                not_counted.append(a)
    material += SR.named_problems(records, man)
    return {"man": man, "order": order, "meta": meta, "problems": problems + material, "material": material,
            "notes": notes, "records": records, "runs": runs, "counted": counted, "tab": tab,
            "not_counted": not_counted, "crashes": crashes, "build": build, "xids": D.kernel_xids(run_dir)}


# ------------------------------------------------------------------ the retries ----
def retries(run_dir: Path, n: int) -> list[tuple[str, int]]:
    """(arm, sub-block) for retry round n, Phase P's rule by whole arm-run; SystemExit where the run stops."""
    run_dir = Path(run_dir)
    data = load(run_dir)
    if not data["man"]:
        raise SystemExit(f"{run_dir}/sq1/manifest.json is missing or not JSON")
    common = SR.one_reason(data)
    if common:
        raise SystemExit(f"{RR.one_reason_text(common)}: it is the run's, and retries would repeat it")
    out = []
    for s in BLOCKS:
        for arm in ARMS:
            if s not in subs(arm):
                continue
            earlier = [data["runs"].get((r, arm, s)) for r in ROUNDS[:n]]
            if n < len(SR.rounds_of(arm)) and all(x is not None and PR.retried(x["why"]) for x in earlier) \
                    and not (run_dir / f"{ROUNDS[n]}_{arm}_rep{s}").exists():
                out.append((arm, s))
    return out


# ------------------------------------------------------------------ the gates ----
def epoch(line: str) -> float | None:
    try:
        return dt.datetime.fromisoformat(line.strip()).timestamp()
    except ValueError:
        return None


CONTROL = re.compile(r"^positive control: pass (tload_\d{8}_\d{6}) pilot commit ([0-9a-f]{40}) run commit "
                     r"([0-9a-f]{40})$", re.M)


def watch_problems(run_dir: Path, env: str, man: dict) -> tuple[list[str], list[str]]:
    """The load pilot that let the run go, the interference rules over the run's samples against that pilot's
    median, and the samples' coverage from before the square's first server to the run's end. Returns the reasons,
    and among them the interference rules the samples break."""
    m = CONTROL.search(env)
    median = None
    if not m:
        early = ["env.txt names no load pilot that passed"]
    else:
        pilot = run_dir.resolve().parent / "pilot" / m.group(1)
        verdict = TC.control(pilot)
        if verdict["verdict"] != "pass":
            early = [f"the load pilot {m.group(1)} does not pass its control: {'; '.join(verdict['reasons'][:3])}"]
        else:
            median = verdict["cpu_median_cores"]
            early = [f"env.txt's control: {x}" for x in G.pilot_commit_problems(m.group(2), m.group(3))]
            if verdict["commit"] != m.group(2):
                early.append(f"the load pilot ran at {verdict['commit']}, not the commit env.txt gives")
            early += TC.history(pilot.parent)
    path = run_dir / "watch.jsonl"
    if not path.is_file():
        return early + ["no watch.jsonl"], []
    samples, bad = t_watch.read_samples(path)
    out = early + ([f"{bad} lines of watch.jsonl are not samples"] if bad else [])
    c = t_watch.check(path, median)
    broke = sorted(c.broken.values())
    out += broke
    if not c.loaded:
        out.append("watch.jsonl shows no sample under load")
    if not c.own_use:
        out.append(f"watch.jsonl shows no sample in which NVML's per-process reading gives a run server "
                   f"{T.LOAD_UTIL} % or more")
    start = epoch(str(man.get("created") or ""))
    end = epoch(D.read_text(run_dir / "RUN_COMPLETE") or "")
    if not samples or start is None or end is None or samples[0]["t"] > start or end - samples[-1]["t"] > T.GAP_S:
        out.append("watch.jsonl does not cover the run from its start to its end")
    return out, broke


def connections(run_dir: Path) -> int | None:
    """ACTIVITY.txt's count of the SSH connections to the second host in the run, None without the one line."""
    got = CONNECTIONS.findall(D.read_text(run_dir / "ACTIVITY.txt") or "")
    return int(got[0]) if len(got) == 1 else None


def gates(run_dir: Path, data: dict) -> list[str]:
    """Every registered reason not to compute verdicts, Phase S's with this phase's files and host; data gets
    "interference", the reasons among them that leave every prediction unscored."""
    why = list(data["problems"])
    data["interference"] = []

    def material(x: str) -> None:
        why.append(x)
        data["material"].append(x)

    if not (run_dir / "RUN_COMPLETE").exists():                # a stopped run, a reboot or a kill among them
        why.append("the driver did not write RUN_COMPLETE")
        data["interference"].append("the driver did not write RUN_COMPLETE")
    env = D.read_text(run_dir / "env.txt") or ""
    m = re.search(r"^pilot: (\S+)  run: (\S+)  seed: (\d+)$", env, re.M)
    if not m or m.groups() != ("0", RUN, str(T.SEED)) or "pilot" in run_dir.resolve().parts:
        why.append("env.txt does not record a run of this phase that is not a pilot")
    git = re.search(r"^git: ([0-9a-f]{40}) 0 modified tracked files$", env, re.M)
    control = CONTROL.search(env)
    if not git or not control or git.group(1) != control.group(3):
        why.append("env.txt does not record one commit, with no tracked file modified, for the run and its control")
    if not re.search(rf"^kernel: {re.escape(T.KERNEL)}$", env, re.M):
        why.append("env.txt does not record the registered kernel")
    if not re.search(r"^kernel log: read by journalctl -k before the run$", env, re.M):
        why.append("env.txt does not record that the kernel log was read before the run")
    if not re.search(rf"^build's record: {re.escape(T.BUILD_RECORD)} sha256 {T.BUILD_RECORD_SHA}; \d+ files, "
                     rf"0 differences$", env, re.M):
        material("env.txt does not record every file of the build with its record's sha256")
    b = data.get("build")
    if not b or not re.search(rf"^build's clone: \S+  HEAD {b['commit']}  tree {b['tree']}  status: clean$", env, re.M):
        material("env.txt does not record the build's clone at the record's commit and tree with nothing modified")
    if not re.search(r"^at the end: the boot service not started again, no NVIDIA or CUDA package changed$", env, re.M):
        why.append("env.txt does not record the boot service and the packages unchanged at the run's end")
    try:
        files = SR.SPL.files()
    except (SystemExit, SR.SPL.Refused, S.R.Refused, NB.RecordError, OSError):
        files = None
    if files is None or any(not re.search(rf"^model file {re.escape(p)}: sha256 {sha}$", env, re.M)
                            for _, p, sha, _ in files):
        material("env.txt does not record the new file's two splits hashed to their registered sha256")
    card = re.search(r"^card: (.*)$", env, re.M)
    if not card or not t_gate.recorded_ok(card.group(1)) \
            or not t_gate.recorded_ok(D.read_text(run_dir / "gpu_state_after.txt") or ""):
        why.append("the card's state at the start and end, offsets 0 and the limit 350 W, is not recorded")
    for f in ("STOPPED.txt", "INTERFERENCE.json"):
        if (run_dir / f).exists():
            why.append(f"the run has {f}")
            data["interference"].append(f"the run has {f}")
    for name in QR.MARKERS:
        for f in sorted(run_dir.glob(f"*/{name}")):
            why.append(f"{f.parent.name} has {f.name}")
    got, broke = watch_problems(run_dir, env, data["man"])
    why += got
    data["interference"] += broke
    every = [(s, a) for s in BLOCKS for a in ARMS if s in subs(a)]
    missing = [(s, a) for s, a in every if data["records"].get(("sq1", a, s)) is None]
    if missing:
        s, a = missing[0]
        why.append(f"{len(missing)} of the schedule's {len(every)} arm-runs have no record, the first {a} rep{s}")
    common = SR.one_reason(data)
    if common:
        why.append(RR.one_reason_text(common))
    n = connections(run_dir)
    if n is None:
        why.append(NO_ACTIVITY)
    elif n:
        said = f"ACTIVITY.txt records {n} SSH connections to the second host in the run"
        why.append(said)
        data["interference"].append(said)
    return why


# ------------------------------------------------------------------ the phase's other runs ----
def not_run_again(run_dir: Path, data: dict) -> bool:
    """Phase S's, with a connection to the second host in the place of its activity rule's breach."""
    return SR.not_run_again(run_dir, data) and not connections(run_dir)


def committed_runs(root: Path | None = None) -> list[Path]:
    root = ROOT if root is None else Path(root)
    if (root / ".git").exists():
        got = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", "results"],
                             capture_output=True, text=True, check=True).stdout.split("\0")
    else:
        got = [f.relative_to(root).as_posix() for f in root.glob("results/*/**/*")]
    names = {p.split("/")[1] for p in got if p.count("/") >= 2}
    return [root / "results" / n for n in sorted(names) if RUN_DIR.fullmatch(n)]


def other_runs(run_dir: Path) -> dict[str, dict]:
    out = {}
    for d in committed_runs():
        if d.name == run_dir.resolve().name:
            continue
        data = load(d)
        why = gates(d, data)
        crash = J.crash_rule(data)
        out[d.name] = {"why": why, "failing": sorted(a for a, x in crash.items() if x["failing"]),
                       "unreadable": sorted(a for a, x in crash.items() if x["rests_on_unreadable"]),
                       "final": not_run_again(d, data)}
    return out


def analyse(run_dir: Path) -> dict:
    data = load(run_dir)
    why = gates(run_dir, data)
    others = other_runs(run_dir)
    why += SR.rerun_why(run_dir.resolve().name, others)
    return {"data": data, "others": others, "judgement": J.judge(data, why)}


# ------------------------------------------------------------------ the report ----
part = RR.part


def of_this_phase(judgement: dict) -> dict:
    """The judgement's comparisons, conditions and crash rule, for this phase's conditions and arms alone."""
    return dict(judgement, comparisons=[c for c in judgement["comparisons"] if c["cond"] in T.CONDITIONS],
                crash={a: x for a, x in judgement["crash"].items() if a in ARMS})


def head_lines(run_dir: Path, data: dict) -> list[str]:
    every = sum(len(subs(a)) for a in ARMS) * len(data["order"])
    return [f"# Phase T, {run_dir.name}: {len(data['tab'])} of {every} requests counted", ""] + \
        [f"- {n}" for n in data["notes"]]


def arm_run_lines(data: dict) -> list[str]:
    body = [f"- {rnd} {arm} sub-block {s}: " + ("counted" if data["counted"].get((arm, s)) == rnd
                                              else f"not counted ({x['why'] or 'not made by the retry rule'})")
            for (rnd, arm, s), x in sorted(data["runs"].items()) if rnd != "sq1"]
    missing = [f"{a} sub-block {s}" for s in BLOCKS for a in ARMS if s in subs(a) and (a, s) not in data["counted"]]
    return part("Arm-runs", (body or ["- no arm-run was retried"]) +
                ["", f"Arm-runs with none counted after both retry rounds: {len(missing)}"
                     + (f" ({', '.join(missing)})" if missing else "")])


def decision_lines_of(judgement: dict, cond: str) -> list[str]:
    """Phase S's lines of a condition's decision, without Phase S's README words: this phase's are its own."""
    e = judgement["conditions"][cond]
    if e["depth"] is None:
        body = [f"- no decision ({'; '.join(e['why'])})"]
    else:
        body = [f"- the rule gives {J.depth_text(e['depth'])}"]
        if e["depth"] == 2 and e["borne_out"]:
            within = J.find(judgement["comparisons"], "U", cond, 2)["within"]
            body.append("- depth 2 is borne out here, and depth 2 " + ("was" if within else "was not")
                        + " shown not more than 2 % slower than depth 3")
        else:
            body.append("- depth 2 is not borne out here")
    body += [f"- {c['family']}, {X.comparison_text(c)}: {SR.verdict_text(c)}"
             for c in judgement["comparisons"] if c["cond"] == cond]
    body.append(f"- eligible: {SR.depths_text(d for d, v in e['eligible'].items() if v)}")
    body.append(f"- failing the crash rule: {SR.depths_text(e['failing'])}")
    rows = [[J.depth_text(d), *(x["counted"][r] for r in J.RULES), *(x["listed"][r] for r in J.RULES)]
            for d, x in e["collapses"].items()]
    body += ["", "Collapses of each arm, by rule:", ""]
    body += X.table(["arm", *(f"counted, {r}" for r in J.RULES), *(f"listed, {r}" for r in J.RULES)], rows)
    body += ["", "Sub-blocks each comparison lost to counted collapses:", ""]
    body += [f"- {family} ({J.depth_text(d)} over {J.depth_text(next(b for f, t, b in J.PAIRS if (f, t) == (family, d)))})"
             f": {', '.join(map(str, lost)) or 'none'}" for (family, d), lost in e["lost"].items()]
    return ["", f"### {S.COND_TEXT[cond][0].upper()}{S.COND_TEXT[cond][1:]}", ""] + body


def decision_lines(judgement: dict) -> list[str]:
    body = ["Each decision is for temperature 0, this phase's prompts and responses of up to 2,048 tokens, on the "
            f"second host at {T.POWER_LIMIT_W} W and stock clock offsets. This phase changes no setting."]
    for cond in T.CONDITIONS:
        body += decision_lines_of(judgement, cond)
    return part("The decisions", body)


def rate(rows: list[dict]) -> float:
    """The geometric mean of predicted tokens per second."""
    return math.exp(statistics.fmean(D.rate(r) for r in rows)) * 1000


def s_data() -> dict:
    return SR.load(ROOT / T.S_RUN)


def rows_of(data: dict, arm: str) -> list[dict]:
    return [a["row"] for (x, _, _), a in data["tab"].items() if x == arm]


def beside_s(data: dict, judgement: dict, study: dict) -> list[str]:
    f = T.s_figures()
    rows = []
    for c in judgement["comparisons"]:
        if c["family"] == "E":
            there = f["e"].get((c["cond"], c["depths"][0]))
        else:
            there = f["l" if c["family"] == "L" else "u"].get(c["cond"])
        rows.append([c["cond"], c["family"], X.comparison_text(c), X.num(there, ".4f"),
                     X.num(None if c["m"] is None else math.exp(c["m"]), ".4f")])
    body = X.table(["condition", "family", "comparison", "Phase S", "Phase T"], rows)
    arows = []
    for arm in ARMS:
        here, there = rows_of(data, arm), rows_of(study, arm)
        a = rate(there) if there else None
        b = rate(here) if here else None
        acc = lambda rs: (sum(r.get("draft_n_accepted") or 0 for r in rs), sum(r.get("draft_n") or 0 for r in rs))  # noqa: E731
        arows.append([arm, X.num(a, ".1f"), X.num(b, ".1f"), X.num(b / a if a and b else None, ".3f"),
                      "{}/{}".format(*acc(there)), "{}/{}".format(*acc(here))])
    body += ["", "Tokens a second, the geometric mean over counted requests, and accepted over drafted tokens. The "
                 "hosts differ in processor, virtual machine, driver, kernel, power limit and card, and no "
                 "difference is put down to any one of them.", ""]
    body += X.table(["arm", "Phase S tok/s", "Phase T tok/s", "T over S", "S accepted/drafted",
                     "T accepted/drafted"], arows)
    return part("Beside Phase S (described, not judged)", body)


def pairs_against_s(data: dict, study: dict) -> dict:
    """For each arm and prompt, whether every counted response here has the text and draft counts of every counted
    response of Phase S's judged run."""
    def got(d, arm, tag):
        return [(NP.text(a["row"]), a["row"].get("draft_n"), a["row"].get("draft_n_accepted"))
                for s in subs(arm) if (a := d["tab"].get((arm, s, tag)))]
    out = {}
    for arm in ARMS:
        for tag in data["order"]:
            here, there = got(data, arm, tag), got(study, arm, tag)
            out[arm, tag] = None if not here or not there else len(set(here) | set(there)) == 1
    return out


def texts_lines(pairs: dict) -> list[str]:
    body = []
    for arm in ARMS:
        v = [x for (a, _), x in pairs.items() if a == arm]
        body.append(f"- {arm}: {sum(x is True for x in v)} of {len(v)} prompts the same, "
                    f"{sum(x is False for x in v)} differ, {sum(x is None for x in v)} without a counted response "
                    f"on one side")
    return part("Texts and draft counts against Phase S's (described; prediction 4)", body)


def host_lines(run_dir: Path) -> list[str]:
    samples, _ = t_watch.read_samples(run_dir / "watch.jsonl") if (run_dir / "watch.jsonl").is_file() else ([], 0)
    load = [s["gpu"] for s in samples if s["gpu"]["util"] >= T.LOAD_UTIL]
    body = [f"- {len(samples)} samples, {len(load)} under load"]
    for key, what in (("temp_c", "temperature, °C"), ("power_w", "power, W"), ("gr_mhz", "graphics clock, MHz"),
                      ("mem_mhz", "memory clock, MHz")):
        v = [g[key] for g in load]
        if v:
            body.append(f"- {what}, under load: median {statistics.median(v):g}, {min(g[key] for g in load):g} to "
                        f"{max(v):g}")
    other = [(u, s["gpu"]) for s in samples
             if (u := (s["gpu"].get("proc_use") or {}).get("other", 0)) >= T.OTHER_UTIL]
    both = sum((g["proc_use"].get("ours", 0)) >= T.OTHER_UTIL for _, g in other)
    body.append(f"- samples in which a process not of the run used {T.OTHER_UTIL} % or more of the card: {len(other)}"
                + (f", the most {max(u for u, _ in other)} %, {both} of them while a server of the run used "
                   f"{T.OTHER_UTIL} % or more too" if other else ""))
    c = t_watch.check(run_dir / "watch.jsonl", None) if samples else None
    if c and c.cpu_windows:
        body.append(f"- other processes' cores over {T.CPU_WINDOW_S} s windows: median "
                    f"{statistics.median(c.cpu_windows):.2f}, most {max(c.cpu_windows):.2f}")
    return part("The second host during the run (described)", body)


# ------------------------------------------------------------------ predictions and the README ----
def predictions(judgement: dict, data: dict, pairs: dict) -> list[dict]:
    """PREREGISTRATION.md's four, each range and direction scored on its own, as Phase S's, or said why not."""
    out = []

    def add(n, what, why, held, got):
        out.append({"n": n, "what": what, "why": why, "held": None if why else held(),
                    "got": None if why else got()})

    kn = judgement["kn"]
    # a run whose records show interference or a connection scores nothing
    first = (data["material"] or data["interference"] or [None])[0]
    add(1, "the known negative holds", first or ("the known negative is not judged" if kn["holds"] is None else None),
        lambda: kn["holds"], lambda: f"{kn['differ']} of {kn['pairs']} pairs differ")
    rest = first or (judgement["why_gated"][0] if judgement["gated"] else None) \
        or ("the known negative is not judged" if kn["holds"] is None else None) \
        or (None if kn["holds"] else "the known negative fails")
    conds = judgement["conditions"]
    for c in T.CONDITIONS:
        x = conds[c]
        add(2, f"thinking {c}: the rule gives depth 2 and bears it out",
            rest or (f"no decision at {c}" if x["depth"] is None else None),
            lambda x=x: x["depth"] == 2 and x["borne_out"],
            lambda x=x: f"{J.depth_text(x['depth'])}, {'borne out' if x['borne_out'] else 'not borne out'}")
    for c in T.CONDITIONS:
        x = J.find(judgement["comparisons"], "L", c, 1)
        add(2, f"thinking {c}: depth 1 shown more than 2 % slower than depth 2", rest or x["why"],
            lambda x=x: x["shown"], lambda x=x: "shown" if x["shown"] else "not shown")
    f = T.s_figures()
    for c in T.CONDITIONS:
        for d in S.DEPTHS:
            x = J.find(judgement["comparisons"], "E", c, d)
            lo, hi = T.e_range(f["e"][c, d])
            why = rest or x["why"]
            add(3, f"thinking {c}: depth {d} over no speculation within {lo} to {hi}", why,
                lambda x=x, lo=lo, hi=hi: NP.in_range(math.exp(x["m"]), float(lo), float(hi)),
                lambda x=x: f"{D.estimate_text(math.exp(x['m']))}, rounded {D.round2(math.exp(x['m']))}")
    differ = sum(x is False for x in pairs.values())
    missing = sum(x is None for x in pairs.values())
    add(4, "every response's text and draft counts are Phase S's",
        rest or (f"{missing} arm-and-prompt pairs have no counted response" if missing and not differ else None),
        lambda: not differ,
        lambda: f"{differ} of {len(pairs)} differ, {missing} without a counted response")
    return out


def standing(run_dir: Path, data: dict, others: dict) -> str:
    """Why a run without verdicts gets no README sentence of its own, "" when the gated row is the README's."""
    name = run_dir.resolve().name
    if SR.rerun_why(name, others):
        return "not judged: an earlier run decides, and this one gives the README nothing"
    if not [n for n in others if n < name] and not not_run_again(run_dir, data):
        return ("none yet: this run gets no verdicts, and the phase's one rerun may follow it, where the rules "
                "above allow it")
    return ""


def outcome_of(judgement: dict, cond: str, pending: str = "") -> str:
    """The row of PREREGISTRATION.md's README table this condition came to, with its sentence."""
    rows = {key: (text, sentence) for key, text, sentence in T.outcomes()}
    e = judgement["conditions"][cond]
    if judgement["gated"]:
        if pending:
            return pending
        key = "gated"
    elif e["depth"] is None:
        key = "none"
    elif e["depth"] != 2:
        key = "other"
    elif not e["borne_out"]:
        key = "not borne"
    else:
        key = "within" if J.find(judgement["comparisons"], "U", cond, 2)["within"] else "not shown"
    label, sentence = rows[key]
    sentence = sentence.replace("{on|off}", cond)
    if key == "gated":
        sentence = sentence.replace("{the reason}", judgement["why_gated"][0])
    if key == "other":
        sentence = sentence.replace("{depth N|no speculation}", J.depth_text(e["depth"]))
    return f"{label}: {sentence}"


def readme_lines(judgement: dict, pending: str = "") -> list[str]:
    return part("What the README gets", [f"- thinking {c}: {outcome_of(judgement, c, pending)}"
                                         for c in T.CONDITIONS])


def reading(run_dir: Path) -> int:
    got = analyse(run_dir)
    data, judgement = got["data"], of_this_phase(got["judgement"])
    study = s_data()
    pairs = pairs_against_s(data, study)
    pending = standing(run_dir, data, got["others"]) if judgement["gated"] else ""
    lines = head_lines(run_dir, data) + SR.verdict_lines(judgement) + RR.activity_lines(run_dir) \
        + arm_run_lines(data) + SR.request_lines(data, judgement) \
        + SR.crash_lines(judgement, got["others"]) + SR.kn_lines(judgement) + SR.family_lines(judgement) \
        + decision_lines(judgement) \
        + RR.prediction_lines({"predictions": predictions(judgement, data, pairs)}) \
        + readme_lines(judgement, pending) + beside_s(data, judgement, study) + texts_lines(pairs) \
        + host_lines(run_dir)
    print("\n".join(lines))
    return 1 if judgement["gated"] else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: t_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        try:
            got = retries(Path(argv[2]), int(argv[1]))
        except SystemExit as e:
            print(f"no retries: {e}", file=sys.stderr)
            return 1
        for arm, s in got:
            print(f"{arm} {s}")
        return 0
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: t_report.py RUN_DIR | --retries 1|2 RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    if connections(run_dir) is None:
        print(f"t_report.py: {run_dir.name}'s ACTIVITY.txt does not say, on one line, how many SSH connections reached "
              "the second host. The operator's sessions are read before the report is first printed; nothing is "
              "printed", file=sys.stderr)
        return 1
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = reading(run_dir)
    except (Exception, SystemExit):  # noqa: BLE001 - a crash is the report's, never a result
        traceback.print_exc(file=sys.stderr)
        print(f"t_report.py crashed: exit {CRASHED}, not a report", file=sys.stderr)
        return CRASHED
    sys.stdout.write(RR.scrub(buf.getvalue()))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
