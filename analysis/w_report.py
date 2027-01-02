#!/usr/bin/env python3
"""Phase W's report: whether the draft depths' rates move apart when the core or the memory clock changes.

    python3 analysis/w_report.py results/w1_<stamp> [results/w1_<stamp> ...]     the reading, from every session
    python3 analysis/w_report.py --retries results/w1_<stamp>/b<g>               the arms a block runs again

A session directory holds one round's blocks, b00 to b15 by their place in analysis/w_predictions.py's schedule. A
block's manifest must be Phase T's judged run's, field for field, with this phase's values where it differs; each
arm-run is held to Phase S's checks of one (bench/t_control.py `as_study_host`); the watcher's rules must hold over
watch.jsonl with the block's clocks and the load pilot's CPU median, its samples covering the block; and env.txt must
name a load pilot that passes its control at its commit. A round is read from the first session, by its stamp, whose
four blocks all pass; other sessions are listed and not read, and every session directory there is must be given.
The driver runs `block_gate` over a block before it writes its completion mark, so that a block the report would not
count ends its session there.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shlex
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import p_predictions as PP  # noqa: E402
import p_report as PR  # noqa: E402
import r_predictions as R  # noqa: E402
import r_report as RR  # noqa: E402
import s_control as SC  # noqa: E402
import s_plan as SPL  # noqa: E402
import s_report as SR  # noqa: E402
import t_gate  # noqa: E402
import t_report as TR  # noqa: E402
import w_predictions as W  # noqa: E402
import w_watch  # noqa: E402

T_MANIFEST = ROOT / W.T_RUN / "sq1" / "manifest.json"
FREE = tuple(TR.FREE) + ("schedule_seed",)
SESSION_DIR = re.compile(r"w1_\d{8}_\d{6}")
BLOCK_DIR = re.compile(r"b(\d\d)")
CONTROL_LINE = re.compile(r"^positive control: pass (wload_\d{8}_\d{6}) pilot commit ([0-9a-f]{40}) run commit "
                          r"([0-9a-f]{40})$", re.M)
MEDIAN_LINE = re.compile(r"^other processes' cores, median of the pilot's windows: ([\d.]+)$", re.M)


def thinks(arm: str) -> bool:
    return not arm.endswith(W.PP.THINK_OFF)


def depth_of(arm: str) -> int:
    base = SC.base(arm)
    return D.depth(base) if D.is_mtp(base) else 0


def order_and_meta() -> tuple[list[str], dict]:
    return H.prompt_meta(ROOT / W.PROMPTS)


def build_record() -> tuple[dict | None, str | None]:
    try:
        return NB.read_record(W.BUILD_RECORD_SHA, ROOT, rel=W.BUILD_RECORD), None
    except NB.RecordError as e:
        return None, f"the second host's build record: {e}"


# ------------------------------------------------------------------ the manifests ----
def prompt_set_sha(path: Path, file_sha: str) -> str:
    """The runner's `prompt_set_sha256` of a file it reads as BENCH_PROMPTS=h100 (bench/retest_runner.py): the
    prompts as sent, then the file's sha256 and each prompt's kind and limit."""
    recs = [json.loads(x) for x in path.read_bytes().split(b"\n") if x]
    meta = {r["tag"]: {"kind": r.get("kind"), "limit_s": PP.HANG_S} for r in recs}
    canon = json.dumps([[r["tag"], r["system"], r["user"]] for r in recs], sort_keys=True, ensure_ascii=False,
                       separators=(",", ":")).encode("utf-8")
    canon += json.dumps({"file_sha256": file_sha, "meta": meta}, sort_keys=True,
                        separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


# ------------------------------------------------------------------ the block's manifest ----
def twin(arm: str) -> str:
    """The depth-2 arm of the same thinking."""
    return W.arm(2, thinks(arm))


def per_arm(field: str, have: dict, arms) -> dict:
    """A per-arm map of the manifest for `arms`; an arm it does not hold (depth 4) from the depth-2 arm's, its
    depth changed."""
    out = {}
    for a in arms:
        if a in have:
            out[a] = have[a]
        elif field == "arms":
            out[a] = D.flags_of(SC.base(a))
        elif field == "arm_names":
            out[a] = dict(have[twin(a)], base=D.stem(SC.base(a)))
        else:
            out[a] = have.get(twin(a))
    return out


def expected_manifest(template: dict, build: dict, order: list[str], arms: list[str], g: int) -> dict:
    """Block g's manifest as the registration has it: Phase T's square's, its paths moved to this phase's
    directory, the build's and the prompts' fields this phase's, one cyclic repeat of `arms`."""
    want = NR.expected(build)
    t_arms = set(template.get("arms") or {})
    out = {k: TR.moved(v, TR.T.HOME_DIR + "/", W.HOME_DIR + "/") for k, v in template.items() if k not in FREE}
    out = {k: per_arm(k, v, arms) if isinstance(v, dict) and v and set(v) <= t_arms else v for k, v in out.items()}
    for k in ("t_run", "s_run", "s_sub_blocks"):
        out.pop(k, None)
    out.update({"server_sha256": {NB.BUILD: build["files"]["llama-server"]},
                "server_lib_sha256": {NB.BUILD: NB.expected_lib_hashes(build)},
                "build_record": {"path": W.BUILD_RECORD, "sha256": W.BUILD_RECORD_SHA}, "build_expect": want,
                "build_tree": build["tree"], "kernel_log_cmd": W.KERNEL_LOG_CMD,
                "crash_gate": shlex.split(W.CRASH_GATE), "pin_cpus": W.SERVER_CPUS,
                "pin_arms": {a: W.SERVER_CPUS for a in arms}, "prompt_file": W.PROMPTS,
                "prompt_file_sha256": W.PROMPTS_SHA, "prompt_tags": order,
                "prompt_set_sha256": prompt_set_sha(ROOT / W.PROMPTS, W.PROMPTS_SHA), "n_prompts": len(order), "w_run": True,
                "w_block": g, "block": g, "ordering": W.ORDERING, "order_mode": "cyclic", "repeats": 1,
                "schedule": [list(arms)]})
    return out


def manifest_problems(man, where: str, expected: dict) -> list[str]:
    if not isinstance(man, dict):
        return [f"{where} manifest.json is missing or not JSON"]
    out = [f"{where} manifest {k} is {TR.RR.short(man.get(k, TR.ABSENT))}, the registration's {TR.RR.short(v)}"
           for k, v in expected.items() if man.get(k, TR.ABSENT) != v]
    extra = sorted(set(man) - set(expected) - set(FREE))
    if extra:
        out.append(f"{where} manifest records {', '.join(extra)}, which this run's should not")
    return out


# ------------------------------------------------------------------ one arm-run ----
def armrun_problem(res, arm: str, man: dict, want: dict | None, mapped0, order: list[str], g: int) -> str | None:
    if not isinstance(res.get("crashed"), list):
        return "its crashes are not a list"
    one, why = TR.as_study_record(res)
    if why and not res.get("crashed"):
        return f"its server: {why}"
    why = SR.armrun_problem(one, arm, man, want, mapped0, order, n=1)
    if why:
        return why
    if res.get("block") != g:
        return f"its record says block {res.get('block')!r}, not {g}"
    return None


def row_why(row: dict, arm: str, meta: dict) -> str | None:
    """Why an answered request does not count, or None: Phase S's rules, the thinking it was sent with, and
    Phase A's 32-token and ending rule (with thinking off, no reasoning text)."""
    if row.get("think") is not thinks(arm):
        return f"sent with thinking {row.get('think')!r}"
    why = NR.row_problem(row, SC.base(arm), meta)
    if why:
        return why
    return None if R.passes(row, not thinks(arm)) else "fails the 32-token and ending rule, or reasons with thinking off"


# ------------------------------------------------------------------ one block ----
def attempt_dirs(bdir: Path, arm: str) -> list[Path]:
    return [bdir / "run"] + [bdir / f"retry{n}_{arm}" for n in range(1, W.RETRIES + 1)]


def read_attempts(bdir: Path, g: int, template: dict, build: dict, order: list[str]) -> dict:
    """Every arm-run of a block: per arm the attempts in order, the first counting one, and the manifest problems."""
    x = W.schedule()[g]
    want = NR.expected(build)
    problems, notes = [], []
    man = D.read_json(bdir / "run" / "manifest.json")
    problems += manifest_problems(man, "run", expected_manifest(template, build, order, list(x["arms"]), g))
    problems += RR.failed_problems(bdir / "run")
    man = man if isinstance(man, dict) else {}
    mapped0 = None
    for arm in x["arms"]:
        for s in (D.read_json(bdir / "run" / f"{arm}__rep0.json") or {}).get("servers") or []:
            if "error" not in D.mapped_sig(s):
                mapped0 = D.mapped_sig(s)
                break
        if mapped0 is not None:
            break
    if mapped0 is None:
        problems.append("no server records what it mapped")
    runs, counted = {}, {}
    for arm in x["arms"]:
        runs[arm] = []
        for i, d in enumerate(attempt_dirs(bdir, arm)):
            if i and not d.is_dir():
                break
            if i:
                rman = D.read_json(d / "manifest.json")
                problems += manifest_problems(rman, d.name, expected_manifest(template, build, order, [arm], g))
                problems += RR.failed_problems(d)
            res = D.read_json(d / f"{arm}__rep0.json")
            if not isinstance(res, dict):
                why = "no record"
            else:
                why = armrun_problem(res, arm, man, want, mapped0, order, g)
            runs[arm].append({"dir": d.name, "why": why, "res": res})
            if why is None:
                counted[arm] = runs[arm][-1]
                break
            notes.append(f"b{g:02d} {d.name} {arm}: not counted, {why}")
            if not PR.retried(why):
                break
    return {"man": man, "runs": runs, "counted": counted, "problems": problems, "notes": notes, "want": want}


def retries(bdir: Path) -> list[str]:
    """The arms a block runs again: none counted yet, the last attempt one that is run again, and attempts left."""
    g = int(BLOCK_DIR.fullmatch(bdir.name).group(1))
    build, why = build_record()
    template = D.read_json(T_MANIFEST)
    if why or not isinstance(template, dict):
        raise SystemExit(why or f"{T_MANIFEST} cannot be read")
    order, _ = order_and_meta()
    got = read_attempts(bdir, g, template, build, order)
    if got["problems"]:
        raise SystemExit("; ".join(got["problems"][:3]))
    return [arm for arm, a in got["runs"].items()
            if arm not in got["counted"] and a and PR.retried(a[-1]["why"]) and len(a) <= W.RETRIES]


def executed_order(got: dict) -> list[str]:
    """The arms in the order their first requests went out, in the block's one invocation."""
    first = {}
    for arm, a in got["runs"].items():
        rows = (a[0]["res"] or {}).get("rows") if a else None
        if rows:
            first[arm] = min(r["t_start"] for r in rows)
    return sorted(first, key=first.get)


def clock_and_power(path: Path, clock: tuple[int, int], median: float | None, start: float | None,
                    end: float | None) -> tuple[list[str], dict]:
    """The watcher's rules over a block's samples, their coverage of it from its first server to its end, and its
    samples under load."""
    c = w_watch.check(path, median, clock)
    broken = [f"watch.jsonl breaks the {k} rule: {v}" for k, v in c.broken.items()]
    samples, bad = w_watch.t_watch.read_samples(path)
    if bad:
        broken.append(f"{bad} lines of watch.jsonl are not samples")
    if not c.own_use:
        broken.append(f"watch.jsonl shows no sample in which NVML's per-process reading gives a run server "
                      f"{TR.T.LOAD_UTIL} % or more")
    if not samples or start is None or end is None or samples[0]["t"] > start or end - samples[-1]["t"] > TR.T.GAP_S:
        broken.append("watch.jsonl does not cover the block from its start to its end")
    loaded = [s["gpu"] for s in samples
              if s["gpu"]["util"] >= TR.T.LOAD_UTIL and any(p["ours"] for p in s["gpu"]["procs"])]
    if not loaded:
        broken.append("watch.jsonl has no sample under load")
        return broken, {}
    return broken, {"loaded": len(loaded), "off_clock": c.other_clock,
                    "power_w": statistics.median(g["power_w"] for g in loaded),
                    "temp_c": max(g["temp_c"] for g in loaded)}


ENV_LINES = (r"^git: [0-9a-f]{40} 0 modified tracked files$",
             r"^kernel log: read by journalctl -k before the run$")


def env_problems(env: str) -> list[str]:
    """A block's or the pilot's env.txt: a clean commit, the registered kernel, the kernel log, the build's record
    and the card at offsets 0 and 350 W."""
    out = [f"env.txt has no line matching {p}" for p in ENV_LINES if not re.search(p, env, re.M)]
    if not re.search(rf"^kernel: {re.escape(W.KERNEL)}$", env, re.M):
        out.append("env.txt does not record the registered kernel")
    if not re.search(rf"^build's record: {re.escape(W.BUILD_RECORD)} sha256 {W.BUILD_RECORD_SHA}; \d+ files, "
                     rf"0 differences$", env, re.M):
        out.append("env.txt does not record every file of the build with its record's sha256")
    card = re.search(r"^card: (.*)$", env, re.M)
    if not card or not t_gate.recorded_ok(card.group(1), driver=W.DRIVER):
        out.append("env.txt does not record the card at offsets 0 and 350 W on the registered driver before the block")
    return out


def block_env_problems(env: str, session: Path) -> list[str]:
    """A block's env.txt beyond what a pilot's holds: the block's own line, the model files as it hashed them, and
    the load pilot that let it go, with its commit, its history and its CPU median."""
    import w_control                                # it imports this module
    out = env_problems(env)
    if not re.search(rf"^pilot: 0  run: w1  seed: {W.SEED}$", env, re.M):
        out.append("env.txt does not record a block of this run (pilot: 0, run: w1, its seed)")
    files, why = SC.got_or_why("Phase S's file", SPL.files)
    if why:
        out.append(why)
    for _, path, sha, _ in files or []:
        if not re.search(rf"^model file {re.escape(path)}: sha256 {sha}$", env, re.M):
            out.append(f"env.txt does not record {path} hashed to its registered sha256")
    m = CONTROL_LINE.search(env)
    if not m:
        return out + ["env.txt names no load pilot that passed"]
    pilot = session.parent / "pilot" / m.group(1)
    got = w_control.control(pilot)
    if got["verdict"] != "pass":
        return out + [f"the load pilot {m.group(1)} does not pass its control: {'; '.join(got['reasons'][:3])}"]
    if got["commit"] != m.group(2):
        out.append(f"the load pilot ran at {got['commit']}, not the commit env.txt gives")
    git = re.search(r"^git: ([0-9a-f]{40}) ", env, re.M)
    if not git or git.group(1) != m.group(3):
        out.append("env.txt's control line names another run commit than its git line")
    out += [f"env.txt's control: {x}" for x in G.pilot_commit_problems(m.group(2), m.group(3), ROOT)]
    out += w_control.history(pilot.parent)
    median = MEDIAN_LINE.search(env)
    if not median or got["cpu_median_cores"] is None or median.group(1) != f"{got['cpu_median_cores']:.3f}":
        out.append("env.txt's CPU median is not the load pilot's")
    return out


def load_block(bdir: Path, template: dict, build: dict, order: list[str], meta: dict,
               median: float | None, end: float | None = None) -> dict:
    """A block as the report reads it. `end`: the block's end, for the driver's check before the completion mark is
    written; without it, the mark's time."""
    g = int(BLOCK_DIR.fullmatch(bdir.name).group(1))
    x = W.schedule()[g]
    env = D.read_text(bdir / "env.txt") or ""
    problems = block_env_problems(env, bdir.parent)
    for marker in ("STOPPED.txt", "INTERFERENCE.json"):
        if (bdir / marker).exists():
            problems.append(f"{marker}: {(D.read_text(bdir / marker) or '').strip()[:200]}")
    if end is None:
        if not (bdir / "BLOCK_COMPLETE").exists():
            problems.append("no BLOCK_COMPLETE")
        end = TR.epoch(D.read_text(bdir / "BLOCK_COMPLETE") or "")
    if not t_gate.recorded_ok(D.read_text(bdir / "gpu_state_after.txt") or "", driver=W.DRIVER):
        problems.append("the card at offsets 0 and 350 W on the registered driver after the block is not recorded")
    xids = D.kernel_xids(bdir)          # None for no file and for text that is not a kernel log, `UNAVAILABLE` too
    if xids is None:
        problems.append("no readable kernel log")
    elif xids:
        problems.append(f"Xid in the kernel log: {[x[3] for x in xids]}")
    got = read_attempts(bdir, g, template, build, order)
    problems += got["problems"]
    if executed_order(got) != [a for a in x["arms"] if a in executed_order(got)]:
        problems.append(f"the arms ran in another order than the block's: {executed_order(got)}")
    if (bdir / "watch.jsonl").is_file():
        start = TR.epoch(str(got["man"].get("created") or ""))
        broken, power = clock_and_power(bdir / "watch.jsonl", x["clock"], median, start, end)
        problems += broken
    else:
        power = {}
        problems.append("no watch.jsonl")
    rows, not_counted = {}, []
    for arm, a in got["counted"].items():
        for r in a["res"]["rows"]:
            why = row_why(r, arm, meta)
            if why is None:
                rows[(arm, r["tag"])] = r
            else:
                not_counted.append({"arm": arm, "tag": r.get("tag"), "why": why})
    missing = [a for a in x["arms"] if a not in got["counted"]]
    answered = {(arm, r.get("tag")): r for arm, a in got["counted"].items() for r in a["res"]["rows"]}
    return {"g": g, "round": x["round"], "clock": x["clock"], "rows": rows, "answered": answered,
            "not_counted": not_counted, "missing": missing, "problems": problems, "notes": got["notes"],
            "power": power, "dir": bdir, "harness": (got["man"].get("runner_sha256"),
                                                     json.dumps(got["man"].get("harness_tree_sha"), sort_keys=True))}


def block_gate(bdir: Path, median: float, end: float) -> list[str]:
    """What would keep the report from counting a block, checked by the driver before the block's completion mark.
    `end`: when its watcher stopped."""
    build, why = build_record()
    template = D.read_json(T_MANIFEST)
    if why or not isinstance(template, dict):
        return [why or f"{T_MANIFEST} cannot be read"]
    order, meta = order_and_meta()
    b = load_block(bdir, template, build, order, meta, median, end=end)
    return b["problems"] + [f"no counted {a}" for a in b["missing"]]


# ------------------------------------------------------------------ the sessions ----
def pilot_median(session: Path) -> float:
    """The CPU baseline the session's driver took from its load pilot, as its blocks' env.txt record it."""
    found = set()
    for env in sorted(session.glob("b*/env.txt")):
        m = re.search(r"^other processes' cores, median of the pilot's windows: ([\d.]+)$",
                      env.read_text(encoding="utf-8"), re.M)
        found.add(float(m.group(1)) if m else None)
    if len(found) != 1 or None in found:
        raise SystemExit(f"{session}: its blocks do not record one CPU median of a load pilot: {sorted(map(str, found))}")
    return found.pop()


def load_session(session: Path, template: dict, build: dict, order: list[str], meta: dict) -> dict:
    dirs = sorted(d for d in session.iterdir() if d.is_dir() and BLOCK_DIR.fullmatch(d.name))
    n = TR.connections(session)
    if n is None:
        raise SystemExit(f"{session.name}: ACTIVITY.txt does not say, on one line, how many SSH connections reached "
                         "the second host while the session ran")
    median = pilot_median(session)
    blocks = [load_block(d, template, build, order, meta, median) for d in dirs]
    rounds = {b["round"] for b in blocks}
    if len(rounds) > 1:
        raise SystemExit(f"{session}: blocks of more than one round: {sorted(rounds)}")
    breach = [f"ACTIVITY.txt records {n} SSH connections to the second host in the session"] if n else []
    valid = not breach and len(blocks) == len(W.CLOCKS) and not any(b["problems"] or b["missing"] for b in blocks)
    return {"name": session.name, "round": rounds.pop() if rounds else None, "blocks": blocks, "valid": valid,
            "breach": breach}


def chosen_sessions(sessions: list[dict]) -> dict[int, dict]:
    """For each round the first session, by its stamp, whose four blocks all pass."""
    out: dict[int, dict] = {}
    for s in sorted(sessions, key=lambda s: s["name"]):
        if s["valid"] and s["round"] not in out:
            out[s["round"]] = s
    return out


# ------------------------------------------------------------------ the reading ----
def table(chosen: dict[int, dict]) -> dict:
    """{(clock, arm, tag, round): row} of every counted request of the rounds read."""
    out = {}
    for r, s in chosen.items():
        for b in s["blocks"]:
            for (arm, tag), row in b["rows"].items():
                out[(b["clock"], arm, tag, r)] = row
    return out


def answered(chosen: dict[int, dict]) -> dict:
    """{(clock, arm, tag, round): row} of every response of the counted arm-runs of the rounds read, counted or
    not: the texts the known negative compares."""
    return {(b["clock"], arm, tag, r): row for r, s in chosen.items() for b in s["blocks"]
            for (arm, tag), row in b["answered"].items()}


def known_negative(tab: dict, order: list[str]) -> dict:
    """An arm and prompt judged with at least KN_MIN responses over every block, differing when their texts are not
    all the same; it holds when at most KN_SHARE of the judged pairs differ. Also every pair that differs at all,
    and whether no pair lacks a response, for the prediction that every text is the same."""
    texts: dict[tuple, list] = {}
    for (_, arm, tag, _), row in tab.items():
        texts.setdefault((arm, tag), []).append(NP.text(row))
    judged, differing, any_differ, complete = 0, [], [], True
    for arm in W.ARMS:
        for tag in order:
            got = texts.get((arm, tag), [])
            complete &= len(got) == W.ROUNDS * len(W.CLOCKS)
            if len(set(got)) > 1:
                any_differ.append((arm, tag))
            if len(got) < W.KN_MIN:
                continue
            judged += 1
            if len(set(got)) > 1:
                differing.append((arm, tag))
    holds = len(differing) <= W.KN_SHARE * judged if judged else None
    return {"judged": judged, "differing": differing, "holds": holds, "any_differ": any_differ,
            "complete": complete}


def values(tab: dict, clock, think: bool, depth: int, order: list[str]) -> dict:
    """{(tag, round): y}: ln(rate at depth / rate at depth 2) at `clock` less that at the reference pair."""
    out = {}
    d_arm, two = W.arm(depth, think), W.arm(2, think)
    for tag in order:
        for r in range(1, W.ROUNDS + 1):
            keys = [(clock, d_arm, tag, r), (clock, two, tag, r), (W.REF, d_arm, tag, r), (W.REF, two, tag, r)]
            if all(k in tab for k in keys):
                a, b, c, d = (D.rate(tab[k]) for k in keys)
                out[(tag, r)] = (a - b) - (c - d)
    return out


def estimates(tab: dict, order: list[str], kn_holds: bool | None, rounds: int) -> list[dict]:
    """The comparisons; no verdict until all the registered rounds are read."""
    out = []
    for clock, think, depth in W.COMPARISONS:
        e = G.estimate(values(tab, clock, think, depth, order), W.LEVEL, [], min_blocks=W.MIN_ROUNDS,
                       min_docs=len(order) - W.MAX_SHORT, units=order)
        e.update(clock=clock, think=think, depth=depth)
        ok = e["judged"] and kn_holds and rounds == W.ROUNDS
        e["verdict"] = W.verdict(e["lo"], e["hi"]) if ok else "not judged"
        out.append(e)
    return out


def within_pair(tab: dict, order: list[str]) -> list[dict]:
    """Each depth against depth 2 of the same thinking at each clock pair, over prompts and rounds, with 95 %
    intervals: described, no verdict."""
    out = []
    for clock in W.CLOCKS:
        for think, depth in W.PAIRS:
            d_arm, two = W.arm(depth, think), W.arm(2, think)
            vals = {(tag, r): D.rate(tab[(clock, d_arm, tag, r)]) - D.rate(tab[(clock, two, tag, r)])
                    for tag in order for r in range(1, W.ROUNDS + 1)
                    if (clock, d_arm, tag, r) in tab and (clock, two, tag, r) in tab}
            e = G.estimate(vals, 0.95, [], min_blocks=W.MIN_ROUNDS, min_docs=len(order) - W.MAX_SHORT, units=order)
            e.update(clock=clock, think=think, depth=depth)
            out.append(e)
    return out


def rates(tab: dict, order: list[str]) -> dict:
    """{(clock, arm): (the geometric mean over prompts of each prompt's mean rate over rounds, prompts)}, over the
    prompts every arm has at that clock pair, so that the arms' rates there are comparable."""
    out = {}
    for clock in W.CLOCKS:
        per = {arm: {tag: [D.rate(tab[(clock, arm, tag, r)]) for r in range(1, W.ROUNDS + 1)
                           if (clock, arm, tag, r) in tab] for tag in order} for arm in W.ARMS}
        common = [tag for tag in order if all(per[arm][tag] for arm in W.ARMS)]
        for arm in W.ARMS:
            if common:
                means = [statistics.fmean(per[arm][tag]) for tag in common]
                out[(clock, arm)] = (1000 * math.exp(statistics.fmean(means)), len(common))
    return out


def predictions_held(est: list[dict], kn: dict) -> list[tuple[str, bool | None]]:
    """Each registered prediction against the reading ("Scoring"); None where it is not scored."""
    def one(clock, think, depth):
        return next(e for e in est if (e["clock"], e["think"], e["depth"]) == (clock, think, depth))

    def all_of(flags):
        return None if None in flags else all(flags)

    def scored(e, holds):
        return None if e["verdict"] == "not judged" else holds(e)

    low, five = W.CLOCKS[1], [c for c in W.CLOCKS if c[1] == 5001]
    p1 = all_of([scored(one(low, True, d), lambda e: e["verdict"] == v) for d, v in
                 ((0, "changed, lower"), (1, "not clearly changed"), (3, "changed, higher"))])
    p2 = all_of([scored(e, lambda e: e["m"] > 0) for e in (one(low, True, 4), one(low, False, 3))])
    p3 = all_of([scored(one(c, True, d), lambda e: e["m"] <= math.log(1.01)) for c in five for d in (3, 4)])
    p4 = False if kn["any_differ"] else True if kn["complete"] else None
    return list(zip(W.predictions(), (p1, p2, p3, p4)))


def pct(x: float) -> str:
    return f"{(math.exp(x) - 1) * 100:+.2f}"


def cell(text: str) -> str:
    """A table cell on one line: a stop's reason can run over several, and a pipe would start another cell."""
    return " ".join(text.split()).replace("|", "\\|")


def lines(sessions: list[dict], chosen: dict[int, dict], order: list[str]) -> list[str]:
    tab = table(chosen)
    kn = known_negative(answered(chosen), order)
    est = estimates(tab, order, kn["holds"], len(chosen))
    out = ["# Phase W", "", "## Sessions", "", "| session | round | read | why not |", "|---|---|---|---|"]
    for s in sorted(sessions, key=lambda s: s["name"]):
        why = s["breach"] + [f"b{b['g']:02d}: {x}" for b in s["blocks"]
                             for x in b["problems"] + [f"no counted {a}" for a in b["missing"]]]
        if len(s["blocks"]) < len(W.CLOCKS):
            why.append(f"{len(s['blocks'])} of its {len(W.CLOCKS)} blocks")
        read = chosen.get(s["round"]) is s
        out.append(f"| {s['name']} | {s['round']} | {'yes' if read else 'no'} | "
                   f"{'' if read else cell('; '.join(why[:4])) or 'an earlier session of the round passes'} |")
    out += ["", f"Rounds read: {len(chosen)} of {W.ROUNDS}. Counted requests: {len(tab)}.", ""]
    if len(chosen) < W.ROUNDS:
        out += [f"No comparison is judged until all {W.ROUNDS} rounds are read.", ""]
    trees = {b["harness"] for s in chosen.values() for b in s["blocks"]}
    if len(trees) > 1:
        out += [f"The blocks read ran {len(trees)} different harness trees (the runner's and the tree's sha256).", ""]
    out += [f"Known negative: {len(kn['differing'])} of {kn['judged']} arm-prompt pairs differ in their text; "
            f"{'it holds' if kn['holds'] else 'it fails, and no comparison is judged' if kn['holds'] is False else 'not judged'}."]
    out += ["", "## Comparisons", "",
            "| clock pair | thinking | depth against 2 | change, % | interval, % | prompts | verdict |",
            "|---|---|---|---|---|---|---|"]
    for e in est:
        if e["m"] is None:
            out.append(f"| {W.clock_name(e['clock'])} | {'on' if e['think'] else 'off'} | {e['depth']} | - | - | "
                       f"{len(e['docs'])} | {e['verdict']} |")
            continue
        out.append(f"| {W.clock_name(e['clock'])} | {'on' if e['think'] else 'off'} | {e['depth']} | {pct(e['m'])} | "
                   f"{pct(e['lo'])} to {pct(e['hi'])} | {len(e['docs'])} | {e['verdict']} |")
    out += ["", "## Each depth against depth 2 at each pair", "", "Ratio of decode rates, with its 95 % interval; "
            "described, no verdict.", "", "| clock pair | thinking | depth | ratio to depth 2 | interval | prompts |",
            "|---|---|---|---|---|---|"]
    for e in within_pair(tab, order):
        ratio = "-" if e["m"] is None else f"{math.exp(e['m']):.3f}"
        interval = "-" if e["m"] is None else f"{math.exp(e['lo']):.3f} to {math.exp(e['hi']):.3f}"
        out.append(f"| {W.clock_name(e['clock'])} | {'on' if e['think'] else 'off'} | {e['depth']} | {ratio} | "
                   f"{interval} | {len(e['docs'])} |")
    got = rates(tab, order)
    out += ["", "## Rates", "", "Geometric mean of the server's decode rate, tok/s, over the prompts every arm has at "
            "that pair.", "",
            "| arm | " + " | ".join(W.clock_name(c) for c in W.CLOCKS) + " |", "|---" * (len(W.CLOCKS) + 1) + "|"]
    for arm in W.ARMS:
        name = f"depth {depth_of(arm)}, thinking {'on' if thinks(arm) else 'off'}"
        out.append(f"| {name} | " + " | ".join(
            f"{got[(c, arm)][0]:.1f}" if (c, arm) in got else "-" for c in W.CLOCKS) + " |")
    best = {c: max((d for d in W.ON_DEPTHS if (c, W.arm(d)) in got), key=lambda d: got[(c, W.arm(d))][0],
                   default=None) for c in W.CLOCKS}
    out += ["", "Depth with the highest rate, thinking on (a point estimate that no test stands behind): "
            + ", ".join(f"{W.clock_name(c)} {best[c]}" for c in W.CLOCKS) + "."]
    out += ["", "## Blocks", "", "| block | clock pair | loaded samples | off the clocks | median power, W | highest "
            "temperature, C | requests not counted |", "|---|---|---|---|---|---|---|"]
    for r, s in sorted(chosen.items()):
        for b in s["blocks"]:
            p = b["power"]
            out.append(f"| b{b['g']:02d} | {W.clock_name(b['clock'])} | {p.get('loaded')} | {p.get('off_clock')} | "
                       f"{p.get('power_w')} | {p.get('temp_c')} | {len(b['not_counted'])} |")
    out += ["", "## Predictions", ""]
    for text, held in predictions_held(est, kn):
        out.append(f"- {'held' if held else 'did not hold' if held is False else 'not judged'}: {text}")
    notes = [f"{s['name']} {n}" for s in sessions for b in s["blocks"] for n in b["notes"]]
    if notes:
        out += ["", "## Arm-runs not counted", ""] + [f"- {n}" for n in notes]
    return out


def reading(dirs: list[Path]) -> list[str]:
    build, why = build_record()
    if why:
        raise SystemExit(why)
    template = D.read_json(T_MANIFEST)
    if not isinstance(template, dict):
        raise SystemExit(f"{T_MANIFEST} cannot be read")
    if W.section().rstrip("\n") not in (ROOT / NP.PREREG).read_text(encoding="utf-8"):
        raise SystemExit("PREREGISTRATION.md does not hold Phase W's section as analysis/w_predictions.py prints it")
    order, meta = order_and_meta()
    sessions = []
    for d in dirs:
        if not SESSION_DIR.fullmatch(d.name):
            raise SystemExit(f"{d} is not a session directory w1_<stamp>")
        there = {x.name for x in d.parent.iterdir() if x.is_dir() and SESSION_DIR.fullmatch(x.name)}
        left = there - {x.name for x in dirs if x.parent == d.parent}
        if left:
            raise SystemExit(f"{d.parent} also holds {', '.join(sorted(left))}: the report is given every session")
        sessions.append(load_session(d, template, build, order, meta))
    return lines(sessions, chosen_sessions(sessions), order)


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"] and len(argv) == 2:
        print("\n".join(retries(Path(argv[1]).resolve())), end="")
        return 0
    if not argv or argv[0].startswith("-"):
        print(__doc__, file=sys.stderr)
        return 2
    print("\n".join(reading([Path(a).resolve() for a in argv])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
