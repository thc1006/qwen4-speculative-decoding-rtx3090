#!/usr/bin/env python3
"""Phase R's report (PREREGISTRATION.md, "## Phase R:"; bench/R_HARNESS.md, "The report"): the run loaded, the
reasons for no verdicts found, the retries chosen and the report printed.

    python3 analysis/r_report.py results/r1_<stamp> > analysis/r_report_r1_<stamp>.md
        the report: the reasons for no verdicts, the activity reading, the retried arm-runs, the crash rule, the
        known negative, families E, C, D and W, each condition's setting, the scored predictions and what is
        described. A function of the run's directory and the committed files it reads, the phase's other committed
        runs among them: the same files give the same bytes. Exit 0: verdicts computed and the grades read; 1: no
        verdicts, or RUN_DIR/n_grade.json missing or not the run's, or no ACTIVITY.txt, when nothing is printed on
        standard output; 2: usage; 3: the report itself crashed, which is never a result.
    python3 analysis/r_report.py --retries 1|2 results/r1_<stamp>
        the arm-runs bench/run_d.sh runs again in that retry round, one `ARM SUBBLOCK` line each: round 1 every
        arm-run of the square that crashed, left no record or, at two or four in flight, logged a `Drafts may
        degrade` line; round 2 a baseline's whose round-1 arm-run did too. Exit 1 stops the run: one reason keeps
        half or more of the schedule's first answered attempts from counting, or the list cannot be computed.

The verdicts, the settings and the scores are analysis/r_judge.py's, the described quantities
analysis/r_described.py's, the thresholds and the schedule analysis/r_predictions.py's.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import m_report as M  # noqa: E402
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import p_report as PR  # noqa: E402
import q_report as QR  # noqa: E402
import r_control as RC  # noqa: E402
import r_described as X  # noqa: E402
import r_judge as J  # noqa: E402
import r_predictions as R  # noqa: E402

RPL = RC.RPL                          # bench/r_plan.py: the registered files and the schedule's check
PP = R.PP

RUN = "r1"
RUN_DIR = re.compile(rf"{RUN}_\d{{8}}_\d{{6}}")
ROUNDS = G.ROUNDS                     # sq1, retry, retry2
ARMS = R.ARMS
SUBS = range(R.SUB_BLOCKS)
BUILD = NR.BUILD
CRASHED = 3
# a missing reading of the activity rule is written later and is no cause to run again ("Stopped runs and reruns")
NO_ACTIVITY = "no reading of the activity rule is recorded (ACTIVITY.txt)"
# env.txt's line for each file the run hashed, as bench/r_plan.py's `files` names it
MODEL_ENV = (("old model file", "qwen4-old"), ("new model file", "qwen4"), ("its second file", "qwen4-second"))
COND_TEXT = {"off": "Thinking off, one request in flight", "c2": "Thinking on, two requests in flight",
             "c4": "Thinking on, four requests in flight"}
FAMILY_TEXT = {
    "E": f"each MTP arm over no speculation at its condition, {X.pct(R.E_LEVEL)} two-sided: faster when the "
         "interval lies above 1, by more than 1 % when its lower end is above 1.01",
    "C": "the old file at depth 1 over the new file at depth 2, 98.33 % one-sided (the ends of the two-sided "
         f"{X.pct(R.C_LEVEL)} interval): shown more than 2 % slower when the upper end lies below 0.98",
    "D": "the new file at depth 1 over depth 2, C's interval and rule",
    "W": "the new file at depth 1 over the old file at depth 1, C's interval: shown no more than 2 % slower when "
         "the lower end lies above 0.98"}


def cond_of(arm: str) -> str:
    return J.ARM_OF[arm][0]


def key_of(arm: str) -> str:
    return J.ARM_OF[arm][1]


def level(arm: str) -> int:
    return R.LEVEL[cond_of(arm)]


def thinks(arm: str) -> bool:
    return cond_of(arm) != "off"


def schedule_rows() -> list[list[str]]:
    """The square's eight rows as the runner builds them: super-block s's three sub-blocks joined, so a square
    record's repeat is its sub-block."""
    sched = R.schedule()
    return [[a for x in sched if x["super"] == s for a in x["arms"]] for s in range(R.SUPER_BLOCKS)]


# ------------------------------------------------------------------ the manifests ----
def short(v) -> str:
    s = repr(v)
    return s if len(s) <= 160 else s[:160] + "..."


def manifest_problems(man: dict, where: str, arms: list[str], square: bool, block: int | None = None) -> list[str]:
    """Every field of a manifest that differs from the registered run or, not `square`, from a retry of one
    arm-run; the prompt file, the build and the model files aside."""
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    want = {"prompt_set": "h100", "prompt_file": PR.PROMPT_REL, "max_tokens": NP.CAP, "logprobs": False,
            "cache_prompt": "off", "concurrency": 1, "think": "on", "ignore_eos": False, "temperature": 0.0,
            "seed": 42, "log_args": ["-lv", "4"], "common_args": list(A.COMMON), "hardcap_suffix": None,
            "load_pilot": False, "graph_debug": False, "port": D.PORT, "pilot_set": None, "p_run": True,
            "p_pilot_long": [], "r_run": True, "r_sub_blocks": json.loads(json.dumps(R.schedule())),
            "prompt_tags": list(H.prompt_meta()[0]),
            "arms": {a: D.flags_of(RC.base(a)) for a in arms},
            "arm_concurrency": {a: (level(a) if level(a) > 1 else None) for a in arms},
            "arm_think": {a: thinks(a) for a in arms}, "bin_suffix": NB.SUFFIX, "arm_build": {a: BUILD for a in arms},
            "arm_server_bin": {a: sb.get(BUILD) for a in arms}, "stream": True, "nostream_suffix": D.NOSTREAM_SUFFIX,
            "arm_streamed": {a: True for a in arms}, "request_body": NR.REQUEST_BODY, "client_cpus": NR.CLIENT_CPUS,
            "model_suffix": NP.SUFFIX4,
            "arm_target": {a: man.get("target" if key_of(a) == "old1" else "alt_target") for a in arms},
            "kernel_log_cmd": RC.KERNEL_LOG_CMD, "xid_wait_s": RC.XID_WAIT_S, "request_limits": {"all": PP.HANG_S},
            "request_timeout_s": None, "block": block, "only_tags": None}
    if square:
        want.update({"schedule_seed": R.SEED, "order_mode": "williams", "repeats": R.SUB_BLOCKS,
                     "schedule": schedule_rows()})
    else:
        want.update({"order_mode": "cyclic", "repeats": 1})
    # a field that reads None when absent is checked only where the runner wrote it
    out = [f"{where} manifest does not record {k}" for k in ("only_tags", "pilot_set", "request_timeout_s")
           if k not in man]
    out += [f"{where} manifest {k} is {short(man.get(k))}, the registration {short(v)}" for k, v in want.items()
            if man.get(k) != v]
    if set(sb) != {BUILD}:
        out.append(f"{where} manifest server_bin is {man.get('server_bin')!r}, not the one binary of {BUILD}")
    for k in ("n_build", "model2_suffix", "alt_target2"):
        if man.get(k) is not None:
            out.append(f"{where} manifest names Phase N's second model ({k})")
    gate = man.get("crash_gate")
    if not (isinstance(gate, list) and gate[:3] == ["bash", "bench/gpu_state.sh", "--expect-zeroed"]
            and len(gate) == 4 and gate[3] == man.get("offsets_zeroed")):
        out.append(f"{where} crash gate is {gate!r}, not the zeroed check against the clocks recorded at the zeroing")
    return out


def file_problems(man: dict, where: str, files: list | None) -> list[str]:
    """Where a manifest's two files are not the registered ones, by bench/r_control.py's check: the two share a
    name, so each split is held to its directory and name, and to its sha256. None: the files cannot be read,
    which is said once."""
    if files is None:
        return []
    return [x.replace(f"{RC.SUB}/manifest.json", f"{where} manifest") for x in RC.file_problems(man, files)]


def named_problems(records: dict, man: dict) -> list[str]:
    """The server logs and draft contexts that name another file than their arm's (Phase N's "No verdict is
    computed from a run", the files read by full path), in one line."""
    bad = []
    for (rnd, arm, s), res in records.items():
        for srv in (res or {}).get("servers") or []:
            ident = srv.get("server_identity") or {}
            f = RC.arm_file(man, arm)
            for what, got in (("the model", ident.get("model_path")),
                              ("its MTP draft context", ident.get("mtp_draft_model"))):
                if got and not M.same_path(got, f):
                    bad.append(f"{rnd} {arm} rep{s}: its log names {what} {got!r}, not its arm's file {f!r}")
    return [f"{len(bad)} server logs or draft contexts name another file than their arm's, the first: {bad[0]}"] \
        if bad else []


def failed_problems(d: Path) -> list[str]:
    """What a runner's RUN_FAILED.json says of its model files: bench/retest_runner.py hashes them again at the end
    of each invocation and records a change there, and the driver carries on. The file's other problems are an
    arm-run's, read from its record."""
    f = d / "RUN_FAILED.json"
    if not f.exists():
        return []
    got = D.read_json(f)
    listed = got.get("problems") if isinstance(got, dict) else None
    if not isinstance(listed, list):
        return [f"{d.name}/{f.name} is not readable, so a model file that changed while it ran is not ruled out"]
    return [f"{d.name}: {x}" for x in listed if str(x).startswith("a model file changed")]


# ------------------------------------------------------------------ arm-runs and requests ----
def armrun_problem(res, arm: str, man: dict, want: dict | None, mapped0, order: list[str]) -> str | None:
    """Why an arm-run does not count, or None: Phase P's checks, its server held by bench/r_control.py's checks of
    the arm's own file and depth."""
    if not isinstance(res, dict):
        return "no record"
    if res.get("crashed"):
        return "crashed"
    n = level(arm)
    servers = res.get("servers") or []
    if len(servers) != 1:
        return f"{len(servers)} server instances, not one"
    s = servers[0]
    why = RC.server_problem(s, arm, man, want, mapped0)
    if why:
        return f"its server: {why}"
    w = s.get("warmup") if isinstance(s.get("warmup"), dict) else {}
    if (w.get("ok"), w.get("slots"), w.get("requests")) != (True, list(range(n)), n):
        return f"its warm-up is not {n} requests, one to each slot"
    if res.get("max_client_requests_in_flight") != n:
        return f"its client reached {res.get('max_client_requests_in_flight')} requests in flight, not {n}"
    if s.get("slot_problems") != []:
        return f"its slots' counts do not match its log: {s.get('slot_problems')}"
    if n > 1 and s.get("degrade_lines") != 0:
        return PR.DEGRADE_WHY.format(s.get("degrade_lines"))
    tags = sorted(str(r.get("tag")) for r in res.get("rows") or [])
    if tags != sorted(order):
        return f"it answered {len(tags)} of the {len(order)} prompts once each"
    return None


def row_why(row: dict, arm: str, meta: dict) -> str | None:
    """Why an answered request of a counted arm-run does not count, or None: Phase N's rules for a streamed
    request. At two and four in flight a `Drafts may degrade` line names no task, and the arm-run answers for it."""
    return NR.row_problem(row if level(arm) == 1 else dict(row, degrade_lines=0), RC.base(arm), meta)


def rounds_of(arm: str) -> tuple[str, ...]:
    """The rounds an arm-run can have: a crashed arm-run is run again once for an MTP arm and up to twice for a
    baseline."""
    return ROUNDS if key_of(arm) == "base" else ROUNDS[:2]


def counted_round(runs: dict, arm: str, s: int) -> str | None:
    """The round whose arm-run counts: the first that does, among those the retry rule makes. A later round's
    record counts only where every earlier one is an arm-run that is run again."""
    for rnd in rounds_of(arm):
        x = runs.get((rnd, arm, s))
        if x is None:
            return None
        if x["ok"]:
            return rnd
        if not PR.retried(x["why"]):
            return None
    return None


# ------------------------------------------------------------------ the loader ----
def load(run_dir: Path) -> dict:
    """The `data` analysis/r_judge.py and r_described.py take. Its "material" holds every reason the build, files,
    prompts, design or manifest settings are not the registered ones; its "problems" those and the run's other
    faults. Nothing here refuses a directory: a run with no manifest still has its crashes counted."""
    run_dir = Path(run_dir)
    problems, material, notes = [], [], []
    man = D.read_json(run_dir / "sq1" / "manifest.json")
    if not isinstance(man, dict):
        material.append("sq1/manifest.json is missing or not JSON")
        man = {}
    order, meta = H.prompt_meta()
    reg_prompt = NR.registered_prompt_sha()
    if reg_prompt is None:
        material.append("Phase N's section gives the prompt file's sha256 other than once")
    if hashlib.sha256(H.PROMPT_FILE.read_bytes()).hexdigest() != reg_prompt:
        material.append(f"{PR.PROMPT_REL} in this tree is not the registered file")
    build, reg_record, why = NR.read_build()
    want = NR.expected(build) if build is not None else None
    tree = build["tree"] if build is not None else None
    if build is None:
        material.append(why)
    files = None
    try:
        files = RPL.files()
    except (SystemExit, R.Refused, NB.RecordError, OSError) as e:
        material.append(f"Phase R's two files cannot be read: {e}")
    try:
        RPL.blocks()
    except (SystemExit, R.Refused, OSError) as e:
        material.append(f"the registered schedule does not check against analysis/r_predictions_output.md: {e}")
    material += manifest_problems(man, "sq1", list(ARMS), square=True)
    material += NR.material_problems(man, "sq1", want, tree, reg_prompt, reg_record)
    material += file_problems(man, "sq1", files)
    material += failed_problems(run_dir / "sq1")
    if man.get("runner_sha256") != PR.runner_sha256():
        notes.append("the runner that ran is not byte-identical to bench/retest_runner.py in this tree")
    records = {}
    hashed = ("target", "target_sha256", "target_files", "alt_target", "alt_target_files")
    for rnd in ROUNDS:
        for s in SUBS:
            for arm in ARMS:
                f = G.record_path(run_dir, rnd, arm, s)
                if rnd != "sq1" and not f.parent.exists():
                    continue
                where = f"{f.parent.name}/{f.name}"
                if rnd != "sq1":
                    rman = D.read_json(f.parent / "manifest.json") or {}
                    material += manifest_problems(rman, f.parent.name, [arm], square=False, block=s)
                    material += NR.material_problems(rman, f.parent.name, want, tree, reg_prompt, reg_record)
                    material += file_problems(rman, f.parent.name, files)
                    material += failed_problems(f.parent)
                    if [rman.get(x) for x in hashed] != [man.get(x) for x in hashed]:
                        material.append(f"{f.parent.name} hashed other model files than sq1 did")
                    if rman.get("offsets_zeroed") != man.get("offsets_zeroed"):
                        material.append(f"{f.parent.name} ran against other zeroed clocks than sq1")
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
    first = [(s, a) for s, row in enumerate(schedule_rows()) for a in row]
    mapped0 = next((D.mapped_sig(x) for s, a in first for x in (records.get(("sq1", a, s)) or {}).get("servers") or []
                    if "error" not in D.mapped_sig(x)), None)
    if mapped0 is None:
        problems.append(f"no {BUILD} server records what it mapped, so the libraries in use are unchecked")
    # the prompt tokens of a request sent and never logged, from any arm-run of the arm that answered the prompt,
    # else of an arm with its thinking state (the template and the prompt side are the same)
    known: dict[tuple, int] = {}
    by_think: dict[tuple, int] = {}
    for (_, arm, _), res in records.items():
        for r in (res or {}).get("rows") or []:
            if PR.H_tokens(r):
                known.setdefault((arm, r.get("tag")), PR.H_tokens(r))
                by_think.setdefault((thinks(arm), r.get("tag")), PR.H_tokens(r))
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
                    got = known.get((arm, t)) or by_think.get((thinks(arm), t))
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
    for s in SUBS:
        for arm in ARMS:
            rnd = counted_round(runs, arm, s)
            if rnd is not None:
                counted[(arm, s)] = rnd
    tab, not_counted = {}, []
    for (arm, s), rnd in counted.items():
        for r in runs[(rnd, arm, s)]["res"]["rows"]:
            why = row_why(r, arm, meta)
            a = {"round": rnd, "arm": arm, "block": s, "tag": r.get("tag"), "attempt": r.get("attempt"),
                 "instance": r.get("server_instance"), "row": r, "ok": why is None, "why": why or ""}
            if why is None:
                tab[(arm, s, r.get("tag"))] = a
            else:
                not_counted.append(a)
    material += named_problems(records, man)
    return {"man": man, "order": order, "meta": meta, "problems": problems + material, "material": material,
            "notes": notes, "records": records, "runs": runs, "counted": counted, "tab": tab,
            "not_counted": not_counted, "crashes": crashes, "build": build, "xids": D.kernel_xids(run_dir)}


# ------------------------------------------------------------------ the retries ----
def one_reason(data: dict):
    """(reason, count, of) when one reason keeps half or more of the schedule's first answered attempts, a
    baseline's among them, from counting (analysis/q_report.py `common_reason`); else None. A crash is no such
    reason (Phase D's "Stopped runs")."""
    att = []
    for (rnd, arm, _), x in data["runs"].items():
        if rnd != "sq1":
            continue
        for r in (x["res"] or {}).get("rows") or []:
            why = x["why"] or row_why(r, arm, data["meta"])
            att.append({"round": rnd, "arm": arm, "attempt": r.get("attempt"), "ok": why in (None, "crashed"),
                        "why": why or ""})
    return QR.common_reason(att)


def one_reason_text(common) -> str:
    return (f"{common[1]} of the schedule's {common[2]} first answered attempts, a baseline's among them, do not "
            f"count for one reason, '{common[0]}'")


def retries(run_dir: Path, n: int) -> list[tuple[str, int]]:
    """(arm, sub-block) for retry round n, Phase P's rule by whole arm-run; SystemExit where the run stops."""
    run_dir = Path(run_dir)
    data = load(run_dir)
    if not data["man"]:
        raise SystemExit(f"{run_dir}/sq1/manifest.json is missing or not JSON")
    common = one_reason(data)
    if common:
        raise SystemExit(f"{one_reason_text(common)}: it is the run's, and retries would repeat it")
    out = []
    for s in SUBS:
        for arm in ARMS:
            earlier = [data["runs"].get((r, arm, s)) for r in ROUNDS[:n]]
            if n < len(rounds_of(arm)) and all(x is not None and PR.retried(x["why"]) for x in earlier) \
                    and not (run_dir / f"{ROUNDS[n]}_{arm}_rep{s}").exists():
                out.append((arm, s))
    return out


# ------------------------------------------------------------------ the gates ----
def gates(run_dir: Path, data: dict) -> list[str]:
    """Every registered reason not to compute verdicts ("No verdicts"). The build's and the files' lines of
    env.txt are put into data["material"] too."""
    why = list(data["problems"])

    def material(x: str) -> None:
        why.append(x)
        data["material"].append(x)

    if not (run_dir / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    env = D.read_text(run_dir / "env.txt") or ""
    if not re.search(r"^pilot: 0 ", env, re.M) or "pilot" in run_dir.resolve().parts:
        why.append("env.txt does not record a run that is not a pilot")
    m = re.search(r"^run: (\S+) ", env, re.M)
    if not m or m.group(1) != RUN:
        why.append(f"env.txt names run {m.group(1) if m else None!r}, not {RUN}")
    why += RC.report_problems(env)
    gate = "crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed "
    gate += str(data["man"].get("offsets_zeroed"))
    if not re.search(r"^offsets_zeroed: yes ", env, re.M) or gate not in env.splitlines():
        why.append("env.txt does not record the offsets zeroed and every check of the card as the zeroed one")
    offsets = D.read_text(run_dir / "offsets.txt") or ""
    if not (re.search(r"^(?:\S+ )?restored: nvidia-settings ", offsets, re.M)
            and re.search(r"^(?:\S+ )?bench/gpu_state\.sh --expect passed after the restore$", offsets, re.M)):
        why.append("offsets.txt does not record the clock offsets restored after the run and the card checked")
    if not re.search(r"^kernel log: read by sudo -n journalctl -k before the run$", env, re.M):
        why.append("env.txt does not record that the kernel log was read before the run")
    b = data.get("build")
    if not b or not re.search(rf"^build's clone: \S+  HEAD {b['commit']}  tree {b['tree']}  status: clean$", env, re.M):
        material("env.txt does not record the build's clone at the record's commit and tree with no file modified")
    _, rec, _ = NR.read_build()
    if not rec or not re.search(rf"^build's record: {re.escape(NB.RECORD_REL)} sha256 {rec}; \d+ files of 1 build, "
                                rf"0 differences$", env, re.M):
        material("env.txt does not record every file of the build with its record's sha256")
    try:
        files = {model: f"{path} sha256 {sha} ({size} bytes)" for model, path, sha, size in RPL.files()}
    except (SystemExit, R.Refused, NB.RecordError, OSError):
        files = None
    if files is None or any(not re.search(rf"^{head}: {re.escape(files[model])}$", env, re.M)
                            for head, model in MODEL_ENV) \
            or not re.search(r"^model check: checked: 4 files, 3 distinct", env, re.M):
        material("env.txt does not record the old file, the new one and its second split hashed against their "
                 "registered sha256 and size, four splits in three distinct files")
    if not (run_dir / "gpu_state_after.txt").exists():
        why.append("the clock-state check at the end of the run is not recorded")
    for f in ("OFFSETS_NOT_RESTORED", "STOPPED.txt"):
        if (run_dir / f).exists():
            why.append(f"the run has {f}")
    for name in QR.MARKERS:
        for f in sorted(run_dir.glob(f"*/{name}")):
            why.append(f"{f.parent.name} has {f.name}")
    missing = [(s, a) for s in SUBS for a in ARMS if data["records"].get(("sq1", a, s)) is None]
    if missing:
        s, a = missing[0]
        why.append(f"{len(missing)} of the schedule's {len(ARMS) * R.SUB_BLOCKS} arm-runs have no record, the first "
                   f"{a} rep{s}")
    common = one_reason(data)
    if common:
        why.append(one_reason_text(common))
    if not (run_dir / "ACTIVITY.txt").exists():
        why.append(NO_ACTIVITY)
    return why


# ------------------------------------------------------------------ the phase's other runs ----
def committed_runs(root: Path | None = None) -> list[Path]:
    """The phase's runs that HEAD holds (results/r1_<stamp>), in their stamps' order; in a tree with no history of
    its own (an archive, or the copy tests/mutate.py makes) those that are there."""
    root = ROOT if root is None else Path(root)
    if (root / ".git").exists():
        got = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", "results"],
                             capture_output=True, text=True, check=True).stdout.split("\0")
    else:
        got = [f.relative_to(root).as_posix() for f in root.glob("results/*/**/*")]
    names = {p.split("/")[1] for p in got if p.count("/") >= 2}
    return [root / "results" / n for n in sorted(names) if RUN_DIR.fullmatch(n)]


def not_run_again(run_dir: Path, data: dict) -> bool:
    """Whether "Stopped runs and reruns" forbids a rerun after this run, whatever else withheld its verdicts: it
    completed with no breach of the activity rule, its known negative failed or could not be judged, and its build,
    files, prompts, design and manifest settings were the registered ones. Read after `gates`, which adds to the
    material."""
    return (run_dir / "RUN_COMPLETE").exists() and not (run_dir / "STOPPED.txt").exists() \
        and not data["material"] and J.known_negative(data)["holds"] is not True


def other_runs(run_dir: Path) -> dict[str, dict]:
    """{name: {"why": its reasons for no verdicts, "failing": its arms that fail the crash rule, "final": no rerun
    may follow it}} of every other committed run of the phase."""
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


def rerun_why(name: str, others: dict) -> list[str]:
    """Why "Stopped runs and reruns" leaves the run `name` unjudged: the run judged is the first that completes
    with nothing under "No verdicts", and there is one rerun in all."""
    earlier = [n for n in sorted(others) if n < name]
    out = []
    first = next((n for n in earlier if not [x for x in others[n]["why"] if x != NO_ACTIVITY]), None)
    if first:
        out.append(f"the run judged is {first}, an earlier one that completes with nothing under \"No verdicts\"")
    final = next((n for n in earlier if others[n]["final"]), None)
    if final and final != first:
        out.append(f"{final}, an earlier run, completed with no breach of the activity rule, the registered build, "
                   "files, prompts, design and manifest settings, and a known negative that failed or could not be "
                   "judged, so it is not run again")
    if len(earlier) > 1:
        out.append(f"{len(earlier)} earlier runs of the phase are committed ({', '.join(earlier)}), and there is one "
                   "rerun in all")
    return out


def analyse(run_dir: Path) -> dict:
    """The run loaded, gated and judged: {"data", "others", "judgement"}."""
    data = load(run_dir)
    why = gates(run_dir, data)
    others = other_runs(run_dir)
    why += rerun_why(run_dir.resolve().name, others)
    elsewhere = {a for x in others.values() for a in x["failing"]}
    return {"data": data, "others": others, "judgement": J.judge(data, why, elsewhere)}


# ------------------------------------------------------------------ the report ----
def part(title: str, body: list[str]) -> list[str]:
    return ["", f"## {title}", ""] + body


def head_lines(run_dir: Path, data: dict) -> list[str]:
    every = R.SUB_BLOCKS * len(ARMS) * len(data["order"])
    return [f"# Phase R, {run_dir.name}: {len(data['tab'])} of {every} requests counted", ""] + \
        [f"- {n}" for n in data["notes"]]


def verdict_lines(judgement: dict) -> list[str]:
    if not judgement["gated"]:
        return part("Verdicts", ["- computed: no reason under \"No verdicts\" holds"])
    return part("No verdicts", [f"- {x}" for x in judgement["why_gated"]])


def activity_lines(run_dir: Path) -> list[str]:
    text = D.read_text(run_dir / "ACTIVITY.txt") or ""
    return part("Activity on the host (ACTIVITY.txt, as written)", [f"    {x}" for x in text.splitlines()])


def arm_run_lines(data: dict) -> list[str]:
    body = ["Every retried sub-block (a retried arm-run is compared within its own sub-block):"]
    retried = [(k, x) for k, x in data["runs"].items() if k[0] != "sq1"]
    for (rnd, arm, s), x in sorted(retried, key=lambda kv: (ROUNDS.index(kv[0][0]), kv[0][2], ARMS.index(kv[0][1]))):
        if data["counted"].get((arm, s)) == rnd:
            state = "counted"
        else:
            state = f"not counted ({x['why'] or 'the retry rule does not make this arm-run'})"
        body.append(f"- {rnd} {arm} sub-block {s}: {state}")
    if not retried:
        body.append("- none")
    body += ["", "Arm-runs not counted for a `Drafts may degrade` line, every round, by arm at two and four in "
                 "flight (at one in flight the line drops its request alone):", ""]
    body += [f"- {a}: {PR.degrade_runs(data, a)}" for a in ARMS if level(a) > 1]
    missing = [f"{a} sub-block {s}" for s in SUBS for a in ARMS if (a, s) not in data["counted"]]
    body += ["", f"Arm-runs with none counted after both retry rounds: {len(missing)}"
                 + (f" ({', '.join(missing)})" if missing else "")]
    return part("Arm-runs", body)


def request_lines(data: dict, judgement: dict) -> list[str]:
    body = [f"- not counted: {a['round']} {a['arm']} sub-block {a['block']} {a['tag']}: {a['why']}"
            for a in data["not_counted"]]
    gone = judgement["left_out"]
    body.append(f"- prompts left out of every thinking-off comparison: {len(gone)}")
    body += [f"  - {t}: {', '.join(gone[t])}" for t in sorted(gone)]
    return part("Requests", body)


def crash_lines(judgement: dict, others: dict) -> list[str]:
    rows = []
    for arm, x in judgement["crash"].items():
        outcome = "fails" if x["failing"] else "does not fail"
        if x["rests_on_unreadable"]:
            outcome += " (rests only on crashes whose kernel log could not be read)"
        rows.append([arm, x["against"], x["own"], x["base"], x["tokens"], x["base_tokens"], X.num(x["p"]), outcome,
                     x["unreadable"]])
    body = X.table(["arm", "against", "own D and O", "baseline's D and O", "own prompt tokens",
                    "baseline's prompt tokens", "p", "outcome", "own with the kernel log unreadable"], rows)
    used = judgement["gated"] or judgement["kn"]["holds"] is not True
    body += ["", "The phase's other committed runs (their failing arms "
                 + ("count in the settings below" if used else "count in no setting of this run") + "):", ""]
    for name, x in others.items():
        line = f"- {name}: fails the crash rule: {', '.join(x['failing']) or 'no arm'}"
        if x["unreadable"]:
            line += f" (resting only on crashes whose kernel log could not be read: {', '.join(x['unreadable'])})"
        line += f"; reasons for no verdicts: {len(x['why'])}" + (f", the first: {x['why'][0]}" if x["why"] else "")
        body.append(line)
    if not others:
        body.append("- none")
    return part("The crash rule (each MTP arm against its condition's baseline, every round)", body)


def kn_lines(judgement: dict) -> list[str]:
    kn = judgement["kn"]
    body = [f"- {kn['state']}: {kn['differ']} of {kn['pairs']} judged pairs of arm and prompt differ between "
            f"sub-blocks (at most {100 * R.KN_SHARE:g} % of those judged may)"]
    for arm, x in kn["arms"].items():
        body.append(f"- {arm}: {x['judged_pairs']} pairs judged, {len(x['differing'])} differ, {x['not_judged']} "
                    f"prompts not judged" + ("" if x["judged"] else "; the arm is left out"))
        body += [f"  - differs: {t}" for t in x["differing"]]
    return part("The known negative (the four thinking-off arms)", body)


def verdict_text(c: dict, cond: dict) -> str:
    if not c["judged"]:
        s = f"not judged: {c['why']}"
    elif c["family"] == "E":
        s = ("faster" if c["shown"] else "not shown faster") + \
            (", by more than 1 %" if c["eligible"] else ", not shown by more than 1 %")
    elif c["family"] == "W":
        s = "shown no more than 2 % slower" if c["shown"] else "not shown to be within 2 %"
    else:
        s = "shown more than 2 % slower" if c["shown"] else "not shown more than 2 % slower"
    if cond["d_read" if c["family"] == "D" else "w_read"] is False and c["family"] in ("D", "W"):
        s += "; not read by the decision"
    return s


def family_lines(judgement: dict) -> list[str]:
    body = []
    for family, text in FAMILY_TEXT.items():
        rows = [[c["cond"], f"{R.KEY_TEXT[c['keys'][0]]} over {R.KEY_TEXT[c['keys'][1]]}", X.ratio(c["m"]),
                 X.interval(c), X.units(c), X.num(c["df"], ".1f"), X.kept_in(c),
                 verdict_text(c, judgement["conditions"][c["cond"]])]
                for c in judgement["comparisons"] if c["family"] == family]
        body += X.section(f"Family {family}: {text}",
                          X.table(["condition", "comparison", "ratio", "interval", "over", "df",
                                   "with the removed sub-blocks kept in", "verdict"], rows))
    return part("The families", body[1:])


def setting_lines(judgement: dict, cond: str) -> list[str]:
    e = judgement["conditions"][cond]
    if e["decided"]:
        body = [f"- setting: {R.KEY_TEXT[e['setting']]} (decided)"]
    elif e["setting"] == "old1":
        body = ["- no decision: the old file at depth 1 stays, and the setting was not decided here"]
    else:
        body = ["- no decision: the old file at depth 1 fails the crash rule, so requests run without speculation "
                "until a registered rerun"]
    if e["decided"] and e["setting"] == "new1":
        body.append("- the new file at depth 1 is chosen, which does not show it within 2 % of depth 2: D can only "
                    "show it more than 2 % slower")
    for family, key, unread in (("C", "old1", "shown"), ("D", "new1", "judged"), ("W", "new1", "shown")):
        c = J.find(judgement["comparisons"], family, cond, key)
        said = verdict_text(c, e) if c["judged"] else f"not judged, read as not {unread}: {c['why']}"
        if not c["judged"] and family != "C" and e["d_read" if family == "D" else "w_read"] is False:
            said += "; not read by the decision"
        body.append(f"- {family}: {said}")

    def names(keys) -> str:
        return ", ".join(R.KEY_TEXT[k] for k in J.MTP_KEYS if k in keys) or "none"
    body.append(f"- eligible: {names({k for k, v in e['eligible'].items() if v})}")
    body.append(f"- failing the crash rule, as the decision was told: {names(e['failing'])}")
    body.append(f"- not judged against no speculation for want of sub-blocks or prompts: {names(e['unjudged'])}")
    rows = [[R.KEY_TEXT[k], *(x["counted"][r] for r in J.RULES), *(x["listed"][r] for r in J.RULES)]
            for k, x in e["collapses"].items()]
    body += ["", "Collapses of each arm, by rule:", ""]
    body += X.table(["arm", *(f"counted, {r}" for r in J.RULES), *(f"listed, {r}" for r in J.RULES)], rows)
    body += ["", "Sub-blocks each comparison lost to counted collapses:", ""]
    body += [f"- {family} ({R.KEY_TEXT[key]}): {', '.join(map(str, lost)) or 'none'}"
             for (family, key), lost in e["lost"].items()]
    return ["", f"### {COND_TEXT[cond]}", ""] + body


def settings_lines(judgement: dict) -> list[str]:
    body = ["Each setting is for temperature 0, prompts of Phase H's kind and responses of up to 2,048 tokens. "
            "Numbers in flight other than one, two and four, and thinking off above one request in flight, were not "
            "measured."]
    for cond in R.CONDITIONS:
        body += setting_lines(judgement, cond)
    got = judgement["conditions"].values()
    # no speculation is measured on the new file (the baseline arms), so only the old file at depth 1 needs the old
    if all(x["decided"] and x["setting"] != "old1" for x in got):
        body += ["", "Every condition ends on the new file: no setting needs the old file, which stays on disk."]
    return part("The settings", body)


def prediction_lines(judgement: dict) -> list[str]:
    body = []
    for p in judgement["predictions"]:
        if p["held"] is None:
            said = "not predicted" if p["why"] == "not predicted" else f"not scored: {p['why']}"
        else:
            said = f"{'correct' if p['held'] else 'wrong'} ({p['got']})"
        body.append(f"- {p['n']}, {p['what']}: {said}")
    return part("Predictions", body)


def reading(run_dir: Path) -> int:
    got = analyse(run_dir)
    data, judgement = got["data"], got["judgement"]
    lines = head_lines(run_dir, data) + verdict_lines(judgement) + activity_lines(run_dir) + arm_run_lines(data) \
        + request_lines(data, judgement) + crash_lines(judgement, got["others"]) + kn_lines(judgement) \
        + family_lines(judgement) + settings_lines(judgement) + prediction_lines(judgement)
    described, grades_why = X.render(data, run_dir, judgement)
    print("\n".join(lines + described))
    if grades_why:
        print(f"\nThe grades were refused: {grades_why}.")
    return 1 if (judgement["gated"] or grades_why) else 0


def scrub(text: str) -> str:
    """The report without a home directory's name, an e-mail address or an IP address: records and ACTIVITY.txt
    can hold them, and the report is published."""
    text = re.sub(r"/home/[^/\s'\"]+", "/home/<user>", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", "<e-mail>", text)
    return re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<address>", text)


def crashed() -> int:
    traceback.print_exc(file=sys.stderr)
    print(f"r_report.py crashed: exit {CRASHED}, not a report", file=sys.stderr)
    return CRASHED


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: r_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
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
        print("usage: r_report.py RUN_DIR | --retries 1|2 RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    if not (run_dir / "ACTIVITY.txt").exists():
        print(f"r_report.py: {run_dir.name} has no ACTIVITY.txt. The activity rule is read before the report is "
              "first printed (Phase R, \"Activity during the run\"); nothing is printed", file=sys.stderr)
        return 1
    # the whole report is written to a buffer and printed only once it is complete
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = reading(run_dir)
    except (Exception, SystemExit):  # noqa: BLE001 - a crash is the report's, never a result
        return crashed()
    sys.stdout.write(scrub(buf.getvalue()))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
