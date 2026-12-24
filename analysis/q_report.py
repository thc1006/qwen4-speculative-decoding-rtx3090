"""Phase Q's families on a run, as PREREGISTRATION.md's Phase Q section states them.

    python3 analysis/q_report.py RUN_DIR [--fallback]
    python3 analysis/q_report.py --retries N RUN_DIR
        the requests bench/run_d.sh sends again in retry round N (1 after the square, 2 after the
        first round): one line per arm-run, `ARM BLOCK TAG,TAG,...`, the arm-run's requests with
        no counted attempt so far, in the prompt file's order. An arm-run whose round-N directory
        exists has run that round and is not listed again.

RUN_DIR holds the runner's arm-runs, `sq1/<arm>__rep<b>.json` and the retry rounds'
`retry_<arm>_rep<b>/<arm>__rep0.json` and `retry2_...`, each with its rows. The report reads them
into a table (arm, block, tag) -> the first counted row in round order, a row counting under
Phase I's rules for a streamed request (analysis/i_report.py `row_problem`, read for the arm's
Phase N arm) on a server that completed its warm-up first, and computes:

- KN1, reproducibility: within each arm, a prompt's texts across the blocks where its request
  enters KN1 by the runner's record of the exclusion rule (`kn1_excluded` false: neither a retry
  round's, nor a second attempt, nor on a server after its arm-run's first; a row without the
  field does not enter). Pooled over the arms judged, at most 1 % of judged pairs may differ. A
  real failure withholds every verdict of G, R and D; an arm that cannot be judged (too few
  blocks, or more than 10 prompts not judged) withholds only that arm and the comparisons that
  use it.
- KN2, the A/A: arm 2 against arm 1 at 99 %, a closed interval that must contain 1. A failure,
  or KN2 not judged, withholds every verdict.
- KN3, the pipeline: arm 8's texts against Phase N's depth-2 texts, at least 99 % of judged
  prompts equal. Not a gate: a failure voids only arm 8's rate against Phase N's arm.
- G: arms 3 to 7 against arm 1 at 99 %; eligible when the lower bound is above 1.01.
- R: arms 3, 5, 6 and 7 against arm 4, each a one-sided t test of the mean log ratio against
  ln(1/0.98) with Welch-Satterthwaite degrees of freedom; Holm at a family-wise 0.025 with m
  fixed at 4 (3 under the fallback, arm 7 dropped); a comparison not judged takes p = 1 and stays
  in m.
- D: D1, arm 6 over arm 4, and D2, arm 7 over arm 5, at 97.5 % (D1 alone at 95 % under the
  fallback).
- The setting: unchanged and undecided when the verdicts are withheld or G2 (arm 4) is not judged;
  otherwise, among the alternatives Holm rejects that are eligible in G, the one with the highest
  G estimate; else depth 2 greedy, if eligible; else the eligible arm with the highest G estimate;
  else no speculation, if every comparison of G is judged, and otherwise unchanged and undecided.

The estimator is Phase H's (analysis/a_report.py's `combined`): each prompt's log ratio averaged
over blocks, then over prompts, with a prompt and a block term. A prompt is left out of every
comparison of G, R and D if any counted request of arms 1 to 7 (1 to 6 under the fallback) fails
Phase A's 32-token or ending rule, and out of KN2 if one of arm 1 or arm 2 does; a prompt kept
needs 5 of 8 blocks (4 of 6); a comparison is judged with at most 10 prompts left out.

The design, and with it the fallback, is the one Phase Q's section registers (bench/q_plan.py
`design`); `--fallback` is accepted only when it agrees. `analyse` adds the whole-run gates, the
material, the server gate, each request's sampling, the crash rule, the scoring of every
prediction and the described items (bench/Q_HARNESS.md, item 6).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import i_report as IR  # noqa: E402
import m_report as M  # noqa: E402
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import p_report as PR  # noqa: E402

ROUNDS = ("sq1", "retry", "retry2")
_QPLAN = None


def q_plan():
    """bench/q_plan.py, imported when first needed: what an arm's name means."""
    global _QPLAN
    if _QPLAN is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("q_plan_for_report", ROOT / "bench" / "q_plan.py")
        _QPLAN = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_QPLAN)  # type: ignore[union-attr]
    return _QPLAN

ARMS = ("baseline-u4897f07-mtp1207-t1", "baseline-u4897f07-mtp1207-t1-s43", "spec-mtpe-n1-u4897f07-mtp1207-t1",
        "spec-mtpe-n2-u4897f07-mtp1207-t1", "spec-mtpe-n3-u4897f07-mtp1207-t1",
        "spec-mtpe-n2-u4897f07-mtp1207-t1-prob", "spec-mtpe-n3-u4897f07-mtp1207-t1-prob",
        "spec-mtpe-n2-u4897f07-mtp1207")
ARM = {i + 1: a for i, a in enumerate(ARMS)}
T1_ARMS = tuple(ARM[i] for i in range(1, 8))
FALLBACK_DROP = (ARM[7], ARM[8])
ALPHA = 0.05
G_LEVEL = 1 - ALPHA / 5
D_LEVEL = 1 - ALPHA / 2
D_LEVEL_FALLBACK = 1 - ALPHA
KN2_LEVEL = 0.99
R_ALPHA = 0.025
R_M, R_M_FALLBACK = 4, 3
MARGIN = 1 / 0.98
ELIGIBLE = 1.01
KN_SHARE = 0.01
MAX_OUT = 10
SHORT = 32
G_ARMS = (3, 4, 5, 6, 7)
R_ALTS = {"R1": 3, "R2": 5, "R3": 6, "R4": 7}


def text_of(r: dict) -> str:
    return hashlib.sha256(((r.get("reasoning_content") or "") + "\x00" + (r.get("content") or "")).encode()).hexdigest()


def ok(r: dict) -> bool:
    return ((r.get("predicted_n") or 0) >= SHORT and r.get("finish_reason") in ("length", "stop")
            and (r.get("predicted_ms") or 0) > 0)


def record_path(run_dir: Path, rnd: str, arm: str, block: int) -> Path:
    if rnd == "sq1":
        return run_dir / "sq1" / f"{arm}__rep{block}.json"
    return run_dir / f"{rnd}_{arm}_rep{block}" / f"{arm}__rep0.json"


def prompt_meta() -> tuple[list[str], dict]:
    return H.prompt_meta()


# ---- the server gate -----------------------------------------------------------------
BUILD = NR.BUILD


def server_problem(srv: dict, arm: str, man: dict, want: dict | None, mapped0) -> str | None:
    """Why a server's answered requests do not count, or None: Phase N's checks of a counted request's server
    (Phase H's: the build's commit, libraries and mapped objects, the argv the report derives, the environment,
    the CPUs, one slot, the MTP parameters; then the warm-up, Qwen4's file, its architecture and the draft
    context), read for the arm's Phase N arm at its depth, a `-prob` arm's `--spec-draft-sampling
    probabilistic` checked and read back to `greedy` first."""
    q = q_plan().arm_spec(arm)
    argv = list(srv.get("argv") or [])
    at = [i for i in range(len(argv) - 1) if argv[i] == "--spec-draft-sampling"]
    want_ds = "probabilistic" if q["draft_sampling"] == "probabilistic" else "greedy"
    if len(at) != 1 or argv[at[0] + 1] != want_ds:
        return f"its argv does not run --spec-draft-sampling {want_ds} once"
    argv[at[0] + 1] = "greedy"
    f = man.get("alt_target")
    why = H.server_problem({**srv, "argv": argv}, q["n_arm"], dict(man, target=f), want, mapped0)
    if why:
        return why
    w = srv.get("warmup")
    if not (isinstance(w, dict) and w.get("ok") is True):
        return f"its server completed no warm-up request before it ({w!r})"
    ident = srv.get("server_identity") or {}
    if not M.same_path(ident.get("model_path"), f):
        return f"its server log names the model {ident.get('model_path')!r}, not Qwen4's file {f!r}"
    arch = NP.files()["qwen4"]["architecture"]
    if ident.get("arch") != arch:
        return f"its server log names the architecture {ident.get('arch')!r}, not its file's {arch!r}"
    draft = ident.get("mtp_draft_model")
    if q["depth"]:
        if not M.same_path(draft, f):
            return f"its log creates the MTP draft context against {draft!r}, not Qwen4's file {f!r}"
    elif draft:
        return f"a baseline whose log creates an MTP draft context, against {draft!r}"
    return None


def build_context() -> tuple[dict | None, str | None, str | None, str | None]:
    """(what the runner records of the build when it is the record's, the build's tree, the record's registered
    sha256, why not)."""
    build, reg_record, why = NR.read_build()
    if build is None:
        return None, None, None, why
    return NR.expected(build), build["tree"], reg_record, None


def row_why(row: dict, arm: str, servers: dict, meta: dict, why_srv: dict | None = None) -> str | None:
    """Why an answered request does not count, or None: its server passes the server gate (`why_srv`, by
    instance; the warm-up alone when none is given) and Phase I's rules for a streamed request, read for the
    arm's Phase N arm."""
    k = row.get("server_instance")
    if k not in servers:
        return f"no record of its server instance {k}"
    if why_srv is not None and why_srv.get(k):
        return f"its server: {why_srv[k]}"
    w = servers[k].get("warmup")
    if not isinstance(w, dict) or w.get("ok") is not True:
        return f"its server completed no warm-up request before it ({w!r})"
    return IR.row_problem(row, q_plan().arm_spec(arm)["n_arm"], meta) or sampling_problem(row, arm, servers[k])


def sampling_problem(row: dict, arm: str, srv: dict) -> str | None:
    """Why a request did not run with its registered sampling, or None: its `-lv 4` sampling line (the runner's
    `log_sampling`) against its arm's body (bench/q_probe.py's `param_mismatch`; an absent line is a mismatch),
    after the row's own record of the body it sent (`sampling`) against the arm's, and its server's /props
    against the file's sampling and llama.cpp's off switches (bench/q_plan.py `props_problem`). Each reason
    starts with "sampling:", which the report counts."""
    QPL = q_plan()
    body = QPL.body_fields(arm)
    wbad = QPL.QP.param_mismatch(body, srv.get("log_sampling_warmup"))
    if wbad:
        return f"sampling: its server's warm-up sampling line is not the arm's body's: {'; '.join(wbad)}"
    if row.get("sampling") != body:
        return f"sampling: its row records the body {row.get('sampling')!r}, not its arm's {body!r}"
    bad = QPL.QP.param_mismatch(body, row.get("log_sampling"))
    if bad:
        return f"sampling: its -lv 4 sampling line is not its body's: {'; '.join(bad)}"
    p = QPL.props_problem(srv.get("props_sampling"))
    return f"sampling: {p}" if p else None


def square(run_dir: Path) -> list[list[str]]:
    man = run_dir / "sq1" / "manifest.json"
    try:
        sched = json.loads(man.read_text(encoding="utf-8")).get("schedule")
    except (OSError, ValueError) as e:
        raise SystemExit(f"{man} cannot be read: {e}")
    if not (isinstance(sched, list) and sched and all(isinstance(r, list) for r in sched)):
        raise SystemExit(f"{man} holds no schedule")
    return sched


def records(run_dir: Path, rounds=ROUNDS) -> dict:
    """{(round, arm, block): the arm-run's record} for every arm-run of the square's schedule that has one."""
    out = {}
    for rnd in rounds:
        for b, row in enumerate(square(run_dir)):
            for arm in row:
                try:
                    out[(rnd, arm, b)] = json.loads(record_path(run_dir, rnd, arm, b).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
    return out


def attempts(run_dir: Path, rounds=ROUNDS, meta: dict | None = None, gate: bool = True) -> list[dict]:
    """Every attempt of every arm-run in the square's schedule, in round order: each answered request counted or
    not (the server gate, the warm-up, Phase I's row rules; with `gate` False the server gate is not read), and
    each crash, with the prompt tokens every attempt sent (Phase H's `attempt_tokens`) for the crash rule."""
    meta = prompt_meta()[1] if meta is None else meta
    recs = records(run_dir, rounds)
    want = mapped0 = man = None
    if gate:
        man = json.loads((run_dir / "sq1" / "manifest.json").read_text(encoding="utf-8"))
        want = build_context()[0]
        mapped0 = next((D.mapped_sig(s) for r in recs.values() for s in r.get("servers") or []
                        if "error" not in D.mapped_sig(s)), None)
    out = []
    for (rnd, arm, b), res in recs.items():
        servers = {s.get("instance"): s for s in res.get("servers") or []}
        why_srv = ({k: server_problem(s, arm, man, want, mapped0) for k, s in servers.items()} if gate else None)
        for r in res.get("rows") or []:
            why = row_why(r, arm, servers, meta, why_srv)
            out.append({"round": rnd, "arm": arm, "block": b, "tag": r.get("tag"), "row": r, "answered": True,
                        "crash": None, "attempt": r.get("attempt"), "instance": r.get("server_instance"),
                        "since_ready_s": r.get("since_ready_s"), "kind": (meta.get(r.get("tag")) or {}).get("kind"),
                        "level": None, "ok": why is None, "why": why or ""})
        for c in res.get("crashed") if isinstance(res.get("crashed"), list) else []:
            out.append({"round": rnd, "arm": arm, "block": b, "tag": c.get("tag"), "row": None, "answered": False,
                        "crash": c, "attempt": c.get("attempt"), "instance": c.get("server_instance"),
                        "since_ready_s": c.get("since_ready_s"), "kind": (meta.get(c.get("tag")) or {}).get("kind"),
                        "level": None, "ok": False, "why": "crashed"})
    weigh(out)
    return out


def weigh(att: list[dict]) -> list[str]:
    """Each sending's prompt tokens as Phase N weighs them for the crash rule: Phase H's counts
    (`attempt_tokens`: a crash not sent weighs none), Phase I's rows that give none (`fill_rows`), and a crash
    moved back to a broken stream (`found_by`) weighing nothing of its own when the stream's row counts the
    sending (`sent_once`). The notes."""
    notes: list[str] = []
    H.attempt_tokens(att, notes)
    IR.fill_rows(att, notes)
    IR.sent_once(att, notes)
    return notes


# ---- the crash rule ------------------------------------------------------------------
def crash_rule(att: list[dict]) -> dict:
    """Phase I's crash rule as Phase N applied it: each MTP arm of arms 3 to 7 against arm 1, the baseline at
    the same sampling, its own (D and O) crashes against the baseline's over the run, weighted by the prompt
    tokens each sent, one-sided exact binomial at 0.05 (analysis/g_report.py `crash_rule`). Arm 8 has no
    baseline in Phase Q: its crashes are listed and void nothing."""
    out = {}
    base = ARM[1]
    for n in G_ARMS:
        arm = ARM[n]
        names = {base: G.BASE, arm: G.MTP[1]}
        mine = [dict(x, arm=names[x["arm"]]) for x in att if x["arm"] in names]
        out[arm] = {**G.crash_rule(mine)[G.MTP[1]], "against": base}
    return out


def crash_classes(att: list[dict]) -> dict:
    """{arm: {class: count}} of every crash, the class the crash rule counts it as (`crash_counts_as`)."""
    out: dict = {}
    for x in att:
        if x["crash"] is None:
            continue
        cls = G.crash_counts_as(x["crash"], G.BASE if x["arm"] in (ARM[1], ARM[2]) else x["arm"]) or "unread"
        out.setdefault(x["arm"], {}).setdefault(cls, 0)
        out[x["arm"]][cls] += 1
    return out


# ---- the run's material --------------------------------------------------------------
def manifest_want(arms: list[str], design: str, square_: bool, block: int | None = None,
                  round_: int = 0) -> dict:
    """The fields a run's manifest must hold: Phase N's settings on Qwen4's file alone, Phase Q's sampling per
    arm, no trace, the registered hang; the square's seed, design and schedule, or a retry round's block."""
    QPL = q_plan()
    want = {"prompt_set": "h100", "prompt_file": NR.PROMPT_REL, "max_tokens": NP.CAP, "logprobs": False,
            "cache_prompt": "off", "concurrency": 1, "think": "on", "ignore_eos": False, "log_args": ["-lv", "4"],
            "common_args": list(A.COMMON), "hardcap_suffix": None, "load_pilot": False, "graph_debug": False,
            "port": D.PORT, "pilot_set": None, "resume": True, "kv": "q8_0", "ctx": str(D.CTX),
            "arms": {a: D.flags_of(QPL.arm_spec(a)["n_arm"]) for a in arms}, "bin_suffix": NB.SUFFIX,
            "arm_build": {a: BUILD for a in arms}, "stream": True, "arm_streamed": {a: True for a in arms},
            "request_body": NR.REQUEST_BODY, "client_cpus": NR.CLIENT_CPUS, "model_suffix": NP.SUFFIX4,
            "request_limits": {"all": NP.HANG_S}, "q_run": True, "q_design": design, "q_round": round_,
            "arm_sampling": {a: QPL.body_fields(a) for a in arms},
            "arm_draft_sampling": {a: QPL.arm_spec(a)["draft_sampling"] for a in arms},
            "arm_env": {}, "llama_trace": False, "temperature": None, "seed": None,
            "arm_concurrency": {a: 1 for a in arms}, "arm_ctx": {a: str(D.CTX) for a in arms},
            "registered_tags": prompt_meta()[0]}
    if square_:
        want.update({"schedule_seed": QPL.Q.SEED, "order_mode": "williams", "repeats": len(QPL.blocks(design)),
                     "only_tags": None, "block": None, "schedule": QPL.blocks(design)})
    else:
        want.update({"order_mode": "cyclic", "repeats": 1, "block": block})
    return want


def manifest_problems(man: dict, where: str, arms: list[str], design: str, square_: bool,
                      block: int | None = None, round_: int = 0) -> list[str]:
    """Every field of a manifest that differs from the registered run, the prompt file, the build and the model
    files aside (`material`)."""
    want = manifest_want(arms, design, square_, block, round_)
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    # every arm the one build's binary and Qwen4's file, each as the manifest names it (`material` holds both)
    want.update({"arm_server_bin": {a: sb.get(BUILD) for a in arms},
                 "arm_target": {a: man.get("alt_target") for a in arms}})
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}" for k, v in want.items()
           if man.get(k) != v]
    tags, listed = man.get("only_tags"), prompt_meta()[0]
    if not square_ and not (isinstance(tags, list) and tags and all(t in listed for t in tags)):
        out.append(f"{where} manifest only_tags is {tags!r}, not tags of the registered list")
    if set(sb) != {BUILD}:
        out.append(f"{where} manifest server_bin is {man.get('server_bin')!r}, not the one binary of {BUILD}")
    for k in ("n_build", "model2_suffix", "alt_target2", "p_run"):
        if man.get(k) is not None:
            out.append(f"{where} manifest names another phase's setting ({k})")
    gate = man.get("crash_gate")
    if not (isinstance(gate, list) and gate[:3] == ["bash", "bench/gpu_state.sh", "--expect-zeroed"]
            and len(gate) == 4 and gate[3] == man.get("offsets_zeroed")):
        out.append(f"{where} crash gate is {gate!r}, not the zeroed check against the clocks recorded at the zeroing")
    return out


def material(run_dir: Path) -> list[str]:
    """Every reason the run is not the registered one, which withholds every verdict: the registered design, each
    manifest's fields, the prompt file, the build (its record, commit, server and libraries) and Qwen4's files
    (Phase N's `material_problems`, Phase P's `model_problems`)."""
    out = []
    try:
        design = q_plan().design()
    except SystemExit as e:
        return [f"the registered design cannot be read: {e}"]
    QPL = q_plan()
    arms = list(QPL.FALLBACK_ARMS if design == "6x6" else QPL.ARMS)
    want, tree, reg_record, why = build_context()
    if why:
        out.append(why)
    reg_prompt = NR.registered_prompt_sha()
    found = [("sq1", run_dir / "sq1" / "manifest.json", arms, True, None, 0)]
    for rnd in ROUNDS[1:]:
        for d in sorted(run_dir.glob(f"{rnd}_*_rep*")):
            m = re.fullmatch(rf"{rnd}_(.+)_rep(\d+)", d.name)
            if m and m.group(1) in arms:
                found.append((d.name, d / "manifest.json", [m.group(1)], False, int(m.group(2)),
                              ROUNDS.index(rnd)))
    for where, f, a, sq, b, n in found:
        try:
            man = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out.append(f"{where}/manifest.json is missing or not JSON")
            continue
        out += manifest_problems(man, where, a, design, sq, b, n)
        out += NR.material_problems(man, where, want, tree, reg_prompt, reg_record)
        out += PR.model_problems(man, where)
    return out


RUN = "q1"
MARKERS = ("HANG.json", "DRIVER_GONE.json", "NO_WARMUP.json", "LOAD_STOPPED.json", "CRASH_GATE_FAILED")


def gates(run_dir: Path, att: list[dict]) -> tuple[list[str], list[str]]:
    """(every whole-run reason not to compute verdicts, those that are the run's material: its build and files),
    Phase N's and Phase P's gates read for Phase Q: the driver's end, a run and not a pilot, q1, the load
    pilot's passing control on this commit, nothing modified, the offsets zeroed and every check of the card
    the zeroed one, the kernel log read, the build's clone and record, Qwen4's two files, the clock check at the
    end, the offsets restored, no stop and no runner's stop marker; one reason common to half the square; and
    Phase N's load checks of each arm-run: a record of every arm-run of the square, the retry rounds' manifests
    against the square's files and offsets, each record's block, its crashes a list, its servers one record an
    instance naming Qwen4's file alone; and the reading of the activity rule (ACTIVITY.txt)."""
    why: list[str] = []
    material: list[str] = []
    if not (run_dir / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    env = D.read_text(run_dir / "env.txt") or ""
    if not re.search(r"^pilot: 0 ", env, re.M) or "pilot" in run_dir.resolve().parts:
        why.append("env.txt does not record a run that is not a pilot")
    m = re.search(r"^run: (\S+) ", env, re.M)
    if not m or m.group(1) != RUN:
        why.append(f"env.txt names run {m.group(1) if m else None!r}, not {RUN}")
    pc = re.search(r"^positive control: pass \S*/qload_\d{8}_\d{6} pilot commit ([0-9a-f]{40}) run commit "
                   r"([0-9a-f]{40})$", env, re.M)
    git = re.search(r"^git: ([0-9a-f]{40}) ", env, re.M)
    if not re.search(r"^git: [0-9a-f]{40} 0 modified tracked files$", env, re.M):
        why.append("env.txt does not record the run's commit with no tracked file modified")
    if not pc:
        why.append("env.txt records no passing control from a Phase Q load pilot")
    elif not (git and git.group(1) == pc.group(2)):
        why.append(f"env.txt's control was required at commit {pc.group(2)}, the run's "
                   f"{git.group(1) if git else 'is not recorded'}")
    else:
        why += [f"env.txt's control: {x}" for x in G.pilot_commit_problems(pc.group(1), pc.group(2))]
    man = D.read_json(run_dir / "sq1" / "manifest.json") or {}
    zg = man.get("offsets_zeroed")
    if not re.search(r"^offsets_zeroed: yes ", env, re.M) or \
            f"crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed {zg}" \
            not in env:
        why.append("env.txt does not record the offsets zeroed and every check of the card as the zeroed one")
    if not re.search(r"^kernel log: read by sudo -n journalctl -k before the run$", env, re.M):
        why.append("env.txt does not record that the kernel log was read before the run")
    build, rec, _ = NR.read_build()
    if not build or not re.search(rf"^build's clone: \S+  HEAD {build['commit']}  tree {build['tree']}  status: clean$",
                                  env, re.M):
        material.append("env.txt does not record the build's clone at the record's commit and tree with no file "
                        "modified")
    if not rec or not re.search(rf"^build's record: {re.escape(NB.RECORD_REL)} sha256 {rec}; \d+ files of 1 build, "
                                rf"0 differences$", env, re.M):
        material.append("env.txt does not record every file of the build with its record's sha256")
    reg = NR.registered_files()
    lines = {"qwen4": "new model file", "qwen4-second": "its second file"}
    if reg is None or any(not re.search(rf"^{re.escape(lines[k])}: {re.escape(reg[k][0])} sha256 {reg[k][1]} "
                                        rf"\({reg[k][2]} bytes\)$", env, re.M) for k in lines) \
            or not re.search(r"^model check: checked: 2 files, 2 distinct", env, re.M):
        material.append("env.txt does not record Qwen4's two files hashed against their registered sha256")
    if not (run_dir / "gpu_state_after.txt").exists():
        why.append("the clock-state check at the end of the run is not recorded")
    if not (run_dir / "ACTIVITY.txt").exists():
        why.append("no reading of the activity rule is recorded (ACTIVITY.txt)")
    for f in ("OFFSETS_NOT_RESTORED", "STOPPED.txt"):
        if (run_dir / f).exists():
            why.append(f"the run has {f}")
    for name in MARKERS:
        for f in sorted(run_dir.glob(f"*/{name}")):
            why.append(f"{f.parent.name} has {f.name}")
    common = common_reason([a for a in att if a["answered"]])
    if common:
        why.append(f"{common[1]} of {common[2]} first attempts answered do not count for one reason, "
                   f"'{common[0]}' (Phase D's \"Stopped runs\", per request)")
    why += record_problems(run_dir, man, material)
    return why + material, material


def record_problems(run_dir: Path, man: dict, material: list[str]) -> list[str]:
    """Phase N's load checks of every arm-run's record, a record of every arm-run of the square among them. A
    server whose log names another file than Qwen4's is the run's files, as Phase N reads it: it goes in
    `material`, which the known negatives' scoring reads, not in the list returned."""
    out = []
    keys = ("target_sha256", "target_files", "alt_target", "alt_target_files")
    f4 = man.get("alt_target")
    got = records(run_dir)
    out += [f"sq1 {arm} rep{b}: it has no record" for b, row in enumerate(square(run_dir)) for arm in row
            if ("sq1", arm, b) not in got]
    for (rnd, arm, b), res in got.items():
        where = f"{rnd} {arm} rep{b}"
        if rnd != "sq1":
            rman = D.read_json(record_path(run_dir, rnd, arm, b).parent / "manifest.json") or {}
            if [rman.get(x) for x in keys] != [man.get(x) for x in keys]:
                out.append(f"{where}: its manifest hashed other model files than sq1's")
            if rman.get("offsets_zeroed") != man.get("offsets_zeroed"):
                out.append(f"{where}: it ran against other zeroed clocks than sq1")
            if res.get("block") != b:
                out.append(f"{where}: its record names block {res.get('block')!r}")
        elif res.get("repeat") != b:
            out.append(f"{where}: its record names repeat {res.get('repeat')!r}")
        if not isinstance(res.get("crashed"), list):
            out.append(f"{where}: its crashes are not a list, as BENCH_RESUME=on writes them")
        inst = [s.get("instance") for s in res.get("servers") or []]
        if len(inst) != len(set(inst)):
            out.append(f"{where}: two server records share an instance ({inst})")
        for srv in res.get("servers") or []:
            ident = srv.get("server_identity") or {}
            for what, got in (("the model", ident.get("model_path")), ("its MTP draft context",
                                                                       ident.get("mtp_draft_model"))):
                if got and not M.same_path(got, f4):
                    material.append(f"{where} instance {srv.get('instance')}: its log names {what} {got!r}, not "
                                    f"Qwen4's file")
        want = 1 if res.get("rows") else 0
        if res.get("max_client_requests_in_flight") != want:
            out.append(f"{where}: its client had {res.get('max_client_requests_in_flight')!r} requests in flight, not "
                       f"{want}")
    return out


# ---- the predictions -----------------------------------------------------------------
G_LABEL = {"G1": 3, "G2": 4, "G3": 5, "G4": 6, "G5": 7}
PRED_G = re.compile(r"- (G[1-5]) \(([a-z0-9]+)/base\): range (\d+\.\d\d) to (\d+\.\d\d); "
                    r"(more than 1 % faster, predicted|no direction predicted)\.")
PRED_D = re.compile(r"- (D[12]) \(([a-z0-9]+)/([a-z0-9]+)\): (faster, predicted|slower, predicted|"
                    r"no direction predicted)\.")
PRED_R = re.compile(r"- R: (the setting stays at depth 2 with greedy drafts|the setting is not predicted)")
PRED_KN = {False: "- KN1, KN2 and KN3 hold.", True: "- KN1 and KN2 hold."}


def registered_predictions(sec: str | None = None, fallback: bool = False) -> dict | None:
    """{label: what its line predicts} from Phase Q's section, as analysis/q_predictions.py prints the list for
    the design (under the fallback no G5, no D2 and no KN3); None when a line is missing, given twice or not
    the design's."""
    sec = q_plan().section() if sec is None else sec
    g, d, r = PRED_G.findall(sec), PRED_D.findall(sec), PRED_R.findall(sec)
    want_g = sorted(k for k, n in G_LABEL.items() if not (fallback and n == 7))
    want_d = ["D1"] if fallback else ["D1", "D2"]
    if (sorted(x[0] for x in g) != want_g or sorted(x[0] for x in d) != want_d or len(r) != 1
            or sec.count(PRED_KN[fallback]) != 1 or sec.count(PRED_KN[not fallback]) != 0):
        return None
    out = {"KN": True, "R": r[0].startswith("the setting stays")}
    for lab, _, lo, hi, word in g:
        out[lab] = {"lo": float(lo), "hi": float(hi), "faster": word.startswith("more than")}
    for lab, _, _, word in d:
        out[lab] = None if word.startswith("no") else word.split(",")[0]
    return out


def score(fam: dict, sec: str | None = None, material: list[str] | None = None,
          fallback: bool = False) -> list[tuple[str, str]]:
    """Each registered prediction scored: the known negatives each on its own status (not scored when the run's
    material, its build or files, is not the registered one, as Phase N does), whatever else withholds the
    verdicts; a range on the point estimate rounded to two decimals (Phase N's `in_range`), a direction on the
    verdict, the setting on the decision; any but the known negatives not scored when verdicts are withheld or
    its comparison is not judged."""
    reg = registered_predictions(sec, fallback)
    if reg is None:
        return [("the predictions", "not scored: the section's list does not read, each line once")]
    out = []
    kn = {"KN1": None if fam["KN1"]["pairs"] == 0 else not fam["KN1"]["failed"], "KN2": fam["KN2"].get("holds")}
    if not fallback:
        kn["KN3"] = {"holds": True, "fails": False}.get(fam["KN3"]["status"])
    for k, v in kn.items():
        if material:
            out.append((f"{k} holds", f"not scored: {material[0]}"))
        else:
            out.append((f"{k} holds", "not scored: not judged" if v is None else ("correct" if v else "wrong")))
    if fam["withheld"]:
        out.append(("G, R and D", f"not scored: {fam['setting']['why']}"))
        return out
    for lab, n in G_LABEL.items():
        if lab not in reg:
            continue
        e = fam["G"].get(ARM[n])
        if e is None or not e.get("judged"):
            out.append((lab, "not scored: not judged"))
            continue
        x = math.exp(e["m"])
        ok = NP.in_range(x, reg[lab]["lo"], reg[lab]["hi"])
        res = (f"{x:.4f} rounds to {D.round2(x)}, {'within' if ok else 'outside'} {reg[lab]['lo']:.2f} to "
               f"{reg[lab]['hi']:.2f}: {'correct' if ok else 'wrong'}")
        if reg[lab]["faster"]:
            res += f"; more than 1 % faster: {'correct' if e['eligible'] else 'wrong'}"
        out.append((lab, res))
    if not reg["R"]:
        out.append(("R", "nothing to score: the setting is not predicted"))
    elif fam["setting"]["decision"] == "none":
        out.append(("R", f"not scored: {fam['setting']['why']}"))
    else:
        out.append(("R", "correct" if fam["setting"]["decision"] == ARM[4] else
                    f"wrong: the setting is {fam['setting']['decision']}"))
    for lab in ("D1", "D2"):
        if lab not in reg:
            continue
        e = fam["D"].get(lab)
        if reg[lab] is None:
            out.append((lab, "nothing to score: no direction is predicted"))
        elif e is None or not e.get("judged"):
            out.append((lab, "not scored: not judged"))
        else:
            out.append((lab, "correct" if e["verdict"] == reg[lab] else f"wrong: {e['verdict']}"))
    return out


def load(run_dir: Path, arms=ARMS, meta: dict | None = None, gate: bool = True) -> tuple[dict, int]:
    """(arm, block, tag) -> the first counted row in round order, and the number of blocks."""
    tab: dict = {}
    for a in attempts(run_dir, meta=meta, gate=gate):
        if a["ok"] and a["arm"] in arms:
            tab.setdefault((a["arm"], a["block"], a["tag"]), a["row"])
    return tab, len(square(run_dir))


def common_reason(att: list[dict]):
    """(reason, count, of) when, of the square's requests whose first attempt was answered, half or more do not
    count on it for one reason, a baseline's among them (analysis/g_report.py's rule); else None."""
    import re
    first = [a for a in att if a["round"] == "sq1" and a["attempt"] == 1]
    why: dict = {}
    for a in first:
        if not a["ok"]:
            why.setdefault(re.sub(r"\d+|'[^']*'|\{[^}]*\}|\[[^\]]*\]", "#", a["why"]), []).append(a["arm"])
    for k, arms in sorted(why.items(), key=lambda kv: -len(kv[1])):
        if len(arms) * 2 >= len(first) and any(a.startswith("baseline-") for a in arms):
            return k, len(arms), len(first)
    return None


def retries(run_dir: Path, n: int) -> list[tuple[str, int, list[str]]]:
    """(arm, block, tags) for retry round n: each arm-run's requests with no counted attempt in the rounds
    before it, in the prompt file's order."""
    order, meta = prompt_meta()
    att = attempts(run_dir, ROUNDS[:n], meta)
    att = [a for a in att if a["answered"]]
    common = common_reason(att)
    if common:
        raise SystemExit(f"{common[1]} of the square's {common[2]} requests whose first attempt was answered, a "
                         f"baseline's among them, do not count on it for one reason, '{common[0]}': it is the run's, "
                         f"and retries would repeat it")
    done = {(a["arm"], a["block"], a["tag"]) for a in att if a["ok"]}
    out = []
    for b, row in enumerate(square(run_dir)):
        for arm in row:
            if (run_dir / f"{ROUNDS[n]}_{arm}_rep{b}").exists():
                continue
            tags = [t for t in order if (arm, b, t) not in done]
            if tags:
                out.append((arm, b, tags))
    return out


def min_blocks(blocks: int) -> int:
    return 5 if blocks >= 8 else 4


def left_out(tab: dict, arms=T1_ARMS) -> set:
    return {t for (a, _, t), r in tab.items() if a in arms and not ok(r)}


def estimate(tab: dict, a: str, b: str, gone: set, level: float, blocks: int, units: list[str]) -> dict:
    """Phase H's estimator, a over b."""
    per: dict = {}
    for (arm, blk, t), ra in tab.items():
        if arm != a or t in gone:
            continue
        rb = tab.get((b, blk, t))
        if rb is None:
            continue
        per.setdefault(t, {})[blk] = math.log(ra["predicted_n"] / ra["predicted_ms"]) - math.log(
            rb["predicted_n"] / rb["predicted_ms"])
    need = min_blocks(blocks)
    kept = [t for t in units if t not in gone and len(per.get(t, {})) >= need]
    out = {"judged": len(kept) >= len(units) - MAX_OUT, "kept": len(kept), "level": level,
           "m": None, "se": None, "df": None, "lo": None, "hi": None}
    blks = sorted({x for t in kept for x in per[t]})
    if len(kept) < 2 or len(blks) < 2:
        out["judged"] = False
        return out
    pp = [st.mean(per[t].values()) for t in kept]
    pb = [st.mean([per[t][x] for t in kept if x in per[t]]) for x in blks]
    m, se, df = A.combined(pp, pb)
    lo, hi = A.interval(m, se, df, level)
    out.update(m=m, se=se, df=df, lo=lo, hi=hi)
    return out


def ratio(e: dict, k: str = "m") -> float | None:
    return None if e.get(k) is None else math.exp(e[k])


def verdict(e: dict, thr: float = 1.0) -> str:
    if not e["judged"]:
        return "not judged"
    if math.exp(e["lo"]) > thr:
        return "faster"
    if math.exp(e["hi"]) < 1.0:
        return "slower"
    return "not shown"


def contains_one(lo: float, hi: float) -> bool:
    """KN2's interval is closed: its ends count."""
    return lo <= 1.0 <= hi


def eligible(e: dict) -> bool:
    return bool(e.get("judged") and math.exp(e["lo"]) > ELIGIBLE)


def kn1(tab: dict, blocks: int, units: list[str], arms: list[str]) -> dict:
    """Reproducibility, judged per arm and pooled: (arm, prompt) pairs over the blocks where the
    request enters KN1 by the runner's record of the exclusion rule (`kn1_excluded` false)."""
    need = min_blocks(blocks)
    per_arm = {}
    pairs = differ = 0
    for a in arms:
        judged = diff = nj = 0
        for t in units:
            texts = [text_of(r) for (x, _, tt), r in tab.items() if x == a and tt == t
                     and r.get("kn1_excluded") is False]
            if len(texts) < need:
                nj += 1
                continue
            judged += 1
            diff += len(set(texts)) > 1
        arm_judged = nj <= MAX_OUT
        per_arm[a] = {"judged_pairs": judged, "differ": diff, "not_judged_prompts": nj, "judged": arm_judged}
        # arm 8, at temperature 0, is described and has KN3: it is not in the pooled share
        if arm_judged and a != ARM[8]:
            pairs += judged
            differ += diff
    share = differ / pairs if pairs else None
    return {"per_arm": per_arm, "pairs": pairs, "differ": differ, "share": share,
            "failed": share is not None and share > KN_SHARE, "not_judged_arms": [a for a, v in per_arm.items() if not v["judged"]]}


def kn3(tab: dict, n_texts: dict | None, blocks: int, units: list[str]) -> dict:
    """KN3 per prompt: arm 8's texts in the blocks where its request counted (at least 5 of 8,
    4 of 6) all equal Phase N's depth-2 text (`n_texts`: each prompt's sha256 of Phase N's one text over its six
    blocks, None where those differ), by the same `text_of` on both sides. Holds with at least 99 % of judged
    prompts equal; not judged with more than 10 prompts not judged. Not a gate: it voids arm 8's rate against Phase N's arm."""
    if n_texts is None:
        return {"status": "not judged", "why": "no Phase N texts", "judged": 0, "equal": 0}
    need = min_blocks(blocks)
    eq = judged = nj = 0
    differ = []
    for t in units:
        mine = [text_of(r) for (a, _, tt), r in tab.items() if a == ARM[8] and tt == t]
        if n_texts.get(t) is None or len(mine) < need:
            nj += 1
            continue
        judged += 1
        if all(x == n_texts[t] for x in mine):
            eq += 1
        else:
            differ.append(t)
    out = {"judged": judged, "equal": eq, "not_judged": nj, "differ": differ}
    if nj > MAX_OUT or not judged:
        return {**out, "status": "not judged"}
    return {**out, "status": "holds" if eq / judged >= 1 - KN_SHARE else "fails"}


def n_texts() -> dict | None:
    """{tag: sha256 of Phase N's depth-2 text (`text_of`), or None where its six blocks differ} from Phase N's
    committed records; None when they cannot be read."""
    QP = q_plan().QP
    seen: dict = {}
    try:
        for b in range(6):
            f = QP.N_RUN / "sq1" / f"{QP.ARM['n2']}__rep{b}.json"
            for r in json.loads(f.read_text(encoding="utf-8"))["rows"]:
                seen.setdefault(r["tag"], set()).add(text_of(r))
    except (OSError, ValueError, KeyError):
        return None
    return {t: (next(iter(v)) if len(v) == 1 else None) for t, v in seen.items()}


def holm(ps: dict, alpha: float, m: int) -> dict:
    """Holm's step-down at family-wise alpha with m fixed: the j-th smallest p (1-based) is rejected
    while every one before it was and p <= alpha / (m - j + 1)."""
    order = sorted(ps, key=lambda k: (ps[k], k))
    out = {k: False for k in ps}
    for j, k in enumerate(order, 1):
        if ps[k] <= alpha / (m - j + 1):
            out[k] = True
        else:
            break
    return out


def p_margin(e: dict) -> float:
    """One-sided p of `mean log ratio > ln(1/0.98)`, t with Welch-Satterthwaite df; p = 1 when the
    comparison is not judged."""
    if not e or not e.get("judged") or e.get("se") in (None, 0):
        return 1.0
    t = (e["m"] - math.log(MARGIN)) / e["se"]
    return 1.0 - A.t_cdf(t, e["df"])


def families(tab: dict, blocks: int, *, fallback: bool = False, failing: set | None = None,
             n_texts: dict | None = None, units: list[str] | None = None, gated: list[str] | None = None,
             judged_by: dict | None = None) -> dict:
    """The known negatives and families G, R and D. A comparison is not judged when an arm it uses fails the
    crash rule (`failing`) or cannot be judged under KN1, or when too few prompts are kept; every verdict is
    withheld when the run is not the registered one (`gated`), KN1 fails, or KN2 fails or is not judged.
    `fallback` is the registered design's (6x6: arms 7 and 8 dropped, m 3, D1 alone at 95 %, prompts left out
    for arms 1 to 6): `analyse` derives it from bench/q_plan.py's `design` and nothing else.
    `judged_by` is the run's families, for a recomputation over fewer prompts (`without_collapsed`, asked only
    where the run's verdicts stand): KN1, KN2 and the arms KN1 cannot judge are the run's, so no gate is judged
    again."""
    failing = set(failing or ())
    units = units if units is not None else sorted({t for _, _, t in tab})
    gone = left_out(tab, T1_ARMS[:6] if fallback else T1_ARMS)
    gone_kn2 = left_out(tab, (ARM[1], ARM[2]))
    k1 = kn1(tab, blocks, units, [ARM[n] for n in ARM if not (fallback and ARM[n] in FALLBACK_DROP)])
    if judged_by:
        k1 = judged_by["KN1"]
    out_arms = set(k1["not_judged_arms"]) | failing

    def usable(*nums):
        return all(ARM[n] not in out_arms for n in nums)

    def est(a, b, level, left=None):
        if not usable(a, b):
            return {"judged": False, "why": "an arm is not judged"}
        return estimate(tab, ARM[a], ARM[b], gone if left is None else left, level, blocks, units)

    # KN2 leaves out a prompt only for arm 1's or arm 2's counted requests
    kn2 = est(2, 1, KN2_LEVEL, gone_kn2)
    if kn2["judged"]:
        kn2["holds"] = contains_one(math.exp(kn2["lo"]), math.exp(kn2["hi"]))
    else:
        kn2["holds"] = None
    if judged_by:
        kn2 = judged_by["KN2"]
    withheld = bool(gated) or k1["failed"] or kn2["holds"] is not True
    k3 = ({"status": "not judged", "why": "arm 8 is dropped under the fallback", "judged": 0, "equal": 0}
          if fallback else kn3(tab, n_texts, blocks, units))
    fam: dict = {"KN1": k1, "KN2": kn2, "KN3": k3, "withheld": withheld, "left_out": sorted(gone),
                 "G": {}, "R": {}, "D": {}, "failing": sorted(failing), "fallback": fallback}
    if withheld:
        fam["setting"] = {"decision": "none", "why": "verdicts withheld: " + (
            f"the run is not the registered one ({gated[0]})" if gated else
            "KN1 failed" if k1["failed"] else "KN2 failed" if kn2["holds"] is False else "KN2 not judged")}
        return fam
    for n in G_ARMS:
        if fallback and ARM[n] in FALLBACK_DROP:
            continue
        e = est(n, 1, G_LEVEL)
        e["verdict"] = verdict(e)
        e["eligible"] = eligible(e)
        fam["G"][ARM[n]] = e
    m = R_M_FALLBACK if fallback else R_M
    alts = {k: v for k, v in R_ALTS.items() if not (fallback and ARM[v] in FALLBACK_DROP)}
    ps = {}
    for lab, n in alts.items():
        e = est(n, 4, 0.95)
        ps[lab] = p_margin(e)
        fam["R"][lab] = {"arm": ARM[n], "p": ps[lab], "judged": e.get("judged", False), "m": e.get("m")}
    rej = holm(ps, R_ALPHA, m)
    for lab in ps:
        fam["R"][lab]["shown_more_than_2_pct_faster"] = rej[lab]
    fam["R_m"] = m
    dl = D_LEVEL_FALLBACK if fallback else D_LEVEL
    for lab, (a, b) in (("D1", (6, 4)), ("D2", (7, 5))):
        if fallback and lab == "D2":
            continue
        e = est(a, b, dl)
        e["verdict"] = verdict(e)
        fam["D"][lab] = e
    fam["setting"] = setting(fam, usable(4))
    return fam


def setting(fam: dict, arm4_judged: bool) -> dict:
    g = fam["G"]
    if not arm4_judged or not g.get(ARM[4], {}).get("judged"):
        return {"decision": "none", "why": "G2 (depth 2 greedy against no speculation) is not judged: the setting is "
                                           "unchanged, undecided"}
    passed = [fam["R"][lab]["arm"] for lab in fam["R"] if fam["R"][lab]["shown_more_than_2_pct_faster"]
              and g.get(fam["R"][lab]["arm"], {}).get("eligible")]
    if passed:
        best = max(passed, key=lambda a: g[a]["m"])
        return {"decision": best, "why": "shown more than 2 % faster than depth 2 greedy under Holm, eligible"}
    if g[ARM[4]]["eligible"]:
        return {"decision": ARM[4], "why": "depth 2 greedy stays"}
    el = [a for a, e in g.items() if e.get("eligible")]
    if el:
        best = max(el, key=lambda a: g[a]["m"])
        return {"decision": best, "why": "depth 2 greedy is not eligible: the eligible arm with the highest estimate"}
    if not all(e.get("judged") for e in g.values()):
        return {"decision": "none", "why": "no arm is eligible and a comparison of G is not judged: the setting is "
                                           "unchanged, undecided"}
    return {"decision": "no speculation", "why": "no MTP arm is eligible"}


def report(fam: dict, crashes: dict | None = None, scores: list | None = None) -> str:
    L = ["# Phase Q report", ""]
    for arm, c in (crashes or {}).items():
        L.append(f"Crash rule {arm}: {c['own']} own crashes against {c['base']} of {c['against']}, p "
                 + ("n/a" if c["p"] is None else f"{c['p']:.4g}") + (", FAILS" if c["failing"] else ", passes"))
    k1 = fam["KN1"]
    L.append(f"KN1: {k1['differ']} of {k1['pairs']} judged pairs differ, pooled over arms 1 to "
             f"{6 if fam.get('fallback') else 7}; "
             + ("not judged" if not k1["pairs"] else "FAILED" if k1["failed"] else "holds")
             + (f"; not judged: {', '.join(k1['not_judged_arms'])}" if k1["not_judged_arms"] else ""))
    for a, c in k1["per_arm"].items():
        L.append(f"KN1 {a}: {c['differ']} of {c['judged_pairs']} pairs differ, {c['not_judged_prompts']} prompts "
                 f"not judged" + (" (described: arm 8 is not in the pooled share)" if a == ARM[8] else ""))
    kn2 = fam["KN2"]
    L.append("KN2: " + ("not judged" if not kn2.get("judged") else
                        f"{ratio(kn2):.4f} ({ratio(kn2, 'lo'):.4f} to {ratio(kn2, 'hi'):.4f}), "
                        + ("holds" if kn2["holds"] else "FAILS")))
    k3 = fam["KN3"]
    L.append(f"KN3: {k3['status']}, {k3.get('equal', 0)} of {k3.get('judged', 0)} judged prompts equal Phase N's"
             + ("" if k3["status"] != "fails" else "; arm 8's rate against Phase N's arm is void"))
    if fam["withheld"]:
        L.append(f"Verdicts withheld. {fam['setting']['why']}")
    else:
        for a, e in fam["G"].items():
            L.append(f"G {a}: " + (e["verdict"] if not e["judged"] else
                                    f"{ratio(e):.4f} ({ratio(e, 'lo'):.4f} to {ratio(e, 'hi'):.4f}), {e['verdict']}"
                                    + (", eligible" if e["eligible"] else "")))
        for lab, r in fam["R"].items():
            L.append(f"{lab} {r['arm']}: " + (f"{math.exp(r['m']):.4f} against depth 2 greedy, " if r["judged"] and
                                              r["m"] is not None else "not judged, ")
                     + f"p {r['p']:.4g}, " + ("shown more than 2 % faster" if r["shown_more_than_2_pct_faster"]
                                              else "not shown"))
        for lab, e in fam["D"].items():
            L.append(f"{lab}: " + (e["verdict"] if not e["judged"] else
                                   f"{ratio(e):.4f} ({ratio(e, 'lo'):.4f} to {ratio(e, 'hi'):.4f}), {e['verdict']}"))
        L.append(f"Setting: {fam['setting']['decision']} ({fam['setting']['why']})")
    # the predictions, the known negatives' among them, whether or not the verdicts are withheld
    for lab, res in scores or []:
        L.append(f"Prediction {lab}: {res}")
    return "\n".join(L) + "\n"


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: q_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        for arm, b, tags in retries(Path(argv[2]), int(argv[1])):
            print(f"{arm} {b} {','.join(tags)}")
        return 0
    if not argv:
        print(__doc__)
        return 2
    try:
        design = q_plan().design()
    except SystemExit as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if "--fallback" in argv and design != "6x6":
        print(f"refused: --fallback is the 6x6 design's, and Phase Q's section registers {design}", file=sys.stderr)
        return 2
    sys.stdout.write(analyse(Path(argv[0]), design=design))
    return 0


def described(att: list[dict], tab: dict) -> list[str]:
    """What the section describes beside the verdicts: the requests out of KN1, the collapses (Phase P's detector),
    and arm 2's texts against arm 1's (the seed's evidence)."""
    PP = PR.PP
    L = []
    out_kn1 = [a for a in att if a["answered"] and (not a["ok"] or a["row"].get("kn1_excluded") is not False)]
    L.append(f"Requests out of KN1: {len(out_kn1)}")
    L += [f"- {a['round']} {a['arm']} rep{a['block']} {a['tag']}: "
          + (a["row"].get("kn1_why") or f"does not count: {a['why']}") for a in out_kn1]
    hits = [(k, PP.collapse(r)) for k, r in tab.items()]
    hits = [(k, h) for k, h in hits if h]
    L.append(f"Collapses (Phase P's detector, described; G and the setting are computed again without their prompts "
             f"below, unless the verdicts are withheld): {len(hits)}")
    L += [f"- {a} rep{b} {t}: {h}" for (a, b, t), h in sorted(hits)]
    pairs = [(b, t) for (a, b, t) in tab if a == ARM[1] and (ARM[2], b, t) in tab]
    differ = sum(1 for b, t in pairs if text_of(tab[(ARM[1], b, t)]) != text_of(tab[(ARM[2], b, t)]))
    L.append(f"Seed check (described): arm 2's text differs from arm 1's in {differ} of {len(pairs)} pairs")
    return L


def n_rates() -> dict | None:
    """{tag: Phase N's depth-2 mean log decode rate over its six blocks}, None when its records cannot be read."""
    QP = q_plan().QP
    seen: dict = {}
    try:
        for b in range(6):
            f = QP.N_RUN / "sq1" / f"{QP.ARM['n2']}__rep{b}.json"
            for r in json.loads(f.read_text(encoding="utf-8"))["rows"]:
                seen.setdefault(r["tag"], []).append(math.log(r["predicted_n"] / r["predicted_ms"]))
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        return None
    return {t: st.fmean(v) for t, v in seen.items()}


def arm8_against_n(tab: dict, rates: dict | None, blocks: int, units: list[str]) -> tuple[float, int] | None:
    """Arm 8's decode rate over Phase N's depth-2 arm's: the exponential of the mean, over the prompts with
    `min_blocks` of arm 8's requests counted, of arm 8's mean log rate less Phase N's. None without either."""
    if rates is None:
        return None
    need = min_blocks(blocks)
    got = []
    for t in units:
        mine = [math.log(r["predicted_n"] / r["predicted_ms"]) for (a, _, tt), r in tab.items()
                if a == ARM[8] and tt == t]
        if len(mine) >= need and t in rates:
            got.append(st.fmean(mine) - rates[t])
    return (math.exp(st.fmean(got)), len(got)) if got else None


def analyse(run: Path, design: str = "8x8", n_texts_: dict | None = None, n_rates_: dict | None = None) -> str:
    """The report of a run: the whole-run gates and the material, the attempts read through the server gate and
    the sampling checks, the crash rule, the families for the registered design with what fails it, the
    predictions scored, and the described items. A function of the run's directory and the committed files it
    names: the same directory gives the same bytes."""
    fallback = design == "6x6"
    att = attempts(run)
    gated, mat = gates(run, att)
    mat = mat + material(run)
    gated = gated + [x for x in mat if x not in gated]
    tab: dict = {}
    for a in att:
        if a["ok"]:
            tab.setdefault((a["arm"], a["block"], a["tag"]), a["row"])
    crashes = crash_rule(att)
    failing = {a for a, c in crashes.items() if c["failing"]}
    fam = families(tab, len(square(run)), fallback=fallback, failing=failing,
                   n_texts=n_texts() if n_texts_ is None else n_texts_, gated=gated, units=prompt_meta()[0])
    out = report(fam, crashes, score(fam, material=mat, fallback=fallback))
    if gated:
        out += "".join(f"Not the registered run: {x}\n" for x in gated)
    out += "".join(f"Crashes of {arm}, by class: {c}\n" for arm, c in crash_classes(att).items())
    samp = [a for a in att if a["why"].startswith("sampling:")]
    out += f"Requests not counted for their sampling: {len(samp)}\n"
    out += "".join(f"- {a['round']} {a['arm']} rep{a['block']} {a['tag']}: {a['why']}\n" for a in samp)
    out += "\n".join(described(att, tab)) + "\n"
    if not fallback:
        got = arm8_against_n(tab, n_rates() if n_rates_ is None else n_rates_, len(square(run)), prompt_meta()[0])
        out += "Arm 8 against Phase N's depth-2 arm (described): " + (
            "void, KN3 does not hold" if fam["KN3"]["status"] != "holds" else
            "not read" if got is None else f"{got[0]:.4f} over {got[1]} prompts") + "\n"
    return out + without_collapsed(fam, tab, len(square(run)), fallback=fallback, failing=failing,
                                   units=prompt_meta()[0])


def without_collapsed(fam: dict, tab: dict, blocks: int, *, fallback: bool, failing: set,
                      units: list[str]) -> str:
    """G and the setting again without the prompts that hold a collapse (described, not judged). The run's KN1
    and KN2 stand (`families`, `judged_by`): the section asks for G and the setting, and leaving prompts out
    judges no gate again."""
    gone = {t for (_, _, t), r in tab.items() if PR.PP.collapse(r)}
    if not gone or fam["withheld"]:
        return ""
    nc = families({k: r for k, r in tab.items() if k[2] not in gone}, blocks, fallback=fallback, failing=failing,
                  units=[t for t in units if t not in gone], judged_by=fam)
    out = f"Without the {len(gone)} prompts that hold a collapse (described):\n"
    out += "".join(f"- G {a}: {e['verdict']}" + (f", {ratio(e):.4f}" if e.get("m") is not None else "") + "\n"
                   for a, e in nc["G"].items())
    return out + f"- setting: {nc['setting']['decision']}\n"


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
