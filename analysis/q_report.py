"""Phase Q's families on a run (~/qwen4-design/phase_q_memo.md, revision 5, section 6).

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
  prompts equal. Not a gate: a failure voids only arm 8's described items.
- G: arms 3 to 7 against arm 1 at 99 %; eligible when the lower bound is above 1.01.
- R: arms 3, 5, 6 and 7 against arm 4, each a one-sided t test of the mean log ratio against
  ln(1/0.98) with Welch-Satterthwaite degrees of freedom; Holm at a family-wise 0.025 with m
  fixed at 4 (3 under the fallback, arm 7 dropped); a comparison not judged takes p = 1 and stays
  in m.
- D: D1, arm 6 over arm 4, and D2, arm 7 over arm 5, at 97.5 % (D1 alone at 95 % under the
  fallback).
- The setting: unchanged and undecided when the verdicts are withheld or arm 4 is not judged;
  otherwise, among the alternatives Holm rejects that are eligible in G, the one with the highest
  G estimate; else depth 2 greedy, if eligible; else the eligible arm with the highest G estimate;
  else no speculation.

The estimator is Phase H's (analysis/a_report.py's `combined`): each prompt's log ratio averaged
over blocks, then over prompts, with a prompt and a block term. A prompt is left out of every
comparison if any counted request of arms 1 to 7 fails Phase A's 32-token or ending rule; a
prompt kept needs 5 of 8 blocks (4 of 6); a comparison is judged with at most 10 prompts left out.

Python 3 standard library only.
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
    return IR.row_problem(row, q_plan().arm_spec(arm)["n_arm"], meta)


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
                        "crash": None, "attempt": r.get("attempt"), "ok": why is None, "why": why or ""})
        for c in res.get("crashed") or []:
            out.append({"round": rnd, "arm": arm, "block": b, "tag": c.get("tag"), "row": None, "answered": False,
                        "crash": c, "attempt": c.get("attempt"), "ok": False, "why": "crashed"})
    H.attempt_tokens(out, [])
    return out


# ---- the crash rule ------------------------------------------------------------------
def crash_rule(att: list[dict]) -> dict:
    """Phase I's crash rule as Phase N applied it: each MTP arm of arms 3 to 7 against arm 1, the baseline at
    the same sampling, its own (D and O) crashes against the baseline's over the run, weighted by the prompt
    tokens each sent, one-sided exact binomial at 0.05 (analysis/g_report.py `crash_rule`). Arm 8 has no
    baseline in Phase Q: its crashes are listed, and void nothing beyond its own items."""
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
            "arm_env": {}, "llama_trace": False, "temperature": None, "seed": None}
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
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}" for k, v in want.items()
           if man.get(k) != v]
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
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


# ---- the predictions -----------------------------------------------------------------
G_LABEL = {"G1": 3, "G2": 4, "G3": 5, "G4": 6, "G5": 7}
PRED_G = re.compile(r"- (G[1-5]) \(([a-z0-9]+)/base\): range (\d+\.\d\d) to (\d+\.\d\d); "
                    r"(more than 1 % faster, predicted|no direction predicted)\.")
PRED_D = re.compile(r"- (D[12]) \(([a-z0-9]+)/([a-z0-9]+)\): (faster, predicted|slower, predicted|"
                    r"no direction predicted)\.")
PRED_R = re.compile(r"- R: (the setting stays at depth 2 with greedy drafts|the setting is not predicted)")
PRED_KN = "- KN1, KN2 and KN3 hold."


def registered_predictions(sec: str | None = None) -> dict | None:
    """{label: what its line predicts} from Phase Q's section, as analysis/q_predictions.py prints the list; None
    when a line is missing or given twice."""
    sec = q_plan().section() if sec is None else sec
    g, d, r = PRED_G.findall(sec), PRED_D.findall(sec), PRED_R.findall(sec)
    labels = [x[0] for x in g] + [x[0] for x in d]
    if (len(set(labels)) != len(labels) or sorted(x[0] for x in g) != sorted(G_LABEL) or len(r) != 1
            or sec.count(PRED_KN) != 1 or not {x[0] for x in d} <= {"D1", "D2"} or "D1" not in labels):
        return None
    out = {"KN": True, "R": r[0].startswith("the setting stays")}
    for lab, _, lo, hi, word in g:
        out[lab] = {"lo": float(lo), "hi": float(hi), "faster": word.startswith("more than")}
    for lab, _, _, word in d:
        out[lab] = word.split(",")[0] if "predicted" in word and not word.startswith("no") else None
    return out


def score(fam: dict, sec: str | None = None) -> list[tuple[str, str]]:
    """Each registered prediction scored: the known negatives each on its own status; a range on the point
    estimate rounded to two decimals (Phase N's `in_range`), a direction on the verdict, the setting on the
    decision; any but the known negatives not scored when verdicts are withheld or its comparison is not
    judged."""
    reg = registered_predictions(sec)
    if reg is None:
        return [("the predictions", "not scored: the section's list does not read, each line once")]
    out = []
    kn = {"KN1": None if fam["KN1"]["pairs"] == 0 else not fam["KN1"]["failed"], "KN2": fam["KN2"].get("holds"),
          "KN3": {"holds": True, "fails": False}.get(fam["KN3"]["status"])}
    for k, v in kn.items():
        out.append((f"{k} holds", "not scored: not judged" if v is None else ("correct" if v else "wrong")))
    if fam["withheld"]:
        out.append(("G, R and D", f"not scored: {fam['setting']['why']}"))
        return out
    for lab, n in G_LABEL.items():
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


def kn1(tab: dict, blocks: int, units: list[str]) -> dict:
    """Reproducibility, judged per arm and pooled: (arm, prompt) pairs over the blocks where the
    request enters KN1 by the runner's record of the exclusion rule (`kn1_excluded` false)."""
    need = min_blocks(blocks)
    arms = sorted({a for a, _, _ in tab}, key=lambda a: ARMS.index(a) if a in ARMS else 99)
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
        if arm_judged:
            pairs += judged
            differ += diff
    share = differ / pairs if pairs else None
    return {"per_arm": per_arm, "pairs": pairs, "differ": differ, "share": share,
            "failed": share is not None and share > KN_SHARE, "not_judged_arms": [a for a, v in per_arm.items() if not v["judged"]]}


def kn3(tab: dict, n_texts: dict | None) -> dict:
    arm = ARM[8]
    if n_texts is None:
        return {"status": "not judged", "why": "no Phase N texts"}
    eq = ne = 0
    for (a, _, t), r in tab.items():
        if a != arm or n_texts.get(t) is None:
            continue
        if text_of(r) == n_texts[t]:
            eq += 1
        else:
            ne += 1
    tot = eq + ne
    if tot == 0:
        return {"status": "not judged", "equal": 0, "judged": 0}
    return {"status": "holds" if eq / tot >= 1 - KN_SHARE else "fails", "equal": eq, "judged": tot}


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
             n_texts: dict | None = None, units: list[str] | None = None, gated: list[str] | None = None) -> dict:
    """The known negatives and families G, R and D. A comparison is not judged when an arm it uses fails the
    crash rule (`failing`) or cannot be judged under KN1, or when too few prompts are kept; every verdict is
    withheld when the run is not the registered one (`gated`), KN1 fails, or KN2 fails or is not judged."""
    failing = set(failing or ())
    units = units if units is not None else sorted({t for _, _, t in tab})
    gone = left_out(tab)
    k1 = kn1(tab, blocks, units)
    out_arms = set(k1["not_judged_arms"]) | failing
    if fallback:
        out_arms |= set(FALLBACK_DROP)

    def usable(*nums):
        return all(ARM[n] not in out_arms for n in nums)

    def est(a, b, level):
        if not usable(a, b):
            return {"judged": False, "why": "an arm is not judged"}
        return estimate(tab, ARM[a], ARM[b], gone, level, blocks, units)

    kn2 = est(2, 1, KN2_LEVEL)
    if kn2["judged"]:
        kn2["holds"] = contains_one(math.exp(kn2["lo"]), math.exp(kn2["hi"]))
    else:
        kn2["holds"] = None
    withheld = bool(gated) or k1["failed"] or kn2["holds"] is not True
    fam: dict = {"KN1": k1, "KN2": kn2, "KN3": kn3(tab, n_texts), "withheld": withheld, "left_out": sorted(gone),
                 "G": {}, "R": {}, "D": {}, "failing": sorted(failing)}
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
        return {"decision": "none", "why": "arm 4 (depth 2 greedy) is not judged: the setting is unchanged, undecided"}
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
    return {"decision": "no speculation", "why": "no MTP arm is eligible"}


def report(fam: dict, crashes: dict | None = None, scores: list | None = None) -> str:
    L = ["# Phase Q report", ""]
    for arm, c in (crashes or {}).items():
        L.append(f"Crash rule {arm}: {c['own']} own crashes against {c['base']} of {c['against']}, p "
                 + ("n/a" if c["p"] is None else f"{c['p']:.4g}") + (", FAILS" if c["failing"] else ", passes"))
    k1 = fam["KN1"]
    L.append(f"KN1: {k1['differ']} of {k1['pairs']} judged pairs differ; " + ("FAILED" if k1["failed"] else "holds")
             + (f"; not judged: {', '.join(k1['not_judged_arms'])}" if k1["not_judged_arms"] else ""))
    kn2 = fam["KN2"]
    L.append("KN2: " + ("not judged" if not kn2.get("judged") else
                        f"{ratio(kn2):.4f} ({ratio(kn2, 'lo'):.4f} to {ratio(kn2, 'hi'):.4f}), "
                        + ("holds" if kn2["holds"] else "FAILS")))
    L.append(f"KN3: {fam['KN3']['status']}")
    if fam["withheld"]:
        L.append(f"Verdicts withheld. {fam['setting']['why']}")
        return "\n".join(L) + "\n"
    for a, e in fam["G"].items():
        L.append(f"G {a}: " + (e["verdict"] if not e["judged"] else
                                f"{ratio(e):.4f} ({ratio(e, 'lo'):.4f} to {ratio(e, 'hi'):.4f}), {e['verdict']}"
                                + (", eligible" if e["eligible"] else "")))
    for lab, r in fam["R"].items():
        L.append(f"{lab} {r['arm']}: p {r['p']:.4g}, " + ("shown more than 2 % faster" if
                                                           r["shown_more_than_2_pct_faster"] else "not shown"))
    for lab, e in fam["D"].items():
        L.append(f"{lab}: {e['verdict']}")
    L.append(f"Setting: {fam['setting']['decision']} ({fam['setting']['why']})")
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
    run = Path(argv[0])
    sys.stdout.write(analyse(run, fallback="--fallback" in argv))
    return 0


def analyse(run: Path, fallback: bool = False, n_texts: dict | None = None) -> str:
    """The report of a run: the material checked, the attempts read through the server gate, the crash rule, the
    families with what fails it, and the predictions scored."""
    gated = material(run)
    att = attempts(run)
    tab: dict = {}
    for a in att:
        if a["ok"]:
            tab.setdefault((a["arm"], a["block"], a["tag"]), a["row"])
    crashes = crash_rule(att)
    failing = {a for a, c in crashes.items() if c["failing"]}
    fam = families(tab, len(square(run)), fallback=fallback, failing=failing, n_texts=n_texts, gated=gated,
                   units=prompt_meta()[0])
    out = report(fam, crashes, score(fam))
    out += "".join(f"Crashes of {arm}, by class: {c}\n" for arm, c in crash_classes(att).items())
    if gated:
        out += "".join(f"Not the registered run: {x}\n" for x in gated)
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
