"""Phase P's report (PREREGISTRATION.md, Phase P; bench/P_HARNESS.md, item 5).

    python3 analysis/p_report.py results/p1_<stamp> > analysis/p_report_p1_<stamp>.md
        the report: the gates, the arm-runs and requests, the crashes by server instance and the crash
        rule, the collapses, the known negative, families T and F, the decision (none), the predictions
        scored, and what is described, not judged. It is a function of the run's directory alone (and of
        the committed files it names), so the same directory gives the same bytes. Exit 0: every gate
        passed and the grades were read; 1: a gate failed (no verdicts) or the grades, RUN_DIR/n_grade.json,
        are missing or not the run's; 2: usage; 3: the report itself crashed (a traceback on standard
        error), which is never a result.
    python3 analysis/p_report.py --retries N results/p1_<stamp>
        the arm-runs bench/run_d.sh runs again in retry round N, one `ARM BLOCK` line each, whole, as D3's
        retries (analysis/d_report.py `retries`): round 1 every arm-run of the square that crashed or left
        no record, round 2 a baseline's whose round-1 arm-run did too. An arm-run whose round-N directory
        exists has run that round and is not listed again.

Every level, threshold and rule is analysis/p_predictions.py's, imported: the arms, the blocks, the levels
of families T and F, the blocks a prompt kept needs (five of eight), the prompts a comparison may lose
(ten), the blocks an F needs (four), the known negative's share, the collapse detector and its exemption
(`collapse`, `repeat_unit`, `tail`, `counts_against`) and the crash classes (`crash_class`). The
predictions are read from the section's numbered list, each line exactly once.

An arm-run counts when it ended without a crash, its server passes Phase N's checks for its Qwen4 arm
(bench/p_control.py `server_problem`: an arm at N in flight runs `--parallel N -cb` and `-c 16384N` and
logs N slots of 16,384 tokens and no unified cache), its warm-up was N requests, one to each slot, its
client reached N requests in flight, its slots' counts match its log, at two and four in flight its log
shows no `Drafts may degrade` line (such a line names no task there, so the runner counts them by server
instance), and it answered every prompt. The first arm-run that counts, in round order, is the block's; a
crashed arm-run, and one at two or four in flight with a `Drafts may degrade` line, is run again whole. A
request of that arm-run counts under Phase I's rules (analysis/i_report.py `row_problem`), with Phase N's
per request: at one in flight no `Drafts may degrade` line inside it, the line the one task running's
(bench/retest_runner.py `p_log_tasks`), a warm-up's dropping no request; family T reads the counted
requests, family F every request of the arm-run.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import math
import re
import statistics as st
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_more as GM  # noqa: E402
import g_predictions as GPR  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import p_predictions as PP  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"p_report_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PC = _bench("p_control")             # the pilot's control: its reading of a Phase P server

RUN = "p1"
ARMS = tuple(PP.ARMS)
REPEATS = PP.BLOCKS
ROUNDS = G.ROUNDS                    # sq1, retry, retry2
BUILD = NB.BUILD
PROMPT_REL = H.PROMPT_REL
PROMPT_FILE = H.PROMPT_FILE
GRADES = NR.GRADES                   # Phase N's grading, RUN_DIR/n_grade.json
CRASHED = 3
GAIN_WORDS = {"faster": "larger", "slower": "smaller", "not shown": "not shown"}
ONE = (PP.BASE, PP.MTP)              # the 1-in-flight thinking-on arms: Collapse's evidence
T_ARMS = (PP.arm(False), PP.arm(True), PP.arm(False, think=False), PP.arm(True, think=False))


def level(arm: str) -> int:
    return PC.level(arm)


def thinks(arm: str) -> bool:
    return PC.thinks(arm)


def is_mtp(arm: str) -> bool:
    return arm.startswith("spec-")


def base_of(arm: str) -> str:
    """The arm's baseline at its level and thinking state."""
    return PP.arm(False, level(arm), thinks(arm))


def section() -> str:
    return PC.section()


# ---- the run -------------------------------------------------------------------------
def manifest_problems(man: dict, where: str, arms: list[str], square: bool, block: int | None = None) -> list[str]:
    """Every field of a manifest that differs from the registered run, the prompt file, the build and the model
    files aside."""
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    q4 = man.get("alt_target")
    want = {"prompt_set": "h100", "prompt_file": PROMPT_REL, "max_tokens": PP.CAP, "logprobs": False,
            "cache_prompt": "off", "concurrency": 1, "think": "on", "ignore_eos": False, "log_args": ["-lv", "4"],
            "common_args": list(A.COMMON), "hardcap_suffix": None, "load_pilot": False, "graph_debug": False,
            "port": D.PORT, "pilot_set": None, "p_run": True, "p_pilot_long": [],
            "arms": {a: D.flags_of(PC.base(a)) for a in arms},
            "arm_concurrency": {a: (level(a) if level(a) > 1 else None) for a in arms},
            "arm_think": {a: thinks(a) for a in arms}, "bin_suffix": NB.SUFFIX, "arm_build": {a: BUILD for a in arms},
            "arm_server_bin": {a: sb.get(BUILD) for a in arms}, "stream": True, "nostream_suffix": D.NOSTREAM_SUFFIX,
            "arm_streamed": {a: True for a in arms}, "request_body": NR.REQUEST_BODY, "client_cpus": NR.CLIENT_CPUS,
            "model_suffix": NP.SUFFIX4, "arm_target": {a: q4 for a in arms}, "kernel_log_cmd": PC.KERNEL_LOG_CMD,
            "xid_wait_s": PC.XID_WAIT_S, "request_limits": {"all": PP.HANG_S}, "request_timeout_s": None}
    if square:
        want.update({"schedule_seed": PP.SEED, "order_mode": "williams", "repeats": REPEATS, "only_tags": None,
                     "block": None, "schedule": [list(r) for r in PP.schedule()]})
    else:
        want.update({"order_mode": "cyclic", "repeats": 1, "block": block, "only_tags": None})
    # a field that reads None when absent is checked only where the runner wrote it
    out = [f"{where} manifest does not record {k}" for k in ("only_tags", "pilot_set", "request_timeout_s")
           if k not in man]
    out += [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}" for k, v in want.items()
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


def model_problems(man: dict, where: str) -> list[str]:
    """Where a manifest's model files are not Qwen4's two files of Phase N's section."""
    reg = NR.registered_files()
    if reg is None:
        return ["Phase N's section gives a model file's path, sha256 and size other than once"]
    out = []
    for key in ("target", "alt_target"):
        if Path(man.get(key) or "").parts[-2:] != Path(reg["qwen4"][0]).parts[-2:]:
            out.append(f"{where} {key} is {man.get(key)!r}, not the registered {reg['qwen4'][0]}")
    want4 = {Path(reg[m][0]).name: reg[m][1] for m in ("qwen4", "qwen4-second")}
    for key in ("target_files", "alt_target_files"):
        got = {Path(x.get("path") or "").name: x.get("sha256") for x in man.get(key) or []}
        if got != want4:
            out.append(f"{where} {key} hash to {got}, the registration {want4}")
    return out


def runner_sha256() -> str:
    return hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()


def armrun_problem(res, arm: str, man: dict, want: dict | None, mapped0, order: list[str]) -> str | None:
    """Why an arm-run does not count, or None (the module's docstring)."""
    if not isinstance(res, dict):
        return "no record"
    if res.get("crashed"):
        return "crashed"
    n = level(arm)
    servers = res.get("servers") or []
    if len(servers) != 1:
        return f"{len(servers)} server instances, not one"
    s = servers[0]
    p = PC.server_problem(s, arm, man, want, mapped0)
    if p:
        return f"its server: {p}"
    w = s.get("warmup") if isinstance(s.get("warmup"), dict) else {}
    if (w.get("ok"), w.get("slots"), w.get("requests")) != (True, list(range(n)), n):
        return f"its warm-up is not {n} requests, one to each slot"
    if res.get("max_client_requests_in_flight") != n:
        return f"its client reached {res.get('max_client_requests_in_flight')} requests in flight, not {n}"
    if s.get("slot_problems") != []:
        return f"its slots' counts do not match its log: {s.get('slot_problems')}"
    if n > 1 and s.get("degrade_lines") != 0:
        return DEGRADE_WHY.format(s.get("degrade_lines"))
    tags = sorted(str(r.get("tag")) for r in res.get("rows") or [])
    if tags != sorted(order):
        return f"it answered {len(tags)} of the {len(order)} prompts once each"
    return None


DEGRADE_WHY = "its log shows {} `Drafts may degrade` lines, which name no task with requests in flight"


def degrade_runs(data: dict, arm: str) -> int:
    """The arm-runs of an arm, every round, not counted for a `Drafts may degrade` line."""
    return sum(1 for (_, a, _), x in data["runs"].items() if a == arm and retried(x["why"])
               and x["why"] not in ("crashed", "no record"))


def unread_note(arm: str, c: dict) -> str:
    if c.get("kernel_log_read"):
        return ""
    return ", the kernel log unreadable" + ("" if is_mtp(arm) else ", left out of the baseline's count")


# DEGRADE_WHY whole, with the count as the arm-run's check writes it
DEGRADE_RX = re.compile(re.escape(DEGRADE_WHY).replace(re.escape("{}"), r"(?:\d+|None)"))


def retried(why: str | None) -> bool:
    """Whether an arm-run not counted for this reason is run again in the retry rounds: a crash, no record,
    or at two or four in flight a `Drafts may degrade` line (DEGRADE_WHY, matched whole)."""
    return why in ("crashed", "no record") or bool(why and DEGRADE_RX.fullmatch(why))


def counted_class(c: dict) -> str:
    """A crash's class from its record, by analysis/p_predictions.py's `crash_class`: a kernel log that could
    not be read makes it O; Phase I's other O faults, an HTTP error or broken stream from a live server among
    them."""
    xids = c.get("xid_codes") if c.get("kernel_log_read") else None
    other = any(f.get("server_alive") for f in c.get("client_in_flight") or [])
    n4 = [bool(x.get("n4_checkpoint")) for x in c.get("in_flight") or []]
    return PP.crash_class(xids, bool(c.get("cuda_error_line")), other, n4)


def load(run_dir: Path) -> dict:
    """Every arm-run of every round, each marked counted or not, the counted requests, the crashes and the
    run's problems; SystemExit when the square's manifest cannot be read."""
    run_dir = Path(run_dir)
    problems, material, notes = [], [], []
    man = D.read_json(run_dir / "sq1" / "manifest.json")
    if not isinstance(man, dict):
        raise SystemExit(f"{run_dir}/sq1/manifest.json is missing or not JSON")
    order, meta = H.prompt_meta()
    reg_prompt = NR.registered_prompt_sha()
    if reg_prompt is None:
        material.append("Phase N's section gives the prompt file's sha256 other than once")
    if hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest() != reg_prompt:
        material.append(f"{PROMPT_REL} in this tree is not the registered file")
    build, reg_record, why = NR.read_build()
    want = NR.expected(build) if build is not None else None
    tree = build["tree"] if build is not None else None
    if build is None:
        material.append(why)
    problems += manifest_problems(man, "sq1", list(ARMS), square=True)
    material += NR.material_problems(man, "sq1", want, tree, reg_prompt, reg_record)
    material += model_problems(man, "sq1")
    if man.get("runner_sha256") != runner_sha256():
        notes.append("the runner that ran is not byte-identical to bench/retest_runner.py in this tree")
    records = {}
    keys = ("target_sha256", "target_files", "alt_target", "alt_target_files")
    for rnd in ROUNDS:
        for b in range(REPEATS):
            for arm in ARMS:
                f = G.record_path(run_dir, rnd, arm, b)
                if rnd != "sq1" and not f.parent.exists():
                    continue
                res = D.read_json(f)
                if rnd != "sq1":
                    rman = D.read_json(f.parent / "manifest.json") or {}
                    problems += manifest_problems(rman, f.parent.name, [arm], square=False, block=b)
                    material += NR.material_problems(rman, f.parent.name, want, tree, reg_prompt, reg_record)
                    material += model_problems(rman, f.parent.name)
                    if [rman.get(x) for x in keys] != [man.get(x) for x in keys]:
                        problems.append(f"{f.parent.name} hashed other model files than sq1 did")
                    if rman.get("offsets_zeroed") != man.get("offsets_zeroed"):
                        problems.append(f"{f.parent.name} ran against other zeroed clocks than sq1")
                if isinstance(res, dict):
                    if not isinstance(res.get("crashed"), list):
                        problems.append(f"{f.parent.name}/{f.name}: its crashes are not a list")
                        res["crashed"] = []
                    if rnd != "sq1" and res.get("block") != b:
                        problems.append(f"{f.parent.name}/{f.name} records block {res.get('block')!r}, not {b}")
                    if rnd == "sq1" and res.get("repeat") != b:
                        problems.append(f"{f.parent.name}/{f.name} records repeat {res.get('repeat')!r}, not {b}")
                    res["_dir"] = str(f.parent)
                    records[(rnd, arm, b)] = res
                elif rnd == "sq1" or f.parent.exists():
                    notes.append(f"{f.parent.name}/{f.name} is missing or not JSON")
                    records[(rnd, arm, b)] = None
    first = [(b, a) for b, row in enumerate(man.get("schedule") or []) for a in row]
    mapped0 = next((D.mapped_sig(s) for b, a in first for s in (records.get(("sq1", a, b)) or {}).get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if mapped0 is None:
        problems.append(f"no {BUILD} server records what it mapped, so the libraries in use are unchecked")
    runs, counted, crashes = {}, {}, []
    # a prompt's tokens in an arm, from any arm-run that answered it: the count a request sent and never logged
    # lacks (the prompt and the arm's template fix it)
    known: dict[tuple[str, str], int] = {}
    # else from an arm of the same thinking state: the prompt side is the same, the argv and the template alike
    by_think: dict[tuple[bool, str], int] = {}
    for (_, arm, _), res in records.items():
        for r in (res or {}).get("rows") or []:
            if H_tokens(r):
                known.setdefault((arm, r.get("tag")), H_tokens(r))
                by_think.setdefault((thinks(arm), r.get("tag")), H_tokens(r))
    for (rnd, arm, b), res in records.items():
        why_run = armrun_problem(res, arm, man, want, mapped0, order)
        exposure = 0
        if isinstance(res, dict):
            for c in res["crashed"]:
                cls = counted_class(c)
                if c.get("class") != cls:
                    notes.append(f"{rnd} {arm} rep{b}: the runner classed its crash {c.get('class')}, its records "
                                 f"give {cls}")
                tokens = c.get("exposure_prompt_tokens") or 0
                for t in c.get("sent_unlogged") or []:
                    if (arm, t) in known:
                        tokens += known[(arm, t)]
                    elif (thinks(arm), t) in by_think:
                        tokens += by_think[(thinks(arm), t)]
                    else:
                        notes.append(f"{rnd} {arm} rep{b}: {t} was sent and not logged, and no arm-run of an arm "
                                     f"with its thinking state answered it, so its prompt tokens are not in the "
                                     f"exposure")
                exposure += tokens
                crashes.append({"round": rnd, "arm": arm, "block": b, "crash": c, "class": cls, "tokens": tokens})
            if not res["crashed"]:
                exposure = sum(H_tokens(r) for r in res.get("rows") or [])
        runs[(rnd, arm, b)] = {"why": why_run, "ok": why_run is None, "tokens": exposure, "res": res}
        if why_run is not None and not retried(why_run):
            notes.append(f"not counted: arm-run {rnd} {arm} rep{b}: {why_run}")
    for b in range(REPEATS):
        for arm in ARMS:
            rnd = next((r for r in ROUNDS if (runs.get((r, arm, b)) or {}).get("ok")), None)
            if rnd is not None:
                counted[(arm, b)] = rnd
    tab, not_counted = {}, []
    for (arm, b), rnd in counted.items():
        res = runs[(rnd, arm, b)]["res"]
        for r in res["rows"]:
            # at one in flight a `Drafts may degrade` line is the one task running's, Phase N's rule per request;
            # with requests in flight it names no task, the runner counts them by server instance (`p_log_tasks`)
            # and the arm-run's check above reads that count
            why = NR.row_problem(r if level(arm) == 1 else dict(r, degrade_lines=0), PC.base(arm), meta)
            a = {"round": rnd, "arm": arm, "block": b, "tag": r.get("tag"), "attempt": r.get("attempt"),
                 "instance": r.get("server_instance"), "row": r, "ok": why is None, "why": why or ""}
            if why is None:
                tab[(arm, b, r.get("tag"))] = a
            else:
                not_counted.append(a)
    return {"man": man, "order": order, "meta": meta, "problems": problems + material, "material": material,
            "notes": notes, "records": records, "runs": runs, "counted": counted, "tab": tab,
            "not_counted": not_counted, "crashes": crashes, "build": build, "xids": D.kernel_xids(run_dir)}


def H_tokens(r: dict) -> int:
    """A request's prompt tokens, as the server reported them."""
    for x in ((r.get("timings") or {}).get("prompt_n"), r.get("prompt_n"), r.get("usage_prompt_tokens")):
        if isinstance(x, int) and not isinstance(x, bool):
            return x
    return 0


def retries(run_dir: Path, n: int) -> list[tuple[str, int]]:
    """(arm, block) for retry round n, D3's rule by whole arm-run: round 1 an arm-run of the square that
    crashed, left no record, or at two or four in flight logged a `Drafts may degrade` line; round 2 a
    baseline's whose round-1 arm-run did too; none whose round-n directory exists."""
    run_dir = Path(run_dir)
    data = load(run_dir)
    out = []
    for b in range(REPEATS):
        for arm in ARMS:
            if (arm, b) in data["counted"] or (run_dir / f"{ROUNDS[n]}_{arm}_rep{b}").exists():
                continue
            made = [r for r in ROUNDS[:n] if (r, arm, b) in data["runs"]]
            last = data["runs"].get((ROUNDS[n - 1], arm, b))
            if last is None or not retried(last["why"]):
                continue
            if n == 1 and made == ["sq1"]:
                out.append((arm, b))
            elif n == 2 and not is_mtp(arm) and made == ["sq1", "retry"]:
                out.append((arm, b))
    return out


# ---- crashes -------------------------------------------------------------------------
def crash_rule(data: dict) -> dict:
    """Per MTP arm: its own D and O crashes against its baseline's at the same level and thinking state, the
    prompt tokens of every request each sent over all its arm-runs, and the one-sided exact binomial p of its
    share of the crashes against its share of the tokens (Phase I's rule). A crash whose kernel log could not
    be read is O in an MTP arm and left out of a baseline's count, as in Phase I."""
    tokens = {a: 0 for a in ARMS}
    own = {a: 0 for a in ARMS}
    unread = {a: 0 for a in ARMS}
    for (_, arm, _), x in data["runs"].items():
        tokens[arm] += x["tokens"]
    for c in data["crashes"]:
        if not is_mtp(c["arm"]) and not c["crash"].get("kernel_log_read"):
            continue
        if c["class"] in ("D", "O"):
            own[c["arm"]] += 1
            unread[c["arm"]] += not c["crash"].get("kernel_log_read")
    out = {}
    for arm in ARMS:
        if not is_mtp(arm):
            continue
        ref = base_of(arm)
        k, t, kb, tb = own[arm], tokens[arm], own[ref], tokens[ref]
        p = GPR.own_cause_p(k, t, kb, tb) if (k + kb == 0 or t + tb > 0) else None
        failing = p is not None and p < G.CRASH_P
        readable = k - unread[arm]
        p_read = GPR.own_cause_p(readable, t, kb, tb) if (readable + kb == 0 or t + tb > 0) else None
        out[arm] = {"against": ref, "own": k, "base": kb, "tokens": t, "base_tokens": tb,
                    "share": t / (t + tb) if t + tb else None, "p": p, "failing": failing,
                    "unreadable": unread[arm],
                    # the verdict rests only on crashes whose kernel log could not be read (Phase G's flag)
                    "rests_on_unreadable": failing and not (p_read is not None and p_read < G.CRASH_P)}
    return out


# ---- collapse ------------------------------------------------------------------------
def collapses(data: dict) -> list[dict]:
    """Every collapse in a counted arm-run's response: its rule and unit; at two and four in flight whether it
    counts (`counts_against`, against the 1-in-flight thinking-on responses of every block)."""
    hits = []
    for (arm, b), rnd in sorted(data["counted"].items(), key=lambda kv: (ARMS.index(kv[0][0]), kv[0][1])):
        for r in data["runs"][(rnd, arm, b)]["res"]["rows"]:
            rule = PP.collapse(r)
            if not rule:
                continue
            text = (r.get("reasoning_content") or "") + (r.get("content") or "")
            unit = PP.repeat_unit(PP.tail(text, r.get("predicted_n") or 0)) if rule == "repeat" else None
            hits.append({"arm": arm, "block": b, "round": rnd, "tag": r.get("tag"), "rule": rule, "unit": unit,
                         "counts": None})
    ref: dict = {}
    for h in hits:
        if h["arm"] in ONE:
            ref.setdefault(h["tag"], []).append(h)
    for h in hits:
        if level(h["arm"]) > 1:
            h["counts"] = PP.counts_against(h, ref.get(h["tag"], []))
    return hits


# ---- the known negative --------------------------------------------------------------
def kn_pair(texts: list) -> str:
    if len(texts) < PP.MIN_BLOCKS:
        return "not judged"
    return "same" if len(set(texts)) == 1 else "differs"


def known_negative(tab: dict, order: list[str]) -> dict:
    """Phase N's, over the four 1-in-flight arms: a pair of arm and prompt judged with at least five blocks in
    which its request counted, differing when its texts are not all the same; it holds when at most 1 % of the
    judged pairs differ, and is not judged when more than ten prompts of an arm are not."""
    states, differing = {}, []
    for arm in T_ARMS:
        s = []
        for t in order:
            x = kn_pair([NP.text(tab[(arm, b, t)]["row"]) for b in range(REPEATS) if (arm, b, t) in tab])
            s.append(x)
            if x == "differs":
                differing.append((arm, t))
        states[arm] = s
    judged = sum(x != "not judged" for s in states.values() for x in s)
    if any(s.count("not judged") > PP.MAX_OUT for s in states.values()):
        holds = None
    else:
        holds = len(differing) <= PP.KN_SHARE * judged
    return {"states": states, "holds": holds, "differing": differing, "judged": judged,
            "not_judged": {a: s.count("not judged") for a, s in states.items()},
            "state": "not judged" if holds is None else ("holds" if holds else "fails")}


# ---- the families --------------------------------------------------------------------
def t_left_out_why(tab: dict) -> dict:
    """{prompt: its reasons} for family T's prompts left out: any counted request for it, of any arm, with fewer
    than 32 tokens or an end other than length or stop (Phase N's rule, as Rules states it: "any counted request
    for it"), or a thinking-off request that returned reasoning text. Each reason names its arm, and its blocks
    and token counts or end."""
    why: dict = {}
    for a in sorted(tab.values(), key=lambda a: (ARMS.index(a["arm"]), a["block"])):
        r = a["row"]
        if r["predicted_n"] < A.MIN_TOKENS:
            why.setdefault(a["tag"], {}).setdefault((a["arm"], f"fewer than {A.MIN_TOKENS} tokens"), []).append(
                f"rep{a['block']} {r['predicted_n']}")
        if r.get("finish_reason") not in ("length", "stop"):
            why.setdefault(a["tag"], {}).setdefault((a["arm"], "an end other than length or stop"), []).append(
                f"rep{a['block']} {r.get('finish_reason')}")
        if not thinks(a["arm"]) and (r.get("reasoning_content") or ""):
            why.setdefault(a["tag"], {}).setdefault((a["arm"], "reasoning text with thinking off"), []).append(
                f"rep{a['block']}")
    return {t: [f"{arm}: {what} ({', '.join(xs)})" for (arm, what), xs in d.items()] for t, d in sorted(why.items())}


def t_left_out(tab: dict) -> set:
    """Family T's prompts left out (`t_left_out_why`)."""
    return set(t_left_out_why(tab))


def estimate(vals: dict, gone, level_: float, units) -> dict:
    units = tuple(units)
    return G.estimate(vals, level_, gone, min_blocks=PP.MIN_BLOCKS, min_docs=len(units) - PP.MAX_OUT, units=units)


def lr(tab, arm, b, p):
    a = tab.get((arm, b, p))
    return D.rate(a["row"]) if a else None


def t_vals(tab, out, order, fn):
    vals, gone = {}, []
    for p in order:
        if p in out:
            gone.append(p)
            continue
        for b in range(REPEATS):
            v = fn(p, b)
            if v is not None:
                vals[(p, b)] = v
    return vals, gone


def rates(data: dict) -> dict:
    """{(arm, block): (the window's rate while the server is full, the whole arm-run's rate)} of each counted
    arm-run, every request of it (analysis/d_report.py `full_load_window`, `whole_rate`)."""
    out = {}
    for (arm, b), rnd in data["counted"].items():
        rows = data["runs"][(rnd, arm, b)]["res"]["rows"]
        out[(arm, b)] = (D.full_load_rate(rows), D.whole_rate(rows))
    return out


def f_estimate(xs: dict, level_: float) -> dict:
    """The mean over blocks of the per-block log ratio, a t-interval on blocks - 1 degrees of freedom."""
    v = [xs[b] for b in sorted(xs)]
    e = {"blocks": sorted(xs), "m": None, "lo": None, "hi": None, "df": len(v) - 1 if v else None, "level": level_}
    if len(v) >= 2:
        e["m"], e["lo"], e["hi"] = D.t_interval(v, level_)
    return e


def families(data: dict, failing: set, gated: bool, kn: str, hits: list[dict]) -> dict:
    tab, order = data["tab"], data["order"]
    out = t_left_out(tab)
    comps = []

    def why_not(arms):
        if gated:
            return "no verdicts in this run"
        bad = [a for a in arms if a in failing]
        if bad:
            return f"{', '.join(bad)} failing the crash rule"
        if kn != "holds":
            return f"the known negative {'fails' if kn == 'fails' else 'is not judged'}: no verdict but its own"
        return None

    def t_add(key, label, arms, vg, word):
        vals, gone = vg
        e = estimate(vals, gone, PP.T_LEVEL, order)
        why = why_not(arms)
        if why is None and not e["judged"]:
            why = (f"{len(e['docs'])} prompts kept ({len(e['gone'])} left out, {len(e['short'])} short of "
                   f"{PP.MIN_BLOCKS} blocks with every request it uses counted)")
        c = {"key": key, "label": label, "family": "T", "arms": tuple(arms), "est": e, "why": why,
             "judged": why is None, "verdict": word(e) if why is None else None, "vals": vals}
        comps.append(c)
        return c

    def two(a, ref):
        return t_vals(tab, out, order, lambda p, b: (lambda x, y: x - y if x is not None and y is not None
                                                     else None)(lr(tab, a, b, p), lr(tab, ref, b, p)))

    def word2(e):
        return NP.verdict(math.exp(e["lo"]), math.exp(e["hi"]))

    def gain(e):
        return GAIN_WORDS[word2(e)]

    m0, b0 = PP.arm(True, think=False), PP.arm(False, think=False)
    t1 = t_add("t1", f"T1: {m0} against {b0}", (m0, b0), two(m0, b0), word2)
    t2 = t_add("t2", f"T2: {PP.MTP} against {PP.BASE}", (PP.MTP, PP.BASE), two(PP.MTP, PP.BASE), word2)

    def inter(p, b):
        v = [lr(tab, a, b, p) for a in (m0, b0, PP.MTP, PP.BASE)]
        return (v[0] - v[1]) - (v[2] - v[3]) if None not in v else None
    t3 = t_add("t3", f"T3: {m0} over {b0} against {PP.MTP} over {PP.BASE}", (m0, b0, PP.MTP, PP.BASE),
               t_vals(tab, out, order, inter), gain)
    rt = rates(data)
    counted_hit = {(h["arm"], h["block"]) for h in hits if h["counts"]}

    def f_add(key, label, arms, fn, word, mtp):
        held = {b for b in range(REPEATS) if any((a, b) in counted_hit for a in arms)}
        xs, xs_clean = {}, {}
        for b in range(REPEATS):
            v = fn(b)
            if v is not None:
                xs[b] = v
                if b not in held:
                    xs_clean[b] = v
        e, ec = f_estimate(xs, PP.F_LEVEL), f_estimate(xs_clean, PP.F_LEVEL)
        why = why_not(arms)
        if why is None and any(h["arm"] == mtp and h["counts"] for h in hits):
            why = f"a counted collapse in {mtp}"
        if why is None and len(xs) < PP.F_MIN_BLOCKS:
            why = f"{len(xs)} blocks with every arm-run it uses counted, fewer than {PP.F_MIN_BLOCKS}"
        c = {"key": key, "label": label, "family": "F", "arms": tuple(arms), "est": e, "clean": ec, "why": why,
             "judged": why is None, "verdict": word(e) if why is None else None, "held": sorted(held)}
        comps.append(c)
        return c

    def full(a, b):
        x = rt.get((a, b))
        return math.log(x[0]) if x and x[0] else None

    def whole(a, b):
        x = rt.get((a, b))
        return math.log(x[1]) if x and x[1] else None

    def f_ratio(n):
        m, ref = PP.arm(True, n), PP.arm(False, n)

        def fn(b):
            x, y = full(m, b), full(ref, b)
            return x - y if x is not None and y is not None else None
        return m, ref, fn

    f = {}
    for key, n in (("f1", 2), ("f2", 4)):
        m, ref, fn = f_ratio(n)
        f[key] = f_add(key, f"{key.upper()}: {m} against {ref}, the rate while the server is full", (m, ref), fn,
                       word2, m)
    for key, n in (("f3", 2), ("f4", 4)):
        m, ref, fn = f_ratio(n)

        def fn3(b, fn=fn):
            x = fn(b)
            u, v = whole(PP.MTP, b), whole(PP.BASE, b)
            return x - (u - v) if None not in (x, u, v) else None
        f[key] = f_add(key, f"{key.upper()}: {m} over {ref} against {PP.MTP} over {PP.BASE}, the whole arm-run's "
                       f"rate at one in flight", (m, ref, PP.MTP, PP.BASE), fn3, gain, m)
    return {"comps": comps, "t1": t1, "t2": t2, "t3": t3, **f, "out": out, "rates": rt}


# ---- the predictions -----------------------------------------------------------------
PREDICTION_LINES = {
    "kn": r"1\. The known negative holds for the four 1-in-flight arms\.",
    "t2": r"2\. T2: depth 2 is faster than no speculation with thinking on, and its estimate rounds to (\d\.\d\d) to "
          r"(\d\.\d\d)\.",
    "t1": r"3\. T1: depth 2 is faster than no speculation with thinking off\.",
    "t3": r"4\. T3: no direction is predicted\.",
    "f12": r"5\. F1 and F2: depth 2 is faster than no speculation at two and at four in flight\.",
    "f4": r"6\. F4: the gain at four in flight is below the gain at one \(its interval below 1\)\.",
    "f3": r"7\. F3: the gain at two in flight is below the gain at one \(its interval below 1\)\.",
}


def registered_predictions() -> dict | None:
    sec = section()
    out = {}
    for k, pat in PREDICTION_LINES.items():
        got = re.findall(pat, sec)
        if len(got) != 1:
            return None
        g = got[0]
        out[k] = tuple(float(x) for x in g) if isinstance(g, tuple) else ()
    return out


def predictions(fam: dict, kn: dict, gated: bool, material: list[str] | None = None) -> list[tuple[str, str]]:
    """Each prediction scored as the section says: prediction 1 on the counts, whatever the families give
    (in a run without verdicts too when its material is the registered one); any other not scored when a
    comparison it uses is not judged or gives no verdict, or an arm it involves fails the crash rule;
    prediction 2's range on the point estimate rounded half up to two decimals, a direction on the verdict."""
    reg = registered_predictions()
    if reg is None:
        return [("the predictions", "not scored: the registration's numbered list does not read, each line once")]
    out = []
    if gated and material:
        out.append(("1, the known negative holds", f"not scored: {material[0]}"))
    elif kn["holds"] is None:
        out.append(("1, the known negative holds", "not scored: the known negative is not judged"))
    else:
        out.append(("1, the known negative holds",
                    f"{'correct' if kn['holds'] else 'wrong'}: {len(kn['differing'])} of {kn['judged']} judged pairs "
                    f"of arm and prompt differ, at most {PP.KN_SHARE * kn['judged']:.2f} allowed"))
    if gated:
        out.append(("2 to 7", "not scored: no verdicts in this run"))
        return out

    def direction(c, want):
        if not c["judged"]:
            return f"not scored ({c['why']})"
        return f"{c['verdict']}: {'correct' if c['verdict'] == want else 'wrong'}"
    c = fam["t2"]
    if c["judged"]:
        x = math.exp(c["est"]["m"])
        lo, hi = reg["t2"]
        ok = NP.in_range(x, lo, hi)
        res = (f"{direction(c, 'faster')}; {x:.4f} rounds to {D.round2(x)}, {'within' if ok else 'outside'} "
               f"{lo:.2f} to {hi:.2f}: {'correct' if ok else 'wrong'}")
    else:
        res = f"not scored ({c['why']})"
    out.append(("2, T2 with thinking on", res))
    out.append(("3, T1 with thinking off", direction(fam["t1"], "faster")))
    out.append(("4, T3", "nothing to score: no direction is predicted"))
    out.append(("5, F1 and F2", f"F1 {direction(fam['f1'], 'faster')}; F2 {direction(fam['f2'], 'faster')}"))
    out.append(("6, F4 below 1", direction(fam["f4"], "smaller")))
    out.append(("7, F3 below 1", direction(fam["f3"], "smaller")))
    return out


# ---- the gates -----------------------------------------------------------------------
def gates(run_dir: Path, data: dict) -> list[str]:
    """Every registered reason not to compute verdicts: Phase N's, read with this section's arms."""
    why = list(data["problems"])
    if not (run_dir / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    env = D.read_text(run_dir / "env.txt") or ""
    if not re.search(r"^pilot: 0 ", env, re.M) or "pilot" in run_dir.resolve().parts:
        why.append("env.txt does not record a run that is not a pilot")
    m = re.search(r"^run: (\S+) ", env, re.M)
    if not m or m.group(1) != RUN:
        why.append(f"env.txt names run {m.group(1) if m else None!r}, not {RUN}")
    pc = re.search(r"^positive control: pass \S*/pload_\d{8}_\d{6} pilot commit ([0-9a-f]{40}) run commit "
                   r"([0-9a-f]{40})$", env, re.M)
    git = re.search(r"^git: ([0-9a-f]{40}) ", env, re.M)
    if not re.search(r"^git: [0-9a-f]{40} 0 modified tracked files$", env, re.M):
        why.append("env.txt does not record the run's commit with no tracked file modified")
    if not pc:
        why.append("env.txt records no passing control from a Phase P load pilot")
    elif not (git and git.group(1) == pc.group(2)):
        why.append(f"env.txt's control was required at commit {pc.group(2)}, the run's "
                   f"{git.group(1) if git else 'is not recorded'}")
    else:
        why += [f"env.txt's control: {x}" for x in G.pilot_commit_problems(pc.group(1), pc.group(2))]
    zg = data["man"].get("offsets_zeroed")
    if not re.search(r"^offsets_zeroed: yes ", env, re.M) or \
            f"crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed {zg}" \
            not in env:
        why.append("env.txt does not record the offsets zeroed and every check of the card as the zeroed one")
    if not re.search(r"^kernel log: read by sudo -n journalctl -k before the run$", env, re.M):
        why.append("env.txt does not record that the kernel log was read before the run")
    b = data.get("build")
    if not b or not re.search(rf"^build's clone: \S+  HEAD {b['commit']}  tree {b['tree']}  status: clean$", env, re.M):
        why.append("env.txt does not record the build's clone at the record's commit and tree with no file modified")
        data["material"].append("env.txt does not record the build's clone at the record's commit and tree with no "
                                "file modified")
    _, rec, _ = NR.read_build()
    if not rec or not re.search(rf"^build's record: {re.escape(NB.RECORD_REL)} sha256 {rec}; \d+ files of 1 build, "
                                rf"0 differences$", env, re.M):
        why.append("env.txt does not record every file of the build with its record's sha256")
        data["material"].append("env.txt does not record every file of the build with its record's sha256")
    reg = NR.registered_files()
    lines = {"qwen4": "new model file", "qwen4-second": "its second file"}
    if reg is None or any(not re.search(rf"^{re.escape(lines[k])}: {re.escape(reg[k][0])} sha256 {reg[k][1]} "
                                        rf"\({reg[k][2]} bytes\)$", env, re.M) for k in lines) \
            or not re.search(r"^model check: checked: 2 files, 2 distinct", env, re.M):
        why.append("env.txt does not record Qwen4's two files hashed against their registered sha256")
        data["material"].append("env.txt does not record Qwen4's two files hashed against their registered sha256")
    if not (run_dir / "gpu_state_after.txt").exists():
        why.append("the clock-state check at the end of the run is not recorded")
    for f in ("OFFSETS_NOT_RESTORED", "STOPPED.txt"):
        if (run_dir / f).exists():
            why.append(f"the run has {f}")
    for name in ("HANG.json", "DRIVER_GONE.json", "NO_WARMUP.json", "LOAD_STOPPED.json", "CRASH_GATE_FAILED"):
        for f in sorted(run_dir.glob(f"*/{name}")):
            why.append(f"{f.parent.name} has {f.name}")
    return why


# ---- described -----------------------------------------------------------------------
def median(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def ratio(x) -> str:
    return G.ratio(x)


def interval_text(e: dict) -> str:
    if e.get("m") is None:
        return "not estimable"
    return f"{ratio(e['m'])} ({ratio(e['lo'])} to {ratio(e['hi'])}, {100 * e['level']:.2f} %), {len(e['docs'])} prompts"


def request_per_prompt_tok_s(arows: list[dict]):
    """The requests' own decode rates per prompt, in tokens per second, or None: each prompt's mean log rate over
    its blocks, averaged over the prompts (`arows` are tab entries, which carry the prompt)."""
    per: dict = {}
    for a in arows:
        per.setdefault(a["tag"], []).append(D.rate(a["row"]))
    return 1000 * math.exp(st.mean(st.mean(v) for v in per.values())) if per else None


def request_pooled_tok_s(rows: list[dict]):
    """The requests' tokens over their decode time, summed, in tokens per second, or None."""
    ms = sum(r["predicted_ms"] for r in rows)
    return 1000 * sum(r["predicted_n"] for r in rows) / ms if rows and ms else None


def request_tok_s(rows: list[dict]):
    """The median of the requests' own decode rates, in tokens per second, or None. D.rate is the log of tokens per
    millisecond (predicted_n over predicted_ms), so the median's exponential is times 1000. Fixed after p1's data
    were seen: the report printed tokens per millisecond as tok/s. No verdict reads it."""
    rs = [D.rate(r) for r in rows]
    return 1000 * math.exp(median(rs)) if rs else None


def first_k(tab: dict, arm: str, ref: str, b: int, p: str):
    """arm's log rate less ref's over the first k tokens of both responses, k the fewer either generated, each read
    up to the end of the first step that reaches k (Phase N's `first_k`, bench/i_stream.py's `window_end`), or
    None."""
    x, y = tab.get((arm, b, p)), tab.get((ref, b, p))
    if not x or not y:
        return None
    k = min(x["row"]["predicted_n"], y["row"]["predicted_n"])

    def at(r):
        s = (r.get("stream") or {}).get("steps")
        w = NR.IS.window_end(s, k, r.get("predicted_n")) if isinstance(s, list) else None
        return math.log(w["rate"]) if w and w["placed"] and w["rate"] else None
    u, v = at(x["row"]), at(y["row"])
    return u - v if u is not None and v is not None else None


def step_cost(tab: dict) -> dict:
    """Phase N's step (its first addendum) for each MTP arm, over its counted requests: tokens a verification step,
    the sum of predicted_n less one over the sum of log_draft_calls, and the step's cost, the sum of predicted_ms
    over the sum of log_draft_calls, over the baseline's time per token at the same level and thinking state. At
    two and four in flight the log gives each request only its task's `draft acceptance` line, no step count, and
    the slots' steps are one batch: not computed there, and the line says so."""
    out = {}
    for arm in [a for a in ARMS if is_mtp(a)]:
        rows = [a["row"] for a in tab.values() if a["arm"] == arm]
        if level(arm) > 1:
            out[arm] = {"why": "at two and four in flight the log gives no step count for a request (only its "
                               "task's `draft acceptance` line) and the slots' steps are decoded as one batch"}
            continue
        lacks = sum(not isinstance(r.get("log_draft_calls"), int) for r in rows)
        b = base_of(arm)
        base = [a["row"] for a in tab.values() if a["arm"] == b]
        calls = sum(r.get("log_draft_calls") or 0 for r in rows)
        if lacks or not rows or not calls or not base:
            out[arm] = {"why": f"{lacks} of its {len(rows)} counted requests lack the log's step counts"}
            continue
        per_token = sum(r["predicted_ms"] for r in base) / sum(r["predicted_n"] for r in base)
        out[arm] = {"requests": len(rows), "draft_calls": calls, "base": b,
                    "tokens_a_step": sum(r["predicted_n"] - 1 for r in rows) / calls,
                    "cost": (sum(r["predicted_ms"] for r in rows) / calls) / per_token}
    return out


def decode_samples(samples: list[dict], tab: dict, recs: dict, arm: str) -> list[dict]:
    """The telemetry samples in an arm's decode windows, each once per arm-run: at two and four in flight the
    requests' windows overlap, and a sample in several of one arm-run's windows is one sample of that arm-run
    (analysis/g_more.py's `windows`, read per request, would count it once a request)."""
    win = GM.windows(tab, recs)
    by_run: dict = {}
    for key, (dw, _) in win.items():
        a = tab[key]
        if a["arm"] != arm:
            continue
        hit = by_run.setdefault((a["round"], a["block"]), set())
        hit.update(i for i, s in enumerate(samples) if dw[0] <= s["t"] <= dw[1])
    return [samples[i] for k in sorted(by_run) for i in sorted(by_run[k])]


def first_token_ms(r: dict):
    s = (r.get("stream") or {}).get("steps")
    return s[0][4] if isinstance(s, list) and s else None


def described(run_dir: Path, data: dict, R: dict) -> None:
    tab, order, fam = data["tab"], data["order"], R["fam"]
    runs = data["runs"]
    print("\n## Described, not judged")
    print("\n### Each arm's requests")
    for arm in ARMS:
        rows = [a["row"] for a in tab.values() if a["arm"] == arm]
        reason = sum(1 for r in rows if r.get("reasoning_content"))
        print(f"- {arm}: {len(rows)} counted requests; tokens median {D.fmt(median(r['predicted_n'] for r in rows), '.0f')}, "
              f"{sum(r['predicted_n'] >= PP.CAP for r in rows)} reached {PP.CAP:,}; with reasoning text {reason}; "
              f"median ms to the first streamed token {D.fmt(median(first_token_ms(r) for r in rows), '.1f')}")
        dn = sum(r.get("draft_n") or 0 for r in rows)
        da = sum(r.get("draft_n_accepted") or 0 for r in rows)
        if is_mtp(arm):
            print(f"  - drafted tokens accepted: {da} of {dn} ({D.fmt(da / dn if dn else None, '.4f')})")
        if thinks(arm):
            none = [a for a in tab.values() if a["arm"] == arm and not a["row"].get("reasoning_content")]
            for a in none:
                print(f"  - thinking on, no reasoning text: rep{a['block']} {a['tag']}")
    print(f"\n### Requests whose first streamed token came later than {PP.SLOW_FIRST} times its level's median")
    for n in PP.LEVELS:
        rows = [a for a in tab.values() if level(a["arm"]) == n]
        med = median(first_token_ms(a["row"]) for a in rows)
        slow = [a for a in rows if med and (first_token_ms(a["row"]) or 0) > PP.SLOW_FIRST * med]
        print(f"- at {n} in flight: median {D.fmt(med, '.1f')} ms; {len(slow)} later than {PP.SLOW_FIRST} times it"
              + "".join(f"\n  - {a['arm']} rep{a['block']} {a['tag']}" for a in slow))
    print("\n### Each arm-run: the window while the server is full, and the whole arm-run")
    for (arm, b), rnd in sorted(data["counted"].items(), key=lambda kv: (ARMS.index(kv[0][0]), kv[0][1])):
        rows = runs[(rnd, arm, b)]["res"]["rows"]
        w = D.full_load_window(rows)
        timed = [r for r in rows if isinstance(r.get("t_start"), (int, float)) and isinstance(r.get("t_end"), (int, float))]
        span = (max(r["t_end"] for r in timed) - min(r["t_start"] for r in timed)) if timed else None
        share = (w["end"] - w["start"]) / span if w and span else None
        slots = {}
        for r in rows:
            slots[r.get("slot")] = slots.get(r.get("slot"), 0) + 1
        print(f"- {rnd} {arm} rep{b}: full {D.fmt(w['rate'] if w else None, '.2f')} tok/s over "
              f"{D.fmt(share, '.4f')} of the arm-run, {D.fmt(w['interpolated'] if w else None, '.1f')} tokens "
              f"interpolated; whole {D.fmt(D.whole_rate(rows), '.2f')} tok/s; requests per slot "
              + ", ".join(f"{k} {v}" for k, v in sorted(slots.items(), key=lambda kv: str(kv[0]))))
    print("\n### Each request's own decode rate at two and four in flight (it depends on its batch partners)")
    for arm in ARMS:
        if level(arm) == 1:
            continue
        arows = [a for a in tab.values() if a["arm"] == arm]
        rows = [a["row"] for a in arows]
        print(f"- {arm}: median {D.fmt(request_tok_s(rows), '.2f')} tok/s over {len(rows)} requests; per prompt "
              f"{D.fmt(request_per_prompt_tok_s(arows), '.2f')} tok/s over {len({a['tag'] for a in arows})} prompts; "
              f"pooled {D.fmt(request_pooled_tok_s(rows), '.2f')} tok/s")
    print("\n### Thinking off against thinking on, without speculation (rates over different text)")
    b1, b0 = PP.BASE, PP.arm(False, think=False)
    vals, gone = t_vals(tab, fam["out"], order,
                        lambda p, b: (lambda x, y: x - y if x is not None and y is not None else None)(
                            lr(tab, b0, b, p), lr(tab, b1, b, p)))
    print(f"- {b0} over {b1}, per prompt: {interval_text(estimate(vals, gone, PP.T_LEVEL, order))}")
    vals, gone = t_vals(tab, fam["out"], order, lambda p, b: first_k(tab, b0, b1, b, p))
    print(f"- {b0} over {b1}, over the first k tokens of both responses (k the fewer either generated), per prompt: "
          f"{interval_text(estimate(vals, gone, PP.T_LEVEL, order))}")
    for arm in (b1, b0):
        rows = [a["row"] for a in tab.values() if a["arm"] == arm]
        fa = [(r.get("stream") or {}).get("first_answer_ms") for r in rows]
        print(f"- {arm}: response tokens median {D.fmt(median(r['predicted_n'] for r in rows), '.0f')}, whole ms "
              f"median {D.fmt(median(r.get('wall_ms') for r in rows), '.1f')}, ms to the first answer chunk median "
              f"{D.fmt(median(fa), '.1f')} over {sum(x is not None for x in fa)} requests ({sum(x is None for x in fa)} "
              f"with none)")
    print("\n### The text at two and four in flight against the same arm at one")
    for arm in ARMS:
        if level(arm) == 1:
            continue
        one = PP.arm(is_mtp(arm))
        same = seen = 0
        for t in order:
            texts = [NP.text(tab[(arm, b, t)]["row"]) for b in range(REPEATS) if (arm, b, t) in tab]
            refs = {NP.text(tab[(one, b, t)]["row"]) for b in range(REPEATS) if (one, b, t) in tab}
            if not texts:
                continue
            seen += 1
            same += len(set(texts)) == 1 and refs == set(texts[:1])
        print(f"- {arm}: the same text in every block and as {one}'s in {same} of {seen} prompts")
    print("\n### The queue order each arm-run ran (its record's `queued`, which the workers drew from)")
    other = []
    for (arm, b), rnd in sorted(data["counted"].items(), key=lambda kv: (ARMS.index(kv[0][0]), kv[0][1])):
        q = runs[(rnd, arm, b)]["res"].get("queued")
        if q != order:
            other.append(f"{rnd} {arm} rep{b}")
    print(f"- in the prompt file's order: {len(data['counted']) - len(other)} of {len(data['counted'])} counted "
          f"arm-runs" + (f"; in another: {', '.join(other)}" if other else ""))
    print("\n### Acceptance by draft position (each request's own `draft acceptance` line, the mean over requests)")
    for arm in [a for a in ARMS if is_mtp(a)]:
        got = [a["row"].get("log_acc_per_pos") for a in tab.values() if a["arm"] == arm]
        ok = [x for x in got if isinstance(x, list) and len(x) == 2]
        means = [D.fmt(st.mean(x[i] for x in ok), '.3f') for i in range(2)] if ok else None
        print(f"- {arm}: {', '.join(means) if means else '-'} over {len(ok)} requests, {len(got) - len(ok)} not read")
    print("\n### A step's tokens and cost (Phase N's first addendum: the log's step counts, at one in flight)")
    for arm, x in step_cost(tab).items():
        if "cost" not in x:
            print(f"- {arm}: not computed: {x['why']}")
            continue
        print(f"- {arm}: {x['tokens_a_step']:.4f} tokens a verification step, a step costing {x['cost']:.4f} times "
              f"{x['base']}'s time per token, over {x['requests']} requests; draft calls {x['draft_calls']}")
    print("\n### Family F with the arm-runs that hold a counted collapse left out")
    for k in ("f1", "f2", "f3", "f4"):
        c = fam[k]
        e = c["clean"]
        print(f"- {c['label']}: {ratio(e['m'])} ({ratio(e['lo'])} to {ratio(e['hi'])}) over {len(e['blocks'])} blocks; "
              f"blocks left out {c['held'] or 'none'}")
    print("\n### Requests per arm, by slot, and the client's peak in flight")
    for (rnd, arm, b), x in sorted(runs.items(), key=lambda kv: (ROUNDS.index(kv[0][0]), ARMS.index(kv[0][1]), kv[0][2])):
        res = x["res"]
        if not isinstance(res, dict):
            continue
        sc = (res.get("servers") or [{}])[0].get("slot_counts")
        print(f"- {rnd} {arm} rep{b}: {'counted' if x['ok'] else 'not counted (' + x['why'] + ')'}; at most "
              f"{res.get('max_client_requests_in_flight')} in flight; the log's tasks by slot {sc}")
    print("\n### The grades (analysis/n_grade.py, RUN_DIR/n_grade.json)")
    if R["grades"] is None:
        print(f"- refused: {R['grades_why']}")
    else:
        cg = NR.counted_grades(R["grades"], tab)
        for arm in ARMS:
            gs = [x for k, x in sorted(cg.items()) if k[0] == arm]
            g8 = [x for x in gs if x.get("kind") == "gsm8k"]
            he = [x for x in gs if x.get("kind") == "humaneval"]
            print(f"- {arm}: GSM8K strict {sum(bool(x.get('strict')) for x in g8)} and lenient "
                  f"{sum(bool(x.get('lenient')) for x in g8)} of {len(g8)}; HumanEval passed "
                  f"{sum(bool(x.get('passed')) for x in he)} of {len(he)}")
    print("\n### Clocks, power and memory in decode windows")
    samples = D.telemetry(run_dir)
    if not samples:
        print("- telemetry.csv is missing or unreadable")
    else:
        recs = {k: v for k, v in data["records"].items() if isinstance(v, dict)}
        for arm in ARMS:
            dec = decode_samples(samples, tab, recs, arm)
            print(f"- {arm}: SM {D.fmt(mean(s['sm'] for s in dec), '.0f')} MHz, {D.fmt(mean(s['w'] for s in dec), '.0f')} "
                  f"W, power cap in {sum(s['cap'] for s in dec)} of {len(dec)} samples, peak memory on the card "
                  f"{D.fmt(max((s['mem'] for s in dec), default=None), '.0f')} MiB")



# ---- the reading ---------------------------------------------------------------------
def row_of(c: dict) -> str:
    e = c["est"]
    ci = f"{ratio(e['lo'])} to {ratio(e['hi'])}" if e["m"] is not None else "-"
    word = c["verdict"] if c["judged"] else f"not judged: {c['why']}"
    units = len(e["docs"]) if c["family"] == "T" else "-"
    blocks = e.get("blocks", "-") if c["family"] == "T" else len(e["blocks"])
    lv = PP.T_LEVEL if c["family"] == "T" else PP.F_LEVEL
    return (f"| {c['label']} | {units} | {blocks} | {ratio(e['m'])} | {ci} ({100 * lv:.2f} %) | "
            f"{D.fmt(e['df'], '.1f')} | {word} |")


def analyse(run_dir: Path, data: dict) -> dict:
    why = gates(run_dir, data)
    rule = crash_rule(data)
    failing = {a for a, r in rule.items() if r["failing"]}
    kn = known_negative(data["tab"], data["order"])
    gated = bool(why)
    hits = collapses(data)
    fam = families(data, failing, gated, kn["state"], hits)
    grades, grades_why = NR.read_grades(run_dir)
    if grades is not None:
        grades_why = NR.grades_problem(grades, data["tab"], data["meta"])
        if grades_why:
            grades = None
    return {"why": why, "rule": rule, "failing": failing, "kn": kn, "gated": gated, "hits": hits, "fam": fam,
            "preds": predictions(fam, kn, gated, data.get("material")), "grades": grades, "grades_why": grades_why}


def reading(run_dir: Path, data: dict) -> int:
    R = analyse(run_dir, data)
    tab, kn, fam = data["tab"], R["kn"], R["fam"]
    print(f"# Phase P, {run_dir.name}: {len(tab)} of {REPEATS * len(ARMS) * len(data['order'])} requests counted")
    for n in data["notes"]:
        print(f"- {n}")
    print("\n## Arm-runs")
    for (rnd, arm, b), x in sorted(data["runs"].items(),
                                   key=lambda kv: (ROUNDS.index(kv[0][0]), kv[0][2], ARMS.index(kv[0][1]))):
        if rnd != "sq1":
            print(f"- retried: {rnd} {arm} rep{b}: {'counted' if x['ok'] else 'not counted (' + x['why'] + ')'}")
    print("- arm-runs not counted for a `Drafts may degrade` line at two or four in flight, by arm: " + ", ".join(
        f"{a} {degrade_runs(data, a)}" for a in ARMS if level(a) > 1))
    missing = [(a, b) for b in range(REPEATS) for a in ARMS if (a, b) not in data["counted"]]
    print(f"- arm-runs with none counted after both retry rounds: {len(missing)}"
          + (f" ({', '.join(f'{a} rep{b}' for a, b in missing)})" if missing else ""))
    print("\n## Requests")
    for a in data["not_counted"]:
        print(f"- not counted: {a['round']} {a['arm']} rep{a['block']} {a['tag']}: {a['why']}")
    print(f"- prompts left out of family T (fewer than {A.MIN_TOKENS} tokens, an end other than length or stop, or "
          f"reasoning text with thinking off): {sorted(fam['out']) or 'none'}")
    for t, why in t_left_out_why(data["tab"]).items():
        print(f"  - {t}: " + "; ".join(why))
    print("\n## Crashes (one a server instance)")
    for c in data["crashes"]:
        x = c["crash"]
        sig = " [#33673's signature: an illegal memory access]" if any(
            "illegal memory access" in ln for ln in x.get("cuda_error_lines") or []) else ""
        print(f"- {c['round']} {c['arm']} rep{c['block']} instance {x.get('server_instance')}: class {c['class']}"
              f"{unread_note(c['arm'], x)}, {x.get('phase')}, "
              f"{len(x.get('in_flight') or [])} in flight, {c['tokens']} prompt tokens, Xid lines {x.get('xid_lines')}{sig}")
    print("\nBy arm and class:")
    for arm in ARMS:
        n = {k: sum(1 for c in data["crashes"] if c["arm"] == arm and c["class"] == k) for k in ("P", "D", "O")}
        print(f"- {arm}: P {n['P']}, D {n['D']}, O {n['O']}")
    print("\n### The crash rule (D and O crashes, weighted by the prompt tokens sent, each MTP arm against its own "
          "baseline at the same level and thinking state)")
    for arm, r in R["rule"].items():
        print(f"- {arm} against {r['against']}: {r['own']} own crashes against the baseline's {r['base']}; tokens "
              f"{r['tokens']:,} against {r['base_tokens']:,} (share {D.fmt(r['share'], '.4f')}); p "
              f"{D.fmt(r['p'], '.4f')}: {'FAILING' if r['failing'] else 'not failing'}; of its own, "
              f"{r['unreadable']} with the kernel log unreadable"
              + ("; this verdict rests only on crashes whose kernel log could not be read"
                 if r["rests_on_unreadable"] else ""))
    xids = data["xids"]
    print(f"\nEvery Xid line in kernel.log: {'kernel.log not read' if xids is None else len(xids)}")
    for _, _, _, line in xids or []:
        print(f"    {line}")
    print("\n## Collapses (every one in a counted arm-run)")
    for h in R["hits"]:
        state = "at one in flight, listed" if h["counts"] is None else ("counted" if h["counts"] else
                                                                        "the model's own loop, listed")
        print(f"- {h['round']} {h['arm']} rep{h['block']} {h['tag']}: {h['rule']}"
              f"{', unit ' + repr(h['unit']) if h['unit'] else ''}: {state}")
    if not R["hits"]:
        print("- none")
    if R["why"]:
        print("\nNo verdicts: " + "; ".join(R["why"]) + ".")
    print("\n## The known negative (the four 1-in-flight arms)")
    print(f"- {kn['state']}: {len(kn['differing'])} of {kn['judged']} judged pairs of arm and prompt differ between "
          f"blocks (at most {100 * PP.KN_SHARE:g} % of those judged may); pairs not judged (fewer than {PP.MIN_BLOCKS} "
          f"blocks counted) by arm: " + ", ".join(f"{a} {n}" for a, n in kn["not_judged"].items()))
    for a, t in kn["differing"]:
        print(f"  - differs: {a} {t}")
    print("\n## The families")
    print("| comparison | prompts | blocks | ratio | interval | df | verdict |")
    print("|---|---|---|---|---|---|---|")
    for c in fam["comps"]:
        print(row_of(c))
    print("\n## Decision (none: no outcome changes a setting of later phases)")
    print("- the README reports each verdict as a statement about the new file at depth 2 on this build")
    for a in sorted(R["failing"]):
        print(f"- {a} fails the crash rule: its comparisons are not judged")
    print("\n## Predictions")
    for name, res in R["preds"]:
        print(f"- {name}: {res}")
    described(run_dir, data, R)
    if R["grades"] is None:
        print(f"\nThe grades were refused: {R['grades_why']}.")
    return 1 if (R["gated"] or R["grades"] is None) else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: p_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        try:
            got = retries(Path(argv[2]), int(argv[1]))
        except SystemExit as e:
            print(f"no retries: {e}", file=sys.stderr)
            return 1
        for arm, b in got:
            print(f"{arm} {b}")
        return 0
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: p_report.py RUN_DIR | --retries 1|2 RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    try:
        data = load(run_dir)
    except SystemExit as e:
        print(f"\nNo verdicts: {e}.")
        return 1
    except Exception:  # noqa: BLE001 - a crash is the report's, never a result
        return crashed()
    # the whole report is written to a buffer and printed only once it is complete
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = reading(run_dir, data)
    except (Exception, SystemExit):  # noqa: BLE001
        return crashed()
    sys.stdout.write(buf.getvalue())
    return rc


def crashed() -> int:
    traceback.print_exc(file=sys.stderr)
    print(f"p_report.py crashed: exit {CRASHED}, not a report", file=sys.stderr)
    return CRASHED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
