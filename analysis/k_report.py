"""Phase K's reading of a run's records, as far as the harness needs it
(bench/K_HARNESS.md, items 8 and 9).

    python3 analysis/k_report.py --retries N results/k1_<stamp>
        the requests bench/run_d.sh sends again in retry round N (1 after the
        blocks, 2 after the first round): one line per arm-run, `ARM BLOCK
        TAG,TAG,...`, the arm-run's requests with no counted attempt so far, in
        the prompt file's order. An arm-run whose round-N directory exists has
        run that round and is not listed again.
    python3 analysis/k_report.py --windows results/k1_<stamp>
        each arm-run's energy window as `window()` reads it, one JSON object a
        line: whether it has an energy figure and why not, the counter's rise and
        the field-186 integral, the gaps, and the heat over it

The families, the predictions and the report itself (PREREGISTRATION.md, Phase
K, "Analysis" to "Predictions") are not written yet; this file holds what the
driver and the load pilot's control read before them: the run's attempts and
which count, by Phase M's rules (analysis/m_report.py, analysis/h_report.py)
over Phase K's blocks, and each arm-run's window by the section's rules.

A window has an energy figure only when every one of these holds, each named
when it does not (`window`):

- both marks were read and confirmed by the sampler (its marks.csv), with the
  arm-run's label, the counter readable at both;
- the first read's CLOCK_MONOTONIC after-time precedes the first request's send,
  and the second read's before-time follows the last response's receipt and
  precedes the time the server was told to stop;
- the counter was read for this arm-run exactly twice and for no other mark
  between them, and rose;
- the arm-run ran without a crash and every request was answered at its first
  attempt, on the server its first mark was taken on (after a change of the
  limit, the server on which the card settled; a crash while it settled is the
  settling's, recorded with it, and ends no window);
- field 186 was read across the window with no gap above GAP_S (0.25 s);
- the sampler's 1 s record covers the whole arm-run, from its first server's
  start to its last server's stop, with no gap above STALL_S (2 s), every row
  with the enforced limit, and every enforced limit the block's;
- the runner read the limit before the first server started and after the last
  stopped, and every reading it made (before each server started, after each
  stopped) read the block's limit in all three readings.

The last two (`armrun_problems`) also take the arm-run's requests out of the
count, whatever its energy, so that the retry rounds send them again
(`armrun_checks`, in `load`).

Whether the readings agree within the tolerance, and whether the arm-run's
requests count, are the report's, not the window's.
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "diag"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import k2_predictions as K2  # noqa: E402
import m_report as M  # noqa: E402
import nvml_energy_reads as P  # noqa: E402

HB = H.HB
RUN = "k1"
SEED = D.RUNS[RUN]["seed"]
ARMS = tuple(D.RUNS[RUN]["arms"])
BLOCKS = D.RUNS[RUN]["repeats"]
assert ARMS == K2.ARMS and SEED == K2.SEED
ALT = H.ALT
ROUNDS = G.ROUNDS                     # the blocks first (as "sq1"), then two retry rounds
GAP_S = K2.GAP_S
STALL_S = K2.STALL_S
SW_POWER_CAP, SW_THERMAL, HW_THERMAL, HW_POWER_BRAKE = K2.SW_POWER_CAP, K2.SW_THERMAL, K2.HW_THERMAL, K2.HW_POWER_BRAKE
MAX_TOKENS = K2.CAP
PROMPT_REL = H.PROMPT_REL
PROMPT_FILE = H.PROMPT_FILE


# ---- the registration ---------------------------------------------------------------
def phase_k_section(text: str) -> str:
    """Phase K's section: from its `## Phase K:` heading to the next `## ` heading, its `### `
    addenda included, as bench/run_d.sh cuts it; "" when there is none."""
    m = re.search(r"^## Phase K:.*?(?=^## |\Z)", text, re.M | re.S)
    return m.group(0) if m else ""


def section() -> str:
    return HB.joined(phase_k_section(D.read_text(ROOT / "PREREGISTRATION.md") or ""))


def once(pattern: str):
    got = re.findall(pattern, section())
    return got[0] if len(got) == 1 else None


def registered_prompt_sha() -> str | None:
    return once(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`")


def registered_record_sha() -> str | None:
    got = HB.REGISTERED.findall(section())
    return got[0] if len(got) == 1 else None


def registered_limit() -> int | None:
    """The hang's limit as bench/run_d.sh reads it from Phase K's section."""
    reg = section()
    lines = re.findall(r"`BENCH_REQUEST_LIMITS=all:([0-9]+)`", reg)
    if reg.count("BENCH_REQUEST_LIMITS") != len(lines):
        return None
    if lines:
        return int(lines[-1])
    said = re.findall(r"A request unanswered within ([0-9]+) s while its server lives is a hang", reg)
    return int(said[0]) if len(said) == 1 else None


def registered_files() -> dict | None:
    """{split's file name: (path, sha256, bytes)} of the new file's two splits, each read once."""
    out = {}
    for n in ("00001", "00002"):
        got = once(rf"`(models/UD-IQ4_XS-mtp1207/[A-Za-z0-9_.-]+-{n}-of-00002\.gguf)`, sha256 `([0-9a-f]{{64}})`, "
                   r"([0-9,]+) bytes")
        if got is None:
            return None
        out[Path(got[0]).name] = (got[0], got[1], int(got[2].replace(",", "")))
    return out


def read_builds():
    sha = registered_record_sha()
    if sha is None:
        return None, "Phase K's section gives the builds' record's sha256 other than once"
    try:
        return HB.read_record(sha, ROOT), None
    except HB.RecordError as e:
        return None, f"bench/h_builds.py refuses the builds' record: {e}"


def schedule() -> list[tuple[int, int, int, list[str]]]:
    return [(b, p, lim, list(o)) for b, p, lim, o in K2.schedule()]


def limit_of(block: int) -> int | None:
    return next((lim for b, _, lim, _ in schedule() if b == block), None)


# ---- the run ------------------------------------------------------------------------
def block_dir(b: int) -> str:
    return f"b{b:02d}"


def record_path(run_dir: Path, rnd: str, arm: str, block: int) -> Path:
    if rnd == "sq1":
        return run_dir / block_dir(block) / f"{arm}__rep0.json"
    return run_dir / f"{rnd}_{arm}_rep{block}" / f"{arm}__rep0.json"


def manifest_problems(man: dict, where: str, order: list[str], arms: list[str], limit: int | None, block: int,
                      retry: bool) -> list[str]:
    """Every field of a manifest that differs from the registered run, the prompt file, the build
    and the model file aside: Phase M's settings on the new file alone, one block an invocation at
    its limit, the crash gate the zeroed check at that limit."""
    want = {k: v for k, v in A.MANIFEST.items() if k not in ("prompt_set_sha256", "n_prompts", "prompt_set")}
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    want.update({"prompt_set": "h100", "ctx": str(D.CTX), "common_args": list(A.COMMON), "hardcap_suffix": None,
                 "arms": {a: D.flags_of(a) for a in arms}, "arm_concurrency": {a: 1 for a in arms},
                 "arm_ctx": {a: str(D.CTX) for a in arms}, "load_pilot": False, "port": D.PORT, "kv": "q8_0",
                 "resume": True, "graph_debug": False, "pilot_set": None, "registered_tags": order,
                 "prompt_file": PROMPT_REL, "bin_suffix": f"-{ALT}", "arm_build": {a: ALT for a in arms},
                 "arm_server_bin": {a: sb.get(ALT) for a in arms},
                 "request_limits": {"all": limit} if limit is not None else "a registered limit",
                 "max_tokens": MAX_TOKENS, "model_suffix": D.MODEL_SUFFIX,
                 "arm_target": {a: man.get("alt_target") for a in arms},
                 "order_mode": "cyclic", "repeats": 1, "block": block})
    if not retry:
        want["only_tags"] = None
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}" for k, v in want.items()
           if man.get(k) != v]
    if "stream" in man:
        out.append(f"{where} manifest streams its requests")
    if set(sb) != set(H.BUILDS):
        out.append(f"{where} manifest server_bin is {man.get('server_bin')!r}, not one binary for each of {H.BUILDS}")
    if retry and not (man.get("only_tags") and all(t in order for t in man["only_tags"])):
        out.append(f"{where} manifest only_tags is {man.get('only_tags')!r}, not tags of the registered list")
    lim = limit_of(block)
    k = man.get("k") if isinstance(man.get("k"), dict) else {}
    if lim is None or k.get("limit") != lim:
        out.append(f"{where} ran at {k.get('limit')!r} W, not block {block}'s {lim} W")
    gate = man.get("crash_gate")
    if not (isinstance(gate, list) and len(gate) == 6 and gate[:3] == ["bash", "bench/gpu_state.sh", "--expect-zeroed"]
            and gate[3] == man.get("offsets_zeroed") and gate[4:] == ["--limit", str(lim)]):
        out.append(f"{where} crash gate is {gate!r}, not the zeroed check against the clocks recorded at the zeroing "
                   f"at {lim} W")
    return out


def model_problems(man: dict, where: str) -> list[str]:
    """Where a manifest's model file is not the registered one: the new file alone, as MODEL_TARGET
    and as the arms' file, its two splits of the sha256 Phase K's section gives."""
    reg = registered_files()
    if reg is None:
        return ["Phase K's section gives the new file's or its second file's path, sha256 and size other than once"]
    out = []
    first = next(v for k, v in reg.items() if "00001-of" in k)
    for key in ("target", "alt_target"):
        if Path(man.get(key) or "").parts[-2:] != Path(first[0]).parts[-2:]:
            out.append(f"{where} {key} is {man.get(key)!r}, not the registered {first[0]}")
    want = {name: sha for name, (_, sha, _) in reg.items()}
    for key in ("target_files", "alt_target_files"):
        got = {Path(x.get("path") or "").name: x.get("sha256") for x in man.get(key) or []}
        if got != want:
            out.append(f"{where} {key} hash to {got}, the registration {want}")
    return out


def load(run_dir: Path) -> dict:
    """Every attempt of every request of the blocks and the retry rounds, each marked counted or
    not, with the run's problems. A block whose manifest is missing is a problem, not a stop."""
    run_dir = Path(run_dir)
    problems, notes = [], []
    order, meta = H.prompt_meta()
    reg_prompt, reg_record = registered_prompt_sha(), registered_record_sha()
    builds, why = read_builds()
    want = H.expected(builds) if builds is not None else None
    tree = builds[ALT].get("tree") if builds is not None else None
    if builds is None:
        problems.append(why)
    limit = registered_limit()
    if limit is None:
        problems.append("Phase K's section gives no single request limit")
    records, mans = {}, {}
    for rnd in ROUNDS:
        for b, _, _, row in schedule():
            for arm in row:
                f = record_path(run_dir, rnd, arm, b)
                if not f.parent.exists():
                    if rnd == "sq1":
                        notes.append(f"{f.parent.name} is missing")
                    continue
                if f.parent not in mans:
                    man = D.read_json(f.parent / "manifest.json")
                    mans[f.parent] = man if isinstance(man, dict) else {}
                    if not isinstance(man, dict):
                        problems.append(f"{f.parent.name}/manifest.json is missing or not JSON")
                    else:
                        arms_here = row if rnd == "sq1" else [arm]
                        problems += manifest_problems(man, f.parent.name, order, arms_here, limit, b, rnd != "sq1")
                        problems += H.material_problems(man, f.parent.name, want, tree, reg_prompt, reg_record)
                        problems += model_problems(man, f.parent.name)
                res = D.read_json(f)
                if not isinstance(res, dict):
                    notes.append(f"{f.parent.name}/{f.name} is missing or not JSON")
                    continue
                if not isinstance(res.get("crashed"), list):
                    problems.append(f"{f.parent.name}/{f.name}: its crashes are not a list")
                    res["crashed"] = []
                if res.get("block") != b:
                    problems.append(f"{f.parent.name}/{f.name} records block {res.get('block')!r}, not {b}")
                res["_dir"] = str(f.parent)
                res["_man"] = mans[f.parent]
                records[(rnd, arm, b)] = res
    first = [(b, a) for b, _, _, row in schedule() for a in row]
    mapped0 = next((D.mapped_sig(s) for b, a in first for s in (records.get(("sq1", a, b)) or {}).get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if mapped0 is None:
        problems.append(f"no {ALT} server records what it mapped, so the libraries in use are unchecked")
    attempts = []
    for (rnd, arm, b), res in records.items():
        man = res["_man"]
        servers = {s.get("instance"): s for s in res.get("servers") or []}
        why_srv = {k: M.server_problem(s, arm, man, want, mapped0) for k, s in servers.items()}
        for r in res.get("rows") or []:
            k = r.get("server_instance")
            why = (f"no record of its server instance {k}" if k not in servers else why_srv[k]) or \
                H.row_problem(r, meta)
            attempts.append({"round": rnd, "arm": arm, "block": b, "tag": r.get("tag"),
                             "kind": (meta.get(r.get("tag")) or {}).get("kind"), "level": None,
                             "attempt": r.get("attempt"), "instance": k, "since_ready_s": r.get("since_ready_s"),
                             "answered": True, "row": r, "crash": None, "ok": why is None, "why": why or ""})
        for c in res["crashed"]:
            attempts.append({"round": rnd, "arm": arm, "block": b, "tag": c.get("tag"),
                             "kind": (meta.get(c.get("tag")) or {}).get("kind"), "level": None,
                             "attempt": c.get("attempt"), "instance": c.get("server_instance"),
                             "since_ready_s": c.get("since_ready_s"), "answered": False, "row": None, "crash": c,
                             "ok": False, "why": "crashed"})
    armrun_checks(attempts, records, sampler(run_dir), notes)
    H.attempt_tokens(attempts, notes)
    return {"order": order, "meta": meta, "problems": problems, "notes": notes, "attempts": attempts,
            "records": records, "builds": builds}


def retries(run_dir: Path, n: int) -> list[tuple[str, int, list[str]]]:
    """(arm, block, tags) for retry round n: each arm-run's requests with no counted attempt in the
    rounds before it, in the prompt file's order; m_report's rule over Phase K's blocks."""
    data = load(run_dir)
    common = M.common_reason(data["attempts"])
    if common:
        raise SystemExit(f"{common[1]} of the blocks' {common[2]} requests whose first attempt was answered, a "
                         f"baseline's among them, do not count on it for one reason, '{common[0]}': it is the run's, "
                         f"and retries would repeat it")
    tab = G.table(data["attempts"], ROUNDS[:n])
    out = []
    for b, _, _, row in schedule():
        for arm in row:
            if (Path(run_dir) / f"{ROUNDS[n]}_{arm}_rep{b}").exists():
                continue
            tags = [t for t in data["order"] if (arm, b, t) not in tab]
            if tags:
                out.append((arm, b, tags))
    return out


# ---- the sampler's record and the windows -------------------------------------------
def read_rows(path: Path) -> list[dict]:
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def sampler(run_dir: Path) -> dict:
    """The sampler's record: field 186 as [(midpoint, W, changed, mark)], the 1 s rows with their
    numbers (None where empty), and the marks by label (a label read twice keeps both)."""
    d = Path(run_dir) / "sampler"
    field = []
    for r in read_rows(d / "field186.csv"):
        a, b, mw = num(r.get("t_before")), num(r.get("t_after")), num(r.get("mw"))
        if None not in (a, b, mw):
            field.append(((a + b) / 2, mw / 1000, r.get("changed") == "1", r.get("mark") or ""))
    field.sort()
    state = []
    for r in read_rows(d / "state.csv"):
        t = num(r.get("t"))
        if t is not None:
            state.append({"t": t, **{k: num(v) for k, v in r.items() if k != "t"}})
    state.sort(key=lambda x: x["t"])
    marks: dict[str, list[dict]] = {}
    for r in read_rows(d / "marks.csv"):
        marks.setdefault(r.get("label") or "", []).append(
            {"t_before": num(r.get("t_before")), "t_after": num(r.get("t_after")), "mj": num(r.get("energy_mj")),
             "error": r.get("error") or None})
    return {"field": field, "state": state, "marks": marks}


def field_changes(field: list, lo: float, hi: float) -> list[float]:
    """The midpoints of the reads in [lo, hi] at which field 186's value changed."""
    return [t for t, _, ch, _ in field if lo <= t <= hi and ch]


def heat(state: list[dict], lo: float, hi: float) -> dict:
    """Over the 1 s rows in [lo, hi]: the share of rows with each clock event reason the section
    names, the temperature, the fan, the P-states, and the SM and memory clocks."""
    rows = [s for s in state if lo <= s["t"] <= hi]
    out = {"rows": len(rows)}
    if not rows:
        return out
    for name, bit in (("sw_power_cap", SW_POWER_CAP), ("sw_thermal", SW_THERMAL), ("hw_thermal", HW_THERMAL),
                      ("hw_power_brake", HW_POWER_BRAKE)):
        out[name] = sum(1 for s in rows if s.get("reasons") is not None and int(s["reasons"]) & bit)
    for k in ("temp_c", "fan_pct", "sm_mhz", "mem_mhz"):
        v = [s[k] for s in rows if s.get(k) is not None]
        out[k] = {"mean": st.mean(v), "max": max(v), "min": min(v)} if v else None
    out["pstates"] = sorted({int(s["pstate"]) for s in rows if s.get("pstate") is not None})
    return out


def window(kside: dict, smp: dict, limit: int) -> dict:
    """One arm-run's energy window from the runner's record of it (OUT/k/<arm>__rep<r>.json) and the
    sampler's record; see the module's docstring for the rules."""
    why = []
    lab = f"{kside.get('dir')}__{kside.get('arm')}__rep{kside.get('repeat')}__"
    reads = {e: smp["marks"].get(lab + e, []) for e in ("start", "end")}
    out = {"arm": kside.get("arm"), "block": kside.get("block"), "limit": limit, "energy": False}
    for e in ("start", "end"):
        if len(reads[e]) != 1:
            why.append(f"the counter was read {len(reads[e])} times at the {e} mark, not once")
        elif reads[e][0]["error"] or reads[e][0]["mj"] is None:
            why.append(f"the counter could not be read at the {e} mark: {reads[e][0]['error']}")
        rm = (kside.get("marks") or {}).get(e) or {}
        if not rm.get("confirmed"):
            why.append(f"the {e} mark was not confirmed in time: {rm.get('why') or 'not sent'}")
    reqs = kside.get("requests") or []
    inst = kside.get("window_instance")
    stops = [s for s in kside.get("stops") or [] if s.get("instance") == inst or inst is None]
    starts = [s for s in kside.get("starts") or [] if inst is None or (s.get("instance") or 0) > inst]
    if not reqs:
        why.append("no request was sent")
    crashed = inst is None or any(not r.get("answered") or r.get("attempt") != 1 or r.get("instance") != inst
                                  for r in reqs) or any(s.get("why") != "end" for s in stops) or bool(starts)
    if crashed:
        why.append("the arm-run had a crash, or a request not answered at its first attempt on the server of its "
                   "first mark")
    s0 = reads["start"][0] if len(reads["start"]) == 1 else None
    s1 = reads["end"][0] if len(reads["end"]) == 1 else None
    if s0 and s1 and None not in (s0["t_after"], s1["t_before"]) and reqs:
        first_send = min(r["t_send"] for r in reqs)
        last_recv = max(r["t_recv"] for r in reqs)
        # the stop the second read must precede: the end of the server alive when it was taken, the
        # window's own or, after a crash, the last one's; an arm-run that crashed with no server left
        # at its end has none, and has no energy for its crash already
        stop = next((s["t"] for s in reversed(kside.get("stops") or []) if s.get("why") == "end"), None)
        if not s0["t_after"] < first_send:
            why.append("the first read ended after the first request was sent")
        if not s1["t_before"] > last_recv:
            why.append("the second read began before the last response came")
        if (stop is None and not crashed) or (stop is not None and not s1["t_before"] < stop):
            why.append("the second read began after the server was told to stop")
        lo, hi = (s0["t_before"] + s0["t_after"]) / 2, (s1["t_before"] + s1["t_after"]) / 2
        between = sorted(lb for lb, xs in smp["marks"].items() for x in xs
                         if x["t_before"] is not None and lo < x["t_before"] < hi and not lb.startswith(lab))
        if between:
            why.append(f"the counter was read inside the window for another mark: {between}")
        if s0["mj"] is not None and s1["mj"] is not None:
            out["counter_j"] = (s1["mj"] - s0["mj"]) / 1000
            if out["counter_j"] <= 0:
                why.append(f"the counter did not rise ({out['counter_j']} J)")
        e_f, gap = P.trapezoid([(t, w) for t, w, _, _ in smp["field"]], lo, hi)
        out.update(field_j=e_f, field_gap_s=gap, span_s=hi - lo, field_changes=len(field_changes(smp["field"], lo, hi)))
        if e_f is None or gap is None or gap > GAP_S:
            why.append(f"field 186 has a gap of {gap if gap is None else round(gap, 3)} s in the window, "
                       f"over {GAP_S} s")
        if out.get("counter_j") and e_f:
            out["log_counter_over_field"] = math.log(out["counter_j"] / e_f)
        out["heat"] = heat(smp["state"], lo, hi)
    if kside.get("limit") != limit:
        why.append(f"the runner's record names {kside.get('limit')} W, not the block's {limit} W")
    sgap, problems = armrun_problems(kside, smp, limit)
    out["state_gap_s"] = sgap
    why += problems
    out["why"] = why
    out["energy"] = not why
    return out


def armrun_problems(kside: dict, smp: dict, limit: int) -> tuple:
    """(the 1 s record's longest gap, the reasons) an arm-run counts for nothing, its rates as well
    as its energy: the arm-run runs from its first server's start to its last server's stop; the
    runner read the limit before that start and after that stop, and every reading it made read the
    block's limit in all three readings; the sampler's 1 s record covers the span with no gap above
    STALL_S, holds a row in it, and every row in it gives the block's limit as enforced."""
    why = []
    rd = kside.get("limit_reads") or []
    starts = [x["t"] for x in kside.get("starts") or [] if isinstance(x.get("t"), (int, float))]
    stops = [x["t"] for x in kside.get("stops") or [] if isinstance(x.get("t"), (int, float))]
    if not starts or not stops:
        return None, ["no server start or stop was recorded for the arm-run"]
    a0, a1 = min(starts), max(stops)
    if not any(x["t"] <= a0 for x in rd):
        why.append("the limit was not read before the arm-run's first server started")
    if not any(x["t"] >= a1 for x in rd):
        why.append("the limit was not read after the arm-run's last server stopped")
    if any(not x.get("ok") for x in rd):
        why.append("a reading of the limit around the arm-run was not the block's limit in all three readings")
    rows = [s for s in smp["state"] if a0 <= s["t"] <= a1]
    pts = [a0] + [s["t"] for s in rows] + [a1]
    sgap = max(b - a for a, b in zip(pts, pts[1:]))
    # an empty record over an arm-run longer than STALL_S is a gap of its whole length
    if sgap > STALL_S:
        why.append(f"the sampler's 1 s record has a gap of {round(sgap, 3)} s over the arm-run, over {STALL_S} s")
    bad = sorted({s.get("enforced_mw") for s in rows
                  if s.get("enforced_mw") is None or round(s["enforced_mw"] / 1000) != limit}, key=str)
    if bad:
        why.append(f"the sampler read the enforced limit as {bad} mW during the arm-run, not {limit} W")
    return sgap, why


def armrun_checks(attempts: list[dict], records: dict, smp: dict, notes: list) -> None:
    """The registration's "an arm-run counts only if every reading equals its block's limit" and "an
    arm-run with an empty or broken record counting for nothing", applied to its requests: every
    attempt of an arm-run whose `armrun_problems` names a reason, or whose runner kept no record of
    its window, is not counted, so that the retry rounds send it again."""
    why_of = {}
    for (rnd, arm, b), res in records.items():
        kside = D.read_json(Path(res["_dir"]) / "k" / f"{arm}__rep0.json")
        lim = limit_of(b)
        if not isinstance(kside, dict):
            why_of[(rnd, arm, b)] = "the runner kept no record of the arm-run's limit and window"
        else:
            problems = armrun_problems(kside, smp, lim)[1]
            if problems:
                why_of[(rnd, arm, b)] = "the arm-run's limit or 1 s record: " + "; ".join(problems)
    for a in attempts:
        why = why_of.get((a["round"], a["arm"], a["block"]))
        if why and a["ok"]:
            a["ok"], a["why"] = False, why
    for k, why in sorted(why_of.items()):
        notes.append(f"{k[0]} {k[1]} block {k[2]}: {why}")


def windows(run_dir: Path, dirs=None) -> list[dict]:
    """Every arm-run's window under the run's block directories (or `dirs`)."""
    run_dir = Path(run_dir)
    smp = sampler(run_dir)
    out = []
    for d in dirs or sorted(p for p in run_dir.iterdir() if p.is_dir() and (p / "k").is_dir()):
        for f in sorted((Path(d) / "k").glob("*__rep*.json")):
            kside = D.read_json(f)
            if isinstance(kside, dict):
                # the block's limit from the schedule, never the record's own; the record's directory
                # must be the one it lies in
                w = window(kside, smp, limit_of(kside.get("block")))
                if kside.get("dir") != Path(d).name:
                    w["why"].append(f"the runner's record names the directory {kside.get('dir')!r}, not "
                                    f"{Path(d).name!r}")
                    w["energy"] = False
                out.append({"dir": Path(d).name, **w})
    return out


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: k_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        for arm, b, tags in retries(Path(argv[2]), int(argv[1])):
            print(f"{arm} {b} {','.join(tags)}")
        return 0
    if argv[:1] == ["--windows"] and len(argv) == 2:
        for w in windows(Path(argv[1])):
            print(json.dumps(w, sort_keys=True))
        return 0
    print("usage: k_report.py --retries 1|2 RUN_DIR | --windows RUN_DIR", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
