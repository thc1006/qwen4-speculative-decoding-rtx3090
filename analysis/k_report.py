"""Phase K's report, as PREREGISTRATION.md fixes it (Phase K, "Metrics" to "Predictions"),
and what the harness reads before it (bench/K_HARNESS.md, items 8 and 9).

    python3 analysis/k_report.py results/k1_<stamp>
        the report, printed; exit 0 with verdicts, 1 without ("No verdicts: ..."
        with the reasons, and prediction 1 alone scored where the registration
        says so). It is the same bytes from the same run directory. A
        reading that fails exits 3 with nothing on stdout.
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

Every level, count and threshold is analysis/k2_predictions.py's, imported:
question 1 at Q1_LEVEL (99.83 %) over its 30 comparisons on the rate and on the
energy per token; question 2 by `phase_a` with one-sided Q2_ONE_SIDED (97.5 %)
bounds; question 3 at Q3_LEVEL (99.69 %), the highest limit with the rate shown
lower by `highest_shown` and the limit of least energy by `least_energy_limit`
with one-sided Q3_ONE_SIDED (98.75 %) bounds; the known negative, each arm's
rate in the last block over the first (both 420 W) per prompt, a KN_LEVEL (90 %)
t interval within 1 - EQUIV to 1 + EQUIV; the crash rule at each limit (each
depth's D and O crashes against no speculation's there, weighted by prompt
tokens, a one-sided exact binomial below Phase G's 0.05); MIN_PASSES of PASSES
passes; at most MAX_OUT prompts out; and the readings' agreement, the
tolerance `tolerance` derives from the probe (0.4 %).

The rate's estimator is Phase M's (g_report's `estimate`: per prompt and pass the
log ratio, a prompt and a pass term, Welch-Satterthwaite degrees of freedom).
The energy per token is an arm-run's window's energy over the tokens its
requests generated, read from the counter and from the field-186 integral; a
window counts for energy when it has a figure (`window`) and its two readings
lie within the tolerance of each other. An energy comparison is the log ratio
of two windows in one pass, averaged over the passes with a t interval, passes
less one degrees of freedom, judged with MIN_PASSES passes; every energy
verdict is computed from each reading and stands only when both give it.

The report also describes what the section lists: the readings by limit and arm,
the text and power controls, the floor and every figure less it, each request's
decode-window energy and the same with its ends moved 0.5 s either way,
questions 1 and 3 without each block's first arm-run, each block's settling, the
heat, acceptance and tokens a step, the crashes and the Xid lines; and it scores
predictions 1 to 7, read from the section (`registered_predictions`).

A window has an energy figure only when every one of these holds, each named
when it does not (`window`):

- both marks were read and confirmed by the sampler (its marks.csv), with the
  arm-run's label, the counter readable at both, each read beside a field-186
  sample (read just before it, within FIELD_S);
- the first read's CLOCK_MONOTONIC after-time precedes the first request's send,
  and the second read's before-time follows the last response's receipt and
  precedes the time the server was told to stop;
- the counter was read for this arm-run exactly twice and for no other mark
  between them, and rose;
- the arm-run ran without a crash and every request was answered at its first
  attempt, on the server its first mark was taken on (after a change of the
  limit, the server on which the card settled; a crash while it settled is the
  settling's, recorded with it, and ends no window);
- field 186 was read across the window with no gap above GAP_S (0.25 s), from
  the last read before its first mark to the first after its second (a hole
  around a mark counts in full, not from an end interpolated inside it);
- the sampler's 1 s record covers the whole arm-run, from its first server's
  start to its last server's stop, with no gap above STALL_S (2 s), every row
  with the enforced limit, and every enforced limit the block's;
- the runner read the limit before the first server started and after the last
  stopped, and every reading it made (before each server started, after each
  stopped) read the block's limit in all three readings.

The last two (`armrun_problems`) also take the arm-run's requests out of the
count, whatever its energy, so that the retry rounds send them again
(`armrun_checks`, in `load`).

Whether the readings agree within the tolerance is the report's (`Reading`).
"""
from __future__ import annotations

import bisect
import csv
import hashlib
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
FIELD_S = K2.FIELD_S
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
                 "order_mode": "cyclic", "repeats": 1, "block": block,
                 # the block's registered order (a retry's one arm): `arms` above is a mapping and
                 # compares equal in any order
                 "schedule": [list(arms)]})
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
    problems, notes, material = [], [], []
    order, meta = H.prompt_meta()
    reg_prompt, reg_record = registered_prompt_sha(), registered_record_sha()
    builds, why = read_builds()
    want = H.expected(builds) if builds is not None else None
    tree = builds[ALT].get("tree") if builds is not None else None
    if builds is None:
        material.append(why)
    limit = registered_limit()
    if limit is None:
        problems.append("Phase K's section gives no single request limit")
    if reg_prompt is None or hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest() != reg_prompt:
        material.append(f"{PROMPT_REL} in this tree is not the file Phase K's section registers")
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
                        material += H.material_problems(man, f.parent.name, want, tree, reg_prompt, reg_record)
                        material += model_problems(man, f.parent.name)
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
    smp = sampler(run_dir)
    armrun_checks(attempts, records, smp, notes)
    H.attempt_tokens(attempts, notes)
    first_man = next((mans[k] for k in sorted(mans) if Path(k).name == block_dir(1)), {})
    return {"order": order, "meta": meta, "problems": problems + material, "material": material, "notes": notes,
            "attempts": attempts, "records": records, "builds": builds, "man": first_man, "sampler": smp}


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
             "field_mw": num(r.get("field_mw")), "field_t_mid": num(r.get("field_t_mid")),
             "error": r.get("error") or None})
    return {"field": field, "state": state, "marks": marks}


def field_changes(field: list, lo: float, hi: float) -> list[float]:
    """The midpoints of the reads in [lo, hi] at which field 186's value changed."""
    return [t for t, _, ch, _ in field if lo <= t <= hi and ch]


def heat(state: list[dict], lo: float, hi: float) -> dict:
    """Over the 1 s rows in [lo, hi]: the share of rows with each clock event reason the section
    names, the temperature, the fan, the P-states, and the SM and memory clocks."""
    return heat_rows([s for s in state if lo <= s["t"] <= hi])


def heat_rows(rows: list[dict]) -> dict:
    """`heat` of the given 1 s rows."""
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


def beside_field(read: dict) -> bool:
    """A counter read beside a field-186 sample: the sampler read field 186 just before the counter,
    within FIELD_S of it (bench/k_sampler.py's `mark`)."""
    fm, ft, tb = read.get("field_mw"), read.get("field_t_mid"), read.get("t_before")
    return fm is not None and ft is not None and tb is not None and ft < tb and tb - ft <= FIELD_S


_FIELD: list = []


def field_of(smp: dict) -> "Field":
    """`Field` of the sampler's field-186 list, built once for the list it is given."""
    if not _FIELD or _FIELD[0] is not smp["field"]:
        _FIELD[:] = [smp["field"], Field(smp["field"])]
    return _FIELD[1]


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
        if len(reads[e]) == 1 and not beside_field(reads[e][0]):
            why.append(f"the counter at the {e} mark was not read beside a field-186 sample")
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
        f = field_of(smp)
        e_f, _ = f.trapezoid(lo, hi)
        gap = f.gap(lo, hi)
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


# ---- the report ---------------------------------------------------------------------------------
# every level, count and threshold is analysis/k2_predictions.py's
LIMITS = K2.LIMITS
CAPPED = K2.CAPPED
REF_W = K2.REF
BASE = K2.BASE
DEPTHS = K2.DEPTHS
SET_DEPTH = K2.NEW[2]                 # the depth Phases M and I set, later phases' setting
PAIRS = K2.PAIRS
PASSES = K2.PASSES
MIN_PASSES = K2.MIN_PASSES
MAX_OUT = K2.MAX_OUT
Q1_LEVEL, Q3_LEVEL = K2.Q1_LEVEL, K2.Q3_LEVEL
Q2_ONE_SIDED, Q3_ONE_SIDED = K2.Q2_ONE_SIDED, K2.Q3_ONE_SIDED
KN_LEVEL, EQUIV, NEAR, TEXT_SAME = K2.KN_LEVEL, K2.EQUIV, K2.NEAR, K2.TEXT_SAME
FLOOR_S = K2.FLOOR_S
SENS_PASSES = 2                       # the sensitivity drops two passes of four from most comparisons: see
                                      # `reading`; it is described from two, the fewest an interval needs
F186_SHIFT = K2.F186_PERIOD_S         # a request's window's ends moved one update of field 186
CRASH_P = K2.CRASH_P
READINGS = ("counter", "field")
CRASHED = 3                           # main's exit when the reading itself failed: not 0, 1 or usage's 2
_TOL = None


def tolerance() -> float:
    """The registered agreement between the two readings: twice the probe's largest distance over
    its windows of at least 60 s, rounded up (analysis/k2_predictions.py's `tolerance`)."""
    global _TOL
    if _TOL is None:
        _TOL = K2.tolerance(K2.probe_windows())[1]
    return _TOL


def name(arm: str) -> str:
    return K2.name(arm)


def block_of(lim: int, p: int) -> int:
    """The block at limit `lim` in pass `p` (each limit runs once a pass)."""
    return next(b for b, pp, li, _ in schedule() if li == lim and pp == p)


def first_arm(b: int) -> str:
    return next(o[0] for bb, _, _, o in schedule() if bb == b)


def interval(values: list, level: float) -> dict:
    """The mean of `values` with a t interval over them, len - 1 degrees of freedom."""
    n = len(values)
    out = {"n": n, "m": None, "lo": None, "hi": None, "level": level}
    if n < 2:
        return out
    m = st.mean(values)
    q = A.t_quantile(1 - (1 - level) / 2, n - 1) * st.stdev(values) / math.sqrt(n)
    out.update(m=m, lo=m - q, hi=m + q)
    return out


def direction(e: dict | None) -> str | None:
    """higher, lower, or not shown, from an interval on a log ratio; None when not judged."""
    if e is None or not e.get("judged"):
        return None
    return "higher" if e["lo"] > 0 else "lower" if e["hi"] < 0 else "not shown"


def block_window(w: dict) -> bool:
    """A window of a block's arm-run (bNN): not the warm-up's, not a retry's. A retry's window holds a
    few requests and would stand for the block's arm-run, divided by its 100 requests' tokens."""
    return bool(re.fullmatch(r"b\d\d", w.get("dir") or ""))


def first_attempts_uncounted(data: dict) -> dict:
    """(arm, block) -> why its window has no energy figure although `window` gave it one: every request
    of a block's arm-run must count at its first attempt (a request answered but not counted, a
    degraded draft or a server not the registered one, is sent again in a retry)."""
    by: dict = {}
    for a in data["attempts"]:
        if a["round"] == "sq1":
            by.setdefault((a["arm"], a["block"]), []).append(a)
    out = {}
    for k, xs in by.items():
        ok = {a["tag"] for a in xs if a["attempt"] == 1 and a["ok"]}
        if len(xs) != len(data["order"]) or ok != set(data["order"]):
            out[k] = (f"{len(data['order']) - len(ok)} of its requests did not count at their first attempt "
                      f"({len(xs)} attempts)")
    return out


class Reading:
    """The counted requests and the energy figures of a run, as the comparisons read them."""

    def __init__(self, data: dict, wins: list[dict], skip_first: bool = False, min_passes: int = MIN_PASSES):
        self.tab = G.table(data["attempts"], ROUNDS)
        self.out = H.left_out(self.tab)
        self.order = data["order"]
        self.skip_first = skip_first
        self.min_passes = min_passes
        self.records = data["records"]
        self.fig = {}
        self.ratio = {}
        self.reads = {}
        tol = tolerance()
        uncounted = first_attempts_uncounted(data)
        for w in wins:
            if not block_window(w):
                continue
            why = uncounted.get((w["arm"], w["block"]))
            if why and w.get("energy"):
                w["why"].append(why)
                w["energy"] = False
            # the readings of every block window whose counter rose and whose integral exists, with
            # an energy figure or not: the readings table, the windows outside the tolerance,
            # prediction 3 and the outcome of a limit failing it in more than one pass read them
            lr = w.get("log_counter_over_field")
            if lr is not None and (w.get("counter_j") or 0) > 0:
                self.ratio[(w["arm"], w["block"])] = lr
                self.reads[(w["arm"], w["block"])] = (w["counter_j"], w["field_j"])
            if not w.get("energy"):
                continue
            rec = self.records.get(("sq1", w["arm"], w["block"])) or {}
            tokens = sum(r.get("predicted_n") or 0 for r in rec.get("rows") or [])
            if tokens > 0 and lr is not None and abs(lr) <= tol:
                self.fig[(w["arm"], w["block"])] = {"counter": w["counter_j"] / tokens, "field": w["field_j"] / tokens,
                                                    "span": w["span_s"], "tokens": tokens,
                                                    "counter_j": w["counter_j"], "field_j": w["field_j"]}

    def skipped(self, arm: str, b: int) -> bool:
        return self.skip_first and first_arm(b) == arm

    def lr(self, arm: str, b: int, tag: str):
        if self.skipped(arm, b):
            return None
        a = self.tab.get((arm, b, tag))
        if a is None:
            return None
        r = a["row"]
        return math.log(r["predicted_n"] / r["predicted_ms"]) if r.get("predicted_ms") else None

    def energy(self, arm: str, b: int, reading: str):
        if self.skipped(arm, b):
            return None
        f = self.fig.get((arm, b))
        return None if f is None else f[reading]

    def rate(self, a: str, la: int, c: str, lc: int, level: float) -> dict:
        """Phase M's estimator: per prompt and pass the log ratio of a at la over c at lc, in the
        same pass, averaged over passes and prompts, prompt and pass terms, Welch-Satterthwaite."""
        vals = {}
        for p in range(1, PASSES + 1):
            ba, bc = block_of(la, p), block_of(lc, p)
            for t in self.order:
                x, y = self.lr(a, ba, t), self.lr(c, bc, t)
                if x is not None and y is not None:
                    vals[(t, p)] = x - y
        return G.estimate(vals, level, sorted(self.out), min_blocks=self.min_passes, min_docs=len(self.order) - MAX_OUT,
                          units=tuple(self.order))

    def energy_ratio(self, a: str, la: int, c: str, lc: int, level: float, reading: str) -> dict:
        """The log ratio of two windows' energy per token in one pass, averaged over the passes with
        a t interval, passes less one degrees of freedom; judged with `min_passes` passes."""
        vals = []
        for p in range(1, PASSES + 1):
            x, y = self.energy(a, block_of(la, p), reading), self.energy(c, block_of(lc, p), reading)
            if x is not None and y is not None:
                vals.append(math.log(x) - math.log(y))
        out = interval(vals, level)
        out["judged"] = out["n"] >= self.min_passes and out["m"] is not None
        return out


def both(ests: dict) -> tuple[str | None, str]:
    """An energy verdict stands only when the counter and the integral give it; (verdict, why)."""
    v = {r: direction(ests[r]) for r in READINGS}
    if None in v.values():
        return None, f"fewer than {MIN_PASSES} passes with an energy figure"
    if v["counter"] != v["field"]:
        return None, f"the readings differ (counter {v['counter']}, field 186 {v['field']})"
    return v["counter"], ""


def agreed(picks: dict, show) -> tuple:
    """A choice made from each reading stands when both give it; (choice, why)."""
    if None in picks.values():
        return None, f"fewer than {MIN_PASSES} passes with an energy figure"
    if picks["counter"] != picks["field"]:
        return None, f"the readings differ (counter {show(picks['counter'])}, field 186 {show(picks['field'])})"
    return picks["counter"], ""


def crash_rule(attempts: list[dict]) -> dict:
    """Per MTP arm and limit: its own (D and O) crashes against no speculation's at that limit,
    weighted by the prompt tokens each sent there, a one-sided exact binomial (Phase G's rule)."""
    out = {}
    for lim in LIMITS:
        here = [x for x in attempts if limit_of(x["block"]) == lim]
        tokens = {a: 0 for a in ARMS}
        own = {a: [] for a in ARMS}
        for x in here:
            tokens[x["arm"]] += x["tokens"]
            if x["crash"] is not None and M.crash_counts_as(x["crash"], x["arm"]) in ("D", "O"):
                own[x["arm"]].append(x)
        kb, tb = len(own[BASE]), tokens[BASE]
        for arm in DEPTHS:
            k, t = len(own[arm]), tokens[arm]
            p = G.GP.own_cause_p(k, t, kb, tb) if (k + kb == 0 or t + tb > 0) else None
            readable = sum(1 for x in own[arm] if x["crash"].get("kernel_log_read"))
            p_read = G.GP.own_cause_p(readable, t, kb, tb) if (readable + kb == 0 or t + tb > 0) else None
            failing = p is not None and p < CRASH_P
            out[(arm, lim)] = {"own": k, "base": kb, "tokens": t, "base_tokens": tb, "p": p,
                               "failing": failing, "unreadable": k - readable,
                               "rests_on_unreadable": failing and not (p_read is not None and p_read < CRASH_P)}
    return out


def known_negative(rd: Reading) -> dict:
    """Each arm's rate in the last block (420 W) over its rate in the first (420 W), per prompt, a
    90 % t interval over prompts within 0.99 to 1.01; judged with at most MAX_OUT prompts out."""
    first, last = schedule()[0][0], schedule()[-1][0]
    out = {}
    for arm in ARMS:
        vals = [rd.lr(arm, last, t) - rd.lr(arm, first, t) for t in rd.order
                if t not in rd.out and rd.lr(arm, last, t) is not None and rd.lr(arm, first, t) is not None]
        e = interval(vals, KN_LEVEL)
        e["judged"] = e["n"] >= len(rd.order) - MAX_OUT and e["m"] is not None
        e["holds"] = e["judged"] and e["lo"] >= math.log(1 - EQUIV) and e["hi"] <= math.log(1 + EQUIV)
        out[arm] = e
    return out


def kn_state(kn: dict) -> str:
    if not all(e["judged"] for e in kn.values()):
        return "not judged"
    return "holds" if all(e["holds"] for e in kn.values()) else "fails"


def comparisons(rd: Reading, failing: set, gated: bool, kn: str) -> dict:
    """Questions 1 and 3, the rate and the energy per token. A comparison is not judged when an arm
    in it fails the crash rule at a limit it reads; with the known negative failing or not judged,
    question 3 gives estimates and no verdicts."""
    out = {}
    for a, c in PAIRS:
        for lim in LIMITS:
            out[("q1", a, c, lim)] = _comp("q1", rd, a, lim, c, lim, Q1_LEVEL, failing, gated)
    for a in ARMS:
        for lim in CAPPED:
            x = _comp("q3", rd, a, lim, a, REF_W, Q3_LEVEL, failing, gated)
            if kn != "holds":
                x.update(no_verdict=f"the known negative {kn}", verdict_rate=None, verdict_energy=None)
            out[("q3", a, a, lim)] = x
    return out


def _comp(family, rd, a, la, c, lc, level, failing, gated) -> dict:
    r = rd.rate(a, la, c, lc, level)
    e = {x: rd.energy_ratio(a, la, c, lc, level, x) for x in READINGS}
    fail = sorted({(x, li) for x, li in ((a, la), (c, lc)) if (x, li) in failing})
    why = ("no verdicts in this run" if gated else
           f"{', '.join(f'{name(x)} fails the crash rule at {li} W' for x, li in fail)}" if fail else None)
    ve, ewhy = both(e)
    return {"family": family, "a": a, "la": la, "c": c, "lc": lc, "rate": r, "energy": e,
            "verdict_rate": None if why else direction(r), "verdict_energy": None if why else ve,
            "energy_why": ewhy, "no_verdict": why}


def not_judged(ests: list[dict]) -> str:
    """The registered reason a rate comparison is not judged, from the comparison with the most
    prompts lost: more than MAX_OUT prompts left out by the 32-token and ending rule, or more than
    MAX_OUT left out and short of MIN_PASSES passes together, with both counts."""
    bad = [e for e in ests if not e["judged"]]
    worst = max(bad, key=lambda e: (len(e.get("gone") or []) + len(e.get("short") or []),
                                    len(e.get("gone") or [])))
    g, sh = len(worst.get("gone") or []), len(worst.get("short") or [])
    if g > MAX_OUT:
        return f"more than {MAX_OUT} prompts left out ({g})"
    return f"more than {MAX_OUT} prompts left out or short of passes ({g} left out, {sh} short of {MIN_PASSES} passes)"


def choice(rd: Reading, lim: int, failing: set, gated: bool) -> dict:
    """Question 2 at a limit, by Phase A's rule (`phase_a`): on the rate and, from each reading, on
    the energy per token; the energy's choice stands when both readings give it."""
    out = {"limit": lim}
    if gated:
        return {**out, "rate": None, "energy": None, "why": "no verdicts in this run"}
    bad = [a for a in DEPTHS if (a, lim) in failing]
    if bad:
        why = f"{', '.join(name(a) for a in bad)} fails the crash rule"
        return {**out, "rate": None, "energy": None, "why": why}
    level = G.one_sided(Q2_ONE_SIDED)
    est = {a: rd.rate(a, lim, BASE, lim, level) for a in DEPTHS}
    pair = {(a, b): rd.rate(a, lim, b, lim, level) for a in DEPTHS for b in DEPTHS if a != b}
    if all(e["judged"] for e in [*est.values(), *pair.values()]):
        out["rate"] = K2.phase_a({a: e["m"] for a, e in est.items()}, {k: e["hi"] for k, e in pair.items()}, False)
        out["rate_why"] = ""
    else:
        out["rate"], out["rate_why"] = None, not_judged([*est.values(), *pair.values()])
    picks = {}
    for x in READINGS:
        est_e = {a: rd.energy_ratio(a, lim, BASE, lim, level, x) for a in DEPTHS}
        pair_e = {(a, b): rd.energy_ratio(a, lim, b, lim, level, x) for a in DEPTHS for b in DEPTHS if a != b}
        if all(e["judged"] for e in [*est_e.values(), *pair_e.values()]):
            picks[x] = K2.phase_a({a: e["m"] for a, e in est_e.items()}, {k: e["lo"] for k, e in pair_e.items()},
                                  True)
        else:
            picks[x] = None
    out["energy"], out["energy_why"] = agreed(picks, name)
    out["picks"] = picks
    return out


def bends(rd: Reading, cs: dict, failing: set, gated: bool, kn: str) -> dict:
    """Question 3's two readings of each arm: the highest limit at which its rate is shown lower
    than at 420 W (`highest_shown`), and the limit of least energy per token by Phase A's rule over
    the limits (`least_energy_limit`), from each reading, standing when both give it."""
    out = {}
    level = G.one_sided(Q3_ONE_SIDED)
    for a in ARMS:
        why = ("no verdicts in this run" if gated else f"the known negative {kn}" if kn != "holds" else
               ", ".join(f"{name(a)} fails the crash rule at {li} W" for li in LIMITS if (a, li) in failing) or None)
        q3 = [cs[("q3", a, a, lim)] for lim in CAPPED]
        if why:
            out[a] = {"highest": None, "least": None, "why": why}
            continue
        if all(x["rate"]["judged"] for x in q3):
            highest = K2.highest_shown({x["la"]: direction(x["rate"]) == "lower" for x in q3})
            hwhy = ""
        else:
            highest, hwhy = "not judged", not_judged([x["rate"] for x in q3])
        picks = {}
        for x in READINGS:
            est = {REF_W: 0.0}
            ok = True
            for lim in CAPPED:
                e = cs[("q3", a, a, lim)]["energy"][x]
                ok &= e["judged"]
                est[lim] = e["m"] if e["judged"] else None
            if not ok:
                picks[x] = None
                continue
            bound = {}
            for li in LIMITS:
                for lj in LIMITS:
                    if li != lj:
                        e = rd.energy_ratio(a, li, a, lj, level, x)
                        ok &= e["judged"]
                        bound[(li, lj)] = e["lo"]
            picks[x] = K2.least_energy_limit(est, bound) if ok else None
        least, lwhy = agreed(picks, lambda x: f"{x} W")
        out[a] = {"highest": highest, "highest_why": hwhy, "least": least, "least_why": lwhy, "picks": picks,
                  "why": None}
    return out


def trade_offs(cs: dict) -> list[tuple[str, int]]:
    """Each arm and limit below 420 W whose energy per token is shown lower than at 420 W while its
    rate is not shown more than 2 % lower (the rate's lower bound at question 3's level above 0.98)."""
    out = []
    for a in ARMS:
        for lim in CAPPED:
            x = cs[("q3", a, a, lim)]
            if x["verdict_energy"] == "lower" and x["rate"]["judged"] and x["rate"]["lo"] > math.log(NEAR):
                out.append((a, lim))
    return out


def text_same(rd: Reading) -> dict:
    """(arm, limit) -> (pairs, same): each (prompt, pass) in which the arm's request counted at the
    limit and at 420 W, and in how many its text, reasoning and answer, was the same."""
    out = {}
    for a in ARMS:
        for lim in CAPPED:
            n = same = 0
            for p in range(1, PASSES + 1):
                b, b0 = block_of(lim, p), block_of(REF_W, p)
                for t in rd.order:
                    x, y = rd.tab.get((a, b, t)), rd.tab.get((a, b0, t))
                    if x and y:
                        n += 1
                        same += A.text(x["row"]) == A.text(y["row"])
            out[(a, lim)] = (n, same)
    return out


def outside(rd: "Reading") -> list[tuple]:
    """(block, arm, counter J, field-186 J, log ratio) for each block window whose two readings differ
    by more than the tolerance, in block and arm order."""
    tol = tolerance()
    return [(b, a, *rd.reads[(a, b)], x) for (a, b), x in sorted(rd.ratio.items(), key=lambda kv: (kv[0][1], kv[0][0]))
            if abs(x) > tol]


def without_figure(wins: list[dict]) -> list[tuple]:
    """(dir, arm, reasons) for each block's arm-run with no energy figure, its window's reasons or,
    where the runner kept no record of its window, that."""
    out = [(w["dir"], w["arm"], w["why"]) for w in wins if block_window(w) and not w["energy"]]
    for b, _, _, order in schedule():
        for arm in order:
            if not any(w["dir"] == block_dir(b) and w["arm"] == arm for w in wins):
                out.append((block_dir(b), arm, ["the runner kept no record of its window"]))
    return sorted(out, key=lambda x: (x[0], ARMS.index(x[1]) if x[1] in ARMS else len(ARMS)))


def over_limit(wins: list[dict]) -> list[tuple]:
    """The capped windows whose mean field-186 power lies above their limit: (dir, arm, limit)."""
    return [(w["dir"], w["arm"], w["limit"]) for w in wins if block_window(w) and w.get("field_j")
            and w.get("span_s") and w["limit"] in CAPPED and w["field_j"] / w["span_s"] > w["limit"]]


# ---- the registered predictions, read from the section ----------------------------------------
LIMS = r"(at every limit below 420 W|at every limit|at [0-9, and]+ W)"


def lims_of(words: str) -> list[int]:
    if words == "at every limit":
        return list(LIMITS)
    if words == "at every limit below 420 W":
        return list(CAPPED)
    return [int(x) for x in re.findall(r"\d+", words)]


def arms_of(words: str) -> list[str]:
    if words.strip() == "every arm":
        return list(ARMS)
    names = re.split(r", | and ", words.strip())
    by = {name(a): a for a in ARMS}
    return [by[n] for n in names]


def registered_predictions(text: str | None = None) -> dict:
    """Predictions 4 to 7 as data, from the section's numbered list, which
    analysis/k2_predictions.py prints: q1 {(a, c, lim): (metric, direction)}, q2 {(metric, lim):
    depth}, q3 {(a, lim): [(metric, direction)]}, highest {arm: limit or None}, least {arm: limit}."""
    sec = HB.joined(text if text is not None else phase_k_section(D.read_text(ROOT / "PREREGISTRATION.md") or ""))
    by = {name(a): a for a in ARMS}
    out = {"q1": {}, "q2": {}, "q3": {}, "highest": {}, "least": {}}
    m4 = re.search(r"4\. Question 1: (.*?)\. No other direction is predicted\.", sec)
    for item in m4.group(1).split("; "):
        m = re.match(r"(no speculation|depth \d) against (no speculation|depth \d), (.*)$", item)
        a, c = by[m.group(1)], by[m.group(2)]
        for words, lims in re.findall(rf"(faster|slower|more energy per token|less energy per token) {LIMS}",
                                      m.group(3)):
            metric = "rate" if words in ("faster", "slower") else "energy"
            d = "higher" if words in ("faster", "more energy per token") else "lower"
            for lim in lims_of(lims):
                out["q1"][(a, c, lim)] = out["q1"].get((a, c, lim), []) + [(metric, d)]
    m5 = re.search(rf"5\. Question 2: Phase A's form gives depth (\d) on the rate {LIMS} and on the energy per "
                   rf"token {LIMS}\.", sec)
    depth = by[f"depth {m5.group(1)}"]
    for lim in lims_of(m5.group(2)):
        out["q2"][("rate", lim)] = depth
    for lim in lims_of(m5.group(3)):
        out["q2"][("energy", lim)] = depth
    m6 = re.search(r"6\. Question 3: (.*?)\.(?= 7\.)", sec)
    for part in m6.group(1).split("; "):
        m = re.match(rf"the (rate|energy per token) of (.*) is lower than at 420 W {LIMS}$", part)
        if not m:
            continue
        metric = "rate" if m.group(1) == "rate" else "energy"
        for a in arms_of(m.group(2)):
            for lim in lims_of(m.group(3)):
                out["q3"].setdefault((a, lim), []).append((metric, "lower"))
    m7 = re.search(r"7\. The highest limit at which the rate is shown lower than at 420 W is (.*?)\. The limit of "
                   r"least energy per token by Phase A's form over the limits is (\d+) W for (.*?)\.", sec)
    for part in m7.group(1).split("; "):
        m = re.match(r"(\d+ W|no limit) for (.*)$", part)
        if m:
            for a in arms_of(m.group(2)):
                out["highest"][a] = None if m.group(1) == "no limit" else int(m.group(1).split()[0])
    for a in arms_of(m7.group(3)):
        out["least"][a] = int(m7.group(2))
    return out


def score(preds: dict, kn: dict, kn_s: str, texts: dict, ratios: dict, cs: dict, ch: dict, bd: dict,
          gated: bool, material: list) -> list[tuple[int, str, str]]:
    """(number, hit | missed | not scored, the reading). Prediction 2 is scored on the text counts and 3
    on every window with both readings, whatever the families give; 4 to 7 only where a comparison
    they use gives a verdict; in a run without verdicts 1 alone, when the known negative was judged
    and the prompt file, build and file are the registered ones."""
    out = []
    if kn_s == "not judged" or (gated and material):
        out.append((1, "not scored", f"the known negative {kn_s}" if kn_s == "not judged" else
                    "the run's material is not the registered"))
    else:
        out.append((1, "hit" if kn_s == "holds" else "missed", f"the known negative {kn_s}"))
    if gated:
        for n in range(2, 8):
            out.append((n, "not scored", "no verdicts in this run"))
        return out
    short = [(a, lim) for (a, lim), (n, same) in texts.items() if n > 0 and same / n < TEXT_SAME]
    empty = [(a, lim) for (a, lim), (n, _) in texts.items() if n == 0]
    if short:
        out.append((2, "missed", "below at " + ", ".join(f"{name(a)} {lim} W" for a, lim in short)))
    elif len(empty) == len(texts):
        out.append((2, "not scored", "no (prompt, pass) pair in which both requests counted"))
    else:
        out.append((2, "hit", f"every arm and limit with a pair at least {100 * TEXT_SAME:.0f} %"
                    + ("" if not empty else "; no pair at " + ", ".join(f"{name(a)} {lim} W" for a, lim in empty))))
    tol = tolerance()
    outside = sorted(k for k, v in ratios.items() if v is not None and abs(v) > tol)
    seen = sum(1 for v in ratios.values() if v is not None)
    out.append((3, "not scored" if not seen else "missed" if outside else "hit",
                f"{seen - len(outside)} of {seen} windows within {100 * tol:.1f} %"))
    hits, misses, unscored = 0, [], 0
    for (a, c, lim), items in preds["q1"].items():
        x = cs[("q1", a, c, lim)]
        for metric, d in items:
            got = x["verdict_rate"] if metric == "rate" else x["verdict_energy"]
            if got is None:
                unscored += 1
            elif got == d:
                hits += 1
            else:
                misses.append(f"{name(a)} against {name(c)} at {lim} W, {metric} {got}")
    out.append(_tally(4, hits, misses, unscored))
    hits, misses, unscored = 0, [], 0
    for (metric, lim), depth in preds["q2"].items():
        got = ch[lim][metric]
        if got is None:
            unscored += 1
        elif got == depth:
            hits += 1
        else:
            misses.append(f"{metric} at {lim} W gives {name(got)}")
    out.append(_tally(5, hits, misses, unscored))
    hits, misses, unscored = 0, [], 0
    for (a, lim), items in preds["q3"].items():
        x = cs[("q3", a, a, lim)]
        for metric, d in items:
            got = x["verdict_rate"] if metric == "rate" else x["verdict_energy"]
            if got is None:
                unscored += 1
            elif got == d:
                hits += 1
            else:
                misses.append(f"{name(a)} at {lim} W, {metric} {got}")
    out.append(_tally(6, hits, misses, unscored))
    hits, misses, unscored = 0, [], 0
    for a, lim in preds["highest"].items():
        got = bd[a]["highest"]
        if bd[a]["why"] or got == "not judged":
            unscored += 1
        elif got == lim:
            hits += 1
        else:
            misses.append(f"{name(a)}'s highest limit shown lower is {got if got is not None else 'none'}")
    for a, lim in preds["least"].items():
        got = bd[a]["least"]
        if bd[a]["why"] or got is None:
            unscored += 1
        elif got == lim:
            hits += 1
        else:
            misses.append(f"{name(a)}'s limit of least energy is {got} W")
    out.append(_tally(7, hits, misses, unscored))
    return out


def _tally(n: int, hits: int, misses: list, unscored: int) -> tuple[int, str, str]:
    state = "missed" if misses else "hit" if hits else "not scored"
    words = f"{hits} hit, {len(misses)} missed, {unscored} not scored"
    return n, state, words + (": " + "; ".join(misses) if misses else "")


# ---- what the report describes -----------------------------------------------------------------
def floors(smp: dict, marks_text: str) -> dict:
    """k -> (the floor in W or None, why not): the mean of field 186 between floor k's two marks.
    A floor counts only when the driver recorded the card at P8 for it and both marks confirmed
    (floor_marks.txt; a floor not at P8 is described as such, not taken as the floor), each mark
    was read once without error, field 186 has no gap over GAP_S between them, and every 1 s row
    between them gives P-state 8."""
    out = {}
    for k in (1, 2):
        why = []
        if not re.search(rf"^floor{k}: at P8$", marks_text, re.M):
            why.append("the card was not recorded at P8")
        if re.search(rf"^floor{k}__(start|end): not confirmed", marks_text, re.M):
            why.append("a mark was not confirmed")
        reads = [smp["marks"].get(f"floor{k}__{e}") or [] for e in ("start", "end")]
        if any(len(r) != 1 or r[0]["error"] or None in (r[0]["t_before"], r[0]["t_after"]) for r in reads):
            why.append("a mark was not read once without error")
            out[k] = (None, why)
            continue
        (a,), (b,) = reads
        lo, hi = (a["t_before"] + a["t_after"]) / 2, (b["t_before"] + b["t_after"]) / 2
        if not all(beside_field(x) for x in (a, b)):
            why.append("a mark's counter was not read beside a field-186 sample")
        f = field_of(smp)
        e, _ = f.trapezoid(lo, hi)
        gap = f.gap(lo, hi)
        if e is None or gap is None or gap > GAP_S or hi <= lo:
            why.append(f"field 186 has a gap of {gap if gap is None else round(gap, 3)} s, over {GAP_S} s")
        rows = [s for s in smp["state"] if lo <= s["t"] <= hi]
        if not rows or any(s.get("pstate") != 8 for s in rows):
            why.append("its 1 s rows do not all give P-state 8")
        out[k] = (None if why else e / (hi - lo), why)
    return out


class Field:
    """Field 186's (time, W) points and their times, read once, so that the 8,000 requests' windows
    cost a bisection each; `trapezoid` is nvml_energy_reads.trapezoid's, which lists the times on
    every call."""

    def __init__(self, field: list):
        self.pts = [(t, w) for t, w, _, _ in field]
        self.ts = [p[0] for p in self.pts]

    def trapezoid(self, t0: float, t1: float):
        w0, w1 = P.at(self.pts, self.ts, t0), P.at(self.pts, self.ts, t1)
        if w0 is None or w1 is None:
            return None, None
        inside = self.pts[bisect.bisect_right(self.ts, t0):bisect.bisect_left(self.ts, t1)]
        pts = [(t0, w0)] + inside + [(t1, w1)]
        gap = max(b[0] - a[0] for a, b in zip(pts, pts[1:]))
        return sum((wa + wb) / 2 * (tb - ta) for (ta, wa), (tb, wb) in zip(pts, pts[1:])), gap

    def gap(self, t0: float, t1: float):
        """The longest interval between field 186's samples from the last at or before t0 to the
        first at or after t1, or None without one on each side. `trapezoid`'s gap counts from its
        interpolated ends, so a window of 50 ms inside a hole of seconds reads as no gap."""
        i, j = bisect.bisect_right(self.ts, t0) - 1, bisect.bisect_left(self.ts, t1)
        if i < 0 or j >= len(self.ts):
            return None
        return max((self.ts[k + 1] - self.ts[k] for k in range(i, j)), default=0.0)


def decode_windows(data: dict) -> list[tuple]:
    """(arm, block, tag, start, end, tokens) for each request of a block's arm-run counted in that
    arm-run: its decode window, the `predicted_ms` before its response came (the runner's t_recv,
    on the sampler's clock)."""
    out = []
    tab = G.table(data["attempts"], ROUNDS)
    for (rnd, arm, b), rec in sorted(data["records"].items()):
        if rnd != "sq1":
            continue
        kside = D.read_json(Path(rec["_dir"]) / "k" / f"{arm}__rep0.json") or {}
        recv = {(r.get("tag"), r.get("attempt")): r.get("t_recv") for r in kside.get("requests") or []}
        for t in data["order"]:
            a = tab.get((arm, b, t))
            if a is None or a["round"] != "sq1" or recv.get((t, a["attempt"])) is None:
                continue
            r = a["row"]
            if r.get("predicted_ms") and r.get("predicted_n"):
                hi = recv[(t, a["attempt"])]
                out.append((arm, b, t, hi - r["predicted_ms"] / 1000, hi, r["predicted_n"]))
    return out


def request_energies(data: dict, smp: dict, shift: float = 0.0) -> dict:
    """(arm, block, tag) -> (joules, seconds, tokens) of each counted request's decode window: field
    186 integrated over it, its ends moved by `shift` seconds; none where field 186 has a gap over
    GAP_S in it."""
    f = Field(smp["field"])
    out: dict = {}
    for arm, b, t, lo, hi, n in decode_windows(data):
        e, _ = f.trapezoid(lo + shift, hi + shift)
        gap = f.gap(lo + shift, hi + shift)
        if e is not None and gap is not None and gap <= GAP_S:
            out[(arm, b, t)] = (e, hi - lo, n)
    return out


def request_energy(per: dict, floor: float | None = None) -> dict:
    """(arm, limit) -> the mean over the limit's requests of each request's energy per token, or,
    with `floor`, of its energy less the floor times its decode window, per token."""
    acc: dict = {}
    for (arm, b, _), (e, span, n) in sorted(per.items()):
        acc.setdefault((arm, limit_of(b)), []).append((e - (floor or 0.0) * span) / n)
    return {k: st.mean(v) for k, v in acc.items()}


def decode_heat(data: dict, smp: dict) -> dict:
    """(arm, limit) -> the board in the decode windows of the limit's counted requests: field 186's
    mean power over them (their energy over their length) and `heat` of the 1 s rows inside them."""
    f = Field(smp["field"])
    ts = [s["t"] for s in smp["state"]]            # sorted by `sampler`
    ej: dict = {}
    rows: dict = {}
    for arm, b, t, lo, hi, n in decode_windows(data):
        key = (arm, limit_of(b))
        e, _ = f.trapezoid(lo, hi)
        gap = f.gap(lo, hi)
        if e is not None and gap is not None and gap <= GAP_S:
            x = ej.setdefault(key, [0.0, 0.0])
            x[0] += e
            x[1] += hi - lo
        for s in smp["state"][bisect.bisect_left(ts, lo):bisect.bisect_right(ts, hi)]:
            rows.setdefault(key, {})[s["t"]] = s
    out = {}
    for key in set(ej) | set(rows):
        h = heat_rows(list((rows.get(key) or {}).values()))
        e, span = ej.get(key, (0.0, 0.0))
        h["power_w"] = e / span if span else None
        out[key] = h
    return out


def ends_energy(rd: "Reading", per: dict) -> dict:
    """arm -> the known negative's two ends on energy, described: the last block's window over the
    first's from each reading, and the requests' decode-window energy per token, last over first per
    prompt, with a KN_LEVEL t interval over the prompts."""
    first, last = (schedule()[i][0] for i in (0, -1))
    out = {}
    for arm in ARMS:
        x = {}
        for r in READINGS:
            e0, e1 = rd.energy(arm, first, r), rd.energy(arm, last, r)
            x[r] = None if e0 is None or e1 is None else e1 / e0
        jt = {(b, t): e / n for (a, b, t), (e, _, n) in per.items() if a == arm and b in (first, last) and e > 0}
        vals = [math.log(jt[(last, t)] / jt[(first, t)]) for t in rd.order if (last, t) in jt and (first, t) in jt]
        x["requests"] = interval(vals, KN_LEVEL)
        out[arm] = x
    return out


def outcomes(cs: dict, ch: dict, bd: dict, crash: dict, ratios: dict, kn: str, to: list) -> list[str]:
    """The Decision's outcomes, each as the README is to report it; the settings stay as they are."""
    tol = tolerance()
    out = []
    if all(ch[lim]["rate"] == ch[lim]["energy"] == SET_DEPTH for lim in LIMITS):
        out.append(f"{name(SET_DEPTH)} is the choice on both the rate and the energy per token at every limit: it holds "
                   f"under these caps too.")
    other = [f"{m} at {lim} W: {name(ch[lim][m])}" for lim in LIMITS for m in ("rate", "energy")
             if ch[lim].get(m) and ch[lim][m] != SET_DEPTH]
    if other:
        out.append("Another depth is the choice, where Phases M and I chose " + name(SET_DEPTH) + ": "
                   + "; ".join(other) + ".")
    for lim in LIMITS:
        for m in ("rate", "energy"):
            if ch[lim].get(m) is None:
                out.append(f"Question 2 is not decided on the {m} at {lim} W: "
                           f"{ch[lim].get('why') or ch[lim].get(m + '_why')}.")
    for a, lim in to:
        out.append(f"A trade-off: {name(a)} at {lim} W has its energy per token shown lower than at 420 W with its "
                   f"rate not shown more than 2 % lower.")
    for (a, lim), v in sorted(crash.items(), key=lambda kv: (ARMS.index(kv[0][0]), -kv[0][1])):
        if v["failing"]:
            out.append(f"{name(a)} fails the crash rule at {lim} W ({v['own']} D and O crashes against "
                       f"{v['base']}); the crashes are listed below.")
    for lim in LIMITS:
        passes = sorted({p for p in range(1, PASSES + 1) for a in ARMS
                         if ratios.get((a, block_of(lim, p))) is not None
                         and abs(ratios[(a, block_of(lim, p))]) > tol})
        if len(passes) > 1:
            out.append(f"The windows at {lim} W differ by more than the tolerance in passes "
                       f"{', '.join(map(str, passes))}: the next step is a registered revision with an external meter "
                       f"before energy is read again at that limit.")
    if kn == "fails":
        out.append("The known negative fails: question 3 gives no verdicts, and the next step is a registered rerun "
                   "of the across-limit comparisons before anything else reads them.")
    return out or ["None of the registered outcomes beyond the verdicts above."]


def settling(data: dict) -> list[dict]:
    """Each block entered by a change: its settling's attempts, length, temperatures and cap, from
    the block's first arm-run's record of its window."""
    out = []
    for b, _, lim, order in schedule():
        rec = data["records"].get(("sq1", order[0], b))
        if rec is None:
            continue
        k = D.read_json(Path(rec["_dir"]) / "k" / f"{order[0]}__rep0.json") or {}
        if k.get("settling") is None and not k.get("settlings"):
            continue
        s = k.get("settling") or {}
        out.append({"block": b, "limit": lim, "arm": order[0], "attempts": len(k.get("settlings") or []),
                    "crashes": [(c.get("phase"), c.get("class")) for c in k.get("settling_crashes") or []],
                    "settled": s.get("settled"), "capped": s.get("capped"), "after_s": s.get("ended_after_s"),
                    "requests": len(s.get("rows") or []), "temps": s.get("temp_span_c")})
    return out


def acceptance(rd: Reading) -> dict:
    """(arm, limit) -> (drafts accepted over drafted, tokens a step), over the blocks' counted requests:
    a step makes one token and the drafts it accepted."""
    out = {}
    for a in ARMS:
        for lim in LIMITS:
            n = acc = drafted = 0
            for p in range(1, PASSES + 1):
                b = block_of(lim, p)
                for t in rd.order:
                    x = rd.tab.get((a, b, t))
                    if x and x["round"] == "sq1":
                        r = x["row"]
                        n += r.get("predicted_n") or 0
                        acc += r.get("draft_n_accepted") or 0
                        drafted += r.get("draft_n") or 0
            out[(a, lim)] = (acc / drafted if drafted else None, n / (n - acc) if n > acc else None)
    return out


# ---- the gates ---------------------------------------------------------------------------------
def gates(run_dir: Path, data: dict) -> list[str]:
    """Every registered reason not to compute verdicts."""
    why = list(data["problems"])
    if not (run_dir / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    env = D.read_text(run_dir / "env.txt") or ""
    if not re.search(r"^pilot: 0 ", env, re.M) or "pilot" in run_dir.resolve().parts:
        why.append("env.txt does not record a run that is not a pilot")
    m = re.search(r"^run: (\S+) ", env, re.M)
    if not m or m.group(1) != RUN:
        why.append(f"env.txt names run {m.group(1) if m else None!r}, not {RUN}")
    pc = re.search(r"^positive control: pass \S+ pilot commit ([0-9a-f]{40}) run commit ([0-9a-f]{40})$", env, re.M)
    git = re.search(r"^git: ([0-9a-f]{40}) 0 modified tracked files$", env, re.M)
    if not pc:
        why.append("env.txt records no passing control from a Phase K load pilot")
    elif not (git and git.group(1) == pc.group(2)):
        why.append(f"env.txt's control was required at commit {pc.group(2)}, the run's "
                   f"{git.group(1) if git else 'is not recorded with no file modified'}")
    else:
        why += [f"env.txt's control: {x}" for x in G.pilot_commit_problems(pc.group(1), pc.group(2))]
    zg = data["man"].get("offsets_zeroed")
    if not re.search(r"^offsets_zeroed: yes ", env, re.M) or \
            f"crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed {zg} " \
            f"--limit {REF_W}" not in env:
        why.append("env.txt does not record the offsets zeroed and every check of the card as the zeroed one")
    files = registered_files() or {}
    first = next((v for k, v in files.items() if "00001-of" in k), None)
    if first is None or not re.search(rf"^new model file: {re.escape(first[0])} sha256 {first[1]} \({first[2]} bytes\)$",
                                      env, re.M) or not re.search(r"^model check: checked: 2 files, 2 distinct", env, re.M):
        why.append("env.txt does not record the new file and its second file hashed against their registered sha256")
        data["material"].append("the model files are not recorded as checked against the registration")
    b = data.get("builds")
    tree = b[ALT].get("tree") if b else None
    if not tree or not re.search(rf"^#33778 clone: \S+  HEAD [0-9a-f]{{40}}  tree {tree}  status: clean$", env, re.M):
        why.append("env.txt does not record the #33778 clone at the record's tree with no file modified")
        data["material"].append("the #33778 clone's tree is not recorded as the record's")
    if not (run_dir / "gpu_state_after.txt").exists():
        why.append("the clock-state check at the end of the run is not recorded")
    for f in ("OFFSETS_NOT_RESTORED", "POWER_NOT_RESTORED", "STOPPED.txt"):
        if (run_dir / f).exists():
            why.append(f"the run has {f}")
    for pat in ("HANG.json", "DRIVER_GONE.json", "LOAD_STOPPED.json", "LIMIT_CHANGED.json"):
        for f in sorted(run_dir.glob(f"*/{pat}")):
            why.append(f"{f.parent.name} has {f.name}")
    gone = [block_dir(b) for b, _, _, _ in schedule() if not (run_dir / block_dir(b)).is_dir()]
    if gone:
        why.append(f"the run has no directory for {', '.join(gone)}")
    return why


# ---- the text ----------------------------------------------------------------------------------
def pct(x) -> str:
    return "-" if x is None else f"{100 * (math.exp(x) - 1):+.2f} %"


def ratio_ci(e: dict) -> str:
    if e.get("m") is None:
        return "-"
    return f"{math.exp(e['m']):.4f} [{math.exp(e['lo']):.4f}, {math.exp(e['hi']):.4f}]"


def verdict_word(v: str | None, metric: str) -> str:
    if v is None:
        return "no verdict"
    if v == "not shown":
        return "not shown"
    if metric == "rate":
        return "faster" if v == "higher" else "slower"
    return "more energy per token" if v == "higher" else "less energy per token"


def comp_rows(cs: dict, family: str) -> list[str]:
    out = []
    for key in sorted((k for k in cs if k[0] == family),
                      key=lambda k: (ARMS.index(k[1]), ARMS.index(k[2]), -k[3])):
        x = cs[key]
        what = (f"{name(x['a'])} against {name(x['c'])} at {x['la']} W" if family == "q1"
                else f"{name(x['a'])} at {x['la']} W against 420 W")
        r, ec, ef = x["rate"], x["energy"]["counter"], x["energy"]["field"]
        why = x["no_verdict"] or ("" if r["judged"] else "rate not judged")
        ewhy = x["no_verdict"] or x["energy_why"]
        out.append(f"| {what} | {ratio_ci(r)} | {verdict_word(x['verdict_rate'], 'rate') if not why else why} | "
                   f"{ratio_ci(ec)} | {ratio_ci(ef)} | {ec['n']} | "
                   f"{verdict_word(x['verdict_energy'], 'energy') if not ewhy else ewhy} |")
    return out


def described_rows(cs: dict, family: str) -> list[str]:
    """The estimates of `comp_rows`, with no verdicts."""
    out = []
    for key in sorted((k for k in cs if k[0] == family),
                      key=lambda k: (ARMS.index(k[1]), ARMS.index(k[2]), -k[3])):
        x = cs[key]
        what = (f"{name(x['a'])} against {name(x['c'])} at {x['la']} W" if family == "q1"
                else f"{name(x['a'])} at {x['la']} W against 420 W")
        r, ec, ef = x["rate"], x["energy"]["counter"], x["energy"]["field"]
        out.append(f"| {what} | {ratio_ci(r) if r['judged'] else '-'} | {r.get('blocks', 0) if r['judged'] else '-'} | "
                   f"{ratio_ci(ec) if ec['judged'] else '-'} | {ratio_ci(ef) if ef['judged'] else '-'} | {ec['n']} |")
    return out


def reading(run_dir: Path, data: dict) -> int:
    """The report: every registered verdict, the controls, what is described, the predictions'
    scores. Exit 0 with verdicts, 1 without."""
    why = gates(run_dir, data)
    gated = bool(why)
    wins = windows(run_dir, sorted(p for p in run_dir.iterdir() if p.is_dir() and (p / "k").is_dir()))
    rd = Reading(data, wins)
    crash = crash_rule(data["attempts"])
    failing = {k for k, v in crash.items() if v["failing"]}
    kn = known_negative(rd)
    kn_s = kn_state(kn)
    cs = comparisons(rd, failing, gated, kn_s)
    ch = {lim: choice(rd, lim, failing, gated) for lim in LIMITS}
    bd = bends(rd, cs, failing, gated, kn_s)
    tol = tolerance()
    L = [f"# Phase K: the power limit, decode rate and board energy ({run_dir.name})", ""]
    if gated:
        L += ["No verdicts: " + "; ".join(why) + ".", ""]
    L += [f"Read by `analysis/k_report.py`. Levels, counts and thresholds are `analysis/k2_predictions.py`'s: "
          f"question 1 {100 * Q1_LEVEL:.2f} %, question 2 one-sided {100 * Q2_ONE_SIDED:.1f} %, question 3 "
          f"{100 * Q3_LEVEL:.2f} % and one-sided {100 * Q3_ONE_SIDED:.2f} % for the limit of least energy, the known "
          f"negative {100 * KN_LEVEL:.0f} % within {1 - EQUIV:.2f} to {1 + EQUIV:.2f}, the readings' agreement "
          f"{100 * tol:.1f} %, {MIN_PASSES} of {PASSES} passes, at most {MAX_OUT} prompts out.", ""]
    L += ["## The crash rule", "", "| arm | limit, W | own D and O | of them O by an unreadable kernel log | "
          "no speculation's | p | fails |", "|---|---|---|---|---|---|---|"]
    for (a, lim), v in sorted(crash.items(), key=lambda kv: (ARMS.index(kv[0][0]), -kv[0][1])):
        pv = "-" if v["p"] is None else f"{v['p']:.4f}"
        fails = ("yes, and not without the unreadable logs" if v["rests_on_unreadable"] else "yes") \
            if v["failing"] else "no"
        L.append(f"| {name(a)} | {lim} | {v['own']} | {v['unreadable']} | {v['base']} | {pv} | {fails} |")
    L += ["", "## The known negative", "",
          f"Each arm's rate in block {schedule()[-1][0]} over block {schedule()[0][0]}, both at 420 W, per prompt; "
          f"{kn_s}.", "", "| arm | prompts | ratio [90 % interval] | within |", "|---|---|---|---|"]
    for a in ARMS:
        e = kn[a]
        L.append(f"| {name(a)} | {e['n']} | {ratio_ci(e)} | "
                 f"{('yes' if e['holds'] else 'no') if e['judged'] else 'not judged'} |")
    per = {s: request_energies(data, data["sampler"], s) for s in (0.0, -F186_SHIFT, F186_SHIFT)}
    ends = ends_energy(rd, per[0.0])
    L += ["", "The two ends' energy per token, described: the last block's window over the first's, and the "
          "requests' decode-window energy per token, last over first per prompt, with a 90 % interval.", "",
          "| arm | counter | field 186 | requests [90 % interval] |", "|---|---|---|---|"]
    for a in ARMS:
        x = ends[a]
        L.append(f"| {name(a)} | {_f(x['counter'])} | {_f(x['field'])} | {ratio_ci(x['requests'])} |")
    L += ["", "## Question 1: the arms at each limit", "",
          "| comparison | rate ratio [interval] | rate | energy ratio, counter | energy ratio, field 186 | passes | "
          "energy per token |", "|---|---|---|---|---|---|---|"]
    L += comp_rows(cs, "q1")
    L += ["", "## Question 2: Phase A's rule at each limit", "", "| limit, W | on the rate | on the energy per token |",
          "|---|---|---|"]
    for lim in LIMITS:
        c = ch[lim]
        r = name(c["rate"]) if c.get("rate") else c.get("why") or c.get("rate_why")
        e = name(c["energy"]) if c.get("energy") else c.get("why") or c.get("energy_why")
        L.append(f"| {lim} | {r} | {e} |")
    L += ["", "## Question 3: each arm against itself at 420 W", "",
          "| comparison | rate ratio [interval] | rate | energy ratio, counter | energy ratio, field 186 | passes | "
          "energy per token |", "|---|---|---|---|---|---|---|"]
    L += comp_rows(cs, "q3")
    L += ["", "| arm | highest limit with the rate shown lower | limit of least energy per token |", "|---|---|---|"]
    for a in ARMS:
        x = bd[a]
        if x["why"]:
            L.append(f"| {name(a)} | {x['why']} | {x['why']} |")
            continue
        h = x["highest"]
        h = f"{h} W" if isinstance(h, int) else "none" if h is None else h
        least = f"{x['least']} W" if x["least"] else x["least_why"]
        L.append(f"| {name(a)} | {h} | {least} |")
    to = trade_offs(cs)
    L += ["", "Limits below 420 W whose energy per token is shown lower with the rate not shown more than 2 % lower: "
          + (", ".join(f"{name(a)} at {lim} W" for a, lim in to) if to else "none") + ".", ""]
    L += ["## The outcomes", "", "No decision follows from this phase; the settings stay as they are. What the README "
          "is to report:", ""] + [f"- {x}" for x in (outcomes(cs, ch, bd, crash, rd.ratio, kn_s, to) if not gated
                                                    else ["No verdicts in this run."])] + [""]
    L += ["## The readings", "", f"Each window's counter over its field-186 integral; {100 * tol:.1f} % agreement.", "",
          "| limit, W | arm | windows | mean | lowest | highest | outside |", "|---|---|---|---|---|---|---|"]
    for lim in LIMITS:
        for a in ARMS:
            v = [rd.ratio[(a, block_of(lim, p))] for p in range(1, PASSES + 1)
                 if rd.ratio.get((a, block_of(lim, p))) is not None]
            far = sum(1 for x in v if abs(x) > tol)
            L.append(f"| {lim} | {name(a)} | {len(v)} | {pct(st.mean(v)) if v else '-'} | "
                     f"{pct(min(v)) if v else '-'} | {pct(max(v)) if v else '-'} | {far} |")
    far = outside(rd)
    L += ["", f"Windows whose readings differ by more than {100 * tol:.1f} %, left without an energy figure: "
          f"{len(far)}."]
    for b, a, cj, fj, x in far:
        L.append(f"- {block_dir(b)} {name(a)} at {limit_of(b)} W: counter {cj:.1f} J, field 186 {fj:.1f} J, "
                 f"counter over field {math.exp(x):.4f}")
    nofig = without_figure(wins)
    L += ["", f"Windows without an energy figure: {len(nofig)}."]
    for d, arm, reasons in nofig:
        L.append(f"- {d} {name(arm)}: {'; '.join(reasons)}")
    texts = text_same(rd)
    L += ["", "## Controls (described)", "", "The same text at a limit as at 420 W in the same pass:", ""]
    for (a, lim), (n, same) in sorted(texts.items(), key=lambda kv: (ARMS.index(kv[0][0]), -kv[0][1])):
        L.append(f"- {name(a)} at {lim} W: {same} of {n}")
    over = over_limit(wins)
    L += ["", f"Capped windows whose mean field-186 power exceeds their limit: {len(over)}."]
    fl = floors(data["sampler"], D.read_text(run_dir / "floor_marks.txt") or "")
    L += ["", "## Described", "", "The floor, field 186's mean over 30 s at P8 with no server: "
          + ", ".join(f"floor {k} " + ("- (" + "; ".join(w) + ")" if v is None else f"{v:.1f} W")
                      for k, (v, w) in fl.items()) + "."]
    taken = [v for v, _ in fl.values() if v is not None]
    floor = st.mean(taken) if taken else None
    L += ["", "Energy per token by limit and arm, in J/token, each beside itself less the floor times its span: "
          "the windows' counter and field 186 (mean over windows with a figure), and the requests' decode "
          f"windows from field 186, as read and with their ends moved {F186_SHIFT} s earlier and later (mean "
          "over requests):", "",
          "| limit, W | arm | counter | less floor | field 186 | less floor | requests | less floor | "
          f"-{F186_SHIFT} s | less floor | +{F186_SHIFT} s | less floor |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    req = {s: request_energy(v) for s, v in per.items()}
    req_less = {s: request_energy(v, floor) if floor is not None else {} for s, v in per.items()}
    for lim in LIMITS:
        for a in ARMS:
            fs = [rd.fig[(a, block_of(lim, p))] for p in range(1, PASSES + 1) if (a, block_of(lim, p)) in rd.fig]
            less_c = [(f["counter_j"] - floor * f["span"]) / f["tokens"] for f in fs] if floor is not None else []
            less_f = [(f["field_j"] - floor * f["span"]) / f["tokens"] for f in fs] if floor is not None else []
            cells = [_m(f["counter"] for f in fs), _m(less_c), _m(f["field"] for f in fs), _m(less_f)]
            for s in (0.0, -F186_SHIFT, F186_SHIFT):
                cells += [_f(req[s].get((a, lim))), _f(req_less[s].get((a, lim)))]
            L.append(f"| {lim} | {name(a)} | " + " | ".join(cells) + " |")
    dh = decode_heat(data, data["sampler"])
    L += ["", "The board in the requests' decode windows, by limit and arm (field 186's mean power over them; "
          "the 1 s rows inside them, reasons as rows set):", "",
          "| limit, W | arm | power, W | rows | power cap | SW thermal | HW thermal | HW power brake | C mean | C max | "
          "fan % | SM MHz | memory MHz |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lim in LIMITS:
        for a in ARMS:
            h = dh.get((a, lim)) or {"rows": 0}
            power = "-" if h.get("power_w") is None else f"{h['power_w']:.1f}"
            L.append(f"| {lim} | {name(a)} | {power} | " + heat_cells([h]) + " |")
    sens = Reading(data, wins, skip_first=True, min_passes=SENS_PASSES)
    scs = comparisons(sens, failing, gated, kn_s)
    t1 = A.t_quantile(1 - (1 - Q1_LEVEL) / 2, 1)
    L += ["", f"Questions 1 and 3 without each block's first arm-run, described, at the same levels, from "
          f"{SENS_PASSES} passes or more. In the registered schedule each arm is first in one block at each "
          f"limit, so every pair of question 1 keeps two passes of four; with two passes an energy interval "
          f"has one degree of freedom (t of {t1:.0f} at question 1's level) and says nothing, and the estimates "
          f"are what this describes:", "",
          "| comparison | rate ratio [interval] | passes | energy ratio, counter | energy ratio, field 186 | passes |",
          "|---|---|---|---|---|---|"]
    L += described_rows(scs, "q1") + described_rows(scs, "q3")
    L += ["", "Each block's settling:", ""]
    for s in settling(data):
        how = "settled" if s["settled"] else "stopped at its cap" if s["capped"] else "ended"
        after = "-" if s["after_s"] is None else f"{s['after_s']:.0f}"
        L.append(f"- block {s['block']} at {s['limit']} W, {name(s['arm'])}: {s['attempts']} attempt(s), crashes "
                 f"{s['crashes'] or 'none'}, {how} after {after} s, {s['requests']} requests, temperatures over the "
                 f"last span {s['temps']}")
    L += ["", "The board in the windows, mark to mark, by limit and arm (field 186's mean power over them; the 1 s "
          "rows inside them, reasons as rows set):", "",
          "| limit, W | arm | power, W | rows | power cap | SW thermal | HW thermal | HW power brake | C mean | C max | "
          "fan % | SM MHz | memory MHz |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lim in LIMITS:
        for a in ARMS:
            ws = [w for w in wins if block_window(w) and w["arm"] == a and w["limit"] == lim]
            fj = [(w["field_j"], w["span_s"]) for w in ws if w.get("field_j") and w.get("span_s")]
            power = "-" if not fj else f"{sum(e for e, _ in fj) / sum(s for _, s in fj):.1f}"
            hs = [w["heat"] for w in ws if w.get("heat") and w["heat"].get("rows")]
            L.append(f"| {lim} | {name(a)} | {power} | " + heat_cells(hs) + " |")
    acc = acceptance(rd)
    L += ["", "Acceptance and tokens a step, by limit and arm:", "", "| limit, W | arm | accepted / drafted | tokens a step |",
          "|---|---|---|---|"]
    for lim in LIMITS:
        for a in ARMS:
            x, y = acc[(a, lim)]
            L.append(f"| {lim} | {name(a)} | {_f(x)} | {_f(y)} |")
    L += ["", "Crashes by limit, arm and class (the arm-runs' and the settlings'):", ""]
    seen_any = False
    for x in sorted((x for x in data["attempts"] if x["crash"] is not None),
                    key=lambda x: (x["block"], ARMS.index(x["arm"]), str(x["tag"]))):
        seen_any = True
        L.append(f"- {limit_of(x['block'])} W, {name(x['arm'])}, block {x['block']}, {x['tag']}: class "
                 f"{M.crash_counts_as(x['crash'], x['arm'])}")
    for (rnd, arm, b), rec in sorted(data["records"].items()):
        k = D.read_json(Path(rec["_dir"]) / "k" / f"{arm}__rep0.json") or {}
        for c in k.get("settling_crashes") or []:
            seen_any = True
            L.append(f"- {limit_of(b)} W, {name(arm)}, block {b}, settling ({c.get('phase')}): class {c.get('class')}")
    if not seen_any:
        L.append("- none")
    xids = D.kernel_xids(run_dir)
    L += ["", "Xid lines: " + ("the kernel log was not read" if xids is None else str(len(xids)))]
    if xids:
        L.append("")
    for x in xids or []:
        L.append(f"- {x[3]}")
    preds = registered_predictions()
    L += ["", "## The predictions", ""]
    for n, state, words in score(preds, kn, kn_s, texts, rd.ratio, cs, ch, bd, gated, data["material"]):
        L.append(f"{n}. {state}: {words}")
    if data["notes"]:
        L += ["", "## Notes", ""] + [f"- {x}" for x in data["notes"]]
    sys.stdout.write("\n".join(L) + "\n")
    return 1 if gated else 0


def heat_cells(hs: list[dict]) -> str:
    """The heat table's cells over several `heat` results: rows and the rows each reason was set
    in, summed; the temperature's mean of means and its highest; the fan's and clocks' mean of means."""
    hs = [h for h in hs if h.get("rows")]

    def tot(k):
        return sum(h.get(k, 0) for h in hs)

    def mean_of(k, f="mean"):
        v = [h[k][f] for h in hs if h.get(k)]
        return "-" if not v else f"{(max(v) if f == 'max' else st.mean(v)):.1f}"
    return " | ".join(str(x) for x in (tot("rows"), tot("sw_power_cap"), tot("sw_thermal"), tot("hw_thermal"),
                                       tot("hw_power_brake"), mean_of("temp_c"), mean_of("temp_c", "max"),
                                       mean_of("fan_pct"), mean_of("sm_mhz"), mean_of("mem_mhz")))


def _m(xs) -> str:
    v = list(xs)
    return "-" if not v else f"{st.mean(v):.4f}"


def _f(x) -> str:
    return "-" if x is None else f"{x:.4f}"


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
    if len(argv) == 1 and not argv[0].startswith("-"):
        run_dir = Path(argv[0])
        # a failure of the reading itself is no reading: it exits CRASHED and prints nothing on
        # stdout, so that it cannot be read as a run without verdicts
        try:
            return reading(run_dir, load(run_dir))
        except Exception as e:      # noqa: BLE001
            print(f"k_report.py could not read {run_dir}: {type(e).__name__}: {e}", file=sys.stderr)
            return CRASHED
    print("usage: k_report.py RUN_DIR | --retries 1|2 RUN_DIR | --windows RUN_DIR", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
