"""Phase P's load pilot, read from the pilot's records (bench/P_HARNESS.md, item 4).

    python3 bench/p_control.py results/pilot/pload_<stamp>
        reads the pilot, writes p_control.json beside it, exits 0 when it passes
    python3 bench/p_control.py --require results/pilot/pload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=p1: the control read again from the
        records, the same as p_control.json, passing, from a pilot that ran with no
        tracked file modified on <sha> (HEAD), or on an ancestor of it whose tree
        differs in PREREGISTRATION.md alone (analysis/g_report.py's
        `pilot_commit_problems`)

PREREGISTRATION.md, Phase P, "Load pilot". The pilot (bench/run_d.sh D_PILOT=load-p1)
starts each of the eight arms once with the run's argv and request bodies, with both
clock offsets at 0, warms it up and sends the first two prompts, and each MTP arm at two
and four in flight the further prompts bench/p_plan.py names, for crashes only. The
registered checks:

- Phase N's pilot checks for every arm (bench/n_control.py), read for its arm's Qwen4
  arm of the same speculation: each server's commit, libraries, mapped objects, argv,
  file, architecture, draft context and MTP parameters, its warm-up, a baseline that
  drafts nothing, every streamed request read as Phase I's rules require, the log's
  step counts of each MTP request, a log scrubbed of every time, no allocation failure,
  no `Drafts may degrade` line; each server's resident memory, the host's available
  memory and its time to ready recorded. An arm at N in flight's argv is its Qwen4
  arm's with `--parallel N -cb` and `-c 16384N`.
- In place of Phase N's opening and reasoning checks: a thinking-on arm's first prompt,
  rendered with the arm's thinking state (`/apply-template`), ends with the template's
  opening and its responses carry reasoning text; a `-think0` arm's ends with the
  opening and an empty think block, `<think></think>` in Qwen4's template, and its
  responses carry none.
- Each MTP arm, the `-think0` and the in-flight arms too, accepts over its first two
  prompts at least Phase N's floor at depth 2, read from Phase P's section and held to
  analysis/n_predictions_output.md (analysis/p_predictions.py `n_pilot_acceptance`).
- Each arm at N in flight logs N slots of 16,384 tokens and no unified cache; its
  warm-up is N requests, one to each slot, all in flight at once; its client reached
  N requests in flight over its pilot requests after the warm-up, the further prompts
  included, where the arm sends them (over the warm-up for an arm that sends none);
  its slots' counts match its log.
- The kernel log can be read: the driver read it before the run (env.txt), and no
  crash record says it could not.
- No response collapses but by Collapse's exemption: the same prompt collapsing in the
  same way in the 1-in-flight thinking-on responses of the pilot (another response
  than itself) or of Phase N (analysis/p_predictions.py `counts_against`).
- Peak memory at least 512 MiB under the 24,123 MiB CUDA reports.
- No crash: a crash in the pilot is not retried past, so any crash fails it.

The pilot keeps counts and the checks' outcomes, not the timings of a request: a row
that keeps a key outside the pilot's row fails the control.
"""
from __future__ import annotations

import functools
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import p_predictions as PP  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"p_control_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NC = _bench("n_control")             # Phase N's control: its readings of a pilot server and row
PL = _bench("p_plan")                # the pilot's further prompts
GC, HC, IC = NC.GC, NC.HC, NC.IC

ARMS = PP.ARMS
BUILD = NR.BUILD
VERDICT = "p_control.json"
SUB = "p1"
MARGIN_MIB = NP.MARGIN_MIB
CUDA_TOTAL_MIB = NP.CUDA_MIB
TASK_COUNTS = ("log_draft_generated", "log_draft_accepted")
KERNEL_LOG_CMD = "sudo -n journalctl -k --no-pager -o short-iso --since @{since}"
XID_WAIT_S = 10                       # the runner's default: run_d.sh sets neither
EMPTY_THINK = "</think>"             # Qwen4's template with thinking off: `<think></think>` after the opening
ROW_KEYS = tuple(NC.ROW_KEYS) + ("slot", "think", "concurrency", "collapse", "collapse_unit",
                                 "log_draft_accepted", "log_draft_generated")
FLOOR = re.compile(r"over its first two prompts to Phase N's floor at depth 2: at least ([0-9.]+), ([0-9.]+) times "
                   r"Qwen4's ([0-9.]+) over the same prompts in Phase I")


def level(arm: str) -> int:
    m = re.search(r"-c(\d+)$", arm)
    return int(m.group(1)) if m else 1


def thinks(arm: str) -> bool:
    return not arm.endswith(PP.THINK_OFF)


def base(arm: str) -> str:
    """The arm's Qwen4 arm of Phase N, of the same speculation."""
    return PP.MTP if arm.startswith("spec-") else PP.BASE


def sends_long(arm: str) -> bool:
    """Whether the pilot sends an arm the further prompts: an MTP arm at two or four in flight."""
    return D.is_mtp(base(arm)) and level(arm) > 1


def read_json(p: Path):
    return GC.read_json(p)


def section() -> str:
    """Phase P's section, its lines joined."""
    text = (ROOT / NP.PREREG).read_text(encoding="utf-8")
    m = re.search(r"^## Phase P:.*?(?=^## |\Z)", text, re.M | re.S)
    return re.sub(r"\s+", " ", m.group(0)) if m else ""


def registered_floor() -> tuple[float | None, str | None]:
    """(the least share of drafted tokens an MTP arm must accept over its first two prompts, why not): the
    section's one sentence, its numbers the ones analysis/n_predictions_output.md prints."""
    got = FLOOR.findall(section())
    if len(got) != 1:
        return None, "Phase P's section does not give the pilot's acceptance floor, once"
    try:
        n = PP.n_pilot_acceptance()
    except SystemExit as e:
        return None, f"Phase N's pilot floor cannot be read: {e}"
    if tuple(got[0]) != (n["floor"], n["half"], n["share"]):
        return None, (f"Phase P's section gives the floor as {got[0][0]}, {got[0][1]} times {got[0][2]}, not "
                      f"analysis/n_predictions_output.md's {n['floor']}, {n['half']} times {n['share']}")
    return float(n["floor"]), None


@functools.lru_cache(maxsize=1)
def phase_n_hits() -> dict:
    """{tag: [{rule, unit, arm}]}: the collapses of Phase N's two Qwen4 arms, every block, by the detector."""
    out: dict = {}
    for (a, _b, t), r in PP.load_n()["rows"].items():
        if a not in (PP.BASE, PP.MTP):
            continue
        rule = PP.collapse(r)
        if rule:
            text = (r.get("reasoning_content") or "") + (r.get("content") or "")
            unit = PP.repeat_unit(PP.tail(text, r.get("predicted_n") or 0)) if rule == "repeat" else None
            out.setdefault(t, []).append({"rule": rule, "unit": unit, "arm": a})
    return out


def to_level_one(arm: str, srv: dict, binary: str | None) -> tuple[dict | None, str | None]:
    """The server as its Qwen4 arm of Phase N would be at one request in flight, for Phase N's checks: an arm
    at N in flight must run `--parallel N -cb` and `-c 16384N` and log N slots of 16,384 tokens; those are
    read here and put back to `--parallel 1`, `-c 16384` and one slot. The flags are read after the build's
    `binary` only: the driver pins the server with `taskset -c CPUS` before it, whose `-c` is not the
    server's."""
    n = level(arm)
    if n == 1:
        return srv, None
    argv = list(srv.get("argv") or [])
    facts = srv.get("server_log_facts") if isinstance(srv.get("server_log_facts"), dict) else {}
    if not binary or binary not in argv:
        return None, f"its argv does not run the build's server {binary!r}"
    b = argv.index(binary) + 1
    try:
        i, j = b + argv[b:].index("--parallel"), b + argv[b:].index("-c")
    except ValueError:
        return None, "its argv has no --parallel or no -c after the server"
    if argv[i:i + 3] != ["--parallel", str(n), "-cb"] or argv[j + 1] != str(PP.CTX * n):
        return None, (f"its argv runs {argv[i:i + 3]} and -c {argv[j + 1:j + 2]}, not --parallel {n} -cb and "
                      f"-c {PP.CTX * n}")
    if (facts.get("n_slots"), facts.get("n_ctx_slot")) != (n, PP.CTX):
        return None, (f"its log shows n_slots {facts.get('n_slots')} and n_ctx_slot {facts.get('n_ctx_slot')}, not "
                      f"{n} and {PP.CTX}")
    if srv.get("kv_unified") != "false":
        return None, f"its log does not show a cache for each slot (kv_unified {srv.get('kv_unified')!r})"
    argv[j + 1] = str(PP.CTX)
    argv[i:i + 3] = ["--parallel", "1"]
    return {**srv, "argv": argv, "server_log_facts": {**facts, "n_slots": 1}}, None


def server_problem(srv: dict, arm: str, man: dict, want: dict | None, mapped0) -> str | None:
    """Why a pilot server fails Phase N's checks of a counted request's server, read for its Qwen4 arm."""
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    one, why = to_level_one(arm, srv, sb.get(BUILD))
    if why:
        return why
    return NR.server_problem(one, base(arm), man, want, mapped0)


def step_problems(arm: str, row: dict) -> list[str]:
    """An MTP request's step counts in the log: at one in flight the statistics line after it minus the one
    before (Phase N's), and at every level its own task's `draft acceptance` line, the only per-request count
    when the slots interleave (bench/retest_runner.py `p_finish_instance`). A baseline keeps neither."""
    t = row.get("tag")
    if not D.is_mtp(base(arm)):
        kept = [k for k in TASK_COUNTS if row.get(k) is not None]
        return [f"{arm} {t}: a baseline's row keeps draft counts {kept}"] if kept else []
    why = []
    lacks = NR.step_counts_missing(row, base(arm)) if level(arm) == 1 else []
    lacks += [k for k in TASK_COUNTS if not (isinstance(row.get(k), int) and not isinstance(row.get(k), bool))]
    if lacks:
        why.append(f"{arm} {t}: its row lacks the log's step counts {lacks}")
    elif not (row["log_draft_generated"] > 0 and (level(arm) > 1 or row["log_draft_calls"] > 0)):
        why.append(f"{arm} {t}: the log counts no draft step for it")
    return why


# bench/retest_runner.py's REQUEST_TIMEOUT_DEFAULT: a load pilot waits this long for every request and records
# whether each came within the registered limit
PILOT_TIMEOUT_S = 900


def manifest_problem(man, want: dict | None, tree: str | None, reg_record: str | None, pilot: list[str]) -> str | None:
    """Why the pilot's manifest is not the registered pilot, or None."""
    if not isinstance(man, dict):
        return f"{SUB}/manifest.json is missing or not JSON"
    q4 = man.get("alt_target")
    need = {"load_pilot": True, "pilot_set": None, "prompt_set": "h100", "think": "on", "log_args": ["-lv", "4"],
            "repeats": 1, "order_mode": "cyclic", "max_tokens": PP.CAP, "cache_prompt": "off", "logprobs": False,
            "concurrency": 1, "prompt_file_sha256": NR.registered_prompt_sha(), "bin_suffix": NB.SUFFIX,
            "arm_build": {a: BUILD for a in ARMS}, "build_record": {"path": NB.RECORD_REL, "sha256": reg_record},
            "build_expect": want, "build_tree": tree, "stream": True, "arm_streamed": {a: True for a in ARMS},
            "request_body": NR.REQUEST_BODY, "client_cpus": NR.CLIENT_CPUS, "model_suffix": NP.SUFFIX4,
            "p_run": True, "arm_think": {a: thinks(a) for a in ARMS},
            "arm_concurrency": {a: (level(a) if level(a) > 1 else None) for a in ARMS},
            "p_pilot_long": pilot, "kernel_log_cmd": KERNEL_LOG_CMD, "xid_wait_s": XID_WAIT_S, "block": None,
            "arm_target": {a: q4 for a in ARMS}, "target": q4,
            "arms": {a: D.flags_of(base(a)) for a in ARMS}, "only_tags": None,
            "request_limits": {"all": PP.HANG_S}, "request_timeout_s": PILOT_TIMEOUT_S}
    absent = [k for k in ("pilot_set", "only_tags") if k not in man]
    if absent:
        return f"{SUB}/manifest.json does not record {', '.join(absent)}"
    bad = {k: man.get(k) for k, v in need.items() if man.get(k) != v}
    if bad:
        return f"{SUB}/manifest.json is not the registered pilot: {sorted(bad)}"
    for k in ("model2_suffix", "alt_target2", "n_build"):
        if man.get(k) is not None:
            return f"{SUB}/manifest.json names Phase N's second model ({k})"
    return None


def collapse_problems(records: dict) -> tuple[list[str], list[dict]]:
    """(the collapses that count, each as a reason; every collapse with whether it was exempted)."""
    why, seen = [], []
    ones = {a: records.get(a) for a in (PP.BASE, PP.MTP)}
    n_hits = None
    for arm, r in records.items():
        for x in r.get("rows") or []:
            rule = x.get("collapse")
            if not rule:
                continue
            t = x.get("tag")
            hit = {"rule": rule, "unit": x.get("collapse_unit")}
            ref = []
            for a, o in ones.items():
                for y in (o or {}).get("rows") or []:
                    if y is not x and y.get("tag") == t and y.get("collapse"):
                        ref.append({"rule": y["collapse"], "unit": y.get("collapse_unit"), "arm": a})
            if n_hits is None:
                try:
                    n_hits = phase_n_hits()
                except SystemExit as e:
                    why.append(f"Phase N's responses cannot be read for the collapse's exemption: {e}")
                    n_hits = {}
            ref += n_hits.get(t, [])
            counts = PP.counts_against(hit, ref)
            seen.append({"arm": arm, "tag": t, "rule": rule, "unit": hit["unit"], "counts": counts})
            if counts:
                why.append(f"{arm} {t}: its response collapses ({rule}"
                           f"{', unit ' + repr(hit['unit']) if hit['unit'] else ''}), and the same prompt does not "
                           f"collapse the same way in the 1-in-flight thinking-on responses of the pilot or Phase N")
    return why, seen


def control(pilot: Path) -> dict:
    """The control's verdict and what it read, as p_control.json holds it."""
    why: list[str] = []
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-p1 ", env, re.M):
        why.append("env.txt does not record a Phase P load pilot (pilot: load-p1)")
    if not git:
        why.append("env.txt records no commit")
    reg = NR.registered_files()
    if reg is None:
        why.append("Phase N's section gives a model file's path, sha256 and size other than once")
    else:
        q4, q4b = reg["qwen4"], reg["qwen4-second"]
        if not (re.search(rf"^new model file: {re.escape(q4[0])} sha256 {q4[1]} \({q4[2]} bytes\)$", env, re.M)
                and re.search(rf"^its second file: {re.escape(q4b[0])} sha256 {q4b[1]} \({q4b[2]} bytes\)$", env,
                              re.M)
                and re.search(r"^model check: checked: 2 files, 2 distinct", env, re.M)):
            why.append("env.txt does not record Qwen4's two files hashed against their registered sha256")
        if re.search(r"^Qwen3\.6's file: ", env, re.M):
            why.append("env.txt records Qwen3.6's file, which Phase P does not run")
    if not re.search(r"^kernel log: read by sudo -n journalctl -k before the run$", env, re.M):
        why.append("env.txt does not record that the kernel log was read before the pilot")
    try:
        long_ = PL.pilot()
    except SystemExit as e:
        long_ = None
        why.append(f"the pilot's further prompts cannot be chosen: {e}")
    if long_ is not None and not re.search(rf"^Phase P pilot's further prompts: {re.escape(','.join(long_))}$", env,
                                           re.M):
        why.append("env.txt does not record bench/p_plan.py's further prompts")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    if (pilot / "STOPPED.txt").exists():
        why.append(f"the pilot was stopped: {(D.read_text(pilot / 'STOPPED.txt') or '').strip()}")
    sub = pilot / SUB
    for f, what in (("LOAD_STOPPED.json", "four attempts of a request crashed, a load failure among them"),
                    ("HANG.json", f"a request went unanswered within {PP.HANG_S} s while its server was alive"),
                    ("DRIVER_GONE.json", "the runner found its driver gone"),
                    ("CRASH_GATE_FAILED", "the zeroed check failed after a crash")):
        if (sub / f).exists():
            why.append(f"the pilot stopped: {what} ({f})")
    if not ((sub / "RUN_COMPLETE.json").exists() or (sub / "RUN_FAILED.json").exists()):
        why.append(f"the runner wrote neither {SUB}/RUN_COMPLETE.json nor {SUB}/RUN_FAILED.json")
    build, reg_record, bwhy = NR.read_build()
    want = NR.expected(build) if build is not None else None
    tree = build["tree"] if build is not None else None
    if build is None:
        why.append(bwhy)
    man = read_json(sub / "manifest.json")
    p = manifest_problem(man, want, tree, reg_record, long_)
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    if want is not None and man.get("server_lib_sha256") != {BUILD: want[BUILD]["lib_sha256"]}:
        why.append(f"{SUB}/manifest.json: the libraries beside the binary are not the record's")
    floor, fwhy = registered_floor()
    if fwhy:
        why.append(fwhy)
    files = NP.files()
    opening = files["qwen4"]["generation_opening"]
    order = man.get("prompt_tags") or []
    first = order[:PP.PILOT_PROMPTS]
    records = {}
    for arm in ARMS:
        r = read_json(sub / f"{arm}__rep0.json")
        if isinstance(r, dict):
            records[arm] = r
    mapped0 = next((D.mapped_sig(s) for r in records.values() for s in r.get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if records:
        why += GC.zeroed_problems(pilot, man, list(records.values()))
    counts = {}
    for arm in ARMS:
        r = records.get(arm)
        if r is None:
            why.append(f"{arm}: no record")
            continue
        n = level(arm)
        rows = r.get("rows") or []
        crashed = r.get("crashed") if isinstance(r.get("crashed"), list) else []
        servers = r.get("servers") or []
        for c in crashed:
            why.append(f"{arm}: a crash in the pilot (class {c.get('class')}, {c.get('phase')}"
                       f"{'' if c.get('kernel_log_read', True) else ', the kernel log unreadable'}), which is not "
                       f"retried past")
        if len(servers) != 1:
            why.append(f"{arm}: {len(servers)} server instances, not one")
        if not rows:
            why.append(f"{arm}: answered no request, so its server's checks were never made")
        want_tags = first + ((long_ or []) if sends_long(arm) else [])
        if r.get("queued") != want_tags:
            why.append(f"{arm}: its queue is {r.get('queued')}, not {want_tags}")
        if sorted(str(x.get("tag")) for x in rows) != sorted(want_tags):
            why.append(f"{arm}: answered {sorted(str(x.get('tag')) for x in rows)}, not {sorted(want_tags)}")
        memory = []
        for s in servers:
            k = s.get("instance")
            p = server_problem(s, arm, man, want, mapped0)
            if p:
                why.append(f"{arm} instance {k}: {p}")
            if s.get("slot_problems") != []:
                why.append(f"{arm} instance {k}: its slots' counts do not match its log: {s.get('slot_problems')}")
            if s.get("degrade_lines") != 0:
                why.append(f"{arm} instance {k}: `{GC.DEGRADE}` lines: {s.get('degrade_lines')}")
            w = s.get("warmup") if isinstance(s.get("warmup"), dict) else {}
            if (w.get("ok"), w.get("slots"), w.get("requests")) != (True, list(range(n)), n):
                why.append(f"{arm} instance {k}: its warm-up is not {n} requests, one to each slot ({w!r})")
            if not sends_long(arm) and w.get("in_flight") != n:
                why.append(f"{arm} instance {k}: at most {w.get('in_flight')} of its {n} warm-ups were in flight "
                           f"at once")
            np_ = s.get("n_pilot") if isinstance(s.get("n_pilot"), dict) else {}
            tail = np_.get("rendered_tail")
            end = opening if thinks(arm) else opening + EMPTY_THINK
            if np_.get("rendered_think") is not thinks(arm) or not (isinstance(tail, str) and tail.endswith(end)):
                why.append(f"{arm} instance {k}: the prompt it renders for the first prompt ends with "
                           f"{(tail or '')[-len(end) - 8:]!r}, not {end!r} (thinking {'on' if thinks(arm) else 'off'})")
            if not (isinstance(np_.get("rss_mib"), int) and isinstance(np_.get("host_available_mib"), int)):
                why.append(f"{arm} instance {k}: its resident memory and the host's available memory are not recorded")
            if not isinstance(s.get("n_ready_s"), (int, float)):
                why.append(f"{arm} instance {k}: its time from start to ready is not recorded")
            memory.append({"instance": k, "rss_mib": np_.get("rss_mib"),
                           "host_available_mib": np_.get("host_available_mib"), "ready_s": s.get("n_ready_s")})
        if sends_long(arm) and r.get("max_client_requests_in_flight") != n:
            why.append(f"{arm}: its pilot requests after the warm-up reached at most "
                       f"{r.get('max_client_requests_in_flight')} in flight, not {n}")
        totals = []
        for s in servers:
            text = D.read_text(sub / str(s.get("server_log") or "")) if s.get("server_log") else None
            if text is None:
                why.append(f"{arm} instance {s.get('instance')}: its server log cannot be read")
                continue
            why += HC.log_problems(arm, s.get("instance"), text)
            totals += [int(x) for x in GC.CUDA_TOTAL.findall(text)]
        peak = (r.get("load_pilot") or {}).get("peak_mib")
        if not totals or len(set(totals)) != 1:
            why.append(f"{arm}: its server logs give CUDA's total as {sorted(set(totals))}, not one value")
        else:
            if totals[0] != CUDA_TOTAL_MIB:
                why.append(f"{arm}: its server logs give CUDA's total as {totals[0]} MiB, not the registered "
                           f"{CUDA_TOTAL_MIB}")
            if not isinstance(peak, int) or peak > totals[0] - MARGIN_MIB:
                why.append(f"{arm}: peak {peak} MiB, not at least {MARGIN_MIB} MiB under the {totals[0]} MiB CUDA "
                           f"reports")
        if not D.is_mtp(base(arm)) and any(x.get("draft_n") or x.get("drafted_any") for x in rows):
            why.append(f"{arm}: a baseline whose request drafted tokens")
        for x in rows:
            t = x.get("tag")
            kept = sorted(k for k in x if k not in ROW_KEYS)
            if kept:
                why.append(f"{arm} {t}: the row keeps {kept}")
            if (x.get("think"), x.get("concurrency")) != (thinks(arm), n):
                why.append(f"{arm} {t}: sent with thinking {x.get('think')} at {x.get('concurrency')} in flight")
            if x.get("slot") not in range(n):
                why.append(f"{arm} {t}: sent to slot {x.get('slot')!r}, not one of its {n}")
            why += IC.stream_problems(base(arm), x)
            if thinks(arm) and not x.get("n_reasoning_chars"):
                why.append(f"{arm} {t}: its response carries no reasoning text")
            if not thinks(arm) and x.get("n_reasoning_chars") != 0:
                why.append(f"{arm} {t}: thinking off, its response carries reasoning text "
                           f"({x.get('n_reasoning_chars')} characters)")
            why += step_problems(arm, x)
        two = [x for x in rows if x.get("tag") in first]
        drafted = sum(x.get("draft_n") or 0 for x in two)
        accepted = sum(x.get("draft_n_accepted") or 0 for x in two)
        if D.is_mtp(base(arm)) and floor is not None:
            if sorted(x.get("tag") for x in two) != sorted(first):
                why.append(f"{arm}: acceptance not measured on its first two prompts")
            elif not drafted or accepted / drafted < floor:
                why.append(f"{arm}: over its first two prompts it accepted {accepted} of {drafted} drafted tokens, "
                           f"less than the registered floor {floor}")
        counts[arm] = {"answered": len(rows), "level": n, "think": thinks(arm), "drafted": drafted,
                       "accepted": accepted, "peak_mib": peak, "instances": len(servers), "memory": memory,
                       "max_in_flight": r.get("max_client_requests_in_flight"),
                       "crashes": [{"tag": c.get("tag"), "class": c.get("class"), "phase": c.get("phase"),
                                    "kernel_log_read": c.get("kernel_log_read")} for c in crashed]}
    cwhy, collapses = collapse_problems(records)
    why += cwhy
    return {"verdict": "fail" if why else "pass", "reasons": why, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "counts": counts, "collapses": collapses, "floor": floor, "further_prompts": long_}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: p_control.py --require PILOT_DIR --commit SHA")
            return 2
        pilot, sha = Path(argv[1]), argv[3]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/p_control.py on it")
        elif saved != json.loads(json.dumps(now)):
            why.append(f"{VERDICT} is not what the records give now")
        if now["verdict"] != "pass":
            why.append("the control fails: " + "; ".join(now["reasons"]))
        why += G.pilot_commit_problems(now["commit"], sha)
        if now["modified"] != 0:
            why.append(f"the pilot ran with {now['modified']} modified tracked files")
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass {pilot} pilot commit {now['commit']} run commit {sha}")
        return 0
    if len(argv) != 1:
        print("usage: p_control.py PILOT_DIR | --require PILOT_DIR --commit SHA")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase P load pilot, {pilot.name}: {v['verdict']}")
    for arm, c in v["counts"].items():
        mem = "; ".join(f"resident {m['rss_mib']} MiB, host available {m['host_available_mib']} MiB, ready after "
                        f"{m['ready_s']} s" for m in c["memory"])
        print(f"- {arm}: {c['answered']} requests answered at {c['level']} in flight, at most {c['max_in_flight']} "
              f"sent at once; accepted {c['accepted']} of {c['drafted']} drafted tokens over the first two prompts; "
              f"peak {c['peak_mib']} MiB; {mem or 'no memory record'}; crashes {c['crashes'] or 'none'}")
    for x in v["collapses"]:
        print(f"- collapse: {x['arm']} {x['tag']} {x['rule']} {'counts' if x['counts'] else 'exempt'}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
