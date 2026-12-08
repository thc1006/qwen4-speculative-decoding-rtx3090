"""Phase G's load pilot and positive control, read from the pilot's records.

    python3 bench/g_control.py results/pilot/gload_<stamp>
        reads the pilot, writes g_control.json and pp.json beside it, exits 0
        when it passes; pp.json, {arm: {level: [prompt seconds, ...]}}, is what
        analysis/g_predictions.py --pp reads
    python3 bench/g_control.py --require results/pilot/gload_<stamp> --commit <sha> --ctx N
        what bench/run_d.sh runs before D_RUN=g1: the control read again from the
        records, the same as g_control.json, passing, from a pilot at -c N that
        ran with no tracked file modified on <sha> (HEAD), or on an ancestor of
        it whose tree differs in PREREGISTRATION.md alone (the pilot's addendum)

PREREGISTRATION.md, Phase G, "Load pilot and positive control". The pilot
(bench/run_d.sh D_PILOT=load-g1) starts each of the three arms once with the
run's argv, with both clock offsets at 0, and sends b1 at the four levels, c1
and b2 at the top level and b1 at 16,384 again; a crash is resumed with up to
four attempts a request. The checks:

- every request is answered within four attempts and 900 s, except one whose
  four attempts all ended in P or O crashes without stopping the pilot; a
  pilot that stopped (four crashed attempts with a load failure among them,
  LOAD_STOPPED.json; a hang, HANG.json) fails, and --require refuses it;
- every arm is answered at least once at each level;
- prompt_n and usage.prompt_tokens equal the manifest in every request, the
  second 16,384-token request included;
- both contexts show n_ubatch as the manifest's server model gives it (512) and
  n_ctx_seq equal to -c, and the target K (f16), on every server that answered;
- no `Drafts may degrade` line in any server's log;
- each request's batch starts are 0, 24, every 2,048 after 24 below n - 516,
  n - 516 and n - 4, computed from the manifest's server model with
  bench/g_prompts.py's `server_batches`;
- every arm's peak is at least 512 MiB under the total CUDA reports in the
  server's log, and no server's log shows an allocation failure (`out of
  memory`, `failed to allocate`): either is a failed margin;
- the pilot ran at stock clocks: offsets.txt shows the offsets read as booted,
  set to 0 and read back as 0 and 0, the zeroed check passing, and the offsets
  restored and checked at the end, no line with a clock time; env.txt, the
  manifest and every record name the zeroed check as the crash gate; there is
  no OFFSETS_NOT_RESTORED;
- the pilot keeps nothing from which a decode rate could be derived: no row
  holds predicted_ms, the wall time or the response's timings, and no server
  log a timing line.

Before that, every arm-run must be the registered one: the pilot's manifest,
and on every server that answered the checks analysis/g_report.py makes of a
counted request's server (argv, identity, libraries, speculation and its
parameters). Described, not checked: each crash's class and error, the
responses that reach 512 tokens, the requests answered within the registered
limit, and the prompt times.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"g_control_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GP = _bench("g_prompts")             # server_batches: the batches the prompts were built for

ARMS = G.ARMS
ATTEMPTS = 4                         # a pilot request's attempts
TIMEOUT_S = 900                      # a pilot request's limit
MARGIN_MIB = 512                     # the memory margin under CUDA's total
VERDICT = "g_control.json"
PP = "pp.json"
SUB = "g1"
# CUDA's total, as llama's common_param prints the device (`CUDA0   : NVIDIA ... (24123 MiB, ...)`)
CUDA_TOTAL = re.compile(r"CUDA0\s*: [^(\n]*\((\d+) MiB")
ALLOC_FAIL = re.compile(r"out of memory|failed to allocate", re.I)
DEGRADE = "Drafts may degrade"
# what the runner's scrub leaves in no pilot log (bench/retest_runner.py,
# `g_scrub_pilot_log`): the prompt's progress lines, the `n_gen = ..., tg = ...`
# line and the statistics line's draft timer anywhere; after the first request,
# every line that times a request (TIMING_LINE) but the one with `graphs reused`,
# and every line's elapsed-time stamp
TIMING_ANY = re.compile(r"prompt processing|n_gen\s*=|\btg\s*=|t/s\b|dur\(b,g,a\) =")
TIMING_LATER = re.compile(r"print_timing|eval time|tokens per second|draft acceptance|acc per pos"
                          r"|\"timings\"|_ms\"\s*:|per_second")
GRAPHS_REUSED = re.compile(r"graphs reused =")
FIRST_REQUEST = re.compile(r"launch_slot_|init_sampler")
LINE_STAMP = re.compile(r"^\d+(?:\.\d+)+ ")
SCRUBBED = "[scrubbed by the load pilot"
# what a pilot row may keep, and nothing else (bench/retest_runner.py's G_PILOT_ROW
# and `drafted_any`): counts, how the request ended, its place and its prompt
# time; a key not listed (a time from which a decode rate could be derived, as
# since_ready_s or predicted_ms) fails the control
PILOT_ROW_KEYS = frozenset((
    "tag", "finish_reason", "predicted_n", "thinking_suppressed", "n_reasoning_chars", "n_content_chars",
    "draft_n", "draft_n_accepted", "log_draft_calls", "log_gen_drafts", "log_drafted", "log_accept_calls",
    "log_accepted", "log_graphs_reused", "log_graphs_reused_delta", "log_warmup_complete", "log_warmup_reset",
    "log_update_failed", "log_disabling", "log_graph_id_reused", "log_trace_lines",
    "doc", "level", "prompt_n", "usage_prompt_tokens", "expected_tokens", "prompt_ms", "batch_starts",
    "expected_batch_starts", "batch_starts_ok", "prompt_n_ok", "checkpoints", "degrade_lines", "limit_s",
    "within_limit", "attempt", "server_instance", "server_pid", "offsets_zeroed", "drafted_any"))
# the total CUDA reports for the card, as the registration gives it (Phase G, "Load pilot and
# positive control": "at least 512 MiB under the 24,123 MiB CUDA reports")
CUDA_TOTAL_MIB = 24123
# a date or a clock time in a line of offsets.txt
CLOCK = re.compile(r"^\d{4}-\d\d-\d\d|\d\d:\d\d:\d\d")


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def boot_offsets() -> tuple[str, str]:
    """The offsets as booted, as bench/run_d.sh restores them (BOOT_CORE, BOOT_MEM)."""
    text = D.read_text(ROOT / "bench" / "run_d.sh") or ""
    core = re.search(r"^BOOT_CORE=(\d+)$", text, re.M)
    mem = re.search(r"^BOOT_MEM=(\d+)$", text, re.M)
    return (core.group(1) if core else "?", mem.group(1) if mem else "?")


def pilot_tags(top: int) -> list[str]:
    """The pilot's list in its order (BENCH_PILOT_SET=g1)."""
    return ["g_b1_1024", "g_b1_16384", "g_b1_65536", f"g_b1_{top}", f"g_c1_{top}", f"g_b2_{top}", "g_b1_16384_r2"]


def base_tag(tag: str) -> str:
    return tag[:-3] if tag.endswith("_r2") else tag


def expected_starts(n: int, user_start: int, sm: dict) -> list[int]:
    """Batch starts of a fresh prompt of n tokens: bench/g_prompts.py's batches,
    at the manifest's n_batch and n_ubatch."""
    sizes = GP.server_batches(n, user_start, n_batch=int(sm["n_batch"]), n_ubatch=int(sm["n_ubatch"]))
    out, pos = [], 0
    for s in sizes:
        out.append(pos)
        pos += s
    return out


def manifest_problem(man, ctx: str | None):
    """Why the pilot's manifest is not the registered pilot, or None."""
    if not isinstance(man, dict):
        return f"{SUB}/manifest.json is missing or not JSON"
    want = {"load_pilot": True, "pilot_set": "g1", "prompt_set": "longctx", "kv": "f16", "resume": True,
            "think": "on", "log_args": ["-lv", "4"], "arms": {a: D.flags_of(a) for a in ARMS}, "arm_env": {},
            "prompt_manifest_sha256": G.registered_manifest_sha(str(man.get("ctx"))), "repeats": 1,
            "order_mode": "cyclic", "max_tokens": 512, "cache_prompt": "off", "concurrency": 1}
    if ctx is not None:
        want["ctx"] = ctx
    bad = {k: man.get(k) for k, v in want.items() if man.get(k) != v}
    if bad or str(man.get("ctx")) not in G.TOPS:
        return f"{SUB}/manifest.json is not the registered pilot: {bad or {'ctx': man.get('ctx')}}"
    return None


def zeroed_problems(pilot: Path, man: dict, records: list[dict]) -> list[str]:
    """Whether the pilot ran at stock clocks, from offsets.txt, env.txt, the
    manifest and the records, and its record of that carries no clock time."""
    why = []
    rec = D.read_text(pilot / "offsets.txt")
    if rec is None:
        return ["the pilot has no offsets.txt"]
    core, mem = boot_offsets()
    lines = rec.splitlines()
    timed = [x for x in lines if CLOCK.search(x)]
    if timed:
        why.append(f"offsets.txt carries a clock time ({timed[0]!r})")
    m = re.search(r"maximum clocks nvidia-smi reports with the offsets at 0: graphics (\d+) MHz, memory (\d+) MHz",
                  rec)
    zg = f"{m.group(1)},{m.group(2)}" if m else None
    need = [f"checked before the change: sudo -n env DISPLAY=:0 nvidia-settings -t -q read '{core} {mem}'",
            "read back '0 0'",
            f"bench/gpu_state.sh --expect-zeroed {zg} passed",
            f"restored: nvidia-settings -a {core}, {mem} exited 0 and read back '{core} {mem}'",
            "bench/gpu_state.sh --expect passed after the restore"]
    if zg is None:
        why.append("offsets.txt records no maximum clocks with the offsets at 0")
    for n in need:
        if n not in rec:
            why.append(f"offsets.txt does not show `{n}`")
    if "RESTORE FAILED" in rec or (pilot / "OFFSETS_NOT_RESTORED").exists():
        why.append("the offsets were not restored (OFFSETS_NOT_RESTORED)")
    env = D.read_text(pilot / "env.txt") or ""
    gate = ["bash", "bench/gpu_state.sh", "--expect-zeroed", zg]
    if not re.search(r"^offsets_zeroed: yes ", env, re.M) or \
            f"crash gate and every check of the card in the run: {' '.join(gate)}" not in env:
        why.append("env.txt does not record the offsets zeroed and every check of the card as the zeroed one")
    for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt"):
        st = D.read_text(pilot / f) or ""
        if not ("graphics_clock_offset=0\n" in st and "memory_transfer_rate_offset=0\n" in st):
            why.append(f"{f} does not show both offsets at 0")
    if man.get("crash_gate") != gate or man.get("offsets_zeroed") != zg:
        why.append(f"{SUB}/manifest.json's crash gate is {man.get('crash_gate')!r}, not {gate!r}")
    for r in records:
        if r.get("crash_gate") != gate or r.get("offsets_zeroed") != zg:
            why.append(f"{r.get('arm')}: its record's crash gate is {r.get('crash_gate')!r}, not {gate!r}")
        if any(x.get("offsets_zeroed") != zg for x in r.get("rows") or []):
            why.append(f"{r.get('arm')}: a request recorded other zeroed clocks than {zg}")
        if any((c.get("crash_gate") or {}).get("argv") != gate for c in r.get("crashed") or []):
            why.append(f"{r.get('arm')}: a crash ran another gate than {' '.join(gate)}")
    return why


def control(pilot: Path, ctx: str | None = None) -> dict:
    """The control's verdict and what it read, as g_control.json holds it."""
    why: list[str] = []
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-g1 ", env, re.M):
        why.append("env.txt does not record a Phase G load pilot (pilot: load-g1)")
    if not git:
        why.append("env.txt records no commit")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    if (pilot / "STOPPED.txt").exists():
        why.append(f"the pilot was stopped: {(D.read_text(pilot / 'STOPPED.txt') or '').strip()}")
    sub = pilot / SUB
    for f, what in (("LOAD_STOPPED.json", "four attempts of a request crashed, a load failure among them"),
                    ("HANG.json", "a request went unanswered within 900 s while its server was alive"),
                    ("DRIVER_GONE.json", "the runner found its driver gone"),
                    ("CRASH_GATE_FAILED", "the zeroed check failed after a crash")):
        if (sub / f).exists():
            why.append(f"the pilot stopped: {what} ({f})")
    if not ((sub / "RUN_COMPLETE.json").exists() or (sub / "RUN_FAILED.json").exists()):
        why.append(f"the runner wrote neither {SUB}/RUN_COMPLETE.json nor {SUB}/RUN_FAILED.json")
    man = read_json(sub / "manifest.json")
    p = manifest_problem(man, ctx)
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    mctx = str(man.get("ctx"))
    # the pilot's -c, whose manifest gives the top level (an unknown one is refused above)
    gctx = mctx if mctx in G.TOPS else "131072"
    top = G.TOPS[gctx]
    tags = pilot_tags(top)
    _, meta = G.prompt_meta(top, gctx)
    gman = G.read_manifest(gctx)
    sm = gman["server_model"]
    n_ubatch = int(sm["n_ubatch"])
    starts_of = {(p_["doc"], p_["length"]): (int(p_["n_tokens"]["on"]), int(p_["user_start"]["on"]))
                 for p_ in gman["prompts"]}
    lib0 = man.get("server_lib_sha256")
    records = []
    for arm in ARMS:
        r = read_json(sub / f"{arm}__rep0.json")
        if isinstance(r, dict):
            records.append(r)
    mapped0 = next((D.mapped_sig(s) for r in records for s in r.get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if records:
        why += zeroed_problems(pilot, man, records)
    counts, pp, excepted = {}, {}, []
    for arm in ARMS:
        r = read_json(sub / f"{arm}__rep0.json")
        if not isinstance(r, dict):
            why.append(f"{arm}: no record")
            continue
        rows = r.get("rows") or []
        crashed = r.get("crashed") if isinstance(r.get("crashed"), list) else []
        servers = {s.get("instance"): s for s in r.get("servers") or []}
        # each server that answered: the run's checks of a counted request's server
        for k, s in servers.items():
            if any(x.get("server_instance") == k for x in rows):
                p = G.server_problem(s, arm, man, mctx, lib0, mapped0, n_ubatch)
                if p:
                    why.append(f"{arm} instance {k}: {p}")
        # every server's log, whether or not it answered
        totals = []
        for k, s in servers.items():
            text = D.read_text(sub / str(s.get("server_log") or "")) if s.get("server_log") else None
            if text is None:
                why.append(f"{arm} instance {k}: its server log cannot be read")
                continue
            if ALLOC_FAIL.search(text):
                why.append(f"{arm} instance {k}: its log shows an allocation failure, a failed memory margin")
            if DEGRADE in text:
                why.append(f"{arm} instance {k}: its log shows `{DEGRADE}`")
            lines = text.splitlines()
            first = next((i for i, x in enumerate(lines) if FIRST_REQUEST.search(x)), len(lines))
            timing = [x for i, x in enumerate(lines) if TIMING_ANY.search(x)
                      or (i >= first and TIMING_LATER.search(x) and not GRAPHS_REUSED.search(x))]
            if SCRUBBED not in text:
                why.append(f"{arm} instance {k}: its log was not scrubbed")
            if timing:
                why.append(f"{arm} instance {k}: its log keeps a timing line ({timing[0].strip()[:80]!r})")
            if any(LINE_STAMP.match(x) for x in lines[first:]):
                why.append(f"{arm} instance {k}: its log keeps the time stamps of lines after the first request")
            totals += [int(x) for x in CUDA_TOTAL.findall(text)]
        if any(c.get("alloc_failure") for c in crashed):
            why.append(f"{arm}: a crash with an allocation failure, a failed memory margin")
        # the memory margin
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
        # every request answered, or four P or O crashes
        by_tag = {x.get("tag"): x for x in rows}
        for t in tags:
            mine = [c for c in crashed if c.get("tag") == t]
            if t in by_tag:
                if len(mine) >= ATTEMPTS:
                    why.append(f"{arm} {t}: answered after {len(mine)} crashes, more than {ATTEMPTS} attempts")
                continue
            cls = [G.crash_class(c.get("xid_codes"), bool(c.get("n4_checkpoint"))) if c.get("kernel_log_read")
                   else "O" for c in mine]
            if len(mine) == ATTEMPTS and all(x in ("P", "O") for x in cls) and t in (r.get("unanswered") or []):
                excepted.append({"arm": arm, "tag": t, "attempts": [
                    {"attempt": c.get("attempt"), "class": x, "phase": c.get("phase"), "error": c.get("error")}
                    for c, x in zip(mine, cls)]})
                continue
            why.append(f"{arm} {t}: not answered within {ATTEMPTS} attempts and {TIMEOUT_S} s "
                       f"(crashes {cls or 'none'})")
        for x in rows:
            t = x.get("tag")
            m = meta.get(base_tag(str(t)))
            if t not in tags or m is None:
                why.append(f"{arm}: {t} is not a request of the pilot's list")
                continue
            n, us = starts_of[(m["doc_id"], m["level"])]
            if x.get("prompt_n") != n or x.get("usage_prompt_tokens") != n:
                why.append(f"{arm} {t}: prompt_n {x.get('prompt_n')} and usage.prompt_tokens "
                           f"{x.get('usage_prompt_tokens')}, not the manifest's {n}")
            want = expected_starts(n, us, sm)
            if x.get("batch_starts") != want:
                why.append(f"{arm} {t}: batch starts {x.get('batch_starts')}, not {want}")
            if x.get("degrade_lines") != 0:
                why.append(f"{arm} {t}: `{DEGRADE}` lines inside it: {x.get('degrade_lines')}")
            kept = sorted(k for k in x if k not in PILOT_ROW_KEYS)
            if kept:
                why.append(f"{arm} {t}: the row keeps {kept}")
        levels = {meta[base_tag(str(x.get('tag')))]["level"] for x in rows if base_tag(str(x.get("tag"))) in meta}
        for lv in [*G.LOW, top]:
            if lv not in levels:
                why.append(f"{arm}: no request answered at {lv:,}")
        pp[arm] = {str(lv): [x["prompt_ms"] / 1000 for x in rows
                             if base_tag(str(x.get("tag"))) in meta and meta[base_tag(str(x["tag"]))]["level"] == lv
                             and isinstance(x.get("prompt_ms"), (int, float))]
                   for lv in [*G.LOW, top]}
        counts[arm] = {"answered": len(rows), "crashes": [{"tag": c.get("tag"), "attempt": c.get("attempt"),
                                                            "class": c.get("class"), "error": c.get("error")}
                                                           for c in crashed],
                       "reached_512": sum(1 for x in rows if x.get("predicted_n") == 512),
                       "within_limit": sum(1 for x in rows if x.get("within_limit") is True),
                       "peak_mib": peak, "instances": len(servers)}
    return {"verdict": "fail" if why else "pass", "reasons": why, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "ctx": mctx, "counts": counts, "excepted": excepted, "pp": pp}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 6 or argv[2] != "--commit" or argv[4] != "--ctx":
            print("usage: g_control.py --require PILOT_DIR --commit SHA --ctx N")
            return 2
        pilot, sha, ctx = Path(argv[1]), argv[3], argv[5]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/g_control.py on it")
        elif saved != now:
            why.append(f"{VERDICT} is not what the records give now")
        if now["verdict"] != "pass":
            why.append("the control fails: " + "; ".join(now["reasons"]))
        # the pilot's addendum is committed after it: its commit may be an
        # ancestor whose tree differs in PREREGISTRATION.md alone
        why += G.pilot_commit_problems(now["commit"], sha)
        if now["modified"] != 0:
            why.append(f"the pilot ran with {now['modified']} modified tracked files")
        if now["ctx"] != ctx:
            why.append(f"the pilot ran at -c {now['ctx']}, this run at -c {ctx}")
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass {pilot} pilot commit {now['commit']} run commit {sha}")
        return 0
    if len(argv) != 1:
        print("usage: g_control.py PILOT_DIR | --require PILOT_DIR --commit SHA --ctx N")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (pilot / PP).write_text(json.dumps(v["pp"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase G load pilot and positive control, {pilot.name}: {v['verdict']}")
    for arm, c in v["counts"].items():
        print(f"- {arm}: {c['answered']} requests answered on {c['instances']} servers, {c['reached_512']} reaching "
              f"512 tokens, {c['within_limit']} within the registered limit; peak {c['peak_mib']} MiB; crashes "
              f"{[(x['tag'], x['attempt'], x['class'], x['error']) for x in c['crashes']] or 'none'}")
    for x in v["excepted"]:
        print(f"- {x['arm']} {x['tag']}: four attempts, all P or O crashes: {x['attempts']}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    print(f"prompt seconds by arm and level: {PP}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
