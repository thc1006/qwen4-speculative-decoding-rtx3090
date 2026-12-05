"""Phase D's reading, as PREREGISTRATION.md fixes it.

    python3 analysis/d_report.py results/d1_<stamp>        (d1, d2 or d3, read from the manifest)
    python3 analysis/d_report.py --retries N results/d<k>_<stamp>
        the arm-runs bench/run_d.sh runs again: N = 1 after the square, every
        cell with no counted attempt; N = 2 after that, baselines only

Each run is one Williams square of eight arms over eight blocks, each arm-run a
fresh server answering MT-Bench's 40 first turns, then retries. D1 and D2 are
read as Phase A was: for an arm against no speculation in the same blocks, the
mean over prompts of the per-prompt log ratio, with a prompt term and a block
term and Welch-Satterthwaite degrees of freedom. D3 is read per block from each
arm-run's rate while the server is full.

Speculation started, the line this reads (PREREGISTRATION.md, Phase D, "Common
to the three runs"): `statistics <type>: #calls(b,g,a) = ...`, printed at
`-lv 4` by `common_speculative_print_stats` (common/speculative.cpp:3715, the
line at :3749) after every request, the warm-up included, once for each
implementation of the server's initialised speculative context and not at all
when there is none. It is the one line that both names the type and exists only
when that type started. The runner records it per arm-run under
`server_log_facts` (`spec_stats_types`), with the other lines it needs: the
type's `adding speculative implementation '<type>'` line (printed before
draft-simple's vocabulary check, so not enough alone), `speculative decoding
context initialized` (which names no type), and the absence of `failed to
initialize speculative decoding context`.

The report never stops on a run it cannot judge: it prints "No verdicts: ..."
with the reasons, and exits 1.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_report as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPEC_START_LINE = "statistics <type>: #calls(b,g,a) = ... (common/speculative.cpp:3749)"
COMMIT = A.COMMIT
REPEATS = 8
MIN_BLOCKS = 4
MAX_PROMPTS_OUT = 4
MIN_TOKENS = A.MIN_TOKENS
MAX_TOKENS = 512
CTX = 16384
ALPHA = 0.05
COLLAPSE = 0.01
TOST_BOUND = 0.02
P1_RANGE = (0.82, 0.91)      # analysis/d_predictions.py
P4_RANGE = (0.25, 0.60)
DRAFT_NAME = "Qwen3.5-0.8B-Q8_0.gguf"
DRAFT_SHA256 = "49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30"
DRAFT_BYTES = 833590240
CRASH_GATE = ["bash", "bench/gpu_state.sh", "--expect"]
BASELINES = ("baseline", "baseline-b")
EXTRA = A.EXTRA
COMMON = A.COMMON


def _mtpe(n):
    return ["--spec-draft-n-max", str(n), "--spec-draft-n-min", "1", "--spec-type", "draft-mtp"]


# The registered flags of each server, by base arm, as the runner writes them.
FLAGS = {
    "baseline": [], "baseline-b": [],
    **{f"spec-mtpe-n{n}": _mtpe(n) for n in (1, 2, 4, 7, 8)},
    "ngram-cache": ["--spec-type", "ngram-cache"],
    "ngram-mod-n24": ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", "64",
                      "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-match", "24"],
    "ngram-map-k4v-m8": ["--spec-type", "ngram-map-k4v", "--spec-ngram-map-k4v-size-n", "12",
                         "--spec-ngram-map-k4v-size-m", "8"],
    "spec-ext-n4": ["-md", "{DRAFT}", "-ngld", "99", "--spec-draft-n-max", "4",
                    "--spec-draft-n-min", "1", "--spec-type", "draft-simple"],
}
# What the server's log must show in effect, by base arm: the registered values.
# Other logged parameters (ngram-cache's draft length, min_hits) are described.
PARAMS = {
    **{f"spec-mtpe-n{n}": {"n_max": n, "n_min": 1, "p_min": 0} for n in (1, 2, 4, 7, 8)},
    "ngram-mod-n24": {"n_match": 24, "n_min": 48, "n_max": 64},
    "ngram-map-k4v-m8": {"size_key": 12, "size_value": 8},
    "spec-ext-n4": {"n_max": 4, "n_min": 1, "p_min": 0, "gpu_layers": 99},
    "ngram-cache": {},
}

RUNS = {
    "d1": {"seed": 20261209, "think": "on", "hardcap": None, "level": 0.9917,
           "arms": ["baseline", "baseline-b", "spec-mtpe-n7", "spec-mtpe-n8", "ngram-cache",
                    "ngram-mod-n24", "ngram-map-k4v-m8", "spec-ext-n4"]},
    "d2": {"seed": 20261210, "think": "off", "hardcap": "-cap", "level": 0.9917,
           "arms": ["baseline", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n4", "baseline-cap",
                    "spec-mtpe-n1-cap", "spec-mtpe-n2-cap", "spec-mtpe-n4-cap"]},
    "d3": {"seed": 20261211, "think": "on", "hardcap": None, "level": 0.99375,
           "arms": ["baseline", "baseline-c4", "baseline-c8", "spec-mtpe-n2", "spec-mtpe-n2-c4",
                    "spec-mtpe-n2-c8", "spec-mtpe-n1", "spec-mtpe-n1-c8"]},
}
# the registered levels are rounded in the text; the exact ones are Bonferroni
# over the run's comparisons: seven in D1, six in D2, eight in D3
N_COMPARISONS = {"d1": 6, "d2": 6, "d3": 8}
SEED_RUN = {v["seed"]: k for k, v in RUNS.items()}

# qwen3.6's column "shown slower there?", verbatim from the registration's table
CONDITIONS = [
    ("`ngram-cache`", "yes", "d1", ["ngram-cache"]),
    ("`ngram-mod`, lookup 24, drafts 48 to 64", "yes", "d1", ["ngram-mod-n24"]),
    ("`ngram-map-k4v`, drafts of 8", "no", "d1", ["ngram-map-k4v-m8"]),
    ("external draft model", "yes", "d1", ["spec-ext-n4"]),
    ("MTP depth 8, thinking on", "yes, once", "d1", ["spec-mtpe-n8"]),
    ("MTP depth 4, thinking off", "not after matching length", "d2", ["spec-mtpe-n4", "spec-mtpe-n4-cap"]),
    ("MTP depth 2 with requests in flight", "at 8 only, weakly", "d3",
     ["spec-mtpe-n2", "spec-mtpe-n2-c4", "spec-mtpe-n2-c8"]),
]


# ---- names -----------------------------------------------------------------------
def parse(arm: str):
    """(base, hard-capped, requests in flight) for a registered arm name."""
    m = re.fullmatch(r"(.+?)(-cap)?(?:-c([48]))?", arm)
    base, cap, n = m.group(1), bool(m.group(2)), int(m.group(3) or 1)
    return base, cap, n


def is_baseline(arm: str) -> bool:
    return parse(arm)[0] in BASELINES


def is_mtp(arm: str) -> bool:
    return parse(arm)[0].startswith("spec-mtpe-")


def depth(arm: str) -> int:
    return int(parse(arm)[0].rsplit("n", 1)[1])


def reference(run: str, arm: str) -> list[str]:
    """The no-speculation arms an arm is compared with in its block."""
    if run == "d1":
        return list(BASELINES)
    _, cap, n = parse(arm)
    if run == "d2":
        return ["baseline-cap" if cap else "baseline"]
    return ["baseline" if n == 1 else f"baseline-c{n}"]


def flags_of(arm: str) -> list[str]:
    return FLAGS[parse(arm)[0]]


def argv_of(man: dict, arm: str) -> list[str]:
    """The server's whole argv as the runner builds it for the registered run."""
    _, _, n = parse(arm)
    slots = ["--parallel", str(n), "-cb"] if n > 1 else ["--parallel", "1"]
    common = list(COMMON)
    common[common.index("-c") + 1] = str(CTX * n)
    flags = [x.replace("{DRAFT}", str(man.get("draft"))) for x in flags_of(arm)]
    return (["taskset", "-c", "0-7", man.get("server_bin"), "-m", man.get("target"),
             "--host", "127.0.0.1", "--port", "18131", "-t", "8", "-tb", "8"]
            + slots + common + flags)


def manifest_problems(man: dict, where: str, run: str, arms: list[str]) -> list[str]:
    """Every field of a manifest that differs from the registered run."""
    R = RUNS[run]
    want = dict(A.MANIFEST)
    want.update({
        "think": R["think"], "hardcap_suffix": R["hardcap"],
        "hardcap_arms": sorted(a for a in arms if parse(a)[1]),
        "arms": {a: flags_of(a) for a in arms},
        "arm_concurrency": {a: parse(a)[2] for a in arms},
        "arm_ctx": {a: str(CTX * parse(a)[2]) for a in arms},
        "load_pilot": False, "crash_gate": CRASH_GATE,
    })
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}"
           for k, v in want.items() if man.get(k) != v]
    if Path(man.get("target") or "").name != A.TARGET_NAME:
        out.append(f"{where} target is {man.get('target')!r}")
    if any(parse(a)[0] == "spec-ext-n4" for a in arms):
        if Path(man.get("draft") or "").name != DRAFT_NAME:
            out.append(f"{where} drafter is {man.get('draft')!r}, not {DRAFT_NAME}")
        if man.get("draft_sha256") != DRAFT_SHA256:
            out.append(f"{where} drafter sha256 is {man.get('draft_sha256')!r}, the registration {DRAFT_SHA256}")
        if man.get("draft_bytes") != DRAFT_BYTES:
            out.append(f"{where} drafter is {man.get('draft_bytes')!r} bytes, the registration {DRAFT_BYTES}")
    return out


# ---- one arm-run -------------------------------------------------------------------
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def armrun(res, man, run: str, lib0):
    """(counted, why not, failure kind) for one arm-run record.

    The failure kind is 'crash' or 'collapse', the two that count against an
    arm, or None. In D3 a collapse counts and is reported instead.
    """
    if res is None:
        return False, "no file", None
    arm = str(res.get("arm"))
    rows = res.get("rows") or []
    if res.get("crashed"):
        c = res["crashed"]
        return False, f"crashed at {c.get('tag')}: {c.get('error')}", "crash"
    ident = res.get("server_identity") or {}
    if (ident.get("commit") or "")[:9] != COMMIT:
        return False, f"server log names commit {ident.get('commit')!r}", None
    if Path(ident.get("model_path") or "").name != Path(man.get("target") or "?").name:
        return False, f"server loaded {ident.get('model_path')!r}", None
    if lib0 is not None and res.get("server_lib_sha256") != lib0:
        return False, "its shared libraries differ from those hashed when the run started", None
    if (res.get("argv") or []) != argv_of(man, arm):
        return False, "its argv differs from the registration", None
    if res.get("cpus_allowed") not in ("0-7", "0,1,2,3,4,5,6,7"):
        return False, f"server ran on vCPUs {res.get('cpus_allowed')}", None
    if len(rows) != man.get("n_prompts", 40):
        return False, f"{len(rows)} of {man.get('n_prompts')} prompts answered", None
    if any(not (r.get("predicted_n", 0) > 0 and r.get("predicted_ms", 0) > 0) for r in rows):
        return False, "a request with no tokens or no decode time", None
    if any(not isinstance(r.get("t_start"), (int, float)) or not isinstance(r.get("t_end"), (int, float))
           for r in rows):
        return False, "a request without its start and end times", None
    facts = res.get("server_log_facts")
    if not isinstance(facts, dict):
        return False, "no facts read from its server log", None
    base, cap, n = parse(arm)
    if (facts.get("n_slots"), facts.get("n_ctx_slot")) != (n, CTX):
        return False, (f"its log shows n_slots {facts.get('n_slots')} and n_ctx_slot "
                       f"{facts.get('n_ctx_slot')}, not {n} and {CTX}"), None
    if n > 1 and (res.get("max_client_requests_in_flight") or 0) < n:
        return False, f"at most {res.get('max_client_requests_in_flight')} requests in flight, not {n}", None
    drafted = sum(r.get("draft_n", 0) for r in rows)
    accepted = sum(r.get("draft_n_accepted", 0) for r in rows)
    if base in BASELINES:
        if drafted or facts.get("spec_lines"):
            return False, f"a baseline that drafted {drafted} tokens or logged speculation", None
    else:
        spec_type = flags_of(arm)[flags_of(arm).index("--spec-type") + 1]
        if not (facts.get("spec_started") and facts.get("spec_stats_types") == [spec_type]):
            return False, (f"its log does not show {spec_type!r} starting (statistics lines for "
                           f"{facts.get('spec_stats_types')}, error {facts.get('spec_init_error')!r})"), None
        got = facts.get("spec_params") or {}
        bad = {k: got.get(k) for k, v in PARAMS[base].items() if _num(got.get(k)) != v}
        if bad:
            return False, f"its log shows parameters {bad}, not the registered {PARAMS[base]}", None
    if cap and any(r.get("predicted_n") != MAX_TOKENS for r in rows):
        return False, f"an ignore_eos request that did not generate {MAX_TOKENS} tokens", None
    if run == "d2" and any(r.get("reasoning_content") for r in rows):
        k = sum(bool(r.get("reasoning_content")) for r in rows)
        return False, f"{k} requests returned reasoning text with thinking off", None
    if is_mtp(arm) and run != "d3" and (drafted == 0 or accepted / drafted < COLLAPSE):
        return False, f"acceptance collapsed, {accepted}/{drafted}", "collapse"
    return True, "", None


ATTEMPTS = (("first", "sq1"), ("retry", "retry"), ("retry2", "retry2"))


def attempt_dir(run_dir: Path, attempt: str, arm: str, rep: int) -> Path:
    return run_dir / "sq1" if attempt == "first" else run_dir / f"{dict(ATTEMPTS)[attempt]}_{arm}_rep{rep}"


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load(run_dir: Path):
    """Everything the reading needs, or (None, problems) when the run cannot be read."""
    problems, notes = [], []
    d = run_dir / "sq1"
    man = read_json(d / "manifest.json")
    if not isinstance(man, dict):
        return None, [f"{d}/manifest.json is missing or not JSON"]
    run = SEED_RUN.get(man.get("schedule_seed"))
    if run is None:
        return None, [f"the manifest's schedule seed {man.get('schedule_seed')!r} is not a "
                      f"registered Phase D run"]
    arms = RUNS[run]["arms"]
    if man.get("load_pilot"):
        problems.append("the manifest is a load pilot's")
    problems += manifest_problems(man, "sq1", run, arms)
    problems += [f"sq1 manifest {k} is {man.get(k)!r}, the registration {v!r}"
                 for k, v in (("order_mode", "williams"), ("repeats", REPEATS)) if man.get(k) != v]
    runner = ROOT / "bench" / "retest_runner.py"
    if man.get("runner_sha256") != hashlib.sha256(runner.read_bytes()).hexdigest():
        notes.append("the runner that ran is not byte-identical to bench/retest_runner.py in this tree")
    if (d / "RUN_FAILED.json").exists():
        for p in (read_json(d / "RUN_FAILED.json") or {}).get("problems", []):
            notes.append(f"sq1 RUN_FAILED: {p}")
            if "model file changed" in p:
                problems.append(p)
    elif not (d / "RUN_COMPLETE.json").exists():
        problems.append("sq1 has neither RUN_COMPLETE.json nor RUN_FAILED.json")
    lib0 = man.get("server_lib_sha256")
    if not lib0:
        problems.append("the manifest holds no library hashes to compare arm-runs with")
    raw = {}
    for rep in range(REPEATS):
        for arm in arms:
            for attempt, _ in ATTEMPTS:
                ad = attempt_dir(run_dir, attempt, arm, rep)
                f = ad / (f"{arm}__rep{rep}.json" if attempt == "first" else f"{arm}__rep0.json")
                if attempt != "first" and not ad.exists():
                    continue
                res = read_json(f) if f.exists() else None
                if res is not None:
                    res["_dir"] = str(ad)
                if attempt != "first":
                    rman = read_json(ad / "manifest.json") or {}
                    rp = manifest_problems(rman, ad.name, run, [arm])
                    rp += [f"{ad.name} manifest {k} is {rman.get(k)!r}, the registration {v!r}"
                           for k, v in (("order_mode", "cyclic"), ("repeats", 1)) if rman.get(k) != v]
                    if rman.get("server_lib_sha256") != lib0:
                        rp.append(f"{ad.name} hashed other libraries when it started")
                    problems += rp
                raw[(rep, arm, attempt)] = res
    xids = A.kernel_xids(run_dir)
    if xids is None:
        notes.append("kernel.log is missing or unreadable: Xid lines were not checked")
        if any(r and r.get("crashed") and not is_baseline(str(r.get("arm"))) for r in raw.values()):
            problems.append("a speculative arm-run crashed and the kernel log could not be read, so "
                            "a host fault cannot be told from a crash of the arm")
    cells, attempts_of, collapsed = {}, {}, []
    for rep in range(REPEATS):
        for arm in arms:
            for attempt, _ in ATTEMPTS:
                if (rep, arm, attempt) not in raw:
                    continue
                res = raw[(rep, arm, attempt)]
                ok, why, kind = armrun(res, man, run, lib0)
                host = bool(kind == "crash" and xids and res and res.get("server_pid")
                            and any(p == res["server_pid"] and c == 109 for _, p, c, _ in xids))
                attempts_of.setdefault((rep, arm), []).append(
                    {"attempt": attempt, "ok": ok, "why": why, "kind": kind, "host": host})
                if not ok:
                    notes.append(f"not counted: rep{rep} {arm} ({attempt}): {why}"
                                 + (" [Xid 109 against its server: a host fault]" if host else ""))
                elif (rep, arm) not in cells:
                    cells[(rep, arm)] = res
                    if run == "d3" and is_mtp(arm):
                        rows = res["rows"]
                        dn = sum(r.get("draft_n", 0) for r in rows)
                        da = sum(r.get("draft_n_accepted", 0) for r in rows)
                        if dn == 0 or da / dn < COLLAPSE:
                            collapsed.append(f"rep{rep} {arm}: acceptance {da}/{dn}, counted (D3)")
    return {"man": man, "run": run, "arms": arms, "cells": cells, "attempts": attempts_of,
            "notes": notes, "problems": problems, "xids": xids, "collapsed": collapsed}, problems


def retries(run_dir: Path, n: int) -> list[tuple[str, int]]:
    """The (arm, block) cells bench/run_d.sh runs as attempt n + 1."""
    data, _ = load(run_dir)
    if data is None:
        raise SystemExit(f"cannot read {run_dir}")
    out = []
    for rep in range(REPEATS):
        for arm in data["arms"]:
            if (rep, arm) in data["cells"]:
                continue
            made = [a["attempt"] for a in data["attempts"].get((rep, arm), [])]
            if n == 1 and made in ([], ["first"]):
                out.append((arm, rep))
            elif n == 2 and is_baseline(arm) and "retry" in made and "retry2" not in made:
                out.append((arm, rep))
    return out


def failing(data: dict, arm: str) -> list[int]:
    """Blocks in which an arm crashed, not as a host fault, on two attempts."""
    out = []
    for rep in range(REPEATS):
        att = data["attempts"].get((rep, arm), [])
        if sum(a["kind"] == "crash" and not a["host"] for a in att) >= 2:
            out.append(rep)
    return out


# ---- measures ---------------------------------------------------------------------
def rate(r) -> float:
    return math.log(r["predicted_n"] / r["predicted_ms"])


def full_load_rate(rows: list[dict]):
    """Tokens generated from the first request sent until the queue is empty and
    the first client worker goes idle, over that time (tokens per second).

    The queue is empty once the last request has been sent, at the latest
    `t_start`; the first worker goes idle at the first response after that, the
    earliest `t_end` later than it. Requests finished by then count whole. A
    request still running then counts the tokens it had generated, taken as
    accruing evenly over its decode window, `[t_end - predicted_ms / 1000,
    t_end]`: the server reports only a request's totals. With one request in
    flight the window is the whole arm-run and nothing is interpolated.
    """
    timed = [r for r in rows if isinstance(r.get("t_start"), (int, float))
             and isinstance(r.get("t_end"), (int, float))]
    if not timed:
        return None
    t0 = min(r["t_start"] for r in timed)
    last_sent = max(r["t_start"] for r in timed)
    later = [r["t_end"] for r in timed if r["t_end"] > last_sent]
    if not later:
        return None
    t_idle = min(later)
    tokens = 0.0
    for r in timed:
        n = r.get("predicted_n") or 0
        if r["t_end"] <= t_idle:
            tokens += n
            continue
        dec = (r.get("predicted_ms") or 0) / 1000.0
        if dec <= 0:
            continue
        tokens += n * min(max((t_idle - (r["t_end"] - dec)) / dec, 0.0), 1.0)
    return tokens / (t_idle - t0) if t_idle > t0 else None


def whole_rate(rows: list[dict]):
    """The arm-run's whole aggregate: tokens over first request sent to last response."""
    timed = [r for r in rows if isinstance(r.get("t_start"), (int, float))
             and isinstance(r.get("t_end"), (int, float))]
    if not timed:
        return None
    t0, t1 = min(r["t_start"] for r in timed), max(r["t_end"] for r in timed)
    return sum(r.get("predicted_n") or 0 for r in timed) / (t1 - t0) if t1 > t0 else None


def t_interval(xs: list[float], level: float):
    m = st.mean(xs)
    se = st.stdev(xs) / math.sqrt(len(xs))
    lo, hi = A.interval(m, se, len(xs) - 1, level)
    return m, lo, hi


STATS = re.compile(r"statistics\s+([A-Za-z0-9_-]+): #calls\(b,g,a\) =\s*(\d+)\s+(\d+)\s+(\d+), "
                   r"#gen drafts =\s*(\d+), #acc drafts =\s*(\d+), #gen tokens =\s*(\d+), "
                   r"#acc tokens =\s*(\d+)(?:, #mean acc len = [\d.]+, #acc rate/pos = \(([^)]*)\))?")


def log_drafting(res: dict, n_warm: int):
    """Measured requests' drafting from the server log's cumulative statistics:
    the last line minus the one after the warm-up's `n_warm` requests."""
    path = Path(res.get("_dir", ".")) / str(res.get("server_log") or "")
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    lines = []
    for m in STATS.finditer(text):
        calls = int(m.group(4))
        pos = [float(x) for x in m.group(9).split(",")] if m.group(9) else []
        lines.append({"accept_calls": calls, "gen_tokens": int(m.group(7)), "acc_tokens": int(m.group(8)),
                      "pos": [round(p * calls) for p in pos]})
    if len(lines) <= n_warm:
        return None
    a, b = lines[n_warm - 1], lines[-1]
    pos = [y - x for x, y in zip(a["pos"] + [0] * (len(b["pos"]) - len(a["pos"])), b["pos"])]
    return {"lines": len(lines), "steps": b["accept_calls"] - a["accept_calls"],
            "drafted": b["gen_tokens"] - a["gen_tokens"], "accepted": b["acc_tokens"] - a["acc_tokens"],
            "pos": pos}


# ---- the report ---------------------------------------------------------------------
def no_verdicts(why: list[str]) -> int:
    print("\nNo verdicts: " + "; ".join(why) + ".")
    return 1


def gates(run_dir: Path, data: dict) -> list[str]:
    """Every registered reason not to compute verdicts, except the prompt count."""
    why = list(data["problems"])
    if not (run_dir / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    env = (run_dir / "env.txt").read_text(errors="replace") if (run_dir / "env.txt").exists() else ""
    if not re.search(r"^pilot: 0 ", env, re.M) or "pilot" in run_dir.resolve().parts:
        why.append("env.txt does not record a run that is not a pilot")
    m = re.search(r"^run: (\S+) ", env, re.M)
    if not m or m.group(1) != data["run"]:
        why.append(f"env.txt names run {m.group(1) if m else None!r}, the manifest's seed {data['run']}")
    if not (run_dir / "gpu_state_after.txt").exists():
        why.append("the clock-state check at the end of the run is not recorded")
    return why


def main(run_dir: Path) -> int:
    data, problems = load(run_dir)
    if data is None:
        print(f"# Phase D, {run_dir.name}")
        return no_verdicts(problems)
    run, cells, man = data["run"], data["cells"], data["man"]
    arms = data["arms"]
    level = 1 - ALPHA / N_COMPARISONS[run]
    print(f"# Phase D, {run.upper()}, {run_dir.name}: {len(cells)} of {REPEATS * len(arms)} cells counted")
    print(f"\nSpeculation started is read from the line `{SPEC_START_LINE}` naming the arm's type, "
          f"with `adding speculative implementation` for it alone, `speculative decoding context "
          f"initialized`, and no `failed to initialize speculative decoding context`.")
    print(f"Bonferroni over {N_COMPARISONS[run]} comparisons: {100 * level:.3f} % intervals "
          f"(registered as {100 * RUNS[run]['level']:.2f} %).")
    for n in data["notes"]:
        print(f"- {n}")
    for c in data["collapsed"]:
        print(f"- collapse: {c}")
    why = gates(run_dir, data)
    if not cells:
        return no_verdicts(why + ["no counted arm-runs"])
    tags = [r["tag"] for r in next(iter(cells.values()))["rows"]]
    short = sorted({r["tag"] for res in cells.values() for r in res["rows"]
                    if r["predicted_n"] < MIN_TOKENS or r.get("finish_reason") not in ("length", "stop")})
    use = [t for t in tags if t not in short]
    print(f"\nPrompts: {len(tags)}. Left out (a counted request with fewer than {MIN_TOKENS} tokens or an "
          f"end other than length or stop{', in either stopping mode' if run == 'd2' else ''}): "
          f"{short or 'none'}.")
    if run != "d3" and len(short) > MAX_PROMPTS_OUT:
        why.append(f"{len(short)} prompts left out, more than {MAX_PROMPTS_OUT}")
    if run == "d3" and short:
        print("D3's measure is per arm-run, over every request; these prompts are described, "
              "not removed from it.")
    crashed = {a: failing(data, a) for a in arms}
    for a, bl in crashed.items():
        if bl:
            print(f"- {a}: crashed, not as a host fault, on two attempts in blocks {bl}")
    # the failing rule is D3's; D1 and D2 have the four-block rule alone
    fail = crashed if run == "d3" else {}
    conditions(run_dir, data, man)
    if run == "d3":
        verdict = read_d3(data, level, fail)
    else:
        verdict = read_d12(run, data, use, level, fail)
    if verdict is None:
        return no_verdicts(why + ["fewer than two prompts left"])
    if why:
        return no_verdicts(why)
    print_verdicts(run, verdict, fail)
    return 0


def blocks_with(cells, arm, refs):
    return [rep for rep in range(REPEATS) if (rep, arm) in cells and any((rep, b) in cells for b in refs)]


def read_d12(run, data, use, level, fail):
    cells = data["cells"]
    arms = data["arms"]
    if len(use) < 2:
        return None

    def row(rep, arm, tag):
        return next(x for x in cells[(rep, arm)]["rows"] if x["tag"] == tag)

    def ref(rep, tag, refs):
        return st.mean(rate(row(rep, b, tag)) for b in refs if (rep, b) in cells)

    def diffs(arm, prompts, refs):
        bl = blocks_with(cells, arm, refs)
        if not bl:
            return [], [], []
        one = {(rep, t): rate(row(rep, arm, t)) - ref(rep, t, refs) for rep in bl for t in prompts}
        return ([st.mean(one[(rep, t)] for rep in bl) for t in prompts],
                [st.mean(one[(rep, t)] for t in prompts) for rep in bl], bl)

    def paired(a, b):
        bl = [rep for rep in range(REPEATS) if (rep, a) in cells and (rep, b) in cells]
        if len(bl) < 2:
            return None
        pp = [st.mean(rate(row(rep, a, t)) - rate(row(rep, b, t)) for rep in bl) for t in use]
        pb = [st.mean(rate(row(rep, a, t)) - rate(row(rep, b, t)) for t in use) for rep in bl]
        return A.combined(pp, pb), len(bl)

    spec = [a for a in arms if not is_baseline(a)]
    print(f"\n## Decode-rate ratio to no speculation ({len(use)} prompts)")
    print(f"| arm | against | blocks | ratio | {100 * level:.2f} % interval | 90 % interval | df |")
    print("|---|---|---|---|---|---|---|")
    est = {}
    for arm in spec:
        refs = reference(run, arm)
        pp, pb, bl = diffs(arm, use, refs)
        if len(bl) < 2:
            print(f"| {arm} | {', '.join(refs)} | {len(bl)} | too few | | | |")
            continue
        m, se, df = A.combined(pp, pb)
        lo, hi = A.interval(m, se, df, level)
        lo90, hi90 = A.interval(m, se, df, 0.90)
        est[arm] = {"m": m, "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90, "blocks": len(bl), "pb": pb}
        print(f"| {arm} | {', '.join(refs)} | {len(bl)} | {math.exp(m):.4f} | {math.exp(lo):.4f} to "
              f"{math.exp(hi):.4f} | {math.exp(lo90):.4f} to {math.exp(hi90):.4f} | {df:.1f} |")
    if run == "d1":
        pb = [rep for rep in range(REPEATS) if (rep, "baseline") in cells and (rep, "baseline-b") in cells]
        if len(pb) >= 2:
            p = paired("baseline-b", "baseline")
            (m, se, df), nb = p
            lo, hi = A.interval(m, se, df, 0.90)
            print(f"\nbaseline-b against baseline (described), {nb} blocks: {math.exp(m):.4f}, 90 % "
                  f"{math.exp(lo):.4f} to {math.exp(hi):.4f}; identical text in "
                  f"{sum(A.text(row(r, 'baseline', t)) == A.text(row(r, 'baseline-b', t)) for r in pb for t in use)}"
                  f" of {len(pb) * len(use)} requests")
        p = paired("spec-mtpe-n8", "spec-mtpe-n7")
        if p:
            (m, se, df), nb = p
            lo, hi = A.interval(m, se, df, 0.95)
            print(f"Depth 8 against depth 7 (described), {nb} blocks: {math.exp(m):.4f}, 95 % "
                  f"{math.exp(lo):.4f} to {math.exp(hi):.4f}")
    p6 = None
    if run == "d2":
        p = paired("spec-mtpe-n4-cap", "spec-mtpe-n2-cap")
        if p:
            (m, se, df), nb = p
            _, hi = A.interval(m, se, df, 0.90)
            p6 = {"m": m, "hi": hi, "blocks": nb}
            print(f"\nignore_eos depth 4 against depth 2, {nb} blocks: {math.exp(m):.4f}, one-sided 95 % "
                  f"upper bound {math.exp(hi):.4f}")
        print("\nFree stop against ignore_eos (described): ratio with free stop over ratio with ignore_eos")
        for d in (1, 2, 4):
            f, c = f"spec-mtpe-n{d}", f"spec-mtpe-n{d}-cap"
            if f in est and c in est:
                print(f"- depth {d}: {math.exp(est[f]['m']):.4f} / {math.exp(est[c]['m']):.4f} = "
                      f"{math.exp(est[f]['m'] - est[c]['m']):.4f}")
        print("\nShare of each ignore_eos request generated after the same arm's free-stop length for "
              "that prompt, in the same block (described):")
        for arm in ("baseline-cap", "spec-mtpe-n1-cap", "spec-mtpe-n2-cap", "spec-mtpe-n4-cap"):
            free = arm[:-len("-cap")]
            after = total = 0
            for rep in range(REPEATS):
                if (rep, arm) in cells and (rep, free) in cells:
                    for t in use:
                        n_cap = row(rep, arm, t)["predicted_n"]
                        after += max(n_cap - row(rep, free, t)["predicted_n"], 0)
                        total += n_cap
            print(f"- {arm}: {after / total:.4f} of {total} tokens" if total else f"- {arm}: no pair")
    print("\n## Generated length against no speculation (described): per prompt, mean over blocks")
    for arm in spec:
        refs = reference(run, arm)
        vals = []
        for t in use:
            per = [math.log(row(rep, arm, t)["predicted_n"]) - st.mean(
                math.log(row(rep, b, t)["predicted_n"]) for b in refs if (rep, b) in cells)
                for rep in blocks_with(cells, arm, refs)]
            if per:
                vals.append(st.mean(per))
        if vals:
            print(f"- {arm}: length ratio {math.exp(st.mean(vals)):.4f}; prompts outside 0.952 to 1.050: "
                  f"{sum(abs(v) > math.log(1.05) for v in vals)}")
    drafting(run, data, use, {a: math.exp(e["m"]) for a, e in est.items()})
    return {"est": est, "p6": p6, "level": level}


def drafting(run, data, use, ratio):
    """Drafted and accepted tokens, steps, acceptance by position and step cost (described)."""
    cells = data["cells"]
    print("\n## Drafting (described)")
    print("| arm | drafted | accepted | acceptance | steps, n - 1 - accepted | tokens per step | ratio "
          "| step cost | log: verification steps | log: acceptance by position |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm in data["arms"]:
        if is_baseline(arm):
            continue
        rows = [r for (rep, a), res in cells.items() if a == arm for r in res["rows"]
                if run == "d3" or r["tag"] in use]
        if not rows:
            continue
        dn = sum(r.get("draft_n", 0) for r in rows)
        da = sum(r.get("draft_n_accepted", 0) for r in rows)
        n = sum(r["predicted_n"] for r in rows)
        steps = sum(r["predicted_n"] - 1 - r.get("draft_n_accepted", 0) for r in rows)
        tps = n / steps if steps else float("nan")
        logs = [log_drafting(res, parse(arm)[2]) for (rep, a), res in cells.items() if a == arm]
        ok = [x for x in logs if x]
        vsteps = sum(x["steps"] for x in ok)
        pos = [sum(x["pos"][i] for x in ok if i < len(x["pos"])) for i in range(max((len(x["pos"]) for x in ok), default=0))]
        r = ratio.get(arm)
        print(f"| {arm} | {dn} | {da} | {da / dn if dn else float('nan'):.3f} | {steps} | {tps:.4f} | "
              f"{f'{r:.4f}' if r else '-'} | {f'{tps / r:.3f}' if r else '-'} | "
              f"{vsteps if ok else '-'} ({len(ok)} of {len(logs)} logs) | "
              f"{', '.join(f'{c / vsteps:.3f}' for c in pos) if vsteps else '-'} |")
    print("\nSteps are the target's forward passes after the first token, n - 1 - accepted per request; "
          "a verification step in the log is one that checked a draft. Acceptance by position is "
          "the share of verification steps that accepted at least i draft tokens, from the log's "
          "cumulative rates times its accept calls, after the warm-up; in D1 and D2 the table "
          "pools the kept prompts and the log columns every request. The step cost is tokens per "
          "step over the ratio.")
    params = {}
    for (rep, a), res in cells.items():
        p = (res.get("server_log_facts") or {}).get("spec_params")
        if p:
            params.setdefault(a, p)
    for a, p in params.items():
        print(f"- {a}: parameters in effect from its log: "
              + ", ".join(f"{k}={v}" for k, v in sorted(p.items())))


def read_d3(data, level, fail):
    cells = data["cells"]
    full = {k: full_load_rate(v["rows"]) for k, v in cells.items()}
    whole = {k: whole_rate(v["rows"]) for k, v in cells.items()}

    def per_block(arm, base, rates):
        return {rep: math.log(rates[(rep, arm)] / rates[(rep, base)]) for rep in range(REPEATS)
                if (rep, arm) in cells and (rep, base) in cells and rates[(rep, arm)] and rates[(rep, base)]}

    ratios = [("spec-mtpe-n2", "baseline"), ("spec-mtpe-n2-c4", "baseline-c4"),
              ("spec-mtpe-n2-c8", "baseline-c8"), ("spec-mtpe-n1", "baseline"),
              ("spec-mtpe-n1-c8", "baseline-c8")]
    inter = [("spec-mtpe-n2-c4", "spec-mtpe-n2"), ("spec-mtpe-n2-c8", "spec-mtpe-n2"),
             ("spec-mtpe-n1-c8", "spec-mtpe-n1")]
    base_of = dict(ratios)
    print("\n## Rate while the server is full, ratio to no speculation at the same level")
    print(f"| arm | against | blocks | ratio | {100 * level:.3f} % interval | per block | whole arm-run, "
          f"described |")
    print("|---|---|---|---|---|---|---|")
    est = {}
    for arm, base in ratios:
        pb = per_block(arm, base, full)
        wb = per_block(arm, base, whole)
        w = f"{math.exp(st.mean(wb.values())):.4f}" if wb else "-"
        if len(pb) < 2:
            print(f"| {arm} | {base} | {len(pb)} | too few | | | {w} |")
            continue
        m, lo, hi = t_interval(list(pb.values()), level)
        est[arm] = {"m": m, "lo": lo, "hi": hi, "blocks": len(pb), "pb": pb}
        print(f"| {arm} | {base} | {len(pb)} | {math.exp(m):.4f} | {math.exp(lo):.4f} to {math.exp(hi):.4f} | "
              f"{', '.join(f'{math.exp(x):.3f}' for x in pb.values())} | {w} |")
    print("\n## Interaction: the ratio at N in flight over the ratio at one, per block")
    print(f"| arm | blocks | interaction | {100 * level:.3f} % interval |")
    print("|---|---|---|---|")
    ia = {}
    for arm, one in inter:
        a, b = per_block(arm, base_of[arm], full), per_block(one, base_of[one], full)
        xs = [a[r] - b[r] for r in sorted(set(a) & set(b))]
        if len(xs) < 2:
            print(f"| {arm} / {one} | {len(xs)} | too few | |")
            continue
        m, lo, hi = t_interval(xs, level)
        ia[arm] = {"m": m, "lo": lo, "hi": hi, "blocks": len(xs)}
        print(f"| {arm} / {one} | {len(xs)} | {math.exp(m):.4f} | {math.exp(lo):.4f} to {math.exp(hi):.4f} |")
    print("\nThe intervals are over blocks only, t with blocks - 1 degrees of freedom, so they hold for "
          "these 40 prompts. Tokens still being generated when the first worker goes idle are counted "
          "as accruing evenly over each request's decode window.")
    print("\n## Acceptance per arm and level (described)")
    for arm in data["arms"]:
        if is_mtp(arm):
            rows = [r for (rep, a), res in cells.items() if a == arm for r in res["rows"]]
            dn = sum(r.get("draft_n", 0) for r in rows)
            da = sum(r.get("draft_n_accepted", 0) for r in rows)
            per = [sum(r.get("draft_n_accepted", 0) for r in res["rows"])
                   / max(sum(r.get("draft_n", 0) for r in res["rows"]), 1)
                   for (rep, a), res in sorted(cells.items()) if a == arm]
            print(f"- {arm}: {da}/{dn} = {da / dn if dn else float('nan'):.3f}; per arm-run "
                  + ", ".join(f"{x:.3f}" for x in per))
    drafting("d3", data, [], {a: math.exp(e["m"]) for a, e in est.items()})
    return {"est": est, "ia": ia, "level": level}


def judged(arm, est, fail) -> bool:
    return arm in est and est[arm]["blocks"] >= MIN_BLOCKS and len(fail.get(arm, [])) < 2


def direction(e) -> str:
    return "faster" if e["lo"] > 0 else "slower" if e["hi"] < 0 else "not shown"


def print_verdicts(run, v, fail):
    est = v["est"]
    print("\n## Verdicts")
    for arm, e in est.items():
        if len(fail.get(arm, [])) >= 2:
            print(f"- {arm}: failing at its level (crashed in blocks {fail[arm]}); no ratio")
        elif e["blocks"] < MIN_BLOCKS:
            print(f"- {arm}: {e['blocks']} counted blocks, fewer than {MIN_BLOCKS}; not judged")
        else:
            print(f"- {arm}: {direction(e)} than no speculation" if direction(e) != "not shown"
                  else f"- {arm}: not shown different from no speculation")
    if run == "d3":
        for arm, e in v["ia"].items():
            print(f"- interaction {arm}: {'below 1' if e['hi'] < 0 else 'above 1' if e['lo'] > 0 else 'not shown either way'}")

    def score(n, arms, ok, text):
        if not all(judged(a, est, fail) for a in arms):
            print(f"- {n}. not scored: {', '.join(a for a in arms if not judged(a, est, fail))} not judged "
                  f"or failing")
        else:
            print(f"- {n}. {text}: {'holds' if ok() else 'fails'}")

    print("\n## Predictions")
    if run == "d1":
        score(1, ["spec-mtpe-n7"], lambda: est["spec-mtpe-n7"]["hi"] < 0
              and P1_RANGE[0] <= math.exp(est["spec-mtpe-n7"]["m"]) <= P1_RANGE[1],
              f"depth 7 slower, point estimate "
              f"{math.exp(est['spec-mtpe-n7']['m']) if 'spec-mtpe-n7' in est else float('nan'):.3f} "
              f"within 0.82 to 0.91")
        score(2, ["ngram-cache"], lambda: est["ngram-cache"]["hi"] < 0, "ngram-cache slower")
        k = est.get("ngram-map-k4v-m8")
        score(3, ["ngram-map-k4v-m8"],
              lambda: k["lo90"] > math.log(1 - TOST_BOUND) and k["hi90"] < math.log(1 + TOST_BOUND),
              f"ngram-map-k4v within +/-2 %, two one-sided tests at 5 % (90 % interval "
              f"{math.exp(k['lo90']) if k else float('nan'):.4f} to {math.exp(k['hi90']) if k else float('nan'):.4f})")
        e = est.get("spec-ext-n4")
        score(4, ["spec-ext-n4"], lambda: e["hi"] < 0 and P4_RANGE[0] <= math.exp(e["m"]) <= P4_RANGE[1],
              f"external draft model slower, point estimate {math.exp(e['m']) if e else float('nan'):.3f} "
              f"within 0.25 to 0.60")
    elif run == "d2":
        score(5, ["spec-mtpe-n1-cap", "spec-mtpe-n2-cap"],
              lambda: est["spec-mtpe-n1-cap"]["lo"] > 0 and est["spec-mtpe-n2-cap"]["lo"] > 0,
              "with ignore_eos, depths 1 and 2 faster")
        p6 = v["p6"]
        score(6, ["spec-mtpe-n2-cap", "spec-mtpe-n4-cap"], lambda: p6 is not None and p6["hi"] < 0,
              f"with ignore_eos, depth 4 below depth 2 (one-sided 95 % upper bound "
              f"{math.exp(p6['hi']) if p6 else float('nan'):.4f})")
    else:
        score(7, ["spec-mtpe-n1", "spec-mtpe-n2"],
              lambda: est["spec-mtpe-n1"]["lo"] > 0 and est["spec-mtpe-n2"]["lo"] > 0,
              "one in flight, depths 1 and 2 faster")
        ia = v["ia"].get("spec-mtpe-n2-c8")
        if not (ia and ia["blocks"] >= MIN_BLOCKS and all(judged(a, est, fail)
                                                           for a in ("spec-mtpe-n2", "spec-mtpe-n2-c8"))):
            print("- 8. not scored: depth 2 at one or eight in flight not judged or failing")
        else:
            print(f"- 8. depth 2's interaction at eight in flight below 1 (upper end "
                  f"{math.exp(ia['hi']):.4f}): {'holds' if ia['hi'] < 0 else 'fails'}")
    print("\n## The registration's table of conditions, this run's rows")
    print("| condition | qwen3.6: shown slower there? | here | same direction as qwen3.6 |")
    print("|---|---|---|---|")
    for cond, q36, r, arms in CONDITIONS:
        if r != run:
            continue
        here = []
        for a in arms:
            if a not in est:
                here.append(f"{a}: no estimate")
            elif len(fail.get(a, [])) >= 2:
                here.append(f"{a}: failing")
            elif est[a]["blocks"] < MIN_BLOCKS:
                here.append(f"{a}: not judged")
            else:
                here.append(f"{a}: {direction(est[a])}")
        same = "-"
        if q36.startswith("yes"):
            dirs = [h.split(": ")[1] for h in here]
            same = "; ".join("yes" if d == "slower" else "no, the opposite" if d == "faster" else "-"
                             for d in dirs)
        print(f"| {cond} | {q36} | {'; '.join(here)} | {same} |")


def conditions(run_dir: Path, data: dict, man: dict) -> None:
    """GPU state inside each counted arm-run's decode windows (a_more.py's method),
    the arm before it in the schedule and the temperature it left, and Xid lines."""
    tz = A.tz_of(run_dir)
    tele = []
    tf = run_dir / "telemetry.csv"
    if tf.exists() and tz is not None:
        with tf.open() as f:
            rd = csv.reader(f)
            head = [h.strip() for h in next(rd, [])]
            for r in rd:
                if len(r) != len(head):
                    continue
                d = dict(zip(head, (x.strip() for x in r)))
                try:
                    t = dt.datetime.strptime(d["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
                    tele.append({"t": t, "temp": float(d["temperature.gpu"]),
                                 "sm": float(d["clocks.current.sm [MHz]"].split()[0]),
                                 "w": float(d["power.draw [W]"].split()[0]),
                                 "cap": bool(int(d["clocks_event_reasons.active"], 16) & 0x4)})
                except (KeyError, ValueError, IndexError):
                    continue
    sched = man.get("schedule") or []
    print("\n## Conditions per counted arm-run (described)")
    print("| block | arm | preceded by | GPU °C at first request | samples in decode windows | SM MHz median "
          "| power W median | power-cap bit share | Xid against its server |")
    print("|---|---|---|---|---|---|---|---|---|")
    xids = data["xids"]
    for (rep, arm), res in sorted(data["cells"].items()):
        order = sched[rep] if rep < len(sched) else []
        prev = order[order.index(arm) - 1] if arm in order and order.index(arm) > 0 else "-"
        off = (res.get("wall_clock") or {}).get("monotonic_offset_before")
        s, first = [], None
        if off is not None and tele:
            seen = set()
            for r in res["rows"]:
                t1 = r["t_end"] + off
                t0 = t1 - r["predicted_ms"] / 1000
                for x in tele:
                    if t0 <= x["t"] <= t1 and x["t"] not in seen:
                        seen.add(x["t"])
                        s.append(x)
            t_first = min(r["t_start"] for r in res["rows"]) + off
            near = [x for x in tele if abs(x["t"] - t_first) <= 2]
            first = min(near, key=lambda x: abs(x["t"] - t_first)) if near else None
        nx = "-" if xids is None else ",".join(str(c) for _, p, c, _ in xids if p == res.get("server_pid")) or "0"
        temp = "%.0f" % first["temp"] if first else "-"
        sm = "%.0f" % st.median(x["sm"] for x in s) if s else "-"
        w = "%.1f" % st.median(x["w"] for x in s) if s else "-"
        cap = "%.3f" % (sum(x["cap"] for x in s) / len(s)) if s else "-"
        print(f"| {rep} | {arm} | {prev} | {temp} | {len(s)} | {sm} | {w} | {cap} | {nx} |")
    if xids:
        print("\nKernel Xid lines during the run:")
        for _, _, _, line in xids:
            print(f"- {line}")


def entry(argv: list[str]) -> int:
    try:
        if argv[:1] == ["--retries"]:
            for arm, rep in retries(Path(argv[2]), int(argv[1])):
                print(arm, rep)
            return 0
        return main(Path(argv[0]))
    except SystemExit:
        raise
    except Exception as e:                                   # noqa: BLE001
        # A defect in this file, not in the run: said as such, never as a verdict.
        print(f"\nNo verdicts: the report itself failed (a defect in analysis/d_report.py): "
              f"{type(e).__name__}: {e}")
        return 3


if __name__ == "__main__":
    sys.exit(entry(sys.argv[1:]))
