"""Phase Q's probes, before its registration (~/qwen4-design/phase_q_memo.md, section 3).

    python3 bench/q_probe.py plan [--json PATH]     the planned servers and requests and the
                                                    estimated GPU time; touches no GPU, no server
    python3 bench/q_probe.py preflight              the serial test suite on this commit, its
                                                    record written to results/probe/
    python3 bench/q_probe.py run [--g-build DIR] [--parts ABCDEF]
                                                    the probe itself, after its gates
    python3 bench/q_probe.py summarize DIR          recompute DIR's summary.json from its records

Six parts, each with a known positive (the check can see what it looks for) and a known
negative (it stays silent where nothing is there), but Part F, whose reuse is a reading:

  A  the log detectors, `LLAMA_TRACE=1`: the plain `accepted x/y draft tokens` lines live on
     the MTP servers and absent on the baseline's; the "(restore checkpoint)" lines counted;
     each request's `sampler params` line at `-lv 4` against its body, a `top_k` 19 request
     the check must catch
  B  #34210: cold, the same predecessor twice, a different predecessor, and the prompts in
     file order, for depth 2 greedy and probabilistic at 1.0 and depth 2 at 0; the known
     positive under #34210's own reproduction (1.0, top_p 0.95, top_k 20, seed 42, n_probs 1)
  C  20 prompts (the first two of each kind, in file order) at seeds 42, 43 and 44 for the
     baseline and depth 2 greedy and probabilistic, at 42 for depths 1 and 3 and depth 3
     probabilistic: rates, lengths, the within-seed variance of the per-prompt log ratio and
     its upper limits, the A/A at 99 %
  D  reproducibility at 1.0: each of the seven arm types on two fresh servers, and a seed-43
     server that must differ
  E  depth 2 at temperature 0, Phase N's argv and body: prompts 1 to 10 equal N's texts, and
     differ from N's baseline's
  F  prompt-cache reuse at `-c 32768` with `--cache-prompt`, three layouts of one 16k
     document from Phase G's builder; a `--no-cache-prompt` server that must reuse 0

Every server starts on Phase P's launch path: bench/retest_runner.py, loaded under a private
name with Phase P's own environment (its run's env.txt, read, never typed), builds the argv
(`arm_server_cmd`) and the probe starts it as the runner's `own_spawn` does: through
bench/pdeath_exec.py (`launcher`), which asks the kernel to kill it when the probe dies and
records it (`PID INO server`) in the probe directory's `owned` before it execs the server, in
a session of its own, the server's output to its log; the probe goes on only once the record
is there. A variant changes only what it names: the
probabilistic draft (`--spec-draft-sampling probabilistic`), `-c 32768`, `--cache-prompt`.
Each server is stopped through a pidfd opened on this process's own child at its start:
no process is chosen by name or by a scan.

The gates, as bench/run_d.sh's: the serial preflight passed on this commit with nothing
tracked modified; the two GPU locks; the host quiet (bench/quiet_host.py); the port free;
the kernel log readable; the build as its record says (bench/n_builds.py) and the model
files as registered (bench/m_models.py and the fetch check file); the card as booted
(`bench/gpu_state.sh --expect --limit 420`); then both offsets set to 0, read back, and
`--expect-zeroed GMAX,MMAX --limit 420` before any server and after the last; the offsets
restored on every exit, three tries, OFFSETS_NOT_RESTORED otherwise.

Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import select
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
PROMPT_FILE = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
# Phase P's run: its env.txt is the launch environment, its records the argv to match
P_RUN = ROOT / "results" / "p1_20261218_092059"
# Phase N's run: its texts (Part E) and its times (the plan's estimate, Part C's rho)
N_RUN = ROOT / "results" / "n1_20261216_103002"
# Phase I's run: depth 1's time against its baseline's, Phase N having no depth 1
I_RUN = ROOT / "results" / "i1_20261212_075103"
# Phase G's run: the prompt time at 16,384 tokens, for Part F's estimate
G_RUN = ROOT / "results" / "g1_20261208_110258"
G_MANIFEST = ROOT / "bench" / "g_prompts_manifest.json"
F_DOC = "book-armadale__16384.json"
PROBE_DIR = ROOT / "results" / "probe"

ARM = {"base": "baseline-u4897f07-mtp1207", "n1": "spec-mtpe-n1-u4897f07-mtp1207",
       "n2": "spec-mtpe-n2-u4897f07-mtp1207", "n3": "spec-mtpe-n3-u4897f07-mtp1207"}
# an arm type: (the runner's arm, probabilistic drafts, the body, the seed)
TYPES = {
    "base": ("base", False, "t1", 42),
    "base_s43": ("base", False, "t1", 43),
    "n1": ("n1", False, "t1", 42),
    "n2": ("n2", False, "t1", 42),
    "n3": ("n3", False, "t1", 42),
    "n2p": ("n2", True, "t1", 42),
    "n3p": ("n3", True, "t1", 42),
    "n2t0": ("n2", False, "t0", 42),
}
# Phase N's arm each type's time is read from (section 8's formula); depth 1 has none
N_REF = {"base": "base", "base_s43": "base", "n1": "base", "n2": "n2", "n3": "n3",
         "n2p": "n2", "n3p": "n3", "n2t0": "n2"}
T1 = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.05}
WARMUP = ("You are concise.", "Warm up with a few sentences about the weather.")
PARAM_KP_TOP_K = 19          # Part A's request the sampling check must catch
PARAM_KP_MAX_TOKENS = 32     # it is read for its logged parameters alone
F_CTX = 32768
F_SECOND_QUESTION = "In one sentence, who is the main character of the excerpt?"
F_ACK = "I have read the excerpt."
TRACE_ENV = "LLAMA_TRACE"
CHI2_ALPHA = 0.05
BOOT_N = 10000
BOOT_SEED = 1
AA_LEVEL = 0.99
TS_FMT = "%Y%m%d_%H%M%S"
# bench/run_d.sh's names for the offsets, and the booted values
NVS_CORE = "[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels"
NVS_MEM = "[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels"
BOOT_CORE, BOOT_MEM = 100, 800
BOOT_GMAX, BOOT_MMAX = 2220, 10151
LIMIT_W = 420
# bench/run_d.sh's four, wherever this checkout is: a worktree's own lock alone would not keep out a run
# elsewhere; each once, and only where its directory exists
LOCK_CANDIDATES = (ROOT / ".gpu-in-use.lock", Path.home() / ".gpu-in-use.lock",
                   Path.home() / "dev" / "qwen4-speculative-decoding-rtx3090" / ".gpu-in-use.lock",
                   Path.home() / "dev" / "qwen3.6-speculative-decoding-rtx3090" / ".gpu-in-use.lock")


def lock_paths(cands=LOCK_CANDIDATES) -> list[Path]:
    out: list[Path] = []
    for c in cands:
        if c.parent.is_dir() and all(os.path.realpath(c) != os.path.realpath(k) for k in out):
            out.append(c)
    return out


# bench/run_d.sh's client cpus: the probe's requests are sent from them, as N's and P's were
CLIENT_CPUS = (8, 9, 10)
STOP_TIMEOUT = 30.0
READY_TIMEOUT = 300.0     # the runner's wait_health default: a server not healthy by then failed to start
EXIT_WAIT_S = 5.0
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGPIPE)
OBS_TIMEOUT = 60


class Refused(Exception):
    """A gate did not pass: nothing on the GPU was started."""


# ------------------------------------------------------------------------- inputs

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def base_env(run: Path = P_RUN) -> dict[str, str]:
    """Phase P's runner environment, read from its env.txt: every BENCH_*, MODEL_* and
    LLAMA_SERVER_BIN line, as bench/run_d.sh passes them (`RUNNER_ENV`)."""
    out = {}
    for line in (run / "env.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(BENCH_[A-Z0-9_]+|MODEL_[A-Z_]+|LLAMA_SERVER_BIN)=(.*)$", line)
        if m:
            out[m[1]] = m[2]
    for k in ("BENCH_SERVER_EXTRA", "LLAMA_SERVER_BIN", "MODEL_TARGET", "BENCH_PROMPT_FILE_SHA"):
        if k not in out:
            raise Refused(f"{run / 'env.txt'} has no {k}")
    return out


def request_limit(env: dict[str, str]) -> float:
    """Phase P's hang, `BENCH_REQUEST_LIMITS=all:S` in its env.txt."""
    m = re.fullmatch(r"all:(\d+)", env.get("BENCH_REQUEST_LIMITS", ""))
    if not m:
        raise Refused(f"Phase P's env.txt gives no `all:S` request limit: {env.get('BENCH_REQUEST_LIMITS')!r}")
    return float(m[1])


def prompts(want_sha: str) -> list[dict]:
    raw = PROMPT_FILE.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != want_sha:
        raise Refused(f"{PROMPT_FILE} has sha256 {got}, not Phase P's {want_sha}")
    return [json.loads(x) for x in raw.decode("utf-8").split("\n") if x.strip()]


def _rows(run: Path, arm: str, blocks: int) -> list[dict]:
    out = []
    for b in range(blocks):
        d = json.loads((run / "sq1" / f"{arm}__rep{b}.json").read_text(encoding="utf-8"))
        out += d["rows"]
    return out


def text_of(r: dict) -> str:
    return (r.get("reasoning_content") or "") + "\x00" + (r.get("content") or "")


def n_texts(arm_key: str) -> dict[str, str | None]:
    """Phase N's text per tag for one of its Qwen4 arms: the one text of its six blocks, or
    None where the blocks did not agree (that prompt is then not judged)."""
    seen: dict[str, set] = {}
    for r in _rows(N_RUN, ARM[arm_key], 6):
        seen.setdefault(r["tag"], set()).add(text_of(r))
    return {t: (next(iter(s)) if len(s) == 1 else None) for t, s in seen.items()}


def n_times() -> dict:
    """From Phase N's records: each Qwen4 arm's per-tag mean wall and decode ms, server start
    and teardown; Phase I's depth-1 arm-run time over its baseline's; Phase G's mean prompt
    time at 16,384 tokens."""
    out = {"wall": {}, "decode": {}, "pred_n": {}}
    ready, tear, warm = [], [], []
    for k in ("base", "n2", "n3"):
        per = {}
        for b in range(6):
            d = json.loads((N_RUN / "sq1" / f"{ARM[k]}__rep{b}.json").read_text(encoding="utf-8"))
            s = d["servers"][0]
            ready.append(s["ready_s"])
            tear.append((s.get("teardown") or {}).get("wait_s") or 0.0)
            warm.append(min(r["t_start"] for r in d["rows"]) - s["ready_perf"])
            for r in d["rows"]:
                per.setdefault(r["tag"], []).append(r)
        out["wall"][k] = {t: statistics.fmean(x["wall_ms"] for x in v) for t, v in per.items()}
        out["decode"][k] = {t: statistics.fmean(x["predicted_ms"] for x in v) for t, v in per.items()}
        out["pred_n"][k] = {t: [x["predicted_n"] for x in v] for t, v in per.items()}
    out["ready_s"] = statistics.fmean(ready)
    out["teardown_s"] = statistics.fmean(tear)
    out["warmup_s"] = statistics.fmean(warm)

    def span(arm: str) -> float:
        xs = []
        for b in range(6):
            rows = json.loads((I_RUN / "sq1" / f"{arm}__rep{b}.json").read_text(encoding="utf-8"))["rows"]
            xs.append(max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows))
        return statistics.fmean(xs)

    out["i_n1_ratio"] = span("spec-mtpe-n1-pr33778-mtp1207") / span("baseline-pr33778-mtp1207")
    g = []
    for f in sorted((G_RUN / "sq1").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(d, dict):
            continue
        g += [r["prompt_ms"] for r in d.get("rows", []) if str(r.get("level")) == "16384"
              and r.get("prompt_ms")]
    if not g:
        raise Refused(f"{G_RUN} holds no request at 16,384 tokens")
    out["g_prompt_ms_16384"] = statistics.fmean(g)
    return out


# ------------------------------------------------------------------------- the plan

def part_c_tags(ps: list[dict]) -> list[str]:
    """The first two prompts of each kind, in the file's order."""
    seen: dict[str, int] = {}
    out = []
    for p in ps:
        if seen.get(p["kind"], 0) < 2:
            seen[p["kind"]] = seen.get(p["kind"], 0) + 1
            out.append(p["tag"])
    return out


def part_b_targets(ps: list[dict], lengths: dict[str, list[int]]) -> list[tuple[int, int]]:
    """Five prompts i at file positions 2 to 25 (1-based), nearest Phase N's median response
    length (its baseline, all requests), ties by file order; each with its j, the prompt of
    positions 2 to 25 other than i and i-1 whose median length is nearest i-1's."""
    m = statistics.median(x for v in lengths.values() for x in v)
    med = {p["tag"]: statistics.median(lengths[p["tag"]]) for p in ps}
    cand = list(range(1, 25))
    targets = sorted(cand, key=lambda i: (abs(med[ps[i]["tag"]] - m), i))[:5]
    out = []
    for i in sorted(targets):
        others = [k for k in cand if k not in (i, i - 1)]
        j = min(others, key=lambda k: (abs(med[ps[k]["tag"]] - med[ps[i - 1]["tag"]]), k))
        out.append((i, j))
    return out


def req(role: str, tag: str, typ: str, **kw) -> dict:
    r = {"role": role, "tag": tag, "type": typ}
    r.update(kw)
    return r


def server(sid: str, part: str, typ: str, reqs: list[dict], *, trace: bool = False, warmup: bool = True,
           variant: str = "", **kw) -> dict:
    # the warm-up is the arm's own body, its seed too (memo, section 10.2)
    wu = req("warmup", "__warmup__", typ, **({"seed": kw["seed"]} if "seed" in kw else {}))
    s = {"id": sid, "part": part, "type": typ, "trace": trace, "warmup": warmup, "variant": variant,
         "requests": ([wu] if warmup else []) + reqs}
    s.update(kw)
    return s


def plan(ps: list[dict], lengths: dict[str, list[int]], parts: str = "ABCDEF") -> list[dict]:
    tags = [p["tag"] for p in ps]
    out: list[dict] = []
    if "A" in parts:
        for typ in ("n2", "n3p", "base"):
            rs = [req("measured", t, typ) for t in tags[:3]]
            if typ == "n2":
                rs.append(req("param_kp", tags[0], typ, top_k=PARAM_KP_TOP_K, max_tokens=PARAM_KP_MAX_TOKENS))
            out.append(server(f"A-{typ}", "A", typ, rs, trace=True))
    if "B" in parts:
        tg = part_b_targets(ps, lengths)
        for typ in ("n2", "n2p", "n2t0"):
            for i, j in tg:
                ti, tp, tj = tags[i], tags[i - 1], tags[j]
                out.append(server(f"B1-{typ}-{ti}", "B", typ, [req("measured", ti, typ)], warmup=False,
                                  cond="cold", target=ti))
                for k in ("a", "b"):
                    out.append(server(f"B2{k}-{typ}-{ti}", "B", typ,
                                      [req("predecessor", tp, typ), req("measured", ti, typ)],
                                      cond=f"same_{k}", target=ti))
                out.append(server(f"B3-{typ}-{ti}", "B", typ,
                                  [req("predecessor", tj, typ), req("measured", ti, typ)],
                                  cond="different", target=ti))
            top = max(i for i, _ in tg)
            out.append(server(f"B4-{typ}", "B", typ, [req("measured", t, typ) for t in tags[:top + 1]],
                              cond="file_order"))
        for i, _ in tg:
            ti = tags[i]
            out.append(server(f"BK-cold-{ti}", "B", "n2", [req("measured", ti, "n2", n_probs=1)],
                              warmup=False, cond="kp_cold", target=ti))
            out.append(server(f"BK-warm-{ti}", "B", "n2", [req("measured", ti, "n2", n_probs=1)],
                              cond="kp_warm", target=ti))
    if "C" in parts:
        ct = [t for t in tags if t in set(part_c_tags(ps))]
        for typ in ("base", "n2", "n2p"):
            for seed in (42, 43, 44):
                out.append(server(f"C-{typ}-s{seed}", "C", typ, [req("measured", t, typ, seed=seed) for t in ct],
                                  seed=seed))
        for typ in ("n1", "n3", "n3p"):
            out.append(server(f"C-{typ}-s42", "C", typ, [req("measured", t, typ, seed=42) for t in ct], seed=42))
    if "D" in parts:
        for typ in ("base", "base_s43", "n1", "n2", "n3", "n2p", "n3p"):
            for k in ("a", "b"):
                out.append(server(f"D-{typ}-{k}", "D", typ, [req("measured", t, typ) for t in tags[:2]]))
        out.append(server("D-n2p-s43", "D", "n2p", [req("measured", t, "n2p", seed=43) for t in tags[:2]],
                          seed=43, kp=True))
    if "E" in parts:
        out.append(server("E-n2t0", "E", "n2t0", [req("measured", t, "n2t0") for t in tags[:10]]))
    if "F" in parts:
        for typ in ("base", "n2"):
            for lay in (1, 2, 3):
                out.append(server(f"F{lay}-{typ}", "F", typ,
                                  [req("measured", f"__f{lay}a__", typ, cache_prompt=True),
                                   req("measured", f"__f{lay}b__", typ, cache_prompt=True)],
                                  trace=True, variant="cache", layout=lay))
        out.append(server("F-kn-base", "F", "base",
                          [req("measured", "__f1a__", "base"), req("measured", "__f1b__", "base")],
                          trace=True, variant="ctx32k", layout=1, kn=True))
    return out


def estimate(pl: list[dict], tm: dict, no_gain: bool = False) -> dict:
    """The plan's GPU time from Phase N's records: each request at the mean wall time of
    Phase N's arm of its type for that prompt (depth 1 at the baseline's times Phase I's
    depth-1 ratio, probabilistic as greedy, temperature 1.0 as long as N's greedy responses),
    each server's start, warm-up and teardown at N's means, Part F's prompts at Phase G's
    mean prompt time at 16,384 tokens plus N's mean decode time."""
    total = 0.0
    per_part: dict[str, float] = {}
    for s in pl:
        t = tm["ready_s"] + tm["teardown_s"]
        for r in s["requests"]:
            ref = N_REF[r["type"]]
            fac = tm["i_n1_ratio"] if TYPES[r["type"]][0] == "n1" else 1.0
            if no_gain and TYPES[r["type"]][2] == "t1":
                # the high end: no MTP gain at 1.0, each request at N's baseline time for it
                ref, fac = "base", 1.0
            if r["role"] == "warmup":
                t += tm["warmup_s"]
            elif r["tag"].startswith("__f"):
                t += (tm["g_prompt_ms_16384"] + statistics.fmean(tm["decode"][ref].values()) * fac) / 1000
            elif r["role"] == "param_kp":
                # the prompt's wall time cut to the request's few tokens, by N's own length
                med = statistics.median(tm["pred_n"]["base"][r["tag"]])
                t += tm["wall"][ref][r["tag"]] * min(1.0, r["max_tokens"] / med) / 1000
            else:
                t += tm["wall"][ref][r["tag"]] * fac / 1000
        per_part[s["part"]] = per_part.get(s["part"], 0.0) + t
        total += t
    return {"seconds": total, "per_part_s": per_part,
            "basis": {"ready_s": tm["ready_s"], "teardown_s": tm["teardown_s"], "warmup_s": tm["warmup_s"],
                      "i_n1_ratio": tm["i_n1_ratio"], "g_prompt_ms_16384": tm["g_prompt_ms_16384"]},
            "not_included": ["the serial preflight suite", "hashing the model files (bench/m_models.py)",
                             "the gates, the offsets' set and restore", "temperature-1.0 lengths other than N's"]}


def counts(pl: list[dict]) -> dict:
    c: dict = {"servers": len(pl), "requests": 0, "measured": 0, "by_part": {}}
    for s in pl:
        b = c["by_part"].setdefault(s["part"], {"servers": 0, "requests": 0})
        b["servers"] += 1
        b["requests"] += len(s["requests"])
        c["requests"] += len(s["requests"])
        c["measured"] += sum(r["role"] != "warmup" for r in s["requests"])
    return c


# ------------------------------------------------------------------------- the launch path

def load_runner(env: dict[str, str]):
    """bench/retest_runner.py under a private name, with `env` as its whole BENCH_*, MODEL_*
    and LLAMA_* environment while it loads; the process's own environment is put back."""
    saved = dict(os.environ)
    try:
        for k in list(os.environ):
            if k.startswith(("BENCH_", "MODEL_", "LLAMA_")):
                del os.environ[k]
        os.environ.update(env)
        spec = importlib.util.spec_from_file_location("q_probe_runner", BENCH / "retest_runner.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        return mod
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _tail(argv: list[str], binary: str) -> int:
    """Where the server's own argv starts: taskset's `-c` comes before it."""
    if binary not in argv:
        raise ValueError(f"the argv does not hold the server binary {binary}")
    return argv.index(binary)


def set_flag(argv: list[str], binary: str, flag: str, value: str) -> list[str]:
    b = _tail(argv, binary)
    at = [i for i in range(b, len(argv)) if argv[i] == flag]
    if len(at) != 1:
        raise ValueError(f"the server's argv holds {flag} {len(at)} times, not once")
    out = list(argv)
    out[at[0] + 1] = value
    return out


def swap_flag(argv: list[str], binary: str, old: str, new: str) -> list[str]:
    b = _tail(argv, binary)
    at = [i for i in range(b, len(argv)) if argv[i] == old]
    if len(at) != 1:
        raise ValueError(f"the server's argv holds {old} {len(at)} times, not once")
    out = list(argv)
    out[at[0]] = new
    return out


def argv_for(rr, typ: str, variant: str = "") -> list[str]:
    arm, prob, _, _ = TYPES[typ]
    cmd = rr.arm_server_cmd(ARM[arm])
    binary = rr.arm_server_bin(ARM[arm])
    if prob:
        cmd = set_flag(cmd, binary, "--spec-draft-sampling", "probabilistic")
    if variant in ("cache", "ctx32k"):
        cmd = set_flag(cmd, binary, "-c", str(F_CTX))
    if variant == "cache":
        cmd = swap_flag(cmd, binary, "--no-cache-prompt", "--cache-prompt")
    return cmd


def body_for(rr, typ: str, messages: list[dict], *, seed: int | None = None, n_probs: int | None = None,
             top_k: int | None = None, max_tokens: int | None = None, cache_prompt: bool | None = None) -> dict:
    """The body `retest_runner.chat` sends for a streamed request (Phase N's), and at
    temperature 1.0 the file's sampling fields and the seed beside it."""
    _, _, kind, s0 = TYPES[typ]
    b = {"model": "retest", "messages": messages, "max_tokens": rr.MAX_TOKENS if max_tokens is None else max_tokens,
         "temperature": 0.0, "seed": s0 if seed is None else seed, "stream": True,
         "stream_options": {"include_usage": True}, "timings_per_token": True}
    if rr.CACHE_PROMPT != "default":
        b["cache_prompt"] = rr.CACHE_PROMPT == "on"
    if cache_prompt is not None:
        b["cache_prompt"] = cache_prompt
    if kind == "t1":
        b.update(T1)
    if top_k is not None:
        b["top_k"] = top_k
    if n_probs is not None:
        b["n_probs"] = n_probs
    return b


def f_messages(doc: dict, tag: str) -> list[dict]:
    """Part F's three layouts of one document of Phase G's builder."""
    user, q = doc["user"], doc["question"]
    if not user.rstrip().endswith(q):
        raise Refused(f"Part F's document does not end with its question: {q!r}")
    head = user[:user.rstrip().rindex(q)].rstrip()
    lay, which = int(tag[3]), tag[4]
    question = q if which == "a" else F_SECOND_QUESTION
    sysm = {"role": "system", "content": doc["system"]}
    if lay == 1:
        return [sysm, {"role": "user", "content": user}]
    if lay == 2:
        return [sysm, {"role": "user", "content": head}, {"role": "assistant", "content": F_ACK},
                {"role": "user", "content": question}]
    return [sysm, {"role": "user", "content": head + "\n\n" + question}]


def messages_for(r: dict, ps: dict[str, dict], doc: dict | None) -> list[dict]:
    if r["role"] == "warmup":
        return [{"role": "system", "content": WARMUP[0]}, {"role": "user", "content": WARMUP[1]}]
    if r["tag"].startswith("__f"):
        if doc is None:
            raise Refused("Part F needs its document (--g-build)")
        return f_messages(doc, r["tag"])
    p = ps[r["tag"]]
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]


@contextlib.contextmanager
def masked():
    """INT, TERM, HUP and PIPE held back for the block, as bench/run_d.sh's cleanup begins with
    `trap '' INT TERM HUP PIPE`: a signal sent meanwhile waits, and arrives when the block ends.
    The probe runs in one thread, so the main thread's mask is the process's.

    A child started inside the block (the cleanup's sudo, nvidia-settings, gpu_state.sh,
    journalctl) inherits the mask, as bash's `trap ''` leaves run_d.sh's cleanup children with
    the signals ignored. What that leaves:
    - a direct child is SIGKILLed at its timeout, which no mask holds back (`sh`, tested);
    - a grandchild, under sudo or bash, may survive its parent's kill;
    - sudo's `use_pty` relays a SIGHUP, which the inherited mask holds back in its child;
    - under the mask the offsets are only ever written to their boot values (`Clocks.restore`),
      so a write that outlives the probe writes the state the card should be in.
    A server is started under the mask too (`Server`), and unblocks it in its own child."""
    old = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


PDEATH_EXEC = ROOT / "bench" / "pdeath_exec.py"
RECORD_WAIT_S = 30.0


def launcher(owned: Path | None) -> list[str]:
    """The wrapper every probe server starts through, as bench/retest_runner.py's `own_spawn` starts the
    runner's: bench/pdeath_exec.py, given this process's pid, so the server dies with the probe
    (PR_SET_PDEATHSIG, from the creating thread, this process's only one), and recording it in `owned`."""
    return [sys.executable, "-I", "-S", str(PDEATH_EXEC), str(os.getpid()),
            *(["--record", str(owned)] if owned is not None else []), "--"]


def _unblock_in_child() -> None:
    signal.pthread_sigmask(signal.SIG_SETMASK, set())


class Server:
    """One llama-server, this process's own child, started as `retest_runner.start_server`
    starts one and stopped through a pidfd opened on it at once."""

    def __init__(self, rr, argv: list[str], log_path: Path, env: dict[str, str], trace: bool,
                 register=None, spawn_hook=None, owned: Path | None = None):
        """Started with INT, TERM, HUP and PIPE held back, and registered (`register`, the probe's
        `state["live"]`) before the mask ends: a signal that comes during the fork, the exec or
        before the registration waits, so no server starts that the cleanup does not know of.
        The child unblocks them before its exec (`preexec_fn`): safe here, since the probe runs
        in one thread (a fork from a process with other threads could deadlock in the child)."""
        if not rr.port_is_free(rr.PORT):
            raise RuntimeError(f"port {rr.PORT} already has a listener: refusing to start")
        e = dict(env)
        e["CUDA_VISIBLE_DEVICES"] = rr.GPU
        for k in rr.GRAPH_ENV_NAMES:
            e.pop(k, None)
        e.pop(TRACE_ENV, None)
        if trace:
            e[TRACE_ENV] = "1"
        held = set(SIGNALS) & signal.pthread_sigmask(signal.SIG_BLOCK, [])
        if held:
            # a first signal already came: no server is started after it
            raise RuntimeError(f"a server would start with {sorted(x.name for x in held)} held back: refusing")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self._log = log_path.open("w")
        self.argv = argv
        self.trace = trace
        self.pidfd = -1
        import threading
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("a server is started from a thread other than the main one: PR_SET_PDEATHSIG "
                               "follows the creating thread")
        with masked():
            self.proc = subprocess.Popen([*launcher(owned), *argv], env=e, stdout=self._log,
                                         stderr=subprocess.STDOUT, start_new_session=True,
                                         preexec_fn=_unblock_in_child)
            if register is not None:
                register(self)
            if spawn_hook is not None:
                spawn_hook(self.proc)
            # the pidfd names this child alone, whatever pid the kernel gives later
            self.pidfd = os.pidfd_open(self.proc.pid)
            if owned is not None:
                self._wait_record(owned)

    def _wait_record(self, owned: Path) -> None:
        """Until the wrapper has recorded the server (`PID INO server`), each wait the pidfd's own, so an
        exit ends it at once; a wrapper that exits or never records is refused, and its process killed
        through the pidfd and reaped first."""
        line = f"{self.proc.pid} {os.fstat(self.pidfd).st_ino} server"
        end = time.monotonic() + RECORD_WAIT_S

        def recorded() -> bool:
            try:
                return line in owned.read_text(encoding="utf-8").splitlines()
            except FileNotFoundError:
                return False
        while not recorded():
            # an exit read after the record's last read: one that recorded itself and then exited (a server
            # that dies at once) is the wait's to report, not a refusal here
            if (self.exited(0.005) and not recorded()) or time.monotonic() > end:
                with contextlib.suppress(ProcessLookupError):
                    signal.pidfd_send_signal(self.pidfd, signal.SIGKILL)
                self.proc.wait(timeout=15)
                raise RuntimeError(f"the server {self.proc.pid} did not record itself in {owned}")

    def exited(self, timeout: float = 0.0) -> bool:
        """Whether the server has exited, read from the pidfd this probe holds (waiting up to `timeout`
        s), without reaping it: its pid stays its own until the stop."""
        if self.pidfd < 0:
            return self.proc.poll() is not None
        p = select.poll()
        p.register(self.pidfd, select.POLLIN)
        return bool(p.poll(max(0, int(timeout * 1000))))

    hook = None  # tests: called inside the masked stop, before the wait
    result = None  # the stop's outcome, kept even when a held-back signal arrives as the stop ends

    def stop(self, timeout: float | None = None) -> dict:
        """TERM, then KILL after `timeout`, through the pidfd; INT, TERM, HUP and PIPE held back
        throughout, so a second ^C cannot skip the KILL or close the pidfd early."""
        timeout = STOP_TIMEOUT if timeout is None else timeout
        with masked():
            return self._stop(timeout)

    def _stop(self, timeout: float) -> dict:
        out = {"signal": None, "returncode": None}
        try:
            if self.hook is not None:
                self.hook()
            if self.pidfd < 0 and self.proc.poll() is None:
                # a stop that ended early closed it; the child is unreaped, so its pid is still its own
                self.pidfd = os.pidfd_open(self.proc.pid)
            if self.proc.poll() is None:
                signal.pidfd_send_signal(self.pidfd, signal.SIGTERM)
                out["signal"] = "SIGTERM"
                try:
                    self.proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    signal.pidfd_send_signal(self.pidfd, signal.SIGKILL)
                    out["signal"] = "SIGKILL"
                    self.proc.wait(timeout=15)
            out["returncode"] = self.proc.returncode
            self.result = out
        finally:
            if self.pidfd >= 0:
                with contextlib.suppress(OSError):
                    os.close(self.pidfd)
                self.pidfd = -1
            self._log.close()
        return out


def props_raw(port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10) as r:
            return json.loads(r.read().decode())
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


# ------------------------------------------------------------------------- the log

SAMPLER = re.compile(r"top_k = (-?\d+), top_p = ([-\d.]+), min_p = ([-\d.]+),.*?temp = ([-\d.]+)")
ACCEPTED = re.compile(r"accepted\s+\d+/\s*\d+ draft tokens(?P<r> \(restore checkpoint\))?")
CHECKPOINT_CLASSES = (("enabled", re.compile(r"context checkpoints enabled")),
                      ("created", re.compile(r"created context checkpoint")),
                      ("erasing", re.compile(r"eras(?:ing|ed)(?: old| invalidated)? context checkpoint")),
                      ("superseding", re.compile(r"superseding context checkpoint")),
                      ("restored", re.compile(r"restored context checkpoint \(")))
LAUNCH = re.compile(r"sampler params:")
DEGRADE = re.compile(r"Drafts may degrade")


def checkpoint_classes(text: str) -> list[dict]:
    """The context checkpoint lines by class, in segments: the first before any request (the
    startup's), then one a request, each from its `sampler params` line to the next. Only
    "restored" shows a prefix reused through a checkpoint."""
    cuts = [m.start() for m in LAUNCH.finditer(text)]
    segs = [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]
    return [{k: len(rx.findall(sg)) for k, rx in CHECKPOINT_CLASSES} for sg in segs]


def segment_counts(text: str, rx) -> list[int]:
    cuts = [m.start() for m in LAUNCH.finditer(text)]
    return [len(rx.findall(text[a:b])) for a, b in zip([0] + cuts, cuts + [len(text)])]


def log_facts(text: str) -> dict:
    """Per server: each request's logged sampling parameters, in order; the plain and the
    restore `accepted` lines; the context checkpoint lines by class and segment."""
    sp = [{"top_k": int(m[1]), "top_p": float(m[2]), "min_p": float(m[3]), "temp": float(m[4])}
          for m in SAMPLER.finditer(text)]
    plain = restore = 0
    for m in ACCEPTED.finditer(text):
        if m["r"]:
            restore += 1
        else:
            plain += 1
    return {"sampler_params": sp, "accepted_lines": plain, "restore_lines": restore,
            "checkpoints": checkpoint_classes(text), "degrade": segment_counts(text, DEGRADE)}


def registered(typ: str) -> dict:
    """The sampling a request of this type must run with: the file's defaults at 1.0, or
    temperature 0 (whose other samplers do not act)."""
    return dict(T1) if TYPES[typ][2] == "t1" else {"temperature": 0.0}


def param_mismatch(body: dict, logged: dict | None) -> list[str]:
    """What the server logged against `body`, the registered sampling (`registered`):
    temperature, and at a temperature above 0 top_k, top_p and min_p. An absent line is a
    mismatch. A request sent with other values is caught because its server logs them."""
    if logged is None:
        return ["no sampler params line"]
    bad = []
    if abs(logged["temp"] - float(body["temperature"])) > 5e-4:
        bad.append(f"temp {logged['temp']} for {body['temperature']}")
    if float(body["temperature"]) > 0:
        if logged["top_k"] != int(body.get("top_k", -1)):
            bad.append(f"top_k {logged['top_k']} for {body.get('top_k')}")
        for k in ("top_p", "min_p"):
            if abs(logged[k] - float(body.get(k, -1))) > 5e-4:
                bad.append(f"{k} {logged[k]} for {body.get(k)}")
    return bad


# ------------------------------------------------------------------------- statistics

def _gammainc_lower(a: float, x: float) -> float:
    """The regularized lower incomplete gamma P(a, x)."""
    if x <= 0:
        return 0.0
    if x < a + 1:
        term = s = 1.0 / a
        n = a
        for _ in range(10000):
            n += 1
            term *= x / n
            s += term
            if abs(term) < abs(s) * 1e-15:
                break
        return s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    b, c, d = x + 1 - a, 1e300, 1 / (x + 1 - a)
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return 1.0 - math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_cdf(x: float, k: int) -> float:
    return _gammainc_lower(k / 2, x / 2)


def chi2_ppf(p: float, k: int) -> float:
    """The value with a share p of the chi-square distribution with k degrees of freedom
    below it, by bisection."""
    lo, hi = 0.0, 10.0 * k + 100
    for _ in range(200):
        mid = (lo + hi) / 2
        if chi2_cdf(mid, k) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1e-300 if abs(d) < 1e-300 else d
    d = 1 / d
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1e-300 if abs(d) < 1e-300 else d
        c = 1 + aa / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1e-300 if abs(d) < 1e-300 else d
        c = 1 + aa / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1 - bt * _betacf(b, a, 1 - x) / b


def t_cdf(t: float, df: float) -> float:
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2, 0.5, x)
    return 1 - tail if t > 0 else tail


def t_ppf(p: float, df: float) -> float:
    lo, hi = -1000.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sigma2_ucl(s2: float, df: int) -> float:
    """The upper (1 - alpha) limit of a variance with df degrees of freedom: df s2 over the
    LOWER alpha quantile of the chi-square distribution (about 10.117 at 19 df, so about
    1.878 s2). The upper-tail value would give a lower limit."""
    q_lo = chi2_ppf(CHI2_ALPHA, df)
    u = df * s2 / q_lo
    if s2 > 0 and not u > s2:
        raise AssertionError("an upper confidence limit at or below the estimate")
    return u


def within_seed_var(d: dict[int, list[float]]) -> float:
    """The mean over seeds of each seed's between-prompt variance of d (n - 1)."""
    return statistics.fmean(statistics.variance(v) for v in d.values())


def between_seed_var(d: dict[int, list[float]]) -> float | None:
    seeds = list(d)
    if len(seeds) < 2:
        return None
    n = len(d[seeds[0]])
    return statistics.fmean(statistics.variance([d[s][p] for s in seeds]) for p in range(n))


def boot_ucl(d: dict[int, list[float]], n: int = BOOT_N, seed: int = BOOT_SEED) -> float:
    """The 95th percentile of the within-seed variance over n resamples of the prompts with
    replacement, the seeds kept together per prompt."""
    rng = random.Random(seed)
    k = len(next(iter(d.values())))
    vals = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        vals.append(within_seed_var({s: [v[i] for i in idx] for s, v in d.items()}))
    vals.sort()
    return vals[math.ceil(0.95 * n) - 1]


def aa_interval(d: list[float], level: float = AA_LEVEL) -> tuple[float, float, float]:
    """The ratio and its two-sided interval from per-prompt log ratios, t with n - 1 df."""
    n = len(d)
    m = statistics.fmean(d)
    se = statistics.stdev(d) / math.sqrt(n)
    t = t_ppf(1 - (1 - level) / 2, n - 1)
    return math.exp(m), math.exp(m - t * se), math.exp(m + t * se)


def contains_one(lo: float, hi: float) -> bool:
    """A closed interval: its ends count."""
    return lo <= 1.0 <= hi


# ------------------------------------------------------------------------- the checks

def stream_facts(row: dict) -> dict:
    """What analysis/i_report.py's `row_problem` reads of a streamed request, kept with its row."""
    s = row.get("stream") if isinstance(row.get("stream"), dict) else {}
    final = (s.get("closing") or {}).get("timings")
    steps = s.get("steps")
    return {"streamed": row.get("streamed"), "stream_answered": s.get("answered"),
            "stream_problems": list(s.get("problems") or []), "stream_error": s.get("error"),
            "final_timings_match": bool(s) and row.get("timings") == final,
            "steps_end_at_final": bool(isinstance(steps, list) and steps and isinstance(final, dict)
                                       and list(steps[-1][:2]) == [final.get("predicted_n"), final.get("predicted_ms")])}


def row_problem(r: dict) -> str | None:
    """Why an answered request does not count, as analysis/h_report.py's and i_report.py's
    `row_problem` decide it for a streamed arm, or None."""
    if r.get("degrade_lines") is None:
        return "its part of the server log was not read"
    if r["degrade_lines"] > 0:
        return "a `Drafts may degrade` line inside it"
    if not ((r.get("predicted_n") or 0) > 0 and (r.get("predicted_ms") or 0) > 0):
        return "a request with no tokens or no decode time"
    if r.get("streamed") is not True:
        return "a request that was not streamed"
    if not r.get("stream_answered"):
        return f"its stream was not answered ({r.get('stream_error')})"
    if r.get("stream_problems"):
        return f"its stream breaks the registration's rules: {r['stream_problems'][0]}"
    if not r.get("final_timings_match"):
        return "its final timings are not its stream's"
    if not r.get("steps_end_at_final"):
        return "its steps do not end at its final timings"
    return None


def _text(rows: list[dict], server_id: str, tag: str) -> str | None:
    got = [r for r in rows if r["server"] == server_id and r["tag"] == tag and r["role"] != "warmup"
           and r.get("error") is None]
    return got[-1]["text_sha256"] if got else None


def rate(r: dict) -> float | None:
    """tok/s over the decode, or None where the record holds no decode time."""
    if not r.get("predicted_ms") or not r.get("predicted_n"):
        return None
    return 1000.0 * r["predicted_n"] / r["predicted_ms"]


def counted(r: dict) -> bool:
    """The run's rules for a request: no row problem (its stream and its part of the log), and
    Phase N's 32-token and ending rule, at least 32 tokens, ended by length or stop."""
    return (r.get("error") is None and r.get("row_problem", "not checked") is None and (r.get("predicted_n") or 0) >= 32
            and r.get("finish_reason") in ("length", "stop") and rate(r) is not None)


def props_ok(srv: dict) -> bool:
    """The server's defaults, read from /props, are the registered sampling at 1.0 (memo,
    section 5): what a request that names none would run with."""
    p = ((srv.get("props") or {}).get("default_generation_settings") or {}).get("params") or {}
    try:
        return (abs(float(p["temperature"]) - T1["temperature"]) < 5e-4 and int(p["top_k"]) == T1["top_k"]
                and abs(float(p["top_p"]) - T1["top_p"]) < 5e-4 and abs(float(p["min_p"]) - T1["min_p"]) < 5e-4)
    except (KeyError, TypeError, ValueError):
        return False


def sampling_ok(rows: list[dict], servers: list[dict], part: str) -> dict:
    """Every request of the part ran with the registered sampling (its `-lv 4` line), and every
    server's /props gives the file's defaults."""
    rs = [r for r in rows if r["part"] == part and r.get("error") is None]
    sv = [s for s in servers if s["part"] == part]
    bad = [f"{r['server']}#{r['index']}" for r in rs if r.get("param_mismatch")]
    props = [s["id"] for s in sv if not props_ok(s)]
    return {"requests_mismatched": bad, "props_mismatched": props, "ok": bool(rs) and not bad and not props}


def check_a(rows: list[dict], servers: list[dict]) -> dict:
    sv = {s["id"]: s for s in servers if s["part"] == "A"}
    out: dict = {}
    mtp = [sv[k] for k in ("A-n2", "A-n3p") if k in sv]
    out["kp_detector_live"] = bool(mtp) and all(s["log"]["accepted_lines"] > 0 for s in mtp)
    b = sv.get("A-base")
    out["kn_baseline_silent"] = b is not None and b["log"]["accepted_lines"] == 0 and b["log"]["restore_lines"] == 0
    out["reading_restore_lines"] = {s["id"]: s["log"]["restore_lines"] for s in mtp}
    a_rows = [r for r in rows if r["part"] == "A" and r.get("error") is None]
    kp = [r for r in a_rows if r["role"] == "param_kp"]
    out["kp_param_caught"] = bool(kp) and all(r["param_mismatch"] for r in kp)
    rest = [r for r in a_rows if r["role"] != "param_kp"]
    out["kn_params_match"] = bool(rest) and all(not r["param_mismatch"] for r in rest)
    out["props_mismatched"] = [s["id"] for s in sv.values() if not props_ok(s)]
    out["ok"] = (all(out[k] for k in ("kp_detector_live", "kn_baseline_silent", "kp_param_caught", "kn_params_match"))
                 and not out["props_mismatched"])
    return out


def check_b(rows: list[dict], servers: list[dict]) -> dict:
    sv = [s for s in servers if s["part"] == "B"]
    out: dict = {"kn_same_predecessor": {}, "kp_cold_warm": {}, "readings": {}}
    kn_ok = True
    for typ in ("n2", "n2p", "n2t0"):
        for s in [x for x in sv if x["type"] == typ and x.get("cond") == "same_a"]:
            ti = s["target"]
            other = s["id"].replace("B2a-", "B2b-")
            pred = [r["tag"] for r in s["requests"] if r["role"] == "predecessor"][0]
            same = all(_text(rows, s["id"], t) is not None and _text(rows, s["id"], t) == _text(rows, other, t)
                       for t in (pred, ti))
            out["kn_same_predecessor"][s["id"]] = same
            kn_ok &= same
            b2 = _text(rows, s["id"], ti)
            cold = _text(rows, f"B1-{typ}-{ti}", ti)
            diff = _text(rows, f"B3-{typ}-{ti}", ti)
            order = _text(rows, f"B4-{typ}", ti)
            order_pred = _text(rows, f"B4-{typ}", pred)
            out["readings"][f"{typ}/{ti}"] = {
                "cold_equals_warm": None if cold is None or b2 is None else cold == b2,
                "different_predecessor_equals_same": None if diff is None or b2 is None else diff == b2,
                "file_order_equals_warmup_then_predecessor": None if order is None or b2 is None else order == b2,
                "file_order_predecessor_equals": (None if order_pred is None or _text(rows, s["id"], pred) is None
                                                  else order_pred == _text(rows, s["id"], pred))}
    cw = []
    for s in [x for x in sv if x.get("cond") == "kp_cold"]:
        a, b = _text(rows, s["id"], s["target"]), _text(rows, f"BK-warm-{s['target']}", s["target"])
        d = None if a is None or b is None else a != b
        out["kp_cold_warm"][s["target"]] = d
        cw.append(d)
    out["kn_ok"] = kn_ok and bool(out["kn_same_predecessor"])
    out["kp_ok"] = any(x is True for x in cw)
    out["informative"] = out["kp_ok"]
    out["sampling"] = sampling_ok(rows, servers, "B")
    out["ok"] = out["kn_ok"] and out["sampling"]["ok"]
    return out


def _c_rows(rows: list[dict], typ: str, seed: int) -> dict[str, dict]:
    return {r["tag"]: r for r in rows if r["server"] == f"C-{typ}-s{seed}" and r["role"] == "measured"}


def part_c_d(rows: list[dict], a: str, ref: str, seeds) -> dict[int, list[float]] | None:
    """Per seed, the per-prompt log ratio of arm a's rate to ref's, over the prompts counted
    (N's 32-token and ending rule) in both arms under every seed, aligned by prompt."""
    xa = {s: _c_rows(rows, a, s) for s in seeds}
    xr = {s: _c_rows(rows, ref, s) for s in seeds}
    if not seeds or any(not xa[s] or not xr[s] for s in seeds):
        return None
    tags = set.intersection(*[{t for t, r in xa[s].items() if counted(r)} & {t for t, r in xr[s].items() if counted(r)}
                              for s in seeds])
    if len(tags) < 2:
        return None
    order = sorted(tags)
    return {s: [math.log(rate(xa[s][t]) / rate(xr[s][t])) for t in order] for s in seeds}


def var_block(d: dict[int, list[float]]) -> dict:
    n = len(next(iter(d.values())))
    s2 = within_seed_var(d)
    return {"n_prompts": n, "seeds": list(d), "mean_log_ratio": statistics.fmean(x for v in d.values() for x in v),
            "within_seed_var": s2, "between_seed_var": between_seed_var(d),
            "ucl_chi2": sigma2_ucl(s2, n - 1) if s2 > 0 else 0.0, "chi2_lower_quantile": chi2_ppf(CHI2_ALPHA, n - 1),
            "ucl_bootstrap": boot_ucl(d),
            "se_probe": statistics.stdev([statistics.fmean(d[s][p] for s in d) for p in range(n)]) / math.sqrt(n)}


C_PAIRS = {"n2/base": ("n2", "base", (42, 43, 44)), "n2p/base": ("n2p", "base", (42, 43, 44)),
           "n1/base": ("n1", "base", (42,)), "n3/base": ("n3", "base", (42,)), "n3p/base": ("n3p", "base", (42,)),
           # family R's four against depth 2 greedy, and D's
           "n1/n2": ("n1", "n2", (42,)), "n3/n2": ("n3", "n2", (42,)), "n2p/n2": ("n2p", "n2", (42, 43, 44)),
           "n3p/n2": ("n3p", "n2", (42,)), "n3p/n3": ("n3p", "n3", (42,))}


def check_c(rows: list[dict], n_ref_decode: dict | None = None, servers: list[dict] | None = None) -> dict:
    out: dict = {"variance": {}, "kp_seeds_differ": {}, "types": {}}
    x43, x42 = _c_rows(rows, "base", 43), _c_rows(rows, "base", 42)
    tags = sorted(t for t in x42 if t in x43 and counted(x42[t]) and counted(x43[t]))
    if len(tags) >= 2:
        d = [math.log(rate(x43[t]) / rate(x42[t])) for t in tags]
        ratio, lo, hi = aa_interval(d)
        out["kn_aa"] = {"ratio": ratio, "lo": lo, "hi": hi, "level": AA_LEVEL, "n": len(tags),
                        "holds": contains_one(lo, hi), **{k: v for k, v in var_block({43: d}).items()
                                                          if k in ("within_seed_var", "ucl_chi2", "ucl_bootstrap")}}
    else:
        out["kn_aa"] = {"holds": False, "n": len(tags), "why": "not judged: too few prompts"}
    for typ in ("base", "n2", "n2p"):
        by_tag: dict[str, set] = {}
        for s in (42, 43, 44):
            for r in _c_rows(rows, typ, s).values():
                if r.get("error") is None:
                    by_tag.setdefault(r["tag"], set()).add(r["text_sha256"])
        out["kp_seeds_differ"][typ] = any(len(v) > 1 for v in by_tag.values())
    for name, (a, ref, seeds) in C_PAIRS.items():
        d = part_c_d(rows, a, ref, seeds)
        out["variance"][name] = None if d is None else var_block(d)
    for typ in ("base", "n1", "n2", "n3", "n2p", "n3p"):
        rs = [r for r in rows if r["part"] == "C" and r["type"] == typ and r["role"] == "measured" and counted(r)]
        if not rs:
            continue
        dn = sum(r.get("draft_n") or 0 for r in rs)
        per: dict[str, list[float]] = {}
        for r in rs:
            per.setdefault(r["tag"], []).append(r["predicted_ms"])
        t = {"requests": len(rs), "mean_predicted_n": statistics.fmean(r["predicted_n"] for r in rs),
             "mean_rate": statistics.fmean(rate(r) for r in rs),
             "acceptance": (sum(r.get("draft_n_accepted") or 0 for r in rs) / dn) if dn else None,
             "decode_ms_sum": sum(statistics.fmean(v) for v in per.values())}
        if n_ref_decode is not None:
            ref = n_ref_decode[N_REF[typ]]
            t["rho"] = t["decode_ms_sum"] / sum(ref[k] for k in per)
        out["types"][typ] = t
    out["kp_ok"] = all(out["kp_seeds_differ"].values())
    out["sampling"] = sampling_ok(rows, servers or [], "C") if servers is not None else None
    out["ok"] = out["kn_aa"]["holds"] and out["kp_ok"] and (out["sampling"] is None or out["sampling"]["ok"])
    return out


def check_d(rows: list[dict], servers: list[dict]) -> dict:
    out: dict = {"kn_reproducible": {}}
    for typ in ("base", "base_s43", "n1", "n2", "n3", "n2p", "n3p"):
        a, b = f"D-{typ}-a", f"D-{typ}-b"
        tags = [r["tag"] for r in next((s for s in servers if s["id"] == a), {"requests": []})["requests"]
                if r["role"] == "measured"]
        out["kn_reproducible"][typ] = bool(tags) and all(
            _text(rows, a, t) is not None and _text(rows, a, t) == _text(rows, b, t) for t in tags)
    kp_tags = [r["tag"] for r in next((s for s in servers if s["id"] == "D-n2p-s43"), {"requests": []})["requests"]
               if r["role"] == "measured"]
    out["kp_seed_differs"] = any(_text(rows, "D-n2p-s43", t) is not None and _text(rows, "D-n2p-a", t) is not None
                                 and _text(rows, "D-n2p-s43", t) != _text(rows, "D-n2p-a", t) for t in kp_tags)
    out["sampling"] = sampling_ok(rows, servers, "D")
    out["ok"] = all(out["kn_reproducible"].values()) and out["kp_seed_differs"] and out["sampling"]["ok"]
    return out


def check_e(rows: list[dict], n2_texts: dict[str, str | None], base_texts: dict[str, str | None],
            expected: int = 10) -> dict:
    """Arm 8's pipeline: every one of its prompts present and equal to Phase N's depth-2 text
    (known negative), and the same comparison against N's baseline texts reports a difference
    (known positive)."""
    def sha(t: str) -> str:
        return hashlib.sha256(t.encode("utf-8")).hexdigest()
    got = {r["tag"]: r["text_sha256"] for r in rows if r["server"] == "E-n2t0" and r["role"] == "measured"
           and r.get("error") is None}
    eq, ne, nj = [], [], []
    for t, h in got.items():
        if n2_texts.get(t) is None:
            nj.append(t)
        elif sha(n2_texts[t]) == h:
            eq.append(t)
        else:
            ne.append(t)
    kp = [t for t, h in got.items() if base_texts.get(t) is not None and sha(base_texts[t]) != h]
    kn = len(got) == expected and not ne and bool(eq)
    return {"equal_to_n": eq, "differ_from_n": ne, "not_judged": nj, "differ_from_n_baseline": kp,
            "present": len(got), "kn_ok": kn, "kp_ok": bool(kp), "ok": kn and bool(kp)}


def check_f(rows: list[dict], servers: list[dict]) -> dict:
    """Prompt-cache reuse: per request, the restored checkpoints (the only class that shows
    reuse) and the reused tokens; the --no-cache-prompt server must show neither."""
    out: dict = {"readings": {}}
    for s in [x for x in servers if x["part"] == "F"]:
        rs = [r for r in rows if r["server"] == s["id"]]
        # a request that failed before its launch line leaves the segments one short: none is read then
        seg = s["log"]["checkpoints"] if s["log"].get("segments_aligned") else []
        out["readings"][s["id"]] = {
            "layout": s.get("layout"), "kn": bool(s.get("kn")), "startup": seg[0] if seg else None,
            "requests": [{"tag": r["tag"], "role": r["role"], "cache_n": r.get("cache_n"), "prompt_n": r.get("prompt_n"),
                          "checkpoints": seg[r["index"] + 1] if r["index"] + 1 < len(seg) else None,
                          "error": r.get("error")} for r in rs]}
    kn = [q for v in out["readings"].values() if v["kn"] for q in v["requests"] if q["role"] == "measured"]
    out["kn_no_reuse"] = bool(kn) and all(q["error"] is None and q["cache_n"] == 0 and q["checkpoints"] is not None
                                          and q["checkpoints"]["restored"] == 0 for q in kn)
    l1 = [v for v in out["readings"].values() if v["layout"] == 1 and not v["kn"]]
    seen = any(q["checkpoints"] and q["checkpoints"]["restored"] > 0 for v in l1 for q in v["requests"][-1:])
    out["reading_layout1"] = "reuse seen" if seen else "no reuse seen; the detector is not shown live"
    out["layout1"] = [{"server": k, "restored_lines": [(q["checkpoints"] or {}).get("restored") for q in v["requests"]],
                       "cache_n": [q["cache_n"] for q in v["requests"]]}
                      for k, v in out["readings"].items() if v["layout"] == 1 and not v["kn"]]
    out["ok"] = out["kn_no_reuse"]
    return out


def attach_params(rows: list[dict], servers: list[dict]) -> None:
    """Each request's logged sampling and its check, from its server's record."""
    by = {s["id"]: {p["index"]: p for p in s.get("params", [])} for s in servers}
    for r in rows:
        p = by.get(r["server"], {}).get(r["index"])
        r["logged_params"] = p["logged"] if p else None
        r["param_mismatch"] = p["mismatch"] if p else ["no record of its server"]
        r["degrade_lines"] = p.get("degrade_lines") if p else None
        r["row_problem"] = p.get("row_problem") if p else "no record of its server"


def summarize(rows: list[dict], servers: list[dict], *, n_ref_decode=None, n2_texts=None, base_texts=None) -> dict:
    attach_params(rows, servers)
    parts = {s["part"] for s in servers}
    out: dict = {}
    if "A" in parts:
        out["A"] = check_a(rows, servers)
    if "B" in parts:
        out["B"] = check_b(rows, servers)
    if "C" in parts:
        out["C"] = check_c(rows, n_ref_decode, servers)
    if "D" in parts:
        out["D"] = check_d(rows, servers)
    if "E" in parts and n2_texts is not None:
        out["E"] = check_e(rows, n2_texts, base_texts or {})
    if "F" in parts:
        out["F"] = check_f(rows, servers)
    out["crashes"] = [s["id"] for s in servers if s.get("crashed")]
    return out


# ------------------------------------------------------------------------- the gates

def sh(cmd: list[str], timeout: float = OBS_TIMEOUT, stdout_only: bool = False) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
        return p.returncode, (p.stdout if stdout_only else p.stdout + p.stderr)
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout} s"


def git_state(run=sh) -> dict:
    rc, head = run(["git", "rev-parse", "HEAD"])
    rc2, stat = run(["git", "status", "--porcelain", "--untracked-files=no"])
    if rc or rc2:
        raise Refused(f"git could not be read: {head} {stat}")
    return {"head": head.strip(), "tracked_changes": stat.strip()}


def preflight_path(head: str) -> Path:
    return PROBE_DIR / f"preflight_{head}.txt"


def check_preflight(head: str) -> Path:
    """The serial suite's record for this commit, written by `preflight`, ending OK."""
    p = preflight_path(head)
    if not p.exists():
        raise Refused(f"no serial preflight for {head}: run `python3 bench/q_probe.py preflight` first")
    lines = p.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != f"commit {head}":
        raise Refused(f"{p} is not this commit's preflight")
    if "mode serial" not in lines[1:3]:
        raise Refused(f"{p} is not a serial run")
    tail = [x for x in lines if x.strip()]
    if "exit 0" not in lines[1:4] or not tail or (tail[-1].strip() != "OK" and not tail[-1].startswith("OK (")):
        raise Refused(f"the serial preflight for {head} did not pass: {tail[-1] if tail else 'empty'}")
    return p


def take_locks(locks=None) -> list[Path]:
    locks = lock_paths() if locks is None else locks
    taken = []
    for lk in locks:
        try:
            fd = os.open(lk, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            for t in taken:
                t.unlink(missing_ok=True)
            raise Refused(f"lock {lk} is held: {lk.read_text(errors='replace').strip()}")
        except OSError as e:
            for t in taken:
                t.unlink(missing_ok=True)
            raise Refused(f"lock {lk} cannot be taken: {e}")
        with os.fdopen(fd, "w") as f:
            f.write(f"pid={os.getpid()} phase Q probe since {datetime.now().isoformat()}\n")
        taken.append(lk)
    return taken


class Clocks:
    """bench/run_d.sh's offsets, set to 0 after the booted state is confirmed and put back
    on every exit, three tries; OFFSETS_NOT_RESTORED in the probe's directory otherwise."""

    def __init__(self, out: Path, run=sh):
        self.out, self.run, self.set_done, self.zeroed = out, run, False, None
        self.record: list[str] = []

    def note(self, s: str) -> None:
        self.record.append(f"{datetime.now().isoformat()} {s}")

    def offsets_now(self) -> str:
        # stdout alone, as bench/run_d.sh's offsets_now reads it: a warning on stderr is not an offset
        rc, o = self.run(["sudo", "-n", "env", "DISPLAY=:0", "nvidia-settings", "-t", "-q", NVS_CORE, "-q", NVS_MEM],
                         stdout_only=True)
        vals = [x for x in o.splitlines() if re.fullmatch(r"-?\d+", x.strip())][:2]
        return " ".join(v.strip() for v in vals) if rc == 0 else ""

    def set_offsets(self, core: int, mem: int) -> tuple[int, str]:
        return self.run(["sudo", "-n", "env", "DISPLAY=:0", "nvidia-settings", "-c", ":0",
                         "-a", f"{NVS_CORE}={core}", "-a", f"{NVS_MEM}={mem}"])

    def expect(self, args: list[str], name: str) -> None:
        rc, o = self.run(["bash", "bench/gpu_state.sh", *args])
        (self.out / name).write_text(o)
        if rc:
            raise Refused(f"bench/gpu_state.sh {' '.join(args)}: {o.strip()}")

    def zero(self) -> str:
        self.expect(["--expect", "--limit", str(LIMIT_W)], "gpu_state.txt")
        now = self.offsets_now()
        if now != f"{BOOT_CORE} {BOOT_MEM}":
            raise Refused(f"the offsets read '{now}', not '{BOOT_CORE} {BOOT_MEM}'; nothing was changed")
        self.set_done = True
        rc, o = self.set_offsets(0, 0)
        now = self.offsets_now()
        self.note(f"zeroed: exit {rc}, read back '{now}'")
        if rc or now != "0 0":
            raise Refused(f"the offsets read back '{now}' after the set (exit {rc}): {o.strip()}")
        rc, o = self.run(["nvidia-smi", "--query-gpu=clocks.max.graphics,clocks.max.memory",
                          "--format=csv,noheader,nounits"])
        m = re.match(r"\s*(\d{3,5}),\s*(\d{3,5})", o or "")
        if rc or not m or int(m[1]) > BOOT_GMAX or int(m[2]) > BOOT_MMAX:
            raise Refused(f"the maximum clocks with the offsets at 0 are not readable or above the booted: {o.strip()}")
        self.zeroed = f"{m[1]},{m[2]}"
        self.note(f"maximum clocks with the offsets at 0: {self.zeroed}")
        self.expect_zeroed("gpu_state_zeroed.txt")
        return self.zeroed

    def expect_zeroed(self, name: str) -> None:
        self.expect(["--expect-zeroed", self.zeroed, "--limit", str(LIMIT_W)], name)

    def restore(self) -> bool:
        if not self.set_done:
            return True
        ok = False
        for i in range(3):
            rc, o = self.set_offsets(BOOT_CORE, BOOT_MEM)
            now = self.offsets_now()
            self.note(f"restore attempt {i + 1}: exit {rc}, read back '{now}'")
            if rc == 0 and now == f"{BOOT_CORE} {BOOT_MEM}":
                ok = True
                break
            time.sleep(2)
        if ok:
            rc, o = self.run(["bash", "bench/gpu_state.sh", "--expect", "--limit", str(LIMIT_W)])
            (self.out / "gpu_state_after_restore.txt").write_text(o)
            ok = rc == 0
        if not ok:
            (self.out / "OFFSETS_NOT_RESTORED").write_text(
                "the clock offsets were not restored; run by hand:\n  sudo env DISPLAY=:0 nvidia-settings -c :0 "
                f"-a '{NVS_CORE}={BOOT_CORE}' -a '{NVS_MEM}={BOOT_MEM}' && bash bench/gpu_state.sh --expect --limit 420\n")
        else:
            self.set_done = False
        (self.out / "offsets.txt").write_text("\n".join(self.record) + "\n")
        return ok


def gates(env: dict[str, str], rr, run=sh) -> dict:
    """Everything that must hold before a server starts, but the clocks (Clocks)."""
    g = git_state(run)
    if g["tracked_changes"]:
        raise Refused(f"tracked files are modified: {g['tracked_changes']}")
    pre = check_preflight(g["head"])
    rc, o = run([sys.executable, "bench/quiet_host.py", "--driver", str(os.getpid())])
    if rc:
        raise Refused(f"the host is not quiet: {o.strip()}")
    if not rr.port_is_free(rr.PORT):
        raise Refused(f"port {rr.PORT} has a listener")
    rc, o = run(["sudo", "-n", "journalctl", "-k", "--no-pager", "-o", "short-iso", "--since", f"@{int(time.time())}"])
    if rc:
        raise Refused(f"the kernel log cannot be read: {o.strip()}")
    rc, ver = run([env["LLAMA_SERVER_BIN"], "--version"])
    rc2, vc = run([sys.executable, "bench/n_builds.py", "get", "version_commit"])
    if rc2 or f"commit {vc.strip()}" not in ver:
        raise Refused(f"llama-server is not the record's commit {vc.strip()}: {ver.strip()}")
    rc, o = run([sys.executable, "bench/n_builds.py", "check-files"], timeout=600)
    if rc:
        raise Refused(f"the build is not its record's: {o.strip()[-400:]}")
    rc, reg = run([sys.executable, "bench/n_builds.py", "registered"])
    if rc or len(reg.split()) != 2:
        raise Refused(f"bench/n_builds.py registered: {reg.strip()}")
    rc, files = run([sys.executable, "bench/n_plan.py", "files"])
    fx = {ln.split()[0]: ln.split()[1:] for ln in files.splitlines() if ln.strip()}
    if rc or "qwen4" not in fx or "qwen4-second" not in fx:
        raise Refused(f"bench/n_plan.py files: {files.strip()}")
    target = Path(env["MODEL_TARGET"])
    if not str(target).endswith(fx["qwen4"][0]):
        raise Refused(f"MODEL_TARGET {target} is not Phase N's {fx['qwen4'][0]}")
    second = target.with_name(Path(fx["qwen4-second"][0]).name)
    ok = (target.parent / (target.name + ".sha256ok"))
    if not ok.exists() or ok.read_text().split()[0] != fx["qwen4"][1]:
        raise Refused(f"{target} has no check file from bench/fetch_mtp1207.py matching {fx['qwen4'][1]}")
    rc, mm = run([sys.executable, "bench/m_models.py", "--file", str(target), fx["qwen4"][1], fx["qwen4"][2],
                  "--file", str(second), fx["qwen4-second"][1], fx["qwen4-second"][2]], timeout=3600)
    if rc:
        raise Refused(f"the model files are not the registered ones: {mm.strip()[-400:]}")
    return {"git": g, "preflight": str(pre.relative_to(ROOT)), "preflight_sha256": sha256_file(pre),
            "server_version": ver.strip(), "version_commit": vc.strip(), "build_record_sha256": reg.split()[0],
            "build_tree": reg.split()[1], "files": fx, "m_models": mm.strip()}


# ------------------------------------------------------------------------- running

def run_request(rr, body: dict, timeout: float) -> dict:
    try:
        row = rr.chat_stream(body, timeout)
        return {"row": row, "error": None}
    except TimeoutError as e:
        return {"row": None, "error": f"hang: {e}"}
    except rr.StreamBroken as e:
        return {"row": e.partial, "error": f"stream broken: {e}"}
    except Exception as e:  # noqa: BLE001
        return {"row": None, "error": f"{type(e).__name__}: {e}"}


def wait_ready(rr, srv: Server, timeout: float | None = None) -> float:
    """Until /health answers, the server exits, or `timeout`: the runner's `wait_health` on the probe's
    own server, liveness first and read from the probe's pidfd, the wait between two reads the pidfd's
    own (an exit ends it at once). The runner's wait reads a pidfd only a server it started itself
    carries (bench/retest_runner.py `own_spawn`), so the probe does not call it."""
    timeout = READY_TIMEOUT if timeout is None else timeout
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{rr.PORT}/health"
    while time.perf_counter() - t0 < timeout:
        if srv.exited():
            break
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:  # noqa: BLE001
            pass
        if srv.exited(0.5):
            break
    else:
        raise RuntimeError(f"llama-server not ready after {timeout}s")
    raise RuntimeError(f"llama-server exited after {time.perf_counter() - t0:.1f}s without becoming healthy")


def server_gone(proc: subprocess.Popen, wait_s: float = EXIT_WAIT_S) -> bool:
    """After a failed request: whether its server exits within a bounded wait, as the runner's
    `stream_server_gone` decides it (a crashing server closes the connection as it dies)."""
    try:
        proc.wait(timeout=wait_s)
        return True
    except subprocess.TimeoutExpired:
        return False


class Records:
    """requests.jsonl and servers.jsonl, one line a request or a server as it ends, flushed and
    synced: whatever stops the probe, what ran before is on disk."""

    def __init__(self, out: Path):
        self.req = (out / "requests.jsonl").open("a", encoding="utf-8")
        self.srv = (out / "servers.jsonl").open("a", encoding="utf-8")

    @staticmethod
    def _w(f, obj) -> None:
        f.write(json.dumps(obj, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())

    def request(self, row: dict) -> None:
        self._w(self.req, row)

    def server(self, rec: dict) -> None:
        self._w(self.srv, rec)

    def close(self) -> None:
        for f in (self.req, self.srv):
            with contextlib.suppress(OSError):
                f.close()


def execute(pl: list[dict], rr, env: dict[str, str], out: Path, ps: dict[str, dict], doc: dict | None,
            timeout: float, settle=None, records: Records | None = None, state: dict | None = None,
            card_gate=None, hooks: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Each server of the plan in order: start, wait, its requests in order, stop. A failed
    request ends its server's requests; whether the server crashed is decided by a bounded wait,
    and after a crash the card's state is checked (`card_gate`) before the next server. Each
    request and each server is recorded as it ends; `state["live"]` names the running server,
    so that the cleanup can stop it."""
    rows: list[dict] = []
    servers: list[dict] = []
    state = {} if state is None else state
    hooks = hooks or {}
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "server_launcher.txt").write_text(
        f"{Path(sys.executable).name} -I -S bench/pdeath_exec.py PROBE_PID --record OUT/owned -- SERVER_ARGV\n"
        f"sha256 {hashlib.sha256(PDEATH_EXEC.read_bytes()).hexdigest()}\n")
    for spec in pl:
        argv = argv_for(rr, spec["type"], spec.get("variant", ""))
        log = out / "logs" / f"{spec['id']}.log"
        rec = {k: v for k, v in spec.items() if k != "requests"}
        rec.update(argv=argv, requests=spec["requests"], crashed=False)
        mem0 = rr.gpu_mem_used_mib()
        t0 = time.time()
        srv = Server(rr, argv, log, env, spec["trace"], register=lambda x: state.__setitem__("live", x),
                     spawn_hook=hooks.get("spawn"), owned=out / "owned")
        srv.hook = hooks.get("stop")
        rec["pid"] = srv.proc.pid
        bodies: list[dict] = []
        mine: list[dict] = []
        try:
            rec["ready_s"] = wait_ready(rr, srv)
            rec["props"] = props_raw(rr.PORT)
            rec["server_env"] = rr._runtime_env(srv.proc.pid)
            for k, r in enumerate(spec["requests"]):
                if "request" in hooks:
                    hooks["request"](spec, k)
                kw = {x: r[x] for x in ("seed", "n_probs", "top_k", "max_tokens", "cache_prompt") if x in r}
                body = body_for(rr, r["type"], messages_for(r, ps, doc), **kw)
                bodies.append(body)
                got = run_request(rr, body, timeout)
                row = got["row"] or {}
                t = row.get("timings") or {}
                text = text_of(row)
                row = {"server": spec["id"], "part": spec["part"], "type": r["type"], "role": r["role"],
                       "tag": r["tag"], "index": k, "seed": body["seed"], "temperature": body["temperature"],
                       "top_k": body.get("top_k"), "top_p": body.get("top_p"), "min_p": body.get("min_p"),
                       "n_probs": body.get("n_probs"), "cache_prompt_body": body.get("cache_prompt"),
                       "predicted_n": row.get("predicted_n"), "predicted_ms": row.get("predicted_ms"),
                       "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"), "cache_n": t.get("cache_n"),
                       "draft_n": row.get("draft_n"), "draft_n_accepted": row.get("draft_n_accepted"),
                       "finish_reason": row.get("finish_reason"), "wall_ms": row.get("wall_ms"),
                       "reasoning_content": row.get("reasoning_content"), "content": row.get("content"),
                       "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest() if row.get("wall_ms") else None,
                       "error": got["error"], **stream_facts(row)}
                rows.append(row)
                mine.append(row)
                if records is not None:
                    records.request(row)
                if got["error"] is not None:
                    rec["crashed"] = server_gone(srv.proc)
                    rec["stopped_at"] = k
                    break
        except Exception as e:  # noqa: BLE001
            rec["start_error"] = f"{type(e).__name__}: {e}"
            rec["crashed"] = server_gone(srv.proc)
        except BaseException as e:
            rec["aborted"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            # INT, TERM, HUP and PIPE held back while the server's line is made and written
            with masked():
                stop_exc = None
                try:
                    rec["stop"] = srv.stop()
                    state["live"] = None
                except BaseException as e:  # a server that outlived its KILL stays `live` for the cleanup
                    stop_exc = e
                    if srv.result is not None and srv.proc.poll() is not None:
                        # stopped: the exception is a signal held back during the stop, arriving as it ended
                        rec["stop"] = srv.result
                        rec["signal_after_stop"] = f"{type(e).__name__}: {e}"
                        state["live"] = None
                    else:
                        rec["stop_error"] = f"{type(e).__name__}: {e}"
                if settle is not None:
                    rec["teardown"] = settle(mem0)
                rec["wall_s"] = time.time() - t0
                text = log.read_text(encoding="utf-8", errors="replace")
                rec["log"] = log_facts(text)
                rec["log_sha256"] = sha256_file(log)
                sp = rec["log"]["sampler_params"]
                aligned = len(sp) == len(bodies)
                rec["log"]["segments_aligned"] = aligned and len(rec["log"]["checkpoints"]) == len(bodies) + 1
                rec["params"] = []
                for r, body in zip(mine, bodies):
                    logged = sp[r["index"]] if aligned else None
                    mm = param_mismatch(registered(r["type"]), logged)
                    deg = rec["log"]["degrade"][r["index"] + 1] if rec["log"]["segments_aligned"] else None
                    r["logged_params"], r["param_mismatch"], r["degrade_lines"] = logged, mm, deg
                    r["row_problem"] = row_problem(r)
                    rec["params"].append({"index": r["index"], "logged": logged, "mismatch": mm, "degrade_lines": deg,
                                          "row_problem": r["row_problem"]})
                servers.append(rec)
                if records is not None:
                    records.server(rec)
            if stop_exc is not None:
                raise stop_exc
        if rec["crashed"] and card_gate is not None:
            card_gate(spec["id"])
    return rows, servers


def settle_mem(rr):
    def f(mem0):
        if mem0 is None:
            return {"settled": None, "why": "no GPU reading before the server"}
        t0 = time.perf_counter()
        ok = 0
        while time.perf_counter() - t0 < 60:
            u = rr.gpu_mem_used_mib()
            if u is not None and u <= mem0 + 128:
                ok += 1
                if ok >= 3:
                    return {"settled": True, "mib_after": u, "mib_before": mem0}
            else:
                ok = 0
            time.sleep(1)
        return {"settled": False, "mib_before": mem0}
    return f


def write_json(p: Path, obj) -> str:
    p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return sha256_file(p)


def load_doc(g_build: Path) -> tuple[dict, dict]:
    """Part F's document from Phase G's builder output, checked against the committed
    manifest's sha256 for that file."""
    m = json.loads(G_MANIFEST.read_text(encoding="utf-8"))
    want = [p for p in m["prompts"] if p["file"] == F_DOC]
    if len(want) != 1:
        raise Refused(f"{G_MANIFEST} lists {F_DOC} {len(want)} times")
    p = g_build / "prompts" / F_DOC
    if not p.exists() or sha256_file(p) != want[0]["file_sha256"]:
        raise Refused(f"{p} is missing or not the manifest's {want[0]['file_sha256']}: build it with bench/g_prompts.py")
    return json.loads(p.read_text(encoding="utf-8")), {"file": str(p), "sha256": want[0]["file_sha256"]}


def pin_client(cpus=CLIENT_CPUS) -> list[int]:
    """This process, the probe's client, on bench/run_d.sh's client cpus (8 to 10), before anything
    starts; a server's own `taskset` puts it on 0 to 7 whatever this process's mask is."""
    try:
        os.sched_setaffinity(0, set(cpus))
    except OSError as e:
        raise Refused(f"the client cannot be pinned to cpus {list(cpus)}: {e}")
    got = sorted(os.sched_getaffinity(0))
    if got != sorted(cpus):
        raise Refused(f"the client's cpus read back {got}, not {sorted(cpus)}")
    return got


def cmd_plan(args) -> int:
    env = base_env()
    ps = prompts(env["BENCH_PROMPT_FILE_SHA"])
    tm = n_times()
    pl = plan(ps, tm["pred_n"]["base"], args.parts)
    est = estimate(pl, tm)
    hi = estimate(pl, tm, no_gain=True)
    c = counts(pl)
    for s in pl:
        seq = ", ".join(f"{r['role'][0]}:{r['tag']}" + (f"/s{r['seed']}" if "seed" in r else "") for r in s["requests"])
        print(f"{s['id']:<44} {s['type']:<9} trace={int(s['trace'])} {s.get('variant') or '-':<7} {seq}")
    print(f"\nservers {c['servers']}, requests {c['requests']} (measured {c['measured']})")
    for k, v in sorted(c["by_part"].items()):
        print(f"  part {k}: {v['servers']} servers, {v['requests']} requests, "
              f"about {est['per_part_s'][k] / 60:.1f} to {hi['per_part_s'][k] / 60:.1f} min")
    print(f"estimated GPU time: {est['seconds'] / 3600:.2f} to {hi['seconds'] / 3600:.2f} h "
          f"({est['seconds'] / 60:.0f} to {hi['seconds'] / 60:.0f} min), plus the serial preflight")
    print("  low: each arm at Phase N's greedy time for it; high: every MTP request at N's baseline time (no gain)")
    print(f"basis: {json.dumps(est['basis'], sort_keys=True)}")
    print(f"not included: {'; '.join(est['not_included'])}")
    if args.json:
        write_json(Path(args.json), {"plan": pl, "counts": c, "estimate": est, "estimate_no_gain": hi})
    return 0


PREFLIGHT_ENV_KEEP = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "TZ", "USER")


def cmd_preflight(args) -> int:
    """The serial suite on this commit, in a clean environment (as bench/run_d.sh's `env -i`), its
    whole output kept in the record after a three-line header."""
    g = git_state()
    if g["tracked_changes"]:
        print(f"REFUSED: tracked files are modified: {g['tracked_changes']}", file=sys.stderr)
        return 2
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    env = {k: os.environ[k] for k in PREFLIGHT_ENV_KEEP if k in os.environ}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    p = subprocess.run([sys.executable, "-m", "unittest", "discover", "-q", "-s", "tests", "-t", "."],
                       cwd=ROOT, capture_output=True, text=True, env=env)
    out = (p.stdout + p.stderr).rstrip("\n")
    preflight_path(g["head"]).write_text(f"commit {g['head']}\nmode serial\nexit {p.returncode}\n{out}\n",
                                         encoding="utf-8")
    last = [ln for ln in out.splitlines() if ln.strip()]
    print(f"preflight: exit {p.returncode}, {last[-1] if last else ''}")
    return 0 if p.returncode == 0 else 1


def _write(p: Path, text: str, reasons: list[str]) -> bool:
    """A cleanup file, written or its failure named in `reasons`; never raised."""
    try:
        p.write_text(text)
        return True
    except OSError as e:
        reasons.append(f"could not write {p.name}: {e}")
        return False


def cleanup(state: dict, clocks, out: Path, pre: Path, run, t_start: float, tm: dict) -> int:
    """With INT, TERM, HUP and PIPE held back (the caller's `masked`): the running server stopped,
    the offsets restored and read back, the kernel log kept, the records closed, the summary and
    RUN_COMPLETE on a complete run or STOPPED.txt with its reasons otherwise, the locks last."""
    reasons = [state["reason"]] if state.get("reason") else []
    live = state.get("live")
    keep_locks = False
    if live is not None:
        try:
            state["late_stop"] = live.stop()
            state["live"] = None
        except Exception as e:  # noqa: BLE001
            # a server SIGKILL did not end may still hold the card: the locks stay, so no run starts beside it
            keep_locks = True
            reasons.append(f"server pid {live.proc.pid} could not be stopped ({type(e).__name__}: {e}); "
                           f"the locks are kept until it is gone and they are removed by hand")
    restored = clocks.restore()
    if not restored:
        reasons.append("the clock offsets were not restored (OFFSETS_NOT_RESTORED)")
    code = 0
    if state.get("armed"):
        rc, klog = run(["sudo", "-n", "journalctl", "-k", "--no-pager", "-o", "short-iso", "--since", f"@{int(t_start)}"])
        if not _write(out / "kernel.log", klog, reasons):
            state["write_failed"] = True
        if state.get("records") is not None:
            state["records"].close()
        if state.get("complete") and restored:
            try:
                finish(out, tm)
                if not _write(out / "RUN_COMPLETE", f"{datetime.now().isoformat()}\n", reasons):
                    state["write_failed"] = True
            except Exception as e:  # noqa: BLE001
                reasons.append(f"the summary failed: {type(e).__name__}: {e}")
        if not (out / "RUN_COMPLETE").exists():
            if not _write(out / "STOPPED.txt", "\n".join(reasons or ["stopped"]) + "\n", reasons):
                state["write_failed"] = True
            code = 3 if not restored else (130 if state.get("signal") else 1)
        if state.get("write_failed"):
            # a marker or the kernel log could not be written: the exit code says so, and stderr has why
            code = 4 if code in (0, 1, 130) else code
            print("the cleanup could not write: " + "; ".join(r for r in reasons if r.startswith("could not write")),
                  file=sys.stderr)
    else:
        if restored and not clocks.set_done:
            shutil.rmtree(pre, ignore_errors=True)
        code = 2 if state.get("refused") else (130 if state.get("signal") else 1)
        if not restored:
            code = 3
    if keep_locks:
        code = code or 1
    else:
        for t in state.get("taken", []):
            t.unlink(missing_ok=True)
    state["cleaned"] = True
    return code


def signal_handler(state: dict):
    """INT, TERM and HUP stop the probe: the first one holds back every later one (the mask is
    set before the exception is raised), so none can arrive between it and the cleanup's own
    mask, and the cleanup runs whole."""
    def on_signal(num, _frame):
        signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
        state["signal"] = signal.Signals(num).name
        raise KeyboardInterrupt(f"signal {signal.Signals(num).name}")
    return on_signal


def run_probe(args, *, env: dict | None = None, gate=None, make_clocks=None, locks=None, pin=None, run=None,
              probe_dir: Path | None = None, ids=None, hooks: dict | None = None, tm: dict | None = None,
              doc: dict | None = None, runner_patch=None) -> int:
    """The probe: pinned, gated, zeroed, executed, cleaned up. Every argument but `args` is for the
    tests; the defaults are the probe's own."""
    gate = gates if gate is None else gate
    make_clocks = Clocks if make_clocks is None else make_clocks
    run = sh if run is None else run
    probe_dir = PROBE_DIR if probe_dir is None else probe_dir
    affinity = (pin_client if pin is None else pin)()
    env = base_env() if env is None else env
    ps_list = prompts(env["BENCH_PROMPT_FILE_SHA"])
    ps = {p["tag"]: p for p in ps_list}
    tm = n_times() if tm is None else tm
    pl = plan(ps_list, tm["pred_n"]["base"], args.parts)
    if ids is not None:
        pl = [s for s in pl if s["id"] in ids]
    docrec = None
    if doc is None and any(s["part"] == "F" for s in pl):
        doc, docrec = load_doc(Path(args.g_build))
    stamp = datetime.now().strftime(TS_FMT)
    out = probe_dir / f"qprobe_{stamp}"
    pre = probe_dir / f".pre_{stamp}"
    if out.exists() or pre.exists():
        raise Refused(f"{out} or {pre} exists")
    env = {**env, "BENCH_OUT": str(pre / "rr_out")}
    timeout = request_limit(env) if args.timeout is None else float(args.timeout)
    rr = load_runner(env)
    if runner_patch is not None:
        runner_patch(rr)
    pre.mkdir(parents=True)
    clocks = make_clocks(pre, run)
    state: dict = {"live": None}
    code = 1
    t_start = time.time()
    launch_env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], **env}
    for k in ("LANG", "LC_ALL", "TZ", "USER"):
        if k in os.environ:
            launch_env[k] = os.environ[k]

    on_signal = signal_handler(state)
    # SIGPIPE keeps Python's own disposition (ignored): a write to a dead server then raises
    # BrokenPipeError, which is that server's crash, not a stop of the probe
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    start_mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    for s in old:
        signal.signal(s, on_signal)
    try:
        state["taken"] = take_locks(locks)
        g = gate(env, rr, run)
        pre.rename(out)
        clocks.out = out
        state["armed"] = True
        clocks.zero()
        manifest = {"started": datetime.now(timezone.utc).isoformat(), **g,
                    "p_env_txt": str((P_RUN / "env.txt").relative_to(ROOT)),
                    "p_env_txt_sha256": sha256_file(P_RUN / "env.txt"), "env": env, "plan_counts": counts(pl),
                    "parts": args.parts, "ids": ids, "zeroed_max_clocks": clocks.zeroed, "f_document": docrec,
                    "client_cpus": affinity, "timeout_s": timeout,
                    "argv": {t: argv_for(rr, t) for t in TYPES},
                    "gpu_state": {f.name: f.read_text() for f in sorted(out.glob("gpu_state*.txt"))},
                    "records": "requests.jsonl and servers.jsonl, their sha256 in summary.json"}
        write_json(out / "manifest.json", manifest)
        write_json(out / "plan.json", pl)
        state["records"] = Records(out)
        execute(pl, rr, launch_env, out, ps, doc, timeout=timeout, settle=settle_mem(rr), records=state["records"],
                state=state, card_gate=lambda sid: clocks.expect_zeroed(f"gpu_state_after_{sid}.txt"), hooks=hooks)
        clocks.expect_zeroed("gpu_state_end.txt")
        state["complete"] = True
    except Refused as e:
        state["reason"] = f"refused: {e}"
        state["refused"] = True
    except BaseException as e:
        state["reason"] = f"{type(e).__name__}: {e}"
        if isinstance(e, KeyboardInterrupt):
            state.setdefault("signal", "SIGINT")
    finally:
        late, early = [], []
        try:
            if hooks and "before_cleanup" in hooks:
                hooks["before_cleanup"]()
            with masked():
                code = cleanup(state, clocks, out, pre, run, t_start, tm)
        except KeyboardInterrupt as e:
            (late if state.get("cleaned") else early).append(str(e) or "SIGINT")
        if not state.get("cleaned"):
            # the signal came before the mask took hold: the cleanup has not run, so it runs now
            with masked():
                code = cleanup(state, clocks, out, pre, run, t_start, tm)
        # what waited is collected, not raised, then the handlers and the mask go back as they were
        for s in old:
            signal.signal(s, lambda num, _f: late.append(f"signal {signal.Signals(num).name}"))
        signal.pthread_sigmask(signal.SIG_SETMASK, start_mask)
        for s, h in old.items():
            signal.signal(s, h)
    if early:
        print(f"a signal arrived before the cleanup's mask took hold; the cleanup ran after it: {'; '.join(early)}",
              file=sys.stderr)
    if late:
        print(f"a signal arrived during the cleanup and waited for it: {'; '.join(late)}", file=sys.stderr)
    if state.get("reason"):
        print(f"{'STOPPED' if state.get('armed') else 'NOT STARTED'}: {state['reason']}", file=sys.stderr)
    return code


def cmd_run(args) -> int:
    return run_probe(args)


def load_records(out: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(x) for x in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    servers = [json.loads(x) for x in (out / "servers.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows, servers


def finish(out: Path, tm: dict) -> str:
    """summary.json from the records on disk, with their sha256; summary.sha256 beside it."""
    rows, servers = load_records(out)
    summ = summarize(rows, servers, n_ref_decode=tm["decode"], n2_texts=n_texts("n2"), base_texts=n_texts("base"))
    summ["records"] = {"requests.jsonl": sha256_file(out / "requests.jsonl"),
                       "servers.jsonl": sha256_file(out / "servers.jsonl")}
    h = write_json(out / "summary.json", summ)
    (out / "summary.sha256").write_text(f"{h}  summary.json\n")
    return h


def cmd_summarize(args) -> int:
    out = Path(args.dir)
    if not (out / "RUN_COMPLETE").exists():
        raise Refused(f"{out} has no RUN_COMPLETE: it is not a complete probe")
    print(finish(out, n_times()))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--json")
    p.add_argument("--parts", default="ABCDEF")
    sub.add_parser("preflight")
    r = sub.add_parser("run")
    r.add_argument("--parts", default="ABCDEF")
    r.add_argument("--g-build", default=str(ROOT / "bench" / "g_build"))
    r.add_argument("--timeout", default=None, help="seconds; default Phase P's registered hang")
    s = sub.add_parser("summarize")
    s.add_argument("dir")
    a = ap.parse_args(argv)
    try:
        return {"plan": cmd_plan, "preflight": cmd_preflight, "run": cmd_run, "summarize": cmd_summarize}[a.cmd](a)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
