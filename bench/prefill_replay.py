"""Prefill-only replay of the Xid 109 hang. A diagnostic, not a registered phase.

    bash bench/run_replay.sh [--lgc MIN,MAX | --zero-offsets] [--label NAME] [options below]

The driver takes the locks, checks the host and the card, starts the GPU
sampler and runs this file; run directly, this refuses to start (see --lock).
What it measures and how to read it: docs/xid_replay.md.

One llama-server at a time, with the binary, model and flags of Phase E's
`baseline` or `spec-mtpe-n1` arm, as bench/retest_runner.py builds them under
the environment bench/run_replay.sh exports (the runner is loaded, not
copied). Requests are prefill-only: `max_tokens` 1 and `cache_prompt` false,
so every request prefills its whole prompt. The prompts, in an order shuffled
per block from a fixed seed:

  * the six MT-Bench first turns every crash of Phases A to E came at
    (main prefill chunk 165 to 220 tokens) and mt133 (364, never crashed),
    taken from the runner's own `mtbench40` set;
  * synthetic prompts whose main prefill chunk is 120 to 420 tokens in steps
    of 10: the same system prompt, deterministic filler words, their length
    fitted with the server's own /apply-template and /tokenize.

A request whose server dies is recorded with the server's pid, the chunk
starts the server logged for it, the error lines and the kernel's Xid lines
for that pid; the server is then stopped, the card checked (--crash-gate) and
a new server started. The run ends at --requests scored requests, after
--budget-s seconds, or at --max-crashes.

Rows go to OUT/requests.jsonl as they happen; servers to OUT/instances.jsonl;
the fitted prompts to OUT/calibration.json; the run's settings to
OUT/replay_env.json. analysis/replay_report.py reads them.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import importlib.util
import json
import os
import random
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ARMS = ("baseline", "spec-mtpe-n1")
# The MT-Bench prompts: the six every crash came at, and mt133, the longest,
# which never crashed in 328 tries (research notes, 2026-12-07).
MT_IDS = ("mt135_extraction", "mt131_extraction", "mt124_coding", "mt132_extraction",
          "mt105_reasoning", "mt134_extraction", "mt133_extraction")
# Their prompt tokens in every Phase E request (results/e1_20261207_065552,
# usage.prompt_tokens, the same in all of them). The fitting of the synthetic
# prompts is trusted only if the server's tokenizer, asked the way this file
# asks it, gives these.
MT_EXPECTED_TOKENS = {"mt135_extraction": 193, "mt131_extraction": 209, "mt124_coding": 223,
                      "mt132_extraction": 236, "mt105_reasoning": 243, "mt134_extraction": 248,
                      "mt133_extraction": 392}
# The preceding decode's prompt: the shortest of the set (47 tokens, a main
# chunk of 19), which never crashed in Phases A to E.
DECODE_PROMPT = "mt122_coding"
DECODE_MAX_TOKENS = 512
# Where llama-server starts a new batch in a prompt of n tokens, at a274a3948
# (tools/server/server-context.cpp, the prompt loop in update_slots): at the
# start of the last user message, and min(n_batch, 4 + n_ubatch) and 4 tokens
# before the end, where it makes its context checkpoints. Every prompt here
# has the same system prompt, so the user message starts at token 24 (every
# Phase E log); with the default -ub 512 a prompt of up to 516 tokens is cut
# at 24 and n - 4, and its main chunk is n - 28. With -ub 128 a prompt of 193
# to 248 tokens is cut at 24, n - 132 and n - 4. Ubatches split within the
# segments these cuts make; the server logs the segments.
USER_START = 24
DEFAULT_UB = 512
N_BATCH = 2048
CHUNK_OVERHEAD = 28     # a synthetic prompt's target: n = main chunk at the default -ub + 28
SYNTH_DEFAULT = (120, 420, 10)
FILLER_SEED = 1207
FILLER_WORDS = (
    "the", "river", "stone", "light", "garden", "window", "paper", "morning", "table", "green",
    "simple", "music", "winter", "letter", "market", "bridge", "silver", "forest", "number", "street",
    "orange", "quiet", "house", "summer", "yellow", "family", "story", "mountain", "school", "kitchen",
    "village", "ocean", "evening", "teacher", "bottle", "doctor", "pencil", "basket", "animal", "cloud",
    "station", "picture", "flower", "travel", "minute", "harvest", "button", "candle", "harbor", "island",
    "ticket", "rabbit", "season", "wooden", "valley", "copper", "meadow", "lantern", "thunder", "pocket",
)
CONDITION_ENV = {"launch_blocking": ("CUDA_LAUNCH_BLOCKING", "1"),
                 "disable_graphs": ("GGML_CUDA_DISABLE_GRAPHS", "1")}
# server environment entries a row's instance records as seen in /proc
SEEN_ENV = ("CUDA_VISIBLE_DEVICES", "CUDA_LAUNCH_BLOCKING", "GGML_CUDA_DISABLE_GRAPHS")
# what the operator's shell must not hand the server: it would change the
# server and the record would not say so
FOREIGN_ENV = ("GGML_", "CUDA_", "CUBLAS_", "LLAMA_ARG_")
KERNEL_LOG_CMD = "sudo -n journalctl -k --no-pager -o short-iso --since @{since}"

NEW_PROMPT = re.compile(r"\| task (\d+) \| new prompt, .*?task\.n_tokens = (\d+)")
CACHED = re.compile(r"\| task (\d+) \| cached n_tokens = (\d+), memory_seq_rm \[(\d+), end\)")
INIT_SAMPLER = re.compile(r"\| task (\d+) \| init sampler")
ERROR_LINE = re.compile(r"CUDA error|in function |launch failure|cudaStreamSynchronize|cudaEventSynchronize"
                        r"|cudaGetLastError|internal operation failed")
XID = re.compile(r"NVRM: Xid \(PCI:[^)]*\): (\d+), pid=(\d+),")


class Stop(Exception):
    """A signal, or a reason the run cannot go on."""


def server_cuts(n: int, ub: int | None = None, user_start: int = USER_START) -> list[int]:
    """The positions, between 0 and n, at which the server starts a new batch."""
    ub = ub or DEFAULT_UB
    cuts = {user_start, n - min(N_BATCH, 4 + ub), n - 4}
    return sorted(c for c in cuts if 0 < c < n)


def server_segments(n: int, ub: int | None = None) -> list[list[int]]:
    """[start, end) of every batch the server makes of a prompt of n tokens."""
    b = [0] + server_cuts(n, ub) + [n]
    return [[x, y] for x, y in zip(b, b[1:])]


def largest_segment(n: int, ub: int | None = None) -> int:
    return max(e - s for s, e in server_segments(n, ub))


def _on_signal(signum, frame):
    raise Stop(f"stopped by signal {signum}")


# ------------------------------------------------------------- arguments ----

def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="prefill_replay.py", description=__doc__.split("\n")[0],
                                 allow_abbrev=False)
    ap.add_argument("--check-args", action="store_true",
                    help="validate the options, print the conditions, start nothing")
    ap.add_argument("--out", help="the run's directory (the driver's)")
    ap.add_argument("--lock", action="append", default=[],
                    help="a lock file the driver holds; every one must name REPLAY_LOCK_PID")
    ap.add_argument("--arm", default="baseline", choices=ARMS)
    ap.add_argument("--ub", type=int, default=None, help="-ub for the server (default: none passed, 512)")
    ap.add_argument("--precede-decode", action="store_true",
                    help=f"a {DECODE_MAX_TOKENS}-token request on {DECODE_PROMPT} before each prefill")
    ap.add_argument("--launch-blocking", action="store_true", help="CUDA_LAUNCH_BLOCKING=1 for the server")
    ap.add_argument("--disable-graphs", action="store_true", help="GGML_CUDA_DISABLE_GRAPHS=1 for the server")
    ap.add_argument("--thermal", default="none", choices=("none", "cold", "warm"))
    ap.add_argument("--idle-s", type=float, default=None,
                    help="cold: idle seconds before every scored request (default 60)")
    ap.add_argument("--warm-temp", type=int, default=None,
                    help="warm: decode until the card reaches this many degrees C after each start (default 80)")
    ap.add_argument("--warm-max-s", type=float, default=600.0)
    ap.add_argument("--locked-clocks", default=None,
                    help="MIN,MAX: recorded only; the driver locked the graphics clock (--lgc)")
    ap.add_argument("--offsets-zeroed", default=None,
                    help="GMAX,MMAX: recorded only; the driver set both clock offsets to 0 "
                         "(--zero-offsets), and nvidia-smi then reported these maximum clocks")
    ap.add_argument("--prompts", default="all", choices=("all", "mt", "synthetic"))
    ap.add_argument("--mt-copies", type=int, default=1, help="each MT-Bench prompt this many times per block")
    ap.add_argument("--synth", default=",".join(map(str, SYNTH_DEFAULT)),
                    help="FIRST,LAST,STEP of the synthetic main chunks (default 120,420,10)")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--requests", type=int, default=None, help="stop after this many scored requests")
    ap.add_argument("--budget-s", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--max-crashes", type=int, default=None)
    ap.add_argument("--max-restarts", type=int, default=400)
    ap.add_argument("--request-timeout-s", type=float, default=60.0,
                    help="a prefill with no answer by then is a hang; its server is stopped")
    ap.add_argument("--decode-timeout-s", type=float, default=300.0)
    ap.add_argument("--health-timeout-s", type=float, default=300.0)
    ap.add_argument("--death-wait-s", type=float, default=30.0,
                    help="after a broken connection, how long the server has to exit before it is stopped")
    ap.add_argument("--xid-wait-s", type=float, default=20.0)
    ap.add_argument("--crash-gate", default="", help="a command that must pass after every crash")
    ap.add_argument("--kernel-log-cmd", default=KERNEL_LOG_CMD)
    ap.add_argument("--expected-counts", default="builtin", choices=("builtin", "none"),
                    help="builtin: refuse unless the MT-Bench prompts tokenize as in Phase E")
    a = ap.parse_args(argv)
    problems = check_args(a)
    if problems:
        ap.error("; ".join(problems))
    if a.thermal == "cold" and a.idle_s is None:
        a.idle_s = 60.0
    if a.thermal == "warm" and a.warm_temp is None:
        a.warm_temp = 80
    return a


def synth_targets(spec: str) -> list[int]:
    first, last, step = (int(x) for x in spec.split(","))
    return list(range(first, last + 1, step))


def check_args(a: argparse.Namespace) -> list[str]:
    p = []
    if a.ub is not None and not 16 <= a.ub <= 2048:
        p.append(f"--ub {a.ub} is not 16 to 2048")
    if a.requests is None and a.budget_s is None:
        p.append("give --requests or --budget-s")
    if a.requests is not None and a.requests < 1:
        p.append("--requests must be 1 or more")
    if a.budget_s is not None and a.budget_s <= 0:
        p.append("--budget-s must be positive")
    if a.idle_s is not None and a.thermal != "cold":
        p.append("--idle-s goes with --thermal cold")
    if a.idle_s is not None and a.idle_s <= 0:
        p.append("--idle-s must be positive")
    if a.thermal == "cold" and a.precede_decode:
        p.append("--thermal cold with --precede-decode: the decode heats the card the idle wait cooled")
    if a.warm_temp is not None and a.thermal != "warm":
        p.append("--warm-temp goes with --thermal warm")
    if a.warm_temp is not None and not 40 <= a.warm_temp <= 88:
        p.append("--warm-temp must be 40 to 88")
    if a.locked_clocks is not None:
        m = re.fullmatch(r"(\d{3,4}),(\d{3,4})", a.locked_clocks)
        if not m or int(m.group(1)) > int(m.group(2)):
            p.append(f"--locked-clocks {a.locked_clocks!r} is not MIN,MAX with MIN <= MAX")
    if a.offsets_zeroed is not None and not re.fullmatch(r"\d{3,5},\d{3,5}", a.offsets_zeroed):
        p.append(f"--offsets-zeroed {a.offsets_zeroed!r} is not GMAX,MMAX in MHz")
    if a.offsets_zeroed is not None and a.locked_clocks is not None:
        p.append("--offsets-zeroed and --locked-clocks are never combined")
    p += gate_problems(a)
    if a.mt_copies < 1:
        p.append("--mt-copies must be 1 or more")
    try:
        t = synth_targets(a.synth)
        if not t or min(t) < 16 or max(t) > 512:
            p.append(f"--synth {a.synth} gives no targets in 16 to 512 (above 512 the main segment is no longer n - 28)")
    except ValueError:
        p.append(f"--synth {a.synth!r} is not FIRST,LAST,STEP")
    if not a.check_args:
        if not a.out:
            p.append("--out is required")
        if not a.lock:
            p.append("--lock is required: run this through bench/run_replay.sh")
    return p


def gate_problems(a: argparse.Namespace) -> list[str]:
    """The crash gate checks the card against the state the run is in: the
    offsets as booted (`--expect`), or zeroed, with the maximum clocks the
    driver recorded (`--expect-zeroed GMAX,MMAX`)."""
    if not a.crash_gate:
        return []
    try:
        gate = shlex.split(a.crash_gate)
    except ValueError:
        return [f"--crash-gate {a.crash_gate!r} is not a command"]
    if a.offsets_zeroed is not None:
        if gate[-2:] != ["--expect-zeroed", a.offsets_zeroed]:
            return [f"--offsets-zeroed {a.offsets_zeroed}: the crash gate must end in "
                    f"--expect-zeroed {a.offsets_zeroed}, not {a.crash_gate!r}"]
    elif "--expect-zeroed" in gate:
        return [f"the crash gate {a.crash_gate!r} expects zeroed offsets, without --offsets-zeroed"]
    return []


def conditions(a: argparse.Namespace) -> dict:
    """What a row's condition is: everything that may change the crash rate."""
    return {"arm": a.arm, "ub": a.ub, "precede_decode": a.precede_decode,
            "launch_blocking": a.launch_blocking, "disable_graphs": a.disable_graphs,
            "thermal": a.thermal, "idle_s": a.idle_s, "warm_temp": a.warm_temp,
            "locked_clocks": a.locked_clocks, "offsets_zeroed": a.offsets_zeroed is not None}


def condition_env(a: argparse.Namespace) -> dict[str, str]:
    return dict(v for k, v in CONDITION_ENV.items() if getattr(a, k))


# ---------------------------------------------------------------- guards ----

def locks_held(paths: list[str], owner: str | None) -> str | None:
    """None when every lock exists and names the live owner pid, or why not."""
    if not owner or not owner.isdigit():
        return "REPLAY_LOCK_PID is not set: run this through bench/run_replay.sh"
    if not Path(f"/proc/{owner}").exists():
        return f"REPLAY_LOCK_PID {owner} is not a running process"
    for p in paths:
        try:
            first = Path(p).read_text().split("\n", 1)[0]
        except OSError:
            return f"lock {p} does not exist"
        if not first.startswith(f"pid={owner} "):
            return f"lock {p} is held by another: {first}"
    return None


def foreign_env(env: dict) -> list[str]:
    return sorted(k for k in env if k.startswith(FOREIGN_ENV))


# ---------------------------------------------------------------- runner ----

def load_runner():
    """bench/retest_runner.py, loaded under this process's environment: the
    server's argv, prompts and request body come from it, not from a copy."""
    spec = importlib.util.spec_from_file_location("retest_runner_replay", ROOT / "bench" / "retest_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arm_flags(runner, arm: str, ub: int | None) -> tuple[list[str], list[str]]:
    """(the flags start_server is given, the arm's own flags)."""
    own = list(runner.ARMS[arm])
    return own + (["-ub", str(ub)] if ub is not None else []), own


def server_argv(runner, arm: str, ub: int | None) -> list[str]:
    flags, own = arm_flags(runner, arm, ub)
    return runner.server_cmd(flags, args_of_arm=own, cpus=runner.arm_cpus(arm))


def harness_prompts(runner) -> dict[str, tuple[str, str]]:
    """{id: (system, user)} for MT_IDS and DECODE_PROMPT, from the runner's set."""
    if runner.PROMPT_SET_NAME != "mtbench40":
        raise Stop(f"the runner's prompt set is {runner.PROMPT_SET_NAME!r}, not mtbench40")
    have = {tag: (system, user) for tag, system, user in runner.PROMPTS}
    want = list(MT_IDS) + [DECODE_PROMPT]
    missing = [t for t in want if t not in have]
    if missing:
        raise Stop(f"the runner's mtbench40 set has no {', '.join(missing)}")
    return {t: have[t] for t in want}


def request_body(runner, system: str, user, max_tokens: int) -> dict:
    """The runner's chat body (retest_runner.chat) with this max_tokens, and
    `cache_prompt` false whatever the runner's setting."""
    turns = user if isinstance(user, list) else [{"role": "user", "content": user}]
    body = {"model": "retest", "messages": [{"role": "system", "content": system}] + turns,
            "max_tokens": max_tokens, "temperature": 0.0, "seed": 42, "stream": False}
    if runner.LOGPROBS:
        body["logprobs"] = True
    body["cache_prompt"] = False
    if runner.THINK == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if runner.IGNORE_EOS:
        body["ignore_eos"] = True
    return body


# ------------------------------------------------------------------ http ----

def post(port: int, path: str, body: dict, timeout: float) -> dict:
    """One POST. {"kind": "ok"|"http"|"conn"|"timeout", "status", "data", "error"}."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, body=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        raw = r.read()
        if r.status != 200:
            return {"kind": "http", "status": r.status, "data": None,
                    "error": raw[:300].decode(errors="replace")}
        return {"kind": "ok", "status": 200, "data": json.loads(raw), "error": None}
    except (socket.timeout, TimeoutError) as e:
        return {"kind": "timeout", "status": None, "data": None, "error": f"{type(e).__name__}: {e}"}
    except (ConnectionError, http.client.HTTPException, OSError, ValueError) as e:
        return {"kind": "conn", "status": None, "data": None, "error": f"{type(e).__name__}: {e}"}
    finally:
        conn.close()


def count_tokens(port: int, system: str, user: str, timeout: float = 30.0) -> int:
    """Prompt tokens of a chat request, from the server: its template, then its tokenizer."""
    t = post(port, "/apply-template", {"messages": [{"role": "system", "content": system},
                                                    {"role": "user", "content": user}]}, timeout)
    if t["kind"] != "ok" or "prompt" not in t["data"]:
        raise Stop(f"/apply-template failed: {t['kind']} {t['error']}")
    k = post(port, "/tokenize", {"content": t["data"]["prompt"], "add_special": True,
                                 "parse_special": True}, timeout)
    if k["kind"] != "ok" or "tokens" not in k["data"]:
        raise Stop(f"/tokenize failed: {k['kind']} {k['error']}")
    return len(k["data"]["tokens"])


# --------------------------------------------------------------- prompts ----

def filler(n: int) -> str:
    rng = random.Random(FILLER_SEED)
    return " ".join(rng.choice(FILLER_WORDS) for _ in range(n))


def fit_synthetic(count, system: str, target_n: int, max_words: int = 4000) -> dict:
    """The filler whose prompt is target_n tokens, by the server's count.

    `count(system, user)` gives a prompt's tokens. The fewest words that reach
    the target; if they overshoot, the last word is swapped for each other
    filler word in turn. A prompt that cannot hit the target exactly keeps the
    closest from below and says so."""
    lo, hi = 0, max(1, target_n)
    while count(system, filler(hi)) < target_n:
        lo, hi = hi, hi * 2
        if hi > max_words:
            raise Stop(f"no filler of {max_words} words reaches {target_n} tokens")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if count(system, filler(mid)) >= target_n:
            hi = mid
        else:
            lo = mid
    user = filler(hi)
    n = count(system, user)
    if n != target_n:
        base = filler(hi - 1)
        for w in sorted(set(FILLER_WORDS)):
            cand = (base + " " + w).strip()
            if count(system, cand) == target_n:
                user, n = cand, target_n
                break
        else:
            user = base
            n = count(system, user)
    return {"user": user, "n_prompt_calibrated": n, "exact": n == target_n}


def calibrate(port: int, a: argparse.Namespace, hp: dict, count=None) -> dict:
    """Every prompt's text and token count, fitted on the first server."""
    count = count or (lambda s, u: count_tokens(port, s, u))
    system = hp[DECODE_PROMPT][0]
    out = {"mt": {}, "synthetic": {}, "decode": {}}
    for t in MT_IDS:
        s, u = hp[t]
        out["mt"][t] = {"system": s, "user": u, "n_prompt_calibrated": count(s, u),
                        "n_prompt_phase_e": MT_EXPECTED_TOKENS[t]}
    s, u = hp[DECODE_PROMPT]
    out["decode"][DECODE_PROMPT] = {"system": s, "user": u, "n_prompt_calibrated": count(s, u)}
    if a.prompts != "mt":
        for m in synth_targets(a.synth):
            f = fit_synthetic(count, system, m + CHUNK_OVERHEAD)
            out["synthetic"][f"syn_m{m:03d}"] = {"system": system, "target_main": m,
                                                 "target_n": m + CHUNK_OVERHEAD, **f}
    return out


def expected_count_problems(cal: dict) -> list[str]:
    return [f"{t}: {v['n_prompt_calibrated']} tokens here, {v['n_prompt_phase_e']} in Phase E"
            for t, v in cal["mt"].items() if v["n_prompt_calibrated"] != v["n_prompt_phase_e"]]


def items_of(a: argparse.Namespace, cal: dict) -> list[dict]:
    """One block's prompts, unordered."""
    out = []
    if a.prompts != "synthetic":
        for t, v in cal["mt"].items():
            for c in range(a.mt_copies):
                out.append({"prompt_id": t, "prompt_set": "mt", "copy": c, "system": v["system"],
                            "user": v["user"], "target_main": None,
                            "n_prompt_calibrated": v["n_prompt_calibrated"]})
    if a.prompts != "mt":
        for t, v in cal["synthetic"].items():
            out.append({"prompt_id": t, "prompt_set": "synthetic", "copy": 0, "system": v["system"],
                        "user": v["user"], "target_main": v["target_main"],
                        "n_prompt_calibrated": v["n_prompt_calibrated"]})
    return sorted(out, key=lambda i: (i["prompt_id"], i["copy"]))


def block_order(items: list[dict], seed: int, block: int) -> list[dict]:
    """Every item once, in an order fixed by the seed and the block's number."""
    order = list(items)
    random.Random(f"{seed}:{block}").shuffle(order)
    return order


# ------------------------------------------------------------ server log ----

class ServerLog:
    """The instance's log, read forward from where a request began."""

    def __init__(self, path: Path):
        self.path = path

    def size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def text_from(self, offset: int) -> str:
        try:
            with self.path.open("rb") as f:
                f.seek(offset)
                return f.read().decode(errors="replace")
        except OSError:
            return ""


def task_facts(text: str) -> dict:
    """The first task that starts in `text`: its id, prompt tokens and the
    chunk starts the server logged for it, and the error lines after it.

    A chunk is complete when the next start is logged, and the last chunk when
    `init sampler` is (it follows the last batch's start)."""
    m = NEW_PROMPT.search(text)
    if not m:
        return {"task_id": None, "n_prompt_logged": None, "chunk_starts": [], "chunks": [],
                "prefill_logged_complete": False,
                "error_lines": [ln.strip() for ln in text.splitlines() if ERROR_LINE.search(ln)][:6]}
    task, n = m.group(1), int(m.group(2))
    rest = text[m.start():]
    starts = [int(c.group(2)) for c in CACHED.finditer(rest) if c.group(1) == task]
    done = any(i.group(1) == task for i in INIT_SAMPLER.finditer(rest))
    bounds = starts + ([n] if done else [])
    chunks = [b - a for a, b in zip(bounds, bounds[1:])]
    return {"task_id": int(task), "n_prompt_logged": n, "chunk_starts": starts, "chunks": chunks,
            "prefill_logged_complete": done,
            "error_lines": [ln.strip() for ln in rest.splitlines() if ERROR_LINE.search(ln)][:6]}


def wait_task_facts(log: ServerLog, offset: int, timeout: float = 2.0) -> dict:
    """task_facts once the task's `init sampler` line is in the log, or after timeout."""
    t0 = time.monotonic()
    while True:
        f = task_facts(log.text_from(offset))
        if f["prefill_logged_complete"] or time.monotonic() - t0 >= timeout:
            return f
        time.sleep(0.01)


# ------------------------------------------------------------ kernel log ----

def xid_lines(text: str, pid: int) -> list[str]:
    """The kernel's Xid lines naming this pid, and no other."""
    out = []
    for ln in text.splitlines():
        m = XID.search(ln)
        if m and int(m.group(2)) == pid:
            out.append(ln.strip())
    return out


def read_kernel_log(cmd: str, since: float) -> tuple[str, str | None]:
    argv = [x.replace("{since}", str(int(since))) for x in shlex.split(cmd)]
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "", f"{type(e).__name__}: {e}"
    return p.stdout, None if p.returncode == 0 else f"exit {p.returncode}: {p.stderr.strip()[:200]}"


def wait_xid(cmd: str, since: float, pid: int, wait_s: float) -> dict:
    t0 = time.monotonic()
    while True:
        text, err = read_kernel_log(cmd, since)
        lines = xid_lines(text, pid)
        if lines or time.monotonic() - t0 >= wait_s:
            return {"xid_lines": lines, "xid_codes": sorted({int(XID.search(x).group(1)) for x in lines}),
                    "kernel_log_error": err}
        time.sleep(1.0)


# ------------------------------------------------------------------- gpu ----

def gpu_temp_clock() -> tuple[int | None, int | None]:
    try:
        out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu,clocks.current.graphics",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        t, c = (int(x.strip()) for x in out.stdout.strip().splitlines()[0].split(","))
        return t, c
    except Exception:  # noqa: BLE001
        return None, None


def proc_env(pid: int, keys=SEEN_ENV) -> dict | None:
    try:
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return None
    out = {}
    for kv in env:
        k, _, v = kv.decode(errors="replace").partition("=")
        if k in keys:
            out[k] = v
    return out


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------- run ----

class Replay:
    def __init__(self, a: argparse.Namespace, runner, out: Path):
        self.a, self.runner, self.out = a, runner, out
        self.cond = conditions(a)
        self.env = condition_env(a)
        self.port = runner.PORT
        self.proc = None
        self.inst = None          # the running instance's record
        self.n_inst = 0
        self.seq = 0
        self.scored = 0
        self.crashes = 0
        self.restarts = 0
        self.t0 = None
        # how long an answered request waits for its `init sampler` line; after
        # three answered requests without one, the log is not the format this
        # reads, and waiting would only add to every request
        self.fact_wait = 2.0
        self.fact_misses = 0
        self.driver_pid = int(os.environ["REPLAY_LOCK_PID"])
        self.baseline_mib = runner.gpu_mem_used_mib()
        self.rows_f = (out / "requests.jsonl").open("a")
        self.inst_f = (out / "instances.jsonl").open("a")
        (out / "server_logs").mkdir(exist_ok=True)

    # -- servers
    def start(self) -> None:
        r = self.runner
        flags, own = arm_flags(r, self.a.arm, self.a.ub)
        failures = 0
        while True:
            self.n_inst += 1
            path = self.out / "server_logs" / f"instance_{self.n_inst:03d}.log"
            rec = {"instance": self.n_inst, "log": str(path.relative_to(self.out)),
                   "t_start_unix": time.time(), "env_added": self.env}
            try:
                proc = r.start_server(flags, path, args_of_arm=own, cpus=r.arm_cpus(self.a.arm),
                                      arm_env=self.env)
            except Exception as e:  # noqa: BLE001
                raise Stop(f"the server could not be started: {e}")
            rec.update(pid=proc.pid, argv=proc._cmd)
            try:
                rec["ready_s"] = round(r.wait_health(self.port, timeout=self.a.health_timeout_s, proc=proc), 2)
            except RuntimeError as e:
                rec.update(end_reason=f"not healthy: {e}", t_end_unix=time.time(),
                           teardown=r.stop_server(proc, self.baseline_mib))
                self.write_instance(rec)
                failures += 1
                if failures >= 2:
                    raise Stop(f"two servers in a row did not become healthy: {e}")
                continue
            rec["t_ready_unix"] = time.time()
            rec["identity"] = r.server_identity(path)
            rec["env_seen"] = proc_env(proc.pid)
            self.proc, self.inst = proc, rec
            self.log = ServerLog(path)
            return

    def stop(self, reason: str) -> dict:
        teardown = self.runner.stop_server(self.proc, self.baseline_mib)
        self.inst.update(end_reason=reason, t_end_unix=time.time(), exit_code=self.proc.returncode,
                         teardown=teardown)
        self.write_instance(self.inst)
        self.proc = self.inst = None
        return teardown

    def write_instance(self, rec: dict) -> None:
        self.inst_f.write(json.dumps(rec) + "\n")
        self.inst_f.flush()

    def write_row(self, row: dict) -> None:
        self.rows_f.write(json.dumps(row) + "\n")
        self.rows_f.flush()

    # -- requests
    def request(self, item: dict, kind: str, max_tokens: int, timeout: float, **extra) -> dict:
        """Send one request, record it; after a failure the server is replaced."""
        self.check_driver()
        # read from the server's pidfd, never by a poll that reaps it (bench/retest_runner.py `server_exited`)
        if self.runner.server_exited(self.proc):
            # it died between requests: no request is charged with it
            self.stop(f"exited with {self.runner.server_returncode(self.proc)} between requests")
            self.restart_or_stop()
        self.seq += 1
        body = request_body(self.runner, item["system"], item["user"], max_tokens)
        offset = self.log.size()
        pid = self.proc.pid
        inst_t0 = self.inst["t_start_unix"]
        t_start = time.time()
        res = post(self.port, "/v1/chat/completions", body, timeout)
        t_end = time.time()
        row = {"seq": self.seq, "kind": kind, "scored": kind == "prefill", "prompt_id": item["prompt_id"],
               "prompt_set": item["prompt_set"], "copy": item.get("copy", 0),
               "target_main": item.get("target_main"), "n_prompt_calibrated": item.get("n_prompt_calibrated"),
               "max_tokens": max_tokens, "instance": self.inst["instance"], "server_pid": pid,
               "t_start_unix": t_start, "t_end_unix": t_end, "wall_s": round(t_end - t_start, 4),
               "since_ready_s": round(t_start - self.inst["t_ready_unix"], 3),
               "conditions": self.cond, **extra}
        if res["kind"] == "ok":
            d = res["data"]
            t = d.get("timings") or {}
            u = d.get("usage") or {}
            row.update(outcome="ok", n_prompt_server=u.get("prompt_tokens"), prompt_n=t.get("prompt_n"),
                       prompt_ms=t.get("prompt_ms"), predicted_n=t.get("predicted_n"),
                       finish_reason=(d.get("choices") or [{}])[0].get("finish_reason"))
            row.update(wait_task_facts(self.log, offset, timeout=self.fact_wait))
            row.update(self.segments(row))
            if not row["prefill_logged_complete"]:
                self.fact_misses += 1
                if self.fact_misses >= 3:
                    self.fact_wait = 0.0
            self.write_row(row)
            return row
        row.update(outcome=None, error=res["error"], http_status=res["status"])
        if res["kind"] == "http" and not self.runner.server_exited(self.proc):
            row["outcome"] = "http_error"
            row.update(wait_task_facts(self.log, offset, timeout=0.5))
            self.write_row(row)
            return row
        died = self.wait_death(self.a.death_wait_s if res["kind"] != "timeout" else 0.0)
        if died:
            row["exit_code"] = self.runner.server_returncode(self.proc)
            row["t_death_unix"] = died
        teardown = self.stop(f"{'died' if died else res['kind']} at seq {self.seq}")
        row["teardown_settled"] = teardown.get("settled")
        row.update(task_facts(self.log.text_from(offset)))
        row.update(self.segments(row))
        # A crash: the server died, or it logged a CUDA error, whether the
        # connection broke or the request timed out. A hang: no answer by the
        # timeout and no CUDA error in its log.
        if died or row["error_lines"]:
            row["outcome"] = "crash"
            row["died_by_itself"] = bool(died)
        elif res["kind"] == "timeout":
            row["outcome"] = "hang"
        else:
            row["outcome"] = "conn_error"
        row.update(wait_xid(self.a.kernel_log_cmd, inst_t0 - 2, pid,
                            self.a.xid_wait_s if row["outcome"] == "crash" else 2.0))
        self.crashes += 1
        self.write_row(row)
        self.gate(row)
        self.restart_or_stop()
        return row

    def segments(self, row: dict) -> dict:
        """The batches the server cuts this prompt into at this -ub, whether the
        log agrees, and for a failed request the one it was in."""
        n = row.get("n_prompt_logged") or row.get("n_prompt_server") or row.get("n_prompt_calibrated")
        if not n:
            return {}
        segs = server_segments(n, self.a.ub)
        out = {"n_prompt": n, "ub_effective": self.a.ub or DEFAULT_UB, "segments_expected": segs,
               "largest_segment": largest_segment(n, self.a.ub)}
        starts = row.get("chunk_starts") or []
        if row.get("prefill_logged_complete"):
            out["cuts_match"] = starts == [x[0] for x in segs]
        elif starts:
            out["segment_at_failure"] = next((x for x in segs if x[0] == starts[-1]), [starts[-1], None])
            out["cuts_match"] = starts == [x[0] for x in segs][:len(starts)]
        return out

    def check_driver(self) -> None:
        """Stop unless the driver that holds the locks is alive: without it
        nobody restores a locked clock or zeroed offsets, or stops this."""
        try:
            os.kill(self.driver_pid, 0)
            st = Path(f"/proc/{self.driver_pid}/stat").read_text()
            gone = st[st.rindex(")") + 2] == "Z"          # exited, not yet reaped
        except ProcessLookupError:
            gone = True
        except (PermissionError, OSError, ValueError):
            gone = False
        if gone:
            raise Stop(f"the driver (pid {self.driver_pid}) is gone")

    def wait_death(self, wait_s: float) -> float | None:
        t0 = time.monotonic()
        while True:
            if self.runner.server_exited(self.proc):
                return time.time()
            if time.monotonic() - t0 >= wait_s:
                return None
            time.sleep(0.05)

    def gate(self, row: dict) -> None:
        if not self.a.crash_gate:
            return
        p = subprocess.run(shlex.split(self.a.crash_gate), capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            (self.out / "CRASH_GATE_FAILED").write_text(
                f"after seq {row['seq']}: {self.a.crash_gate} exited {p.returncode}\n{p.stdout}{p.stderr}")
            raise Stop(f"the crash gate failed after seq {row['seq']}", 3)

    def restart_or_stop(self) -> None:
        self.restarts += 1
        if self.restarts > self.a.max_restarts:
            raise Stop(f"{self.a.max_restarts} restarts reached")
        self.start()
        self.prepare()

    # -- thermal state
    def prepare(self) -> None:
        """After each start: warm the card up, if asked."""
        if self.a.thermal != "warm":
            return
        t0 = time.monotonic()
        dec = self.decode_item
        while True:
            temp, clock = gpu_temp_clock()
            if temp is not None and temp >= self.a.warm_temp:
                return
            if time.monotonic() - t0 >= self.a.warm_max_s:
                return
            row = self.request(dec, "warmup", DECODE_MAX_TOKENS, self.a.decode_timeout_s,
                               temp_before_c=temp, gfx_before_mhz=clock)
            if row["outcome"] != "ok":
                return   # request() replaced the server and warmed the new one

    def done(self) -> str | None:
        a = self.a
        if a.requests is not None and self.scored >= a.requests:
            return f"{self.scored} scored requests"
        if a.budget_s is not None and time.time() - self.t0 >= a.budget_s:
            return f"budget of {a.budget_s:g} s"
        if a.max_crashes is not None and self.crashes >= a.max_crashes:
            return f"{self.crashes} crashes"
        return None

    def run(self) -> str:
        hp = harness_prompts(self.runner)
        self.t0 = time.time()
        self.start()
        cal = calibrate(self.port, self.a, hp)
        (self.out / "calibration.json").write_text(json.dumps(cal, indent=1))
        if self.a.expected_counts == "builtin":
            bad = expected_count_problems(cal)
            if bad:
                raise Stop("the server's template and tokenizer do not give Phase E's counts, so the "
                           "synthetic prompts are not fitted: " + "; ".join(bad), 2)
        s, u = hp[DECODE_PROMPT]
        self.decode_item = {"prompt_id": DECODE_PROMPT, "prompt_set": "decode", "system": s, "user": u,
                            "n_prompt_calibrated": cal["decode"][DECODE_PROMPT]["n_prompt_calibrated"]}
        items = items_of(self.a, cal)
        self.prepare()
        block = 0
        while True:
            for pos, item in enumerate(block_order(items, self.a.seed, block)):
                why = self.done()
                if why:
                    return why
                extra = {"block": block, "position": pos}
                if self.a.thermal == "cold":
                    time.sleep(self.a.idle_s)
                    extra["temp_before_c"], extra["gfx_before_mhz"] = gpu_temp_clock()
                if self.a.precede_decode:
                    # the transition needs the decode on the server that takes the prefill
                    for _ in range(3):
                        d = self.request(self.decode_item, "decode", DECODE_MAX_TOKENS,
                                         self.a.decode_timeout_s, block=block, position=pos)
                        if d["outcome"] == "ok":
                            break
                    else:
                        raise Stop("three preceding decodes in a row failed")
                    extra["preceded_by_seq"] = d["seq"]
                self.scored += 1
                self.request(item, "prefill", 1, self.a.request_timeout_s, **extra)
            block += 1


def main(argv: list[str]) -> int:
    a = parse_args(argv)
    if a.check_args:
        print(json.dumps(conditions(a)))
        return 0
    why = locks_held(a.lock, os.environ.get("REPLAY_LOCK_PID"))
    if why:
        print(f"REFUSED: {why}", file=sys.stderr)
        return 2
    bad = foreign_env(os.environ)
    if bad:
        print(f"REFUSED: {', '.join(bad)} in the environment would reach the server unrecorded",
              file=sys.stderr)
        return 2
    out = Path(a.out)
    if not out.is_dir():
        print(f"REFUSED: {out} is not a directory", file=sys.stderr)
        return 2
    if (out / "requests.jsonl").exists():
        print(f"REFUSED: {out} already holds a replay", file=sys.stderr)
        return 2
    runner = load_runner()
    if not runner.SERVER or not runner.TARGET:
        print("REFUSED: LLAMA_SERVER_BIN and MODEL_TARGET must be set", file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    env_rec = {"tool": "bench/prefill_replay.py", "tool_sha256": sha256_file(Path(__file__)),
               "runner_sha256": sha256_file(ROOT / "bench" / "retest_runner.py"),
               "argv": sys.argv, "conditions": conditions(a), "args": vars(a),
               "server_argv": server_argv(runner, a.arm, a.ub), "server_env_added": condition_env(a),
               "port": runner.PORT, "mt_ids": MT_IDS, "decode_prompt": DECODE_PROMPT,
               "chunk_overhead": CHUNK_OVERHEAD, "filler_seed": FILLER_SEED,
               "t_start_unix": time.time(), "python": sys.version}
    (out / "replay_env.json").write_text(json.dumps(env_rec, indent=1))
    # the wrapper its servers are started through, apart from their argv (bench/retest_runner.py `own_spawn`)
    runner.record_launcher(out)
    rp = Replay(a, runner, out)
    code, reason = 0, None
    try:
        reason = rp.run()
    except Stop as e:
        reason = e.args[0]
        code = e.args[1] if len(e.args) > 1 else 1
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
        if rp.proc is not None:
            rp.stop(f"end of run: {reason}")
        summary = {"reason": reason, "exit": code, "scored": rp.scored, "requests": rp.seq,
                   "failures": rp.crashes, "instances": rp.n_inst, "t_end_unix": time.time(),
                   "answered_without_logged_chunks": rp.fact_misses}
        name = "REPLAY_COMPLETE.json" if code == 0 else "REPLAY_STOPPED.json"
        (out / name).write_text(json.dumps(summary, indent=1) + "\n")
        rp.rows_f.close()
        rp.inst_f.close()
    print(f"{'done' if code == 0 else 'stopped'}: {reason}; {rp.scored} scored, {rp.crashes} failures, "
          f"{rp.n_inst} servers", file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
