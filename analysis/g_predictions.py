"""Phase G (MTP at long context): predictions and planning figures.

    python3 analysis/g_predictions.py > analysis/g_predictions_output.md
    python3 analysis/g_predictions.py --pp <pilot dir>/pp.json   (after the load pilot)
    python3 analysis/g_predictions.py --ctx 122880 > analysis/g_predictions_output_122880.md
        the memory fallback's context (122880 or 114688): the prompts' manifest
        of that context (bench/g_prompts_manifest_<ctx>.json), whose last level
        is the top level every figure below uses; --pp goes with it

Nothing here is measured. Every input is read from a file committed in this
repository, named beside the reader that takes it; the script stops if a file
lacks the line it reads. Every output is a derivation under the assumptions
stated with it, not evidence. Adapted from the registration draft's script of
2026-12-07: the levels, the three cost models and the memory items are its;
the prompt counts now come from the built prompts' manifest, the batching from
the default `-ub` (512), and the crash figures from Phase B and the Xid 109
replays of 2026-12-07 and 2026-12-08.

Revised 2026-12-08, before any Phase G run: Phase G runs at stock clocks
(both clock offsets at 0) and at the default `-ub`. Every input here was
measured with the offsets. The ratios (tokens a step, step costs in plain-token
times, Phase B's retention) are assumed to carry over to stock clocks; the
absolute figures (Phase A's rate, Phase B's pp512 rates) enter only the cost
and the limits, which the load pilot's prompt times replace. The replay of
2026-12-08 (`results/diag/xid_replay_20261208_*`, added with
`docs/xid_findings.md`'s section "The clock offsets, 2026-12-08") gives the
only crash count at stock clocks; no crash rate for this phase's prompts is
derived from it.

With `--pp`, the prompt-processing seconds the load pilot measured (a JSON
object {arm: {level: [seconds, ...]}}, written by the pilot's control) replace
the planning scenarios in the cost and limit sections. That output goes into
the addendum that records the pilot, before the run.

Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from a_report import t_quantile  # noqa: E402

PREREG = "PREREGISTRATION.md"
B_REPORT = "analysis/b_report_b_20261205_191636.md"
B_EXTRA = "analysis/b_extra_b_20261205_191636.md"
A_MORE = "analysis/a_more_a_20261205_144004.md"
A_REPORT = "analysis/a_report_a_20261205_144004.md"
E_MORE = "analysis/e_more_e1_20261207_065552.md"
MANIFEST = "bench/g_prompts_manifest.json"
SOURCES = "bench/g_sources.json"
REPLAY = "results/diag/xid_replay_*/requests.jsonl"


def tracked(pattern: str) -> list[str]:
    """The files git tracks under ROOT that match a glob pattern, so that the output
    depends on the commit and not on results left untracked in a checkout (a load
    pilot's directory before its run is committed, say). Outside a git work tree,
    the files the pattern matches."""
    import fnmatch
    import subprocess
    try:
        top = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
                             capture_output=True, check=True, text=True).stdout.strip()
        if Path(top).resolve() != Path(ROOT).resolve():
            raise OSError("ROOT is not the top of its own work tree")
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--", "results"],
                             capture_output=True, check=True).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        files = [p.relative_to(ROOT).as_posix() for p in (Path(ROOT) / "results").rglob("*") if p.is_file()]
    else:
        files = [f for f in out.split("\0") if f]
    # fnmatch's * crosses "/", so a pattern reads the same whichever list it filters
    return sorted(str(ROOT / f) for f in files if fnmatch.fnmatch(f, pattern))
A_LOG = "results/a_20261205_144004/sq1/server_logs/spec-mtpe-n2__rep1.log"
D3_LOG = "results/d3_20261207_020901/retry_spec-mtpe-n2-c8_rep5/server_logs/spec-mtpe-n2-c8__rep0.log"
PEAK_NGRAM = "results/pilot/dload_20261206_190629/on/ngram-cache__rep0.json"
PEAK_E1_N2 = "results/pilot/eload_20261207_063650/e1/spec-mtpe-n2__rep0.json"
PEAK_D3_N2C8 = "results/pilot/dload_20261206_190629/on/spec-mtpe-n2-c8__rep0.json"
RUNNER = "bench/retest_runner.py"

ARMS = {"baseline": None, "spec-mtpe-n1": 1, "spec-mtpe-n2": 2}
BLOCKS = 6
GEN = 512
UB = 512                      # the server's default; Phase G passes no -ub (revision of 2026-12-08)
N_BATCH = 2048                # the server's default, as in every phase
CKPT = (4 + UB, 4)            # tools/server/server-context.cpp:4490 at a274a3948
HANG_CHUNKS = (150, 340)      # docs/xid_findings.md: failures at main chunks 150 to 340 at the default -ub
SCEN_MARGIN = 2.0             # a planning scenario: twice Phase B's prompt times (assumed)
# the registered limits ("Hang"): the three lower levels', and the top level's, whatever -c gives it
LOW_LIMITS = {1024: 120, 16384: 120, 65536: 180}
TOP_LIMIT = 300
FALLBACK = {131072: 130048, 122880: 121856, 114688: 113664}
MARGIN_MIB = 512
ALPHA = 0.05
OVERHEAD_ARMRUN = 30.0        # s: start (ready in 12 to 14 s in Phase A's pilot), warm-up, teardown; assumed
# the load pilot's requests; None is the top level
PILOT = [("b1", 1024), ("b1", 16384), ("b1", 65536), ("b1", None), ("c1", None), ("b2", None),
         ("b1", 16384)]
DOC_ORDER = ["b1", "c1", "b2", "c2", "b3", "c3", "b4", "c4"]
LEVEL_ROWS = [0, 2, 1, 3, 2, 0, 3, 1]


# ------------------------------------------------------------- reading ----
def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def grab(rel: str, pattern: str, flags: int = re.M) -> re.Match:
    m = re.search(pattern, read(rel), flags)
    if not m:
        raise SystemExit(f"{rel}: no line matches {pattern!r}")
    return m


def grab_all(rel: str, pattern: str, flags: int = re.M) -> list:
    got = re.findall(pattern, read(rel), flags)
    if not got:
        raise SystemExit(f"{rel}: no line matches {pattern!r}")
    return got


def section(rel: str, heading: str) -> str:
    """The text under one '## ' heading of a report, up to the next."""
    t = read(rel)
    i = t.find("\n## " + heading)
    if i < 0:
        raise SystemExit(f"{rel}: no section '{heading}'")
    j = t.find("\n## ", i + 1)
    return t[i:j if j > 0 else len(t)]


def phase_b():
    rates_t = section(B_REPORT, "Rates, mean over rounds")
    got = re.findall(r"^\| f16 \| (\d+) \| (\d+) \| ([0-9.]+) \| ([0-9.]+) \|", rates_t, re.M)
    if len(got) != 5:
        raise SystemExit(f"{B_REPORT}: the rates table does not give five f16 depths")
    rates = {int(d): (float(tg), float(pp)) for d, _, tg, pp in got}
    rounds_set = {int(r) for _, r, _, _ in got}
    ret = {0: 1.0}
    ret.update({int(d): float(r) for d, r in grab_all(B_REPORT, r"^\| f16 \| (\d+) \| tg128 \| \d+ \| ([0-9.]+) \|")})
    kv = float(grab(B_REPORT, r"^\| 131072 \| tg128 \| \d+ \| ([0-9.]+) \|").group(1))
    counted = int(grab(B_REPORT, r"^# Phase B, \S+: (\d+) counted").group(1))
    failed = len(grab_all(B_REPORT, r"^- not counted: (\S+)"))
    rows = grab_all(PREREG, r"^\| round \d, (\S+) at (\d+) \| [^|]+ \| [^|]+ \| ([^|]+) \|$")
    xids = [sorted({int(x) for x in re.findall(r"\b(\d+)\b", r[2])}) for r in rows]
    peaks = {int(d): int(p) for d, p in grab_all(B_EXTRA, r"^- d(\d+)_f16: (\d+)$")}
    if len(rounds_set) != 1:
        raise SystemExit(f"{B_REPORT}: f16 depths counted in different numbers of rounds")
    rounds = rounds_set.pop()
    return rates, ret, kv, counted, failed, xids, peaks, rounds


def phase_a():
    rows = {a: tuple(float(x) for x in v) for a, *v in grab_all(
        A_MORE, r"^\| (spec-mtpe-n[12]) \| \d+ \| \d+ \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|")}
    tau = {1: rows["spec-mtpe-n1"][1], 2: rows["spec-mtpe-n2"][1]}         # (n - 1) / steps
    ratio = {1: rows["spec-mtpe-n1"][3], 2: rows["spec-mtpe-n2"][3]}
    cost = {1: rows["spec-mtpe-n1"][4], 2: rows["spec-mtpe-n2"][4]}        # n / steps / ratio
    base = float(grab(A_REPORT, r"No-speculation request rates: [0-9.]+ to [0-9.]+ tok/s, mean ([0-9.]+)\.").group(1))
    m = grab(PREREG, r"Prompt processing takes ([0-9.]+) to\s+([0-9.]+) times as long with MTP")
    ppf = (float(m.group(1)) + float(m.group(2))) / 2
    m = grab(PREREG, r"^\| 1 \| ([0-9.]+) \| ([0-9.]+) to ([0-9.]+) \| [0-9.]+ \| [0-9.]+ \|$")
    return tau, ratio, cost, base, ppf, (float(m.group(2)), float(m.group(3)))


def phase_e():
    plain = float(grab(E_MORE, r"^A plain token: ([0-9.]+) ms").group(1))
    rows = {a: tuple(float(x) for x in v) for a, *v in grab_all(
        E_MORE, r"^\| (spec-mtpe-n[12]) \| \d+ \| \d+ \| ([0-9.]+) \| [0-9.]+ \| ([0-9.]+) \| ([0-9.]+) \|")}
    return plain, rows


def replay():
    """The Xid 109 replays' scored prefills (the CUDA_LAUNCH_BLOCKING run left out), by session
    (the run directory's date), -ub and clock offsets (`conditions.offsets_zeroed`; the runs of
    2026-12-07 predate the field and ran as booted): prefills, failures, the largest prompt and
    the largest piece of a prefill, and how many prefills logged the computed batch starts."""
    out: dict[tuple[str, int, bool], dict] = {}
    files = tracked(REPLAY)
    if not files:
        raise SystemExit(f"{REPLAY}: no replay results")
    for f in files:
        m = re.search(r"xid_replay_(\d{8})_", f)
        if not m:
            raise SystemExit(f"{f}: no session date in the run's name")
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            c = r.get("conditions", {})
            if not r.get("scored") or r.get("kind") != "prefill" or c.get("launch_blocking"):
                continue
            ub = c.get("ub") or 512
            o = out.setdefault((m.group(1), ub, bool(c.get("offsets_zeroed"))),
                               {"n": 0, "fail": 0, "cuts": 0, "max_n": 0, "max_piece": 0})
            o["n"] += 1
            o["fail"] += r.get("outcome") != "ok"
            o["cuts"] += r.get("cuts_match") is True
            o["max_n"] = max(o["max_n"], r.get("n_prompt") or 0)
            o["max_piece"] = max([o["max_piece"]] + [min(x, ub) for x in r.get("chunks") or []])
    if not any(z for _, _, z in out):
        raise SystemExit(f"{REPLAY}: no run with the clock offsets at 0; the runs of 2026-12-08 "
                         "(results/diag/xid_replay_20261208_*) are needed")
    return out


def memory_items():
    def mib(rel, what):
        return [float(x) for x in grab_all(rel, what + r" = +([0-9.]+) MiB")]
    a = {"kv": mib(A_LOG, r"CUDA0 KV buffer size"), "rs": mib(A_LOG, r"CUDA0 RS buffer size"),
         "compute": mib(A_LOG, r"CUDA0 compute buffer size"), "rot": mib(A_LOG, r"CUDA0 rotation buffer size")}
    d3 = {"kv": mib(D3_LOG, r"CUDA0 KV buffer size"), "rs": mib(D3_LOG, r"CUDA0 RS buffer size"),
          "compute": mib(D3_LOG, r"CUDA0 compute buffer size")}
    total = int(grab(A_LOG, r"CUDA0   : NVIDIA GeForce RTX 3090 \((\d+) MiB").group(1))
    peaks = {k: json.loads(read(p))["load_pilot"]["peak_mib"]
             for k, p in (("ngram", PEAK_NGRAM), ("e1_n2", PEAK_E1_N2), ("d3_n2c8", PEAK_D3_N2C8))}
    m = grab(RUNNER, r"peaks at (\d+) MiB of (\d+) - (\d+) MiB spare, and\n# allocations of (\d+) MiB have still failed")
    return a, d3, total, peaks, tuple(int(x) for x in m.groups())


# ------------------------------------------------------------- helpers ----
def interp(table: dict[int, float], d: float) -> float:
    ks = sorted(table)
    if d <= ks[0]:
        return table[ks[0]]
    for a, b in zip(ks, ks[1:]):
        if d <= b:
            return table[a] + (table[b] - table[a]) * (d - a) / (b - a)
    a, b = ks[-2], ks[-1]
    return table[b] + (table[b] - table[a]) * (d - b) / (b - a)


def poisson_cdf(k: int, lam: float) -> float:
    if k < 0:
        return 0.0
    term = s = math.exp(-lam)
    for i in range(1, k + 1):
        term *= lam / i
        s += term
    return min(s, 1.0)


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), in logs, for large n."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                                 + i * lp + (n - i) * lq) for i in range(0, k + 1)))


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for k failures in n, by bisection."""
    a = (1 - conf) / 2

    def bisect(below):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if below(mid) else (lo, mid)
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else bisect(lambda p: 1 - binom_cdf(k - 1, n, p) < a)
    upper = 1.0 if k == n else bisect(lambda p: binom_cdf(k, n, p) > a)
    return lower, upper


def own_cause_p(k_arm: int, a_arm: int, k_base: int, a_base: int) -> float:
    """The crash rule's test: one-sided exact binomial of the arm's share of the two arms'
    own-cause crashes, against its share of the prompt tokens they sent (a_arm, a_base)."""
    n = k_arm + k_base
    return 1.0 if n == 0 else binom_sf(k_arm, n, a_arm / (a_arm + a_base))


def williams(n: int) -> list[list[int]]:
    """The runner's construction (bench/retest_runner.py, williams_square), before shuffling;
    for odd n the second square is the first with each row reversed."""
    first, lo, hi = [], 0, n - 1
    while lo <= hi:
        first.append(lo)
        lo += 1
        if lo <= hi:
            first.append(hi)
            hi -= 1
    rows = [[(x + i) % n for x in first] for i in range(n)]
    return rows if n % 2 == 0 else rows + [r[::-1] for r in rows]


def adjacent_pairs(rows):
    c: dict[tuple[int, int], int] = {}
    for r in rows:
        for a, b in zip(r, r[1:]):
            c[(a, b)] = c.get((a, b), 0) + 1
    return c


def ubatches(n: int, u: int, ub: int = UB) -> list[int]:
    """Every ubatch of a fresh prompt of n tokens: batches end at the user message's start u,
    every n_batch tokens, and CKPT tokens before the end; llama_decode cuts each into ub pieces."""
    cuts = [0, u]
    end_bulk = n - CKPT[0]
    stop = end_bulk if end_bulk > u else n - CKPT[1]
    p = u
    while p < stop:
        p = min(p + N_BATCH, stop)
        cuts.append(p)
    if end_bulk > u:
        cuts.append(n - CKPT[1])
    cuts.append(n)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        size = b - a
        while size > ub:
            out.append(ub)
            size -= ub
        if size:
            out.append(size)
    return out


# --------------------------------------------------------------- model ----
class Model:
    def __init__(self):
        (self.b_rates, self.ret, self.kv_ratio, self.b_counted, self.b_failed, self.b_xids,
         self.b_peaks, self.b_rounds) = phase_b()
        self.tau, self.a_ratio, self.cost, self.base_rate, self.pp_mtp, self.a_ci1 = phase_a()
        self.e_plain, self.e_rows = phase_e()
        self.models = {
            "M1 shared": lambda n: (11 + n) / 10,
            "M2 per query": lambda n: (11 * (n + 1) + n) / 10,
            "M3 per pass": lambda n: n + 2,
        }
        self.split = {"M1 shared": (lambda n: n / 10, lambda n: 11 / 10),
                      "M2 per query": (lambda n: n / 10, lambda n: 11 * (n + 1) / 10),
                      "M3 per pass": (lambda n: n, lambda n: 2)}

    def x(self, depth: float) -> float:
        """x': extra time of a plain token at the middle of the decode after `depth` prompt
        tokens, in depth-0 plain tokens, from Phase B's f16 tg128 retention. Below 4,096 cells
        decode takes the dense kernel, as at depth 0, so it is taken as 0."""
        if depth < 4096:
            return 0.0
        return 1.0 / interp(self.ret, depth + GEN / 2) - 1.0

    def ratio(self, n, depth, m):
        x = self.x(depth)
        return self.tau[n] * (1 + x) / (self.cost[n] + self.models[m](n) * x)

    def step(self, n, depth, m):
        x = self.x(depth)
        return (self.cost[n] + self.models[m](n) * x) / (1 + x)

    def fill_s(self, p: int, mtp: bool, factor: float) -> float:
        pp = {d: v[1] for d, v in self.b_rates.items()}
        t, d = 0.0, 0
        while d < p:
            u = min(512, p - d)
            t += u / interp(pp, d)
            d += u
        return t * factor * (self.pp_mtp if mtp else 1.0)

    def decode_s(self, depth, n, m="M2 per query"):
        base = self.base_rate / (1 + self.x(depth))
        return GEN / (base if n is None else base * self.ratio(n, depth, m))


def overhead_req(n_tokens: int) -> float:
    return 1.0 + 1.5 * n_tokens / 100_000      # assumed: HTTP, template, tokenising


def manifest_for(ctx: int) -> str:
    """The prompts' manifest of a run at -c ctx (bench/g_prompts.py's manifest_path)."""
    if ctx not in FALLBACK:
        raise SystemExit(f"--ctx {ctx} is not one of {', '.join(map(str, FALLBACK))}")
    return MANIFEST if ctx == 131072 else MANIFEST.replace(".json", f"_{ctx}.json")


def logged_batches(logs: list[Path], records: list[Path]) -> str:
    """What the tracked server logs show of the batches: the longest logged prompt
    (`task.n_tokens`) and, once one is long enough to show the split at n - CKPT[0],
    how many tracked request records of Phase G's arms that carry `batch_starts_ok`
    logged the batch starts computed from the source."""
    longest = max((int(x) for p in logs
                   for x in re.findall(r"task\.n_tokens = (\d+)", p.read_text(encoding="utf-8", errors="replace"))),
                  default=0)
    split, bulk = CKPT[0] + 24, CKPT[0] + 24 + N_BATCH
    head = (f"The longest prompt in this repository's server logs (`results/**/server_logs/*.log`, "
            f"`task.n_tokens`) has {longest} tokens")
    if longest <= split:
        return (f"{head}: no logged prompt is long enough to show the split at n - {CKPT[0]} (it needs more than "
                f"{split}) or a {N_BATCH}-token batch. These batches are read from the source, and the load pilot "
                "checks them.")
    shows = (f"long enough to show the split at n - {CKPT[0]} (it needs more than {split}) "
             + (f"and a {N_BATCH}-token batch (more than {bulk})" if longest > bulk
                else f"but not a {N_BATCH}-token batch (it needs more than {bulk})"))
    rows = []
    for p in records:
        text = p.read_text(encoding="utf-8", errors="replace")
        if '"batch_starts_ok"' not in text:
            continue
        # a run that checks batch starts records a bool; Phase H's h100, which has no
        # manifest to check them against, records None, and is not counted
        rec = json.loads(text)
        # Phase G's arms alone: Phase J's, on the #33778 build and Phase G's prompts, check them too,
        # and a later phase's records leave this line, part of Phase G's plan, as it was
        if rec.get("arm") not in ARMS:
            continue
        rows += [r for r in rec.get("rows", [])
                 if isinstance(r.get("batch_starts_ok"), bool) and r.get("batch_starts") is not None]
    if not rows:
        return f"{head}, {shows}. No tracked request record compares its logged batch starts with the computed ones."
    ok = sum(1 for r in rows if r["batch_starts_ok"] is True)
    big = [r for r in rows if (r.get("expected_tokens") or 0) > bulk]
    ok_big = sum(1 for r in big if r["batch_starts_ok"] is True)
    return (f"{head}, {shows}. In the request records these results track (`batch_starts_ok` in "
            f"`results/**/*__rep*.json`), {ok} of {len(rows)} requests logged the batch starts read from the "
            f"source, {ok_big} of the {len(big)} with more than {bulk} tokens among them.")


# ---------------------------------------------------------------- main ----
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pp", help="the load pilot's prompt-processing seconds, {arm: {level: [s, ...]}}")
    ap.add_argument("--ctx", type=int, default=131072, help="the run's -c: 131072, or the memory fallback's "
                    "122880 or 114688, whose manifest gives the top level")
    args = ap.parse_args(argv)
    M = Model()
    manifest = manifest_for(args.ctx)
    man_bytes = (ROOT / manifest).read_bytes()
    man = json.loads(man_bytes)
    src = json.loads(read(SOURCES))
    levels = man["lengths"]
    # the top level is the manifest's last, and must be the one -c gives
    top = levels[-1]
    if levels[:-1] != sorted(LOW_LIMITS) or top != FALLBACK[args.ctx]:
        raise SystemExit(f"{manifest}: levels {levels}, not {sorted(LOW_LIMITS)} and {FALLBACK[args.ctx]}, "
                         f"the top level of -c {args.ctx}")
    LIMITS = {**LOW_LIMITS, top: TOP_LIMIT}
    pilot = [(lab, top if L is None else L) for lab, L in PILOT]
    docs = [d["id"] for d in src["documents"]]
    books = [d for d in docs if d.startswith("book-")]
    code = [d for d in docs if d.startswith("code-")]
    label = {f"b{i + 1}": d for i, d in enumerate(books)} | {f"c{i + 1}": d for i, d in enumerate(code)}
    prompts = {(p["doc"], p["length"]): p for p in man["prompts"]}
    assert len(prompts) == len(docs) * len(levels) == 32
    n_on = {k: p["n_tokens"]["on"] for k, p in prompts.items()}
    u_on = {k: p["user_start"]["on"] for k, p in prompts.items()}
    mean_n = {L: sum(n_on[(d, L)] for d in docs) / len(docs) for L in levels}

    print("# Phase G: predictions and planning figures (derivations, not evidence)\n")
    print("Inputs: " + ", ".join(f"`{x}`" for x in (B_REPORT, B_EXTRA, A_MORE, A_REPORT, E_MORE, PREREG,
                                                     manifest, SOURCES, REPLAY)) + ", and the server logs and "
          "pilot records named in the memory section.\n")

    # ------------------------------------------------------- material ----
    print("## The prompts\n")
    print(f"`{manifest}`: sha256 {hashlib.sha256(man_bytes).hexdigest()}, {len(man['prompts'])} prompts, "
          f"lengths {', '.join(f'{L:,}' for L in levels)}, tokenizer identity {man['tokenizer_identity'][:12]}..., "
          f"system \"{man['system']}\".\n")
    print("| label | document | kind | final passage, tokens | " + " | ".join(f"tokens at {L:,}" for L in levels) + " |")
    print("|---|---|---|---|" + "---|" * len(levels))
    for lab, d in label.items():
        dd = man["documents"][d]
        print(f"| {lab} | {d} | {dd['kind']} | {dd['passage_tokens']} | "
              + " | ".join(f"{n_on[(d, L)]:,}" for L in levels) + " |")
    print("\nTokens with thinking on (the template's default, no `chat_template_kwargs`).")
    for L in levels:
        xs = [n_on[(d, L)] for d in docs]
        print(f"- {L:,}: {min(xs):,} to {max(xs):,}, mean {mean_n[L]:,.0f}; {L - max(xs)} to {L - min(xs)} under the level")
    print(f"- every arm-run: {sum(n_on.values()):,} prompt tokens; the run, {len(ARMS)} arms x {BLOCKS} blocks: "
          f"{len(ARMS) * BLOCKS * sum(n_on.values()) / 1e6:.2f} M")
    pt = [man["documents"][d]["passage_tokens"] for d in docs]
    print(f"- final passages: {min(pt)} to {max(pt)} tokens")

    # ------------------------------------------ batches at the default -ub ----
    sm = man["server_model"]
    assert (sm["n_batch"], sm["n_ubatch"], tuple(sm["checkpoint_offsets"])) == (N_BATCH, UB, CKPT), sm
    avoid = tuple(man["avoid_partial_ubatch"])
    print(f"\n## Prompt batches at -ub {UB} (the default)\n")
    print(f"n_batch {N_BATCH}; a batch ends at the user message's start, every {N_BATCH} tokens, and "
          f"{CKPT[0]} and {CKPT[1]} tokens before the prompt's end; each batch is cut into pieces of at most {UB}. "
          f"The manifest's server model is the same (n_batch {sm['n_batch']}, n_ubatch {sm['n_ubatch']}, "
          f"checkpoint offsets {sm['checkpoint_offsets'][0]} and {sm['checkpoint_offsets'][1]}).\n")
    worst = 0
    partial = set()
    starts_ok = True
    for k in sorted(n_on):
        ub = ubatches(n_on[k], u_on[k])
        assert sum(ub) == n_on[k]
        assert [x for x in ub if x != UB] == prompts[k]["partial_ubatches"]["on"], k
        worst = max(worst, max(ub))
        partial.update(x for x in ub if x != UB)
        starts_ok &= u_on[k] == 24
    tails = sorted(partial)
    print(f"- user message starts at token 24 in every prompt: {'yes' if starts_ok else 'NO'}")
    print(f"- largest piece over all 32 prompts: {worst}; pieces other than {UB}: "
          + ", ".join(str(x) for x in tails if x < HANG_CHUNKS[0])
          + f" and {min(x for x in tails if x >= HANG_CHUNKS[0])} to {tails[-1]} ({len(tails)} sizes), "
          "as the manifest's `partial_ubatches` give them")
    print(f"- pieces in {HANG_CHUNKS[0]} to {HANG_CHUNKS[1]} (the main chunks that hung at the default -ub, "
          f"with the offsets): {'none' if not any(HANG_CHUNKS[0] <= x <= HANG_CHUNKS[1] for x in tails) else 'SOME'}; "
          f"in the prompt build's AVOID range {avoid[0]} to {avoid[1]}: "
          f"{'none' if not any(avoid[0] <= x <= avoid[1] for x in tails) else 'SOME'}")
    for L in levels:
        k = (books[0], L)
        ub = ubatches(n_on[k], u_on[k])
        n = n_on[k]
        bulk = list(range(24 + N_BATCH, n - CKPT[0], N_BATCH))
        starts = "0, 24, " + (f"{bulk[0]:,} to {bulk[-1]:,} every {N_BATCH}, " if bulk else "") \
            + f"{n - CKPT[0]:,}, {n - CKPT[1]:,}"
        print(f"- {k[0]} at {L:,} ({n:,} tokens): {len(ub)} pieces, {sum(1 for x in ub if x == UB)} of {UB}; "
              f"batch starts {starts}")
    full = {L: sum(sum(1 for x in ubatches(n_on[(d, L)], u_on[(d, L)]) if x == UB) for d in docs) / len(docs)
            for L in levels}
    print(f"- full pieces of {UB} per prompt, mean by level: " + ", ".join(f"{L:,}: {full[L]:,.1f}" for L in levels))
    print("\n" + logged_batches([Path(p) for p in tracked("results/*server_logs/*.log")],
                                [Path(p) for p in tracked("results/*__rep*.json")]))

    # ------------------------------------------------------ order ----
    print("\n## Order of the 32 requests in every arm-run\n")
    sq4 = williams(4)
    print("Williams square over the levels (the runner's construction): "
          + " / ".join(" ".join(str(x) for x in r) for r in sq4) + "; levels numbered 0 to 3 = "
          + ", ".join(f"{L:,}" for L in levels) + ".\n")
    for lab, row in zip(DOC_ORDER, LEVEL_ROWS):
        print(f"- {lab} ({label[lab]}), row {row}: " + ", ".join(f"{levels[x]:,}" for x in sq4[row]))
    for g in "bc":
        pos = {lv: [] for lv in range(4)}
        for lab, row in zip(DOC_ORDER, LEVEL_ROWS):
            if lab[0] == g:
                for i, lv in enumerate(sq4[row]):
                    pos[lv].append(i)
        print(f"- {g}: positions of each level within its documents: "
              + ", ".join(f"{levels[lv]:,} {sorted(p)}" for lv, p in pos.items()))
    pairs = adjacent_pairs([sq4[r] for r in LEVEL_ROWS])
    print(f"- ordered pairs of levels adjacent within a document: {len(pairs)} kinds, each {sorted(set(pairs.values()))} times")
    sq3 = williams(3)
    p3 = adjacent_pairs(sq3)
    print(f"- arms: two 3 x 3 squares, rows {sq3}; ordered pairs of arms adjacent: {len(p3)} kinds, "
          f"each {sorted(set(p3.values()))} times; each arm first in {sum(1 for r in sq3 if r[0] == 0)} of the 6 rows")

    # ------------------------------------------------- context cost ----
    print("\n## Context cost of a plain token, from Phase B (f16 tg128, random token ids)\n")
    print("Phase B f16 tg128 retention: " + ", ".join(f"{d:,}: {r:.4f}" for d, r in sorted(M.ret.items()))
          + f"; f16 over q8_0 in tg128 at 131,072: {M.kv_ratio:.4f}. Phase A's no-speculation rate {M.base_rate} tok/s.\n")
    print("| level | mean prompt tokens | decode middle | x' | baseline rate, tok/s | retention against 1,024 |")
    print("|---|---|---|---|---|---|")
    for L in levels:
        x = M.x(mean_n[L])
        print(f"| {L:,} | {mean_n[L]:,.0f} | {mean_n[L] + GEN / 2:,.0f} | {x:.4f} | {M.base_rate / (1 + x):.1f} | {1 / (1 + x):.3f} |")
    # the fallback's top levels below this run's
    lower = [t for t in FALLBACK.values() if t < top]
    for t in lower:
        print(f"- fallback top level {t:,} (counts taken as 50 under it): x' {M.x(t - 50):.4f}")

    # ----------------------------------------------------- predictions ----
    print("\n## Ratio to no speculation, interaction with 1,024, step cost\n")
    print(f"Phase A, held fixed: tokens a step (n - 1)/steps {M.tau[1]:.4f} and {M.tau[2]:.4f}; step cost n / steps / "
          f"ratio {M.cost[1]:.3f} and {M.cost[2]:.3f}; ratio to no speculation {M.a_ratio[1]} and {M.a_ratio[2]}.\n")
    print(f"| model | depth | R at 1,024 | R at 16,384 | R at 65,536 | R at {top:,} | e at 16,384 | e at 65,536 | e at {top:,} |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m in M.models:
        for n in (1, 2):
            rs = [M.ratio(n, mean_n[L], m) for L in levels]
            print(f"| {m} | {n} | " + " | ".join(f"{r:.3f}" for r in rs) + " | "
                  + " | ".join(f"{r / rs[0]:.3f}" for r in rs[1:]) + " |")
    if lower:
        shift = max(abs(M.ratio(n, t - 50, m) - M.ratio(n, mean_n[top], m)) / M.ratio(n, mean_n[1024], m)
                    for m in M.models for n in (1, 2) for t in lower)
        print(f"\nLargest change of an interaction when the top level falls to "
              f"{' or '.join(f'{t:,}' for t in lower)}: {shift:.3f}")
    print(f"\n| model | depth | S at 1,024 | S at 65,536 | S at {top:,} | S({top:,}) / S(1,024) |")
    print("|---|---|---|---|---|---|")
    for m in M.models:
        for n in (1, 2):
            s = [M.step(n, mean_n[L], m) for L in (1024, 65536, top)]
            print(f"| {m} | {n} | {s[0]:.3f} | {s[1]:.3f} | {s[2]:.3f} | {s[2] / s[0]:.3f} |")
    print(f"\nDepth 2 over depth 1, and its value at {top:,} over its value at 1,024:")
    for m in M.models:
        a = [M.ratio(2, mean_n[L], m) / M.ratio(1, mean_n[L], m) for L in levels]
        print(f"- {m}: " + ", ".join(f"{L:,}: {v:.3f}" for L, v in zip(levels, a)) + f"; {a[-1] / a[0]:.3f}")
    print("\nThe time split each model predicts (rho: growth from 1,024 over the growth of a plain token's time):\n")
    print("| model | rho_draft, depth 1 / 2 | rho_rest, depth 1 / 2 | sum, depth 1 / 2 |")
    print("|---|---|---|---|")
    for m, (fd, fr) in M.split.items():
        print(f"| {m} | {fd(1):.1f} / {fd(2):.1f} | {fr(1):.1f} / {fr(2):.1f} | {fd(1) + fr(1):.1f} / {fd(2) + fr(2):.1f} |")
    x13 = M.x(mean_n[top])
    tg0 = M.b_rates[0][0]
    print(f"\nAt {top:,} a plain token grows by x' = {x13:.4f} plain tokens, {1000 * x13 / tg0:.3f} ms at Phase B's "
          f"depth-0 tg128 ({tg0} tok/s). Phase E: plain token {M.e_plain} ms; depth 1 step {M.e_rows['spec-mtpe-n1'][0]}, "
          f"drafting {M.e_rows['spec-mtpe-n1'][1]}; depth 2 step {M.e_rows['spec-mtpe-n2'][0]}, drafting {M.e_rows['spec-mtpe-n2'][1]} ms.")

    # ------------------------------------------------------- precision ----
    lo, hi = M.a_ci1
    q = t_quantile(1 - 0.0125 / 2, 39)
    sd = (math.log(hi) - math.log(lo)) / 2 / q * math.sqrt(40)
    print(f"\n## Precision\n\nSpread of a prompt's log ratio implied by Phase A's depth-1 98.75 % interval "
          f"({lo:.4f} to {hi:.4f}, 40 prompts): at most {sd:.4f}.")
    hw = t_quantile(1 - 0.0125 / 2, 7) * sd / math.sqrt(8)
    print(f"- 8 documents: 98.75 % half-width about {100 * (math.exp(hw) - 1):.1f} % of a level's ratio (document term alone)")
    print(f"- under M3, depth 1 at {top:,}: ratio {M.ratio(1, mean_n[top], 'M3 per pass'):.3f}, lower bound near "
          f"{M.ratio(1, mean_n[top], 'M3 per pass') / math.exp(hw):.3f}; at 65,536 {M.ratio(1, mean_n[65536], 'M3 per pass'):.3f}")

    # ---------------------------------------------------------- crashes ----
    rep = replay()
    print("\n## Crashes: what is known, and at which clocks\n")
    print(f"Xid 109 replays (`{REPLAY}`, the CUDA_LAUNCH_BLOCKING run left out), scored prefills by session, "
          "-ub and clock offsets (as booted: +100 graphics, +800 memory transfer rate; the runs of 2026-12-07 "
          "predate the record and ran as booted); exact 95 % intervals (Clopper-Pearson). Every replay sent "
          "the `baseline` server short prompts.\n")
    print("| session | -ub | offsets | prefills | failed | 95 % interval | longest prompt | largest piece | "
          "batch starts as computed |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (day, ub, zero), o in sorted(rep.items()):
        lo, hi = clopper_pearson(o["fail"], o["n"])
        print(f"| {day} | {ub if ub != UB else 'default'} | {'0, 0' if zero else 'as booted'} | {o['n']:,} | "
              f"{o['fail']} | {lo:.4f} to {hi:.4f} | {o['max_n']} | {o['max_piece']} | {o['cuts']:,} |")
    zn = sum(o["n"] for (_, _, z), o in rep.items() if z)
    zf = sum(o["fail"] for (_, _, z), o in rep.items() if z)
    zmax_n = max(o["max_n"] for (_, _, z), o in rep.items() if z)
    any_piece = max(o["max_piece"] for o in rep.values())
    zhi = clopper_pearson(zf, zn)[1]
    print(f"\nAt stock clocks (both offsets at 0): {zf} of {zn:,} prefills failed, exact 95 % upper bound "
          f"{zhi:.4f} a request. Those prompts had at most {zmax_n} tokens, and no prefill in any replay had a "
          f"piece above {any_piece} tokens; every prompt of this phase passes pieces of {UB} (mean "
          + ", ".join(f"{full[L]:,.1f} at {L:,}" for L in levels)
          + "). No crash rate for this phase's prompts is derived from the replays.")
    b_tok = M.b_rounds * 2 * sum(d + 6 * 512 for d in M.b_rates)
    non109 = sum(1 for x in M.b_xids if x != [109])
    print(f"Phase B, with the offsets: {M.b_failed} of {M.b_counted + M.b_failed} llama-bench attempts failed (Xids "
          f"{'; '.join(', '.join(map(str, x)) for x in M.b_xids)}), {non109} without an Xid 109, over about "
          f"{b_tok / 1e6:.2f} M prompt tokens (each invocation's fill plus six pp512 runs). No figure exists for "
          "these faults at stock clocks.")
    first = len(ARMS) * BLOCKS * len(prompts)
    print(f"\n{first} first attempts in the run, {first // len(ARMS)} per arm.")

    print("\n### The crash rule's test (own-cause crashes, an MTP arm against the baseline)\n")
    att = BLOCKS * len(prompts)
    print(f"One-sided exact binomial of the arm's share of the two arms' own-cause crashes, against its share of "
          f"the prompt tokens they sent; failing when p < {ALPHA}. With equal shares ({att} requests each), the fewest crashes that make an arm "
          "failing, by the baseline's count:")
    for kb in range(0, 4):
        ka = next(k for k in range(0, 60) if own_cause_p(k, att, kb, att) < ALPHA)
        print(f"- baseline {kb}: {ka} (p {own_cause_p(ka, att, kb, att):.4f}; {ka - 1} gives {own_cause_p(ka - 1, att, kb, att):.4f})")

    def flag_prob(lam_arm, lam_base):
        tot = 0.0
        for kb in range(0, 40):
            pb = math.exp(-lam_base) * lam_base ** kb / math.factorial(kb) if lam_base > 0 else (1.0 if kb == 0 else 0.0)
            if pb < 1e-12:
                continue
            ka = next(k for k in range(0, 200) if own_cause_p(k, att, kb, att) < ALPHA)
            tot += pb * (1 - poisson_cdf(ka - 1, lam_arm))
        return tot
    host = non109 / b_tok * sum(n_on.values()) * BLOCKS
    print(f"\nHost faults without Xid 109 at Phase B's rate, measured with the offsets: {host:.2f} expected per arm "
          "over the run. Probability that an arm is made failing, with its own-cause rate per attempt added to "
          "the host's; the first column is the host adding none, the second Phase B's rate as a scenario:\n")
    print("| own-cause rate per attempt | host rate 0 | host rate at Phase B's (with the offsets) |")
    print("|---|---|---|")
    for r in (0.0, 0.01, 0.02, 0.03, 0.05):
        print(f"| {r:.2f} | {flag_prob(r * att, 0.0):.3f} | {flag_prob(host + r * att, host):.3f} |")

    # ------------------------------------------------- times and limits ----
    print(f"\n## Request times and limits at -ub {UB}\n")
    print(f"Prefill from Phase B's f16 pp512 rates by depth (llama-bench, pieces of 512, measured with the "
          f"offsets) as they are, and those prompt times multiplied by {SCEN_MARGIN:g} as a margin (assumed); decode from Phase A's "
          "rate, also with the offsets. Neither was measured at stock clocks; the load pilot measures the prompt "
          "times.")
    scen = {"Phase B pp512 as it is": 1.0, f"x {SCEN_MARGIN:.0f}": SCEN_MARGIN}
    pilot_pp = None
    if args.pp:
        pilot_pp = json.loads(Path(args.pp).read_text(encoding="utf-8"))
        print(f"\nPilot prompt times from `{args.pp}` replace the scenarios.")

    def fill(arm, L, factor):
        if pilot_pp is not None:
            vals = pilot_pp[arm][str(L)]
            return sum(vals) / len(vals), max(vals)
        f = M.fill_s(round(mean_n[L]), ARMS[arm] is not None, factor)
        return f, f

    def request(arm, L, factor, worst=False):
        f = fill(arm, L, factor)[1 if worst else 0]
        return f + M.decode_s(mean_n[L], ARMS[arm]) + overhead_req(round(mean_n[L]))

    rows = scen.items() if pilot_pp is None else [("pilot", None)]
    by_rule = {}
    for name, factor in rows:
        print(f"\n{name}:\n")
        print("| level | fill, baseline s | fill, depth 2 s | slowest request s | limit s | limit over slowest | limit by the registered rule |")
        print("|---|---|---|---|---|---|---|")
        for L in levels:
            slow = max(request(a, L, factor, worst=True) for a in ARMS)
            pmax = max(fill(a, L, factor)[1] for a in ARMS)
            dec = 1.5 * GEN / (M.base_rate / (1 + M.x(mean_n[L])))
            rule = LIMITS[L] if pmax <= LIMITS[L] / 3 else 60 * math.ceil(3 * (pmax + dec) / 60)
            by_rule[L] = rule
            print(f"| {L:,} | {fill('baseline', L, factor)[0]:.1f} | {fill('spec-mtpe-n2', L, factor)[0]:.1f} | "
                  f"{slow:.1f} | {LIMITS[L]} | {LIMITS[L] / slow:.1f} | {rule} |")
    if pilot_pp is not None:
        # the one form bench/run_d.sh reads from the pilot's addendum (bench/G_HARNESS.md, bench/run_d.sh's item 1)
        print("\nThe limits by the registered rule, as the pilot's addendum states them, on a line of its own:\n")
        print("`BENCH_REQUEST_LIMITS=" + ",".join(f"{L}:{by_rule[L]}" for L in levels) + "`")
    name, factor = ("Phase B pp512 as it is", 1.0) if pilot_pp is None else ("pilot", None)
    print(f"\nSeconds from an arm-run's first request to the end of each document, in the run's order "
          f"(prefill {name}; warm-up not included):\n")
    for a in ARMS:
        t, ends = 0.0, []
        for lab, row in zip(DOC_ORDER, LEVEL_ROWS):
            t += sum(request(a, levels[x], factor) for x in sq4[row])
            ends.append(f"{lab} {t:,.0f}")
        print(f"- {a}: " + ", ".join(ends))

    # ----------------------------------------------------------- cost ----
    print("\n## Cost\n")
    print(f"Decode from the M2 model; {OVERHEAD_ARMRUN:.0f} s an arm-run and 1 + 1.5 s per 100,000 prompt tokens a "
          "request for everything else (assumed). Before crashes.\n")
    print("| prefill | arm-runs, min (baseline / depth 1 / depth 2) | block, min | six blocks, h | load pilot, min |")
    print("|---|---|---|---|---|")
    for name, factor in rows:
        ar = {a: (OVERHEAD_ARMRUN + sum(request(a, L, factor) for L in levels) * len(docs)) / 60 for a in ARMS}
        block = sum(ar.values())
        pil = sum(OVERHEAD_ARMRUN + sum(request(a, L, factor) for _, L in pilot) for a in ARMS) / 60
        print(f"| {name} | {' / '.join(f'{v:.1f}' for v in ar.values())} | {block:.1f} | {BLOCKS * block / 60:.2f} | {pil:.1f} |")
    name, factor = ("Phase B pp512 as it is", 1.0) if pilot_pp is None else ("pilot", None)
    mean_req = {L: sum(request(a, L, factor) for a in ARMS) / len(ARMS) for L in levels}
    print(f"\nA crash, resumed, costs a restart and the request again, taken as {OVERHEAD_ARMRUN:.0f} s and 1.5 requests "
          f"(prefill {name}): " + ", ".join(f"{(OVERHEAD_ARMRUN + 1.5 * mean_req[L]) / 60:.1f} min at {L:,}"
                                            for L in levels)
          + ". No number of crashes is planned: no rate for these prompts at stock clocks exists.")

    # ---------------------------------------------------------- memory ----
    a, d3, total, peaks, note = memory_items()
    print("\n## Memory, one slot, f16 target K/V (MiB)\n")
    cells = 131072
    kv_t = 10 * cells * 512 * 2 * 2 / 2**20
    idx_t = 10 * cells * 256 * 2 / 2**20
    kv_d = cells * 512 * 2 * 2 / 2**20
    idx_d = cells * 256 * 2 / 2**20
    per_cell = (kv_t + idx_t + kv_d + idx_d) / cells
    q8_16k = a["kv"][0] + a["kv"][1]
    d_tgt = kv_t + idx_t - q8_16k
    d_dft = kv_d + idx_d - (a["kv"][2] + a["kv"][3])
    growth = (M.b_peaks[131072] - M.b_peaks[0]) - (kv_t + idx_t)
    rot = sum(a["rot"][:2])
    base = {"n-gram pilot": peaks["ngram"] + d_tgt + growth - rot, "Phase B llama-bench at 131,072": M.b_peaks[131072]}
    depth2 = {"e1 pilot depth 2": peaks["e1_n2"] + d_tgt + d_dft + 2 * growth - rot,
              "D3 pilot depth 2 at 8 x 16,384": peaks["d3_n2c8"] + (kv_t + idx_t - (d3["kv"][0] + d3["kv"][1]))
              - (d3["rs"][0] - a["rs"][0]) - (d3["compute"][0] - (a["compute"][0] + growth))
              - (d3["compute"][1] - (a["compute"][1] + growth)) - rot}
    print(f"CUDA reports {total:,} MiB (`{A_LOG}`). Anchors: peaks {peaks} (`load_pilot.peak_mib`); Phase B f16 "
          f"peaks {M.b_peaks[0]:,} at depth 0 and {M.b_peaks[131072]:,} at 131,072, so the compute buffers grow about "
          f"{growth:.0f} beyond the K/V. Target K/V and indexer at 131,072 cells, f16: {kv_t + idx_t:,.0f}; draft: {kv_d + idx_d:,.0f}. "
          f"The anchors ran at the default -ub ({UB}), as this phase does.\n")
    print(f"Each 8,192 cells of -c: {per_cell * 8192:.0f} MiB (target and draft K/V and indexer).\n")
    print(f"| -c | top level | baseline estimate | depth 2 estimate | depth 2 left of {total:,} | at least {MARGIN_MIB} left |")
    print("|---|---|---|---|---|---|")
    for c, top in FALLBACK.items():
        cut = per_cell * (cells - c)
        cut_b = (kv_t + idx_t) / cells * (cells - c)
        b = [v - cut_b for v in base.values()]
        d = [v - cut for v in depth2.values()]
        print(f"| {c:,} | {top:,} | {min(b):,.0f} to {max(b):,.0f} | {min(d):,.0f} to {max(d):,.0f} | "
              f"{total - max(d):,.0f} to {total - min(d):,.0f} | {'yes' if total - max(d) >= MARGIN_MIB else 'no'} |")
    print(f"\nThe margin: `{RUNNER}` records a peak of {note[0]:,} MiB of {note[1]:,} ({note[2]} spare) at which "
          f"{note[3]} MiB allocations still failed; against CUDA's {total:,} that peak leaves {total - note[0]}. The "
          "runner's peak sampler reads every 0.5 s and misses transients.")

    # ----------------------------------------------------------- pilot ----
    print("\n## The load pilot's requests\n")
    print("Per arm, in this order: " + ", ".join(f"{lab} ({label[lab]}) at {L:,}" for lab, L in pilot)
          + "; the second 16,384-token request of b1 checks that nothing is reused.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
