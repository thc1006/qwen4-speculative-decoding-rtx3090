"""Phase G (MTP at long context): predictions and planning figures.

    python3 analysis/g_predictions.py > analysis/g_predictions_output.md
    python3 analysis/g_predictions.py --pp <pilot dir>/pp.json   (after the load pilot)

Nothing here is measured. Every input is read from a file committed in this
repository, named beside the reader that takes it; the script stops if a file
lacks the line it reads. Every output is a derivation under the assumptions
stated with it, not evidence. Adapted from the registration draft's script of
2026-12-07: the levels, the three cost models and the memory items are its;
the prompt counts now come from the built prompts' manifest, the batching from
`-ub 128`, and the crash figures from Phase B and the Xid 109 replay.

With `--pp`, the prompt-processing seconds the load pilot measured (a JSON
object {arm: {level: [seconds, ...]}}, written by the pilot's control) replace
the planning scenarios in the cost and limit sections. That output goes into
the addendum that records the pilot, before the run.

Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import glob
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
A_LOG = "results/a_20261205_144004/sq1/server_logs/spec-mtpe-n2__rep1.log"
D3_LOG = "results/d3_20261207_020901/retry_spec-mtpe-n2-c8_rep5/server_logs/spec-mtpe-n2-c8__rep0.log"
PEAK_NGRAM = "results/pilot/dload_20261206_190629/on/ngram-cache__rep0.json"
PEAK_E1_N2 = "results/pilot/eload_20261207_063650/e1/spec-mtpe-n2__rep0.json"
PEAK_D3_N2C8 = "results/pilot/dload_20261206_190629/on/spec-mtpe-n2-c8__rep0.json"
RUNNER = "bench/retest_runner.py"

ARMS = {"baseline": None, "spec-mtpe-n1": 1, "spec-mtpe-n2": 2}
BLOCKS = 6
GEN = 512
UB = 128                      # every arm's -ub in Phase G (docs/xid_findings.md)
N_BATCH = 2048                # the server's default, as in every phase
CKPT = (4 + UB, 4)            # tools/server/server-context.cpp:4490 at a274a3948
HANG_512 = (150, 340)         # docs/xid_findings.md: failures at main chunks 150 to 340 at the default -ub
LIMITS = {1024: 120, 16384: 120, 65536: 180, 130048: 300}
FALLBACK = {131072: 130048, 122880: 121856, 114688: 113664}
MARGIN_MIB = 512
ALPHA = 0.05
OVERHEAD_ARMRUN = 30.0        # s: start (ready in 12 to 14 s in Phase A's pilot), warm-up, teardown; assumed
PILOT = [("b1", 1024), ("b1", 16384), ("b1", 65536), ("b1", 130048), ("c1", 130048), ("b2", 130048),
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
    """-ub 128 and default slices of the Xid 109 replay (the CUDA_LAUNCH_BLOCKING run left out):
    prefills, failures, full 128-token ubatches processed, and per-token prefill time by prompt."""
    out = {ub: {"n": 0, "fail": 0, "pieces": 0, "cuts": 0} for ub in (128, 512)}
    per_tok: dict[str, dict[int, list[float]]] = {}
    files = sorted(glob.glob(str(ROOT / REPLAY)))
    if not files:
        raise SystemExit(f"{REPLAY}: no replay results")
    for f in files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            c = r.get("conditions", {})
            if not r.get("scored") or r.get("kind") != "prefill" or c.get("launch_blocking"):
                continue
            ub = c.get("ub") or 512
            o = out[ub]
            o["n"] += 1
            o["fail"] += r.get("outcome") != "ok"
            o["pieces"] += sum(x // ub for x in r.get("chunks") or [])
            o["cuts"] += r.get("cuts_match") is True
            if r.get("outcome") == "ok" and r.get("prompt_ms") and r.get("prompt_n"):
                per_tok.setdefault(r["prompt_id"], {}).setdefault(ub, []).append(r["prompt_ms"] / r["prompt_n"])
    ratios = []
    for v in per_tok.values():
        if v.get(128) and v.get(512):
            ratios.append(median(v[128]) / median(v[512]))
    return out, ratios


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
def median(xs):
    s = sorted(xs)
    k = len(s) // 2
    return s[k] if len(s) % 2 else (s[k - 1] + s[k]) / 2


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


def poisson_ci(k: int, conf: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) interval for a Poisson count, by bisection."""
    a = (1 - conf) / 2

    def bisect(below):
        lo, hi = 0.0, 1e4
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if below(mid) else (lo, mid)
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else bisect(lambda lam: 1 - poisson_cdf(k - 1, lam) < a)
    upper = bisect(lambda lam: poisson_cdf(k, lam) > a)
    return lower, upper


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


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


# ---------------------------------------------------------------- main ----
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pp", help="the load pilot's prompt-processing seconds, {arm: {level: [s, ...]}}")
    args = ap.parse_args(argv)
    M = Model()
    man_bytes = (ROOT / MANIFEST).read_bytes()
    man = json.loads(man_bytes)
    src = json.loads(read(SOURCES))
    levels = man["lengths"]
    assert levels == sorted(LIMITS), (levels, sorted(LIMITS))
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
                                                     MANIFEST, SOURCES, REPLAY)) + ", and the server logs and "
          "pilot records named in the memory section.\n")

    # ------------------------------------------------------- material ----
    print("## The prompts\n")
    print(f"`{MANIFEST}`: sha256 {hashlib.sha256(man_bytes).hexdigest()}, {len(man['prompts'])} prompts, "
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

    # ------------------------------------------------- batches at -ub 128 ----
    print(f"\n## Prompt batches at -ub {UB}\n")
    print(f"n_batch {N_BATCH}; a batch ends at the user message's start, every {N_BATCH} tokens, and "
          f"{CKPT[0]} and {CKPT[1]} tokens before the prompt's end; each batch is cut into pieces of at most {UB}.\n")
    worst = 0
    partial = set()
    starts_ok = True
    for k in sorted(n_on):
        ub = ubatches(n_on[k], u_on[k])
        assert sum(ub) == n_on[k]
        worst = max(worst, max(ub))
        partial.update(x for x in ub if x != UB)
        starts_ok &= u_on[k] == 24
    tails = sorted(partial)
    print(f"- user message starts at token 24 in every prompt: {'yes' if starts_ok else 'NO'}")
    print(f"- largest piece over all 32 prompts: {worst}; pieces other than {UB}: {tails[0]} to {tails[-1]} "
          f"({len(tails)} sizes)")
    print(f"- pieces in {HANG_512[0]} to {HANG_512[1]} (the sizes that hung at the default -ub): "
          f"{'none' if worst < HANG_512[0] else 'SOME'}")
    for L in levels:
        k = (books[0], L)
        ub = ubatches(n_on[k], u_on[k])
        print(f"- {k[0]} at {L:,} ({n_on[k]:,} tokens): {len(ub)} pieces, {sum(1 for x in ub if x == UB)} of {UB}; "
              f"batch starts 0, 24, then every {N_BATCH} to {n_on[k] - CKPT[0]:,}, {n_on[k] - CKPT[0]:,}, {n_on[k] - CKPT[1]:,}")
    full = {L: sum(sum(1 for x in ubatches(n_on[(d, L)], u_on[(d, L)]) if x == UB) for d in docs) / len(docs)
            for L in levels}
    print("- full pieces of 128 per prompt, mean by level: " + ", ".join(f"{L:,}: {full[L]:,.1f}" for L in levels))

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
    for t in (121856, 113664):
        print(f"- fallback top level {t:,} (counts taken as 50 under it): x' {M.x(t - 50):.4f}")

    # ----------------------------------------------------- predictions ----
    print("\n## Ratio to no speculation, interaction with 1,024, step cost\n")
    print(f"Phase A, held fixed: tokens a step (n - 1)/steps {M.tau[1]:.4f} and {M.tau[2]:.4f}; step cost n / steps / "
          f"ratio {M.cost[1]:.3f} and {M.cost[2]:.3f}; ratio to no speculation {M.a_ratio[1]} and {M.a_ratio[2]}.\n")
    print("| model | depth | R at 1,024 | R at 16,384 | R at 65,536 | R at 130,048 | e at 16,384 | e at 65,536 | e at 130,048 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m in M.models:
        for n in (1, 2):
            rs = [M.ratio(n, mean_n[L], m) for L in levels]
            print(f"| {m} | {n} | " + " | ".join(f"{r:.3f}" for r in rs) + " | "
                  + " | ".join(f"{r / rs[0]:.3f}" for r in rs[1:]) + " |")
    shift = max(abs(M.ratio(n, t - 50, m) - M.ratio(n, mean_n[130048], m)) / M.ratio(n, mean_n[1024], m)
                for m in M.models for n in (1, 2) for t in (121856, 113664))
    print(f"\nLargest change of an interaction when the top level falls to 121,856 or 113,664: {shift:.3f}")
    print("\n| model | depth | S at 1,024 | S at 65,536 | S at 130,048 | S(130,048) / S(1,024) |")
    print("|---|---|---|---|---|---|")
    for m in M.models:
        for n in (1, 2):
            s = [M.step(n, mean_n[L], m) for L in (1024, 65536, 130048)]
            print(f"| {m} | {n} | {s[0]:.3f} | {s[1]:.3f} | {s[2]:.3f} | {s[2] / s[0]:.3f} |")
    print("\nDepth 2 over depth 1, and its value at 130,048 over its value at 1,024:")
    for m in M.models:
        a = [M.ratio(2, mean_n[L], m) / M.ratio(1, mean_n[L], m) for L in levels]
        print(f"- {m}: " + ", ".join(f"{L:,}: {v:.3f}" for L, v in zip(levels, a)) + f"; {a[-1] / a[0]:.3f}")
    print("\nThe time split each model predicts (rho: growth from 1,024 over the growth of a plain token's time):\n")
    print("| model | rho_draft, depth 1 / 2 | rho_rest, depth 1 / 2 | sum, depth 1 / 2 |")
    print("|---|---|---|---|")
    for m, (fd, fr) in M.split.items():
        print(f"| {m} | {fd(1):.1f} / {fd(2):.1f} | {fr(1):.1f} / {fr(2):.1f} | {fd(1) + fr(1):.1f} / {fd(2) + fr(2):.1f} |")
    x13 = M.x(mean_n[130048])
    tg0 = M.b_rates[0][0]
    print(f"\nAt 130,048 a plain token grows by x' = {x13:.4f} plain tokens, {1000 * x13 / tg0:.3f} ms at Phase B's "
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
    print(f"- under M3, depth 1 at 130,048: ratio {M.ratio(1, mean_n[130048], 'M3 per pass'):.3f}, lower bound near "
          f"{M.ratio(1, mean_n[130048], 'M3 per pass') / math.exp(hw):.3f}; at 65,536 {M.ratio(1, mean_n[65536], 'M3 per pass'):.3f}")

    # ---------------------------------------------------------- crashes ----
    rep, pp_ratios = replay()
    print("\n## Crashes: planning figures\n")
    r128, r512 = rep[128], rep[512]
    print(f"Xid 109 replay (`{REPLAY}`, the CUDA_LAUNCH_BLOCKING run left out): default -ub {r512['fail']} of "
          f"{r512['n']} prefills failed; -ub {UB} {r128['fail']} of {r128['n']}, over {r128['pieces']:,} full pieces of {UB}. "
          f"At -ub {UB} the logged batch starts were 0, 24, n - {CKPT[0]} and n - {CKPT[1]} as computed in "
          f"{r128['cuts']} of {r128['n']} prefills (`cuts_match`).")
    b_tok = M.b_rounds * 2 * sum(d + 6 * 512 for d in M.b_rates)
    non109 = sum(1 for x in M.b_xids if x != [109])
    print(f"Phase B: {M.b_failed} of {M.b_counted + M.b_failed} llama-bench attempts failed (Xids "
          f"{'; '.join(', '.join(map(str, x)) for x in M.b_xids)}), {non109} without an Xid 109, over about "
          f"{b_tok / 1e6:.2f} M prompt tokens (each invocation's fill plus six pp512 runs).\n")
    run_tok = len(ARMS) * BLOCKS * sum(n_on.values())
    first = len(ARMS) * BLOCKS * len(prompts)
    print("| scenario | rate | expected in the run | 95 % range | per first attempt at 130,048 |")
    print("|---|---|---|---|---|")
    h = r128["fail"] / r128["pieces"]
    hl, hh = (x / r128["pieces"] for x in poisson_ci(r128["fail"]))
    pieces_run = len(ARMS) * BLOCKS * sum(full[L] * len(docs) for L in levels)
    p_top = 1 - math.exp(-h * full[130048])
    print(f"| replay at -ub {UB}, per full piece | {h:.2e} | {h * pieces_run:.1f} | {hl * pieces_run:.1f} to "
          f"{hh * pieces_run:.1f} | {p_top:.3f} |")
    for lab, k in (("Phase B, every failure, per prompt token", M.b_failed), ("Phase B, without Xid 109, per prompt token", non109)):
        rate = k / b_tok
        cl, ch = poisson_ci(k)
        print(f"| {lab} | {rate * 1e6:.2f} per M | {rate * run_tok:.1f} | {cl / b_tok * run_tok:.1f} to "
              f"{ch / b_tok * run_tok:.1f} | {1 - math.exp(-rate * mean_n[130048]):.3f} |")
    print(f"\n{first} first attempts in the run, {first // len(ARMS)} per arm. Neither scenario is a measurement of "
          f"this design. The replay's {r128['fail']} failures at -ub {UB} all came at one prompt, so a rate per piece is a "
          f"planning figure only.")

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
    print(f"\nHost faults without Xid 109 at Phase B's rate: {host:.2f} expected per arm over the run. Probability "
          "that an arm is made failing, with its own-cause rate per attempt added to the host's:\n")
    print("| own-cause rate per attempt | host rate 0 | host rate at Phase B's |")
    print("|---|---|---|")
    for r in (0.0, 0.01, 0.02, 0.03, 0.05):
        print(f"| {r:.2f} | {flag_prob(r * att, 0.0):.3f} | {flag_prob(host + r * att, host):.3f} |")

    # ------------------------------------------------- times and limits ----
    print("\n## Prefill at -ub 128, request times and limits\n")
    fac = math.exp(sum(math.log(x) for x in pp_ratios) / len(pp_ratios))
    print(f"Replay: per-token prefill time at -ub {UB} over the default, median per prompt, {len(pp_ratios)} prompts of "
          f"150 to 450 tokens: geometric mean {fac:.3f} ({min(pp_ratios):.3f} to {max(pp_ratios):.3f}). Short prompts at "
          "depth 0; how the factor runs at long context is what the load pilot measures.")
    scen = {"Phase B pp512 as it is": 1.0, f"x {fac:.2f} (replay)": fac, f"x {2 * fac:.2f}": 2 * fac}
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
    for name, factor in rows:
        print(f"\n{name}:\n")
        print("| level | fill, baseline s | fill, depth 2 s | slowest request s | limit s | limit over slowest | limit by the registered rule |")
        print("|---|---|---|---|---|---|---|")
        for L in levels:
            slow = max(request(a, L, factor, worst=True) for a in ARMS)
            pmax = max(fill(a, L, factor)[1] for a in ARMS)
            dec = 1.5 * GEN / (M.base_rate / (1 + M.x(mean_n[L])))
            rule = LIMITS[L] if pmax <= LIMITS[L] / 3 else 60 * math.ceil(3 * (pmax + dec) / 60)
            print(f"| {L:,} | {fill('baseline', L, factor)[0]:.1f} | {fill('spec-mtpe-n2', L, factor)[0]:.1f} | "
                  f"{slow:.1f} | {LIMITS[L]} | {LIMITS[L] / slow:.1f} | {rule} |")

    # ----------------------------------------------------------- cost ----
    print("\n## Cost\n")
    print(f"Decode from the M2 model; {OVERHEAD_ARMRUN:.0f} s an arm-run and 1 + 1.5 s per 100,000 prompt tokens a "
          "request for everything else (assumed).\n")
    print("| prefill | arm-runs, min (baseline / depth 1 / depth 2) | block, min | six blocks, h | load pilot, min |")
    print("|---|---|---|---|---|")
    for name, factor in rows:
        ar = {a: (OVERHEAD_ARMRUN + sum(request(a, L, factor) for L in levels) * len(docs)) / 60 for a in ARMS}
        block = sum(ar.values())
        pil = sum(OVERHEAD_ARMRUN + sum(request(a, L, factor) for _, L in PILOT) for a in ARMS) / 60
        print(f"| {name} | {' / '.join(f'{v:.1f}' for v in ar.values())} | {block:.1f} | {BLOCKS * block / 60:.2f} | {pil:.1f} |")
    name, factor = (f"x {fac:.2f} (replay)", fac) if pilot_pp is None else ("pilot", None)
    mean_req = {L: sum(request(a, L, factor) for a in ARMS) / len(ARMS) for L in levels}
    print(f"\nA crash, resumed, costs a restart and the request again, taken as {OVERHEAD_ARMRUN:.0f} s and 1.5 requests "
          f"(prefill {name}):")
    for lab, per_req in (("the replay's rate per piece", lambda L: 1 - math.exp(-h * full[L])),
                         ("Phase B's rate, every failure", lambda L: 1 - math.exp(-M.b_failed / b_tok * mean_n[L]))):
        k = sum(per_req(L) * len(ARMS) * BLOCKS * len(docs) for L in levels)
        extra = sum(per_req(L) * len(ARMS) * BLOCKS * len(docs) * (OVERHEAD_ARMRUN + 1.5 * mean_req[L]) for L in levels)
        print(f"- {lab}: about {k:.0f} crashes, +{extra / 3600:.2f} h")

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
          f"The anchors ran at the default -ub; at -ub {UB} the compute buffers are expected to be smaller (not measured), "
          "so these are taken as upper estimates.\n")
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
    print("Per arm, in this order: " + ", ".join(f"{lab} ({label[lab]}) at {L:,}" for lab, L in PILOT)
          + "; the second 16,384-token request of b1 checks that nothing is reused.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
