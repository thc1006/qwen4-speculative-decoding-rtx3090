"""Phase A's reading, as PREREGISTRATION.md fixes it.

    python3 analysis/a_report.py results/a_<stamp>
    python3 analysis/a_report.py results/a2_<stamp> results/a_<stamp>   (A2, with the
        decision for phases run after A2, from both)

One session: a Williams square of six arms (baseline, baseline-b, MTP depth 1
to 4), six blocks, each arm-run a fresh server answering MT-Bench's 40 first
turns, then one retry of each arm-run that failed. At temperature 0 an arm's
text for a prompt is fixed, so the prompts carry the variation in text; each
arm-run's timing offset is shared by its 40 requests, so the blocks carry the
variation in timing. Both enter the interval.

L(a, p): for arm a and prompt p, the mean over blocks of the log decode rate
(predicted_n / predicted_ms) minus the mean log rate of the block's baselines
for p. D(a, b): for block b, the mean over prompts of the same difference.
The estimate is the mean of L over prompts; its standard error combines the
spread of L over prompts and of D over blocks, with Welch-Satterthwaite degrees
of freedom.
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

BASES = ("baseline", "baseline-b")
MTP = ("spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n3", "spec-mtpe-n4")
ARMS = BASES + MTP
DEPTH = {a: int(a[-1]) for a in MTP}
REPEATS = 6
SEEDS = {20261206: "A", 20261207: "A2"}
COMMIT = "a274a3948"
NOISE_BOUND = 0.01
NEAR_BEST = math.log(0.98)
WORTH_IT = math.log(1.01)
MIN_BLOCKS = 4
MAX_PROMPTS_OUT = 4
MIN_TOKENS = 32      # revised before the run: a request counts if it ended by length or stop with this many
ALPHA = 0.05
EXTRA = ["-cram", "0", "--no-cache-prompt", "-ctkd", "f16", "-ctvd", "f16",
         "--spec-draft-p-min", "0", "--spec-draft-sampling", "greedy"]
COMMON = ["-ngl", "999", "-c", "16384", "--jinja", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
          "--no-webui", "-lv", "4", "--fit", "off", "-ot", "per_layer_token_embd=CPU",
          "--load-mode", "none", "--lazy-mode", "off"] + EXTRA
ARM_FLAGS = {"baseline": [], "baseline-b": []} | {
    a: ["--spec-draft-n-max", str(DEPTH[a]), "--spec-draft-n-min", "1", "--spec-type", "draft-mtp"]
    for a in MTP}
PREDICTED = {1: (0.97, 1.25), 2: (0.96, 1.33), 3: (0.84, 1.23), 4: (0.71, 1.11)}  # a_predictions.py
TARGET_NAME = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PROMPT_SET_SHA = "ed1fbce2e36a5fb50f65bf1b4ea5af416f9ca1ffd64ddf4a66e8603d43f71819"   # mtbench40
MANIFEST = {"prompt_set": "mtbench40", "n_prompts": 40, "prompt_set_sha256": PROMPT_SET_SHA,
            "max_tokens": 512, "logprobs": False, "cache_prompt": "off", "concurrency": 1,
            "engram": "copy", "threads": 8, "pin_cpus": "0-7", "think": "on", "ignore_eos": False,
            "ctx": "16384", "fit": False, "hardcap_arms": [], "log_args": ["-lv", "4"],
            "server_extra": EXTRA, "pin_slots": True, "common_args": COMMON, "poll": None,
            "cpu_strict": None, "arm_env": {}, "flavor": "master"}


def argv_of(man, arm):
    """The server's whole argv as the runner builds it for the registered run."""
    return (["taskset", "-c", "0-7", man.get("server_bin"), "-m", man.get("target"),
             "--host", "127.0.0.1", "--port", "18131", "-t", "8", "-tb", "8", "--parallel", "1"]
            + COMMON + ARM_FLAGS.get(arm, ["?"]))


def manifest_problems(man, where, extra):
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}"
           for k, v in (MANIFEST | extra).items() if man.get(k) != v]
    if Path(man.get("target") or "").name != TARGET_NAME:
        out.append(f"{where} target is {man.get('target')!r}")
    return out


# ---- t distribution ---------------------------------------------------------
def t_cdf(t: float, df: float) -> float:
    """Student t CDF via the regularised incomplete beta."""
    if t == 0:
        return 0.5
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5

    def betacf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1.0 - qab * x / qap
        d = 1.0 / d
        h = d
        for m in range(1, 400):
            m2 = 2 * m
            aa = m * (b - m) * x / ((a + m2) * (qam + m2))
            d = 1.0 / (1.0 + aa * d)
            c = 1.0 + aa / c
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 / (1.0 + aa * d)
            c = 1.0 + aa / c
            de = d * c
            h *= de
            if abs(de - 1.0) < 1e-13:
                break
        return h

    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b + lbeta)
    ib = front * betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * betacf(b, a, 1 - x) / b
    return 1 - 0.5 * ib if t > 0 else 0.5 * ib


def t_quantile(q: float, df: float) -> float:
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < q else (lo, mid)
    return (lo + hi) / 2


def combined(per_prompt: list[float], per_block: list[float]):
    """Mean over prompts, a standard error with both components, and its df."""
    P, B = len(per_prompt), len(per_block)
    m = st.mean(per_prompt)
    vp = st.variance(per_prompt) / P if P > 1 else 0.0
    vb = st.variance(per_block) / B if B > 1 else 0.0
    se = math.sqrt(vp + vb)
    den = (vp ** 2 / (P - 1) if P > 1 else 0) + (vb ** 2 / (B - 1) if B > 1 else 0)
    df = (se ** 4 / den) if den > 0 else max(P - 1, 1)
    return m, se, df


def interval(m, se, df, level):
    q = t_quantile(1 - (1 - level) / 2, df)
    return m - q * se, m + q * se


# ---- reading -----------------------------------------------------------------
def tz_of(run: Path):
    env = run / "env.txt"
    m = re.search(r"^date: \S+([+-]\d\d:\d\d)$", env.read_text(), re.M) if env.exists() else None
    return dt.datetime.strptime(m.group(1).replace(":", ""), "%z").tzinfo if m else None


def kernel_xids(run: Path):
    """Every Xid line as (time, pid, code, line), or None if the kernel log was
    not read. Only code 109 makes a crash a host fault; all are described."""
    kf = run / "kernel.log"
    if not kf.exists():
        return None
    txt = kf.read_text()
    if "-- No entries --" not in txt and not re.search(r"^\d{4}-\d\d-\d\dT", txt, re.M):
        return None
    out = []
    for line in txt.splitlines():
        code = re.search(r"Xid \(PCI:[^)]*\): (\d+),", line)
        if "Xid" in line and not code:
            out.append((None, None, None, line))   # described, never a host fault
        elif code:
            m = re.search(r"pid=(\d+)", line)
            try:
                t = dt.datetime.fromisoformat(line.split()[0]).timestamp()
            except ValueError:
                t = None
            out.append((t, int(m.group(1)) if m else None, int(code.group(1)), line))
    return out


def armrun(res, man, n_prompts, lib0):
    """(counted, why not, failure) for one arm-run record. `failure` is 'crash'
    or 'collapse', the two kinds that count against a depth, or None."""
    if res is None:
        return False, "no file", None
    rows = res.get("rows") or []
    arm = res.get("arm")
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
    if len(rows) != n_prompts:
        return False, f"{len(rows)} of {n_prompts} prompts answered", None
    if any(not (r.get("predicted_n", 0) > 0 and r.get("predicted_ms", 0) > 0) for r in rows):
        return False, "a request with no tokens or no decode time", None
    drafted = sum(r.get("draft_n", 0) for r in rows)
    accepted = sum(r.get("draft_n_accepted", 0) for r in rows)
    if arm in MTP and (drafted == 0 or accepted / drafted < 0.01):
        return False, f"acceptance collapsed, {accepted}/{drafted}", "collapse"
    if arm in BASES and drafted != 0:
        return False, f"a baseline that drafted {drafted} tokens", None
    return True, "", None


def load(run: Path):
    d = run / "sq1"
    problems, notes = [], []
    man = json.loads((d / "manifest.json").read_text())
    problems += manifest_problems(man, "sq1", {"order_mode": "williams", "repeats": REPEATS,
                                               "arms": ARM_FLAGS})
    phase = SEEDS.get(man.get("schedule_seed"))
    if phase is None:
        problems.append(f"schedule seed {man.get('schedule_seed')} is not a registered one")
    runner = Path(__file__).resolve().parents[1] / "bench" / "retest_runner.py"
    if man.get("runner_sha256") != hashlib.sha256(runner.read_bytes()).hexdigest():
        notes.append("the runner that ran is not byte-identical to bench/retest_runner.py in this tree")
    if (d / "RUN_FAILED.json").exists():
        for p in json.loads((d / "RUN_FAILED.json").read_text()).get("problems", []):
            notes.append(f"sq1 RUN_FAILED: {p}")
            if "model file changed" in p:
                problems.append(p)
    elif not (d / "RUN_COMPLETE.json").exists():
        problems.append("sq1 has neither RUN_COMPLETE.json nor RUN_FAILED.json")
    n_prompts = man["n_prompts"]
    raw = {}
    for rep in range(REPEATS):
        for arm in ARMS:
            f = d / f"{arm}__rep{rep}.json"
            raw[(rep, arm, "first")] = json.loads(f.read_text()) if f.exists() else None
            rd = run / f"retry_{arm}_rep{rep}"
            if (rd / f"{arm}__rep0.json").exists():
                rman = json.loads((rd / "manifest.json").read_text()) if (rd / "manifest.json").exists() else {}
                rp = manifest_problems(rman, rd.name, {"order_mode": "cyclic", "repeats": 1,
                                                       "arms": {arm: ARM_FLAGS[arm]}})
                if (rd / "RUN_FAILED.json").exists():
                    rp += [f"{rd.name}: {p}" for p in json.loads((rd / "RUN_FAILED.json").read_text())
                           .get("problems", []) if "model file changed" in p]
                if rp:
                    problems.extend(rp)
                raw[(rep, arm, "retry")] = json.loads((rd / f"{arm}__rep0.json").read_text())
    # the libraries hashed when the run started, before any server
    lib0 = man.get("server_lib_sha256")
    if not lib0:
        problems.append("the manifest holds no library hashes to compare arm-runs with")
    xids = kernel_xids(run)
    if xids is None:
        notes.append("kernel.log is missing or unreadable: Xid lines were not checked")
        if any(r and r.get("crashed") and r.get("arm") in MTP for r in raw.values()):
            problems.append("an MTP arm-run crashed and the kernel log could not be read, so "
                            "a host fault cannot be told from a crash of the depth")
    cells, failures = {}, {a: [] for a in MTP}
    for rep in range(REPEATS):
        for arm in ARMS:
            use = None
            for attempt in ("first", "retry"):
                if (rep, arm, attempt) not in raw:
                    continue
                res = raw[(rep, arm, attempt)]
                ok, why, kind = armrun(res, man, n_prompts, lib0)
                host = False
                # Xid 109 (CTX SWITCH TIMEOUT), the code L3 saw, also under other
                # programs. An illegal memory access in the server logs 13, 31 or
                # 43, and that is the depth's own crash.
                if kind == "crash" and xids and res and res.get("server_pid"):
                    host = any(p == res["server_pid"] and c == 109 for _, p, c, _ in xids)
                if not ok:
                    notes.append(f"not counted: rep{rep} {arm} ({attempt}): {why}"
                                 + (" [Xid 109 against its server: a host fault]" if host else ""))
                    if kind and arm in MTP and not host:
                        failures[arm].append((rep, attempt, kind))
                elif use is None:
                    use = res
            if use is not None:
                cells[(rep, arm)] = use
    return man, phase, cells, failures, notes, problems, xids


def text(r) -> str:
    return (r.get("reasoning_content") or "") + "\x00" + (r.get("content") or "")


def repeats_a_span(s: str, n: int = 200) -> bool:
    seen = set()
    for i in range(0, max(len(s) - n + 1, 0)):
        k = s[i:i + n]
        if k in seen:
            return True
        seen.add(k)
    return False


def first_divergence(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1


# ---- the report --------------------------------------------------------------
RESULT: dict = {}   # what the decision needs, set by main() for a combined A and A2 reading


def main(run: Path) -> int:
    RESULT.clear()
    RESULT.update({"verdicts": False, "pick": None, "usable": {}, "phase": None, "libs": None})
    man, phase, cells, failures, notes, problems, xids = load(run)
    RESULT.update({"phase": phase, "libs": man.get("server_lib_sha256")})
    no_verdict_decision = ("Decision: later phases run without speculation until a registered "
                           "rerun gives verdicts." if phase != "A2" else
                           "A2 gave no verdicts: A's choice stands, unconfirmed (give A's "
                           "directory as a second argument).")
    print(f"# Phase {phase or '?'}, {run.name}: {len(cells)} of {REPEATS * len(ARMS)} cells counted")
    for n in notes:
        print(f"- {n}")
    if not cells:
        print("\nNo verdicts: no counted arm-runs" + ("; " + "; ".join(problems) if problems else "") + ".")
        print(no_verdict_decision)
        return 1
    max_tokens = man["max_tokens"]
    tags = [r["tag"] for r in next(iter(cells.values()))["rows"]]

    def row(rep, arm, tag):
        return next(x for x in cells[(rep, arm)]["rows"] if x["tag"] == tag)

    # revised before the run, after the pilot: a request ending by stop counts,
    # so a prompt is left out only if some counted request generated fewer than
    # MIN_TOKENS or ended for another reason
    short = sorted({r["tag"] for res in cells.values() for r in res["rows"]
                    if r["predicted_n"] < MIN_TOKENS or r.get("finish_reason") not in ("length", "stop")})
    full = sorted({r["tag"] for r in next(iter(cells.values()))["rows"]}
                  - {r["tag"] for res in cells.values() for r in res["rows"] if r["predicted_n"] != max_tokens})
    answered = sorted({r["tag"] for res in cells.values() for r in res["rows"] if r.get("content")})
    no_reasoning = sorted({r["tag"] for res in cells.values() for r in res["rows"]
                           if not r.get("reasoning_content")})
    use = [t for t in tags if t not in short]
    print(f"\nPrompts: {len(tags)}. Left out for a counted request with fewer than {MIN_TOKENS} "
          f"tokens or an end other than length or stop: {short or 'none'}. Prompts where every "
          f"counted request reached {max_tokens} tokens: {len(full)}.")
    print(f"Prompts where some request reached its answer within {max_tokens} tokens: "
          f"{len(answered)} {answered or ''}")
    print(f"Prompts where some request had no reasoning channel: {no_reasoning or 'none'}")
    if len(use) < 2:
        print("\nNo verdicts: fewer than two prompts left.")
        return 1

    def lr(rep, arm, tag):
        r = row(rep, arm, tag)
        return math.log(r["predicted_n"] / r["predicted_ms"])

    def ref(rep, tag):
        have = [lr(rep, b, tag) for b in BASES if (rep, b) in cells]
        return st.mean(have) if have else None

    def diffs(arm, prompts, against=None):
        """Per prompt (mean over blocks) and per block (mean over prompts)."""
        blocks = [rep for rep in range(REPEATS) if (rep, arm) in cells
                  and ((against and (rep, against) in cells)
                       or (not against and any((rep, b) in cells for b in BASES)))]
        if not blocks:
            return [], [], []

        def one(rep, t):
            return lr(rep, arm, t) - (lr(rep, against, t) if against else ref(rep, t))
        per_p = [st.mean(one(rep, t) for rep in blocks) for t in prompts]
        per_b = [st.mean(one(rep, t) for t in prompts) for rep in blocks]
        return per_p, per_b, blocks

    def paired(a, b):
        """a against b, per prompt and per block, over blocks where both counted."""
        blocks = [rep for rep in range(REPEATS) if (rep, a) in cells and (rep, b) in cells]
        pp = [st.mean(lr(rep, a, t) - lr(rep, b, t) for rep in blocks) for t in use] if blocks else []
        pb = [st.mean(lr(rep, a, t) - lr(rep, b, t) for t in use) for rep in blocks]
        return pp, pb

    # text
    print("\n## Text (described)")
    same = total = 0
    for rep in range(REPEATS):
        if (rep, "baseline") in cells and (rep, "baseline-b") in cells:
            for t in tags:
                total += 1
                same += text(row(rep, "baseline", t)) == text(row(rep, "baseline-b", t))
    print(f"- baseline-b identical to baseline in the same block: {same} of {total}")
    for arm in ARMS:
        s_ = tot = 0
        for t in tags:
            outs = [text(row(rep, arm, t)) for rep in range(REPEATS) if (rep, arm) in cells]
            if len(outs) > 1:
                tot += 1
                s_ += all(o == outs[0] for o in outs)
        loops = sum(repeats_a_span(text(row(rep, arm, t))) for rep in range(REPEATS)
                    if (rep, arm) in cells for t in tags)
        print(f"- {arm}: same text in every counted block for {s_} of {tot} prompts; "
              f"requests repeating a 200-character span: {loops}")
    for arm in MTP:
        divs = [first_divergence(text(row(rep, arm, t)), text(row(rep, "baseline", t)))
                for rep in range(REPEATS) if (rep, arm) in cells and (rep, "baseline") in cells
                for t in tags]
        rest = sorted(d for d in divs if d != -1)
        print(f"- {arm}: identical to baseline in {divs.count(-1)} of {len(divs)} requests; median "
              f"first differing character {st.median(rest) if rest else '-'}")

    # estimates
    print("\n## Decode-rate ratio to no speculation")
    print("| arm | prompts | blocks | ratio | 95 % interval | 98.75 % interval (Bonferroni) | df | blocks only, 95 % |")
    print("|---|---|---|---|---|---|---|---|")
    est = {}
    for arm in MTP:
        pp, pb, blocks = diffs(arm, use)
        if len(blocks) < 2:
            print(f"| {arm} | {len(pp)} | {len(blocks)} | too few |")
            continue
        m, se, df = combined(pp, pb)
        lo95, hi95 = interval(m, se, df, 0.95)
        lob, hib = interval(m, se, df, 1 - ALPHA / len(MTP))
        blo, bhi = interval(st.mean(pb), st.stdev(pb) / math.sqrt(len(pb)), len(pb) - 1, 0.95)
        est[arm] = {"m": m, "lo": lob, "hi": hib, "blocks": len(blocks), "pb": pb}
        print(f"| {arm} | {len(pp)} | {len(blocks)} | {math.exp(m):.4f} | {math.exp(lo95):.4f} to "
              f"{math.exp(hi95):.4f} | {math.exp(lob):.4f} to {math.exp(hib):.4f} | {df:.1f} | "
              f"{math.exp(blo):.4f} to {math.exp(bhi):.4f} |")

    print("\n## Noise floor: baseline-b against baseline, per block over prompts, 90 % interval")
    _, nb, _ = diffs("baseline-b", use, against="baseline")
    noise = None
    if len(nb) >= 2:
        m = st.mean(nb)
        lo, hi = interval(m, st.stdev(nb) / math.sqrt(len(nb)), len(nb) - 1, 0.90)
        noise = {"n": len(nb), "eq": math.exp(lo) >= 1 - NOISE_BOUND and math.exp(hi) <= 1 + NOISE_BOUND}
        print(f"- {len(nb)} blocks, ratio {math.exp(m):.4f}, {math.exp(lo):.4f} to {math.exp(hi):.4f}; "
              f"within +/-1 %: {'yes' if noise['eq'] else 'no'}")

    print("\n## Generated length against no speculation (described): per prompt, mean over blocks")
    for arm in MTP:
        vals = []
        for t in use:
            per = [math.log(row(rep, arm, t)["predicted_n"]) - st.mean(
                       math.log(row(rep, b, t)["predicted_n"]) for b in BASES if (rep, b) in cells)
                   for rep in range(REPEATS) if (rep, arm) in cells and any((rep, b) in cells for b in BASES)]
            if per:
                vals.append(st.mean(per))
        if vals:
            print(f"- {arm}: length ratio {math.exp(st.mean(vals)):.4f}; prompts with a length ratio "
                  f"outside 0.952 to 1.050: {sum(abs(v) > math.log(1.05) for v in vals)}")
    rest = [t for t in use if t in full]
    if len(rest) > 1 and len(rest) < len(use):
        print(f"\n## Sensitivity (described): only the {len(rest)} prompts where every request "
              f"reached {max_tokens}, with the primary interval (98.75 %)")
        for arm in MTP:
            pp, pb, blocks = diffs(arm, rest)
            if len(pp) > 1 and len(blocks) > 1:
                m, se, df = combined(pp, pb)
                lo, hi = interval(m, se, df, 1 - ALPHA / len(MTP))
                print(f"- {arm}: {math.exp(m):.4f}, {math.exp(lo):.4f} to {math.exp(hi):.4f}")
    if answered:
        rest = [t for t in use if t not in answered]
        print(f"\n## Sensitivity (described): without the {len(answered)} prompts that reached an answer")
        for arm in MTP:
            pp = diffs(arm, rest)[0] if len(rest) > 1 else []
            if pp:
                print(f"- {arm}: {math.exp(st.mean(pp)):.4f} over {len(pp)} prompts")

    print("\n## By category (described; five prompts each)")
    cats = sorted({t.split("_", 1)[1] for t in use})
    print("| category | " + " | ".join(MTP) + " |")
    print("|---|" + "---|" * len(MTP))
    for c in cats:
        sub = [t for t in use if t.split("_", 1)[1] == c]
        vals = []
        for a in MTP:
            pp = diffs(a, sub)[0] if a in est else []
            vals.append(f"{math.exp(st.mean(pp)):.3f}" if pp else "-")
        print(f"| {c} | " + " | ".join(vals) + " |")

    print("\n## Per block, prompts pooled (described)")
    for arm in MTP:
        if arm in est:
            print(f"- {arm}: " + ", ".join(f"{math.exp(x):.4f}" for x in est[arm]["pb"]))

    print("\n## Drafting (described)")
    print("| arm | drafted | accepted | acceptance | accepted per generated token | implied step cost |")
    print("|---|---|---|---|---|---|")
    accept = {}
    for arm in MTP:
        rows = [r for (rep, a), res in cells.items() if a == arm for r in res["rows"] if r["tag"] in use]
        dn = sum(r["draft_n"] for r in rows)
        da = sum(r["draft_n_accepted"] for r in rows)
        pn = sum(r["predicted_n"] for r in rows)
        if dn and arm in est:
            accept[arm] = da / dn
            cost = (1 + DEPTH[arm] * accept[arm]) / math.exp(est[arm]["m"])
            print(f"| {arm} | {dn} | {da} | {da / dn:.3f} | {da / pn:.3f} | {cost:.2f} |")

    print("\n## Prompt time and request wall time against no speculation (described)")
    for arm in MTP:
        for label, get in (("prompt time", lambda r: (r.get("timings") or {}).get("prompt_ms")),
                           ("request wall time", lambda r: r.get("wall_ms"))):
            vals = []
            for t in use:
                per = []
                for rep in range(REPEATS):
                    bs = [b for b in BASES if (rep, b) in cells]
                    if (rep, arm) not in cells or not bs:
                        continue
                    x = get(row(rep, arm, t))
                    ys = [get(row(rep, b, t)) for b in bs]
                    if x and all(ys):
                        per.append(math.log(x) - st.mean(math.log(y) for y in ys))
                if per:
                    vals.append(st.mean(per))
            if vals:
                print(f"- {arm}, {label}: {math.exp(st.mean(vals)):.4f}")

    base_rates = [1000 * r["predicted_n"] / r["predicted_ms"] for (rep, a), res in cells.items()
                  if a in BASES for r in res["rows"] if r["tag"] in use]
    if base_rates:
        print(f"\nNo-speculation request rates: {min(base_rates):.1f} to {max(base_rates):.1f} tok/s, "
              f"mean {st.mean(base_rates):.1f}. predicted_n over predicted_ms counts the first token "
              f"without its time, 1/(n - 1) above the server's own rate.")

    conditions(run, cells, xids)

    # ---- verdicts ------------------------------------------------------------
    why = list(problems)
    if not (run / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    if "pilot: 0" not in ((run / "env.txt").read_text() if (run / "env.txt").exists() else ""):
        why.append("env.txt does not record a non-pilot run")
    if len(short) > MAX_PROMPTS_OUT:
        why.append(f"{len(short)} prompts left out, more than {MAX_PROMPTS_OUT}")
    if noise is None or noise["n"] < MIN_BLOCKS:
        why.append("fewer than four blocks with both baselines")
    elif not noise["eq"]:
        why.append("prediction 1 fails: the two baselines are not within +/-1 % of each other")
    if why:
        print("\nNo verdicts: " + "; ".join(why) + ".")
        print(no_verdict_decision)
        return 1
    print("\n## Verdicts")
    print(f"- P1, the two baselines within +/-1 % over blocks: holds. Their text is identical in "
          f"{same} of {total} requests.")
    judged = [a for a in MTP if a in est and est[a]["blocks"] >= MIN_BLOCKS]
    for a in MTP:
        if a not in judged:
            print(f"- {a}: fewer than {MIN_BLOCKS} counted blocks; not judged, not usable")
    faster = [a for a in judged if est[a]["lo"] > 0]
    slower = [a for a in judged if est[a]["hi"] < 0]
    for a in judged:
        print(f"- {a}: " + ("faster than" if a in faster else "slower than" if a in slower
                            else "not shown different from") + " no speculation (Bonferroni)")
    eligible = [a for a in judged if len(failures[a]) <= 1]
    for a in judged:
        if a not in eligible:
            print(f"- {a}: failed {len(failures[a])} times, not attributed to the host; not usable")
    chosen, near = None, []
    if eligible:
        top = max(eligible, key=lambda a: est[a]["m"])
        others = [a for a in eligible if a != top]
        near = [top]
        for a in others:
            pp, pb = paired(a, top)
            m, se, df = combined(pp, pb)
            _, hi = interval(m, se, df, 1 - 2 * ALPHA / len(others))   # one-sided 95 %, Bonferroni
            print(f"- {a} against the highest mean ({top}): {math.exp(m):.4f}, one-sided upper "
                  f"bound {math.exp(hi):.4f}" + ("" if hi >= NEAR_BEST else ": shown more than 2 % slower"))
            if hi >= NEAR_BEST:
                near.append(a)
        chosen = min(near, key=DEPTH.get)
        print(f"- Not shown more than 2 % slower than the highest mean: {sorted(near, key=DEPTH.get)}; chosen depth "
              f"{DEPTH[chosen]}")
    usable = [a for a in sorted(near, key=DEPTH.get) if est[a]["lo"] > WORTH_IT]
    pick = chosen if chosen in usable else (usable[0] if usable else None)
    RESULT.update({"verdicts": True, "pick": DEPTH[pick] if pick else None,
                   "usable": {DEPTH[a]: math.exp(est[a]["lo"]) for a in eligible if est[a]["lo"] > WORTH_IT},
                   # for the README's figure: ratio and 98.75 % interval, and acceptance, by depth
                   "est": {DEPTH[a]: tuple(math.exp(est[a][k]) for k in ("m", "lo", "hi")) for a in est},
                   "blocks": {DEPTH[a]: est[a]["blocks"] for a in est},
                   "accept": {DEPTH[a]: v for a, v in accept.items()}})
    print("\n## Decision fixed in the registration")
    what = (f"depth {DEPTH[pick]} (Bonferroni lower bound {math.exp(est[pick]['lo']):.4f}, above 1.01)"
            if pick else "no speculation: no usable depth within 2 % of the best is shown more than 1 % faster")
    if phase == "A":
        print(f"- Later phases that measure speculative decoding use {what}; provisional until A2.")
    else:
        print(f"- A2 by the same rule: {what}. With A's directory as a second argument, the "
              f"decision for phases run after A2 follows.")

    print("\n## Predictions")
    print("- 1. the two baselines within +/-1 %: holds")
    for a in MTP:
        if a not in judged:
            print(f"- 2. depth {DEPTH[a]}: not judged, not scored")
            continue
        if a in est:
            lo, hi = PREDICTED[DEPTH[a]]
            r = math.exp(est[a]["m"])
            print(f"- 2. depth {DEPTH[a]} ratio {r:.3f} within {lo} to {hi}: "
                  f"{'holds' if lo <= r <= hi else 'fails'}")
    print(f"- 3. depth 1 or 2 faster than no speculation: "
          f"{'holds' if {'spec-mtpe-n1', 'spec-mtpe-n2'} & set(faster) else 'fails'}")
    if not {"spec-mtpe-n4", "spec-mtpe-n2"} <= set(judged):
        print("- 4. not scored: depth 2 or 4 not judged")
    else:
        pp, pb = paired("spec-mtpe-n4", "spec-mtpe-n2")
        m, se, df = combined(pp, pb)
        _, hi = interval(m, se, df, 0.95)
        print(f"- 4. depth 4 below depth 2 (upper end of the 95 % interval of their ratio "
              f"{math.exp(hi):.4f}): {'holds' if hi < 0 else 'fails'}")
    print(f"- 5. chosen depth 1 or 2: {'holds' if chosen and DEPTH[chosen] <= 2 else 'fails'}")
    if len(accept) < 4 or not set(MTP) <= set(judged):
        print("- 6, 7. not scored: not every depth judged")
    else:
        seq = [accept[a] for a in MTP]
        ok = all(x > y for x, y in zip(seq, seq[1:])) and seq[0] > 0.80 and seq[-1] < 0.50
        print(f"- 6. acceptance {', '.join(f'{x:.3f}' for x in seq)} falls at each step, depth 1 above "
              f"0.80, depth 4 below 0.50: {'holds' if ok else 'fails'}")
        costs = [(1 + DEPTH[a] * accept[a]) / math.exp(est[a]["m"]) for a in MTP]
        xs = [DEPTH[a] for a in MTP]
        mx, my = st.mean(xs), st.mean(costs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, costs)) / sum((x - mx) ** 2 for x in xs)
        ok7 = 1.55 <= costs[0] <= 1.90 and 0.30 <= slope <= 0.45
        print(f"- 7. implied step cost {', '.join(f'{c:.2f}' for c in costs)}: depth 1 between 1.55 "
              f"and 1.90, slope {slope:.3f} between 0.30 and 0.45: {'holds' if ok7 else 'fails'}")
    return 0


def conditions(run: Path, cells, xids) -> None:
    """Per counted arm-run, joined on the runner's request window: GPU
    temperature and SM clock at the first request (the nearest sample within
    2 s), the lowest SM clock in the window, steal on vCPUs 0-7 (ticks of 10 ms),
    CPU and memory pressure (ms), and Xid lines against its server."""
    tz = tz_of(run)
    tele = []
    tf = run / "telemetry.csv"
    if tf.exists() and tz is not None:
        with tf.open() as f:
            rd = csv.reader(f)
            head = [h.strip() for h in next(rd)]
            for r in rd:
                if len(r) != len(head):
                    continue
                d = dict(zip(head, (x.strip() for x in r)))
                try:
                    t = dt.datetime.strptime(d["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
                    tele.append((t, float(d["temperature.gpu"]), float(d["clocks.current.sm [MHz]"].split()[0])))
                except (KeyError, ValueError):
                    continue
    host, cur = [], None
    hf = run / "host.log"
    for line in (hf.read_text().splitlines() if hf.exists() else []):
        p = line.split()
        if not p:
            continue
        if p[0] == "@":
            cur = {"t": float(p[1]), "cpu": None, "mem": None, "steal": {}}
            host.append(cur)
        elif cur is not None and p[0] in ("some", "full"):
            v = int(p[-1].split("=")[1])
            if p[0] == "some" and cur["cpu"] is None:
                cur["cpu"] = v
            elif p[0] == "full" and cur["cpu"] is not None and cur.get("seen_cpu_full"):
                cur["mem"] = v          # cpu: some, full; then memory: some, full
            elif p[0] == "full":
                cur["seen_cpu_full"] = True
        elif cur is not None and p[0].startswith("cpu") and p[0][3:].isdigit():
            cur["steal"][p[0]] = int(p[8])
    print("\n## Conditions per counted arm-run (described)")
    print("| block | arm | GPU °C at start | SM MHz at start | lowest SM MHz | steal 0-7 | CPU ms | memory ms | Xid |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (rep, arm), res in sorted(cells.items()):
        w = res.get("wall_clock") or {}
        t0, t1 = w.get("requests_started_unix"), w.get("requests_ended_unix")
        if t0 is None:
            continue
        near = [x for x in tele if abs(x[0] - t0) <= 2]
        first = min(near, key=lambda x: abs(x[0] - t0)) if near else None
        inside = [x[2] for x in tele if t0 <= x[0] <= t1]
        a0 = [h for h in host if h["t"] <= t0]
        a1 = [h for h in host if h["t"] >= t1]
        steal = cpu = mem = "-"
        if a0 and a1:
            h0, h1 = a0[-1], a1[0]
            steal = sum(h1["steal"].get(f"cpu{i}", 0) - h0["steal"].get(f"cpu{i}", 0) for i in range(8))
            if h0["cpu"] is not None and h1["cpu"] is not None:
                cpu = f"{(h1['cpu'] - h0['cpu']) / 1000:.0f}"
            if h0["mem"] is not None and h1["mem"] is not None:
                mem = f"{(h1['mem'] - h0['mem']) / 1000:.0f}"
        nx = "-" if xids is None else ",".join(str(c) for _, p, c, _ in xids
                                                if p == res.get("server_pid")) or "0"
        print(f"| {rep} | {arm} | {f'{first[1]:.0f}' if first else '-'} | "
              f"{f'{first[2]:.0f}' if first else '-'} | {f'{min(inside):.0f}' if inside else '-'} | "
              f"{steal} | {cpu} | {mem} | {nx} |")
    if xids:
        print("\nKernel Xid lines during the run:")
        for _, _, _, line in xids:
            print(f"- {line}")


def after_a2(a2: dict, a: dict) -> str:
    """The registered rule for phases run after A2."""
    if not a2["verdicts"]:
        return ("A2 gave no verdicts: A's choice stands, unconfirmed: "
                + (f"depth {a['pick']}" if a["pick"] else "no speculation"))
    if not a["verdicts"]:
        return "A gave no verdicts: no speculation until a registered rerun gives them"
    if a["libs"] != a2["libs"]:
        return "no speculation: A and A2 did not run the same build"
    if a["pick"] == a2["pick"]:
        return f"depth {a['pick']}, named by both" if a["pick"] else "no speculation, named by both"
    both = sorted(set(a["usable"]) & set(a2["usable"]))
    return (f"depth {both[0]}, the smallest depth shown more than 1 % faster in both, without two "
            f"failures in either" if both else "no speculation: no depth is usable in both")


if __name__ == "__main__":
    rc = main(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        import contextlib
        import io
        a2 = dict(RESULT)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(Path(sys.argv[2]))
        a = dict(RESULT)
        print("\n## Decision for phases run after A2")
        if a2["phase"] != "A2" or a["phase"] != "A":
            print(f"- not computed: the first directory is phase {a2['phase']}, the second "
                  f"{a['phase']}; it needs A2 first, then A")
            sys.exit(2)
        if not a["verdicts"]:
            print("- A's reading: " + next((ln for ln in buf.getvalue().splitlines()
                                            if ln.startswith("No verdicts")), "no verdicts"))
        print(f"- {after_a2(a2, a)}")
    sys.exit(rc)
