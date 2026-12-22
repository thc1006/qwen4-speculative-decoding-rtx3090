"""What the README states about the measurements' limits, from the committed runs.

Prints the README parts that say how the figures are estimated, what an interval
covers, how speculation changed the text, how much of each response was
reasoning and how many responses ran to the cap, what the prompt cache and the
server's settings were, which prompts the phases shared, which runs crashed and
were run again, and in what order the registrations and the runs came. Every
figure in them is computed here from the runs' own files (results/<run>/...),
from the committed reports (analysis/*_report_*.md) or from the repository's
history, and where a sentence's words assume a direction or an order, the
script checks the figures against it and stops when they do not fit.

Rows are keyed by (arm, block, tag, level, doc): the arm and the block from the
file name (`<arm>__rep<block>.json`; Phase K's block from its `bNN` directory),
the rest from the row. A cell (arm, block) is its first arm-run when that ran
every prompt without a crash, else its retry, else its second retry, as
analysis/a_report.py and analysis/d_report.py choose.

tests/test_disclosures.py holds each committed text to this output byte for
byte.

    python3 analysis/disclosures.py
"""
from __future__ import annotations

import functools
import json
import math
import random
import re
import statistics
import subprocess
import urllib.request
import sys
import textwrap
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
UNIT = re.compile(r"(\d) (W|MHz|J|C|h|s|%|MiB|ms)(?!\w)")
MIN_TOKENS = 32  # analysis/a_report.py: a request counts with this many tokens, ended by length or stop
SEED, DRAWS = 1, 2000

# phase -> run directory, its baselines, and the arms whose baseline is another
PHASES = {
    "A": dict(run="a_20261205_144004", bases=["baseline", "baseline-b"]),
    "A2": dict(run="a2_20261206_172812", bases=["baseline", "baseline-b"]),
    "D1": dict(run="d1_20261206_191559", bases=["baseline", "baseline-b"]),
    "D2": dict(run="d2_20261206_230950", bases=["baseline"],
               pair={f"spec-mtpe-n{n}-cap": ["baseline-cap"] for n in (1, 2, 4)}),
    "D3": dict(run="d3_20261207_020901", bases=["baseline"],
               pair={"spec-mtpe-n2-c4": ["baseline-c4"], "spec-mtpe-n2-c8": ["baseline-c8"],
                     "spec-mtpe-n1-c8": ["baseline-c8"]}),
    "E": dict(run="e1_20261207_065552", bases=["baseline", "baseline-b"]),
    "F": dict(run="f1_20261207_163236", bases=["baseline"],
              pair={"spec-mtpe-n1-g0": ["baseline-g0"], "spec-mtpe-n2-g0": ["baseline-g0"],
                    "spec-mtpe-n2-p30-g0": ["baseline-g0"]}),
    "G": dict(run="g1_20261208_110258", bases=["baseline"]),
    "H": dict(run="h1_20261209_021336", bases=["baseline"],
              pair={"spec-mtpe-n1-pr33778": ["baseline-pr33778"], "spec-mtpe-n2-pr33778": ["baseline-pr33778"]}),
    "M": dict(run="m1_20261210_164550", bases=["baseline-pr33778"],
              pair={f"spec-mtpe-n{n}-pr33778-mtp1207": ["baseline-pr33778-mtp1207"] for n in range(1, 6)}),
    "I": dict(run="i1_20261212_075103", bases=["baseline-pr33778-mtp1207"]),
    "J": dict(run="j1_20261213_055404", bases=["baseline-pr33778-mtp1207"]),
    "K": dict(run="k1_20261214_155230", bases=["baseline-pr33778-mtp1207"]),
}
# Phases N and P are not in PHASES: the texts its analyses fill (the server's settings, the environment, the
# reasoning effort, the text's identity, the crashes) describe Phases A to K, and Phase P's servers ran with two and
# four slots and with thinking off, settings those texts do not describe; Phases N's and P's results state their own
OFFSETS = ("A", "A2", "D1", "D2", "D3", "E", "F")  # the phases run with the clock offsets; Phases G on, P too, ran at 0
NEW = "-pr33778-mtp1207"


def need(ok: bool, why: str) -> None:
    """The words printed assume this; when the figures do not fit them, stop."""
    if not ok:
        raise SystemExit(f"disclosures: the text does not fit the data: {why}")


def para(*sentences: str, initial: str = "", indent: str = "") -> str:
    """Sentences joined and wrapped at 78 columns; no wrapped line may start what Markdown reads as a list,
    heading, table row or quote."""
    text = UNIT.sub("\\1\x00\\2", " ".join(sentences))
    text = textwrap.fill(text, 78, initial_indent=initial, subsequent_indent=indent,
                         break_long_words=False, break_on_hyphens=False).replace("\x00", " ")
    for line in text.split("\n")[1:]:
        s = line[len(indent):]
        need(not re.match(r"(- |\* |\+ |\d+[.)] |#{1,6} |\||>)", s), f"a wrapped line reads as Markdown: {s[:30]!r}")
    return text


def listed(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def f4(x: float) -> str:
    return f"{x:.4f}"


def pct(x: float) -> str:
    """A share in whole per cent, halves rounded up (Python's format rounds 42.5 to 42)."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(100 * x)).quantize(Decimal(1), rounding=ROUND_HALF_UP))


# ---- the runs ------------------------------------------------------------------------------
def is_baseline(arm: str) -> bool:
    return arm.startswith("baseline")


def bases_of(phase: str, arm: str) -> list[str]:
    p = PHASES[phase]
    return p.get("pair", {}).get(arm, p["bases"])


def _complete(res: dict | None, n: int | None) -> bool:
    if res is None or res.get("crashed") or res.get("left_for_retry") or res.get("unanswered"):
        return False
    rows = res.get("rows") or []
    return bool(rows) and (n is None or len(rows) == n)


def _n_prompts(d: Path) -> int | None:
    m = d / "manifest.json"
    return json.loads(m.read_text(encoding="utf-8")).get("n_prompts") if m.exists() else None


@functools.lru_cache(maxsize=None)
def cells(phase: str) -> dict:
    """{(arm, block): {'ok', 'res', 'limit', 'tried': [(source, complete, crashed)]}}."""
    run = RES / PHASES[phase]["run"]
    out = {}
    if phase == "K":
        for bd in sorted(run.glob("b[0-9][0-9]")):
            b = int(bd.name[1:])
            man = json.loads((bd / "manifest.json").read_text(encoding="utf-8"))
            gate = man.get("crash_gate") or []
            lim = int(gate[gate.index("--limit") + 1]) if "--limit" in gate else None
            n = man.get("n_prompts")
            for f in sorted(bd.glob("*__rep0.json")):
                res = json.loads(f.read_text(encoding="utf-8"))
                ok = _complete(res, n)
                out[(f.name.split("__rep")[0], b)] = dict(ok=ok, res=res, limit=lim,
                                                          tried=[("first", ok, bool(res.get("crashed")))])
        return out
    n = _n_prompts(run / "sq1")
    for f in sorted((run / "sq1").glob("*__rep*.json")):
        m = re.fullmatch(r"(.+)__rep(\d+)\.json", f.name)
        if not m:
            continue
        arm, b = m.group(1), int(m.group(2))
        tried, use = [], None
        first = json.loads(f.read_text(encoding="utf-8"))
        for source, path in (("first", f), ("retry", run / f"retry_{arm}_rep{b}" / f"{arm}__rep0.json"),
                             ("retry2", run / f"retry2_{arm}_rep{b}" / f"{arm}__rep0.json")):
            if not path.exists():
                continue
            res = first if source == "first" else json.loads(path.read_text(encoding="utf-8"))
            ok = _complete(res, n)
            tried.append((source, ok, bool(res.get("crashed"))))
            if ok and use is None:
                use = res
        out[(arm, b)] = dict(ok=use is not None, res=use if use is not None else first, limit=None, tried=tried)
    return out


@functools.lru_cache(maxsize=None)
def rows(phase: str) -> tuple:
    out = []
    for (arm, b), c in cells(phase).items():
        if not c["ok"]:
            continue
        for r in c["res"].get("rows") or []:
            r = dict(r)
            r["_arm"], r["_block"], r["_limit"] = arm, b, c["limit"]
            out.append(r)
    return tuple(out)


def pkey(r: dict) -> tuple:
    return (r.get("tag"), r.get("level"), r.get("doc"))


def index(rs) -> dict:
    """{(arm, block, prompt): row}; stops if a key repeats, so a collapsed block is seen."""
    d = {}
    for r in rs:
        k = (r["_arm"], r["_block"], pkey(r))
        need(k not in d, f"a row's key repeats: {k}")
        d[k] = r
    return d


def layout(rs):
    arms = sorted({r["_arm"] for r in rs})
    blocks = sorted({r["_block"] for r in rs})
    seen, prompts = set(), []
    for r in rs:
        if pkey(r) not in seen:
            seen.add(pkey(r))
            prompts.append(pkey(r))
    return arms, blocks, prompts


def counts(r: dict) -> bool:
    return (r.get("predicted_n") or 0) >= MIN_TOKENS and r.get("finish_reason") in ("length", "stop") \
        and (r.get("predicted_ms") or 0) > 0


def lrate(r: dict) -> float:
    return math.log(r["predicted_n"] / r["predicted_ms"])


def text(r: dict) -> str:
    return (r.get("reasoning_content") or "") + "\x00" + (r.get("content") or "")


def pairs(ix, a, bases, prompts, blocks):
    """(prompt, block, arm row, [baseline rows]) where both counted."""
    for p in prompts:
        for b in blocks:
            x = ix.get((a, b, p))
            bs = [y for y in (ix.get((z, b, p)) for z in bases) if y is not None and counts(y)]
            if x is not None and counts(x) and bs:
                yield p, b, x, bs


def per_prompt_logs(ix, a, bases, prompts, blocks) -> dict:
    """{prompt: [log ratio per block]}: the reports' estimator works on these."""
    out = defaultdict(list)
    for p, _, x, bs in pairs(ix, a, bases, prompts, blocks):
        out[p].append(lrate(x) - sum(lrate(y) for y in bs) / len(bs))
    return out


def geo(ix, a, bases, prompts, blocks) -> float:
    """The reports' point estimate: the mean over prompts of the mean over blocks of the log ratio."""
    pp = per_prompt_logs(ix, a, bases, prompts, blocks)
    return math.exp(sum(sum(v) / len(v) for v in pp.values()) / len(pp))


def pooled_sums(ix, a, bases, prompts, blocks) -> dict:
    s = {}
    for p, _, x, bs in pairs(ix, a, bases, prompts, blocks):
        t = s.setdefault(p, [0.0, 0.0, 0.0, 0.0])
        t[0] += x["predicted_n"]
        t[1] += x["predicted_ms"]
        t[2] += sum(y["predicted_n"] for y in bs) / len(bs)
        t[3] += sum(y["predicted_ms"] for y in bs) / len(bs)
    return s


def pooled_of(s: dict, sel) -> float:
    an = sum(s[p][0] for p in sel)
    ams = sum(s[p][1] for p in sel)
    bn = sum(s[p][2] for p in sel)
    bms = sum(s[p][3] for p in sel)
    return (an / ams) / (bn / bms)


def pooled(ix, a, bases, prompts, blocks) -> float:
    """Tokens over decode time of the arm, over the same of its baseline, on the same (prompt, block) pairs."""
    s = pooled_sums(ix, a, bases, prompts, blocks)
    return pooled_of(s, list(s))


def pooled_boot(ix, a, bases, prompts, blocks) -> tuple[float, float]:
    """The 95 % percentile interval of the pooled ratio over prompts drawn with replacement."""
    s = pooled_sums(ix, a, bases, prompts, blocks)
    ps = list(s)
    rnd = random.Random(SEED)
    bs = sorted(pooled_of(s, [rnd.choice(ps) for _ in ps]) for _ in range(DRAWS))
    return bs[int(0.025 * DRAWS)], bs[int(0.975 * DRAWS) - 1]


def phase_ix(phase: str, limit: int | None = None):
    rs = rows(phase)
    if limit is not None:
        rs = tuple(r for r in rs if r["_limit"] == limit)
    arms, blocks, prompts = layout(rs)
    return index(rs), arms, blocks, prompts


def mtp(n: int, phase: str) -> str:
    return f"spec-mtpe-n{n}{NEW}" if phase in ("M", "I", "K", "J") else f"spec-mtpe-n{n}"


# ---- the figures ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def estimators() -> dict:
    """Phases M and I: the reports' per-prompt geometric figure and the pooled one, by depth."""
    out = {}
    for ph, depths in (("M", (1, 2, 3, 4, 5)), ("I", (1, 2, 3, 4))):
        ix, _, blocks, prompts = phase_ix(ph)
        base = [f"baseline{NEW}"]
        out[ph] = {n: (geo(ix, mtp(n, ph), base, prompts, blocks), pooled(ix, mtp(n, ph), base, prompts, blocks))
                   for n in depths}
    ix, _, blocks, prompts = phase_ix("M")
    a, b = mtp(4, "M"), mtp(2, "M")
    out["M4/2"] = (geo(ix, a, [b], prompts, blocks), pooled(ix, a, [b], prompts, blocks),
                   *pooled_boot(ix, a, [b], prompts, blocks))
    return out


@functools.lru_cache(maxsize=None)
def same_text(phase: str, a: str, b: str, limit: int | None = None) -> tuple[int, int]:
    """Request pairs (same prompt, same block) of arms a and b with the same text, and the pairs."""
    ix, _, blocks, prompts = phase_ix(phase, limit)
    n = same = 0
    for p in prompts:
        for bl in blocks:
            x, y = ix.get((a, bl, p)), ix.get((b, bl, p))
            if x is None or y is None:
                continue
            n += 1
            same += text(x) == text(y)
    return same, n


@functools.lru_cache(maxsize=None)
def depth_text() -> dict:
    """Phase M, block 0: prompts of 100 with the same text between two arms."""
    ix, arms, _, prompts = phase_ix("M")
    out = {}
    for a in arms:
        for b in arms:
            if a < b:
                out[(a, b)] = sum(text(ix[(a, 0, p)]) == text(ix[(b, 0, p)]) for p in prompts)
    return out


def shares(phase: str, arms=None) -> tuple[float, float, float]:
    """(share ending at the cap, share with no answer text, reasoning characters over all), pooled over arms."""
    rs = [r for r in rows(phase) if arms is None or r["_arm"] in arms]
    cap = sum(r.get("finish_reason") == "length" for r in rs) / len(rs)
    empty = sum(not (r.get("content") or "") for r in rs) / len(rs)
    rc = sum(len(r.get("reasoning_content") or "") for r in rs)
    cc = sum(len(r.get("content") or "") for r in rs)
    return cap, empty, rc / (rc + cc)


def by_arm_shares(phase: str) -> dict:
    out = {}
    for arm in sorted({r["_arm"] for r in rows(phase)}):
        if "nostream" in arm:
            continue
        out[arm] = shares(phase, {arm})
    return out


def _at(steps, n):
    """(predicted_n, predicted_ms) at the first streamed step whose predicted_n reaches n."""
    for s in steps:
        if s[0] >= n:
            return s[0], s[1]
    return None


@functools.lru_cache(maxsize=None)
def positions() -> dict:
    """Phase I: each arm's rate over tokens 257 to 512 against its rate over tokens 2 to 64, pooled over the
    same requests, those that ran to 512 tokens or more."""
    out = {}
    for arm in sorted({r["_arm"] for r in rows("I")}):
        if "nostream" in arm:
            continue
        use = [r for r in rows("I") if r["_arm"] == arm and r["predicted_n"] >= 512 and (r.get("stream") or {}).get("steps")]
        rate = []
        for a, b in ((1, 64), (256, 512)):
            dn = dms = 0.0
            for r in use:
                st = r["stream"]["steps"]
                lo = (st[0][0], st[0][1]) if a == 1 else _at(st, a)
                hi = _at(st, b)
                need(lo is not None and hi is not None, f"a request of 512 tokens or more has no step at {a} or {b}")
                dn += hi[0] - lo[0]
                dms += hi[1] - lo[1]
            rate.append(dn / dms)
        out[arm] = (rate[1] / rate[0], len(use))
    return out


@functools.lru_cache(maxsize=None)
def capped_split() -> dict:
    """Phase M, the new file: the reports' figure on the prompts at which every request of the depth and of its
    baseline ran to the cap, and on the rest."""
    ix, _, blocks, prompts = phase_ix("M")
    base = f"baseline{NEW}"
    out = {}
    for n in (1, 2, 3, 4, 5):
        a = mtp(n, "M")
        cap = [p for p in prompts if all(ix[(x, b, p)]["predicted_n"] == 512 for x in (a, base) for b in blocks)]
        rest = [p for p in prompts if p not in cap]
        out[n] = (geo(ix, a, [base], cap, blocks), geo(ix, a, [base], rest, blocks), len(cap))
    return out


@functools.lru_cache(maxsize=None)
def end_to_end() -> dict:
    """Phase J, the new file at depth 2 against no speculation, each level: mean wall time per request, s, and
    the response length at which the prompt's extra time equals the decode time saved (pooled rates)."""
    out = {}
    base, arm = f"baseline{NEW}", mtp(2, "J")
    for lv in sorted({int(r["level"]) for r in rows("J")}):
        b = [r for r in rows("J") if r["_arm"] == base and int(r["level"]) == lv]
        a = [r for r in rows("J") if r["_arm"] == arm and int(r["level"]) == lv]
        wall = lambda x: sum(r["wall_ms"] for r in x) / len(x) / 1000
        pm = lambda x: sum(r["timings"]["prompt_ms"] for r in x) / len(x)
        rate = lambda x: sum(r["predicted_n"] for r in x) / sum(r["predicted_ms"] for r in x)
        extra = pm(a) - pm(b)
        saved = 1 / rate(b) - 1 / rate(a)
        need(extra > 0 and saved > 0, "MTP's prompt is not slower, or its decode not faster, at long context")
        out[lv] = (wall(b), wall(a), extra / saved, pm(a) / pm(b))
    return out


def _twoway(d: dict) -> tuple[float, float]:
    """The registered estimator's two variance terms: var(prompt means)/P and var(block means)/B."""
    ps = sorted({p for p, _ in d}, key=str)
    bs = sorted({b for _, b in d})
    L = [statistics.fmean([d[(p, b)] for b in bs if (p, b) in d]) for p in ps]
    D = [statistics.fmean([d[(p, b)] for p in ps if (p, b) in d]) for b in bs]
    return statistics.variance(L) / len(L), statistics.variance(D) / len(D)


@functools.lru_cache(maxsize=None)
def prompt_share() -> tuple[float, float, int]:
    """Over every MTP arm against its baseline in Phases H, M and I and at each limit of Phase K: the least and
    the most share of the squared standard error that is the prompt term, and the comparisons. Phases N and P are
    not read: the README's sentence these figures fill speaks of Phases H, M, I and K."""
    out = []
    for ph, lims in (("H", [None]), ("M", [None]), ("I", [None]), ("K", [420, 350, 280, 250, 220])):
        for lim in lims:
            ix, arms, blocks, prompts = phase_ix(ph, lim)
            for a in arms:
                if is_baseline(a) or "nostream" in a:
                    continue
                d = {}
                for p, b, x, bs in pairs(ix, a, bases_of(ph, a), prompts, blocks):
                    d[(p, b)] = lrate(x) - sum(lrate(y) for y in bs) / len(bs)
                v1, v2 = _twoway(d)
                out.append(v1 / (v1 + v2))
    return min(out), max(out), len(out)


def _pearson(x, y) -> float:
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


@functools.lru_cache(maxsize=None)
def a_a2() -> tuple[float, int]:
    """Phases A and A2, each depth: the per-prompt mean log ratio to the baselines, correlated over (depth, prompt)."""
    v = {}
    for ph in ("A", "A2"):
        ix, _, blocks, prompts = phase_ix(ph)
        for n in (1, 2, 3, 4):
            for p, ls in per_prompt_logs(ix, mtp(n, ph), PHASES[ph]["bases"], prompts, blocks).items():
                v.setdefault((n, p), {})[ph] = statistics.fmean(ls)
    keys = [k for k in v if len(v[k]) == 2]
    return _pearson([v[k]["A"] for k in keys], [v[k]["A2"] for k in keys]), len(keys)


@functools.lru_cache(maxsize=None)
def crashes() -> dict:
    """Phases A to F: cells, cells answered by a retry, arm-runs and crashed arm-runs (speculative and not), and
    the rate of a crashed arm-run's answered rows against its retry's on the same prompts."""
    out = {}
    for ph in OFFSETS:
        cs = cells(ph)
        retried = [(a, b) for (a, b), c in cs.items() if c["ok"] and not c["tried"][0][1]]
        runs = Counter()
        for (a, _), c in cs.items():
            kind = "base" if is_baseline(a) else "spec"
            for _, ok, _crashed in c["tried"]:
                runs[kind] += 1
                runs[kind + "_crashed"] += not ok
        ratios = []
        for a, b in retried:
            first = json.loads((RES / PHASES[ph]["run"] / "sq1" / f"{a}__rep{b}.json").read_text(encoding="utf-8"))
            if (first.get("concurrency") or 1) != 1:
                continue
            used = {r["tag"]: r for r in cs[(a, b)]["res"]["rows"]}
            d = [math.log((r["predicted_n"] / r["predicted_ms"]) / (u["predicted_n"] / u["predicted_ms"]))
                 for r in first.get("rows") or [] for u in [used.get(r["tag"])]
                 if u and r["predicted_n"] == u["predicted_n"] and r["predicted_n"] >= MIN_TOKENS]
            ratios.extend(d)
        out[ph] = dict(cells=len(cs), complete=sum(c["ok"] for c in cs.values()), retried=len(retried),
                       geo=math.exp(statistics.fmean(ratios)) if ratios else None, **runs)
    return out


@functools.lru_cache(maxsize=None)
def repeat_text() -> dict:
    """Requests whose text is not their arm's most common text for that prompt, one request at a time and no
    n-gram arm, by clock state: (off, requests)."""
    tot = {"offsets": [0, 0], "stock": [0, 0]}
    for ph in PHASES:
        by = defaultdict(lambda: defaultdict(list))
        for r in rows(ph):
            by[r["_arm"]][pkey(r)].append(text(r))
        for arm, ps in by.items():
            if any(s in arm for s in ("-c4", "-c8", "ngram")):
                continue
            k = tot["offsets" if ph in OFFSETS else "stock"]
            for ts in ps.values():
                k[0] += len(ts) - Counter(ts).most_common(1)[0][1]
                k[1] += len(ts)
    return tot


@functools.lru_cache(maxsize=None)
def best_depth_by_kind() -> dict:
    """Phase M, the new file: by kind of prompt, the depth with the highest per-prompt figure."""
    ix, _, blocks, prompts = phase_ix("M")
    out = {}
    for k in sorted({p[0].split("_", 1)[1] for p in prompts}):
        ps = [p for p in prompts if p[0].split("_", 1)[1] == k]
        g = {n: geo(ix, mtp(n, "M"), [f"baseline{NEW}"], ps, blocks) for n in (1, 2, 3, 4, 5)}
        out[k] = max(g, key=g.get)
    return out


# ---- the order of registrations and runs ---------------------------------------------------
RECORD = ROOT / "docs" / "registration_order.json"
HOST_TZ = timezone(timedelta(hours=8))  # the run directories' stamps are the host's local time, UTC+8
REPO_API = "https://api.github.com/repos/thc1006/qwen4-speculative-decoding-rtx3090"
N_RUN = "n1_20261216_103002"
P_RUN = "p1_20261218_092059"
# phase -> the first run directory of the phase (its stamp is when the driver started)
RUN_OF = {"L1": "l1_20261205_004021", "L2": "l2_20261205_012903", "L3": "l3_20261205_025955",
          "A": "a_20261205_144004", "B": "b_20261205_191636", "D": "d1_20261206_191559",
          "E": "e1_20261207_065552", "F": "f1_20261207_163236", "G": "g1_20261208_110258",
          "H": "h1_20261209_021336", "M": "m1_20261210_164550", "I": "i1_20261212_075103",
          "J": "j1_20261213_055404", "K": "k1_20261214_155230", "N": N_RUN, "P": P_RUN}
# the runs whose first manifest the record reads, in its order: Phase K's is in its first block's directory;
# Phases N and P are not in PHASES (above); their runs' manifests are read all the same
MANIFESTS = ([(ph, PHASES[ph]["run"], "sq1") for ph in PHASES if ph != "K"] + [("K", PHASES["K"]["run"], "b01")]
             + [("N", N_RUN, "sq1"), ("P", P_RUN, "sq1")])


def _git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout


def _when(c: str) -> datetime:
    return datetime.fromisoformat(_git("show", "-s", "--format=%cI", c).strip())


def _stamp(run: str) -> datetime:
    return datetime.strptime(run.split("_", 1)[1], "%Y%m%d_%H%M%S").replace(tzinfo=HOST_TZ)


def first_merge(c: str) -> tuple[str, datetime] | None:
    """The earliest merge committed by GitHub that holds commit c: c itself when it is one."""
    merge = None
    for m in [c] + _git("rev-list", "--ancestry-path", "--merges", f"{c}..HEAD").split():
        cn, cd = _git("show", "-s", "--format=%cn|%cI", m).strip().split("|")
        if cn == "GitHub" and (merge is None or datetime.fromisoformat(cd) < merge[1]):
            merge = (m, datetime.fromisoformat(cd))
    return merge


def registration_order() -> dict:
    """From the repository's history (a full clone): for each phase, the commit that first put its `## Phase`
    heading into PREREGISTRATION.md, the last commit before the run that changed PREREGISTRATION.md, and the
    first merge committed by GitHub that holds that last commit; with the run's start from its directory's
    name. The last commit is the last change in the history of the commit the run's env.txt records, when it
    records one. Committer dates other than GitHub's are set on the author's machine."""
    need(_git("rev-parse", "--is-shallow-repository").strip() == "false", "the history is shallow")
    heads = [x for x in _git("show", "HEAD:PREREGISTRATION.md").splitlines() if x.startswith("## Phase ")]
    edits = [(c, datetime.fromisoformat(d)) for c, d in
             (x.split() for x in _git("log", "--format=%H %cI", "--", "PREREGISTRATION.md").splitlines())]
    rows_ = []
    for ph, run in RUN_OF.items():
        head = next(h for h in heads if h.startswith(f"## Phase {ph}:"))
        first = next(c for c in _git("log", "--reverse", "--format=%H", "-S", head, "--",
                                     "PREREGISTRATION.md").split()
                     if head in _git("show", f"{c}:PREREGISTRATION.md"))
        start = _stamp(run)
        # the run's own commit when its env.txt records one: the last change in that commit's history, which is
        # what the run read; a change committed on another branch before the run started is not (Phase N's
        # run, from e53d2cd, started after a change on the disclosures branch). Without one, L1 to L3, the
        # last change committed before the run started
        ran = re.search(r"^git: ([0-9a-f]{40})", (RES / run / "env.txt").read_text(encoding="utf-8"), re.M)
        if ran:
            c, d = _git("log", "-1", "--format=%H %cI", ran.group(1), "--", "PREREGISTRATION.md").split()
            last = (c, datetime.fromisoformat(d))
            need(last[1] < start, f"Phase {ph}'s last change in its run's commit is not before the run")
        else:
            last = max(((c, d) for c, d in edits if d < start), key=lambda x: x[1])
        merge = first_merge(last[0])
        rows_.append({"phase": ph, "run": run, "registered": [first[:9], _when(first).isoformat()],
                      "last_change": [last[0][:9], last[1].isoformat()],
                      "merged": [merge[0][:9], merge[1].isoformat()], "start": start.isoformat()})
    return {"rows": rows_}


def manifests_against_history() -> list[dict]:
    """Each run's first manifest: the harness commit and dirty flag it records, and whether its runner's
    sha256 is that of bench/retest_runner.py at that commit (from the history)."""
    import hashlib
    out = []
    for ph, run, sub in MANIFESTS:
        m = json.loads((RES / run / sub / "manifest.json").read_text(encoding="utf-8"))
        h = m["harness_tree_sha"]
        blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{h['sha']}:bench/retest_runner.py"],
                              capture_output=True, check=True).stdout
        out.append({"run": run, "commit": h["sha"][:9], "dirty": h["dirty"],
                    "runner_matches": hashlib.sha256(blob).hexdigest() == m["runner_sha256"]})
    return out


PAIR = re.compile(r"^(?:positive )?control: pass \S+ pilot commit ([0-9a-f]{40}) run commit ([0-9a-f]{40})$", re.M)


def committed_envs() -> list[Path]:
    """results/<run>/env.txt for every run directory git tracks, in path order."""
    out = _git("ls-files", "-z", "--", ":(glob)results/*/env.txt")
    return sorted(ROOT / p for p in out.split("\0") if p)


def pilot_ancestry() -> dict:
    """Every committed run's pilot and run commits (env.txt), with what analysis/g_report.py's
    pilot_commit_problems gives for them from this full clone. The runs are the env.txt files git tracks
    directly under results/: a run directory left in the working tree and not committed does not count."""
    import g_report as G
    need(_git("rev-parse", "--is-shallow-repository").strip() == "false", "the history is shallow")
    out = {}
    for env in committed_envs():
        for pilot, head in PAIR.findall(env.read_text(encoding="utf-8")):
            out[f"{pilot} {head}"] = G.pilot_commit_problems(pilot, head, ROOT)
    return out


def write_ancestry() -> None:
    (ROOT / "docs" / "pilot_ancestry.json").write_text(json.dumps(pilot_ancestry(), indent=1) + "\n",
                                                        encoding="utf-8")


def write_record() -> None:
    write_ancestry()
    rec = registration_order()
    rec["manifests"] = manifests_against_history()
    with urllib.request.urlopen(REPO_API, timeout=30) as r:
        rec["repository_created"] = json.load(r)["created_at"]
    RECORD.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")


def _hm(iso: str) -> str:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(HOST_TZ).strftime("%m-%d %H:%M")

# upstream, as `gh api repos/ggml-org/llama.cpp/issues/<n>` gave it on 2026-12-15: (state, created, merged), the
# dates in UTC+8, the README's convention (the API gives UTC: #34210 2026-12-09T16:23:56Z, #33682 merged
# 2026-12-07T17:48:38Z)
UPSTREAM = {25618: ("open", "2026-07-13", None), 32081: ("open, a draft", "2026-11-11", None),
            34210: ("open", "2026-12-10", None), 33673: ("open", "2026-12-04", None),
            33702: ("merged", "2026-12-04", "2026-12-05"), 33695: ("open", "2026-12-04", None),
            33682: ("merged", "2026-12-04", "2026-12-08")}
LL = "https://github.com/ggml-org/llama.cpp"
# outside measurements, as each page read on 2026-12-15 gives them
CPUCHIP = ("https://github.com/cpuchip/qwen4-3090", ("1.30", "1.29", "1.17"), "1.0")
INSIDER = ("https://insiderllm.com/guides/qwen-4-35b-a3b-rtx-3090-3060/", "2026-12-11", ("0.98", "1.12"))
UNSLOTH = ("https://unsloth.ai/docs/models/qwen4", "2026-12-08")
HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions"
HF_OPENED = {66: "2026-12-07", 82: "2026-12-10"}


def link(n: int) -> str:
    kind = "issues" if n in (25618, 34210, 33673) else "pull"
    return f"[#{n}]({LL}/{kind}/{n})"


def order_record() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


def order_texts() -> dict[str, str]:
    rec = order_record()
    rows_ = rec["rows"]
    late = [r["phase"] for r in rows_ if r["merged"][1] >= r["start"]]
    early = [r["phase"] for r in rows_ if r["merged"][1] < r["start"]]
    need(late == ["L1", "L2", "L3", "A", "B"] and early == [r["phase"] for r in rows_][5:],
         "the phases merged on GitHub after their runs are not L1 to B")
    created = datetime.fromisoformat(rec["repository_created"].replace("Z", "+00:00"))
    l1 = datetime.fromisoformat(rows_[0]["start"])
    mins = int((created - l1).total_seconds() // 60)
    need(created > l1, "the repository was created before L1 started")
    gaps = [int((datetime.fromisoformat(r["start"]) - datetime.fromisoformat(r["last_change"][1])).total_seconds())
            for r in rows_ if r["phase"] in late]
    out = {}
    out["README.md, the registrations"] = para(
        "Every phase was written down and committed before it ran, in [PREREGISTRATION.md](PREREGISTRATION.md); "
        "this page summarises the results.",
        f"For Phases {late[0]} to {late[-1]} the evidence of that order is the commits' own times, set on the "
        f"author's machine, {min(gaps)} to {max(gaps)} seconds before each run: the GitHub repository was created "
        f"{mins} minutes after L1 started, and these registrations reached GitHub after their runs had begun.",
        f"From Phase {early[0]} on, each registration, with every change made to it before the run, was merged on "
        "GitHub before the run started ([the order](#the-order-of-registrations-and-runs)).")
    tab = ["| phase | registration first committed | last change before the run | run started | first GitHub merge "
           "holding the last change |", "|---|---|---|---|---|"]
    for r in rows_:
        f = lambda x: datetime.fromisoformat(x).astimezone(HOST_TZ).strftime("%m-%d %H:%M:%S")
        tab.append(f"| {r['phase']} | `{r['registered'][0]}` {f(r['registered'][1])} | `{r['last_change'][0]}` "
                   f"{f(r['last_change'][1])} | {f(r['start'])} | `{r['merged'][0]}` {f(r['merged'][1])} |")
    out["README.md, the order"] = "\n\n".join([
        '<a id="the-order-of-registrations-and-runs"></a>' + "\n" + para(
            "**The order of registrations and runs** (the host's local time, UTC+8; the run starts are the run "
            "directories' names, the merges GitHub's own commits, the other times the author's machine's; "
            "`analysis/disclosures.py --record` reads them from a full clone into "
            "[`docs/registration_order.json`](docs/registration_order.json)):"),
        "\n".join(tab),
        para("Phase A's registration was revised after its pilot and before its run, so a change made before a "
             "run can still follow what a pilot showed; each addendum, revision and erratum in PREREGISTRATION.md "
             "carries its date in its heading.")])
    man = rec["manifests"]
    need(all(m["dirty"] for m in man), "a run's manifest records a clean checkout")
    out["README.md, how: the manifests"] = para(
        f"Each of the {len(man)} llama-server runs' manifests records the harness commit it ran from and "
        "`dirty: True`. The flag is `git status --porcelain` not empty, which a file git does not track sets as "
        "much as a changed one, so it does not by itself say a tracked file differed; in "
        f"{sum(m['runner_matches'] for m in man)} of the {len(man)} the runner's recorded sha256 is that of "
        "`bench/retest_runner.py` at the recorded commit (in the record above).")
    out["README.md, how: the registrations"] = para(
        "Each phase is written into [PREREGISTRATION.md](PREREGISTRATION.md) and committed before it runs: the "
        "conditions, their order, the analysis, and a numeric prediction for each question.",
        "The commit history shows what was fixed before each run, with the limits the table below states.",
        "A result a phase did not predict is reported as an observation.",
        "Conditions run in rounds whose order alternates, cycles or is drawn at random, so that drift over a "
        "session (temperature, page cache, clocks) falls on every condition alike.",
        "A condition that crashes or runs out of memory is reported as that.")
    return out


def outside_texts() -> dict[str, str]:
    u = UPSTREAM
    out = {}
    out["README.md, not covered: upstream"] = para(
        "What llama.cpp has found or changed since this build.",
        f"Issue {link(25618)} ({u[25618][0]}) reports that greedy output with speculation differs from greedy "
        "output without it on quantised models; a comment of 2026-10-27 traces it on CUDA to the matrix-vector "
        "kernel summing in another order for one token than for a verification batch, and to flash attention "
        f"running another kernel. Pull request {link(32081)}, an opt-in batch-invariant mode, is {u[32081][0]}.",
        f"Issue {link(34210)} ({u[34210][0]}, {u[34210][1]}) reports that MTP's output depends on whether the server "
        "has already answered a request; every measured request here came after the server's warm-up.",
        f"Pull request {link(33702)}, merged on {u[33702][2]} and not in either build here, says that with MTP on "
        "Qwen4-35B-A3B's prompt processing is 9 to 10 % slower and shortens it; Phase G's and Phase J's "
        "end-to-end results were reached without it.",
        f"Issue {link(33673)} ({u[33673][0]}) reports an illegal memory access with MTP at depth 2 or more and "
        "two slots; the crashes here had another signature, an Xid 109 while a prompt was processed, with one "
        "slot, and also without speculation.",
        initial="- ", indent="  ")
    out["README.md, not covered: other settings"] = para(
        "Thinking off on the new file, and other drafters. The depth chosen holds for one request at a time, "
        "thinking on, greedy decoding and the prompts named above; thinking off was measured only with the old "
        f"file on the registered build (Phase D2), and DFlash2 drafters, which pull request {link(33695)} "
        f"({u[33695][0]}) adds for Qwen4-35B-A3B, were not tested.",
        initial="- ", indent="  ")
    cu, (c1, c2, c3), temp = CPUCHIP
    iu, idate, (s_, l_) = INSIDER
    out["README.md, other: MTP elsewhere"] = para(
        "MTP on Qwen4-35B-A3B elsewhere, each with other settings, files and builds.",
        f"On one RTX 3090, [cpuchip/qwen4-3090]({cu}) measured MTP with thinking on at temperature {temp} at {c1}, "
        f"{c2} and {c3} times the rate without speculation at `--spec-draft-n-max` 1, 2 and 3, and at n-max 3 a "
        "lower total rate than without speculation from two streams in flight up.",
        f"On one RTX 3090, [InsiderLLM]({iu}) (updated {idate}) measured the MTP weights of 2026-12-07 at n-max 2 "
        f"with UD-Q4_K_M at temperature 0, over three rounds of one short and one long prompt, at {s_} and {l_} "
        "times the rate without MTP.",
        f"unsloth's [page for the model]({UNSLOTH[0]}) (last updated {UNSLOTH[1]}) recommends draft depth 2 and "
        "says depths 3 and 4 were slower than depth 2.",
        f"In the model repository's discussion [#66]({HF}/66) (opened {HF_OPENED[66]}) a user reported 130 tok/s "
        f"on an RTX 3090 with two draft tokens and no change from the new MTP layer; in [#82]({HF}/82) (opened "
        f"{HF_OPENED[82]}) a user reported the old and the new MTP layer giving byte-identical output at "
        "temperature 0 on eight prompts, as the two heads did here.",
        initial="- ", indent="  ")
    return out


@functools.lru_cache(maxsize=None)
def a_rule() -> tuple[float, float, float]:
    """Phase A, depth 1 against depth 2 (the highest estimate): the estimate, its one-sided upper bound at the
    registered level (95 %, Bonferroni over the three other depths) and at 95 % without the correction, by
    analysis/a_report.py's own interval."""
    import a_report as AR
    ix, _, blocks, prompts = phase_ix("A")
    d = {(p, b): lrate(x) - lrate(bs[0]) for p, b, x, bs in pairs(ix, mtp(1, "A"), [mtp(2, "A")], prompts, blocks)}
    ps = sorted({p for p, _ in d}, key=str)
    bl = sorted({b for _, b in d})
    pp = [statistics.fmean([d[(p, b)] for b in bl if (p, b) in d]) for p in ps]
    pb = [statistics.fmean([d[(p, b)] for p in ps if (p, b) in d]) for b in bl]
    m, se, df = AR.combined(pp, pb)
    return (math.exp(m), math.exp(AR.interval(m, se, df, 1 - 2 * AR.ALPHA / 3)[1]),
            math.exp(AR.interval(m, se, df, 1 - 2 * AR.ALPHA)[1]), math.exp(AR.interval(m, se, df, 1 - AR.ALPHA)[1]))


@functools.lru_cache(maxsize=None)
def i_windows() -> dict:
    """Phase I: each streamed request's windows, bench/i_stream.py's, by (arm, block, prompt)."""
    sys.path.insert(0, str(ROOT / "bench"))
    import i_stream as IS
    ix, arms, blocks, prompts = phase_ix("I")
    return {(a, b, p): IS.windows(ix[(a, b, p)]["stream"]["steps"], ix[(a, b, p)]["predicted_n"])
            for a in arms if "nostream" not in a for b in blocks for p in prompts}


@functools.lru_cache(maxsize=None)
def i_within(depth: int = 3) -> dict:
    """Phase I, depth 2 against `depth` on the prompts at which both reached 1,024 tokens in every block: the
    ratio in window 1, in window 2 and their change (window 2 over window 1), each with its 95 % interval by
    analysis/a_report.py's estimator; and depth 2's tokens a step in windows 1 and 2, the mean over those
    requests."""
    import a_report as AR
    _, _, blocks, prompts = phase_ix("I")
    w = i_windows()
    a, b = mtp(2, "I"), mtp(depth, "I")
    ps = [p for p in prompts if all(w[(x, bl, p)][1]["placed"] for x in (a, b) for bl in blocks)]
    out = {"prompts": len(ps)}
    for name, f in (("w1", lambda k: math.log(w[(a,) + k][0]["rate"] / w[(b,) + k][0]["rate"])),
                    ("w2", lambda k: math.log(w[(a,) + k][1]["rate"] / w[(b,) + k][1]["rate"])),
                    ("change", lambda k: math.log(w[(a,) + k][1]["rate"] / w[(b,) + k][1]["rate"])
                     - math.log(w[(a,) + k][0]["rate"] / w[(b,) + k][0]["rate"]))):
        pp = [statistics.fmean([f((bl, p)) for bl in blocks]) for p in ps]
        pb = [statistics.fmean([f((bl, p)) for p in ps]) for bl in blocks]
        m, se, df = AR.combined(pp, pb)
        lo, hi = AR.interval(m, se, df, 0.95)
        out[name] = (math.exp(m), math.exp(lo), math.exp(hi))
    out["tps"] = tuple(statistics.fmean([w[(a, bl, p)][i]["tokens_a_step"] for bl in blocks for p in ps]) for i in (0, 1))
    return out


@functools.lru_cache(maxsize=None)
def i_tps_same() -> dict:
    """Phase I, each depth: its tokens a step in window 2 over window 1 within the same responses, those of
    the prompts question 2 judged (the depth and no speculation both reached 1,024 tokens in at least four of
    the six blocks), the mean over those requests in each window."""
    _, _, blocks, prompts = phase_ix("I")
    w = i_windows()
    base = f"baseline{NEW}"
    out = {}
    for n in (1, 2, 3, 4):
        a = mtp(n, "I")
        keep = [(bl, p) for p in prompts
                for bls in [[bl for bl in blocks if w[(a, bl, p)][1]["placed"] and w[(base, bl, p)][1]["placed"]]]
                if len(bls) >= 4 for bl in bls]
        t1 = statistics.fmean(w[(a, bl, p)][0]["tokens_a_step"] for bl, p in keep)
        t2 = statistics.fmean(w[(a, bl, p)][1]["tokens_a_step"] for bl, p in keep)
        out[n] = (t2 / t1, len({p for _, p in keep}))
    return out


@functools.lru_cache(maxsize=None)
def j_tokens_a_step() -> dict:
    """Phase J, each MTP arm and level, over whole responses: tokens a step pooled over the level's requests,
    sum(n - 1) / sum(n - 1 - accepted), and the mean over requests of each request's own ratio."""
    out = {}
    for arm in sorted({r["_arm"] for r in rows("J")}):
        if is_baseline(arm) or "nostream" in arm:
            continue
        for lv in sorted({int(r["level"]) for r in rows("J")}):
            rs = [r for r in rows("J") if r["_arm"] == arm and int(r["level"]) == lv]
            steps = [r["predicted_n"] - 1 - r["draft_n_accepted"] for r in rs]
            out[(arm, lv)] = (sum(r["predicted_n"] - 1 for r in rs) / sum(steps),
                              statistics.fmean((r["predicted_n"] - 1) / st for r, st in zip(rs, steps)))
    return out


@functools.lru_cache(maxsize=None)
def m_old1_new2() -> tuple[float, float]:
    """Phase M: the old file at depth 1 against the new file at depth 2, the arms compared directly, and each
    arm's ratio to its own file's baseline divided, prompt by prompt and block by block."""
    ix, _, blocks, prompts = phase_ix("M")
    o1, n2 = "spec-mtpe-n1-pr33778", mtp(2, "M")
    direct = geo(ix, o1, [n2], prompts, blocks)
    d = []
    for p in prompts:
        v = [lrate(ix[(o1, b, p)]) - lrate(ix[("baseline-pr33778", b, p)])
             - lrate(ix[(n2, b, p)]) + lrate(ix[(f"baseline{NEW}", b, p)]) for b in blocks]
        d.append(statistics.fmean(v))
    return direct, math.exp(statistics.fmean(d))


@functools.lru_cache(maxsize=None)
def k_energy() -> dict:
    """Phase K, from analysis/k_report.py's own reading of the run: question 2 on the energy at 420 W with the
    one-sided level corrected over the five limits (depth 1's lower bound against depth 2 by each reading,
    and the depth the rule gives), and the window left out for its readings' disagreement: where its counter
    and field-186 readings stand among its arm's four passes at that limit, and how far keeping it moves the
    counter estimates of the comparisons it enters, with their verdicts."""
    from unittest import mock
    import g_report as G
    import k2_predictions as K2
    import k_report as KR
    run = RES / PHASES["K"]["run"]
    data = KR.load(run)
    wins = KR.windows(run, sorted(p for p in run.iterdir() if p.is_dir() and (p / "k").is_dir()))
    rd = KR.Reading(data, [dict(w) for w in wins])
    lv = G.one_sided(1 - (1 - K2.Q2_ONE_SIDED) / len(K2.LIMITS))
    d1, d2, d3 = KR.DEPTHS
    out = {"level": 1 - (1 - K2.Q2_ONE_SIDED) / len(K2.LIMITS), "lo": {}, "pick": {}}
    for x in KR.READINGS:
        est = {a: rd.energy_ratio(a, K2.REF, KR.BASE, K2.REF, lv, x) for a in KR.DEPTHS}
        pair = {(a, b): rd.energy_ratio(a, K2.REF, b, K2.REF, lv, x) for a in KR.DEPTHS for b in KR.DEPTHS if a != b}
        out["lo"][x] = math.exp(pair[(d1, d2)]["lo"])
        out["pick"][x] = K2.phase_a({a: e["m"] for a, e in est.items()}, {k: e["lo"] for k, e in pair.items()}, True)
    left = [k for k in rd.ratio if k not in rd.fig]
    need(len(left) == 1, "not one window left out")
    arm, blk = left[0]
    lim = KR.limit_of(blk)
    with mock.patch.object(KR, "tolerance", lambda: float("inf")):
        keep = KR.Reading(data, [dict(w) for w in wins])
    passes = [KR.block_of(lim, q) for q in range(1, K2.PASSES + 1)]
    for x in KR.READINGS:
        vals = sorted(keep.fig[(arm, b)][x] for b in passes)
        out[x + "_rank"] = vals.index(keep.fig[(arm, blk)][x]) + 1
    moves, same = [], True
    comps = [(d1, lim, KR.BASE, lim, K2.Q1_LEVEL), (d2, lim, d1, lim, K2.Q1_LEVEL), (d3, lim, d1, lim, K2.Q1_LEVEL),
             (d1, lim, d1, K2.REF, K2.Q3_LEVEL)]
    for a, la, c, lc, level in comps:
        r0, r1 = rd.energy_ratio(a, la, c, lc, level, "counter"), keep.energy_ratio(a, la, c, lc, level, "counter")
        moves.append(abs(math.exp(r1["m"]) - math.exp(r0["m"])))
        same = same and KR.direction(r0) == KR.direction(r1)
    out.update(arm=arm, limit=lim, n=len(comps), move=max(moves), same=same, passes=len(passes))
    return out



def lent() -> str:
    """The figures analysis/i_results.py, j_results.py, k_results.py and m_results.py take from this script, as
    they print them: the README censuses of those phases admit these besides their reports' own."""
    e2e = end_to_end()
    ke = k_energy()
    w42 = estimators()["M4/2"]
    return " ".join([*(f4(x) for x, _ in i_tps_same().values()),
                     *(f"{x:.2f}" for v in e2e.values() for x in v[:2]),
                     f"{ke['level'] * 100:.1f}", *(f"{x:.4f}" for x in ke["lo"].values()), f"{ke['move']:.4f}",
                     *(f4(x) for x in w42[1:])])


ERRATA_DATE = "2026-12-15"


def errata() -> dict[str, str]:
    """The errata of ERRATA_DATE, each placed at the end of the section of the phase it corrects, after that
    phase's results, as the file's earlier errata stand after the parts they correct."""
    iw3, iw4 = i_within(3), i_within(4)
    for iw in (iw3, iw4):
        w1, w2, ch = iw["w1"], iw["w2"], iw["change"]
        need(w1[1] > 1 and w2[1] > 1 and ch[1] < 1 < ch[2], "Phase I's within-prompt change is shown, or depth 2 "
             "is not faster than depths 3 and 4 in both windows on those prompts")
    jt = j_tokens_a_step()
    need(all(m != pl for pl, m in jt.values()), "Phase J's two readings of tokens a step agree")
    order = [("spec-mtpe-n1-pr33778", "the old file at depth 1"), (mtp(1, "J"), "the new file at depth 1"),
             (mtp(2, "J"), "the new file at depth 2"), (mtp(3, "J"), "the new file at depth 3")]
    levels = sorted({lv for _, lv in jt})
    pooled = "; ".join(f"{name} {', '.join(f'{jt[(a, lv)][0]:.3f}' for lv in levels)}" for a, name in order)
    means = "; ".join(f"{name} {', '.join(f'{jt[(a, lv)][1]:.3f}' for lv in levels)}" for a, name in order)
    direct, own = m_old1_new2()
    need(f"{own:.4f}" == "0.9081" and f"{direct:.4f}" != f"{own:.4f}", "Phase M's 0.9081 is not the ratio of the "
         "two arms' own ratios, or equals the direct one")
    tail = "No verdict changes; `analysis/disclosures.py` prints these figures from the run."

    def within(iw: dict, d: int) -> str:
        w1, w2, ch = iw["w1"], iw["w2"], iw["change"]
        return (f"on the {iw['prompts']} prompts at which depths 2 and {d} both reached 1,024 tokens in every "
                f"block, depth 2 against depth {d} was {f4(w1[0])} in window 1 and {f4(w2[0])} in window 2, a change "
                f"of {f4(ch[0])} (95 %: {f4(ch[1])} to {f4(ch[2])})")
    out = {}
    out["PREREGISTRATION.md, erratum to Phase I"] = "\n\n".join([
        f"### Erratum to Phase I's results: what the windows compare, {ERRATA_DATE}",
        para("The results above say, among what was described and not judged, that \"the deeper depths lost "
             "ground to depth 2 after window 1\". The figures behind it compare different prompts: window 1 holds "
             "every response, window 2 only those that reached 1,024 tokens.",
             f"Within the same prompts, {within(iw3, 3)}, and {within(iw4, 4)}; neither change was shown.",
             f"Depth 2's tokens a step in the first of those sets of responses went from {iw3['tps'][0]:.3f} to "
             f"{iw3['tps'][1]:.3f}, the mean over requests (the windows of `bench/i_stream.py`).",
             "So the change between windows quoted there is one of prompts, not shown to be one of the position "
             "in a response.", tail)])
    out["PREREGISTRATION.md, erratum to Phase H"] = "\n\n".join([
        f"### Erratum to the #33778 build record's note, {ERRATA_DATE}",
        para("Phase H's registration above says that the repository copy of the #33778 build record has its second "
             "line redacted, the local path of the script that wrote it and the host name left out.",
             "The unredacted file, with the sha256 the copy cites, was committed in `b436b8d`, which is in this "
             "repository's history, and the host name stands in other committed files, among them the kernel log "
             "lines the reports quote. The copy leaves the line out of the file; it does not keep it out of the "
             "repository.")])
    out["PREREGISTRATION.md, erratum to Phase J"] = "\n\n".join([
        f"### Erratum to Phase J: tokens a step and 0.9081, {ERRATA_DATE}",
        para("Phase J's tokens a step are each level's tokens over its steps, pooled over the level's requests: the "
             "sum of n - 1 over the sum of n - 1 less the accepted tokens, over whole responses.",
             f"At {levels[0]:,} and {levels[1]:,} tokens that gives {pooled}, the figures the results above and the "
             "README give.",
             "Phase H's registration defines tokens a step per request, (n - 1) / (n - 1 - accepted), and Phase J's "
             f"did not say which; averaged over requests that way the figures are {means}.",
             "Phase J's registration and the README also give 0.9081 for the old file at depth 1 against the new "
             "file at depth 2 on Phase M's prompts: that is each arm's ratio to its own file's baseline, divided; "
             f"the two arms compared directly, prompt by prompt and block by block, give {f4(direct)}.", tail)])
    return out


# ---- how to recompute -----------------------------------------------------------------------
# (committed report, the command that writes it, run from the repository's root); tests/test_reports.py
# regenerates each and compares it byte for byte
REPORTS = [
    ("analysis/l1_report_l1_20261205_004021.md", "analysis/l1_report.py results/l1_20261205_004021"),
    ("analysis/l2_report_l2_20261205_012903.md", "analysis/l2_report.py results/l2_20261205_012903"),
    ("analysis/l3_report_l3_20261205_025955.md", "analysis/l3_report.py results/l3_20261205_025955"),
    ("analysis/l3_dips_l3_20261205_025955.md", "analysis/l3_dips.py results/l3_20261205_025955"),
    ("analysis/a_report_a_20261205_144004.md", "analysis/a_report.py results/a_20261205_144004"),
    ("analysis/a_report_a2_20261206_172812.md",
     "analysis/a_report.py results/a2_20261206_172812 results/a_20261205_144004"),
    ("analysis/a_extra_a_20261205_144004.md", "analysis/a_extra.py results/a_20261205_144004"),
    ("analysis/a_more_a_20261205_144004.md", "analysis/a_more.py results/a_20261205_144004"),
    ("analysis/a_predictions_output.md", "analysis/a_predictions.py"),
    ("analysis/b_report_b_20261205_191636.md", "analysis/b_report.py results/b_20261205_191636"),
    ("analysis/b_extra_b_20261205_191636.md", "analysis/b_extra.py results/b_20261205_191636"),
    ("analysis/d_report_d1_20261206_191559.md", "analysis/d_report.py results/d1_20261206_191559"),
    ("analysis/d_report_d2_20261206_230950.md", "analysis/d_report.py results/d2_20261206_230950"),
    ("analysis/d_report_d3_20261207_020901.md", "analysis/d_report.py results/d3_20261207_020901"),
    ("analysis/d_report_e1_20261207_065552.md", "analysis/d_report.py results/e1_20261207_065552"),
    ("analysis/d_report_f1_20261207_163236.md", "analysis/d_report.py results/f1_20261207_163236"),
    ("analysis/crash_summary_20261207.md",
     "analysis/crash_summary.py analysis/a_report_a_20261205_144004.md analysis/a_report_a2_20261206_172812.md "
     "analysis/d_report_d1_20261206_191559.md analysis/d_report_d2_20261206_230950.md "
     "analysis/d_report_d3_20261207_020901.md analysis/d_report_e1_20261207_065552.md "
     "analysis/d_report_f1_20261207_163236.md"),
    ("analysis/e_more_e1_20261207_065552.md", "analysis/e_more.py results/e1_20261207_065552"),
    ("analysis/f_precision_e1_20261207_065552.md", "analysis/f_precision.py results/e1_20261207_065552"),
    ("analysis/f_predictions_e1_20261207_065552.md", "analysis/f_predictions.py results/e1_20261207_065552"),
    ("analysis/f_reuse_e1_20261207_065552.md", "analysis/f_reuse.py results/e1_20261207_065552"),
    ("analysis/g_predictions_output.md", "analysis/g_predictions.py"),
    ("analysis/g_predictions_output_122880.md", "analysis/g_predictions.py --ctx 122880"),
    ("analysis/g_predictions_output_114688.md", "analysis/g_predictions.py --ctx 114688"),
    ("analysis/g_report_g1_20261208_110258.md", "analysis/g_report.py results/g1_20261208_110258"),
    ("analysis/g_more_g1_20261208_110258.md", "analysis/g_more.py results/g1_20261208_110258"),
    ("analysis/h_predictions_output.md", "analysis/h_predictions.py"),
    ("analysis/h_report_h1_20261209_021336.md", "analysis/h_report.py results/h1_20261209_021336"),
    ("analysis/h_more_h1_20261209_021336.md", "analysis/h_more.py results/h1_20261209_021336"),
    ("analysis/m_predictions_output.md", "analysis/m_predictions.py"),
    ("analysis/m_report_m1_20261210_164550.md", "analysis/m_report.py results/m1_20261210_164550"),
    ("analysis/i_predictions_output.md", "analysis/i_predictions.py"),
    ("analysis/i2_predictions_output.md", "analysis/i2_predictions.py"),
    ("analysis/i_report_i1_20261212_075103.md", "analysis/i_report.py results/i1_20261212_075103"),
    ("analysis/j2_predictions_output.md", "analysis/j2_predictions.py"),
    ("analysis/j_report_j1_20261213_055404.md", "analysis/j_report.py results/j1_20261213_055404"),
    ("analysis/k2_predictions_output.md", "analysis/k2_predictions.py"),
    ("analysis/k_report_k1_20261214_155230.md", "analysis/k_report.py results/k1_20261214_155230"),
    ("analysis/n_predictions_output.md", "analysis/n_predictions.py"),
    ("analysis/n_report_n1_20261216_103002.md", "analysis/n_report.py results/n1_20261216_103002"),
    ("analysis/p_predictions_output.md", "analysis/p_predictions.py"),
    ("analysis/p_report_p1_20261218_092059.md", "analysis/p_report.py results/p1_20261218_092059"),
]


def recompute_texts() -> dict[str, str]:
    out = {}
    lines = ["| report | command |", "|---|---|"]
    for rep, cmd in REPORTS:
        lines.append(f"| [`{Path(rep).name}`]({rep}) | `python3 {cmd}` |")
    out["README.md, how to recompute"] = "\n\n".join([
        "## How to recompute",
        para("Clone the whole history, not a shallow copy or an archive: the reports of Phases G and J check that "
             "each load pilot's commit is an ancestor of its run's, and without the history they read the answers "
             "recorded in [`docs/pilot_ancestry.json`](docs/pilot_ancestry.json) and say so when a pair is not "
             "there; the order of registrations and runs is checked against the history only in a full clone."),
        para("The analysis and the tests use the standard library alone and run here with Python 3.13, except "
             "`analysis/plot.py`, `analysis/e_predictions.py` and `analysis/g_more.py`, which need the packages in "
             "[`requirements.txt`](requirements.txt); `analysis/g_more.py` also reads the model's first GGUF file "
             "and the llama.cpp clone's gguf-py. Each "
             "committed report is its script's output from the run's committed files, and `tests/test_reports.py` "
             "regenerates every one from any directory and compares it byte for byte. A report notes when "
             "`bench/retest_runner.py` in the tree is not the one the run used; those note lines are expected "
             "for runs older than the tree."),
        "\n".join(lines),
        para("Phases G and J read prompt files that `bench/g_prompts.py` builds into `bench/g_build`, which git does "
             "not track, from four books, llama.cpp source files at the pinned commit and the model's tokenizer. "
             "The books are kept as fixed copies in `bench/g_sources/`, gzipped, the bytes whose sha256 "
             "`bench/g_sources.json` pins: unpack them into `bench/g_build/sources/` and build with `--offline`, "
             "and Gutenberg's own copies, which may change, are not needed. Without those prompt files the G and J "
             "reports note that they could not compare them, and `tests/test_reports.py` compares them without "
             "those note lines; it skips `analysis/g_more.py`, and says why, when what that script reads is "
             "missing."),
        para("Running a phase again needs what the repository does not hold: the llama.cpp builds "
             "(`build_llamacpp.sh`, and `bench/build_pr33778.sh` for the #33778 tree, checked by its tree id), "
             "the weights (`fetch_quant.sh`), an RTX 3090 with the NVIDIA driver, passwordless `sudo` for the "
             "kernel log and the clocks, an X server on display :0 for `nvidia-settings`, and, for the drivers' "
             "start checks, a settings file in the operator's home directory (`bench/run_a.sh` lines 132 and 133 "
             "and the same check in `bench/run_b.sh`, `bench/run_d.sh` and `bench/run_replay.sh`); the drivers "
             "stop when any is missing." + (
                 " The verdict line of the last full mutation run, with its commit and date, is kept in "
                 "[`tests/MUTATION_RUN.txt`](tests/MUTATION_RUN.txt)."
                 if (ROOT / "tests" / "MUTATION_RUN.txt").exists() else "")),
    ])
    return out


@functools.lru_cache(maxsize=None)
def environment() -> dict:
    """Every run's env.txt: the kernel line, the stock server's compiler and the CPUs the client and sampler
    were pinned to (the server's are its command line's taskset)."""
    out = {"kernel": set(), "compiler": set(), "client": set()}
    for ph in PHASES:
        env = (RES / PHASES[ph]["run"] / "env.txt").read_text(encoding="utf-8")
        m = re.search(r"^Linux \S+ (\S+) .*?(Debian [0-9.+~a-z-]+)", env, re.M)
        out["kernel"].add(m.group(1) if m else None)
        c = re.search(r"^llama-server: version: .* built with (GNU [0-9.]+) for", env, re.M)
        out["compiler"].add(c.group(1) if c else None)
        p = re.search(r"client cpus: (\S+)\s+sampler cpu: (\S+)", env)
        out["client"].add(p.groups() if p else None)
    return out


def environment_texts() -> dict[str, str]:
    env = environment()
    need(len(env["kernel"]) == 1 and None not in env["kernel"] and len(env["compiler"]) == 1
         and None not in env["compiler"] and env["client"] == {("8-10", "11")},
         "the runs' kernels, compilers or pinned CPUs are not one each")
    (kernel,), (cc,) = env["kernel"], env["compiler"]
    out = {}
    out["README.md, the environment rows"] = "\n".join([
        f"| Kernel | Linux {kernel}, the same in every llama-server phase's `env.txt` |",
        f"| Compiler | {cc} (`llama-server --version`) |",
        "| CPU pinning | llama-server on vCPUs 0 to 7 with 8 threads, the client on 8 to 10, the 1 s sampler on 11 |",
        "| Not recorded | how the guest's 12 vCPUs map to the i9-13900's performance and efficiency cores, and how the "
        "card is passed to the guest |"])
    out["README.md, not covered: virtual machine"] = para(
        "Bare metal. Every measurement ran in a virtual machine (a KVM guest with 12 vCPUs); how the host "
        "scheduled the vCPUs, and which cores they ran on, was not recorded.", initial="- ", indent="  ")
    return out


def report_ratios(name: str, arms: tuple[str, ...]) -> list[str]:
    """The ratio column of a committed report's table rows for these arms, in that order."""
    rep = (ROOT / "analysis" / name).read_text(encoding="utf-8")
    out = []
    for a in arms:
        m = re.search(rf"^\| {re.escape(a)} \| [^|]+ \| \d+ \| ([0-9.]+) \|", rep, re.M)
        need(m is not None, f"{name} has no row for {a}")
        out.append(m.group(1))
    return out


@functools.lru_cache(maxsize=None)
def server() -> dict:
    """Every llama-server command line of Phases A to K, as each arm-run file records it."""
    seen = defaultdict(set)
    for ph in PHASES:
        for c in cells(ph).values():
            argv = c["res"].get("argv") or []
            need("--no-cache-prompt" in argv, f"an arm-run of Phase {ph} ran with the prompt cache on")
            srv = argv[argv.index("-m"):] if "-m" in argv else []
            opt = lambda k: srv[srv.index(k) + 1] if k in srv else None
            seen[ph].add((opt("-c"), opt("-ctk"), opt("-ctv"), opt("-t"), argv[2] if argv[:2] == ["taskset", "-c"] else None,
                          opt("--load-mode"), opt("--parallel")))
            for r in c["res"].get("rows") or []:
                need(((r.get("timings") or {}).get("cache_n") or 0) == 0, f"a request of Phase {ph} reused a cached prompt")
    return {ph: sorted(v, key=str) for ph, v in seen.items()}


@functools.lru_cache(maxsize=None)
def efforts() -> dict:
    """Each phase: the reasoning efforts its server logs' example chat format names."""
    out = {}
    for ph in PHASES:
        got = set()
        for f in (RES / PHASES[ph]["run"]).rglob("*.log"):
            if "server_logs" in f.parts:
                got |= set(re.findall(r"Reasoning effort is set to (\w+)\.", f.read_text(encoding="utf-8", errors="replace")))
        out[ph] = got
    return out


def _span_pct(xs) -> str:
    lo, hi = pct(min(xs)), pct(max(xs))
    return f"{lo} %" if lo == hi else f"{lo} to {hi} %"


def texts() -> dict[str, str]:
    out: dict[str, str] = {}
    est = estimators()
    for ph, e in (("M", est["M"]), ("I", est["I"])):
        for n, (g, p) in e.items():
            need(p < g, f"Phase {ph}'s pooled figure at depth {n} is not below the per-prompt one")
        need(max(e, key=lambda n: e[n][1]) == 2, f"Phase {ph}'s pooled figures do not put depth 2 highest")
    g42, p42, lo42, hi42 = est["M4/2"]
    need(hi42 < 1 and lo42 < p42 < hi42, "Phase M's pooled depth 4 against depth 2 is not shown below 1")
    lo_share, _, n_share = prompt_share()
    floor = math.floor(100 * lo_share)
    r_aa, n_aa = a_a2()
    m_g = listed([f4(est["M"][n][0]) for n in est["M"]])
    m_p = listed([f4(est["M"][n][1]) for n in est["M"]])
    i_g = listed([f4(est["I"][n][0]) for n in est["I"]])
    i_p = listed([f4(est["I"][n][1]) for n in est["I"]])
    out["README.md, estimator and intervals"] = "\n\n".join([
        para("**Estimator.** The rate compared is llama-server's decode rate over each response: the tokens it "
             "generated over its decode time, prompt processing left out. A ratio between two settings, such as "
             "\"1.4338 times as fast\", is the geometric mean over prompts of each prompt's mean, over blocks, of "
             "the ratio of the two settings' rates in the same block, so every prompt weighs the same whatever the "
             "length of its responses.",
             "Weighted by tokens instead, as all tokens generated over all decode time, every MTP figure in Phases "
             f"M and I is lower, and more so at the deeper depths: in Phase M, the new file ran at {m_p} times the rate without speculation at "
             f"depths 1 to 5, against the {m_g} of the per-prompt measure, and in Phase I at {i_p} at depths 1 to 4, "
             f"against {i_g}.",
             f"Weighted by tokens, depth 4 in Phase M ran at {f4(p42)} of depth 2 (95 % bootstrap over prompts: {f4(lo42)} to "
             f"{f4(hi42)}), where the per-prompt figure, {f4(g42)}, separated neither; depth 2 has the highest "
             "figure weighted by tokens in both phases, so the depth chosen is the same by either measure. The "
             "registrations "
             "fixed the per-prompt measure, and the README quotes it unless it says \"weighted by tokens\"."),
        para("**Intervals.** An interval comes from two terms: how the ratio varies between prompts, read as a "
             "sample of prompts like them, and how it varies between blocks.",
             f"In each of the {n_share} comparisons of an MTP depth with no speculation in Phases H, M, I and K "
             f"(each power limit apart), the prompt term was at least {floor} % of the squared standard error, so "
             "\"not shown\" says the ratio could differ on other prompts of the kind, and with the prompts held "
             "fixed an interval would be far narrower.",
             "Each phase corrects its intervals for the comparisons within one question (Bonferroni within a "
             "family) and not across questions or phases, which is why the levels the README gives differ."),
    ])

    # what it found: the text, the reasoning and the cap
    same = {}
    for ph in ("H", "M", "I", "K"):
        for n in (1, 2):
            a = mtp(n, ph) if ph != "H" else f"spec-mtpe-n{n}-pr33778"
            s, t = same_text(ph, a, bases_of(ph, a)[0])
            same.setdefault(n, []).append(s / t)
    a_same = [s / t for s, t in (same_text("A", mtp(n, "A"), "baseline") for n in (1, 2, 3, 4))]
    j_same = [same_text("J", a, f"baseline{NEW}") for a in (mtp(1, "J"), mtp(2, "J"), mtp(3, "J"))]
    need(all(s == 0 for s, _ in j_same) and len({t for _, t in j_same}) == 1, "Phase J's texts")
    dt = depth_text()
    heads = [dt[(f"spec-mtpe-n{n}-pr33778", mtp(n, "M"))] for n in (1, 2, 3)]
    need(heads == [100, 100, 100], "the two heads' texts differ at some depth")
    d45 = dt[(mtp(4, "M"), mtp(5, "M"))]
    need(d45 == 100, "depths 4 and 5 do not give the same text")
    others = [v for (a, b), v in dt.items() if not is_baseline(a) and not is_baseline(b)
              and a.split("-")[2] != b.split("-")[2] and {a.split("-")[2], b.split("-")[2]} != {"n4", "n5"}]
    sh = {ph: by_arm_shares(ph) for ph in ("A", "H", "M", "K", "I")}
    hmk = [v for ph in ("H", "M", "K") for v in sh[ph].values()]
    a_ = list(sh["A"].values())
    need(min(x[2] for x in hmk + a_) > 0.5, "reasoning is not most of the characters at the 512-token cap")
    i_ = list(sh["I"].values())
    a_r = report_ratios("a_report_a_20261205_144004.md", ("spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n4"))
    d2_r = report_ratios("d_report_d2_20261206_230950.md", ("spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n4"))
    out["README.md, the text and the reasoning"] = para(
        "**MTP changed the generated text, and most of the text generated was reasoning.**",
        "With greedy decoding and thinking on, MTP's response was the same text as no speculation's in "
        f"{_span_pct(same[1])} of request pairs at depth 1 and {_span_pct(same[2])} at depth 2 in Phases H, M, I and "
        f"K, {_span_pct(a_same)} in Phase A and none of {j_same[0][1]} in Phase J.",
        f"Each depth gave its own text: on Phase M's 100 prompts no two depths gave the same text for more than "
        f"{max(others)}, but depths 4 and 5, which gave it for all {d45}; the two MTP heads gave the same text at "
        "each depth. So the rates compare different responses, and the quality of the text was not scored.",
        f"With responses of up to 512 tokens, {_span_pct([x[0] for x in hmk])} of each setting's responses in Phases "
        f"H, M and K and {_span_pct([x[0] for x in a_])} in Phase A ran to the cap, and {_span_pct([x[1] for x in hmk])} "
        f"and {_span_pct([x[1] for x in a_])} ended without an answer; reasoning was "
        f"{_span_pct([x[2] for x in hmk])} and {_span_pct([x[2] for x in a_])} of the characters generated.",
        f"In Phase I, with up to 2,048 tokens, {_span_pct([x[0] for x in i_])} ran to the cap and "
        f"{_span_pct([x[1] for x in i_])} ended without an answer.",
        f"With thinking off, in Phase D2, MTP ran at {listed(d2_r)} times the rate without speculation at depths 1, 2 "
        f"and 4, against Phase A's {listed(a_r)} with thinking on. [Not covered](#what-these-results-do-not-cover)",
        initial="- ", indent="  ")

    # what these results do not cover
    pos = positions()
    base_pos = pos[f"baseline{NEW}"][0]
    dep_pos = [pos[mtp(n, "I")][0] for n in (1, 2, 3, 4)]
    need(all(x < 1 for x in dep_pos) and all(a > b for a, b in zip(dep_pos, dep_pos[1:])) and abs(base_pos - 1) < 0.01,
         "Phase I's rate by position does not fall with depth, or moves without speculation")
    cs = capped_split()
    need(all(c < r for c, r, _ in cs.values()), "Phase M's gain on the capped prompts is not below the rest's")
    out["README.md, not covered: length"] = para(
        "Responses of one length. Within a response MTP was fastest at the start: in Phase I, over the same "
        f"responses of 512 tokens or more, tokens 257 to 512 ran at {listed([f4(x) for x in dep_pos])} of the rate "
        f"over tokens 2 to 64 at depths 1 to 4, and at {f4(base_pos)} without speculation.",
        "So a setting whose responses stop sooner, or a set of prompts with shorter responses, shows a larger gain: "
        "in Phase M, on the prompts at which every response of a depth and of no speculation ran to 512 tokens, the "
        f"new file ran at {listed([f4(cs[n][0]) for n in cs])} times the rate without speculation at depths 1 to 5, "
        f"and on the other prompts at {listed([f4(cs[n][1]) for n in cs])}.",
        "Phases M and K do not separate the position in a response from the kind of prompt.",
        initial="- ", indent="  ")
    e2e = end_to_end()
    (l1, (b1, a1, be1, pr1)), (l2, (b2, a2, be2, pr2)) = sorted(e2e.items())
    need(a1 > b1 and a2 > b2 and be1 > 512 and be2 > 512, "Phase J's new file at depth 2 is not slower end to end")
    srv = server()
    out["README.md, not covered: the prompt cache"] = para(
        "Requests that share a prompt prefix. Every server ran with the prompt cache off (`--no-cache-prompt`) and "
        "no request reused a cached prompt, so every request processed its whole prompt.",
        f"On those terms, in Phase J the new file at depth 2 took {a1:.2f} s a request on average at {l1:,} tokens "
        f"against {b1:.2f} s without speculation, and {a2:.2f} s against {b2:.2f} s at {l2:,}: MTP made the prompt "
        f"{pr1:.2f} and {pr2:.2f} times as long, and its faster decoding makes up for that only in responses of about "
        f"{round(be1, -1):,.0f} and {round(be2, -1):,.0f} tokens or more, which were not run.",
        initial="- ", indent="  ")
    out["README.md, not covered: shared prompts"] = para(
        f"Other prompts. Phase A2 ran Phase A's 40 prompts again, and their per-prompt ratios correlate at "
        f"{f4(r_aa)} over the {n_aa} pairs of depth and prompt, so A2 repeats the timing, not the prompts. Phases "
        "H, M, I and K ran the same 100 prompts and Phases G and J the same eight documents; no set was held out to "
        "test a depth chosen on them, and the choice follows the mix: on Phase M's prompts code and maths ran "
        "fastest at depth 5 and brainstorming, creative writing and general questions at depth 2.",
        initial="- ", indent="  ")
    bk = best_depth_by_kind()
    need([bk[k] for k in ("code", "math")] == [5, 5] and [bk[k] for k in ("brainstorming", "creative_writing",
                                                                         "general_qa")] == [2, 2, 2],
         "Phase M's fastest depth by kind of prompt")
    cr = crashes()
    spec = sum(c["spec"] for c in cr.values())
    spec_c = sum(c["spec_crashed"] for c in cr.values())
    base = sum(c["base"] for c in cr.values())
    base_c = sum(c["base_crashed"] for c in cr.values())
    geos = [c["geo"] for c in cr.values() if c["geo"] is not None]
    rt = repeat_text()
    need(rt["stock"][0] == 0, "an arm at stock clocks did not repeat its own text")
    out["README.md, not covered: retried runs"] = para(
        "Runs that crashed and ran again. In Phases A to F an arm-run that crashed was discarded whole and run "
        f"again after the last block: {spec_c} of {spec} speculative arm-runs and {base_c} of {base} without "
        f"speculation crashed, and {cr['A']['retried']} of Phase A's {cr['A']['complete']} complete cells and "
        f"{cr['F']['retried']} of Phase F's {cr['F']['complete']} were answered by such a run. The prompts a "
        f"crashed arm-run had answered ran at {f4(min(geos))} to {f4(max(geos))} of its rerun's rate on the same "
        "prompts, by phase; a cell with no complete arm-run was left out.",
        f"With the clock offsets a setting did not always repeat its own text: {rt['offsets'][0]} of "
        f"{rt['offsets'][1]:,} requests in Phases A to F, one at a time, differed from their setting's most common "
        f"text for the prompt, and none of {rt['stock'][1]:,} at stock clocks in Phases G to K. The prompt sets "
        "differ, so this does not attribute the difference to the offsets.",
        initial="- ", indent="  ")
    est_a, reg_a, unc_a, h_a = a_rule()
    need(reg_a >= 0.98 > unc_a, "Phase A's depth 1 is not near depth 2 at the registered level and slower without it")
    out["README.md, Phase A's rule"] = para(
        "The rule fixed before the run takes the smallest depth not shown more than 2 % slower than the fastest, "
        "on a one-sided upper bound at 98.33 % (95 %, Bonferroni over the three other depths).",
        f"It chose depth 1, by a narrow margin: depth 1 ran at {est_a:.3f} of depth 2, and its upper bound, "
        f"{reg_a:.3f}, was just above the 0.98 the rule needs.",
        f"At one-sided 95 % without the correction the bound would have been {f4(unc_a)}, and the rule would have "
        "chosen depth 2.",
        "The rule limits how often a depth is wrongly called more than 2 % slower, not how often one that is "
        "slower is kept; Phase E compared its settings with this depth 1, and Phase G kept it for long prompts.")
    figs = sorted({f.name.split("_")[1].upper() for f in (ROOT / "analysis").glob("plot_*.png")})
    need(figs == ["A", "B", "L2", "L3"], "the README's figures are of other phases")
    out["README.md, not covered: figures"] = para(
        f"Figures at stock clocks. The figures show Phases {listed(figs[2:] + figs[:2])} only, all run with the "
        "clock offsets; in Phase A's, \"chosen\" marks Phase A's choice of depth 1, which Phase H replaced with "
        "depth 2 for one request at a time with thinking on.", initial="- ", indent="  ")
    out.update(errata())
    hrep = (ROOT / "analysis" / "h_report_h1_20261209_021336.md").read_text(encoding="utf-8")
    hm = re.search(r"^\| choice \| spec-mtpe-n1 against spec-mtpe-n2 \| 100 \| \d+ \| ([0-9.]+) \| [0-9.]+ to "
                   r"([0-9.]+) \(([0-9.]+) %\)", hrep, re.M)
    need(hm is not None and hm.group(3) == "95.00" and h_a >= 0.98, "Phase H's choice row, or Phase A's bound at "
         "Phase H's level, is not as the text says")
    out["README.md, Phase A's and H's levels"] = para(
        f"The two bounds are at different levels: Phase A's, {reg_a:.3f}, is one-sided 98.33 % (Bonferroni over "
        f"three depths), and Phase H's, {hm.group(2)}, one-sided 97.5 %. At one-sided 97.5 % Phase A's bound "
        f"would be {f4(h_a)}, still above 0.98.")
    out["README.md, the estimator in what it found"] = para(
        "Every ratio below is a mean over prompts, each prompt weighing the same; weighted by tokens, the MTP "
        "figures of Phases M and I are lower ([estimator](#how-the-measurements-are-made)).")
    out.update(recompute_texts())
    out.update(environment_texts())
    out.update(order_texts())
    out.update(outside_texts())
    need(set(srv) == set(PHASES), "a phase without its server's command line")
    eff = efforts()
    need(all(eff[ph] == {"high"} for ph in PHASES), f"the server logs' reasoning effort is not high in every phase: {eff}")
    short = ("16384", "q8_0", "q8_0", "8", "0-7", "none", "1")
    long_ = ("114688", "f16", "f16", "8", "0-7", "none", "1")
    flight = {("65536", "q8_0", "q8_0", "8", "0-7", "none", "4"), ("131072", "q8_0", "q8_0", "8", "0-7", "none", "8")}
    need(all(srv[ph] == [long_] for ph in ("G", "J")) and set(srv["D3"]) == flight | {short}
         and all(srv[ph] == [short] for ph in PHASES if ph not in ("G", "J", "D3")),
         "the servers' settings are not the ones the text lists")
    out["README.md, the server"] = para(
        "**Server.** Each setting ran its own llama-server, pinned to vCPUs 0 to 7 with 8 threads, every layer on "
        "the card, flash attention on, the n-gram table copied into process memory (`--load-mode none`), one "
        "slot, the prompt cache off (`--no-cache-prompt`) and the K/V cache in q8_0 with a context of 16,384 "
        "tokens; in Phases G and J the K/V cache was f16 and the context 114,688 tokens, and in Phase D3 the "
        "settings with 4 and 8 requests in flight had 4 and 8 slots over 65,536 and 131,072 tokens. These are the "
        "command lines each arm-run's file records. The requests, from `bench/retest_runner.py`, used temperature "
        "0 and seed 42 and the chat template's default for thinking, which sets the reasoning effort to high (\"Reasoning "
        "effort is set to high.\" in each server log's example format), unless a phase turned thinking off; each "
        "server answered a short warm-up, one request for each request in flight, before its measured ones.")
    return out


def main(argv: list[str]) -> int:
    if argv == ["--record"]:
        write_record()
        return 0
    if argv == ["--ancestry"]:
        write_ancestry()
        return 0
    if argv:
        raise SystemExit("usage: disclosures.py [--record | --ancestry]")
    for name, t in texts().items():
        print(f"<!-- {name} -->\n{t}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
