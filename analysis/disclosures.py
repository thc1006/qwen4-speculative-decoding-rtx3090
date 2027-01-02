"""What the documents state about the measurements' limits, from the committed runs.

Prints the parts of README.md's documents that say how the figures are estimated, what an interval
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

import bisect
import csv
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

import session_activity as SA
import layout as LY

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
# Phases N, P, R, S and V are not in PHASES: the texts its analyses fill (the server's settings, the environment, the
# reasoning effort, the text's identity, the crashes) describe Phases A to K, and the servers of Phases P, R, S and V
# ran with two and four slots and with thinking off, settings those texts do not describe; the results of Phases N, P,
# R, S and V state their own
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
Q_RUN = "q1_20261224_162816"
R_RUN = "r1_20261227_091754"
S_RUN = "s1_20261229_032951"  # Phase S's judged run, its one rerun; its first run, RUN_OF["S"], got no verdicts
T_RUN = "t1_20261231_141350"  # Phase T's run, on the second host
V_RUN = "v1_20270101_123000"  # Phase V's run
# registered, and its report not yet in: a phase's runs enter these statements with its report, when its letter
# leaves here for RUN_OF. A run of theirs committed before then, a stopped one committed with its cause and run
# again, changes none of them
PENDING = ("W",)


def pending(run: str) -> bool:
    """Whether `run`, a directory's name under results/, is a run of a phase in PENDING."""
    got = re.fullmatch(r"([a-z])\d*_\d{8}_\d{6}", run)
    return bool(got) and got.group(1).upper() in PENDING


def existed(run: str, day: str | None) -> bool:
    """Whether `run`, a directory's name under results/, started on `day` (yyyy-mm-dd) or before; every run when
    `day` is None. A dated text of PREREGISTRATION.md is computed over the runs that existed at its date. A
    directory that is no run, such as the untracked results/dry of a dry run, existed at no date."""
    got = re.fullmatch(r"[a-z]\d*_(\d{8})_\d{6}", run)
    return day is None or bool(got) and got.group(1) <= day.replace("-", "")


# phase -> the first run directory of the phase (its stamp is when the driver started)
RUN_OF = {"L1": "l1_20261205_004021", "L2": "l2_20261205_012903", "L3": "l3_20261205_025955",
          "A": "a_20261205_144004", "B": "b_20261205_191636", "D": "d1_20261206_191559",
          "E": "e1_20261207_065552", "F": "f1_20261207_163236", "G": "g1_20261208_110258",
          "H": "h1_20261209_021336", "M": "m1_20261210_164550", "I": "i1_20261212_075103",
          "J": "j1_20261213_055404", "K": "k1_20261214_155230", "N": N_RUN, "P": P_RUN, "Q": Q_RUN, "R": R_RUN,
          "S": "s1_20261228_122242", "T": T_RUN, "V": V_RUN}
# the runs whose first manifest the record reads, in its order: Phase K's is in its first block's directory;
# Phases N, P, Q, R, S and V are not in PHASES (above); their runs' manifests are read all the same, both of S's
MANIFESTS = ([(ph, PHASES[ph]["run"], "sq1") for ph in PHASES if ph != "K"] + [("K", PHASES["K"]["run"], "b01")]
             + [("N", N_RUN, "sq1"), ("P", P_RUN, "sq1"), ("Q", Q_RUN, "sq1"), ("R", R_RUN, "sq1"),
                ("S", RUN_OF["S"], "sq1"), ("S", S_RUN, "sq1"), ("T", T_RUN, "sq1"), ("V", V_RUN, "sq1")])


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
    """results/<run>/env.txt for every run directory git tracks, a PENDING phase's aside, in path order."""
    out = _git("ls-files", "-z", "--", ":(glob)results/*/env.txt")
    return sorted(ROOT / p for p in out.split("\0") if p and not pending(p.split("/")[1]))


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

# upstream llama.cpp: docs/upstream_status.json, which `analysis/disclosures.py --upstream CLONE` writes from
# `gh api repos/ggml-org/llama.cpp/issues/<n>` and `.../pulls/<n>` and, for each merged pull request and each
# build here, from `git merge-base --is-ancestor` in CLONE (a llama.cpp clone holding the three builds' commits,
# read with GIT_NO_LAZY_FETCH=1) or, for a merge commit the clone lacks, from GitHub's compare API. The text
# reads only the record; AS_OF is the date it was read, in UTC+8, the README's convention for dates.
UPSTREAM_RECORD = ROOT / "docs" / "upstream_status.json"
AS_OF = "2026-12-26"
# the issues and pull requests the README names, in the table's order, each with what it reports or changes
UPSTREAM_ITEMS = (
    (25618, "greedy output with speculation differs from greedy output without it on quantised models"),
    (32081, "an opt-in batch-invariant mode"),
    (34210, "MTP's output depends on whether the server has already answered a request"),
    (34213, "resets MTP's pending hidden row for a new sequence, for #34210"),
    (33702, "MTP's input projection as one product; its description says that before the change prompt "
            "processing was 9 to 10 % slower with MTP than without, and that the change narrowed the gap"),
    (33778, "the MTP head normalises its input over the whole residual"),
    (33682, "a q8_0 K/V cache takes the sparse flash-attention decode kernel an f16 cache already took"),
    (33673, "an illegal memory access under CUDA with MTP at depth 2 or more"),
    (35474, "with MTP, the request after one that generated no or very few tokens can abort the server"),
    (33921, "checks graph leafs when the graph allocator decides to reallocate, for #35474"),
    (33695, "DFlash2 drafters for Qwen4-35B-A3B get the input they were trained on"),
    (34920, "Qwen4 collapses into a repeated character with four slots and a unified cache (`-kvu`)"),
    (34922, "one slot's decode slows while another processes a long prompt"),
    (30368, "MTP with a unified cache and more than one slot fails on Metal"),
)
# words of a pull request's own description the README quotes; the writer records each one it finds there
QUOTES = {33682: ("98% of f16 at 128k on Ada/Ampere",)}
# the builds, each read from its committed record: the registered commit, the #33778 tree (that commit with
# #33778's merge commit cherry-picked) and Phases N and P's upstream commit
BUILDS = ("a274a3948", "pr33778", "4897f0762")


def build_commits() -> dict:
    base = re.search(r"^PIN=([0-9a-f]{40})$", (ROOT / "build_llamacpp.sh").read_text(encoding="utf-8"), re.M).group(1)
    pr = (ROOT / "docs" / "builds" / "a274a3948-pr33778.PROVENANCE.txt").read_text(encoding="utf-8")
    need(re.search(r"^base commit: +([0-9a-f]{40}) ", pr, re.M).group(1) == base, "the #33778 tree's base")
    picked = re.search(r"^picked commit: +([0-9a-f]{40}) ", pr, re.M).group(1)
    up = (ROOT / "docs" / "builds" / "4897f0762-upstream.PROVENANCE.txt").read_text(encoding="utf-8")
    return {"a274a3948": base, "picked": picked, "4897f0762": re.search(r"^commit: +([0-9a-f]{40}) ", up, re.M).group(1)}


def _gh(path: str) -> dict:
    return json.loads(subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True).stdout)


def write_upstream(clone: str) -> None:
    b = build_commits()
    env = dict(__import__("os").environ, GIT_NO_LAZY_FETCH="1")
    git = lambda *a: subprocess.run(["git", "-C", clone, *a], capture_output=True, text=True, env=env)

    def contains(build: str, c: str) -> tuple[bool, str]:
        if git("cat-file", "-e", f"{c}^{{commit}}").returncode == 0:
            r = git("merge-base", "--is-ancestor", c, build)
            need(r.returncode in (0, 1), f"git merge-base failed: {r.stderr}")
            return r.returncode == 0, "git merge-base --is-ancestor"
        st = _gh(f"repos/ggml-org/llama.cpp/compare/{build}...{c}")["status"]
        return st in ("behind", "identical"), f"gh api compare: {st}"

    items = {}
    for n, _ in UPSTREAM_ITEMS:
        i = _gh(f"repos/ggml-org/llama.cpp/issues/{n}")
        d = {k: i.get(k) for k in ("state", "state_reason", "created_at", "closed_at", "title")}
        d["kind"] = "pull request" if i.get("pull_request") else "issue"
        if d["kind"] == "pull request":
            pr = _gh(f"repos/ggml-org/llama.cpp/pulls/{n}")
            if n in QUOTES:
                d["quotes"] = [q for q in QUOTES[n] if q in (pr.get("body") or "")]
                need(d["quotes"] == list(QUOTES[n]), f"#{n}'s description does not hold the words quoted")
            d.update(draft=pr.get("draft"), merged_at=pr.get("merged_at"),
                     merge_commit=pr.get("merge_commit_sha") if pr.get("merged_at") else None)
            if d["merge_commit"]:
                c = d["merge_commit"]
                in_base, how = contains(b["a274a3948"], c)
                in_up, how_up = contains(b["4897f0762"], c)
                d["in"] = {"a274a3948": in_base, "pr33778": in_base or c == b["picked"], "4897f0762": in_up}
                d["how"] = {"a274a3948": how, "4897f0762": how_up}
        items[str(n)] = d
    rec = {"read_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "builds": b, "items": items}
    UPSTREAM_RECORD.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")


def upstream() -> dict:
    """docs/upstream_status.json, checked against what the text assumes of it."""
    rec = json.loads(UPSTREAM_RECORD.read_text(encoding="utf-8"))
    need(rec["builds"] == build_commits(), "the upstream record's builds are not the build records'")
    need(_day(rec["read_at"]) == AS_OF, "the upstream record was not read on AS_OF")
    need([int(k) for k in rec["items"]] == [n for n, _ in UPSTREAM_ITEMS], "the upstream record's items")
    return rec


def _day(iso: str | None) -> str | None:
    return None if iso is None else datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(HOST_TZ).strftime("%Y-%m-%d")


def state(d: dict) -> str:
    if d.get("merged_at"):
        return f"merged {_day(d['merged_at'])}"
    if d["state"] == "closed":
        return f"closed {_day(d['closed_at'])}, " + ("not planned" if d["state_reason"] == "not_planned" else
                                                     "completed" if d["state_reason"] == "completed" else "unmerged")
    return "open, a draft" if d.get("draft") else "open"


LL = "https://github.com/ggml-org/llama.cpp"
# outside measurements, as each page read on 2026-12-15 gives them
CPUCHIP = ("https://github.com/cpuchip/qwen4-3090", ("1.30", "1.29", "1.17"), "1.0")
INSIDER = ("https://insiderllm.com/guides/qwen-4-35b-a3b-rtx-3090-3060/", "2026-12-11", ("0.98", "1.12"))
UNSLOTH = ("https://unsloth.ai/docs/models/qwen4", "2026-12-08")
HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions"
HF_OPENED = {66: "2026-12-07", 82: "2026-12-10"}


def link(n: int) -> str:
    kind = "pull" if upstream()["items"][str(n)]["kind"] == "pull request" else "issues"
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
    s_git = {run: re.search(r"^git: ([0-9a-f]{7})", (RES / run / "env.txt").read_text(encoding="utf-8"), re.M)
             for run in (RUN_OF["S"], S_RUN)}
    need(all(s_git.values()) and s_git[RUN_OF["S"]].group(1) != s_git[S_RUN].group(1)
         and "\n### Phase S's first run, and why it is run again, " in (ROOT / "PREREGISTRATION.md").read_text(
             encoding="utf-8"), "Phase S's rerun, or the note on it, is not as the text says")
    out = {}
    out["docs/findings.md, the registrations"] = para(
        "Every phase was written down and committed before it ran, in [PREREGISTRATION.md](PREREGISTRATION.md); "
        "this page summarises the results, and [what to run](docs/settings.md) gives the settings.",
        f"For Phases {late[0]} to {late[-1]} the evidence of that order is the commits' own times, set on the "
        f"author's machine, {min(gaps)} to {max(gaps)} seconds before each run: the GitHub repository was created "
        f"{mins} minutes after L1 started, and these registrations reached GitHub after their runs had begun.",
        f"From Phase {early[0]} on, each registration, with every change made to it before the run, was merged on "
        "GitHub before the run started ([the order](#the-order-of-registrations-and-runs)), with one exception:",
        "Phase S ran twice, and the note on why, added to PREREGISTRATION.md before the second run, was merged after",
        "that run, which ran on the commit that holds the note. The order gives Phase S's first run.")
    tab = ["| phase | registration first committed | last change before the run | run started | first GitHub merge "
           "holding the last change |", "|---|---|---|---|---|"]
    for r in rows_:
        f = lambda x: datetime.fromisoformat(x).astimezone(HOST_TZ).strftime("%m-%d %H:%M:%S")
        tab.append(f"| {r['phase']} | `{r['registered'][0]}` {f(r['registered'][1])} | `{r['last_change'][0]}` "
                   f"{f(r['last_change'][1])} | {f(r['start'])} | `{r['merged'][0]}` {f(r['merged'][1])} |")
    out["docs/methods.md, the order"] = "\n\n".join([
        '<a id="the-order-of-registrations-and-runs"></a>' + "\n" + para(
            "**The order of registrations and runs** (the host's local time, UTC+8; the run starts are the run "
            "directories' names, the merges GitHub's own commits, the other times the author's machine's; "
            "`analysis/disclosures.py --record` reads them from a full clone into "
            "[`docs/registration_order.json`](docs/registration_order.json)):"),
        "\n".join(tab),
        para(f"Phase S's row is its first run, which got no verdicts. The second, which the results are from, started "
             f"{_stamp(S_RUN).strftime('%m-%d %H:%M:%S')} on `{s_git[S_RUN].group(1)}`, which holds the note on why "
             "it ran again; that commit was merged after the run."),
        para("Phase A's registration was revised after its pilot and before its run, so a change made before a "
             "run can still follow what a pilot showed; each addendum, revision and erratum in PREREGISTRATION.md "
             "carries its date in its heading.")])
    man = rec["manifests"]
    need(all(m["dirty"] for m in man), "a run's manifest records a clean checkout")
    out["docs/methods.md, how: the manifests"] = para(
        f"Each of the {len(man)} llama-server runs' manifests records the harness commit it ran from and "
        "`dirty: True`. The flag only says that `git status --porcelain` printed something, which an untracked "
        "file also does. In "
        f"{sum(m['runner_matches'] for m in man)} of the {len(man)}, the runner's recorded sha256 is that of "
        "`bench/retest_runner.py` at the recorded commit (in the record above).")
    out["docs/methods.md, how: the registrations"] = para(
        "Each phase is written into [PREREGISTRATION.md](PREREGISTRATION.md) and committed before it runs: the "
        "conditions, their order, the analysis, and numeric predictions, though not for every question.",
        "The commit history shows what was fixed before each run, with the limits the table below states.",
        "A registered question is judged by its registered rule whether or not a prediction was made for it.",
        "Conditions run in rounds whose order alternates, cycles or is drawn at random, so that drift over a "
        "session (temperature, page cache, clocks) falls on every condition alike.",
        "A condition that crashes or runs out of memory is reported as that.")
    return out


UPSTREAM_ANCHOR = "#upstream-llamacpp"
P_ANCHOR = "#p-thinking-off-and-requests-in-flight-on-phase-ns-build"
D3_REPORT = ROOT / "analysis" / "d_report_d3_20261207_020901.md"
WORD = {2: "two", 4: "four", 8: "eight"}
KVU = ("-kvu", "--kv-unified", "--kv-unified-per-slot")


@functools.lru_cache(maxsize=None)
def d3_crashes() -> dict:
    """Phase D3's report: each arm whose arm-runs crashed, and whether every such crash came with an Xid 109
    against its server."""
    out = defaultdict(list)
    for arm, tail in re.findall(r"^- not counted: rep\d+ (\S+) \(\w+\): crashed at (.*)$",
                                D3_REPORT.read_text(encoding="utf-8"), re.M):
        out[arm].append(tail.endswith("[Xid 109 against its server]"))
    return dict(out)


R_REPORT = ROOT / "analysis" / f"r_report_{R_RUN}.md"
R_LINK = f"[report](analysis/r_report_{R_RUN}.md)"
R_CONDITIONS = ("Thinking off, one request in flight", "Thinking on, two requests in flight",
                "Thinking on, four requests in flight")


@functools.lru_cache(maxsize=None)
def r_settings() -> dict:
    """The setting Phase R's report decides at each of its three conditions."""
    got = dict(re.findall(r"^### (.+)\n\n- setting: (.+) \(decided\)$", R_REPORT.read_text(encoding="utf-8"), re.M))
    need(got == {c: "new file, depth 2" for c in R_CONDITIONS},
         f"Phase R's report does not decide the new file at depth 2 at its three conditions: {got}")
    return got


def r_moved() -> str:
    """The sentence on where Phase R moved thinking off and requests in flight."""
    r_settings()
    return ("Phase R later moved thinking off, and two and four requests in flight, to the new file at depth 2 "
            f"({R_LINK}).")


def later_build_sentence() -> str:
    """The sentence the later-phase settings of Phases H, M and I end with: Phases N, P, Q, R, S, T and V ran on
    4897f0762, which holds #33778 (the upstream record), and of them R alone changed a setting."""
    by = server_builds()
    need(by["N"] == by["P"] == by["R"] == by["S"] == by["V"] == {"4897f0762"}
         and upstream()["items"]["33778"]["in"]["4897f0762"],
         "Phases N, P, R, S and V are not on a build that holds #33778")
    need(all(any("/4897f076/" in a for a in r["argv"]) for _, _, r in run_records(T_RUN)),
         "Phase T's run is not on the build of 4897f0762")
    q_facts()                         # Phase Q ran on 4897f0762 too, and its report keeps the setting
    r_settings()
    s_decisions()
    v_decisions()
    return ("Phases N, P, Q, R, S, T and V ran upstream 4897f0762, which holds #33778; of these seven, only R changed "
            "a setting.")


APPENDIX_DATE = "2026-12-22"


def by_phase(until: str | None = None) -> dict:
    """Each llama-server phase in run order (Phase D's three runs as one): its builds, its model files (the
    directory under models/ its command lines name) and its clock records; with `until`, the phases whose runs
    started by that day."""
    out = {}
    def files(argvs):
        return {a[a.index("-m") + 1].split("/models/")[1].split("/")[0] for a in argvs}
    sb = server_builds()
    for ph in list(PHASES) + list(LATER):
        if not existed(PHASES[ph]["run"] if ph in PHASES else LATER[ph], until):
            continue
        argvs = ([c["res"]["argv"] for c in cells(ph).values() if c["res"].get("argv")] if ph in PHASES
                 else [r["argv"] for _, _, r in later_records(ph)])
        name = "D" if ph.startswith("D") else ph
        o = out.setdefault(name, {"builds": set(), "files": set()})
        o["builds"] |= sb[ph]
        o["files"] |= files(argvs)
    return out


def offsets_read_zeroed(until: str | None = None) -> list[str]:
    """The phases whose run reads both offsets as 0 before its arms (gpu_state_zeroed.txt) and at its end
    (gpu_state_after.txt); with `until`, among the runs started by that day."""
    zero = {"graphics_clock_offset=0", "memory_transfer_rate_offset=0"}
    out = []
    for ph in [*PHASES, *LATER]:
        run = RES / (PHASES[ph]["run"] if ph in PHASES else LATER[ph])
        if not existed(run.name, until):
            continue
        files = [run / "gpu_state_zeroed.txt", run / "gpu_state_after.txt"]
        if all(f.is_file() and zero <= set(f.read_text(encoding="utf-8").split()) for f in files):
            out.append(ph)
    return out


def offsets_recorded() -> list[str]:
    """The phases up to F every one of whose runs' gpu_state.txt records both offsets as the boot applies them,
    +100 and +800 (Phase D's three runs as one)."""
    seen: dict[str, list[bool]] = {}
    for ph in OFFSETS:
        f = RES / PHASES[ph]["run"] / "gpu_state.txt"
        got = f.read_text(encoding="utf-8").split() if f.exists() else []
        seen.setdefault("D" if ph.startswith("D") else ph, []).append(
            "graphics_clock_offset=100" in got and "memory_transfer_rate_offset=800" in got)
    return [ph for ph, v in seen.items() if all(v)]


def appendix_texts() -> dict[str, str]:
    bp = by_phase(APPENDIX_DATE)      # a dated part of PREREGISTRATION.md, over the runs that existed then
    pick = lambda pred: listed([ph for ph, v in bp.items() if pred(v)])
    need(offsets_read_zeroed(APPENDIX_DATE) == ["G", "H", "M", "I", "J", "K", "N", "P"],
         "the offsets read back at zero")
    need(pick(lambda v: "4897f0762" in v["builds"]) == "N and P" and "UD-IQ4_XS" not in bp["P"]["files"],
         "Phases N and P's build or file")
    gs = offsets_recorded()
    need(gs == ["A2", "D", "E", "F"] and not (RES / PHASES["A"]["run"] / "gpu_state.txt").exists(),
         f"the gpu_state.txt files that record the offsets: {gs}")
    prereg = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    for quoted in ("### Erratum: the card ran with clock offsets in every phase, 2026-12-05",
                   "refuses to run in any other state", "**The Xid 109 hang, and stock clocks for the whole phase.**",
                   "## Host and build (host A)", "Phases A and D to\nF ran with the clock offsets"):
        need(quoted in prereg, f"PREREGISTRATION.md no longer holds {quoted!r}")
    out = {}
    out["PREREGISTRATION.md, the cross-phase appendix"] = "\n\n".join([
        f"## Appendix, {APPENDIX_DATE}: builds, files and clock states across phases",
        para("Written after Phase P's results; it changes nothing above it. \"Host and build (host A)\" names the "
             "build and files of the first phases, and later phases ran others, which their own sections name. "
             "From the arm-runs' command lines and records, as `analysis/disclosures.py` reads them:"),
        "\n".join([
            para(f"llama-server builds: a274a3948 in Phases {pick(lambda v: 'base' in v['builds'])}; that commit "
                 "with #33778 cherry-picked (`docs/builds/a274a3948-pr33778.PROVENANCE.txt`) in Phases "
                 f"{pick(lambda v: 'pr33778' in v['builds'])}; upstream 4897f0762 "
                 f"(`docs/builds/4897f0762-upstream.PROVENANCE.txt`) in Phases "
                 f"{pick(lambda v: '4897f0762' in v['builds'])}. Phases L1 to L3 and B ran llama-bench from "
                 "a274a3948.", initial="- ", indent="  "),
            para(f"Model files: Qwen4's UD-IQ4_XS file of revision 85a51187 in Phases "
                 f"{pick(lambda v: 'UD-IQ4_XS' in v['files'])}; the file with the MTP layer of 2026-12-07 in Phases "
                 f"{pick(lambda v: 'UD-IQ4_XS-mtp1207' in v['files'])}; Qwen3.6's in Phase "
                 f"{pick(lambda v: 'qwen36-mtp' in v['files'])}.", initial="- ", indent="  "),
            para(f"Clock offsets: {listed([ph + chr(39) + 's' for ph in gs])} `gpu_state.txt` record offsets of +100 "
                 "and +800 (Phase A kept none), and Phase G's section records that Phases A and D to F ran with them; "
                 "each run of Phases G, H, M, I, J, K, N and P read both back as zero before its arms "
                 "(`gpu_state_zeroed.txt`) and again at its end (`gpu_state_after.txt`). The erratum of 2026-12-05 says every later phase \"refuses to run in any other "
                 "state\" than the offsets'; from Phase G on, the owner's decision Phase G's section records (\"The "
                 "Xid 109 hang, and stock clocks for the whole phase\") replaced that.", initial="- ", indent="  "),
            para(f"Upstream llama.cpp: the state on {APPENDIX_DATE} of each issue and pull request the README cites, and "
                 "which build holds each merged one, is in the README's table \"Upstream llama.cpp\" and in "
                 "`docs/upstream_status.json`; a state a section above gives is as of the day that section "
                 "names.", initial="- ", indent="  ")]),
        para("Host activity the sections above leave out or misstate, found on 2026-12-23 by an audit of every "
             "earlier phase and a review of it. Each fact names its source. The operator's session logs are the Claude "
             "Code transcripts of the host's sessions, kept on the host and not in this repository; what they say "
             "cannot be checked from the repository. Their counts and times are `docs/session_activity.json`, which "
             "`analysis/session_activity.py` makes from them; SSH logins, system jobs, VS Code Server's version "
             "checks, downloads, extension hosts and agent-host lines, and apt's transactions are `docs/host_journal.json`, which `analysis/host_journal.py` makes from the host's "
             "journal, VS Code Server's logs and apt's history."),
        "\n".join(para(x, initial="- ", indent="  ") for x in host_activity())])
    return out


# commits git records, with their committer dates (`git show -s --format=%cI`); a test checks them in a full clone: during
# L1's runs, during K1's and N1's preflights (J1's holds none), and on K's report after its run, merged by 240baed
L1_COMMITS = (("1bdd125", "2026-12-05T00:52:11+08:00"), ("84a4f05", "2026-12-05T00:54:47+08:00"),
              ("1ea23a1", "2026-12-05T01:01:43+08:00"))
K1_COMMITS = (("c35d9d6", "2026-12-14T16:01:30+08:00"), ("7873e53", "2026-12-14T16:07:22+08:00"),
              ("46063b0", "2026-12-14T16:09:33+08:00"))
N1_COMMITS = (("5366531", "2026-12-16T10:37:58+08:00"), ("227165e", "2026-12-16T10:47:47+08:00"),
              ("73d3d3f", "2026-12-16T10:48:22+08:00"), ("fa5ef32", "2026-12-16T10:57:36+08:00"),
              ("bcce998", "2026-12-16T10:57:45+08:00"), ("1a7c462", "2026-12-16T11:00:28+08:00"))
K_REPORT_COMMITS = (("e597d2c", "2026-12-15T01:04:06+08:00"), ("f534865", "2026-12-15T02:44:40+08:00"),
                    ("d11ceeb", "2026-12-15T03:42:05+08:00"))
K_REPORT_MERGE = ("240baed", "2026-12-15T08:19:42+08:00")
# what the operator's session logs show and analysis/session_activity.py does not count: the command of L1's first
# override, and M's tool call
SESSION = {"L1": "a call to GitHub's API", "M": "read the last lines of the chain's log with `tail`",
           "idle session": ("that session's transcript has no timestamped record after 01:10 on 12-03, though "
                            "metadata was written to it later, as L3's and A's sections say"),
           "claude update": "a version of 313 MB was written at 04:53 on 12-15, between Phase K's run and Phase N's",
           "L1 shells": ("a loop that tried an SSH connection to another machine between sleeps of 5 to 30 s",
                         "a command that ran this repository's unit tests `tests.test_harness_invariants`, started in "
                         "the foreground and then moved to the background by the operator",
                         "a 300 s sleep and then pings")}
# the runs whose tool calls are in their own sections or errata
OWN_SECTIONS = ("l2_20261205_012903", "f1_20261207_163236", "g1_20261208_110258")


def sessions() -> dict:
    """docs/session_activity.json's runs (analysis/session_activity.py), their windows held to the runs' files."""
    got = json.loads((ROOT / "docs" / "session_activity.json").read_text(encoding="utf-8"))["runs"]
    need(set(got) == set(SA.RUNS), "the session record's runs")
    for run, v in got.items():
        _, env, end = SA.window(run)
        need((v["env"], v["end"]) == (SA.clock(env) if env else None, SA.clock(end)), f"{run}: the session record")
    return got


def calls(v: dict, source: str) -> int:
    return sum(x["n"] for x in v.get(f"{source}_calls", {}).values())


def journal() -> dict:
    """docs/host_journal.json's runs (analysis/host_journal.py), each login and job held to its run's measured part."""
    got = json.loads((ROOT / "docs" / "host_journal.json").read_text(encoding="utf-8"))
    need(got["login_methods"] == ["publickey"] and got["login_accounts"] == 1, "the logins are not one account's by key")
    runs = got["runs"]
    need(set(runs) == set(SA.RUNS), "the journal record's runs")
    for run, v in runs.items():
        begun, env, end = SA.window(run)
        lo, hi = SA.clock(env or begun), SA.clock(end)
        need(all(a <= hi and (b is None or b >= lo) for a, b in v["logins"])
             and all(lo <= t <= hi for _, t in v["system"]) and all(lo <= x[0] <= hi for x in v["agent_host"]),
             f"{run}: the journal record")
        need(v["cron"] == 0 and v["user_services"] == 0, f"{run}: cron or a user service ran")
    return runs


def engram_pp512() -> list[tuple[str, str, float, bool]]:
    """L1's engram block: each llama-bench run's start and end (index.tsv), its pp512 mean, tok/s, and whether it
    ran with `-lzm off` (the table mapped and prefetched at load; the L1 addendum: not copied into memory)."""
    out = []
    run = RES / "l1_20261205_004021"
    for x in (y.split("\t") for y in (run / "index.tsv").read_text(encoding="utf-8").splitlines()[1:]):
        if x[0].isdigit() and x[1] == "engram":
            got = [json.loads(y) for y in (run / f"{int(x[0]):03d}_engram_r{x[2]}_{x[3]}.jsonl").read_text(
                encoding="utf-8").splitlines()]
            (pp,) = [r["avg_ts"] for r in got if r["n_prompt"] == 512 and r["n_gen"] == 0]
            out.append((x[5][5:19].replace("T", " "), x[6][5:19].replace("T", " "), pp, " -lzm off " in x[7]))
    return out


def h_download() -> dict:
    """Phase H's requests running while its run's VS Code Server download was (docs/host_journal.json), each against
    the same arm's requests of the same prompt in its other repeats."""
    got = journal()["h1_20261209_021336"]["vscode_downloads"]
    need(len(got) == 1, "H's measured part has not one VS Code Server download")
    (a, b, size), = got
    wall = lambda c: datetime.strptime(f"2026-{c}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=SA.TZ).timestamp()
    lo, hi = wall(a), wall(b) + 1  # the log's stamps are to the second
    res = {k: c["res"] for k, c in cells("H").items() if c["ok"]}
    hit = sorted(((r["t_start"] + d["servers"][0]["wall_offset"], r["t_end"] + d["servers"][0]["wall_offset"], k, r)
                  for k, d in res.items() for r in d["rows"]
                  if r["t_start"] + d["servers"][0]["wall_offset"] < hi
                  and r["t_end"] + d["servers"][0]["wall_offset"] > lo), key=lambda x: x[0])
    need(len(hit) == 3 and len({k for _, _, k, _ in hit}) == 1 and hit[0][0] < lo <= hit[1][0]
         and hit[1][1] <= hi < hit[2][1], "the download's requests are not one's end, one whole and one's start")
    arm, blk = hit[0][2]
    others = [d for (a2, b2), d in res.items() if a2 == arm and b2 != blk]
    need(len(others) == 5, "the arm's other repeats")
    rate = lambda r: r["predicted_n"] / r["predicted_ms"]
    out = []
    for _, _, _, r in hit:
        same = [next(x for x in d["rows"] if x["tag"] == r["tag"]) for d in others]
        out.append((100 * (1 - rate(r) / statistics.median(map(rate, same))), r["prompt_ms"],
                    min(x["prompt_ms"] for x in same), max(x["prompt_ms"] for x in same)))
    need(all(x[0] > 0 for x in out), "a request running during H's download was not below its prompt's median")
    return {"arm": arm, "block": blk, "from": a, "to": b, "bytes": size, "requests": out}


def second_claude(env: dict) -> list[str]:
    """The runs whose two process snapshots each record two `claude` processes, one of them the same one, started on
    11-26 by its age at the first snapshot (`env`: each run's env.txt time)."""
    pids = {}
    for run in SA.RUNS:
        if (RES / run / "ps_start.txt").exists():
            got = [dict((int(p), int(t)) for p, t in re.findall(
                r"^ *(\d+) +\d+ +(\d+) +[0-9.]+ claude$", (RES / run / f).read_text(encoding="utf-8"), re.M))
                   for f in ("ps_start.txt", "ps_end.txt")]
            old = [p for p in got[0] if len(got[0]) == 2 and f"{env[run] - timedelta(seconds=got[0][p]):%m-%d}" == "11-26"
                   and p in got[1] and len(got[1]) == 2]
            pids[run] = old
    return sorted((r for r, v in pids.items() if v), key=lambda r: env[r])


def under_logins(text: str) -> list[str]:
    """The commands a process snapshot shows under a login, an `sshd-session` among their ancestors, the
    `sshd-session`s themselves aside."""
    rows = {int(p): (int(pp), c) for p, pp, c in re.findall(r"^ *(\d+) +(\d+) +\d+ +[0-9.]+ (.*)$", text, re.M)}
    out = []
    for up, comm in rows.values():
        seen = set()
        while up in rows and up not in seen and rows[up][1] != "sshd-session":
            seen.add(up)
            up = rows[up][0]
        if comm != "sshd-session" and up in rows and rows[up][1] == "sshd-session":
            out.append(comm)
    return sorted(out)


def label(run: str) -> str:
    """The phase a run directory's name belongs to, as the text names it."""
    p = run.split("_")[0]
    return p.upper() if p in ("l1", "l2", "l3", "a2", "d1", "d2", "d3") else p.upper().rstrip("1")


def host_activity() -> list[str]:
    """The appendix's host-activity items: what the runs' own files give is read and checked here; the sessions'
    counts and times are docs/session_activity.json's; what only their logs show is SESSION, named as such."""
    l1 = [x.split("\t") for x in (RES / "l1_20261205_004021" / "index.tsv").read_text(encoding="utf-8").splitlines()[1:]
          if x.split("\t")[0].isdigit()]
    span = (l1[0][5][11:19], l1[-1][6][11:19])
    t12 = sum(x[7].endswith("-t 12") for x in l1)
    others = sorted({int(x[7].rsplit("-t ", 1)[1]) for x in l1 if not x[7].endswith("-t 12")})
    need(span == ("00:40:28", "01:17:27") and (len(l1), t12) == (46, 38) and others == [1, 2, 4, 8]
         and all(x[1] == "threads" for x in l1 if not x[7].endswith("-t 12")), "L1's runs, span or threads")
    need(all(span[0] < t[11:19] < span[1] for _, t in L1_COMMITS), "an L1 commit outside L1's runs")
    f_start = (RES / "f1_20261207_163236" / "ps_start.txt").read_text(encoding="utf-8")
    f_end = (RES / "f1_20261207_163236" / "ps_end.txt").read_text(encoding="utf-8")
    btop = re.findall(r"^ *(\d+) +(\d+) +(\d+) +[0-9.]+ btop$", f_start, re.M)
    need(btop == [("3994131", "3993750", "2")] and re.search(r"^ *3993750 +3993747 .* bash$", f_start, re.M)
         and re.search(r"^ *3993747 +3993675 .* sshd-session$", f_start, re.M) and "btop" not in f_end,
         "F's process snapshots of btop")
    s, jn = sessions(), journal()
    by = {run.split("_")[0]: v for run, v in s.items()}
    hm = lambda t: t[6:]
    m_end = (RES / "m1_20261210_164550" / "RUN_COMPLETE").read_text(encoding="utf-8").strip()
    k_end = (RES / "k1_20261214_155230" / "RUN_COMPLETE").read_text(encoding="utf-8").strip()
    need(m_end[11:19] == "01:13:24" and calls(by["m1"], "session") == 1 and calls(by["m1"], "agent") == 0, "M's call")
    need(k_end[:10] == "2026-12-15" and all(k_end < t for _, t in K_REPORT_COMMITS)
         and K_REPORT_COMMITS[-1][1] < K_REPORT_MERGE[1], "K's end, its commits and their merge")
    a1 = by["l1"]["session_calls"]["measurement"]
    g1 = by["l1"]["agent_calls"]["measurement"]
    need(set(by["l1"]["session_calls"]) == set(by["l1"]["agent_calls"]) == {"measurement"}
         and a1["override"] > 0 and g1["override"] == 0, "L1's calls")
    pre = {}
    for ph in ("j1", "k1", "n1"):
        v = by[ph]
        need(set(v.get("session_calls", {})) == {"preflight"} and set(v.get("agent_calls", {})) <= {"preflight"},
             f"{ph}'s calls are not all before its measurement")
        first = (RES / next(r for r in SA.RUNS if r.startswith(ph)) / "telemetry.csv").read_text(
            encoding="utf-8").splitlines()[1]
        last = max(v[f"{src}_calls"]["preflight"]["last"] for src in ("session", "agent") if f"{src}_calls" in v)
        need(last < first[5:19].replace("/", "-"), f"a call of {ph} after its samplers started")
        pre[ph] = v
    called = sorted(run for run, v in s.items() if calls(v, "session") + calls(v, "agent"))
    want = sorted([*OWN_SECTIONS, "l1_20261205_004021", "j1_20261213_055404", "k1_20261214_155230",
                   "m1_20261210_164550", "n1_20261216_103002"])
    need(called == want, "the runs with tool calls are not the ones this appendix and the sections name")
    names = {"b_20261205_191636", "d1_20261206_191559", "d2_20261206_230950", "p1_20261218_092059"}
    posters = [run for run, v in s.items() if v.get("session_texts") and not calls(v, "session") + calls(v, "agent")]
    need(sorted(posters) == sorted(names), "the runs with messages alone")
    need(all(not s[run]["unprompted_texts"] for run in names), "a message with no prompt before it")
    order = sorted(SA.RUNS, key=lambda r: s[r]["start"])
    said = [f"{label(run)} ({listed(hm(t) for t in s[run]['session_texts'])} on {s[run]['session_texts'][0][:5]})"
            for run in order if run in names]
    need(all(len({t[:5] for t in s[run]["session_texts"]}) == 1 for run in names), "a run's messages on two days")
    shells = by["l1"].get("background", [])
    need([x["kind"] for x in shells] == ["shell", "shell", "shell"]
         and all(x["started"] < by["l1"]["start"] < x["ended"] for x in shells)
         and [run for run, v in s.items() if v.get("background")] == ["l1_20261205_004021"], "the background tasks")
    own = {label(run): [(x["what"], x["part"]) for x in v["own_requests"]] for run, v in s.items()
           if v.get("own_requests")}
    need(own == {"L3": [("summary", "measurement"), ("compaction", "measurement")],
                 "N": [("compaction", "preflight")], "P": [("summary", "preflight")]}, "the summaries and compactions")
    logged = [run for run in order if jn[run]["logins"]]
    pair = ["l1_20261205_004021", "l2_20261205_012903"]
    need(logged[:2] == pair and jn[pair[0]]["logins"] == jn[pair[1]]["logins"] and len(jn[pair[0]]["logins"]) == 1,
         "L1 and L2's one login")
    (one_a, one_b), = jn[pair[0]]["logins"]
    need(one_b is not None, "L1 and L2's login did not close")
    need(jn[pair[0]]["remote_logins"] == [one_a] and jn[pair[1]]["remote_logins"] == [one_a]
         and all(not jn[run]["remote_logins"] for run in logged[2:]), "the VS Code Remote logins")
    hosts = {run: jn[run]["extension_hosts"] for run in order if jn[run]["extension_hosts"]}
    need(list(hosts) == pair and hosts[pair[0]] == hosts[pair[1]] and len(hosts[pair[0]]) == 1,
         "a VS Code extension host in another run")
    (ext_a, ext_b, exts, inside), = hosts[pair[0]]
    need(ext_b is not None and not inside and {"GitHub.copilot-chat", "vscode.git", "GitHub.vscode-pull-request-github",
                                               "Anthropic.claude-code"} <= set(exts),
         "L1 and L2's extension host activated an extension while measured, or not these")
    agent = {run: jn[run]["agent_host"] for run in order if jn[run]["agent_host"]}
    need(list(agent) == [pair[0]] and len(agent[pair[0]]) == 1 and agent[pair[0]][0][1] == agent[pair[0]][0][2],
         "VS Code's agent host wrote in another run, or another line")
    ((said_at, said_lines, _, said_dir),) = agent[pair[0]]
    stamp = lambda c: datetime.strptime(f"2026-{c}", "%Y-%m-%d %H:%M:%S")
    need(any(0 <= (stamp(said_dir) - stamp(a)).total_seconds() <= 60 for a in jn[pair[0]]["remote_logins"]),
         "the agent-host lines are not the VS Code connection's")
    under = {}
    for run in SA.RUNS:
        for f in ("ps_start.txt", "ps_end.txt"):
            if (RES / run / f).exists():
                got = under_logins((RES / run / f).read_text(encoding="utf-8"))
                if got:
                    under[run, f] = got
    need({(label(run), f): got for (run, f), got in under.items()}
         == {("F", "ps_start.txt"): ["bash", "btop"], ("I", "ps_start.txt"): ["bash", "tmux: client"]},
         "what ran under a login at the process snapshots")
    for run, _ in under:
        t = SA.clock(SA.window(run)[1])
        need(any(a <= t and (b is None or b >= t) for a, b in jn[run]["logins"]),
             f"{run}: its snapshot's login was not open when the measured part began")
    eng = engram_pp512()
    first = eng[0]
    need(len(eng) == 8 and first[2] == min(x[2] for x in eng) and shells[1]["started"] < first[0]
         and first[1] < shells[1]["ended"], "L1's first run and the shell that ran the tests")
    off = [x for x in eng if x[3]]
    need(len(off) == 4 and off[0] == first and [x[2] for x in off] == sorted(x[2] for x in off)
         and shells[1]["ended"] < off[1][0], "L1's `-lzm off` runs")
    checked = [label(run) for run in order if jn[run]["vscode_checks"]]
    need("A" in checked and "L3" in checked, "the VS Code server's checks")
    down = [run for run in order if jn[run]["vscode_downloads"]]
    need(down == ["h1_20261209_021336"], "a VS Code Server download in another run")
    h = h_download()
    got = [(run, p) for run in order for p in jn[run]["packages"]]
    need([(run, p[2]) for run, p in got] == [("j1_20261213_055404", ["upgrade libunbound8"])], "apt's transactions")
    (up_a, up_b, _), = [p for _, p in got]
    idle = second_claude({run: SA.window(run)[1] for run in SA.RUNS if (RES / run / "ps_start.txt").exists()})
    need([label(r) for r in idle] == ["D1", "D2", "D3", "E", "F", "G", "H", "M", "I", "J", "K", "N"],
         "the runs whose snapshots record the idle session")
    logins = [f"L1 and L2 (one login, open from {hm(one_a)} to {hm(one_b)} on {one_a[:5]})"]
    logins += [f"{label(run)} ({len(jn[run]['logins'])})" for run in logged[2:]]
    early = [label(run) if label(run) not in ("J", "K", "N") else label(run) + "1"
             for run in order if jn[run]["preflight_logins"]]
    f1 = jn["f1_20261207_163236"]
    need((len(f1["logins"]), len(f1["preflight_logins"])) == (9, 1), "F's section's ten logins")
    jobs = [f"{label(run)} ({', '.join(f'{u} {hm(t)}' for u, t in jn[run]['system'])})"
            for run in order if jn[run]["system"]]
    j, k, n = pre["j1"], pre["k1"], pre["n1"]
    part = lambda v, src: v[f"{src}_calls"]["preflight"]
    need(len(N1_COMMITS) == 6, "N1's commits")
    out = [
        f"L1, 12-05, its runs from {span[0]} to {span[1]} (`results/l1_20261205_004021/index.tsv`): the erratum to "
        "the L1 and L2 results says only that whether the sessions did other work during L1 was not checked. "
        f"{listed(f'{c} at {t[11:19]}' for c, t in L1_COMMITS)} are the commits of that time the history still holds "
        "(git's committer dates); the host's reflog records others of that time that no branch holds now. By the "
        f"operator's session logs, the session that started the runs made {a1['n']} tool calls during them, "
        f"{a1['override']} of them with `MEASUREMENT_OVERRIDE=1`, which passes the host's guard against CPU-heavy commands "
        f"during a measurement (the first, at {hm(a1['override_first'])}, {SESSION['L1']}), and "
        f"ran {by['l1']['agents']} subagents, which made {g1['n']} tool calls from {hm(g1['first'])} to "
        f"{hm(g1['last'])}. llama-bench ran with `-t 12`, every vCPU, in {t12} of its {len(l1)} runs, and the threads "
        f"block's other {len(l1) - t12} with {listed(str(x) for x in others[::-1])} threads (`index.tsv`). Three "
        "background shells the session had started before the run were still running in it: one from "
        f"{hm(shells[0]['started'])} to {hm(shells[0]['ended'])}, {SESSION['L1 shells'][0]}; one from "
        f"{hm(shells[1]['started'])} to {hm(shells[1]['ended'])}, {SESSION['L1 shells'][1]}; and one from "
        f"{hm(shells[2]['started'])} to {hm(shells[2]['ended'])}, {SESSION['L1 shells'][2]}. L1's first llama-bench "
        f"run, from {hm(first[0])} to {hm(first[1])}, fell inside the second of these; its pp512, "
        f"{first[2]:,.0f} tok/s, was the lowest of the engram block's eight. The block's other three runs with the "
        "same arguments (`-lzm off`, the table mapped and prefetched at load, not copied into memory) gave "
        f"{listed(f'{x[2]:,.0f}' for x in off[1:])} tok/s, rising in order, "
        "the first of them after that shell had ended, so how much of the first's shortfall the shell caused is not "
        "identified. L1's figures were measured with this activity on the host.",
        "F: its section says what the owner's SSH sessions ran is not recorded. Its `ps_start.txt` records `btop` "
        f"(pid {btop[0][0]}) under one session's shell, {btop[0][2]} s old at that snapshot, and `ps_end.txt` records "
        "none; how long btop ran, and whether it queried the card through NVML, is not recorded.",
        "J1, K1 and N1: by the operator's session logs, the session that started each made tool calls after the "
        "command that started it and while the driver's preflight ran, the last of them before the run's samplers "
        f"started (`telemetry.csv`'s first row), so before any server or request of the run: J1 "
        f"{part(j, 'session')['n']} calls, from "
        f"{hm(part(j, 'session')['first'])} to {hm(part(j, 'session')['last'])} on {part(j, 'session')['first'][:5]}; "
        f"K1 {part(k, 'session')['n']}, from {hm(part(k, 'session')['first'])} to {hm(part(k, 'session')['last'])} "
        f"on {part(k, 'session')['first'][:5]}, and its subagents {part(k, 'agent')['n']}; N1 "
        f"{part(n, 'session')['n']}, from {hm(part(n, 'session')['first'])} to {hm(part(n, 'session')['last'])} on "
        f"{part(n, 'session')['first'][:5]}, and its subagents {part(n, 'agent')['n']}. Commits were made then, by "
        f"git's committer dates: {listed(c for c, _ in K1_COMMITS)} in K1's, the first two changing "
        f"`analysis/k_report.py`, and six in N1's, from {N1_COMMITS[0][0]} at {N1_COMMITS[0][1][11:19]} to "
        f"{N1_COMMITS[-1][0]} at {N1_COMMITS[-1][1][11:19]}, `analysis/n_report.py` among what they change. Phases "
        "A and D registered that the session that starts a run makes no tool call until it ends; the sections of J, K "
        "and N do not restate that, and do not mention these calls.",
        f"M, its run from 16:45:50 on 12-10 to {m_end[11:19]} on 12-11 (the run directory's stamp and "
        f"`RUN_COMPLETE`): by the operator's session logs, the session {SESSION['M']} at "
        f"{hm(by['m1']['session_calls']['measurement']['first'])}, a tool call during the run, which M's section "
        "does not mention (Phases A and D registered that the starting session makes none; M's section does not "
        "restate that).",
        "Summaries and compactions, which L3's section counts as activity on the host: besides L3's two, the logs "
        "show N1's session compacting its conversation at "
        f"{hm(by['n1']['own_requests'][0]['at'])} and P's writing a summary at {hm(by['p1']['own_requests'][0]['at'])}, "
        "both during the preflight.",
        "Messages: each session's reply to the command that started its run aside (within 60 s of it), by the "
        "operator's session logs the session posted messages, and made no tool call, during "
        f"{listed(said)}, each within a minute of a prompt the operator entered.",
        "SSH logins (`docs/host_journal.json`): the owner's account, by public key, had logins open during the "
        f"measured parts of {listed(logins)}; the one of L1 and L2 was a VS Code Remote connection (a log directory "
        "of the VS Code server on the host is stamped within 60 s of its start), whose extension host, with Copilot "
        f"Chat, Git, GitHub Pull Requests and Claude Code among its extensions, was up from {hm(ext_a)} to "
        f"{hm(ext_b)} and activated no extension while either was measured (the server's logs on the host); the "
        f"server's agent-host log of that connection holds {said_lines} lines at {hm(said_at)}, inside L1, each saying "
        "it deferred passive chat metadata; what ran in any of these logins, the VS Code connection's terminals and "
        "already-active extensions included, is not recorded, apart from what the process snapshots show under two of "
        "them: a shell and `btop` under one of F's, a shell and a `tmux` client under one of I's. B's "
        "and F's sections mention "
        f"theirs; F's ten are the {len(jn['f1_20261207_163236']['logins'])} here and one of its preflight. Logins "
        f"were also open during the preflights of {listed(early)} and closed before the measured part.",
        "System jobs (the same record): the system manager started these services in measured parts: "
        f"{'; '.join(jobs)}. E's and F's sections mention theirs. In no measured part did cron run a command or the "
        f"user's manager start a service, and apt, by its history, upgraded `libunbound8` in J's, from {hm(up_a)} to {hm(up_b)}.",
        "VS Code: the host runs the VS Code server's agent host, whose update check Phase A's section records inside "
        "that run. By its log (in the same record), a check fell in the measured parts of "
        f"{listed(checked)}; L3's section, which names two processes as working unasked, does not name it. H's check "
        f"found a new server: {h['bytes']:,} bytes were downloaded and installed from {hm(h['from'])} to "
        f"{hm(h['to'])} on {h['from'][:5]}, while `{h['arm']}__rep{h['block']}.json`'s requests ran, across the end of "
        "one request, the whole of the next and the start of a third. Their decode rates were "
        f"{listed(f'{x[0]:.2f}' for x in h['requests'])} % below the medians of the same prompts' in the arm's other "
        f"five repeats, and the second's prompt took {h['requests'][1][1]:.0f} ms against {h['requests'][1][2]:.0f} "
        f"to {h['requests'][1][3]:.0f} ms in those.",
        "Claude Code: D1 to N1's process snapshots (`ps_start.txt`, `ps_end.txt`) each record two `claude` "
        "processes, one of them open since 11-26, the start L3's section gives for the idle session in another "
        f"directory, so it ran through every earlier run as well; {SESSION['idle session']}. Claude Code also updates "
        f"itself on this host ({SESSION['claude update']}) and keeps only its newest versions, so whether it fetched "
        "one inside a measured part cannot be told.",
        f"K: `analysis/k_report.py` changed after the run ended at {k_end[11:19]} on {k_end[5:10]} (`RUN_COMPLETE`), "
        f"in {listed(f'{c} at {t[11:19]}' for c, t in K_REPORT_COMMITS)} (git's committer dates); by the operator's "
        "session logs, no session or subagent output showed k1's data between the run's end and the report's merge "
        f"at {K_REPORT_MERGE[1][11:19]} on {K_REPORT_MERGE[1][5:10]}; what was read outside those sessions is not "
        "recorded.",
        "The pilots, Phase M's smoke test among them (`results/pilot`), the diagnostic replays under `results/diag` and "
        "the runs under `results/set_aside` are not among these runs, and this appendix does not list what ran during "
        "them.",
        "The tool calls during L2, F and G are in their own sections or errata, those during L1, J1, K1, M and N1 are "
        f"above, and the session logs show no tool call during any other of the {len(s)} runs "
        "`docs/session_activity.json` lists; of the background tasks "
        "whose end they record, none ran in the measured part of any run but L1's; the two shell loops of Phase D's "
        "erratum, which ran during phases up to D3, are not among them.",
    ]
    return out


def upstream_texts() -> dict[str, str]:
    rec = upstream()
    it = rec["items"]
    lv = later()
    by = server_builds()
    order = list(PHASES)
    need([ph for ph in order if "base" in by[ph]] == order[:order.index("H") + 1]
         and [ph for ph in order if "pr33778" in by[ph]] == order[order.index("H"):]
         and all(by[ph] <= {"base", "pr33778"} for ph in order)
         and all(by[ph] == {"4897f0762"} for ph in LATER), "the builds by phase are not as the table says")
    out = {}
    d3 = d3_crashes()
    need(all(all(v) for v in d3.values()), "a crash of Phase D3 without an Xid 109 against its server")
    need({"baseline-c4", "spec-mtpe-n1-c8", "spec-mtpe-n2-c8"} <= set(d3)
         and any(not re.search(r"-c\d+$", a) for a in d3), "Phase D3's crashed arms")
    need(all(not c["tried"] or not any(cr for _, _, cr in c["tried"]) for ph in PHASES if ph not in OFFSETS
             for c in cells(ph).values()), "a crash at stock clocks")
    need(lv["P"]["crashed"] == 0 and lv["N"]["crashed"] == 0, "a crash in Phase N or P")
    slots = sorted(int(x[-1]) for x in lv["P"]["servers"]["qwen4"] if x[-1] != "1")
    need(slots == [2, 4] and lv["P"]["flight_mtp"] == 1600, "Phase P's slots or its MTP requests in flight")
    need(lv["R"]["crashed"] == 0 and sorted(int(x[-1]) for x in lv["R"]["servers"]["qwen4"] if x[-1] != "1") == slots
         and lv["P"]["flight_depths"] == {"2": 1600} and lv["R"]["flight_depths"]["2"] == 1600,
         "Phase R's MTP requests at depth 2 in flight are not Phase P's, or a request of it crashed")
    first = s_first()
    need(lv["S"]["crashed"] == first["crashed"] == 0
         and lv["S"]["flight_depths"] == first["flight_depths"] == {"1": 1600, "2": 1600, "3": 1600}
         and sorted(int(x[-1]) for x in lv["S"]["servers"]["qwen4"] if x[-1] != "1") == slots,
         "Phase S's MTP requests in flight, or a crash in one of its runs")
    need(lv["V"]["crashed"] == 0 and sorted(int(x[-1]) for x in lv["V"]["servers"]["qwen4"]) == slots,
         "Phase V's requests in flight, or a crash in its run")
    q_facts()                         # the probe's readings and Phase Q's setting, as the two parts below state them
    i702, i778, i682, i695 = (it[str(n)] for n in (33702, 33778, 33682, 33695))
    need(i702["in"] == {"a274a3948": False, "pr33778": False, "4897f0762": True}, "#33702's builds")
    need(i695["in"] == {"a274a3948": False, "pr33778": False, "4897f0762": False} and i695["merged_at"],
         "#33695 is not merged after every build here")
    need(it["33673"]["state"] == "open" and it["34210"]["state"] == "open", "#33673 or #34210 is not open")
    need(it["35474"]["state"] == "open" and not it["33921"]["merged_at"],
         "#35474 is not open or #33921 is merged")
    out["docs/limitations.md, not covered: upstream"] = para(
        "What llama.cpp has found or changed since the builds here; the state of each issue and pull request on "
        f"{AS_OF} is in [the table]({UPSTREAM_ANCHOR}).",
        f"Issue {link(25618)} reports that greedy output with speculation differs from greedy output without it "
        "on quantised models; a comment of 2026-10-27, from a GB10 with Qwen3-8B, traces it on CUDA to the "
        "matrix-vector kernel summing in another order for one token than for a verification batch, and to flash attention running another "
        f"kernel. Pull request {link(32081)} is an opt-in batch-invariant mode.",
        f"Issue {link(34210)} reports that MTP's output depends on whether the server has already answered a "
        "request; every measured request here came after the server's warm-up. A diagnostic probe run before Phase "
        "Q's registration tested whether output depends on what the server had answered before; its readings were "
        "uninformative by the rule written before it ran, so whether another order of prompts would change Phase "
        f"Q's MTP figures is not known: they are for the file's order ([Phase Q]({Q_ANCHOR})).",
        f"Pull request {link(33702)} is not in a274a3948 or the #33778 build, so Phase G's and Phase J's "
        "end-to-end results were reached without it. Its description says that before the change prompt "
        "processing was 9 to 10 % slower with MTP than without, and that the change narrowed the gap. It is in "
        "4897f0762, the build of Phases N, P, Q, R, S, T and V, which do not compare prompt processing across builds.",
        f"Issue {link(33673)} reports an illegal memory access under CUDA with MTP at depth 2 or more, first with "
        "two slots active and, in later comments, with one. The llama-server crashes here had another signature, "
        "an Xid 109 "
        "while a prompt was processed, all with the clock offsets: with one slot, with and without speculation, "
        "and in Phase D3 also with eight slots with MTP at depths 1 and 2 and with four without speculation.",
        f"Phases P and R, at stock clocks on 4897f0762, ran MTP at depth 2 with {WORD[slots[0]]} and {WORD[slots[1]]} "
        f"slots for {lv['P']['flight_mtp']:,} requests each, and each of Phase S's two runs ran "
        f"{first['flight_depths']['2'] + first['flight_depths']['3']:,} requests at depths 2 and 3 with "
        f"{WORD[slots[0]]} and {WORD[slots[1]]} slots, and Phase V "
        f"{lv['V']['flight_depths']['2'] + lv['V']['flight_depths']['3']:,} more. None crashed, which does not show "
        "#33673 absent.",
        f"Issue {link(35474)}, opened {_day(it['35474']['created_at'])}, reports that with MTP on this "
        "architecture the request after one that generated no tokens, or very few, can abort the server. It was "
        f"reported with Qwen3.8-Flash-Next on a later build, and comments point to pull request {link(33921)}, "
        "which is not merged, as the fix. It has not been tested here.",
        initial="- ", indent="  ")
    off = lv["P"]["think_off"]
    need(off == {"baseline-u4897f07-mtp1207-think0", "spec-mtpe-n2-u4897f07-mtp1207-think0"},
         "Phase P's thinking-off arms are not its baseline and depth 2")
    new, old = "UD-IQ4_XS-mtp1207", "UD-IQ4_XS"
    need(lv["R"]["shapes"] == {(think, n, f, d) for think, n in ((False, 1), (True, 2), (True, 4))
                               for f, d in ((new, None), (old, "1"), (new, "1"), (new, "2"))},
         "Phase R's arms are not no speculation, the old file at depth 1 and the new at depths 1 and 2, with "
         "thinking off and with two and four requests in flight")
    r_settings()
    s_decisions()
    s_off = {(n, f, d) for think, n, f, d in lv["S"]["shapes"] if not think}
    need(s_off == {(1, new, None), (1, new, "1"), (1, new, "2"), (1, new, "3")},
         "Phase S's thinking-off arms are not no speculation and the new file at depths 1 to 3")
    v_decisions()
    need(lv["V"]["shapes"] == {(think, n, new, d) for think in (True, False) for n in (2, 4)
                               for d in (None, "1", "2", "3")},
         "Phase V's arms are not no speculation and the new file at depths 1 to 3, thinking on and off, two and four "
         "in flight")
    out["docs/limitations.md, not covered: other settings"] = para(
        "Thinking off beyond Phases D2, P, R, S, T and V, and other drafters. The depth chosen holds at temperature 0: for "
        "one request at a time with thinking on and the prompts named above and, from Phase R, for thinking off with "
        "one request in flight and for thinking on with two and four, on Phase H's prompts with responses of up to "
        "2,048 tokens.",
        "On 100 other prompts it was borne out for one request at a time, thinking on and off, and not decided with "
        f"two and four in flight ([Phase S]({S_ANCHOR})).",
        "On a third set of 100 it was borne out with two and four requests in flight with thinking on, and with "
        f"thinking off these prompts chose the same depth there ([Phase V]({V_ANCHOR})).",
        "On a second host it was borne out on Phase S's 100 prompts, thinking on and off, one request at a time "
        "([Phase T](#t-phase-ss-single-request-conditions-on-a-second-host)).",
        "At the file's default sampling it was tested with thinking on and one request at a time, on Phase H's 100 "
        "prompts alone (Phase Q), where neither depth 1 nor depth 3 was shown more than 2 % faster than depth 2.",
        "Thinking off was measured, one request at a time, with the old file at depths 1, 2 and 4 on a274a3948 with "
        "MT-Bench's prompts (Phase D2), with the new file at depth 2 alone on 4897f0762 with Phase H's prompts "
        f"([Phase P]({P_ANCHOR})), and on the same build and prompts with the old file at depth 1 and the new file "
        "at depths 1 and 2 (Phase R), and with the new file at depths 1, 2 and 3 on Phase S's prompts; with two and four "
        "requests in flight, with the new file at depths 1, 2 and 3 on Phase V's prompts.",
        f"DFlash2 drafters for Qwen4-35B-A3B, which pull request {link(33695)} changed upstream on "
        f"{_day(i695['merged_at'])}, after every build here, were not tested.",
        initial="- ", indent="  ")
    yes = lambda d, b: "–" if "in" not in d else ("cherry-picked" if b == "pr33778" and d["in"]["pr33778"]
                                                  and not d["in"]["a274a3948"] else "yes" if d["in"][b] else "no")
    rows_ = ["| issue or pull request | what it reports or changes | state | in a274a3948 | in the #33778 build "
             "| in 4897f0762 |", "|---|---|---|---|---|---|"]
    for n, what in UPSTREAM_ITEMS:
        d = it[str(n)]
        if d["kind"] == "pull request" and "in" not in d:
            d = {**d, "in": {b_: False for b_ in BUILDS}}
        rows_.append(f"| {d['kind']} {link(n)} | {what} | {state(d)} | {yes(d, 'a274a3948')} | {yes(d, 'pr33778')} "
                     f"| {yes(d, '4897f0762')} |")
    out["docs/upstream.md, upstream status"] = "\n\n".join([
        "# Upstream llama.cpp",
        para(f"As `gh api` gave each issue and pull request on {AS_OF}, with dates in UTC+8 "
             "([record](docs/upstream_status.json), which `analysis/disclosures.py --upstream` writes). "
             "a274a3948 is the build of Phases L1 to H; the #33778 build, that commit with #33778 cherry-picked, "
             "the build of Phases H to K; and 4897f0762 the upstream build of Phases N, P, Q, R, S, T and V. Whether a build holds a "
             "merged "
             "pull request is `git merge-base --is-ancestor` of its merge commit, or GitHub's compare API for a "
             "merge commit the clone does not hold; an issue is in no build. The preregistration's appendix of "
             f"{APPENDIX_DATE} names the reading of that day, which is in the record's git history."),
        "\n".join(rows_)])
    return out


def outside_texts() -> dict[str, str]:
    out = upstream_texts()
    cu, (c1, c2, c3), temp = CPUCHIP
    iu, idate, (s_, l_) = INSIDER
    # Phase M's heads gave the same text (texts() holds that); Phase R's did not in every pair with thinking off
    w = re.search(r"^### The share of identical texts in W's pairs.*?^\| off \| (\d+) \| (\d+) \|",
                  R_REPORT.read_text(encoding="utf-8"), re.M | re.S)
    need(w is not None and int(w.group(2)) < int(w.group(1)), "Phase R's two heads gave the same text with "
         "thinking off in every pair, or its report does not say")
    out["docs/related.md, other: MTP elsewhere"] = para(
        "MTP on Qwen4-35B-A3B elsewhere, each with other settings, files and builds.",
        f"On one RTX 3090, [cpuchip/qwen4-3090]({cu}) measured MTP with thinking on at temperature {temp} at {c1}, "
        f"{c2} and {c3} times the rate without speculation at `--spec-draft-n-max` 1, 2 and 3, and at n-max 3 a "
        "lower total rate than without speculation from two streams in flight up.",
        f"On one RTX 3090, [InsiderLLM]({iu}) (updated {idate}) measured the MTP weights of 2026-12-07 at n-max 2 "
        f"with UD-Q4_K_M at temperature 0, over three rounds of one short and one long prompt, at {s_} and {l_} "
        "times the rate without MTP.",
        f"unsloth's [page for the model]({UNSLOTH[0]}) (last updated {UNSLOTH[1]}) recommends draft depth 2 and "
        "says depths 3 and 4 were slower than depth 2.",
        f"In the model repository's discussion [#66]({HF}/66), \"Official Qwen4 MTP Update +15-20% faster\" "
        f"(opened {HF_OPENED[66]}), a user reported 130 tok/s "
        f"on an RTX 3090 with two draft tokens and no change from the new MTP layer; in [#82]({HF}/82) (opened "
        f"{HF_OPENED[82]}) a user reported the old and the new MTP layer giving byte-identical output at "
        "temperature 0 on eight prompts, as the two heads did on Phase M's prompts with thinking on.",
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
    ("analysis/q_predictions_output.md",
     "analysis/q_predictions.py --probe results/probe/qprobe_20261223_201353"),
    ("analysis/q_report_q1_20261224_162816.md", "analysis/q_report.py results/q1_20261224_162816"),
    ("analysis/q_more_q1_20261224_162816.md", "analysis/q_more.py results/q1_20261224_162816"),
    ("analysis/r_predictions_output.md", "analysis/r_predictions.py"),
    ("analysis/r_report_r1_20261227_091754.md", "analysis/r_report.py results/r1_20261227_091754"),
    ("analysis/s_report_s1_20261229_032951.md", "analysis/s_report.py results/s1_20261229_032951"),
    ("analysis/s_predictions_output.md", "analysis/s_predictions.py"),
    ("analysis/t_predictions_output.md", "analysis/t_predictions.py"),
    ("analysis/t_report_t1_20261231_141350.md", "analysis/t_report.py results/t1_20261231_141350"),
    ("analysis/v_predictions_output.md", "analysis/v_predictions.py"),
    ("analysis/v_report_v1_20270101_123000.md", "analysis/v_report.py results/v1_20270101_123000"),
    ("analysis/w_predictions_output.md", "analysis/w_predictions.py"),
]


# the scripts outside the standard library: the three below import gguf (the llama.cpp clone's gguf-py) at
# the top, n_files.py also jinja2; plot.py and e_predictions.py import matplotlib and numpy, and g_more.py
# loads gguf-py only when it runs (the text names those three apart); make_figure_glyphs.py imports fontTools
DIAG_GGUF = ("mtp_verify.py", "n_files.py", "p_rows.py")
OUTSIDE_STDLIB = {"analysis/diag/mtp_verify.py": {"gguf"}, "analysis/diag/n_files.py": {"gguf", "jinja2"},
                  "analysis/diag/p_rows.py": {"gguf"}, "analysis/e_predictions.py": {"numpy"},
                  "analysis/make_figure_glyphs.py": {"fontTools"}, "analysis/plot.py": {"matplotlib"}}


def outside_stdlib() -> dict:
    """Each script under analysis/ and tests/ that imports a module outside the standard library and this
    repository, with those modules (every import statement, read with ast)."""
    import ast
    local = {f.stem for d in ("analysis", "bench", "tests") for f in (ROOT / d).rglob("*.py")} | {"tests"}
    out = {}
    for f in sorted(list((ROOT / "analysis").rglob("*.py")) + list((ROOT / "tests").glob("*.py"))):
        mods = set()
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Import):
                mods |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                mods.add(n.module.split(".")[0])
        bad = mods - set(sys.stdlib_module_names) - local
        if bad:
            out[f.relative_to(ROOT).as_posix()] = bad
    return out


def graded_runs() -> list[str]:
    """The runs, by their names' first part, that hold grades of their responses' text: Phase N's grading,
    n_grade.json, or Phase S's of its own prompts by the same rules, s_grade.json."""
    return sorted(p.parent.name.split("_")[0] for g in ("n_grade.json", "s_grade.json") for p in RES.glob(f"*/{g}")
                  if not pending(p.parent.name))


def settings_lines() -> list[str]:
    """The lines of bench/run_a.sh that check the settings file; run_b.sh, run_d.sh and run_replay.sh hold the same
    two lines."""
    def check(run: str) -> list[tuple[int, str]]:
        lines = (ROOT / "bench" / f"run_{run}.sh").read_text(encoding="utf-8").splitlines()
        return [(i, x) for i, x in enumerate(lines, 1) if x.startswith(("ic=$(", '[ "$ic" = False ]'))]
    a = check("a")
    need(len(a) == 2 and a[1][0] == a[0][0] + 1 and "idleCompaction" in a[0][1]
         and all([x for _, x in check(run)] == [x for _, x in a] for run in ("b", "d", "replay")),
         "the drivers' settings-file check")
    return [str(i) for i, _ in a]


def rerun_needs() -> None:
    """What the drivers stop without, as "how to recompute" names it."""
    lock = '"$HOME/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock")'
    time_ = "[ -x /usr/bin/time ] || die"
    checks = {"d": ("python3 bench/h_prompts.py check --offline", "bench/g_prompts.py check --offline",
                    "no check file from bench/fetch_mtp1207.py", "hb check-files", "nb check-files"),
              "a": (lock,), "b": (lock, time_), "l1": (lock,),
              "l2": (lock, time_, "command -v fincore >/dev/null || die"),
              "l3": (lock, time_, "command -v stress-ng >/dev/null || die")}
    for run, wants in checks.items():
        text = (ROOT / "bench" / f"run_{run}.sh").read_text(encoding="utf-8")
        need(all(w in text for w in wants), "what the drivers stop without")
    card = (ROOT / "bench" / "gpu_state.sh").read_text(encoding="utf-8")
    need('want graphics_clock_offset "$core" 100; want memory_transfer_rate_offset "$mem" 800' in card,
         "the offsets the card check wants")
    need(all("gpu_state" not in (ROOT / "bench" / f"run_{run}.sh").read_text(encoding="utf-8")
             and '-eq 420 ]' in (ROOT / "bench" / f"run_{run}.sh").read_text(encoding="utf-8") for run in ("l1", "l2", "l3")),
         "L1 to L3 check the power limit and not the offsets")
    need(all("bench/gpu_state.sh --expect" in (ROOT / "bench" / f"run_{run}.sh").read_text(encoding="utf-8")
             for run in ("a", "b", "replay")), "A, B and the replay check the card")


def recompute_texts() -> dict[str, str]:
    need(outside_stdlib() == OUTSIDE_STDLIB, "the scripts outside the standard library are not the ones the text names")
    need(server_builds()["R"] == server_builds()["S"] == server_builds()["V"] == {"4897f0762"}
         and all(any(f == "UD-IQ4_XS-mtp1207" for _, _, f, _ in later()[ph]["shapes"]) for ph in ("R", "S", "V"))
         and {"N", "P", "R", "S", "V"} <= set(offsets_read_zeroed()), "the build, the new file or the zeroed offsets of a "
         "phase the steps to run again name")
    out = {}
    lines = ["| report | command |", "|---|---|"]
    for rep, cmd in REPORTS:
        lines.append(f"| [`{Path(rep).name}`]({rep}) | `python3 {cmd}` |")
    out["docs/reproduce.md, how to recompute"] = "\n\n".join([
        "# How to recompute",
        para("Clone the whole history, not a shallow copy or an archive: the reports of Phases G and J check that "
             "each load pilot's commit is an ancestor of its run's, and without the history they read the answers "
             "recorded in [`docs/pilot_ancestry.json`](docs/pilot_ancestry.json) and say so when a pair is not "
             "there; the order of registrations and runs is checked against the history only in a full clone."),
        para("The analysis and the tests use the standard library alone and run here with Python 3.13, except "
             "`analysis/plot.py`, `analysis/e_predictions.py` and `analysis/g_more.py`, which need the packages in "
             "[`requirements.txt`](requirements.txt); `analysis/g_more.py` also reads the model's first GGUF file "
             "and the llama.cpp clone's gguf-py. `analysis/make_figure_glyphs.py`, which remakes the letter "
             "shapes the figures are drawn with, needs fontTools, which matplotlib installs. The scripts that read "
             "the model files' headers, "
             f"{listed(f'`analysis/diag/{n}`' for n in DIAG_GGUF)}, import the llama.cpp clone's gguf-py, and "
             "`analysis/diag/n_files.py` also jinja2. Each "
             "report in the table below is its script's output from the run's committed files, and "
             "`tests/test_reports.py` regenerates them from any directory and compares them byte for byte. "
             "A report notes when "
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
        para("Running a phase again needs more than the repository holds, and the drivers check for most of it and "
             "stop without it. The main things are these.",
             "The llama.cpp builds: `build_llamacpp.sh`, `bench/build_pr33778.sh` for the #33778 tree (checked by its "
             "tree id) and, for Phases N, P, Q, R, S and V, upstream 4897f0762, made with the steps its "
             "[record](docs/builds/4897f0762-upstream.PROVENANCE.txt) lists and checked by `bench/n_builds.py`; Phase "
             "T builds the same commit on its host, as [that host's record](docs/builds/4897f0762-second-host.PROVENANCE.txt) "
             "lists.",
             "From Phase H on, a driver runs only the builds its phase registered, every file at the sha256 their "
             "records give and each clone at its recorded commit, so a rebuild that does not reproduce them is refused.",
             "The model files: the weights (`fetch_quant.sh`), for Phases M, I, J, K, N, P, Q, R, S, T and V the new file (built by "
             "`bench/fetch_mtp1207.py`), for Phase N Qwen3.6's file (checked by the sha256 Phase N's section gives) and "
             "for D1's draft-model setting its drafter (`bench/fetch_drafter.sh`).",
             "The prompt inputs: for Phases H, I, M, K, N, P, Q, R, S and V the three sources of Phase H's prompts "
             "(`bench/h_prompts.py fetch`), and for Phases G and J the books unpacked as above and the packages "
             "`bench/g_prompts.py check` imports (numpy, PyYAML and jinja2).",
             "Tools and host: `fincore` (L2), `stress-ng` (L3), GNU `/usr/bin/time` (B, L2 and L3), a directory "
             "`~/dev/qwen3.6-speculative-decoding-rtx3090/` for the lock file of L1 to L3, A and B, an RTX 3090 with "
             "the NVIDIA driver, at 420 W with +100 MHz graphics and +800 MT/s memory offsets when a driver starts (the "
             "driver zeroes them itself for G, H, M, I, J, K, N, P, Q, R, S and V; those of L1 to L3 check the power limit and not "
             "the offsets), passwordless `sudo`, an X server on display :0 for `nvidia-settings`, and a settings file in the "
             f"operator's home directory (`bench/run_a.sh` lines {listed(settings_lines())} and the same check in "
             "`bench/run_b.sh`, `bench/run_d.sh` and `bench/run_replay.sh`).",
             "Phase T runs on a second host, prepared as [its harness](bench/T_HARNESS.md) describes.",
             "The drivers' checks, in `bench/run_*.sh`, name the rest." + (
                 " The verdict line of the last full mutation run, with its commit and date, is kept in "
                 "[`tests/MUTATION_RUN.txt`](tests/MUTATION_RUN.txt)."
                 if (ROOT / "tests" / "MUTATION_RUN.txt").exists() else "")),
    ])
    return out


@functools.lru_cache(maxsize=None)
def environment() -> dict:
    """Every llama-server run's env.txt: the kernel line (Phase V's apart, which ran on a newer one), each server
    build's compiler and the CPUs the client and sampler were pinned to (the server's are its command line's
    taskset)."""
    out = {"kernel": set(), "kernel_v": set(), "compiler": set(), "client": set()}
    for run in [*(PHASES[ph]["run"] for ph in PHASES), *LATER.values(), RUN_OF["S"], Q_RUN]:
        env = (RES / run / "env.txt").read_text(encoding="utf-8")
        m = re.search(r"^Linux \S+ (\S+) .*?(Debian [0-9.+~a-z-]+)", env, re.M)
        out["kernel_v" if run == V_RUN else "kernel"].add(m.group(1) if m else None)
        c = re.findall(r"^llama-server\b.*: version: .* built with (GNU [0-9.]+) for", env, re.M)
        out["compiler"].update(c or [None])
        p = re.search(r"client cpus: (\S+)\s+sampler cpu: (\S+)", env)
        out["client"].add(p.groups() if p else None)
    return out


def second_host_row() -> str:
    """Phase T's host, from its env.txt, its build record and its registration's description of it."""
    env = (RES / T_RUN / "env.txt").read_text(encoding="utf-8")
    card = json.loads(re.search(r"^card: (\{.*\})$", env, re.M).group(1))
    kernel = re.search(r"^kernel: (\S+)$", env, re.M).group(1)
    cpus = re.search(r"^server cpus: (\S+)\s+client cpus: (\S+)\s+sampler cpu: (\S+)$", env, re.M).groups()
    build = (ROOT / "docs" / "builds" / "4897f0762-second-host.PROVENANCE.txt").read_text(encoding="utf-8")
    gcc = re.search(r"^cc: +cc \(Ubuntu [^)]*\) ([0-9.]+)$", build, re.M).group(1)
    cuda = re.search(r"^ +CMAKE_CUDA_COMPILER:FILEPATH=\S*/cuda-([0-9.]+)/bin/nvcc$", build, re.M).group(1)
    need((card["power_limit_w"], card["graphics_clock_offset"], card["memory_clock_offset"]) == (350.0, 0, 0),
         "the second host's power limit or offsets")
    said = re.search(r"\*\*The second host\.\*\* Bare metal, with no hypervisor: an Intel (\S+) \([^)]*\), (\d+) GiB of "
                     r"memory, Ubuntu (\S+), kernel (\S+), NVIDIA driver (\S+?), ", (ROOT / "PREREGISTRATION.md").read_text(
                         encoding="utf-8"))
    need(bool(said) and said.group(4) == kernel and said.group(5) == card["driver"],
         "Phase T's description of the second host is not its env.txt's")
    chip, ram, release = said.group(1, 2, 3)
    return (f"| Second host, Phase T only | bare metal, Intel {chip}, {ram} GiB RAM, Ubuntu {release}, Linux {kernel}, "
            f"one RTX 3090 at its 350 W limit with both clock offsets 0, driver {card['driver']}; llama-server at "
            f"4897f0762 built there with GNU {gcc} and CUDA {cuda} "
            f"([record](docs/builds/4897f0762-second-host.PROVENANCE.txt)), the "
            f"server on CPUs {cpus[0].replace(',', ', ')}, the client on {cpus[1].replace('-', ' to ')}, the sampler on "
            f"{cpus[2]} |")


def prompt_file_sha(run: str) -> str:
    """The sha256 of the prompt file a run's manifest records."""
    return json.loads((RES / run / "sq1" / "manifest.json").read_text(encoding="utf-8"))["prompt_file_sha256"]


def environment_texts() -> dict[str, str]:
    env = environment()
    need(len(env["kernel"]) == len(env["kernel_v"]) == 1 and None not in env["kernel"] | env["kernel_v"]
         and env["kernel"] != env["kernel_v"] and len(env["compiler"]) == 1 and None not in env["compiler"]
         and env["client"] == {("8-10", "11")},
         "the runs' kernels, compilers or pinned CPUs are not as the table says")
    (kernel,), (kernel_v,), (cc,) = env["kernel"], env["kernel_v"], env["compiler"]
    out = {}
    out["docs/host.md, the environment rows"] = "\n".join([
        f"| Kernel | Linux {kernel} in every llama-server phase's `env.txt` on the first host but Phase V's, which "
        f"ran on {kernel_v} |",
        f"| Compiler | {cc} (`llama-server --version`) |",
        "| CPU pinning | llama-server on vCPUs 0 to 7 with 8 threads, the client on 8 to 10, the 1 s sampler on 11 |",
        "| Not recorded | how the guest's 12 vCPUs map to the i9-13900's performance and efficiency cores, and how the "
        "card is passed to the guest |",
        second_host_row()])
    out["docs/limitations.md, not covered: virtual machine"] = para(
        "Bare metal beyond Phase T's single-request comparisons. Every other measurement ran in a virtual "
        "machine (a KVM guest with 12 vCPUs); how the host scheduled the vCPUs, and which cores they ran on, was "
        "not recorded.", initial="- ", indent="  ")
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


# ---- Phases N, P, R, S and V, on upstream 4897f0762 --------------------------------------------
# They are not in PHASES on purpose: every analysis PHASES feeds (the pooled figures, the text counts, the
# repeated texts, the crashed and rerun arm-runs, the depth by kind) is of Qwen4 one request at a time on the
# a274a3948 builds, and Phase N holds Qwen3.6's arms and Phases P, R, S and V arms with requests in flight. What the
# text says of N, P, R, S and V (their servers, clocks, prompts, requests and crashes) is read here from their own runs,
# S's from the run judged.
LATER = {"N": N_RUN, "P": P_RUN, "R": R_RUN, "S": S_RUN, "V": V_RUN}
H_PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
S_PROMPTS = ROOT / "bench" / "prompts" / "s_prompts.jsonl"
V_PROMPTS = ROOT / "bench" / "prompts" / "v_prompts.jsonl"


@functools.lru_cache(maxsize=None)
def run_records(name: str) -> tuple:
    """Every arm-run file of the run `name`, (arm, block, record); a retried arm-run would have its own directory
    beside sq1, and none of these runs has one (a driver's `.pids` is its record of its processes). Each row's
    per-step stream, which nothing here reads and which is most of the file, is not kept."""
    run = RES / name
    dirs = sorted(p.name for p in run.iterdir() if p.is_dir() and not p.name.startswith("."))
    need(dirs == ["sq1"], f"the run {name} has an arm-run directory other than sq1: {dirs}")
    out = []
    for f in sorted((run / "sq1").glob("*__rep*.json")):
        m = re.fullmatch(r"(.+)__rep(\d+)\.json", f.name)
        if m:
            record = json.loads(f.read_text(encoding="utf-8"))
            for row in record.get("rows") or []:
                row.pop("stream", None)
            out.append((m.group(1), int(m.group(2)), record))
    return tuple(out)


def later_records(ph: str) -> tuple:
    """The arm-run files of Phase N's, P's, Q's, R's, S's or V's run, S's the one judged."""
    return run_records({**LATER, "Q": Q_RUN}[ph])


def _model(argv: list) -> str:
    m = argv[argv.index("-m") + 1]
    return "qwen36" if "Qwen3.6" in m else "qwen4" if "Qwen4" in m else m


def later_run(ph: str, name: str, recs: tuple) -> dict:
    """A later phase's run `name`, its arm-run files `recs`, as `later` gives it."""
    prompts = {"S": S_PROMPTS, "V": V_PROMPTS}.get(ph, H_PROMPTS)
    tags = {json.loads(x)["tag"] for x in prompts.read_text(encoding="utf-8").splitlines() if x.strip()}
    d = dict(arms=sorted({a for a, _, _ in recs}), blocks=sorted({b for _, b, _ in recs}), requests=0,
             crashed=0, offsets=set(), ub=0, cache=0, servers=defaultdict(set), think_off=set(), shapes=set(),
             flight_mtp=0, flight_depths=Counter(), prompts=set(), cap=set(), table=set(), kvu=0, warmups=set(),
             flags=set())
    m = json.loads((RES / name / "sq1" / "manifest.json").read_text(encoding="utf-8"))
    d["sampling"] = (m.get("temperature"), m.get("seed"))
    for arm, b, r in recs:
        argv = r.get("argv") or []
        srv = argv[argv.index("-m"):]
        opt = lambda k: srv[srv.index(k) + 1] if k in srv else None
        rows_ = r.get("rows") or []
        d["requests"] += len(rows_)
        d["crashed"] += bool(r.get("crashed") or r.get("left_for_retry") or r.get("unanswered"))
        d["offsets"].add(r.get("offsets_zeroed"))
        d["ub"] += "-ub" in srv or "--ubatch-size" in srv
        d["kvu"] += any(k in srv for k in ("-kvu", "--kv-unified", "--kv-unified-per-slot"))
        d["cache"] += "--no-cache-prompt" not in srv or any(
            ((x.get("timings") or {}).get("cache_n") or 0) != 0 for x in rows_)
        d["table"].add((_model(argv), opt("-ot")))
        d["servers"][_model(argv)].add((opt("-c"), opt("-ctk"), opt("-ctv"), opt("-t"),
                                        argv[2] if argv[:2] == ["taskset", "-c"] else None,
                                        opt("--load-mode"), opt("--parallel")))
        d["flags"].add((opt("-ngl"), opt("-fa")))
        if r.get("think") is False:
            d["think_off"].add(arm)
        flight, depth = r.get("concurrency") or 1, opt("--spec-draft-n-max")
        d["shapes"].add((r.get("think") is not False, flight, opt("-m").split("/models/")[1].split("/")[0], depth))
        if flight > 1 and "--spec-type" in srv:
            d["flight_mtp"] += len(rows_)
            d["flight_depths"][depth] += len(rows_)
        logs = sorted((RES / name / "sq1" / "server_logs").glob(f"{arm}__rep{b}__s*.log"))
        need(len(logs) == 1, f"Phase {ph}'s {arm} block {b} has not one server log")
        with logs[0].open(encoding="utf-8", errors="replace") as fh:
            d["warmups"].add((flight, sum(1 for line in fh if NEW_PROMPT.search(line)) - len(rows_)))
        d["prompts"] |= {x.get("tag") for x in rows_}
        d["cap"].add(r.get("max_tokens") or max([x.get("predicted_n") or 0 for x in rows_] or [0]))
    need(d["prompts"] == tags, f"Phase {ph}'s requests are not its file's 100 prompts")
    # Phases S and V ran their in-flight arms in twice the sub-blocks of the others; V's controls, in flight too, in 4
    runs_of = lambda arm: (8 if arm.endswith(("-c2", "-c4")) and "-aa" not in arm else 4) if ph in ("S", "V") \
        else len(d["blocks"])
    need(Counter(a for a, _, _ in recs) == {a: runs_of(a) for a in d["arms"]}
         and d["requests"] == len(recs) * len(tags), f"Phase {ph}'s requests are not every arm, block and prompt once")
    need(max(d["cap"]) == 2048, f"Phase {ph}'s longest response is not the cap of 2,048 tokens")
    d["servers"] = {k: sorted(v, key=str) for k, v in d["servers"].items()}
    return d


@functools.lru_cache(maxsize=None)
def later() -> dict:
    """Phases N, P, R, S and V from their runs: requests, crashes, clocks, `-ub`, the prompt cache, the servers'
    settings by model, the prompts, the thinking-off arms, each arm's thinking, requests in flight, file and draft
    depth, the requests of the MTP arms in flight and their count by depth, and each server's warm-up requests."""
    return {ph: later_run(ph, name, later_records(ph)) for ph, name in LATER.items()}


@functools.lru_cache(maxsize=None)
def s_first() -> dict:
    """Phase S's first run, which got no verdicts, read as the later phases' are."""
    return later_run("S", RUN_OF["S"], run_records(RUN_OF["S"]))


S_ANCHOR = "#s-the-draft-depth-on-100-prompts-not-used-to-choose-it"
V_ANCHOR = "#v-the-draft-depth-with-two-and-four-requests-in-flight"
V_REPORT = ROOT / "analysis" / f"v_report_{V_RUN}.md"


def v_decisions() -> None:
    """Phase V's report: depth 2 given at all four conditions, borne out with thinking on and chosen by its prompts
    with thinking off, two and four requests in flight."""
    rep = V_REPORT.read_text(encoding="utf-8")
    need(rep.count("- the rule gives depth 2\n") == 4 and rep.count("- the README's depth 2 is borne out here") == 2
         and all(f"- these prompts chose it for {n} requests in flight with thinking off; the choice has not been "
                 "tested on others" in rep for n in ("two", "four")),
         "Phase V's report does not give depth 2 at all four conditions")
S_REPORT = ROOT / "analysis" / f"s_report_{S_RUN}.md"


def s_decisions() -> None:
    """Phase S's report: depth 2 borne out with one request at a time, thinking on and off, and no decision with
    two and four requests in flight."""
    rep = S_REPORT.read_text(encoding="utf-8")
    need(rep.count("- the README's depth 2 is borne out here") == 2
         and rep.count("- no decision: the README keeps its setting") == 2,
         "Phase S's report does not bear depth 2 out at one request in flight and decide nothing in flight")


@functools.lru_cache(maxsize=None)
def server_builds() -> dict:
    """Each phase's llama-server builds, read from the binary its arm-runs' command lines name: the clone the
    registered build was made in, the #33778 tree's directory or Phase N's build's."""
    def which(argv: list) -> str:
        b = next(a for a in argv if a.endswith("/llama-server"))
        return ("pr33778" if "/a274a3948-pr33778/" in b else "4897f0762" if "/4897f076/" in b
                else "base" if b.endswith("/qwen4-speculative-decoding-rtx3090/llama.cpp/build/bin/llama-server")
                else b)
    out = {ph: {which(c["res"]["argv"]) for c in cells(ph).values() if c["res"].get("argv")} for ph in PHASES}
    out.update({ph: {which(r["argv"]) for _, _, r in later_records(ph)} for ph in LATER})
    return out


Q_ANCHOR = "#q-mtp-at-the-files-default-sampling-on-phase-ns-build"
Q_ARM = "spec-mtpe-%s-u4897f07-mtp1207%s"
Q_BASE = "baseline-u4897f07-mtp1207-t1"
Q_GREEDY, Q_PROB = ("n1", "n2", "n3"), ("n2", "n3")


# ---- heat: the card's slowdown flags ---------------------------------------------------------
@functools.lru_cache(maxsize=None)
def heat(until: str | None = None) -> dict:
    """nvidia-smi's slowdown flags (`clocks_event_reasons.active`: 0x8 hardware slowdown, 0x20 software and 0x40
    hardware thermal slowdown, 0x80 power brake) in the telemetry of every llama-server run, those whose records
    read the memory temperature, and the samples flagged while the requests their records hold ran; a request a
    crash cut off is in no record, so the software flag is also counted between a crashed arm-run's last answered
    request and its Xid in the run's kernel.log (stamped to the second). A request's time on the host's clock is
    its t_start and t_end plus its server's wall_offset or, up to Phase F, the arm-run's monotonic offset. A phase
    with two runs, as Phase S has, adds both into its counts; `runs` names the phase once a run, and `by_run` holds
    each run's samples flagged while its requests ran. With `until`, the runs started by that day."""
    runs: list = []
    dirs: dict = {}
    hw: dict = {}
    during: dict = {}
    by_run: dict = {}
    share_by_run: dict = {}
    crash: dict = {}
    hw_during = 0
    qwen36 = 0
    share = arm_below = single_below = 0.0
    for d in sorted(RES.iterdir()):
        if (not d.is_dir() or d.name in ("pilot", "probe", "diag", "set_aside") or pending(d.name)
                or not existed(d.name, until)):
            continue
        recs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(d.rglob("*__rep*.json"))]
        if not any("vram_temp_before" in r for r in recs) or d.name == RUN_OF["T"]:
            continue  # Phase T's host sampled with NVML (watch.jsonl), not nvidia-smi; its flags are stated apart
        stem = d.name.split("_")[0]
        phase = (stem if stem in ("a2", "d1", "d2", "d3") else stem[0]).upper()
        runs.append(phase)
        dirs.setdefault(phase, []).append(d.name)
        with (d / "telemetry.csv").open(encoding="utf-8") as fh:
            head, *rows = list(csv.reader(fh, skipinitialspace=True))
        col = {h.split(" [")[0]: i for i, h in enumerate(head)}
        whole = [x for x in rows if len(x) == len(head)]
        need(len(rows) - len(whole) <= 1, f"Phase {phase}'s telemetry has more than one broken line")
        times = [datetime.strptime(x[col["timestamp"]], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=HOST_TZ).timestamp()
                 for x in whole]
        bits = [int(x[col["clocks_event_reasons.active"]], 16) for x in whole]
        sm = [float(x[col["clocks.current.sm"]].split()[0]) for x in whole]
        need(any(v & 0x20 for v in bits), f"Phase {phase} has no software thermal slowdown sample")
        need(not any(v & 0x80 or (v & 0x8 and not v & 0x40) for v in bits),
             f"Phase {phase} has a power brake, or a hardware slowdown without the thermal one")
        for i, v in enumerate(bits):
            if v & 0x40:
                hw[phase] = hw.get(phase, 0) + 1
                need(0 < i < len(sm) - 1 and sm[i] >= min(sm[i - 1], sm[i + 1]),
                     f"Phase {phase}'s clock dropped at a hardware thermal slowdown sample")
        seen: dict = {}
        for r in recs:
            off = {x["instance"]: x["wall_offset"] for x in r.get("servers", []) if "wall_offset" in x}
            run_off = (r.get("wall_clock") or {}).get("monotonic_offset_before")
            for q in r.get("rows", []):
                k = off.get(q.get("server_instance")) if off else run_off
                need(k is not None and "t_start" in q and "t_end" in q,
                     f"Phase {phase} has a request without a time on the host's clock")
                seen.setdefault(r["arm"], set()).update(range(bisect.bisect_left(times, q["t_start"] + k),
                                                              bisect.bisect_right(times, q["t_end"] + k)))
        need(bool(seen), f"Phase {phase} has no request")
        crashed = [r for r in recs if r.get("crashed")]
        if crashed:
            log = (d / "kernel.log").read_text(encoding="utf-8", errors="replace")
            xid = sorted(datetime.fromisoformat(x.split()[0]).timestamp() for x in log.splitlines() if "Xid" in x)
            need(len(xid) == len(crashed), f"Phase {phase}'s kernel log has not one Xid line for each crashed arm-run")
            crash[phase] = 0
            for r in (x for x in crashed if x.get("rows")):
                last = max(q["t_end"] for q in r["rows"]) + r["wall_clock"]["monotonic_offset_before"]
                i = bisect.bisect_right(xid, last - 1)
                need(i < len(xid) and xid[i] - last < 120, f"Phase {phase} has a crash without an Xid after it")
                cut = range(bisect.bisect_right(times, last), bisect.bisect_right(times, xid[i] + 1))
                crash[phase] += sum(bool(bits[j] & 0x20) for j in cut)
        idx = set().union(*seen.values())
        by_run[d.name] = sum(bool(bits[i] & 0x20) for i in idx)
        during[phase] = during.get(phase, 0) + by_run[d.name]
        hw_during += sum(bool(bits[i] & 0x40) for i in idx)
        for of_arm in seen.values():
            hot = [sm[i] for i in of_arm if bits[i] & 0x60]
            if hot:
                cool = statistics.mean(sm[i] for i in of_arm if not bits[i] & 0x60)
                share = max(share, len(hot) / len(of_arm))
                share_by_run[d.name] = max(share_by_run.get(d.name, 0.0), len(hot) / len(of_arm))
                arm_below = max(arm_below, 1 - statistics.mean(hot) / cool)
                single_below = max(single_below, 1 - min(hot) / cool)
        if phase == "N":
            qwen36 = sum(bool(bits[i] & 0x20) for arm, of_arm in seen.items() if "qwen36" in arm for i in of_arm)
    return {"runs": runs, "dirs": dirs, "hw": hw, "during": during, "by_run": by_run, "hw_during": hw_during,
            "n_qwen36": qwen36, "share": share, "share_by_run": share_by_run, "arm_below": arm_below, "single_below": single_below, "crash": crash}


# ---- context checkpoints: llama-server's host copies of the recurrent state ------------------
CHECKPOINT = re.compile(r"task (\d+) \| created context checkpoint \d+ of \d+ \(pos_min = \d+, pos_max = \d+, "
                        r"n_tokens = (\d+), size = ([0-9.]+) MiB\)")
NEW_PROMPT = re.compile(r"task (\d+) \| new prompt, .*task\.n_tokens = (\d+)")


@functools.lru_cache(maxsize=None)
def checkpoints() -> dict:
    """Every llama-server log of the runs `heat` reads, and of Phase T's, says context checkpoints were on, at the
    default of 32; in Phase Q's, how many each measured request made, and their size in MiB, by arm."""
    dirs = heat()["dirs"]
    for phase, name in [(p, n) for p, names in dirs.items() for n in names] + [("T", RUN_OF["T"])]:
        logs = sorted((RES / name).rglob("server_logs/*.log"))
        need(bool(logs), f"Phase {phase} has no server log")
        for log in logs:
            with log.open(encoding="utf-8", errors="replace") as fh:
                need(any("context checkpoints enabled, max = 32, min spacing = 8192" in line for line in fh),
                     f"{log.relative_to(ROOT)} does not say checkpoints were on at the default")
    per_request: set = set()
    sizes: dict = {}
    requests = 0
    need(len(dirs["Q"]) == 1, "Phase Q has not one run")
    for log in sorted((RES / dirs["Q"][0] / "sq1" / "server_logs").glob("*.log")):
        prompt: dict = {}
        made: dict = {}
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = NEW_PROMPT.search(line)
            if m:
                prompt[m.group(1)] = int(m.group(2))
                made[m.group(1)] = 0
            m = CHECKPOINT.search(line)
            if m:
                need(int(m.group(2)) < prompt[m.group(1)], f"{log.name}: a checkpoint past the prompt")
                made[m.group(1)] += 1
                sizes.setdefault(log.name.split("__rep")[0], set()).add(float(m.group(3)))
        measured = list(made.values())[1:]  # the first request of each server is its warm-up
        requests += len(measured)
        per_request |= set(measured)
    need(all(len(v) == 1 for v in sizes.values()), "an arm's checkpoints were not all one size")
    return {"per_request": sorted(per_request), "requests": requests,
            "sizes": {a: v.pop() for a, v in sizes.items()}}


def checkpoint_words() -> str:
    """Phase Q's checkpoints as the texts put them: how often, and how large without and with MTP."""
    c = checkpoints()
    base = {v for a, v in c["sizes"].items() if a.startswith("baseline")}
    mtp = [v for a, v in c["sizes"].items() if not a.startswith("baseline")]
    need(c["per_request"] == [2, 3] and c["requests"] == 6400 and len(base) == 1 and len(c["sizes"]) == 8
         and min(mtp) > max(base), "Phase Q's checkpoints are not as the texts say")
    return (f"two or three times ({base.pop():.0f} MiB a copy without speculation, {min(mtp):.0f} to {max(mtp):.0f} "
            "with MTP)")


@functools.lru_cache(maxsize=None)
def q_facts() -> dict:
    """Phase Q's run, for the texts that name it: each thing they state of it held to its records, and its
    figures per prompt (its report's) and weighted by tokens (all tokens over all decode time)."""
    recs = later_records("Q")
    rows_ = [x for _, _, r in recs for x in r["rows"]]
    tags = {json.loads(x)["tag"] for x in H_PROMPTS.read_text(encoding="utf-8").splitlines() if x.strip()}
    need(len(rows_) == 6400 and {x["tag"] for x in rows_} == tags and max(x["predicted_n"] for x in rows_) == 2048,
         "Phase Q's requests are not 6,400 of Phase H's 100 prompts with a cap of 2,048")
    need(not any(r.get("crashed") or r.get("left_for_retry") or r.get("unanswered") for _, _, r in recs),
         "a crash in Phase Q")
    want = ("16384", "q8_0", "q8_0", "8", "0-7", "none", "1")
    for _, _, r in recs:
        argv = r["argv"]
        srv = argv[argv.index("-m"):]
        opt = lambda k: srv[srv.index(k) + 1] if k in srv else None
        need((opt("-c"), opt("-ctk"), opt("-ctv"), opt("-t"), argv[2], opt("--load-mode"), opt("--parallel")) == want
             and opt("-ot") == "per_layer_token_embd=CPU" and "--no-cache-prompt" in srv and "-ub" not in srv
             and any("/4897f076/" in a for a in argv) and "UD-IQ4_XS-mtp1207" in opt("-m")
             and r.get("think") is not False, "Phase Q's server is not the one the texts describe")
    need(not any((x.get("timings") or {}).get("cache_n") or x.get("thinking_suppressed") for x in rows_),
         "a request of Phase Q reused the prompt cache or had thinking off")
    zero = {"graphics_clock_offset=0", "memory_transfer_rate_offset=0"}
    need(all(zero <= set((RES / Q_RUN / f).read_text(encoding="utf-8").split())
             for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt")), "Phase Q's offsets did not read zero")
    logs = sorted((RES / Q_RUN / "sq1" / "server_logs").glob("*.log"))
    need(logs and all(set(re.findall(r"Reasoning effort is set to (\w+)\.",
                                     f.read_text(encoding="utf-8", errors="replace"))) == {"high"} for f in logs),
         "a Phase Q server log does not name the reasoning effort high")
    default = (1.0, 20, 0.95, 0.05, 42)
    sampled = defaultdict(set)
    for arm, _, r in recs:
        sampled[arm] |= {tuple(x["sampling"].get(k) for k in ("temperature", "top_k", "top_p", "min_p", "seed"))
                         for x in r["rows"]}
    second, cold = "baseline-u4897f07-mtp1207-t1-s43", Q_ARM % ("n2", "")
    need(sampled[second] == {(*default[:4], 43)} and sampled[cold] == {(0.0, None, None, None, 42)}
         and all(v == {default} for a, v in sampled.items() if a not in (second, cold)) and len(sampled) == 8,
         "Phase Q's arms did not sample as the text says")
    total = defaultdict(lambda: [0.0, 0.0])
    for arm, _, r in recs:
        for x in r["rows"]:
            total[arm][0] += x["predicted_n"]
            total[arm][1] += x["predicted_ms"]
    rate = lambda a: total[a][0] / total[a][1]
    arms = [Q_ARM % (n, "-t1") for n in Q_GREEDY] + [Q_ARM % (n, "-t1-prob") for n in Q_PROB]
    rep_ = (ROOT / "analysis" / f"q_report_{Q_RUN}.md").read_text(encoding="utf-8")
    per = []
    for a in arms:
        m = re.search(rf"^G {re.escape(a)}: ([0-9.]+) ", rep_, re.M)
        need(m is not None, f"Phase Q's report gives no figure for {a}")
        per.append(float(m.group(1)))
    d1, d2 = (re.search(rf"^D{k}: ([0-9.]+) \(", rep_, re.M) for k in (1, 2))
    r3 = re.search(rf"^R3 {re.escape(Q_ARM % ('n2', '-t1-prob'))}: ([0-9.]+) against depth 2 greedy, p [0-9.]+, "
                   r"not shown$", rep_, re.M)
    need(d1 is not None and d2 is not None and r3 is not None and d1.group(1) == r3.group(1),
         "Phase Q's report does not leave probabilistic drafts at depth 2 not shown past the margin")
    need(re.search(rf"^Setting: {re.escape(Q_ARM % ('n2', '-t1'))} \(depth 2 greedy stays\)$", rep_, re.M) is not None,
         "Phase Q's report does not keep depth 2 with greedy drafts")
    reg = " ".join((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8").split())
    probe = json.loads((RES / "probe" / "qprobe_20261223_201353" / "summary.json").read_text(encoding="utf-8"))
    need("its readings of a predecessor's effect are reported as uninformative" in reg
         and probe["B"]["informative"] is False,
         "Phase Q's probe was not uninformative on a predecessor's effect, as the text states")
    weighted = [rate(a) / rate(Q_BASE) for a in arms]
    prob, prob3 = (rate(Q_ARM % (n, "-t1-prob")) / rate(Q_ARM % (n, "-t1")) for n in ("n2", "n3"))
    need(all(w < g for w, g in zip(weighted, per)), "a Phase Q figure weighted by tokens is not the lower one")
    need(max(range(len(arms)), key=weighted.__getitem__) == 3 and prob > 1 / 0.98 > float(d1.group(1)),
         "weighted by tokens, probabilistic drafts at depth 2 are not highest and past the margin")
    return {"per": per, "weighted": weighted, "prob": prob, "prob_per": float(d1.group(1)), "prob3": prob3,
            "prob3_per": float(d2.group(1))}


@functools.lru_cache(maxsize=None)
def later_efforts() -> dict:
    """Phases N, P, R, S and V: (phase, model) -> the reasoning efforts each server log's example format names, one set
    per log, so that a log naming none is seen."""
    out = defaultdict(list)
    for ph in LATER:
        runs = {a: _model(r["argv"]) for a, _, r in later_records(ph)}
        for f in sorted((RES / LATER[ph] / "sq1" / "server_logs").glob("*.log")):
            arm = f.name.split("__rep")[0]
            got = frozenset(re.findall(r"Reasoning effort is set to (\w+)\.",
                                       f.read_text(encoding="utf-8", errors="replace")))
            out[(ph, runs[arm])].append(got)
    return dict(out)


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
    depths = sorted(est["M"])
    need(sorted(est["I"]) == depths[:len(est["I"])], "Phase I's depths are not Phase M's first ones")
    by_depth = "\n".join(
        ["| MTP depth | Phase M, per prompt | Phase M, by tokens | Phase I, per prompt | Phase I, by tokens |",
         "|---|--:|--:|--:|--:|"]
        + [f"| {n} | " + " | ".join(f4(x) for x in est["M"][n]) + " | "
           + (" | ".join(f4(x) for x in est["I"][n]) if n in est["I"] else "not run | not run") + " |"
           for n in depths])
    q = q_facts()
    q_arms = ["depth 1, greedy drafts", "depth 2, greedy drafts", "depth 3, greedy drafts",
              "depth 2, probabilistic drafts", "depth 3, probabilistic drafts"]
    need(len(q["per"]) == len(q["weighted"]) == len(q_arms), "Phase Q's five MTP arms")
    by_arm = "\n".join(["| Phase Q setting | per prompt | by tokens (unregistered) |", "|---|--:|--:|"]
                       + [f"| {a} | {f4(p)} | {f4(w)} |" for a, p, w in zip(q_arms, q["per"], q["weighted"])])
    out["docs/methods.md, estimator and intervals"] = "\n\n".join([
        para("**Estimator.** The rate compared is llama-server's decode rate over each response: the tokens it "
             "generated over its decode time, prompt processing left out. A ratio between two settings, such as "
             "\"1.4338 times as fast\", is a geometric mean: the logarithm of the two settings' rate ratio is taken "
             "in each block, averaged over blocks for each prompt, then over prompts, so every prompt weighs the same "
             "whatever the length of its responses."),
        para("Weighted by tokens instead, as all tokens generated over all decode time, every MTP gain over no "
             "speculation in Phases M and I is lower, and more so at the deeper depths (Phase M's figures are the new "
             "file's):"),
        by_depth,
        para("Phase Q's gains, at the model file's default sampling, are lower too:"),
        by_arm,
        para(f"Weighted by tokens (unregistered), probabilistic drafts at depth 2 ran {f4(q['prob'])} times as fast as "
             f"greedy ones, past the 2 % margin of Phase Q's rule, with no interval or test. The rule reads the "
             f"per-prompt ratio, {f4(q['prob_per'])}.",
             f"Weighted by tokens, depth 4 in Phase M ran at {f4(p42)} of depth 2 (95 % bootstrap over prompts: {f4(lo42)} to "
             f"{f4(hi42)}), where the per-prompt figure, {f4(g42)}, separated neither; depth 2 has the highest "
             "figure weighted by tokens in Phases M and I, so the depth chosen is the same by either measure."),
        para("Ratios of other quantities are not all such means: K's energy ratios average over passes each pass's "
             "ratio of two arm-runs' energy per token, and G's prompt-time ratios are of mean prompt times over all "
             "requests.",
             "The registrations fixed the per-prompt measure for llama-server with one request at a time; where the "
             "README gives a ratio of two settings' decode rates from llama-server by another measure, it says so: "
             "weighted by tokens, pooled over tokens, per request or per request pair.",
             "For Phase P's F1 to F4, the comparisons of Phases R, S and V with two and four requests in flight, and the "
             "last row of Phase D's table, its figure at one request in flight included, the unit is the arm-run: the measure "
             "is the server's rate while it was full, and the ratio of two settings' rates is averaged over blocks."),
        para("**Intervals.** An interval of a ratio over prompts comes from two terms: how the ratio varies between "
             "prompts, read as a sample of prompts like them, and how it varies between blocks. The intervals with "
             "requests in flight, Phase D3's, Phase P's F1 to F4, Phase R's, Phase S's and Phase V's, are over blocks alone, the arm-run "
             "the unit, and hold for the prompts that ran, in the file's order.",
             f"In each of the {n_share} comparisons of an MTP depth with no speculation in Phases H, M, I and K "
             f"(each power limit apart), the prompt term was at least {floor} % of the squared standard error, so "
             "\"not shown\" says the ratio could differ on other prompts of the kind, and with the prompts held "
             "fixed an interval would be far narrower.",
             "Each phase corrects its intervals for the comparisons within one question (Bonferroni within a "
             "family, and Holm's method in Phase Q's family R) and not across questions or phases, which is why the "
             "levels the README gives differ.",
             "In Phase Q, no speculation and the five MTP arms at the file's temperature, the arms its G, R and D "
             "compare, sent seed 42 with every prompt, so their blocks repeat the same draws, and those intervals "
             "cover timing and prompts, not another seed."),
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
    need(graded_runs() == ["n1", "p1", "r1", "s1"], "the runs graded")
    rerun_needs()
    a_r = report_ratios("a_report_a_20261205_144004.md", ("spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n4"))
    d2_r = report_ratios("d_report_d2_20261206_230950.md", ("spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n4"))
    out["docs/findings.md, the text and the reasoning"] = para(
        "**MTP changed the generated text.**",
        "With greedy decoding and thinking on, MTP's response was the same text as no speculation's in "
        f"{_span_pct(same[1])} of request pairs at depth 1 and {_span_pct(same[2])} at depth 2 in Phases H, M, I and "
        f"K, {_span_pct(a_same)} in Phase A and none of {j_same[0][1]} in Phase J.",
        f"Each depth gave its own text: on Phase M's 100 prompts no two depths gave the same text for more than "
        f"{max(others)}, but depths 4 and 5, which gave it for all {d45}; the two MTP heads gave the same text at "
        "each depth. So the rates compare different responses. Only Phases N, P, R and S graded any of the text, their "
        "GSM8K and HumanEval responses, and no verdict reads the grades.",
        f"With responses of up to 512 tokens, {_span_pct([x[0] for x in hmk])} of each setting's responses in Phases "
        f"H, M and K and {_span_pct([x[0] for x in a_])} in Phase A ran to the cap, and {_span_pct([x[1] for x in hmk])} "
        f"and {_span_pct([x[1] for x in a_])} ended without an answer; reasoning was "
        f"{_span_pct([x[2] for x in hmk])} and {_span_pct([x[2] for x in a_])} of the characters generated.",
        f"In Phase I, with up to 2,048 tokens, {_span_pct([x[0] for x in i_])} ran to the cap and "
        f"{_span_pct([x[1] for x in i_])} ended without an answer; reasoning was {_span_pct([x[2] for x in i_])} "
        "of the characters.",
        f"With thinking off, in Phase D2, MTP ran at {listed(d2_r)} times the rate without speculation at depths 1, 2 "
        f"and 4, against Phase A's {listed(a_r)} with thinking on.",
        "[Not covered](#what-these-results-do-not-cover)",
        initial="- ", indent="  ")

    # what these results do not cover
    pos = positions()
    base_pos = pos[f"baseline{NEW}"][0]
    dep_pos = [pos[mtp(n, "I")][0] for n in (1, 2, 3, 4)]
    need(all(x < 1 for x in dep_pos) and all(a > b for a, b in zip(dep_pos, dep_pos[1:])) and abs(base_pos - 1) < 0.01,
         "Phase I's rate by position does not fall with depth, or moves without speculation")
    cs = capped_split()
    need(all(c < r for c, r, _ in cs.values()), "Phase M's gain on the capped prompts is not below the rest's")
    out["docs/limitations.md, not covered: length"] = para(
        "Response length. Within a response MTP was fastest at the start: in Phase I, over the same "
        f"responses of 512 tokens or more, tokens 257 to 512 ran at {listed([f4(x) for x in dep_pos])} of the rate "
        f"over tokens 2 to 64 at depths 1 to 4, and at {f4(base_pos)} without speculation (each rate pooled over those "
        "responses).",
        "The gain was also larger on prompts with shorter responses: in Phase M, on the prompts at which every "
        "response of a depth and of no speculation ran to 512 tokens, the "
        f"new file ran at {listed([f4(cs[n][0]) for n in cs])} times the rate without speculation at depths 1 to 5, "
        f"and on the other prompts at {listed([f4(cs[n][1]) for n in cs])}.",
        "Phases M and K do not separate the position in a response from the kind of prompt.",
        initial="- ", indent="  ")
    e2e = end_to_end()
    (l1, (b1, a1, be1, pr1)), (l2, (b2, a2, be2, pr2)) = sorted(e2e.items())
    need(a1 > b1 and a2 > b2 and be1 > 512 and be2 > 512, "Phase J's new file at depth 2 is not slower end to end")
    srv = server()
    need(not any((x.get("timings") or {}).get("cache_n") for _, _, r in run_records(T_RUN) for x in r["rows"]),
         "a request of Phase T reused a cached prompt")
    out["docs/limitations.md, not covered: the prompt cache"] = para(
        "Requests that share a prompt prefix. Every server ran with the prompt cache off (`--no-cache-prompt`) and "
        "no request reused a cached prompt, so every request processed its whole prompt.",
        f"On those terms, in Phase J the new file at depth 2 took {a1:.2f} s a request on average at {l1:,} tokens "
        f"against {b1:.2f} s without speculation, and {a2:.2f} s against {b2:.2f} s at {l2:,}: with MTP, prompt "
        f"processing took {pr1:.2f} and {pr2:.2f} times as long, and its faster decoding makes up for that only in "
        f"responses of about {round(be1, -1):,.0f} and {round(be2, -1):,.0f} tokens or more, which were not run.",
        initial="- ", indent="  ")
    s_decisions()
    v_decisions()
    need(prompt_file_sha(T_RUN) == prompt_file_sha(S_RUN), "Phase T's prompts are not Phase S's")
    need(len({prompt_file_sha(S_RUN), prompt_file_sha(V_RUN), prompt_file_sha(R_RUN)}) == 3,
         "Phase V's prompts are not a set of their own")
    out["docs/limitations.md, not covered: shared prompts"] = para(
        f"Other prompts. Phase A2 ran Phase A's 40 prompts again, and their per-prompt ratios correlate at "
        f"{f4(r_aa)} over the {n_aa} pairs of depth and prompt, so A2 repeats the timing, not the prompts. Phases "
        "H, M, I, K, N, P, Q and R ran the same 100 prompts, Phases S and T the same 100 others, Phase V 100 more, and "
        "Phases G and J the same eight documents.",
        "Only the draft depth at temperature 0 was tested on prompts held out: on Phase S's 100 it held with one request "
        f"at a time and was not decided with two and four in flight ([Phase S]({S_ANCHOR})), and on Phase V's 100 it held "
        f"with two and four in flight with thinking on ([Phase V]({V_ANCHOR})).",
        "Which depth was fastest differed by kind of prompt (no test): on Phase M's "
        "prompts code and maths ran fastest at depth 5 and brainstorming, creative writing and general questions at "
        "depth 2.",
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
    out["docs/limitations.md, not covered: retried runs"] = "\n".join([para(
        "Runs that crashed and ran again. In Phases A to F an arm-run that crashed was discarded whole and run "
        f"again after the last block: {spec_c} of {spec} speculative arm-runs and {base_c} of {base} without "
        f"speculation crashed, and {cr['A']['retried']} of Phase A's {cr['A']['complete']} complete cells and "
        f"{cr['F']['retried']} of Phase F's {cr['F']['complete']} were answered by such a run. The prompts a "
        f"crashed arm-run had answered ran at {f4(min(geos))} to {f4(max(geos))} of its rerun's rate on the same "
        "prompts, by phase (geometric means over requests); a cell with no complete arm-run was left out.",
        initial="- ", indent="  "), para(
        f"Repeated text. With the clock offsets a setting did not always repeat its own text: {rt['offsets'][0]} of "
        f"{rt['offsets'][1]:,} requests in Phases A to F, one at a time, differed from their setting's most common "
        f"text for the prompt, and none of {rt['stock'][1]:,} at stock clocks in Phases G to K. The prompt sets "
        "differ, so this does not attribute the difference to the offsets.",
        initial="- ", indent="  ")])
    est_a, reg_a, unc_a, h_a = a_rule()
    need(reg_a >= 0.98 > unc_a, "Phase A's depth 1 is not near depth 2 at the registered level and slower without it")
    out["docs/phases/a.md, Phase A's rule"] = para(
        "The rule fixed before the run takes the smallest depth not shown more than 2 % slower than the fastest, "
        "on a one-sided upper bound at 98.33 % (95 %, Bonferroni over the three other depths).",
        f"It chose depth 1, by a narrow margin: depth 1 ran at {est_a:.3f} of depth 2, and its upper bound, "
        f"{reg_a:.3f}, was just above the 0.98 the rule needs.",
        f"At one-sided 95 % without the correction the bound would have been {f4(unc_a)}, and the rule would have "
        "chosen depth 2.",
        "The rule limits how often a depth is wrongly called more than 2 % slower, not how often one that is "
        "slower is kept.")
    figs = sorted({f.name.split("_")[1].upper() for f in (ROOT / "analysis").glob("plot_*.png")})
    need(figs == ["A", "B", "L2", "L3"], "the README's figures are of other phases")
    out["docs/limitations.md, not covered: figures"] = para(
        f"Figures of the overclocked phases. The figures of Phases {listed(figs[2:] + figs[:2])} were all run with "
        "the clock offsets; in Phase A's, \"chosen\" marks Phase A's choice of depth 1, which Phase H replaced with "
        "depth 2 for one request at a time with thinking on, and Phase R for thinking off one request at a time and "
        "for two and four requests in flight with thinking on. The [front page](README.md)'s three figures show runs "
        "at stock clocks.",
        initial="- ", indent="  ")
    out.update(errata())
    hrep = (ROOT / "analysis" / "h_report_h1_20261209_021336.md").read_text(encoding="utf-8")
    hm = re.search(r"^\| choice \| spec-mtpe-n1 against spec-mtpe-n2 \| 100 \| \d+ \| ([0-9.]+) \| [0-9.]+ to "
                   r"([0-9.]+) \(([0-9.]+) %\)", hrep, re.M)
    need(hm is not None and hm.group(3) == "95.00" and h_a >= 0.98, "Phase H's choice row, or Phase A's bound at "
         "Phase H's level, is not as the text says")
    out["docs/phases/h.md, Phase A's and H's levels"] = para(
        f"The two bounds are at different levels: Phase A's, {reg_a:.3f}, is one-sided 98.33 % (Bonferroni over "
        f"three depths), and Phase H's, {hm.group(2)}, one-sided 97.5 %. At one-sided 97.5 % Phase A's bound "
        f"would be {f4(h_a)}, still above 0.98.")
    out["docs/findings.md, the estimator in what it found"] = para(
        "In this section, a ratio of one setting's decode rate to another's, from llama-server with one request at a "
        "time, is a mean over prompts, each prompt weighing the same. With requests in flight it is a ratio of the "
        "servers' rates while they were full, averaged over blocks. Phase B's and L2's figures are llama-bench's. "
        "Weighted by tokens, the MTP gains over no speculation of Phases M, I and Q are lower "
        "([estimator](#how-the-measurements-are-made)).")
    fam = re.findall(r"^\| (T\d|F\d): [^|]*\| (\S+) \| (\d+) \|",
                     (ROOT / "analysis" / "p_report_p1_20261218_092059.md").read_text(encoding="utf-8"), re.M)
    need([(f, pr != "-") for f, pr, _ in fam] == [("T1", True), ("T2", True), ("T3", True), ("F1", False),
                                                    ("F2", False), ("F3", False), ("F4", False)],
         "Phase P's family F is not read over arm-runs, or family T over prompts")
    need("in flight the mean over sub-blocks of the log ratio of the full-load rates"
         in R_REPORT.read_text(encoding="utf-8"), "Phase R's comparisons in flight are not over arm-runs")
    need('**Rules.** Phase S\'s for requests in flight apply (Phase R\'s "Rules" and "Rates and estimates"' in
         " ".join((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8").split()),
         "Phase V's registration does not take Phase R's rates and estimates")
    need(re.search(r"^- Q\d: .*: per prompt [0-9.]+, pooled [0-9.]+ over", (ROOT / "analysis" /
                   "n_report_n1_20261216_103002.md").read_text(encoding="utf-8"), re.M) is not None,
         "Phase N's report gives no pooled figure")
    out.update(recompute_texts())
    out.update(environment_texts())
    out.update(order_texts())
    out.update(outside_texts())
    out.update(appendix_texts())
    need(set(srv) == set(PHASES), "a phase without its server's command line")
    eff = efforts()
    need(all(eff[ph] == {"high"} for ph in PHASES), f"the server logs' reasoning effort is not high in every phase: {eff}")
    lv = later()
    le = later_efforts()
    need(set(le) == {("N", "qwen4"), ("N", "qwen36"), ("P", "qwen4"), ("R", "qwen4"), ("S", "qwen4"), ("V", "qwen4")}
         and all(e == frozenset({"high"}) for ph in ("N", "P", "R", "S", "V") for e in le[(ph, "qwen4")])
         and all(e == frozenset() for e in le[("N", "qwen36")]),
         "the server logs of Phases N, P, R, S and V do not name high for Qwen4 and nothing for Qwen3.6")
    need(lv["N"]["table"] == {("qwen4", "per_layer_token_embd=CPU"), ("qwen36", None)}
         and lv["P"]["table"] == {("qwen4", "per_layer_token_embd=CPU")}, "the n-gram table's placement in N or P")
    short = ("16384", "q8_0", "q8_0", "8", "0-7", "none", "1")
    long_ = ("114688", "f16", "f16", "8", "0-7", "none", "1")
    flight = {("65536", "q8_0", "q8_0", "8", "0-7", "none", "4"), ("131072", "q8_0", "q8_0", "8", "0-7", "none", "8")}
    need(all(srv[ph] == [long_] for ph in ("G", "J")) and set(srv["D3"]) == flight | {short}
         and all(srv[ph] == [short] for ph in PHASES if ph not in ("G", "J", "D3")),
         "the servers' settings are not the ones the text lists")
    p_flight = {("32768", "q8_0", "q8_0", "8", "0-7", "none", "2"), ("65536", "q8_0", "q8_0", "8", "0-7", "none", "4")}
    need(lv["N"]["servers"] == {"qwen4": [short], "qwen36": [short]}
         and set(lv["P"]["servers"]["qwen4"]) == p_flight | {short} and set(lv["P"]["servers"]) == {"qwen4"},
         "the servers' settings of Phases N and P are not the ones the text lists")
    need(set(lv["R"]["servers"]["qwen4"]) == p_flight | {short} and set(lv["R"]["servers"]) == {"qwen4"}
         and lv["R"]["table"] == {("qwen4", "per_layer_token_embd=CPU")},
         "Phase R's server settings are not the ones the text lists")
    need(set(lv["S"]["servers"]["qwen4"]) == p_flight | {short} and set(lv["S"]["servers"]) == {"qwen4"}
         and lv["S"]["table"] == {("qwen4", "per_layer_token_embd=CPU")},
         "Phase S's server settings are not the ones the text lists")
    need(set(lv["V"]["servers"]["qwen4"]) == p_flight and set(lv["V"]["servers"]) == {"qwen4"}
         and lv["V"]["table"] == {("qwen4", "per_layer_token_embd=CPU")},
         "Phase V's server settings are not the ones the text lists")
    need(all(lv[ph]["cache"] == 0 for ph in LATER), "a server of Phase N, P, R, S or V ran with the prompt cache")
    need(all(lv[ph]["flags"] == {("999", "on")} for ph in LATER),
         "a server of Phase N, P, R, S or V did not put every layer on the card with flash attention on")
    need(all(lv[ph]["sampling"] == (0.0, 42) for ph in LATER), "Phase N, P, R, S or V did not run at temperature 0 and seed 42")
    need(all(n == warm for ph in LATER for n, warm in lv[ph]["warmups"]),
         "a server of Phase N, P, R, S or V did not answer one warm-up for each request in flight")
    d3_kvu = sum(any(k in (c["res"].get("argv") or []) for k in KVU) for c in cells("D3").values())
    need(d3_kvu == 0 and lv["P"]["kvu"] == lv["R"]["kvu"] == lv["S"]["kvu"] == lv["V"]["kvu"] == 0,
         "an arm of Phase D3, P, R, S or V passed a unified cache")
    d3_slots = sorted(int(x[-1]) for x in srv["D3"] if x[-1] != "1")
    p_slots = sorted(int(x[-1]) for x in lv["P"]["servers"]["qwen4"] if x[-1] != "1")
    files = {ph: {a[a.index("-m") + 1].split("/models/")[1].split("/")[0] for a in argvs}
             for ph, argvs in (("D3", [c["res"]["argv"] for c in cells("D3").values()]),
                               ("P", [r["argv"] for _, _, r in later_records("P")]))}
    depths = {r["argv"][r["argv"].index("--spec-draft-n-max") + 1] for _, _, r in later_records("P")
              if "--spec-draft-n-max" in r["argv"]}
    need(files == {"D3": {"UD-IQ4_XS"}, "P": {"UD-IQ4_XS-mtp1207"}} and depths == {"2"},
         "Phase D3's file is not the old one, or Phase P's not the new one at depth 2")
    need(all(int(x[0]) == 16384 * int(x[-1]) for x in list(srv["D3"]) + lv["P"]["servers"]["qwen4"]
             + lv["R"]["servers"]["qwen4"] + lv["S"]["servers"]["qwen4"] + lv["V"]["servers"]["qwen4"]),
         "a slot of Phase D3, P, R, S or V does not keep 16,384 tokens")
    s_flight = {(n, f, d) for think, n, f, d in lv["S"]["shapes"] if n > 1 and think}
    need(s_flight == {(n, new, d) for n in p_slots for new in ["UD-IQ4_XS-mtp1207"] for d in (None, "1", "2", "3")}
         and all(think for think, n, _, _ in lv["S"]["shapes"] if n > 1),
         "Phase S's arms in flight are not no speculation and the new file at depths 1 to 3 with thinking on")
    out["docs/limitations.md, not covered: requests in flight"] = para(
        f"Mostly one request at a time. Phase D3 ran {WORD[d3_slots[0]]} and {WORD[d3_slots[1]]} requests in "
        f"flight with the old file on a274a3948, Phase P {WORD[p_slots[0]]} and {WORD[p_slots[1]]} with the new file "
        f"at depth 2 on 4897f0762, Phase R {WORD[p_slots[0]]} and {WORD[p_slots[1]]} with the old file at depth 1 "
        "and the new file at depths 1 and 2 on the same build, and Phases S and V, each on 100 other prompts, the new "
        "file at depths 1, 2 and 3, V with thinking off as well as on, each slot with its own 16,384 tokens and no arm "
        f"passing `-kvu`. Phase R chose the new file at depth 2 for {WORD[p_slots[0]]} and for {WORD[p_slots[1]]} "
        "requests in flight. Phase S did not decide it on its prompts; Phase V bore it out on its prompts with "
        f"thinking on and chose it with thinking off. Of other numbers in flight only Phase D3's {WORD[d3_slots[1]]} "
        "was run, where MTP crashed and has no ratio.",
        initial="- ", indent="  ")
    def flags(r):
        return [x.rsplit("/", 1)[-1] for x in r["argv"][3:]]
    s_flags = {r["arm"]: flags(r) for _, _, r in run_records(S_RUN)}
    need(all(r["argv"][:3] == ["taskset", "-c", "0,2,4,6,8,10,12,14"] and flags(r) == s_flags.get(r["arm"])
             for _, _, r in run_records(T_RUN)), "Phase T's server lines are not Phase S's on CPUs 0 to 14")
    out["docs/methods.md, the server"] = para(
        "**Server.** L1, L2, L3 and B used llama-bench. In the other phases each setting ran its own llama-server, "
        "pinned to vCPUs 0 to 7 with 8 threads (in Phase T, on the second host, to CPUs 0, 2, 4, 6, 8, 10, 12 and "
        "14), every layer on "
        "the card, flash attention on, the n-gram table copied into process memory (`--load-mode none`; "
        "Qwen3.6's file, in Phase N, has none), one slot, the prompt cache off (`--no-cache-prompt`) and the K/V cache in q8_0 with a context of 16,384 "
        "tokens; in Phases G and J the K/V cache was f16 and the context 114,688 tokens, in Phase D3 the "
        "settings with 4 and 8 requests in flight had 4 and 8 slots over 65,536 and 131,072 tokens, and in Phases "
        "P, R, S and V those with 2 and 4 had 2 and 4 slots over 32,768 and 65,536 tokens. These are the "
        "command lines each arm-run's file records. The requests, from `bench/retest_runner.py`, used temperature "
        "0 and seed 42, Phase Q's apart, which used the model file's default sampling (temperature 1.0, top_k 20, "
        "top_p 0.95, min_p 0.05) with seed 42, seed 43 in its second arm without speculation and temperature 0 in "
        "one arm at depth 2; and the chat template's default for thinking, which for Qwen4 sets the reasoning effort to high "
        "(\"Reasoning effort is set to high.\" in each Qwen4 server log's example format; Qwen3.6's template, in "
        "Phase N, writes no such line), unless a phase turned thinking off; each "
        "server answered a short warm-up, one request for each request in flight, before its measured ones. "
        "llama-server's context checkpoints, on by default (up to 32 a slot), were on in every server; in Phase Q "
        "each measured request, while its prompt was processed, copied the recurrent state to host memory "
        f"{checkpoint_words()}, inside its prompt time.")
    return LY.place(out)


def main(argv: list[str]) -> int:
    if argv == ["--record"]:
        write_record()
        return 0
    if len(argv) == 2 and argv[0] == "--upstream":
        write_upstream(argv[1])
        return 0
    if argv == ["--ancestry"]:
        write_ancestry()
        return 0
    if argv:
        raise SystemExit("usage: disclosures.py [--record | --ancestry | --upstream LLAMA_CPP_CLONE]")
    for name, t in texts().items():
        print(f"<!-- {name} -->\n{t}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
