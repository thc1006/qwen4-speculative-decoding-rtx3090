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
import sys
import textwrap
from collections import Counter, defaultdict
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
OFFSETS = ("A", "A2", "D1", "D2", "D3", "E", "F")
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
    return f"{100 * x:.0f}"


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
    the most share of the squared standard error that is the prompt term, and the comparisons."""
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
             "Pooled instead, as all tokens generated over all decode time, every MTP figure is lower, and more so "
             f"at the deeper depths: in Phase M, the new file ran at {m_p} times the rate without speculation at "
             f"depths 1 to 5, against the {m_g} of the per-prompt measure, and in Phase I at {i_p} at depths 1 to 4, "
             f"against {i_g}.",
             f"Pooled, depth 4 in Phase M ran at {f4(p42)} of depth 2 (95 % bootstrap over prompts: {f4(lo42)} to "
             f"{f4(hi42)}), where the per-prompt figure, {f4(g42)}, separated neither; depth 2 has the highest "
             "pooled figure in both phases, so the depth chosen is the same by either measure. The registrations "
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
    need(set(srv) == set(PHASES), "a phase without its server's command line")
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
        "0 and seed 42 and the chat template's default for thinking, unless a phase turned thinking off; each "
        "server answered a short warm-up, one request for each request in flight, before its measured ones.")
    return out


def main(argv: list[str]) -> int:
    if argv:
        raise SystemExit("usage: disclosures.py")
    for name, t in texts().items():
        print(f"<!-- {name} -->\n{t}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
