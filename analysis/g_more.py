"""Phase G's described analyses (PREREGISTRATION.md, Phase G, "Described, not
judged" and "The time split"), beside analysis/g_report.py's verdicts.

    python3 analysis/g_more.py results/g1_<stamp> [--gguf PATH]

Over the counted requests (g_report's `table`), by arm and level:

- the step split: a step's time, predicted_ms over steps (n - 1 - accepted, the
  statistics line differenced per request), cut into drafting, the statistics
  line's `dur(b,g,a)` generation timer differenced per request within each
  server instance (the warm-up's line first), and the rest; and rho_draft(L)
  and rho_rest(L), the growth of each per step from 1,024 to L over the growth
  of a plain token's time (the baseline's predicted_ms / (n - 1)), with the
  registration's table of the three models beside them;
- SM clock, power and the power-cap bit inside each decode window and in the
  10 s before each request, from telemetry.csv (analysis/a_more.py's method);
- prompt processing time, MTP against no speculation, and wall time per
  generated token;
- acceptance and tokens a step, and acceptance by draft position (each
  request's `acc per pos` line, the warm-up's first in each instance);
- text identity, length ratios and 200-character repeats against the baseline;
- whether each response names the answer bench/g_sources.json gives;
- the tokens before and after `</think>` (the reasoning and the content) and
  the copy measure, the share of generated tokens in a run of eight or more
  tokens found verbatim in the prompt, against acceptance: counted with
  bench/g_prompts.py's tokenizer, which reads the GGUF's vocabulary and loads
  no weights; the prompts are read from bench/g_build/prompts/;
- the rate against requests since a restart, relative to the same request's
  mean over its blocks;
- the maximum clocks offsets.txt recorded when the offsets were zeroed.

Every result by arm and level is given over all counted requests and then
for each genre (book, code), as the registration's "every result per genre"
asks; a request's place since its server's restart is counted among all the
requests its server answered, whatever their genre.

Nothing here is judged.
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import e_more as EM  # noqa: E402
import g_report as G  # noqa: E402

COPY_RUN = 8                 # the copy measure's run of tokens found verbatim in the prompt
BEFORE_S = 10.0              # the window before each request
THINK_END = "</think>"


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"g_more_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


# ---- per request, from the server logs ---------------------------------------------
def drafting_by_instance(rec: dict) -> dict:
    """{(instance, tag): drafting ms} from each instance's log: the statistics
    line's generation timer after each answered request less the one before it,
    the warm-up's line first. An instance whose lines do not pair with its
    answered requests gives nothing."""
    out = {}
    rows = rec.get("rows") or []
    for s in rec.get("servers") or []:
        k = s.get("instance")
        mine = [r for r in rows if r.get("server_instance") == k]
        text = D.read_text(Path(rec.get("_dir", ".")) / str(s.get("server_log") or ""))
        if text is None or not mine:
            continue
        durs = [float(dg) for _, _, _, dg, _ in EM.DUR.findall(text)]
        if len(durs) != len(mine) + 1:
            continue
        for r, a, b in zip(mine, durs, durs[1:]):
            out[(k, r.get("tag"))] = b - a
    return out


def acceptance_by_position(rec: dict) -> dict:
    """{(instance, tag): [share of the request's verification steps accepting at
    least k drafted tokens, k = 1, 2, ...]} from each instance's `acc per pos`
    lines, the warm-up's first. An instance whose lines do not pair with its
    answered requests gives nothing."""
    out = {}
    rows = rec.get("rows") or []
    for s in rec.get("servers") or []:
        k = s.get("instance")
        mine = [r for r in rows if r.get("server_instance") == k]
        text = D.read_text(Path(rec.get("_dir", ".")) / str(s.get("server_log") or ""))
        if text is None or not mine:
            continue
        pos = [[float(x) for x in m.group(2).split(",")] for m in D.PER_POS.finditer(text)]
        if len(pos) != len(mine) + 1:
            continue
        for r, p in zip(mine, pos[1:]):
            out[(k, r.get("tag"))] = p
    return out


def steps(row: dict):
    acc = row.get("log_accepted")
    if not isinstance(acc, int):
        return None
    n = row["predicted_n"] - 1 - acc
    return n if n > 0 else None


def step_split(tab: dict, records: dict, levels: list[int]) -> dict:
    """{(arm, level): {"plain", "step", "draft", "rest", "n"}} in ms, means over
    requests: an MTP arm's step and drafting over the same requests, those whose
    drafting its log gives (n of them)."""
    draft = {}
    for (rnd, arm, b), rec in records.items():
        for (k, tag), ms in drafting_by_instance(rec).items():
            draft[(rnd, arm, b, k, tag)] = ms
    out = {}
    for lv in levels:
        base = [a["row"]["predicted_ms"] / (a["row"]["predicted_n"] - 1) for a in tab.values()
                if a["arm"] == G.BASE and a["level"] == lv and a["row"]["predicted_n"] > 1]
        out[(G.BASE, lv)] = {"plain": mean(base), "step": mean(base), "draft": 0.0 if base else None,
                             "rest": mean(base), "n": len(base)}
        for arm in G.MTP:
            sp, dr = [], []
            for a in tab.values():
                if a["arm"] != arm or a["level"] != lv:
                    continue
                n = steps(a["row"])
                ms = draft.get((a["round"], arm, a["block"], a["instance"], a["tag"]))
                if n is None or ms is None:
                    continue
                sp.append(a["row"]["predicted_ms"] / n)
                dr.append(ms / n)
            s, d = mean(sp), mean(dr)
            out[(arm, lv)] = {"plain": mean(base), "step": s, "draft": d, "n": len(sp),
                              "rest": s - d if s is not None and d is not None else None}
    return out


def rho(split: dict, arm: str, lv: int):
    """(rho_draft, rho_rest) from 1,024 to lv: each part's growth per step over a
    plain token's growth."""
    a, b = split.get((arm, G.SHORT)), split.get((arm, lv))
    if not a or not b or None in (a["plain"], b["plain"], a["draft"], b["draft"], a["rest"], b["rest"]):
        return None
    dp = b["plain"] - a["plain"]
    if dp == 0:
        return None
    return (b["draft"] - a["draft"]) / dp, (b["rest"] - a["rest"]) / dp


def model_rho() -> dict:
    """The registration's table of the three models: {model: {depth: (draft, rest, sum)}}."""
    text = D.read_text(ROOT / "analysis" / "g_predictions_output.md") or ""
    out = {}
    for name, d1, d2, r1, r2, s1, s2 in re.findall(
            r"^\| (M\d [a-z ]+) \| ([0-9.]+) / ([0-9.]+) \| ([0-9.]+) / ([0-9.]+) \| ([0-9.]+) / ([0-9.]+) \|$",
            text, re.M):
        out[name] = {1: (float(d1), float(r1), float(s1)), 2: (float(d2), float(r2), float(s2))}
    return out


def nearest_rho(models: dict, depth: int, got: tuple) -> str:
    have = [(math.dist(v[depth][:2], got), n) for n, v in models.items() if depth in v]
    return min(have)[1] if have else "-"


# ---- telemetry -----------------------------------------------------------------------
def windows(tab: dict, records: dict) -> dict:
    """{key of tab: (decode window, the 10 s before), in Unix seconds}, from each
    row's process-clock times and its instance's offset to the wall clock."""
    off = {}
    for (rnd, arm, b), rec in records.items():
        for s in rec.get("servers") or []:
            if isinstance(s.get("wall_offset"), (int, float)):
                off[(rnd, arm, b, s.get("instance"))] = s["wall_offset"]
    out = {}
    for key, a in tab.items():
        r = a["row"]
        o = off.get((a["round"], a["arm"], a["block"], a["instance"]))
        if o is None or not isinstance(r.get("t_end"), (int, float)) or not isinstance(r.get("t_start"), (int, float)):
            continue
        end = r["t_end"] + o
        out[key] = ((end - r["predicted_ms"] / 1000.0, end), (r["t_start"] + o - BEFORE_S, r["t_start"] + o))
    return out


def in_span(samples: list[dict], lo: float, hi: float) -> list[dict]:
    return [s for s in samples if lo <= s["t"] <= hi]


# ---- text and tokens -----------------------------------------------------------------
def copy_share(gen: list[int], prompt: list[int], k: int = COPY_RUN) -> float | None:
    """The share of generated tokens that lie in a run of k or more tokens found
    verbatim in the prompt."""
    if not gen:
        return None
    grams = {tuple(prompt[i:i + k]) for i in range(len(prompt) - k + 1)}
    covered = [False] * len(gen)
    for i in range(len(gen) - k + 1):
        if tuple(gen[i:i + k]) in grams:
            for j in range(i, i + k):
                covered[j] = True
    return sum(covered) / len(gen)


def names_answer(content: str, answer: str) -> bool:
    """Whether the response's content holds the answer, case and the answer's
    final punctuation aside."""
    want = re.sub(r"\s+", " ", answer.strip().rstrip(".").lower())
    got = re.sub(r"\s+", " ", (content or "").lower())
    return bool(want) and want in got


def think_split(row: dict) -> tuple[str, str]:
    """The text before and after `</think>`: the server's reasoning channel and
    content, or, if the content still holds the tag, its two sides."""
    r, c = row.get("reasoning_content") or "", row.get("content") or ""
    if THINK_END in c:
        a, _, b = c.partition(THINK_END)
        return r + a, b
    return r, c


def load_tokenizer(gguf: Path | None):
    """bench/g_prompts.py's tokenizer, or (None, why)."""
    try:
        gp = _bench("g_prompts")
        tok = gp.Tokenizer.from_gguf(gguf or gp.default_gguf())
        man = json.loads((ROOT / "bench" / "g_prompts_manifest.json").read_text(encoding="utf-8"))
        if tok.identity() != man.get("tokenizer_identity"):
            return None, "the tokenizer's identity is not the manifest's"
        return tok, None
    except (SystemExit, Exception) as e:  # noqa: BLE001 - described only: say why it is missing
        return None, f"{type(e).__name__}: {e}"


def prompt_tokens(encode, meta: dict) -> dict:
    """{tag: the prompt's user text in tokens}, from the built prompt files."""
    man = json.loads((ROOT / "bench" / "g_prompts_manifest.json").read_text(encoding="utf-8"))
    files = {(p["doc"], p["length"]): p["file"] for p in man["prompts"]}
    out = {}
    for tag, m in meta.items():
        f = ROOT / "bench" / "g_build" / "prompts" / str(files.get((m["doc_id"], m["level"])))
        if f.is_file():
            out[tag] = encode(json.loads(f.read_text(encoding="utf-8"))["user"])
    return out


def pearson(xs, ys):
    if len(xs) < 3:
        return None
    mx, my = st.mean(xs), st.mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) if sx and sy else None


def since_restart(tab: dict, only=None) -> dict:
    """{(arm, bucket): [log rate less the same request's mean over its blocks]},
    the bucket the requests its server answered before it: 0, 1, 2, 3-7, 8+;
    for the requests whose keys are in `only` when given, each placed among
    all of them."""
    by_req: dict = {}
    for a in tab.values():
        by_req.setdefault((a["arm"], a["tag"]), []).append(G.lr(a))
    order: dict = {}
    for a in sorted(tab.values(), key=lambda x: (x["round"], x["arm"], x["block"], x["instance"] or 0,
                                                  x["row"].get("t_start") or 0)):
        k = (a["round"], a["arm"], a["block"], a["instance"])
        i = order.get(k, 0)
        order[k] = i + 1
        a["_since"] = i
    out: dict = {}
    for key, a in tab.items():
        i = a.pop("_since")
        if only is not None and key not in only:
            continue
        bucket = str(i) if i < 3 else "3-7" if i < 8 else "8+"
        out.setdefault((a["arm"], bucket), []).append(G.lr(a) - st.mean(by_req[(a["arm"], a["tag"])]))
    return out


# ---- the report ----------------------------------------------------------------------
def fmt(x, spec=".3f"):
    return D.fmt(x, spec)


def described(tab: dict, sub: dict, data: dict, levels: list[int], samples: list, tok, why: str,
              part: str) -> None:
    """Every result by arm and level over the counted requests in `sub` (all of
    `tab`, or one genre's), each heading followed by `part`."""
    sfx = f" ({part})" if part else ""
    print(f"\n## The step split{sfx} (ms; drafting from the statistics line, differenced per instance; step and "
          f"drafting over the same requests)\n")
    split = step_split(sub, data["records"], levels)
    print("| arm | level | requests | plain token | step | drafting a step | rest of the step |")
    print("|---|---|---|---|---|---|---|")
    for arm in G.ARMS:
        for lv in levels:
            s = split.get((arm, lv)) or {}
            print(f"| {arm} | {lv:,} | {s.get('n', '-')} | {fmt(s.get('plain'))} | {fmt(s.get('step'))} | "
                  f"{fmt(s.get('draft'))} | "
                  f"{fmt(s.get('rest'))} |")
    models = model_rho()
    print("\nrho from 1,024 (growth per step over a plain token's growth), with the nearest model:\n")
    for i, arm in enumerate(G.MTP, 1):
        for lv in levels[1:]:
            r = rho(split, arm, lv)
            if r is None:
                print(f"- {arm} {lv:,}: not computed")
                continue
            print(f"- {arm} {lv:,}: rho_draft {r[0]:.2f}, rho_rest {r[1]:.2f}, sum {sum(r):.2f}; nearest "
                  f"{nearest_rho(models, i, r)} ({models.get(nearest_rho(models, i, r), {}).get(i, '-')})")

    print(f"\n## Clocks and power{sfx}")
    if not samples:
        print("- telemetry.csv is missing or unreadable")
    else:
        win = windows(sub, data["records"])
        for arm in G.ARMS:
            for lv in levels:
                dec, pre = [], []
                for key, (dw, bw) in win.items():
                    a = sub[key]
                    if a["arm"] == arm and a["level"] == lv:
                        dec += in_span(samples, *dw)
                        pre += in_span(samples, *bw)
                print(f"- {arm} {lv:,}: decode windows SM {fmt(mean(s['sm'] for s in dec), '.0f')} MHz, "
                      f"{fmt(mean(s['w'] for s in dec), '.0f')} W, power cap in {sum(s['cap'] for s in dec)} of "
                      f"{len(dec)} samples; 10 s before SM {fmt(mean(s['sm'] for s in pre), '.0f')} MHz, "
                      f"{fmt(mean(s['w'] for s in pre), '.0f')} W, cap in {sum(s['cap'] for s in pre)} of {len(pre)}")

    print(f"\n## Prompt time and wall time{sfx}")
    pt = {}
    for arm in G.ARMS:
        for lv in levels:
            rows = [a["row"] for a in sub.values() if a["arm"] == arm and a["level"] == lv]
            pt[(arm, lv)] = mean((r.get("timings") or {}).get("prompt_ms") for r in rows)
            wall = mean(r["wall_ms"] / r["predicted_n"] for r in rows
                        if isinstance(r.get("wall_ms"), (int, float)) and r.get("predicted_n"))
            ratio = (pt[(arm, lv)] / pt[(G.BASE, lv)] if arm != G.BASE and pt.get((G.BASE, lv))
                     and pt[(arm, lv)] is not None else None)
            print(f"- {arm} {lv:,}: prompt {fmt(pt[(arm, lv)], '.0f')} ms"
                  + (f" ({fmt(ratio, '.3f')} of no speculation's)" if arm != G.BASE else "")
                  + f"; wall time a generated token {fmt(wall, '.2f')} ms")

    print(f"\n## Acceptance and tokens a step{sfx}")
    for arm in G.MTP:
        for lv in levels:
            rows = [a["row"] for a in sub.values() if a["arm"] == arm and a["level"] == lv]
            dn = sum(r.get("draft_n") or 0 for r in rows)
            da = sum(r.get("draft_n_accepted") or 0 for r in rows)
            st_ = [steps(r) for r in rows]
            n = sum(r["predicted_n"] - 1 for r, s in zip(rows, st_) if s)
            print(f"- {arm} {lv:,}: acceptance {da}/{dn} ({fmt(da / dn if dn else None)}), tokens a step "
                  f"{fmt(n / sum(s for s in st_ if s) if any(st_) else None)}")

    print(f"\n## Acceptance by draft position{sfx} (mean over requests of the share of a request's steps "
          f"accepting at least k drafted tokens)")
    per = {}
    for (rnd, arm, b), rec in data["records"].items():
        for (k, tag), p in acceptance_by_position(rec).items():
            per[(rnd, arm, b, k, tag)] = p
    for arm in G.MTP:
        for lv in levels:
            got = [per.get((a["round"], arm, a["block"], a["instance"], a["tag"])) for a in sub.values()
                   if a["arm"] == arm and a["level"] == lv]
            got = [x for x in got if x is not None]
            width = max((len(x) for x in got), default=0)
            cols = [mean(x[i] for x in got if len(x) > i) for i in range(width)]
            print(f"- {arm} {lv:,}: " + (", ".join(f"position {i + 1} {fmt(c)}" for i, c in enumerate(cols))
                                          if got else "no request's line read") + f" over {len(got)} requests")

    print(f"\n## Text against the baseline{sfx}")
    for arm in G.MTP:
        for lv in levels:
            same = tot = 0
            lens = []
            for (a_, b, t), a in sub.items():
                if a_ != arm or a["level"] != lv or (G.BASE, b, t) not in sub:
                    continue
                q = sub[(G.BASE, b, t)]["row"]
                tot += 1
                same += A.text(a["row"]) == A.text(q)
                lens.append(a["row"]["predicted_n"] / q["predicted_n"])
            loops = sum(G.repeats_span(A.text(a["row"])) for a in sub.values() if a["arm"] == arm and a["level"] == lv)
            print(f"- {arm} {lv:,}: identical to the baseline in {same} of {tot}; length ratio {fmt(mean(lens))}; "
                  f"responses holding a 200-character span three times: {loops}")

    print(f"\n## Answers{sfx}")
    src = json.loads((ROOT / "bench" / "g_sources.json").read_text(encoding="utf-8"))
    answer = {d["id"]: d.get("answer") or "" for d in src["documents"]}
    for arm in G.ARMS:
        for lv in levels:
            rows = [a for a in sub.values() if a["arm"] == arm and a["level"] == lv]
            hit = sum(names_answer(a["row"].get("content"), answer.get(data["meta"][a["tag"]]["doc_id"], ""))
                      for a in rows)
            print(f"- {arm} {lv:,}: {hit} of {len(rows)} responses name the answer")

    print(f"\n## Tokens before and after </think>, and the copy measure{sfx}")
    if tok is None:
        print(f"- not counted: {why}")
    else:
        ptoks = prompt_tokens(tok.encode, data["meta"])
        for arm in G.ARMS:
            for lv in levels:
                rows = [a for a in sub.values() if a["arm"] == arm and a["level"] == lv]
                before, after, shares, acc = [], [], [], []
                for a in rows:
                    r_, c_ = think_split(a["row"])
                    tb, ta = tok.encode(r_), tok.encode(c_)
                    before.append(len(tb))
                    after.append(len(ta))
                    if a["tag"] in ptoks:
                        s = copy_share(tb + ta, ptoks[a["tag"]])
                        if s is not None:
                            shares.append(s)
                            dn = a["row"].get("draft_n") or 0
                            acc.append((a["row"].get("draft_n_accepted") or 0) / dn if dn else None)
                pairs = [(s, x) for s, x in zip(shares, acc) if x is not None]
                corr = pearson([p[0] for p in pairs], [p[1] for p in pairs]) if arm != G.BASE else None
                print(f"- {arm} {lv:,}: tokens before {fmt(mean(before), '.0f')}, after {fmt(mean(after), '.0f')}; "
                      f"copy share {fmt(mean(shares))} over {len(shares)} responses"
                      + (f", against acceptance r = {fmt(corr)}" if arm != G.BASE else ""))

    print(f"\n## Rate against requests since a restart{sfx} (log rate less the request's mean over blocks)")
    for (arm, bucket), xs in sorted(since_restart(tab, only=set(sub)).items()):
        print(f"- {arm}, {bucket} before it on its server: {len(xs)} requests, mean {fmt(mean(xs), '+.4f')}")



def main(argv: list[str]) -> int:
    if not argv or len(argv) not in (1, 3) or (len(argv) == 3 and argv[1] != "--gguf"):
        print("usage: g_more.py RUN_DIR [--gguf PATH]", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    gguf = Path(argv[2]) if len(argv) == 3 else None
    try:
        data = G.load(run_dir)
    except SystemExit as e:
        print(f"cannot read {run_dir}: {e}")
        return 1
    tab = G.table(data["attempts"])
    levels = data["levels"]
    print(f"# Phase G, described: {run_dir.name}, {len(tab)} counted requests\n")

    samples = D.telemetry(run_dir)
    tok, why = load_tokenizer(gguf)
    described(tab, tab, data, levels, samples, tok, why, "")
    for genre in ("book", "code"):
        sub = {k: a for k, a in tab.items() if data["meta"][a["tag"]]["genre"] == genre}
        described(tab, sub, data, levels, samples, tok, why, genre)
    print("\n## The maximum clocks when the offsets were zeroed")
    rec = D.read_text(run_dir / "offsets.txt") or ""
    m = re.search(r"maximum clocks nvidia-smi reports with the offsets at 0: graphics (\d+) MHz, memory (\d+) MHz", rec)
    print(f"- {'graphics ' + m.group(1) + ' MHz, memory ' + m.group(2) + ' MHz' if m else 'offsets.txt records none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
